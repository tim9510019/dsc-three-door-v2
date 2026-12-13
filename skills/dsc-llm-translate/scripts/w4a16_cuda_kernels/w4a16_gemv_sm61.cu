// SM 6.1 (GTX 1080 Ti Pascal) Packed W4A16 Fused GEMV & Door 3 C2 Readout Kernels.
// Split-half W4 format:
//   qweight: (M, num_g, 32) uint8; byte b in [0..31] holds lo=(b&15) at k=64*g+b
//            and hi=(b>>4) at k=64*g+32+b.
//   scales, biases: (M, num_g) half (group_size = 64).
//   All accumulation in pure FP32 because Pascal SM 6.1 has 1/64 FP16 throughput.

#include <cuda_fp16.h>
#include <stdint.h>

// Fast IEEE-754 4-bit unsigned int -> float (avoids Pascal I2F/SFU bottleneck)
__device__ __forceinline__ float u4_to_f32(uint32_t q) {
    return __int_as_float(0x4B000000u | q) - 8388608.0f;
}

// Algebraic scale/bias factoring per 4-byte uint32 word (8 elements)
__device__ __forceinline__ void accum_word_u32(
    uint32_t w4,
    const float4 xv_lo,
    const float4 xv_hi,
    float &q_dot,
    float &x_sum
) {
    uint32_t b0 = (w4) & 0xFFu;
    uint32_t b1 = (w4 >> 8) & 0xFFu;
    uint32_t b2 = (w4 >> 16) & 0xFFu;
    uint32_t b3 = (w4 >> 24) & 0xFFu;

    q_dot += u4_to_f32(b0 & 0x0Fu) * xv_lo.x + u4_to_f32(b0 >> 4) * xv_hi.x;
    q_dot += u4_to_f32(b1 & 0x0Fu) * xv_lo.y + u4_to_f32(b1 >> 4) * xv_hi.y;
    q_dot += u4_to_f32(b2 & 0x0Fu) * xv_lo.z + u4_to_f32(b2 >> 4) * xv_hi.z;
    q_dot += u4_to_f32(b3 & 0x0Fu) * xv_lo.w + u4_to_f32(b3 >> 4) * xv_hi.w;

    x_sum += xv_lo.x + xv_lo.y + xv_lo.z + xv_lo.w + xv_hi.x + xv_hi.y + xv_hi.z + xv_hi.w;
}

__device__ __forceinline__ void accum_word_u32_qonly(
    uint32_t w4,
    const float4 xv_lo,
    const float4 xv_hi,
    float &q_dot
) {
    uint32_t b0 = (w4) & 0xFFu;
    uint32_t b1 = (w4 >> 8) & 0xFFu;
    uint32_t b2 = (w4 >> 16) & 0xFFu;
    uint32_t b3 = (w4 >> 24) & 0xFFu;

    q_dot += u4_to_f32(b0 & 0x0Fu) * xv_lo.x + u4_to_f32(b0 >> 4) * xv_hi.x;
    q_dot += u4_to_f32(b1 & 0x0Fu) * xv_lo.y + u4_to_f32(b1 >> 4) * xv_hi.y;
    q_dot += u4_to_f32(b2 & 0x0Fu) * xv_lo.z + u4_to_f32(b2 >> 4) * xv_hi.z;
    q_dot += u4_to_f32(b3 & 0x0Fu) * xv_lo.w + u4_to_f32(b3 >> 4) * xv_hi.w;
}

template <int WARPS_PER_BLOCK, int USE_SHMEM>
__device__ __forceinline__ void gemv_1warp_row_impl(
    const __half *__restrict__ x_f16,
    const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight,
    const __half *__restrict__ scales,
    const __half *__restrict__ biases,
    __half *__restrict__ y_out,
    int M,
    int K,
    int has_col_scale
) {
    __shared__ float s_x[USE_SHMEM ? 4096 : 1];

    if constexpr (USE_SHMEM) {
        int tid = threadIdx.x;
        int nthreads = WARPS_PER_BLOCK * 32;
        if (has_col_scale) {
            for (int k = tid; k < K; k += nthreads) {
                s_x[k] = __half2float(x_f16[k]) * col_scale[k];
            }
        } else {
            for (int k = tid; k < K; k += nthreads) {
                s_x[k] = __half2float(x_f16[k]);
            }
        }
        __syncthreads();
    }

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= M) {
        return;
    }

    int num_g = K >> 6;
    const uint8_t *qw_row = qweight + static_cast<size_t>(row) * (num_g * 32);
    const __half *sc_row = scales + static_cast<size_t>(row) * num_g;
    const __half *bi_row = biases + static_cast<size_t>(row) * num_g;

    int g_loc = lane >> 1;   // 0..15 groups covered per warp step
    int h_loc = lane & 1;    // 0 -> bytes 0..15, 1 -> bytes 16..31
    int k_off_base = (h_loc << 4);

    float acc = 0.0f;

    for (int g_base = 0; g_base < num_g; g_base += 16) {
        int g = g_base + g_loc;
        if (g < num_g) {
            uint4 qw_vec = *reinterpret_cast<const uint4 *>(qw_row + g * 32 + k_off_base);
            float sc = __half2float(__ldg(sc_row + g));
            float bi = __half2float(__ldg(bi_row + g));
            int k_base = (g << 6) + k_off_base;

            float q_dot = 0.0f;
            float x_sum = 0.0f;

            const uint32_t words[4] = {qw_vec.x, qw_vec.y, qw_vec.z, qw_vec.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int kl = k_base + (p << 2);
                int kh = kl + 32;
                float4 xv_lo, xv_hi;
                if constexpr (USE_SHMEM) {
                    xv_lo = *reinterpret_cast<const float4 *>(&s_x[kl]);
                    xv_hi = *reinterpret_cast<const float4 *>(&s_x[kh]);
                } else {
                    uint2 u_lo = __ldg(reinterpret_cast<const uint2 *>(&x_f16[kl]));
                    uint2 u_hi = __ldg(reinterpret_cast<const uint2 *>(&x_f16[kh]));
                    __half2 h2_lo0 = *reinterpret_cast<const __half2 *>(&u_lo.x);
                    __half2 h2_lo1 = *reinterpret_cast<const __half2 *>(&u_lo.y);
                    __half2 h2_hi0 = *reinterpret_cast<const __half2 *>(&u_hi.x);
                    __half2 h2_hi1 = *reinterpret_cast<const __half2 *>(&u_hi.y);
                    xv_lo = make_float4(__low2float(h2_lo0), __high2float(h2_lo0), __low2float(h2_lo1), __high2float(h2_lo1));
                    xv_hi = make_float4(__low2float(h2_hi0), __high2float(h2_hi0), __low2float(h2_hi1), __high2float(h2_hi1));
                    if (has_col_scale) {
                        float4 cs_lo = __ldg(reinterpret_cast<const float4 *>(&col_scale[kl]));
                        float4 cs_hi = __ldg(reinterpret_cast<const float4 *>(&col_scale[kh]));
                        xv_lo.x *= cs_lo.x; xv_lo.y *= cs_lo.y; xv_lo.z *= cs_lo.z; xv_lo.w *= cs_lo.w;
                        xv_hi.x *= cs_hi.x; xv_hi.y *= cs_hi.y; xv_hi.z *= cs_hi.z; xv_hi.w *= cs_hi.w;
                    }
                }
                accum_word_u32(words[p], xv_lo, xv_hi, q_dot, x_sum);
            }
            acc += sc * q_dot + bi * x_sum;
        }
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y_out[row] = __float2half_rn(acc);
    }
}

extern "C" __global__ void w4a16_gemv_f16_w4_shmem(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_1warp_row_impl<4, 1>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

extern "C" __global__ void w4a16_gemv_f16_w8_shmem(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_1warp_row_impl<8, 1>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

extern "C" __global__ void w4a16_gemv_f16_w4_ldg(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_1warp_row_impl<4, 0>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

extern "C" __global__ void w4a16_gemv_f16_w8_ldg(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_1warp_row_impl<8, 0>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

// High-occupancy 2-rows-per-warp LDG kernel (0 shmem, 2x MLP & 2x fewer x/scale loads!)
template <int WARPS_PER_BLOCK>
__device__ __forceinline__ void gemv_2row_warp_ldg_impl(
    const __half *__restrict__ x_f16,
    const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight,
    const __half *__restrict__ scales,
    const __half *__restrict__ biases,
    __half *__restrict__ y_out,
    int M,
    int K,
    int has_col_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    int row1 = row0 + 1;
    if (row0 >= M) {
        return;
    }
    bool has_r1 = (row1 < M);

    int num_g = K >> 6;
    size_t row_stride_qw = static_cast<size_t>(num_g) * 32;
    const uint8_t *qw0 = qweight + static_cast<size_t>(row0) * row_stride_qw;
    const uint8_t *qw1 = has_r1 ? (qw0 + row_stride_qw) : qw0;
    const __half *sc0 = scales + static_cast<size_t>(row0) * num_g;
    const __half *sc1 = has_r1 ? (sc0 + num_g) : sc0;
    const __half *bi0 = biases + static_cast<size_t>(row0) * num_g;
    const __half *bi1 = has_r1 ? (bi0 + num_g) : bi0;

    int g_loc = lane >> 1;
    int h_loc = lane & 1;
    int k_off_base = (h_loc << 4);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int g_base = 0; g_base < num_g; g_base += 16) {
        int g = g_base + g_loc;
        if (g < num_g) {
            uint4 v0 = __ldg(reinterpret_cast<const uint4 *>(qw0 + g * 32 + k_off_base));
            uint4 v1 = has_r1 ? __ldg(reinterpret_cast<const uint4 *>(qw1 + g * 32 + k_off_base)) : v0;
            float s0 = __half2float(__ldg(sc0 + g));
            float b0 = __half2float(__ldg(bi0 + g));
            float s1 = has_r1 ? __half2float(__ldg(sc1 + g)) : 0.0f;
            float b1 = has_r1 ? __half2float(__ldg(bi1 + g)) : 0.0f;

            int k_base = (g << 6) + k_off_base;
            float q_dot0 = 0.0f, q_dot1 = 0.0f, x_sum = 0.0f;
            const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int kl = k_base + (p << 2);
                int kh = kl + 32;
                uint2 u_lo = __ldg(reinterpret_cast<const uint2 *>(&x_f16[kl]));
                uint2 u_hi = __ldg(reinterpret_cast<const uint2 *>(&x_f16[kh]));
                __half2 h2_lo0 = *reinterpret_cast<const __half2 *>(&u_lo.x);
                __half2 h2_lo1 = *reinterpret_cast<const __half2 *>(&u_lo.y);
                __half2 h2_hi0 = *reinterpret_cast<const __half2 *>(&u_hi.x);
                __half2 h2_hi1 = *reinterpret_cast<const __half2 *>(&u_hi.y);
                float4 xv_lo = make_float4(__low2float(h2_lo0), __high2float(h2_lo0), __low2float(h2_lo1), __high2float(h2_lo1));
                float4 xv_hi = make_float4(__low2float(h2_hi0), __high2float(h2_hi0), __low2float(h2_hi1), __high2float(h2_hi1));
                if (has_col_scale) {
                    float4 cs_lo = __ldg(reinterpret_cast<const float4 *>(&col_scale[kl]));
                    float4 cs_hi = __ldg(reinterpret_cast<const float4 *>(&col_scale[kh]));
                    xv_lo.x *= cs_lo.x; xv_lo.y *= cs_lo.y; xv_lo.z *= cs_lo.z; xv_lo.w *= cs_lo.w;
                    xv_hi.x *= cs_hi.x; xv_hi.y *= cs_hi.y; xv_hi.z *= cs_hi.z; xv_hi.w *= cs_hi.w;
                }
                accum_word_u32(w0[p], xv_lo, xv_hi, q_dot0, x_sum);
                if (has_r1) {
                    accum_word_u32_qonly(w1[p], xv_lo, xv_hi, q_dot1);
                }
            }
            acc0 += s0 * q_dot0 + b0 * x_sum;
            if (has_r1) {
                acc1 += s1 * q_dot1 + b1 * x_sum;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
    }
    if (lane == 0) {
        y_out[row0] = __float2half_rn(acc0);
        if (has_r1) {
            y_out[row1] = __float2half_rn(acc1);
        }
    }
}

extern "C" __global__ void w4a16_gemv_f16_2r_w4_ldg(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_2row_warp_ldg_impl<4>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

extern "C" __global__ void w4a16_gemv_f16_2r_w8_ldg(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_2row_warp_ldg_impl<8>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

// 2-warps-per-row variant for smaller M projections (k_proj/v_proj M=1024 -> 2x blocks across 28 SMs)
template <int ROWS_PER_BLOCK>
__device__ __forceinline__ void gemv_2warp_row_shmem_impl(
    const __half *__restrict__ x_f16,
    const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight,
    const __half *__restrict__ scales,
    const __half *__restrict__ biases,
    __half *__restrict__ y_out,
    int M,
    int K,
    int has_col_scale
) {
    __shared__ float s_x[4096];
    __shared__ float s_partial[ROWS_PER_BLOCK * 2];

    const int nthreads = ROWS_PER_BLOCK * 64;
    if (has_col_scale) {
        for (int k = threadIdx.x; k < K; k += nthreads) {
            s_x[k] = __half2float(x_f16[k]) * col_scale[k];
        }
    } else {
        for (int k = threadIdx.x; k < K; k += nthreads) {
            s_x[k] = __half2float(x_f16[k]);
        }
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int local_row = warp_id >> 1;
    int sub_warp = warp_id & 1;
    int row = blockIdx.x * ROWS_PER_BLOCK + local_row;

    int num_g = K >> 6;
    float acc = 0.0f;
    if (row < M) {
        const uint8_t *qw_row = qweight + static_cast<size_t>(row) * (num_g * 32);
        const __half *sc_row = scales + static_cast<size_t>(row) * num_g;
        const __half *bi_row = biases + static_cast<size_t>(row) * num_g;

        int g_loc = lane >> 1;
        int h_loc = lane & 1;
        int k_off_base = (h_loc << 4);

        // Interleave 16-group tiles across the 2 warps handling this row
        for (int g_base = sub_warp * 16; g_base < num_g; g_base += 32) {
            int g = g_base + g_loc;
            if (g < num_g) {
                uint4 qw_vec = *reinterpret_cast<const uint4 *>(qw_row + g * 32 + k_off_base);
                float sc = __half2float(__ldg(sc_row + g));
                float bi = __half2float(__ldg(bi_row + g));
                int k_base = (g << 6) + k_off_base;
                float q_dot = 0.0f, x_sum = 0.0f;
                const uint32_t words[4] = {qw_vec.x, qw_vec.y, qw_vec.z, qw_vec.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int kl = k_base + (p << 2);
                    float4 xv_lo = *reinterpret_cast<const float4 *>(&s_x[kl]);
                    float4 xv_hi = *reinterpret_cast<const float4 *>(&s_x[kl + 32]);
                    accum_word_u32(words[p], xv_lo, xv_hi, q_dot, x_sum);
                }
                acc += sc * q_dot + bi * x_sum;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) {
            s_partial[local_row * 2 + sub_warp] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x < ROWS_PER_BLOCK) {
        int r_idx = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x;
        if (r_idx < M) {
            y_out[r_idx] = __float2half_rn(s_partial[threadIdx.x * 2] + s_partial[threadIdx.x * 2 + 1]);
        }
    }
}

extern "C" __global__ void w4a16_gemv_f16_2warp_r4(
    const __half *__restrict__ x_f16, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, __half *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    gemv_2warp_row_shmem_impl<4>(x_f16, col_scale, qweight, scales, biases, y_out, M, K, has_col_scale);
}

// FP32 activation fallback kernel (4 warps/block, L2 ldg)
extern "C" __global__ void w4a16_gemv_f32_w4(
    const float *__restrict__ x_f32, const float *__restrict__ col_scale,
    const uint8_t *__restrict__ qweight, const __half *__restrict__ scales,
    const __half *__restrict__ biases, float *__restrict__ y_out,
    int M, int K, int has_col_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) {
        return;
    }
    int num_g = K >> 6;
    const uint8_t *qw_row = qweight + static_cast<size_t>(row) * (num_g * 32);
    const __half *sc_row = scales + static_cast<size_t>(row) * num_g;
    const __half *bi_row = biases + static_cast<size_t>(row) * num_g;

    int g_loc = lane >> 1;
    int h_loc = lane & 1;
    int k_off_base = (h_loc << 4);
    float acc = 0.0f;

    for (int g_base = 0; g_base < num_g; g_base += 16) {
        int g = g_base + g_loc;
        if (g < num_g) {
            uint4 qw_vec = *reinterpret_cast<const uint4 *>(qw_row + g * 32 + k_off_base);
            float sc = __half2float(__ldg(sc_row + g));
            float bi = __half2float(__ldg(bi_row + g));
            int k_base = (g << 6) + k_off_base;
            float q_dot = 0.0f, x_sum = 0.0f;
            const uint32_t words[4] = {qw_vec.x, qw_vec.y, qw_vec.z, qw_vec.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int kl = k_base + (p << 2);
                int kh = kl + 32;
                float4 xv_lo = __ldg(reinterpret_cast<const float4 *>(&x_f32[kl]));
                float4 xv_hi = __ldg(reinterpret_cast<const float4 *>(&x_f32[kh]));
                if (has_col_scale) {
                    float4 cs_lo = __ldg(reinterpret_cast<const float4 *>(&col_scale[kl]));
                    float4 cs_hi = __ldg(reinterpret_cast<const float4 *>(&col_scale[kh]));
                    xv_lo.x *= cs_lo.x; xv_lo.y *= cs_lo.y; xv_lo.z *= cs_lo.z; xv_lo.w *= cs_lo.w;
                    xv_hi.x *= cs_hi.x; xv_hi.y *= cs_hi.y; xv_hi.z *= cs_hi.z; xv_hi.w *= cs_hi.w;
                }
                accum_word_u32(words[p], xv_lo, xv_hi, q_dot, x_sum);
            }
            acc += sc * q_dot + bi * x_sum;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y_out[row] = acc;
    }
}

// Single-pass coalesced W4 -> FP16 dequantization kernel for T > 1 prefill.
// Grid: (ceil(M / 8),), Block: 256 (8 warps, 1 warp/row).
// Wait: each lane handles 1 byte per group (h_loc: 0..31 -> 1 byte = 1 lo + 1 hi weight -> coalesced 32-bit half2!).
// Better: 1 lane handles 4 bytes (lo4 -> __half2 x2 contiguous; hi4 -> __half2 x2 contiguous -> 64-bit stores!).
extern "C" __global__ void w4a16_dequant_f16(
    const uint8_t *__restrict__ qweight,
    const __half *__restrict__ scales,
    const __half *__restrict__ biases,
    __half *__restrict__ w_out,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) {
        return;
    }
    int num_g = K >> 6;
    const uint8_t *qw_row = qweight + static_cast<size_t>(row) * (num_g * 32);
    const __half *sc_row = scales + static_cast<size_t>(row) * num_g;
    const __half *bi_row = biases + static_cast<size_t>(row) * num_g;
    __half *out_row = w_out + static_cast<size_t>(row) * K;

    // Within a single group g: 32 lanes read 32 consecutive bytes (1 byte/lane).
    // Even better: each warp processes 4 groups per loop step (lane >> 3 = g_loc 0..3, lane & 7 = word 0..7 of 4 bytes = 16 bytes -> 8 bytes lo + 8 bytes hi coalesced uint2 store!).
    int g_loc = lane >> 3;      // 0..3
    int w_loc = (lane & 7);     // 0..7 (each covers 4 bytes = 4 lo + 4 hi elements)
    int byte_off = w_loc << 2;

    for (int g_base = 0; g_base < num_g; g_base += 4) {
        int g = g_base + g_loc;
        if (g < num_g) {
            uint32_t w4 = *reinterpret_cast<const uint32_t *>(qw_row + g * 32 + byte_off);
            float sc = __half2float(__ldg(sc_row + g));
            float bi = __half2float(__ldg(bi_row + g));

            uint32_t b0 = (w4) & 0xFFu;
            uint32_t b1 = (w4 >> 8) & 0xFFu;
            uint32_t b2 = (w4 >> 16) & 0xFFu;
            uint32_t b3 = (w4 >> 24) & 0xFFu;

            __half2 lo_01 = __floats2half2_rn((float)(b0 & 0x0Fu) * sc + bi, (float)(b1 & 0x0Fu) * sc + bi);
            __half2 lo_23 = __floats2half2_rn((float)(b2 & 0x0Fu) * sc + bi, (float)(b3 & 0x0Fu) * sc + bi);
            __half2 hi_01 = __floats2half2_rn((float)(b0 >> 4) * sc + bi, (float)(b1 >> 4) * sc + bi);
            __half2 hi_23 = __floats2half2_rn((float)(b2 >> 4) * sc + bi, (float)(b3 >> 4) * sc + bi);

            int k_lo = (g << 6) + byte_off;
            int k_hi = k_lo + 32;
            uint2 u_lo = make_uint2(*reinterpret_cast<uint32_t *>(&lo_01), *reinterpret_cast<uint32_t *>(&lo_23));
            uint2 u_hi = make_uint2(*reinterpret_cast<uint32_t *>(&hi_01), *reinterpret_cast<uint32_t *>(&hi_23));
            *reinterpret_cast<uint2 *>(&out_row[k_lo]) = u_lo;
            *reinterpret_cast<uint2 *>(&out_row[k_hi]) = u_hi;
        }
    }
}

// Split-S Fused T=1 Door 3 C2 Online-Softmax Readout (2-stage deterministic split-S, head_dim=128)
// Stage 1: Grid (num_heads * n_splits), Block 128 threads (4 warps). Reads FP16 c2_k/v once in L2/tex.
extern "C" __global__ void door3_c2_readout_t1_split(
    const __half *__restrict__ q_f16,       // (num_heads, 128)
    const __half *__restrict__ c2_k_f16,    // (num_kv, S, 128)
    const __half *__restrict__ c2_v_f16,    // (num_kv, S, 128)
    const float *__restrict__ c2_sal,       // (num_kv, S) or nullptr
    const float *__restrict__ krein_theta,  // (num_heads,) or nullptr
    float *__restrict__ part_o,             // (num_heads, n_splits, 128)
    float *__restrict__ part_ml,            // (num_heads, n_splits, 2)
    int S,
    int n_rep,
    int n_splits,
    int has_theta,
    int has_sal
) {
    int h = blockIdx.x / n_splits;
    int sp = blockIdx.x % n_splits;
    int kv_h = h / n_rep;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int chunk_s = (S + n_splits - 1) / n_splits;
    int s_start = sp * chunk_s;
    int s_end = min(S, s_start + chunk_s);

    const __half *q_h = q_f16 + h * 128 + lane * 4;
    uint2 q_u2 = __ldg(reinterpret_cast<const uint2 *>(q_h));
    __half2 q01 = *reinterpret_cast<const __half2 *>(&q_u2.x);
    __half2 q23 = *reinterpret_cast<const __half2 *>(&q_u2.y);
    float q0 = __low2float(q01), q1 = __high2float(q01);
    float q2 = __low2float(q23), q3 = __high2float(q23);

    float scale = 0.08838834764831845f;
    if (has_theta) {
        float th = fminf(1.5f, fmaxf(-0.5f, krein_theta[h]));
        scale *= expf(th);
    }

    const __half *k_base = c2_k_f16 + static_cast<size_t>(kv_h) * S * 128 + lane * 4;
    const __half *v_base = c2_v_f16 + static_cast<size_t>(kv_h) * S * 128 + lane * 4;
    const float *sal_base = has_sal ? (c2_sal + static_cast<size_t>(kv_h) * S) : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int s = s_start + warp_id; s < s_end; s += 4) {
        size_t off = static_cast<size_t>(s) * 128;
        uint2 k_u2 = __ldg(reinterpret_cast<const uint2 *>(k_base + off));
        __half2 k01 = *reinterpret_cast<const __half2 *>(&k_u2.x);
        __half2 k23 = *reinterpret_cast<const __half2 *>(&k_u2.y);
        float dot = q0 * __low2float(k01) + q1 * __high2float(k01) +
                    q2 * __low2float(k23) + q3 * __high2float(k23);
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
        }
        float score = dot * scale;
        if (has_sal) {
            score += 0.5f * tanhf(__ldg(&sal_base[s]));
        }

        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p_s = expf(score - m_new);
        l_w = l_w * alpha + p_s;

        uint2 v_u2 = __ldg(reinterpret_cast<const uint2 *>(v_base + off));
        __half2 v01 = *reinterpret_cast<const __half2 *>(&v_u2.x);
        __half2 v23 = *reinterpret_cast<const __half2 *>(&v_u2.y);
        o0 = o0 * alpha + p_s * __low2float(v01);
        o1 = o1 * alpha + p_s * __high2float(v01);
        o2 = o2 * alpha + p_s * __low2float(v23);
        o3 = o3 * alpha + p_s * __high2float(v23);
        m_w = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    sm_o[warp_id][lane * 4 + 0] = o0;
    sm_o[warp_id][lane * 4 + 1] = o1;
    sm_o[warp_id][lane * 4 + 2] = o2;
    sm_o[warp_id][lane * 4 + 3] = o3;
    __syncthreads();

    int d = threadIdx.x;
    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            m_max = fmaxf(m_max, sm_m[w]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            float fac = expf(sm_m[w] - m_max);
            l_tot += sm_l[w] * fac;
            o_tot += sm_o[w][d] * fac;
        }
    }
    size_t p_idx = static_cast<size_t>(h * n_splits + sp);
    part_o[p_idx * 128 + d] = o_tot;
    if (d == 0) {
        part_ml[p_idx * 2 + 0] = m_max;
        part_ml[p_idx * 2 + 1] = l_tot;
    }
}

extern "C" __global__ void door3_c2_readout_t1_merge(
    const float *__restrict__ part_o,   // (num_heads, n_splits, 128)
    const float *__restrict__ part_ml,  // (num_heads, n_splits, 2)
    float *__restrict__ attn_c2_out,    // (num_heads, 128)
    float *__restrict__ lse_c2_out,     // (num_heads,)
    int n_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_s = part_ml[(h * n_splits + sp) * 2 + 1];
        if (l_s > 0.0f) {
            m_max = fmaxf(m_max, part_ml[(h * n_splits + sp) * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_s = part_ml[(h * n_splits + sp) * 2 + 1];
        if (l_s > 0.0f) {
            float m_s = part_ml[(h * n_splits + sp) * 2 + 0];
            float fac = expf(m_s - m_max);
            l_tot += l_s * fac;
            o_tot += part_o[(h * n_splits + sp) * 128 + d] * fac;
        }
    }
    attn_c2_out[h * 128 + d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (d == 0) {
        lse_c2_out[h] = m_max + logf(fmaxf(l_tot, 1e-38f));
    }
}

// ============================================================================
// Phase 2B Fused T=1 Decode Kernels (zero Python/alloc overhead across 32 layers)
// ============================================================================

extern "C" __global__ void door1_clamp_f16(
    __half *__restrict__ x,
    float thresh,
    float median_norm,
    int cayley_mode,
    int H
) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int nw = blockDim.x >> 5;
    __shared__ float sm[8];

    // Pass 1: overflow-proof max-abs
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__half2float(x[i])));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, d));
    }
    if (lane == 0) sm[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float m_tot = (lane < nw) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            m_tot = fmaxf(m_tot, __shfl_xor_sync(0xFFFFFFFFu, m_tot, d));
        }
        if (lane == 0) sm[0] = fmaxf(m_tot, 1e-8f);
    }
    __syncthreads();
    float max_abs = sm[0];
    float inv_max = 1.0f / max_abs;
    __syncthreads();

    // Pass 2: rescaled norm sq
    float sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __half2float(x[i]) * inv_max;
        sq += v * v;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) sm[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < nw) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
        }
        if (lane == 0) {
            float norm = max_abs * sqrtf(fmaxf(tot, 1e-16f));
            float sc = 1.0f;
            if (norm > thresh) {
                if (cayley_mode == 1) {
                    float u = fminf(1.0f, fmaxf(0.0f, thresh / norm));
                    float c_sin = (2.0f * u) / (1.0f + u * u);
                    float r_tgt = fmaxf(median_norm, 1e-4f) * (1.0f + c_sin);
                    sc = r_tgt / norm;
                } else {
                    sc = thresh / norm;
                }
            }
            sm[0] = sc;
        }
    }
    __syncthreads();
    float scale = sm[0];
    if (scale < 1.0f) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            x[i] = __float2half_rn(__half2float(x[i]) * scale);
        }
    }
}

extern "C" __global__ void rms_norm_f16(
    const __half *__restrict__ x,
    __half *__restrict__ out,
    float eps,
    int H
) {
    float sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __half2float(x[i]);
        sq += v * v;
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float sm[8];
    if (lane == 0) sm[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
        }
        if (lane == 0) {
            sm[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    float rstd = sm[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        out[i] = __float2half_rn(__half2float(x[i]) * rstd);
    }
}

extern "C" __global__ void add_rms_norm_f16(
    __half *__restrict__ x_resid,
    const __half *__restrict__ delta,
    __half *__restrict__ norm_out,
    float eps,
    int H
) {
    float sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float sum_v = __half2float(x_resid[i]) + __half2float(delta[i]);
        __half sum_h = __float2half_rn(sum_v);
        x_resid[i] = sum_h;
        float sum_q = __half2float(sum_h);
        sq += sum_q * sum_q;
    }
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float sm[8];
    if (lane == 0) sm[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
        }
        if (lane == 0) {
            sm[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    float rstd = sm[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        norm_out[i] = __float2half_rn(__half2float(x_resid[i]) * rstd);
    }
}

extern "C" __global__ void vec_add_f16(
    __half *__restrict__ x_resid,
    const __half *__restrict__ delta,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        x_resid[i] = __float2half_rn(__half2float(x_resid[i]) + __half2float(delta[i]));
    }
}

extern "C" __global__ void fused_j_swiglu_mul_f16(
    const __half *__restrict__ gate,
    const __half *__restrict__ up,
    __half *__restrict__ out,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float g = __half2float(gate[i]);
        float u = __half2float(up[i]);
        float act = 0.5f * g + 0.5f * g * tanhf(0.5f * g);
        out[i] = __float2half_rn(act * u);
    }
}

// Grid: num_heads, Block: 64 threads (pair d, d+64 inside head_dim=128)
extern "C" __global__ void fused_rope_and_store_t1(
    __half *__restrict__ q_buf,         // (num_heads, 128)
    const __half *__restrict__ k_pre,   // (num_kv, 128)
    const __half *__restrict__ v_pre,   // (num_kv, 128)
    const float *__restrict__ inv_freq, // (64,)
    __half *__restrict__ k_sink,        // (num_kv, sink_cap, 128) or nullptr
    __half *__restrict__ v_sink,        // (num_kv, sink_cap, 128) or nullptr
    __half *__restrict__ k_win,         // (num_kv, max_win, 128)
    __half *__restrict__ kp_win,        // (num_kv, max_win, 128)
    __half *__restrict__ v_win,         // (num_kv, max_win, 128)
    float *__restrict__ imp_win,        // (num_kv, max_win) or nullptr
    int pos,
    int num_kv,
    int n_win,
    int max_win,
    int sink_cap,
    int use_imp
) {
    int h = blockIdx.x;
    int d = threadIdx.x;  // 0..63
    float freq = static_cast<float>(pos) * inv_freq[d];
    float s, c;
    __sincosf(freq, &s, &c);

    int q_base = h * 128;
    float q1 = __half2float(q_buf[q_base + d]);
    float q2 = __half2float(q_buf[q_base + d + 64]);
    q_buf[q_base + d]      = __float2half_rn(q1 * c - q2 * s);
    q_buf[q_base + d + 64] = __float2half_rn(q2 * c + q1 * s);

    if (h < num_kv) {
        int kv = h;
        float kp1 = __half2float(k_pre[kv * 128 + d]);
        float kp2 = __half2float(k_pre[kv * 128 + d + 64]);
        __half kr1 = __float2half_rn(kp1 * c - kp2 * s);
        __half kr2 = __float2half_rn(kp2 * c + kp1 * s);
        __half v1 = v_pre[kv * 128 + d];
        __half v2 = v_pre[kv * 128 + d + 64];

        size_t w_off = (static_cast<size_t>(kv) * max_win + n_win) * 128;
        kp_win[w_off + d]      = k_pre[kv * 128 + d];
        kp_win[w_off + d + 64] = k_pre[kv * 128 + d + 64];
        k_win[w_off + d]       = kr1;
        k_win[w_off + d + 64]  = kr2;
        v_win[w_off + d]       = v1;
        v_win[w_off + d + 64]  = v2;

        if (use_imp && d == 0) {
            imp_win[static_cast<size_t>(kv) * max_win + n_win] = 0.0f;
        }
        if (sink_cap > 0 && pos < sink_cap) {
            size_t s_off = (static_cast<size_t>(kv) * sink_cap + pos) * 128;
            k_sink[s_off + d]      = kr1;
            k_sink[s_off + d + 64] = kr2;
            v_sink[s_off + d]      = v1;
            v_sink[s_off + d + 64] = v2;
        }
    }
}

// Grid: num_heads, Block: 128 (4 warps). Reads sink[0..n_miss) + k_win[s_loc_off..n_win] inclusive (n_att_win tokens).
// Stores FP32 attn_loc(H,128) & lse_loc(H), plus atomically updates imp_win[kv, s_loc_off..n_win] by w_loc / n_rep.
extern "C" __global__ void fused_local_gqa_t1(
    const __half *__restrict__ q_f16,    // (num_heads, 128)
    const __half *__restrict__ k_sink,   // (num_kv, sink_cap, 128) or nullptr
    const __half *__restrict__ v_sink,   // (num_kv, sink_cap, 128) or nullptr
    const __half *__restrict__ k_win,    // (num_kv, max_win, 128)
    const __half *__restrict__ v_win,    // (num_kv, max_win, 128)
    float *__restrict__ imp_win,         // (num_kv, max_win) or nullptr
    float *__restrict__ attn_loc_out,    // (num_heads, 128)
    float *__restrict__ lse_loc_out,     // (num_heads,)
    int n_rep,
    int max_win,
    int sink_cap,
    int n_miss,
    int s_loc_off,
    int n_att_win,
    int use_imp
) {
    int h = blockIdx.x;
    int kv_h = h / n_rep;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    uint2 q_u2 = __ldg(reinterpret_cast<const uint2 *>(q_f16 + h * 128 + lane * 4));
    __half2 q01 = *reinterpret_cast<const __half2 *>(&q_u2.x);
    __half2 q23 = *reinterpret_cast<const __half2 *>(&q_u2.y);
    float q0 = __low2float(q01), q1 = __high2float(q01);
    float q2 = __low2float(q23), q3 = __high2float(q23);

    const float scale = 0.08838834764831845f;
    const __half *ks_base = (sink_cap > 0) ? (k_sink + static_cast<size_t>(kv_h) * sink_cap * 128 + lane * 4) : nullptr;
    const __half *vs_base = (sink_cap > 0) ? (v_sink + static_cast<size_t>(kv_h) * sink_cap * 128 + lane * 4) : nullptr;
    const __half *kw_base = k_win + (static_cast<size_t>(kv_h) * max_win + s_loc_off) * 128 + lane * 4;
    const __half *vw_base = v_win + (static_cast<size_t>(kv_h) * max_win + s_loc_off) * 128 + lane * 4;

    int total_att = n_miss + n_att_win;
    __shared__ float sm_scores[1028];

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int j = warp_id; j < total_att; j += 4) {
        const __half *kp = (j < n_miss)
            ? (ks_base + static_cast<size_t>(j) * 128)
            : (kw_base + static_cast<size_t>(j - n_miss) * 128);
        const __half *vp = (j < n_miss)
            ? (vs_base + static_cast<size_t>(j) * 128)
            : (vw_base + static_cast<size_t>(j - n_miss) * 128);

        uint2 k_u2 = __ldg(reinterpret_cast<const uint2 *>(kp));
        __half2 k01 = *reinterpret_cast<const __half2 *>(&k_u2.x);
        __half2 k23 = *reinterpret_cast<const __half2 *>(&k_u2.y);
        float dot = q0 * __low2float(k01) + q1 * __high2float(k01) +
                    q2 * __low2float(k23) + q3 * __high2float(k23);
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, delta);
        }
        float score = dot * scale;
        if (lane == 0 && j < 1028) {
            sm_scores[j] = score;
        }

        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p_s = expf(score - m_new);
        l_w = l_w * alpha + p_s;

        uint2 v_u2 = __ldg(reinterpret_cast<const uint2 *>(vp));
        __half2 v01 = *reinterpret_cast<const __half2 *>(&v_u2.x);
        __half2 v23 = *reinterpret_cast<const __half2 *>(&v_u2.y);
        o0 = o0 * alpha + p_s * __low2float(v01);
        o1 = o1 * alpha + p_s * __high2float(v01);
        o2 = o2 * alpha + p_s * __low2float(v23);
        o3 = o3 * alpha + p_s * __high2float(v23);
        m_w = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    sm_o[warp_id][lane * 4 + 0] = o0;
    sm_o[warp_id][lane * 4 + 1] = o1;
    sm_o[warp_id][lane * 4 + 2] = o2;
    sm_o[warp_id][lane * 4 + 3] = o3;
    __syncthreads();

    int d = threadIdx.x;
    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            float fac = expf(sm_m[w] - m_max);
            l_tot += sm_l[w] * fac;
            o_tot += sm_o[w][d] * fac;
        }
    }
    float lse_final = m_max + logf(fmaxf(l_tot, 1e-38f));
    attn_loc_out[h * 128 + d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (d == 0) {
        lse_loc_out[h] = lse_final;
    }

    if (use_imp && total_att <= 1028) {
        float inv_nrep = 1.0f / static_cast<float>(n_rep);
        float *imp_dst = imp_win + static_cast<size_t>(kv_h) * max_win + s_loc_off;
        for (int j = d; j < n_att_win; j += 128) {
            float w_loc = expf(sm_scores[n_miss + j] - lse_final) * inv_nrep;
            atomicAdd(&imp_dst[j], w_loc);
        }
    }
}

extern "C" __global__ void door3_c2_readout_t1_merge_combine_f16(
    const float *__restrict__ part_o,    // (num_heads, n_splits, 128) or nullptr
    const float *__restrict__ part_ml,   // (num_heads, n_splits, 2) or nullptr
    const float *__restrict__ attn_loc,  // (num_heads, 128)
    const float *__restrict__ lse_loc,   // (num_heads,)
    __half *__restrict__ o_in_f16,       // (num_heads * 128)
    int n_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    float al = attn_loc[h * 128 + d];
    if (n_splits <= 0) {
        o_in_f16[h * 128 + d] = __float2half_rn(al);
        return;
    }
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_s = part_ml[(h * n_splits + sp) * 2 + 1];
        if (l_s > 0.0f) {
            m_max = fmaxf(m_max, part_ml[(h * n_splits + sp) * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l_s = part_ml[(h * n_splits + sp) * 2 + 1];
        if (l_s > 0.0f) {
            float m_s = part_ml[(h * n_splits + sp) * 2 + 0];
            float fac = expf(m_s - m_max);
            l_tot += l_s * fac;
            o_tot += part_o[(h * n_splits + sp) * 128 + d] * fac;
        }
    }
    float ac2 = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    float lc2 = m_max + logf(fmaxf(l_tot, 1e-38f));
    float sig = 1.0f / (1.0f + expf(lse_loc[h] - lc2));
    o_in_f16[h * 128 + d] = __float2half_rn(al + sig * (ac2 - al));
}
