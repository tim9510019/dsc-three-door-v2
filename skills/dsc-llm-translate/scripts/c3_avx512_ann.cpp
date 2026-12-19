// AVX-512 VNNI + Two-Stage Coarse-to-Fine ANN C3 Scan Engine (Direction 10i)
// Built for AMD Zen 5 / Zen 4 (Threadripper 9970X) with OpenMP + C-ABI.

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kHeadDim = 128;
constexpr int kTilePairs = 16;
constexpr int kTileToks = 32;
constexpr float kInvSqrt128 = 0.08838834764831844f; // 1.0 / sqrt(128.0)

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float mimic_bf16_f32(float x) {
    return bf16_to_f32(f32_to_bf16_rne(x));
}

static inline __m512 mimic_bf16_m512(__m512 x) {
    // Vectorized RNE float32 -> bf16 -> float32 (exact match to scalar f32_to_bf16_rne for normal/zero/inf)
    __m512i u = _mm512_castps_si512(x);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i round_bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    __m512i rounded = _mm512_add_epi32(u, round_bias);
    __m512i masked = _mm512_and_si512(rounded, _mm512_set1_epi32(static_cast<int32_t>(0xFFFF0000u)));
    return _mm512_castsi512_ps(masked);
}

static inline __m512 bf16x16_to_m512(const uint16_t* ptr) {
    __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    __m512i u = _mm512_cvtepu16_epi32(h);
    u = _mm512_slli_epi32(u, 16);
    return _mm512_castsi512_ps(u);
}

// In-place 16x16 int32 transpose: input r[row] has 16 cols; output r[col] has 16 rows.
static inline void transpose_16x16_epi32(__m512i r[16]) {
    __m512i t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    __m512i u[16];
    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm512_unpacklo_epi64(t[g + 0], t[g + 2]);
        u[g + 1] = _mm512_unpackhi_epi64(t[g + 0], t[g + 2]);
        u[g + 2] = _mm512_unpacklo_epi64(t[g + 1], t[g + 3]);
        u[g + 3] = _mm512_unpackhi_epi64(t[g + 1], t[g + 3]);
    }
    for (int c4 = 0; c4 < 4; ++c4) {
        __m512i v0 = u[0 + c4];
        __m512i v1 = u[4 + c4];
        __m512i v2 = u[8 + c4];
        __m512i v3 = u[12 + c4];
        __m512i w0 = _mm512_shuffle_i32x4(v0, v1, 0x44);
        __m512i w1 = _mm512_shuffle_i32x4(v0, v1, 0xEE);
        __m512i w2 = _mm512_shuffle_i32x4(v2, v3, 0x44);
        __m512i w3 = _mm512_shuffle_i32x4(v2, v3, 0xEE);
        r[c4 + 0] = _mm512_shuffle_i32x4(w0, w2, 0x88);
        r[c4 + 4] = _mm512_shuffle_i32x4(w0, w2, 0xDD);
        r[c4 + 8] = _mm512_shuffle_i32x4(w1, w3, 0x88);
        r[c4 + 12] = _mm512_shuffle_i32x4(w1, w3, 0xDD);
    }
}

// Load 16 pairs x 128 int8 bytes into K16[32] (each __m512i has 4 consecutive int8 bytes for 16 pairs).
static inline void load_kp_tile_transposed(const int8_t* kp_base, int64_t valid_p, __m512i K16[32], __m512i* ksum_out) {
    __m512i r0[16], r1[16];
    if (valid_p == 16) {
        for (int p = 0; p < 16; ++p) {
            const int8_t* row = kp_base + p * kHeadDim;
            r0[p] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
            r1[p] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 64));
        }
    } else {
        __m512i zero = _mm512_setzero_si512();
        for (int p = 0; p < 16; ++p) {
            if (p < valid_p) {
                const int8_t* row = kp_base + p * kHeadDim;
                r0[p] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
                r1[p] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 64));
            } else {
                r0[p] = zero;
                r1[p] = zero;
            }
        }
    }
    transpose_16x16_epi32(r0);
    transpose_16x16_epi32(r1);
    for (int i = 0; i < 16; ++i) {
        K16[i] = r0[i];
        K16[16 + i] = r1[i];
    }
    if (ksum_out != nullptr) {
        __m512i ones = _mm512_set1_epi8(1);
        __m512i ks = _mm512_setzero_si512();
        for (int d4 = 0; d4 < 32; ++d4) {
            ks = _mm512_dpbusd_epi32(ks, ones, K16[d4]);
        }
        *ksum_out = ks;
    }
}

// Load 16 pairs x 64 uint8 packed int4 bytes, unpack to hi[16], lo[16] (uint8 in [0..15] per byte),
// and compute group sums usum0 (g0 = 0..63 or 0..127) and usum1 (g1 = 64..127 if km_group == 64).
static inline void load_km_int4_tile_transposed(
    const uint8_t* km_base,
    int64_t valid_p,
    int km_group,
    __m512i hi[16],
    __m512i lo[16],
    __m512i* usum0_out,
    __m512i* usum1_out) {
    __m512i r[16];
    if (valid_p == 16) {
        for (int p = 0; p < 16; ++p) {
            r[p] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(km_base + p * 64));
        }
    } else {
        __m512i zero = _mm512_setzero_si512();
        for (int p = 0; p < 16; ++p) {
            r[p] = (p < valid_p) ? _mm512_loadu_si512(reinterpret_cast<const __m512i*>(km_base + p * 64)) : zero;
        }
    }
    transpose_16x16_epi32(r);
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512i ones = _mm512_set1_epi8(1);
    __m512i u0 = _mm512_setzero_si512();
    __m512i u1 = _mm512_setzero_si512();
    for (int j = 0; j < 8; ++j) {
        hi[j] = _mm512_and_si512(_mm512_srli_epi32(r[j], 4), mask0f);
        lo[j] = _mm512_and_si512(r[j], mask0f);
        u0 = _mm512_dpbusd_epi32(u0, ones, hi[j]);
        u0 = _mm512_dpbusd_epi32(u0, ones, lo[j]);
    }
    for (int j = 8; j < 16; ++j) {
        hi[j] = _mm512_and_si512(_mm512_srli_epi32(r[j], 4), mask0f);
        lo[j] = _mm512_and_si512(r[j], mask0f);
        if (km_group == 64) {
            u1 = _mm512_dpbusd_epi32(u1, ones, hi[j]);
            u1 = _mm512_dpbusd_epi32(u1, ones, lo[j]);
        } else {
            u0 = _mm512_dpbusd_epi32(u0, ones, hi[j]);
            u0 = _mm512_dpbusd_epi32(u0, ones, lo[j]);
        }
    }
    *usum0_out = u0;
    *usum1_out = u1;
}

// Compute dot(q_r, kp_tile) * s_q * s_kp + dot(q_r, km_tile) * s_q * s_km (for sp, sm separately) for one row r.
struct TilePacked {
    __m512i kp16[32];
    __m512i ksum;
    __m512 s_kp;

    // km_mode == 0 (int8)
    __m512i km_i8_16[32];
    __m512i kmsum;

    // km_mode == 1 (int4)
    __m512i hi[16];
    __m512i lo[16];
    __m512i usum0;
    __m512i usum1;

    __m512 s_km0;
    __m512 s_km1;

    // Valid token masks for pos0 (even token in pair) and pos1 (odd token in pair)
    __mmask16 mask0;
    __mmask16 mask1;
    int valid_p;
};

static inline void prepare_tile(
    const int8_t* kp_c,
    const uint16_t* kp_sc_c,
    const uint8_t* km_c,
    const uint16_t* km_sc_c,
    const int32_t* pos_c,
    int64_t p_start,
    int64_t n_p_c,
    int km_mode,
    int km_group,
    TilePacked& tp) {
    int valid_p = static_cast<int>(std::min<int64_t>(kTilePairs, n_p_c - p_start));
    tp.valid_p = valid_p;

    load_kp_tile_transposed(kp_c + p_start * kHeadDim, valid_p, tp.kp16, &tp.ksum);

    uint16_t kp_sc_arr[16] = {0};
    uint16_t km_sc0_arr[16] = {0};
    uint16_t km_sc1_arr[16] = {0};
    uint16_t m0 = 0;
    uint16_t m1 = 0;
    const int n_g = (km_mode == 0) ? 1 : (kHeadDim / km_group);
    const int32_t* pos_ptr = pos_c + p_start * 2;
    const uint16_t* kp_sc_ptr = kp_sc_c + p_start;
    const uint16_t* km_sc_ptr = km_sc_c + p_start * n_g;

    for (int p = 0; p < valid_p; ++p) {
        kp_sc_arr[p] = kp_sc_ptr[p];
        if (n_g == 1) {
            km_sc0_arr[p] = km_sc_ptr[p];
        } else {
            km_sc0_arr[p] = km_sc_ptr[p * 2 + 0];
            km_sc1_arr[p] = km_sc_ptr[p * 2 + 1];
        }
        if (pos_ptr[p * 2 + 0] >= 0) m0 |= static_cast<uint16_t>(1u << p);
        if (pos_ptr[p * 2 + 1] >= 0) m1 |= static_cast<uint16_t>(1u << p);
    }
    tp.s_kp = bf16x16_to_m512(kp_sc_arr);
    tp.s_km0 = bf16x16_to_m512(km_sc0_arr);
    tp.s_km1 = (n_g == 2) ? bf16x16_to_m512(km_sc1_arr) : _mm512_setzero_ps();
    tp.mask0 = static_cast<__mmask16>(m0);
    tp.mask1 = static_cast<__mmask16>(m1);

    if (km_mode == 0) {
        load_kp_tile_transposed(reinterpret_cast<const int8_t*>(km_c) + p_start * kHeadDim, valid_p, tp.km_i8_16, &tp.kmsum);
    } else {
        load_km_int4_tile_transposed(km_c + p_start * 64, valid_p, km_group, tp.hi, tp.lo, &tp.usum0, &tp.usum1);
    }
}

static inline void score_row_tile(
    const TilePacked& tp,
    const uint8_t* q_u8_h,
    const float* s_q_h,
    const int32_t* qsum_g_h,
    const uint32_t* qhi4_h,
    const uint32_t* qlo4_h,
    int r,
    int q_terms,
    int km_mode,
    int km_group,
    int mimic_bf16,
    __m512* s0_out,
    __m512* s1_out) {
    __m512 sp = _mm512_setzero_ps();
    __m512 sm = _mm512_setzero_ps();
    __m512i c128_ksum = _mm512_slli_epi32(tp.ksum, 7);

    for (int qt = 0; qt < q_terms; ++qt) {
        int q_idx = r * q_terms + qt;
        const int32_t* qw = reinterpret_cast<const int32_t*>(q_u8_h + q_idx * kHeadDim);
        __m512i acc_kp0 = _mm512_setzero_si512();
        __m512i acc_kp1 = _mm512_setzero_si512();
        for (int d4 = 0; d4 < 16; ++d4) {
            acc_kp0 = _mm512_dpbusd_epi32(acc_kp0, _mm512_set1_epi32(qw[d4]), tp.kp16[d4]);
            acc_kp1 = _mm512_dpbusd_epi32(acc_kp1, _mm512_set1_epi32(qw[16 + d4]), tp.kp16[16 + d4]);
        }
        __m512i acc_kp = _mm512_add_epi32(acc_kp0, acc_kp1);
        __m512 dot_kp = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc_kp, c128_ksum));
        __m512 sq = _mm512_set1_ps(s_q_h[q_idx]);
        sp = _mm512_fmadd_ps(_mm512_mul_ps(sq, tp.s_kp), dot_kp, sp);

        if (km_mode == 0) {
            __m512i acc_km0 = _mm512_setzero_si512();
            __m512i acc_km1 = _mm512_setzero_si512();
            for (int d4 = 0; d4 < 16; ++d4) {
                acc_km0 = _mm512_dpbusd_epi32(acc_km0, _mm512_set1_epi32(qw[d4]), tp.km_i8_16[d4]);
                acc_km1 = _mm512_dpbusd_epi32(acc_km1, _mm512_set1_epi32(qw[16 + d4]), tp.km_i8_16[16 + d4]);
            }
            __m512i acc_km = _mm512_add_epi32(acc_km0, acc_km1);
            __m512 dot_km = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc_km, _mm512_slli_epi32(tp.kmsum, 7)));
            sm = _mm512_fmadd_ps(_mm512_mul_ps(sq, tp.s_km0), dot_km, sm);
        } else {
            const uint32_t* qhi = qhi4_h + q_idx * 16;
            const uint32_t* qlo = qlo4_h + q_idx * 16;
            __m512i acc_g0 = _mm512_setzero_si512();
            __m512i acc_g1 = _mm512_setzero_si512();
            for (int j = 0; j < 8; ++j) {
                acc_g0 = _mm512_dpbusd_epi32(acc_g0, _mm512_set1_epi32(static_cast<int32_t>(qhi[j])), tp.hi[j]);
                acc_g0 = _mm512_dpbusd_epi32(acc_g0, _mm512_set1_epi32(static_cast<int32_t>(qlo[j])), tp.lo[j]);
            }
            if (km_group == 64) {
                for (int j = 8; j < 16; ++j) {
                    acc_g1 = _mm512_dpbusd_epi32(acc_g1, _mm512_set1_epi32(static_cast<int32_t>(qhi[j])), tp.hi[j]);
                    acc_g1 = _mm512_dpbusd_epi32(acc_g1, _mm512_set1_epi32(static_cast<int32_t>(qlo[j])), tp.lo[j]);
                }
                int32_t qs0 = 8 * qsum_g_h[q_idx * 2 + 0];
                int32_t qs1 = 8 * qsum_g_h[q_idx * 2 + 1];
                __m512i sub0 = _mm512_add_epi32(_mm512_slli_epi32(tp.usum0, 7), _mm512_set1_epi32(qs0));
                __m512i sub1 = _mm512_add_epi32(_mm512_slli_epi32(tp.usum1, 7), _mm512_set1_epi32(qs1));
                __m512 dg0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc_g0, sub0));
                __m512 dg1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc_g1, sub1));
                __m512 term = _mm512_fmadd_ps(tp.s_km0, dg0, _mm512_mul_ps(tp.s_km1, dg1));
                sm = _mm512_fmadd_ps(sq, term, sm);
            } else {
                for (int j = 8; j < 16; ++j) {
                    acc_g0 = _mm512_dpbusd_epi32(acc_g0, _mm512_set1_epi32(static_cast<int32_t>(qhi[j])), tp.hi[j]);
                    acc_g0 = _mm512_dpbusd_epi32(acc_g0, _mm512_set1_epi32(static_cast<int32_t>(qlo[j])), tp.lo[j]);
                }
                int32_t qs0 = 8 * (qsum_g_h[q_idx * 2 + 0] + qsum_g_h[q_idx * 2 + 1]);
                __m512i sub0 = _mm512_add_epi32(_mm512_slli_epi32(tp.usum0, 7), _mm512_set1_epi32(qs0));
                __m512 dg0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc_g0, sub0));
                sm = _mm512_fmadd_ps(_mm512_mul_ps(sq, tp.s_km0), dg0, sm);
            }
        }
    }

    __m512 sc = _mm512_set1_ps(kInvSqrt128);
    __m512 s0 = _mm512_mul_ps(_mm512_add_ps(sp, sm), sc);
    __m512 s1 = _mm512_mul_ps(_mm512_sub_ps(sp, sm), sc);
    if (mimic_bf16) {
        s0 = mimic_bf16_m512(s0);
        s1 = mimic_bf16_m512(s1);
    }
    *s0_out = s0;
    *s1_out = s1;
}

// 4-row batched scoring to reuse loaded TilePacked in L1 and hide dpbusd latency.
static inline void score_4rows_tile(
    const TilePacked& tp,
    const uint8_t* q_u8_h,
    const float* s_q_h,
    const int32_t* qsum_g_h,
    const uint32_t* qhi4_h,
    const uint32_t* qlo4_h,
    int r0,
    int q_terms,
    int km_mode,
    int km_group,
    int mimic_bf16,
    __m512 s0_out[4],
    __m512 s1_out[4]) {
    __m512 sp[4];
    __m512 sm[4];
    for (int k = 0; k < 4; ++k) {
        sp[k] = _mm512_setzero_ps();
        sm[k] = _mm512_setzero_ps();
    }
    __m512i c128_ksum = _mm512_slli_epi32(tp.ksum, 7);

    for (int qt = 0; qt < q_terms; ++qt) {
        const int32_t* qw0 = reinterpret_cast<const int32_t*>(q_u8_h + ((r0 + 0) * q_terms + qt) * kHeadDim);
        const int32_t* qw1 = reinterpret_cast<const int32_t*>(q_u8_h + ((r0 + 1) * q_terms + qt) * kHeadDim);
        const int32_t* qw2 = reinterpret_cast<const int32_t*>(q_u8_h + ((r0 + 2) * q_terms + qt) * kHeadDim);
        const int32_t* qw3 = reinterpret_cast<const int32_t*>(q_u8_h + ((r0 + 3) * q_terms + qt) * kHeadDim);

        __m512i akp0 = _mm512_setzero_si512();
        __m512i akp1 = _mm512_setzero_si512();
        __m512i akp2 = _mm512_setzero_si512();
        __m512i akp3 = _mm512_setzero_si512();
        for (int d4 = 0; d4 < 32; ++d4) {
            __m512i kv = tp.kp16[d4];
            akp0 = _mm512_dpbusd_epi32(akp0, _mm512_set1_epi32(qw0[d4]), kv);
            akp1 = _mm512_dpbusd_epi32(akp1, _mm512_set1_epi32(qw1[d4]), kv);
            akp2 = _mm512_dpbusd_epi32(akp2, _mm512_set1_epi32(qw2[d4]), kv);
            akp3 = _mm512_dpbusd_epi32(akp3, _mm512_set1_epi32(qw3[d4]), kv);
        }
        __m512i akp[4] = {akp0, akp1, akp2, akp3};
        for (int k = 0; k < 4; ++k) {
            __m512 dot_kp = _mm512_cvtepi32_ps(_mm512_sub_epi32(akp[k], c128_ksum));
            __m512 sq = _mm512_set1_ps(s_q_h[(r0 + k) * q_terms + qt]);
            sp[k] = _mm512_fmadd_ps(_mm512_mul_ps(sq, tp.s_kp), dot_kp, sp[k]);
        }

        if (km_mode == 0) {
            __m512i akm0 = _mm512_setzero_si512();
            __m512i akm1 = _mm512_setzero_si512();
            __m512i akm2 = _mm512_setzero_si512();
            __m512i akm3 = _mm512_setzero_si512();
            for (int d4 = 0; d4 < 32; ++d4) {
                __m512i kv = tp.km_i8_16[d4];
                akm0 = _mm512_dpbusd_epi32(akm0, _mm512_set1_epi32(qw0[d4]), kv);
                akm1 = _mm512_dpbusd_epi32(akm1, _mm512_set1_epi32(qw1[d4]), kv);
                akm2 = _mm512_dpbusd_epi32(akm2, _mm512_set1_epi32(qw2[d4]), kv);
                akm3 = _mm512_dpbusd_epi32(akm3, _mm512_set1_epi32(qw3[d4]), kv);
            }
            __m512i c128_kmsum = _mm512_slli_epi32(tp.kmsum, 7);
            __m512i akm[4] = {akm0, akm1, akm2, akm3};
            for (int k = 0; k < 4; ++k) {
                __m512 dot_km = _mm512_cvtepi32_ps(_mm512_sub_epi32(akm[k], c128_kmsum));
                __m512 sq = _mm512_set1_ps(s_q_h[(r0 + k) * q_terms + qt]);
                sm[k] = _mm512_fmadd_ps(_mm512_mul_ps(sq, tp.s_km0), dot_km, sm[k]);
            }
        } else {
            const uint32_t* qhi0 = qhi4_h + ((r0 + 0) * q_terms + qt) * 16;
            const uint32_t* qlo0 = qlo4_h + ((r0 + 0) * q_terms + qt) * 16;
            const uint32_t* qhi1 = qhi4_h + ((r0 + 1) * q_terms + qt) * 16;
            const uint32_t* qlo1 = qlo4_h + ((r0 + 1) * q_terms + qt) * 16;
            const uint32_t* qhi2 = qhi4_h + ((r0 + 2) * q_terms + qt) * 16;
            const uint32_t* qlo2 = qlo4_h + ((r0 + 2) * q_terms + qt) * 16;
            const uint32_t* qhi3 = qhi4_h + ((r0 + 3) * q_terms + qt) * 16;
            const uint32_t* qlo3 = qlo4_h + ((r0 + 3) * q_terms + qt) * 16;

            __m512i g0_0 = _mm512_setzero_si512(), g0_1 = _mm512_setzero_si512();
            __m512i g0_2 = _mm512_setzero_si512(), g0_3 = _mm512_setzero_si512();
            for (int j = 0; j < 8; ++j) {
                __m512i hv = tp.hi[j], lv = tp.lo[j];
                g0_0 = _mm512_dpbusd_epi32(g0_0, _mm512_set1_epi32(static_cast<int32_t>(qhi0[j])), hv);
                g0_0 = _mm512_dpbusd_epi32(g0_0, _mm512_set1_epi32(static_cast<int32_t>(qlo0[j])), lv);
                g0_1 = _mm512_dpbusd_epi32(g0_1, _mm512_set1_epi32(static_cast<int32_t>(qhi1[j])), hv);
                g0_1 = _mm512_dpbusd_epi32(g0_1, _mm512_set1_epi32(static_cast<int32_t>(qlo1[j])), lv);
                g0_2 = _mm512_dpbusd_epi32(g0_2, _mm512_set1_epi32(static_cast<int32_t>(qhi2[j])), hv);
                g0_2 = _mm512_dpbusd_epi32(g0_2, _mm512_set1_epi32(static_cast<int32_t>(qlo2[j])), lv);
                g0_3 = _mm512_dpbusd_epi32(g0_3, _mm512_set1_epi32(static_cast<int32_t>(qhi3[j])), hv);
                g0_3 = _mm512_dpbusd_epi32(g0_3, _mm512_set1_epi32(static_cast<int32_t>(qlo3[j])), lv);
            }
            if (km_group == 64) {
                __m512i g1_0 = _mm512_setzero_si512(), g1_1 = _mm512_setzero_si512();
                __m512i g1_2 = _mm512_setzero_si512(), g1_3 = _mm512_setzero_si512();
                for (int j = 8; j < 16; ++j) {
                    __m512i hv = tp.hi[j], lv = tp.lo[j];
                    g1_0 = _mm512_dpbusd_epi32(g1_0, _mm512_set1_epi32(static_cast<int32_t>(qhi0[j])), hv);
                    g1_0 = _mm512_dpbusd_epi32(g1_0, _mm512_set1_epi32(static_cast<int32_t>(qlo0[j])), lv);
                    g1_1 = _mm512_dpbusd_epi32(g1_1, _mm512_set1_epi32(static_cast<int32_t>(qhi1[j])), hv);
                    g1_1 = _mm512_dpbusd_epi32(g1_1, _mm512_set1_epi32(static_cast<int32_t>(qlo1[j])), lv);
                    g1_2 = _mm512_dpbusd_epi32(g1_2, _mm512_set1_epi32(static_cast<int32_t>(qhi2[j])), hv);
                    g1_2 = _mm512_dpbusd_epi32(g1_2, _mm512_set1_epi32(static_cast<int32_t>(qlo2[j])), lv);
                    g1_3 = _mm512_dpbusd_epi32(g1_3, _mm512_set1_epi32(static_cast<int32_t>(qhi3[j])), hv);
                    g1_3 = _mm512_dpbusd_epi32(g1_3, _mm512_set1_epi32(static_cast<int32_t>(qlo3[j])), lv);
                }
                __m512i ag0[4] = {g0_0, g0_1, g0_2, g0_3};
                __m512i ag1[4] = {g1_0, g1_1, g1_2, g1_3};
                __m512i u0_128 = _mm512_slli_epi32(tp.usum0, 7);
                __m512i u1_128 = _mm512_slli_epi32(tp.usum1, 7);
                for (int k = 0; k < 4; ++k) {
                    int q_idx = (r0 + k) * q_terms + qt;
                    __m512i sub0 = _mm512_add_epi32(u0_128, _mm512_set1_epi32(8 * qsum_g_h[q_idx * 2 + 0]));
                    __m512i sub1 = _mm512_add_epi32(u1_128, _mm512_set1_epi32(8 * qsum_g_h[q_idx * 2 + 1]));
                    __m512 dg0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(ag0[k], sub0));
                    __m512 dg1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(ag1[k], sub1));
                    __m512 term = _mm512_fmadd_ps(tp.s_km0, dg0, _mm512_mul_ps(tp.s_km1, dg1));
                    sm[k] = _mm512_fmadd_ps(_mm512_set1_ps(s_q_h[q_idx]), term, sm[k]);
                }
            } else {
                for (int j = 8; j < 16; ++j) {
                    __m512i hv = tp.hi[j], lv = tp.lo[j];
                    g0_0 = _mm512_dpbusd_epi32(g0_0, _mm512_set1_epi32(static_cast<int32_t>(qhi0[j])), hv);
                    g0_0 = _mm512_dpbusd_epi32(g0_0, _mm512_set1_epi32(static_cast<int32_t>(qlo0[j])), lv);
                    g0_1 = _mm512_dpbusd_epi32(g0_1, _mm512_set1_epi32(static_cast<int32_t>(qhi1[j])), hv);
                    g0_1 = _mm512_dpbusd_epi32(g0_1, _mm512_set1_epi32(static_cast<int32_t>(qlo1[j])), lv);
                    g0_2 = _mm512_dpbusd_epi32(g0_2, _mm512_set1_epi32(static_cast<int32_t>(qhi2[j])), hv);
                    g0_2 = _mm512_dpbusd_epi32(g0_2, _mm512_set1_epi32(static_cast<int32_t>(qlo2[j])), lv);
                    g0_3 = _mm512_dpbusd_epi32(g0_3, _mm512_set1_epi32(static_cast<int32_t>(qhi3[j])), hv);
                    g0_3 = _mm512_dpbusd_epi32(g0_3, _mm512_set1_epi32(static_cast<int32_t>(qlo3[j])), lv);
                }
                __m512i ag0[4] = {g0_0, g0_1, g0_2, g0_3};
                __m512i u0_128 = _mm512_slli_epi32(tp.usum0, 7);
                for (int k = 0; k < 4; ++k) {
                    int q_idx = (r0 + k) * q_terms + qt;
                    int32_t qs_all = 8 * (qsum_g_h[q_idx * 2 + 0] + qsum_g_h[q_idx * 2 + 1]);
                    __m512i sub0 = _mm512_add_epi32(u0_128, _mm512_set1_epi32(qs_all));
                    __m512 dg0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(ag0[k], sub0));
                    sm[k] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(s_q_h[q_idx]), tp.s_km0), dg0, sm[k]);
                }
            }
        }
    }

    __m512 sc = _mm512_set1_ps(kInvSqrt128);
    for (int k = 0; k < 4; ++k) {
        __m512 s0 = _mm512_mul_ps(_mm512_add_ps(sp[k], sm[k]), sc);
        __m512 s1 = _mm512_mul_ps(_mm512_sub_ps(sp[k], sm[k]), sc);
        if (mimic_bf16) {
            s0 = mimic_bf16_m512(s0);
            s1 = mimic_bf16_m512(s1);
        }
        s0_out[k] = s0;
        s1_out[k] = s1;
    }
}

static inline void accum_stats_mask(__m512 val, __mmask16 m, double* sum_ptr, double* sum2_ptr, double weight) {
    if (m == 0) return;
    __m512 zero = _mm512_setzero_ps();
    __m512 v = _mm512_mask_mov_ps(zero, m, val);
    double s1 = _mm512_reduce_add_ps(v);
    double s2 = _mm512_reduce_add_ps(_mm512_mul_ps(v, v));
    *sum_ptr += weight * s1;
    *sum2_ptr += weight * s2;
}

static inline void interleave_and_store_tokens(
    float* dst,
    int valid_p,
    __m512 z0,
    __m512 z1,
    __mmask16 m0,
    __mmask16 m1) {
    __m512 neg = _mm512_set1_ps(-1e4f);
    __m512 a0 = _mm512_mask_mov_ps(neg, m0, z0);
    __m512 a1 = _mm512_mask_mov_ps(neg, m1, z1);
    float buf0[16], buf1[16];
    _mm512_storeu_ps(buf0, a0);
    _mm512_storeu_ps(buf1, a1);
    for (int p = 0; p < valid_p; ++p) {
        dst[p * 2 + 0] = buf0[p];
        dst[p * 2 + 1] = buf1[p];
    }
}

// Evaluate Pass 2 aggregation over all R rows of one prepared tile.
static inline void eval_tile_pass2(
    const TilePacked& tp,
    const uint8_t* q_u8_h,
    const float* s_q_h,
    const int32_t* qsum_g_h,
    const uint32_t* qhi4_h,
    const uint32_t* qlo4_h,
    int R,
    int n_rep,
    int t_eff,
    int q_terms,
    int km_mode,
    int km_group,
    int mimic_bf16,
    int do_zscore,
    float col_center_beta,
    const float* w_q_h,
    int query_agg_mode,
    int want_cov,
    const float* inv_std_h,
    const float* mu_h,
    float* out_sc_tile,
    float* out_cov_tile) {
    const bool use_col_center = (do_zscore != 0) && (col_center_beta > 0.0f) && (t_eff >= 4);
    const bool use_wq = (do_zscore != 0) && (!use_col_center) && (w_q_h != nullptr);
    const bool need_tok = (query_agg_mode == 1) || (want_cov != 0 && t_eff >= 6);
    const int k_cov = std::min(3, t_eff);

    __m512 neg_inf = _mm512_set1_ps(-1e9f);
    __m512 z_sum0 = _mm512_setzero_ps();
    __m512 z_sum1 = _mm512_setzero_ps();
    __m512 z_max0 = neg_inf;
    __m512 z_max1 = neg_inf;

    if (!need_tok) {
        int r = 0;
        for (; r + 3 < R; r += 4) {
            __m512 s0[4], s1[4];
            score_4rows_tile(tp, q_u8_h, s_q_h, qsum_g_h, qhi4_h, qlo4_h, r, q_terms, km_mode, km_group, mimic_bf16, s0, s1);
            for (int k = 0; k < 4; ++k) {
                __m512 z0 = s0[k], z1 = s1[k];
                if (do_zscore) {
                    __m512 mu = _mm512_set1_ps(mu_h[r + k]);
                    __m512 istd = _mm512_set1_ps(inv_std_h[r + k]);
                    z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                    z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
                }
                if (use_col_center) {
                    z_sum0 = _mm512_add_ps(z_sum0, z0);
                    z_sum1 = _mm512_add_ps(z_sum1, z1);
                } else if (use_wq) {
                    __m512 w = _mm512_set1_ps(w_q_h[r + k]);
                    z0 = _mm512_mul_ps(z0, w);
                    z1 = _mm512_mul_ps(z1, w);
                }
                z_max0 = _mm512_max_ps(z_max0, z0);
                z_max1 = _mm512_max_ps(z_max1, z1);
            }
        }
        for (; r < R; ++r) {
            __m512 z0, z1;
            score_row_tile(tp, q_u8_h, s_q_h, qsum_g_h, qhi4_h, qlo4_h, r, q_terms, km_mode, km_group, mimic_bf16, &z0, &z1);
            if (do_zscore) {
                __m512 mu = _mm512_set1_ps(mu_h[r]);
                __m512 istd = _mm512_set1_ps(inv_std_h[r]);
                z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
            }
            if (use_col_center) {
                z_sum0 = _mm512_add_ps(z_sum0, z0);
                z_sum1 = _mm512_add_ps(z_sum1, z1);
            } else if (use_wq) {
                __m512 w = _mm512_set1_ps(w_q_h[r]);
                z0 = _mm512_mul_ps(z0, w);
                z1 = _mm512_mul_ps(z1, w);
            }
            z_max0 = _mm512_max_ps(z_max0, z0);
            z_max1 = _mm512_max_ps(z_max1, z1);
        }
        if (use_col_center) {
            __m512 inv_r = _mm512_set1_ps(col_center_beta / static_cast<float>(R));
            z_max0 = _mm512_fnmadd_ps(z_sum0, inv_r, z_max0);
            z_max1 = _mm512_fnmadd_ps(z_sum1, inv_r, z_max1);
        }
        interleave_and_store_tokens(out_sc_tile, tp.valid_p, z_max0, z_max1, tp.mask0, tp.mask1);
        return;
    }

    // need_tok == true: iterate t in [0, t_eff) and combine across n_rep heads
    __m512 top1_0 = neg_inf, top2_0 = neg_inf, top3_0 = neg_inf;
    __m512 top1_1 = neg_inf, top2_1 = neg_inf, top3_1 = neg_inf;

    for (int ti = 0; ti < t_eff; ++ti) {
        __m512 zt0 = neg_inf;
        __m512 zt1 = neg_inf;
        for (int rep = 0; rep < n_rep; ++rep) {
            int r = rep * t_eff + ti;
            __m512 z0, z1;
            score_row_tile(tp, q_u8_h, s_q_h, qsum_g_h, qhi4_h, qlo4_h, r, q_terms, km_mode, km_group, mimic_bf16, &z0, &z1);
            if (do_zscore) {
                __m512 mu = _mm512_set1_ps(mu_h[r]);
                __m512 istd = _mm512_set1_ps(inv_std_h[r]);
                z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
            }
            if (use_col_center) {
                z_sum0 = _mm512_add_ps(z_sum0, z0);
                z_sum1 = _mm512_add_ps(z_sum1, z1);
            } else if (use_wq) {
                __m512 w = _mm512_set1_ps(w_q_h[r]);
                z0 = _mm512_mul_ps(z0, w);
                z1 = _mm512_mul_ps(z1, w);
            }
            zt0 = _mm512_max_ps(zt0, z0);
            zt1 = _mm512_max_ps(zt1, z1);
        }
        // Maintain top-3 across t_eff via branchless register insertion network
        __mmask16 g1_0 = _mm512_cmp_ps_mask(zt0, top1_0, _CMP_GT_OQ);
        __mmask16 g2_0 = _mm512_cmp_ps_mask(zt0, top2_0, _CMP_GT_OQ);
        __mmask16 g3_0 = _mm512_cmp_ps_mask(zt0, top3_0, _CMP_GT_OQ);
        top3_0 = _mm512_mask_mov_ps(top3_0, g3_0, zt0);
        top3_0 = _mm512_mask_mov_ps(top3_0, g2_0, top2_0);
        top2_0 = _mm512_mask_mov_ps(top2_0, g2_0, zt0);
        top2_0 = _mm512_mask_mov_ps(top2_0, g1_0, top1_0);
        top1_0 = _mm512_mask_mov_ps(top1_0, g1_0, zt0);

        __mmask16 g1_1 = _mm512_cmp_ps_mask(zt1, top1_1, _CMP_GT_OQ);
        __mmask16 g2_1 = _mm512_cmp_ps_mask(zt1, top2_1, _CMP_GT_OQ);
        __mmask16 g3_1 = _mm512_cmp_ps_mask(zt1, top3_1, _CMP_GT_OQ);
        top3_1 = _mm512_mask_mov_ps(top3_1, g3_1, zt1);
        top3_1 = _mm512_mask_mov_ps(top3_1, g2_1, top2_1);
        top2_1 = _mm512_mask_mov_ps(top2_1, g2_1, zt1);
        top2_1 = _mm512_mask_mov_ps(top2_1, g1_1, top1_1);
        top1_1 = _mm512_mask_mov_ps(top1_1, g1_1, zt1);
    }

    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
    if (use_col_center) {
        __m512 inv_r = _mm512_set1_ps(col_center_beta / static_cast<float>(R));
        c0 = _mm512_mul_ps(z_sum0, inv_r);
        c1 = _mm512_mul_ps(z_sum1, inv_r);
    }
    __m512 zmax0 = _mm512_sub_ps(top1_0, c0);
    __m512 zmax1 = _mm512_sub_ps(top1_1, c1);

    __m512 zcov0 = zmax0, zcov1 = zmax1;
    if (k_cov == 2) {
        zcov0 = _mm512_mul_ps(_mm512_add_ps(top1_0, top2_0), _mm512_set1_ps(0.5f));
        zcov1 = _mm512_mul_ps(_mm512_add_ps(top1_1, top2_1), _mm512_set1_ps(0.5f));
        zcov0 = _mm512_sub_ps(zcov0, c0);
        zcov1 = _mm512_sub_ps(zcov1, c1);
    } else if (k_cov >= 3) {
        zcov0 = _mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(top1_0, top2_0), top3_0), _mm512_set1_ps(1.0f / 3.0f));
        zcov1 = _mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(top1_1, top2_1), top3_1), _mm512_set1_ps(1.0f / 3.0f));
        zcov0 = _mm512_sub_ps(zcov0, c0);
        zcov1 = _mm512_sub_ps(zcov1, c1);
    }

    __m512 out0 = zmax0, out1 = zmax1;
    if (query_agg_mode == 1) {
        __m512 w1 = _mm512_set1_ps(0.45f), w2 = _mm512_set1_ps(0.55f);
        out0 = _mm512_fmadd_ps(w1, zmax0, _mm512_mul_ps(w2, zcov0));
        out1 = _mm512_fmadd_ps(w1, zmax1, _mm512_mul_ps(w2, zcov1));
    }
    interleave_and_store_tokens(out_sc_tile, tp.valid_p, out0, out1, tp.mask0, tp.mask1);
    if (want_cov && t_eff >= 6 && out_cov_tile != nullptr) {
        interleave_and_store_tokens(out_cov_tile, tp.valid_p, zcov0, zcov1, tp.mask0, tp.mask1);
    }
}

struct ChunkTask {
    int h;
    int c;
    int64_t p_start;
    int64_t p_end;
};

static inline std::vector<ChunkTask> build_tasks(
    int n_kv, const int64_t* chunk_np, int n_chunks, int64_t block_pairs = 256) {
    std::vector<ChunkTask> tasks;
    for (int h = 0; h < n_kv; ++h) {
        for (int c = 0; c < n_chunks; ++c) {
            int64_t np = chunk_np[c];
            for (int64_t p0 = 0; p0 < np; p0 += block_pairs) {
                tasks.push_back({h, c, p0, std::min(np, p0 + block_pairs)});
            }
        }
    }
    return tasks;
}

} // namespace

extern "C" {

int c3_compute_kp_sum_and_centroids(
    const int8_t* const* kp_ptrs,
    const uint16_t* const* kp_sc_ptrs,
    const int32_t* const* pos_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int head_dim,
    int8_t* cen_i8_out,
    float* cen_sc_out,
    uint8_t* cen_valid_out,
    int32_t* kp_sum_out,
    int n_threads) {
    if (head_dim != kHeadDim || n_kv <= 0 || n_chunks <= 0) return -1;

    std::vector<int64_t> chunk_pair_off(n_chunks, 0);
    std::vector<int64_t> chunk_tile_off(n_chunks, 0);
    int64_t P_tot = 0, T_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_off[c] = P_tot;
        chunk_tile_off[c] = T_tot;
        P_tot += chunk_np[c];
        T_tot += (chunk_np[c] + kTilePairs - 1) / kTilePairs;
    }

    auto tasks = build_tasks(n_kv, chunk_np, n_chunks, 256);
    const int n_tasks = static_cast<int>(tasks.size());
    const int eff_threads = std::max(1, n_threads);

#pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 4)
    for (int ti = 0; ti < n_tasks; ++ti) {
        const auto& tk = tasks[ti];
        int h = tk.h;
        int c = tk.c;
        int64_t np_c = chunk_np[c];
        const int8_t* kp_h = kp_ptrs[c] + static_cast<int64_t>(h) * np_c * kHeadDim;
        const uint16_t* sc_h = kp_sc_ptrs[c] + static_cast<int64_t>(h) * np_c;
        const int32_t* pos_h = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;

        for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
            int64_t p1 = std::min(tk.p_end, p0 + kTilePairs);
            int64_t gt = chunk_tile_off[c] + (p0 / kTilePairs);

            float acc[kHeadDim];
            std::memset(acc, 0, sizeof(acc));
            int valid_cnt = 0;

            for (int64_t p = p0; p < p1; ++p) {
                const int8_t* row = kp_h + p * kHeadDim;
                if (kp_sum_out != nullptr) {
                    int32_t ks = 0;
                    for (int d = 0; d < kHeadDim; ++d) ks += static_cast<int32_t>(row[d]);
                    kp_sum_out[static_cast<int64_t>(h) * P_tot + chunk_pair_off[c] + p] = ks;
                }
                if (pos_h[p * 2 + 0] >= 0 || pos_h[p * 2 + 1] >= 0) {
                    float s = bf16_to_f32(sc_h[p]);
                    __m512 vs = _mm512_set1_ps(s);
                    for (int d = 0; d < kHeadDim; d += 16) {
                        __m128i qi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + d));
                        __m512 qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qi));
                        __m512 cur = _mm512_loadu_ps(acc + d);
                        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(qf, vs, cur));
                    }
                    ++valid_cnt;
                }
            }

            int64_t cen_off = static_cast<int64_t>(h) * T_tot + gt;
            int8_t* c_dst = cen_i8_out + cen_off * kHeadDim;
            if (valid_cnt == 0) {
                std::memset(c_dst, 0, kHeadDim);
                cen_sc_out[cen_off] = 1.0f;
                cen_valid_out[cen_off] = 0;
            } else {
                float inv_cnt = 1.0f / static_cast<float>(valid_cnt);
                float amax = 1e-6f;
                for (int d = 0; d < kHeadDim; ++d) {
                    acc[d] *= inv_cnt;
                    float a = std::fabs(acc[d]);
                    if (a > amax) amax = a;
                }
                float sc = amax / 127.0f;
                float inv_sc = 127.0f / amax;
                for (int d = 0; d < kHeadDim; ++d) {
                    long qv = std::lrintf(acc[d] * inv_sc);
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    c_dst[d] = static_cast<int8_t>(qv);
                }
                cen_sc_out[cen_off] = sc;
                cen_valid_out[cen_off] = 1;
            }
        }
    }
    return 0;
}

int c3_score_exact_vnni(
    const int8_t* const* kp_ptrs,
    const uint16_t* const* kp_sc_ptrs,
    const uint8_t* const* km_ptrs,
    const uint16_t* const* km_sc_ptrs,
    const int32_t* const* pos_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int head_dim,
    int km_mode,
    int km_group,
    const uint8_t* q_u8,
    const float* s_q,
    const int32_t* qsum_g,
    const uint32_t* qhi4,
    const uint32_t* qlo4,
    int R,
    int n_rep,
    int t_eff,
    int q_terms,
    int do_zscore,
    float col_center_beta,
    const float* w_q,
    int query_agg_mode,
    int want_cov,
    int mimic_bf16,
    const float* pre_mu,
    const float* pre_istd,
    float* out_sc,
    float* out_cov,
    float* out_mu,
    float* out_std,
    int n_threads) {
    if (head_dim != kHeadDim || n_kv <= 0 || n_chunks <= 0 || R <= 0) return -1;
    if (km_mode == 1 && km_group != 64 && km_group != 128) return -2;

    std::vector<int64_t> chunk_pair_off(n_chunks, 0);
    int64_t P_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_off[c] = P_tot;
        P_tot += chunk_np[c];
    }
    const int64_t tok_stride_h = 2 * P_tot;
    auto tasks = build_tasks(n_kv, chunk_np, n_chunks, 256);
    const int n_tasks = static_cast<int>(tasks.size());
    const int eff_threads = std::max(1, std::min(n_threads, 64));

    std::vector<float> mu_buf(static_cast<size_t>(n_kv) * R, 0.0f);
    std::vector<float> istd_buf(static_cast<size_t>(n_kv) * R, 1.0f);

    if (do_zscore) {
        if (pre_mu != nullptr && pre_istd != nullptr) {
            std::memcpy(mu_buf.data(), pre_mu, static_cast<size_t>(n_kv) * R * sizeof(float));
            std::memcpy(istd_buf.data(), pre_istd, static_cast<size_t>(n_kv) * R * sizeof(float));
            if (out_mu != nullptr) std::memcpy(out_mu, pre_mu, static_cast<size_t>(n_kv) * R * sizeof(float));
            if (out_std != nullptr) {
                for (int i = 0; i < n_kv * R; ++i) out_std[i] = 1.0f / std::max(1e-12f, pre_istd[i]);
            }
        } else {
            // Padded per-thread accumulators to eliminate false sharing: stride = (R + 8) doubles
        const int r_pad = ((R + 7) / 8) * 8;
        const int hr_stride = n_kv * r_pad;
        std::vector<double> thr_sum(static_cast<size_t>(eff_threads) * hr_stride, 0.0);
        std::vector<double> thr_sum2(static_cast<size_t>(eff_threads) * hr_stride, 0.0);
        std::vector<double> thr_cnt(static_cast<size_t>(eff_threads) * n_kv * 8, 0.0);

#pragma omp parallel num_threads(eff_threads)
        {
            int tid = omp_get_thread_num();
            double* s_loc = thr_sum.data() + static_cast<size_t>(tid) * hr_stride;
            double* s2_loc = thr_sum2.data() + static_cast<size_t>(tid) * hr_stride;
            double* cnt_loc = thr_cnt.data() + static_cast<size_t>(tid) * n_kv * 8;

#pragma omp for schedule(dynamic, 4) nowait
            for (int ti = 0; ti < n_tasks; ++ti) {
                const auto& tk = tasks[ti];
                int h = tk.h;
                int c = tk.c;
                int64_t np_c = chunk_np[c];
                const int8_t* kp_h = kp_ptrs[c] + static_cast<int64_t>(h) * np_c * kHeadDim;
                const uint16_t* kpsc_h = kp_sc_ptrs[c] + static_cast<int64_t>(h) * np_c;
                const int64_t km_row = (km_mode == 0) ? kHeadDim : 64;
                const int64_t km_ng = (km_mode == 0) ? 1 : (kHeadDim / km_group);
                const uint8_t* km_h = km_ptrs[c] + static_cast<int64_t>(h) * np_c * km_row;
                const uint16_t* kmsc_h = km_sc_ptrs[c] + static_cast<int64_t>(h) * np_c * km_ng;
                const int32_t* pos_h = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;

                const uint8_t* qu8_h = q_u8 + static_cast<int64_t>(h) * R * q_terms * kHeadDim;
                const float* sq_h = s_q + static_cast<int64_t>(h) * R * q_terms;
                const int32_t* qsg_h = qsum_g + static_cast<int64_t>(h) * R * q_terms * 2;
                const uint32_t* qhi_h = qhi4 + static_cast<int64_t>(h) * R * q_terms * 16;
                const uint32_t* qlo_h = qlo4 + static_cast<int64_t>(h) * R * q_terms * 16;

                double* sh = s_loc + static_cast<size_t>(h) * r_pad;
                double* s2h = s2_loc + static_cast<size_t>(h) * r_pad;
                double& ch = cnt_loc[h * 8];

                for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
                    TilePacked tp;
                    prepare_tile(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
                    ch += static_cast<double>(__builtin_popcount(tp.mask0) + __builtin_popcount(tp.mask1));

                    int r = 0;
                    for (; r + 3 < R; r += 4) {
                        __m512 s0[4], s1[4];
                        score_4rows_tile(tp, qu8_h, sq_h, qsg_h, qhi_h, qlo_h, r, q_terms, km_mode, km_group, mimic_bf16, s0, s1);
                        for (int k = 0; k < 4; ++k) {
                            accum_stats_mask(s0[k], tp.mask0, &sh[r + k], &s2h[r + k], 1.0);
                            accum_stats_mask(s1[k], tp.mask1, &sh[r + k], &s2h[r + k], 1.0);
                        }
                    }
                    for (; r < R; ++r) {
                        __m512 s0, s1;
                        score_row_tile(tp, qu8_h, sq_h, qsg_h, qhi_h, qlo_h, r, q_terms, km_mode, km_group, mimic_bf16, &s0, &s1);
                        accum_stats_mask(s0, tp.mask0, &sh[r], &s2h[r], 1.0);
                        accum_stats_mask(s1, tp.mask1, &sh[r], &s2h[r], 1.0);
                    }
                }
            }
        }

        for (int h = 0; h < n_kv; ++h) {
            double vtot = 0.0;
            for (int t = 0; t < eff_threads; ++t) vtot += thr_cnt[static_cast<size_t>(t) * n_kv * 8 + h * 8];
            double denom = std::max(1.0, vtot);
            for (int r = 0; r < R; ++r) {
                double ss = 0.0, ss2 = 0.0;
                for (int t = 0; t < eff_threads; ++t) {
                    size_t idx = static_cast<size_t>(t) * hr_stride + static_cast<size_t>(h) * r_pad + r;
                    ss += thr_sum[idx];
                    ss2 += thr_sum2[idx];
                }
                double mu = ss / denom;
                double var = std::max(1e-6, (ss2 / denom) - mu * mu);
                float sd = std::max(1e-3f, static_cast<float>(std::sqrt(var)));
                mu_buf[static_cast<size_t>(h) * R + r] = static_cast<float>(mu);
                istd_buf[static_cast<size_t>(h) * R + r] = 1.0f / sd;
                if (out_mu != nullptr) out_mu[static_cast<size_t>(h) * R + r] = static_cast<float>(mu);
                if (out_std != nullptr) out_std[static_cast<size_t>(h) * R + r] = sd;
            }
        }
        }
    }

#pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 4)
    for (int ti = 0; ti < n_tasks; ++ti) {
        const auto& tk = tasks[ti];
        int h = tk.h;
        int c = tk.c;
        int64_t np_c = chunk_np[c];
        const int8_t* kp_h = kp_ptrs[c] + static_cast<int64_t>(h) * np_c * kHeadDim;
        const uint16_t* kpsc_h = kp_sc_ptrs[c] + static_cast<int64_t>(h) * np_c;
        const int64_t km_row = (km_mode == 0) ? kHeadDim : 64;
        const int64_t km_ng = (km_mode == 0) ? 1 : (kHeadDim / km_group);
        const uint8_t* km_h = km_ptrs[c] + static_cast<int64_t>(h) * np_c * km_row;
        const uint16_t* kmsc_h = km_sc_ptrs[c] + static_cast<int64_t>(h) * np_c * km_ng;
        const int32_t* pos_h = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;

        const uint8_t* qu8_h = q_u8 + static_cast<int64_t>(h) * R * q_terms * kHeadDim;
        const float* sq_h = s_q + static_cast<int64_t>(h) * R * q_terms;
        const int32_t* qsg_h = qsum_g + static_cast<int64_t>(h) * R * q_terms * 2;
        const uint32_t* qhi_h = qhi4 + static_cast<int64_t>(h) * R * q_terms * 16;
        const uint32_t* qlo_h = qlo4 + static_cast<int64_t>(h) * R * q_terms * 16;
        const float* wq_h = (w_q != nullptr) ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
        const float* mu_h = mu_buf.data() + static_cast<size_t>(h) * R;
        const float* istd_h = istd_buf.data() + static_cast<size_t>(h) * R;

        float* out_h = out_sc + static_cast<int64_t>(h) * tok_stride_h + chunk_pair_off[c] * 2;
        float* cov_h = (out_cov != nullptr) ? (out_cov + static_cast<int64_t>(h) * tok_stride_h + chunk_pair_off[c] * 2) : nullptr;

        for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
            TilePacked tp;
            prepare_tile(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
            eval_tile_pass2(
                tp, qu8_h, sq_h, qsg_h, qhi_h, qlo_h, R, n_rep, t_eff, q_terms,
                km_mode, km_group, mimic_bf16, do_zscore, col_center_beta, wq_h,
                query_agg_mode, want_cov, istd_h, mu_h,
                out_h + p0 * 2, (cov_h != nullptr) ? (cov_h + p0 * 2) : nullptr);
        }
    }
    return 0;
}

int c3_coarse_tile_scores(
    const int8_t* cen_i8,
    const float* cen_sc,
    const uint8_t* cen_valid,
    int64_t T_tot,
    int n_kv,
    int head_dim,
    const uint8_t* q_u8,
    const float* s_q,
    int R,
    int t_eff,
    int q_terms,
    float col_center_beta,
    const float* w_q,
    float* out_tile_sc,
    int n_threads) {
    if (head_dim != kHeadDim || n_kv <= 0 || T_tot <= 0 || R <= 0) return -1;
    const int eff_threads = std::max(1, std::min(n_threads, 64));
    const bool use_col_center = (col_center_beta > 0.0f) && (t_eff >= 4);
    const bool use_wq = (!use_col_center) && (w_q != nullptr);

    // Parallel over (h, tile_block) with 256 tiles per block
    const int64_t block_tiles = 256;
    struct CTask {
        int h;
        int64_t t0;
        int64_t t1;
    };
    std::vector<CTask> tasks;
    for (int h = 0; h < n_kv; ++h) {
        for (int64_t t0 = 0; t0 < T_tot; t0 += block_tiles) {
            tasks.push_back({h, t0, std::min(T_tot, t0 + block_tiles)});
        }
    }
    const int n_tasks = static_cast<int>(tasks.size());
    const int r_pad = ((R + 7) / 8) * 8;
    const int hr_stride = n_kv * r_pad;
    std::vector<double> thr_sum(static_cast<size_t>(eff_threads) * hr_stride, 0.0);
    std::vector<double> thr_sum2(static_cast<size_t>(eff_threads) * hr_stride, 0.0);
    std::vector<double> thr_cnt(static_cast<size_t>(eff_threads) * n_kv * 8, 0.0);

#pragma omp parallel num_threads(eff_threads)
    {
        int tid = omp_get_thread_num();
        double* s_loc = thr_sum.data() + static_cast<size_t>(tid) * hr_stride;
        double* s2_loc = thr_sum2.data() + static_cast<size_t>(tid) * hr_stride;
        double* cnt_loc = thr_cnt.data() + static_cast<size_t>(tid) * n_kv * 8;

#pragma omp for schedule(dynamic, 2) nowait
        for (int ti = 0; ti < n_tasks; ++ti) {
            const auto& tk = tasks[ti];
            int h = tk.h;
            const int8_t* ch_i8 = cen_i8 + static_cast<int64_t>(h) * T_tot * kHeadDim;
            const float* ch_sc = cen_sc + static_cast<int64_t>(h) * T_tot;
            const uint8_t* ch_val = cen_valid + static_cast<int64_t>(h) * T_tot;
            const uint8_t* qu8_h = q_u8 + static_cast<int64_t>(h) * R * q_terms * kHeadDim;
            const float* sq_h = s_q + static_cast<int64_t>(h) * R * q_terms;
            double* sh = s_loc + static_cast<size_t>(h) * r_pad;
            double* s2h = s2_loc + static_cast<size_t>(h) * r_pad;
            double& cnt_h = cnt_loc[h * 8];

            for (int64_t t0 = tk.t0; t0 < tk.t1; t0 += 16) {
                int vt = static_cast<int>(std::min<int64_t>(16, tk.t1 - t0));
                __m512i C16[32], csum;
                load_kp_tile_transposed(ch_i8 + t0 * kHeadDim, vt, C16, &csum);
                __m512i c128 = _mm512_slli_epi32(csum, 7);
                float sc_arr[16] = {0};
                uint16_t vm = 0;
                for (int j = 0; j < vt; ++j) {
                    sc_arr[j] = ch_sc[t0 + j];
                    if (ch_val[t0 + j]) vm |= static_cast<uint16_t>(1u << j);
                }
                __mmask16 km = static_cast<__mmask16>(vm);
                cnt_h += static_cast<double>(__builtin_popcount(vm));
                __m512 v_csc = _mm512_loadu_ps(sc_arr);

                for (int r = 0; r < R; ++r) {
                    __m512 dot_sum = _mm512_setzero_ps();
                    for (int qt = 0; qt < q_terms; ++qt) {
                        int q_idx = r * q_terms + qt;
                        const int32_t* qw = reinterpret_cast<const int32_t*>(qu8_h + q_idx * kHeadDim);
                        __m512i acc = _mm512_setzero_si512();
                        for (int d4 = 0; d4 < 32; ++d4) {
                            acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(qw[d4]), C16[d4]);
                        }
                        __m512 df = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc, c128));
                        dot_sum = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(sq_h[q_idx]), v_csc), df, dot_sum);
                    }
                    dot_sum = _mm512_mul_ps(dot_sum, _mm512_set1_ps(kInvSqrt128));
                    accum_stats_mask(dot_sum, km, &sh[r], &s2h[r], 1.0);
                }
            }
        }
    }

    std::vector<float> mu_buf(static_cast<size_t>(n_kv) * R, 0.0f);
    std::vector<float> istd_buf(static_cast<size_t>(n_kv) * R, 1.0f);
    for (int h = 0; h < n_kv; ++h) {
        double vtot = 0.0;
        for (int t = 0; t < eff_threads; ++t) vtot += thr_cnt[static_cast<size_t>(t) * n_kv * 8 + h * 8];
        double denom = std::max(1.0, vtot);
        for (int r = 0; r < R; ++r) {
            double ss = 0.0, ss2 = 0.0;
            for (int t = 0; t < eff_threads; ++t) {
                size_t idx = static_cast<size_t>(t) * hr_stride + static_cast<size_t>(h) * r_pad + r;
                ss += thr_sum[idx];
                ss2 += thr_sum2[idx];
            }
            double mu = ss / denom;
            double var = std::max(1e-6, (ss2 / denom) - mu * mu);
            float sd = std::max(1e-3f, static_cast<float>(std::sqrt(var)));
            mu_buf[static_cast<size_t>(h) * R + r] = static_cast<float>(mu);
            istd_buf[static_cast<size_t>(h) * R + r] = 1.0f / sd;
        }
    }

#pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 2)
    for (int ti = 0; ti < n_tasks; ++ti) {
        const auto& tk = tasks[ti];
        int h = tk.h;
        const int8_t* ch_i8 = cen_i8 + static_cast<int64_t>(h) * T_tot * kHeadDim;
        const float* ch_sc = cen_sc + static_cast<int64_t>(h) * T_tot;
        const uint8_t* ch_val = cen_valid + static_cast<int64_t>(h) * T_tot;
        const uint8_t* qu8_h = q_u8 + static_cast<int64_t>(h) * R * q_terms * kHeadDim;
        const float* sq_h = s_q + static_cast<int64_t>(h) * R * q_terms;
        const float* wq_h = (w_q != nullptr) ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
        const float* mu_h = mu_buf.data() + static_cast<size_t>(h) * R;
        const float* istd_h = istd_buf.data() + static_cast<size_t>(h) * R;
        float* out_h = out_tile_sc + static_cast<int64_t>(h) * T_tot;

        for (int64_t t0 = tk.t0; t0 < tk.t1; t0 += 16) {
            int vt = static_cast<int>(std::min<int64_t>(16, tk.t1 - t0));
            __m512i C16[32], csum;
            load_kp_tile_transposed(ch_i8 + t0 * kHeadDim, vt, C16, &csum);
            __m512i c128 = _mm512_slli_epi32(csum, 7);
            float sc_arr[16] = {0};
            uint16_t vm = 0;
            for (int j = 0; j < vt; ++j) {
                sc_arr[j] = ch_sc[t0 + j];
                if (ch_val[t0 + j]) vm |= static_cast<uint16_t>(1u << j);
            }
            __mmask16 km = static_cast<__mmask16>(vm);
            __m512 v_csc = _mm512_loadu_ps(sc_arr);

            __m512 z_max = _mm512_set1_ps(-1e9f);
            __m512 z_sum = _mm512_setzero_ps();
            for (int r = 0; r < R; ++r) {
                __m512 dot_sum = _mm512_setzero_ps();
                for (int qt = 0; qt < q_terms; ++qt) {
                    int q_idx = r * q_terms + qt;
                    const int32_t* qw = reinterpret_cast<const int32_t*>(qu8_h + q_idx * kHeadDim);
                    __m512i acc = _mm512_setzero_si512();
                    for (int d4 = 0; d4 < 32; ++d4) {
                        acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(qw[d4]), C16[d4]);
                    }
                    __m512 df = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc, c128));
                    dot_sum = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(sq_h[q_idx]), v_csc), df, dot_sum);
                }
                dot_sum = _mm512_mul_ps(dot_sum, _mm512_set1_ps(kInvSqrt128));
                __m512 z = _mm512_mul_ps(_mm512_sub_ps(dot_sum, _mm512_set1_ps(mu_h[r])), _mm512_set1_ps(istd_h[r]));
                if (use_col_center) {
                    z_sum = _mm512_add_ps(z_sum, z);
                } else if (use_wq) {
                    z = _mm512_mul_ps(z, _mm512_set1_ps(wq_h[r]));
                }
                z_max = _mm512_max_ps(z_max, z);
            }
            if (use_col_center) {
                z_max = _mm512_fnmadd_ps(z_sum, _mm512_set1_ps(col_center_beta / static_cast<float>(R)), z_max);
            }
            __m512 res = _mm512_mask_mov_ps(_mm512_set1_ps(-1e4f), km, z_max);
            float tmp[16];
            _mm512_storeu_ps(tmp, res);
            for (int j = 0; j < vt; ++j) out_h[t0 + j] = tmp[j];
        }
    }
    return 0;
}

int c3_score_ann_coarse_fine(
    const int8_t* const* kp_ptrs,
    const uint16_t* const* kp_sc_ptrs,
    const uint8_t* const* km_ptrs,
    const uint16_t* const* km_sc_ptrs,
    const int32_t* const* pos_pair_ptrs,
    const int32_t* const* frm_pair_ptrs,
    const int16_t* const* yx_pair_ptrs,
    const int8_t* const* mod_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int head_dim,
    int km_mode,
    int km_group,
    const int16_t* pair_unit,
    const uint8_t* unit_cand,
    int n_units,
    int bg_stride,
    const uint8_t* q_u8,
    const float* s_q,
    const int32_t* qsum_g,
    const uint32_t* qhi4,
    const uint32_t* qlo4,
    int R,
    int n_rep,
    int t_eff,
    int q_terms,
    int do_zscore,
    float col_center_beta,
    const float* w_q,
    int query_agg_mode,
    int want_cov,
    int mimic_bf16,
    const float* pre_mu,
    const float* pre_istd,
    int64_t out_cap,
    float* out_sc_c,
    float* out_cov_c,
    int64_t* out_raw_tok,
    int32_t* out_pos_c,
    int32_t* out_frm_c,
    int16_t* out_yx_c,
    int8_t* out_mod_c,
    int64_t* out_cnt,
    int n_threads) {
    if (head_dim != kHeadDim || n_kv <= 0 || n_chunks <= 0 || R <= 0) return -1;
    if (km_mode == 1 && km_group != 64 && km_group != 128) return -2;

    std::vector<int64_t> chunk_pair_off(n_chunks, 0);
    std::vector<int64_t> chunk_tile_off(n_chunks, 0);
    int64_t P_tot = 0, T_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_off[c] = P_tot;
        chunk_tile_off[c] = T_tot;
        P_tot += chunk_np[c];
        T_tot += (chunk_np[c] + kTilePairs - 1) / kTilePairs;
    }
    if (out_cap < 2 * P_tot) return -3;

    // Step 0: classify tiles per head and assign deterministic output offsets
    // tile_flag: 0=skip, 1=cand, 2=bg
    std::vector<uint8_t> tile_flag(static_cast<size_t>(n_kv) * T_tot, 0);
    std::vector<int64_t> tile_out_off(static_cast<size_t>(n_kv) * T_tot, -1);
    const int eff_threads = std::max(1, std::min(n_threads, 64));

#pragma omp parallel for num_threads(std::min(n_kv, eff_threads)) schedule(static)
    for (int h = 0; h < n_kv; ++h) {
        int64_t cur_off = 0;
        const int16_t* pu_h = pair_unit + static_cast<int64_t>(h) * P_tot * 2;
        for (int c = 0; c < n_chunks; ++c) {
            int64_t np_c = chunk_np[c];
            int64_t p_off = chunk_pair_off[c];
            int64_t t_off = chunk_tile_off[c];
            for (int64_t p0 = 0; p0 < np_c; p0 += kTilePairs) {
                int64_t gt = t_off + (p0 / kTilePairs);
                int valid_p = static_cast<int>(std::min<int64_t>(kTilePairs, np_c - p0));
                bool is_cand = false;
                const int16_t* pu_t = pu_h + (p_off + p0) * 2;
                for (int i = 0; i < valid_p * 2; ++i) {
                    int16_t u = pu_t[i];
                    if (u >= 0 && u < n_units && unit_cand[u] != 0) {
                        is_cand = true;
                        break;
                    }
                }
                uint8_t fl = 0;
                if (is_cand) {
                    fl = 1;
                } else if (bg_stride > 0 && (gt % bg_stride) == 0) {
                    fl = 2;
                }
                tile_flag[static_cast<size_t>(h) * T_tot + gt] = fl;
                if (fl != 0) {
                    tile_out_off[static_cast<size_t>(h) * T_tot + gt] = cur_off;
                    cur_off += static_cast<int64_t>(valid_p) * 2;
                }
            }
        }
        out_cnt[h] = cur_off;
    }

    // Build compact active task list (only blocks with >= 1 active tile)
    struct AnnTask {
        int h;
        int c;
        int64_t p_start;
        int64_t p_end;
    };
    std::vector<AnnTask> tasks;
    for (int h = 0; h < n_kv; ++h) {
        for (int c = 0; c < n_chunks; ++c) {
            int64_t np_c = chunk_np[c];
            int64_t t_off = chunk_tile_off[c];
            for (int64_t p0 = 0; p0 < np_c; p0 += 256) {
                int64_t p1 = std::min(np_c, p0 + 256);
                bool any_act = false;
                for (int64_t pt = p0; pt < p1; pt += kTilePairs) {
                    int64_t gt = t_off + (pt / kTilePairs);
                    if (tile_flag[static_cast<size_t>(h) * T_tot + gt] != 0) {
                        any_act = true;
                        break;
                    }
                }
                if (any_act) tasks.push_back({h, c, p0, p1});
            }
        }
    }
    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<float> mu_buf(static_cast<size_t>(n_kv) * R, 0.0f);
    std::vector<float> istd_buf(static_cast<size_t>(n_kv) * R, 1.0f);

    if (do_zscore && n_tasks > 0) {
        if (pre_mu != nullptr && pre_istd != nullptr) {
            std::memcpy(mu_buf.data(), pre_mu, static_cast<size_t>(n_kv) * R * sizeof(float));
            std::memcpy(istd_buf.data(), pre_istd, static_cast<size_t>(n_kv) * R * sizeof(float));
        } else {
        const int r_pad = ((R + 7) / 8) * 8;
        const int hr_stride = n_kv * r_pad;
        std::vector<double> thr_sum(static_cast<size_t>(eff_threads) * hr_stride, 0.0);
        std::vector<double> thr_sum2(static_cast<size_t>(eff_threads) * hr_stride, 0.0);
        std::vector<double> thr_cnt(static_cast<size_t>(eff_threads) * n_kv * 8, 0.0);
        const double w_bg = (bg_stride > 0) ? static_cast<double>(bg_stride) : 1.0;

#pragma omp parallel num_threads(eff_threads)
        {
            int tid = omp_get_thread_num();
            double* s_loc = thr_sum.data() + static_cast<size_t>(tid) * hr_stride;
            double* s2_loc = thr_sum2.data() + static_cast<size_t>(tid) * hr_stride;
            double* cnt_loc = thr_cnt.data() + static_cast<size_t>(tid) * n_kv * 8;

#pragma omp for schedule(dynamic, 4) nowait
            for (int ti = 0; ti < n_tasks; ++ti) {
                const auto& tk = tasks[ti];
                int h = tk.h;
                int c = tk.c;
                int64_t np_c = chunk_np[c];
                int64_t t_off = chunk_tile_off[c];
                const int8_t* kp_h = kp_ptrs[c] + static_cast<int64_t>(h) * np_c * kHeadDim;
                const uint16_t* kpsc_h = kp_sc_ptrs[c] + static_cast<int64_t>(h) * np_c;
                const int64_t km_row = (km_mode == 0) ? kHeadDim : 64;
                const int64_t km_ng = (km_mode == 0) ? 1 : (kHeadDim / km_group);
                const uint8_t* km_h = km_ptrs[c] + static_cast<int64_t>(h) * np_c * km_row;
                const uint16_t* kmsc_h = km_sc_ptrs[c] + static_cast<int64_t>(h) * np_c * km_ng;
                const int32_t* pos_h = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;

                const uint8_t* qu8_h = q_u8 + static_cast<int64_t>(h) * R * q_terms * kHeadDim;
                const float* sq_h = s_q + static_cast<int64_t>(h) * R * q_terms;
                const int32_t* qsg_h = qsum_g + static_cast<int64_t>(h) * R * q_terms * 2;
                const uint32_t* qhi_h = qhi4 + static_cast<int64_t>(h) * R * q_terms * 16;
                const uint32_t* qlo_h = qlo4 + static_cast<int64_t>(h) * R * q_terms * 16;

                double* sh = s_loc + static_cast<size_t>(h) * r_pad;
                double* s2h = s2_loc + static_cast<size_t>(h) * r_pad;
                double& ch = cnt_loc[h * 8];

                for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
                    int64_t gt = t_off + (p0 / kTilePairs);
                    uint8_t fl = tile_flag[static_cast<size_t>(h) * T_tot + gt];
                    if (fl == 0) continue;
                    double w = (fl == 1) ? 1.0 : w_bg;

                    TilePacked tp;
                    prepare_tile(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
                    ch += w * static_cast<double>(__builtin_popcount(tp.mask0) + __builtin_popcount(tp.mask1));

                    int r = 0;
                    for (; r + 3 < R; r += 4) {
                        __m512 s0[4], s1[4];
                        score_4rows_tile(tp, qu8_h, sq_h, qsg_h, qhi_h, qlo_h, r, q_terms, km_mode, km_group, mimic_bf16, s0, s1);
                        for (int k = 0; k < 4; ++k) {
                            accum_stats_mask(s0[k], tp.mask0, &sh[r + k], &s2h[r + k], w);
                            accum_stats_mask(s1[k], tp.mask1, &sh[r + k], &s2h[r + k], w);
                        }
                    }
                    for (; r < R; ++r) {
                        __m512 s0, s1;
                        score_row_tile(tp, qu8_h, sq_h, qsg_h, qhi_h, qlo_h, r, q_terms, km_mode, km_group, mimic_bf16, &s0, &s1);
                        accum_stats_mask(s0, tp.mask0, &sh[r], &s2h[r], w);
                        accum_stats_mask(s1, tp.mask1, &sh[r], &s2h[r], w);
                    }
                }
            }
        }

        for (int h = 0; h < n_kv; ++h) {
            double vtot = 0.0;
            for (int t = 0; t < eff_threads; ++t) vtot += thr_cnt[static_cast<size_t>(t) * n_kv * 8 + h * 8];
            double denom = std::max(1.0, vtot);
            for (int r = 0; r < R; ++r) {
                double ss = 0.0, ss2 = 0.0;
                for (int t = 0; t < eff_threads; ++t) {
                    size_t idx = static_cast<size_t>(t) * hr_stride + static_cast<size_t>(h) * r_pad + r;
                    ss += thr_sum[idx];
                    ss2 += thr_sum2[idx];
                }
                double mu = ss / denom;
                double var = std::max(1e-6, (ss2 / denom) - mu * mu);
                float sd = std::max(1e-3f, static_cast<float>(std::sqrt(var)));
                mu_buf[static_cast<size_t>(h) * R + r] = static_cast<float>(mu);
                istd_buf[static_cast<size_t>(h) * R + r] = 1.0f / sd;
            }
        }
        }
    }

#pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 4)
    for (int ti = 0; ti < n_tasks; ++ti) {
        const auto& tk = tasks[ti];
        int h = tk.h;
        int c = tk.c;
        int64_t np_c = chunk_np[c];
        int64_t p_off = chunk_pair_off[c];
        int64_t t_off = chunk_tile_off[c];
        const int8_t* kp_h = kp_ptrs[c] + static_cast<int64_t>(h) * np_c * kHeadDim;
        const uint16_t* kpsc_h = kp_sc_ptrs[c] + static_cast<int64_t>(h) * np_c;
        const int64_t km_row = (km_mode == 0) ? kHeadDim : 64;
        const int64_t km_ng = (km_mode == 0) ? 1 : (kHeadDim / km_group);
        const uint8_t* km_h = km_ptrs[c] + static_cast<int64_t>(h) * np_c * km_row;
        const uint16_t* kmsc_h = km_sc_ptrs[c] + static_cast<int64_t>(h) * np_c * km_ng;
        const int32_t* pos_h = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;
        const int32_t* frm_h = frm_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;
        const int16_t* yx_h = yx_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 4;
        const int8_t* mod_h = mod_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;

        const uint8_t* qu8_h = q_u8 + static_cast<int64_t>(h) * R * q_terms * kHeadDim;
        const float* sq_h = s_q + static_cast<int64_t>(h) * R * q_terms;
        const int32_t* qsg_h = qsum_g + static_cast<int64_t>(h) * R * q_terms * 2;
        const uint32_t* qhi_h = qhi4 + static_cast<int64_t>(h) * R * q_terms * 16;
        const uint32_t* qlo_h = qlo4 + static_cast<int64_t>(h) * R * q_terms * 16;
        const float* wq_h = (w_q != nullptr) ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
        const float* mu_h = mu_buf.data() + static_cast<size_t>(h) * R;
        const float* istd_h = istd_buf.data() + static_cast<size_t>(h) * R;

        int64_t h_base = static_cast<int64_t>(h) * out_cap;
        for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
            int64_t gt = t_off + (p0 / kTilePairs);
            if (tile_flag[static_cast<size_t>(h) * T_tot + gt] == 0) continue;
            int64_t o_off = h_base + tile_out_off[static_cast<size_t>(h) * T_tot + gt];

            TilePacked tp;
            prepare_tile(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
            eval_tile_pass2(
                tp, qu8_h, sq_h, qsg_h, qhi_h, qlo4 + static_cast<int64_t>(h) * R * q_terms * 16,
                R, n_rep, t_eff, q_terms, km_mode, km_group, mimic_bf16, do_zscore, col_center_beta, wq_h,
                query_agg_mode, want_cov, istd_h, mu_h,
                out_sc_c + o_off, (out_cov_c != nullptr) ? (out_cov_c + o_off) : nullptr);

            int n_tok = tp.valid_p * 2;
            int64_t raw_base = (p_off + p0) * 2;
            for (int i = 0; i < n_tok; ++i) {
                out_raw_tok[o_off + i] = raw_base + i;
            }
            std::memcpy(out_pos_c + o_off, pos_h + p0 * 2, static_cast<size_t>(n_tok) * sizeof(int32_t));
            std::memcpy(out_frm_c + o_off, frm_h + p0 * 2, static_cast<size_t>(n_tok) * sizeof(int32_t));
            std::memcpy(out_yx_c + o_off * 2, yx_h + p0 * 4, static_cast<size_t>(n_tok) * 2 * sizeof(int16_t));
            std::memcpy(out_mod_c + o_off, mod_h + p0 * 2, static_cast<size_t>(n_tok) * sizeof(int8_t));
        }
    }
    return 0;
}

int c3_concat_meta_to_pinned(
    const int32_t* const* pos_pair_ptrs,
    const int32_t* const* frm_pair_ptrs,
    const int16_t* const* yx_pair_ptrs,
    const int8_t* const* mod_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int32_t* out_pos,
    int32_t* out_frm,
    int16_t* out_yx,
    int8_t* out_mod,
    int n_threads) {
    if (n_kv <= 0 || n_chunks <= 0) return -1;
    std::vector<int64_t> chunk_pair_off(n_chunks, 0);
    int64_t P_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_off[c] = P_tot;
        P_tot += chunk_np[c];
    }
    const int64_t tok_tot = 2 * P_tot;
    const int eff_threads = std::max(1, std::min(n_threads, 64));
    struct MetaTask {
        int h;
        int c;
        int64_t p0;
        int64_t np_sub;
    };
    std::vector<MetaTask> jobs;
    const int64_t slice_p = 2048;
    for (int h = 0; h < n_kv; ++h) {
        for (int c = 0; c < n_chunks; ++c) {
            int64_t np_c = chunk_np[c];
            for (int64_t p0 = 0; p0 < np_c; p0 += slice_p) {
                jobs.push_back({h, c, p0, std::min(slice_p, np_c - p0)});
            }
        }
    }
    const int n_jobs = static_cast<int>(jobs.size());

#pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 1)
    for (int ji = 0; ji < n_jobs; ++ji) {
        const auto& jb = jobs[ji];
        int h = jb.h;
        int c = jb.c;
        int64_t np_c = chunk_np[c];
        int64_t src_off = static_cast<int64_t>(h) * (2 * np_c) + 2 * jb.p0;
        int64_t dst_off = static_cast<int64_t>(h) * tok_tot + 2 * (chunk_pair_off[c] + jb.p0);
        int64_t n_tok = 2 * jb.np_sub;
        std::memcpy(out_pos + dst_off, pos_pair_ptrs[c] + src_off, static_cast<size_t>(n_tok) * sizeof(int32_t));
        std::memcpy(out_frm + dst_off, frm_pair_ptrs[c] + src_off, static_cast<size_t>(n_tok) * sizeof(int32_t));
        std::memcpy(out_yx + dst_off * 2, yx_pair_ptrs[c] + src_off * 2, static_cast<size_t>(n_tok) * 2 * sizeof(int16_t));
        std::memcpy(out_mod + dst_off, mod_pair_ptrs[c] + src_off, static_cast<size_t>(n_tok) * sizeof(int8_t));
    }
    return 0;
}

int c3_gather_to_pinned_bf16(
    const int8_t* const* kp_ptrs,
    const uint16_t* const* kp_sc_ptrs,
    const int8_t* const* vp_ptrs,
    const uint16_t* const* vp_sc_ptrs,
    const uint8_t* const* km_ptrs,
    const uint16_t* const* km_sc_ptrs,
    const uint8_t* const* vm_ptrs,
    const uint16_t* const* vm_sc_ptrs,
    const int32_t* const* pos_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int head_dim,
    int km_mode,
    int km_group,
    int vm_group,
    const int64_t* raw_idx,
    int K,
    uint16_t* rk_out,
    uint16_t* rv_out,
    int32_t* rp_out,
    int n_threads) {
    if (head_dim != kHeadDim || n_kv <= 0 || n_chunks <= 0 || K < 0) return -1;
    if (K == 0) return 0;
    if (km_mode == 1 && ((kHeadDim % km_group) != 0 || (kHeadDim % vm_group) != 0)) return -2;

    std::vector<int64_t> chunk_pair_ends(n_chunks, 0);
    int64_t P_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        P_tot += chunk_np[c];
        chunk_pair_ends[c] = P_tot;
    }

    const int n_km_g = (km_mode == 0) ? 1 : (kHeadDim / km_group);
    const int n_vm_g = (km_mode == 0) ? 1 : (kHeadDim / vm_group);
    const int64_t km_row_bytes = (km_mode == 0) ? kHeadDim : 64;
    const int eff_threads = std::max(1, std::min(n_threads, 32));

#pragma omp parallel for collapse(2) num_threads(eff_threads) schedule(static)
    for (int h = 0; h < n_kv; ++h) {
        for (int ki = 0; ki < K; ++ki) {
            int64_t ridx = raw_idx[static_cast<int64_t>(h) * K + ki];
            int64_t pair_idx = ridx >> 1;
            int parity = static_cast<int>(ridx & 1);
            float sign = (parity == 0) ? 1.0f : -1.0f;

            // Binary search chunk
            int lo = 0, hi = n_chunks - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (chunk_pair_ends[mid] <= pair_idx) lo = mid + 1;
                else hi = mid;
            }
            int c = lo;
            int64_t c_start = (c == 0) ? 0 : chunk_pair_ends[c - 1];
            int64_t loc_p = pair_idx - c_start;
            int64_t np_c = chunk_np[c];
            if (loc_p < 0) loc_p = 0;
            if (loc_p >= np_c) loc_p = np_c - 1;

            int64_t p_off_h = static_cast<int64_t>(h) * np_c + loc_p;
            const int8_t* kp_row = kp_ptrs[c] + p_off_h * kHeadDim;
            const int8_t* vp_row = vp_ptrs[c] + p_off_h * kHeadDim;
            float kp_sc = bf16_to_f32(kp_sc_ptrs[c][p_off_h]);
            float vp_sc = bf16_to_f32(vp_sc_ptrs[c][p_off_h]);
            rp_out[static_cast<int64_t>(h) * K + ki] = pos_pair_ptrs[c][p_off_h * 2 + parity];

            uint16_t* dk = rk_out + (static_cast<int64_t>(h) * K + ki) * kHeadDim;
            uint16_t* dv = rv_out + (static_cast<int64_t>(h) * K + ki) * kHeadDim;

            if (km_mode == 0) {
                const int8_t* km_row = reinterpret_cast<const int8_t*>(km_ptrs[c]) + p_off_h * kHeadDim;
                const int8_t* vm_row = reinterpret_cast<const int8_t*>(vm_ptrs[c]) + p_off_h * kHeadDim;
                float km_sc = bf16_to_f32(km_sc_ptrs[c][p_off_h]);
                float vm_sc = bf16_to_f32(vm_sc_ptrs[c][p_off_h]);
                for (int d = 0; d < kHeadDim; ++d) {
                    float kp_bf = mimic_bf16_f32(static_cast<float>(kp_row[d]) * kp_sc);
                    float km_bf = mimic_bf16_f32(static_cast<float>(km_row[d]) * km_sc);
                    dk[d] = f32_to_bf16_rne(kp_bf + sign * km_bf);

                    float vp_bf = mimic_bf16_f32(static_cast<float>(vp_row[d]) * vp_sc);
                    float vm_bf = mimic_bf16_f32(static_cast<float>(vm_row[d]) * vm_sc);
                    dv[d] = f32_to_bf16_rne(vp_bf + sign * vm_bf);
                }
            } else {
                const uint8_t* km_row = km_ptrs[c] + p_off_h * km_row_bytes;
                const uint8_t* vm_row = vm_ptrs[c] + p_off_h * km_row_bytes;
                const uint16_t* km_sc_row = km_sc_ptrs[c] + p_off_h * n_km_g;
                const uint16_t* vm_sc_row = vm_sc_ptrs[c] + p_off_h * n_vm_g;

                for (int j = 0; j < 64; ++j) {
                    int d0 = 2 * j;
                    int d1 = d0 + 1;
                    uint8_t bk = km_row[j];
                    int k_hi = static_cast<int>((bk >> 4) & 0x0F) - 8;
                    int k_lo = static_cast<int>(bk & 0x0F) - 8;
                    float ks0 = bf16_to_f32(km_sc_row[d0 / km_group]);
                    float ks1 = bf16_to_f32(km_sc_row[d1 / km_group]);

                    float kp0 = mimic_bf16_f32(static_cast<float>(kp_row[d0]) * kp_sc);
                    float km0 = mimic_bf16_f32(static_cast<float>(k_hi) * ks0);
                    dk[d0] = f32_to_bf16_rne(kp0 + sign * km0);

                    float kp1 = mimic_bf16_f32(static_cast<float>(kp_row[d1]) * kp_sc);
                    float km1 = mimic_bf16_f32(static_cast<float>(k_lo) * ks1);
                    dk[d1] = f32_to_bf16_rne(kp1 + sign * km1);

                    uint8_t bv = vm_row[j];
                    int v_hi = static_cast<int>((bv >> 4) & 0x0F) - 8;
                    int v_lo = static_cast<int>(bv & 0x0F) - 8;
                    float vs0 = bf16_to_f32(vm_sc_row[d0 / vm_group]);
                    float vs1 = bf16_to_f32(vm_sc_row[d1 / vm_group]);

                    float vp0 = mimic_bf16_f32(static_cast<float>(vp_row[d0]) * vp_sc);
                    float vm0 = mimic_bf16_f32(static_cast<float>(v_hi) * vs0);
                    dv[d0] = f32_to_bf16_rne(vp0 + sign * vm0);

                    float vp1 = mimic_bf16_f32(static_cast<float>(vp_row[d1]) * vp_sc);
                    float vm1 = mimic_bf16_f32(static_cast<float>(v_lo) * vs1);
                    dv[d1] = f32_to_bf16_rne(vp1 + sign * vm1);
                }
            }
        }
    }
    return 0;
}

// Scalar reference returning exact int32 dot products per (h, r, pair) for selftest & unit parity
int c3_score_exact_ref(
    const int8_t* kp,
    const uint8_t* km,
    int n_p,
    int km_mode,
    int km_group,
    const int8_t* q_i8,
    int R,
    int32_t* out_dot_kp,
    int32_t* out_dot_km_g0,
    int32_t* out_dot_km_g1) {
    for (int r = 0; r < R; ++r) {
        const int8_t* qr = q_i8 + r * kHeadDim;
        for (int p = 0; p < n_p; ++p) {
            const int8_t* kpr = kp + p * kHeadDim;
            int32_t dkp = 0;
            for (int d = 0; d < kHeadDim; ++d) dkp += static_cast<int32_t>(qr[d]) * static_cast<int32_t>(kpr[d]);
            out_dot_kp[r * n_p + p] = dkp;

            if (km_mode == 0) {
                const int8_t* kmr = reinterpret_cast<const int8_t*>(km) + p * kHeadDim;
                int32_t dkm = 0;
                for (int d = 0; d < kHeadDim; ++d) dkm += static_cast<int32_t>(qr[d]) * static_cast<int32_t>(kmr[d]);
                out_dot_km_g0[r * n_p + p] = dkm;
                if (out_dot_km_g1) out_dot_km_g1[r * n_p + p] = 0;
            } else {
                const uint8_t* kmr = km + p * 64;
                int32_t dg0 = 0, dg1 = 0;
                for (int j = 0; j < 64; ++j) {
                    int d0 = 2 * j, d1 = d0 + 1;
                    int32_t v0 = static_cast<int32_t>((kmr[j] >> 4) & 0x0F) - 8;
                    int32_t v1 = static_cast<int32_t>(kmr[j] & 0x0F) - 8;
                    if (km_group == 64) {
                        if (d0 < 64) dg0 += static_cast<int32_t>(qr[d0]) * v0 + static_cast<int32_t>(qr[d1]) * v1;
                        else dg1 += static_cast<int32_t>(qr[d0]) * v0 + static_cast<int32_t>(qr[d1]) * v1;
                    } else {
                        dg0 += static_cast<int32_t>(qr[d0]) * v0 + static_cast<int32_t>(qr[d1]) * v1;
                    }
                }
                out_dot_km_g0[r * n_p + p] = dg0;
                if (out_dot_km_g1) out_dot_km_g1[r * n_p + p] = dg1;
            }
        }
    }
    return 0;
}

int c3_selftest(void) {
    // Compare VNNI int32 dot products against scalar c3_score_exact_ref on random data (tail n_p = 23, g=64 & g=128 & int8)
    const int n_p = 23;
    const int R = 6;
    std::vector<int8_t> kp(n_p * kHeadDim);
    std::vector<uint8_t> km4(n_p * 64);
    std::vector<int8_t> km8(n_p * kHeadDim);
    std::vector<int8_t> q_i8(R * kHeadDim);
    std::vector<uint8_t> q_u8(R * kHeadDim);
    std::vector<uint32_t> qhi4(R * 16, 0), qlo4(R * 16, 0);
    std::vector<int32_t> qsum_g(R * 2, 0);

    uint32_t seed = 0x13572468u;
    auto rng = [&]() -> uint32_t {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    for (auto& x : kp) x = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (auto& x : km8) x = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (auto& x : km4) {
        int u0 = static_cast<int>(rng() % 15) + 1;
        int u1 = static_cast<int>(rng() % 15) + 1;
        x = static_cast<uint8_t>((u0 << 4) | u1);
    }
    for (int r = 0; r < R; ++r) {
        int32_t s0 = 0, s1 = 0;
        for (int d = 0; d < kHeadDim; ++d) {
            int qi = static_cast<int>(rng() % 255) - 127;
            q_i8[r * kHeadDim + d] = static_cast<int8_t>(qi);
            uint8_t qu = static_cast<uint8_t>(qi + 128);
            q_u8[r * kHeadDim + d] = qu;
            if (d < 64) s0 += qi;
            else s1 += qi;
        }
        qsum_g[r * 2 + 0] = s0;
        qsum_g[r * 2 + 1] = s1;
        for (int j = 0; j < 16; ++j) {
            uint32_t hiw = 0, low = 0;
            for (int b = 0; b < 4; ++b) {
                hiw |= static_cast<uint32_t>(q_u8[r * kHeadDim + 8 * j + 2 * b]) << (8 * b);
                low |= static_cast<uint32_t>(q_u8[r * kHeadDim + 8 * j + 2 * b + 1]) << (8 * b);
            }
            qhi4[r * 16 + j] = hiw;
            qlo4[r * 16 + j] = low;
        }
    }

    for (int km_mode : {0, 1}) {
        for (int km_group : (km_mode == 0 ? std::vector<int>{128} : std::vector<int>{64, 128})) {
            std::vector<int32_t> ref_kp(R * n_p), ref_g0(R * n_p), ref_g1(R * n_p);
            const uint8_t* km_p = (km_mode == 0) ? reinterpret_cast<const uint8_t*>(km8.data()) : km4.data();
            c3_score_exact_ref(kp.data(), km_p, n_p, km_mode, km_group, q_i8.data(), R, ref_kp.data(), ref_g0.data(), ref_g1.data());

            for (int p0 = 0; p0 < n_p; p0 += kTilePairs) {
                int valid_p = std::min(kTilePairs, n_p - p0);
                __m512i kp16[32], ksum;
                load_kp_tile_transposed(kp.data() + p0 * kHeadDim, valid_p, kp16, &ksum);
                __m512i km_i8_16[32], kmsum, hi[16], lo[16], usum0, usum1;
                if (km_mode == 0) {
                    load_kp_tile_transposed(km8.data() + p0 * kHeadDim, valid_p, km_i8_16, &kmsum);
                } else {
                    load_km_int4_tile_transposed(km4.data() + p0 * 64, valid_p, km_group, hi, lo, &usum0, &usum1);
                }

                for (int r = 0; r < R; ++r) {
                    const int32_t* qw = reinterpret_cast<const int32_t*>(q_u8.data() + r * kHeadDim);
                    __m512i akp = _mm512_setzero_si512();
                    for (int d4 = 0; d4 < 32; ++d4) akp = _mm512_dpbusd_epi32(akp, _mm512_set1_epi32(qw[d4]), kp16[d4]);
                    __m512i vkp = _mm512_sub_epi32(akp, _mm512_slli_epi32(ksum, 7));
                    int32_t kp_arr[16];
                    _mm512_storeu_si512(reinterpret_cast<__m512i*>(kp_arr), vkp);

                    int32_t g0_arr[16] = {0}, g1_arr[16] = {0};
                    if (km_mode == 0) {
                        __m512i akm = _mm512_setzero_si512();
                        for (int d4 = 0; d4 < 32; ++d4) akm = _mm512_dpbusd_epi32(akm, _mm512_set1_epi32(qw[d4]), km_i8_16[d4]);
                        __m512i vkm = _mm512_sub_epi32(akm, _mm512_slli_epi32(kmsum, 7));
                        _mm512_storeu_si512(reinterpret_cast<__m512i*>(g0_arr), vkm);
                    } else {
                        const uint32_t* qhi = qhi4.data() + r * 16;
                        const uint32_t* qlo = qlo4.data() + r * 16;
                        __m512i ag0 = _mm512_setzero_si512(), ag1 = _mm512_setzero_si512();
                        for (int j = 0; j < 8; ++j) {
                            ag0 = _mm512_dpbusd_epi32(ag0, _mm512_set1_epi32(static_cast<int32_t>(qhi[j])), hi[j]);
                            ag0 = _mm512_dpbusd_epi32(ag0, _mm512_set1_epi32(static_cast<int32_t>(qlo[j])), lo[j]);
                        }
                        for (int j = 8; j < 16; ++j) {
                            if (km_group == 64) {
                                ag1 = _mm512_dpbusd_epi32(ag1, _mm512_set1_epi32(static_cast<int32_t>(qhi[j])), hi[j]);
                                ag1 = _mm512_dpbusd_epi32(ag1, _mm512_set1_epi32(static_cast<int32_t>(qlo[j])), lo[j]);
                            } else {
                                ag0 = _mm512_dpbusd_epi32(ag0, _mm512_set1_epi32(static_cast<int32_t>(qhi[j])), hi[j]);
                                ag0 = _mm512_dpbusd_epi32(ag0, _mm512_set1_epi32(static_cast<int32_t>(qlo[j])), lo[j]);
                            }
                        }
                        if (km_group == 64) {
                            __m512i vg0 = _mm512_sub_epi32(ag0, _mm512_add_epi32(_mm512_slli_epi32(usum0, 7), _mm512_set1_epi32(8 * qsum_g[r * 2 + 0])));
                            __m512i vg1 = _mm512_sub_epi32(ag1, _mm512_add_epi32(_mm512_slli_epi32(usum1, 7), _mm512_set1_epi32(8 * qsum_g[r * 2 + 1])));
                            _mm512_storeu_si512(reinterpret_cast<__m512i*>(g0_arr), vg0);
                            _mm512_storeu_si512(reinterpret_cast<__m512i*>(g1_arr), vg1);
                        } else {
                            int32_t qs_all = 8 * (qsum_g[r * 2 + 0] + qsum_g[r * 2 + 1]);
                            __m512i vg0 = _mm512_sub_epi32(ag0, _mm512_add_epi32(_mm512_slli_epi32(usum0, 7), _mm512_set1_epi32(qs_all)));
                            _mm512_storeu_si512(reinterpret_cast<__m512i*>(g0_arr), vg0);
                        }
                    }

                    for (int lp = 0; lp < valid_p; ++lp) {
                        int p = p0 + lp;
                        if (kp_arr[lp] != ref_kp[r * n_p + p]) return 100 + km_mode * 10 + 1;
                        if (g0_arr[lp] != ref_g0[r * n_p + p]) return 100 + km_mode * 10 + 2;
                        if (km_mode == 1 && km_group == 64 && g1_arr[lp] != ref_g1[r * n_p + p]) return 100 + km_mode * 10 + 3;
                    }
                }
            }
        }
    }
    return 0;
}

} // extern "C"
