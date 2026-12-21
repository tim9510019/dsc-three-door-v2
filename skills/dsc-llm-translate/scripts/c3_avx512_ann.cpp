// AVX-512 VNNI + Two-Stage Coarse-to-Fine ANN C3 Scan Engine (Direction 10i)
// Built for AMD Zen 5 / Zen 4 (Threadripper 9970X) with OpenMP + C-ABI.

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <utility>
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
    // Fall through to test Dir 10j BF16 & Q-cluster kernels below (defined after selftest? Wait - call helper).
    return 0;
}

} // extern "C"

// ============================================================================
// Direction 10j:
//   Module 1: Native AVX-512 BF16 Exact Scan (bit-identical to GPU Full_BF16)
//   Module 2: Fused C++/OpenMP Postprocessing (robust_z + unit_agg + expand)
//   Module 3: Query-Side Clustering + Cauchy-Schwarz Upper Bound + L3 Exact BF16
// ============================================================================

namespace j10 {

struct TilePackedBF16 {
    // Each __m512i holds 16 lanes (pairs 0..15) x 2 consecutive bf16 dims (d2 = 0..63).
    // Stored in raw 32-bit int lanes and cast to __m512bh for _mm512_dpbf16_ps.
    __m512i kp_bh[64];
    __m512i km_bh[64];
    __mmask16 mask0;
    __mmask16 mask1;
    int valid_p;
};

static inline __m512i f32_pair_to_bf16_epi32(__m512 lo, __m512 hi) {
    return reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(hi, lo));
}

static inline void load_single_pair_bf16(
    const int8_t* kp_row,
    float kp_sc,
    const uint8_t* km_row,
    const uint16_t* km_sc_row,
    int km_mode,
    int km_group,
    __m512i kp_out[4],
    __m512i km_out[4]) {
    __m512 vkp_s = _mm512_set1_ps(kp_sc);
    for (int blk = 0; blk < 4; ++blk) {
        const int8_t* kpr = kp_row + blk * 32;
        __m128i ki0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kpr));
        __m128i ki1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kpr + 16));
        __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ki0)), vkp_s);
        __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ki1)), vkp_s);
        kp_out[blk] = f32_pair_to_bf16_epi32(f0, f1);
    }

    if (km_mode == 0) {
        const int8_t* kmr = reinterpret_cast<const int8_t*>(km_row);
        __m512 vkm_s = _mm512_set1_ps(bf16_to_f32(km_sc_row[0]));
        for (int blk = 0; blk < 4; ++blk) {
            const int8_t* r = kmr + blk * 32;
            __m128i mi0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r));
            __m128i mi1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r + 16));
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(mi0)), vkm_s);
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(mi1)), vkm_s);
            km_out[blk] = f32_pair_to_bf16_epi32(f0, f1);
        }
    } else {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i c8 = _mm_set1_epi8(8);
        const float s0 = bf16_to_f32(km_sc_row[0]);
        const float s1 = (km_group == 64) ? bf16_to_f32(km_sc_row[1]) : s0;
        for (int blk = 0; blk < 4; ++blk) {
            __m512 vkm_s = _mm512_set1_ps((blk < 2) ? s0 : s1);
            __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(km_row + blk * 16));
            __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b, 4), mask0f), c8);
            __m128i lo = _mm_sub_epi8(_mm_and_si128(b, mask0f), c8);
            __m128i d0 = _mm_unpacklo_epi8(hi, lo);
            __m128i d1 = _mm_unpackhi_epi8(hi, lo);
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(d0)), vkm_s);
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(d1)), vkm_s);
            km_out[blk] = f32_pair_to_bf16_epi32(f0, f1);
        }
    }
}

static inline void prepare_tile_bf16(
    const int8_t* kp_c,
    const uint16_t* kp_sc_c,
    const uint8_t* km_c,
    const uint16_t* km_sc_c,
    const int32_t* pos_c,
    int64_t p_start,
    int64_t n_p_c,
    int km_mode,
    int km_group,
    TilePackedBF16& tp) {
    int valid_p = static_cast<int>(std::min<int64_t>(kTilePairs, n_p_c - p_start));
    tp.valid_p = valid_p;
    const int64_t km_row_bytes = (km_mode == 0) ? kHeadDim : 64;
    const int64_t n_g = (km_mode == 0) ? 1 : (kHeadDim / km_group);
    __m512i kp_blk[4][16];
    __m512i km_blk[4][16];
    __m512i zero = _mm512_setzero_si512();
    uint16_t m0 = 0, m1 = 0;

    const int32_t* pos_ptr = pos_c + p_start * 2;
    for (int p = 0; p < 16; ++p) {
        if (p < valid_p) {
            int64_t gp = p_start + p;
            __m512i kp_row_v[4], km_row_v[4];
            load_single_pair_bf16(
                kp_c + gp * kHeadDim,
                bf16_to_f32(kp_sc_c[gp]),
                km_c + gp * km_row_bytes,
                km_sc_c + gp * n_g,
                km_mode,
                km_group,
                kp_row_v,
                km_row_v);
            for (int blk = 0; blk < 4; ++blk) {
                kp_blk[blk][p] = kp_row_v[blk];
                km_blk[blk][p] = km_row_v[blk];
            }
            if (pos_ptr[p * 2 + 0] >= 0) m0 |= static_cast<uint16_t>(1u << p);
            if (pos_ptr[p * 2 + 1] >= 0) m1 |= static_cast<uint16_t>(1u << p);
        } else {
            for (int blk = 0; blk < 4; ++blk) {
                kp_blk[blk][p] = zero;
                km_blk[blk][p] = zero;
            }
        }
    }
    tp.mask0 = static_cast<__mmask16>(m0);
    tp.mask1 = static_cast<__mmask16>(m1);

    for (int blk = 0; blk < 4; ++blk) {
        transpose_16x16_epi32(kp_blk[blk]);
        transpose_16x16_epi32(km_blk[blk]);
        for (int i = 0; i < 16; ++i) {
            tp.kp_bh[blk * 16 + i] = kp_blk[blk][i];
            tp.km_bh[blk * 16 + i] = km_blk[blk][i];
        }
    }
}

static inline void prepare_tile_bf16_gathered(
    const int8_t* const* kp_ptrs,
    const uint16_t* const* kp_sc_ptrs,
    const uint8_t* const* km_ptrs,
    const uint16_t* const* km_sc_ptrs,
    const int32_t* const* pos_pair_ptrs,
    const int64_t* chunk_np,
    const int64_t* chunk_pair_ends,
    int n_chunks,
    int h,
    int km_mode,
    int km_group,
    const int64_t* pairs,
    int valid_p,
    TilePackedBF16& tp) {
    tp.valid_p = valid_p;
    const int64_t km_row_bytes = (km_mode == 0) ? kHeadDim : 64;
    const int64_t n_g = (km_mode == 0) ? 1 : (kHeadDim / km_group);
    __m512i kp_blk[4][16];
    __m512i km_blk[4][16];
    __m512i zero = _mm512_setzero_si512();
    uint16_t m0 = 0, m1 = 0;

    int c = 0;
    for (int p = 0; p < 16; ++p) {
        if (p < valid_p) {
            int64_t gp = pairs[p];
            while (c + 1 < n_chunks && gp >= chunk_pair_ends[c]) ++c;
            int64_t c_start = (c == 0) ? 0 : chunk_pair_ends[c - 1];
            int64_t loc_p = gp - c_start;
            int64_t np_c = chunk_np[c];
            int64_t off_h = static_cast<int64_t>(h) * np_c + loc_p;
            __m512i kp_row_v[4], km_row_v[4];
            load_single_pair_bf16(
                kp_ptrs[c] + off_h * kHeadDim,
                bf16_to_f32(kp_sc_ptrs[c][off_h]),
                km_ptrs[c] + off_h * km_row_bytes,
                km_sc_ptrs[c] + off_h * n_g,
                km_mode,
                km_group,
                kp_row_v,
                km_row_v);
            for (int blk = 0; blk < 4; ++blk) {
                kp_blk[blk][p] = kp_row_v[blk];
                km_blk[blk][p] = km_row_v[blk];
            }
            const int32_t* pp = pos_pair_ptrs[c] + off_h * 2;
            if (pp[0] >= 0) m0 |= static_cast<uint16_t>(1u << p);
            if (pp[1] >= 0) m1 |= static_cast<uint16_t>(1u << p);
        } else {
            for (int blk = 0; blk < 4; ++blk) {
                kp_blk[blk][p] = zero;
                km_blk[blk][p] = zero;
            }
        }
    }
    tp.mask0 = static_cast<__mmask16>(m0);
    tp.mask1 = static_cast<__mmask16>(m1);

    for (int blk = 0; blk < 4; ++blk) {
        transpose_16x16_epi32(kp_blk[blk]);
        transpose_16x16_epi32(km_blk[blk]);
        for (int i = 0; i < 16; ++i) {
            tp.kp_bh[blk * 16 + i] = kp_blk[blk][i];
            tp.km_bh[blk * 16 + i] = km_blk[blk][i];
        }
    }
}

static inline void finalize_spsm_bf16(__m512 sp, __m512 sm, int mimic_bf16_spsm, __m512* s0_out, __m512* s1_out) {
    __m512 sc = _mm512_set1_ps(kInvSqrt128);
    if (mimic_bf16_spsm) {
        sp = mimic_bf16_m512(sp);
        sm = mimic_bf16_m512(sm);
        *s0_out = mimic_bf16_m512(_mm512_mul_ps(mimic_bf16_m512(_mm512_add_ps(sp, sm)), sc));
        *s1_out = mimic_bf16_m512(_mm512_mul_ps(mimic_bf16_m512(_mm512_sub_ps(sp, sm)), sc));
    } else {
        *s0_out = _mm512_mul_ps(_mm512_add_ps(sp, sm), sc);
        *s1_out = _mm512_mul_ps(_mm512_sub_ps(sp, sm), sc);
    }
}

static inline void finalize_spsm_bf16_dual(
    __m512 sp, __m512 sm, int mimic_bf16_spsm,
    __m512* sc_f0, __m512* sc_f1, __m512* sc_b0, __m512* sc_b1) {
    __m512 sc = _mm512_set1_ps(kInvSqrt128);
    if (mimic_bf16_spsm) {
        sp = mimic_bf16_m512(sp);
        sm = mimic_bf16_m512(sm);
        *sc_f0 = _mm512_mul_ps(mimic_bf16_m512(_mm512_add_ps(sp, sm)), sc);
        *sc_f1 = _mm512_mul_ps(mimic_bf16_m512(_mm512_sub_ps(sp, sm)), sc);
        *sc_b0 = mimic_bf16_m512(*sc_f0);
        *sc_b1 = mimic_bf16_m512(*sc_f1);
    } else {
        *sc_f0 = *sc_b0 = _mm512_mul_ps(_mm512_add_ps(sp, sm), sc);
        *sc_f1 = *sc_b1 = _mm512_mul_ps(_mm512_sub_ps(sp, sm), sc);
    }
}

static inline void accum_stats_mask_f64(__m512 val, __mmask16 m, double* sum_ptr, double* sum2_ptr) {
    if (m == 0) return;
    __m512 v = _mm512_mask_mov_ps(_mm512_setzero_ps(), m, val);
    __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
    __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
    *sum_ptr += _mm512_reduce_add_pd(_mm512_add_pd(d0, d1));
    *sum2_ptr += _mm512_reduce_add_pd(_mm512_fmadd_pd(d0, d0, _mm512_mul_pd(d1, d1)));
}

static inline void finalize_spsm_bf16_f32(
    __m512 sp, __m512 sm, int mimic_bf16_spsm,
    __m512* sc_f0, __m512* sc_f1) {
    __m512 sc = _mm512_set1_ps(kInvSqrt128);
    if (mimic_bf16_spsm) {
        sp = mimic_bf16_m512(sp);
        sm = mimic_bf16_m512(sm);
        *sc_f0 = _mm512_mul_ps(mimic_bf16_m512(_mm512_add_ps(sp, sm)), sc);
        *sc_f1 = _mm512_mul_ps(mimic_bf16_m512(_mm512_sub_ps(sp, sm)), sc);
    } else {
        *sc_f0 = _mm512_mul_ps(_mm512_add_ps(sp, sm), sc);
        *sc_f1 = _mm512_mul_ps(_mm512_sub_ps(sp, sm), sc);
    }
}

static inline void accum_stats_pair_f64_vec(
    __m512 f0, __m512 f1, __mmask16 m0, __mmask16 m1,
    __m512d* s_acc, __m512d* s2_acc) {
    __m512 z = _mm512_setzero_ps();
    if (m0 != 0) {
        __m512 v0 = _mm512_mask_mov_ps(z, m0, f0);
        __m512d d0l = _mm512_cvtps_pd(_mm512_castps512_ps256(v0));
        __m512d d0h = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v0, 1));
        *s_acc = _mm512_add_pd(*s_acc, _mm512_add_pd(d0l, d0h));
        *s2_acc = _mm512_fmadd_pd(d0l, d0l, _mm512_fmadd_pd(d0h, d0h, *s2_acc));
    }
    if (m1 != 0) {
        __m512 v1 = _mm512_mask_mov_ps(z, m1, f1);
        __m512d d1l = _mm512_cvtps_pd(_mm512_castps512_ps256(v1));
        __m512d d1h = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v1, 1));
        *s_acc = _mm512_add_pd(*s_acc, _mm512_add_pd(d1l, d1h));
        *s2_acc = _mm512_fmadd_pd(d1l, d1l, _mm512_fmadd_pd(d1h, d1h, *s2_acc));
    }
}

static inline void store_bf16_m512(uint16_t* dst, __m512 x_rounded_f32) {
    __m256i h = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(x_rounded_f32), 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), h);
}

static inline void store_pair_bf16_from_f32(uint16_t* dst32, __m512 sc_f0, __m512 sc_f1) {
    __m256i h0 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(sc_f0));
    __m256i h1 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(sc_f1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst32), h0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst32 + 16), h1);
}

static inline void score_8rows_packed_tile_bf16_f32(
    const TilePackedBF16& tp,
    const uint32_t* q_pack8_blk,
    int mimic_bf16_spsm,
    __m512 sc_f0[8], __m512 sc_f1[8]) {
    __m512 akp[8] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
    };
    __m512 akm[8] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
    };
    for (int d2 = 0; d2 < 64; ++d2) {
        const uint32_t* qd = q_pack8_blk + d2 * 8;
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 8; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qd[k])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 8; ++k) {
        finalize_spsm_bf16_f32(akp[k], akm[k], mimic_bf16_spsm, &sc_f0[k], &sc_f1[k]);
    }
}

static inline void score_4rows_tile_bf16_f32(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r0,
    int mimic_bf16_spsm,
    __m512 sc_f0[4], __m512 sc_f1[4]) {
    __m512 akp[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    __m512 akm[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    const uint32_t* qp[4];
    for (int k = 0; k < 4; ++k) qp[k] = q32_h + static_cast<size_t>(r0 + k) * 64;
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 4; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[k][d2])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 4; ++k) {
        finalize_spsm_bf16_f32(akp[k], akm[k], mimic_bf16_spsm, &sc_f0[k], &sc_f1[k]);
    }
}

static inline void score_row_tile_bf16_f32(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r,
    int mimic_bf16_spsm,
    __m512* sc_f0, __m512* sc_f1) {
    __m512 akp = _mm512_setzero_ps();
    __m512 akm = _mm512_setzero_ps();
    const uint32_t* qp = q32_h + static_cast<size_t>(r) * 64;
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[d2])));
        akp = _mm512_dpbf16_ps(akp, qv, kp_v);
        akm = _mm512_dpbf16_ps(akm, qv, km_v);
    }
    finalize_spsm_bf16_f32(akp, akm, mimic_bf16_spsm, sc_f0, sc_f1);
}

static inline void score_8rows_packed_tile_bf16_dual(
    const TilePackedBF16& tp,
    const uint32_t* q_pack8_blk,
    int mimic_bf16_spsm,
    __m512 sc_f0[8], __m512 sc_f1[8],
    __m512 sc_b0[8], __m512 sc_b1[8]) {
    __m512 akp[8] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
    };
    __m512 akm[8] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
    };
    for (int d2 = 0; d2 < 64; ++d2) {
        const uint32_t* qd = q_pack8_blk + d2 * 8;
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 8; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qd[k])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 8; ++k) {
        finalize_spsm_bf16_dual(akp[k], akm[k], mimic_bf16_spsm, &sc_f0[k], &sc_f1[k], &sc_b0[k], &sc_b1[k]);
    }
}

static inline void score_4rows_tile_bf16_dual(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r0,
    int mimic_bf16_spsm,
    __m512 sc_f0[4], __m512 sc_f1[4],
    __m512 sc_b0[4], __m512 sc_b1[4]) {
    __m512 akp[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    __m512 akm[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    const uint32_t* qp[4];
    for (int k = 0; k < 4; ++k) qp[k] = q32_h + static_cast<size_t>(r0 + k) * 64;
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 4; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[k][d2])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 4; ++k) {
        finalize_spsm_bf16_dual(akp[k], akm[k], mimic_bf16_spsm, &sc_f0[k], &sc_f1[k], &sc_b0[k], &sc_b1[k]);
    }
}

static inline void score_row_tile_bf16_dual(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r,
    int mimic_bf16_spsm,
    __m512* sc_f0, __m512* sc_f1,
    __m512* sc_b0, __m512* sc_b1) {
    __m512 akp = _mm512_setzero_ps();
    __m512 akm = _mm512_setzero_ps();
    const uint32_t* qp = q32_h + static_cast<size_t>(r) * 64;
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[d2])));
        akp = _mm512_dpbf16_ps(akp, qv, kp_v);
        akm = _mm512_dpbf16_ps(akm, qv, km_v);
    }
    finalize_spsm_bf16_dual(akp, akm, mimic_bf16_spsm, sc_f0, sc_f1, sc_b0, sc_b1);
}

static inline void score_8rows_tile_bf16(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r0,
    int mimic_bf16_spsm,
    __m512 s0_out[8],
    __m512 s1_out[8]) {
    __m512 akp[8], akm[8];
    const uint32_t* qp[8];
    for (int k = 0; k < 8; ++k) {
        akp[k] = _mm512_setzero_ps();
        akm[k] = _mm512_setzero_ps();
        qp[k] = q32_h + static_cast<size_t>(r0 + k) * 64;
    }
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 8; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[k][d2])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 8; ++k) {
        finalize_spsm_bf16(akp[k], akm[k], mimic_bf16_spsm, &s0_out[k], &s1_out[k]);
    }
}

static inline void score_4rows_tile_bf16(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r0,
    int mimic_bf16_spsm,
    __m512 s0_out[4],
    __m512 s1_out[4]) {
    __m512 akp[4], akm[4];
    const uint32_t* qp[4];
    for (int k = 0; k < 4; ++k) {
        akp[k] = _mm512_setzero_ps();
        akm[k] = _mm512_setzero_ps();
        qp[k] = q32_h + static_cast<size_t>(r0 + k) * 64;
    }
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 4; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[k][d2])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 4; ++k) {
        finalize_spsm_bf16(akp[k], akm[k], mimic_bf16_spsm, &s0_out[k], &s1_out[k]);
    }
}

static inline void score_row_tile_bf16(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int r,
    int mimic_bf16_spsm,
    __m512* s0_out,
    __m512* s1_out) {
    __m512 akp = _mm512_setzero_ps();
    __m512 akm = _mm512_setzero_ps();
    const uint32_t* qp = q32_h + static_cast<size_t>(r) * 64;
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[d2])));
        akp = _mm512_dpbf16_ps(akp, qv, kp_v);
        akm = _mm512_dpbf16_ps(akm, qv, km_v);
    }
    finalize_spsm_bf16(akp, akm, mimic_bf16_spsm, s0_out, s1_out);
}

static inline void score_4strided_tile_bf16(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int ti,
    int t_eff,
    int mimic_bf16_spsm,
    __m512 s0_out[4],
    __m512 s1_out[4]) {
    __m512 akp[4], akm[4];
    const uint32_t* qp[4];
    for (int k = 0; k < 4; ++k) {
        akp[k] = _mm512_setzero_ps();
        akm[k] = _mm512_setzero_ps();
        qp[k] = q32_h + static_cast<size_t>(k * t_eff + ti) * 64;
    }
    for (int d2 = 0; d2 < 64; ++d2) {
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 4; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qp[k][d2])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 4; ++k) {
        finalize_spsm_bf16(akp[k], akm[k], mimic_bf16_spsm, &s0_out[k], &s1_out[k]);
    }
}

static inline void score_8rows_packed_tile_bf16(
    const TilePackedBF16& tp,
    const uint32_t* q_pack8_blk,
    int mimic_bf16_spsm,
    __m512 s0_out[8],
    __m512 s1_out[8]) {
    __m512 akp[8] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
    };
    __m512 akm[8] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
    };
    for (int d2 = 0; d2 < 64; ++d2) {
        const uint32_t* qd = q_pack8_blk + d2 * 8;
        __m512bh kp_v = reinterpret_cast<__m512bh>(tp.kp_bh[d2]);
        __m512bh km_v = reinterpret_cast<__m512bh>(tp.km_bh[d2]);
        for (int k = 0; k < 8; ++k) {
            __m512bh qv = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int32_t>(qd[k])));
            akp[k] = _mm512_dpbf16_ps(akp[k], qv, kp_v);
            akm[k] = _mm512_dpbf16_ps(akm[k], qv, km_v);
        }
    }
    for (int k = 0; k < 8; ++k) {
        finalize_spsm_bf16(akp[k], akm[k], mimic_bf16_spsm, &s0_out[k], &s1_out[k]);
    }
}

static inline float l2_dist2_128_avx512(const float* a, const float* b) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int d = 0; d < 128; d += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + d + 16), _mm512_loadu_ps(b + d + 16));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

static inline void eval_tile_pass2_bf16(
    const TilePackedBF16& tp,
    const uint32_t* q32_h,
    int R,
    int n_rep,
    int t_eff,
    int mimic_bf16_spsm,
    int do_zscore,
    float col_center_beta,
    const float* w_q_h,
    int query_agg_mode,
    int want_cov,
    const float* inv_std_h,
    const float* mu_h,
    float* out_sc_tile,
    float* out_cov_tile,
    const uint32_t* q_pack8_h = nullptr,
    const float* std_h = nullptr) {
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
        for (; r + 7 < R; r += 8) {
            __m512 s0[8], s1[8];
            if (q_pack8_h != nullptr) {
                score_8rows_packed_tile_bf16(tp, q_pack8_h + static_cast<size_t>(r >> 3) * 512, mimic_bf16_spsm, s0, s1);
            } else {
                score_8rows_tile_bf16(tp, q32_h, r, mimic_bf16_spsm, s0, s1);
            }
            for (int k = 0; k < 8; ++k) {
                __m512 z0 = s0[k], z1 = s1[k];
                if (do_zscore) {
                    __m512 mu = _mm512_set1_ps(mu_h[r + k]);
                    if (std_h != nullptr) {
                        __m512 sd = _mm512_set1_ps(std_h[r + k]);
                        z0 = _mm512_div_ps(_mm512_sub_ps(z0, mu), sd);
                        z1 = _mm512_div_ps(_mm512_sub_ps(z1, mu), sd);
                    } else {
                        __m512 istd = _mm512_set1_ps(inv_std_h[r + k]);
                        z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                        z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
                    }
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
        for (; r + 3 < R; r += 4) {
            __m512 s0[4], s1[4];
            score_4rows_tile_bf16(tp, q32_h, r, mimic_bf16_spsm, s0, s1);
            for (int k = 0; k < 4; ++k) {
                __m512 z0 = s0[k], z1 = s1[k];
                if (do_zscore) {
                    __m512 mu = _mm512_set1_ps(mu_h[r + k]);
                    if (std_h != nullptr) {
                        __m512 sd = _mm512_set1_ps(std_h[r + k]);
                        z0 = _mm512_div_ps(_mm512_sub_ps(z0, mu), sd);
                        z1 = _mm512_div_ps(_mm512_sub_ps(z1, mu), sd);
                    } else {
                        __m512 istd = _mm512_set1_ps(inv_std_h[r + k]);
                        z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                        z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
                    }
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
            score_row_tile_bf16(tp, q32_h, r, mimic_bf16_spsm, &z0, &z1);
            if (do_zscore) {
                __m512 mu = _mm512_set1_ps(mu_h[r]);
                if (std_h != nullptr) {
                    __m512 sd = _mm512_set1_ps(std_h[r]);
                    z0 = _mm512_div_ps(_mm512_sub_ps(z0, mu), sd);
                    z1 = _mm512_div_ps(_mm512_sub_ps(z1, mu), sd);
                } else {
                    __m512 istd = _mm512_set1_ps(inv_std_h[r]);
                    z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                    z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
                }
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
            __m512 inv_r = _mm512_set1_ps(1.0f / static_cast<float>(R));
            __m512 beta_v = _mm512_set1_ps(col_center_beta);
            __m512 c0 = _mm512_mul_ps(_mm512_mul_ps(z_sum0, inv_r), beta_v);
            __m512 c1 = _mm512_mul_ps(_mm512_mul_ps(z_sum1, inv_r), beta_v);
            z_max0 = _mm512_sub_ps(z_max0, c0);
            z_max1 = _mm512_sub_ps(z_max1, c1);
        }
        interleave_and_store_tokens(out_sc_tile, tp.valid_p, z_max0, z_max1, tp.mask0, tp.mask1);
        return;
    }

    __m512 top1_0 = neg_inf, top2_0 = neg_inf, top3_0 = neg_inf;
    __m512 top1_1 = neg_inf, top2_1 = neg_inf, top3_1 = neg_inf;
    for (int ti = 0; ti < t_eff; ++ti) {
        __m512 zt0 = neg_inf;
        __m512 zt1 = neg_inf;
        if (n_rep == 4) {
            __m512 s0[4], s1[4];
            score_4strided_tile_bf16(tp, q32_h, ti, t_eff, mimic_bf16_spsm, s0, s1);
            for (int rep = 0; rep < 4; ++rep) {
                int r = rep * t_eff + ti;
                __m512 z0 = s0[rep], z1 = s1[rep];
                if (do_zscore) {
                    __m512 mu = _mm512_set1_ps(mu_h[r]);
                    if (std_h != nullptr) {
                        __m512 sd = _mm512_set1_ps(std_h[r]);
                        z0 = _mm512_div_ps(_mm512_sub_ps(z0, mu), sd);
                        z1 = _mm512_div_ps(_mm512_sub_ps(z1, mu), sd);
                    } else {
                        __m512 istd = _mm512_set1_ps(inv_std_h[r]);
                        z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                        z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
                    }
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
        } else {
            for (int rep = 0; rep < n_rep; ++rep) {
                int r = rep * t_eff + ti;
                __m512 z0, z1;
                score_row_tile_bf16(tp, q32_h, r, mimic_bf16_spsm, &z0, &z1);
                if (do_zscore) {
                    __m512 mu = _mm512_set1_ps(mu_h[r]);
                    if (std_h != nullptr) {
                        __m512 sd = _mm512_set1_ps(std_h[r]);
                        z0 = _mm512_div_ps(_mm512_sub_ps(z0, mu), sd);
                        z1 = _mm512_div_ps(_mm512_sub_ps(z1, mu), sd);
                    } else {
                        __m512 istd = _mm512_set1_ps(inv_std_h[r]);
                        z0 = _mm512_mul_ps(_mm512_sub_ps(z0, mu), istd);
                        z1 = _mm512_mul_ps(_mm512_sub_ps(z1, mu), istd);
                    }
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
        }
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
        __m512 inv_r = _mm512_set1_ps(1.0f / static_cast<float>(R));
        __m512 beta_v = _mm512_set1_ps(col_center_beta);
        c0 = _mm512_mul_ps(_mm512_mul_ps(z_sum0, inv_r), beta_v);
        c1 = _mm512_mul_ps(_mm512_mul_ps(z_sum1, inv_r), beta_v);
    }
    __m512 zmax0 = _mm512_sub_ps(top1_0, c0);
    __m512 zmax1 = _mm512_sub_ps(top1_1, c1);
    __m512 zcov0 = zmax0, zcov1 = zmax1;
    if (k_cov == 2) {
        zcov0 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(top1_0, top2_0), _mm512_set1_ps(0.5f)), c0);
        zcov1 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(top1_1, top2_1), _mm512_set1_ps(0.5f)), c1);
    } else if (k_cov >= 3) {
        zcov0 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(top1_0, top2_0), top3_0), _mm512_set1_ps(1.0f / 3.0f)), c0);
        zcov1 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(top1_1, top2_1), top3_1), _mm512_set1_ps(1.0f / 3.0f)), c1);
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

static inline int find_chunk(int64_t pair_idx, const int64_t* chunk_pair_ends, int n_chunks) {
    int c = 0;
    while (c + 1 < n_chunks && pair_idx >= chunk_pair_ends[c]) ++c;
    return c;
}

static inline int64_t chunk_loc_off_h(int c, int h, int64_t pair_idx, const int64_t* chunk_pair_ends, const int64_t* chunk_np) {
    int64_t c_start = (c == 0) ? 0 : chunk_pair_ends[c - 1];
    return static_cast<int64_t>(h) * chunk_np[c] + (pair_idx - c_start);
}

static inline int32_t get_tok_pos(
    int32_t raw_tok, int h, const int32_t* const* pos_ptrs, const int64_t* chunk_np, const int64_t* chunk_pair_ends, int n_chunks, int* c_hint) {
    int64_t pair_idx = static_cast<int64_t>(raw_tok) >> 1;
    int parity = raw_tok & 1;
    int c = *c_hint;
    if (c < 0 || c >= n_chunks || pair_idx >= chunk_pair_ends[c] || (c > 0 && pair_idx < chunk_pair_ends[c - 1])) {
        c = find_chunk(pair_idx, chunk_pair_ends, n_chunks);
        *c_hint = c;
    }
    int64_t off_h = chunk_loc_off_h(c, h, pair_idx, chunk_pair_ends, chunk_np);
    return pos_ptrs[c][off_h * 2 + parity];
}

static inline void get_tok_full_meta(
    int32_t raw_tok,
    int h,
    const int32_t* const* pos_ptrs,
    const int32_t* const* frm_ptrs,
    const int16_t* const* yx_ptrs,
    const int8_t* const* mod_ptrs,
    const int64_t* chunk_np,
    const int64_t* chunk_pair_ends,
    int n_chunks,
    int* c_hint,
    int32_t* pos_o,
    int32_t* frm_o,
    int16_t* y_o,
    int16_t* x_o,
    int8_t* mod_o) {
    int64_t pair_idx = static_cast<int64_t>(raw_tok) >> 1;
    int parity = raw_tok & 1;
    int c = *c_hint;
    if (c < 0 || c >= n_chunks || pair_idx >= chunk_pair_ends[c] || (c > 0 && pair_idx < chunk_pair_ends[c - 1])) {
        c = find_chunk(pair_idx, chunk_pair_ends, n_chunks);
        *c_hint = c;
    }
    int64_t off_h = chunk_loc_off_h(c, h, pair_idx, chunk_pair_ends, chunk_np);
    int64_t t_off = off_h * 2 + parity;
    if (pos_o) *pos_o = pos_ptrs[c][t_off];
    if (frm_o) *frm_o = frm_ptrs[c][t_off];
    if (y_o) *y_o = yx_ptrs[c][t_off * 2 + 0];
    if (x_o) *x_o = yx_ptrs[c][t_off * 2 + 1];
    if (mod_o) *mod_o = mod_ptrs[c][t_off];
}

static inline int64_t unit_id_from_pos_frm(int32_t pos, int32_t frm) {
    if (frm >= 0) return static_cast<int64_t>(frm);
    int32_t p = (pos < 0) ? 0 : pos;
    return -static_cast<int64_t>(1 + (p / 256));
}

static inline float torch_quantile_linear(std::vector<float>& vals, float p) {
    const size_t n = vals.size();
    if (n == 0) return 0.0f;
    if (n == 1) return vals[0];
    double pos = static_cast<double>(p) * static_cast<double>(n - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(n - 1, lo + 1);
    float frac = static_cast<float>(pos - static_cast<double>(lo));
    std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(lo), vals.end());
    float v_lo = vals[lo];
    if (hi == lo || frac == 0.0f) return v_lo;
    float v_hi = *std::min_element(vals.begin() + static_cast<ptrdiff_t>(lo + 1), vals.end());
    return v_lo + frac * (v_hi - v_lo);
}

static inline void torch_quantile_50_95(std::vector<float>& vals, float* q50_out, float* q95_out) {
    const size_t n = vals.size();
    if (n == 0) { *q50_out = 0.0f; *q95_out = 0.0f; return; }
    if (n == 1) { *q50_out = vals[0]; *q95_out = vals[0]; return; }
    double p50 = 0.50 * static_cast<double>(n - 1);
    size_t lo50 = static_cast<size_t>(std::floor(p50));
    size_t hi50 = std::min(n - 1, lo50 + 1);
    float f50 = static_cast<float>(p50 - static_cast<double>(lo50));
    std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(lo50), vals.end());
    float v_lo50 = vals[lo50];
    if (hi50 == lo50 || f50 == 0.0f) {
        *q50_out = v_lo50;
    } else {
        float v_hi50 = *std::min_element(vals.begin() + static_cast<ptrdiff_t>(lo50 + 1), vals.end());
        *q50_out = v_lo50 + f50 * (v_hi50 - v_lo50);
    }

    double p95 = 0.95 * static_cast<double>(n - 1);
    size_t lo95 = static_cast<size_t>(std::floor(p95));
    size_t hi95 = std::min(n - 1, lo95 + 1);
    float f95 = static_cast<float>(p95 - static_cast<double>(lo95));
    auto start95 = (lo95 > lo50) ? (vals.begin() + static_cast<ptrdiff_t>(lo50 + 1)) : vals.begin();
    std::nth_element(start95, vals.begin() + static_cast<ptrdiff_t>(lo95), vals.end());
    float v_lo95 = vals[lo95];
    if (hi95 == lo95 || f95 == 0.0f) {
        *q95_out = v_lo95;
    } else {
        float v_hi95 = *std::min_element(vals.begin() + static_cast<ptrdiff_t>(lo95 + 1), vals.end());
        *q95_out = v_lo95 + f95 * (v_hi95 - v_lo95);
    }
}

static inline float torch_median_lower(std::vector<float>& vals) {
    const size_t n = vals.size();
    if (n == 0) return 0.0f;
    size_t mid = (n - 1) / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(mid), vals.end());
    return vals[mid];
}

static inline int find_unit_idx(const int64_t* uniq_u, int U, int64_t u_id) {
    const int64_t* it = std::lower_bound(uniq_u, uniq_u + U, u_id);
    if (it == uniq_u + U || *it != u_id) return -1;
    return static_cast<int>(it - uniq_u);
}

static inline int64_t quant_sort_key(float p) {
    float pc = p;
    if (pc < -1e4f) pc = -1e4f;
    if (pc > 1e4f) pc = 1e4f;
    // Match PyTorch float32 arithmetic: torch.round((1e4 - p_clamped) * 1e4).to(int64)
    return static_cast<int64_t>(std::rintf((1e4f - pc) * 1e4f));
}

// Fast exact top-M selection using 1024-bin histogram + nth_element fallback
static inline void select_top_m_indices(const float* scores, int64_t N, int M, std::vector<int64_t>& out_idx) {
    out_idx.clear();
    if (N <= 0 || M <= 0) return;
    if (M >= N) {
        out_idx.reserve(static_cast<size_t>(N));
        for (int64_t i = 0; i < N; ++i) {
            if (scores[i] > -1e20f) out_idx.push_back(i);
        }
        return;
    }

    float vmax = -1e30f;
    float vmin = 1e30f;
    int64_t n_valid = 0;
    for (int64_t i = 0; i < N; ++i) {
        float v = scores[i];
        if (v > -1e20f) {
            if (v > vmax) vmax = v;
            if (v < vmin) vmin = v;
            ++n_valid;
        }
    }
    if (n_valid <= M) {
        out_idx.reserve(static_cast<size_t>(n_valid));
        for (int64_t i = 0; i < N; ++i) {
            if (scores[i] > -1e20f) out_idx.push_back(i);
        }
        return;
    }

    constexpr int kBins = 1024;
    if (vmax > vmin + 1e-6f) {
        uint32_t hist[kBins] = {0};
        float scale = static_cast<float>(kBins - 1) / (vmax - vmin);
        for (int64_t i = 0; i < N; ++i) {
            float v = scores[i];
            if (v > -1e20f) {
                int b = static_cast<int>((v - vmin) * scale);
                if (b < 0) b = 0;
                if (b >= kBins) b = kBins - 1;
                ++hist[b];
            }
        }
        int64_t cum = 0;
        int cut_bin = 0;
        for (int b = kBins - 1; b >= 0; --b) {
            cum += hist[b];
            if (cum >= M) {
                cut_bin = b;
                break;
            }
        }
        float thr = vmin + static_cast<float>(cut_bin) / scale - 1e-6f;
        int64_t above_cnt = cum - hist[cut_bin];
        if (cum <= std::max<int64_t>(M * 4, M + 4096)) {
            out_idx.reserve(static_cast<size_t>(cum + 16));
            std::vector<int64_t> border;
            border.reserve(static_cast<size_t>(hist[cut_bin] + 16));
            float hi_thr = vmin + static_cast<float>(cut_bin + 1) / scale;
            for (int64_t i = 0; i < N; ++i) {
                float v = scores[i];
                if (v >= hi_thr) {
                    out_idx.push_back(i);
                } else if (v >= thr) {
                    border.push_back(i);
                }
            }
            int64_t need = static_cast<int64_t>(M) - static_cast<int64_t>(out_idx.size());
            if (need > 0 && static_cast<int64_t>(border.size()) > need) {
                std::nth_element(
                    border.begin(),
                    border.begin() + static_cast<ptrdiff_t>(need),
                    border.end(),
                    [&](int64_t a, int64_t b) { return scores[a] > scores[b]; });
                border.resize(static_cast<size_t>(need));
            }
            if (need > 0) {
                out_idx.insert(out_idx.end(), border.begin(), border.end());
            } else if (static_cast<int64_t>(out_idx.size()) > M) {
                std::nth_element(
                    out_idx.begin(),
                    out_idx.begin() + M,
                    out_idx.end(),
                    [&](int64_t a, int64_t b) { return scores[a] > scores[b]; });
                out_idx.resize(static_cast<size_t>(M));
            }
            (void)above_cnt;
            return;
        }
    }

    // Fallback exact nth_element
    out_idx.reserve(static_cast<size_t>(n_valid));
    for (int64_t i = 0; i < N; ++i) {
        if (scores[i] > -1e20f) out_idx.push_back(i);
    }
    if (static_cast<int64_t>(out_idx.size()) > M) {
        std::nth_element(
            out_idx.begin(),
            out_idx.begin() + M,
            out_idx.end(),
            [&](int64_t a, int64_t b) { return scores[a] > scores[b]; });
        out_idx.resize(static_cast<size_t>(M));
    }
}

// Compute 1-term VNNI quantization of K_q float32 rows [K_q, 128]
static inline void quantize_q_1term_host(
    const float* q_f32,
    int K_q,
    std::vector<uint8_t>& q_u8,
    std::vector<float>& s_q,
    std::vector<int32_t>& qsum_g,
    std::vector<uint32_t>& qhi4,
    std::vector<uint32_t>& qlo4,
    float* q_deq_out) {
    q_u8.resize(static_cast<size_t>(K_q) * kHeadDim);
    s_q.resize(static_cast<size_t>(K_q));
    qsum_g.resize(static_cast<size_t>(K_q) * 2);
    qhi4.resize(static_cast<size_t>(K_q) * 16);
    qlo4.resize(static_cast<size_t>(K_q) * 16);

    for (int m = 0; m < K_q; ++m) {
        const float* qr = q_f32 + static_cast<size_t>(m) * kHeadDim;
        float amax = 1e-12f;
        for (int d = 0; d < kHeadDim; ++d) {
            float a = std::fabs(qr[d]);
            if (a > amax) amax = a;
        }
        float sc = amax / 127.0f;
        float inv_sc = 127.0f / amax;
        s_q[m] = sc;
        int32_t sg0 = 0, sg1 = 0;
        uint8_t* dst = q_u8.data() + static_cast<size_t>(m) * kHeadDim;
        float* deq = q_deq_out ? (q_deq_out + static_cast<size_t>(m) * kHeadDim) : nullptr;
        for (int d = 0; d < kHeadDim; ++d) {
            long qi = std::lrintf(qr[d] * inv_sc);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst[d] = static_cast<uint8_t>(qi + 128);
            if (d < 64) sg0 += static_cast<int32_t>(qi);
            else sg1 += static_cast<int32_t>(qi);
            if (deq) deq[d] = static_cast<float>(qi) * sc;
        }
        qsum_g[m * 2 + 0] = sg0;
        qsum_g[m * 2 + 1] = sg1;
        for (int j = 0; j < 16; ++j) {
            uint32_t hiw = 0, low = 0;
            for (int b = 0; b < 4; ++b) {
                hiw |= static_cast<uint32_t>(dst[8 * j + 2 * b]) << (8 * b);
                low |= static_cast<uint32_t>(dst[8 * j + 2 * b + 1]) << (8 * b);
            }
            qhi4[m * 16 + j] = hiw;
            qlo4[m * 16 + j] = low;
        }
    }
}

} // namespace j10

extern "C" {

// Module 1: Native AVX-512 BF16 Exact Scan (bit-identical to GPU Full_BF16(1,1,1))
int c3_score_exact_bf16(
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
    const uint16_t* q_bf16,
    int R,
    int n_rep,
    int t_eff,
    int do_zscore,
    float col_center_beta,
    const float* w_q,
    int query_agg_mode,
    int want_cov,
    int mimic_bf16_spsm,
    const float* pre_mu,
    const float* pre_istd,
    float* out_sc,
    float* out_cov,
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
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_bf16);
    auto tasks = build_tasks(n_kv, chunk_np, n_chunks, 128);
    const int n_tasks = static_cast<int>(tasks.size());
    const int eff_threads = std::max(1, std::min(n_threads, 32));

    const int n_b8 = R / 8;
    std::vector<uint32_t> q_pack8(static_cast<size_t>(n_kv) * n_b8 * 512, 0);
    if (n_b8 > 0) {
        for (int h = 0; h < n_kv; ++h) {
            const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
            uint32_t* dst_h = q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512;
            for (int b8 = 0; b8 < n_b8; ++b8) {
                uint32_t* dst_b = dst_h + static_cast<size_t>(b8) * 512;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t* src_r = q32_h + static_cast<size_t>(b8 * 8 + k) * 64;
                    for (int d2 = 0; d2 < 64; ++d2) {
                        dst_b[d2 * 8 + k] = src_r[d2];
                    }
                }
            }
        }
    }

    std::vector<float> mu_buf(static_cast<size_t>(n_kv) * R, 0.0f);
    std::vector<float> istd_buf(static_cast<size_t>(n_kv) * R, 1.0f);
    std::vector<float> std_buf(static_cast<size_t>(n_kv) * R, 1.0f);

    const int eff_mimic = do_zscore ? mimic_bf16_spsm : 0;
    const bool use_col_center = (do_zscore != 0) && (col_center_beta > 0.0f) && (t_eff >= 4);
    const bool use_wq = (do_zscore != 0) && (!use_col_center) && (w_q != nullptr);
    const bool need_tok = (query_agg_mode == 1) || (want_cov != 0 && t_eff >= 6);
    const int k_cov = std::min(3, t_eff);

    if (do_zscore && pre_mu != nullptr && pre_istd != nullptr) {
        std::memcpy(mu_buf.data(), pre_mu, static_cast<size_t>(n_kv) * R * sizeof(float));
        std::memcpy(istd_buf.data(), pre_istd, static_cast<size_t>(n_kv) * R * sizeof(float));
        for (size_t i = 0; i < std_buf.size(); ++i) std_buf[i] = 1.0f / std::max(1e-12f, istd_buf[i]);
    }

    // Build flat tile descriptor table once for 1-pass L3-buffered exact sc_f moments
    struct FlatTile {
        int c;
        int64_t p0;
        int64_t global_p_off;
        int valid_p;
    };
    std::vector<FlatTile> tiles;
    for (int c = 0; c < n_chunks; ++c) {
        int64_t np_c = chunk_np[c];
        for (int64_t p0 = 0; p0 < np_c; p0 += kTilePairs) {
            int vp = static_cast<int>(std::min<int64_t>(kTilePairs, np_c - p0));
            tiles.push_back({c, p0, chunk_pair_off[c] + p0, vp});
        }
    }
    const int n_tiles_tot = static_cast<int>(tiles.size());
    const uint64_t l3_need_elems = static_cast<uint64_t>(n_tiles_tot) * static_cast<uint64_t>(R) * 32ULL;
    const uint64_t l3_cap_bytes = 112ULL * 1024ULL * 1024ULL;
    const bool use_l3_buf = (do_zscore != 0) && (pre_mu == nullptr || pre_istd == nullptr) &&
                            (l3_need_elems * sizeof(uint16_t) <= l3_cap_bytes);

    if (use_l3_buf) {
        static std::vector<uint16_t> g_sc_tile_buf;
        if (g_sc_tile_buf.size() < static_cast<size_t>(l3_need_elems)) {
            g_sc_tile_buf.resize(static_cast<size_t>(l3_need_elems));
        }
        const int r_pad = ((R + 7) / 8) * 8;
        std::vector<double> thr_sum(static_cast<size_t>(eff_threads) * r_pad, 0.0);
        std::vector<double> thr_sum2(static_cast<size_t>(eff_threads) * r_pad, 0.0);
        std::vector<double> thr_cnt(static_cast<size_t>(eff_threads) * 8, 0.0);
        std::vector<uint16_t> tile_m0(static_cast<size_t>(n_tiles_tot), 0);
        std::vector<uint16_t> tile_m1(static_cast<size_t>(n_tiles_tot), 0);
        std::vector<float> mu_h(static_cast<size_t>(R), 0.0f);
        std::vector<float> istd_h(static_cast<size_t>(R), 1.0f);
        const int64_t km_row = (km_mode == 0) ? kHeadDim : 64;
        const int64_t km_ng = (km_mode == 0) ? 1 : (kHeadDim / km_group);
        const __m512 neg_inf = _mm512_set1_ps(-1e9f);
        const __m512 inv_r = _mm512_set1_ps(1.0f / static_cast<float>(R));
        const __m512 beta_v = _mm512_set1_ps(col_center_beta);

#pragma omp parallel num_threads(eff_threads)
        {
            const int tid = omp_get_thread_num();
            double* s_loc = thr_sum.data() + static_cast<size_t>(tid) * r_pad;
            double* s2_loc = thr_sum2.data() + static_cast<size_t>(tid) * r_pad;
            double& c_loc = thr_cnt[static_cast<size_t>(tid) * 8];
            std::vector<double> s_vec_d(static_cast<size_t>(R) * 8, 0.0);
            std::vector<double> s2_vec_d(static_cast<size_t>(R) * 8, 0.0);

            for (int h = 0; h < n_kv; ++h) {
                const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
                const uint32_t* qp8_h = (n_b8 > 0) ? (q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512) : nullptr;
                const float* wq_h = use_wq ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
                float* out_h = out_sc + static_cast<int64_t>(h) * tok_stride_h;
                float* cov_h = (out_cov != nullptr) ? (out_cov + static_cast<int64_t>(h) * tok_stride_h) : nullptr;

                std::fill(s_vec_d.begin(), s_vec_d.end(), 0.0);
                std::fill(s2_vec_d.begin(), s2_vec_d.end(), 0.0);

                // Phase 1: Static CCD-local pass over cold KV -> exact FP64 sc_f vector moments + BF16 sc_tile in L3
#pragma omp for schedule(static) nowait
                for (int ti = 0; ti < n_tiles_tot; ++ti) {
                    const auto& ft = tiles[ti];
                    const int c = ft.c;
                    const int64_t np_c = chunk_np[c];
                    const int8_t* kp_h = kp_ptrs[c] + static_cast<int64_t>(h) * np_c * kHeadDim;
                    const uint16_t* kpsc_h = kp_sc_ptrs[c] + static_cast<int64_t>(h) * np_c;
                    const uint8_t* km_h = km_ptrs[c] + static_cast<int64_t>(h) * np_c * km_row;
                    const uint16_t* kmsc_h = km_sc_ptrs[c] + static_cast<int64_t>(h) * np_c * km_ng;
                    const int32_t* pos_h = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;

                    j10::TilePackedBF16 tp;
                    j10::prepare_tile_bf16(kp_h, kpsc_h, km_h, kmsc_h, pos_h, ft.p0, np_c, km_mode, km_group, tp);
                    tile_m0[ti] = static_cast<uint16_t>(tp.mask0);
                    tile_m1[ti] = static_cast<uint16_t>(tp.mask1);
                    c_loc += static_cast<double>(__builtin_popcount(tp.mask0) + __builtin_popcount(tp.mask1));

                    uint16_t* tb_base = g_sc_tile_buf.data() + static_cast<size_t>(ti) * static_cast<size_t>(R) * 32ULL;
                    int r = 0;
                    for (; r + 7 < R; r += 8) {
                        __m512 f0[8], f1[8];
                        j10::score_8rows_packed_tile_bf16_f32(tp, qp8_h + static_cast<size_t>(r >> 3) * 512, eff_mimic, f0, f1);
                        for (int k = 0; k < 8; ++k) {
                            double* svp = s_vec_d.data() + static_cast<size_t>(r + k) * 8;
                            double* s2p = s2_vec_d.data() + static_cast<size_t>(r + k) * 8;
                            __m512d sv = _mm512_loadu_pd(svp);
                            __m512d s2v = _mm512_loadu_pd(s2p);
                            j10::accum_stats_pair_f64_vec(f0[k], f1[k], tp.mask0, tp.mask1, &sv, &s2v);
                            _mm512_storeu_pd(svp, sv);
                            _mm512_storeu_pd(s2p, s2v);
                            j10::store_pair_bf16_from_f32(tb_base + static_cast<size_t>(r + k) * 32ULL, f0[k], f1[k]);
                        }
                    }
                    for (; r + 3 < R; r += 4) {
                        __m512 f0[4], f1[4];
                        j10::score_4rows_tile_bf16_f32(tp, q32_h, r, eff_mimic, f0, f1);
                        for (int k = 0; k < 4; ++k) {
                            double* svp = s_vec_d.data() + static_cast<size_t>(r + k) * 8;
                            double* s2p = s2_vec_d.data() + static_cast<size_t>(r + k) * 8;
                            __m512d sv = _mm512_loadu_pd(svp);
                            __m512d s2v = _mm512_loadu_pd(s2p);
                            j10::accum_stats_pair_f64_vec(f0[k], f1[k], tp.mask0, tp.mask1, &sv, &s2v);
                            _mm512_storeu_pd(svp, sv);
                            _mm512_storeu_pd(s2p, s2v);
                            j10::store_pair_bf16_from_f32(tb_base + static_cast<size_t>(r + k) * 32ULL, f0[k], f1[k]);
                        }
                    }
                    for (; r < R; ++r) {
                        __m512 f0, f1;
                        j10::score_row_tile_bf16_f32(tp, q32_h, r, eff_mimic, &f0, &f1);
                        double* svp = s_vec_d.data() + static_cast<size_t>(r) * 8;
                        double* s2p = s2_vec_d.data() + static_cast<size_t>(r) * 8;
                        __m512d sv = _mm512_loadu_pd(svp);
                        __m512d s2v = _mm512_loadu_pd(s2p);
                        j10::accum_stats_pair_f64_vec(f0, f1, tp.mask0, tp.mask1, &sv, &s2v);
                        _mm512_storeu_pd(svp, sv);
                        _mm512_storeu_pd(s2p, s2v);
                        j10::store_pair_bf16_from_f32(tb_base + static_cast<size_t>(r) * 32ULL, f0, f1);
                    }
                }

                // Single horizontal reduction per row per thread per head
                for (int r = 0; r < R; ++r) {
                    s_loc[r] = _mm512_reduce_add_pd(_mm512_loadu_pd(s_vec_d.data() + static_cast<size_t>(r) * 8));
                    s2_loc[r] = _mm512_reduce_add_pd(_mm512_loadu_pd(s2_vec_d.data() + static_cast<size_t>(r) * 8));
                }
#pragma omp barrier
#pragma omp single
                {
                    double vtot = 0.0;
                    for (int t = 0; t < eff_threads; ++t) {
                        vtot += thr_cnt[static_cast<size_t>(t) * 8];
                        thr_cnt[static_cast<size_t>(t) * 8] = 0.0;
                    }
                    double denom = std::max(1.0, vtot);
                    for (int r = 0; r < R; ++r) {
                        double ss = 0.0, ss2 = 0.0;
                        for (int t = 0; t < eff_threads; ++t) {
                            size_t idx = static_cast<size_t>(t) * r_pad + r;
                            ss += thr_sum[idx];
                            ss2 += thr_sum2[idx];
                            thr_sum[idx] = 0.0;
                            thr_sum2[idx] = 0.0;
                        }
                        double mu = ss / denom;
                        double var = std::max(1e-6, (ss2 / denom) - mu * mu);
                        float sd = std::max(1e-3f, static_cast<float>(std::sqrt(var)));
                        mu_h[r] = static_cast<float>(mu);
                        istd_h[r] = 1.0f / sd;
                    }
                }

                // Phase 2: Fast mul-based normalization directly from CCD-local L3 BF16 sc_tile buffer!
#pragma omp for schedule(static)
                for (int ti = 0; ti < n_tiles_tot; ++ti) {
                    const auto& ft = tiles[ti];
                    const __mmask16 m0 = static_cast<__mmask16>(tile_m0[ti]);
                    const __mmask16 m1 = static_cast<__mmask16>(tile_m1[ti]);
                    const uint16_t* tb_base = g_sc_tile_buf.data() + static_cast<size_t>(ti) * static_cast<size_t>(R) * 32ULL;

                    __m512 z_sum0 = _mm512_setzero_ps();
                    __m512 z_sum1 = _mm512_setzero_ps();

                    if (!need_tok) {
                        __m512 z_max0 = neg_inf, z_max1 = neg_inf;
                        for (int r = 0; r < R; ++r) {
                            const uint16_t* row_p = tb_base + static_cast<size_t>(r) * 32ULL;
                            __m512 mu = _mm512_set1_ps(mu_h[r]);
                            __m512 istd = _mm512_set1_ps(istd_h[r]);
                            __m512 z0 = _mm512_mul_ps(_mm512_sub_ps(bf16x16_to_m512(row_p), mu), istd);
                            __m512 z1 = _mm512_mul_ps(_mm512_sub_ps(bf16x16_to_m512(row_p + 16), mu), istd);
                            if (use_col_center) {
                                z_sum0 = _mm512_add_ps(z_sum0, z0);
                                z_sum1 = _mm512_add_ps(z_sum1, z1);
                            } else if (use_wq) {
                                __m512 w = _mm512_set1_ps(wq_h[r]);
                                z0 = _mm512_mul_ps(z0, w);
                                z1 = _mm512_mul_ps(z1, w);
                            }
                            z_max0 = _mm512_max_ps(z_max0, z0);
                            z_max1 = _mm512_max_ps(z_max1, z1);
                        }
                        if (use_col_center) {
                            z_max0 = _mm512_sub_ps(z_max0, _mm512_mul_ps(_mm512_mul_ps(z_sum0, inv_r), beta_v));
                            z_max1 = _mm512_sub_ps(z_max1, _mm512_mul_ps(_mm512_mul_ps(z_sum1, inv_r), beta_v));
                        }
                        interleave_and_store_tokens(out_h + ft.global_p_off * 2, ft.valid_p, z_max0, z_max1, m0, m1);
                    } else {
                        __m512 top1_0 = neg_inf, top2_0 = neg_inf, top3_0 = neg_inf;
                        __m512 top1_1 = neg_inf, top2_1 = neg_inf, top3_1 = neg_inf;
                        for (int t_i = 0; t_i < t_eff; ++t_i) {
                            __m512 zt0 = neg_inf, zt1 = neg_inf;
                            for (int rep = 0; rep < n_rep; ++rep) {
                                int r = rep * t_eff + t_i;
                                const uint16_t* row_p = tb_base + static_cast<size_t>(r) * 32ULL;
                                __m512 mu = _mm512_set1_ps(mu_h[r]);
                                __m512 istd = _mm512_set1_ps(istd_h[r]);
                                __m512 z0 = _mm512_mul_ps(_mm512_sub_ps(bf16x16_to_m512(row_p), mu), istd);
                                __m512 z1 = _mm512_mul_ps(_mm512_sub_ps(bf16x16_to_m512(row_p + 16), mu), istd);
                                if (use_col_center) {
                                    z_sum0 = _mm512_add_ps(z_sum0, z0);
                                    z_sum1 = _mm512_add_ps(z_sum1, z1);
                                } else if (use_wq) {
                                    __m512 w = _mm512_set1_ps(wq_h[r]);
                                    z0 = _mm512_mul_ps(z0, w);
                                    z1 = _mm512_mul_ps(z1, w);
                                }
                                zt0 = _mm512_max_ps(zt0, z0);
                                zt1 = _mm512_max_ps(zt1, z1);
                            }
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
                            c0 = _mm512_mul_ps(_mm512_mul_ps(z_sum0, inv_r), beta_v);
                            c1 = _mm512_mul_ps(_mm512_mul_ps(z_sum1, inv_r), beta_v);
                        }
                        __m512 zmax0 = _mm512_sub_ps(top1_0, c0);
                        __m512 zmax1 = _mm512_sub_ps(top1_1, c1);
                        __m512 zcov0 = zmax0, zcov1 = zmax1;
                        if (k_cov == 2) {
                            zcov0 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(top1_0, top2_0), _mm512_set1_ps(0.5f)), c0);
                            zcov1 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(top1_1, top2_1), _mm512_set1_ps(0.5f)), c1);
                        } else if (k_cov >= 3) {
                            zcov0 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(top1_0, top2_0), top3_0), _mm512_set1_ps(1.0f / 3.0f)), c0);
                            zcov1 = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(top1_1, top2_1), top3_1), _mm512_set1_ps(1.0f / 3.0f)), c1);
                        }
                        __m512 out0 = zmax0, out1 = zmax1;
                        if (query_agg_mode == 1) {
                            __m512 w1 = _mm512_set1_ps(0.45f), w2 = _mm512_set1_ps(0.55f);
                            out0 = _mm512_fmadd_ps(w1, zmax0, _mm512_mul_ps(w2, zcov0));
                            out1 = _mm512_fmadd_ps(w1, zmax1, _mm512_mul_ps(w2, zcov1));
                        }
                        interleave_and_store_tokens(out_h + ft.global_p_off * 2, ft.valid_p, out0, out1, m0, m1);
                        if (want_cov && t_eff >= 6 && cov_h != nullptr) {
                            interleave_and_store_tokens(cov_h + ft.global_p_off * 2, ft.valid_p, zcov0, zcov1, m0, m1);
                        }
                    }
                }
            }
        }
        return 0;
    }

    // Fallback: fixed 2-pass (for huge R*N > 160 MB) or single-pass when pre_mu / !do_zscore
    if (do_zscore && (pre_mu == nullptr || pre_istd == nullptr)) {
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

#pragma omp for schedule(dynamic, 2)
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
                const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
                const uint32_t* qp8_h = (n_b8 > 0) ? (q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512) : nullptr;

                double* sh = s_loc + static_cast<size_t>(h) * r_pad;
                double* s2h = s2_loc + static_cast<size_t>(h) * r_pad;
                double& ch = cnt_loc[h * 8];

                for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
                    j10::TilePackedBF16 tp;
                    j10::prepare_tile_bf16(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
                    ch += static_cast<double>(__builtin_popcount(tp.mask0) + __builtin_popcount(tp.mask1));
                    int r = 0;
                    for (; r + 7 < R; r += 8) {
                        __m512 f0[8], f1[8];
                        j10::score_8rows_packed_tile_bf16_f32(tp, qp8_h + static_cast<size_t>(r >> 3) * 512, eff_mimic, f0, f1);
                        for (int k = 0; k < 8; ++k) {
                            j10::accum_stats_mask_f64(f0[k], tp.mask0, &sh[r + k], &s2h[r + k]);
                            j10::accum_stats_mask_f64(f1[k], tp.mask1, &sh[r + k], &s2h[r + k]);
                        }
                    }
                    for (; r + 3 < R; r += 4) {
                        __m512 f0[4], f1[4];
                        j10::score_4rows_tile_bf16_f32(tp, q32_h, r, eff_mimic, f0, f1);
                        for (int k = 0; k < 4; ++k) {
                            j10::accum_stats_mask_f64(f0[k], tp.mask0, &sh[r + k], &s2h[r + k]);
                            j10::accum_stats_mask_f64(f1[k], tp.mask1, &sh[r + k], &s2h[r + k]);
                        }
                    }
                    for (; r < R; ++r) {
                        __m512 f0, f1;
                        j10::score_row_tile_bf16_f32(tp, q32_h, r, eff_mimic, &f0, &f1);
                        j10::accum_stats_mask_f64(f0, tp.mask0, &sh[r], &s2h[r]);
                        j10::accum_stats_mask_f64(f1, tp.mask1, &sh[r], &s2h[r]);
                    }
                }
            }

#pragma omp single
            {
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
                        std_buf[static_cast<size_t>(h) * R + r] = sd;
                        istd_buf[static_cast<size_t>(h) * R + r] = 1.0f / sd;
                    }
                }
            }

#pragma omp for schedule(dynamic, 2)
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
                const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
                const float* wq_h = (w_q != nullptr) ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
                const float* mu_h = mu_buf.data() + static_cast<size_t>(h) * R;
                const float* istd_h = istd_buf.data() + static_cast<size_t>(h) * R;
                const float* std_h_p = std_buf.data() + static_cast<size_t>(h) * R;

                float* out_h = out_sc + static_cast<int64_t>(h) * tok_stride_h + chunk_pair_off[c] * 2;
                float* cov_h = (out_cov != nullptr) ? (out_cov + static_cast<int64_t>(h) * tok_stride_h + chunk_pair_off[c] * 2) : nullptr;
                const uint32_t* qp8_h = (n_b8 > 0) ? (q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512) : nullptr;
                for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
                    j10::TilePackedBF16 tp;
                    j10::prepare_tile_bf16(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
                    j10::eval_tile_pass2_bf16(
                        tp, q32_h, R, n_rep, t_eff, eff_mimic, do_zscore, col_center_beta, wq_h,
                        query_agg_mode, want_cov, istd_h, mu_h,
                        out_h + p0 * 2, (cov_h != nullptr) ? (cov_h + p0 * 2) : nullptr, qp8_h, nullptr);
                }
            }
        }
        return 0;
    }

#pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 2)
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
        const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
        const float* wq_h = (w_q != nullptr) ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
        const float* mu_h = mu_buf.data() + static_cast<size_t>(h) * R;
        const float* istd_h = istd_buf.data() + static_cast<size_t>(h) * R;
        const float* std_h_p = std_buf.data() + static_cast<size_t>(h) * R;

        float* out_h = out_sc + static_cast<int64_t>(h) * tok_stride_h + chunk_pair_off[c] * 2;
        float* cov_h = (out_cov != nullptr) ? (out_cov + static_cast<int64_t>(h) * tok_stride_h + chunk_pair_off[c] * 2) : nullptr;

        const uint32_t* qp8_h = (n_b8 > 0) ? (q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512) : nullptr;
        for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
            j10::TilePackedBF16 tp;
            j10::prepare_tile_bf16(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);
            j10::eval_tile_pass2_bf16(
                tp, q32_h, R, n_rep, t_eff, eff_mimic, do_zscore, col_center_beta, wq_h,
                query_agg_mode, want_cov, istd_h, mu_h,
                out_h + p0 * 2, (cov_h != nullptr) ? (cov_h + p0 * 2) : nullptr, qp8_h, std_h_p);
        }
    }
    return 0;
}

// Module 2a: Precompute sorted_to_raw + uniq_u + contiguous unit spans per head (zero metadata copy!)
int c3_build_unit_spans(
    const int32_t* const* pos_pair_ptrs,
    const int32_t* const* frm_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int max_units,
    int32_t* sorted_to_raw_out,
    int64_t* uniq_u_out,
    int32_t* num_u_out,
    int32_t* span_start_out,
    int32_t* span_end_out,
    int32_t* is_contiguous_out,
    int n_threads) {
    if (n_chunks <= 0 || n_kv <= 0 || max_units <= 0) return -1;
    std::vector<int64_t> chunk_pair_ends(n_chunks, 0);
    int64_t P_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        P_tot += chunk_np[c];
        chunk_pair_ends[c] = P_tot;
    }
    const int64_t N = 2 * P_tot;
    const int eff_threads = std::max(1, std::min(n_threads, n_kv));

    // Step 1: per-head sort by pos ascending and collect per-head unique units
    std::vector<std::vector<int64_t>> head_units(static_cast<size_t>(n_kv));
#pragma omp parallel for num_threads(eff_threads) schedule(static)
    for (int h = 0; h < n_kv; ++h) {
        std::vector<std::pair<int32_t, int32_t>> items;
        items.reserve(static_cast<size_t>(N));
        std::vector<int64_t> hu;
        hu.reserve(1024);
        int64_t raw_base = 0;
        for (int c = 0; c < n_chunks; ++c) {
            int64_t np_c = chunk_np[c];
            const int32_t* pp = pos_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;
            const int32_t* fp = frm_pair_ptrs[c] + static_cast<int64_t>(h) * np_c * 2;
            for (int64_t i = 0; i < 2 * np_c; ++i) {
                int32_t pv = pp[i];
                items.emplace_back(pv, static_cast<int32_t>(raw_base + i));
                if (pv >= 0) {
                    hu.push_back(j10::unit_id_from_pos_frm(pv, fp[i]));
                }
            }
            raw_base += 2 * np_c;
        }
        std::stable_sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        int32_t* s2r = sorted_to_raw_out + static_cast<int64_t>(h) * N;
        for (int64_t i = 0; i < N; ++i) s2r[i] = items[i].second;

        std::sort(hu.begin(), hu.end());
        hu.erase(std::unique(hu.begin(), hu.end()), hu.end());
        head_units[h] = std::move(hu);
    }

    // Merge global sorted uniq_u
    std::vector<int64_t> all_u;
    for (int h = 0; h < n_kv; ++h) {
        all_u.insert(all_u.end(), head_units[h].begin(), head_units[h].end());
    }
    std::sort(all_u.begin(), all_u.end());
    all_u.erase(std::unique(all_u.begin(), all_u.end()), all_u.end());
    const int U = static_cast<int>(all_u.size());
    *num_u_out = U;
    if (U == 0 || U > max_units) {
        *is_contiguous_out = 0;
        return 0;
    }
    std::memcpy(uniq_u_out, all_u.data(), static_cast<size_t>(U) * sizeof(int64_t));

    int is_contig = 1;
#pragma omp parallel for num_threads(eff_threads) schedule(static) reduction(&:is_contig)
    for (int h = 0; h < n_kv; ++h) {
        int32_t* s_st = span_start_out + static_cast<int64_t>(h) * U;
        int32_t* s_ed = span_end_out + static_cast<int64_t>(h) * U;
        for (int u = 0; u < U; ++u) {
            s_st[u] = -1;
            s_ed[u] = -1;
        }
        const int32_t* s2r = sorted_to_raw_out + static_cast<int64_t>(h) * N;
        int c_hint = -1;
        int last_u = -1;
        int64_t last_uid = INT64_MIN;
        for (int64_t i = 0; i < N; ++i) {
            int32_t rt = s2r[i];
            int64_t pair_idx = static_cast<int64_t>(rt) >> 1;
            int parity = rt & 1;
            if (c_hint < 0 || pair_idx >= chunk_pair_ends[c_hint] || (c_hint > 0 && pair_idx < chunk_pair_ends[c_hint - 1])) {
                c_hint = j10::find_chunk(pair_idx, chunk_pair_ends.data(), n_chunks);
            }
            int64_t off_h = j10::chunk_loc_off_h(c_hint, h, pair_idx, chunk_pair_ends.data(), chunk_np);
            int32_t pv = pos_pair_ptrs[c_hint][off_h * 2 + parity];
            if (pv < 0) continue;
            int32_t fv = frm_pair_ptrs[c_hint][off_h * 2 + parity];
            int64_t uid = j10::unit_id_from_pos_frm(pv, fv);
            int ui = last_u;
            if (uid != last_uid) {
                ui = j10::find_unit_idx(all_u.data(), U, uid);
                last_uid = uid;
                last_u = ui;
            }
            if (ui < 0) {
                is_contig = 0;
                continue;
            }
            if (s_st[ui] == -1) {
                s_st[ui] = static_cast<int32_t>(i);
                s_ed[ui] = static_cast<int32_t>(i + 1);
            } else if (s_ed[ui] == static_cast<int32_t>(i)) {
                s_ed[ui] = static_cast<int32_t>(i + 1);
            } else {
                is_contig = 0;
                if (static_cast<int32_t>(i) < s_st[ui]) s_st[ui] = static_cast<int32_t>(i);
                if (static_cast<int32_t>(i + 1) > s_ed[ui]) s_ed[ui] = static_cast<int32_t>(i + 1);
            }
        }
    }
    *is_contiguous_out = is_contig;
    return 0;
}

// Module 2b: Fused Step 2.0 (inv_mask) + Step 2.1 (_robust_z_per_head) + Step 2.2 (_aggregate_unit_scores)
// Single-pass 32-thread unit gather + top-M raw capture + optional parallel Pass-2 z-norm write.
int c3_fused_aggregate_units(
    const float* sc_raw,
    const float* cov_raw,
    const int32_t* sorted_to_raw,
    const int32_t* const* pos_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int64_t N,
    int U,
    const int32_t* span_start,
    const int32_t* span_end,
    const int32_t* excl_pos_sorted,
    int excl_pos_len,
    const uint8_t* excl_u_bitmap,
    int top_m,
    int min_u_cnt,
    float* z_norm_out,
    float* z_cov_out,
    uint8_t* inv_mask_out,
    int32_t* cnt_hu_out,
    int32_t* valid_cnt_out,
    float* e_local_z_out,
    float* e_cov_z_out,
    int need_z_norm_out,
    int n_threads) {
    if (n_kv <= 0 || N <= 0 || U <= 0 || top_m <= 0) return -1;
    std::vector<int64_t> chunk_pair_ends(n_chunks, 0);
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_ends[c] = (c == 0 ? 0 : chunk_pair_ends[c - 1]) + chunk_np[c];
    }
    const int64_t stride = std::max<int64_t>(1, N / 32768);
    const int eff_top_m = std::min(top_m, 32);
    const bool has_ex_pos = (excl_pos_sorted != nullptr && excl_pos_len > 0);
    const bool has_ex_u = (excl_u_bitmap != nullptr);
    const bool has_any_excl = has_ex_pos || has_ex_u;
    const bool want_cov = (z_cov_out != nullptr && cov_raw != nullptr);
    const bool want_ecov = (e_cov_z_out != nullptr && want_cov);

    constexpr int kParts = 4;
    const int n_hp = n_kv * kParts;
    const int eff_pool = std::max(1, std::min(n_threads, 32));

    // Per-head minimum valid sorted index (leading padding is [0, first_valid_i[h]))
    std::vector<int32_t> first_valid_i(static_cast<size_t>(n_kv), static_cast<int32_t>(N));
    std::vector<int32_t> u_split(static_cast<size_t>(n_kv) * (kParts + 1), 0);
    for (int h = 0; h < n_kv; ++h) {
        const int32_t* sst = span_start + static_cast<int64_t>(h) * U;
        const int32_t* sed = span_end + static_cast<int64_t>(h) * U;
        int32_t fvi = static_cast<int32_t>(N);
        int64_t tot_tok = 0;
        for (int u = 0; u < U; ++u) {
            int32_t st_i = sst[u], ed_i = sed[u];
            if (st_i >= 0 && ed_i > st_i) {
                if (st_i < fvi) fvi = st_i;
                tot_tok += static_cast<int64_t>(ed_i - st_i);
            }
        }
        first_valid_i[h] = fvi;
        int32_t* sp = u_split.data() + static_cast<size_t>(h) * (kParts + 1);
        sp[0] = 0;
        int64_t acc = 0;
        int p = 1;
        for (int u = 0; u < U && p < kParts; ++u) {
            int32_t st_i = sst[u], ed_i = sed[u];
            if (st_i >= 0 && ed_i > st_i) acc += static_cast<int64_t>(ed_i - st_i);
            if (acc * kParts >= tot_tok * p) {
                sp[p++] = u + 1;
            }
        }
        while (p <= kParts) sp[p++] = U;
    }

    // Store raw top-M scores per (h, u) to avoid a second 2M-float scan in Phase 2!
    const size_t hu_stride = static_cast<size_t>(n_kv) * U;
    std::vector<float> top_raw_hu(hu_stride * static_cast<size_t>(eff_top_m));
    std::vector<float> top_cov_hu(want_ecov ? (hu_stride * static_cast<size_t>(eff_top_m)) : 0);
    std::vector<uint8_t> top_nt_hu(hu_stride, 0);
    std::vector<uint8_t> top_ntc_hu(want_ecov ? hu_stride : 0, 0);
    std::vector<int32_t> part_v_cnt(static_cast<size_t>(n_hp), 0);
    std::vector<int32_t> part_max_c(static_cast<size_t>(n_hp), 0);

    std::vector<int32_t> head_valid_cnt(static_cast<size_t>(n_kv), 0);
    std::vector<int32_t> head_max_u_cnt(static_cast<size_t>(n_kv), 0);
    std::vector<float> head_q50(static_cast<size_t>(n_kv), 0.0f);
    std::vector<float> head_s0(static_cast<size_t>(n_kv), 1.0f);
    std::vector<float> head_q50c(static_cast<size_t>(n_kv), 0.0f);
    std::vector<float> head_s0c(static_cast<size_t>(n_kv), 1.0f);
    int32_t min_v_cnt = 0;
    int32_t global_max_c = 0;
    int eff_min_cnt = 1;
    std::vector<float> e_hu(hu_stride, 0.0f);
    std::vector<float> ec_hu(want_ecov ? hu_stride : 0, 0.0f);
    std::vector<uint8_t> has_hu(hu_stride, 0);
    const int64_t chunk_sz_p2 = ((N + kParts - 1) / kParts + 15) & ~int64_t(15);

    // SINGLE fixed 32-thread OpenMP region (ZERO libgomp team resizes!)
#pragma omp parallel num_threads(eff_pool)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();

        // Pass 1: gather raw scores, build inv_mask, count per unit, capture top-M raw per unit
        for (int hp = tid; hp < n_hp; hp += nthr) {
            const int h = hp / kParts;
            const int p = hp % kParts;
            const int32_t* sp = u_split.data() + static_cast<size_t>(h) * (kParts + 1);
            const int u_lo = sp[p];
            const int u_hi = sp[p + 1];

            const float* sc_h = sc_raw + static_cast<int64_t>(h) * N;
            const float* cv_h = want_cov ? (cov_raw + static_cast<int64_t>(h) * N) : nullptr;
            const int32_t* s2r = sorted_to_raw + static_cast<int64_t>(h) * N;
            float* zn_h = z_norm_out + static_cast<int64_t>(h) * N;
            float* zc_h = want_cov ? (z_cov_out + static_cast<int64_t>(h) * N) : nullptr;
            uint8_t* inv_h = inv_mask_out + static_cast<int64_t>(h) * N;
            const int32_t* ex_h = has_ex_pos ? (excl_pos_sorted + static_cast<int64_t>(h) * excl_pos_len) : nullptr;
            const int32_t* sst = span_start + static_cast<int64_t>(h) * U;
            const int32_t* sed = span_end + static_cast<int64_t>(h) * U;
            int32_t* cnt_h = cnt_hu_out + static_cast<int64_t>(h) * U;

            if (p == 0 && first_valid_i[h] > 0) {
                std::memset(inv_h, 1, static_cast<size_t>(first_valid_i[h]));
                if (need_z_norm_out) {
                    for (int32_t i = 0; i < first_valid_i[h]; ++i) {
                        zn_h[i] = -1e9f;
                        if (zc_h) zc_h[i] = -1e9f;
                    }
                }
            }

            int32_t v_cnt = 0;
            int32_t max_c = 0;
            int c_hint = -1;
            float top_buf[32];
            float top_cov[32];

            for (int u = u_lo; u < u_hi; ++u) {
                int32_t st_i = sst[u];
                int32_t ed_i = sed[u];
                const size_t hu_idx = static_cast<size_t>(h) * U + u;
                if (st_i < 0 || ed_i <= st_i) {
                    cnt_h[u] = 0;
                    top_nt_hu[hu_idx] = 0;
                    if (want_ecov) top_ntc_hu[hu_idx] = 0;
                    continue;
                }
                if (has_ex_u && excl_u_bitmap[u] != 0) {
                    std::memset(inv_h + st_i, 1, static_cast<size_t>(ed_i - st_i));
                    if (need_z_norm_out) {
                        for (int32_t i = st_i; i < ed_i; ++i) {
                            zn_h[i] = -1e9f;
                            if (zc_h) zc_h[i] = -1e9f;
                        }
                    }
                    cnt_h[u] = 0;
                    top_nt_hu[hu_idx] = 0;
                    if (want_ecov) top_ntc_hu[hu_idx] = 0;
                    continue;
                }

                bool need_ex_chk = false;
                int ex_ptr = 0;
                if (ex_h) {
                    int32_t pv_first = j10::get_tok_pos(s2r[st_i], h, pos_pair_ptrs, chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint);
                    int32_t pv_last = j10::get_tok_pos(s2r[ed_i - 1], h, pos_pair_ptrs, chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint);
                    if (pv_last >= ex_h[0] && pv_first <= ex_h[excl_pos_len - 1]) {
                        ex_ptr = static_cast<int>(std::lower_bound(ex_h, ex_h + excl_pos_len, pv_first) - ex_h);
                        if (ex_ptr < excl_pos_len && ex_h[ex_ptr] <= pv_last) {
                            need_ex_chk = true;
                        }
                    }
                }

                int32_t cu = 0;
                int nt = 0;
                int ntc = 0;
                if (!need_ex_chk) {
                    std::memset(inv_h + st_i, 0, static_cast<size_t>(ed_i - st_i));
                    for (int32_t i = st_i; i < ed_i; ++i) {
                        int32_t rt = s2r[i];
                        float zv = sc_h[rt];
                        zn_h[i] = zv;
                        if (nt < eff_top_m) {
                            int pos = nt++;
                            while (pos > 0 && top_buf[pos - 1] < zv) { top_buf[pos] = top_buf[pos - 1]; --pos; }
                            top_buf[pos] = zv;
                        } else if (zv > top_buf[eff_top_m - 1]) {
                            int pos = eff_top_m - 1;
                            while (pos > 0 && top_buf[pos - 1] < zv) { top_buf[pos] = top_buf[pos - 1]; --pos; }
                            top_buf[pos] = zv;
                        }
                        if (zc_h) {
                            float cv = cv_h[rt];
                            zc_h[i] = cv;
                            if (want_ecov) {
                                if (ntc < eff_top_m) {
                                    int pos = ntc++;
                                    while (pos > 0 && top_cov[pos - 1] < cv) { top_cov[pos] = top_cov[pos - 1]; --pos; }
                                    top_cov[pos] = cv;
                                } else if (cv > top_cov[eff_top_m - 1]) {
                                    int pos = eff_top_m - 1;
                                    while (pos > 0 && top_cov[pos - 1] < cv) { top_cov[pos] = top_cov[pos - 1]; --pos; }
                                    top_cov[pos] = cv;
                                }
                            }
                        }
                    }
                    cu = ed_i - st_i;
                } else {
                    for (int32_t i = st_i; i < ed_i; ++i) {
                        int32_t rt = s2r[i];
                        int32_t pv = j10::get_tok_pos(rt, h, pos_pair_ptrs, chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint);
                        if (pv < 0) {
                            inv_h[i] = 1;
                            continue;
                        }
                        while (ex_ptr < excl_pos_len && ex_h[ex_ptr] < pv) ++ex_ptr;
                        if (ex_ptr < excl_pos_len && ex_h[ex_ptr] == pv) {
                            inv_h[i] = 1;
                            continue;
                        }
                        inv_h[i] = 0;
                        float zv = sc_h[rt];
                        zn_h[i] = zv;
                        ++cu;
                        if (nt < eff_top_m) {
                            int pos = nt++;
                            while (pos > 0 && top_buf[pos - 1] < zv) { top_buf[pos] = top_buf[pos - 1]; --pos; }
                            top_buf[pos] = zv;
                        } else if (zv > top_buf[eff_top_m - 1]) {
                            int pos = eff_top_m - 1;
                            while (pos > 0 && top_buf[pos - 1] < zv) { top_buf[pos] = top_buf[pos - 1]; --pos; }
                            top_buf[pos] = zv;
                        }
                        if (zc_h) {
                            float cv = cv_h[rt];
                            zc_h[i] = cv;
                            if (want_ecov) {
                                if (ntc < eff_top_m) {
                                    int pos = ntc++;
                                    while (pos > 0 && top_cov[pos - 1] < cv) { top_cov[pos] = top_cov[pos - 1]; --pos; }
                                    top_cov[pos] = cv;
                                } else if (cv > top_cov[eff_top_m - 1]) {
                                    int pos = eff_top_m - 1;
                                    while (pos > 0 && top_cov[pos - 1] < cv) { top_cov[pos] = top_cov[pos - 1]; --pos; }
                                    top_cov[pos] = cv;
                                }
                            }
                        }
                    }
                }

                cnt_h[u] = cu;
                v_cnt += cu;
                if (cu > max_c) max_c = cu;
                top_nt_hu[hu_idx] = static_cast<uint8_t>(nt);
                if (nt > 0) {
                    std::memcpy(top_raw_hu.data() + hu_idx * static_cast<size_t>(eff_top_m), top_buf, static_cast<size_t>(nt) * sizeof(float));
                }
                if (want_ecov) {
                    top_ntc_hu[hu_idx] = static_cast<uint8_t>(ntc);
                    if (ntc > 0) {
                        std::memcpy(top_cov_hu.data() + hu_idx * static_cast<size_t>(eff_top_m), top_cov, static_cast<size_t>(ntc) * sizeof(float));
                    }
                }
            }
            part_v_cnt[hp] = v_cnt;
            part_max_c[hp] = max_c;
        }
#pragma omp barrier

        // Per-head exact quantile (q50, s0) using partial nth_element
        for (int h = tid; h < n_kv; h += nthr) {
            int32_t vc = 0, mc = 0;
            for (int p = 0; p < kParts; ++p) {
                vc += part_v_cnt[h * kParts + p];
                if (part_max_c[h * kParts + p] > mc) mc = part_max_c[h * kParts + p];
            }
            head_valid_cnt[h] = vc;
            head_max_u_cnt[h] = mc;
            if (vc >= 8) {
                const float* zn_h = z_norm_out + static_cast<int64_t>(h) * N;
                const float* zc_h = want_cov ? (z_cov_out + static_cast<int64_t>(h) * N) : nullptr;
                const uint8_t* inv_h = inv_mask_out + static_cast<int64_t>(h) * N;
                std::vector<float> vs;
                vs.reserve(static_cast<size_t>((vc + stride - 1) / stride));
                std::vector<float> vsc;
                if (zc_h) vsc.reserve(vs.capacity());

                const int64_t fvi = static_cast<int64_t>(first_valid_i[h]);
                if (!has_any_excl) {
                    for (int64_t i = fvi; i < N; i += stride) {
                        vs.push_back(zn_h[i]);
                        if (zc_h) vsc.push_back(zc_h[i]);
                    }
                } else {
                    int64_t v_seen = 0;
                    for (int64_t i = fvi; i < N; ++i) {
                        if (inv_h[i] != 0) continue;
                        if ((v_seen % stride) == 0) {
                            vs.push_back(zn_h[i]);
                            if (zc_h) vsc.push_back(zc_h[i]);
                        }
                        ++v_seen;
                    }
                }
                float q50 = 0.0f, q95 = 0.0f;
                j10::torch_quantile_50_95(vs, &q50, &q95);
                head_q50[h] = q50;
                head_s0[h] = std::max(0.25f, (q95 - q50) / 1.64485f);
                if (zc_h) {
                    float q50_c = 0.0f, q95_c = 0.0f;
                    j10::torch_quantile_50_95(vsc, &q50_c, &q95_c);
                    head_q50c[h] = q50_c;
                    head_s0c[h] = std::max(0.25f, (q95_c - q50_c) / 1.64485f);
                }
            }
        }
#pragma omp barrier

#pragma omp single
        {
            min_v_cnt = head_valid_cnt[0];
            global_max_c = head_max_u_cnt[0];
            for (int h = 1; h < n_kv; ++h) {
                if (head_valid_cnt[h] < min_v_cnt) min_v_cnt = head_valid_cnt[h];
                if (head_max_u_cnt[h] > global_max_c) global_max_c = head_max_u_cnt[h];
            }
            *valid_cnt_out = min_v_cnt;
            eff_min_cnt = (global_max_c >= min_u_cnt * 4) ? min_u_cnt : 1;
        }

        // Reduce top-M directly from captured raw values (in parallel per head!)
        for (int h = tid; h < n_kv; h += nthr) {
            const bool norm_h = (head_valid_cnt[h] >= 8);
            const float q50 = head_q50[h], s0 = head_s0[h];
            const float q50c = head_q50c[h], s0c = head_s0c[h];
            const int32_t* cnt_h = cnt_hu_out + static_cast<int64_t>(h) * U;
            for (int u = 0; u < U; ++u) {
                int32_t cu = cnt_h[u];
                if (cu <= 0) continue;
                const size_t hu_idx = static_cast<size_t>(h) * U + u;
                int nt = static_cast<int>(top_nt_hu[hu_idx]);
                if (nt <= 0) continue;
                const float* tb = top_raw_hu.data() + hu_idx * static_cast<size_t>(eff_top_m);
                float s = 0.0f;
                if (norm_h) {
                    for (int k = 0; k < nt; ++k) s += (tb[k] - q50) / s0;
                } else {
                    for (int k = 0; k < nt; ++k) s += tb[k];
                }
                float denom = (eff_min_cnt > 1 && cu < eff_min_cnt) ? static_cast<float>(eff_top_m) : std::max(1.0f, static_cast<float>(nt));
                e_hu[hu_idx] = s / denom;
                has_hu[hu_idx] = 1;
                if (want_ecov) {
                    int ntc = static_cast<int>(top_ntc_hu[hu_idx]);
                    if (ntc > 0) {
                        const float* tc = top_cov_hu.data() + hu_idx * static_cast<size_t>(eff_top_m);
                        float sc = 0.0f;
                        if (norm_h) {
                            for (int k = 0; k < ntc; ++k) sc += (tc[k] - q50c) / s0c;
                        } else {
                            for (int k = 0; k < ntc; ++k) sc += tc[k];
                        }
                        float denomc = (eff_min_cnt > 1 && cu < eff_min_cnt) ? static_cast<float>(eff_top_m) : std::max(1.0f, static_cast<float>(ntc));
                        ec_hu[hu_idx] = sc / denomc;
                    }
                }
            }
        }

        // Parallel Pass 2: normalize z_norm_out (and z_cov_out) ONLY if needed downstream
        if (need_z_norm_out) {
            for (int hp = tid; hp < n_hp; hp += nthr) {
                const int h = hp / kParts;
                const int p = hp % kParts;
                const int64_t i0 = static_cast<int64_t>(p) * chunk_sz_p2;
                const int64_t i1 = std::min<int64_t>(N, i0 + chunk_sz_p2);
                if (i0 >= i1) continue;
                float* zn_h = z_norm_out + static_cast<int64_t>(h) * N;
                float* zc_h = want_cov ? (z_cov_out + static_cast<int64_t>(h) * N) : nullptr;
                const uint8_t* inv_h = inv_mask_out + static_cast<int64_t>(h) * N;
                __m512 vneg = _mm512_set1_ps(-1e9f);
                if (head_valid_cnt[h] >= 8) {
                    float q50 = head_q50[h], s0 = head_s0[h];
                    float q50_c = head_q50c[h], s0_c = head_s0c[h];
                    __m512 vq50 = _mm512_set1_ps(q50);
                    __m512 vs0 = _mm512_set1_ps(s0);
                    __m512 vq50c = _mm512_set1_ps(q50_c);
                    __m512 vs0c = _mm512_set1_ps(s0_c);
                    int64_t i = i0;
                    for (; i + 16 <= i1; i += 16) {
                        __m128i inv16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(inv_h + i));
                        __mmask16 val_m = _mm_cmpeq_epi8_mask(inv16, _mm_setzero_si128());
                        if (val_m == 0) {
                            _mm512_storeu_ps(zn_h + i, vneg);
                            if (zc_h) _mm512_storeu_ps(zc_h + i, vneg);
                        } else {
                            __m512 v = _mm512_loadu_ps(zn_h + i);
                            __m512 z = _mm512_div_ps(_mm512_sub_ps(v, vq50), vs0);
                            _mm512_storeu_ps(zn_h + i, _mm512_mask_mov_ps(vneg, val_m, z));
                            if (zc_h) {
                                __m512 vc = _mm512_loadu_ps(zc_h + i);
                                __m512 zc = _mm512_div_ps(_mm512_sub_ps(vc, vq50c), vs0c);
                                _mm512_storeu_ps(zc_h + i, _mm512_mask_mov_ps(vneg, val_m, zc));
                            }
                        }
                    }
                    for (; i < i1; ++i) {
                        if (inv_h[i] != 0) {
                            zn_h[i] = -1e9f;
                            if (zc_h) zc_h[i] = -1e9f;
                        } else {
                            zn_h[i] = (zn_h[i] - q50) / s0;
                            if (zc_h) zc_h[i] = (zc_h[i] - q50_c) / s0_c;
                        }
                    }
                } else {
                    for (int64_t i = i0; i < i1; ++i) {
                        if (inv_h[i] != 0) {
                            zn_h[i] = -1e9f;
                            if (zc_h) zc_h[i] = -1e9f;
                        }
                    }
                }
            }
        }
    }

    auto reduce_and_norm = [&](const std::vector<float>& e_mat, float* out_z) {
        std::vector<uint8_t> any_h(static_cast<size_t>(U), 0);
        std::vector<float> ev;
        ev.reserve(static_cast<size_t>(U));
        for (int u = 0; u < U; ++u) {
            float sum = 0.0f;
            float mx = -1e9f;
            int cnt = 0;
            for (int h = 0; h < n_kv; ++h) {
                if (has_hu[static_cast<size_t>(h) * U + u]) {
                    float v = e_mat[static_cast<size_t>(h) * U + u];
                    sum += v;
                    if (v > mx) mx = v;
                    ++cnt;
                }
            }
            if (cnt > 0) {
                float eu = (sum / static_cast<float>(cnt)) + 0.5f * mx;
                out_z[u] = eu;
                any_h[u] = 1;
                ev.push_back(eu);
            } else {
                out_z[u] = -1e9f;
            }
        }
        if (U >= 4 && ev.size() >= 4) {
            std::vector<float> tmp = ev;
            float med = j10::torch_median_lower(tmp);
            std::vector<float> devs(ev.size());
            double s1 = 0.0, s2 = 0.0;
            for (size_t i = 0; i < ev.size(); ++i) {
                devs[i] = std::fabs(ev[i] - med);
                s1 += ev[i];
                s2 += static_cast<double>(ev[i]) * static_cast<double>(ev[i]);
            }
            float mad = j10::torch_median_lower(devs) * 1.4826f;
            double mu = s1 / static_cast<double>(ev.size());
            double var = std::max(0.0, (s2 / static_cast<double>(ev.size())) - mu * mu);
            float sd = static_cast<float>(std::sqrt(var)) * 0.5f;
            float denom = std::max(0.25f, std::max(mad, sd));
            for (int u = 0; u < U; ++u) {
                if (any_h[u]) out_z[u] = (out_z[u] - med) / denom;
            }
        }
    };

    reduce_and_norm(e_hu, e_local_z_out);
    if (want_ecov) {
        reduce_and_norm(ec_hu, e_cov_z_out);
    }
    return 0;
}

// Module 2c: Fused Step 2.3 (partial-unit expand + per-unit waterfill + ST span expand + top-K)
// 32-thread AVX-512 fast-skip scans + reusable sel_mask_buf + zero 8MB buffer copies.
int c3_fused_select_and_expand(
    float* z_norm,
    const uint8_t* inv_mask,
    uint8_t* sel_mask_buf,
    const int32_t* sorted_to_raw,
    const int32_t* const* pos_pair_ptrs,
    const int32_t* const* frm_pair_ptrs,
    const int16_t* const* yx_pair_ptrs,
    const int8_t* const* mod_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int64_t N,
    int U,
    const int64_t* uniq_u,
    const int32_t* span_start,
    const int32_t* span_end,
    const int32_t* cnt_hu,
    const int32_t* budget_per_u,
    const uint8_t* partial_u_flag,
    int k_shared,
    int k_eff,
    int64_t* out_raw_idx,
    int n_threads) {
    if (n_kv <= 0 || N <= 0 || U <= 0 || k_eff <= 0 || sel_mask_buf == nullptr) return -1;
    std::vector<int64_t> chunk_pair_ends(n_chunks, 0);
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_ends[c] = (c == 0 ? 0 : chunk_pair_ends[c - 1]) + chunk_np[c];
    }
    std::vector<int> partial_units;
    int n_partial = 0;
    if (k_shared > 0 && partial_u_flag != nullptr) {
        for (int u = 0; u < U; ++u) {
            if (partial_u_flag[u]) partial_units.push_back(u);
        }
        n_partial = static_cast<int>(partial_units.size());
    }

    constexpr int kParts = 4;
    const int n_hp = n_kv * kParts;
    const int eff_pool = std::max(1, std::min(n_threads, 32));
    const int64_t chunk_sz = ((N + kParts - 1) / kParts + 15) & ~int64_t(15);
    const int m_seeds = std::min<int>(std::min<int>(std::max<int>(k_eff / 6, 32), 64), static_cast<int>(N));

    auto cmp_desc_idx = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    // SINGLE fixed 32-thread OpenMP region across Phase A, B, C, D (ZERO libgomp team resizes!)
    std::vector<std::vector<std::pair<float, int32_t>>> part_seeds(static_cast<size_t>(n_hp));
    std::vector<std::vector<std::pair<float, int32_t>>> selected_lists(static_cast<size_t>(n_kv));
    std::vector<std::vector<std::pair<int32_t, float>>> saved_zn(static_cast<size_t>(n_kv));
    std::vector<int> rem_k_h(static_cast<size_t>(n_kv), 0);
    std::vector<std::vector<std::pair<float, int32_t>>> part_priv(static_cast<size_t>(n_hp));

#pragma omp parallel num_threads(eff_pool)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();

        // Phase A: zero sel_mask_buf + AVX-512 fast-skip top-m_seeds per chunk (zn_h read-only)
        for (int hp = tid; hp < n_hp; hp += nthr) {
            const int h = hp / kParts;
            const int p = hp % kParts;
            const int64_t i0 = static_cast<int64_t>(p) * chunk_sz;
            const int64_t i1 = std::min<int64_t>(N, i0 + chunk_sz);
            if (i0 >= i1) continue;
            std::memset(sel_mask_buf + static_cast<int64_t>(h) * N + i0, 0, static_cast<size_t>(i1 - i0));

            const float* zn_h = z_norm + static_cast<int64_t>(h) * N;
            auto& scands = part_seeds[hp];
            scands.reserve(static_cast<size_t>(m_seeds * 4 + 32));
            float min_top = -1e8f;
            __m512 v_thr = _mm512_set1_ps(min_top);
            int64_t i = i0;
            for (; i + 16 <= i1; i += 16) {
                __m512 v = _mm512_loadu_ps(zn_h + i);
                __mmask16 mm = _mm512_cmp_ps_mask(v, v_thr, _CMP_GE_OQ);
                if (mm != 0) {
                    float tmp[16];
                    _mm512_storeu_ps(tmp, v);
                    uint32_t m = static_cast<uint32_t>(mm);
                    while (m) {
                        int b = __builtin_ctz(m);
                        m &= (m - 1);
                        if (tmp[b] > -1e8f) {
                            scands.emplace_back(tmp[b], static_cast<int32_t>(i + b));
                        }
                    }
                    if (static_cast<int>(scands.size()) >= m_seeds * 4) {
                        std::nth_element(scands.begin(), scands.begin() + m_seeds, scands.end(), cmp_desc_idx);
                        scands.resize(static_cast<size_t>(m_seeds));
                        min_top = scands[0].first;
                        for (const auto& x : scands) if (x.first < min_top) min_top = x.first;
                        v_thr = _mm512_set1_ps(min_top);
                    }
                }
            }
            for (; i < i1; ++i) {
                float v = zn_h[i];
                if (v > -1e8f && v >= min_top) scands.emplace_back(v, static_cast<int32_t>(i));
            }
            if (static_cast<int>(scands.size()) > m_seeds) {
                std::nth_element(scands.begin(), scands.begin() + m_seeds, scands.end(), cmp_desc_idx);
                scands.resize(static_cast<size_t>(m_seeds));
            }
        }
#pragma omp barrier

        // Phase B: partial-unit boost + waterfill + merge seeds + grouped img/vid overrides
        for (int h = tid; h < n_kv; h += nthr) {
            float* zn_h = z_norm + static_cast<int64_t>(h) * N;
            const uint8_t* inv_h = inv_mask + static_cast<int64_t>(h) * N;
            uint8_t* sel_mask = sel_mask_buf + static_cast<int64_t>(h) * N;
            const int32_t* s2r = sorted_to_raw + static_cast<int64_t>(h) * N;
            const int32_t* sst = span_start + static_cast<int64_t>(h) * U;
            const int32_t* sed = span_end + static_cast<int64_t>(h) * U;
            const int32_t* cnt_h = cnt_hu + static_cast<int64_t>(h) * U;

            std::unordered_map<int, std::vector<float>> partial_pri_by_u;
            if (n_partial > 0 && k_shared > 0) {
                struct PSeed {
                    float sc;
                    int32_t si;
                    int32_t u;
                    int32_t pos;
                    int16_t y, x;
                    int8_t mod;
                };
                std::vector<std::pair<float, int32_t>> cand_p;
                for (int u : partial_units) {
                    int32_t st_i = sst[u], ed_i = sed[u];
                    if (st_i < 0 || ed_i <= st_i) continue;
                    for (int32_t i = st_i; i < ed_i; ++i) {
                        if (inv_h[i] == 0) cand_p.emplace_back(zn_h[i], i);
                    }
                }
                int n_seeds = std::min<int>(n_partial * 6, 96);
                n_seeds = std::min<int>(n_seeds, static_cast<int>(cand_p.size()));
                if (n_seeds > 0) {
                    std::nth_element(cand_p.begin(), cand_p.begin() + n_seeds, cand_p.end(), cmp_desc_idx);
                    std::vector<PSeed> seeds;
                    seeds.reserve(static_cast<size_t>(n_seeds));
                    int c_hint = -1;
                    for (int k = 0; k < n_seeds; ++k) {
                        if (cand_p[k].first <= -1e8f) continue;
                        int32_t si = cand_p[k].second;
                        int32_t pv = 0, fv = -1;
                        int16_t yv = 0, xv = 0;
                        int8_t mv = 0;
                        j10::get_tok_full_meta(s2r[si], h, pos_pair_ptrs, frm_pair_ptrs, yx_pair_ptrs, mod_pair_ptrs,
                                               chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint, &pv, &fv, &yv, &xv, &mv);
                        int64_t uid = j10::unit_id_from_pos_frm(pv, fv);
                        int ui = j10::find_unit_idx(uniq_u, U, uid);
                        seeds.push_back({cand_p[k].first, si, ui, pv, yv, xv, mv});
                    }
                    if (!seeds.empty()) {
                        std::unordered_map<int, std::vector<PSeed>> seeds_by_u;
                        seeds_by_u.reserve(static_cast<size_t>(partial_units.size()));
                        for (const auto& sd : seeds) seeds_by_u[sd.u].push_back(sd);

                        for (int u : partial_units) {
                            auto it = seeds_by_u.find(u);
                            int32_t st_i = sst[u], ed_i = sed[u];
                            if (it == seeds_by_u.end() || st_i < 0 || ed_i <= st_i) continue;
                            const auto& us = it->second;
                            std::vector<float> u_pri(static_cast<size_t>(ed_i - st_i));
                            bool any_chg = false;
                            for (int32_t i = st_i; i < ed_i; ++i) {
                                float base_v = zn_h[i];
                                if (inv_h[i] != 0) {
                                    u_pri[i - st_i] = base_v;
                                    continue;
                                }
                                int32_t pv = 0;
                                int16_t yv = 0, xv = 0;
                                int8_t mv = 0;
                                j10::get_tok_full_meta(s2r[i], h, pos_pair_ptrs, frm_pair_ptrs, yx_pair_ptrs, mod_pair_ptrs,
                                                       chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint, &pv, nullptr, &yv, &xv, &mv);
                                float best = base_v;
                                for (const auto& sd : us) {
                                    if (sd.mod > 0 && mv > 0) {
                                        int dy = std::abs(static_cast<int>(yv) - static_cast<int>(sd.y));
                                        int dx = std::abs(static_cast<int>(xv) - static_cast<int>(sd.x));
                                        if (dy <= 1) {
                                            float b = sd.sc - 0.03f - 0.008f * static_cast<float>(dx);
                                            if (b > best) best = b;
                                        }
                                        if (dx <= 1) {
                                            float b = sd.sc - 0.03f - 0.008f * static_cast<float>(dy);
                                            if (b > best) best = b;
                                        }
                                        if (dy <= 1 && dx <= 2) {
                                            float b = sd.sc - 0.02f;
                                            if (b > best) best = b;
                                        }
                                    } else if (sd.mod == 0 && mv == 0 && pv >= sd.pos - 4 && pv <= sd.pos + 16) {
                                        float b = sd.sc - 0.02f;
                                        if (b > best) best = b;
                                    }
                                }
                                if (best > base_v) any_chg = true;
                                u_pri[i - st_i] = best;
                            }
                            if (any_chg) {
                                partial_pri_by_u.emplace(u, std::move(u_pri));
                            }
                        }
                    }
                }
            }

            auto& selected_list = selected_lists[h];
            selected_list.reserve(static_cast<size_t>(k_eff));
            if (k_shared > 0 && budget_per_u != nullptr) {
                std::vector<std::tuple<int64_t, int32_t>> u_items;
                for (int u = 0; u < U; ++u) {
                    int32_t bud = budget_per_u[u];
                    if (bud <= 0) continue;
                    int32_t st_i = sst[u], ed_i = sed[u];
                    if (st_i < 0 || ed_i <= st_i) continue;
                    auto pit = partial_pri_by_u.find(u);
                    const float* u_pri_ptr = (pit != partial_pri_by_u.end()) ? pit->second.data() : nullptr;
                    auto read_pri = [&](int32_t i) -> float {
                        return u_pri_ptr ? u_pri_ptr[i - st_i] : zn_h[i];
                    };
                    if (bud >= cnt_h[u]) {
                        for (int32_t i = st_i; i < ed_i; ++i) {
                            if (inv_h[i] == 0) {
                                sel_mask[i] = 1;
                                float pc = std::max(-1e4f, std::min(1e4f, read_pri(i)));
                                selected_list.emplace_back(1e6f + pc, i);
                            }
                        }
                    } else {
                        u_items.clear();
                        u_items.reserve(static_cast<size_t>(ed_i - st_i));
                        for (int32_t i = st_i; i < ed_i; ++i) {
                            if (inv_h[i] == 0) {
                                u_items.emplace_back(j10::quant_sort_key(read_pri(i)), i);
                            }
                        }
                        if (static_cast<int>(u_items.size()) > bud) {
                            std::nth_element(
                                u_items.begin(),
                                u_items.begin() + bud,
                                u_items.end(),
                                [](const auto& a, const auto& b) {
                                    return (std::get<0>(a) != std::get<0>(b))
                                               ? (std::get<0>(a) < std::get<0>(b))
                                               : (std::get<1>(a) < std::get<1>(b));
                                });
                            u_items.resize(static_cast<size_t>(bud));
                        }
                        for (const auto& it : u_items) {
                            int32_t si = std::get<1>(it);
                            sel_mask[si] = 1;
                            float pc = std::max(-1e4f, std::min(1e4f, read_pri(si)));
                            selected_list.emplace_back(1e6f + pc, si);
                        }
                    }
                }
            }

            int n_sel = static_cast<int>(selected_list.size());
            int rem_k = k_eff - n_sel;
            rem_k_h[h] = rem_k;
            if (rem_k <= 0) {
                std::sort(selected_list.begin(), selected_list.end(), cmp_desc_idx);
                int64_t* dst_h = out_raw_idx + static_cast<int64_t>(h) * k_eff;
                for (int k = 0; k < k_eff; ++k) dst_h[k] = static_cast<int64_t>(s2r[selected_list[k].second]);
                continue;
            }

            std::vector<std::pair<float, int32_t>> seed_cands;
            seed_cands.reserve(static_cast<size_t>(kParts * m_seeds));
            for (int p = 0; p < kParts; ++p) {
                const auto& ps = part_seeds[h * kParts + p];
                seed_cands.insert(seed_cands.end(), ps.begin(), ps.end());
            }
            if (static_cast<int>(seed_cands.size()) > m_seeds) {
                std::nth_element(seed_cands.begin(), seed_cands.begin() + m_seeds, seed_cands.end(), cmp_desc_idx);
                seed_cands.resize(static_cast<size_t>(m_seeds));
            }

            struct SSeed {
                float sc;
                int32_t pos;
                int32_t frm;
                int16_t y, x;
                int8_t mod;
            };
            std::vector<SSeed> txt_seeds;
            std::unordered_map<int, std::vector<SSeed>> img_by_u;
            std::unordered_map<int, std::vector<SSeed>> vid_by_u;
            std::vector<int> cand_u_list;
            int c_hint = -1;
            for (const auto& sc_p : seed_cands) {
                if (sc_p.first <= -1e8f) continue;
                int32_t pv = 0, fv = -1;
                int16_t yv = 0, xv = 0;
                int8_t mv = 0;
                j10::get_tok_full_meta(s2r[sc_p.second], h, pos_pair_ptrs, frm_pair_ptrs, yx_pair_ptrs, mod_pair_ptrs,
                                       chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint, &pv, &fv, &yv, &xv, &mv);
                if (pv < 0) continue;
                SSeed sd{sc_p.first, pv, fv, yv, xv, mv};
                if (mv == 0) {
                    txt_seeds.push_back(sd);
                    int u_lo = j10::find_unit_idx(uniq_u, U, j10::unit_id_from_pos_frm(std::max(0, pv - 4), -1));
                    int u_hi = j10::find_unit_idx(uniq_u, U, j10::unit_id_from_pos_frm(pv + 16, -1));
                    if (u_lo >= 0) cand_u_list.push_back(u_lo);
                    if (u_hi >= 0) cand_u_list.push_back(u_hi);
                } else if (mv == 1) {
                    int ui = j10::find_unit_idx(uniq_u, U, static_cast<int64_t>(fv));
                    if (ui >= 0) {
                        img_by_u[ui].push_back(sd);
                        cand_u_list.push_back(ui);
                    }
                } else if (mv == 2) {
                    for (int df = -1; df <= 1; ++df) {
                        int ui = j10::find_unit_idx(uniq_u, U, static_cast<int64_t>(fv + df));
                        if (ui >= 0) {
                            vid_by_u[ui].push_back(sd);
                            cand_u_list.push_back(ui);
                        }
                    }
                }
            }
            std::sort(cand_u_list.begin(), cand_u_list.end());
            cand_u_list.erase(std::unique(cand_u_list.begin(), cand_u_list.end()), cand_u_list.end());

            auto& saved = saved_zn[h];
            for (int u : cand_u_list) {
                int32_t st_i = sst[u], ed_i = sed[u];
                if (st_i < 0 || ed_i <= st_i) continue;
                auto iit = img_by_u.find(u);
                auto vit = vid_by_u.find(u);
                const auto* iu_s = (iit != img_by_u.end()) ? &iit->second : nullptr;
                const auto* vu_s = (vit != vid_by_u.end()) ? &vit->second : nullptr;
                if (txt_seeds.empty() && !iu_s && !vu_s) continue;
                for (int32_t i = st_i; i < ed_i; ++i) {
                    if (inv_h[i] != 0 || sel_mask[i] != 0) continue;
                    int32_t pv = 0, fv = -1;
                    int16_t yv = 0, xv = 0;
                    int8_t mv = 0;
                    j10::get_tok_full_meta(s2r[i], h, pos_pair_ptrs, frm_pair_ptrs, yx_pair_ptrs, mod_pair_ptrs,
                                           chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint, &pv, &fv, &yv, &xv, &mv);
                    float orig = zn_h[i];
                    float best = orig;
                    if (mv == 0 && !txt_seeds.empty()) {
                        for (const auto& sd : txt_seeds) {
                            if (pv >= sd.pos - 4 && pv <= sd.pos + 16) {
                                float b = sd.sc - 0.02f;
                                if (b > best) best = b;
                            }
                        }
                    } else if (mv == 1 && iu_s) {
                        for (const auto& sd : *iu_s) {
                            if (fv == sd.frm && std::abs(static_cast<int>(yv) - static_cast<int>(sd.y)) <= 1 &&
                                std::abs(static_cast<int>(xv) - static_cast<int>(sd.x)) <= 3) {
                                float b = sd.sc - 0.02f;
                                if (b > best) best = b;
                            }
                        }
                    } else if (mv == 2 && vu_s) {
                        for (const auto& sd : *vu_s) {
                            if (std::abs(static_cast<int>(yv) - static_cast<int>(sd.y)) <= 1 &&
                                std::abs(static_cast<int>(xv) - static_cast<int>(sd.x)) <= 2) {
                                int df = std::abs(fv - sd.frm);
                                if (df == 0) {
                                    float b = sd.sc - 0.02f;
                                    if (b > best) best = b;
                                } else if (df == 1) {
                                    float b = sd.sc - 0.15f;
                                    if (b > best) best = b;
                                }
                            }
                        }
                    }
                    if (best > orig) {
                        saved.emplace_back(i, orig);
                        zn_h[i] = best;
                    }
                }
            }
        }
#pragma omp barrier

        // Phase C: AVX-512 fast-skip top-rem_k scan over unselected valid tokens
        for (int hp = tid; hp < n_hp; hp += nthr) {
            const int h = hp / kParts;
            const int rem_k = rem_k_h[h];
            if (rem_k <= 0) continue;
            const int p = hp % kParts;
            const int64_t i0 = static_cast<int64_t>(p) * chunk_sz;
            const int64_t i1 = std::min<int64_t>(N, i0 + chunk_sz);
            if (i0 >= i1) continue;

            const float* zn_h = z_norm + static_cast<int64_t>(h) * N;
            const uint8_t* inv_h = inv_mask + static_cast<int64_t>(h) * N;
            const uint8_t* sel_h = sel_mask_buf + static_cast<int64_t>(h) * N;

            auto& pcands = part_priv[hp];
            pcands.reserve(static_cast<size_t>(rem_k * 4 + 32));
            float thr = -1e8f;
            __m512 v_thr = _mm512_set1_ps(thr);
            __m512 v_lo = _mm512_set1_ps(-1e4f);
            __m512 v_hi = _mm512_set1_ps(1e4f);
            __m128i v_zero = _mm_setzero_si128();
            int64_t i = i0;
            for (; i + 16 <= i1; i += 16) {
                __m128i inv16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(inv_h + i));
                __m128i sel16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sel_h + i));
                __mmask16 val_m = _mm_cmpeq_epi8_mask(_mm_or_si128(inv16, sel16), v_zero);
                if (val_m == 0) continue;
                __m512 v = _mm512_min_ps(v_hi, _mm512_max_ps(v_lo, _mm512_loadu_ps(zn_h + i)));
                __mmask16 mm = _mm512_mask_cmp_ps_mask(val_m, v, v_thr, _CMP_GE_OQ);
                if (mm != 0) {
                    float tmp[16];
                    _mm512_storeu_ps(tmp, v);
                    uint32_t m = static_cast<uint32_t>(mm);
                    while (m) {
                        int b = __builtin_ctz(m);
                        m &= (m - 1);
                        pcands.emplace_back(tmp[b], static_cast<int32_t>(i + b));
                    }
                    if (static_cast<int>(pcands.size()) >= rem_k * 4) {
                        std::nth_element(pcands.begin(), pcands.begin() + rem_k, pcands.end(), cmp_desc_idx);
                        pcands.resize(static_cast<size_t>(rem_k));
                        thr = pcands[0].first;
                        for (const auto& pc : pcands) if (pc.first < thr) thr = pc.first;
                        v_thr = _mm512_set1_ps(thr);
                    }
                }
            }
            for (; i < i1; ++i) {
                if (inv_h[i] != 0 || sel_h[i] != 0) continue;
                float v = std::max(-1e4f, std::min(1e4f, zn_h[i]));
                if (static_cast<int>(pcands.size()) < rem_k || v >= thr) {
                    pcands.emplace_back(v, static_cast<int32_t>(i));
                }
            }
            if (static_cast<int>(pcands.size()) > rem_k) {
                std::nth_element(pcands.begin(), pcands.begin() + rem_k, pcands.end(), cmp_desc_idx);
                pcands.resize(static_cast<size_t>(rem_k));
            }
        }
#pragma omp barrier

        // Phase D: merge priv_cands, restore z_norm in-place, sort & write output
        for (int h = tid; h < n_kv; h += nthr) {
            const int rem_k = rem_k_h[h];
            if (rem_k <= 0) continue;
            float* zn_h = z_norm + static_cast<int64_t>(h) * N;
            for (const auto& sv : saved_zn[h]) zn_h[sv.first] = sv.second;

            const int32_t* s2r = sorted_to_raw + static_cast<int64_t>(h) * N;
            auto& selected_list = selected_lists[h];
            std::vector<std::pair<float, int32_t>> priv_cands;
            priv_cands.reserve(static_cast<size_t>(kParts * rem_k));
            for (int p = 0; p < kParts; ++p) {
                const auto& pp = part_priv[h * kParts + p];
                priv_cands.insert(priv_cands.end(), pp.begin(), pp.end());
            }
            if (static_cast<int>(priv_cands.size()) > rem_k) {
                std::nth_element(priv_cands.begin(), priv_cands.begin() + rem_k, priv_cands.end(), cmp_desc_idx);
                priv_cands.resize(static_cast<size_t>(rem_k));
            }
            std::sort(selected_list.begin(), selected_list.end(), cmp_desc_idx);
            std::sort(priv_cands.begin(), priv_cands.end(), cmp_desc_idx);
            int64_t* dst_h = out_raw_idx + static_cast<int64_t>(h) * k_eff;
            int out_p = 0;
            for (const auto& kv : selected_list) {
                if (out_p >= k_eff) break;
                dst_h[out_p++] = static_cast<int64_t>(s2r[kv.second]);
            }
            for (const auto& kv : priv_cands) {
                if (out_p >= k_eff) break;
                dst_h[out_p++] = static_cast<int64_t>(s2r[kv.second]);
            }
        }
    }
    return 0;
}

// Module 2d: Fused 2d_3d_st expand + top-K for non-unified_structural calls
int c3_fused_expand_2d3d_topk(
    const float* sc_raw,
    const int32_t* sorted_to_raw,
    const int32_t* const* pos_pair_ptrs,
    const int32_t* const* frm_pair_ptrs,
    const int16_t* const* yx_pair_ptrs,
    const int8_t* const* mod_pair_ptrs,
    const int64_t* chunk_np,
    int n_chunks,
    int n_kv,
    int64_t N,
    int U,
    const int64_t* uniq_u,
    const int32_t* span_start,
    const int32_t* span_end,
    const int32_t* excl_pos_sorted,
    int excl_pos_len,
    int k_take,
    int64_t* out_raw_idx,
    int n_threads) {
    if (n_kv <= 0 || N <= 0 || U <= 0 || k_take <= 0) return -1;
    std::vector<int64_t> chunk_pair_ends(n_chunks, 0);
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_ends[c] = (c == 0 ? 0 : chunk_pair_ends[c - 1]) + chunk_np[c];
    }
    const int eff_threads = std::max(1, std::min(n_threads, 32));

#pragma omp parallel num_threads(eff_threads)
    for (int h = omp_get_thread_num(); h < n_kv; h += omp_get_num_threads()) {
        const float* sc_h = sc_raw + static_cast<int64_t>(h) * N;
        const int32_t* s2r = sorted_to_raw + static_cast<int64_t>(h) * N;
        const int32_t* ex_h = (excl_pos_sorted && excl_pos_len > 0) ? (excl_pos_sorted + static_cast<int64_t>(h) * excl_pos_len) : nullptr;
        const int32_t* sst = span_start + static_cast<int64_t>(h) * U;
        const int32_t* sed = span_end + static_cast<int64_t>(h) * U;

        std::vector<float> arr(static_cast<size_t>(N), -1e9f);
        std::vector<uint8_t> inv(static_cast<size_t>(N), 1);
        int c_hint = -1;
        int ex_ptr = 0;
        for (int64_t i = 0; i < N; ++i) {
            int32_t rt = s2r[i];
            int32_t pv = j10::get_tok_pos(rt, h, pos_pair_ptrs, chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint);
            if (pv < 0) continue;
            bool dup = false;
            if (ex_h) {
                while (ex_ptr < excl_pos_len && ex_h[ex_ptr] < pv) ++ex_ptr;
                if (ex_ptr < excl_pos_len && ex_h[ex_ptr] == pv) dup = true;
            }
            arr[i] = sc_h[rt];
            inv[i] = dup ? 1 : 0;
        }

        // Top seeds from arr (pre-dup mask matches Python order!)
        int m_seeds = std::min<int>(std::min<int>(std::max<int>(k_take / 6, 32), 64), static_cast<int>(N));
        std::vector<std::pair<float, int32_t>> seed_c;
        seed_c.reserve(static_cast<size_t>(N));
        for (int64_t i = 0; i < N; ++i) {
            if (arr[i] > -1e8f) seed_c.emplace_back(arr[i], static_cast<int32_t>(i));
        }
        if (static_cast<int>(seed_c.size()) > m_seeds) {
            std::nth_element(
                seed_c.begin(),
                seed_c.begin() + m_seeds,
                seed_c.end(),
                [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
            seed_c.resize(static_cast<size_t>(m_seeds));
        }

        struct SSeed { float sc; int32_t pos, frm; int16_t y, x; };
        std::vector<SSeed> txt_s, img_s, vid_s;
        std::vector<int> cand_u;
        for (const auto& sp : seed_c) {
            int32_t pv = 0, fv = -1; int16_t yv = 0, xv = 0; int8_t mv = 0;
            j10::get_tok_full_meta(s2r[sp.second], h, pos_pair_ptrs, frm_pair_ptrs, yx_pair_ptrs, mod_pair_ptrs,
                                   chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint, &pv, &fv, &yv, &xv, &mv);
            if (pv < 0) continue;
            if (mv == 0) {
                txt_s.push_back({sp.first, pv, fv, yv, xv});
                int u0 = j10::find_unit_idx(uniq_u, U, j10::unit_id_from_pos_frm(std::max(0, pv - 4), -1));
                int u1 = j10::find_unit_idx(uniq_u, U, j10::unit_id_from_pos_frm(pv + 16, -1));
                if (u0 >= 0) cand_u.push_back(u0);
                if (u1 >= 0) cand_u.push_back(u1);
            } else if (mv == 1) {
                img_s.push_back({sp.first, pv, fv, yv, xv});
                int ui = j10::find_unit_idx(uniq_u, U, static_cast<int64_t>(fv));
                if (ui >= 0) cand_u.push_back(ui);
            } else if (mv == 2) {
                vid_s.push_back({sp.first, pv, fv, yv, xv});
                for (int df = -1; df <= 1; ++df) {
                    int ui = j10::find_unit_idx(uniq_u, U, static_cast<int64_t>(fv + df));
                    if (ui >= 0) cand_u.push_back(ui);
                }
            }
        }
        std::sort(cand_u.begin(), cand_u.end());
        cand_u.erase(std::unique(cand_u.begin(), cand_u.end()), cand_u.end());

        for (int u : cand_u) {
            int32_t st_i = sst[u], ed_i = sed[u];
            if (st_i < 0 || ed_i <= st_i) continue;
            for (int32_t i = st_i; i < ed_i; ++i) {
                if (inv[i] != 0) continue;
                int32_t pv = 0, fv = -1; int16_t yv = 0, xv = 0; int8_t mv = 0;
                j10::get_tok_full_meta(s2r[i], h, pos_pair_ptrs, frm_pair_ptrs, yx_pair_ptrs, mod_pair_ptrs,
                                       chunk_np, chunk_pair_ends.data(), n_chunks, &c_hint, &pv, &fv, &yv, &xv, &mv);
                float best = arr[i];
                if (mv == 0) {
                    for (const auto& sd : txt_s) {
                        if (pv >= sd.pos - 4 && pv <= sd.pos + 16) best = std::max(best, sd.sc - 0.02f);
                    }
                } else if (mv == 1) {
                    for (const auto& sd : img_s) {
                        if (fv == sd.frm && std::abs(yv - sd.y) <= 1 && std::abs(xv - sd.x) <= 3) best = std::max(best, sd.sc - 0.02f);
                    }
                } else if (mv == 2) {
                    for (const auto& sd : vid_s) {
                        if (std::abs(yv - sd.y) <= 1 && std::abs(xv - sd.x) <= 2) {
                            int df = std::abs(fv - sd.frm);
                            if (df == 0) best = std::max(best, sd.sc - 0.02f);
                            else if (df == 1) best = std::max(best, sd.sc - 0.15f);
                        }
                    }
                }
                arr[i] = best;
            }
        }

        std::vector<std::pair<float, int32_t>> cands;
        cands.reserve(static_cast<size_t>(N));
        for (int64_t i = 0; i < N; ++i) {
            if (inv[i] == 0 && arr[i] > -1e8f) cands.emplace_back(arr[i], static_cast<int32_t>(i));
        }
        int take = std::min<int>(k_take, static_cast<int>(cands.size()));
        if (static_cast<int>(cands.size()) > take) {
            std::nth_element(cands.begin(), cands.begin() + take, cands.end(),
                             [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); });
            cands.resize(static_cast<size_t>(take));
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); });
        int64_t* dst = out_raw_idx + static_cast<int64_t>(h) * k_take;
        for (int k = 0; k < take; ++k) dst[k] = static_cast<int64_t>(s2r[cands[k].second]);
        for (int k = take; k < k_take; ++k) dst[k] = 0;
    }
    return 0;
}

// Module 3: Query-Side Clustering + Key-Mean-Centered Cauchy-Schwarz UB + Background Calibration + L3 Exact BF16
int c3_score_qcluster_bf16(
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
    const uint16_t* k_norm_pair,
    const uint16_t* q_bf16,
    int R,
    int n_rep,
    int t_eff,
    int do_zscore,
    float col_center_beta,
    const float* w_q,
    int query_agg_mode,
    int want_cov,
    int mimic_bf16_spsm,
    const float* pre_mu,
    const float* pre_istd,
    int K_q,
    int top_M,
    float alpha,
    const float* mu_k,
    int bg_sample,
    int n_outliers,
    float* out_sc,
    float* out_cov,
    float* ub_buf,
    double* stage_ms_out,
    int n_threads) {
    if (head_dim != kHeadDim || n_kv <= 0 || n_chunks <= 0 || R <= 0) return -1;
    if (km_mode == 1 && km_group != 64 && km_group != 128) return -2;

    std::vector<int64_t> chunk_pair_off(n_chunks, 0);
    std::vector<int64_t> chunk_pair_ends(n_chunks, 0);
    int64_t P_tot = 0;
    for (int c = 0; c < n_chunks; ++c) {
        chunk_pair_off[c] = P_tot;
        P_tot += chunk_np[c];
        chunk_pair_ends[c] = P_tot;
    }
    const int64_t N = 2 * P_tot;

    // Fallback to exact BF16 when clustering saves nothing or stats unavailable
    if (R <= std::max(K_q * 2, 48) || N <= top_M || !do_zscore || pre_mu == nullptr || pre_istd == nullptr || k_norm_pair == nullptr) {
        double t0 = omp_get_wtime();
        int rc = c3_score_exact_bf16(
            kp_ptrs, kp_sc_ptrs, km_ptrs, km_sc_ptrs, pos_pair_ptrs, chunk_np, n_chunks,
            n_kv, head_dim, km_mode, km_group, q_bf16, R, n_rep, t_eff, do_zscore, col_center_beta,
            w_q, query_agg_mode, want_cov, mimic_bf16_spsm, nullptr, nullptr, out_sc, out_cov, n_threads);
        if (stage_ms_out) {
            stage_ms_out[0] = 0.0;
            stage_ms_out[1] = 0.0;
            stage_ms_out[2] = (omp_get_wtime() - t0) * 1000.0;
        }
        return rc;
    }

    const double t_start = omp_get_wtime();
    const bool use_col_center = (col_center_beta > 0.0f) && (t_eff >= 4);
    const bool use_wq = (!use_col_center) && (w_q != nullptr);
    const bool use_centered = (mu_k != nullptr);
    const int eff_Kq = std::max(1, std::min(K_q, R));
    const int eff_out = (eff_Kq > 8 && n_outliers > 0) ? std::min(n_outliers, eff_Kq / 4) : 0;
    const int k_base = std::max(1, eff_Kq - eff_out);
    const int eff_threads = std::max(1, std::min(n_threads, 32));
    const bool need_cov_out = (out_cov != nullptr && want_cov != 0 && t_eff >= 6);

    const int n_b8 = R / 8;
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_bf16);
    std::vector<uint32_t> q_pack8(static_cast<size_t>(n_kv) * n_b8 * 512, 0);
    std::vector<float> std_buf(static_cast<size_t>(n_kv) * R, 1.0f);
    for (int i = 0; i < n_kv * R; ++i) std_buf[i] = 1.0f / std::max(1e-12f, pre_istd[i]);

    struct HeadCluster {
        std::vector<uint8_t> c_u8;
        std::vector<float> s_c;
        std::vector<int32_t> csum_g;
        std::vector<uint32_t> chi4;
        std::vector<uint32_t> clo4;
        std::vector<float> rho;
        std::vector<float> b_max;
        std::vector<float> b_rep;
    };
    std::vector<HeadCluster> hcl(static_cast<size_t>(n_kv));

    // Phase 0: Pre-pack q_pack8 + key-mean-centered FPS + 3-iter Lloyd + outlier singletons (fixed 32-thread pool)
#pragma omp parallel num_threads(eff_threads)
    for (int h = omp_get_thread_num(); h < n_kv; h += omp_get_num_threads()) {
        if (n_b8 > 0) {
            const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
            uint32_t* dst_h = q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512;
            for (int b8 = 0; b8 < n_b8; ++b8) {
                uint32_t* dst_b = dst_h + static_cast<size_t>(b8) * 512;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t* src_r = q32_h + static_cast<size_t>(b8 * 8 + k) * 64;
                    for (int d2 = 0; d2 < 64; ++d2) {
                        dst_b[d2 * 8 + k] = src_r[d2];
                    }
                }
            }
        }

        const uint16_t* qb_h = q_bf16 + static_cast<int64_t>(h) * R * kHeadDim;
        const float* mu_h = pre_mu + static_cast<int64_t>(h) * R;
        const float* istd_h = pre_istd + static_cast<int64_t>(h) * R;
        const float* wq_h = use_wq ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
        const float* muk_h = use_centered ? (mu_k + static_cast<int64_t>(h) * kHeadDim) : nullptr;

        std::vector<float> qt(static_cast<size_t>(R) * kHeadDim);
        std::vector<float> bt(static_cast<size_t>(R), 0.0f);
        std::vector<float> q_mean(kHeadDim, 0.0f);
        float b_mean = 0.0f;

        for (int r = 0; r < R; ++r) {
            float istd = istd_h[r];
            float w = wq_h ? wq_h[r] : 1.0f;
            float sc_r = kInvSqrt128 * istd * w;
            float b_r = use_centered ? 0.0f : ((-mu_h[r] * istd) * w);
            bt[r] = b_r;
            b_mean += b_r;
            float* qr = qt.data() + static_cast<size_t>(r) * kHeadDim;
            const uint16_t* src = qb_h + static_cast<size_t>(r) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                float v = bf16_to_f32(src[d]) * sc_r;
                qr[d] = v;
                q_mean[d] += v;
            }
        }
        if (use_col_center) {
            float coeff = col_center_beta / static_cast<float>(R);
            for (int d = 0; d < kHeadDim; ++d) q_mean[d] *= coeff;
            b_mean *= coeff;
            for (int r = 0; r < R; ++r) {
                float* qr = qt.data() + static_cast<size_t>(r) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) qr[d] -= q_mean[d];
                if (!use_centered) bt[r] -= b_mean;
            }
        }

        // Deterministic FPS initialization over k_base clusters
        std::vector<float> centers(static_cast<size_t>(eff_Kq) * kHeadDim, 0.0f);
        std::vector<float> min_dist2(static_cast<size_t>(R), 1e30f);
        float zero_v[kHeadDim] = {0.0f};
        int first_i = 0;
        float best_n2 = -1.0f;
        for (int r = 0; r < R; ++r) {
            float n2 = j10::l2_dist2_128_avx512(qt.data() + static_cast<size_t>(r) * kHeadDim, zero_v);
            if (n2 > best_n2) { best_n2 = n2; first_i = r; }
        }
        std::memcpy(centers.data(), qt.data() + static_cast<size_t>(first_i) * kHeadDim, kHeadDim * sizeof(float));

        for (int m = 1; m < k_base; ++m) {
            const float* cm = centers.data() + static_cast<size_t>(m - 1) * kHeadDim;
            int next_i = 0;
            float max_d2 = -1.0f;
            for (int r = 0; r < R; ++r) {
                float d2 = j10::l2_dist2_128_avx512(qt.data() + static_cast<size_t>(r) * kHeadDim, cm);
                if (d2 < min_dist2[r]) min_dist2[r] = d2;
                if (min_dist2[r] > max_d2) { max_d2 = min_dist2[r]; next_i = r; }
            }
            std::memcpy(centers.data() + static_cast<size_t>(m) * kHeadDim,
                        qt.data() + static_cast<size_t>(next_i) * kHeadDim, kHeadDim * sizeof(float));
        }

        // 3 iterations of Lloyd refinement over k_base clusters
        std::vector<int> assign(static_cast<size_t>(R), 0);
        std::vector<float> sums(static_cast<size_t>(k_base) * kHeadDim, 0.0f);
        std::vector<int> cnts(static_cast<size_t>(k_base), 0);
        for (int it = 0; it < 3; ++it) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(cnts.begin(), cnts.end(), 0);
            for (int r = 0; r < R; ++r) {
                const float* qr = qt.data() + static_cast<size_t>(r) * kHeadDim;
                int bm = 0;
                float bd2 = 1e30f;
                for (int m = 0; m < k_base; ++m) {
                    float d2 = j10::l2_dist2_128_avx512(qr, centers.data() + static_cast<size_t>(m) * kHeadDim);
                    if (d2 < bd2) { bd2 = d2; bm = m; }
                }
                assign[r] = bm;
                cnts[bm] += 1;
                float* sm = sums.data() + static_cast<size_t>(bm) * kHeadDim;
                for (int d = 0; d < kHeadDim; d += 16) {
                    _mm512_storeu_ps(sm + d, _mm512_add_ps(_mm512_loadu_ps(sm + d), _mm512_loadu_ps(qr + d)));
                }
            }
            for (int m = 0; m < k_base; ++m) {
                if (cnts[m] > 0) {
                    __m512 vinv = _mm512_set1_ps(1.0f / static_cast<float>(cnts[m]));
                    float* cm = centers.data() + static_cast<size_t>(m) * kHeadDim;
                    const float* sm = sums.data() + static_cast<size_t>(m) * kHeadDim;
                    for (int d = 0; d < kHeadDim; d += 16) {
                        _mm512_storeu_ps(cm + d, _mm512_mul_ps(_mm512_loadu_ps(sm + d), vinv));
                    }
                }
            }
        }

        // Promote eff_out furthest query rows to singleton clusters to tighten remaining rho_m
        if (eff_out > 0) {
            std::vector<uint8_t> is_promoted(static_cast<size_t>(R), 0);
            for (int oi = 0; oi < eff_out; ++oi) {
                int worst_r = -1;
                float worst_d2 = -1.0f;
                int cur_k = k_base + oi;
                for (int r = 0; r < R; ++r) {
                    if (is_promoted[r]) continue;
                    const float* qr = qt.data() + static_cast<size_t>(r) * kHeadDim;
                    float bd2 = 1e30f;
                    for (int m = 0; m < cur_k; ++m) {
                        float d2 = j10::l2_dist2_128_avx512(qr, centers.data() + static_cast<size_t>(m) * kHeadDim);
                        if (d2 < bd2) bd2 = d2;
                    }
                    if (bd2 > worst_d2) { worst_d2 = bd2; worst_r = r; }
                }
                if (worst_r >= 0) {
                    is_promoted[worst_r] = 1;
                    std::memcpy(centers.data() + static_cast<size_t>(cur_k) * kHeadDim,
                                qt.data() + static_cast<size_t>(worst_r) * kHeadDim, kHeadDim * sizeof(float));
                    assign[worst_r] = cur_k;
                } else {
                    std::memcpy(centers.data() + static_cast<size_t>(cur_k) * kHeadDim,
                                centers.data(), kHeadDim * sizeof(float));
                }
            }
            // Re-average base clusters excluding promoted singletons
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(cnts.begin(), cnts.end(), 0);
            for (int r = 0; r < R; ++r) {
                const float* qr = qt.data() + static_cast<size_t>(r) * kHeadDim;
                int bm = 0;
                float bd2 = 1e30f;
                for (int m = 0; m < eff_Kq; ++m) {
                    float d2 = j10::l2_dist2_128_avx512(qr, centers.data() + static_cast<size_t>(m) * kHeadDim);
                    if (d2 < bd2) { bd2 = d2; bm = m; }
                }
                assign[r] = bm;
                if (bm < k_base) {
                    cnts[bm] += 1;
                    float* sm = sums.data() + static_cast<size_t>(bm) * kHeadDim;
                    for (int d = 0; d < kHeadDim; d += 16) {
                        _mm512_storeu_ps(sm + d, _mm512_add_ps(_mm512_loadu_ps(sm + d), _mm512_loadu_ps(qr + d)));
                    }
                }
            }
            for (int m = 0; m < k_base; ++m) {
                if (cnts[m] > 0) {
                    __m512 vinv = _mm512_set1_ps(1.0f / static_cast<float>(cnts[m]));
                    float* cm = centers.data() + static_cast<size_t>(m) * kHeadDim;
                    const float* sm = sums.data() + static_cast<size_t>(m) * kHeadDim;
                    for (int d = 0; d < kHeadDim; d += 16) {
                        _mm512_storeu_ps(cm + d, _mm512_mul_ps(_mm512_loadu_ps(sm + d), vinv));
                    }
                }
            }
        }

        for (int r = 0; r < R; ++r) {
            const float* qr = qt.data() + static_cast<size_t>(r) * kHeadDim;
            int bm = 0;
            float bd2 = 1e30f;
            for (int m = 0; m < eff_Kq; ++m) {
                float d2 = j10::l2_dist2_128_avx512(qr, centers.data() + static_cast<size_t>(m) * kHeadDim);
                if (d2 < bd2) { bd2 = d2; bm = m; }
            }
            assign[r] = bm;
        }

        constexpr float kSqrt128 = 11.313708498984761f;
        std::vector<float> centers_scaled(static_cast<size_t>(eff_Kq) * kHeadDim);
        for (size_t i = 0; i < centers.size(); ++i) centers_scaled[i] = centers[i] * kSqrt128;

        std::vector<float> c_deq_scaled(static_cast<size_t>(eff_Kq) * kHeadDim);
        auto& hc = hcl[h];
        j10::quantize_q_1term_host(centers_scaled.data(), eff_Kq, hc.c_u8, hc.s_c, hc.csum_g, hc.chi4, hc.clo4, c_deq_scaled.data());

        // Compute exact covering radius rho_m against DEQUANTIZED centroid c_hat_m = c_deq_scaled / sqrt(128)
        std::vector<float> c_deq(static_cast<size_t>(eff_Kq) * kHeadDim);
        for (size_t i = 0; i < c_deq_scaled.size(); ++i) c_deq[i] = c_deq_scaled[i] * kInvSqrt128;

        hc.rho.assign(static_cast<size_t>(eff_Kq), 0.0f);
        hc.b_max.assign(static_cast<size_t>(eff_Kq), -1e30f);
        hc.b_rep.assign(static_cast<size_t>(eff_Kq), 0.0f);
        std::vector<float> rep_best_d2(static_cast<size_t>(eff_Kq), 1e30f);

        for (int r = 0; r < R; ++r) {
            int m = assign[r];
            float d2 = j10::l2_dist2_128_avx512(qt.data() + static_cast<size_t>(r) * kHeadDim,
                                                 c_deq.data() + static_cast<size_t>(m) * kHeadDim);
            float dist = std::sqrt(d2);
            if (dist > hc.rho[m]) hc.rho[m] = dist;
            if (!use_centered) {
                if (bt[r] > hc.b_max[m]) hc.b_max[m] = bt[r];
                if (d2 < rep_best_d2[m]) { rep_best_d2[m] = d2; hc.b_rep[m] = bt[r]; }
            }
        }
        for (int m = 0; m < eff_Kq; ++m) {
            if (use_centered) {
                const float* cm = c_deq.data() + static_cast<size_t>(m) * kHeadDim;
                __m512 d_acc = _mm512_setzero_ps();
                for (int d = 0; d < kHeadDim; d += 16) {
                    d_acc = _mm512_fmadd_ps(_mm512_loadu_ps(cm + d), _mm512_loadu_ps(muk_h + d), d_acc);
                }
                float b_c = -_mm512_reduce_add_ps(d_acc);
                hc.b_rep[m] = b_c;
                hc.b_max[m] = b_c;
            } else {
                if (hc.b_max[m] < -1e20f) hc.b_max[m] = 0.0f;
            }
            if (alpha >= 0.99f) {
                hc.rho[m] = hc.rho[m] * 1.005f + 0.004f;
            }
        }
    }
    const double t_cluster = omp_get_wtime();

    // Stage 1 + Histogram + Extract + Stage 2 + Background Calibration inside fused 32-thread regions!
    auto tasks = build_tasks(n_kv, chunk_np, n_chunks, 256);
    const int n_tasks = static_cast<int>(tasks.size());
    std::vector<float> tk_vmin(static_cast<size_t>(n_tasks), 1e30f);
    std::vector<float> tk_vmax(static_cast<size_t>(n_tasks), -1e30f);

    constexpr int kParts = 4;
    constexpr int kBins = 1024;
    const int n_hp = n_kv * kParts;
    const int64_t chunk_sz = ((N + kParts - 1) / kParts + 15) & ~int64_t(15);

    std::vector<float> h_vmin(static_cast<size_t>(n_kv), 1e30f);
    std::vector<float> h_vmax(static_cast<size_t>(n_kv), -1e30f);
    std::vector<uint32_t> part_hist(static_cast<size_t>(n_hp) * kBins, 0);
    std::vector<float> h_thr(static_cast<size_t>(n_kv), 0.0f);
    std::vector<float> h_hi_thr(static_cast<size_t>(n_kv), 0.0f);
    std::vector<uint8_t> h_use_hist(static_cast<size_t>(n_kv), 0);
    std::vector<std::vector<int64_t>> part_above(static_cast<size_t>(n_hp));
    std::vector<std::vector<int64_t>> part_border(static_cast<size_t>(n_hp));
    std::vector<std::vector<int64_t>> cand_pairs(static_cast<size_t>(n_kv));

    const int64_t n_bg_pairs = (bg_sample > 0) ? std::min<int64_t>(P_tot, static_cast<int64_t>(bg_sample) / 2) : 0;
    std::vector<int64_t> bg_pair_list(static_cast<size_t>(n_bg_pairs), 0);
    for (int64_t bi = 0; bi < n_bg_pairs; ++bi) {
        bg_pair_list[static_cast<size_t>(bi)] = (bi * P_tot) / n_bg_pairs;
    }
    std::vector<std::vector<float>> bg_est_sc(static_cast<size_t>(n_kv));
    std::vector<std::vector<float>> bg_est_cov(static_cast<size_t>(n_kv));

    static std::vector<uint8_t> g_is_exact;
    const size_t tot_tok_all = static_cast<size_t>(n_kv) * static_cast<size_t>(N);
    if (n_bg_pairs > 0 && g_is_exact.size() < tot_tok_all) {
        g_is_exact.resize(tot_tok_all);
    }

    double t_stage1 = t_cluster;

#pragma omp parallel num_threads(eff_threads)
    {
        // Stage 1: Full 100% EXACT Key streaming scan with K_q centroids (1-term VNNI)
#pragma omp for schedule(dynamic, 4)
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
            const uint16_t* kn_h = k_norm_pair + (static_cast<int64_t>(h) * P_tot + chunk_pair_off[c]) * 2;

            const auto& hc = hcl[h];
            float* out_h = out_sc + static_cast<int64_t>(h) * N + chunk_pair_off[c] * 2;
            float* cov_h = out_cov ? (out_cov + static_cast<int64_t>(h) * N + chunk_pair_off[c] * 2) : nullptr;
            float* ub_h = ub_buf + static_cast<int64_t>(h) * N + chunk_pair_off[c] * 2;

            __m512 loc_min = _mm512_set1_ps(1e30f);
            __m512 loc_max = _mm512_set1_ps(-1e30f);
            __m512 neg_ub = _mm512_set1_ps(-1e30f);

            for (int64_t p0 = tk.p_start; p0 < tk.p_end; p0 += kTilePairs) {
                TilePacked tp;
                prepare_tile(kp_h, kpsc_h, km_h, kmsc_h, pos_h, p0, np_c, km_mode, km_group, tp);

                float kn0_arr[16] = {0}, kn1_arr[16] = {0};
                for (int lp = 0; lp < tp.valid_p; ++lp) {
                    kn0_arr[lp] = bf16_to_f32(kn_h[(p0 + lp) * 2 + 0]);
                    kn1_arr[lp] = bf16_to_f32(kn_h[(p0 + lp) * 2 + 1]);
                }
                __m512 kn0 = _mm512_loadu_ps(kn0_arr);
                __m512 kn1 = _mm512_loadu_ps(kn1_arr);

                __m512 est0 = _mm512_set1_ps(-1e9f), est1 = _mm512_set1_ps(-1e9f);
                __m512 ub0 = _mm512_set1_ps(-1e9f), ub1 = _mm512_set1_ps(-1e9f);

                int m = 0;
                for (; m + 3 < eff_Kq; m += 4) {
                    __m512 s0[4], s1[4];
                    score_4rows_tile(tp, hc.c_u8.data(), hc.s_c.data(), hc.csum_g.data(),
                                     hc.chi4.data(), hc.clo4.data(), m, 1, km_mode, km_group, 0, s0, s1);
                    for (int k = 0; k < 4; ++k) {
                        int mi = m + k;
                        __m512 br = _mm512_set1_ps(hc.b_rep[mi]);
                        __m512 bm = _mm512_set1_ps(hc.b_max[mi]);
                        __m512 ar = _mm512_set1_ps(alpha * hc.rho[mi]);
                        est0 = _mm512_max_ps(est0, _mm512_add_ps(s0[k], br));
                        est1 = _mm512_max_ps(est1, _mm512_add_ps(s1[k], br));
                        ub0 = _mm512_max_ps(ub0, _mm512_fmadd_ps(ar, kn0, _mm512_add_ps(s0[k], bm)));
                        ub1 = _mm512_max_ps(ub1, _mm512_fmadd_ps(ar, kn1, _mm512_add_ps(s1[k], bm)));
                    }
                }
                for (; m < eff_Kq; ++m) {
                    __m512 s0, s1;
                    score_row_tile(tp, hc.c_u8.data(), hc.s_c.data(), hc.csum_g.data(),
                                   hc.chi4.data(), hc.clo4.data(), m, 1, km_mode, km_group, 0, &s0, &s1);
                    __m512 br = _mm512_set1_ps(hc.b_rep[m]);
                    __m512 bm = _mm512_set1_ps(hc.b_max[m]);
                    __m512 ar = _mm512_set1_ps(alpha * hc.rho[m]);
                    est0 = _mm512_max_ps(est0, _mm512_add_ps(s0, br));
                    est1 = _mm512_max_ps(est1, _mm512_add_ps(s1, br));
                    ub0 = _mm512_max_ps(ub0, _mm512_fmadd_ps(ar, kn0, _mm512_add_ps(s0, bm)));
                    ub1 = _mm512_max_ps(ub1, _mm512_fmadd_ps(ar, kn1, _mm512_add_ps(s1, bm)));
                }
                interleave_and_store_tokens(out_h + p0 * 2, tp.valid_p, est0, est1, tp.mask0, tp.mask1);
                if (cov_h) interleave_and_store_tokens(cov_h + p0 * 2, tp.valid_p, est0, est1, tp.mask0, tp.mask1);
                loc_min = _mm512_mask_min_ps(loc_min, tp.mask0, loc_min, ub0);
                loc_min = _mm512_mask_min_ps(loc_min, tp.mask1, loc_min, ub1);
                loc_max = _mm512_mask_max_ps(loc_max, tp.mask0, loc_max, ub0);
                loc_max = _mm512_mask_max_ps(loc_max, tp.mask1, loc_max, ub1);
                __m512 u0m = _mm512_mask_mov_ps(neg_ub, tp.mask0, ub0);
                __m512 u1m = _mm512_mask_mov_ps(neg_ub, tp.mask1, ub1);
                float b0[16], b1[16];
                _mm512_storeu_ps(b0, u0m);
                _mm512_storeu_ps(b1, u1m);
                float* ub_dst = ub_h + p0 * 2;
                for (int lp = 0; lp < tp.valid_p; ++lp) {
                    ub_dst[lp * 2 + 0] = b0[lp];
                    ub_dst[lp * 2 + 1] = b1[lp];
                }
            }
            tk_vmin[ti] = _mm512_reduce_min_ps(loc_min);
            tk_vmax[ti] = _mm512_reduce_max_ps(loc_max);
        }

#pragma omp single
        {
            t_stage1 = omp_get_wtime();
            for (int ti = 0; ti < n_tasks; ++ti) {
                int h = tasks[ti].h;
                if (tk_vmin[ti] < h_vmin[h]) h_vmin[h] = tk_vmin[ti];
                if (tk_vmax[ti] > h_vmax[h]) h_vmax[h] = tk_vmax[ti];
            }
        }

        // Histogram pass (fixed 32 threads)
#pragma omp for schedule(static)
        for (int hp = 0; hp < n_hp; ++hp) {
            const int h = hp / kParts;
            const int p = hp % kParts;
            const float vmin = h_vmin[h], vmax = h_vmax[h];
            if (vmax <= vmin + 1e-6f) continue;
            const int64_t i0 = static_cast<int64_t>(p) * chunk_sz;
            const int64_t i1 = std::min<int64_t>(N, i0 + chunk_sz);
            if (i0 >= i1) continue;
            const float* ub_h = ub_buf + static_cast<int64_t>(h) * N;
            uint32_t* hist = part_hist.data() + static_cast<size_t>(hp) * kBins;
            const float scale = static_cast<float>(kBins - 1) / (vmax - vmin);
            const __m512 v_vmin = _mm512_set1_ps(vmin);
            const __m512 v_sc = _mm512_set1_ps(scale);
            const __m512 v_neg20 = _mm512_set1_ps(-1e20f);
            const __m512i v_zero = _mm512_setzero_si512();
            const __m512i v_maxb = _mm512_set1_epi32(kBins - 1);
            int64_t i = i0;
            for (; i + 16 <= i1; i += 16) {
                __m512 v = _mm512_loadu_ps(ub_h + i);
                __mmask16 vm = _mm512_cmp_ps_mask(v, v_neg20, _CMP_GT_OQ);
                if (vm == 0) continue;
                __m512i bi = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_sub_ps(v, v_vmin), v_sc));
                bi = _mm512_min_epi32(v_maxb, _mm512_max_epi32(v_zero, bi));
                int32_t b_arr[16];
                _mm512_storeu_si512(b_arr, bi);
                uint32_t m = static_cast<uint32_t>(vm);
                while (m) {
                    int lane = __builtin_ctz(m);
                    m &= (m - 1);
                    ++hist[b_arr[lane]];
                }
            }
            for (; i < i1; ++i) {
                float v = ub_h[i];
                if (v > -1e20f) {
                    int b = static_cast<int>((v - vmin) * scale);
                    if (b < 0) b = 0;
                    if (b >= kBins) b = kBins - 1;
                    ++hist[b];
                }
            }
        }

#pragma omp single
        {
            for (int h = 0; h < n_kv; ++h) {
                const float vmin = h_vmin[h], vmax = h_vmax[h];
                if (vmax <= vmin + 1e-6f) continue;
                uint32_t hist[kBins] = {0};
                for (int p = 0; p < kParts; ++p) {
                    const uint32_t* ph = part_hist.data() + static_cast<size_t>(h * kParts + p) * kBins;
                    for (int b = 0; b < kBins; ++b) hist[b] += ph[b];
                }
                int64_t cum = 0;
                int cut_bin = 0;
                for (int b = kBins - 1; b >= 0; --b) {
                    cum += hist[b];
                    if (cum >= top_M) { cut_bin = b; break; }
                }
                if (cum <= std::max<int64_t>(static_cast<int64_t>(top_M) * 4, top_M + 4096)) {
                    const float scale = static_cast<float>(kBins - 1) / (vmax - vmin);
                    h_thr[h] = vmin + static_cast<float>(cut_bin) / scale - 1e-6f;
                    h_hi_thr[h] = vmin + static_cast<float>(cut_bin + 1) / scale;
                    h_use_hist[h] = 1;
                }
            }
        }

        // Fast-skip extract + zero g_is_exact if bg calibration enabled
#pragma omp for schedule(static)
        for (int hp = 0; hp < n_hp; ++hp) {
            const int h = hp / kParts;
            const int p = hp % kParts;
            const int64_t i0 = static_cast<int64_t>(p) * chunk_sz;
            const int64_t i1 = std::min<int64_t>(N, i0 + chunk_sz);
            if (i0 >= i1) continue;
            if (n_bg_pairs > 0) {
                std::memset(g_is_exact.data() + static_cast<size_t>(h) * N + i0, 0, static_cast<size_t>(i1 - i0));
            }
            if (!h_use_hist[h]) continue;
            const float* ub_h = ub_buf + static_cast<int64_t>(h) * N;
            const float thr = h_thr[h], hi_thr = h_hi_thr[h];
            const __m512 v_thr = _mm512_set1_ps(thr);
            auto& ab = part_above[hp];
            auto& bd = part_border[hp];
            ab.reserve(static_cast<size_t>(top_M / kParts + 128));
            bd.reserve(256);
            int64_t i = i0;
            for (; i + 16 <= i1; i += 16) {
                __m512 v = _mm512_loadu_ps(ub_h + i);
                __mmask16 mm = _mm512_cmp_ps_mask(v, v_thr, _CMP_GE_OQ);
                if (mm != 0) {
                    float tmp[16];
                    _mm512_storeu_ps(tmp, v);
                    uint32_t m = static_cast<uint32_t>(mm);
                    while (m) {
                        int lane = __builtin_ctz(m);
                        m &= (m - 1);
                        if (tmp[lane] >= hi_thr) ab.push_back(i + lane);
                        else bd.push_back(i + lane);
                    }
                }
            }
            for (; i < i1; ++i) {
                float v = ub_h[i];
                if (v >= hi_thr) ab.push_back(i);
                else if (v >= thr) bd.push_back(i);
            }
        }

        // Merge top-M pairs + evenly-strided bg_pairs + save Stage-1 bg estimates + mark g_is_exact
#pragma omp for schedule(static)
        for (int h = 0; h < n_kv; ++h) {
            std::vector<int64_t> top_tok;
            const float* ub_h = ub_buf + static_cast<int64_t>(h) * N;
            if (h_use_hist[h]) {
                top_tok.reserve(static_cast<size_t>(top_M + 256));
                std::vector<int64_t> border;
                for (int p = 0; p < kParts; ++p) {
                    const auto& ab = part_above[h * kParts + p];
                    const auto& bd = part_border[h * kParts + p];
                    top_tok.insert(top_tok.end(), ab.begin(), ab.end());
                    border.insert(border.end(), bd.begin(), bd.end());
                }
                int64_t need = static_cast<int64_t>(top_M) - static_cast<int64_t>(top_tok.size());
                if (need > 0 && static_cast<int64_t>(border.size()) > need) {
                    std::nth_element(border.begin(), border.begin() + static_cast<ptrdiff_t>(need), border.end(),
                                     [&](int64_t a, int64_t b) { return ub_h[a] > ub_h[b]; });
                    border.resize(static_cast<size_t>(need));
                }
                if (need > 0) {
                    top_tok.insert(top_tok.end(), border.begin(), border.end());
                } else if (static_cast<int64_t>(top_tok.size()) > top_M) {
                    std::nth_element(top_tok.begin(), top_tok.begin() + top_M, top_tok.end(),
                                     [&](int64_t a, int64_t b) { return ub_h[a] > ub_h[b]; });
                    top_tok.resize(static_cast<size_t>(top_M));
                }
            } else {
                j10::select_top_m_indices(ub_h, N, top_M, top_tok);
            }
            auto& cp = cand_pairs[h];
            cp.resize(top_tok.size() + static_cast<size_t>(n_bg_pairs));
            for (size_t i = 0; i < top_tok.size(); ++i) cp[i] = top_tok[i] >> 1;
            if (n_bg_pairs > 0) {
                const float* out_h = out_sc + static_cast<int64_t>(h) * N;
                const float* cov_h = need_cov_out ? (out_cov + static_cast<int64_t>(h) * N) : nullptr;
                bg_est_sc[h].resize(static_cast<size_t>(n_bg_pairs) * 2);
                if (cov_h) bg_est_cov[h].resize(static_cast<size_t>(n_bg_pairs) * 2);
                for (int64_t bi = 0; bi < n_bg_pairs; ++bi) {
                    int64_t pr = bg_pair_list[static_cast<size_t>(bi)];
                    cp[top_tok.size() + static_cast<size_t>(bi)] = pr;
                    bg_est_sc[h][static_cast<size_t>(bi) * 2 + 0] = out_h[pr * 2 + 0];
                    bg_est_sc[h][static_cast<size_t>(bi) * 2 + 1] = out_h[pr * 2 + 1];
                    if (cov_h) {
                        bg_est_cov[h][static_cast<size_t>(bi) * 2 + 0] = cov_h[pr * 2 + 0];
                        bg_est_cov[h][static_cast<size_t>(bi) * 2 + 1] = cov_h[pr * 2 + 1];
                    }
                }
            }
            std::sort(cp.begin(), cp.end());
            cp.erase(std::unique(cp.begin(), cp.end()), cp.end());
            if (n_bg_pairs > 0) {
                uint8_t* ex_h = g_is_exact.data() + static_cast<size_t>(h) * N;
                for (int64_t pr : cp) {
                    ex_h[pr * 2 + 0] = 1;
                    ex_h[pr * 2 + 1] = 1;
                }
            }
        }
    }

    // Build flat task list of 16-pair blocks for Stage 2 L3-cache exact BF16 rescoring
    struct S2Task { int h; int64_t i0; int64_t cnt; };
    std::vector<S2Task> s2_tasks;
    for (int h = 0; h < n_kv; ++h) {
        int64_t np_sel = static_cast<int64_t>(cand_pairs[h].size());
        for (int64_t i0 = 0; i0 < np_sel; i0 += kTilePairs) {
            s2_tasks.push_back({h, i0, std::min<int64_t>(kTilePairs, np_sel - i0)});
        }
    }
    const int n_s2 = static_cast<int>(s2_tasks.size());
    std::vector<float> delta_bg(static_cast<size_t>(n_kv), 0.0f);
    std::vector<float> delta_cov(static_cast<size_t>(n_kv), 0.0f);

#pragma omp parallel num_threads(eff_threads)
    {
#pragma omp for schedule(dynamic, 4)
        for (int si = 0; si < n_s2; ++si) {
            const auto& tk = s2_tasks[si];
            int h = tk.h;
            const int64_t* prs = cand_pairs[h].data() + tk.i0;
            j10::TilePackedBF16 tp;
            j10::prepare_tile_bf16_gathered(
                kp_ptrs, kp_sc_ptrs, km_ptrs, km_sc_ptrs, pos_pair_ptrs,
                chunk_np, chunk_pair_ends.data(), n_chunks, h, km_mode, km_group,
                prs, static_cast<int>(tk.cnt), tp);

            float tmp_sc[32];
            float tmp_cv[32];
            const uint32_t* q32_h = q32 + static_cast<int64_t>(h) * R * 64;
            const uint32_t* qp8_h = (n_b8 > 0) ? (q_pack8.data() + static_cast<size_t>(h) * n_b8 * 512) : nullptr;
            const float* wq_h = use_wq ? (w_q + static_cast<int64_t>(h) * R) : nullptr;
            const float* mu_h = pre_mu + static_cast<int64_t>(h) * R;
            const float* istd_h = pre_istd + static_cast<int64_t>(h) * R;
            const float* std_h_p = std_buf.data() + static_cast<size_t>(h) * R;
            j10::eval_tile_pass2_bf16(
                tp, q32_h, R, n_rep, t_eff, mimic_bf16_spsm, 1, col_center_beta, wq_h,
                query_agg_mode, want_cov, istd_h, mu_h,
                tmp_sc, (out_cov != nullptr) ? tmp_cv : nullptr, qp8_h, std_h_p);

            float* out_h = out_sc + static_cast<int64_t>(h) * N;
            float* cov_h = out_cov ? (out_cov + static_cast<int64_t>(h) * N) : nullptr;
            for (int lp = 0; lp < tp.valid_p; ++lp) {
                int64_t base = prs[lp] * 2;
                out_h[base + 0] = tmp_sc[lp * 2 + 0];
                out_h[base + 1] = tmp_sc[lp * 2 + 1];
                if (cov_h && want_cov && t_eff >= 6) {
                    cov_h[base + 0] = tmp_cv[lp * 2 + 0];
                    cov_h[base + 1] = tmp_cv[lp * 2 + 1];
                }
            }
        }

        if (n_bg_pairs > 0) {
#pragma omp for schedule(static)
            for (int h = 0; h < n_kv; ++h) {
                const float* out_h = out_sc + static_cast<int64_t>(h) * N;
                const float* cov_h = need_cov_out ? (out_cov + static_cast<int64_t>(h) * N) : nullptr;
                std::vector<float> diffs;
                std::vector<float> diffs_c;
                diffs.reserve(static_cast<size_t>(n_bg_pairs) * 2);
                if (cov_h) diffs_c.reserve(static_cast<size_t>(n_bg_pairs) * 2);
                for (int64_t bi = 0; bi < n_bg_pairs; ++bi) {
                    int64_t pr = bg_pair_list[static_cast<size_t>(bi)];
                    for (int par = 0; par < 2; ++par) {
                        float est_v = bg_est_sc[h][static_cast<size_t>(bi) * 2 + par];
                        float ex_v = out_h[pr * 2 + par];
                        if (est_v > -1e3f && ex_v > -1e3f) diffs.push_back(ex_v - est_v);
                        if (cov_h) {
                            float ec = bg_est_cov[h][static_cast<size_t>(bi) * 2 + par];
                            float xc = cov_h[pr * 2 + par];
                            if (ec > -1e3f && xc > -1e3f) diffs_c.push_back(xc - ec);
                        }
                    }
                }
                if (!diffs.empty()) {
                    float d = j10::torch_median_lower(diffs);
                    delta_bg[h] = std::max(-1.5f, std::min(2.0f, d));
                }
                if (cov_h && !diffs_c.empty()) {
                    float dc = j10::torch_median_lower(diffs_c);
                    delta_cov[h] = std::max(-1.5f, std::min(2.0f, dc));
                }
            }

            const __m512 v_neg1k = _mm512_set1_ps(-1e3f);
            const __m128i v_zero = _mm_setzero_si128();
#pragma omp for schedule(static)
            for (int hp = 0; hp < n_hp; ++hp) {
                const int h = hp / kParts;
                const int p = hp % kParts;
                const int64_t i0 = static_cast<int64_t>(p) * chunk_sz;
                const int64_t i1 = std::min<int64_t>(N, i0 + chunk_sz);
                if (i0 >= i1) continue;
                const float db = delta_bg[h];
                const float dc = delta_cov[h];
                if (db == 0.0f && (!need_cov_out || dc == 0.0f)) continue;
                float* out_h = out_sc + static_cast<int64_t>(h) * N;
                float* cov_h = need_cov_out ? (out_cov + static_cast<int64_t>(h) * N) : nullptr;
                const uint8_t* ex_h = g_is_exact.data() + static_cast<size_t>(h) * N;
                const __m512 v_db = _mm512_set1_ps(db);
                const __m512 v_dc = _mm512_set1_ps(dc);
                int64_t i = i0;
                for (; i + 16 <= i1; i += 16) {
                    __m128i ex16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ex_h + i));
                    __mmask16 non_ex = _mm_cmpeq_epi8_mask(ex16, v_zero);
                    if (non_ex == 0) continue;
                    __m512 v = _mm512_loadu_ps(out_h + i);
                    __mmask16 m_ok = _mm512_mask_cmp_ps_mask(non_ex, v, v_neg1k, _CMP_GT_OQ);
                    if (m_ok != 0) {
                        _mm512_storeu_ps(out_h + i, _mm512_mask_add_ps(v, m_ok, v, v_db));
                    }
                    if (cov_h && dc != 0.0f) {
                        __m512 vc = _mm512_loadu_ps(cov_h + i);
                        __mmask16 mc = _mm512_mask_cmp_ps_mask(non_ex, vc, v_neg1k, _CMP_GT_OQ);
                        if (mc != 0) {
                            _mm512_storeu_ps(cov_h + i, _mm512_mask_add_ps(vc, mc, vc, v_dc));
                        }
                    }
                }
                for (; i < i1; ++i) {
                    if (ex_h[i] == 0) {
                        if (out_h[i] > -1e3f) out_h[i] += db;
                        if (cov_h && dc != 0.0f && cov_h[i] > -1e3f) cov_h[i] += dc;
                    }
                }
            }
        }
    }
    const double t_end = omp_get_wtime();
    if (stage_ms_out) {
        stage_ms_out[0] = (t_cluster - t_start) * 1000.0;
        stage_ms_out[1] = (t_stage1 - t_cluster) * 1000.0;
        stage_ms_out[2] = (t_end - t_stage1) * 1000.0;
    }
    return 0;
}

int c3_selftest_10j(void) {
    // Verify BF16 prepare_tile_bf16 + dpbf16_ps vs scalar BF16 dot product (exact 0.0 error on random data)
    const int n_p = 19;
    const int R = 10;
    std::vector<int8_t> kp(n_p * kHeadDim);
    std::vector<uint16_t> kp_sc(n_p);
    std::vector<uint8_t> km4(n_p * 64);
    std::vector<uint16_t> km_sc(n_p * 2);
    std::vector<int32_t> pos(n_p * 2);
    std::vector<uint16_t> q_bf(R * kHeadDim);

    uint32_t seed = 0x2468ACE0u;
    auto rng = [&]() -> uint32_t { seed = seed * 1664525u + 1013904223u; return seed; };
    for (auto& x : kp) x = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (auto& s : kp_sc) s = f32_to_bf16_rne(0.01f + 0.05f * (rng() % 100) / 100.0f);
    for (auto& s : km_sc) s = f32_to_bf16_rne(0.005f + 0.02f * (rng() % 100) / 100.0f);
    for (auto& x : km4) x = static_cast<uint8_t>((((rng() % 15) + 1) << 4) | ((rng() % 15) + 1));
    for (int i = 0; i < n_p * 2; ++i) pos[i] = i;
    for (auto& q : q_bf) q = f32_to_bf16_rne((static_cast<int>(rng() % 2001) - 1000) / 500.0f);

    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_bf.data());
    for (int p0 = 0; p0 < n_p; p0 += kTilePairs) {
        j10::TilePackedBF16 tp;
        j10::prepare_tile_bf16(kp.data(), kp_sc.data(), km4.data(), km_sc.data(), pos.data(), p0, n_p, 1, 64, tp);
        __m512 s0[8], s1[8];
        j10::score_8rows_tile_bf16(tp, q32, 0, 1, s0, s1);
        for (int r = 0; r < 8; ++r) {
            float a0[16], a1[16];
            _mm512_storeu_ps(a0, s0[r]);
            _mm512_storeu_ps(a1, s1[r]);
            for (int lp = 0; lp < tp.valid_p; ++lp) {
                int p = p0 + lp;
                float sp = 0.0f, sm = 0.0f;
                float kps = bf16_to_f32(kp_sc[p]);
                for (int d = 0; d < kHeadDim; ++d) {
                    float qv = bf16_to_f32(q_bf[r * kHeadDim + d]);
                    float kpv = mimic_bf16_f32(static_cast<float>(kp[p * kHeadDim + d]) * kps);
                    uint8_t bk = km4[p * 64 + (d >> 1)];
                    int kn = (d & 1) == 0 ? (static_cast<int>((bk >> 4) & 0x0F) - 8) : (static_cast<int>(bk & 0x0F) - 8);
                    float kms = bf16_to_f32(km_sc[p * 2 + (d / 64)]);
                    float kmv = mimic_bf16_f32(static_cast<float>(kn) * kms);
                    sp += qv * kpv;
                    sm += qv * kmv;
                }
                float sp_b = mimic_bf16_f32(sp);
                float sm_b = mimic_bf16_f32(sm);
                float r0 = mimic_bf16_f32(mimic_bf16_f32(sp_b + sm_b) * kInvSqrt128);
                float r1 = mimic_bf16_f32(mimic_bf16_f32(sp_b - sm_b) * kInvSqrt128);
                if (std::fabs(a0[lp] - r0) > 1e-2f || std::fabs(a1[lp] - r1) > 1e-2f) return 201;
            }
        }
    }
    return 0;
}

} // extern "C"
