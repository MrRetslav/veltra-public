#include "iq_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "iq_tables.h"
#include "lb_common.h"
#include "dgprof.h"

namespace lb {

namespace {
inline uint16_t ld16(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return h; }
inline uint32_t ld32(const uint8_t* p) { uint32_t h; std::memcpy(&h, p, 4); return h; }
inline uint64_t ld64(const uint8_t* p) { uint64_t h; std::memcpy(&h, p, 8); return h; }

// pshufb controls of the IQ2_XS and IQ3_XXS scale vectors:
//   IQ2_XS (v[ib]): lane 0 = int16 (lo scale of ib) x8, lane 1 = int16 (hi scale of ib) x8, from bytes [lo0 hi0 lo1 hi1 ...]
//   IQ3_XXS (v3[ib]): both lanes = int16 (scale of ib) x8, from bytes [sc0 sc1 ... sc7 ...]
//   pack3: packs 4 dword scales per 128-bit lane into bytes 0..3
struct ScSel {
    alignas(32) uint8_t v[8][32];
    alignas(32) uint8_t v3[8][32];
    alignas(32) uint8_t pack3[32];
    ScSel() {
        for (int ib = 0; ib < 8; ib++) {
            for (int b = 0; b < 32; b++) {
                v[ib][b] = (b & 1) ? 0x80 : (uint8_t)(2 * ib + (b >= 16 ? 1 : 0));
                v3[ib][b] = (b & 1) ? 0x80 : (uint8_t)ib;
            }
        }
        for (int b = 0; b < 32; b++) {
            const int lb = b & 15;
            pack3[b] = lb < 4 ? (uint8_t)(4 * lb) : 0x80;
        }
    }
};
// pshufb controls expanding one sign byte per group into 8 bytes: sub-block ib (0..3 within a 128-bit lane) of
// IQ2_XS (after 0xD8 qword permute) and IQ3_XXS. Destination lane 0 = groups 0,1; lane 1 = groups 2,3.
struct SgnSel {
    alignas(32) uint8_t v3[4][32];
    alignas(32) uint8_t par[32], kmask[32], ones[32];
    SgnSel() {
        for (int ib = 0; ib < 4; ib++) {
            const int b3 = 4 * ib;
            for (int b = 0; b < 32; b++) {
                const int lane = b / 16, g = (b % 16) / 8;   // group within the lane
                v3[ib][b] = (uint8_t)(b3 + 2 * lane + g);
            }
        }
        for (int b = 0; b < 32; b++) {
            int i = b % 16, pr = 0;
            for (int k = 0; k < 4; k++) pr ^= (i >> k) & 1;
            par[b] = pr ? 0x80 : 0;
            kmask[b] = (uint8_t)(1u << (b % 8));
            ones[b] = 1;
        }
    }
};
const SgnSel g_sgn;
const ScSel g_scsel_s;
const uint8_t (*const g_scsel)[32] = g_scsel_s.v;

inline float kscale(int type) { return type == QK_IQ2XS ? 0.125f : type == QK_IQ3XXS ? 0.25f : 1.0f; }

// Integer part of one (row, superblock) against one int8 activation slice: sum_blocks ls * sum(w * a) (the ggml integer `bsum`); the caller multiplies by d * kscale.
int32_t sb_dot_scalar(int type, const uint8_t* p, const int8_t* a) {
    int32_t bsum = 0;
    if (type == QK_IQ2XS) {
        const uint8_t* sc = p + 66;
        for (int ib = 0; ib < 8; ib++) {
            int32_t s[2] = {0, 0};
            for (int l = 0; l < 4; l++) {
                const uint16_t e = ld16(p + 2 + 2 * (4 * ib + l));
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (e & 511));
                const uint8_t sg = ksigns_iq2xs[e >> 9];
                for (int j = 0; j < 8; j++) s[l / 2] += grid[j] * a[32 * ib + 8 * l + j] * ((sg & kmask_iq2xs[j]) ? -1 : 1);
            }
            bsum += s[0] * (2 * (sc[ib] & 15) + 1) + s[1] * (2 * (sc[ib] >> 4) + 1);
        }
    } else if (type == QK_IQ3XXS) {
        for (int ib = 0; ib < 8; ib++) {
            const uint32_t aux = ld32(p + 66 + 4 * ib);
            int32_t s = 0;
            for (int l = 0; l < 4; l++) {
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + p[2 + 8 * ib + 2 * l]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + p[2 + 8 * ib + 2 * l + 1]);
                const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                for (int j = 0; j < 4; j++) {
                    s += g1[j] * a[32 * ib + 8 * l + j] * ((sg & kmask_iq2xs[j]) ? -1 : 1);
                    s += g2[j] * a[32 * ib + 8 * l + 4 + j] * ((sg & kmask_iq2xs[j + 4]) ? -1 : 1);
                }
            }
            bsum += s * (int32_t)(2 * (aux >> 28) + 1);
        }
    } else {
        const uint16_t sh = ld16(p + 2);
        const uint8_t* sl = p + 4;
        const uint8_t* qs = p + 8;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((sl[ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            int32_t s = 0;
            for (int j = 0; j < 16; j++) {
                s += a[32 * ib + j] * kvalues_iq4nl[qs[16 * ib + j] & 15];
                s += a[32 * ib + 16 + j] * kvalues_iq4nl[qs[16 * ib + j] >> 4];
            }
            bsum += s * (ls - 32);
        }
    }
    return bsum;
}

void iq_scalar(const QkView& v, const int8_t* q, size_t qs, int E, float* yE, size_t yst, int g0, int g1, const float* ss) {
    const int SB = kQkSbBytes[v.type];
    const float ks = kscale(v.type);
    for (int g = g0; g < g1; g++)
        for (int r = 0; r < 4; r++)
            for (int e = 0; e < E; e++) {
                float acc = 0.f;
                for (int t = 0; t < v.nsb; t++) {
                    const uint8_t* p = v.w + (((size_t)g * v.nsb + t) * 4 + r) * SB;
                    const float d = f16_to_f32(ld16(p)) * ks * (ss ? ss[(size_t)e * v.nsb + t] : 1.f);
                    acc += (float)sb_dot_scalar(v.type, p, q + (size_t)e * qs + (size_t)t * 256) * d;
                }
                yE[(size_t)e * yst + (size_t)g * 4 + r] = acc;
            }
}

#if defined(__x86_64__) || defined(_M_X64)
#define IQ_AVX2 __attribute__((target("avx2,fma,f16c")))

IQ_AVX2 inline float hsum8(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}
IQ_AVX2 inline float f16s(const uint8_t* p) { return _cvtsh_ss(ld16(p)); }
// products of 32 weights (u8 magnitudes G with sign bytes S, or s8 weights) with the int8 activations a: 16 int16 pair sums
IQ_AVX2 inline __m256i dot_sgn(__m256i G, __m256i S, const int8_t* a) {
    return _mm256_maddubs_epi16(G, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)a), S));
}

// sign bytes (7-bit index | parity << 7) of 32 groups from bytes holding the 7-bit indices
IQ_AVX2 inline __m256i sign_bytes(__m256i idx) {
    const __m256i m15 = _mm256_set1_epi8(15), lut = _mm256_load_si256((const __m256i*)g_sgn.par);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(idx, 4), m15);
    return _mm256_or_si256(idx, _mm256_xor_si256(_mm256_shuffle_epi8(lut, _mm256_and_si256(idx, m15)), _mm256_shuffle_epi8(lut, hi)));
}
// +-1 bytes of the 4 groups of one sub-block from a lane-duplicated vector of sign bytes (register-pinned kmask & ones)
IQ_AVX2 inline __m256i sign_mask_reg(__m256i src, const uint8_t* ctrl, __m256i km, __m256i ones) {
    const __m256i x = _mm256_shuffle_epi8(src, _mm256_load_si256((const __m256i*)ctrl));
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(x, km), km), ones);
}
// Grid loaders for IQ2_XS and IQ3_XXS (pure INT grid loader for iq_wst; vmovhpd fast path for decode)
IQ_AVX2 inline __m256i load_iq2xs_grid_hpd(const uint8_t* q8) {
    const uint64_t w = ld64(q8);
    __m128i g0 = _mm_loadl_epi64((const __m128i*)&iq2xs_grid[w & 511]);
    __m128i g1 = _mm_loadl_epi64((const __m128i*)&iq2xs_grid[(w >> 32) & 511]);
    g0 = _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(g0), (const double*)&iq2xs_grid[(w >> 16) & 511]));
    g1 = _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(g1), (const double*)&iq2xs_grid[(w >> 48) & 511]));
    return _mm256_set_m128i(g1, g0);
}
IQ_AVX2 inline __m256i load_iq2xs_grid(const uint8_t* q8) {
    const uint64_t w = ld64(q8);
    __m128i g0 = _mm_loadl_epi64((const __m128i*)&iq2xs_grid[w & 511]);
    g0 = _mm_insert_epi64(g0, (long long)iq2xs_grid[(w >> 16) & 511], 1);
    __m128i g1 = _mm_loadl_epi64((const __m128i*)&iq2xs_grid[(w >> 32) & 511]);
    g1 = _mm_insert_epi64(g1, (long long)iq2xs_grid[(w >> 48) & 511], 1);
    return _mm256_set_m128i(g1, g0);
}
IQ_AVX2 inline __m128i load4_iq3(uint32_t u) {
    const __m128i a0 = _mm_cvtsi32_si128((int)iq3xxs_grid[u & 255u]);
    const __m128i a1 = _mm_cvtsi32_si128((int)iq3xxs_grid[(u >> 8) & 255u]);
    const __m128i a2 = _mm_cvtsi32_si128((int)iq3xxs_grid[(u >> 16) & 255u]);
    const __m128i a3 = _mm_cvtsi32_si128((int)iq3xxs_grid[u >> 24]);
    return _mm_unpacklo_epi64(_mm_unpacklo_epi32(a0, a1), _mm_unpacklo_epi32(a2, a3));
}
IQ_AVX2 inline __m256i load_iq3xxs_grid(const uint8_t* q8) {
    const uint64_t w = ld64(q8);
    return _mm256_set_m128i(load4_iq3((uint32_t)(w >> 32)), load4_iq3((uint32_t)w));
}
// Decode-kernel variants (compile-time VELTRA_IQ3_IDX, default 0 = original): fewer scalar index-extraction instructions per 32 weights.
//   1 = low 4 indices from one 32-bit register (shifts), high 4 indices as byte loads;  2 = all 8 indices as byte loads (movzx r32, byte [p+k]).
IQ_AVX2 inline __m128i load4_iq3_b(const uint8_t* q) {
    const __m128i a0 = _mm_cvtsi32_si128((int)iq3xxs_grid[q[0]]);
    const __m128i a1 = _mm_cvtsi32_si128((int)iq3xxs_grid[q[1]]);
    const __m128i a2 = _mm_cvtsi32_si128((int)iq3xxs_grid[q[2]]);
    const __m128i a3 = _mm_cvtsi32_si128((int)iq3xxs_grid[q[3]]);
    return _mm_unpacklo_epi64(_mm_unpacklo_epi32(a0, a1), _mm_unpacklo_epi32(a2, a3));
}
IQ_AVX2 inline __m256i load_iq3xxs_grid_dec(const uint8_t* q8) {
#if defined(IQ3_IDX) && IQ3_IDX == 1
    return _mm256_set_m128i(load4_iq3_b(q8 + 4), load4_iq3(ld32(q8)));
#elif defined(IQ3_IDX) && IQ3_IDX == 2
    return _mm256_set_m128i(load4_iq3_b(q8 + 4), load4_iq3_b(q8));
#else
    return load_iq3xxs_grid(q8);
#endif
}

template <int TYPE, int TG>
IQ_AVX2 static void iq_group(const uint8_t* wg, int nsb, const int8_t* const* ap, const float* const* sp, __m256 (*acc)[4]) {
    constexpr int SB = kQkSbBytes[TYPE];
    constexpr float KS = TYPE == QK_IQ2XS ? 0.125f : TYPE == QK_IQ3XXS ? 0.25f : 1.0f;
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i km = _mm256_load_si256((const __m256i*)g_sgn.kmask);
    const __m256i ones = _mm256_load_si256((const __m256i*)g_sgn.ones);
    for (int t = 0; t < nsb; t++) {
        const uint8_t* gp = wg + (size_t)t * 4 * SB;
        for (int r = 0; r < 4; r++) {
            const uint8_t* p = gp + r * SB;
            __m256i is[TG];
            for (int k = 0; k < TG; k++) is[k] = _mm256_setzero_si256();
            if constexpr (TYPE == QK_IQ2XS) {
                const int8_t* ak[TG];
                for (int k = 0; k < TG; k++) { ak[k] = ap[k] + (size_t)t * 256; asm volatile("" : "+r"(ak[k])); }
                const __m128i s8 = _mm_loadl_epi64((const __m128i*)(p + 66));
                const __m128i lo4 = _mm_and_si128(s8, _mm256_castsi256_si128(m15)), hi4 = _mm_and_si128(_mm_srli_epi16(s8, 4), _mm256_castsi256_si128(m15));
                const __m128i one = _mm_set1_epi8(1);
                const __m128i sx = _mm_unpacklo_epi8(_mm_add_epi8(_mm_add_epi8(lo4, lo4), one), _mm_add_epi8(_mm_add_epi8(hi4, hi4), one));
                const __m256i sxx = _mm256_broadcastsi128_si256(sx);
                const __m256i qa = _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(p + 2)), 9), qb = _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(p + 34)), 9);
                const __m256i sg = _mm256_permute4x64_epi64(sign_bytes(_mm256_packus_epi16(qa, qb)), 0xD8);
                const __m256i sp0 = _mm256_permute2x128_si256(sg, sg, 0x00), sp1 = _mm256_permute2x128_si256(sg, sg, 0x11);
#pragma GCC unroll 8
                for (int ib = 0; ib < 8; ib++) {
                    const __m256i G = load_iq2xs_grid_hpd(p + 2 + 8 * ib);
                    const __m256i S = sign_mask_reg((ib >> 2) ? sp1 : sp0, g_sgn.v3[ib & 3], km, ones);
                    const __m256i sv = _mm256_shuffle_epi8(sxx, _mm256_load_si256((const __m256i*)g_scsel[ib]));
                    for (int k = 0; k < TG; k++) {
                        is[k] = _mm256_add_epi32(is[k], _mm256_madd_epi16(dot_sgn(G, S, ak[k] + 32 * ib), sv));
                        if (ib & 1) asm volatile("" : "+x"(is[k]));
                    }
                }
            } else if constexpr (TYPE == QK_IQ3XXS) {
                const int8_t* ak[TG];
                for (int k = 0; k < TG; k++) { ak[k] = ap[k] + (size_t)t * 256; asm volatile("" : "+r"(ak[k])); }
                // 7-bit sign indices and vectorized 4-bit scales of all 8 sub-blocks
                const __m256i D = _mm256_loadu_si256((const __m256i*)(p + 66));
                const __m256i X = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(D, _mm256_set1_epi32(0x7f)), _mm256_and_si256(_mm256_slli_epi32(D, 1), _mm256_set1_epi32(0x7f00))),
                                                  _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(D, 2), _mm256_set1_epi32(0x7f0000)), _mm256_and_si256(_mm256_slli_epi32(D, 3), _mm256_set1_epi32(0x7f000000))));
                const __m256i sg = sign_bytes(X);
                const __m256i sp0 = _mm256_permute2x128_si256(sg, sg, 0x00), sp1 = _mm256_permute2x128_si256(sg, sg, 0x11);
                const __m256i sc32 = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(D, 28), 1), _mm256_set1_epi32(1));
                const __m256i sc_lo = _mm256_shuffle_epi8(sc32, _mm256_load_si256((const __m256i*)g_scsel_s.pack3));
                const __m128i sc8 = _mm_unpacklo_epi32(_mm256_castsi256_si128(sc_lo), _mm256_extracti128_si256(sc_lo, 1));
                const __m256i scxx = _mm256_broadcastsi128_si256(sc8);
#pragma GCC unroll 8
                for (int ib = 0; ib < 8; ib++) {
                    const __m256i G = load_iq3xxs_grid_dec(p + 2 + 8 * ib);
                    const __m256i S = sign_mask_reg((ib >> 2) ? sp1 : sp0, g_sgn.v3[ib & 3], km, ones);
                    const __m256i sv = _mm256_shuffle_epi8(scxx, _mm256_load_si256((const __m256i*)g_scsel_s.v3[ib]));
                    for (int k = 0; k < TG; k++) {
                        is[k] = _mm256_add_epi32(is[k], _mm256_madd_epi16(dot_sgn(G, S, ak[k] + 32 * ib), sv));
                        if (ib & 1) asm volatile("" : "+x"(is[k]));
                    }
                }
            } else {
                const uint16_t sh = ld16(p + 2);
                const uint8_t* sl = p + 4;
                for (int ib = 0; ib < 8; ib++) {
                    const __m128i vq = _mm_loadu_si128((const __m128i*)(p + 8 + 16 * ib));
                    const __m128i lo = _mm_and_si128(vq, _mm256_castsi256_si128(m15)), hi = _mm_and_si128(_mm_srli_epi16(vq, 4), _mm256_castsi256_si128(m15));
                    const __m256i W = _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi, lo));   // s8 weights, in order
                    const __m256i Wa = _mm256_abs_epi8(W);
                    const int ls = ((sl[ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                    const __m256i sv = _mm256_set1_epi16((short)(ls - 32));
                    for (int k = 0; k < TG; k++) is[k] = _mm256_add_epi32(is[k], _mm256_madd_epi16(dot_sgn(Wa, W, ap[k] + (size_t)t * 256 + 32 * ib), sv));
                }
            }
            const float d = f16s(p) * KS;
            for (int k = 0; k < TG; k++) {
                const __m256 dv = _mm256_set1_ps(sp ? d * sp[k][t] : d);
                acc[k][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is[k]), dv, acc[k][r]);
            }
        }
    }
}

template <int TYPE, int TG>
IQ_AVX2 static void iq_pass(const QkView& v, const int8_t* q, size_t qs, int e0, float* yE, size_t yst, int g0, int g1, const float* ss) {
    const int8_t* ap[TG];
    const float* sp[TG];
    for (int k = 0; k < TG; k++) { ap[k] = q + (size_t)(e0 + k) * qs; sp[k] = ss ? ss + (size_t)(e0 + k) * v.nsb : nullptr; }
    constexpr int SB = kQkSbBytes[TYPE];
    for (int g = g0; g < g1; g++) {
        __m256 acc[TG][4];
        for (int k = 0; k < TG; k++) for (int r = 0; r < 4; r++) acc[k][r] = _mm256_setzero_ps();
        iq_group<TYPE, TG>(v.w + (size_t)g * v.nsb * 4 * SB, v.nsb, ap, ss ? sp : nullptr, acc);
        for (int k = 0; k < TG; k++) for (int r = 0; r < 4; r++) yE[(size_t)(e0 + k) * yst + (size_t)g * 4 + r] = hsum8(acc[k][r]);
    }
}

template <int TYPE>
IQ_AVX2 static void iq_type(const QkView& v, const int8_t* q, size_t qs, int E, float* yE, size_t yst, int g0, int g1, const float* ss) {
    for (int e0 = 0; e0 < E;) {
        const int tg = std::min(8, E - e0);
        if (dgs().on) { const int dgtg = std::min(4, tg); __atomic_fetch_add(&dgs().iq_calls[(TYPE >= 3 ? TYPE - 3 : 0)][dgtg], 1L, __ATOMIC_RELAXED); __atomic_fetch_add(&dgs().iq_rows[(TYPE >= 3 ? TYPE - 3 : 0)][dgtg], (long)(g1 - g0) * 4, __ATOMIC_RELAXED); }
        switch (tg) {
            case 1: iq_pass<TYPE, 1>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            case 2: iq_pass<TYPE, 2>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            case 3: iq_pass<TYPE, 3>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            case 4: iq_pass<TYPE, 4>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            case 5: iq_pass<TYPE, 5>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            case 6: iq_pass<TYPE, 6>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            case 7: iq_pass<TYPE, 7>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
            default: iq_pass<TYPE, 8>(v, q, qs, e0, yE, yst, g0, g1, ss); break;
        }
        e0 += tg;
    }
}

// ---------------------------------------------------------------------------------------------------- weight-stationary prefill kernel (exp_42)
// Activations are stored BIASED (q ^ 0x80 = q + 128 as u8, see iq_bias_i8) so that the sign can be applied to the WEIGHTS once per (row, superblock) instead of to
// the activations of every token: sum((a + 128) * W) = sum(a * W) + 128 * sum(W). The correction 128 * sum(W) is exact integer arithmetic taken lane by lane (same
// lanes as the old kernel's int32 accumulator), so the result is bit-identical to iq_gemm: no int16 saturation is possible (IQ2_XS grid <= 43, IQ3_XXS grid <= 62:
// 2 * 255 * 62 = 31620 < 32767). One decode serves every slot of a panel (up to 32), token blocks of KB slots share each W / scale load.
constexpr int kIqPanel = 64;

template <int TYPE>
IQ_AVX2 static inline void iq_wst_decode(const uint8_t* p, __m256i* W, __m256i* SV, __m256i& Csh) {
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i km = _mm256_load_si256((const __m256i*)g_sgn.kmask);
    const __m256i s1 = _mm256_load_si256((const __m256i*)g_sgn.ones);
    __m256i C = _mm256_setzero_si256();
    if constexpr (TYPE == QK_IQ2XS) {
        const __m256i m15 = _mm256_set1_epi8(15);
        const __m128i s8 = _mm_loadl_epi64((const __m128i*)(p + 66));
        const __m128i lo4 = _mm_and_si128(s8, _mm256_castsi256_si128(m15)), hi4 = _mm_and_si128(_mm_srli_epi16(s8, 4), _mm256_castsi256_si128(m15));
        const __m128i one = _mm_set1_epi8(1);
        const __m128i sx = _mm_unpacklo_epi8(_mm_add_epi8(_mm_add_epi8(lo4, lo4), one), _mm_add_epi8(_mm_add_epi8(hi4, hi4), one));
        const __m256i sxx = _mm256_broadcastsi128_si256(sx);
        const __m256i qa = _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(p + 2)), 9), qb = _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)(p + 34)), 9);
        const __m256i sg = _mm256_permute4x64_epi64(sign_bytes(_mm256_packus_epi16(qa, qb)), 0xD8);
        const __m256i sp0 = _mm256_permute2x128_si256(sg, sg, 0x00), sp1 = _mm256_permute2x128_si256(sg, sg, 0x11);
#pragma GCC unroll 8
        for (int ib = 0; ib < 8; ib++) {
            const __m256i G = load_iq2xs_grid(p + 2 + 8 * ib);
            const __m256i S = sign_mask_reg((ib >> 2) ? sp1 : sp0, g_sgn.v3[ib & 3], km, s1);
            const __m256i sv = _mm256_shuffle_epi8(sxx, _mm256_load_si256((const __m256i*)g_scsel[ib]));
            const __m256i Wv = _mm256_sign_epi8(G, S);
            W[ib] = Wv; SV[ib] = sv;
            C = _mm256_add_epi32(C, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, Wv), sv));
        }
    } else {
        const __m256i D = _mm256_loadu_si256((const __m256i*)(p + 66));
        const __m256i X = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(D, _mm256_set1_epi32(0x7f)), _mm256_and_si256(_mm256_slli_epi32(D, 1), _mm256_set1_epi32(0x7f00))),
                                          _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(D, 2), _mm256_set1_epi32(0x7f0000)), _mm256_and_si256(_mm256_slli_epi32(D, 3), _mm256_set1_epi32(0x7f000000))));
        const __m256i sg = sign_bytes(X);
        const __m256i sq0 = _mm256_permute2x128_si256(sg, sg, 0x00), sq1 = _mm256_permute2x128_si256(sg, sg, 0x11);
        const __m256i sc32 = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(D, 28), 1), _mm256_set1_epi32(1));
        const __m256i sc_lo = _mm256_shuffle_epi8(sc32, _mm256_load_si256((const __m256i*)g_scsel_s.pack3));
        const __m128i sc8 = _mm_unpacklo_epi32(_mm256_castsi256_si128(sc_lo), _mm256_extracti128_si256(sc_lo, 1));
        const __m256i scxx = _mm256_broadcastsi128_si256(sc8);
#pragma GCC unroll 8
        for (int ib = 0; ib < 8; ib++) {
            const __m256i G = load_iq3xxs_grid(p + 2 + 8 * ib);
            const __m256i S = sign_mask_reg((ib >> 2) ? sq1 : sq0, g_sgn.v3[ib & 3], km, s1);
            const __m256i sv = _mm256_shuffle_epi8(scxx, _mm256_load_si256((const __m256i*)g_scsel_s.v3[ib]));
            const __m256i Wv = _mm256_sign_epi8(G, S);
            W[ib] = Wv; SV[ib] = sv;
            C = _mm256_add_epi32(C, _mm256_madd_epi16(_mm256_maddubs_epi16(ones, Wv), sv));
        }
    }
    Csh = _mm256_slli_epi32(C, 7);
}

template <int KB>
IQ_AVX2 static inline void iq_wst_tokens(const __m256i* W, const __m256i* SV, const __m256i Csh, const int8_t* const* ap, const float* const* sp, int t, __m256* acc, float d) {
    __m256i is[KB];
    for (int k = 0; k < KB; k++) is[k] = _mm256_setzero_si256();
#pragma GCC unroll 8
    for (int ib = 0; ib < 8; ib++) {
        const __m256i w = W[ib], sv = SV[ib];
        for (int k = 0; k < KB; k++) {
            is[k] = _mm256_add_epi32(is[k], _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(ap[k] + 32 * ib)), w), sv));
            asm volatile("" : "+x"(is[k]));   // keep the accumulators in registers (without this GCC re-associates the sums and spills 64 partial products per block)
        }
    }
    for (int k = 0; k < KB; k++) {
        const __m256 dv = _mm256_set1_ps(d * sp[k][t]);
        acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(is[k], Csh)), dv, acc[k]);
    }
}

// Slot e (0 <= e < E) reads activation row r = tok ? tok[e] : e: superblock t of that row sits at q + r * row_stride + t * sb_stride, its scale at ss[r * nsb + t].
// Panel layout (iq_pack_panel): row_stride 256, sb_stride E * 256, tok null.  Token-shared layout (iq_gemm_bt): row_stride >= n (+ padding against L1 set conflicts), sb_stride 256.
template <int TYPE>
IQ_AVX2 static void iq_wst_type(const QkView& v, const int8_t* q, size_t row_stride, size_t sb_stride, const int* tok, int E, float* yE, size_t yst, int g0, int g1, const float* ss) {
    constexpr int SB = kQkSbBytes[TYPE];
    constexpr float KS = TYPE == QK_IQ2XS ? 0.125f : 0.25f;
    alignas(32) __m256i W[8], SV[8];
    alignas(32) __m256 accf[kIqPanel][4];
    for (int e0 = 0; e0 < E; e0 += kIqPanel) {
        const int ne = std::min(kIqPanel, E - e0);
        const float* sp[kIqPanel];
        for (int k = 0; k < ne; k++) sp[k] = ss + (size_t)(tok ? tok[e0 + k] : e0 + k) * v.nsb;
        for (int g = g0; g < g1; g++) {
            for (int k = 0; k < ne; k++) for (int r = 0; r < 4; r++) accf[k][r] = _mm256_setzero_ps();
            for (int t = 0; t < v.nsb; t++) {
                const uint8_t* gp = v.w + ((size_t)g * v.nsb + t) * 4 * SB;
                for (int r = 0; r < 4; r++) {
                    const uint8_t* p = gp + r * SB;
                    __m256i Csh;
                    iq_wst_decode<TYPE>(p, W, SV, Csh);
                    const float d = f16s(p) * KS;
                    int k0 = 0;
                    const int8_t* ap[8];
                    const int8_t* qt = q + (size_t)t * sb_stride;
                    for (; k0 + 8 <= ne; k0 += 8) {
                        for (int k = 0; k < 8; k++) ap[k] = qt + (size_t)(tok ? tok[e0 + k0 + k] : e0 + k0 + k) * row_stride;
                        __m256 a8[8];
                        for (int k = 0; k < 8; k++) a8[k] = accf[k0 + k][r];
                        iq_wst_tokens<8>(W, SV, Csh, ap, sp + k0, t, a8, d);
                        for (int k = 0; k < 8; k++) accf[k0 + k][r] = a8[k];
                    }
                    const int rem = ne - k0;
                    if (rem > 0) {
                        for (int k = 0; k < rem; k++) ap[k] = qt + (size_t)(tok ? tok[e0 + k0 + k] : e0 + k0 + k) * row_stride;
                        __m256 a8[8];
                        for (int k = 0; k < rem; k++) a8[k] = accf[k0 + k][r];
                        switch (rem) {
                            case 1: iq_wst_tokens<1>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                            case 2: iq_wst_tokens<2>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                            case 3: iq_wst_tokens<3>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                            case 4: iq_wst_tokens<4>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                            case 5: iq_wst_tokens<5>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                            case 6: iq_wst_tokens<6>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                            default: iq_wst_tokens<7>(W, SV, Csh, ap, sp + k0, t, a8, d); break;
                        }
                        for (int k = 0; k < rem; k++) accf[k0 + k][r] = a8[k];
                    }
                }
            }
            for (int k = 0; k < ne; k++) for (int r = 0; r < 4; r++) yE[(size_t)(e0 + k) * yst + (size_t)g * 4 + r] = hsum8(accf[k][r]);
        }
    }
}

IQ_AVX2 static void iq_bias_avx2(int8_t* q, size_t n) {
    const __m256i x = _mm256_set1_epi8((char)0x80);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) _mm256_storeu_si256((__m256i*)(q + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(q + i)), x));
    for (; i < n; i++) q[i] = (int8_t)(q[i] ^ 0x80);
}
#endif
}  // namespace

void iq_gemm(Isa isa, const QkView& v, const int8_t* q, size_t qs, int E, float* yE, size_t yst, int g0, int g1, const float* ss) {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == Isa::Avx2 || isa == Isa::Avx512) {
        switch (v.type) {
            case QK_IQ2XS: iq_type<QK_IQ2XS>(v, q, qs, E, yE, yst, g0, g1, ss); return;
            case QK_IQ3XXS: iq_type<QK_IQ3XXS>(v, q, qs, E, yE, yst, g0, g1, ss); return;
            default: iq_type<QK_IQ4XS>(v, q, qs, E, yE, yst, g0, g1, ss); return;
        }
    }
#endif
    iq_scalar(v, q, qs, E, yE, yst, g0, g1, ss);
}

bool iq_bias_ok(int type) { return type == QK_IQ2XS || type == QK_IQ3XXS; }

void iq_pack_panel(const int8_t* q, size_t qs, int E, int nsb, int8_t* out) {
    for (int e = 0; e < E; e++) for (int t = 0; t < nsb; t++) for (int i = 0; i < 256; i++) out[((size_t)t * E + e) * 256 + i] = (int8_t)(q[(size_t)e * qs + (size_t)t * 256 + i] ^ 0x80);
}

void iq_bias_i8(int8_t* q, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    iq_bias_avx2(q, n);
#else
    for (size_t i = 0; i < n; i++) q[i] = (int8_t)(q[i] ^ 0x80);
#endif
}

void iq_gemm_bt(Isa isa, const QkView& v, const int8_t* q, size_t row_stride, const int* tok, int E, float* yE, size_t yst, int g0, int g1, const float* ss) {
#if defined(__x86_64__) || defined(_M_X64)
    if ((isa == Isa::Avx2 || isa == Isa::Avx512) && ss && tok && iq_bias_ok(v.type)) {
        if (v.type == QK_IQ2XS) iq_wst_type<QK_IQ2XS>(v, q, row_stride, 256, tok, E, yE, yst, g0, g1, ss);
        else iq_wst_type<QK_IQ3XXS>(v, q, row_stride, 256, tok, E, yE, yst, g0, g1, ss);
        return;
    }
#endif
    // portable fallback: gather + unbias the referenced rows into a slot-major copy, run the reference path
    const size_t n = (size_t)v.nsb * 256;
    std::vector<int8_t> tmp((size_t)E * n);
    std::vector<float> sst((size_t)E * v.nsb);
    for (int e = 0; e < E; e++) {
        for (size_t i = 0; i < n; i++) tmp[(size_t)e * n + i] = (int8_t)(q[(size_t)tok[e] * row_stride + i] ^ 0x80);
        for (int t = 0; t < v.nsb; t++) sst[(size_t)e * v.nsb + t] = ss[(size_t)tok[e] * v.nsb + t];
    }
    iq_gemm(isa, v, tmp.data(), n, E, yE, yst, g0, g1, sst.data());
}

void iq_gemm_b(Isa isa, const QkView& v, const int8_t* qb, size_t qs, int E, float* yE, size_t yst, int g0, int g1, const float* ss) {
#if defined(__x86_64__) || defined(_M_X64)
    if ((isa == Isa::Avx2 || isa == Isa::Avx512) && ss && iq_bias_ok(v.type)) {
        if (v.type == QK_IQ2XS) iq_wst_type<QK_IQ2XS>(v, qb, 256, (size_t)E * 256, nullptr, E, yE, yst, g0, g1, ss);
        else iq_wst_type<QK_IQ3XXS>(v, qb, 256, (size_t)E * 256, nullptr, E, yE, yst, g0, g1, ss);
        return;
    }
#endif
    // portable fallback: undo the bias / panel layout into a temporary slot-major copy and run the reference path
    const size_t n = (size_t)v.nsb * 256;
    std::vector<int8_t> tmp((size_t)E * n);
    for (int e = 0; e < E; e++) for (int t = 0; t < v.nsb; t++) for (int i = 0; i < 256; i++) tmp[(size_t)e * n + (size_t)t * 256 + i] = (int8_t)(qb[((size_t)t * E + e) * 256 + i] ^ 0x80);
    iq_gemm(isa, v, tmp.data(), n, E, yE, yst, g0, g1, ss);
}

void iq_dequant_row_sb(int type, const uint8_t* p, float* y) {
    const float d = f16_to_f32(ld16(p));
    if (type == QK_IQ2XS) {
        for (int ib = 0; ib < 8; ib++) {
            const float db[2] = {d * (0.5f + (p[66 + ib] & 15)) * 0.25f, d * (0.5f + (p[66 + ib] >> 4)) * 0.25f};
            for (int l = 0; l < 4; l++) {
                const uint16_t e = ld16(p + 2 + 2 * (4 * ib + l));
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (e & 511));
                const uint8_t sg = ksigns_iq2xs[e >> 9];
                for (int j = 0; j < 8; j++) *y++ = db[l / 2] * grid[j] * ((sg & kmask_iq2xs[j]) ? -1.f : 1.f);
            }
        }
    } else if (type == QK_IQ3XXS) {
        for (int ib = 0; ib < 8; ib++) {
            const uint32_t aux = ld32(p + 66 + 4 * ib);
            const float db = d * (0.5f + (aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + p[2 + 8 * ib + 2 * l]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + p[2 + 8 * ib + 2 * l + 1]);
                for (int j = 0; j < 4; j++) {
                    y[j] = db * g1[j] * ((sg & kmask_iq2xs[j]) ? -1.f : 1.f);
                    y[j + 4] = db * g2[j] * ((sg & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    } else {
        const uint16_t sh = ld16(p + 2);
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((p[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; j++) {
                y[j] = dl * kvalues_iq4nl[p[8 + 16 * ib + j] & 15];
                y[j + 16] = dl * kvalues_iq4nl[p[8 + 16 * ib + j] >> 4];
            }
            y += 32;
        }
    }
}

int run_iq_selftest(std::string& report) {
    std::mt19937_64 rng(4242);
    int checks = 0, failures = 0;
    char buf[256];
    const Isa isas[] = {Isa::Scalar, Isa::Avx2};
    const int shapes[][3] = {{16, 3, 7}, {8, 8, 1}, {32, 2, 2}, {12, 4, 9}, {64, 1, 5}, {16, 2, 40}, {8, 8, 33}};   // rows, superblocks, slots
    double max_abs_diff = 0.0, max_rmse = 0.0;
    for (int type : {QK_IQ2XS, QK_IQ3XXS, QK_IQ4XS}) for (const auto& shp : shapes) {
        const int SB = kQkSbBytes[type], rows = shp[0], nsb = shp[1], n = nsb * 256, ng = rows / 4;
        std::vector<uint8_t> w((size_t)rows * nsb * SB);
        for (auto& b : w) b = (uint8_t)rng();
        for (size_t i = 0; i < w.size(); i += SB) {   // sane scale d (f16 ~ 0.01..0.1)
            const uint16_t h = f32_to_f16(0.01f + 0.05f * (float)(rng() % 1000) / 1000.f);
            std::memcpy(&w[i], &h, 2);
        }
        const int E = shp[2];
        std::vector<int8_t> q((size_t)E * n);
        for (auto& x : q) x = (int8_t)((int)(rng() % 255) - 127);
        std::vector<float> ss((size_t)E * nsb);
        for (auto& x : ss) x = 0.5f + (float)(rng() % 100) / 100.f;
        QkView v; v.type = type; v.rows = rows; v.nsb = nsb; v.w = w.data();
        // double reference from the dequantised weights
        std::vector<double> ref((size_t)E * rows), refs((size_t)E * rows);
        std::vector<float> dq(256);
        for (int g = 0; g < ng; g++) for (int r = 0; r < 4; r++) for (int e = 0; e < E; e++) {
            double a = 0, as = 0;
            for (int t = 0; t < nsb; t++) {
                iq_dequant_row_sb(type, w.data() + (((size_t)g * nsb + t) * 4 + r) * SB, dq.data());
                double s = 0;
                for (int i = 0; i < 256; i++) s += (double)dq[i] * q[(size_t)e * n + t * 256 + i];
                a += s; as += s * ss[(size_t)e * nsb + t];
            }
            ref[(size_t)e * rows + g * 4 + r] = a; refs[(size_t)e * rows + g * 4 + r] = as;
        }
        for (Isa isa : isas) {
            if (!isa_available(isa)) continue;
            for (int use_ss = 0; use_ss < 2; use_ss++) {
                std::vector<float> y((size_t)E * rows, -1.f), y1((size_t)E * rows, -2.f);
                iq_gemm(isa, v, q.data(), (size_t)n, E, y.data(), (size_t)rows, 0, ng, use_ss ? ss.data() : nullptr);
                const auto& rr = use_ss ? refs : ref;
                bool ok = true;
                double nr = 0, se = 0, ma = 0;
                for (size_t i = 0; i < rr.size(); i++) {
                    nr += rr[i] * rr[i];
                    const double df = std::fabs((double)y[i] - rr[i]);
                    se += df * df;
                    if (df > ma) ma = df;
                }
                nr = std::sqrt(nr / rr.size());
                const double rmse = std::sqrt(se / rr.size());
                if (ma > max_abs_diff) max_abs_diff = ma;
                if (rmse > max_rmse) max_rmse = rmse;
                for (size_t i = 0; i < y.size() && ok; i++) ok = std::fabs(y[i] - rr[i]) <= 2e-4 * nr + 1e-3;
                // slot independence: every slot alone == the batched result bit for bit
                bool same = true;
                for (int e = 0; e < E && same; e++) {
                    std::vector<float> ye((size_t)rows);
                    iq_gemm(isa, v, q.data() + (size_t)e * n, (size_t)n, 1, ye.data(), (size_t)rows, 0, ng, use_ss ? ss.data() + (size_t)e * nsb : nullptr);
                    same = std::memcmp(ye.data(), &y[(size_t)e * rows], (size_t)rows * 4) == 0;
                }
                checks += 2;
                if (use_ss && iq_bias_ok(type)) {   // biased-activation weight-stationary prefill kernel: bit-identical to iq_gemm
                    std::vector<int8_t> qbv((size_t)E * n);
                    iq_pack_panel(q.data(), (size_t)n, E, nsb, qbv.data());
                    std::vector<float> yb((size_t)E * rows, -3.f);
                    iq_gemm_b(isa, v, qbv.data(), (size_t)n, E, yb.data(), (size_t)rows, 0, ng, ss.data());
                    checks++;
                    if (std::memcmp(yb.data(), y.data(), y.size() * 4) != 0) { failures++; std::snprintf(buf, sizeof buf, "FAIL iq type %d %s biased wst kernel != iq_gemm\n", type, isa_name(isa)); report += buf; }
                }
                if (use_ss && iq_bias_ok(type)) {   // token-shared layout (padded rows, arbitrary slot -> row map): bit-identical to iq_gemm
                    const int R = E + 3;
                    const size_t rstride = (size_t)n + 64;
                    std::vector<int8_t> trow((size_t)R * rstride, 0);
                    std::vector<float> tss((size_t)R * nsb, 0.f);
                    std::vector<int> tk(E);
                    for (int e = 0; e < E; e++) {
                        tk[e] = E + 2 - e;
                        for (size_t i = 0; i < (size_t)n; i++) trow[(size_t)tk[e] * rstride + i] = (int8_t)(q[(size_t)e * n + i] ^ 0x80);
                        for (int t = 0; t < nsb; t++) tss[(size_t)tk[e] * nsb + t] = ss[(size_t)e * nsb + t];
                    }
                    std::vector<float> yt((size_t)E * rows, -4.f);
                    iq_gemm_bt(isa, v, trow.data(), rstride, tk.data(), E, yt.data(), (size_t)rows, 0, ng, tss.data());
                    checks++;
                    if (std::memcmp(yt.data(), y.data(), y.size() * 4) != 0) { failures++; std::snprintf(buf, sizeof buf, "FAIL iq type %d %s token-shared wst kernel != iq_gemm\n", type, isa_name(isa)); report += buf; }
                }
                if (!ok) { failures++; std::snprintf(buf, sizeof buf, "FAIL iq type %d %s ss=%d vs double reference\n", type, isa_name(isa), use_ss); report += buf; }
                if (!same) { failures++; std::snprintf(buf, sizeof buf, "FAIL iq type %d %s ss=%d slot independence\n", type, isa_name(isa), use_ss); report += buf; }
            }
        }
    }
    std::snprintf(buf, sizeof buf, "iq selftest (IQ2_XS/IQ3_XXS/IQ4_XS, scalar+avx2): %d checks, %d failures (max_abs_diff=%.3e, rmse=%.3e vs double ref)\n", checks, failures, max_abs_diff, max_rmse);
    report += buf;
    return failures;
}

}  // namespace lb
