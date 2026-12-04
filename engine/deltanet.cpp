#include "deltanet.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "ops.h"

namespace lb {

#if defined(__x86_64__) || defined(_M_X64)
// dv % 32 == 0. Columns in chunks of 32 (4 ymm accumulators); rows sequential, so the order of every sum is fixed.
__attribute__((target("avx2,fma")))
static void step_avx2(int dk, int dv, const float* Sin, float* Sout, const float* q, const float* k, const float* v, float a, float beta, float* delta, float* o, bool nt, int jc0 = 0, int jc1 = -1) {
    const __m256 va = _mm256_set1_ps(a), vb = _mm256_set1_ps(beta);
    if (jc1 < 0) jc1 = dv;
    for (int jc = jc0; jc < jc1; jc += 32) {
        __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
        const float* s = Sin + jc;
        for (int i = 0; i < dk; i++, s += dv) {
            const __m256 kb = _mm256_set1_ps(k[i]);
            c0 = _mm256_fmadd_ps(_mm256_loadu_ps(s), kb, c0);
            c1 = _mm256_fmadd_ps(_mm256_loadu_ps(s + 8), kb, c1);
            c2 = _mm256_fmadd_ps(_mm256_loadu_ps(s + 16), kb, c2);
            c3 = _mm256_fmadd_ps(_mm256_loadu_ps(s + 24), kb, c3);
        }
        const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + jc), _mm256_mul_ps(va, c0)), vb);
        const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + jc + 8), _mm256_mul_ps(va, c1)), vb);
        const __m256 d2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + jc + 16), _mm256_mul_ps(va, c2)), vb);
        const __m256 d3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + jc + 24), _mm256_mul_ps(va, c3)), vb);
        _mm256_storeu_ps(delta + jc, d0); _mm256_storeu_ps(delta + jc + 8, d1); _mm256_storeu_ps(delta + jc + 16, d2); _mm256_storeu_ps(delta + jc + 24, d3);
        __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
        const float* si = Sin + jc;
        float* so = Sout + jc;
        for (int i = 0; i < dk; i++, si += dv, so += dv) {
            const __m256 kb = _mm256_set1_ps(k[i]), qb = _mm256_set1_ps(q[i]);
            const __m256 n0 = _mm256_fmadd_ps(kb, d0, _mm256_mul_ps(va, _mm256_loadu_ps(si)));
            const __m256 n1 = _mm256_fmadd_ps(kb, d1, _mm256_mul_ps(va, _mm256_loadu_ps(si + 8)));
            const __m256 n2 = _mm256_fmadd_ps(kb, d2, _mm256_mul_ps(va, _mm256_loadu_ps(si + 16)));
            const __m256 n3 = _mm256_fmadd_ps(kb, d3, _mm256_mul_ps(va, _mm256_loadu_ps(si + 24)));
            if (nt) { _mm256_stream_ps(so, n0); _mm256_stream_ps(so + 8, n1); _mm256_stream_ps(so + 16, n2); _mm256_stream_ps(so + 24, n3); }   // no write-allocate read of the new state
            else { _mm256_storeu_ps(so, n0); _mm256_storeu_ps(so + 8, n1); _mm256_storeu_ps(so + 16, n2); _mm256_storeu_ps(so + 24, n3); }
            o0 = _mm256_fmadd_ps(n0, qb, o0); o1 = _mm256_fmadd_ps(n1, qb, o1); o2 = _mm256_fmadd_ps(n2, qb, o2); o3 = _mm256_fmadd_ps(n3, qb, o3);
        }
        _mm256_storeu_ps(o + jc, o0); _mm256_storeu_ps(o + jc + 8, o1); _mm256_storeu_ps(o + jc + 16, o2); _mm256_storeu_ps(o + jc + 24, o3);
    }
    if (nt) _mm_sfence();
}

__attribute__((target("avx2,fma")))
static void replay_avx2(int dk, int dv, float* S, const float* k, const float* delta, float a) {
    const __m256 va = _mm256_set1_ps(a);
    for (int i = 0; i < dk; i++) {
        const __m256 kb = _mm256_set1_ps(k[i]);
        float* s = S + (size_t)i * dv;
        for (int j = 0; j < dv; j += 8)
            _mm256_storeu_ps(s + j, _mm256_fmadd_ps(kb, _mm256_loadu_ps(delta + j), _mm256_mul_ps(va, _mm256_loadu_ps(s + j))));
    }
}
__attribute__((target("avx2,fma")))
static void replay2_avx2(int dk, int dv, const float* Sin, float* Sout, const float* k, const float* delta, float a) {
    const __m256 va = _mm256_set1_ps(a);
    for (int i = 0; i < dk; i++) {
        const __m256 kb = _mm256_set1_ps(k[i]);
        const float* s = Sin + (size_t)i * dv;
        float* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j += 8)
            _mm256_storeu_ps(so + j, _mm256_fmadd_ps(kb, _mm256_loadu_ps(delta + j), _mm256_mul_ps(va, _mm256_loadu_ps(s + j))));
    }
}

template <bool NT>
__attribute__((target("avx2,fma")))
static inline void step_slice_avx2(int dk, int sin_st, int sout_st, const float* Sin, float* Sout,
                                   const float* q, const float* k, const float* v, float a, float beta,
                                   float* delta, float* o) {
    const __m256 va = _mm256_set1_ps(a), vb = _mm256_set1_ps(beta);
    __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
    const float* s = Sin;
    for (int i = 0; i < dk; i++, s += sin_st) {
        const __m256 kb = _mm256_set1_ps(k[i]);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(s), kb, c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(s + 8), kb, c1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(s + 16), kb, c2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(s + 24), kb, c3);
    }
    const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v),      _mm256_mul_ps(va, c0)), vb);
    const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 8),  _mm256_mul_ps(va, c1)), vb);
    const __m256 d2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 16), _mm256_mul_ps(va, c2)), vb);
    const __m256 d3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 24), _mm256_mul_ps(va, c3)), vb);
    _mm256_storeu_ps(delta, d0); _mm256_storeu_ps(delta + 8, d1); _mm256_storeu_ps(delta + 16, d2); _mm256_storeu_ps(delta + 24, d3);
    __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
    const float* si = Sin;
    float* so = Sout;
    for (int i = 0; i < dk; i++, si += sin_st, so += sout_st) {
        const __m256 kb = _mm256_set1_ps(k[i]), qb = _mm256_set1_ps(q[i]);
        const __m256 n0 = _mm256_fmadd_ps(kb, d0, _mm256_mul_ps(va, _mm256_loadu_ps(si)));
        const __m256 n1 = _mm256_fmadd_ps(kb, d1, _mm256_mul_ps(va, _mm256_loadu_ps(si + 8)));
        const __m256 n2 = _mm256_fmadd_ps(kb, d2, _mm256_mul_ps(va, _mm256_loadu_ps(si + 16)));
        const __m256 n3 = _mm256_fmadd_ps(kb, d3, _mm256_mul_ps(va, _mm256_loadu_ps(si + 24)));
        if constexpr (NT) {
            _mm256_stream_ps(so, n0); _mm256_stream_ps(so + 8, n1); _mm256_stream_ps(so + 16, n2); _mm256_stream_ps(so + 24, n3);
        } else {
            _mm256_storeu_ps(so, n0); _mm256_storeu_ps(so + 8, n1); _mm256_storeu_ps(so + 16, n2); _mm256_storeu_ps(so + 24, n3);
        }
        o0 = _mm256_fmadd_ps(n0, qb, o0); o1 = _mm256_fmadd_ps(n1, qb, o1); o2 = _mm256_fmadd_ps(n2, qb, o2); o3 = _mm256_fmadd_ps(n3, qb, o3);
    }
    _mm256_storeu_ps(o, o0); _mm256_storeu_ps(o + 8, o1); _mm256_storeu_ps(o + 16, o2); _mm256_storeu_ps(o + 24, o3);
}

__attribute__((target("avx2,fma")))
static void chain_avx2(int dk, int dv, int jc0, int jc1, int T, const float* Sin, float* Sout,
                       const float* q, size_t q_stride, const float* k, size_t k_stride, const float* v, size_t v_stride,
                       const float* a, size_t a_stride, const float* beta, size_t b_stride,
                       float* delta, size_t d_stride, float* o, size_t o_stride, bool nt) {
    if (T <= 0) return;
    const bool nt_ok = nt && Sin != Sout && (((uintptr_t)Sout) & 31) == 0;
    if (T == 1) {
        step_avx2(dk, dv, Sin, Sout, q, k, v, a[0], beta[0], delta, o, nt_ok, jc0, jc1);
        return;
    }
    static thread_local std::vector<float> sbuf_raw;
    const size_t need = (size_t)dk * 32 + 16;
    if (sbuf_raw.size() < need) sbuf_raw.resize(need);
    float* sbuf = (float*)(((uintptr_t)sbuf_raw.data() + 63u) & ~(uintptr_t)63u);
    for (int jc = jc0; jc < jc1; jc += 32) {
        step_slice_avx2<false>(dk, dv, 32, Sin + jc, sbuf, q, k, v + jc, a[0], beta[0], delta + jc, o + jc);
        for (int t = 1; t < T - 1; t++) {
            step_slice_avx2<false>(dk, 32, 32, sbuf, sbuf,
                                   q + (size_t)t * q_stride, k + (size_t)t * k_stride, v + (size_t)t * v_stride + jc,
                                   a[(size_t)t * a_stride], beta[(size_t)t * b_stride],
                                   delta + (size_t)t * d_stride + jc, o + (size_t)t * o_stride + jc);
        }
        const int tl = T - 1;
        if (nt_ok) {
            step_slice_avx2<true>(dk, 32, dv, sbuf, Sout + jc,
                                  q + (size_t)tl * q_stride, k + (size_t)tl * k_stride, v + (size_t)tl * v_stride + jc,
                                  a[(size_t)tl * a_stride], beta[(size_t)tl * b_stride],
                                  delta + (size_t)tl * d_stride + jc, o + (size_t)tl * o_stride + jc);
        } else {
            step_slice_avx2<false>(dk, 32, dv, sbuf, Sout + jc,
                                   q + (size_t)tl * q_stride, k + (size_t)tl * k_stride, v + (size_t)tl * v_stride + jc,
                                   a[(size_t)tl * a_stride], beta[(size_t)tl * b_stride],
                                   delta + (size_t)tl * d_stride + jc, o + (size_t)tl * o_stride + jc);
        }
    }
    if (nt_ok) _mm_sfence();
}

template <bool NT>
__attribute__((target("avx2,fma")))
static void replay_chain_avx2_impl(int dk, int dv, int n, const float* Sin, float* Sout,
                                   const float* k, size_t k_stride, const float* delta, size_t d_stride,
                                   const float* a, size_t a_stride) {
    for (int i = 0; i < dk; i++) {
        const float* si = Sin + (size_t)i * dv;
        float* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j += 8) {
            __m256 s = _mm256_loadu_ps(si + j);
            for (int t = 0; t < n; t++) {
                const __m256 kb = _mm256_set1_ps(k[(size_t)t * k_stride + i]);
                const __m256 va = _mm256_set1_ps(a[(size_t)t * a_stride]);
                s = _mm256_fmadd_ps(kb, _mm256_loadu_ps(delta + (size_t)t * d_stride + j), _mm256_mul_ps(va, s));
            }
            if constexpr (NT) _mm256_stream_ps(so + j, s);
            else _mm256_storeu_ps(so + j, s);
        }
    }
    if constexpr (NT) _mm_sfence();
}

__attribute__((target("avx2,fma")))
static void replay_chain_avx2(int dk, int dv, int n, const float* Sin, float* Sout,
                              const float* k, size_t k_stride, const float* delta, size_t d_stride,
                              const float* a, size_t a_stride, bool nt) {
    if (n <= 0) return;
    const bool nt_ok = nt && Sin != Sout && (((uintptr_t)Sout) & 31) == 0;
    if (nt_ok) replay_chain_avx2_impl<true>(dk, dv, n, Sin, Sout, k, k_stride, delta, d_stride, a, a_stride);
    else replay_chain_avx2_impl<false>(dk, dv, n, Sin, Sout, k, k_stride, delta, d_stride, a, a_stride);
}

// ---- f16 state kernels (avx2 + fma + f16c)
template <bool NT>
__attribute__((target("avx2,fma,f16c")))
static void step_slice16_avx2(int dk, size_t sin_st, size_t sout_st, const uint16_t* Sin, uint16_t* Sout,
                              const float* q, const float* k, const float* v, float a, float beta, float* delta, float* o) {
    const __m256 va = _mm256_set1_ps(a), vb = _mm256_set1_ps(beta);
    __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
    const uint16_t* s = Sin;
    for (int i = 0; i < dk; i++, s += sin_st) {
        const __m256 kb = _mm256_set1_ps(k[i]);
        c0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s))), kb, c0);
        c1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + 8))), kb, c1);
        c2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + 16))), kb, c2);
        c3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + 24))), kb, c3);
    }
    const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v), _mm256_mul_ps(va, c0)), vb);
    const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 8), _mm256_mul_ps(va, c1)), vb);
    const __m256 d2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 16), _mm256_mul_ps(va, c2)), vb);
    const __m256 d3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + 24), _mm256_mul_ps(va, c3)), vb);
    _mm256_storeu_ps(delta, d0); _mm256_storeu_ps(delta + 8, d1); _mm256_storeu_ps(delta + 16, d2); _mm256_storeu_ps(delta + 24, d3);
    __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
    const uint16_t* si = Sin;
    uint16_t* so = Sout;
    for (int i = 0; i < dk; i++, si += sin_st, so += sout_st) {
        const __m256 kb = _mm256_set1_ps(k[i]), qb = _mm256_set1_ps(q[i]);
        const __m256 n0 = _mm256_fmadd_ps(kb, d0, _mm256_mul_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(si)))));
        const __m256 n1 = _mm256_fmadd_ps(kb, d1, _mm256_mul_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(si + 8)))));
        const __m256 n2 = _mm256_fmadd_ps(kb, d2, _mm256_mul_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(si + 16)))));
        const __m256 n3 = _mm256_fmadd_ps(kb, d3, _mm256_mul_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(si + 24)))));
        const __m128i h0 = _mm256_cvtps_ph(n0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h1 = _mm256_cvtps_ph(n1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h2 = _mm256_cvtps_ph(n2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h3 = _mm256_cvtps_ph(n3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        if constexpr (NT) {
            _mm_stream_si128((__m128i*)(so), h0); _mm_stream_si128((__m128i*)(so + 8), h1);
            _mm_stream_si128((__m128i*)(so + 16), h2); _mm_stream_si128((__m128i*)(so + 24), h3);
        } else {
            _mm_storeu_si128((__m128i*)(so), h0); _mm_storeu_si128((__m128i*)(so + 8), h1);
            _mm_storeu_si128((__m128i*)(so + 16), h2); _mm_storeu_si128((__m128i*)(so + 24), h3);
        }
        o0 = _mm256_fmadd_ps(n0, qb, o0); o1 = _mm256_fmadd_ps(n1, qb, o1); o2 = _mm256_fmadd_ps(n2, qb, o2); o3 = _mm256_fmadd_ps(n3, qb, o3);
    }
    _mm256_storeu_ps(o, o0); _mm256_storeu_ps(o + 8, o1); _mm256_storeu_ps(o + 16, o2); _mm256_storeu_ps(o + 24, o3);
}

__attribute__((target("avx2,fma,f16c")))
static void step16_avx2(int dk, int dv, const uint16_t* Sin, uint16_t* Sout, const float* q, const float* k, const float* v, float a, float beta, float* delta, float* o, bool nt, int jc0 = 0, int jc1 = -1) {
    if (jc1 < 0) jc1 = dv;
    for (int jc = jc0; jc < jc1; jc += 32) {
        if (nt) step_slice16_avx2<true>(dk, dv, dv, Sin + jc, Sout + jc, q, k, v + jc, a, beta, delta + jc, o + jc);
        else step_slice16_avx2<false>(dk, dv, dv, Sin + jc, Sout + jc, q, k, v + jc, a, beta, delta + jc, o + jc);
    }
    if (nt) _mm_sfence();
}

__attribute__((target("avx2,fma,f16c")))
static void chain16_avx2(int dk, int dv, int jc0, int jc1, int T, const uint16_t* Sin, uint16_t* Sout,
                         const float* q, size_t q_stride, const float* k, size_t k_stride, const float* v, size_t v_stride,
                         const float* a, size_t a_stride, const float* beta, size_t b_stride,
                         float* delta, size_t d_stride, float* o, size_t o_stride, bool nt) {
    if (T <= 0) return;
    const bool nt_ok = nt && Sin != Sout && ((((uintptr_t)(Sout + jc0)) & 15u) == 0) && (((size_t)dv * 2u) & 15u) == 0;
    if (T == 1) {
        step16_avx2(dk, dv, Sin, Sout, q, k, v, a[0], beta[0], delta, o, nt_ok, jc0, jc1);
        return;
    }
    static thread_local std::vector<uint16_t> sbuf_raw;
    const size_t need = (size_t)dk * 32 + 32;
    if (sbuf_raw.size() < need) sbuf_raw.resize(need);
    uint16_t* sbuf = (uint16_t*)(((uintptr_t)sbuf_raw.data() + 63u) & ~(uintptr_t)63u);
    for (int jc = jc0; jc < jc1; jc += 32) {
        step_slice16_avx2<false>(dk, dv, 32, Sin + jc, sbuf, q, k, v + jc, a[0], beta[0], delta + jc, o + jc);
        for (int t = 1; t < T - 1; t++) {
            step_slice16_avx2<false>(dk, 32, 32, sbuf, sbuf,
                                     q + (size_t)t * q_stride, k + (size_t)t * k_stride, v + (size_t)t * v_stride + jc,
                                     a[(size_t)t * a_stride], beta[(size_t)t * b_stride],
                                     delta + (size_t)t * d_stride + jc, o + (size_t)t * o_stride + jc);
        }
        const int tl = T - 1;
        if (nt_ok) {
            step_slice16_avx2<true>(dk, 32, dv, sbuf, Sout + jc,
                                    q + (size_t)tl * q_stride, k + (size_t)tl * k_stride, v + (size_t)tl * v_stride + jc,
                                    a[(size_t)tl * a_stride], beta[(size_t)tl * b_stride],
                                    delta + (size_t)tl * d_stride + jc, o + (size_t)tl * o_stride + jc);
        } else {
            step_slice16_avx2<false>(dk, 32, dv, sbuf, Sout + jc,
                                     q + (size_t)tl * q_stride, k + (size_t)tl * k_stride, v + (size_t)tl * v_stride + jc,
                                     a[(size_t)tl * a_stride], beta[(size_t)tl * b_stride],
                                     delta + (size_t)tl * d_stride + jc, o + (size_t)tl * o_stride + jc);
        }
    }
    if (nt_ok) _mm_sfence();
}

__attribute__((target("avx2,fma,f16c")))
static void replay16_avx2(int dk, int dv, const uint16_t* Sin, uint16_t* Sout, const float* k, const float* delta, float a) {
    const __m256 va = _mm256_set1_ps(a);
    for (int i = 0; i < dk; i++) {
        const __m256 kb = _mm256_set1_ps(k[i]);
        const uint16_t* s = Sin + (size_t)i * dv;
        uint16_t* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j += 8) {
            const __m256 n = _mm256_fmadd_ps(kb, _mm256_loadu_ps(delta + j), _mm256_mul_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + j)))));
            _mm_storeu_si128((__m128i*)(so + j), _mm256_cvtps_ph(n, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    }
}

template <bool NT>
__attribute__((target("avx2,fma,f16c")))
static void replay_chain16_avx2_impl(int dk, int dv, int n, const uint16_t* Sin, uint16_t* Sout,
                                     const float* k, size_t k_stride, const float* delta, size_t d_stride,
                                     const float* a, size_t a_stride) {
    for (int i = 0; i < dk; i++) {
        const uint16_t* si = Sin + (size_t)i * dv;
        uint16_t* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j += 8) {
            __m128i h = _mm_loadu_si128((const __m128i*)(si + j));
            __m256 s = _mm256_cvtph_ps(h);
            for (int t = 0; t < n; t++) {
                const __m256 kb = _mm256_set1_ps(k[(size_t)t * k_stride + i]);
                const __m256 va = _mm256_set1_ps(a[(size_t)t * a_stride]);
                s = _mm256_fmadd_ps(kb, _mm256_loadu_ps(delta + (size_t)t * d_stride + j), _mm256_mul_ps(va, s));
                h = _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                if (t + 1 < n) s = _mm256_cvtph_ps(h);
            }
            if constexpr (NT) _mm_stream_si128((__m128i*)(so + j), h);
            else _mm_storeu_si128((__m128i*)(so + j), h);
        }
    }
    if constexpr (NT) _mm_sfence();
}

__attribute__((target("avx2,fma,f16c")))
static void replay_chain16_avx2(int dk, int dv, int n, const uint16_t* Sin, uint16_t* Sout,
                                const float* k, size_t k_stride, const float* delta, size_t d_stride,
                                const float* a, size_t a_stride, bool nt) {
    if (n <= 0) return;
    const bool nt_ok = nt && Sin != Sout && ((((uintptr_t)Sout) & 15u) == 0) && (((size_t)dv * 2u) & 15u) == 0;
    if (nt_ok) replay_chain16_avx2_impl<true>(dk, dv, n, Sin, Sout, k, k_stride, delta, d_stride, a, a_stride);
    else replay_chain16_avx2_impl<false>(dk, dv, n, Sin, Sout, k, k_stride, delta, d_stride, a, a_stride);
}
#endif

// software half <-> float (non-x86 / odd shapes): round to nearest even, same results as F16C
static float h2f_sw(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16; uint32_t e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (m == 0) f = s; else { e = 127 - 14; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = s | (e << 23) | (m << 13); } }
    else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}
static uint16_t f2h_sw(float x) {
    uint32_t b; std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000; const int32_t e = (int32_t)((b >> 23) & 255) - 127 + 15; uint32_t m = b & 0x7fffff;
    if (((b >> 23) & 255) == 255) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000; const int sh = 14 - e; uint32_t r = m >> sh; const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) r++;
        return (uint16_t)(s | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (m >> 13); const uint32_t rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
    return (uint16_t)(s | r);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma,f16c")))
static bool conv_selftest_avx(std::mt19937_64& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int i = 0; i < 40000; i++) {
        const float x = nd(rng) * std::pow(10.f, (float)(i % 11) - 7.f);
        const uint16_t sw = f2h_sw(x);
        const uint16_t hw = (uint16_t)_mm_extract_epi16(_mm256_cvtps_ph(_mm256_set1_ps(x), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0);
        if (sw != hw) return false;
        if (h2f_sw(hw) != _mm256_cvtss_f32(_mm256_cvtph_ps(_mm_set1_epi16((short)hw)))) return false;
    }
    return true;
}
#endif
static bool conv_selftest(std::mt19937_64& rng) {
#if defined(__x86_64__) || defined(_M_X64)
    return !cpu_has_f16c_fma() || conv_selftest_avx(rng);
#else
    (void)rng; return true;
#endif
}

static bool simd_ok(int dv) {
#if defined(__x86_64__) || defined(_M_X64)
    return dv % 32 == 0 && cpu_has_f16c_fma();
#else
    (void)dv;
    return false;
#endif
}

void dn_head_step(int dk, int dv, const float* Sin, float* Sout, const float* q, const float* k, const float* v, float a, float beta, float* delta, float* o, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) { step_avx2(dk, dv, Sin, Sout, q, k, v, a, beta, delta, o, nt && (((uintptr_t)Sout) & 31) == 0); return; }
#endif
    for (int j = 0; j < dv; j++) {
        float acc = 0.f;
        for (int i = 0; i < dk; i++) acc += Sin[(size_t)i * dv + j] * k[i];
        delta[j] = (v[j] - a * acc) * beta;
        o[j] = 0.f;
    }
    for (int i = 0; i < dk; i++) {
        const float* si = Sin + (size_t)i * dv;
        float* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j++) {
            const float nv = std::fmaf(k[i], delta[j], a * si[j]);
            so[j] = nv;
            o[j] += nv * q[i];
        }
    }
}

void dn_head_step_cols(int dk, int dv, int jc0, int jc1, const float* Sin, float* Sout, const float* q, const float* k, const float* v, float a, float beta, float* delta, float* o, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    step_avx2(dk, dv, Sin, Sout, q, k, v, a, beta, delta, o, nt && (((uintptr_t)Sout) & 31) == 0, jc0, jc1);
#else
    (void)jc0; (void)jc1; dn_head_step(dk, dv, Sin, Sout, q, k, v, a, beta, delta, o, nt);
#endif
}
bool dn_cols_ok(int dv) { return simd_ok(dv); }

void dn_head_replay(int dk, int dv, float* S, const float* k, const float* delta, float a) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) { replay_avx2(dk, dv, S, k, delta, a); return; }
#endif
    for (int i = 0; i < dk; i++) {
        float* s = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) s[j] = std::fmaf(k[i], delta[j], a * s[j]);
    }
}

void dn_head_replay2(int dk, int dv, const float* Sin, float* Sout, const float* k, const float* delta, float a) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) { replay2_avx2(dk, dv, Sin, Sout, k, delta, a); return; }
#endif
    for (int i = 0; i < dk; i++) {
        const float* s = Sin + (size_t)i * dv;
        float* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j++) so[j] = std::fmaf(k[i], delta[j], a * s[j]);
    }
}

void dn_head_chain_cols(int dk, int dv, int jc0, int jc1, int T, const float* Sin, float* Sout,
                        const float* q, size_t q_stride, const float* k, size_t k_stride, const float* v, size_t v_stride,
                        const float* a, size_t a_stride, const float* beta, size_t b_stride,
                        float* delta, size_t d_stride, float* o, size_t o_stride, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv) && (jc0 % 32 == 0) && (jc1 % 32 == 0)) {
        chain_avx2(dk, dv, jc0, jc1, T, Sin, Sout, q, q_stride, k, k_stride, v, v_stride, a, a_stride, beta, b_stride, delta, d_stride, o, o_stride, nt);
        return;
    }
#endif
    for (int t = 0; t < T; t++) {
        dn_head_step(dk, dv, t == 0 ? Sin : Sout, Sout,
                     q + (size_t)t * q_stride, k + (size_t)t * k_stride, v + (size_t)t * v_stride,
                     a[(size_t)t * a_stride], beta[(size_t)t * b_stride],
                     delta + (size_t)t * d_stride, o + (size_t)t * o_stride, nt && t == T - 1);
    }
}

void dn_head_replay_chain(int dk, int dv, int n, const float* Sin, float* Sout,
                          const float* k, size_t k_stride, const float* delta, size_t d_stride,
                          const float* a, size_t a_stride, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) {
        replay_chain_avx2(dk, dv, n, Sin, Sout, k, k_stride, delta, d_stride, a, a_stride, nt);
        return;
    }
#endif
    for (int t = 0; t < n; t++) {
        dn_head_replay2(dk, dv, t == 0 ? Sin : Sout, Sout,
                        k + (size_t)t * k_stride, delta + (size_t)t * d_stride, a[(size_t)t * a_stride]);
    }
}

void dn_head_step16(int dk, int dv, const uint16_t* Sin, uint16_t* Sout, const float* q, const float* k, const float* v, float a, float beta, float* delta, float* o, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) { step16_avx2(dk, dv, Sin, Sout, q, k, v, a, beta, delta, o, nt && Sin != Sout && ((((uintptr_t)Sout) & 15u) == 0) && (((size_t)dv * 2u) & 15u) == 0); return; }
#endif
    (void)nt;
    for (int j = 0; j < dv; j++) {
        float acc = 0.f;
        for (int i = 0; i < dk; i++) acc += h2f_sw(Sin[(size_t)i * dv + j]) * k[i];
        delta[j] = (v[j] - a * acc) * beta;
        o[j] = 0.f;
    }
    for (int i = 0; i < dk; i++) {
        const uint16_t* si = Sin + (size_t)i * dv;
        uint16_t* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j++) {
            const float nv = std::fmaf(k[i], delta[j], a * h2f_sw(si[j]));
            so[j] = f2h_sw(nv);
            o[j] += nv * q[i];
        }
    }
}

void dn_head_replay16(int dk, int dv, const uint16_t* Sin, uint16_t* Sout, const float* k, const float* delta, float a) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) { replay16_avx2(dk, dv, Sin, Sout, k, delta, a); return; }
#endif
    for (int i = 0; i < dk; i++) {
        const uint16_t* s = Sin + (size_t)i * dv;
        uint16_t* so = Sout + (size_t)i * dv;
        for (int j = 0; j < dv; j++) so[j] = f2h_sw(std::fmaf(k[i], delta[j], a * h2f_sw(s[j])));
    }
}

void dn_head_chain_cols16(int dk, int dv, int jc0, int jc1, int T, const uint16_t* Sin, uint16_t* Sout,
                          const float* q, size_t q_stride, const float* k, size_t k_stride, const float* v, size_t v_stride,
                          const float* a, size_t a_stride, const float* beta, size_t b_stride,
                          float* delta, size_t d_stride, float* o, size_t o_stride, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv) && (jc0 % 32 == 0) && (jc1 % 32 == 0)) {
        chain16_avx2(dk, dv, jc0, jc1, T, Sin, Sout, q, q_stride, k, k_stride, v, v_stride, a, a_stride, beta, b_stride, delta, d_stride, o, o_stride, nt);
        return;
    }
#endif
    (void)nt;
    for (int t = 0; t < T; t++) {
        const uint16_t* si = (t == 0) ? Sin : Sout;
        const float* qt = q + (size_t)t * q_stride;
        const float* kt = k + (size_t)t * k_stride;
        const float* vt = v + (size_t)t * v_stride;
        const float at = a[(size_t)t * a_stride], bt = beta[(size_t)t * b_stride];
        float* dt = delta + (size_t)t * d_stride;
        float* ot = o + (size_t)t * o_stride;
        for (int j = jc0; j < jc1; j++) {
            float acc = 0.f;
            for (int i = 0; i < dk; i++) acc += h2f_sw(si[(size_t)i * dv + j]) * kt[i];
            dt[j] = (vt[j] - at * acc) * bt;
            ot[j] = 0.f;
        }
        for (int i = 0; i < dk; i++) {
            const uint16_t* sir = si + (size_t)i * dv;
            uint16_t* sor = Sout + (size_t)i * dv;
            for (int j = jc0; j < jc1; j++) {
                const float nv = std::fmaf(kt[i], dt[j], at * h2f_sw(sir[j]));
                sor[j] = f2h_sw(nv);
                ot[j] += nv * qt[i];
            }
        }
    }
}

void dn_head_replay_chain16(int dk, int dv, int n, const uint16_t* Sin, uint16_t* Sout,
                            const float* k, size_t k_stride, const float* delta, size_t d_stride,
                            const float* a, size_t a_stride, bool nt) {
#if defined(__x86_64__) || defined(_M_X64)
    if (simd_ok(dv)) {
        replay_chain16_avx2(dk, dv, n, Sin, Sout, k, k_stride, delta, d_stride, a, a_stride, nt);
        return;
    }
#endif
    (void)nt;
    for (int t = 0; t < n; t++) {
        dn_head_replay16(dk, dv, t == 0 ? Sin : Sout, Sout,
                         k + (size_t)t * k_stride, delta + (size_t)t * d_stride, a[(size_t)t * a_stride]);
    }
}

void dn_head_step_ref(int dk, int dv, const double* Sin, double* Sout, const double* q, const double* k, const double* v, double a, double beta, double* o) {
    std::vector<double> S((size_t)dk * dv), kv(dv, 0.0), delta(dv);
    for (size_t i = 0; i < S.size(); i++) S[i] = Sin[i] * a;                       // HF order: decay first
    for (int i = 0; i < dk; i++) for (int j = 0; j < dv; j++) kv[j] += S[(size_t)i * dv + j] * k[i];
    for (int j = 0; j < dv; j++) delta[j] = (v[j] - kv[j]) * beta;
    for (int i = 0; i < dk; i++) for (int j = 0; j < dv; j++) S[(size_t)i * dv + j] += k[i] * delta[j];
    for (int j = 0; j < dv; j++) { o[j] = 0; for (int i = 0; i < dk; i++) o[j] += S[(size_t)i * dv + j] * q[i]; }
    for (size_t i = 0; i < S.size(); i++) Sout[i] = S[i];
}

int run_deltanet_selftest(std::string& report) {
    std::mt19937_64 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    int checks = 0, failures = 0;
    char buf[256];
    checks++;
    if (!conv_selftest(rng)) { failures++; std::snprintf(buf, sizeof buf, "FAIL deltanet f16 sw vs f16c mismatch\n"); report += buf; }
    const int shapes[][2] = {{128, 128}, {64, 128}, {128, 64}, {16, 32}, {40, 48}, {128, 256}};
    for (auto& sh : shapes) {
        const int dk = sh[0], dv = sh[1];
        const int T = 12;
        std::vector<float> S((size_t)dk * dv), S2, S3;
        std::vector<double> Sd((size_t)dk * dv);
        for (size_t i = 0; i < S.size(); i++) { S[i] = 0.3f * nd(rng); Sd[i] = S[i]; }
        S2 = S; S3 = S;
        std::vector<float> q(dk), k(dk), v(dv), delta(dv), o(dv), o2(dv), delta2(dv);
        std::vector<double> qd(dk), kd(dk), vd(dv), od(dv);
        std::vector<float> lk((size_t)T * dk), ld((size_t)T * dv), la(T);   // log of the chain for the replay check
        double worst = 0, worst_s = 0;
        bool inplace_ok = true;
        std::vector<float> Sout = S;   // out-of-place for the first token, in place afterwards
        const float* sin = S.data();
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < dk; i++) { k[i] = nd(rng) / std::sqrt((float)dk); q[i] = nd(rng) / std::sqrt((float)dk); }
            for (int j = 0; j < dv; j++) v[j] = nd(rng);
            const float a = std::exp(-0.7f * (float)std::fabs(nd(rng))), beta = 1.f / (1.f + std::exp(-nd(rng)));
            for (int i = 0; i < dk; i++) { kd[i] = k[i]; qd[i] = q[i]; }
            for (int j = 0; j < dv; j++) vd[j] = v[j];
            dn_head_step(dk, dv, sin, Sout.data(), q.data(), k.data(), v.data(), a, beta, delta.data(), o.data());
            // the same step in place on S2 must be bit-identical to the out-of-place result
            dn_head_step(dk, dv, S2.data(), S2.data(), q.data(), k.data(), v.data(), a, beta, delta2.data(), o2.data());
            if (std::memcmp(o.data(), o2.data(), (size_t)dv * 4) != 0 || std::memcmp(Sout.data(), S2.data(), Sout.size() * 4) != 0) inplace_ok = false;
            sin = Sout.data();
            std::vector<double> Sdn((size_t)dk * dv);
            dn_head_step_ref(dk, dv, Sd.data(), Sdn.data(), qd.data(), kd.data(), vd.data(), a, beta, od.data());
            Sd = Sdn;
            double en = 0, nr = 0;
            for (int j = 0; j < dv; j++) { en += (o[j] - od[j]) * (o[j] - od[j]); nr += od[j] * od[j]; }
            worst = std::max(worst, std::sqrt(en / (nr + 1e-30)));
            double es = 0, ns = 0;
            for (size_t i = 0; i < Sd.size(); i++) { es += (Sout[i] - Sd[i]) * (Sout[i] - Sd[i]); ns += Sd[i] * Sd[i]; }
            worst_s = std::max(worst_s, std::sqrt(es / (ns + 1e-30)));
            std::memcpy(&lk[(size_t)t * dk], k.data(), (size_t)dk * 4); std::memcpy(&ld[(size_t)t * dv], delta.data(), (size_t)dv * 4); la[t] = a;
        }
        // replay from the initial state reproduces the state bit for bit
        for (int t = 0; t < T; t++) dn_head_replay(dk, dv, S3.data(), &lk[(size_t)t * dk], &ld[(size_t)t * dv], la[t]);
        // the out-of-place replay (first token reads the committed buffer, writes the new one) gives the same state
        std::vector<float> S4(S.size());
        for (int t = 0; t < T; t++) dn_head_replay2(dk, dv, t == 0 ? S.data() : S4.data(), S4.data(), &lk[(size_t)t * dk], &ld[(size_t)t * dv], la[t]);
        const bool replay_ok = std::memcmp(S3.data(), Sout.data(), Sout.size() * 4) == 0 && std::memcmp(S4.data(), Sout.data(), Sout.size() * 4) == 0;
        const bool num_ok = worst < 2e-5 && worst_s < 2e-5;
        checks += 3;
        if (!inplace_ok) { failures++; std::snprintf(buf, sizeof buf, "FAIL deltanet in-place != out-of-place dk=%d dv=%d\n", dk, dv); report += buf; }
        if (!replay_ok) { failures++; std::snprintf(buf, sizeof buf, "FAIL deltanet replay != step state dk=%d dv=%d\n", dk, dv); report += buf; }
        if (!num_ok) { failures++; std::snprintf(buf, sizeof buf, "FAIL deltanet vs double dk=%d dv=%d out %.3g state %.3g\n", dk, dv, worst, worst_s); report += buf; }

        // Fused L1D-blocked chain and replay_chain bit-exactness checks across T = 1, 2, 3, 5, 12
        std::vector<float> lq((size_t)T * dk), lv((size_t)T * dv), lb(T);
        std::vector<float> o_ref((size_t)T * dv), d_ref((size_t)T * dv), S_ref = S;
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < dk; i++) lq[(size_t)t * dk + i] = nd(rng) / std::sqrt((float)dk);
            for (int j = 0; j < dv; j++) lv[(size_t)t * dv + j] = nd(rng);
            lb[t] = 1.f / (1.f + std::exp(-nd(rng)));
        }
        const std::vector<float> S_snap = S;
        for (int Tc : {1, 2, 3, 5, 12}) {
            if (Tc > T) continue;
            S_ref = S_snap;
            for (int t = 0; t < Tc; t++) {
                dn_head_step(dk, dv, t == 0 ? S_snap.data() : S_ref.data(), S_ref.data(),
                             &lq[(size_t)t * dk], &lk[(size_t)t * dk], &lv[(size_t)t * dv], la[t], lb[t],
                             &d_ref[(size_t)t * dv], &o_ref[(size_t)t * dv], false);
            }
            for (int mode = 0; mode < 3; mode++) {
                std::vector<float> S_in = S_snap;
                std::vector<float> S_out_raw((size_t)dk * dv + 16, -77.f);
                float* S_out = (mode == 2) ? S_in.data() : (float*)(((uintptr_t)S_out_raw.data() + 31u) & ~(uintptr_t)31u);
                const bool use_nt = (mode == 1);
                std::vector<float> o_got((size_t)Tc * dv, -1.f), d_got((size_t)Tc * dv, -1.f);
                dn_head_chain_cols(dk, dv, 0, dv, Tc, S_in.data(), S_out,
                                   lq.data(), (size_t)dk, lk.data(), (size_t)dk, lv.data(), (size_t)dv,
                                   la.data(), 1, lb.data(), 1, d_got.data(), (size_t)dv, o_got.data(), (size_t)dv, use_nt);
                const bool s_ok = std::memcmp(S_out, S_ref.data(), (size_t)dk * dv * 4) == 0;
                const bool o_ok = std::memcmp(o_got.data(), o_ref.data(), (size_t)Tc * dv * 4) == 0;
                const bool d_ok = std::memcmp(d_got.data(), d_ref.data(), (size_t)Tc * dv * 4) == 0;
                const bool snap_ok = (mode == 2) || (std::memcmp(S_in.data(), S_snap.data(), (size_t)dk * dv * 4) == 0);
                checks++;
                if (!s_ok || !o_ok || !d_ok || !snap_ok) {
                    failures++;
                    std::snprintf(buf, sizeof buf, "FAIL deltanet chain dk=%d dv=%d T=%d mode=%d s=%d o=%d d=%d snap=%d\n",
                                  dk, dv, Tc, mode, s_ok, o_ok, d_ok, snap_ok);
                    report += buf;
                }
            }
            // replay_chain check for prefix n = Tc
            std::vector<float> Sr_ref(S_snap.size());
            for (int t = 0; t < Tc; t++) {
                dn_head_replay2(dk, dv, t == 0 ? S_snap.data() : Sr_ref.data(), Sr_ref.data(),
                                &lk[(size_t)t * dk], &d_ref[(size_t)t * dv], la[t]);
            }
            for (int use_nt = 0; use_nt < 2; use_nt++) {
                std::vector<float> S_in = S_snap;
                std::vector<float> Sr_raw((size_t)dk * dv + 16, -88.f);
                float* Sr_out = (float*)(((uintptr_t)Sr_raw.data() + 31u) & ~(uintptr_t)31u);
                dn_head_replay_chain(dk, dv, Tc, S_in.data(), Sr_out,
                                     lk.data(), (size_t)dk, d_ref.data(), (size_t)dv, la.data(), 1, use_nt != 0);
                const bool r_ok = std::memcmp(Sr_out, Sr_ref.data(), (size_t)dk * dv * 4) == 0;
                const bool snap_ok = std::memcmp(S_in.data(), S_snap.data(), (size_t)dk * dv * 4) == 0;
                checks++;
                if (!r_ok || !snap_ok) {
                    failures++;
                    std::snprintf(buf, sizeof buf, "FAIL deltanet replay_chain dk=%d dv=%d n=%d nt=%d r=%d snap=%d\n",
                                  dk, dv, Tc, use_nt, r_ok, snap_ok);
                    report += buf;
                }
            }
            // Fused L1D-blocked fp16 chain and replay_chain16 bit-exactness checks vs sequential dn_head_step16 / dn_head_replay16
            std::vector<uint16_t> S16_snap(S_snap.size());
            for (size_t i = 0; i < S_snap.size(); i++) S16_snap[i] = f2h_sw(S_snap[i]);
            std::vector<uint16_t> S16_ref = S16_snap;
            std::vector<float> o16_ref((size_t)Tc * dv), d16_ref((size_t)Tc * dv);
            for (int t = 0; t < Tc; t++) {
                dn_head_step16(dk, dv, t == 0 ? S16_snap.data() : S16_ref.data(), S16_ref.data(),
                               &lq[(size_t)t * dk], &lk[(size_t)t * dk], &lv[(size_t)t * dv], la[t], lb[t],
                               &d16_ref[(size_t)t * dv], &o16_ref[(size_t)t * dv], false);
            }
            for (int mode = 0; mode < 3; mode++) {
                std::vector<uint16_t> S16_in = S16_snap;
                std::vector<uint16_t> S16_out_raw((size_t)dk * dv + 32, (uint16_t)0xdead);
                uint16_t* S16_out = (mode == 2) ? S16_in.data() : (uint16_t*)(((uintptr_t)S16_out_raw.data() + 31u) & ~(uintptr_t)31u);
                const bool use_nt = (mode == 1);
                std::vector<float> o_got((size_t)Tc * dv, -1.f), d_got((size_t)Tc * dv, -1.f);
                dn_head_chain_cols16(dk, dv, 0, dv, Tc, S16_in.data(), S16_out,
                                     lq.data(), (size_t)dk, lk.data(), (size_t)dk, lv.data(), (size_t)dv,
                                     la.data(), 1, lb.data(), 1, d_got.data(), (size_t)dv, o_got.data(), (size_t)dv, use_nt);
                const bool s_ok = std::memcmp(S16_out, S16_ref.data(), (size_t)dk * dv * 2) == 0;
                const bool o_ok = std::memcmp(o_got.data(), o16_ref.data(), (size_t)Tc * dv * 4) == 0;
                const bool d_ok = std::memcmp(d_got.data(), d16_ref.data(), (size_t)Tc * dv * 4) == 0;
                const bool snap_ok = (mode == 2) || (std::memcmp(S16_in.data(), S16_snap.data(), (size_t)dk * dv * 2) == 0);
                checks++;
                if (!s_ok || !o_ok || !d_ok || !snap_ok) {
                    failures++;
                    std::snprintf(buf, sizeof buf, "FAIL deltanet chain16 dk=%d dv=%d T=%d mode=%d s=%d o=%d d=%d snap=%d\n",
                                  dk, dv, Tc, mode, s_ok, o_ok, d_ok, snap_ok);
                    report += buf;
                }
            }
            std::vector<uint16_t> Sr16_ref(S16_snap.size());
            for (int t = 0; t < Tc; t++) {
                dn_head_replay16(dk, dv, t == 0 ? S16_snap.data() : Sr16_ref.data(), Sr16_ref.data(),
                                 &lk[(size_t)t * dk], &d16_ref[(size_t)t * dv], la[t]);
            }
            for (int use_nt = 0; use_nt < 2; use_nt++) {
                std::vector<uint16_t> S16_in = S16_snap;
                std::vector<uint16_t> Sr16_raw((size_t)dk * dv + 32, (uint16_t)0xbeef);
                uint16_t* Sr16_out = (uint16_t*)(((uintptr_t)Sr16_raw.data() + 31u) & ~(uintptr_t)31u);
                dn_head_replay_chain16(dk, dv, Tc, S16_in.data(), Sr16_out,
                                       lk.data(), (size_t)dk, d16_ref.data(), (size_t)dv, la.data(), 1, use_nt != 0);
                const bool r_ok = std::memcmp(Sr16_out, Sr16_ref.data(), (size_t)dk * dv * 2) == 0;
                const bool snap_ok = std::memcmp(S16_in.data(), S16_snap.data(), (size_t)dk * dv * 2) == 0;
                checks++;
                if (!r_ok || !snap_ok) {
                    failures++;
                    std::snprintf(buf, sizeof buf, "FAIL deltanet replay_chain16 dk=%d dv=%d n=%d nt=%d r=%d snap=%d\n",
                                  dk, dv, Tc, use_nt, r_ok, snap_ok);
                    report += buf;
                }
            }
        }
    }
    std::snprintf(buf, sizeof buf, "deltanet selftest: %d checks, %d failures\n", checks, failures);
    report += buf;
    return failures;
}

}  // namespace lb
