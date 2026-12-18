#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>

#include "lb_common.h"
#include "dgprof.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace lb {

#if defined(__x86_64__) || defined(_M_X64)
bool cpu_has_f16c_fma() {
    static const bool v = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
        bool avx = (c & (1u << 28)) && (c & (1u << 27));
        bool fma = c & (1u << 12), f16c = c & (1u << 29);
        if (!avx) return false;
        unsigned xlo, xhi;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        return fma && f16c && ((xlo & 6) == 6);
    }();
    return v;
}
#else
bool cpu_has_f16c_fma() { return false; }
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static void rmsnorm_avx2(const float* x, const float* w, int n, float eps, float* out) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    const __m256 vi = _mm256_set1_ps(inv);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256 xv = _mm256_loadu_ps(x + j), wv = _mm256_loadu_ps(w + j);
        _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(xv, vi), wv));
    }
    for (; j < n; j++) out[j] = x[j] * inv * w[j];
}
#endif

void rmsnorm(const float* x, const float* w, int n, float eps, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) { rmsnorm_avx2(x, w, n, eps, out); return; }
#endif
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

void rope_inplace(float* v, int head_dim, const float* cs, const float* sn) {
    const int h = head_dim / 2;
    for (int i = 0; i < h; i++) {
        float a = v[i], b = v[i + h];
        v[i] = a * cs[i] - b * sn[i];
        v[i + h] = b * cs[i] + a * sn[i];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// Vectorised expf (Cephes polynomial, ~1 ulp): the scalar libm expf made SiLU cost ~10 ms per decoded token.
__attribute__((target("avx2,fma")))
static inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
__attribute__((target("avx2,fma")))
static void silu_mul_avx2(const float* gate, const float* up, int n, float* out) {
    int i = 0;
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 d = _mm256_add_ps(one, exp256(_mm256_sub_ps(zero, g)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, d), _mm256_loadu_ps(up + i)));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}
#endif

#if defined(__aarch64__)

static inline float32x4_t exp_neon(float32x4_t x) {

    x = vminq_f32(x, vdupq_n_f32(88.3762626647949f));

    x = vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f));

    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));

    x = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));

    x = vfmsq_f32(x, fx, vdupq_n_f32(-2.12194440e-4f));

    float32x4_t z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(1.9875691500E-4f);

    y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);

    y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);

    y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);

    y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);

    y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);

    y = vfmaq_f32(x, y, z);

    y = vaddq_f32(y, vdupq_n_f32(1.0f));

    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127)), 23);

    return vmulq_f32(y, vreinterpretq_f32_s32(e));

}

static void silu_mul_neon(const float* gate, const float* up, int n, float* out) {

    int i = 0;

    const float32x4_t one = vdupq_n_f32(1.0f);

    for (; i + 4 <= n; i += 4) {

        float32x4_t g = vld1q_f32(gate + i);

        float32x4_t d = vaddq_f32(one, exp_neon(vnegq_f32(g)));

        vst1q_f32(out + i, vmulq_f32(vdivq_f32(g, d), vld1q_f32(up + i)));

    }

    for (; i < n; i++) {

        float g = gate[i];

        out[i] = (g / (1.0f + std::exp(-g))) * up[i];

    }

}

#endif



void silu_mul(const float* gate, const float* up, int n, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) { silu_mul_avx2(gate, up, n, out); return; }
#endif
#if defined(__aarch64__)
    silu_mul_neon(gate, up, n, out);
    return;
#endif
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void softmax_inplace_avx2(float* x, int n) {
    __m256 mv = _mm256_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 8 <= n; i += 8) mv = _mm256_max_ps(mv, _mm256_loadu_ps(x + i));
    alignas(32) float t[8];
    _mm256_store_ps(t, mv);
    float m = t[0];
    for (int k = 1; k < 8; k++) m = std::max(m, t[k]);
    for (; i < n; i++) m = std::max(m, x[i]);
    float s = 0.f;
    for (int k = 0; k < n; k++) { x[k] = std::exp(x[k] - m); s += x[k]; }
    const float inv = 1.f / s;
    const __m256 vi = _mm256_set1_ps(inv);
    int j = 0;
    for (; j + 8 <= n; j += 8) _mm256_storeu_ps(x + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vi));
    for (; j < n; j++) x[j] *= inv;
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static void softmax_inplace_avx2_fast(float* x, int n) {
    __m256 mv = _mm256_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 8 <= n; i += 8) mv = _mm256_max_ps(mv, _mm256_loadu_ps(x + i));
    alignas(32) float t[8];
    _mm256_store_ps(t, mv);
    float m = t[0];
    for (int k = 1; k < 8; k++) m = std::max(m, t[k]);
    for (; i < n; i++) m = std::max(m, x[i]);
    const __m256 vm = _mm256_set1_ps(m);
    i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, exp256(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm)));
    for (; i < n; i++) x[i] = std::exp(x[i] - m);
    float s = 0.f;
    for (int k = 0; k < n; k++) s += x[k];
    const float inv = 1.f / s;
    const __m256 vi = _mm256_set1_ps(inv);
    int j = 0;
    for (; j + 8 <= n; j += 8) _mm256_storeu_ps(x + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vi));
    for (; j < n; j++) x[j] *= inv;
}
#endif

void softmax_inplace(float* x, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool fast = env_get("FASTEXP") && std::atoi(env_get("FASTEXP")) != 0;
    if (cpu_has_f16c_fma()) {
        if (fast) softmax_inplace_avx2_fast(x, n);
        else softmax_inplace_avx2(x, n);
        return;
    }
#endif
    float m = x[0];
    for (int i = 1; i < n; i++) m = std::max(m, x[i]);
    float s = 0.f;
    for (int i = 0; i < n; i++) { x[i] = std::exp(x[i] - m); s += x[i]; }
    const float inv = 1.f / s;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

// ------------------------------------------------------------------ dot_f16
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma,f16c")))
static float dot_f16_avx2(const float* x, const uint16_t* w, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i + 8)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), w0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), w1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    alignas(32) float t[8];
    _mm256_store_ps(t, acc0);
    float s = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
    for (; i < n; i++) s += x[i] * f16_to_f32(w[i]);
    return s;
}
#endif

float dot_f16(const float* x, const uint16_t* w, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) return dot_f16_avx2(x, w, n);
#endif
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t wh = vreinterpretq_f16_u16(vld1q_u16(w + i));
        a0 = vfmaq_f32(a0, vld1q_f32(x + i), vcvt_f32_f16(vget_low_f16(wh)));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4), vcvt_f32_f16(vget_high_f16(wh)));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) s += x[i] * f16_to_f32(w[i]);
    return s;
#else
    float s = 0.f;
    for (int i = 0; i < n; i++) s += x[i] * f16_to_f32(w[i]);
    return s;
#endif
}

// exp_42: four dot products x[k * xs + i] . w[i] (k = 0..3) sharing every f16 -> f32 weight conversion; each result is bit-identical to dot_f16 (same accumulation order).
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma,f16c")))
static void dot_f16_x4_avx2(const float* x, size_t xs, const uint16_t* w, int n, float* out) {
    __m256 a0[4], a1[4];
    for (int k = 0; k < 4; k++) { a0[k] = _mm256_setzero_ps(); a1[k] = _mm256_setzero_ps(); }
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i)));
        const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i + 8)));
        for (int k = 0; k < 4; k++) {
            a0[k] = _mm256_fmadd_ps(_mm256_loadu_ps(x + k * xs + i), w0, a0[k]);
            a1[k] = _mm256_fmadd_ps(_mm256_loadu_ps(x + k * xs + i + 8), w1, a1[k]);
        }
    }
    for (int k = 0; k < 4; k++) {
        alignas(32) float t[8];
        _mm256_store_ps(t, _mm256_add_ps(a0[k], a1[k]));
        float s = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
        for (int j = i; j < n; j++) s += x[k * xs + j] * f16_to_f32(w[j]);
        out[k] = s;
    }
}
#endif

void dot_f16_x4(const float* x, size_t xs, const uint16_t* w, int n, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) { dot_f16_x4_avx2(x, xs, w, n, out); return; }
#endif
    for (int k = 0; k < 4; k++) out[k] = dot_f16(x + k * xs, w, n);
}

#if defined(__x86_64__) || defined(_M_X64)
template <int K>
__attribute__((target("avx2,fma,f16c")))
static void dot_f16_xk_avx2(const float* x, size_t xs, const uint16_t* w, int n, float* out) {
    __m256 a0[K], a1[K];
    for (int k = 0; k < K; k++) { a0[k] = _mm256_setzero_ps(); a1[k] = _mm256_setzero_ps(); }
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i)));
        const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i + 8)));
        for (int k = 0; k < K; k++) {
            a0[k] = _mm256_fmadd_ps(_mm256_loadu_ps(x + k * xs + i), w0, a0[k]);
            a1[k] = _mm256_fmadd_ps(_mm256_loadu_ps(x + k * xs + i + 8), w1, a1[k]);
        }
    }
    for (int k = 0; k < K; k++) {
        alignas(32) float t[8];
        _mm256_store_ps(t, _mm256_add_ps(a0[k], a1[k]));
        float s = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
        for (int j = i; j < n; j++) s += x[k * xs + j] * f16_to_f32(w[j]);
        out[k] = s;
    }
}
#endif

void dot_f16_multi(const float* x, size_t xs, const uint16_t* w, int n, int K, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) {
        switch (K) {
            case 1: out[0] = dot_f16_avx2(x, w, n); return;
            case 2: dot_f16_xk_avx2<2>(x, xs, w, n, out); return;
            case 3: dot_f16_xk_avx2<3>(x, xs, w, n, out); return;
            case 4: dot_f16_x4_avx2(x, xs, w, n, out); return;
            default: break;
        }
    }
#endif
    for (int k = 0; k < K; k++) out[k] = dot_f16(x + k * xs, w, n);
}

#if defined(__x86_64__) || defined(_M_X64)
template <int R>
__attribute__((target("avx2,fma")))
static void rmsnorm_group_avx2(const float* x, const float* w, int wrows, int r0, int n, float eps, float* out) {
    float ss[R];
    const float* xr[R];
    for (int k = 0; k < R; k++) { ss[k] = 0.f; xr[k] = x + (size_t)(r0 + k) * n; }
    // rmsnorm_avx2 (n % 8 == 0) computes the squares with vmulps and adds them one by one in index order (no FMA contraction): same here (the asm keeps the
    // product a separate rounded value, so the compiler cannot fuse it into the add).
    for (int i = 0; i < n; i++)
        for (int k = 0; k < R; k++) { float p = xr[k][i] * xr[k][i]; __asm__("" : "+x"(p)); ss[k] += p; }
    for (int k = 0; k < R; k++) {
        const float inv = 1.0f / std::sqrt(ss[k] / (float)n + eps);
        const __m256 vi = _mm256_set1_ps(inv);
        const float* wk = w + (size_t)((r0 + k) % wrows) * n;
        float* ok = out + (size_t)(r0 + k) * n;
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            const __m256 xv = _mm256_loadu_ps(xr[k] + j), wv = _mm256_loadu_ps(wk + j);
            _mm256_storeu_ps(ok + j, _mm256_mul_ps(_mm256_mul_ps(xv, vi), wv));
        }
        for (; j < n; j++) ok[j] = xr[k][j] * inv * wk[j];
    }
}
#endif

void rmsnorm_rows(const float* x, const float* w, int rows, int wrows, int n, float eps, float* out) {
    int r = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma() && n % 8 == 0) {   // (n % 8 != 0: rmsnorm_avx2 fuses its scalar tail into FMAs, so keep the per-row calls there)
        for (; r + 8 <= rows; r += 8) rmsnorm_group_avx2<8>(x, w, wrows, r, n, eps, out);
        if (rows - r >= 4) { rmsnorm_group_avx2<4>(x, w, wrows, r, n, eps, out); r += 4; }
        if (rows - r >= 2) { rmsnorm_group_avx2<2>(x, w, wrows, r, n, eps, out); r += 2; }
    }
#endif
    for (; r < rows; r++) rmsnorm(x + (size_t)r * n, w + (size_t)(r % wrows) * n, n, eps, out + (size_t)r * n);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static int32_t dot_i8_avx2(const int8_t* x, const int8_t* w, int n) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256i b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
    }
    __m128i lo = _mm256_castsi256_si128(acc), hi = _mm256_extracti128_si256(acc, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    int32_t s = _mm_cvtsi128_si32(lo);
    for (; i < n; i++) s += (int32_t)x[i] * (int32_t)w[i];
    return s;
}
#endif

int32_t dot_i8(const int8_t* x, const int8_t* w, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) return dot_i8_avx2(x, w, n);
#endif
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += (int32_t)x[i] * (int32_t)w[i];
    return s;
}



// ------------------------------------------------------------------ elementwise helpers
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2"))) static void vec_mul_avx2(const float* a, const float* b, int n, float* out) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    for (; i < n; i++) out[i] = a[i] * b[i];
}
__attribute__((target("avx2"))) static void vec_mad_avx2(float* y, const float* u, const float* h, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_mul_ps(_mm256_loadu_ps(u + i), _mm256_loadu_ps(h + i))));
    for (; i < n; i++) y[i] += u[i] * h[i];
}
__attribute__((target("avx2"))) static void vec_acc_i32_avx2(float* o, const int32_t* a, float sc, int n) {
    const __m256 vs = _mm256_set1_ps(sc);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(a + i))), vs);
        _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(o + i), v));
    }
    for (; i < n; i++) o[i] += (float)a[i] * sc;
}
#endif
void vec_mul(const float* a, const float* b, int n, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) { vec_mul_avx2(a, b, n, out); return; }
#endif
    for (int i = 0; i < n; i++) out[i] = a[i] * b[i];
}
void vec_mul_inplace(float* a, const float* b, int n) { vec_mul(a, b, n, a); }
void vec_mad(float* y, const float* u, const float* h, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) { vec_mad_avx2(y, u, h, n); return; }
#endif
    for (int i = 0; i < n; i++) y[i] += u[i] * h[i];
}
void vec_acc_i32(float* o, const int32_t* a, float sc, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) { vec_acc_i32_avx2(o, a, sc, n); return; }
#endif
    for (int i = 0; i < n; i++) o[i] += (float)a[i] * sc;
}

// ------------------------------------------------------------------ head_dots_i8
#if defined(__x86_64__) || defined(_M_X64)
static bool cpu_has_avx512_vnni() {
    static const bool v = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
        if (!(c & (1u << 27)) || !(c & (1u << 28))) return false;
        unsigned xlo, xhi;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        if ((xlo & 0xe6) != 0xe6) return false;
        if (__get_cpuid_max(0, nullptr) < 7) return false;
        __cpuid_count(7, 0, a, b, c, d);
        return (b & (1u << 16)) && (b & (1u << 30)) && (c & (1u << 11));  // AVX512F, BW, VNNI
    }();
    return v;
}

template <int NG>
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void head_dots_vnni_group(const int8_t* w, int rows, int H, const uint8_t* xu, int np, int p0, int32_t* out) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        __m512i acc[4][NG];
        for (int i = 0; i < 4; i++) for (int p = 0; p < NG; p++) acc[i][p] = _mm512_setzero_si512();
        const int8_t* w0 = w + (size_t)r * H;
        for (int k = 0; k < H; k += 64) {
            const __m512i a0 = _mm512_loadu_si512(w0 + k), a1 = _mm512_loadu_si512(w0 + H + k);
            const __m512i a2 = _mm512_loadu_si512(w0 + 2 * (size_t)H + k), a3 = _mm512_loadu_si512(w0 + 3 * (size_t)H + k);
            for (int p = 0; p < NG; p++) {
                const __m512i xv = _mm512_loadu_si512(xu + (size_t)(p0 + p) * H + k);
                acc[0][p] = _mm512_dpbusd_epi32(acc[0][p], xv, a0);
                acc[1][p] = _mm512_dpbusd_epi32(acc[1][p], xv, a1);
                acc[2][p] = _mm512_dpbusd_epi32(acc[2][p], xv, a2);
                acc[3][p] = _mm512_dpbusd_epi32(acc[3][p], xv, a3);
            }
        }
        for (int i = 0; i < 4; i++) for (int p = 0; p < NG; p++) out[(size_t)(r + i) * np + p0 + p] = _mm512_reduce_add_epi32(acc[i][p]);
    }
    for (; r < rows; r++) {
        __m512i acc[NG];
        for (int p = 0; p < NG; p++) acc[p] = _mm512_setzero_si512();
        const int8_t* w0 = w + (size_t)r * H;
        for (int k = 0; k < H; k += 64) {
            const __m512i a0 = _mm512_loadu_si512(w0 + k);
            for (int p = 0; p < NG; p++) acc[p] = _mm512_dpbusd_epi32(acc[p], _mm512_loadu_si512(xu + (size_t)(p0 + p) * H + k), a0);
        }
        for (int p = 0; p < NG; p++) out[(size_t)r * np + p0 + p] = _mm512_reduce_add_epi32(acc[p]);
    }
}

__attribute__((target("avx2")))
static void head_dots_avx2(const int8_t* w, int rows, int H, const uint8_t* xu, int np, int32_t* out) {
    for (int r = 0; r < rows; r++) {
        const int8_t* wr = w + (size_t)r * H;
        for (int p = 0; p < np; p++) {
            const uint8_t* x = xu + (size_t)p * H;
            __m256i acc = _mm256_setzero_si256();
            for (int i = 0; i + 16 <= H; i += 16) {
                __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
                __m256i b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(wr + i)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
            }
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
            int32_t s = _mm_cvtsi128_si32(lo);
            for (int i = H & ~15; i < H; i++) s += (int32_t)x[i] * (int32_t)wr[i];
            out[(size_t)r * np + p] = s;
        }
    }
}
#endif

void head_dots_i8(const int8_t* w, int rows, int H, const uint8_t* xu, int np, int32_t* out) {
#if defined(__aarch64__)
    if ((H % 16) == 0) {  // sdot on (xu ^ 0x80) as int8, then add back 128 * row sum so the result is sum(xu * w)
        const uint8x16_t flip = vdupq_n_u8(0x80);
        const int8x16_t ones = vdupq_n_s8(1);
        for (int r = 0; r < rows; r++) {
            const int8_t* wr = w + (size_t)r * H;
            int32x4_t sw4 = vdupq_n_s32(0);
            for (int k = 0; k < H; k += 16) sw4 = vdotq_s32(sw4, ones, vld1q_s8(wr + k));
            const int32_t sw = vaddvq_s32(sw4);
            for (int p = 0; p < np; p++) {
                const uint8_t* x = xu + (size_t)p * H;
                int32x4_t a = vdupq_n_s32(0);
                for (int k = 0; k < H; k += 16)
                    a = vdotq_s32(a, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(x + k), flip)), vld1q_s8(wr + k));
                out[(size_t)r * np + p] = vaddvq_s32(a) + 128 * sw;
            }
        }
        return;
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx512_vnni() && (H % 64) == 0) {
        int p0 = 0;
        for (; p0 + 4 <= np; p0 += 4) head_dots_vnni_group<4>(w, rows, H, xu, np, p0, out);
        if (np - p0 == 3) head_dots_vnni_group<3>(w, rows, H, xu, np, p0, out);
        else if (np - p0 == 2) head_dots_vnni_group<2>(w, rows, H, xu, np, p0, out);
        else if (np - p0 == 1) head_dots_vnni_group<1>(w, rows, H, xu, np, p0, out);
        return;
    }
    if (cpu_has_f16c_fma()) { head_dots_avx2(w, rows, H, xu, np, out); return; }
#endif
    for (int r = 0; r < rows; r++)
        for (int p = 0; p < np; p++) {
            int32_t s = 0;
            for (int i = 0; i < H; i++) s += (int32_t)xu[(size_t)p * H + i] * (int32_t)w[(size_t)r * H + i];
            out[(size_t)r * np + p] = s;
        }
}

#if defined(__x86_64__) || defined(_M_X64)
template <int NP>
__attribute__((target("avx2")))
static void head_dots_s8_avx2_np(const int8_t* w, int rows, int H, const int8_t* xs, int np, int32_t* out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = 0; r < rows; r++) {
        const int8_t* wr = w + (size_t)r * H;
        __m256i acc[NP];
        for (int p = 0; p < NP; p++) acc[p] = _mm256_setzero_si256();
        int k = 0;
        for (; k + 32 <= H; k += 32) {
            const __m256i wv = _mm256_loadu_si256((const __m256i*)(wr + k));
            const __m256i aw = _mm256_abs_epi8(wv);
            for (int p = 0; p < NP; p++) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(xs + (size_t)p * H + k));
                acc[p] = _mm256_add_epi32(acc[p], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wv)), ones16));
            }
        }
        for (int p = 0; p < NP; p++) {
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc[p]), _mm256_extracti128_si256(acc[p], 1));
            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
            int32_t s = _mm_cvtsi128_si32(lo);
            for (int i = k; i < H; i++) s += (int32_t)xs[(size_t)p * H + i] * (int32_t)wr[i];
            out[(size_t)r * np + p] = s;
        }
    }
}
#endif

bool head_dots_s8(const int8_t* w, int rows, int H, const int8_t* xs, int np, int32_t* out) {
    if (dgs().on) __atomic_fetch_add(&dgs().head_s8_calls, 1L, __ATOMIC_RELAXED);
#if defined(__x86_64__) || defined(_M_X64)
    if (!cpu_has_f16c_fma() || np < 1 || np > 8) return false;
    switch (np) {
        case 1: head_dots_s8_avx2_np<1>(w, rows, H, xs, np, out); break;
        case 2: head_dots_s8_avx2_np<2>(w, rows, H, xs, np, out); break;
        case 3: head_dots_s8_avx2_np<3>(w, rows, H, xs, np, out); break;
        case 4: head_dots_s8_avx2_np<4>(w, rows, H, xs, np, out); break;
        case 5: head_dots_s8_avx2_np<5>(w, rows, H, xs, np, out); break;
        case 6: head_dots_s8_avx2_np<6>(w, rows, H, xs, np, out); break;
        case 7: head_dots_s8_avx2_np<7>(w, rows, H, xs, np, out); break;
        default: head_dots_s8_avx2_np<8>(w, rows, H, xs, np, out); break;
    }
    return true;
#else
    return false;
#endif
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static float dot_f32_i8_avx2(const float* x, const int8_t* q, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + i))));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + i + 8))));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), q0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), q1, a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    alignas(32) float t[8];
    _mm256_store_ps(t, a0);
    float s = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
    for (; i < n; i++) s += x[i] * (float)q[i];
    return s;
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static float dot_f32_i8_blocks_avx2(const float* x, const int8_t* q, const float* sc, int block, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (int i = 0, b = 0, j = 0; i < n; i += 16) {
        if (j == block) { j = 0; b++; }
        j += 16;
        const __m256 s = _mm256_set1_ps(sc[b]);   // block % 16 == 0: both halves share the scale
        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + i))));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + i + 8))));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_mul_ps(q0, s), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_mul_ps(q1, s), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    alignas(32) float t[8];
    _mm256_store_ps(t, a0);
    return ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static void axpy_i8_blocks_avx2(float* y, float w, const int8_t* q, const float* sc, int block, int n) {
    for (int b = 0; b * block < n; b++) {
        const __m256 ws = _mm256_set1_ps(w * sc[b]);
        for (int i = b * block; i < (b + 1) * block; i += 8) {
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + i))));
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(qf, ws, _mm256_loadu_ps(y + i)));
        }
    }
}
#endif

void axpy_i8_blocks(float* y, float w, const int8_t* q, const float* sc, int block, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if ((block % 8) == 0 && (n % block) == 0 && cpu_has_f16c_fma()) { axpy_i8_blocks_avx2(y, w, q, sc, block, n); return; }
#endif
    for (int b = 0; b < n / block; b++) {
        const float ww = w * sc[b];
        for (int i = b * block; i < (b + 1) * block; i++) y[i] += ww * (float)q[i];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
template <int G>
__attribute__((target("avx2,fma")))
static void axpy_i8_blocks_multi_t(float* ybase, int hd, const float* w,
                                   const int8_t* q, const float* sc, int block, int n) {
    for (int b = 0; b * block < n; b++) {
        __m256 ws[G];
#pragma GCC unroll 16
        for (int h = 0; h < G; h++) ws[h] = _mm256_set1_ps(w[h] * sc[b]);
        for (int i = b * block; i < (b + 1) * block; i += 8) {
            const __m256 qf = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + i))));
#pragma GCC unroll 16
            for (int h = 0; h < G; h++) {
                float* y = ybase + (size_t)h * hd + i;
                _mm256_storeu_ps(y, _mm256_fmadd_ps(qf, ws[h], _mm256_loadu_ps(y)));
            }
        }
    }
}
#endif

void axpy_i8_blocks_multi(float* ybase, int hd, const float* w, const int8_t* q,
                          const float* sc, int block, int n, int G) {
#if defined(__x86_64__) || defined(_M_X64)
    if ((block % 8) == 0 && (n % block) == 0 && cpu_has_f16c_fma()) {
        switch (G) {
            case 2:  axpy_i8_blocks_multi_t<2>(ybase, hd, w, q, sc, block, n); return;
            case 4:  axpy_i8_blocks_multi_t<4>(ybase, hd, w, q, sc, block, n); return;
            case 8:  axpy_i8_blocks_multi_t<8>(ybase, hd, w, q, sc, block, n); return;
            case 16: axpy_i8_blocks_multi_t<16>(ybase, hd, w, q, sc, block, n); return;
            default: break;
        }
    }
#endif
    for (int h = 0; h < G; h++) axpy_i8_blocks(ybase + (size_t)h * hd, w[h], q, sc, block, n);
}

float dot_f32_i8_blocks(const float* x, const int8_t* q, const float* sc, int block, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if ((block % 16) == 0 && (n % block) == 0 && cpu_has_f16c_fma()) return dot_f32_i8_blocks_avx2(x, q, sc, block, n);
#endif
    float s = 0.f;
    for (int b = 0; b < n / block; b++) s += dot_f32_i8(x + b * block, q + b * block, block) * sc[b];
    return s;
}

#if defined(__x86_64__) || defined(_M_X64)
// Dot GH query heads against one already-dequantised K row.  The accumulation
// and horizontal reduction mirror dot_f32_i8_blocks_avx2 exactly.
template <int GH>
__attribute__((target("avx2,fma")))
static void dot_kf_group_avx2(const float* xbase, int xstride, const float* kf,
                              int n, float* out) {
    __m256 a0[GH], a1[GH];
#pragma GCC unroll 4
    for (int h = 0; h < GH; h++) { a0[h] = _mm256_setzero_ps(); a1[h] = _mm256_setzero_ps(); }
    for (int i = 0; i < n; i += 16) {
        const __m256 k0 = _mm256_loadu_ps(kf + i);
        const __m256 k1 = _mm256_loadu_ps(kf + i + 8);
#pragma GCC unroll 4
        for (int h = 0; h < GH; h++) {
            const float* x = xbase + (size_t)h * xstride + i;
            a0[h] = _mm256_fmadd_ps(_mm256_loadu_ps(x), k0, a0[h]);
            a1[h] = _mm256_fmadd_ps(_mm256_loadu_ps(x + 8), k1, a1[h]);
        }
    }
    alignas(32) float t[8];
#pragma GCC unroll 4
    for (int h = 0; h < GH; h++) {
        _mm256_store_ps(t, _mm256_add_ps(a0[h], a1[h]));
        out[h] = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
    }
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static void dot_f32_i8_blocks_multi_avx2(const float* xbase, int xstride, const int8_t* q,
                                         const float* sc, int block, int n, int G, float* out) {
    alignas(32) float kf[1024];
    int b = 0, j = 0;
    for (int i = 0; i < n; i += 16) {
        if (j == block) { j = 0; b++; }
        j += 16;
        const __m256 s = _mm256_set1_ps(sc[b]);
        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
            _mm_loadl_epi64((const __m128i*)(q + i))));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
            _mm_loadl_epi64((const __m128i*)(q + i + 8))));
        _mm256_storeu_ps(kf + i, _mm256_mul_ps(q0, s));
        _mm256_storeu_ps(kf + i + 8, _mm256_mul_ps(q1, s));
    }
    int h = 0;
    for (; h + 4 <= G; h += 4)
        dot_kf_group_avx2<4>(xbase + (size_t)h * xstride, xstride, kf, n, out + h);
    for (; h < G; h++)
        dot_kf_group_avx2<1>(xbase + (size_t)h * xstride, xstride, kf, n, out + h);
}
#endif

void dot_f32_i8_blocks_multi(const float* xbase, int xstride, const int8_t* q,
                             const float* sc, int block, int n, int G, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if ((block % 16) == 0 && (n % block) == 0 && n <= 1024 && cpu_has_f16c_fma()) {
        dot_f32_i8_blocks_multi_avx2(xbase, xstride, q, sc, block, n, G, out);
        return;
    }
#endif
    for (int h = 0; h < G; h++)
        out[h] = dot_f32_i8_blocks(xbase + (size_t)h * xstride, q, sc, block, n);
}

float dot_f32_i8(const float* x, const int8_t* q, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) return dot_f32_i8_avx2(x, q, n);
#endif
#if defined(__aarch64__)
    {
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            int8x16_t v = vld1q_s8(q + i);
            int16x8_t l = vmovl_s8(vget_low_s8(v)), h = vmovl_s8(vget_high_s8(v));
            a0 = vfmaq_f32(a0, vld1q_f32(x + i), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))));
            a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l))));
            a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))));
            a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h))));
        }
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; i < n; i++) s += x[i] * (float)q[i];
        return s;
    }
#endif
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += x[i] * (float)q[i];
        s1 += x[i + 1] * (float)q[i + 1];
        s2 += x[i + 2] * (float)q[i + 2];
        s3 += x[i + 3] * (float)q[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += x[i] * (float)q[i];
    return s;
}

// ------------------------------------------------------------------ grouped-query attention chunk (head_dim 128, int8 KV, 8 scales of 16 dims)
#if defined(__x86_64__) || defined(_M_X64)
// o[GH heads][16 dims] += sum_j w[j][h] * v[j][16 dims]   (v: dequantised float rows of stride 128, w: [nj][8] weights)
template <int GH, int HD>
__attribute__((target("avx2,fma")))
static inline void attn_v_accum(float* accl, int hg, const float* vf, const float* wt, int nj) {
    for (int db = 0; db < HD / 16; db++) {
        __m256 a0[GH], a1[GH];
        for (int h = 0; h < GH; h++) { a0[h] = _mm256_loadu_ps(accl + (size_t)(hg + h) * HD + db * 16); a1[h] = _mm256_loadu_ps(accl + (size_t)(hg + h) * HD + db * 16 + 8); }
        for (int j = 0; j < nj; j++) {
            const __m256 v0 = _mm256_loadu_ps(vf + (size_t)j * HD + db * 16), v1 = _mm256_loadu_ps(vf + (size_t)j * HD + db * 16 + 8);
            for (int h = 0; h < GH; h++) {
                const __m256 w = _mm256_broadcast_ss(wt + (size_t)j * 8 + hg + h);
                a0[h] = _mm256_fmadd_ps(w, v0, a0[h]);
                a1[h] = _mm256_fmadd_ps(w, v1, a1[h]);
            }
        }
        for (int h = 0; h < GH; h++) { _mm256_storeu_ps(accl + (size_t)(hg + h) * HD + db * 16, a0[h]); _mm256_storeu_ps(accl + (size_t)(hg + h) * HD + db * 16 + 8, a1[h]); }
    }
}

template <int G, int HD>
__attribute__((target("avx2,fma")))
static void attn_chunk_avx2(const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float* m, float* l, float* acc, float* scratch) {
    float* sc = scratch;                       // [n][8] scores, later exp weights
    float* vf = scratch + (size_t)n * 8;       // [32][HD] dequantised V rows
    constexpr int NB = HD / 16;                // scales per row (one per 16 dims)
    const __m256 z = _mm256_setzero_ps();
    for (int j = 0; j < n; j++) {
        const int8_t* kr = k8 + (size_t)j * HD;
        const float* ksj = ks + (size_t)j * NB;
        __m256 a[8];
        for (int h = 0; h < 8; h++) a[h] = z;
        for (int b = 0; b < NB; b++) {
            const __m256 s = _mm256_broadcast_ss(ksj + b);
            for (int u = 0; u < 2; u++) {
                const int g = b * 2 + u;
                const __m256 kf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kr + g * 8)))), s);
                for (int h = 0; h < G; h++) a[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q + (size_t)h * HD + g * 8), kf, a[h]);
            }
        }
        const __m256 t0 = _mm256_hadd_ps(a[0], a[1]), t1 = _mm256_hadd_ps(a[2], a[3]), t2 = _mm256_hadd_ps(a[4], a[5]), t3 = _mm256_hadd_ps(a[6], a[7]);
        const __m256 u0 = _mm256_hadd_ps(t0, t1), u1 = _mm256_hadd_ps(t2, t3);
        const __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(u0), _mm256_extractf128_ps(u0, 1));
        const __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(u1), _mm256_extractf128_ps(u1, 1));
        _mm256_storeu_ps(sc + (size_t)j * 8, _mm256_set_m128(r1, r0));
    }
    __m256 mx = _mm256_set1_ps(-INFINITY);
    for (int j = 0; j < n; j++) mx = _mm256_max_ps(mx, _mm256_loadu_ps(sc + (size_t)j * 8));
    __m256 sum = z;
    for (int j = 0; j < n; j++) {
        const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(sc + (size_t)j * 8), mx));
        _mm256_storeu_ps(sc + (size_t)j * 8, e);
        sum = _mm256_add_ps(sum, e);
    }
    alignas(32) float mt[8], st[8];
    _mm256_store_ps(mt, mx);
    _mm256_store_ps(st, sum);
    for (int h = 0; h < G; h++) { m[h] = mt[h]; l[h] = st[h]; }
    float accl[G * HD];
    for (int i = 0; i < G * HD; i++) accl[i] = 0.f;
    for (int j0 = 0; j0 < n; j0 += 32) {
        const int nj = std::min(32, n - j0);
        for (int jj = 0; jj < nj; jj++) {
            const int8_t* vr = v8 + (size_t)(j0 + jj) * HD;
            const float* vsj = vs + (size_t)(j0 + jj) * NB;
            for (int b = 0; b < NB; b++) {
                const __m256 s = _mm256_broadcast_ss(vsj + b);
                for (int u = 0; u < 2; u++) {
                    const int g = b * 2 + u;
                    _mm256_storeu_ps(vf + (size_t)jj * HD + g * 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vr + g * 8)))), s));
                }
            }
        }
        const float* wt = sc + (size_t)j0 * 8;
        if (G >= 4) { for (int hg = 0; hg + 4 <= G; hg += 4) attn_v_accum<4, HD>(accl, hg, vf, wt, nj); }
        else if (G == 2) attn_v_accum<2, HD>(accl, 0, vf, wt, nj);
        else attn_v_accum<1, HD>(accl, 0, vf, wt, nj);
    }
    for (int i = 0; i < G * HD; i++) acc[i] = accl[i];
}

template <int G, int HD>
__attribute__((target("avx2,fma")))
static void attn_chunk_batch_avx2(int bt, const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float* m, float* l, float* acc, float* scratch) {
    float* sc = scratch;                               // [bt][n][8] scores, later exp weights
    float* vf = scratch + (size_t)bt * n * 8;          // [32][HD] dequantised V rows
    constexpr int NB = HD / 16;
    const __m256 z = _mm256_setzero_ps();
    alignas(32) float kf_buf[HD];
    for (int j = 0; j < n; j++) {
        const int8_t* kr = k8 + (size_t)j * HD;
        const float* ksj = ks + (size_t)j * NB;
        for (int b = 0; b < NB; b++) {
            const __m256 s = _mm256_broadcast_ss(ksj + b);
            for (int u = 0; u < 2; u++) {
                const int g = b * 2 + u;
                const __m256 kf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kr + g * 8)))), s);
                _mm256_storeu_ps(kf_buf + g * 8, kf);
            }
        }
        for (int t = 0; t < bt; t++) {
            const float* qt = q + (size_t)t * G * HD;
            __m256 a[8];
            for (int h = 0; h < 8; h++) a[h] = z;
            for (int g = 0; g < 2 * NB; g++) {
                const __m256 kf = _mm256_loadu_ps(kf_buf + g * 8);
                for (int h = 0; h < G; h++) a[h] = _mm256_fmadd_ps(_mm256_loadu_ps(qt + (size_t)h * HD + g * 8), kf, a[h]);
            }
            const __m256 t0 = _mm256_hadd_ps(a[0], a[1]), t1 = _mm256_hadd_ps(a[2], a[3]), t2 = _mm256_hadd_ps(a[4], a[5]), t3 = _mm256_hadd_ps(a[6], a[7]);
            const __m256 u0 = _mm256_hadd_ps(t0, t1), u1 = _mm256_hadd_ps(t2, t3);
            const __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(u0), _mm256_extractf128_ps(u0, 1));
            const __m128 r1 = _mm_add_ps(_mm256_castps256_ps128(u1), _mm256_extractf128_ps(u1, 1));
            _mm256_storeu_ps(sc + ((size_t)t * n + j) * 8, _mm256_set_m128(r1, r0));
        }
    }
    for (int t = 0; t < bt; t++) {
        float* sct = sc + (size_t)t * n * 8;
        __m256 mx = _mm256_set1_ps(-INFINITY);
        for (int j = 0; j < n; j++) mx = _mm256_max_ps(mx, _mm256_loadu_ps(sct + (size_t)j * 8));
        __m256 sum = z;
        for (int j = 0; j < n; j++) {
            const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(sct + (size_t)j * 8), mx));
            _mm256_storeu_ps(sct + (size_t)j * 8, e);
            sum = _mm256_add_ps(sum, e);
        }
        alignas(32) float mt[8], st[8];
        _mm256_store_ps(mt, mx);
        _mm256_store_ps(st, sum);
        for (int h = 0; h < G; h++) { m[t * 8 + h] = mt[h]; l[t * 8 + h] = st[h]; }
    }
    std::memset(acc, 0, (size_t)bt * G * HD * sizeof(float));
    for (int j0 = 0; j0 < n; j0 += 32) {
        const int nj = std::min(32, n - j0);
        for (int jj = 0; jj < nj; jj++) {
            const int8_t* vr = v8 + (size_t)(j0 + jj) * HD;
            const float* vsj = vs + (size_t)(j0 + jj) * NB;
            for (int b = 0; b < NB; b++) {
                const __m256 s = _mm256_broadcast_ss(vsj + b);
                for (int u = 0; u < 2; u++) {
                    const int g = b * 2 + u;
                    _mm256_storeu_ps(vf + (size_t)jj * HD + g * 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vr + g * 8)))), s));
                }
            }
        }
        for (int t = 0; t < bt; t++) {
            const float* wt = sc + ((size_t)t * n + j0) * 8;
            float* accl = acc + (size_t)t * G * HD;
            if (G >= 4) { for (int hg = 0; hg + 4 <= G; hg += 4) attn_v_accum<4, HD>(accl, hg, vf, wt, nj); }
            else if (G == 2) attn_v_accum<2, HD>(accl, 0, vf, wt, nj);
            else attn_v_accum<1, HD>(accl, 0, vf, wt, nj);
        }
    }
}
#endif

// ------------------------------------------------------------------ exp_42: bit-identical prefill attention for head_dim 256, int8 KV with one scale per 16 dims
// Same arithmetic, per (token, head), as the generic path of Transformer::attention (dot_f32_i8_blocks_avx2 -> * scale -> softmax_inplace -> axpy_i8_blocks_avx2 in key order),
// but the G query heads of a KV head are processed together so every K / V row is dequantised once per 4 heads instead of once per head, and the V weights w * vscale
// are precomputed per 32-key block. Every output element sees exactly the operations (and the order) of the old path, so the result is bit-identical.
#if defined(__x86_64__) || defined(_M_X64)
template <int NH>
__attribute__((target("avx2,fma")))
static void attn_exact_scores(const float* q, const int8_t* k8, const float* ks, int n, float scale, float* S, int ldS) {
    for (int j = 0; j < n; j++) {
        const int8_t* kr = k8 + (size_t)j * 256;
        const float* ksj = ks + (size_t)j * 16;
        __m256 a0[NH], a1[NH];
        for (int h = 0; h < NH; h++) { a0[h] = _mm256_setzero_ps(); a1[h] = _mm256_setzero_ps(); }
        for (int b = 0; b < 16; b++) {
            const __m256 s = _mm256_set1_ps(ksj[b]);
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kr + 16 * b))));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kr + 16 * b + 8))));
            const __m256 kf0 = _mm256_mul_ps(q0, s), kf1 = _mm256_mul_ps(q1, s);
            for (int h = 0; h < NH; h++) {
                a0[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q + (size_t)h * 256 + 16 * b), kf0, a0[h]);
                a1[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q + (size_t)h * 256 + 16 * b + 8), kf1, a1[h]);
            }
        }
        for (int h = 0; h < NH; h++) {
            alignas(32) float t[8];
            _mm256_store_ps(t, _mm256_add_ps(a0[h], a1[h]));
            S[(size_t)h * ldS + j] = (((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]))) * scale;
        }
    }
}

template <int NH>
__attribute__((target("avx2,fma")))
static void attn_exact_pv(const float* P, int ldP, const int8_t* v8, const float* vs, int n, float* out, float* wsb) {
    alignas(32) float acc[NH][256];
    std::memset(acc, 0, sizeof acc);
    alignas(32) float vsT[16][32];
    for (int jb = 0; jb < n; jb += 32) {
        const int nj = std::min(32, n - jb);
        for (int jj = 0; jj < nj; jj++) for (int b = 0; b < 16; b++) vsT[b][jj] = vs[(size_t)(jb + jj) * 16 + b];
        for (int h = 0; h < NH; h++)
            for (int b = 0; b < 16; b++) {
                float* w = wsb + ((size_t)h * 16 + b) * 32;
                const float* pw = P + (size_t)h * ldP + jb;
                for (int jj = 0; jj < nj; jj++) w[jj] = pw[jj] * vsT[b][jj];   // == w * sc[b] of axpy_i8_blocks
            }
        for (int b = 0; b < 16; b++) {
            __m256 a0[NH], a1[NH];
            for (int h = 0; h < NH; h++) { a0[h] = _mm256_load_ps(&acc[h][16 * b]); a1[h] = _mm256_load_ps(&acc[h][16 * b + 8]); }
            for (int jj = 0; jj < nj; jj++) {
                const int8_t* vr = v8 + (size_t)(jb + jj) * 256 + 16 * b;
                const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)vr)));
                const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vr + 8))));
                for (int h = 0; h < NH; h++) {
                    const __m256 ws = _mm256_broadcast_ss(wsb + ((size_t)h * 16 + b) * 32 + jj);
                    a0[h] = _mm256_fmadd_ps(v0, ws, a0[h]);
                    a1[h] = _mm256_fmadd_ps(v1, ws, a1[h]);
                }
            }
            for (int h = 0; h < NH; h++) { _mm256_store_ps(&acc[h][16 * b], a0[h]); _mm256_store_ps(&acc[h][16 * b + 8], a1[h]); }
        }
    }
    std::memcpy(out, acc, sizeof acc);
}
#endif

bool attn_exact_hd256(int G, const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float scale, float* out, std::vector<float>& scratch) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!cpu_has_f16c_fma() || n <= 0 || G < 1 || G > 8) return false;
    scratch.resize((size_t)G * n + 4 * 16 * 32 + 64);
    float* S = scratch.data();
    float* wsb = S + (size_t)G * n;
    for (int h0 = 0; h0 < G; h0 += 4) {
        const int nh = std::min(4, G - h0);
        const float* qh = q + (size_t)h0 * 256;
        float* Sh = S + (size_t)h0 * n;
        switch (nh) {
            case 1: attn_exact_scores<1>(qh, k8, ks, n, scale, Sh, n); break;
            case 2: attn_exact_scores<2>(qh, k8, ks, n, scale, Sh, n); break;
            case 3: attn_exact_scores<3>(qh, k8, ks, n, scale, Sh, n); break;
            default: attn_exact_scores<4>(qh, k8, ks, n, scale, Sh, n); break;
        }
        for (int h = 0; h < nh; h++) softmax_inplace(Sh + (size_t)h * n, n);
        float* oh = out + (size_t)h0 * 256;
        switch (nh) {
            case 1: attn_exact_pv<1>(Sh, n, v8, vs, n, oh, wsb); break;
            case 2: attn_exact_pv<2>(Sh, n, v8, vs, n, oh, wsb); break;
            case 3: attn_exact_pv<3>(Sh, n, v8, vs, n, oh, wsb); break;
            default: attn_exact_pv<4>(Sh, n, v8, vs, n, oh, wsb); break;
        }
    }
    return true;
#else
    (void)G; (void)q; (void)k8; (void)ks; (void)v8; (void)vs; (void)n; (void)scale; (void)out; (void)scratch;
    return false;
#endif
}

// ------------------------------------------------------------------ v7b: head-subgroup kernel for the dense hd256 / int8-KV attention (VELTRA_V7B_ATTN)
// Per (token, head) EXACTLY the arithmetic of the generic path of Transformer::attention: score(j) = dot_f32_i8_blocks_avx2 (two 8-wide accumulators, 16 dims per
// step in dim order, same horizontal reduction) * scale; softmax_inplace over all n scores; out[d] = fma over j in ascending order of v8[j][d] * (p[j] * vs[j][d/16]),
// starting from +0. What differs is only which INDEPENDENT accumulators are in flight together: NH heads share every dequantised K / V value, and when NH is small the
// kernel also interleaves NJ keys (scores) or NB 16-dim blocks (values) so the FMA units are not stalled on the latency of 2 * NH dependency chains.
#if defined(__x86_64__) || defined(_M_X64)
// key jj of this step is KV row row[jj]; its score goes to S[h * ldS + jj].
template <int NH, int NJ>
__attribute__((target("avx2,fma"), always_inline))
static inline void v7b_score_keys(const float* q, const int8_t* k8, const float* ks, const int* row, float scale, float* S, int ldS) {
    __m256 a0[NH][NJ], a1[NH][NJ];
#pragma GCC unroll 4
    for (int h = 0; h < NH; h++)
#pragma GCC unroll 4
        for (int jj = 0; jj < NJ; jj++) { a0[h][jj] = _mm256_setzero_ps(); a1[h][jj] = _mm256_setzero_ps(); }
    for (int b = 0; b < 16; b++) {
        __m256 kf0[NJ], kf1[NJ];
#pragma GCC unroll 4
        for (int jj = 0; jj < NJ; jj++) {
            const int8_t* kr = k8 + (size_t)row[jj] * 256 + 16 * b;
            const __m256 s = _mm256_broadcast_ss(ks + (size_t)row[jj] * 16 + b);
            kf0[jj] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)kr))), s);
            kf1[jj] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kr + 8)))), s);
        }
#pragma GCC unroll 4
        for (int h = 0; h < NH; h++) {
            const __m256 x0 = _mm256_loadu_ps(q + (size_t)h * 256 + 16 * b);
            const __m256 x1 = _mm256_loadu_ps(q + (size_t)h * 256 + 16 * b + 8);
#pragma GCC unroll 4
            for (int jj = 0; jj < NJ; jj++) {
                a0[h][jj] = _mm256_fmadd_ps(x0, kf0[jj], a0[h][jj]);
                a1[h][jj] = _mm256_fmadd_ps(x1, kf1[jj], a1[h][jj]);
            }
        }
    }
#pragma GCC unroll 4
    for (int h = 0; h < NH; h++)
#pragma GCC unroll 4
        for (int jj = 0; jj < NJ; jj++) {
            alignas(32) float t[8];
            _mm256_store_ps(t, _mm256_add_ps(a0[h][jj], a1[h][jj]));
            S[(size_t)h * ldS + jj] = (((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]))) * scale;
        }
}

// software prefetch of one 256-byte KV row + its 16 scales (scattered QSA selections only; a hint, no numeric effect)
static inline void v7b_prefetch_row(const int8_t* r8, const float* s) {
    __builtin_prefetch(r8, 0, 1); __builtin_prefetch(r8 + 64, 0, 1); __builtin_prefetch(r8 + 128, 0, 1); __builtin_prefetch(r8 + 192, 0, 1);
    __builtin_prefetch(s, 0, 1);
}
constexpr int kV7bPf = 32;   // prefetch distance in keys, as QSA_PF

// NB must divide 16.  P[h][j] = softmax weights (stride ldP); wsb = scratch of NH * 32 * 16 floats.  Key j is KV row sel[j] (sel == nullptr: row j).
template <int NH, int NB>
__attribute__((target("avx2,fma")))
static void v7b_pv(const float* P, int ldP, const int8_t* v8, const float* vs, const int* sel, int n, float* out, float* wsb) {
    static_assert(16 % NB == 0, "NB");
    alignas(32) float acc[NH][256];
    std::memset(acc, 0, sizeof acc);
    for (int jb = 0; jb < n; jb += 32) {
        const int nj = std::min(32, n - jb);
        int row[32];
        for (int jj = 0; jj < nj; jj++) row[jj] = sel ? sel[jb + jj] : jb + jj;
        if (sel)
            for (int j = jb + kV7bPf; j < std::min(n, jb + kV7bPf + 32); j++) v7b_prefetch_row(v8 + (size_t)sel[j] * 256, vs + (size_t)sel[j] * 16);
        for (int h = 0; h < NH; h++)
            for (int jj = 0; jj < nj; jj++) {
                const __m256 p = _mm256_broadcast_ss(P + (size_t)h * ldP + jb + jj);
                float* w = wsb + ((size_t)h * 32 + jj) * 16;
                _mm256_storeu_ps(w, _mm256_mul_ps(p, _mm256_loadu_ps(vs + (size_t)row[jj] * 16)));          // == w * sc[b] of axpy_i8_blocks
                _mm256_storeu_ps(w + 8, _mm256_mul_ps(p, _mm256_loadu_ps(vs + (size_t)row[jj] * 16 + 8)));
            }
        for (int b0 = 0; b0 < 16; b0 += NB) {
            __m256 a0[NH][NB], a1[NH][NB];
#pragma GCC unroll 4
            for (int h = 0; h < NH; h++)
#pragma GCC unroll 4
                for (int u = 0; u < NB; u++) { a0[h][u] = _mm256_load_ps(&acc[h][16 * (b0 + u)]); a1[h][u] = _mm256_load_ps(&acc[h][16 * (b0 + u) + 8]); }
            for (int jj = 0; jj < nj; jj++) {
                const int8_t* vr = v8 + (size_t)row[jj] * 256 + 16 * b0;
#pragma GCC unroll 4
                for (int u = 0; u < NB; u++) {
                    const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vr + 16 * u))));
                    const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vr + 16 * u + 8))));
#pragma GCC unroll 4
                    for (int h = 0; h < NH; h++) {
                        const __m256 ws = _mm256_broadcast_ss(wsb + ((size_t)h * 32 + jj) * 16 + b0 + u);
                        a0[h][u] = _mm256_fmadd_ps(v0, ws, a0[h][u]);
                        a1[h][u] = _mm256_fmadd_ps(v1, ws, a1[h][u]);
                    }
                }
            }
#pragma GCC unroll 4
            for (int h = 0; h < NH; h++)
#pragma GCC unroll 4
                for (int u = 0; u < NB; u++) { _mm256_store_ps(&acc[h][16 * (b0 + u)], a0[h][u]); _mm256_store_ps(&acc[h][16 * (b0 + u) + 8], a1[h][u]); }
        }
    }
    std::memcpy(out, acc, sizeof acc);
}

template <int NH, int NJ, int NB>
__attribute__((target("avx2,fma")))
static void v7b_attn_heads(const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, const int* sel, int n, float scale, float* out, float* S, float* wsb) {
    int j = 0;
    for (; j + NJ <= n; j += NJ) {
        int row[NJ];
        for (int jj = 0; jj < NJ; jj++) row[jj] = sel ? sel[j + jj] : j + jj;
        if (sel)
            for (int jj = 0; jj < NJ; jj++) if (j + jj + kV7bPf < n) { const int p = sel[j + jj + kV7bPf]; v7b_prefetch_row(k8 + (size_t)p * 256, ks + (size_t)p * 16); }
        v7b_score_keys<NH, NJ>(q, k8, ks, row, scale, S + j, n);
    }
    for (; j < n; j++) {
        const int row = sel ? sel[j] : j;
        v7b_score_keys<NH, 1>(q, k8, ks, &row, scale, S + j, n);
    }
    for (int h = 0; h < NH; h++) softmax_inplace(S + (size_t)h * n, n);
    v7b_pv<NH, NB>(S, n, v8, vs, sel, n, out, wsb);
}
#endif

bool attn_v7b_hd256(int nh, const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float scale, float* out, std::vector<float>& scratch, const int* sel) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!cpu_has_f16c_fma() || n <= 0 || nh < 1 || nh > 4) return false;
    const size_t need = (size_t)nh * n + 4 * 32 * 16;
    if (scratch.size() < need) scratch.resize(need + 4096);
    float* S = scratch.data();
    float* wsb = S + (size_t)nh * n;
    switch (nh) {
        case 1: v7b_attn_heads<1, 3, 4>(q, k8, ks, v8, vs, sel, n, scale, out, S, wsb); break;
        case 2: v7b_attn_heads<2, 2, 2>(q, k8, ks, v8, vs, sel, n, scale, out, S, wsb); break;
        case 3: v7b_attn_heads<3, 1, 1>(q, k8, ks, v8, vs, sel, n, scale, out, S, wsb); break;
        default: v7b_attn_heads<4, 1, 1>(q, k8, ks, v8, vs, sel, n, scale, out, S, wsb); break;
    }
    return true;
#else
    (void)nh; (void)q; (void)k8; (void)ks; (void)v8; (void)vs; (void)n; (void)scale; (void)out; (void)scratch; (void)sel;
    return false;
#endif
}

bool attn_gqa_chunk_hd(int HD, int G, const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float* m, float* l, float* acc, float* scratch) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!cpu_has_f16c_fma() || n <= 0) return false;
    if (HD == 128) switch (G) {
        case 1: attn_chunk_avx2<1, 128>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 2: attn_chunk_avx2<2, 128>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 4: attn_chunk_avx2<4, 128>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 8: attn_chunk_avx2<8, 128>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        default: return false;
    }
    if (HD == 256) switch (G) {
        case 1: attn_chunk_avx2<1, 256>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 2: attn_chunk_avx2<2, 256>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 4: attn_chunk_avx2<4, 256>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 8: attn_chunk_avx2<8, 256>(q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        default: return false;
    }
    return false;
#else
    return false;
#endif
}

bool attn_gqa_chunk(int G, const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float* m, float* l, float* acc, float* scratch) {
    return attn_gqa_chunk_hd(128, G, q, k8, ks, v8, vs, n, m, l, acc, scratch);
}

bool attn_gqa_chunk_batch_hd(int HD, int G, int bt, const float* q, const int8_t* k8, const float* ks, const int8_t* v8, const float* vs, int n, float* m, float* l, float* acc, float* scratch) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!cpu_has_f16c_fma() || n <= 0 || bt < 1 || bt > 8) return false;
    if (bt == 1) return attn_gqa_chunk_hd(HD, G, q, k8, ks, v8, vs, n, m, l, acc, scratch);
    if (HD == 128) switch (G) {
        case 1: attn_chunk_batch_avx2<1, 128>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 2: attn_chunk_batch_avx2<2, 128>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 4: attn_chunk_batch_avx2<4, 128>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 8: attn_chunk_batch_avx2<8, 128>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        default: return false;
    }
    if (HD == 256) switch (G) {
        case 1: attn_chunk_batch_avx2<1, 256>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 2: attn_chunk_batch_avx2<2, 256>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 4: attn_chunk_batch_avx2<4, 256>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        case 8: attn_chunk_batch_avx2<8, 256>(bt, q, k8, ks, v8, vs, n, m, l, acc, scratch); return true;
        default: return false;
    }
    return false;
#else
    (void)HD; (void)G; (void)bt; (void)q; (void)k8; (void)ks; (void)v8; (void)vs; (void)n; (void)m; (void)l; (void)acc; (void)scratch;
    return false;
#endif
}

}  // namespace lb
