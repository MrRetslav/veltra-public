// Qwen4-VL vision tower — see vision.h for the semantics contract (llama.cpp mtmd qwen3vl 1:1).
#include "vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

#include "json.h"
#include "lb_common.h"
#include "lbt_model.h"
#include "threadpool.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"   // STB_IMAGE_STATIC leaves unused decoders
#endif
#include "../third_party/stb/stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace lb {
namespace {

constexpr int kPatch = 16, kMerge = 2, kHidden = 1152, kInter = 4304, kHeads = 16, kDHead = 72;
constexpr int kDHeadPad = 80;  // head dim padded to whole 16-col GEMM panels (72 -> 80)
constexpr int kOutHidden = 2048, kPosTable = 48, kDepth = 27;
constexpr float kKqScale = 1.0f / sqrtf((float)kDHead);
constexpr int kPrecisionBits = 22;  // Pillow-style fixed-point resize (mtmd resize_pillow)

inline float bf16(uint16_t u) { return bf16_to_f32(u); }
inline const uint16_t* bf16p(const uint8_t* p) { return reinterpret_cast<const uint16_t*>(p); }

void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* out) {
    float m = 0.f;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    float v = 0.f;
    for (int i = 0; i < n; i++) { float d = x[i] - m; v += d * d; }
    v = 1.f / sqrtf(v / n + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] - m) * v * w[i] + b[i];
}

inline float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * x * (1.f + 0.044715f * x * x)));
}

// VELTRA_VDBG=1: phase-wise stats while debugging the tower.
inline bool vdbg_on() { static const int on = lb::env_get("VDBG") ? std::atoi(lb::env_get("VDBG")) : 0; return on != 0; }
void vstats(const char* tag, const float* p, size_t n) {
    if (!vdbg_on()) return;
    double s = 0, s2 = 0, mn = 1e30, mx = -1e30;
    long bad = 0;
    for (size_t i = 0; i < n; i++) {
        const float v = p[i];
        if (!std::isfinite(v)) { bad++; continue; }
        s += v; s2 += (double)v * v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    const double d = (double)(n - bad);
    std::fprintf(stderr, "[vdbg] %-14s n=%zu mean=%.6g std=%.6g min=%.6g max=%.6g nonfinite=%ld\n", tag, n,
                 d > 0 ? s / d : 0.0, d > 1 ? std::sqrt(std::max(0.0, s2 / d - (s / d) * (s / d))) : 0.0, mn, mx, bad);
}
void vstats_bf16(const char* tag, const uint8_t* p, size_t n) {
    if (!vdbg_on()) return;
    std::vector<float> tmp(n);
    const uint16_t* w = reinterpret_cast<const uint16_t*>(p);
    for (size_t i = 0; i < n; i++) tmp[i] = bf16(w[i]);
    vstats(tag, tmp.data(), n);
}

// ----------------------------------------------------------------------------- smart_resize (mtmd calc_size_preserved_ratio)

bool round_by_factor(int x, int f, bool half_even, int* out) {
    const float q = (float)x / (float)f;
    const float r = half_even ? std::nearbyint(q) : std::round(q);
    *out = (int)r * f;
    return true;
}

}  // namespace

bool vision_smart_resize(int w, int h, const VisionPreprocess& pp, int* ow, int* oh) {
    if (w <= 0 || h <= 0) return false;
    if (std::max(w, h) > (long long)kVisionMaxAspect * std::min(w, h)) return false;
    const int f = pp.factor;
    int wb, hb;
    round_by_factor(w, f, pp.round_half_even, &wb);
    round_by_factor(h, f, pp.round_half_even, &hb);
    wb = std::max(f, wb);
    hb = std::max(f, hb);
    if (pp.max_pixels > 0 && (long long)hb * wb > pp.max_pixels) {
        const double beta = std::sqrt((double)h * w / (double)pp.max_pixels);
        hb = std::max(f, (int)std::floor(h / beta / f) * f);
        wb = std::max(f, (int)std::floor(w / beta / f) * f);
    } else if (pp.min_pixels > 0 && (long long)hb * wb < pp.min_pixels) {
        const double beta = std::sqrt((double)pp.min_pixels / ((double)h * w));
        hb = std::max(f, (int)std::ceil(h * beta / f) * f);
        wb = std::max(f, (int)std::ceil(w * beta / f) * f);
    }
    *ow = wb;
    *oh = hb;
    return wb >= f && hb >= f;
}

int vision_image_tokens(int w, int h, const VisionPreprocess& pp) {
    int tw, th;
    if (!vision_smart_resize(w, h, pp, &tw, &th)) return 0;
    return (tw / pp.factor) * (th / pp.factor);
}

// ----------------------------------------------------------------------------- stb decode

namespace {
bool image_size_allowed(int w, int h, std::string* err) {
    if (w > 0 && h > 0 && w <= kVisionMaxSide && h <= kVisionMaxSide && (long long)w * h <= kVisionMaxPixels &&
        std::max(w, h) <= (long long)kVisionMaxAspect * std::min(w, h)) return true;
    if (err) *err = "image " + std::to_string(w) + "x" + std::to_string(h) + " is outside the limits (side " +
                    std::to_string(kVisionMaxSide) + ", " + std::to_string(kVisionMaxPixels) + " pixels, aspect ratio " +
                    std::to_string(kVisionMaxAspect) + ":1)";
    return false;
}
}  // namespace

bool vision_load_image_mem(const uint8_t* data, size_t n, std::vector<uint8_t>* rgb, int* w, int* h, std::string* err) {
    int cw = 0, ch = 0, comp = 0;
    if (!stbi_info_from_memory(data, (int)n, &cw, &ch, &comp)) {
        if (err) *err = "stb_image: not a supported image";
        return false;
    }
    if (!image_size_allowed(cw, ch, err)) return false;
    unsigned char* px = stbi_load_from_memory(data, (int)n, &cw, &ch, &comp, 3);
    if (!px) {
        if (err) *err = std::string("stb_image: ") + stbi_failure_reason();
        return false;
    }
    rgb->assign(px, px + (size_t)cw * ch * 3);
    *w = cw;
    *h = ch;
    STBI_FREE(px);
    return true;
}

bool vision_load_image_file(const std::string& path, std::vector<uint8_t>* rgb, int* w, int* h, std::string* err) {
    int cw = 0, ch = 0, comp = 0;
    if (!stbi_info(path.c_str(), &cw, &ch, &comp)) {
        if (err) *err = "stb_image: not a supported image";
        return false;
    }
    if (!image_size_allowed(cw, ch, err)) return false;
    unsigned char* px = stbi_load(path.c_str(), &cw, &ch, &comp, 3);
    if (!px) {
        if (err) *err = "stb_image: cannot load " + path + " (" + stbi_failure_reason() + ")";
        return false;
    }
    rgb->assign(px, px + (size_t)cw * ch * 3);
    *w = cw;
    *h = ch;
    STBI_FREE(px);
    return true;
}

namespace {

// ----------------------------------------------------------------------------- Pillow-style fixed-point bicubic (mtmd resize_pillow)

struct ResampleAxis {
    int ksize = 0;
    std::vector<int> bounds;      // [out*2]: xmin, xcnt
    std::vector<int32_t> weights; // [out*ksize] fixed point (2^22)
};

// bicubic, a = -0.5 (Pillow / PyTorch-with-antialias), pixel-center convention
double resample_filter_bicubic(double x) {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

bool precompute_axis(int in_size, int out_size, ResampleAxis* ax) {
    if (in_size <= 0 || out_size <= 0) return false;
    const double filter_support = 2.0;  // bicubic
    double scale = (double)in_size / out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = filter_support * filterscale;
    const int ksize = (int)std::ceil(support) * 2 + 1;
    ax->bounds.assign((size_t)out_size * 2, 0);
    std::vector<double> pre((size_t)out_size * ksize, 0.0);
    const double ss = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        for (int x = 0; x < xmax; x++) {
            const double w = resample_filter_bicubic((x + xmin - center + 0.5) * ss);
            pre[(size_t)xx * ksize + x] = w;
            ww += w;
        }
        if (ww != 0.0) for (int x = 0; x < xmax; x++) pre[(size_t)xx * ksize + x] /= ww;
        ax->bounds[xx * 2 + 0] = xmin;
        ax->bounds[xx * 2 + 1] = xmax;
    }
    ax->ksize = ksize;
    ax->weights.assign((size_t)out_size * ksize, 0);
    for (size_t i = 0; i < pre.size(); i++) {
        // Pillow adds +/- 0.5 then truncates; fixed point 2^22
        const double p = pre[i];
        ax->weights[i] = (int32_t)(p * (double)(1 << kPrecisionBits) + (p < 0 ? -0.5 : 0.5));
    }
    return true;
}

inline uint8_t clip8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }

// horizontal pass: [in_ny][in_nx][3] -> [in_ny][out_nx][3] u8
void resample_h(const uint8_t* src, int in_nx, int in_ny, int out_nx, const ResampleAxis& ax, uint8_t* dst) {
    for (int yy = 0; yy < in_ny; yy++) {
        const uint8_t* srow = src + (size_t)yy * in_nx * 3;
        uint8_t* drow = dst + (size_t)yy * out_nx * 3;
        for (int xx = 0; xx < out_nx; xx++) {
            const int xmin = ax.bounds[xx * 2 + 0], xcnt = ax.bounds[xx * 2 + 1];
            const int32_t* k = &ax.weights[(size_t)xx * ax.ksize];
            const uint8_t* p = srow + (size_t)xmin * 3;
            int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
            for (int x = 0; x < xcnt; x++) {
                s0 += p[0] * k[x];
                s1 += p[1] * k[x];
                s2 += p[2] * k[x];
                p += 3;
            }
            drow[xx * 3 + 0] = clip8(s0 >> kPrecisionBits);
            drow[xx * 3 + 1] = clip8(s1 >> kPrecisionBits);
            drow[xx * 3 + 2] = clip8(s2 >> kPrecisionBits);
        }
    }
}

// vertical pass: [in_ny][nx][3] -> [out_ny][nx][3] u8
void resample_v(const uint8_t* src, int nx, int in_ny, int out_ny, const ResampleAxis& ax, uint8_t* dst) {
    const size_t row_elems = (size_t)nx * 3;
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; yy++) {
        const int ymin = ax.bounds[yy * 2 + 0], ycnt = ax.bounds[yy * 2 + 1];
        const int32_t* k = &ax.weights[(size_t)yy * ax.ksize];
        for (size_t i = 0; i < row_elems; i++) acc[i] = 1 << (kPrecisionBits - 1);
        for (int y = 0; y < ycnt; y++) {
            const uint8_t* srow = src + (size_t)(ymin + y) * row_elems;
            const int32_t w = k[y];
            for (size_t i = 0; i < row_elems; i++) acc[i] += (int32_t)srow[i] * w;
        }
        uint8_t* drow = dst + (size_t)yy * row_elems;
        for (size_t i = 0; i < row_elems; i++) drow[i] = clip8(acc[i] >> kPrecisionBits);
    }
}

// ----------------------------------------------------------------------------- matmul: y[T][m] = x[T][k] @ Wt[k][m] (+ bias)
// Wt is the f32 k-major (transposed) copy of the sidecar's bf16 [out=m][in=k] weight, built once at load
// (bf16->f32 is lossless). Kernel: 4-row x 16-col register-blocked microkernel with AVX2+FMA when the CPU
// has them (per-function target attribute + runtime CPUID dispatch, the pattern kernels_x86.cpp uses),
// scalar fallback otherwise. llama.cpp's vec.cpp does the same trick (8 unrolled FMA accumulator chains).
#if defined(__x86_64__) || defined(_M_X64)
#define LB_VISION_X86 1
#include <immintrin.h>
#endif

void gemm_f32_scalar(const float* x, int T, int K, int M, const float* Wp, const float* bias, float* y,
                     int t_lo, int t_hi, int m_lo, int m_hi, int y_stride) {
    for (int t = t_lo; t < t_hi; t++) {
        const float* xr = x + (size_t)t * K;
        float* yr = y + (size_t)t * y_stride;
        for (int m = m_lo; m < m_hi; m++) {
            const float* col = Wp + (size_t)(m / 16) * K * 16 + (m % 16);
            float acc = bias ? bias[m] : 0.f;
            for (int k = 0; k < K; k++) acc += xr[k] * col[(size_t)k * 16];
            yr[m] = acc;
        }
    }
}

#if defined(LB_VISION_X86)
__attribute__((target("avx2,fma")))
void gemm_f32_avx2(const float* x, int T, int K, int M, const float* Wp, const float* bias, float* y,
                   int y_stride, int tchunk) {
    // T multiple of 4 and M multiple of 16 (caller guarantees; tails go through the scalar
    // path). Wp: panel-packed [M/16][K][16] (see pack_w_panel) — contiguous 128 B per k
    // step, no TLB thrash. Panel OUTSIDE, t0 inside: the panel then has reuse distance one
    // t0 block instead of a full W sweep, so it stays L2-resident.
    // T-chunking (tchunk rows, multiple of 4; tchunk >= T disables): keeps an x-chunk plus
    // the W panel together inside L2 — without it a large T-slice streams x through L2 per
    // panel and evicts the panels, which then reload from L3 on every t0 block.
    const int Mp = M / 16;
    for (int tc0 = 0; tc0 < T; tc0 += tchunk) {
        const int tc1 = std::min(tc0 + tchunk, T);
        for (int mp = 0; mp < Mp; mp++) {
            const float* panel = Wp + (size_t)mp * K * 16;
            const int m0 = mp * 16;
            __m256 p0, p1;
            if (bias) {
                p0 = _mm256_loadu_ps(bias + m0); p1 = _mm256_loadu_ps(bias + m0 + 8);
            } else {
                p0 = _mm256_setzero_ps(); p1 = p0;
            }
            for (int t0 = tc0; t0 < tc1; t0 += 4) {
            const float* x0 = x + (size_t)t0 * K;
            float* y0 = y + (size_t)t0 * y_stride + m0;
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00;
            __m256 a20 = a00, a21 = a00, a30 = a00, a31 = a00;
            for (int k = 0; k < K; k++) {
                // loadu: vector<float> storage is only 16-byte aligned by standard (load_ps would #GP).
                const __m256 w0 = _mm256_loadu_ps(panel + (size_t)k * 16);
                const __m256 w1 = _mm256_loadu_ps(panel + (size_t)k * 16 + 8);
                const __m256 b0 = _mm256_broadcast_ss(x0 + k);
                const __m256 b1 = _mm256_broadcast_ss(x0 + (size_t)K + k);
                const __m256 b2 = _mm256_broadcast_ss(x0 + (size_t)2 * K + k);
                const __m256 b3 = _mm256_broadcast_ss(x0 + (size_t)3 * K + k);
                a00 = _mm256_fmadd_ps(w0, b0, a00); a01 = _mm256_fmadd_ps(w1, b0, a01);
                a10 = _mm256_fmadd_ps(w0, b1, a10); a11 = _mm256_fmadd_ps(w1, b1, a11);
                a20 = _mm256_fmadd_ps(w0, b2, a20); a21 = _mm256_fmadd_ps(w1, b2, a21);
                a30 = _mm256_fmadd_ps(w0, b3, a30); a31 = _mm256_fmadd_ps(w1, b3, a31);
            }
            a00 = _mm256_add_ps(a00, p0); a01 = _mm256_add_ps(a01, p1);
            a10 = _mm256_add_ps(a10, p0); a11 = _mm256_add_ps(a11, p1);
            a20 = _mm256_add_ps(a20, p0); a21 = _mm256_add_ps(a21, p1);
            a30 = _mm256_add_ps(a30, p0); a31 = _mm256_add_ps(a31, p1);
            _mm256_storeu_ps(y0, a00);
            _mm256_storeu_ps(y0 + 8, a01);
            _mm256_storeu_ps(y0 + y_stride, a10);
            _mm256_storeu_ps(y0 + y_stride + 8, a11);
            _mm256_storeu_ps(y0 + (size_t)2 * y_stride, a20);
            _mm256_storeu_ps(y0 + (size_t)2 * y_stride + 8, a21);
            _mm256_storeu_ps(y0 + (size_t)3 * y_stride, a30);
            _mm256_storeu_ps(y0 + (size_t)3 * y_stride + 8, a31);
            }
        }
    }
}

bool gemm_have_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#endif

void gemm_f32(const float* x, int T, int K, int M, const float* Wt, const float* bias, float* y,
              int y_stride, int tchunk) {
    if (y_stride <= 0) y_stride = M;
#if defined(LB_VISION_X86)
    if (gemm_have_avx2()) {
        const int T4 = T & ~3, M16 = M & ~15;
        if (T4 > 0 && M16 > 0) {
            if (tchunk == 0) {  // auto: keep x-chunk + W panel inside ~460 KiB of L2
                tchunk = ((460 * 1024 - K * 64) / (K * 4)) & ~3;
                if (tchunk < 4) tchunk = 4;
                if (tchunk > T4) tchunk = T4;
            }
            if (tchunk < 0) tchunk = T4;  // disabled: one chunk (= no T-chunking)
            gemm_f32_avx2(x, T4, K, M16, Wt, bias, y, y_stride, tchunk);
        }
        if (T4 < T) gemm_f32_scalar(x, T, K, M, Wt, bias, y, T4, T, 0, M, y_stride);      // tail rows
        if (M16 < M) gemm_f32_scalar(x, T4, K, M, Wt, bias, y, 0, T4, M16, M, y_stride);  // tail columns
        return;
    }
#endif
    gemm_f32_scalar(x, T, K, M, Wt, bias, y, 0, T, 0, M, y_stride);
}

// Row-block parallel GEMM: each task owns a 4-aligned block of rows of y (chunk bounds align to the
// microkernel's 4-row tile so the AVX2 path stays tail-free; the last chunk absorbs rows < 4).
void mm_rows_f32(ThreadPool* pool, const float* x, int T, int K, int M, const float* Wt,
                 const float* bias, float* y, int n_threads) {
    if (n_threads <= 1 || T < 2) {
        // Same T-chunking rule as the threaded T-split below.
        gemm_f32(x, T, K, M, Wt, bias, y, M, (size_t)T * K * 4 > (size_t)3 * 1024 * 1024 ? 0 : -1);
        return;
    }
    const int nt = std::min(n_threads, T);
    const int M16 = M & ~15;
    if (T < nt * 32 && M16 >= nt * 16) {
        // Small T / wide weights (merger): split M instead of T — otherwise every thread
        // sweeps the full weight matrix (mm0: 8 threads x 85 MB). With the M-split each
        // thread reads its W slice once; x is small and L3-shared.
        const int nt2 = std::min(n_threads, M16 / 16);
        pool->run(nt2, [&](int i) {
            const int m0 = (int)((long)M16 * i / nt2) & ~15;
            const int m1 = (i + 1 == nt2) ? M : ((int)((long)M16 * (i + 1) / nt2) & ~15);
            if (m1 <= m0) return;
            // tchunk=-1: no T-chunking here — the W slice is L3-resident and x re-reads
            // per panel dominate, chunking would re-read the W slice per chunk instead.
            gemm_f32(x, T, K, m1 - m0, Wt + (size_t)(m0 / 16) * K * 16, bias + m0, y + m0, M, -1);
        });
        return;
    }
    const int T4 = T & ~3;
    pool->run(nt, [&](int i) {
        int t0 = (int)((long)T4 * i / nt) & ~3;
        int t1 = (i + 1 == nt) ? T : ((int)((long)T4 * (i + 1) / nt) & ~3);
        if (t1 < t0) t1 = t0;
        if (t1 <= t0) return;
        // T-chunking only pays when the thread's x-slice overflows L2 so badly that the W
        // panels get evicted per t0 block (measured: down-proj at 896^2, ~7 MB slice,
        // 53->41 ms/block). For smaller slices the extra W re-read per chunk costs more
        // than it saves (qkv/up/merge all regressed with blanket chunking).
        const bool slice_big = (size_t)(t1 - t0) * K * 4 > (size_t)3 * 1024 * 1024;
        gemm_f32(x + (size_t)t0 * K, t1 - t0, K, M, Wt, bias, y + (size_t)t0 * M, M,
                 slice_big ? 0 : -1);
    });
}

// bf16 [out][in] row-major -> f32 [in][out] (k-major), 32x32-tiled for the cache. Load-time, one-shot.
// f32 variant for scratch planes: src [out_dim][in_dim] row-major -> panel layout
// [out_pad/16][in_dim][16]; rows in [out_dim, out_pad) are zero-filled.
void pack_f32_panel_into(const float* src, int out_dim, int out_pad, int in_dim, float* dst) {
    for (int mp = 0; mp * 16 < out_pad; mp++) {
        float* panel = dst + (size_t)mp * in_dim * 16;
        for (int j = 0; j < 16; j++) {
            float* col = panel + j;
            const int o = mp * 16 + j;
            if (o < out_dim) {
                const float* srow = src + (size_t)o * in_dim;
                for (int k = 0; k < in_dim; k++) col[(size_t)k * 16] = srow[k];
            } else {
                for (int k = 0; k < in_dim; k++) col[(size_t)k * 16] = 0.f;
            }
        }
    }
}

// V plane [n][d] row-major -> panel layout [m_pad/16][n_pad][16] for y = x @ V (W = V, no
// transpose — unlike pack_f32_panel_into, which transposes). Rows [n, n_pad) and cols
// [d, m_pad) are zero-filled, so padded keys contribute exact 0.0 to the GEMM sum.
void pack_v_panel_into(const float* src, int n, int n_pad, int d, int m_pad, float* dst) {
    for (int mp = 0; mp * 16 < m_pad; mp++) {
        float* panel = dst + (size_t)mp * n_pad * 16;
        const int m0 = mp * 16;
        const int jmax = std::min(16, d - m0);  // valid head-dim cols in this panel
        for (int k = 0; k < n_pad; k++) {
            float* row = panel + (size_t)k * 16;
            const int jv = (k < n && jmax > 0) ? jmax : 0;
            if (jv > 0) memcpy(row, src + (size_t)k * d + m0, (size_t)jv * sizeof(float));
            for (int j = jv; j < 16; j++) row[j] = 0.f;
        }
    }
}

// Pack bf16 weights [out][in] (y = x @ W^T) into panel layout [out/16][in][16]: each
// 16-column panel is contiguous, so the GEMM k-loop streams 128 B per step instead of
// striding out*4 bytes. The strided layout thrashes the TLB for large `in` (down-proj
// K=4304: one 4304-page panel vs a 3072-entry Zen3 L2 TLB -> page walk per k step).
// out_dim not a multiple of 16: last panel zero-padded (never read).
void pack_w_panel(const uint8_t* W, int out_dim, int in_dim, std::vector<float>* dst) {
    const int out_pad = (out_dim + 15) & ~15;
    dst->resize((size_t)in_dim * out_pad);
    const uint16_t* w = reinterpret_cast<const uint16_t*>(W);
    for (int mp = 0; mp * 16 < out_dim; mp++) {
        float* panel = dst->data() + (size_t)mp * in_dim * 16;
        for (int j = 0; j < 16 && mp * 16 + j < out_dim; j++) {
            const uint16_t* src = w + (size_t)(mp * 16 + j) * in_dim;
            float* col = panel + j;
            for (int k = 0; k < in_dim; k++) col[(size_t)k * 16] = bf16(src[k]);
        }
    }
}

}  // namespace

// ----------------------------------------------------------------------------- VisionEncoder

VisionEncoder::~VisionEncoder() = default;

namespace {
const float* f32t(const LbtFile& f, const char* name, std::string* err) {
    const TensorRef* t = f.find(name);
    if (!t || t->dtype != DT_F32 || !t->data) {
        if (err) *err = std::string("sidecar missing f32 tensor ") + name;
        return nullptr;
    }
    return reinterpret_cast<const float*>(t->data);
}
const uint8_t* bf16t(const LbtFile& f, const char* name, std::string* err) {
    const TensorRef* t = f.find(name);
    if (!t || !t->data || t->dtype != DT_BF16) {
        if (err) *err = std::string("sidecar missing BF16 tensor ") + name;
        return nullptr;
    }
    return t->data;
}
}  // namespace

bool VisionEncoder::load(const LbtFile& f, std::string* err) {
    const std::string meta = f.meta_json();
    json::Value root;
    if (!json::parse(meta, &root, err)) return false;
    const json::Value* v = root.find("vision");
    if (!v || !v->is_object()) {
        if (err) *err = "sidecar meta has no \"vision\" block";
        return false;
    }
    cfg_.depth = v->find("depth") ? (int)v->find("depth")->as_int(0) : 0;
    cfg_.hidden = v->find("hidden") ? (int)v->find("hidden")->as_int(0) : 0;
    cfg_.intermediate = v->find("intermediate") ? (int)v->find("intermediate")->as_int(0) : 0;
    cfg_.heads = v->find("heads") ? (int)v->find("heads")->as_int(0) : 0;
    cfg_.head_dim = v->find("head_dim") ? (int)v->find("head_dim")->as_int(0) : 0;
    cfg_.patch = v->find("patch") ? (int)v->find("patch")->as_int(16) : 16;
    cfg_.merge = v->find("spatial_merge") ? (int)v->find("spatial_merge")->as_int(2) : 2;
    cfg_.out_hidden = v->find("out_hidden") ? (int)v->find("out_hidden")->as_int(0) : 0;
    cfg_.pos_table = v->find("pos_table") ? (int)v->find("pos_table")->as_int(48) : 48;
    if (const json::Value* e = v->find("ln_eps")) cfg_.ln_eps = (float)e->as_double(1e-6);
    if (const json::Value* t = v->find("rope_theta")) cfg_.rope_theta = (float)t->as_double(10000.0);
    if (const json::Value* t = v->find("image_token_id")) cfg_.image_token_id = (int)t->as_int(248056);
    if (const json::Value* t = v->find("vision_start_id")) cfg_.vision_start_id = (int)t->as_int(248053);
    if (const json::Value* t = v->find("vision_end_id")) cfg_.vision_end_id = (int)t->as_int(248054);
    if (const json::Value* pp = v->find("preprocess")) {
        if (const json::Value* t = pp->find("factor")) cfg_.pp.factor = (int)t->as_int(32);
        if (const json::Value* t = pp->find("min_pixels")) cfg_.pp.min_pixels = (long long)t->as_int(8 * 1024);
        if (const json::Value* t = pp->find("max_pixels")) cfg_.pp.max_pixels = (long long)t->as_int(4096 * 1024);
        if (const json::Value* t = pp->find("round_half_even")) cfg_.pp.round_half_even = t->as_bool(true);
        if (const json::Value* m = pp->find("mean"); m && m->is_array())
            for (int i = 0; i < 3 && i < (int)m->as_array().size(); i++) cfg_.pp.mean[i] = (float)m->as_array()[i].as_double(0.5);
        if (const json::Value* s = pp->find("std"); s && s->is_array())
            for (int i = 0; i < 3 && i < (int)s->as_array().size(); i++) cfg_.pp.std[i] = (float)s->as_array()[i].as_double(0.5);
    }
    if (!cfg_.valid()) {
        if (err) *err = "sidecar vision config incomplete/unsupported (expected 27x1152/4304, 16x72 heads, merge 2, out 2048)";
        return false;
    }

    patch_w0_ = f32t(f, "vis.patch_w0", err);
    patch_w1_ = f32t(f, "vis.patch_w1", err);
    patch_b_ = f32t(f, "vis.patch_b", err);
    pos_ = f32t(f, "vis.pos", err);
    post_ln_w_ = f32t(f, "vis.post_ln_w", err);
    post_ln_b_ = f32t(f, "vis.post_ln_b", err);
    mm0_w_ = bf16t(f, "vis.mm0_w", err);
    mm0_b_ = f32t(f, "vis.mm0_b", err);
    mm2_w_ = bf16t(f, "vis.mm2_w", err);
    mm2_b_ = f32t(f, "vis.mm2_b", err);
    if (!patch_w0_ || !patch_w1_ || !patch_b_ || !pos_ || !post_ln_w_ || !post_ln_b_ || !mm0_w_ || !mm0_b_ || !mm2_w_ || !mm2_b_)
        return false;
    // f32 k-major copies for the blocked GEMM kernel (one-shot; ~1.8 GiB on top of the mmap'd sidecar).
    pack_w_panel(mm0_w_, 4 * kHidden, 4 * kHidden, &mm0_wt_);
    pack_w_panel(mm2_w_, kOutHidden, 4 * kHidden, &mm2_wt_);

    blks_.resize(cfg_.depth);
    for (int l = 0; l < cfg_.depth; l++) {
        Blk& b = blks_[l];
        const std::string p = "vis.blk." + std::to_string(l) + ".";
        b.ln1_w = f32t(f, (p + "ln1_w").c_str(), err);
        b.ln1_b = f32t(f, (p + "ln1_b").c_str(), err);
        b.ln2_w = f32t(f, (p + "ln2_w").c_str(), err);
        b.ln2_b = f32t(f, (p + "ln2_b").c_str(), err);
        b.qkv_w = bf16t(f, (p + "qkv_w").c_str(), err);
        b.qkv_b = f32t(f, (p + "qkv_b").c_str(), err);
        b.o_w = bf16t(f, (p + "o_w").c_str(), err);
        b.o_b = f32t(f, (p + "o_b").c_str(), err);
        b.up_w = bf16t(f, (p + "up_w").c_str(), err);
        b.up_b = f32t(f, (p + "up_b").c_str(), err);
        b.down_w = bf16t(f, (p + "down_w").c_str(), err);
        b.down_b = f32t(f, (p + "down_b").c_str(), err);
        if (!b.ln1_w || !b.ln1_b || !b.ln2_w || !b.ln2_b || !b.qkv_w || !b.qkv_b || !b.o_w || !b.o_b ||
            !b.up_w || !b.up_b || !b.down_w || !b.down_b)
            return false;
        pack_w_panel(b.qkv_w, 3 * kHidden, kHidden, &b.qkv_wt);
        pack_w_panel(b.o_w, kHidden, kHidden, &b.o_wt);
        pack_w_panel(b.up_w, kInter, kHidden, &b.up_wt);
        pack_w_panel(b.down_w, kHidden, kInter, &b.down_wt);
    }

    // fused patch conv W0 + W1. Source flat layout (GGUF dims (16,16,3,1152) = PyTorch reversed):
    // [out=1152][c=3][kh=16][kw=16] row-major (kw fastest). Transposed once into [kh][kw][c][out]
    // (out contiguous) so the conv loop below stays cache-friendly.
    wsum_.resize((size_t)kPatch * kPatch * 3 * kHidden);
    const float* a = patch_w0_;
    const float* b = patch_w1_;
    for (int o = 0; o < kHidden; o++)
        for (int c = 0; c < 3; c++)
            for (int kh = 0; kh < kPatch; kh++)
                for (int kw = 0; kw < kPatch; kw++) {
                    const size_t src = ((size_t)o * 3 + c) * kPatch * kPatch + (size_t)kh * kPatch + kw;
                    wsum_[(((size_t)kh * kPatch + kw) * 3 + c) * kHidden + o] = a[src] + b[src];
                }
    if (vdbg_on()) {
        vstats("w.patch0", a, (size_t)kPatch * kPatch * 3 * kHidden);
        vstats("w.patch1", b, (size_t)kPatch * kPatch * 3 * kHidden);
        vstats("w.patch_b", patch_b_, kHidden);
        vstats("w.pos", pos_, (size_t)kHidden * kPosTable * kPosTable);
        vstats("w.post_ln_w", post_ln_w_, kHidden);
        vstats_bf16("w.mm0", mm0_w_, (size_t)4 * kHidden * 4 * kHidden);
        vstats_bf16("w.mm2", mm2_w_, (size_t)4 * kHidden * kOutHidden);
        vstats_bf16("w.b0.qkv", blks_[0].qkv_w, (size_t)kHidden * 3 * kHidden);
        vstats("w.b0.ln1_w", blks_[0].ln1_w, kHidden);
        vstats("w.b0.qkv_b", blks_[0].qkv_b, 3 * kHidden);
    }

    prepared_ = true;
    return true;
}

int VisionEncoder::image_tokens(int w, int h) const { return vision_image_tokens(w, h, cfg_.pp); }

bool VisionEncoder::prep(const uint8_t* rgb, int w, int h, std::vector<float>* norm_chw, int* tw, int* th, std::string* err) {
    int ow, oh;
    if (!vision_smart_resize(w, h, cfg_.pp, &ow, &oh)) {
        if (err) *err = "image size invalid for smart_resize";
        return false;
    }
    img_u8_.resize((size_t)ow * oh * 3);   // resample_v writes the OUTPUT size (larger than the input when upscaling)
    ResampleAxis ax_h, ax_v;
    if (!precompute_axis(w, ow, &ax_h) || !precompute_axis(h, oh, &ax_v)) {
        if (err) *err = "resize axis precompute failed";
        return false;
    }
    // horizontal then vertical (uint8 between passes, like mtmd/Pillow)
    std::vector<uint8_t> tmp((size_t)h * ow * 3);   // after the horizontal pass: h rows of ow pixels
    resample_h(rgb, w, h, ow, ax_h, tmp.data());
    resample_v(tmp.data(), ow, h, oh, ax_v, img_u8_.data());
    // normalize -> channel planar [-1, 1]
    norm_.resize((size_t)3 * ow * oh);
    for (int c = 0; c < 3; c++) {
        const float mu = cfg_.pp.mean[c], sd = cfg_.pp.std[c];
        float* dst = norm_.data() + (size_t)c * ow * oh;
        for (int y = 0; y < oh; y++) {
            const uint8_t* srow = img_u8_.data() + (size_t)y * ow * 3;
            for (int x = 0; x < ow; x++) dst[(size_t)y * ow + x] = (srow[x * 3 + c] / 255.f - mu) / sd;
        }
    }
    *tw = ow;
    *th = oh;
    vstats("norm", norm_.data(), norm_.size());
    if (norm_chw) norm_chw->assign(norm_.begin(), norm_.end());
    return true;
}

bool VisionEncoder::encode(const uint8_t* rgb, int w, int h, std::vector<float>* out, std::string* err) {
    int tw = 0, th = 0;
    if (!prep(rgb, w, h, nullptr, &tw, &th, err)) return false;
    return encode_norm(norm_.data(), tw, th, out, err);
}

// ---- Attention inner loops. After RoPE, q/k/v are repacked into per-head contiguous
// planes; QK^T runs on the panel GEMM kernel (kp is panel-packed per head), PV stays a
// dedicated AVX2 loop (9 ymm accumulators over d, i-ordered accumulation).
#if defined(LB_VISION_X86)
// Vectorized exp: exp(x) = 2^k * P(r) with x = k*ln2 + r, |r| <= ln2/2; degree-7
// Taylor (rel. err <= ~6e-9 on the range) + 2^k via exponent bits. Rel. err ~1e-7,
// i.e. NOT bit-identical to libm expf — fine for softmax/gelu, validated E2E.
__attribute__((target("avx2,fma")))
static inline __m256 exp256(__m256 xv) {
    xv = _mm256_min_ps(_mm256_max_ps(xv, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    const __m256 vinv_ln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 vln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 vln2_lo = _mm256_set1_ps(1.4286068203094172e-6f);
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(xv, vinv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    kf = _mm256_min_ps(_mm256_max_ps(kf, _mm256_set1_ps(-126.f)), _mm256_set1_ps(127.f));
    __m256 r = _mm256_fnmadd_ps(kf, vln2_hi, xv);
    r = _mm256_fnmadd_ps(kf, vln2_lo, r);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.984126984126984e-4f), _mm256_set1_ps(1.388888888888889e-3f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(8.333333333333333e-3f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(4.166666666666667e-2f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.666666666666667e-1f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.f));
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256 scale =
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, scale);
}

// gelu_tanh via the sigmoid form: gelu(x) = x * e^v / (e^v + 1) with
// v = 2*sqrt(2/pi)*(x + 0.044715*x^3) = c1*x + c3*x^3. Reuses exp256 (which clamps
// v to [-87, 88], so large |x| saturates cleanly instead of overflowing).
__attribute__((target("avx2,fma")))
static void gelu_row_avx2(float* row, int n) {
    const __m256 c1 = _mm256_set1_ps(1.5957691216057308f);  // 2*sqrt(2/pi)
    const __m256 c3 = _mm256_set1_ps(0.0713548162716109f);  // c1*0.044715
    const __m256 one = _mm256_set1_ps(1.f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(row + i);
        const __m256 x2 = _mm256_mul_ps(x, x);
        const __m256 v = _mm256_fmadd_ps(c3, _mm256_mul_ps(x2, x), _mm256_mul_ps(c1, x));
        const __m256 e = exp256(v);
        _mm256_storeu_ps(row + i, _mm256_mul_ps(x, _mm256_div_ps(e, _mm256_add_ps(e, one))));
    }
    for (; i < n; i++) row[i] = gelu_tanh(row[i]);
}
#endif

static void gelu_row(float* row, int n) {
#if defined(LB_VISION_X86)
    if (gemm_have_avx2()) { gelu_row_avx2(row, n); return; }
#endif
    for (int j = 0; j < n; j++) row[j] = gelu_tanh(row[j]);
}

#if defined(LB_VISION_X86)
__attribute__((target("avx2")))
static inline float hmax256(__m256 v) {
    __m128 x = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 0x55));
    return _mm_cvtss_f32(x);
}

// In-place softmax over sc[0..n): exp(x - max) / sum.
__attribute__((target("avx2,fma")))
static void softmax_avx2(float* sc, int n) {
    __m256 mx = _mm256_set1_ps(-1e30f);
    int i = 0;
    for (; i + 8 <= n; i += 8) mx = _mm256_max_ps(mx, _mm256_loadu_ps(sc + i));
    float mxs = hmax256(mx);
    for (; i < n; i++) if (sc[i] > mxs) mxs = sc[i];
    const __m256 vmx = _mm256_set1_ps(mxs);
    __m256 sum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(sc + i), vmx));
        _mm256_storeu_ps(sc + i, e);
        sum = _mm256_add_ps(sum, e);
    }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 0x55));
    float total = _mm_cvtss_f32(s128);
    for (; i < n; i++) {
        const float e = expf(sc[i] - mxs);
        sc[i] = e;
        total += e;
    }
    const float inv = 1.f / total;
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(sc + i, _mm256_mul_ps(_mm256_loadu_ps(sc + i), vinv));
    for (; i < n; i++) sc[i] *= inv;
}

#endif

static void softmax_f32(float* sc, int n) {
#if defined(LB_VISION_X86)
    if (gemm_have_avx2()) { softmax_avx2(sc, n); return; }
#endif
    float mx = -1e30f;
    for (int k2 = 0; k2 < n; k2++) if (sc[k2] > mx) mx = sc[k2];
    float sum = 0.f;
    for (int k2 = 0; k2 < n; k2++) {
        const float e = expf(sc[k2] - mx);
        sc[k2] = e;
        sum += e;
    }
    const float inv = 1.f / sum;
    for (int k2 = 0; k2 < n; k2++) sc[k2] *= inv;
}

bool VisionEncoder::encode_norm(const float* norm_chw, int tw, int th, std::vector<float>* out, std::string* err) {
    if (!prepared_) {
        if (err) *err = "VisionEncoder not loaded";
        return false;
    }
    if (tw % (kPatch * kMerge) != 0 || th % (kPatch * kMerge) != 0 || tw <= 0 || th <= 0) {
        if (err) *err = "encode_norm: size must be a multiple of 32";
        return false;
    }
    const int px = tw / kPatch, py = th / kPatch;      // patch grid (both even)
    const int pw = px / kMerge, ph = py / kMerge;      // merged grid
    const int N = px * py;                             // patches fed to the blocks
    const int ntok = pw * ph;                          // output image tokens
    int n_threads = threads_;
    if (n_threads <= 0) {
        unsigned hw = std::max(1u, std::thread::hardware_concurrency());
#if defined(__x86_64__)
        if (hw >= 8 && hw % 2 == 0) hw /= 2;
#endif
        n_threads = (int)hw;
        if (const char* e = lb::env_get("VISION_THREADS")) n_threads = std::max(1, std::atoi(e));
    }
    last_threads_ = n_threads;
    ThreadPool pool(n_threads);

    // VELTRA_VTIME=1: phase-wise wall time (aggregate over the depth blocks), to stderr.
    const bool vt = lb::env_get("VTIME") != nullptr;
    double t_patch = 0, t_seq = 0, t_rope_tab = 0, t_ln1 = 0, t_qkv = 0, t_rope = 0;
    double t_attn = 0, t_o = 0, t_ln2 = 0, t_up = 0, t_gelu = 0, t_down = 0, t_post = 0, t_merge = 0;
    double t_as = 0, t_sm = 0, t_pv = 0;  // attention sub-phases: scores / softmax / pv
    auto tp0 = std::chrono::steady_clock::now();
    auto lap = [&](double* acc) {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - tp0).count();
        tp0 = now;
        if (vt) *acc += ms;
    };

    // ---- 1. patch conv (parallel over patches): v[o] = sum_{kh,kw,c} norm[c][gy*16+kh][gx*16+kw] * Wsum[kh][kw][c][o] + b[o]
    patch_.resize((size_t)N * kHidden);
    pool.run(N, [&](int i) {
        const int gy = i / px, gx = i % px;
        float* v = patch_.data() + (size_t)i * kHidden;
        for (int o = 0; o < kHidden; o++) v[o] = patch_b_[o];
        for (int c = 0; c < 3; c++) {
            const float* np = norm_chw + (size_t)c * tw * th;
            for (int kh = 0; kh < kPatch; kh++) {
                const float* prow = np + (size_t)(gy * kPatch + kh) * tw + gx * kPatch;
                const float* wr = wsum_.data() + (((size_t)kh * kPatch + 0) * 3 + c) * kHidden;
                for (int kw = 0; kw < kPatch; kw++) {
                    const float xv = prow[kw];
                    const float* w = wr + (size_t)kw * 3 * kHidden;
                    for (int o = 0; o < kHidden; o++) v[o] += xv * w[o];
                }
            }
        }
    });

    lap(&t_patch);
    vstats("patch", patch_.data(), (size_t)N * kHidden);

    // ---- 2. block-order permutation + learned position embedding (bilinear, align corners)
    // seq i = 4*(ty*pw + tx) + 2*dy + dx  <->  patch (y = 2ty+dy, x = 2tx+dx)
    seq_.resize((size_t)N * kHidden);
    py_.resize(N);
    px_.resize(N);
    const int S = kPosTable;
    pool.run(N, [&](int i) {
        const int ty = i / (4 * pw), rem = i % (4 * pw);
        const int tx = rem / 4, sub = rem % 4;
        const int y = 2 * ty + sub / 2, x = 2 * tx + sub % 2;
        py_[i] = y;
        px_[i] = x;
        const float* src = patch_.data() + (size_t)(y * px + x) * kHidden;
        float* dst = seq_.data() + (size_t)i * kHidden;
        // bilinear sample of the (S x S) table at (y, x) in the (py x px) grid
        const float fy = py > 1 ? (float)y * (S - 1) / (float)(py - 1) : 0.f;
        const float fx = px > 1 ? (float)x * (S - 1) / (float)(px - 1) : 0.f;
        int y0 = (int)std::floor(fy), x0 = (int)std::floor(fx);
        const float wy = fy - y0, wx = fx - x0;
        const int y1 = std::min(y0 + 1, S - 1), x1 = std::min(x0 + 1, S - 1);
        if (y0 >= S) y0 = S - 1;
        if (x0 >= S) x0 = S - 1;
        // pos table flat [pos=2304][c=1152] row-major (GGUF dims (1152, 2304) = PyTorch [pos][c] reversed)
        for (int c = 0; c < kHidden; c++) {
            const float* t00 = pos_ + ((size_t)y0 * S + x0) * kHidden + c;
            const float* t01 = pos_ + ((size_t)y0 * S + x1) * kHidden + c;
            const float* t10 = pos_ + ((size_t)y1 * S + x0) * kHidden + c;
            const float* t11 = pos_ + ((size_t)y1 * S + x1) * kHidden + c;
            dst[c] = src[c] + (t00[0] * (1 - wx) + t01[0] * wx) * (1 - wy) + (t10[0] * (1 - wx) + t11[0] * wx) * wy;
        }
    });

    lap(&t_seq);
    vstats("seq", seq_.data(), (size_t)N * kHidden);

    // ---- 3. RoPE tables per seq position (pairs (j, j+36); j < 18 -> y, j >= 18 -> x; freq theta^(-j/18))
    const int npair = kDHead / 2;  // 36
    cosv_.resize((size_t)N * npair);
    sinv_.resize((size_t)N * npair);
    {
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < npair; j++) {
                const int sec = j / (npair / 2);  // 0 = y-section, 1 = x-section
                const int jl = j % (npair / 2);
                const double theta = (sec == 0 ? py_[i] : px_[i]) * std::pow((double)cfg_.rope_theta, -(double)jl / (double)(npair / 2));
                cosv_[(size_t)i * npair + j] = (float)std::cos(theta);
                sinv_[(size_t)i * npair + j] = (float)std::sin(theta);
            }
        }
    }

    lap(&t_rope_tab);

    // ---- 4. transformer blocks
    x_ = seq_;  // residual stream [N][1152]
    const int Np = (N + 15) & ~15;  // QK pad (multiple of 16)
    h_.resize((size_t)N * kHidden);
    qkv_.resize((size_t)N * 3 * kHidden);
    qp_.resize((size_t)N * kHidden);
    kp_.resize((size_t)Np * kHidden);
    vp_.resize((size_t)N * kHidden);
    kpt_.resize((size_t)Np * kHidden);
    vpt_.resize((size_t)kHeads * Np * kDHeadPad);
    att_.resize((size_t)N * kHidden);
    // kp_ pad rows stay zero: the GEMM QK reads them as zero keys -> score 0.
    for (int hh = 0; hh < kHeads; hh++)
        std::memset(kp_.data() + ((size_t)hh * Np + N) * kDHead, 0,
                    (size_t)(Np - N) * kDHead * sizeof(float));
    o_.resize((size_t)N * kHidden);
    up_.resize((size_t)N * kInter);
    dn_.resize((size_t)N * kHidden);
    posv_.resize((size_t)N * kHidden);

    for (int l = 0; l < cfg_.depth; l++) {
        const Blk& b = blks_[l];
        // LN1
        pool.run(N, [&](int i) { layer_norm(x_.data() + (size_t)i * kHidden, b.ln1_w, b.ln1_b, kHidden, cfg_.ln_eps, h_.data() + (size_t)i * kHidden); });
        lap(&t_ln1);
        if (l == 0) vstats("b0.ln1", h_.data(), (size_t)N * kHidden);
        // qkv + bias
        mm_rows_f32(&pool, h_.data(), N, kHidden, 3 * kHidden, b.qkv_wt.data(), b.qkv_b, qkv_.data(), n_threads);
        lap(&t_qkv);
        if (l == 0) vstats("b0.qkv", qkv_.data(), (size_t)N * 3 * kHidden);
        // rope on q, k (in place on qkv_)
        pool.run(N, [&](int i) {
            const float* cs = cosv_.data() + (size_t)i * npair;
            const float* sn = sinv_.data() + (size_t)i * npair;
            float* row = qkv_.data() + (size_t)i * 3 * kHidden;
            for (int part = 0; part < 2; part++) {  // 0 = q, 1 = k
                float* p = row + part * kHidden;
                for (int hh = 0; hh < kHeads; hh++) {
                    float* hv = p + hh * kDHead;
                    for (int j = 0; j < npair; j++) {
                        const float x0 = hv[j], x1 = hv[j + npair];
                        hv[j] = x0 * cs[j] - x1 * sn[j];
                        hv[j + npair] = x0 * sn[j] + x1 * cs[j];
                    }
                }
            }
        });
        // repack qkv_ [N][3*1152] -> qp_ (pre-scaled by 1/sqrt(d), GEMM-QK x-side),
        // kp_ ([16][Np][72], pad rows zero) and vp_ ([16][N][72]).
        pool.run(N, [&](int i) {
            const float* row = qkv_.data() + (size_t)i * 3 * kHidden;
            for (int hh = 0; hh < kHeads; hh++) {
                const float* qs = row + hh * kDHead;
                float* qd = qp_.data() + ((size_t)hh * N + i) * kDHead;
                for (int j = 0; j < kDHead; j++) qd[j] = qs[j] * kKqScale;
                memcpy(kp_.data() + ((size_t)hh * Np + i) * kDHead, row + kHidden + hh * kDHead,
                       kDHead * sizeof(float));
                memcpy(vp_.data() + ((size_t)hh * N + i) * kDHead, row + 2 * kHidden + hh * kDHead,
                       kDHead * sizeof(float));
            }
        });
        lap(&t_rope);
        // pack K and V per head into panel layouts ([Np/16][72][16] transposed for QK^T,
        // [80/16][Np][16] straight for PV) so both attention GEMMs run on the panel kernel.
        pool.run(kHeads, [&](int hh) {
            pack_f32_panel_into(kp_.data() + (size_t)hh * Np * kDHead, Np, Np, kDHead,
                                kpt_.data() + (size_t)hh * Np * kDHead);
            pack_v_panel_into(vp_.data() + (size_t)hh * N * kDHead, N, Np, kDHead, kDHeadPad,
                              vpt_.data() + (size_t)hh * Np * kDHeadPad);
        });
        // attention: QK^T and PV both on the panel GEMM kernel (q pre-scaled by
        // 1/sqrt(d)), softmax in between. Task = (q-chunk, head): chunk-only tasks left
        // the tail wave's cores idle (25 tasks on 8 threads at 896^2) — head-split
        // balances exactly. scores/scr are thread_local: the per-task buffers then cost
        // no allocation after the first task per thread (400 tasks would mmap-storm).
        // PV streams the V panels once per q-chunk instead of once per query row
        // (45 GB/block at 896^2 -> ~3 GB through L3).
        {
            const int qchunk = 128;
            const int nchunks = (N + qchunk - 1) / qchunk;
            pool.run(nchunks * kHeads, [&](int i) {
                // head-major: concurrent tasks share one V/kpt plane pair in L3.
                const int hh = i / nchunks, ci = i % nchunks;
                const int q0 = ci * qchunk, q1 = std::min(q0 + qchunk, N);
                const int T = q1 - q0;
                thread_local std::vector<float> scores, scr;
                scores.resize((size_t)T * Np);
                scr.resize((size_t)T * kDHeadPad);
                const float* qp = qp_.data() + (size_t)hh * N * kDHead;
                float* op = att_.data() + hh * kDHead;
                const auto tg0 = std::chrono::steady_clock::now();
                // No T-chunking here: K=72 is k-light and the kp planes are
                // L3-resident, so chunking would only re-read them for nothing.
                gemm_f32(qp + (size_t)q0 * kDHead, T, kDHead, Np,
                         kpt_.data() + (size_t)hh * Np * kDHead, nullptr, scores.data(), Np, -1);
                if (vt)
                    t_as += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tg0).count();
                const auto tp2 = std::chrono::steady_clock::now();
                for (int q = q0; q < q1; q++)
                    softmax_f32(scores.data() + (size_t)(q - q0) * Np, N);
                if (vt)
                    t_sm += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tp2).count();
                // PV: scr[T][80] = scores[T][Np] @ Vpad. Pad key rows hold zero scores
                // and zero V rows, so they add exact 0.0; the kernel accumulates k in
                // the same order as the old attn_pv loop -> bit-identical results.
                // Cols 72..80 are zero padding, dropped by the copy. No T-chunking:
                // the five 200 KB V panels stay L2-resident across the t0 blocks.
                const auto tp3 = std::chrono::steady_clock::now();
                gemm_f32(scores.data(), T, Np, kDHeadPad,
                         vpt_.data() + (size_t)hh * Np * kDHeadPad, nullptr, scr.data(),
                         kDHeadPad, -1);
                for (int t = 0; t < T; t++)
                    memcpy(op + (size_t)(q0 + t) * kHidden, scr.data() + (size_t)t * kDHeadPad,
                           kDHead * sizeof(float));
                if (vt)
                    t_pv += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tp3).count();
            });
        }
        lap(&t_attn);
        // o proj + residual
        mm_rows_f32(&pool, att_.data(), N, kHidden, kHidden, b.o_wt.data(), b.o_b, o_.data(), n_threads);
        if (l == 0) vstats("b0.att", att_.data(), (size_t)N * kHidden);
        pool.run(N, [&](int i) {
            float* xr = x_.data() + (size_t)i * kHidden;
            const float* orow = o_.data() + (size_t)i * kHidden;
            for (int j = 0; j < kHidden; j++) xr[j] += orow[j];
        });
        lap(&t_o);
        // LN2 + up + gelu + down + residual
        pool.run(N, [&](int i) { layer_norm(x_.data() + (size_t)i * kHidden, b.ln2_w, b.ln2_b, kHidden, cfg_.ln_eps, h_.data() + (size_t)i * kHidden); });
        lap(&t_ln2);
        mm_rows_f32(&pool, h_.data(), N, kHidden, kInter, b.up_wt.data(), b.up_b, up_.data(), n_threads);
        lap(&t_up);
        pool.run(N, [&](int i) { gelu_row(up_.data() + (size_t)i * kInter, kInter); });
        lap(&t_gelu);
        mm_rows_f32(&pool, up_.data(), N, kInter, kHidden, b.down_wt.data(), b.down_b, dn_.data(), n_threads);
        pool.run(N, [&](int i) {
            float* xr = x_.data() + (size_t)i * kHidden;
            const float* drow = dn_.data() + (size_t)i * kHidden;
            for (int j = 0; j < kHidden; j++) xr[j] += drow[j];
        });
        lap(&t_down);
        {
            char tag[32];
            std::snprintf(tag, sizeof(tag), "b%d.x", l);
            vstats(tag, x_.data(), (size_t)N * kHidden);
            if (l == 0 || l == 1 || l == 13 || l == 26) {
                std::snprintf(tag, sizeof(tag), "b%d.qkv", l);
                vstats(tag, qkv_.data(), (size_t)N * 3 * kHidden);
                std::snprintf(tag, sizeof(tag), "b%d.att", l);
                vstats(tag, att_.data(), (size_t)N * kHidden);
                std::snprintf(tag, sizeof(tag), "b%d.up", l);
                vstats(tag, up_.data(), (size_t)N * kInter);
            }
        }
    }

    // ---- 5. post-LN + 2x2 merger (consecutive 4 seq rows = one 2x2 cell, block order)
    pool.run(N, [&](int i) { layer_norm(x_.data() + (size_t)i * kHidden, post_ln_w_, post_ln_b_, kHidden, cfg_.ln_eps, posv_.data() + (size_t)i * kHidden); });
    lap(&t_post);
    vstats("postln", posv_.data(), (size_t)N * kHidden);
    std::vector<float> merged((size_t)ntok * 4 * kHidden);
    pool.run(ntok, [&](int j) {
        memcpy(merged.data() + (size_t)j * 4 * kHidden, posv_.data() + (size_t)4 * j * kHidden, (size_t)4 * kHidden * 4);
    });
    fc_buf_.resize((size_t)ntok * 4 * kHidden);
    mm_rows_f32(&pool, merged.data(), ntok, 4 * kHidden, 4 * kHidden, mm0_wt_.data(), mm0_b_, fc_buf_.data(), n_threads);
    pool.run(ntok, [&](int j) { gelu_row(fc_buf_.data() + (size_t)j * 4 * kHidden, 4 * kHidden); });
    out->resize((size_t)ntok * kOutHidden);
    mm_rows_f32(&pool, fc_buf_.data(), ntok, 4 * kHidden, kOutHidden, mm2_wt_.data(), mm2_b_, out->data(), n_threads);
    lap(&t_merge);
    if (vt) {
        const double d = (double)cfg_.depth;
        std::fprintf(stderr,
            "[vtime] N=%d patch=%.0f seq=%.0f rope_tab=%.0f | per block: ln1=%.0f qkv=%.0f rope+repack=%.0f "
            "attn=%.0f (scores=%.0f soft=%0.f pv=%.0f) o+res=%.0f ln2=%.0f up=%.0f gelu=%.0f down+res=%.0f | "
            "postln=%.0f merge=%.0f ms\n",
            N, t_patch, t_seq, t_rope_tab, t_ln1 / d, t_qkv / d, t_rope / d, t_attn / d, t_as / d, t_sm / d,
            t_pv / d, t_o / d, t_ln2 / d, t_up / d, t_gelu / d, t_down / d, t_post, t_merge);
    }
    vstats("merged", out->data(), out->size());
    return true;
}

}  // namespace lb