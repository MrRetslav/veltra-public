// Hybrid layer support of the Transformer (Qwen3.5 / Qwen3.6: Gated DeltaNet + gated full attention + shared expert), docs/qwen36_lbt_contract.md.
// Everything here is only reached when the model meta has `layer_types` (ModelConfig::hybrid()); the classic path in transformer.cpp is untouched.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "binary_gemv.h"
#include "cpu_topology.h"
#include "deltanet.h"
#include "lb_common.h"
#include "ops.h"
#include "pfprof.h"
#include "speculative.h"
#include "dgprof.h"
#include "hcw_t.h"
#include "transformer.h"

namespace lb {

using MicroClock = std::chrono::steady_clock;
static inline double micro_ms(MicroClock::time_point t) {
    return std::chrono::duration<double, std::milli>(MicroClock::now() - t).count();
}

// Probe hook (env VELTRA_ACT_DUMP=<file>): append [kind, layer, T, n] + T*n floats.  Used by the
// activation-sparsity probe; a single static env lookup, no cost when unset.
static void act_dump(int kind, int layer, const float* x, int T, int n) {
    static const char* path = lb::env_get("ACT_DUMP");
    if (!path || !x || T != 1) return;
    if (std::FILE* f = std::fopen(path, "ab")) {
        const int hdr[4] = {kind, layer, T, n};
        std::fwrite(hdr, sizeof(int), 4, f);
        std::fwrite(x, sizeof(float), (size_t)T * (size_t)n, f);
        std::fclose(f);
    }
}
struct Micro {
    bool on = env_get("MICRO") != nullptr;
    double groupnorm = 0, hc_down = 0, hc_silu = 0, hc_up = 0, hc_mix = 0, hc_inj = 0;
    double qknorm = 0, rope = 0, kvwrite = 0, qsa_qknorm = 0, qsa_rope = 0, qsa_comp = 0;
    ~Micro() {
        if (!on) return;
        std::fprintf(stderr, "MICRO groupnorm=%.3f hc_down=%.3f hc_silu=%.3f hc_up=%.3f hc_mix=%.3f hc_inj=%.3f qknorm=%.3f rope=%.3f kvwrite=%.3f qsa_qknorm=%.3f qsa_rope=%.3f qsa_comp=%.3f\n",
                     groupnorm, hc_down, hc_silu, hc_up, hc_mix, hc_inj, qknorm, rope, kvwrite, qsa_qknorm, qsa_rope, qsa_comp);
    }
} g_micro;

// Fine-grained attention split (ATSPLIT=1).  Atomic accumulators are only
// touched when the env var is set, so the production path is unchanged.
#include <atomic>
static const bool g_at_split = env_get("ATSPLIT") != nullptr;
static std::atomic<long long> g_at_ns_sel{0}, g_at_ns_kdot{0}, g_at_ns_soft{0}, g_at_ns_vacc{0};
static inline long long at_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct AtSplitDump {
    ~AtSplitDump() {
        if (!g_at_split) return;
        std::fprintf(stderr, "ATSPLIT sel=%.3f kdot=%.3f soft=%.3f vacc=%.3f ms\n",
                     g_at_ns_sel / 1e6, g_at_ns_kdot / 1e6, g_at_ns_soft / 1e6, g_at_ns_vacc / 1e6);
    }
} g_at_dump;

void micro_reset() {
    const bool on = g_micro.on;
    g_micro = Micro{};
    g_micro.on = on;
#ifdef HCW_TIMERS
    g_hcw.reset();
#endif
    if (g_at_split) {
        g_at_ns_sel = 0; g_at_ns_kdot = 0; g_at_ns_soft = 0; g_at_ns_vacc = 0;
    }
}

namespace {
constexpr int kDnLogMax = 16;      // chains up to this many tokens keep a replay log (speculative verify chains are 2..9 tokens)
constexpr int kConvBlock = 256;    // channels per conv task

inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float softplusf(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    float tmp[8];
    _mm256_storeu_ps(tmp, acc0);
    float sum = (tmp[0] + tmp[4]) + (tmp[1] + tmp[5]) + (tmp[2] + tmp[6]) + (tmp[3] + tmp[7]);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
static float dot_f32_avx2_fma(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    float tmp[8];
    _mm256_storeu_ps(tmp, acc0);
    float sum = (tmp[0] + tmp[4]) + (tmp[1] + tmp[5]) + (tmp[2] + tmp[6]) + (tmp[3] + tmp[7]);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}
#endif

static float dot_f32_row(const float* a, const float* b, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) return dot_f32_avx2(a, b, n);
#endif
    float sum = 0.f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

// QSA indexer scoring: AVX2+FMA when the CPU supports it; QSA_FMA=0 keeps the
// historical AVX2 mul+add order for bit-exact A/B checks.
static float dot_f32_qsa(const float* a, const float* b, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool fma = [] { const char* e = env_get("QSA_FMA"); return !e || std::atoi(e) != 0; }();
    if (fma && cpu_has_f16c_fma()) return dot_f32_avx2_fma(a, b, n);
#endif
    return dot_f32_row(a, b, n);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma,f16c")))
static inline __m256 fast_sigmoid_avx2(__m256 x) {
    const __m256 xc = _mm256_max_ps(_mm256_set1_ps(-18.f), _mm256_min_ps(_mm256_set1_ps(18.f), x));
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), xc);
    const __m256 z = _mm256_mul_ps(neg_x, _mm256_set1_ps(1.4426950408889634f));
    const __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_mul_ps(_mm256_sub_ps(z, n), _mm256_set1_ps(0.6931471805599453f));
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.0013888889f), r, _mm256_set1_ps(0.0083333333f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.1666666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
    const __m256 emx = _mm256_mul_ps(p, pow2n);
    return _mm256_div_ps(_mm256_set1_ps(1.f), _mm256_add_ps(_mm256_set1_ps(1.f), emx));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
static inline __m512 fast_sigmoid_avx512(__m512 x) {
    const __m512 xc = _mm512_max_ps(_mm512_set1_ps(-18.f), _mm512_min_ps(_mm512_set1_ps(18.f), x));
    const __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), xc);
    const __m512 z = _mm512_mul_ps(neg_x, _mm512_set1_ps(1.4426950408889634f));
    const __m512 n = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_mul_ps(_mm512_sub_ps(z, n), _mm512_set1_ps(0.6931471805599453f));
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(0.0013888889f), r, _mm512_set1_ps(0.0083333333f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23));
    const __m512 emx = _mm512_mul_ps(p, pow2n);
    return _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_add_ps(_mm512_set1_ps(1.f), emx));
}

__attribute__((target("avx2,fma,f16c")))
static void hc_silu_scale_avx2(float* d, size_t n, float invC) {
    const __m256 vc = _mm256_set1_ps(invC);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(d + i), vc);
        _mm256_storeu_ps(d + i, _mm256_mul_ps(v, fast_sigmoid_avx2(v)));
    }
    for (; i < n; i++) {
        const float v = d[i] * invC;
        d[i] = v * sigmoidf(v);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
static void hc_silu_scale_avx512(float* d, size_t n, float invC) {
    const __m512 vc = _mm512_set1_ps(invC);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(d + i), vc);
        _mm512_storeu_ps(d + i, _mm512_mul_ps(v, fast_sigmoid_avx512(v)));
    }
    for (; i < n; i++) {
        const float v = d[i] * invC;
        d[i] = v * sigmoidf(v);
    }
}

__attribute__((target("avx2,fma,f16c")))
// u_stride / u_off: the up outputs may sit in a small local buffer (stride u_stride, column j at j + u_off) instead of rows of H.
static void hc_mix4_chunk_avx2(const float* hn, const float* up, int H, int j0, int j1, float invC, float* mo, int u_stride = 0, int u_off = 0) {
    const __m256 vc = _mm256_set1_ps(invC);
    const float *h0 = hn, *h1 = hn + H, *h2 = hn + 2 * H, *h3 = hn + 3 * H;
    const int us = u_stride > 0 ? u_stride : H;
    const float *u0 = up + u_off, *u1 = up + us + u_off, *u2 = up + 2 * us + u_off, *u3 = up + 3 * us + u_off;
    int j = j0;
    for (; j + 8 <= j1; j += 8) {
        __m256 acc = _mm256_mul_ps(fast_sigmoid_avx2(_mm256_loadu_ps(u0 + j)), _mm256_loadu_ps(h0 + j));
        acc = _mm256_fmadd_ps(fast_sigmoid_avx2(_mm256_loadu_ps(u1 + j)), _mm256_loadu_ps(h1 + j), acc);
        acc = _mm256_fmadd_ps(fast_sigmoid_avx2(_mm256_loadu_ps(u2 + j)), _mm256_loadu_ps(h2 + j), acc);
        acc = _mm256_fmadd_ps(fast_sigmoid_avx2(_mm256_loadu_ps(u3 + j)), _mm256_loadu_ps(h3 + j), acc);
        _mm256_storeu_ps(mo + j, _mm256_mul_ps(acc, vc));
    }
    for (; j < j1; j++) {
        const float acc = sigmoidf(u0[j]) * h0[j] + sigmoidf(u1[j]) * h1[j] + sigmoidf(u2[j]) * h2[j] + sigmoidf(u3[j]) * h3[j];
        mo[j] = acc * invC;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
static void hc_mix4_chunk_avx512(const float* hn, const float* up, int H, int j0, int j1, float invC, float* mo) {
    const __m512 vc = _mm512_set1_ps(invC);
    const float *h0 = hn, *h1 = hn + H, *h2 = hn + 2 * H, *h3 = hn + 3 * H;
    const float *u0 = up, *u1 = up + H, *u2 = up + 2 * H, *u3 = up + 3 * H;
    int j = j0;
    for (; j + 16 <= j1; j += 16) {
        __m512 acc = _mm512_mul_ps(fast_sigmoid_avx512(_mm512_loadu_ps(u0 + j)), _mm512_loadu_ps(h0 + j));
        acc = _mm512_fmadd_ps(fast_sigmoid_avx512(_mm512_loadu_ps(u1 + j)), _mm512_loadu_ps(h1 + j), acc);
        acc = _mm512_fmadd_ps(fast_sigmoid_avx512(_mm512_loadu_ps(u2 + j)), _mm512_loadu_ps(h2 + j), acc);
        acc = _mm512_fmadd_ps(fast_sigmoid_avx512(_mm512_loadu_ps(u3 + j)), _mm512_loadu_ps(h3 + j), acc);
        _mm512_storeu_ps(mo + j, _mm512_mul_ps(acc, vc));
    }
    for (; j < j1; j++) {
        const float acc = sigmoidf(u0[j]) * h0[j] + sigmoidf(u1[j]) * h1[j] + sigmoidf(u2[j]) * h2[j] + sigmoidf(u3[j]) * h3[j];
        mo[j] = acc * invC;
    }
}

__attribute__((target("avx2,fma,f16c")))
static void hc_fmadd_avx2(float* dst, const float* sub, float w, int n) {
    const __m256 vw = _mm256_set1_ps(w);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(vw, _mm256_loadu_ps(sub + j), _mm256_loadu_ps(dst + j)));
    }
    for (; j < n; j++) dst[j] += w * sub[j];
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
static void hc_fmadd_avx512(float* dst, const float* sub, float w, int n) {
    const __m512 vw = _mm512_set1_ps(w);
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        _mm512_storeu_ps(dst + j, _mm512_fmadd_ps(vw, _mm512_loadu_ps(sub + j), _mm512_loadu_ps(dst + j)));
    }
    for (; j < n; j++) dst[j] += w * sub[j];
}

__attribute__((target("avx2")))
static void vec_add2_avx2(float* dst, const float* a, const float* b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 s = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), s));
    }
    for (; i < n; i++) dst[i] += a[i] + b[i];
}
#endif

static void grouped_rmsnorm(const float* x, const float* w, int T, int C, int H, float eps, float* out, ThreadPool* pool) {
    MicroClock::time_point t0{};
    if (g_micro.on) t0 = MicroClock::now();
    const int CH = C * H;
    const int n = T * C;
    auto fn = [&](int idx) {
        const int t = idx / C, s = idx % C;
        const size_t off = (size_t)t * CH + (size_t)s * H;
        rmsnorm(x + off, w + (size_t)s * H, H, eps, out + off);
    };
    // Coarse task granularity: one task per worker over a contiguous row range.
    // A row is only ~2*H flops, so per-row dispatch overhead dominated at T*C
    // rows per layer.
    static const int gn_thr = lb::env_get("GN_THR") ? std::max(1, std::atoi(lb::env_get("GN_THR"))) : 4;
    const int nt = (pool && pool->size() > 1 && n >= gn_thr)
                       ? std::min((int)pool->size(), n) : 1;
    HCW_T0(hq0);
    if (nt > 1) {
        pool->run(nt, [&](int k) {
            const int i0 = (int)((long long)n * k / nt);
            const int i1 = (int)((long long)n * (k + 1) / nt);
            for (int i = i0; i < i1; i++) fn(i);
        });
    } else {
        for (int i = 0; i < n; i++) fn(i);
    }
    HCW_ADD(T, 0, hq0);
    if (g_micro.on) g_micro.groupnorm += micro_ms(t0);
}

static void load_hc_weights(const LbtFile& f, const std::string& prefix, int C, int H, int lowrank, bool need_inject, LayerWeights::HcWeights* hc) {
    auto ld = [&](const std::string& name, LbLinear* l) {
        std::string e;
        if (!load_linear(f, name, l, &e)) fail("cannot load HC linear " + name + ": " + e);
    };
    hc->norm = f.vec_f32(prefix + "norm");
    if ((int)hc->norm.size() != C * H) fail("bad HC norm shape: " + prefix + "norm");
    ld(prefix + "down", &hc->down);
    ld(prefix + "up", &hc->up);
    if (hc->down.m != lowrank || hc->down.n != C * H || hc->up.m != C * H || hc->up.n != lowrank)
        fail("HC projection shape mismatch: " + prefix);
    if (need_inject) {
        const TensorRef& inj = f.get(prefix + "inject");
        if (inj.dtype != DT_F16 || inj.numel() != (uint64_t)C * C * H)
            fail("bad HC inject shape: " + prefix + "inject");
        hc->inject = (const uint16_t*)inj.data;
    }
}

static std::vector<int64_t> vec_i64(const LbtFile& f, const std::string& name) {
    const TensorRef& t = f.get(name);
    if (t.dtype != DT_U64) fail("expected U64/I64 tensor for " + name);
    const size_t n = t.nbytes / 8;
    std::vector<int64_t> out(n);
    std::memcpy(out.data(), t.data, n * 8);
    return out;
}

bool compute_dn_nt(const ModelConfig& c, bool dn_f16) {
    if (const char* e = lb::env_get("DN_NT")) return std::atoi(e) != 0;
    uint64_t n_dn = 0;
    for (int l = 0; l < c.num_layers; l++) if (l < (int)c.layer_full.size() && c.layer_full[l] == 0) n_dn++;
    const uint64_t elem_bytes = dn_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t dn_state_bytes = n_dn * (uint64_t)c.lin_v_heads * (uint64_t)c.lin_k_dim * (uint64_t)c.lin_v_dim * elem_bytes;
    static const uint64_t l3_bytes = veltra::detect_topology().l3_total_bytes;
    return (l3_bytes == 0) || (dn_state_bytes * 4ULL > l3_bytes * 3ULL);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void dn_conv_k4_avx2(float* qkv, float* lx, const float* cold, float* cnew, const float* cw,
                             int T, int Cc, int c0, int nc) {
    for (int c = 0; c < nc; c += 8) {
        const size_t ch = (size_t)c0 + c;
        __m256 w0 = _mm256_loadu_ps(cold + ch);
        __m256 w1 = _mm256_loadu_ps(cold + (size_t)Cc + ch);
        __m256 w2 = _mm256_loadu_ps(cold + (size_t)2 * Cc + ch);
        const __m256 k0 = _mm256_loadu_ps(cw + ch);
        const __m256 k1 = _mm256_loadu_ps(cw + (size_t)Cc + ch);
        const __m256 k2 = _mm256_loadu_ps(cw + (size_t)2 * Cc + ch);
        const __m256 k3 = _mm256_loadu_ps(cw + (size_t)3 * Cc + ch);
        for (int t = 0; t < T; t++) {
            float* p = qkv + (size_t)t * Cc + ch;
            const __m256 xin = _mm256_loadu_ps(p);
            if (lx) _mm256_storeu_ps(lx + (size_t)t * Cc + ch, xin);
            __m256 acc = _mm256_add_ps(_mm256_mul_ps(k0, w0), _mm256_mul_ps(k1, w1));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(k2, w2));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(k3, xin));
            _mm256_storeu_ps(p, acc);
            w0 = w1; w1 = w2; w2 = xin;
        }
        _mm256_storeu_ps(cnew + ch, w0);
        _mm256_storeu_ps(cnew + (size_t)Cc + ch, w1);
        _mm256_storeu_ps(cnew + (size_t)2 * Cc + ch, w2);
    }
}
#endif

}  // namespace

// ------------------------------------------------------------------------------------------------- loading
void Transformer::load_hybrid_layer(int i, LayerWeights& w) {
    const ModelConfig& c = cfg_;
    const std::string b = "blk." + std::to_string(i) + ".";
    auto ld = [&](const std::string& name, LbLinear* l) {
        std::string e;
        if (!load_linear(f_, name, l, &e)) fail("cannot load linear " + name + ": " + e);
    };
    w.full = c.layer_full[i] != 0;
    if (c.has_hc()) {
        load_hc_weights(f_, b + "attn_hc.", c.hc_count, c.hidden_size, c.hc_lowrank, true, &w.attn_hc);
        load_hc_weights(f_, b + "mlp_hc.", c.hc_count, c.hidden_size, c.hc_lowrank, true, &w.mlp_hc);
    }
    if (c.has_ple_at(i)) {
        const int H = c.hidden_size, CH = c.hc_count * H;
        auto& pl = w.ple;
        pl.valid = true;
        pl.ngram_size = c.ngram_size;
        pl.heads_per_ngram = c.heads_per_ngram;
        pl.ngram_heads = (c.ngram_size - 1) * c.heads_per_ngram;
        pl.head_dim = c.ple_embed_dim / pl.ngram_heads;
        pl.conv_k = c.ple_conv_kernel_size;
        pl.dilation = c.ngram_size;
        pl.state_len = (pl.conv_k - 1) * pl.dilation;
        pl.mult = vec_i64(f_, b + "ple.multipliers");
        pl.offsets = vec_i64(f_, b + "ple.head_offsets");
        pl.vocab_sizes = vec_i64(f_, b + "ple.head_vocab_sizes");
        pl.emb = &f_.get(b + "ple.ngram_emb");
        pl.emb_scale = f_.find(b + "ple.ngram_emb.scale");
        ld(b + "ple.key_proj", &pl.key_proj);
        ld(b + "ple.value_proj", &pl.value_proj);
        pl.norm_key = f_.vec_f32(b + "ple.norm_key");
        pl.norm_query = f_.vec_f32(b + "ple.norm_query");
        pl.norm_conv = f_.vec_f32(b + "ple.norm_conv");
        const std::vector<float> pconv = f_.vec_f32(b + "ple.conv");
        if ((int)pconv.size() != CH * pl.conv_k) fail("bad ple.conv shape in layer " + std::to_string(i));
        pl.conv_t.resize(pconv.size());
        for (int ch = 0; ch < CH; ch++) for (int j = 0; j < pl.conv_k; j++) pl.conv_t[(size_t)j * CH + ch] = pconv[(size_t)ch * pl.conv_k + j];
        if ((int)ple_st_.size() <= i) ple_st_.resize(c.num_layers);
        PleLayerState& ps = ple_st_[i];
        const int ctx_len = std::max(1, pl.ngram_size - 1);
        const int eos_id = c.ple_eos_token_id >= 0 ? c.ple_eos_token_id : (c.eos_token_ids.empty() ? 0 : c.eos_token_ids[0]);
        for (int k = 0; k < 2; k++) {
            ps.ctx_tok[k].assign(ctx_len, eos_id);
            ps.conv[k].assign((size_t)pl.state_len * CH, 0.f);
        }
        ps.lconv.assign((size_t)kDnLogMax * CH, 0.f);
    }
    if (w.full) {
        int n = 0;
        for (int j = 0; j < i; j++) n += c.layer_full[j];
        w.kvl = n;
        if (c.qk_norm) { w.q_norm = f_.vec_f32(b + "q_norm"); w.k_norm = f_.vec_f32(b + "k_norm"); }
        ld(b + "q", &w.q); ld(b + "k", &w.k); ld(b + "v", &w.v); ld(b + "o", &w.o);
        const int qrows = c.num_heads * c.head_dim * (c.attn_output_gate ? 2 : 1);
        if (w.q.m != qrows || w.k.m != c.num_kv_heads * c.head_dim || w.o.n != c.num_heads * c.head_dim) fail("attention shape mismatch in layer " + std::to_string(i));
        if (c.has_qsa()) {
            w.qsa.valid = true;
            ld(b + "idx.qk", &w.qsa.qk);
            w.qsa.q_norm = f_.vec_f32(b + "idx.q_norm");
            w.qsa.k_norm = f_.vec_f32(b + "idx.k_norm");
            const int inh = c.indexer_n_heads, ikvh = c.indexer_kv_heads, ihd = c.indexer_head_dim;
            if (w.qsa.qk.m != (inh + ikvh) * ihd || w.qsa.qk.n != c.hidden_size ||
                (int)w.qsa.q_norm.size() != ihd || (int)w.qsa.k_norm.size() != ihd)
                fail("QSA indexer shape mismatch in layer " + std::to_string(i));
        }
    } else {
        const int KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, H = c.hidden_size, Cc = 2 * KH * dk + VH * dv;
        ld(b + "dn.qkv", &w.dn_qkv); ld(b + "dn.z", &w.dn_z); ld(b + "dn.out", &w.dn_out);
        if (w.dn_qkv.m != Cc || w.dn_z.m != VH * dv || w.dn_out.n != VH * dv || w.dn_out.m != H) fail("DeltaNet shape mismatch in layer " + std::to_string(i));
        const TensorRef& ta = f_.get(b + "dn.a");
        const TensorRef& tb = f_.get(b + "dn.b");
        if (ta.dtype != DT_F16 || tb.dtype != DT_F16 || ta.numel() != (uint64_t)VH * H || tb.numel() != (uint64_t)VH * H) fail("bad dn.a / dn.b in layer " + std::to_string(i));
        w.dn_a = (const uint16_t*)ta.data;
        w.dn_b = (const uint16_t*)tb.data;
        const std::vector<float> conv = f_.vec_f32(b + "dn.conv");   // [C][kernel]
        if ((int)conv.size() != Cc * c.lin_conv) fail("bad dn.conv in layer " + std::to_string(i));
        w.dn_conv_t.resize(conv.size());
        for (int ch = 0; ch < Cc; ch++) for (int j = 0; j < c.lin_conv; j++) w.dn_conv_t[(size_t)j * Cc + ch] = conv[(size_t)ch * c.lin_conv + j];
        w.dn_A = f_.vec_f32(b + "dn.A_log");
        w.dn_dt = f_.vec_f32(b + "dn.dt_bias");
        w.dn_norm = f_.vec_f32(b + "dn.norm");
        if ((int)w.dn_A.size() != VH || (int)w.dn_dt.size() != VH || (int)w.dn_norm.size() != dv) fail("bad dn.A_log / dn.dt_bias / dn.norm in layer " + std::to_string(i));
        for (float& a : w.dn_A) a = -std::exp(a);   // store -exp(A_log): g = A * softplus(a + dt_bias)
        DnLayerState& st = dn_[i];
        const size_t ns = (size_t)VH * dk * dv, nc = (size_t)(c.lin_conv - 1) * Cc;
        for (int k = 0; k < 2; k++) {
            if (dn_f16_) st.S16[k].assign(ns, (uint16_t)0);
            else st.S[k].assign(ns, 0.f);
            st.conv[k].assign(nc, 0.f);
        }
        st.lx.assign((size_t)kDnLogMax * Cc, 0.f);
        st.lk.assign((size_t)kDnLogMax * KH * dk, 0.f);
        st.ld.assign((size_t)kDnLogMax * VH * dv, 0.f);
        st.la.assign((size_t)kDnLogMax * VH, 0.f);
        st.rk.assign((size_t)kDnLogMax * KH * dk, 0.f); st.rd.assign((size_t)kDnLogMax * VH * dv, 0.f); st.ra.assign((size_t)kDnLogMax * VH, 0.f); st.lazy_n = 0;
        dn_nt_ = compute_dn_nt(c, dn_f16_);
    }
    if (c.shared_expert_inter > 0 && f_.has(b + "sh_gate")) {
        ld(b + "sh.gate", &w.sh_gate_w); ld(b + "sh.up", &w.sh_up); ld(b + "sh.down", &w.sh_down);
        const TensorRef& r = f_.get(b + "sh_gate");
        if (r.dtype != DT_F16 || r.numel() != (uint64_t)c.hidden_size) fail("bad sh_gate in layer " + std::to_string(i));
        w.sh_router = (const uint16_t*)r.data;
        if (w.sh_gate_w.m != c.shared_expert_inter || w.sh_down.m != c.hidden_size) fail("shared expert shape mismatch in layer " + std::to_string(i));
        w.shared = true;
    }
}

// ------------------------------------------------------------------------------------------------- state management
// The DeltaNet state cannot be rewound by lowering KvCache::len. Every forward writes the NEW state into the second buffer of each layer (the committed
// one stays intact) and leaves it pending; the next forward(start) decides what survives: start == end of the chain keeps all of it (buffer swap),
// start inside the chain (a speculative verify that rejected a draft) replays the first n tokens from the log, start == the chain's start discards it,
// start == 0 resets everything. Any other start is an error (the state has no snapshot there).
void Transformer::hyb_commit(int n) {
    DgScope dg_roll(DG_ROLLBACK);
    if (dgs().on) { dgs().roll_calls++; if (n < dn_pend_T_) { dgs().roll_partial++; dgs().roll_ntok += n; } }
    const ModelConfig& c = cfg_;
    const int KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, Cc = 2 * KH * dk + VH * dv, Km1 = c.lin_conv - 1;
    if (n < dn_pend_T_) {
        if (!dn_logged_) fail("hybrid state: partial rollback of a chain longer than the replay log");
        int dn_l[256], n_dn = 0;
        for (int l = 0; l < c.num_layers; l++) if (!layers_[l].full) dn_l[n_dn++] = l;
        const int grp = VH / KH;
        static const int hlazy = lb::env_get("HCW_LAZY") ? std::atoi(lb::env_get("HCW_LAZY")) : 0;
        const bool lazy = hlazy && dn_f16_ && n > 0 && pool_.size() > 1;
        if (lazy) {   // keep a private copy of the first n logged rows: the next forward overwrites lk/ld/la with its own log
            for (int i = 0; i < n_dn; i++) {
                DnLayerState& st = dn_[dn_l[i]];
                std::memcpy(st.rk.data(), st.lk.data(), (size_t)n * KH * dk * 4);
                std::memcpy(st.rd.data(), st.ld.data(), (size_t)n * VH * dv * 4);
                std::memcpy(st.ra.data(), st.la.data(), (size_t)n * VH * 4);
                st.lazy_n = n;
            }
        }
        pool_.run(n_dn * VH, [&](int ti) {
            const int l = dn_l[ti / VH], h = ti % VH;
            DnLayerState& st = dn_[l];
            const int a = st.cur, bnew = st.cur ^ 1;
            const size_t off = (size_t)h * dk * dv;
            const int kh = h / grp;
            if (lazy) {}   // state replay deferred (conv state below is replayed now: it is tiny and its log is overwritten by the next forward)
            else if (dn_f16_) {
                dn_head_replay_chain16(dk, dv, n, st.S16[a].data() + off, st.S16[bnew].data() + off,
                                       &st.lk[(size_t)kh * dk], (size_t)KH * dk,
                                       &st.ld[(size_t)h * dv], (size_t)VH * dv,
                                       &st.la[h], (size_t)VH, dn_nt_);
            } else {
                dn_head_replay_chain(dk, dv, n, st.S[a].data() + off, st.S[bnew].data() + off,
                                     &st.lk[(size_t)kh * dk], (size_t)KH * dk,
                                     &st.ld[(size_t)h * dv], (size_t)VH * dv,
                                     &st.la[h], (size_t)VH, dn_nt_);
            }
            const int c0 = (h * Cc) / VH, c1 = ((h + 1) * Cc) / VH;
            for (int j = 0; j < Km1; j++) {
                const int src = n + j;
                const float* sptr = src < Km1 ? &st.conv[a][(size_t)src * Cc] : &st.lx[(size_t)(src - Km1) * Cc];
                std::memcpy(&st.conv[bnew][(size_t)j * Cc + c0], sptr + c0, (size_t)(c1 - c0) * 4);
            }
        });
    }
    for (int l = 0; l < c.num_layers; l++) if (!layers_[l].full) dn_[l].cur ^= 1;
    // Also commit/rollback PLE state (dilated conv1d state + context token history)
    for (int l = 0; l < c.num_layers; l++) {
        if (!layers_[l].ple.valid) continue;
        PleLayerState& ps = ple_st_[l];
        const auto& pl = layers_[l].ple;
        const int CH = c.hc_count * c.hidden_size, ctx_len = std::max(1, pl.ngram_size - 1);
        const int a = ps.cur, bnew = ps.cur ^ 1;
        if (n < dn_pend_T_) {
            for (int j = 0; j < ctx_len; j++) {
                const int idx = n + j;
                ps.ctx_tok[bnew][j] = idx < ctx_len ? ps.ctx_tok[a][idx] : ps.ltok[idx - ctx_len];
            }
            for (int j = 0; j < pl.state_len; j++) {
                const int src = n + j;
                const float* sp = src < pl.state_len ? &ps.conv[a][(size_t)src * CH] : &ps.lconv[(size_t)(src - pl.state_len) * CH];
                std::memcpy(&ps.conv[bnew][(size_t)j * CH], sp, (size_t)CH * 4);
            }
        }
        ps.cur ^= 1;
    }
    dn_pos_ = dn_pend_start_ + n;
    dn_pending_ = false;
}

void Transformer::hyb_commit_path(const int* path, int n_keep) {
    DgScope dg_roll(DG_ROLLBACK);
    if (!dn_pending_ || n_keep <= 0 || n_keep > dn_pend_T_) fail("hyb_commit_path: invalid n_keep");
    if (!dn_logged_) fail("hyb_commit_path: tree pass exceeded kDnLogMax");
    const ModelConfig& c = cfg_;
    const int KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, Cc = 2 * KH * dk + VH * dv, Km1 = c.lin_conv - 1;
    int dn_l[256], n_dn = 0;
    for (int l = 0; l < c.num_layers; l++) if (!layers_[l].full) dn_l[n_dn++] = l;
    const int grp = VH / KH;
    static const int hlazy = lb::env_get("HCW_LAZY") ? std::atoi(lb::env_get("HCW_LAZY")) : 0;
    const bool lazy = hlazy && dn_f16_ && pool_.size() > 1;
    if (lazy) {
        for (int i = 0; i < n_dn; i++) {
            DnLayerState& st = dn_[dn_l[i]];
            for (int k = 0; k < n_keep; k++) {
                const int p = path[k];
                std::memcpy(&st.rk[(size_t)k * KH * dk], &st.lk[(size_t)p * KH * dk], (size_t)KH * dk * 4);
                std::memcpy(&st.rd[(size_t)k * VH * dv], &st.ld[(size_t)p * VH * dv], (size_t)VH * dv * 4);
                std::memcpy(&st.ra[(size_t)k * VH], &st.la[(size_t)p * VH], (size_t)VH * 4);
            }
            st.lazy_n = n_keep;
        }
    }
    pool_.run(n_dn * VH, [&](int ti) {
        const int l = dn_l[ti / VH], h = ti % VH;
        DnLayerState& st = dn_[l];
        const int a = st.cur, bnew = st.cur ^ 1;
        const size_t off = (size_t)h * dk * dv;
        const int kh = h / grp;
        if (!lazy) {
            if (dn_f16_) {
                const uint16_t* sinp = st.S16[a].data() + off;
                uint16_t* sout = st.S16[bnew].data() + off;
                for (int k = 0; k < n_keep; k++) {
                    const int p = path[k];
                    dn_head_replay_chain16(dk, dv, 1, k == 0 ? sinp : sout, sout,
                                           &st.lk[(size_t)p * KH * dk + (size_t)kh * dk], (size_t)KH * dk,
                                           &st.ld[(size_t)p * VH * dv + (size_t)h * dv], (size_t)VH * dv,
                                           &st.la[(size_t)p * VH + h], (size_t)VH, dn_nt_);
                }
            } else {
                const float* sinp = st.S[a].data() + off;
                float* sout = st.S[bnew].data() + off;
                for (int k = 0; k < n_keep; k++) {
                    const int p = path[k];
                    dn_head_replay_chain(dk, dv, 1, k == 0 ? sinp : sout, sout,
                                         &st.lk[(size_t)p * KH * dk + (size_t)kh * dk], (size_t)KH * dk,
                                         &st.ld[(size_t)p * VH * dv + (size_t)h * dv], (size_t)VH * dv,
                                         &st.la[(size_t)p * VH + h], (size_t)VH, dn_nt_);
                }
            }
        }
        const int c0 = (h * Cc) / VH, c1 = ((h + 1) * Cc) / VH;
        for (int j = 0; j < Km1; j++) {
            const int idx = n_keep - (Km1 - j);
            const float* sptr = idx >= 0 ? &st.lx[(size_t)path[idx] * Cc] : &st.conv[a][(size_t)(Km1 + idx) * Cc];
            std::memcpy(&st.conv[bnew][(size_t)j * Cc + c0], sptr + c0, (size_t)(c1 - c0) * 4);
        }
    });
    for (int l = 0; l < c.num_layers; l++) if (!layers_[l].full) dn_[l].cur ^= 1;
    for (int l = 0; l < c.num_layers; l++) {
        if (!layers_[l].ple.valid) continue;
        PleLayerState& ps = ple_st_[l];
        const auto& pl = layers_[l].ple;
        const int CH = c.hc_count * c.hidden_size, ctx_len = std::max(1, pl.ngram_size - 1);
        const int a = ps.cur, bnew = ps.cur ^ 1;
        for (int j = 0; j < ctx_len; j++) {
            const int idx = n_keep - (ctx_len - j);
            ps.ctx_tok[bnew][j] = idx >= 0 ? ps.ltok[path[idx]] : ps.ctx_tok[a][ctx_len + idx];
        }
        for (int j = 0; j < pl.state_len; j++) {
            const int idx = n_keep - (pl.state_len - j);
            const float* sp = idx >= 0 ? &ps.lconv[(size_t)path[idx] * CH] : &ps.conv[a][(size_t)(pl.state_len + idx) * CH];
            std::memcpy(&ps.conv[bnew][(size_t)j * CH], sp, (size_t)CH * 4);
        }
        ps.cur ^= 1;
    }
    // Compact KV cache along path[0..n_keep-1] (topological order => path[i] >= i, safe forward copy)
    const int start = dn_pend_start_;
    bool need_kv = false;
    for (int i = 0; i < n_keep; i++) if (path[i] != i) { need_kv = true; break; }
    if (need_kv) {
        const size_t ms = (size_t)kv_.max_seq, hd = (size_t)kv_.head_dim, nb = (size_t)kv_.nb;
        const bool i8 = kv_.mode == KvMode::Int8;
        for (int l = 0; l < c.num_layers; l++) {
            if (!layers_[l].full || layers_[l].kvl < 0) continue;
            const int kvl = layers_[l].kvl;
            for (int h = 0; h < kv_.kv_heads; h++) {
                const size_t base = ((size_t)kvl * kv_.kv_heads + h) * ms;
                for (int i = 0; i < n_keep; i++) {
                    if (path[i] == i) continue;
                    const size_t dst = base + (size_t)(start + i), src = base + (size_t)(start + path[i]);
                    if (i8) {
                        std::memcpy(&kv_.k8[dst * hd], &kv_.k8[src * hd], hd);
                        std::memcpy(&kv_.v8[dst * hd], &kv_.v8[src * hd], hd);
                        std::memcpy(&kv_.ks[dst * nb], &kv_.ks[src * nb], nb * 4);
                        std::memcpy(&kv_.vs[dst * nb], &kv_.vs[src * nb], nb * 4);
                    } else {
                        std::memcpy(&kv_.kf[dst * hd], &kv_.kf[src * hd], hd * 4);
                        std::memcpy(&kv_.vf[dst * hd], &kv_.vf[src * hd], hd * 4);
                    }
                }
            }
        }
    }
    kv_.len = start + n_keep;
    if (c.has_qsa() && !qsa_kv_.empty()) {
        const int R = std::max(1, c.indexer_compress_ratio), ihd = c.indexer_head_dim;
        const int rd = c.rotary_dim > 0 ? c.rotary_dim : c.head_dim, half = rope_half_;
        static const bool qsa_skip = !(lb::env_get("QSA_SKIP") && std::atoi(lb::env_get("QSA_SKIP")) == 0);
        const bool qsa_dead = qsa_skip && kv_.max_seq < (c.indexer_budget / R + 1) * R;
        if (!qsa_dead) {
            const int b0 = start / R, b1 = (start + n_keep) / R - 1;
            for (int l = 0; l < c.num_layers; l++) {
                if (!layers_[l].full || layers_[l].kvl < 0 || !layers_[l].qsa.valid) continue;
                QsaLayerCache& qc = qsa_kv_[layers_[l].kvl];
                if (qc.raw_k.empty()) continue;
                if (need_kv) {
                    for (int i = 0; i < n_keep; i++) {
                        if (path[i] == i) continue;
                        std::memcpy(&qc.raw_k[(size_t)(start + i) * ihd],
                                    &qc.raw_k[(size_t)(start + path[i]) * ihd], (size_t)ihd * 4);
                    }
                }
                for (int b = b0; b <= b1; b++) {
                    const int p0 = b * R;
                    float mean_k[512];
                    for (int j = 0; j < ihd; j++) mean_k[j] = 0.f;
                    for (int r = 0; r < R; r++) {
                        const float* rk = &qc.raw_k[(size_t)(p0 + r) * ihd];
                        for (int j = 0; j < ihd; j++) mean_k[j] += rk[j];
                    }
                    const float invR = 1.f / (float)R;
                    for (int j = 0; j < ihd; j++) mean_k[j] *= invR;
                    float* dst = &qc.comp_k[(size_t)b * ihd];
                    rmsnorm(mean_k, layers_[l].qsa.k_norm.data(), ihd, c.rms_norm_eps, dst);
                    rope_inplace(dst, rd, &rope_cos_[(size_t)p0 * half], &rope_sin_[(size_t)p0 * half]);
                }
            }
        }
    }
    dn_pos_ = start + n_keep;
    dn_pending_ = false;
}

void Transformer::hyb_lazy_flush(int l) {
    DnLayerState& st = dn_[l];
    if (st.lazy_n <= 0) return;
    const ModelConfig& c = cfg_;
    const int KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, grp = VH / KH;
    const int n = st.lazy_n;
    pool_.run(VH, [&](int h) {
        const size_t off = (size_t)h * dk * dv;
        const int kh = h / grp;
        dn_head_replay_chain16(dk, dv, n, st.S16[st.cur ^ 1].data() + off, st.S16[st.cur].data() + off,
                               &st.rk[(size_t)kh * dk], (size_t)KH * dk, &st.rd[(size_t)h * dv], (size_t)VH * dv, &st.ra[h], (size_t)VH, dn_nt_);
    });
    st.lazy_n = 0;
}
void Transformer::hyb_lazy_flush_all() {
    for (int l = 0; l < cfg_.num_layers; l++) if (!layers_[l].full && dn_[l].lazy_n > 0) hyb_lazy_flush(l);
}

void Transformer::hyb_begin(int start, int T, const ForwardOpts& o) {
    if (o.draft) fail("draft (layer-skip) passes are not supported on hybrid DeltaNet models");
    const ModelConfig& c = cfg_;
    if (start == 0) {   // new sequence: zero state
        for (int l = 0; l < c.num_layers; l++) {
            if (!layers_[l].full) {
                DnLayerState& st = dn_[l];
                st.lazy_n = 0;
                if (dn_f16_) std::fill(st.S16[st.cur].begin(), st.S16[st.cur].end(), (uint16_t)0);
                else std::fill(st.S[st.cur].begin(), st.S[st.cur].end(), 0.f);
                std::fill(st.conv[st.cur].begin(), st.conv[st.cur].end(), 0.f);
            }
            if (layers_[l].ple.valid) {
                PleLayerState& ps = ple_st_[l];
                const int eos_id = c.ple_eos_token_id >= 0 ? c.ple_eos_token_id : (c.eos_token_ids.empty() ? 0 : c.eos_token_ids[0]);
                std::fill(ps.ctx_tok[ps.cur].begin(), ps.ctx_tok[ps.cur].end(), eos_id);
                std::fill(ps.conv[ps.cur].begin(), ps.conv[ps.cur].end(), 0.f);
            }
        }
        dn_pos_ = 0; dn_pending_ = false;
    } else if (dn_pending_) {
        const int ps = dn_pend_start_, pt = dn_pend_T_;
        if (start == ps + pt) hyb_commit(pt);
        else if (start > ps && start < ps + pt) hyb_commit(start - ps);
        else if (start == ps) dn_pending_ = false;
        else fail("hybrid state: forward at position " + std::to_string(start) + " but the DeltaNet state is at " + std::to_string(ps) + " (+" + std::to_string(pt) + " pending)");
    }
    if (start != dn_pos_) fail("hybrid state: forward at position " + std::to_string(start) + " but the committed DeltaNet state is at " + std::to_string(dn_pos_) +
                               " (no prefix reuse / snapshot for DeltaNet models)");
    dn_pending_ = true; dn_pend_start_ = start; dn_pend_T_ = T;
    dn_logged_ = T <= kDnLogMax;
}

// ------------------------------------------------------------------------------------------------- mixers
void Transformer::hyb_mixer(int l, int T, int start, bool use_res) {
    const LayerWeights& w = layers_[l];
    const int H = cfg_.hidden_size;
    { DgScope dg_mx(DG_OVERIG); if (w.full) hyb_attention(l, T, start, use_res); else hyb_deltanet(l, T, use_res); }
    if (!cfg_.has_hc()) {
        DgScope dg_rs(DG_RESID);
        for (size_t i = 0; i < (size_t)T * H; i++) x_[i] += o_[i];
    }
}

// ---- hc_pre fusion (F1 norm+prep, F2 silu in the combine, F3 mix in the up region + inject dots in the down region). Hooks run inside nibble_forward_multi. ----
struct HcFuse {
    const float* hyper; const float* norm_w; float* norm_out; const uint16_t* inject; float* inj_out;
    const float* u; float* mixed;
    int T, C, H, CH; float eps, invC;
    float* hyper_w = nullptr; const float* pend_sub = nullptr; const float* pend_inj = nullptr;   // F5: pending inject applied to token t's rows before the norm
};
static void hcf_pre(void* c, int t) {   // F1: the four RMSNorm rows of token t (interleaved sum-of-squares chains), written where the old grouped_rmsnorm wrote them
    const HcFuse* f = (const HcFuse*)c;
#if defined(__x86_64__) || defined(_M_X64)
    if (f->pend_sub)
        for (int s = 0; s < f->C; s++) hc_fmadd_avx2(f->hyper_w + (size_t)t * f->CH + (size_t)s * f->H, f->pend_sub + (size_t)t * f->H, f->pend_inj[(size_t)t * f->C + s], f->H);
#endif
    rmsnorm_rows(f->hyper + (size_t)t * f->CH, f->norm_w, f->C, f->C, f->H, f->eps, f->norm_out + (size_t)t * f->CH);
}
static void hcf_silu(void* c, float* y, size_t n) {   // F2: SiLU-scale of the combined down outputs (same vector kernel as before)
#if defined(__x86_64__) || defined(_M_X64)
    hc_silu_scale_avx2(y, n, ((const HcFuse*)c)->invC);
#endif
}
static void hcf_inj(void* c, int s) {   // F3a: inject gate s for all T tokens (weights read once; dot_f16_multi is bit-identical to dot_f16 per token)
    const HcFuse* f = (const HcFuse*)c;
    for (int t0 = 0; t0 < f->T; t0 += 4) {
        const int k = std::min(4, f->T - t0);
        float r[4];
        dot_f16_multi(f->norm_out + (size_t)t0 * f->CH, (size_t)f->CH, f->inject + (size_t)s * f->CH, f->CH, k, r);
        for (int i = 0; i < k; i++) f->inj_out[(size_t)(t0 + i) * f->C + s] = 2.f * sigmoidf(r[i] * f->invC);
    }
}
static void hcf_mix(void* c, int j0, int j1) {   // F3b: mix of output columns [j0, j1) for all tokens
    const HcFuse* f = (const HcFuse*)c;
#if defined(__x86_64__) || defined(_M_X64)
    for (int t = 0; t < f->T; t++)
        hc_mix4_chunk_avx2(f->norm_out + (size_t)t * f->CH, f->u + (size_t)t * f->CH, f->H, j0, j1, f->invC, f->mixed + (size_t)t * f->H);
#endif
}
static void hcf_pre_at(void* c, int t, float* norm_dst) {
    const HcFuse* f = (const HcFuse*)c;
#if defined(__x86_64__) || defined(_M_X64)
    if (f->pend_sub)
        for (int s = 0; s < f->C; s++) hc_fmadd_avx2(f->hyper_w + (size_t)t * f->CH + (size_t)s * f->H, f->pend_sub + (size_t)t * f->H, f->pend_inj[(size_t)t * f->C + s], f->H);
#endif
    rmsnorm_rows(f->hyper + (size_t)t * f->CH, f->norm_w, f->C, f->C, f->H, f->eps, norm_dst);
}
static void hcf_inj_tok(void* c, int t, const float* norm_t) {
    const HcFuse* f = (const HcFuse*)c;
    for (int s = 0; s < f->C; s++)
        f->inj_out[(size_t)t * f->C + s] = 2.f * sigmoidf(dot_f16(norm_t, f->inject + (size_t)s * f->CH, f->CH) * f->invC);
}
static void hcf_mix_loc_at(void* c, int t, const float* norm_t, const float* u_loc, int j0, int j1) {
    const HcFuse* f = (const HcFuse*)c;
#if defined(__x86_64__) || defined(_M_X64)
    hc_mix4_chunk_avx2(norm_t, u_loc, f->H, j0, j1, f->invC, f->mixed + (size_t)t * f->H, 64, -j0);
#endif
}
static bool g_hcw_nofuse = false, g_hcw_in_verify = false;
void Transformer::hyb_hc_flush_pending() {
    if (!hc_pend_.on) return;
    hc_pend_.on = false;
    hyb_hc_inject(hc_pend_.hyper, hc_pend_.sub, hc_pend_.inj, hc_pend_.T);
}
void Transformer::hyb_hc_inject_defer(float* hyper, const float* sub_out, const float* inj, int T, bool allow) {
    static const int hf5 = lb::env_get("HCW_F5") ? std::atoi(lb::env_get("HCW_F5")) : 1;
    static const int hf1 = lb::env_get("HCW_F1") ? std::atoi(lb::env_get("HCW_F1")) : 1;
    hyb_hc_flush_pending();
    if (!(allow && hf5 && hf1 && !g_hcw_nofuse && cfg_.hc_count == 4 && isa_ == Isa::Avx2 && cpu_has_f16c_fma() && pool_.size() > 1 && T <= 64 && T * 4 <= 256)) {
        hyb_hc_inject(hyper, sub_out, inj, T);
        return;
    }
    hc_pend_.on = true; hc_pend_.hyper = hyper; hc_pend_.sub = sub_out; hc_pend_.T = T;
    std::memcpy(hc_pend_.inj, inj, (size_t)T * 4 * sizeof(float));   // the weights live in hc_inj_, which the next pre overwrites
}
static long g_hcw_vcalls = 0, g_hcw_vbad = 0;
struct HcwVerifyDump { ~HcwVerifyDump() { if (g_hcw_vcalls) std::fprintf(stderr, "HCW_VERIFY hc_pre calls=%ld mismatching=%ld\n", g_hcw_vcalls, g_hcw_vbad); } } g_hcw_vdump;

void Transformer::hyb_hc_pre(const LayerWeights::HcWeights& hc, const float* hyper, int T, bool use_res, float* mixed_out, float* inj_out) {
    const int C = cfg_.hc_count, H = cfg_.hidden_size, CH = C * H, R = cfg_.hc_lowrank;
    hc_norm_buf_.resize((size_t)T * CH);
    hc_d_buf_.resize((size_t)T * R);
    hc_u_buf_.resize((size_t)T * CH);
    static const int hf1 = lb::env_get("HCW_F1") ? std::atoi(lb::env_get("HCW_F1")) : 1;
    static const int hf2 = lb::env_get("HCW_F2") ? std::atoi(lb::env_get("HCW_F2")) : 1;
    static const int hf3 = lb::env_get("HCW_F3") ? std::atoi(lb::env_get("HCW_F3")) : 1;
    static const bool hverify = lb::env_get("HCW_VERIFY") && std::atoi(lb::env_get("HCW_VERIFY")) != 0;
    if (hc_pend_.on && !(hf1 && !g_hcw_nofuse && hyper == hc_pend_.hyper && T == hc_pend_.T)) hyb_hc_flush_pending();
    static const bool hc_fuse_tile = lb::env_get("HC_FUSE_TILE") && std::atoi(lb::env_get("HC_FUSE_TILE")) != 0;   // opt-in: prefill-sized forwards, see docs/CPU_TUNING.md
    const bool can_fuse_tile = hf1 && !g_hcw_nofuse && hc_fuse_tile && C == 4 && isa_ == Isa::Avx2 && cpu_has_f16c_fma() && pool_.size() > 1 && T >= 8 && T <= 1024 &&
                               (H % 64) == 0 && hc.down.is_nibble() && hc.up.is_nibble() && hc.down.nib.ntile > 0 && hc.up.nib.ntile > 0 && hc.down.bias.empty() && hc.up.bias.empty() &&
                               lscratch_.tile_act && !get_nibble_act_tile();
    const bool can_fuse = hf1 && !g_hcw_nofuse && C == 4 && isa_ == Isa::Avx2 && cpu_has_f16c_fma() && pool_.size() > 1 && T <= 64 && (H % 64) == 0 &&
                          hc.down.is_nibble() && hc.up.is_nibble() && hc.down.nib.ntile > 0 && hc.up.nib.ntile > 0 && !lscratch_.tile_act && !get_nibble_act_tile();
    if (hc_pend_.on && !can_fuse && !can_fuse_tile) hyb_hc_flush_pending();   // a deferred inject must never outlive a pre that cannot apply it
    if (lb::env_get("HCW_DBG")) { static int shown = 0; if (shown++ < 3) std::fprintf(stderr, "HCW_DBG hf1=%d nofuse=%d C=%d isa=%d f16c=%d pool=%d T=%d H=%d down_nib=%d up_nib=%d dnt=%d upt=%d tile_act=%d nibtile=%d can=%d\n", hf1, (int)g_hcw_nofuse, C, (int)isa_, (int)cpu_has_f16c_fma(), pool_.size(), T, H, (int)hc.down.is_nibble(), (int)hc.up.is_nibble(), hc.down.nib.ntile, hc.up.nib.ntile, (int)lscratch_.tile_act, (int)get_nibble_act_tile(), (int)can_fuse); }
    if (hverify && (can_fuse || can_fuse_tile) && !g_hcw_in_verify) {   // run fused, keep its outputs, run the unfused reference, compare bitwise
        g_hcw_in_verify = true;
        const bool had_pend = hc_pend_.on;
        std::vector<float> hyper0, pend_sub0, pend_inj0;
        if (had_pend) {   // snapshot what a deferred inject will modify, so the reference can redo it separately
            hyper0.assign(hc_pend_.hyper, hc_pend_.hyper + (size_t)T * CH);
            pend_sub0.assign(hc_pend_.sub, hc_pend_.sub + (size_t)T * H);
            pend_inj0.assign(hc_pend_.inj, hc_pend_.inj + (size_t)T * C);
        }
        hyb_hc_pre(hc, hyper, T, use_res, mixed_out, inj_out);
        const bool hi = inj_out && hc.inject;
        std::vector<float> m1(mixed_out, mixed_out + (size_t)T * H), i1, d1(hc_d_buf_), u1(hc_u_buf_), n1(hc_norm_buf_), hy1;
        if (hi) i1.assign(inj_out, inj_out + (size_t)T * C);
        if (had_pend) {
            hy1.assign(hyper, hyper + (size_t)T * CH);
            std::memcpy(const_cast<float*>(hyper), hyper0.data(), (size_t)T * CH * 4);
            hyb_hc_inject(const_cast<float*>(hyper), pend_sub0.data(), pend_inj0.data(), T);   // reference: separate inject
        }
        g_hcw_nofuse = true;
        hyb_hc_pre(hc, hyper, T, use_res, mixed_out, inj_out);
        g_hcw_nofuse = false; g_hcw_in_verify = false;
        g_hcw_vcalls++;
        bool bad = (had_pend && std::memcmp(hy1.data(), hyper, hy1.size() * 4)) || std::memcmp(m1.data(), mixed_out, m1.size() * 4) ||
                   (!can_fuse_tile && (std::memcmp(d1.data(), hc_d_buf_.data(), d1.size() * 4) ||   // the tiled path keeps d / u / norm in per-thread buffers
                   std::memcmp(u1.data(), hc_u_buf_.data(), u1.size() * 4) || std::memcmp(n1.data(), hc_norm_buf_.data(), n1.size() * 4))) ||
                   (hi && std::memcmp(i1.data(), inj_out, i1.size() * 4));
        if (bad) { g_hcw_vbad++; if (g_hcw_vbad <= 5) std::fprintf(stderr, "HCW_VERIFY MISMATCH T=%d tiled=%d\n", T, (int)can_fuse_tile); }
        return;
    }
    if (can_fuse_tile) {
        HcFuse hf{hyper, hc.norm.data(), nullptr, hc.inject, inj_out, nullptr, mixed_out, T, C, H, CH, cfg_.rms_norm_eps, 1.f / (float)C};
        if (hc_pend_.on) { hf.hyper_w = hc_pend_.hyper; hf.pend_sub = hc_pend_.sub; hf.pend_inj = hc_pend_.inj; }
        const HcFusedOps ops{hcf_silu, hcf_pre_at, (inj_out && hc.inject) ? hcf_inj_tok : nullptr, hcf_mix_loc_at, &hf, H};
        if (nibble_hc_fused_tile(hc.down, hc.up, isa_, T, hc_d_buf_.data(), ops, lscratch_, &pool_)) { hc_pend_.on = false; return; }
        hyb_hc_flush_pending();   // the kernel declined (shape or thread count) before touching anything: take the regular path
    }
    HCW_T0(hp0); HCW_CTX(2);
    if (T <= 2 && hc.down.is_nibble() && hc.up.is_nibble() && hc.down.nib.ntile > 0 && hc.up.nib.ntile > 0) {   // idle pool threads warm the down-projection weights while this thread does the serial norm/quantisation
        const size_t dbytes = (size_t)(pad_rows(hc.down.m) / kRowBlock) * (size_t)hc.down.nib.ntile * (size_t)4096;
        pool_.prefetch_async(hc.down.nib.w, dbytes, hc.up.nib.w, (size_t)(pad_rows(hc.up.m) / kRowBlock) * (size_t)hc.up.nib.ntile * (size_t)4096);
    }
    const float invC = 1.f / (float)C;
    const size_t tr = (size_t)T * R;
    const bool has_inj = (inj_out && hc.inject);
    bool inj_done = false, mix_done = false;
    MicroClock::time_point mt0{};
    if (can_fuse) {
        HcFuse hf{hyper, hc.norm.data(), hc_norm_buf_.data(), hc.inject, inj_out, hc_u_buf_.data(), mixed_out, T, C, H, CH, cfg_.rms_norm_eps, invC};
        if (hc_pend_.on) { hf.hyper_w = hc_pend_.hyper; hf.pend_sub = hc_pend_.sub; hf.pend_inj = hc_pend_.inj; }
        LinearScratch& ls = lscratch_;
        if (g_micro.on) mt0 = MicroClock::now();
        ls.pre_fn = hcf_pre; ls.pre_ctx = &hf; ls.pre_done = false;
        if (hf2) { ls.post_fn = hcf_silu; ls.post_ctx = &hf; ls.post_done = false; }
        if (hf3 && has_inj) { ls.extra_n = C; ls.extra_fn = hcf_inj; ls.extra_ctx = &hf; ls.extra_done = false; }
        linear(hc.down, hc_norm_buf_.data(), T, hc_d_buf_.data(), use_res);
        const bool post_done = ls.post_done;
        inj_done = ls.extra_done;
        const bool pre_done = ls.pre_done;
        ls.pre_fn = nullptr; ls.post_fn = nullptr; ls.extra_fn = nullptr; ls.extra_n = 0; ls.pre_done = ls.post_done = ls.extra_done = false;
        if (!pre_done) fail("hc_pre: fused norm hook was not run");
        hc_pend_.on = false;   // the pending inject (if any) was applied by the row hook
        HCW_T0(hs0);
        if (g_micro.on) { g_micro.hc_down += micro_ms(mt0); mt0 = MicroClock::now(); }
#if defined(__x86_64__) || defined(_M_X64)
        if (!post_done) hc_silu_scale_avx2(hc_d_buf_.data(), tr, invC);
#endif
        HCW_ADD(T, 1, hs0);
        if (g_micro.on) { g_micro.hc_silu += micro_ms(mt0); mt0 = MicroClock::now(); }
        if (hf3) { ls.mix_fn = hcf_mix; ls.mix_ctx = &hf; ls.mix_H = H; ls.mix_done = false; }
        linear(hc.up, hc_d_buf_.data(), T, hc_u_buf_.data(), use_res);
        mix_done = ls.mix_done;
        ls.mix_fn = nullptr; ls.mix_H = 0; ls.mix_done = false;
        if (g_micro.on) { g_micro.hc_up += micro_ms(mt0); mt0 = MicroClock::now(); }
    } else {
    grouped_rmsnorm(hyper, hc.norm.data(), T, C, H, cfg_.rms_norm_eps, hc_norm_buf_.data(), &pool_);
    if (g_micro.on) mt0 = MicroClock::now();
    linear(hc.down, hc_norm_buf_.data(), T, hc_d_buf_.data(), use_res);
    HCW_T0(hs0);
    if (g_micro.on) { g_micro.hc_down += micro_ms(mt0); mt0 = MicroClock::now(); }
#if defined(__x86_64__) || defined(_M_X64)
    if (isa_ == Isa::Avx512) hc_silu_scale_avx512(hc_d_buf_.data(), tr, invC);
    else if (cpu_has_f16c_fma()) hc_silu_scale_avx2(hc_d_buf_.data(), tr, invC);
    else
#endif
    {
        for (size_t i = 0; i < tr; i++) {
            const float v = hc_d_buf_[i] * invC;
            hc_d_buf_[i] = v * sigmoidf(v);
        }
    }
    HCW_ADD(T, 1, hs0);
    if (g_micro.on) { g_micro.hc_silu += micro_ms(mt0); mt0 = MicroClock::now(); }
    linear(hc.up, hc_d_buf_.data(), T, hc_u_buf_.data(), use_res);
    if (g_micro.on) { g_micro.hc_up += micro_ms(mt0); mt0 = MicroClock::now(); }
    }
    if (C == 4) {
        if (mix_done && (inj_done || !has_inj)) { HCW_ADD(T, 6, hp0); HCW_CTX(0); return; }
        // Coarse-grained parallel mix: one task per ~T/poolsize tokens.  The old
        // 4-chunks-per-token split created up to T*4 pool tasks whose dispatch
        // overhead dominated the sigmoid work for small T.
        static const int hcw_mix = lb::env_get("HCW_MIX") ? std::atoi(lb::env_get("HCW_MIX")) : 4;
        const int nt_mix = mix_done ? 0 : ((pool_.size() > 1 && T > 1)
                               ? std::min((int)pool_.size(), T) : 1);
        const int n_inj = (has_inj && !inj_done) ? T * C : 0;
        // HCW_MIX: split the (elementwise, so order-free) mix into j-chunks: mix tasks = T * cm, run after the (longer) inject dots
        const int cm = (!mix_done && hcw_mix && pool_.size() > 1 && isa_ != Isa::Avx512 && cpu_has_f16c_fma() && (H % 8) == 0) ? std::max(1, hcw_mix / T) : 0;
        const int ntasks = cm ? n_inj + T * cm : nt_mix + n_inj;
        if (ntasks <= 0) { HCW_ADD(T, 6, hp0); HCW_CTX(0); return; }
        auto mix_task = [&](int ti) {
            if (cm) {
                if (ti < n_inj) {
                    const int t = ti / C, s = ti % C;
                    const float* hn = &hc_norm_buf_[(size_t)t * CH];
                    inj_out[(size_t)t * C + s] = 2.f * sigmoidf(dot_f16(hn, hc.inject + (size_t)s * CH, CH) * invC);
                } else {
                    const int k = ti - n_inj, t = k / cm, c = k % cm;
                    const int j0 = (int)((long long)H * c / cm / 8) * 8, j1 = (c + 1 == cm) ? H : (int)((long long)H * (c + 1) / cm / 8) * 8;
                    hc_mix4_chunk_avx2(&hc_norm_buf_[(size_t)t * CH], &hc_u_buf_[(size_t)t * CH], H, j0, j1, invC, mixed_out + (size_t)t * H);
                }
                return;
            }
            if (ti < nt_mix) {
                const int t0 = (int)((long long)T * ti / nt_mix);
                const int t1 = (int)((long long)T * (ti + 1) / nt_mix);
                for (int t = t0; t < t1; t++) {
                    const float* hn = &hc_norm_buf_[(size_t)t * CH];
                    const float* up = &hc_u_buf_[(size_t)t * CH];
                    float* mo = mixed_out + (size_t)t * H;
#if defined(__x86_64__) || defined(_M_X64)
                    if (isa_ == Isa::Avx512) { hc_mix4_chunk_avx512(hn, up, H, 0, H, invC, mo); continue; }
                    if (cpu_has_f16c_fma()) { hc_mix4_chunk_avx2(hn, up, H, 0, H, invC, mo); continue; }
#endif
                    for (int j = 0; j < H; j++) {
                        const float acc = sigmoidf(up[j]) * hn[j] + sigmoidf(up[H + j]) * hn[H + j] +
                                          sigmoidf(up[2 * H + j]) * hn[2 * H + j] + sigmoidf(up[3 * H + j]) * hn[3 * H + j];
                        mo[j] = acc * invC;
                    }
                }
            } else {
                const int k = ti - nt_mix, t = k / C, s = k % C;
                const float* hn = &hc_norm_buf_[(size_t)t * CH];
                inj_out[(size_t)t * C + s] = 2.f * sigmoidf(dot_f16(hn, hc.inject + (size_t)s * CH, CH) * invC);
            }
        };
        HCW_T0(hm0);
        if (pool_.size() > 1 && ntasks >= 4) pool_.run(ntasks, mix_task);
        else for (int ti = 0; ti < ntasks; ti++) mix_task(ti);
        HCW_ADD(T, 2, hm0); HCW_ADD(T, 6, hp0); HCW_CTX(0);
        if (g_micro.on) g_micro.hc_mix += micro_ms(mt0);
        return;
    }
    for (int t = 0; t < T; t++) {
        const float* hn = &hc_norm_buf_[(size_t)t * CH];
        const float* up = &hc_u_buf_[(size_t)t * CH];
        float* mo = mixed_out + (size_t)t * H;
        for (int j = 0; j < H; j++) mo[j] = 0.f;
        for (int s = 0; s < C; s++) {
            const float* hs = hn + (size_t)s * H;
            const float* us = up + (size_t)s * H;
            for (int j = 0; j < H; j++) mo[j] += sigmoidf(us[j]) * hs[j];
        }
        for (int j = 0; j < H; j++) mo[j] *= invC;
        if (has_inj) {
            for (int s = 0; s < C; s++) {
                inj_out[(size_t)t * C + s] = 2.f * sigmoidf(dot_f16(hn, hc.inject + (size_t)s * CH, CH) * invC);
            }
        }
    }
}

void Transformer::hyb_hc_inject(float* hyper, const float* sub_out, const float* inj, int T) {
    const int C = cfg_.hc_count, H = cfg_.hidden_size, CH = C * H;
    auto fn = [&](int idx) {
        const int t = idx / C, s = idx % C;
        const float* sub = sub_out + (size_t)t * H;
        const float w = inj[(size_t)t * C + s];
        float* dst = hyper + (size_t)t * CH + (size_t)s * H;
#if defined(__x86_64__) || defined(_M_X64)
        if (isa_ == Isa::Avx512) { hc_fmadd_avx512(dst, sub, w, H); return; }
        if (cpu_has_f16c_fma()) { hc_fmadd_avx2(dst, sub, w, H); return; }
#endif
        for (int j = 0; j < H; j++) dst[j] += w * sub[j];
    };
    HCW_T0(hi0);
    if (pool_.size() > 1 && T * C >= 8) pool_.run(T * C, fn);
    else for (int i = 0; i < T * C; i++) fn(i);
    HCW_ADD(T, 3, hi0);
}

void Transformer::hyb_ple(int l, const int* tokens, int T, bool use_res, float* hyper, PleLayerState* ple) {
    const ModelConfig& c = cfg_;
    const auto& pl = layers_[l].ple;
    PleLayerState& ps = ple ? *ple : ple_st_[l];
    float* hx = hyper ? hyper : hyper_x_.data();
    const int H = c.hidden_size, C = c.hc_count, CH = C * H;
    const int ctx_len = std::max(1, pl.ngram_size - 1);
    const int eos_id = c.ple_eos_token_id >= 0 ? c.ple_eos_token_id : (c.eos_token_ids.empty() ? 0 : c.eos_token_ids[0]);
    const int nh = pl.ngram_heads, hd = pl.head_dim, ed = nh * hd;
    const int a = ps.cur, bnew = ps.cur ^ 1;

    // 1. Token context history & EOS-aware N-gram hashing -> emb [T][ed]
    const bool is_tree = tree_active_ && !ple;
    std::vector<int> hist;
    if (!is_tree) {
        hist.resize(ctx_len + T);
        for (int i = 0; i < ctx_len; i++) hist[i] = ps.ctx_tok[a][i];
        for (int t = 0; t < T; t++) hist[ctx_len + t] = tokens[t];
        for (int i = 0; i < ctx_len; i++) ps.ctx_tok[bnew][i] = hist[T + i];
    }
    const bool pl_logged = dn_logged_ && T <= kDnLogMax;   // replay logs hold at most kDnLogMax tokens
    if (pl_logged) ps.ltok.assign(tokens, tokens + T);

    ple_emb_buf_.resize((size_t)T * ed);
    const bool emb_i8 = pl.emb->dtype == DT_I8;
    const bool emb_sc_f32 = pl.emb_scale && pl.emb_scale->dtype == DT_F32;
    for (int t = 0; t < T; t++) {
        int sh_tok[8];
        if (is_tree) {
            int cur = t, pre_pos = ctx_len - 1;
            for (int sh = 0; sh < pl.ngram_size; sh++) {
                if (cur >= 0) { sh_tok[sh] = tokens[cur]; cur = tree_parent_[cur]; }
                else sh_tok[sh] = (pre_pos >= 0) ? ps.ctx_tok[a][pre_pos--] : eos_id;
            }
            bool seen_eos = false;
            for (int sh = 1; sh < pl.ngram_size; sh++) {
                if (seen_eos) sh_tok[sh] = eos_id;
                else if (sh_tok[sh] == eos_id) seen_eos = true;
            }
        } else {
            const int idx = ctx_len + t;
            for (int sh = 0; sh < pl.ngram_size; sh++) {
                const int src = idx - sh;
                int tok = (src >= 0) ? hist[src] : eos_id;
                if (src >= 0 && tok != eos_id) {
                    for (int j = src; j < idx; j++) {
                        if (hist[j] == eos_id) { tok = eos_id; break; }
                    }
                }
                sh_tok[sh] = tok;
            }
        }
        float* dst_e = &ple_emb_buf_[(size_t)t * ed];
        for (int ng = 2; ng <= pl.ngram_size; ng++) {
            int64_t mixed = (int64_t)sh_tok[0] * pl.mult[0];
            for (int p = 1; p < ng; p++) mixed ^= (int64_t)sh_tok[p] * pl.mult[p];
            const int h0 = (ng - 2) * pl.heads_per_ngram;
            for (int hh = 0; hh < pl.heads_per_ngram; hh++) {
                const int h = h0 + hh;
                const int64_t sz = pl.vocab_sizes[h];
                int64_t r = mixed % sz;
                if (r < 0) r += sz;
                const size_t row = (size_t)(r + pl.offsets[h]);
                float* out_h = dst_e + (size_t)h * hd;
                if (emb_i8) {
                    const int8_t* src_r = (const int8_t*)pl.emb->data + row * hd;
                    float sc = 1.f;
                    if (pl.emb_scale) {
                        if (emb_sc_f32) { std::memcpy(&sc, pl.emb_scale->data + 4 * row, 4); }
                        else { uint16_t hs; std::memcpy(&hs, pl.emb_scale->data + 2 * row, 2); sc = f16_to_f32(hs); }
                    }
                    for (int i = 0; i < hd; i++) out_h[i] = (float)src_r[i] * sc;
                } else {
                    const uint16_t* src_r = (const uint16_t*)pl.emb->data + row * hd;
                    for (int i = 0; i < hd; i++) out_h[i] = f16_to_f32(src_r[i]);
                }
            }
        }
    }

    // 2. key_proj(emb), value_proj(emb), grouped_rmsnorm key & query
    ple_key_.resize((size_t)T * CH);
    ple_val_.resize((size_t)T * H);
    ple_q_.resize((size_t)T * CH);
    ple_gv_.resize((size_t)T * CH);
    ple_gvn_.resize((size_t)T * CH);
    ple_conv_out_.resize((size_t)T * CH);
    {
        const LbLinear* ws[2] = {&pl.key_proj, &pl.value_proj};
        float* ys[2] = {ple_key_.data(), ple_val_.data()};
        linear_forward_multi(ws, 2, isa_, ple_emb_buf_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    grouped_rmsnorm(ple_key_.data(), pl.norm_key.data(), T, C, H, c.rms_norm_eps, ple_key_.data(), &pool_);
    grouped_rmsnorm(hx, pl.norm_query.data(), T, C, H, c.rms_norm_eps, ple_q_.data(), &pool_);

    // 3. Per-stream dot gate -> signed sqrt(|g|) -> sigmoid -> gv -> norm_conv
    const float inv_sqrt_H = 1.f / std::sqrt((float)H);
    for (int t = 0; t < T; t++) {
        const float* vt = &ple_val_[(size_t)t * H];
        for (int s = 0; s < C; s++) {
            const size_t off = (size_t)t * CH + (size_t)s * H;
            float g = dot_f32_row(&ple_key_[off], &ple_q_[off], H) * inv_sqrt_H;
            const float sg = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
            g = sg * std::sqrt(std::max(std::fabs(g), 1e-6f));
            const float sig = sigmoidf(g);
            float* gv = &ple_gv_[off];
            for (int j = 0; j < H; j++) gv[j] = sig * vt[j];
        }
    }
    grouped_rmsnorm(ple_gv_.data(), pl.norm_conv.data(), T, C, H, c.rms_norm_eps, ple_gvn_.data(), &pool_);
    if (pl_logged) std::memcpy(ps.lconv.data(), ple_gvn_.data(), (size_t)T * CH * 4);

    // 4. Causal dilated depthwise conv1d (kernel=conv_k, dilation=dilation, SiLU activation)
    const int SL = pl.state_len, K = pl.conv_k, D = pl.dilation;
    const float* cold = ps.conv[a].data();
    float* cnew = ps.conv[bnew].data();
    if (!is_tree) {
        for (int j = 0; j < SL; j++) {
            const int src = T + j;
            const float* sp = src < SL ? &cold[(size_t)src * CH] : &ple_gvn_[(size_t)(src - SL) * CH];
            std::memcpy(&cnew[(size_t)j * CH], sp, (size_t)CH * 4);
        }
    }
    pool_.run((CH + 255) / 256, [&](int bi) {
        const int c0 = bi * 256, c1 = std::min(CH, c0 + 256);
        for (int t = 0; t < T; t++) {
            int tap_node[8];
            int tap_rem[8];
            if (is_tree) {
                for (int k = 0; k < K; k++) {
                    int back = (K - 1 - k) * D;
                    int cur = t;
                    while (back > 0 && cur >= 0) { cur = tree_parent_[cur]; back--; }
                    tap_node[k] = cur;
                    tap_rem[k] = back + 1;   // valid when cur < 0: 1..SL
                }
            }
            for (int ch = c0; ch < c1; ch++) {
                float acc = 0.f;
                for (int k = 0; k < K; k++) {
                    float xval;
                    if (is_tree) {
                        xval = tap_node[k] >= 0 ? ple_gvn_[(size_t)tap_node[k] * CH + ch]
                                                : cold[(size_t)(SL - tap_rem[k]) * CH + ch];
                    } else {
                        const int s_rel = t - (K - 1 - k) * D;
                        xval = s_rel >= 0 ? ple_gvn_[(size_t)s_rel * CH + ch] : cold[(size_t)(SL + s_rel) * CH + ch];
                    }
                    acc += pl.conv_t[(size_t)k * CH + ch] * xval;
                }
                ple_conv_out_[(size_t)t * CH + ch] = acc * sigmoidf(acc);
            }
        }
    });

    // 5. Add residual gv + conv_out to hyper_x_
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) vec_add2_avx2(hx, ple_gv_.data(), ple_conv_out_.data(), (size_t)T * CH);
    else
#endif
    for (size_t i = 0; i < (size_t)T * CH; i++) hx[i] += ple_gv_[i] + ple_conv_out_[i];
}

void Transformer::hyb_deltanet(int l, int T, bool use_res, DnLayerState* st_in, const float* h_in, float* out) {
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
    DnLayerState& st = st_in ? *st_in : dn_[l];
    const int H = c.hidden_size, KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, Kc = c.lin_conv, Km1 = Kc - 1;
    const int kd = KH * dk, vd = VH * dv, Cc = 2 * kd + vd;
    const bool logged = dn_logged_ && T <= kDnLogMax;   // replay logs hold at most kDnLogMax tokens
    const float* hin = h_in ? h_in : h_.data();
    float* oo = out ? out : o_.data();
    hy_qkv_.resize((size_t)T * Cc); hy_z_.resize((size_t)T * vd); hy_ab_.resize((size_t)T * VH); hy_a_.resize((size_t)T * VH);
    hy_qn_.resize((size_t)T * kd); hy_y_.resize((size_t)T * vd);
    if (!logged) { hy_kn_.resize((size_t)T * kd); hy_delta_.resize((size_t)T * vd); }
    HCW_T0(hd0); HCW_CTX(1);
    dg_switch(DG_DN_PROJ);
    {
        const LbLinear* ws[2] = {&w.dn_qkv, &w.dn_z};
        float* ys[2] = {hy_qkv_.data(), hy_z_.data()};
        linear_forward_multi(ws, 2, isa_, hin, T, ys, use_res, lscratch_, &pool_);
    }
    static const float kOnes[kConvBlock] = {
#define O8 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
#define O64 O8 O8 O8 O8 O8 O8 O8 O8
        O64 O64 O64 O64
#undef O64
#undef O8
    };
    float* kn = logged ? st.lk.data() : hy_kn_.data();
    float* dl = logged ? st.ld.data() : hy_delta_.data();
    const float* cold = st.conv[st.cur].data();
    float* cnew = st.conv[st.cur ^ 1].data();
    const float* cw = w.dn_conv_t.data();
    const bool is_tree = tree_active_ && !st_in;
    bool use_fused = false;
#if defined(__x86_64__) || defined(_M_X64)
    use_fused = !is_tree && (isa_ == Isa::Avx2 || isa_ == Isa::Avx512) && Km1 == 3 && (dk % 8) == 0 && (dv % 8) == 0 && dk <= kConvBlock && dv <= kConvBlock;
#endif
    if (is_tree) {
        if (!logged) fail("hyb_deltanet tree: requires dn_logged_");
        dg_switch(DG_DN_GATES);
        const float qscale = 1.f / std::sqrt((float)dk);
        int anc_tbl[16][8];
        int n_pre_tbl[16];
        for (int t = 0; t < T; t++) {
            int ac = t, np = 0;
            for (int s = 0; s <= Km1; s++) { anc_tbl[t][s] = ac; if (ac < 0) np++; else ac = tree_parent_[ac]; }
            n_pre_tbl[t] = np;
        }
        auto tree_conv_slice = [&](int c0, int nc) {
            for (int t = 0; t < T; t++) {
                std::memcpy(&st.lx[(size_t)t * Cc + c0], &hy_qkv_[(size_t)t * Cc + c0], (size_t)nc * 4);
            }
            for (int t = 0; t < T; t++) {
                const int* anc = anc_tbl[t];
                const int n_pre = n_pre_tbl[t];
                float* q = &hy_qkv_[(size_t)t * Cc + c0];
                for (int ch = 0; ch < nc; ch++) {
                    int pre = Km1 - n_pre;
                    float seq[8];
                    for (int k = 0; k <= Km1; k++) {
                        const int nd = anc[Km1 - k];
                        if (nd >= 0) seq[k] = st.lx[(size_t)nd * Cc + c0 + ch];
                        else seq[k] = cold[(size_t)pre++ * Cc + c0 + ch];
                    }
                    float acc = 0.f;
                    for (int k = 0; k <= Km1; k++) acc += cw[(size_t)k * Cc + c0 + ch] * seq[k];
                    q[ch] = acc;
                }
                silu_mul(q, kOnes, nc, q);
            }
        };
        pool_.run(VH + KH, [&](int ti) {
            if (ti < VH) {
                const int h = ti;
                const uint16_t* wa = w.dn_a + (size_t)h * H;
                const uint16_t* wb = w.dn_b + (size_t)h * H;
                const float ah_log = w.dn_A[h], dt_b = w.dn_dt[h];
                for (int t = 0; t < T; t += 4) {
                    const int c = std::min(4, T - t);
                    float a4[4], b4[4];
                    dot_f16_multi(&hin[(size_t)t * H], (size_t)H, wa, H, c, a4);
                    dot_f16_multi(&hin[(size_t)t * H], (size_t)H, wb, H, c, b4);
                    for (int k = 0; k < c; k++) {
                        const float av = std::exp(ah_log * softplusf(a4[k] + dt_b));
                        hy_a_[(size_t)(t + k) * VH + h] = av;
                        hy_ab_[(size_t)(t + k) * VH + h] = sigmoidf(b4[k]);
                        st.la[(size_t)(t + k) * VH + h] = av;
                    }
                }
                tree_conv_slice(2 * kd + h * dv, dv);
            } else {
                const int kh = ti - VH;
                const int qc0 = kh * dk, kc0 = kd + kh * dk;
                tree_conv_slice(qc0, dk);
                tree_conv_slice(kc0, dk);
                for (int t = 0; t < T; t++) {
                    const float* q = &hy_qkv_[(size_t)t * Cc + qc0];
                    const float* k = &hy_qkv_[(size_t)t * Cc + kc0];
                    float sq = 0.f, sk = 0.f;
                    for (int i = 0; i < dk; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
                    const float iq = qscale / std::sqrt(sq + 1e-6f), ik = 1.f / std::sqrt(sk + 1e-6f);
                    float* qo = &hy_qn_[(size_t)t * kd + (size_t)kh * dk];
                    float* ko = kn + (size_t)t * kd + (size_t)kh * dk;
                    for (int i = 0; i < dk; i++) { qo[i] = q[i] * iq; ko[i] = k[i] * ik; }
                }
            }
        });
    } else if (use_fused) {
#if defined(__x86_64__) || defined(_M_X64)
        dg_switch(DG_DN_GATES);
        const float qscale = 1.f / std::sqrt((float)dk);
        float* lx = logged ? st.lx.data() : nullptr;
        HCW_T0(hg0);
        pool_.run(VH + KH, [&](int ti) {
            if (ti < VH) {
                const int h = ti;
                const uint16_t* wa = w.dn_a + (size_t)h * H;
                const uint16_t* wb = w.dn_b + (size_t)h * H;
                const float ah_log = w.dn_A[h], dt_b = w.dn_dt[h];
                int t = 0;
                static const int hf4 = lb::env_get("HCW_F4") ? std::atoi(lb::env_get("HCW_F4")) : 1;
                for (;;) {
                    // F4: remainder tokens (T % 4 = 1..3) also share one pass over the a / b weights (dot_f16_multi is bit-identical to dot_f16 per token)
                    const int c = hf4 ? std::min(4, T - t) : (t + 4 <= T ? 4 : 0);
                    if (c <= 0) break;
                    float a4[4], b4[4];
                    dot_f16_multi(&hin[(size_t)t * H], (size_t)H, wa, H, c, a4);
                    dot_f16_multi(&hin[(size_t)t * H], (size_t)H, wb, H, c, b4);
                    for (int k = 0; k < c; k++) {
                        const float av = std::exp(ah_log * softplusf(a4[k] + dt_b));
                        hy_a_[(size_t)(t + k) * VH + h] = av;
                        hy_ab_[(size_t)(t + k) * VH + h] = sigmoidf(b4[k]);
                        if (logged) st.la[(size_t)(t + k) * VH + h] = av;
                    }
                    t += c;
                }
                for (; t < T; t++) {
                    const float* x = &hin[(size_t)t * H];
                    const float av = std::exp(ah_log * softplusf(dot_f16(x, wa, H) + dt_b));
                    hy_a_[(size_t)t * VH + h] = av;
                    hy_ab_[(size_t)t * VH + h] = sigmoidf(dot_f16(x, wb, H));
                    if (logged) st.la[(size_t)t * VH + h] = av;
                }
                const int c0 = 2 * kd + h * dv;
                dn_conv_k4_avx2(hy_qkv_.data(), lx, cold, cnew, cw, T, Cc, c0, dv);
                for (int t2 = 0; t2 < T; t2++) {
                    float* p = &hy_qkv_[(size_t)t2 * Cc + c0];
                    silu_mul(p, kOnes, dv, p);
                }
            } else {
                const int kh = ti - VH;
                const int qc0 = kh * dk, kc0 = kd + kh * dk;
                dn_conv_k4_avx2(hy_qkv_.data(), lx, cold, cnew, cw, T, Cc, qc0, dk);
                dn_conv_k4_avx2(hy_qkv_.data(), lx, cold, cnew, cw, T, Cc, kc0, dk);
                for (int t2 = 0; t2 < T; t2++) {
                    float* q = &hy_qkv_[(size_t)t2 * Cc + qc0];
                    float* k = &hy_qkv_[(size_t)t2 * Cc + kc0];
                    silu_mul(q, kOnes, dk, q);
                    silu_mul(k, kOnes, dk, k);
                    float sq = 0.f, sk = 0.f;
                    for (int i = 0; i < dk; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
                    const float iq = qscale / std::sqrt(sq + 1e-6f), ik = 1.f / std::sqrt(sk + 1e-6f);
                    float* qo = &hy_qn_[(size_t)t2 * kd + (size_t)kh * dk];
                    float* ko = kn + (size_t)t2 * kd + (size_t)kh * dk;
                    for (int i = 0; i < dk; i++) { qo[i] = q[i] * iq; ko[i] = k[i] * ik; }
                }
            }
        });
        HCW_ADD(T, 4, hg0);
#endif
    } else {
        // gates: decay a = exp(g), g = -exp(A_log) * softplus(a_in + dt_bias); beta = sigmoid(b_in)
        dg_switch(DG_DN_GATES);
        pool_.run(T * VH, [&](int ti) {
            const int t = ti / VH, h = ti % VH;
            const float* x = &hin[(size_t)t * H];
            const float ain = dot_f16(x, w.dn_a + (size_t)h * H, H), bin = dot_f16(x, w.dn_b + (size_t)h * H, H);
            hy_a_[(size_t)t * VH + h] = std::exp(w.dn_A[h] * softplusf(ain + w.dn_dt[h]));
            hy_ab_[(size_t)t * VH + h] = sigmoidf(bin);
        });
        if (logged) {
            std::memcpy(st.lx.data(), hy_qkv_.data(), (size_t)T * Cc * 4);
            std::memcpy(st.la.data(), hy_a_.data(), (size_t)T * VH * 4);
        }
        // causal depthwise conv (state: the last Km1 inputs) + SiLU, channels in blocks, tokens sequential inside a block
        dg_switch(DG_DN_CONV);
        {
            const int cblk = T >= 16 ? kConvBlock / 2 : kConvBlock;
            const int nblk = (Cc + cblk - 1) / cblk;
            pool_.run(nblk, [&](int bi) {
                const int c0 = bi * cblk, nc = std::min(cblk, Cc - c0);
                float win[8][kConvBlock];
                for (int j = 0; j < Km1; j++) std::memcpy(win[j], cold + (size_t)j * Cc + c0, (size_t)nc * 4);
                for (int t = 0; t < T; t++) {
                    float* q = &hy_qkv_[(size_t)t * Cc + c0];
                    for (int ch = 0; ch < nc; ch++) {
                        const float xin = q[ch];
                        float acc = 0.f;
                        for (int j = 0; j < Km1; j++) acc += cw[(size_t)j * Cc + c0 + ch] * win[j][ch];
                        acc += cw[(size_t)Km1 * Cc + c0 + ch] * xin;
                        for (int j = 0; j + 1 < Km1; j++) win[j][ch] = win[j + 1][ch];
                        win[Km1 - 1][ch] = xin;
                        q[ch] = acc;
                    }
                    silu_mul(q, kOnes, nc, q);
                }
                for (int j = 0; j < Km1; j++) std::memcpy(cnew + (size_t)j * Cc + c0, win[j], (size_t)nc * 4);
            });
        }
        // q, k: L2 norm per head (eps 1e-6), q additionally * 1/sqrt(dk)
        {
            PfScope pf(PF_DN_L2); dg_switch(DG_DN_L2);
            const float qscale = 1.f / std::sqrt((float)dk);
            pool_.run(T * KH, [&](int ti) {
                const int t = ti / KH, h = ti % KH;
                const float* q = &hy_qkv_[(size_t)t * Cc + (size_t)h * dk];
                const float* k = q + kd;
                float sq = 0.f, sk = 0.f;
                for (int i = 0; i < dk; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
                const float iq = qscale / std::sqrt(sq + 1e-6f), ik = 1.f / std::sqrt(sk + 1e-6f);
                float* qo = &hy_qn_[(size_t)t * kd + (size_t)h * dk];
                float* ko = kn + (size_t)t * kd + (size_t)h * dk;
                for (int i = 0; i < dk; i++) { qo[i] = q[i] * iq; ko[i] = k[i] * ik; }
            });
        }
    }
    // gated delta rule per value head (tokens sequential: fixed arithmetic order for any T), then the gated RMSNorm with z
    dg_switch(DG_DN_RULE);
    HCW_T0(hr0);
    {
        const int grp = VH / KH;
        const int lazy_n = st.lazy_n;   // pending lazy rollback of this layer (0 = none)
        const bool nt_state = dn_nt_;   // non-temporal stores of the new state (enabled only when total state > 75% L3)
        static const bool dn_cols = (!lb::env_get("DN_COLS") || std::atoi(lb::env_get("DN_COLS")) != 0);
        static const int hcw_dncols = lb::env_get("HCW_DNCOLS") ? std::atoi(lb::env_get("HCW_DNCOLS")) : 0;
        if (is_tree) {
            pool_.run(VH, [&](int h) {
                static thread_local std::vector<uint16_t> tree_S16;
                static thread_local std::vector<float> tree_S32, ob, nb;
                const size_t sz = (size_t)dk * dv;
                ob.resize((size_t)T * dv); nb.resize(dv);
                const int kh = h / grp;
                if (dn_f16_) {
                    uint16_t* Sc = st.S16[st.cur].data() + (size_t)h * sz;
                    if (lazy_n) {
                        const uint16_t* Sb = st.S16[st.cur ^ 1].data() + (size_t)h * sz;
                        dn_head_replay_chain16(dk, dv, lazy_n, Sb, Sc, &st.rk[(size_t)kh * dk], (size_t)KH * dk,
                                               &st.rd[(size_t)h * dv], (size_t)VH * dv, &st.ra[h], (size_t)VH, dn_nt_);
                    }
                    tree_S16.resize((size_t)T * sz);
                    for (int t = 0; t < T; t++) {
                        const uint16_t* Sin = (t == 0) ? Sc : &tree_S16[(size_t)tree_parent_[t] * sz];
                        uint16_t* Sout = &tree_S16[(size_t)t * sz];
                        dn_head_chain_cols16(dk, dv, 0, dv, 1, Sin, Sout,
                                             &hy_qn_[(size_t)t * kd + (size_t)kh * dk], (size_t)kd,
                                             kn + (size_t)t * kd + (size_t)kh * dk, (size_t)kd,
                                             &hy_qkv_[(size_t)t * Cc + 2 * kd + (size_t)h * dv], (size_t)Cc,
                                             &hy_a_[(size_t)t * VH + h], (size_t)VH,
                                             &hy_ab_[(size_t)t * VH + h], (size_t)VH,
                                             dl + (size_t)t * vd + (size_t)h * dv, (size_t)vd,
                                             &ob[(size_t)t * dv], (size_t)dv, false);
                    }
                } else {
                    tree_S32.resize((size_t)T * sz);
                    const float* Sc = st.S[st.cur].data() + (size_t)h * sz;
                    for (int t = 0; t < T; t++) {
                        const float* Sin = (t == 0) ? Sc : &tree_S32[(size_t)tree_parent_[t] * sz];
                        float* Sout = &tree_S32[(size_t)t * sz];
                        dn_head_chain_cols(dk, dv, 0, dv, 1, Sin, Sout,
                                           &hy_qn_[(size_t)t * kd + (size_t)kh * dk], (size_t)kd,
                                           kn + (size_t)t * kd + (size_t)kh * dk, (size_t)kd,
                                           &hy_qkv_[(size_t)t * Cc + 2 * kd + (size_t)h * dv], (size_t)Cc,
                                           &hy_a_[(size_t)t * VH + h], (size_t)VH,
                                           &hy_ab_[(size_t)t * VH + h], (size_t)VH,
                                           dl + (size_t)t * vd + (size_t)h * dv, (size_t)vd,
                                           &ob[(size_t)t * dv], (size_t)dv, false);
                    }
                }
                for (int t = 0; t < T; t++) {
                    const float* obt = ob.data() + (size_t)t * dv;
                    float ss = 0.f;
                    for (int j = 0; j < dv; j++) ss += obt[j] * obt[j];
                    const float inv = 1.f / std::sqrt(ss / (float)dv + c.rms_norm_eps);
                    for (int j = 0; j < dv; j++) nb[j] = obt[j] * inv * w.dn_norm[j];
                    const float* z = &hy_z_[(size_t)t * vd + (size_t)h * dv];
                    float* y = &hy_y_[(size_t)t * vd + (size_t)h * dv];
                    if (c.dn_gate_sigmoid) { for (int j = 0; j < dv; j++) y[j] = nb[j] * sigmoidf(z[j]); }
                    else { silu_mul(z, nb.data(), dv, y); }
                }
            });
        } else if (dn_cols && ((!logged && T >= 16) || (hcw_dncols > 0 && T >= hcw_dncols)) && dn_cols_ok(dv) && dv <= 512 && VH <= 64 && VH * (dv / 32) <= 256) {
            if (lazy_n) { hyb_lazy_flush(l); }
            const int ncb = dv / 32;
            hy_o_.resize((size_t)T * vd);
            struct alignas(64) HeadDone { std::atomic<int> v; };
            HeadDone hdone[64];
            for (int h = 0; h < VH; h++) hdone[h].v.store(0, std::memory_order_relaxed);
            pool_.run(VH * ncb, [&](int ti) {
                const int h = ti / ncb, cb = ti % ncb, kh = h / grp;
                const size_t sz = (size_t)dk * dv;
                if (dn_f16_) {
                    const uint16_t* Sc = st.S16[st.cur].data() + (size_t)h * sz;
                    uint16_t* Sn = st.S16[st.cur ^ 1].data() + (size_t)h * sz;
                    dn_head_chain_cols16(dk, dv, cb * 32, cb * 32 + 32, T, Sc, Sn,
                                         &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                         kn + (size_t)kh * dk, (size_t)kd,
                                         &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                         &hy_a_[h], (size_t)VH,
                                         &hy_ab_[h], (size_t)VH,
                                         dl + (size_t)h * dv, (size_t)vd,
                                         &hy_o_[(size_t)h * dv], (size_t)vd, nt_state);
                } else {
                    const float* Sc = st.S[st.cur].data() + (size_t)h * sz;
                    float* Sn = st.S[st.cur ^ 1].data() + (size_t)h * sz;
                    dn_head_chain_cols(dk, dv, cb * 32, cb * 32 + 32, T, Sc, Sn,
                                       &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                       kn + (size_t)kh * dk, (size_t)kd,
                                       &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                       &hy_a_[h], (size_t)VH,
                                       &hy_ab_[h], (size_t)VH,
                                       dl + (size_t)h * dv, (size_t)vd,
                                       &hy_o_[(size_t)h * dv], (size_t)vd, nt_state);
                }
                if (hdone[h].v.fetch_add(1, std::memory_order_acq_rel) + 1 == ncb) {
                    float nb[512];
                    for (int t = 0; t < T; t++) {
                        const float* ob = &hy_o_[(size_t)t * vd + (size_t)h * dv];
                        float ss = 0.f;
                        for (int j = 0; j < dv; j++) ss += ob[j] * ob[j];
                        const float inv = 1.f / std::sqrt(ss / (float)dv + c.rms_norm_eps);
                        for (int j = 0; j < dv; j++) nb[j] = ob[j] * inv * w.dn_norm[j];
                        const float* z = &hy_z_[(size_t)t * vd + (size_t)h * dv];
                        float* y = &hy_y_[(size_t)t * vd + (size_t)h * dv];
                        if (c.dn_gate_sigmoid) { for (int j = 0; j < dv; j++) y[j] = nb[j] * sigmoidf(z[j]); }
                        else { silu_mul(z, nb, dv, y); }
                    }
                }
            });
        } else
        pool_.run(VH, [&](int h) {
            static thread_local std::vector<float> ob, nb;
            ob.resize((size_t)T * dv); nb.resize(dv);
            const size_t sz = (size_t)dk * dv;
            const int kh = h / grp;
            if (dn_f16_) {
                const uint16_t* Sc = st.S16[st.cur].data() + (size_t)h * sz;
                uint16_t* Sn = st.S16[st.cur ^ 1].data() + (size_t)h * sz;
                if (lazy_n) {   // lazy rollback: the true state of the previous pass = replay of its accepted prefix from the base copy in S16[cur ^ 1]; write it to S16[cur]
                    // (the stale full-chain buffer; it must stay a separate buffer because it is the base of THIS pass's own rollback), then run this pass's chain from it into S16[cur ^ 1].
                    // The replayed head state (32 KiB) stays cache-hot between the replay and the chain of the same head.
                    const uint16_t* Sb = st.S16[st.cur ^ 1].data() + (size_t)h * sz;
                    dn_head_replay_chain16(dk, dv, lazy_n, Sb, const_cast<uint16_t*>(Sc), &st.rk[(size_t)kh * dk], (size_t)KH * dk, &st.rd[(size_t)h * dv], (size_t)VH * dv, &st.ra[h], (size_t)VH, dn_nt_);
                }
                dn_head_chain_cols16(dk, dv, 0, dv, T, Sc, Sn,
                                     &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                     kn + (size_t)kh * dk, (size_t)kd,
                                     &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                     &hy_a_[h], (size_t)VH,
                                     &hy_ab_[h], (size_t)VH,
                                     dl + (size_t)h * dv, (size_t)vd,
                                     ob.data(), (size_t)dv, nt_state);
            } else {
                const float* Sc = st.S[st.cur].data() + (size_t)h * sz;
                float* Sn = st.S[st.cur ^ 1].data() + (size_t)h * sz;
                dn_head_chain_cols(dk, dv, 0, dv, T, Sc, Sn,
                                   &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                   kn + (size_t)kh * dk, (size_t)kd,
                                   &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                   &hy_a_[h], (size_t)VH,
                                   &hy_ab_[h], (size_t)VH,
                                   dl + (size_t)h * dv, (size_t)vd,
                                   ob.data(), (size_t)dv, nt_state);
            }
            for (int t = 0; t < T; t++) {
                const float* obt = ob.data() + (size_t)t * dv;
                float ss = 0.f;
                for (int j = 0; j < dv; j++) ss += obt[j] * obt[j];
                const float inv = 1.f / std::sqrt(ss / (float)dv + c.rms_norm_eps);
                for (int j = 0; j < dv; j++) nb[j] = obt[j] * inv * w.dn_norm[j];
                const float* z = &hy_z_[(size_t)t * vd + (size_t)h * dv];
                float* y = &hy_y_[(size_t)t * vd + (size_t)h * dv];
                if (c.dn_gate_sigmoid) { for (int j = 0; j < dv; j++) y[j] = nb[j] * sigmoidf(z[j]); }
                else { silu_mul(z, nb.data(), dv, y); }   // silu(z) * normed
            }
        });
    }
    st.lazy_n = 0;
    HCW_ADD(T, 5, hr0);
    dg_switch(DG_DN_OUT);
    act_dump(1, l, hy_y_.data(), T, vd);   // dn_out input (DeltaNet output)
    linear(w.dn_out, hy_y_.data(), T, oo, use_res);
    HCW_ADD(T, 7, hd0); HCW_CTX(0);
}

// Batched decode of a DeltaNet layer: T rows, one token per row, each row advances its own per-stream
// DnLayerState. The weight-bound projections (dn_qkv/dn_z/dn_out) run once over all T rows; the
// state-bound conv / delta-rule / gated norm run per (row, head). Per-row arithmetic is identical to
// hyb_deltanet(layer, 1, ...), so a T-row batch is bit-identical to T single-stream decodes.
void Transformer::hyb_deltanet_batch(int l, int T, DnLayerState* const* st, bool use_res) {
#if defined(__x86_64__) || defined(_M_X64)
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
    const int H = c.hidden_size, KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim;
    const int kd = KH * dk, vd = VH * dv, Cc = 2 * kd + vd;
    hy_qkv_.resize((size_t)T * Cc); hy_z_.resize((size_t)T * vd); hy_ab_.resize((size_t)T * VH); hy_a_.resize((size_t)T * VH);
    hy_qn_.resize((size_t)T * kd); hy_kn_.resize((size_t)T * kd); hy_delta_.resize((size_t)T * vd); hy_y_.resize((size_t)T * vd);
    dg_switch(DG_DN_PROJ);
    {
        const LbLinear* ws[2] = {&w.dn_qkv, &w.dn_z};
        float* ys[2] = {hy_qkv_.data(), hy_z_.data()};
        linear_forward_multi(ws, 2, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    static const float kOnes[kConvBlock] = {
#define O8 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
#define O64 O8 O8 O8 O8 O8 O8 O8 O8
        O64 O64 O64 O64
#undef O64
#undef O8
    };
    // gates + causal conv + SiLU + q/k L2 norm, one task per (row, value/key head)
    dg_switch(DG_DN_GATES);
    const float qscale = 1.f / std::sqrt((float)dk);
    pool_.run(T * (VH + KH), [&](int ti) {
        const int t = ti / (VH + KH), gi = ti % (VH + KH);
        DnLayerState& s = *st[t];
        const float* cold = s.conv[s.cur].data();
        float* cnew = s.conv[s.cur ^ 1].data();
        float* qkv_row = &hy_qkv_[(size_t)t * Cc];
        if (gi < VH) {
            const int h = gi;
            const float* x = &h_[(size_t)t * H];
            const float av = std::exp(w.dn_A[h] * softplusf(dot_f16(x, w.dn_a + (size_t)h * H, H) + w.dn_dt[h]));
            hy_a_[(size_t)t * VH + h] = av;
            hy_ab_[(size_t)t * VH + h] = sigmoidf(dot_f16(x, w.dn_b + (size_t)h * H, H));
            const int c0 = 2 * kd + h * dv;
            dn_conv_k4_avx2(qkv_row, nullptr, cold, cnew, w.dn_conv_t.data(), 1, Cc, c0, dv);
            float* p = &qkv_row[c0];
            silu_mul(p, kOnes, dv, p);
        } else {
            const int kh = gi - VH;
            const int qc0 = kh * dk, kc0 = kd + kh * dk;
            dn_conv_k4_avx2(qkv_row, nullptr, cold, cnew, w.dn_conv_t.data(), 1, Cc, qc0, dk);
            dn_conv_k4_avx2(qkv_row, nullptr, cold, cnew, w.dn_conv_t.data(), 1, Cc, kc0, dk);
            float* q = &qkv_row[qc0];
            float* k = &qkv_row[kc0];
            silu_mul(q, kOnes, dk, q);
            silu_mul(k, kOnes, dk, k);
            float sq = 0.f, sk = 0.f;
            for (int i = 0; i < dk; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
            const float iq = qscale / std::sqrt(sq + 1e-6f), ik = 1.f / std::sqrt(sk + 1e-6f);
            float* qo = &hy_qn_[(size_t)t * kd + (size_t)kh * dk];
            float* ko = &hy_kn_[(size_t)t * kd + (size_t)kh * dk];
            for (int i = 0; i < dk; i++) { qo[i] = q[i] * iq; ko[i] = k[i] * ik; }
        }
    });
    // gated delta rule + gated RMSNorm, one task per (row, value head)
    dg_switch(DG_DN_RULE);
    const int grp = VH / KH;
    // Batched decode: the state that streams through the caches per pass is T streams' worth, not one stream's (compute_dn_nt sizes it for one stream only,
    // which switched the non-temporal stores OFF for the 2-byte state: write-allocate re-read of the new state = +50 % traffic on 16 streams).
    bool nt_state = dn_nt_;
    if (!nt_state && !lb::env_get("DN_NT")) {
        size_t n_dn = 0;
        for (int l = 0; l < cfg_.num_layers; l++) if (!layers_[l].full) n_dn++;
        static const uint64_t l3_bytes = veltra::detect_topology().l3_total_bytes;
        const uint64_t per_stream = (uint64_t)n_dn * (uint64_t)VH * (uint64_t)dk * (uint64_t)dv * (dn_f16_ ? sizeof(uint16_t) : sizeof(float));
        nt_state = (l3_bytes == 0) || ((uint64_t)T * per_stream * 4ULL > l3_bytes * 3ULL);
    }
    pool_.run(T * VH, [&](int ti) {
        const int t = ti / VH, h = ti % VH;
        DnLayerState& s = *st[t];
        const size_t sz = (size_t)dk * dv;
        static thread_local std::vector<float> ob;
        ob.resize(dv);
        const int kh = h / grp;
        if (dn_f16_) {   // fp16 recurrent state (VELTRA_DN_F16=1): same kernel as the single-stream path, one row = one chain step
            const uint16_t* Sc = s.S16[s.cur].data() + (size_t)h * sz;
            uint16_t* Sn = s.S16[s.cur ^ 1].data() + (size_t)h * sz;
            dn_head_chain_cols16(dk, dv, 0, dv, 1, Sc, Sn,
                                 &hy_qn_[(size_t)t * kd + (size_t)kh * dk], (size_t)kd,
                                 &hy_kn_[(size_t)t * kd + (size_t)kh * dk], (size_t)kd,
                                 &hy_qkv_[(size_t)t * Cc + 2 * kd + (size_t)h * dv], (size_t)Cc,
                                 &hy_a_[(size_t)t * VH + h], (size_t)VH,
                                 &hy_ab_[(size_t)t * VH + h], (size_t)VH,
                                 &hy_delta_[(size_t)t * vd + (size_t)h * dv], (size_t)vd,
                                 ob.data(), (size_t)dv, nt_state);
        } else {
        const float* Sc = s.S[s.cur].data() + (size_t)h * sz;
        float* Sn = s.S[s.cur ^ 1].data() + (size_t)h * sz;
        dn_head_chain_cols(dk, dv, 0, dv, 1, Sc, Sn,
                           &hy_qn_[(size_t)t * kd + (size_t)kh * dk], (size_t)kd,
                           &hy_kn_[(size_t)t * kd + (size_t)kh * dk], (size_t)kd,
                           &hy_qkv_[(size_t)t * Cc + 2 * kd + (size_t)h * dv], (size_t)Cc,
                           &hy_a_[(size_t)t * VH + h], (size_t)VH,
                           &hy_ab_[(size_t)t * VH + h], (size_t)VH,
                           &hy_delta_[(size_t)t * vd + (size_t)h * dv], (size_t)vd,
                           ob.data(), (size_t)dv, nt_state);
        }
        float ss = 0.f;
        for (int j = 0; j < dv; j++) ss += ob[j] * ob[j];
        const float inv = 1.f / std::sqrt(ss / (float)dv + c.rms_norm_eps);
        float nb[512];
        for (int j = 0; j < dv; j++) nb[j] = ob[j] * inv * w.dn_norm[j];
        const float* z = &hy_z_[(size_t)t * vd + (size_t)h * dv];
        float* y = &hy_y_[(size_t)t * vd + (size_t)h * dv];
        if (c.dn_gate_sigmoid) { for (int j = 0; j < dv; j++) y[j] = nb[j] * sigmoidf(z[j]); }
        else { silu_mul(z, nb, dv, y); }
    });
    dg_switch(DG_DN_OUT);
    linear(w.dn_out, hy_y_.data(), T, o_.data(), use_res);
#else
    (void)l; (void)T; (void)st; (void)use_res;
    fail("hyb_deltanet_batch: only the AVX2 path is implemented");
#endif
}

// Bit-exactness gate for hyb_deltanet_batch: for every DeltaNet layer and T in {1,2,4,8}, compare each
// batch row (distinct input, own state copy) with the single-stream hyb_deltanet(layer,1,...) reference.
bool Transformer::dn_batch_selftest(std::string* why) {
    const ModelConfig& c = cfg_;
    const int H = c.hidden_size;
    if (dn_f16_) { if (why) *why = "dn_batch_selftest needs f32 DeltaNet state"; return false; }
    lscratch_.fast_prefill = false; lscratch_.tile_act = false;
    const int Ts[4] = {1, 2, 4, 8};
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        const DnLayerState orig = dn_[l];
        DnLayerState base = orig;
        base.cur = 0;
        for (auto& v : base.S[0]) v = 0.f;
        for (auto& v : base.S[1]) v = 0.f;
        for (auto& v : base.conv[0]) v = 0.f;
        for (auto& v : base.conv[1]) v = 0.f;
        // deterministic, non-trivial state so the delta rule actually moves
        for (size_t i = 0; i < base.S[0].size(); i++) base.S[0][i] = 0.002f * std::sin((float)(i % 4096) * 0.013f);
        for (size_t i = 0; i < base.conv[0].size(); i++) base.conv[0][i] = 0.01f * std::cos((float)(i % 2048) * 0.011f);
        for (int T : Ts) {
            const size_t nH = (size_t)T * H;
            std::vector<std::vector<float>> o_ref(T, std::vector<float>(H));
            std::vector<DnLayerState> st_ref(T), st_bat(T);
            // reference: T independent single-stream calls, each with its own state copy and input row
            for (int t = 0; t < T; t++) {
                st_ref[t] = base;
                h_.resize((size_t)H);
                for (int i = 0; i < H; i++) h_[i] = 0.001f * std::sin((float)((size_t)t * H + i) * 0.017f);
                o_.resize((size_t)H);
                dn_logged_ = true;
                hyb_deltanet(l, 1, true, &st_ref[t]);
                std::memcpy(o_ref[t].data(), o_.data(), (size_t)H * 4);
            }
            // batched: one call, T rows, T state copies
            h_.resize(nH);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < H; i++) h_[(size_t)t * H + i] = 0.001f * std::sin((float)((size_t)t * H + i) * 0.017f);
            std::vector<DnLayerState*> ptrs(T);
            for (int t = 0; t < T; t++) { st_bat[t] = base; ptrs[t] = &st_bat[t]; }
            o_.resize(nH);
            dn_logged_ = false;
            hyb_deltanet_batch(l, T, ptrs.data(), true);
            for (int t = 0; t < T; t++) {
                if (std::memcmp(&o_[(size_t)t * H], o_ref[t].data(), (size_t)H * 4) != 0) {
                    if (why) *why = "layer " + std::to_string(l) + " T=" + std::to_string(T) + " row " + std::to_string(t) + ": dn_out differs";
                    return false;
                }
                const int nc = st_ref[t].cur ^ 1;
                if (std::memcmp(st_bat[t].S[nc].data(), st_ref[t].S[nc].data(), st_ref[t].S[nc].size() * 4) != 0) {
                    if (why) *why = "layer " + std::to_string(l) + " T=" + std::to_string(T) + " row " + std::to_string(t) + ": S state differs";
                    return false;
                }
                if (std::memcmp(st_bat[t].conv[nc].data(), st_ref[t].conv[nc].data(), st_ref[t].conv[nc].size() * 4) != 0) {
                    if (why) *why = "layer " + std::to_string(l) + " T=" + std::to_string(T) + " row " + std::to_string(t) + ": conv state differs";
                    return false;
                }
            }
        }
        dn_[l] = orig;   // leave the model state as we found it
    }
    if (why) *why = "ok";
    return true;
}

// Allocate a zeroed, independent per-sequence state matching the model's hybrid state shapes.
HybridSeqState Transformer::new_seq_state(int max_seq) {
    const ModelConfig& c = cfg_;
    HybridSeqState s;
    s.kv.nb = kv_.nb;   // keep the same per-head int8 scale blocks (hd/16)
    s.kv.init(kv_.mode, kv_.layers, kv_.kv_heads, kv_.head_dim, max_seq);
    s.dn.resize(dn_.size());
    for (size_t l = 0; l < dn_.size(); l++) {
        const DnLayerState& g = dn_[l];
        DnLayerState& d = s.dn[l];
        for (int k = 0; k < 2; k++) {
            d.S[k].assign(g.S[k].size(), 0.f);
            d.S16[k].assign(g.S16[k].size(), (uint16_t)0);
            d.conv[k].assign(g.conv[k].size(), 0.f);
        }
        d.cur = 0;
        d.lx.assign(g.lx.size(), 0.f);
        d.lk.assign(g.lk.size(), 0.f);
        d.ld.assign(g.ld.size(), 0.f);
        d.la.assign(g.la.size(), 0.f);
    }
    s.ple.resize(ple_st_.size());
    const int eos_id = c.ple_eos_token_id >= 0 ? c.ple_eos_token_id : (c.eos_token_ids.empty() ? 0 : c.eos_token_ids[0]);
    for (size_t l = 0; l < ple_st_.size(); l++) {
        const PleLayerState& g = ple_st_[l];
        PleLayerState& p = s.ple[l];
        for (int k = 0; k < 2; k++) {
            p.ctx_tok[k].assign(g.ctx_tok[k].size(), eos_id);
            p.conv[k].assign(g.conv[k].size(), 0.f);
        }
        p.cur = 0;
        p.ltok.assign(g.ltok.size(), 0);
        p.lconv.assign(g.lconv.size(), 0.f);
    }
    s.qsa.resize(qsa_kv_.size());
    for (size_t l = 0; l < qsa_kv_.size(); l++) {
        s.qsa[l].raw_k.assign(qsa_kv_[l].raw_k.size(), 0.f);
        s.qsa[l].comp_k.assign(qsa_kv_[l].comp_k.size(), 0.f);
    }
    s.dn_pos = 0; s.dn_pending = false; s.dn_pend_start = 0; s.dn_pend_T = 0; s.dn_logged = false;
    return s;
}

// Run forward() with an independent stream's state swapped in, then swap it back (so the global
// single-stream state is never touched). Used to prefill/decode N independent streams one at a time.
void Transformer::forward_seq(HybridSeqState& s, const int* tokens, int T, int start, const ForwardOpts& o, float* logits) {
    std::swap(kv_, s.kv);
    std::swap(dn_, s.dn);
    std::swap(ple_st_, s.ple);
    std::swap(qsa_kv_, s.qsa);
    std::swap(dn_pos_, s.dn_pos);
    std::swap(dn_pending_, s.dn_pending);
    std::swap(dn_pend_start_, s.dn_pend_start);
    std::swap(dn_pend_T_, s.dn_pend_T);
    std::swap(dn_logged_, s.dn_logged);
    auto restore = [&]() {
        std::swap(dn_logged_, s.dn_logged);
        std::swap(dn_pend_T_, s.dn_pend_T);
        std::swap(dn_pend_start_, s.dn_pend_start);
        std::swap(dn_pending_, s.dn_pending);
        std::swap(dn_pos_, s.dn_pos);
        std::swap(qsa_kv_, s.qsa);
        std::swap(ple_st_, s.ple);
        std::swap(dn_, s.dn);
        std::swap(kv_, s.kv);
    };
    try { forward(tokens, T, start, o, logits); }
    catch (...) { restore(); throw; }
    restore();
}

// Packed prefill: several prompts through ONE pass over the weights.
//
// Exactness: no per-token arithmetic changes. The mixer (attention / DeltaNet) and PLE run the exact
// single-request prefill code on the segment's own tokens with its own KV / DeltaNet / PLE / QSA state
// swapped in (the same swap forward_seq does), and the hyper-connection + MoE blocks are row-independent
// by construction (moe_ffn: "the result of a token never depends on what else is in the batch"), so
// running them once over the concatenation is bit-identical to one call per prompt. That is where the win
// is: the expert weights and the hc/dn/attn projections are read once per layer instead of once per prompt.
//
// Preconditions (checked by the caller): hybrid model, no segment empty, and every segment short enough
// that it can never cross the QSA threshold (the packed QSA cache would be shared, and is never read).
bool Transformer::prefill_packed(const int* const* toks, const int* lens, int nj, HybridSeqState* const* sts,
                                 std::string* why) {
    const ModelConfig& c = cfg_;
    if (!c.hybrid()) { if (why) *why = "not a hybrid model"; return false; }
    const int H = c.hidden_size, C = std::max(1, c.hc_count), CH = C * H;
    const bool use_hc = c.has_hc();
    if (nj <= 0) { if (why) *why = "no segments"; return false; }
    int N = 0;
    for (int i = 0; i < nj; i++) {
        if (!toks[i] || !sts[i]) { if (why) *why = "null segment"; return false; }
        if (lens[i] <= 0) { if (why) *why = "empty segment"; return false; }
        // forward() picks its prefill GEMM kernel (lscratch_.fast_prefill / tile_act) from T >= 16; the packed
        // pass has one shared scratch, so only pack when every segment would have chosen the same kernel.
        if (lens[i] < 16) { if (why) *why = "segment shorter than 16 tokens"; return false; }
        N += lens[i];
    }
    std::vector<int> off(nj + 1, 0);
    for (int i = 0; i < nj; i++) off[i + 1] = off[i] + lens[i];

    x_.assign((size_t)N * H, 0.f);
    hyper_x_.assign((size_t)N * CH, 0.f);
    h_.assign((size_t)N * H, 0.f);
    o_.assign((size_t)N * H, 0.f);
    hc_inj_.assign((size_t)N * C, 0.f);
    for (int i = 0; i < nj; i++) {
        for (int t = 0; t < lens[i]; t++) {
            float* dst = use_hc ? &hyper_x_[(size_t)(off[i] + t) * CH] : &x_[(size_t)(off[i] + t) * H];
            embed_row(toks[i][t], dst);
            if (use_hc) for (int s = 1; s < C; s++) std::memcpy(dst + (size_t)s * H, dst, (size_t)H * 4);
        }
    }

    // forward() sizes these for its T; the mixer kernels are called per segment, so size for the longest one.
    int maxT = 1;
    for (int i = 0; i < nj; i++) maxT = std::max(maxT, lens[i]);
    const int qd = c.num_heads * c.head_dim, kvd = c.num_kv_heads * c.head_dim;
    q_.assign((size_t)maxT * qd, 0.f); k_.assign((size_t)maxT * kvd, 0.f); v_.assign((size_t)maxT * kvd, 0.f);
    att_.assign((size_t)maxT * qd, 0.f);
    lscratch_.fast_prefill = true;   // every segment is >= 16 tokens, so this matches forward()'s choice
    static const int pack_tile_env = lb::env_get("PREFILL_TILE") ? std::atoi(lb::env_get("PREFILL_TILE")) : 1;
    lscratch_.tile_act = pack_tile_env != 0;
    pool_.set_wide(true);

    const bool saved_logged = dn_logged_;
    for (int l = 0; l < c.num_layers; l++) {
        LayerWeights& w = layers_[l];
        if (use_hc && w.ple.valid) {
            for (int i = 0; i < nj; i++) {
                dn_logged_ = lens[i] <= kDnLogMax;   // per segment: this is a member the PLE kernel reads
                hyb_ple(l, toks[i], lens[i], true, &hyper_x_[(size_t)off[i] * CH], &sts[i]->ple[l]);
            }
            dn_logged_ = saved_logged;
        }
        if (use_hc) {
            hyb_hc_pre(w.attn_hc, hyper_x_.data(), N, true, h_.data(), hc_inj_.data());
        } else {
            pool_.run(N, [&](int t) { rmsnorm(&x_[(size_t)t * H], w.attn_norm.data(), H, c.rms_norm_eps, &h_[(size_t)t * H]); });
        }
        for (int i = 0; i < nj; i++) {   // mixer: own state, own positions, unchanged single-request kernel
            const float* hi = &h_[(size_t)off[i] * H];
            float* oi = &o_[(size_t)off[i] * H];
            if (w.full) {
                std::swap(kv_, sts[i]->kv);
                std::swap(qsa_kv_, sts[i]->qsa);
                hyb_attention(l, lens[i], 0, true, hi, oi, nullptr, nullptr);
                std::swap(qsa_kv_, sts[i]->qsa);
                std::swap(kv_, sts[i]->kv);
            } else {
                dn_logged_ = lens[i] <= kDnLogMax;
                hyb_deltanet(l, lens[i], true, &sts[i]->dn[l], hi, oi);
                dn_logged_ = saved_logged;
            }
        }
        if (use_hc) {
            hyb_hc_inject(hyper_x_.data(), o_.data(), hc_inj_.data(), N);
            hyb_hc_pre(w.mlp_hc, hyper_x_.data(), N, true, h_.data(), hc_inj_.data());
        } else {
            for (size_t i = 0; i < (size_t)N * H; i++) x_[i] += o_[i];
            pool_.run(N, [&](int t) { rmsnorm(&x_[(size_t)t * H], w.ffn_norm.data(), H, c.rms_norm_eps, &h_[(size_t)t * H]); });
        }
        if (w.moe) {
            moe_layer_ = l;
            moe_ffn(w, N, true);
            if (w.shared && !sh_done_in_moe_) hyb_shared_expert(w, N, true);
        } else {
            const int Id = c.intermediate_size;
            g_.resize((size_t)N * Id); u_.resize((size_t)N * Id); tmp_.resize((size_t)N * Id);
            const LbLinear* ws[2] = {&w.gate, &w.up};
            float* ys[2] = {g_.data(), u_.data()};
            linear_forward_multi(ws, 2, isa_, h_.data(), N, ys, true, lscratch_, &pool_);
            silu_mul(g_.data(), u_.data(), N * Id, tmp_.data());
            linear(w.down, tmp_.data(), N, o_.data(), true);
        }
        if (use_hc) hyb_hc_inject(hyper_x_.data(), o_.data(), hc_inj_.data(), N);
        else for (size_t i = 0; i < (size_t)N * H; i++) x_[i] += o_[i];
    }
    dn_logged_ = saved_logged;

    // Leave the state in exactly the form one forward() leaves it: the chain is "pending" (the new state
    // lives in cur^1) and the next forward -- the first decode step -- commits it. forward_batch_hybrid
    // already does that for the prefill forward_seq() leaves behind, so packed prefill is a drop-in.
    for (int i = 0; i < nj; i++) {
        HybridSeqState& sq = *sts[i];
        sq.dn_pos = 0;
        sq.dn_pending = true;
        sq.dn_pend_start = 0;
        sq.dn_pend_T = lens[i];
    }
    return true;
}

static bool same_vec_bytes(const void* a, size_t an, const void* b, size_t bn) {
    return an == bn && (an == 0 || std::memcmp(a, b, an) == 0);
}

// Gate for prefill_packed: the per-stream state after a packed prefill must be byte-identical to prefilling
// the same prompts one at a time through forward_seq.
bool Transformer::prefill_pack_selftest(std::string* why, const std::vector<std::vector<int>>& prompts) {
    const int nj = (int)prompts.size();
    if (nj < 2) { if (why) *why = "need at least 2 prompts"; return false; }
    int needmax = 64;
    for (const auto& p : prompts) needmax = std::max(needmax, (int)p.size() + 8);
    std::vector<HybridSeqState> a(nj), b(nj);
    for (int i = 0; i < nj; i++) { a[i] = new_seq_state(needmax); b[i] = new_seq_state(needmax); }
    std::vector<int> len(nj);
    for (int i = 0; i < nj; i++) len[i] = (int)prompts[i].size() - 1;   // live split: prefill P-1 tokens
    for (int i = 0; i < nj; i++) {
        ForwardOpts pfo; pfo.logits_from = 1 << 30;
        forward_seq(a[i], prompts[i].data(), len[i], 0, pfo, nullptr);
    }
    std::vector<const int*> tk(nj); std::vector<HybridSeqState*> sp(nj);
    for (int i = 0; i < nj; i++) { tk[i] = prompts[i].data(); sp[i] = &b[i]; }
    std::string e;
    if (!prefill_packed(tk.data(), len.data(), nj, sp.data(), &e)) { if (why) *why = "packed prefill failed: " + e; return false; }
    auto bad = [&](int i, const char* what) {
        if (why) *why = std::string(what) + " differs (stream " + std::to_string(i) + ")";
        return false;
    };
    const ModelConfig& c = cfg_;
    for (int i = 0; i < nj; i++) {
        const HybridSeqState& x = a[i];
        const HybridSeqState& y = b[i];
        if (!same_vec_bytes(x.kv.k8.data(), x.kv.k8.size(), y.kv.k8.data(), y.kv.k8.size())) return bad(i, "kv.k8");
        if (!same_vec_bytes(x.kv.v8.data(), x.kv.v8.size(), y.kv.v8.data(), y.kv.v8.size())) return bad(i, "kv.v8");
        if (!same_vec_bytes(x.kv.ks.data(), x.kv.ks.size() * 4, y.kv.ks.data(), y.kv.ks.size() * 4)) return bad(i, "kv.ks");
        if (!same_vec_bytes(x.kv.vs.data(), x.kv.vs.size() * 4, y.kv.vs.data(), y.kv.vs.size() * 4)) return bad(i, "kv.vs");
        if (!same_vec_bytes(x.kv.kf.data(), x.kv.kf.size() * 4, y.kv.kf.data(), y.kv.kf.size() * 4)) return bad(i, "kv.kf");
        if (!same_vec_bytes(x.kv.vf.data(), x.kv.vf.size() * 4, y.kv.vf.data(), y.kv.vf.size() * 4)) return bad(i, "kv.vf");
        for (int l = 0; l < c.num_layers; l++) {
            if (!layers_[l].full) {
                const DnLayerState& p = x.dn[l];
                const DnLayerState& q = y.dn[l];
                if (p.cur != q.cur) return bad(i, "dn.cur");
                for (int k = 0; k < 2; k++) {   // the pending chain lives in cur^1, so compare both buffers
                    if (!same_vec_bytes(p.S[k].data(), p.S[k].size() * 4, q.S[k].data(), q.S[k].size() * 4)) return bad(i, "dn.S");
                    if (!same_vec_bytes(p.conv[k].data(), p.conv[k].size() * 4, q.conv[k].data(), q.conv[k].size() * 4)) return bad(i, "dn.conv");
                }
            }
            if (layers_[l].ple.valid) {
                const PleLayerState& p = x.ple[l];
                const PleLayerState& q = y.ple[l];
                if (p.cur != q.cur) return bad(i, "ple.cur");
                for (int k = 0; k < 2; k++) {
                    if (!same_vec_bytes(p.ctx_tok[k].data(), p.ctx_tok[k].size() * 4, q.ctx_tok[k].data(), q.ctx_tok[k].size() * 4)) return bad(i, "ple.ctx_tok");
                    if (!same_vec_bytes(p.conv[k].data(), p.conv[k].size() * 4, q.conv[k].data(), q.conv[k].size() * 4)) return bad(i, "ple.conv");
                }
            }
        }
        for (size_t l = 0; l < x.qsa.size() && l < y.qsa.size(); l++) {
            if (!same_vec_bytes(x.qsa[l].raw_k.data(), x.qsa[l].raw_k.size() * 4, y.qsa[l].raw_k.data(), y.qsa[l].raw_k.size() * 4)) return bad(i, "qsa.raw_k");
            if (!same_vec_bytes(x.qsa[l].comp_k.data(), x.qsa[l].comp_k.size() * 4, y.qsa[l].comp_k.data(), y.qsa[l].comp_k.size() * 4)) return bad(i, "qsa.comp_k");
        }
        if (x.dn_pos != y.dn_pos) return bad(i, "dn_pos");
        if (x.dn_pending != y.dn_pending || x.dn_pend_start != y.dn_pend_start || x.dn_pend_T != y.dn_pend_T) return bad(i, "dn_pending");
    }
    if (why) *why = "ok";
    return true;
}

// Token-exact gate for forward_seq: a prompt prefilled + 8 greedy tokens through an independent
// HybridSeqState must produce exactly the same tokens as the global single-stream forward().
bool Transformer::seq_selftest(std::string* why) {
    std::vector<int> synthetic(16);
    for (int i = 0; i < 16; i++) synthetic[i] = 100 + (i * 37) % 20000;
    return seq_selftest(why, synthetic, 8);
}

// Same check on a caller-supplied prompt: prefill + N greedy decode steps through the global path and
// through a fresh HybridSeqState. On a mismatch, why reports the first differing step and the max |logit|
// difference at that step (a large diff = a real numerical difference, a tiny one = a near-tie).
bool Transformer::seq_selftest(std::string* why, const std::vector<int>& prompt, int steps) {
    const ModelConfig& c = cfg_;
    const int V = c.vocab_size, L = (int)prompt.size(), N = std::max(1, steps);
    std::vector<float> lg((size_t)V);
    auto next = [&](const float* p) { int b = 0; for (int i = 1; i < V; i++) if (p[i] > p[b]) b = i; return b; };
    auto run = [&](auto fwd, std::vector<int>& out) {
        out.clear();
        ForwardOpts pfo; pfo.logits_from = L - 1;
        fwd(prompt.data(), L, 0, pfo, lg.data());
        out.push_back(next(lg.data()));
        for (int i = 0; i + 1 < N; i++) {
            ForwardOpts dfo; dfo.logits_from = 0;
            fwd(&out.back(), 1, L + i, dfo, lg.data());
            out.push_back(next(lg.data()));
        }
    };
    std::vector<int> ref, got;
    run([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward(tk, T, st, fo, l); }, ref);
    HybridSeqState s = new_seq_state(std::max(64, L + N + 8));
    run([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward_seq(s, tk, T, st, fo, l); }, got);
    if (ref != got) {
        int k = 0; while (k < (int)ref.size() && k < (int)got.size() && ref[k] == got[k]) k++;
        // re-run both paths up to the first differing step, keeping the logits of that step
        std::vector<float> la((size_t)V), lb2((size_t)V);
        auto upto = [&](auto fwd, std::vector<int>& o, float* keep) {
            o.clear();
            ForwardOpts pfo; pfo.logits_from = L - 1;
            fwd(prompt.data(), L, 0, pfo, lg.data());
            o.push_back(next(lg.data()));
            for (int i = 0; i <= k && i + 1 < N; i++) {
                ForwardOpts dfo; dfo.logits_from = 0;
                fwd(&o.back(), 1, L + i, dfo, (i == k ? keep : lg.data()));
                o.push_back(next(i == k ? keep : lg.data()));
            }
        };
        HybridSeqState s2 = new_seq_state(std::max(64, L + N + 8));
        upto([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward(tk, T, st, fo, l); }, ref, la.data());
        upto([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward_seq(s2, tk, T, st, fo, l); }, got, lb2.data());
        float mx = 0; int ami = 0;
        for (int i = 0; i < V; i++) { float d = std::fabs(la[i] - lb2[i]); if (d > mx) { mx = d; ami = i; } }
        if (why) *why = "token mismatch at step " + std::to_string(k) + " (ref " + std::to_string(ref[k]) + " got " + std::to_string(got[k]) +
                        "); max|dlogit| " + std::to_string(mx) + " at id " + std::to_string(ami) +
                        " (ref " + std::to_string(la[ami]) + " got " + std::to_string(lb2[ami]) + ")";
        return false;
    }
    if (why) *why = "ok";
    return true;
}


// Weight-stationary batched decode of T independent hybrid streams, one token each. Row t reads its
// token from items[t].token at absolute position items[t].pos and advances seqs[t]'s KV / DeltaNet /
// PLE state. The weight-bound projections (HC, DeltaNet dn_qkv/dn_z/dn_out, attention q/k/v/o, MoE,
// lm_head) run once over all T rows; only the state-bound work (conv, delta rule, KV write/read,
// PLE conv/context) is per row. Every row is bit-identical to the single-stream path for the same
// state and token, so N streams decode at the cost of one weight pass.
//
// The QSA (compressed-index) attention selection is only implemented on the single-stream path here;
// batched rows must stay below the QSA threshold ((indexer_budget/compress_ratio + 1) * compress_ratio).
void Transformer::forward_batch_hybrid(const BatchItem* items, int T, HybridSeqState* const* seqs, const BatchOpts& o, float* logits) {
    const int H = cfg_.hidden_size, NH = cfg_.num_heads, KVH = cfg_.num_kv_heads, hd = cfg_.head_dim;
    const int qd = NH * hd, kvd = KVH * hd;
    if (T <= 0) return;
    if (hd > 512) fail("forward_batch_hybrid: head_dim > 512 unsupported");
    if (kv_.mode != KvMode::Int8) fail("forward_batch_hybrid needs the int8 KV cache");
    const bool use_hc = cfg_.has_hc();
    const int C = use_hc ? cfg_.hc_count : 1, CH = C * H;
    const bool use_res = true;   // batched decode always adds residuals

    static const bool bg_phase = lb::env_get("BGEN_PHASE") != nullptr;   // diagnostic: phase split of a batched pass
    static double bg_t[7] = {0,0,0,0,0,0,0};   // ple, hc, dn, attn, moe, lm_head, other
    const auto bg_now = [&] { return std::chrono::steady_clock::now(); };
    auto bg_mark = [&](int slot, std::chrono::steady_clock::time_point t0) {
        if (bg_phase) bg_t[slot] += std::chrono::duration<double>(bg_now() - t0).count();
    };
    std::vector<int> pos(T);
    std::vector<KvCache*> kvs(T);
    const int qsa_thr = cfg_.has_qsa() ? (cfg_.indexer_budget / std::max(1, cfg_.indexer_compress_ratio) + 1) * std::max(1, cfg_.indexer_compress_ratio) : 0;
    for (int t = 0; t < T; t++) {
        pos[t] = items[t].pos;
        kvs[t] = &seqs[t]->kv;
        HybridSeqState& sq = *seqs[t];
        if (pos[t] < 0 || pos[t] + 1 > sq.kv.max_seq) fail("forward_batch_hybrid: position out of range");
        // Finish a pending chain from a previous forward (full commit = flip to the buffer the kernels wrote).
        if (sq.dn_pending) {
            if (sq.dn_pend_start + sq.dn_pend_T != pos[t])
                fail("forward_batch_hybrid: stream " + std::to_string(t) + " pending chain at " + std::to_string(sq.dn_pend_start) + "+" + std::to_string(sq.dn_pend_T) + " but token is at " + std::to_string(pos[t]));
            for (int l = 0; l < cfg_.num_layers; l++) {
                if (!layers_[l].full) sq.dn[l].cur ^= 1;
                if (layers_[l].ple.valid) sq.ple[l].cur ^= 1;
            }
            sq.dn_pos = pos[t];
            sq.dn_pending = false;
        }
        if (sq.dn_pos != pos[t]) fail("forward_batch_hybrid: stream " + std::to_string(t) + " DeltaNet state at " + std::to_string(sq.dn_pos) + " but token is at " + std::to_string(pos[t]));
        if (qsa_thr && pos[t] + 1 >= qsa_thr) fail("forward_batch_hybrid: QSA context (pos >= " + std::to_string(qsa_thr) + ") is single-stream only");
    }

    {   // Round 71: batched decode of >= BATCH_WIDE rows (default 8) uses the wide pool (all PREFILL_THREADS workers, 12 cores). The dense phases are nibble-ALU bound at T>=8, so
        // 12 workers instead of 9 give +8 % at 16 streams. The decomposition is by task, not by thread, so the result is unchanged. VELTRA_BATCH_WIDE=0 restores the old 9-worker behaviour.
        static const int bw = lb::env_get("BATCH_WIDE") ? std::atoi(lb::env_get("BATCH_WIDE")) : 8;
        pool_.set_wide(bw > 0 && T >= bw);
    }
    lscratch_.fast_prefill = false;
    // Diagnostic / candidate: per-tile activation quantisation (128-column tiles, no second plane) as used by
    // the prefill kernels.  The weight-stationary kernels need those per-tile scales, so this switches the dense
    // linears of the batched decode to the same kernel family as the (byte-identical) packed prefill.
    static const bool bg_tile = [] {
        const char* e = lb::env_get("BG_TILE");
        return e && std::atoi(e) != 0;
    }();
    lscratch_.tile_act = bg_tile;
    if (use_hc) { hyper_x_.resize((size_t)T * CH); hc_inj_.resize((size_t)T * C); }
    else x_.resize((size_t)T * H);
    h_.resize((size_t)T * H);
    q_.resize((size_t)T * qd); k_.resize((size_t)T * kvd); v_.resize((size_t)T * kvd);
    att_.resize((size_t)T * qd); o_.resize((size_t)T * H);
    const int Id = cfg_.intermediate_size;
    if (Id > 0 && !all_moe_) { g_.resize((size_t)T * Id); u_.resize((size_t)T * Id); tmp_.resize((size_t)T * Id); }
    bat_order_.resize(T);
    for (int t = 0; t < T; t++) bat_order_[t] = t;

    // embeddings (one row per stream)
    for (int t = 0; t < T; t++) {
        float* dst = use_hc ? &hyper_x_[(size_t)t * CH] : &x_[(size_t)t * H];
        embed_row(items[t].token, dst);
        if (use_hc) for (int s = 1; s < C; s++) std::memcpy(dst + (size_t)s * H, dst, (size_t)H * 4);
    }

    for (int l = 0; l < cfg_.num_layers; l++) {
        LayerWeights& w = layers_[l];
        // PLE is one layer; run it per stream (T=1) so each stream keeps its own context/conv state.
        if (use_hc && w.ple.valid) {
            const auto tp0 = bg_now();
            for (int t = 0; t < T; t++) hyb_ple(l, &items[t].token, 1, use_res, &hyper_x_[(size_t)t * CH], &seqs[t]->ple[l]);
            bg_mark(0, tp0);
        }
        // attention-side pre-norm / hyper-connection mix
        const auto th0 = bg_now();
        if (use_hc) {
            hyb_hc_pre(w.attn_hc, hyper_x_.data(), T, use_res, h_.data(), hc_inj_.data());
        } else {
            for (int t = 0; t < T; t++) rmsnorm(&x_[(size_t)t * H], w.attn_norm.data(), H, cfg_.rms_norm_eps, &h_[(size_t)t * H]);
        }
        bg_mark(1, th0);
        // mixer
        if (w.full) {
            const auto tm0 = bg_now();
            hyb_attention(l, T, 0, use_res, h_.data(), o_.data(), kvs.data(), pos.data());
            bg_mark(3, tm0);
        } else {
            const auto tm0 = bg_now();
            std::vector<DnLayerState*> st(T);
            for (int t = 0; t < T; t++) st[t] = &seqs[t]->dn[l];
            hyb_deltanet_batch(l, T, st.data(), use_res);
            bg_mark(2, tm0);
        }
        const auto ti0 = bg_now();
        if (use_hc) hyb_hc_inject(hyper_x_.data(), o_.data(), hc_inj_.data(), T);
        else for (size_t i = 0; i < (size_t)T * H; i++) x_[i] += o_[i];

        // MLP-side pre-norm / hyper-connection mix
        if (use_hc) {
            hyb_hc_pre(w.mlp_hc, hyper_x_.data(), T, use_res, h_.data(), hc_inj_.data());
        } else {
            for (int t = 0; t < T; t++) rmsnorm(&x_[(size_t)t * H], w.ffn_norm.data(), H, cfg_.rms_norm_eps, &h_[(size_t)t * H]);
        }
        bg_mark(1, ti0);
        if (w.moe) {
            const auto te0 = bg_now();
            moe_layer_ = l;
            moe_ffn(w, T, use_res);
            if (w.shared && !sh_done_in_moe_) hyb_shared_expert(w, T, use_res);
            bg_mark(4, te0);
        } else {
            const LbLinear* ws[2] = {&w.gate, &w.up};
            float* ys[2] = {g_.data(), u_.data()};
            linear_forward_multi(ws, 2, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
            silu_mul(g_.data(), u_.data(), T * Id, tmp_.data());
            linear(w.down, tmp_.data(), T, o_.data(), use_res);
        }
        if (use_hc) hyb_hc_inject(hyper_x_.data(), o_.data(), hc_inj_.data(), T);
        else for (size_t i = 0; i < (size_t)T * H; i++) x_[i] += o_[i];
    }

    // Commit the advanced recurrent state for every stream (the batched kernels write into cur^1).
    for (int t = 0; t < T; t++) {
        HybridSeqState& sq = *seqs[t];
        for (int l = 0; l < cfg_.num_layers; l++) {
            if (!layers_[l].full) sq.dn[l].cur ^= 1;
            if (layers_[l].ple.valid) sq.ple[l].cur ^= 1;
        }
        sq.dn_pos = pos[t] + 1;
        sq.dn_pending = false;
        sq.dn_logged = false;
    }

    const int Tl = T - o.logits_from;
    if (Tl > 0 && logits) {
        if (use_hc) {
            hyb_hc_pre(hc_mixer_, &hyper_x_[(size_t)o.logits_from * CH], Tl, use_res, h_.data(), nullptr);
        } else {
            for (int t = 0; t < Tl; t++)
                rmsnorm(&x_[(size_t)(o.logits_from + t) * H], out_norm_.data(), H, cfg_.rms_norm_eps, &h_[(size_t)t * H]);
        }
        lm_head_draft_ = false;
        lm_head_exact_ = o.greedy && head_vocab_.empty();
        lm_head_screen_ok_ = o.screen_ok;
        union_head_ = false; head_cand_ = nullptr;
        lm_head_argmax_ = o.greedy_argmax;   // greedy rows: exact argmax without materialising T*V logits
        const auto tq0 = bg_now();
        // Greedy batched decode: use the same 4-bit screening rule as the live single-stream path, but scan
        // the head once for all rows (each row keeps its own bound/survivor set) instead of once per row.
        // Per-row argmax is identical to lm_head_screen at T=1 (same margins, same exact int8 rerank).
        if (screen_head_ && o.greedy && o.screen_ok && !screen_est_out_ && Tl > 1 && Tl <= 64 && head_vocab_.empty()) {
            head_screened_calls++;
            // The 2-level screen kernel takes at most kMaxBatch (16) tokens per call; rows are independent, so
            // chunk larger greedy batches (e.g. T=32 with --batch-sched 32) into <=16-row calls. Per-row argmax
            // is identical to the T=1 screen, so this stays bit-exact.
            int* const am_saved = lm_head_argmax_;
            for (int off = 0; off < Tl; off += 16) {
                const int n = std::min(16, Tl - off);
                lm_head_argmax_ = am_saved ? am_saved + off : nullptr;
                lm_head_screen_multi(h_.data() + (size_t)off * H, n, nullptr, logits + (size_t)off * cfg_.vocab_size);
            }
            lm_head_argmax_ = am_saved;
        } else {
            lm_head(h_.data(), Tl, logits);
        }
        bg_mark(5, tq0);
        lm_head_argmax_ = nullptr;
        lm_head_exact_ = false;
        lm_head_screen_ok_ = true;
    }
    if (bg_phase) {
        std::fprintf(stderr, "[bgphase] T=%d ple %.1f hc %.1f dn %.1f attn %.1f moe %.1f head %.1f uniq %ld (ms)\n",
                     T, bg_t[0]*1e3, bg_t[1]*1e3, bg_t[2]*1e3, bg_t[3]*1e3, bg_t[4]*1e3, bg_t[5]*1e3, moe_uniq_last_);
        if (g_micro.on) {   // per-pass hc split (only with VELTRA_MICRO=1)
            static double hp[6] = {0,0,0,0,0,0};
            const double cur[6] = {g_micro.groupnorm, g_micro.hc_down, g_micro.hc_silu, g_micro.hc_up, g_micro.hc_mix, g_micro.hc_inj};
            std::fprintf(stderr, "[bgphase]   hc: norm %.1f down %.1f silu %.1f up %.1f mix %.1f inj %.1f (ms)\n",
                         (cur[0]-hp[0])*1e3, (cur[1]-hp[1])*1e3, (cur[2]-hp[2])*1e3,
                         (cur[3]-hp[3])*1e3, (cur[4]-hp[4])*1e3, (cur[5]-hp[5])*1e3);
            for (int i = 0; i < 6; i++) hp[i] = cur[i];
        }
        for (double& v : bg_t) v = 0;
    }
}

// Token-exact gate for forward_batch_hybrid: N independent streams prefill + decode greedily. The
// batched decode (all streams in one weight pass) must emit exactly the same tokens as decoding each
// stream separately through forward_seq().
bool Transformer::hybrid_batch_selftest(std::string* why) {
    const ModelConfig& c = cfg_;
    const int N = lb::env_get("HBS_N") ? std::atoi(lb::env_get("HBS_N")) : 8;
    const int STEPS = lb::env_get("HBS_STEPS") ? std::atoi(lb::env_get("HBS_STEPS")) : 12;
    // Track-B quality report: instead of stopping at the first token mismatch, keep the two paths on the
    // reference token sequence and report how far the batched logits are from the single-stream (live) path.
    static const bool stats = lb::env_get("HBS_STATS") != nullptr;
    const int V = c.vocab_size, L = 16;
    std::vector<int> prompts((size_t)N * L);
    for (int n = 0; n < N; n++)
        for (int i = 0; i < L; i++) prompts[(size_t)n * L + i] = 100 + (n * 911 + i * 37) % 20000;
    std::vector<float> lg((size_t)V), lgb((size_t)N * V);
    auto amax = [&](const float* p) { int b = 0; for (int i = 1; i < V; i++) if (p[i] > p[b]) b = i; return b; };
    const int max_seq = std::max(64, L + STEPS + 8);
    long nmis = 0, ncmp = 0;
    double maxdiff = 0.0, sumkl = 0.0, sumtop1ref = 0.0;
    std::vector<double> pref((size_t)V), pbat((size_t)V);
    std::vector<float> refv((size_t)N * V);
    std::vector<HybridSeqState> ref(N), bat(N);
    std::vector<int> cur(N);
    for (int n = 0; n < N; n++) {
        bat[n] = new_seq_state(max_seq);
        ForwardOpts pfo; pfo.logits_from = L - 1;
        forward_seq(bat[n], &prompts[(size_t)n * L], L, 0, pfo, lg.data());
        cur[n] = amax(lg.data());
        ref[n] = bat[n];
    }
    for (int step = 0; step < STEPS; step++) {
        std::vector<int> nref(N);
        for (int n = 0; n < N; n++) {
            ForwardOpts dfo; dfo.logits_from = 0;
            forward_seq(ref[n], &cur[n], 1, L + step, dfo, lg.data());
            nref[n] = amax(lg.data());
            if (stats) std::memcpy(&refv[(size_t)n * V], lg.data(), (size_t)V * sizeof(float));
        }
        std::vector<BatchItem> items(N);
        std::vector<HybridSeqState*> ptrs(N);
        for (int n = 0; n < N; n++) { items[n].token = cur[n]; items[n].pos = L + step; items[n].slice = -1; ptrs[n] = &bat[n]; }
        BatchOpts bo; bo.logits_from = 0; bo.greedy = false; bo.screen_ok = false; bo.fast = 0;
        forward_batch_hybrid(items.data(), N, ptrs.data(), bo, lgb.data());
        for (int n = 0; n < N; n++) {
            const int nb = amax(&lgb[(size_t)n * V]);
            if (stats) {   // logit-space deviation from the live single-stream path (same token context)
                const float* pr = &refv[(size_t)n * V];
                const float* pb = &lgb[(size_t)n * V];
                float mr = pr[0], mb = pb[0];
                for (int i = 1; i < V; i++) { mr = std::max(mr, pr[i]); mb = std::max(mb, pb[i]); }
                double zr = 0.0, zb = 0.0;
                for (int i = 0; i < V; i++) { pref[i] = std::exp((double)(pr[i] - mr)); zr += pref[i]; pbat[i] = std::exp((double)(pb[i] - mb)); zb += pbat[i]; }
                double kl = 0.0;
                for (int i = 0; i < V; i++) {
                    const double q = pref[i] / zr, p = pbat[i] / zb;
                    if (q > 1e-12) kl += q * std::log(q / std::max(p, 1e-300));
                    const double d = std::fabs((double)pr[i] - (double)pb[i]);
                    if (d > maxdiff) maxdiff = d;
                }
                sumkl += kl; sumtop1ref += pref[nref[n]] / zr; ncmp++;
            }
            if (nb != nref[n]) {
                nmis++;
                if (!stats) {
                    if (why) *why = "step " + std::to_string(step) + " stream " + std::to_string(n) + ": batched " + std::to_string(nb) + " vs ref " + std::to_string(nref[n]);
                    return false;
                }
            }
            cur[n] = nref[n];
        }
    }
    if (stats) {
        std::printf("{\"hbs_stats\":{\"cmp\":%ld,\"mismatch\":%ld,\"max_logit_diff\":%.6g,\"mean_kl\":%.6g,\"mean_ref_top1_p\":%.6g}}\n",
                    ncmp, nmis, maxdiff, ncmp ? sumkl / (double)ncmp : 0.0, ncmp ? sumtop1ref / (double)ncmp : 0.0);
    }
    if (why) *why = "ok";
    return nmis == 0;
}

namespace {
int hb_argmax(const float* v, int n) { int b = 0; for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b; }
int hb_sample(const std::vector<float>& p, std::mt19937_64& rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double c = 0; int last = 0;
    for (size_t i = 0; i < p.size(); i++) { if (p[i] <= 0.f) continue; c += p[i]; last = (int)i; if (c >= u) return (int)i; }
    return last;
}
}  // namespace

// Batched generation for independent hybrid streams (greedy or sampled): prefill each prompt into its
// own HybridSeqState, then decode the still-active streams in lockstep through forward_batch_hybrid,
// dropping streams as they hit EOS / a stop token / max_new / a callback that returns false. Fills each
// job's GenStats. Returns false without doing any work when the batch is not eligible (non-hybrid, QSA
// context, test-time search, empty prompt); the caller then falls back to per-request generate().
bool hybrid_generate_batch(Transformer& model, const ModelConfig& cfg, std::vector<HybridBatchJob>& jobs,
                           const HybridAdmitFn& admit) {
    const int V = cfg.vocab_size;
    if (jobs.empty()) return true;
    if (!cfg.hybrid()) return false;
    const int qsa_thr = cfg.has_qsa() ? (cfg.indexer_budget / std::max(1, cfg.indexer_compress_ratio) + 1) * std::max(1, cfg.indexer_compress_ratio) : (1 << 30);
    auto eligible = [&](const HybridBatchJob& j) {
        return j.prompt && j.opt && !j.prompt->empty() && j.opt->search.n <= 1 &&
               (int)j.prompt->size() + std::max(0, j.opt->max_new_tokens) + 2 <= qsa_thr;
    };
    for (auto& j : jobs) if (!eligible(j)) return false;
    auto need_of = [](const HybridBatchJob& j) {
        return (int)j.prompt->size() + std::max(0, j.opt->max_new_tokens) + 8;
    };
    int needmax = 1;
    for (auto& j : jobs) needmax = std::max(needmax, need_of(j));

    std::vector<HybridSeqState> st;
    std::vector<std::vector<int>> out;
    std::vector<int> pos, feed;
    std::vector<char> done, fin;
    std::vector<std::mt19937_64> rng;
    std::vector<std::vector<float>> probs;
    std::vector<float> lgb;
    std::vector<int> amaxv;   // greedy rows: exact argmax ids filled by the screened head
    std::vector<double> prefill_s, t_start;
    auto grow = [&](int n) {
        st.resize(n); out.resize(n); pos.resize(n, 0); feed.resize(n, -1); done.resize(n, 0); fin.resize(n, 0);
        probs.resize(n); prefill_s.resize(n, 0.0); t_start.resize(n, 0.0);
        while ((int)rng.size() < n) rng.emplace_back(0);
    };
    grow((int)jobs.size());

    // Same prefill/decode split as the single-stream decoder (SpecDecoder): prefill all but the last prompt
    // token, then feed that token as the first decode step. The T>1 prefill kernels and the T=1 decode
    // kernels round differently, so this boundary is part of the exact-token contract with the live path.
    auto prefill_one = [&](int n) {
        HybridBatchJob& j = jobs[n];
        const int P = (int)j.prompt->size();
        const auto t0 = std::chrono::steady_clock::now();
        if (P > 1) {
            ForwardOpts pfo; pfo.logits_from = 1 << 30;   // no logits: the next step produces them
            model.forward_seq(st[n], j.prompt->data(), P - 1, 0, pfo, nullptr);
        }
        prefill_s[n] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    // Packed prefill: one pass over the weights for the prompts of the group instead of one pass per prompt.
    // Bit-identical to the per-prompt path (--prefill-pack-selftest compares the resulting KV / DeltaNet /
    // PLE / QSA state byte for byte). Only segments that forward() would run with its prefill GEMM kernel
    // (T >= 16) can share the pass, so short prompts are prefilled the normal way afterwards.
    // VELTRA_PREFILL_PACK=0 turns it off.
    auto prefill_range = [&](int a, int b) {
        static const bool pack_log = lb::env_get("BGEN_LOG") != nullptr;
        const int cnt = b - a;
        const char* pk = lb::env_get("PREFILL_PACK");
        const bool pack = (pk == nullptr || std::atoi(pk) != 0) && cnt > 1;
        int np = 0;
        double pack_dt = 0;
        std::vector<char> pfd(cnt, 0);
        if (pack) {
            std::vector<const int*> pt(cnt);
            std::vector<int> pl(cnt);
            std::vector<HybridSeqState*> pst(cnt);
            std::vector<int> which;
            for (int i = 0; i < cnt; i++) {
                const int P = (int)jobs[a + i].prompt->size();
                if (P > 1 && P - 1 >= 16) { pt[np] = jobs[a + i].prompt->data(); pl[np] = P - 1; pst[np] = &st[a + i]; which.push_back(i); np++; }
            }
            if (np > 1) {
                const auto t0 = std::chrono::steady_clock::now();
                std::string e;
                if (model.prefill_packed(pt.data(), pl.data(), np, pst.data(), &e)) {
                    pack_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    for (int i : which) { prefill_s[a + i] = pack_dt; pfd[i] = 1; }
                } else {
                    if (pack_log) std::fprintf(stderr, "[bgen] packed prefill skipped: %s\n", e.c_str());
                    np = 0;
                }
            } else np = 0;
        }
        if (pack_log) std::fprintf(stderr, "[bgen] prefill packed=%d/%d (%.3f s)\n", np, cnt, pack_dt);
        for (int i = 0; i < cnt; i++) if (!pfd[i]) prefill_one(a + i);
    };
    auto init_stream = [&](int n) {   // pos / first token / rng after that stream's prefill
        HybridBatchJob& j = jobs[n];
        const int P = (int)j.prompt->size();
        pos[n] = P - 1;
        feed[n] = (*j.prompt)[P - 1];
        rng[n].seed(j.opt->sampling.seed ? j.opt->sampling.seed : 0x9e3779b97f4a7c15ull);
        done[n] = 0;
        if (j.opt->max_new_tokens <= 0) { done[n] = 1; j.stats.finish_reason = "length"; }
    };
    for (int n = 0; n < (int)jobs.size(); n++) st[n] = model.new_seq_state(needmax);
    prefill_range(0, (int)jobs.size());
    for (int n = 0; n < (int)jobs.size(); n++) init_stream(n);

    auto is_stop = [&](int n, int t) {
        for (int e : cfg.eos_token_ids) if (t == e) return true;
        for (int e : jobs[n].opt->stop_tokens) if (t == e) return true;
        return false;
    };
    const auto td0 = std::chrono::steady_clock::now();
    const auto since0 = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count(); };
    double fwd_s = 0, cb_s = 0;   // VELTRA_BGEN_TIMING: engine pass vs callback/argmax split
    int n_steps = 0, n_rows = 0;
    const bool tmg = lb::env_get("BGEN_TIMING") != nullptr;
    // A stream that finished gets its final stats here and fires on_done, so a caller can reply while the
    // rest of the batch keeps running (mid-batch admission would otherwise hold every reply until the end).
    auto finish = [&](int n) {
        if (fin[n]) return;
        fin[n] = 1;
        HybridBatchJob& j = jobs[n];
        GenStats& s = j.stats;
        s.prompt_tokens = (int)j.prompt->size();
        s.generated_tokens = (int)out[n].size();
        s.prefill_s = prefill_s[n];
        s.decode_s = std::max(0.0, since0() - t_start[n]);
        s.tokens_per_s = s.decode_s > 0 ? s.generated_tokens / s.decode_s : 0.0;
        if (s.finish_reason.empty()) s.finish_reason = "length";
        if (j.on_done) j.on_done();
    };
    int active = 0;
    for (int n = 0; n < (int)jobs.size(); n++) active += done[n] ? 0 : 1;
    while (active > 0) {
        const int M = (int)jobs.size();
        std::vector<int> idx; idx.reserve(active);
        for (int n = 0; n < M; n++) if (!done[n]) idx.push_back(n);
        const int T = (int)idx.size();
        n_steps++; n_rows += T;
        std::vector<BatchItem> items(T); std::vector<HybridSeqState*> ptrs(T);
        for (int k = 0; k < T; k++) { const int n = idx[k]; items[k].token = feed[n]; items[k].pos = pos[n]; items[k].slice = -1; ptrs[k] = &st[n]; }
        // All-greedy batches may use the screened head (same rule as the live single-stream path); a sampled
        // row needs the full distribution, so then every row uses the full head.
        bool all_greedy = true;
        for (int k = 0; k < T; k++) if (jobs[idx[k]].opt->sampling.temperature > 0.f) { all_greedy = false; break; }
        // Greedy: ask the screened head for the argmax directly (no T*V zero-fill, no -inf fill, no rescan).
        if (all_greedy) { lgb.resize((size_t)T * V); amaxv.assign(T, -1); }
        else lgb.assign((size_t)T * V, 0.f);
        BatchOpts bo; bo.logits_from = 0; bo.greedy = all_greedy; bo.screen_ok = all_greedy; bo.fast = 0;
        bo.greedy_argmax = all_greedy ? amaxv.data() : nullptr;
        const auto tf0 = std::chrono::steady_clock::now();
        model.forward_batch_hybrid(items.data(), T, ptrs.data(), bo, lgb.data());
        if (tmg) fwd_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
        for (int k = 0; k < T; k++) {
            const int n = idx[k];
            const float* L = &lgb[(size_t)k * V];
            const int tok = jobs[n].opt->sampling.temperature <= 0.f
                                ? ((!amaxv.empty() && amaxv[k] >= 0) ? amaxv[k] : hb_argmax(L, V))
                                : (sampling_probs(L, V, jobs[n].opt->sampling, probs[n]), hb_sample(probs[n], rng[n]));
            feed[n] = tok;
            pos[n]++;
            out[n].push_back(tok);
            const auto tc0 = std::chrono::steady_clock::now();
            const bool keep = !jobs[n].on_token || jobs[n].on_token(tok);
            if (tmg) cb_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
            if (!keep) { jobs[n].stats.finish_reason = "cancelled"; done[n] = 1; active--; finish(n); continue; }
            if (is_stop(n, tok)) { jobs[n].stats.finish_reason = "stop"; done[n] = 1; active--; finish(n); continue; }
            if ((int)out[n].size() >= jobs[n].opt->max_new_tokens) { jobs[n].stats.finish_reason = "length"; done[n] = 1; active--; finish(n); continue; }
        }
        // Mid-batch admission: fill the freed slots from the caller's queue. The newcomers are prefilled
        // exactly like the initial batch (same P-1 split, packed when they arrive together), so their tokens
        // do not depend on when they joined.
        if (admit) {
            const int before = (int)jobs.size();
            const int added = admit(jobs, active);
            if (added > 0) {
                for (int n = before; n < before + added; n++) needmax = std::max(needmax, need_of(jobs[n]));
                grow(before + added);
                for (int n = before; n < before + added; n++) st[n] = model.new_seq_state(needmax);
                prefill_range(before, before + added);
                const double tnow = since0();
                for (int n = before; n < before + added; n++) {
                    init_stream(n);
                    t_start[n] = tnow;
                    if (!done[n]) active++;
                }
            }
        }
    }
    for (int n = 0; n < (int)jobs.size(); n++) finish(n);
    const double dec_s = since0();
    if (tmg) std::fprintf(stderr, "[bgen] steps %d rows %d total %.3fs fwd %.3fs (%.1f ms/step) callback %.3fs\n",
                          n_steps, n_rows, dec_s, fwd_s, n_steps ? fwd_s * 1000.0 / n_steps : 0.0, cb_s);
    return true;
}

void Transformer::hyb_attention(int l, int T, int start, bool use_res, const float* h_in, float* out, KvCache* const* kvs, const int* poss) {
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
    const float* hin = h_in ? h_in : h_.data();
    float* oout = out ? out : o_.data();
    const int NH = c.num_heads, KVH = c.num_kv_heads, hd = c.head_dim, qd = NH * hd, kvd = KVH * hd;
    const int rd = c.rotary_dim > 0 ? c.rotary_dim : hd, half = rope_half_;
    const bool gate = c.attn_output_gate, i8 = kv_.mode == KvMode::Int8;
    if (gate) hy_qg_.resize((size_t)T * 2 * qd);
    hy_gate_.resize((size_t)T * qd);
    dg_switch(DG_AT_QKV);
    {
        const LbLinear* ws[3] = {&w.q, &w.k, &w.v};
        float* ys[3] = {gate ? hy_qg_.data() : q_.data(), k_.data(), v_.data()};
        PfScope pf(PF_AT_QKV);
        linear_forward_multi(ws, 3, isa_, hin, T, ys, use_res, lscratch_, &pool_);
    }
    PfScope pfp(PF_AT_PREP); dg_switch(DG_AT_PREP);
    auto prep_q = [&](int t, int h) {   // one query head: split [q | gate], qk-norm, partial RoPE (heads are independent -> any task split is bit-identical)
        const int pos = (tree_active_ && !kvs) ? (start + tree_depth_[t]) : (poss ? poss[t] : start + t);
        const float* cs = &rope_cos_[(size_t)pos * half];
        const float* sn = &rope_sin_[(size_t)pos * half];
        float tmp[512];
        {
            float* qh = &q_[((size_t)t * NH + h) * hd];
            if (gate) {
                const float* src = &hy_qg_[((size_t)t * NH + h) * 2 * hd];
                std::memcpy(qh, src, (size_t)hd * 4);
                std::memcpy(&hy_gate_[((size_t)t * NH + h) * hd], src + hd, (size_t)hd * 4);
            }
            if (c.qk_norm) {
                MicroClock::time_point qt{}; if (g_micro.on) qt = MicroClock::now();
                rmsnorm(qh, w.q_norm.data(), hd, c.rms_norm_eps, tmp);
                if (g_micro.on) g_micro.qknorm += micro_ms(qt);
                std::memcpy(qh, tmp, (size_t)hd * 4);
            }
            {
                MicroClock::time_point rt{}; if (g_micro.on) rt = MicroClock::now();
                rope_inplace(qh, rd, cs, sn);
                if (g_micro.on) g_micro.rope += micro_ms(rt);
            }
        }
    };
    auto prep_kv = [&](int t, int h) {   // one KV head: qk-norm, RoPE, KV-cache write
        const int pos_rope = (tree_active_ && !kvs) ? (start + tree_depth_[t]) : (poss ? poss[t] : start + t);
        const int pos = poss ? poss[t] : start + t;
        KvCache& kvc = kvs ? *kvs[t] : kv_;
        const float* cs = &rope_cos_[(size_t)pos_rope * half];
        const float* sn = &rope_sin_[(size_t)pos_rope * half];
        float tmp[512];
        {
            float* kh = &k_[((size_t)t * KVH + h) * hd];
            float* vh = &v_[((size_t)t * KVH + h) * hd];
            if (c.qk_norm) {
                MicroClock::time_point qt{}; if (g_micro.on) qt = MicroClock::now();
                rmsnorm(kh, w.k_norm.data(), hd, c.rms_norm_eps, tmp);
                if (g_micro.on) g_micro.qknorm += micro_ms(qt);
                std::memcpy(kh, tmp, (size_t)hd * 4);
            }
            {
                MicroClock::time_point rt{}; if (g_micro.on) rt = MicroClock::now();
                rope_inplace(kh, rd, cs, sn);
                if (g_micro.on) g_micro.rope += micro_ms(rt);
            }
            const size_t slot = ((size_t)w.kvl * KVH + h) * kvc.max_seq + pos;
            MicroClock::time_point kt{}; if (g_micro.on) kt = MicroClock::now();
            if (i8) {
                const int nb = kvc.nb, bs = hd / nb;
                for (int b = 0; b < nb; b++) {
                    kvc.ks[slot * nb + b] = quantize_activations_i8(kh + b * bs, bs, bs, &kvc.k8[slot * hd + b * bs]);
                    kvc.vs[slot * nb + b] = quantize_activations_i8(vh + b * bs, bs, bs, &kvc.v8[slot * hd + b * bs]);
                }
            } else {
                std::memcpy(&kvc.kf[slot * hd], kh, (size_t)hd * 4);
                std::memcpy(&kvc.vf[slot * hd], vh, (size_t)hd * 4);
            }
            if (g_micro.on) g_micro.kvwrite += micro_ms(kt);
        }
    };
    auto prep_fn = [&](int t) { for (int h = 0; h < NH; h++) prep_q(t, h); for (int h = 0; h < KVH; h++) prep_kv(t, h); };
    static const int hf6 = lb::env_get("HCW_F6") ? std::atoi(lb::env_get("HCW_F6")) : 1;
    if (hf6 && pool_.size() > 1 && T <= 8) {   // F6: one task per (token, head) instead of one serial pass per token
        const int per = NH + KVH;
        pool_.run(T * per, [&](int i) { const int t = i / per, h = i % per; if (h < NH) prep_q(t, h); else prep_kv(t, h - NH); });
    } else if (T == 1) prep_fn(0); else pool_.run(T, prep_fn);
    // fase1 A4: with a context that can never reach the indexer threshold, attention_qsa is unreachable and idx.qk is dead work
    static const bool qsa_skip = !(lb::env_get("QSA_SKIP") && std::atoi(lb::env_get("QSA_SKIP")) == 0);   // default on: exact by construction
    const bool qsa_dead = qsa_skip && kv_.max_seq < (c.indexer_budget / std::max(1, c.indexer_compress_ratio) + 1) * std::max(1, c.indexer_compress_ratio);
    if (w.qsa.valid && !kvs && !qsa_dead) {
        const int inh = c.indexer_n_heads, ikvh = c.indexer_kv_heads, ihd = c.indexer_head_dim, R = c.indexer_compress_ratio;
        const int qkd = (inh + ikvh) * ihd;
        qsa_qk_.resize((size_t)T * qkd);
        qsa_iq_.resize((size_t)T * inh * ihd);
        linear(w.qsa.qk, hin, T, qsa_qk_.data(), use_res);
        QsaLayerCache& qc = qsa_kv_[w.kvl];
        auto qsa_prep = [&](int t) {
            const int pos_rope = (tree_active_ && !kvs) ? (start + tree_depth_[t]) : (start + t);
            const int pos = start + t;
            const float* cs = &rope_cos_[(size_t)pos_rope * half];
            const float* sn = &rope_sin_[(size_t)pos_rope * half];
            const float* src = &qsa_qk_[(size_t)t * qkd];
            for (int h = 0; h < inh; h++) {
                float* dst = &qsa_iq_[((size_t)t * inh + h) * ihd];
                MicroClock::time_point qt{}; if (g_micro.on) qt = MicroClock::now();
                rmsnorm(src + (size_t)h * ihd, w.qsa.q_norm.data(), ihd, c.rms_norm_eps, dst);
                if (g_micro.on) g_micro.qsa_qknorm += micro_ms(qt);
                MicroClock::time_point rt{}; if (g_micro.on) rt = MicroClock::now();
                rope_inplace(dst, rd, cs, sn);
                if (g_micro.on) g_micro.qsa_rope += micro_ms(rt);
            }
            std::memcpy(&qc.raw_k[(size_t)pos * ihd], src + (size_t)inh * ihd, (size_t)ihd * 4);
        };
        if (T == 1) qsa_prep(0); else pool_.run(T, qsa_prep);
        // Compute compressed block keys for all R-token blocks completed inside [start, start + T - 1] (zero race across threads)
        const int b0 = start / R, b1 = (start + T) / R - 1;
        if (!tree_active_ && b1 >= b0) {
            auto comp_fn = [&](int bi) {
                MicroClock::time_point ct{}; if (g_micro.on) ct = MicroClock::now();
                const int b = b0 + bi;
                const int p0 = b * R;
                float mean_k[512];
                for (int j = 0; j < ihd; j++) mean_k[j] = 0.f;
                for (int r = 0; r < R; r++) {
                    const float* rk = &qc.raw_k[(size_t)(p0 + r) * ihd];
                    for (int j = 0; j < ihd; j++) mean_k[j] += rk[j];
                }
                const float invR = 1.f / (float)R;
                for (int j = 0; j < ihd; j++) mean_k[j] *= invR;
                float* dst = &qc.comp_k[(size_t)b * ihd];
                rmsnorm(mean_k, w.qsa.k_norm.data(), ihd, c.rms_norm_eps, dst);
                rope_inplace(dst, rd, &rope_cos_[(size_t)p0 * half], &rope_sin_[(size_t)p0 * half]);
                if (g_micro.on) g_micro.qsa_comp += micro_ms(ct);
            };
            if (b1 == b0) comp_fn(0); else pool_.run(b1 - b0 + 1, comp_fn);
        }
    }
    pfp.stop();
    dg_switch(DG_AT_CORE);
    {
        PfScope pf(PF_AT_CORE);
        const int R = std::max(1, c.indexer_compress_ratio);
        const int group_budget = c.indexer_budget / R;
        if (kvs) {
            // Bit-exactness: run the single-stream attention kernel per row with that stream's KV swapped
            // in. The core only reads KV (no weights), so this costs the same KV bytes a fused kernel would.
            for (int t = 0; t < T; t++) {
                std::swap(kv_, *kvs[t]);
                attention(w.kvl, &q_[(size_t)t * qd], 1, poss[t], &att_[(size_t)t * qd]);
                std::swap(kv_, *kvs[t]);
            }
        } else if (w.qsa.valid && (start + T) >= (group_budget + 1) * R) {
            attention_qsa(w.kvl, q_.data(), qsa_iq_.data(), T, start, att_.data());
        } else if (tree_active_) {
            attention_tree(w.kvl, q_.data(), T, start, att_.data());
        } else {
            attention(w.kvl, q_.data(), T, start, att_.data());
        }
    }
    PfScope pfa(PF_AT_GATE); dg_switch(DG_AT_GATE);
    if (gate) {
        auto gate_fn = [&](int t) {
            float* a = &att_[(size_t)t * qd];
            const float* g = &hy_gate_[(size_t)t * qd];
            for (int i = 0; i < qd; i++) a[i] *= sigmoidf(g[i]);
        };
        if (T == 1) gate_fn(0); else pool_.run(T, gate_fn);
    }
    pfa.stop();
    dg_switch(DG_AT_O);
    { PfScope pf(PF_AT_O); linear(w.o, att_.data(), T, oout, use_res); }
    (void)kvd;
}

// o_ (routed experts, from moe_ffn) += sigmoid(h_ . sh_router) * shared_expert(h_)
void Transformer::hyb_shared_expert(const LayerWeights& w, int T, bool use_res) {
    DgScope dg_sh(DG_SHARED);
    const int H = cfg_.hidden_size, I = cfg_.shared_expert_inter;
    hy_sg_.resize((size_t)T * I); hy_su_.resize((size_t)T * I); hy_st_.resize((size_t)T * I); hy_sy_.resize((size_t)T * H);
    {
        const LbLinear* ws[2] = {&w.sh_gate_w, &w.sh_up};
        float* ys[2] = {hy_sg_.data(), hy_su_.data()};
        PfScope pf(PF_SH_GU);
        linear_forward_multi(ws, 2, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    { PfScope pf(PF_SH_SILU); silu_mul(hy_sg_.data(), hy_su_.data(), T * I, hy_st_.data()); }
    act_dump(2, -1, hy_st_.data(), T, I);   // shared-expert down_proj input (SiLU(gate)*up)
    { PfScope pf(PF_SH_DOWN); linear(w.sh_down, hy_st_.data(), T, hy_sy_.data(), use_res); }
    PfScope pfc(PF_SH_COMB);
    auto sh_comb_fn = [&](int t) {
        const float g = sigmoidf(dot_f16(&h_[(size_t)t * H], w.sh_router, H));
        float* o = &o_[(size_t)t * H];
        const float* y = &hy_sy_[(size_t)t * H];
        for (int i = 0; i < H; i++) o[i] += g * y[i];
    };
    if (T == 1) sh_comb_fn(0); else pool_.run(T, sh_comb_fn);
}

void Transformer::attention_qsa(int layer, const float* q, const float* iq, int T, int start, float* out) {
    const ModelConfig& c = cfg_;
    const int H = c.num_heads, KVH = c.num_kv_heads, hd = c.head_dim, group = H / KVH;
    const float scale = c.attention_scale();
    const bool i8 = kv_.mode == KvMode::Int8;
    const int inh = c.indexer_n_heads, ihd = c.indexer_head_dim, R = c.indexer_compress_ratio;
    const int group_budget = c.indexer_budget / R;
    const float inv_sqrt_ihd = 1.f / std::sqrt((float)ihd);
    const QsaLayerCache& qc = qsa_kv_[layer];
    const float* qsa_kn = nullptr;
    for (int ll = 0; ll < c.num_layers; ll++) {
        if (layers_[ll].full && layers_[ll].kvl == layer) { qsa_kn = layers_[ll].qsa.k_norm.data(); break; }
    }
    const int rd = c.rotary_dim > 0 ? c.rotary_dim : hd, half = rope_half_, b_comm = start / R;
    std::vector<std::vector<int>> anc_all;
    if (tree_active_) {
        anc_all.resize(T);
        for (int t = 0; t < T; t++) {
            anc_all[t].resize((size_t)tree_depth_[t] + 1);
            for (int cur = t; cur >= 0; cur = tree_parent_[cur]) anc_all[t][tree_depth_[cur]] = cur;
        }
    }

    // Software prefetch distance for the K/V rows.  `sel` is ascending but composed of runs of R (=4)
    // consecutive positions separated by jumps, so the hardware prefetcher restarts at every block
    // boundary; an explicit prefetch of the row QSA_PF iterations ahead hides the DRAM latency.
    static const int g_qsa_pf = [] { const char* e = lb::env_get("QSA_PF"); return e ? std::max(0, std::min(64, std::atoi(e))) : 32; }();
    // Long-context decode: split the selected positions over the pool as well (flash-decoding slices).
    // Fixed slice count, independent of the thread count, so 8T and 12T keep the same FP order.
    // OFF by default: per-slice softmax rescaling changes the summation order, and this model amplifies
    // a 1-ulp attention change to O(0.1..10) logits (~2.6x per layer), so it is not bit-exact and fails
    // the Track A gate.  Opt in with VELTRA_QSA_PS=2..64 (Track B, measured KL 0.002-0.004, top-1 99.9%).
    static const int g_qsa_ps = [] { const char* e = lb::env_get("QSA_PS"); return e ? std::max(0, std::min(64, std::atoi(e))) : 0; }();
    static const int g_qsa_ps_min = [] { const char* e = lb::env_get("QSA_PS_MIN"); return e ? std::max(0, std::atoi(e)) : 768; }();
    // QSA_HG_T: head-subgroup size for the small-T verify path (T*KVH < pool).  0 = the old per-head
    // fallback (T*H tasks, K/V read once per head = 8x).  >0 = one task per (token, KV head, subgroup
    // of HG heads): bit-exact (each head accumulated by one thread in index order), but a K/V row is
    // read once per subgroup instead of once per head, and T*KVH*ngroups tasks fill the pool.
    // Default 4: G=8 -> 2 subgroups -> 8 tasks at T=2, K/V read 2x instead of 8x (measured +5-8 % on
    // long-context decode, token-identical; HG=2/6/8 are within noise or worse).
    static const int g_qsa_hg_t = [] { const char* e = lb::env_get("QSA_HG_T"); return e ? std::max(0, std::min(16, std::atoi(e))) : 4; }();

    // Precompute selected indices per token. For T >= pool size, one task per
    // token (scoring + selection). For small T (decode / MTP verify) the
    // compressed-block scoring is split over the pool and selection is done
    // after the parallel region.
    std::vector<std::vector<int>> sel_all(T);
    std::vector<int> cg_all(T);
    std::vector<std::vector<float>> bsc_all(T);
    std::vector<std::vector<int>> bord_all(T);
    for (int t = 0; t < T; t++) {
        const int pos = tree_active_ ? (start + tree_depth_[t]) : (start + t);
        const int cg = (pos + 1) / R;
        cg_all[t] = cg;
        if (cg <= group_budget) {
            auto& sel = sel_all[t];
            sel.resize((size_t)pos + 1);
            for (int j = 0; j <= pos; j++) sel[j] = (tree_active_ && j >= start) ? (start + anc_all[t][j - start]) : j;
        } else {
            bsc_all[t].resize(cg);
            bord_all[t].resize(cg);
            for (int b = 0; b < cg; b++) bord_all[t][b] = b;
        }
    }

    auto score_blocks = [&](int t, int b0, int b1) {
        const float* iqt = iq + (size_t)t * inh * ihd;
        std::vector<float>& bsc = bsc_all[t];
        float bk_tmp[512];
        for (int b = b0; b < b1; b++) {
            const float* bk = nullptr;
            if (!tree_active_ || b < b_comm) {
                bk = &qc.comp_k[(size_t)b * ihd];
            } else {
                const int p0 = b * R;
                float mean_k[512];
                for (int j = 0; j < ihd; j++) mean_k[j] = 0.f;
                for (int r = 0; r < R; r++) {
                    const int p = p0 + r;
                    const int slot = (p < start) ? p : (start + anc_all[t][p - start]);
                    const float* rk = &qc.raw_k[(size_t)slot * ihd];
                    for (int j = 0; j < ihd; j++) mean_k[j] += rk[j];
                }
                const float invR = 1.f / (float)R;
                for (int j = 0; j < ihd; j++) mean_k[j] *= invR;
                rmsnorm(mean_k, qsa_kn, ihd, c.rms_norm_eps, bk_tmp);
                rope_inplace(bk_tmp, rd, &rope_cos_[(size_t)p0 * half], &rope_sin_[(size_t)p0 * half]);
                bk = bk_tmp;
            }
            float s = 0.f;
            for (int h = 0; h < inh; h++) {
                const float d = dot_f32_qsa(iqt + (size_t)h * ihd, bk, ihd);
                if (d > 0.f) s += d;
            }
            bsc[b] = s * inv_sqrt_ihd;
        }
    };

    auto select_token = [&](int t) {
        const int pos = tree_active_ ? (start + tree_depth_[t]) : (start + t);
        const int cg = cg_all[t];
        if (cg <= group_budget) return;
        std::vector<float>& bsc = bsc_all[t];
        std::vector<int>& bord = bord_all[t];
        std::partial_sort(bord.begin(), bord.begin() + group_budget, bord.end(),
                          [&](int a, int b) { return bsc[a] > bsc[b] || (bsc[a] == bsc[b] && a < b); });
        std::sort(bord.begin(), bord.begin() + group_budget);
        auto& sel = sel_all[t];
        const int tail0 = cg * R, ntail = pos + 1 - tail0;
        sel.clear();
        sel.reserve((size_t)group_budget * R + ntail);
        for (int i = 0; i < group_budget; i++) {
            const int p0 = bord[i] * R;
            for (int r = 0; r < R; r++) {
                const int p = p0 + r;
                sel.push_back((tree_active_ && p >= start) ? (start + anc_all[t][p - start]) : p);
            }
        }
        for (int p = tail0; p <= pos; p++) sel.push_back((tree_active_ && p >= start) ? (start + anc_all[t][p - start]) : p);
    };

    const long long at_sel_t0 = g_at_split ? at_now_ns() : 0;
    if (T >= pool_.size()) {
        pool_.run(T, [&](int t) {
            const int cg = cg_all[t];
            if (cg > group_budget) score_blocks(t, 0, cg);
            select_token(t);
        });
    } else {
        struct QsaScoreTask { int t, b0, b1; };
        std::vector<QsaScoreTask> tasks;
        constexpr int kQsaScoreChunk = 64;
        for (int t = 0; t < T; t++) {
            const int cg = cg_all[t];
            if (cg <= group_budget) continue;
            for (int b = 0; b < cg; b += kQsaScoreChunk)
                tasks.push_back({t, b, std::min(cg, b + kQsaScoreChunk)});
        }
        if (!tasks.empty())
            pool_.run((int)tasks.size(), [&](int ti) {
                const QsaScoreTask& q = tasks[ti];
                score_blocks(q.t, q.b0, q.b1);
            });
        for (int t = 0; t < T; t++) select_token(t);
    }
    if (g_at_split) g_at_ns_sel += at_now_ns() - at_sel_t0;

    static const bool v7b_qsa = !lb::env_get("V7B_QSA") || std::atoi(lb::env_get("V7B_QSA")) != 0;
    static const int v7b_qsa_hg1 = [] { const char* e = lb::env_get("QSA_HG"); return e ? std::max(1, std::min(16, std::atoi(e))) : 2; }();   // same default as QSA_HG below

    if (i8 && kv_.nb > 1 && T * KVH >= pool_.size()) {
        // GQA grouping: all G query heads of a KV head share each K/V row, so
        // the row is dequantised/read once per head-group instead of once per
        // head. The per-head arithmetic order is unchanged.
        const int G = group;
        pool_.run(T * KVH, [&](int task) {
            const int t = task / KVH, kvh = task % KVH;
            const std::vector<int>& sel = sel_all[t];
            const int nsel = (int)sel.size();
            const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
            static thread_local std::vector<float> scg;
            scg.resize((size_t)G * nsel);
            float* sc = scg.data();
            const int nb = kv_.nb;
            long long at_t = g_at_split ? at_now_ns() : 0;
            const float* qbase = q + ((size_t)t * H + kvh * G) * hd;
            for (int idx = 0; idx < nsel; idx++) {
                const int j = sel[idx];
                const int8_t* kp = &kv_.k8[(base + j) * hd];
                const float* ksc = &kv_.ks[(base + j) * nb];
                if (G <= 16) {
                    float dout[16];
                    dot_f32_i8_blocks_multi(qbase, hd, kp, ksc, hd / nb, hd, G, dout);
                    for (int h = 0; h < G; h++) sc[(size_t)h * nsel + idx] = dout[h] * scale;
                } else {
                    for (int h = 0; h < G; h++)
                        sc[(size_t)h * nsel + idx] =
                            dot_f32_i8_blocks(qbase + (size_t)h * hd, kp, ksc, hd / nb, hd) * scale;
                }
            }
            if (g_at_split) { g_at_ns_kdot += at_now_ns() - at_t; at_t = at_now_ns(); }
            for (int h = 0; h < G; h++) softmax_inplace(sc + (size_t)h * nsel, nsel);
            if (g_at_split) { g_at_ns_soft += at_now_ns() - at_t; at_t = at_now_ns(); }
            for (int h = 0; h < G; h++) {
                float* oh = out + ((size_t)t * H + kvh * G + h) * hd;
                std::fill(oh, oh + hd, 0.f);
            }
            float* ybase = out + ((size_t)t * H + kvh * G) * hd;
            for (int idx = 0; idx < nsel; idx++) {
                const int j = sel[idx];
                const int8_t* vp = &kv_.v8[(base + j) * hd];
                const float* vs = &kv_.vs[(base + j) * nb];
                if (G <= 16) {
                    float wbuf[16];
                    for (int h = 0; h < G; h++) wbuf[h] = sc[(size_t)h * nsel + idx];
                    axpy_i8_blocks_multi(ybase, hd, wbuf, vp, vs, hd / nb, hd, G);
                } else {
                    for (int h = 0; h < G; h++)
                        axpy_i8_blocks(ybase + (size_t)h * hd, sc[(size_t)h * nsel + idx], vp, vs, hd / nb, hd);
                }
            }
            if (g_at_split) g_at_ns_vacc += at_now_ns() - at_t;
        });
    } else if (i8 && kv_.nb > 1 && T == 1 && group > 1 && group <= 16 && g_qsa_ps >= 2 &&
               (int)sel_all[0].size() >= g_qsa_ps_min) {
        // Long-context single-token decode.  The head-subgroup path below keeps 8 tasks busy, but each
        // task reads every selected K/V row: with QSA_HG=2 the rows are streamed 4x per KV head
        // (~4x the DRAM traffic of the 2-task grouped path).  At long context that traffic dominates
        // (measured: at_core scales with nsel, not with compute).  Here the selected positions are
        // split into QSA_PS slices as well, so a row is read exactly once per (KV head, slice) while
        // the pool still receives KVH*QSA_PS = 12 tasks.  Each slice produces (max, sumexp, weighted V)
        // and the slices are combined with the usual flash-decoding rescaling, i.e. the exact softmax
        // up to FP summation order.  Short context (nsel < QSA_PS_MIN) keeps the bit-identical
        // head-subgroup path.
        const int G = group;
        const int nsel = (int)sel_all[0].size();
        const int nb = kv_.nb;
        const std::vector<int>& sel = sel_all[0];
        const int S = std::max(1, std::min(g_qsa_ps, std::max(1, nsel / 64)));
        const int nt = KVH * S;
        qsa_ps_acc_.assign((size_t)nt * G * hd, 0.f);
        qsa_ps_m_.assign((size_t)nt * G, -INFINITY);
        qsa_ps_e_.assign((size_t)nt * G, 0.f);
        float* pacc = qsa_ps_acc_.data();
        float* pm = qsa_ps_m_.data();
        float* pe = qsa_ps_e_.data();
        const int pf = g_qsa_pf;
        pool_.run(nt, [&](int task) {
            const int slice = task % S, kvh = task / S;
            const int i0 = (int)((long long)nsel * slice / S), i1 = (int)((long long)nsel * (slice + 1) / S);
            const int ns = i1 - i0;
            if (ns <= 0) return;
            const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
            static thread_local std::vector<float> scg;
            scg.resize((size_t)G * ns);
            float* sc = scg.data();
            const float* qbase = q + (size_t)(kvh * G) * hd;
            float dout[16];
            for (int idx = 0; idx < ns; idx++) {
                if (pf && idx + pf < ns) {
                    const int jp = sel[i0 + idx + pf];
                    const int8_t* kpn = &kv_.k8[(base + jp) * hd];
                    __builtin_prefetch(kpn, 0, 1);
                    __builtin_prefetch(kpn + 64, 0, 1);
                    __builtin_prefetch(kpn + 128, 0, 1);
                    __builtin_prefetch(kpn + 192, 0, 1);
                    __builtin_prefetch(&kv_.ks[(base + jp) * nb], 0, 1);
                }
                const int j = sel[i0 + idx];
                const int8_t* kp = &kv_.k8[(base + j) * hd];
                const float* ksc = &kv_.ks[(base + j) * nb];
                dot_f32_i8_blocks_multi(qbase, hd, kp, ksc, hd / nb, hd, G, dout);
                for (int h = 0; h < G; h++) sc[(size_t)h * ns + idx] = dout[h] * scale;
            }
            for (int h = 0; h < G; h++) {
                float* s = sc + (size_t)h * ns;
                float m = s[0];
                for (int i = 1; i < ns; i++) m = std::max(m, s[i]);
                float e = 0.f;
                for (int i = 0; i < ns; i++) { s[i] = std::exp(s[i] - m); e += s[i]; }
                pm[(size_t)task * G + h] = m;
                pe[(size_t)task * G + h] = e;
                const float inv = 1.f / e;
                for (int i = 0; i < ns; i++) s[i] *= inv;
            }
            float* acc = &pacc[(size_t)task * G * hd];
            float wbuf[16];
            for (int idx = 0; idx < ns; idx++) {
                if (pf && idx + pf < ns) {
                    const int jp = sel[i0 + idx + pf];
                    const int8_t* vpn = &kv_.v8[(base + jp) * hd];
                    __builtin_prefetch(vpn, 0, 1);
                    __builtin_prefetch(vpn + 64, 0, 1);
                    __builtin_prefetch(vpn + 128, 0, 1);
                    __builtin_prefetch(vpn + 192, 0, 1);
                    __builtin_prefetch(&kv_.vs[(base + jp) * nb], 0, 1);
                }
                const int j = sel[i0 + idx];
                const int8_t* vp = &kv_.v8[(base + j) * hd];
                const float* vs = &kv_.vs[(base + j) * nb];
                for (int h = 0; h < G; h++) wbuf[h] = sc[(size_t)h * ns + idx];
                axpy_i8_blocks_multi(acc, hd, wbuf, vp, vs, hd / nb, hd, G);
            }
        });
        pool_.run(KVH * G, [&](int hh) {
            const int kvh = hh / G, h = hh % G;
            float M = -INFINITY;
            for (int s = 0; s < S; s++) M = std::max(M, pm[(size_t)(kvh * S + s) * G + h]);
            float den = 0.f;
            for (int s = 0; s < S; s++)
                den += pe[(size_t)(kvh * S + s) * G + h] * std::exp(pm[(size_t)(kvh * S + s) * G + h] - M);
            const float inv = 1.f / den;
            float* oh = out + (size_t)(kvh * G + h) * hd;
            std::fill(oh, oh + hd, 0.f);
            for (int s = 0; s < S; s++) {
                const size_t p = (size_t)(kvh * S + s) * G + h;
                const float w = pe[p] * std::exp(pm[p] - M) * inv;
                const float* a = &pacc[(size_t)(kvh * S + s) * G * hd + (size_t)h * hd];
                for (int i = 0; i < hd; i++) oh[i] += w * a[i];
            }
        });
    } else if (v7b_qsa && i8 && hd == 256 && kv_.nb == 16 && group > 1 && group <= 16 && cpu_has_f16c_fma() &&
               (T == 1 ? v7b_qsa_hg1 <= 4 : (T * KVH < pool_.size() && g_qsa_hg_t > 0 && g_qsa_hg_t <= 4))) {
        // v7b (VELTRA_V7B_QSA=0 restores the two branches below): same tasks as those branches (one per (token, KV head, head subgroup);
        // subgroup = QSA_HG at T == 1, QSA_HG_T at T > 1), but each task runs the register-blocked kernel of ops.cpp over the selected rows.
        // Per head the arithmetic is unchanged: same dot, * scale, softmax_inplace over the selection, V accumulated in selection order.
        const int G = group;
        const int HG = std::min(G, T == 1 ? v7b_qsa_hg1 : g_qsa_hg_t);
        const int ngroups = (G + HG - 1) / HG;
        pool_.run(T * KVH * ngroups, [&](int task) {
            const int t = task / (KVH * ngroups), rr = task % (KVH * ngroups);
            const int kvh = rr / ngroups, h0 = (rr % ngroups) * HG, gh = std::min(HG, G - h0);
            const std::vector<int>& sel = sel_all[t];
            const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
            const size_t head = (size_t)t * H + (size_t)kvh * G + h0;
            static thread_local std::vector<float> scr;
            attn_v7b_hd256(gh, q + head * 256, &kv_.k8[base * 256], &kv_.ks[base * 16], &kv_.v8[base * 256], &kv_.vs[base * 16], (int)sel.size(), scale,
                           out + head * 256, scr, sel.data());
        });
    } else if (i8 && kv_.nb > 1 && T == 1 && group <= 16 && group > 1) {
        // Single-token decode.  The plain GQA-grouped path uses only KVH (2) tasks
        // (pool starved); the per-head path uses 16 tasks but reads each K/V row 8x
        // (once per head).  Middle ground: one task per (KV head, head-subgroup of
        // QSA_HG heads).  Each K/V row is read once per subgroup, and every output
        // head is accumulated by exactly one thread over the full index range in
        // order -> bit-identical to the per-head path.  QSA_HG=4 -> 4 tasks (2x
        // redundant K/V, ~half the DRAM traffic of per-head) while still spreading
        // the work; QSA_HG=2 -> 8 tasks (4x); QSA_HG=8 -> the 2-task grouped path.
        static const int g_qsa_hg = [] { const char* e = lb::env_get("QSA_HG"); return e ? std::max(1, std::min(16, std::atoi(e))) : 2; }();
        const int G = group;
        const int HG = std::min(G, g_qsa_hg);
        const int ngroups = (G + HG - 1) / HG;
        const int nsel = (int)sel_all[0].size();
        const int nb = kv_.nb;
        const std::vector<int>& sel = sel_all[0];
        pool_.run(KVH * ngroups, [&](int task) {
            const int kvh = task / ngroups, gi = task % ngroups;
            const int h0 = gi * HG, gh = std::min(HG, G - h0);
            const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
            static thread_local std::vector<float> scg;
            scg.resize((size_t)gh * nsel);
            float* sc = scg.data();
            const float* qbase = q + (size_t)(kvh * G + h0) * hd;
            float dout[16];
            const int pf = g_qsa_pf;
            for (int idx = 0; idx < nsel; idx++) {
                if (pf && idx + pf < nsel) {
                    const int jp = sel[idx + pf];
                    const int8_t* kpn = &kv_.k8[(base + jp) * hd];
                    __builtin_prefetch(kpn, 0, 1);
                    __builtin_prefetch(kpn + 64, 0, 1);
                    __builtin_prefetch(kpn + 128, 0, 1);
                    __builtin_prefetch(kpn + 192, 0, 1);
                    __builtin_prefetch(&kv_.ks[(base + jp) * nb], 0, 1);
                }
                const int j = sel[idx];
                const int8_t* kp = &kv_.k8[(base + j) * hd];
                const float* ksc = &kv_.ks[(base + j) * nb];
                dot_f32_i8_blocks_multi(qbase, hd, kp, ksc, hd / nb, hd, gh, dout);
                for (int h = 0; h < gh; h++) sc[(size_t)h * nsel + idx] = dout[h] * scale;
            }
            for (int h = 0; h < gh; h++) softmax_inplace(sc + (size_t)h * nsel, nsel);
            for (int h = 0; h < gh; h++) {
                float* oh = out + (size_t)(kvh * G + h0 + h) * hd;
                std::fill(oh, oh + hd, 0.f);
            }
            float* ybase = out + (size_t)(kvh * G + h0) * hd;
            float wbuf[16];
            for (int idx = 0; idx < nsel; idx++) {
                if (pf && idx + pf < nsel) {
                    const int jp = sel[idx + pf];
                    const int8_t* vpn = &kv_.v8[(base + jp) * hd];
                    __builtin_prefetch(vpn, 0, 1);
                    __builtin_prefetch(vpn + 64, 0, 1);
                    __builtin_prefetch(vpn + 128, 0, 1);
                    __builtin_prefetch(vpn + 192, 0, 1);
                    __builtin_prefetch(&kv_.vs[(base + jp) * nb], 0, 1);
                }
                const int j = sel[idx];
                const int8_t* vp = &kv_.v8[(base + j) * hd];
                const float* vs = &kv_.vs[(base + j) * nb];
                for (int h = 0; h < gh; h++) wbuf[h] = sc[(size_t)h * nsel + idx];
                axpy_i8_blocks_multi(ybase, hd, wbuf, vp, vs, hd / nb, hd, gh);
            }
        });
    } else if (i8 && kv_.nb > 1 && T > 1 && T * KVH < pool_.size() && group <= 16 && group > 1 && g_qsa_hg_t > 0) {
        // Small-T verify (T*KVH < pool): the per-head fallback below gives T*H tasks but reads every
        // selected K/V row once per HEAD (8x per KV head).  At long context at_core is bandwidth-bound
        // on that redundancy.  Head-subgroup across tokens: one task per (token, KV head, subgroup of
        // HG heads).  Bit-exact: each output head is accumulated by one thread over the full index
        // range in order and heads are independent (identical to the per-head path / T=1 QSA_HG path).
        const int G = group;
        const int HG = std::min(G, g_qsa_hg_t);
        const int ngroups = (G + HG - 1) / HG;
        const int ntg = T * KVH * ngroups;
        const int pf = g_qsa_pf;
        pool_.run(ntg, [&](int task) {
            const int t = task / (KVH * ngroups), rr = task % (KVH * ngroups);
            const int kvh = rr / ngroups, gi = rr % ngroups;
            const int h0 = gi * HG, gh = std::min(HG, G - h0);
            const std::vector<int>& sel = sel_all[t];
            const int nsel = (int)sel.size();
            const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
            static thread_local std::vector<float> scg;
            scg.resize((size_t)gh * nsel);
            float* sc = scg.data();
            const int nb = kv_.nb;
            const float* qbase = q + ((size_t)t * H + kvh * G + h0) * hd;
            float dout[16];
            for (int idx = 0; idx < nsel; idx++) {
                if (pf && idx + pf < nsel) {
                    const int jp = sel[idx + pf];
                    const int8_t* kpn = &kv_.k8[(base + jp) * hd];
                    __builtin_prefetch(kpn, 0, 1);
                    __builtin_prefetch(kpn + 64, 0, 1);
                    __builtin_prefetch(kpn + 128, 0, 1);
                    __builtin_prefetch(kpn + 192, 0, 1);
                    __builtin_prefetch(&kv_.ks[(base + jp) * nb], 0, 1);
                }
                const int j = sel[idx];
                const int8_t* kp = &kv_.k8[(base + j) * hd];
                const float* ksc = &kv_.ks[(base + j) * nb];
                dot_f32_i8_blocks_multi(qbase, hd, kp, ksc, hd / nb, hd, gh, dout);
                for (int h = 0; h < gh; h++) sc[(size_t)h * nsel + idx] = dout[h] * scale;
            }
            for (int h = 0; h < gh; h++) softmax_inplace(sc + (size_t)h * nsel, nsel);
            for (int h = 0; h < gh; h++) {
                float* oh = out + ((size_t)t * H + kvh * G + h0 + h) * hd;
                std::fill(oh, oh + hd, 0.f);
            }
            float* ybase = out + ((size_t)t * H + kvh * G + h0) * hd;
            float wbuf[16];
            for (int idx = 0; idx < nsel; idx++) {
                if (pf && idx + pf < nsel) {
                    const int jp = sel[idx + pf];
                    const int8_t* vpn = &kv_.v8[(base + jp) * hd];
                    __builtin_prefetch(vpn, 0, 1);
                    __builtin_prefetch(vpn + 64, 0, 1);
                    __builtin_prefetch(vpn + 128, 0, 1);
                    __builtin_prefetch(vpn + 192, 0, 1);
                    __builtin_prefetch(&kv_.vs[(base + jp) * nb], 0, 1);
                }
                const int j = sel[idx];
                const int8_t* vp = &kv_.v8[(base + j) * hd];
                const float* vs = &kv_.vs[(base + j) * nb];
                for (int h = 0; h < gh; h++) wbuf[h] = sc[(size_t)h * nsel + idx];
                axpy_i8_blocks_multi(ybase, hd, wbuf, vp, vs, hd / nb, hd, gh);
            }
        });
    } else {
    pool_.run(T * H, [&](int task) {
        const int t = task / H, h = task % H, kvh = h / group;
        const std::vector<int>& sel = sel_all[t];
        const int nsel = (int)sel.size();
        const float* qh = q + ((size_t)t * H + h) * hd;
        const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
        static thread_local std::vector<float> sc;
        sc.resize(nsel);
        for (int idx = 0; idx < nsel; idx++) {
            const int j = sel[idx];
            if (i8) {
                const int nb = kv_.nb;
                sc[idx] = (nb == 1 ? dot_f32_i8(qh, &kv_.k8[(base + j) * hd], hd) * kv_.ks[base + j]
                                   : dot_f32_i8_blocks(qh, &kv_.k8[(base + j) * hd], &kv_.ks[(base + j) * nb], hd / nb, hd)) * scale;
            } else {
                sc[idx] = dot_f32_row(qh, &kv_.kf[(base + j) * hd], hd) * scale;
            }
        }
        softmax_inplace(sc.data(), nsel);
        float* oh = out + ((size_t)t * H + h) * hd;
        std::fill(oh, oh + hd, 0.f);
        for (int idx = 0; idx < nsel; idx++) {
            const int j = sel[idx];
            const float p = sc[idx];
            if (i8) {
                const int nb = kv_.nb;
                if (nb == 1) {
                    const float ps = p * kv_.vs[base + j];
                    const int8_t* vp = &kv_.v8[(base + j) * hd];
                    for (int i = 0; i < hd; i++) oh[i] += ps * (float)vp[i];
                } else {
                    axpy_i8_blocks(oh, p, &kv_.v8[(base + j) * hd], &kv_.vs[(base + j) * nb], hd / nb, hd);
                }
            } else {
                const float* vp = &kv_.vf[(base + j) * hd];
                for (int i = 0; i < hd; i++) oh[i] += p * vp[i];
            }
        }
    });
    }
    // Diagnostic (env QSA_DBG=<file>): append [layer, start, nsel, S, out[H*hd]] per call so two kernels
    // can be compared on the same prompt.  Default off; one static env lookup per call.
    static const char* g_qsa_dbg_path = lb::env_get("QSA_DBG");
    if (g_qsa_dbg_path) {
        const int nsel_dbg = (int)sel_all[0].size();
        const int S_dbg = (g_qsa_ps >= 2 && nsel_dbg >= g_qsa_ps_min)
                              ? std::max(1, std::min(g_qsa_ps, std::max(1, nsel_dbg / 64))) : 0;
        if (std::FILE* f = std::fopen(g_qsa_dbg_path, "ab")) {
            const int hdr[4] = {layer, start, nsel_dbg, S_dbg};
            std::fwrite(hdr, sizeof(int), 4, f);
            std::fwrite(out, sizeof(float), (size_t)H * hd, f);
            std::fclose(f);
        }
    }
}

// ------------------------------------------------------------------------------------------------- prefix-cache snapshots
namespace {
// rows [0, n) of every (layer, head) block: full-stride array (stride `full` rows) <-> compact array (stride `n` rows); a row is `w` elements
template <class T> void kv_save(const T* full_arr, T* compact, size_t blocks, size_t full, size_t n, size_t w) {
    for (size_t b = 0; b < blocks; b++) std::memcpy(compact + b * n * w, full_arr + b * full * w, n * w * sizeof(T));
}
template <class T> void kv_load(T* full_arr, const T* compact, size_t blocks, size_t full, size_t n, size_t w) {
    for (size_t b = 0; b < blocks; b++) std::memcpy(full_arr + b * full * w, compact + b * n * w, n * w * sizeof(T));
}
}  // namespace

bool Transformer::hyb_snapshot_save(HybSnapshot* s, int pos) {
    if (!hybrid_ || pos <= 0 || pos > kv_.max_seq) return false;
    if (dn_pending_) hyb_commit(dn_pend_T_);   // the whole pending chain is kept: just the buffer swap
    if (dn_pos_ != pos) return false;
    const ModelConfig& c = cfg_;
    s->pos = pos; s->mode = kv_.mode; s->kv_layers = kv_.layers; s->kv_heads = kv_.kv_heads; s->head_dim = kv_.head_dim; s->nb = kv_.nb; s->max_seq = kv_.max_seq;
    s->dn_f16 = dn_f16_;
    s->S.clear(); s->S16.clear();
    if (dn_f16_) s->S16.assign(c.num_layers, AlignedVec<uint16_t>());
    else s->S.assign(c.num_layers, AlignedVec<float>());
    s->conv.assign(c.num_layers, AlignedVec<float>());
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        const DnLayerState& st = dn_[l];
        if (dn_f16_) s->S16[l] = st.S16[st.cur];
        else s->S[l] = st.S[st.cur];
        s->conv[l] = st.conv[st.cur];
    }
    s->ple_tok.assign(c.num_layers, {});
    s->ple_conv.assign(c.num_layers, {});
    for (int l = 0; l < c.num_layers; l++) {
        if (!layers_[l].ple.valid) continue;
        s->ple_tok[l] = ple_st_[l].ctx_tok[ple_st_[l].cur];
        s->ple_conv[l] = ple_st_[l].conv[ple_st_[l].cur];
    }
    s->qsa_ihd = c.has_qsa() ? c.indexer_head_dim : 0;
    s->qsa_raw_k.clear(); s->qsa_comp_k.clear();
    if (c.has_qsa() && !qsa_kv_.empty()) {
        const int R = std::max(1, c.indexer_compress_ratio), ng = pos / R, ihd = c.indexer_head_dim;
        s->qsa_raw_k.resize(qsa_kv_.size()); s->qsa_comp_k.resize(qsa_kv_.size());
        for (size_t l = 0; l < qsa_kv_.size(); l++) {
            s->qsa_raw_k[l].assign(qsa_kv_[l].raw_k.begin(), qsa_kv_[l].raw_k.begin() + (size_t)pos * ihd);
            s->qsa_comp_k[l].assign(qsa_kv_[l].comp_k.begin(), qsa_kv_[l].comp_k.begin() + (size_t)ng * ihd);
        }
    }
    const size_t blocks = (size_t)kv_.layers * kv_.kv_heads, P = (size_t)pos, hd = (size_t)kv_.head_dim, ms = (size_t)kv_.max_seq, nb = (size_t)kv_.nb;
    if (kv_.mode == KvMode::Int8) {
        s->k8.resize(blocks * P * hd); s->v8.resize(blocks * P * hd); s->ks.resize(blocks * P * nb); s->vs.resize(blocks * P * nb);
        kv_save(kv_.k8.data(), s->k8.data(), blocks, ms, P, hd);
        kv_save(kv_.v8.data(), s->v8.data(), blocks, ms, P, hd);
        kv_save(kv_.ks.data(), s->ks.data(), blocks, ms, P, nb);
        kv_save(kv_.vs.data(), s->vs.data(), blocks, ms, P, nb);
    } else {
        s->kf.resize(blocks * P * hd); s->vf.resize(blocks * P * hd);
        kv_save(kv_.kf.data(), s->kf.data(), blocks, ms, P, hd);
        kv_save(kv_.vf.data(), s->vf.data(), blocks, ms, P, hd);
    }
    return true;
}

bool Transformer::hyb_snapshot_restore(const HybSnapshot& s) {
    if (!hybrid_ || s.pos <= 0 || s.pos > kv_.max_seq) return false;
    if (s.mode != kv_.mode || s.kv_layers != kv_.layers || s.kv_heads != kv_.kv_heads || s.head_dim != kv_.head_dim || s.nb != kv_.nb || s.max_seq != kv_.max_seq) return false;
    if (s.dn_f16 != dn_f16_) return false;
    const ModelConfig& c = cfg_;
    if (dn_f16_ ? ((int)s.S16.size() != c.num_layers) : ((int)s.S.size() != c.num_layers)) return false;
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        DnLayerState& st = dn_[l];
        if (dn_f16_ ? (s.S16[l].size() != st.S16[st.cur].size()) : (s.S[l].size() != st.S[st.cur].size())) return false;
        if (s.conv[l].size() != st.conv[st.cur].size()) return false;
    }
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        DnLayerState& st = dn_[l];
        st.lazy_n = 0;
        if (dn_f16_) std::memcpy(st.S16[st.cur].data(), s.S16[l].data(), s.S16[l].size() * 2);
        else std::memcpy(st.S[st.cur].data(), s.S[l].data(), s.S[l].size() * 4);
        std::memcpy(st.conv[st.cur].data(), s.conv[l].data(), s.conv[l].size() * 4);
    }
    if ((int)s.ple_tok.size() == c.num_layers) {
        for (int l = 0; l < c.num_layers; l++) {
            if (!layers_[l].ple.valid || s.ple_tok[l].size() != ple_st_[l].ctx_tok[ple_st_[l].cur].size()) continue;
            ple_st_[l].ctx_tok[ple_st_[l].cur] = s.ple_tok[l];
            std::memcpy(ple_st_[l].conv[ple_st_[l].cur].data(), s.ple_conv[l].data(), s.ple_conv[l].size() * 4);
        }
    }
    if (c.has_qsa() && s.qsa_ihd == c.indexer_head_dim && s.qsa_raw_k.size() == qsa_kv_.size()) {
        for (size_t l = 0; l < qsa_kv_.size(); l++) {
            std::memcpy(qsa_kv_[l].raw_k.data(), s.qsa_raw_k[l].data(), s.qsa_raw_k[l].size() * 4);
            std::memcpy(qsa_kv_[l].comp_k.data(), s.qsa_comp_k[l].data(), s.qsa_comp_k[l].size() * 4);
        }
    }
    const size_t blocks = (size_t)kv_.layers * kv_.kv_heads, P = (size_t)s.pos, hd = (size_t)kv_.head_dim, ms = (size_t)kv_.max_seq, nb = (size_t)kv_.nb;
    if (kv_.mode == KvMode::Int8) {
        kv_load(kv_.k8.data(), s.k8.data(), blocks, ms, P, hd);
        kv_load(kv_.v8.data(), s.v8.data(), blocks, ms, P, hd);
        kv_load(kv_.ks.data(), s.ks.data(), blocks, ms, P, nb);
        kv_load(kv_.vs.data(), s.vs.data(), blocks, ms, P, nb);
    } else {
        kv_load(kv_.kf.data(), s.kf.data(), blocks, ms, P, hd);
        kv_load(kv_.vf.data(), s.vf.data(), blocks, ms, P, hd);
    }
    dn_pos_ = s.pos; dn_pending_ = false;
    kv_.len = s.pos;
    return true;
}

}  // namespace lb
