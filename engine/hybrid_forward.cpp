// Hybrid layer support of the Transformer (Qwen3.5 / Qwen3.6: Gated DeltaNet + gated full attention + shared expert), docs/qwen36_lbt_contract.md.
// Everything here is only reached when the model meta has `layer_types` (ModelConfig::hybrid()); the classic path in transformer.cpp is untouched.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "binary_gemv.h"
#include "cpu_topology.h"
#include "deltanet.h"
#include "lb_common.h"
#include "ops.h"
#include "pfprof.h"
#include "dgprof.h"
#include "transformer.h"

namespace lb {

using MicroClock = std::chrono::steady_clock;
static inline double micro_ms(MicroClock::time_point t) {
    return std::chrono::duration<double, std::milli>(MicroClock::now() - t).count();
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
static void hc_mix4_chunk_avx2(const float* hn, const float* up, int H, int j0, int j1, float invC, float* mo) {
    const __m256 vc = _mm256_set1_ps(invC);
    const float *h0 = hn, *h1 = hn + H, *h2 = hn + 2 * H, *h3 = hn + 3 * H;
    const float *u0 = up, *u1 = up + H, *u2 = up + 2 * H, *u3 = up + 3 * H;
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
    if (nt > 1) {
        pool->run(nt, [&](int k) {
            const int i0 = (int)((long long)n * k / nt);
            const int i1 = (int)((long long)n * (k + 1) / nt);
            for (int i = i0; i < i1; i++) fn(i);
        });
    } else {
        for (int i = 0; i < n; i++) fn(i);
    }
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
        pool_.run(n_dn * VH, [&](int ti) {
            const int l = dn_l[ti / VH], h = ti % VH;
            DnLayerState& st = dn_[l];
            const int a = st.cur, bnew = st.cur ^ 1;
            const size_t off = (size_t)h * dk * dv;
            const int kh = h / grp;
            if (dn_f16_) {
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

void Transformer::hyb_begin(int start, int T, const ForwardOpts& o) {
    if (o.draft) fail("draft (layer-skip) passes are not supported on hybrid DeltaNet models");
    const ModelConfig& c = cfg_;
    if (start == 0) {   // new sequence: zero state
        for (int l = 0; l < c.num_layers; l++) {
            if (!layers_[l].full) {
                DnLayerState& st = dn_[l];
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

void Transformer::hyb_hc_pre(const LayerWeights::HcWeights& hc, const float* hyper, int T, bool use_res, float* mixed_out, float* inj_out) {
    const int C = cfg_.hc_count, H = cfg_.hidden_size, CH = C * H, R = cfg_.hc_lowrank;
    hc_norm_buf_.resize((size_t)T * CH);
    hc_d_buf_.resize((size_t)T * R);
    hc_u_buf_.resize((size_t)T * CH);
    grouped_rmsnorm(hyper, hc.norm.data(), T, C, H, cfg_.rms_norm_eps, hc_norm_buf_.data(), &pool_);
    MicroClock::time_point mt0{};
    if (g_micro.on) mt0 = MicroClock::now();
    linear(hc.down, hc_norm_buf_.data(), T, hc_d_buf_.data(), use_res);
    if (g_micro.on) { g_micro.hc_down += micro_ms(mt0); mt0 = MicroClock::now(); }
    const float invC = 1.f / (float)C;
    const size_t tr = (size_t)T * R;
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
    if (g_micro.on) { g_micro.hc_silu += micro_ms(mt0); mt0 = MicroClock::now(); }
    linear(hc.up, hc_d_buf_.data(), T, hc_u_buf_.data(), use_res);
    if (g_micro.on) { g_micro.hc_up += micro_ms(mt0); mt0 = MicroClock::now(); }
    const bool has_inj = (inj_out && hc.inject);
    if (C == 4) {
        // Coarse-grained parallel mix: one task per ~T/poolsize tokens.  The old
        // 4-chunks-per-token split created up to T*4 pool tasks whose dispatch
        // overhead dominated the sigmoid work for small T.
        const int nt_mix = (pool_.size() > 1 && T > 1)
                               ? std::min((int)pool_.size(), T) : 1;
        const int n_inj = has_inj ? T * C : 0;
        const int ntasks = nt_mix + n_inj;
        auto mix_task = [&](int ti) {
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
        if (pool_.size() > 1 && ntasks >= 4) pool_.run(ntasks, mix_task);
        else for (int ti = 0; ti < ntasks; ti++) mix_task(ti);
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
    if (pool_.size() > 1 && T * C >= 8) pool_.run(T * C, fn);
    else for (int i = 0; i < T * C; i++) fn(i);
}

void Transformer::hyb_ple(int l, const int* tokens, int T, bool use_res) {
    const ModelConfig& c = cfg_;
    const auto& pl = layers_[l].ple;
    PleLayerState& ps = ple_st_[l];
    const int H = c.hidden_size, C = c.hc_count, CH = C * H;
    const int ctx_len = std::max(1, pl.ngram_size - 1);
    const int eos_id = c.ple_eos_token_id >= 0 ? c.ple_eos_token_id : (c.eos_token_ids.empty() ? 0 : c.eos_token_ids[0]);
    const int nh = pl.ngram_heads, hd = pl.head_dim, ed = nh * hd;
    const int a = ps.cur, bnew = ps.cur ^ 1;

    // 1. Token context history & EOS-aware N-gram hashing -> emb [T][ed]
    std::vector<int> hist(ctx_len + T);
    for (int i = 0; i < ctx_len; i++) hist[i] = ps.ctx_tok[a][i];
    for (int t = 0; t < T; t++) hist[ctx_len + t] = tokens[t];
    if (dn_logged_) ps.ltok.assign(tokens, tokens + T);
    for (int i = 0; i < ctx_len; i++) ps.ctx_tok[bnew][i] = hist[T + i];

    ple_emb_buf_.resize((size_t)T * ed);
    const bool emb_i8 = pl.emb->dtype == DT_I8;
    const bool emb_sc_f32 = pl.emb_scale && pl.emb_scale->dtype == DT_F32;
    for (int t = 0; t < T; t++) {
        const int idx = ctx_len + t;
        int sh_tok[8];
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
    grouped_rmsnorm(hyper_x_.data(), pl.norm_query.data(), T, C, H, c.rms_norm_eps, ple_q_.data(), &pool_);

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
    if (dn_logged_) std::memcpy(ps.lconv.data(), ple_gvn_.data(), (size_t)T * CH * 4);

    // 4. Causal dilated depthwise conv1d (kernel=conv_k, dilation=dilation, SiLU activation)
    const int SL = pl.state_len, K = pl.conv_k, D = pl.dilation;
    const float* cold = ps.conv[a].data();
    float* cnew = ps.conv[bnew].data();
    for (int j = 0; j < SL; j++) {
        const int src = T + j;
        const float* sp = src < SL ? &cold[(size_t)src * CH] : &ple_gvn_[(size_t)(src - SL) * CH];
        std::memcpy(&cnew[(size_t)j * CH], sp, (size_t)CH * 4);
    }
    pool_.run((CH + 255) / 256, [&](int bi) {
        const int c0 = bi * 256, c1 = std::min(CH, c0 + 256);
        for (int t = 0; t < T; t++) {
            for (int ch = c0; ch < c1; ch++) {
                float acc = 0.f;
                for (int k = 0; k < K; k++) {
                    const int s_rel = t - (K - 1 - k) * D;
                    const float xval = s_rel >= 0 ? ple_gvn_[(size_t)s_rel * CH + ch] : cold[(size_t)(SL + s_rel) * CH + ch];
                    acc += pl.conv_t[(size_t)k * CH + ch] * xval;
                }
                ple_conv_out_[(size_t)t * CH + ch] = acc * sigmoidf(acc);
            }
        }
    });

    // 5. Add residual gv + conv_out to hyper_x_
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_f16c_fma()) vec_add2_avx2(hyper_x_.data(), ple_gv_.data(), ple_conv_out_.data(), (size_t)T * CH);
    else
#endif
    for (size_t i = 0; i < (size_t)T * CH; i++) hyper_x_[i] += ple_gv_[i] + ple_conv_out_[i];
}

void Transformer::hyb_deltanet(int l, int T, bool use_res) {
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
    DnLayerState& st = dn_[l];
    const int H = c.hidden_size, KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, Kc = c.lin_conv, Km1 = Kc - 1;
    const int kd = KH * dk, vd = VH * dv, Cc = 2 * kd + vd;
    const bool logged = dn_logged_;
    hy_qkv_.resize((size_t)T * Cc); hy_z_.resize((size_t)T * vd); hy_ab_.resize((size_t)T * VH); hy_a_.resize((size_t)T * VH);
    hy_qn_.resize((size_t)T * kd); hy_y_.resize((size_t)T * vd);
    if (!logged) { hy_kn_.resize((size_t)T * kd); hy_delta_.resize((size_t)T * vd); }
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
    float* kn = logged ? st.lk.data() : hy_kn_.data();
    float* dl = logged ? st.ld.data() : hy_delta_.data();
    const float* cold = st.conv[st.cur].data();
    float* cnew = st.conv[st.cur ^ 1].data();
    const float* cw = w.dn_conv_t.data();
    bool use_fused = false;
#if defined(__x86_64__) || defined(_M_X64)
    use_fused = (isa_ == Isa::Avx2 || isa_ == Isa::Avx512) && Km1 == 3 && (dk % 8) == 0 && (dv % 8) == 0 && dk <= kConvBlock && dv <= kConvBlock;
#endif
    if (use_fused) {
#if defined(__x86_64__) || defined(_M_X64)
        dg_switch(DG_DN_GATES);
        const float qscale = 1.f / std::sqrt((float)dk);
        float* lx = logged ? st.lx.data() : nullptr;
        pool_.run(VH + KH, [&](int ti) {
            if (ti < VH) {
                const int h = ti;
                const uint16_t* wa = w.dn_a + (size_t)h * H;
                const uint16_t* wb = w.dn_b + (size_t)h * H;
                const float ah_log = w.dn_A[h], dt_b = w.dn_dt[h];
                int t = 0;
                for (; t + 4 <= T; t += 4) {
                    float a4[4], b4[4];
                    dot_f16_x4(&h_[(size_t)t * H], (size_t)H, wa, H, a4);
                    dot_f16_x4(&h_[(size_t)t * H], (size_t)H, wb, H, b4);
                    for (int k = 0; k < 4; k++) {
                        const float av = std::exp(ah_log * softplusf(a4[k] + dt_b));
                        hy_a_[(size_t)(t + k) * VH + h] = av;
                        hy_ab_[(size_t)(t + k) * VH + h] = sigmoidf(b4[k]);
                        if (logged) st.la[(size_t)(t + k) * VH + h] = av;
                    }
                }
                for (; t < T; t++) {
                    const float* x = &h_[(size_t)t * H];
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
#endif
    } else {
        // gates: decay a = exp(g), g = -exp(A_log) * softplus(a_in + dt_bias); beta = sigmoid(b_in)
        dg_switch(DG_DN_GATES);
        pool_.run(T * VH, [&](int ti) {
            const int t = ti / VH, h = ti % VH;
            const float* x = &h_[(size_t)t * H];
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
    {
        const int grp = VH / KH;
        const bool nt_state = dn_nt_;   // non-temporal stores of the new state (enabled only when total state > 75% L3)
        static const bool dn_cols = (!lb::env_get("DN_COLS") || std::atoi(lb::env_get("DN_COLS")) != 0);
        if (dn_cols && !logged && T >= 16 && dn_cols_ok(dv) && dv <= 512 && VH <= 64 && VH * (dv / 32) <= 256) {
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
    dg_switch(DG_DN_OUT);
    linear(w.dn_out, hy_y_.data(), T, o_.data(), use_res);
}

void Transformer::hyb_attention(int l, int T, int start, bool use_res) {
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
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
        linear_forward_multi(ws, 3, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    PfScope pfp(PF_AT_PREP); dg_switch(DG_AT_PREP);
    auto prep_fn = [&](int t) {   // per token: split [q | gate], qk-norm, partial RoPE, KV write
        const int pos = start + t;
        const float* cs = &rope_cos_[(size_t)pos * half];
        const float* sn = &rope_sin_[(size_t)pos * half];
        float tmp[512];
        for (int h = 0; h < NH; h++) {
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
        for (int h = 0; h < KVH; h++) {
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
            const size_t slot = ((size_t)w.kvl * KVH + h) * kv_.max_seq + pos;
            MicroClock::time_point kt{}; if (g_micro.on) kt = MicroClock::now();
            if (i8) {
                const int nb = kv_.nb, bs = hd / nb;
                for (int b = 0; b < nb; b++) {
                    kv_.ks[slot * nb + b] = quantize_activations_i8(kh + b * bs, bs, bs, &kv_.k8[slot * hd + b * bs]);
                    kv_.vs[slot * nb + b] = quantize_activations_i8(vh + b * bs, bs, bs, &kv_.v8[slot * hd + b * bs]);
                }
            } else {
                std::memcpy(&kv_.kf[slot * hd], kh, (size_t)hd * 4);
                std::memcpy(&kv_.vf[slot * hd], vh, (size_t)hd * 4);
            }
            if (g_micro.on) g_micro.kvwrite += micro_ms(kt);
        }
    };
    if (T == 1) prep_fn(0); else pool_.run(T, prep_fn);
    if (w.qsa.valid) {
        const int inh = c.indexer_n_heads, ikvh = c.indexer_kv_heads, ihd = c.indexer_head_dim, R = c.indexer_compress_ratio;
        const int qkd = (inh + ikvh) * ihd;
        qsa_qk_.resize((size_t)T * qkd);
        qsa_iq_.resize((size_t)T * inh * ihd);
        linear(w.qsa.qk, h_.data(), T, qsa_qk_.data(), use_res);
        QsaLayerCache& qc = qsa_kv_[w.kvl];
        auto qsa_prep = [&](int t) {
            const int pos = start + t;
            const float* cs = &rope_cos_[(size_t)pos * half];
            const float* sn = &rope_sin_[(size_t)pos * half];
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
        if (b1 >= b0) {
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
        if (w.qsa.valid && (start + T) >= (group_budget + 1) * R) {
            attention_qsa(w.kvl, q_.data(), qsa_iq_.data(), T, start, att_.data());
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
    { PfScope pf(PF_AT_O); linear(w.o, att_.data(), T, o_.data(), use_res); }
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
        const int pos = start + t;
        const int cg = (pos + 1) / R;
        cg_all[t] = cg;
        if (cg <= group_budget) {
            auto& sel = sel_all[t];
            sel.resize((size_t)pos + 1);
            for (int j = 0; j <= pos; j++) sel[j] = j;
        } else {
            bsc_all[t].resize(cg);
            bord_all[t].resize(cg);
            for (int b = 0; b < cg; b++) bord_all[t][b] = b;
        }
    }

    auto score_blocks = [&](int t, int b0, int b1) {
        const float* iqt = iq + (size_t)t * inh * ihd;
        std::vector<float>& bsc = bsc_all[t];
        for (int b = b0; b < b1; b++) {
            const float* bk = &qc.comp_k[(size_t)b * ihd];
            float s = 0.f;
            for (int h = 0; h < inh; h++) {
                const float d = dot_f32_qsa(iqt + (size_t)h * ihd, bk, ihd);
                if (d > 0.f) s += d;
            }
            bsc[b] = s * inv_sqrt_ihd;
        }
    };

    auto select_token = [&](int t) {
        const int pos = start + t;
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
            for (int r = 0; r < R; r++) sel.push_back(p0 + r);
        }
        for (int p = tail0; p <= pos; p++) sel.push_back(p);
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
