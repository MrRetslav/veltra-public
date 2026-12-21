#include "transformer.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#endif
#include "lb_common.h"
#include "ops.h"
#include "speculative.h"   // lb::sampling_probs (variant B: draft distribution cut with the same rules as the target request)
#include "pfprof.h"
#include "dgprof.h"
#include "iq_gemv.h"
#include "selftest.h"

namespace lb {
// Probe hook (env VELTRA_ACT_DUMP=<file>): append [kind, layer, T, n] + T*n floats, decode passes only.
static void act_dump(int kind, int layer, const float* x, int T, int n) {
    static const char* path = lb::env_get("ACT_DUMP");
    if (!path || !x) return;
    if (std::FILE* f = std::fopen(path, "ab")) {
        const int hdr[4] = {kind, layer, T, n};
        std::fwrite(hdr, sizeof(int), 4, f);
        std::fwrite(x, sizeof(float), (size_t)T * (size_t)n, f);
        std::fclose(f);
    }
}


double g_pf[PF_N] = {0};
bool g_pf_on = lb::env_get("PFPROF") != nullptr;
static void pf_report() {
    static const char* nm[PF_N] = {"norm","dn proj (qkv+z)","dn gates","dn conv","dn l2norm","dn delta rule+gnorm","dn out","at qkv","at prep(norm/rope/kv)","at core","at gate","at o","moe router","moe topk","moe route/gather","moe gate+up","moe silu","moe down","moe combine","sh gate+up","sh silu","sh down","sh combine","residual adds","embed","head","[lin prep (quant)]","[lin gemm]","[lin layout (serial)]","[lin task count]"};
    double tot = 0; for (int i = 0; i < PF_N; i++) if (i < PF_LIN_PREP) tot += g_pf[i];
    for (int i = 0; i < PF_N; i++) std::fprintf(stderr, "[pfprof] %-24s %9.1f ms  %5.1f%%\n", nm[i], g_pf[i], tot > 0 ? 100.0 * g_pf[i] / tot : 0.0);
    std::fprintf(stderr, "[pfprof] %-24s %9.1f ms\n", "total (excl [..])", tot);
}
struct PfInit { PfInit() { if (g_pf_on) std::atexit(pf_report); } };
static PfInit g_pf_init;

// DIAGNOSTIC (VELTRA_HEADPROF=1): wall-time split of the lm-head screen.  Measurement only.
namespace {
struct HeadProf {
    bool on = lb::env_get("HEADPROF") != nullptr;
    double prep = 0, s1 = 0, hist = 0, collect = 0, s2 = 0, s3 = 0; long passes = 0;
    static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    ~HeadProf() {
        if (!on) return;
        std::fprintf(stderr, "HEADPROF passes=%ld prep=%.1f stage1=%.1f hist=%.1f collect=%.1f stage2=%.1f stage3=%.1f (ms total)\n",
                     passes, prep, s1, hist, collect, s2, s3);
    }
} g_headprof;
}  // namespace

// Optional per-section timing (LB_PROFILE=1); printed by lb_gen after a run.
double g_prof_ms[16] = {0};
static const bool g_prof_on = lb::env_get("PROFILE") != nullptr;
struct ProfScope {
    int k; std::chrono::steady_clock::time_point t0;
    bool live;
    explicit ProfScope(int kk) : k(kk), live(g_prof_on) { if (g_prof_on) t0 = std::chrono::steady_clock::now(); }
    void stop() { if (live) { g_prof_ms[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); live = false; } }
    ~ProfScope() { stop(); }
};

// Calibration hook (LB_HESS=dir, opt-in): appends, per layer, the f16 inputs of the attention linears for every forwarded token:
// <dir>/L<ll>_h.f16 = post attn_norm activations [T][H] (shared input of q/k/v), <dir>/L<ll>_a.f16 = attention output [T][NH*hd] (input of o).
// python/quant_i3.py turns them into Hessians (sum x x^T / N) and a held-out split; the hook never touches the numerics.
static const char* g_hess_dir = lb::env_get("HESS");
static void hess_dump(int l, char which, const float* x, size_t n) {
    static FILE* fs[128][2];
    FILE*& f = fs[l & 127][which == 'h' ? 0 : 1];
    if (!f) { char nm[512]; std::snprintf(nm, sizeof nm, "%s/L%02d_%c.f16", g_hess_dir, l, which); f = std::fopen(nm, "ab"); if (!f) { std::fprintf(stderr, "LB_HESS: cannot open %s\n", nm); std::exit(1); } }
    static thread_local std::vector<uint16_t> buf;
    buf.resize(n);
    for (size_t i = 0; i < n; i++) buf[i] = f32_to_f16(x[i]);
    std::fwrite(buf.data(), 2, n, f);
}

// Debug dump (LB_DUMP_LAYERS=prefix, one forward per process): <prefix>.x = hidden state after every layer [layer][T][H] f32,
// <prefix>.xa = after the attention residual of every layer, <prefix>.e = per layer, per token: K expert ids (int32, ascending) + router logit gap
// between the K-th and (K+1)-th expert (f32). Used to tell float-order noise from router near-tie flips.
static FILE* g_dump_f[3] = {nullptr, nullptr, nullptr};
static const char* g_dump_prefix = lb::env_get("DUMP_LAYERS");
static FILE* dump_file(int k) {
    if (!g_dump_prefix) return nullptr;
    if (!g_dump_f[k]) { static const char* sfx[3] = {".x", ".xa", ".e"}; g_dump_f[k] = std::fopen((std::string(g_dump_prefix) + sfx[k]).c_str(), "wb"); }
    return g_dump_f[k];
}

// ------------------------------------------------------------------------------ KvCache
void KvCache::init(KvMode m, int L, int kvh, int hd, int ms) {
    mode = m; layers = L; kv_heads = kvh; head_dim = hd; max_seq = ms; len = 0;
    size_t n = (size_t)L * kvh * ms;
    if (m == KvMode::Int8) {
        k8.assign(n * hd, 0); v8.assign(n * hd, 0);
        if (nb < 1 || hd % nb != 0) nb = 1;
        ks.assign(n * nb, 0.f); vs.assign(n * nb, 0.f);
        kf.clear(); vf.clear();
    } else {
        kf.assign(n * hd, 0.f); vf.assign(n * hd, 0.f);
        k8.clear(); v8.clear(); ks.clear(); vs.clear();
    }
}

size_t KvCache::bytes() const {
    return k8.size() + v8.size() + (ks.size() + vs.size() + kf.size() + vf.size()) * sizeof(float);
}

// ------------------------------------------------------------------------------ Transformer
static bool must_load(const LbtFile& f, const std::string& name, LbLinear* l) {
    std::string e;
    if (!load_linear(f, name, l, &e)) fail("cannot load linear " + name + ": " + e);
    return true;
}

void Transformer::run_moe_jobs() {
    if (gpu_be_) gpu_be_->moe_experts(moe_jobs_.data(), (int)moe_jobs_.size(), lscratch_);
    else linear_forward_jobs(moe_jobs_.data(), (int)moe_jobs_.size(), isa_, lscratch_, &pool_);
}

Transformer::Transformer(const LbtFile& f, const ModelConfig& cfg, int max_ctx, KvMode kvmode, int n_threads, Isa isa)
    : f_(f), cfg_(cfg), isa_(isa), pool_(n_threads) {
    const int L = cfg.num_layers;
    layers_.resize(L);
    if (cuda_backend_built()) {
        const char* cu = lb::env_get("CUDA");
        if (!cu || std::strcmp(cu, "0") != 0) {
            std::string cerr;
            cpu_be_ = make_cpu_backend(isa_, &pool_);
            gpu_be_ = make_cuda_backend(cpu_be_.get(), &cerr);
            if (gpu_be_) gpu_be_->upload_weights(f, 0);   // budget: free VRAM - 1.2 GiB; the rest of the experts stays on the CPU
            else std::fprintf(stderr, "[veltra] CUDA backend not used: %s\n", cerr.c_str());
        }
    }
    hybrid_ = cfg.hybrid();
    if (hybrid_) dn_.resize(L);
    for (int i = 0; i < L; i++) {
        std::string b = "blk." + std::to_string(i) + ".";
        LayerWeights& w = layers_[i];
        if (!cfg.has_hc()) {
            w.attn_norm = f.vec_f32(b + "attn_norm");
            w.ffn_norm = f.vec_f32(b + "ffn_norm");
        }
        if (hybrid_) load_hybrid_layer(i, w);   // full-attention layers (gated q) or Gated DeltaNet layers + shared expert (engine/hybrid_forward.cpp)
        else {
        if (cfg.qk_norm) { w.q_norm = f.vec_f32(b + "q_norm"); w.k_norm = f.vec_f32(b + "k_norm"); }
        must_load(f, b + "q", &w.q); must_load(f, b + "k", &w.k); must_load(f, b + "v", &w.v); must_load(f, b + "o", &w.o);
        }
        if (cfg.num_experts > 0 && f.has(b + "moe_gate")) {
            const TensorRef& r = f.get(b + "moe_gate");
            if (r.dtype != DT_F16 || r.numel() != (uint64_t)cfg.num_experts * cfg.hidden_size) fail("bad router tensor in layer " + std::to_string(i));
            w.moe = true;
            w.router = (const uint16_t*)r.data;
            w.egate.resize(cfg.num_experts); w.eup.resize(cfg.num_experts); w.edown.resize(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; e++) {
                const std::string eb = b + "e" + std::to_string(e) + ".";
                must_load(f, eb + "gate", &w.egate[e]); must_load(f, eb + "up", &w.eup[e]); must_load(f, eb + "down", &w.edown[e]);
            }
        } else {
            must_load(f, b + "gate", &w.gate); must_load(f, b + "up", &w.up); must_load(f, b + "down", &w.down);
        }
    }
    if (dg_env_on()) {   // DG: bytes of every expert (gate+up+down tensors incl. .gs), layer index num_layers = the MTP block
        DgState& ds = dgs(); ds.exE = std::max(1, cfg.num_experts); ds.exb.assign((size_t)(L + 1) * ds.exE, 0);
        for (const auto& kv : f.tensors()) {
            const std::string& nm = kv.first; int ly = -1, ex = -1; size_t pos = 0;
            if (nm.rfind("mtp.blk.0.e", 0) == 0) { ly = L; pos = 11; } else if (nm.rfind("blk.", 0) == 0) { ly = std::atoi(nm.c_str() + 4); const size_t d = nm.find(".e", 4); if (d == std::string::npos) continue; pos = d + 2; } else continue;
            if (pos >= nm.size() || !isdigit((unsigned char)nm[pos])) continue;
            ex = std::atoi(nm.c_str() + pos);
            const size_t d2 = nm.find('.', pos); if (d2 == std::string::npos) continue;
            const std::string tail = nm.substr(d2 + 1);
            if (tail.rfind("gate", 0) != 0 && tail.rfind("up", 0) != 0 && tail.rfind("down", 0) != 0) continue;
            if (ly >= 0 && ly <= L && ex >= 0 && ex < ds.exE) ds.exb[(size_t)ly * ds.exE + ex] += kv.second.nbytes;
        }
    }
    if (hybrid_ && (f.has("mtp.norm") || f.has("mtp.hc_mixer.norm")) && f.has("mtp.blk.0.moe_gate") && !lb::env_get("MTP_OFF")) load_mtp();   // optional MTP block: one extra layer + KV layer (plain decoding never touches it)
    all_moe_ = true;
    for (const auto& lw : layers_) all_moe_ = all_moe_ && lw.moe;
    if (cfg.has_hc()) {
        auto ld_hc = [&](const std::string& pfx, LayerWeights::HcWeights* hc) {
            std::string e;
            hc->norm = f.vec_f32(pfx + "norm");
            if (!load_linear(f, pfx + "down", &hc->down, &e)) fail("cannot load " + pfx + "down: " + e);
            if (!load_linear(f, pfx + "up", &hc->up, &e)) fail("cannot load " + pfx + "up: " + e);
        };
        ld_hc("hc_mixer.", &hc_mixer_);
    } else {
        out_norm_ = f.vec_f32("output_norm");
    }
    tok_emb_ = &f.get("tok_embeddings");
    tok_scale_ = f.find("tok_embeddings.scale");
    if (f.has("output")) { out_w_ = &f.get("output"); out_scale_ = f.find("output.scale"); }
    else { out_w_ = tok_emb_; out_scale_ = tok_scale_; }
    head_ptr_ = (const uint16_t*)out_w_->data;
    if (out_w_->dtype == DT_I8 && out_scale_) out_scale_f_ = f.vec_f32(out_scale_ == tok_scale_ ? "tok_embeddings.scale" : "output.scale");
    if (out_w_->dtype != DT_I8 && !f.resident() && !lb::env_get("NO_HEAP_HEAD")) {
        const size_t n = (size_t)cfg.vocab_size * cfg.hidden_size;
        head_f16_.assign(head_ptr_, head_ptr_ + n);
        head_ptr_ = head_f16_.data();
    }

    draft_skip_.assign(L, 0);
    for (int i : cfg.draft_layer_skip) if (i >= 0 && i < L) draft_skip_[i] = 1;
    if (cfg.draft_layer_skip.empty()) {  // fallback: skip the middle half of the layers in draft mode
        for (int i = L / 4; i < L / 4 + L / 2; i++) draft_skip_[i] = 1;
    }

    const int hd = cfg.head_dim, rd = cfg.rotary_dim > 0 ? cfg.rotary_dim : hd, half = rd / 2;   // partial rotary (hybrid models): RoPE on the first rd dims only
    rope_half_ = half;
    rope_cos_.resize((size_t)max_ctx * half);
    rope_sin_.resize((size_t)max_ctx * half);
    for (int p = 0; p < max_ctx; p++)
        for (int i = 0; i < half; i++) {
            double inv = std::pow((double)cfg.rope_theta, -2.0 * i / rd);
            double a = p * inv;
            rope_cos_[(size_t)p * half + i] = (float)std::cos(a);
            rope_sin_[(size_t)p * half + i] = (float)std::sin(a);
        }
    // int8 KV: one scale per 16 dims (a per-head scale lets massive-activation sink tokens swamp the other dims: INT3 parity 0.994 -> 0.9998)
    kv_.nb = lb::env_get("KV_BLOCKS") ? std::atoi(lb::env_get("KV_BLOCKS")) : (hd % 16 == 0 ? hd / 16 : 1);
    const int n_kv_l = cfg.num_full_layers() + (mtp_l_ >= 0 ? 1 : 0);
    kv_.init(kvmode, n_kv_l, cfg.num_kv_heads, hd, max_ctx);   // hybrid models: KV only for the full-attention layers (+ the MTP layer)
    if (cfg.has_qsa()) {
        qsa_kv_.resize(n_kv_l);
        const int R = std::max(1, cfg.indexer_compress_ratio), ihd = cfg.indexer_head_dim;
        for (int kl = 0; kl < n_kv_l; kl++) {
            qsa_kv_[kl].raw_k.assign((size_t)max_ctx * ihd, 0.f);
            qsa_kv_[kl].comp_k.assign((size_t)(max_ctx / R + 1) * ihd, 0.f);
        }
    }
}

void Transformer::linear(const LbLinear& w, const float* in, int T, float* out, bool use_res) {
    linear_forward(w, isa_, in, T, out, use_res, lscratch_, &pool_);
}

// Mixture-of-experts FFN: softmax router -> top-k -> (optionally renormalised) weights; tokens are grouped per expert
// (each expert runs once on its tokens) and accumulated per token in ascending expert order, so the result of a token
// never depends on what else is in the batch (batched verify == single-token decode, bit for bit).
// All selected experts of a chunk run through ONE parallel region for gate+up and ONE for down (linear_forward_jobs), nothing is
// allocated after warm-up (per-expert lists / scratch are members), and tokens are processed in chunks of kMoeChunk.
void Transformer::moe_ffn(const LayerWeights& w, int T, bool use_res) {
    sh_done_in_moe_ = false;
    const int H = cfg_.hidden_size, E = cfg_.num_experts, I = cfg_.moe_intermediate_size;
    const int layer_k = moe_layer_ >= 0 && moe_layer_ < (int)moe_k_layer.size() ? moe_k_layer[moe_layer_] : 0;
    const int want_k = layer_k > 0 ? layer_k : moe_k;
    const int Kfull = cfg_.num_experts_per_tok, K = want_k > 0 ? std::min(want_k, Kfull) : Kfull;
    static const int kMoeChunk = lb::env_get("MOE_CHUNK") ? std::max(1, std::atoi(lb::env_get("MOE_CHUNK"))) : 1024;   // exp_42: tokens per expert-grouping pass (bigger = more tokens per expert weight decode)
    const int KS = K;   // stride of the per-token expert lists
    if ((int)moe_list_.size() != E) { moe_list_.assign(E, {}); moe_off_.assign(E + 1, 0); }
    for (int c0 = 0; c0 < T; c0 += kMoeChunk) {
        const int Tc = std::min(kMoeChunk, T - c0);
        const float* hc = &h_[(size_t)c0 * H];
        float* oc = &o_[(size_t)c0 * H];
        // router logits for every (token, expert chunk of 16) in one region
        ProfScope psr(8); PfScope pfr(PF_MOE_ROUTER); dg_switch(DG_MOE_ROUTER);
        moe_lg_.resize((size_t)Tc * E);
        const int ech = (E + 15) / 16;
        {
            static const bool rb = lb::env_get("ROUTER_BATCH") && std::atoi(lb::env_get("ROUTER_BATCH")) != 0;
            static const int rbe = lb::env_get("ROUTER_BATCH_E") ? std::max(1, std::atoi(lb::env_get("ROUTER_BATCH_E"))) : 8;
            if (rb && Tc > 1) {
                const int nch = (E + rbe - 1) / rbe;
                pool_.run(nch, [&](int cc) {
                    for (int e = cc * rbe; e < std::min(E, cc * rbe + rbe); e++) {
                        for (int t = 0; t < Tc; t++) moe_lg_[(size_t)t * E + e] = dot_f16(hc + (size_t)t * H, w.router + (size_t)e * H, H);
                    }
                });
            } else
        if (Tc >= 2) {   // batched router reads across all decode/verify Tc >= 2 (1x w.router read per layer pass)
            pool_.run(ech, [&](int cc) {
                for (int e = cc * 16; e < std::min(E, cc * 16 + 16); e++) {
                    const uint16_t* re = w.router + (size_t)e * H;
                    for (int t0 = 0; t0 < Tc; t0 += 4) {
                        const int nt = std::min(4, Tc - t0);
                        if (nt == 4) {
                            float r4[4];
                            dot_f16_x4(hc + (size_t)t0 * H, (size_t)H, re, H, r4);
                            for (int k = 0; k < 4; k++) moe_lg_[(size_t)(t0 + k) * E + e] = r4[k];
                        } else {
                            for (int k = 0; k < nt; k++) moe_lg_[(size_t)(t0 + k) * E + e] = dot_f16(hc + (size_t)(t0 + k) * H, re, H);
                        }
                    }
                }
            });
        } else
        pool_.run(Tc * ech, [&](int ti) {
            const int t = ti / ech, cc = ti % ech;
            const float* x = hc + (size_t)t * H;
            for (int e = cc * 16; e < std::min(E, cc * 16 + 16); e++) moe_lg_[(size_t)t * E + e] = dot_f16(x, w.router + (size_t)e * H, H);
        });
        }
        psr.stop(); pfr.stop();
        ProfScope psq(9); PfScope pft(PF_MOE_TOPK); dg_switch(DG_MOE_ROUTE);
        for (auto& l : moe_list_) l.clear();
        moe_tk_e_.resize((size_t)Tc * KS); moe_tk_w_.resize((size_t)Tc * KS); moe_tk_i_.resize((size_t)Tc * KS); moe_tk_n_.resize(Tc);
        // turbo routing (decode T=1 only unless prefill_prune): keep expert j >= min_k only while p[j] >= alpha * p[0] (and cumulative mass < cap)
        const MoeTurbo& mt = moe_turbo;
        const bool prune = mt.active() && (T == 1 || mt.prefill_prune);
        const bool edge = mt.edge_layers > 0 && (moe_layer_ < mt.edge_layers || moe_layer_ >= cfg_.num_layers - mt.edge_layers);
        int kmin_l = std::min(K, std::max(1, edge ? std::max(mt.min_k, mt.edge_min_k) : mt.min_k));
        int kmax_l = mt.kmax > 0 ? std::min(K, std::max(kmin_l, mt.kmax)) : K;
        if (!edge && moe_layer_ >= 0 && moe_layer_ < (int)mt.kmax_layers.size() && mt.kmax_layers[moe_layer_] > 0) {
            kmax_l = std::min(kmax_l, mt.kmax_layers[moe_layer_]); kmin_l = std::min(kmin_l, kmax_l);
        }
        std::vector<float> dbg_gap; if (g_dump_prefix) dbg_gap.assign(Tc, 0.f);
        auto topk_fn = [&](int t) {   // per-token softmax + top-k (independent per token -> parallel)
            static thread_local std::vector<float> pr_v;
            static thread_local std::vector<int> ord_v;
            pr_v.resize(E); ord_v.resize(E);
            float* pr = pr_v.data();
            int* ord = ord_v.data();
            const float* lg = &moe_lg_[(size_t)t * E];
            float mx = lg[0];
            for (int e = 1; e < E; e++) mx = std::max(mx, lg[e]);
            float sum = 0.f;
            for (int e = 0; e < E; e++) { pr[e] = std::exp(lg[e] - mx); sum += pr[e]; }
            for (int e = 0; e < E; e++) pr[e] /= sum;
            for (int e = 0; e < E; e++) ord[e] = e;
            std::partial_sort(ord, ord + Kfull, ord + E, [pr](int a, int b) { return pr[a] > pr[b] || (pr[a] == pr[b] && a < b); });
            if (g_dump_prefix) { float best = -INFINITY; for (int j = K; j < E; j++) best = std::max(best, lg[ord[j]]); dbg_gap[t] = lg[ord[K - 1]] - best; }
            int nk = K;
            if (prune) {
                nk = kmin_l;
                float cum = 0.f;
                for (int j = 0; j < nk; j++) cum += pr[ord[j]];
                const float thr = mt.alpha * pr[ord[0]];
                float tk_sum = 0.f;
                if (mt.tau > 0.f || mt.mass_topk) for (int j = 0; j < K; j++) tk_sum += pr[ord[j]];
                const float tau_thr = mt.tau > 0.f ? mt.tau * tk_sum : 0.f;
                float mcap = mt.mass;
                if (mt.mass_topk) mcap *= tk_sum;
                while (nk < kmax_l && pr[ord[nk]] >= thr && pr[ord[nk]] >= tau_thr && cum < mcap) { cum += pr[ord[nk]]; nk++; }
            }
            moe_tk_n_[t] = nk;
            float norm = 1.f;
            if (cfg_.norm_topk_prob) { norm = 0.f; for (int j = 0; j < nk; j++) norm += pr[ord[j]]; }
            else if (K < Kfull) {   // --moe-k on an unnormalised router: keep the total weight of the full top-k
                float kept = 0.f, full = 0.f;
                for (int j = 0; j < Kfull; j++) { full += pr[ord[j]]; if (j < nk) kept += pr[ord[j]]; }
                norm = kept / full;
            }
            if (cfg_.norm_topk_prob && rc3_nrm > nk) { float m = 0.f; for (int j = 0; j < std::min(rc3_nrm, Kfull); j++) m += pr[ord[j]]; norm += rc3_nrm_g * (m - norm); }   // rc3a top-N normalisation
            for (int j = 0; j < nk; j++) { moe_tk_e_[(size_t)t * KS + j] = ord[j]; moe_tk_w_[(size_t)t * KS + j] = pr[ord[j]] / norm; }
        };
        if (Tc == 1) topk_fn(0); else pool_.run(Tc, topk_fn);
        {   // Submodular Batch-Mass & Survival-Weighted MoE routing (VELTRA_MOE_BMASS=1 / --apex-turbo):
            // Keep ALL shared experts (cnt[e] >= 2 -> zero extra DRAM) and prune only low-mass singletons on speculative slots t >= prot.
            auto bmass_env = [](const char* a, const char* b) { const char* v = lb::env_get(a); return v ? v : lb::env_get(b); };
            static const bool bmass_on = lb::env_get("MOE_BMASS") && std::atoi(lb::env_get("MOE_BMASS")) != 0;
            static const bool bmass_conf = lb::env_get("BMASS_CONF") && std::atoi(lb::env_get("BMASS_CONF")) != 0;
            static const float bmass_tau = bmass_env("BMASS_TAU", "MOE_BMASS_TAU") ? (float)std::atof(bmass_env("BMASS_TAU", "MOE_BMASS_TAU")) : 0.20f;
            static const float bmass_surv = bmass_env("BMASS_SURV", "MOE_BMASS_SURV") ? (float)std::atof(bmass_env("BMASS_SURV", "MOE_BMASS_SURV")) : 0.85f;
            static const int bmass_mink = bmass_env("BMASS_MINK", "MOE_BMASS_MINK") ? std::max(1, std::atoi(bmass_env("BMASS_MINK", "MOE_BMASS_MINK"))) : 4;
            static const int bmass_edge = bmass_env("BMASS_EDGE", "MOE_BMASS_EDGE") ? std::max(0, std::atoi(bmass_env("BMASS_EDGE", "MOE_BMASS_EDGE"))) : 4;
            static const int bmass_prot = bmass_env("BMASS_PROT", "MOE_BMASS_PROT") ? std::max(0, std::atoi(bmass_env("BMASS_PROT", "MOE_BMASS_PROT"))) : 1;
            if (bmass_on && Tc >= 2 && T <= 16 && !lscratch_.fast_prefill && E <= 256 &&
                moe_layer_ >= bmass_edge && moe_layer_ < cfg_.num_layers - bmass_edge) {
                const bool use_conf = bmass_conf && (int)verify_reach_.size() >= Tc;
                int cnt[256] = {};
                float bm[256] = {};
                float ws = 1.f;
                for (int t = 0; t < Tc; t++) {
                    const float w_t = use_conf ? verify_reach_[t] : ws;
                    for (int j = 0; j < moe_tk_n_[t]; j++) {
                        const int e = moe_tk_e_[(size_t)t * KS + j];
                        cnt[e]++;
                        bm[e] += w_t * moe_tk_w_[(size_t)t * KS + j];
                    }
                    ws *= bmass_surv;
                }
                for (int t = bmass_prot; t < Tc; t++) {
                    const int n0 = moe_tk_n_[t];
                    if (n0 <= bmass_mink) continue;
                    int kept = 0;
                    float s_before = 0.f, s_after = 0.f;
                    for (int j = 0; j < n0; j++) s_before += moe_tk_w_[(size_t)t * KS + j];
                    for (int j = 0; j < n0; j++) {
                        const int e = moe_tk_e_[(size_t)t * KS + j];
                        const float wj = moe_tk_w_[(size_t)t * KS + j];
                        if (kept < bmass_mink || cnt[e] >= 2 || bm[e] >= bmass_tau) {
                            moe_tk_e_[(size_t)t * KS + kept] = e;
                            moe_tk_w_[(size_t)t * KS + kept] = wj;
                            s_after += wj;
                            kept++;
                        }
                    }
                    moe_tk_n_[t] = kept;
                    if (kept < n0 && s_after > 0.f) {
                        const float scale = s_before / s_after;
                        for (int j = 0; j < kept; j++) moe_tk_w_[(size_t)t * KS + j] *= scale;
                    }
                }
            }
        }
        if (tree_capture_ && moe_layer_ >= 0 && moe_layer_ < cfg_.num_layers && T < 16) {
            const int L = cfg_.num_layers;
            if (tree_tok_mask_.size() < (size_t)T * L * 4) tree_tok_mask_.assign((size_t)T * L * 4, 0ull);
            for (int t = 0; t < Tc; t++) {
                uint64_t* dst = &tree_tok_mask_[((size_t)(c0 + t) * L + moe_layer_) * 4];
                dst[0] = dst[1] = dst[2] = dst[3] = 0;
                for (int j = 0; j < moe_tk_n_[t]; j++) {
                    const int e = moe_tk_e_[(size_t)t * KS + j];
                    dst[e >> 6] |= 1ull << (e & 63);
                }
            }
        }
        if (g_dump_prefix) if (FILE* fe = dump_file(2)) {
            for (int t = 0; t < Tc; t++) {
                int ex[64]; const int n = moe_tk_n_[t];
                for (int j = 0; j < K; j++) ex[j] = j < n ? moe_tk_e_[(size_t)t * KS + j] : -1;
                std::sort(ex, ex + K);
                std::fwrite(ex, 4, K, fe); std::fwrite(&dbg_gap[t], 4, 1, fe);
            }
        }
        pft.stop(); PfScope pfg(PF_MOE_ROUTE);
        if (T <= 16 && moe_layer_ >= 0 && moe_layer_ < cfg_.num_layers) {
            for (int t = 0; t < Tc; t++) { moe_stat_sel_ += moe_tk_n_[t]; moe_stat_tok_++; }
        }
        for (int t = 0; t < Tc; t++)
            for (int j = 0; j < moe_tk_n_[t]; j++) {
                auto& l = moe_list_[moe_tk_e_[(size_t)t * KS + j]];
                moe_tk_i_[(size_t)t * KS + j] = (int)l.size();
                l.push_back({t, moe_tk_w_[(size_t)t * KS + j]});
            }
        // gather rows per expert (contiguous), offsets in routed-row units
        int tot = 0;
        { uint64_t m0 = 0, m1 = 0; long uq = 0;
          for (int e = 0; e < E; e++) { moe_off_[e] = tot; const int ne = (int)moe_list_[e].size(); tot += ne; if (ne) { uq++; dg_exb(moe_layer_, e); if (e < 64) m0 |= 1ull << e; else m1 |= 1ull << (e - 64); } }
          if ((int)moe_mask_last_.size() < 2 * cfg_.num_layers) moe_mask_last_.assign(2 * (size_t)cfg_.num_layers, 0);
          if (moe_layer_ >= 0 && moe_layer_ < cfg_.num_layers) { moe_mask_last_[2 * moe_layer_] = m0; moe_mask_last_[2 * moe_layer_ + 1] = m1; }
          moe_uniq_last_ += uq;
          if (dgs().audit_on && !lscratch_.fast_prefill && T <= 16 && moe_layer_ >= 0 && moe_layer_ < cfg_.num_layers) {
              DgState& ds = dgs();
              const int nw64 = (E + 63) / 64;
              if ((int)ds.ex_hits.size() != cfg_.num_layers * E) {
                  ds.ex_hits.assign((size_t)cfg_.num_layers * E, 0);
                  ds.prev_mask.assign((size_t)cfg_.num_layers * nw64, 0);
              }
              ds.audit_slots += tot;
              ds.audit_uniq += uq;
              uint64_t* pm = &ds.prev_mask[(size_t)moe_layer_ * nw64];
              std::vector<uint64_t> cur(nw64, 0);
              for (int e = 0; e < E; e++) {
                  const int ne = (int)moe_list_[e].size();
                  if (!ne) continue;
                  ds.ex_hits[(size_t)moe_layer_ * E + e] += (uint32_t)ne;
                  const uint64_t bit = 1ull << (e & 63);
                  cur[e >> 6] |= bit;
                  ds.audit_ov_tot++;
                  if (pm[e >> 6] & bit) ds.audit_ov_hits++;
              }
              for (int w64 = 0; w64 < nw64; w64++) pm[w64] = cur[w64];
          }
        }   // (E <= 128; chunked prefill forwards accumulate over chunks)
        moe_off_[E] = tot;
        eh_.resize((size_t)tot * H); ey_.resize((size_t)tot * H);
        moe_g_.resize((size_t)tot * I); moe_u_.resize((size_t)tot * I); moe_t_.resize((size_t)tot * I);
        // APEX (LB_APEX_PREP / LB_APEX_FLOW): decode and verify sized forwards only (prefill keeps the reference path and its wst kernel)
        const ApexOpts& ao = apex_opts();
        bool apx = (ao.prep || ao.flow) && !lscratch_.fast_prefill && T <= 16 && !gpu_be_ && !teal_mode_ && !(shadow_full > 0 && !shadow_mask.empty()) && tot > 0;
        for (int e = 0; apx && e < E; e++) apx = moe_list_[e].empty() || apex_experts_supported(w.egate[e], w.eup[e], w.edown[e], H, I);
        if (apx) {
            apex_tok_.resize(tot);
            for (int e = 0; e < E; e++) for (int i = 0; i < (int)moe_list_[e].size(); i++) apex_tok_[moe_off_[e] + i] = moe_list_[e][i].first;
        }
        dg_switch(DG_MOE_EXPERTS);
        bool sh_fused = false;
        float sh_gate_sc[16]{};
        if (apx && ao.flow && pool_.size() > 1) {
            apex_ex_.clear();
            for (int e = 0; e < E; e++) {
                const int n = (int)moe_list_[e].size();
                if (n == 0) continue;
                const size_t off = (size_t)moe_off_[e];
                apex_ex_.push_back({&w.egate[e], &w.eup[e], &w.edown[e], n, &apex_tok_[off], &moe_g_[off * I], &moe_u_[off * I], &moe_t_[off * I], &ey_[off * H]});
            }
            ApexSpan pf[3];
            int npf = 0;
            if (ao.prefetch_kb > 0 && moe_layer_ >= 0 && moe_layer_ + 1 < cfg_.num_layers) {
                const LayerWeights& nx = layers_[moe_layer_ + 1];
                for (const LbLinear* lw : {&nx.q, &nx.k, &nx.v}) if (lw->is_nibble()) pf[npf++] = {lw->nib.w, (size_t)pad_rows(lw->m) * lw->n / 2};
            }
            ApexShared sh;
            const ApexShared* sh_ptr = nullptr;
            if (w.shared && Tc == T && T <= 15 && w.sh_gate_w.is_nibble() && w.sh_up.is_nibble() && w.sh_down.is_nibble() &&
                w.sh_gate_w.bias.empty() && w.sh_up.bias.empty() && w.sh_down.bias.empty() &&
                H % 128 == 0 && I % 128 == 0 && H % 64 == 0 && I % 64 == 0 && !use_res == false) {
                const int sh_I = cfg_.shared_expert_inter;
                if (sh_I == I) {
                    hy_sg_.resize((size_t)T * sh_I); hy_su_.resize((size_t)T * sh_I);
                    hy_st_.resize((size_t)T * sh_I); hy_sy_.resize((size_t)T * H);
                    sh.gate = &w.sh_gate_w; sh.up = &w.sh_up; sh.down = &w.sh_down; sh.router = w.sh_router;
                    sh.g = hy_sg_.data(); sh.u = hy_su_.data(); sh.tm = hy_st_.data(); sh.y = hy_sy_.data();
                    sh.gate_sc = sh_gate_sc;
                    sh.tile_act = get_nibble_act_tile() || lscratch_.tile_act;
                    sh_ptr = &sh;
                    sh_fused = true;
                    sh_done_in_moe_ = true;
                }
            }
            if (!apex_flow_) apex_flow_.reset(apex_flow_new());
            psq.stop();
            { ProfScope p10(10); apex_moe_flow(*apex_flow_, apex_ex_.data(), (int)apex_ex_.size(), hc, Tc, H, I, apex_hp_, isa_, pool_, pf, npf, sh_ptr); }
        } else {
        static const bool mtp_nib_fuse = !lb::env_get("MTP_NIB_FUSE") || std::atoi(lb::env_get("MTP_NIB_FUSE")) != 0;
        bool nib_t1 = mtp_nib_fuse && T == 1 && Tc == 1 && !apx && !lscratch_.fast_prefill && !gpu_be_ && !teal_mode_ &&
                      !(shadow_full > 0 && !shadow_mask.empty()) && !get_nibble_act_tile() && pool_.size() > 1 && tot > 0 && tot <= 15 &&
                      H % 128 == 0 && I % 128 == 0 && H % 64 == 0 && I % 64 == 0;
        for (int e = 0; nib_t1 && e < E; e++)
            nib_t1 = moe_list_[e].empty() ||
                     (w.egate[e].is_nibble() && w.eup[e].is_nibble() && w.edown[e].is_nibble() &&
                      w.egate[e].bias.empty() && w.eup[e].bias.empty() && w.edown[e].bias.empty() &&
                      w.egate[e].n == H && w.eup[e].n == H && w.edown[e].n == I && w.egate[e].m == I && w.eup[e].m == I && w.edown[e].m == H);
        if (nib_t1) {
            apex_ex_.clear();
            for (int e = 0; e < E; e++) {
                const int n = (int)moe_list_[e].size();
                if (n == 0) continue;
                const size_t off = (size_t)moe_off_[e];
                apex_ex_.push_back({&w.egate[e], &w.eup[e], &w.edown[e], n, nullptr, &moe_g_[off * I], &moe_u_[off * I], &moe_t_[off * I], &ey_[off * H]});
            }
            ApexShared sh;
            const ApexShared* sh_ptr = nullptr;
            if (w.shared && cfg_.shared_expert_inter == I && w.sh_gate_w.is_nibble() && w.sh_up.is_nibble() && w.sh_down.is_nibble() &&
                w.sh_gate_w.bias.empty() && w.sh_up.bias.empty() && w.sh_down.bias.empty() && use_res) {
                hy_sg_.resize((size_t)I); hy_su_.resize((size_t)I);
                hy_st_.resize((size_t)I); hy_sy_.resize((size_t)H);
                sh.gate = &w.sh_gate_w; sh.up = &w.sh_up; sh.down = &w.sh_down; sh.router = w.sh_router;
                sh.g = hy_sg_.data(); sh.u = hy_su_.data(); sh.tm = hy_st_.data(); sh.y = hy_sy_.data();
                sh.gate_sc = sh_gate_sc;
                sh_ptr = &sh;
                sh_fused = true;
                sh_done_in_moe_ = true;
            }
            psq.stop(); pfg.stop();
            { ProfScope p10(10); nibble_moe_t1_fused(apex_ex_.data(), (int)apex_ex_.size(), hc, H, I, isa_, pool_, sh_ptr); }
        } else {
        if (apx) {   // APEX_PREP: quantise every token of h once; the gate/up jobs read these planes (no gather)
            apex_hp_.resize(Tc, H);
            if (Tc <= 2) for (int t = 0; t < Tc; t++) apex_hp_.run(hc, t);
            else pool_.run(Tc, [&](int t) { apex_hp_.run(hc, t); });
        }
        // exp_42: tiled IQ prefill: quantise every token of this chunk ONCE (biased int8 rows) instead of once per (token, expert); the gate / up jobs read the rows through the token map
        SharedQ sqv;
        bool use_shq = false;
        {
            static const bool shq_env = !lb::env_get("IQ_SHAREQ") || std::atoi(lb::env_get("IQ_SHAREQ")) != 0;
            use_shq = shq_env && !apx && !gpu_be_ && lscratch_.tile_act && isa_ != Isa::Scalar && tot > 0 && Tc >= 8 && H % 256 == 0;
            for (int e = 0; use_shq && e < E; e++)
                if (!moe_list_[e].empty()) use_shq = w.egate[e].is_qk() && w.eup[e].is_qk() && iq_bias_ok(w.egate[e].qk.type) && iq_bias_ok(w.eup[e].qk.type) &&
                                                     w.egate[e].n == H && w.eup[e].n == H && w.egate[e].m % 8 == 0 && w.eup[e].m % 8 == 0;
        }
        if (use_shq) {
            const int nsbq = H / 256;
            const size_t stride = (size_t)H + 64;   // row stride padded by one cache line: tokens at 2 KB multiples would fight over the same L1 sets
            shq_q_.resize((size_t)Tc * stride);
            shq_ss_.resize((size_t)Tc * nsbq);
            moe_tokidx_.resize((size_t)tot);
            ProfScope psq2(9);
            pool_.run(Tc, [&](int t) {
                for (int b = 0; b < nsbq; b++) {
                    int8_t* dst = &shq_q_[(size_t)t * stride + (size_t)b * 256];
                    shq_ss_[(size_t)t * nsbq + b] = quantize_activations_i8(hc + (size_t)t * H + (size_t)b * 256, 256, 256, dst);
                    iq_bias_i8(dst, 256);
                }
            });
            for (int e = 0; e < E; e++) for (int i = 0; i < (int)moe_list_[e].size(); i++) moe_tokidx_[moe_off_[e] + i] = moe_list_[e][i].first;
            sqv.q = shq_q_.data(); sqv.ss = shq_ss_.data(); sqv.stride = stride;
        }
        moe_jobs_.clear();
        for (int e = 0; e < E; e++) {
            const auto& list = moe_list_[e];
            const int n = (int)list.size();
            if (n == 0) continue;
            LinJob jb;
            if (use_shq) { jb.sq = &sqv; jb.ptok = &moe_tokidx_[moe_off_[e]]; }
            jb.nw = 2; jb.w[0] = &w.egate[e]; jb.w[1] = &w.eup[e];
            jb.x = &eh_[(size_t)moe_off_[e] * H]; jb.T = n;
            if (apx) { jb.prep = &apex_hp_; jb.ptok = &apex_tok_[moe_off_[e]]; }
            jb.y[0] = &moe_g_[(size_t)moe_off_[e] * I]; jb.y[1] = &moe_u_[(size_t)moe_off_[e] * I];
            moe_jobs_.push_back(jb);
        }
        if (apx || use_shq) {}   // the jobs read apex_hp_ / the shared rows
        else if (tot > 1) pool_.run(E, [&](int e) {
            const auto& list = moe_list_[e];
            for (int i = 0; i < (int)list.size(); i++) std::memcpy(&eh_[(size_t)(moe_off_[e] + i) * H], hc + (size_t)list[i].first * H, (size_t)H * 4);
        });
        else for (int e = 0; e < E; e++) for (int i = 0; i < (int)moe_list_[e].size(); i++) std::memcpy(&eh_[(size_t)(moe_off_[e] + i) * H], hc + (size_t)moe_list_[e][i].first * H, (size_t)H * 4);
        psq.stop(); pfg.stop();
        { PfScope pf(PF_MOE_GATEUP); ProfScope p10(10); run_moe_jobs(); }
        { PfScope pf(PF_MOE_SILU); ProfScope p11(11);
          const size_t nel = (size_t)tot * I, sl = 4096;
          if (nel <= 2 * sl) silu_mul(moe_g_.data(), moe_u_.data(), (int)nel, moe_t_.data());
          else pool_.run((int)((nel + sl - 1) / sl), [&](int ci) { const size_t a = ci * sl, b = std::min(nel, a + sl); silu_mul(&moe_g_[a], &moe_u_[a], (int)(b - a), &moe_t_[a]); });
          if (teal_mode_) teal_apply(moe_t_.data(), (size_t)tot, I);
          if (shadow_full > 0 && !shadow_mask.empty() && moe_layer_ >= 0 && moe_layer_ < cfg_.num_layers)
              pool_.run(Tc, [&](int t) {   // every (token, expert) pair owns its own row of moe_t_
                  for (int j = shadow_full; j < moe_tk_n_[t]; j++) {
                      const int e = moe_tk_e_[(size_t)t * KS + j];
                      const uint8_t* m = &shadow_mask[((size_t)moe_layer_ * E + e) * I];
                      float* v = &moe_t_[(size_t)(moe_off_[e] + moe_tk_i_[(size_t)t * KS + j]) * I];
                      for (int i = 0; i < I; i++) v[i] = m[i] ? v[i] : 0.f;
                  }
              });
        }
        moe_jobs_.clear();
        for (int e = 0; e < E; e++) {
            const int n = (int)moe_list_[e].size();
            if (n == 0) continue;
            LinJob jb;
            jb.nw = 1; jb.w[0] = &w.edown[e];
            jb.x = &moe_t_[(size_t)moe_off_[e] * I]; jb.T = n;
            jb.y[0] = &ey_[(size_t)moe_off_[e] * H];
            moe_jobs_.push_back(jb);
        }
        { PfScope pf(PF_MOE_DOWN); ProfScope p12(12); run_moe_jobs(); }
        }
        }   // end of the barrier path
        act_dump(3, moe_layer_, moe_t_.data(), (int)tot, I);   // routed-expert down_proj inputs
        ProfScope p13(13); PfScope pfc(PF_MOE_COMBINE); dg_switch(DG_MOE_COMBINE);
        auto combine_fn = [&](int t) {   // per token: experts in ascending order (same summation order as the per-expert loop)
            int ex[64], ix[64], n = moe_tk_n_[t];
            float wt[64];
            for (int j = 0; j < n; j++) { ex[j] = moe_tk_e_[(size_t)t * KS + j]; ix[j] = moe_tk_i_[(size_t)t * KS + j]; wt[j] = moe_tk_w_[(size_t)t * KS + j]; }
            for (int a = 1; a < n; a++) for (int b = a; b > 0 && ex[b] < ex[b - 1]; b--) { std::swap(ex[b], ex[b - 1]); std::swap(ix[b], ix[b - 1]); std::swap(wt[b], wt[b - 1]); }
            float* o = oc + (size_t)t * H;
            std::fill(o, o + H, 0.f);
            for (int j = 0; j < n; j++) {
                const float* y = &ey_[(size_t)(moe_off_[ex[j]] + ix[j]) * H];
                for (int c = 0; c < H; c++) o[c] += wt[j] * y[c];
            }
            if (sh_fused) {
                const float g = sh_gate_sc[t];
                const float* sy = &hy_sy_[(size_t)t * H];
                for (int c = 0; c < H; c++) o[c] += g * sy[c];
            }
        };
        if (Tc == 1) combine_fn(0); else pool_.run(Tc, combine_fn);
    }
}

bool Transformer::load_shadow_masks(const std::string& path) {
    const size_t need = (size_t)cfg_.num_layers * cfg_.num_experts * cfg_.moe_intermediate_size;
    shadow_mask.clear();
    FILE* f = need ? std::fopen(path.c_str(), "rb") : nullptr;
    if (!f) return false;
    std::vector<uint8_t> m(need);
    const bool ok = std::fread(m.data(), 1, need, f) == need && std::fgetc(f) == EOF;
    std::fclose(f);
    if (ok) shadow_mask = std::move(m);
    return ok;
}

void Transformer::teal_begin_calibration() {
    teal_hist_.assign((size_t)(cfg_.num_layers + 1) * kTealBins, 0);
    teal_mode_ = 1;
}

void Transformer::teal_finish_calibration(float P) {
    teal_mode_ = 0;
    teal_p_ = P;
    teal_thr_.assign((size_t)cfg_.num_layers + 1, 0.f);
    if (P <= 0.f || teal_hist_.empty()) return;
    for (int l = 0; l <= cfg_.num_layers; l++) {
        const uint64_t* h = &teal_hist_[(size_t)l * kTealBins];
        uint64_t total = 0, cum = 0;
        for (int b = 0; b < kTealBins; b++) total += h[b];
        for (int b = 0; b < kTealBins && total; b++) {
            cum += h[b];
            if ((double)cum >= (double)P * (double)total) { teal_thr_[l] = std::exp2((float)(b + 1) / 4.f - 30.f); break; }
        }
    }
    teal_mode_ = 2;
    teal_zeroed_ = teal_seen_ = 0;
    for (int w = 0; w < kTealWidths; w++) teal_blocks_[w] = teal_zero_blocks_[w] = 0;
}

void Transformer::teal_apply(float* a, size_t rows, int cols) {
    const int l = std::min(std::max(moe_layer_, 0), cfg_.num_layers);
    if (teal_mode_ == 1) {
        uint64_t* h = &teal_hist_[(size_t)l * kTealBins];
        for (size_t i = 0; i < rows * (size_t)cols; i++) {
            const float v = std::fabs(a[i]);
            const int b = v > 0.f ? (int)((std::log2(v) + 30.f) * 4.f) : 0;
            h[std::min(std::max(b, 0), kTealBins - 1)]++;
        }
        return;
    }
    static const bool stats = lb::env_get("TEAL_STATS") != nullptr;
    const float thr = teal_thr_[l];
    pool_.run((int)rows, [&](int r) {
        float* x = a + (size_t)r * cols;
        for (int i = 0; i < cols; i++) x[i] = std::fabs(x[i]) < thr ? 0.f : x[i];
    });
    if (!stats) return;
    static const int widths[kTealWidths] = {4, 16, 32, 256};
    for (size_t r = 0; r < rows; r++) {
        const float* x = a + r * cols;
        for (int i = 0; i < cols; i++) teal_zeroed_ += x[i] == 0.f;
        teal_seen_ += (uint64_t)cols;
        for (int w = 0; w < kTealWidths; w++)
            for (int i = 0; i + widths[w] <= cols; i += widths[w]) {
                bool zero = true;
                for (int j = 0; zero && j < widths[w]; j++) zero = x[i + j] == 0.f;
                teal_blocks_[w]++;
                teal_zero_blocks_[w] += zero;
            }
    }
}

std::string Transformer::teal_report() const {
    char buf[320];
    if (!teal_seen_) { std::snprintf(buf, sizeof buf, "teal P=%.2f (no statistics: set LB_TEAL_STATS=1)", teal_p_); return buf; }
    auto pc = [](uint64_t a, uint64_t b) { return b ? 100.0 * (double)a / (double)b : 0.0; };
    std::snprintf(buf, sizeof buf, "teal P=%.2f: zeroed %.2f%% of down_proj inputs; entirely zero aligned blocks: width 4 %.4f%%, 16 %.6f%%, 32 %.6f%%, 256 %.6f%% (of %llu width-16 blocks: %llu zero)",
                  teal_p_, pc(teal_zeroed_, teal_seen_), pc(teal_zero_blocks_[0], teal_blocks_[0]), pc(teal_zero_blocks_[1], teal_blocks_[1]),
                  pc(teal_zero_blocks_[2], teal_blocks_[2]), pc(teal_zero_blocks_[3], teal_blocks_[3]), (unsigned long long)teal_blocks_[1],
                  (unsigned long long)teal_zero_blocks_[1]);
    return buf;
}

void Transformer::attention(int layer, const float* q, int T, int start, float* out) {
    const int H = cfg_.num_heads, KVH = cfg_.num_kv_heads, hd = cfg_.head_dim;
    const int group = H / KVH;
    const float scale = cfg_.attention_scale();
    const bool i8 = kv_.mode == KvMode::Int8;
    static const bool old_attn = lb::env_get("ATTN_OLD") != nullptr;   // A/B switch: the per-head float x int8 reference kernel
    static const bool attn_check = lb::env_get("ATTN_CHECK") != nullptr;   // debug: new kernel vs old kernel vs fp64 reference on the real q/KV (stderr)
    static const double attn_jitter = lb::env_get("ATTN_JITTER") ? std::atof(lb::env_get("ATTN_JITTER")) : 0.0;   // debug: old kernel + relative noise of this size (noise control)
    static const bool gqa256_ = lb::env_get("ATTN_GQA256") && std::atoi(lb::env_get("ATTN_GQA256")) != 0;   // near-identical (online-softmax) kernel, opt-in
    static const bool exact256 = !lb::env_get("ATTN_EXACT") || std::atoi(lb::env_get("ATTN_EXACT")) != 0;   // bit-identical head-sharing kernel for prefill-sized T   // exp_42: head_dim 256 grouped-query kernel (A/B switch)
    const bool gqa_ok = i8 && ((hd == 128 && kv_.nb == 8) || (hd == 256 && kv_.nb == 16 && gqa256_)) && (group == 1 || group == 2 || group == 4 || group == 8) && cpu_has_f16c_fma();
    if (gqa_ok && !old_attn && !attn_force_old_) {
        attention_gqa(layer, q, T, start, out);
        if (attn_check) {
            std::vector<float> oo((size_t)T * H * hd);
            attn_force_old_ = true; attention(layer, q, T, start, oo.data()); attn_force_old_ = false;
            double wn = 0, wo = 0, wno = 0, sn = 0, so = 0; long cnt = 0;
            const int stride = T > 8 ? 7 : 1;
            for (int t = 0; t < T; t += stride) for (int h = 0; h < H; h++) {
                const int kvh = h / group, pos = start + t;
                const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
                std::vector<double> scd(pos + 1), ref(hd, 0.0);
                double mx = -1e300;
                for (int j = 0; j <= pos; j++) {
                    double d = 0;
                    for (int b = 0; b < kv_.nb; b++) for (int i = 0; i < hd / kv_.nb; i++) { const int c = b * (hd / kv_.nb) + i; d += (double)q[((size_t)t * H + h) * hd + c] * ((double)kv_.k8[(base + j) * hd + c] * (double)kv_.ks[(base + j) * kv_.nb + b]); }
                    scd[j] = d * (double)scale; mx = std::max(mx, scd[j]);
                }
                double sum = 0;
                for (int j = 0; j <= pos; j++) { scd[j] = std::exp(scd[j] - mx); sum += scd[j]; }
                for (int j = 0; j <= pos; j++) for (int b = 0; b < kv_.nb; b++) for (int i = 0; i < hd / kv_.nb; i++) { const int c = b * (hd / kv_.nb) + i; ref[c] += scd[j] / sum * ((double)kv_.v8[(base + j) * hd + c] * (double)kv_.vs[(base + j) * kv_.nb + b]); }
                double en = 0, eo = 0, eno = 0, nr = 0;
                const float* xn = out + ((size_t)t * H + h) * hd; const float* xo = oo.data() + ((size_t)t * H + h) * hd;
                for (int c = 0; c < hd; c++) { en += (xn[c] - ref[c]) * (xn[c] - ref[c]); eo += (xo[c] - ref[c]) * (xo[c] - ref[c]); eno += (double)(xn[c] - xo[c]) * (xn[c] - xo[c]); nr += ref[c] * ref[c]; }
                nr = std::sqrt(nr) + 1e-30;
                wn = std::max(wn, std::sqrt(en) / nr); wo = std::max(wo, std::sqrt(eo) / nr); wno = std::max(wno, std::sqrt(eno) / nr);
                sn += std::sqrt(en) / nr; so += std::sqrt(eo) / nr; cnt++;
            }
            std::fprintf(stderr, "[attn-check] layer %d T %d start %d: rel L2 err vs fp64 new worst %.3g mean %.3g | old worst %.3g mean %.3g | new-vs-old worst %.3g\n", layer, T, start, wn, sn / cnt, wo, so / cnt, wno);
        }
        return;
    }
    // v7b (VELTRA_V7B_ATTN=0 restores the paths below): head-sharing kernel at EVERY T.  One task = up to sg consecutive query heads of one (token, KV head).
    // sg is picked per pass to minimise rounds * task cost on this pool (relative single-thread kernel cost of 1 / 2 / 4 heads = 100 / 140 / 240, measured on Zen 2).
    // Every head is computed completely by one thread with the arithmetic of the generic path, so neither sg nor the thread count can change a bit.
    static const bool v7b_attn = !lb::env_get("V7B_ATTN") || std::atoi(lb::env_get("V7B_ATTN")) != 0;
    if (v7b_attn && !old_attn && exact256 && i8 && hd == 256 && kv_.nb == 16 && group >= 1 && group <= 16 && H == group * KVH && !attn_force_old_ && attn_jitter == 0.0 && cpu_has_f16c_fma()) {
        const int nthr = std::max(1, pool_.size());
        int sg = 1;
        long best = -1;
        for (int c : {4, 2, 1}) {
            const long ntask = (long)T * KVH * ((group + c - 1) / c);
            const long cost = ((ntask + nthr - 1) / nthr) * (c == 4 ? 240 : c == 2 ? 140 : 100);
            if (best < 0 || cost < best) { best = cost; sg = c; }
        }
        const int nsub = (group + sg - 1) / sg;
        const int per = KVH * nsub;
        pool_.run(T * per, [&](int ti) {
            const int t = T - 1 - ti / per, r = ti % per, g = r / nsub, h0 = (r % nsub) * sg;   // longest contexts first
            const int nh = std::min(sg, group - h0);
            const size_t head = (size_t)t * H + (size_t)g * group + h0;
            static thread_local std::vector<float> scr;
            const size_t base = ((size_t)layer * KVH + g) * kv_.max_seq;
            attn_v7b_hd256(nh, q + head * 256, &kv_.k8[base * 256], &kv_.ks[base * 16], &kv_.v8[base * 256], &kv_.vs[base * 16], start + t + 1, scale, out + head * 256, scr);
        });
        return;
    }
    if (exact256 && T >= 8 && i8 && hd == 256 && kv_.nb == 16 && group <= 8 && !attn_force_old_ && attn_jitter == 0.0 && cpu_has_f16c_fma()) {
        pool_.run(T * KVH, [&](int ti) {
            const int g = ti % KVH, t = T - 1 - ti / KVH, pos = start + t;   // longest contexts first
            static thread_local std::vector<float> scr;
            const size_t base = ((size_t)layer * KVH + g) * kv_.max_seq;
            attn_exact_hd256(group, q + ((size_t)t * H + (size_t)g * group) * 256, &kv_.k8[base * 256], &kv_.ks[base * 16], &kv_.v8[base * 256], &kv_.vs[base * 16], pos + 1, scale,
                             out + ((size_t)t * H + (size_t)g * group) * 256, scr);
        });
        return;
    }
    pool_.run(T * H, [&](int task) {
        const int t = task / H, h = task % H, kvh = h / group;
        const int pos = start + t;
        const float* qh = q + ((size_t)t * H + h) * hd;
        const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
        static thread_local std::vector<float> sc;
        sc.resize((size_t)pos + 1);
        for (int j = 0; j <= pos; j++) {
            if (i8) {
                const int nb = kv_.nb;
                sc[j] = (nb == 1 ? dot_f32_i8(qh, &kv_.k8[(base + j) * hd], hd) * kv_.ks[base + j]
                                 : dot_f32_i8_blocks(qh, &kv_.k8[(base + j) * hd], &kv_.ks[(base + j) * nb], hd / nb, hd)) * scale;
            }
            else {
                const float* kr = &kv_.kf[(base + j) * hd];
                float s = 0.f;
                for (int d = 0; d < hd; d++) s += qh[d] * kr[d];
                sc[j] = s * scale;
            }
        }
        softmax_inplace(sc.data(), pos + 1);
        float* oh = out + ((size_t)t * H + h) * hd;
        for (int d = 0; d < hd; d++) oh[d] = 0.f;
        for (int j = 0; j <= pos; j++) {
            if (i8) {
                const int nb = kv_.nb, bs = hd / nb;
                const int8_t* vr = &kv_.v8[(base + j) * hd];
                if (nb == 1) { const float w = sc[j] * kv_.vs[base + j]; for (int d = 0; d < hd; d++) oh[d] += w * (float)vr[d]; }
                else axpy_i8_blocks(oh, sc[j], vr, &kv_.vs[(base + j) * nb], bs, hd);
            } else {
                const float w = sc[j];
                const float* vr = &kv_.vf[(base + j) * hd];
                for (int d = 0; d < hd; d++) oh[d] += w * vr[d];
            }
        }
    });
    if (attn_jitter != 0.0 && !attn_force_old_) {   // noise control: deterministic pseudo-random relative perturbation of the old kernel output
        uint32_t hsh = 2166136261u ^ (uint32_t)layer;
        for (size_t i = 0; i < (size_t)T * H * hd; i++) { hsh = hsh * 1664525u + 1013904223u; out[i] *= 1.f + (float)(attn_jitter * ((hsh >> 8) * (1.0 / 8388608.0) - 1.0)); }
    }
}

void Transformer::attention_tree(int layer, const float* q, int T, int start, float* out) {
    const int H = cfg_.num_heads, KVH = cfg_.num_kv_heads, hd = cfg_.head_dim;
    const int group = H / KVH;
    const float scale = cfg_.attention_scale();
    const bool i8 = kv_.mode == KvMode::Int8;
    uint32_t anc[16] = {};
    int anc_cnt[16] = {};
    for (int t = 0; t < T; t++) {
        uint32_t m = 1u << t;
        if (tree_parent_[t] >= 0) m |= anc[tree_parent_[t]];
        anc[t] = m;
        anc_cnt[t] = __builtin_popcount(m);
    }
    pool_.run(T * H, [&](int task) {
        const int t = task / H, h = task % H, kvh = h / group;
        const float* qh = q + ((size_t)t * H + h) * hd;
        const size_t base = ((size_t)layer * KVH + kvh) * kv_.max_seq;
        const int n_ctx = start + anc_cnt[t];
        static thread_local std::vector<float> sc;
        static thread_local std::vector<int> slots;
        sc.resize((size_t)n_ctx);
        slots.resize((size_t)n_ctx);
        for (int j = 0; j < start; j++) slots[j] = j;
        int idx = start;
        for (int u = 0; u <= t; u++) if ((anc[t] >> u) & 1u) slots[idx++] = start + u;
        for (int s = 0; s < n_ctx; s++) {
            const int j = slots[s];
            if (i8) {
                const int nb = kv_.nb;
                sc[s] = (nb == 1 ? dot_f32_i8(qh, &kv_.k8[(base + j) * hd], hd) * kv_.ks[base + j]
                                 : dot_f32_i8_blocks(qh, &kv_.k8[(base + j) * hd], &kv_.ks[(base + j) * nb], hd / nb, hd)) * scale;
            } else {
                const float* kr = &kv_.kf[(base + j) * hd];
                float acc = 0.f;
                for (int d = 0; d < hd; d++) acc += qh[d] * kr[d];
                sc[s] = acc * scale;
            }
        }
        softmax_inplace(sc.data(), n_ctx);
        float* oh = out + ((size_t)t * H + h) * hd;
        for (int d = 0; d < hd; d++) oh[d] = 0.f;
        for (int s = 0; s < n_ctx; s++) {
            const int j = slots[s];
            if (i8) {
                const int nb = kv_.nb, bs = hd / nb;
                const int8_t* vr = &kv_.v8[(base + j) * hd];
                if (nb == 1) { const float w = sc[s] * kv_.vs[base + j]; for (int d = 0; d < hd; d++) oh[d] += w * (float)vr[d]; }
                else axpy_i8_blocks(oh, sc[s], vr, &kv_.vs[(base + j) * nb], bs, hd);
            } else {
                const float w = sc[s];
                const float* vr = &kv_.vf[(base + j) * hd];
                for (int d = 0; d < hd; d++) oh[d] += w * vr[d];
            }
        }
    });
}

// Grouped-query attention: one task handles the G query heads that share a KV head, so every K/V row is read and dequantised once for all of them.
// Positions are cut into fixed chunks of kCS (absolute boundaries, independent of T and the thread count -> batched == single-token, bit for bit),
// each chunk gives an online-softmax partial (max, sum, weighted V); partials are merged in chunk order. With few (token, kv-head) pairs the chunks run
// as separate tasks (flash-decoding style; the last finisher of a (token, kv-head) merges), otherwise one task walks all chunks of its (token, kv-head).
void Transformer::attention_gqa(int layer, const float* q, int T, int start, float* out) {
    const int H = cfg_.num_heads, KVH = cfg_.num_kv_heads, G = H / KVH;
    constexpr int kCS = 128;
    const int HD = cfg_.head_dim, NBK = kv_.nb, kPart = 16 + 8 * HD;   // head_dim 128 (nb 8) or 256 (nb 16)
    const float scale = cfg_.attention_scale();
    const int maxn = (start + T - 1) / kCS + 1;
    static const bool attn_kvbatch = !lb::env_get("ATTN_KVBATCH") || std::atoi(lb::env_get("ATTN_KVBATCH")) != 0;
    const int nfull = (start + 1) / kCS;
    const bool use_kvb = attn_kvbatch && T >= 2 && T <= 16 && nfull >= 1;
    const bool split = use_kvb || ((long)T * KVH < 4L * pool_.size() && maxn > 1);
    if (split) { attn_part_.resize((size_t)T * KVH * maxn * kPart); attn_cnt_.assign((size_t)T * KVH, 0); }
    auto chunk = [&](int t, int g, int c, float* part) {
        const int n = std::min(kCS, start + t + 1 - c * kCS);
        static thread_local std::vector<float> scr, qs;
        scr.resize((size_t)kCS * 8 + 32 * HD + 64);
        qs.resize((size_t)G * HD);
        const float* qh = q + ((size_t)t * H + (size_t)g * G) * HD;
        for (int i = 0; i < G * HD; i++) qs[i] = qh[i] * scale;
        const size_t base = ((size_t)layer * KVH + g) * kv_.max_seq + (size_t)c * kCS;
        attn_gqa_chunk_hd(HD, G, qs.data(), &kv_.k8[base * HD], &kv_.ks[base * NBK], &kv_.v8[base * HD], &kv_.vs[base * NBK], n, part, part + 8, part + 16, scr.data());
    };
    auto merge = [&](float* run, const float* p) {
        for (int h = 0; h < G; h++) {
            const float mn = std::max(run[h], p[h]);
            const float a1 = std::exp(run[h] - mn), a2 = std::exp(p[h] - mn);
            run[8 + h] = run[8 + h] * a1 + p[8 + h] * a2;
            run[h] = mn;
            float* ra = run + 16 + h * HD;
            const float* pa = p + 16 + h * HD;
            for (int d = 0; d < HD; d++) ra[d] = ra[d] * a1 + pa[d] * a2;
        }
    };
    auto finish = [&](int t, int g, const float* run) {
        for (int h = 0; h < G; h++) {
            const float inv = 1.f / run[8 + h];
            float* o = out + ((size_t)t * H + (size_t)g * G + h) * HD;
            for (int d = 0; d < HD; d++) o[d] = run[16 + h * HD + d] * inv;
        }
    };
    auto finish_if_last = [&](int t, int g) {
        const int tg = t * KVH + g, nc = (start + t) / kCS + 1;
        if (__atomic_add_fetch(&attn_cnt_[tg], 1, __ATOMIC_ACQ_REL) != nc) return;
        static thread_local std::vector<float> run;
        run.resize(kPart);
        std::memcpy(run.data(), &attn_part_[(size_t)tg * maxn * kPart], kPart * 4);
        for (int cc = 1; cc < nc; cc++) merge(run.data(), &attn_part_[((size_t)tg * maxn + cc) * kPart]);
        finish(t, g, run.data());
    };
    if (use_kvb) {
        const int nfull_tasks = KVH * nfull, tail_chunks = maxn - nfull;
        pool_.run(nfull_tasks + T * KVH * tail_chunks, [&](int ti) {
            if (ti < nfull_tasks) {
                const int c = ti % nfull, g = ti / nfull;
                const size_t base = ((size_t)layer * KVH + g) * kv_.max_seq + (size_t)c * kCS;
                static thread_local std::vector<float> scr, qs, m_b, l_b, a_b;
                const int bmax = std::min(8, T);
                scr.resize((size_t)bmax * kCS * 8 + 32 * HD + 64);
                qs.resize((size_t)bmax * G * HD);
                m_b.resize((size_t)bmax * 8); l_b.resize((size_t)bmax * 8);
                a_b.resize((size_t)bmax * G * HD);
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int bt = std::min(8, T - t0);
                    for (int dt = 0; dt < bt; dt++) {
                        const float* qh = q + ((size_t)(t0 + dt) * H + (size_t)g * G) * HD;
                        float* dst = &qs[(size_t)dt * G * HD];
                        for (int i = 0; i < G * HD; i++) dst[i] = qh[i] * scale;
                    }
                    attn_gqa_chunk_batch_hd(HD, G, bt, qs.data(), &kv_.k8[base * HD], &kv_.ks[base * NBK],
                                            &kv_.v8[base * HD], &kv_.vs[base * NBK], kCS,
                                            m_b.data(), l_b.data(), a_b.data(), scr.data());
                    for (int dt = 0; dt < bt; dt++) {
                        float* part = &attn_part_[((size_t)(t0 + dt) * KVH + g) * maxn * kPart + (size_t)c * kPart];
                        std::memcpy(part, &m_b[(size_t)dt * 8], 8 * 4);
                        std::memcpy(part + 8, &l_b[(size_t)dt * 8], 8 * 4);
                        std::memcpy(part + 16, &a_b[(size_t)dt * G * HD], (size_t)G * HD * 4);
                    }
                }
                for (int t = 0; t < T; t++) finish_if_last(t, g);
            } else {
                const int ri = ti - nfull_tasks;
                const int c = nfull + ri % tail_chunks, tg = ri / tail_chunks, g = tg % KVH, t = tg / KVH;
                const int nc = (start + t) / kCS + 1;
                if (c >= nc) return;
                chunk(t, g, c, &attn_part_[((size_t)tg * maxn + c) * kPart]);
                finish_if_last(t, g);
            }
        });
    } else if (split) {
        pool_.run(T * KVH * maxn, [&](int ti) {
            const int c = ti % maxn, tg = ti / maxn, g = tg % KVH, t = tg / KVH;
            const int nc = (start + t) / kCS + 1;
            if (c >= nc) return;
            chunk(t, g, c, &attn_part_[((size_t)tg * maxn + c) * kPart]);
            if (__atomic_add_fetch(&attn_cnt_[tg], 1, __ATOMIC_ACQ_REL) != nc) return;
            static thread_local std::vector<float> run;
            run.resize(kPart);
            std::memcpy(run.data(), &attn_part_[(size_t)tg * maxn * kPart], kPart * 4);
            for (int cc = 1; cc < nc; cc++) merge(run.data(), &attn_part_[((size_t)tg * maxn + cc) * kPart]);
            finish(t, g, run.data());
        });
    } else {
        pool_.run(T * KVH, [&](int ti) {
            const int g = ti % KVH, t = T - 1 - ti / KVH;   // longest contexts first
            const int nc = (start + t) / kCS + 1;
            static thread_local std::vector<float> run, part;
            run.resize(kPart); part.resize(kPart);
            chunk(t, g, 0, run.data());
            for (int c = 1; c < nc; c++) { chunk(t, g, c, part.data()); merge(run.data(), part.data()); }
            finish(t, g, run.data());
        });
    }
}

void Transformer::enable_int8_head() {
    if (head8p_) return;
    if (out_w_->dtype == DT_I8) {  // already int8 rows: use them directly with int8 activations (no copy)
        if (out_scale_f_.empty()) out_scale_f_.assign(cfg_.vocab_size, 1.f);
        head8p_ = (const int8_t*)out_w_->data;
        head8s_ = out_scale_f_.data();
        return;
    }
    if (!head8_.empty()) return;
    const int V = cfg_.vocab_size, H = cfg_.hidden_size;
    head8_.resize((size_t)V * H);
    head8_scale_.resize(V);
    const uint16_t* src = (const uint16_t*)out_w_->data;
    pool_.run((V + 255) / 256, [&](int ti) {
        const int r0 = ti * 256, r1 = std::min(V, r0 + 256);
        std::vector<float> row(H);
        for (int r = r0; r < r1; r++) {
            float mx = 0.f;
            for (int i = 0; i < H; i++) { row[i] = f16_to_f32(src[(size_t)r * H + i]); mx = std::max(mx, std::fabs(row[i])); }
            float sc = mx > 0.f ? mx / 127.f : 1.f;
            head8_scale_[r] = sc;
            for (int i = 0; i < H; i++) head8_[(size_t)r * H + i] = (int8_t)std::lrintf(row[i] / sc);
        }
    });
    head8p_ = head8_.data();
    head8s_ = head8_scale_.data();
}

void Transformer::set_draft_vocab(const std::vector<int>& ids) {
    draft_vocab_.clear();
    for (int id : ids) if (id >= 0 && id < cfg_.vocab_size) draft_vocab_.push_back(id);
    std::sort(draft_vocab_.begin(), draft_vocab_.end());
    draft_vocab_.erase(std::unique(draft_vocab_.begin(), draft_vocab_.end()), draft_vocab_.end());
}

void Transformer::set_head_vocab(const std::vector<int>& ids) {
    head_vocab_.clear();
    for (int id : ids) if (id >= 0 && id < cfg_.vocab_size) head_vocab_.push_back(id);
    std::sort(head_vocab_.begin(), head_vocab_.end());
    head_vocab_.erase(std::unique(head_vocab_.begin(), head_vocab_.end()), head_vocab_.end());
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void head4_dots_avx2(const uint8_t* w4, int rows, int hb, const int8_t* x, int32_t* out) {   // out[r] = sum_i n[r][i] * x[i] with n in 0..15
    const __m256i m0f = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        const uint8_t* p0 = w4 + (size_t)r * hb;
        for (int k = 0; k < hb; k += 32) {
            const __m256i xl = _mm256_loadu_si256((const __m256i*)(x + k)), xh = _mm256_loadu_si256((const __m256i*)(x + hb + k));
#define H4ROW(A, P) { const __m256i w = _mm256_loadu_si256((const __m256i*)((P) + k)); \
            const __m256i pp = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(w, m0f), xl), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0f), xh)); \
            A = _mm256_add_epi32(A, _mm256_madd_epi16(pp, ones)); }
            H4ROW(a0, p0) H4ROW(a1, p0 + hb) H4ROW(a2, p0 + 2 * (size_t)hb) H4ROW(a3, p0 + 3 * (size_t)hb)
#undef H4ROW
        }
        __m256i aa[4] = {a0, a1, a2, a3};
        for (int j = 0; j < 4; j++) {
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(aa[j]), _mm256_extracti128_si256(aa[j], 1));
            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
            out[r + j] = _mm_cvtsi128_si32(lo);
        }
    }
    for (; r < rows; r++) {
        __m256i a = _mm256_setzero_si256();
        const uint8_t* p0 = w4 + (size_t)r * hb;
        for (int k = 0; k < hb; k += 32) {
            const __m256i w = _mm256_loadu_si256((const __m256i*)(p0 + k));
            const __m256i pp = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(w, m0f), _mm256_loadu_si256((const __m256i*)(x + k))),
                                                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0f), _mm256_loadu_si256((const __m256i*)(x + hb + k))));
            a = _mm256_add_epi32(a, _mm256_madd_epi16(pp, ones));
        }
        __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
        lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
        out[r] = _mm_cvtsi128_si32(lo);
    }
}
// 2-bit asymmetric screening rows (see h2_ in transformer.h): est[r] = xs * (sum_g scale_g * (q_g . x_g) + min_g * xg[g]) + xos * rs[r] * (wo[r] . xo)
// xg[g] = sum of the int8 activations of group g; wo = exact int8 weights of the K outlier channels, xo = their int16 activations (K multiple of 16, may be 0).
__attribute__((target("avx2,fma,f16c")))
static void head2_dots_avx2(const uint8_t* w2, const uint16_t* sm, int rows, int H, const int8_t* x, const float* xg, float xs,
                            const int8_t* wo, const int16_t* xo, int K, float xos, const float* rsc, float* out) {
    const int NG = H / 128, hq = H / 4;
    const __m256i m3 = _mm256_set1_epi8(3), ones = _mm256_set1_epi16(1);
    for (int r = 0; r < rows; r++) {
        const uint8_t* p = w2 + (size_t)r * hq;
        const uint16_t* s = sm + (size_t)r * 2 * NG;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0;
        for (int g0 = 0; g0 < NG; g0 += 8) {
            const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + g0)));
            acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + NG + g0))), _mm256_loadu_ps(xg + g0), acc1);
            for (int j = 0; j < 8; j += 2) {
#define H2GRP(J, A) { const int g = g0 + (J); const __m256i w = _mm256_loadu_si256((const __m256i*)(p + (size_t)g * 32)); const int8_t* xx = x + (size_t)g * 128; \
                __m256i t = _mm256_maddubs_epi16(_mm256_and_si256(w, m3), _mm256_loadu_si256((const __m256i*)xx)); \
                t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 2), m3), _mm256_loadu_si256((const __m256i*)(xx + 32)))); \
                t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m3), _mm256_loadu_si256((const __m256i*)(xx + 64)))); \
                t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 6), m3), _mm256_loadu_si256((const __m256i*)(xx + 96)))); \
                A = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(t, ones)), _mm256_permutevar8x32_ps(sv, _mm256_set1_epi32(J)), A); }
                H2GRP(j, acc0) H2GRP(j + 1, acc1)
#undef H2GRP
            }
        }
        __m256 a = _mm256_mul_ps(_mm256_add_ps(acc0, acc1), _mm256_set1_ps(xs));
        if (K > 0) {
            __m256i io = _mm256_setzero_si256();
            const int8_t* pw = wo + (size_t)r * K;
            for (int k = 0; k < K; k += 16)
                io = _mm256_add_epi32(io, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(pw + k))), _mm256_loadu_si256((const __m256i*)(xo + k))));
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(io), _mm256_set1_ps(xos * (rsc ? rsc[r] : 1.f)), a);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
        out[r] = _mm_cvtss_f32(lo);
    }
}

// Prefetch one 2-bit row (all 8 cache lines of h2 + sm + wo).
static inline void prefetch_head2_row(const uint8_t* w2, const uint16_t* sm, const int8_t* wo, int hq, int NG, int K, int rn) {
    const uint8_t* pn = w2 + (size_t)rn * hq;
    for (int off = 0; off < 512; off += 64) _mm_prefetch((const char*)(pn + off), _MM_HINT_T0);
    _mm_prefetch((const char*)(sm + (size_t)rn * 2 * NG), _MM_HINT_T0);
    if (K > 0) _mm_prefetch((const char*)(wo + (size_t)rn * K), _MM_HINT_T0);
}

// Single-row 2-bit asymmetric scorer (shared by sparse Tl=1 and coalesced Tl>1 Stage-2 paths).
__attribute__((target("avx2,fma,f16c")))
static inline float head2_one_row_avx2(const uint8_t* w2, const uint16_t* sm, int r, int NG, int hq,
                                       const int8_t* x, const float* xg, float xs,
                                       const int8_t* wo, const int16_t* xo, int K, float xos, float rs) {
    const __m256i m3 = _mm256_set1_epi8(3), ones = _mm256_set1_epi16(1);
    const uint8_t* p = w2 + (size_t)r * hq;
    const uint16_t* s = sm + (size_t)r * 2 * NG;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0;
    for (int g0 = 0; g0 < NG; g0 += 8) {
        const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + g0)));
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + NG + g0))), _mm256_loadu_ps(xg + g0), acc1);
        for (int j = 0; j < 8; j += 2) {
#define H2RGRP(J, A) { const int g = g0 + (J); const __m256i w = _mm256_loadu_si256((const __m256i*)(p + (size_t)g * 32)); const int8_t* xx = x + (size_t)g * 128; \
            __m256i t = _mm256_maddubs_epi16(_mm256_and_si256(w, m3), _mm256_loadu_si256((const __m256i*)xx)); \
            t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 2), m3), _mm256_loadu_si256((const __m256i*)(xx + 32)))); \
            t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m3), _mm256_loadu_si256((const __m256i*)(xx + 64)))); \
            t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 6), m3), _mm256_loadu_si256((const __m256i*)(xx + 96)))); \
            A = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(t, ones)), _mm256_permutevar8x32_ps(sv, _mm256_set1_epi32(J)), A); }
            H2RGRP(j, acc0) H2RGRP(j + 1, acc1)
#undef H2RGRP
        }
    }
    __m256 a = _mm256_mul_ps(_mm256_add_ps(acc0, acc1), _mm256_set1_ps(xs));
    if (K > 0) {
        __m256i io = _mm256_setzero_si256();
        const int8_t* pw = wo + (size_t)r * K;
        for (int k = 0; k < K; k += 16)
            io = _mm256_add_epi32(io, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(pw + k))), _mm256_loadu_si256((const __m256i*)(xo + k))));
        a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(io), _mm256_set1_ps(xos * rs), a);
    }
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

// Sparse 2-bit asymmetric scorer for selected candidate row indices (identical arithmetic to head2_dots_avx2).
__attribute__((target("avx2,fma,f16c")))
static void head2_rows_avx2(const uint8_t* w2, const uint16_t* sm, const int* row_ids, int n_ids, int H, const int8_t* x, const float* xg, float xs,
                            const int8_t* wo, const int16_t* xo, int K, float xos, const float* rsc, float* out) {
    const int NG = H / 128, hq = H / 4;
    for (int idx = 0; idx < n_ids; idx++) {
        if (idx + 4 < n_ids) prefetch_head2_row(w2, sm, wo, hq, NG, K, row_ids[idx + 4]);
        const int r = row_ids[idx];
        out[idx] = head2_one_row_avx2(w2, sm, r, NG, hq, x, xg, xs, wo, xo, K, xos, rsc ? rsc[r] : 1.f);
    }
}

__attribute__((target("avx2")))
static void screen1_bins_avx2(const float* s, int n, float mx, float inv, int* bin, uint32_t* hist, int kBins) {
    const __m256 vmx = _mm256_set1_ps(mx), vinv = _mm256_set1_ps(inv);
    const __m256i v0 = _mm256_setzero_si256(), vmaxb = _mm256_set1_epi32(kBins - 1);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i b = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(vmx, _mm256_loadu_ps(s + i)), vinv));
        b = _mm256_min_epi32(vmaxb, _mm256_max_epi32(v0, b));
        _mm256_storeu_si256((__m256i*)(bin + i), b);
    }
    for (; i < n; i++) {
        int b = (int)((mx - s[i]) * inv);
        bin[i] = b < 0 ? 0 : (b >= kBins ? kBins - 1 : b);
    }
    for (int k = 0; k < n; k++) hist[(size_t)bin[k]]++;
}

__attribute__((target("avx2")))
static void screen1_collect_avx2(const int* bin, int r_start, int n, int cut, std::vector<int>& out) {
    const __m256i vc = _mm256_set1_epi32(cut);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int m = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_loadu_si256((const __m256i*)(bin + i)), vc))) & 255;
        while (m) {
            out.push_back(r_start + i + __builtin_ctz(m));
            m &= m - 1;
        }
    }
    for (; i < n; i++) if (bin[i] <= cut) out.push_back(r_start + i);
}

__attribute__((target("avx2")))
static void screen1_collect_f32_avx2(const float* s, int r_start, int n, float thr, std::vector<int>& out) {
    const __m256 vthr = _mm256_set1_ps(thr);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(s + i), vthr, _CMP_GE_OQ));
        while (m) {
            out.push_back(r_start + i + __builtin_ctz(m));
            m &= m - 1;
        }
    }
    for (; i < n; i++) if (s[i] >= thr) out.push_back(r_start + i);
}

__attribute__((target("avx2")))
static inline __m256 screen1_out_lookup_avx2(__m256i cur, const float* tbl, __m256 vsignbit) {
    const __m256i m = _mm256_srai_epi32(_mm256_slli_epi32(cur, 28), 31);
    const __m256i idx = _mm256_xor_si256(cur, m);
    const __m256 val = _mm256_permutevar8x32_ps(_mm256_load_ps(tbl), idx);
    return _mm256_xor_ps(val, _mm256_and_ps(_mm256_castsi256_ps(m), vsignbit));
}

__attribute__((target("avx2")))
static void screen1_score_hist_avx2(const int32_t* dt, int nr, const uint32_t* h1_out, const float* h1_alpha,
                                    float xs, const float (*out_lut)[16], int nout_g,
                                    float hi, float inv, int kBins, float* e, uint32_t* lh,
                                    float* mn_io, float* mx_io) {
    float mn = *mn_io, mx = *mx_io;
    int i = 0;
    if (nout_g == 8) {
        alignas(32) float tbl8[8][8];
        for (int g = 0; g < 8; g++) std::memcpy(tbl8[g], out_lut[g], 8 * sizeof(float));
        const __m256 vsignbit = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
        const __m256 vxs = _mm256_set1_ps(xs);
        const __m256 vhi = _mm256_set1_ps(hi), vinv = _mm256_set1_ps(inv);
        const __m256i vzero = _mm256_setzero_si256(), vmaxb = _mm256_set1_epi32(kBins - 1);
        __m256 vmn = _mm256_set1_ps(mn), vmx = _mm256_set1_ps(mx);
        for (; i + 8 <= nr; i += 8) {
            __m256i cur = _mm256_loadu_si256((const __m256i*)(h1_out + i));
            const __m256 v0 = screen1_out_lookup_avx2(cur, tbl8[0], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 v1 = screen1_out_lookup_avx2(cur, tbl8[1], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 s01 = _mm256_add_ps(v0, v1);
            const __m256 v2 = screen1_out_lookup_avx2(cur, tbl8[2], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 v3 = screen1_out_lookup_avx2(cur, tbl8[3], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 s0123 = _mm256_add_ps(s01, _mm256_add_ps(v2, v3));
            const __m256 v4 = screen1_out_lookup_avx2(cur, tbl8[4], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 v5 = screen1_out_lookup_avx2(cur, tbl8[5], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 s45 = _mm256_add_ps(v4, v5);
            const __m256 v6 = screen1_out_lookup_avx2(cur, tbl8[6], vsignbit); cur = _mm256_srli_epi32(cur, 4);
            const __m256 v7 = screen1_out_lookup_avx2(cur, tbl8[7], vsignbit);
            const __m256 od = _mm256_add_ps(s0123, _mm256_add_ps(s45, _mm256_add_ps(v6, v7)));
            const __m256 dtf = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dt + i)));
            const __m256 raw = _mm256_add_ps(_mm256_mul_ps(dtf, vxs), od);
            const __m256 vv = _mm256_mul_ps(raw, _mm256_loadu_ps(h1_alpha + i));
            _mm256_storeu_ps(e + i, vv);
            vmn = _mm256_min_ps(vmn, vv);
            vmx = _mm256_max_ps(vmx, vv);
            __m256i vb = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(vhi, vv), vinv));
            vb = _mm256_min_epi32(vmaxb, _mm256_max_epi32(vzero, vb));
            alignas(32) int32_t bb[8];
            _mm256_store_si256((__m256i*)bb, vb);
            for (int k = 0; k < 8; k++) lh[bb[k]]++;
        }
        alignas(32) float mn8[8], mx8[8];
        _mm256_store_ps(mn8, vmn);
        _mm256_store_ps(mx8, vmx);
        for (int k = 0; k < 8; k++) { mn = std::min(mn, mn8[k]); mx = std::max(mx, mx8[k]); }
    }
    for (; i < nr; i++) {
        const uint32_t ob = h1_out[i];
        float od = 0.f;
        if (nout_g == 8) {
            od = ((out_lut[0][ob & 15u] + out_lut[1][(ob >> 4) & 15u]) +
                  (out_lut[2][(ob >> 8) & 15u] + out_lut[3][(ob >> 12) & 15u])) +
                 ((out_lut[4][(ob >> 16) & 15u] + out_lut[5][(ob >> 20) & 15u]) +
                  (out_lut[6][(ob >> 24) & 15u] + out_lut[7][ob >> 28]));
        } else {
            for (int g = 0; g < nout_g; g++) od += out_lut[g][(ob >> (4 * g)) & 15u];
        }
        const float v = ((float)dt[i] * xs + od) * h1_alpha[i];
        e[i] = v;
        mn = v < mn ? v : mn;
        mx = v > mx ? v : mx;
        int b = (int)((hi - v) * inv);
        if (b < 0) b = 0; else if (b >= kBins) b = kBins - 1;
        lh[b]++;
    }
    *mn_io = mn;
    *mx_io = mx;
}

static inline void pack_h1_row_to_blk(const int8_t* w, int H, int ri, uint8_t* blk) {
    const int pairs = H / 8;
    for (int p = 0; p < pairs; p++) {
        const int8_t* wp = w + (size_t)p * 8;
        uint8_t b = 0;
        b |= (uint8_t)((wp[0] >= 0) << 0);
        b |= (uint8_t)((wp[1] >= 0) << 1);
        b |= (uint8_t)((wp[2] >= 0) << 2);
        b |= (uint8_t)((wp[3] >= 0) << 3);
        b |= (uint8_t)((wp[4] >= 0) << 4);
        b |= (uint8_t)((wp[5] >= 0) << 5);
        b |= (uint8_t)((wp[6] >= 0) << 6);
        b |= (uint8_t)((wp[7] >= 0) << 7);
        blk[(size_t)p * kRowBlock + ri] = b;
    }
}
#endif

void Transformer::enable_screen_head(int bits) {
    if (screen_head_) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (out_w_->dtype != DT_I8 || head8p_ || !cpu_has_f16c_fma()) return;
    const int V = cfg_.vocab_size, H = cfg_.hidden_size, hb = H / 2;
    if (H % 64 != 0 || H > 4096) return;
    if (bits == 2 && H % 1024 != 0) bits = 4;
    screen_bits_ = bits == 2 ? 2 : 4;
    h4_eps_.resize(V); h4_wn_.resize(V);
    const int8_t* w8 = (const int8_t*)out_w_->data;
    if (screen_bits_ == 2) {
        const int NG = H / 128, hq = H / 4;
        int K = 32;
        if (const char* e = lb::env_get("SCREEN2_K")) K = std::max(0, std::min(256, std::atoi(e))) / 16 * 16;
        K = std::min(K, H / 2);
        screen2_k_ = K;
        bool bias_fix = true;
        if (const char* e = lb::env_get("SCREEN2_BIAS")) bias_fix = e[0] != '0';
        std::vector<uint8_t> isout(H, 0);
        {
            std::vector<float> norm_score(H, 1.f);
            if (!out_norm_.empty()) {
                for (int i = 0; i < H; i++) norm_score[i] = std::fabs(out_norm_[i]);
            } else if (!hc_mixer_.norm.empty()) {
                const int C = cfg_.hc_count;
                for (int i = 0; i < H; i++) {
                    float s = 0.f;
                    for (int c = 0; c < C; c++) s += std::fabs(hc_mixer_.norm[(size_t)c * H + i]);
                    norm_score[i] = s / (float)C;
                }
            }
            std::vector<int> ord(H);
            for (int i = 0; i < H; i++) ord[i] = i;
            std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return norm_score[x] > norm_score[y]; });
            h2_ch_.assign(ord.begin(), ord.begin() + K);
            std::sort(h2_ch_.begin(), h2_ch_.end());
            for (int c : h2_ch_) isout[c] = 1;
        }
        h2_.assign((size_t)V * hq, 0);
        h2_sm_.assign((size_t)V * 2 * NG, 0);
        h2o_.assign((size_t)V * std::max(K, 1), 0);
        const bool want_s1 = !(lb::env_get("SCREEN1_OFF") && std::atoi(lb::env_get("SCREEN1_OFF")) != 0);
        screen1_k1_ = lb::env_get("SCREEN1_K1") ? std::clamp(std::atoi(lb::env_get("SCREEN1_K1")), 256, V) : std::min(8192, V);
        screen1_k2_ = lb::env_get("SCREEN1_K2") ? std::clamp(std::atoi(lb::env_get("SCREEN1_K2")), 16, screen1_k1_) : std::min(128, screen1_k1_);
        screen1_mtp_k1_ = lb::env_get("MTP_K1") ? std::clamp(std::atoi(lb::env_get("MTP_K1")), 256, V) : std::min(1024, V);
        screen1_mtp_k2_ = lb::env_get("MTP_K2") ? std::clamp(std::atoi(lb::env_get("MTP_K2")), 16, screen1_mtp_k1_) : std::min(64, screen1_mtp_k1_);
        int mtp_v = lb::env_get("MTP_SCREEN_V") ? std::atoi(lb::env_get("MTP_SCREEN_V")) : 32768;
        screen1_mtp_v_ = (mtp_v > 0 && mtp_v < V) ? std::max(256, mtp_v & ~255) : 0;
        const bool build_s1 = want_s1 && K <= 32 && V > screen1_k1_ && V > screen1_mtp_k1_ && (H % 128) == 0;
        if (build_s1) {
            h1_lut_.assign(packed_weight_bytes(V, H), 0);
            h1_out_.assign((size_t)V, 0u);
            h1_alpha_.assign((size_t)V, 0.f);
        }
        pool_.run((V + 255) / 256, [&](int ti) {
            const int r0 = ti * 256, r1 = std::min(V, r0 + 256);
            std::vector<uint8_t> h1blk(build_s1 ? (size_t)(H / 8) * kRowBlock : 0, 0);
            for (int r = r0; r < r1; r++) {
                const int8_t* w = w8 + (size_t)r * H;
                const float rs = out_scale_f_.empty() ? 1.f : out_scale_f_[r];
                if (build_s1) {
                    double sa = 0.0;
                    for (int i = 0; i < H; i++) sa += std::abs((int)w[i]);
                    h1_alpha_[r] = (float)(sa / (double)H) * rs;
                    uint32_t ob = 0;
                    for (int k = 0; k < K; k++) if (w[h2_ch_[k]] >= 0) ob |= (1u << k);
                    h1_out_[r] = ob;
                    const int ri = r & (kRowBlock - 1);
                    if (ri == 0) std::memset(h1blk.data(), 0, h1blk.size());
                    pack_h1_row_to_blk(w, H, ri, h1blk.data());
                    if (ri == kRowBlock - 1 || r + 1 == r1) {
                        const size_t blk_bytes = h1blk.size();
                        std::memcpy(&h1_lut_[(size_t)(r / kRowBlock) * blk_bytes], h1blk.data(), blk_bytes);
                    }
                }
                double ww = 0.0, res = 0.0;
                uint8_t* o = &h2_[(size_t)r * hq];
                uint16_t* sm = &h2_sm_[(size_t)r * 2 * NG];
                for (int k = 0; k < K; k++) h2o_[(size_t)r * K + k] = w[h2_ch_[k]];
                for (int i = 0; i < H; i++) ww += (double)w[i] * w[i];
                for (int g = 0; g < NG; g++) {
                    const int8_t* wg = w + g * 128;
                    const uint8_t* og = &isout[g * 128];
                    float lo = 127.f, hi = -128.f, mean = 0.f, var = 0.f;
                    int n = 0;
                    for (int i = 0; i < 128; i++) if (!og[i]) { const float v = wg[i]; lo = std::min(lo, v); hi = std::max(hi, v); mean += v; n++; }
                    uint8_t bq[128] = {0};
                    if (n == 0) { sm[g] = 0; sm[NG + g] = 0; for (int jj = 0; jj < 32; jj++) o[g * 32 + jj] = 0; continue; }
                    mean /= (float)n;
                    for (int i = 0; i < 128; i++) if (!og[i]) var += (wg[i] - mean) * (wg[i] - mean);
                    const float sd = std::sqrt(var / (float)n);
                    // asym 4-level grid over the non-outlier channels: two starts (min/max, mean +- 1.5 sd), alternating assign / least-squares (scale, min) refits;
                    // the f16-rounded result with the smallest squared error wins (codes re-assigned on the rounded grid = the residual the kernel really sees)
                    double best = 1e300; uint16_t bs = 0, bm = 0;
                    for (int start = 0; start < 2; start++) {
                        float m = start == 0 ? lo : std::max(lo, mean - 1.5f * sd), sc = start == 0 ? (hi - lo) / 3.f : (std::min(hi, mean + 1.5f * sd) - m) / 3.f;
                        uint8_t q[128] = {0};
                        for (int it = 0; it < 6 && sc > 0.f; it++) {
                            double sq = 0, sqq = 0, sw = 0, sqw = 0;
                            for (int i = 0; i < 128; i++) {
                                if (og[i]) continue;
                                const int qq = std::max(0, std::min(3, (int)std::lrintf((wg[i] - m) / sc)));
                                sq += qq; sqq += qq * qq; sw += wg[i]; sqw += (double)qq * wg[i];
                            }
                            const double det = n * sqq - sq * sq;
                            if (det <= 0) break;
                            const double s2 = (n * sqw - sq * sw) / det;
                            if (s2 <= 0) break;
                            sc = (float)s2; m = (float)((sw - s2 * sq) / n);
                        }
                        if (!(sc > 0.f)) { sc = 0.f; m = mean; }
                        const uint16_t hs = f32_to_f16(sc * rs), hm = f32_to_f16(m * rs);
                        const float scr = f16_to_f32(hs) / rs, mr = f16_to_f32(hm) / rs;
                        double e = 0.0;
                        for (int i = 0; i < 128; i++) {
                            if (og[i]) { q[i] = 0; continue; }
                            const int qq = scr > 0.f ? std::max(0, std::min(3, (int)std::lrintf((wg[i] - mr) / scr))) : 0;
                            q[i] = (uint8_t)qq;
                            const double d = wg[i] - (mr + scr * qq);
                            e += d * d;
                        }
                        if (e < best) { best = e; bs = hs; bm = hm; std::memcpy(bq, q, 128); }
                    }
                    res += best;
                    sm[g] = bs; sm[NG + g] = bm;
                    for (int jj = 0; jj < 32; jj++) o[g * 32 + jj] = (uint8_t)(bq[jj] | (bq[jj + 32] << 2) | (bq[jj + 64] << 4) | (bq[jj + 96] << 6));
                }
                if (bias_fix) {
                    // Least-squares residuals are orthogonal to the fit, so w.w_hat = |w_hat|^2 < |w|^2: for a hidden state ALIGNED with the row (exactly the rows near
                    // the top) x.w_hat underestimates x.w by |d|^2 / |w_hat|^2 (~10 % for 2 bits). Scale the row's grid by c = |w|^2 / (w.w_hat): unbiased along w,
                    // the residual for random directions grows by sqrt(c) (accounted for in eps below).
                    auto code = [&](int g, int i) { return (o[g * 32 + (i & 31)] >> (2 * (i >> 5))) & 3; };
                    double dww = 0.0, dwh = 0.0;
                    for (int g = 0; g < NG; g++) {
                        const float sc = f16_to_f32(sm[g]) / rs, mn = f16_to_f32(sm[NG + g]) / rs;
                        for (int i = 0; i < 128; i++) if (!isout[g * 128 + i]) { const double v = w[g * 128 + i], wh = mn + sc * code(g, i); dww += v * v; dwh += v * wh; }
                    }
                    const double c = dwh > 0.0 ? dww / dwh : 1.0;
                    res = 0.0;
                    for (int g = 0; g < NG; g++) {
                        sm[g] = f32_to_f16((float)(f16_to_f32(sm[g]) * c)); sm[NG + g] = f32_to_f16((float)(f16_to_f32(sm[NG + g]) * c));
                        const float sc = f16_to_f32(sm[g]) / rs, mn = f16_to_f32(sm[NG + g]) / rs;
                        for (int i = 0; i < 128; i++) if (!isout[g * 128 + i]) { const double d = w[g * 128 + i] - (mn + sc * code(g, i)); res += d * d; }
                    }
                }
                h4_eps_[r] = rs * (float)std::sqrt(res / (H - K));
                h4_wn_[r] = rs * (float)std::sqrt(ww / H);
            }
        });
        if (build_s1) {
            double sa_sum = 0.0;
            for (int r = 0; r < V; r++) sa_sum += (double)h1_alpha_[r];
            h1_alpha_mean_ = V > 0 ? (float)(sa_sum / (double)V) : 0.f;
        }
        screen1_on_ = build_s1;
        screen_head_ = true;
        return;
    }
    h4_.assign((size_t)V * hb, 0);
    h4_step_.resize(V);
    pool_.run((V + 255) / 256, [&](int ti) {
        const int r0 = ti * 256, r1 = std::min(V, r0 + 256);
        for (int r = r0; r < r1; r++) {
            const int8_t* w = w8 + (size_t)r * H;
            int amax = 0;
            double ww = 0.0;
            for (int i = 0; i < H; i++) { amax = std::max(amax, std::abs((int)w[i])); ww += (double)w[i] * w[i]; }
            const float step = amax > 0 ? (float)amax / 7.f : 1.f;
            double res = 0.0;
            uint8_t* o = &h4_[(size_t)r * hb];
            int q[4096];
            for (int i = 0; i < H; i++) {
                const int qq = std::max(-7, std::min(7, (int)std::lrintf((float)w[i] / step)));
                q[i] = qq + 8;
                const double d = (double)w[i] - (double)qq * step;
                res += d * d;
            }
            for (int jj = 0; jj < hb; jj++) o[jj] = (uint8_t)(q[jj] | (q[jj + hb] << 4));
            const float rs = out_scale_f_.empty() ? 1.f : out_scale_f_[r];
            h4_step_[r] = rs * step;
            h4_eps_[r] = rs * (float)std::sqrt(res / H);
            h4_wn_[r] = rs * (float)std::sqrt(ww / H);
        }
    });
    screen_head_ = true;
#else
    (void)bits;
#endif
}

void Transformer::screen_prep(const float* x, ScreenX* sx) const {
    const int H = cfg_.hidden_size;
    sx->xq.resize(H);
    if (screen_bits_ == 2) {   // outlier channels: int16 activations, scored exactly; the rest: int8 with its own (much finer) scale
        const int K = screen2_k_, NG = H / 128;
        sx->xo.assign(std::max(K, 16), 0);
        sx->xo_f.resize(K);
        float mo = 0.f, mx = 0.f;
        double ss = 0.0, dd = 0.0;
        std::vector<uint8_t> isout(H, 0);
        for (int k = 0; k < K; k++) { const int c = h2_ch_[k]; isout[c] = 1; sx->xo_f[k] = x[c]; mo = std::max(mo, std::fabs(x[c])); }
        for (int i = 0; i < H; i++) if (!isout[i]) { mx = std::max(mx, std::fabs(x[i])); ss += (double)x[i] * x[i]; }
        sx->xos = mo > 0.f ? mo / 32767.f : 1.f;
        for (int k = 0; k < K; k++) {
            const float v = x[h2_ch_[k]];
            const int q = std::max(-32767, std::min(32767, (int)std::lrintf(v / sx->xos)));
            sx->xo[k] = (int16_t)q;
            const double d = v - (double)q * sx->xos;
            dd += d * d;
        }
        sx->xs = mx > 0.f ? mx / 127.f : 1.f;
        for (int i = 0; i < H; i++) {
            if (isout[i]) { sx->xq[i] = 0; continue; }
            const int q = (int)std::lrintf(x[i] / sx->xs);
            sx->xq[i] = (int8_t)q;
            const double d = x[i] - (double)q * sx->xs;
            dd += d * d;
        }
        sx->sumx = 0; sx->xn = (float)std::sqrt(ss); sx->dxn = (float)std::sqrt(dd);
        sx->xg.assign(NG, 0.f);
        for (int g = 0; g < NG; g++) { int32_t t = 0; for (int i = 0; i < 128; i++) t += sx->xq[g * 128 + i]; sx->xg[g] = (float)t; }
        return;
    }
    float mx = 0.f;
    double ss = 0.0;
    for (int i = 0; i < H; i++) { mx = std::max(mx, std::fabs(x[i])); ss += (double)x[i] * x[i]; }
    sx->xs = mx > 0.f ? mx / 127.f : 1.f;
    int32_t sumx = 0;
    double dd = 0.0;
    for (int i = 0; i < H; i++) { const int q = (int)std::lrintf(x[i] / sx->xs); sx->xq[i] = (int8_t)q; sumx += q; const double d = x[i] - (double)q * sx->xs; dd += d * d; }
    sx->sumx = sumx; sx->xn = (float)std::sqrt(ss); sx->dxn = (float)std::sqrt(dd);
}

void Transformer::screen_chunk(int r0, int r1, const ScreenX& sx, float* est) const {
#if defined(__x86_64__) || defined(_M_X64)
    const int H = cfg_.hidden_size;
    if (screen_bits_ == 2) {
        const int NG = H / 128;
        head2_dots_avx2(&h2_[(size_t)r0 * (H / 4)], &h2_sm_[(size_t)r0 * 2 * NG], r1 - r0, H, sx.xq.data(), sx.xg.data(), sx.xs,
                        h2o_.data() + (size_t)r0 * screen2_k_, sx.xo.data(), screen2_k_, sx.xos, out_scale_f_.empty() ? nullptr : out_scale_f_.data() + r0, est);
        return;
    }
    int32_t buf[256];
    head4_dots_avx2(&h4_[(size_t)r0 * (H / 2)], r1 - r0, H / 2, sx.xq.data(), buf);
    for (int r = r0; r < r1; r++) est[r - r0] = (float)(buf[r - r0] - 8 * sx.sumx) * h4_step_[r] * sx.xs;
#else
    (void)r0; (void)r1; (void)sx; (void)est;
#endif
}

void Transformer::screen_estimate(const float* hidden, float* est, float* sigma) {
    if (!screen_head_) fail("screen_estimate needs --screen-head");
    const int V = cfg_.vocab_size;
    ScreenX sx;
    screen_prep(hidden, &sx);
    pool_.run((V + 255) / 256, [&](int ti) {
        const int r0 = ti * 256, r1 = std::min(V, r0 + 256);
        screen_chunk(r0, r1, sx, est + r0);
        for (int r = r0; r < r1; r++) { const float a = sx.xn * h4_eps_[r], b = sx.dxn * h4_wn_[r]; sigma[r] = std::sqrt(a * a + b * b); }
    });
}

// 2-level screen core: Stage 1 (1a 1-bit sign scan over all V, shared across Tl) -> top-K1 histogram ->
// Stage 2 (sparse 2-bit rescore over K1) -> top-K2 -> Stage 3 (exact int8 dot products).
void Transformer::screen_2lvl_run(const float* hidden, int Tl, const int* cand, float* logits_out,
                                  std::vector<int>* s3_ids, std::vector<float>* s3_vals, bool count_dg, int k1, int k2,
                                  int v_limit, const std::vector<int>* extra_ids, int* argmax_out) {
#if defined(__x86_64__) || defined(_M_X64)
    const int V = cfg_.vocab_size, H = cfg_.hidden_size, K = screen2_k_;
    const int Vs = (v_limit > 0 && v_limit < V) ? std::max(256, v_limit & ~255) : V;
    if (Tl < 1 || Tl > kMaxBatch) fail("screen_2lvl_run: invalid batch size");
    const size_t lutTok = lut_bytes_per_token(H);
    std::vector<ScreenX> sx(Tl);
    AlignedVec<int8_t> luts((size_t)Tl * lutTok);
    const int nout_g = (K + 3) / 4;
    alignas(64) float out_lut[kMaxBatch][8][16];
    auto prep_tok = [&](int t) {
        screen_prep(hidden + (size_t)t * H, &sx[t]);
        build_luts(sx[t].xq.data(), H, &luts[(size_t)t * lutTok], false);
        for (int g = 0; g < nout_g; g++) {
            for (int m = 0; m < 16; m++) {
                float s = 0.f;
                for (int j = 0; j < 4; j++) {
                    const int k = 4 * g + j;
                    if (k < K) s += ((m >> j) & 1) ? sx[t].xo_f[k] : -sx[t].xo_f[k];
                }
                out_lut[t][g][m] = s;
            }
        }
    };
    if (Tl > 1 && pool_.size() > 1) pool_.run(Tl, prep_tok);
    else for (int t = 0; t < Tl; t++) prep_tok(t);

    constexpr int kBins = 2048;
    if (g_headprof.on) g_headprof.passes++;
    const double hp_prep = g_headprof.on ? HeadProf::now() : 0.0;
    float hi_est[kMaxBatch], inv_est[kMaxBatch];
    for (int t = 0; t < Tl; t++) {
        double ss_all = (double)sx[t].xn * sx[t].xn;
        for (float v : sx[t].xo_f) ss_all += (double)v * v;
        const float norm_all = (float)std::sqrt(ss_all);
        const float sig = std::max(1e-6f, norm_all * (h1_alpha_mean_ > 0.f ? h1_alpha_mean_ : 1.f));
        hi_est[t] = 16.f * sig;
        const float lo = -8.f * sig;
        inv_est[t] = (kBins - 1) / (hi_est[t] - lo);
    }

    if (count_dg) {
        if (Tl == 1) dgs().head_scr1++;
        else dgs().head_scrN++;
        dg_switch(DG_HEAD_SCR);
    }
    scr_est_.resize((size_t)Tl * Vs);
    const int nblk_total = (Vs + 255) / 256;
    const int ntask = std::min(nblk_total, std::max(1, pool_.size()));
    const size_t block_lut_stride = (size_t)(H / 8) * kRowBlock;
    std::vector<float> tmin((size_t)ntask * Tl, 1e30f), tmax((size_t)ntask * Tl, -1e30f);
    const size_t lhist_sz = (size_t)ntask * Tl * kBins;
    if (scr_lhist_.size() < lhist_sz) scr_lhist_.resize(lhist_sz);
    if (g_headprof.on) { g_headprof.prep += HeadProf::now() - hp_prep; }
    const double hp_s1 = g_headprof.on ? HeadProf::now() : 0.0;
    pool_.run(ntask, [&](int ti) {
        std::memset(&scr_lhist_[(size_t)ti * Tl * kBins], 0, (size_t)Tl * kBins * sizeof(uint32_t));
        const int b0 = (ti * nblk_total) / ntask, b1 = ((ti + 1) * nblk_total) / ntask;
        alignas(64) int32_t dot_chunk[kMaxBatch * 256];
        float lmn[kMaxBatch], lmx[kMaxBatch];
        for (int t = 0; t < Tl; t++) { lmn[t] = 1e30f; lmx[t] = -1e30f; }
        for (int blk = b0; blk < b1; blk++) {
            const int r0 = blk * 256, r1 = std::min(Vs, r0 + 256), nr = r1 - r0, nr_pad = pad_rows(nr);
            const BinMatView sv{nr, H, h1_lut_.data() + (size_t)(r0 / kRowBlock) * block_lut_stride, nullptr, nullptr};
            binary_gemv(Isa::Avx2, sv, luts.data(), Tl, dot_chunk);
            for (int t = 0; t < Tl; t++) {
                screen1_score_hist_avx2(&dot_chunk[(size_t)t * nr_pad], nr, &h1_out_[r0], &h1_alpha_[r0],
                                        sx[t].xs, out_lut[t], nout_g, hi_est[t], inv_est[t], kBins,
                                        &scr_est_[(size_t)t * Vs + r0], &scr_lhist_[((size_t)ti * Tl + t) * kBins],
                                        &lmn[t], &lmx[t]);
            }
        }
        for (int t = 0; t < Tl; t++) {
            tmin[(size_t)ti * Tl + t] = lmn[t];
            tmax[(size_t)ti * Tl + t] = lmx[t];
        }
    });
    if (g_headprof.on) { g_headprof.s1 += HeadProf::now() - hp_s1; }
    const double hp_hist = g_headprof.on ? HeadProf::now() : 0.0;

    // Stage-1 histogram top-k1 threshold (1-pass when within estimated range; fallback 2nd-pass bin only for out-of-range tokens)
    std::vector<std::vector<int>> s1_cand(Tl);
    float thr[kMaxBatch];
    bool need_fb[kMaxBatch] = {};
    bool any_fb = false;
    std::atomic<bool> any_fb_a{false};
    auto comp_thr = [&](int t) {
        uint32_t ghist[kBins] = {0};
        for (int ti = 0; ti < ntask; ti++) {
            const uint32_t* h = &scr_lhist_[((size_t)ti * Tl + t) * kBins];
            for (int b = 0; b < kBins; b++) ghist[b] += h[b];
        }
        int c = 0;
        uint32_t tot = 0;
        for (; c < kBins - 1; c++) { tot += ghist[c]; if ((int)tot >= k1) break; }
        if (c > 0 && c < kBins - 1 && (int)tot >= k1 && (int)tot <= k1 + 4096) {
            thr[t] = hi_est[t] - ((float)(c + 1) + 0.05f) / inv_est[t];
        } else {
            need_fb[t] = true;
            any_fb_a.store(true, std::memory_order_relaxed);
        }
    };
    if (Tl > 1 && pool_.size() > 1) pool_.run(Tl, comp_thr);
    else for (int t = 0; t < Tl; t++) comp_thr(t);
    any_fb = any_fb_a.load(std::memory_order_relaxed);
    const int nt_h = std::min(std::max(1, pool_.size()), 12);
    if (any_fb) {
        scr_bin_.resize((size_t)Tl * Vs);
        std::vector<uint32_t> fb_hist((size_t)nt_h * Tl * kBins, 0);
        float mx_all[kMaxBatch], inv_fb[kMaxBatch];
        for (int t = 0; t < Tl; t++) {
            if (!need_fb[t]) continue;
            float mn = 1e30f, mx = -1e30f;
            for (int ti = 0; ti < ntask; ti++) { mn = std::min(mn, tmin[(size_t)ti * Tl + t]); mx = std::max(mx, tmax[(size_t)ti * Tl + t]); }
            mx_all[t] = mx;
            inv_fb[t] = (mx > mn) ? (kBins - 1) / (mx - mn) : 0.f;
        }
        pool_.run(nt_h, [&](int ci) {
            const int r0 = (int)(((size_t)ci * Vs) / nt_h), r1 = (int)(((size_t)(ci + 1) * Vs) / nt_h), nr = r1 - r0;
            for (int t = 0; t < Tl; t++) {
                if (!need_fb[t]) continue;
                screen1_bins_avx2(scr_est_.data() + (size_t)t * Vs + r0, nr, mx_all[t], inv_fb[t],
                                  scr_bin_.data() + (size_t)t * Vs + r0, &fb_hist[((size_t)ci * Tl + t) * kBins], kBins);
            }
        });
        for (int t = 0; t < Tl; t++) {
            if (!need_fb[t]) continue;
            uint32_t ghist[kBins] = {0};
            for (int ci = 0; ci < nt_h; ci++) {
                const uint32_t* h = &fb_hist[((size_t)ci * Tl + t) * kBins];
                for (int b = 0; b < kBins; b++) ghist[b] += h[b];
            }
            int c = 0; uint32_t tot = 0;
            for (; c < kBins - 1; c++) { tot += ghist[c]; if ((int)tot >= k1) break; }
            thr[t] = mx_all[t] - ((float)(c + 1) + 0.05f) / inv_fb[t];
        }
    }
    if (scr_chunk_cand_.size() < (size_t)nt_h * Tl) scr_chunk_cand_.resize((size_t)nt_h * Tl);
    if (g_headprof.on) { g_headprof.hist += HeadProf::now() - hp_hist; }
    const double hp_col = g_headprof.on ? HeadProf::now() : 0.0;
    pool_.run(nt_h, [&](int ci) {
        const int r0 = (int)(((size_t)ci * Vs) / nt_h), r1 = (int)(((size_t)(ci + 1) * Vs) / nt_h), nr = r1 - r0;
        for (int t = 0; t < Tl; t++) {
            auto& outv = scr_chunk_cand_[(size_t)ci * Tl + t];
            outv.clear();
            outv.reserve((size_t)k1 / nt_h + 128);
            screen1_collect_f32_avx2(scr_est_.data() + (size_t)t * Vs + r0, r0, nr, thr[t], outv);
        }
    });
    if (g_headprof.on) { g_headprof.collect += HeadProf::now() - hp_col; }
    auto merge_s1 = [&](int t) {
        size_t total_c = 0;
        for (int ci = 0; ci < nt_h; ci++) total_c += scr_chunk_cand_[(size_t)ci * Tl + t].size();
        s1_cand[t].reserve(total_c);
        for (int ci = 0; ci < nt_h; ci++) {
            const auto& cv = scr_chunk_cand_[(size_t)ci * Tl + t];
            s1_cand[t].insert(s1_cand[t].end(), cv.begin(), cv.end());
        }
        if ((int)s1_cand[t].size() > k1 + 4096) {
            const float* est_t = scr_est_.data() + (size_t)t * Vs;
            std::nth_element(s1_cand[t].begin(), s1_cand[t].begin() + k1, s1_cand[t].end(),
                             [&](int a, int b) { return est_t[a] > est_t[b] || (est_t[a] == est_t[b] && a < b); });
            s1_cand[t].resize((size_t)k1);
            std::sort(s1_cand[t].begin(), s1_cand[t].end());
        }
    };
    if (Tl > 1 && pool_.size() > 1) pool_.run(Tl, merge_s1);
    else for (int t = 0; t < Tl; t++) merge_s1(t);
    if (extra_ids && !extra_ids->empty() && Vs < V) {
        for (int t = 0; t < Tl; t++)
            for (int id : *extra_ids)
                if (id >= Vs && id < V) s1_cand[t].push_back(id);
    }

    // Stage 2: sparse 2-bit rescore on the Stage-1 candidates
    struct S2Task { int t, off, n; };
    std::vector<S2Task> s2_tasks;
    std::vector<std::vector<float>> s2_val(Tl);
    for (int t = 0; t < Tl; t++) {
        const int m = (int)s1_cand[t].size();
        s2_val[t].resize(m);
        for (int off = 0; off < m; off += 128) s2_tasks.push_back({t, off, std::min(128, m - off)});
    }
    const float* rscale_ptr = out_scale_f_.empty() ? nullptr : out_scale_f_.data();
    const double hp_s2 = g_headprof.on ? HeadProf::now() : 0.0;
    pool_.run((int)s2_tasks.size(), [&](int ti) {
        const S2Task& tk = s2_tasks[ti];
        const ScreenX& sxt = sx[tk.t];
        head2_rows_avx2(h2_.data(), h2_sm_.data(), s1_cand[tk.t].data() + tk.off, tk.n, H,
                        sxt.xq.data(), sxt.xg.data(), sxt.xs, h2o_.data(), sxt.xo.data(), K, sxt.xos, rscale_ptr,
                        s2_val[tk.t].data() + tk.off);
    });

    if (count_dg) dg_switch(DG_HEAD_EXACT);

    // Stage 2 top-k2 selection (parallel across Tl > 1)
    std::vector<std::vector<int>> s3_cand(Tl);
    auto select_k2 = [&](int t) {
        const int m = (int)s1_cand[t].size();
        const int kk2 = std::min(k2, m);
        std::vector<std::pair<float, int>> pairs(m);
        for (int i = 0; i < m; i++) pairs[i] = {s2_val[t][i], s1_cand[t][i]};
        if (kk2 < m) {
            std::nth_element(pairs.begin(), pairs.begin() + kk2, pairs.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        }
        s3_cand[t].resize(kk2);
        for (int i = 0; i < kk2; i++) s3_cand[t][i] = pairs[i].second;
        if (cand && cand[t] >= 0 && cand[t] < V) {
            if (std::find(s3_cand[t].begin(), s3_cand[t].end(), cand[t]) == s3_cand[t].end()) s3_cand[t].push_back(cand[t]);
        }
    };
    if (Tl == 1) select_k2(0);
    else pool_.run(Tl, select_k2);
    if (g_headprof.on) { g_headprof.s2 += HeadProf::now() - hp_s2; }
    const double hp_s3 = g_headprof.on ? HeadProf::now() : 0.0;

    const int8_t* w8 = (const int8_t*)out_w_->data;
    auto rscale = [&](int r) { return out_scale_f_.empty() ? 1.f : out_scale_f_[r]; };

    // Stage 3: exact int8 rescore
    if (argmax_out) {
        struct S3Task { int t, off, n; };
        std::vector<S3Task> s3_tasks;
        std::vector<std::vector<float>> s3_v(Tl);
        long total_s3 = 0;
        for (int t = 0; t < Tl; t++) {
            const int n3 = (int)s3_cand[t].size();
            s3_v[t].resize(n3);
            total_s3 += n3;
            for (int off = 0; off < n3; off += 32) s3_tasks.push_back({t, off, std::min(32, n3 - off)});
        }
        pool_.run((int)s3_tasks.size(), [&](int ti) {
            const S3Task& tk = s3_tasks[ti];
            const float* hx = hidden + (size_t)tk.t * H;
            float* vo = s3_v[tk.t].data() + tk.off;
            const int* ids = s3_cand[tk.t].data() + tk.off;
            for (int i = 0; i < tk.n; i++) {
                const int r = ids[i];
                vo[i] = dot_f32_i8(hx, w8 + (size_t)r * H, H) * rscale(r);
            }
        });
        for (int t = 0; t < Tl; t++) {
            const int n3 = (int)s3_cand[t].size();
            float bv = -INFINITY;
            int bi = 0;
            for (int i = 0; i < n3; i++) {
                const float v = s3_v[t][i];
                const int id = s3_cand[t][i];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
            argmax_out[t] = bi;
        }
        if (count_dg) {
            dgs().head_cand += total_s3;
            if (Tl == 1) {
                screen_cand_sum += total_s3;
                screen_cand_max = std::max(screen_cand_max, total_s3);
                screen_cand_calls++;
            }
        }
    } else if (logits_out) {
        const size_t total_f = (size_t)Tl * V;
        const int nt_fill = std::min(std::max(1, pool_.size() * 2), 16);
        pool_.run(nt_fill, [&](int ci) {
            const size_t i0 = (ci * total_f) / nt_fill, i1 = ((ci + 1) * total_f) / nt_fill;
            for (size_t i = i0; i < i1; i++) logits_out[i] = -INFINITY;
        });
        struct S3Task { int t, off, n; };
        std::vector<S3Task> s3_tasks;
        long total_s3 = 0;
        for (int t = 0; t < Tl; t++) {
            const int n3 = (int)s3_cand[t].size();
            total_s3 += n3;
            for (int off = 0; off < n3; off += 32) s3_tasks.push_back({t, off, std::min(32, n3 - off)});
        }
        pool_.run((int)s3_tasks.size(), [&](int ti) {
            const S3Task& tk = s3_tasks[ti];
            const float* hx = hidden + (size_t)tk.t * H;
            float* lo = logits_out + (size_t)tk.t * V;
            const int* ids = s3_cand[tk.t].data() + tk.off;
            for (int i = 0; i < tk.n; i++) {
                const int r = ids[i];
                lo[r] = dot_f32_i8(hx, w8 + (size_t)r * H, H) * rscale(r);
            }
        });
        if (count_dg) {
            dgs().head_cand += total_s3;
            if (Tl == 1) {
                screen_cand_sum += total_s3;
                screen_cand_max = std::max(screen_cand_max, total_s3);
                screen_cand_calls++;
            }
        }
    } else if (s3_ids && s3_vals) {
        *s3_ids = std::move(s3_cand[0]);
        const int n3 = (int)s3_ids->size();
        s3_vals->resize(n3);
        const int nt3 = (n3 + 31) / 32;
        pool_.run(nt3, [&](int ti) {
            const int i0 = ti * 32, i1 = std::min(n3, i0 + 32);
            for (int i = i0; i < i1; i++) {
                const int r = (*s3_ids)[i];
                (*s3_vals)[i] = dot_f32_i8(hidden, w8 + (size_t)r * H, H) * rscale(r);
            }
        });
    }
    if (g_headprof.on) { g_headprof.s3 += HeadProf::now() - hp_s3; }
#else
    (void)hidden; (void)Tl; (void)cand; (void)logits_out; (void)s3_ids; (void)s3_vals; (void)count_dg;
#endif
}

// Single-token greedy head with 4-bit screening (see enable_screen_head). Writes -inf to every row that is statistically excluded.
void Transformer::lm_head_screen(const float* hidden, float* logits) {
#if defined(__x86_64__) || defined(_M_X64)
    if (screen1_on_ && !screen_est_out_) {
        screen_2lvl_run(hidden, 1, nullptr, logits, nullptr, nullptr, true, screen1_k1_, screen1_k2_, 0, nullptr, lm_head_argmax_);
        return;
    }
    const int V = cfg_.vocab_size, H = cfg_.hidden_size;
    ScreenX sx;
    screen_prep(hidden, &sx);
    const float xn = sx.xn, dxn = sx.dxn;
    const int8_t* w8 = (const int8_t*)out_w_->data;
    const int chunk = 256, ntask = (V + chunk - 1) / chunk;
    std::vector<float> est((size_t)V), pm(ntask, -INFINITY);
    dgs().head_scr1++;
    dg_switch(DG_HEAD_SCR);
    const float sg = screen_sg();
    auto margin = [&](int r) { const float a = xn * h4_eps_[r], b = dxn * h4_wn_[r]; return sg * std::sqrt(a * a + b * b); };
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk);
        screen_chunk(r0, r1, sx, &est[r0]);
        float best = -INFINITY;
        for (int r = r0; r < r1; r++) best = std::max(best, est[r] - margin(r));
        pm[ti] = best;
    });
    if (screen_est_out_) { std::memcpy(screen_est_out_, est.data(), (size_t)V * 4); return; }   // early-exit probe: raw screening scores, no rerank
    float lb = -INFINITY;
    for (float v : pm) lb = std::max(lb, v);
    std::atomic<long> ncand{0};
    dg_switch(DG_HEAD_EXACT);
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk);
        long nc = 0;
        for (int r = r0; r < r1; r++) {
            if (est[r] + margin(r) >= lb) { logits[r] = dot_f32_i8(hidden, w8 + (size_t)r * H, H) * (out_scale_f_.empty() ? 1.f : out_scale_f_[r]); nc++; }
            else logits[r] = -INFINITY;
        }
        ncand += nc;
    });
    dgs().head_cand += ncand.load(); screen_cand_sum += ncand.load(); screen_cand_max = std::max(screen_cand_max, ncand.load()); screen_cand_calls++;
    if (g_prof_on && lb::env_get("HEAD_STATS")) std::fprintf(stderr, "screen head: %ld candidates\n", ncand.load());
#else
    (void)hidden; (void)logits;
#endif
}

// REST union head: the same screening rule as lm_head_screen, for Tl tokens that share one pass over the 4-bit head. Each 256-row chunk (256 KB) is streamed from DRAM once
// and re-used from L2 for every token. cand[t] >= 0 is the drafted token of position t: its exact int8 score is computed first and raises the pruning bound of that
// position (lb = max(best 4-bit lower bound, exact candidate score): both are lower bounds of the row maximum), and the candidate row is always scored exactly. Non-survivors get
// -inf; survivors get the same exact dot_f32_i8 value as the full head, so the argmax equals lm_head_screen's argmax at T=1 (same margins) and the full head's whenever the
// screening margin holds.
void Transformer::lm_head_screen_multi(const float* hidden, int Tl, const int* cand, float* logits) {
#if defined(__x86_64__) || defined(_M_X64)
    if (screen1_on_) {
        screen_2lvl_run(hidden, Tl, cand, logits, nullptr, nullptr, true, screen1_k1_, screen1_k2_, 0, nullptr, lm_head_argmax_);
        return;
    }
    const int V = cfg_.vocab_size, H = cfg_.hidden_size;
    std::vector<ScreenX> sx(Tl);
    std::vector<float> lb(Tl, -INFINITY);
    for (int t = 0; t < Tl; t++) screen_prep(hidden + (size_t)t * H, &sx[t]);
    const int8_t* w8 = (const int8_t*)out_w_->data;
    auto rscale = [&](int r) { return out_scale_f_.empty() ? 1.f : out_scale_f_[r]; };
    std::vector<float> cs(Tl, -INFINITY);   // exact candidate scores
    for (int t = 0; t < Tl; t++) if (cand && cand[t] >= 0 && cand[t] < V) cs[t] = dot_f32_i8(hidden + (size_t)t * H, w8 + (size_t)cand[t] * H, H) * rscale(cand[t]);
    const int chunk = 256, ntask = (V + chunk - 1) / chunk;
    scr_est_.resize((size_t)Tl * V);
    float* est = scr_est_.data();
    std::vector<float> pm((size_t)ntask * Tl, -INFINITY);
    const float sg = screen_sg();
    dgs().head_scrN++;
    dg_switch(DG_HEAD_SCR);
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk);
        for (int t = 0; t < Tl; t++) {
            float* e = est + (size_t)t * V;
            screen_chunk(r0, r1, sx[t], e + r0);
            float best = -INFINITY;
            for (int r = r0; r < r1; r++) {
                const float a = sx[t].xn * h4_eps_[r], b = sx[t].dxn * h4_wn_[r];
                best = std::max(best, e[r] - sg * std::sqrt(a * a + b * b));
            }
            pm[(size_t)ti * Tl + t] = best;
        }
    });
    for (int t = 0; t < Tl; t++) {
        float m = cs[t];
        for (int ti = 0; ti < ntask; ti++) m = std::max(m, pm[(size_t)ti * Tl + t]);
        lb[t] = m;
    }
    dg_switch(DG_HEAD_EXACT);
    std::atomic<long> dg_nc{0};
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk);
        long dg_l = 0;
        for (int t = 0; t < Tl; t++) {
            const float* e = est + (size_t)t * V;
            float* lo = logits + (size_t)t * V;
            const int cr = cand ? cand[t] : -1;
            for (int r = r0; r < r1; r++) {
                const float a = sx[t].xn * h4_eps_[r], b = sx[t].dxn * h4_wn_[r];
                if (e[r] + sg * std::sqrt(a * a + b * b) >= lb[t]) { lo[r] = r == cr ? cs[t] : dot_f32_i8(hidden + (size_t)t * H, w8 + (size_t)r * H, H) * rscale(r); dg_l++; }
                else lo[r] = -INFINITY;
            }
        }
        dg_nc += dg_l;
    });
    dgs().head_cand += dg_nc.load();
#else
    (void)hidden; (void)Tl; (void)cand; (void)logits;
#endif
}

void Transformer::enable_exact_head() {
    if (!xq8_.empty() || out_w_->dtype == DT_I8) return;
    const int V = cfg_.vocab_size, H = cfg_.hidden_size;
    xq8_.resize((size_t)V * H);
    xsc_.resize(V);
    xeps_.resize(V);
    xnw_.resize(V);
    xsw_.resize(V);
    pool_.run((V + 255) / 256, [&](int ti) {
        const int r0 = ti * 256, r1 = std::min(V, r0 + 256);
        std::vector<float> row(H);
        for (int r = r0; r < r1; r++) {
            const uint16_t* w = head_ptr_ + (size_t)r * H;
            float amax = 0.f, nn = 0.f;
            for (int i = 0; i < H; i++) { row[i] = f16_to_f32(w[i]); amax = std::max(amax, std::fabs(row[i])); nn += row[i] * row[i]; }
            const float sc = amax > 0.f ? amax / 127.f : 1.f;
            double res = 0.0, qq = 0.0;
            int32_t sw = 0;
            for (int i = 0; i < H; i++) {
                int q = (int)std::lrintf(row[i] / sc);
                q = std::max(-127, std::min(127, q));
                xq8_[(size_t)r * H + i] = (int8_t)q;
                sw += q;
                qq += (double)q * q;
                const double d = (double)row[i] - (double)q * (double)sc;
                res += d * d;
            }
            xsc_[r] = sc;
            xsw_[r] = sw;
            xnw_[r] = (float)(std::sqrt(qq) * sc * 1.001);
            // |x.(w - sc*q)| <= ||w - sc*q|| * ||x|| (Cauchy-Schwarz); + margin for float accumulation error
            xeps_[r] = (float)std::sqrt(res) * 1.001f + 2e-4f * std::sqrt(nn);
        }
    });
}

// Lossless greedy head. Stage 1: every row is scored with the int8 copy using int8-quantised activations
// (one or two planes per token; rows are streamed once for all tokens). Because
//   |x.w - xhat.what| <= ||x|| * ||w - what|| + ||x - xhat|| * ||what||
// each row has a rigorous interval [y - err, y + err]. Stage 2: only rows whose upper bound reaches the best
// lower bound are re-evaluated with the exact f16 dot product; all others cannot be the argmax and get -inf.
void Transformer::lm_head_exact(const float* hidden, int Tl, float* logits) {
    const int V = cfg_.vocab_size, H = cfg_.hidden_size;
    std::vector<float> xn(Tl), exn(Tl);
    std::vector<uint8_t> xu((size_t)2 * Tl * H);
    std::vector<float> pscale(2 * Tl);
    std::vector<int> pfirst(Tl), pcount(Tl);
    int np = 0;
    {
        std::vector<float> r1(H);
        for (int t = 0; t < Tl; t++) {
            const float* x = hidden + (size_t)t * H;
            double ss = 0.0;
            float amax = 0.f;
            for (int i = 0; i < H; i++) { ss += (double)x[i] * x[i]; amax = std::max(amax, std::fabs(x[i])); }
            const double xnorm = std::sqrt(ss);
            xn[t] = (float)(xnorm * 1.0001 + 1e-30);
            pfirst[t] = np;
            const float s1 = amax > 0.f ? amax / 127.f : 1.f;
            double rs = 0.0;
            float rmax = 0.f;
            uint8_t* u1 = &xu[(size_t)np * H];
            for (int i = 0; i < H; i++) {
                int q = std::max(-127, std::min(127, (int)std::lrintf(x[i] / s1)));
                u1[i] = (uint8_t)(q + 128);
                r1[i] = (float)((double)x[i] - (double)q * (double)s1);
                rs += (double)r1[i] * r1[i];
                rmax = std::max(rmax, std::fabs(r1[i]));
            }
            pscale[np++] = s1;
            double rn = std::sqrt(rs);
            if (rn > 0.01 * xnorm && rmax > 0.f) {  // outlier-heavy token: second plane quantises the residual
                const float s2 = rmax / 127.f;
                uint8_t* u2 = &xu[(size_t)np * H];
                double r2s = 0.0;
                for (int i = 0; i < H; i++) {
                    int q = std::max(-127, std::min(127, (int)std::lrintf(r1[i] / s2)));
                    u2[i] = (uint8_t)(q + 128);
                    const double d = (double)r1[i] - (double)q * (double)s2;
                    r2s += d * d;
                }
                pscale[np++] = s2;
                rn = std::sqrt(r2s);
            }
            pcount[t] = np - pfirst[t];
            exn[t] = (float)(rn * 1.001 + 1e-6 * xnorm);  // + float rounding of the residual itself
        }
    }
    const int chunk = 256, ntask = (V + chunk - 1) / chunk;
    std::vector<float> pm((size_t)ntask * Tl, -INFINITY);
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk), nr = r1 - r0;
        int32_t buf[256 * 32];
        head_dots_i8(xq8_.data() + (size_t)r0 * H, nr, H, xu.data(), np, buf);
        float best[16];
        for (int t = 0; t < Tl; t++) best[t] = -INFINITY;
        for (int i = 0; i < nr; i++) {
            const int r = r0 + i;
            const float sc = xsc_[r];
            const int32_t sw = xsw_[r];
            for (int t = 0; t < Tl; t++) {
                float acc = 0.f;
                for (int p = 0; p < pcount[t]; p++) acc += pscale[pfirst[t] + p] * (float)(buf[(size_t)i * np + pfirst[t] + p] - 128 * sw);
                const float y = sc * acc;
                logits[(size_t)t * V + r] = y;
                const float lb = y - (xeps_[r] * xn[t] + exn[t] * xnw_[r]);
                if (lb > best[t]) best[t] = lb;
            }
        }
        for (int t = 0; t < Tl; t++) pm[(size_t)ti * Tl + t] = best[t];
    });
    std::vector<float> m0(Tl, -INFINITY);
    for (int ti = 0; ti < ntask; ti++)
        for (int t = 0; t < Tl; t++) m0[t] = std::max(m0[t], pm[(size_t)ti * Tl + t]);
    std::atomic<long> ncand{0};
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk);
        long nc = 0;
        for (int r = r0; r < r1; r++)
            for (int t = 0; t < Tl; t++) {
                float& y = logits[(size_t)t * V + r];
                if (y + (xeps_[r] * xn[t] + exn[t] * xnw_[r]) >= m0[t]) { y = dot_f16(hidden + (size_t)t * H, head_ptr_ + (size_t)r * H, H); nc++; }
                else y = -INFINITY;
            }
        ncand += nc;
    });
    if (g_prof_on && lb::env_get("HEAD_STATS")) std::fprintf(stderr, "exact head: %ld candidates, %d planes / %d tokens\n", ncand.load(), np, Tl);
}

void Transformer::lm_head(const float* hidden, int Tl, float* logits) {
    const int V = cfg_.vocab_size, H = cfg_.hidden_size;
    if (lm_head_exact_ && !xq8_.empty() && !lm_head_draft_) {
        for (int t0 = 0; t0 < Tl; t0 += 16) lm_head_exact(hidden + (size_t)t0 * H, std::min(16, Tl - t0), logits + (size_t)t0 * V);
        return;
    }
    if (screen_head_ && Tl == 1) {   // screening is probabilistic; under sampling only via ForwardOpts::screen_sampling (VELTRA_SAMP_SCREEN)
        if ((lm_head_screen_ok_ || lm_head_screen_sample_) && (head_mode == 3 || (head_mode < 0 && !lm_head_draft_ && (lm_head_exact_ || lm_head_screen_sample_)))) { head_screened_calls++; lm_head_screen(hidden, logits); return; }
        head_full_calls++;
    }
    if (screen_head_ && union_head_ && Tl > 1 && Tl <= 16 && (lm_head_screen_ok_ || lm_head_screen_sample_) && !screen_est_out_ && (head_mode == 3 || (head_mode < 0 && !lm_head_draft_ && (lm_head_exact_ || lm_head_screen_sample_)))) {
        head_screened_calls++;
        lm_head_screen_multi(hidden, Tl, head_cand_, logits);
        return;
    }
    const bool sel_draft = lm_head_draft_ && !draft_vocab_.empty();
    const bool sel_head = !sel_draft && !head_vocab_.empty();
    const bool i8 = out_w_->dtype == DT_I8;
    std::vector<int8_t> xq;
    std::vector<float> xs;
    if (head8p_) {  // quantize the activations once per token (per-token scale), then INT8 x INT8 integer dot
        xq.resize((size_t)Tl * H);
        xs.resize(Tl);
        for (int t = 0; t < Tl; t++) {
            const float* x = hidden + (size_t)t * H;
            float mx = 0.f;
            for (int i = 0; i < H; i++) mx = std::max(mx, std::fabs(x[i]));
            xs[t] = mx > 0.f ? mx / 127.f : 1.f;
            for (int i = 0; i < H; i++) xq[(size_t)t * H + i] = (int8_t)std::lrintf(x[i] / xs[t]);
        }
    }
    // INT8 head, float hidden state (LB_HEAD_S8=1): the hidden vector is quantised to TWO int8 planes (x ~= s1*q1 + s2*q2, ~14 bit effective,
    // i.e. error ~6e-5 relative, far below the int8 weight error) and dotted with the int8 rows by the AVX2 |w| x sign(x, w) kernel: 32 MACs per
    // ~3 uops instead of the float-convert loop. Per-token independent and integer-exact -> batched == single-token. Opt-in via LB_HEAD_S8=1 (default: float path).
    static const bool s8_ok = [] { int8_t a[32] = {1}, b[32] = {1}; int32_t o[2]; int8_t x[64] = {1}; (void)a; return head_dots_s8(b, 1, 32, x, 2, o); }();
    static const bool want_s8 = lb::env_get("HEAD_S8") != nullptr;   // opt-in: no gain measurable on the (bandwidth-contended) reference server yet
    const int hmode = head_mode >= 0 ? head_mode : (want_s8 ? 1 : 0);
    const bool two_plane = i8 && !head8p_ && s8_ok && hmode == 1;
    std::vector<int8_t> xq2;
    std::vector<float> xs2;
    if (two_plane) {
        xq2.assign((size_t)Tl * 2 * H, 0);
        xs2.assign((size_t)Tl * 2, 0.f);
        std::vector<float> res(H);
        for (int t = 0; t < Tl; t++) {
            const float* x = hidden + (size_t)t * H;
            float mx = 0.f;
            for (int i = 0; i < H; i++) mx = std::max(mx, std::fabs(x[i]));
            if (mx <= 0.f) continue;
            const float s1 = mx / 127.f;
            int8_t* q1 = &xq2[(size_t)t * 2 * H];
            int8_t* q2 = q1 + H;
            float rmax = 0.f;
            for (int i = 0; i < H; i++) {
                const int q = std::max(-127, std::min(127, (int)std::lrintf(x[i] / s1)));
                q1[i] = (int8_t)q;
                res[i] = x[i] - (float)q * s1;
                rmax = std::max(rmax, std::fabs(res[i]));
            }
            xs2[(size_t)t * 2] = s1;
            if (rmax > 0.f) {
                const float s2 = rmax / 127.f;
                for (int i = 0; i < H; i++) q2[i] = (int8_t)std::max(-127, std::min(127, (int)std::lrintf(res[i] / s2)));
                xs2[(size_t)t * 2 + 1] = s2;
            }
        }
    }
    const int8_t* w8 = (const int8_t*)out_w_->data;
    auto rscale = [&](int r) { return out_scale_f_.empty() ? 1.f : out_scale_f_[r]; };
    auto score = [&](int t, int r) -> float {
        if (two_plane) {
            int32_t o[2];
            head_dots_s8(w8 + (size_t)r * H, 1, H, &xq2[(size_t)t * 2 * H], 2, o);
            return ((float)o[0] * xs2[(size_t)t * 2] + (float)o[1] * xs2[(size_t)t * 2 + 1]) * rscale(r);
        }
        if (head8p_) return (float)dot_i8(xq.data() + (size_t)t * H, head8p_ + (size_t)r * H, H) * head8s_[r] * xs[t];
        const float* x = hidden + (size_t)t * H;
        if (i8) return dot_f32_i8(x, (const int8_t*)out_w_->data + (size_t)r * H, H) * (out_scale_f_.empty() ? 1.f : out_scale_f_[r]);
        return dot_f16(x, head_ptr_ + (size_t)r * H, H);
    };
    if (sel_draft || sel_head) {  // only listed rows are scored, all other ids get -inf
        const std::vector<int>& sel = sel_draft ? draft_vocab_ : head_vocab_;
        const size_t n = sel.size();
        for (int t = 0; t < Tl; t++) {
            float* lo = logits + (size_t)t * V;
            std::fill(lo, lo + V, -INFINITY);
        }
        pool_.run(((int)n + 255) / 256, [&](int ti) {
            const size_t i0 = (size_t)ti * 256, i1 = std::min(n, i0 + 256);
            for (size_t i = i0; i < i1; i++) {
                const int r = sel[i];
                for (int t = 0; t < Tl; t++) logits[(size_t)t * V + r] = score(t, r);
            }
        });
        return;
    }
    const int chunk = 256, ntask = (V + chunk - 1) / chunk;
    if (two_plane) {
        pool_.run(ntask, [&](int ti) {
            const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk), nr = r1 - r0;
            int32_t buf[256 * 8];
            for (int t0 = 0; t0 < Tl; t0 += 4) {
                const int g = std::min(4, Tl - t0), np = 2 * g;
                head_dots_s8(w8 + (size_t)r0 * H, nr, H, &xq2[(size_t)t0 * 2 * H], np, buf);
                for (int i = 0; i < nr; i++) {
                    const float sc = rscale(r0 + i);
                    for (int j = 0; j < g; j++)
                        logits[(size_t)(t0 + j) * V + r0 + i] = ((float)buf[(size_t)i * np + 2 * j] * xs2[(size_t)(t0 + j) * 2] + (float)buf[(size_t)i * np + 2 * j + 1] * xs2[(size_t)(t0 + j) * 2 + 1]) * sc;
                }
            }
        });
        return;
    }
    pool_.run(ntask, [&](int ti) {
        const int r0 = ti * chunk, r1 = std::min(V, r0 + chunk);
        for (int r = r0; r < r1; r++)
            for (int t = 0; t < Tl; t++) logits[(size_t)t * V + r] = score(t, r);
    });
}

void Transformer::embed_row(int id, float* dst) const {
    const int H = cfg_.hidden_size;
    if (id < 0 || id >= cfg_.vocab_size) fail("token id out of range");
    if (tok_emb_->dtype == DT_I8) {
        const int8_t* r = (const int8_t*)tok_emb_->data + (size_t)id * H;
        float s = 1.f;
        if (tok_scale_) { uint16_t hs; std::memcpy(&hs, tok_scale_->data + 2 * (size_t)id, 2); s = f16_to_f32(hs); }
        for (int i = 0; i < H; i++) dst[i] = (float)r[i] * s;
    } else {
        const uint16_t* r = (const uint16_t*)tok_emb_->data + (size_t)id * H;
        for (int i = 0; i < H; i++) dst[i] = f16_to_f32(r[i]);
    }
}

void Transformer::lm_head_row(int id, float* dst) const {
    const int H = cfg_.hidden_size;
    if (id < 0 || id >= cfg_.vocab_size) fail("lm_head_row: token id out of range");
    if (out_w_->dtype == DT_I8) {
        const int8_t* r = (const int8_t*)out_w_->data + (size_t)id * H;
        const float s = out_scale_f_.empty() ? 1.f : out_scale_f_[(size_t)id];
        for (int i = 0; i < H; i++) dst[i] = (float)r[i] * s;
    } else {
        const uint16_t* r = head_ptr_ + (size_t)id * H;
        for (int i = 0; i < H; i++) dst[i] = f16_to_f32(r[i]);
    }
}

void Transformer::forward(const int* tokens, int T, int start, const ForwardOpts& o, float* logits) {
    const int H = cfg_.hidden_size, NH = cfg_.num_heads, KVH = cfg_.num_kv_heads, hd = cfg_.head_dim;
    const int qd = NH * hd, kvd = KVH * hd, half = hd / 2;
    if (hd > 512) fail("head_dim > 512 unsupported");
    moe_uniq_last_ = 0;
    DgFwd dg_fwd(T, &moe_uniq_last_);
    if (start + T > kv_.max_seq) fail("context length exceeded (" + std::to_string(start + T) + " > " + std::to_string(kv_.max_seq) + ")");
    tree_active_ = (o.tree_parent != nullptr && o.tree_depth != nullptr && T > 1 && T <= 16);
    if (tree_active_) {
        tree_parent_.assign(o.tree_parent, o.tree_parent + T);
        tree_depth_.assign(o.tree_depth, o.tree_depth + T);
    }
    static const int ss_wide = lb::env_get("SS_WIDE") ? std::max(2, std::atoi(lb::env_get("SS_WIDE"))) : 16;   // VELTRA_SS_WIDE=N: verify batches of T >= N rows already use the wide pool (kernels still switch at T >= 16)
    pool_.set_wide(T >= std::min(16, ss_wide));   // exp_42: LB_PREFILL_THREADS (prefill-sized forwards only)
    if (hybrid_) hyb_begin(start, T, o);   // DeltaNet state: commit / roll back the pending chain so that it sits at `start`
    const bool use_hc = cfg_.has_hc();
    const int C = use_hc ? cfg_.hc_count : 1, CH = C * H;
    // Diagnostic (VELTRA_LDUMP=path): dump the last token's full residual stream
    // (RH for HC models) after every layer, so thread-count differences can be
    // localised to the first divergent layer.  Measurement only.
    static const char* ldup_path = lb::env_get("LDUMP");
    static std::vector<float> ldup;
    if (ldup_path) ldup.clear();
    if (use_hc) { hyper_x_.resize((size_t)T * CH); hc_inj_.resize((size_t)T * C); }
    else x_.resize((size_t)T * H);
    h_.resize((size_t)T * H);
    q_.resize((size_t)T * qd); k_.resize((size_t)T * kvd); v_.resize((size_t)T * kvd);
    att_.resize((size_t)T * qd); o_.resize((size_t)T * H);
    const int Id = cfg_.intermediate_size;
    if (Id > 0 && !all_moe_) { g_.resize((size_t)T * Id); u_.resize((size_t)T * Id); tmp_.resize((size_t)T * Id); }
    const bool use_res = !o.draft && o.use_res;
    lscratch_.fast_prefill = T >= 16;   // prefill-sized forwards may use the weight-stationary K-quant kernel; verify batches (T <= 9) stay bit-identical to T=1
    { static const int tile_env = lb::env_get("PREFILL_TILE") ? std::atoi(lb::env_get("PREFILL_TILE")) : 1; lscratch_.tile_act = T >= 16 && tile_env; }   // prefill: per-tile activation scales, no second plane

    // embeddings
    dg_switch(DG_EMBED);
    for (int t = 0; t < T; t++) {
        int id = tokens[t];
        if (id < 0 || id >= cfg_.vocab_size) fail("token id out of range");
        float* dst = use_hc ? &hyper_x_[(size_t)t * CH] : &x_[(size_t)t * H];
        const float* ovr = img_overlay_ ? img_overlay_->row_at(start + t, H) : nullptr;
        if (ovr) {
            std::memcpy(dst, ovr, (size_t)H * 4);   // vision tower output replaces the <|image_pad|> embedding
        } else if (tok_emb_->dtype == DT_I8) {
            const int8_t* r = (const int8_t*)tok_emb_->data + (size_t)id * H;
            float s = 1.f;
            if (tok_scale_) { uint16_t hs; std::memcpy(&hs, tok_scale_->data + 2 * (size_t)id, 2); s = f16_to_f32(hs); }
            for (int i = 0; i < H; i++) dst[i] = (float)r[i] * s;
        } else {
            const uint16_t* r = (const uint16_t*)tok_emb_->data + (size_t)id * H;
            for (int i = 0; i < H; i++) dst[i] = f16_to_f32(r[i]);
        }
        if (use_hc) {
            for (int s = 1; s < C; s++) std::memcpy(dst + (size_t)s * H, dst, (size_t)H * 4);
        }
    }

    const bool i8 = kv_.mode == KvMode::Int8;
    for (int l = 0; l < cfg_.num_layers; l++) {
        if (o.draft && o.skip_layers && draft_skip_[l]) continue;
        dg_switch(DG_OVERIG);
        LayerWeights& w = layers_[l];
        if (use_hc && w.ple.valid) hyb_ple(l, tokens, T, use_res);
        { PfScope pf(PF_NORM); ProfScope ps(6); DgScope dgsc(DG_NORM);
          if (use_hc) {
              hyb_hc_pre(w.attn_hc, hyper_x_.data(), T, use_res, h_.data(), hc_inj_.data());
          } else {
              if (T == 1) rmsnorm(x_.data(), w.attn_norm.data(), H, cfg_.rms_norm_eps, h_.data());
              else pool_.run(T, [&](int t) { rmsnorm(&x_[(size_t)t * H], w.attn_norm.data(), H, cfg_.rms_norm_eps, &h_[(size_t)t * H]); });
          } }
        if (g_hess_dir && !o.draft) hess_dump(l, 'h', h_.data(), (size_t)T * H);
        if (hybrid_) {
            ProfScope ps(1);
            hyb_mixer(l, T, start, use_res);
            if (use_hc) { DgScope dgr(DG_RESID); hyb_hc_inject_defer(hyper_x_.data(), o_.data(), hc_inj_.data(), T, true); }
        } else {
        { ProfScope ps(0);
        { const LbLinear* ws[3] = {&w.q, &w.k, &w.v};
          float* ys[3] = {q_.data(), k_.data(), v_.data()};
          linear_forward_multi(ws, 3, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_); } }
        { ProfScope ps(6);
        pool_.run(T, [&](int t) {   // per token: qk-norm, RoPE, KV write (independent per token)
            const int pos = start + t;
            const float* cs = &rope_cos_[(size_t)pos * half];
            const float* sn = &rope_sin_[(size_t)pos * half];
            float tmp_buf[512];
            float* tmp_hd = tmp_buf;
            for (int h = 0; h < NH; h++) {
                float* qh = &q_[((size_t)t * NH + h) * hd];
                if (cfg_.qk_norm) { rmsnorm(qh, w.q_norm.data(), hd, cfg_.rms_norm_eps, tmp_hd); std::memcpy(qh, tmp_hd, hd * 4); }
                rope_inplace(qh, hd, cs, sn);
            }
            for (int h = 0; h < KVH; h++) {
                float* kh = &k_[((size_t)t * KVH + h) * hd];
                float* vh = &v_[((size_t)t * KVH + h) * hd];
                if (cfg_.qk_norm) { rmsnorm(kh, w.k_norm.data(), hd, cfg_.rms_norm_eps, tmp_hd); std::memcpy(kh, tmp_hd, hd * 4); }
                rope_inplace(kh, hd, cs, sn);
                const size_t slot = (((size_t)l * KVH + h) * kv_.max_seq + pos);
                if (i8) {
                    const int nb = kv_.nb, bs = hd / nb;
                    for (int b = 0; b < nb; b++) {
                        kv_.ks[slot * nb + b] = quantize_activations_i8(kh + b * bs, bs, bs, &kv_.k8[slot * hd + b * bs]);
                        kv_.vs[slot * nb + b] = quantize_activations_i8(vh + b * bs, bs, bs, &kv_.v8[slot * hd + b * bs]);
                    }
                } else {
                    std::memcpy(&kv_.kf[slot * hd], kh, hd * 4);
                    std::memcpy(&kv_.vf[slot * hd], vh, hd * 4);
                }
            }
        }); }
        { ProfScope ps(1); attention(l, q_.data(), T, start, att_.data()); }
        if (g_hess_dir && !o.draft) hess_dump(l, 'a', att_.data(), (size_t)T * NH * hd);
        { ProfScope ps(2); linear(w.o, att_.data(), T, o_.data(), use_res); }
        { ProfScope ps(7); for (size_t i = 0; i < (size_t)T * H; i++) x_[i] += o_[i]; }
        }
        if (g_dump_prefix && !use_hc) if (FILE* f = dump_file(1)) std::fwrite(x_.data(), 4, (size_t)T * H, f);

        { PfScope pf(PF_NORM); ProfScope ps(6); DgScope dgsc(DG_NORM);
          if (use_hc) {
              hyb_hc_pre(w.mlp_hc, hyper_x_.data(), T, use_res, h_.data(), hc_inj_.data());
          } else {
              if (T == 1) rmsnorm(x_.data(), w.ffn_norm.data(), H, cfg_.rms_norm_eps, h_.data());
              else pool_.run(T, [&](int t) { rmsnorm(&x_[(size_t)t * H], w.ffn_norm.data(), H, cfg_.rms_norm_eps, &h_[(size_t)t * H]); });
          } }
        if (w.moe) {
            ProfScope ps(3);
            moe_layer_ = l;
            moe_ffn(w, T, use_res);
            if (w.shared && !sh_done_in_moe_) hyb_shared_expert(w, T, use_res);   // (timed inside)
        } else {
            { ProfScope ps(3);
              const LbLinear* ws[2] = {&w.gate, &w.up};
              float* ys[2] = {g_.data(), u_.data()};
              linear_forward_multi(ws, 2, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_); }
            { ProfScope ps(7); silu_mul(g_.data(), u_.data(), T * cfg_.intermediate_size, tmp_.data()); }
            { ProfScope ps(4); linear(w.down, tmp_.data(), T, o_.data(), use_res); }
        }
        { PfScope pf(PF_RESID); DgScope dgsc(DG_RESID);
          if (use_hc) hyb_hc_inject_defer(hyper_x_.data(), o_.data(), hc_inj_.data(), T, l + 1 < cfg_.num_layers && !layers_[l + 1].ple.valid && !ldup_path && !(o.draft && o.skip_layers));
          else for (size_t i = 0; i < (size_t)T * H; i++) x_[i] += o_[i]; }
        if (g_dump_prefix && !use_hc) if (FILE* f = dump_file(0)) std::fwrite(x_.data(), 4, (size_t)T * H, f);
        if (ldup_path) {
            const int RD = use_hc ? CH : H;
            const float* rp = use_hc ? &hyper_x_[(size_t)(T - 1) * CH] : &x_[(size_t)(T - 1) * H];
            ldup.insert(ldup.end(), rp, rp + RD);
        }
        if (!probe_layers.empty() && !use_hc) probe_capture(l, T);
        if (!aux_layers.empty()) {
            const size_t na = aux_layers.size();
            aux_rows.resize((size_t)T * na * H);
            // fase1: the MLP inject may still be deferred (HCW_F5, T <= 64) -- apply it before reading hyper_x_ at a tapped layer
            if (use_hc) for (size_t a = 0; a < na; a++) if (aux_layers[a] == l + 1) { hyb_hc_flush_pending(); break; }
            for (size_t a = 0; a < na; a++) {
                if (aux_layers[a] == l + 1) {
                    if (use_hc) {
                        const float invC = 1.f / (float)C;
                        for (int t = 0; t < T; t++) {
                            float* dst = &aux_rows[((size_t)t * na + a) * H];
                            const float* src = &hyper_x_[(size_t)t * CH];
                            for (int i = 0; i < H; i++) dst[i] = src[i] * invC;
                            for (int c = 1; c < C; c++) {
                                const float* sc = src + (size_t)c * H;
                                for (int i = 0; i < H; i++) dst[i] += sc[i] * invC;
                            }
                        }
                    } else {
                        for (int t = 0; t < T; t++) std::memcpy(&aux_rows[((size_t)t * na + a) * H], &x_[(size_t)t * H], (size_t)H * 4);
                    }
                }
            }
        }
    }
    hyb_hc_flush_pending();
    if (ldup_path) {
        if (FILE* f = std::fopen(ldup_path, "wb")) {
            std::fwrite(ldup.data(), 4, ldup.size(), f);
            std::fclose(f);
        }
    }
    if (g_dump_prefix) for (FILE* f : g_dump_f) if (f) std::fflush(f);

    dg_switch(DG_OVERIG);
    const int Tl = T - o.logits_from;
    if (Tl > 0 && logits) {
        DgScope dg_head(DG_HEAD);
        if (use_hc) {
            hyb_hc_pre(hc_mixer_, &hyper_x_[(size_t)o.logits_from * CH], Tl, use_res, h_.data(), nullptr);
        } else {
            for (int t = 0; t < Tl; t++)
                rmsnorm(&x_[(size_t)(o.logits_from + t) * H], out_norm_.data(), H, cfg_.rms_norm_eps, &h_[(size_t)t * H]);
        }
        if (capture_h_final) h_final_rows.assign(h_.data(), h_.data() + (size_t)Tl * H);
        lm_head_draft_ = o.draft && !draft_vocab_.empty() && out_w_->dtype != DT_I8;
        lm_head_exact_ = o.greedy && !o.draft && head_vocab_.empty();
        lm_head_screen_ok_ = o.screen_ok;
        lm_head_screen_sample_ = o.screen_sampling && !o.draft;   // VELTRA_SAMP_SCREEN: screened head enabled for this (sampling) forward
        union_head_ = o.union_head; head_cand_ = o.head_cand;
        lm_head_argmax_ = (o.greedy && o.greedy_argmax) ? o.greedy_argmax : nullptr;
        { PfScope pf(PF_HEAD); ProfScope ps(5); lm_head(h_.data(), Tl, logits); }
        lm_head_argmax_ = nullptr;
        union_head_ = false; head_cand_ = nullptr;
        lm_head_draft_ = false;
        lm_head_exact_ = false;
        lm_head_screen_ok_ = true;
        lm_head_screen_sample_ = false;
    }
    tree_active_ = false;
}

void Transformer::probe_capture(int l, int T) {
    const int H = cfg_.hidden_size;
    probe_x.resize(probe_layers.size() * (size_t)H);
    for (size_t i = 0; i < probe_layers.size(); i++)
        if (probe_layers[i] == l + 1) std::memcpy(&probe_x[i * (size_t)H], &x_[(size_t)(T - 1) * H], (size_t)H * 4);
}

void Transformer::probe_logits(const float* x, int mode, float* logits) {
    const int H = cfg_.hidden_size;
    std::vector<float> hn(H);
    rmsnorm(x, out_norm_.data(), H, cfg_.rms_norm_eps, hn.data());
    lm_head_draft_ = false; lm_head_exact_ = false;
    if (mode == 1) {
        if (!screen_head_) fail("probe_logits mode 1 needs --screen-head");
        const int hm = head_mode;
        head_mode = 3; lm_head_screen_ok_ = true; screen_est_out_ = logits;
        lm_head(hn.data(), 1, logits);
        screen_est_out_ = nullptr; head_mode = hm;
    } else {
        lm_head_screen_ok_ = false;
        lm_head(hn.data(), 1, logits);
        lm_head_screen_ok_ = true;
    }
}

bool load_id_list_file(const std::string& path, std::vector<int>* ids, std::string* err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    std::string txt;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, n);
    std::fclose(f);
    size_t i = 0;
    while (i < txt.size()) {
        const char c = txt[i];
        if (c == '#') { while (i < txt.size() && txt[i] != '\n') i++; continue; }
        if (c >= '0' && c <= '9') {
            long v = 0;
            while (i < txt.size() && txt[i] >= '0' && txt[i] <= '9') v = std::min(v * 10 + (txt[i++] - '0'), 100000000L);
            ids->push_back((int)v);
        } else {
            i++;  // separators: newline, comma, space, brackets ...
        }
    }
    return true;
}

std::vector<int> head_vocab_ids(const ModelConfig& cfg, int n_first, const std::vector<int>& extra) {
    std::vector<int> hv;
    for (int i = 0; i < n_first && i < cfg.vocab_size; i++) hv.push_back(i);
    for (int i = 151643; i < std::min(cfg.vocab_size, 151700); i++) hv.push_back(i);
    for (int e : cfg.eos_token_ids) hv.push_back(e);
    if (cfg.bos_token_id >= 0) hv.push_back(cfg.bos_token_id);
    hv.insert(hv.end(), extra.begin(), extra.end());
    return hv;
}

// ------------------------------------------------------------------------------ MTP (Qwen3.6 multi-token prediction block)
// Loaded into layers_[cfg.num_layers] (outside every main-model layer loop) with KV layer index num_full_layers(). Missing or malformed tensors
// leave MTP unavailable (warning) instead of failing the model load.
void Transformer::load_mtp() {
    const ModelConfig& c = cfg_;
    const int L = c.num_layers, H = c.hidden_size;
    const std::string b = "mtp.blk.0.";
    try {
        LayerWeights w;
        if (!c.has_hc()) {
            w.attn_norm = f_.vec_f32(b + "attn_norm");
            w.ffn_norm = f_.vec_f32(b + "ffn_norm");
        } else {
            auto ld_hc = [&](const std::string& pfx, bool need_inj, LayerWeights::HcWeights* hc) {
                hc->norm = f_.vec_f32(pfx + "norm");
                must_load(f_, pfx + "down", &hc->down);
                must_load(f_, pfx + "up", &hc->up);
                if ((int)hc->norm.size() != c.hc_count * H || hc->down.m != c.hc_lowrank || hc->up.m != c.hc_count * H)
                    fail("MTP HC shape mismatch: " + pfx);
                if (need_inj) {
                    const TensorRef& inj = f_.get(pfx + "inject");
                    if (inj.dtype != DT_F16 || inj.numel() != (uint64_t)c.hc_count * c.hc_count * H)
                        fail("MTP HC inject mismatch");
                    hc->inject = (const uint16_t*)inj.data;
                }
            };
            ld_hc(b + "attn_hc.", true, &w.attn_hc);
            ld_hc(b + "mlp_hc.", true, &w.mlp_hc);
            ld_hc("mtp.hc_mixer.", false, &mtp_hc_mixer_);
        }
        w.full = true;
        w.kvl = c.num_full_layers();
        if (c.qk_norm) { w.q_norm = f_.vec_f32(b + "q_norm"); w.k_norm = f_.vec_f32(b + "k_norm"); }
        must_load(f_, b + "q", &w.q); must_load(f_, b + "k", &w.k); must_load(f_, b + "v", &w.v); must_load(f_, b + "o", &w.o);
        const int qrows = c.num_heads * c.head_dim * (c.attn_output_gate ? 2 : 1);
        if (w.q.m != qrows || w.k.m != c.num_kv_heads * c.head_dim || w.o.n != c.num_heads * c.head_dim) fail("MTP attention shape mismatch");
        if (c.has_qsa()) {
            w.qsa.valid = true;
            must_load(f_, b + "idx.qk", &w.qsa.qk);
            w.qsa.q_norm = f_.vec_f32(b + "idx.q_norm");
            w.qsa.k_norm = f_.vec_f32(b + "idx.k_norm");
        }
        const TensorRef& r = f_.get(b + "moe_gate");
        if (c.num_experts <= 0 || r.dtype != DT_F16 || r.numel() != (uint64_t)c.num_experts * H) fail("bad MTP router");
        w.moe = true;
        w.router = (const uint16_t*)r.data;
        w.egate.resize(c.num_experts); w.eup.resize(c.num_experts); w.edown.resize(c.num_experts);
        for (int e = 0; e < c.num_experts; e++) {
            const std::string eb = b + "e" + std::to_string(e) + ".";
            must_load(f_, eb + "gate", &w.egate[e]); must_load(f_, eb + "up", &w.eup[e]); must_load(f_, eb + "down", &w.edown[e]);
        }
        if (c.shared_expert_inter > 0 && f_.has(b + "sh_gate")) {
            must_load(f_, b + "sh.gate", &w.sh_gate_w); must_load(f_, b + "sh.up", &w.sh_up); must_load(f_, b + "sh.down", &w.sh_down);
            const TensorRef& sr = f_.get(b + "sh_gate");
            if (sr.dtype != DT_F16 || sr.numel() != (uint64_t)H) fail("bad MTP sh_gate");
            w.sh_router = (const uint16_t*)sr.data;
            w.shared = true;
        }
        if (c.has_hc()) {
            const int CH = c.hc_count * H;
            must_load(f_, "mtp.fc_emb", &mtp_fc_emb_);
            must_load(f_, "mtp.fc_hid", &mtp_fc_hid_);
            if (mtp_fc_emb_.m != H || mtp_fc_emb_.n != H || mtp_fc_hid_.m != H || mtp_fc_hid_.n != H)
                fail("MTP Qwen4 fc_emb/fc_hid shape mismatch");
            mtp_pre_emb_ = f_.vec_f32("mtp.pre_fc_norm_embedding");
            mtp_pre_hid_ = f_.vec_f32("mtp.pre_fc_norm_hidden");
            if ((int)mtp_pre_emb_.size() != H || (int)mtp_pre_hid_.size() != CH)
                fail("MTP Qwen4 norm shape mismatch");
        } else {
            LbLinear fc;
            must_load(f_, "mtp.fc", &fc);
            if (fc.m != H || fc.n != 2 * H) fail("MTP fc shape mismatch");
            std::vector<float> pe = f_.vec_f32("mtp.pre_fc_norm_embedding"), ph = f_.vec_f32("mtp.pre_fc_norm_hidden"), nm = f_.vec_f32("mtp.norm");
            if ((int)pe.size() != H || (int)ph.size() != H || (int)nm.size() != H || (int)w.attn_norm.size() != H || (int)w.ffn_norm.size() != H) fail("MTP norm shape mismatch");
            mtp_fc_ = std::move(fc);
            mtp_pre_emb_ = std::move(pe); mtp_pre_hid_ = std::move(ph); mtp_norm_ = std::move(nm);
        }
        layers_.push_back(std::move(w));
        mtp_l_ = L;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[mtp] block not usable (%s): MTP disabled\n", e.what());
        layers_.resize(L);
        mtp_l_ = -1;
    }
}

int Transformer::mtp_draft_argmax(const float* x) {
    mtp_alt_id_[0] = mtp_alt_id_[1] = -1;
    mtp_alt_p_[0] = mtp_alt_p_[1] = 0.f;
    if (screen1_on_ && out_w_->dtype == DT_I8) {
        std::vector<int> ids;
        std::vector<float> vals;
        screen_2lvl_run(x, 1, nullptr, nullptr, &ids, &vals, false, screen1_mtp_k1_, screen1_mtp_k2_, screen1_mtp_v_, &mtp_extra_);
        float bv[3] = {-INFINITY, -INFINITY, -INFINITY};
        int bi[3] = {0, -1, -1};
        for (size_t i = 0; i < ids.size(); i++) {
            const float v = vals[i]; const int id = ids[i];
            if (v > bv[0] || (v == bv[0] && id < bi[0])) {
                bv[2] = bv[1]; bi[2] = bi[1];
                bv[1] = bv[0]; bi[1] = bi[0];
                bv[0] = v; bi[0] = id;
            } else if (v > bv[1] || (v == bv[1] && id < bi[1])) {
                bv[2] = bv[1]; bi[2] = bi[1];
                bv[1] = v; bi[1] = id;
            } else if (v > bv[2] || (v == bv[2] && id < bi[2])) {
                bv[2] = v; bi[2] = id;
            }
        }
        double se = 0.0;
        for (size_t i = 0; i < vals.size(); i++) se += std::exp((double)vals[i] - bv[0]);
        mtp_p_ = se > 0.0 ? (float)(1.0 / se) : 0.f;
        mtp_alt_id_[0] = bi[1];
        mtp_alt_id_[1] = bi[2];
        if (se > 0.0) {
            if (bi[1] >= 0) mtp_alt_p_[0] = (float)(std::exp((double)bv[1] - bv[0]) / se);
            if (bi[2] >= 0) mtp_alt_p_[1] = (float)(std::exp((double)bv[2] - bv[0]) / se);
        }
        return bi[0];
    }
    const int V = cfg_.vocab_size, H = cfg_.hidden_size, N = std::min(V, std::max(1, mtp_vocab));
    const bool i8 = out_w_->dtype == DT_I8;
    const int chunk = 512, nch = (N + chunk - 1) / chunk, ntask = nch + (mtp_extra_.empty() ? 0 : 1);
    mtp_best_.assign(ntask, {-INFINITY, -1, 0.f});
    auto score = [&](int r) -> float {
        if (i8) return dot_f32_i8(x, (const int8_t*)out_w_->data + (size_t)r * H, H) * (out_scale_f_.empty() ? 1.f : out_scale_f_[r]);
        return dot_f16(x, head_ptr_ + (size_t)r * H, H);
    };
    pool_.run(ntask, [&](int ti) {
        float bv = -INFINITY, se = 0.f; int bi = -1;
        auto take = [&](int r) {
            const float s = score(r);
            if (s > bv) { se = (bi < 0 ? 0.f : se * std::exp(bv - s)) + 1.f; bv = s; bi = r; }
            else { se += std::exp(s - bv); if (s == bv && r < bi) bi = r; }
        };
        if (ti < nch) for (int r = ti * chunk, r1 = std::min(N, r + chunk); r < r1; r++) take(r);
        else for (int r : mtp_extra_) if (r >= N && r < V) take(r);
        mtp_best_[ti] = {bv, bi, se};
    });
    float bv = -INFINITY; int bi = 0;
    for (const auto& p : mtp_best_) if (p.id >= 0 && (p.v > bv || (p.v == bv && p.id < bi))) { bv = p.v; bi = p.id; }
    double se = 0.0;
    for (const auto& p : mtp_best_) if (p.id >= 0) se += (double)p.s * std::exp((double)p.v - bv);
    mtp_p_ = se > 0.0 ? (float)(1.0 / se) : 0.f;
    return bi;
}

int Transformer::mtp_step(const float* hid, const int* next, int T, int start, int hnorm, bool draft, float* out_hidden,
                          std::mt19937_64* rng, const SamplingParams* sp, MtpQ* q_out) {
    DgMtp dg_mtp;
    if (mtp_l_ < 0) fail("MTP block not loaded");
    if (T <= 0) return -1;
    const int H = cfg_.hidden_size, qd = cfg_.num_heads * cfg_.head_dim, kvd = cfg_.num_kv_heads * cfg_.head_dim;
    const float eps = cfg_.rms_norm_eps;
    if (start < 0 || start + T > kv_.max_seq) fail("MTP: position out of range");
    lscratch_.fast_prefill = T >= 16;
    { static const int tile_env = lb::env_get("PREFILL_TILE") ? std::atoi(lb::env_get("PREFILL_TILE")) : 1; lscratch_.tile_act = T >= 16 && tile_env; }
    if (cfg_.has_hc()) {
        const int C = cfg_.hc_count, RH = C * H;
        mtp_in_.resize((size_t)T * RH);
        if (T > 1 && T < 16) {
            mtp_tmp_.resize((size_t)H + (size_t)T * (2 * H + 2 * RH));
            float* ebuf = mtp_tmp_.data();
            float* e_nrm_all = ebuf + H;
            float* ef_all = e_nrm_all + (size_t)T * H;
            float* hid_nrm_all = ef_all + (size_t)T * H;
            float* eh_all = hid_nrm_all + (size_t)T * RH;
            for (int t = 0; t < T; t++) {
                const int id = next[t];
                if (id < 0 || id >= cfg_.vocab_size) fail("MTP: token id out of range");
                embed_row(id, ebuf);
                rmsnorm(ebuf, mtp_pre_emb_.data(), H, eps, e_nrm_all + (size_t)t * H);
                rmsnorm(hid + (size_t)t * RH, mtp_pre_hid_.data(), RH, eps, hid_nrm_all + (size_t)t * RH);
            }
            linear(mtp_fc_emb_, e_nrm_all, T, ef_all, true);
            linear(mtp_fc_hid_, hid_nrm_all, T * C, eh_all, true);
            for (int t = 0; t < T; t++) {
                const float* ef = ef_all + (size_t)t * H;
                const float* eh_buf = eh_all + (size_t)t * RH;
                float* dst = &mtp_in_[(size_t)t * RH];
                for (int s = 0; s < C; s++) {
                    for (int j = 0; j < H; j++) dst[(size_t)s * H + j] = ef[j] + eh_buf[(size_t)s * H + j];
                }
            }
        } else {
            mtp_cat_.resize((size_t)RH);   // scratch for single full-RH rmsnorm
            mtp_tmp_.resize((size_t)H * (C + 2));
            float* ebuf = mtp_tmp_.data();
            float* e_nrm = mtp_tmp_.data() + H;
            float* eh_buf = mtp_tmp_.data() + 2 * H;   // [C][H]
            for (int t = 0; t < T; t++) {
                const int id = next[t];
                if (id < 0 || id >= cfg_.vocab_size) fail("MTP: token id out of range");
                embed_row(id, ebuf);
                rmsnorm(ebuf, mtp_pre_emb_.data(), H, eps, e_nrm);
                float ef[4096];
                if (H > 4096) fail("MTP: H > 4096");
                linear(mtp_fc_emb_, e_nrm, 1, ef, true);
                // Full RH-dim GemmaRMSNorm on hid[t] (NOT grouped per H)
                rmsnorm(hid + (size_t)t * RH, mtp_pre_hid_.data(), RH, eps, mtp_cat_.data());
                linear(mtp_fc_hid_, mtp_cat_.data(), C, eh_buf, true);
                float* dst = &mtp_in_[(size_t)t * RH];
                for (int s = 0; s < C; s++) {
                    for (int j = 0; j < H; j++) dst[(size_t)s * H + j] = ef[j] + eh_buf[(size_t)s * H + j];
                }
            }
        }
        hyper_x_.resize((size_t)T * RH); hc_inj_.resize((size_t)T * C);
        std::memcpy(hyper_x_.data(), mtp_in_.data(), (size_t)T * RH * 4);
        h_.resize((size_t)T * H);
        q_.resize((size_t)T * qd); k_.resize((size_t)T * kvd); v_.resize((size_t)T * kvd);
        att_.resize((size_t)T * qd); o_.resize((size_t)T * H);
        LayerWeights& w = layers_[mtp_l_];
        hyb_hc_pre(w.attn_hc, hyper_x_.data(), T, true, h_.data(), hc_inj_.data());
        hyb_mixer(mtp_l_, T, start, true);
        hyb_hc_inject(hyper_x_.data(), o_.data(), hc_inj_.data(), T);
        if (!draft && !out_hidden) return -1;
        const size_t last_off = (size_t)(T - 1) * RH;
        hyb_hc_pre(w.mlp_hc, &hyper_x_[last_off], 1, true, h_.data(), hc_inj_.data());
        moe_layer_ = mtp_l_;
        const int saved_moe_k = moe_k;
        static const int mtp_moe_k = lb::env_get("MTP_MOE_K") ? std::max(0, std::atoi(lb::env_get("MTP_MOE_K"))) : 0;
        if (mtp_moe_k > 0) moe_k = mtp_moe_k;
        moe_ffn(w, 1, true);
        moe_k = saved_moe_k;
        if (w.shared && !sh_done_in_moe_) hyb_shared_expert(w, 1, true);
        hyb_hc_inject(&hyper_x_[last_off], o_.data(), hc_inj_.data(), 1);
        if (out_hidden) std::memcpy(out_hidden, &hyper_x_[last_off], (size_t)RH * 4);
        if (!draft) return -1;
        mtp_tmp_.resize(H);
        hyb_hc_pre(mtp_hc_mixer_, &hyper_x_[last_off], 1, true, mtp_tmp_.data(), nullptr);
        if (q_out && rng && sp && sp->temperature > 0.f) return mtp_draft_sample(mtp_tmp_.data(), sp, rng, q_out);
        return mtp_draft_argmax(mtp_tmp_.data());
    }
    mtp_cat_.resize((size_t)T * 2 * H);
    mtp_tmp_.resize((size_t)2 * H);
    const float* nw = hnorm == 1 ? out_norm_.data() : hnorm == 2 ? mtp_norm_.data() : nullptr;
    for (int t = 0; t < T; t++) {   // [pre_fc_norm_embedding(embed(next)) | pre_fc_norm_hidden(hid)] (hid may alias x_: built before x_ is written)
        const int id = next[t];
        if (id < 0 || id >= cfg_.vocab_size) fail("MTP: token id out of range");
        float* e = mtp_tmp_.data();
        if (tok_emb_->dtype == DT_I8) {
            const int8_t* r = (const int8_t*)tok_emb_->data + (size_t)id * H;
            float s = 1.f;
            if (tok_scale_) { uint16_t hs; std::memcpy(&hs, tok_scale_->data + 2 * (size_t)id, 2); s = f16_to_f32(hs); }
            for (int i = 0; i < H; i++) e[i] = (float)r[i] * s;
        } else {
            const uint16_t* r = (const uint16_t*)tok_emb_->data + (size_t)id * H;
            for (int i = 0; i < H; i++) e[i] = f16_to_f32(r[i]);
        }
        float* cat = &mtp_cat_[(size_t)t * 2 * H];
        rmsnorm(e, mtp_pre_emb_.data(), H, eps, cat);
        const float* hr = hid + (size_t)t * H;
        if (nw) { rmsnorm(hr, nw, H, eps, mtp_tmp_.data() + H); hr = mtp_tmp_.data() + H; }
        rmsnorm(hr, mtp_pre_hid_.data(), H, eps, cat + H);
    }
    x_.resize((size_t)T * H); h_.resize((size_t)T * H);
    q_.resize((size_t)T * qd); k_.resize((size_t)T * kvd); v_.resize((size_t)T * kvd);
    att_.resize((size_t)T * qd); o_.resize((size_t)T * H);
    lscratch_.fast_prefill = T >= 16;
    { static const int tile_env = lb::env_get("PREFILL_TILE") ? std::atoi(lb::env_get("PREFILL_TILE")) : 1; lscratch_.tile_act = T >= 16 && tile_env; }
    linear(mtp_fc_, mtp_cat_.data(), T, x_.data(), true);
    LayerWeights& w = layers_[mtp_l_];
    if (T == 1) rmsnorm(x_.data(), w.attn_norm.data(), H, eps, h_.data());
    else pool_.run(T, [&](int t) { rmsnorm(&x_[(size_t)t * H], w.attn_norm.data(), H, eps, &h_[(size_t)t * H]); });
    hyb_mixer(mtp_l_, T, start, true);   // gated attention over the MTP KV layer, x_ += out
    if (!draft && !out_hidden) return -1;
    const size_t last_off = (size_t)(T - 1) * H;
    rmsnorm(&x_[last_off], w.ffn_norm.data(), H, eps, h_.data());
    moe_layer_ = mtp_l_;
    const int saved_moe_k = moe_k;
    static const int mtp_moe_k = lb::env_get("MTP_MOE_K") ? std::max(0, std::atoi(lb::env_get("MTP_MOE_K"))) : 0;
    if (mtp_moe_k > 0) moe_k = mtp_moe_k;
    moe_ffn(w, 1, true);
    moe_k = saved_moe_k;
    if (w.shared && !sh_done_in_moe_) hyb_shared_expert(w, 1, true);
    float* xl = &x_[last_off];
    for (int i = 0; i < H; i++) xl[i] += o_[i];
    if (out_hidden) std::memcpy(out_hidden, xl, (size_t)H * 4);
    if (!draft) return -1;
    rmsnorm(xl, mtp_norm_.data(), H, eps, mtp_tmp_.data());
    if (q_out && rng && sp && sp->temperature > 0.f) return mtp_draft_sample(mtp_tmp_.data(), sp, rng, q_out);
    return mtp_draft_argmax(mtp_tmp_.data());
}

// VELTRA_MTP_SAMP=2 (variant B): sample the draft token from the MTP distribution over the draft
// vocab. q comes back SPARSE (MtpQ, <= kMax entries, renormalized): a dense V-vector per draft
// (assign(-inf) + full-vocab scan + sampling_probs + 600 KB malloc per draft) cost ~+14 ms per
// verify pass, while acceptance only needs q[d] and q on p's support (outside p's support the
// residual max(p-q,0) is just p). MTP_QTEMP (<1 sharpens q toward the argmax) only moves the
// acceptance rate (speed), never the output distribution: rejection sampling is exact for any q.
int Transformer::mtp_draft_sample(const float* x, const SamplingParams* sp, std::mt19937_64* rng, MtpQ* q_out) {
    static const double qtemp = lb::env_get("MTP_QTEMP") ? std::atof(lb::env_get("MTP_QTEMP")) : 1.0;
    const int V = cfg_.vocab_size, H = cfg_.hidden_size, N = std::min(V, std::max(1, mtp_vocab));
    const bool i8 = out_w_->dtype == DT_I8;
    auto score = [&](int r) -> float {
        if (i8) return dot_f32_i8(x, (const int8_t*)out_w_->data + (size_t)r * H, H) * (out_scale_f_.empty() ? 1.f : out_scale_f_[r]);
        return dot_f16(x, head_ptr_ + (size_t)r * H, H);
    };
    // scores for [0,N) and the prompt extras with id >= N (add_mtp_extra admits ids from 16384 on -
    // ids in [16384, N) already sit densely in the vocab scores; duplicates were miscounted in v1);
    // buffers are reused, nothing outside the support is read.
    mtp_scores_.resize((size_t)N);
    mtp_xi_.clear();
    for (int j = 0; j < (int)mtp_extra_.size(); j++) if (mtp_extra_[j] >= N) mtp_xi_.push_back(j);
    const int nx = (int)mtp_xi_.size();
    mtp_x_sc_.resize((size_t)nx);
    const int chunk = 512, nch = (N + chunk - 1) / chunk;
    pool_.run(nch + (nx ? 1 : 0), [&](int ti) {
        if (ti < nch) { const int r0 = ti * chunk, r1 = std::min(N, r0 + chunk); for (int r = r0; r < r1; r++) mtp_scores_[r] = score(r); }
        else for (int t = 0; t < nx; t++) mtp_x_sc_[t] = score(mtp_extra_[mtp_xi_[t]]);
    });
    // top-2 + summed exp over the support (confidence mtp_p_ like the argmax path, temperature 1)
    float bv = -INFINITY; int bi = -1; float b2 = -INFINITY; int bi2 = -1;
    auto top2 = [&](float s, int id) {
        if (s > bv) { b2 = bv; bi2 = bi; bv = s; bi = id; }
        else if (s > b2) { b2 = s; bi2 = id; }
    };
    for (int r = 0; r < N; r++) top2(mtp_scores_[r], r);
    for (int t = 0; t < nx; t++) top2(mtp_x_sc_[t], mtp_extra_[mtp_xi_[t]]);
    double se = 0.0;
    for (int r = 0; r < N; r++) se += std::exp((double)mtp_scores_[r] - bv);
    for (int t = 0; t < nx; t++) se += std::exp((double)mtp_x_sc_[t] - bv);
    mtp_p_ = se > 0.0 ? (float)(1.0 / se) : 0.f;
    mtp_alt_id_[0] = bi2; mtp_alt_id_[1] = -1;
    mtp_alt_p_[0] = (se > 0.0 && bi2 >= 0) ? (float)(std::exp((double)b2 - bv) / se) : 0.f;
    mtp_alt_p_[1] = 0.f;
    // the same cut rules as lb::sampling_probs (temperature, top-k, top-p) but over the support and
    // sparse; the top-k threshold comes from nth_element on a copy.
    const int sup = N + nx;
    float thresh = -INFINITY;
    if (sp->top_k > 0 && sp->top_k < sup) {
        mtp_kscr_.resize((size_t)sup);
        for (int r = 0; r < N; r++) mtp_kscr_[r] = mtp_scores_[r];
        for (int t = 0; t < nx; t++) mtp_kscr_[N + t] = mtp_x_sc_[t];
        std::nth_element(mtp_kscr_.begin(), mtp_kscr_.begin() + (sp->top_k - 1), mtp_kscr_.end(), std::greater<float>());
        thresh = mtp_kscr_[sp->top_k - 1];
    }
    const double Tq = std::max(1e-6, (double)sp->temperature * qtemp);
    std::vector<std::pair<double, int>> kept;   // (exp((s-max)/Tq), id)
    kept.reserve((size_t)std::min(sup, sp->top_k > 0 ? sp->top_k * 2 + 64 : 4096));
    auto collect = [&](float s, int id) {
        if (s >= thresh) kept.push_back({std::exp(((double)s - bv) / Tq), id});
    };
    for (int r = 0; r < N; r++) collect(mtp_scores_[r], r);
    for (int t = 0; t < nx; t++) collect(mtp_x_sc_[t], mtp_extra_[mtp_xi_[t]]);
    if (sp->top_p < 1.f && !kept.empty()) {
        std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        double z = 0.0;
        for (auto& kv : kept) z += kv.first;
        double c = 0.0;
        size_t keep = kept.size();
        for (size_t j = 0; j < kept.size(); j++) { c += kept[j].first / z; if (c >= sp->top_p) { keep = j + 1; break; } }
        kept.resize(keep);
    }
    if ((int)kept.size() > MtpQ::kMax) {   // truncate + renormalize: q stays a valid distribution
        std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        kept.resize(MtpQ::kMax);
    }
    double s2 = 0.0;
    for (auto& kv : kept) s2 += kv.first;
    q_out->n = 0;
    if (s2 <= 0.0 || kept.empty()) {   // degenerate: one-hot on the argmax
        q_out->n = 1; q_out->id[0] = bi >= 0 ? bi : 0; q_out->p[0] = 1.f;
        return q_out->id[0];
    }
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(*rng) * s2;
    double c = 0.0;
    int chosen = -1;
    // q_out has to hold the whole distribution, also the entries after the drawn one: the rejection step takes the
    // residual max(p - q, 0) over all of q, a prefix of q would bias the output.
    for (size_t j = 0; j < kept.size(); j++) {
        q_out->id[q_out->n] = kept[j].second;
        q_out->p[q_out->n] = (float)(kept[j].first / s2);
        q_out->n++;
        c += kept[j].first;
        if (chosen < 0 && u < c) chosen = kept[j].second;
    }
    return chosen >= 0 ? chosen : kept.back().second;
}

int run_screen2lvl_selftest(std::string& report) {
    int failures = 0, checks = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if (!isa_available(Isa::Avx2)) {
        report += "screen2lvl selftest: skipped (no AVX2)\n";
        return 0;
    }
    constexpr int V = 512, H = 2048, K = 32, NG = H / 128, K1 = 64, kBins = 2048;
    std::mt19937_64 rng(20261203ULL);
    std::vector<int8_t> w8((size_t)V * H);
    std::vector<float> rs(V), alpha(V);
    for (int r = 0; r < V; r++) {
        rs[r] = 0.01f + 0.002f * (float)(r % 17);
        double sa = 0.0;
        for (int i = 0; i < H; i++) {
            int8_t v = (int8_t)((int)(rng() % 255) - 127);
            w8[(size_t)r * H + i] = v;
            sa += std::abs((int)v);
        }
        alpha[r] = (float)(sa / H) * rs[r];
    }
    std::vector<int> ch(K);
    std::vector<uint8_t> isout(H, 0);
    for (int k = 0; k < K; k++) { ch[k] = k * 63 + 5; isout[ch[k]] = 1; }
    std::vector<uint32_t> h1_out(V, 0u);
    AlignedVec<uint8_t> h1_lut(packed_weight_bytes(V, H), 0);
    const size_t blk_bytes = (size_t)(H / 8) * kRowBlock;
    std::vector<uint8_t> blk(blk_bytes, 0);
    for (int r = 0; r < V; r++) {
        const int8_t* w = &w8[(size_t)r * H];
        uint32_t ob = 0;
        for (int k = 0; k < K; k++) if (w[ch[k]] >= 0) ob |= (1u << k);
        h1_out[r] = ob;
        const int ri = r & (kRowBlock - 1);
        if (ri == 0) std::memset(blk.data(), 0, blk_bytes);
        pack_h1_row_to_blk(w, H, ri, blk.data());
        if (ri == kRowBlock - 1 || r + 1 == V) std::memcpy(&h1_lut[(size_t)(r / kRowBlock) * blk_bytes], blk.data(), blk_bytes);
    }
    // 1) Check Stage-1 1a scores (T = 1..4) against direct scalar oracle
    constexpr int Tl = 4;
    std::vector<float> X((size_t)Tl * H);
    std::vector<int8_t> xq((size_t)Tl * H);
    std::vector<float> xg((size_t)Tl * NG, 0.f), xs(Tl), xos(Tl);
    std::vector<int16_t> xo((size_t)Tl * K);
    AlignedVec<int8_t> luts((size_t)Tl * lut_bytes_per_token(H));
    alignas(64) float out_lut[Tl][8][16];
    for (int t = 0; t < Tl; t++) {
        float mo = 0.f, mx = 0.f;
        for (int i = 0; i < H; i++) {
            float v = (float)((int)(rng() % 2001) - 1000) * 0.001f;
            if (isout[i]) v *= 15.f;
            X[(size_t)t * H + i] = v;
            if (isout[i]) mo = std::max(mo, std::fabs(v));
            else mx = std::max(mx, std::fabs(v));
        }
        xos[t] = mo / 32767.f;
        xs[t] = mx / 127.f;
        for (int k = 0; k < K; k++) xo[(size_t)t * K + k] = (int16_t)std::lrintf(X[(size_t)t * H + ch[k]] / xos[t]);
        for (int i = 0; i < H; i++) xq[(size_t)t * H + i] = isout[i] ? (int8_t)0 : (int8_t)std::lrintf(X[(size_t)t * H + i] / xs[t]);
        for (int g = 0; g < NG; g++) { int32_t s = 0; for (int i = 0; i < 128; i++) s += xq[(size_t)t * H + g * 128 + i]; xg[(size_t)t * NG + g] = (float)s; }
        build_luts(&xq[(size_t)t * H], H, &luts[(size_t)t * lut_bytes_per_token(H)], false);
        for (int g = 0; g < 8; g++) for (int m = 0; m < 16; m++) {
            float s = 0.f;
            for (int j = 0; j < 4; j++) { const float xv = X[(size_t)t * H + ch[4 * g + j]]; s += ((m >> j) & 1) ? xv : -xv; }
            out_lut[t][g][m] = s;
        }
    }
    std::vector<int32_t> dot((size_t)Tl * pad_rows(V));
    BinMatView sv{V, H, h1_lut.data(), nullptr, nullptr};
    binary_gemv(Isa::Avx2, sv, luts.data(), Tl, dot.data());
    float max_s1_diff = 0.f, max_s1_avx_ulp = 0.f;
    std::vector<float> s1_scores((size_t)Tl * V), s1_avx((size_t)Tl * V);
    for (int t = 0; t < Tl; t++) {
        for (int r = 0; r < V; r++) {
            const uint32_t ob = h1_out[r];
            const float od = ((out_lut[t][0][ob & 15u] + out_lut[t][1][(ob >> 4) & 15u]) +
                              (out_lut[t][2][(ob >> 8) & 15u] + out_lut[t][3][(ob >> 12) & 15u])) +
                             ((out_lut[t][4][(ob >> 16) & 15u] + out_lut[t][5][(ob >> 20) & 15u]) +
                              (out_lut[t][6][(ob >> 24) & 15u] + out_lut[t][7][ob >> 28]));
            const float got = ((float)dot[(size_t)t * pad_rows(V) + r] * xs[t] + od) * alpha[r];
            s1_scores[(size_t)t * V + r] = got;
            double ref_no = 0.0, ref_o = 0.0;
            for (int i = 0; i < H; i++) {
                const float sg = w8[(size_t)r * H + i] >= 0 ? 1.f : -1.f;
                if (isout[i]) ref_o += sg * X[(size_t)t * H + i];
                else ref_no += sg * xq[(size_t)t * H + i];
            }
            const float want = (float)(ref_no * xs[t] + ref_o) * alpha[r];
            max_s1_diff = std::max(max_s1_diff, std::fabs(got - want));
        }
        uint32_t lhist[kBins] = {0};
        float mn = 1e30f, mx = -1e30f;
        screen1_score_hist_avx2(&dot[(size_t)t * pad_rows(V)], V, h1_out.data(), alpha.data(),
                                xs[t], out_lut[t], 8, 50.f, (kBins - 1) / 100.f, kBins,
                                &s1_avx[(size_t)t * V], lhist, &mn, &mx);
        for (int r = 0; r < V; r++) max_s1_avx_ulp = std::max(max_s1_avx_ulp, std::fabs(s1_avx[(size_t)t * V + r] - s1_scores[(size_t)t * V + r]));
    }
    const bool s1_vec_exact = std::memcmp(s1_avx.data(), s1_scores.data(), s1_scores.size() * 4) == 0;
    checks += 2;
    if (!(max_s1_diff < 1e-3f)) {
        failures++;
        report += "FAIL screen2lvl stage1 max_diff=" + std::to_string(max_s1_diff) + "\n";
    }
    if (!s1_vec_exact) {
        failures++;
        report += "FAIL screen2lvl avx score != scalar max_diff=" + std::to_string(max_s1_avx_ulp) + "\n";
    }
    // 2) Check histogram selection returns true top-K1 superset (both bins and f32 threshold paths)
    for (int t = 0; t < Tl; t++) {
        const float* s = &s1_scores[(size_t)t * V];
        float mn = 1e30f, mx = -1e30f;
        for (int r = 0; r < V; r++) { mn = std::min(mn, s[r]); mx = std::max(mx, s[r]); }
        const float inv = (mx > mn) ? (kBins - 1) / (mx - mn) : 0.f;
        std::vector<int> bins(V);
        uint32_t hist[kBins] = {0};
        screen1_bins_avx2(s, V, mx, inv, bins.data(), hist, kBins);
        int cut = 0; uint32_t tot = 0;
        for (; cut < kBins - 1; cut++) { tot += hist[cut]; if ((int)tot >= K1) break; }
        std::vector<int> cand, cand_f32;
        screen1_collect_avx2(bins.data(), 0, V, cut, cand);
        const float thr = mx - ((float)(cut + 1) + 0.05f) / inv;
        screen1_collect_f32_avx2(s, 0, V, thr, cand_f32);
        std::vector<int> ord(V);
        for (int r = 0; r < V; r++) ord[r] = r;
        std::nth_element(ord.begin(), ord.begin() + K1, ord.end(), [&](int a, int b) { return s[a] > s[b]; });
        std::vector<uint8_t> mark(V, 0), mark2(V, 0);
        for (int id : cand) mark[id] = 1;
        for (int id : cand_f32) mark2[id] = 1;
        bool ok = (int)cand.size() >= K1 && (int)cand_f32.size() >= K1;
        for (int i = 0; i < K1; i++) if (!mark[ord[i]] || !mark2[ord[i]]) ok = false;
        checks++;
        if (!ok) { failures++; report += "FAIL screen2lvl histogram select\n"; }
    }
    // 3) Check head2_rows_avx2 matches head2_dots_avx2 bit-for-bit on random subset
    std::vector<uint8_t> h2((size_t)V * (H / 4));
    std::vector<uint16_t> h2_sm((size_t)V * 2 * NG);
    std::vector<int8_t> h2o((size_t)V * K);
    for (size_t i = 0; i < h2.size(); i++) h2[i] = (uint8_t)(rng() & 255);
    for (size_t i = 0; i < h2_sm.size(); i++) h2_sm[i] = f32_to_f16((float)((int)(rng() % 200) - 100) * 0.001f);
    for (size_t i = 0; i < h2o.size(); i++) h2o[i] = (int8_t)((int)(rng() % 255) - 127);
    std::vector<float> dense_out(V), sparse_out(K1);
    head2_dots_avx2(h2.data(), h2_sm.data(), V, H, xq.data(), xg.data(), xs[0], h2o.data(), xo.data(), K, xos[0], rs.data(), dense_out.data());
    std::vector<int> rows(K1);
    for (int i = 0; i < K1; i++) rows[i] = i * 7 + 3;
    head2_rows_avx2(h2.data(), h2_sm.data(), rows.data(), K1, H, xq.data(), xg.data(), xs[0], h2o.data(), xo.data(), K, xos[0], rs.data(), sparse_out.data());
    float max_h2_diff = 0.f;
    for (int i = 0; i < K1; i++) max_h2_diff = std::max(max_h2_diff, std::fabs(sparse_out[i] - dense_out[rows[i]]));
    checks++;
    if (max_h2_diff != 0.f) { failures++; report += "FAIL screen2lvl head2_rows vs head2_dots diff=" + std::to_string(max_h2_diff) + "\n"; }
    char buf[192];
    std::snprintf(buf, sizeof buf, "screen2lvl selftest: %d checks, %d failures (s1_max_diff=%.2e, h2_diff=%.2e)\n", checks, failures, max_s1_diff, max_h2_diff);
    report += buf;
#endif
    return failures;
}

}  // namespace lb
