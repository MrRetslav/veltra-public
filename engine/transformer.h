// Llama/Qwen2/Qwen3 transformer built from LittleBitLinear layers + compressed INT8 KV cache.
#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <string>
#include <vector>

#include "backend.h"
#include "engine.h"
#include "lbt_model.h"
#include "threadpool.h"
#include "lb_common.h"

namespace lb {

enum class KvMode { F32, Int8 };

struct LayerWeights {
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    LbLinear q, k, v, o, gate, up, down;
    // MoE FFN (replaces gate/up/down when `moe`): router [E][H] (f16, points into the file) + per-expert linears
    bool moe = false;
    const uint16_t* router = nullptr;
    std::vector<LbLinear> egate, eup, edown;
    // Hybrid models (engine/hybrid_forward.cpp): token mixer is a Gated DeltaNet (!full) or a gated full-attention layer; MoE layers may carry a shared expert.
    bool full = true;
    int kvl = -1;                          // index into KvCache layers (full-attention layers only)
    LbLinear dn_qkv, dn_z, dn_out;         // DeltaNet projections (n4)
    const uint16_t* dn_a = nullptr;        // [VH][H] f16: decay input (in_proj_a)
    const uint16_t* dn_b = nullptr;        // [VH][H] f16: beta input (in_proj_b)
    std::vector<float> dn_conv_t;          // [kernel][C] (transposed conv weights: tap j of channel c at j * C + c)
    std::vector<float> dn_A, dn_dt, dn_norm;   // A_log [VH], dt_bias [VH], gated-norm weight [dv]
    bool shared = false;                   // shared expert + sigmoid gate
    LbLinear sh_gate_w, sh_up, sh_down;
    const uint16_t* sh_router = nullptr;   // [H] f16
    // Qwen4 extensions
    struct HcWeights {
        std::vector<float> norm;
        LbLinear down, up;
        const uint16_t* inject = nullptr;  // [hc_count][hc_count * H] f16
        bool valid() const { return !norm.empty(); }
    } attn_hc, mlp_hc;
    struct PleWeights {
        bool valid = false;
        int ngram_size = 0, heads_per_ngram = 0, ngram_heads = 0, head_dim = 0, conv_k = 4, dilation = 3, state_len = 9;
        std::vector<int64_t> mult, offsets, vocab_sizes;
        const TensorRef* emb = nullptr;
        const TensorRef* emb_scale = nullptr;
        LbLinear key_proj, value_proj;
        std::vector<float> norm_key, norm_query, norm_conv, conv_t;   // conv_t: [conv_k][hc_count * H]
    } ple;
    struct QsaWeights {
        bool valid = false;
        LbLinear qk;
        std::vector<float> q_norm, k_norm;
    } qsa;
};

struct PleLayerState {
    std::vector<int> ctx_tok[2];
    AlignedVec<float> conv[2];
    int cur = 0;
    std::vector<int> ltok;
    AlignedVec<float> lconv;
};

struct QsaLayerCache {
    std::vector<float> raw_k;    // [max_seq][ihd]
    std::vector<float> comp_k;   // [max_seq / compress_ratio][ihd]
};

// Per-sequence recurrent state of the DeltaNet layers (hybrid models). Double-buffered per layer: a forward reads buffer `cur` and writes the other one,
// so the state of the committed position is never destroyed; the next forward decides how much of the pending chain to keep (hyb_commit).
struct DnLayerState {
    AlignedVec<float> S[2];        // [VH][dk][dv] f32
    AlignedVec<uint16_t> S16[2];   // [VH][dk][dv] f16 (opt-in LB_DN_F16=1)
    AlignedVec<float> conv[2];     // [(kernel-1)][C]: the last kernel-1 conv inputs, oldest first
    int cur = 0;
    // log of the pending chain (T <= kDnLogMax): replay of the first n tokens after a partial accept
    AlignedVec<float> lx, lk, ld, la;   // pre-conv qkv [T][C], normalised k [T][KH*dk], delta [T][VH*dv], decay a [T][VH]
    // Lazy rollback (HCW_LAZY): after a partial accept the replay of the first lazy_n logged tokens is NOT done at commit time. The base state stays in S16[cur ^ 1]
    // (cur has already been flipped) and the saved copy of the log (rk/rd/ra, same layout as lk/ld/la) is replayed IN PLACE inside the next DeltaNet forward,
    // right before that head's chain, so the state is read and written once instead of twice.
    int lazy_n = 0;
    AlignedVec<float> rk, rd, ra;
};

// KV cache for one sequence. Keys are stored AFTER RoPE (so cached keys never need re-rotation);
// Int8 mode keeps per-(layer, kv_head, position) fp32 scales. `len` is the number of valid positions;
// speculative rollback = lowering len (no data movement).
// Turbo MoE routing knobs (default = off = strict top-k). See Transformer::moe_turbo.
struct MoeTurbo {
    float alpha = 0.f;        // keep expert j >= min_k only while p[j] >= alpha * p[0]; 0 = off
    int min_k = 4;            // experts always kept
    int kmax = 0;             // hard cap on experts (0 = num_experts_per_tok)
    float mass = 2.f;         // stop adding experts once the kept softmax mass >= mass (>= 1 = off)
    float tau = 0.f;          // keep expert j >= min_k only while pr[j] / sum(top-K) >= tau (0 = off)
    int edge_layers = 0;      // first/last N layers use max(min_k, edge_min_k) as floor (0 = off)
    int edge_min_k = 6;
    bool prefill_prune = false;   // also prune when T > 1 (prefill / verify batches)
    bool mass_topk = false;       // mass is measured relative to the top-K (num_experts_per_tok) softmax mass instead of the full router softmax (top-p over the top-K)
    std::vector<int> kmax_layers; // per-layer cap on experts (index = layer; empty = none); a cap below the floor lowers the floor
    static constexpr float kTurboAlpha = 0.50f;   // --mode turbo = alpha 0.50 + min_k 6 (avg ~6.3 experts, KL ~0.03)
    static constexpr int kTurboMinK = 6;
    // probe knobs (env only, default off = strict unchanged): LB_MOE_MASS_TOPK=1 measures `mass` against the top-K mass (top-p over the top-8),
    // LB_MOE_KMAX_LAYERS=8,8,7,.. caps experts per layer. The --mode turbo2 preset built on them failed its eval gate and was removed.
    static std::vector<int> parse_layers(const char* s) {
        std::vector<int> v;
        for (const char* p = s; p && *p;) { v.push_back(std::atoi(p)); const char* c = std::strchr(p, ','); p = c ? c + 1 : nullptr; }
        return v;
    }
    // -1 = unset sentinel for every argument; explicit values win over --mode turbo, env is read first.
    void apply(bool turbo, float a, int mk, int kx, float ms, int edge, int edge_k, int pp, float tau_arg = -1.f) {
        from_env();
        if (turbo && alpha <= 0.f) { alpha = kTurboAlpha; min_k = kTurboMinK; }
        if (a >= 0.f) alpha = a;
        if (mk >= 0) min_k = mk;
        if (kx >= 0) kmax = kx;
        if (ms >= 0.f) mass = ms;
        if (edge >= 0) edge_layers = edge;
        if (edge_k >= 0) edge_min_k = edge_k;
        if (pp >= 0) prefill_prune = pp == 1;
        if (tau_arg >= 0.f) tau = tau_arg;
    }
    bool active() const { return alpha > 0.f || tau > 0.f || kmax > 0 || mass < 1.f || !kmax_layers.empty(); }
    void from_env() {
        if (const char* e = lb::env_get("MOE_ALPHA")) alpha = (float)std::atof(e);
        if (const char* e = lb::env_get("MOE_TAU")) tau = (float)std::atof(e);
        if (const char* e = lb::env_get("MOE_MIN_K")) min_k = std::atoi(e);
        if (const char* e = lb::env_get("MOE_KMAX")) kmax = std::atoi(e);
        if (const char* e = lb::env_get("MOE_MASS")) mass = (float)std::atof(e);
        if (const char* e = lb::env_get("MOE_EDGE")) edge_layers = std::atoi(e);
        if (const char* e = lb::env_get("MOE_EDGE_K")) edge_min_k = std::atoi(e);
        if (const char* e = lb::env_get("MOE_PREFILL_PRUNE")) prefill_prune = e[0] == '1';
        if (const char* e = lb::env_get("MOE_MASS_TOPK")) mass_topk = e[0] == '1';
        if (const char* e = lb::env_get("MOE_KMAX_LAYERS")) kmax_layers = parse_layers(e);
    }
};

struct KvCache {
    KvMode mode = KvMode::Int8;
    int layers = 0, kv_heads = 0, head_dim = 0, max_seq = 0;
    std::vector<int8_t> k8, v8;       // [layer][kv_head][pos][head_dim]
    std::vector<float> ks, vs;        // [layer][kv_head][pos][nb] (nb scales per head vector: head_dim/nb contiguous dims share one)
    int nb = 1;
    std::vector<float> kf, vf;        // F32 mode
    int len = 0;
    // Branch slices of a shared prompt (Transformer::fork_kv_slice): positions < base live in `shared`, slot 0 here is position `base`.
    int base = 0;
    const KvCache* shared = nullptr;
    void init(KvMode m, int layers, int kv_heads, int head_dim, int max_seq);
    size_t bytes() const;
};

// Live per-sequence state of a hybrid model (independent streams): its own KV cache, DeltaNet recurrent
// state, PLE conv/context state and QSA compressed-key cache, plus the DeltaNet commit bookkeeping.
// forward_seq() swaps this in around forward(), so N streams can be prefilled/decoded one at a time.
struct HybridSeqState {
    KvCache kv;
    std::vector<DnLayerState> dn;
    std::vector<PleLayerState> ple;
    std::vector<QsaLayerCache> qsa;
    int dn_pos = 0;
    bool dn_pending = false;
    int dn_pend_start = 0, dn_pend_T = 0;
    bool dn_logged = false;
};

// Snapshot of a hybrid model's per-sequence state at token position `pos` (prefix cache): the committed DeltaNet state (S + conv per DeltaNet layer) and a
// copy of the KV positions [0, pos) of every KV layer (full-attention layers + the MTP layer). Restoring it makes forward(start = pos) valid again.
struct HybSnapshot {
    int pos = 0;
    KvMode mode = KvMode::Int8;
    int kv_layers = 0, kv_heads = 0, head_dim = 0, nb = 1, max_seq = 0;
    bool dn_f16 = false;
    std::vector<AlignedVec<float>> S, conv;      // per layer (empty for full-attention layers)
    std::vector<AlignedVec<uint16_t>> S16;       // per layer when dn_f16 = true
    std::vector<std::vector<int>> ple_tok;
    std::vector<AlignedVec<float>> ple_conv;
    std::vector<std::vector<float>> qsa_raw_k, qsa_comp_k;
    int qsa_ihd = 0;
    std::vector<int8_t> k8, v8;                  // [layer*kv_head][pos][head_dim] (compact: stride pos, not max_seq)
    std::vector<float> ks, vs, kf, vf;
    size_t bytes() const {
        size_t n = k8.size() + v8.size() + (ks.size() + vs.size() + kf.size() + vf.size()) * 4;
        for (const auto& v : S) n += v.size() * 4;
        for (const auto& v : S16) n += v.size() * 2;
        for (const auto& v : conv) n += v.size() * 4;
        for (const auto& v : ple_tok) n += v.size() * sizeof(int);
        for (const auto& v : ple_conv) n += v.size() * 4;
        for (const auto& v : qsa_raw_k) n += v.size() * 4;
        for (const auto& v : qsa_comp_k) n += v.size() * 4;
        return n;
    }
};

struct ForwardOpts {
    bool draft = false;               // draft model: primary path only (use_res ignored)
    bool skip_layers = true;          // draft only: also skip the draft_layer_skip layers
    bool use_res = true;              // ignored when draft
    int logits_from = 0;              // compute logits for token indices >= logits_from (T => none)
    bool greedy = false;              // only the argmax of the logits is used: allows the exact 2-stage head
    bool screen_ok = true;            // false: never use the probabilistic 4-bit screened head (--screen-head) for this forward (any sampling request)
    // VELTRA_SAMP_SCREEN: sampling may use the screened head - surviving rows get exact int8
    // logits, excluded rows -inf (sampling sees the distribution over the support; it distorts only
    // around the rejected mass - measurable via same-seed agreement).
    bool screen_sampling = false;
    // REST union head (greedy verify passes only, needs --screen-head and screen_ok): the T <= 16 logits rows share ONE 4-bit scan of the head (the 256-row chunk stays in
    // L2 across the tokens) instead of streaming the full int8 head; head_cand[t] (or -1) is the drafted token whose exact score lifts the pruning threshold of position t.
    bool union_head = false;
    const int* head_cand = nullptr;
    int* greedy_argmax = nullptr;  // optional [Tl]: when greedy && screen1_on_, fills exact argmax ids directly without writing Tl*V logits
    const int* tree_parent = nullptr;  // optional [T]: tree_parent[0] = -1, tree_parent[t] in [0, t-1]
    const int* tree_depth = nullptr;   // optional [T]: tree_depth[0] = 0, tree_depth[t] = depth[parent[t]] + 1
};

// Weight-stationary batched decode (engine/batch_forward.cpp): one pass over the weights for T tokens of independent streams (or of several consecutive
// positions of one stream, e.g. a speculative verify chain). Every token carries its own position and KV slice; it attends only to its own slice.
struct BatchItem {
    int token = 0;
    int pos = 0;      // absolute position in its slice
    int slice = -1;   // KV slice id (Transformer::add_kv_slice); -1 = the main kv()
};
struct BatchOpts {
    int logits_from = 0;      // logits for items >= logits_from (T => none); layout [(T - logits_from)][vocab]
    bool greedy = false;      // only argmax is used (allows the exact 2-stage head on non-i8 models)
    bool screen_ok = false;   // allow the probabilistic 4-bit screened head when exactly one logits row is requested
    int fast = -1;            // -1 = prefill-sized forwards (T >= 64) use the weight-stationary K-quant kernel / tile scales (float order != T=1), 0 = never (bit-identical to B=1), 1 = always
    bool count_experts = false;   // accumulate unique-expert statistics (T <= 256)
    int* greedy_argmax = nullptr; // optional [T]: greedy rows get their exact argmax id written here instead of T*V logits (screened head)
};

struct MtpQ {   // sparse draft distribution (renormalized) for the rejection acceptance min(1, p/q)
    static constexpr int kMax = 96;
    int n = 0;
    int id[kMax] = {};
    float p[kMax] = {};
    float at(int tok) const { for (int i = 0; i < n; i++) if (id[i] == tok) return p[i]; return 0.f; }
};

class Transformer {
public:
    Transformer(const LbtFile& f, const ModelConfig& cfg, int max_ctx, KvMode kvmode, int n_threads, Isa isa);
    const ModelConfig& cfg() const { return cfg_; }
    KvCache& kv() { return kv_; }
    int n_threads() const { return pool_.size(); }
    Isa isa() const { return isa_; }
    const std::vector<char>& draft_skip_mask() const { return draft_skip_; }
    // Draft-only vocabulary shortlist (ids). Empty = full vocab. Verify passes always use the full head.
    void set_draft_vocab(const std::vector<int>& ids);

    // Vision overlay (Route A): precomputed image embeddings that replace the token embedding at the
    // given absolute prompt positions (the <|image_pad|> runs). Set by the Engine before prefill, cleared after.
    struct ImageOverlay {
        int image_token = -1;              // informational: the id the runs were detected for
        std::vector<int> pos;              // absolute start position of each image run
        std::vector<int> len;              // run length (grid tokens) per image
        std::vector<const float*> emb;     // len * hidden f32 row-major per image
        bool empty() const { return pos.empty(); }
        // Row of the embedding for absolute position p, or nullptr when p is not inside any image run.
        const float* row_at(int p, int hidden) const {
            for (size_t j = 0; j < pos.size(); j++)
                if (p >= pos[j] && p < pos[j] + len[j]) return emb[j] + (size_t)(p - pos[j]) * hidden;
            return nullptr;
        }
    };
    void set_image_overlay(const ImageOverlay* o) { img_overlay_ = o; }
    // Permanently restrict the output head to these token ids (others get -inf): fewer bytes streamed per token.
    void set_head_vocab(const std::vector<int>& ids);
    // Exact greedy head over ALL ids: INT8 screening with a per-row error bound, then f16 re-evaluation of every row
    // that could still be the maximum (non-candidates get -inf). The argmax equals the plain f16 head's argmax.
    void enable_exact_head();
    void lm_head_exact(const float* hidden, int Tl, float* logits);
    // Quantizes the output head to per-row INT8 (runtime, one-time). Halves head bandwidth. For files whose head is already
    // int8 (embed_dtype "i8", tied) nothing is copied: the head switches to int8 activations x int8 weights (dot_i8).
    void enable_int8_head();
    // Greedy-only screened head for int8 output heads: a 4-bit copy of the head (half the bytes) scores all rows, a per-row statistical error margin
    // (sigma from the 4-bit residual and the activation quantisation, `screen_sigma` sigmas) selects the rows that can still be the maximum, and only those
    // are re-scored with the exact int8 path (others get -inf). Used for single-token greedy steps; opt-in (probabilistic, not rigorous).
    // bits = 4 (default, per-row symmetric 4-bit copy, ~155 MB) or 2 (2-bit asymmetric copy, groups of 128 with f16 scale+min, ~88 MB; needs H % 1024 == 0,
    // else falls back to 4). The 2-bit copy has ~2-3x the residual, so more rows survive (default screen_sigma2 sigmas); same rerank and REST union head.
    void enable_screen_head(int bits = 4);
    int screen_bits() const { return screen_head_ ? screen_bits_ : 0; }
    // Calibration probe (lb_gen --screen-calib): raw screening estimate (logit units, before the rerank) and the per-row predicted 1-sigma error of every row.
    void screen_estimate(const float* hidden, float* est, float* sigma);
    // Unique experts used by the most recent forward() (sum over layers of the popcount of the union of the T tokens' routed experts; two uint64 words per layer = up to
    // 128 experts) = the number of expert weight blocks that pass streamed. Feeds the REST byte accountant (rest_index.h).
    long unique_experts_last() const { return moe_uniq_last_; }
    const std::vector<uint64_t>& expert_masks_last() const { return moe_mask_last_; }   // [layer][2]
    long screen_cand_sum = 0, screen_cand_max = 0, screen_cand_calls = 0;   // telemetry: rows re-scored by lm_head_screen (sum / max / calls)
    long head_screened_calls = 0, head_full_calls = 0;   // telemetry: single-token heads that used / could have used (screen enabled) the screened head
    float screen_sigma = 6.0f;    // 4-bit screener margin (sigmas)
    float screen_sigma2 = 7.0f;   // 2-bit screener margin (sigmas): calibrated near-top max |z| 4.53 on 4096 real states (4-bit: 4.08 at 6); mean rerank ~300 rows
    bool head_is_int8() const { return head8p_ != nullptr || (out_w_ && out_w_->dtype == DT_I8); }

    // Run T tokens at positions [start, start+T). Writes K/V for those positions (all non-skipped layers).
    // logits: [(T - logits_from)][vocab]. Does not modify kv().len (caller manages commits).
    void forward(const int* tokens, int T, int start, const ForwardOpts& o, float* logits);
    bool dn_batch_selftest(std::string* why);   // bit-exactness of hyb_deltanet_batch vs hyb_deltanet (T=1..8)
    // Independent hybrid streams: allocate a zeroed per-sequence state, run forward() with it swapped in,
    // and a token-exact self-test of prefill+decode through forward_seq vs the global single-stream path.
    HybridSeqState new_seq_state(int max_seq);
    void forward_seq(HybridSeqState& s, const int* tokens, int T, int start, const ForwardOpts& o, float* logits);
    // Packed prefill of several prompts in one weight pass (bit-identical to one forward_seq per prompt).
    bool prefill_packed(const int* const* toks, const int* lens, int nj, HybridSeqState* const* sts, std::string* why = nullptr);
    bool prefill_pack_selftest(std::string* why, const std::vector<std::vector<int>>& prompts);
    // Weight-stationary batched decode of T independent hybrid streams (one token each). seqs[t] is the
    // stream whose KV/DeltaNet/PLE state item t advances; items[t].pos is that token's absolute position.
    void forward_batch_hybrid(const BatchItem* items, int T, HybridSeqState* const* seqs, const BatchOpts& o, float* logits);
    bool seq_selftest(std::string* why);
    bool seq_selftest(std::string* why, const std::vector<int>& prompt, int steps);
    bool hybrid_batch_selftest(std::string* why);   // batched decode of N streams vs sequential forward_seq (token-exact)

    // Benchmark / parity hooks (lb_gen --bench-head / --head-parity): run only the output head on given post-norm hidden vectors.
    void head_only(const float* hidden, int Tl, float* logits) { lm_head(hidden, Tl, logits); }
    const float* hidden_buf() const { return h_.data(); }   // post output-norm hidden vectors of the last forward() with logits
    // Early-exit probe (lb_gen --exit-probe, engine/exit_probe.cpp; diagnostic, default off): if probe_layers is non-empty forward() copies the residual stream of the
    // LAST token after layer L (= after L layers, L in 1..num_layers) into probe_x[i*H..]. probe_logits = output_norm + head on such a vector: mode 0 = the normal head
    // (full logits), mode 1 = the raw 4-bit screening scores of enable_screen_head() (no int8 rerank).
    std::vector<int> probe_layers;
    // EAGLE drafter (apex_eagle.h): if aux_layers is non-empty forward() copies the residual stream after each listed layer for EVERY token into aux_rows
    // [T][aux_layers.size()][H] (read-only side copy, no effect on the computation).
    std::vector<int> aux_layers;
    std::vector<float> aux_rows;
    bool capture_h_final = false;
    // lab: exact output logit of one token for row `row` of the last captured h_final (int8 head only; NaN if unavailable)
    float exact_logit(int row, int tok) const {
        const int H = cfg_.hidden_size;
        if (row < 0 || (size_t)(row + 1) * H > h_final_rows.size() || !out_w_ || out_w_->dtype != DT_I8) return std::nanf("");
        const float* h = &h_final_rows[(size_t)row * H];
        const int8_t* r = (const int8_t*)out_w_->data + (size_t)tok * H;
        float s = 0.f;
        for (int i = 0; i < H; i++) s += h[i] * (float)r[i];
        return s * (out_scale_f_.empty() ? 1.f : out_scale_f_[tok]);
    }
    std::vector<float> h_final_rows;
    int hidden_size() const { return cfg_.hidden_size; }
    void embed_row(int id, float* dst) const;
    void lm_head_row(int id, float* dst) const;
    std::vector<float> probe_x;
    void probe_logits(const float* x, int mode, float* logits);
    // Turbo MoE routing (decode T=1; opt-in, default off = strict top-k, bit-identical): keep expert j (j >= min_k) only while p[j] >= alpha * p[0]
    // (probabilities after softmax, sorted descending) and the kept mass is below `mass`; kept weights are renormalised (norm_topk_prob). Env: LB_MOE_*.
    MoeTurbo moe_turbo;
    // --moe-k N: every token of every forward (prefill, verify, decode, batched, MTP) uses only its N most probable routed experts, their weights
    // renormalised. Applied the same way everywhere, so speculative verification stays exact for the pruned model. 0 = off (all routed experts).
    int moe_k = 0;
    // Per-layer expert budget (--moe-k-layers): entry l > 0 replaces moe_k for layer l; applied to every forward like moe_k. Empty = none.
    std::vector<int> moe_k_layer;
    // --shadow-full R --shadow-masks FILE (experimental quality emulation, off by default): the first R routed experts of a token run in full, every
    // further one keeps only the neurons set in its mask ([layers][experts][intermediate] bytes, 0/1). It reads the same bytes as before, so it
    // measures quality only, never speed. 0 / empty = off, the decoder is then unchanged.
    int shadow_full = 0;
    std::vector<uint8_t> shadow_mask;
    bool load_shadow_masks(const std::string& path);   // false when the file does not have exactly layers x experts x intermediate bytes
    // --teal-sparsity P: TEAL-style magnitude sparsity on the input of the MoE down projection. Per-layer thresholds come from a calibration pass:
    // teal_begin_calibration(), run public text through forward(), teal_finish_calibration(P). P <= 0 switches it off again.
    void teal_begin_calibration();
    void teal_finish_calibration(float P);
    bool teal_active() const { return teal_mode_ == 2; }
    std::string teal_report() const;   // zeroed share and (LB_TEAL_STATS=1) share of aligned column blocks that are entirely zero
    double moe_avg_experts() const { return moe_stat_tok_ ? (double)moe_stat_sel_ / (double)moe_stat_tok_ : 0.0; }   // avg experts per (decode token, layer)
    long moe_stat_tokens() const { return moe_stat_tok_; }
    int head_mode = -1;                                      // -1 = env/default, 0 = float x i8, 1 = two-plane s8, 2 = fast i8 x i8 head
    ThreadPool& pool() { return pool_; }
    // ---- hybrid prefix cache (engine/hybrid_forward.cpp): save the state right after a forward that ended at `pos` (commits the pending chain), restore it later.
    // save: false when this is not a hybrid model or the model is not at `pos`. restore: false when the snapshot does not fit this model's KV layout.
    bool hyb_snapshot_save(HybSnapshot* s, int pos);
    bool hyb_snapshot_restore(const HybSnapshot& s);
    // ---- batched decode (batch_forward.cpp)
    int add_kv_slice(int max_seq);                       // new empty KV slice (same layout as kv()); returns its id (>= 0)
    // New slice that shares the first prefix_len positions of the main kv() (which must hold them and stay unchanged while the slice lives) and has
    // room for `capacity` more. Only positions >= prefix_len may be written to it.
    int fork_kv_slice(int prefix_len, int capacity);
    KvCache& kv_slice(int id) { return id < 0 ? kv_ : *slices_[id]; }
    int num_kv_slices() const { return (int)slices_.size(); }
    void clear_kv_slices() { slices_.clear(); }          // drops every slice (their ids become invalid)
    bool gpu_active() const { return gpu_be_ != nullptr; }   // CUDA builds: MoE experts resident in VRAM run on the GPU
    // Runs T tokens (items[i].token at items[i].pos in KV slice items[i].slice). K/V of all items are written before attention of that layer, so items of one
    // stream at consecutive positions see each other (causal), items of different slices never do. For T < 64 (or fast == 0) every item's result is
    // bit-identical to running it alone at T=1. Does not touch KvCache::len.
    void forward_batch(const BatchItem* items, int T, const BatchOpts& o, float* logits);
    double batch_unique_experts() const { return batch_uniq_cnt_ ? (double)batch_uniq_sum_ / (double)batch_uniq_cnt_ : 0.0; }   // mean unique experts per (layer, step)
    void batch_stats_reset() { batch_uniq_sum_ = batch_uniq_cnt_ = 0; for (double& v : batch_prof_ms) v = 0; }
    double batch_prof_ms[8] = {0};   // LB_BPROF=1: ms in qkv / attention / o / moe / head / other

    // ---- MTP: Qwen3.6 native multi-token-prediction block (docs/qwen36_lbt_contract.md 2.5), loaded when the file has it (LB_MTP_OFF=1: never).
    // One gated full-attention MoE layer (index cfg.num_layers in layers_) with its own KV layer, the shared embedding and LM head.
    // Entry at position i: x = fc([pre_fc_norm_embedding(embed(next_i)), pre_fc_norm_hidden(norm?(hid_i))]) -> layer (RoPE position i) -> mtp.norm -> head.
    // hid: [T][H] hidden rows of positions start..start+T-1, next: the tokens at start+1..start+T. hnorm: 0 = hid as is, 1 = output_norm(hid), 2 = mtp.norm(hid).
    // Writes the MTP K/V of those positions. out_hidden (optional): [H] layer output of the last row (pre mtp.norm).
    // draft: returns the argmax of the last row over the draft head (ids [0, mtp_vocab) + set_mtp_extra ids), else -1.
    // rc3a weight normalisation (all forwards, batch-invariant): rc3_nrm N > kept: kept router weights are divided by kept + g * (top-N mass - kept) instead of
    // the kept mass (N = 6 with k5: the kept experts keep their k6 weights). 0 = off (renormalise over the kept experts as before).
    int rc3_nrm = 0;
    float rc3_nrm_g = 1.f;
    bool mtp_available() const { return mtp_l_ >= 0; }
    // rng/sp/q_out (VELTRA_MTP_SAMP=2): sample the draft from the MTP distribution over the draft
    // vocab (temperature/top-k/top-p like the target request) and write q back SPARSE to *q_out
    // (leaving n=0 = argmax/one-hot as before).
    bool head_screen_ready() const { return screen_head_; }   // --screen-head gebaut (4-bit/2-bit-Kopien existieren)
    // rng/sp/q_out (VELTRA_MTP_SAMP=2): sample the draft from the MTP distribution over the draft
    // vocab (temperature/top-k/top-p like the target request) and write q back SPARSE to *q_out
    // (leaving n=0 = argmax/one-hot as before).
    int mtp_step(const float* hid, const int* next, int T, int start, int hnorm, bool draft, float* out_hidden,
                 std::mt19937_64* rng = nullptr, const SamplingParams* sp = nullptr, MtpQ* q_out = nullptr);
    void set_mtp_extra(const std::vector<int>& ids) {
        mtp_extra_.clear();
        mtp_extra_seen_.assign((size_t)cfg_.vocab_size, 0);
        for (int id : ids) add_mtp_extra(id);
    }
    void add_mtp_extra(int id) {
        if (id < 16384 || id >= cfg_.vocab_size) return;
        if ((int)mtp_extra_seen_.size() != cfg_.vocab_size) mtp_extra_seen_.assign((size_t)cfg_.vocab_size, 0);
        if (mtp_extra_seen_[id] || mtp_extra_.size() >= 512) return;
        mtp_extra_seen_[id] = 1;
        mtp_extra_.push_back(id);
    }
    int mtp_vocab = 32768;
    float mtp_last_p() const { return mtp_p_; }             // softmax probability of the last draft within the draft vocabulary (confidence)
    int mtp_alt_id(int r) const { return (r >= 0 && r < 2) ? mtp_alt_id_[r] : -1; }
    float mtp_alt_p(int r) const { return (r >= 0 && r < 2) ? mtp_alt_p_[r] : 0.f; }
    void set_tree_capture(bool on) { tree_capture_ = on; if (!on) tree_tok_mask_.clear(); }
    const std::vector<uint64_t>& tree_tok_mask() const { return tree_tok_mask_; }
    void set_verify_reach(const float* reach, int n) { if (reach && n > 0) verify_reach_.assign(reach, reach + n); else verify_reach_.clear(); }
    void hyb_commit_path(const int* path, int n_keep);
    const float* resid_buf() const { return cfg_.has_hc() ? hyper_x_.data() : x_.data(); }    // pre output-norm hidden rows of every token of the last forward()
    int resid_dim() const { return cfg_.has_hc() ? cfg_.hc_count * cfg_.hidden_size : cfg_.hidden_size; }
    const std::vector<float>& mtp_last_logits_debug() const { return mtp_tmp_; }

private:
    void lm_head(const float* hidden, int Tl, float* logits);
    void lm_head_screen(const float* hidden, float* logits);
    void lm_head_screen_multi(const float* hidden, int Tl, const int* cand, float* logits);   // REST union head: Tl <= 16 tokens, one 4-bit scan
    bool union_head_ = false;
    const int* head_cand_ = nullptr;
    std::vector<uint8_t> h4_;              // [V][H/2] biased nibbles: byte j = (q[j]+8) | (q[j+H/2]+8) << 4
    std::vector<float> h4_step_, h4_eps_, h4_wn_;   // per row: logit units per code step, 4-bit residual sigma per unit |x|, |w|/sqrt(H)  (h4_eps_/h4_wn_ also for 2-bit)
    int screen_bits_ = 4;
    std::vector<uint8_t> h2_;              // [V][H/4] 2-bit codes 0..3; group g (128 values) = 32 bytes, byte j = q[j] | q[j+32] << 2 | q[j+64] << 4 | q[j+96] << 6
    std::vector<uint16_t> h2_sm_;          // [V][2*NG] f16, NG = H/128: NG scales then NG mins (logit units incl. the int8 row scale): w ~= min + scale * q
    // 2-bit only: the K hidden channels with the largest |output_norm weight| (the "massive activation" channels, ~70 % of |x|^2) are scored exactly: int8 head
    // columns [V][K] x int16 activations, and are left out of the 2-bit groups (their code is 0 and their activation is 0 there). K = 32 (LB_SCREEN2_K, multiple of 16).
    int screen2_k_ = 0;
    std::vector<int> h2_ch_;               // [K] channel ids (ascending)
    std::vector<int8_t> h2o_;              // [V][K] exact int8 head weights of those channels
    bool screen1_on_ = false;
    int screen1_k1_ = 8192, screen1_k2_ = 128, screen1_mtp_k1_ = 1024, screen1_mtp_k2_ = 64, screen1_mtp_v_ = 65536;
    AlignedVec<uint8_t> h1_lut_;           // [pad_rows(V)/64][H/8][64] LUT8 packed 1-bit sign weights (bit=1 iff w>=0)
    std::vector<uint32_t> h1_out_;         // [V] sign bits of the K<=32 outlier channels
    std::vector<float> h1_alpha_;          // [V] per-row 1a scale = mean(|w|) * row_scale
    float h1_alpha_mean_ = 0.f;            // mean(h1_alpha_) for 1-pass histogram range estimation
    std::vector<int> scr_bin_;             // reusable histogram bin scratch [Tl * V]
    std::vector<uint32_t> scr_lhist_;      // reusable Stage-1 histogram scratch
    std::vector<std::vector<int>> scr_chunk_cand_;
    struct ScreenX { std::vector<int8_t> xq; std::vector<float> xg, xo_f; std::vector<int16_t> xo; float xs = 1.f, xos = 0.f, xn = 0.f, dxn = 0.f; int32_t sumx = 0; };
    void screen_prep(const float* x, ScreenX* sx) const;
    void screen_chunk(int r0, int r1, const ScreenX& sx, float* est) const;   // est[r - r0] for rows [r0, r1), r1 - r0 <= 256
    void screen_2lvl_run(const float* hidden, int Tl, const int* cand, float* logits_out,
                         std::vector<int>* s3_ids, std::vector<float>* s3_vals, bool count_dg, int k1, int k2,
                         int v_limit = 0, const std::vector<int>* extra_ids = nullptr, int* argmax_out = nullptr);
    float screen_sg() const { return screen_bits_ == 2 ? screen_sigma2 : screen_sigma; }
    bool screen_head_ = false;
    bool lm_head_screen_ok_ = true;   // from ForwardOpts::screen_ok of the running forward
    bool lm_head_screen_sample_ = false;   // VELTRA_SAMP_SCREEN: screening allowed for this (sampling) forward
    float* screen_est_out_ = nullptr; // probe only: lm_head_screen() copies the raw 4-bit scores here and returns
    int* lm_head_argmax_ = nullptr;
    void probe_capture(int l, int T);
    // ---- hybrid (Gated DeltaNet) layers, engine/hybrid_forward.cpp
    void load_hybrid_layer(int i, LayerWeights& w);
    void load_mtp();
    int mtp_draft_argmax(const float* x);
    int mtp_draft_sample(const float* x, const SamplingParams* sp, std::mt19937_64* rng, MtpQ* q_out);
    int mtp_l_ = -1;                       // MTP layer index in layers_ (-1 = no MTP block)
    LbLinear mtp_fc_, mtp_fc_emb_, mtp_fc_hid_;
    LayerWeights::HcWeights hc_mixer_, mtp_hc_mixer_;
    std::vector<float> mtp_pre_emb_, mtp_pre_hid_, mtp_norm_, mtp_cat_, mtp_tmp_, mtp_in_;
    std::vector<int> mtp_extra_;
    std::vector<uint8_t> mtp_extra_seen_;
    struct MtpBest { float v; int id; float s; };   // per chunk: best score, its id, sum of exp(score - v)
    std::vector<MtpBest> mtp_best_;
    std::vector<float> mtp_scores_;   // draft-vocab scores [0,N) (scratch, used only by mtp_draft_sample)
    std::vector<float> mtp_x_sc_;     // prompt-extra scores with id >= N (overlapping ids already sit in [0,N))
    std::vector<int> mtp_xi_;         // indices of the extras used in mtp_extra_
    std::vector<float> mtp_kscr_;     // scratch for the top-k threshold (copy of the support scores)
    float mtp_p_ = 0.f;
    int mtp_alt_id_[2] = {-1, -1};
    float mtp_alt_p_[2] = {0.f, 0.f};
    bool tree_capture_ = false;
    std::vector<uint64_t> tree_tok_mask_;
    std::vector<float> verify_reach_;
    bool tree_active_ = false;
    std::vector<int> tree_parent_, tree_depth_;
    void hyb_begin(int start, int T, const ForwardOpts& o);          // commit / roll back the pending DeltaNet chain so that the state is at `start`
    void hyb_lazy_flush(int l);                                     // eager replay of a pending lazy rollback of layer l (S16[cur^1] -> S16[cur])
    void hyb_lazy_flush_all();
    void hyb_commit(int n);                                         // keep the first n tokens of the pending chain (n == pend_T: just swap the buffers)
    void hyb_mixer(int layer, int T, int start, bool use_res);      // h_ (normed) -> x_ += mixer output, for a DeltaNet or a gated full-attention layer
    void hyb_deltanet(int layer, int T, bool use_res, DnLayerState* st_in = nullptr,
                      const float* h_in = nullptr, float* out = nullptr);  // h_ -> o_; st_in = per-stream state (default dn_[layer])
    void hyb_deltanet_batch(int layer, int T, DnLayerState* const* st, bool use_res);  // batched decode: row t advances st[t]
    void hyb_attention(int layer, int T, int start, bool use_res, const float* h_in = nullptr, float* out = nullptr,
                       KvCache* const* kvs = nullptr, const int* poss = nullptr);  // h_ -> o_; kvs/poss = per-row KV slices (batched decode)
    void hyb_shared_expert(const LayerWeights& w, int T, bool use_res);   // o_ += sigmoid(h_ . sh_router) * shared_expert(h_)
    void hyb_hc_pre(const LayerWeights::HcWeights& hc, const float* hyper, int T, bool use_res, float* mixed_out, float* inj_out);
    void hyb_hc_inject(float* hyper, const float* sub_out, const float* inj, int T);
    // F5: the inject that is immediately followed by an hc_pre on the same rows may be deferred into that pre's (fused) row hook; `allow` = the caller guarantees
    // nothing reads hyper_x_ in between. hyb_hc_pre applies or flushes a pending inject before doing anything else.
    void hyb_hc_inject_defer(float* hyper, const float* sub_out, const float* inj, int T, bool allow);
    void hyb_hc_flush_pending();
    struct HcPending { bool on = false; float* hyper = nullptr; const float* sub = nullptr; int T = 0; float inj[256]; } hc_pend_;
    void hyb_ple(int l, const int* tokens, int T, bool use_res, float* hyper = nullptr, PleLayerState* ple = nullptr);
    void attention_qsa(int layer, const float* q, const float* iq, int T, int start, float* out);
    bool hybrid_ = false;
    std::vector<DnLayerState> dn_;                                  // indexed by layer (empty for full-attention layers)
    std::vector<PleLayerState> ple_st_;
    std::vector<QsaLayerCache> qsa_kv_;
    std::vector<float> hyper_x_, hc_inj_, hc_norm_buf_, hc_d_buf_, hc_u_buf_;
    std::vector<float> ple_emb_buf_, ple_key_, ple_val_, ple_q_, ple_gv_, ple_gvn_, ple_conv_out_;
    std::vector<float> qsa_qk_, qsa_iq_;
    std::vector<float> qsa_ps_acc_, qsa_ps_m_, qsa_ps_e_;            // flash-decoding slice partials (long-context T=1)
    int dn_pos_ = 0;                                                // tokens consumed by the committed state
    bool dn_pending_ = false;
    int dn_pend_start_ = 0, dn_pend_T_ = 0;
    bool dn_logged_ = false;                                        // the pending chain has a replay log
    bool dn_f16_ = lb::env_get("DN_F16") && std::atoi(lb::env_get("DN_F16")) != 0;   // store DeltaNet recurrent state S in fp16 (VELTRA_DN_F16=1)
    bool dn_nt_ = true;                                             // non-temporal state writes (enabled only when total state > 75% of L3)
    bool sh_done_in_moe_ = false;
    int rope_half_ = 0;
    std::vector<float> hy_qkv_, hy_z_, hy_ab_, hy_qn_, hy_kn_, hy_y_, hy_delta_, hy_a_, hy_qg_, hy_gate_, hy_sg_, hy_su_, hy_st_, hy_sy_, hy_o_;
    void attention(int layer, const float* q, int T, int start, float* out);
    void attention_tree(int layer, const float* q, int T, int start, float* out);
    void attention_gqa(int layer, const float* q, int T, int start, float* out);
    bool attn_force_old_ = false;      // debug (LB_ATTN_CHECK): run the old kernel inside attention()
    std::vector<float> attn_part_;     // split-chunk attention partials
    std::vector<int> attn_cnt_;
    void moe_ffn(const LayerWeights& w, int T, bool use_res);  // h_ -> o_
    void teal_apply(float* a, size_t rows, int cols);          // a: [rows][cols] down_proj input of layer moe_layer_
    static constexpr int kTealBins = 160, kTealWidths = 4;     // 4 bins per octave from 2^-30; block widths 4, 16, 32, 256
    int teal_mode_ = 0;                                         // 0 off, 1 collecting, 2 applying
    float teal_p_ = 0.f;
    std::vector<uint64_t> teal_hist_;                           // [layers + 1][kTealBins]
    std::vector<float> teal_thr_;
    uint64_t teal_zeroed_ = 0, teal_seen_ = 0, teal_blocks_[kTealWidths] = {0}, teal_zero_blocks_[kTealWidths] = {0};
    int moe_layer_ = 0;
    long moe_uniq_last_ = 0;
    std::vector<uint64_t> moe_mask_last_;
    std::vector<float> scr_est_;
    long moe_stat_sel_ = 0, moe_stat_tok_ = 0;
    std::vector<int> moe_tk_n_;   // per token in the chunk: number of selected experts (<= K)

    const LbtFile& f_;
    ModelConfig cfg_;
    Isa isa_;
    ThreadPool pool_;
    KvCache kv_;
    const ImageOverlay* img_overlay_ = nullptr;   // image embeddings for the current prefill (not owned)
    std::vector<LayerWeights> layers_;
    std::vector<char> draft_skip_;
    std::vector<int> draft_vocab_;
    std::vector<int> head_vocab_;
    std::vector<int8_t> xq8_;
    std::vector<float> xsc_, xeps_, xnw_;  // per-row scale, error bound ||w-sc*q||, ||sc*q||
    std::vector<int32_t> xsw_;             // per-row sum of the int8 codes
    bool lm_head_exact_ = false;
    bool lm_head_draft_ = false;
    std::vector<uint16_t> head_f16_;   // heap copy of the f16 lm_head (mapped file pages are slower to stream)
    const uint16_t* head_ptr_ = nullptr;
    std::vector<int8_t> head8_;
    std::vector<float> head8_scale_;
    const int8_t* head8p_ = nullptr;        // active int8-activation head: head8_ copy, or the file's own int8 rows
    const float* head8s_ = nullptr;         // per-row scales for head8p_
    std::vector<float> out_scale_f_;        // f32 copy of the file's int8 head row scales (embed_dtype i8)
    std::vector<float> out_norm_;
    // embeddings / output head
    const TensorRef* tok_emb_ = nullptr;
    const TensorRef* tok_scale_ = nullptr;   // when embeddings are int8
    const TensorRef* out_w_ = nullptr;
    const TensorRef* out_scale_ = nullptr;
    std::vector<float> rope_cos_, rope_sin_;  // [max_ctx][head_dim/2]
    // scratch (grown on demand)
    std::vector<float> x_, h_, q_, k_, v_, att_, o_, g_, u_, tmp_, eh_, ey_, qk_tmp_;
    // MoE scratch (kept across calls: no allocation on the decode path)
    std::vector<std::unique_ptr<KvCache>> slices_;               // batched-decode KV slices (stable addresses)
    long batch_uniq_sum_ = 0, batch_uniq_cnt_ = 0;
    void attention_gqa_batch(int layer, const float* q, int T, const int* pos, KvCache* const* kv, float* out);
    std::vector<int> bat_pos_, bat_order_;
    std::vector<KvCache*> bat_kv_;
    std::vector<std::vector<std::pair<int, float>>> moe_list_;   // per expert: (token in chunk, routing weight)
    std::vector<int> moe_off_, moe_order_;
    std::vector<float> moe_lg_, moe_pr_, moe_g_, moe_u_, moe_t_, moe_tk_w_;
    std::vector<int> moe_tk_e_, moe_tk_i_;                       // per (token, k): expert, row within the expert's list; weight in moe_tk_w_
    std::vector<LinJob> moe_jobs_;
    ApexPrep apex_hp_;                  // APEX_PREP / APEX_FLOW: int8 planes of the MoE input of one layer
    ApexFlowPtr apex_flow_;
    std::vector<int8_t> shq_q_; std::vector<float> shq_ss_; std::vector<int> moe_tokidx_;   // exp_42: token-shared quantised MoE input
    std::vector<int> apex_tok_;         // token index of every routed row (order of moe_off_)
    std::vector<ApexExpert> apex_ex_;
    bool all_moe_ = false;                                       // every layer is MoE: dense MLP scratch is never needed
    LinearScratch lscratch_;
    // CUDA builds only (engine/backend.h): MoE experts whose weights are resident in VRAM run on the GPU, one grouped launch per
    // projection; everything else stays on the CPU kernels. Off unless built with -DVELTRA_CUDA=ON and a GPU is present (env VELTRA_CUDA=0 disables).
    std::unique_ptr<ComputeBackend> cpu_be_, gpu_be_;
    void run_moe_jobs();

    void linear(const LbLinear& w, const float* in, int T, float* out, bool use_res);
};

// Head-vocabulary helpers shared by lb_gen / the engine: ids from a text file (one per line or comma/space separated; '#' starts a comment),
// and the always-kept ids (all ids < n_first, the model's eos ids and the special ids 151643..151699 so generation can terminate).
bool load_id_list_file(const std::string& path, std::vector<int>* ids, std::string* err);
std::vector<int> head_vocab_ids(const ModelConfig& cfg, int n_first, const std::vector<int>& extra);

// One independent stream of a batched generation (engine/hybrid_forward.cpp, hybrid_generate_batch).
struct HybridBatchJob {
    const std::vector<int>* prompt = nullptr;
    const GenOptions* opt = nullptr;
    std::function<bool(int)> on_token;   // raw generated token; return false to cancel
    std::function<void()> on_done;       // optional: called as soon as this stream finished (stats are final)
    GenStats stats;
};
// Mid-batch admission: appends up to `active`-aware extra jobs to `jobs` and returns how many it added.
// The callback may append at most (cap - active) entries, where cap is the caller's batch limit.
using HybridAdmitFn = std::function<int(std::vector<HybridBatchJob>& jobs, int active)>;
// Prefill + batched decode of N independent hybrid streams. Returns false (no work done) when the
// batch is not eligible (non-hybrid, QSA context, test-time search, empty prompt). When `admit` is set,
// new streams are pulled into the running batch as slots free up (each one prefilled like the initial
// batch, so its tokens stay identical to the single-stream path).
bool hybrid_generate_batch(Transformer& model, const ModelConfig& cfg, std::vector<HybridBatchJob>& jobs,
                           const HybridAdmitFn& admit = nullptr);

}  // namespace lb
