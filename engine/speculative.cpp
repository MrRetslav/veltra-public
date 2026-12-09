#include "speculative.h"
#include "dgprof.h"
#include "apex_chain.h"
#include "apex_calib.h"
#include "apex_dtc.h"
#include "apex_eagle.h"
#include <cstring>
#include <memory>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <numeric>

#include "lb_common.h"
#include "rest_index.h"

namespace lb {

// Defined in hybrid_forward.cpp: zeroes the MICRO/ATSPLIT accumulators so the
// decode-phase profile excludes prefill.
void micro_reset();

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

namespace {
int g_prefill_chunk = lb::env_get("PREFILL_CHUNK") ? std::max(1, std::atoi(lb::env_get("PREFILL_CHUNK"))) : 64;
}
int prefill_chunk() { return g_prefill_chunk; }
void set_prefill_chunk(int n) { if (n > 0) g_prefill_chunk = n; }

int argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

void sampling_probs(const float* logits, int V, const SamplingParams& sp, std::vector<float>& out) {
    out.assign(V, 0.f);
    if (sp.temperature <= 0.f) { out[argmax(logits, V)] = 1.f; return; }
    const float inv_t = 1.f / sp.temperature;
    float m = logits[0];
    for (int i = 1; i < V; i++) m = std::max(m, logits[i]);
    // top-k threshold
    float thresh = -INFINITY;
    if (sp.top_k > 0 && sp.top_k < V) {
        std::vector<float> tmp(logits, logits + V);
        std::nth_element(tmp.begin(), tmp.begin() + (sp.top_k - 1), tmp.end(), std::greater<float>());
        thresh = tmp[sp.top_k - 1];
    }
    double sum = 0;
    for (int i = 0; i < V; i++) {
        if (logits[i] < thresh) continue;
        out[i] = std::exp((logits[i] - m) * inv_t);
        sum += out[i];
    }
    for (auto& p : out) p = (float)(p / sum);
    if (sp.top_p < 1.f) {
        std::vector<int> idx;
        idx.reserve(V);
        for (int i = 0; i < V; i++) if (out[i] > 0) idx.push_back(i);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return out[a] > out[b] || (out[a] == out[b] && a < b); });
        double c = 0;
        size_t keep = idx.size();
        for (size_t j = 0; j < idx.size(); j++) { c += out[idx[j]]; if (c >= sp.top_p) { keep = j + 1; break; } }
        double s2 = 0;
        for (size_t j = 0; j < keep; j++) s2 += out[idx[j]];
        for (size_t j = keep; j < idx.size(); j++) out[idx[j]] = 0.f;
        for (size_t j = 0; j < keep; j++) out[idx[j]] = (float)(out[idx[j]] / s2);
    }
}

static int sample_from(const std::vector<float>& p, std::mt19937_64& rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double c = 0;
    int last = 0;
    for (size_t i = 0; i < p.size(); i++) {
        if (p[i] <= 0.f) continue;
        c += p[i]; last = (int)i;
        if (u < c) return (int)i;
    }
    return last;
}

// ------------------------------------------------------------------------------------ n-gram
void NgramIndex::index_upto(const std::vector<int>& ctx, size_t limit) {
    limit = std::min(limit, ctx.size());
    for (size_t e = indexed_ + 1; e <= limit; e++) {
        if (e >= 3) map3_[key(&ctx[e - 3], 3)] = (int)e;
        if (e >= 4) map4_[key(&ctx[e - 4], 4)] = (int)e;
    }
    indexed_ = std::max(indexed_, limit);
}

std::vector<int> NgramIndex::propose(const std::vector<int>& ctx, int max_len, bool allow3, int min_match) {
    const size_t S = ctx.size();
    auto take = [&](int e) {
        std::vector<int> r;
        // continuation of the earlier occurrence; if it runs into the end of the context the match overlaps itself
        // (a repeating pattern of period S-e), so keep extending it periodically
        const size_t period = S - (size_t)e;
        for (int k = 0; k < max_len && period > 0; k++) r.push_back(ctx[(size_t)e + (size_t)k % period]);
        return r;
    };
    auto long_enough = [&](int e) {
        if (min_match <= 0) return true;
        int ml = 0;
        while (ml < 64 && (size_t)ml < S && (long)e - 1 - ml >= 0 && ctx[S - 1 - ml] == ctx[(size_t)e - 1 - ml]) ml++;
        return ml >= min_match;
    };
    period_ = 0;
    if (S >= 4) {
        auto it = map4_.find(key(&ctx[S - 4], 4));
        if (it != map4_.end() && (size_t)it->second < S && long_enough(it->second)) { auto r = take(it->second); if (!r.empty()) { period_ = (int)(S - (size_t)it->second); return r; } }
    }
    if (allow3 && S >= 3) {
        auto it = map3_.find(key(&ctx[S - 3], 3));
        if (it != map3_.end() && (size_t)it->second < S && long_enough(it->second)) { auto r = take(it->second); if (!r.empty()) { period_ = (int)(S - (size_t)it->second); return r; } }
    }
    return {};
}

// ------------------------------------------------------------------------------------ decoder
GenStats SpecDecoder::run(const std::vector<int>& prompt, const GenOptions& opt, const std::vector<int>& eos_ids,
                          const TokenSink& sink, int reuse) {
    committed_.clear();
    GenStats st;
    const ModelConfig& cfg = m_.cfg();
    const int V = cfg.vocab_size;
    if (prompt.empty()) fail("empty prompt");
    KvCache& kv = m_.kv();
    kv.len = 0;
    if (reuse < 0 || reuse > (int)prompt.size() - 1) reuse = 0;
    {  // draft shortlist: ids 0..8191 (frequent BPE tokens) + unique prompt tokens
        std::vector<int> sl;
        for (int i = 0; i < 8192 && i < V; i++) sl.push_back(i);
        sl.insert(sl.end(), prompt.begin(), prompt.end());
        m_.set_draft_vocab(sl);
    }
    std::mt19937_64 rng(opt.sampling.seed ? opt.sampling.seed : 0x9e3779b97f4a7c15ull);
    const bool greedy = opt.sampling.temperature <= 0.f;
    // The 4-bit screened head (--screen-head) is probabilistic and writes -inf to excluded ids, so it is only allowed for plain argmax decoding:
    // temperature 0 (the server default when "temperature" is absent) and no top_p / top_k restriction. Anything else scores every id exactly.
    const bool screen_ok = greedy && opt.sampling.top_p >= 1.f && opt.sampling.top_k <= 0;
    const long scr0 = m_.head_screened_calls, full0 = m_.head_full_calls;
    const SpecOptions& so = opt.spec;
    auto is_stop = [&](int t) {
        return std::find(eos_ids.begin(), eos_ids.end(), t) != eos_ids.end() ||
               std::find(opt.stop_tokens.begin(), opt.stop_tokens.end(), t) != opt.stop_tokens.end();
    };

    // ---- MTP (native multi-token prediction block, greedy argmax requests only): drafts come from the model's own MTP layer, verification is the
    // usual exact batched forward, so the output is token-identical to plain greedy decoding. MTP entry i = (hidden of position i, token i+1) at
    // RoPE position i; its K/V must exist for every position, so the prompt is run through the MTP layer too (one extra layer of prefill).
    const bool mtp_on = so.mtp && greedy && opt.sampling.top_p >= 1.f && opt.sampling.top_k <= 0 && m_.mtp_available() && (reuse == 0 || reuse_mtp_valid);
    static const int mtp_hn_env = lb::env_get("MTP_H") ? std::atoi(lb::env_get("MTP_H")) : 1;        // main hidden into MTP: 0 = pre output_norm, 1 = post output_norm
    static const int mtp_rn_env = lb::env_get("MTP_R") ? std::atoi(lb::env_get("MTP_R")) : 1;        // recursive (2nd draft) hidden: 0 = pre mtp.norm, 1 = post mtp.norm (measured: 1 is better, 93% vs 79% on code)
    const int mtp_hn = cfg.has_hc() ? 0 : mtp_hn_env;
    const int mtp_rn = cfg.has_hc() ? 0 : mtp_rn_env;
    static const int mtp_fixed = lb::env_get("MTP_FIXED") ? std::atoi(lb::env_get("MTP_FIXED")) : -1;   // experiments: force k drafts per pass (-1 = byte accountant)
    static const int mtp_vocab = lb::env_get("MTP_VOCAB") ? std::atoi(lb::env_get("MTP_VOCAB")) : 32768;   // draft head: ids [0, N) + prompt ids
    static const bool mtp_trace = lb::env_get("MTP_TRACE") != nullptr;
    const int H = cfg.hidden_size, RH = m_.resid_dim();
    std::vector<float> mh, mhout(RH);   // pending MTP entries: hidden rows + next tokens of positions [mstart, mstart + mt.size()) (always ends at kv.len)
    std::vector<int> mt;
    int mstart = 0;
    if (mtp_on) {
        m_.mtp_vocab = mtp_vocab;
        std::vector<int> ex;
        for (int t : prompt) if (t >= 16384) ex.push_back(t);
        for (int t : eos_ids) if (t >= 16384) ex.push_back(t);
        for (int t = 151643; t < std::min(cfg.vocab_size, 151700); t++) ex.push_back(t);
        for (int t = 248044; t < std::min(cfg.vocab_size, 248076); t++) ex.push_back(t);
        std::sort(ex.begin(), ex.end());
        ex.erase(std::unique(ex.begin(), ex.end()), ex.end());
        m_.set_mtp_extra(ex);
    }

    // EAGLE-3 drafter (apex_eagle.h): only next to plain greedy lookup chains (--apex); proposals only, every token comes from the target's verify pass
    EagleDrafter* eag = nullptr;
    bool eag_tracks_only = false;   // sampling request: keep the residual rows for the next greedy request, build and draft nothing
    {
        const char* ep = lb::env_get("APEX_EAGLE");
        const bool wanted = ep && *ep && std::strcmp(ep, "0") != 0;
        std::string why;       // every condition that refuses the drafter for this request
        std::string sampled;   // sampling request: no drafting, but the draft state keeps following the slot (read-only copy of the residual rows)
        if (wanted) {
            if (!apex_chain_opts().chain) why += " no-apex-chains";
            if (!so.enabled) why += " speculative-off";
            if (!so.ngram) why += " no-ngram-lookup";
            if (so.neural) why += " neural-drafts";
            if (so.rest) why += " rest";
            if (mtp_on) why += " mtp";
            if (!greedy) sampled += " sampling(temperature>0)";
            if (opt.sampling.top_p < 1.f) sampled += " top_p<1";
            if (opt.sampling.top_k > 0) sampled += " top_k>0";
            if (cfg.num_layers != 48 || H != 2048) why += " model-shape";
            if (prompt.size() < 2) why += " prompt<2-tokens";
        }
        if (wanted && why.empty()) {
            static std::unique_ptr<EagleDrafter> inst;
            static Transformer* owner = nullptr;
            if (!inst || owner != &m_) {
                inst.reset(new EagleDrafter());
                std::string err;
                if (!inst->load(ep, &m_, &err)) fail("--apex-eagle: " + err);
                owner = &m_;
                std::fprintf(stderr, "[eagle] drafter loaded: %s\n", ep);
            }
            eag = inst.get();
            // prefix cache: the target resumes at `reuse` whether or not the drafter is on; only the draft state is rewound to the same point.
            // A state that does not reach that point (the slot was last written by a request without the drafter, e.g. a sampled one) is left
            // alone and this request runs without the drafter.
            eag->select(kv_slot);
            if (eag->covers(prompt, reuse)) {
                eag->rewind(reuse);
                eag_tracks_only = !sampled.empty();
                if (eag_tracks_only)   // chain_on is false for sampling requests, so nothing is drafted; pairs are built at the next greedy request
                    std::fprintf(stderr, "[eagle] drafter not used for this request:%s, draft state tracked only (cached=%d slot=%d)\n", sampled.c_str(), reuse, kv_slot);
                else
                    std::fprintf(stderr, "[eagle] request: slot=%d prompt=%zu cached=%d pending_pairs=%d\n", kv_slot, prompt.size(), reuse, eag->pending_pairs());
            } else {
                std::fprintf(stderr, "[eagle] drafter not used for this request:%s draft-state-reaches-%d-of-cached (cached=%d slot=%d)\n", sampled.c_str(), eag->reach(prompt), reuse, kv_slot);
                eag = nullptr;
            }
        } else if (wanted) {
            std::fprintf(stderr, "[eagle] drafter not used for this request:%s%s (cached=%d)\n", why.c_str(), sampled.c_str(), reuse);
        }
    }
    m_.aux_layers.clear();
    if (eag) m_.aux_layers = {2, 24, 45};
    const double tst0 = (double)m_.moe_stat_tokens(), tss0 = m_.moe_avg_experts() * tst0;

    // ---- prefill all but the last prompt token
    const auto t_pre0 = Clock::now();
    const int P = (int)prompt.size();
    if (P > kv.max_seq - 2) fail("prompt longer than context window");
    {
        ForwardOpts fo; fo.logits_from = 1 << 30;
        kv.len = reuse;
        const int chunk = prefill_chunk();
        // Chunk plan: boundaries at multiples of `chunk` (the same for every prompt, so a resumed prefill splits the rest exactly like a cold one) plus one
        // extra boundary at snap_at (hybrid prefix cache snapshot position). Prefill results do not depend on where pieces of >= 16 tokens are cut.
        for (int i = reuse; i < P - 1;) {
            int c = std::min(cfg.hybrid() ? chunk - i % chunk : chunk, P - 1 - i);   // (other models: unchanged, pieces start at `reuse`)
            if (snap_at > i) c = std::min(c, snap_at - i);
            fo.logits_from = c;
            m_.forward(&prompt[i], c, i, fo, nullptr);
            kv.len += c;
            if (eag) {
                eag->push_aux(m_.aux_rows.data(), c);
                if (!eag_tracks_only) eag->catch_up(prompt, eag->positions() - 1);   // draft K/V of the prompt (counted as prefill time)
            }
            if (mtp_on) {   // MTP K/V of positions i .. i+c-1 (next tokens prompt[i+1 .. i+c])
                const auto t_m0 = Clock::now();
                mh.assign(m_.resid_buf(), m_.resid_buf() + (size_t)c * RH);
                m_.mtp_step(mh.data(), &prompt[i + 1], c, i, mtp_hn, false, nullptr);
                st.mtp_s += secs(t_m0, Clock::now());
            }
            if (on_snapshot && snap_at > 0 && i + c == snap_at) on_snapshot(snap_at, mtp_on);   // hybrid prefix cache: model state right after position snap_at
            i += c;
        }
        mh.clear();
        mstart = P - 1;
    }
    st.prompt_tokens = P;
    st.prefill_s = secs(t_pre0, Clock::now());
    if (lb::env_get("MICRO") || lb::env_get("ATSPLIT")) micro_reset();

    std::vector<int> ctx = prompt;
    int last = prompt[P - 1];
    ngram_.reset();
    int K = std::clamp(so.k_init, so.k_min, so.k_max);
    double ema = 0.7, ngram_ema = 0.6;
    // REST (--rest): static retrieval index + calibrated cost/benefit gate. Greedy only: it never touches sampling requests.
    const bool rest_on = so.rest && so.enabled && greedy && opt.sampling.top_p >= 1.f && opt.sampling.top_k <= 0 && !mtp_on;
    // MTP byte accountant: k drafts cost a verify pass of T = k + 1 (relative cost kMtpCost[k], measured on Qwen3.6: 64.1 / 86.4 / 100.0 / 114.0 ms).
    // The first draft is always computed (its MTP layer work is needed for the K/V anyway; the draft head is ~3% of a pass). Its softmax
    // confidence p (within the draft vocabulary) picks a bucket whose online acceptance c(p) is calibrated on EVERY step, verified or not
    // (shadow: the true next token is known after the pass). Then k = argmax over {0..kcap} of expected tokens / verify cost, with
    // expected tokens = 1 + c1 + c1*c2 + ...; speculative recursive drafts beyond the 1st are only computed when they could win.
    static constexpr int kMtpMax = 14;
    double mcost[kMtpMax + 1] = {1.0, 1.25, 1.45, 1.68, 1.90, 2.15, 2.40, 2.65, 2.90, 3.15, 3.40, 3.65, 3.90, 4.15, 4.40};
    if (lb::env_get("MTP_MCOST_HYB") && std::atoi(lb::env_get("MTP_MCOST_HYB")) != 0) {
        const double hyb[kMtpMax + 1] = {1.0, 1.18, 1.32, 1.45, 1.56, 1.66, 1.75, 1.84, 1.93, 2.02, 2.11, 2.20, 2.29, 2.38, 2.47};
        for (int j = 0; j <= kMtpMax; j++) mcost[j] = hyb[j];
    }
    // Measured Qwen4 verify-pass costs (ms/pass relative to T=1): T=2 1.33x, T=3 1.70x, T=4 1.94x, T=5 2.30x.
    // The Qwen3.6 default (1.25/1.45/1.68/1.90) is too optimistic for T>=3, so the accountant over-verifies.
    if (lb::env_get("MTP_MCOST_Q4") && std::atoi(lb::env_get("MTP_MCOST_Q4")) != 0) {
        const double q4[kMtpMax + 1] = {1.0, 1.33, 1.70, 1.94, 2.30, 2.58, 2.84, 3.08, 3.32, 3.56, 3.80, 4.04, 4.28, 4.52, 4.76};
        for (int j = 0; j <= kMtpMax; j++) mcost[j] = q4[j];
    }
    ApexChain lchain;                         // VELTRA_MTP_LONG: longest-suffix copy proposals (shadow-calibrated on every pass)
    double lcost[kApexChainMax + 2];          // lcost[k] = verify cost of k drafts (T = k + 1) relative to T = 1, learned online (prior = mcost, then +slope per row)
    for (int k = 0; k <= kApexChainMax + 1; k++) lcost[k] = k <= kMtpMax ? mcost[k] : mcost[kMtpMax] + (k - kMtpMax) * std::max(0.20, mcost[kMtpMax] - mcost[kMtpMax - 1]);
    double lcostT[kApexChainMax + 2];         // by verify length T for ApexChain::choose (cost[T], T = 1..15)
    static constexpr int kMtpB = 6;
    auto mtp_bucket = [](float p) { return p < 0.3f ? 0 : p < 0.5f ? 1 : p < 0.7f ? 2 : p < 0.85f ? 3 : p < 0.95f ? 4 : 5; };
    double mcal[kMtpMax][kMtpB], mcaln[kMtpMax][kMtpB];
    for (int j = 0; j < kMtpMax; j++) for (int b = 0; b < kMtpB; b++) {
        static constexpr double pr[kMtpB] = {0.2, 0.4, 0.6, 0.77, 0.9, 0.97};
        static constexpr double dec[kMtpMax] = {1.0, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78, 0.76, 0.74, 0.72, 0.70};
        mcal[j][b] = pr[b] * dec[j];
        mcaln[j][b] = 2;
    }
    static const bool mtp_fast_cal = lb::env_get("MTP_FAST_CAL") && std::atoi(lb::env_get("MTP_FAST_CAL")) != 0;
    auto mtp_cal = [&](int j, int b, bool hit) {
        const double cap = mtp_fast_cal ? 12.0 : 64.0;
        mcaln[j][b] = std::min(mcaln[j][b] + 1, cap);
        mcal[j][b] += ((hit ? 1.0 : 0.0) - mcal[j][b]) / mcaln[j][b];
    };
    double mdc = 0.05, mbase = 40.0;
    int md[kMtpMax], mb[kMtpMax] = {};   // drafts computed this step (verified or not) and their confidence buckets
    for (int j = 0; j < kMtpMax; j++) md[j] = -1;
    float mp[kMtpMax] = {};
    static const int mtp_ngram_mode = lb::env_get("MTP_NGRAM") ? std::atoi(lb::env_get("MTP_NGRAM")) : 0;
    static const int mtp_ngram_match = lb::env_get("MTP_NGRAM_MATCH") ? std::atoi(lb::env_get("MTP_NGRAM_MATCH")) : 0;   // min suffix-match length for a long n-gram draft (0 = off)
    static const double mtp_ngram_ema = lb::env_get("MTP_NGRAM_EMA") ? std::atof(lb::env_get("MTP_NGRAM_EMA")) : 0.0;   // only take long n-gram drafts while the online n-gram acceptance is at least this (0 = off)
    static const int mtp_ngram_max = lb::env_get("MTP_NGRAM_MAX") ? std::max(1, std::atoi(lb::env_get("MTP_NGRAM_MAX"))) : 5;   // cap on the n-gram draft length (tokens verified per pass = cap+1)
    // Long verbatim-copy drafts inside the MTP path (VELTRA_MTP_LONG=1; default off = unchanged behaviour). The live path (--mtp) disables the APEX
    // longest-suffix chain (chain_on needs !mtp_on), so a long copy (code edit, quote from the context) is capped at MTP_NGRAM_MAX (4) tokens and only taken
    // for short periods. With LONG a longest-suffix match of >= MTP_LONG_MIN tokens may draft up to MTP_LONG_MAX (<= 14, so T <= 15 stays on the
    // verify kernels) tokens. Class A: the drafts are proposals only, every emitted token comes from the verify pass (greedy argmax).
    static const int ml_on = lb::env_get("MTP_LONG") ? std::atoi(lb::env_get("MTP_LONG")) : 0;
    static const int ml_min = lb::env_get("MTP_LONG_MIN") ? std::max(2, std::atoi(lb::env_get("MTP_LONG_MIN"))) : 8;
    static const int ml_max = lb::env_get("MTP_LONG_MAX") ? std::clamp(std::atoi(lb::env_get("MTP_LONG_MAX")), 2, (int)kApexChainMax) : (int)kApexChainMax;
    static const double ml_gain = lb::env_get("MTP_LONG_GAIN") ? std::atof(lb::env_get("MTP_LONG_GAIN")) : 1.10;   // long draft must beat the current plan by this factor (expected tokens per unit cost)
    static const bool ml_trace = lb::env_get("MTP_LONG_TRACE") != nullptr;
    static const int mtp_ngram_period = lb::env_get("MTP_NGRAM_PERIOD") ? std::atoi(lb::env_get("MTP_NGRAM_PERIOD")) : 0;   // only take a long n-gram draft when the match period S-e is at most this (0 = off)
    static const double mtp_gate = lb::env_get("MTP_GATE") ? std::atof(lb::env_get("MTP_GATE")) : 1.0;   // accountant break-even gain for taking the 1st draft (lower = draft more; 1.0 = default)
    RestIndex* ridx = rest_on ? rest_index() : nullptr;
    static RestCost cost_model(cfg.num_layers, std::max(1, cfg.num_experts), std::max(1, cfg.num_experts_per_tok));   // one model per process: the calibration persists across requests
    const float* rcost = cost_model.tab;
    RestGate gate_static, gate_sess;
    // Byte accountant cap: a verify pass of T = k + 1 tokens opens ~U(T) unique experts per layer; T = 5 is ~26 experts (~3.5 GB, break-even ~2.7 accepted tokens), so by
    // default T <= 3 (k <= 2). LB_REST_MAXK=N lifts the cap (experiments only).
    static const int rest_maxk = lb::env_get("REST_MAXK") ? std::clamp(std::atoi(lb::env_get("REST_MAXK")), 1, kRestMaxChain) : 2;
    const int rest_k = std::clamp(so.rest_k, 1, rest_maxk);
    static const bool rest_trace = lb::env_get("REST_TRACE") != nullptr;
    const int kmax_total = std::max({so.k_max, mtp_on ? std::max(std::min(so.mtp_k, kMtpMax), so.adaptive_draft ? kMtpMax : 6) : 0, 1});
    const ApexChainOpts& aco = apex_chain_opts();
    // H4: only plain greedy prompt-lookup speculation (not REST / MTP / neural drafts, not sampling)
    const bool lookup_greedy = so.enabled && so.ngram && !so.neural && !rest_on && !mtp_on && screen_ok;
    const bool chain_on = aco.chain && lookup_greedy;
    ApexChain chain;
    std::unique_ptr<ApexDtc> dtc;   // LB_APEX_DTC=1: diff-tracking copy drafts (apex_dtc.h); null = the plain copy drafts
    if (chain_on && apex_dtc_wanted() && apex_dtc_tok().piece && apex_dtc_tok().encode) dtc = std::make_unique<ApexDtc>((size_t)P);
    std::vector<int> dtc_buf;
    std::vector<float> logits((size_t)(std::max({kmax_total, chain_on ? aco.kmax : 0, (mtp_on && ml_on) ? ml_max : 0}) + 2) * V);
    std::vector<float> p, q;
    st.finish_reason = "length";
    EagleGate egate;
    auto env_int = [](const char* n, int dflt) { const char* e = lb::env_get(n); return e ? std::atoi(e) : dflt; };
    const int e_kmax = std::clamp(env_int("APEX_EAGLE_KMAX", 6), 1, kApexChainMax);
    const int e_fixed = std::clamp(env_int("APEX_EAGLE_FIXED", 0), 0, kApexChainMax);
    const bool e_gate_on = env_int("APEX_EAGLE_GATE", 1) != 0;
    long e_passes = 0, e_used = 0, e_drafted = 0, e_accepted = 0, e_steps = 0, e_off_periods = 0, e_look = 0;
    double e_step_s = 0, e_catch_s = 0;
    // LB_RC3_VGATE=x: no drafter step while more than x of the last 32 target tokens lie outside the drafter vocabulary (Dutch text: ~30 %)
    const float r3_vgate = lb::env_get("RC3_VGATE") ? (float)std::atof(lb::env_get("RC3_VGATE")) : -1.f;
    std::vector<char> r3_oov;   // ring of the last 32 tokens: 1 = outside the drafter vocabulary
    int r3_oov_pos = 0, r3_oov_sum = 0;
    long r3_vskip = 0;
    auto r3_oov_push = [&](int t) {
        if (t >= 151643) return;   // special / template ids
        const char o = eag && !eag->in_vocab(t) ? 1 : 0;
        if ((int)r3_oov.size() < 32) { r3_oov.push_back(o); r3_oov_sum += o; return; }
        r3_oov_sum += o - r3_oov[(size_t)r3_oov_pos];
        r3_oov[(size_t)r3_oov_pos] = o;
        r3_oov_pos = (r3_oov_pos + 1) % 32;
    };
    if (r3_vgate >= 0.f && eag) for (size_t i = prompt.size() > 64 ? prompt.size() - 64 : 0; i < prompt.size(); i++) r3_oov_push(prompt[i]);

    // ---- APEX RC1 (A3): verify costs of this machine + model (apex_calib.h). Off (LB_APEX_CALIB=0) or LB_APEX_COST set: the fixed table as before.
    static ApexCalib calib;   // one per process, like cost_model: persists across requests
    const double* ccost = aco.cost;
    const bool calib_on = chain_on && apex_calib_wanted();
    if (calib_on) {
        std::lock_guard<std::mutex> lk(calib.mu);
        char kb[768];
        std::snprintf(kb, sizeof kb, "%s|cpus%u|t%d|%s|%s|L%d|H%d|V%d|I%d|E%d/%d|mk%d|u%d|isa%d|bk%d", apex_cpu_brand().c_str(), std::thread::hardware_concurrency(),
                      m_.n_threads(), cfg.arch.c_str(), cfg.model_name.c_str(), cfg.num_layers, H, V, cfg.intermediate_size, cfg.num_experts, cfg.num_experts_per_tok,
                      m_.moe_k, (int)aco.unionh, (int)m_.isa(), -1);
        std::string key = kb;
        if (m_.moe_turbo.active()) key += "|turbo" + std::to_string(m_.moe_turbo.alpha) + "." + std::to_string(m_.moe_turbo.min_k) + "." + std::to_string(m_.moe_turbo.kmax) + "." + std::to_string(m_.moe_turbo.mass) + (m_.moe_turbo.prefill_prune ? "pp" : "");
        if (m_.rc3_nrm > 0) key += "|nrm" + std::to_string(m_.rc3_nrm) + "." + std::to_string(m_.rc3_nrm_g);
        if (!m_.moe_k_layer.empty()) { key += "|kl"; for (int v : m_.moe_k_layer) key += std::to_string(v); }
        for (char& ch : key) if (ch == '\t' || ch == '\n') ch = ' ';
        if (!calib.active || calib.key != key) {
            calib.key = key;
            calib.set_table(aco.cost);
            calib.active = true;
            calib.ms1 = 0; calib.online = 0;
            const int need = 8;
            if (!apex_calib_retune() && apex_calib_load(calib)) {
                calib.source = "cache " + apex_calib_file();
            } else if (cfg.hybrid()) {
                calib.source = "built-in table (hybrid model: online update only)";
            } else if (kv.max_seq - kv.len - 1 < need) {
                calib.source = "built-in table (no context room to measure: online update only)";
            } else {
                std::vector<float> cbuf;
                std::vector<int> cin, ccand;
                auto calib_pass = [&](int T) -> double {   // one real verify pass at the current position (K/V beyond kv.len: overwritten later)
                    cin.assign((size_t)T, last);
                    for (int i = 1; i < T; i++) cin[i] = prompt[(size_t)(i - 1) % (size_t)P];
                    ccand.assign((size_t)std::max(T, kRestMaxChain + 1), -1);
                    for (int i = 0; i + 1 < T; i++) ccand[i] = cin[i + 1];
                    ForwardOpts co; co.draft = false; co.use_res = true; co.logits_from = 0; co.greedy = greedy; co.screen_ok = screen_ok;
                    if (aco.unionh && T > 1) { co.union_head = true; co.head_cand = ccand.data(); }
                    if (cbuf.size() < (size_t)T * V) cbuf.resize((size_t)T * V);
                    const auto c0 = Clock::now();
                    m_.forward(cin.data(), T, kv.len, co, cbuf.data());
                    return secs(c0, Clock::now()) * 1000.0;
                };
                double spent = 0;
                if (apex_calib_measure(calib, calib_pass, &spent)) {
                    char sb[64];
                    std::snprintf(sb, sizeof sb, "measured in %.0f ms", spent);
                    calib.source = sb;
                    apex_calib_save(calib);
                } else {
                    calib.set_table(aco.cost);
                    calib.ms1 = 0;
                    calib.source = "built-in table (calibration implausible: online update only)";
                }
            }
            std::fprintf(stderr, "[apex-calib] %s; T=1 %.2f ms; cost T=1..15: %s%s\n", calib.source.c_str(), calib.ms1, calib.row(calib.cost).c_str(), "");
            std::fprintf(stderr, "[apex-calib] built-in table:  %s\n", calib.row(calib.table).c_str());
        }
        ccost = calib.cost;
    }

    const auto t_dec0 = Clock::now();
    static const bool tree_audit = lb::env_get("TREE_AUDIT") && std::atoi(lb::env_get("TREE_AUDIT")) != 0;
    static const bool mtp_drift = lb::env_get("MTP_DRIFT") && std::atoi(lb::env_get("MTP_DRIFT")) != 0;
    long ta_steps = 0, ta_d1_misses = 0, ta_r2_hits = 0, ta_r3_hits = 0;
    long ta_miss_lo = 0, ta_r2_lo = 0, ta_miss_hi = 0, ta_r2_hi = 0;
    long ta_alt_gt10 = 0, ta_alt_gt10_hit = 0, ta_alt_gt15 = 0, ta_alt_gt15_hit = 0;
    long ta_ov_n = 0;
    long ta_dyn_try = 0, ta_dyn_reach = 0, ta_dyn_hit = 0, ta_dyn15_try = 0, ta_dyn15_hit = 0;
    double ta_jacc_sum = 0.0, ta_duniq_alt_sum = 0.0, ta_duniq_chain_sum = 0.0, ta_uniq_base_sum = 0.0;
    long md_passes = 0, md_d1_hit = 0, md_d2_try = 0, md_d2_hit = 0, md_d3_try = 0, md_d3_hit = 0, md_miss_r2 = 0, md_miss_tot = 0;
    double md_pred_acc = 0.0, md_actual_acc = 0.0, md_k_sum = 0.0;
    static const float adapt_stop = lb::env_get("ADAPT_STOP") ? (float)std::atof(lb::env_get("ADAPT_STOP")) : 0.50f;
    static const float adapt_cum = lb::env_get("ADAPT_CUM") ? (float)std::atof(lb::env_get("ADAPT_CUM")) : 0.30f;
    static const float adapt_push = lb::env_get("ADAPT_PUSH") ? (float)std::atof(lb::env_get("ADAPT_PUSH")) : 0.88f;
    static const float adapt_margin = lb::env_get("ADAPT_MARGIN") ? (float)std::atof(lb::env_get("ADAPT_MARGIN")) : 0.40f;
    static const int adapt_kbase_env = lb::env_get("ADAPT_KBASE") ? std::atoi(lb::env_get("ADAPT_KBASE")) : -1;
    static const int adapt_kmax = lb::env_get("ADAPT_KMAX") ? std::clamp(std::atoi(lb::env_get("ADAPT_KMAX")), 1, kMtpMax) : 14;
    static const int adapt_ngram = lb::env_get("ADAPT_NGRAM") ? std::atoi(lb::env_get("ADAPT_NGRAM")) : 0;
    struct ProfFile {
        FILE* f = nullptr;
        explicit ProfFile(const std::string& path) {
            if (!path.empty()) { f = std::fopen(path.c_str(), "a"); if (f) std::setvbuf(f, nullptr, _IOLBF, 0); }
        }
        ~ProfFile() { if (f) std::fclose(f); }
    } prof_file(so.profile_drafter);
    long prof_pass_idx = 0;
    dg_reset();
    bool done = false;
    while (!done && st.generated_tokens < opt.max_new_tokens) {
        const int n = kv.len;
        const int room = kv.max_seq - n - 1;
        if (room <= 0) { st.finish_reason = "length"; break; }
        int Kc = so.enabled ? std::min(K, room - 1) : 0;
        Kc = std::max(0, std::min(Kc, opt.max_new_tokens - st.generated_tokens - 1));

        std::vector<int> drafts;
        std::vector<std::vector<float>> qd;  // draft distributions (sampling mode, neural drafts only)
        int d1_alt1 = -1, d1_alt2 = -1;
        float p1_alt1 = 0.f;
        int md_alt[kMtpMax];
        for (int j = 0; j < kMtpMax; j++) md_alt[j] = -1;
        float mp_alt[kMtpMax] = {}, md_reach[kMtpMax] = {};
        int m_ng = 0, m_mtp_k = 0;
        int src = 0;                // REST: 1 = session match, 2 = static index
        RestDraft rd;
        const int krest = std::max(0, std::min(rest_k, std::min(room - 1, opt.max_new_tokens - st.generated_tokens - 1)));   // REST has its own cost gate: the adaptive K does not cap it
        if (rest_on && krest > 0) {
            const auto t_d0 = Clock::now();
            const int kcap = krest;
            // session match first (prompt + generated tokens), gated by its own calibrated acceptance
            if (so.ngram) {
                ngram_.index_upto(ctx, ctx.size() - 1);
                std::vector<int> sd = ngram_.propose(ctx, kcap, ngram_ema > 0.25);
                if (sd.size() >= 2) {
                    RestDraft sc;
                    double prod = 1.0, eacc = 0.0, bestg = 0.0; int bestk = 0;
                    for (int j = 0; j < (int)sd.size(); j++) {
                        prod *= gate_sess.calib(j); eacc += prod;
                        const double g = (1.0 + eacc) / rcost[j + 2 < kRestMaxCost ? j + 2 : kRestMaxCost - 1];
                        if (g > bestg) { bestg = g; bestk = j + 1; sc.eacc = (float)eacc; }
                    }
                    sc.n = bestk; sc.gain = (float)bestg;
                    for (int j = 0; j < bestk; j++) { sc.tok[j] = sd[j]; sc.p[j] = 1.f; }
                    if (sc.n >= 2 && sc.gain >= so.rest_min_gain) { drafts.assign(sd.begin(), sd.begin() + sc.n); src = 1; m_ng = sc.n; }
                    else gate_sess.shadow_set(sc);
                }
            }
            if (src == 0 && ridx) {
                st.rest_lookups++;
                const bool ok = ridx->propose(ctx.data(), ctx.size(), kcap, rcost, gate_static, so.rest_min_gain, rd);
                if (rd.n > 0) st.rest_hits++;
                if (ok) { drafts.assign(rd.tok, rd.tok + rd.n); src = 2; }
                else if (rd.n > 0) gate_static.shadow_set(rd);
            }
            st.rest_draft_s += secs(t_d0, Clock::now());
        }
        ApexChain::Prop lprop;   // VELTRA_MTP_LONG proposal of this pass (m = 0: none)
        bool l_used = false;
        if (mtp_on) {
            const int adapt_kbase = adapt_kbase_env >= 0 ? adapt_kbase_env : std::max(1, so.mtp_k);
            const int kcap_lim = (so.adaptive_draft && mtp_fixed < 0) ? adapt_kmax : (mtp_fixed >= 0 ? std::min(so.mtp_k, mtp_fixed) : so.mtp_k);
            const int kcap = std::max(0, std::min({kcap_lim, kMtpMax, kmax_total, room - 1, opt.max_new_tokens - st.generated_tokens - 1}));
            const int kcap_ext = std::max(0, std::min({std::max(so.mtp_k, 5), 6, room - 1, opt.max_new_tokens - st.generated_tokens - 1}));
            for (int j = 0; j < kMtpMax; j++) md[j] = -1;
            const auto t_m0 = Clock::now();
            if (!mt.empty() && (kcap > 0 || (int)mt.size() >= 16)) {
                const bool want = kcap > 0;
                if (mtp_ngram_mode > 0 && want) ngram_.index_upto(ctx, ctx.size() - 1);
                const int d1 = m_.mtp_step(mh.data(), mt.data(), (int)mt.size(), mstart, mtp_hn, want, want && kcap > 1 ? mhout.data() : nullptr);
                mh.clear(); mt.clear(); mstart = n;
                int k = 0;
                if (want) {
                    md[0] = d1; mp[0] = m_.mtp_last_p(); mb[0] = mtp_bucket(mp[0]);
                    d1_alt1 = m_.mtp_alt_id(0); p1_alt1 = m_.mtp_alt_p(0);
                    d1_alt2 = m_.mtp_alt_id(1);
                    md_alt[0] = d1_alt1; mp_alt[0] = p1_alt1; md_reach[0] = 1.f;
                    bool ng_fast = false;
                    if (mtp_ngram_mode >= 2 && mtp_fixed < 0 && kcap_ext >= 2 && ngram_ema >= mtp_ngram_ema &&
                        (1.0 + mcal[0][mb[0]]) / mcost[1] > 1.0) {   // only when the accountant would verify the 1st draft at all
                        std::vector<int> sd = ngram_.propose(ctx, kcap_ext, false, mtp_ngram_match);
                        if (sd.size() >= 2 && sd[0] == d1 && (mtp_ngram_period <= 0 || ngram_.last_period() <= mtp_ngram_period)) {
                            const int ntake = std::min({(int)sd.size(), kcap_ext, mtp_ngram_max});
                            for (int j = 0; j < ntake; j++) drafts.push_back(sd[j]);
                            m_ng = ntake;
                            ng_fast = true;
                        }
                    }
                    if (so.adaptive_draft && mtp_fixed < 0) {
                        double cum = (double)mp[0];
                        float prev_p1 = mp[0];
                        float prev_dp = mp[0] - mp_alt[0];
                        if (prev_p1 < adapt_stop || cum < adapt_cum) {
                            k = 0;
                            st.adaptive_stop_passes++;
                        } else {
                            k = 1;
                            for (int j = 1; j < kcap; j++) {
                                if (j >= adapt_kbase && !(prev_p1 >= adapt_push && prev_dp >= adapt_margin)) break;
                                float* next_h = (j + 1 < kcap) ? mhout.data() : nullptr;
                                md[j] = m_.mtp_step(mhout.data(), &md[j - 1], 1, n + j - 1, mtp_rn ? 2 : 0, true, next_h);
                                mp[j] = m_.mtp_last_p(); mb[j] = mtp_bucket(mp[j]);
                                md_alt[j] = m_.mtp_alt_id(0); mp_alt[j] = m_.mtp_alt_p(0);
                                md_reach[j] = (float)cum;
                                const float dp = mp[j] - mp_alt[j];
                                cum *= (double)mp[j];
                                if (mp[j] < adapt_stop || cum < adapt_cum) { st.adaptive_stop_passes++; break; }
                                if (j >= adapt_kbase) {
                                    if (!(mp[j] >= adapt_push && dp >= adapt_margin)) break;
                                    if (j == adapt_kbase) st.adaptive_push_passes++;
                                }
                                k = j + 1;
                                prev_p1 = mp[j];
                                prev_dp = dp;
                            }
                        }
                        for (int j = 0; j < k; j++) drafts.push_back(md[j]);
                        m_mtp_k = k;
                        if (adapt_ngram >= 1 && k < kcap) {
                            if (mtp_ngram_mode == 0) ngram_.index_upto(ctx, ctx.size() - 1);
                            std::vector<int> tmp_ctx = ctx;
                            tmp_ctx.insert(tmp_ctx.end(), drafts.begin(), drafts.end());
                            const int avail = std::min(8, kcap - k);
                            if (avail >= 2) {
                                std::vector<int> ext = ngram_.propose(tmp_ctx, avail, false);
                                if ((int)ext.size() >= 2) {
                                    for (int t : ext) drafts.push_back(t);
                                    m_ng = (int)ext.size();
                                }
                            }
                        }
                    } else if (!ng_fast) {
                        const double c1 = mcal[0][mb[0]];
                        double best = mtp_gate;
                        if ((1.0 + c1) / mcost[1] > best) { best = (1.0 + c1) / mcost[1]; k = 1; }
                        double prod = c1, eacc = c1;
                        for (int j = 1; j < kcap; j++) {
                            const bool force = mtp_fixed > j;
                            if (!force && (1.0 + eacc + prod) / (mcost[j + 1] + mdc) <= best) break;   // draft j could win even if it is always accepted
                            const auto t_dj = Clock::now();
                            float* next_h = (j + 1 < kcap) ? mhout.data() : nullptr;
                            md[j] = m_.mtp_step(mhout.data(), &md[j - 1], 1, n + j - 1, mtp_rn ? 2 : 0, true, next_h);   // recursive step (overwritten by next real entry)
                            mp[j] = m_.mtp_last_p(); mb[j] = mtp_bucket(mp[j]);
                            md_alt[j] = m_.mtp_alt_id(0); mp_alt[j] = m_.mtp_alt_p(0);
                            md_reach[j] = (float)prod;
                            mdc = 0.9 * mdc + 0.1 * (secs(t_dj, Clock::now()) * 1000.0 / mbase);
                            prod *= mcal[j][mb[j]];
                            eacc += prod;
                            const double gj = (1.0 + eacc) / mcost[j + 1];
                            if (gj > best) { best = gj; k = j + 1; }
                        }
                        if (mtp_fixed >= 0) {
                            int nd = 0;
                            while (nd < kMtpMax && md[nd] >= 0) nd++;
                            k = std::min(mtp_fixed, nd);
                        }
                        for (int j = 0; j < k; j++) drafts.push_back(md[j]);
                        if (mtp_ngram_mode >= 1 && mtp_fixed < 0 && !drafts.empty() && (int)drafts.size() < kcap_ext) {
                            std::vector<int> tmp_ctx = ctx;
                            tmp_ctx.insert(tmp_ctx.end(), drafts.begin(), drafts.end());
                            const int avail = std::min(3, kcap_ext - (int)drafts.size());
                            std::vector<int> ext = ngram_.propose(tmp_ctx, avail, false);
                            for (int t : ext) drafts.push_back(t);
                            m_ng = (int)ext.size();
                        }
                    }
                }
            }
            if (ml_on && mtp_fixed < 0 && !mt.empty()) {
                lchain.index(ctx);
                const int kcl = std::max(0, std::min({ml_max, room - 1, opt.max_new_tokens - st.generated_tokens - 1}));
                if (kcl >= 2) lprop = lchain.propose(ctx, kcl);
                if (lprop.m >= ml_min) {
                    for (int t = 1; t <= kApexChainMax + 1; t++) lcostT[t] = lcost[t - 1];
                    const int kl = lchain.choose(lprop, kcl, lcostT);
                    const int cur = (int)drafts.size();
                    double e_cur = 1.0, pr = 1.0;   // expected tokens of the plan made above (MTP bucket acceptance; unknown steps 0.6)
                    for (int j = 0; j < cur; j++) { pr *= (j < kMtpMax && md[j] >= 0) ? mcal[j][mb[j]] : 0.6; e_cur += pr; }
                    const double g_cur = e_cur / lcost[std::min(cur, kApexChainMax)];
                    const double g_long = kl > 0 ? lchain.expected(lprop, kl) / lcost[kl] : 0.0;
                    if (ml_trace) std::fprintf(stderr, "MTP_LONG n=%d m=%d kl=%d cur=%d g_cur=%.3f g_long=%.3f\n", n, lprop.m, kl, cur, g_cur, g_long);
                    if (kl >= 2 && kl > cur && g_long > ml_gain * g_cur) {
                        drafts.assign(lprop.tok, lprop.tok + kl);
                        m_ng = kl;
                        l_used = true;
                    }
                }
            }
            st.mtp_s += secs(t_m0, Clock::now());
        }
        ApexChain::Prop cprop;
        if (chain_on) {
            chain.index(ctx);
            cprop = chain.propose(ctx, aco.kmax);
            if (dtc) {
                dtc->feed(ctx);
                dtc->anchor(cprop.src >= 0 ? cprop.m : 0, cprop.src);
                if (dtc->usable()) {   // draft from the aligned cursor; the aligned run replaces the suffix match length
                    const int m = std::max(dtc->run(), cprop.src == dtc->cursor() ? cprop.m : 0);
                    cprop.src = dtc->cursor();
                    cprop.m = std::max(2, m);
                }
                if (cprop.src >= 0) {
                    dtc->draft(ctx, cprop.src, kApexChainMax, -1, dtc_buf);
                    cprop.n = std::min({(int)dtc_buf.size(), (int)aco.kmax, kApexChainMax});
                    for (int k = 0; k < cprop.n; k++) cprop.tok[k] = dtc_buf[k];
                }
            }
            const int kc = std::max(0, std::min({aco.kmax, room - 1, opt.max_new_tokens - st.generated_tokens - 1}));
            const int k = chain.choose(cprop, kc, ccost);
            drafts.assign(cprop.tok, cprop.tok + k);
            m_ng = k;
        }
        int etok[kApexChainMax], ebk[kApexChainMax];
        double ee[kApexChainMax + 1];
        int e_comp = 0;
        bool e_src = false;
        double e_pass_s = 0;
        if (eag && chain_on) {
            const int kcap = std::max(0, std::min({e_fixed ? e_fixed : e_kmax, room - 1, opt.max_new_tokens - st.generated_tokens - 1}));
            const int kl = (int)drafts.size();
            const double el = chain.expected(cprop, kl);
            const double gl = el / ccost[kl + 1];
            const bool lookup_strong = !e_fixed && kl > 0 && gl >= std::max(1.2, egate.gain_ema);
            if (lookup_strong) e_look++;
            else if (!e_fixed && egate.off_for > 0) egate.off_for--;
            else if (r3_vgate >= 0.f && !e_fixed && !r3_oov.empty() && r3_oov_sum > r3_vgate * (float)r3_oov.size()) r3_vskip++;
            else if (kcap > 0) {
                const auto tc0 = Clock::now();
                eag->catch_up(ctx, (int)ctx.size() - 2);   // pairs left over from passes without a drafter step
                const auto tc1 = Clock::now();
                e_catch_s += secs(tc0, tc1);
                double prod = 1.0, bestg = std::max(1.0, gl);
                ee[0] = 1.0;
                for (int s = 1; s <= kcap; s++) {
                    const int cls = s > 1;
                    if (!e_fixed && s > 1) {   // could this step pay even if it is a likely one?
                        const double aopt = std::min(0.95, egate.mean_a[1] + 0.15);
                        if ((ee[s - 1] + prod * aopt) / (ccost[s + 1] + s * egate.d) <= bestg) break;
                    }
                    float conf = 0;
                    const int tok = s == 1 ? eag->first(ctx, &conf) : eag->next(etok[s - 2], &conf);
                    etok[s - 1] = tok;
                    ebk[s - 1] = EagleGate::bucket(conf);
                    e_comp = s;
                    prod *= egate.a[cls][ebk[s - 1]];
                    ee[s] = ee[s - 1] + prod;
                    const double g = ee[s] / (ccost[s + 1] + s * egate.d);
                    if (g > bestg) bestg = g;
                    else if (!e_fixed) break;
                }
                e_pass_s = secs(tc1, Clock::now());
                e_step_s += e_pass_s;
                e_steps += e_comp;
                int bk = 0;
                double b = 1.0 / (ccost[1] + e_comp * egate.d);
                for (int k = 1; k <= e_comp; k++) {
                    const double g = ee[k] / (ccost[k + 1] + e_comp * egate.d);
                    if (g > b * 1.0001) { b = g; bk = k; }
                }
                if (e_fixed) bk = e_comp;
                const double blook = el / (ccost[kl + 1] + e_comp * egate.d);
                if (e_fixed || kl == 0 || b > blook) {
                    drafts.assign(etok, etok + bk);
                    m_ng = 0;
                    e_src = true;
                }
            }
        }
        if (!chain_on && !rest_on && !mtp_on && Kc > 0) {
            // ---- Stage A: n-gram lookahead
            if (so.ngram) {
                ngram_.index_upto(ctx, ctx.size() - 1);
                drafts = ngram_.propose(ctx, Kc, ngram_ema > 0.25);
                if (drafts.size() < 2) drafts.clear();  // a single-token match is not worth a verify batch
                m_ng = (int)drafts.size();
            }
            // ---- Stage B: neural draft (primary path only, layer skipping)
            if (so.neural && (int)drafts.size() < Kc) {
                ForwardOpts fo;
                fo.draft = true;                 // draft always uses the primary path only
                fo.skip_layers = so.layer_skip;  // ... and optionally skips the insensitive layers
                std::vector<int> in;
                in.push_back(last);
                in.insert(in.end(), drafts.begin(), drafts.end());
                const int need = Kc - (int)drafts.size();
                fo.logits_from = (int)in.size() - 1;
                std::vector<float> dl(V);
                m_.forward(in.data(), (int)in.size(), n, fo, dl.data());
                int pos = n + (int)in.size();
                for (int i = 0; i < need; i++) {
                    int d;
                    if (greedy) d = argmax(dl.data(), V);
                    else { sampling_probs(dl.data(), V, opt.sampling, q); d = sample_from(q, rng); }
                    if (!greedy) {
                        qd.resize(drafts.size() + 1);  // entries before neural ones stay empty (one-hot ngram)
                        qd[drafts.size()] = q;
                    }
                    drafts.push_back(d);
                    if (i + 1 < need) {
                        ForwardOpts f2; f2.draft = true; f2.skip_layers = so.layer_skip; f2.logits_from = 0;
                        m_.forward(&d, 1, pos, f2, dl.data());
                        pos++;
                    }
                }
            }
        }

        // ---- Stage C: batched verify through the full model
        const int Kd = (int)drafts.size();
        std::vector<int> in;
        in.push_back(last);
        in.insert(in.end(), drafts.begin(), drafts.end());
        std::vector<int> cand_ids(std::max(Kd + 1, kRestMaxChain + 1), -1);
        for (int i = 0; i < Kd; i++) cand_ids[i] = drafts[i];   // cand[t] = the draft that position t must reproduce (last position: none)
        ForwardOpts vo; vo.draft = false; vo.use_res = true; vo.logits_from = 0; vo.greedy = greedy; vo.screen_ok = screen_ok;
        std::vector<int> greedy_ids(Kd + 1, -1);
        if (greedy) vo.greedy_argmax = greedy_ids.data();
        const auto t_f0 = Clock::now();
        if (rest_on || (mtp_on && Kd > 0) || (aco.unionh && lookup_greedy && Kd > 0)) { vo.union_head = true; vo.head_cand = drafts.empty() ? nullptr : cand_ids.data(); }   // union head: one shared screened scan for all T positions (needs --screen-head)
        std::vector<uint64_t> alt_mask;
        if (tree_audit && mtp_on && Kd >= 1 && d1_alt1 >= 0 && p1_alt1 >= 0.05f) {
            int sin2[2] = {last, d1_alt1};
            ForwardOpts vs = vo;
            vs.union_head = false; vs.head_cand = nullptr; vs.logits_from = 2;
            m_.set_tree_capture(true);
            m_.forward(sin2, 2, n, vs, nullptr);
            const auto& tm = m_.tree_tok_mask();
            const size_t lwords = (size_t)cfg.num_layers * 4;
            if (tm.size() >= 2 * lwords) alt_mask.assign(tm.begin() + lwords, tm.begin() + 2 * lwords);
        } else if (tree_audit && mtp_on) {
            m_.set_tree_capture(true);
        }
        if (mtp_on && Kd >= 1 && !l_used) {
            float reach[kMtpMax + 2];
            reach[0] = 1.0f;
            for (int i = 0; i < Kd && i < kMtpMax; i++) reach[i + 1] = reach[i] * std::clamp(mp[i], 0.f, 1.f);
            m_.set_verify_reach(reach, std::min(Kd, kMtpMax) + 1);
        }
        m_.forward(in.data(), Kd + 1, n, vo, logits.data());
        if (mtp_on && Kd >= 1 && !l_used) m_.set_verify_reach(nullptr, 0);
        if (mtp_drift && mtp_on && md_passes > 0) {
        std::fprintf(stderr, "MTP_DRIFT {\"passes\":%ld,\"avg_k\":%.3f,\"pred_acc_p\":%.3f,\"act_acc_p\":%.3f,\"d1_pct\":%.1f,\"d2_pct\":%.1f,\"d3_pct\":%.1f,\"miss_tot\":%ld,\"miss_r2_pct\":%.1f}\n",
                     md_passes, md_k_sum / md_passes, md_pred_acc / md_passes, md_actual_acc / md_passes,
                     100.0 * md_d1_hit / md_passes,
                     md_d2_try ? 100.0 * md_d2_hit / md_d2_try : 0.0,
                     md_d3_try ? 100.0 * md_d3_hit / md_d3_try : 0.0,
                     md_miss_tot, md_miss_tot ? 100.0 * md_miss_r2 / md_miss_tot : 0.0);
    }
    if (tree_audit && mtp_on) {
            if (!alt_mask.empty() && Kd >= 1) {
                const auto& cm = m_.tree_tok_mask();
                const int L = cfg.num_layers;
                const size_t lwords = (size_t)L * 4;
                if (cm.size() >= (size_t)(Kd + 1) * lwords) {
                    long inter_d1 = 0, uni_d1 = 0, u_chain = 0, u_chain_plus_alt = 0, u_chain_minus_last = 0;
                    for (size_t i = 0; i < lwords; i++) {
                        const uint64_t a = alt_mask[i];
                        const uint64_t b1 = cm[lwords + i];  // t=1 (d1)
                        uint64_t uc_prev = 0;
                        for (int t = 0; t < Kd; t++) uc_prev |= cm[(size_t)t * lwords + i];
                        const uint64_t uc = uc_prev | cm[(size_t)Kd * lwords + i];
                        inter_d1 += __builtin_popcountll(a & b1);
                        uni_d1 += __builtin_popcountll(a | b1);
                        u_chain_minus_last += __builtin_popcountll(uc_prev);
                        u_chain += __builtin_popcountll(uc);
                        u_chain_plus_alt += __builtin_popcountll(uc | a);
                    }
                    ta_ov_n++;
                    ta_jacc_sum += uni_d1 ? (double)inter_d1 / uni_d1 : 0.0;
                    ta_uniq_base_sum += (double)u_chain;
                    ta_duniq_alt_sum += (double)(u_chain_plus_alt - u_chain);
                    ta_duniq_chain_sum += (double)(u_chain - u_chain_minus_last);
                }
            }
            m_.set_tree_capture(false);
        }
        const double verify_ms = secs(t_f0, Clock::now()) * 1000.0;
        const int u_exp_last = m_.unique_experts_last();
        st.unique_experts_total += (long long)u_exp_last;
        if (rest_on) cost_model.observe(Kd + 1, verify_ms, (double)u_exp_last);
        if (calib_on) calib.observe(Kd + 1, verify_ms);   // APEX RC1: online cost update
        st.verify_passes++;
        st.drafted += Kd;
        st.ngram_drafted += m_ng;
        if (src == 2) { st.rest_passes++; st.rest_drafted += Kd; }

        std::vector<int> emit;
        int accepted = 0;
        bool rejected = false;
        for (int i = 0; i < Kd; i++) {
            const float* L = &logits[(size_t)i * V];
            const int d = drafts[i];
            if (greedy) {
                int tgt = (greedy_ids[i] >= 0) ? greedy_ids[i] : argmax(L, V);
                if (tgt == d) { accepted++; emit.push_back(d); continue; }
                emit.push_back(tgt);
                rejected = true;
                break;
            }
            sampling_probs(L, V, opt.sampling, p);
            const bool onehot = (size_t)i >= qd.size() || qd[i].empty();
            const float pd = p[d];
            const float qdv = onehot ? 1.f : qd[i][d];
            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if (qdv > 0.f && u < std::min(1.0, (double)pd / qdv)) { accepted++; emit.push_back(d); continue; }
            // residual distribution max(p - q, 0), renormalised
            std::vector<float> r(V);
            double s = 0;
            for (int j = 0; j < V; j++) {
                float qj = onehot ? (j == d ? 1.f : 0.f) : qd[i][j];
                r[j] = std::max(0.f, p[j] - qj);
                s += r[j];
            }
            if (s <= 0) r = p; else for (auto& x : r) x = (float)(x / s);
            emit.push_back(sample_from(r, rng));
            rejected = true;
            break;
        }
        if (!rejected) {
            const float* L = &logits[(size_t)Kd * V];
            int bonus;
            if (greedy) bonus = (greedy_ids[Kd] >= 0) ? greedy_ids[Kd] : argmax(L, V);
            else { sampling_probs(L, V, opt.sampling, p); bonus = sample_from(p, rng); }
            emit.push_back(bonus);
        }
        if (eag) {
            eag->push_aux(m_.aux_rows.data(), accepted + 1);   // rows of the committed positions n .. n+accepted
            if (e_comp > 0) {
                for (int j = 0; j < std::min<int>(e_comp, (int)emit.size()); j++) {   // shadow calibration, also of computed but unverified drafts
                    const bool hit = etok[j] == emit[j];
                    egate.learn(j > 0, ebk[j], hit);
                    if (!hit) break;
                }
                const double base = verify_ms / ccost[Kd + 1];
                egate.base_ms = egate.base_ms > 0 ? 0.85 * egate.base_ms + 0.15 * base : base;
                egate.d = std::clamp(0.85 * egate.d + 0.15 * (e_pass_s * 1000.0 / e_comp / egate.base_ms), 0.02, 0.6);
                const bool was_on = egate.off_for == 0;
                egate.account((1.0 + accepted) / (ccost[Kd + 1] + e_comp * egate.d), e_gate_on && !e_fixed);
                if (was_on && egate.off_for > 0) e_off_periods++;
                e_passes++;
                if (e_src) { e_used++; e_drafted += Kd; e_accepted += accepted; }
            }
        }
        st.accepted += accepted;
        st.ngram_accepted += (so.adaptive_draft && m_ng > 0) ? std::max(0, accepted - m_mtp_k) : std::min(accepted, m_ng);
        if (mtp_drift && mtp_on && Kd >= 1 && !emit.empty()) {
            md_passes++;
            md_k_sum += Kd;
            md_actual_acc += accepted;
            double pr = 1.0;
            for (int j = 0; j < Kd && j < kMtpMax; j++) { pr *= mcal[j][mb[j]]; md_pred_acc += pr; }
            if (accepted >= 1) md_d1_hit++;
            if (Kd >= 2 && accepted >= 1) { md_d2_try++; if (accepted >= 2) md_d2_hit++; }
            if (Kd >= 3 && accepted >= 2) { md_d3_try++; if (accepted >= 3) md_d3_hit++; }
            if (rejected && accepted < Kd && accepted < kMtpMax) {
                md_miss_tot++;
                if (emit[accepted] == md_alt[accepted]) md_miss_r2++;
            }
        }
        if (tree_audit && mtp_on && Kd >= 1 && !emit.empty()) {
            ta_steps++;
            if (p1_alt1 >= 0.10f) { ta_alt_gt10++; if (accepted == 0 && emit[0] == d1_alt1) ta_alt_gt10_hit++; }
            if (p1_alt1 >= 0.15f) { ta_alt_gt15++; if (accepted == 0 && emit[0] == d1_alt1) ta_alt_gt15_hit++; }
            if (accepted == 0) {
                ta_d1_misses++;
                if (emit[0] == d1_alt1) ta_r2_hits++;
                if (emit[0] == d1_alt2) ta_r3_hits++;
                if (mp[0] < 0.7f) { ta_miss_lo++; if (emit[0] == d1_alt1) ta_r2_lo++; }
                else { ta_miss_hi++; if (emit[0] == d1_alt1) ta_r2_hi++; }
            }
            // Dynamic single-leaf oracle: pick j* = argmax_{j<Kd} reach[j] * mp_alt[j]
            int bj = -1; float bscore = 0.f;
            for (int j = 0; j < Kd && j < kMtpMax; j++) {
                float sc = md_reach[j] * mp_alt[j];
                if (md_alt[j] >= 0 && sc > bscore) { bscore = sc; bj = j; }
            }
            if (bj >= 0) {
                ta_dyn_try++;
                if (rejected && accepted == bj) { ta_dyn_reach++; if (emit[0 + accepted] == md_alt[bj]) ta_dyn_hit++; }
                if (bscore >= 0.12f) {
                    ta_dyn15_try++;
                    if (rejected && accepted == bj && emit[accepted] == md_alt[bj]) ta_dyn15_hit++;
                }
            }
        }
        if (chain_on && !emit.empty()) chain.learn(cprop, emit.data(), (int)emit.size());
        if (ml_on && lprop.m >= 2 && !emit.empty()) lchain.learn(lprop, emit.data(), (int)emit.size());
        if (mtp_on) {   // rows 0..accepted of the verify pass are real positions n..n+accepted: queue them as MTP entries (next token = emit[j])
            if (mstart + (int)mt.size() != n) fail("MTP: pending entries out of sync");
            const float* xr = m_.resid_buf();
            mh.insert(mh.end(), xr, xr + (size_t)(accepted + 1) * RH);
            for (int j = 0; j <= accepted; j++) mt.push_back(emit[j]);
            for (int j = 0; j < kMtpMax && Kd > j && (j == 0 || accepted >= j); j++) {
                st.mtp_drafted[j]++;
                if (accepted > j) st.mtp_accepted[j]++;
            }
            // shadow calibration: emit[j] is the true token after position n + j - 1 when all earlier steps matched
            for (int j = 0; j < kMtpMax && md[j] >= 0 && j < (int)emit.size(); j++) {
                const bool hj = emit[j] == md[j];
                mtp_cal(j, mb[j], hj);
                if (!hj) break;
            }
            if (Kd == 0) {
                mbase = 0.85 * mbase + 0.15 * verify_ms;
            } else {
                const int kd_c = std::min(Kd, kMtpMax);
                if (!ml_on || Kd <= kMtpMax) mcost[kd_c] = 0.85 * mcost[kd_c] + 0.15 * std::clamp(verify_ms / mbase, 1.05, 3.5);
                if (ml_on && Kd <= kApexChainMax) lcost[Kd] = 0.85 * lcost[Kd] + 0.15 * std::clamp(verify_ms / mbase, 1.05, 8.0);
            }
            if (mtp_trace) std::fprintf(stderr, "MTP_TRACE n=%d k=%d acc=%d d=%d,%d,%d p=%.2f,%.2f,%.2f emit0=%d ms=%.1f c1=%.2f c2=%.2f c3=%.2f dc=%.3f\n",
                                        n, Kd, accepted, md[0], md[1], md[2], mp[0], md[1] >= 0 ? mp[1] : 0.f, md[2] >= 0 ? mp[2] : 0.f, emit[0], verify_ms,
                                        md[0] >= 0 ? mcal[0][mb[0]] : 0.0, md[1] >= 0 ? mcal[1][mb[1]] : 0.0, md[2] >= 0 ? mcal[2][mb[2]] : 0.0, mdc);
            if (prof_file.f) {
                prof_pass_idx++;
                int ng_len = 0, ng_hit = -1;
                if (!emit.empty()) {
                    ngram_.index_upto(ctx, ctx.size() - 1);
                    std::vector<int> tmp_ctx = ctx;
                    for (int j = 0; j < Kd; j++) tmp_ctx.push_back(drafts[j]);
                    std::vector<int> ext = ngram_.propose(tmp_ctx, 4, false);
                    ng_len = (int)ext.size();
                    if (ng_len >= 2 && accepted == Kd) ng_hit = (ext[0] == emit.back()) ? 1 : 0;
                }
                double cum_p = 1.0;
                for (int j = 0; j < Kd && j < kMtpMax; j++) {
                    const float p1 = mp[j];
                    const float p2 = mp_alt[j];
                    const float dp = p1 - p2;
                    cum_p *= (double)p1;
                    const int acc_j = (j < accepted) ? 1 : 0;
                    const int prior_ok = (j <= accepted) ? 1 : 0;
                    std::fprintf(prof_file.f,
                                 "{\"pass\":%ld,\"pos\":%d,\"j\":%d,\"kd\":%d,\"p1\":%.5f,\"p2\":%.5f,\"dp\":%.5f,\"cum\":%.6f,\"acc\":%d,\"prior_ok\":%d,\"u_exp\":%d,\"ms\":%.2f,\"ng_len\":%d,\"ng_hit\":%d}\n",
                                 prof_pass_idx, n, j + 1, Kd, p1, p2, dp, cum_p, acc_j, prior_ok, u_exp_last, verify_ms, ng_len, ng_hit);
                }
            }
        }
        if (src == 2) st.rest_accepted += accepted;
        if (src && rest_trace) {   // LB_REST_TRACE=1: one line per executed REST pass (offline calibration of the table probabilities)
            std::fprintf(stderr, "REST_TRACE src=%d order=%d n=%d gain=%.2f eacc=%.2f acc=%d p=", src, rd.order, Kd, src == 2 ? rd.gain : 0.f, src == 2 ? rd.eacc : 0.f, accepted);
            for (int j = 0; j < Kd; j++) std::fprintf(stderr, "%s%.2f", j ? "," : "", src == 2 ? rd.p[j] : 1.f);
            std::fprintf(stderr, "\n");
        }
        if (src) {   // calibrate the gate with what the target model really accepted (step j counts when all earlier steps matched)
            RestGate& g = src == 1 ? gate_sess : gate_static;
            for (int j = 0; j < Kd && j <= accepted; j++) g.update(j, src == 1 ? 1.f : rd.p[j], j < accepted);
        }

        // ---- commit + rollback: positions [n, n+accepted] hold valid full-model K/V
        kv.len = n + accepted + 1;
        for (int t : emit) {
            if (st.generated_tokens >= opt.max_new_tokens) { done = true; break; }
            ctx.push_back(t);
            if (mtp_on) m_.add_mtp_extra(t);
            if (r3_vgate >= 0.f) r3_oov_push(t);
            if (rest_on) { gate_static.shadow_feed(t); gate_sess.shadow_feed(t); }
            st.generated_tokens++;
            const bool stop = is_stop(t);
            if (!sink(t)) { st.finish_reason = "cancelled"; done = true; break; }
            if (stop) { st.finish_reason = "stop"; done = true; break; }
        }
        if (st.generated_tokens >= opt.max_new_tokens && !done) done = true;
        last = ctx.back();

        // ---- Stage D: adaptive window
        if (Kd > 0) {
            double rate = (double)accepted / Kd;
            ema = 0.6 * ema + 0.4 * rate;
            if (so.adaptive) {
                if (ema > 0.80 && K < so.k_max) K++;
                else if (ema < 0.45 && K > so.k_min) K--;
            }
            if (m_ng > 0) ngram_ema = 0.7 * ngram_ema + 0.3 * ((double)std::min(accepted, m_ng) / m_ng);
        }
    }
    if (rest_on && rest_trace) {
        std::fprintf(stderr, "REST_COST f=%.2f g=%.3f ms1=%.1f(%d) U(T)/layer=", cost_model.f, cost_model.g, cost_model.ms[1], cost_model.nms[1]);
        for (int t = 1; t < 6; t++) std::fprintf(stderr, "%s%.1f(%d)", t > 1 ? "," : "", cost_model.U[t] / cfg.num_layers, cost_model.nU[t]);
        std::fprintf(stderr, " cost=");
        for (int t = 1; t < 6; t++) std::fprintf(stderr, "%s%.2f", t > 1 ? "," : "", cost_model.tab[t]);
        std::fprintf(stderr, "\n");
    }
    if (chain_on && lb::env_get("APEX_CALIB_LOG")) chain.print_calibration();
    if (calib_on && lb::env_get("APEX_CALIB_LOG"))
        std::fprintf(stderr, "[apex-calib] online (%ld updates): T=1 %.2f ms; cost T=1..15: %s\n", calib.online, calib.ms1, calib.row(calib.cost).c_str());
    if (m_.moe_turbo.active()) {
        const double n1 = (double)m_.moe_stat_tokens(), s1 = m_.moe_avg_experts() * n1;
        std::fprintf(stderr, "[rc3-turbo] T=1 avg experts %.3f over %.0f token-layers\n", n1 > tst0 ? (s1 - tss0) / (n1 - tst0) : 0.0, n1 - tst0);
    }
    if (dtc) dtc->print_stats();
    if (mtp_drift && mtp_on && md_passes > 0) {
        std::fprintf(stderr, "MTP_DRIFT {\"passes\":%ld,\"avg_k\":%.3f,\"pred_acc_p\":%.3f,\"act_acc_p\":%.3f,\"d1_pct\":%.1f,\"d2_pct\":%.1f,\"d3_pct\":%.1f,\"miss_tot\":%ld,\"miss_r2_pct\":%.1f}\n",
                     md_passes, md_k_sum / md_passes, md_pred_acc / md_passes, md_actual_acc / md_passes,
                     100.0 * md_d1_hit / md_passes,
                     md_d2_try ? 100.0 * md_d2_hit / md_d2_try : 0.0,
                     md_d3_try ? 100.0 * md_d3_hit / md_d3_try : 0.0,
                     md_miss_tot, md_miss_tot ? 100.0 * md_miss_r2 / md_miss_tot : 0.0);
    }
    if (tree_audit && mtp_on) {
        std::fprintf(stderr, "TREE_AUDIT {\"steps\":%ld,\"d1_miss\":%ld,\"r2_hit\":%ld,\"r3_hit\":%ld,\"miss_lo\":%ld,\"r2_lo\":%ld,\"miss_hi\":%ld,\"r2_hi\":%ld,\"alt10\":%ld,\"alt10_hit\":%ld,\"alt15\":%ld,\"alt15_hit\":%ld,\"dyn_try\":%ld,\"dyn_reach\":%ld,\"dyn_hit\":%ld,\"dyn12_try\":%ld,\"dyn12_hit\":%ld,\"ov_n\":%ld,\"jacc_d1_alt1\":%.4f,\"uniq_chain\":%.1f,\"duniq_alt1\":%.1f,\"duniq_chain_last\":%.1f}\n",
                     ta_steps, ta_d1_misses, ta_r2_hits, ta_r3_hits, ta_miss_lo, ta_r2_lo, ta_miss_hi, ta_r2_hi,
                     ta_alt_gt10, ta_alt_gt10_hit, ta_alt_gt15, ta_alt_gt15_hit,
                     ta_dyn_try, ta_dyn_reach, ta_dyn_hit, ta_dyn15_try, ta_dyn15_hit, ta_ov_n,
                     ta_ov_n ? ta_jacc_sum / ta_ov_n : 0.0, ta_ov_n ? ta_uniq_base_sum / ta_ov_n : 0.0,
                     ta_ov_n ? ta_duniq_alt_sum / ta_ov_n : 0.0, ta_ov_n ? ta_duniq_chain_sum / ta_ov_n : 0.0);
    }
    if (eag) {
        if (r3_vgate >= 0.f) std::fprintf(stderr, "[eagle] vocabulary gate %.2f: %ld drafter steps skipped\n", r3_vgate, r3_vskip);
        std::fprintf(stderr, "[eagle] verify_passes=%d draft_passes=%ld used=%ld drafted=%ld accepted=%ld steps=%ld step_ms=%.2f catchup_ms=%.1f d=%.3f base_ms=%.1f lookup_strong=%ld off_periods=%ld\n",
                     (int)st.verify_passes, e_passes, e_used, e_drafted, e_accepted, e_steps, e_steps ? e_step_s * 1000.0 / e_steps : 0.0, e_catch_s * 1000.0, egate.d, egate.base_ms, e_look, e_off_periods);
        m_.aux_layers.clear();
        eag->set_history(ctx);
    }
    // prefix cache: never count the last emitted token. Its K/V exists only if it arrived as an accepted draft (otherwise ctx is one token longer than
    // the KV cache). Counting it would make the next turn's prefill, and so which kernels computed that position (decode or prefill, not bit-identical),
    // depend on where the drafts of the last pass came from: same greedy request, different reply with and without the drafter.
    committed_.assign(ctx.begin(), ctx.begin() + std::min<size_t>(ctx.size() - 1, (size_t)kv.len));
    st.decode_s = secs(t_dec0, Clock::now());
    dg_finish(st.decode_s * 1000.0, st.generated_tokens, (int)st.verify_passes);
    st.tokens_per_s = st.decode_s > 0 ? st.generated_tokens / st.decode_s : 0;
    st.head_screened = (int)(m_.head_screened_calls - scr0); st.head_full = (int)(m_.head_full_calls - full0);
    return st;
}

}  // namespace lb
