// Engine implementation: .lbt model + embedded (or sidecar) tokenizer.json + built-in chat template,
// generation through SpecDecoder (plain decode when spec is disabled).
#include "engine.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>

#include "binary_gemv.h"
#include "chat_template.h"
#include "lbt_model.h"
#include "model_config.h"
#include "prefix_budget.h"
#include "search.h"
#include "speculative.h"
#include "apex_dtc.h"
#include "tokenizer.h"
#include "teal_text.h"
#include "transformer.h"
#include "lb_common.h"
#include "vision.h"

namespace lb {
namespace {

bool read_file(const std::string& path, std::string* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

std::string blob(const LbtFile& f, const char* name) {
    const TensorRef* t = f.find(name);
    if (!t || !t->data) return {};
    return std::string((const char*)t->data, (size_t)t->nbytes);
}

class EngineImpl final : public Engine {
public:
    EngineImpl(std::unique_ptr<LbtFile> file, ModelConfig cfg, std::unique_ptr<Tokenizer> tok, const EngineOptions& opt)
        : file_(std::move(file)), cfg_(std::move(cfg)), tok_(std::move(tok)) {
        if (apex_dtc_wanted() && tok_) {   // APEX DTC (apex_dtc.h) re-tokenises replaced identifiers with the engine's own tokenizer
            const Tokenizer* t = tok_.get();   // the hook points at the tokenizer of the most recently loaded engine
            apex_dtc_set_tokenizer({[t](int id) { std::string s; t->append_token_bytes(id, &s, false); return s; },
                                    [t](const std::string& s) { return t->encode(s, false); }});
            std::fprintf(stderr, "[dtc] tokenizer hook set (LB_APEX_DTC=1)\n");
        }
        isa_ = default_isa_for(*file_);
        const int want_ctx = std::max(512, std::min(opt.max_context, 32768));
        const int max_ctx = cfg_.max_position_embeddings > 0 ? std::min(cfg_.max_position_embeddings, want_ctx) : std::min(want_ctx, 2048);
        int threads = opt.threads;
        if (threads <= 0) if (const char* e = lb::env_get("THREADS")) threads = std::atoi(e);
        model_ = std::make_unique<Transformer>(*file_, cfg_, max_ctx, KvMode::Int8, threads, isa_);
        {  // lossless greedy head (+1 byte/weight of RAM): default on desktop, opt-in on Android (LB_EXACT_HEAD=1/0 overrides)
            const char* e = lb::env_get("EXACT_HEAD");
#if defined(__ANDROID__)
            bool on = e && e[0] == '1';
#else
            bool on = !(e && e[0] == '0');
#endif
            if (opt.exact_head >= 0) on = opt.exact_head == 1;
            if (opt.head_vocab > 0 || !opt.head_vocab_file.empty()) on = false;   // a restricted head is not "all ids"
            if (on) model_->enable_exact_head();
        }
        thinking_ = opt.enable_thinking != 0;
        if (const char* e = lb::env_get("THINKING")) thinking_ = e[0] != '0';
        prefix_cache_ = opt.prefix_cache != 0;
        if (const char* e = lb::env_get("PREFIX_CACHE")) prefix_cache_ = e[0] != '0';
        // Hybrid models cannot rewind their DeltaNet state, so the two-slot KV swap below stays off. They get snapshot prefix caching instead (hyb_*):
        // the state at the end of the last whole prefill chunk of a prompt is saved, a later prompt that starts with the same tokens resumes from it.
        if (cfg_.hybrid()) {
            hyb_on_ = prefix_cache_;   // --prefix-cache / VELTRA_PREFIX_CACHE=0|1
            if (const char* e = lb::env_get("PREFIX_CACHE_SLOTS")) hyb_max_ = std::max(1, std::atoi(e));
            if (const char* e = lb::env_get("PREFIX_MARGIN")) hyb_margin_ = std::max(0, std::atoi(e));
            hyb_budget_ = static_cast<size_t>(opt.prefix_cache_bytes);
            if (const char* e = lb::env_get("PREFIX_CACHE_BYTES")) hyb_budget_ = static_cast<size_t>(std::strtoull(e, nullptr, 10));
            prefix_cache_ = false;
        }
        model_->moe_turbo.apply(opt.turbo, opt.moe_alpha, opt.moe_min_k, opt.moe_kmax, opt.moe_mass, opt.moe_edge, opt.moe_edge_k, opt.moe_prefill_prune, opt.moe_tau);
        model_->moe_k = std::max(0, opt.moe_k);
        if (opt.rc3_nrm > 0) {
            model_->rc3_nrm = opt.rc3_nrm;
            std::fprintf(stderr, "[apex] router weights normalised over the top %d (moe-k %d)\n", model_->rc3_nrm, model_->moe_k);
        }
        for (size_t p = 0; p < opt.moe_k_layers.size();) {
            model_->moe_k_layer.push_back(std::max(0, std::atoi(opt.moe_k_layers.c_str() + p)));
            const size_t c = opt.moe_k_layers.find(',', p);
            p = c == std::string::npos ? opt.moe_k_layers.size() : c + 1;
        }
        if (opt.shadow_full > 0) {   // an unusable mask file must not silently run the full model: the numbers would be attributed to the wrong setup
            if (!model_->load_shadow_masks(opt.shadow_masks)) throw std::runtime_error("--shadow-masks: cannot load a mask file that matches this model");
            model_->shadow_full = opt.shadow_full;
        }
        if (opt.teal_sparsity > 0.f && cfg_.num_experts > 0) teal_calibrate(*model_, *tok_, std::min(opt.teal_sparsity, 0.9f), max_ctx);
        if (opt.int8_head) model_->enable_int8_head();
        if (opt.screen_sigma2 > 0.f) model_->screen_sigma2 = opt.screen_sigma2;
        if (opt.screen_head) model_->enable_screen_head(opt.screen_head == 2 ? 2 : 4);
        if (opt.head_vocab > 0 || !opt.head_vocab_file.empty()) {
            std::vector<int> extra;
            std::string e;
            if (!opt.head_vocab_file.empty() && !load_id_list_file(opt.head_vocab_file, &extra, &e)) throw std::runtime_error(e);
            model_->set_head_vocab(head_vocab_ids(cfg_, opt.head_vocab, extra));
        }
    }

    const ModelConfig& config() const override { return cfg_; }
    std::string isa_name() const override { return lb::isa_name(isa_); }

    std::vector<int> encode(const std::string& text, bool add_special) const override {
        return tok_->encode(text, add_special);
    }
    std::string decode(const std::vector<int>& ids) const override { return tok_->decode(ids, false); }

    std::vector<int> apply_chat_template(const std::vector<ChatMessage>& msgs, bool add_gen,
                                         const std::string& tools_json = "") const override {
        // Qwen3 thinking templates mention enable_thinking; the Instruct-2507 template (no think block) does not -> plain ChatML
        const bool plain = cfg_.arch == "qwen3" && !cfg_.chat_template.empty() && cfg_.chat_template.find("enable_thinking") == std::string::npos;
        return lb::apply_chat_template(*tok_, plain ? "chatml" : (cfg_.hybrid() && cfg_.arch == "qwen3" ? "qwen35" : cfg_.arch), msgs, add_gen, thinking_, tools_json);
    }

    GenStats generate(const std::vector<int>& prompt, const GenOptions& opt, const TokenCallback& cb) override {
        struct TealStats { Transformer& m; ~TealStats() { if (m.teal_active() && lb::env_get("TEAL_STATS")) std::fprintf(stderr, "[veltra] %s\n", m.teal_report().c_str()); } } teal_stats{*model_};
        Detok detok(*tok_, true);
        bool cancelled = false;
        const bool hyb = hyb_on_ && opt.search.n <= 1;
        bool reuse_mtp = false;
        const auto t_sel0 = std::chrono::steady_clock::now();
        int reuse = hyb ? hyb_select(prompt, &reuse_mtp) : (prefix_cache_ ? select_slot(prompt) : 0);
        const double sel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sel0).count();
        if (!prefix_cache_) { slots_[0].tokens.clear(); slots_[1].tokens.clear(); }
        // Vision (Route A): encode the images, expand the <|image_pad|> runs to the grid size and hand the
        // embeddings to the transformer as an overlay. Image content is not part of the token prefix, so no
        // prefix/hybrid cache may be reused or stored for such a request (v1: cold prefill, no snapshot).
        Transformer::ImageOverlay vis_ovl;
        std::vector<std::vector<float>> vis_emb;
        std::vector<int> work_prompt = prompt;
        const bool has_images = !opt.images.empty();
        if (has_images) {
            if (opt.search.n > 1) throw std::runtime_error("vision requests do not support search branches");
            std::string ve;
            if (!ensure_vision(&ve)) {
                std::fprintf(stderr, "[vision] %s\n", ve.c_str());   // the path stays in the server log, not in the API reply
                throw std::runtime_error("vision: no usable vision sidecar (<model name>.visual.vlt) for this model");
            }
            const int img_tok = vision_->cfg().image_token_id;
            std::vector<int> work;
            work.reserve(prompt.size());
            size_t img_i = 0;
            for (size_t i = 0; i < prompt.size();) {
                if (prompt[i] != img_tok) { work.push_back(prompt[i++]); continue; }
                size_t j = i;
                while (j < prompt.size() && prompt[j] == img_tok) j++;
                if (img_i >= opt.images.size()) throw std::runtime_error("more <|image_pad|> runs than images in the prompt");
                const PromptImage& im = opt.images[img_i++];
                const int n = vision_->image_tokens(im.width, im.height);
                if (n <= 0) throw std::runtime_error("vision: image size unusable after smart_resize");
                std::vector<float> emb;
                std::string ee;
                const auto t_enc0 = std::chrono::steady_clock::now();
                if (!vision_->encode(im.rgb.data(), im.width, im.height, &emb, &ee)) throw std::runtime_error("vision encode: " + ee);
                std::fprintf(stderr, "[vision] img %dx%d -> %d tok: enc=%.0fms threads=%d\n", im.width, im.height, n,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count(),
                             vision_->last_threads());
                if ((size_t)n * cfg_.hidden_size != emb.size()) throw std::runtime_error("vision: grid/token mismatch");
                vis_emb.push_back(std::move(emb));
                vis_ovl.pos.push_back((int)work.size());
                vis_ovl.len.push_back(n);
                vis_ovl.emb.push_back(vis_emb.back().data());
                for (int k = 0; k < n; k++) work.push_back(img_tok);
                i = j;
            }
            if (img_i != opt.images.size()) throw std::runtime_error("more images than <|image_pad|> runs in the prompt");
            vis_ovl.image_token = img_tok;
            model_->set_image_overlay(&vis_ovl);
            reuse = 0;
            work_prompt.swap(work);
        }
        const std::vector<int>& run_prompt = has_images ? work_prompt : prompt;
        if (opt.search.n > 1) return generate_search(run_prompt, opt, cb, reuse);
        SpecDecoder dec(*model_);
        dec.kv_slot = active_;
        double save_ms = 0;
        if (hyb && !has_images) {
            dec.reuse_mtp_valid = reuse_mtp;
            const int chunk = prefill_chunk();
            // snapshot position: at least hyb_margin_ tokens before the end of the prompt (the chat template re-renders the tail of the previous turn, e.g. the
            // generation prompt), and at least 16 tokens away from the chunk boundaries: prefill forwards of < 16 tokens use other kernels (other float order)
            // than the >= 16 ones, so the pieces on both sides of the snapshot have to stay >= 16 tokens, the same as in a cold prefill (see hyb_hit_ok)
            const int snap = hyb_snap_pos((int)run_prompt.size() - 1 - hyb_margin_, chunk);
            if (snap >= 64 && snap >= reuse + 64) {   // (a piece [reuse, snap) shorter than 16 tokens would run the other kernels)
                dec.snap_at = snap;
                dec.on_snapshot = [&, chunk](int pos, bool mtp_valid) {
                    const auto t0 = std::chrono::steady_clock::now();
                    hyb_store(run_prompt, pos, chunk, mtp_valid);
                    save_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
            }
        }
        GenStats st;
        try {
            st = dec.run(run_prompt, opt, cfg_.eos_token_ids, [&](int id) {
                if (!cb) return true;
                if (!cb(id, detok.push(id))) { cancelled = true; return false; }
                return true;
            }, reuse);
        } catch (...) {
            if (has_images) model_->set_image_overlay(nullptr);
            slots_[active_].tokens.clear();
            hyb_hit_ = nullptr;
            throw;
        }
        if (has_images) model_->set_image_overlay(nullptr);
        hyb_hit_ = nullptr;
        if (has_images) slots_[active_].tokens.clear();   // image KV must not enter the token-keyed prefix cache
        else slots_[active_].tokens = dec.committed();
        slots_[active_].stamp = ++clock_;
        st.cached_tokens = reuse;
        if (hyb && lb::env_get("DEBUG_PC")) std::fprintf(stderr, "[pc-hyb] P=%zu cached=%d restore_ms=%.1f save_ms=%.1f snap_at=%d entries=%zu bytes=%zu budget=%zu prefill_s=%.2f\n", run_prompt.size(), reuse, sel_ms, save_ms, dec.snap_at, hyb_cache_.size(), hyb_bytes(), hyb_budget_, st.prefill_s);
        if (cancelled) st.finish_reason = "cancelled";
        if (model_->moe_turbo.active() && model_->moe_stat_tokens() > 0)
            std::fprintf(stderr, "[moe-turbo] avg experts/token-layer %.3f over %ld decode tokens*layers\n", model_->moe_avg_experts(), model_->moe_stat_tokens());
        return st;
    }

    // Batched generation: decode the eligible requests together (hybrid continuous batching); run the rest
    // through the normal generate() so sampling/search/prefix-cache behaviour is unchanged for them.
    void generate_batch(std::vector<BatchGenItem>& items, const BatchAdmitFn& admit) override {
        if (items.empty()) return;
        if (!cfg_.hybrid()) { for (auto& it : items) it.stats = generate(*it.prompt, *it.opt, it.cb); return; }
        const int qsa_thr = cfg_.has_qsa() ? (cfg_.indexer_budget / std::max(1, cfg_.indexer_compress_ratio) + 1) * std::max(1, cfg_.indexer_compress_ratio) : (1 << 30);
        // Greedy only: the single-stream sampled path consumes its RNG stream through the n-gram lookahead before
        // it draws the real token, so a batched sampler would not reproduce the same tokens. Sampled requests keep
        // the exact single-stream path.
        auto eligible = [&](const BatchGenItem& it) {
            return it.prompt && it.opt && !it.prompt->empty() && it.opt->search.n <= 1 &&
                   it.opt->sampling.temperature <= 0.f &&
                   (int)it.prompt->size() + std::max(0, it.opt->max_new_tokens) + 2 <= qsa_thr;
        };
        std::vector<size_t> bat, seq;
        for (size_t i = 0; i < items.size(); i++) (eligible(items[i]) ? bat : seq).push_back(i);
        for (size_t i : seq) items[i].stats = generate(*items[i].prompt, *items[i].opt, items[i].cb);
        if (bat.size() < 2) {   // batched T=1 is slower than the single-stream path (per-row overhead, no weight sharing)
            for (size_t i : bat) items[i].stats = generate(*items[i].prompt, *items[i].opt, items[i].cb);
            return;
        }
        std::vector<HybridBatchJob> hb;
        std::vector<std::unique_ptr<Detok>> det;
        std::vector<size_t> it_index;   // hb[k] <-> items[it_index[k]] (grows when a mid-batch stream is admitted)
        hb.reserve(bat.size()); det.reserve(bat.size()); it_index.reserve(bat.size());
        auto add_item = [&](size_t i) {
            BatchGenItem& it = items[i];
            det.push_back(std::make_unique<Detok>(*tok_, true));
            Detok* d = det.back().get();
            HybridBatchJob j;
            j.prompt = it.prompt;
            j.opt = it.opt;
            TokenCallback cb = it.cb;   // copy: `items` may reallocate when new requests are admitted
            j.on_token = [cb, d](int tok) { return cb ? cb(tok, d->push(tok)) : true; };
            hb.push_back(std::move(j));
            const size_t hbk = hb.size() - 1;
            it_index.push_back(i);
            // Per-stream completion: hand the final stats to the caller now, so a short request can reply
            // while the rest of the batch keeps decoding.
            hb[hbk].on_done = [&items, &hb, hbk, i] {
                const GenStats s = hb[hbk].stats;
                items[i].stats = s;
                if (items[i].on_done) items[i].on_done(s);
            };
        };
        for (size_t i : bat) add_item(i);
        HybridAdmitFn hadmit;
        if (admit) {
            hadmit = [&](std::vector<HybridBatchJob>& /*jobs*/, int active) -> int {
                const size_t before = items.size();
                const int added = admit(items, active);
                if (added <= 0) return 0;
                int n_hy = 0;
                for (size_t i = before; i < items.size(); i++) {
                    if (eligible(items[i])) { add_item(i); n_hy++; }
                    else items[i].stats = generate(*items[i].prompt, *items[i].opt, items[i].cb);   // rare newcomer: exact single-stream path
                }
                return n_hy;
            };
        }
        if (hybrid_generate_batch(*model_, cfg_, hb, hadmit)) {
            for (size_t k = 0; k < hb.size(); k++) items[it_index[k]].stats = hb[k].stats;
        } else {
            for (size_t k = 0; k < hb.size(); k++) items[it_index[k]].stats = generate(*items[it_index[k]].prompt, *items[it_index[k]].opt, items[it_index[k]].cb);
        }
    }

    // generate() always starts from the prompt, so a reset only has to drop the cached prefixes when the cache is off
    // (the prefix cache stays valid: it is keyed by the exact token ids of the previous prompts).
    void reset() override {
        model_->kv().len = 0;
        if (!prefix_cache_) { slots_[0].tokens.clear(); slots_[1].tokens.clear(); }
    }

    int context_limit() const override { return model_->kv().max_seq; }
    size_t kv_bytes() const override { return model_->kv().bytes(); }
    bool gpu_active() const override { return model_->gpu_active(); }

    bool batch_probe(const std::vector<std::vector<int>>& prompts, const std::vector<int>& batches, int steps,
                     const std::function<bool(int)>& keep_going, std::vector<BatchPoint>* out, std::string* why) override {
        auto unsupported = [&](const std::string& m) { if (why) *why = m; return false; };
        if (cfg_.hybrid()) return unsupported("batched decode ondersteunt geen hybride (DeltaNet) modellen");
        const int n = (int)prompts.size();
        int longest = 0;
        for (const auto& p : prompts) { if (p.size() < 2) return unsupported("prompt te kort voor de batchtest"); longest = std::max<int>(longest, (int)p.size()); }
        const int need = longest + steps + 8;
        if (n <= 0 || steps <= 0 || need > model_->kv().max_seq) return unsupported("batchtest past niet in de contextlimiet");
        struct Slices { Transformer& m; ~Slices() { m.clear_kv_slices(); } } guard{*model_};
        std::vector<int> slice(n);
        for (int i = 0; i < n; i++) slice[i] = model_->add_kv_slice(need);
        std::vector<BatchItem> it;
        for (int i = 0; i < n; i++) {   // every stream alone, chunks of 64 (as lb_gen --batch)
            const auto& p = prompts[i];
            const int P = (int)p.size();
            for (int c0 = 0; c0 < P - 1; c0 += 64) {
                if (!keep_going(0)) return true;
                const int c = std::min(64, P - 1 - c0);
                it.assign(c, BatchItem());
                for (int j = 0; j < c; j++) it[j] = {p[c0 + j], c0 + j, slice[i]};
                BatchOpts bo; bo.logits_from = c;
                model_->forward_batch(it.data(), c, bo, nullptr);
            }
        }
        const int V = cfg_.vocab_size;
        std::vector<float> logits;
        for (int b : batches) {
            if (b < 1 || b > n) continue;
            logits.resize((size_t)b * V);
            std::vector<int> cur(b), pos(b);
            for (int j = 0; j < b; j++) { cur[j] = prompts[j].back(); pos[j] = (int)prompts[j].size() - 1; }
            std::vector<double> ms;
            it.assign(b, BatchItem());
            BatchOpts bo; bo.greedy = true;
            for (int s = -1; s < steps; s++) {   // step -1 is an untimed warm-up
                if (!keep_going(b)) return true;
                for (int j = 0; j < b; j++) it[j] = {cur[j], pos[j], slice[j]};
                const auto t0 = std::chrono::steady_clock::now();
                model_->forward_batch(it.data(), b, bo, logits.data());
                const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (s >= 0) ms.push_back(dt);
                for (int j = 0; j < b; j++) {
                    const float* row = logits.data() + (size_t)j * V;
                    cur[j] = (int)(std::max_element(row, row + V) - row);
                    pos[j]++;
                }
            }
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2];
            out->push_back(BatchPoint{b, steps, med, med > 0 ? b * 1000.0 / med : 0.0});
        }
        return true;
    }

private:
    // Test-time search: all branches finish first, then the winning answer is delivered through the same token callback.
    GenStats generate_search(const std::vector<int>& prompt, const GenOptions& opt, const TokenCallback& cb, int reuse) {
        SearchRun run;
        try {
            run = run_search(*model_, *tok_, prompt, opt, cfg_.eos_token_ids, reuse);
        } catch (...) {
            slots_[active_].tokens.clear();
            throw;
        }
        slots_[active_].tokens = run.committed;
        slots_[active_].stamp = ++clock_;
        if (!run.cancelled && cb) {
            Detok detok(*tok_, true);
            for (int id : run.branches[run.verdict.winner].ids)
                if (!cb(id, detok.push(id))) break;
        }
        return run.stats;
    }

    // Prefix KV cache: two KV caches (the model's own + `spare_`); slots_[i] says which tokens the cache of slot i holds valid K/V for.
    // The model always works on slot `active_`; choosing the other slot swaps the two caches (O(1) pointer swaps).
    struct Slot { std::vector<int> tokens; uint64_t stamp = 0; };
    // Returns the number of prompt tokens (<= P-1) whose K/V is already in the (now active) cache.
    int select_slot(const std::vector<int>& prompt) {
        int L[2];
        for (int i = 0; i < 2; i++) {
            const auto& t = slots_[i].tokens;
            const size_t n = std::min(t.size(), prompt.size() > 0 ? prompt.size() - 1 : 0);
            size_t k = 0;
            while (k < n && t[k] == prompt[k]) k++;
            L[i] = (int)k;
        }
        int pick = active_;
        if (L[1 - active_] > L[active_]) pick = 1 - active_;
        else if (L[active_] == 0 && slots_[1 - active_].stamp < slots_[active_].stamp) pick = 1 - active_;   // nothing to reuse: overwrite the LRU slot
        if (pick != active_) {
            if (spare_.k8.empty() && spare_.kf.empty()) {
                const KvCache& k = model_->kv();
                spare_.nb = k.nb;
                spare_.init(k.mode, k.layers, k.kv_heads, k.head_dim, k.max_seq);
            }
            std::swap(model_->kv(), spare_);
            active_ = pick;
        }
        if (lb::env_get("DEBUG_PC")) std::fprintf(stderr, "[pc] L=%d,%d pick=%d active=%d tok0=%zu tok1=%zu P=%zu\n", L[0], L[1], pick, active_, slots_[0].tokens.size(), slots_[1].tokens.size(), prompt.size());
        return L[pick];
    }

    // ---- hybrid snapshot prefix cache. An entry holds the tokens [0, pos] (pos + 1 tokens: the MTP K/V of position pos - 1 depends on token pos) and the model
    // state at pos. generate() calls are serialised by the server (gen_mu); hyb_mu_ only protects the entry list.
    struct HybEntry { std::vector<int> tokens; HybSnapshot snap; int chunk = 0; bool mtp_valid = false; uint64_t stamp = 0; };
    // Exactness rule. A cold prefill cuts the prompt at multiples of `chunk`; a resumed one cuts at the snapshot position S too. Cutting a piece of >= 16
    // tokens in two pieces of >= 16 tokens does not change a single bit (tested: engine/pctest.cpp), but pieces of < 16 tokens run other kernels. So:
    // S is either on a chunk boundary or at least 16 tokens from both neighbouring boundaries (hyb_snap_pos), and a resumed prefill must not end with a
    // piece of < 16 tokens that a cold prefill would have run inside a bigger piece (hyb_hit_ok; E = number of tokens to prefill = prompt size - 1).
    static int hyb_snap_pos(int target, int chunk) {
        if (target <= 0) return 0;
        const int b = (target / chunk) * chunk, r = target - b;
        if (r == 0) return target;
        if (chunk < 32) return b;
        if (r < 16) return b;
        if (r > chunk - 16) return b + chunk - 16;
        return target;
    }
    static bool hyb_hit_ok(int S, int E, int chunk) {
        if (S > E) return false;
        if (S % chunk == 0 || S == E) return true;
        const int next = (S / chunk) * chunk + chunk;
        return std::min(next, E) - S >= 16;
    }
    // Longest entry whose tokens are a prefix of `prompt` (and whose position leaves at least the last prompt token to feed): restore it, return its position.
    int hyb_select(const std::vector<int>& prompt, bool* mtp_valid) {
        std::lock_guard<std::mutex> lk(hyb_mu_);
        hyb_hit_ = nullptr;
        const int chunk = prefill_chunk();
        HybEntry* best = nullptr;
        size_t lcp_best = 0;
        for (auto& e : hyb_cache_) {
            const size_t n = e->tokens.size();
            size_t k = 0;
            const size_t lim = std::min(n, prompt.size());
            while (k < lim && e->tokens[k] == prompt[k]) k++;
            lcp_best = std::max(lcp_best, k);
            if (e->chunk != chunk || n < 2 || k != n || n > prompt.size()) continue;   // n tokens = pos + 1; pos <= P - 1
            if (!hyb_hit_ok(e->snap.pos, (int)prompt.size() - 1, chunk)) continue;
            if (best && n <= best->tokens.size()) continue;
            best = e.get();
        }
        if (lb::env_get("DEBUG_PC")) std::fprintf(stderr, "[pc-hyb] select: P=%zu entries=%zu best_lcp=%zu hit=%d\n", prompt.size(), hyb_cache_.size(), lcp_best, best ? (int)best->snap.pos : 0);
        if (!best) return 0;
        if (!model_->hyb_snapshot_restore(best->snap)) return 0;
        best->stamp = ++clock_;
        hyb_hit_ = best;
        *mtp_valid = best->mtp_valid;
        return best->snap.pos;
    }
    // Called from inside the prefill loop right after the chunk that ended at `pos`.
    void hyb_store(const std::vector<int>& prompt, int pos, int chunk, bool mtp_valid) {
        auto e = std::make_unique<HybEntry>();
        if (!model_->hyb_snapshot_save(&e->snap, pos)) return;
        e->tokens.assign(prompt.begin(), prompt.begin() + pos + 1);
        e->chunk = chunk; e->mtp_valid = mtp_valid; e->stamp = ++clock_;
        std::lock_guard<std::mutex> lk(hyb_mu_);
        for (size_t i = 0; i < hyb_cache_.size();) {   // the entry this request resumed from (and any duplicate) is superseded by its extension
            const HybEntry* o = hyb_cache_[i].get();
            const bool prefix_of_new = o->tokens.size() <= e->tokens.size() && std::equal(o->tokens.begin(), o->tokens.end(), e->tokens.begin());
            if (o == hyb_hit_ || (prefix_of_new && o->tokens.size() == e->tokens.size())) hyb_cache_.erase(hyb_cache_.begin() + i); else i++;
        }
        hyb_hit_ = nullptr;
        hyb_cache_.push_back(std::move(e));
        // at most hyb_max_ entries and, when a byte budget is set (--prefix-cache-mb / VELTRA_PREFIX_CACHE_BYTES), within it: least recently used go first
        std::vector<PcEntryInfo> info;
        for (const auto& x : hyb_cache_) info.push_back({x->snap.bytes(), x->stamp});
        std::vector<size_t> drop = pc_evict_plan(info, (size_t)hyb_max_, hyb_budget_);
        std::sort(drop.rbegin(), drop.rend());
        for (size_t i : drop) hyb_cache_.erase(hyb_cache_.begin() + i);
    }
    std::vector<std::unique_ptr<HybEntry>> hyb_cache_;
    size_t hyb_bytes() const { size_t n = 0; for (const auto& x : hyb_cache_) n += x->snap.bytes(); return n; }   // DEBUG_PC output
    HybEntry* hyb_hit_ = nullptr;
    std::mutex hyb_mu_;
    bool hyb_on_ = false;
    int hyb_max_ = 3, hyb_margin_ = 16;
    size_t hyb_budget_ = 0;   // bytes the snapshots may use together (0 = no limit, only hyb_max_ entries)

    KvCache spare_;
    Slot slots_[2];
    int active_ = 0;
    uint64_t clock_ = 0;
    bool prefix_cache_ = true;
    bool thinking_ = true;
    std::unique_ptr<LbtFile> file_;   // must outlive model_ (Transformer keeps a reference)
    ModelConfig cfg_;
    std::unique_ptr<Tokenizer> tok_;
    Isa isa_ = Isa::Scalar;
    std::unique_ptr<Transformer> model_;
    std::string lbt_path_;                          // for the vision sidecar (<stem>.visual.vlt)
    std::unique_ptr<LbtFile> vision_file_;          // must outlive vision_
    std::unique_ptr<VisionEncoder> vision_;         // loaded lazily on the first image request

    bool ensure_vision(std::string* err) {
        if (vision_) return true;
        std::string path;
        if (const char* e = lb::env_get("VISION_SIDECAR")) path = e;
        if (path.empty()) {
            path = lbt_path_;
            const size_t dot = path.rfind('.');
            if (dot != std::string::npos) path = path.substr(0, dot);
            path += ".visual.vlt";
        }
        auto vf = std::make_unique<LbtFile>();
        if (!vf->open(path, err)) return false;
        auto ve = std::make_unique<VisionEncoder>();
        if (!ve->load(*vf, err)) return false;
        vision_file_ = std::move(vf);
        vision_ = std::move(ve);
        return true;
    }

public:
    void set_lbt_path(std::string p) { lbt_path_ = std::move(p); }

private:
};

}  // namespace

std::unique_ptr<Engine> Engine::load(const std::string& lbt_path, std::string* err) {
    const EngineOptions opts = engine_default_options();
    auto file = std::make_unique<LbtFile>();
    std::string e;
    if (!file->open(lbt_path, &e)) { if (err) *err = "open: " + e; return nullptr; }
    ModelConfig cfg;
    if (!parse_model_config(*file, &cfg, &e)) { if (err) *err = "config: " + e; return nullptr; }

    // tokenizer: embedded blob first, else sidecar "<model>.tokenizer.json" (+ "<model>.tokenizer_config.json")
    std::string tj = blob(*file, "tokenizer.json"), tc = blob(*file, "tokenizer_config.json");
    if (tj.empty()) {
        read_file(lbt_path + ".tokenizer.json", &tj);
        if (tc.empty()) read_file(lbt_path + ".tokenizer_config.json", &tc);
    }
    if (tj.empty()) { if (err) *err = "no tokenizer.json embedded or as sidecar"; return nullptr; }
    std::unique_ptr<Tokenizer> tok = Tokenizer::from_json(tj, tc, &e);
    if (!tok) { if (err) *err = "tokenizer: " + e; return nullptr; }
    if (cfg.eos_token_ids.empty() && tok->eos_token_id() >= 0) cfg.eos_token_ids.push_back(tok->eos_token_id());
    try {
        auto eng = std::make_unique<EngineImpl>(std::move(file), std::move(cfg), std::move(tok), opts);
        eng->set_lbt_path(lbt_path);   // vision sidecar lookup (<stem>.visual.vlt), loaded lazily
        return eng;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return nullptr;
    }
}

}  // namespace lb
