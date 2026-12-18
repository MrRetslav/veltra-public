// EAGLE-3 drafter for --apex / --apex-exact. A published 1-layer EAGLE-3 head for Qwen3-30B-A3B, converted with plain int4 rounding (no training,
// no calibration; scripts/eagle_convert.py). Drafted tokens are only proposals: every emitted token still comes from the target's verify pass.
//   --apex-eagle FILE  (= LB_APEX_EAGLE / VELTRA_APEX_EAGLE)  the converted head; only used with plain greedy lookup chains
//   LB_APEX_EAGLE_KMAX=k (default 6), LB_APEX_EAGLE_FIXED=k (testing: always draft k, no gate), LB_APEX_EAGLE_GATE=0 (never switch off)
//   LB_APEX_EAGLE_CHECK=1: compare every int4 matrix product of the first calls against a float dequantised reference (stderr)
//   LB_EAGLE_SCREEN=N: draft output layer = 1-bit screen of all rows + exact int4 rerank of the top N (x86 with AVX2, legacy E3L3/EGL1 2048-wide heads only)
//   LB_RC3_GQA=1: grouped-query draft attention (one K/V read per group); proposals only
// Draft state: pair j = (embed(x_{j+1}), fc(aux_j)) predicts x_{j+2}; aux_j = residual stream of the target after layers 2, 24, 45 at position j.
//
// v4: file formats EGL1 / E3L3 (1 layer, d_draft = H, V_draft head, d2t) and E3L4 (E3 header v2: d_draft, n_layers <= 4 with NH/NKV/HD/I per layer, full or low-rank
// head, d2t optional (absent = identity), optional stop-head block); see exp_eagle3_l3/v4/E3HDR_V2_DESIGN.md.  For E3L3 / EGL1 files every product is evaluated in
// the same order as before (bit-identical proposals).  Layer 0 reads [rms(embed(token)) | rms(hidden)] (H + d columns); layers >= 1 read rms(previous layer) (d columns).
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif
#if defined(__AVX2__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LB_EAGLE_X86 1
#endif

#include "binary_gemv.h"
#ifdef __x86_64__
#include "egl_screen.h"
#endif
#include "i3_gemv.h"
#include "lb_common.h"
#include "nibble_gemv.h"
#include "ops.h"
#include "threadpool.h"
#include "transformer.h"

namespace lb {

// What the drafter needs from the target model (so that it can be tested without a model file).
struct EagleHost {
    int hidden = 0;                                  // target hidden size H
    Isa isa = Isa::Scalar;                           // kernel ISA
    ThreadPool* pool = nullptr;
    std::function<void(int, float*)> embed;          // embedding row of a target token id (H floats)
};

class EagleDrafter {
public:
    static constexpr int kBatch = 8;
    static constexpr int kMaxLayers = 4;

    ~EagleDrafter() { free_store(); }

    struct Mat {
        int rows = 0, rpad = 0, cols = 0;
        const uint8_t* w = nullptr;
        const float* gs = nullptr;
        bool i3 = false;   // INT3 g128 (.i3 stream, engine/i3_gemv.h) instead of nibble-INT4; changes proposals only
        bool q8 = false;   // Q8 g128 (E3L4 v5 `fc.q8` + `fc.gs`): int8 weights [rpad][cols] row-major, f32 scale [rpad][cols/128] row-major (not 0.5-folded)
    };

    bool load(const std::string& path, Transformer* tr, std::string* err) {
        EagleHost h;
        h.hidden = tr->hidden_size();
        h.isa = tr->isa();
        h.pool = &tr->pool();
        h.embed = [tr](int id, float* dst) { tr->embed_row(id, dst); };
        return load_host(path, h, err);
    }

    bool load_host(const std::string& path, const EagleHost& host, std::string* err) {
        host_ = host;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { *err = "cannot open " + path; return false; }
        char magic[4];
        uint32_t n = 0;
        if (std::fread(magic, 1, 4, f) != 4) { std::fclose(f); *err = "short magic"; return false; }
        is_e3l3_ = (std::memcmp(magic, "E3L3", 4) == 0);
        is_v2_ = (std::memcmp(magic, "E3L4", 4) == 0);
        if (!is_e3l3_ && !is_v2_ && std::memcmp(magic, "EGL1", 4) != 0) { std::fclose(f); *err = "not an EGL1, E3L3 or E3L4 file"; return false; }
        if (std::fread(&n, 4, 1, f) != 1 || n > 512) { std::fclose(f); *err = "bad entry count"; return false; }
        H_ = host_.hidden;
        d_ = H_;
        eps_ = 1e-6f; rope_theta_ = 1e6f;
        nl_ = 1;
        head_kind_ = 0; head_rank_ = 0;
        stop_hid_ = 0; stop_k_ = 0;
        bool has_d2t = true;
        int V_total = 0;
        struct LayerCfg { int NH = 32, NKV = 4, HD = 128, I = 0; } lc[kMaxLayers];
        if (is_v2_) {
            uint32_t h[32];
            if (std::fread(h, 4, 2, f) != 2 || h[0] != 2 || h[1] < 16 || h[1] > 32) { std::fclose(f); *err = "bad E3L4 header (version / size)"; return false; }
            if (h[1] > 2 && std::fread(h + 2, 4, h[1] - 2, f) != h[1] - 2) { std::fclose(f); *err = "short E3L4 header"; return false; }
            hdr_u32_ = (int)h[1];
            if ((int)h[2] != H_) { std::fclose(f); *err = "E3L4 H=" + std::to_string(h[2]) + " does not match the target hidden size " + std::to_string(H_); return false; }
            d_ = (int)h[3];
            nl_ = (int)h[4];
            if (d_ <= 0 || d_ % 128 || nl_ < 1 || nl_ > kMaxLayers) { std::fclose(f); *err = "bad d_draft / n_layers"; return false; }
            aux_layers_ = {(int)h[5], (int)h[6], (int)h[7]};
            V_total = (int)h[8];
            head_kind_ = (int)h[9];
            head_rank_ = (int)h[10];
            has_d2t = (h[11] & 1) != 0;
            const bool has_stop = (h[11] & 2) != 0;
            if (has_stop) { stop_hid_ = (int)h[12]; stop_k_ = (int)h[13]; }
            if (hdr_u32_ > 14) { float t; std::memcpy(&t, &h[14], 4); if (t > 0) rope_theta_ = t; }
            if (hdr_u32_ > 15) { float e; std::memcpy(&e, &h[15], 4); if (e > 0) eps_ = e; }
            for (int l = 0; l < nl_; l++) {
                if (hdr_u32_ < 16 + 4 * (l + 1)) { std::fclose(f); *err = "E3L4 header too short for its layers"; return false; }
                lc[l].NH = (int)h[16 + 4 * l]; lc[l].NKV = (int)h[17 + 4 * l]; lc[l].HD = (int)h[18 + 4 * l]; lc[l].I = (int)h[19 + 4 * l];
                if (lc[l].NH <= 0 || lc[l].NKV <= 0 || lc[l].NH % lc[l].NKV || lc[l].HD <= 0 || (lc[l].HD % 2) || lc[l].I <= 0 || lc[l].I % 128 || (lc[l].NH * lc[l].HD) % 128) {
                    std::fclose(f); *err = "bad layer config"; return false;
                }
            }
            if (head_kind_ == 1 && (head_rank_ <= 0 || head_rank_ % 128)) { std::fclose(f); *err = "low-rank head rank must be a positive multiple of 128"; return false; }
        } else if (is_e3l3_) {
            struct E3Hdr { uint32_t H, NH, NKV, HD, I_ffn, V_draft, l0, l1, l2, flags; } h3{};
            if (std::fread(&h3, sizeof(E3Hdr), 1, f) != 1) { std::fclose(f); *err = "short E3L3 header"; return false; }
            lc[0].NH = (int)h3.NH; lc[0].NKV = (int)h3.NKV; lc[0].HD = (int)h3.HD; lc[0].I = (int)h3.I_ffn;
            if ((int)h3.H != H_) { std::fclose(f); *err = "hidden/head size mismatch"; return false; }
            V_total = (int)h3.V_draft;
            aux_layers_ = {(int)h3.l0, (int)h3.l1, (int)h3.l2};
        } else {
            lc[0].NH = 32; lc[0].NKV = 4; lc[0].HD = 128; lc[0].I = 6 * H_;
            V_total = kVocab;
            aux_layers_ = {2, 24, 45};
        }
        if (H_ <= 0 || lc[0].HD <= 0 || (lc[0].HD % 2) != 0) { std::fclose(f); *err = "hidden/head size mismatch"; return false; }
        V_draft_ = V_total;
        struct Ent { char name[64]; uint32_t type, rows, cols, pad; uint64_t off, bytes; };
        std::vector<Ent> es(n);
        if (std::fread(es.data(), sizeof(Ent), n, f) != n) { std::fclose(f); *err = "short header"; return false; }
        uint64_t end = 0;
        for (auto& e : es) end = std::max(end, e.off + e.bytes);
        if (end > (1ull << 30)) { std::fclose(f); *err = "file too large"; return false; }
        uint8_t* base = alloc_store((size_t)end);
        if (!base) { std::fclose(f); *err = "alloc failed"; return false; }
        std::fseek(f, 0, SEEK_SET);
        if (std::fread(base, 1, (size_t)end, f) != end) { std::fclose(f); *err = "short file"; return false; }
        std::fclose(f);
        std::map<std::string, const Ent*> by;
        for (auto& e : es) by[std::string(e.name, strnlen(e.name, 64))] = &e;
        bool ok = true;
        auto mat = [&](const std::string& name, int rows, int cols) {
            Mat m;
            if (auto wq = by.find(name + ".q8"); wq != by.end()) {   // Q8 g128 (v5 fc): same product semantics as the nibble path (int8 activations per 128 tile, fma over tiles)
                auto gq = by.find(name + ".gs");
                const size_t ntq = (size_t)(cols / 128), rpq = (size_t)((rows + 63) / 64 * 64);
                if (cols % 128 || gq == by.end() || (int)wq->second->rows != rows || (int)wq->second->cols != cols || wq->second->bytes != rpq * (size_t)cols || gq->second->bytes != rpq * ntq * 4) {
                    ok = false; *err = "missing / wrong shape or size: " + name + ".q8"; return m;
                }
                m.rows = rows; m.rpad = (int)rpq; m.cols = cols; m.q8 = true;
                m.w = base + wq->second->off; m.gs = (const float*)(base + gq->second->off);
                return m;
            }
            if (auto w3 = by.find(name + ".i3"); w3 != by.end()) {
                m.rows = rows; m.rpad = (rows + 63) / 64 * 64; m.cols = cols; m.i3 = true;
                if ((int)w3->second->rows != rows || (int)w3->second->cols != cols || cols % 256 || w3->second->bytes != i3_bytes(m.rpad, cols)) { ok = false; *err = "wrong shape: " + name; return m; }
                m.w = base + w3->second->off;
                return m;
            }
            auto w = by.find(name + ".n4"), g = by.find(name + ".gs");
            if (w == by.end() || g == by.end() || (int)w->second->rows != rows || (int)w->second->cols != cols) { ok = false; *err = "missing / wrong shape: " + name; return m; }
            m.rows = rows; m.rpad = (rows + 63) / 64 * 64; m.cols = cols;
            const size_t nt = (size_t)(cols / 128);
            if (w->second->bytes != (size_t)m.rpad * cols / 2 || g->second->bytes != (size_t)m.rpad * nt * 4) { ok = false; *err = "wrong byte size: " + name; return m; }
            m.w = base + w->second->off; m.gs = (const float*)(base + g->second->off);
            return m;
        };
        auto vec = [&](const std::string& name, size_t cnt) -> const float* {
            auto it = by.find(name);
            if (it == by.end() || it->second->bytes != cnt * 4) { ok = false; *err = "missing / wrong size: " + name; return nullptr; }
            return (const float*)(base + it->second->off);
        };
        auto nm = [&](int l, const char* b) { return is_v2_ ? "L" + std::to_string(l) + "." + b : std::string(b); };
        mats_by_name_.clear();
        fc_ = mat("fc", d_, 3 * H_);
        mats_by_name_["fc"] = &fc_;
        L_.assign(nl_, Layer());
        for (int l = 0; l < nl_ && ok; l++) {
            Layer& Ly = L_[(size_t)l];
            Ly.NH = lc[l].NH; Ly.NKV = lc[l].NKV; Ly.HD = lc[l].HD; Ly.I = lc[l].I;
            Ly.QD = Ly.NH * Ly.HD; Ly.KVD = Ly.NKV * Ly.HD;
            const int cin = l == 0 ? H_ + d_ : d_;
            Ly.cin = cin;
            Ly.q = mat(nm(l, "q"), Ly.QD, cin); Ly.k = mat(nm(l, "k"), Ly.KVD, cin); Ly.v = mat(nm(l, "v"), Ly.KVD, cin);
            Ly.o = mat(nm(l, "o"), d_, Ly.QD);
            Ly.gate = mat(nm(l, "gate"), Ly.I, d_); Ly.up = mat(nm(l, "up"), Ly.I, d_); Ly.down = mat(nm(l, "down"), d_, Ly.I);
            const char* mn[7] = {"q", "k", "v", "o", "gate", "up", "down"};
            Mat* mp[7] = {&Ly.q, &Ly.k, &Ly.v, &Ly.o, &Ly.gate, &Ly.up, &Ly.down};
            for (int i = 0; i < 7; i++) {
                mats_by_name_[nm(l, mn[i])] = mp[i];
                if (mp[i]->rows % 64) { ok = false; *err = "layer matrix rows must be a multiple of 64: " + nm(l, mn[i]); }   // batched products use rpad strides
            }
            if (l == 0) {
                Ly.ln_in = vec(nm(0, "input_layernorm"), (size_t)H_);
                ln_hid_ = vec(nm(0, "hidden_norm"), (size_t)d_);
            } else {
                Ly.ln_in = vec(nm(l, "input_layernorm"), (size_t)d_);
            }
            Ly.ln_post = vec(nm(l, "post_attention_layernorm"), (size_t)d_);
        }
        if (d_ % 64) { ok = false; *err = "d_draft must be a multiple of 64"; }
        if (head_kind_ == 0) {
            lm_ = mat("lm_head", V_draft_, d_);
            mats_by_name_["lm_head"] = &lm_;
        } else {
            lm_a_ = mat("lm_a", head_rank_, d_);
            lm_ = mat("lm_b", V_draft_, head_rank_);
            mats_by_name_["lm_a"] = &lm_a_; mats_by_name_["lm_b"] = &lm_;
        }
        ln_out_ = vec("norm", (size_t)d_);
        d2t_u32_ = nullptr; d2t_ = nullptr;
        if (is_v2_ ? has_d2t : is_e3l3_) d2t_u32_ = (const uint32_t*)vec("d2t", (size_t)V_draft_);
        else if (!is_v2_) d2t_ = (const int32_t*)vec("d2t", (size_t)V_draft_);
        stop_ = StopHead();
        if (ok && is_v2_ && stop_hid_ > 0) {
            auto it = by.find("stop_head");
            if (it == by.end()) { ok = false; *err = "stop-head flag set but no stop_head entry"; }
            else if (!set_stop_fp16((const uint16_t*)(base + it->second->off), (size_t)(it->second->bytes / 2), stop_hid_, stop_k_, err)) ok = false;
        }
        if (!ok) return false;
        d2t_inv_.clear();
        if (d2t_u32_ || d2t_) for (int i = 0; i < V_draft_; i++) {
            const int tid = is_e3l3_ || is_v2_ ? (int)d2t_u32_[i] : (i + d2t_[i]);
            d2t_inv_[tid] = i;
        }
        // rope tables (shared by layers with the same head dim)
        ropes_.clear();
        for (int l = 0; l < nl_; l++) {
            int idx = -1;
            for (size_t r = 0; r < ropes_.size(); r++) if (ropes_[r].hd == L_[(size_t)l].HD) idx = (int)r;
            if (idx < 0) {
                Rope rp;
                rp.hd = L_[(size_t)l].HD;
                const int half = rp.hd / 2;
                rp.cos.resize((size_t)kMaxPos * half); rp.sin.resize((size_t)kMaxPos * half);
                for (int i = 0; i < half; i++) {
                    const double inv = 1.0 / std::pow((double)rope_theta_, (double)(2 * i) / rp.hd);
                    for (int p = 0; p < kMaxPos; p++) { rp.cos[(size_t)p * half + i] = (float)std::cos(p * inv); rp.sin[(size_t)p * half + i] = (float)std::sin(p * inv); }
                }
                ropes_.push_back(std::move(rp));
                idx = (int)ropes_.size() - 1;
            }
            L_[(size_t)l].rope = idx;
        }
        other_.K.assign(nl_, {}); other_.V.assign(nl_, {});
        for (auto& Ly : L_) { Ly.K.clear(); Ly.V.clear(); Ly.ck.clear(); Ly.cv.clear(); }
        check_ = lb::env_get("APEX_EAGLE_CHECK") && std::atoi(lb::env_get("APEX_EAGLE_CHECK")) != 0 ? 40 : 0;
        auto envi = [](const char* n, int d) { const char* e = lb::env_get(n); return e ? std::atoi(e) : d; };
        gqa_ = envi("RC3_GQA", (is_e3l3_ || is_v2_) ? 1 : 0) != 0;
        fast_head_ = is_v2_;
#ifdef __x86_64__
        screen_n_ = envi("EAGLE_SCREEN", 0);   // > 0: draft lm_head = 1-bit screen of all rows + exact int4 rerank of the top N (proposals only)
        if (screen_n_ > 0) {   // needs AVX2 (runtime check through the engine ISA) and the int4 head; otherwise the full draft head is used
            if (head_kind_ != 0 || lm_.i3 || lm_.q8 || host_.isa == Isa::Scalar || !screen_.build(lm_.w, lm_.gs, lm_.rpad, lm_.cols)) {
                std::fprintf(stderr, "[eagle] screened draft head not available for this file / CPU (needs AVX2, an int4 dense head): using the full draft head\n");
                screen_n_ = 0;
            } else {
                std::fprintf(stderr, "[eagle] screened draft head: top %d of %d rows, screen %.2f MB\n", screen_n_, lm_.rows, screen_.bytes() / 1e6);
            }
        }
#endif
        return true;
    }
    const std::vector<int>& aux_layers() const { return aux_layers_; }
    size_t store_bytes() const { return store_bytes_; }
    int map_target(int draft_idx) const {
        if (d2t_u32_) return (int)d2t_u32_[draft_idx];
        if (d2t_) return draft_idx + d2t_[draft_idx];
        return draft_idx;   // E3L4 without a d2t table: the draft vocabulary is the target vocabulary
    }
    bool in_vocab(int target_id) const { return (d2t_u32_ || d2t_) ? d2t_inv_.count(target_id) != 0 : (target_id >= 0 && target_id < V_draft_); }
    int second_tok() const { return sec_tok_; }
    float second_p() const { return sec_p_; }
    bool last_full() const { return last_full_; }
    // ---- introspection (selftest / stop head)
    int d_draft() const { return d_; }
    int n_layers() const { return nl_; }
    int vocab() const { return V_draft_; }
    int head_kind() const { return head_kind_; }
    int head_rank() const { return head_rank_; }
    bool is_v2() const { return is_v2_; }
    const std::vector<float>& last_logits() const { return lg_; }     // full draft-vocabulary logits of the last head evaluation
    const std::vector<float>& last_hidden() const { return h2_; }      // final hidden (before the output norm) of the last evaluated position
    const std::vector<float>& head_input() const { return mi_; }       // output-normed hidden (the head input, d floats)
    float last_p() const { return last_p_; }
    float last_margin() const { return last_margin_; }
    // y[rows] = M x with the engine's int8-activation nibble product (selftest: compared bit-for-bit with a NumPy emulation)
    int test_matvec(const std::string& name, const float* x, float* y) {   // returns the number of rows written (y: rows floats) or -1
        auto it = mats_by_name_.find(name);
        if (it == mats_by_name_.end()) return -1;
        const Mat& M = *it->second;
        Act a;
        quant(x, M.cols, 1, a);
        std::vector<float> out((size_t)M.rpad);
        const Job j{&M, &a, out.data()};
        gemm(&j, 1, 1);
        std::memcpy(y, out.data(), (size_t)M.rows * sizeof(float));
        return M.rows;
    }

    // ---- calibrated stop head (E3L4 stop_head block or a separate stop_head_fp16.bin): P(draft argmax == target argmax)
    // features [mi (d) | step one-hot (k) | p_max | margin / 10] -> silu(W1 f + b1) . w2 + b2 -> sigmoid ; "step" = training step s (0 = first draft from the real pair)
    bool has_stop_head() const { return stop_.ok; }
    bool load_stop_file(const std::string& path, std::string* err) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { *err = "cannot open " + path; return false; }
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint16_t> buf((size_t)sz / 2);
        if (std::fread(buf.data(), 2, buf.size(), f) != buf.size()) { std::fclose(f); *err = "short stop head file"; return false; }
        std::fclose(f);
        const int k = lb::env_get("EAGLE3_STOP_K") ? std::atoi(lb::env_get("EAGLE3_STOP_K")) : 4;
        // elements = hid * (d + k + 2) + 2 * hid + 1  ->  hid = (n - 1) / (d + k + 4)
        const long n = (long)buf.size();
        if (n < 2 || (n - 1) % (d_ + k + 4) != 0) { *err = "stop head size does not fit d_draft=" + std::to_string(d_) + " k=" + std::to_string(k); return false; }
        return set_stop_fp16(buf.data(), buf.size(), (int)((n - 1) / (d_ + k + 4)), k, err);
    }
    int stop_steps() const { return stop_.k; }
    // calibrated acceptance probability of the draft that finish_head() just produced; step = training step index (clamped to the one-hot width)
    float stop_prob(int step) const {
        if (!stop_.ok) return 1.f;
        const int in = d_ + stop_.k + 2;
        stop_f_.assign((size_t)in, 0.f);
        std::memcpy(stop_f_.data(), mi_.data(), (size_t)d_ * sizeof(float));
        stop_f_[(size_t)d_ + (size_t)std::min(std::max(step, 0), stop_.k - 1)] = 1.f;
        stop_f_[(size_t)d_ + stop_.k] = last_p_;
        stop_f_[(size_t)d_ + stop_.k + 1] = last_margin_ / 10.f;
        float o = stop_.b2;
        for (int h = 0; h < stop_.hid; h++) {
            const float* w = &stop_.w1[(size_t)h * in];
            float z = stop_.b1[(size_t)h];
            for (int i = 0; i < in; i++) z += w[i] * stop_f_[(size_t)i];
            o += (z / (1.f + std::exp(-z))) * stop_.w2[(size_t)h];
        }
        return 1.f / (1.f + std::exp(-o));
    }

    // Draft state across requests (server prefix cache). One state per target KV slot, tagged with the token history it was built from.
    // select(slot) makes that slot's state current. covers(prompt, reuse) = this state can continue at exactly the position where the target
    // resumes: same tokens in [0, reuse) and residual rows (or built pairs) for all of them. rewind(reuse) truncates to that point without any
    // target work. Pair j = (embed(x_{j+1}), fc(aux_j)): pairs j <= reuse - 2 stay valid; pair reuse - 1 contains x_reuse = prompt[reuse], which
    // may differ now, so if it was built it is dropped and rebuilt from its saved fc(aux_j) row (G_, kept per built pair; the aux row is gone).
    // The history stays empty until set_history() at the end of the request, so a request that throws leaves a state that covers() rejects.
    void select(int slot) {
        slot = slot != 0;
        if (slot == slot_) return;
        std::swap(real_, other_.real);
        std::swap(aux_base_, other_.aux_base);
        std::swap(carry_pos_, other_.carry_pos);
        aux_.swap(other_.aux); G_.swap(other_.G); carry_.swap(other_.carry); hist_.swap(other_.hist);
        other_.K.resize((size_t)nl_); other_.V.resize((size_t)nl_);
        for (int l = 0; l < nl_; l++) { L_[(size_t)l].K.swap(other_.K[(size_t)l]); L_[(size_t)l].V.swap(other_.V[(size_t)l]); }
        slot_ = slot;
    }
    // number of leading positions of `prompt` this state could continue from
    int reach(const std::vector<int>& prompt) const {
        int lcp = 0;
        const int n = (int)std::min(hist_.size(), prompt.size());
        while (lcp < n && hist_[(size_t)lcp] == prompt[(size_t)lcp]) lcp++;
        return std::min(lcp, positions());
    }
    bool covers(const std::vector<int>& prompt, int reuse) const { return reuse == 0 || reach(prompt) >= reuse; }
    void rewind(int reuse) {   // only after covers(..., reuse)
        if (reuse == 0) {
            real_ = 0; aux_base_ = 0; carry_pos_ = -1; aux_.clear();
        } else if (real_ >= reuse) {
            carry_.assign(G_.begin() + (size_t)(reuse - 1) * d_, G_.begin() + (size_t)reuse * d_);
            carry_pos_ = reuse - 1;
            real_ = reuse - 1;
            aux_.clear(); aux_base_ = reuse;
        } else {
            aux_.resize((size_t)(reuse - aux_base_) * 3 * H_);   // pairs [real_, reuse) are still pending: keep their rows
        }
        for (auto& Ly : L_) { Ly.K.resize((size_t)real_ * Ly.KVD); Ly.V.resize((size_t)real_ * Ly.KVD); Ly.ck.clear(); Ly.cv.clear(); }
        G_.resize((size_t)real_ * d_);
        depth_ = 0;
        hist_.clear();
    }
    int pending_pairs() const { return positions() - real_; }
    void set_history(const std::vector<int>& ctx) { hist_ = ctx; }
    // residual rows (3 * H floats each) of the next `count` committed target positions
    void push_aux(const float* rows, int count) { aux_.insert(aux_.end(), rows, rows + (size_t)count * 3 * H_); }
    int positions() const { return aux_base_ + (int)(aux_.size() / ((size_t)3 * H_)); }

    // K/V of all real pairs j < upto (no drafts); batched.  (With more than one layer every layer but the last runs its full body for these pairs.)
    void catch_up(const std::vector<int>& ctx, int upto) {
        while (real_ < upto) {
            const int E = real_ == carry_pos_ ? 1 : std::min(kBatch, upto - real_);
            pairs(ctx, real_, E, false);
        }
        drop_aux();
    }
    // first draft: the newest token is ctx.back() = x_m, the target has processed positions 0..m-1. Returns the target id, *p = its softmax probability in the draft vocabulary.
    int first(const std::vector<int>& ctx, float* p) {
        prime_first(ctx);
        return finish_head(p);
    }
    // Prime K/V and h2_ at m-1 without running lm_head (for Hybrid MTP j=1 -> EAGLE-3 j=2..5)
    void prime_first(const std::vector<int>& ctx) {
        const int m = (int)ctx.size() - 1;
        if (positions() != m || m < 1) fail("eagle: aux rows out of sync (" + std::to_string(positions()) + " vs " + std::to_string(m) + ")");
        if (real_ > m - 1) fail("eagle: draft state ahead of the target");
        catch_up(ctx, m - 1);
        pairs(ctx, m - 1, 1, true);
        drop_aux();
        for (auto& Ly : L_) { Ly.ck.clear(); Ly.cv.clear(); }
        depth_ = 0;
    }
    // next draft after `prev` (the draft returned by the last first()/next()); m = index of x_m of the current chain
    // optional per-section timing of next() (EAGLE_PROF=1; the bench prints it): qkv products, attention, body (o + FFN), head
    double prof_ms_[4] = {0, 0, 0, 0};
    long prof_n_ = 0;
    int next(int prev, float* p) {
        static const bool prof_on = lb::env_get("EAGLE_PROF") && std::atoi(lb::env_get("EAGLE_PROF")) != 0;
        using PC = std::chrono::steady_clock;
        auto pt = [&](int k, PC::time_point& t0) { if (prof_on) { const auto t1 = PC::now(); prof_ms_[k] += std::chrono::duration<double, std::milli>(t1 - t0).count(); t0 = t1; } };
        PC::time_point t0 = prof_on ? PC::now() : PC::time_point();
        const int pos = real_ + depth_;   // real_ = m, chain entry s >= 2 sits at position m + s - 2
        const int cin0 = H_ + d_;
        emb_.resize((size_t)H_);
        host_.embed(prev, emb_.data());
        x_.resize((size_t)cin0);
        rmsnorm(emb_.data(), L_[0].ln_in, H_, eps_, x_.data());
        rmsnorm(h2_.data(), ln_hid_, d_, eps_, x_.data() + H_);
        hin_.assign(h2_.begin(), h2_.end());
        for (int l = 0; l < nl_; l++) {
            Layer& Ly = L_[(size_t)l];
            if (l > 0) {
                x_.resize((size_t)d_);
                rmsnorm(hin_.data(), Ly.ln_in, d_, eps_, x_.data());
            }
            quant(x_.data(), Ly.cin, 1, ax_);
            qo_.resize((size_t)Ly.QD); ko_.resize((size_t)Ly.KVD); vo_.resize((size_t)Ly.KVD);
            const Job js[3] = {{&Ly.q, &ax_, qo_.data()}, {&Ly.k, &ax_, ko_.data()}, {&Ly.v, &ax_, vo_.data()}};
            gemm(js, 3, 1);
            rope(Ly, qo_.data(), Ly.NH, pos);
            rope(Ly, ko_.data(), Ly.NKV, pos);
            Ly.ck.insert(Ly.ck.end(), ko_.begin(), ko_.begin() + Ly.KVD);
            Ly.cv.insert(Ly.cv.end(), vo_.begin(), vo_.begin() + Ly.KVD);
            pt(0, t0);
            att_.resize((size_t)Ly.QD);
            attend(Ly, qo_.data(), att_.data(), real_, (int)(Ly.ck.size() / (size_t)Ly.KVD));
            pt(1, t0);
            body(Ly, att_.data(), hin_.data(), 1, h2_);
            pt(2, t0);
            hin_.assign(h2_.begin(), h2_.begin() + d_);
        }
        depth_++;
        const int r = finish_head(p);
        pt(3, t0);
        prof_n_++;
        return r;
    }

    // Tree drafting API (Phase 2B): lightweight L1/L2 tree KV over up to 16 nodes
    struct TreeNode {
        int parent = -1;
        int depth = 0;
        std::vector<float> h2;
        std::vector<std::vector<float>> k, v;   // [nl_][KVD]
    };
    void tree_begin(const std::vector<int>& ctx, bool run_head, int top_k, int* out_ids, float* out_p, float* out_stop_p) {
        prime_first(ctx);
        tree_nodes_.clear();
        TreeNode root;
        root.parent = -1;
        root.depth = 0;
        root.h2 = h2_;
        tree_nodes_.push_back(std::move(root));
        if (run_head) {
            float p0 = 0.f;
            finish_head(&p0);
            top_k_last(top_k, out_ids, out_p);
            if (out_stop_p) *out_stop_p = stop_prob(0);
        }
    }
    int tree_expand(int parent_idx, int tok, int top_k, int* out_ids, float* out_p, float* out_stop_p) {
        const TreeNode& par = tree_nodes_[(size_t)parent_idx];
        const int depth = par.depth;
        const int pos = real_ + depth;
        int anc[16], nanc = 0;
        for (int a = parent_idx; a > 0 && nanc < 16; a = tree_nodes_[(size_t)a].parent) anc[nanc++] = a;
        const int cin0 = H_ + d_;
        emb_.resize((size_t)H_);
        host_.embed(tok, emb_.data());
        x_.resize((size_t)cin0);
        rmsnorm(emb_.data(), L_[0].ln_in, H_, eps_, x_.data());
        rmsnorm(par.h2.data(), ln_hid_, d_, eps_, x_.data() + H_);
        hin_.assign(par.h2.begin(), par.h2.end());
        TreeNode nd;
        nd.parent = parent_idx;
        nd.depth = depth + 1;
        nd.k.resize((size_t)nl_);
        nd.v.resize((size_t)nl_);
        for (int l = 0; l < nl_; l++) {
            Layer& Ly = L_[(size_t)l];
            if (l > 0) {
                x_.resize((size_t)d_);
                rmsnorm(hin_.data(), Ly.ln_in, d_, eps_, x_.data());
            }
            quant(x_.data(), Ly.cin, 1, ax_);
            qo_.resize((size_t)Ly.QD); ko_.resize((size_t)Ly.KVD); vo_.resize((size_t)Ly.KVD);
            const Job js[3] = {{&Ly.q, &ax_, qo_.data()}, {&Ly.k, &ax_, ko_.data()}, {&Ly.v, &ax_, vo_.data()}};
            gemm(js, 3, 1);
            rope(Ly, qo_.data(), Ly.NH, pos);
            rope(Ly, ko_.data(), Ly.NKV, pos);
            nd.k[(size_t)l].assign(ko_.begin(), ko_.begin() + Ly.KVD);
            nd.v[(size_t)l].assign(vo_.begin(), vo_.begin() + Ly.KVD);
            Ly.ck.clear(); Ly.cv.clear();
            for (int i = nanc - 1; i >= 0; i--) {
                const TreeNode& an = tree_nodes_[(size_t)anc[i]];
                Ly.ck.insert(Ly.ck.end(), an.k[(size_t)l].begin(), an.k[(size_t)l].end());
                Ly.cv.insert(Ly.cv.end(), an.v[(size_t)l].begin(), an.v[(size_t)l].end());
            }
            Ly.ck.insert(Ly.ck.end(), nd.k[(size_t)l].begin(), nd.k[(size_t)l].end());
            Ly.cv.insert(Ly.cv.end(), nd.v[(size_t)l].begin(), nd.v[(size_t)l].end());
            att_.resize((size_t)Ly.QD);
            attend(Ly, qo_.data(), att_.data(), real_, nanc + 1);
            body(Ly, att_.data(), hin_.data(), 1, h2_);
            hin_.assign(h2_.begin(), h2_.begin() + d_);
        }
        nd.h2 = h2_;
        const int new_idx = (int)tree_nodes_.size();
        tree_nodes_.push_back(std::move(nd));
        float p0 = 0.f;
        finish_head(&p0);
        top_k_last(top_k, out_ids, out_p);
        if (out_stop_p) *out_stop_p = stop_prob(depth + 1);
        return new_idx;
    }
    int top_k_last(int k, int* ids, float* probs) const {
        k = std::clamp(k, 1, 8);
        int bi[8]; float bv[8];
        for (int i = 0; i < k; i++) { bi[i] = -1; bv[i] = -3e38f; }
        auto offer = [&](float v, int idx) {
            if (v <= bv[k - 1]) return;
            int p = k - 1;
            while (p > 0 && v > bv[p - 1]) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; p--; }
            bv[p] = v; bi[p] = idx;
        };
#ifdef __x86_64__
        if (last_screened_) {
            const int n = (int)screen_cand_.size();
            for (int i = 0; i < n; i++) offer(screen_out_[(size_t)i], screen_cand_[(size_t)i]);
        } else
#endif
        {
            for (int i = 0; i < V_draft_; i++) offer(lg_[(size_t)i], i);
        }
        int cnt = 0;
        for (int i = 0; i < k && bi[i] >= 0; i++) {
            ids[i] = map_target(bi[i]);
            probs[i] = (float)(std::exp((double)bv[i] - (double)last_mx_) / last_z_);
            cnt++;
        }
        return cnt;
    }

private:
    static constexpr int kVocab = 32000, kMaxPos = 40000;
    struct Act {
        int ntile = 0;
        std::vector<int8_t> q;
        std::vector<int32_t> A;
        std::vector<float> ss;
    };
    struct Job { const Mat* m; const Act* a; float* y; };   // y: [E][rpad]
    struct Rope { int hd = 0; std::vector<float> cos, sin; };
    struct Layer {
        int NH = 0, NKV = 0, HD = 0, QD = 0, KVD = 0, I = 0, cin = 0, rope = 0;
        Mat q, k, v, o, gate, up, down;
        const float *ln_in = nullptr, *ln_post = nullptr;
        std::vector<float> K, V, ck, cv;   // real pairs / chain entries, [pos][KVD]
    };
    struct StopHead { int hid = 0, k = 4; std::vector<float> w1, b1, w2; float b2 = 0.f; bool ok = false; };

    static float f16_to_f32_(uint16_t h) {
        const uint32_t s = (uint32_t)(h & 0x8000) << 16;
        uint32_t e = (h >> 10) & 31, m = h & 1023;
        uint32_t o;
        if (e == 0) {
            if (m == 0) o = s;
            else { int sh = 0; while (!(m & 1024)) { m <<= 1; sh++; } m &= 1023; o = s | ((uint32_t)(113 - sh) << 23) | (m << 13); }
        } else if (e == 31) o = s | 0x7f800000u | (m << 13);
        else o = s | ((e + 112) << 23) | (m << 13);
        float f;
        std::memcpy(&f, &o, 4);
        return f;
    }
    bool set_stop_fp16(const uint16_t* p, size_t n, int hid, int k, std::string* err) {
        const size_t in = (size_t)d_ + (size_t)k + 2;
        if (hid <= 0 || k <= 0 || n != (size_t)hid * in + 2 * (size_t)hid + 1) { *err = "stop head size mismatch"; return false; }
        stop_.hid = hid; stop_.k = k;
        stop_.w1.resize((size_t)hid * in); stop_.b1.resize((size_t)hid); stop_.w2.resize((size_t)hid);
        size_t o = 0;
        for (auto& x : stop_.w1) x = f16_to_f32_(p[o++]);
        for (auto& x : stop_.b1) x = f16_to_f32_(p[o++]);
        for (auto& x : stop_.w2) x = f16_to_f32_(p[o++]);
        stop_.b2 = f16_to_f32_(p[o++]);
        stop_.ok = true;
        return true;
    }

    ThreadPool& pool() { return *host_.pool; }
    void quant(const float* x, int n, int E, Act& a) {
        const int nt = n / 128;
        a.ntile = nt;
        a.q.resize((size_t)E * n + 64); a.A.resize((size_t)E * nt); a.ss.resize((size_t)E * nt);
        for (int e = 0; e < E; e++)
            for (int t = 0; t < nt; t++) {
                int8_t* q = &a.q[(size_t)e * n + (size_t)t * 128];
                a.ss[(size_t)e * nt + t] = quantize_activations_i8(x + (size_t)e * n + (size_t)t * 128, 128, 128, q);
                int32_t s = 0;
                for (int c = 0; c < 128; c++) s += q[c];
                a.A[(size_t)e * nt + t] = s;
            }
    }
    void gemm(const Job* js, int nj, int E) {
        tasks_.clear();
        for (int j = 0; j < nj; j++) {
            const int nrb = js[j].m->rpad / 64;
            const int chunk = std::max(1, (int)((192 * 1024) / (32 * (size_t)js[j].m->cols)));
            for (int r = 0; r < nrb; r += chunk) tasks_.push_back({j, r, std::min(nrb, r + chunk)});
        }
        pool().run((int)tasks_.size(), [&](int i) {
            const Task& t = tasks_[(size_t)i];
            const Job& J = js[t.job];
            mat_gemm(*J.m, *J.a, E, J.y, t.r0, t.r1);
        });
        if (check_ > 0) {
            check_--;
            for (int j = 0; j < nj; j++) check_job(js[j]);
        }
    }
    // row blocks [r0, r1) of one weight matrix, either format; yE includes the activation scales
    // Q8 g128 row blocks [r0, r1) (64 rows each): y[e*rpad + r] = sum_t fmaf(float(dot_i8(w[r][t], q[e][t])), gs[r][t] * ss[e][t], acc) in tile order (the int dot is exact
    // in every ISA, so scalar and AVX2 results are bit-identical; the NumPy reference e3v2.matvec_exact reproduces it)
    static int q8_dot128_scalar(const int8_t* w, const int8_t* a) {
        int z = 0;
        for (int i = 0; i < 128; i++) z += (int)w[i] * (int)a[i];
        return z;
    }
#ifdef __x86_64__
    __attribute__((target("avx2"))) static int q8_dot128_avx2(const int8_t* w, const int8_t* a) {
        __m256i acc = _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi16(1);
        for (int i = 0; i < 128; i += 32) {
            const __m256i wv = _mm256_loadu_si256((const __m256i*)(w + i));
            const __m256i av = _mm256_loadu_si256((const __m256i*)(a + i));
            const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(av, wv));   // |w| (u8) x sign(w)*a (s8): pair sums <= 2*127*127 < 2^15
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, one));
        }
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    }
#endif
    void q8_rows(const Mat& M, const Act& a, int E, float* y, int r0, int r1) {
        const int nt = M.cols / 128;
        const int8_t* W = (const int8_t*)M.w;
#ifdef __x86_64__
        const bool avx2 = host_.isa == Isa::Avx2 || host_.isa == Isa::Avx512;
#else
        const bool avx2 = false;
#endif
        for (int r = r0 * 64; r < r1 * 64; r++) {
            const int8_t* wr = W + (size_t)r * (size_t)M.cols;
            const float* gr = M.gs + (size_t)r * (size_t)nt;
            for (int e = 0; e < E; e++) {
                const int8_t* qa = &a.q[(size_t)e * (size_t)M.cols];
                float acc = 0.f;
                for (int t = 0; t < nt; t++) {
#ifdef __x86_64__
                    const int z = avx2 ? q8_dot128_avx2(wr + (size_t)t * 128, qa + (size_t)t * 128) : q8_dot128_scalar(wr + (size_t)t * 128, qa + (size_t)t * 128);
#else
                    const int z = q8_dot128_scalar(wr + (size_t)t * 128, qa + (size_t)t * 128);
#endif
                    acc = std::fmaf((float)z, gr[t] * a.ss[(size_t)e * (size_t)nt + (size_t)t], acc);
                }
                y[(size_t)e * (size_t)M.rpad + (size_t)r] = acc;
            }
        }
    }
    void mat_gemm(const Mat& M, const Act& a, int E, float* y, int r0, int r1) {
        if (M.q8) { q8_rows(M, a, E, y, r0, r1); return; }
        if (M.i3) {
            I3View v;
            v.rows = M.rpad; v.ntile = M.cols / 128; v.w = M.w;
            i3_gemm(host_.isa, v, a.q.data(), (size_t)M.cols, a.A.data(), E, y, (size_t)M.rpad, r0, r1, a.ss.data());
        } else {
            NibView v;
            v.rows = M.rows; v.ntile = M.cols / 128; v.w = M.w; v.gs = M.gs;
            nibble_gemm(host_.isa, v, a.q.data(), (size_t)M.cols, a.A.data(), E, y, (size_t)M.rpad, r0, r1, a.ss.data());
        }
    }
    void check_job(const Job& J) {
        const Mat& M = *J.m;
        if (M.q8) return;   // APEX_EAGLE_CHECK only knows the nibble / i3 formats
        const int nt = M.cols / 128;
        double num = 0, den = 0;
        std::vector<float> dq((size_t)M.cols);
        for (int r = 0; r < std::min(M.rows, 64); r++) {
            double s = 0;
            if (M.i3) {
                I3View v;
                v.rows = M.rpad; v.ntile = nt; v.w = M.w;
                i3_dequant_row(v, r, dq.data());
                for (int c = 0; c < M.cols; c++) s += (double)dq[(size_t)c] * J.a->q[(size_t)c] * J.a->ss[(size_t)(c / 128)];
            }
            else for (int t = 0; t < nt; t++) {
                const uint8_t* w = M.w + ((size_t)(r / 64) * nt + t) * kNibTileBytes + (size_t)(r % 64) * 64;
                const double g = 2.0 * M.gs[((size_t)(r / 64) * nt + t) * 64 + r % 64];
                double z = 0;
                for (int i = 0; i < 64; i++) {
                    z += ((w[i] & 15) - 7.5) * J.a->q[(size_t)t * 128 + i];
                    z += ((w[i] >> 4) - 7.5) * J.a->q[(size_t)t * 128 + 64 + i];
                }
                s += g * z * J.a->ss[(size_t)t];
            }
            num += (s - J.y[r]) * (s - J.y[r]);
            den += s * s;
        }
        std::fprintf(stderr, "EAGLE_CHECK %dx%d rel_err=%.2e\n", M.rows, M.cols, std::sqrt(num / (den + 1e-30)));
    }
    void rope(const Layer& Ly, float* v, int heads, int pos) {
        if (pos >= kMaxPos) fail("eagle: position too large");
        const Rope& R = ropes_[(size_t)Ly.rope];
        const int half = Ly.HD / 2;
        for (int h = 0; h < heads; h++) rope_inplace(v + (size_t)h * Ly.HD, Ly.HD, &R.cos[(size_t)pos * half], &R.sin[(size_t)pos * half]);
    }
    // One layer of K/V (and for need_q the queries + attention + body) of real pairs [j0, j0 + E).  hin_: the E residual inputs (E x d) of this layer.
    // Layer 0 reads [rms(embed(x_{j+1})) | rms(g_j)] (H + d), later layers rms(output of the layer before).
    void pairs(const std::vector<int>& ctx, int j0, int E, bool with_q) {
        const int A = 3 * H_;
        if (j0 == carry_pos_) {   // rebuilt after a rewind: fc(aux_j0) was saved, its aux row no longer exists
            if (E != 1) fail("eagle: a carried pair is built alone");
            g_ = carry_;
            carry_pos_ = -1;
        } else {
            if (j0 < aux_base_ || j0 + E > positions()) fail("eagle: aux row not available");
            const float* aux = aux_.data() + (size_t)(j0 - aux_base_) * A;
            quant(aux, A, E, ax_);
            g_.resize((size_t)E * d_);
            { const Job j{&fc_, &ax_, g_.data()}; gemm(&j, 1, E); }
        }
        G_.insert(G_.end(), g_.begin(), g_.begin() + (size_t)E * d_);
        const int cin0 = H_ + d_;
        x_.resize((size_t)E * cin0);
        emb_.resize((size_t)H_);
        for (int e = 0; e < E; e++) {
            host_.embed(ctx[(size_t)(j0 + e + 1)], emb_.data());
            rmsnorm(emb_.data(), L_[0].ln_in, H_, eps_, &x_[(size_t)e * cin0]);
            rmsnorm(&g_[(size_t)e * d_], ln_hid_, d_, eps_, &x_[(size_t)e * cin0 + H_]);
        }
        hin_.assign(g_.begin(), g_.begin() + (size_t)E * d_);
        for (auto& Ly : L_) { Ly.ck.clear(); Ly.cv.clear(); }   // chain entries of an earlier draft are not part of a real pair
        for (int l = 0; l < nl_; l++) {
            Layer& Ly = L_[(size_t)l];
            const bool last = (l == nl_ - 1);
            if (l > 0) {
                x_.resize((size_t)E * d_);
                for (int e = 0; e < E; e++) rmsnorm(&hin_[(size_t)e * d_], Ly.ln_in, d_, eps_, &x_[(size_t)e * d_]);
            }
            quant(x_.data(), Ly.cin, E, ax_);
            const bool need_q = !last || with_q;
            ko_.resize((size_t)E * Ly.KVD); vo_.resize((size_t)E * Ly.KVD);
            qo_.resize((size_t)(need_q ? E : 1) * Ly.QD);
            Job js[3] = {{&Ly.k, &ax_, ko_.data()}, {&Ly.v, &ax_, vo_.data()}, {&Ly.q, &ax_, qo_.data()}};
            gemm(js, need_q ? 3 : 2, E);   // last layer with_q: the query of the LAST pair is used (rc3b merge: E >= 1)
            for (int e = 0; e < E; e++) rope(Ly, &ko_[(size_t)e * Ly.KVD], Ly.NKV, j0 + e);
            Ly.K.insert(Ly.K.end(), ko_.begin(), ko_.end());
            Ly.V.insert(Ly.V.end(), vo_.begin(), vo_.end());
            if (l == nl_ - 1) real_ = j0 + E;
            if (!last) {
                att_.resize((size_t)E * Ly.QD);
                for (int e = 0; e < E; e++) {
                    float* qe = &qo_[(size_t)e * Ly.QD];
                    rope(Ly, qe, Ly.NH, j0 + e);
                    attend(Ly, qe, &att_[(size_t)e * Ly.QD], j0 + e + 1, 0);   // causal: pair e sees the pairs up to itself
                }
                body(Ly, att_.data(), hin_.data(), E, nxt_);
                hin_.assign(nxt_.begin(), nxt_.begin() + (size_t)E * d_);
            } else if (with_q) {
                float* ql = qo_.data() + (size_t)(E - 1) * Ly.QD;
                rope(Ly, ql, Ly.NH, j0 + E - 1);
                att_.resize((size_t)Ly.QD);
                attend(Ly, ql, att_.data(), real_, 0);
                body(Ly, att_.data(), &hin_[(size_t)(E - 1) * d_], 1, h2_);
            }
        }
    }
    void drop_aux() {
        const int used = real_ - aux_base_;
        if (used >= 64 || (used > 0 && used * (size_t)3 * H_ == aux_.size())) {
            aux_.erase(aux_.begin(), aux_.begin() + (size_t)used * 3 * H_);
            aux_base_ = real_;
        }
    }
#ifdef LB_EAGLE_X86
    static bool has_avx2() { static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); return ok; }
    static float dot128(const float* a, const float* b) { if (has_avx2()) return dot128_avx2(a, b); float s = 0; for (int i = 0; i < 128; i++) s += a[i] * b[i]; return s; }
    static void axpy128(float* y, float w, const float* x) { if (has_avx2()) { axpy128_avx2(y, w, x); return; } for (int i = 0; i < 128; i++) y[i] += w * x[i]; }
    __attribute__((target("avx2,fma"))) static float dot128_avx2(const float* a, const float* b) {
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 32) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
        }
        const __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
        return _mm_cvtss_f32(r);
    }
    __attribute__((target("avx2,fma"))) static void axpy128_avx2(float* y, float w, const float* x) {
        const __m256 ww = _mm256_set1_ps(w);
        for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(ww, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    // Cephes expf (same polynomial as ops.cpp exp256)
    __attribute__((target("avx2,fma"))) static inline __m256 exp256_(__m256 x) {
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
    // sum of exp(l - m) over the entries with l - m > -18 (the same cut-off as the dense head's softmax)
    __attribute__((target("avx2,fma"))) static float expsum_avx2(const float* lg, int i0, int i1, float m) {
        const __m256 vm = _mm256_set1_ps(m), cut = _mm256_set1_ps(-18.f);
        __m256 acc = _mm256_setzero_ps();
        int i = i0;
        for (; i + 8 <= i1; i += 8) {
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(lg + i), vm);
            const __m256 e = exp256_(d);
            acc = _mm256_add_ps(acc, _mm256_and_ps(e, _mm256_cmp_ps(d, cut, _CMP_GT_OQ)));
        }
        __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
        float s = _mm_cvtss_f32(r);
        for (; i < i1; i++) { const float d = lg[i] - m; if (d > -18.f) s += std::exp(d); }
        return s;
    }
#else
    static float dot128(const float* a, const float* b) { float s = 0; for (int i = 0; i < 128; i++) s += a[i] * b[i]; return s; }
    static void axpy128(float* y, float w, const float* x) { for (int i = 0; i < 128; i++) y[i] += w * x[i]; }
    static float expsum_avx2(const float* lg, int i0, int i1, float m) { float s = 0; for (int i = i0; i < i1; i++) { const float d = lg[i] - m; if (d > -18.f) s += std::exp(d); } return s; }
#endif
    // causal attention of query q over the first mr real entries of the layer + mc chain entries
    void attend(Layer& Ly, const float* q, float* out, int mr, int mc) {
        const int n = mr + mc;
        const int NH = Ly.NH, HD = Ly.HD, KVD = Ly.KVD;
        const int gpk = NH / Ly.NKV;
        const float* Kr = Ly.K.data(); const float* Vr = Ly.V.data();
        const float* Kc = Ly.ck.data(); const float* Vc = Ly.cv.data();
        if (gqa_ && gpk >= 4 && (gpk % 4) == 0) {   // rc3b: 4 query heads of one kv head per task, every K / V row read once for the 4 (same per-head arithmetic and order)
            constexpr int G = 4;
            pool().run(NH / G, [&](int task) {
                static thread_local std::vector<float> scb;
                scb.resize((size_t)G * n);
                const int h0 = task * G, kh = h0 / gpk;
                const float scale = 1.f / std::sqrt((float)HD);
                float mx[G];
                for (int g = 0; g < G; g++) mx[g] = -1e30f;
                for (int j = 0; j < n; j++) {
                    const float* k = j < mr ? &Kr[(size_t)j * KVD + (size_t)kh * HD] : &Kc[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                    for (int g = 0; g < G; g++) {
                        const float s = dot_hd(q + (size_t)(h0 + g) * HD, k, HD) * scale;
                        scb[(size_t)g * n + j] = s;
                        mx[g] = std::max(mx[g], s);
                    }
                }
                float iz[G];
                for (int g = 0; g < G; g++) {
                    float* sc = &scb[(size_t)g * n];
                    double z = 0;
                    for (int j = 0; j < n; j++) {
                        const float d = sc[(size_t)j] - mx[g];
                        if (d < -14.f) { sc[(size_t)j] = 0; continue; }
                        sc[(size_t)j] = std::exp(d);
                        z += sc[(size_t)j];
                    }
                    iz[g] = (float)(1.0 / z);
                    float* o = out + (size_t)(h0 + g) * HD;
                    std::fill(o, o + HD, 0.f);
                }
                for (int j = 0; j < n; j++) {
                    const float* v = j < mr ? &Vr[(size_t)j * KVD + (size_t)kh * HD] : &Vc[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                    for (int g = 0; g < G; g++) {
                        const float w = scb[(size_t)g * n + j];
                        if (w == 0) continue;
                        axpy_hd(out + (size_t)(h0 + g) * HD, w * iz[g], v, HD);
                    }
                }
            });
            return;
        }
        pool().run(NH, [&](int h) {
            static thread_local std::vector<float> sc;
            sc.resize((size_t)n);
            const int kh = h / gpk;
            const float* qh = q + (size_t)h * HD;
            const float scale = 1.f / std::sqrt((float)HD);
            float mx = -1e30f;
            for (int j = 0; j < n; j++) {
                const float* k = j < mr ? &Kr[(size_t)j * KVD + (size_t)kh * HD] : &Kc[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                sc[(size_t)j] = dot_hd(qh, k, HD) * scale;
                mx = std::max(mx, sc[(size_t)j]);
            }
            float* o = out + (size_t)h * HD;
            std::fill(o, o + HD, 0.f);
            double z = 0;
            for (int j = 0; j < n; j++) {
                const float d = sc[(size_t)j] - mx;
                if (d < -14.f) { sc[(size_t)j] = 0; continue; }
                sc[(size_t)j] = std::exp(d);
                z += sc[(size_t)j];
            }
            const float iz = (float)(1.0 / z);
            for (int j = 0; j < n; j++) {
                if (sc[(size_t)j] == 0) continue;
                const float* v = j < mr ? &Vr[(size_t)j * KVD + (size_t)kh * HD] : &Vc[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                axpy_hd(o, sc[(size_t)j] * iz, v, HD);
            }
        });
    }
    static float dot_hd(const float* a, const float* b, int hd) {
        if (hd == 128) return dot128(a, b);
        float s = 0;
        for (int i = 0; i < hd; i++) s += a[i] * b[i];
        return s;
    }
    static void axpy_hd(float* y, float w, const float* x, int hd) {
        if (hd == 128) { axpy128(y, w, x); return; }
        for (int i = 0; i < hd; i++) y[i] += w * x[i];
    }
    // o_proj, residual, MLP of E tokens -> out (E x d) = h2 (E == 1: the same operations, in the same order, as the former single-token finish_body)
    void body(Layer& Ly, const float* att, const float* hin, int E, std::vector<float>& out) {
        quant(att, Ly.QD, E, ax_);
        h1_.resize((size_t)E * Ly.o.rpad);
        { const Job j{&Ly.o, &ax_, h1_.data()}; gemm(&j, 1, E); }
        const int ro = Ly.o.rpad;
        mi_.resize((size_t)E * d_);
        for (int e = 0; e < E; e++) {
            float* h1 = &h1_[(size_t)e * ro];
            for (int i = 0; i < d_; i++) h1[(size_t)i] += hin[(size_t)e * d_ + i];
            rmsnorm(h1, Ly.ln_post, d_, eps_, &mi_[(size_t)e * d_]);
        }
        quant(mi_.data(), d_, E, ax_);
        const int rg = Ly.gate.rpad;
        gu_.resize((size_t)E * 2 * rg);   // gate: [E][rg], up: [E][rg]
        { const Job js[2] = {{&Ly.gate, &ax_, gu_.data()}, {&Ly.up, &ax_, gu_.data() + (size_t)E * rg}}; gemm(js, 2, E); }
        act_.resize((size_t)E * Ly.I);
        for (int e = 0; e < E; e++) silu_mul(&gu_[(size_t)e * rg], &gu_[(size_t)E * rg + (size_t)e * rg], Ly.I, &act_[(size_t)e * Ly.I]);
        quant(act_.data(), Ly.I, E, ax_);
        const int rd = Ly.down.rpad;
        dn_.resize((size_t)E * rd);
        { const Job j{&Ly.down, &ax_, dn_.data()}; gemm(&j, 1, E); }
        out.resize((size_t)E * d_);
        for (int e = 0; e < E; e++)
            for (int i = 0; i < d_; i++) out[(size_t)e * d_ + i] = dn_[(size_t)e * rd + i] + h1_[(size_t)e * ro + i];
    }
    struct ScanRes { float best = -3e38f, sec = -3e38f, m = -3e38f, z = 0.f; int bi = -1, si = -1; };
    static void scan_slice(const float* lg, int i0, int i1, ScanRes& r) {
        float b = -3e38f, s = -3e38f;
        int bi = -1, si = -1;
        for (int i = i0; i < i1; i++) {
            const float v = lg[i];
            if (v > b) { s = b; si = bi; b = v; bi = i; }
            else if (v > s) { s = v; si = i; }
        }
        r.best = b; r.sec = s; r.bi = bi; r.si = si; r.m = b;
        r.z = bi >= 0 ? expsum_avx2_or_scalar(lg, i0, i1, b) : 0.f;
    }
    static float expsum_avx2_or_scalar(const float* lg, int i0, int i1, float m) {
#ifdef LB_EAGLE_X86
        if (has_avx2()) return expsum_avx2(lg, i0, i1, m);
#endif
        float s = 0;
        for (int i = i0; i < i1; i++) { const float d = lg[i] - m; if (d > -18.f) s += std::exp(d); }
        return s;
    }
    // head product of the current head input (ax_) fused with the top-1 / top-2 / softmax scan of the logits (v2 files; big vocabularies)
    int head_fast(float* p) {
        const Act* a = &ax_;
        if (head_kind_ == 1) {   // low rank: a = A mi (r floats), quantised again, then logits = B a
            lra_.resize((size_t)lm_a_.rpad);
            { const Job j{&lm_a_, &ax_, lra_.data()}; gemm(&j, 1, 1); }
            quant(lra_.data(), head_rank_, 1, ax2_);
            a = &ax2_;
        }
        const Mat& M = lm_;
        lg_.resize((size_t)M.rpad);
        const int nrb = M.rpad / 64;
        const int chunk = std::max(1, (int)((192 * 1024) / (32 * (size_t)M.cols)));
        const int nt = (nrb + chunk - 1) / chunk;
        scan_.assign((size_t)nt, ScanRes());
        const int V = V_draft_;
        pool().run(nt, [&](int i) {
            const int r0 = i * chunk, r1 = std::min(nrb, r0 + chunk);
            mat_gemm(M, *a, 1, lg_.data(), r0, r1);
            const int i0 = r0 * 64, i1 = std::min(r1 * 64, V);
            if (i1 > i0) scan_slice(lg_.data(), i0, i1, scan_[(size_t)i]);
        });
        // merge: candidates = best / second of every slice; ties -> lower index
        int bi = -1, si = -1;
        float b = -3e38f, s = -3e38f;
        auto better = [](float v, int i, float w, int j) { return v > w || (v == w && i < j); };
        auto offer = [&](float v, int i) {
            if (i < 0) return;
            if (bi < 0 || better(v, i, b, bi)) { s = b; si = bi; b = v; bi = i; }
            else if (si < 0 || better(v, i, s, si)) { s = v; si = i; }
        };
        for (const ScanRes& r : scan_) { offer(r.best, r.bi); offer(r.sec, r.si); }
        double z = 0;
        for (const ScanRes& r : scan_) if (r.bi >= 0) z += (double)r.z * (r.m == b ? 1.0 : std::exp((double)r.m - (double)b));
        last_full_ = true;
        last_screened_ = false;
        last_mx_ = b;
        last_z_ = z;
        last_p_ = (float)(1.0 / z);
        last_margin_ = si >= 0 ? b - s : 0.f;
        if (p) *p = last_p_;
        sec_tok_ = si >= 0 ? map_target(si) : -1;
        sec_p_ = si >= 0 ? (float)(std::exp((double)s - (double)b) / z) : 0.f;
        return map_target(bi);
    }
    int finish_head(float* p) {
        mi_.resize((size_t)d_);
        rmsnorm(h2_.data(), ln_out_, d_, eps_, mi_.data());
        quant(mi_.data(), d_, 1, ax_);
#ifdef __x86_64__
        if (screen_n_ > 0) {
            const int best = screened_head(p);
            return map_target(best);
        }
#endif
        if (fast_head_) return head_fast(p);
        lg_.resize(V_draft_);
        last_full_ = true;
        { const Job j{&lm_, &ax_, lg_.data()}; gemm(&j, 1, 1); }
        int best = 0;
        for (int i = 1; i < V_draft_; i++) if (lg_[(size_t)i] > lg_[(size_t)best]) best = i;
        int sec = best == 0 ? 1 : 0;
        for (int i = 0; i < V_draft_; i++) if (i != best && lg_[(size_t)i] > lg_[(size_t)sec]) sec = i;
        double z = 0;
        const float mx = lg_[(size_t)best];
        for (int i = 0; i < V_draft_; i++) { const float d = lg_[(size_t)i] - mx; if (d > -18.f) z += std::exp(d); }
        last_screened_ = false;
        last_mx_ = mx;
        last_z_ = z;
        if (p) *p = (float)(1.0 / z);
        last_p_ = (float)(1.0 / z);
        last_margin_ = mx - lg_[(size_t)sec];
        sec_tok_ = map_target(sec);
        sec_p_ = (float)(std::exp((double)lg_[(size_t)sec] - mx) / z);
        return map_target(best);
    }

#ifdef __x86_64__
    // mi_ = f32 head input, ax_ = its int8 form. Top-1 / second / softmax over the reranked rows only (their scores = the full int4 head, bit for bit)
    int screened_head(float* p) {
        screen_.screen(pool(), mi_.data());
        screen_cand_ = screen_.select(screen_n_, V_draft_);
        const std::vector<int>& c = screen_cand_;
        const int n = (int)c.size();
        screen_out_.resize((size_t)n + 8);
        float* o = screen_out_.data();
        screen_.rerank(pool(), c.data(), n, ax_.q.data(), ax_.A.data(), ax_.ss.data(), o);
        int bi = 0;
        for (int i = 1; i < n; i++) if (o[i] > o[bi]) bi = i;
        int si = bi == 0 ? std::min(1, n - 1) : 0;
        for (int i = 0; i < n; i++) if (i != bi && o[i] > o[si]) si = i;
        double z = 0;
        const float mx = o[bi];
        for (int i = 0; i < n; i++) { const float d = o[i] - mx; if (d > -18.f) z += std::exp(d); }
        last_screened_ = true;
        last_mx_ = mx;
        last_z_ = z;
        if (p) *p = (float)(1.0 / z);
        last_p_ = (float)(1.0 / z);
        last_margin_ = o[bi] - o[si];
        sec_tok_ = map_target(c[(size_t)si]);
        sec_p_ = (float)(std::exp((double)o[si] - mx) / z);
        last_full_ = true;
        return c[(size_t)bi];
    }
    DraftScreen screen_;
    int screen_n_ = 0;
    std::vector<int> screen_cand_;
    std::vector<float> screen_out_;
#endif
    bool last_screened_ = false;
    float last_mx_ = 0.f;
    double last_z_ = 1.0;
    std::vector<TreeNode> tree_nodes_;
    struct Task { int job, r0, r1; };
    struct Saved {
        int real = 0, aux_base = 0, carry_pos = -1;
        std::vector<float> aux, G, carry;
        std::vector<std::vector<float>> K, V;
        std::vector<int> hist;
    };
    Saved other_;
    std::vector<float> G_, carry_;
    std::map<int, int> d2t_inv_;
    std::vector<int> hist_;
    int carry_pos_ = -1, slot_ = 0;
    uint8_t* alloc_store(size_t bytes) {
        free_store();
        store_bytes_ = bytes;
#ifdef __linux__
        const size_t align = 2ull << 20;
        const size_t map_sz = ((bytes + 64 + align - 1) / align) * align;
        void* p = mmap(nullptr, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            madvise(p, map_sz, MADV_HUGEPAGE);
            mmap_ptr_ = p;
            mmap_sz_ = map_sz;
            return (uint8_t*)p;
        }
#endif
        store_.resize(bytes + 64);
        return (uint8_t*)(((uintptr_t)store_.data() + 63) & ~(uintptr_t)63);
    }
    void free_store() {
#ifdef __linux__
        if (mmap_ptr_) { munmap(mmap_ptr_, mmap_sz_); mmap_ptr_ = nullptr; mmap_sz_ = 0; }
#endif
        store_.clear();
    }
    void* mmap_ptr_ = nullptr;
    size_t mmap_sz_ = 0, store_bytes_ = 0;
    EagleHost host_;
    bool is_e3l3_ = false, is_v2_ = false, fast_head_ = false;
    int hdr_u32_ = 0, nl_ = 1, d_ = 0, head_kind_ = 0, head_rank_ = 0, stop_hid_ = 0, stop_k_ = 0;
    float eps_ = 1e-6f, rope_theta_ = 1e6f;
    int V_draft_ = kVocab;
    std::vector<int> aux_layers_;
    int H_ = 0, real_ = 0, aux_base_ = 0, depth_ = 0, check_ = 0;
    std::vector<uint8_t> store_;
    Mat fc_, lm_, lm_a_;
    std::vector<Layer> L_;
    std::vector<Rope> ropes_;
    std::map<std::string, const Mat*> mats_by_name_;
    const float *ln_hid_ = nullptr, *ln_out_ = nullptr;
    const int32_t* d2t_ = nullptr;
    const uint32_t* d2t_u32_ = nullptr;
    std::vector<float> aux_, g_, x_, emb_, qo_, ko_, vo_, att_, h1_, h2_, mi_, gu_, act_, lg_, hin_, nxt_, dn_, lra_;
    std::vector<Task> tasks_;
    std::vector<ScanRes> scan_;
    Act ax_, ax2_;
    StopHead stop_;
    mutable std::vector<float> stop_f_;
    // rc3b
    bool gqa_ = false, last_full_ = true;
    float sec_p_ = 0.f, last_p_ = 0.f, last_margin_ = 0.f;
    int sec_tok_ = -1;
};

// Router / gate: online acceptance per (depth class, confidence bucket), draft-step cost relative to a T = 1 target pass, and the switch-off logic.
struct EagleGate {
    static constexpr int kB = 6;
    double a[2][kB], w[2][kB], mean_a[2] = {0.65, 0.7};
    double d = 0.08;            // one draft step / one T=1 verify pass
    double base_ms = 0;         // T=1 verify pass in ms (measured through the cost table)
    double gain_ema = 1.12;     // realised tokens per cost unit of the passes that used the drafter
    int off_for = 0, off_len = 16, since_on = 0, off_max = 128, off_min = 16;
    EagleGate() {
        static const double pr[kB] = {0.15, 0.32, 0.50, 0.68, 0.82, 0.93};
        for (int c = 0; c < 2; c++) for (int b = 0; b < kB; b++) { a[c][b] = pr[b]; w[c][b] = 6.0; }
    }
    static int bucket(float p) { return p < 0.3f ? 0 : p < 0.5f ? 1 : p < 0.7f ? 2 : p < 0.85f ? 3 : p < 0.95f ? 4 : 5; }
    void learn(int cls, int b, bool hit) {
        w[cls][b] = std::min(w[cls][b] + 1.0, 40.0);
        a[cls][b] += ((hit ? 1.0 : 0.0) - a[cls][b]) / w[cls][b];
        mean_a[cls] += 0.04 * ((hit ? 1.0 : 0.0) - mean_a[cls]);
    }
    // a drafted pass finished: realised gain; when the drafter loses against the plain pass, switch it off (back-off doubles) and probe again later
    void account(double gain, bool allow_off) {
        gain_ema += 0.12 * (gain - gain_ema);
        since_on++;
        if (allow_off && since_on >= 6 && gain_ema < 1.0) {
            off_for = off_len;
            off_len = std::min(off_len * 2, off_max);
            since_on = 0;
            gain_ema = 1.04;
        } else if (gain_ema > 1.12) off_len = off_min;
    }
};

}  // namespace lb
