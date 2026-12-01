// EAGLE-3 drafter for --apex / --apex-exact. A published 1-layer EAGLE-3 head for Qwen3-30B-A3B, converted with plain int4 rounding (no training,
// no calibration; scripts/eagle_convert.py). Drafted tokens are only proposals: every emitted token still comes from the target's verify pass.
//   --apex-eagle FILE  (= LB_APEX_EAGLE / VELTRA_APEX_EAGLE)  the converted head; only used with plain greedy lookup chains
//   LB_APEX_EAGLE_KMAX=k (default 6), LB_APEX_EAGLE_FIXED=k (testing: always draft k, no gate), LB_APEX_EAGLE_GATE=0 (never switch off)
//   LB_APEX_EAGLE_CHECK=1: compare every int4 matrix product of the first calls against a float dequantised reference (stderr)
//   LB_EAGLE_SCREEN=N: draft output layer = 1-bit screen of all rows + exact int4 rerank of the top N (x86 with AVX2; otherwise the full head)
//   LB_RC3_GQA=1: grouped-query draft attention (one K/V read per group); proposals only
// Draft state: pair j = (embed(x_{j+1}), fc(aux_j)) predicts x_{j+2}; aux_j = residual stream of the target after layers 2, 24, 45 at position j.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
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
#include "transformer.h"

namespace lb {

class EagleDrafter {
public:
    static constexpr int NH = 32, NKV = 4, HD = 128, QD = NH * HD, KVD = NKV * HD, kBatch = 8;

    struct Mat {
        int rows = 0, rpad = 0, cols = 0;
        const uint8_t* w = nullptr;
        const float* gs = nullptr;
        bool i3 = false;   // INT3 g128 (.i3 stream, engine/i3_gemv.h) instead of nibble-INT4; changes proposals only
    };

    bool load(const std::string& path, Transformer* tr, std::string* err) {
        m_ = tr;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { *err = "cannot open " + path; return false; }
        char magic[4];
        uint32_t n = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "EGL1", 4) || std::fread(&n, 4, 1, f) != 1 || n > 256) { std::fclose(f); *err = "not an EGL1 file"; return false; }
        struct Ent { char name[64]; uint32_t type, rows, cols, pad; uint64_t off, bytes; };
        std::vector<Ent> es(n);
        if (std::fread(es.data(), sizeof(Ent), n, f) != n) { std::fclose(f); *err = "short header"; return false; }
        uint64_t end = 0;
        for (auto& e : es) end = std::max(end, e.off + e.bytes);
        if (end > (1ull << 30)) { std::fclose(f); *err = "file too large"; return false; }
        store_.resize((size_t)end + 64);
        uint8_t* base = (uint8_t*)(((uintptr_t)store_.data() + 63) & ~(uintptr_t)63);
        std::fseek(f, 0, SEEK_SET);
        if (std::fread(base, 1, (size_t)end, f) != end) { std::fclose(f); *err = "short file"; return false; }
        std::fclose(f);
        std::map<std::string, const Ent*> by;
        for (auto& e : es) by[std::string(e.name, strnlen(e.name, 64))] = &e;
        bool ok = true;
        auto mat = [&](const char* name, int rows, int cols) {
            Mat m;
            if (auto w3 = by.find(std::string(name) + ".i3"); w3 != by.end()) {
                m.rows = rows; m.rpad = (rows + 63) / 64 * 64; m.cols = cols; m.i3 = true;
                if ((int)w3->second->rows != rows || (int)w3->second->cols != cols || cols % 256 || w3->second->bytes != i3_bytes(m.rpad, cols)) { ok = false; *err = std::string("wrong shape: ") + name; return m; }
                m.w = base + w3->second->off;
                return m;
            }
            auto w = by.find(std::string(name) + ".n4"), g = by.find(std::string(name) + ".gs");
            if (w == by.end() || g == by.end() || (int)w->second->rows != rows || (int)w->second->cols != cols) { ok = false; *err = std::string("missing / wrong shape: ") + name; return m; }
            m.rows = rows; m.rpad = (rows + 63) / 64 * 64; m.cols = cols;
            m.w = base + w->second->off; m.gs = (const float*)(base + g->second->off);
            return m;
        };
        auto vec = [&](const char* name, size_t cnt) -> const void* {
            auto it = by.find(name);
            if (it == by.end() || it->second->bytes != cnt * 4) { ok = false; *err = std::string("missing / wrong size: ") + name; return nullptr; }
            return base + it->second->off;
        };
        H_ = tr->hidden_size();
        if (H_ != 2048) { *err = "hidden size is not 2048"; return false; }
        fc_ = mat("fc", H_, 3 * H_);
        q_ = mat("q", QD, 2 * H_); k_ = mat("k", KVD, 2 * H_); v_ = mat("v", KVD, 2 * H_);
        o_ = mat("o", H_, QD);
        gate_ = mat("gate", 6 * H_, H_); up_ = mat("up", 6 * H_, H_); down_ = mat("down", H_, 6 * H_);
        lm_ = mat("lm_head", kVocab, H_);
        ln_in_ = (const float*)vec("input_layernorm", H_); ln_hid_ = (const float*)vec("hidden_norm", H_);
        ln_post_ = (const float*)vec("post_attention_layernorm", H_); ln_out_ = (const float*)vec("norm", H_);
        d2t_ = (const int32_t*)vec("d2t", kVocab);
        if (!ok) return false;
        d2t_inv_.clear();
        for (int i = 0; i < kVocab; i++) d2t_inv_[i + d2t_[i]] = i;
        cos_.resize((size_t)kMaxPos * 64); sin_.resize((size_t)kMaxPos * 64);
        for (int i = 0; i < 64; i++) {
            const double inv = 1.0 / std::pow(1e6, (double)(2 * i) / HD);
            for (int p = 0; p < kMaxPos; p++) { cos_[(size_t)p * 64 + i] = (float)std::cos(p * inv); sin_[(size_t)p * 64 + i] = (float)std::sin(p * inv); }
        }
        check_ = lb::env_get("APEX_EAGLE_CHECK") && std::atoi(lb::env_get("APEX_EAGLE_CHECK")) != 0 ? 40 : 0;
        auto envi = [](const char* n, int d) { const char* e = lb::env_get(n); return e ? std::atoi(e) : d; };
        gqa_ = envi("RC3_GQA", 0) != 0;
#ifdef __x86_64__
        screen_n_ = envi("EAGLE_SCREEN", 0);   // > 0: draft lm_head = 1-bit screen of all rows + exact int4 rerank of the top N (proposals only)
        if (screen_n_ > 0) {   // needs AVX2 (runtime check through the engine ISA) and the int4 head; otherwise the full draft head is used
            if (lm_.i3 || tr->isa() == Isa::Scalar || !screen_.build(lm_.w, lm_.gs, lm_.rpad, lm_.cols)) {
                std::fprintf(stderr, "[eagle] screened draft head not available on this CPU (needs AVX2): using the full draft head\n");
                screen_n_ = 0;
            } else {
                std::fprintf(stderr, "[eagle] screened draft head: top %d of %d rows, screen %.2f MB\n", screen_n_, lm_.rows, screen_.bytes() / 1e6);
            }
        }
#endif
        return true;
    }
    bool in_vocab(int target_id) const { return d2t_inv_.count(target_id) != 0; }
    int second_tok() const { return sec_tok_; }
    float second_p() const { return sec_p_; }
    bool last_full() const { return last_full_; }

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
        aux_.swap(other_.aux); K_.swap(other_.K); V_.swap(other_.V); G_.swap(other_.G); carry_.swap(other_.carry); hist_.swap(other_.hist);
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
        const size_t A = (size_t)3 * H_;
        if (reuse == 0) {
            real_ = 0; aux_base_ = 0; carry_pos_ = -1; aux_.clear();
        } else if (real_ >= reuse) {
            carry_.assign(G_.begin() + (size_t)(reuse - 1) * H_, G_.begin() + (size_t)reuse * H_);
            carry_pos_ = reuse - 1;
            real_ = reuse - 1;
            aux_.clear(); aux_base_ = reuse;
        } else {
            aux_.resize((size_t)(reuse - aux_base_) * A);   // pairs [real_, reuse) are still pending: keep their rows
        }
        K_.resize((size_t)real_ * KVD); V_.resize((size_t)real_ * KVD); G_.resize((size_t)real_ * H_);
        ck_.clear(); cv_.clear(); depth_ = 0;
        hist_.clear();
    }
    int pending_pairs() const { return positions() - real_; }
    void set_history(const std::vector<int>& ctx) { hist_ = ctx; }
    // residual rows (3 * H floats each) of the next `count` committed target positions
    void push_aux(const float* rows, int count) { aux_.insert(aux_.end(), rows, rows + (size_t)count * 3 * H_); }
    int positions() const { return aux_base_ + (int)(aux_.size() / ((size_t)3 * H_)); }

    // K/V of all real pairs j < upto (no drafts); batched
    void catch_up(const std::vector<int>& ctx, int upto) {
        while (real_ < upto) {
            const int E = real_ == carry_pos_ ? 1 : std::min(kBatch, upto - real_);
            pairs(ctx, real_, E, false);
        }
        drop_aux();
    }
    // first draft: the newest token is ctx.back() = x_m, the target has processed positions 0..m-1. Returns the target id, *p = its softmax probability in the draft vocabulary.
    int first(const std::vector<int>& ctx, float* p) {
        const int m = (int)ctx.size() - 1;
        if (positions() != m || m < 1) fail("eagle: aux rows out of sync (" + std::to_string(positions()) + " vs " + std::to_string(m) + ")");
        if (real_ > m - 1) fail("eagle: draft state ahead of the target");
        catch_up(ctx, m - 1);
        pairs(ctx, m - 1, 1, true);
        drop_aux();
        ck_.clear(); cv_.clear(); depth_ = 0;
        return finish(att_.data(), g_.data(), p);
    }
    // next draft after `prev` (the draft returned by the last first()/next()); m = index of x_m of the current chain
    int next(int prev, float* p) {
        const int pos = real_ + depth_;   // real_ = m, chain entry s >= 2 sits at position m + s - 2
        emb_.resize(H_);
        m_->embed_row(prev, emb_.data());
        x_.resize((size_t)2 * H_);
        rmsnorm(emb_.data(), ln_in_, H_, 1e-6f, x_.data());
        rmsnorm(h2_.data(), ln_hid_, H_, 1e-6f, x_.data() + H_);
        quant(x_.data(), 2 * H_, 1, ax_);
        qo_.resize(QD); ko_.resize(KVD); vo_.resize(KVD);
        const Job js[3] = {{&q_, &ax_, qo_.data()}, {&k_, &ax_, ko_.data()}, {&v_, &ax_, vo_.data()}};
        gemm(js, 3, 1);
        rope(qo_.data(), NH, pos);
        rope(ko_.data(), NKV, pos);
        ck_.insert(ck_.end(), ko_.begin(), ko_.end());
        cv_.insert(cv_.end(), vo_.begin(), vo_.end());
        depth_++;
        att_.resize(QD);
        attend(qo_.data(), att_.data());
        std::vector<float> hin = h2_;
        return finish(att_.data(), hin.data(), p);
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
        m_->pool().run((int)tasks_.size(), [&](int i) {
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
    void mat_gemm(const Mat& M, const Act& a, int E, float* y, int r0, int r1) {
        if (M.i3) {
            I3View v;
            v.rows = M.rpad; v.ntile = M.cols / 128; v.w = M.w;
            i3_gemm(m_->isa(), v, a.q.data(), (size_t)M.cols, a.A.data(), E, y, (size_t)M.rpad, r0, r1, a.ss.data());
        } else {
            NibView v;
            v.rows = M.rows; v.ntile = M.cols / 128; v.w = M.w; v.gs = M.gs;
            nibble_gemm(m_->isa(), v, a.q.data(), (size_t)M.cols, a.A.data(), E, y, (size_t)M.rpad, r0, r1, a.ss.data());
        }
    }
    void check_job(const Job& J) {
        const Mat& M = *J.m;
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
    void rope(float* v, int heads, int pos) {
        if (pos >= kMaxPos) fail("eagle: position too large");
        for (int h = 0; h < heads; h++) rope_inplace(v + (size_t)h * HD, HD, &cos_[(size_t)pos * 64], &sin_[(size_t)pos * 64]);
    }
    // K/V (and for with_q the query + attention) of real pairs [j0, j0 + E)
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
            g_.resize((size_t)E * H_);
            { const Job j{&fc_, &ax_, g_.data()}; gemm(&j, 1, E); }
        }
        G_.insert(G_.end(), g_.begin(), g_.begin() + (size_t)E * H_);
        x_.resize((size_t)E * 2 * H_);
        emb_.resize(H_);
        for (int e = 0; e < E; e++) {
            m_->embed_row(ctx[(size_t)(j0 + e + 1)], emb_.data());
            rmsnorm(emb_.data(), ln_in_, H_, 1e-6f, &x_[(size_t)e * 2 * H_]);
            rmsnorm(&g_[(size_t)e * H_], ln_hid_, H_, 1e-6f, &x_[(size_t)e * 2 * H_ + H_]);
        }
        quant(x_.data(), 2 * H_, E, ax_);
        ko_.resize((size_t)E * KVD); vo_.resize((size_t)E * KVD);
        qo_.resize((size_t)(with_q ? E : 1) * QD);
        Job js[3] = {{&k_, &ax_, ko_.data()}, {&v_, &ax_, vo_.data()}, {&q_, &ax_, qo_.data()}};
        gemm(js, with_q ? 3 : 2, E);   // with_q: the query of the LAST pair is used (rc3b merge: E >= 1)
        for (int e = 0; e < E; e++) rope(&ko_[(size_t)e * KVD], NKV, j0 + e);
        K_.insert(K_.end(), ko_.begin(), ko_.end());
        V_.insert(V_.end(), vo_.begin(), vo_.end());
        real_ = j0 + E;
        if (with_q) {
            float* ql = qo_.data() + (size_t)(E - 1) * QD;
            rope(ql, NH, j0 + E - 1);
            ck_.clear(); cv_.clear();
            att_.resize(QD);
            attend(ql, att_.data());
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
    static float dot128(const float* a, const float* b) { if (has_avx2()) return dot128_avx2(a, b); float s = 0; for (int i = 0; i < HD; i++) s += a[i] * b[i]; return s; }
    static void axpy128(float* y, float w, const float* x) { if (has_avx2()) { axpy128_avx2(y, w, x); return; } for (int i = 0; i < HD; i++) y[i] += w * x[i]; }
    __attribute__((target("avx2,fma"))) static float dot128_avx2(const float* a, const float* b) {
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int i = 0; i < HD; i += 32) {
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
        for (int i = 0; i < HD; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(ww, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
#else
    static float dot128(const float* a, const float* b) { float s = 0; for (int i = 0; i < HD; i++) s += a[i] * b[i]; return s; }
    static void axpy128(float* y, float w, const float* x) { for (int i = 0; i < HD; i++) y[i] += w * x[i]; }
#endif
    void attend(const float* q, float* out) {   // causal over all real pairs + all chain entries
        const int mr = real_, mc = (int)(ck_.size() / KVD), n = mr + mc;
        if (gqa_) {   // rc3b: 4 query heads of one kv head per task, every K / V row read once for the 4 (same per-head arithmetic and order)
            constexpr int G = 4, GPK = NH / NKV;
            m_->pool().run(NH / G, [&](int task) {
                static thread_local std::vector<float> scb;
                scb.resize((size_t)G * n);
                const int h0 = task * G, kh = h0 / GPK;
                const float scale = 1.f / std::sqrt((float)HD);
                float mx[G];
                for (int g = 0; g < G; g++) mx[g] = -1e30f;
                for (int j = 0; j < n; j++) {
                    const float* k = j < mr ? &K_[(size_t)j * KVD + (size_t)kh * HD] : &ck_[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                    for (int g = 0; g < G; g++) {
                        const float s = dot128(q + (size_t)(h0 + g) * HD, k) * scale;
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
                    const float* v = j < mr ? &V_[(size_t)j * KVD + (size_t)kh * HD] : &cv_[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                    for (int g = 0; g < G; g++) {
                        const float w = scb[(size_t)g * n + j];
                        if (w == 0) continue;
                        axpy128(out + (size_t)(h0 + g) * HD, w * iz[g], v);
                    }
                }
            });
            return;
        }
        m_->pool().run(NH, [&](int h) {
            static thread_local std::vector<float> sc;
            sc.resize((size_t)n);
            const int kh = h / (NH / NKV);
            const float* qh = q + (size_t)h * HD;
            const float scale = 1.f / std::sqrt((float)HD);
            float mx = -1e30f;
            for (int j = 0; j < n; j++) {
                const float* k = j < mr ? &K_[(size_t)j * KVD + (size_t)kh * HD] : &ck_[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                sc[(size_t)j] = dot128(qh, k) * scale;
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
                const float* v = j < mr ? &V_[(size_t)j * KVD + (size_t)kh * HD] : &cv_[(size_t)(j - mr) * KVD + (size_t)kh * HD];
                axpy128(o, sc[(size_t)j] * iz, v);
            }
        });
    }
    // o_proj, residual, MLP, output norm, draft lm_head -> target id of the best draft token
    int finish(const float* att, const float* hin, float* p) {
        quant(att, QD, 1, ax_);
        std::vector<float>& h1 = h1_;
        h1.resize(H_);
        { const Job j{&o_, &ax_, h1.data()}; gemm(&j, 1, 1); }
        for (int i = 0; i < H_; i++) h1[(size_t)i] += hin[i];
        mi_.resize(H_);
        rmsnorm(h1.data(), ln_post_, H_, 1e-6f, mi_.data());
        quant(mi_.data(), H_, 1, ax_);
        gu_.resize((size_t)12 * H_);
        act_.resize((size_t)6 * H_);
        h2_.resize(H_);
        { const Job js[2] = {{&gate_, &ax_, gu_.data()}, {&up_, &ax_, gu_.data() + 6 * H_}}; gemm(js, 2, 1); }
        silu_mul(gu_.data(), gu_.data() + 6 * H_, 6 * H_, act_.data());
        quant(act_.data(), 6 * H_, 1, ax_);
        { const Job j{&down_, &ax_, h2_.data()}; gemm(&j, 1, 1); }
        for (int i = 0; i < H_; i++) h2_[(size_t)i] += h1[(size_t)i];
        rmsnorm(h2_.data(), ln_out_, H_, 1e-6f, mi_.data());
        quant(mi_.data(), H_, 1, ax_);
        lg_.resize(kVocab);
#ifdef __x86_64__
        if (screen_n_ > 0) {
            const int best = screened_head(p);
            return best + d2t_[best];
        }
#endif
        last_full_ = true;
        { const Job j{&lm_, &ax_, lg_.data()}; gemm(&j, 1, 1); }
        int best = 0;
        for (int i = 1; i < kVocab; i++) if (lg_[(size_t)i] > lg_[(size_t)best]) best = i;
        int sec = best == 0 ? 1 : 0;
        for (int i = 0; i < kVocab; i++) if (i != best && lg_[(size_t)i] > lg_[(size_t)sec]) sec = i;
        double z = 0;
        const float mx = lg_[(size_t)best];
        for (int i = 0; i < kVocab; i++) { const float d = lg_[(size_t)i] - mx; if (d > -18.f) z += std::exp(d); }
        if (p) *p = (float)(1.0 / z);
        sec_tok_ = sec + d2t_[sec];
        sec_p_ = (float)(std::exp((double)lg_[(size_t)sec] - mx) / z);
        return best + d2t_[best];
    }


#ifdef __x86_64__
    // mi_ = f32 head input, ax_ = its int8 form. Top-1 / second / softmax over the reranked rows only (their scores = the full int4 head, bit for bit)
    int screened_head(float* p) {
        screen_.screen(m_->pool(), mi_.data());
        const std::vector<int>& c = screen_.select(screen_n_, kVocab);
        const int n = (int)c.size();
        screen_out_.resize((size_t)n + 8);
        float* o = screen_out_.data();
        screen_.rerank(m_->pool(), c.data(), n, ax_.q.data(), ax_.A.data(), ax_.ss.data(), o);
        int bi = 0;
        for (int i = 1; i < n; i++) if (o[i] > o[bi]) bi = i;
        int si = bi == 0 ? std::min(1, n - 1) : 0;
        for (int i = 0; i < n; i++) if (i != bi && o[i] > o[si]) si = i;
        double z = 0;
        const float mx = o[bi];
        for (int i = 0; i < n; i++) { const float d = o[i] - mx; if (d > -18.f) z += std::exp(d); }
        if (p) *p = (float)(1.0 / z);
        sec_tok_ = c[(size_t)si] + d2t_[c[(size_t)si]];
        sec_p_ = (float)(std::exp((double)o[si] - mx) / z);
        last_full_ = true;
        return c[(size_t)bi];
    }
    DraftScreen screen_;
    int screen_n_ = 0;
    std::vector<float> screen_out_;
#endif
    struct Task { int job, r0, r1; };
    struct Saved {
        int real = 0, aux_base = 0, carry_pos = -1;
        std::vector<float> aux, K, V, G, carry;
        std::vector<int> hist;
    };
    Saved other_;
    std::vector<float> G_, carry_;
    std::map<int, int> d2t_inv_;
    std::vector<int> hist_;
    int carry_pos_ = -1, slot_ = 0;
    Transformer* m_ = nullptr;
    int H_ = 0, real_ = 0, aux_base_ = 0, depth_ = 0, check_ = 0;
    std::vector<uint8_t> store_;
    Mat fc_, q_, k_, v_, o_, gate_, up_, down_, lm_;
    const float *ln_in_ = nullptr, *ln_hid_ = nullptr, *ln_post_ = nullptr, *ln_out_ = nullptr;
    const int32_t* d2t_ = nullptr;
    std::vector<float> cos_, sin_, aux_, K_, V_, ck_, cv_, g_, x_, emb_, qo_, ko_, vo_, att_, h1_, h2_, mi_, gu_, act_, lg_;
    std::vector<Task> tasks_;
    Act ax_;
    // rc3b
    bool gqa_ = false, last_full_ = true;
    float sec_p_ = 0.f;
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
