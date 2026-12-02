// APEX DTC: diff-tracking copy drafts (on in --apex, off otherwise). Only drafts change; verification is untouched.
//   LB_APEX_DTC=1   next to the greedy lookup chain
//   LB_APEX_DTC_EDGE=1   text rules may start / end in a non-word character (paths, quoted values). Added after the frozen test: see NOTES
// (1) A source cursor follows the generated text through the context (online greedy diff: after a mismatch, the first G output tokens that
//     appear again at most W tokens further in the source close the edit). While the cursor is aligned, drafts are copied from it, and the
//     aligned run survives an edit, so long copy drafts resume without a new 24-token suffix match.
// (2) An observed edit of an identifier (text level: "parcel_price" -> "quote_parcel") is applied to every other whole-word occurrence:
//     the affected tokens are decoded, replaced and re-tokenised, so tokenisation variants ("(parcel", "{parcel", ".sort") are covered after
//     ONE observation. Each rule family counts successes and contradictions and dies when seen <= 2 * fail. A family whose old word had
//     already been copied unchanged before its first edit needs two observations. A bulk draft is cut shortly after the first use of an
//     unconfirmed family.
// Needs the tokenizer: set with apex_dtc_set_tokenizer() (veltra-gen does that when LB_APEX_DTC=1).
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "lb_common.h"

namespace lb {

struct ApexDtcTok {
    std::function<std::string(int)> piece;                       // raw bytes of one token (added tokens verbatim)
    std::function<std::vector<int>(const std::string&)> encode;  // text -> ids
};
inline ApexDtcTok& apex_dtc_tok() { static ApexDtcTok t; return t; }
inline void apex_dtc_set_tokenizer(ApexDtcTok t) { apex_dtc_tok() = std::move(t); }

inline bool apex_dtc_wanted() {
    const char* e = lb::env_get("APEX_DTC");
    return e && std::atoi(e) != 0;
}

class ApexDtc {
public:
    // start = prompt length: positions before it are source text only
    explicit ApexDtc(size_t start) : done_(start), start_(start) {}

    // process the tokens appended to ctx since the last call
    void feed(const std::vector<int>& ctx) {
        while (done_ < ctx.size()) step(ctx, (int)done_++);
    }
    // (re)anchor the cursor on a suffix match of length m whose continuation starts at src
    void anchor(int m, int src) {
        if (src < 0 || fol_) return;
        if (m >= kAcq && (cur_ < 0 || div_ || (m > run_ && src != cur_))) {
            cur_ = src; run_ = m; vrun_ = std::min(m, 8); div_ = false;
        } else if (src == cur_ && !div_ && m > run_) run_ = m;
    }
    bool usable() const { return cur_ >= 0 && !div_ && run_ >= kRun; }
    int cursor() const { return cur_; }
    int run() const { return run_; }

    // up to K draft tokens copied from source index `from` with the live rules applied. probe >= 0: cut the draft `probe` tokens after the
    // first use of a family that was observed only once.
    void draft(const std::vector<int>& ctx, int from, int K, int probe, std::vector<int>& out) {
        out.clear();
        const int S = (int)ctx.size();
        int cut = -1, i = from, period = S - from, ins = -1;
        if (fol_ && from == cur_) {   // inside a replacement: finish it, then go on behind the old text
            const Occ& r = *fol_;
            out.insert(out.end(), r.nw.begin() + fk_, r.nw.end());
            i += (int)r.old.size();
            period = S - i;
            if (r.old.empty()) ins = i;
        }
        if (period <= 0) period = S - from;
        while ((int)out.size() < K) {
            if (i >= S) {
                out.push_back(ctx[from + (i - from) % period]);
                i++;
                continue;
            }
            const std::shared_ptr<Occ> r = lookup(ctx, i, S);
            if (r && (!r->old.empty() || ins != i)) {
                out.insert(out.end(), r->nw.begin(), r->nw.end());
                applied_++;
                if (probe >= 0 && cut < 0 && r->fam->seen < 2) cut = (int)out.size() + probe;
                if (!r->old.empty()) i += (int)r->old.size(); else ins = i;
                continue;
            }
            out.push_back(ctx[i]);
            i++;
        }
        if (cut >= 0) K = std::min(K, cut);
        if ((int)out.size() > K) out.resize(K);
    }
    void print_stats() const {
        std::fprintf(stderr, "[dtc] edits=%ld families=%zu occurrences=%zu rule_uses=%ld\n", edits_, fam_.size(), occ_.size(), applied_);
        for (const auto& kv : fam_)
            std::fprintf(stderr, "[dtc]   '%s' -> '%s' seen=%d fail=%d need=%d\n", kv.first.first.c_str(), kv.first.second.c_str(), kv.second->seen, kv.second->fail, kv.second->need);
    }

private:
    static constexpr int kG = 3;        // anchor tokens that close an edit
    static constexpr int kW = 48;       // largest edit in tokens
    static constexpr int kMinRun = 8;   // aligned tokens needed before an edit is learned
    static constexpr int kRun = 3;      // aligned run needed to draft from the cursor
    static constexpr int kAcq = 8;      // suffix match that (re)anchors the cursor
    static constexpr int kKeep = 8;     // aligned run granted (plus G) after a closed edit
    static constexpr int kRatio = 2;    // a family lives while seen > kRatio * fail
    static constexpr size_t kMinWord = 3, kMaxOld = 48, kMaxNew = 64, kMaxFam = 64;

    struct Fam {
        int seen = 0, fail = 0, need = 1;
        std::unordered_set<int> bad;   // occurrence positions already counted as contradictions
    };
    struct Occ {
        std::vector<int> old, nw;
        int right = -1;                // inserts: the source token they stand in front of
        Fam* fam = nullptr;
    };

    std::shared_ptr<Occ> lookup(const std::vector<int>& ctx, int i, int S) const {
        if (i >= S) return nullptr;
        auto it = occ_.find(i);
        if (it == occ_.end()) return nullptr;
        const Occ& o = *it->second;
        const int n = (int)o.old.size();
        if (i + n > S || !std::equal(o.old.begin(), o.old.end(), ctx.begin() + i)) return nullptr;
        if (n == 0 && o.right != ctx[i]) return nullptr;
        return (o.fam->seen >= o.fam->need && o.fam->seen > kRatio * o.fam->fail) ? it->second : nullptr;
    }

    // the source text ending at index end-1 was copied verbatim: contradict rules that would have changed it
    void kept(const std::vector<int>& ctx, int end) {
        const int last = ctx[end - 1];
        for (int n = 0; n <= std::min(vrun_, 8); n++) {
            const int pos = n ? end - n : end - 1;
            auto it = occ_.find(pos);
            if (it == occ_.end()) continue;
            Occ& o = *it->second;
            if ((int)o.old.size() != n) continue;
            if (n ? !std::equal(o.old.begin(), o.old.end(), ctx.begin() + pos) : o.right != last) continue;
            if (o.fam->bad.insert(pos).second) o.fam->fail++;
        }
    }

    void step(const std::vector<int>& ctx, int q) {
        const int t = ctx[q];
        if (fol_) {
            const std::shared_ptr<Occ> r = fol_;
            if (t == r->nw[fk_]) {
                fk_++; run_++;
                if (fk_ == (int)r->nw.size()) {
                    cur_ = fsi_ + (int)r->old.size();
                    fol_.reset();
                    vrun_ = 0;
                    r->fam->seen++;
                }
                return;
            }
            r->fam->fail++;
            fol_.reset();
            div_ = true; ds_ = fsi_; do_ = foi_;
            prerun_ = std::max(0, run_ - fk_);
            run_ = 0;
        }
        if (cur_ >= 0 && !div_) {
            std::shared_ptr<Occ> r = lookup(ctx, cur_, q);
            if (r && r->old.empty() && !r->nw.empty() && t != r->nw[0]) r.reset();
            if (r && !r->nw.empty() && t == r->nw[0]) {
                fol_ = r; fk_ = 1; fsi_ = cur_; foi_ = q;
                run_++;
                if (r->nw.size() == 1) {
                    cur_ += (int)r->old.size();
                    fol_.reset();
                    vrun_ = 0;
                    r->fam->seen++;
                }
                return;
            }
            if (r && r->nw.empty()) {   // deletion: skip the source span, then compare again
                const int n = (int)r->old.size();
                if (cur_ + n < q && ctx[cur_ + n] == t) {
                    r->fam->seen++;
                    cur_ += n + 1;
                    run_++;
                    vrun_ = 1;
                    return;
                }
            }
            if (cur_ < q && ctx[cur_] == t) {
                cur_++; run_++; vrun_++;
                if (!occ_.empty()) kept(ctx, cur_);
                return;
            }
            if (cur_ >= q) { cur_ = -1; run_ = 0; return; }
            div_ = true; ds_ = cur_; do_ = q;
            prerun_ = run_;
            run_ = 0;
        }
        if (!div_) return;
        const int oe = q + 1;
        if (oe - do_ >= kG) {
            for (int j = ds_; j <= std::min(ds_ + kW, do_ - kG); j++) {
                if (!std::equal(ctx.begin() + j, ctx.begin() + j + kG, ctx.begin() + (oe - kG))) continue;
                const int no = j - ds_, nn = oe - kG - do_;
                int a = 0;
                while (a < no && a < nn && ctx[ds_ + a] == ctx[do_ + a]) a++;
                int b = 0;
                while (b < no - a && b < nn - a && ctx[j - 1 - b] == ctx[oe - kG - 1 - b]) b++;
                if ((no - a - b > 0 || nn - a - b > 0) && prerun_ >= kMinRun) {
                    edits_++;
                    textlearn(ctx, ds_ + a, no - a - b, do_ + a, nn - a - b);
                }
                cur_ = j + kG;
                run_ = prerun_ >= kMinRun ? kKeep + kG : kG;
                vrun_ = kG;
                div_ = false;
                break;
            }
        }
        if (div_ && oe - do_ > kW + kG) { div_ = false; cur_ = -1; run_ = 0; }
    }

    static bool isw(char c) {
        const unsigned char u = (unsigned char)c;
        return u >= 0x80 || std::isalnum(u) || u == '_';
    }
    static std::string text(const std::vector<int>& ids) {
        std::string s;
        for (int t : ids) s += apex_dtc_tok().piece(t);
        return s;
    }
    // next whole-word occurrence of w in data at or after frm (npos: none)
    static size_t findw(const std::string& data, const std::string& w, size_t frm) {
        for (;;) {
            const size_t b = data.find(w, frm);
            if (b == std::string::npos) return b;
            const size_t e = b + w.size();
            const bool wl = b == 0 || !isw(data[b - 1]) || !isw(w.front());
            const bool wr = e == data.size() || !isw(data[e]) || !isw(w.back());
            if (wl && wr) return b;
            frm = b + 1;
        }
    }

    // edit observed: source ctx[x, x+no) became output ctx[y, y+nn)
    void textlearn(const std::vector<int>& ctx, int x, int no, int y, int nn) {
        const int c = std::min({3, x, y});
        const int r = std::max(0, std::min({2, (int)ctx.size() - (y + nn), y - (x + no)}));
        const std::string S = text(std::vector<int>(ctx.begin() + (x - c), ctx.begin() + (x + no + r)));
        std::vector<int> d(ctx.begin() + (y - c), ctx.begin() + y);
        d.insert(d.end(), ctx.begin() + y, ctx.begin() + (y + nn));
        d.insert(d.end(), ctx.begin() + (x + no), ctx.begin() + (x + no + r));
        const std::string D = text(d);
        int ls = (int)S.size(), ld = (int)D.size(), p = 0, q = 0;
        while (p < ls && p < ld && S[p] == D[p]) p++;
        while (q < ls - p && q < ld - p && S[ls - 1 - q] == D[ld - 1 - q]) q++;
        while (p > 0 && isw(S[p - 1]) && ((p < ls && isw(S[p])) || (p < ld && isw(D[p])))) p--;
        while (q > 0 && isw(S[ls - q]) && ((ls - q - 1 >= 0 && isw(S[ls - q - 1])) || (ld - q - 1 >= 0 && isw(D[ld - q - 1])))) q--;
        if (ls - p - q <= 0 || ld - p - q <= 0) return;
        const std::string wo = S.substr(p, ls - p - q), wn = D.substr(p, ld - p - q);
        static const bool edge = lb::env_get("APEX_DTC_EDGE") && std::atoi(lb::env_get("APEX_DTC_EDGE")) != 0;
        if (wo.size() < kMinWord || wo.size() > kMaxOld || wn.size() > kMaxNew || (!edge && (!isw(wo.front()) || !isw(wo.back())))) return;
        bool alpha = false;
        for (char ch : wo) alpha |= std::isalpha((unsigned char)ch) || ch == '.' || (unsigned char)ch >= 0x80;
        if (!alpha) return;
        const auto key = std::make_pair(wo, wn);
        auto it = fam_.find(key);
        if (it != fam_.end()) { it->second->seen++; return; }
        if (fam_.size() >= kMaxFam) return;
        for (auto& kv : fam_)
            if (kv.first.first == wo) kv.second->fail++;
        Fam* f = (fam_[key] = std::make_unique<Fam>()).get();
        const std::string out = text(std::vector<int>(ctx.begin() + start_, ctx.begin() + y));
        if (findw(out, wo, 0) != std::string::npos) f->need = 2;
        f->seen = 1;
        synth(ctx, f, wo, wn);
    }

    // register the re-tokenised replacement at every whole-word occurrence in the context
    void synth(const std::vector<int>& ctx, Fam* f, const std::string& wo, const std::string& wn) {
        std::vector<size_t> off;
        off.reserve(ctx.size() + 1);
        std::string data;
        for (int t : ctx) { off.push_back(data.size()); data += apex_dtc_tok().piece(t); }
        off.push_back(data.size());
        for (size_t b = findw(data, wo, 0); b != std::string::npos; b = findw(data, wo, b + wo.size())) {
            const size_t e = b + wo.size();
            const int x = (int)(std::upper_bound(off.begin(), off.end(), b) - off.begin()) - 1;
            const int y = (int)(std::lower_bound(off.begin(), off.end(), e) - off.begin());
            const std::vector<int> old(ctx.begin() + x, ctx.begin() + y);
            const std::vector<int> nw = apex_dtc_tok().encode(data.substr(off[x], b - off[x]) + wn + data.substr(e, off[y] - e));
            const int no = (int)old.size(), nn = (int)nw.size();
            int a = 0;
            while (a < no && a < nn && old[a] == nw[a]) a++;
            int c = 0;
            while (c < no - a && c < nn - a && old[no - 1 - c] == nw[nn - 1 - c]) c++;
            if ((no - a - c > 0 || nn - a - c > 0) && x + a < (int)ctx.size()) {
                auto o = std::make_shared<Occ>();
                o->old.assign(old.begin() + a, old.end() - c);
                o->nw.assign(nw.begin() + a, nw.end() - c);
                if (o->old.empty()) o->right = ctx[x + a];
                o->fam = f;
                occ_[x + a] = std::move(o);
            }
        }
    }

    size_t done_, start_;
    int cur_ = -1, run_ = 0, vrun_ = 0, prerun_ = 0;
    bool div_ = false;
    int ds_ = 0, do_ = 0;
    std::shared_ptr<Occ> fol_;
    int fk_ = 0, fsi_ = 0, foi_ = 0;
    long edits_ = 0, applied_ = 0;
    std::map<std::pair<std::string, std::string>, std::unique_ptr<Fam>> fam_;
    std::unordered_map<int, std::shared_ptr<Occ>> occ_;
};

}  // namespace lb
