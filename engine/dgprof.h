// DIAGNOSTIC INSTRUMENTATION (exp_diag, measurement only; not part of the engine). Main-thread phase timer: every nanosecond between dg_reset() and dg_finish() is
// attributed to exactly ONE phase (the phase that was current), so the phases sum to the measured wall time by construction; "overig" = whatever no scope claimed.
// Enabled with env DG=1 (VELTRA_DG / LB_DG). With DG unset all calls are a single predictable branch.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace lb {

enum DgPhase {
    DG_OVERIG = 0, DG_EMBED, DG_NORM, DG_RESID,
    DG_DN_PROJ, DG_DN_GATES, DG_DN_CONV, DG_DN_L2, DG_DN_RULE, DG_DN_OUT,
    DG_AT_QKV, DG_AT_PREP, DG_AT_CORE, DG_AT_GATE, DG_AT_O,
    DG_MOE_ROUTER, DG_MOE_ROUTE, DG_MOE_EXPERTS, DG_MOE_COMBINE, DG_SHARED,
    DG_HEAD, DG_HEAD_SCR, DG_HEAD_EXACT, DG_ROLLBACK, DG_MTP, DG_N
};
inline const char* dg_name(int p) {
    static const char* n[DG_N] = {"overig", "embed", "norm(attn+ffn rmsnorm)", "residual adds", "dn_proj(qkv+z)", "dn_gates(a,b dots)", "dn_conv+silu", "dn_l2norm", "dn_rule(recurrence+gnorm)",
                                  "dn_out", "at_qkv", "at_prep(norm/rope/kv)", "at_core", "at_gate", "at_o", "moe_router", "moe_topk+route+gather", "moe_experts(gate/up/silu/down)", "moe_combine",
                                  "shared_expert", "head(norm+misc)", "head_screen", "head_exact_rescore", "rollback/commit", "mtp_draft_step"};
    return n[p];
}
constexpr int DG_NCLS = 10;   // class 0 = outside any forward(), class c (1..8) = forward of T=c tokens, 9 = T >= 9

struct DgState {
    bool on = false, tasks = false;
    int cur = 0, lock = 0, cls = 0;
    int64_t t_last = 0, t_reset = 0;
    double ns[DG_NCLS][DG_N] = {};
    long cnt[DG_NCLS][DG_N] = {};          // number of phase entries
    long passes[DG_NCLS] = {};
    double uniq_sum[DG_NCLS] = {};          // sum over passes of unique experts opened (summed over layers)
    double exbytes[DG_NCLS] = {};           // expert weight bytes touched by forward() passes (unique experts, gate+up+down(+gs))
    double exbytes_mtp = 0; long mtp_calls = 0;
    long roll_calls = 0, roll_partial = 0, roll_ntok = 0;
    // head
    long head_scr1 = 0, head_scrN = 0, head_cand = 0, head_s8_calls = 0, head_other = 0;
    // iq kernel instance counters [type 0..2][TG 1..4], and slots
    long iq_calls[3][5] = {}; long iq_rows[3][5] = {};
    // dense nibble kernel: calls by TG
    long nb_calls[9] = {};
    // thread pool (DG_TASKS=1)
    alignas(64) std::atomic<int64_t> busy[DG_N];
    double region_ns[DG_N] = {}; long nreg[DG_N] = {}; long ntask[DG_N] = {}; int nthr = 0;
    std::vector<uint64_t> exb;               // [layer * E + expert] bytes
    int exE = 0;
    bool audit_on = false;
    std::vector<uint32_t> ex_hits;
    std::vector<uint64_t> prev_mask;
    long audit_slots = 0, audit_uniq = 0, audit_ov_hits = 0, audit_ov_tot = 0;
    DgState() { for (auto& b : busy) b.store(0); }
};
inline DgState& dgs() { static DgState s; return s; }
inline bool dg_env_on() {
    static const bool b = [] { const char* e = std::getenv("VELTRA_DG"); if (!e) e = std::getenv("LB_DG"); if (!e) e = std::getenv("DG"); return e && std::atoi(e) != 0; }();
    return b;
}
inline int64_t dg_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void dg_switch(int p) {
    DgState& s = dgs();
    if (!s.on || s.lock) return;
    const int64_t t = dg_now();
    s.ns[s.cls][s.cur] += (double)(t - s.t_last);
    s.cnt[s.cls][s.cur]++;
    s.t_last = t;
    s.cur = p;
}
struct DgScope {
    int prev; bool act;
    explicit DgScope(int p) { DgState& s = dgs(); act = s.on && !s.lock; if (act) { prev = s.cur; dg_switch(p); } }
    ~DgScope() { if (act) dg_switch(prev); }
};
// MTP draft step: everything inside (attention, moe, head argmax) is one phase
struct DgMtp {
    bool act; int prev;
    DgMtp() { DgState& s = dgs(); act = s.on && !s.lock; if (act) { prev = s.cur; dg_switch(DG_MTP); s.lock++; s.mtp_calls++; } }
    ~DgMtp() { if (act) { DgState& s = dgs(); s.lock--; dg_switch(prev); } }
};
// forward() wrapper: sets the pass class; counts the pass and the unique experts opened (read from the engine's own counter at the end)
struct DgFwd {
    long* uniq; int c; bool act;
    DgFwd(int T, long* u) : uniq(u), c(T < 1 ? 1 : T > 9 ? 9 : T) { DgState& s = dgs(); act = s.on && !s.lock; if (act) { dg_switch(s.cur); s.cls = c; } }
    ~DgFwd() { if (act) { DgState& s = dgs(); s.passes[c]++; s.uniq_sum[c] += (double)*uniq; dg_switch(s.cur); s.cls = 0; } }
};
inline void dg_exb(int layer, int e) {
    DgState& s = dgs();
    if (!s.on || s.exb.empty()) return;
    const size_t i = (size_t)layer * s.exE + e;
    if (i >= s.exb.size()) return;
    if (s.lock) s.exbytes_mtp += (double)s.exb[i]; else s.exbytes[s.cls] += (double)s.exb[i];
}
inline void dg_reset() {
    DgState& s = dgs();
    s.on = dg_env_on(); s.tasks = s.on && std::getenv("DG_TASKS") && std::atoi(std::getenv("DG_TASKS")) != 0;
    if (!s.on) return;
    std::memset(s.ns, 0, sizeof s.ns); std::memset(s.cnt, 0, sizeof s.cnt); std::memset(s.passes, 0, sizeof s.passes); std::memset(s.uniq_sum, 0, sizeof s.uniq_sum);
    std::memset(s.exbytes, 0, sizeof s.exbytes); s.exbytes_mtp = 0; s.mtp_calls = 0; s.roll_calls = s.roll_partial = s.roll_ntok = 0;
    s.head_scr1 = s.head_scrN = s.head_cand = s.head_s8_calls = s.head_other = 0;
    std::memset(s.iq_calls, 0, sizeof s.iq_calls); std::memset(s.iq_rows, 0, sizeof s.iq_rows); std::memset(s.nb_calls, 0, sizeof s.nb_calls);
    s.audit_on = s.on && std::getenv("VELTRA_EXPERT_AUDIT") && std::atoi(std::getenv("VELTRA_EXPERT_AUDIT")) != 0;
    s.ex_hits.clear(); s.prev_mask.clear();
    s.audit_slots = s.audit_uniq = s.audit_ov_hits = s.audit_ov_tot = 0;
    for (auto& b : s.busy) b.store(0);
    std::memset(s.region_ns, 0, sizeof s.region_ns); std::memset(s.nreg, 0, sizeof s.nreg); std::memset(s.ntask, 0, sizeof s.ntask);
    s.cur = DG_OVERIG; s.cls = 0; s.lock = 0; s.t_reset = s.t_last = dg_now();
}
// close the accounting and print everything as DG lines on stderr
inline void dg_finish(double wall_ms_independent, int tokens, int verify_passes) {
    DgState& s = dgs();
    if (!s.on) return;
    dg_switch(DG_OVERIG);
    const double total_ms = (double)(s.t_last - s.t_reset) / 1e6;
    std::fprintf(stderr, "DGSUM wall_independent_ms=%.3f accounted_ms=%.3f tokens=%d verify_passes=%d mtp_calls=%ld exbytes_mtp=%.0f roll_calls=%ld roll_partial=%ld roll_ntok=%ld\n",
                 wall_ms_independent, total_ms, tokens, verify_passes, s.mtp_calls, s.exbytes_mtp, s.roll_calls, s.roll_partial, s.roll_ntok);
    for (int c = 0; c < DG_NCLS; c++) {
        double tc = 0; for (int p = 0; p < DG_N; p++) tc += s.ns[c][p];
        if (tc <= 0 && s.passes[c] == 0) continue;
        std::fprintf(stderr, "DGC cls=%d passes=%ld uniq_sum=%.1f exbytes=%.0f total_ms=%.3f\n", c, s.passes[c], s.uniq_sum[c], s.exbytes[c], tc / 1e6);
        for (int p = 0; p < DG_N; p++) if (s.ns[c][p] > 0) std::fprintf(stderr, "DGP cls=%d ph=%d name=\"%s\" ms=%.4f entries=%ld\n", c, p, dg_name(p), s.ns[c][p] / 1e6, s.cnt[c][p]);
    }
    std::fprintf(stderr, "DGH head_screen_T1=%ld head_screen_multi=%ld cand_rows=%ld head_s8_calls=%ld\n", s.head_scr1, s.head_scrN, s.head_cand, s.head_s8_calls);
    for (int t = 0; t < 3; t++) for (int g = 1; g <= 4; g++) if (s.iq_calls[t][g]) std::fprintf(stderr, "DGIQ type=%s TG=%d calls=%ld rows=%ld\n", t == 0 ? "iq2xs" : t == 1 ? "iq3xxs" : "iq4xs", g, s.iq_calls[t][g], s.iq_rows[t][g]);
    for (int g = 1; g <= 8; g++) if (s.nb_calls[g]) std::fprintf(stderr, "DGNB TG=%d calls=%ld\n", g, s.nb_calls[g]);
    if (s.tasks)
        for (int p = 0; p < DG_N; p++) if (s.nreg[p])
            std::fprintf(stderr, "DGT ph=%d name=\"%s\" nthr=%d regions=%ld tasks=%ld region_ms=%.4f busy_ms=%.4f\n", p, dg_name(p), s.nthr, s.nreg[p], s.ntask[p], s.region_ns[p] / 1e6, (double)s.busy[p].load() / 1e6);
    if (s.audit_on && !s.ex_hits.empty()) {
        std::vector<uint32_t> nz;
        uint64_t tot_hits = 0;
        for (uint32_t h : s.ex_hits) { tot_hits += h; if (h) nz.push_back(h); }
        std::sort(nz.begin(), nz.end(), std::greater<uint32_t>());
        const size_t n25 = std::max<size_t>(1, s.ex_hits.size() / 4), n10 = std::max<size_t>(1, s.ex_hits.size() / 10);
        uint64_t s25 = 0, s10 = 0;
        for (size_t i = 0; i < std::min(n25, nz.size()); i++) s25 += nz[i];
        for (size_t i = 0; i < std::min(n10, nz.size()); i++) s10 += nz[i];
        const double t25 = tot_hits ? 100.0 * s25 / tot_hits : 0.0;
        const double t10 = tot_hits ? 100.0 * s10 / tot_hits : 0.0;
        const double ovp = s.audit_ov_tot ? 100.0 * s.audit_ov_hits / s.audit_ov_tot : 0.0;
        std::fprintf(stderr, "EXPERT_AUDIT {\"slots\":%ld,\"uniq\":%ld,\"avg_tok_per_ex\":%.3f,\"touched\":%zu,\"total_ex\":%zu,\"top25_pct\":%.2f,\"top10_pct\":%.2f,\"pass_overlap_pct\":%.2f}\n",
                     s.audit_slots, s.audit_uniq, s.audit_uniq ? (double)s.audit_slots / s.audit_uniq : 0.0, nz.size(), s.ex_hits.size(), t25, t10, ovp);
    }
    s.on = false;
}

}  // namespace lb
