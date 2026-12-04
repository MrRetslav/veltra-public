// exp_42: fine-grained prefill profiler (env VELTRA_PFPROF=1). Main-thread wall-clock scopes; the parallel regions inside a scope are included in it.
#pragma once
#include <chrono>
namespace lb {
enum PfId {
    PF_NORM, PF_DN_PROJ, PF_DN_GATES, PF_DN_CONV, PF_DN_L2, PF_DN_RULE, PF_DN_OUT,
    PF_AT_QKV, PF_AT_PREP, PF_AT_CORE, PF_AT_GATE, PF_AT_O,
    PF_MOE_ROUTER, PF_MOE_TOPK, PF_MOE_ROUTE, PF_MOE_GATEUP, PF_MOE_SILU, PF_MOE_DOWN, PF_MOE_COMBINE,
    PF_SH_GU, PF_SH_SILU, PF_SH_DOWN, PF_SH_COMB, PF_RESID, PF_EMBED, PF_HEAD,
    PF_LIN_PREP, PF_LIN_GEMM, PF_LIN_LAYOUT, PF_LIN_TASKS, PF_N
};
extern double g_pf[PF_N];
extern bool g_pf_on;
struct PfScope {
    int k; bool live; std::chrono::steady_clock::time_point t0;
    explicit PfScope(int kk) : k(kk), live(g_pf_on) { if (live) t0 = std::chrono::steady_clock::now(); }
    void stop() { if (live) { g_pf[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); live = false; } }
    ~PfScope() { stop(); }
};
}
