// APEX engine features (on with --apex / --apex-exact). All OFF by default: without an LB_APEX_* variable the engine runs the reference code path.
//   LB_APEX_PREP=1      class A. T < 16: the shared MoE input h is int8-quantised once per token per layer and every routed expert reads it
//                       (no per-expert re-quantisation, no gather memcpy region; allocation-free two-plane scan for small job lists).
//   LB_APEX_POOLPAD=1   class A. ThreadPool job word / done counter / epoch on separate cache lines.
//   LB_APEX_FLOW=1      class A. T < 16: one parallel region per MoE; threads take whole experts and steal row chunks; expert e's down_proj
//                       starts as soon as its own gate/up is done; silu + down quantisation run on the thread that finished gate/up.
//   LB_APEX_CHUNKS=g,d  row chunks per matrix in the flow region (default 4,4).
//   LB_APEX_PREFETCH=KB class A (hint only). A thread without work inside the flow region prefetches up to KB of its slice of the next
//                       layer's q/k/v weights while other threads are still finishing.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "binary_gemv.h"
#include "lb_common.h"

namespace lb {

struct LbLinear;
class ThreadPool;

struct ApexOpts {
    bool prep = false, flow = false, poolpad = false;
    int prefetch_kb = 0, gu_chunks = 4, dn_chunks = 4;
};
inline const ApexOpts& apex_opts() {
    static const ApexOpts o = [] {
        ApexOpts r;
        auto on = [](const char* n) { const char* e = lb::env_get(n); return e && std::atoi(e) != 0; };
        r.prep = on("APEX_PREP");
        r.flow = on("APEX_FLOW");
        r.poolpad = on("APEX_POOLPAD");
        if (const char* e = lb::env_get("APEX_PREFETCH")) r.prefetch_kb = std::atoi(e);
        if (const char* e = lb::env_get("APEX_CHUNKS")) {
            int g = 0, d = 0;
            if (std::sscanf(e, "%d,%d", &g, &d) == 2 && g > 0 && d > 0) { r.gu_chunks = g; r.dn_chunks = d; }
        }
        if (r.prep || r.flow || r.poolpad)
            std::fprintf(stderr, "[apex] prep=%d flow=%d poolpad=%d prefetch_kb=%d chunks=%d,%d\n", r.prep, r.flow, r.poolpad, r.prefetch_kb, r.gu_chunks, r.dn_chunks);
        return r;
    }();
    return o;
}

// Int8 activation planes of one row of n values, in the layout the K-quant kernel reads: two consecutive slots (second = residual plane).
// Same arithmetic as the prep step of qk_forward_jobs. Returns true when the second plane exists.
bool apex_quant_row(const float* x, int n, int8_t* q2n, int16_t* b2n16, float* s2);

// The prepared slots of up to nt rows (the MoE input h of one layer).
struct ApexPrep {
    int n = 0;
    std::vector<int8_t> q;       // [t][2][n]
    std::vector<int16_t> b16;    // [t][2][n/16]
    std::vector<float> s;        // [t][2]
    std::vector<uint8_t> two;    // [t]
    void resize(int nt, int n_) {
        n = n_;
        q.resize((size_t)nt * 2 * n); b16.resize((size_t)nt * 2 * (n / 16)); s.resize((size_t)nt * 2); two.resize(nt);
    }
    void run(const float* x, int t) {
        two[t] = apex_quant_row(x + (size_t)t * n, n, &q[(size_t)t * 2 * n], &b16[(size_t)t * 2 * (n / 16)], &s[(size_t)t * 2]) ? 1 : 0;
    }
};

// One routed expert of the flow region. Token i of the expert is row tok[i] of h; its rows in g / u / tm / y are i.
struct ApexExpert {
    const LbLinear* gate;
    const LbLinear* up;
    const LbLinear* down;
    int nt;
    const int* tok;
    float *g, *u, *tm, *y;
};
struct ApexSpan { const uint8_t* p; size_t n; };
struct ApexShared {
    const LbLinear* gate = nullptr;
    const LbLinear* up = nullptr;
    const LbLinear* down = nullptr;
    const uint16_t* router = nullptr;
    float *g = nullptr, *u = nullptr, *tm = nullptr, *y = nullptr, *gate_sc = nullptr;
    bool tile_act = false;
};

struct ApexFlow;   // scratch, defined in apex_moe.inl
struct ApexFlowDel { void operator()(ApexFlow*) const; };
using ApexFlowPtr = std::unique_ptr<ApexFlow, ApexFlowDel>;
ApexFlow* apex_flow_new();

// true when every weight of the experts has the shape the flow path supports (K-quant, gate/up n == H, down n == I, I % 16 == 0).
bool apex_experts_supported(const LbLinear& gate, const LbLinear& up, const LbLinear& down, int H, int I);
// gate/up -> silu -> down for all experts in one parallel region (optionally fused with nibble shared_expert `sh`). hp must have room for ntok rows; it is filled here from h.
void apex_moe_flow(ApexFlow& st, const ApexExpert* ex, int nex, const float* h, int ntok, int H, int I, ApexPrep& hp, Isa isa, ThreadPool& pool,
                   const ApexSpan* prefetch, int nprefetch, const ApexShared* sh = nullptr);
// Single-token (T=1) fused .n4 MoE (e.g., MTP block): quantizes h once, runs all routed + optional shared .n4 experts
// (gate+up -> silu+quant -> down) inside ONE parallel region. Bit-identical to nibble linear_forward_jobs + hyb_shared_expert.
void nibble_moe_t1_fused(const ApexExpert* ex, int nex, const float* h, int H, int I, Isa isa, ThreadPool& pool,
                         const ApexShared* sh = nullptr);

}  // namespace lb
