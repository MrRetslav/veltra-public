// APEX adaptive prompt-lookup chains (on with --apex / --apex-exact). Only plain greedy n-gram speculation is affected.
//   LB_APEX_CHAIN=1     draft source = longest-suffix match (>= 2 tokens) over several earlier occurrences; the draft length k (0 = plain
//                       T=1 step) maximises E[accepted tokens per pass] / cost(k+1) with an acceptance rate per match length that is
//                       calibrated online (also while not drafting). Class A: drafts are only proposals, every token still comes from the verify pass.
//   LB_APEX_CHAIN_MAX=k longest draft (default 14: verify T <= 15; T >= 16 would switch the engine to the prefill kernels = other float order)
//   LB_APEX_COST="1,c2,..,c15"   measured cost of a verify pass of T tokens relative to T = 1 (defaults below were measured on the reference Ryzen 9 3900)
//   LB_APEX_UNION=1     verify passes of the n-gram drafts use the shared screened head (one scan for all T positions, the same
//                       probabilistic margin test as the T=1 screen) instead of the full head. Class C (probabilistic).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "lb_common.h"

namespace lb {

constexpr int kApexChainMax = 14;

struct ApexChainOpts {
    bool chain = false, unionh = false;
    int kmax = kApexChainMax;
    double cost[kApexChainMax + 2] = {0};   // cost[T], T = 1..15
};
// default cost tables (cost of a T-token verify pass relative to T = 1), index T-1: flow schedule, mean of two real texts,
constexpr double kApexCostFull[15] = {1.00, 1.52, 1.86, 2.30, 2.77, 3.26, 3.77, 4.23, 4.72, 5.16, 5.63, 5.97, 6.31, 6.91, 7.36};   // veltra-gen --bench-chain, 29 Nov
constexpr double kApexCostUnion[15] = {1.00, 1.37, 1.69, 2.06, 2.46, 2.91, 3.37, 3.64, 4.08, 4.46, 4.95, 5.28, 5.75, 6.06, 6.66};

inline const ApexChainOpts& apex_chain_opts() {
    static const ApexChainOpts o = [] {
        ApexChainOpts r;
        auto on = [](const char* n) { const char* e = lb::env_get(n); return e && std::atoi(e) != 0; };
        r.chain = on("APEX_CHAIN");
        r.unionh = on("APEX_UNION");
        if (const char* e = lb::env_get("APEX_CHAIN_MAX")) r.kmax = std::max(1, std::min(kApexChainMax, std::atoi(e)));
        const double* def = r.unionh ? kApexCostUnion : kApexCostFull;
        for (int t = 1; t <= 15; t++) r.cost[t] = def[t - 1];
        if (const char* e = lb::env_get("APEX_COST")) {
            const char* p = e;
            for (int t = 1; t <= 15 && *p; t++) { r.cost[t] = std::atof(p); while (*p && *p != ',') p++; if (*p) p++; }
        }
        if (r.chain || r.unionh)
            std::fprintf(stderr, "[apex] chain=%d kmax=%d union=%d cost2=%.2f cost4=%.2f cost8=%.2f cost15=%.2f\n", r.chain, r.kmax, r.unionh, r.cost[2], r.cost[4], r.cost[8], r.cost[15]);
        return r;
    }();
    return o;
}

class ApexChain {
public:
    struct Prop {
        int m = 0;              // length of the matched suffix (0 = no proposal)
        int n = 0;              // proposed continuation length
        int src = -1;           // context index where the continuation of the matched occurrence starts (copy drafts start here)
        int tok[kApexChainMax];
    };
    ApexChain() {
        static const double prior[kB] = {0.30, 0.45, 0.60, 0.72, 0.82, 0.90, 0.95};
        for (int b = 0; b < kB; b++) { a_[b] = prior[b]; w_[b] = 4.0; }
    }
    // make the 2-grams / 4-grams that END before position ctx.size() - 1 available (the current suffix itself is not a candidate)
    void index(const std::vector<int>& ctx) {
        for (size_t e = indexed_ + 1; e + 1 <= ctx.size(); e++) {
            if (e >= 2) g2_[key(&ctx[e - 2], 2)].add((int)e);
            if (e >= 5) g5_[key(&ctx[e - 5], 5)].add((int)e);
        }
        if (!ctx.empty()) indexed_ = std::max(indexed_, ctx.size() - 1);
    }
    // longest backward match among the most recent occurrences of the last 5 tokens, else of the last 2 (ties: most recent)
    Prop propose(const std::vector<int>& ctx, int max_len) const {
        Prop r;
        const int S = (int)ctx.size();
        if (S < 3 || max_len <= 0) return r;
        int best_e = -1, best_m = 1;
        auto scan = [&](const std::unordered_map<uint64_t, Ring>& map, int g) {
            if (S < g) return;
            auto it = map.find(key(&ctx[S - g], g));
            if (it == map.end()) return;
            const Ring& q = it->second;
            for (int i = 0; i < std::min(q.cnt, kR); i++) {
                const int e = q.pos[(q.cnt - 1 - i) % kR];   // most recent first
                if (e >= S) continue;
                int m = 0;
                while (m < 64 && m < e && ctx[e - 1 - m] == ctx[S - 1 - m]) m++;
                if (m > best_m) { best_m = m; best_e = e; }
            }
        };
        scan(g5_, 5);
        if (best_e < 0 || best_m < 5) scan(g2_, 2);
        if (best_e < 0) return r;
        r.m = best_m;
        r.src = best_e;
        const int period = S - best_e;
        r.n = std::min(max_len, kApexChainMax);
        for (int k = 0; k < r.n; k++) r.tok[k] = ctx[best_e + k % period];
        return r;
    }
    // draft length 0..min(kmax, p.n) with the best expected tokens per unit of verify cost
    int choose(const Prop& p, int kmax, const double* cost) const {
        if (p.m < 2) return 0;
        double prod = 1.0, e = 1.0, best = 1.0 / cost[1];
        int bk = 0;
        for (int k = 1; k <= std::min(kmax, p.n); k++) {
            prod *= a_[bucket(p.m + k - 1)];
            e += prod;
            const double g = e / cost[k + 1];
            if (g > best * 1.0001) { best = g; bk = k; }
        }
        return bk;
    }
    // expected tokens of a pass with the first k proposal tokens as drafts
    double expected(const Prop& p, int k) const {
        double prod = 1.0, e = 1.0;
        for (int i = 1; i <= std::min(k, p.n); i++) { prod *= a_[bucket(p.m + i - 1)]; e += prod; }
        return e;
    }
    // emit[0..ne) are the true next tokens: step j of the proposal was right when all earlier steps were and tok[j] == emit[j]
    void learn(const Prop& p, const int* emit, int ne) {
        if (p.m < 2) return;
        for (int j = 0; j < std::min(p.n, ne); j++) {
            const int b = bucket(p.m + j);
            const bool hit = p.tok[j] == emit[j];
            w_[b] = std::min(w_[b] + 1.0, 32.0);
            a_[b] += ((hit ? 1.0 : 0.0) - a_[b]) / w_[b];
            if (!hit) break;
        }
    }
    void print_calibration() const {
        std::fprintf(stderr, "ACAL m=2:%.2f 3:%.2f 4-5:%.2f 6-8:%.2f 9-16:%.2f 17-32:%.2f 33+:%.2f\n", a_[0], a_[1], a_[2], a_[3], a_[4], a_[5], a_[6]);
    }

private:
    static constexpr int kB = 7, kR = 8;
    struct Ring {
        int pos[kR];
        int cnt = 0;
        void add(int e) { pos[cnt % kR] = e; cnt++; }
    };
    static int bucket(int m) { return m <= 2 ? 0 : m == 3 ? 1 : m <= 5 ? 2 : m <= 8 ? 3 : m <= 16 ? 4 : m <= 32 ? 5 : 6; }
    static uint64_t key(const int* p, int n) {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; i++) { h ^= (uint64_t)(uint32_t)p[i]; h *= 1099511628211ull; }
        return h;
    }
    std::unordered_map<uint64_t, Ring> g2_, g5_;
    size_t indexed_ = 0;
    double a_[kB], w_[kB];
};

}  // namespace lb
