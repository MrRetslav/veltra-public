// APEX flow MoE (class A), included by lbt_model.cpp inside namespace lb (it uses the same absmax_sumsq / quantize / qk_gemm calls as
// qk_forward_jobs). Every (expert, token) output is computed from the same int8 planes, by the same kernel with wst disabled, and combined
// with the same expression as the reference path; only the assignment of row groups to threads and the order in time differ.

bool apex_quant_row(const float* x, int n, int8_t* q, int16_t* b, float* s) {
    float amax, ss;
    absmax_sumsq(x, n, &amax, &ss);
    const float rms = std::sqrt(ss / (float)n);
    const bool two = g_two_plane_crest > 0.f && amax > g_two_plane_crest * rms && amax > 0.f;
    const float s1 = quantize_activations_i8(x, n, n, q);
    s[0] = s1;
    qk_sums16(q, n, b);
    if (two) {
        static thread_local std::vector<float> xs;
        xs.resize(n);
        for (int i = 0; i < n; i++) xs[i] = x[i] - (float)q[i] * s1;
        int8_t* q2 = q + n;
        s[1] = quantize_activations_i8(xs.data(), n, n, q2);
        qk_sums16(q2, n, b + n / 16);
    }
    return two;
}

namespace {
constexpr int kApexT = 16;   // flow path: forwards of fewer than 16 tokens (decode and verify)

struct ApexSlots {           // the E activation slots an expert's matrix is multiplied with
    const int8_t* q = nullptr;
    const int16_t* b = nullptr;
    int E = 0;
    int slot1[kApexT], slot2[kApexT];
    float s[2 * kApexT];
};
struct alignas(64) ApexExState {
    std::atomic<int> gu_next{0};
    alignas(64) std::atomic<int> gu_done{0};
    alignas(64) std::atomic<int> dn_next{0};
    alignas(64) std::atomic<int> ready{0};     // down slots published
    std::atomic<int> qstate{0};                // gate/up slot copy (nt > 1): 0 none, 1 being built, 2 done
    ApexSlots gu, dn;
    int ngu = 0, ndn = 0, cg = 1, cd = 1;
    size_t qoff = 0, boff = 0, dqoff = 0, dboff = 0, ygoff = 0, yuoff = 0, ydoff = 0;
};
}  // namespace

struct ApexFlow {
    std::unique_ptr<ApexExState[]> st;
    int cap = 0;
    std::vector<int8_t> q, dq;
    std::vector<int16_t> b, db;
    std::vector<float> yg, yu, yd;
    std::vector<int> order;
    alignas(64) std::atomic<int> prep_next{0};
    alignas(64) std::atomic<int> prep_done{0};
    alignas(64) std::atomic<int> next_ex{0};
    alignas(64) std::atomic<int> chunks_done{0};
};
ApexFlow* apex_flow_new() { return new ApexFlow(); }
void ApexFlowDel::operator()(ApexFlow* p) const { delete p; }

bool apex_experts_supported(const LbLinear& gate, const LbLinear& up, const LbLinear& down, int H, int I) {
    if (I % 16 != 0 || H % 16 != 0 || I % kQkGroupRows != 0 || H % kQkGroupRows != 0) return false;
    return gate.is_qk() && up.is_qk() && down.is_qk() && gate.n == H && up.n == H && down.n == I && gate.m == I && up.m == I && down.m == H &&
           gate.bias.empty() && up.bias.empty() && down.bias.empty();
}

// rows [4 g0, 4 g1) of y = W x for every token of one expert
static void apex_chunk(const LbLinear& w, Isa isa, const ApexSlots& a, int nt, int g0, int g1, float* yE, float* out) {
    const int m = w.m, n = w.n;
    QkView v;
    v.type = w.qk.type; v.rows = m; v.nsb = w.qk.nsb; v.w = w.qk.w;
    qk_gemm(isa, v, a.q, (size_t)n, a.b, (size_t)(n / 16), a.E, yE, (size_t)m, g0, g1, 1 << 30, nullptr);
    const int r0 = g0 * kQkGroupRows, r1 = g1 * kQkGroupRows;
    for (int t = 0; t < nt; t++) {
        float* o = out + (size_t)t * m;
        const float* p1 = yE + (size_t)a.slot1[t] * m;
        const float s1 = a.s[a.slot1[t]];
        if (a.slot2[t] < 0) {
            for (int r = r0; r < r1; r++) o[r] = s1 * p1[r];
        } else {
            const float* p2 = yE + (size_t)a.slot2[t] * m;
            const float s2 = a.s[a.slot2[t]];
            for (int r = r0; r < r1; r++) o[r] = s1 * p1[r] + s2 * p2[r];
        }
    }
}

void apex_moe_flow(ApexFlow& F, const ApexExpert* ex, int nex, const float* h, int ntok, int H, int I, ApexPrep& hp, Isa isa, ThreadPool& pool,
                   const ApexSpan* pf, int npf) {
    if (nex <= 0) return;
    if (ntok >= kApexT) fail("apex flow: too many tokens");
    const ApexOpts& opt = apex_opts();
    const int nthr = pool.size();
    if (F.cap < nex) { F.cap = std::max(nex, 64); F.st.reset(new ApexExState[F.cap]); }
    hp.resize(ntok, H);
    // ---- serial layout (sizes only; two-plane flags of h are not known yet, so reserve 2 slots per token)
    size_t qt = 0, bt = 0, dqt = 0, dbt = 0, ygt = 0, yut = 0, ydt = 0;
    int total_chunks = 0;
    for (int j = 0; j < nex; j++) {
        ApexExState& s = F.st[j];
        const int nt = ex[j].nt, E = 2 * nt;
        s.gu_next.store(0, std::memory_order_relaxed); s.gu_done.store(0, std::memory_order_relaxed);
        s.dn_next.store(0, std::memory_order_relaxed); s.ready.store(0, std::memory_order_relaxed); s.qstate.store(0, std::memory_order_relaxed);
        const int mult = nt > 2 ? 2 : 1;   // more slots per expert = more compute per row: finer chunks
        s.cg = std::min(I / kQkGroupRows, opt.gu_chunks * mult);
        s.cd = std::min(H / kQkGroupRows, opt.dn_chunks * mult);
        s.ngu = 2 * s.cg; s.ndn = s.cd;
        total_chunks += s.ngu + s.ndn;
        s.qoff = qt; s.boff = bt; if (nt > 1) { qt += (size_t)E * H; bt += (size_t)E * (H / 16); }
        s.dqoff = dqt; dqt += (size_t)E * I; s.dboff = dbt; dbt += (size_t)E * (I / 16);
        s.ygoff = ygt; ygt += (size_t)E * I; s.yuoff = yut; yut += (size_t)E * I;
        s.ydoff = ydt; ydt += (size_t)E * H;
    }
    F.q.resize(qt); F.b.resize(bt); F.dq.resize(dqt); F.db.resize(dbt); F.yg.resize(ygt); F.yu.resize(yut); F.yd.resize(ydt);
    F.order.resize(nex);
    for (int j = 0; j < nex; j++) F.order[j] = j;
    if (ntok > 1) std::stable_sort(F.order.begin(), F.order.end(), [&](int a, int b) { return ex[a].nt > ex[b].nt; });
    const bool serial_prep = ntok == 1;
    if (serial_prep) hp.run(h, 0);
    F.prep_next.store(0, std::memory_order_relaxed); F.prep_done.store(serial_prep ? ntok : 0, std::memory_order_relaxed);
    F.next_ex.store(0, std::memory_order_relaxed); F.chunks_done.store(0, std::memory_order_relaxed);

    auto build_gu = [&](int j) {   // slot table of the expert's input (shared planes of h; copied into one contiguous block when nt > 1)
        ApexExState& s = F.st[j];
        const ApexExpert& x = ex[j];
        ApexSlots& a = s.gu;
        int E = 0;
        for (int i = 0; i < x.nt; i++) {
            const int t = x.tok[i];
            a.slot1[i] = E++;
            a.slot2[i] = hp.two[t] ? E++ : -1;
            a.s[a.slot1[i]] = hp.s[(size_t)t * 2];
            if (a.slot2[i] >= 0) a.s[a.slot2[i]] = hp.s[(size_t)t * 2 + 1];
        }
        a.E = E;
        if (x.nt == 1) {   // zero copy: the two planes of a token are consecutive in hp
            a.q = &hp.q[(size_t)x.tok[0] * 2 * H];
            a.b = &hp.b16[(size_t)x.tok[0] * 2 * (H / 16)];
            return;
        }
        for (int i = 0; i < x.nt; i++) {
            const int t = x.tok[i], np = a.slot2[i] >= 0 ? 2 : 1;
            std::memcpy(&F.q[s.qoff + (size_t)a.slot1[i] * H], &hp.q[(size_t)t * 2 * H], (size_t)np * H);
            std::memcpy(&F.b[s.boff + (size_t)a.slot1[i] * (H / 16)], &hp.b16[(size_t)t * 2 * (H / 16)], (size_t)np * (H / 16) * 2);
        }
        a.q = &F.q[s.qoff];
        a.b = &F.b[s.boff];
    };
    auto ensure_gu = [&](int j) {
        ApexExState& s = F.st[j];
        if (s.qstate.load(std::memory_order_acquire) == 2) return;
        int expect = 0;
        if (s.qstate.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) { build_gu(j); s.qstate.store(2, std::memory_order_release); return; }
        for (int spins = 0; s.qstate.load(std::memory_order_acquire) != 2;) { if (++spins < 20000) cpu_relax(); else std::this_thread::yield(); }
    };
    auto finish_gu = [&](int j) {   // silu + int8 planes of the down input, then release the expert's down chunks
        ApexExState& s = F.st[j];
        const ApexExpert& x = ex[j];
        silu_mul(x.g, x.u, x.nt * I, x.tm);
        ApexSlots& a = s.dn;
        int E = 0;
        for (int i = 0; i < x.nt; i++) {
            // planes of token i go to slot E (and E + 1): apex_quant_row writes two consecutive slots
            int8_t* q = &F.dq[s.dqoff + (size_t)E * I];
            int16_t* b = &F.db[s.dboff + (size_t)E * (I / 16)];
            float sc[2];
            const bool two = apex_quant_row(x.tm + (size_t)i * I, I, q, b, sc);
            a.slot1[i] = E; a.s[E] = sc[0]; E++;
            if (two) { a.slot2[i] = E; a.s[E] = sc[1]; E++; }
            else a.slot2[i] = -1;
        }
        a.E = E;
        a.q = &F.dq[s.dqoff];
        a.b = &F.db[s.dboff];
        s.ready.store(1, std::memory_order_release);
    };
    auto take_gu = [&](int j) -> bool {
        ApexExState& s = F.st[j];
        if (s.gu_next.load(std::memory_order_relaxed) >= s.ngu) return false;
        const int c = s.gu_next.fetch_add(1, std::memory_order_relaxed);
        if (c >= s.ngu) return false;
        ensure_gu(j);
        const ApexExpert& x = ex[j];
        const int mat = c / s.cg, sub = c % s.cg, ng = I / kQkGroupRows;
        apex_chunk(mat == 0 ? *x.gate : *x.up, isa, s.gu, x.nt, ng * sub / s.cg, ng * (sub + 1) / s.cg,
                   mat == 0 ? &F.yg[s.ygoff] : &F.yu[s.yuoff], mat == 0 ? x.g : x.u);
        F.chunks_done.fetch_add(1, std::memory_order_relaxed);
        if (s.gu_done.fetch_add(1, std::memory_order_acq_rel) + 1 == s.ngu) finish_gu(j);
        return true;
    };
    auto take_dn = [&](int j) -> bool {   // caller saw ready == 1 (acquire)
        ApexExState& s = F.st[j];
        if (s.dn_next.load(std::memory_order_relaxed) >= s.ndn) return false;
        const int c = s.dn_next.fetch_add(1, std::memory_order_relaxed);
        if (c >= s.ndn) return false;
        const ApexExpert& x = ex[j];
        const int ng = H / kQkGroupRows;
        apex_chunk(*x.down, isa, s.dn, x.nt, ng * c / s.cd, ng * (c + 1) / s.cd, &F.yd[s.ydoff], x.y);
        F.chunks_done.fetch_add(1, std::memory_order_relaxed);
        return true;
    };

    size_t pf_total = 0;
    for (int i = 0; i < npf; i++) pf_total += pf[i].n;
    auto worker = [&](int wid) {
        if (!serial_prep) {
            for (int t; (t = F.prep_next.fetch_add(1, std::memory_order_relaxed)) < ntok;) { hp.run(h, t); F.prep_done.fetch_add(1, std::memory_order_release); }
            for (int spins = 0; F.prep_done.load(std::memory_order_acquire) < ntok;) { if (++spins < 20000) cpu_relax(); else std::this_thread::yield(); }
        }
        // 1. whole experts: all gate/up chunks nobody else took, then whatever of its down is released
        for (int k; (k = F.next_ex.fetch_add(1, std::memory_order_relaxed)) < nex;) {
            const int j = F.order[k];
            while (take_gu(j)) {}
            if (F.st[j].ready.load(std::memory_order_acquire)) while (take_dn(j)) {}
        }
        // 2. steal chunks; leave when nothing is claimable and every expert's down is released
        size_t pf_pos = 0, pf_end = 0;
        if (pf_total && opt.prefetch_kb > 0) {
            const size_t slice = pf_total / nthr;
            pf_pos = slice * (size_t)(wid % nthr);
            pf_end = pf_pos + std::min(slice, (size_t)opt.prefetch_kb * 1024);
        }
        auto prefetch_some = [&]() -> bool {   // 4 KB of this thread's slice of the next weights (into L2; a hint, no numeric effect)
            if (pf_pos >= pf_end) return false;
            size_t off = pf_pos;
            for (int i = 0; i < npf; i++) {
                if (off >= pf[i].n) { off -= pf[i].n; continue; }
                const size_t len = std::min<size_t>(4096, pf[i].n - off);
#if defined(__x86_64__) || defined(_M_X64)
                for (size_t k = 0; k < len; k += 64) _mm_prefetch((const char*)pf[i].p + off + k, _MM_HINT_T1);
#endif
                pf_pos += len;
                return true;
            }
            return false;
        };
        int spins = 0;
        for (;;) {
            bool did = false, open = false;
            for (int k = 0; k < nex; k++) {
                const int j = F.order[(wid + k) % nex];
                if (take_gu(j)) { did = true; break; }
                if (F.st[j].ready.load(std::memory_order_acquire)) { if (take_dn(j)) { did = true; break; } }
                else open = true;
            }
            if (did) { spins = 0; continue; }
            if (!open) break;
            if (!prefetch_some()) { if (++spins < 20000) cpu_relax(); else std::this_thread::yield(); }
        }
        while (F.chunks_done.load(std::memory_order_relaxed) < total_chunks && prefetch_some()) {}
    };
    pool.run(nthr, worker);
}
