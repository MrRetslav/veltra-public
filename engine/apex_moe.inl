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
constexpr int kApexT = 32;   // flow path: forwards of fewer than 16 tokens (decode and verify)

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
    alignas(64) std::atomic<int> sh_qstate{0};
    alignas(64) std::atomic<int> sh_gu_next{0};
    alignas(64) std::atomic<int> sh_gu_done{0};
    alignas(64) std::atomic<int> sh_dn_next{0};
    alignas(64) std::atomic<int> sh_ready{0};
    std::vector<int8_t> sh_q, sh_dq;
    std::vector<float> sh_xs, sh_dxs, sh_z, sh_dz, sh_yg, sh_yu, sh_yd;
    std::vector<int32_t> sh_A, sh_dA;
    int sh_slot1[kApexT]{}, sh_slot2[kApexT]{}, sh_E = 0;
    float sh_s[2 * kApexT]{};
    int sh_dslot1[kApexT]{}, sh_dslot2[kApexT]{}, sh_dE = 0;
    float sh_ds[2 * kApexT]{};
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

static void quant_row_n4(const float* xt, int n, int* slot1, int* slot2, float* slot_scale,
                         int8_t* q, float* xs_buf, int32_t* A, int& E) {
    const int ntile = n / kTileK;
    E = 0;
    slot1[0] = E++;
    slot2[0] = -1;
    if (g_two_plane_crest > 0.f) {
        float amax, ss;
        absmax_sumsq(xt, n, &amax, &ss);
        const float rms = std::sqrt(ss / (float)n);
        if (amax > g_two_plane_crest * rms && amax > 0.f) slot2[0] = E++;
    }
    auto tile_sums = [&](int e) {
        const int8_t* qe = q + (size_t)e * n;
        for (int tl = 0; tl < ntile; tl++) {
            int32_t a = 0;
            for (int c = 0; c < kTileK; c++) a += qe[tl * kTileK + c];
            A[(size_t)e * ntile + tl] = a;
        }
    };
    int8_t* q1 = q + (size_t)slot1[0] * n;
    slot_scale[slot1[0]] = quantize_activations_i8(xt, n, n, q1);
    tile_sums(slot1[0]);
    if (slot2[0] >= 0) {
        for (int i = 0; i < n; i++) xs_buf[i] = xt[i] - (float)q1[i] * slot_scale[slot1[0]];
        int8_t* q2 = q + (size_t)slot2[0] * n;
        slot_scale[slot2[0]] = quantize_activations_i8(xs_buf, n, n, q2);
        tile_sums(slot2[0]);
    }
}

static void sh_prep_slots(const float* x, int ntok, int n, bool tile_act, int* slot1, int* slot2, float* slot_scale,
                          std::vector<int8_t>& q, std::vector<float>& xs_buf, std::vector<int32_t>& A_vec, std::vector<float>& z_vec, int& E) {
    const int ntile = n / kTileK;
    E = 0;
    for (int t = 0; t < ntok; t++) {
        slot1[t] = E++;
        slot2[t] = -1;
        if (!tile_act && g_two_plane_crest > 0.f) {
            float amax, ss;
            absmax_sumsq(x + (size_t)t * n, n, &amax, &ss);
            const float rms = std::sqrt(ss / (float)n);
            if (amax > g_two_plane_crest * rms && amax > 0.f) slot2[t] = E++;
        }
    }
    q.resize((size_t)E * n);
    if (!tile_act) xs_buf.resize((size_t)ntok * n);
    A_vec.resize((size_t)E * ntile);
    if (tile_act) z_vec.resize((size_t)E * ntile);
    int32_t* A = A_vec.data();
    auto tile_sums = [&](int e) {
        const int8_t* qe = &q[(size_t)e * n];
        for (int tl = 0; tl < ntile; tl++) {
            int32_t a = 0;
            for (int c = 0; c < kTileK; c++) a += qe[tl * kTileK + c];
            A[(size_t)e * ntile + tl] = a;
        }
    };
    for (int t = 0; t < ntok; t++) {
        const float* xt = x + (size_t)t * n;
        int8_t* q1 = &q[(size_t)slot1[t] * n];
        if (tile_act) {
            float* sc = &z_vec[(size_t)slot1[t] * ntile];
            for (int tl = 0; tl < ntile; tl++) {
                int32_t a = 0;
                sc[tl] = quantize_tile_i8(xt + (size_t)tl * kTileK, kTileK, q1 + (size_t)tl * kTileK, &a);
                A[(size_t)slot1[t] * ntile + tl] = a;
            }
            slot_scale[slot1[t]] = 1.f;
            continue;
        }
        slot_scale[slot1[t]] = quantize_activations_i8(xt, n, n, q1);
        tile_sums(slot1[t]);
        if (slot2[t] >= 0) {
            float* xs = &xs_buf[(size_t)t * n];
            for (int i = 0; i < n; i++) xs[i] = xt[i] - (float)q1[i] * slot_scale[slot1[t]];
            int8_t* q2 = &q[(size_t)slot2[t] * n];
            slot_scale[slot2[t]] = quantize_activations_i8(xs, n, n, q2);
            tile_sums(slot2[t]);
        }
    }
}

static void sh_run_chunk(const LbLinear& w, Isa isa, const int8_t* q, const int32_t* A, const float* z,
                         const int* slot1, const int* slot2, const float* slot_scale, int E, int ntok,
                         int b0, int b1, float* yE, float* out) {
    const int m = w.m, n = w.n, ntile = n / kTileK, rp = pad_rows(m);
    NibView nv;
    nv.rows = m; nv.ntile = ntile; nv.bits = w.nib.sim_bits; nv.w = w.nib.w;
    nv.gs = w.nib.gs.empty() ? nullptr : w.nib.gs.data();
    nv.gs16 = w.nib.gs16.empty() ? nullptr : w.nib.gs16.data();
    nibble_gemm(isa, nv, q, (size_t)n, A, E, yE, (size_t)rp, b0, b1, z);
    const int r0 = b0 * kRowBlock, r1 = std::min(m, b1 * kRowBlock);
    for (int t = 0; t < ntok; t++) {
        float* o = out + (size_t)t * m;
        const float* a = yE + (size_t)slot1[t] * rp;
        const float s1 = slot_scale[slot1[t]];
        if (slot2[t] < 0) {
            for (int r = r0; r < r1; r++) o[r] = s1 * a[r];
        } else {
            const float* b = yE + (size_t)slot2[t] * rp;
            const float s2 = slot_scale[slot2[t]];
            for (int r = r0; r < r1; r++) o[r] = s1 * a[r] + s2 * b[r];
        }
    }
}

void apex_moe_flow(ApexFlow& F, const ApexExpert* ex, int nex, const float* h, int ntok, int H, int I, ApexPrep& hp, Isa isa, ThreadPool& pool,
                   const ApexSpan* pf, int npf, const ApexShared* sh) {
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
    int sh_cg = 0, sh_cd = 0, sh_ngu = 0, sh_ndn = 0;
    if (sh) {
        ensure_nib(*sh->gate); ensure_nib(*sh->up); ensure_nib(*sh->down);
        const int nrb_gu = pad_rows(sh->gate->m) / kRowBlock;
        const int nrb_dn = pad_rows(sh->down->m) / kRowBlock;
        sh_cg = std::max(1, std::min(nrb_gu, 4));
        sh_cd = std::max(1, std::min(nrb_dn, 8));
        sh_ngu = 2 * sh_cg;
        sh_ndn = sh_cd;
        total_chunks += sh_ngu + sh_ndn;
        F.sh_qstate.store(0, std::memory_order_relaxed);
        F.sh_gu_next.store(0, std::memory_order_relaxed);
        F.sh_gu_done.store(0, std::memory_order_relaxed);
        F.sh_dn_next.store(0, std::memory_order_relaxed);
        F.sh_ready.store(0, std::memory_order_relaxed);
        F.sh_yg.resize((size_t)2 * ntok * pad_rows(sh->gate->m));
        F.sh_yu.resize((size_t)2 * ntok * pad_rows(sh->up->m));
        F.sh_yd.resize((size_t)2 * ntok * pad_rows(sh->down->m));
    }
    F.q.resize(qt); F.b.resize(bt); F.dq.resize(dqt); F.db.resize(dbt); F.yg.resize(ygt); F.yu.resize(yut); F.yd.resize(ydt);
    F.order.resize(nex);
    for (int j = 0; j < nex; j++) F.order[j] = j;
    // Default: process experts in their natural index (address) order so the concurrent reads across
    // threads stay clustered in the expert tensor (DRAM row-buffer locality; moe ~108 -> ~103 ms at
    // T=16). Bit-exact: the per-token combine always sums experts in ascending index order
    // (transformer.cpp combine_fn), so the computation order cannot change any floating-point result.
    // VELTRA_MOE_LPT=1 restores the old longest-task-first order (A/B / rollback).
    static const bool lpt_order = lb::env_get("MOE_LPT") && std::atoi(lb::env_get("MOE_LPT")) != 0;
    if (ntok > 1 && lpt_order) std::stable_sort(F.order.begin(), F.order.end(), [&](int a, int b) { return ex[a].nt > ex[b].nt; });
    const bool serial_prep = ntok == 1;
    if (serial_prep) hp.run(h, 0);
    F.prep_next.store(0, std::memory_order_relaxed); F.prep_done.store(serial_prep ? ntok : 0, std::memory_order_relaxed);
    F.next_ex.store(0, std::memory_order_relaxed); F.chunks_done.store(0, std::memory_order_relaxed);

    auto ensure_sh_gu = [&]() {
        if (F.sh_qstate.load(std::memory_order_acquire) == 2) return;
        int expect = 0;
        if (F.sh_qstate.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) {
            sh_prep_slots(h, ntok, H, sh->tile_act, F.sh_slot1, F.sh_slot2, F.sh_s, F.sh_q, F.sh_xs, F.sh_A, F.sh_z, F.sh_E);
            for (int t = 0; t < ntok; t++) {
                const float gdot = dot_f16(h + (size_t)t * H, sh->router, H);
                sh->gate_sc[t] = 1.f / (1.f + std::exp(-gdot));
            }
            F.sh_qstate.store(2, std::memory_order_release);
            return;
        }
        for (int spins = 0; F.sh_qstate.load(std::memory_order_acquire) != 2;) { if (++spins < 20000) cpu_relax(); else std::this_thread::yield(); }
    };
    auto take_sh_gu = [&]() -> bool {
        if (!sh || F.sh_gu_next.load(std::memory_order_relaxed) >= sh_ngu) return false;
        const int c = F.sh_gu_next.fetch_add(1, std::memory_order_relaxed);
        if (c >= sh_ngu) return false;
        ensure_sh_gu();
        const int mat = c / sh_cg, sub = c % sh_cg;
        const LbLinear& lw = mat == 0 ? *sh->gate : *sh->up;
        const int nrb = pad_rows(lw.m) / kRowBlock;
        const int b0 = (nrb * sub) / sh_cg, b1 = (nrb * (sub + 1)) / sh_cg;
        sh_run_chunk(lw, isa, F.sh_q.data(), F.sh_A.data(), sh->tile_act ? F.sh_z.data() : nullptr,
                     F.sh_slot1, F.sh_slot2, F.sh_s, F.sh_E, ntok, b0, b1,
                     mat == 0 ? F.sh_yg.data() : F.sh_yu.data(), mat == 0 ? sh->g : sh->u);
        F.chunks_done.fetch_add(1, std::memory_order_relaxed);
        if (F.sh_gu_done.fetch_add(1, std::memory_order_acq_rel) + 1 == sh_ngu) {
            silu_mul(sh->g, sh->u, ntok * I, sh->tm);
            sh_prep_slots(sh->tm, ntok, I, sh->tile_act, F.sh_dslot1, F.sh_dslot2, F.sh_ds, F.sh_dq, F.sh_dxs, F.sh_dA, F.sh_dz, F.sh_dE);
            F.sh_ready.store(1, std::memory_order_release);
        }
        return true;
    };
    auto take_sh_dn = [&]() -> bool {
        if (!sh || F.sh_dn_next.load(std::memory_order_relaxed) >= sh_ndn) return false;
        const int c = F.sh_dn_next.fetch_add(1, std::memory_order_relaxed);
        if (c >= sh_ndn) return false;
        const int nrb = pad_rows(sh->down->m) / kRowBlock;
        const int b0 = (nrb * c) / sh_cd, b1 = (nrb * (c + 1)) / sh_cd;
        sh_run_chunk(*sh->down, isa, F.sh_dq.data(), F.sh_dA.data(), sh->tile_act ? F.sh_dz.data() : nullptr,
                     F.sh_dslot1, F.sh_dslot2, F.sh_ds, F.sh_dE, ntok, b0, b1, F.sh_yd.data(), sh->y);
        F.chunks_done.fetch_add(1, std::memory_order_relaxed);
        return true;
    };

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
        while (take_sh_gu()) {}
        if (sh && F.sh_ready.load(std::memory_order_acquire)) while (take_sh_dn()) {}
        // 2. steal chunks; leave when nothing is claimable and every expert/shared down is released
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
            if (sh) {
                if (take_sh_gu()) did = true;
                else if (F.sh_ready.load(std::memory_order_acquire)) { if (take_sh_dn()) did = true; }
                else open = true;
            }
            if (!did) {
                for (int k = 0; k < nex; k++) {
                    const int j = F.order[(wid + k) % nex];
                    if (take_gu(j)) { did = true; break; }
                    if (F.st[j].ready.load(std::memory_order_acquire)) { if (take_dn(j)) { did = true; break; } }
                    else open = true;
                }
            }
            if (did) { spins = 0; continue; }
            if (!open) break;
            if (!prefetch_some()) { if (++spins < 20000) cpu_relax(); else std::this_thread::yield(); }
        }
        while (F.chunks_done.load(std::memory_order_relaxed) < total_chunks && prefetch_some()) {}
    };
    pool.run(nthr, worker);
}

void nibble_moe_t1_fused(const ApexExpert* ex, int nex, const float* h, int H, int I, Isa isa, ThreadPool& pool, const ApexShared* sh) {
    struct NibExT1 { const LbLinear *gate, *up, *down; float *g, *u, *tm, *y; };
    const int nx = nex + (sh ? 1 : 0);
    if (nx <= 0) return;
    if (nx > 16) fail("nibble_moe_t1_fused: too many experts");
    NibExT1 list[16];
    for (int i = 0; i < nex; i++) {
        list[i] = {ex[i].gate, ex[i].up, ex[i].down, ex[i].g, ex[i].u, ex[i].tm, ex[i].y};
        ensure_nib(*list[i].gate); ensure_nib(*list[i].up); ensure_nib(*list[i].down);
    }
    if (sh) {
        list[nex] = {sh->gate, sh->up, sh->down, sh->g, sh->u, sh->tm, sh->y};
        ensure_nib(*sh->gate); ensure_nib(*sh->up); ensure_nib(*sh->down);
        const float gdot = dot_f16(h, sh->router, H);
        sh->gate_sc[0] = 1.f / (1.f + std::exp(-gdot));
    }
    const int ntile_H = H / kTileK, ntile_I = I / kTileK;
    int in_slot1[1]{}, in_slot2[1]{}, in_E = 0;
    float in_s[2]{};
    std::vector<int8_t> in_q((size_t)2 * H);
    std::vector<float> in_xs((size_t)H);
    std::vector<int32_t> in_A((size_t)2 * ntile_H);
    quant_row_n4(h, H, in_slot1, in_slot2, in_s, in_q.data(), in_xs.data(), in_A.data(), in_E);

    const int rp_I = pad_rows(I), rp_H = pad_rows(H);
    const int nrb_gu = rp_I / kRowBlock, nrb_dn = rp_H / kRowBlock;
    const int cd = std::max(1, nrb_dn / 2);
    struct alignas(64) ExDn {
        std::atomic<int> gu_done{0};
        alignas(64) std::atomic<int> ready{0};
        std::atomic<int> dn_next{0};
        int slot1[1]{}, slot2[1]{}, dE = 0;
        float ds[2]{};
    };
    ExDn st[16];
    std::vector<float> gu_yg((size_t)nx * in_E * rp_I), gu_yu((size_t)nx * in_E * rp_I), dn_yd((size_t)nx * 2 * rp_H);
    std::vector<int8_t> dq((size_t)nx * 2 * I);
    std::vector<float> dxs((size_t)nx * I);
    std::vector<int32_t> dA((size_t)nx * 2 * ntile_I);
    std::atomic<int> gu_next{0}, dn_chunks_done{0};
    const int total_gu = nx * nrb_gu, total_dn = nx * cd;
    const int nthr = pool.size();

    auto worker = [&](int wid) {
        for (int c; (c = gu_next.fetch_add(1, std::memory_order_relaxed)) < total_gu;) {
            const int k = c / nrb_gu, rb = c % nrb_gu;
            sh_run_chunk(*list[k].gate, isa, in_q.data(), in_A.data(), nullptr, in_slot1, in_slot2, in_s, in_E, 1,
                         rb, rb + 1, gu_yg.data() + (size_t)k * in_E * rp_I, list[k].g);
            sh_run_chunk(*list[k].up, isa, in_q.data(), in_A.data(), nullptr, in_slot1, in_slot2, in_s, in_E, 1,
                         rb, rb + 1, gu_yu.data() + (size_t)k * in_E * rp_I, list[k].u);
            if (st[k].gu_done.fetch_add(1, std::memory_order_acq_rel) + 1 == nrb_gu) {
                silu_mul(list[k].g, list[k].u, I, list[k].tm);
                quant_row_n4(list[k].tm, I, st[k].slot1, st[k].slot2, st[k].ds,
                             dq.data() + (size_t)k * 2 * I, dxs.data() + (size_t)k * I, dA.data() + (size_t)k * 2 * ntile_I, st[k].dE);
                st[k].ready.store(1, std::memory_order_release);
            }
        }
        int k0 = wid % nx;
        while (dn_chunks_done.load(std::memory_order_acquire) < total_dn) {
            bool did = false;
            for (int t = 0; t < nx; t++) {
                const int k = (k0 + t) % nx;
                if (st[k].ready.load(std::memory_order_acquire) &&
                    st[k].dn_next.load(std::memory_order_relaxed) < cd) {
                    const int c = st[k].dn_next.fetch_add(1, std::memory_order_relaxed);
                    if (c < cd) {
                        const int b0 = (nrb_dn * c) / cd, b1 = (nrb_dn * (c + 1)) / cd;
                        sh_run_chunk(*list[k].down, isa, dq.data() + (size_t)k * 2 * I, dA.data() + (size_t)k * 2 * ntile_I, nullptr,
                                     st[k].slot1, st[k].slot2, st[k].ds, st[k].dE, 1,
                                     b0, b1, dn_yd.data() + (size_t)k * 2 * rp_H, list[k].y);
                        dn_chunks_done.fetch_add(1, std::memory_order_acq_rel);
                        k0 = k;
                        did = true;
                        break;
                    }
                }
            }
            if (!did) cpu_relax();
        }
    };
    pool.run(nthr, worker);
}
