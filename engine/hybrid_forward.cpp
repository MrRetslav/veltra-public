// Hybrid layer support of the Transformer (Qwen3.5 / Qwen3.6: Gated DeltaNet + gated full attention + shared expert), docs/qwen36_lbt_contract.md.
// Everything here is only reached when the model meta has `layer_types` (ModelConfig::hybrid()); the classic path in transformer.cpp is untouched.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "binary_gemv.h"
#include "cpu_topology.h"
#include "deltanet.h"
#include "lb_common.h"
#include "ops.h"
#include "pfprof.h"
#include "dgprof.h"
#include "transformer.h"

namespace lb {

namespace {
constexpr int kDnLogMax = 16;      // chains up to this many tokens keep a replay log (speculative verify chains are 2..9 tokens)
constexpr int kConvBlock = 256;    // channels per conv task

inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float softplusf(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

bool compute_dn_nt(const ModelConfig& c, bool dn_f16) {
    if (const char* e = lb::env_get("DN_NT")) return std::atoi(e) != 0;
    uint64_t n_dn = 0;
    for (int l = 0; l < c.num_layers; l++) if (l < (int)c.layer_full.size() && c.layer_full[l] == 0) n_dn++;
    const uint64_t elem_bytes = dn_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t dn_state_bytes = n_dn * (uint64_t)c.lin_v_heads * (uint64_t)c.lin_k_dim * (uint64_t)c.lin_v_dim * elem_bytes;
    static const uint64_t l3_bytes = veltra::detect_topology().l3_total_bytes;
    return (l3_bytes == 0) || (dn_state_bytes * 4ULL > l3_bytes * 3ULL);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void dn_conv_k4_avx2(float* qkv, float* lx, const float* cold, float* cnew, const float* cw,
                             int T, int Cc, int c0, int nc) {
    for (int c = 0; c < nc; c += 8) {
        const size_t ch = (size_t)c0 + c;
        __m256 w0 = _mm256_loadu_ps(cold + ch);
        __m256 w1 = _mm256_loadu_ps(cold + (size_t)Cc + ch);
        __m256 w2 = _mm256_loadu_ps(cold + (size_t)2 * Cc + ch);
        const __m256 k0 = _mm256_loadu_ps(cw + ch);
        const __m256 k1 = _mm256_loadu_ps(cw + (size_t)Cc + ch);
        const __m256 k2 = _mm256_loadu_ps(cw + (size_t)2 * Cc + ch);
        const __m256 k3 = _mm256_loadu_ps(cw + (size_t)3 * Cc + ch);
        for (int t = 0; t < T; t++) {
            float* p = qkv + (size_t)t * Cc + ch;
            const __m256 xin = _mm256_loadu_ps(p);
            if (lx) _mm256_storeu_ps(lx + (size_t)t * Cc + ch, xin);
            __m256 acc = _mm256_add_ps(_mm256_mul_ps(k0, w0), _mm256_mul_ps(k1, w1));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(k2, w2));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(k3, xin));
            _mm256_storeu_ps(p, acc);
            w0 = w1; w1 = w2; w2 = xin;
        }
        _mm256_storeu_ps(cnew + ch, w0);
        _mm256_storeu_ps(cnew + (size_t)Cc + ch, w1);
        _mm256_storeu_ps(cnew + (size_t)2 * Cc + ch, w2);
    }
}
#endif

}  // namespace

// ------------------------------------------------------------------------------------------------- loading
void Transformer::load_hybrid_layer(int i, LayerWeights& w) {
    const ModelConfig& c = cfg_;
    const std::string b = "blk." + std::to_string(i) + ".";
    auto ld = [&](const std::string& name, LbLinear* l) {
        std::string e;
        if (!load_linear(f_, name, l, &e)) fail("cannot load linear " + name + ": " + e);
    };
    w.full = c.layer_full[i] != 0;
    if (w.full) {
        int n = 0;
        for (int j = 0; j < i; j++) n += c.layer_full[j];
        w.kvl = n;
        if (c.qk_norm) { w.q_norm = f_.vec_f32(b + "q_norm"); w.k_norm = f_.vec_f32(b + "k_norm"); }
        ld(b + "q", &w.q); ld(b + "k", &w.k); ld(b + "v", &w.v); ld(b + "o", &w.o);
        const int qrows = c.num_heads * c.head_dim * (c.attn_output_gate ? 2 : 1);
        if (w.q.m != qrows || w.k.m != c.num_kv_heads * c.head_dim || w.o.n != c.num_heads * c.head_dim) fail("attention shape mismatch in layer " + std::to_string(i));
    } else {
        const int KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, H = c.hidden_size, Cc = 2 * KH * dk + VH * dv;
        ld(b + "dn.qkv", &w.dn_qkv); ld(b + "dn.z", &w.dn_z); ld(b + "dn.out", &w.dn_out);
        if (w.dn_qkv.m != Cc || w.dn_z.m != VH * dv || w.dn_out.n != VH * dv || w.dn_out.m != H) fail("DeltaNet shape mismatch in layer " + std::to_string(i));
        const TensorRef& ta = f_.get(b + "dn.a");
        const TensorRef& tb = f_.get(b + "dn.b");
        if (ta.dtype != DT_F16 || tb.dtype != DT_F16 || ta.numel() != (uint64_t)VH * H || tb.numel() != (uint64_t)VH * H) fail("bad dn.a / dn.b in layer " + std::to_string(i));
        w.dn_a = (const uint16_t*)ta.data;
        w.dn_b = (const uint16_t*)tb.data;
        const std::vector<float> conv = f_.vec_f32(b + "dn.conv");   // [C][kernel]
        if ((int)conv.size() != Cc * c.lin_conv) fail("bad dn.conv in layer " + std::to_string(i));
        w.dn_conv_t.resize(conv.size());
        for (int ch = 0; ch < Cc; ch++) for (int j = 0; j < c.lin_conv; j++) w.dn_conv_t[(size_t)j * Cc + ch] = conv[(size_t)ch * c.lin_conv + j];
        w.dn_A = f_.vec_f32(b + "dn.A_log");
        w.dn_dt = f_.vec_f32(b + "dn.dt_bias");
        w.dn_norm = f_.vec_f32(b + "dn.norm");
        if ((int)w.dn_A.size() != VH || (int)w.dn_dt.size() != VH || (int)w.dn_norm.size() != dv) fail("bad dn.A_log / dn.dt_bias / dn.norm in layer " + std::to_string(i));
        for (float& a : w.dn_A) a = -std::exp(a);   // store -exp(A_log): g = A * softplus(a + dt_bias)
        DnLayerState& st = dn_[i];
        const size_t ns = (size_t)VH * dk * dv, nc = (size_t)(c.lin_conv - 1) * Cc;
        for (int k = 0; k < 2; k++) {
            if (dn_f16_) st.S16[k].assign(ns, (uint16_t)0);
            else st.S[k].assign(ns, 0.f);
            st.conv[k].assign(nc, 0.f);
        }
        st.lx.assign((size_t)kDnLogMax * Cc, 0.f);
        st.lk.assign((size_t)kDnLogMax * KH * dk, 0.f);
        st.ld.assign((size_t)kDnLogMax * VH * dv, 0.f);
        st.la.assign((size_t)kDnLogMax * VH, 0.f);
        dn_nt_ = compute_dn_nt(c, dn_f16_);
    }
    if (c.shared_expert_inter > 0 && f_.has(b + "sh_gate")) {
        ld(b + "sh.gate", &w.sh_gate_w); ld(b + "sh.up", &w.sh_up); ld(b + "sh.down", &w.sh_down);
        const TensorRef& r = f_.get(b + "sh_gate");
        if (r.dtype != DT_F16 || r.numel() != (uint64_t)c.hidden_size) fail("bad sh_gate in layer " + std::to_string(i));
        w.sh_router = (const uint16_t*)r.data;
        if (w.sh_gate_w.m != c.shared_expert_inter || w.sh_down.m != c.hidden_size) fail("shared expert shape mismatch in layer " + std::to_string(i));
        w.shared = true;
    }
}

// ------------------------------------------------------------------------------------------------- state management
// The DeltaNet state cannot be rewound by lowering KvCache::len. Every forward writes the NEW state into the second buffer of each layer (the committed
// one stays intact) and leaves it pending; the next forward(start) decides what survives: start == end of the chain keeps all of it (buffer swap),
// start inside the chain (a speculative verify that rejected a draft) replays the first n tokens from the log, start == the chain's start discards it,
// start == 0 resets everything. Any other start is an error (the state has no snapshot there).
void Transformer::hyb_commit(int n) {
    DgScope dg_roll(DG_ROLLBACK);
    if (dgs().on) { dgs().roll_calls++; if (n < dn_pend_T_) { dgs().roll_partial++; dgs().roll_ntok += n; } }
    const ModelConfig& c = cfg_;
    const int KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, Cc = 2 * KH * dk + VH * dv, Km1 = c.lin_conv - 1;
    if (n < dn_pend_T_) {
        if (!dn_logged_) fail("hybrid state: partial rollback of a chain longer than the replay log");
        int dn_l[256], n_dn = 0;
        for (int l = 0; l < c.num_layers; l++) if (!layers_[l].full) dn_l[n_dn++] = l;
        const int grp = VH / KH;
        pool_.run(n_dn * VH, [&](int ti) {
            const int l = dn_l[ti / VH], h = ti % VH;
            DnLayerState& st = dn_[l];
            const int a = st.cur, bnew = st.cur ^ 1;
            const size_t off = (size_t)h * dk * dv;
            const int kh = h / grp;
            if (dn_f16_) {
                dn_head_replay_chain16(dk, dv, n, st.S16[a].data() + off, st.S16[bnew].data() + off,
                                       &st.lk[(size_t)kh * dk], (size_t)KH * dk,
                                       &st.ld[(size_t)h * dv], (size_t)VH * dv,
                                       &st.la[h], (size_t)VH, dn_nt_);
            } else {
                dn_head_replay_chain(dk, dv, n, st.S[a].data() + off, st.S[bnew].data() + off,
                                     &st.lk[(size_t)kh * dk], (size_t)KH * dk,
                                     &st.ld[(size_t)h * dv], (size_t)VH * dv,
                                     &st.la[h], (size_t)VH, dn_nt_);
            }
            const int c0 = (h * Cc) / VH, c1 = ((h + 1) * Cc) / VH;
            for (int j = 0; j < Km1; j++) {
                const int src = n + j;
                const float* sptr = src < Km1 ? &st.conv[a][(size_t)src * Cc] : &st.lx[(size_t)(src - Km1) * Cc];
                std::memcpy(&st.conv[bnew][(size_t)j * Cc + c0], sptr + c0, (size_t)(c1 - c0) * 4);
            }
        });
    }
    for (int l = 0; l < c.num_layers; l++) if (!layers_[l].full) dn_[l].cur ^= 1;
    dn_pos_ = dn_pend_start_ + n;
    dn_pending_ = false;
}

void Transformer::hyb_begin(int start, int T, const ForwardOpts& o) {
    if (o.draft) fail("draft (layer-skip) passes are not supported on hybrid DeltaNet models");
    const ModelConfig& c = cfg_;
    if (start == 0) {   // new sequence: zero state
        for (int l = 0; l < c.num_layers; l++) {
            if (layers_[l].full) continue;
            DnLayerState& st = dn_[l];
            if (dn_f16_) std::fill(st.S16[st.cur].begin(), st.S16[st.cur].end(), (uint16_t)0);
            else std::fill(st.S[st.cur].begin(), st.S[st.cur].end(), 0.f);
            std::fill(st.conv[st.cur].begin(), st.conv[st.cur].end(), 0.f);
        }
        dn_pos_ = 0; dn_pending_ = false;
    } else if (dn_pending_) {
        const int ps = dn_pend_start_, pt = dn_pend_T_;
        if (start == ps + pt) hyb_commit(pt);
        else if (start > ps && start < ps + pt) hyb_commit(start - ps);
        else if (start == ps) dn_pending_ = false;
        else fail("hybrid state: forward at position " + std::to_string(start) + " but the DeltaNet state is at " + std::to_string(ps) + " (+" + std::to_string(pt) + " pending)");
    }
    if (start != dn_pos_) fail("hybrid state: forward at position " + std::to_string(start) + " but the committed DeltaNet state is at " + std::to_string(dn_pos_) +
                               " (no prefix reuse / snapshot for DeltaNet models)");
    dn_pending_ = true; dn_pend_start_ = start; dn_pend_T_ = T;
    dn_logged_ = T <= kDnLogMax;
}

// ------------------------------------------------------------------------------------------------- mixers
void Transformer::hyb_mixer(int l, int T, int start, bool use_res) {
    const LayerWeights& w = layers_[l];
    const int H = cfg_.hidden_size;
    { DgScope dg_mx(DG_OVERIG); if (w.full) hyb_attention(l, T, start, use_res); else hyb_deltanet(l, T, use_res); }
    DgScope dg_rs(DG_RESID);
    for (size_t i = 0; i < (size_t)T * H; i++) x_[i] += o_[i];
}

void Transformer::hyb_deltanet(int l, int T, bool use_res) {
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
    DnLayerState& st = dn_[l];
    const int H = c.hidden_size, KH = c.lin_k_heads, VH = c.lin_v_heads, dk = c.lin_k_dim, dv = c.lin_v_dim, Kc = c.lin_conv, Km1 = Kc - 1;
    const int kd = KH * dk, vd = VH * dv, Cc = 2 * kd + vd;
    const bool logged = dn_logged_;
    hy_qkv_.resize((size_t)T * Cc); hy_z_.resize((size_t)T * vd); hy_ab_.resize((size_t)T * VH); hy_a_.resize((size_t)T * VH);
    hy_qn_.resize((size_t)T * kd); hy_y_.resize((size_t)T * vd);
    if (!logged) { hy_kn_.resize((size_t)T * kd); hy_delta_.resize((size_t)T * vd); }
    dg_switch(DG_DN_PROJ);
    {
        const LbLinear* ws[2] = {&w.dn_qkv, &w.dn_z};
        float* ys[2] = {hy_qkv_.data(), hy_z_.data()};
        linear_forward_multi(ws, 2, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    static const float kOnes[kConvBlock] = {
#define O8 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
#define O64 O8 O8 O8 O8 O8 O8 O8 O8
        O64 O64 O64 O64
#undef O64
#undef O8
    };
    float* kn = logged ? st.lk.data() : hy_kn_.data();
    float* dl = logged ? st.ld.data() : hy_delta_.data();
    const float* cold = st.conv[st.cur].data();
    float* cnew = st.conv[st.cur ^ 1].data();
    const float* cw = w.dn_conv_t.data();
    bool use_fused = false;
#if defined(__x86_64__) || defined(_M_X64)
    use_fused = (isa_ == Isa::Avx2 || isa_ == Isa::Avx512) && Km1 == 3 && (dk % 8) == 0 && (dv % 8) == 0 && dk <= kConvBlock && dv <= kConvBlock;
#endif
    if (use_fused) {
#if defined(__x86_64__) || defined(_M_X64)
        dg_switch(DG_DN_GATES);
        const float qscale = 1.f / std::sqrt((float)dk);
        float* lx = logged ? st.lx.data() : nullptr;
        pool_.run(VH + KH, [&](int ti) {
            if (ti < VH) {
                const int h = ti;
                const uint16_t* wa = w.dn_a + (size_t)h * H;
                const uint16_t* wb = w.dn_b + (size_t)h * H;
                const float ah_log = w.dn_A[h], dt_b = w.dn_dt[h];
                int t = 0;
                for (; t + 4 <= T; t += 4) {
                    float a4[4], b4[4];
                    dot_f16_x4(&h_[(size_t)t * H], (size_t)H, wa, H, a4);
                    dot_f16_x4(&h_[(size_t)t * H], (size_t)H, wb, H, b4);
                    for (int k = 0; k < 4; k++) {
                        const float av = std::exp(ah_log * softplusf(a4[k] + dt_b));
                        hy_a_[(size_t)(t + k) * VH + h] = av;
                        hy_ab_[(size_t)(t + k) * VH + h] = sigmoidf(b4[k]);
                        if (logged) st.la[(size_t)(t + k) * VH + h] = av;
                    }
                }
                for (; t < T; t++) {
                    const float* x = &h_[(size_t)t * H];
                    const float av = std::exp(ah_log * softplusf(dot_f16(x, wa, H) + dt_b));
                    hy_a_[(size_t)t * VH + h] = av;
                    hy_ab_[(size_t)t * VH + h] = sigmoidf(dot_f16(x, wb, H));
                    if (logged) st.la[(size_t)t * VH + h] = av;
                }
                const int c0 = 2 * kd + h * dv;
                dn_conv_k4_avx2(hy_qkv_.data(), lx, cold, cnew, cw, T, Cc, c0, dv);
                for (int t2 = 0; t2 < T; t2++) {
                    float* p = &hy_qkv_[(size_t)t2 * Cc + c0];
                    silu_mul(p, kOnes, dv, p);
                }
            } else {
                const int kh = ti - VH;
                const int qc0 = kh * dk, kc0 = kd + kh * dk;
                dn_conv_k4_avx2(hy_qkv_.data(), lx, cold, cnew, cw, T, Cc, qc0, dk);
                dn_conv_k4_avx2(hy_qkv_.data(), lx, cold, cnew, cw, T, Cc, kc0, dk);
                for (int t2 = 0; t2 < T; t2++) {
                    float* q = &hy_qkv_[(size_t)t2 * Cc + qc0];
                    float* k = &hy_qkv_[(size_t)t2 * Cc + kc0];
                    silu_mul(q, kOnes, dk, q);
                    silu_mul(k, kOnes, dk, k);
                    float sq = 0.f, sk = 0.f;
                    for (int i = 0; i < dk; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
                    const float iq = qscale / std::sqrt(sq + 1e-6f), ik = 1.f / std::sqrt(sk + 1e-6f);
                    float* qo = &hy_qn_[(size_t)t2 * kd + (size_t)kh * dk];
                    float* ko = kn + (size_t)t2 * kd + (size_t)kh * dk;
                    for (int i = 0; i < dk; i++) { qo[i] = q[i] * iq; ko[i] = k[i] * ik; }
                }
            }
        });
#endif
    } else {
        // gates: decay a = exp(g), g = -exp(A_log) * softplus(a_in + dt_bias); beta = sigmoid(b_in)
        dg_switch(DG_DN_GATES);
        pool_.run(T * VH, [&](int ti) {
            const int t = ti / VH, h = ti % VH;
            const float* x = &h_[(size_t)t * H];
            const float ain = dot_f16(x, w.dn_a + (size_t)h * H, H), bin = dot_f16(x, w.dn_b + (size_t)h * H, H);
            hy_a_[(size_t)t * VH + h] = std::exp(w.dn_A[h] * softplusf(ain + w.dn_dt[h]));
            hy_ab_[(size_t)t * VH + h] = sigmoidf(bin);
        });
        if (logged) {
            std::memcpy(st.lx.data(), hy_qkv_.data(), (size_t)T * Cc * 4);
            std::memcpy(st.la.data(), hy_a_.data(), (size_t)T * VH * 4);
        }
        // causal depthwise conv (state: the last Km1 inputs) + SiLU, channels in blocks, tokens sequential inside a block
        dg_switch(DG_DN_CONV);
        {
            const int cblk = T >= 16 ? kConvBlock / 2 : kConvBlock;
            const int nblk = (Cc + cblk - 1) / cblk;
            pool_.run(nblk, [&](int bi) {
                const int c0 = bi * cblk, nc = std::min(cblk, Cc - c0);
                float win[8][kConvBlock];
                for (int j = 0; j < Km1; j++) std::memcpy(win[j], cold + (size_t)j * Cc + c0, (size_t)nc * 4);
                for (int t = 0; t < T; t++) {
                    float* q = &hy_qkv_[(size_t)t * Cc + c0];
                    for (int ch = 0; ch < nc; ch++) {
                        const float xin = q[ch];
                        float acc = 0.f;
                        for (int j = 0; j < Km1; j++) acc += cw[(size_t)j * Cc + c0 + ch] * win[j][ch];
                        acc += cw[(size_t)Km1 * Cc + c0 + ch] * xin;
                        for (int j = 0; j + 1 < Km1; j++) win[j][ch] = win[j + 1][ch];
                        win[Km1 - 1][ch] = xin;
                        q[ch] = acc;
                    }
                    silu_mul(q, kOnes, nc, q);
                }
                for (int j = 0; j < Km1; j++) std::memcpy(cnew + (size_t)j * Cc + c0, win[j], (size_t)nc * 4);
            });
        }
        // q, k: L2 norm per head (eps 1e-6), q additionally * 1/sqrt(dk)
        {
            PfScope pf(PF_DN_L2); dg_switch(DG_DN_L2);
            const float qscale = 1.f / std::sqrt((float)dk);
            pool_.run(T * KH, [&](int ti) {
                const int t = ti / KH, h = ti % KH;
                const float* q = &hy_qkv_[(size_t)t * Cc + (size_t)h * dk];
                const float* k = q + kd;
                float sq = 0.f, sk = 0.f;
                for (int i = 0; i < dk; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
                const float iq = qscale / std::sqrt(sq + 1e-6f), ik = 1.f / std::sqrt(sk + 1e-6f);
                float* qo = &hy_qn_[(size_t)t * kd + (size_t)h * dk];
                float* ko = kn + (size_t)t * kd + (size_t)h * dk;
                for (int i = 0; i < dk; i++) { qo[i] = q[i] * iq; ko[i] = k[i] * ik; }
            });
        }
    }
    // gated delta rule per value head (tokens sequential: fixed arithmetic order for any T), then the gated RMSNorm with z
    dg_switch(DG_DN_RULE);
    {
        const int grp = VH / KH;
        const bool nt_state = dn_nt_;   // non-temporal stores of the new state (enabled only when total state > 75% L3)
        static const bool dn_cols = (!lb::env_get("DN_COLS") || std::atoi(lb::env_get("DN_COLS")) != 0);
        if (dn_cols && !logged && T >= 16 && dn_cols_ok(dv) && dv <= 512 && VH <= 64 && VH * (dv / 32) <= 256) {
            const int ncb = dv / 32;
            hy_o_.resize((size_t)T * vd);
            struct alignas(64) HeadDone { std::atomic<int> v; };
            HeadDone hdone[64];
            for (int h = 0; h < VH; h++) hdone[h].v.store(0, std::memory_order_relaxed);
            pool_.run(VH * ncb, [&](int ti) {
                const int h = ti / ncb, cb = ti % ncb, kh = h / grp;
                const size_t sz = (size_t)dk * dv;
                if (dn_f16_) {
                    const uint16_t* Sc = st.S16[st.cur].data() + (size_t)h * sz;
                    uint16_t* Sn = st.S16[st.cur ^ 1].data() + (size_t)h * sz;
                    dn_head_chain_cols16(dk, dv, cb * 32, cb * 32 + 32, T, Sc, Sn,
                                         &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                         kn + (size_t)kh * dk, (size_t)kd,
                                         &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                         &hy_a_[h], (size_t)VH,
                                         &hy_ab_[h], (size_t)VH,
                                         dl + (size_t)h * dv, (size_t)vd,
                                         &hy_o_[(size_t)h * dv], (size_t)vd, nt_state);
                } else {
                    const float* Sc = st.S[st.cur].data() + (size_t)h * sz;
                    float* Sn = st.S[st.cur ^ 1].data() + (size_t)h * sz;
                    dn_head_chain_cols(dk, dv, cb * 32, cb * 32 + 32, T, Sc, Sn,
                                       &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                       kn + (size_t)kh * dk, (size_t)kd,
                                       &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                       &hy_a_[h], (size_t)VH,
                                       &hy_ab_[h], (size_t)VH,
                                       dl + (size_t)h * dv, (size_t)vd,
                                       &hy_o_[(size_t)h * dv], (size_t)vd, nt_state);
                }
                if (hdone[h].v.fetch_add(1, std::memory_order_acq_rel) + 1 == ncb) {
                    float nb[512];
                    for (int t = 0; t < T; t++) {
                        const float* ob = &hy_o_[(size_t)t * vd + (size_t)h * dv];
                        float ss = 0.f;
                        for (int j = 0; j < dv; j++) ss += ob[j] * ob[j];
                        const float inv = 1.f / std::sqrt(ss / (float)dv + c.rms_norm_eps);
                        for (int j = 0; j < dv; j++) nb[j] = ob[j] * inv * w.dn_norm[j];
                        silu_mul(&hy_z_[(size_t)t * vd + (size_t)h * dv], nb, dv, &hy_y_[(size_t)t * vd + (size_t)h * dv]);
                    }
                }
            });
        } else
        pool_.run(VH, [&](int h) {
            static thread_local std::vector<float> ob, nb;
            ob.resize((size_t)T * dv); nb.resize(dv);
            const size_t sz = (size_t)dk * dv;
            const int kh = h / grp;
            if (dn_f16_) {
                const uint16_t* Sc = st.S16[st.cur].data() + (size_t)h * sz;
                uint16_t* Sn = st.S16[st.cur ^ 1].data() + (size_t)h * sz;
                dn_head_chain_cols16(dk, dv, 0, dv, T, Sc, Sn,
                                     &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                     kn + (size_t)kh * dk, (size_t)kd,
                                     &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                     &hy_a_[h], (size_t)VH,
                                     &hy_ab_[h], (size_t)VH,
                                     dl + (size_t)h * dv, (size_t)vd,
                                     ob.data(), (size_t)dv, nt_state);
            } else {
                const float* Sc = st.S[st.cur].data() + (size_t)h * sz;
                float* Sn = st.S[st.cur ^ 1].data() + (size_t)h * sz;
                dn_head_chain_cols(dk, dv, 0, dv, T, Sc, Sn,
                                   &hy_qn_[(size_t)kh * dk], (size_t)kd,
                                   kn + (size_t)kh * dk, (size_t)kd,
                                   &hy_qkv_[2 * kd + (size_t)h * dv], (size_t)Cc,
                                   &hy_a_[h], (size_t)VH,
                                   &hy_ab_[h], (size_t)VH,
                                   dl + (size_t)h * dv, (size_t)vd,
                                   ob.data(), (size_t)dv, nt_state);
            }
            for (int t = 0; t < T; t++) {
                const float* obt = ob.data() + (size_t)t * dv;
                float ss = 0.f;
                for (int j = 0; j < dv; j++) ss += obt[j] * obt[j];
                const float inv = 1.f / std::sqrt(ss / (float)dv + c.rms_norm_eps);
                for (int j = 0; j < dv; j++) nb[j] = obt[j] * inv * w.dn_norm[j];
                silu_mul(&hy_z_[(size_t)t * vd + (size_t)h * dv], nb.data(), dv, &hy_y_[(size_t)t * vd + (size_t)h * dv]);   // silu(z) * normed
            }
        });
    }
    dg_switch(DG_DN_OUT);
    linear(w.dn_out, hy_y_.data(), T, o_.data(), use_res);
}

void Transformer::hyb_attention(int l, int T, int start, bool use_res) {
    const ModelConfig& c = cfg_;
    LayerWeights& w = layers_[l];
    const int NH = c.num_heads, KVH = c.num_kv_heads, hd = c.head_dim, qd = NH * hd, kvd = KVH * hd;
    const int rd = c.rotary_dim > 0 ? c.rotary_dim : hd, half = rope_half_;
    const bool gate = c.attn_output_gate, i8 = kv_.mode == KvMode::Int8;
    if (gate) hy_qg_.resize((size_t)T * 2 * qd);
    hy_gate_.resize((size_t)T * qd);
    dg_switch(DG_AT_QKV);
    {
        const LbLinear* ws[3] = {&w.q, &w.k, &w.v};
        float* ys[3] = {gate ? hy_qg_.data() : q_.data(), k_.data(), v_.data()};
        PfScope pf(PF_AT_QKV);
        linear_forward_multi(ws, 3, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    PfScope pfp(PF_AT_PREP); dg_switch(DG_AT_PREP);
    auto prep_fn = [&](int t) {   // per token: split [q | gate], qk-norm, partial RoPE, KV write
        const int pos = start + t;
        const float* cs = &rope_cos_[(size_t)pos * half];
        const float* sn = &rope_sin_[(size_t)pos * half];
        float tmp[512];
        for (int h = 0; h < NH; h++) {
            float* qh = &q_[((size_t)t * NH + h) * hd];
            if (gate) {
                const float* src = &hy_qg_[((size_t)t * NH + h) * 2 * hd];
                std::memcpy(qh, src, (size_t)hd * 4);
                std::memcpy(&hy_gate_[((size_t)t * NH + h) * hd], src + hd, (size_t)hd * 4);
            }
            if (c.qk_norm) { rmsnorm(qh, w.q_norm.data(), hd, c.rms_norm_eps, tmp); std::memcpy(qh, tmp, (size_t)hd * 4); }
            rope_inplace(qh, rd, cs, sn);
        }
        for (int h = 0; h < KVH; h++) {
            float* kh = &k_[((size_t)t * KVH + h) * hd];
            float* vh = &v_[((size_t)t * KVH + h) * hd];
            if (c.qk_norm) { rmsnorm(kh, w.k_norm.data(), hd, c.rms_norm_eps, tmp); std::memcpy(kh, tmp, (size_t)hd * 4); }
            rope_inplace(kh, rd, cs, sn);
            const size_t slot = ((size_t)w.kvl * KVH + h) * kv_.max_seq + pos;
            if (i8) {
                const int nb = kv_.nb, bs = hd / nb;
                for (int b = 0; b < nb; b++) {
                    kv_.ks[slot * nb + b] = quantize_activations_i8(kh + b * bs, bs, bs, &kv_.k8[slot * hd + b * bs]);
                    kv_.vs[slot * nb + b] = quantize_activations_i8(vh + b * bs, bs, bs, &kv_.v8[slot * hd + b * bs]);
                }
            } else {
                std::memcpy(&kv_.kf[slot * hd], kh, (size_t)hd * 4);
                std::memcpy(&kv_.vf[slot * hd], vh, (size_t)hd * 4);
            }
        }
    };
    if (T == 1) prep_fn(0); else pool_.run(T, prep_fn);
    pfp.stop();
    dg_switch(DG_AT_CORE);
    { PfScope pf(PF_AT_CORE); attention(w.kvl, q_.data(), T, start, att_.data()); }
    PfScope pfa(PF_AT_GATE); dg_switch(DG_AT_GATE);
    if (gate) {
        auto gate_fn = [&](int t) {
            float* a = &att_[(size_t)t * qd];
            const float* g = &hy_gate_[(size_t)t * qd];
            for (int i = 0; i < qd; i++) a[i] *= sigmoidf(g[i]);
        };
        if (T == 1) gate_fn(0); else pool_.run(T, gate_fn);
    }
    pfa.stop();
    dg_switch(DG_AT_O);
    { PfScope pf(PF_AT_O); linear(w.o, att_.data(), T, o_.data(), use_res); }
    (void)kvd;
}

// o_ (routed experts, from moe_ffn) += sigmoid(h_ . sh_router) * shared_expert(h_)
void Transformer::hyb_shared_expert(const LayerWeights& w, int T, bool use_res) {
    DgScope dg_sh(DG_SHARED);
    const int H = cfg_.hidden_size, I = cfg_.shared_expert_inter;
    hy_sg_.resize((size_t)T * I); hy_su_.resize((size_t)T * I); hy_st_.resize((size_t)T * I); hy_sy_.resize((size_t)T * H);
    {
        const LbLinear* ws[2] = {&w.sh_gate_w, &w.sh_up};
        float* ys[2] = {hy_sg_.data(), hy_su_.data()};
        PfScope pf(PF_SH_GU);
        linear_forward_multi(ws, 2, isa_, h_.data(), T, ys, use_res, lscratch_, &pool_);
    }
    { PfScope pf(PF_SH_SILU); silu_mul(hy_sg_.data(), hy_su_.data(), T * I, hy_st_.data()); }
    { PfScope pf(PF_SH_DOWN); linear(w.sh_down, hy_st_.data(), T, hy_sy_.data(), use_res); }
    PfScope pfc(PF_SH_COMB);
    auto sh_comb_fn = [&](int t) {
        const float g = sigmoidf(dot_f16(&h_[(size_t)t * H], w.sh_router, H));
        float* o = &o_[(size_t)t * H];
        const float* y = &hy_sy_[(size_t)t * H];
        for (int i = 0; i < H; i++) o[i] += g * y[i];
    };
    if (T == 1) sh_comb_fn(0); else pool_.run(T, sh_comb_fn);
}

// ------------------------------------------------------------------------------------------------- prefix-cache snapshots
namespace {
// rows [0, n) of every (layer, head) block: full-stride array (stride `full` rows) <-> compact array (stride `n` rows); a row is `w` elements
template <class T> void kv_save(const T* full_arr, T* compact, size_t blocks, size_t full, size_t n, size_t w) {
    for (size_t b = 0; b < blocks; b++) std::memcpy(compact + b * n * w, full_arr + b * full * w, n * w * sizeof(T));
}
template <class T> void kv_load(T* full_arr, const T* compact, size_t blocks, size_t full, size_t n, size_t w) {
    for (size_t b = 0; b < blocks; b++) std::memcpy(full_arr + b * full * w, compact + b * n * w, n * w * sizeof(T));
}
}  // namespace

bool Transformer::hyb_snapshot_save(HybSnapshot* s, int pos) {
    if (!hybrid_ || pos <= 0 || pos > kv_.max_seq) return false;
    if (dn_pending_) hyb_commit(dn_pend_T_);   // the whole pending chain is kept: just the buffer swap
    if (dn_pos_ != pos) return false;
    const ModelConfig& c = cfg_;
    s->pos = pos; s->mode = kv_.mode; s->kv_layers = kv_.layers; s->kv_heads = kv_.kv_heads; s->head_dim = kv_.head_dim; s->nb = kv_.nb; s->max_seq = kv_.max_seq;
    s->dn_f16 = dn_f16_;
    s->S.clear(); s->S16.clear();
    if (dn_f16_) s->S16.assign(c.num_layers, AlignedVec<uint16_t>());
    else s->S.assign(c.num_layers, AlignedVec<float>());
    s->conv.assign(c.num_layers, AlignedVec<float>());
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        const DnLayerState& st = dn_[l];
        if (dn_f16_) s->S16[l] = st.S16[st.cur];
        else s->S[l] = st.S[st.cur];
        s->conv[l] = st.conv[st.cur];
    }
    const size_t blocks = (size_t)kv_.layers * kv_.kv_heads, P = (size_t)pos, hd = (size_t)kv_.head_dim, ms = (size_t)kv_.max_seq, nb = (size_t)kv_.nb;
    if (kv_.mode == KvMode::Int8) {
        s->k8.resize(blocks * P * hd); s->v8.resize(blocks * P * hd); s->ks.resize(blocks * P * nb); s->vs.resize(blocks * P * nb);
        kv_save(kv_.k8.data(), s->k8.data(), blocks, ms, P, hd);
        kv_save(kv_.v8.data(), s->v8.data(), blocks, ms, P, hd);
        kv_save(kv_.ks.data(), s->ks.data(), blocks, ms, P, nb);
        kv_save(kv_.vs.data(), s->vs.data(), blocks, ms, P, nb);
    } else {
        s->kf.resize(blocks * P * hd); s->vf.resize(blocks * P * hd);
        kv_save(kv_.kf.data(), s->kf.data(), blocks, ms, P, hd);
        kv_save(kv_.vf.data(), s->vf.data(), blocks, ms, P, hd);
    }
    return true;
}

bool Transformer::hyb_snapshot_restore(const HybSnapshot& s) {
    if (!hybrid_ || s.pos <= 0 || s.pos > kv_.max_seq) return false;
    if (s.mode != kv_.mode || s.kv_layers != kv_.layers || s.kv_heads != kv_.kv_heads || s.head_dim != kv_.head_dim || s.nb != kv_.nb || s.max_seq != kv_.max_seq) return false;
    if (s.dn_f16 != dn_f16_) return false;
    const ModelConfig& c = cfg_;
    if (dn_f16_ ? ((int)s.S16.size() != c.num_layers) : ((int)s.S.size() != c.num_layers)) return false;
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        DnLayerState& st = dn_[l];
        if (dn_f16_ ? (s.S16[l].size() != st.S16[st.cur].size()) : (s.S[l].size() != st.S[st.cur].size())) return false;
        if (s.conv[l].size() != st.conv[st.cur].size()) return false;
    }
    for (int l = 0; l < c.num_layers; l++) {
        if (layers_[l].full) continue;
        DnLayerState& st = dn_[l];
        if (dn_f16_) std::memcpy(st.S16[st.cur].data(), s.S16[l].data(), s.S16[l].size() * 2);
        else std::memcpy(st.S[st.cur].data(), s.S[l].data(), s.S[l].size() * 4);
        std::memcpy(st.conv[st.cur].data(), s.conv[l].data(), s.conv[l].size() * 4);
    }
    const size_t blocks = (size_t)kv_.layers * kv_.kv_heads, P = (size_t)s.pos, hd = (size_t)kv_.head_dim, ms = (size_t)kv_.max_seq, nb = (size_t)kv_.nb;
    if (kv_.mode == KvMode::Int8) {
        kv_load(kv_.k8.data(), s.k8.data(), blocks, ms, P, hd);
        kv_load(kv_.v8.data(), s.v8.data(), blocks, ms, P, hd);
        kv_load(kv_.ks.data(), s.ks.data(), blocks, ms, P, nb);
        kv_load(kv_.vs.data(), s.vs.data(), blocks, ms, P, nb);
    } else {
        kv_load(kv_.kf.data(), s.kf.data(), blocks, ms, P, hd);
        kv_load(kv_.vf.data(), s.vf.data(), blocks, ms, P, hd);
    }
    dn_pos_ = s.pos; dn_pending_ = false;
    kv_.len = s.pos;
    return true;
}

}  // namespace lb
