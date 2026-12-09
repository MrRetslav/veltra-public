// Tiny parity runner for Qwen4-35B-A3B: loads .lbt and dumps float32 logits for full / inc / rollback / mtp checks.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cpu_topology.h"
#include "lbt_model.h"
#include "model_config.h"
#include "platform.h"
#include "transformer.h"

namespace {
std::vector<int> read_i32(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<int> v(sz / 4);
    if (sz > 0 && std::fread(v.data(), 1, sz, f) != (size_t)sz) { std::fprintf(stderr, "short read\n"); std::exit(1); }
    std::fclose(f);
    return v;
}
void write_f32(const char* path, const float* p, size_t n) {
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path); std::exit(1); }
    std::fwrite(p, 4, n, f);
    std::fclose(f);
}
void write_i32(const char* path, const int* p, size_t n) {
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path); std::exit(1); }
    std::fwrite(p, 4, n, f);
    std::fclose(f);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <lbt> <tokens.i32> <full|inc|rollback|mtp> <f32|i8> <out.bin> [arg]\n", argv[0]);
        return 1;
    }
    const char* lbt_path = argv[1];
    const char* tok_path = argv[2];
    const std::string mode = argv[3];
    const std::string kv_s = argv[4];
    const char* out_path = argv[5];
    const int arg = argc > 6 ? std::atoi(argv[6]) : 24;

    lb::LbtFile f;
    std::string err;
    if (!f.open(lbt_path, &err)) { std::fprintf(stderr, "open fail: %s\n", err.c_str()); return 1; }
    lb::ModelConfig cfg;
    if (!lb::parse_model_config(f, &cfg, &err)) { std::fprintf(stderr, "cfg fail: %s\n", err.c_str()); return 1; }
    std::vector<int> toks = read_i32(tok_path);
    const int T = (int)toks.size(), V = cfg.vocab_size;
    const lb::KvMode kvmode = (kv_s == "f32") ? lb::KvMode::F32 : lb::KvMode::Int8;
    const int ctx = std::max(512, T + 64);
    lb::Transformer tr(f, cfg, ctx, kvmode, 4, lb::best_isa());

    if (mode == "full") {
        std::vector<float> logits((size_t)T * V);
        lb::ForwardOpts fo;
        fo.logits_from = 0;
        // Prefill in chunks of <= 512 if huge, OR single pass (T=2500 single pass matches PyTorch single pass!)
        tr.forward(toks.data(), T, 0, fo, logits.data());
        write_f32(out_path, logits.data(), logits.size());
    } else if (mode == "inc") {
        std::vector<float> logits((size_t)T * V);
        lb::ForwardOpts fo;
        fo.logits_from = 0;
        const int p0 = std::min(arg, T);
        tr.forward(toks.data(), p0, 0, fo, logits.data());
        for (int p = p0; p < T; p++) {
            tr.forward(&toks[p], 1, p, fo, &logits[(size_t)p * V]);
        }
        write_f32(out_path, logits.data(), logits.size());
    } else if (mode == "rollback") {
        // Test speculative partial rollback: prefill 20 tokens, draft/verify [20..25], then reject at offset 3 and run clean [23..31]
        std::vector<float> tmp((size_t)T * V);
        lb::ForwardOpts fo;
        fo.logits_from = 0;
        tr.forward(toks.data(), 20, 0, fo, tmp.data());
        std::vector<int> bad_chain = {toks[20], toks[21], toks[22], 999, 998, 997};
        tr.forward(bad_chain.data(), 6, 20, fo, tmp.data());
        // Partial accept first 3 tokens (20, 21, 22), continue from pos 23 cleanly:
        const int rem = T - 23;
        std::vector<float> out((size_t)rem * V);
        tr.forward(&toks[23], rem, 23, fo, out.data());
        write_f32(out_path, out.data(), out.size());
    } else if (mode == "mtp") {
        std::vector<float> logits((size_t)T * V);
        lb::ForwardOpts fo;
        fo.logits_from = 0;
        tr.forward(toks.data(), T, 0, fo, logits.data());
        const int RH = tr.resid_dim();
        std::vector<float> hc(tr.resid_buf(), tr.resid_buf() + (size_t)T * RH);
        tr.mtp_vocab = V;
        // Prefill positions 0..T-2 with next tokens toks[1..T-1]
        tr.mtp_step(hc.data(), &toks[1], T - 1, 0, 0, false, nullptr);
        // Greedy d0 from main pos T-1
        int cur_tok = 0;
        float bv = -1e30f;
        for (int v = 0; v < V; v++) if (logits[(size_t)(T - 1) * V + v] > bv) { bv = logits[(size_t)(T - 1) * V + v]; cur_tok = v; }
        std::vector<float> step_logits((size_t)3 * V);
        std::vector<int> step_ids = {cur_tok};
        std::vector<float> cur_hc(hc.begin() + (size_t)(T - 1) * RH, hc.begin() + (size_t)T * RH);
        std::vector<float> next_hc(RH);
        for (int j = 0; j < 3; j++) {
            int nid = tr.mtp_step(cur_hc.data(), &cur_tok, 1, T - 1 + j, 0, true, next_hc.data());
            tr.head_only(tr.mtp_last_logits_debug().data(), 1, &step_logits[(size_t)j * V]);
            step_ids.push_back(nid);
            cur_tok = nid;
            cur_hc.swap(next_hc);
        }
        write_f32(out_path, step_logits.data(), step_logits.size());
        std::string ids_path = std::string(out_path) + ".ids.bin";
        write_i32(ids_path.c_str(), step_ids.data(), step_ids.size());
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 1;
    }
    return 0;
}
