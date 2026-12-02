// pctest: engine-level exactness probe for the hybrid snapshot prefix cache.
//   veltra-pctest --model m.lbt --ids-file ids.txt [--chunk 512] [--threads 8] [--splits 512,1024,640,704,1000]
// Reference = cold prefill of ids[0..P-1) in chunks of `chunk` from position 0, then the last token with exact logits. Every variant must give
// bit-identical logits: (a) cold prefill with another chunk size, (b) save a snapshot at S (prefill to S in `chunk`-sized pieces), dirty the model
// with another sequence, restore, continue to P-1 in `chunk`-sized pieces.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "apex_switch.h"
#include "lbt_model.h"
#include "model_config.h"
#include "transformer.h"

using namespace lb;

static void set_env_wrap(const char* k, const char* v) { setenv(k, v, 1); }

static std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> r;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find_first_of(", \n\r", p);
        if (q == std::string::npos) q = s.size();
        if (q > p) r.push_back(std::atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return r;
}

int main(int argc, char** argv) {
    std::string model_path, ids_file, splits_s = "512,1024,640,704,1000,1011";
    int chunk = 512, threads = 8;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v; else if (k == "--ids-file") ids_file = v; else if (k == "--chunk") chunk = atoi(v.c_str());
        else if (k == "--threads") threads = atoi(v.c_str()); else if (k == "--splits") splits_s = v;
    }
    std::ifstream in(ids_file);
    std::stringstream ss; ss << in.rdbuf();
    std::vector<int> ids = parse_ints(ss.str());
    std::vector<int> splits = parse_ints(splits_s);
    const int P = (int)ids.size();
    std::fprintf(stderr, "prompt tokens %d, chunk %d\n", P, chunk);
    lb::apex_enable_product(ApexMode::Fast, set_env_wrap);   // same kernel switches as the agent server (--apex)
    LbtFile f;
    std::string err;
    if (!f.open(model_path, &err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    ModelConfig cfg;
    if (!parse_model_config(f, &cfg, &err)) { std::fprintf(stderr, "config: %s\n", err.c_str()); return 1; }
    Transformer model(f, cfg, 8192, KvMode::Int8, threads, default_isa_for(f));
    model.moe_k = apex_preset(ApexMode::Fast).moe_k;
    model.rc3_nrm = apex_preset(ApexMode::Fast).rc3_nrm;
    model.enable_exact_head();
    const int V = cfg.vocab_size;
    auto prefill = [&](const std::vector<int>& t, int from, int to, int ck) {
        ForwardOpts fo;
        model.kv().len = from;
        for (int i = from; i < to;) {   // aligned plan (as SpecDecoder::run for hybrid models): boundaries at multiples of ck
            const int c = std::min(ck - i % ck, to - i);
            fo.logits_from = c;
            model.forward(&t[i], c, i, fo, nullptr);
            model.kv().len += c;
            i += c;
        }
    };
    auto last_logits = [&](const std::vector<int>& t) {
        std::vector<float> lg(V);
        ForwardOpts fo; fo.greedy = false;
        model.forward(&t[P - 1], 1, P - 1, fo, lg.data());
        return lg;
    };
    auto cmp = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b) {
        size_t nd = 0; double mx = 0;
        for (int i = 0; i < V; i++) if (a[i] != b[i]) { nd++; mx = std::max(mx, (double)std::fabs(a[i] - b[i])); }
        std::printf("%-44s %s  (%zu of %d logits differ, max |diff| %.3g)\n", name, nd == 0 ? "BIT-IDENTICAL" : "DIFFERENT    ", nd, V, mx);
        return nd == 0;
    };
    const auto t0 = std::chrono::steady_clock::now();
    prefill(ids, 0, P - 1, chunk);
    const std::vector<float> ref = last_logits(ids);
    std::printf("reference cold prefill %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    int bad = 0;
    // another sequence to dirty the state between save and restore
    std::vector<int> other(700);
    for (size_t i = 0; i < other.size(); i++) other[i] = 1000 + (int)((i * 7919) % 30000);
    {
        prefill(ids, 0, P - 1, 64);
        bad += !cmp("cold, chunk 64 vs chunk 512", ref, last_logits(ids));
    }
    for (int S : splits) {
        if (S <= 0 || S >= P - 1) continue;
        prefill(ids, 0, S, chunk);   // chunks [0,chunk), ... , partial last one ending at S (unaligned S: chunking differs from the reference)
        HybSnapshot snap;
        if (!model.hyb_snapshot_save(&snap, S)) { std::printf("snapshot save failed at %d\n", S); bad++; continue; }
        prefill(other, 0, (int)other.size(), chunk);   // dirty DeltaNet state + KV
        if (!model.hyb_snapshot_restore(snap)) { std::printf("snapshot restore failed at %d\n", S); bad++; continue; }
        prefill(ids, S, P - 1, chunk);
        char nm[96];
        std::snprintf(nm, sizeof nm, "snapshot at %d%s, restore, continue", S, S % chunk == 0 ? " (chunk aligned)" : " (NOT aligned)");
        bad += !cmp(nm, ref, last_logits(ids));
    }
    std::printf("%s\n", bad ? "RESULT: differences found" : "RESULT: all variants bit-identical");
    return bad ? 1 : 0;
}
