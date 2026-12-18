#include "aux_dump.h"
#include "lb_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace lb {

namespace {

std::vector<int> split_ints(const std::string& q) {
    std::vector<int> v;
    size_t p0 = 0;
    while (p0 < q.size()) { size_t p1 = q.find(',', p0); if (p1 == std::string::npos) p1 = q.size(); v.push_back(std::atoi(q.substr(p0, p1 - p0).c_str())); p0 = p1 + 1; }
    return v;
}

std::vector<int> read_ids(const std::string& path) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();
    std::vector<int> ids;
    for (size_t i = 0; i < s.size();) {
        if (s[i] >= '0' && s[i] <= '9') { long v = 0; while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = std::min(v * 10 + (s[i++] - '0'), 100000000L); ids.push_back((int)v); }
        else i++;
    }
    return ids;
}

void write_npy_f32(const std::string& path, const std::vector<float>& d, size_t n0, size_t n1, size_t n2) {
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(n0) + ", " + std::to_string(n1) + ", " + std::to_string(n2) + "), }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    std::ofstream o(path, std::ios::binary);
    const unsigned char magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(hdr.size() & 255), (unsigned char)(hdr.size() >> 8)};
    o.write((const char*)magic, 10);
    o.write(hdr.data(), (std::streamsize)hdr.size());
    o.write((const char*)d.data(), (std::streamsize)(d.size() * 4));
}

}  // namespace

int run_aux_dump(Transformer& model, const ModelConfig& cfg, const std::map<std::string, std::string>& a) {
    auto get = [&](const char* k, const char* d) { auto it = a.find(k); return it == a.end() ? std::string(d) : it->second; };
    const std::vector<int> Ls = split_ints(get("--dump-aux", "2,24,45"));
    const int NL = (int)Ls.size(), H = cfg.hidden_size, V = cfg.vocab_size;
    for (int L : Ls) if (L < 1 || L > cfg.num_layers) { std::fprintf(stderr, "dump-aux: L must be in 1..%d\n", cfg.num_layers); return 2; }
    const std::string prefix = get("--dump-aux-out", "");
    if (prefix.empty()) { std::fprintf(stderr, "dump-aux: --dump-aux-out PREFIX required\n"); return 2; }
    std::vector<std::string> files;
    { std::string q = get("--prompt-files", ""); size_t p0 = 0; while (p0 < q.size()) { size_t p1 = q.find(',', p0); if (p1 == std::string::npos) p1 = q.size(); files.push_back(q.substr(p0, p1 - p0)); p0 = p1 + 1; } }
    if (files.empty()) { std::fprintf(stderr, "dump-aux: --prompt-files required\n"); return 2; }
    const int n_new = std::atoi(get("--n", "150").c_str());
    model.probe_layers = Ls;   // forward() copies the residual stream of the (only) token after each listed layer into probe_x
    std::vector<float> lg(V);
    for (const std::string& pf : files) {
        std::vector<int> prompt = read_ids(pf);
        if (prompt.empty()) continue;
        const int P = (int)prompt.size();
        std::vector<int> ids = prompt, y(P, -1);
        std::vector<float> aux;
        aux.reserve((size_t)(P + n_new + 1) * NL * H);
        model.kv().len = 0;
        ForwardOpts fo; fo.greedy = false; fo.screen_ok = false;
        for (int j = 0; j < P + n_new + 1 && j < model.kv().max_seq; j++) {
            fo.logits_from = j >= P - 1 ? 0 : 1;   // T=1: logits_from 1 = none (prompt positions before the last)
            model.forward(&ids[j], 1, j, fo, lg.data());
            aux.insert(aux.end(), model.probe_x.begin(), model.probe_x.begin() + (size_t)NL * H);
            if (j >= P - 1) {
                int b = 0;
                for (int i = 1; i < V; i++) if (lg[i] > lg[b]) b = i;
                if (j == (int)y.size()) y.push_back(b); else y[j] = b;
                if (j + 1 >= (int)ids.size()) {
                    if ((int)ids.size() - P >= n_new || std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), b) != cfg.eos_token_ids.end()) break;
                    ids.push_back(b);
                }
            }
        }
        const int N = (int)ids.size();
        y.resize(N, -1);
        std::string base = prefix + "_" + pf.substr(pf.find_last_of("/\\") == std::string::npos ? 0 : pf.find_last_of("/\\") + 1);
        if (base.size() > 4 && base.compare(base.size() - 4, 4, ".ids") == 0) base.resize(base.size() - 4);
        write_npy_f32(base + ".aux.npy", aux, (size_t)N, (size_t)NL, (size_t)H);
        std::ofstream o(base + ".json");
        o << "{\"n_prompt\":" << P << ",\"layers\":[";
        for (int i = 0; i < NL; i++) o << (i ? "," : "") << Ls[i];
        o << "],\"ids\":[";
        for (int i = 0; i < N; i++) o << (i ? "," : "") << ids[i];
        o << "],\"argmax\":[";
        for (int i = 0; i < N; i++) o << (i ? "," : "") << y[i];
        o << "]}\n";
        std::fprintf(stderr, "[dump-aux] %s: prompt %d + generated %d -> %s.aux.npy\n", pf.c_str(), P, N - P, base.c_str());
    }
    model.probe_layers.clear();
    std::printf("{\"dump_aux\":\"ok\"}\n");
    return 0;
}

int run_eagle3_cache(Transformer& model, const ModelConfig& cfg, const std::map<std::string, std::string>& a) {
    auto get = [&](const char* k, const char* d) { auto it = a.find(k); return it == a.end() ? std::string(d) : it->second; };
    const std::string out_dir = get("--dump-eagle3-cache", "");
    const std::string seqs_path = get("--cache-seqs", "");
    const bool v3 = get("--v3", "0") == "1";                                // v3: also writes argmax.i32 + top_lse.f32 (full-vocab logsumexp of the teacher logits)
    const std::string d2t_path = get("--d2t-file", "");
    if (out_dir.empty() || seqs_path.empty()) {
        std::fprintf(stderr, "dump-eagle3-cache: --dump-eagle3-cache DIR and --cache-seqs PATH required\n");
        return 2;
    }
    const std::vector<int> Ls = split_ints(get("--aux-layers", "2,20,38"));
    const int NL = (int)Ls.size(), H = cfg.hidden_size, V = cfg.vocab_size;

    // Parse JSON array of integer arrays: [[1,2,...],[3,4,...]]
    std::vector<std::vector<int>> seqs;
    {
        std::ifstream in(seqs_path);
        if (!in) { std::fprintf(stderr, "dump-eagle3-cache: cannot open %s\n", seqs_path.c_str()); return 2; }
        std::stringstream ss; ss << in.rdbuf();
        std::string s = ss.str();
        int depth = 0;
        std::vector<int> cur;
        for (size_t i = 0; i < s.size();) {
            if (s[i] == '[') { depth++; if (depth == 2) cur.clear(); i++; }
            else if (s[i] == ']') { if (depth == 2 && !cur.empty()) seqs.push_back(std::move(cur)); depth--; i++; }
            else if (depth == 2 && (s[i] >= '0' && s[i] <= '9')) {
                long v = 0;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
                cur.push_back((int)v);
            } else { i++; }
        }
    }
    if (seqs.empty()) { std::fprintf(stderr, "dump-eagle3-cache: no sequences found in %s\n", seqs_path.c_str()); return 2; }

    // Optional d2t.bin -> lm_head_draft.f16 [V_draft, H]
    if (!d2t_path.empty()) {
        std::ifstream df(d2t_path, std::ios::binary | std::ios::ate);
        if (!df) { std::fprintf(stderr, "dump-eagle3-cache: cannot open d2t %s\n", d2t_path.c_str()); return 2; }
        size_t sz = (size_t)df.tellg();
        df.seekg(0);
        std::vector<uint32_t> d2t(sz / 4);
        df.read((char*)d2t.data(), (std::streamsize)(d2t.size() * 4));
        std::vector<float> row_f(H);
        std::vector<uint16_t> row_h(H);
        std::ofstream lmf(out_dir + "/lm_head_draft.f16", std::ios::binary);
        std::ofstream emf;
        if (v3) emf.open(out_dir + "/emb_draft.f16", std::ios::binary);   // v3: target embedding rows of the draft vocab (own-token feeding in the notebook)
        for (size_t i = 0; i < d2t.size(); i++) {
            model.lm_head_row((int)d2t[i], row_f.data());
            for (int j = 0; j < H; j++) row_h[j] = f32_to_f16(row_f[j]);
            lmf.write((const char*)row_h.data(), (std::streamsize)H * 2);
            if (v3) {
                model.embed_row((int)d2t[i], row_f.data());
                for (int j = 0; j < H; j++) row_h[j] = f32_to_f16(row_f[j]);
                emf.write((const char*)row_h.data(), (std::streamsize)H * 2);
            }
        }
        std::fprintf(stderr, "[eagle3-cache] wrote lm_head_draft.f16 (%zu x %d)\n", d2t.size(), H);
    }

    std::ofstream f_aux(out_dir + "/aux.f16", std::ios::binary);
    std::ofstream f_hf(out_dir + "/h_final.f16", std::ios::binary);
    std::ofstream f_emb(out_dir + "/emb.f16", std::ios::binary);
    std::ofstream f_tids(out_dir + "/top32_ids.i32", std::ios::binary);
    std::ofstream f_tlg(out_dir + "/top32_logits.f16", std::ios::binary);
    std::ofstream f_toks(out_dir + "/tok_ids.i32", std::ios::binary);
    std::ofstream f_lens(out_dir + "/seq_lens.i32", std::ios::binary);
    std::ofstream f_argmax, f_lse;
    if (v3) { f_argmax.open(out_dir + "/argmax.i32", std::ios::binary); f_lse.open(out_dir + "/top_lse.f32", std::ios::binary); }

    model.aux_layers = Ls;
    model.capture_h_final = true;
    const int chunk = std::max(1, std::atoi(get("--chunk", "128").c_str()));
    const int topk = std::max(1, std::atoi(get("--topk", "32").c_str()));   // v3: --topk 16 (default stays 32 = old cache format)
    std::vector<float> lg((size_t)chunk * V), emb_f(H);
    std::vector<uint16_t> buf_h;
    std::vector<int32_t> top_ids(topk);
    std::vector<uint16_t> top_lg(topk);
    long total_tok = 0;

    for (size_t si = 0; si < seqs.size(); si++) {
        const auto& seq = seqs[si];
        const int P = (int)seq.size();
        model.kv().len = 0;
        for (int pos = 0; pos < P; pos += chunk) {
            const int c = std::min(chunk, P - pos);
            ForwardOpts fo;
            fo.logits_from = 0;
            fo.greedy = false;
            fo.screen_ok = false;
            fo.use_res = true;
            model.forward(&seq[pos], c, pos, fo, lg.data());
            model.kv().len += c;

            // Write aux.f16 [c * NL * H]
            buf_h.resize((size_t)c * NL * H);
            for (size_t k = 0; k < buf_h.size(); k++) buf_h[k] = f32_to_f16(model.aux_rows[k]);
            f_aux.write((const char*)buf_h.data(), (std::streamsize)buf_h.size() * 2);

            // Write h_final.f16 [c * H]
            buf_h.resize((size_t)c * H);
            for (size_t k = 0; k < buf_h.size(); k++) buf_h[k] = f32_to_f16(model.h_final_rows[k]);
            f_hf.write((const char*)buf_h.data(), (std::streamsize)buf_h.size() * 2);

            // Write emb.f16 [c * H] and tok_ids.i32 [c]
            for (int t = 0; t < c; t++) {
                const int32_t tid = seq[pos + t];
                f_toks.write((const char*)&tid, 4);
                model.embed_row(tid, emb_f.data());
                for (int k = 0; k < H; k++) buf_h[k] = f32_to_f16(emb_f[k]);
                f_emb.write((const char*)buf_h.data(), (std::streamsize)H * 2);
            }

            // top-k ids + logits (+ argmax, full-vocab logsumexp in v3) per token; tokens of the chunk are processed by a small thread team
            {
                std::vector<int32_t> c_ids((size_t)c * topk), c_am((size_t)c);
                std::vector<uint16_t> c_lg((size_t)c * topk);
                std::vector<float> c_lse((size_t)c);
                const int nth = std::max(1, std::min(c, std::atoi(get("--post-threads", "12").c_str())));
                auto work = [&](int t0) {
                    using PFI = std::pair<float, int32_t>;
                    // order: higher logit first, ties -> lower id first (matches the engine argmax: first max wins)
                    auto cmp = [](const PFI& x, const PFI& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); };
                    std::vector<PFI> heap;
                    for (int t = t0; t < c; t += nth) {
                        const float* row = &lg[(size_t)t * V];
                        heap.clear();
                        for (int i = 0; i < topk; i++) heap.push_back({row[i], i});
                        std::make_heap(heap.begin(), heap.end(), cmp);   // heap.front() = the worst of the kept
                        for (int i = topk; i < V; i++) {
                            if (row[i] > heap.front().first) {   // an equal logit with a higher id never replaces (ids ascend)
                                std::pop_heap(heap.begin(), heap.end(), cmp);
                                heap.back() = {row[i], i};
                                std::push_heap(heap.begin(), heap.end(), cmp);
                            }
                        }
                        std::sort(heap.begin(), heap.end(), cmp);
                        for (int i = 0; i < topk; i++) {
                            c_ids[(size_t)t * topk + i] = heap[i].second;
                            c_lg[(size_t)t * topk + i] = f32_to_f16(heap[i].first);
                        }
                        c_am[t] = heap[0].second;
                        if (v3) {
                            const float mx = heap[0].first;
                            double z = 0.0;
                            for (int i = 0; i < V; i++) z += std::exp((double)(row[i] - mx));
                            c_lse[t] = (float)(mx + std::log(z));
                        }
                    }
                };
                std::vector<std::thread> team;
                for (int k = 1; k < nth; k++) team.emplace_back(work, k);
                work(0);
                for (auto& th : team) th.join();
                f_tids.write((const char*)c_ids.data(), (std::streamsize)c_ids.size() * 4);
                f_tlg.write((const char*)c_lg.data(), (std::streamsize)c_lg.size() * 2);
                if (v3) {
                    f_argmax.write((const char*)c_am.data(), (std::streamsize)c * 4);
                    f_lse.write((const char*)c_lse.data(), (std::streamsize)c * 4);
                }
            }
            total_tok += c;
        }
        int32_t sl = P;
        f_lens.write((const char*)&sl, 4);
        if ((si + 1) % 8 == 0 || si + 1 == seqs.size()) {
            std::fprintf(stderr, "[eagle3-cache] seq %zu/%zu (%ld tokens)\n", si + 1, seqs.size(), total_tok);
        }
    }
    model.aux_layers.clear();
    model.capture_h_final = false;
    {
        std::ofstream mf(out_dir + "/meta.json");
        mf << "{\"n_seqs\":" << seqs.size() << ",\"total_tokens\":" << total_tok
           << ",\"H\":" << H << ",\"V\":" << V << ",\"topk\":" << topk << ",\"v3\":" << (v3 ? 1 : 0) << ",\"aux_layers\":[";
        for (int i = 0; i < NL; i++) mf << (i ? "," : "") << Ls[i];
        mf << "]}\n";
    }
    std::printf("{\"eagle3_cache\":\"ok\",\"n_seqs\":%zu,\"total_tokens\":%ld}\n", seqs.size(), total_tok);
    return 0;
}

}  // namespace lb
