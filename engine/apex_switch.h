// APEX presets of veltra-gen / veltra-server / veltra.exe (Veltra 0.2.0).
//   --apex        fastest measured setting. CHANGES ANSWERS (like --pareto-max): top-5 instead of top-6 experts with the router weights of the
//                 top 6 (rc3 normalisation N = 6), EAGLE-3 drafter with the screened draft output layer, diff-tracking copy drafts (DTC).
//   --apex-exact  lossless speed-up of --pareto-max: top-6 experts, EAGLE-3 drafter with the screened draft output layer. Greedy output is
//                 token-identical to --pareto-max greedy output (drafts are only proposals; every token comes from the verify pass).
// Both presets include --pareto-max (moe-k, screened head, prefill chunk, prompt lookup) and the APEX engine features FLOW, POOLPAD, CHAIN,
// UNION, Q2KPS and batched router passes. Only variables the user did not set are filled in (VELTRA_X / LB_X given by the user win), so
// this must run before the engine is built: the features are read once (first use, or at thread pool construction).
// Threads: without --threads the pool uses the physical cores (performance cores on hybrid CPUs), never SMT siblings; no core pinning.
// Verify-cost timings: measured on the first decode and cached per machine (apex_calib.h); this is a timing table, not a model calibration.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "lb_common.h"
#include "platform.h"
#include "q2k_gemv.h"

namespace lb {

enum class ApexMode { Off = 0, Fast = 1, Exact = 2 };

struct ApexPreset {
    int moe_k;     // routed experts per token
    int rc3_nrm;   // router weight normalisation over the top-N mass (0 = off)
    bool dtc;      // diff-tracking copy drafts
};
inline ApexPreset apex_preset(ApexMode m) { return m == ApexMode::Fast ? ApexPreset{5, 6, true} : ApexPreset{6, 0, false}; }
inline const char* apex_mode_name(ApexMode m) { return m == ApexMode::Fast ? "--apex" : m == ApexMode::Exact ? "--apex-exact" : "off"; }

// Fills in the VELTRA_* variables of the preset that are not set. Returns a short description of what is on.
inline std::string apex_enable_product(ApexMode mode, void (*set_env)(const char*, const char*)) {
    auto dflt = [&](const char* key, const char* value) { if (!env_get(key)) set_env((std::string("VELTRA_") + key).c_str(), value); };
    std::string on;
    for (const char* n : {"FLOW", "POOLPAD", "CHAIN", "UNION", "Q2KPS"}) {
        const std::string key = std::string("APEX_") + n;
        dflt(key.c_str(), "1");
        const char* v = env_get(key.c_str());
        on += (on.empty() ? "" : " ") + std::string(n) + (v && std::atoi(v) != 0 ? "" : "(off)");
    }
    dflt("APEX_AUTOTHREADS", "1");   // physical (performance) cores unless --threads / LB_THREADS is given (threadpool.h)
    dflt("ROUTER_BATCH", "1");       // verify passes: router as expert chunk x all tokens (same arithmetic per logit)
    dflt("EAGLE_SCREEN", "512");     // screened draft output layer: 1-bit screen + exact int4 rerank of the top 512 rows (proposals only)
    if (mode == ApexMode::Fast) {
        dflt("APEX_EAGLE_GATE", "0");   // drafter never switches itself off
        dflt("RC3_VGATE", "0.15");      // no drafter step while > 15 % of the last 32 tokens lie outside the drafter vocabulary
        dflt("RC3_GQA", "1");           // grouped-query draft attention
        dflt("APEX_DTC", "1");
        dflt("APEX_DTC_EDGE", "1");
        on += " DTC";
    }
#if defined(__x86_64__) || defined(_M_X64)
    const char* q = env_get("APEX_Q2KPS");   // read at static initialisation, before main: apply it through the setter
    qk_set_q2ps(q && std::atoi(q) != 0);
#endif
    return on;
}

// Fills in the VELTRA_* variables of the --apex-turbo geometric 0.85^t BMASS preset that are not already set by the user.
inline void apex_enable_turbo(void (*set_env)(const char*, const char*)) {
    auto dflt = [&](const char* key, const char* value, const char* alt = nullptr) {
        if (!env_get(key) && (!alt || !env_get(alt))) set_env((std::string("VELTRA_") + key).c_str(), value);
    };
    dflt("MOE_BMASS", "1");
    dflt("BMASS_CONF", "0");
    dflt("BMASS_TAU", "0.20", "MOE_BMASS_TAU");
    dflt("BMASS_SURV", "0.85", "MOE_BMASS_SURV");
    dflt("BMASS_MINK", "4", "MOE_BMASS_MINK");
    dflt("BMASS_EDGE", "4", "MOE_BMASS_EDGE");
    dflt("BMASS_PROT", "1", "MOE_BMASS_PROT");
}

inline uint64_t apex_file_bytes(const std::string& path) { return veltra::plat::file_size_bytes(path); }

// <model without extension>.egl next to the model, "" when there is none.
inline std::string apex_find_drafter_next_to(const std::string& model_path) {
    if (model_path.empty()) return std::string();
    const size_t slash = model_path.find_last_of("/\\"), dot = model_path.find_last_of('.');
    const std::string stem = dot != std::string::npos && (slash == std::string::npos || dot > slash) ? model_path.substr(0, dot) : model_path;
    const std::string cand = stem + ".egl";
    return apex_file_bytes(cand) > 0 ? cand : std::string();
}
// The EAGLE-3 drafter: --apex-eagle FILE / VELTRA_APEX_EAGLE ("0" = none), else <model without extension>.egl next to the model. "" = none.
inline std::string apex_find_drafter(const std::string& model_path) {
    if (const char* e = env_get("APEX_EAGLE")) return std::string(e) == "0" ? std::string() : std::string(e);
    return apex_find_drafter_next_to(model_path);
}

// Memory check before a model is loaded with APEX (--apex / --apex-exact). The model file is memory-mapped: if it does not fit into the available RAM the OS pages
// weights in from disk on every token, which is 10-100x slower. Returns "" when it fits (or RAM is unknown), else a message for the user.
inline std::string apex_memory_check(const std::string& model_path, const std::string& drafter_path) {
    const uint64_t model = apex_file_bytes(model_path), drafter = apex_file_bytes(drafter_path);
    const uint64_t avail = veltra::plat::available_ram_bytes();
    if (model == 0 || avail == 0) return std::string();
    // + working memory: KV cache, activations, drafter state and buffers. Measured: --apex on Qwen3-30B-A3B (11.2 GiB file), 2,000-token
    // prompt + 128 new tokens, 4096 context: peak RSS 10.4 GiB (not every expert page is touched in one answer). The check asks for the
    // whole file + 0.5 GiB + 5 % so that a long session does not start paging; it does not block small models.
    // For Qwen4 models with a cold mmap N-gram PLE table (~20 GiB, only ~2 KB/token touched), only the hot active working set (~file - 19 GiB) needs RAM.
    uint64_t hot_model = model;
    if (model > (22ULL << 30)) {
        if (std::FILE* mf = std::fopen(model_path.c_str(), "rb")) {
            char hdr[8192];
            const size_t nr = std::fread(hdr, 1, sizeof(hdr) - 1, mf);
            hdr[nr] = '\0';
            std::fclose(mf);
            if (std::strstr(hdr, "ple_layer_ids") != nullptr) hot_model = model - (19ULL << 30);
        }
    }
    const uint64_t work = ((uint64_t)512 << 20) + hot_model / 20;
    const uint64_t need = hot_model + drafter + work;
    if (avail >= need) return std::string();
    char b[512];
    std::snprintf(b, sizeof b,
                  "not enough free memory for this model: it needs about %.1f GiB (model %.1f GiB + drafter %.2f GiB + %.1f GiB working memory), "
                  "%.1f GiB is available. Close other programs, use a smaller model, or run without APEX. Set VELTRA_APEX_MEMCHECK=0 to start anyway.",
                  need / 1073741824.0, model / 1073741824.0, drafter / 1073741824.0, work / 1073741824.0, avail / 1073741824.0);
    return b;
}

}  // namespace lb
