#include "lbt_model.h"
#include "ops.h"
#include "nibble_gemv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "lb_common.h"
#include "threadpool.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "pfprof.h"
#include "hcw_t.h"
#include "iq_gemv.h"
namespace lb {
double g_prof2_ms[4] = {0};
static const bool g_prof2_on = lb::env_get("PROFILE") != nullptr;
#define PROF2_BEGIN(v) auto v = std::chrono::steady_clock::now()
#define PROF2_END(v, k) do { if (g_prof2_on) g_prof2_ms[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v).count(); if (g_pf_on && (k) < 2) g_pf[PF_LIN_PREP + (k)] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - v).count(); } while (0)

// ------------------------------------------------------------------------ MappedFile
#ifdef _WIN32
MappedFile::~MappedFile() {
    if (data_ && heap_) VirtualFree((void*)data_, 0, MEM_RELEASE);
    veltra::plat::unmap_file(&fmap_);
}
bool MappedFile::open(const std::string& path, std::string* err) {
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { if (err) *err = "cannot open " + path; return false; }
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    // Default: read the whole file into ordinary committed memory. Streaming weights out of a file mapping
    // is ~2.4x slower for token decode on Windows (decode is memory-bound); LB_MMAP=1 keeps the mapping.
    if (!lb::env_get("MMAP")) {
        void* buf = VirtualAlloc(nullptr, (size_t)sz.QuadPart, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (buf) {
            size_t done = 0;
            bool ok = true;
            while (done < (size_t)sz.QuadPart) {
                DWORD chunk = (DWORD)std::min<size_t>((size_t)sz.QuadPart - done, 64u << 20), got = 0;
                if (!ReadFile(f, (char*)buf + done, chunk, &got, nullptr) || got == 0) { ok = false; break; }
                done += got;
            }
            if (ok) {
                CloseHandle(f);
                heap_ = true;
                data_ = (const uint8_t*)buf; size_ = (size_t)sz.QuadPart;
                return true;
            }
            VirtualFree(buf, 0, MEM_RELEASE);
        }
    }
    CloseHandle(f);
    if (!veltra::plat::map_file_ro(path, &fmap_, err)) return false;   // CreateFileMappingA + MapViewOfFile
    data_ = fmap_.data; size_ = fmap_.size;
    return true;
}
#else
MappedFile::~MappedFile() {
    if (anon_base_) { munmap(anon_base_, anon_len_); return; }
    veltra::plat::unmap_file(&fmap_);
}
bool MappedFile::open(const std::string& path, std::string* err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "cannot open " + path; return false; }
    struct stat st;
    if (fstat(fd, &st) != 0) { ::close(fd); if (err) *err = "fstat failed"; return false; }
    if (const char* ah = lb::env_get("ANON_HUGE")) {
        // opt-in: copy the file into an anonymous 2 MB-aligned THP region (madvise HUGEPAGE; LB_ANON_HUGE=2 also mlock's it). Uses file-size RAM, removes 4 KB dTLB pressure.
        const size_t sz = (size_t)st.st_size, al = (size_t)2 << 20, len = (sz + al - 1) / al * al;
        void* raw = mmap(nullptr, len + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            uint8_t* p = (uint8_t*)(((uintptr_t)raw + al - 1) & ~(uintptr_t)(al - 1));
#ifdef MADV_HUGEPAGE
            madvise(p, len, MADV_HUGEPAGE);
#endif
            size_t done = 0;
            bool ok = true;
            while (done < sz) {
                ssize_t r = pread(fd, p + done, std::min<size_t>(sz - done, (size_t)1 << 26), (off_t)done);
                if (r <= 0) { ok = false; break; }
                done += (size_t)r;
            }
            if (ok) {
                if (ah[0] == '2') mlock(p, sz);
                mprotect(p, len, PROT_READ);
                ::close(fd);
                data_ = p; size_ = sz; anon_base_ = raw; anon_len_ = len + al;
                return true;
            }
            munmap(raw, len + al);
        }
    }
    ::close(fd);
    veltra::plat::MapHints hints;
    hints.populate = lb::env_get("PREFAULT") != nullptr;   // benchmarking: map every page up front (no page faults inside the timed decode)
    // Prefetch small models only: for multi-GB MoE files (only ~top-k experts per layer are touched per token) WILLNEED would pull the
    // whole file into the page cache / working set up front. Big files fault in lazily (zero-copy mmap, RSS = touched pages).
    hints.willneed_below = (size_t)3 << 30;
    if (!veltra::plat::map_file_ro(path, &fmap_, err, hints)) return false;
    data_ = fmap_.data; size_ = fmap_.size;
    return true;
}
#endif

// ------------------------------------------------------------------------ LbtFile
bool LbtFile::open(const std::string& path, std::string* err) {
    if (!map_.open(path, err)) return false;
    if (map_.size() < sizeof(LbtHeader)) { if (err) *err = "file too small"; return false; }
    hdr_ = (const LbtHeader*)map_.data();
    // Magic: "VELTRA\0\0" (current writers) or "LITTLEBT" (legacy .lbt files); identical layout, version 1.
    const bool magic_ok = std::memcmp(hdr_->magic, "VELTRA\0\0", 8) == 0 || std::memcmp(hdr_->magic, "LITTLEBT", 8) == 0;
    if (!magic_ok || hdr_->version != 1) { if (err) *err = "not a Veltra v1 model file (.vlt / legacy .lbt)"; return false; }
    const uint8_t* base = map_.data();
    if (hdr_->meta_off + hdr_->meta_len > map_.size() || hdr_->table_off + (uint64_t)hdr_->n_tensors * sizeof(LbtEntry) > map_.size()) {
        if (err) *err = "truncated file";
        return false;
    }
    meta_json_.assign((const char*)base + hdr_->meta_off, (size_t)hdr_->meta_len);
    const LbtEntry* e = (const LbtEntry*)(base + hdr_->table_off);
    tensors_.reserve(hdr_->n_tensors * 2);
    for (uint32_t i = 0; i < hdr_->n_tensors; i++) {
        if (e[i].offset + e[i].nbytes > map_.size()) { if (err) *err = "tensor out of range"; return false; }
        TensorRef t;
        t.data = base + e[i].offset;
        t.dtype = e[i].dtype; t.ndim = e[i].ndim; t.nbytes = e[i].nbytes;
        for (int k = 0; k < 4; k++) t.shape[k] = e[i].shape[k];
        tensors_.emplace(std::string(e[i].name, strnlen(e[i].name, 96)), t);
    }
#ifndef _WIN32
    // --anon-dense (VELTRA_ANON_DENSE=1): copy only the fixed dense weights (embeddings, norms, dense/attention/DeltaNet/shared-expert/HC layers, lm_head)
    // into one anonymous 2 MB-aligned THP region (MADV_HUGEPAGE) to cut dTLB misses. Routed MoE experts and the cold N-gram PLE table stay file-mapped.
    if (const char* ad = lb::env_get("ANON_DENSE"); ad && ad[0] != '0') {
        auto is_dense = [](const std::string& n) {
            if (n.find(".ple.ngram_emb") != std::string::npos) return false;
            if (n.rfind("tokenizer", 0) == 0) return false;
            for (size_t p = n.find(".e"); p != std::string::npos; p = n.find(".e", p + 1)) {   // routed expert: ".e<digits>."
                size_t q = p + 2;
                if (q < n.size() && n[q] >= '0' && n[q] <= '9') {
                    while (q < n.size() && n[q] >= '0' && n[q] <= '9') q++;
                    if (q < n.size() && n[q] == '.') return false;
                }
            }
            return true;
        };
        const size_t al = (size_t)2 << 20;
        size_t total = 0, cnt = 0;
        for (auto& kv : tensors_) if (kv.second.nbytes && is_dense(kv.first)) { total += (size_t)((kv.second.nbytes + 4095) & ~(uint64_t)4095); cnt++; }
        const size_t len = (total + al - 1) / al * al;
        void* raw = len ? mmap(nullptr, len + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MAP_FAILED;
        if (raw != MAP_FAILED) {
            uint8_t* b = (uint8_t*)(((uintptr_t)raw + al - 1) & ~(uintptr_t)(al - 1));
#ifdef MADV_HUGEPAGE
            madvise(b, len, MADV_HUGEPAGE);
#endif
            size_t off = 0;
            for (auto& kv : tensors_) {
                TensorRef& t = kv.second;
                if (!t.nbytes || !is_dense(kv.first)) continue;
                std::memcpy(b + off, t.data, (size_t)t.nbytes);
                t.data = b + off;
                off += (size_t)((t.nbytes + 4095) & ~(uint64_t)4095);
            }
            mprotect(b, len, PROT_READ);
            const size_t rawlen = len + al;
            dense_anon_ = std::shared_ptr<void>(raw, [rawlen](void* q) { munmap(q, rawlen); });
            size_t ahp_kb = 0;
            if (FILE* sf = std::fopen("/proc/self/smaps_rollup", "r")) {
                char ln[256];
                while (std::fgets(ln, sizeof ln, sf)) { unsigned long v; if (std::sscanf(ln, "AnonHugePages: %lu kB", &v) == 1) ahp_kb = v; }
                std::fclose(sf);
            }
            std::fprintf(stderr, "anon-dense: %zu tensors, %.1f MB in anonymous THP region (AnonHugePages now %.1f MB)\n", cnt, total / 1e6, ahp_kb / 1024.0);
        } else std::fprintf(stderr, "anon-dense: mmap failed, staying file-mapped\n");
    }
#endif
    return true;
}

const TensorRef* LbtFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const TensorRef& LbtFile::get(const std::string& name) const {
    auto* t = find(name);
    if (!t) fail("missing tensor: " + name);
    return *t;
}

std::vector<float> LbtFile::vec_f32(const std::string& name) const {
    const TensorRef& t = get(name);
    uint64_t n = t.numel();
    std::vector<float> v(n);
    if (t.dtype == DT_F32) std::memcpy(v.data(), t.data, n * 4);
    else if (t.dtype == DT_F16) for (uint64_t i = 0; i < n; i++) { uint16_t h; std::memcpy(&h, t.data + 2 * i, 2); v[i] = f16_to_f32(h); }
    else if (t.dtype == DT_BF16) for (uint64_t i = 0; i < n; i++) { uint16_t h; std::memcpy(&h, t.data + 2 * i, 2); v[i] = bf16_to_f32(h); }
    else fail("vec_f32: unsupported dtype for " + name);
    return v;
}

// ------------------------------------------------------------------------ linear layers
static bool load_path(const LbtFile& f, const std::string& base, LbPath* p, std::string* err) {
    const TensorRef* ul = f.find(base + ".u_lut");
    const TensorRef* vl = f.find(base + ".vt_lut");
    if (!ul || !vl) return false;
    p->m = (int)ul->shape[0];
    p->r = (int)ul->shape[1];
    p->n = (int)vl->shape[1];
    if ((int)vl->shape[0] != p->r) { if (err) *err = "rank mismatch in " + base; return false; }
    if (ul->nbytes < packed_weight_bytes(p->m, p->r) || vl->nbytes < packed_weight_bytes(p->r, p->n)) {
        if (err) *err = "LUT tensor too small in " + base;
        return false;
    }
    p->u.rows = p->m; p->u.cols = p->r; p->u.lut_w = ul->data;
    p->vt.rows = p->r; p->vt.cols = p->n; p->vt.lut_w = vl->data;
    if (auto* ub = f.find(base + ".u_bits")) p->u.bits = (const uint64_t*)ub->data;
    if (auto* vb = f.find(base + ".vt_bits")) p->vt.bits = (const uint64_t*)vb->data;
    p->h = f.vec_f32(base + ".h");
    p->l = f.vec_f32(base + ".l");
    p->g = f.vec_f32(base + ".g");
    if ((int)p->h.size() != p->m || (int)p->l.size() != p->r || (int)p->g.size() != p->n) {
        if (err) *err = "scale vector size mismatch in " + base;
        return false;
    }
    return true;
}

// Bit-plane grid linear: <name>.gp{p}_lut (tile-major LUT8, p = 0..P-1) + <name>.gs (f16 [m, n/128] or [m, 1]).
static bool load_grid(const LbtFile& f, const std::string& name, LbLinear* out, std::string* err) {
    GridLinear& g = out->grid;
    int P = 0;
    while (P < 5 && f.has(name + ".gp" + std::to_string(P) + "_lut")) P++;
    if (P < 2 || P > 4) { if (err) *err = "grid linear " + name + ": need 2..4 planes, found " + std::to_string(P); return false; }
    const TensorRef& t0 = f.get(name + ".gp0_lut");
    if (t0.ndim != 2) { if (err) *err = "grid plane shape of " + name; return false; }
    const int m = (int)t0.shape[0], n = (int)t0.shape[1];
    if (n % kTileK != 0) { if (err) *err = "grid linear " + name + ": in_features must be a multiple of 128"; return false; }
    const int ntile = n / kTileK, rp = pad_rows(m);
    const size_t need = (size_t)ntile * rp * 16;
    for (int p = 0; p < P; p++) {
        const TensorRef& t = f.get(name + ".gp" + std::to_string(p) + "_lut");
        if (t.ndim != 2 || (int)t.shape[0] != m || (int)t.shape[1] != n || t.nbytes < need) {
            if (err) *err = "grid plane " + std::to_string(p) + " of " + name + " has the wrong shape/size";
            return false;
        }
        g.plane[p] = t.data;
    }
    const TensorRef& gst = f.get(name + ".gs");
    if (m <= 0 || gst.numel() % (uint64_t)m != 0) { if (err) *err = "grid gs shape of " + name; return false; }
    const int ng = (int)(gst.numel() / (uint64_t)m);
    if (ng == ntile) g.G = kTileK;
    else if (ng == 1) g.G = 0;
    else { if (err) *err = "grid gs of " + name + " must have n/128 or 1 columns"; return false; }
    const std::vector<float> gs = f.vec_f32(name + ".gs");
    if (g.G == kTileK) {
        g.gs_row.assign((size_t)ntile * rp, 0.f);
        for (int r = 0; r < m; r++)
            for (int t = 0; t < ntile; t++) g.gs_row[(size_t)t * rp + r] = 0.5f * gs[(size_t)r * ntile + t];
    } else {  // row scale: tiles accumulate unscaled (ones), the scale is applied once per row afterwards
        g.gs_row.assign((size_t)rp, 1.f);
        g.rscale.assign((size_t)rp, 0.f);
        for (int r = 0; r < m; r++) g.rscale[r] = 0.5f * gs[r];
    }
    g.P = P; g.ntile = ntile;
    out->m = m; out->n = n;
    if (f.has(name + ".bias")) out->bias = f.vec_f32(name + ".bias");
    return true;
}

// Track B probe: simulate a lower weight bit depth for a SUBSET of nibble tensors so the
// per-tensor-class quality cost can be measured end-to-end (NIB_BITS applies globally).  The
// value is a comma-separated list of name substrings: "dn", "hc", "attn", "shared", "ple",
// "router", "mtp".  Matched tensors take the 3-bit mask path; every other tensor stays 4-bit.
static int nib3_scope(const std::string& name) {
    static const std::string scope = lb::env_get("NIB3_SCOPE") ? lb::env_get("NIB3_SCOPE") : "";
    if (scope.empty()) return 0;
    for (size_t p = 0; p <= scope.size();) {
        size_t q = scope.find(',', p);
        if (q == std::string::npos) q = scope.size();
        if (q > p && name.find(scope.substr(p, q - p)) != std::string::npos) return 3;
        p = q + 1;
    }
    return 0;
}

// Nibble-INT4 linear: <name>.n4 (U8 [m, n], row-block-major 4096 B tiles) + <name>.gs (f16 [m, n/128]).
static bool load_nibble(const LbtFile& f, const std::string& name, LbLinear* out, std::string* err) {
    out->dbg_name = name;
    const TensorRef& t = f.get(name + ".n4");
    if (t.ndim != 2) { if (err) *err = "n4 shape of " + name; return false; }
    const int m = (int)t.shape[0], n = (int)t.shape[1];
    if (m <= 0 || n <= 0 || n % kTileK != 0) { if (err) *err = "nibble linear " + name + ": in_features must be a multiple of 128"; return false; }
    const int ntile = n / kTileK, rp = pad_rows(m);
    if (t.nbytes < (size_t)(rp / kRowBlock) * ntile * 4096) { if (err) *err = "n4 tensor of " + name + " is too small"; return false; }
    const TensorRef& gst = f.get(name + ".gs");
    if (gst.numel() != (uint64_t)m * ntile) { if (err) *err = "nibble gs of " + name + " must be [m, n/128]"; return false; }
    NibLinear& nb = out->nib;
    nb.sim_bits = nib3_scope(name);
    nb.gs_src = gst.data; nb.gs_dtype = gst.dtype; nb.rows = m;
    if (gst.dtype != DT_F16 && gst.dtype != DT_F32 && gst.dtype != DT_BF16) { if (err) *err = "nibble gs dtype of " + name; return false; }
    nb.w = t.data; nb.ntile = ntile;
    out->m = m; out->n = n;
    if (f.has(name + ".bias")) out->bias = f.vec_f32(name + ".bias");
    return true;
}

// K-quant linear: <name>.q2k|q3k|q4k (U8 [m, n/256*SB], [group of 4 rows][superblock][row][SB bytes]).
static bool load_qk(const LbtFile& f, const std::string& name, int type, const char* suffix, LbLinear* out, std::string* err) {
    const TensorRef& t = f.get(name + suffix);
    if (t.ndim != 2) { if (err) *err = std::string("qk shape of ") + name; return false; }
    const int m = (int)t.shape[0], nsb = (int)(t.shape[1] / (uint64_t)kQkSbBytes[type]);
    if (m <= 0 || m % kQkGroupRows != 0 || nsb <= 0 || (uint64_t)nsb * kQkSbBytes[type] != t.shape[1]) { if (err) *err = "qk tensor " + name + ": bad shape"; return false; }
    if (t.nbytes < (size_t)m * t.shape[1]) { if (err) *err = "qk tensor " + name + " is too small"; return false; }
    out->qk.type = type; out->qk.nsb = nsb; out->qk.w = t.data;
    out->m = m; out->n = nsb * kQkSuper;
    return true;
}

// INT3 g128 linear: <name>.i3 (U8 [m, n/256*kI3Chunk/64], stream of [row block][tile pair] chunks, see engine/i3_gemv.h).
static bool load_i3(const LbtFile& f, const std::string& name, LbLinear* out, std::string* err) {
    const TensorRef& t = f.get(name + ".i3");
    if (t.ndim != 2) { if (err) *err = "i3 shape of " + name; return false; }
    const int m = (int)t.shape[0];
    const uint64_t per_row = t.shape[1];
    if (m <= 0 || m % 64 != 0 || per_row == 0 || per_row % (kI3Chunk / 64) != 0) { if (err) *err = "i3 tensor " + name + ": bad shape"; return false; }
    const int n = (int)(per_row / (kI3Chunk / 64) * 256);
    if (t.nbytes < i3_bytes(m, n)) { if (err) *err = "i3 tensor " + name + " is too small"; return false; }
    out->i3.w = t.data; out->i3.ntile = n / kTileK;
    out->m = m; out->n = n;
    if (f.has(name + ".bias")) out->bias = f.vec_f32(name + ".bias");
    return true;
}

bool load_linear(const LbtFile& f, const std::string& name, LbLinear* out, std::string* err) {
    if (f.has(name + ".i3")) return load_i3(f, name, out, err);
    if (f.has(name + ".n4")) return load_nibble(f, name, out, err);
    if (f.has(name + ".q2k")) return load_qk(f, name, QK_Q2K, ".q2k", out, err);
    if (f.has(name + ".q3k")) return load_qk(f, name, QK_Q3K, ".q3k", out, err);
    if (f.has(name + ".q4k")) return load_qk(f, name, QK_Q4K, ".q4k", out, err);
    if (f.has(name + ".iq2xs")) return load_qk(f, name, QK_IQ2XS, ".iq2xs", out, err);
    if (f.has(name + ".iq3xxs")) return load_qk(f, name, QK_IQ3XXS, ".iq3xxs", out, err);
    if (f.has(name + ".iq4xs")) return load_qk(f, name, QK_IQ4XS, ".iq4xs", out, err);
    if (f.has(name + ".gp0_lut")) return load_grid(f, name, out, err);
    if (f.has(name)) {
        const TensorRef& t = f.get(name);
        if (t.dtype == DT_F16 && t.ndim == 2) {
            out->m = (int)t.shape[0];
            out->n = (int)t.shape[1];
            out->f16.w = (const uint16_t*)t.data;
            if (f.has(name + ".bias")) out->bias = f.vec_f32(name + ".bias");
            return true;
        }
    }
    if (!load_path(f, name + ".prim", &out->prim, err)) {
        if (err && err->empty()) *err = "no primary path for " + name;
        return false;
    }
    out->m = out->prim.m; out->n = out->prim.n;
    std::string e2;
    if (f.has(name + ".res.u_lut")) {
        if (!load_path(f, name + ".res", &out->res, err)) return false;
        if (out->res.m != out->m || out->res.n != out->n) { if (err) *err = "res/prim shape mismatch " + name; return false; }
    }
    if (f.has(name + ".bias")) out->bias = f.vec_f32(name + ".bias");
    return true;
}

void ensure_nib(const LbLinear& wl) {
    NibLinear& nb = const_cast<NibLinear&>(wl.nib);
    if (!nb.valid() || !nb.gs.empty() || !nb.gs16.empty()) return;
    const int m = nb.rows, ntile = nb.ntile, rp = pad_rows(m);
    if (nb.gs_dtype == DT_F16) {
        nb.gs16.assign((size_t)ntile * rp, (uint16_t)0);
        for (int r = 0; r < m; r++) {
            const size_t rb = (size_t)(r / kRowBlock), rr = (size_t)(r % kRowBlock);
            for (int tl = 0; tl < ntile; tl++) {
                uint16_t h;
                std::memcpy(&h, nb.gs_src + 2 * ((size_t)r * ntile + tl), 2);
                nb.gs16[(rb * ntile + tl) * 64 + rr] = h;
            }
        }
        return;
    }
    nb.gs.assign((size_t)ntile * rp, 0.f);
    for (int r = 0; r < m; r++) {
        const size_t rb = (size_t)(r / kRowBlock), rr = (size_t)(r % kRowBlock);
        for (int tl = 0; tl < ntile; tl++) {
            const size_t i = (size_t)r * ntile + tl;
            float v;
            if (nb.gs_dtype == DT_F32) std::memcpy(&v, nb.gs_src + 4 * i, 4);
            else { uint16_t h; std::memcpy(&h, nb.gs_src + 2 * i, 2); v = bf16_to_f32(h); }
            nb.gs[(rb * ntile + tl) * 64 + rr] = 0.5f * v;   // half scale: the kernels work on Z = 2S - 15A
        }
    }
}

static void ensure_path(const LbPath& cp) {
    LbPath& p = const_cast<LbPath&>(cp);
    if (!p.valid() || p.u.w512) return;
    p.w512_u.resize(packed_weight_bytes(p.m, p.r));
    repack_lut_avx512(p.u.lut_w, p.m, p.r, p.w512_u.data());
    p.w512_vt.resize(packed_weight_bytes(p.r, p.n));
    repack_lut_avx512(p.vt.lut_w, p.r, p.n, p.w512_vt.data());
    p.u.w512 = p.w512_u.data();
    p.vt.w512 = p.w512_vt.data();
}
static void ensure_grid(const LbLinear& wl, Isa isa) {
    GridLinear& g = const_cast<GridLinear&>(wl.grid);
    const int rp = pad_rows(wl.m);
    if (isa == Isa::Avx512 && g.w512[0].empty()) {
        for (int p = 0; p < g.P; p++) {
            g.w512[p].resize((size_t)g.ntile * rp * 16);
            for (int t = 0; t < g.ntile; t++) repack_lut_avx512(g.plane[p] + (size_t)t * rp * 16, wl.m, kTileK, g.w512[p].data() + (size_t)t * rp * 16);
        }
    } else if (isa == Isa::Avx2 && g.gs_avx2.empty()) {
        g.gs_avx2 = g.gs_row;
        if (g.G == kTileK)
            for (int t = 0; t < g.ntile; t++)
                for (int rb = 0; rb < rp / kRowBlock; rb++)
                    for (int s2 = 0; s2 < kRowBlock; s2++) g.gs_avx2[(size_t)t * rp + rb * kRowBlock + s2] = g.gs_row[(size_t)t * rp + rb * kRowBlock + grid_avx2_perm(s2)];
    }
}
void ensure_isa(const LbLinear& w, Isa isa) {
    if (w.is_qk() || w.is_i3()) return;
    if (w.is_nibble()) { ensure_nib(w); return; }
    if (w.is_grid()) { ensure_grid(w, isa); return; }
    if (isa != Isa::Avx512) return;
    ensure_path(w.prim);
    ensure_path(w.res);
}

// Scratch buffers are reused by every linear of every layer.  std::vector::resize() value-initialises
// (zero-fills) the newly exposed tail, so the shrink/grow pattern between differently shaped linears
// re-zeroed hundreds of KB on every call (measured: 50 us per hc.up).  These buffers are always fully
// written before they are read, so growing without ever shrinking is safe and removes the zeroing.
template <typename V>
static inline void grow_only(V& v, size_t n) { if (v.size() < n) v.resize(n); }

// Crest-factor threshold (amax/rms) above which a token's activations are quantised with TWO int8
// planes (x ~= s1*q1 + (s1/254)*q2, ~15 bit effective). LLM activations carry massive outlier channels
// that otherwise dominate the per-token int8 step; the second plane costs one extra multiply-free LUT pass.
static float g_two_plane_crest = lb::env_get("CREST") ? (float)std::atof(lb::env_get("CREST")) : 6.0f;
void set_two_plane_crest(float c) { g_two_plane_crest = c; }
float get_two_plane_crest() { return g_two_plane_crest; }

// out[t][row] (float) = sum_k sign(B[row,k]) * x[t][k], computed with int8 LUT kernels, rows <= view.rows.
static void binary_matvec_f32(const BinMatView& B, Isa isa, const float* x, int T, float* out, LinearScratch& s, ThreadPool* pool) {
    const int kp = pad_k(B.cols), rp = pad_rows(B.rows);
    const size_t lutTok = lut_bytes_per_token(kp);
    struct Plane { int t; float scale; };
    Plane planes[2 * kMaxBatch];
    int E = 0;
    PROF2_BEGIN(tp0);
    s.q.assign((size_t)2 * T * kp, 0);
    grow_only(s.luts, (size_t)2 * T * lutTok);
    grow_only(s.xs, (size_t)T * B.cols);
    // pass A (cheap, serial): decide per token whether it needs the second int8 plane and assign plane slots
    int slot1[2 * kMaxBatch], slot2[2 * kMaxBatch];
    for (int t = 0; t < T; t++) {
        const float* xt = x + (size_t)t * B.cols;
        float amax, ss;
        absmax_sumsq(xt, B.cols, &amax, &ss);
        const float rms = std::sqrt(ss / (float)B.cols);
        slot1[t] = E++;
        slot2[t] = -1;
        if (g_two_plane_crest > 0.f && amax > g_two_plane_crest * rms && amax > 0.f) slot2[t] = E++;
    }
    // pass B: quantize + build LUTs per token (independent -> spread over the pool when T > 1)
    auto prep_token = [&](int t) {
        const float* xt = x + (size_t)t * B.cols;
        int8_t* q1 = &s.q[(size_t)slot1[t] * kp];
        float s1 = quantize_activations_i8(xt, B.cols, kp, q1);
        planes[slot1[t]] = {t, s1};
        build_luts(q1, kp, &s.luts[(size_t)slot1[t] * lutTok], isa == Isa::Avx512);
        if (slot2[t] >= 0) {
            float* xs = &s.xs[(size_t)t * B.cols];
            for (int i = 0; i < B.cols; i++) xs[i] = xt[i] - (float)q1[i] * s1;
            int8_t* q2 = &s.q[(size_t)slot2[t] * kp];
            float s2 = quantize_activations_i8(xs, B.cols, kp, q2);
            planes[slot2[t]] = {t, s2};
            build_luts(q2, kp, &s.luts[(size_t)slot2[t] * lutTok], isa == Isa::Avx512);
        }
    };
    if (pool && pool->size() > 1 && T > 1) pool->run(T, prep_token);
    else for (int t = 0; t < T; t++) prep_token(t);
    PROF2_END(tp0, 0);
    PROF2_BEGIN(tp1);
    // Few row blocks (the V^T stage: rank rows x many columns) cannot keep all threads busy: split K as well and add partials.
    const int nrb = rp / kRowBlock, nthr = pool ? pool->size() : 1;
    static const int par_min_rb = lb::env_get("PAR_MIN_RB") ? std::atoi(lb::env_get("PAR_MIN_RB")) : 8;
    int ksplit = 1;
    if (isa == Isa::Avx512 && nthr > 1 && nrb < par_min_rb) ksplit = std::min(num_k_chunks(B.cols), (2 * nthr + nrb - 1) / nrb);
    const int nkc = num_k_chunks(B.cols);
    grow_only(s.acc, (size_t)E * rp * ksplit);
    for (int e0 = 0; e0 < E; e0 += kMaxBatch) {
        int c = std::min(kMaxBatch, E - e0);
        const int8_t* L = &s.luts[(size_t)e0 * lutTok];
        if (ksplit > 1) {
            pool->run(nrb * ksplit, [&](int ti) {
                const int rb = ti / ksplit, sp = ti % ksplit;
                binary_gemv(isa, B, L, c, &s.acc[((size_t)sp * E + e0) * rp], rb, rb + 1, nkc * sp / ksplit, nkc * (sp + 1) / ksplit);
            });
            continue;
        }
        int32_t* A = &s.acc[(size_t)e0 * rp];
        if (pool && nthr > 1 && nrb >= par_min_rb) {
            const int tasks = std::min(nrb, nthr * 2);
            pool->run(tasks, [&](int ti) {
                int b0 = (int)((long long)nrb * ti / tasks), b1 = (int)((long long)nrb * (ti + 1) / tasks);
                binary_gemv(isa, B, L, c, A, b0, b1);
            });
        } else {
            binary_gemv(isa, B, L, c, A);
        }
    }
    PROF2_END(tp1, 1);
    PROF2_BEGIN(tp2);
    std::fill(out, out + (size_t)T * B.rows, 0.f);
    for (int e = 0; e < E; e++) {
        const int32_t* a = &s.acc[(size_t)e * rp];
        float* o = out + (size_t)planes[e].t * B.rows;
        const float sc = planes[e].scale;
        if (ksplit == 1) {
            vec_acc_i32(o, a, sc, B.rows);
        } else {
            for (int i = 0; i < B.rows; i++) {
                int32_t v = a[i];
                for (int sp = 1; sp < ksplit; sp++) v += s.acc[((size_t)sp * E + e) * rp + i];
                o[i] += (float)v * sc;
            }
        }
    }
    PROF2_END(tp2, 2);
}

static void path_forward_chunk(const LbPath& p, Isa isa, const float* x, int T, float* y, LinearScratch& s, ThreadPool* pool) {
    // stage 1: z = V_b^T (g * x)
    s.y.resize((size_t)T * p.n);
    for (int t = 0; t < T; t++) vec_mul(x + (size_t)t * p.n, p.g.data(), p.n, &s.y[(size_t)t * p.n]);
    std::vector<float> z((size_t)T * p.r);
    binary_matvec_f32(p.vt, isa, s.y.data(), T, z.data(), s, pool);
    for (int t = 0; t < T; t++) vec_mul_inplace(&z[(size_t)t * p.r], p.l.data(), p.r);
    // stage 2: y += h * U_b z
    std::vector<float> u((size_t)T * p.m);
    binary_matvec_f32(p.u, isa, z.data(), T, u.data(), s, pool);
    for (int t = 0; t < T; t++) vec_mad(y + (size_t)t * p.m, &u[(size_t)t * p.m], p.h.data(), p.m);
}

// Grid linears sharing one input (q/k/v, gate/up) for up to kMaxBatch tokens: ONE int8 quantisation (+ optional second residual
// plane) and ONE LUT build per token serve all P weight planes, all tiles and all `nw` linears, and the whole group is a single
// parallel region. Activation planes ("slots", E <= 2*kMaxBatch) go through the fused kernel in chunks of <= kMaxBatch; each
// result row is later combined per token as sum_e scale_e * yE[e][r].
// Debug oracle (LB_GRID_FLOATACT=1): float activations, no int8 quantisation: y = W_hat x straight from the planes.
static void grid_forward_float_debug(const LbLinear& w, const float* x, int T, float* y, ThreadPool* pool) {
    const GridLinear& g = w.grid;
    const int m = w.m, n = w.n, rp = pad_rows(m);
    auto run = [&](int rb) {
        for (int i = 0; i < kRowBlock; i++) {
            const int r = rb * kRowBlock + i;
            if (r >= m) break;
            for (int t = 0; t < T; t++) {
                const float* xt = x + (size_t)t * n;
                double acc = 0.0;
                for (int tile = 0; tile < g.ntile; tile++) {
                    double ts = 0.0;
                    for (int c = 0; c < kTileK; c++) {
                        const int grp = c >> 2, pr = grp >> 1;
                        double q = 0.0;
                        for (int p = 0; p < g.P; p++) {
                            const uint8_t b = g.plane[p][(size_t)tile * rp * 16 + (size_t)rb * 1024 + (size_t)pr * 64 + i];
                            const int bit = (b >> (4 * (grp & 1) + (c & 3))) & 1;
                            q += std::ldexp((double)(2 * bit - 1), g.P - 2 - p);
                        }
                        ts += q * xt[tile * kTileK + c];
                    }
                    acc += ts * (double)(g.gs_row[(g.G == kTileK ? (size_t)tile * rp : 0) + r]) * (g.G == kTileK ? 2.0 : 1.0);
                }
                if (g.G == 0) acc *= (double)g.rscale[r] * 2.0;
                y[(size_t)t * m + r] = (float)acc;
            }
        }
    };
    const int nrb = rp / kRowBlock;
    if (pool && pool->size() > 1) pool->run(nrb, run); else for (int rb = 0; rb < nrb; rb++) run(rb);
}

static void grid_forward_multi(const LbLinear* const* ws, int nw, Isa isa, const float* x, int T, float* const* ys, LinearScratch& s, ThreadPool* pool) {
    static const bool dbg_float = lb::env_get("GRID_FLOATACT") != nullptr;
    if (dbg_float) { for (int i = 0; i < nw; i++) grid_forward_float_debug(*ws[i], x, T, ys[i], pool); return; }
    const int n = ws[0]->n, ntile = ws[0]->grid.ntile;
    const bool l512 = isa == Isa::Avx512;
    float slot_scale[2 * kMaxBatch];
    int slot1[kMaxBatch], slot2[kMaxBatch], E = 0;
    PROF2_BEGIN(tp0);
    grow_only(s.q, (size_t)2 * T * n);
    grow_only(s.xs, (size_t)T * n);
    for (int t = 0; t < T; t++) {
        float amax, ss;
        absmax_sumsq(x + (size_t)t * n, n, &amax, &ss);
        const float rms = std::sqrt(ss / (float)n);
        slot1[t] = E++;
        slot2[t] = -1;
        if (g_two_plane_crest > 0.f && amax > g_two_plane_crest * rms && amax > 0.f) slot2[t] = E++;
    }
    size_t yoff[8];
    size_t ytot = 0;
    for (int i = 0; i < nw; i++) { yoff[i] = ytot; ytot += (size_t)E * pad_rows(ws[i]->m); }
    grow_only(s.luts, (size_t)E * ntile * kTileLutBytes);
    grow_only(s.yE, ytot);
    // LUT slot layout: chunk c0 (first activation plane e0, size cs): [tile][e - e0][1024 B]
    auto build_slot = [&](int e, const int8_t* q) {
        const int e0 = e - e % kMaxBatch, cs = std::min(kMaxBatch, E - e0);
        int8_t* base = &s.luts[(size_t)e0 * ntile * kTileLutBytes];
        for (int t = 0; t < ntile; t++) build_luts(q + (size_t)t * kTileK, kTileK, base + ((size_t)t * cs + (e - e0)) * kTileLutBytes, l512);
    };
    auto prep_token = [&](int t) {
        const float* xt = x + (size_t)t * n;
        int8_t* q1 = &s.q[(size_t)slot1[t] * n];
        const float s1 = quantize_activations_i8(xt, n, n, q1);
        slot_scale[slot1[t]] = s1;
        build_slot(slot1[t], q1);
        if (slot2[t] >= 0) {
            float* xs = &s.xs[(size_t)t * n];
            for (int i = 0; i < n; i++) xs[i] = xt[i] - (float)q1[i] * s1;
            int8_t* q2 = &s.q[(size_t)slot2[t] * n];
            slot_scale[slot2[t]] = quantize_activations_i8(xs, n, n, q2);
            build_slot(slot2[t], q2);
        }
    };
    if (pool && pool->size() > 1 && T > 1 && (size_t)T * n >= 8192) pool->run(T, prep_token);
    else for (int t = 0; t < T; t++) prep_token(t);
    PROF2_END(tp0, 0);
    PROF2_BEGIN(tp1);
    GridView gv[8];
    int totrb = 0;
    for (int i = 0; i < nw; i++) {
        const GridLinear& g = ws[i]->grid;
        const int rp = pad_rows(ws[i]->m);
        gv[i].rows = ws[i]->m; gv[i].ntile = ntile; gv[i].P = g.P;
        for (int p = 0; p < g.P; p++) gv[i].w[p] = l512 ? g.w512[p].data() : g.plane[p];
        gv[i].gs = isa == Isa::Avx2 ? g.gs_avx2.data() : g.gs_row.data();
        gv[i].gs_stride = g.G == kTileK ? (size_t)rp : 0;
        totrb += rp / kRowBlock;
    }
    const int nthr = pool ? pool->size() : 1;
    // tasks: runs of `gran` row blocks of one linear (about 2 tasks per thread over the whole group)
    const int gran = nthr > 1 ? std::max(1, totrb / (2 * nthr)) : 1 << 20;
    int task_lin[256], task_b0[256], task_b1[256], nt = 0;
    for (int i = 0; i < nw; i++) {
        const int nrb = pad_rows(ws[i]->m) / kRowBlock;
        for (int b0 = 0; b0 < nrb && nt < 256; b0 += gran) { task_lin[nt] = i; task_b0[nt] = b0; task_b1[nt] = std::min(nrb, b0 + gran); nt++; }
    }
    auto task = [&](int ti) {
        const int li = task_lin[ti], b0 = task_b0[ti], b1 = task_b1[ti];
        const LbLinear& w = *ws[li];
        const GridLinear& g = w.grid;
        const int m = w.m, rp = pad_rows(m);
        float* yE = &s.yE[yoff[li]];
        for (int e0 = 0; e0 < E; e0 += kMaxBatch) {
            const int cs = std::min(kMaxBatch, E - e0);
            grid_gemv(isa, gv[li], &s.luts[(size_t)e0 * ntile * kTileLutBytes], cs, yE + (size_t)e0 * rp, b0, b1);
        }
        const float* rsc = g.rscale.empty() ? nullptr : g.rscale.data();
        const int r0 = b0 * kRowBlock, r1 = std::min(m, b1 * kRowBlock);
        for (int t = 0; t < T; t++) {
            float* o = ys[li] + (size_t)t * m;
            const float* a = yE + (size_t)slot1[t] * rp;
            const float s1 = slot_scale[slot1[t]];
            if (slot2[t] < 0) {
                for (int r = r0; r < r1; r++) o[r] = s1 * a[r];
            } else {
                const float* b = yE + (size_t)slot2[t] * rp;
                const float s2 = slot_scale[slot2[t]];
                for (int r = r0; r < r1; r++) o[r] = s1 * a[r] + s2 * b[r];
            }
            if (rsc) for (int r = r0; r < r1; r++) o[r] *= rsc[r];
        }
    };
    if (nt > 1 && pool) pool->run(nt, task); else for (int i = 0; i < nt; i++) task(i);
    PROF2_END(tp1, 1);
}

// ---- nibble-INT4 linears: same activation handling as grid_forward_multi (int8 per token, optional second residual plane), but ONE
// pass over each row block serves all slots and there are no LUTs. yE[e][r] = sum_t gs*(S - 7.5*A) (nibble_gemv.h), combined per token below.
// Per-128-column activation scales (LB_NIB_ACT=tile, like llama.cpp's block-wise q8): ONE int8 slot per token, scale per tile folded into the
// group scale inside the kernel; no second residual plane needed (the outlier only coarsens its own tile).
static bool g_nib_act_tile = lb::env_get("NIB_ACT") && std::string(lb::env_get("NIB_ACT")) == "tile";
void set_nibble_act_tile(bool on) { g_nib_act_tile = on; }
bool get_nibble_act_tile() { return g_nib_act_tile; }

int sub_tokens() {
    static const int v = lb::env_get("SUBTOK") ? std::max(1, std::min(kMaxSub, std::atoi(lb::env_get("SUBTOK")))) : 64;
    return v;
}

// DIAGNOSTIC (VELTRA_NIBPATH=1): which nibble dispatch path single-linear calls take, and how many
// tasks each path launches.  Pure counters; the destructor prints one line at exit.  Not used in production.
namespace {
inline double nib_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct NibPathDiag {
    long splitk = 0, splitk_tasks = 0, rbstatic = 0, rbstatic_tasks = 0, generic = 0, generic_tasks = 0, small_m = 0;
    // hc.down [256 x 8192] / hc.up [8192 x 256]: total call time vs time inside pool->run.
    long hc_calls[2] = {0, 0};
    double hc_tot[2] = {0, 0}, hc_run[2] = {0, 0};
    bool on() const { static const bool b = lb::env_get("NIBPATH") != nullptr; return b; }
    int which(int nw, int m, int n) const {
        if (!on() || nw != 1) return -1;
        if (m == 256 && n == 8192) return 0;
        if (m == 8192 && n == 256) return 1;
        return -1;
    }
    ~NibPathDiag() {
        if (!on()) return;
        std::fprintf(stderr, "NIBPATH splitk=%ld/%ld rbstatic=%ld/%ld generic=%ld/%ld small_m_calls=%ld\n",
                     splitk, splitk_tasks, rbstatic, rbstatic_tasks, generic, generic_tasks, small_m);
        const char* nm[2] = {"hc.down[256x8192]", "hc.up[8192x256]"};
        for (int i = 0; i < 2; i++) {
            const double per = hc_calls[i] ? hc_tot[i] / hc_calls[i] : 0.0;
            const double perr = hc_calls[i] ? hc_run[i] / hc_calls[i] : 0.0;
            std::fprintf(stderr, "NIBHC %-18s calls=%ld total=%.1fms per_call=%.1fus run_per_call=%.1fus serial=%.1fus\n",
                         nm[i], hc_calls[i], hc_tot[i], per * 1000.0, perr * 1000.0, (per - perr) * 1000.0);
        }
    }
} g_nibpath;
// Adds the call's wall time to the shape's accumulator on every return path.
struct NibShapeGuard {
    int w; double t0; bool on;
    explicit NibShapeGuard(int w_) : w(w_), t0(w_ >= 0 ? nib_now_ms() : 0.0), on(w_ >= 0) {}
    ~NibShapeGuard() { if (on) { g_nibpath.hc_calls[w]++; g_nibpath.hc_tot[w] += nib_now_ms() - t0; } }
    double mark() const { return on ? nib_now_ms() : 0.0; }
};
}  // namespace


struct NibT {
    struct E { int m, n, nw, tb; long calls; double tab, tprep, trun, tred, ttot; };
    E e[24]; int ne = 0; bool on = false;
    NibT() { const char* v = std::getenv("VELTRA_NIBT"); on = v && *v == '1'; }
    E* get(int m, int n, int nw, int tb) { for (int i = 0; i < ne; i++) if (e[i].m == m && e[i].n == n && e[i].nw == nw && e[i].tb == tb) return &e[i]; if (ne >= 24) return &e[23]; e[ne] = E{m, n, nw, tb, 0, 0, 0, 0, 0, 0}; return &e[ne++]; }
    ~NibT() { if (!on) return; for (int i = 0; i < ne; i++) { const E& x = e[i]; if (!x.calls) continue; std::fprintf(stderr, "NIBT m=%d n=%d nw=%d Tb=%d calls=%ld  us/call: abs %.1f prep %.1f run %.1f reduce %.1f total %.1f\n", x.m, x.n, x.nw, x.tb, x.calls, 1e3 * x.tab / x.calls, 1e3 * x.tprep / x.calls, 1e3 * x.trun / x.calls, 1e3 * x.tred / x.calls, 1e3 * x.ttot / x.calls); } }
} g_nibt;
static inline int nibt_tb(int T) { return T <= 2 ? T : T <= 8 ? 8 : T <= 16 ? 16 : 99; }
static void nibble_forward_multi(const LbLinear* const* ws, int nw, Isa isa, const float* x, int T, float* const* ys, LinearScratch& s, ThreadPool* pool) {
    const int n = ws[0]->n, ntile = ws[0]->n / kTileK;
    static const int qpad_on = lb::env_get("QPAD") ? std::atoi(lb::env_get("QPAD")) : 1;
    const size_t qs = (size_t)n + ((qpad_on && n % 1024 == 0) ? 64 : 0);   // slot stride of s.q: not a multiple of 4096 so the T slots of a tile spread over L1 sets
    const bool tile_act = g_nib_act_tile || s.tile_act;
    const int hcw = g_nibpath.which(nw, ws[0]->m, n);
    NibShapeGuard hcguard(T <= 4 ? hcw : -1);   // decode only; prefill T=512 dominates otherwise
    float slot_scale[2 * kMaxSub];
    int slot1[kMaxSub], slot2[kMaxSub], E = 0;
    const bool nt_on = g_nibt.on; const double nt0 = nt_on ? nib_now_ms() : 0.0; double nt_ab = 0, nt_pr = 0, nt_run = 0, nt_red = 0;
#ifdef HCW_TIMERS
    int hcw_base = -1;
    if (g_hcw.ctx == 2 && nw == 1 && ws[0]->n == 8192 && ws[0]->m == 256) hcw_base = 10;
    else if (g_hcw.ctx == 2 && nw == 1 && ws[0]->n == 256 && ws[0]->m == 8192) hcw_base = 20;
    else if (g_hcw.ctx == 1 && nw == 2) hcw_base = 30;
    else if (g_hcw.ctx == 1 && nw == 1) hcw_base = 40;
#endif
    HCW_T0(hn0);
    PROF2_BEGIN(tp0);
    grow_only(s.q, (size_t)2 * T * qs);
    grow_only(s.xs, (size_t)T * n);
    // Sparse outlier residual (VELTRA_OUTL=c): elements above c*rms are removed from the int8 plane (scale from the remaining max) and applied in float
    // against the dequantised weight columns after the GEMM.  Replaces the second dense int8 GEMM plane (CREST) for tokens with <= olcap outliers.
    static const float outl_c = lb::env_get("OUTL") ? (float)std::atof(lb::env_get("OUTL")) : 0.f;
    bool outl_ok = outl_c > 0.f && !tile_act && isa == Isa::Avx2 && !lb::env_get("NIB_BITS");
    for (int i = 0; outl_ok && i < nw; i++) if (ws[i]->is_i3() || ws[i]->nib.ntile == 0 || ws[i]->nib.sim_bits != 0) outl_ok = false;
    const int olcap = std::max(16, n / 16);
    if (outl_ok) { grow_only(s.ol_idx, (size_t)T * olcap); grow_only(s.ol_val, (size_t)T * olcap); grow_only(s.ol_n, (size_t)T); }
    // Round 72: abs/crest scan, int8 quantisation and tile sums of every token run in ONE parallel region (was: serial absmax scan over all T tokens, then a
    // second region for the quantisation).  Slot layout: slot1[t] = t, second planes (crest tokens, rare) are appended in token order -> per-slot data and
    // arithmetic are unchanged, so results are bit-identical.
    std::atomic<int> n_plane2{0};   // second-plane slots T, T+1, ... are handed out in arrival order (per-slot data/arithmetic does not depend on the slot number)
    if (tile_act) {
        for (int t = 0; t < T; t++) { slot1[t] = E++; slot2[t] = -1; }
    } else {
        for (int t = 0; t < T; t++) { slot1[t] = E++; slot2[t] = -1; }
    }
    grow_only(s.acc, (size_t)(tile_act ? E : 2 * T) * ntile);
    if (tile_act) grow_only(s.z, (size_t)E * ntile);
    int32_t* A = s.acc.data();
    static const int hcw_ts = lb::env_get("HCW_TS") ? std::atoi(lb::env_get("HCW_TS")) : 1;
    auto tile_sums = [&](int e) {
        const int8_t* qe = &s.q[(size_t)e * qs];
        if (hcw_ts && kTileK == 128) { tile_sums_i8(qe, ntile, A + (size_t)e * ntile); return; }
        for (int tl = 0; tl < ntile; tl++) {
            int32_t a = 0;
            for (int c = 0; c < kTileK; c++) a += qe[tl * kTileK + c];
            A[(size_t)e * ntile + tl] = a;
        }
    };
    auto prep_token = [&](int t) {
        if (s.pre_fn) s.pre_fn(s.pre_ctx, t);
        const float* xt = x + (size_t)t * n;
        int8_t* q1 = &s.q[(size_t)slot1[t] * qs];
        if (tile_act) {
            float* sc = &s.z[(size_t)slot1[t] * ntile];
            for (int tl = 0; tl < ntile; tl++) {
                int32_t a = 0;
                sc[tl] = quantize_tile_i8(xt + (size_t)tl * kTileK, kTileK, q1 + (size_t)tl * kTileK, &a);
                A[(size_t)slot1[t] * ntile + tl] = a;
            }
            slot_scale[slot1[t]] = 1.f;
            return;
        }
        float amax, ss;
#ifdef HCW_TIMERS
        HCW_T0(hp_a);
#endif
        absmax_sumsq(xt, n, &amax, &ss);
#ifdef HCW_TIMERS
        if (hcw_base == 10) HCW_ADD(T, 50, hp_a);
        HCW_T0(hp_b);
#endif
        const float rms = std::sqrt(ss / (float)n);
        if (outl_ok) {
            s.ol_n[t] = 0;
            float thr = outl_c * rms;
            if (amax > thr && amax > 0.f) {
                int32_t* oi = &s.ol_idx[(size_t)t * olcap]; float* ov = &s.ol_val[(size_t)t * olcap];
                int cnt = 0; float a2 = 0.f, ss2 = 0.f;
                for (int it = 0; it < 3; it++) {   // threshold refinement: rms of the REMAINING elements sets the next threshold (rows with a few massive activations)
                    cnt = outlier_scan(xt, n, thr, olcap, oi, ov, &a2, &ss2);
                    if (cnt < 0) break;
                    const float thr2 = outl_c * std::sqrt(ss2 / (float)std::max(1, n - cnt));
                    if (!(a2 > thr2 && thr2 < thr * 0.97f)) break;
                    thr = thr2;
                }
                if (cnt >= 0) {
#ifdef HCW_TIMERS
                    if (hcw_base == 10) { HCW_ADD(T, 54, hp_b); }
#endif
                    const float sc = (hcw_ts && kTileK == 128 && (n & 127) == 0)
                                         ? quantize_activations_i8_amax_ts(xt, n, q1, a2, A + (size_t)slot1[t] * ntile)
                                         : quantize_activations_i8_amax(xt, n, n, q1, a2);   // outliers saturate to +-127: the residual below is what the int8 plane misses
                    slot_scale[slot1[t]] = sc;
                    for (int c = 0; c < cnt; c++) ov[c] -= (float)q1[oi[c]] * sc;
                    if (!(hcw_ts && kTileK == 128 && (n & 127) == 0)) tile_sums(slot1[t]);
#ifdef HCW_TIMERS
                    if (hcw_base == 10) { HCW_ADD(T, 55, hp_b); }
#endif
                    s.ol_n[t] = cnt;
                    return;
                }
            }
        }
#ifdef HCW_TIMERS
        if (hcw_base == 10) { HCW_ADD(T, 51, hp_b); }
        HCW_T0(hp_c);
#endif
        if (hcw_ts && kTileK == 128 && (n & 127) == 0) {
            slot_scale[slot1[t]] = quantize_activations_i8_amax_ts(xt, n, q1, amax, A + (size_t)slot1[t] * ntile);
        } else {
            slot_scale[slot1[t]] = quantize_activations_i8_amax(xt, n, n, q1, amax);
            tile_sums(slot1[t]);
        }
#ifdef HCW_TIMERS
        if (hcw_base == 10) { HCW_ADD(T, 53, hp_d); }
#endif
        if (g_two_plane_crest > 0.f && amax > g_two_plane_crest * rms && amax > 0.f) {
            const int e2 = T + n_plane2.fetch_add(1, std::memory_order_relaxed);
            slot2[t] = e2;
            float* xs = &s.xs[(size_t)t * n];
            for (int i = 0; i < n; i++) xs[i] = xt[i] - (float)q1[i] * slot_scale[slot1[t]];
            int8_t* q2 = &s.q[(size_t)e2 * qs];
            slot_scale[e2] = quantize_activations_i8(xs, n, n, q2);
            tile_sums(e2);
        }
    };
    if (pool && pool->size() > 1 && T > 1 && (size_t)T * n >= 8192) pool->run(T, prep_token);
    else for (int t = 0; t < T; t++) prep_token(t);
    if (s.pre_fn) s.pre_done = true;
    if (!tile_act) E = T + n_plane2.load(std::memory_order_relaxed);
    if (nt_on) { nt_pr = nib_now_ms() - nt0; nt_ab = E * 1e-3; }
    size_t yoff[8];
    size_t ytot = 0;
    for (int i = 0; i < nw; i++) { yoff[i] = ytot; ytot += (size_t)E * pad_rows(ws[i]->m); }
    grow_only(s.yE, ytot);
    PROF2_END(tp0, 0);
#ifdef HCW_TIMERS
    if (hcw_base >= 0) HCW_ADD(T, hcw_base, hn0);
    HCW_T0(hn1);
#endif
    PROF2_BEGIN(tp1);
    NibView nv[8];
    I3View iv[8];
    int totrb = 0;
    for (int i = 0; i < nw; i++) {
        if (ws[i]->is_i3()) { iv[i].rows = ws[i]->m; iv[i].ntile = ntile; iv[i].w = ws[i]->i3.w; }
        else { nv[i].rows = ws[i]->m; nv[i].ntile = ntile; nv[i].bits = ws[i]->nib.sim_bits; nv[i].w = ws[i]->nib.w; nv[i].gs = ws[i]->nib.gs.empty() ? nullptr : ws[i]->nib.gs.data(); nv[i].gs16 = ws[i]->nib.gs16.empty() ? nullptr : ws[i]->nib.gs16.data(); }
        totrb += pad_rows(ws[i]->m) / kRowBlock;
    }
    float ol_inv[kMaxSub];
    NibOl olt{};
    if (outl_ok) {
        bool ol_any = false;
        for (int t = 0; t < T; t++) { ol_any |= s.ol_n[t] > 0; ol_inv[t] = 1.f / slot_scale[slot1[t]]; }
        if (ol_any) {
            olt = NibOl{s.ol_idx.data(), s.ol_val.data(), s.ol_n.data(), ol_inv, olcap, T};
            for (int i = 0; i < nw; i++) nv[i].ol = &olt;
        }
    }
    const int nthr = pool ? pool->size() : 1;
    if (nw == 1 && ws[0]->m <= 256) g_nibpath.small_m++;
    bool all_nib = nw > 0;
    for (int i = 0; i < nw; i++) if (ws[i]->is_i3() || ws[i]->nib.ntile == 0) all_nib = false;
    // Split-K parallelism for low-row-count .n4 matrices (e.g. Qwen4 hc.down [256 x 8192]: only 4 row blocks across 12+ threads).
    // The split shape is a function of the MATRIX ONLY (fixed virtual width), never of the runtime thread count:
    // int8 activation quantization downstream turns any FP-reduction difference into discrete jumps, so a
    // thread-count-dependent ksplit made 8T and 12T outputs diverge (max logit diff ~4).  With a fixed width,
    // 1T / 8T / 12T are bit-identical while 12T keeps the same parallelism as before.
    static const bool no_splitk = lb::env_get("NOSPLITK") != nullptr;
    constexpr int kSplitWidth = 12;
    if (!no_splitk && nw == 1 && all_nib && pool && kSplitWidth > totrb && totrb > 0 && ntile >= 16) {
        const int ksplit = std::min({(kSplitWidth + totrb - 1) / totrb, 4, ntile / 4});
        if (ksplit >= 2) {
            const int m = ws[0]->m;
            grow_only(s.split_y, (size_t)totrb * ksplit * E * kRowBlock);
            // Row-group split of every (row block, k-slice) unit (AVX2 kernel only): more, smaller tasks -> better balance over the threads. Bit-exact (rows are independent).
            static const int hcw_rgs = lb::env_get("HCW_RGS") ? std::atoi(lb::env_get("HCW_RGS")) : 1;
            const int R = (isa == Isa::Avx2 && (hcw_rgs == 2 || hcw_rgs == 4 || hcw_rgs == 8)) ? hcw_rgs : 1;
            const int kbase = totrb * ksplit * R;
            const int kextra = s.extra_fn ? s.extra_n : 0;
            auto ktask = [&](int ti_) {
                if (ti_ < kextra) { s.extra_fn(s.extra_ctx, ti_); return; }
                const int ti_g = ti_ - kextra;
                const int ti = ti_g / R, part = ti_g % R;
                const int rb = ti / ksplit, ks = ti % ksplit;
                const int t0 = (ks * ntile) / ksplit, t1 = ((ks + 1) * ntile) / ksplit, ntl = t1 - t0;
                NibView sub;
                sub.rows = std::min((int)kRowBlock, m - rb * kRowBlock);
                sub.ntile = ntl;
                sub.bits = nv[0].bits;
                sub.ol = nv[0].ol; sub.ol_t0 = t0;
                sub.rg0 = part * 8 / R; sub.rg1 = (part + 1) * 8 / R;
                sub.w = nv[0].w + ((size_t)rb * ntile + t0) * kNibTileBytes;
                sub.gs = nv[0].gs ? nv[0].gs + ((size_t)rb * ntile + t0) * kRowBlock : nullptr;
                sub.gs16 = nv[0].gs16 ? nv[0].gs16 + ((size_t)rb * ntile + t0) * kRowBlock : nullptr;
                int32_t A_stk[2048];
                float ss_stk[2048];
                std::vector<int32_t> A_heap;
                std::vector<float> ss_heap;
                const size_t an = (size_t)E * ntl;
                int32_t* Asub = an <= 2048 ? A_stk : (A_heap.resize(an), A_heap.data());
                for (int e = 0; e < E; e++) std::memcpy(Asub + (size_t)e * ntl, A + (size_t)e * ntile + t0, (size_t)ntl * sizeof(int32_t));
                float* ss_sub = nullptr;
                if (tile_act) {
                    ss_sub = an <= 2048 ? ss_stk : (ss_heap.resize(an), ss_heap.data());
                    for (int e = 0; e < E; e++) std::memcpy(ss_sub + (size_t)e * ntl, &s.z[(size_t)e * ntile + t0], (size_t)ntl * sizeof(float));
                }
                float* partial = s.split_y.data() + (size_t)ti * E * kRowBlock;
                nibble_gemm(isa, sub, s.q.data() + (size_t)t0 * kTileK, qs, Asub, E, partial, kRowBlock, 0, 1, ss_sub);
            };
            g_nibpath.splitk++; g_nibpath.splitk_tasks += totrb * ksplit;
            { const double r0 = hcguard.mark(); const double nr0 = nt_on ? nib_now_ms() : 0.0; pool->run(kbase + kextra, ktask); if (kextra) s.extra_done = true; if (nt_on) nt_run = nib_now_ms() - nr0; if (hcw >= 0) g_nibpath.hc_run[hcw] += hcguard.mark() - r0; }
            const double nred0 = nt_on ? nib_now_ms() : 0.0;
#ifdef HCW_TIMERS
            if (hcw_base >= 0) HCW_ADD(T, hcw_base + 1, hn1);
            HCW_T0(hn2);
#endif
            auto red_tok = [&](int t) {
                float* o = ys[0] + (size_t)t * m;
                const float s1f = slot_scale[slot1[t]];
                const float s2f = slot2[t] >= 0 ? slot_scale[slot2[t]] : 0.f;
                for (int rb = 0; rb < totrb; rb++) {
                    const int r0 = rb * kRowBlock, cnt = std::min((int)kRowBlock, m - r0);
                    const size_t base = (size_t)rb * ksplit * E * kRowBlock;
                    const float* p0 = s.split_y.data() + base + (size_t)slot1[t] * kRowBlock;
                    if (slot2[t] < 0) {
                        for (int r = 0; r < cnt; r++) {
                            float acc = p0[r];
                            for (int ks = 1; ks < ksplit; ks++) acc += p0[(size_t)ks * E * kRowBlock + r];
                            o[r0 + r] = s1f * acc;
                        }
                    } else {
                        const float* p2 = s.split_y.data() + base + (size_t)slot2[t] * kRowBlock;
                        for (int r = 0; r < cnt; r++) {
                            float a1 = p0[r], a2 = p2[r];
                            for (int ks = 1; ks < ksplit; ks++) {
                                const size_t ko = (size_t)ks * E * kRowBlock + r;
                                a1 += p0[ko]; a2 += p2[ko];
                            }
                            o[r0 + r] = s1f * a1 + s2f * a2;
                        }
                    }
                }
                if (s.post_fn && T >= 2) s.post_fn(s.post_ctx, o, (size_t)m);
            };
            if (T >= 2) pool->run(T, red_tok);
            else red_tok(0);
            if (nt_on) { nt_red = nib_now_ms() - nred0; auto* q = g_nibt.get(ws[0]->m, n, nw, nibt_tb(T)); q->calls++; q->tab += nt_ab; q->tprep += nt_pr; q->trun += nt_run; q->tred += nt_red; q->ttot += nib_now_ms() - nt0; }
            if (s.post_fn) { if (T == 1) s.post_fn(s.post_ctx, ys[0], (size_t)T * m); s.post_done = true; }
            PROF2_END(tp1, 1);
#ifdef HCW_TIMERS
            if (hcw_base >= 0) HCW_ADD(T, hcw_base + 2, hn2);
#endif
            return;
        }
    }
    static const int nib_static = lb::env_get("NIB_STATIC") ? std::atoi(lb::env_get("NIB_STATIC")) : 2;
    const bool use_rb_static = nib_static > 0 && pool && nthr > 1 && all_nib &&
                               (nib_static == 1 || totrb >= 4 * nthr);
    if (use_rb_static) {
        int mat_b0[9]{};
        for (int i = 0; i < nw; i++) mat_b0[i + 1] = mat_b0[i] + pad_rows(ws[i]->m) / kRowBlock;
        const int nt_s = std::min(nthr, totrb);
        if (s.mix_fn && isa == Isa::Avx2 && nw == 1 && nt_s > 1 && !tile_act && s.mix_H >= 64 && s.mix_H % 64 == 0 && ws[0]->m == 4 * s.mix_H) {
            // F3b: the HC up-projection fused with the mix. Thread ti owns a contiguous range of 8-row groups j of the first channel and computes the four
            // channel rows j, H+j, 2H+j, 3H+j with the unchanged kernel (only the rg range differs), then applies the mix to those j. Every output row sees
            // exactly the same operations in the same order as in the 64-row-block partition (rows are independent), so the result is bit-identical.
            const int H = s.mix_H, ngrp = H / 8, rbH = H / kRowBlock;
            const int m = ws[0]->m, rp = pad_rows(m);
            float* yE = &s.yE[yoff[0]];
            auto mtask = [&](int ti) {
                const int u0 = (int)((long long)ti * ngrp / nt_s), u1 = (int)((long long)(ti + 1) * ngrp / nt_s);
                for (int u = u0; u < u1;) {
                    const int jb = u / 8, lo = u % 8, hi = std::min(8, lo + (u1 - u));
                    for (int ch = 0; ch < 4; ch++) {
                        const int rb = jb + ch * rbH;
                        NibView vw = nv[0]; vw.rg0 = lo; vw.rg1 = hi;
                        nibble_gemm(isa, vw, s.q.data(), qs, A, E, yE, (size_t)rp, rb, rb + 1, nullptr);
                        const int off = rb * kRowBlock;
                        for (int t = 0; t < T; t++) {
                            float* o = ys[0] + (size_t)t * m;
                            const float* pa = yE + (size_t)slot1[t] * rp;
                            const float s1f = slot_scale[slot1[t]];
                            if (slot2[t] < 0) {
                                for (int r = lo * 8; r < hi * 8; r++) o[off + r] = s1f * pa[off + r];
                            } else {
                                const float* pb = yE + (size_t)slot2[t] * rp;
                                const float s2f = slot_scale[slot2[t]];
                                for (int r = lo * 8; r < hi * 8; r++) o[off + r] = s1f * pa[off + r] + s2f * pb[off + r];
                            }
                        }
                    }
                    s.mix_fn(s.mix_ctx, jb * kRowBlock + lo * 8, jb * kRowBlock + hi * 8);
                    u += hi - lo;
                }
            };
            pool->run(nt_s, mtask);
            s.mix_done = true;
            PROF2_END(tp1, 1);
#ifdef HCW_TIMERS
            if (hcw_base >= 0) HCW_ADD(T, hcw_base + 1, hn1);
#endif
            return;
        }
        // Row-group granular static partition (AVX2 kernel): thread ti gets an equal share of the (row block, row group) units instead of whole 64-row blocks,
        // so the last thread is never up to a full block behind. Each output row is still computed with the same operations in the same order (bit-exact).
        static const int hcw_rgu = lb::env_get("HCW_RGU") ? std::atoi(lb::env_get("HCW_RGU")) : 0;
        if (hcw_rgu && isa == Isa::Avx2 && nt_s > 1) {
            const int U = totrb * 8;
            auto rtask = [&](int ti) {
                const int u0 = (int)((long long)ti * U / nt_s), u1 = (int)((long long)(ti + 1) * U / nt_s);
                for (int li = 0; li < nw; li++) {
                    const int ua = std::max(u0, mat_b0[li] * 8), ub = std::min(u1, mat_b0[li + 1] * 8);
                    if (ua >= ub) continue;
                    const int m = ws[li]->m, rp = pad_rows(m);
                    float* yE = &s.yE[yoff[li]];
                    for (int rbl = (ua - mat_b0[li] * 8) / 8; rbl * 8 + mat_b0[li] * 8 < ub; rbl++) {
                        const int base = mat_b0[li] * 8 + rbl * 8;
                        const int lo = std::max(ua, base) - base, hi = std::min(ub, base + 8) - base;
                        NibView vw = nv[li]; vw.rg0 = lo; vw.rg1 = hi;
                        nibble_gemm(isa, vw, s.q.data(), qs, A, E, yE, (size_t)rp, rbl, rbl + 1, tile_act ? s.z.data() : nullptr);
                        const int r0 = rbl * kRowBlock + lo * 8, r1 = std::min(m, rbl * kRowBlock + hi * 8);
                        for (int t = 0; t < T; t++) {
                            float* o = ys[li] + (size_t)t * m;
                            const float* pa = yE + (size_t)slot1[t] * rp;
                            const float s1f = slot_scale[slot1[t]];
                            if (slot2[t] < 0) {
                                for (int r = r0; r < r1; r++) o[r] = s1f * pa[r];
                            } else {
                                const float* pb = yE + (size_t)slot2[t] * rp;
                                const float s2f = slot_scale[slot2[t]];
                                for (int r = r0; r < r1; r++) o[r] = s1f * pa[r] + s2f * pb[r];
                            }
                        }
                    }
                }
            };
            pool->run(nt_s, rtask);
            PROF2_END(tp1, 1);
#ifdef HCW_TIMERS
            if (hcw_base >= 0) HCW_ADD(T, hcw_base + 1, hn1);
#endif
            return;
        }
        auto stask = [&](int ti) {
            const int g0 = (ti * totrb) / nt_s, g1 = ((ti + 1) * totrb) / nt_s;
            for (int li = 0; li < nw; li++) {
                const int a = std::max(g0, mat_b0[li]), b = std::min(g1, mat_b0[li + 1]);
                if (a >= b) continue;
                const int b0 = a - mat_b0[li], b1 = b - mat_b0[li];
                const int m = ws[li]->m, rp = pad_rows(m);
                float* yE = &s.yE[yoff[li]];
                nibble_gemm(isa, nv[li], s.q.data(), qs, A, E, yE, (size_t)rp, b0, b1, tile_act ? s.z.data() : nullptr);
                const int r0 = b0 * kRowBlock, r1 = std::min(m, b1 * kRowBlock);
                for (int t = 0; t < T; t++) {
                    float* o = ys[li] + (size_t)t * m;
                    const float* pa = yE + (size_t)slot1[t] * rp;
                    const float s1f = slot_scale[slot1[t]];
                    if (slot2[t] < 0) {
                        for (int r = r0; r < r1; r++) o[r] = s1f * pa[r];
                    } else {
                        const float* pb = yE + (size_t)slot2[t] * rp;
                        const float s2f = slot_scale[slot2[t]];
                        for (int r = r0; r < r1; r++) o[r] = s1f * pa[r] + s2f * pb[r];
                    }
                }
            }
        };
        g_nibpath.rbstatic++; g_nibpath.rbstatic_tasks += nt_s;
        { const double r0 = hcguard.mark();
          const double nr0 = nt_on ? nib_now_ms() : 0.0; if (nt_s > 1) pool->run(nt_s, stask); else stask(0); if (nt_on) nt_run = nib_now_ms() - nr0;
          if (hcw >= 0) g_nibpath.hc_run[hcw] += hcguard.mark() - r0; }
        if (nt_on) { auto* q = g_nibt.get(ws[0]->m, n, nw, nibt_tb(T)); q->calls++; q->tab += nt_ab; q->tprep += nt_pr; q->trun += nt_run; q->ttot += nib_now_ms() - nt0; }
        PROF2_END(tp1, 1);
#ifdef HCW_TIMERS
        if (hcw_base >= 0) HCW_ADD(T, hcw_base + 1, hn1);
#endif
        return;
    }
    const int gran = nthr > 1 ? std::max(1, totrb / (2 * nthr)) : 1 << 20;
    int task_lin[256], task_b0[256], task_b1[256], nt = 0;
    for (int i = 0; i < nw; i++) {
        const int nrb = pad_rows(ws[i]->m) / kRowBlock;
        for (int b0 = 0; b0 < nrb && nt < 256; b0 += gran) { task_lin[nt] = i; task_b0[nt] = b0; task_b1[nt] = std::min(nrb, b0 + gran); nt++; }
    }
    auto task = [&](int ti) {
        const int li = task_lin[ti], b0 = task_b0[ti], b1 = task_b1[ti];
        const int m = ws[li]->m, rp = pad_rows(m);
        float* yE = &s.yE[yoff[li]];
        if (ws[li]->is_i3()) i3_gemm(isa, iv[li], s.q.data(), qs, A, E, yE, (size_t)rp, b0, b1, tile_act ? s.z.data() : nullptr);
        else nibble_gemm(isa, nv[li], s.q.data(), qs, A, E, yE, (size_t)rp, b0, b1, tile_act ? s.z.data() : nullptr);
        const int r0 = b0 * kRowBlock, r1 = std::min(m, b1 * kRowBlock);
        for (int t = 0; t < T; t++) {
            float* o = ys[li] + (size_t)t * m;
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
    };
    g_nibpath.generic++; g_nibpath.generic_tasks += nt;
    { const double r0 = hcguard.mark();
      const double nr0 = nt_on ? nib_now_ms() : 0.0; if (nt > 1 && pool) pool->run(nt, task); else for (int i = 0; i < nt; i++) task(i); if (nt_on) nt_run = nib_now_ms() - nr0;
      if (hcw >= 0) g_nibpath.hc_run[hcw] += hcguard.mark() - r0; }
    if (nt_on) { auto* q = g_nibt.get(ws[0]->m, n, nw, nibt_tb(T)); q->calls++; q->tab += nt_ab; q->tprep += nt_pr; q->trun += nt_run; q->ttot += nib_now_ms() - nt0; }
    PROF2_END(tp1, 1);
#ifdef HCW_TIMERS
    if (hcw_base >= 0) HCW_ADD(T, hcw_base + 1, hn1);
#endif
}

// Per token of all jobs: does it need a second int8 plane (crest factor amax/rms above the threshold)?  Independent per token -> parallel over the pool
// (the serial scan of every routed token's activations was ~9 % of a prefill).  Flags are laid out job after job.
static void two_plane_flags(const LinJob* jobs, int nj, std::vector<uint8_t>& fl, ThreadPool* pool) {
    size_t tot = 0;
    for (int j = 0; j < nj; j++) tot += (size_t)jobs[j].T;
    fl.assign(tot, 0);
    if (g_two_plane_crest <= 0.f) return;
    if (apex_opts().prep && tot <= 32) {   // same serial scan, no offset / block vectors
        size_t k = 0;
        for (int j = 0; j < nj; j++)
            for (int t = 0; t < jobs[j].T; t++, k++) {
                const int n = jobs[j].w[0]->n;
                float amax, ss;
                absmax_sumsq(jobs[j].x + (size_t)t * n, n, &amax, &ss);
                const float rms = std::sqrt(ss / (float)n);
                fl[k] = (amax > g_two_plane_crest * rms && amax > 0.f) ? 1 : 0;
            }
        return;
    }
    std::vector<size_t> off(nj + 1, 0);
    for (int j = 0; j < nj; j++) off[j + 1] = off[j] + (size_t)jobs[j].T;
    constexpr int kBlk = 8;
    std::vector<std::pair<int, int>> blocks;
    for (int j = 0; j < nj; j++) for (int t0 = 0; t0 < jobs[j].T; t0 += kBlk) blocks.push_back({j, t0});
    auto work = [&](int bi) {
        const int j = blocks[bi].first, t0 = blocks[bi].second, n = jobs[j].w[0]->n;
        for (int t = t0; t < std::min(jobs[j].T, t0 + kBlk); t++) {
            float amax, ss;
            absmax_sumsq(jobs[j].x + (size_t)t * n, n, &amax, &ss);
            const float rms = std::sqrt(ss / (float)n);
            fl[off[j] + t] = (amax > g_two_plane_crest * rms && amax > 0.f) ? 1 : 0;
        }
    };
    if (pool && pool->size() > 1 && tot > 32) pool->run((int)blocks.size(), work);
    else for (int i = 0; i < (int)blocks.size(); i++) work(i);
}

// ---- K-quant (`.qk`) linears: same activation handling as the nibble jobs path (int8 per token, optional second residual plane), plus the
// per-16-column activation sums the K-quant min terms need (q2k_gemv.h). One pass over each 64-row block serves all slots of a chunk.
static void qk_forward_jobs(const LinJob* jobs, int nj, Isa isa, LinearScratch& s, ThreadPool* pool) {
    PROF2_BEGIN(tp0);
    s.nsub.clear();
    size_t qtot = 0, btot = 0, ytot = 0;
    int ntok = 0;
    // per-superblock activation scales (prefill only, LinearScratch::tile_act): no second plane, scale folded into d / dmin by the weight-stationary kernel
    bool tile = s.tile_act && isa != Isa::Scalar;
    for (int j = 0; tile && j < nj; j++) for (int i = 0; tile && i < jobs[j].nw; i++) tile = jobs[j].w[i]->m % 8 == 0 && jobs[j].w[i]->n % kQkSuper == 0;
    const auto pfl0 = std::chrono::steady_clock::now();
    const bool shared = nj > 0 && jobs[0].prep != nullptr;   // APEX_PREP: the slots exist already (all jobs of a call, T < 16 only)
    if (shared && tile) fail("apex prep: not valid for tiled prefill");
    // exp_42: tiled prefill of IQ2_XS / IQ3_XXS jobs runs the biased-activation weight-stationary kernel (bit-identical to iq_gemm); b16 sums are not needed there
    static const bool iq_wst_env = !lb::env_get("IQ_WST") || std::atoi(lb::env_get("IQ_WST")) != 0;
    bool ibias = tile && iq_wst_env && !shared && isa != Isa::Scalar;
    for (int j = 0; ibias && j < nj; j++) for (int i = 0; ibias && i < jobs[j].nw; i++) ibias = iq_bias_ok(jobs[j].w[i]->qk.type);
    const bool sqm = nj > 0 && jobs[0].sq != nullptr;   // token-shared activations (MoE gate / up)
    if (sqm && !ibias) fail("shared activation rows need the tiled IQ prefill path");
    if (tile || shared) s.tpf.assign(1, 0); else two_plane_flags(jobs, nj, s.tpf, pool);
    const uint8_t* tpf = s.tpf.data();
    size_t sstot = 0;
    size_t fbase = 0;
    for (int j = 0; j < nj; j++) {
        const LinJob& jb = jobs[j];
        const int n = jb.w[0]->n;
        for (int t0 = 0; t0 < jb.T; t0 += sub_tokens()) {
            s.nsub.emplace_back();
            NibSub& sb = s.nsub.back();
            sb.nw = jb.nw; sb.T = std::min(sub_tokens(), jb.T - t0); sb.n = n; sb.ntile = n / kQkSuper;
            sb.x = jb.x + (size_t)t0 * n;
            sb.prep = jb.prep; sb.ptok = shared ? jb.ptok + t0 : nullptr; sb.qp = nullptr; sb.bp = nullptr;
            sb.sq = jb.sq;
            if (sqm) sb.ptok = jb.ptok + t0;
            int E = 0;
            for (int t = 0; t < sb.T; t++) {
                sb.slot1[t] = E++;
                sb.slot2[t] = -1;
                if (shared ? jb.prep->two[sb.ptok[t]] != 0 : (!tile && tpf[fbase + t0 + t])) sb.slot2[t] = E++;
            }
            sb.E = E;
            if (sqm) {   // no slots of its own: the activations are rows of *sq
                sb.qoff = 0; sb.aoff = 0; sb.ssoff = 0;
                for (int t = 0; t < sb.T; t++) sb.sscale[sb.slot1[t]] = 1.f;
            } else {
            sb.qoff = qtot; qtot += (size_t)E * n;
            sb.aoff = btot; btot += (size_t)E * (n / 16);
            sb.ssoff = sstot; sstot += (size_t)E * sb.ntile;
            }
            for (int i = 0; i < jb.nw; i++) {
                sb.w[i] = jb.w[i];
                sb.y[i] = jb.y[i] + (size_t)t0 * jb.w[i]->m;
                sb.yoff[i] = ytot; ytot += (size_t)E * jb.w[i]->m;
            }
            ntok += sb.T;
        }
        fbase += (size_t)jb.T;
    }
    grow_only(s.q, qtot);
    s.b16.resize(btot);
    if (tile) s.ss.resize(sstot);
    grow_only(s.yE, ytot);
    int8_t* Q = s.q.data();
    int16_t* B = s.b16.data();
    if (g_pf_on) { g_pf[PF_LIN_LAYOUT] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pfl0).count(); g_pf[PF_LIN_TASKS] += 1; }
    const int nsub = (int)s.nsub.size();
    auto prep = [&](int k) {
        NibSub& sb = s.nsub[k];
        const int n = sb.n;
        static thread_local std::vector<float> xs;
        if (sb.sq) return;
        if (sb.prep) {
            const ApexPrep& p = *sb.prep;
            for (int t = 0; t < sb.T; t++) {
                const size_t tk = (size_t)sb.ptok[t];
                sb.sscale[sb.slot1[t]] = p.s[tk * 2];
                if (sb.slot2[t] >= 0) sb.sscale[sb.slot2[t]] = p.s[tk * 2 + 1];
                if (sb.T == 1) { sb.qp = &p.q[tk * 2 * n]; sb.bp = &p.b16[tk * 2 * (n / 16)]; continue; }   // zero copy
                const size_t np = sb.slot2[t] >= 0 ? 2 : 1;
                std::memcpy(Q + sb.qoff + (size_t)sb.slot1[t] * n, &p.q[tk * 2 * n], np * n);
                std::memcpy(B + sb.aoff + (size_t)sb.slot1[t] * (n / 16), &p.b16[tk * 2 * (n / 16)], np * (n / 16) * 2);
            }
            return;
        }
        for (int t = 0; t < sb.T; t++) {
            const float* xt = sb.x + (size_t)t * n;
            int8_t* q1 = Q + sb.qoff + (size_t)sb.slot1[t] * n;
            float s1;
            if (tile) {
                float* sst = s.ss.data() + sb.ssoff + (size_t)sb.slot1[t] * sb.ntile;
                for (int b = 0; b < sb.ntile; b++) {
                    int8_t* dst = ibias ? Q + sb.qoff + ((size_t)b * sb.E + sb.slot1[t]) * kQkSuper : q1 + (size_t)b * kQkSuper;   // ibias: panel layout [superblock][slot][256]
                    sst[b] = quantize_activations_i8(xt + (size_t)b * kQkSuper, kQkSuper, kQkSuper, dst);
                    if (ibias) iq_bias_i8(dst, kQkSuper);
                }
                s1 = 1.f;
            } else s1 = quantize_activations_i8(xt, n, n, q1);
            sb.sscale[sb.slot1[t]] = s1;
            if (ibias) continue;
            qk_sums16(q1, n, B + sb.aoff + (size_t)sb.slot1[t] * (n / 16));
            if (sb.slot2[t] >= 0) {
                xs.resize(n);
                for (int i = 0; i < n; i++) xs[i] = xt[i] - (float)q1[i] * s1;
                int8_t* q2 = Q + sb.qoff + (size_t)sb.slot2[t] * n;
                sb.sscale[sb.slot2[t]] = quantize_activations_i8(xs.data(), n, n, q2);
                qk_sums16(q2, n, B + sb.aoff + (size_t)sb.slot2[t] * (n / 16));
            }
        }
    };
    if (pool && pool->size() > 1 && ntok > 16 && nsub > 1) pool->run(nsub, prep);
    else for (int k = 0; k < nsub; k++) prep(k);
    PROF2_END(tp0, 0);
    PROF2_BEGIN(tp1);
    static const int wst_env = lb::env_get("QK_WST") ? std::atoi(lb::env_get("QK_WST")) : 6;   // min slots per pass for the weight-stationary kernel (prefill only)
    const int wst_min = s.fast_prefill ? wst_env : 1 << 30;
    const int nthr = pool ? pool->size() : 1;
    int totrb = 0;
    for (const NibSub& sb : s.nsub) for (int i = 0; i < sb.nw; i++) totrb += (sb.w[i]->m + kRowBlock - 1) / kRowBlock;
    const int gran = nthr > 1 ? std::max(1, totrb / (4 * nthr)) : 1 << 20;
    s.ntask.clear();
    for (int k = 0; k < nsub; k++)
        for (int li = 0; li < s.nsub[k].nw; li++) {
            const int nrb = (s.nsub[k].w[li]->m + kRowBlock - 1) / kRowBlock;
            for (int b0 = 0; b0 < nrb; b0 += gran) s.ntask.push_back({k, li, b0, std::min(nrb, b0 + gran)});
        }
    if (s.ntask.size() > 2) std::stable_sort(s.ntask.begin(), s.ntask.end(), [&](const NibTask& a, const NibTask& b) {   // longest tasks first (pool hands tasks out in order)
        return (long)s.nsub[a.sub].E * (a.b1 - a.b0) > (long)s.nsub[b.sub].E * (b.b1 - b.b0);
    });
    auto task = [&](int ti) {
        const NibTask& tk = s.ntask[ti];
        const NibSub& sb = s.nsub[tk.sub];
        const LbLinear& w = *sb.w[tk.li];
        const int m = w.m;
        QkView v;
        v.type = w.qk.type; v.rows = m; v.nsb = w.qk.nsb; v.w = w.qk.w;
        float* yE = &s.yE[sb.yoff[tk.li]];
        const int g0 = tk.b0 * (kRowBlock / kQkGroupRows), g1 = std::min(m / kQkGroupRows, tk.b1 * (kRowBlock / kQkGroupRows));
        if (sb.sq) iq_gemm_bt(isa, v, sb.sq->q, sb.sq->stride, sb.ptok, sb.E, yE, (size_t)m, g0, g1, sb.sq->ss);
        else if (ibias) iq_gemm_b(isa, v, Q + sb.qoff, (size_t)sb.n, sb.E, yE, (size_t)m, g0, g1, s.ss.data() + sb.ssoff);
        else
        qk_gemm(isa, v, sb.qp ? sb.qp : Q + sb.qoff, (size_t)sb.n, sb.bp ? sb.bp : B + sb.aoff, (size_t)(sb.n / 16), sb.E, yE, (size_t)m, g0, g1, tile ? 1 : wst_min, tile ? s.ss.data() + sb.ssoff : nullptr);
        const int r0 = g0 * kQkGroupRows, r1 = g1 * kQkGroupRows;
        for (int t = 0; t < sb.T; t++) {
            float* o = sb.y[tk.li] + (size_t)t * m;
            const float* a = yE + (size_t)sb.slot1[t] * m;
            const float s1 = sb.sscale[sb.slot1[t]];
            if (sb.slot2[t] < 0) {
                for (int r = r0; r < r1; r++) o[r] = s1 * a[r];
            } else {
                const float* b = yE + (size_t)sb.slot2[t] * m;
                const float s2 = sb.sscale[sb.slot2[t]];
                for (int r = r0; r < r1; r++) o[r] = s1 * a[r] + s2 * b[r];
            }
        }
    };
    const int nt = (int)s.ntask.size();
    if (nt > 1 && pool) pool->run(nt, task); else for (int i = 0; i < nt; i++) task(i);
    PROF2_END(tp1, 1);
}

void linear_forward_jobs(const LinJob* jobs, int nj, Isa isa, LinearScratch& s, ThreadPool* pool) {
    {
        bool allqk = nj > 0;
        for (int j = 0; allqk && j < nj; j++)
            for (int i = 0; allqk && i < jobs[j].nw; i++) allqk = jobs[j].w[i]->is_qk() && jobs[j].w[i]->n == jobs[j].w[0]->n;
        if (allqk) { qk_forward_jobs(jobs, nj, isa, s, pool); return; }
    }
    bool ok = !g_nib_act_tile;
    for (int j = 0; ok && j < nj; j++) {
        const LinJob& jb = jobs[j];
        for (int i = 0; ok && i < jb.nw; i++)
            ok = jb.w[i]->is_nibble() && jb.w[i]->bias.empty() && jb.w[i]->n == jb.w[0]->n && jb.w[i]->nib.ntile == jb.w[0]->nib.ntile;
    }
    if (!ok) {
        for (int j = 0; j < nj; j++) {
            const LbLinear* ws[2] = {jobs[j].w[0], jobs[j].w[1]};
            float* ys[2] = {jobs[j].y[0], jobs[j].y[1]};
            linear_forward_multi(ws, jobs[j].nw, isa, jobs[j].x, jobs[j].T, ys, true, s, pool);
        }
        return;
    }
    for (int j = 0; j < nj; j++) for (int i = 0; i < jobs[j].nw; i++) ensure_nib(*jobs[j].w[i]);
    PROF2_BEGIN(tp0);
    // pass A (serial, cheap): split into chunks of <= kMaxBatch tokens, decide the number of activation planes per token, lay out the buffers
    s.nsub.clear();
    size_t qtot = 0, atot = 0, ytot = 0;
    int ntok = 0;
    two_plane_flags(jobs, nj, s.tpf, pool);
    const uint8_t* tpf = s.tpf.data();
    size_t fbase = 0;
    for (int j = 0; j < nj; j++) {
        const LinJob& jb = jobs[j];
        const int n = jb.w[0]->n, ntile = jb.w[0]->nib.ntile;
        for (int t0 = 0; t0 < jb.T; t0 += sub_tokens()) {
            s.nsub.emplace_back();
            NibSub& sb = s.nsub.back();
            sb.nw = jb.nw; sb.T = std::min(sub_tokens(), jb.T - t0); sb.n = n; sb.ntile = ntile;
            sb.x = jb.x + (size_t)t0 * n;
            int E = 0;
            for (int t = 0; t < sb.T; t++) {
                sb.slot1[t] = E++;
                sb.slot2[t] = -1;
                if (tpf[fbase + t0 + t]) sb.slot2[t] = E++;
            }
            sb.E = E;
            sb.qoff = qtot; qtot += (size_t)E * n;
            sb.aoff = atot; atot += (size_t)E * ntile;
            for (int i = 0; i < jb.nw; i++) {
                sb.w[i] = jb.w[i];
                sb.y[i] = jb.y[i] + (size_t)t0 * jb.w[i]->m;
                sb.yoff[i] = ytot; ytot += (size_t)E * pad_rows(jb.w[i]->m);
            }
            ntok += sb.T;
        }
        fbase += (size_t)jb.T;
    }
    grow_only(s.q, qtot);
    grow_only(s.acc, atot);
    grow_only(s.yE, ytot);
    int8_t* Q = s.q.data();
    int32_t* A = s.acc.data();
    const int nsub = (int)s.nsub.size();
    auto prep = [&](int k) {
        NibSub& sb = s.nsub[k];
        const int n = sb.n, ntile = sb.ntile;
        static thread_local std::vector<float> xs;
        for (int t = 0; t < sb.T; t++) {
            const float* xt = sb.x + (size_t)t * n;
            int8_t* q1 = Q + sb.qoff + (size_t)sb.slot1[t] * n;
            const float s1 = quantize_activations_i8(xt, n, n, q1);
            sb.sscale[sb.slot1[t]] = s1;
            auto sums = [&](int e) {
                const int8_t* qe = Q + sb.qoff + (size_t)e * n;
                for (int tl = 0; tl < ntile; tl++) {
                    int32_t a = 0;
                    for (int c = 0; c < kTileK; c++) a += qe[tl * kTileK + c];
                    A[sb.aoff + (size_t)e * ntile + tl] = a;
                }
            };
            sums(sb.slot1[t]);
            if (sb.slot2[t] >= 0) {
                xs.resize(n);
                for (int i = 0; i < n; i++) xs[i] = xt[i] - (float)q1[i] * s1;
                int8_t* q2 = Q + sb.qoff + (size_t)sb.slot2[t] * n;
                sb.sscale[sb.slot2[t]] = quantize_activations_i8(xs.data(), n, n, q2);
                sums(sb.slot2[t]);
            }
        }
    };
    if (pool && pool->size() > 1 && ntok > 16 && nsub > 1) pool->run(nsub, prep);
    else for (int k = 0; k < nsub; k++) prep(k);
    PROF2_END(tp0, 0);
    PROF2_BEGIN(tp1);
    // tasks: runs of row blocks of one linear of one chunk (about 4 tasks per thread over everything)
    const int nthr = pool ? pool->size() : 1;
    int totrb = 0;
    for (const NibSub& sb : s.nsub) for (int i = 0; i < sb.nw; i++) totrb += pad_rows(sb.w[i]->m) / kRowBlock;
    const int gran = nthr > 1 ? std::max(1, totrb / (4 * nthr)) : 1 << 20;
    s.ntask.clear();
    for (int k = 0; k < nsub; k++)
        for (int li = 0; li < s.nsub[k].nw; li++) {
            const int nrb = pad_rows(s.nsub[k].w[li]->m) / kRowBlock;
            for (int b0 = 0; b0 < nrb; b0 += gran) s.ntask.push_back({k, li, b0, std::min(nrb, b0 + gran)});
        }
    if (s.ntask.size() > 2) std::stable_sort(s.ntask.begin(), s.ntask.end(), [&](const NibTask& a, const NibTask& b) {   // longest tasks first (pool hands tasks out in order)
        return (long)s.nsub[a.sub].E * (a.b1 - a.b0) > (long)s.nsub[b.sub].E * (b.b1 - b.b0);
    });
    auto task = [&](int ti) {
        const NibTask& tk = s.ntask[ti];
        const NibSub& sb = s.nsub[tk.sub];
        const LbLinear& w = *sb.w[tk.li];
        const int m = w.m, rp = pad_rows(m);
        NibView nv;
        nv.rows = m; nv.ntile = sb.ntile; nv.bits = w.nib.sim_bits; nv.w = w.nib.w; nv.gs = w.nib.gs.empty() ? nullptr : w.nib.gs.data(); nv.gs16 = w.nib.gs16.empty() ? nullptr : w.nib.gs16.data();
        float* yE = &s.yE[sb.yoff[tk.li]];
        nibble_gemm(isa, nv, Q + sb.qoff, (size_t)sb.n, A + sb.aoff, sb.E, yE, (size_t)rp, tk.b0, tk.b1, nullptr);
        const int r0 = tk.b0 * kRowBlock, r1 = std::min(m, tk.b1 * kRowBlock);
        for (int t = 0; t < sb.T; t++) {
            float* o = sb.y[tk.li] + (size_t)t * m;
            const float* a = yE + (size_t)sb.slot1[t] * rp;
            const float s1 = sb.sscale[sb.slot1[t]];
            if (sb.slot2[t] < 0) {
                for (int r = r0; r < r1; r++) o[r] = s1 * a[r];
            } else {
                const float* b = yE + (size_t)sb.slot2[t] * rp;
                const float s2 = sb.sscale[sb.slot2[t]];
                for (int r = r0; r < r1; r++) o[r] = s1 * a[r] + s2 * b[r];
            }
        }
    };
    const int nt = (int)s.ntask.size();
    if (nt > 1 && pool) pool->run(nt, task); else for (int i = 0; i < nt; i++) task(i);
    PROF2_END(tp1, 1);
}

void linear_forward_multi(const LbLinear* const* ws, int nw, Isa isa, const float* x, int T, float* const* ys, bool use_res, LinearScratch& s, ThreadPool* pool) {
    if (nw >= 1 && ws[0]->is_qk()) {   // qk linears sharing the input run as fused jobs of <= 2 linears
        for (int i = 0; i < nw; i += 2) {
            LinJob jb;
            jb.nw = std::min(2, nw - i); jb.x = x; jb.T = T;
            bool same = true;
            for (int k = 0; k < jb.nw; k++) { jb.w[k] = ws[i + k]; jb.y[k] = ys[i + k]; same = same && ws[i + k]->is_qk() && ws[i + k]->n == ws[i]->n; }
            if (!same) fail("linear_forward_multi: mixed qk / non-qk linears");
            qk_forward_jobs(&jb, 1, isa, s, pool);
        }
        return;
    }
    bool fused = nw >= 1 && nw <= 8;
    const bool nib = nw >= 1 && (ws[0]->is_nibble() || ws[0]->is_i3());   // n4 and i3 linears share the activation preparation (mixed groups are fine)
    for (int i = 0; fused && i < nw; i++)
        fused = (nib ? (ws[i]->is_nibble() || ws[i]->is_i3()) : ws[i]->is_grid()) && ws[i]->n == ws[0]->n && ws[i]->bias.empty() &&
                (nib ? true : ws[i]->grid.ntile == ws[0]->grid.ntile);
    if (!fused) {
        for (int i = 0; i < nw; i++) linear_forward(*ws[i], isa, x, T, ys[i], use_res, s, pool);
        return;
    }
    for (int i = 0; i < nw; i++) ensure_isa(*ws[i], isa);
    const int chunk = nib ? sub_tokens() : kMaxBatch;
    for (int t0 = 0; t0 < T; t0 += chunk) {
        const int c = std::min(chunk, T - t0);
        float* yc[8];
        for (int i = 0; i < nw; i++) yc[i] = ys[i] + (size_t)t0 * ws[i]->m;
        if (nib) nibble_forward_multi(ws, nw, isa, x + (size_t)t0 * ws[0]->n, c, yc, s, pool);
        else grid_forward_multi(ws, nw, isa, x + (size_t)t0 * ws[0]->n, c, yc, s, pool);
    }
}

bool nibble_hc_fused_tile(const LbLinear& down_w, const LbLinear& up_w, Isa isa,
                          int T, float* d_buf,
                          const HcFusedOps& ops, LinearScratch& s, ThreadPool* pool) {
    static const int hc_sub_env = lb::env_get("HC_TILE_SUB") ? std::atoi(lb::env_get("HC_TILE_SUB")) : 16;
    const int C_sub = std::clamp(hc_sub_env, 4, 32);
    const int n_d = down_w.n, m_d = down_w.m, ntile_d = n_d / kTileK, totrb_d = pad_rows(m_d) / kRowBlock;
    const int n_u = up_w.n, m_u = up_w.m, ntile_u = n_u / kTileK, totrb_u = pad_rows(m_u) / kRowBlock;
    if (!pool || pool->size() <= 1 || isa != Isa::Avx2 || !ops.pre_at_fn || !ops.mix_loc_at_fn) return false;
    if (ntile_d < 16 || totrb_d <= 0 || 12 <= totrb_d || totrb_u < 4 * pool->size()) return false;
    const int ksplit = std::min({(12 + totrb_d - 1) / totrb_d, 4, ntile_d / 4});
    if (ksplit < 2) return false;

    ensure_nib(down_w);
    ensure_nib(up_w);

    const int tc_max = std::min(C_sub, T);
    const size_t qs_d = (size_t)n_d + (n_d % 1024 == 0 ? 64 : 0);
    const size_t qs_u = (size_t)n_u + (n_u % 1024 == 0 ? 64 : 0);
    grow_only(s.xs, (size_t)tc_max * n_d);
    grow_only(s.q, std::max((size_t)tc_max * qs_d, (size_t)tc_max * qs_u));
    grow_only(s.z, (size_t)tc_max * std::max(ntile_d, ntile_u));
    grow_only(s.acc, (size_t)tc_max * std::max(ntile_d, ntile_u));
    grow_only(s.split_y, (size_t)totrb_d * ksplit * (size_t)tc_max * kRowBlock);
    grow_only(s.yE, (size_t)tc_max * pad_rows(m_u));

    float* norm_sub = s.xs.data();
    int32_t* A = s.acc.data();
    float* zsc = s.z.data();

    NibView nv_d{};
    nv_d.rows = m_d; nv_d.ntile = ntile_d; nv_d.bits = 0; nv_d.w = down_w.nib.w;
    nv_d.gs = down_w.nib.gs.empty() ? nullptr : down_w.nib.gs.data();
    nv_d.gs16 = down_w.nib.gs16.empty() ? nullptr : down_w.nib.gs16.data();

    NibView nv_u{};
    nv_u.rows = m_u; nv_u.ntile = ntile_u; nv_u.bits = 0; nv_u.w = up_w.nib.w;
    nv_u.gs = up_w.nib.gs.empty() ? nullptr : up_w.nib.gs.data();
    nv_u.gs16 = up_w.nib.gs16.empty() ? nullptr : up_w.nib.gs16.data();

    const int nthr = pool->size();
    const int U_down = totrb_d * ksplit * 4;
    const int H = ops.H, ngrp_u = H / 8, rbH = H / kRowBlock, rp_u = pad_rows(m_u);

    pool->run_static([&](int tid) {
        for (int t0 = 0; t0 < T; t0 += C_sub) {
            const int tc = std::min(C_sub, T - t0);
            for (int t = tid; t < tc; t += nthr) {
                float* nt = norm_sub + (size_t)t * n_d;
                ops.pre_at_fn(ops.ctx, t0 + t, nt);
                int8_t* q1 = s.q.data() + (size_t)t * qs_d;
                float* sc = zsc + (size_t)t * ntile_d;
                for (int tl = 0; tl < ntile_d; tl++) {
                    int32_t a = 0;
                    sc[tl] = quantize_tile_i8(nt + (size_t)tl * kTileK, kTileK, q1 + (size_t)tl * kTileK, &a);
                    A[(size_t)t * ntile_d + tl] = a;
                }
            }
            pool->barrier(tid);

            const int u0_d = (tid * U_down) / nthr, u1_d = ((tid + 1) * U_down) / nthr;
            for (int u = u0_d; u < u1_d;) {
                const int ti = u / 4, pair0 = u % 4;
                const int u_end = std::min(u1_d, (ti + 1) * 4);
                const int pair1 = u_end - ti * 4;
                const int rb = ti / ksplit, ks = ti % ksplit;
                const int tl0 = (ks * ntile_d) / ksplit, tl1 = ((ks + 1) * ntile_d) / ksplit, ntl = tl1 - tl0;
                NibView sub = nv_d;
                sub.rows = std::min((int)kRowBlock, m_d - rb * kRowBlock);
                sub.ntile = ntl; sub.rg0 = pair0 * 2; sub.rg1 = pair1 * 2;
                sub.w = nv_d.w + ((size_t)rb * ntile_d + tl0) * kNibTileBytes;
                sub.gs = nv_d.gs ? nv_d.gs + ((size_t)rb * ntile_d + tl0) * kRowBlock : nullptr;
                sub.gs16 = nv_d.gs16 ? nv_d.gs16 + ((size_t)rb * ntile_d + tl0) * kRowBlock : nullptr;
                int32_t A_stk[2048]; float z_stk[2048];
                std::vector<int32_t> A_heap; std::vector<float> z_heap;
                const size_t an = (size_t)tc * ntl;
                int32_t* Asub = an <= 2048 ? A_stk : (A_heap.resize(an), A_heap.data());
                float* zsub = an <= 2048 ? z_stk : (z_heap.resize(an), z_heap.data());
                for (int e = 0; e < tc; e++) {
                    std::memcpy(Asub + (size_t)e * ntl, A + (size_t)e * ntile_d + tl0, (size_t)ntl * sizeof(int32_t));
                    std::memcpy(zsub + (size_t)e * ntl, zsc + (size_t)e * ntile_d + tl0, (size_t)ntl * sizeof(float));
                }
                float* partial = s.split_y.data() + (size_t)ti * tc * kRowBlock;
                nibble_gemm(isa, sub, s.q.data() + (size_t)tl0 * kTileK, qs_d, Asub, tc, partial, kRowBlock, 0, 1, zsub);
                u = u_end;
            }
            pool->barrier(tid);

            for (int t = tid; t < tc; t += nthr) {
                float* o = d_buf + (size_t)t * m_d;
                for (int rb = 0; rb < totrb_d; rb++) {
                    const int r0 = rb * kRowBlock, cnt = std::min((int)kRowBlock, m_d - r0);
                    const size_t base = (size_t)rb * ksplit * tc * kRowBlock;
                    const float* p0 = s.split_y.data() + base + (size_t)t * kRowBlock;
                    for (int r = 0; r < cnt; r++) {
                        float acc = p0[r];
                        for (int ks = 1; ks < ksplit; ks++) acc += p0[(size_t)ks * tc * kRowBlock + r];
                        o[r0 + r] = acc;
                    }
                }
                ops.silu_fn(ops.ctx, o, (size_t)m_d);
                if (ops.inj_tok_fn) ops.inj_tok_fn(ops.ctx, t0 + t, norm_sub + (size_t)t * n_d);
                int8_t* q1 = s.q.data() + (size_t)t * qs_u;
                float* sc = zsc + (size_t)t * ntile_u;
                for (int tl = 0; tl < ntile_u; tl++) {
                    int32_t a = 0;
                    sc[tl] = quantize_tile_i8(o + (size_t)tl * kTileK, kTileK, q1 + (size_t)tl * kTileK, &a);
                    A[(size_t)t * ntile_u + tl] = a;
                }
            }
            pool->barrier(tid);

            const int u0_u = (int)((long long)tid * ngrp_u / nthr), u1_u = (int)((long long)(tid + 1) * ngrp_u / nthr);
            float* yE = s.yE.data();
            for (int u = u0_u; u < u1_u;) {
                const int jb = u / 8, lo = u % 8, hi = std::min(8, lo + (u1_u - u));
                for (int ch = 0; ch < 4; ch++) {
                    const int rb = jb + ch * rbH;
                    NibView vw = nv_u; vw.rg0 = lo; vw.rg1 = hi;
                    nibble_gemm(isa, vw, s.q.data(), qs_u, A, tc, yE, (size_t)rp_u, rb, rb + 1, zsc);
                }
                alignas(32) float u_loc[4 * 64];
                const int r0 = lo * 8, r1 = hi * 8, nc = r1 - r0;
                for (int t = 0; t < tc; t++) {
                    const float* pa = yE + (size_t)t * rp_u;
                    for (int ch = 0; ch < 4; ch++) {
                        const int off = (jb + ch * rbH) * kRowBlock + r0;
                        std::memcpy(u_loc + ch * 64, pa + off, (size_t)nc * sizeof(float));
                    }
                    ops.mix_loc_at_fn(ops.ctx, t0 + t, norm_sub + (size_t)t * n_d, u_loc, jb * kRowBlock + r0, jb * kRowBlock + r1);
                }
                u += hi - lo;
            }
            if (t0 + C_sub < T) pool->barrier(tid);
        }
    });
    return true;
}

void linear_forward(const LbLinear& w, Isa isa, const float* x, int T, float* y, bool use_res, LinearScratch& s, ThreadPool* pool) {
    if (w.is_qk()) {
        LinJob jb;
        jb.nw = 1; jb.w[0] = &w; jb.x = x; jb.T = T; jb.y[0] = y;
        qk_forward_jobs(&jb, 1, isa, s, pool);
        return;
    }
    if (w.is_f16()) {
        const uint16_t* wp = w.f16.w;
        const int m = w.m, n = w.n;
        auto fn = [&](int r) {
            const uint16_t* wr = wp + (size_t)r * n;
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                float s4[4];
                dot_f16_x4(x + (size_t)t * n, (size_t)n, wr, n, s4);
                for (int k = 0; k < 4; k++) y[(size_t)(t + k) * m + r] = s4[k];
            }
            for (; t < T; t++) y[(size_t)t * m + r] = dot_f16(x + (size_t)t * n, wr, n);
        };
        if (pool && pool->size() > 1 && m >= 16) {
            // chunk rows (~4 tasks per thread): one task per row means thousands of atomic
            // done_ increments on the same cache line - on small hot gemvs (MTP fc 2048x2048,
            // T<=4) that costs milliseconds per pass instead of microseconds
            const int ntask = std::max(1, pool->size() * 4);
            const int chunk = (m + ntask - 1) / ntask;
            pool->run((m + chunk - 1) / chunk, [&](int ti) {
                for (int r = ti * chunk, r1 = std::min(m, (ti + 1) * chunk); r < r1; r++) fn(r);
            });
        } else for (int r = 0; r < m; r++) fn(r);
        if (!w.bias.empty())
            for (int t = 0; t < T; t++)
                for (int i = 0; i < m; i++) y[(size_t)t * m + i] += w.bias[i];
        return;
    }
    ensure_isa(w, isa);
    static const bool hcw_nofill = [] { const char* e = lb::env_get("HCW_NOFILL"); return !e || std::atoi(e) != 0; }();
    // nibble / i3 linears overwrite every output element (o[r] = scale * acc), so the pre-zeroing is dead work for them
    if (!(hcw_nofill && (w.is_nibble() || w.is_i3()))) std::fill(y, y + (size_t)T * w.m, 0.f);
    const int chunk = (w.is_nibble() || w.is_i3()) ? sub_tokens() : kMaxBatch;
    for (int t0 = 0; t0 < T; t0 += chunk) {
        int c = std::min(chunk, T - t0);
        const float* xc = x + (size_t)t0 * w.n;
        float* yc = y + (size_t)t0 * w.m;
        if (w.is_nibble() || w.is_i3()) { const LbLinear* wp = &w; nibble_forward_multi(&wp, 1, isa, xc, c, &yc, s, pool); continue; }
        if (w.is_grid()) { const LbLinear* wp = &w; grid_forward_multi(&wp, 1, isa, xc, c, &yc, s, pool); continue; }
        path_forward_chunk(w.prim, isa, xc, c, yc, s, pool);
        if (use_res && w.has_res()) path_forward_chunk(w.res, isa, xc, c, yc, s, pool);
    }
    if (!w.bias.empty())
        for (int t = 0; t < T; t++)
            for (int i = 0; i < w.m; i++) y[(size_t)t * w.m + i] += w.bias[i];
}

#include "apex_moe.inl"

}  // namespace lb
