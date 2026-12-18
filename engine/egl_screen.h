// Screened EAGLE-3 draft output layer (proposals only; the target's verify pass is untouched).
// Screen: 1 bit per weight (sign) x one fp16 mean|w| per (row, 128-column tile), scored FastScan-style (vpshufb over 4-dim groups, the
// activations cut to 6 bit so that a table entry fits u8). Rerank: the top-N screen rows with the exact int4 arithmetic of nibble_gemm
// (Z = 2S - 15A per tile, fma in tile order with gs[r,t] * ss[t]), so their scores are bit-identical to the full int4 head.
// Layout: [block of 32 rows][tile 16] -> 512 B codes (32 groups x 16 B; byte b: low nibble row b, high nibble row b + 16) + 32 x fp16 scale.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>

#include "nibble_gemv.h"
#include "threadpool.h"

namespace lb {

class DraftScreen {
public:
    static constexpr int kMaxTiles = 32, kBlk = 32, kCell = 576;
    bool ready() const { return rows_ > 0; }
    size_t bytes() const { return (size_t)nblk_ * tiles_ * kCell; }
    // w / gs: the .n4 matrix as in NibView (rows padded to 64, cols multiple of 128)
    __attribute__((target("avx2,fma,f16c"))) bool build(const uint8_t* w, const float* gs, int rows, int cols) {
        if (cols <= 0 || cols % 128 || cols / 128 > kMaxTiles || rows % 64 || rows <= 0) return false;
        tiles_ = cols / 128;
        rows_ = rows; nblk_ = rows / kBlk; w_ = w; gs_ = gs;
        store_.assign(bytes() + 64, 0);
        d_ = (uint8_t*)(((uintptr_t)store_.data() + 63) & ~(uintptr_t)63);
        for (int r = 0; r < rows; r++)
            for (int t = 0; t < tiles_; t++) {
                const uint8_t* wr = w + ((size_t)(r / 64) * tiles_ + t) * kNibTileBytes + (size_t)(r % 64) * 64;
                const float unit = 2.f * gs[((size_t)(r / 64) * tiles_ + t) * 64 + r % 64];
                float val[128], sum = 0.f;
                for (int i = 0; i < 64; i++) { val[i] = ((wr[i] & 15) - 7.5f) * unit; val[64 + i] = ((wr[i] >> 4) - 7.5f) * unit; }
                for (int c = 0; c < 128; c++) sum += std::fabs(val[c]);
                uint8_t* cell = d_ + ((size_t)(r / kBlk) * tiles_ + t) * kCell;
                const int k = r % kBlk;
                for (int g = 0; g < 32; g++) {
                    int code = 0;
                    for (int i = 0; i < 4; i++) code |= (val[4 * g + i] >= 0.f) << i;
                    cell[g * 16 + (k & 15)] |= (uint8_t)(code << (k < 16 ? 0 : 4));
                }
                ((uint16_t*)(cell + 512))[k] = (uint16_t)_cvtss_sh(sum / 128.f, _MM_FROUND_TO_NEAREST_INT);
            }
        score_.assign((size_t)rows_ + 8, 0.f);
        return true;
    }
    // x = the f32 head input (2048). Fills score() with the screen estimate of every row.
    void screen(ThreadPool& pool, const float* x) {
        make_luts(x);
        const int chunk = 21, nt = (nblk_ + chunk - 1) / chunk;
        pool.run(nt, [&](int i) { score_blocks(i * chunk, std::min(nblk_, (i + 1) * chunk)); });
    }
    const float* score() const { return score_.data(); }
    // rows of the (at least) N largest screen scores among the first valid_rows rows, ascending row order
    __attribute__((target("avx2"))) const std::vector<int>& select(int N, int n) {
        constexpr int kBins = 2048;
        const float* s = score_.data();
        __m256 hi = _mm256_set1_ps(-1e30f), lo = _mm256_set1_ps(1e30f);
        int i = 0;
        for (; i + 8 <= n; i += 8) { const __m256 v = _mm256_loadu_ps(s + i); hi = _mm256_max_ps(hi, v); lo = _mm256_min_ps(lo, v); }
        float hv[8], lv[8];
        _mm256_storeu_ps(hv, hi); _mm256_storeu_ps(lv, lo);
        float mx = hv[0], mn = lv[0];
        for (int k = 1; k < 8; k++) { mx = std::max(mx, hv[k]); mn = std::min(mn, lv[k]); }
        for (; i < n; i++) { mx = std::max(mx, s[i]); mn = std::min(mn, s[i]); }
        const float inv = (kBins - 1) / std::max(mx - mn, 1e-20f);
        hist_.assign((size_t)kBins, 0);
        bin_.resize((size_t)n + 8);
        const __m256 vmx = _mm256_set1_ps(mx), vinv = _mm256_set1_ps(inv);
        for (i = 0; i + 8 <= n; i += 8) _mm256_storeu_si256((__m256i*)&bin_[i], _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(vmx, _mm256_loadu_ps(s + i)), vinv)));
        for (; i < n; i++) bin_[i] = (int)((mx - s[i]) * inv);
        for (i = 0; i < n; i++) hist_[(size_t)std::min(bin_[i], kBins - 1)]++;
        int cut = 0, tot = 0;
        for (; cut < kBins - 1; cut++) { tot += hist_[(size_t)cut]; if (tot >= N) break; }
        cand_.clear();
        const __m256i vc = _mm256_set1_epi32(cut);
        for (i = 0; i + 8 <= n; i += 8) {
            int m = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_loadu_si256((const __m256i*)&bin_[i]), vc))) & 255;
            while (m) { cand_.push_back(i + __builtin_ctz(m)); m &= m - 1; }
        }
        for (; i < n; i++) if (bin_[i] <= cut) cand_.push_back(i);
        return cand_;
    }
    // exact int4 scores of cand[0..n): q8 = int8 activations (2048), A / ss per tile as for nibble_gemm. out[i] = score of cand[i]
    void rerank(ThreadPool& pool, const int* cand, int n, const int8_t* q8, const int32_t* A, const float* ss, float* out) const {
        const int per = 32, nt = (n + per - 1) / per;
        pool.run(nt, [&](int i) { rerank_range(cand, i * per, std::min(n, (i + 1) * per), q8, A, ss, out); });
    }

private:
    void make_luts(const float* x) {
        for (int t = 0; t < tiles_; t++) {
            float amax = 0.f;
            for (int c = 0; c < 128; c++) amax = std::max(amax, std::fabs(x[t * 128 + c]));
            const float inv = amax > 0.f ? 31.f / amax : 0.f;
            qs_[t] = amax > 0.f ? amax / 31.f : 1.f;
            int q6[128];
            for (int c = 0; c < 128; c++) q6[c] = std::clamp((int)std::lrint(x[t * 128 + c] * inv), -31, 31);
            for (int g = 0; g < 32; g++) {
                uint8_t* L = lut_ + (t * 32 + g) * 16;
                const int a = q6[4 * g], b = q6[4 * g + 1], c = q6[4 * g + 2], d = q6[4 * g + 3];
                const int qv[4] = {a, b, c, d};
                int e[16];
                e[0] = 124 - a - b - c - d;
                for (int i = 1; i < 16; i++) e[i] = e[i & (i - 1)] + 2 * qv[__builtin_ctz(i)];
                for (int i = 0; i < 16; i++) L[i] = (uint8_t)e[i];
            }
        }
    }
    __attribute__((target("avx2,fma,f16c"))) void score_blocks(int b0, int b1) {
        const __m256i m0f = _mm256_set1_epi8(15);
        const __m128i off = _mm_set1_epi16(32 * 124);
        for (int b = b0; b < b1; b++) {
            __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            const uint8_t* base = d_ + (size_t)b * tiles_ * kCell;
            for (int t = 0; t < tiles_; t++) {
                const uint8_t* cell = base + (size_t)t * kCell;
                const uint8_t* L = lut_ + t * 512;
                __m256i la = _mm256_setzero_si256(), lb_ = _mm256_setzero_si256(), ha = _mm256_setzero_si256(), hb = _mm256_setzero_si256();
                for (int p = 0; p < 16; p++) {
                    const __m256i code = _mm256_load_si256((const __m256i*)(cell + p * 32));
                    const __m256i lut = _mm256_load_si256((const __m256i*)(L + p * 32));
                    const __m256i rl = _mm256_shuffle_epi8(lut, _mm256_and_si256(code, m0f));
                    const __m256i rh = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(code, 4), m0f));
                    la = _mm256_add_epi16(la, rl); lb_ = _mm256_add_epi16(lb_, _mm256_srli_epi16(rl, 8));
                    ha = _mm256_add_epi16(ha, rh); hb = _mm256_add_epi16(hb, _mm256_srli_epi16(rh, 8));
                }
                const __m256 st = _mm256_set1_ps(qs_[t]);
                const __m256i ev[2] = {_mm256_sub_epi16(la, _mm256_slli_epi16(lb_, 8)), _mm256_sub_epi16(ha, _mm256_slli_epi16(hb, 8))};
                const __m256i od[2] = {lb_, hb};
                for (int h = 0; h < 2; h++) {
                    const __m128i e = _mm_add_epi16(_mm256_castsi256_si128(ev[h]), _mm256_extracti128_si256(ev[h], 1));
                    const __m128i o = _mm_add_epi16(_mm256_castsi256_si128(od[h]), _mm256_extracti128_si256(od[h], 1));
                    const __m128i z0 = _mm_sub_epi16(_mm_unpacklo_epi16(e, o), off), z1 = _mm_sub_epi16(_mm_unpackhi_epi16(e, o), off);
                    const __m256 s0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(cell + 512 + h * 32))), st);
                    const __m256 s1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i*)(cell + 512 + h * 32 + 16))), st);
                    acc[2 * h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(z0)), s0, acc[2 * h]);
                    acc[2 * h + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(z1)), s1, acc[2 * h + 1]);
                }
            }
            for (int i = 0; i < 4; i++) _mm256_storeu_ps(&score_[(size_t)b * kBlk + i * 8], acc[i]);
        }
    }
    __attribute__((target("avx2,fma"))) static inline __m256i red8(const __m256i* s) {
        const __m256i u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(s[0], s[1]), _mm256_unpackhi_epi32(s[0], s[1]));
        const __m256i u23 = _mm256_add_epi32(_mm256_unpacklo_epi32(s[2], s[3]), _mm256_unpackhi_epi32(s[2], s[3]));
        const __m256i u45 = _mm256_add_epi32(_mm256_unpacklo_epi32(s[4], s[5]), _mm256_unpackhi_epi32(s[4], s[5]));
        const __m256i u67 = _mm256_add_epi32(_mm256_unpacklo_epi32(s[6], s[7]), _mm256_unpackhi_epi32(s[6], s[7]));
        const __m256i a = _mm256_add_epi32(_mm256_unpacklo_epi64(u01, u23), _mm256_unpackhi_epi64(u01, u23));
        const __m256i b = _mm256_add_epi32(_mm256_unpacklo_epi64(u45, u67), _mm256_unpackhi_epi64(u45, u67));
        return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
    }
    __attribute__((target("avx2,fma"))) void rerank_range(const int* cand, int a, int b, const int8_t* q8, const int32_t* A, const float* ss, float* out) const {
        const __m256i m0f = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
        for (int g0 = a; g0 < b; g0 += 8) {
            int r[8];
            for (int j = 0; j < 8; j++) r[j] = cand[std::min(g0 + j, b - 1)];
            for (int j = 0; j < 8; j++) {   // prefetch the next group's rows (tiles_ lines each, 4 KB apart)
                if (g0 + 8 + j >= b) break;
                const int rn = cand[g0 + 8 + j];
                const uint8_t* wn = w_ + (size_t)(rn / 64) * tiles_ * kNibTileBytes + (size_t)(rn % 64) * 64;
                for (int t = 0; t < tiles_; t++) _mm_prefetch((const char*)(wn + (size_t)t * kNibTileBytes), _MM_HINT_T0);
            }
            __m256 acc = _mm256_setzero_ps();
            for (int t = 0; t < tiles_; t++) {
                const __m256i a0 = _mm256_loadu_si256((const __m256i*)(q8 + t * 128)), a1 = _mm256_loadu_si256((const __m256i*)(q8 + t * 128 + 32));
                const __m256i a2 = _mm256_loadu_si256((const __m256i*)(q8 + t * 128 + 64)), a3 = _mm256_loadu_si256((const __m256i*)(q8 + t * 128 + 96));
                __m256i s[8];
                float g[8];
                for (int j = 0; j < 8; j++) {
                    const size_t blk = (size_t)(r[j] / 64) * tiles_ + t;
                    const uint8_t* wr = w_ + blk * kNibTileBytes + (size_t)(r[j] % 64) * 64;
                    g[j] = gs_[blk * 64 + r[j] % 64] * ss[t];
                    const __m256i wx = _mm256_loadu_si256((const __m256i*)wr), wy = _mm256_loadu_si256((const __m256i*)(wr + 32));
                    const __m256i lx = _mm256_and_si256(wx, m0f), ly = _mm256_and_si256(wy, m0f);
                    const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f), hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f);
                    const __m256i p = _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(lx, a0), _mm256_maddubs_epi16(ly, a1)),
                                                       _mm256_add_epi16(_mm256_maddubs_epi16(hx, a2), _mm256_maddubs_epi16(hy, a3)));
                    s[j] = _mm256_madd_epi16(p, ones);
                }
                const __m256i z = _mm256_sub_epi32(_mm256_slli_epi32(red8(s), 1), _mm256_set1_epi32(15 * A[t]));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), _mm256_loadu_ps(g), acc);
            }
            float v[8];
            _mm256_storeu_ps(v, acc);
            for (int j = 0; j < 8 && g0 + j < b; j++) out[g0 + j] = v[j];
        }
    }
    int rows_ = 0, nblk_ = 0, tiles_ = 16;
    const uint8_t* w_ = nullptr;
    const float* gs_ = nullptr;
    std::vector<uint8_t> store_;
    uint8_t* d_ = nullptr;
    alignas(32) uint8_t lut_[kMaxTiles * 32 * 16];
    float qs_[kMaxTiles];
    std::vector<float> score_;
    std::vector<int> bin_, hist_, cand_;
};

}  // namespace lb
