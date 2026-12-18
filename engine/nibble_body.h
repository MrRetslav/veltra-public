// Textually included three times from nibble_gemv.cpp with NB_FN / NB_ATTR / NB_MODE defined (0: AVX2 maddubs, 1: ymm vpdpbusd, 2: zmm vpdpbusd).
// (g++ cannot inline always_inline intrinsics into a body whose target attribute differs, so each ISA gets its own copy.)
#if NB_MODE == 0
template <int TG, bool HAS_SS, bool F16_GS>
NB_AVX2 static inline void nb_tile_rg_avx2(const NibView& v, const uint8_t* wt, const float* g, const uint16_t* g16,
                                           const int8_t* q, size_t qs, const int32_t* A, const float* ss,
                                           int e0, int t, float acc[][8][8],
                                           const __m256i& m0f, const __m256i& ones, const __m256& vhalf) {
    const int nt = v.ntile;
    const int vb = v.bits ? v.bits : g_nib_bits;
    const int noff = vb <= 2 ? 12 : (vb == 3 ? 14 : 15);
    const int8_t* ap[TG];
    int a15[TG];
    float ssk[HAS_SS ? TG : 1];
    for (int k = 0; k < TG; k++) {
        ap[k] = q + (size_t)(e0 + k) * qs + (size_t)t * 128;
        a15[k] = noff * A[(size_t)(e0 + k) * nt + t];
        if constexpr (HAS_SS) ssk[k] = ss[(size_t)(e0 + k) * nt + t];
    }
    for (int rg = v.rg0; rg < v.rg1; rg++) {
        NB_PF_RG(wt, rg);
#define NB_ROW_DOT(J, OUT_K) do { \
            const uint8_t* wr = wt + (rg * 8 + (J)) * 64; \
            const __m256i wx = _mm256_loadu_si256((const __m256i*)wr), wy = _mm256_loadu_si256((const __m256i*)(wr + 32)); \
            const __m256i lx = _mm256_and_si256(wx, m0f), ly = _mm256_and_si256(wy, m0f); \
            const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f), hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f); \
            for (int k = 0; k < TG; k++) { \
                const __m256i a0 = _mm256_loadu_si256((const __m256i*)(ap[k])), a1 = _mm256_loadu_si256((const __m256i*)(ap[k] + 32)); \
                const __m256i a2 = _mm256_loadu_si256((const __m256i*)(ap[k] + 64)), a3 = _mm256_loadu_si256((const __m256i*)(ap[k] + 96)); \
                const __m256i p = _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(lx, a0), _mm256_maddubs_epi16(ly, a1)), \
                                                   _mm256_add_epi16(_mm256_maddubs_epi16(hx, a2), _mm256_maddubs_epi16(hy, a3))); \
                (OUT_K)[k] = _mm256_madd_epi16(p, ones); \
            } \
        } while (0)
        __m256i r0[TG], r1[TG], u01[TG], a[TG];
        NB_ROW_DOT(0, r0); NB_ROW_DOT(1, r1);
        for (int k = 0; k < TG; k++) u01[k] = _mm256_add_epi32(_mm256_unpacklo_epi32(r0[k], r1[k]), _mm256_unpackhi_epi32(r0[k], r1[k]));
        NB_ROW_DOT(2, r0); NB_ROW_DOT(3, r1);
        for (int k = 0; k < TG; k++) {
            const __m256i u23 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0[k], r1[k]), _mm256_unpackhi_epi32(r0[k], r1[k]));
            a[k] = _mm256_add_epi32(_mm256_unpacklo_epi64(u01[k], u23), _mm256_unpackhi_epi64(u01[k], u23));
        }
        NB_ROW_DOT(4, r0); NB_ROW_DOT(5, r1);
        for (int k = 0; k < TG; k++) u01[k] = _mm256_add_epi32(_mm256_unpacklo_epi32(r0[k], r1[k]), _mm256_unpackhi_epi32(r0[k], r1[k]));
        NB_ROW_DOT(6, r0); NB_ROW_DOT(7, r1);
#undef NB_ROW_DOT
        const __m256 gv0 = F16_GS ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(g16 + rg * 8))), vhalf)
                                  : _mm256_loadu_ps(g + rg * 8);
        for (int k = 0; k < TG; k++) {
            const __m256i u67 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0[k], r1[k]), _mm256_unpackhi_epi32(r0[k], r1[k]));
            const __m256i b = _mm256_add_epi32(_mm256_unpacklo_epi64(u01[k], u67), _mm256_unpackhi_epi64(u01[k], u67));
            const __m256i red = _mm256_add_epi32(_mm256_permute2x128_si256(a[k], b, 0x20), _mm256_permute2x128_si256(a[k], b, 0x31));
            const __m256i z = _mm256_sub_epi32(_mm256_slli_epi32(red, 1), _mm256_set1_epi32(a15[k]));
            const __m256 gv = HAS_SS ? _mm256_mul_ps(gv0, _mm256_set1_ps(ssk[k])) : gv0;
            _mm256_store_ps(acc[k][rg], _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), gv, _mm256_load_ps(acc[k][rg])));
        }
    }
}

template <int TG, bool HAS_SS, bool F16_GS>
NB_AVX2 __attribute__((noinline)) static void nb_rb_avx2_impl(const NibView& v, int rb, const int8_t* q, size_t qs, const int32_t* A, const float* ss, int e0,
                                    float* yE, size_t yst) {
    const int nt = v.ntile;
    const int vb = v.bits ? v.bits : g_nib_bits;
    const uint8_t nmask = vb <= 2 ? 0x0C : (vb == 3 ? 0x0E : 0x0F);
    alignas(32) float acc[TG][8][8];
    std::memset(acc, 0, sizeof acc);
    int opos[TG];
    for (int k = 0; k < TG; k++) opos[k] = 0;
    const __m256i m0f = _mm256_set1_epi8((char)nmask), ones = _mm256_set1_epi16(1);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const uint8_t* wb = v.w + (size_t)rb * nt * kNibTileBytes;
    const float* gb = F16_GS ? nullptr : (v.gs + (size_t)rb * nt * 64);
    const uint16_t* gb16 = F16_GS ? (v.gs16 + (size_t)rb * nt * 64) : nullptr;
    for (int t = 0; t < nt; t++) {
        const uint8_t* wt = wb + (size_t)t * kNibTileBytes;
        const float* g = F16_GS ? nullptr : (gb + (size_t)t * 64);
        const uint16_t* g16 = F16_GS ? (gb16 + (size_t)t * 64) : nullptr;
        nb_tile_rg_avx2<TG, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0, t, acc, m0f, ones, vhalf);
        if (v.ol) {   // sparse outlier residual of the slots handled here (columns of this tile), dequantised from the L1-resident tile
            const NibOl& O = *v.ol;
            const int tg = t + v.ol_t0;
            for (int k = 0; k < TG; k++) {
                const int e = e0 + k;
                if (e >= O.nslots) continue;
                const int cnt = O.cnt[e];
                if (!cnt) continue;
                const int32_t* oi = O.idx + (size_t)e * O.cap; const float* ov = O.val + (size_t)e * O.cap;
                int p = opos[k];
                while (p < cnt && (oi[p] >> 7) < tg) p++;
                while (p < cnt && (oi[p] >> 7) == tg) {
                    const int kk = oi[p] & 127, qu = kk >> 5, off = (qu & 1) * 32 + (kk & 31), sh = (qu >> 1) * 4;
                    alignas(16) uint8_t bq[64];
                    for (int r = 0; r < 64; r++) bq[r] = wt[r * 64 + off];
                    const __m256 vs2 = _mm256_set1_ps(2.f * ov[p] * O.inv[e]);
                    const __m128i shv = _mm_cvtsi32_si128(sh), m15 = _mm_set1_epi8(15);
                    for (int rg = v.rg0; rg < v.rg1; rg++) {
                        const __m128i qq = _mm_and_si128(_mm_srl_epi16(_mm_loadl_epi64((const __m128i*)(bq + rg * 8)), shv), m15);
                        const __m256 w = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qq)), _mm256_set1_ps(7.5f));
                        const __m256 gv0 = F16_GS ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(g16 + rg * 8))), vhalf) : _mm256_loadu_ps(g + rg * 8);
                        _mm256_store_ps(acc[k][rg], _mm256_fmadd_ps(_mm256_mul_ps(gv0, vs2), w, _mm256_load_ps(acc[k][rg])));
                    }
                    p++;
                }
                opos[k] = p;
            }
        }
    }
    for (int k = 0; k < TG; k++) std::memcpy(yE + (size_t)(e0 + k) * yst + (size_t)rb * 64 + (size_t)v.rg0 * 8, &acc[k][v.rg0][0], (size_t)(v.rg1 - v.rg0) * 8 * sizeof(float));
}

template <bool HAS_SS, bool F16_GS>
NB_AVX2 __attribute__((noinline)) static void nb_rb_avx2_wide_impl(const NibView& v, int rb, const int8_t* q, size_t qs, const int32_t* A, const float* ss, int e0, int nb,
                                         float* yE, size_t yst) {
    const int nt = v.ntile;
    const int vb = v.bits ? v.bits : g_nib_bits;
    const uint8_t nmask = vb <= 2 ? 0x0C : (vb == 3 ? 0x0E : 0x0F);
    alignas(32) float acc[16][8][8];
    std::memset(acc, 0, (size_t)nb * 64 * sizeof(float));
    int opos[16];
    for (int k = 0; k < nb; k++) opos[k] = 0;
    const __m256i m0f = _mm256_set1_epi8((char)nmask), ones = _mm256_set1_epi16(1);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const uint8_t* wb = v.w + (size_t)rb * nt * kNibTileBytes;
    const float* gb = F16_GS ? nullptr : (v.gs + (size_t)rb * nt * 64);
    const uint16_t* gb16 = F16_GS ? (v.gs16 + (size_t)rb * nt * 64) : nullptr;
    const int rem = nb - 8;
    for (int t = 0; t < nt; t++) {
        const uint8_t* wt = wb + (size_t)t * kNibTileBytes;
        const float* g = F16_GS ? nullptr : (gb + (size_t)t * 64);
        const uint16_t* g16 = F16_GS ? (gb16 + (size_t)t * 64) : nullptr;
        nb_tile_rg_avx2<8, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0, t, &acc[0], m0f, ones, vhalf);
        switch (rem) {
            case 1: nb_tile_rg_avx2<1, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            case 2: nb_tile_rg_avx2<2, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            case 3: nb_tile_rg_avx2<3, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            case 4: nb_tile_rg_avx2<4, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            case 5: nb_tile_rg_avx2<5, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            case 6: nb_tile_rg_avx2<6, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            case 7: nb_tile_rg_avx2<7, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
            default: nb_tile_rg_avx2<8, HAS_SS, F16_GS>(v, wt, g, g16, q, qs, A, ss, e0 + 8, t, &acc[8], m0f, ones, vhalf); break;
        }
        if (v.ol) {
            const NibOl& O = *v.ol;
            const int tg = t + v.ol_t0;
            for (int k = 0; k < nb; k++) {
                const int e = e0 + k;
                if (e >= O.nslots) continue;
                const int cnt = O.cnt[e];
                if (!cnt) continue;
                const int32_t* oi = O.idx + (size_t)e * O.cap; const float* ov = O.val + (size_t)e * O.cap;
                int p = opos[k];
                while (p < cnt && (oi[p] >> 7) < tg) p++;
                while (p < cnt && (oi[p] >> 7) == tg) {
                    const int kk = oi[p] & 127, qu = kk >> 5, off = (qu & 1) * 32 + (kk & 31), sh = (qu >> 1) * 4;
                    alignas(16) uint8_t bq[64];
                    for (int r = 0; r < 64; r++) bq[r] = wt[r * 64 + off];
                    const __m256 vs2 = _mm256_set1_ps(2.f * ov[p] * O.inv[e]);
                    const __m128i shv = _mm_cvtsi32_si128(sh), m15 = _mm_set1_epi8(15);
                    for (int rg = v.rg0; rg < v.rg1; rg++) {
                        const __m128i qq = _mm_and_si128(_mm_srl_epi16(_mm_loadl_epi64((const __m128i*)(bq + rg * 8)), shv), m15);
                        const __m256 w = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qq)), _mm256_set1_ps(7.5f));
                        const __m256 gv0 = F16_GS ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(g16 + rg * 8))), vhalf) : _mm256_loadu_ps(g + rg * 8);
                        _mm256_store_ps(acc[k][rg], _mm256_fmadd_ps(_mm256_mul_ps(gv0, vs2), w, _mm256_load_ps(acc[k][rg])));
                    }
                    p++;
                }
                opos[k] = p;
            }
        }
    }
    for (int k = 0; k < nb; k++) std::memcpy(yE + (size_t)(e0 + k) * yst + (size_t)rb * 64 + (size_t)v.rg0 * 8, &acc[k][v.rg0][0], (size_t)(v.rg1 - v.rg0) * 8 * sizeof(float));
}

template <int TG> NB_ATTR static void NB_FN(const NibView& v, int rb, const int8_t* q, size_t qs, const int32_t* A, const float* ss, int e0,
                                      float* yE, size_t yst) {
    if (v.gs16) {
        if (ss) nb_rb_avx2_impl<TG, true, true>(v, rb, q, qs, A, ss, e0, yE, yst);
        else nb_rb_avx2_impl<TG, false, true>(v, rb, q, qs, A, nullptr, e0, yE, yst);
    } else {
        if (ss) nb_rb_avx2_impl<TG, true, false>(v, rb, q, qs, A, ss, e0, yE, yst);
        else nb_rb_avx2_impl<TG, false, false>(v, rb, q, qs, A, nullptr, e0, yE, yst);
    }
}
#else
template <int TG> NB_ATTR static void NB_FN(const NibView& v, int rb, const int8_t* q, size_t qs, const int32_t* A, const float* ss, int e0,
                                      float* yE, size_t yst) {
    const int nt = v.ntile;
    const int vb = v.bits ? v.bits : g_nib_bits;
    const uint8_t nmask = vb <= 2 ? 0x0C : (vb == 3 ? 0x0E : 0x0F);
    const int noff = vb <= 2 ? 12 : (vb == 3 ? 14 : 15);
    alignas(32) float acc[TG][8][8];
    std::memset(acc, 0, sizeof acc);
    const __m256i m0f = _mm256_set1_epi8((char)nmask), ones = _mm256_set1_epi16(1);
    (void)m0f; (void)ones;
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const uint8_t* wb = v.w + (size_t)rb * nt * kNibTileBytes;
    const float* gb = v.gs ? v.gs + (size_t)rb * nt * 64 : nullptr;
    const uint16_t* gb16 = v.gs16 ? v.gs16 + (size_t)rb * nt * 64 : nullptr;
    for (int t = 0; t < nt; t++) {
        const uint8_t* wt = wb + (size_t)t * kNibTileBytes;
        const float* g = gb ? gb + (size_t)t * 64 : nullptr;
        const uint16_t* g16 = gb16 ? gb16 + (size_t)t * 64 : nullptr;
        const int8_t* ap[TG];
        int a15[TG];
        float ssk[TG];
        for (int k = 0; k < TG; k++) {
            ap[k] = q + (size_t)(e0 + k) * qs + (size_t)t * 128;
            a15[k] = noff * A[(size_t)(e0 + k) * nt + t];
            if (ss) ssk[k] = ss[(size_t)(e0 + k) * nt + t];
        }
        for (int rg = 0; rg < 8; rg++) {
            NB_PF_RG(wt, rg);
            __m256i s[TG][8];
            for (int j = 0; j < 8; j++) {
                const uint8_t* wr = wt + (rg * 8 + j) * 64;
#if NB_MODE == 2
                {
                    const __m512i w = _mm512_loadu_si512((const void*)wr);
                    const __m512i m512 = _mm512_set1_epi8((char)nmask);
                    const __m512i lo = _mm512_and_si512(w, m512), hi = _mm512_and_si512(_mm512_srli_epi16(w, 4), m512);
                    for (int k = 0; k < TG; k++) {
                        __m512i d = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, _mm512_loadu_si512((const void*)ap[k])), hi,
                                                        _mm512_loadu_si512((const void*)(ap[k] + 64)));
                        s[k][j] = _mm256_add_epi32(_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1));
                    }
                }
#else
                {
                    const __m256i wx = _mm256_loadu_si256((const __m256i*)wr), wy = _mm256_loadu_si256((const __m256i*)(wr + 32));
                    const __m256i lx = _mm256_and_si256(wx, m0f), ly = _mm256_and_si256(wy, m0f);
                    const __m256i hx = _mm256_and_si256(_mm256_srli_epi16(wx, 4), m0f), hy = _mm256_and_si256(_mm256_srli_epi16(wy, 4), m0f);
                    for (int k = 0; k < TG; k++) {
                        const __m256i a0 = _mm256_loadu_si256((const __m256i*)(ap[k])), a1 = _mm256_loadu_si256((const __m256i*)(ap[k] + 32));
                        const __m256i a2 = _mm256_loadu_si256((const __m256i*)(ap[k] + 64)), a3 = _mm256_loadu_si256((const __m256i*)(ap[k] + 96));
                        {
                            __m256i d = _mm256_dpbusd_epi32(_mm256_setzero_si256(), lx, a0);
                            d = _mm256_dpbusd_epi32(d, ly, a1);
                            d = _mm256_dpbusd_epi32(d, hx, a2);
                            s[k][j] = _mm256_dpbusd_epi32(d, hy, a3);
                        }
                    }
                }
#endif
            }
            const __m256 gv0 = g16 ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(g16 + rg * 8))), vhalf)
                                   : _mm256_loadu_ps(g + rg * 8);
            for (int k = 0; k < TG; k++) {
                const __m256i z = _mm256_sub_epi32(_mm256_slli_epi32(nb_red8(s[k]), 1), _mm256_set1_epi32(a15[k]));
                const __m256 gv = ss ? _mm256_mul_ps(gv0, _mm256_set1_ps(ssk[k])) : gv0;
                _mm256_store_ps(acc[k][rg], _mm256_fmadd_ps(_mm256_cvtepi32_ps(z), gv, _mm256_load_ps(acc[k][rg])));
            }
        }
    }
    for (int k = 0; k < TG; k++) std::memcpy(yE + (size_t)(e0 + k) * yst + (size_t)rb * 64, acc[k], 64 * sizeof(float));
}
#endif
