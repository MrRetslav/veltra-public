// Gated DeltaNet kernels (Qwen3.5 / Qwen3.6 hybrid models, docs/qwen36_lbt_contract.md section 0.7).
// One value head, one token:   S [dk][dv] f32 (row-major, dv contiguous)
//   kvm[j]   = sum_i Sin[i][j] * k[i]
//   delta[j] = (v[j] - a * kvm[j]) * beta                      (a = exp(g), the decay of this token)
//   Sout[i][j] = fma(k[i], delta[j], a * Sin[i][j])             (== HF: S = S*a + k (x) delta, with the decay applied first)
//   o[j]     = sum_i Sout[i][j] * q[i]
// Sin may equal Sout (in place). Every summation runs in a fixed order, so the result does not depend on how many tokens are processed per call
// (decode T=1 == verify chain == prefill) and a replay of logged (k, delta, a) reproduces the state bit for bit.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace lb {

// nt = true: the new state is written with non-temporal stores (same values, no read of the destination lines); use it for the last token of a chunk.
void dn_head_step(int dk, int dv, const float* Sin, float* Sout, const float* q, const float* k, const float* v, float a, float beta,
                  float* delta, float* o, bool nt = false);
// The same step restricted to the columns [jc0, jc1) (multiples of 32; delta / o are written at [jc0, jc1) of the given pointers). Columns are independent, so
// any split of the columns gives the same bits as dn_head_step. Needs dn_cols_ok(dv); Sin == Sout (in place) is allowed.
void dn_head_step_cols(int dk, int dv, int jc0, int jc1, const float* Sin, float* Sout, const float* q, const float* k, const float* v, float a, float beta,
                       float* delta, float* o, bool nt);
bool dn_cols_ok(int dv);
// Multi-token column-blocked chain over columns [jc0, jc1) (multiples of 32; full head when jc0=0, jc1=dv).
// Keeps each 32-column slice [dk][32] hot in a 64-byte-aligned L1D scratch buffer across t = 0..T-1, reading Sin once (t=0)
// and writing Sout once (t=T-1, non-temporal when nt=true and Sout is 32-byte aligned and Sin != Sout).
// Exact same fp32 arithmetic and dk summation order as calling dn_head_step for t = 0..T-1; Sin is never modified when Sin != Sout.
// Every token t writes its delta to delta + t * d_stride + [jc0..jc1) and output to o + t * o_stride + [jc0..jc1).
void dn_head_chain_cols(int dk, int dv, int jc0, int jc1, int T, const float* Sin, float* Sout,
                        const float* q, size_t q_stride, const float* k, size_t k_stride, const float* v, size_t v_stride,
                        const float* a, size_t a_stride, const float* beta, size_t b_stride,
                        float* delta, size_t d_stride, float* o, size_t o_stride, bool nt = false);
// S = fma(k, delta, a * S), in place: exactly the state update of dn_head_step (used to roll the state forward from a log after a rejected draft).
void dn_head_replay(int dk, int dv, float* S, const float* k, const float* delta, float a);
// Sout = fma(k, delta, a * Sin) (Sin may equal Sout): the same update, but reading one buffer and writing another, so a rollback needs no copy first.
void dn_head_replay2(int dk, int dv, const float* Sin, float* Sout, const float* k, const float* delta, float a);
// Multi-token replay: Sout = replay_0..n-1(Sin) in a single pass (each 8-float lane stays in a YMM register across t = 0..n-1).
// Eliminates intermediate RFO/write-back passes on partial speculative rollback. Sin != Sout required when nt=true.
void dn_head_replay_chain(int dk, int dv, int n, const float* Sin, float* Sout,
                          const float* k, size_t k_stride, const float* delta, size_t d_stride,
                          const float* a, size_t a_stride, bool nt = false);
// Same DeltaNet kernels with fp16 (IEEE binary16 in uint16_t) state S: read once from fp16 -> fp32 in L1D/registers, compute in fp32
// with intermediate fp16 rounding per token matching dn_head_step16/dn_head_replay16 bit for bit, write Sout once.
void dn_head_step16(int dk, int dv, const uint16_t* Sin, uint16_t* Sout, const float* q, const float* k, const float* v, float a, float beta,
                    float* delta, float* o, bool nt = false);
void dn_head_replay16(int dk, int dv, const uint16_t* Sin, uint16_t* Sout, const float* k, const float* delta, float a);
void dn_head_chain_cols16(int dk, int dv, int jc0, int jc1, int T, const uint16_t* Sin, uint16_t* Sout,
                          const float* q, size_t q_stride, const float* k, size_t k_stride, const float* v, size_t v_stride,
                          const float* a, size_t a_stride, const float* beta, size_t b_stride,
                          float* delta, size_t d_stride, float* o, size_t o_stride, bool nt = false);
void dn_head_replay_chain16(int dk, int dv, int n, const uint16_t* Sin, uint16_t* Sout,
                            const float* k, size_t k_stride, const float* delta, size_t d_stride,
                            const float* a, size_t a_stride, bool nt = false);
// Independent double-precision reference of one step (tests).
void dn_head_step_ref(int dk, int dv, const double* Sin, double* Sout, const double* q, const double* k, const double* v, double a, double beta, double* o);

// Numerical checks of the kernels (scalar/AVX2 vs double reference, in-place == out-of-place, replay == step state). Returns failures.
int run_deltanet_selftest(std::string& report);

}  // namespace lb
