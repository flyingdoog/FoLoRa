// gdn_kernels.h: the NEON kernels of the fused Gated DeltaNet op (C3, GDN_FUSED.md 4.2, 4.3, 5.3), shared by the
// kernel-speed gate (cpu_ops/bench/gdn_kbench.cpp, where they were written and timed on the phones) and the op itself
// (cpu_ops/lib/gdn_op.cpp). Moved here from gdn_kbench.cpp unchanged, except that the body of the b-token block form is
// now blk_core(), which reads the block's tokens through an accessor (the bench's and the op's data layouts differ).
// Shapes: one task = one v-head x one block of W = 64 state columns; state block [DK][W] fp32, DK = DV = 128.
//   step_fwd<M_OUT>    recurrent forward step (S' = alpha S; p = S'^T k; delta = beta (v - p); S = S' + k delta^T;
//                      o = S^T q), the only step function: the forward, the checkpoint recompute (M_OUT), the
//                      backward's replay (M_KEEP: keeps S'_t, p_t, delta_t) and sub-checkpoint regeneration (M_STATE)
//                      update the state with the same operations, so their states are bit-identical
//   step_bwd           reverse step (GDN_FUSED.md 4.2); dq~, dk^, dg, dbeta as this column block's partial sums
//   blk_core<BS>       one block of BS = 4, 8, 16 tokens of the block form (5.3), with mk_ms / gram / upd_sweep
// NEON intrinsics under __aarch64__; elsewhere GCC vector extensions with scalar fma (same operations in the same order:
// the x86 build gives the same numbers). Every fused multiply-add is explicit: compile with -ffp-contract=off.
// Everything is in namespace gdnk; UNROLL and INLINE are macros.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <time.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <x86intrin.h>
#endif

#define UNROLL _Pragma("GCC unroll 16")
#define INLINE static inline __attribute__((always_inline))

namespace gdnk {

// ------------------------------------------------------------------------------------------------- kernel shapes
constexpr int DK = 128, DV = 128;           // head dims (k, v)
constexpr int W = 64;                       // state columns per task
constexpr int NB = DV / W;                  // column blocks per head
constexpr int NVW = W / 4;                  // 4-float vectors per task row
constexpr size_t SBLK = (size_t)DK * W;     // floats in a task's state block
constexpr size_t SHEAD = (size_t)DK * DV;   // floats in a head's state

// ------------------------------------------------------------------------------------------- 4-lane fp32 vectors
#if defined(__aarch64__)
typedef float32x4_t f4;
INLINE f4 ld(const float* p) { return vld1q_f32(p); }
INLINE void st(float* p, f4 v) { vst1q_f32(p, v); }
INLINE f4 dup(float x) { return vdupq_n_f32(x); }
INLINE f4 zero() { return vdupq_n_f32(0.f); }
INLINE f4 mul(f4 a, f4 b) { return vmulq_f32(a, b); }
INLINE f4 sub(f4 a, f4 b) { return vsubq_f32(a, b); }
INLINE f4 add(f4 a, f4 b) { return vaddq_f32(a, b); }
INLINE f4 fma4(f4 acc, f4 a, f4 b) { return vfmaq_f32(acc, a, b); }  // acc + a b, one rounding
INLINE f4 fms4(f4 acc, f4 a, f4 b) { return vfmsq_f32(acc, a, b); }  // acc - a b, one rounding
template <int L> INLINE f4 fmal(f4 acc, f4 a, f4 v) { return vfmaq_laneq_f32(acc, a, v, L); }  // acc + a v[L]
template <int L> INLINE f4 fmsl(f4 acc, f4 a, f4 v) { return vfmsq_laneq_f32(acc, a, v, L); }  // acc - a v[L]
INLINE float hsum(f4 a) { return vaddvq_f32(a); }  // (a0 + a1) + (a2 + a3)
INLINE f4 hsum4(f4 a, f4 b, f4 c, f4 d) { return vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d)); }
INLINE void tr4(f4& a, f4& b, f4& c, f4& d) {  // 4x4 transpose: a = (a0 b0 c0 d0), b = (a1 b1 c1 d1), ...
  const f4 ab0 = vtrn1q_f32(a, b), ab1 = vtrn2q_f32(a, b), cd0 = vtrn1q_f32(c, d), cd1 = vtrn2q_f32(c, d);
  a = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(ab0), vreinterpretq_f64_f32(cd0)));
  b = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(ab1), vreinterpretq_f64_f32(cd1)));
  c = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(ab0), vreinterpretq_f64_f32(cd0)));
  d = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(ab1), vreinterpretq_f64_f32(cd1)));
}
INLINE f4 vmax4(f4 a, f4 b) { return vmaxq_f32(a, b); }
INLINE f4 rndn(f4 x) { return vrndnq_f32(x); }  // round to nearest, ties to even
INLINE f4 scale2n(f4 y, f4 n) {                 // y 2^n by an exponent add (n integral, no under/overflow)
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
INLINE f4 zero_below(f4 x, float lim, f4 y) { return vbslq_f32(vcltq_f32(x, vdupq_n_f32(lim)), vdupq_n_f32(0.f), y); }
#define SIMD_NAME "neon"
#else
typedef float f4 __attribute__((vector_size(16)));
INLINE f4 ld(const float* p) { f4 v; std::memcpy(&v, p, 16); return v; }
INLINE void st(float* p, f4 v) { std::memcpy(p, &v, 16); }
INLINE f4 dup(float x) { f4 r = {x, x, x, x}; return r; }
INLINE f4 zero() { f4 r = {0.f, 0.f, 0.f, 0.f}; return r; }
INLINE f4 mul(f4 a, f4 b) { return a * b; }
INLINE f4 sub(f4 a, f4 b) { return a - b; }
INLINE f4 add(f4 a, f4 b) { return a + b; }
INLINE f4 fma4(f4 acc, f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = std::fma(a[i], b[i], acc[i]); return r; }
INLINE f4 fms4(f4 acc, f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = std::fma(-a[i], b[i], acc[i]); return r; }
template <int L> INLINE f4 fmal(f4 acc, f4 a, f4 v) {
  f4 r; for (int i = 0; i < 4; i++) r[i] = std::fma(a[i], v[L], acc[i]); return r;
}
template <int L> INLINE f4 fmsl(f4 acc, f4 a, f4 v) {
  f4 r; for (int i = 0; i < 4; i++) r[i] = std::fma(-a[i], v[L], acc[i]); return r;
}
INLINE float hsum(f4 a) { return (a[0] + a[1]) + (a[2] + a[3]); }
INLINE f4 hsum4(f4 a, f4 b, f4 c, f4 d) {
  f4 r = {(a[0] + a[1]) + (a[2] + a[3]), (b[0] + b[1]) + (b[2] + b[3]), (c[0] + c[1]) + (c[2] + c[3]),
          (d[0] + d[1]) + (d[2] + d[3])};
  return r;
}
INLINE void tr4(f4& a, f4& b, f4& c, f4& d) {
  const f4 r0 = {a[0], b[0], c[0], d[0]}, r1 = {a[1], b[1], c[1], d[1]}, r2 = {a[2], b[2], c[2], d[2]},
           r3 = {a[3], b[3], c[3], d[3]};
  a = r0; b = r1; c = r2; d = r3;
}
INLINE f4 vmax4(f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = a[i] > b[i] ? a[i] : b[i]; return r; }
INLINE f4 rndn(f4 x) { f4 r; for (int i = 0; i < 4; i++) r[i] = std::nearbyint(x[i]); return r; }
INLINE f4 scale2n(f4 y, f4 n) {
  f4 r;
  for (int i = 0; i < 4; i++) {
    uint32_t b;
    float yi = y[i], ri;
    std::memcpy(&b, &yi, 4);
    b += (uint32_t)(int32_t)n[i] << 23;
    std::memcpy(&ri, &b, 4);
    r[i] = ri;
  }
  return r;
}
INLINE f4 zero_below(f4 x, float lim, f4 y) { f4 r; for (int i = 0; i < 4; i++) r[i] = x[i] < lim ? 0.f : y[i]; return r; }
#define SIMD_NAME "generic"
#endif

// exp(x) of 4 lanes for x <= 0 (the block form's decays): Cephes expf (Cody-Waite reduction by ln 2, degree-6
// polynomial) with explicit fma, ~1 ulp; below -60 (exp ~ 9e-27, far under fp32 resolution of the O(1) terms it
// multiplies) flushed to 0, the limit the underflow reaches anyway (GDN_FUSED.md 5.3): sums of g over a block reach
// the subnormal range (-87 .. -103) and subnormal operands are slow on some cores (5090 x86: b = 16 ran 3.1-3.8x
// slower than b = 8 without this, and the backward replaying from its checkpoints slower too). The same operations
// on both paths, so NEON and generic results are identical.
INLINE f4 vexp_np(f4 x) {
  x = vmax4(x, dup(-100.f));  // keeps n in int32 range; those lanes are zeroed below
  const f4 n = rndn(mul(x, dup(1.44269504088896341f)));
  f4 r = fms4(x, n, dup(0.693359375f));
  r = fms4(r, n, dup(-2.12194440e-4f));
  f4 p = dup(1.9875691500e-4f);
  p = fma4(dup(1.3981999507e-3f), p, r);
  p = fma4(dup(8.3334519073e-3f), p, r);
  p = fma4(dup(4.1665795894e-2f), p, r);
  p = fma4(dup(1.6666665459e-1f), p, r);
  p = fma4(dup(5.0000001201e-1f), p, r);
  const f4 y = add(fma4(r, p, mul(r, r)), dup(1.f));  // 1 + r + p r^2
  return zero_below(x, -60.f, scale2n(y, n));
}

// a cheap counter for in-task splits (only ratios of it are reported): the generic timer on aarch64, the TSC on x86
INLINE int64_t tick() {
#if defined(__aarch64__)
  uint64_t v;
  asm volatile("mrs %0, cntvct_el0" : "=r"(v));
  return (int64_t)v;
#elif defined(__x86_64__)
  return (int64_t)__rdtsc();
#else
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
#endif
}

// software prefetch of n 64-byte lines: RW 0 read / 1 write; LOC 3 into L1, 2 into L2
template <int RW, int LOC>
INLINE void pfl(const void* p, int n) {
  const char* c = static_cast<const char*>(p);
  for (int i = 0; i < n; i++) __builtin_prefetch(c + 64 * i, RW, LOC);
}

INLINE void load_block(float* __restrict dst, const float* __restrict src) {  // src rows have stride DV
  for (int i = 0; i < DK; i++) std::memcpy(dst + (size_t)i * W, src + (size_t)i * DV, W * sizeof(float));
}
INLINE void store_block(float* __restrict dst, const float* __restrict src) {
  for (int i = 0; i < DK; i++) std::memcpy(dst + (size_t)i * DV, src + (size_t)i * W, W * sizeof(float));
}
INLINE float dot_dk(const float* a, const float* b) {
  f4 s0 = zero(), s1 = zero(), s2 = zero(), s3 = zero();
  for (int i = 0; i < DK; i += 16) {
    s0 = fma4(s0, ld(a + i), ld(b + i));
    s1 = fma4(s1, ld(a + i + 4), ld(b + i + 4));
    s2 = fma4(s2, ld(a + i + 8), ld(b + i + 8));
    s3 = fma4(s3, ld(a + i + 12), ld(b + i + 12));
  }
  return hsum(add(add(s0, s1), add(s2, s3)));
}

// ------------------------------------------------------------------------------------------ the step function
enum { M_OUT = 0, M_KEEP = 1, M_STATE = 2 };

// One token on one task block (GDN_FUSED.md 4.3): the only step function. M_OUT (forward, writes o), M_KEEP (the
// backward's replay: keeps S'_t, p_t, delta_t), M_STATE (sub-checkpoint regeneration) update the state with the
// same operations, so their states are bit-identical.
//   S [DK][W] state block (in place); k, q [DK]; v [W]; o [W]; spk [DK][W]; pk, dk [W].
template <int MODE>
INLINE void step_fwd(float* __restrict S, const float* __restrict k, const float* __restrict q,
                     const float* __restrict v, float beta, float alpha, float* __restrict o, float* __restrict spk,
                     float* __restrict pk, float* __restrict dk) {
  const f4 va = dup(alpha);
  f4 p[NVW];
  UNROLL for (int c = 0; c < NVW; c++) p[c] = zero();
  // pass A: S'[i] = alpha S[i] (not stored), p += S'[i] k_i, rows in increasing order
  for (int i = 0; i < DK; i += 4) {
    const f4 k4 = ld(k + i);
    const float* r = S + (size_t)i * W;
    UNROLL for (int c = 0; c < NVW; c++) p[c] = fmal<0>(p[c], mul(ld(r + 4 * c), va), k4);
    UNROLL for (int c = 0; c < NVW; c++) p[c] = fmal<1>(p[c], mul(ld(r + W + 4 * c), va), k4);
    UNROLL for (int c = 0; c < NVW; c++) p[c] = fmal<2>(p[c], mul(ld(r + 2 * W + 4 * c), va), k4);
    UNROLL for (int c = 0; c < NVW; c++) p[c] = fmal<3>(p[c], mul(ld(r + 3 * W + 4 * c), va), k4);
  }
  alignas(64) float d[W];
  const f4 vb = dup(beta);
  UNROLL for (int c = 0; c < NVW; c++) st(d + 4 * c, mul(sub(ld(v + 4 * c), p[c]), vb));  // (v - p) beta
  if (MODE == M_KEEP) {
    UNROLL for (int c = 0; c < NVW; c++) st(pk + 4 * c, p[c]);
    std::memcpy(dk, d, sizeof d);
  }
  if (MODE == M_OUT) {
    // pass B in two halves of 32 columns: S[i] = fma(k_i, delta, alpha S[i]); o += S[i] q_i
    for (int hf = 0; hf < 2; hf++) {
      const int c0 = hf * (NVW / 2);
      f4 dd[NVW / 2], oo[NVW / 2];
      UNROLL for (int c = 0; c < NVW / 2; c++) { dd[c] = ld(d + 4 * (c0 + c)); oo[c] = zero(); }
      for (int i = 0; i < DK; i += 4) {
        const f4 k4 = ld(k + i), q4 = ld(q + i);
        float* r = S + (size_t)i * W + 4 * c0;
#define PB_OUT(L)                                              \
  UNROLL for (int c = 0; c < NVW / 2; c++) {                   \
    float* e = r + (L) * W + 4 * c;                            \
    const f4 s = fmal<L>(mul(ld(e), va), dd[c], k4);           \
    st(e, s);                                                  \
    oo[c] = fmal<L>(oo[c], s, q4);                             \
  }
        PB_OUT(0) PB_OUT(1) PB_OUT(2) PB_OUT(3)
#undef PB_OUT
      }
      UNROLL for (int c = 0; c < NVW / 2; c++) st(o + 4 * (c0 + c), oo[c]);
    }
  } else {
    // pass B, all 64 columns: S'[i] = alpha S[i] (kept for the reverse step in M_KEEP), S[i] = fma(k_i, delta, S'[i])
    f4 dd[NVW];
    UNROLL for (int c = 0; c < NVW; c++) dd[c] = ld(d + 4 * c);
    for (int i = 0; i < DK; i += 4) {
      const f4 k4 = ld(k + i);
      float* r = S + (size_t)i * W;
      float* sq = MODE == M_KEEP ? spk + (size_t)i * W : nullptr;
#define PB_REP(L)                                                \
  UNROLL for (int c = 0; c < NVW; c++) {                         \
    float* e = r + (L) * W + 4 * c;                              \
    const f4 s = mul(ld(e), va);                                 \
    if (MODE == M_KEEP) st(sq + (L) * W + 4 * c, s);             \
    st(e, fmal<L>(s, dd[c], k4));                                \
  }
      PB_REP(0) PB_REP(1) PB_REP(2) PB_REP(3)
#undef PB_REP
    }
  }
}

// The reverse step of one token on one task block (GDN_FUSED.md 4.2). dS [DK][W]: gradient at S_t from the later
// tokens, replaced by the gradient at S_{t-1}. sp = S'_t block, p, d = p_t, delta_t (this block's columns), w = dO_t.
// Writes dv [W] and this block's partial dq~, dk^ [DK], dg, dbeta.
INLINE void step_bwd(float* __restrict dS, const float* __restrict sp, const float* __restrict p,
                     const float* __restrict d, const float* __restrict k, const float* __restrict q,
                     const float* __restrict v, const float* __restrict w, float beta, float alpha,
                     float* __restrict dv, float* __restrict dq, float* __restrict dk, float* __restrict dg,
                     float* __restrict dbeta) {
  // pass 1 over dS, in two halves of 32 columns (u: 8 accumulators, delta: 8 registers): u = dS^T k (rows in
  // increasing order); dsd_i = dS[i] . delta (4 rows reduced together; the second half adds to the first)
  f4 u[NVW];
  alignas(64) float dsd[DK];
  for (int hf = 0; hf < 2; hf++) {
    const int c0 = hf * (NVW / 2);
    f4 uu[NVW / 2], dd[NVW / 2];
    UNROLL for (int c = 0; c < NVW / 2; c++) { uu[c] = zero(); dd[c] = ld(d + 4 * (c0 + c)); }
    for (int i = 0; i < DK; i += 4) {
      const f4 k4 = ld(k + i);
      const float* r = dS + (size_t)i * W + 4 * c0;
      f4 a0 = zero(), a1 = zero(), a2 = zero(), a3 = zero();
      UNROLL for (int c = 0; c < NVW / 2; c++) {
        const f4 x0 = ld(r + 4 * c), x1 = ld(r + W + 4 * c), x2 = ld(r + 2 * W + 4 * c), x3 = ld(r + 3 * W + 4 * c);
        uu[c] = fmal<0>(uu[c], x0, k4);
        uu[c] = fmal<1>(uu[c], x1, k4);
        uu[c] = fmal<2>(uu[c], x2, k4);
        uu[c] = fmal<3>(uu[c], x3, k4);
        a0 = fma4(a0, x0, dd[c]);
        a1 = fma4(a1, x1, dd[c]);
        a2 = fma4(a2, x2, dd[c]);
        a3 = fma4(a3, x3, dd[c]);
      }
      const f4 s4 = hsum4(a0, a1, a2, a3);
      st(dsd + i, hf ? add(ld(dsd + i), s4) : s4);
    }
    UNROLL for (int c = 0; c < NVW / 2; c++) u[c0 + c] = uu[c];
  }
  // u += (q . k) w (= dS_t^T k with dS_t = dS + q w^T); dv = beta u; dbeta = u . (v - p); u . p; delta . w
  const f4 vqk = dup(dot_dk(q, k)), vb = dup(beta);
  alignas(64) float us[W];
  f4 adb = zero(), aup = zero(), adw = zero();
  UNROLL for (int c = 0; c < NVW; c++) {
    const f4 wc = ld(w + 4 * c), pc = ld(p + 4 * c);
    u[c] = fma4(u[c], wc, vqk);
    st(us + 4 * c, u[c]);
    st(dv + 4 * c, mul(u[c], vb));
    adb = fma4(adb, u[c], sub(ld(v + 4 * c), pc));
    aup = fma4(aup, u[c], pc);
    adw = fma4(adw, ld(d + 4 * c), wc);
  }
  const float dwd = hsum(adw), up = hsum(aup);
  *dbeta = hsum(adb);
  // pass 2 over S'_t and dS: (S'w)_i, (S'u)_i (4 rows reduced together), <dS, S'>; dS <- alpha (dS + q w^T - beta k u^T)
  const f4 va = dup(alpha);
  f4 g0 = zero(), g1 = zero(), g2 = zero(), g3 = zero();
  alignas(64) float spw[DK], spu[DK];
  for (int i = 0; i < DK; i += 4) {
    const f4 q4 = ld(q + i), bk4 = mul(ld(k + i), vb);
    const float* s = sp + (size_t)i * W;
    float* r = dS + (size_t)i * W;
    f4 aw0 = zero(), aw1 = zero(), aw2 = zero(), aw3 = zero();
    f4 au0 = zero(), au1 = zero(), au2 = zero(), au3 = zero();
#define P2_ROW(L)                                                       \
  {                                                                     \
    const f4 s_ = ld(s + (L) * W + 4 * c), x_ = ld(r + (L) * W + 4 * c); \
    aw##L = fma4(aw##L, s_, wc);                                        \
    au##L = fma4(au##L, s_, uc);                                        \
    g##L = fma4(g##L, x_, s_);                                          \
    st(r + (L) * W + 4 * c, mul(fmsl<L>(fmal<L>(x_, wc, q4), uc, bk4), va)); \
  }
    UNROLL for (int c = 0; c < NVW; c++) {
      const f4 wc = ld(w + 4 * c), uc = ld(us + 4 * c);
      P2_ROW(0) P2_ROW(1) P2_ROW(2) P2_ROW(3)
    }
#undef P2_ROW
    st(spw + i, hsum4(aw0, aw1, aw2, aw3));
    st(spu + i, hsum4(au0, au1, au2, au3));
  }
  // dq~ = S'w + k (delta . w); dk^ = dS delta + q (w . delta) - beta S'u; dg = <dS, S'> + q . S'w - beta u . p
  const f4 vdw = dup(dwd);
  f4 aqs = zero();
  for (int i = 0; i < DK; i += 4) {
    const f4 sw = ld(spw + i), k4 = ld(k + i), q4 = ld(q + i);
    st(dq + i, fma4(sw, k4, vdw));
    st(dk + i, fms4(fma4(ld(dsd + i), q4, vdw), ld(spu + i), vb));
    aqs = fma4(aqs, q4, sw);
  }
  *dg = (hsum(add(add(g0, g1), add(g2, g3))) + hsum(aqs)) - beta * up;
}

// Prefetch (--prefetch bit 2) rows [r0, r1) of a task's state block in a [DK][DV] head layout (4 lines per row).
template <int RW>
INLINE void pf_rows(const float* blk, int r0, int r1) {
  for (int i = r0; i < std::min(r1, DK); i++) pfl<RW, 2>(blk + (size_t)i * DV, W / 16);
}

// R[l][cols] = sum_i Mt[i][l] S[i][cols] for l < 4 NV: NV lane vectors of Mt, NC column vectors per sweep
// (4 NV NC = 16 independent accumulators), rows in increasing order.
template <int NV, int NC>
INLINE void mk_ms(const float* __restrict S, const float* __restrict Mt, int MP, float* __restrict R) {
  for (int c0 = 0; c0 < NVW; c0 += NC) {
    f4 acc[NC][4 * NV];
    UNROLL for (int x = 0; x < NC; x++) UNROLL for (int l = 0; l < 4 * NV; l++) acc[x][l] = zero();
    for (int i = 0; i < DK; i++) {
      const float* m = Mt + (size_t)i * MP;
      f4 s[NC];
      UNROLL for (int x = 0; x < NC; x++) s[x] = ld(S + (size_t)i * W + 4 * (c0 + x));
      UNROLL for (int vv = 0; vv < NV; vv++) {
        const f4 mv = ld(m + 4 * vv);
        UNROLL for (int x = 0; x < NC; x++) {
          acc[x][4 * vv + 0] = fmal<0>(acc[x][4 * vv + 0], s[x], mv);
          acc[x][4 * vv + 1] = fmal<1>(acc[x][4 * vv + 1], s[x], mv);
          acc[x][4 * vv + 2] = fmal<2>(acc[x][4 * vv + 2], s[x], mv);
          acc[x][4 * vv + 3] = fmal<3>(acc[x][4 * vv + 3], s[x], mv);
        }
      }
    }
    UNROLL for (int x = 0; x < NC; x++) UNROLL for (int l = 0; l < 4 * NV; l++)
      st(R + (size_t)l * W + 4 * (c0 + x), acc[x][l]);
  }
}

// S[i][cols] = e S[i][cols] + sum_{s < NT} KWt[i][s] Dl[s][cols] (s in increasing order), one sweep over the state
// in row groups of 16 for NT <= 8 (16 independent fma chains; x[16] + dl[NT] + 1 registers) and of 8 for NT = 16
// (dl[16] + x[8] + 1). The operations per element are those of two 8-token sweeps, so b = 16 is bit-identical.
template <int NT>
INLINE void upd_sweep(float* __restrict S, const float* __restrict KWt, const float* __restrict Dl, float e) {
  constexpr int RG = NT <= 8 ? 16 : 8;
  const f4 ve = dup(e);
  for (int c = 0; c < NVW; c++) {
    f4 dl[NT];
    UNROLL for (int s = 0; s < NT; s++) dl[s] = ld(Dl + (size_t)s * W + 4 * c);
    for (int i = 0; i < DK; i += RG) {
      f4 x[RG];
      UNROLL for (int rr = 0; rr < RG; rr++) x[rr] = mul(ld(S + (size_t)(i + rr) * W + 4 * c), ve);
      UNROLL for (int vv = 0; vv < NT / 4; vv++) {
        UNROLL for (int rr = 0; rr < RG; rr++) {
          const f4 m = ld(KWt + (size_t)(i + rr) * NT + 4 * vv);
          x[rr] = fmal<0>(x[rr], dl[4 * vv + 0], m);
          x[rr] = fmal<1>(x[rr], dl[4 * vv + 1], m);
          x[rr] = fmal<2>(x[rr], dl[4 * vv + 2], m);
          x[rr] = fmal<3>(x[rr], dl[4 * vv + 3], m);
        }
      }
      UNROLL for (int rr = 0; rr < RG; rr++) st(S + (size_t)(i + rr) * W + 4 * c, x[rr]);
    }
  }
}

// The b x b grams from Mt ([DK][MP]: k_0..k_{BS-1}, q_0..q_{BS-1} per row i) as outer products, i in increasing
// order: gk[r][s] = k_r . k_s, gq[r][s] = q_r . k_s for the rows r of group RGI (4 RGI .. 4 RGI + 3) and the columns
// s < 4 (RGI + 1), which covers what A (s < r) and B (s <= r) use. At most 16 accumulators per pass.
template <int BS, int RGI, bool KK, bool QK>
INLINE void gram_rg(const float* __restrict Mt, float* __restrict gk, float* __restrict gq) {
  constexpr int MP = 2 * BS, NCV = RGI + 1;
  f4 ak[4][NCV], aq[4][NCV];
  UNROLL for (int l = 0; l < 4; l++) UNROLL for (int c = 0; c < NCV; c++) { ak[l][c] = zero(); aq[l][c] = zero(); }
  for (int i = 0; i < DK; i++) {
    const float* m = Mt + (size_t)i * MP;
    f4 kc[NCV];
    UNROLL for (int c = 0; c < NCV; c++) kc[c] = ld(m + 4 * c);
    if (KK) {
      const f4 kr = kc[RGI];
      UNROLL for (int c = 0; c < NCV; c++) {
        ak[0][c] = fmal<0>(ak[0][c], kc[c], kr);
        ak[1][c] = fmal<1>(ak[1][c], kc[c], kr);
        ak[2][c] = fmal<2>(ak[2][c], kc[c], kr);
        ak[3][c] = fmal<3>(ak[3][c], kc[c], kr);
      }
    }
    if (QK) {
      const f4 qr = ld(m + BS + 4 * RGI);
      UNROLL for (int c = 0; c < NCV; c++) {
        aq[0][c] = fmal<0>(aq[0][c], kc[c], qr);
        aq[1][c] = fmal<1>(aq[1][c], kc[c], qr);
        aq[2][c] = fmal<2>(aq[2][c], kc[c], qr);
        aq[3][c] = fmal<3>(aq[3][c], kc[c], qr);
      }
    }
  }
  UNROLL for (int l = 0; l < 4; l++) UNROLL for (int c = 0; c < NCV; c++) {
    if (KK) st(gk + (size_t)(4 * RGI + l) * BS + 4 * c, ak[l][c]);
    if (QK) st(gq + (size_t)(4 * RGI + l) * BS + 4 * c, aq[l][c]);
  }
}
template <int BS>
INLINE void gram(const float* Mt, float* gk, float* gq) {
  if constexpr (BS == 4) {
    gram_rg<4, 0, true, true>(Mt, gk, gq);
  } else if constexpr (BS == 8) {
    gram_rg<8, 0, true, true>(Mt, gk, gq);
    gram_rg<8, 1, true, true>(Mt, gk, gq);
  } else {
    gram_rg<16, 0, true, true>(Mt, gk, gq);
    gram_rg<16, 1, true, true>(Mt, gk, gq);
    gram_rg<16, 2, true, false>(Mt, gk, gq);
    gram_rg<16, 2, false, true>(Mt, gk, gq);
    gram_rg<16, 3, true, false>(Mt, gk, gq);
    gram_rg<16, 3, false, true>(Mt, gk, gq);
  }
}

// Mt[i][c0 + l] = row_l[i] (l < 4), 4x4 register transposes; padding rows point at zrow.
alignas(64) static const float zrow[DK] = {};
INLINE void tr_rows(float* __restrict Mt, int MP, int c0, const float* r0, const float* r1, const float* r2,
                    const float* r3) {
  for (int i = 0; i < DK; i += 4) {
    f4 a = ld(r0 + i), b = ld(r1 + i), c = ld(r2 + i), d = ld(r3 + i);
    tr4(a, b, c, d);
    st(Mt + (size_t)i * MP + c0, a);
    st(Mt + (size_t)(i + 1) * MP + c0, b);
    st(Mt + (size_t)(i + 2) * MP + c0, c);
    st(Mt + (size_t)(i + 3) * MP + c0, d);
  }
}

// One block of the block-form forward (GDN_FUSED.md 5.3) on a task's state block S [DK][W]: n <= BS tokens (blocks
// never cross a checkpoint), start state S0, G_r = sum_{s <= r} g_s:
//   (I + A) Delta = diag(beta) (V - exp(G) KS),  A_rs = beta_r exp(G_r - G_s) k_r.k_s (r > s),  KS_r = S0^T k_r
//   o_r = exp(G_r) S0^T q_r + sum_{s <= r} exp(G_r - G_s) (q_r.k_s) Delta_s
//   S_end = exp(G_{n-1}) S0 + sum_s exp(G_{n-1} - G_s) k_s Delta_s^T
// Only exp of non-positive numbers appears. G is summed in double and each exponent (G_r - G_s, G_r, G_{n-1} - G_r)
// is rounded to fp32 once: as a difference of fp32 prefix sums, a strong decay early in the block (|G| ~ 8 .. 40)
// leaves an absolute error ~ ulp(|G|) in the exponents of the weak decays after it (b = 16 o error 2.6e-6 instead of
// 2.3e-7 with g = -8 then -0.02 x 15).
// The accessor ax gives the block's token r < n: K(r), Q(r) (k^, q~ [DK]), V(r) (v, this task's W columns), O(r) (the
// output row's W columns, written), Lg(r) (g) and B(r) (beta). Scratch: Mt [DK][2 BS] (k_0..k_{BS-1}, q_0..q_{BS-1},
// transposed, zero padded), KWt [DK][BS] (exp(G_{n-1} - G_s) k_s, transposed), R [2 BS][W] (KS rows 0..BS-1, QS rows
// BS..2BS-1), Dl [BS][W] (Delta). Timing (ticks): adds mk_ms + upd_sweep to tmain; returns the tick at its end.
template <int BS, class Acc>
INLINE int64_t blk_core(float* __restrict S, const Acc& ax, int n, float* __restrict Mt, float* __restrict KWt,
                        float* __restrict R, float* __restrict Dl, int64_t& tmain) {
  constexpr int MP = 2 * BS;
  for (int g = 0; g < BS / 4; g++) {
    const float* kp[4];
    const float* qp[4];
    for (int l = 0; l < 4; l++) {
      const int r = 4 * g + l;
      kp[l] = r < n ? ax.K(r) : zrow;
      qp[l] = r < n ? ax.Q(r) : zrow;
    }
    tr_rows(Mt, MP, 4 * g, kp[0], kp[1], kp[2], kp[3]);
    tr_rows(Mt, MP, BS + 4 * g, qp[0], qp[1], qp[2], qp[3]);
  }
  const int64_t b1 = tick();
  if (BS == 4) mk_ms<2, 2>(S, Mt, MP, R);
  else if (BS == 8) mk_ms<4, 1>(S, Mt, MP, R);
  else { mk_ms<4, 1>(S, Mt, MP, R); mk_ms<4, 1>(S, Mt + 16, MP, R + (size_t)16 * W); }
  const int64_t b2 = tick();
  alignas(16) float gk[BS][BS], gq[BS][BS];
  gram<BS>(Mt, &gk[0][0], &gq[0][0]);
  // decays: G in double, each exponent rounded once, one vector exp per 4 of them
  alignas(16) float be[BS], eG[BS], wn[BS], xg[BS], xw[BS], xa[BS][BS], Dm[BS][BS];
  double Gd[BS], acc = 0;
  for (int r = 0; r < BS; r++) {
    if (r < n) acc += (double)ax.Lg(r);
    Gd[r] = acc;
    be[r] = r < n ? ax.B(r) : 0.f;
  }
  for (int r = 0; r < BS; r++) {
    xg[r] = r < n ? (float)Gd[r] : 0.f;
    xw[r] = r < n ? (float)(Gd[n - 1] - Gd[r]) : 0.f;
    for (int s = 0; s < BS; s++) xa[r][s] = (r < n && s <= r) ? (float)(Gd[r] - Gd[s]) : 0.f;
  }
  UNROLL for (int v = 0; v < BS / 4; v++) {
    st(eG + 4 * v, vexp_np(ld(xg + 4 * v)));
    st(wn + 4 * v, vexp_np(ld(xw + 4 * v)));
  }
  for (int r = 0; r < n; r++)
    for (int v = 0; v <= r / 4; v++) st(&Dm[r][4 * v], vexp_np(ld(&xa[r][4 * v])));
  for (int r = n; r < BS; r++) wn[r] = 0.f;
  float Am[BS][BS], Bm[BS][BS];
  for (int r = 0; r < n; r++)
    for (int s = 0; s <= r; s++) {
      if (s < r) Am[r][s] = (be[r] * Dm[r][s]) * gk[r][s];
      Bm[r][s] = Dm[r][s] * gq[r][s];
    }
  for (int r = 0; r < n; r++) {
    const f4 ve = dup(eG[r]), vbe = dup(be[r]);
    const float* vr = ax.V(r);
    const float* ks = R + (size_t)r * W;
    const float* qs = R + (size_t)(BS + r) * W;
    float* dr = Dl + (size_t)r * W;
    UNROLL for (int c = 0; c < NVW; c++) st(dr + 4 * c, mul(sub(ld(vr + 4 * c), mul(ve, ld(ks + 4 * c))), vbe));
    for (int s = 0; s < r; s++) {
      const f4 a = dup(Am[r][s]);
      const float* ds = Dl + (size_t)s * W;
      UNROLL for (int c = 0; c < NVW; c++) st(dr + 4 * c, fms4(ld(dr + 4 * c), a, ld(ds + 4 * c)));
    }
    float* orow = ax.O(r);
    UNROLL for (int c = 0; c < NVW; c++) {
      f4 ac = mul(ve, ld(qs + 4 * c));
      for (int s = 0; s <= r; s++) ac = fma4(ac, ld(Dl + (size_t)s * W + 4 * c), dup(Bm[r][s]));
      st(orow + 4 * c, ac);
    }
  }
  for (int r = n; r < BS; r++) std::memset(Dl + (size_t)r * W, 0, W * sizeof(float));
  for (int i = 0; i < DK; i++)  // KWt[i][s] = wn_s k_s[i] (Mt and wn are 0 for s >= n)
    UNROLL for (int v = 0; v < BS / 4; v++)
      st(KWt + (size_t)i * BS + 4 * v, mul(ld(wn + 4 * v), ld(Mt + (size_t)i * MP + 4 * v)));
  const int64_t b3 = tick();
  upd_sweep<BS>(S, KWt, Dl, eG[n - 1]);
  const int64_t b4 = tick();
  tmain += (b2 - b1) + (b4 - b3);
  return b4;
}

}  // namespace gdnk
