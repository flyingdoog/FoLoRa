// mlp_op: the elementwise glue between the projections of Qwen3.5's decoder layers as fused CPU ops, forward and
// backward (N6d, research/nputrain/cpu_ops/MLP_FUSED.md): SwiGLU (the MLP's silu(gate) * up), RMSNorm
// (Qwen3_5RMSNorm with a frozen weight) and the residual add fused into the norm that follows it. On PyTorch's stable
// ABI, built into understudy_ops with understudy_ops.cpp, gdn_op.cpp and lora_op.cpp; the ops are a fragment of
// gdn_op.cpp's library `nputrain`. Python side and autograd nodes: cpu_ops/mlp_op.py.
//
// Ops (namespace nputrain). R() rounds to the io dtype (bf16: to nearest even, NaN -> 0x7fc0, as c10; fp32: nothing)
// exactly where the PyTorch reference under bf16 autocast holds a bf16 tensor; everything between is fp32:
//   swiglu_fwd(g, u) -> h                         a = R(g / (1 + exp(-g))) (F.silu), h = R(a u)
//   swiglu_bwd(dh, g, u) -> (dg, du)              s = 1 / (1 + exp(-g)), a as above; da = R(dh u), du = R(dh a),
//                                                 dg = R((da s) (1 + g (1 - s)))     (torch's silu_backward)
//   rmsnorm_fwd(x, w, eps) -> (y, rstd)           per row of D = x.size(-1): rstd = 1 / sqrt(sum(x^2) / D + eps),
//                                                 y = R((x rstd) (1 + w))            (Qwen3_5RMSNorm.forward)
//   add_rmsnorm_fwd(x, r, w, eps) -> (s, y, rstd) s = R(x + r), then y, rstd = rmsnorm_fwd(s)
//   rmsnorm_bwd(dy, x, w, rstd, dres?) -> dx      dn = dy (1 + w), c = rstd^3 sum(dn x) / D, dx = R(rstd dn - c x);
//                                                 with dres (the residual's gradient): dx = R(dres + R(rstd dn - c x))
//                                                 (autograd's bf16 accumulation of the two gradients); w gets none
// g, u, dh: one shape, bf16 or fp32; x, r, dy, dres: one shape [..., D], bf16 or fp32; w [D] bf16 or fp32 (used as
// 1 + float(w)); rstd fp32 [rows]. Outputs are new tensors in the io dtype (rstd fp32).
// exp: Cephes expf in 4-lane vectors (gdn_op.cpp's vexpf: Cody-Waite reduction, explicit fma, ~1 ulp). A row's sums
// (sum of squares, sum(dn x)) have a fixed order: 4 accumulators of 4 lanes over 16-element chunks (element k in lane
// k % 16; the last chunk zero padded), then (A0 + A1) + (A2 + A3) and its lanes (l0 + l1) + (l2 + l3).
// Threads: one parallel region per op on torch's pool, parallel_for(0, nthreads, 1) starts the workers and each takes
// fixed-size tasks from an atomic counter (as gdn_op.cpp, GDN_FUSED.md 7): elementwise ops in tasks of 16384 elements,
// norms in tasks of whole rows. Every element / row is computed by one task with the same operations wherever it falls
// (a partial last vector goes through a zero-padded copy), so the results do not depend on the thread count or the
// schedule. All multiply-adds are explicit (NEON vfmaq / x86 FMA) and the file is built with -ffp-contract=off: the
// aarch64 build should compute the x86 build's numbers bitwise (test_mlp_op.py digest --compare checks it).
// All shape / dtype checks happen before the parallel region; workers only do arithmetic (noexcept).
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

namespace {

#define MK_INLINE static inline __attribute__((always_inline))

// ------------------------------------------------------------------------------------------- 4-lane vectors
#if defined(__aarch64__)
typedef float32x4_t f4;
typedef uint32x4_t u4;
MK_INLINE f4 ldf(const float* p) { return vld1q_f32(p); }
MK_INLINE void stf(float* p, f4 v) { vst1q_f32(p, v); }
MK_INLINE f4 dupf(float x) { return vdupq_n_f32(x); }
MK_INLINE f4 zerof() { return vdupq_n_f32(0.f); }
MK_INLINE f4 addf(f4 a, f4 b) { return vaddq_f32(a, b); }
MK_INLINE f4 subf(f4 a, f4 b) { return vsubq_f32(a, b); }
MK_INLINE f4 mulf(f4 a, f4 b) { return vmulq_f32(a, b); }
MK_INLINE f4 divf(f4 a, f4 b) { return vdivq_f32(a, b); }
MK_INLINE f4 negf(f4 a) { return vnegq_f32(a); }
MK_INLINE f4 minf(f4 a, f4 b) { return vminq_f32(a, b); }
MK_INLINE f4 maxf(f4 a, f4 b) { return vmaxq_f32(a, b); }
MK_INLINE f4 fmav(f4 c, f4 a, f4 b) { return vfmaq_f32(c, a, b); }  // c + a b, one rounding
MK_INLINE f4 fmsv(f4 c, f4 a, f4 b) { return vfmsq_f32(c, a, b); }  // c - a b, one rounding
MK_INLINE f4 rndn(f4 x) { return vrndnq_f32(x); }                   // to nearest integer, ties to even
MK_INLINE f4 nan_keep(f4 x, f4 r) { return vbslq_f32(vceqq_f32(x, x), r, x); }  // x where x is NaN, else r
MK_INLINE f4 exp2_split(f4 y, f4 n) {  // y 2^n as (y 2^n1) 2^n2, n1 = floor(n / 2): exact for n in [-150, 128]
  const int32x4_t ni = vcvtq_s32_f32(n), n1 = vshrq_n_s32(ni, 1), n2 = vsubq_s32(ni, n1);
  const f4 s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
  const f4 s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
  return vmulq_f32(vmulq_f32(y, s1), s2);
}
MK_INLINE float hsum(f4 a) {  // (a0 + a1) + (a2 + a3)
  const f4 p = vpaddq_f32(a, a);
  return vgetq_lane_f32(p, 0) + vgetq_lane_f32(p, 1);
}
MK_INLINE f4 ld_bf16(const uint16_t* p) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16)); }
MK_INLINE u4 bf16_hi(f4 v) {  // v rounded to bf16 (nearest even, c10's round_to_nearest_even) in the high 16 bits
  const u4 u = vreinterpretq_u32_f32(v);
  const u4 r = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u)));
  return vbslq_u32(vceqq_f32(v, v), r, vdupq_n_u32(0x7fc00000u));
}
MK_INLINE void st_bf16(uint16_t* p, f4 v) { vst1_u16(p, vshrn_n_u32(bf16_hi(v), 16)); }
MK_INLINE f4 rnd_bf16(f4 v) { return vreinterpretq_f32_u32(vandq_u32(bf16_hi(v), vdupq_n_u32(0xffff0000u))); }
#define MLP_SIMD "neon"
#else
typedef float f4 __attribute__((vector_size(16)));
typedef uint32_t u4 __attribute__((vector_size(16)));
typedef int32_t i4 __attribute__((vector_size(16)));
MK_INLINE f4 ldf(const float* p) { f4 v; std::memcpy(&v, p, 16); return v; }
MK_INLINE void stf(float* p, f4 v) { std::memcpy(p, &v, 16); }
MK_INLINE f4 dupf(float x) { f4 r = {x, x, x, x}; return r; }
MK_INLINE f4 zerof() { f4 r = {0.f, 0.f, 0.f, 0.f}; return r; }
MK_INLINE f4 addf(f4 a, f4 b) { return a + b; }
MK_INLINE f4 subf(f4 a, f4 b) { return a - b; }
MK_INLINE f4 mulf(f4 a, f4 b) { return a * b; }
MK_INLINE f4 divf(f4 a, f4 b) { return a / b; }
MK_INLINE f4 negf(f4 a) { return -a; }
// a < b ? a : b and a > b ? a : b (the second operand when unordered, as minps / maxps): differs from NEON's only for
// NaN lanes, which nan_keep restores at the end of vexpf
#if defined(__SSE__)
MK_INLINE f4 minf(f4 a, f4 b) { return (f4)_mm_min_ps((__m128)a, (__m128)b); }
MK_INLINE f4 maxf(f4 a, f4 b) { return (f4)_mm_max_ps((__m128)a, (__m128)b); }
#else
MK_INLINE f4 minf(f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = a[i] < b[i] ? a[i] : b[i]; return r; }
MK_INLINE f4 maxf(f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = a[i] > b[i] ? a[i] : b[i]; return r; }
#endif
#if defined(__FMA__)
MK_INLINE f4 fmav(f4 c, f4 a, f4 b) { return (f4)_mm_fmadd_ps((__m128)a, (__m128)b, (__m128)c); }
MK_INLINE f4 fmsv(f4 c, f4 a, f4 b) { return (f4)_mm_fnmadd_ps((__m128)a, (__m128)b, (__m128)c); }
#else
MK_INLINE f4 fmav(f4 c, f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = std::fma(a[i], b[i], c[i]); return r; }
MK_INLINE f4 fmsv(f4 c, f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = std::fma(-a[i], b[i], c[i]); return r; }
#endif
#if defined(__SSE4_1__)
MK_INLINE f4 rndn(f4 x) { return (f4)_mm_round_ps((__m128)x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
#else
MK_INLINE f4 rndn(f4 x) { f4 r; for (int i = 0; i < 4; i++) r[i] = std::nearbyint(x[i]); return r; }
#endif
MK_INLINE f4 nan_keep(f4 x, f4 r) {
  const u4 m = (u4)(x == x);
  return (f4)(((u4)r & m) | ((u4)x & ~m));
}
MK_INLINE f4 exp2_split(f4 y, f4 n) {
  const i4 ni = __builtin_convertvector(n, i4), n1 = ni >> 1, n2 = ni - n1;
  const f4 s1 = (f4)((n1 + 127) << 23), s2 = (f4)((n2 + 127) << 23);
  return (y * s1) * s2;
}
MK_INLINE float hsum(f4 a) { return (a[0] + a[1]) + (a[2] + a[3]); }
MK_INLINE u4 dupu(uint32_t x) { u4 r = {x, x, x, x}; return r; }
MK_INLINE u4 bf16_hi(f4 v) {  // the same integer steps as NEON's
  const u4 u = (u4)v;
  const u4 rnd = u + 0x7fffu + ((u >> 16) & 1u);
  const u4 num = (u4)(v == v);
  return (rnd & num) | (dupu(0x7fc00000u) & ~num);
}
MK_INLINE f4 rnd_bf16(f4 v) { return (f4)(bf16_hi(v) & 0xffff0000u); }
#if defined(__SSE4_1__)
MK_INLINE f4 ld_bf16(const uint16_t* p) {
  const __m128i v = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
  return (f4)_mm_castsi128_ps(_mm_slli_epi32(v, 16));
}
MK_INLINE void st_bf16(uint16_t* p, f4 v) {
  const __m128i q = (__m128i)(bf16_hi(v) >> 16);  // lanes <= 0xffff: the unsigned saturating pack is exact
  _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_packus_epi32(q, q));
}
#else
MK_INLINE f4 ld_bf16(const uint16_t* p) {
  u4 u = {p[0], p[1], p[2], p[3]};
  return (f4)(u << 16);
}
MK_INLINE void st_bf16(uint16_t* p, f4 v) {
  const u4 q = bf16_hi(v) >> 16;
  for (int i = 0; i < 4; i++) p[i] = (uint16_t)q[i];
}
#endif
#define MLP_SIMD "generic"
#endif

// exp(x) for every float x: gdn_op.cpp's vexpf (Cephes polynomial, Cody-Waite reduction by ln 2, explicit fma, ~1
// ulp) on x clamped to [-104, 88.75], 2^n applied in two exact steps: one rounding down into the subnormal range, +inf
// above ln(FLT_MAX), 0 below -103.97, NaN stays NaN.
MK_INLINE f4 vexpf(f4 x) {
  const f4 xc = minf(maxf(x, dupf(-104.f)), dupf(88.75f));
  const f4 n = rndn(mulf(xc, dupf(1.44269504088896341f)));
  f4 r = fmsv(xc, n, dupf(0.693359375f));
  r = fmsv(r, n, dupf(-2.12194440e-4f));
  f4 p = dupf(1.9875691500e-4f);
  p = fmav(dupf(1.3981999507e-3f), p, r);
  p = fmav(dupf(8.3334519073e-3f), p, r);
  p = fmav(dupf(4.1665795894e-2f), p, r);
  p = fmav(dupf(1.6666665459e-1f), p, r);
  p = fmav(dupf(5.0000001201e-1f), p, r);
  const f4 y = addf(fmav(r, p, mulf(r, r)), dupf(1.f));  // 1 + r + p r^2
  return nan_keep(x, exp2_split(y, n));
}

// io storage: bf16 (uint16_t) or fp32, fp32 inside; rnd() is R(): the rounding to the io dtype (identity for fp32)
template <class X> struct Io;
template <> struct Io<uint16_t> {
  MK_INLINE f4 ld(const uint16_t* p) { return ld_bf16(p); }
  MK_INLINE void st(uint16_t* p, f4 v) { st_bf16(p, v); }
  MK_INLINE f4 rnd(f4 v) { return rnd_bf16(v); }
};
template <> struct Io<float> {
  MK_INLINE f4 ld(const float* p) { return ldf(p); }
  MK_INLINE void st(float* p, f4 v) { stf(p, v); }
  MK_INLINE f4 rnd(f4 v) { return v; }
};

// ------------------------------------------------------------------------------------------- threads
// Runs f(task) for task in [0, ntasks) on min(nthreads, ntasks) workers of torch's pool, tasks taken from an atomic
// counter (as lora_op.cpp's par; no per-worker scratch here).
template <class F>
static void par(int64_t ntasks, int nthr, const F& f) {
  if (ntasks <= 0) return;
  std::atomic<int64_t> next{0};
  const int64_t nw = std::max<int64_t>(1, std::min<int64_t>(nthr, ntasks));
  auto body = [&](int64_t, int64_t) noexcept {
    for (int64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < ntasks;) f(k);
  };
  torch::stable::parallel_for(0, nw, 1, body);
}
static int nthreads() { return std::max(1, (int)torch::stable::get_num_threads()); }

constexpr int64_t EW_TASK = 16384;  // elements per task of the elementwise ops (a multiple of 16)
constexpr int64_t ROW_TASK = 16384;  // a norm task takes max(1, min(256, ROW_TASK / D)) rows

// ------------------------------------------------------------------------------------------- SwiGLU
template <class X>
MK_INLINE void swiglu_fwd4(const X* g, const X* u, X* h) {
  const f4 one = dupf(1.f), gv = Io<X>::ld(g);
  const f4 a = Io<X>::rnd(divf(gv, addf(one, vexpf(negf(gv)))));  // F.silu: x / (1 + exp(-x)), a bf16 tensor
  Io<X>::st(h, mulf(a, Io<X>::ld(u)));                             // a * up, rounded
}

template <class X>
MK_INLINE void swiglu_bwd4(const X* dh, const X* g, const X* u, X* dg, X* du) {
  const f4 one = dupf(1.f), gv = Io<X>::ld(g), dv = Io<X>::ld(dh);
  const f4 t = addf(one, vexpf(negf(gv)));
  const f4 a = Io<X>::rnd(divf(gv, t));                     // the forward's silu output (bf16 in the reference)
  const f4 s = divf(one, t);                                // sigmoid(g), as silu_backward computes it
  const f4 da = Io<X>::rnd(mulf(dv, Io<X>::ld(u)));         // MulBackward0: grad of silu's output, a bf16 tensor
  Io<X>::st(du, mulf(dv, a));                               // MulBackward0: grad of up's output
  Io<X>::st(dg, mulf(mulf(da, s), addf(one, mulf(gv, subf(one, s)))));  // dy * sig * (1 + x * (1 - sig))
}

template <class X>
static void swiglu_fwd_range(const X* g, const X* u, X* h, int64_t n) noexcept {
  int64_t i = 0;
#pragma GCC unroll 4
  for (; i + 4 <= n; i += 4) swiglu_fwd4(g + i, u + i, h + i);
  if (i < n) {  // the last partial vector through zero-padded copies: the same operations per element
    X tg[4] = {}, tu[4] = {}, th[4];
    const int rem = (int)(n - i);
    for (int j = 0; j < rem; j++) tg[j] = g[i + j], tu[j] = u[i + j];
    swiglu_fwd4(tg, tu, th);
    for (int j = 0; j < rem; j++) h[i + j] = th[j];
  }
}

template <class X>
static void swiglu_bwd_range(const X* dh, const X* g, const X* u, X* dg, X* du, int64_t n) noexcept {
  int64_t i = 0;
#pragma GCC unroll 4
  for (; i + 4 <= n; i += 4) swiglu_bwd4(dh + i, g + i, u + i, dg + i, du + i);
  if (i < n) {
    X td[4] = {}, tg[4] = {}, tu[4] = {}, o1[4], o2[4];
    const int rem = (int)(n - i);
    for (int j = 0; j < rem; j++) td[j] = dh[i + j], tg[j] = g[i + j], tu[j] = u[i + j];
    swiglu_bwd4(td, tg, tu, o1, o2);
    for (int j = 0; j < rem; j++) dg[i + j] = o1[j], du[i + j] = o2[j];
  }
}

// ------------------------------------------------------------------------------------------- RMSNorm
// gw = 1 + float(w), zero padded to a multiple of 16 (read whole by the last chunk)
struct Norm {
  int64_t rows = 0, D = 0, D16 = 0, rpt = 1;
  float eps = 0.f;
  std::vector<float> gw;
};

template <class X> MK_INLINE void ld16(f4 (&v)[4], const X* p) {
  v[0] = Io<X>::ld(p), v[1] = Io<X>::ld(p + 4), v[2] = Io<X>::ld(p + 8), v[3] = Io<X>::ld(p + 12);
}
template <class X> MK_INLINE void st16(X* p, const f4 (&v)[4]) {
  Io<X>::st(p, v[0]), Io<X>::st(p + 4, v[1]), Io<X>::st(p + 8, v[2]), Io<X>::st(p + 12, v[3]);
}
// the first n (< 16) elements of p, zeros after
template <class X> MK_INLINE void ld16_part(f4 (&v)[4], const X* p, int n) {
  X t[16] = {};
  for (int j = 0; j < n; j++) t[j] = p[j];
  ld16(v, t);
}
template <class X> MK_INLINE void st16_part(X* p, const f4 (&v)[4], int n) {
  X t[16];
  st16(t, v);
  for (int j = 0; j < n; j++) p[j] = t[j];
}
MK_INLINE float hsum4(const f4 (&a)[4]) { return hsum(addf(addf(a[0], a[1]), addf(a[2], a[3]))); }

// one row: (ADD) s = R(x + r) stored; y = R((v rstd) (1 + w)) for v = s or x; rstd = 1 / sqrt(sum(v^2) / D + eps)
template <class X, bool ADD>
static void rms_fwd_row(const Norm& c, const X* x, const X* r, X* s, X* y, float* rstd) noexcept {
  const int64_t D = c.D;
  f4 acc[4] = {zerof(), zerof(), zerof(), zerof()};
  int64_t k = 0;
  for (; k + 16 <= D; k += 16) {
    f4 v[4];
    ld16(v, x + k);
    if (ADD) {
      f4 b[4];
      ld16(b, r + k);
      for (int j = 0; j < 4; j++) v[j] = Io<X>::rnd(addf(v[j], b[j]));
      st16(s + k, v);
    }
    for (int j = 0; j < 4; j++) acc[j] = fmav(acc[j], v[j], v[j]);
  }
  if (k < D) {
    const int rem = (int)(D - k);
    f4 v[4];
    ld16_part(v, x + k, rem);
    if (ADD) {
      f4 b[4];
      ld16_part(b, r + k, rem);
      for (int j = 0; j < 4; j++) v[j] = Io<X>::rnd(addf(v[j], b[j]));
      st16_part(s + k, v, rem);
    }
    for (int j = 0; j < 4; j++) acc[j] = fmav(acc[j], v[j], v[j]);
  }
  const float var = hsum4(acc) / (float)D;  // mean = sum / D, as torch's mean
  const float rs = 1.f / std::sqrt(var + c.eps);  // torch.rsqrt on aarch64: 1 / sqrt
  *rstd = rs;
  const X* src = ADD ? s : x;
  const f4 rv = dupf(rs);
  const float* gw = c.gw.data();
  k = 0;
  for (; k + 16 <= D; k += 16) {
    f4 v[4];
    ld16(v, src + k);
    for (int j = 0; j < 4; j++) v[j] = mulf(mulf(v[j], rv), ldf(gw + k + 4 * j));
    st16(y + k, v);
  }
  if (k < D) {
    const int rem = (int)(D - k);
    f4 v[4];
    ld16_part(v, src + k, rem);
    for (int j = 0; j < 4; j++) v[j] = mulf(mulf(v[j], rv), ldf(gw + k + 4 * j));
    st16_part(y + k, v, rem);
  }
}

// one row of the backward: dn = dy (1 + w); dot = sum(dn x); c = rstd^3 dot / D; v = rstd dn - c x (one fma);
// dx = R(v), or with RES dx = R(dres + R(v))
template <class X, bool RES>
static void rms_bwd_row(const Norm& c, const X* dy, const X* x, const X* dres, X* dx, float rs) noexcept {
  const int64_t D = c.D;
  const float* gw = c.gw.data();
  f4 acc[4] = {zerof(), zerof(), zerof(), zerof()};
  int64_t k = 0;
  for (; k + 16 <= D; k += 16) {
    f4 d[4], v[4];
    ld16(d, dy + k);
    ld16(v, x + k);
    for (int j = 0; j < 4; j++) acc[j] = fmav(acc[j], mulf(d[j], ldf(gw + k + 4 * j)), v[j]);
  }
  if (k < D) {
    const int rem = (int)(D - k);
    f4 d[4], v[4];
    ld16_part(d, dy + k, rem);
    ld16_part(v, x + k, rem);
    for (int j = 0; j < 4; j++) acc[j] = fmav(acc[j], mulf(d[j], ldf(gw + k + 4 * j)), v[j]);
  }
  const float dot = hsum4(acc);
  const float cc = ((rs * rs) * rs) * dot / (float)D;
  const f4 rv = dupf(rs), ncv = dupf(-cc);
  k = 0;
  for (; k + 16 <= D; k += 16) {
    f4 d[4], v[4];
    ld16(d, dy + k);
    ld16(v, x + k);
    for (int j = 0; j < 4; j++) d[j] = fmav(mulf(rv, mulf(d[j], ldf(gw + k + 4 * j))), ncv, v[j]);
    if (RES) {
      f4 e[4];
      ld16(e, dres + k);
      for (int j = 0; j < 4; j++) d[j] = addf(e[j], Io<X>::rnd(d[j]));
    }
    st16(dx + k, d);
  }
  if (k < D) {
    const int rem = (int)(D - k);
    f4 d[4], v[4];
    ld16_part(d, dy + k, rem);
    ld16_part(v, x + k, rem);
    for (int j = 0; j < 4; j++) d[j] = fmav(mulf(rv, mulf(d[j], ldf(gw + k + 4 * j))), ncv, v[j]);
    if (RES) {
      f4 e[4];
      ld16_part(e, dres + k, rem);
      for (int j = 0; j < 4; j++) d[j] = addf(e[j], Io<X>::rnd(d[j]));
    }
    st16_part(dx + k, d, rem);
  }
}

// ------------------------------------------------------------------------------------------- ops
static const char* dtname(ScalarType t) {
  return t == ScalarType::BFloat16 ? "bfloat16" : t == ScalarType::Float ? "float32" : "other";
}
static bool io_ok(ScalarType t) { return t == ScalarType::BFloat16 || t == ScalarType::Float; }
static bool same_shape(const Tensor& a, const Tensor& b) {
  if (a.dim() != b.dim()) return false;
  for (int64_t i = 0; i < a.dim(); i++)
    if (a.size(i) != b.size(i)) return false;
  return true;
}
// a and b: CPU tensors of one shape and one io dtype (bf16 or fp32)
static void check_pair(const char* op, const Tensor& a, const char* an, const Tensor& b, const char* bn) {
  STD_TORCH_CHECK(a.is_cpu() && b.is_cpu(), op, ": CPU tensors only");
  STD_TORCH_CHECK(same_shape(a, b), op, ": ", an, " and ", bn, " must have one shape");
  STD_TORCH_CHECK(io_ok(a.scalar_type()), op, ": ", an, " must be bfloat16 or float32, is ", dtname(a.scalar_type()));
  STD_TORCH_CHECK(b.scalar_type() == a.scalar_type(), op, ": ", bn, " must have ", an, "'s dtype (",
                  dtname(a.scalar_type()), "), is ", dtname(b.scalar_type()));
}
template <class X> static X* mptr(Tensor& t) { return static_cast<X*>(t.mutable_data_ptr()); }
template <class X> static const X* cptr(const Tensor& t) { return static_cast<const X*>(t.const_data_ptr()); }
static Tensor new_rows(int64_t rows) { return torch::stable::empty(std::vector<int64_t>{rows}, ScalarType::Float); }

Tensor swiglu_fwd(Tensor g, Tensor u) {
  check_pair("swiglu_fwd", g, "g", u, "u");
  const Tensor gc = torch::stable::contiguous(g), uc = torch::stable::contiguous(u);
  Tensor h = torch::stable::empty_like(gc);
  const int64_t n = gc.numel();
  if (n == 0) return h;
  const bool bf = gc.scalar_type() == ScalarType::BFloat16;
  const void *pg = gc.const_data_ptr(), *pu = uc.const_data_ptr();
  void* ph = h.mutable_data_ptr();
  par((n + EW_TASK - 1) / EW_TASK, nthreads(), [&](int64_t t) noexcept {
    const int64_t i0 = t * EW_TASK, m = std::min(EW_TASK, n - i0);
    if (bf)
      swiglu_fwd_range(static_cast<const uint16_t*>(pg) + i0, static_cast<const uint16_t*>(pu) + i0,
                       static_cast<uint16_t*>(ph) + i0, m);
    else
      swiglu_fwd_range(static_cast<const float*>(pg) + i0, static_cast<const float*>(pu) + i0,
                       static_cast<float*>(ph) + i0, m);
  });
  return h;
}

std::tuple<Tensor, Tensor> swiglu_bwd(Tensor dh, Tensor g, Tensor u) {
  check_pair("swiglu_bwd", g, "g", u, "u");
  check_pair("swiglu_bwd", g, "g", dh, "dh");
  const Tensor dc = torch::stable::contiguous(dh), gc = torch::stable::contiguous(g), uc = torch::stable::contiguous(u);
  Tensor dg = torch::stable::empty_like(gc), du = torch::stable::empty_like(gc);
  const int64_t n = gc.numel();
  if (n == 0) return std::make_tuple(dg, du);
  const bool bf = gc.scalar_type() == ScalarType::BFloat16;
  const void *pd = dc.const_data_ptr(), *pg = gc.const_data_ptr(), *pu = uc.const_data_ptr();
  void *pdg = dg.mutable_data_ptr(), *pdu = du.mutable_data_ptr();
  par((n + EW_TASK - 1) / EW_TASK, nthreads(), [&](int64_t t) noexcept {
    const int64_t i0 = t * EW_TASK, m = std::min(EW_TASK, n - i0);
    if (bf)
      swiglu_bwd_range(static_cast<const uint16_t*>(pd) + i0, static_cast<const uint16_t*>(pg) + i0,
                       static_cast<const uint16_t*>(pu) + i0, static_cast<uint16_t*>(pdg) + i0,
                       static_cast<uint16_t*>(pdu) + i0, m);
    else
      swiglu_bwd_range(static_cast<const float*>(pd) + i0, static_cast<const float*>(pg) + i0,
                       static_cast<const float*>(pu) + i0, static_cast<float*>(pdg) + i0,
                       static_cast<float*>(pdu) + i0, m);
  });
  return std::make_tuple(dg, du);
}

// x [..., D] and w [D]: the norm's shape, gw = 1 + float(w) (padded), rows per task
static Norm make_norm(const char* op, const Tensor& x, const Tensor& w, double eps) {
  STD_TORCH_CHECK(x.is_cpu() && w.is_cpu(), op, ": CPU tensors only");
  STD_TORCH_CHECK(x.dim() >= 1, op, ": x must have at least one dimension");
  STD_TORCH_CHECK(io_ok(x.scalar_type()), op, ": x must be bfloat16 or float32, is ", dtname(x.scalar_type()));
  STD_TORCH_CHECK(io_ok(w.scalar_type()), op, ": w must be bfloat16 or float32, is ", dtname(w.scalar_type()));
  Norm c;
  c.D = x.size(x.dim() - 1);
  STD_TORCH_CHECK(c.D >= 1, op, ": the normalized dimension is empty");
  STD_TORCH_CHECK(w.dim() == 1 && w.size(0) == c.D, op, ": w must be [D] with D = x.size(-1) = ", c.D);
  STD_TORCH_CHECK(std::isfinite(eps) && eps >= 0.0, op, ": eps must be finite and >= 0, is ", eps);
  c.rows = x.numel() / c.D;
  c.D16 = (c.D + 15) / 16 * 16;
  c.rpt = std::max<int64_t>(1, std::min<int64_t>(256, ROW_TASK / c.D));
  c.eps = (float)eps;  // var + eps in fp32, as the reference's tensor + python float
  c.gw.assign((size_t)c.D16, 0.f);
  const Tensor wc = torch::stable::contiguous(w);
  if (wc.scalar_type() == ScalarType::BFloat16) {
    const uint16_t* pw = cptr<uint16_t>(wc);
    for (int64_t k = 0; k < c.D; k++) {
      const uint32_t b = (uint32_t)pw[k] << 16;
      float f;
      std::memcpy(&f, &b, 4);
      c.gw[k] = 1.0f + f;
    }
  } else {
    const float* pw = cptr<float>(wc);
    for (int64_t k = 0; k < c.D; k++) c.gw[k] = 1.0f + pw[k];
  }
  return c;
}

template <class X, bool ADD>
static void run_fwd(const Norm& c, const Tensor& x, const Tensor* r, Tensor* s, Tensor& y, Tensor& rstd) {
  const X* px = cptr<X>(x);
  const X* pr = ADD ? cptr<X>(*r) : nullptr;
  X* ps = ADD ? mptr<X>(*s) : nullptr;
  X* py = mptr<X>(y);
  float* prs = mptr<float>(rstd);
  par((c.rows + c.rpt - 1) / c.rpt, nthreads(), [&](int64_t t) noexcept {
    const int64_t i1 = std::min(c.rows, (t + 1) * c.rpt);
    for (int64_t i = t * c.rpt; i < i1; i++)
      rms_fwd_row<X, ADD>(c, px + i * c.D, ADD ? pr + i * c.D : nullptr, ADD ? ps + i * c.D : nullptr,
                          py + i * c.D, prs + i);
  });
}

std::tuple<Tensor, Tensor> rmsnorm_fwd(Tensor x, Tensor w, double eps) {
  const Norm c = make_norm("rmsnorm_fwd", x, w, eps);
  const Tensor xc = torch::stable::contiguous(x);
  Tensor y = torch::stable::empty_like(xc);
  Tensor rstd = new_rows(c.rows);
  if (c.rows == 0) return std::make_tuple(y, rstd);
  if (xc.scalar_type() == ScalarType::BFloat16)
    run_fwd<uint16_t, false>(c, xc, nullptr, nullptr, y, rstd);
  else
    run_fwd<float, false>(c, xc, nullptr, nullptr, y, rstd);
  return std::make_tuple(y, rstd);
}

std::tuple<Tensor, Tensor, Tensor> add_rmsnorm_fwd(Tensor x, Tensor r, Tensor w, double eps) {
  const Norm c = make_norm("add_rmsnorm_fwd", x, w, eps);
  check_pair("add_rmsnorm_fwd", x, "x", r, "r");
  const Tensor xc = torch::stable::contiguous(x), rc = torch::stable::contiguous(r);
  Tensor s = torch::stable::empty_like(xc), y = torch::stable::empty_like(xc);
  Tensor rstd = new_rows(c.rows);
  if (c.rows == 0) return std::make_tuple(s, y, rstd);
  if (xc.scalar_type() == ScalarType::BFloat16)
    run_fwd<uint16_t, true>(c, xc, &rc, &s, y, rstd);
  else
    run_fwd<float, true>(c, xc, &rc, &s, y, rstd);
  return std::make_tuple(s, y, rstd);
}

template <class X, bool RES>
static void run_bwd(const Norm& c, const Tensor& dy, const Tensor& x, const Tensor* dres, Tensor& dx,
                    const Tensor& rstd) {
  const X* pdy = cptr<X>(dy);
  const X* px = cptr<X>(x);
  const X* pe = RES ? cptr<X>(*dres) : nullptr;
  X* pdx = mptr<X>(dx);
  const float* prs = cptr<float>(rstd);
  par((c.rows + c.rpt - 1) / c.rpt, nthreads(), [&](int64_t t) noexcept {
    const int64_t i1 = std::min(c.rows, (t + 1) * c.rpt);
    for (int64_t i = t * c.rpt; i < i1; i++)
      rms_bwd_row<X, RES>(c, pdy + i * c.D, px + i * c.D, RES ? pe + i * c.D : nullptr, pdx + i * c.D, prs[i]);
  });
}

Tensor rmsnorm_bwd(Tensor dy, Tensor x, Tensor w, Tensor rstd, std::optional<Tensor> dres) {
  const Norm c = make_norm("rmsnorm_bwd", x, w, 0.0);
  check_pair("rmsnorm_bwd", x, "x", dy, "dy");
  STD_TORCH_CHECK(rstd.is_cpu() && rstd.scalar_type() == ScalarType::Float && rstd.numel() == c.rows,
                  "rmsnorm_bwd: rstd must be float32 with one value per row (", c.rows, ")");
  const bool res = dres.has_value() && dres->defined();
  if (res) check_pair("rmsnorm_bwd", x, "x", *dres, "dres");
  const Tensor dyc = torch::stable::contiguous(dy), xc = torch::stable::contiguous(x),
               rc = torch::stable::contiguous(rstd);
  Tensor ec = res ? torch::stable::contiguous(*dres) : Tensor();
  Tensor dx = torch::stable::empty_like(xc);
  if (c.rows == 0) return dx;
  if (xc.scalar_type() == ScalarType::BFloat16) {
    if (res)
      run_bwd<uint16_t, true>(c, dyc, xc, &ec, dx, rc);
    else
      run_bwd<uint16_t, false>(c, dyc, xc, nullptr, dx, rc);
  } else {
    if (res)
      run_bwd<float, true>(c, dyc, xc, &ec, dx, rc);
    else
      run_bwd<float, false>(c, dyc, xc, nullptr, dx, rc);
  }
  return dx;
}

// the build's vector path ("neon" / "generic"), for the tests' records; the tensor only routes the call
int64_t mlp_simd(Tensor x) {
  (void)x;
  return std::strcmp(MLP_SIMD, "neon") == 0 ? 1 : 0;
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(nputrain, m) {
  m.def("swiglu_fwd(Tensor g, Tensor u) -> Tensor");
  m.def("swiglu_bwd(Tensor dh, Tensor g, Tensor u) -> (Tensor, Tensor)");
  m.def("rmsnorm_fwd(Tensor x, Tensor w, float eps) -> (Tensor, Tensor)");
  m.def("add_rmsnorm_fwd(Tensor x, Tensor r, Tensor w, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("rmsnorm_bwd(Tensor dy, Tensor x, Tensor w, Tensor rstd, Tensor? dres=None) -> Tensor");
  m.def("mlp_simd(Tensor x) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(nputrain, CPU, m) {
  m.impl("swiglu_fwd", TORCH_BOX(&swiglu_fwd));
  m.impl("swiglu_bwd", TORCH_BOX(&swiglu_bwd));
  m.impl("rmsnorm_fwd", TORCH_BOX(&rmsnorm_fwd));
  m.impl("add_rmsnorm_fwd", TORCH_BOX(&add_rmsnorm_fwd));
  m.impl("rmsnorm_bwd", TORCH_BOX(&rmsnorm_bwd));
  m.impl("mlp_simd", TORCH_BOX(&mlp_simd));
}
