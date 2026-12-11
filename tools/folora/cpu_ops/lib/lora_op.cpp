// lora_op: PEFT LoRA's adapter branch (dropout, lora_A, lora_B, scaling and the add to the frozen projection's output)
// as one fused CPU op per projection call, forward and backward (N6a, research/nputrain/cpu_ops/LORA_FUSED.md), on
// PyTorch's stable ABI. Built into understudy_ops with understudy_ops.cpp and gdn_op.cpp; the ops are a fragment of
// gdn_op.cpp's library `nputrain`. Python side and autograd node: cpu_ops/lora_op.py.
//
// Ops (namespace nputrain):
//   lora_fwd(x, A, B, base, s, p, seed) -> (y, h)
//       x [M, K] bf16 or fp32, A [r, K] fp32 (lora_A.weight), B [N, r] fp32 (lora_B.weight), base [M, N] in x's dtype,
//       1 <= r <= 32. keep_ik = u16(i K + k) >= T (the mask is never stored), inv = fp32(1 / (1 - p));
//       h = ((keep * x) A^T) * inv            [M, r] fp32, saved for the backward
//       y = rnd(base + s (h B^T))             fp32 inside, rounded once to base's dtype
//   lora_bwd(dy, x, A, B, h, s, p, seed, need_dx = True) -> (dx, dA, dB)
//       dhs = (s (dy B)) * inv                [M, r] fp32 (dh = s dy B, scaled by the dropout's 1 / (1 - p))
//       dB  = s (dy^T h)                      [N, r] fp32
//       dA  = dhs^T (keep * x)                [r, K] fp32
//       dx  = keep * (dhs A)                  [M, K] in x's dtype (an empty tensor when need_dx is false)
//   lora_h(x, A, p, seed) -> (h, hk)    lora_fwd's first half (F0's A^T panel, F1): h, and h packed for F2
//   lora_y(hk, B, base, s) -> y         lora_fwd's second half (F0's B^T panels, F2): lora_fwd's y bit for
//       bit; the two let a caller compute h while the frozen projection's output (base) is still being
//       computed elsewhere (npu_linear's NPU_OVERLAP)
//   lora_keep(x, p, seed) -> keep mask [M, K] bool (tests)
//   lora_workspace(x, release) -> bytes held by the op's workspace (after freeing it when release)
//
// Mask: lowbias32(v) = v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b; v ^= v >> 16 (uint32, Wellons).
// Per call, from the 64-bit seed: key = lowbias32(lo32(seed) ^ lowbias32(hi32(seed))); for element (i, k) of x:
// u16 = lowbias32(uint32(i K + k) + key) >> 16, keep = u16 >= T, T = floor(p 65536 + 0.5) (P(keep) = 1 - T / 65536).
// M K must fit in 32 bits. lora_op.keep_mask_ref reproduces it with int64 torch ops.
//
// Passes (each a parallel region on torch's pool: parallel_for(0, nthreads, 1) starts the workers, each takes fixed-size
// tasks from an atomic counter, as in gdn_op.cpp; every task writes its own outputs):
//   forward   F0 panels: A^T [K][rp] and B^T in 8-column groups [N/8][rp][8] (rp = r padded to 16 or 32)
//             F1 h, tasks of 8 rows: x masked chunk by chunk into a per-worker scratch, then 4 x rp register tiles
//                (2 x 32 for r > 16) over k
//             F2 y, tasks of 32 rows x 256 columns: 8 x 8 register tiles over j from h packed as [M/8][rp][8], base
//                added with one fma, rounded once
//   backward  B1 dy, tasks of NC columns (NC = 128, or $LORA_OP_NC, doubled until the partial sums fit in 4 MiB: from
//                the shapes only): dB for the task's columns (complete: rows in a fixed order), dh's partial sum over
//                the task's columns for every row; sub-tiles of 64 rows keep dy in cache
//             B2 dhs = (s * (partials added in task order)) * inv, tasks of 8 rows, also packed [M/8][rp][8]
//             B3 x, tasks of KC = 64 columns ($LORA_OP_KC): keep mask and masked x per 64-row sub-tile, dx from 8 x 8
//                register tiles over j, dA for the task's columns (complete: rows in a fixed order)
// The task decomposition depends only on the shapes, never on the thread count, and every sum has a fixed order: the
// results are bitwise the same for any thread count and schedule (and on every call). All multiply-adds are explicit
// fused multiply-adds (NEON vfmaq / x86 FMA) in the same order on both ISAs and the file is built with
// -ffp-contract=off, so the aarch64 build should compute the x86 build's numbers bitwise (test_lora_op.py digest
// --compare checks it on the phone against results/lora_digest_x86.json).
// All shape / dtype checks happen before the first parallel region; workers only do arithmetic (noexcept).
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <tuple>
#include <vector>

#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

namespace {

#define LK_INLINE static inline __attribute__((always_inline))
#define LK_UNROLL _Pragma("GCC unroll 64")

// ------------------------------------------------------------------------------------------- 4-lane vectors
#if defined(__aarch64__)
typedef float32x4_t f4;
typedef uint32x4_t u4;
LK_INLINE f4 ldf(const float* p) { return vld1q_f32(p); }
LK_INLINE void stf(float* p, f4 v) { vst1q_f32(p, v); }
LK_INLINE u4 ldu(const uint32_t* p) { return vld1q_u32(p); }
LK_INLINE void stu(uint32_t* p, u4 v) { vst1q_u32(p, v); }
LK_INLINE f4 dupf(float x) { return vdupq_n_f32(x); }
LK_INLINE f4 zerof() { return vdupq_n_f32(0.f); }
LK_INLINE f4 addf(f4 a, f4 b) { return vaddq_f32(a, b); }
LK_INLINE f4 mulf(f4 a, f4 b) { return vmulq_f32(a, b); }
LK_INLINE f4 fmav(f4 c, f4 a, f4 b) { return vfmaq_f32(c, a, b); }                          // c + a b, one rounding
template <int L> LK_INLINE f4 fmal(f4 c, f4 a, f4 v) { return vfmaq_laneq_f32(c, a, v, L); }  // c + a v[L]
LK_INLINE u4 dupu(uint32_t x) { return vdupq_n_u32(x); }
LK_INLINE u4 iota4() {
  static const uint32_t v[4] = {0u, 1u, 2u, 3u};
  return vld1q_u32(v);
}
LK_INLINE u4 addu(u4 a, u4 b) { return vaddq_u32(a, b); }
LK_INLINE u4 mulu(u4 a, u4 b) { return vmulq_u32(a, b); }  // low 32 bits
LK_INLINE u4 xoru(u4 a, u4 b) { return veorq_u32(a, b); }
LK_INLINE u4 andu(u4 a, u4 b) { return vandq_u32(a, b); }
template <int S> LK_INLINE u4 shru(u4 a) { return vshrq_n_u32(a, S); }
LK_INLINE u4 geu(u4 a, u4 b) { return vcgeq_u32(a, b); }  // all ones where a >= b
LK_INLINE u4 gtu(u4 a, u4 b) { return vcgtq_u32(a, b); }  // all ones where a > b
LK_INLINE f4 selm(f4 x, u4 m) { return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x), m)); }  // m ? x : +0
LK_INLINE f4 ld_bf16(const uint16_t* p) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16)); }
LK_INLINE void st_bf16(uint16_t* p, f4 v) {  // round to nearest even (c10's round_to_nearest_even), NaN -> 0x7fc0
  const u4 u = vreinterpretq_u32_f32(v);
  const u4 rnd = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u)));
  const u4 q = vbslq_u32(vceqq_f32(v, v), rnd, vdupq_n_u32(0x7fc00000u));
  vst1_u16(p, vshrn_n_u32(q, 16));
}
#define LORA_SIMD "neon"
#else
typedef float f4 __attribute__((vector_size(16)));
typedef uint32_t u4 __attribute__((vector_size(16)));
LK_INLINE f4 ldf(const float* p) { f4 v; std::memcpy(&v, p, 16); return v; }
LK_INLINE void stf(float* p, f4 v) { std::memcpy(p, &v, 16); }
LK_INLINE u4 ldu(const uint32_t* p) { u4 v; std::memcpy(&v, p, 16); return v; }
LK_INLINE void stu(uint32_t* p, u4 v) { std::memcpy(p, &v, 16); }
LK_INLINE f4 dupf(float x) { f4 r = {x, x, x, x}; return r; }
LK_INLINE f4 zerof() { f4 r = {0.f, 0.f, 0.f, 0.f}; return r; }
LK_INLINE f4 addf(f4 a, f4 b) { return a + b; }
LK_INLINE f4 mulf(f4 a, f4 b) { return a * b; }
LK_INLINE f4 fmav(f4 c, f4 a, f4 b) {
#if defined(__FMA__)
  return (f4)_mm_fmadd_ps((__m128)a, (__m128)b, (__m128)c);
#else
  f4 r;
  for (int i = 0; i < 4; i++) r[i] = std::fma(a[i], b[i], c[i]);
  return r;
#endif
}
template <int L> LK_INLINE f4 fmal(f4 c, f4 a, f4 v) { return fmav(c, a, dupf(v[L])); }
LK_INLINE u4 dupu(uint32_t x) { u4 r = {x, x, x, x}; return r; }
LK_INLINE u4 iota4() { u4 r = {0u, 1u, 2u, 3u}; return r; }
LK_INLINE u4 addu(u4 a, u4 b) { return a + b; }
LK_INLINE u4 mulu(u4 a, u4 b) { return a * b; }
LK_INLINE u4 xoru(u4 a, u4 b) { return a ^ b; }
LK_INLINE u4 andu(u4 a, u4 b) { return a & b; }
template <int S> LK_INLINE u4 shru(u4 a) { return a >> S; }
LK_INLINE u4 geu(u4 a, u4 b) { return (u4)(a >= b); }
LK_INLINE u4 gtu(u4 a, u4 b) { return (u4)(a > b); }
LK_INLINE f4 selm(f4 x, u4 m) { return (f4)((u4)x & m); }
LK_INLINE u4 bf16_bits(f4 v) {  // the rounded bf16 in the low 16 bits of each lane (same integer steps as NEON's)
  const u4 u = (u4)v;
  const u4 rnd = u + 0x7fffu + ((u >> 16) & 1u);
  const u4 num = (u4)(v == v);
  return ((rnd & num) | (dupu(0x7fc00000u) & ~num)) >> 16;
}
#if defined(__SSE4_1__)
LK_INLINE f4 ld_bf16(const uint16_t* p) {
  const __m128i v = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
  return (f4)_mm_castsi128_ps(_mm_slli_epi32(v, 16));
}
LK_INLINE void st_bf16(uint16_t* p, f4 v) {
  const __m128i q = (__m128i)bf16_bits(v);  // lanes <= 0xffff: the unsigned saturating pack is exact
  _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_packus_epi32(q, q));
}
#else
LK_INLINE f4 ld_bf16(const uint16_t* p) {
  u4 u = {p[0], p[1], p[2], p[3]};
  return (f4)(u << 16);
}
LK_INLINE void st_bf16(uint16_t* p, f4 v) {
  const u4 q = bf16_bits(v);
  for (int i = 0; i < 4; i++) p[i] = (uint16_t)q[i];
}
#endif
#define LORA_SIMD "generic"
#endif

// x / dx / base / y / dy storage: bf16 (uint16_t) or fp32, fp32 inside
template <class X> struct Io;
template <> struct Io<uint16_t> {
  LK_INLINE f4 ld(const uint16_t* p) { return ld_bf16(p); }
  LK_INLINE void st(uint16_t* p, f4 v) { st_bf16(p, v); }
};
template <> struct Io<float> {
  LK_INLINE f4 ld(const float* p) { return ldf(p); }
  LK_INLINE void st(float* p, f4 v) { stf(p, v); }
};
template <class X> LK_INLINE f4 ld_part(const X* p, int n) {  // the first n (0..4) elements, zeros after
  X t[4] = {X(0), X(0), X(0), X(0)};
  for (int i = 0; i < n; i++) t[i] = p[i];
  return Io<X>::ld(t);
}
template <class X> LK_INLINE void st_part(X* p, f4 v, int n) {  // the first n (0..4) lanes
  X t[4];
  Io<X>::st(t, v);
  for (int i = 0; i < n; i++) p[i] = t[i];
}

// ------------------------------------------------------------------------------------------- dropout mask
LK_INLINE uint32_t lowbias32(uint32_t v) {
  v ^= v >> 16;
  v *= 0x7feb352du;
  v ^= v >> 15;
  v *= 0x846ca68bu;
  v ^= v >> 16;
  return v;
}
LK_INLINE u4 lowbias32v(u4 v) {
  v = xoru(v, shru<16>(v));
  v = mulu(v, dupu(0x7feb352du));
  v = xoru(v, shru<15>(v));
  v = mulu(v, dupu(0x846ca68bu));
  v = xoru(v, shru<16>(v));
  return v;
}
// keep lanes (all ones) for hash inputs hv = uint32(i K + k) + key: lowbias32(hv) >> 16 >= T, i.e. lowbias32(hv) >= T << 16
LK_INLINE u4 keepv(u4 hv, u4 tsh) { return geu(lowbias32v(hv), tsh); }

struct Mask {
  uint32_t key = 0;  // added to the element index before hashing
  uint32_t tsh = 0;  // T << 16
  float inv = 1.f;   // fp32(1 / (1 - p))
};
static void check_p(double p, const char* op) {
  STD_TORCH_CHECK(p >= 0.0 && p < 1.0, op, ": dropout probability must be in [0, 1), is ", p);
  STD_TORCH_CHECK(std::floor(p * 65536.0 + 0.5) < 65536.0, op, ": dropout probability too close to 1");
}
static Mask make_mask(double p, int64_t seed) {
  const uint64_t s = (uint64_t)seed;
  Mask m;
  m.key = lowbias32((uint32_t)s ^ lowbias32((uint32_t)(s >> 32)));
  m.tsh = (uint32_t)std::floor(p * 65536.0 + 0.5) << 16;
  m.inv = (float)(1.0 / (1.0 - p));
  return m;
}

// xm[q] = keep ? x[q] : 0 for q < n, zeros up to the next multiple of 4; with KM also the keep lanes (all ones / 0).
// h0 = uint32(i K + k) + key of x[0].
template <class X, bool KM>
LK_INLINE void mask_seg(const X* x, int64_t n, uint32_t h0, uint32_t tsh, float* xm, uint32_t* km) {
  const u4 tv = dupu(tsh), four = dupu(4u);
  u4 hv = addu(dupu(h0), iota4());
  int64_t q = 0;
  for (; q + 4 <= n; q += 4) {
    const u4 m = keepv(hv, tv);
    stf(xm + q, selm(Io<X>::ld(x + q), m));
    if (KM) stu(km + q, m);
    hv = addu(hv, four);
  }
  if (q < n) {
    const int rem = (int)(n - q);
    const u4 m = andu(keepv(hv, tv), gtu(dupu((uint32_t)rem), iota4()));
    stf(xm + q, selm(ld_part(x + q, rem), m));
    if (KM) stu(km + q, m);
  }
}

// ------------------------------------------------------------------------------------------- register tiles
// Row tiles: acc[b][v] += sum_{l<4} w[l][4v .. 4v+3] * xv[b][l], w = 4 consecutive rows of a [*][4 RV] panel (A^T or
// B), xv[b] = 4 consecutive inner-dimension elements of row b (masked x or dy). Inner index ascending per element.
template <int L, int RV, int RB> LK_INLINE void rk_lane(f4 (&acc)[RB][RV], const float* w, const f4 (&xv)[RB]) {
  f4 wv[RV];
  LK_UNROLL for (int v = 0; v < RV; v++) wv[v] = ldf(w + 4 * v);
  LK_UNROLL for (int b = 0; b < RB; b++)
    LK_UNROLL for (int v = 0; v < RV; v++) acc[b][v] = fmal<L>(acc[b][v], wv[v], xv[b]);
}
template <int RV, int RB> LK_INLINE void rk4(f4 (&acc)[RB][RV], const float* w, const f4 (&xv)[RB]) {
  rk_lane<0, RV, RB>(acc, w, xv);
  rk_lane<1, RV, RB>(acc, w + 4 * RV, xv);
  rk_lane<2, RV, RB>(acc, w + 8 * RV, xv);
  rk_lane<3, RV, RB>(acc, w + 12 * RV, xv);
}

// 8 x 8 tiles: acc[r][c] += sum_j b[j][4c .. 4c+3] * hk[j][r] for j < RP, hk = 8 rows packed [RP][8] (h or dhs), b
// rows of the other operand (B^T groups, or A) with stride ldb. j ascending per element.
template <int L> LK_INLINE void mk_lane(f4 (&acc)[8][2], f4 b0, f4 b1, f4 h0, f4 h1) {
  acc[L][0] = fmal<L>(acc[L][0], b0, h0);
  acc[L][1] = fmal<L>(acc[L][1], b1, h0);
  acc[4 + L][0] = fmal<L>(acc[4 + L][0], b0, h1);
  acc[4 + L][1] = fmal<L>(acc[4 + L][1], b1, h1);
}
template <int RP> LK_INLINE void mk8x8(f4 (&acc)[8][2], const float* hk, const float* b, int64_t ldb) {
  LK_UNROLL for (int r = 0; r < 8; r++) acc[r][0] = acc[r][1] = zerof();
#pragma GCC unroll 4
  for (int j = 0; j < RP; j++) {
    const f4 h0 = ldf(hk + 8 * j), h1 = ldf(hk + 8 * j + 4);
    const f4 b0 = ldf(b + j * ldb), b1 = ldf(b + j * ldb + 4);
    mk_lane<0>(acc, b0, b1, h0, h1);
    mk_lane<1>(acc, b0, b1, h0, h1);
    mk_lane<2>(acc, b0, b1, h0, h1);
    mk_lane<3>(acc, b0, b1, h0, h1);
  }
}

// Column tiles: acc[4v + l] += d * hr[4v + l] for 16 j's: d = 4 consecutive columns of one row (dy or masked x), hr =
// 16 entries of the same row of h / dhs. Rows ascending per element. NEON multiplies by a lane of h; x86 broadcasts
// the scalar from memory instead (a lane broadcast there costs a shuffle per FMA): the same products.
LK_INLINE void ck16(f4 (&acc)[16], f4 d, const float* hr) {
#if !defined(__aarch64__)
  LK_UNROLL for (int j = 0; j < 16; j++) acc[j] = fmav(acc[j], d, dupf(hr[j]));
#else
  const f4 h0 = ldf(hr), h1 = ldf(hr + 4), h2 = ldf(hr + 8), h3 = ldf(hr + 12);
  acc[0] = fmal<0>(acc[0], d, h0);
  acc[1] = fmal<1>(acc[1], d, h0);
  acc[2] = fmal<2>(acc[2], d, h0);
  acc[3] = fmal<3>(acc[3], d, h0);
  acc[4] = fmal<0>(acc[4], d, h1);
  acc[5] = fmal<1>(acc[5], d, h1);
  acc[6] = fmal<2>(acc[6], d, h1);
  acc[7] = fmal<3>(acc[7], d, h1);
  acc[8] = fmal<0>(acc[8], d, h2);
  acc[9] = fmal<1>(acc[9], d, h2);
  acc[10] = fmal<2>(acc[10], d, h2);
  acc[11] = fmal<3>(acc[11], d, h2);
  acc[12] = fmal<0>(acc[12], d, h3);
  acc[13] = fmal<1>(acc[13], d, h3);
  acc[14] = fmal<2>(acc[14], d, h3);
  acc[15] = fmal<3>(acc[15], d, h3);
#endif
}

// ------------------------------------------------------------------------------------------- workspace, threads
// One grow-only buffer for everything that does not leave the op; held (locked) for the whole call.
struct Arena {
  std::mutex mu;
  char* p = nullptr;
  size_t cap = 0;
  void reserve(size_t n) {
    if (n <= cap) return;
    std::free(p);
    p = nullptr;
    cap = 0;
    const size_t al = (size_t)2 << 20, sz = (n + al - 1) / al * al;
    void* q = nullptr;
    STD_TORCH_CHECK(posix_memalign(&q, al, sz) == 0 && q, "lora: cannot allocate a workspace of ", sz, " bytes");
#ifdef MADV_HUGEPAGE
    (void)madvise(q, sz, MADV_HUGEPAGE);
#endif
    p = static_cast<char*>(q);
    cap = sz;
  }
  void release() {
    std::free(p);
    p = nullptr;
    cap = 0;
  }
};
static Arena g_ws;

struct Bump {  // carves 64-byte aligned arrays; with base == nullptr it only measures
  char* base = nullptr;
  size_t off = 0;
  template <class T> T* take(size_t n) {
    off = (off + 63) & ~(size_t)63;
    T* r = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += n * sizeof(T);
    return r;
  }
};

// Runs f(task, worker) for task in [0, ntasks) on min(nthr, ntasks) workers of torch's pool, tasks taken from an atomic
// counter; worker ids are the begin indices of parallel_for over [0, workers) with grain 1 (0 when the pool runs inline).
template <class F>
static void par(int64_t ntasks, int nthr, const F& f) {
  if (ntasks <= 0) return;
  std::atomic<int64_t> next{0};
  const int64_t nw = std::max<int64_t>(1, std::min<int64_t>(nthr, ntasks));
  auto body = [&](int64_t b, int64_t) noexcept {
    for (int64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < ntasks;) f(k, (int)b);
  };
  torch::stable::parallel_for(0, nw, 1, body);
}

static inline int64_t up(int64_t a, int64_t m) { return (a + m - 1) / m * m; }

// ------------------------------------------------------------------------------------------- forward
constexpr int64_t KCH = 512;  // F1: x columns masked per stage
constexpr int64_t F2_ROWS = 32, F2_COLS = 256;
constexpr int64_t F0_K = 512, F0_G = 64;  // F0 tasks: rows of A^T, 8-column groups of B^T

template <class X>
struct Fwd {
  int64_t M = 0, K = 0, N = 0, r = 0, RP = 0, K4 = 0, N8 = 0, M8 = 0;
  const X* x = nullptr;
  const X* base = nullptr;
  X* y = nullptr;
  const float* A = nullptr;
  const float* B = nullptr;
  float* AT = nullptr;   // [K4][RP]
  float* BTb = nullptr;  // [N8 / 8][RP][8]
  float* hp = nullptr;   // [M][RP] (the h output itself when r == RP)
  float* hk = nullptr;   // [M8 / 8][RP][8]
  float* h = nullptr;    // output [M][r]
  float s = 1.f;
  Mask mk;
  int nthr = 1;
  char* thr = nullptr;
  size_t thr_bytes = 0;
  float* scratch(int w) const { return reinterpret_cast<float*>(thr + (size_t)w * thr_bytes); }
};

template <class X, int RV, int RB>
static void h_rows(const Fwd<X>& c, int64_t i0, float* scr) {
  constexpr int RP = 4 * RV;
  f4 acc[RB][RV];
  LK_UNROLL for (int b = 0; b < RB; b++) LK_UNROLL for (int v = 0; v < RV; v++) acc[b][v] = zerof();
  for (int64_t kc = 0; kc < c.K; kc += KCH) {
    const int64_t n = std::min<int64_t>(KCH, c.K - kc), n4 = up(n, 4);
    LK_UNROLL for (int b = 0; b < RB; b++)
      mask_seg<X, false>(c.x + (i0 + b) * c.K + kc, n, (uint32_t)((i0 + b) * c.K + kc) + c.mk.key, c.mk.tsh,
                         scr + b * KCH, nullptr);
    const float* at = c.AT + kc * RP;
    for (int64_t q = 0; q < n4; q += 4, at += 4 * RP) {
      f4 xv[RB];
      LK_UNROLL for (int b = 0; b < RB; b++) xv[b] = ldf(scr + b * KCH + q);
      rk4<RV, RB>(acc, at, xv);
    }
  }
  const f4 iv = dupf(c.mk.inv);
  LK_UNROLL for (int b = 0; b < RB; b++)
    LK_UNROLL for (int v = 0; v < RV; v++) stf(c.hp + (i0 + b) * RP + 4 * v, mulf(acc[b][v], iv));
}

template <class X, int RV>
static void f1_task(const Fwd<X>& c, int64_t t, float* scr) {  // rows [8t, 8t + 8)
  constexpr int RP = 4 * RV, RB = 16 / RV;
  const int64_t i0 = 8 * t, i1 = std::min(c.M, i0 + 8);
  int64_t i = i0;
  for (; i + RB <= i1; i += RB) h_rows<X, RV, RB>(c, i, scr);
  const int64_t rem = i1 - i;
  if constexpr (RB > 1) if (rem == 1) h_rows<X, RV, 1>(c, i, scr);
  if constexpr (RB > 2) if (rem == 2) h_rows<X, RV, 2>(c, i, scr);
  if constexpr (RB > 3) if (rem == 3) h_rows<X, RV, 3>(c, i, scr);
  float* pk = c.hk + t * RP * 8;
  for (int l = 0; l < 8; l++) {
    const int64_t row = i0 + l;
    for (int j = 0; j < RP; j++) pk[j * 8 + l] = row < c.M ? c.hp[row * RP + j] : 0.f;
  }
  if (c.h != c.hp)
    for (int64_t row = i0; row < i1; row++)
      for (int64_t j = 0; j < c.r; j++) c.h[row * c.r + j] = c.hp[row * RP + j];
}

template <class X, int RP>
static void y_tile(const Fwd<X>& c, int64_t blk, int64_t g0, int64_t g1) {  // rows of block blk, groups [g0, g1)
  const float* hk = c.hk + blk * RP * 8;
  const int64_t i0 = 8 * blk;
  const int nr = (int)std::min<int64_t>(8, c.M - i0);
  const f4 sv = dupf(c.s);
  for (int64_t g = g0; g < g1; g++) {
    f4 acc[8][2];
    mk8x8<RP>(acc, hk, c.BTb + g * RP * 8, 8);
    const int64_t n = 8 * g;
    const int nc = (int)std::min<int64_t>(8, c.N - n);
    const X* br = c.base + i0 * c.N + n;
    X* yr = c.y + i0 * c.N + n;
    if (nr == 8 && nc == 8) {
      LK_UNROLL for (int rr = 0; rr < 8; rr++) {
        Io<X>::st(yr + rr * c.N, fmav(Io<X>::ld(br + rr * c.N), acc[rr][0], sv));
        Io<X>::st(yr + rr * c.N + 4, fmav(Io<X>::ld(br + rr * c.N + 4), acc[rr][1], sv));
      }
    } else {  // last rows / columns: through memory (acc is only indexed by constants, so it stays in registers)
      alignas(16) float t[8][8];
      LK_UNROLL for (int rr = 0; rr < 8; rr++) {
        stf(t[rr], acc[rr][0]);
        stf(t[rr] + 4, acc[rr][1]);
      }
      const int n0 = std::min(nc, 4), n1 = nc - n0;
      for (int rr = 0; rr < nr; rr++) {
        st_part(yr + rr * c.N, fmav(ld_part(br + rr * c.N, n0), ldf(t[rr]), sv), n0);
        if (n1 > 0) st_part(yr + rr * c.N + 4, fmav(ld_part(br + rr * c.N + 4, n1), ldf(t[rr] + 4), sv), n1);
      }
    }
  }
}

template <class X, int RP>
static void f0_a(const Fwd<X>& c, int64_t t) {  // F0 task t of the A^T panel: rows [t F0_K, (t + 1) F0_K)
  const int64_t k0 = t * F0_K, k1 = std::min(c.K4, k0 + F0_K);
  for (int64_t j = 0; j < RP; j++) {
    if (j < c.r) {
      const float* a = c.A + j * c.K;
      for (int64_t k = k0; k < k1; k++) c.AT[k * RP + j] = k < c.K ? a[k] : 0.f;
    } else {
      for (int64_t k = k0; k < k1; k++) c.AT[k * RP + j] = 0.f;
    }
  }
}

template <class X, int RP>
static void f0_b(const Fwd<X>& c, int64_t t) {  // F0 task t of the B^T panels: 8-column groups [t F0_G, (t + 1) F0_G)
  const int64_t ng = c.N8 / 8, g0 = t * F0_G, g1 = std::min(ng, g0 + F0_G);
  for (int64_t g = g0; g < g1; g++) {
    float* o = c.BTb + g * RP * 8;
    for (int l = 0; l < 8; l++) {
      const int64_t n = 8 * g + l;
      for (int64_t j = 0; j < RP; j++) o[j * 8 + l] = (n < c.N && j < c.r) ? c.B[n * c.r + j] : 0.f;
    }
  }
}

template <class X, int RV>
static void f2(const Fwd<X>& c) {  // F2: y
  constexpr int RP = 4 * RV;
  const int64_t ng = c.N8 / 8, nblk = c.M8 / 8, rb = F2_ROWS / 8, gb = F2_COLS / 8;
  const int64_t nrc = (nblk + rb - 1) / rb, ncc = (ng + gb - 1) / gb;
  par(nrc * ncc, c.nthr, [&](int64_t t, int) noexcept {
    const int64_t b0 = (t / ncc) * rb, b1 = std::min(nblk, b0 + rb);
    const int64_t g0 = (t % ncc) * gb, g1 = std::min(ng, g0 + gb);
    for (int64_t blk = b0; blk < b1; blk++) y_tile<X, RP>(c, blk, g0, g1);
  });
}

template <class X, int RV>
static void run_fwd(Fwd<X>& c) {
  constexpr int RP = 4 * RV;
  // F0: panels (both kinds in one region)
  const int64_t nat = (c.K4 + F0_K - 1) / F0_K, nbt = (c.N8 / 8 + F0_G - 1) / F0_G;
  par(nat + nbt, c.nthr, [&](int64_t t, int) noexcept {
    if (t < nat)
      f0_a<X, RP>(c, t);
    else
      f0_b<X, RP>(c, t - nat);
  });
  // F1: h
  par(c.M8 / 8, c.nthr, [&](int64_t t, int w) noexcept { f1_task<X, RV>(c, t, c.scratch(w)); });
  f2<X, RV>(c);
}

template <class X, int RV>
static void run_h(Fwd<X>& c) {  // lora_h: F0's A^T panel, F1
  constexpr int RP = 4 * RV;
  par((c.K4 + F0_K - 1) / F0_K, c.nthr, [&](int64_t t, int) noexcept { f0_a<X, RP>(c, t); });
  par(c.M8 / 8, c.nthr, [&](int64_t t, int w) noexcept { f1_task<X, RV>(c, t, c.scratch(w)); });
}

template <class X, int RV>
static void run_y(Fwd<X>& c) {  // lora_y: F0's B^T panels, F2
  constexpr int RP = 4 * RV;
  par((c.N8 / 8 + F0_G - 1) / F0_G, c.nthr, [&](int64_t t, int) noexcept { f0_b<X, RP>(c, t); });
  f2<X, RV>(c);
}

template <class X>
static void fwd_impl(const Tensor& x, const Tensor& A, const Tensor& B, const Tensor& base, Tensor& y, Tensor& h,
                     double s, double p, int64_t seed) {
  Fwd<X> c;
  c.M = x.size(0);
  c.K = x.size(1);
  c.N = B.size(0);
  c.r = A.size(0);
  c.RP = c.r <= 16 ? 16 : 32;
  c.K4 = up(c.K, 4);
  c.N8 = up(c.N, 8);
  c.M8 = up(c.M, 8);
  c.x = static_cast<const X*>(x.const_data_ptr());
  c.base = static_cast<const X*>(base.const_data_ptr());
  c.y = static_cast<X*>(y.mutable_data_ptr());
  c.A = static_cast<const float*>(A.const_data_ptr());
  c.B = static_cast<const float*>(B.const_data_ptr());
  c.h = static_cast<float*>(h.mutable_data_ptr());
  c.s = (float)s;
  c.mk = make_mask(p, seed);
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  c.thr_bytes = ((size_t)16 / (c.RP / 4) * KCH * sizeof(float) + 64 + 63) & ~(size_t)63;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  for (int pass = 0; pass < 2; pass++) {  // measure, then carve
    Bump m;
    m.base = pass ? g_ws.p : nullptr;
    c.AT = m.take<float>((size_t)c.K4 * c.RP);
    c.BTb = m.take<float>((size_t)c.N8 * c.RP);
    c.hp = c.r == c.RP ? c.h : m.take<float>((size_t)c.M * c.RP);
    c.hk = m.take<float>((size_t)c.M8 * c.RP);
    c.thr = m.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_ws.reserve(m.off);
  }
  if (c.RP == 16)
    run_fwd<X, 4>(c);
  else
    run_fwd<X, 8>(c);
}

template <class X>
static void h_impl(const Tensor& x, const Tensor& A, Tensor& h, Tensor& hk, double p, int64_t seed) {
  Fwd<X> c;
  c.M = x.size(0);
  c.K = x.size(1);
  c.r = A.size(0);
  c.RP = c.r <= 16 ? 16 : 32;
  c.K4 = up(c.K, 4);
  c.M8 = up(c.M, 8);
  c.x = static_cast<const X*>(x.const_data_ptr());
  c.A = static_cast<const float*>(A.const_data_ptr());
  c.h = static_cast<float*>(h.mutable_data_ptr());
  c.hk = static_cast<float*>(hk.mutable_data_ptr());
  c.mk = make_mask(p, seed);
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  c.thr_bytes = ((size_t)16 / (c.RP / 4) * KCH * sizeof(float) + 64 + 63) & ~(size_t)63;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  for (int pass = 0; pass < 2; pass++) {  // measure, then carve
    Bump m;
    m.base = pass ? g_ws.p : nullptr;
    c.AT = m.take<float>((size_t)c.K4 * c.RP);
    c.hp = c.r == c.RP ? c.h : m.take<float>((size_t)c.M * c.RP);
    c.thr = m.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_ws.reserve(m.off);
  }
  if (c.RP == 16)
    run_h<X, 4>(c);
  else
    run_h<X, 8>(c);
}

template <class X>
static void y_impl(const Tensor& hk, const Tensor& B, const Tensor& base, Tensor& y, double s) {
  Fwd<X> c;
  c.M = base.size(0);
  c.N = B.size(0);
  c.r = B.size(1);
  c.RP = c.r <= 16 ? 16 : 32;
  c.N8 = up(c.N, 8);
  c.M8 = up(c.M, 8);
  c.base = static_cast<const X*>(base.const_data_ptr());
  c.y = static_cast<X*>(y.mutable_data_ptr());
  c.B = static_cast<const float*>(B.const_data_ptr());
  c.hk = const_cast<float*>(static_cast<const float*>(hk.const_data_ptr()));  // read only (y_tile)
  c.s = (float)s;
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  std::lock_guard<std::mutex> lk(g_ws.mu);
  for (int pass = 0; pass < 2; pass++) {  // measure, then carve
    Bump m;
    m.base = pass ? g_ws.p : nullptr;
    c.BTb = m.take<float>((size_t)c.N8 * c.RP);
    if (!pass) g_ws.reserve(m.off);
  }
  if (c.RP == 16)
    run_y<X, 4>(c);
  else
    run_y<X, 8>(c);
}

// ------------------------------------------------------------------------------------------- backward
constexpr int64_t RT = 64;  // rows per sub-tile (B1, B3)
constexpr int64_t PART_BUDGET = (int64_t)4 << 20;  // B1: bytes of dh partial sums (NC grows until they fit)
// Task sizes of the backward, read once when the library loads (tuning on the phone without a rebuild): B3's x columns
// per task, LORA_OP_KC (a multiple of 8, default 64; changes no result), and B1's smallest dy column block, LORA_OP_NC
// (a multiple of 4, default 128; changes the grouping of dh's partial sums). Neither depends on the thread count.
static int64_t env_int(const char* name, int64_t dflt, int64_t lo, int64_t hi, int64_t mult) {
  const char* s = std::getenv(name);
  if (!s || !*s) return dflt;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  return (end != s && *end == 0 && v >= lo && v <= hi && v % mult == 0) ? (int64_t)v : dflt;
}
static const int64_t g_kc = env_int("LORA_OP_KC", 64, 8, 4096, 8);
static const int64_t g_nc = env_int("LORA_OP_NC", 128, 4, 1 << 16, 4);

template <class X>
struct Bwd {
  int64_t M = 0, K = 0, N = 0, r = 0, RP = 0, M8 = 0, NC = 0, nt1 = 0, KC = 64, lda = 0;
  const X* dy = nullptr;
  const X* x = nullptr;
  X* dx = nullptr;
  const float* AP = nullptr;  // [RP][lda]: A, or A padded to RP rows / a multiple of 8 columns
  const float* BP = nullptr;  // [N (padded to 4)][RP]: B, or B padded
  const float* hp = nullptr;  // [M][RP]: h, or h padded
  float* part = nullptr;      // [nt1][M][RP]
  float* dhs = nullptr;       // [M][RP]
  float* dhk = nullptr;       // [M8 / 8][RP][8]
  float* dA = nullptr;        // output [r][K]
  float* dB = nullptr;        // output [N][r]
  float s = 1.f;
  Mask mk;
  bool need_dx = true;
  int nthr = 1;
  char* thr = nullptr;
  size_t thr_bytes = 0;
  float* scratch(int w) const { return reinterpret_cast<float*>(thr + (size_t)w * thr_bytes); }
};

template <class X, int RV, int RB>
static void dh_rows(const Bwd<X>& c, int64_t i0, int64_t n0, int64_t nw, float* part) {
  constexpr int RP = 4 * RV;
  f4 acc[RB][RV];
  LK_UNROLL for (int b = 0; b < RB; b++) LK_UNROLL for (int v = 0; v < RV; v++) acc[b][v] = zerof();
  const X* dyr = c.dy + i0 * c.N + n0;
  const float* bp = c.BP + n0 * RP;
  int64_t q = 0;
  for (; q + 4 <= nw; q += 4, bp += 4 * RP) {
    f4 d[RB];
    LK_UNROLL for (int b = 0; b < RB; b++) d[b] = Io<X>::ld(dyr + b * c.N + q);
    rk4<RV, RB>(acc, bp, d);
  }
  if (q < nw) {  // N % 4 != 0: zero lanes of dy against B's zero padding rows
    f4 d[RB];
    LK_UNROLL for (int b = 0; b < RB; b++) d[b] = ld_part(dyr + b * c.N + q, (int)(nw - q));
    rk4<RV, RB>(acc, bp, d);
  }
  LK_UNROLL for (int b = 0; b < RB; b++)
    LK_UNROLL for (int v = 0; v < RV; v++) stf(part + (i0 + b) * RP + 4 * v, acc[b][v]);
}

template <class X, int RV, bool TAIL>
static void dbt_cols(const Bwd<X>& c, int64_t t0, int64_t t1, int64_t n, int nv, float* dbt) {
  constexpr int RP = 4 * RV;
  for (int jg = 0; jg < RV / 4; jg++) {
    f4 acc[16];
    LK_UNROLL for (int jj = 0; jj < 16; jj++) acc[jj] = ldf(dbt + (16 * jg + jj) * c.NC);
    const X* d = c.dy + t0 * c.N + n;
    const float* hr = c.hp + t0 * RP + 16 * jg;
    for (int64_t i = t0; i < t1; i++, d += c.N, hr += RP) ck16(acc, TAIL ? ld_part(d, nv) : Io<X>::ld(d), hr);
    LK_UNROLL for (int jj = 0; jj < 16; jj++) stf(dbt + (16 * jg + jj) * c.NC, acc[jj]);
  }
}

template <class X, int RV>
static void b1_task(const Bwd<X>& c, int64_t t, float* scr) {  // dy columns [t NC, t NC + NC)
  constexpr int RP = 4 * RV, RB = 16 / RV;
  const int64_t n0 = t * c.NC, nw = std::min(c.NC, c.N - n0);
  float* dbt = scr;  // [RP][NC]: dB^T of the task's columns
  std::memset(dbt, 0, sizeof(float) * RP * c.NC);
  float* part = c.part + t * c.M * RP;
  for (int64_t t0 = 0; t0 < c.M; t0 += RT) {
    const int64_t t1 = std::min(c.M, t0 + RT);
    int64_t i = t0;
    for (; i + RB <= t1; i += RB) dh_rows<X, RV, RB>(c, i, n0, nw, part);
    const int64_t rem = t1 - i;
    if constexpr (RB > 1) if (rem == 1) dh_rows<X, RV, 1>(c, i, n0, nw, part);
    if constexpr (RB > 2) if (rem == 2) dh_rows<X, RV, 2>(c, i, n0, nw, part);
    if constexpr (RB > 3) if (rem == 3) dh_rows<X, RV, 3>(c, i, n0, nw, part);
    int64_t q = 0;
    for (; q + 4 <= nw; q += 4) dbt_cols<X, RV, false>(c, t0, t1, n0 + q, 4, dbt + q);
    if (q < nw) dbt_cols<X, RV, true>(c, t0, t1, n0 + q, (int)(nw - q), dbt + q);
  }
  for (int64_t n = 0; n < nw; n++)
    for (int64_t j = 0; j < c.r; j++) c.dB[(n0 + n) * c.r + j] = c.s * dbt[j * c.NC + n];
}

template <class X, int RV>
static void b2_task(const Bwd<X>& c, int64_t blk) {  // rows [8 blk, 8 blk + 8)
  constexpr int RP = 4 * RV;
  const f4 sv = dupf(c.s), iv = dupf(c.mk.inv);
  float* pk = c.dhk + blk * RP * 8;
  for (int l = 0; l < 8; l++) {
    const int64_t i = 8 * blk + l;
    alignas(16) float row[RP];
    if (i < c.M) {
      LK_UNROLL for (int v = 0; v < RV; v++) {
        f4 a = ldf(c.part + i * RP + 4 * v);
        for (int64_t t = 1; t < c.nt1; t++) a = addf(a, ldf(c.part + (t * c.M + i) * RP + 4 * v));
        stf(row + 4 * v, mulf(mulf(a, sv), iv));
      }
      for (int64_t j = c.r; j < RP; j++) row[j] = 0.f;
      std::memcpy(c.dhs + i * RP, row, sizeof(row));
    } else {
      for (int j = 0; j < RP; j++) row[j] = 0.f;
    }
    for (int j = 0; j < RP; j++) pk[j * 8 + l] = row[j];
  }
}

template <class X, int RP>
static void dx_tile(const Bwd<X>& c, int64_t blk, int64_t k0, int64_t kw, const uint32_t* km, int64_t t0) {
  const float* pk = c.dhk + blk * RP * 8;
  const int64_t i0 = 8 * blk;
  const int nr = (int)std::min<int64_t>(8, c.M - i0);
  for (int64_t q = 0; q < kw; q += 8) {
    f4 acc[8][2];
    mk8x8<RP>(acc, pk, c.AP + k0 + q, c.lda);
    const int nc = (int)std::min<int64_t>(8, kw - q);
    X* dxr = c.dx + i0 * c.K + k0 + q;
    const int64_t kc = c.KC;
    const uint32_t* kr = km + (i0 - t0) * kc + q;
    if (nr == 8 && nc == 8) {
      LK_UNROLL for (int rr = 0; rr < 8; rr++) {
        Io<X>::st(dxr + rr * c.K, selm(acc[rr][0], ldu(kr + rr * kc)));
        Io<X>::st(dxr + rr * c.K + 4, selm(acc[rr][1], ldu(kr + rr * kc + 4)));
      }
    } else {  // last rows / columns: through memory (acc is only indexed by constants, so it stays in registers)
      alignas(16) float t[8][8];
      LK_UNROLL for (int rr = 0; rr < 8; rr++) {
        stf(t[rr], acc[rr][0]);
        stf(t[rr] + 4, acc[rr][1]);
      }
      const int n0 = std::min(nc, 4), n1 = nc - n0;
      for (int rr = 0; rr < nr; rr++) {
        st_part(dxr + rr * c.K, selm(ldf(t[rr]), ldu(kr + rr * kc)), n0);
        if (n1 > 0) st_part(dxr + rr * c.K + 4, selm(ldf(t[rr] + 4), ldu(kr + rr * kc + 4)), n1);
      }
    }
  }
}

template <int RV>
static void da_cols(const float* dhs, int64_t t0, int64_t t1, const float* xm, float* dat, int64_t ld) {
  constexpr int RP = 4 * RV;
  for (int jg = 0; jg < RV / 4; jg++) {
    f4 acc[16];
    LK_UNROLL for (int jj = 0; jj < 16; jj++) acc[jj] = ldf(dat + (16 * jg + jj) * ld);
    const float* hr = dhs + t0 * RP + 16 * jg;
    const float* xr = xm;
    for (int64_t i = t0; i < t1; i++, hr += RP, xr += ld) ck16(acc, ldf(xr), hr);
    LK_UNROLL for (int jj = 0; jj < 16; jj++) stf(dat + (16 * jg + jj) * ld, acc[jj]);
  }
}

template <class X, int RV>
static void b3_task(const Bwd<X>& c, int64_t t, float* scr) {  // x columns [t KC, t KC + KC)
  constexpr int RP = 4 * RV;
  const int64_t kc = c.KC, k0 = t * kc, kw = std::min<int64_t>(kc, c.K - k0);
  float* dat = scr;                                        // [RP][KC]: dA of the task's columns
  float* xm = dat + RP * kc;                               // [RT][KC]: masked x of the sub-tile
  uint32_t* km = reinterpret_cast<uint32_t*>(xm + RT * kc);  // [RT][KC]: keep lanes of the sub-tile
  std::memset(dat, 0, sizeof(float) * RP * kc);
  for (int64_t t0 = 0; t0 < c.M; t0 += RT) {
    const int64_t t1 = std::min(c.M, t0 + RT);
    for (int64_t i = t0; i < t1; i++) {
      const uint32_t h0 = (uint32_t)(i * c.K + k0) + c.mk.key;
      if (c.need_dx)
        mask_seg<X, true>(c.x + i * c.K + k0, kw, h0, c.mk.tsh, xm + (i - t0) * kc, km + (i - t0) * kc);
      else
        mask_seg<X, false>(c.x + i * c.K + k0, kw, h0, c.mk.tsh, xm + (i - t0) * kc, nullptr);
    }
    if (c.need_dx)
      for (int64_t blk = t0 / 8; 8 * blk < t1; blk++) dx_tile<X, RP>(c, blk, k0, kw, km, t0);
    for (int64_t q = 0; q < kw; q += 4) da_cols<RV>(c.dhs, t0, t1, xm + q, dat + q, kc);
  }
  for (int64_t j = 0; j < c.r; j++) std::memcpy(c.dA + j * c.K + k0, dat + j * kc, sizeof(float) * kw);
}

template <class X, int RV>
static void run_bwd(Bwd<X>& c) {
  par(c.nt1, c.nthr, [&](int64_t t, int w) noexcept { b1_task<X, RV>(c, t, c.scratch(w)); });
  par(c.M8 / 8, c.nthr, [&](int64_t t, int) noexcept { b2_task<X, RV>(c, t); });
  par((c.K + c.KC - 1) / c.KC, c.nthr, [&](int64_t t, int w) noexcept { b3_task<X, RV>(c, t, c.scratch(w)); });
}

template <class X>
static void bwd_impl(const Tensor& dy, const Tensor& x, const Tensor& A, const Tensor& B, const Tensor& h, Tensor& dx,
                     Tensor& dA, Tensor& dB, double s, double p, int64_t seed, bool need_dx) {
  Bwd<X> c;
  c.M = x.size(0);
  c.K = x.size(1);
  c.N = B.size(0);
  c.r = A.size(0);
  c.RP = c.r <= 16 ? 16 : 32;
  c.M8 = up(c.M, 8);
  c.NC = g_nc;
  while (c.NC < c.N && (c.N + c.NC - 1) / c.NC * c.M * c.RP * (int64_t)sizeof(float) > PART_BUDGET) c.NC *= 2;
  c.nt1 = (c.N + c.NC - 1) / c.NC;
  c.KC = g_kc;
  c.dy = static_cast<const X*>(dy.const_data_ptr());
  c.x = static_cast<const X*>(x.const_data_ptr());
  c.dx = need_dx ? static_cast<X*>(dx.mutable_data_ptr()) : nullptr;
  c.dA = static_cast<float*>(dA.mutable_data_ptr());
  c.dB = static_cast<float*>(dB.mutable_data_ptr());
  c.s = (float)s;
  c.mk = make_mask(p, seed);
  c.need_dx = need_dx;
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  const size_t scr = std::max<size_t>((size_t)c.RP * c.NC, (size_t)c.RP * c.KC + 2 * (size_t)RT * c.KC);
  c.thr_bytes = (scr * sizeof(float) + 64 + 63) & ~(size_t)63;
  const float* A0 = static_cast<const float*>(A.const_data_ptr());
  const float* B0 = static_cast<const float*>(B.const_data_ptr());
  const float* h0 = static_cast<const float*>(h.const_data_ptr());
  const bool padA = c.r != c.RP || c.K % 8 != 0, padB = c.r != c.RP || c.N % 4 != 0, padH = c.r != c.RP;
  const int64_t K8 = up(c.K, 8), N4 = up(c.N, 4);
  c.lda = padA ? K8 : c.K;
  float *AP = nullptr, *BP = nullptr, *HP = nullptr;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  for (int pass = 0; pass < 2; pass++) {
    Bump m;
    m.base = pass ? g_ws.p : nullptr;
    AP = padA ? m.take<float>((size_t)c.RP * K8) : nullptr;
    BP = padB ? m.take<float>((size_t)N4 * c.RP) : nullptr;
    HP = padH ? m.take<float>((size_t)c.M * c.RP) : nullptr;
    c.part = m.take<float>((size_t)c.nt1 * c.M * c.RP);
    c.dhs = m.take<float>((size_t)c.M * c.RP);
    c.dhk = m.take<float>((size_t)c.M8 * c.RP);
    c.thr = m.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_ws.reserve(m.off);
  }
  // padded copies (r < 16, 16 < r < 32, K % 8 or N % 4 != 0: not the model's shapes), single-threaded
  if (padA) {
    for (int64_t j = 0; j < c.RP; j++)
      for (int64_t k = 0; k < K8; k++) AP[j * K8 + k] = (j < c.r && k < c.K) ? A0[j * c.K + k] : 0.f;
  }
  if (padB) {
    for (int64_t n = 0; n < N4; n++)
      for (int64_t j = 0; j < c.RP; j++) BP[n * c.RP + j] = (n < c.N && j < c.r) ? B0[n * c.r + j] : 0.f;
  }
  if (padH) {
    for (int64_t i = 0; i < c.M; i++)
      for (int64_t j = 0; j < c.RP; j++) HP[i * c.RP + j] = j < c.r ? h0[i * c.r + j] : 0.f;
  }
  c.AP = padA ? AP : A0;
  c.BP = padB ? BP : B0;
  c.hp = padH ? HP : h0;
  if (c.RP == 16)
    run_bwd<X, 4>(c);
  else
    run_bwd<X, 8>(c);
}

// ------------------------------------------------------------------------------------------- ops
static Tensor new_tensor(std::vector<int64_t> sz, ScalarType dt) { return torch::stable::empty(sz, dt); }
static const char* dtname(ScalarType t) {
  return t == ScalarType::BFloat16 ? "bfloat16" : t == ScalarType::Float ? "float32" : "other";
}

struct Dims {
  int64_t M, K, N, r;
  ScalarType io;
};

// x [M, K], A [r, K], B [N, r] and the [M, N] tensor (base or dy); all checks before any parallel region
static Dims check_common(const char* op, const Tensor& x, const Tensor& A, const Tensor& B, const Tensor& mn,
                         const char* mn_name, double s, double p) {
  STD_TORCH_CHECK(x.is_cpu() && A.is_cpu() && B.is_cpu() && mn.is_cpu(), op, ": CPU tensors only");
  STD_TORCH_CHECK(x.dim() == 2 && A.dim() == 2 && B.dim() == 2 && mn.dim() == 2, op, ": x, A, B and ", mn_name,
                  " must be 2-D");
  Dims d;
  d.M = x.size(0);
  d.K = x.size(1);
  d.r = A.size(0);
  d.N = B.size(0);
  STD_TORCH_CHECK(A.size(1) == d.K, op, ": A must be [r, K] with K = x.size(1) = ", d.K, ", has ", A.size(1));
  STD_TORCH_CHECK(B.size(1) == d.r, op, ": B must be [N, r] with r = A.size(0) = ", d.r, ", has ", B.size(1));
  STD_TORCH_CHECK(d.r >= 1 && d.r <= 32, op, ": rank must be 1..32, is ", d.r);
  STD_TORCH_CHECK(d.K >= 1 && d.N >= 1, op, ": empty in or out features");
  STD_TORCH_CHECK(mn.size(0) == d.M && mn.size(1) == d.N, op, ": ", mn_name, " must be [M, N] = [", d.M, ", ", d.N,
                  "], is [", mn.size(0), ", ", mn.size(1), "]");
  d.io = x.scalar_type();
  STD_TORCH_CHECK(d.io == ScalarType::BFloat16 || d.io == ScalarType::Float, op, ": x must be bfloat16 or float32, is ",
                  dtname(d.io));
  STD_TORCH_CHECK(mn.scalar_type() == d.io, op, ": ", mn_name, " must have x's dtype (", dtname(d.io), ")");
  STD_TORCH_CHECK(A.scalar_type() == ScalarType::Float && B.scalar_type() == ScalarType::Float, op,
                  ": A and B must be float32");
  STD_TORCH_CHECK((uint64_t)d.M * (uint64_t)d.K <= ((uint64_t)1 << 32), op, ": M K must fit in 32 bits (mask index)");
  STD_TORCH_CHECK(std::isfinite(s), op, ": scaling must be finite");
  check_p(p, op);
  return d;
}

std::tuple<Tensor, Tensor> lora_fwd(Tensor x, Tensor A, Tensor B, Tensor base, double s, double p, int64_t seed) {
  const Dims d = check_common("lora_fwd", x, A, B, base, "base", s, p);
  const Tensor xc = torch::stable::contiguous(x), Ac = torch::stable::contiguous(A), Bc = torch::stable::contiguous(B),
               bc = torch::stable::contiguous(base);
  Tensor y = new_tensor({d.M, d.N}, d.io);
  Tensor h = new_tensor({d.M, d.r}, ScalarType::Float);
  if (d.M == 0) return std::make_tuple(y, h);
  if (d.io == ScalarType::BFloat16)
    fwd_impl<uint16_t>(xc, Ac, Bc, bc, y, h, s, p, seed);
  else
    fwd_impl<float>(xc, Ac, Bc, bc, y, h, s, p, seed);
  return std::make_tuple(y, h);
}

// lora_fwd's first half: h and h packed for F2 ([ceil(M / 8)][RP][8] fp32, RP = 16 for r <= 16, else 32)
std::tuple<Tensor, Tensor> lora_h(Tensor x, Tensor A, double p, int64_t seed) {
  STD_TORCH_CHECK(x.is_cpu() && A.is_cpu(), "lora_h: CPU tensors only");
  STD_TORCH_CHECK(x.dim() == 2 && A.dim() == 2, "lora_h: x and A must be 2-D");
  const int64_t M = x.size(0), K = x.size(1), r = A.size(0);
  STD_TORCH_CHECK(A.size(1) == K, "lora_h: A must be [r, K] with K = x.size(1) = ", K, ", has ", A.size(1));
  STD_TORCH_CHECK(r >= 1 && r <= 32, "lora_h: rank must be 1..32, is ", r);
  STD_TORCH_CHECK(K >= 1, "lora_h: empty in features");
  const ScalarType io = x.scalar_type();
  STD_TORCH_CHECK(io == ScalarType::BFloat16 || io == ScalarType::Float, "lora_h: x must be bfloat16 or float32, is ",
                  dtname(io));
  STD_TORCH_CHECK(A.scalar_type() == ScalarType::Float, "lora_h: A must be float32");
  STD_TORCH_CHECK((uint64_t)M * (uint64_t)K <= ((uint64_t)1 << 32), "lora_h: M K must fit in 32 bits (mask index)");
  check_p(p, "lora_h");
  const Tensor xc = torch::stable::contiguous(x), Ac = torch::stable::contiguous(A);
  const int64_t RP = r <= 16 ? 16 : 32;
  Tensor h = new_tensor({M, r}, ScalarType::Float);
  Tensor hk = new_tensor({up(M, 8) / 8, RP, 8}, ScalarType::Float);
  if (M == 0) return std::make_tuple(h, hk);
  if (io == ScalarType::BFloat16)
    h_impl<uint16_t>(xc, Ac, h, hk, p, seed);
  else
    h_impl<float>(xc, Ac, h, hk, p, seed);
  return std::make_tuple(h, hk);
}

// lora_fwd's second half: y = rnd(base + s (h B^T)) from lora_h's packed h; lora_fwd's y bit for bit
Tensor lora_y(Tensor hk, Tensor B, Tensor base, double s) {
  STD_TORCH_CHECK(hk.is_cpu() && B.is_cpu() && base.is_cpu(), "lora_y: CPU tensors only");
  STD_TORCH_CHECK(B.dim() == 2 && base.dim() == 2 && hk.dim() == 3, "lora_y: B and base must be 2-D, hk 3-D");
  const int64_t M = base.size(0), N = B.size(0), r = B.size(1), RP = r <= 16 ? 16 : 32;
  STD_TORCH_CHECK(r >= 1 && r <= 32, "lora_y: rank must be 1..32, is ", r);
  STD_TORCH_CHECK(N >= 1 && base.size(1) == N, "lora_y: base must be [M, N] with N = B.size(0) = ", N);
  STD_TORCH_CHECK(hk.size(0) == up(M, 8) / 8 && hk.size(1) == RP && hk.size(2) == 8,
                  "lora_y: hk must be lora_h's packed h for M = ", M, " and rank ", r);
  const ScalarType io = base.scalar_type();
  STD_TORCH_CHECK(io == ScalarType::BFloat16 || io == ScalarType::Float, "lora_y: base must be bfloat16 or float32, is ",
                  dtname(io));
  STD_TORCH_CHECK(B.scalar_type() == ScalarType::Float && hk.scalar_type() == ScalarType::Float,
                  "lora_y: B and hk must be float32");
  STD_TORCH_CHECK(std::isfinite(s), "lora_y: scaling must be finite");
  const Tensor hc = torch::stable::contiguous(hk), Bc = torch::stable::contiguous(B),
               bc = torch::stable::contiguous(base);
  Tensor y = new_tensor({M, N}, io);
  if (M == 0) return y;
  if (io == ScalarType::BFloat16)
    y_impl<uint16_t>(hc, Bc, bc, y, s);
  else
    y_impl<float>(hc, Bc, bc, y, s);
  return y;
}

std::tuple<Tensor, Tensor, Tensor> lora_bwd(Tensor dy, Tensor x, Tensor A, Tensor B, Tensor h, double s, double p,
                                            int64_t seed, bool need_dx) {
  const Dims d = check_common("lora_bwd", x, A, B, dy, "dy", s, p);
  STD_TORCH_CHECK(h.is_cpu() && h.dim() == 2 && h.size(0) == d.M && h.size(1) == d.r, "lora_bwd: h must be [M, r]");
  STD_TORCH_CHECK(h.scalar_type() == ScalarType::Float, "lora_bwd: h must be float32");
  const Tensor dyc = torch::stable::contiguous(dy), xc = torch::stable::contiguous(x),
               Ac = torch::stable::contiguous(A), Bc = torch::stable::contiguous(B), hc = torch::stable::contiguous(h);
  Tensor dx = need_dx ? new_tensor({d.M, d.K}, d.io) : new_tensor({0}, d.io);
  Tensor dA = new_tensor({d.r, d.K}, ScalarType::Float);
  Tensor dB = new_tensor({d.N, d.r}, ScalarType::Float);
  if (d.M == 0) {
    std::memset(dA.mutable_data_ptr(), 0, sizeof(float) * d.r * d.K);
    std::memset(dB.mutable_data_ptr(), 0, sizeof(float) * d.N * d.r);
    return std::make_tuple(dx, dA, dB);
  }
  if (d.io == ScalarType::BFloat16)
    bwd_impl<uint16_t>(dyc, xc, Ac, Bc, hc, dx, dA, dB, s, p, seed, need_dx);
  else
    bwd_impl<float>(dyc, xc, Ac, Bc, hc, dx, dA, dB, s, p, seed, need_dx);
  return std::make_tuple(dx, dA, dB);
}

// the keep mask of an [M, K] input (the shape of x; its values are not read), from the kernels' vector hash
Tensor lora_keep(Tensor x, double p, int64_t seed) {
  STD_TORCH_CHECK(x.dim() == 2, "lora_keep: x must be 2-D");
  const int64_t M = x.size(0), K = x.size(1);
  STD_TORCH_CHECK((uint64_t)M * (uint64_t)K <= ((uint64_t)1 << 32), "lora_keep: M K must fit in 32 bits");
  check_p(p, "lora_keep");
  Tensor out = new_tensor({M, K}, ScalarType::Bool);
  if (M == 0 || K == 0) return out;
  uint8_t* o = static_cast<uint8_t*>(out.mutable_data_ptr());
  const Mask mk = make_mask(p, seed);
  const int nthr = std::max(1, (int)torch::stable::get_num_threads());
  par(M, nthr, [&](int64_t i, int) noexcept {
    const u4 tv = dupu(mk.tsh), four = dupu(4u);
    u4 hv = addu(dupu((uint32_t)(i * K) + mk.key), iota4());
    alignas(16) uint32_t lane[4];
    for (int64_t k = 0; k < K; k += 4) {
      stu(lane, keepv(hv, tv));
      for (int l = 0; l < 4 && k + l < K; l++) o[i * K + k + l] = lane[l] ? 1 : 0;
      hv = addu(hv, four);
    }
  });
  return out;
}

// bytes held by the workspace (after freeing it when release); the tensor only routes the call to the CPU kernel
int64_t lora_workspace(Tensor x, bool release) {
  (void)x;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  if (release) g_ws.release();
  return (int64_t)g_ws.cap;
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(nputrain, m) {
  m.def("lora_fwd(Tensor x, Tensor A, Tensor B, Tensor base, float s, float p, int seed) -> (Tensor, Tensor)");
  m.def("lora_bwd(Tensor dy, Tensor x, Tensor A, Tensor B, Tensor h, float s, float p, int seed, bool need_dx=True) "
        "-> (Tensor, Tensor, Tensor)");
  m.def("lora_keep(Tensor x, float p, int seed) -> Tensor");
  m.def("lora_h(Tensor x, Tensor A, float p, int seed) -> (Tensor, Tensor)");
  m.def("lora_y(Tensor hk, Tensor B, Tensor base, float s) -> Tensor");
  m.def("lora_workspace(Tensor x, bool release) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(nputrain, CPU, m) {
  m.impl("lora_fwd", TORCH_BOX(&lora_fwd));
  m.impl("lora_bwd", TORCH_BOX(&lora_bwd));
  m.impl("lora_keep", TORCH_BOX(&lora_keep));
  m.impl("lora_h", TORCH_BOX(&lora_h));
  m.impl("lora_y", TORCH_BOX(&lora_y));
  m.impl("lora_workspace", TORCH_BOX(&lora_workspace));
}
