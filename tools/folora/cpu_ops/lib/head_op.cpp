// head_op: the vocabulary head of Qwen3.5 (the tied, frozen embedding W [V, H] in bf16) on the few dozen answer rows of
// --answer-logits, forward and input gradient, as CPU ops (N6c, research/nputrain/cpu_ops/HEAD_FUSED.md), on PyTorch's
// stable ABI. Built into understudy_ops with understudy_ops.cpp, gdn_op.cpp, lora_op.cpp and mlp_op.cpp; the ops are a
// fragment of gdn_op.cpp's library `nputrain`. Python side and autograd node: cpu_ops/head_op.py.
//
// Ops (namespace nputrain):
//   head_fwd(x, w, kernel = -1) -> y                 x [M, H] bf16, w [V, H] bf16: y = x w^T, [M, V] fp32
//   head_bwd(g, w, bf16_out = False, kernel = -1) -> dx
//                                                     g [M, V] fp32 or bf16: dx = g w, [M, H] fp32, or bf16 rounded once
//                                                     (to nearest even) when bf16_out
//   head_info(x) -> int     bit 0 aarch64 build, 1 the CPU has BF16 (HWCAP2_BF16), 2 EBF16, 3 FPCR.EBF is set in this
//                           thread, bits 4..7 the kernel that kernel = -1 selects, bits 32..63 FPCR (aarch64)
//   head_workspace(x, release) -> int                 bytes held by the op's workspace (after freeing it when release)
// kernel = -1: 1 where the CPU has BF16 (aarch64; $HEAD_OP_KERNEL=0 forces 0), else 0.
//   0  portable fp32: bf16 values widened to fp32 (exact), fused multiply-adds in a fixed order on 4-lane vectors (NEON
//      or x86 with the same operations: bitwise the same results on both); the backward uses g in fp32
//   1  BFMMLA (Armv8.6 BF16: 2x4 by 4x2 bf16 blocks into a 2x2 fp32 block); the backward rounds g to bf16 first (as
//      today's path does). On x86 the same kernel runs with the instruction emulated (tests of its tiling)
//   2  BFMMLA's arithmetic in plain scalar code in kernel 1's summation order (tests: kernel 1 must equal it bitwise)
//
// BFMMLA with FPCR.EBF = 0 (Linux's default; Arm ARM BFMatMulAdd / BFDotAdd): for each element of the 2x2 block,
// s = RO(s + RO(a0 b0 + a1 b1)), then s = RO(s + RO(a2 b2 + a3 b3)): the products of two bf16 are exact in fp32, both
// sums are rounded to odd (truncate, then set the last bit when inexact: twice round-to-nearest's error bound, unbiased
// on average), denormal inputs and results are flushed to zero, NaNs become the default NaN, overflow gives infinity,
// FPCR's rounding mode is ignored. Kernel 2 (and kernel 1 on x86) compute exactly this.
//
// Passes (each a parallel region on torch's pool: parallel_for(0, nthreads, 1) starts the workers, each takes fixed-size
// tasks from an atomic counter, as in gdn_op.cpp / lora_op.cpp; every task writes its own outputs):
//   forward   tasks of VT = 64 vocabulary rows ($HEAD_OP_VT). Per 8 rows (kernel 0: 4) W is read once, row by row,
//             into a per-worker operand buffer (kernel 1: row pairs interleaved by 4 columns, BFMMLA's operand order;
//             kernel 0: widened to fp32), then every tile of x rows runs against it (kernel 1: 4 row pairs x 4
//             vocabulary pairs = 16 accumulators of 2x2; kernel 0: 4 x 4 rows, lanes over h, lane sums
//             (l0 + l1) + (l2 + l3)). x is packed once per call (kernel 1: row pairs, zero padded; kernel 0: fp32).
//   backward  the rows of g in groups of up to 64; per group, tasks = chunks of VC vocabulary rows (VC = V / 64
//             rounded up to a multiple of 256, within 256..4096, or $HEAD_OP_VC): a chunk accumulates its rows into its
//             own partial dx in fp32, sub-chunk by sub-chunk (SV = 256 rows, $HEAD_OP_SV: W read row by row and laid
//             out by 8-column tiles, kernel 1 transposed 4 x 8 into BFMMLA's operand order; g packed, kernel 1
//             rounded to bf16), tiles of 5 row pairs x 8 columns (kernel 1) or 8 rows x 8 columns (kernel 0); then a
//             second region adds the partials in chunk order and rounds once.
// The decomposition depends only on the shapes (VC only on V), never on the thread count, and every sum has a fixed
// order: results are bitwise the same for any thread count and schedule. Kernels 0 and 2 compute the same numbers on x86
// and aarch64 (explicit fma, -ffp-contract=off). Kernel 1 equals kernel 2 bitwise if the hardware follows the Arm ARM
// pseudocode (test_head_op.py emul / digest check this on the phone); it is not bitwise kernel 0 (other arithmetic).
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
#include <vector>

#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1UL << 14)
#endif
#ifndef HWCAP2_EBF16
#define HWCAP2_EBF16 (1UL << 32)
#endif
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

namespace {

#define HK_INLINE static inline __attribute__((always_inline))
#define HK_UNROLL _Pragma("GCC unroll 64")

// ------------------------------------------------------------------------------------------- vectors
#if defined(__aarch64__)
typedef float32x4_t f4;
typedef uint32x4_t u4;
typedef uint16x8_t b8;  // 8 bf16, raw bits
HK_INLINE f4 ldf(const float* p) { return vld1q_f32(p); }
HK_INLINE void stf(float* p, f4 v) { vst1q_f32(p, v); }
HK_INLINE f4 zerof() { return vdupq_n_f32(0.f); }
HK_INLINE f4 addf(f4 a, f4 b) { return vaddq_f32(a, b); }
HK_INLINE f4 fmav(f4 c, f4 a, f4 b) { return vfmaq_f32(c, a, b); }                          // c + a b, one rounding
template <int L> HK_INLINE f4 fmal(f4 c, f4 a, f4 v) { return vfmaq_laneq_f32(c, a, v, L); }  // c + a v[L]
HK_INLINE b8 ldb(const uint16_t* p) { return vld1q_u16(p); }
HK_INLINE void stb(uint16_t* p, b8 v) { vst1q_u16(p, v); }
HK_INLINE f4 ld_bf4(const uint16_t* p) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16)); }
HK_INLINE f4 bf_lo(b8 v) { return vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)); }  // lanes 0..3 as fp32
HK_INLINE f4 bf_hi(b8 v) { return vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)); }           // lanes 4..7
HK_INLINE b8 zip1_16(b8 a, b8 b) { return vzip1q_u16(a, b); }  // a0 b0 a1 b1 a2 b2 a3 b3
HK_INLINE b8 zip2_16(b8 a, b8 b) { return vzip2q_u16(a, b); }  // a4 b4 .. a7 b7
HK_INLINE b8 zip1_32(b8 a, b8 b) {                             // a0 a1 b0 b1 a2 a3 b2 b3
  return vreinterpretq_u16_u32(vzip1q_u32(vreinterpretq_u32_u16(a), vreinterpretq_u32_u16(b)));
}
HK_INLINE b8 zip2_32(b8 a, b8 b) {  // a4 a5 b4 b5 a6 a7 b6 b7
  return vreinterpretq_u16_u32(vzip2q_u32(vreinterpretq_u32_u16(a), vreinterpretq_u32_u16(b)));
}
HK_INLINE b8 zip1_64(b8 a, b8 b) {  // a0..a3 b0..b3
  return vreinterpretq_u16_u64(vzip1q_u64(vreinterpretq_u64_u16(a), vreinterpretq_u64_u16(b)));
}
HK_INLINE b8 zip2_64(b8 a, b8 b) {  // a4..a7 b4..b7
  return vreinterpretq_u16_u64(vzip2q_u64(vreinterpretq_u64_u16(a), vreinterpretq_u64_u16(b)));
}
HK_INLINE f4 lo2(f4 a, f4 b) {  // a0 a1 b0 b1
  return vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)));
}
HK_INLINE f4 hi2(f4 a, f4 b) {  // a2 a3 b2 b3
  return vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)));
}
HK_INLINE uint16x4_t rne4(f4 v) {  // to bf16, round to nearest even (c10's round_to_nearest_even), NaN -> 0x7fc0
  const u4 u = vreinterpretq_u32_f32(v);
  const u4 rnd = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u)));
  const u4 q = vbslq_u32(vceqq_f32(v, v), rnd, vdupq_n_u32(0x7fc00000u));
  return vshrn_n_u32(q, 16);
}
HK_INLINE void st_bf16(uint16_t* p, f4 v) { vst1_u16(p, rne4(v)); }
// BFMMLA: c (2x2, row-major) += a (2x4: lanes 0..3 row 0, 4..7 row 1) times b^T (b: lanes 0..3 column 0, 4..7 column 1)
HK_INLINE f4 mmla(f4 c, b8 a, b8 b) { return vbfmmlaq_f32(c, vreinterpretq_bf16_u16(a), vreinterpretq_bf16_u16(b)); }
#define HEAD_AARCH64 1
#else
typedef float f4 __attribute__((vector_size(16)));
typedef uint32_t u4 __attribute__((vector_size(16)));
typedef int32_t i4m __attribute__((vector_size(16)));
typedef uint16_t b8 __attribute__((vector_size(16)));
typedef int16_t i8m __attribute__((vector_size(16)));
HK_INLINE f4 ldf(const float* p) { f4 v; std::memcpy(&v, p, 16); return v; }
HK_INLINE void stf(float* p, f4 v) { std::memcpy(p, &v, 16); }
HK_INLINE f4 dupf(float x) { f4 r = {x, x, x, x}; return r; }
HK_INLINE f4 zerof() { return dupf(0.f); }
HK_INLINE f4 addf(f4 a, f4 b) { return a + b; }
HK_INLINE f4 fmav(f4 c, f4 a, f4 b) {
#if defined(__FMA__)
  return (f4)_mm_fmadd_ps((__m128)a, (__m128)b, (__m128)c);
#else
  f4 r;
  for (int i = 0; i < 4; i++) r[i] = std::fma(a[i], b[i], c[i]);
  return r;
#endif
}
// x86 broadcasts the scalar (a lane broadcast there costs a shuffle per FMA): the same products as NEON's by-lane FMA
template <int L> HK_INLINE f4 fmal(f4 c, f4 a, f4 v) { return fmav(c, a, dupf(v[L])); }
HK_INLINE b8 ldb(const uint16_t* p) { b8 v; std::memcpy(&v, p, 16); return v; }
HK_INLINE void stb(uint16_t* p, b8 v) { std::memcpy(p, &v, 16); }
HK_INLINE f4 ld_bf4(const uint16_t* p) {
  const u4 u = {p[0], p[1], p[2], p[3]};
  return (f4)(u << 16);
}
HK_INLINE f4 bf_lo(b8 v) {
  const u4 u = {v[0], v[1], v[2], v[3]};
  return (f4)(u << 16);
}
HK_INLINE f4 bf_hi(b8 v) {
  const u4 u = {v[4], v[5], v[6], v[7]};
  return (f4)(u << 16);
}
HK_INLINE b8 zip1_16(b8 a, b8 b) { return __builtin_shuffle(a, b, (i8m){0, 8, 1, 9, 2, 10, 3, 11}); }
HK_INLINE b8 zip2_16(b8 a, b8 b) { return __builtin_shuffle(a, b, (i8m){4, 12, 5, 13, 6, 14, 7, 15}); }
HK_INLINE b8 zip1_32(b8 a, b8 b) { return __builtin_shuffle(a, b, (i8m){0, 1, 8, 9, 2, 3, 10, 11}); }
HK_INLINE b8 zip2_32(b8 a, b8 b) { return __builtin_shuffle(a, b, (i8m){4, 5, 12, 13, 6, 7, 14, 15}); }
HK_INLINE b8 zip1_64(b8 a, b8 b) { return __builtin_shuffle(a, b, (i8m){0, 1, 2, 3, 8, 9, 10, 11}); }
HK_INLINE b8 zip2_64(b8 a, b8 b) { return __builtin_shuffle(a, b, (i8m){4, 5, 6, 7, 12, 13, 14, 15}); }
HK_INLINE f4 lo2(f4 a, f4 b) { return __builtin_shuffle(a, b, (i4m){0, 1, 4, 5}); }
HK_INLINE f4 hi2(f4 a, f4 b) { return __builtin_shuffle(a, b, (i4m){2, 3, 6, 7}); }
HK_INLINE u4 bf16_bits(f4 v) {  // the rounded bf16 in the low 16 bits of each lane (the same integer steps as NEON's)
  const u4 u = (u4)v;
  const u4 rnd = u + 0x7fffu + ((u >> 16) & 1u);
  const u4 num = (u4)(v == v);
  return ((rnd & num) | ((u4){0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u} & ~num)) >> 16;
}
HK_INLINE void st_bf16(uint16_t* p, f4 v) {
  const u4 q = bf16_bits(v);
  for (int i = 0; i < 4; i++) p[i] = (uint16_t)q[i];
}
static f4 mmla(f4 c, b8 a, b8 b);  // BFMMLA emulated (below)
#define HEAD_AARCH64 0
#endif

HK_INLINE float bf2f(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
HK_INLINE uint16_t f2bf(float f) {  // round to nearest even, NaN -> 0x7fc0 (st_bf16's lanes)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
HK_INLINE b8 ldb_part(const uint16_t* p, int64_t n) {  // the first n (0..8) elements, zeros after
  alignas(16) uint16_t t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t i = 0; i < n; i++) t[i] = p[i];
  return ldb(t);
}
HK_INLINE float hsum(f4 v) {  // (l0 + l1) + (l2 + l3)
  alignas(16) float t[4];
  stf(t, v);
  return (t[0] + t[1]) + (t[2] + t[3]);
}
HK_INLINE void st8f(float* p, f4 a, f4 b, int n) {  // the first n (1..8) of the 8 lanes a, b
  if (n == 8) {
    stf(p, a);
    stf(p + 4, b);
    return;
  }
  alignas(16) float t[8];
  stf(t, a);
  stf(t + 4, b);
  for (int i = 0; i < n; i++) p[i] = t[i];
}
HK_INLINE void st8h(uint16_t* p, f4 a, f4 b, int n) {  // the same, rounded to bf16
  if (n == 8) {
    st_bf16(p, a);
    st_bf16(p + 4, b);
    return;
  }
  alignas(16) uint16_t t[8];
  st_bf16(t, a);
  st_bf16(t + 4, b);
  for (int i = 0; i < n; i++) p[i] = t[i];
}

// ------------------------------------------------------------------------------------------- BFMMLA's arithmetic
// BFDotAdd with FPCR.EBF = 0 in scalar code (kernel 2 everywhere; kernel 1's instruction on x86). Every step is first
// computed exactly in double (a product of two bf16; the sum of two floats as TwoSum's s + e), then rounded to odd at
// double precision and from there to float: rounding to odd at 53 and then at 24 bits equals rounding to odd at 24 bits
// directly (the sticky last bit keeps the information that the result was inexact).
HK_INLINE uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
HK_INLINE float bitsf(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
HK_INLINE float ftz(float a) {  // a denormal input becomes a zero of its sign
  const uint32_t u = fbits(a);
  return (u & 0x7f800000u) ? a : bitsf(u & 0x80000000u);
}
// RO_24(hi + lo) for an exact value hi + lo with |lo| <= ulp(hi) / 2 (lo = 0: hi is exact); results below 2^-126 in
// magnitude become zeros of their sign (tininess before rounding), 2^128 and above infinities, NaN the default NaN.
static inline float ro_round(double hi, double lo) {
  if (hi != hi) return bitsf(0x7fc00000u);
  uint64_t u;
  std::memcpy(&u, &hi, 8);
  const uint64_t sgn = u & 0x8000000000000000ull;
  uint64_t mag = u ^ sgn;
  const uint32_t fs = (uint32_t)(sgn >> 32);
  if (mag == 0x7ff0000000000000ull) return bitsf(fs | 0x7f800000u);
  if (lo != 0.0 && mag != 0) {  // hi + lo is no double: truncate toward zero, then make the last bit odd (RO_53)
    if ((lo < 0.0) != (sgn != 0)) mag -= 1;  // |hi + lo| < |hi|: the double below |hi|
    mag |= 1;
  }
  const int e = (int)(mag >> 52);
  if (e < 1023 - 126) return bitsf(fs);                  // flushed to zero
  if (e > 1023 + 127) return bitsf(fs | 0x7f800000u);    // overflow: infinity
  const uint64_t m = mag & 0x000fffffffffffffull;
  uint32_t f = fs | ((uint32_t)(e - 1023 + 127) << 23) | (uint32_t)(m >> 29);
  if (m & 0x1fffffffull) f |= 1u;  // inexact: the last bit odd
  return bitsf(f);
}
static inline float ro_add(float a, float b) {
  const double x = ftz(a), y = ftz(b);
  const double s = x + y, bb = s - x, e = (x - (s - bb)) + (y - bb);  // TwoSum: s + e = x + y exactly
  return ro_round(s, e);
}
static inline float ro_mul(float a, float b) { return ro_round((double)ftz(a) * (double)ftz(b), 0.0); }  // exact product
// s + a0 b0 + a1 b1 as BFDotAdd: RO(s + RO(RO(a0 b0) + RO(a1 b1)))
static inline float bfdot_emul(float s, uint16_t a0, uint16_t a1, uint16_t b0, uint16_t b1) {
  return ro_add(s, ro_add(ro_mul(bf2f(a0), bf2f(b0)), ro_mul(bf2f(a1), bf2f(b1))));
}
#if !HEAD_AARCH64
// BFMMLA on x86: r_ij = BFDotAdd(BFDotAdd(c_ij, a(i, 0..1), b(j, 0..1)), a(i, 2..3), b(j, 2..3)) (QEMU's gvec_bfmmla)
static f4 mmla(f4 c, b8 a, b8 b) {
  alignas(16) float r[4];
  alignas(16) uint16_t x[8], y[8];
  std::memcpy(r, &c, 16);
  std::memcpy(x, &a, 16);
  std::memcpy(y, &b, 16);
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      float s = r[2 * i + j];
      s = bfdot_emul(s, x[4 * i], x[4 * i + 1], y[4 * j], y[4 * j + 1]);
      s = bfdot_emul(s, x[4 * i + 2], x[4 * i + 3], y[4 * j + 2], y[4 * j + 3]);
      r[2 * i + j] = s;
    }
  f4 o;
  std::memcpy(&o, r, 16);
  return o;
}
#endif

// ------------------------------------------------------------------------------------------- workspace, threads, knobs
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
    STD_TORCH_CHECK(posix_memalign(&q, al, sz) == 0 && q, "head: cannot allocate a workspace of ", sz, " bytes");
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
static inline size_t up64(size_t a) { return (a + 63) & ~(size_t)63; }

// Knobs, read once when the library loads (tuning on the phone without a rebuild): HEAD_OP_VT, the forward's vocabulary
// rows per task (multiple of 8, default 64; changes no result); HEAD_OP_SV, the backward's sub-chunk rows (multiple of
// 4, default 256; changes no result); HEAD_OP_VC, the backward's chunk rows (multiple of 256; default from V; changes
// the grouping of the partial sums, i.e. dx's rounding); HEAD_OP_KERNEL=0 makes kernel = -1 select kernel 0.
static int64_t env_int(const char* name, int64_t dflt, int64_t lo, int64_t hi, int64_t mult) {
  const char* s = std::getenv(name);
  if (!s || !*s) return dflt;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  return (end != s && *end == 0 && v >= lo && v <= hi && v % mult == 0) ? (int64_t)v : dflt;
}
static const int64_t g_vt = env_int("HEAD_OP_VT", 64, 8, 1 << 20, 8);
static const int64_t g_sv = env_int("HEAD_OP_SV", 256, 4, 4096, 4);
static const int64_t g_vc = env_int("HEAD_OP_VC", 0, 256, 1 << 22, 256);
static const int64_t g_kenv = env_int("HEAD_OP_KERNEL", -1, 0, 1, 1);
constexpr int64_t MG = 64;  // backward: rows of g per group

static bool detect_bf16() {
#if HEAD_AARCH64
  return (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0;
#else
  return false;
#endif
}
static const bool g_bf16 = detect_bf16();

static int pick_kernel(int64_t k) {
  if (k >= 0) return (int)k;
#if HEAD_AARCH64
  return (g_bf16 && g_kenv != 0) ? 1 : 0;
#else
  return 0;
#endif
}

static int64_t bwd_chunk(int64_t V) {  // VC: about 64 chunks, 256..4096 rows, a multiple of 256 (from V only)
  if (g_vc > 0) return g_vc;
  const int64_t c = up((V + 63) / 64, 256);
  return std::min<int64_t>(4096, std::max<int64_t>(256, c));
}

// ------------------------------------------------------------------------------------------- forward
struct Fwd {
  int64_t M = 0, H = 0, V = 0;
  int64_t H4 = 0, H8 = 0;   // H rounded up to 4, 8
  int64_t NQ = 0, NQ8 = 0;  // k-steps of 4 columns: carrying data (H4 / 4), stored (H8 / 4)
  int64_t MP2 = 0, M4 = 0;  // row pairs (kernel 1), rows rounded up to 4 (kernel 0)
  int64_t VT = 64;
  const uint16_t* x = nullptr;     // [M][H]
  const uint16_t* w = nullptr;     // [V][H]
  float* y = nullptr;              // [M][V]
  uint16_t* xp = nullptr;          // kernel 1: [MP2][NQ8][8]: x(2p, 4q..4q+3), x(2p + 1, 4q..4q+3), zero padded
  float* x32 = nullptr;            // kernel 0: [M4][H4], zero padded
  const uint16_t* zrow = nullptr;  // H8 zeros: the rows past V
  int nthr = 1;
  char* thr = nullptr;
  size_t thr_bytes = 0;
  char* scratch(int wk) const { return thr + (size_t)wk * thr_bytes; }
  const uint16_t* wrow(int64_t v) const { return v < V ? w + v * H : zrow; }
};

static void pack_x1(const Fwd& c, int64_t p) {
  uint16_t* o = c.xp + p * c.NQ8 * 8;
  for (int r = 0; r < 2; r++) {
    const int64_t m = 2 * p + r;
    for (int64_t q = 0; q < c.NQ8; q++)
      for (int k = 0; k < 4; k++) {
        const int64_t h = 4 * q + k;
        o[q * 8 + 4 * r + k] = (m < c.M && h < c.H) ? c.x[m * c.H + h] : (uint16_t)0;
      }
  }
}

// W rows v0..v0+7 (zero rows past V) in BFMMLA's second-operand order: wz[4 q + j] = (W(v0 + 2j, 4q..4q+3),
// W(v0 + 2j + 1, 4q..4q+3)) for q < NQ8 (zeros past H). Each row is read once, front to back.
static void zip8(const Fwd& c, int64_t v0, b8* wz) {
  const uint16_t* r[8];
  for (int k = 0; k < 8; k++) r[k] = c.wrow(v0 + k);
  const int64_t nf = c.H / 8;
  for (int64_t t = 0; t < nf; t++) {
    b8 a[8];
    HK_UNROLL for (int k = 0; k < 8; k++) a[k] = ldb(r[k] + 8 * t);
    b8* o = wz + 8 * t;  // k-step 2t: o[0..3]; 2t + 1: o[4..7]
    HK_UNROLL for (int j = 0; j < 4; j++) {
      o[j] = zip1_64(a[2 * j], a[2 * j + 1]);
      o[4 + j] = zip2_64(a[2 * j], a[2 * j + 1]);
    }
  }
  if (nf * 8 < c.H) {
    b8 a[8];
    for (int k = 0; k < 8; k++) a[k] = ldb_part(r[k] + 8 * nf, c.H - 8 * nf);
    b8* o = wz + 8 * nf;
    for (int j = 0; j < 4; j++) {
      o[j] = zip1_64(a[2 * j], a[2 * j + 1]);
      o[4 + j] = zip2_64(a[2 * j], a[2 * j + 1]);
    }
  }
}

// y for row pairs [p0, p0 + NP) and vocabulary rows v0..v0+7: acc[i][j] = 2x2 block (rows 2(p0 + i) + 0 / 1, vocabulary
// rows v0 + 2j + 0 / 1), k-steps in ascending order
template <int NP>
HK_INLINE void fwd_tile1(const Fwd& c, const b8* wz, int64_t p0, int64_t v0) {
  f4 acc[NP][4];
  HK_UNROLL for (int i = 0; i < NP; i++) HK_UNROLL for (int j = 0; j < 4; j++) acc[i][j] = zerof();
  const int64_t ldx = c.NQ8 * 8;
  const uint16_t* xr = c.xp + p0 * ldx;
  int64_t q = 0;
  for (; q + 2 <= c.NQ; q += 2) {
    const b8* bq = wz + 4 * q;
    const b8 b00 = bq[0], b10 = bq[1], b20 = bq[2], b30 = bq[3];
    const b8 b01 = bq[4], b11 = bq[5], b21 = bq[6], b31 = bq[7];
    HK_UNROLL for (int i = 0; i < NP; i++) {
      const b8 a0 = ldb(xr + i * ldx + 8 * q), a1 = ldb(xr + i * ldx + 8 * q + 8);
      acc[i][0] = mmla(mmla(acc[i][0], a0, b00), a1, b01);
      acc[i][1] = mmla(mmla(acc[i][1], a0, b10), a1, b11);
      acc[i][2] = mmla(mmla(acc[i][2], a0, b20), a1, b21);
      acc[i][3] = mmla(mmla(acc[i][3], a0, b30), a1, b31);
    }
  }
  if (q < c.NQ) {  // H4 / 4 odd: one more k-step
    const b8* bq = wz + 4 * q;
    const b8 b0 = bq[0], b1 = bq[1], b2 = bq[2], b3 = bq[3];
    HK_UNROLL for (int i = 0; i < NP; i++) {
      const b8 a0 = ldb(xr + i * ldx + 8 * q);
      acc[i][0] = mmla(acc[i][0], a0, b0);
      acc[i][1] = mmla(acc[i][1], a0, b1);
      acc[i][2] = mmla(acc[i][2], a0, b2);
      acc[i][3] = mmla(acc[i][3], a0, b3);
    }
  }
  const int nv = (int)std::min<int64_t>(8, c.V - v0);
  HK_UNROLL for (int i = 0; i < NP; i++) {
    const int64_t m = 2 * (p0 + i);
    st8f(c.y + m * c.V + v0, lo2(acc[i][0], acc[i][1]), lo2(acc[i][2], acc[i][3]), nv);
    if (m + 1 < c.M) st8f(c.y + (m + 1) * c.V + v0, hi2(acc[i][0], acc[i][1]), hi2(acc[i][2], acc[i][3]), nv);
  }
}

static void run_fwd1(const Fwd& c) {
  par(c.MP2, c.nthr, [&](int64_t p, int) noexcept { pack_x1(c, p); });
  const int64_t nt = (c.V + c.VT - 1) / c.VT;
  par(nt, c.nthr, [&](int64_t t, int wk) noexcept {
    b8* wz = reinterpret_cast<b8*>(c.scratch(wk));
    const int64_t v1 = std::min(c.V, (t + 1) * c.VT);
    for (int64_t v0 = t * c.VT; v0 < v1; v0 += 8) {
      zip8(c, v0, wz);
      int64_t p = 0;
      for (; p + 4 <= c.MP2; p += 4) fwd_tile1<4>(c, wz, p, v0);
      switch (c.MP2 - p) {
        case 3: fwd_tile1<3>(c, wz, p, v0); break;
        case 2: fwd_tile1<2>(c, wz, p, v0); break;
        case 1: fwd_tile1<1>(c, wz, p, v0); break;
        default: break;
      }
    }
  });
}

// kernel 0: W rows v0..v0+3 widened to fp32, ws[k][H4] (zeros past V and H)
static void widen4(const Fwd& c, int64_t v0, float* ws) {
  for (int k = 0; k < 4; k++) {
    const uint16_t* r = c.wrow(v0 + k);
    float* o = ws + k * c.H4;
    int64_t h = 0;
    for (; h + 4 <= c.H; h += 4) stf(o + h, ld_bf4(r + h));
    for (; h < c.H4; h++) o[h] = h < c.H ? bf2f(r[h]) : 0.f;
  }
}

// rows m0..m0+3 x vocabulary rows v0..v0+3: lane l accumulates the columns h = l mod 4 in ascending order (fma), then
// (l0 + l1) + (l2 + l3)
HK_INLINE void fwd_tile0(const Fwd& c, const float* ws, int64_t m0, int64_t v0) {
  f4 acc[4][4];
  HK_UNROLL for (int i = 0; i < 4; i++) HK_UNROLL for (int j = 0; j < 4; j++) acc[i][j] = zerof();
  const int64_t ld = c.H4;
  const float* xr = c.x32 + m0 * ld;
  for (int64_t h = 0; h < ld; h += 4) {
    const f4 w0 = ldf(ws + h), w1 = ldf(ws + ld + h), w2 = ldf(ws + 2 * ld + h), w3 = ldf(ws + 3 * ld + h);
    HK_UNROLL for (int i = 0; i < 4; i++) {
      const f4 xv = ldf(xr + i * ld + h);
      acc[i][0] = fmav(acc[i][0], xv, w0);
      acc[i][1] = fmav(acc[i][1], xv, w1);
      acc[i][2] = fmav(acc[i][2], xv, w2);
      acc[i][3] = fmav(acc[i][3], xv, w3);
    }
  }
  alignas(16) float s[4][4];
  HK_UNROLL for (int i = 0; i < 4; i++) HK_UNROLL for (int j = 0; j < 4; j++) s[i][j] = hsum(acc[i][j]);
  const int nv = (int)std::min<int64_t>(4, c.V - v0);
  for (int i = 0; i < 4 && m0 + i < c.M; i++)
    for (int j = 0; j < nv; j++) c.y[(m0 + i) * c.V + v0 + j] = s[i][j];
}

static void run_fwd0(const Fwd& c) {
  par(c.M4, c.nthr, [&](int64_t m, int) noexcept {
    float* o = c.x32 + m * c.H4;
    for (int64_t h = 0; h < c.H4; h++) o[h] = (m < c.M && h < c.H) ? bf2f(c.x[m * c.H + h]) : 0.f;
  });
  const int64_t nt = (c.V + c.VT - 1) / c.VT;
  par(nt, c.nthr, [&](int64_t t, int wk) noexcept {
    float* ws = reinterpret_cast<float*>(c.scratch(wk));
    const int64_t v1 = std::min(c.V, (t + 1) * c.VT);
    for (int64_t v0 = t * c.VT; v0 < v1; v0 += 4) {
      widen4(c, v0, ws);
      for (int64_t m0 = 0; m0 < c.M4; m0 += 4) fwd_tile0(c, ws, m0, v0);
    }
  });
}

// kernel 2: BFMMLA's arithmetic in scalar code, column pairs in ascending order (kernel 1's order), zeros past H up to H4
static void run_fwd2(const Fwd& c) {
  const int64_t nt = (c.V + c.VT - 1) / c.VT;
  par(nt, c.nthr, [&](int64_t t, int) noexcept {
    const int64_t v1 = std::min(c.V, (t + 1) * c.VT);
    for (int64_t v = t * c.VT; v < v1; v++) {
      const uint16_t* wr = c.w + v * c.H;
      for (int64_t m = 0; m < c.M; m++) {
        const uint16_t* xr = c.x + m * c.H;
        float s = 0.f;
        for (int64_t h = 0; h < c.H4; h += 2) {
          const uint16_t a0 = h < c.H ? xr[h] : (uint16_t)0, a1 = h + 1 < c.H ? xr[h + 1] : (uint16_t)0;
          const uint16_t b0 = h < c.H ? wr[h] : (uint16_t)0, b1 = h + 1 < c.H ? wr[h + 1] : (uint16_t)0;
          s = bfdot_emul(s, a0, a1, b0, b1);
        }
        c.y[m * c.V + v] = s;
      }
    }
  });
}

// ------------------------------------------------------------------------------------------- backward
struct Bwd {
  int64_t M = 0, H = 0, V = 0, H8 = 0, NT = 0;  // NT: 8-column tiles (H8 / 8)
  int64_t VC = 0, SV = 0, NCH = 0;              // chunk rows, sub-chunk rows, chunks
  int64_t m0 = 0, mg = 0, MP2 = 0, MG8 = 0;     // the group: rows [m0, m0 + mg); its row pairs; rows rounded up to 8
  bool g16 = false;                             // g is bf16
  const float* gf = nullptr;                    // [M][V] (fp32 g)
  const uint16_t* gh = nullptr;                 // [M][V] (bf16 g)
  const uint16_t* w = nullptr;                  // [V][H]
  float* part = nullptr;  // kernel 1: [NCH][MP2][NT][4] f4; kernel 0: [NCH][MG8][H8]; kernel 2: [NCH][mg][H8]
  const uint16_t* zrow = nullptr;  // H8 zeros
  int nthr = 1;
  char* thr = nullptr;
  size_t thr_bytes = 0;
  char* scratch(int wk) const { return thr + (size_t)wk * thr_bytes; }
  uint16_t gbf(int64_t m, int64_t v) const {  // g of group row m in bf16 (fp32 g: rounded to nearest even)
    return g16 ? gh[(m0 + m) * V + v] : f2bf(gf[(m0 + m) * V + v]);
  }
};

// kernel 1, sub-chunk [vs, vs + nrows): gp[p][q] = (g(2p, vs + 4q..+3), g(2p + 1, vs + 4q..+3)) in bf16, zeros past the
// group's rows and past nrows (q < nq, the k-steps of the sub-chunk; row stride SV / 4 k-steps)
static void pack_g1(const Bwd& c, int64_t vs, int64_t nrows, int64_t nq, uint16_t* gp) {
  const int64_t svq = c.SV / 4;
  for (int64_t p = 0; p < c.MP2; p++)
    for (int r = 0; r < 2; r++) {
      const int64_t m = 2 * p + r;
      uint16_t* o = gp + p * svq * 8 + 4 * r;
      int64_t q = 0;
      if (m < c.mg && !c.g16) {  // whole k-steps rounded 4 lanes at a time
        const float* g = c.gf + (c.m0 + m) * c.V + vs;
        for (; 4 * q + 4 <= nrows; q++) st_bf16(o + 8 * q, ldf(g + 4 * q));
      }
      for (; q < nq; q++)
        for (int k = 0; k < 4; k++) {
          const int64_t v = 4 * q + k;
          o[8 * q + k] = (m < c.mg && v < nrows) ? c.gbf(m, vs + v) : (uint16_t)0;
        }
    }
}

// 4 rows x 8 columns -> BFMMLA's second operand for 4 column pairs: o[j] = (W(v..v+3, 2j), W(v..v+3, 2j + 1))
HK_INLINE void tr4x8(b8 r0, b8 r1, b8 r2, b8 r3, b8* o) {
  const b8 t0 = zip1_16(r0, r1), t1 = zip2_16(r0, r1), t2 = zip1_16(r2, r3), t3 = zip2_16(r2, r3);
  o[0] = zip1_32(t0, t2);
  o[1] = zip2_32(t0, t2);
  o[2] = zip1_32(t1, t3);
  o[3] = zip2_32(t1, t3);
}

// kernel 1: wt[t][q][j] = (W(vs + 4q..+3, 8t + 2j), W(vs + 4q..+3, 8t + 2j + 1)), zero rows past nrows, zero columns
// past H; rows read 4 at a time, front to back (stride of q: SV / 4)
static void transpose_w1(const Bwd& c, int64_t vs, int64_t nrows, int64_t nq, b8* wt) {
  const int64_t svq = c.SV / 4, nf = c.H / 8;
  for (int64_t q = 0; q < nq; q++) {
    const uint16_t* r[4];
    for (int k = 0; k < 4; k++) {
      const int64_t v = 4 * q + k;
      r[k] = v < nrows ? c.w + (vs + v) * c.H : c.zrow;
    }
    int64_t t = 0;
    for (; t < nf; t++)
      tr4x8(ldb(r[0] + 8 * t), ldb(r[1] + 8 * t), ldb(r[2] + 8 * t), ldb(r[3] + 8 * t), wt + (t * svq + q) * 4);
    if (t < c.NT) {
      const int64_t n = c.H - 8 * t;
      tr4x8(ldb_part(r[0] + 8 * t, n), ldb_part(r[1] + 8 * t, n), ldb_part(r[2] + 8 * t, n),
            ldb_part(r[3] + 8 * t, n), wt + (t * svq + q) * 4);
    }
  }
}

// partial dx of row pairs [p0, p0 + NP) x columns 8t..8t+7 over the sub-chunk's nq k-steps: acc[i][j] = 2x2 block (rows
// 2(p0 + i) + 0 / 1, columns 8t + 2j + 0 / 1), continued from the partial unless first
template <int NP>
HK_INLINE void bwd_tile1(const Bwd& c, const uint16_t* gp, const b8* wtt, int64_t nq, f4* part, int64_t p0, int64_t t,
                         bool first) {
  const int64_t svq = c.SV / 4;
  f4 acc[NP][4];
  HK_UNROLL for (int i = 0; i < NP; i++) {
    const f4* pt = part + ((p0 + i) * c.NT + t) * 4;
    HK_UNROLL for (int j = 0; j < 4; j++) acc[i][j] = first ? zerof() : pt[j];
  }
  const uint16_t* ga = gp + p0 * svq * 8;
  for (int64_t q = 0; q < nq; q++) {
    const b8* bq = wtt + 4 * q;
    const b8 b0 = bq[0], b1 = bq[1], b2 = bq[2], b3 = bq[3];
    HK_UNROLL for (int i = 0; i < NP; i++) {
      const b8 a = ldb(ga + (i * svq + q) * 8);
      acc[i][0] = mmla(acc[i][0], a, b0);
      acc[i][1] = mmla(acc[i][1], a, b1);
      acc[i][2] = mmla(acc[i][2], a, b2);
      acc[i][3] = mmla(acc[i][3], a, b3);
    }
  }
  HK_UNROLL for (int i = 0; i < NP; i++) {
    f4* pt = part + ((p0 + i) * c.NT + t) * 4;
    HK_UNROLL for (int j = 0; j < 4; j++) pt[j] = acc[i][j];
  }
}

static void bwd_task1(const Bwd& c, int64_t ch, char* scr) {
  const int64_t svq = c.SV / 4;
  uint16_t* gp = reinterpret_cast<uint16_t*>(scr);                                   // [MP2][SV / 4][8]
  b8* wt = reinterpret_cast<b8*>(scr + up64((size_t)c.MP2 * svq * 16));             // [NT][SV / 4][4]
  f4* part = reinterpret_cast<f4*>(c.part) + ch * c.MP2 * c.NT * 4;
  const int64_t v_beg = ch * c.VC, v_end = std::min(c.V, v_beg + c.VC);
  for (int64_t vs = v_beg; vs < v_end; vs += c.SV) {
    const int64_t nrows = std::min(c.SV, v_end - vs), nq = (nrows + 3) / 4;
    const bool first = vs == v_beg;
    pack_g1(c, vs, nrows, nq, gp);
    transpose_w1(c, vs, nrows, nq, wt);
    for (int64_t t = 0; t < c.NT; t++) {
      const b8* wtt = wt + t * svq * 4;
      int64_t p = 0;
      for (; p + 5 <= c.MP2; p += 5) bwd_tile1<5>(c, gp, wtt, nq, part, p, t, first);
      switch (c.MP2 - p) {
        case 4: bwd_tile1<4>(c, gp, wtt, nq, part, p, t, first); break;
        case 3: bwd_tile1<3>(c, gp, wtt, nq, part, p, t, first); break;
        case 2: bwd_tile1<2>(c, gp, wtt, nq, part, p, t, first); break;
        case 1: bwd_tile1<1>(c, gp, wtt, nq, part, p, t, first); break;
        default: break;
      }
    }
  }
}

// kernel 0: acc[r][0..1] (row mt + r, columns 8t..8t+7) += W(v, .) g(r, v) for the sub-chunk's rows v in ascending
// order, one fma each; gs: g of the sub-chunk in fp32 by row quads, [SV / 4][MG8][4]; wtt: W's 8-column tile t, [SV][8]
template <int L> HK_INLINE void bwd_lane0(f4 (&acc)[8][2], b8 wv, const f4 (&gv)[8]) {
  const f4 lo = bf_lo(wv), hi = bf_hi(wv);
  HK_UNROLL for (int r = 0; r < 8; r++) {
    acc[r][0] = fmal<L>(acc[r][0], lo, gv[r]);
    acc[r][1] = fmal<L>(acc[r][1], hi, gv[r]);
  }
}
HK_INLINE void bwd_tile0(const Bwd& c, const float* gs, const uint16_t* wtt, int64_t nq, float* part, int64_t mt,
                         int64_t t, bool first) {
  f4 acc[8][2];
  const int64_t ldp = c.H8, ldq = c.MG8 * 4;
  float* pr = part + mt * ldp + 8 * t;
  HK_UNROLL for (int r = 0; r < 8; r++) {
    acc[r][0] = first ? zerof() : ldf(pr + r * ldp);
    acc[r][1] = first ? zerof() : ldf(pr + r * ldp + 4);
  }
  const float* gq = gs + mt * 4;
  const uint16_t* wq = wtt;
  for (int64_t q = 0; q < nq; q++, gq += ldq, wq += 32) {
    f4 gv[8];
    HK_UNROLL for (int r = 0; r < 8; r++) gv[r] = ldf(gq + 4 * r);
    bwd_lane0<0>(acc, ldb(wq), gv);
    bwd_lane0<1>(acc, ldb(wq + 8), gv);
    bwd_lane0<2>(acc, ldb(wq + 16), gv);
    bwd_lane0<3>(acc, ldb(wq + 24), gv);
  }
  HK_UNROLL for (int r = 0; r < 8; r++) {
    stf(pr + r * ldp, acc[r][0]);
    stf(pr + r * ldp + 4, acc[r][1]);
  }
}

static void bwd_task0(const Bwd& c, int64_t ch, char* scr) {
  float* gs = reinterpret_cast<float*>(scr);                                             // [SV / 4][MG8][4]
  uint16_t* wt = reinterpret_cast<uint16_t*>(scr + up64((size_t)c.MG8 * c.SV * 4));     // [NT][SV][8]
  float* part = c.part + ch * c.MG8 * c.H8;
  const int64_t v_beg = ch * c.VC, v_end = std::min(c.V, v_beg + c.VC), nf = c.H / 8;
  for (int64_t vs = v_beg; vs < v_end; vs += c.SV) {
    const int64_t nrows = std::min(c.SV, v_end - vs), nq = (nrows + 3) / 4, n4 = 4 * nq;
    const bool first = vs == v_beg;
    for (int64_t m = 0; m < c.MG8; m++) {  // g in fp32, zeros past the group's rows and past nrows
      float* o = gs + 4 * m;
      for (int64_t v = 0; v < n4; v++) {
        float x = 0.f;
        if (m < c.mg && v < nrows) x = c.g16 ? bf2f(c.gh[(c.m0 + m) * c.V + vs + v]) : c.gf[(c.m0 + m) * c.V + vs + v];
        o[(v >> 2) * c.MG8 * 4 + (v & 3)] = x;
      }
    }
    for (int64_t v = 0; v < n4; v++) {  // W by 8-column tiles: wt[t][v][0..7] = W(vs + v, 8t..8t+7), rows front to back
      const uint16_t* r = v < nrows ? c.w + (vs + v) * c.H : c.zrow;
      int64_t t = 0;
      for (; t < nf; t++) stb(wt + (t * c.SV + v) * 8, ldb(r + 8 * t));
      if (t < c.NT) stb(wt + (t * c.SV + v) * 8, ldb_part(r + 8 * t, c.H - 8 * t));
    }
    for (int64_t t = 0; t < c.NT; t++)
      for (int64_t mt = 0; mt < c.MG8; mt += 8) bwd_tile0(c, gs, wt + t * c.SV * 8, nq, part, mt, t, first);
  }
}

// kernel 2: one group row's partial over a chunk, BFMMLA's arithmetic in scalar code, row pairs in ascending order up to
// the chunk's rows rounded up to 4 (kernel 1's order; zeros past V)
static void bwd_task2(const Bwd& c, int64_t ch, int64_t m) {
  float* out = c.part + (ch * c.mg + m) * c.H8;
  const int64_t v_beg = ch * c.VC, v_end = std::min(c.V, v_beg + c.VC), v_top = v_beg + up(v_end - v_beg, 4);
  for (int64_t h = 0; h < c.H; h++) {
    float s = 0.f;
    for (int64_t v = v_beg; v < v_top; v += 2) {
      const uint16_t g0 = v < v_end ? c.gbf(m, v) : (uint16_t)0, g1 = v + 1 < v_end ? c.gbf(m, v + 1) : (uint16_t)0;
      const uint16_t w0 = v < v_end ? c.w[v * c.H + h] : (uint16_t)0;
      const uint16_t w1 = v + 1 < v_end ? c.w[(v + 1) * c.H + h] : (uint16_t)0;
      s = bfdot_emul(s, g0, g1, w0, w1);
    }
    out[h] = s;
  }
}

// dx rows of the group = the partials added in chunk order (fp32), rounded once to the output dtype
static void reduce_rows(const Bwd& c, int64_t rows_alloc, float* dxf, uint16_t* dxh) {
  const int64_t ncb = (c.H + 255) / 256;
  par(c.mg * ncb, c.nthr, [&](int64_t task, int) noexcept {
    const int64_t m = task / ncb, h0 = (task % ncb) * 256, h1 = std::min(c.H, h0 + 256);
    const float* p0 = c.part + m * c.H8;
    const int64_t stride = rows_alloc * c.H8;
    const int64_t o = (c.m0 + m) * c.H;
    int64_t h = h0;
    for (; h + 4 <= h1; h += 4) {
      f4 s = ldf(p0 + h);
      for (int64_t ch = 1; ch < c.NCH; ch++) s = addf(s, ldf(p0 + ch * stride + h));
      if (dxh)
        st_bf16(dxh + o + h, s);
      else
        stf(dxf + o + h, s);
    }
    for (; h < h1; h++) {
      float s = p0[h];
      for (int64_t ch = 1; ch < c.NCH; ch++) s += p0[ch * stride + h];
      if (dxh)
        dxh[o + h] = f2bf(s);
      else
        dxf[o + h] = s;
    }
  });
}
static void reduce_pairs(const Bwd& c, float* dxf, uint16_t* dxh) {  // kernel 1's partial layout
  const int64_t ntb = (c.NT + 31) / 32;
  par(c.MP2 * ntb, c.nthr, [&](int64_t task, int) noexcept {
    const int64_t p = task / ntb, t0 = (task % ntb) * 32, t1 = std::min(c.NT, t0 + 32);
    const f4* base = reinterpret_cast<const f4*>(c.part) + p * c.NT * 4;
    const int64_t stride = c.MP2 * c.NT * 4;
    const int64_t m = c.m0 + 2 * p;
    const bool two = 2 * p + 1 < c.mg;
    for (int64_t t = t0; t < t1; t++) {
      f4 s0 = base[t * 4], s1 = base[t * 4 + 1], s2 = base[t * 4 + 2], s3 = base[t * 4 + 3];
      for (int64_t ch = 1; ch < c.NCH; ch++) {
        const f4* b = base + ch * stride + t * 4;
        s0 = addf(s0, b[0]);
        s1 = addf(s1, b[1]);
        s2 = addf(s2, b[2]);
        s3 = addf(s3, b[3]);
      }
      const int n = (int)std::min<int64_t>(8, c.H - 8 * t);
      if (dxh) {
        st8h(dxh + m * c.H + 8 * t, lo2(s0, s1), lo2(s2, s3), n);
        if (two) st8h(dxh + (m + 1) * c.H + 8 * t, hi2(s0, s1), hi2(s2, s3), n);
      } else {
        st8f(dxf + m * c.H + 8 * t, lo2(s0, s1), lo2(s2, s3), n);
        if (two) st8f(dxf + (m + 1) * c.H + 8 * t, hi2(s0, s1), hi2(s2, s3), n);
      }
    }
  });
}

// ------------------------------------------------------------------------------------------- ops
static const char* dtname(ScalarType t) {
  return t == ScalarType::BFloat16 ? "bfloat16" : t == ScalarType::Float ? "float32" : "other";
}

static int check_kernel(const char* op, int64_t kernel) {
  STD_TORCH_CHECK(kernel >= -1 && kernel <= 2, op, ": kernel must be -1 (auto), 0, 1 or 2, is ", kernel);
  const int k = pick_kernel(kernel);
#if HEAD_AARCH64
  STD_TORCH_CHECK(k != 1 || g_bf16, op, ": kernel 1 (BFMMLA) needs a CPU with BF16 (HWCAP2_BF16); this one has none");
#endif
  return k;
}

static void check_w(const char* op, const Tensor& w) {
  STD_TORCH_CHECK(w.is_cpu() && w.dim() == 2, op, ": w must be a 2-D CPU tensor [V, H]");
  STD_TORCH_CHECK(w.scalar_type() == ScalarType::BFloat16, op, ": w must be bfloat16, is ", dtname(w.scalar_type()));
  STD_TORCH_CHECK(w.size(0) >= 1 && w.size(1) >= 1, op, ": w must not be empty");
}

Tensor head_fwd(Tensor x, Tensor w, int64_t kernel) {
  check_w("head_fwd", w);
  STD_TORCH_CHECK(x.is_cpu() && x.dim() == 2, "head_fwd: x must be a 2-D CPU tensor [M, H]");
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::BFloat16, "head_fwd: x must be bfloat16, is ", dtname(x.scalar_type()));
  STD_TORCH_CHECK(x.size(1) == w.size(1), "head_fwd: x must be [M, H] with H = w.size(1) = ", w.size(1), ", has ",
                  x.size(1));
  const int k = check_kernel("head_fwd", kernel);
  Fwd c;
  c.M = x.size(0);
  c.H = w.size(1);
  c.V = w.size(0);
  Tensor y = torch::stable::empty(std::vector<int64_t>{c.M, c.V}, ScalarType::Float);
  if (c.M == 0) return y;
  const Tensor xc = torch::stable::contiguous(x), wc = torch::stable::contiguous(w);
  c.H4 = up(c.H, 4);
  c.H8 = up(c.H, 8);
  c.NQ = c.H4 / 4;
  c.NQ8 = c.H8 / 4;
  c.MP2 = (c.M + 1) / 2;
  c.M4 = up(c.M, 4);
  c.VT = g_vt;
  c.x = static_cast<const uint16_t*>(xc.const_data_ptr());
  c.w = static_cast<const uint16_t*>(wc.const_data_ptr());
  c.y = static_cast<float*>(y.mutable_data_ptr());
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  c.thr_bytes = k == 1 ? up64((size_t)8 * c.H8 * 2) : k == 0 ? up64((size_t)4 * c.H4 * 4) : 0;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  uint16_t* zrow = nullptr;
  for (int pass = 0; pass < 2; pass++) {  // measure, then carve
    Bump b;
    b.base = pass ? g_ws.p : nullptr;
    zrow = b.take<uint16_t>((size_t)c.H8);
    c.xp = k == 1 ? b.take<uint16_t>((size_t)c.MP2 * c.NQ8 * 8) : nullptr;
    c.x32 = k == 0 ? b.take<float>((size_t)c.M4 * c.H4) : nullptr;
    c.thr = b.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_ws.reserve(b.off);
  }
  std::memset(zrow, 0, sizeof(uint16_t) * c.H8);
  c.zrow = zrow;
  if (k == 1)
    run_fwd1(c);
  else if (k == 0)
    run_fwd0(c);
  else
    run_fwd2(c);
  return y;
}

Tensor head_bwd(Tensor g, Tensor w, bool bf16_out, int64_t kernel) {
  check_w("head_bwd", w);
  STD_TORCH_CHECK(g.is_cpu() && g.dim() == 2, "head_bwd: g must be a 2-D CPU tensor [M, V]");
  STD_TORCH_CHECK(g.scalar_type() == ScalarType::BFloat16 || g.scalar_type() == ScalarType::Float,
                  "head_bwd: g must be float32 or bfloat16, is ", dtname(g.scalar_type()));
  STD_TORCH_CHECK(g.size(1) == w.size(0), "head_bwd: g must be [M, V] with V = w.size(0) = ", w.size(0), ", has ",
                  g.size(1));
  const int k = check_kernel("head_bwd", kernel);
  Bwd c;
  c.M = g.size(0);
  c.H = w.size(1);
  c.V = w.size(0);
  Tensor dx = torch::stable::empty(std::vector<int64_t>{c.M, c.H}, bf16_out ? ScalarType::BFloat16 : ScalarType::Float);
  if (c.M == 0) return dx;
  const Tensor gc = torch::stable::contiguous(g), wc = torch::stable::contiguous(w);
  c.H8 = up(c.H, 8);
  c.NT = c.H8 / 8;
  c.VC = bwd_chunk(c.V);
  c.SV = std::min(g_sv, c.VC);
  c.NCH = (c.V + c.VC - 1) / c.VC;
  c.g16 = gc.scalar_type() == ScalarType::BFloat16;
  if (c.g16)
    c.gh = static_cast<const uint16_t*>(gc.const_data_ptr());
  else
    c.gf = static_cast<const float*>(gc.const_data_ptr());
  c.w = static_cast<const uint16_t*>(wc.const_data_ptr());
  float* dxf = bf16_out ? nullptr : static_cast<float*>(dx.mutable_data_ptr());
  uint16_t* dxh = bf16_out ? static_cast<uint16_t*>(dx.mutable_data_ptr()) : nullptr;
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  // sizes for the largest group
  const int64_t mgx = std::min(MG, c.M), mp2x = (mgx + 1) / 2, mg8x = up(mgx, 8), svq = c.SV / 4;
  c.thr_bytes = k == 1 ? up64((size_t)mp2x * svq * 16) + (size_t)c.NT * svq * 64
              : k == 0 ? up64((size_t)mg8x * c.SV * 4) + (size_t)c.NT * c.SV * 16
                       : 0;
  c.thr_bytes = up64(c.thr_bytes);
  const size_t part_n = k == 1 ? (size_t)c.NCH * mp2x * 2 * c.H8 : k == 0 ? (size_t)c.NCH * mg8x * c.H8
                                                                          : (size_t)c.NCH * mgx * c.H8;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  uint16_t* zrow = nullptr;
  for (int pass = 0; pass < 2; pass++) {
    Bump b;
    b.base = pass ? g_ws.p : nullptr;
    zrow = b.take<uint16_t>((size_t)c.H8);
    c.part = b.take<float>(part_n);
    c.thr = b.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_ws.reserve(b.off);
  }
  std::memset(zrow, 0, sizeof(uint16_t) * c.H8);
  c.zrow = zrow;
  for (int64_t m0 = 0; m0 < c.M; m0 += MG) {
    c.m0 = m0;
    c.mg = std::min(MG, c.M - m0);
    c.MP2 = (c.mg + 1) / 2;
    c.MG8 = up(c.mg, 8);
    const Bwd& cc = c;
    if (k == 1) {
      par(c.NCH, c.nthr, [&](int64_t ch, int wk) noexcept { bwd_task1(cc, ch, cc.scratch(wk)); });
      reduce_pairs(cc, dxf, dxh);
    } else if (k == 0) {
      par(c.NCH, c.nthr, [&](int64_t ch, int wk) noexcept { bwd_task0(cc, ch, cc.scratch(wk)); });
      reduce_rows(cc, cc.MG8, dxf, dxh);
    } else {
      par(c.NCH * c.mg, c.nthr, [&](int64_t t, int) noexcept { bwd_task2(cc, t / cc.mg, t % cc.mg); });
      reduce_rows(cc, cc.mg, dxf, dxh);
    }
  }
  return dx;
}

int64_t head_info(Tensor x) {
  (void)x;
  int64_t r = 0;
#if HEAD_AARCH64
  r |= 1;
  const unsigned long h2 = getauxval(AT_HWCAP2);
  if (h2 & HWCAP2_BF16) r |= 2;
  if (h2 & HWCAP2_EBF16) r |= 4;
  uint64_t fpcr = 0;
  __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
  if (fpcr & (1ull << 13)) r |= 8;
  r |= (int64_t)(fpcr & 0x7fffffffull) << 32;
#endif
  r |= (int64_t)pick_kernel(-1) << 4;
  return r;
}

// bytes held by the workspace (after freeing it when release); the tensor only routes the call to the CPU kernel
int64_t head_workspace(Tensor x, bool release) {
  (void)x;
  std::lock_guard<std::mutex> lk(g_ws.mu);
  if (release) g_ws.release();
  return (int64_t)g_ws.cap;
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(nputrain, m) {
  m.def("head_fwd(Tensor x, Tensor w, int kernel=-1) -> Tensor");
  m.def("head_bwd(Tensor g, Tensor w, bool bf16_out=False, int kernel=-1) -> Tensor");
  m.def("head_info(Tensor x) -> int");
  m.def("head_workspace(Tensor x, bool release) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(nputrain, CPU, m) {
  m.impl("head_fwd", TORCH_BOX(&head_fwd));
  m.impl("head_bwd", TORCH_BOX(&head_bwd));
  m.impl("head_info", TORCH_BOX(&head_info));
  m.impl("head_workspace", TORCH_BOX(&head_workspace));
}
