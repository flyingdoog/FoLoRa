// gdn_op: Qwen3.5's Gated DeltaNet block interior as one fused CPU op with a hand-derived backward (C3,
// research/nputrain/cpu_ops/GDN_FUSED.md; a function-by-function port of cpu_ops/gdn_ref.py), on PyTorch's stable ABI
// (built into understudy_ops with understudy_ops.cpp; Python side and autograd node: cpu_ops/gdn_op.py).
//
// Ops (namespace nputrain):
//   gdn_fwd(qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, n_k_heads, n_v_heads, head_k_dim, head_v_dim, eps, ckpt,
//           save, h0?, conv_hist?, final_state, form, cols) -> (out, o_pre, ckpts, h_final)
//   gdn_bwd(dout, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, o_pre, ckpts, n_k_heads, n_v_heads, head_k_dim,
//           head_v_dim, eps, ckpt, replay_seg, h0?, conv_hist?, cols) -> (dqkv, dz, db, da)
//   gdn_replay_check(qkv, b, a, conv_w, A_log, dt_bias, ckpts, ..., ckpt, h0?, conv_hist?, cols) -> segment end states
//   gdn_workspace(x, release) -> bytes held by the persistent workspace and the free checkpoint blocks
// Inputs are the outputs of in_proj_qkv / in_proj_z / in_proj_b / in_proj_a ([B, T, *], contiguous, all of one io
// dtype: bf16 (fp32 inside), fp32 or fp64 (fp64 inside, for tests)); out feeds out_proj. Gradients only for the four
// inputs. Forward per token (GDN_FUSED.md 2): causal conv (kernel K, "--fast-conv" order) + SiLU (rounded to io: 1),
// q, k l2-normalized (q / sqrt(dk)), beta = sigmoid(b) (rounded: 2), g = -exp(A_log) softplus(a + dt_bias),
// alpha = exp(g); per v-head h (k-head h / (hv / hk)): S' = alpha S; p = S'^T k; delta = beta (v - p); S = S' + k
// delta^T; o = S^T q (S fp32, checkpointed every ckpt tokens when save); x = rnd(o) (3); gated RMSNorm m = rnd(x r)
// (4), wm = w m (rounded when w and io are bf16: 5), out = rnd(wm silu(z)) (6). The backward (GDN_FUSED.md 4) replays
// each checkpoint segment (replay_seg tokens at a time) with the forward's step and walks it backwards.
//
// Structure: three token-parallel passes and one task-parallel recurrence per op, on torch's thread pool
// (torch::stable::parallel_for starts get_num_threads() workers; each takes tasks from an atomic counter):
//   forward   F1 prep (conv, SiLU, l2norm, beta, g, alpha) | F2 recurrence, tasks (batch, v-head, column block) |
//             F3 gated norm
//   backward  B1 prep again + norm backward | B2 recurrence backward per task (dv; dq~, dk^, dg, dbeta as per-block
//             partial sums) | B3 partial sums added in a fixed order, l2norm / SiLU / conv backward (token blocks;
//             the K - 1 tokens of du right of a block are recomputed), db, da
// Every task writes its own outputs and partial sums are added in a fixed order, so results do not depend on the
// thread count or the schedule. Two recurrence paths:
//   fast      fp32 with 128 x 128 heads: the NEON kernels of gdn_kernels.h (the ones gdn_kbench.cpp timed on the
//             phones), tasks of 64 state columns; the forward in the recurrent form (form 0) or in the b-token block
//             form (form 4, 8, 16: GDN_FUSED.md 5.3; checkpoints then come from the block form, and the backward
//             replays from them with the recurrent step)
//   generic   any head shape, fp32 or fp64 (cols > 0 forces it, with that column-block width): scalar loops with the
//             fast kernels' operations per element (its forward is bit-identical to the fast recurrent forward)
// Intermediate buffers come from one persistent, grow-only workspace (GDN_FUSED.md 6); only what leaves the op is
// allocated as tensors, the checkpoints on blocks of a small pool (freed checkpoint tensors give their block back).
// All shape / dtype checks happen before any parallel region; workers only do arithmetic.
// exp for SiLU / sigmoid of the big arrays: Cephes expf in 4-lane vectors (~1 ulp; the same operations on NEON and on
// x86); the per-head scalars (softplus, exp(g), sigmoid(b)) in double, rounded once. Build with -ffp-contract=off.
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
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <sys/mman.h>

#include "gdn_kernels.h"

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

namespace {
using namespace gdnk;

// --------------------------------------------------------------------------------------- 4-lane helpers (op only)
#if defined(__aarch64__)
INLINE f4 neg4(f4 a) { return vnegq_f32(a); }
INLINE f4 div4(f4 a, f4 b) { return vdivq_f32(a, b); }
INLINE f4 vmin4(f4 a, f4 b) { return vminq_f32(a, b); }
INLINE f4 nan_keep(f4 x, f4 r) { return vbslq_f32(vceqq_f32(x, x), r, x); }  // x where x is NaN, else r
INLINE f4 exp2_split(f4 y, f4 n) {  // y 2^n as (y 2^n1) 2^n2, n1 = floor(n / 2): exact for n in [-150, 128]
  const int32x4_t ni = vcvtq_s32_f32(n), n1 = vshrq_n_s32(ni, 1), n2 = vsubq_s32(ni, n1);
  const f4 s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
  const f4 s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
  return vmulq_f32(vmulq_f32(y, s1), s2);
}
#else
INLINE f4 neg4(f4 a) { return -a; }
INLINE f4 div4(f4 a, f4 b) { return a / b; }
INLINE f4 vmin4(f4 a, f4 b) { f4 r; for (int i = 0; i < 4; i++) r[i] = a[i] < b[i] ? a[i] : b[i]; return r; }
INLINE f4 nan_keep(f4 x, f4 r) { f4 o; for (int i = 0; i < 4; i++) o[i] = x[i] == x[i] ? r[i] : x[i]; return o; }
INLINE f4 exp2_split(f4 y, f4 n) {
  f4 r;
  for (int i = 0; i < 4; i++) {
    const int32_t ni = (int32_t)n[i], n1 = ni >> 1, n2 = ni - n1;
    const uint32_t b1 = (uint32_t)(n1 + 127) << 23, b2 = (uint32_t)(n2 + 127) << 23;
    float s1, s2;
    std::memcpy(&s1, &b1, 4);
    std::memcpy(&s2, &b2, 4);
    r[i] = (y[i] * s1) * s2;
  }
  return r;
}
#endif

// exp(x) for every float x: vexp_np's Cephes polynomial (Cody-Waite reduction, explicit fma, ~1 ulp) on x clamped to
// [-104, 88.75], 2^n applied in two exact steps: one rounding down into the subnormal range, +inf above ln(FLT_MAX),
// 0 below -103.97, NaN stays NaN.
INLINE f4 vexpf(f4 x) {
  const f4 xc = vmin4(vmax4(x, dup(-104.f)), dup(88.75f));
  const f4 n = rndn(mul(xc, dup(1.44269504088896341f)));
  f4 r = fms4(xc, n, dup(0.693359375f));
  r = fms4(r, n, dup(-2.12194440e-4f));
  f4 p = dup(1.9875691500e-4f);
  p = fma4(dup(1.3981999507e-3f), p, r);
  p = fma4(dup(8.3334519073e-3f), p, r);
  p = fma4(dup(4.1665795894e-2f), p, r);
  p = fma4(dup(1.6666665459e-1f), p, r);
  p = fma4(dup(5.0000001201e-1f), p, r);
  const f4 y = add(fma4(r, p, mul(r, r)), dup(1.f));  // 1 + r + p r^2
  return nan_keep(x, exp2_split(y, n));
}

// ------------------------------------------------------------------------------------------------ elementwise
// silu(x) = x / (1 + exp(-x)) and sigmoid(x) = 1 / (1 + exp(-x)), torch's formulas; float arrays in 4-lane vectors
// (a partial last vector is zero padded, so every element takes the same operations), double arrays with std::exp.
template <class F>
static inline void vmap4(const float* x, float* y, int n, F f) {
  int i = 0;
  for (; i + 4 <= n; i += 4) st(y + i, f(ld(x + i)));
  if (i < n) {
    alignas(16) float t[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; i + j < n; j++) t[j] = x[i + j];
    st(t, f(ld(t)));
    for (int j = 0; i + j < n; j++) y[i + j] = t[j];
  }
}
static void silu_v(const float* x, float* y, int n) {
  vmap4(x, y, n, [](f4 v) { return div4(v, add(dup(1.f), vexpf(neg4(v)))); });
}
static void sigm_v(const float* x, float* y, int n) {
  vmap4(x, y, n, [](f4 v) { return div4(dup(1.f), add(dup(1.f), vexpf(neg4(v)))); });
}
static void silu_v(const double* x, double* y, int n) {
  for (int i = 0; i < n; i++) y[i] = x[i] / (1.0 + std::exp(-x[i]));
}
static void sigm_v(const double* x, double* y, int n) {
  for (int i = 0; i < n; i++) y[i] = 1.0 / (1.0 + std::exp(-x[i]));
}

// per-head scalars: in double, rounded once to A
template <class A> static inline A sigm_s(A x) { return (A)(1.0 / (1.0 + std::exp(-(double)x))); }
template <class A> static inline A exp_s(A x) { return (A)std::exp((double)x); }
template <class A> static inline A softplus_s(A x) {  // torch: threshold 20, linear above
  return x > (A)20 ? x : (A)std::log1p(std::exp((double)x));
}

// dot product with a fixed order: 4 x 4 lanes of fma for float (n a multiple of 16), else one sequential fma chain
static inline float dotv(const float* a, const float* b, int n) {
  if ((n & 15) == 0) {
    f4 s0 = zero(), s1 = zero(), s2 = zero(), s3 = zero();
    for (int i = 0; i < n; i += 16) {
      s0 = fma4(s0, ld(a + i), ld(b + i));
      s1 = fma4(s1, ld(a + i + 4), ld(b + i + 4));
      s2 = fma4(s2, ld(a + i + 8), ld(b + i + 8));
      s3 = fma4(s3, ld(a + i + 12), ld(b + i + 12));
    }
    return hsum(add(add(s0, s1), add(s2, s3)));
  }
  float s = 0.f;
  for (int i = 0; i < n; i++) s = std::fma(a[i], b[i], s);
  return s;
}
static inline double dotv(const double* a, const double* b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; i++) s = std::fma(a[i], b[i], s);
  return s;
}

// ------------------------------------------------------------------------------------------------ io dtypes
static inline uint16_t bf16_bits(float f) {  // round to nearest even (c10's round_to_nearest_even); NaN -> 0x7FC0
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static inline float bf16_val(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static inline float bf16_round(float f) { return bf16_val(bf16_bits(f)); }

template <class IO> struct Io;
template <> struct Io<uint16_t> {  // bf16 storage, fp32 inside
  static constexpr bool kRound = true;
  static float ld(const uint16_t* p) { return bf16_val(*p); }
  static void st(uint16_t* p, float v) { *p = bf16_bits(v); }
  static float rnd(float v) { return bf16_round(v); }
};
template <> struct Io<float> {
  static constexpr bool kRound = false;
  static float ld(const float* p) { return *p; }
  static void st(float* p, float v) { *p = v; }
  static float rnd(float v) { return v; }
};
template <> struct Io<double> {
  static constexpr bool kRound = false;
  static double ld(const double* p) { return *p; }
  static void st(double* p, double v) { *p = v; }
  static double rnd(double v) { return v; }
};
static inline float rnd_bf16_if(bool r, float v) { return r ? bf16_round(v) : v; }
static inline double rnd_bf16_if(bool, double v) { return v; }

// ------------------------------------------------------------------------------------------------ workspace
// One grow-only buffer for everything that does not leave the op (GDN_FUSED.md 6). Ops hold the lock for the whole
// call (layers run one after another; the lock only guards against misuse).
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
    STD_TORCH_CHECK(posix_memalign(&q, al, sz) == 0 && q, "gdn: cannot allocate a workspace of ", sz, " bytes");
#ifdef MADV_HUGEPAGE
    (void)madvise(q, sz, MADV_HUGEPAGE);  // a hint (transparent huge pages); ignored where unavailable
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
static Arena g_arena;

// The checkpoint tensor is the op's largest output (the fp32 state every C tokens: 2 MiB per C tokens and layer).
// Allocated fresh, malloc maps it anew and the kernel faults and zero-fills it on every call (it is above glibc's mmap
// threshold, at most 32 MiB). Its blocks come from this pool instead: a freed checkpoint tensor returns its block
// (from_blob's deleter, any thread) and the next forward takes the smallest free block that fits. At most kKeep free
// blocks are kept (more are alive at once only without per-layer checkpointing); the rest are freed. Never destroyed
// (deleters may run during interpreter exit).
struct CkPool {
  static constexpr size_t kKeep = 2;
  std::mutex mu;
  std::vector<std::pair<char*, size_t>> free_;  // (block, bytes), oldest first
  char* get(size_t need, size_t& cap) {
    {
      std::lock_guard<std::mutex> lk(mu);
      size_t best = free_.size();
      for (size_t i = 0; i < free_.size(); i++)
        if (free_[i].second >= need && (best == free_.size() || free_[i].second < free_[best].second)) best = i;
      if (best < free_.size()) {
        char* p = free_[best].first;
        cap = free_[best].second;
        free_.erase(free_.begin() + best);
        return p;
      }
    }
    const size_t al = (size_t)2 << 20;
    cap = (need + al - 1) / al * al;
    void* q = nullptr;
    STD_TORCH_CHECK(posix_memalign(&q, al, cap) == 0 && q, "gdn: cannot allocate ", cap, " bytes of checkpoints");
#ifdef MADV_HUGEPAGE
    (void)madvise(q, cap, MADV_HUGEPAGE);
#endif
    return static_cast<char*>(q);
  }
  void put(char* p, size_t cap) {
    std::vector<char*> drop;
    {
      std::lock_guard<std::mutex> lk(mu);
      free_.emplace_back(p, cap);
      while (free_.size() > kKeep) {
        drop.push_back(free_.front().first);
        free_.erase(free_.begin());
      }
    }
    for (char* d : drop) std::free(d);
  }
  size_t held() {
    std::lock_guard<std::mutex> lk(mu);
    size_t n = 0;
    for (auto& b : free_) n += b.second;
    return n;
  }
};
static CkPool* ckpool() {
  static CkPool* p = new CkPool;
  return p;
}

// a contiguous CPU tensor of the given sizes on a pool block
static Tensor pooled_tensor(const std::vector<int64_t>& sz, ScalarType dt, size_t elem) {
  std::vector<int64_t> strides(sz.size(), 1);
  size_t n = 1;
  for (size_t i = sz.size(); i-- > 0;) {
    strides[i] = (int64_t)n;
    n *= (size_t)sz[i];
  }
  size_t cap = 0;
  char* p = ckpool()->get(std::max<size_t>(n * elem, 64), cap);
  return torch::stable::from_blob(p, sz, strides, torch::stable::Device(torch::stable::DeviceType::CPU), dt,
                                  [cap](void* q) { ckpool()->put(static_cast<char*>(q), cap); });
}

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

// Runs f(task, worker) for task in [0, ntasks) on min(nthr, ntasks) workers of torch's pool; worker ids are the
// begin indices of parallel_for over [0, workers) with grain 1 (one index per worker; 0 when the pool runs inline).
template <class F>
static void par(int64_t ntasks, int nthr, const F& f) {
  if (ntasks <= 0) return;
  std::atomic<int64_t> next{0};
  const int64_t nw = std::max<int64_t>(1, std::min<int64_t>(nthr, ntasks));
  auto body = [&](int64_t b, int64_t) {
    for (int64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < ntasks;) f(k, (int)b);
  };
  torch::stable::parallel_for(0, nw, 1, body);
}

// ------------------------------------------------------------------------------------------------ context
template <class A, class IO>
struct Ctx {
  // shapes and options
  int B = 0, T = 0, hk = 0, hv = 0, dk = 0, dv = 0, rep = 1, K = 0, cd = 0, kd = 0, vd = 0;
  int C = 16, Cr = 16, nseg = 0, Tp = 0;
  bool fast = false;
  int Wc = 0, NBc = 0;  // column-block width and blocks per head
  int form = 0;          // 0 recurrent; 4, 8, 16 block form (fast forward only)
  int TB = 16;           // token block of the token-parallel passes
  int nthr = 1;
  A eps = 0, l2eps = 0, qscale = 0;
  bool rnd_wm = false;   // wm = w m rounded to bf16 (w and io both bf16)
  // inputs
  const IO *qkv = nullptr, *z = nullptr, *b = nullptr, *a = nullptr, *hist = nullptr;
  const A* h0 = nullptr;
  // parameters (workspace, as A)
  A *wT = nullptr, *Aneg = nullptr, *dtb = nullptr, *nw = nullptr;  // wT [K][cd]; Aneg = -exp(A_log)
  // prep results (workspace): q~, k^ [B][T][hk][dk]; v [B][T][hv][dv]; beta, alpha, g [B][T][hv]
  A *qs = nullptr, *ks = nullptr, *vv = nullptr, *beta = nullptr, *alpha = nullptr, *g = nullptr;
  // forward
  A* o = nullptr;  // core output [B][T][hv][dv] (workspace)
  IO *out = nullptr, *o_pre = nullptr;
  A *ck = nullptr, *hfin = nullptr;  // checkpoints [B][nseg][hv][dk][dv] (state before tokens 0, C, ...), final state
  // backward
  const IO *dout = nullptr, *o_pre_in = nullptr;
  const A* ck_in = nullptr;
  A *dO = nullptr, *dv_ = nullptr;     // gradient at o; dv [B][T][hv][dv]
  A *dqp = nullptr, *dkp = nullptr;    // partial dq~, dk^ [B][T][hv][NBc][dk]
  A *dgp = nullptr, *dbp = nullptr;    // partial dg, dbeta [B][hv][NBc][Tp]
  IO *dqkv = nullptr, *dz = nullptr, *db = nullptr, *da = nullptr;
  // per-worker scratch
  char* thr = nullptr;
  size_t thr_bytes = 0;

  A* scratch(int w) const { return reinterpret_cast<A*>(thr + (size_t)w * thr_bytes); }
  size_t bt(int bb, int t) const { return (size_t)bb * T + t; }
  const IO* xrow(int bb, int t) const {  // conv input row of token t (t < 0: history or zeros)
    if (t >= 0) return qkv + bt(bb, t) * cd;
    if (hist) return hist + ((size_t)bb * (K - 1) + (K - 1 + t)) * cd;
    return nullptr;
  }
  size_t ckoff(int bb, int s, int h) const { return (((size_t)bb * nseg + s) * hv + h) * (size_t)dk * dv; }
  size_t hoff(int bb, int h) const { return ((size_t)bb * hv + h) * (size_t)dk * dv; }
};

// ------------------------------------------------------------------------------------------------ prep (F1, B1)
// conv + SiLU of token t: u (pre-activation, all cd channels) and y = rnd(silu(u)). The conv is the trainer's
// --fast-conv: products added in kernel order (i = 0 multiplies the oldest input); absent inputs (t < 0 without
// history) contribute nothing (the reference's zero products, up to the sign of a zero).
template <class A, class IO>
static void conv_silu(const Ctx<A, IO>& c, int bb, int t, A* u, A* y) {
  const int cd = c.cd, K = c.K;
  for (int ch = 0; ch < cd; ch++) u[ch] = 0;
  for (int i = 0; i < K; i++) {
    const IO* xr = c.xrow(bb, t - (K - 1) + i);
    if (!xr) continue;
    const A* w = c.wT + (size_t)i * cd;
    for (int ch = 0; ch < cd; ch++) u[ch] = u[ch] + Io<IO>::ld(xr + ch) * w[ch];
  }
  silu_v(u, y, cd);
  if (Io<IO>::kRound)
    for (int ch = 0; ch < cd; ch++) y[ch] = Io<IO>::rnd(y[ch]);
}

template <class A>
static inline A l2r(const A* x, int n, A eps) { return (A)1 / std::sqrt(dotv(x, x, n) + eps); }

// q~ = l2norm(q) / sqrt(dk), k^ = l2norm(k), v, beta, g, alpha of token t from its y
template <class A, class IO>
static void prep_store(const Ctx<A, IO>& c, int bb, int t, const A* y) {
  const size_t r = c.bt(bb, t);
  const int dk = c.dk;
  for (int j = 0; j < c.hk; j++) {
    const A* q = y + (size_t)j * dk;
    const A* k = y + c.kd + (size_t)j * dk;
    A* qd = c.qs + (r * c.hk + j) * dk;
    A* kd = c.ks + (r * c.hk + j) * dk;
    const A rq = l2r(q, dk, c.l2eps), rk = l2r(k, dk, c.l2eps);
    for (int i = 0; i < dk; i++) qd[i] = (q[i] * rq) * c.qscale;
    for (int i = 0; i < dk; i++) kd[i] = k[i] * rk;
  }
  std::memcpy(c.vv + r * c.vd, y + 2 * (size_t)c.kd, (size_t)c.vd * sizeof(A));
  for (int h = 0; h < c.hv; h++) {
    const size_t i = r * c.hv + h;
    c.beta[i] = Io<IO>::rnd(sigm_s<A>(Io<IO>::ld(c.b + i)));  // b.sigmoid() in the io dtype
    const A sp = Io<IO>::ld(c.a + i) + c.dtb[h];
    const A g = c.Aneg[h] * softplus_s<A>(sp);
    c.g[i] = g;
    c.alpha[i] = exp_s<A>(g);
  }
}

// ------------------------------------------------------------------------------------------------ norm (F3, B1)
// Qwen3_5RMSNormGated on the core output of token t, all v-heads. tmp: 3 dv.
template <class A, class IO>
static void norm_fwd_tok(const Ctx<A, IO>& c, int bb, int t, A* tmp) {
  const int dv = c.dv;
  A* x = tmp;
  A* zz = tmp + dv;
  A* sz = tmp + 2 * (size_t)dv;
  for (int h = 0; h < c.hv; h++) {
    const size_t row = (c.bt(bb, t) * c.hv + h) * dv;
    const A* o = c.o + row;
    for (int j = 0; j < dv; j++) x[j] = Io<IO>::rnd(o[j]);  // (3) core_attn_out.to(bf16)
    if (c.o_pre)
      for (int j = 0; j < dv; j++) Io<IO>::st(c.o_pre + row + j, x[j]);
    const A r = (A)1 / std::sqrt(dotv(x, x, dv) / (A)dv + c.eps);
    for (int j = 0; j < dv; j++) zz[j] = Io<IO>::ld(c.z + row + j);
    silu_v(zz, sz, dv);
    for (int j = 0; j < dv; j++) {
      const A m = Io<IO>::rnd(x[j] * r);              // (4)
      const A wm = rnd_bf16_if(c.rnd_wm, c.nw[j] * m);  // (5)
      Io<IO>::st(c.out + row + j, wm * sz[j]);        // (6)
    }
  }
}

// backward of the gated norm of token t: dO (gradient at the core output, not rounded) and dz. tmp: 6 dv.
template <class A, class IO>
static void norm_bwd_tok(const Ctx<A, IO>& c, int bb, int t, A* tmp) {
  const int dv = c.dv;
  A* x = tmp;
  A* zz = tmp + dv;
  A* sg = tmp + 2 * (size_t)dv;
  A* sz = tmp + 3 * (size_t)dv;
  A* dm = tmp + 4 * (size_t)dv;
  for (int h = 0; h < c.hv; h++) {
    const size_t row = (c.bt(bb, t) * c.hv + h) * dv;
    for (int j = 0; j < dv; j++) x[j] = Io<IO>::ld(c.o_pre_in + row + j);
    const A r = (A)1 / std::sqrt(dotv(x, x, dv) / (A)dv + c.eps);
    for (int j = 0; j < dv; j++) zz[j] = Io<IO>::ld(c.z + row + j);
    sigm_v(zz, sg, dv);
    silu_v(zz, sz, dv);
    for (int j = 0; j < dv; j++) {
      const A m = Io<IO>::rnd(x[j] * r);
      const A wm = rnd_bf16_if(c.rnd_wm, c.nw[j] * m);
      const A d = Io<IO>::ld(c.dout + row + j);
      Io<IO>::st(c.dz + row + j, (d * wm) * (sg[j] * ((A)1 + zz[j] * ((A)1 - sg[j]))));
      dm[j] = (d * sz[j]) * c.nw[j];  // gradient at m: dout silu(z) w
    }
    const A mean = dotv(dm, x, dv) / (A)dv, r3 = r * r * r;
    A* dO = c.dO + row;
    for (int j = 0; j < dv; j++) dO[j] = r * dm[j] - (r3 * x[j]) * mean;
  }
}

// ------------------------------------------------------------------------------------------------ recurrence
// Fast path: tasks (batch, v-head, 64-column block), gdn_kernels.h's step functions.
template <class IO>
static void fwd_task_fast(const Ctx<float, IO>& c, int bb, int h, int jb, float* S) {
  const int hq = h / c.rep;
  if (c.h0) load_block(S, c.h0 + c.hoff(bb, h) + jb * W);
  else std::memset(S, 0, SBLK * sizeof(float));
  for (int t = 0; t < c.T; t++) {
    if (c.ck && t % c.C == 0) store_block(c.ck + c.ckoff(bb, t / c.C, h) + jb * W, S);
    const size_t r = c.bt(bb, t), rh = r * c.hv + h;
    step_fwd<M_OUT>(S, c.ks + (r * c.hk + hq) * DK, c.qs + (r * c.hk + hq) * DK, c.vv + rh * DV + jb * W, c.beta[rh],
                    c.alpha[rh], c.o + rh * DV + jb * W, nullptr, nullptr, nullptr);
  }
  if (c.hfin) store_block(c.hfin + c.hoff(bb, h) + jb * W, S);
}

template <class IO>
struct OpRows {  // token t + r of task (bb, h, jb), for blk_core
  const Ctx<float, IO>& c;
  size_t r0;  // row of token t
  int h, hq, jb;
  const float* K(int r) const { return c.ks + ((r0 + r) * c.hk + hq) * DK; }
  const float* Q(int r) const { return c.qs + ((r0 + r) * c.hk + hq) * DK; }
  const float* V(int r) const { return c.vv + ((r0 + r) * c.hv + h) * DV + jb * W; }
  float* O(int r) const { return c.o + ((r0 + r) * c.hv + h) * DV + jb * W; }
  float Lg(int r) const { return c.g[(r0 + r) * c.hv + h]; }
  float B(int r) const { return c.beta[(r0 + r) * c.hv + h]; }
};

constexpr size_t BLK_SCRATCH = (size_t)DK * 32 + (size_t)DK * 16 + (size_t)32 * W + (size_t)16 * W;  // Mt, KWt, R, Dl

template <int BS, class IO>
static void blk_task_fast(const Ctx<float, IO>& c, int bb, int h, int jb, float* scr) {
  float* S = scr;
  float* Mt = S + SBLK;
  float* KWt = Mt + (size_t)DK * 32;
  float* R = KWt + (size_t)DK * 16;
  float* Dl = R + (size_t)32 * W;
  if (c.h0) load_block(S, c.h0 + c.hoff(bb, h) + jb * W);
  else std::memset(S, 0, SBLK * sizeof(float));
  int64_t tm = 0;
  int t = 0;
  while (t < c.T) {
    if (c.ck && t % c.C == 0) store_block(c.ck + c.ckoff(bb, t / c.C, h) + jb * W, S);
    const int n = std::min(std::min(BS, c.T - t), c.C - t % c.C);  // blocks never cross a checkpoint
    blk_core<BS>(S, OpRows<IO>{c, c.bt(bb, t), h, h / c.rep, jb}, n, Mt, KWt, R, Dl, tm);
    t += n;
  }
  if (c.hfin) store_block(c.hfin + c.hoff(bb, h) + jb * W, S);
}

// Backward of task (bb, h, jb): segments last first; Cr < C regenerates the replay segments' start states first; each
// replay segment is replayed from its start state with M_KEEP (S'_t, p_t, delta_t into the worker's segment buffer)
// and walked backwards with step_bwd. scr: S, dS, sp [Cr][SBLK], p, d [Cr][W], sub [C / Cr][SBLK].
template <class IO>
static void bwd_task_fast(const Ctx<float, IO>& c, int bb, int h, int jb, float* scr) {
  const int T = c.T, C = c.C, Cr = c.Cr, hq = h / c.rep;
  float* S = scr;
  float* dS = S + SBLK;
  float* sp = dS + SBLK;
  float* pp = sp + (size_t)Cr * SBLK;
  float* dd = pp + (size_t)Cr * W;
  float* sub = dd + (size_t)Cr * W;
  std::memset(dS, 0, SBLK * sizeof(float));
  float* const dgp = c.dgp + (((size_t)bb * c.hv + h) * c.NBc + jb) * c.Tp;
  float* const dbp = c.dbp + (((size_t)bb * c.hv + h) * c.NBc + jb) * c.Tp;
  auto K_ = [&](int t) { return c.ks + (c.bt(bb, t) * c.hk + hq) * DK; };
  auto Q_ = [&](int t) { return c.qs + (c.bt(bb, t) * c.hk + hq) * DK; };
  auto rh = [&](int t) { return c.bt(bb, t) * c.hv + h; };
  for (int s = c.nseg - 1; s >= 0; s--) {
    const int t0 = s * C, t1 = std::min(T, t0 + C);
    const int nsub = (t1 - t0 + Cr - 1) / Cr;
    const float* cks = c.ck_in + c.ckoff(bb, s, h) + jb * W;
    if (nsub > 1) {
      load_block(sub, cks);
      for (int m = 1; m < nsub; m++) {
        float* sm = sub + (size_t)m * SBLK;
        std::memcpy(sm, sm - SBLK, SBLK * sizeof(float));
        for (int t = t0 + (m - 1) * Cr; t < t0 + m * Cr; t++)
          step_fwd<M_STATE>(sm, K_(t), Q_(t), c.vv + rh(t) * DV + jb * W, c.beta[rh(t)], c.alpha[rh(t)], nullptr,
                            nullptr, nullptr, nullptr);
      }
    }
    for (int m = nsub - 1; m >= 0; m--) {
      const int r0 = t0 + m * Cr, r1 = std::min(t1, r0 + Cr);
      if (nsub > 1) std::memcpy(S, sub + (size_t)m * SBLK, SBLK * sizeof(float));
      else load_block(S, cks);
      for (int t = r0; t < r1; t++)
        step_fwd<M_KEEP>(S, K_(t), Q_(t), c.vv + rh(t) * DV + jb * W, c.beta[rh(t)], c.alpha[rh(t)], nullptr,
                         sp + (size_t)(t - r0) * SBLK, pp + (size_t)(t - r0) * W, dd + (size_t)(t - r0) * W);
      for (int t = r1 - 1; t >= r0; t--) {
        const size_t i = rh(t), ib = i * c.NBc + jb;
        step_bwd(dS, sp + (size_t)(t - r0) * SBLK, pp + (size_t)(t - r0) * W, dd + (size_t)(t - r0) * W, K_(t), Q_(t),
                 c.vv + i * DV + jb * W, c.dO + i * DV + jb * W, c.beta[i], c.alpha[i], c.dv_ + i * DV + jb * W,
                 c.dqp + ib * DK, c.dkp + ib * DK, dgp + t, dbp + t);
      }
    }
  }
}

// Generic path: the same tasks over column blocks of width wj <= Wc, scalar loops, any head shape, A = float or
// double. The forward step does the fast kernel's operations per element (fma(alpha S, k, p) over increasing rows;
// S = fma(k, delta, alpha S); o = fma(S, q, o)).
enum { G_OUT = 0, G_KEEP = 1, G_STATE = 2 };
template <class A, int MODE>
static inline void gstep(A* S, const A* k, const A* q, const A* v, A beta, A alpha, A* o, A* spk, A* pk, A* dk_,
                         int dk, int wj, A* p, A* d) {
  for (int j = 0; j < wj; j++) p[j] = 0;
  for (int i = 0; i < dk; i++) {
    const A* r = S + (size_t)i * wj;
    for (int j = 0; j < wj; j++) p[j] = std::fma(r[j] * alpha, k[i], p[j]);
  }
  for (int j = 0; j < wj; j++) d[j] = (v[j] - p[j]) * beta;
  if (MODE == G_KEEP) {
    std::memcpy(pk, p, wj * sizeof(A));
    std::memcpy(dk_, d, wj * sizeof(A));
  }
  if (MODE == G_OUT)
    for (int j = 0; j < wj; j++) o[j] = 0;
  for (int i = 0; i < dk; i++) {
    A* r = S + (size_t)i * wj;
    for (int j = 0; j < wj; j++) {
      const A s = r[j] * alpha;
      if (MODE == G_KEEP) spk[(size_t)i * wj + j] = s;
      r[j] = std::fma(k[i], d[j], s);
      if (MODE == G_OUT) o[j] = std::fma(r[j], q[i], o[j]);
    }
  }
}

// reverse step (GDN_FUSED.md 4.2) on a column block; u: wj scratch
template <class A>
static inline void gstep_bwd(A* dS, const A* sp, const A* p, const A* d, const A* k, const A* q, const A* v,
                             const A* w, A beta, A alpha, A* dv, A* dq, A* dkk, A* dg, A* dbeta, int dk, int wj, A* u) {
  A qk = 0;
  for (int i = 0; i < dk; i++) qk = std::fma(q[i], k[i], qk);
  for (int j = 0; j < wj; j++) u[j] = 0;
  for (int i = 0; i < dk; i++) {
    const A* r = dS + (size_t)i * wj;
    for (int j = 0; j < wj; j++) u[j] = std::fma(r[j], k[i], u[j]);  // dS^T k
  }
  A dbe = 0, up = 0, dw = 0;
  for (int j = 0; j < wj; j++) {
    u[j] = std::fma(w[j], qk, u[j]);  // + (q.k) w: d delta
    dv[j] = u[j] * beta;
    dbe = std::fma(u[j], v[j] - p[j], dbe);
    up = std::fma(u[j], p[j], up);
    dw = std::fma(d[j], w[j], dw);
  }
  A g1 = 0, g2 = 0;
  for (int i = 0; i < dk; i++) {
    A* r = dS + (size_t)i * wj;
    const A* s = sp + (size_t)i * wj;
    const A bk = beta * k[i];
    A spw = 0, spu = 0, dsd = 0;
    for (int j = 0; j < wj; j++) {
      spw = std::fma(s[j], w[j], spw);
      spu = std::fma(s[j], u[j], spu);
      dsd = std::fma(r[j], d[j], dsd);
      g1 = std::fma(r[j], s[j], g1);
      r[j] = std::fma(-u[j], bk, std::fma(w[j], q[i], r[j])) * alpha;  // alpha (dS + q w^T - beta k u^T)
    }
    dq[i] = std::fma(k[i], dw, spw);                       // S' w + k (delta . w)
    dkk[i] = std::fma(-spu, beta, std::fma(q[i], dw, dsd));  // dS delta + q (w . delta) - beta S' u
    g2 = std::fma(q[i], spw, g2);
  }
  *dg = (g1 + g2) - beta * up;  // <dS, S'> + q . S'w - beta u . p
  *dbeta = dbe;
}

template <class A, class IO>
static inline void blk_load(const Ctx<A, IO>& c, A* S, const A* src, int j0, int wj) {  // src: head layout [dk][dv]
  for (int i = 0; i < c.dk; i++) std::memcpy(S + (size_t)i * wj, src + (size_t)i * c.dv + j0, wj * sizeof(A));
}
template <class A, class IO>
static inline void blk_store(const Ctx<A, IO>& c, A* dst, const A* S, int j0, int wj) {
  for (int i = 0; i < c.dk; i++) std::memcpy(dst + (size_t)i * c.dv + j0, S + (size_t)i * wj, wj * sizeof(A));
}

template <class A, class IO>
static void fwd_task_gen(const Ctx<A, IO>& c, int bb, int h, int jb, A* scr) {
  const int dk = c.dk, j0 = jb * c.Wc, wj = std::min(c.Wc, c.dv - j0), hq = h / c.rep;
  A* S = scr;
  A* p = S + (size_t)dk * wj;
  A* d = p + wj;
  if (c.h0) blk_load(c, S, c.h0 + c.hoff(bb, h), j0, wj);
  else std::memset(S, 0, (size_t)dk * wj * sizeof(A));
  for (int t = 0; t < c.T; t++) {
    if (c.ck && t % c.C == 0) blk_store(c, c.ck + c.ckoff(bb, t / c.C, h), S, j0, wj);
    const size_t r = c.bt(bb, t), rh = r * c.hv + h;
    gstep<A, G_OUT>(S, c.ks + (r * c.hk + hq) * dk, c.qs + (r * c.hk + hq) * dk, c.vv + rh * c.dv + j0, c.beta[rh],
                    c.alpha[rh], c.o + rh * c.dv + j0, nullptr, nullptr, nullptr, dk, wj, p, d);
  }
  if (c.hfin) blk_store(c, c.hfin + c.hoff(bb, h), S, j0, wj);
}

template <class A, class IO>
static void bwd_task_gen(const Ctx<A, IO>& c, int bb, int h, int jb, A* scr) {
  const int T = c.T, C = c.C, Cr = c.Cr, dk = c.dk, j0 = jb * c.Wc, wj = std::min(c.Wc, c.dv - j0), hq = h / c.rep;
  const size_t sb = (size_t)dk * wj;
  A* S = scr;
  A* dS = S + sb;
  A* sp = dS + sb;
  A* pp = sp + (size_t)Cr * sb;
  A* dd = pp + (size_t)Cr * wj;
  A* p = dd + (size_t)Cr * wj;
  A* d = p + wj;
  A* u = d + wj;
  A* sub = u + wj;
  std::memset(dS, 0, sb * sizeof(A));
  A* const dgp = c.dgp + (((size_t)bb * c.hv + h) * c.NBc + jb) * c.Tp;
  A* const dbp = c.dbp + (((size_t)bb * c.hv + h) * c.NBc + jb) * c.Tp;
  auto K_ = [&](int t) { return c.ks + (c.bt(bb, t) * c.hk + hq) * dk; };
  auto Q_ = [&](int t) { return c.qs + (c.bt(bb, t) * c.hk + hq) * dk; };
  auto rh = [&](int t) { return c.bt(bb, t) * c.hv + h; };
  for (int s = c.nseg - 1; s >= 0; s--) {
    const int t0 = s * C, t1 = std::min(T, t0 + C);
    const int nsub = (t1 - t0 + Cr - 1) / Cr;
    const A* cks = c.ck_in + c.ckoff(bb, s, h);
    if (nsub > 1) {
      blk_load(c, sub, cks, j0, wj);
      for (int m = 1; m < nsub; m++) {
        A* sm = sub + (size_t)m * sb;
        std::memcpy(sm, sm - sb, sb * sizeof(A));
        for (int t = t0 + (m - 1) * Cr; t < t0 + m * Cr; t++)
          gstep<A, G_STATE>(sm, K_(t), Q_(t), c.vv + rh(t) * c.dv + j0, c.beta[rh(t)], c.alpha[rh(t)], nullptr,
                            nullptr, nullptr, nullptr, dk, wj, p, d);
      }
    }
    for (int m = nsub - 1; m >= 0; m--) {
      const int r0 = t0 + m * Cr, r1 = std::min(t1, r0 + Cr);
      if (nsub > 1) std::memcpy(S, sub + (size_t)m * sb, sb * sizeof(A));
      else blk_load(c, S, cks, j0, wj);
      for (int t = r0; t < r1; t++)
        gstep<A, G_KEEP>(S, K_(t), Q_(t), c.vv + rh(t) * c.dv + j0, c.beta[rh(t)], c.alpha[rh(t)], nullptr,
                         sp + (size_t)(t - r0) * sb, pp + (size_t)(t - r0) * wj, dd + (size_t)(t - r0) * wj, dk, wj, p,
                         d);
      for (int t = r1 - 1; t >= r0; t--) {
        const size_t i = rh(t), ib = i * c.NBc + jb;
        gstep_bwd(dS, sp + (size_t)(t - r0) * sb, pp + (size_t)(t - r0) * wj, dd + (size_t)(t - r0) * wj, K_(t), Q_(t),
                  c.vv + i * c.dv + j0, c.dO + i * c.dv + j0, c.beta[i], c.alpha[i], c.dv_ + i * c.dv + j0,
                  c.dqp + ib * dk, c.dkp + ib * dk, dgp + t, dbp + t, dk, wj, u);
      }
    }
  }
}

// gdn_replay_check's task: from every checkpoint, the backward's replay (M_KEEP / G_KEEP) over one segment; the end
// state goes to out [B][nseg][hv][dk][dv]
template <class A, class IO>
static void replay_task(const Ctx<A, IO>& c, int bb, int h, int jb, A* scr, A* outp) {
  const int hq = h / c.rep;
  for (int s = 0; s < c.nseg; s++) {
    const int t0 = s * c.C, t1 = std::min(c.T, t0 + c.C);
    if constexpr (std::is_same<A, float>::value) {
      if (c.fast) {
        float* S = scr;
        float* sp = S + SBLK;
        float* pp = sp + (size_t)c.C * SBLK;
        float* dd = pp + (size_t)c.C * W;
        load_block(S, c.ck_in + c.ckoff(bb, s, h) + jb * W);
        for (int t = t0; t < t1; t++) {
          const size_t r = c.bt(bb, t), rh = r * c.hv + h;
          step_fwd<M_KEEP>(S, c.ks + (r * c.hk + hq) * DK, c.qs + (r * c.hk + hq) * DK, c.vv + rh * DV + jb * W,
                           c.beta[rh], c.alpha[rh], nullptr, sp + (size_t)(t - t0) * SBLK, pp + (size_t)(t - t0) * W,
                           dd + (size_t)(t - t0) * W);
        }
        store_block(outp + c.ckoff(bb, s, h) + jb * W, S);
        continue;
      }
    }
    const int dk = c.dk, j0 = jb * c.Wc, wj = std::min(c.Wc, c.dv - j0);
    const size_t sb = (size_t)dk * wj;
    A* S = scr;
    A* sp = S + sb;
    A* pp = sp + (size_t)c.C * sb;
    A* dd = pp + (size_t)c.C * wj;
    A* p = dd + (size_t)c.C * wj;
    A* d = p + wj;
    blk_load(c, S, c.ck_in + c.ckoff(bb, s, h), j0, wj);
    for (int t = t0; t < t1; t++) {
      const size_t r = c.bt(bb, t), rh = r * c.hv + h;
      gstep<A, G_KEEP>(S, c.ks + (r * c.hk + hq) * dk, c.qs + (r * c.hk + hq) * dk, c.vv + rh * c.dv + j0, c.beta[rh],
                       c.alpha[rh], nullptr, sp + (size_t)(t - t0) * sb, pp + (size_t)(t - t0) * wj,
                       dd + (size_t)(t - t0) * wj, dk, wj, p, d);
    }
    blk_store(c, outp + c.ckoff(bb, s, h), S, j0, wj);
  }
}

// ------------------------------------------------------------------------------------------------ prep backward (B3)
// Token block [t0, t1) of batch bb: du for tokens t0 .. min(T, t1 + K - 1) - 1 (the K - 1 right of the block are
// recomputed: the conv backward of token t reads du of t .. t + K - 1), then dqkv = rnd(conv^T du), db, da.
// scr: du [(TB + K - 1)][cd], u [cd], y [cd], acc [cd], tq [dk].
template <class A, class IO>
static void prep_bwd_blk(const Ctx<A, IO>& c, int bb, int t0, int t1, A* scr) {
  const int K = c.K, cd = c.cd, dk = c.dk, kd = c.kd, T = c.T;
  const int te = std::min(T, t1 + K - 1);
  A* du = scr;
  A* u = du + (size_t)(c.TB + K - 1) * cd;
  A* y = u + cd;
  A* acc = y + cd;
  A* tq = acc + cd;
  for (int t = t0; t < te; t++) {
    A* d = du + (size_t)(t - t0) * cd;
    conv_silu(c, bb, t, u, y);
    const size_t r = c.bt(bb, t);
    for (int part = 0; part < 2; part++) {  // q, then k
      const A* P = part ? c.dkp : c.dqp;
      for (int j = 0; j < c.hk; j++) {
        // the partial sums of k-head j: column blocks of each v-head in block order, then the v-heads in order
        for (int rr = 0; rr < c.rep; rr++) {
          const A* ph = P + ((r * c.hv + (size_t)j * c.rep + rr) * c.NBc) * dk;
          for (int i = 0; i < dk; i++) {
            A s = ph[i];
            for (int jb = 1; jb < c.NBc; jb++) s = s + ph[(size_t)jb * dk + i];
            tq[i] = rr ? tq[i] + s : s;
          }
        }
        if (!part)
          for (int i = 0; i < dk; i++) tq[i] = tq[i] * c.qscale;
        const A* x = y + (size_t)part * kd + (size_t)j * dk;  // q or k (rounded y)
        const A rx = l2r(x, dk, c.l2eps);
        const A sx = dotv(x, tq, dk), r3 = rx * rx * rx;
        A* dst = d + (size_t)part * kd + (size_t)j * dk;
        for (int i = 0; i < dk; i++) dst[i] = rx * tq[i] - (r3 * sx) * x[i];  // l2norm backward
      }
    }
    std::memcpy(d + 2 * (size_t)kd, c.dv_ + r * c.vd, (size_t)c.vd * sizeof(A));
    sigm_v(u, y, cd);  // y <- sigmoid(u)
    for (int ch = 0; ch < cd; ch++) d[ch] = d[ch] * (y[ch] * ((A)1 + u[ch] * ((A)1 - y[ch])));  // dy silu'(u)
  }
  for (int t = t0; t < t1; t++) {
    const size_t r = c.bt(bb, t);
    for (int ch = 0; ch < cd; ch++) acc[ch] = 0;
    for (int i = 0; i < K; i++) {  // dx[t] = sum_i w_i du[t + K - 1 - i], i increasing (the reference's += order)
      const int tt = t + K - 1 - i;
      if (tt >= T) continue;
      const A* dr = du + (size_t)(tt - t0) * cd;
      const A* w = c.wT + (size_t)i * cd;
      for (int ch = 0; ch < cd; ch++) acc[ch] = acc[ch] + dr[ch] * w[ch];
    }
    IO* dst = c.dqkv + r * cd;
    for (int ch = 0; ch < cd; ch++) Io<IO>::st(dst + ch, acc[ch]);
    for (int h = 0; h < c.hv; h++) {
      const size_t i = r * c.hv + h, pb = ((size_t)bb * c.hv + h) * c.NBc * c.Tp + t;
      A dbe = c.dbp[pb], dg = c.dgp[pb];
      for (int jb = 1; jb < c.NBc; jb++) {
        dbe = dbe + c.dbp[pb + (size_t)jb * c.Tp];
        dg = dg + c.dgp[pb + (size_t)jb * c.Tp];
      }
      const A be = Io<IO>::rnd(sigm_s<A>(Io<IO>::ld(c.b + i)));
      Io<IO>::st(c.db + i, (dbe * be) * ((A)1 - be));  // straight through the rounding of beta; 0 where beta = 1
      const A sp = Io<IO>::ld(c.a + i) + c.dtb[h];
      const A dsp = sp > (A)20 ? (A)1 : sigm_s<A>(sp);
      Io<IO>::st(c.da + i, (dg * c.Aneg[h]) * dsp);
    }
  }
}

// ------------------------------------------------------------------------------------------------ op plumbing
static bool is_float_type(ScalarType t) {
  return t == ScalarType::BFloat16 || t == ScalarType::Float || t == ScalarType::Double;
}
static const char* dtname(ScalarType t) {
  return t == ScalarType::BFloat16 ? "bfloat16" : t == ScalarType::Float ? "float32" : t == ScalarType::Double ? "float64" : "other";
}
static void check_t(const Tensor& t, const char* name, std::vector<int64_t> shape) {
  STD_TORCH_CHECK(t.is_cpu(), "gdn: ", name, " must be a CPU tensor");
  STD_TORCH_CHECK(t.dim() == (int64_t)shape.size(), "gdn: ", name, " must have ", shape.size(), " dims, has ", t.dim());
  for (size_t i = 0; i < shape.size(); i++)
    STD_TORCH_CHECK(t.size((int64_t)i) == shape[i], "gdn: ", name, " has size ", t.size((int64_t)i), " in dim ", i,
                    ", expected ", shape[i]);
  STD_TORCH_CHECK(t.is_contiguous(), "gdn: ", name, " must be contiguous");
}

template <class A>
static void load_param(const Tensor& t, A* dst, size_t n) {
  const ScalarType st_ = t.scalar_type();
  const void* p = t.const_data_ptr();
  if (st_ == ScalarType::BFloat16)
    for (size_t i = 0; i < n; i++) dst[i] = (A)bf16_val(static_cast<const uint16_t*>(p)[i]);
  else if (st_ == ScalarType::Float)
    for (size_t i = 0; i < n; i++) dst[i] = (A)static_cast<const float*>(p)[i];
  else
    for (size_t i = 0; i < n; i++) dst[i] = (A)static_cast<const double*>(p)[i];
}

static Tensor new_tensor(std::vector<int64_t> sz, ScalarType dt) { return torch::stable::empty(sz, dt); }

struct Shape {  // checked shapes of one call
  int64_t B, T, hk, hv, dk, dv, K, cd, kd, vd;
  ScalarType io, acc;
};

static Shape check_common(const Tensor& qkv, const Tensor* z, const Tensor& b, const Tensor& a, const Tensor& conv_w,
                          const Tensor& A_log, const Tensor& dt_bias, const Tensor* norm_w, int64_t hk, int64_t hv,
                          int64_t dk, int64_t dv) {
  Shape s;
  STD_TORCH_CHECK(hk >= 1 && hv >= 1 && dk >= 1 && dv >= 1 && hv % hk == 0,
                  "gdn: head counts / dims must be positive and n_v_heads a multiple of n_k_heads");
  s.hk = hk; s.hv = hv; s.dk = dk; s.dv = dv;
  s.kd = hk * dk; s.vd = hv * dv; s.cd = 2 * s.kd + s.vd;
  STD_TORCH_CHECK(qkv.dim() == 3, "gdn: qkv must be [B, T, conv_dim]");
  s.B = qkv.size(0); s.T = qkv.size(1);
  STD_TORCH_CHECK(s.B >= 1 && s.T >= 1, "gdn: empty batch or sequence");
  s.io = qkv.scalar_type();
  STD_TORCH_CHECK(is_float_type(s.io), "gdn: qkv must be bfloat16, float32 or float64, is ", dtname(s.io));
  s.acc = s.io == ScalarType::Double ? ScalarType::Double : ScalarType::Float;
  check_t(qkv, "qkv", {s.B, s.T, s.cd});
  if (z) {
    check_t(*z, "z", {s.B, s.T, s.vd});
    STD_TORCH_CHECK(z->scalar_type() == s.io, "gdn: z must have qkv's dtype");
  }
  check_t(b, "b", {s.B, s.T, hv});
  check_t(a, "a", {s.B, s.T, hv});
  STD_TORCH_CHECK(b.scalar_type() == s.io && a.scalar_type() == s.io, "gdn: b and a must have qkv's dtype");
  STD_TORCH_CHECK(conv_w.dim() == 2 && conv_w.size(0) == s.cd, "gdn: conv_w must be [conv_dim, kernel]");
  s.K = conv_w.size(1);
  STD_TORCH_CHECK(s.K >= 1 && s.K <= 16, "gdn: conv kernel must be 1..16");
  check_t(conv_w, "conv_w", {s.cd, s.K});
  check_t(A_log, "A_log", {hv});
  check_t(dt_bias, "dt_bias", {hv});
  if (norm_w) check_t(*norm_w, "norm_w", {dv});
  STD_TORCH_CHECK(is_float_type(conv_w.scalar_type()) && is_float_type(A_log.scalar_type()) &&
                      is_float_type(dt_bias.scalar_type()) && (!norm_w || is_float_type(norm_w->scalar_type())),
                  "gdn: parameters must be bfloat16, float32 or float64");
  return s;
}

static void check_state(const std::optional<Tensor>& h0, const std::optional<Tensor>& hist, const Shape& s) {
  if (h0.has_value()) {
    check_t(*h0, "h0", {s.B, s.hv, s.dk, s.dv});
    STD_TORCH_CHECK(h0->scalar_type() == s.acc, "gdn: h0 must be ", dtname(s.acc), " (the accumulation dtype)");
  }
  if (hist.has_value()) {
    check_t(*hist, "conv_hist", {s.B, s.K - 1, s.cd});
    STD_TORCH_CHECK(hist->scalar_type() == s.io, "gdn: conv_hist must have qkv's dtype");
  }
}

// shapes, options and inputs into the context (no allocation)
template <class A, class IO>
static void fill_ctx(Ctx<A, IO>& c, const Shape& s, int64_t ckpt, int64_t replay_seg, int64_t cols, int64_t form) {
  c.B = (int)s.B; c.T = (int)s.T; c.hk = (int)s.hk; c.hv = (int)s.hv; c.dk = (int)s.dk; c.dv = (int)s.dv;
  c.rep = c.hv / c.hk; c.K = (int)s.K; c.cd = (int)s.cd; c.kd = (int)s.kd; c.vd = (int)s.vd;
  STD_TORCH_CHECK(ckpt >= 1, "gdn: ckpt must be >= 1");
  c.C = (int)ckpt;
  c.Cr = replay_seg > 0 ? (int)replay_seg : c.C;
  STD_TORCH_CHECK(c.C % c.Cr == 0, "gdn: replay_seg must divide ckpt");
  c.nseg = (c.T + c.C - 1) / c.C;
  c.Tp = (c.T + 15) & ~15;
  STD_TORCH_CHECK(cols >= 0, "gdn: cols must be >= 0");
  c.fast = std::is_same<A, float>::value && c.dk == DK && c.dv == DV && cols == 0;
  c.Wc = c.fast ? W : (int)(cols > 0 ? std::min<int64_t>(cols, c.dv) : std::min(c.dv, 64));
  c.NBc = (c.dv + c.Wc - 1) / c.Wc;
  STD_TORCH_CHECK(form == 0 || form == 4 || form == 8 || form == 16, "gdn: form must be 0 (recurrent), 4, 8 or 16");
  STD_TORCH_CHECK(form == 0 || c.fast,
                  "gdn: the block form (form > 0) needs the fast path: fp32 inside, 128 x 128 heads, cols = 0");
  c.form = (int)form;
  c.nthr = std::max(1, (int)torch::stable::get_num_threads());
  const int64_t want = 4 * (int64_t)c.nthr;
  c.TB = (int)std::max<int64_t>(8, std::min<int64_t>(64, ((int64_t)c.B * c.T + want - 1) / want));
  c.l2eps = (A)1e-6;
  c.qscale = (A)(1.0 / std::sqrt((double)c.dk));
}

template <class A, class IO>
static void take_params(Ctx<A, IO>& c, Bump& m, bool norm) {
  c.wT = m.take<A>((size_t)c.K * c.cd);
  c.Aneg = m.take<A>(c.hv);
  c.dtb = m.take<A>(c.hv);
  c.nw = norm ? m.take<A>(c.dv) : nullptr;
}
template <class A, class IO>
static void take_prep(Ctx<A, IO>& c, Bump& m) {
  const size_t bt = (size_t)c.B * c.T;
  c.qs = m.take<A>(bt * c.kd);
  c.ks = m.take<A>(bt * c.kd);
  c.vv = m.take<A>(bt * c.vd);
  c.beta = m.take<A>(bt * c.hv);
  c.alpha = m.take<A>(bt * c.hv);
  c.g = m.take<A>(bt * c.hv);
}
template <class A, class IO>
static void put_params(Ctx<A, IO>& c, const Tensor& conv_w, const Tensor& A_log, const Tensor& dt_bias,
                       const Tensor* norm_w, bool& rnd_wm) {
  std::vector<A> w((size_t)c.cd * c.K);
  load_param(conv_w, w.data(), w.size());
  for (int i = 0; i < c.K; i++)
    for (int ch = 0; ch < c.cd; ch++) c.wT[(size_t)i * c.cd + ch] = w[(size_t)ch * c.K + i];
  load_param(A_log, c.Aneg, c.hv);
  for (int h = 0; h < c.hv; h++) c.Aneg[h] = -exp_s<A>(c.Aneg[h]);
  load_param(dt_bias, c.dtb, c.hv);
  rnd_wm = false;
  if (norm_w) {
    load_param(*norm_w, c.nw, c.dv);
    rnd_wm = std::is_same<IO, uint16_t>::value && norm_w->scalar_type() == ScalarType::BFloat16;
  }
}

// per-worker scratch (elements of A), the largest any pass of the op needs
template <class A, class IO>
static size_t scratch_fwd(const Ctx<A, IO>& c) {
  size_t rec = c.fast ? SBLK + (c.form ? BLK_SCRATCH : 0) : (size_t)c.dk * c.Wc + 2 * (size_t)c.Wc;
  return std::max({2 * (size_t)c.cd, 3 * (size_t)c.dv, rec}) + 64;
}
template <class A, class IO>
static size_t scratch_bwd(const Ctx<A, IO>& c) {
  const size_t sb = (size_t)c.dk * c.Wc, sub = c.Cr < c.C ? (size_t)(c.C / c.Cr) * sb : 0;
  const size_t rec = 2 * sb + (size_t)c.Cr * sb + 2 * (size_t)c.Cr * c.Wc + 3 * (size_t)c.Wc + sub;
  const size_t pb = (size_t)(c.TB + c.K - 1) * c.cd + 3 * (size_t)c.cd + c.dk;
  return std::max({2 * (size_t)c.cd + 6 * (size_t)c.dv, rec, pb}) + 64;
}

template <class A, class IO>
static void run_prep(const Ctx<A, IO>& c) {  // F1
  const int ntb = (c.T + c.TB - 1) / c.TB;
  par((int64_t)c.B * ntb, c.nthr, [&](int64_t k, int w) {
    const int bb = (int)(k / ntb), t0 = (int)(k % ntb) * c.TB, t1 = std::min(c.T, t0 + c.TB);
    A* u = c.scratch(w);
    A* y = u + c.cd;
    for (int t = t0; t < t1; t++) {
      conv_silu(c, bb, t, u, y);
      prep_store(c, bb, t, y);
    }
  });
}

template <class A, class IO>
static void run_recur_fwd(const Ctx<A, IO>& c) {  // F2
  par((int64_t)c.B * c.hv * c.NBc, c.nthr, [&](int64_t k, int w) {
    const int jb = (int)(k % c.NBc), h = (int)((k / c.NBc) % c.hv), bb = (int)(k / ((int64_t)c.NBc * c.hv));
    if constexpr (std::is_same<A, float>::value) {
      if (c.fast) {
        float* scr = c.scratch(w);
        if (c.form == 4) blk_task_fast<4>(c, bb, h, jb, scr);
        else if (c.form == 8) blk_task_fast<8>(c, bb, h, jb, scr);
        else if (c.form == 16) blk_task_fast<16>(c, bb, h, jb, scr);
        else fwd_task_fast(c, bb, h, jb, scr);
        return;
      }
    }
    fwd_task_gen(c, bb, h, jb, c.scratch(w));
  });
}

template <class A, class IO>
static std::tuple<Tensor, Tensor, Tensor, Tensor> fwd_impl(const Shape& s, const Tensor& qkv, const Tensor& z,
                                                           const Tensor& b, const Tensor& a, const Tensor& conv_w,
                                                           const Tensor& A_log, const Tensor& dt_bias,
                                                           const Tensor& norm_w, double eps, int64_t ckpt, bool save,
                                                           const std::optional<Tensor>& h0,
                                                           const std::optional<Tensor>& hist, bool final_state,
                                                           int64_t form, int64_t cols) {
  Ctx<A, IO> c;
  fill_ctx(c, s, ckpt, 0, cols, form);
  c.eps = (A)eps;
  Tensor out = new_tensor({s.B, s.T, s.vd}, s.io);
  Tensor o_pre = save ? new_tensor({s.B, s.T, s.hv, s.dv}, s.io) : new_tensor({0}, s.io);
  Tensor ck = save ? pooled_tensor({s.B, c.nseg, s.hv, s.dk, s.dv}, s.acc, sizeof(A)) : new_tensor({0}, s.acc);
  Tensor hf = final_state ? new_tensor({s.B, s.hv, s.dk, s.dv}, s.acc) : new_tensor({0}, s.acc);
  c.qkv = static_cast<const IO*>(qkv.const_data_ptr());
  c.z = static_cast<const IO*>(z.const_data_ptr());
  c.b = static_cast<const IO*>(b.const_data_ptr());
  c.a = static_cast<const IO*>(a.const_data_ptr());
  c.hist = hist.has_value() ? static_cast<const IO*>(hist->const_data_ptr()) : nullptr;
  c.h0 = h0.has_value() ? static_cast<const A*>(h0->const_data_ptr()) : nullptr;
  c.out = static_cast<IO*>(out.mutable_data_ptr());
  c.o_pre = save ? static_cast<IO*>(o_pre.mutable_data_ptr()) : nullptr;
  c.ck = save ? static_cast<A*>(ck.mutable_data_ptr()) : nullptr;
  c.hfin = final_state ? static_cast<A*>(hf.mutable_data_ptr()) : nullptr;
  std::lock_guard<std::mutex> lk(g_arena.mu);
  for (int pass = 0; pass < 2; pass++) {  // measure, then carve
    Bump m;
    m.base = pass ? g_arena.p : nullptr;
    take_params(c, m, true);
    take_prep(c, m);
    c.o = m.take<A>((size_t)s.B * s.T * s.vd);
    c.thr_bytes = ((scratch_fwd(c) * sizeof(A)) + 63) & ~(size_t)63;
    c.thr = m.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_arena.reserve(m.off);
  }
  put_params(c, conv_w, A_log, dt_bias, &norm_w, c.rnd_wm);
  run_prep(c);
  run_recur_fwd(c);
  const int ntb = (c.T + c.TB - 1) / c.TB;
  par((int64_t)c.B * ntb, c.nthr, [&](int64_t k, int w) {  // F3
    const int bb = (int)(k / ntb), t0 = (int)(k % ntb) * c.TB, t1 = std::min(c.T, t0 + c.TB);
    for (int t = t0; t < t1; t++) norm_fwd_tok(c, bb, t, c.scratch(w));
  });
  return std::make_tuple(out, o_pre, ck, hf);
}

template <class A, class IO>
static std::tuple<Tensor, Tensor, Tensor, Tensor> bwd_impl(const Shape& s, const Tensor& dout, const Tensor& qkv,
                                                           const Tensor& z, const Tensor& b, const Tensor& a,
                                                           const Tensor& conv_w, const Tensor& A_log,
                                                           const Tensor& dt_bias, const Tensor& norm_w,
                                                           const Tensor& o_pre, const Tensor& ckpts, double eps,
                                                           int64_t ckpt, int64_t replay_seg,
                                                           const std::optional<Tensor>& hist, int64_t cols) {
  Ctx<A, IO> c;
  fill_ctx(c, s, ckpt, replay_seg, cols, 0);
  c.eps = (A)eps;
  STD_TORCH_CHECK(o_pre.numel() > 0 && ckpts.numel() > 0,
                  "gdn_bwd: no saved o_pre / checkpoints (the forward ran with save = False)");
  check_t(dout, "dout", {s.B, s.T, s.vd});
  check_t(o_pre, "o_pre", {s.B, s.T, s.hv, s.dv});
  check_t(ckpts, "ckpts", {s.B, c.nseg, s.hv, s.dk, s.dv});
  STD_TORCH_CHECK(dout.scalar_type() == s.io && o_pre.scalar_type() == s.io, "gdn_bwd: dout and o_pre must have qkv's dtype");
  STD_TORCH_CHECK(ckpts.scalar_type() == s.acc, "gdn_bwd: ckpts must be ", dtname(s.acc));
  Tensor dqkv = new_tensor({s.B, s.T, s.cd}, s.io);
  Tensor dz = new_tensor({s.B, s.T, s.vd}, s.io);
  Tensor dbt = new_tensor({s.B, s.T, s.hv}, s.io);
  Tensor dat = new_tensor({s.B, s.T, s.hv}, s.io);
  c.qkv = static_cast<const IO*>(qkv.const_data_ptr());
  c.z = static_cast<const IO*>(z.const_data_ptr());
  c.b = static_cast<const IO*>(b.const_data_ptr());
  c.a = static_cast<const IO*>(a.const_data_ptr());
  c.hist = hist.has_value() ? static_cast<const IO*>(hist->const_data_ptr()) : nullptr;
  c.dout = static_cast<const IO*>(dout.const_data_ptr());
  c.o_pre_in = static_cast<const IO*>(o_pre.const_data_ptr());
  c.ck_in = static_cast<const A*>(ckpts.const_data_ptr());
  c.dqkv = static_cast<IO*>(dqkv.mutable_data_ptr());
  c.dz = static_cast<IO*>(dz.mutable_data_ptr());
  c.db = static_cast<IO*>(dbt.mutable_data_ptr());
  c.da = static_cast<IO*>(dat.mutable_data_ptr());
  std::lock_guard<std::mutex> lk(g_arena.mu);
  for (int pass = 0; pass < 2; pass++) {
    Bump m;
    m.base = pass ? g_arena.p : nullptr;
    take_params(c, m, true);
    take_prep(c, m);
    const size_t bt = (size_t)s.B * s.T;
    c.dO = m.take<A>(bt * s.vd);
    c.dv_ = m.take<A>(bt * s.vd);
    c.dqp = m.take<A>(bt * s.hv * c.NBc * s.dk);
    c.dkp = m.take<A>(bt * s.hv * c.NBc * s.dk);
    c.dgp = m.take<A>((size_t)s.B * s.hv * c.NBc * c.Tp);
    c.dbp = m.take<A>((size_t)s.B * s.hv * c.NBc * c.Tp);
    c.thr_bytes = ((scratch_bwd(c) * sizeof(A)) + 63) & ~(size_t)63;
    c.thr = m.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_arena.reserve(m.off);
  }
  put_params(c, conv_w, A_log, dt_bias, &norm_w, c.rnd_wm);
  const int ntb = (c.T + c.TB - 1) / c.TB;
  par((int64_t)c.B * ntb, c.nthr, [&](int64_t k, int w) {  // B1: prep again, norm backward
    const int bb = (int)(k / ntb), t0 = (int)(k % ntb) * c.TB, t1 = std::min(c.T, t0 + c.TB);
    A* u = c.scratch(w);
    A* y = u + c.cd;
    A* tmp = y + c.cd;
    for (int t = t0; t < t1; t++) {
      conv_silu(c, bb, t, u, y);
      prep_store(c, bb, t, y);
      norm_bwd_tok(c, bb, t, tmp);
    }
  });
  par((int64_t)c.B * c.hv * c.NBc, c.nthr, [&](int64_t k, int w) {  // B2: recurrence backward
    const int jb = (int)(k % c.NBc), h = (int)((k / c.NBc) % c.hv), bb = (int)(k / ((int64_t)c.NBc * c.hv));
    if constexpr (std::is_same<A, float>::value) {
      if (c.fast) {
        bwd_task_fast(c, bb, h, jb, c.scratch(w));
        return;
      }
    }
    bwd_task_gen(c, bb, h, jb, c.scratch(w));
  });
  par((int64_t)c.B * ntb, c.nthr, [&](int64_t k, int w) {  // B3: prep backward
    const int bb = (int)(k / ntb), t0 = (int)(k % ntb) * c.TB, t1 = std::min(c.T, t0 + c.TB);
    prep_bwd_blk(c, bb, t0, t1, c.scratch(w));
  });
  return std::make_tuple(dqkv, dz, dbt, dat);
}

template <class A, class IO>
static Tensor replay_impl(const Shape& s, const Tensor& qkv, const Tensor& b, const Tensor& a, const Tensor& conv_w,
                          const Tensor& A_log, const Tensor& dt_bias, const Tensor& ckpts, int64_t ckpt,
                          const std::optional<Tensor>& hist, int64_t cols) {
  Ctx<A, IO> c;
  fill_ctx(c, s, ckpt, 0, cols, 0);
  check_t(ckpts, "ckpts", {s.B, c.nseg, s.hv, s.dk, s.dv});
  STD_TORCH_CHECK(ckpts.scalar_type() == s.acc, "gdn_replay_check: ckpts must be ", dtname(s.acc));
  Tensor res = new_tensor({s.B, c.nseg, s.hv, s.dk, s.dv}, s.acc);
  c.qkv = static_cast<const IO*>(qkv.const_data_ptr());
  c.b = static_cast<const IO*>(b.const_data_ptr());
  c.a = static_cast<const IO*>(a.const_data_ptr());
  c.hist = hist.has_value() ? static_cast<const IO*>(hist->const_data_ptr()) : nullptr;
  c.ck_in = static_cast<const A*>(ckpts.const_data_ptr());
  A* outp = static_cast<A*>(res.mutable_data_ptr());
  std::lock_guard<std::mutex> lk(g_arena.mu);
  for (int pass = 0; pass < 2; pass++) {
    Bump m;
    m.base = pass ? g_arena.p : nullptr;
    take_params(c, m, false);
    take_prep(c, m);
    const size_t sb = c.fast ? SBLK : (size_t)c.dk * c.Wc, wc = c.fast ? W : c.Wc;
    const size_t need = std::max({2 * (size_t)c.cd, sb + (size_t)c.C * sb + 2 * (size_t)c.C * wc + 2 * wc}) + 64;
    c.thr_bytes = ((need * sizeof(A)) + 63) & ~(size_t)63;
    c.thr = m.take<char>(c.thr_bytes * c.nthr);
    if (!pass) g_arena.reserve(m.off);
  }
  put_params(c, conv_w, A_log, dt_bias, nullptr, c.rnd_wm);
  run_prep(c);
  par((int64_t)c.B * c.hv * c.NBc, c.nthr, [&](int64_t k, int w) {
    const int jb = (int)(k % c.NBc), h = (int)((k / c.NBc) % c.hv), bb = (int)(k / ((int64_t)c.NBc * c.hv));
    replay_task(c, bb, h, jb, c.scratch(w), outp);
  });
  return res;
}

// ------------------------------------------------------------------------------------------------ ops
std::tuple<Tensor, Tensor, Tensor, Tensor> gdn_fwd(Tensor qkv, Tensor z, Tensor b, Tensor a, Tensor conv_w,
                                                   Tensor A_log, Tensor dt_bias, Tensor norm_w, int64_t n_k_heads,
                                                   int64_t n_v_heads, int64_t head_k_dim, int64_t head_v_dim,
                                                   double eps, int64_t ckpt, bool save, std::optional<Tensor> h0,
                                                   std::optional<Tensor> conv_hist, bool final_state, int64_t form,
                                                   int64_t cols) {
  const Shape s = check_common(qkv, &z, b, a, conv_w, A_log, dt_bias, &norm_w, n_k_heads, n_v_heads, head_k_dim,
                               head_v_dim);
  check_state(h0, conv_hist, s);
  if (s.io == ScalarType::BFloat16)
    return fwd_impl<float, uint16_t>(s, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, eps, ckpt, save, h0, conv_hist,
                                     final_state, form, cols);
  if (s.io == ScalarType::Float)
    return fwd_impl<float, float>(s, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, eps, ckpt, save, h0, conv_hist,
                                  final_state, form, cols);
  return fwd_impl<double, double>(s, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, eps, ckpt, save, h0, conv_hist,
                                   final_state, form, cols);
}

// h0 is accepted for the interface (the checkpoints start with it); its gradient is not computed
std::tuple<Tensor, Tensor, Tensor, Tensor> gdn_bwd(Tensor dout, Tensor qkv, Tensor z, Tensor b, Tensor a,
                                                   Tensor conv_w, Tensor A_log, Tensor dt_bias, Tensor norm_w,
                                                   Tensor o_pre, Tensor ckpts, int64_t n_k_heads, int64_t n_v_heads,
                                                   int64_t head_k_dim, int64_t head_v_dim, double eps, int64_t ckpt,
                                                   int64_t replay_seg, std::optional<Tensor> h0,
                                                   std::optional<Tensor> conv_hist, int64_t cols) {
  const Shape s = check_common(qkv, &z, b, a, conv_w, A_log, dt_bias, &norm_w, n_k_heads, n_v_heads, head_k_dim,
                               head_v_dim);
  check_state(h0, conv_hist, s);
  if (s.io == ScalarType::BFloat16)
    return bwd_impl<float, uint16_t>(s, dout, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, o_pre, ckpts, eps, ckpt,
                                     replay_seg, conv_hist, cols);
  if (s.io == ScalarType::Float)
    return bwd_impl<float, float>(s, dout, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, o_pre, ckpts, eps, ckpt,
                                  replay_seg, conv_hist, cols);
  return bwd_impl<double, double>(s, dout, qkv, z, b, a, conv_w, A_log, dt_bias, norm_w, o_pre, ckpts, eps, ckpt,
                                  replay_seg, conv_hist, cols);
}

Tensor gdn_replay_check(Tensor qkv, Tensor b, Tensor a, Tensor conv_w, Tensor A_log, Tensor dt_bias, Tensor ckpts,
                        int64_t n_k_heads, int64_t n_v_heads, int64_t head_k_dim, int64_t head_v_dim, int64_t ckpt,
                        std::optional<Tensor> h0, std::optional<Tensor> conv_hist, int64_t cols) {
  const Shape s = check_common(qkv, nullptr, b, a, conv_w, A_log, dt_bias, nullptr, n_k_heads, n_v_heads, head_k_dim,
                               head_v_dim);
  check_state(h0, conv_hist, s);
  if (s.io == ScalarType::BFloat16)
    return replay_impl<float, uint16_t>(s, qkv, b, a, conv_w, A_log, dt_bias, ckpts, ckpt, conv_hist, cols);
  if (s.io == ScalarType::Float)
    return replay_impl<float, float>(s, qkv, b, a, conv_w, A_log, dt_bias, ckpts, ckpt, conv_hist, cols);
  return replay_impl<double, double>(s, qkv, b, a, conv_w, A_log, dt_bias, ckpts, ckpt, conv_hist, cols);
}

// bytes held by the persistent workspace and the free checkpoint blocks (after freeing both when release); the tensor
// only routes the call to the CPU kernel
int64_t gdn_workspace(Tensor x, bool release) {
  (void)x;
  std::lock_guard<std::mutex> lk(g_arena.mu);
  if (release) {
    g_arena.release();
    std::vector<std::pair<char*, size_t>> blocks;
    {
      std::lock_guard<std::mutex> pk(ckpool()->mu);
      blocks.swap(ckpool()->free_);
    }
    for (auto& b : blocks) std::free(b.first);
  }
  return (int64_t)(g_arena.cap + ckpool()->held());
}

}  // namespace

STABLE_TORCH_LIBRARY(nputrain, m) {
  m.def("gdn_fwd(Tensor qkv, Tensor z, Tensor b, Tensor a, Tensor conv_w, Tensor A_log, Tensor dt_bias, "
        "Tensor norm_w, int n_k_heads, int n_v_heads, int head_k_dim, int head_v_dim, float eps, int ckpt, "
        "bool save, Tensor? h0, Tensor? conv_hist, bool final_state, int form, int cols) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("gdn_bwd(Tensor dout, Tensor qkv, Tensor z, Tensor b, Tensor a, Tensor conv_w, Tensor A_log, "
        "Tensor dt_bias, Tensor norm_w, Tensor o_pre, Tensor ckpts, int n_k_heads, int n_v_heads, "
        "int head_k_dim, int head_v_dim, float eps, int ckpt, int replay_seg, Tensor? h0, Tensor? conv_hist, "
        "int cols) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("gdn_replay_check(Tensor qkv, Tensor b, Tensor a, Tensor conv_w, Tensor A_log, Tensor dt_bias, "
        "Tensor ckpts, int n_k_heads, int n_v_heads, int head_k_dim, int head_v_dim, int ckpt, Tensor? h0, "
        "Tensor? conv_hist, int cols) -> Tensor");
  m.def("gdn_workspace(Tensor x, bool release) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(nputrain, CPU, m) {
  m.impl("gdn_fwd", TORCH_BOX(&gdn_fwd));
  m.impl("gdn_bwd", TORCH_BOX(&gdn_bwd));
  m.impl("gdn_replay_check", TORCH_BOX(&gdn_replay_check));
  m.impl("gdn_workspace", TORCH_BOX(&gdn_workspace));
}
