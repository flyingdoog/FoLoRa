#ifndef HTP_OUTPROD_OPS_H
#define HTP_OUTPROD_OPS_H

// OUT_PROD on HMX: the input gradient of a frozen linear layer (LoRA training), as ggml's MUL_MAT backward builds it:
//
//   dX = ggml_out_prod(W, ggml_transpose(dY))        dX[t][i] = sum_o dY[t][o] * W[o][i]
//
//   src0 W    ne = [N = in, K = out]   the frozen weight as stored: F16 row-major [out][in], or Q8_0 in Tandem's
//                                      repacked tiles (below)
//   src1 dY^T ne = [M, K], nb0 = act_stride * 4, nb1 = 4   transposed view of the contiguous F32 dY [M][out]
//   dst  dX   ne = [N, M]  F32 contiguous, row-major [M][in]
//
// F16 (HTP_OUTPROD_KERNEL_HMX_F16): activation = dY rows (M x K, the forward's activation layout), weight = W as
// [K rows][N cols] -> [k-pair][n][2] tiles (hmx_interleave_cols_to_tiles), output = dX rows (the forward's output layout).
//
// Q8_0 (HTP_OUTPROD_KERNEL_HMX_Q8_0, nputrain N4): W only in the layout set_tensor gives a WEIGHTS-usage (or repack-
// marked) tensor (ggml-hexagon.cpp repack_q8_0_tiled): 32 out rows x 32 in columns per 1088-byte tile (int8 quant of
// W[out = 32ct + row][in = 32kt + 2cp + j] at byte cp*64 + 2*row + j, then the 32 rows' fp16 scales), tiles ordered
// [out-tile ct][in-tile kt]. There are no row-major rows; a 32 x 32 tile is the unit of access. Formulation (b) (route 1's
// proposal, chosen by hexagon-sim measurement over a transposing dequant, tools/nputrain/outprod/sim/q8):
//   the forward's per-tile dequant writes element (in, out) at halfword (in>>1)*64 + 2*out + (in&1), which is element
//   for element the HMX activation tile of W^T (rows = in, k = out); so HMX computes dX^T[i][t] = sum_o W^T[i][o] dY[t][o]
//   with activation = W^T tiles (forward dequant, unchanged: the backward's fp16 W is the forward's bit for bit),
//   weight = dY tiles [t-tile][o-tile] made by the activation path and transposed in place to [o-pair][t][2], output
//   tile (in-tile, t-tile) written at slot [t-tile][in-tile] and transposed in place to [t-pair][i][2] before the F16
//   op's output store (plain or K-split). Weight DMA: per N chunk one 2D descriptor per in-tile column (ks/32 rows of
//   1088 B, source stride (N/32)*1088, VTCM slot stride 1152), so N chunks are multiples of 32 and at most 64 tiles wide
//   (two chunks of descriptors in flight in the 256-entry DMA ring).
//
// K split: K may be cut into S segments of k_seg = K / S rows of W. Each segment is a full pass of the pipeline over
// [M block] x [N chunks] with its own activation tiles (dY columns of the segment) and weight windows (W rows of the
// segment); its HMX output (whole k_seg in the accumulator, one fp16 rounding) is stored to dX (s = 0) or added to dX
// in f32 (s > 0). A split shrinks the per-column VTCM cost (wider N chunks, fewer M blocks, fewer weight re-reads) and
// the address span of one weight window (the v79 DMA ran at half speed over a 40 MB window, see the time model).
// With S > 1 every partial whose fp16 value is +-65504 or non-finite turns its dX element into +inf, so a saturated
// partial can never hide inside a finite f32 sum (the client re-runs rows with non-finite or |x| >= 65504 outputs).
// S = 1 keeps the single-rounding path unchanged.
//
// Output range: HMX writes fp16, so like the HMX forward MUL_MAT this op cannot return |dX| > 65504 (segment partials
// included). Out-of-range results come back non-finite (hexagon-sim: overflow -> 0x7fff NaN or inf; never saturated to
// a finite value), and with S > 1 a partial at +-65504 is also flagged +inf. Where the CPU backend returns a finite
// value, this backend returns inf/NaN. Callers keep |dX| well inside the fp16 range (the training client scales dY rows
// by powers of two) and re-run rows whose output is non-finite or has |x| >= 65504.
//
// This header is shared by the host (supports_op / precompute) and the DSP (validation, VTCM layout), so the host can
// never accept a plan the DSP rejects. It does not touch the MUL_MAT structures in matmul-ops.h.

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include "htp-ops.h"
#include "hex-fastdiv.h"
#include "hex-common.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HTP_OUTPROD_MAGIC        0x4f505233u  // "OPR3": version of htp_outprod_kernel_params and its kernel types
                                              // (OPR1: no K split; OPR2: F16 only; OPR3: + Q8_0)
#define HTP_OUTPROD_TILE         32           // HMX tile edge (fp16 elements)
#define HTP_OUTPROD_TILE_BYTES   2048         // one 32 x 32 fp16 tile
#define HTP_OUTPROD_NC_STEP      64           // F16: hmx_interleave_cols_to_tiles converts 64 columns (two tiles) per step
#define HTP_OUTPROD_NC_STEP_Q8   32           // Q8_0: one in-tile column
#define HTP_OUTPROD_ACT_ROWS     4            // activation staging: 2 DMA steps x 2 rows per thread (minimum)
#define HTP_OUTPROD_MAX_K        65535        // weight window rows per 2D DMA descriptor (16-bit nrows)
#define HTP_OUTPROD_MAX_SPLIT    8            // K segments
#define HTP_OUTPROD_ALIGN        128          // HVX vector / DMA row alignment

#define HTP_OUTPROD_Q8_TILE_BYTES  1088       // repacked Q8_0 tile in DDR: 1024 int8 quants + 32 fp16 row scales
#define HTP_OUTPROD_Q8_SLOT_BYTES  1152       // its VTCM slot (128-byte aligned), as the forward's aligned_tile_size
#define HTP_OUTPROD_Q8_BLOCK_BYTES 34         // sizeof(block_q8_0): the tensor's nb[0]; nb[1] = N / 32 * 34
#define HTP_OUTPROD_Q8_MAX_COLS    64         // in-tile columns (DMA descriptors) per N chunk; 2 chunks in flight
#define HTP_OUTPROD_Q8_MAX_STRIDE  0xFFFFFFu  // 24-bit 2D descriptor source stride (N / 32 * 1088)

// Plan time model (ns), used to rank (K split, N chunk, M block) candidates. Constants from the op1 probes on the
// OnePlus 13T (v79, 2026-10-02, results/phone/op1-probe.jsonl; provisional for v81):
//   weight-window DMA, by row width: 128 B 10.4-14 GB/s, 256 B 17-20 GB/s, 512 B 37-46 GB/s, and half speed when one
//   window spans more than ~24 MB of W (qkv: 8192 rows x 5120 B = 40 MB at 5.4 GB/s with 128 B rows)
//   HMX about 14 TFLOPS; f32 read-modify-write of dX per extra K segment (8 bytes per element) at ~12 GB/s (not measured)
//   t = max(t_weight_dma, t_hmx) + t_rmw + per pass (M block x K segment) prologue + per N chunk barriers
// Q8_0 (provisional until the op3 device probe; hexagon-sim cycles per 32x32 tile scaled by 6-8 HVX threads at ~2 GHz,
// tools/nputrain/outprod/sim/q8): W DMA of 1088-byte rows ~45 GB/s (same span rule: the S = 1 windows of gate/up and
// down span 25.07 MB, just under it; the probe calibrates both); HVX per tile with all threads: forward dequant ~6 ns,
// fp16 tile transpose ~9 ns, fp16 -> f32 output store ~14 ns; dY f32 DMA ~40 GB/s (serialized at the start of each
// pass); HMX, RMW, pass and chunk costs as F16 (more dispatches per chunk). Every M block fetches and dequantizes all of
// W, so DMA, HMX and HVX overlap per block (a block of a few rows is DMA-bound however busy the others are):
//   t = sum over M blocks of max(t_weight_dma, t_hmx, t_hvx) + t_rmw + t_dy + per pass prologue + per N chunk barriers
// The M blocks of a plan are balanced (both weight types): the solver finds the largest M block that fits, which fixes
// the block count, then spreads the rows evenly over that many blocks (32-row multiples), so that no block is a
// remainder of a few rows with a full weight pass. The F16 estimate depends on the block count only, so the F16 plans
// keep their K split, N chunk and block count.
#define HTP_OUTPROD_EST_SPAN        (24u << 20)
#define HTP_OUTPROD_EST_FLOP_PER_NS 14000u
#define HTP_OUTPROD_EST_RMW_MBPS    12000u
#define HTP_OUTPROD_EST_PASS_NS     20000u
#define HTP_OUTPROD_EST_CHUNK_NS    3000u
#define HTP_OUTPROD_EST_Q8_DMA_MBPS 45000u
#define HTP_OUTPROD_EST_Q8_WCONV_NS 6u
#define HTP_OUTPROD_EST_Q8_TR_NS    9u
#define HTP_OUTPROD_EST_Q8_STORE_NS 14u
#define HTP_OUTPROD_EST_ACT_MBPS    40000u
#define HTP_OUTPROD_EST_Q8_CHUNK_NS 4000u

enum htp_outprod_kernel_type {
    HTP_OUTPROD_KERNEL_UNSUPPORTED = 0,
    HTP_OUTPROD_KERNEL_HMX_F16     = 1,   // W F16 row-major [K][N]; weight window DMA + cols_to_tiles
    HTP_OUTPROD_KERNEL_HMX_Q8_0    = 2,   // W Tandem-repacked Q8_0 tiles; formulation (b), see the top of this file
};

// Probe modes (host env GGML_HEXAGON_OUTPROD_PROBE, for DMA / conversion microbenchmarks; never on by default).
// Any probe mode leaves dst unwritten.
enum htp_outprod_probe {
    HTP_OUTPROD_PROBE_OFF   = 0,  // full op
    HTP_OUTPROD_PROBE_WDMA  = 1,  // weight window DMA only, with the op's schedule (every M block x K segment x N chunk)
    HTP_OUTPROD_PROBE_WCONV = 2,  // weight DMA + weight tile conversion (Q8_0: the per-tile dequant)
    HTP_OUTPROD_PROBE_NOOUT = 3,  // activation conversion + weight DMA + conversion + HMX, no output store (Q8_0: the dY
                                  // tile transpose included, the output tile transpose not)
    HTP_OUTPROD_PROBE_ACT   = 4,  // activation path only, every pass (dY f32 DMA + fp16 tiles; Q8_0: + the in-place dY
                                  // tile transpose): no weight DMA, no HMX, no store (calibrates t_dy of the model)
    HTP_OUTPROD_PROBE_COUNT
};

// Rejections (host log and DSP FARF); 0 = supported. Host-only codes come after REJ_PLAN.
enum htp_outprod_reject {
    HTP_OUTPROD_OK = 0,
    HTP_OUTPROD_REJ_WTYPE,      // weight type not implemented (F16 and Q8_0 only)
    HTP_OUTPROD_REJ_K,          // K == 0, K % 32 != 0 or K > 65535
    HTP_OUTPROD_REJ_N,          // N == 0, N % 64 != 0 (F16) / N % 32 != 0 (Q8_0), or Q8_0 tile-row stride > 24 bits
    HTP_OUTPROD_REJ_M,          // M == 0
    HTP_OUTPROD_REJ_W_STRIDE,   // W rows not contiguous (F16 nb1 != N * 2, Q8_0 nb1 != N / 32 * 34)
    HTP_OUTPROD_REJ_ACT_STRIDE, // dY row stride < K or not a multiple of 32 floats
    HTP_OUTPROD_REJ_DST_STRIDE, // dX row stride < N or not a multiple of 32 floats
    HTP_OUTPROD_REJ_VTCM,       // no plan fits the VTCM budget (or the forced chunk / split is not possible)
    HTP_OUTPROD_REJ_PLAN,       // kernel params inconsistent (DSP side)
    HTP_OUTPROD_REJ_GATE,       // HMX not available or disabled (n_hmx, GGML_HEXAGON_NHMX, GGML_HEXAGON_MM_SELECT < 2)
    HTP_OUTPROD_REJ_DTYPE,      // src1 (dY^T) or dst (dX) not F32
    HTP_OUTPROD_REJ_RANK,       // a tensor with more than 2 dimensions (batched / broadcast OUT_PROD)
    HTP_OUTPROD_REJ_SHAPE,      // ne of W, dY^T and dX do not form dX[N, M] = W[N, K] x dY^T[M, K]
    HTP_OUTPROD_REJ_SIZE,       // a size beyond the 32-bit htp_tensor fields
    HTP_OUTPROD_REJ_ALIGN,      // tensor data not 128-byte aligned
    HTP_OUTPROD_REJ_UNBOUND,    // tensor without data, buffer or extra, or not in a Hexagon buffer (view_init missing?)
    HTP_OUTPROD_REJ_WEIGHT_BUF, // dY or dX in a WEIGHTS-usage buffer: an extended (DMA64) mapping on v81, which the DSP
                                // rejects for dY and dX, and weight-flagged tensors get no DSP dirty-range cache flush
    HTP_OUTPROD_REJ_OVERLAP,    // dX overlaps dY or W
    HTP_OUTPROD_REJ_W_REPACK,   // Q8_0 W not in the repacked tile layout (not uploaded through a WEIGHTS-usage buffer or
                                // a tensor marked for repacking; the DSP checks HTP_TENSOR_REPACK too)
};

// Op-specific kernel params, carried in htp_op_desc.kernel_params (128 bytes). Separate from htp_mm_kernel_params,
// which is exactly 128 bytes and is read by MUL_MAT, MUL_MAT_NX, NX_SWIGLU and the HVX paths.
struct htp_outprod_kernel_params {
    uint32_t magic;          // HTP_OUTPROD_MAGIC
    int32_t  kernel_type;    // enum htp_outprod_kernel_type
    int32_t  probe;          // enum htp_outprod_probe
    int32_t  wtype;          // HTP_TYPE_F16 or HTP_TYPE_Q8_0 (kernel_type HMX_F16 / HMX_Q8_0)
    int32_t  k;              // contraction = W ne[1] = out = src1 ne[1]
    int32_t  n;              // dst columns = W ne[0] = in
    int32_t  m;              // dst rows = tokens = src1 ne[0]
    int32_t  k_split;        // K segments S (1 = no split)
    int32_t  k_seg;          // rows of W per segment = K / S, multiple of 32
    int32_t  m_chunk;        // rows per M block, multiple of 32
    int32_t  n_chunk;        // columns per N chunk, multiple of 64 (F16) / 32, at most 2048 (Q8_0)
    int32_t  n_threads;      // HVX threads (weight conversion, output store, Q8_0 tile transposes)
    int32_t  n_act_threads;  // HVX threads for the activation conversion
    int32_t  w_row_bytes;    // W nb[1] (F16 N * 2; Q8_0 N / 32 * 34, one 32-row tile row = 32 * nb[1])
    int32_t  act_stride;     // dY row stride in floats (src1 nb[0] / 4)
    int32_t  dst_stride;     // dX row stride in floats (dst nb[1] / 4)
    int32_t  vtcm_size;      // VTCM bytes used by the plan
    int32_t  vtcm_budget;    // VTCM size the plan was solved for
    struct fastdiv_values div_n_act_threads;
    struct fastdiv_values div_kseg;  // fastdiv of k_seg (activation staging rows)
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_outprod_kernel_params) <= HTP_OP_MAX_KERN_PARAMS * sizeof(int32_t),
              "htp_outprod_kernel_params is too large for the kernel_params blob");
#else
_Static_assert(sizeof(struct htp_outprod_kernel_params) <= HTP_OP_MAX_KERN_PARAMS * sizeof(int32_t),
               "htp_outprod_kernel_params is too large for the kernel_params blob");
#endif

static inline const char * htp_outprod_reject_str(int r) {
    switch (r) {
        case HTP_OUTPROD_OK:             return "ok";
        case HTP_OUTPROD_REJ_WTYPE:      return "weight type";
        case HTP_OUTPROD_REJ_K:          return "K (out) not a multiple of 32 or > 65535";
        case HTP_OUTPROD_REJ_N:          return "N (in) not a multiple of 64 (F16) / 32 (Q8_0)";
        case HTP_OUTPROD_REJ_M:          return "M == 0";
        case HTP_OUTPROD_REJ_W_STRIDE:   return "W rows not contiguous";
        case HTP_OUTPROD_REJ_ACT_STRIDE: return "dY row stride";
        case HTP_OUTPROD_REJ_DST_STRIDE: return "dX row stride";
        case HTP_OUTPROD_REJ_VTCM:       return "no VTCM plan";
        case HTP_OUTPROD_REJ_PLAN:       return "inconsistent plan";
        case HTP_OUTPROD_REJ_GATE:       return "HMX off (n_hmx, GGML_HEXAGON_NHMX or GGML_HEXAGON_MM_SELECT < 2)";
        case HTP_OUTPROD_REJ_DTYPE:      return "dY or dX not F32";
        case HTP_OUTPROD_REJ_RANK:       return "more than 2 dimensions";
        case HTP_OUTPROD_REJ_SHAPE:      return "shapes of W, dY^T and dX do not match";
        case HTP_OUTPROD_REJ_SIZE:       return "tensor larger than 4 GB";
        case HTP_OUTPROD_REJ_ALIGN:      return "tensor data not 128-byte aligned";
        case HTP_OUTPROD_REJ_UNBOUND:    return "tensor not bound to a Hexagon buffer (ggml_backend_view_init missing?)";
        case HTP_OUTPROD_REJ_WEIGHT_BUF: return "dY or dX in a WEIGHTS-usage buffer (DMA64 mapping, no DSP cache flush)";
        case HTP_OUTPROD_REJ_OVERLAP:    return "dX overlaps dY or W";
        case HTP_OUTPROD_REJ_W_REPACK:   return "Q8_0 W not in the repacked tile layout (needs a WEIGHTS-usage buffer)";
        default:                         return "unknown";
    }
}

static inline bool htp_outprod_wtype_supported(int wtype) {
    return wtype == HTP_TYPE_F16 || wtype == HTP_TYPE_Q8_0;  // Q8_0: repacked tiles only
}

// N chunk granularity of a weight type
static inline uint32_t htp_outprod_nc_step(int wtype) {
    return wtype == HTP_TYPE_Q8_0 ? HTP_OUTPROD_NC_STEP_Q8 : HTP_OUTPROD_NC_STEP;
}

// W row bytes (nb[1]) of a contiguous weight with N columns
static inline uint32_t htp_outprod_w_row_bytes(int wtype, uint32_t n) {
    return wtype == HTP_TYPE_Q8_0 ? n / 32 * HTP_OUTPROD_Q8_BLOCK_BYTES : n * 2;
}

// Shape and stride checks shared by host and DSP. Strides in bytes for W, in floats for dY and dX.
static inline int htp_outprod_check_shape(int wtype, uint32_t k, uint32_t n, uint32_t m, uint32_t w_row_bytes,
                                          uint32_t act_stride, uint32_t dst_stride) {
    if (!htp_outprod_wtype_supported(wtype)) {
        return HTP_OUTPROD_REJ_WTYPE;
    }
    if (k == 0 || k % HTP_OUTPROD_TILE != 0 || k > HTP_OUTPROD_MAX_K) {
        return HTP_OUTPROD_REJ_K;
    }
    if (n == 0 || n % htp_outprod_nc_step(wtype) != 0 ||
        (wtype == HTP_TYPE_Q8_0 && (uint64_t) (n / 32) * HTP_OUTPROD_Q8_TILE_BYTES > HTP_OUTPROD_Q8_MAX_STRIDE)) {
        return HTP_OUTPROD_REJ_N;
    }
    if (m == 0) {
        return HTP_OUTPROD_REJ_M;
    }
    if (w_row_bytes != htp_outprod_w_row_bytes(wtype, n)) {
        return HTP_OUTPROD_REJ_W_STRIDE;
    }
    if (act_stride < k || act_stride % 32 != 0) {
        return HTP_OUTPROD_REJ_ACT_STRIDE;
    }
    if (dst_stride < n || dst_stride % 32 != 0) {
        return HTP_OUTPROD_REJ_DST_STRIDE;
    }
    return HTP_OUTPROD_OK;
}

// A K split is valid if S divides K into segments that are multiples of 32
static inline bool htp_outprod_split_valid(uint32_t k, uint32_t s) {
    return s >= 1 && s <= HTP_OUTPROD_MAX_SPLIT && k % s == 0 && (k / s) % HTP_OUTPROD_TILE == 0;
}

// VTCM layout (byte offsets from the VTCM base) for one K segment of k rows. Always pipelined (double-buffered weight,
// tile and output buffers).
//   Group A (persistent): HMX column scales, fp16 dY tiles [mc/32][k/32] (F16: HMX activation; Q8_0: transposed in
//   place, HMX weight)
//   Group B (per N chunk): raw weight window x2 (F16: [k][nc] fp16; Q8_0: [nc/32][k/32] tile slots of 1152 B), fp16
//   W tiles [nc/32][k/32] x2 (F16: HMX weight; Q8_0: W^T, HMX activation), fp16 output tiles x2
//   Group C (activation f32 DMA staging) overlaps group B: it is used only at the start of a pass (M block x K
//   segment), before any weight window of that pass is pushed and after the previous pass's last output store.
struct htp_outprod_vtcm_layout {
    size_t off_scales;
    size_t off_act;
    size_t off_act_f32;
    size_t off_wraw[2];
    size_t off_wtile[2];
    size_t off_out[2];

    size_t act_bytes;
    size_t act_f32_bytes;
    size_t wraw_bytes;
    size_t wtile_bytes;
    size_t out_bytes;

    size_t total_bytes;
};

static inline bool htp_outprod_layout_build(struct htp_outprod_vtcm_layout * L, int wtype, uint32_t k, uint32_t mc,
                                            uint32_t nc, uint32_t act_threads) {
    if (!htp_outprod_wtype_supported(wtype) || k == 0 || mc == 0 || nc == 0 || act_threads == 0) {
        return false;
    }
    if (mc % HTP_OUTPROD_TILE != 0 || nc % htp_outprod_nc_step(wtype) != 0 || k % HTP_OUTPROD_TILE != 0) {
        return false;
    }
    const bool q8 = wtype == HTP_TYPE_Q8_0;
    if (q8 && nc / HTP_OUTPROD_TILE > HTP_OUTPROD_Q8_MAX_COLS) {
        return false;
    }

    const size_t vec_dot = (size_t) k * sizeof(uint16_t);  // one fp16 row of K

    L->act_bytes   = hex_align_up((size_t) mc * vec_dot, HTP_OUTPROD_TILE_BYTES);
    L->wraw_bytes  = q8 ? hex_align_up((size_t) (nc / HTP_OUTPROD_TILE) * (k / HTP_OUTPROD_TILE) * HTP_OUTPROD_Q8_SLOT_BYTES,
                                       HTP_OUTPROD_TILE_BYTES)
                        : hex_align_up((size_t) nc * vec_dot, HTP_OUTPROD_TILE_BYTES);  // K rows of nc fp16 (nc*2 % 128 == 0)
    L->wtile_bytes = hex_align_up((size_t) nc * vec_dot, HTP_OUTPROD_TILE_BYTES);
    L->out_bytes   = hex_align_up((size_t) mc * nc * sizeof(uint16_t), HTP_OUTPROD_TILE_BYTES);

    size_t off = 0;
    L->off_scales = off; off += HTP_OUTPROD_TILE_BYTES;
    L->off_act    = off; off += L->act_bytes;

    const size_t off_b = off;
    L->off_wraw[0]  = off; off += L->wraw_bytes;
    L->off_wraw[1]  = off; off += L->wraw_bytes;
    L->off_wtile[0] = off; off += L->wtile_bytes;
    L->off_wtile[1] = off; off += L->wtile_bytes;
    L->off_out[0]   = off; off += L->out_bytes;
    L->off_out[1]   = off; off += L->out_bytes;
    const size_t group_b = off - off_b;

    // per thread at least 2 DMA steps of 2 rows of K floats; at most 64 rows (as the forward's group C)
    const size_t min_f32 = hex_align_up((size_t) act_threads * HTP_OUTPROD_ACT_ROWS * k * sizeof(float), HTP_OUTPROD_ALIGN);
    const size_t max_f32 = (size_t) act_threads * 64 * k * sizeof(float);
    L->act_f32_bytes = hex_align_up(hex_smin(max_f32, hex_smax(min_f32, group_b)), HTP_OUTPROD_ALIGN);
    L->off_act_f32   = off_b;

    L->total_bytes = off_b + hex_smax(group_b, L->act_f32_bytes);
    return true;
}

// Every HMX operand buffer starts on a 2 KB tile boundary (the DSP checks this with the VTCM base: the HMX loop splits
// its deep loads at 1 MB boundaries in whole tiles)
static inline bool htp_outprod_layout_tile_aligned(const struct htp_outprod_vtcm_layout * L) {
    const size_t t = HTP_OUTPROD_TILE_BYTES - 1;
    return ((L->off_scales | L->off_act | L->off_act_f32 | L->off_wraw[0] | L->off_wraw[1] | L->off_wtile[0] |
             L->off_wtile[1] | L->off_out[0] | L->off_out[1]) & t) == 0;
}

// Weight-window DMA bandwidth estimate (MB/s = bytes/us) by row width and window address span (see the time model)
static inline uint64_t htp_outprod_est_dma_mbps(uint32_t row_bytes, uint64_t span_bytes) {
    uint64_t bw = row_bytes >= 512 ? 40000 : row_bytes >= 384 ? 28000 : row_bytes >= 256 ? 19000 : 11000;
    if (span_bytes > HTP_OUTPROD_EST_SPAN) {
        bw /= 2;
    }
    return bw;
}

// Estimated time (ns) of one F16 plan, the model described at the top of this file
static inline uint64_t htp_outprod_est_f16_ns(uint32_t k, uint32_t n, uint32_t m, uint32_t s, uint32_t mc, uint32_t nc,
                                              uint32_t w_row_bytes) {
    const uint64_t ks      = k / s;
    const uint64_t mblk    = (m + mc - 1) / mc;
    const uint64_t nchunks = (n + nc - 1) / nc;
    const uint64_t bw      = htp_outprod_est_dma_mbps(nc * 2, ks * w_row_bytes);
    const uint64_t t_dma   = mblk * (uint64_t) k * n * 2 * 1000 / bw;
    const uint64_t t_hmx   = 2ull * m * n * k / HTP_OUTPROD_EST_FLOP_PER_NS;
    const uint64_t t_rmw   = (uint64_t) (s - 1) * m * n * 8 * 1000 / HTP_OUTPROD_EST_RMW_MBPS;
    const uint64_t passes  = mblk * s;
    const uint64_t t_pass  = passes * (ks * nc * 2 * 1000 / bw + HTP_OUTPROD_EST_PASS_NS);
    const uint64_t t_chunk = passes * nchunks * HTP_OUTPROD_EST_CHUNK_NS;
    return (t_dma > t_hmx ? t_dma : t_hmx) + t_rmw + t_pass + t_chunk;
}

// Weight-window DMA bandwidth (MB/s) the model assumes for a plan with K split s and N chunk nc: F16 by row width and
// window span, Q8_0 (1088-byte tile rows) by window span. Benchmarks print it next to the measured rate.
static inline uint64_t htp_outprod_est_wdma_mbps(int wtype, uint32_t k, uint32_t n, uint32_t s, uint32_t nc) {
    const uint64_t ks = k / s;
    if (wtype == HTP_TYPE_Q8_0) {
        const uint64_t span = ks / HTP_OUTPROD_TILE * (n / HTP_OUTPROD_TILE) * HTP_OUTPROD_Q8_TILE_BYTES;
        return span > HTP_OUTPROD_EST_SPAN ? HTP_OUTPROD_EST_Q8_DMA_MBPS / 2 : HTP_OUTPROD_EST_Q8_DMA_MBPS;
    }
    return htp_outprod_est_dma_mbps(nc * 2, ks * htp_outprod_w_row_bytes(wtype, n));
}

// One Q8_0 M block of mtb row tiles (all K segments): weight DMA and dequant of all W tiles, HMX, transpose and store
// of the block's output tiles of every segment; the three overlap (see the top of this file)
static inline uint64_t htp_outprod_est_q8_block_ns(uint32_t k, uint32_t n, uint32_t s, uint64_t mtb, uint64_t t_wtile) {
    const uint64_t w_tiles = (uint64_t) (k / HTP_OUTPROD_TILE) * (n / HTP_OUTPROD_TILE);
    const uint64_t t_dma   = w_tiles * t_wtile;
    const uint64_t t_hmx   = 2ull * mtb * HTP_OUTPROD_TILE * n * k / HTP_OUTPROD_EST_FLOP_PER_NS;
    const uint64_t t_hvx   = w_tiles * HTP_OUTPROD_EST_Q8_WCONV_NS +
                             (uint64_t) s * mtb * (n / HTP_OUTPROD_TILE) * (HTP_OUTPROD_EST_Q8_TR_NS + HTP_OUTPROD_EST_Q8_STORE_NS);
    const uint64_t t       = t_dma > t_hmx ? t_dma : t_hmx;
    return t > t_hvx ? t : t_hvx;
}

// Estimated time (ns) of one Q8_0 plan (formulation (b)), the model described at the top of this file. Tile counts:
// W tiles fetched and dequantized once per M block; dY tiles converted (DMA + f32 -> fp16) and transposed once per call
// (each pass its K segment); output tiles transposed and stored once per K segment. HMX works on whole 32-row tiles.
// The blocks are mc rows each but the last (m - (blocks - 1) * mc rows).
static inline uint64_t htp_outprod_est_q8_ns(uint32_t k, uint32_t n, uint32_t m, uint32_t s, uint32_t mc, uint32_t nc) {
    const uint64_t ks       = k / s;
    const uint64_t kt       = ks / HTP_OUTPROD_TILE;
    const uint64_t mblk     = (m + mc - 1) / mc;
    const uint64_t nchunks  = (n + nc - 1) / nc;
    const uint64_t mt_full  = mc / HTP_OUTPROD_TILE;
    const uint64_t mt_last  = (m - (mblk - 1) * mc + HTP_OUTPROD_TILE - 1) / HTP_OUTPROD_TILE;
    const uint64_t mt       = (mblk - 1) * mt_full + mt_last;
    const uint64_t a_tiles  = mt * (k / HTP_OUTPROD_TILE);
    const uint64_t t_wtile  = HTP_OUTPROD_Q8_TILE_BYTES * 1000 / htp_outprod_est_wdma_mbps(HTP_TYPE_Q8_0, k, n, s, nc);
    const uint64_t t_blocks = (mblk - 1) * htp_outprod_est_q8_block_ns(k, n, s, mt_full, t_wtile) +
                              htp_outprod_est_q8_block_ns(k, n, s, mt_last, t_wtile);
    const uint64_t t_rmw    = (uint64_t) (s - 1) * m * n * 8 * 1000 / HTP_OUTPROD_EST_RMW_MBPS;
    const uint64_t t_dy     = a_tiles * (HTP_OUTPROD_TILE * HTP_OUTPROD_TILE * 4 * 1000 / HTP_OUTPROD_EST_ACT_MBPS +
                                         HTP_OUTPROD_EST_Q8_TR_NS);
    const uint64_t passes   = mblk * s;
    const uint64_t ct0      = (nc < n ? nc : n) / HTP_OUTPROD_TILE;
    const uint64_t t_pass   = passes * (ct0 * kt * (t_wtile + HTP_OUTPROD_EST_Q8_WCONV_NS) + HTP_OUTPROD_EST_PASS_NS);
    const uint64_t t_chunk  = passes * nchunks * HTP_OUTPROD_EST_Q8_CHUNK_NS;
    return t_blocks + t_rmw + t_dy + t_pass + t_chunk;
}

static inline uint64_t htp_outprod_est_ns(int wtype, uint32_t k, uint32_t n, uint32_t m, uint32_t s, uint32_t mc,
                                          uint32_t nc) {
    return wtype == HTP_TYPE_Q8_0 ? htp_outprod_est_q8_ns(k, n, m, s, mc, nc)
                                  : htp_outprod_est_f16_ns(k, n, m, s, mc, nc, htp_outprod_w_row_bytes(wtype, n));
}

// Plan search over the K split S (1, 2, 4, 8: segments that are multiples of 32), the N chunk (multiple of 64 for F16,
// of 32 and at most 64 tiles for Q8_0, descending) and, for each, the largest M block (multiple of 32) that fits, which
// sets the block count; the plan's M block spreads the rows evenly over that count (balanced, 32-row multiples, never
// larger). Lowest estimated time wins, ties to the smaller S, then the larger largest-fitting M block * nc.
// nc_force > 0 / ks_force > 0 restrict the search (microbenchmarks). Returns false if nothing fits.
static inline bool htp_outprod_solve(int wtype, uint32_t k, uint32_t n, uint32_t m, uint32_t n_threads,
                                     size_t vtcm_budget, uint32_t nc_force, uint32_t ks_force,
                                     uint32_t * s_out, uint32_t * mc_out, uint32_t * nc_out, uint32_t * act_threads_out,
                                     size_t * vtcm_out) {
    if (!htp_outprod_wtype_supported(wtype) || k == 0 || n == 0 || m == 0 || n_threads == 0) {
        return false;
    }
    const uint32_t step   = htp_outprod_nc_step(wtype);
    const uint32_t nc_max = wtype == HTP_TYPE_Q8_0 ? hex_smin(n, HTP_OUTPROD_Q8_MAX_COLS * HTP_OUTPROD_TILE) : n;
    if (n % step != 0 || k % HTP_OUTPROD_TILE != 0) {
        return false;
    }
    if (nc_force && (nc_force % step != 0 || nc_force > nc_max)) {
        return false;
    }
    if (ks_force && !htp_outprod_split_valid(k, ks_force)) {
        return false;
    }

    const uint32_t m_pad = (uint32_t) hex_align_up(m, HTP_OUTPROD_TILE);

    for (uint32_t act_threads = n_threads; act_threads >= 1; act_threads /= 2) {
        uint64_t best_t = UINT64_MAX;
        size_t   best_mn = 0, best_vtcm = 0;
        uint32_t best_s = 0, best_mc = 0, best_nc = 0;

        for (uint32_t s = 1; s <= HTP_OUTPROD_MAX_SPLIT; s *= 2) {
            if (!htp_outprod_split_valid(k, s) || (ks_force && s != ks_force)) {
                continue;
            }
            const uint32_t ks = k / s;

            for (uint32_t nc = nc_max; nc >= step; nc -= step) {
                if (nc_force && nc != nc_force) {
                    continue;
                }

                struct htp_outprod_vtcm_layout L;
                // smallest M block first: if it does not fit, no larger one does
                if (!htp_outprod_layout_build(&L, wtype, ks, HTP_OUTPROD_TILE, nc, act_threads) ||
                    L.total_bytes > vtcm_budget) {
                    continue;
                }

                // largest fitting mc (multiple of 32, <= m_pad): the layout size grows with mc
                uint32_t lo = 1, hi = m_pad / HTP_OUTPROD_TILE;  // in tiles; lo fits
                while (lo < hi) {
                    const uint32_t mid = lo + (hi - lo + 1) / 2;
                    if (htp_outprod_layout_build(&L, wtype, ks, mid * HTP_OUTPROD_TILE, nc, act_threads) &&
                        L.total_bytes <= vtcm_budget) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                const uint32_t mc_fit = lo * HTP_OUTPROD_TILE;
                // balanced M blocks: as many as with mc_fit, rows spread evenly (<= mc_fit, so the layout fits too)
                const uint32_t blocks = (m + mc_fit - 1) / mc_fit;
                const uint32_t mc     = (uint32_t) hex_align_up((m + blocks - 1) / blocks, HTP_OUTPROD_TILE);
                htp_outprod_layout_build(&L, wtype, ks, mc, nc, act_threads);

                const uint64_t t  = htp_outprod_est_ns(wtype, k, n, m, s, mc, nc);
                const size_t   mn = (size_t) mc_fit * nc;
                if (t < best_t || (t == best_t && s == best_s && mn > best_mn)) {
                    best_t    = t;
                    best_mn   = mn;
                    best_s    = s;
                    best_mc   = mc;
                    best_nc   = nc;
                    best_vtcm = L.total_bytes;
                }
            }
        }

        if (best_mc > 0) {
            *s_out           = best_s;
            *mc_out          = best_mc;
            *nc_out          = best_nc;
            *act_threads_out = act_threads;
            *vtcm_out        = best_vtcm;
            return true;
        }
        if (act_threads == 1) {
            break;
        }
    }
    return false;
}

// Full plan for a shape: checks, solve, kernel params. Used by the host precompute (and the simulator harness and the
// benchmark). nc_force / ks_force: 0 = solver's choice.
static inline int htp_outprod_make_params(struct htp_outprod_kernel_params * p, int wtype, uint32_t k, uint32_t n,
                                          uint32_t m, uint32_t w_row_bytes, uint32_t act_stride, uint32_t dst_stride,
                                          uint32_t n_threads, size_t vtcm_budget, int probe, uint32_t nc_force,
                                          uint32_t ks_force) {
    memset(p, 0, sizeof(*p));
    p->magic       = HTP_OUTPROD_MAGIC;
    p->kernel_type = HTP_OUTPROD_KERNEL_UNSUPPORTED;

    const int r = htp_outprod_check_shape(wtype, k, n, m, w_row_bytes, act_stride, dst_stride);
    if (r != HTP_OUTPROD_OK) {
        return r;
    }

    uint32_t s = 0, mc = 0, nc = 0, act_threads = 0;
    size_t   vtcm = 0;
    if (!htp_outprod_solve(wtype, k, n, m, n_threads, vtcm_budget, nc_force, ks_force, &s, &mc, &nc, &act_threads, &vtcm)) {
        return HTP_OUTPROD_REJ_VTCM;
    }

    p->kernel_type       = wtype == HTP_TYPE_Q8_0 ? HTP_OUTPROD_KERNEL_HMX_Q8_0 : HTP_OUTPROD_KERNEL_HMX_F16;
    p->probe             = (probe > 0 && probe < HTP_OUTPROD_PROBE_COUNT) ? probe : HTP_OUTPROD_PROBE_OFF;
    p->wtype             = wtype;
    p->k                 = (int32_t) k;
    p->n                 = (int32_t) n;
    p->m                 = (int32_t) m;
    p->k_split           = (int32_t) s;
    p->k_seg             = (int32_t) (k / s);
    p->m_chunk           = (int32_t) mc;
    p->n_chunk           = (int32_t) nc;
    p->n_threads         = (int32_t) n_threads;
    p->n_act_threads     = (int32_t) act_threads;
    p->w_row_bytes       = (int32_t) w_row_bytes;
    p->act_stride        = (int32_t) act_stride;
    p->dst_stride        = (int32_t) dst_stride;
    p->vtcm_size         = (int32_t) vtcm;
    p->vtcm_budget       = (int32_t) vtcm_budget;
    p->div_n_act_threads = init_fastdiv_values(act_threads);
    p->div_kseg          = init_fastdiv_values(k / s);
    return HTP_OUTPROD_OK;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_OUTPROD_OPS_H
