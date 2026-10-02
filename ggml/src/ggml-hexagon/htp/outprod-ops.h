#ifndef HTP_OUTPROD_OPS_H
#define HTP_OUTPROD_OPS_H

// OUT_PROD on HMX: the input gradient of a frozen linear layer (LoRA training), as ggml's MUL_MAT backward builds it:
//
//   dX = ggml_out_prod(W, ggml_transpose(dY))        dX[t][i] = sum_o dY[t][o] * W[o][i]
//
//   src0 W    ne = [N = in, K = out]   the frozen weight as stored, row-major [out][in] (F16; Q8_0 tiled in N4)
//   src1 dY^T ne = [M, K], nb0 = act_stride * 4, nb1 = 4   transposed view of the contiguous F32 dY [M][out]
//   dst  dX   ne = [N, M]  F32 contiguous, row-major [M][in]
//
// HMX mapping: activation = dY rows (M x K, the forward's activation layout), weight = W as [K rows][N cols] ->
// [k-pair][n][2] tiles (hmx_interleave_cols_to_tiles), output = dX rows (the forward's output layout). The whole K
// reduction stays in the HMX accumulator (one fp16 rounding per output, then fp16 -> f32 on HVX).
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

#define HTP_OUTPROD_MAGIC        0x4f505231u  // "OPR1": layout version of htp_outprod_kernel_params
#define HTP_OUTPROD_TILE         32           // HMX tile edge (fp16 elements)
#define HTP_OUTPROD_TILE_BYTES   2048         // one 32 x 32 fp16 tile
#define HTP_OUTPROD_NC_STEP      64           // hmx_interleave_cols_to_tiles converts 64 columns (two tiles) per step
#define HTP_OUTPROD_ACT_ROWS     4            // activation staging: 2 DMA steps x 2 rows per thread (minimum)
#define HTP_OUTPROD_MAX_K        65535        // weight window rows (= K) per 2D DMA descriptor (16-bit nrows)
#define HTP_OUTPROD_ALIGN        128          // HVX vector / DMA row alignment

// Solver cost weights, as for the forward HMX matmul (matmul-ops.h HTP_MM_HMX_COST_*): weight re-read per M block,
// per-chunk overhead per N block
#define HTP_OUTPROD_COST_W       3
#define HTP_OUTPROD_COST_A       2

enum htp_outprod_kernel_type {
    HTP_OUTPROD_KERNEL_UNSUPPORTED = 0,
    HTP_OUTPROD_KERNEL_HMX_F16     = 1,   // W F16 row-major [K][N]; weight window DMA + cols_to_tiles
    // N4: HTP_OUTPROD_KERNEL_HMX_Q8_0 = 2 (Tandem tiled Q8_0: 1088-byte 32x32 tiles, per-tile transposing dequant)
};

// Probe modes (host env GGML_HEXAGON_OUTPROD_PROBE, for DMA / conversion microbenchmarks; never on by default).
// Any probe mode leaves dst unwritten.
enum htp_outprod_probe {
    HTP_OUTPROD_PROBE_OFF   = 0,  // full op
    HTP_OUTPROD_PROBE_WDMA  = 1,  // weight window DMA only, with the op's schedule (every M block x N chunk)
    HTP_OUTPROD_PROBE_WCONV = 2,  // weight DMA + weight tile conversion
    HTP_OUTPROD_PROBE_NOOUT = 3,  // activation conversion + weight DMA + conversion + HMX, no output store
    HTP_OUTPROD_PROBE_COUNT
};

// Shape / stride rejections (host log and DSP FARF); 0 = supported
enum htp_outprod_reject {
    HTP_OUTPROD_OK = 0,
    HTP_OUTPROD_REJ_WTYPE,      // weight type not implemented (F16 only; Q8_0 in N4)
    HTP_OUTPROD_REJ_K,          // K == 0, K % 32 != 0 or K > 65535
    HTP_OUTPROD_REJ_N,          // N == 0 or N % 64 != 0
    HTP_OUTPROD_REJ_M,          // M == 0
    HTP_OUTPROD_REJ_W_STRIDE,   // W rows not contiguous (nb1 != N * 2)
    HTP_OUTPROD_REJ_ACT_STRIDE, // dY row stride < K or not a multiple of 32 floats
    HTP_OUTPROD_REJ_DST_STRIDE, // dX row stride < N or not a multiple of 32 floats
    HTP_OUTPROD_REJ_VTCM,       // no plan fits the VTCM budget
    HTP_OUTPROD_REJ_PLAN,       // kernel params inconsistent (DSP side)
};

// Op-specific kernel params, carried in htp_op_desc.kernel_params (128 bytes). Separate from htp_mm_kernel_params,
// which is exactly 128 bytes and is read by MUL_MAT, MUL_MAT_NX, NX_SWIGLU and the HVX paths.
struct htp_outprod_kernel_params {
    uint32_t magic;          // HTP_OUTPROD_MAGIC
    int32_t  kernel_type;    // enum htp_outprod_kernel_type
    int32_t  probe;          // enum htp_outprod_probe
    int32_t  wtype;          // HTP_TYPE_F16
    int32_t  k;              // contraction = W ne[1] = out = src1 ne[1]
    int32_t  n;              // dst columns = W ne[0] = in
    int32_t  m;              // dst rows = tokens = src1 ne[0]
    int32_t  m_chunk;        // rows per M block, multiple of 32
    int32_t  n_chunk;        // columns per N chunk, multiple of 64
    int32_t  n_threads;      // HVX threads (weight conversion, output store)
    int32_t  n_act_threads;  // HVX threads for the activation conversion
    int32_t  w_row_bytes;    // W nb[1]
    int32_t  act_stride;     // dY row stride in floats (src1 nb[0] / 4)
    int32_t  dst_stride;     // dX row stride in floats (dst nb[1] / 4)
    int32_t  vtcm_size;      // VTCM bytes used by the plan
    int32_t  vtcm_budget;    // VTCM size the plan was solved for
    struct fastdiv_values div_n_act_threads;
    struct fastdiv_values div_k;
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
        case HTP_OUTPROD_REJ_N:          return "N (in) not a multiple of 64";
        case HTP_OUTPROD_REJ_M:          return "M == 0";
        case HTP_OUTPROD_REJ_W_STRIDE:   return "W rows not contiguous";
        case HTP_OUTPROD_REJ_ACT_STRIDE: return "dY row stride";
        case HTP_OUTPROD_REJ_DST_STRIDE: return "dX row stride";
        case HTP_OUTPROD_REJ_VTCM:       return "no VTCM plan";
        case HTP_OUTPROD_REJ_PLAN:       return "inconsistent plan";
        default:                         return "unknown";
    }
}

static inline bool htp_outprod_wtype_supported(int wtype) {
    return wtype == HTP_TYPE_F16;  // N4 adds HTP_TYPE_Q8_0 (repacked tiles only)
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
    if (n == 0 || n % HTP_OUTPROD_NC_STEP != 0) {
        return HTP_OUTPROD_REJ_N;
    }
    if (m == 0) {
        return HTP_OUTPROD_REJ_M;
    }
    if (w_row_bytes != n * 2) {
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

// VTCM layout (byte offsets from the VTCM base). Always pipelined (double-buffered weight, tile and output buffers).
//   Group A (persistent): HMX column scales, fp16 activation tiles [mc/32][K/32]
//   Group B (per N chunk): raw weight window [K][nc] fp16 x2, weight tiles [nc/32][K/32] x2, fp16 output tiles x2
//   Group C (activation f32 DMA staging) overlaps group B: it is used only at the start of an M block, before any
//   weight window of that block is pushed and after the previous block's last output store.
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
    if (mc % HTP_OUTPROD_TILE != 0 || nc % HTP_OUTPROD_NC_STEP != 0 || k % HTP_OUTPROD_TILE != 0) {
        return false;
    }

    const size_t vec_dot = (size_t) k * sizeof(uint16_t);  // one fp16 row of K

    L->act_bytes   = hex_align_up((size_t) mc * vec_dot, HTP_OUTPROD_TILE_BYTES);
    L->wraw_bytes  = hex_align_up((size_t) nc * vec_dot, HTP_OUTPROD_TILE_BYTES);  // K rows of nc fp16 (nc*2 % 128 == 0)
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

// Plan search: largest M block for each N chunk (multiple of 64, descending), lowest cost
//   cost = mblocks * N * COST_W + nblocks * M * COST_A
// (the forward solver's model: the weight is re-read and re-converted for every M block), ties to the larger mc * nc.
// nc_force > 0 restricts the search to that N chunk (microbenchmarks). Returns false if nothing fits.
static inline bool htp_outprod_solve(int wtype, uint32_t k, uint32_t n, uint32_t m, uint32_t n_threads,
                                     size_t vtcm_budget, uint32_t nc_force,
                                     uint32_t * mc_out, uint32_t * nc_out, uint32_t * act_threads_out,
                                     size_t * vtcm_out) {
    if (!htp_outprod_wtype_supported(wtype) || k == 0 || n == 0 || m == 0 || n_threads == 0) {
        return false;
    }
    if (n % HTP_OUTPROD_NC_STEP != 0 || k % HTP_OUTPROD_TILE != 0) {
        return false;
    }
    if (nc_force && (nc_force % HTP_OUTPROD_NC_STEP != 0 || nc_force > n)) {
        return false;
    }

    const uint32_t m_pad = (uint32_t) hex_align_up(m, HTP_OUTPROD_TILE);

    for (uint32_t act_threads = n_threads; act_threads >= 1; act_threads /= 2) {
        size_t   best_cost = SIZE_MAX, best_mn = 0, best_vtcm = 0;
        uint32_t best_mc = 0, best_nc = 0;

        for (uint32_t nc = n; nc >= HTP_OUTPROD_NC_STEP; nc -= HTP_OUTPROD_NC_STEP) {
            if (nc_force && nc != nc_force) {
                continue;
            }

            struct htp_outprod_vtcm_layout L;
            // smallest M block first: if it does not fit, no larger one does
            if (!htp_outprod_layout_build(&L, wtype, k, HTP_OUTPROD_TILE, nc, act_threads) || L.total_bytes > vtcm_budget) {
                continue;
            }

            // largest fitting mc (multiple of 32, <= m_pad): the layout size grows with mc
            uint32_t lo = 1, hi = m_pad / HTP_OUTPROD_TILE;  // in tiles; lo fits
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo + 1) / 2;
                if (htp_outprod_layout_build(&L, wtype, k, mid * HTP_OUTPROD_TILE, nc, act_threads) &&
                    L.total_bytes <= vtcm_budget) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            const uint32_t mc = lo * HTP_OUTPROD_TILE;
            htp_outprod_layout_build(&L, wtype, k, mc, nc, act_threads);

            const size_t mblocks = (m + mc - 1) / mc;
            const size_t nblocks = (n + nc - 1) / nc;
            const size_t cost    = mblocks * n * HTP_OUTPROD_COST_W + nblocks * m * HTP_OUTPROD_COST_A;
            const size_t mn      = (size_t) mc * nc;
            if (cost < best_cost || (cost == best_cost && mn > best_mn)) {
                best_cost = cost;
                best_mn   = mn;
                best_mc   = mc;
                best_nc   = nc;
                best_vtcm = L.total_bytes;
            }
        }

        if (best_mc > 0) {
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

// Full plan for a shape: checks, solve, kernel params. Used by the host precompute (and by the simulator harness).
static inline int htp_outprod_make_params(struct htp_outprod_kernel_params * p, int wtype, uint32_t k, uint32_t n,
                                          uint32_t m, uint32_t w_row_bytes, uint32_t act_stride, uint32_t dst_stride,
                                          uint32_t n_threads, size_t vtcm_budget, int probe, uint32_t nc_force) {
    memset(p, 0, sizeof(*p));
    p->magic       = HTP_OUTPROD_MAGIC;
    p->kernel_type = HTP_OUTPROD_KERNEL_UNSUPPORTED;

    const int r = htp_outprod_check_shape(wtype, k, n, m, w_row_bytes, act_stride, dst_stride);
    if (r != HTP_OUTPROD_OK) {
        return r;
    }

    uint32_t mc = 0, nc = 0, act_threads = 0;
    size_t   vtcm = 0;
    if (!htp_outprod_solve(wtype, k, n, m, n_threads, vtcm_budget, nc_force, &mc, &nc, &act_threads, &vtcm)) {
        return HTP_OUTPROD_REJ_VTCM;
    }

    p->kernel_type       = HTP_OUTPROD_KERNEL_HMX_F16;
    p->probe             = (probe > 0 && probe < HTP_OUTPROD_PROBE_COUNT) ? probe : HTP_OUTPROD_PROBE_OFF;
    p->wtype             = wtype;
    p->k                 = (int32_t) k;
    p->n                 = (int32_t) n;
    p->m                 = (int32_t) m;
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
    p->div_k             = init_fastdiv_values(k);
    return HTP_OUTPROD_OK;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_OUTPROD_OPS_H
