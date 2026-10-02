#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

// HTP_OP_OUT_PROD: dX = dY * W on HMX (the frozen-weight input gradient of LoRA training), see outprod-ops.h.
//
// Pipeline per M block and K segment (copy of the forward HMX 2D skeleton, matmul-ops.c hmx_mm_2d_f32, with three
// changes: the weight window DMA, the weight converter and the N-chunk addressing; plus the K split):
//   1. dY rows [mr, mr + mc), columns of segment s -> fp16 activation tiles [mc/32][ks/32] (forward activation path)
//   2. for each N chunk of nc columns (double-buffered):
//        2D DMA of the W window [ks rows of segment s][nc cols] (row nc*2 bytes, source stride in*2) into VTCM
//        hmx_interleave_cols_to_tiles -> weight tiles [nc/32][ks/32] of [k-pair][n][2] (threads over 32-row tiles)
//        HMX job (whole segment in the accumulator), overlapped with the store of the previous chunk: fp16 -> f32
//        (no split), or with saturation flags, stored (s = 0) or added in f32 to dX (s > 0)
//
// The static helpers marked "copy of" duplicate matmul-ops.c / hmx-mm-kernels-tiled.h statics (renamed outprod_*,
// src2 paths removed, DMA push results checked) so that the MUL_MAT objects stay byte-identical. They are to be moved
// into shared headers once route 1 accepts the change. Every check is a runtime check: release skels define NDEBUG.

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>
#include <stdatomic.h>

#include "dma-queue.h"
#include "hvx-base.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hmx-utils.h"
#include "hmx-queue.h"
#include "work-queue.h"
#include "outprod-ops.h"

// ---------------------------------------------------------------------------------------------------------------------
// HMX inner loop. Derived from core_dot_chunk_fp16 (hmx-mm-kernels-tiled.h:743-817): per output tile, clear the
// accumulator, stream the whole K (deep loads of up to 32 tile pairs), one fp16 store. Difference: a deep load never
// spans a 1 MB boundary of either operand (hexagon-sim raises "Coprocessor VMEM address error" for such a load; the
// device runs the forward's spanning loads, so this only costs an extra load pair where a boundary falls inside a
// 32-tile group). Tiles are 2 KB aligned, so a split always falls on a tile boundary and the K order is unchanged.
// Requires the HMX lock (taken by the HMX queue thread).

#define OUTPROD_HMX_WINDOW 0x100000u  // 1 MB

static inline uint32_t outprod_tiles_to_window_end(const __fp16 * p) {
    return (OUTPROD_HMX_WINDOW - ((uint32_t) (uintptr_t) p & (OUTPROD_HMX_WINDOW - 1))) >> 11;  // 2048-byte tiles
}

static void outprod_core_dot_chunk_fp16(__fp16 * restrict output, const __fp16 * restrict activation,
                                        const __fp16 * restrict weight, const __fp16 * restrict scales,
                                        uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) scales));

    const size_t dot_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * row_base = activation + r * dot_stride;
        const __fp16 * col_base = weight;
        __fp16 *       out_tile = output + r * n_col_tiles * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            const __fp16 * row_tiles = row_base;
            const __fp16 * col_tiles = col_base;

            asm volatile(HMX_CLRACC_F16());

            uint32_t left = n_dot_tiles;
            while (left > 0) {
                uint32_t       n  = left < 32 ? left : 32;
                const uint32_t ra = outprod_tiles_to_window_end(row_tiles);
                const uint32_t rw = outprod_tiles_to_window_end(col_tiles);
                n = n < ra ? n : ra;
                n = n < rw ? n : rw;
                n = n > 0 ? n : 1;  // a tile not 2 KB aligned (op_out_prod rejects such layouts): never loop forever
                const uint32_t range = 2048u * n - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_tiles), "r"(col_tiles));
                row_tiles += n * HMX_FP16_TILE_N_ELMS;
                col_tiles += n * HMX_FP16_TILE_N_ELMS;
                left -= n;
            }

            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");

            col_base += dot_stride;
            out_tile += HMX_FP16_TILE_N_ELMS;
        }
    }
}

typedef struct {
    __fp16 *       output;
    const __fp16 * activation;
    const __fp16 * weight;
    const __fp16 * scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
} outprod_hmx_job_t;  // copy of hmx_matmul_job_t (matmul-ops.c:2991-2999)

static void outprod_hmx_worker_fn(void * data) {
    outprod_hmx_job_t * job = (outprod_hmx_job_t *) data;
    outprod_core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales, job->n_row_tiles,
                                job->n_col_tiles, job->n_dot_tiles);
}

// ---------------------------------------------------------------------------------------------------------------------
// Activation path: f32 rows of dY (DMA'd into VTCM staging) -> fp16 tiles [row-pair][k][2].

// Copy of transfer_activation_row_pair_fp32_to_fp16 (hmx-mm-kernels-tiled.h:1022-1069).
static void outprod_act_row_pair(__fp16 * restrict vtcm_dst, const float * restrict row0, const float * restrict row1,
                                 uint32_t r, uint32_t k_block, uint32_t k_valid, bool row0_valid, bool row1_valid) {
    uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;  // tile row index
    uint32_t r1 = r % HMX_FP16_TILE_N_ROWS;  // intra-tile row idx

    uint32_t c = 0;
    for (; c + 32 <= k_valid; c += 32) {
        HVX_Vector v0 = Q6_V_vzero();
        HVX_Vector v1 = Q6_V_vzero();
        if (row0_valid) v0 = *(const HVX_Vector *) (row0 + c);
        if (row1_valid) v1 = *(const HVX_Vector *) (row1 + c);

        HVX_Vector v_out = hvx_vec_f32_to_f16_shuff(v0, v1);

        uint32_t c0       = c / HMX_FP16_TILE_N_COLS;
        uint32_t tile_idx = r0 * (k_block / HMX_FP16_TILE_N_COLS) + c0;

        HVX_Vector * tile = (HVX_Vector *) (vtcm_dst + tile_idx * HMX_FP16_TILE_N_ELMS);
        tile[r1 / 2]      = v_out;
    }
    if (c < k_block) {
        HVX_Vector v0 = Q6_V_vzero();
        HVX_Vector v1 = Q6_V_vzero();
        if (row0_valid) v0 = *(const HVX_Vector *) (row0 + c);
        if (row1_valid) v1 = *(const HVX_Vector *) (row1 + c);

        uint32_t       rem  = k_valid - c;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(rem > 0 ? rem * sizeof(float) : 0);
        v0                  = Q6_V_vmux_QVV(mask, v0, Q6_V_vzero());
        v1                  = Q6_V_vmux_QVV(mask, v1, Q6_V_vzero());

        HVX_Vector v_out = hvx_vec_f32_to_f16_shuff(v0, v1);

        uint32_t c0       = c / HMX_FP16_TILE_N_COLS;
        uint32_t tile_idx = r0 * (k_block / HMX_FP16_TILE_N_COLS) + c0;

        HVX_Vector * tile = (HVX_Vector *) (vtcm_dst + tile_idx * HMX_FP16_TILE_N_ELMS);
        tile[r1 / 2]      = v_out;
    }
}

// Copy of transfer_activation_row_pair_fp32_to_fp16_col_chunk (hmx-mm-kernels-tiled.h:1071-1120).
static void outprod_act_row_pair_col_chunk(__fp16 * restrict vtcm_dst, const float * restrict row0,
                                           const float * restrict row1, uint32_t r, uint32_t k_block, uint32_t c_first,
                                           uint32_t c_len, uint32_t k_chunk_valid, bool row0_valid, bool row1_valid) {
    uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
    uint32_t r1 = r % HMX_FP16_TILE_N_ROWS;

    uint32_t c = 0;
    for (; c + 32 <= k_chunk_valid; c += 32) {
        HVX_Vector v0 = Q6_V_vzero();
        HVX_Vector v1 = Q6_V_vzero();
        if (row0_valid) v0 = *(const HVX_Vector *) (row0 + c);
        if (row1_valid) v1 = *(const HVX_Vector *) (row1 + c);

        HVX_Vector v_out = hvx_vec_f32_to_f16_shuff(v0, v1);

        uint32_t c0       = (c_first + c) / HMX_FP16_TILE_N_COLS;
        uint32_t tile_idx = r0 * (k_block / HMX_FP16_TILE_N_COLS) + c0;

        HVX_Vector * tile = (HVX_Vector *) (vtcm_dst + tile_idx * HMX_FP16_TILE_N_ELMS);
        tile[r1 / 2]      = v_out;
    }
    if (c < c_len) {
        HVX_Vector v0 = Q6_V_vzero();
        HVX_Vector v1 = Q6_V_vzero();
        if (row0_valid) v0 = *(const HVX_Vector *) (row0 + c);
        if (row1_valid) v1 = *(const HVX_Vector *) (row1 + c);

        uint32_t       rem  = (k_chunk_valid > c) ? (k_chunk_valid - c) : 0;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(rem > 0 ? rem * sizeof(float) : 0);
        v0                  = Q6_V_vmux_QVV(mask, v0, Q6_V_vzero());
        v1                  = Q6_V_vmux_QVV(mask, v1, Q6_V_vzero());

        HVX_Vector v_out = hvx_vec_f32_to_f16_shuff(v0, v1);

        uint32_t c0       = (c_first + c) / HMX_FP16_TILE_N_COLS;
        uint32_t tile_idx = r0 * (k_block / HMX_FP16_TILE_N_COLS) + c0;

        HVX_Vector * tile = (HVX_Vector *) (vtcm_dst + tile_idx * HMX_FP16_TILE_N_ELMS);
        tile[r1 / 2]      = v_out;
    }
}

// Copy of transfer_activation_chunk_fp32_to_fp16_dma_pipelined_col_chunk (matmul-ops.c:2310-2376), with checked DMA
// pushes and pops. Returns false (queue drained) on a DMA failure.
static bool outprod_act_dma_col_chunk(dma_queue * dma_q, __fp16 * restrict vtcm_dst, dma_addr_t act_dma_addr,
                                      uint32_t n_rows, uint32_t k_block, uint32_t k_stride, uint32_t k_chunk_valid,
                                      uint32_t c_first, uint32_t c_len, float * thread_f32_act,
                                      struct htp_thread_trace * tr, uint32_t dma_step_rows,
                                      uint32_t dma_step_rows_shift) {
    const uint32_t R             = dma_step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HMX_FP16_TILE_N_ROWS);
    const uint32_t n_steps       = n_rows_padded >> dma_step_rows_shift;

    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        if (!dma_queue_push(dma_q, dma_make_data(thread_f32_act, act_dma_addr + (size_t) c_first * sizeof(float)),
                            c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float),
                            nrows_to_fetch)) {
            goto fail;
        }
    }
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            float *  next_buf       = thread_f32_act + 1 * R * c_len;
            if (!dma_queue_push(dma_q,
                                dma_make_data(next_buf, act_dma_addr + ((size_t) next_r * k_stride + c_first) * sizeof(float)),
                                c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float),
                                nrows_to_fetch)) {
                goto fail;
            }
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t r        = s << dma_step_rows_shift;
        float *  curr_buf = thread_f32_act;

        if (r < n_rows) {
            curr_buf = (float *) dma_queue_pop(dma_q).dst;
            if (!curr_buf) {
                goto fail;
            }
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        for (uint32_t p = 0; p < (R >> 1); ++p) {
            uint32_t row_idx  = r + (p << 1);
            float *  pair_buf = curr_buf + (p << 1) * c_len;
            bool     r0_valid = ((row_idx + 0) < n_rows);
            bool     r1_valid = ((row_idx + 1) < n_rows);

            outprod_act_row_pair_col_chunk(vtcm_dst, pair_buf, pair_buf + c_len, row_idx, k_block, c_first, c_len,
                                           k_chunk_valid, r0_valid, r1_valid);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << dma_step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            if (!dma_queue_push(dma_q,
                                dma_make_data(curr_buf, act_dma_addr + ((size_t) next_r * k_stride + c_first) * sizeof(float)),
                                c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float),
                                nrows_to_fetch)) {
                goto fail;
            }
        }
    }
    return true;

fail:
    dma_queue_flush(dma_q);
    return false;
}

// Copy of transfer_activation_chunk_fp32_to_fp16_dma_pipelined (matmul-ops.c:2409-2471), checked DMA.
static bool outprod_act_dma_rows(dma_queue * dma_q, __fp16 * restrict vtcm_dst, dma_addr_t act_dma_addr,
                                 uint32_t n_rows, uint32_t k_block, uint32_t k_stride, uint32_t k_valid,
                                 float * thread_f32_act, struct htp_thread_trace * tr, uint32_t dma_step_rows,
                                 uint32_t dma_step_rows_shift) {
    const uint32_t R             = dma_step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HMX_FP16_TILE_N_ROWS);
    const uint32_t n_steps       = n_rows_padded >> dma_step_rows_shift;

    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        if (!dma_queue_push(dma_q, dma_make_data(thread_f32_act, act_dma_addr), k_block * sizeof(float),
                            k_stride * sizeof(float), k_valid * sizeof(float), nrows_to_fetch)) {
            goto fail;
        }
    }
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            float *  next_buf       = thread_f32_act + 1 * R * k_block;
            if (!dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + (size_t) next_r * k_stride * sizeof(float)),
                                k_block * sizeof(float), k_stride * sizeof(float), k_valid * sizeof(float),
                                nrows_to_fetch)) {
                goto fail;
            }
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t r        = s << dma_step_rows_shift;
        float *  curr_buf = thread_f32_act;

        if (r < n_rows) {
            curr_buf = (float *) dma_queue_pop(dma_q).dst;
            if (!curr_buf) {
                goto fail;
            }
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        for (uint32_t p = 0; p < (R >> 1); ++p) {
            uint32_t row_idx  = r + (p << 1);
            float *  pair_buf = curr_buf + (p << 1) * k_block;
            bool     r0_valid = ((row_idx + 0) < n_rows);
            bool     r1_valid = ((row_idx + 1) < n_rows);

            outprod_act_row_pair(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << dma_step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            if (!dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * k_stride * sizeof(float)),
                                k_block * sizeof(float), k_stride * sizeof(float), k_valid * sizeof(float),
                                nrows_to_fetch)) {
                goto fail;
            }
        }
    }
    return true;

fail:
    dma_queue_flush(dma_q);
    return false;
}

typedef struct {
    struct htp_context *      ctx;
    struct htp_thread_trace * traces;
    __fp16 *                  dst;
    dma_addr_t                act_dma_addr;
    float *                   vtcm_f32_act;
    uint32_t                  n_rows;
    uint32_t                  n_tasks;
    uint32_t                  k_block;
    uint32_t                  k_stride;
    uint32_t                  k_valid;
    struct fastdiv_values     n_threads_div;  // col split
    size_t                    vtcm_f32_act_bytes;
    size_t                    bytes_per_thread;  // row split
    uint32_t                  dma_step_rows;
    uint32_t                  dma_step_rows_shift;
    volatile int              err;
} outprod_act_state_t;

// Copy of transfer_activation_chunk_col_chunk_worker_fn (matmul-ops.c:2378-2407): K split in 32-column blocks.
static void outprod_act_col_worker(unsigned int n, unsigned int i, void * data) {
    outprod_act_state_t *     st = (outprod_act_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    uint32_t n_blocks = st->k_block / 32;
    uint32_t b_first  = fastdiv(n_blocks * i, &st->n_threads_div);
    uint32_t b_last   = fastdiv(n_blocks * (i + 1), &st->n_threads_div);
    uint32_t c_first  = b_first * 32;
    uint32_t c_last   = b_last * 32;
    uint32_t c_len    = c_last - c_first;

    if (c_len == 0) {
        return;
    }

    uint32_t k_chunk_valid = 0;
    if (st->k_valid > c_first) {
        k_chunk_valid = hex_smin(st->k_valid, c_last) - c_first;
    }

    size_t  thread_scratch_bytes = hex_align_down(fastdiv(st->vtcm_f32_act_bytes, &st->n_threads_div), 128);
    float * thread_f32_act       = (float *) ((char *) st->vtcm_f32_act + i * thread_scratch_bytes);

    if (!outprod_act_dma_col_chunk(st->ctx->dma[i], st->dst, st->act_dma_addr, st->n_rows, st->k_block, st->k_stride,
                                   k_chunk_valid, c_first, c_len, thread_f32_act, tr, st->dma_step_rows,
                                   st->dma_step_rows_shift)) {
        st->err = 1;
    }
}

// Copy of transfer_activation_chunk_worker_fn (matmul-ops.c:2473-2490): rows split in 32-row tasks.
static void outprod_act_row_worker(unsigned int n, unsigned int i, void * data) {
    outprod_act_state_t * st = (outprod_act_state_t *) data;

    struct htp_thread_trace * tr = &st->traces[i];

    for (unsigned int task_id = i; task_id < st->n_tasks; task_id += n) {
        const uint32_t row0  = task_id * 32;
        const uint32_t nrows = hex_smin(st->n_rows - row0, 32);

        __fp16 *         dst          = st->dst + (size_t) row0 * st->k_block;
        const dma_addr_t act_dma_addr = st->act_dma_addr + (dma_addr_t) row0 * st->k_stride * sizeof(float);

        float * thread_f32_act = (float *) ((char *) st->vtcm_f32_act + i * st->bytes_per_thread);
        if (!outprod_act_dma_rows(st->ctx->dma[i], dst, act_dma_addr, nrows, st->k_block, st->k_stride, st->k_valid,
                                  thread_f32_act, tr, st->dma_step_rows, st->dma_step_rows_shift)) {
            st->err = 1;
            return;
        }
    }
}

// Copy of transfer_activation_chunk_threaded (matmul-ops.c:2896-2988), checked DMA. n_threads > 1 always uses 32-row
// tasks (the destination address of a task must be a tile-row boundary).
static bool outprod_act_threaded(struct htp_context * ctx, __fp16 * dst, dma_addr_t act_dma_addr, uint32_t n_rows,
                                 uint32_t k_block, uint32_t k_stride, uint32_t n_threads,
                                 const struct fastdiv_values * act_threads_div, const struct fastdiv_values * k_div,
                                 float * vtcm_f32_act, size_t vtcm_f32_act_bytes) {
    if (n_rows == 0) {
        return true;
    }

    outprod_act_state_t st;
    memset(&st, 0, sizeof(st));
    st.ctx                = ctx;
    st.traces             = ctx->trace;
    st.dst                = dst;
    st.act_dma_addr       = act_dma_addr;
    st.vtcm_f32_act       = vtcm_f32_act;
    st.n_rows             = n_rows;
    st.k_block            = k_block;
    st.k_stride           = k_stride;
    st.k_valid            = k_block;
    st.vtcm_f32_act_bytes = vtcm_f32_act_bytes;
    st.err                = 0;

    const uint32_t n_tasks = (n_rows + 31) >> 5;
    if (n_threads > 1 && k_block > 32 && n_tasks < n_threads) {
        uint32_t dma_step_rows       = 2;
        uint32_t dma_step_rows_shift = 1;
        size_t   thread_scratch_bytes = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_threads_div), 128);
        size_t   dma_step_rows_max    = fastdiv((thread_scratch_bytes / sizeof(float)) / 2, k_div);
        if (dma_step_rows_max >= 4) {
            dma_step_rows       = 4;
            dma_step_rows_shift = 2;
        }
        st.n_threads_div       = *act_threads_div;
        st.dma_step_rows       = dma_step_rows;
        st.dma_step_rows_shift = dma_step_rows_shift;

        worker_pool_run_func(ctx->worker_pool, outprod_act_col_worker, &st, n_threads);
        return st.err == 0;
    }

    st.n_tasks          = (n_threads == 1) ? 1 : n_tasks;
    st.bytes_per_thread = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_threads_div), 128);

    uint32_t dma_step_rows       = 2;
    uint32_t dma_step_rows_shift = 1;
    size_t   dma_step_rows_max   = fastdiv((st.bytes_per_thread / sizeof(float)) / 2, k_div);
    if (dma_step_rows_max >= 4) {
        dma_step_rows       = 4;
        dma_step_rows_shift = 2;
    }
    st.dma_step_rows       = dma_step_rows;
    st.dma_step_rows_shift = dma_step_rows_shift;

    if (n_threads == 1) {
        // one task over all rows (tile rows follow each other in the destination)
        float * thread_f32_act = vtcm_f32_act;
        if (!outprod_act_dma_rows(ctx->dma[0], dst, act_dma_addr, n_rows, k_block, k_stride, k_block, thread_f32_act,
                                  &ctx->trace[0], dma_step_rows, dma_step_rows_shift)) {
            return false;
        }
        return true;
    }

    const uint32_t active_threads = hex_smin(n_threads, st.n_tasks);
    worker_pool_run_func(ctx->worker_pool, outprod_act_row_worker, &st, active_threads);
    return st.err == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// Output path: fp16 output tiles [row-pair][col][2] -> f32 dX rows.

// Copy of transfer_output_chunk_fp16_to_fp32_col_chunk (hmx-mm-kernels-tiled.h:910-988) without the src2 add.
static void outprod_out_col_chunk(float * restrict dst, const __fp16 * restrict vtcm_src, uint32_t start_row,
                                  uint32_t n_rows, uint32_t c_len, uint32_t total_n_cols, uint32_t dst_stride,
                                  uint32_t dst_cols) {
    const size_t tile_row_stride = (total_n_cols / HMX_FP16_TILE_N_COLS) * HMX_FP16_TILE_N_ELMS;

    const HVX_Vector one = hvx_vec_splat_f16(1.0);

    const size_t limit_c         = hex_smin(c_len, dst_cols);
    const size_t limit_c_aligned = (limit_c & ~31);

    for (size_t r = 0; r < n_rows; r += 2) {
        const size_t   r_idx0          = start_row + r + 0;
        const size_t   r0              = r_idx0 / HMX_FP16_TILE_N_ROWS;
        const size_t   r1              = (r_idx0 % HMX_FP16_TILE_N_ROWS) / 2;
        const __fp16 * row_base        = vtcm_src + r0 * tile_row_stride;
        float *        output_row_base = dst + r * dst_stride;

#pragma unroll(4)
        for (size_t c = 0; c < limit_c_aligned; c += HMX_FP16_TILE_N_COLS) {
            const size_t   c0   = c / HMX_FP16_TILE_N_COLS;
            const __fp16 * tile = row_base + c0 * HMX_FP16_TILE_N_ELMS;
            HVX_Vector     v    = ((const HVX_Vector *) tile)[r1];
            HVX_VectorPair vp   = Q6_Wqf32_vmpy_VhfVhf(v, one);

            HVX_Vector v_out0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            hvx_vmemu(output_row_base + c + 0) = v_out0;

            if (r + 1 < n_rows) {
                HVX_Vector v_out1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                hvx_vmemu(output_row_base + c + dst_stride) = v_out1;
            }
        }

        if (limit_c_aligned < limit_c) {
            size_t         c       = limit_c_aligned;
            size_t         valid_c = limit_c - c;
            const size_t   c0      = c / HMX_FP16_TILE_N_COLS;
            const __fp16 * tile    = row_base + c0 * HMX_FP16_TILE_N_ELMS;
            HVX_Vector     v       = ((const HVX_Vector *) tile)[r1];
            HVX_VectorPair vp      = Q6_Wqf32_vmpy_VhfVhf(v, one);

            HVX_Vector v_out0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            hvx_vec_store_u(output_row_base + c, valid_c * sizeof(float), v_out0);

            if (r + 1 < n_rows) {
                HVX_Vector v_out1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                hvx_vec_store_u(output_row_base + c + dst_stride, valid_c * sizeof(float), v_out1);
            }
        }
    }
}

// K-split output store (new): like outprod_out_col_chunk, but the fp16 partial of one K segment is either stored
// (accumulate = false, first segment) or added in f32 to what dX holds (accumulate = true, later segments), and every
// element whose fp16 partial is +-65504 or non-finite (|bits| > 0x7bfe) is written as +inf. A saturated partial thus
// stays visible after the f32 sum of the segments (inf + finite = inf; inf - inf = NaN: still non-finite).
// Lane mapping: tile vector halfword 2c is row r, 2c + 1 is row r + 1; Q6_Wqf32_vmpy_VhfVhf puts the even halfwords
// in the low vector (word c = halfword 2c, the low half of word c) and the odd ones in the high vector.
static void outprod_out_col_chunk_split(float * dst, const __fp16 * restrict vtcm_src, uint32_t start_row,
                                        uint32_t n_rows, uint32_t c_len, uint32_t total_n_cols, uint32_t dst_stride,
                                        uint32_t dst_cols, bool accumulate) {
    const size_t tile_row_stride = (total_n_cols / HMX_FP16_TILE_N_COLS) * HMX_FP16_TILE_N_ELMS;

    const HVX_Vector one      = hvx_vec_splat_f16(1.0);
    const HVX_Vector abs_h    = Q6_V_vsplat_R(0x7fff7fff);
    const HVX_Vector sat_h    = Q6_V_vsplat_R(0x7bfe7bfe);
    const HVX_Vector lo_half  = Q6_V_vsplat_R(0x0000ffff);
    const HVX_Vector hi_half  = Q6_V_vsplat_R((int) 0xffff0000);
    const HVX_Vector all_ones = Q6_V_vsplat_R(-1);
    const HVX_Vector zero     = Q6_V_vzero();
    const HVX_Vector inf      = Q6_V_vsplat_R(0x7f800000);

    const size_t limit_c = hex_smin(c_len, dst_cols);

    for (size_t r = 0; r < n_rows; r += 2) {
        const size_t   r_idx0          = start_row + r + 0;
        const size_t   r0              = r_idx0 / HMX_FP16_TILE_N_ROWS;
        const size_t   r1              = (r_idx0 % HMX_FP16_TILE_N_ROWS) / 2;
        const __fp16 * row_base        = vtcm_src + r0 * tile_row_stride;
        float *        output_row_base = dst + r * dst_stride;
        const bool     has_row1        = r + 1 < n_rows;

        for (size_t c = 0; c < limit_c; c += HMX_FP16_TILE_N_COLS) {
            const size_t   valid_c = hex_smin(limit_c - c, HMX_FP16_TILE_N_COLS);
            const size_t   c0      = c / HMX_FP16_TILE_N_COLS;
            const __fp16 * tile    = row_base + c0 * HMX_FP16_TILE_N_ELMS;
            HVX_Vector     v       = ((const HVX_Vector *) tile)[r1];
            HVX_VectorPair vp      = Q6_Wqf32_vmpy_VhfVhf(v, one);

            // saturation flags per halfword -> per word of the low (row r) and high (row r + 1) vectors
            const HVX_VectorPred qh = Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(v, abs_h), sat_h);
            const HVX_Vector     fh = Q6_V_vmux_QVV(qh, all_ones, zero);
            const HVX_VectorPred q0 = Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(fh, lo_half), zero));
            const HVX_VectorPred q1 = Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(fh, hi_half), zero));

            float *    p0 = output_row_base + c;
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            if (accumulate) {
                o0 = hvx_vec_add_f32_f32(o0, hvx_vmemu(p0));
            }
            o0 = Q6_V_vmux_QVV(q0, inf, o0);
            if (valid_c == HMX_FP16_TILE_N_COLS) {
                hvx_vmemu(p0) = o0;
            } else {
                hvx_vec_store_u(p0, valid_c * sizeof(float), o0);
            }

            if (has_row1) {
                float *    p1 = p0 + dst_stride;
                HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
                if (accumulate) {
                    o1 = hvx_vec_add_f32_f32(o1, hvx_vmemu(p1));
                }
                o1 = Q6_V_vmux_QVV(q1, inf, o1);
                if (valid_c == HMX_FP16_TILE_N_COLS) {
                    hvx_vmemu(p1) = o1;
                } else {
                    hvx_vec_store_u(p1, valid_c * sizeof(float), o1);
                }
            }
        }
    }
}

enum outprod_store_mode {
    OUTPROD_STORE_PLAIN = 0,  // no K split: fp16 -> f32 (the forward's output path)
    OUTPROD_STORE_FIRST = 1,  // first K segment: store with saturation flags
    OUTPROD_STORE_ACC   = 2,  // later K segments: add in f32 with saturation flags
};

static inline void outprod_out_block(float * dst, const __fp16 * vtcm_src, uint32_t start_row, uint32_t n_rows,
                                     uint32_t c_len, uint32_t total_n_cols, uint32_t dst_stride, uint32_t dst_cols,
                                     int mode) {
    if (mode == OUTPROD_STORE_PLAIN) {
        outprod_out_col_chunk(dst, vtcm_src, start_row, n_rows, c_len, total_n_cols, dst_stride, dst_cols);
    } else {
        outprod_out_col_chunk_split(dst, vtcm_src, start_row, n_rows, c_len, total_n_cols, dst_stride, dst_cols,
                                    mode == OUTPROD_STORE_ACC);
    }
}

typedef struct {
    struct htp_thread_trace * traces;
    float *                   dst;
    const __fp16 *            vtcm_src;
    uint32_t                  n_rows;
    uint32_t                  n_cols;
    uint32_t                  dst_stride;
    uint32_t                  dst_cols;
    uint32_t                  n_tasks;
    uint32_t                  rows_per_task;
    int                       mode;  // enum outprod_store_mode
    struct fastdiv_values     n_threads_div;
} outprod_out_state_t;

// Copy of transfer_output_chunk_col_chunk_worker_fn (matmul-ops.c:2641-2670), no src2: 32-column blocks per thread.
static void outprod_out_col_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    outprod_out_state_t *     st = (outprod_out_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    uint32_t n_blocks = st->n_cols / 32;
    uint32_t b_first  = fastdiv(n_blocks * i, &st->n_threads_div);
    uint32_t b_last   = fastdiv(n_blocks * (i + 1), &st->n_threads_div);
    uint32_t c_first  = b_first * 32;
    uint32_t c_last   = b_last * 32;
    uint32_t c_len    = c_last - c_first;

    if (c_len == 0) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);

    int chunk_dst_cols = (int) st->dst_cols - (int) c_first;
    if (chunk_dst_cols > 0) {
        outprod_out_block(st->dst + c_first, st->vtcm_src + b_first * HMX_FP16_TILE_N_ELMS, 0, st->n_rows, c_len,
                          st->n_cols, st->dst_stride, (uint32_t) chunk_dst_cols, st->mode);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

// Copy of transfer_output_chunk_worker_fn (matmul-ops.c:2256-2274), no src2: even row ranges per thread.
static void outprod_out_row_worker(unsigned int n, unsigned int i, void * data) {
    outprod_out_state_t *     st = (outprod_out_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, i * st->rows_per_task);
    for (unsigned int task_id = i; task_id < st->n_tasks; task_id += n) {
        const uint32_t row0  = task_id * st->rows_per_task;
        const uint32_t nrows = hex_smin(st->n_rows - row0, st->rows_per_task);
        outprod_out_block(st->dst + (size_t) row0 * st->dst_stride, st->vtcm_src, row0, nrows, st->n_cols, st->n_cols,
                          st->dst_stride, st->dst_cols, st->mode);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, i * st->rows_per_task);
}

// Copy of transfer_output_chunk_threaded (matmul-ops.c:2672-2722), no src2; mode: enum outprod_store_mode.
static void outprod_out_threaded(struct htp_context * ctx, float * dst, const __fp16 * vtcm_src, uint32_t n_rows,
                                 uint32_t n_cols, uint32_t dst_stride, uint32_t dst_cols, uint32_t n_threads, int mode) {
    if (n_rows == 0) {
        return;
    }

    outprod_out_state_t st;
    st.traces     = ctx->trace;
    st.dst        = dst;
    st.vtcm_src   = vtcm_src;
    st.n_rows     = n_rows;
    st.n_cols     = n_cols;
    st.dst_stride = dst_stride;
    st.dst_cols   = dst_cols;
    st.mode       = mode;

    const uint32_t n_blocks = n_cols / 32;
    if (n_threads > 1 && n_blocks >= n_threads) {
        st.n_threads_div = (n_threads == ctx->n_threads) ? ctx->n_threads_div : init_fastdiv_values(n_threads);
        worker_pool_run_func(ctx->worker_pool, outprod_out_col_worker, &st, n_threads);
        return;
    }

    // row pairs share one HVX vector of the output tile: split on even rows
    uint32_t rows_per_task = (n_threads <= 1) ? n_rows : (uint32_t) hmx_ceil_div(n_rows, n_threads);
    rows_per_task          = (uint32_t) hex_align_up(rows_per_task, 2);
    st.rows_per_task       = rows_per_task;
    st.n_tasks             = (uint32_t) hmx_ceil_div(n_rows, rows_per_task);

    if (st.n_tasks <= 1) {
        outprod_out_row_worker(1, 0, &st);
    } else {
        worker_pool_run_func(ctx->worker_pool, outprod_out_row_worker, &st, st.n_tasks);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Weight path (new): W window [K rows][nc cols] -> HMX weight tiles.

typedef struct {
    struct htp_thread_trace * traces;
    __fp16 *                  dst;             // weight tiles [nc/32][K/32]
    const __fp16 *            src;             // raw window [K][nc], rows of nc fp16 (nc * 2 % 128 == 0)
    uint32_t                  k;               // window rows
    uint32_t                  nc;              // window columns (multiple of 64)
    uint32_t                  n_row_tiles;     // k / 32
    uint32_t                  tiles_per_task;  // 32-row tiles per thread
} outprod_wconv_state_t;

// Each thread converts whole 32-row tiles (rows [t0*32, t1*32)): cols_to_tiles takes the vector slot inside a tile
// from the row index, so a range must start on an even row; 32-row ranges also keep the threads' stores disjoint.
static void outprod_wconv_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    outprod_wconv_state_t * st = (outprod_wconv_state_t *) data;

    const uint32_t t0 = i * st->tiles_per_task;
    if (t0 >= st->n_row_tiles) {
        return;
    }
    const uint32_t t1 = hex_smin(t0 + st->tiles_per_task, st->n_row_tiles);

    struct htp_thread_trace * tr = &st->traces[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_PREP, t0);
    hmx_interleave_cols_to_tiles(st->dst, st->src, st->k, st->nc, st->nc, st->n_row_tiles, t0 * HMX_FP16_TILE_N_ROWS,
                                 t1 * HMX_FP16_TILE_N_ROWS);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_PREP, t0);
}

static void outprod_wconv_threaded(struct htp_context * ctx, __fp16 * dst, const __fp16 * src, uint32_t k, uint32_t nc,
                                   uint32_t n_threads) {
    outprod_wconv_state_t st;
    st.traces         = ctx->trace;
    st.dst            = dst;
    st.src            = src;
    st.k              = k;
    st.nc             = nc;
    st.n_row_tiles    = k / HMX_FP16_TILE_N_ROWS;
    st.tiles_per_task = (uint32_t) hmx_ceil_div(st.n_row_tiles, n_threads);

    const uint32_t n_tasks = (uint32_t) hmx_ceil_div(st.n_row_tiles, st.tiles_per_task);
    if (n_tasks <= 1) {
        outprod_wconv_worker(1, 0, &st);
    } else {
        worker_pool_run_func(ctx->worker_pool, outprod_wconv_worker, &st, n_tasks);
    }
}

// W window of N chunk [nc0, nc0 + cols): K rows of cols fp16, source stride w_row_bytes, packed in VTCM (stride cols*2).
// Only DMA reads W (extended > 4 GB mappings on v81 are DMA-only; 2D descriptors carry 40-bit addresses).
static inline bool outprod_push_window(dma_queue * q, void * vtcm_dst, dma_addr_t w_base, uint32_t nc0, uint32_t cols,
                                       uint32_t k, uint32_t w_row_bytes) {
    const size_t row = (size_t) cols * sizeof(__fp16);
    return dma_queue_push(q, dma_make_data(vtcm_dst, w_base + (dma_addr_t) nc0 * sizeof(__fp16)), row, w_row_bytes, row, k);
}

// ---------------------------------------------------------------------------------------------------------------------

#define OUTPROD_FAIL(code, ...)              \
    do {                                     \
        FARF(ERROR, "out-prod: " __VA_ARGS__); \
        return (code);                       \
    } while (0)

int op_out_prod(struct htp_ops_context * octx) {
    struct htp_context *                     ctx  = octx->ctx;
    const struct htp_outprod_kernel_params * kp   = (const struct htp_outprod_kernel_params *) octx->kernel_params;
    const struct htp_tensor *                src0 = octx->src[0];
    const struct htp_tensor *                src1 = octx->src[1];
    const struct htp_tensor *                dst  = octx->dst;

    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    // ---- runtime validation (no asserts in release skels) ----
    if (!src0 || !src1 || !dst) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "missing tensor");
    }
    if (kp->magic != HTP_OUTPROD_MAGIC || kp->kernel_type != HTP_OUTPROD_KERNEL_HMX_F16) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "bad kernel params (magic 0x%x type %d)", (unsigned) kp->magic,
                     (int) kp->kernel_type);
    }
    if (kp->probe < 0 || kp->probe >= HTP_OUTPROD_PROBE_COUNT) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "bad probe %d", (int) kp->probe);
    }
    if (!ctx->hmx_queue) {
        OUTPROD_FAIL(HTP_STATUS_NO_SUPPORT, "no HMX");
    }

    const uint32_t k = (uint32_t) kp->k, n = (uint32_t) kp->n, m = (uint32_t) kp->m;
    const uint32_t mc = (uint32_t) kp->m_chunk, nc = (uint32_t) kp->n_chunk;
    const uint32_t act_stride = (uint32_t) kp->act_stride, dst_stride = (uint32_t) kp->dst_stride;
    const uint32_t w_row_bytes = (uint32_t) kp->w_row_bytes;

    const int rc = htp_outprod_check_shape(kp->wtype, k, n, m, w_row_bytes, act_stride, dst_stride);
    if (rc != HTP_OUTPROD_OK) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "shape rejected: %s", htp_outprod_reject_str(rc));
    }
    // the descriptors must describe exactly the planned shape
    if (src0->type != (uint32_t) kp->wtype || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32 ||
        src0->ne[0] != n || src0->ne[1] != k || src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src0->nb[0] != sizeof(__fp16) || src0->nb[1] != w_row_bytes ||
        src1->ne[0] != m || src1->ne[1] != k || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src1->nb[0] != act_stride * sizeof(float) || src1->nb[1] != sizeof(float) ||
        dst->ne[0] != n || dst->ne[1] != m || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        dst->nb[0] != sizeof(float) || dst->nb[1] != dst_stride * sizeof(float)) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "tensors do not match the plan (k %u n %u m %u)", k, n, m);
    }
    if (mc == 0 || mc % HMX_FP16_TILE_N_ROWS != 0 || nc == 0 || nc % HTP_OUTPROD_NC_STEP != 0 || nc > n) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "bad chunks mc %u nc %u", mc, nc);
    }
    if (kp->n_threads <= 0 || kp->n_act_threads <= 0 || kp->n_act_threads > kp->n_threads ||
        !htp_ops_context_set_n_threads(octx, (uint32_t) kp->n_threads)) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "bad threads %d/%d (have %u)", (int) kp->n_threads, (int) kp->n_act_threads,
                     ctx->n_threads);
    }
    // HVX writes dX directly and only DMA reads dY and W: dX and dY must be in the 32-bit range, all rows aligned
    if (htp_tensor_is_extended(dst) || htp_tensor_is_extended(src1)) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "dst/src1 in an extended mapping");
    }
    if (((src0->data | src1->data | dst->data) & (HTP_OUTPROD_ALIGN - 1)) != 0) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "unaligned tensor data");
    }

    const uint32_t S  = (uint32_t) kp->k_split;
    const uint32_t ks = (uint32_t) kp->k_seg;
    if (!htp_outprod_split_valid(k, S) || ks * S != k) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "bad K split %u x %u (k %u)", S, ks, k);
    }

    struct htp_outprod_vtcm_layout L;
    if (!htp_outprod_layout_build(&L, kp->wtype, ks, mc, nc, (uint32_t) kp->n_act_threads)) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "layout");
    }
    if (L.total_bytes != (size_t) kp->vtcm_size) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "layout mismatch: host %d dsp %zu", (int) kp->vtcm_size, L.total_bytes);
    }
    if (L.total_bytes > ctx->vtcm_size) {
        OUTPROD_FAIL(HTP_STATUS_VTCM_TOO_SMALL, "VTCM %zu > %zu", L.total_bytes, ctx->vtcm_size);
    }
    // HMX operands on 2 KB tile boundaries (outprod_core_dot_chunk_fp16 splits deep loads in whole tiles)
    if (!htp_outprod_layout_tile_aligned(&L) || ((uintptr_t) ctx->vtcm_base & (HTP_OUTPROD_TILE_BYTES - 1)) != 0) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "VTCM layout not 2 KB aligned (base %p)", (void *) ctx->vtcm_base);
    }
    // the divisors that size the per-thread activation staging are derived here, not taken from the host; a host value
    // that differs means a host/skel header skew
    const struct fastdiv_values div_act  = init_fastdiv_values((uint32_t) kp->n_act_threads);
    const struct fastdiv_values div_kseg = init_fastdiv_values(ks);
    if (div_act.mp != kp->div_n_act_threads.mp || div_act.l != kp->div_n_act_threads.l || div_kseg.mp != kp->div_kseg.mp ||
        div_kseg.l != kp->div_kseg.l) {
        OUTPROD_FAIL(HTP_STATUS_INVAL_PARAMS, "fastdiv params differ from the DSP's (act-thr %d k_seg %u)",
                     (int) kp->n_act_threads, ks);
    }

    // multi-session groups split the tokens like the forward matmul (matmul-ops.c:4351-4358)
    uint32_t m_start = 0, m_rows = m;
    if (ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
        const struct htp_tensor_mdev_range range =
            htp_tensor_mdev_partition(m, can_split ? 1 : 0, ctx->mdev.idx, ctx->mdev.count, &ctx->mdev.count_div);
        m_start = range.start;
        m_rows  = range.count;
    }
    if (m_rows == 0) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return HTP_STATUS_OK;
    }

    const int  probe    = kp->probe;
    const bool do_act   = probe == HTP_OUTPROD_PROBE_OFF || probe == HTP_OUTPROD_PROBE_NOOUT;
    const bool do_conv  = probe != HTP_OUTPROD_PROBE_WDMA;
    const bool do_hmx   = probe == HTP_OUTPROD_PROBE_OFF || probe == HTP_OUTPROD_PROBE_NOOUT;
    const bool do_store = probe == HTP_OUTPROD_PROBE_OFF;

    const uint32_t n_threads     = (uint32_t) kp->n_threads;
    const uint32_t n_act_threads = (uint32_t) kp->n_act_threads;

    uint8_t * const base     = (uint8_t *) ctx->vtcm_base;
    __fp16 *        v_scales = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    __fp16 *        v_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float *         v_actf   = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16 *        v_wtile[2] = { VTCM_LAYOUT_PTR(__fp16, base, L.off_wtile[0]), VTCM_LAYOUT_PTR(__fp16, base, L.off_wtile[1]) };
    __fp16 *        v_out[2]   = { VTCM_LAYOUT_PTR(__fp16, base, L.off_out[0]), VTCM_LAYOUT_PTR(__fp16, base, L.off_out[1]) };
    void *          v_wraw[2]  = { VTCM_LAYOUT_PTR(void, base, L.off_wraw[0]), VTCM_LAYOUT_PTR(void, base, L.off_wraw[1]) };

    hmx_init_column_scales(v_scales, Q6_V_vsplat_R(0x3c00));  // scale 1.0, bias 0.0 (fp16)

    dma_queue *      wq       = ctx->dma[0];
    const dma_addr_t w_base   = src0->data;
    const dma_addr_t act_base = src1->data + (dma_addr_t) m_start * act_stride * sizeof(float);
    float * const    dst_base = (float *) (uintptr_t) dst->data + (size_t) m_start * dst_stride;

    const uint32_t n_chunks  = (n + nc - 1) / nc;
    const uint32_t n_k_tiles = ks / HMX_FP16_TILE_N_COLS;

    FARF(HIGH, "out-prod: m %u (rows %u from %u) k %u = %u x %u n %u mc %u nc %u act-thr %u thr %u vtcm %zu/%zu probe %d", m,
         m_rows, m_start, k, S, ks, n, mc, nc, n_act_threads, n_threads, L.total_bytes, ctx->vtcm_size, probe);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    outprod_hmx_job_t job_slots[2];
    uint32_t          hmx_pending = 0;
    int               status      = HTP_STATUS_OK;

    for (uint32_t mr = 0; mr < m_rows && status == HTP_STATUS_OK; mr += mc) {
        const uint32_t rows    = hex_smin(m_rows - mr, mc);
        float * const  dst_blk = dst_base + (size_t) mr * dst_stride;

        // one pass per K segment: dY columns and W rows [s * ks, (s + 1) * ks)
        for (uint32_t s = 0; s < S && status == HTP_STATUS_OK; s++) {
            const int        mode  = S == 1 ? OUTPROD_STORE_PLAIN : (s == 0 ? OUTPROD_STORE_FIRST : OUTPROD_STORE_ACC);
            const dma_addr_t w_seg = w_base + (dma_addr_t) s * ks * w_row_bytes;

            // 1. activation tiles of this pass (the staging buffer overlaps group B: no weight window is in flight)
            if (do_act) {
                const dma_addr_t act_seg = act_base + ((dma_addr_t) mr * act_stride + (dma_addr_t) s * ks) * sizeof(float);
                if (!outprod_act_threaded(ctx, v_act, act_seg, rows, ks, act_stride, n_act_threads, &div_act, &div_kseg,
                                          v_actf, L.act_f32_bytes)) {
                    FARF(ERROR, "out-prod: activation DMA failed");
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
            }

            // 2. prologue: windows 0 and 1
            if (!outprod_push_window(wq, v_wraw[0], w_seg, 0, hex_smin(n, nc), ks, w_row_bytes) ||
                (n_chunks > 1 && !outprod_push_window(wq, v_wraw[1], w_seg, nc, hex_smin(n - nc, nc), ks, w_row_bytes))) {
                FARF(ERROR, "out-prod: weight DMA push failed");
                status = HTP_STATUS_INTERNAL_ERR;
                break;
            }

            // 3. pop W_i -> convert W_i -> push W_{i+2} -> HMX C_i -> wait C_{i-1}, store D_{i-1}
            for (uint32_t i = 0; i < n_chunks; ++i) {
                const uint32_t nc0  = i * nc;
                const uint32_t cols = hex_smin(n - nc0, nc);

                void * raw = (void *) (uintptr_t) dma_queue_pop(wq).dst;
                if (!raw) {
                    FARF(ERROR, "out-prod: weight DMA pop returned nothing");
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }

                if (do_conv) {
                    outprod_wconv_threaded(ctx, v_wtile[i % 2], (const __fp16 *) raw, ks, cols, n_threads);
                }

                if (i + 2 < n_chunks) {
                    const uint32_t nc2 = (i + 2) * nc;
                    if (!outprod_push_window(wq, raw, w_seg, nc2, hex_smin(n - nc2, nc), ks, w_row_bytes)) {
                        FARF(ERROR, "out-prod: weight DMA push failed");
                        status = HTP_STATUS_INTERNAL_ERR;
                        break;
                    }
                }

                if (do_hmx) {
                    outprod_hmx_job_t * job = &job_slots[i % 2];
                    job->output      = v_out[i % 2];
                    job->activation  = v_act;
                    job->weight      = v_wtile[i % 2];
                    job->scales      = v_scales;
                    job->n_row_tiles = (rows + HMX_FP16_TILE_N_ROWS - 1) / HMX_FP16_TILE_N_ROWS;
                    job->n_col_tiles = cols / HMX_FP16_TILE_N_COLS;
                    job->n_dot_tiles = n_k_tiles;
                    if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(outprod_hmx_worker_fn, job))) {
                        FARF(ERROR, "out-prod: HMX queue full");
                        status = HTP_STATUS_INTERNAL_ERR;
                        break;
                    }
                    hmx_pending++;

                    // the f32 partial sums this chunk will add to: start pulling them into L2 now
                    if (do_store && mode == OUTPROD_STORE_ACC) {
                        hex_l2fetch(dst_blk + nc0, cols * sizeof(float), dst_stride * sizeof(float), rows);
                    }

                    if (i > 0) {
                        hmx_queue_pop(ctx->hmx_queue);
                        hmx_pending--;
                        if (do_store) {
                            const uint32_t nc_prev   = (i - 1) * nc;
                            const uint32_t cols_prev = hex_smin(n - nc_prev, nc);
                            outprod_out_threaded(ctx, dst_blk + nc_prev, v_out[(i - 1) % 2], rows, cols_prev, dst_stride,
                                                 cols_prev, n_threads, mode);
                        }
                    }
                }
            }

            // 4. epilogue: last chunk
            if (status == HTP_STATUS_OK && do_hmx) {
                hmx_queue_pop(ctx->hmx_queue);
                hmx_pending--;
                if (do_store) {
                    const uint32_t nc_last   = (n_chunks - 1) * nc;
                    const uint32_t cols_last = hex_smin(n - nc_last, nc);
                    outprod_out_threaded(ctx, dst_blk + nc_last, v_out[(n_chunks - 1) % 2], rows, cols_last, dst_stride,
                                         cols_last, n_threads, mode);
                }
            }
        }
    }

    // on failure: drain what is in flight so that no DMA or HMX job touches VTCM after the op
    while (hmx_pending > 0) {
        hmx_queue_pop(ctx->hmx_queue);
        hmx_pending--;
    }
    if (status != HTP_STATUS_OK) {
        dma_queue_flush(wq);
    }

    return status;
}
