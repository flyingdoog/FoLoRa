// Q8_0 OUT_PROD prototypes for hexagon-sim (nputrain N4): dX = dY W with W in Tandem's repacked Q8_0 tiles.
// Compiled with the DSP flags; includes the real htp/outprod-ops.c so that the activation path (dY rows -> fp16 tiles),
// the HMX loop and the output path (fp16 tiles -> f32 dX, K-split flags) are the F16 op's own code.
//
//   (a) Q8_FORM_A1 / Q8_FORM_A2: as the F16 op, with the weight conversion replaced by a transposing dequant
//       (q8n_dequant_tr_a1 / _a2): HMX activation = dY tiles, HMX weight = W tiles with k = out, n = in.
//   (b) Q8_FORM_B (route 1's proposal): the forward dequant output tile is the activation tile of W^T, used as is;
//       dY tiles (activation path) are transposed in place into weight tiles [o-pair][t][2]; HMX computes
//       out^T[i][t] = sum_o W^T[i][o] dY^T[o][t], each output tile is written at its [t-tile][in-tile] slot and
//       transposed in place, then the F16 op's output path stores dX rows.
// Weight DMA (both): per N chunk one 2D descriptor per in-tile column (ks/32 rows of 1088 B, source stride
// (N/32)*1088, VTCM slot stride 1152), every push checked; the chunk's descriptors are popped in order.
// Single-session only (no mdev split); no probe modes. Not part of the DSP library.
#include "outprod-ops.c"
#include "q8-kernels.h"
#include "q8-plan.h"

// ---------------------------------------------------------------------------------------------------------------------
// W tile conversion, threaded over tiles. Raw slot t = c * kt + k (in-tile column c, out-tile k of the segment) ->
// fp16 tile t: the [n-tile][k-tile] order of the HMX weight operand in (a) and of the activation operand in (b).

typedef struct {
    __fp16 *        dst;
    const uint8_t * raw;
    uint32_t        n_tiles;
    uint32_t        per_task;
    int             form;
} q8_wconv_state_t;

static void q8_wconv_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    const q8_wconv_state_t * st = (const q8_wconv_state_t *) data;
    const uint32_t           t0 = i * st->per_task;
    const uint32_t           t1 = hex_smin(t0 + st->per_task, st->n_tiles);
    for (uint32_t t = t0; t < t1; t++) {
        q8k_convert_w_tile(st->form, st->dst + (size_t) t * Q8_TILE_ELMS, st->raw + (size_t) t * Q8_TILE_SLOT);
    }
}

static void q8_wconv_threaded(struct htp_context * ctx, int form, __fp16 * dst, const uint8_t * raw, uint32_t n_tiles,
                              uint32_t n_threads) {
    q8_wconv_state_t st = { dst, raw, n_tiles, (uint32_t) hmx_ceil_div(n_tiles, n_threads), form };
    const uint32_t   n_tasks = (uint32_t) hmx_ceil_div(n_tiles, st.per_task);
    if (n_tasks <= 1) {
        q8_wconv_worker(1, 0, &st);
    } else {
        worker_pool_run_func(ctx->worker_pool, q8_wconv_worker, &st, n_tasks);
    }
}

// In-place fp16 tile transposes (formulation (b)), threaded over tiles
typedef struct {
    __fp16 * tiles;
    uint32_t n_tiles;
    uint32_t per_task;
} q8_tr_state_t;

static void q8_tr_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    const q8_tr_state_t * st = (const q8_tr_state_t *) data;
    const uint32_t        t0 = i * st->per_task;
    const uint32_t        t1 = hex_smin(t0 + st->per_task, st->n_tiles);
    for (uint32_t t = t0; t < t1; t++) {
        HVX_Vector * p = (HVX_Vector *) (st->tiles + (size_t) t * Q8_TILE_ELMS);
        q8n_tile_transpose_f16(p, p);
    }
}

static void q8_tr_threaded(struct htp_context * ctx, __fp16 * tiles, uint32_t n_tiles, uint32_t n_threads) {
    q8_tr_state_t  st      = { tiles, n_tiles, (uint32_t) hmx_ceil_div(n_tiles, n_threads) };
    const uint32_t n_tasks = (uint32_t) hmx_ceil_div(n_tiles, st.per_task);
    if (n_tasks <= 1) {
        q8_tr_worker(1, 0, &st);
    } else {
        worker_pool_run_func(ctx->worker_pool, q8_tr_worker, &st, n_tasks);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// HMX loop for (b): activation = W^T tiles [in-tile r][k], weight = dY tiles [t-tile c][k]; output tile (r, c) is
// written at slot c * n_row_tiles + r, i.e. [t-tile][in-tile], the order the F16 output path reads. Otherwise a copy of
// outprod_core_dot_chunk_fp16 (deep loads split at 1 MB windows).
static void q8_core_dot_b(__fp16 * restrict output, const __fp16 * restrict activation, const __fp16 * restrict weight,
                          const __fp16 * restrict scales, uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) scales));
    const size_t dot_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * row_base = activation + r * dot_stride;
        const __fp16 * col_base = weight;
        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            const __fp16 * row_tiles = row_base;
            const __fp16 * col_tiles = col_base;
            __fp16 *       out_tile  = output + ((size_t) c * n_row_tiles + r) * HMX_FP16_TILE_N_ELMS;
            asm volatile(HMX_CLRACC_F16());
            uint32_t left = n_dot_tiles;
            while (left > 0) {
                uint32_t       n  = left < 32 ? left : 32;
                const uint32_t ra = outprod_tiles_to_window_end(row_tiles);
                const uint32_t rw = outprod_tiles_to_window_end(col_tiles);
                n = n < ra ? n : ra;
                n = n < rw ? n : rw;
                n = n > 0 ? n : 1;
                const uint32_t range = 2048u * n - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_tiles), "r"(col_tiles));
                row_tiles += n * HMX_FP16_TILE_N_ELMS;
                col_tiles += n * HMX_FP16_TILE_N_ELMS;
                left -= n;
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
        }
    }
}

static void q8_hmx_worker_b(void * data) {
    outprod_hmx_job_t * job = (outprod_hmx_job_t *) data;
    q8_core_dot_b(job->output, job->activation, job->weight, job->scales, job->n_row_tiles, job->n_col_tiles,
                  job->n_dot_tiles);
}

// ---------------------------------------------------------------------------------------------------------------------
// Weight DMA: in-tile columns [nt0, nt0 + ct) of out-tiles [kt0, kt0 + kt) -> raw slots c * kt + k
static bool q8_push_chunk(dma_queue * q, uint8_t * raw, dma_addr_t w_base, uint32_t kt0, uint32_t kt, uint32_t nt0,
                          uint32_t ct, uint32_t n_in_tiles) {
    for (uint32_t c = 0; c < ct; c++) {
        const dma_addr_t src = w_base + ((dma_addr_t) kt0 * n_in_tiles + nt0 + c) * Q8_TILE_BYTES;
        if (!dma_queue_push(q, dma_make_data(raw + (size_t) c * kt * Q8_TILE_SLOT, src), Q8_TILE_SLOT,
                            (size_t) n_in_tiles * Q8_TILE_BYTES, Q8_TILE_BYTES, kt)) {
            return false;
        }
    }
    return true;
}

static uint8_t * q8_pop_chunk(dma_queue * q, uint32_t ct) {
    uint8_t * first = NULL;
    for (uint32_t c = 0; c < ct; c++) {
        uint8_t * p = (uint8_t *) (uintptr_t) dma_queue_pop(q).dst;
        if (!p) {
            return NULL;
        }
        if (c == 0) {
            first = p;
        }
    }
    return first;
}

// ---------------------------------------------------------------------------------------------------------------------

struct q8proto_args {
    int             form;        // enum q8_form
    const uint8_t * w;           // repacked Q8_0 W [K/32][N/32] tiles of 1088 B
    const float *   dy;          // [M][act_stride]
    float *         dx;          // [M][dst_stride]
    uint32_t        k, n, m, act_stride, dst_stride;
    uint32_t        s, mc, nc;   // plan
    uint32_t        n_threads, act_threads;
};

int q8proto_out_prod(struct htp_context * ctx, const struct q8proto_args * a) {
    const uint32_t k = a->k, n = a->n, m = a->m, S = a->s, mc = a->mc, nc = a->nc;
    const int      form = a->form;
    if (form != Q8_FORM_A1 && form != Q8_FORM_A2 && form != Q8_FORM_B) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if (!k || !n || !m || k % 32 || n % 32 || !S || k % S || (k / S) % 32 || !mc || mc % 32 || !nc || nc % 32 ||
        nc > n || nc / 32 > Q8P_MAX_COLS || a->act_stride < k || a->act_stride % 32 || a->dst_stride < n ||
        a->dst_stride % 32 || !a->n_threads || !a->act_threads || a->act_threads > a->n_threads ||
        a->n_threads > ctx->n_threads) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((((uintptr_t) a->w | (uintptr_t) a->dy | (uintptr_t) a->dx) & 127) != 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t ks = k / S, kt = ks / 32, n_in_tiles = n / 32;
    struct q8p_layout L;
    if (!q8p_layout_build(&L, ks, mc, nc, a->act_threads) || L.total_bytes > ctx->vtcm_size ||
        ((uintptr_t) ctx->vtcm_base & 2047) != 0) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base     = (uint8_t *) ctx->vtcm_base;
    __fp16 *        v_scales = (__fp16 *) (base + L.off_scales);
    __fp16 *        v_act    = (__fp16 *) (base + L.off_act);
    float *         v_actf   = (float *) (base + L.off_act_f32);
    __fp16 *        v_wtile[2] = { (__fp16 *) (base + L.off_wtile[0]), (__fp16 *) (base + L.off_wtile[1]) };
    __fp16 *        v_out[2]   = { (__fp16 *) (base + L.off_out[0]), (__fp16 *) (base + L.off_out[1]) };
    uint8_t *       v_raw[2]   = { base + L.off_raw[0], base + L.off_raw[1] };

    hmx_init_column_scales(v_scales, Q6_V_vsplat_R(0x3c00));

    const struct fastdiv_values div_act  = init_fastdiv_values(a->act_threads);
    const struct fastdiv_values div_kseg = init_fastdiv_values(ks);

    dma_queue *      wq       = ctx->dma[0];
    const dma_addr_t w_base   = (dma_addr_t) (uintptr_t) a->w;
    const dma_addr_t act_base = (dma_addr_t) (uintptr_t) a->dy;
    const uint32_t   n_chunks = (n + nc - 1) / nc;

    outprod_hmx_job_t job_slots[2];
    uint32_t          hmx_pending = 0;
    int               status      = HTP_STATUS_OK;

    for (uint32_t mr = 0; mr < m && status == HTP_STATUS_OK; mr += mc) {
        const uint32_t rows    = hex_smin(m - mr, mc);
        const uint32_t mt      = (rows + 31) / 32;
        float * const  dst_blk = a->dx + (size_t) mr * a->dst_stride;

        for (uint32_t s = 0; s < S && status == HTP_STATUS_OK; s++) {
            const int mode = S == 1 ? OUTPROD_STORE_PLAIN : (s == 0 ? OUTPROD_STORE_FIRST : OUTPROD_STORE_ACC);

            // 1. dY tiles of this pass [t-tile][o-tile] ([t-pair][o][2]); (b): transposed in place to [o-pair][t][2]
            const dma_addr_t act_seg = act_base + ((dma_addr_t) mr * a->act_stride + (dma_addr_t) s * ks) * sizeof(float);
            if (!outprod_act_threaded(ctx, v_act, act_seg, rows, ks, a->act_stride, a->act_threads, &div_act, &div_kseg,
                                      v_actf, L.act_f32_bytes)) {
                status = HTP_STATUS_INTERNAL_ERR;
                break;
            }
            if (form == Q8_FORM_B) {
                q8_tr_threaded(ctx, v_act, mt * kt, a->n_threads);
            }

            // 2. prologue: chunks 0 and 1
            const uint32_t ct0 = hex_smin(n, nc) / 32;
            if (!q8_push_chunk(wq, v_raw[0], w_base, s * kt, kt, 0, ct0, n_in_tiles) ||
                (n_chunks > 1 && !q8_push_chunk(wq, v_raw[1], w_base, s * kt, kt, nc / 32, hex_smin(n - nc, nc) / 32,
                                                n_in_tiles))) {
                status = HTP_STATUS_INTERNAL_ERR;
                break;
            }

            // 3. pop W_i -> convert -> push W_{i+2} -> HMX C_i -> wait C_{i-1}, ((b): transpose) store D_{i-1}
            for (uint32_t i = 0; i < n_chunks; ++i) {
                const uint32_t nc0 = i * nc, cols = hex_smin(n - nc0, nc), ct = cols / 32;
                uint8_t *      raw = q8_pop_chunk(wq, ct);
                if (!raw) {
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
                q8_wconv_threaded(ctx, form, v_wtile[i % 2], raw, ct * kt, a->n_threads);

                if (i + 2 < n_chunks) {
                    const uint32_t nc2 = (i + 2) * nc;
                    if (!q8_push_chunk(wq, raw, w_base, s * kt, kt, nc2 / 32, hex_smin(n - nc2, nc) / 32, n_in_tiles)) {
                        status = HTP_STATUS_INTERNAL_ERR;
                        break;
                    }
                }

                outprod_hmx_job_t * job = &job_slots[i % 2];
                job->output      = v_out[i % 2];
                job->scales      = v_scales;
                job->n_dot_tiles = kt;
                if (form == Q8_FORM_B) {
                    job->activation  = v_wtile[i % 2];
                    job->weight      = v_act;
                    job->n_row_tiles = ct;
                    job->n_col_tiles = mt;
                } else {
                    job->activation  = v_act;
                    job->weight      = v_wtile[i % 2];
                    job->n_row_tiles = mt;
                    job->n_col_tiles = ct;
                }
                if (!hmx_queue_push(ctx->hmx_queue,
                                    hmx_queue_make_desc(form == Q8_FORM_B ? q8_hmx_worker_b : outprod_hmx_worker_fn, job))) {
                    status = HTP_STATUS_INTERNAL_ERR;
                    break;
                }
                hmx_pending++;
                if (mode == OUTPROD_STORE_ACC) {
                    hex_l2fetch(dst_blk + nc0, cols * sizeof(float), a->dst_stride * sizeof(float), rows);
                }
                if (i > 0) {
                    hmx_queue_pop(ctx->hmx_queue);
                    hmx_pending--;
                    const uint32_t nc_prev = (i - 1) * nc, cols_prev = hex_smin(n - nc_prev, nc);
                    if (form == Q8_FORM_B) {
                        q8_tr_threaded(ctx, v_out[(i - 1) % 2], mt * (cols_prev / 32), a->n_threads);
                    }
                    outprod_out_threaded(ctx, dst_blk + nc_prev, v_out[(i - 1) % 2], rows, cols_prev, a->dst_stride,
                                         cols_prev, a->n_threads, mode);
                }
            }

            // 4. epilogue
            if (status == HTP_STATUS_OK) {
                hmx_queue_pop(ctx->hmx_queue);
                hmx_pending--;
                const uint32_t nc_last = (n_chunks - 1) * nc, cols_last = hex_smin(n - nc_last, nc);
                if (form == Q8_FORM_B) {
                    q8_tr_threaded(ctx, v_out[(n_chunks - 1) % 2], mt * (cols_last / 32), a->n_threads);
                }
                outprod_out_threaded(ctx, dst_blk + nc_last, v_out[(n_chunks - 1) % 2], rows, cols_last, a->dst_stride,
                                     cols_last, a->n_threads, mode);
            }
        }
    }

    while (hmx_pending > 0) {
        hmx_queue_pop(ctx->hmx_queue);
        hmx_pending--;
    }
    if (status != HTP_STATUS_OK) {
        dma_queue_flush(wq);
    }
    return status;
}

// ---------------------------------------------------------------------------------------------------------------------
// Single-thread pieces for the bit tests and the cycle measurements (main.c)

void q8t_convert_tiles(int form, __fp16 * dst, const uint8_t * raw_slots, uint32_t n_tiles) {
    for (uint32_t t = 0; t < n_tiles; t++) {
        q8k_convert_w_tile(form, dst + (size_t) t * Q8_TILE_ELMS, raw_slots + (size_t) t * Q8_TILE_SLOT);
    }
}

void q8t_transpose_tiles(__fp16 * dst, const __fp16 * src, uint32_t n_tiles) {
    for (uint32_t t = 0; t < n_tiles; t++) {
        q8n_tile_transpose_f16((HVX_Vector *) (dst + (size_t) t * Q8_TILE_ELMS),
                               (const HVX_Vector *) (src + (size_t) t * Q8_TILE_ELMS));
    }
}

// activation conversion of f32 rows already in VTCM (no DMA): rows [0, n_rows) of k floats -> tiles [mt][k/32]
void q8t_act_rows(__fp16 * tiles, const float * rows_f32, uint32_t n_rows, uint32_t k) {
    for (uint32_t r = 0; r < n_rows; r += 2) {
        outprod_act_row_pair(tiles, rows_f32 + (size_t) r * k, rows_f32 + (size_t) (r + 1) * k, r, k, k, true, r + 1 < n_rows);
    }
}

// output store of tiles [mt][n/32] to f32 rows (plain / split-first / split-accumulate), one thread
void q8t_out(float * dst, const __fp16 * tiles, uint32_t n_rows, uint32_t n_cols, uint32_t dst_stride, int mode) {
    outprod_out_block(dst, tiles, 0, n_rows, n_cols, n_cols, dst_stride, n_cols, mode);
}

// weight DMA of one chunk (ct in-tile columns x kt out-tiles), then wait for all of it; 0 on success
int q8t_dma_chunk(dma_queue * q, uint8_t * raw, const uint8_t * w, uint32_t kt, uint32_t ct, uint32_t n_in_tiles) {
    if (!q8_push_chunk(q, raw, (dma_addr_t) (uintptr_t) w, 0, kt, 0, ct, n_in_tiles)) {
        dma_queue_flush(q);
        return 1;
    }
    return q8_pop_chunk(q, ct) == raw ? 0 : 2;
}

// the same window with one descriptor per out-tile row (rows of ct*1088 contiguous bytes; tiles land at 1088-byte
// spacing, so a converter would need unaligned loads): DMA cost comparison only
int q8t_dma_chunk_rows(dma_queue * q, uint8_t * raw, const uint8_t * w, uint32_t kt, uint32_t ct, uint32_t n_in_tiles) {
    if (!dma_queue_push(q, dma_make_data(raw, (dma_addr_t) (uintptr_t) w), (size_t) ct * Q8_TILE_BYTES,
                        (size_t) n_in_tiles * Q8_TILE_BYTES, (size_t) ct * Q8_TILE_BYTES, kt)) {
        dma_queue_flush(q);
        return 1;
    }
    return (uint8_t *) (uintptr_t) dma_queue_pop(q).dst == raw ? 0 : 2;
}
