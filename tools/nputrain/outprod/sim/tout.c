// Test wrappers around static functions of the real OUT_PROD DSP source (compiled with the DSP flags, see run_sim.sh).
// op_out_prod itself is the real entry point and is called directly by main.c.
#include "outprod-ops.c"

// weight conversion of one W window [k rows][nc cols] (raw, VTCM) into HMX weight tiles, threaded as in the op
void t_wconv(struct htp_context * ctx, __fp16 * tiles, const __fp16 * raw, uint32_t k, uint32_t nc, uint32_t n_threads) {
    outprod_wconv_threaded(ctx, tiles, raw, k, nc, n_threads);
}

// activation conversion of rows [0, n_rows) of dY (DDR, row stride act_stride floats) into fp16 tiles (VTCM)
int t_act(struct htp_context * ctx, __fp16 * tiles, const float * dy, uint32_t n_rows, uint32_t k, uint32_t act_stride,
          uint32_t n_threads, float * staging, size_t staging_bytes) {
    const struct fastdiv_values thr_div = init_fastdiv_values(n_threads);
    const struct fastdiv_values k_div   = init_fastdiv_values(k);
    return outprod_act_threaded(ctx, tiles, (dma_addr_t) (uintptr_t) dy, n_rows, k, act_stride, n_threads, &thr_div, &k_div,
                                staging, staging_bytes) ? 0 : 1;
}

// one f32 -> fp16 conversion vector as the activation path does it (hvx_vec_f32_to_f16_shuff), for the range probe
void t_cvt_f32_f16(const float * in64, uint16_t * out64) {
    HVX_Vector v0 = *(const HVX_UVector *) in64;
    HVX_Vector v1 = *(const HVX_UVector *) (in64 + 32);
    HVX_Vector o  = hvx_vec_f32_to_f16_shuff(v0, v1);  // interleaved: out[2j] = in[j], out[2j+1] = in[32+j]
    *(HVX_UVector *) out64 = o;
}

// one HMX job (single row tile, one column tile, n_dot K tiles), for the overflow probe
void t_hmx_one(__fp16 * out, const __fp16 * act, const __fp16 * w, const __fp16 * scales, uint32_t n_dot) {
    outprod_core_dot_chunk_fp16(out, act, w, scales, 1, 1, n_dot);
}

// output stores of one 32-column tile block, single thread: plain (no K split) and split (first / accumulate)
void t_out_plain(float * dst, const __fp16 * tiles, uint32_t n_rows, uint32_t n_cols, uint32_t dst_stride) {
    outprod_out_col_chunk(dst, tiles, 0, n_rows, n_cols, n_cols, dst_stride, n_cols);
}

void t_out_split(float * dst, const __fp16 * tiles, uint32_t n_rows, uint32_t n_cols, uint32_t dst_stride, int accumulate) {
    outprod_out_col_chunk_split(dst, tiles, 0, n_rows, n_cols, n_cols, dst_stride, n_cols, accumulate != 0);
}
