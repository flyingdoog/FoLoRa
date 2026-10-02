// Test wrappers for the hexagon-sim harness of the real Q8_0 OUT_PROD op (op_main.c, nputrain N4). One translation unit
// compiled with the DSP flags: q8proto.c includes htp/outprod-ops.c (the real op_out_prod and its static helpers) and
// the N4 prototypes (q8proto_out_prod: the cross-check of the op against formulation (b) as prototyped).
#include "q8proto.c"

// the op's per-tile dequant (a token copy of the forward's) over n_tiles VTCM slots of 1152 B
void t_op_dequant_tiles(__fp16 * dst, const uint8_t * slots, uint32_t n_tiles) {
    for (uint32_t t = 0; t < n_tiles; t++) {
        outprod_q8_dequant_tile(dst + (size_t) t * HMX_FP16_TILE_N_ELMS, slots + (size_t) t * HTP_OUTPROD_Q8_SLOT_BYTES);
    }
}

// the op's fp16 tile transpose (dst == src: in place), one thread
void t_op_transpose_tiles(__fp16 * dst, const __fp16 * src, uint32_t n_tiles) {
    for (uint32_t t = 0; t < n_tiles; t++) {
        outprod_tile_transpose_f16((HVX_Vector *) (dst + (size_t) t * HMX_FP16_TILE_N_ELMS),
                                   (const HVX_Vector *) (src + (size_t) t * HMX_FP16_TILE_N_ELMS));
    }
}

// the op's threaded in-place transpose and threaded dequant (thread splits of the worker pool)
void t_op_tr_threaded(struct htp_context * ctx, __fp16 * tiles, uint32_t n_tiles, uint32_t n_threads) {
    outprod_tr_threaded(ctx, tiles, n_tiles, n_threads);
}

void t_op_wconv_threaded(struct htp_context * ctx, __fp16 * dst, const uint8_t * slots, uint32_t n_tiles,
                         uint32_t n_threads) {
    outprod_q8_wconv_threaded(ctx, dst, slots, n_tiles, n_threads);
}

// the prototype's forward dequant copy (q8k_dequant_fwd), for the bit comparison of the two copies
void t_proto_dequant_tiles(__fp16 * dst, const uint8_t * slots, uint32_t n_tiles) {
    q8t_convert_tiles(Q8_FORM_B, dst, slots, n_tiles);
}
