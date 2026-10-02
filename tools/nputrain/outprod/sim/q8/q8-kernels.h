// Per-tile HVX kernels of the Q8_0 OUT_PROD prototypes (nputrain N4, hexagon-sim only; not in the DSP library).
//
// Tandem's Q8_0 weight repack (ggml-hexagon.cpp repack_q8_0_tiled): tiles of 32 out rows x 32 in columns, 1088 B:
// int8 quant of W[out = ct*32 + row][in = kt*32 + 2cp + j] at byte cp*64 + 2*row + j, then the 32 fp16 scales (one per
// out row) at +1024; tiles ordered [out-tile ct][in-tile kt], kt fastest. In VTCM a tile sits in a 1152-byte slot.
//
//   q8k_dequant_fwd      the forward's per-tile dequant (copy of dequantize_tiled_weight_to_fp16_task_q8_0's loop body,
//                        hmx-mm-kernels-tiled.h:434-507, same intrinsics in the same order). Output element (in, out)
//                        at halfword (in>>1)*64 + 2*out + (in&1): the forward's HMX weight tile (k = in, n = out), and
//                        element for element the HMX activation tile of W^T (rows = in, k = out): formulation (b).
//   q8n_dequant_tr_a1    formulation (a), code-reading design: forward dequant + 16x16 dword transpose + mid swap
//   q8n_dequant_tr_a2    formulation (a), vsxt widening + one scale vector + 5 vshuff stages
//                        both output element (in, out) at halfword (out>>1)*64 + 2*in + (out&1): the HMX weight tile of
//                        W with k = out, n = in, i.e. OUT_PROD's B operand. Same per-element arithmetic as the forward
//                        (Vh -> Vhf, qf16 multiply by the row scale, qf16 -> hf), so the fp16 values are bit-identical.
//   q8n_tile_transpose_f16  formulation (b): fp16 tile [r-pair][c][2] -> [c-pair][r][2] (dY tiles, HMX output tiles)
#ifndef Q8_KERNELS_H
#define Q8_KERNELS_H

#include <stdint.h>
#include "hvx-base.h"

#include "q8-networks.h"

#define Q8_TILE_BYTES   1088u  // repacked Q8_0 tile
#define Q8_TILE_SLOT    1152u  // VTCM slot (128-byte aligned), as the forward's aligned_tile_size
#define Q8_TILE_ELMS    1024u  // fp16 elements of a 32 x 32 tile

static inline void q8k_dequant_fwd(__fp16 * restrict dst_ptr, const uint8_t * restrict tile_src) {
    HVX_Vector v_sc = hvx_vmem(tile_src + 1024);
    HVX_Vector v_scale_duplicated = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

    // Load groups 0-3 in parallel
    HVX_Vector vq0 = hvx_vmem(tile_src + 0 * 128);
    HVX_Vector vq1 = hvx_vmem(tile_src + 1 * 128);
    HVX_Vector vq2 = hvx_vmem(tile_src + 2 * 128);
    HVX_Vector vq3 = hvx_vmem(tile_src + 3 * 128);

    HVX_VectorPair vp_int16_0 = Q6_Wh_vunpack_Vb(vq0);
    HVX_VectorPair vp_int16_1 = Q6_Wh_vunpack_Vb(vq1);
    HVX_VectorPair vp_int16_2 = Q6_Wh_vunpack_Vb(vq2);
    HVX_VectorPair vp_int16_3 = Q6_Wh_vunpack_Vb(vq3);

    // Load groups 4-7 in parallel
    HVX_Vector vq4 = hvx_vmem(tile_src + 4 * 128);
    HVX_Vector vq5 = hvx_vmem(tile_src + 5 * 128);
    HVX_Vector vq6 = hvx_vmem(tile_src + 6 * 128);
    HVX_Vector vq7 = hvx_vmem(tile_src + 7 * 128);

    HVX_VectorPair vp_int16_4 = Q6_Wh_vunpack_Vb(vq4);
    HVX_VectorPair vp_int16_5 = Q6_Wh_vunpack_Vb(vq5);
    HVX_VectorPair vp_int16_6 = Q6_Wh_vunpack_Vb(vq6);
    HVX_VectorPair vp_int16_7 = Q6_Wh_vunpack_Vb(vq7);

    // Convert and scale multiply for groups 0-3
    HVX_Vector v_grp0_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_0)), v_scale_duplicated));
    HVX_Vector v_grp0_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_0)), v_scale_duplicated));
    HVX_Vector v_grp1_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_1)), v_scale_duplicated));
    HVX_Vector v_grp1_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_1)), v_scale_duplicated));
    HVX_Vector v_grp2_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_2)), v_scale_duplicated));
    HVX_Vector v_grp2_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_2)), v_scale_duplicated));
    HVX_Vector v_grp3_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_3)), v_scale_duplicated));
    HVX_Vector v_grp3_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_3)), v_scale_duplicated));

    // Store groups 0-3
    hvx_vmem(dst_ptr +  0 * 64) = v_grp0_0;
    hvx_vmem(dst_ptr +  1 * 64) = v_grp0_1;
    hvx_vmem(dst_ptr +  2 * 64) = v_grp1_0;
    hvx_vmem(dst_ptr +  3 * 64) = v_grp1_1;
    hvx_vmem(dst_ptr +  4 * 64) = v_grp2_0;
    hvx_vmem(dst_ptr +  5 * 64) = v_grp2_1;
    hvx_vmem(dst_ptr +  6 * 64) = v_grp3_0;
    hvx_vmem(dst_ptr +  7 * 64) = v_grp3_1;

    // Convert and scale multiply for groups 4-7
    HVX_Vector v_grp4_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_4)), v_scale_duplicated));
    HVX_Vector v_grp4_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_4)), v_scale_duplicated));
    HVX_Vector v_grp5_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_5)), v_scale_duplicated));
    HVX_Vector v_grp5_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_5)), v_scale_duplicated));
    HVX_Vector v_grp6_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_6)), v_scale_duplicated));
    HVX_Vector v_grp6_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_6)), v_scale_duplicated));
    HVX_Vector v_grp7_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_7)), v_scale_duplicated));
    HVX_Vector v_grp7_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_7)), v_scale_duplicated));

    // Store groups 4-7
    hvx_vmem(dst_ptr +  8 * 64) = v_grp4_0;
    hvx_vmem(dst_ptr +  9 * 64) = v_grp4_1;
    hvx_vmem(dst_ptr + 10 * 64) = v_grp5_0;
    hvx_vmem(dst_ptr + 11 * 64) = v_grp5_1;
    hvx_vmem(dst_ptr + 12 * 64) = v_grp6_0;
    hvx_vmem(dst_ptr + 13 * 64) = v_grp6_1;
    hvx_vmem(dst_ptr + 14 * 64) = v_grp7_0;
    hvx_vmem(dst_ptr + 15 * 64) = v_grp7_1;
}

// Formulations
enum q8_form {
    Q8_FORM_A1 = 1,  // (a) dY = HMX activation, W tiles dequantized and transposed (code-reading network)
    Q8_FORM_A2 = 2,  // (a) same, vsxt network
    Q8_FORM_B  = 3,  // (b) W^T = HMX activation (forward dequant as is), dY = HMX weight (transposed tiles), output
                     //     tiles transposed back
};

static inline const char * q8_form_name(int f) {
    return f == Q8_FORM_A1 ? "a1" : f == Q8_FORM_A2 ? "a2" : f == Q8_FORM_B ? "b" : "?";
}

// One W tile (VTCM slot) -> the fp16 tile the formulation feeds HMX
static inline void q8k_convert_w_tile(int form, __fp16 * restrict dst, const uint8_t * restrict src) {
    if (form == Q8_FORM_A1) {
        q8n_dequant_tr_a1(dst, src);
    } else if (form == Q8_FORM_A2) {
        q8n_dequant_tr_a2(dst, src);
    } else {
        q8k_dequant_fwd(dst, src);
    }
}

#endif
