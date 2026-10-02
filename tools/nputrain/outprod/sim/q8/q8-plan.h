// VTCM layout, plan solver and time model of the Q8_0 OUT_PROD prototypes (nputrain N4). Plain C: used by the
// hexagon-sim prototypes (q8proto.c) and natively by the plan table (q8_plan_table.c).
//
// Shapes: W [K = out][N = in] in Tandem's Q8_0 tiles (1088 B, [out-tile][in-tile]); dY [M][K] f32; dX [M][N] f32.
// A plan is (S, mc, nc): K split into S segments of ks = K / S rows (multiples of 32), M blocks of mc rows, N chunks of
// nc columns (multiples of 32). The VTCM layout is the same for both formulations:
//   (a) act = dY tiles [mc/32][ks/32] (HMX activation), wtile = W tiles [nc/32][ks/32] (HMX weight, transposed dequant)
//   (b) act = dY tiles [mc/32][ks/32] (HMX weight, transposed in place), wtile = W^T tiles [nc/32][ks/32] (HMX activation,
//       forward dequant), out = HMX output tiles written [t-tile][in-tile] and transposed in place before the store
//   Group A (persistent per pass): HMX column scales, act tiles
//   Group B (per N chunk, double-buffered): raw Q8_0 tile columns [nc/32][ks/32] x 1152 B, fp16 W tiles, fp16 out tiles
//   Group C (dY f32 DMA staging) overlaps group B (used only at the start of a pass), as in the F16 OUT_PROD
// Weight DMA: one 2D descriptor per in-tile column of the chunk: ks/32 rows of 1088 B, source stride (N/32)*1088,
// destination stride 1152 (24-bit strides on v75+: N <= 15420 x 32). Two chunks in flight: nc/32 <= Q8P_MAX_COLS.
#ifndef Q8_PLAN_H
#define Q8_PLAN_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define Q8P_TILE        32u
#define Q8P_TILE_F16    2048u    // fp16 32x32 tile
#define Q8P_TILE_Q8     1088u    // repacked Q8_0 tile in DDR
#define Q8P_SLOT_Q8     1152u    // its VTCM slot
#define Q8P_MAX_SPLIT   8u
#define Q8P_MAX_COLS    64u      // in-tile columns per chunk (descriptors per chunk); 2 chunks in flight of a 256 ring
#define Q8P_ACT_ROWS    4u

static inline size_t q8p_align(size_t x, size_t a) { return (x + a - 1) / a * a; }
static inline size_t q8p_min(size_t a, size_t b) { return a < b ? a : b; }
static inline size_t q8p_max(size_t a, size_t b) { return a > b ? a : b; }

struct q8p_layout {
    size_t off_scales, off_act, off_act_f32, off_raw[2], off_wtile[2], off_out[2];
    size_t act_bytes, act_f32_bytes, raw_bytes, wtile_bytes, out_bytes, total_bytes;
};

static inline bool q8p_layout_build(struct q8p_layout * L, uint32_t ks, uint32_t mc, uint32_t nc, uint32_t act_threads) {
    if (!ks || !mc || !nc || !act_threads || ks % Q8P_TILE || mc % Q8P_TILE || nc % Q8P_TILE || nc / Q8P_TILE > Q8P_MAX_COLS) {
        return false;
    }
    L->act_bytes   = q8p_align((size_t) mc * ks * 2, Q8P_TILE_F16);
    L->raw_bytes   = q8p_align((size_t) (nc / Q8P_TILE) * (ks / Q8P_TILE) * Q8P_SLOT_Q8, Q8P_TILE_F16);
    L->wtile_bytes = q8p_align((size_t) nc * ks * 2, Q8P_TILE_F16);
    L->out_bytes   = q8p_align((size_t) mc * nc * 2, Q8P_TILE_F16);
    size_t off = 0;
    L->off_scales = off; off += Q8P_TILE_F16;
    L->off_act    = off; off += L->act_bytes;
    const size_t off_b = off;
    L->off_raw[0]   = off; off += L->raw_bytes;
    L->off_raw[1]   = off; off += L->raw_bytes;
    L->off_wtile[0] = off; off += L->wtile_bytes;
    L->off_wtile[1] = off; off += L->wtile_bytes;
    L->off_out[0]   = off; off += L->out_bytes;
    L->off_out[1]   = off; off += L->out_bytes;
    const size_t group_b = off - off_b;
    const size_t min_f32 = q8p_align((size_t) act_threads * Q8P_ACT_ROWS * ks * 4, 128);
    const size_t max_f32 = (size_t) act_threads * 64 * ks * 4;
    L->act_f32_bytes = q8p_align(q8p_min(max_f32, q8p_max(min_f32, group_b)), 128);
    L->off_act_f32   = off_b;
    L->total_bytes   = off_b + q8p_max(group_b, L->act_f32_bytes);
    return true;
}

// Device cost of one item (ns, whole HTP: HVX costs already divided by the thread count)
struct q8p_cost {
    double dma_w_tile;   // one Q8_0 tile (1088 B) of weight DMA
    double hmx_tile;     // one 32x32x32 fp16 tile multiply-accumulate
    double w_tile;       // one W tile conversion (formulation-specific)
    double out_tile;     // one output tile store, plain (S = 1)
    double out_tile_acc; // one output tile store with flags / f32 accumulate (S > 1)
    double act_tile;     // one dY tile: f32 -> fp16 (+ transpose for (b)) and its f32 DMA
    double pass;         // per pass (M block x K segment): thread dispatch, prologue barriers
    double chunk;        // per N chunk: thread dispatches and queue round trips
};

// Pipeline model per pass: prologue (first window's DMA + conversion), steady chunks max(DMA, HMX, HVX conversion +
// store of the previous chunk), epilogue (last HMX + last store); passes run one after the other.
static inline double q8p_est_ns(const struct q8p_cost * c, uint32_t K, uint32_t N, uint32_t M, uint32_t S, uint32_t mc,
                                uint32_t nc) {
    const uint32_t ks  = K / S, kt = ks / Q8P_TILE;
    const uint32_t nch = (N + nc - 1) / nc;
    double t = 0;
    for (uint32_t m0 = 0; m0 < M; m0 += mc) {
        const uint32_t rows = (M - m0) < mc ? (M - m0) : mc;
        const uint32_t mt   = (rows + Q8P_TILE - 1) / Q8P_TILE;
        for (uint32_t s = 0; s < S; s++) {
            t += c->pass + (double) mt * kt * c->act_tile;
            const double out_t = S == 1 ? c->out_tile : c->out_tile_acc;
            for (uint32_t i = 0; i < nch; i++) {
                const uint32_t ct   = ((i + 1) * nc <= N ? nc : N - i * nc) / Q8P_TILE;
                const double   dma  = (double) ct * kt * c->dma_w_tile;
                const double   hmx  = (double) mt * ct * kt * c->hmx_tile;
                const double   conv = (double) ct * kt * c->w_tile;
                const double   st   = (double) mt * ct * out_t;
                if (i == 0) {
                    t += dma + conv;  // prologue
                }
                double step = dma > hmx ? dma : hmx;
                step = step > conv + (i ? st : 0) ? step : conv + (i ? st : 0);
                t += step + c->chunk;
                if (i + 1 == nch) {
                    t += st;  // epilogue: last store (its HMX is in the step)
                }
            }
        }
    }
    return t;
}

// Search S in {1, 2, 4, 8}, nc (multiples of 32, descending, <= 64 tiles), the largest fitting mc for each; lowest
// estimate wins. Forced values (> 0) restrict the search. Returns false if nothing fits.
static inline bool q8p_solve(const struct q8p_cost * c, uint32_t K, uint32_t N, uint32_t M, uint32_t act_threads,
                             size_t budget, uint32_t s_force, uint32_t mc_force, uint32_t nc_force, uint32_t * s_out,
                             uint32_t * mc_out, uint32_t * nc_out, size_t * vtcm_out, double * est_out) {
    if (!K || !N || !M || K % Q8P_TILE || N % Q8P_TILE) {
        return false;
    }
    const uint32_t m_pad = (uint32_t) q8p_align(M, Q8P_TILE);
    double   best = 1e300;
    uint32_t bs = 0, bmc = 0, bnc = 0;
    size_t   bv = 0;
    for (uint32_t s = 1; s <= Q8P_MAX_SPLIT; s *= 2) {
        if (K % s || (K / s) % Q8P_TILE || (s_force && s != s_force)) {
            continue;
        }
        const uint32_t ks = K / s;
        for (uint32_t nc = (uint32_t) q8p_min(N, Q8P_MAX_COLS * Q8P_TILE); nc >= Q8P_TILE; nc -= Q8P_TILE) {
            if (nc_force && nc != nc_force) {
                continue;
            }
            struct q8p_layout L;
            if (!q8p_layout_build(&L, ks, Q8P_TILE, nc, act_threads) || L.total_bytes > budget) {
                continue;
            }
            uint32_t lo = 1, hi = m_pad / Q8P_TILE;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo + 1) / 2;
                if (q8p_layout_build(&L, ks, mid * Q8P_TILE, nc, act_threads) && L.total_bytes <= budget) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            uint32_t mc = lo * Q8P_TILE;
            if (mc_force) {
                if (mc_force > mc) {
                    continue;
                }
                mc = mc_force;
            }
            q8p_layout_build(&L, ks, mc, nc, act_threads);
            const double t = q8p_est_ns(c, K, N, M, s, mc, nc);
            if (t < best * (1 - 1e-9)) {
                best = t; bs = s; bmc = mc; bnc = nc; bv = L.total_bytes;
            }
        }
    }
    if (!bs) {
        return false;
    }
    *s_out = bs; *mc_out = bmc; *nc_out = bnc; *vtcm_out = bv;
    if (est_out) {
        *est_out = best;
    }
    return true;
}

#endif
