// hexagon-sim harness for the Q8_0 OUT_PROD op (nputrain N4): the real op_out_prod (htp/outprod-ops.c, compiled with the
// DSP flags, see run_q8op.sh) with kernel params from htp_outprod_make_params(HTP_TYPE_Q8_0, ...) and W in Tandem's
// repacked tiles (gen-q8.h), as the host sends it (type Q8_0, flag HTP_TENSOR_REPACK, nb = [34, N/32 * 34]).
//   N. the op's fp16 tile transpose (outprod_tile_transpose_f16) vs a C model, out of place and in place (twice in place
//      = identity), and its threaded form
//   D. the op's per-tile dequant (outprod_q8_dequant_tile) on every tile of real-shaped Q8_0 tensors, single and
//      threaded: bit-identical to the prototype's forward copy (q8k_dequant_fwd; both are token copies of the forward
//      helper, check_op_copies.py / check_fwd_copy.py), and vs IEEE fp16(q*d) (report only)
//   O. one-hot dY rows (out indices on tile edges and random): dX[t][:] must be exactly the forward-dequantized row o_t
//      of W, for S = 1 and 2 and narrow / wide N chunks
//   F. K-split saturation flags on the Q8_0 path (W = 1.0 from q = 1, d = 1.0): exact values, as the F16 harness
//   E. the whole op on real shapes (attention k/v, o, q; MLP gate/up, down): canaries around dX, no non-finite outputs,
//      bit-identity across thread counts, N chunkings, M blocks, padded strides and repeats at the same K split, and with
//      the prototype of formulation (b) (q8proto_out_prod, same plan); probe modes (incl. 4, the activation path only)
//      and rejected kernel params or tensor descriptors (bad magic, plan mismatch, small VTCM, bad split, fastdiv skew,
//      unaligned VTCM, no REPACK flag, kernel/weight type mismatch, F16 row stride, bad N chunk, short W) leave dX
//      untouched; stale DMA descriptors left in the queues before the call are flushed and the output is unchanged;
//      edge shapes (the review's cases): an odd number of in tiles (N = 2592, 81 tiles), M blocks with a K split, S = 8,
//      K = 32, and N = 6176 (193 tiles: three full 64-descriptor chunks and one of 1); outputs go to out-<case>.bin and
//      cases.txt for the native checker (check.c: fp64 reference on the exact q * d, NMSE gate 1e-6, worst token row
//      1e-5, zero rows exact)
// The simulator runs worker-pool tasks and HMX jobs one after the other (stubs below): it checks values, thread splits and
// chunkings, not concurrency (the device test's GGML_HEXAGON_NHVX hash comparison does that).
// usage (in the VM, see run_q8op.sh): hexagon-sim -mv81nb_1 q8op -- <quick|full> <n_threads>
#include <hexagon_standalone.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp-ctx.h"
#include "htp-ops.h"
#include "hmx-queue.h"
#include "hmx-utils.h"
#include "work-queue.h"
#include "dma-queue.h"
#include "outprod-ops.h"
#include "gen-q8.h"

int  op_out_prod(struct htp_ops_context * octx);
void t_op_dequant_tiles(__fp16 * dst, const uint8_t * slots, uint32_t n_tiles);
void t_op_transpose_tiles(__fp16 * dst, const __fp16 * src, uint32_t n_tiles);
void t_op_tr_threaded(struct htp_context * ctx, __fp16 * tiles, uint32_t n_tiles, uint32_t n_threads);
void t_op_wconv_threaded(struct htp_context * ctx, __fp16 * dst, const uint8_t * slots, uint32_t n_tiles,
                         uint32_t n_threads);
void t_proto_dequant_tiles(__fp16 * dst, const uint8_t * slots, uint32_t n_tiles);

struct q8proto_args {  // as q8proto.c
    int             form;
    const uint8_t * w;
    const float *   dy;
    float *         dx;
    uint32_t        k, n, m, act_stride, dst_stride;
    uint32_t        s, mc, nc;
    uint32_t        n_threads, act_threads;
};
int q8proto_out_prod(struct htp_context * ctx, const struct q8proto_args * a);
#define PROTO_FORM_B 3

// ---------------------------------------------------------------------------------------------------------------------
// Stubs for the QuRT / HAP services (as ../main.c): worker-pool tasks run one after the other, HMX jobs run at push.

bool work_queue_run_async(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    (void) q;
    for (unsigned int i = 0; i < n; i++) {
        func(n, i, data);
    }
    return true;
}

int qurt_futex_wake(void * lock, int n_to_wake) {
    (void) n_to_wake;
    struct hmx_queue_s * q  = (struct hmx_queue_s *) ((uint8_t *) lock - offsetof(struct hmx_queue_s, seqn));
    unsigned int         ir = atomic_load(&q->idx_read);
    while (ir != atomic_load(&q->idx_write)) {
        struct hmx_queue_desc * d = &q->desc[ir];
        if (!atomic_load(&d->done)) {
            const uintptr_t sig = (uintptr_t) d->func;
            if (sig > HMX_QUEUE_KILL) {
                d->func(d->data);
            }
            atomic_fetch_add(&d->done, 1);
        }
        ir = (ir + 1) & q->idx_mask;
        atomic_store(&q->idx_read, ir);
    }
    return 0;
}

void HAP_debug_v2(int level, const char * file, int line, const char * format, ...) {
    va_list ap;
    va_start(ap, format);
    printf("  [farf %d %s:%d] ", level, file, line);
    vprintf(format, ap);
    printf("\n");
    va_end(ap);
}

// ---------------------------------------------------------------------------------------------------------------------

#define CANARY 0x7fc0deadu
#define MAXQ   10

static uint8_t *               g_vtcm;
static size_t                  g_vtcm_total;
static struct htp_context *    g_ctx;
static dma_queue *             g_dmaq[MAXQ];
static struct hmx_queue_s      g_hq;
static struct htp_thread_trace g_dma_trace[MAXQ];
static struct hmx_queue_desc   g_hq_desc[16] __attribute__((aligned(128)));
static FILE *                  g_cases;
static uint64_t                g_fail;

static void * a_raw[64];
static int    a_n;

static void * aalloc(size_t n) {
    uint8_t * p = (uint8_t *) malloc(n + 256);
    if (!p || a_n >= 64) {
        printf("out of memory (%u bytes)\n", (unsigned) n);
        exit(2);
    }
    a_raw[a_n++] = p;
    return (void *) (((uintptr_t) p + 255) & ~(uintptr_t) 127);
}

static void afree_to(int n) {
    while (a_n > n) {
        free(a_raw[--a_n]);
    }
}

static uint64_t cycles(void) {
    uint64_t c;
    asm volatile("%0 = c15:14" : "=r"(c));
    return c;
}

static void setup_ctx(uint32_t n_threads, size_t vtcm_budget) {
    memset(g_ctx, 0, sizeof(*g_ctx));
    g_ctx->vtcm_base     = g_vtcm;
    g_ctx->vtcm_size     = vtcm_budget;
    g_ctx->n_threads     = n_threads;
    g_ctx->n_threads_div = init_fastdiv_values(n_threads);
    for (uint32_t i = 0; i < MAXQ; i++) {
        g_ctx->dma[i] = g_dmaq[i];
    }
    g_ctx->work_queue  = (work_queue_t) (uintptr_t) 0x10;  // never dereferenced (stub above)
    g_ctx->hmx_queue   = &g_hq;
    g_ctx->hmx_enabled = true;
}

static uint16_t f32_to_f16_rne(uint32_t x) {  // as ../main.c
    const uint32_t s = (x >> 16) & 0x8000;
    const uint32_t a = x & 0x7fffffff;
    if (a >= 0x7f800000) {
        return (uint16_t) (s | 0x7c00 | (a > 0x7f800000 ? 0x200 : 0));
    }
    if (a >= 0x477ff000) {
        return (uint16_t) (s | 0x7c00);
    }
    if (a >= 0x38800000) {
        uint32_t m = a - 0x38000000;
        uint32_t r = (m >> 13) + (((m >> 12) & 1) & (((m & 0xfff) != 0) | ((m >> 13) & 1)));
        return (uint16_t) (s | r);
    }
    const uint32_t e = a >> 23;
    if (e < 102) {
        return (uint16_t) s;
    }
    const uint32_t mant  = (a & 0x7fffff) | 0x800000;
    const uint32_t shift = 126 - e;
    uint32_t       q     = mant >> shift;
    const uint32_t rem   = mant & ((1u << shift) - 1);
    const uint32_t half  = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) {
        q++;
    }
    return (uint16_t) (s | q);
}

static float h2f(uint16_t h) {
    __fp16 x;
    memcpy(&x, &h, 2);
    return (float) x;
}

static uint32_t fbits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

// positions inside a 32 x 32 fp16 tile: element (r, c) in the source layout and in the transposed layout
static inline uint32_t pos_src(uint32_t r, uint32_t c) { return (r >> 1) * 64 + 2 * c + (r & 1); }
static inline uint32_t pos_tr(uint32_t r, uint32_t c) { return (c >> 1) * 64 + 2 * r + (c & 1); }

// repacked Q8_0 W [K/32][N/32] tiles of 1088 B (DDR)
static uint8_t * make_w(uint32_t K, uint32_t N, uint32_t seed) {
    uint8_t * w = (uint8_t *) aalloc((size_t) (K / 32) * (N / 32) * HTP_OUTPROD_Q8_TILE_BYTES);
    for (uint32_t ct = 0; ct < K / 32; ct++) {
        for (uint32_t kt = 0; kt < N / 32; kt++) {
            genq8_fill_tile(w + ((size_t) ct * (N / 32) + kt) * HTP_OUTPROD_Q8_TILE_BYTES, seed, ct, kt);
        }
    }
    return w;
}

// forward-dequantized W as fp16 [K][N] row-major, through the op's dequant (= the forward's)
static uint16_t * dequant_rowmajor(const uint8_t * w, uint32_t K, uint32_t N) {
    uint16_t *     wr   = (uint16_t *) aalloc((size_t) K * N * 2);
    uint8_t *      slot = g_vtcm;  // 64 slots
    uint16_t *     out  = (uint16_t *) (g_vtcm + 64 * HTP_OUTPROD_Q8_SLOT_BYTES + 2048);
    const uint32_t nt   = (K / 32) * (N / 32);
    for (uint32_t t0 = 0; t0 < nt; t0 += 64) {
        const uint32_t cnt = nt - t0 < 64 ? nt - t0 : 64;
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(slot + j * HTP_OUTPROD_Q8_SLOT_BYTES, w + (size_t) (t0 + j) * HTP_OUTPROD_Q8_TILE_BYTES,
                   HTP_OUTPROD_Q8_TILE_BYTES);
        }
        t_op_dequant_tiles((__fp16 *) out, slot, cnt);
        for (uint32_t j = 0; j < cnt; j++) {
            const uint32_t ct = (t0 + j) / (N / 32), kt = (t0 + j) % (N / 32);
            for (uint32_t ro = 0; ro < 32; ro++) {
                for (uint32_t ci = 0; ci < 32; ci++) {  // element (in = ci, out = ro) at pos_src(ci, ro)
                    wr[(size_t) (ct * 32 + ro) * N + kt * 32 + ci] = out[j * 1024 + pos_src(ci, ro)];
                }
            }
        }
    }
    return wr;
}

// tensor descriptors as the host sends them, and one call of the real op
static void make_tensors(struct htp_tensor * t0, struct htp_tensor * t1, struct htp_tensor * td, const uint8_t * w,
                         const void * dy, void * dx, uint32_t K, uint32_t N, uint32_t M, uint32_t act_stride,
                         uint32_t dst_stride) {
    memset(t0, 0, sizeof(*t0));
    memset(t1, 0, sizeof(*t1));
    memset(td, 0, sizeof(*td));
    const uint32_t row = N / 32 * HTP_OUTPROD_Q8_BLOCK_BYTES;
    t0->data  = (uint64_t) (uintptr_t) w;
    t0->size  = K * row;
    t0->type  = HTP_TYPE_Q8_0;
    t0->flags = HTP_TENSOR_WEIGHT | HTP_TENSOR_REPACK;
    t0->ne[0] = N; t0->ne[1] = K; t0->ne[2] = 1; t0->ne[3] = 1;
    t0->nb[0] = HTP_OUTPROD_Q8_BLOCK_BYTES; t0->nb[1] = row; t0->nb[2] = row * K; t0->nb[3] = row * K;
    t1->data  = (uint64_t) (uintptr_t) dy;
    t1->size  = M * act_stride * 4;
    t1->type  = HTP_TYPE_F32;
    t1->ne[0] = M; t1->ne[1] = K; t1->ne[2] = 1; t1->ne[3] = 1;
    t1->nb[0] = act_stride * 4; t1->nb[1] = 4; t1->nb[2] = M * act_stride * 4; t1->nb[3] = M * act_stride * 4;
    td->data  = (uint64_t) (uintptr_t) dx;
    td->size  = M * dst_stride * 4;
    td->type  = HTP_TYPE_F32;
    td->ne[0] = N; td->ne[1] = M; td->ne[2] = 1; td->ne[3] = 1;
    td->nb[0] = 4; td->nb[1] = dst_stride * 4; td->nb[2] = M * dst_stride * 4; td->nb[3] = M * dst_stride * 4;
}

static int run_op(const struct htp_outprod_kernel_params * kp, struct htp_tensor * t0, struct htp_tensor * t1,
                  struct htp_tensor * td) {
    struct htp_ops_context * octx = &g_ctx->octx;
    memset(octx, 0, sizeof(*octx));
    octx->ctx           = g_ctx;
    octx->op            = HTP_OP_OUT_PROD;
    octx->n_threads     = g_ctx->n_threads;
    octx->n_threads_div = g_ctx->n_threads_div;
    memcpy(octx->kernel_params, kp, sizeof(*kp));
    octx->src[0] = t0;
    octx->src[1] = t1;
    octx->dst    = td;
    return op_out_prod(octx);
}

// plan + call: 0 on success, -1000 if no plan
static int call_q8(const uint8_t * w, const float * dy, uint32_t act_stride, float * dx, uint32_t dst_stride, uint32_t K,
                   uint32_t N, uint32_t M, uint32_t nthr, size_t budget, int probe, uint32_t nc_force, uint32_t ks_force,
                   struct htp_outprod_kernel_params * kp) {
    const int pr = htp_outprod_make_params(kp, HTP_TYPE_Q8_0, K, N, M, N / 32 * HTP_OUTPROD_Q8_BLOCK_BYTES, act_stride,
                                           dst_stride, nthr, budget, probe, nc_force, ks_force);
    if (pr != HTP_OUTPROD_OK) {
        printf("  plan rejected: %s (K %u N %u M %u nc %u ks %u)\n", htp_outprod_reject_str(pr), K, N, M, nc_force, ks_force);
        return -1000;
    }
    setup_ctx(nthr, budget);
    struct htp_tensor t0, t1, td;
    make_tensors(&t0, &t1, &td, w, dy, dx, K, N, M, act_stride, dst_stride);
    return run_op(kp, &t0, &t1, &td);
}

// ---------------------------------------------------------------------------------------------------------------------
// N. tile transpose network

static void test_network(uint32_t nthr) {
    uint16_t *     src = (uint16_t *) g_vtcm;
    uint16_t *     dst = (uint16_t *) (g_vtcm + 16 * 2048);
    const uint32_t nt  = 16;
    for (uint32_t j = 0; j < nt * 1024; j++) {
        src[j] = (uint16_t) gen_fmix(j * 2654435761u + 17);
    }
    t_op_transpose_tiles((__fp16 *) dst, (const __fp16 *) src, nt);
    uint64_t bad = 0;
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t r = 0; r < 32; r++) {
            for (uint32_t c = 0; c < 32; c++) {
                if (dst[t * 1024 + pos_tr(r, c)] != src[t * 1024 + pos_src(r, c)]) {
                    if (bad < 4) {
                        printf("  transpose mismatch tile %u r %u c %u\n", t, r, c);
                    }
                    bad++;
                }
            }
        }
    }
    memcpy(dst, src, nt * 2048);
    t_op_transpose_tiles((__fp16 *) dst, (const __fp16 *) dst, nt);
    t_op_transpose_tiles((__fp16 *) dst, (const __fp16 *) dst, nt);
    const bool back = !memcmp(dst, src, nt * 2048);
    // threaded in place (13 tiles over the thread split) vs single-thread out of place
    uint16_t * ref = (uint16_t *) (g_vtcm + 32 * 2048);
    t_op_transpose_tiles((__fp16 *) ref, (const __fp16 *) src, 13);
    memcpy(dst, src, 13 * 2048);
    setup_ctx(nthr, g_vtcm_total);
    t_op_tr_threaded(g_ctx, (__fp16 *) dst, 13, nthr);
    const bool thr_same = !memcmp(dst, ref, 13 * 2048);
    printf("N tile transpose: %llu mismatches of %u; in place twice = identity: %s; threaded (%u) = single: %s -> %s\n",
           (unsigned long long) bad, nt * 1024, back ? "yes" : "NO", nthr, thr_same ? "yes" : "NO",
           (bad || !back || !thr_same) ? "FAIL" : "ok");
    g_fail += (bad != 0 || !back || !thr_same);
}

// ---------------------------------------------------------------------------------------------------------------------
// D. per-tile dequant on every tile of a tensor

static void test_dequant(const char * name, uint32_t K, uint32_t N, uint32_t seed, uint32_t nthr) {
    const int      mark = a_n;
    uint8_t *      w    = make_w(K, N, seed);
    uint8_t *      slot = g_vtcm;
    uint16_t *     f    = (uint16_t *) (g_vtcm + 64 * HTP_OUTPROD_Q8_SLOT_BYTES + 2048);
    uint16_t *     p    = f + 64 * 1024;
    uint16_t *     g    = p + 64 * 1024;
    const uint32_t nt   = (K / 32) * (N / 32);
    uint64_t       ieee_diff = 0, ieee_diff_sub = 0, bad_proto = 0, bad_thr = 0, shown = 0;
    setup_ctx(nthr, g_vtcm_total);
    for (uint32_t t0 = 0; t0 < nt; t0 += 64) {
        const uint32_t cnt = nt - t0 < 64 ? nt - t0 : 64;
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(slot + j * HTP_OUTPROD_Q8_SLOT_BYTES, w + (size_t) (t0 + j) * HTP_OUTPROD_Q8_TILE_BYTES,
                   HTP_OUTPROD_Q8_TILE_BYTES);
        }
        t_op_dequant_tiles((__fp16 *) f, slot, cnt);
        t_proto_dequant_tiles((__fp16 *) p, slot, cnt);
        t_op_wconv_threaded(g_ctx, (__fp16 *) g, slot, cnt, nthr);
        bad_proto += memcmp(f, p, (size_t) cnt * 2048) != 0;
        bad_thr += memcmp(f, g, (size_t) cnt * 2048) != 0;
        for (uint32_t j = 0; j < cnt; j++) {
            const uint32_t ct = (t0 + j) / (N / 32), kt = (t0 + j) % (N / 32);
            for (uint32_t ro = 0; ro < 32; ro++) {
                const uint32_t o  = ct * 32 + ro;
                const uint16_t db = genq8_d_bits(seed, o, kt);
                for (uint32_t ci = 0; ci < 32; ci++) {
                    const uint32_t i  = kt * 32 + ci;
                    const uint16_t fv = f[j * 1024 + pos_src(ci, ro)];
                    const float    pr = (float) genq8_q(seed, o, i) * h2f(db);  // exact in f32
                    const uint16_t iv = f32_to_f16_rne(fbits(pr));
                    if (fv != iv && !((fv & 0x7fff) == 0 && (iv & 0x7fff) == 0)) {
                        ieee_diff++;
                        if ((iv & 0x7c00) == 0) {
                            ieee_diff_sub++;
                        }
                        if (shown < 2) {
                            printf("  dequant vs ieee: o %u i %u q %d d %04x: hvx %04x ieee %04x\n", o, i,
                                   (int) genq8_q(seed, o, i), db, fv, iv);
                            shown++;
                        }
                    }
                }
            }
        }
    }
    printf("D %-6s K %u N %u (%u tiles): op dequant vs prototype forward copy: %llu blocks of 64 tiles differ; threaded "
           "(%u) vs single: %llu differ; vs IEEE fp16(q*d): %llu differ (%llu subnormal, report only) -> %s\n",
           name, K, N, nt, (unsigned long long) bad_proto, nthr, (unsigned long long) bad_thr,
           (unsigned long long) ieee_diff, (unsigned long long) ieee_diff_sub, (bad_proto || bad_thr) ? "FAIL" : "ok");
    g_fail += (bad_proto || bad_thr);
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// O. one-hot rows of dY

static void test_onehot(uint32_t K, uint32_t N, uint32_t nthr) {
    const uint32_t seed = 5, M = 40;
    const int      mark = a_n;
    uint8_t *      w    = make_w(K, N, seed);
    uint16_t *     wr   = dequant_rowmajor(w, K, N);
    float *        dy   = (float *) aalloc((size_t) M * K * 4);
    float *        dx   = (float *) aalloc((size_t) M * N * 4);
    uint32_t       ot[40];
    for (uint32_t t = 0; t < M; t++) {
        static const uint32_t fixed[8] = { 0, 1, 2, 31, 32, 33, 63, 64 };
        ot[t] = t < 8 ? fixed[t] : (t == 8 ? K - 1 : (t == 9 ? K - 32 : gen_fmix(t * 7919u) % K));
        memset(dy + (size_t) t * K, 0, K * 4);
        dy[(size_t) t * K + ot[t]] = 1.0f;
    }
    //                       S  nc
    static const uint32_t runs[4][2] = { { 1, 0 }, { 2, 0 }, { 1, 32 }, { 2, 2048 } };
    for (int r = 0; r < 4; r++) {
        memset(dx, 0x55, (size_t) M * N * 4);
        struct htp_outprod_kernel_params kp;
        const uint32_t nc = runs[r][1] > N ? 0 : runs[r][1];
        const int      st = call_q8(w, dy, K, dx, N, K, N, M, nthr, g_vtcm_total, 0, nc, runs[r][0], &kp);
        uint64_t       bad = 0;
        for (uint32_t t = 0; t < M; t++) {
            for (uint32_t i = 0; i < N; i++) {
                const float want = h2f(wr[(size_t) ot[t] * N + i]);
                if (!(dx[(size_t) t * N + i] == want)) {  // exact value (HMX gives +0 for a -0 weight)
                    if (bad < 3) {
                        printf("  one-hot S=%u t %u (o %u) i %u: got %08lx want %08lx\n", runs[r][0], t, ot[t], i,
                               (unsigned long) fbits(dx[(size_t) t * N + i]), (unsigned long) fbits(want));
                    }
                    bad++;
                }
            }
        }
        printf("O one-hot K %u N %u M %u S %d mc %d nc %d thr %u: status %d, %llu of %u differ from the forward's fp16 W "
               "-> %s\n", K, N, M, (int) kp.k_split, (int) kp.m_chunk, (int) kp.n_chunk, nthr, st, (unsigned long long) bad,
               M * N, (st == HTP_STATUS_OK && bad == 0) ? "ok" : "FAIL");
        g_fail += !(st == HTP_STATUS_OK && bad == 0);
    }
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// F. K-split saturation flags (exact values; as ../main.c test_flags, with W = 1.0 as Q8_0 q = 1, d = 1.0)

static void test_flags(uint32_t nthr) {
    const uint32_t K = 128, N = 64, M = 6;
    static const float a[6][2] = { {1100, -1100}, {937.5f, -468.75f}, {1023.5f, 0}, {0, 0}, {1, 2}, {1100, -1100} };
    static const float e1[6]   = { 0, 30000, 65504, 0, 192, 0 };
    static const int   inf2[6] = { 1, 0, 1, 0, 0, 1 };
    const int          mark    = a_n;
    uint8_t *          w       = (uint8_t *) aalloc((K / 32) * (N / 32) * HTP_OUTPROD_Q8_TILE_BYTES);
    float *            dy      = (float *) aalloc(M * K * 4);
    float *            dx      = (float *) aalloc(M * N * 4);
    for (uint32_t t = 0; t < (K / 32) * (N / 32); t++) {
        uint8_t * tile = w + t * HTP_OUTPROD_Q8_TILE_BYTES;
        memset(tile, 1, 1024);  // q = 1
        for (int r = 0; r < 32; r++) {
            tile[1024 + 2 * r]     = 0x00;  // d = 1.0 (0x3c00, little endian)
            tile[1024 + 2 * r + 1] = 0x3c;
        }
    }
    for (uint32_t t = 0; t < M; t++) {
        for (uint32_t o = 0; o < K; o++) dy[t * K + o] = a[t][o >= 64];
    }
    for (uint32_t ks = 1; ks <= 2; ks++) {
        struct htp_outprod_kernel_params kp;
        memset(dx, 0x55, M * N * 4);
        const int st  = call_q8(w, dy, K, dx, N, K, N, M, nthr, g_vtcm_total, 0, 0, ks, &kp);
        uint64_t  bad = 0;
        for (uint32_t t = 0; t < M; t++) {
            for (uint32_t i = 0; i < N; i++) {
                const float g  = dx[t * N + i];
                const bool  ok = (ks == 2 && inf2[t]) ? (g == INFINITY) : (g == (ks == 1 ? e1[t] : e1[t] == 65504 ? 0 : e1[t]));
                if (!ok) {
                    if (bad < 6) printf("  flags S=%u row %u col %u: got %g\n", ks, t, i, (double) g);
                    bad++;
                }
            }
        }
        printf("F flags q8_0 S=%u (plan S %d nc %d) thr %u: status %d, rows [%g %g %g %g %g %g], %llu wrong -> %s\n", ks,
               (int) kp.k_split, (int) kp.n_chunk, nthr, st, (double) dx[0], (double) dx[N], (double) dx[2 * N],
               (double) dx[3 * N], (double) dx[4 * N], (double) dx[5 * N], (unsigned long long) bad,
               (st == HTP_STATUS_OK && bad == 0) ? "ok" : "FAIL");
        g_fail += !(st == HTP_STATUS_OK && bad == 0);
    }
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// E. the whole op

enum {
    C_NONE = 0,
    C_MAGIC,       // 1 bad magic
    C_SHAPE,       // 2 tensor / plan mismatch (dY ne[0] = M + 1)
    C_VTCM,        // 3 DSP VTCM smaller than the plan
    C_SPLIT,       // 4 bad split (3)
    C_FASTDIV,     // 5 fastdiv value differs from the DSP's
    C_VTCMALIGN,   // 6 VTCM base not 2 KB aligned
    C_NOREPACK,    // 7 W descriptor without HTP_TENSOR_REPACK
    C_KTYPE,       // 8 kernel type F16 with weight type Q8_0
    C_WSTRIDE,     // 9 W nb[1] of an F16 row (descriptor and plan)
    C_NCHUNK,      // 10 N chunk not a multiple of 32
    C_NCWIDE,      // 11 N chunk of 65 tiles
    C_WSHORT,      // 12 W descriptor size smaller than its tiles
    C_STALE,       // 13 not a rejection: descriptors left in DMA queues 0 and 1 before the call (flushed by the op)
};

// C_STALE: one 2D descriptor (4 rows of 128 B, DDR -> the last 4 KB of VTCM) in each of the queues 0 and 1 (those the
// op uses), as an earlier op could have left them; the op must drain them before its first pop
static void push_stale(uint32_t nthr) {
    static uint8_t src[512] __attribute__((aligned(128)));
    for (uint32_t q = 0; q < 2 && q < nthr; q++) {
        uint8_t * dst = g_vtcm + g_vtcm_total - 4096 + q * 1024;
        if (!dma_queue_push(g_dmaq[q], dma_make_data(dst, src), 128, 128, 128, 4)) {
            printf("  stale push failed\n");
        }
    }
}

struct op_case {
    const char * name;
    uint32_t     k, n, m;        // out, in, tokens
    uint32_t     act_pad, dst_pad;
    uint32_t     n_threads;      // 0: the harness's thread count
    uint32_t     budget_kb;      // 0: whole VTCM
    int          probe;
    uint32_t     nc_force;
    uint32_t     ks_force;       // K split (0: solver's choice)
    int          proto;          // 1: run the prototype (b) with the op's plan instead of the op
    const char * same_as;        // bit-identical to this earlier case
    int          corrupt;        // enum above
};

#define MAX_KEEP 96
static const char * keep_name[MAX_KEEP];
static uint32_t *   keep_out[MAX_KEEP];
static size_t       keep_n[MAX_KEEP];
static int          n_keep;

static uint8_t * g_W;
static uint32_t  g_Wk, g_Wn;
static int       g_W_mark;

static void run_case(const struct op_case * c, uint32_t nthr_default) {
    const uint32_t seed = 1;
    if (!(g_W && g_Wk == c->k && g_Wn == c->n)) {
        afree_to(g_W_mark);
        const uint64_t c0 = cycles();
        g_W  = make_w(c->k, c->n, seed);
        g_Wk = c->k;
        g_Wn = c->n;
        printf("  (W %u x %u Q8_0 generated in %.1f Mcycles)\n", c->k, c->n, (double) (cycles() - c0) / 1e6);
    }
    const int      mark = a_n;
    const uint32_t K = c->k, N = c->n, M = c->m, nthr = c->n_threads ? c->n_threads : nthr_default;
    const uint32_t act_stride = K + c->act_pad, dst_stride = N + c->dst_pad;
    uint32_t *     dy = (uint32_t *) aalloc((size_t) M * act_stride * 4);
    for (uint32_t t = 0; t < M; t++) {
        for (uint32_t o = 0; o < act_stride; o++) {
            dy[(size_t) t * act_stride + o] = o < K ? gen_dy_bits(seed, t, o) : 0x7fc00000u;  // NaN in the padding
        }
    }
    const size_t rows_alloc = (size_t) M + 2;
    uint32_t *   dbuf       = (uint32_t *) aalloc(rows_alloc * dst_stride * 4);
    for (size_t j = 0; j < rows_alloc * dst_stride; j++) {
        dbuf[j] = CANARY;
    }
    uint32_t * dx = dbuf + dst_stride;  // row 0 and row M + 1 are guard rows

    const size_t budget = c->budget_kb ? (size_t) c->budget_kb * 1024 : g_vtcm_total;
    struct htp_outprod_kernel_params kp;
    const int pr = htp_outprod_make_params(&kp, HTP_TYPE_Q8_0, K, N, M, N / 32 * HTP_OUTPROD_Q8_BLOCK_BYTES, act_stride,
                                           dst_stride, nthr, budget, c->probe, c->nc_force, c->ks_force);
    if (pr != HTP_OUTPROD_OK || kp.kernel_type != HTP_OUTPROD_KERNEL_HMX_Q8_0) {
        printf("E %-20s plan rejected: %s\n", c->name, htp_outprod_reject_str(pr));
        g_fail++;
        afree_to(mark);
        return;
    }

    setup_ctx(nthr, budget);
    struct htp_tensor t0, t1, td;
    make_tensors(&t0, &t1, &td, g_W, dy, dx, K, N, M, act_stride, dst_stride);
    struct htp_outprod_kernel_params kpc = kp;
    switch (c->corrupt) {
        case C_MAGIC:     kpc.magic ^= 1; break;
        case C_SHAPE:     t1.ne[0] = M + 1; break;
        case C_VTCM:      g_ctx->vtcm_size = (size_t) kp.vtcm_size - 2048; break;
        case C_SPLIT:     kpc.k_split = 3; break;
        case C_FASTDIV:   kpc.div_kseg.mp ^= 1; break;
        case C_VTCMALIGN: g_ctx->vtcm_base = g_vtcm + 1024; g_ctx->vtcm_size = budget - 1024; break;
        case C_NOREPACK:  t0.flags &= ~(uint32_t) HTP_TENSOR_REPACK; break;
        case C_KTYPE:     kpc.kernel_type = HTP_OUTPROD_KERNEL_HMX_F16; break;
        case C_WSTRIDE:   kpc.w_row_bytes = N * 2; t0.nb[1] = N * 2; break;
        case C_NCHUNK:    kpc.n_chunk = 48; break;
        case C_NCWIDE:    kpc.n_chunk = 65 * 32; break;
        case C_WSHORT:    t0.size -= 1088; break;
        case C_STALE:     push_stale(nthr); break;
        default: break;
    }
    const bool rejected = c->corrupt != 0 && c->corrupt != C_STALE;

    const uint64_t c0 = cycles();
    int            status;
    if (c->proto) {
        struct q8proto_args a = { PROTO_FORM_B, g_W, (const float *) dy, (float *) dx, K, N, M, act_stride, dst_stride,
                                  (uint32_t) kp.k_split, (uint32_t) kp.m_chunk, (uint32_t) kp.n_chunk, nthr,
                                  (uint32_t) kp.n_act_threads };
        status = q8proto_out_prod(g_ctx, &a);
    } else {
        status = run_op(&kpc, &t0, &t1, &td);
    }
    const uint64_t c1 = cycles();

    // canaries: guard rows, row padding; with a probe or a rejected op the whole of dX must be untouched
    const bool untouched = c->probe != 0 || rejected;
    uint64_t   cbad = 0, nonfinite = 0;
    for (size_t r = 0; r < rows_alloc; r++) {
        for (uint32_t j = 0; j < dst_stride; j++) {
            const bool     inside = r >= 1 && r <= M && j < N;
            const uint32_t v      = dbuf[r * dst_stride + j];
            if ((!inside || untouched) && v != CANARY) {
                cbad++;
            }
            if (inside && !untouched && (v & 0x7f800000u) == 0x7f800000u) {
                nonfinite++;
            }
        }
    }
    const int want_status = c->corrupt == C_VTCM ? HTP_STATUS_VTCM_TOO_SMALL
                                                 : (rejected ? HTP_STATUS_INVAL_PARAMS : HTP_STATUS_OK);
    // every DMA queue the op used must be empty after it (C_STALE: including the leftovers)
    uint32_t qleft = 0;
    for (uint32_t q = 0; q < nthr; q++) {
        qleft += dma_queue_depth(g_dmaq[q]);
    }
    bool ok = status == want_status && cbad == 0 && nonfinite == 0 && qleft == 0;

    uint32_t * packed = (uint32_t *) malloc((size_t) M * N * 4);
    for (uint32_t t = 0; t < M; t++) {
        memcpy(packed + (size_t) t * N, dx + (size_t) t * dst_stride, (size_t) N * 4);
    }
    char same[160] = "";
    if (c->same_as) {
        int found = -1;
        for (int j = 0; j < n_keep; j++) {
            if (!strcmp(keep_name[j], c->same_as)) {
                found = j;
            }
        }
        size_t ndiff = 0;
        if (found >= 0 && keep_n[found] == (size_t) M * N) {
            for (size_t j = 0; j < (size_t) M * N; j++) {
                ndiff += keep_out[found][j] != packed[j];
            }
        } else {
            ndiff = (size_t) -1;
        }
        snprintf(same, sizeof(same), " bit-identical to %s: %s (%ld differ)", c->same_as, ndiff == 0 ? "yes" : "NO",
                 (long) ndiff);
        ok = ok && ndiff == 0;
    }
    if (!untouched && status == HTP_STATUS_OK && n_keep < MAX_KEEP) {
        keep_name[n_keep] = c->name;
        keep_out[n_keep]  = packed;
        keep_n[n_keep]    = (size_t) M * N;
        n_keep++;
        packed = NULL;
        char fn[96];
        snprintf(fn, sizeof(fn), "out-%s.bin", c->name);
        FILE * f = fopen(fn, "wb");
        if (f) {
            fwrite(keep_out[n_keep - 1], 4, (size_t) M * N, f);
            fclose(f);
            fprintf(g_cases, "%s %u %u %u %u %s\n", c->name, seed, K, N, M, c->proto ? "proto-b" : "op");
            fflush(g_cases);
        } else {
            printf("  cannot write %s\n", fn);
            ok = false;
        }
    }
    free(packed);
    printf("E %-20s %s K %5u N %5u M %4u thr %u S %d mc %4d nc %4d actthr %d vtcm %d probe %d corrupt %d: status %d, "
           "canary %llu, nonfinite %llu, dma left %u, %.1f Mpcycles (functional)%s -> %s\n",
           c->name, c->proto ? "proto-b" : "op     ", K, N, M, nthr, (int) kp.k_split, (int) kp.m_chunk, (int) kp.n_chunk,
           (int) kp.n_act_threads, (int) kp.vtcm_size, c->probe, c->corrupt, status, (unsigned long long) cbad,
           (unsigned long long) nonfinite, (unsigned) qleft, (double) (c1 - c0) / 1e6, same, ok ? "ok" : "FAIL");
    fflush(stdout);
    g_fail += !ok;
    afree_to(mark);
}

int main(int argc, char ** argv) {
    const char *   mode = argc > 1 ? argv[1] : "quick";
    const uint32_t nthr = argc > 2 ? (uint32_t) atoi(argv[2]) : 8;

    // HMX access (SSR.XE2, bit 26) and the user cycle counter (SSR.CE, bit 23)
    uint32_t ssr;
    asm volatile("%0 = ssr" : "=r"(ssr));
    ssr |= (1u << 26) | (1u << 23);
    asm volatile("ssr = %0; isync" ::"r"(ssr));

    g_vtcm       = (uint8_t *) (uintptr_t) (__rdcfg(__vtcm_base) << 16);
    g_vtcm_total = (size_t) __rdcfg(__tcm_size) * 1024;
    printf("q8op: mode %s threads %u vtcm %p %u KB magic 0x%08x\n", mode, nthr, g_vtcm, (unsigned) (g_vtcm_total / 1024),
           (unsigned) HTP_OUTPROD_MAGIC);
    if (g_vtcm_total < 8 * 1024 * 1024) {
        printf("need a simulator variant with 8 MB VTCM and HMX (-mv81nb_1, -mv79q_1)\n");
        return 2;
    }
    g_ctx = (struct htp_context *) aalloc(sizeof(struct htp_context));
    for (int i = 0; i < MAXQ; i++) {
        g_dmaq[i] = dma_queue_init(aalloc(dma_queue_sizeof(256)), 256, &g_dma_trace[i]);  // as the DSP's queues
    }
    memset(&g_hq, 0, sizeof(g_hq));
    g_hq.desc     = g_hq_desc;
    g_hq.idx_mask = 15;
    g_hq.capacity = 16;
    g_cases       = fopen("cases.txt", "w");
    if (!g_cases) {
        printf("cannot write cases.txt\n");
        return 2;
    }
    const bool full = !strcmp(mode, "full");
    const bool one  = !strcmp(mode, "one");  // debugging: only the first op case

    if (!one) {
        test_network(nthr);
        // stress seeds (0x100 set): the scale kinds include large scales (32..64)
        test_dequant("kv", 1024, 2560, 0x101, nthr);  // attention k/v: in 2560, out 1024
        test_dequant("o", 2560, 4096, 0x102, nthr);   // attention o: in 4096, out 2560
        if (full) {
            test_dequant("gate", 9216, 2560, 0x103, nthr);
            test_dequant("down", 2560, 9216, 0x104, nthr);
        }
        test_onehot(1024, 2560, nthr);
        test_onehot(256, 2592, nthr);  // 81 in tiles (N % 64 == 32)
        test_onehot(128, 6176, nthr);  // 193 in tiles: nc 2048 gives chunks of 64, 64, 64 and 1 tiles
        test_flags(nthr);
        test_flags(1);
    }

    g_W_mark = a_n;
    // shapes (K = out, N = in): k/v (1024, 2560), o (2560, 4096), q (8192, 2560), gate/up (9216, 2560), down (2560, 9216)
    //   name               K     N     M act dst thr budget probe nc  ks proto same_as         corrupt
    static const struct op_case quick[] = {
        { "kv_m33",         1024, 2560,  33, 0,  0, 0,    0, 0,    0, 1, 0, NULL,           0 },
        { "kv_m33_t1",      1024, 2560,  33, 0,  0, 1,    0, 0,    0, 1, 0, "kv_m33",       0 },
        { "kv_m33_t3",      1024, 2560,  33, 0,  0, 3,    0, 0,    0, 1, 0, "kv_m33",       0 },
        { "kv_m33_again",   1024, 2560,  33, 0,  0, 0,    0, 0,    0, 1, 0, "kv_m33",       0 },
        { "kv_m33_pad",     1024, 2560,  33, 32, 64, 0,   0, 0,    0, 1, 0, "kv_m33",       0 },
        { "kv_m33_nc32",    1024, 2560,  33, 0,  0, 0,    0, 0,   32, 1, 0, "kv_m33",       0 },
        { "kv_m33_nc1024",  1024, 2560,  33, 0,  0, 0,    0, 0, 1024, 1, 0, "kv_m33",       0 },
        { "kv_m33_nc96",    1024, 2560,  33, 0,  0, 3,    0, 0,   96, 1, 0, "kv_m33",       0 },
        { "kv_m33_proto",   1024, 2560,  33, 0,  0, 0,    0, 0,    0, 1, 1, "kv_m33",       0 },
        { "kv_m100",        1024, 2560, 100, 0,  0, 0,    0, 0,    0, 1, 0, NULL,           0 },
        { "kv_m100_blk",    1024, 2560, 100, 0,  0, 0,  760, 0,   96, 1, 0, "kv_m100",      0 },
        { "kv_m100_blk_t3", 1024, 2560, 100, 0,  0, 3,  760, 0,   96, 1, 0, "kv_m100",      0 },
        { "kv2_m33",        1024, 2560,  33, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           0 },
        { "kv2_m33_t3",     1024, 2560,  33, 0,  0, 3,    0, 0,    0, 2, 0, "kv2_m33",      0 },
        { "kv2_m33_pad",    1024, 2560,  33, 32, 64, 0,   0, 0,    0, 2, 0, "kv2_m33",      0 },
        { "kv2_m33_nc160",  1024, 2560,  33, 0,  0, 0,    0, 0,  160, 2, 0, "kv2_m33",      0 },
        { "kv2_m33_proto",  1024, 2560,  33, 0,  0, 0,    0, 0,    0, 2, 1, "kv2_m33",      0 },
        { "kv4_m33",        1024, 2560,  33, 0,  0, 0,    0, 0,    0, 4, 0, NULL,           0 },
        { "kv_m1",          1024, 2560,   1, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           0 },
        { "o_m7",           2560, 4096,   7, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           0 },
        { "o_m7_proto",     2560, 4096,   7, 0,  0, 0,    0, 0,    0, 0, 1, "o_m7",         0 },
        { "q2_m33",         8192, 2560,  33, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           0 },
        { "kv_probe1",      1024, 2560,  33, 0,  0, 0,    0, 1,    0, 1, 0, NULL,           0 },
        { "kv_probe2",      1024, 2560,  33, 0,  0, 0,    0, 2,    0, 1, 0, NULL,           0 },
        { "kv_probe3",      1024, 2560,  33, 0,  0, 0,    0, 3,    0, 1, 0, NULL,           0 },
        { "kv2_probe3",     1024, 2560,  33, 0,  0, 0,    0, 3,    0, 2, 0, NULL,           0 },
        { "kv_badmagic",    1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_MAGIC },
        { "kv_badshape",    1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_SHAPE },
        { "kv_smallvtcm",   1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_VTCM },
        { "kv_badsplit",    1024, 2560,  33, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           C_SPLIT },
        { "kv_badfastdiv",  1024, 2560,  33, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           C_FASTDIV },
        { "kv_vtcmalign",   1024, 2560,  33, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           C_VTCMALIGN },
        { "kv_norepack",    1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_NOREPACK },
        { "kv_ktype",       1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_KTYPE },
        { "kv_wstride",     1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_WSTRIDE },
        { "kv_nchunk48",    1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_NCHUNK },
        { "kv_ncwide",      1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_NCWIDE },
        { "kv_wshort",      1024, 2560,  33, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           C_WSHORT },
        { "kv_probe4",      1024, 2560,  33, 0,  0, 0,    0, 4,    0, 1, 0, NULL,           0 },
        { "kv2_probe4",     1024, 2560,  33, 0,  0, 0,    0, 4,    0, 2, 0, NULL,           0 },
        { "kv_m33_stale",   1024, 2560,  33, 0,  0, 0,    0, 0,    0, 1, 0, "kv_m33",       C_STALE },
        { "kv_m33_stale_t1",1024, 2560,  33, 0,  0, 1,    0, 0,    0, 1, 0, "kv_m33",       C_STALE },
    };
    // edge shapes (both modes; the N4 review's cases): odd in-tile count N = 2592 (81 tiles) with S = 1 and 2, narrow
    // and wide chunks, padding and the prototype; M blocks with a K split; K = 32; S = 8; N = 6176 (193 tiles: three
    // 64-descriptor chunks and one of 1, nc 2048 forced)
    static const struct op_case edge[] = {
        { "odd_m45",         256, 2592,  45, 0,  0, 0,    0, 0,    0, 1, 0, NULL,           0 },
        { "odd_m45_t3",      256, 2592,  45, 0,  0, 3,    0, 0,    0, 1, 0, "odd_m45",      0 },
        { "odd_m45_nc96",    256, 2592,  45, 0,  0, 0,    0, 0,   96, 1, 0, "odd_m45",      0 },
        { "odd_m45_nc160",   256, 2592,  45, 0,  0, 3,    0, 0,  160, 1, 0, "odd_m45",      0 },
        { "odd_m45_pad",     256, 2592,  45, 32, 32, 0,   0, 0,    0, 1, 0, "odd_m45",      0 },
        { "odd_m45_proto",   256, 2592,  45, 0,  0, 0,    0, 0,    0, 1, 1, "odd_m45",      0 },
        { "odd2_m100",       256, 2592, 100, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           0 },
        { "odd2_m100_blk",   256, 2592, 100, 0,  0, 3,  200, 0,  160, 2, 0, "odd2_m100",    0 },
        { "odd2_m100_blk8",  256, 2592, 100, 0,  0, 0,  200, 0,  160, 2, 0, "odd2_m100",    0 },
        { "k32_m7",           32, 2592,   7, 0,  0, 0,    0, 0,    0, 1, 0, NULL,           0 },
        { "k32_m7_nc32",      32, 2592,   7, 0,  0, 0,    0, 0,   32, 1, 0, "k32_m7",       0 },
        { "s8_m33",         1024, 2592,  33, 0,  0, 0,    0, 0,    0, 8, 0, NULL,           0 },
        { "s8_m33_t3",      1024, 2592,  33, 0,  0, 3,    0, 0,  288, 8, 0, "s8_m33",       0 },
        { "wide_m40",         64, 6176,  40, 0,  0, 0,    0, 0, 2048, 1, 0, NULL,           0 },
        { "wide_m40_t3",      64, 6176,  40, 0,  0, 3,    0, 0, 2048, 1, 0, "wide_m40",     0 },
        { "wide_m40_def",     64, 6176,  40, 0,  0, 0,    0, 0,    0, 1, 0, "wide_m40",     0 },
        { "wide2_m40",        64, 6176,  40, 0,  0, 0,    0, 0, 2048, 2, 0, NULL,           0 },
        { "kv2_m100",       1024, 2560, 100, 0,  0, 0,    0, 0,    0, 2, 0, NULL,           0 },
        { "kv2_m100_blk",   1024, 2560, 100, 0,  0, 3,  440, 0,   96, 2, 0, "kv2_m100",     0 },
        { "kv2_m100_blk8",  1024, 2560, 100, 0,  0, 0,  440, 0,   96, 2, 0, "kv2_m100",     0 },
    };
    static const struct op_case fullc[] = {
        { "q_m64",          8192, 2560,  64, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           0 },
        { "gate_m20",       9216, 2560,  20, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           0 },
        { "gate4_m20",      9216, 2560,  20, 0,  0, 0,    0, 0,    0, 4, 0, NULL,           0 },
        { "gate4_m20_t3",   9216, 2560,  20, 0,  0, 3,    0, 0,  256, 4, 0, "gate4_m20",    0 },
        { "gate4_m20_proto",9216, 2560,  20, 0,  0, 0,    0, 0,    0, 4, 1, "gate4_m20",    0 },
        { "down_m40",       2560, 9216,  40, 0,  0, 0,    0, 0,    0, 1, 0, NULL,           0 },
        { "down_m40_proto", 2560, 9216,  40, 0,  0, 0,    0, 0,    0, 1, 1, "down_m40",     0 },
        { "kv_m300",        1024, 2560, 300, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           0 },
        { "o_m100",         2560, 4096, 100, 0,  0, 0,    0, 0,    0, 0, 0, NULL,           0 },
    };
    for (size_t i = 0; i < (one ? 1 : sizeof(quick) / sizeof(quick[0])); i++) {
        run_case(&quick[i], nthr);
    }
    for (size_t i = 0; !one && i < sizeof(edge) / sizeof(edge[0]); i++) {
        run_case(&edge[i], nthr);
    }
    if (full) {
        for (size_t i = 0; i < sizeof(fullc) / sizeof(fullc[0]); i++) {
            run_case(&fullc[i], nthr);
        }
    }
    fclose(g_cases);
    printf("q8op: %llu failures -> %s\n", (unsigned long long) g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
