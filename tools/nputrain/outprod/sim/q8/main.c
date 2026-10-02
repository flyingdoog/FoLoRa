// hexagon-sim harness for the Q8_0 OUT_PROD prototypes (nputrain N4; q8proto.c). Modes:
//   quick / full (functional simulator, HMX on):
//     N. fp16 tile transpose network (formulation (b)) vs a C model, out of place and in place
//     D. per-tile dequant on every tile of real-shaped Q8_0 tensors: the forward helper's values vs IEEE fp16(q*d)
//        (report), and the transposing dequants A1, A2 vs the C-model transpose of the forward helper's output: must be
//        bit-identical (the fp16 W of the backward is the forward's)
//     O. one-hot: dY rows with a single 1.0 at out index o_t; dX[t][:] must be exactly the forward-dequantized row o_t
//        of W, for (a1), (a2), (b), without and with a K split
//     E. whole op prototypes (a1, a2, b) on real shapes: outputs to out-<case>.bin for the native checker (check.c,
//        fp64 reference on the dequantized W), canaries around dX, bit-identity across thread counts and chunkings,
//        and (a) vs (b)
//   timing (hexagon-sim --timing; HMX is not modelled there and hangs, so this mode touches only HVX and DMA):
//     single-thread cycles per 32x32 tile of every HVX step (W conversion F/A1/A2, tile transpose, activation
//     conversion, output stores) and of the W tile-column DMA
// usage: hexagon-sim -mv81nb_1 [--timing] q8sim -- <quick|full|timing> <n_threads>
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
#include "q8-plan.h"
#include "gen-q8.h"

enum { Q8_FORM_A1 = 1, Q8_FORM_A2 = 2, Q8_FORM_B = 3 };
static const char * form_name(int f) { return f == 1 ? "a1" : f == 2 ? "a2" : "b"; }

struct q8proto_args {
    int             form;
    const uint8_t * w;
    const float *   dy;
    float *         dx;
    uint32_t        k, n, m, act_stride, dst_stride;
    uint32_t        s, mc, nc;
    uint32_t        n_threads, act_threads;
};
int  q8proto_out_prod(struct htp_context * ctx, const struct q8proto_args * a);
void q8t_convert_tiles(int form, __fp16 * dst, const uint8_t * raw_slots, uint32_t n_tiles);
void q8t_transpose_tiles(__fp16 * dst, const __fp16 * src, uint32_t n_tiles);
void q8t_act_rows(__fp16 * tiles, const float * rows_f32, uint32_t n_rows, uint32_t k);
void q8t_out(float * dst, const __fp16 * tiles, uint32_t n_rows, uint32_t n_cols, uint32_t dst_stride, int mode);
int  q8t_dma_chunk(dma_queue * q, uint8_t * raw, const uint8_t * w, uint32_t kt, uint32_t ct, uint32_t n_in_tiles);
int  q8t_dma_chunk_rows(dma_queue * q, uint8_t * raw, const uint8_t * w, uint32_t kt, uint32_t ct, uint32_t n_in_tiles);
#define FORM_FWD 3  // q8t_convert_tiles with Q8_FORM_B = the forward dequant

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

static void setup_ctx(uint32_t n_threads) {
    memset(g_ctx, 0, sizeof(*g_ctx));
    g_ctx->vtcm_base     = g_vtcm;
    g_ctx->vtcm_size     = g_vtcm_total;
    g_ctx->n_threads     = n_threads;
    g_ctx->n_threads_div = init_fastdiv_values(n_threads);
    for (uint32_t i = 0; i < MAXQ; i++) {
        g_ctx->dma[i] = g_dmaq[i];
    }
    g_ctx->work_queue  = (work_queue_t) (uintptr_t) 0x10;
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

// repacked Q8_0 W [K/32][N/32] tiles (DDR)
static uint8_t * make_w(uint32_t K, uint32_t N, uint32_t seed) {
    uint8_t * w = (uint8_t *) aalloc((size_t) (K / 32) * (N / 32) * 1088);
    for (uint32_t ct = 0; ct < K / 32; ct++) {
        for (uint32_t kt = 0; kt < N / 32; kt++) {
            genq8_fill_tile(w + ((size_t) ct * (N / 32) + kt) * 1088, seed, ct, kt);
        }
    }
    return w;
}

// forward-dequantized W as fp16 [K][N] row-major (the reference fp16 W of both formulations), via the forward helper
static uint16_t * dequant_fwd_rowmajor(const uint8_t * w, uint32_t K, uint32_t N) {
    uint16_t *     wr   = (uint16_t *) aalloc((size_t) K * N * 2);
    uint8_t *      slot = g_vtcm;              // 64 slots
    uint16_t *     out  = (uint16_t *) (g_vtcm + 64 * 1152 + 2048);
    const uint32_t nt   = (K / 32) * (N / 32);
    for (uint32_t t0 = 0; t0 < nt; t0 += 64) {
        const uint32_t cnt = nt - t0 < 64 ? nt - t0 : 64;
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(slot + j * 1152, w + (size_t) (t0 + j) * 1088, 1088);
        }
        q8t_convert_tiles(FORM_FWD, (__fp16 *) out, slot, cnt);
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

// ---------------------------------------------------------------------------------------------------------------------
// N. tile transpose network

static void test_network(void) {
    uint16_t * src = (uint16_t *) g_vtcm;
    uint16_t * dst = (uint16_t *) (g_vtcm + 16 * 2048);
    const uint32_t nt = 16;
    for (uint32_t j = 0; j < nt * 1024; j++) {
        src[j] = (uint16_t) gen_fmix(j * 2654435761u + 17);
    }
    q8t_transpose_tiles((__fp16 *) dst, (const __fp16 *) src, nt);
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
    // in place, then back again: identity
    memcpy(dst, src, nt * 2048);
    q8t_transpose_tiles((__fp16 *) dst, (const __fp16 *) dst, nt);
    q8t_transpose_tiles((__fp16 *) dst, (const __fp16 *) dst, nt);
    const bool back = !memcmp(dst, src, nt * 2048);
    printf("N tile transpose: %llu mismatches of %u; in place twice = identity: %s -> %s\n", (unsigned long long) bad,
           nt * 1024, back ? "yes" : "NO", (bad || !back) ? "FAIL" : "ok");
    g_fail += (bad != 0 || !back);
}

// ---------------------------------------------------------------------------------------------------------------------
// D. per-tile dequant, every tile of a tensor

static void test_dequant(const char * name, uint32_t K, uint32_t N, uint32_t seed) {
    const int      mark = a_n;
    uint8_t *      w    = make_w(K, N, seed);
    uint8_t *      slot = g_vtcm;
    uint16_t *     f    = (uint16_t *) (g_vtcm + 64 * 1152 + 2048);
    uint16_t *     a1   = f + 64 * 1024;
    uint16_t *     a2   = a1 + 64 * 1024;
    uint16_t *     tb   = a2 + 64 * 1024;
    const uint32_t nt   = (K / 32) * (N / 32);
    uint64_t       ieee_diff = 0, ieee_diff_sub = 0, bad_a1 = 0, bad_a2 = 0, bad_t = 0, shown = 0;
    for (uint32_t t0 = 0; t0 < nt; t0 += 64) {
        const uint32_t cnt = nt - t0 < 64 ? nt - t0 : 64;
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(slot + j * 1152, w + (size_t) (t0 + j) * 1088, 1088);
        }
        q8t_convert_tiles(FORM_FWD, (__fp16 *) f, slot, cnt);
        q8t_convert_tiles(Q8_FORM_A1, (__fp16 *) a1, slot, cnt);
        q8t_convert_tiles(Q8_FORM_A2, (__fp16 *) a2, slot, cnt);
        q8t_transpose_tiles((__fp16 *) tb, (const __fp16 *) f, cnt);
        for (uint32_t j = 0; j < cnt; j++) {
            const uint32_t ct = (t0 + j) / (N / 32), kt = (t0 + j) % (N / 32);
            for (uint32_t ro = 0; ro < 32; ro++) {
                const uint32_t o  = ct * 32 + ro;
                const uint16_t db = genq8_d_bits(seed, o, kt);
                for (uint32_t ci = 0; ci < 32; ci++) {
                    const uint32_t i  = kt * 32 + ci;
                    const uint16_t fv = f[j * 1024 + pos_src(ci, ro)];
                    // IEEE model: exact product q*d (fits f32) rounded to fp16
                    const float    pr = (float) genq8_q(seed, o, i) * h2f(db);
                    const uint16_t iv = f32_to_f16_rne(fbits(pr));
                    if (fv != iv && !((fv & 0x7fff) == 0 && (iv & 0x7fff) == 0)) {
                        ieee_diff++;
                        if ((iv & 0x7c00) == 0) {
                            ieee_diff_sub++;
                        }
                        if (shown < 3) {
                            printf("  fwd dequant vs ieee: o %u i %u q %d d %04x: hvx %04x ieee %04x\n", o, i,
                                   (int) genq8_q(seed, o, i), db, fv, iv);
                            shown++;
                        }
                    }
                    // transposed tile: element (in = ci, out = ro) at pos_tr(ci, ro)
                    bad_a1 += a1[j * 1024 + pos_tr(ci, ro)] != fv;
                    bad_a2 += a2[j * 1024 + pos_tr(ci, ro)] != fv;
                    bad_t += tb[j * 1024 + pos_tr(ci, ro)] != fv;
                }
            }
        }
    }
    printf("D %-6s K %u N %u (%u tiles): fwd dequant vs IEEE fp16(q*d): %llu differ (%llu of them subnormal); "
           "A1 vs fwd^T %llu, A2 vs fwd^T %llu, T(fwd) vs fwd^T %llu mismatches -> %s\n",
           name, K, N, nt, (unsigned long long) ieee_diff, (unsigned long long) ieee_diff_sub,
           (unsigned long long) bad_a1, (unsigned long long) bad_a2, (unsigned long long) bad_t,
           (bad_a1 || bad_a2 || bad_t) ? "FAIL" : "ok");
    g_fail += (bad_a1 || bad_a2 || bad_t);
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// whole-op runs

static int run_proto(int form, const uint8_t * w, const float * dy, uint32_t act_stride, float * dx, uint32_t dst_stride,
                     uint32_t K, uint32_t N, uint32_t M, uint32_t nthr, uint32_t s, uint32_t mc, uint32_t nc,
                     uint32_t * s_out, uint32_t * mc_out, uint32_t * nc_out) {
    // default plan: the solver with v81-like costs (any fitting plan is valid; the forced fields pin a plan)
    const struct q8p_cost c = { 22.0, 3.3, 6.0, 1.0, 2.0, 8.0, 20000, 3000 };
    uint32_t S = 0, MC = 0, NC = 0;
    size_t   vt = 0;
    if (!q8p_solve(&c, K, N, M, nthr, g_vtcm_total, s, mc, nc, &S, &MC, &NC, &vt, NULL)) {
        printf("  no plan (K %u N %u M %u s %u mc %u nc %u)\n", K, N, M, s, mc, nc);
        return -1000;
    }
    setup_ctx(nthr);
    struct q8proto_args a = { form, w, dy, dx, K, N, M, act_stride, dst_stride, S, MC, NC, nthr, nthr };
    *s_out = S; *mc_out = MC; *nc_out = NC;
    return q8proto_out_prod(g_ctx, &a);
}

// O. one-hot rows of dY
static void test_onehot(uint32_t K, uint32_t N, uint32_t nthr) {
    const uint32_t seed = 5, M = 40;
    const int      mark = a_n;
    uint8_t *      w    = make_w(K, N, seed);
    uint16_t *     wr   = dequant_fwd_rowmajor(w, K, N);
    float *        dy   = (float *) aalloc((size_t) M * K * 4);
    float *        dx   = (float *) aalloc((size_t) M * N * 4);
    uint32_t       ot[40];
    for (uint32_t t = 0; t < M; t++) {
        static const uint32_t fixed[8] = { 0, 1, 2, 31, 32, 33, 63, 64 };
        ot[t] = t < 8 ? fixed[t] : (t == 8 ? K - 1 : (t == 9 ? K - 32 : gen_fmix(t * 7919u) % K));
        memset(dy + (size_t) t * K, 0, K * 4);
        dy[(size_t) t * K + ot[t]] = 1.0f;
    }
    static const int forms[3] = { Q8_FORM_A1, Q8_FORM_A2, Q8_FORM_B };
    for (int fi = 0; fi < 3; fi++) {
        for (uint32_t split = 1; split <= 2; split++) {
            memset(dx, 0x55, (size_t) M * N * 4);
            uint32_t S, MC, NC;
            const int st = run_proto(forms[fi], w, dy, K, dx, N, K, N, M, nthr, split, 0, 0, &S, &MC, &NC);
            uint64_t bad = 0;
            for (uint32_t t = 0; t < M; t++) {
                for (uint32_t i = 0; i < N; i++) {
                    const float want = h2f(wr[(size_t) ot[t] * N + i]);
                    if (!(dx[(size_t) t * N + i] == want)) {  // exact value (HMX gives +0 for a -0 weight)
                        if (bad < 3) {
                            printf("  one-hot %s S=%u t %u (o %u) i %u: got %08lx want %08lx\n", form_name(forms[fi]), S, t,
                                   ot[t], i, (unsigned long) fbits(dx[(size_t) t * N + i]), (unsigned long) fbits(want));
                        }
                        bad++;
                    }
                }
            }
            printf("O one-hot K %u N %u M %u %-2s S %u mc %u nc %u thr %u: status %d, %llu of %u differ from the forward's "
                   "fp16 W -> %s\n", K, N, M, form_name(forms[fi]), S, MC, NC, nthr, st, (unsigned long long) bad, M * N,
                   (st == HTP_STATUS_OK && bad == 0) ? "ok" : "FAIL");
            g_fail += !(st == HTP_STATUS_OK && bad == 0);
        }
    }
    afree_to(mark);
}

// E. whole op on real shapes
struct op_case {
    const char * name;
    int          form;
    uint32_t     k, n, m;        // out, in, tokens
    uint32_t     act_pad, dst_pad, n_threads;
    uint32_t     s, mc, nc;      // forced plan fields (0: solver)
    const char * same_as;        // bit-identical to this earlier case
};

#define MAX_KEEP 48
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
            dy[(size_t) t * act_stride + o] = o < K ? gen_dy_bits(seed, t, o) : 0x7fc00000u;
        }
    }
    const size_t rows_alloc = (size_t) M + 2;
    uint32_t *   dbuf       = (uint32_t *) aalloc(rows_alloc * dst_stride * 4);
    for (size_t j = 0; j < rows_alloc * dst_stride; j++) {
        dbuf[j] = CANARY;
    }
    uint32_t * dx = dbuf + dst_stride;

    uint32_t       S = 0, MC = 0, NC = 0;
    const uint64_t c0 = cycles();
    const int      st = run_proto(c->form, g_W, (const float *) dy, act_stride, (float *) dx, dst_stride, K, N, M, nthr,
                                  c->s, c->mc, c->nc, &S, &MC, &NC);
    const uint64_t c1 = cycles();

    uint64_t cbad = 0, nonfinite = 0;
    for (size_t r = 0; r < rows_alloc; r++) {
        for (uint32_t j = 0; j < dst_stride; j++) {
            const bool inside = r >= 1 && r <= M && j < N;
            const uint32_t v  = dbuf[r * dst_stride + j];
            if (!inside && v != CANARY) {
                cbad++;
            }
            if (inside && (v & 0x7f800000u) == 0x7f800000u) {
                nonfinite++;
            }
        }
    }
    bool       ok     = st == HTP_STATUS_OK && cbad == 0 && nonfinite == 0;
    uint32_t * packed = (uint32_t *) malloc((size_t) M * N * 4);
    for (uint32_t t = 0; t < M; t++) {
        memcpy(packed + (size_t) t * N, dx + (size_t) t * dst_stride, (size_t) N * 4);
    }
    char same[160] = "";
    if (c->same_as) {
        const bool  report_only = c->same_as[0] == '~';  // "~name": report the comparison, do not require identity
        const char * ref        = c->same_as + (report_only ? 1 : 0);
        int found = -1;
        for (int j = 0; j < n_keep; j++) {
            if (!strcmp(keep_name[j], ref)) {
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
        snprintf(same, sizeof(same), " bit-identical to %s: %s (%ld differ%s)", ref, ndiff == 0 ? "yes" : "NO",
                 (long) ndiff, report_only ? ", reported only" : "");
        ok = ok && (report_only || ndiff == 0);
    }
    if (st == HTP_STATUS_OK) {
        if (n_keep < MAX_KEEP) {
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
                fprintf(g_cases, "%s %u %u %u %u %s\n", c->name, seed, K, N, M, form_name(c->form));
                fflush(g_cases);
            } else {
                ok = false;
            }
        }
    }
    free(packed);
    printf("E %-16s %-2s K %5u N %5u M %4u thr %u S %u mc %4u nc %4u: status %d, canary %llu, nonfinite %llu, %.1f "
           "Mpackets (functional)%s -> %s\n",
           c->name, form_name(c->form), K, N, M, nthr, S, MC, NC, st, (unsigned long long) cbad,
           (unsigned long long) nonfinite, (double) (c1 - c0) / 1e6, same, ok ? "ok" : "FAIL");
    fflush(stdout);
    g_fail += !ok;
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// timing (--timing): single thread, everything in VTCM except the DMA source and the f32 output rows

static void timing(void) {
    const uint32_t NT = 128;  // tiles per measurement
    uint8_t *      slot = g_vtcm;                                  // 128 slots of 1152 B = 147456 B
    __fp16 *       t16  = (__fp16 *) (g_vtcm + 256 * 1024);        // 128 fp16 tiles = 256 KB
    __fp16 *       t16b = (__fp16 *) (g_vtcm + 512 * 1024);
    float *        f32  = (float *) (g_vtcm + 1024 * 1024);        // 64 rows x 2048 f32 = 512 KB
    uint8_t *      w    = make_w(32 * 8, 32 * 64, 9);              // 8 out-tiles x 64 in-tiles of DDR Q8_0
    for (uint32_t j = 0; j < NT; j++) {
        memcpy(slot + j * 1152, w + (size_t) j * 1088, 1088);
    }
    for (uint32_t j = 0; j < 64 * 2048; j++) {
        f32[j] = (float) ((int) (gen_fmix(j) % 2001) - 1000) * 0.001f;
    }
    float * ddr_out = (float *) aalloc(64 * 2048 * 4);
    memset(ddr_out, 0, 64 * 2048 * 4);
    printf("T timing (single thread, cycles per 32x32 tile; %u tiles per run, second run reported)\n", NT);
    static const struct { int form; const char * what; } conv[3] = {
        { FORM_FWD, "W conv F  (forward dequant; (b) W path)" },
        { Q8_FORM_A1, "W conv A1 (dequant + transpose, code-reading net)" },
        { Q8_FORM_A2, "W conv A2 (dequant + transpose, vsxt net)" },
    };
    for (int k = 0; k < 3; k++) {
        uint64_t d = 0;
        for (int rep = 0; rep < 2; rep++) {
            const uint64_t c0 = cycles();
            q8t_convert_tiles(conv[k].form, t16, slot, NT);
            d = cycles() - c0;
        }
        printf("  %-52s %7.1f\n", conv[k].what, (double) d / NT);
    }
    {
        uint64_t d = 0;
        for (int rep = 0; rep < 2; rep++) {
            const uint64_t c0 = cycles();
            q8t_transpose_tiles(t16b, t16, NT);
            d = cycles() - c0;
        }
        printf("  %-52s %7.1f\n", "tile transpose T out of place ((b) dY, out)", (double) d / NT);
        for (int rep = 0; rep < 2; rep++) {
            const uint64_t c0 = cycles();
            q8t_transpose_tiles(t16b, t16b, NT);
            d = cycles() - c0;
        }
        printf("  %-52s %7.1f\n", "tile transpose T in place", (double) d / NT);
    }
    {   // activation conversion: 64 rows x 2048 (2 x 64 = 128 tiles), f32 already in VTCM
        uint64_t d = 0;
        for (int rep = 0; rep < 2; rep++) {
            const uint64_t c0 = cycles();
            q8t_act_rows(t16, f32, 64, 2048);
            d = cycles() - c0;
        }
        printf("  %-52s %7.1f\n", "dY f32 -> fp16 act tiles (VTCM staging, no DMA)", (double) d / NT);
    }
    {   // output stores: tiles [2][64] -> 64 rows x 2048 f32 in DDR
        static const char * nm[3] = { "out store plain (S = 1), f32 rows to DDR", "out store split first (flags)",
                                      "out store split accumulate (RMW)" };
        for (int mode = 0; mode < 3; mode++) {
            uint64_t d = 0;
            for (int rep = 0; rep < 2; rep++) {
                const uint64_t c0 = cycles();
                q8t_out(ddr_out, t16, 64, 2048, 2048, mode);
                d = cycles() - c0;
            }
            printf("  %-52s %7.1f\n", nm[mode], (double) d / NT);
        }
    }
    fflush(stdout);
    {   // W tile-column DMA: 8 out-tiles x 16 in-tile columns = 128 tiles, source stride 64 tiles
        setup_ctx(1);
        for (int v = 0; v < 2; v++) {
            uint64_t d = 0;
            int      rc = 0;
            for (int rep = 0; rep < 2; rep++) {
                const uint64_t c0 = cycles();
                rc = v == 0 ? q8t_dma_chunk(g_dmaq[0], slot, w, 8, 16, 64) : q8t_dma_chunk_rows(g_dmaq[0], slot, w, 8, 16, 64);
                d  = cycles() - c0;
            }
            printf("  %-52s %7.1f (rc %d)\n", v == 0 ? "W DMA, 1 descriptor per in-tile column (1088 B rows)"
                                                     : "W DMA, 1 descriptor per out-tile row (17 KB rows)", (double) d / NT, rc);
        }
    }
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
    printf("q8sim: mode %s threads %u vtcm %p %u KB\n", mode, nthr, g_vtcm, (unsigned) (g_vtcm_total / 1024));
    if (g_vtcm_total < 8 * 1024 * 1024) {
        printf("need a simulator variant with 8 MB VTCM and HMX (-mv81nb_1, -mv79q_1)\n");
        return 2;
    }
    g_ctx = (struct htp_context *) aalloc(sizeof(struct htp_context));
    for (int i = 0; i < MAXQ; i++) {
        g_dmaq[i] = dma_queue_init(aalloc(dma_queue_sizeof(256)), 256, &g_dma_trace[i]);
    }
    memset(&g_hq, 0, sizeof(g_hq));
    g_hq.desc     = g_hq_desc;
    g_hq.idx_mask = 15;
    g_hq.capacity = 16;

    if (!strcmp(mode, "timing")) {
        timing();
        printf("q8sim: timing done\n");
        return 0;
    }

    g_cases = fopen("cases.txt", "w");
    if (!g_cases) {
        printf("cannot write cases.txt\n");
        return 2;
    }
    const bool full = !strcmp(mode, "full");

    test_network();
    // stress seeds (0x100 set): the scale kinds include large scales (32..64)
    test_dequant("kv", 1024, 2560, 0x101);    // attention k/v: in 2560, out 1024
    test_dequant("o", 2560, 4096, 0x102);     // attention o: in 4096, out 2560
    if (full) {
        test_dequant("gate", 9216, 2560, 0x103);
        test_dequant("down", 2560, 9216, 0x104);
    }
    test_onehot(1024, 2560, nthr);

    g_W_mark = a_n;
    //   name              form         K      N     M act dst thr  s   mc   nc same_as
    static const struct op_case quick[] = {
        { "kv_m33_a1",     Q8_FORM_A1, 1024, 2560,  33,  0,  0, 0,  0,   0,   0, NULL },
        { "kv_m33_a2",     Q8_FORM_A2, 1024, 2560,  33,  0,  0, 0,  0,   0,   0, "kv_m33_a1" },
        { "kv_m33_b",      Q8_FORM_B,  1024, 2560,  33,  0,  0, 0,  0,   0,   0, "~kv_m33_a1" },
        { "kv_m33_a2_t1",  Q8_FORM_A2, 1024, 2560,  33,  0,  0, 1,  0,   0,   0, "kv_m33_a1" },
        { "kv_m33_b_t3",   Q8_FORM_B,  1024, 2560,  33,  0,  0, 3,  0,   0,   0, "kv_m33_b" },
        { "kv_m33_a2_pad", Q8_FORM_A2, 1024, 2560,  33, 32, 64, 0,  0,   0,   0, "kv_m33_a1" },
        { "kv_m33_b_pad",  Q8_FORM_B,  1024, 2560,  33, 32, 64, 0,  0,   0,   0, "kv_m33_b" },
        { "kv_m100_a2",    Q8_FORM_A2, 1024, 2560, 100,  0,  0, 0,  1, 128, 320, NULL },
        { "kv_m100_a2_blk",Q8_FORM_A2, 1024, 2560, 100,  0,  0, 0,  1,  32,  96, "kv_m100_a2" },
        { "kv_m100_b",     Q8_FORM_B,  1024, 2560, 100,  0,  0, 0,  1, 128, 320, "~kv_m100_a2" },
        { "kv_m100_b_blk", Q8_FORM_B,  1024, 2560, 100,  0,  0, 0,  1,  32,  96, "kv_m100_b" },
        { "kv2_m33_a2",    Q8_FORM_A2, 1024, 2560,  33,  0,  0, 0,  2,   0,   0, NULL },
        { "kv2_m33_b",     Q8_FORM_B,  1024, 2560,  33,  0,  0, 0,  2,   0,   0, "~kv2_m33_a2" },
        { "o_m7_a2",       Q8_FORM_A2, 2560, 4096,   7,  0,  0, 0,  0,   0,   0, NULL },
        { "o_m7_b",        Q8_FORM_B,  2560, 4096,   7,  0,  0, 0,  0,   0,   0, "~o_m7_a2" },
        { "q2_m33_a2",     Q8_FORM_A2, 8192, 2560,  33,  0,  0, 0,  2,   0,   0, NULL },
        { "q2_m33_b",      Q8_FORM_B,  8192, 2560,  33,  0,  0, 0,  2,   0,   0, "~q2_m33_a2" },
    };
    static const struct op_case fullc[] = {
        { "q_m64_a2",      Q8_FORM_A2, 8192, 2560,  64,  0,  0, 0,  0,   0,   0, NULL },
        { "q_m64_b",       Q8_FORM_B,  8192, 2560,  64,  0,  0, 0,  0,   0,   0, "~q_m64_a2" },
        { "gate_m20_a1",   Q8_FORM_A1, 9216, 2560,  20,  0,  0, 0,  0,   0,   0, NULL },
        { "gate_m20_a2",   Q8_FORM_A2, 9216, 2560,  20,  0,  0, 0,  0,   0,   0, "gate_m20_a1" },
        { "gate_m20_b",    Q8_FORM_B,  9216, 2560,  20,  0,  0, 0,  0,   0,   0, "~gate_m20_a1" },
        { "gate4_m20_a2",  Q8_FORM_A2, 9216, 2560,  20,  0,  0, 0,  4,   0,   0, NULL },
        { "down_m40_a2",   Q8_FORM_A2, 2560, 9216,  40,  0,  0, 0,  0,   0,   0, NULL },
        { "down_m40_b",    Q8_FORM_B,  2560, 9216,  40,  0,  0, 0,  0,   0,   0, "~down_m40_a2" },
        { "kv_m300_a2",    Q8_FORM_A2, 1024, 2560, 300,  0,  0, 0,  0,   0,   0, NULL },
        { "kv_m300_b",     Q8_FORM_B,  1024, 2560, 300,  0,  0, 0,  0,   0,   0, "~kv_m300_a2" },
    };
    for (size_t i = 0; i < sizeof(quick) / sizeof(quick[0]); i++) {
        run_case(&quick[i], nthr);
    }
    if (full) {
        for (size_t i = 0; i < sizeof(fullc) / sizeof(fullc[0]); i++) {
            run_case(&fullc[i], nthr);
        }
    }
    fclose(g_cases);
    printf("q8sim: %llu failures -> %s\n", (unsigned long long) g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
