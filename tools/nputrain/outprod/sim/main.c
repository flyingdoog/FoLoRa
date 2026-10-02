// hexagon-sim harness for HTP_OP_OUT_PROD (nputrain milestones N2/N3): runs the real DSP source (outprod-ops.c, compiled
// with the DSP flags) on the simulator, which executes HVX, HMX (after SSR.XE2, bit 26, is set) and user DMA.
//   A. weight conversion (hmx_interleave_cols_to_tiles over a W window, threaded) vs a C model of the [k-pair][n][2] tiles
//   B. activation conversion (dY rows -> fp16 [row-pair][k][2] tiles, both thread splits) vs a C model (RNE fp16)
//   C. f32 -> fp16 conversion of the activation path on range edges (subnormals, overflow) - sim behaviour, print only
//   D. HMX fp16 output on overflow and on cancelling partial sums - sim behaviour, print only
//   E. the whole op (op_out_prod: plan from outprod-ops.h, DMA, conversion, HMX, output) on real GDN shapes with small M,
//      without and with a K split; outputs go to out-<case>.bin and cases.txt for the native checker (check.c, fp64
//      reference); thread-count, chunking and repeat runs with the same K split are compared bit for bit here; canaries
//      around dX catch out-of-bounds stores; probe modes (incl. 4, the activation path only) must leave dX untouched;
//      corrupted kernel params (magic, tensor/plan mismatch, too little VTCM, bad split, fastdiv values that differ from
//      the DSP's) and a VTCM base that is not 2 KB aligned are rejected with dX untouched; DMA descriptors left in the
//      queues before a call are flushed by the op (output unchanged); every queue the op used is empty after it.
//   F. K-split saturation flags, exact: rows whose first-segment partial overflows or reaches 65504 must come out +inf
//      with a split and exact without; both row parities of the HMX output tile
//   G. output stores of fp16 specials (65504, inf, NaN, subnormal): what the plain path writes, and the split path's flags
// usage (in the VM, see run_sim.sh): hexagon-sim -mv81nb_1 outprod-sim -- <quick|full> <n_threads>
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
#include "gen.h"

int  op_out_prod(struct htp_ops_context * octx);
void t_wconv(struct htp_context * ctx, __fp16 * tiles, const __fp16 * raw, uint32_t k, uint32_t nc, uint32_t n_threads);
int  t_act(struct htp_context * ctx, __fp16 * tiles, const float * dy, uint32_t n_rows, uint32_t k, uint32_t act_stride,
           uint32_t n_threads, float * staging, size_t staging_bytes);
void t_cvt_f32_f16(const float * in64, uint16_t * out64);
void t_hmx_one(__fp16 * out, const __fp16 * act, const __fp16 * w, const __fp16 * scales, uint32_t n_dot);
void t_out_plain(float * dst, const __fp16 * tiles, uint32_t n_rows, uint32_t n_cols, uint32_t dst_stride);
void t_out_split(float * dst, const __fp16 * tiles, uint32_t n_rows, uint32_t n_cols, uint32_t dst_stride, int accumulate);

// ---------------------------------------------------------------------------------------------------------------------
// Stubs for the QuRT / HAP services the op touches.

// the worker pool runs the tasks one after the other (thread i still uses its own DMA queue ctx->dma[i])
bool work_queue_run_async(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    (void) q;
    for (unsigned int i = 0; i < n; i++) {
        func(n, i, data);
    }
    return true;
}

// hmx_queue_push() wakes the HMX thread through qurt_futex_wake(&q->seqn): run the pending jobs right here instead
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

static uint8_t *             g_vtcm;
static size_t                g_vtcm_total;
static struct htp_context *  g_ctx;
static dma_queue *           g_dmaq[MAXQ];
static struct hmx_queue_s    g_hq;
static struct htp_thread_trace g_dma_trace[MAXQ];
static struct hmx_queue_desc g_hq_desc[16] __attribute__((aligned(128)));
static FILE *                g_cases;
static uint64_t              g_fail;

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

// IEEE f32 -> fp16 bits, round to nearest even, subnormals kept (C model)
static uint16_t f32_to_f16_rne(uint32_t x) {
    const uint32_t s = (x >> 16) & 0x8000;
    const uint32_t a = x & 0x7fffffff;
    if (a >= 0x7f800000) {
        return (uint16_t) (s | 0x7c00 | (a > 0x7f800000 ? 0x200 : 0));
    }
    if (a >= 0x477ff000) {  // >= 65520: rounds to inf
        return (uint16_t) (s | 0x7c00);
    }
    if (a >= 0x38800000) {  // normal fp16
        uint32_t m = a - 0x38000000;  // rebias exponent by (127 - 15) << 23
        uint32_t r = (m >> 13) + (((m >> 12) & 1) & (((m & 0xfff) != 0) | ((m >> 13) & 1)));
        return (uint16_t) (s | r);
    }
    // subnormal fp16: value = a * 2^24 in units of 2^-24
    const uint32_t e = a >> 23;
    if (e < 102) {
        return (uint16_t) s;  // < 2^-25: rounds to 0
    }
    const uint32_t mant  = (a & 0x7fffff) | 0x800000;
    const uint32_t shift = 126 - e;  // value in 2^-24 units = mant >> (shift)
    uint32_t       q     = mant >> shift;
    const uint32_t rem   = mant & ((1u << shift) - 1);
    const uint32_t half  = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) {
        q++;
    }
    return (uint16_t) (s | q);
}

// ---------------------------------------------------------------------------------------------------------------------
// A. weight conversion

static void test_wconv(uint32_t n_threads) {
    const uint32_t K = 256, N = 2560, nc = 128, nc0 = 640, seed = 7;
    const int      mark = a_n;
    uint16_t *     W    = (uint16_t *) aalloc((size_t) K * N * 2);
    for (uint32_t o = 0; o < K; o++) {
        for (uint32_t i = 0; i < N; i++) {
            W[(size_t) o * N + i] = gen_w_bits(seed, o, i);
        }
    }
    uint16_t * raw   = (uint16_t *) (g_vtcm + 0);
    uint16_t * tiles = (uint16_t *) (g_vtcm + 1024 * 1024);
    for (uint32_t o = 0; o < K; o++) {
        memcpy(raw + (size_t) o * nc, W + (size_t) o * N + nc0, nc * 2);
    }
    memset(tiles, 0xff, (size_t) K * nc * 2);
    setup_ctx(n_threads, g_vtcm_total);
    t_wconv(g_ctx, (__fp16 *) tiles, (const __fp16 *) raw, K, nc, n_threads);

    uint64_t bad = 0;
    const uint32_t nkt = K / 32;
    for (uint32_t o = 0; o < K; o++) {
        for (uint32_t n = 0; n < nc; n++) {
            const size_t   idx  = ((size_t) (n / 32) * nkt + o / 32) * 1024 + ((o % 32) / 2) * 64 + (n % 32) * 2 + (o % 2);
            const uint16_t want = W[(size_t) o * N + nc0 + n];
            if (tiles[idx] != want) {
                if (bad < 4) {
                    printf("  wconv mismatch o %u n %u: got %04x want %04x\n", o, n, tiles[idx], want);
                }
                bad++;
            }
        }
    }
    printf("A wconv K %u nc %u threads %u: %llu mismatches of %u -> %s\n", K, nc, n_threads, (unsigned long long) bad,
           K * nc, bad ? "FAIL" : "ok");
    g_fail += bad != 0;
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// B. activation conversion

static void test_act(uint32_t M, uint32_t K, uint32_t pad, uint32_t n_threads) {
    const uint32_t act_stride = K + pad, seed = 11;
    const int      mark       = a_n;
    uint32_t *     dy         = (uint32_t *) aalloc((size_t) M * act_stride * 4);
    for (uint32_t t = 0; t < M; t++) {
        for (uint32_t o = 0; o < act_stride; o++) {
            dy[(size_t) t * act_stride + o] = o < K ? gen_dy_bits(seed, t, o) : 0x7fc00000u;  // NaN in the padding
        }
    }
    const uint32_t mt    = (M + 31) / 32;
    uint16_t *     tiles = (uint16_t *) (g_vtcm + 0);
    float *        stg   = (float *) (g_vtcm + 4 * 1024 * 1024);
    const size_t   stg_bytes = 2 * 1024 * 1024;
    memset(tiles, 0xff, (size_t) mt * 32 * K * 2);
    setup_ctx(n_threads, g_vtcm_total);
    const int rc = t_act(g_ctx, (__fp16 *) tiles, (const float *) dy, M, K, act_stride, n_threads, stg, stg_bytes);

    uint64_t bad = 0;
    for (uint32_t r = 0; r < mt * 32; r++) {
        for (uint32_t k = 0; k < K; k++) {
            const size_t   idx  = ((size_t) (r / 32) * (K / 32) + k / 32) * 1024 + ((r % 32) / 2) * 64 + (k % 32) * 2 + (r % 2);
            const uint16_t want = r < M ? f32_to_f16_rne(dy[(size_t) r * act_stride + k]) : 0;
            if (tiles[idx] != want) {
                if (bad < 4) {
                    printf("  act mismatch r %u k %u: got %04x want %04x (f32 %08x)\n", r, k, tiles[idx], want,
                           r < M ? (unsigned) dy[(size_t) r * act_stride + k] : 0u);
                }
                bad++;
            }
        }
    }
    printf("B act M %u K %u pad %u threads %u (%s split): rc %d, %llu mismatches of %u -> %s\n", M, K, pad, n_threads,
           (n_threads > 1 && (M + 31) / 32 < n_threads) ? "column" : "row", rc, (unsigned long long) bad, mt * 32 * K,
           (bad || rc) ? "FAIL" : "ok");
    g_fail += (bad != 0 || rc != 0);
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// C. f32 -> fp16 range edges (activation conversion)

static void test_cvt_range(void) {
    static const uint32_t in_bits[16] = {
        0x30800000u,  // 2^-30
        0x33000000u,  // 2^-25
        0x33800000u,  // 2^-24 (smallest fp16 subnormal)
        0x33c00000u,  // 1.5 * 2^-24
        0x35800000u,  // 2^-20
        0x38000000u,  // 2^-15 (subnormal)
        0x38800000u,  // 2^-14 (smallest normal)
        0x3f801000u,  // 1 + 2^-11 (tie, even -> 1.0)
        0x3f803000u,  // 1 + 3*2^-11 (tie, even -> 1 + 2^-9)
        0x477fe000u,  // 65504
        0x477fefffu,  // just below 65520
        0x477ff000u,  // 65520 (IEEE: inf)
        0x47800000u,  // 65536
        0x49742400u,  // 1e6
        0x7f800000u,  // inf
        0x80000000u,  // -0
    };
    float    in[64];
    uint16_t out[64];
    for (int j = 0; j < 64; j++) {
        const uint32_t b = in_bits[j % 16];
        memcpy(&in[j], &b, 4);
    }
    t_cvt_f32_f16(in, out);
    printf("C f32->fp16 (activation path) value: hvx / ieee-rne\n");
    for (int j = 0; j < 16; j++) {
        uint32_t b;
        memcpy(&b, &in[j], 4);
        printf("  %08x: %04x / %04x%s\n", (unsigned) b, out[2 * j], f32_to_f16_rne(b), out[2 * j] == f32_to_f16_rne(b) ? "" : "  <- differs");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// D. HMX output overflow / cancellation

static void test_hmx_overflow(void) {
    __fp16 * act    = (__fp16 *) (g_vtcm + 0);
    __fp16 * w      = (__fp16 *) (g_vtcm + 8192);
    __fp16 * out    = (__fp16 *) (g_vtcm + 16384);
    __fp16 * scales = (__fp16 *) (g_vtcm + 32768);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    printf("D HMX fp16 output (row 0, col 0): value -> bits\n");
    // case 1: sum over 32 of 256*256 = 2^21 (overflow); case 2: 64 terms, +2^16 then -2^16 per tile (cancels to 0, the
    // first-tile partial overflows fp16); case 3: 65504 + 16 = 65520 exactly (IEEE RNE -> inf); case 4: 65504
    for (int c = 0; c < 4; c++) {
        const uint32_t n_dot = c == 1 ? 2 : 1;
        memset(act, 0, 2048 * n_dot);
        memset(w, 0, 2048 * n_dot);
        for (uint32_t kt = 0; kt < n_dot; kt++) {
            for (uint32_t k = 0; k < 32; k++) {
                float a = 0, b = 0;
                if (c == 0) { a = 256; b = 256; }
                if (c == 1) { a = kt == 0 ? 256 : -256; b = 256; }
                if (c == 2) { a = k == 0 ? 65504 : (k == 1 ? 16 : 0); b = 1; }
                if (c == 3) { a = k == 0 ? 65504 : 0; b = 1; }
                // activation tile [row-pair][k][2] row 0; weight tile [k-pair][n][2] col 0
                act[kt * 1024 + 0 * 64 + k * 2 + 0] = (__fp16) a;
                w[kt * 1024 + (k / 2) * 64 + 0 * 2 + (k % 2)] = (__fp16) b;
            }
        }
        memset(out, 0, 2048);
        t_hmx_one(out, act, w, scales, n_dot);
        uint16_t bits;
        memcpy(&bits, &out[0], 2);
        static const char * what[4] = { "2^21 (overflow)", "+2^21 -2^21 over two K tiles (0)", "65504 + 16 (65520)", "65504" };
        printf("  %s -> %04x (%g)\n", what[c], bits, (double) (float) out[0]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// E. the whole op

struct op_case {
    const char * name;
    uint32_t     k, n, m;        // out, in, tokens
    uint32_t     act_pad, dst_pad;
    uint32_t     n_threads;
    uint32_t     budget_kb;      // 0: whole VTCM
    int          probe;
    uint32_t     nc_force;
    uint32_t     ks_force;       // K split (0: solver's choice)
    const char * same_as;        // bit-identical to this earlier case
    int          corrupt;        // 1: bad magic, 2: tensor/plan mismatch, 3: DSP VTCM smaller than the plan, 4: bad split,
                                 // 5: fastdiv value differs from the DSP's, 6: VTCM base not 2 KB aligned; 7: not a
                                 // rejection, stale DMA descriptors in queues 0 and 1 before the call (see push_stale)
};

// corrupt 7: one 2D descriptor (4 rows of 128 B, DDR -> the last 4 KB of VTCM) in each of the queues 0 and 1 (those the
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

#define MAX_KEEP 32
static const char * keep_name[MAX_KEEP];
static uint32_t *   keep_out[MAX_KEEP];
static size_t       keep_n[MAX_KEEP];
static int          n_keep;

static uint16_t * g_W;
static uint32_t   g_Wk, g_Wn;
static int        g_W_mark;

static void make_w(uint32_t K, uint32_t N, uint32_t seed) {
    if (g_W && g_Wk == K && g_Wn == N) {
        return;
    }
    afree_to(g_W_mark);
    g_W  = (uint16_t *) aalloc((size_t) K * N * 2);
    g_Wk = K;
    g_Wn = N;
    const uint64_t c0 = cycles();
    for (uint32_t o = 0; o < K; o++) {
        for (uint32_t i = 0; i < N; i++) {
            g_W[(size_t) o * N + i] = gen_w_bits(seed, o, i);
        }
    }
    printf("  (W %u x %u generated in %.1f Mcycles)\n", K, N, (double) (cycles() - c0) / 1e6);
}

static void run_op_case(const struct op_case * c) {
    const uint32_t seed = 1;
    make_w(c->k, c->n, seed);
    const int mark = a_n;

    const uint32_t K = c->k, N = c->n, M = c->m;
    const uint32_t act_stride = K + c->act_pad, dst_stride = N + c->dst_pad;

    uint32_t * dy = (uint32_t *) aalloc((size_t) M * act_stride * 4);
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
    uint32_t * dx = dbuf + dst_stride;  // row 0 and row M + 1 are guard rows

    const size_t budget = c->budget_kb ? (size_t) c->budget_kb * 1024 : g_vtcm_total;
    struct htp_outprod_kernel_params kp;
    const int pr = htp_outprod_make_params(&kp, HTP_TYPE_F16, K, N, M, N * 2, act_stride, dst_stride, c->n_threads, budget,
                                           c->probe, c->nc_force, c->ks_force);
    if (pr != HTP_OUTPROD_OK) {
        printf("E %-22s plan rejected: %s\n", c->name, htp_outprod_reject_str(pr));
        g_fail++;
        afree_to(mark);
        return;
    }

    setup_ctx(c->n_threads, budget);
    if (c->corrupt == 3) {
        g_ctx->vtcm_size = (size_t) kp.vtcm_size - 2048;
    }
    if (c->corrupt == 6) {
        g_ctx->vtcm_base = g_vtcm + 1024;
        g_ctx->vtcm_size = budget - 1024;
    }

    struct htp_tensor t0, t1, td;
    memset(&t0, 0, sizeof(t0));
    memset(&t1, 0, sizeof(t1));
    memset(&td, 0, sizeof(td));
    t0.data = (uint64_t) (uintptr_t) g_W;
    t0.size = K * N * 2;
    t0.type = HTP_TYPE_F16;
    t0.ne[0] = N; t0.ne[1] = K; t0.ne[2] = 1; t0.ne[3] = 1;
    t0.nb[0] = 2; t0.nb[1] = N * 2; t0.nb[2] = N * 2 * K; t0.nb[3] = N * 2 * K;
    t1.data = (uint64_t) (uintptr_t) dy;
    t1.size = M * act_stride * 4;
    t1.type = HTP_TYPE_F32;
    t1.ne[0] = M; t1.ne[1] = K; t1.ne[2] = 1; t1.ne[3] = 1;
    t1.nb[0] = act_stride * 4; t1.nb[1] = 4; t1.nb[2] = M * act_stride * 4; t1.nb[3] = M * act_stride * 4;
    td.data = (uint64_t) (uintptr_t) dx;
    td.size = M * dst_stride * 4;
    td.type = HTP_TYPE_F32;
    td.ne[0] = N; td.ne[1] = M; td.ne[2] = 1; td.ne[3] = 1;
    td.nb[0] = 4; td.nb[1] = dst_stride * 4; td.nb[2] = M * dst_stride * 4; td.nb[3] = M * dst_stride * 4;
    if (c->corrupt == 2) {
        t1.ne[0] = M + 1;
    }

    struct htp_ops_context * octx = &g_ctx->octx;
    memset(octx, 0, sizeof(*octx));
    octx->ctx           = g_ctx;
    octx->op            = HTP_OP_OUT_PROD;
    octx->n_threads     = g_ctx->n_threads;
    octx->n_threads_div = g_ctx->n_threads_div;
    memcpy(octx->kernel_params, &kp, sizeof(kp));
    if (c->corrupt == 1) {
        ((struct htp_outprod_kernel_params *) octx->kernel_params)->magic ^= 1;
    }
    if (c->corrupt == 4) {
        ((struct htp_outprod_kernel_params *) octx->kernel_params)->k_split = 3;
    }
    if (c->corrupt == 5) {
        ((struct htp_outprod_kernel_params *) octx->kernel_params)->div_kseg.mp ^= 1;
    }
    octx->src[0] = &t0;
    octx->src[1] = &t1;
    octx->dst    = &td;
    if (c->corrupt == 7) {
        push_stale(c->n_threads);
    }
    const bool rejected = c->corrupt != 0 && c->corrupt != 7;

    const uint64_t c0     = cycles();
    const int      status = op_out_prod(octx);
    const uint64_t c1     = cycles();

    // every DMA queue the op used must be empty after it (corrupt 7: including the leftovers)
    uint32_t qleft = 0;
    for (uint32_t q = 0; q < c->n_threads; q++) {
        qleft += dma_queue_depth(g_dmaq[q]);
    }

    // canaries: guard rows, row padding; with a probe or a rejected op the whole of dX must be untouched
    const bool untouched = c->probe != 0 || rejected;
    uint64_t   cbad      = 0;
    for (size_t r = 0; r < rows_alloc; r++) {
        for (uint32_t j = 0; j < dst_stride; j++) {
            const bool inside = r >= 1 && r <= M && j < N;
            if ((!inside || untouched) && dbuf[r * dst_stride + j] != CANARY) {
                cbad++;
            }
        }
    }
    uint64_t nonfinite = 0;
    if (!untouched) {
        for (uint32_t t = 0; t < M; t++) {
            for (uint32_t i = 0; i < N; i++) {
                if ((dx[(size_t) t * dst_stride + i] & 0x7f800000u) == 0x7f800000u) {
                    nonfinite++;
                }
            }
        }
    }

    // spot check of a few outputs against an in-simulator fp32 reference (fp16 dY, as HMX multiplies)
    double spot_worst = 0;
    if (!untouched && status == HTP_STATUS_OK) {
        for (int s = 0; s < 6; s++) {
            const uint32_t t = (uint32_t) ((s * 7) % M), i = (uint32_t) ((s * 911 + 5) % N);
            float          ref = 0, mag = 0;
            for (uint32_t o = 0; o < K; o++) {
                float a, w;
                const uint32_t ab = dy[(size_t) t * act_stride + o];
                memcpy(&a, &ab, 4);
                const __fp16 wh = *(const __fp16 *) &g_W[(size_t) o * N + i];
                w = (float) wh;
                ref += (float) (__fp16) a * w;
                mag += fabsf(a * w);
            }
            float g;
            memcpy(&g, &dx[(size_t) t * dst_stride + i], 4);
            const double rel = mag > 0 ? fabs((double) g - (double) ref) / (double) mag : fabs((double) g);
            if (rel > spot_worst) {
                spot_worst = rel;
            }
            if (s < 3) {
                printf("  spot t %u i %u: got %g ref %g (sum|.| %g)\n", t, i, (double) g, (double) ref, (double) mag);
            }
        }
    }

    const int want_status = c->corrupt == 3 ? HTP_STATUS_VTCM_TOO_SMALL : (rejected ? HTP_STATUS_INVAL_PARAMS : HTP_STATUS_OK);
    bool ok = status == want_status && cbad == 0 && nonfinite == 0 && qleft == 0;

    // pack dX rows, compare with an earlier run, keep, dump for the checker
    uint32_t * packed = (uint32_t *) malloc((size_t) M * N * 4);
    for (uint32_t t = 0; t < M; t++) {
        memcpy(packed + (size_t) t * N, dx + (size_t) t * dst_stride, (size_t) N * 4);
    }
    char same[96] = "";
    if (c->same_as) {
        int found = -1;
        for (int j = 0; j < n_keep; j++) {
            if (!strcmp(keep_name[j], c->same_as)) {
                found = j;
            }
        }
        const bool eq = found >= 0 && keep_n[found] == (size_t) M * N && !memcmp(keep_out[found], packed, (size_t) M * N * 4);
        snprintf(same, sizeof(same), " bit-identical to %s: %s", c->same_as, eq ? "yes" : "NO");
        ok = ok && eq;
    }
    if (!untouched && status == HTP_STATUS_OK) {
        if (n_keep < MAX_KEEP) {
            keep_name[n_keep] = c->name;
            keep_out[n_keep]  = packed;
            keep_n[n_keep]    = (size_t) M * N;
            n_keep++;
            packed = NULL;
        }
        char fn[96];
        snprintf(fn, sizeof(fn), "out-%s.bin", c->name);
        FILE * f = fopen(fn, "wb");
        if (f) {
            fwrite(keep_out[n_keep - 1], 4, (size_t) M * N, f);
            fclose(f);
            fprintf(g_cases, "%s %u %u %u %u %u\n", c->name, seed, K, N, M, c->n_threads);
            fflush(g_cases);
        } else {
            printf("  cannot write %s\n", fn);
            ok = false;
        }
    }
    free(packed);

    printf("E %-22s K %u N %u M %u thr %u S %d mc %d nc %d actthr %d vtcm %d probe %d: status %d, canary %llu, nonfinite %llu, "
           "dma left %u, %.2f Mcycles%s -> %s\n",
           c->name, K, N, M, c->n_threads, (int) kp.k_split, (int) kp.m_chunk, (int) kp.n_chunk, (int) kp.n_act_threads, (int) kp.vtcm_size,
           c->probe, status, (unsigned long long) cbad, (unsigned long long) nonfinite, (unsigned) qleft,
           (double) (c1 - c0) / 1e6, same, ok ? "ok" : "FAIL");
    fflush(stdout);
    g_fail += !ok;
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// F. K-split saturation flags (exact values)

static int call_op(uint32_t K, uint32_t N, uint32_t M, const uint16_t * W, const float * dy, uint32_t act_stride,
                   float * dx, uint32_t dst_stride, uint32_t nthr, uint32_t ks_force, struct htp_outprod_kernel_params * kp) {
    const int pr = htp_outprod_make_params(kp, HTP_TYPE_F16, K, N, M, N * 2, act_stride, dst_stride, nthr, g_vtcm_total, 0,
                                           0, ks_force);
    if (pr != HTP_OUTPROD_OK) {
        printf("  plan rejected: %s\n", htp_outprod_reject_str(pr));
        return -1;
    }
    setup_ctx(nthr, g_vtcm_total);
    struct htp_tensor t0, t1, td;
    memset(&t0, 0, sizeof(t0));
    memset(&t1, 0, sizeof(t1));
    memset(&td, 0, sizeof(td));
    t0.data = (uint64_t) (uintptr_t) W; t0.size = K * N * 2; t0.type = HTP_TYPE_F16;
    t0.ne[0] = N; t0.ne[1] = K; t0.ne[2] = 1; t0.ne[3] = 1;
    t0.nb[0] = 2; t0.nb[1] = N * 2; t0.nb[2] = N * 2 * K; t0.nb[3] = N * 2 * K;
    t1.data = (uint64_t) (uintptr_t) dy; t1.size = M * act_stride * 4; t1.type = HTP_TYPE_F32;
    t1.ne[0] = M; t1.ne[1] = K; t1.ne[2] = 1; t1.ne[3] = 1;
    t1.nb[0] = act_stride * 4; t1.nb[1] = 4; t1.nb[2] = M * act_stride * 4; t1.nb[3] = M * act_stride * 4;
    td.data = (uint64_t) (uintptr_t) dx; td.size = M * dst_stride * 4; td.type = HTP_TYPE_F32;
    td.ne[0] = N; td.ne[1] = M; td.ne[2] = 1; td.ne[3] = 1;
    td.nb[0] = 4; td.nb[1] = dst_stride * 4; td.nb[2] = M * dst_stride * 4; td.nb[3] = M * dst_stride * 4;
    struct htp_ops_context * octx = &g_ctx->octx;
    memset(octx, 0, sizeof(*octx));
    octx->ctx           = g_ctx;
    octx->op            = HTP_OP_OUT_PROD;
    octx->n_threads     = g_ctx->n_threads;
    octx->n_threads_div = g_ctx->n_threads_div;
    memcpy(octx->kernel_params, kp, sizeof(*kp));
    octx->src[0] = &t0;
    octx->src[1] = &t1;
    octx->dst    = &td;
    return op_out_prod(octx);
}

static void test_flags(uint32_t nthr) {
    // K = 128 (two segments of 64 with S = 2), N = 64, W = 1.0; rows of dY (first 64 | last 64 columns):
    //   0: 1100 | -1100    partial 70400 overflows fp16, total 0      S=1: 0      S=2: +inf
    //   1: 937.5 | -468.75 partials 60000, -30000                     S=1: 30000  S=2: 30000
    //   2: 1023.5 | 0      partial 65504 = fp16 max (flagged)          S=1: 65504  S=2: +inf
    //   3: 0 | 0                                                       S=1: 0      S=2: 0
    //   4: 1 | 2                                                       S=1: 192    S=2: 192
    //   5: as row 0 (odd row)                                          S=1: 0      S=2: +inf
    const uint32_t K = 128, N = 64, M = 6;
    static const float a[6][2]   = { {1100, -1100}, {937.5f, -468.75f}, {1023.5f, 0}, {0, 0}, {1, 2}, {1100, -1100} };
    static const float e1[6]     = { 0, 30000, 65504, 0, 192, 0 };
    static const int   inf2[6]   = { 1, 0, 1, 0, 0, 1 };
    const int          mark      = a_n;
    uint16_t *         W         = (uint16_t *) aalloc(K * N * 2);
    float *            dy        = (float *) aalloc(M * K * 4);
    float *            dx        = (float *) aalloc(M * N * 4);
    for (uint32_t j = 0; j < K * N; j++) W[j] = 0x3c00;
    for (uint32_t t = 0; t < M; t++) {
        for (uint32_t o = 0; o < K; o++) dy[t * K + o] = a[t][o >= 64];
    }
    for (int ks = 1; ks <= 2; ks++) {
        struct htp_outprod_kernel_params kp;
        memset(dx, 0x55, M * N * 4);
        const int st = call_op(K, N, M, W, dy, K, dx, N, nthr, (uint32_t) ks, &kp);
        uint64_t bad = 0;
        for (uint32_t t = 0; t < M; t++) {
            for (uint32_t i = 0; i < N; i++) {
                const float g  = dx[t * N + i];
                const bool  ok = (ks == 2 && inf2[t]) ? (g == INFINITY) : (g == (ks == 1 ? e1[t] : e1[t] == 65504 ? 0 : e1[t]));
                if (!ok) {
                    if (bad < 6) printf("  flags S=%d row %u col %u: got %g\n", ks, t, i, (double) g);
                    bad++;
                }
            }
        }
        printf("F flags S=%d (plan S %d) thr %u: status %d, rows [%g %g %g %g %g %g], %llu wrong -> %s\n", ks, (int) kp.k_split,
               nthr, st, (double) dx[0], (double) dx[N], (double) dx[2 * N], (double) dx[3 * N], (double) dx[4 * N],
               (double) dx[5 * N], (unsigned long long) bad, (st == HTP_STATUS_OK && bad == 0) ? "ok" : "FAIL");
        g_fail += !(st == HTP_STATUS_OK && bad == 0);
    }
    afree_to(mark);
}

// ---------------------------------------------------------------------------------------------------------------------
// G. output stores of fp16 specials

static void test_out_specials(void) {
    static const uint16_t sp[8] = { 0x7bff, 0xfbff, 0x7bfe, 0x7c00, 0xfc00, 0x7e00, 0x0001, 0x3c00 };
    static const char *   nm[8] = { "65504", "-65504", "65472", "+inf", "-inf", "nan", "2^-24", "1.0" };
    __fp16 * tile = (__fp16 *) g_vtcm;
    uint16_t * th = (uint16_t *) tile;
    float    dp[2 * 32], ds[2 * 32], da[2 * 32];
    memset(tile, 0, 2048);
    for (int j = 0; j < 8; j++) {
        th[0 * 64 + j * 2 + 0]       = sp[j];  // row 0, col j
        th[0 * 64 + (8 + j) * 2 + 1] = sp[j];  // row 1, col 8 + j
    }
    t_out_plain(dp, tile, 2, 32, 32);
    t_out_split(ds, tile, 2, 32, 32, 0);
    for (int j = 0; j < 64; j++) da[j] = 1.0f;
    t_out_split(da, tile, 2, 32, 32, 1);
    printf("G output store of fp16 specials (value: plain / split-first / split-acc on 1.0, f32 bits)\n");
    uint64_t bad = 0;
    for (int j = 0; j < 8; j++) {
        uint32_t bp, bs, ba, bs1, ba1;
        memcpy(&bp, &dp[j], 4);
        memcpy(&bs, &ds[j], 4);
        memcpy(&ba, &da[j], 4);
        memcpy(&bs1, &ds[32 + 8 + j], 4);
        memcpy(&ba1, &da[32 + 8 + j], 4);
        const bool flagged = (sp[j] & 0x7fff) > 0x7bfe;
        printf("  %-7s: %08lx / %08lx / %08lx   row 1: %08lx / %08lx\n", nm[j], (unsigned long) bp, (unsigned long) bs,
               (unsigned long) ba, (unsigned long) bs1, (unsigned long) ba1);
        if (flagged && (bs != 0x7f800000u || ba != 0x7f800000u || bs1 != 0x7f800000u || ba1 != 0x7f800000u)) bad++;
        if (!flagged && (bs != bp || bs1 != bp)) bad++;
    }
    // unflagged neighbours: row 0 cols 8..15 and row 1 cols 0..7 are zero -> 0 (first) and 1.0 (accumulate)
    for (int j = 0; j < 8; j++) {
        if (ds[8 + j] != 0.0f || ds[32 + j] != 0.0f || da[8 + j] != 1.0f || da[32 + j] != 1.0f) bad++;
    }
    printf("G split flags: %llu wrong -> %s\n", (unsigned long long) bad, bad ? "FAIL" : "ok");
    g_fail += bad != 0;
}

int main(int argc, char ** argv) {
    const char * mode      = argc > 1 ? argv[1] : "quick";
    const uint32_t nthr    = argc > 2 ? (uint32_t) atoi(argv[2]) : 8;

    // HMX access: SSR.XE2 (bit 26); HVX is already enabled in the standalone simulator
    uint32_t ssr;
    asm volatile("%0 = ssr" : "=r"(ssr));
    ssr |= 1u << 26;
    asm volatile("ssr = %0; isync" ::"r"(ssr));

    g_vtcm       = (uint8_t *) (uintptr_t) (__rdcfg(__vtcm_base) << 16);
    g_vtcm_total = (size_t) __rdcfg(__tcm_size) * 1024;
    printf("outprod-sim: mode %s threads %u vtcm %p %u KB coproc 0x%x\n", mode, nthr, g_vtcm, (unsigned) (g_vtcm_total / 1024),
           (unsigned) __rdcfg(__coproc_type));
    if (g_vtcm_total < 8 * 1024 * 1024) {
        printf("need a simulator variant with 8 MB VTCM and HMX (-mv81nb_1, -mv79q_1)\n");
        return 2;
    }

    g_ctx = (struct htp_context *) aalloc(sizeof(struct htp_context));
    for (int i = 0; i < MAXQ; i++) {
        g_dmaq[i] = dma_queue_init(aalloc(dma_queue_sizeof(256)), 256, &g_dma_trace[i]);  // zeroed trace: no events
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
    g_W_mark = a_n;

    const bool one = !strcmp(mode, "one");  // debugging: only the first op case
    if (!one) {
        test_wconv(nthr);
        test_wconv(3);
        test_wconv(1);
        test_act(45, 256, 32, nthr);   // 2 tile rows < threads: column split
        test_act(200, 256, 0, 3);      // 7 tile rows >= 3 threads: 32-row tasks
        test_act(7, 2560, 0, 1);       // one thread
        test_cvt_range();
        test_hmx_overflow();
        test_out_specials();
        test_flags(nthr);
        test_flags(1);
    }

    // GDN shapes (K = out, N = in): in_proj_qkv (8192, 2560), in_proj_z (4096, 2560), out_proj (2560, 4096), a/b (32, 2560)
    //  name             K     N     M  act dst thr budget probe nc  ks  same_as      corrupt
    static const struct op_case quick[] = {
        { "z_m33",        4096, 2560,  33, 0,  0, 0,    0, 0,   0, 1, NULL,          0 },
        { "z_m33_t1",     4096, 2560,  33, 0,  0, 1,    0, 0,   0, 1, "z_m33",       0 },
        { "z_m33_t3",     4096, 2560,  33, 0,  0, 3,    0, 0,   0, 1, "z_m33",       0 },
        { "z_m33_again",  4096, 2560,  33, 0,  0, 0,    0, 0,   0, 1, "z_m33",       0 },
        { "z_m33_pad",    4096, 2560,  33, 32, 64, 0,   0, 0,   0, 1, "z_m33",       0 },
        { "z_m33_nc64",   4096, 2560,  33, 0,  0, 0,    0, 0,  64, 1, "z_m33",       0 },
        { "z_m33_2blk",   4096, 2560,  33, 0,  0, 0, 2400, 0,  64, 1, "z_m33",       0 },
        { "z2_m33",       4096, 2560,  33, 0,  0, 0,    0, 0,   0, 2, NULL,          0 },
        { "z2_m33_t3",    4096, 2560,  33, 0,  0, 3,    0, 0,   0, 2, "z2_m33",      0 },
        { "z2_m33_pad",   4096, 2560,  33, 32, 64, 0,   0, 0,   0, 2, "z2_m33",      0 },
        { "z2_m33_nc64",  4096, 2560,  33, 0,  0, 0,    0, 0,  64, 2, "z2_m33",      0 },
        { "z2_m33_2blk",  4096, 2560,  33, 0,  0, 0, 1200, 0,  64, 2, "z2_m33",      0 },
        { "z4_m33",       4096, 2560,  33, 0,  0, 0,    0, 0,   0, 4, NULL,          0 },
        { "z_m1",         4096, 2560,   1, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "out_m7",       2560, 4096,   7, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "out_m100_blk", 2560, 4096, 100, 0,  0, 0, 1600, 0,  64, 1, NULL,          0 },
        { "out_m100",     2560, 4096, 100, 0,  0, 0,    0, 0,   0, 1, "out_m100_blk", 0 },
        { "ab_m33",         32, 2560,  33, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "qkv_m7",       8192, 2560,   7, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "qkv2_m40",     8192, 2560,  40, 0,  0, 0,    0, 0,   0, 2, NULL,          0 },
        { "qkv2_m40_t3",  8192, 2560,  40, 0,  0, 3,    0, 0, 128, 2, "qkv2_m40",    0 },
        { "z_probe1",     4096, 2560,  33, 0,  0, 0,    0, 1,   0, 1, NULL,          0 },
        { "z_probe2",     4096, 2560,  33, 0,  0, 0,    0, 2,   0, 1, NULL,          0 },
        { "z_probe3",     4096, 2560,  33, 0,  0, 0,    0, 3,   0, 1, NULL,          0 },
        { "z2_probe1",    4096, 2560,  33, 0,  0, 0,    0, 1,   0, 2, NULL,          0 },
        { "z2_probe3",    4096, 2560,  33, 0,  0, 0,    0, 3,   0, 2, NULL,          0 },
        { "z_badmagic",   4096, 2560,  33, 0,  0, 0,    0, 0,   0, 0, NULL,          1 },
        { "z_badshape",   4096, 2560,  33, 0,  0, 0,    0, 0,   0, 0, NULL,          2 },
        { "z_smallvtcm",  4096, 2560,  33, 0,  0, 0,    0, 0,   0, 0, NULL,          3 },
        { "z_badsplit",   4096, 2560,  33, 0,  0, 0,    0, 0,   0, 2, NULL,          4 },
        { "z_badfastdiv", 4096, 2560,  33, 0,  0, 0,    0, 0,   0, 2, NULL,          5 },
        { "z_vtcmalign",  4096, 2560,  33, 0,  0, 0,    0, 0,   0, 2, NULL,          6 },
        { "z_probe4",     4096, 2560,  33, 0,  0, 0,    0, 4,   0, 1, NULL,          0 },
        { "z2_probe4",    4096, 2560,  33, 0,  0, 0,    0, 4,   0, 2, NULL,          0 },
        { "z_m33_stale",  4096, 2560,  33, 0,  0, 0,    0, 0,   0, 1, "z_m33",       7 },
        { "z_m33_stale_t1", 4096, 2560, 33, 0, 0, 1,    0, 0,   0, 1, "z_m33",       7 },
    };
    static const struct op_case full[] = {
        { "qkv_m33",      8192, 2560,  33, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "qkv_m64",      8192, 2560,  64, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "qkv_m300",     8192, 2560, 300, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "qkv8_m33",     8192, 2560,  33, 0,  0, 0,    0, 0,   0, 8, NULL,          0 },
        { "z_m429",       4096, 2560, 429, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
        { "out_m429",     2560, 4096, 429, 0,  0, 0,    0, 0,   0, 0, NULL,          0 },
    };

    for (size_t i = 0; i < (one ? 1 : sizeof(quick) / sizeof(quick[0])); i++) {
        struct op_case c = quick[i];
        if (c.n_threads == 0) {
            c.n_threads = nthr;
        }
        run_op_case(&c);
    }
    if (!strcmp(mode, "full")) {
        for (size_t i = 0; i < sizeof(full) / sizeof(full[0]); i++) {
            struct op_case c = full[i];
            if (c.n_threads == 0) {
                c.n_threads = nthr;
            }
            run_op_case(&c);
        }
    }
    fclose(g_cases);

    printf("outprod-sim: %llu failures -> %s\n", (unsigned long long) g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
