// Plan table and per-call time estimates of the Q8_0 OUT_PROD formulations (nputrain N4), from hexagon-sim cycles per
// 32x32 tile (run_q8.sh MODE=timing) and device constants. Native; uses q8-plan.h (the prototypes' layout and solver).
// Device model (route 1's sim model, research/npu/NOTES.md section 2): HVX device time = sim cycles/tile x tiles /
// (threads x clock); HMX per 32x32x32 tile multiply and the DMA bandwidths are device constants (below, provisional where
// marked). Per pass: dY tiles (max of their f32 DMA and conversion), then per N chunk max(W DMA, HMX, W conversion +
// previous chunk's store), prologue and epilogue as in q8-plan.h.
// build: gcc -O2 -o q8_plan_table q8_plan_table.c -lm
// usage: q8_plan_table <v81|v79> F A1 A2 T ACT OUTP OUTF OUTA [dma_GBps] [hmx_tflops] [hvx_mult]
//        (sim cycles per tile: forward dequant, transposing dequants A1/A2, tile transpose, dY f32->fp16, output store
//        plain / split-first / split-accumulate; hvx_mult: device HVX cost as a multiple of the sim cycles, default 1)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q8-plan.h"

struct arch {
    const char * name;
    unsigned     threads;
    double       ghz;        // HVX clock
    double       dma_gbps;   // W tile-column DMA, 1088-byte rows (provisional: v79 measured 37-46 GB/s at 512-byte rows)
    double       act_gbps;   // dY f32 rows, per-thread queues (provisional)
    double       hmx_tflops; // HMX fp16 (v79: 14 in the F16 time model; v81: forward Q8_0 measured 16-20 TFLOPS)
};

static const struct arch ARCHS[] = {
    { "v81", 8, 2.035, 45.0, 40.0, 20.0 },
    { "v79", 6, 2.1, 45.0, 40.0, 14.0 },
};

int main(int argc, char ** argv) {
    if (argc < 10) {
        fprintf(stderr, "usage: %s <v81|v79> F A1 A2 T ACT OUTP OUTF OUTA [dma_GBps] [hmx_tflops]\n", argv[0]);
        return 1;
    }
    struct arch A = !strcmp(argv[1], "v79") ? ARCHS[1] : ARCHS[0];
    const double cF = atof(argv[2]), cA1 = atof(argv[3]), cA2 = atof(argv[4]), cT = atof(argv[5]), cACT = atof(argv[6]);
    const double cOP = atof(argv[7]), cOF = atof(argv[8]), cOA = atof(argv[9]);
    if (argc > 10) A.dma_gbps = atof(argv[10]);
    if (argc > 11) A.hmx_tflops = atof(argv[11]);
    const double hvx_mult = argc > 12 ? atof(argv[12]) : 1.0;
    const double hv = hvx_mult / (A.threads * A.ghz);  // ns per sim cycle of HVX work spread over all threads
    const double dma_tile = 1088.0 / A.dma_gbps;  // ns
    const double act_dma  = 4096.0 / A.act_gbps;  // ns per dY tile (32 x 32 f32)
    const double hmx_tile = 65536.0 / (A.hmx_tflops * 1e3);
    printf("%s: %u threads x %.3f GHz, W DMA %.0f GB/s (%.1f ns/tile), dY DMA %.0f GB/s, HMX %.0f TFLOPS (%.2f ns/tile)\n",
           A.name, A.threads, A.ghz, A.dma_gbps, dma_tile, A.act_gbps, A.hmx_tflops, hmx_tile);
    printf("sim cycles/tile: F %.1f A1 %.1f A2 %.1f T %.1f ACT %.1f OUT %.1f/%.1f/%.1f\n", cF, cA1, cA2, cT, cACT, cOP, cOF, cOA);

    // per-formulation costs
    struct q8p_cost c[3];
    const char *    fn[3] = { "a1", "a2", "b" };
    for (int f = 0; f < 3; f++) {
        const double w   = f == 0 ? cA1 : f == 1 ? cA2 : cF;
        const double tr  = f == 2 ? cT : 0;  // (b): every dY tile and every output tile is transposed once
        c[f].dma_w_tile   = dma_tile;
        c[f].hmx_tile     = hmx_tile;
        c[f].w_tile       = w * hv;
        c[f].out_tile     = (cOP + tr) * hv;
        c[f].out_tile_acc = (0.5 * (cOF + cOA) + tr) * hv;
        c[f].act_tile     = fmax(act_dma, (cACT + tr) * hv);
        c[f].pass         = 20000;
        c[f].chunk        = 3000;
    }
    static const struct { const char * name; unsigned in, out; } sh[] = {
        { "gate/up", 2560, 9216 }, { "down", 9216, 2560 }, { "q", 2560, 8192 }, { "k/v", 2560, 1024 }, { "o", 4096, 2560 },
    };
    static const unsigned ms[] = { 1, 32, 64, 128, 256, 429, 840, 1104, 2048 };
    const size_t vtcm = 8u << 20;
    printf("\n%-8s %5s %5s %5s | %-26s | %-26s | %-26s | b/a2\n", "shape", "in", "out", "M", "a1: S  mc  nc  ms  TFLOPS",
           "a2: S  mc  nc  ms  TFLOPS", "b:  S  mc  nc  ms  TFLOPS");
    double sum[3][9] = { { 0 } };
    for (unsigned s = 0; s < sizeof(sh) / sizeof(sh[0]); s++) {
        for (unsigned j = 0; j < sizeof(ms) / sizeof(ms[0]); j++) {
            const unsigned K = sh[s].out, N = sh[s].in, M = ms[j];
            double         t[3];
            printf("%-8s %5u %5u %5u", sh[s].name, N, K, M);
            for (int f = 0; f < 3; f++) {
                unsigned S, mc, nc;
                size_t   vt;
                if (!q8p_solve(&c[f], K, N, M, A.threads, vtcm, 0, 0, 0, &S, &mc, &nc, &vt, &t[f])) {
                    printf(" | %-26s", "no plan");
                    t[f] = NAN;
                    continue;
                }
                printf(" | %u %4u %4u %6.3f %6.2f", S, mc, nc, t[f] / 1e6, 2.0 * M * N * K / t[f] / 1e3);
                sum[f][j] += t[f];
            }
            printf(" | %.3f\n", t[2] / t[1]);
        }
    }
    printf("\nsum over the 5 shapes (ms per layer-set at M):\n%5s %8s %8s %8s  b/a2\n", "M", "a1", "a2", "b");
    for (unsigned j = 0; j < sizeof(ms) / sizeof(ms[0]); j++) {
        printf("%5u %8.3f %8.3f %8.3f  %.3f\n", ms[j], sum[0][j] / 1e6, sum[1][j] / 1e6, sum[2][j] / 1e6, sum[2][j] / sum[1][j]);
    }

    // where the time goes for one shape and M: the per-call totals of each resource (no overlap)
    printf("\nper-call resource totals (ms, no overlap), solver's plan: DMA_W, HMX, HVX W-conv, HVX out, HVX+DMA dY\n");
    for (unsigned s = 0; s < sizeof(sh) / sizeof(sh[0]); s++) {
        for (unsigned j = 0; j < sizeof(ms) / sizeof(ms[0]); j++) {
            const unsigned M = ms[j];
            if (M != 64 && M != 840 && M != 2048) continue;
            const unsigned K = sh[s].out, N = sh[s].in;
            printf("%-8s M %4u", sh[s].name, M);
            for (int f = 1; f < 3; f++) {
                unsigned S, mc, nc;
                size_t   vt;
                double   tt;
                if (!q8p_solve(&c[f], K, N, M, A.threads, vtcm, 0, 0, 0, &S, &mc, &nc, &vt, &tt)) continue;
                const double mblk = ceil((double) M / mc), wt = (double) (K / 32) * (N / 32) * mblk;
                const double mt = ceil(M / 32.0), ot = mt * (N / 32) * S, at = mt * (K / 32);
                printf("  %s: %.3f %.3f %.3f %.3f %.3f", fn[f], wt * c[f].dma_w_tile / 1e6,
                       mt * (N / 32) * (K / 32) * c[f].hmx_tile / 1e6, wt * c[f].w_tile / 1e6,
                       ot * (S == 1 ? c[f].out_tile : c[f].out_tile_acc) / 1e6, at * c[f].act_tile / 1e6);
            }
            printf("\n");
        }
    }
    return 0;
}
