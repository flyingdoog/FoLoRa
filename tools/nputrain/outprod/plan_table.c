// Prints the OUT_PROD plans (htp/outprod-ops.h: the solver and time model the host runs and the DSP checks) for the
// Qwen3.5-4B frozen-weight shapes: F16 GDN projections and Q8_0 MLP / attention projections (nputrain N3/N4).
// Per shape and token count: K split, segment, M block, N chunk, M blocks, N chunks, VTCM, W bytes read per call and the
// model's time estimate (ms) and TFLOPS.
// build (native): gcc -O2 -I ggml/src/ggml-hexagon/htp -o plan_table tools/nputrain/outprod/plan_table.c
// usage: plan_table [vtcm_mb 8] [threads 8] [ks_force 0] [shape list, default all]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "outprod-ops.h"

int main(int argc, char ** argv) {
    const size_t   vtcm = (argc > 1 ? (size_t) atoi(argv[1]) : 8) << 20;
    const uint32_t nthr = argc > 2 ? (uint32_t) atoi(argv[2]) : 8;
    const uint32_t ksf  = argc > 3 ? (uint32_t) atoi(argv[3]) : 0;
    const char *   only = argc > 4 ? argv[4] : NULL;
    static const struct { const char * name; uint32_t in, out; int wtype; } sh[] = {
        {"qkv", 2560, 8192, HTP_TYPE_F16}, {"z", 2560, 4096, HTP_TYPE_F16}, {"out", 4096, 2560, HTP_TYPE_F16},
        {"ab", 2560, 32, HTP_TYPE_F16},    {"gate", 2560, 9216, HTP_TYPE_Q8_0}, {"down", 9216, 2560, HTP_TYPE_Q8_0},
        {"q", 2560, 8192, HTP_TYPE_Q8_0},  {"kv", 2560, 1024, HTP_TYPE_Q8_0},   {"o", 4096, 2560, HTP_TYPE_Q8_0},
    };
    static const uint32_t ms[] = {1, 32, 64, 128, 256, 429, 744, 840, 1104, 2048};
    printf("magic 0x%08x vtcm %zu threads %u ks_force %u\n", (unsigned) HTP_OUTPROD_MAGIC, vtcm, nthr, ksf);
    printf("shape type    in   out     M  S    ks   mc   nc mblk nchunk vtcm_KB  W_MB/call est_ms TFLOPS\n");
    for (size_t s = 0; s < sizeof(sh) / sizeof(sh[0]); s++) {
        if (only && !strstr(only, sh[s].name)) {
            continue;
        }
        for (size_t j = 0; j < sizeof(ms) / sizeof(ms[0]); j++) {
            const uint32_t K = sh[s].out, N = sh[s].in, M = ms[j];
            const int      wt = sh[s].wtype;
            struct htp_outprod_kernel_params p;
            const int r = htp_outprod_make_params(&p, wt, K, N, M, htp_outprod_w_row_bytes(wt, N), K, N, nthr, vtcm, 0, 0,
                                                  ksf);
            const char * tn = wt == HTP_TYPE_Q8_0 ? "q8_0" : "f16 ";
            if (r) {
                printf("%-5s %s %5u %5u %5u  rejected: %s\n", sh[s].name, tn, N, K, M, htp_outprod_reject_str(r));
                continue;
            }
            const uint32_t mb  = (M + p.m_chunk - 1) / p.m_chunk, nch = (N + p.n_chunk - 1) / p.n_chunk;
            const double   est = htp_outprod_est_ns(wt, K, N, M, p.k_split, p.m_chunk, p.n_chunk) / 1e6;
            const double   wmb = (double) mb * K * p.w_row_bytes / 1e6;
            printf("%-5s %s %5u %5u %5u %2d %5d %4d %4d %4u %6u %7d %10.1f %6.3f %6.2f\n", sh[s].name, tn, N, K, M,
                   (int) p.k_split, (int) p.k_seg, (int) p.m_chunk, (int) p.n_chunk, mb, nch, (int) p.vtcm_size / 1024, wmb,
                   est, 2.0 * M * N * K / (est * 1e9));
        }
    }
    return 0;
}
