// Native checker for the hexagon-sim OUT_PROD runs (main.c): regenerates W and dY (gen.h, bit-identical), computes the
// fp64 reference and reports, per case:
//   nmse32   vs ref32 = sum_o dY * W (fp32 dY, the CPU fp32 reference), gate <= 1e-6
//   nmse16   vs ref16 = sum_o fp16(dY) * W (what HMX multiplies), i.e. the output rounding alone
//   rownmse  worst per-token-row NMSE vs ref32 (one bad tile or row cannot hide in the average), gate <= 1e-5
//   ulp16    worst |dX - ref16| in fp16 ulps of ref16, and how many outputs are not the correctly rounded fp16 of ref16
//   zero rows (dY row all zero) must give exactly 0; no non-finite outputs
// build: gcc -O2 -o check check.c -lm ; run: ./check [cases.txt]
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gen.h"

static double h2d(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, f = h & 1023;
    double    v;
    if (e == 0) {
        v = ldexp((double) f, -24);
    } else if (e == 31) {
        v = f ? NAN : INFINITY;
    } else {
        v = ldexp((double) (f | 1024), e - 25);
    }
    return s ? -v : v;
}

static float bits_f(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// IEEE -> fp16 (RNE) via _Float16 (x86-64 gcc >= 12, software conversion)
static double round16(double x) {
    return (double) (_Float16) x;
}

static double ulp16(double x) {
    const double a = fabs(x);
    if (a < ldexp(1.0, -14)) {
        return ldexp(1.0, -24);
    }
    int e;
    frexp(a, &e);  // a = m * 2^e, m in [0.5, 1)
    return ldexp(1.0, e - 1 - 10);
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "cases.txt";
    FILE *       fc   = fopen(path, "r");
    if (!fc) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    char     name[128];
    unsigned seed, K, N, M, thr;
    int      n_fail = 0, n_cases = 0;
    while (fscanf(fc, "%127s %u %u %u %u %u", name, &seed, &K, &N, &M, &thr) == 6) {
        double * W   = malloc((size_t) K * N * sizeof(double));
        double * d32 = malloc((size_t) M * K * sizeof(double));
        double * d16 = malloc((size_t) M * K * sizeof(double));
        float *  got = malloc((size_t) M * N * sizeof(float));
        double * r32 = calloc((size_t) N, sizeof(double));
        double * r16 = calloc((size_t) N, sizeof(double));
        if (!W || !d32 || !d16 || !got || !r32 || !r16) {
            fprintf(stderr, "out of memory\n");
            return 2;
        }
        for (unsigned o = 0; o < K; o++) {
            for (unsigned i = 0; i < N; i++) {
                W[(size_t) o * N + i] = h2d(gen_w_bits(seed, o, i));
            }
        }
        for (unsigned t = 0; t < M; t++) {
            for (unsigned o = 0; o < K; o++) {
                const double v            = (double) bits_f(gen_dy_bits(seed, t, o));
                d32[(size_t) t * K + o] = v;
                d16[(size_t) t * K + o] = round16(v);
            }
        }
        char fn[160];
        snprintf(fn, sizeof(fn), "out-%s.bin", name);
        FILE * fo = fopen(fn, "rb");
        if (!fo || fread(got, sizeof(float), (size_t) M * N, fo) != (size_t) M * N) {
            printf("%-22s cannot read %s\n", name, fn);
            n_fail++;
            continue;
        }
        fclose(fo);

        double   num32 = 0, den32 = 0, num16 = 0, den16 = 0, worst_row = 0, worst_ulp = 0;
        uint64_t not_rounded = 0, nonfinite = 0, zero_bad = 0;
        for (unsigned t = 0; t < M; t++) {
            memset(r32, 0, N * sizeof(double));
            memset(r16, 0, N * sizeof(double));
            bool zero_row = true;
            for (unsigned o = 0; o < K; o++) {
                const double a32 = d32[(size_t) t * K + o], a16 = d16[(size_t) t * K + o];
                if (a32 != 0) {
                    zero_row = false;
                }
                const double * w = W + (size_t) o * N;
                for (unsigned i = 0; i < N; i++) {
                    r32[i] += a32 * w[i];
                    r16[i] += a16 * w[i];
                }
            }
            double rn = 0, rd = 0;
            for (unsigned i = 0; i < N; i++) {
                const double g = (double) got[(size_t) t * N + i];
                if (!isfinite(g)) {
                    nonfinite++;
                    continue;
                }
                if (zero_row && g != 0) {
                    zero_bad++;
                }
                num32 += (g - r32[i]) * (g - r32[i]);
                den32 += r32[i] * r32[i];
                num16 += (g - r16[i]) * (g - r16[i]);
                den16 += r16[i] * r16[i];
                rn += (g - r32[i]) * (g - r32[i]);
                rd += r32[i] * r32[i];
                const double u = fabs(g - r16[i]) / ulp16(r16[i]);
                if (u > worst_ulp) {
                    worst_ulp = u;
                }
                if (g != round16(r16[i])) {
                    not_rounded++;
                }
            }
            if (rd > 0 && rn / rd > worst_row) {
                worst_row = rn / rd;
            }
        }
        const double nmse32 = den32 > 0 ? num32 / den32 : 0, nmse16 = den16 > 0 ? num16 / den16 : 0;
        const bool   ok     = nmse32 <= 1e-6 && worst_row <= 1e-5 && nonfinite == 0 && zero_bad == 0;
        printf("%-22s K %5u N %5u M %4u thr %u: nmse32 %.3e nmse16 %.3e rownmse %.3e ulp16 %.3f not-rounded %llu/%llu "
               "nonfinite %llu zero-rows-bad %llu -> %s\n",
               name, K, N, M, thr, nmse32, nmse16, worst_row, worst_ulp, (unsigned long long) not_rounded,
               (unsigned long long) M * N, (unsigned long long) nonfinite, (unsigned long long) zero_bad, ok ? "PASS" : "FAIL");
        n_fail += !ok;
        n_cases++;
        free(W); free(d32); free(d16); free(got); free(r32); free(r16);
    }
    fclose(fc);
    printf("checked %d cases, %d failures -> %s\n", n_cases, n_fail, (n_fail == 0 && n_cases > 0) ? "PASS" : "FAIL");
    return (n_fail == 0 && n_cases > 0) ? 0 : 1;
}
