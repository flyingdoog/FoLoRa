// Native checker for the Q8_0 OUT_PROD prototype runs (q8/main.c): regenerates W (gen-q8.h) and dY (../gen.h)
// bit-identically and computes per case (dX[t][i] = sum_o dY[t][o] * W[o][i]):
//   nmse32   vs ref32 = fp64 sum of f32 dY x (q * d) (the CPU backend's fp32 dequant is exact: q*d fits in f32);
//            gate <= 1e-6 (the N4 target), worst per-token-row NMSE gate <= 1e-5
//   nmse16   vs ref16 = fp64 sum of fp16(dY) x fp16(q * d) (what HMX multiplies): the fp16 output rounding alone
//   ulp16    outputs that are not the correctly rounded fp16 of ref16, and the worst distance in fp16 ulps
//   zero rows of dY must give exactly 0; no non-finite outputs
// build: gcc -O2 -o check check.c -lm ; run: ./check [cases.txt]
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gen-q8.h"

static float bits_f(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static double h2d(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, f = h & 1023;
    double    v = e == 0 ? ldexp((double) f, -24) : e == 31 ? (f ? NAN : INFINITY) : ldexp((double) (f | 1024), e - 25);
    return s ? -v : v;
}

static double round16(double x) {
    return (double) (_Float16) x;
}

static double ulp16(double x) {
    const double a = fabs(x);
    if (a < ldexp(1.0, -14)) {
        return ldexp(1.0, -24);
    }
    int e;
    frexp(a, &e);
    return ldexp(1.0, e - 1 - 10);
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "cases.txt";
    FILE *       fc   = fopen(path, "r");
    if (!fc) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    char     name[128], form[16];
    unsigned seed, K, N, M;
    int      n_cases = 0, n_fail = 0;
    float *  W = NULL, *W16 = NULL;
    unsigned wK = 0, wN = 0, wseed = ~0u;
    while (fscanf(fc, "%127s %u %u %u %u %15s", name, &seed, &K, &N, &M, form) == 6) {
        if (!W || wK != K || wN != N || wseed != seed) {
            free(W);
            free(W16);
            W   = (float *) malloc((size_t) K * N * 4);
            W16 = (float *) malloc((size_t) K * N * 4);
            for (unsigned o = 0; o < K; o++) {
                for (unsigned i = 0; i < N; i++) {
                    const double d = h2d(genq8_d_bits(seed, o, i / 32));
                    const double w = (double) genq8_q(seed, o, i) * d;  // exact in f32
                    W[(size_t) o * N + i]   = (float) w;
                    W16[(size_t) o * N + i] = (float) round16(w);
                }
            }
            wK = K; wN = N; wseed = seed;
        }
        char fn[192];
        snprintf(fn, sizeof(fn), "out-%s.bin", name);
        FILE * fo = fopen(fn, "rb");
        float * dx = (float *) malloc((size_t) M * N * 4);
        if (!fo || fread(dx, 4, (size_t) M * N, fo) != (size_t) M * N) {
            printf("%-16s cannot read %s\n", name, fn);
            n_fail++;
            if (fo) fclose(fo);
            free(dx);
            continue;
        }
        fclose(fo);
        double * r32 = (double *) calloc(N, 8);
        double * r16 = (double *) calloc(N, 8);
        double   num32 = 0, den32 = 0, num16 = 0, den16 = 0, worst_row = 0, worst_ulp = 0;
        long     not_rn = 0, nonfinite = 0, zero_row_bad = 0;
        for (unsigned t = 0; t < M; t++) {
            memset(r32, 0, N * 8);
            memset(r16, 0, N * 8);
            bool zero_row = true;
            for (unsigned o = 0; o < K; o++) {
                const float a = bits_f(gen_dy_bits(seed, t, o));
                if (a == 0.0f) {
                    continue;
                }
                zero_row = false;
                const double a32 = a, a16 = round16(a);
                const float * wr = W + (size_t) o * N, *wr16 = W16 + (size_t) o * N;
                for (unsigned i = 0; i < N; i++) {
                    r32[i] += a32 * wr[i];
                    r16[i] += a16 * wr16[i];
                }
            }
            double rn = 0, rd = 0;
            for (unsigned i = 0; i < N; i++) {
                const double g = dx[(size_t) t * N + i];
                if (!isfinite(g)) {
                    nonfinite++;
                    continue;
                }
                if (zero_row && g != 0.0) {
                    zero_row_bad++;
                }
                const double e32 = g - r32[i], e16 = g - r16[i];
                rn += e32 * e32;
                rd += r32[i] * r32[i];
                num16 += e16 * e16;
                den16 += r16[i] * r16[i];
                if (g != round16(r16[i])) {
                    not_rn++;
                }
                const double u = fabs(e16) / ulp16(r16[i]);
                if (u > worst_ulp) {
                    worst_ulp = u;
                }
            }
            num32 += rn;
            den32 += rd;
            const double row = rd > 0 ? rn / rd : (rn > 0 ? 1.0 : 0.0);
            if (row > worst_row) {
                worst_row = row;
            }
        }
        const double nmse32 = den32 > 0 ? num32 / den32 : 0, nmse16 = den16 > 0 ? num16 / den16 : 0;
        const bool   ok     = nmse32 <= 1e-6 && worst_row <= 1e-5 && nonfinite == 0 && zero_row_bad == 0;
        printf("%-16s %-2s K %5u N %5u M %4u: nmse32 %.2e (row max %.2e) nmse16 %.2e, not-RN %ld of %u (worst %.2f ulp), "
               "nonfinite %ld, zero-row violations %ld -> %s\n",
               name, form, K, N, M, nmse32, worst_row, nmse16, not_rn, M * N, worst_ulp, nonfinite, zero_row_bad,
               ok ? "PASS" : "FAIL");
        n_cases++;
        n_fail += !ok;
        free(r32);
        free(r16);
        free(dx);
    }
    fclose(fc);
    printf("checked %d cases, %d failures -> %s\n", n_cases, n_fail, n_fail ? "FAIL" : "PASS");
    return n_fail ? 1 : 0;
}
