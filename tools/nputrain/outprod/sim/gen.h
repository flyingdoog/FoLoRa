// Deterministic OUT_PROD test data, bit-identical in the hexagon-sim harness (main.c) and the native checker (check.c).
// Integer-only (counter-based hash, bits assembled directly), so no floating-point library differences.
//   W  [K = out][N = in] fp16: sign random, |w| log-uniform in [2^-10, 2^-4) (rms about 0.02, like the frozen weights)
//   dY [M][K] f32: sign random, |dy| log-uniform over 22 binades below the row maximum 2^12 (the client scales each row
//      by 2^e so that its max is about 2^12); row kinds: every 13th row is all zero, every 17th row has 1/4 zeros.
#ifndef OUTPROD_SIM_GEN_H
#define OUTPROD_SIM_GEN_H

#include <stdint.h>

// 32-bit finalizer (murmur3 fmix32); three per element, cheap on the simulated DSP (no 64-bit multiplies)
static inline uint32_t gen_fmix(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

static inline uint64_t gen_mix(uint64_t x) {
    const uint32_t h = gen_fmix((uint32_t) (x >> 32) ^ 0x9E3779B9u);
    const uint32_t a = gen_fmix((uint32_t) x ^ h);
    const uint32_t b = gen_fmix(a ^ 0x7F4A7C15u);
    return ((uint64_t) b << 32) | a;
}

static inline uint16_t gen_w_bits(uint32_t seed, uint32_t o, uint32_t i) {
    const uint64_t r = gen_mix(((uint64_t) seed << 48) ^ ((uint64_t) o << 24) ^ i ^ 0x5700000000000000ull);
    const uint32_t e = 5 + (uint32_t) ((((r >> 10) & 0xffff) * 6) >> 16);  // biased fp16 exponent 5..10 (no division)
    const uint32_t f = (uint32_t) (r & 0x3ff);
    const uint32_t s = (uint32_t) ((r >> 40) & 1);
    return (uint16_t) ((s << 15) | (e << 10) | f);
}

static inline uint32_t gen_dy_bits(uint32_t seed, uint32_t t, uint32_t o) {
    if (t % 13 == 12) {
        return 0;  // zero row
    }
    const uint64_t r = gen_mix(((uint64_t) (seed + 1) << 48) ^ ((uint64_t) t << 24) ^ o ^ 0xD700000000000000ull);
    if (t % 17 == 16 && ((r >> 44) & 3) == 0) {
        return 0;
    }
    const uint32_t e = 127 + 11 - (uint32_t) ((((r >> 23) & 0xffff) * 23) >> 16);  // 2^-11 .. 2^11 (x mantissa)
    const uint32_t f = (uint32_t) (r & 0x7fffff);
    const uint32_t s = (uint32_t) ((r >> 50) & 1);
    return (s << 31) | (e << 23) | f;
}

#endif
