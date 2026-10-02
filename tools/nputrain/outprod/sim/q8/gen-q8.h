// Deterministic Q8_0 test weights for the Q8_0 OUT_PROD prototypes, bit-identical on the simulated DSP (main.c) and in
// the native checker (check.c). Integer-only. dY comes from ../gen.h (gen_dy_bits).
//   W [K = out][N = in]: block (o, b) = in columns [32b, 32b + 32) of out row o has an fp16 scale d and 32 int8 quants.
//   scale kinds (by hash): 1/64 zero, 1/64 fp16 subnormal, 1/64 negative, else 2^-13 .. 2^-9 with a random mantissa
//   (|W| up to about 0.5, rms about 0.025 like the frozen weights). Stress seeds (seed & 0x100, per-tile dequant tests
//   only): also 1/64 large scales 32..64 (products up to 8128; with client-scaled dY such weights overflow the fp16 dX).
//   quants: triangular on [-127, 127]; 1/256 are -128 (representable, never produced by ggml's quantizer), 1/256 are 127.
// Tiled layout (Tandem repack_q8_0_tiled): tile (ct = o/32, kt = i/32) at ((ct * (N/32)) + kt) * 1088; quant of (o, i)
// at byte ((i%32)/2)*64 + 2*(o%32) + (i%2); scales of the tile's 32 rows at +1024 (fp16, row order).
#ifndef OUTPROD_SIM_GEN_Q8_H
#define OUTPROD_SIM_GEN_Q8_H

#include <stdint.h>
#include "../gen.h"

static inline uint16_t genq8_d_bits(uint32_t seed, uint32_t o, uint32_t b) {
    const uint64_t r    = gen_mix(((uint64_t) (seed + 7) << 48) ^ ((uint64_t) o << 20) ^ b ^ 0x5100000000000000ull);
    const uint32_t kind = (uint32_t) (r >> 58);  // 0..63
    const uint32_t f    = (uint32_t) (r & 0x3ff);
    if (kind == 0) {
        return 0;                                   // zero block
    }
    if (kind == 1) {
        return (uint16_t) (f | 1);                  // subnormal scale
    }
    if (kind == 2 && (seed & 0x100)) {
        return (uint16_t) ((20u << 10) | f);        // 32 .. 64 (stress seeds only)
    }
    const uint32_t e = 2 + (uint32_t) ((((r >> 12) & 0xffff) * 5) >> 16);  // biased exponent 2..6: 2^-13 .. 2^-9
    const uint32_t s = kind == 3 ? 0x8000u : 0;     // negative scale
    return (uint16_t) (s | (e << 10) | f);
}

static inline int8_t genq8_q(uint32_t seed, uint32_t o, uint32_t i) {
    const uint64_t r = gen_mix(((uint64_t) (seed + 3) << 48) ^ ((uint64_t) o << 24) ^ i ^ 0x5300000000000000ull);
    const uint32_t c = (uint32_t) (r & 0xff);
    if (c == 0) {
        return -128;
    }
    if (c == 1) {
        return 127;
    }
    const int a = (int) ((r >> 8) & 0xff), b = (int) ((r >> 16) & 0xff);  // 0..255 each
    int q = (a + b - 255) / 2;                                              // -127..127, triangular
    return (int8_t) q;
}

static inline uint32_t genq8_tile_index(uint32_t N, uint32_t o, uint32_t i) {
    return (o / 32) * (N / 32) + i / 32;
}

static inline uint32_t genq8_quant_byte(uint32_t o, uint32_t i) {
    return ((i % 32) / 2) * 64 + 2 * (o % 32) + (i % 2);
}

// fill one tile (ct, kt) of the repacked tensor (1088 bytes at dst)
static inline void genq8_fill_tile(uint8_t * dst, uint32_t seed, uint32_t ct, uint32_t kt) {
    for (uint32_t row = 0; row < 32; row++) {
        const uint32_t o = ct * 32 + row;
        for (uint32_t c = 0; c < 32; c++) {
            const uint32_t i = kt * 32 + c;
            dst[genq8_quant_byte(o, i)] = (uint8_t) genq8_q(seed, o, i);
        }
        const uint16_t d = genq8_d_bits(seed, o, kt);
        dst[1024 + 2 * row]     = (uint8_t) (d & 0xff);
        dst[1024 + 2 * row + 1] = (uint8_t) (d >> 8);
    }
}

#endif
