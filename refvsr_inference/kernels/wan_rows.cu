// Added in this fork (2027-01-02). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE). Adapted from the FlashVSR+ fork's
// models/product_kernels.py (Apache License 2.0).

// How the tokens of a frame go from one kernel of Wan's blocks to the next (_fused_blocks.py makes the weights
// for it): in windows of ROWS consecutive tokens, and with the channels in the order in which the registers of a
// product have them. Of each 128 channels of a row, lane j of its four has 8 n + 2 j + e (n < 16, e < 2).
//   The hidden state: FP16 [windows][channels / 32][4 lanes][ROWS][n % 4][e].
//   The input of a product: INT8 [windows][channels / 128] steps of STEP_BYTES, [8 pieces][ROWS][16] and then the
//   rows' scales. Lane j has the pieces 2 j and 2 j + 1: byte 2 (n % 8) + e of piece 2 j + n / 8.
#define ROWS 128
#define DIM (HEADS * 128)
#define STEP_BYTES (ROWS * 128 + ROWS * 4)
typedef float Values[16][2];  // of a lane and a row, [n][e]

INLINE float2 from_halves(unsigned v) { return from_pair16(v); }
INLINE unsigned to_halves(float low, float high) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(high), "f"(low));
    return r;
}
INLINE float reciprocal(float v) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
INLINE float inverse_root(float v) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }

// A Hadamard matrix times each 8 of the 16 n. Not divided by anything.
INLINE void rotate(Values& v) {
    UNROLL for (int s = 1; s < 8; s *= 2) UNROLL for (int n = 0; n < 16; ++n) if (!(n & s)) UNROLL for (int e = 0; e < 2; ++e) {
        const float a = v[n][e], b = v[n + s][e];
        v[n][e] = a + b; v[n + s][e] = a - b;
    }
}
INLINE float highest_of(const Values& v) {
    float high = 0.f;
    UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int e = 0; e < 2; ++e) high = fmaxf(high, fabsf(v[n][e]));
    return high;
}
// v * by as whole numbers: words[c] has n = 2 c and 2 c + 1.
INLINE void to_words(const Values& v, float by, unsigned (&words)[8]) {
    UNROLL for (int c = 0; c < 8; ++c)
        words[c] = bytes4(rounded(v[2 * c][0], by), rounded(v[2 * c][1], by), rounded(v[2 * c + 1][0], by), rounded(v[2 * c + 1][1], by));
}
// A lane's channels of a row, into a step of a product's input.
INLINE void store_row(char* step, int row, int j, const Values& v, float by) {
    unsigned w[8];
    to_words(v, by, w);
    uint4* const to = (uint4*)step + row;
    to[2 * j * ROWS] = make_uint4(w[0], w[1], w[2], w[3]);
    to[(2 * j + 1) * ROWS] = make_uint4(w[4], w[5], w[6], w[7]);
}
