// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Flash's transformer layers in INT8. See models/flash/_frame_kernels.py for the order of the launches.
//
// Tokens go in strips of 4 x 4 (count of them), padded with zeros at the right and the bottom, and
// all values stay in the order in which the lanes of a warp hold them: after a product, lane
// 4 r + j has the outputs 8 n + 2 j + e (e = 0, 1) of the tokens r and r + 8 (h = 0, 1).
//   Rows of BF16 (X): [count][128 channels each][h][4 p][32 lanes][n = 4 p ... 4 p + 3][e].
//   Rows of INT8, the registers of the next product's A: [32 channels each][32 lanes][4 words]. Word
//   2 i + h has the outputs of n = 2 i and 2 i + 1 (of 4), so that the product takes the channels in
//   another order, as do the rows of its weights (_ORDER in the Python part).
//   A KV plane, the keys and values of one frame: keys [HK][count][16 tokens][D], values
//   [HK][count][D][16 tokens], the scales of the keys [HK][count] and of the values [HK][D].
//   Byte 4 j + b of a row of values belongs to token b / 2 * 8 + 2 j + b % 2: lane j of the softmax
//   has its weight in byte b.
#define DIM 512                 // channels of a token
#define D 64                    // of a head
#define HQ 8                    // heads of queries
#define HK 2                    // of keys and values
#define STRIP_BYTES (16 * D)    // of one head
#define TILE (128 * DIM)        // bytes of the weights of 128 outputs

INLINE const char* keys_of(const char* plane, int count, int group) { return plane + (size_t)group * count * STRIP_BYTES; }
INLINE const char* values_of(const char* plane, int count, int group) { return plane + (size_t)(HK + group) * count * STRIP_BYTES; }
INLINE const float* key_scales_of(const char* plane, int count, int group) { return (const float*)(plane + (size_t)2 * HK * count * STRIP_BYTES) + group * count; }
INLINE const float* value_scales_of(const char* plane, int count, int group) { return key_scales_of(plane, count, HK) + group * D; }

// The registers of the next product's A, from 64 outputs v[n][2 h + e] and 127 / their largest one.
template <class Rows> INLINE void store_rows(uint4* out, const Rows& v, int from, const float* by) {
    UNROLL for (int p = 0; p < 2; ++p) {
        unsigned w[4];
        UNROLL for (int i = 0; i < 4; ++i) {
            const int h = i % 2, n = from + 4 * p + i / 2 * 2;
            w[i] = bytes4(rounded(v[n][2 * h], by[h]), rounded(v[n][2 * h + 1], by[h]), rounded(v[n + 1][2 * h], by[h]), rounded(v[n + 1][2 * h + 1], by[h]));
        }
        out[p * 32] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}
