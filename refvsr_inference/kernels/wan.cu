// Added in this fork (2026-12-31; between the fused products 2027-01-02). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Wan's attention in INT8, between the products of wan_products.cu (layouts: wan_rows.cu). It takes strips of
// 4 x 4 tokens (count of them), whose tokens outside the frame are zeros.
//   Q [HEADS][count][4][32 lanes]: the registers of a product's A (common.cu), with a scale for each token,
//   Q_SCALE [HEADS][count][16].
//   A KV plane, the keys and values of a frame: keys [HEADS][count][16 tokens][D], values
//   [HEADS][count][D][16 tokens], and for each strip [HEADS][count] the scale of its keys, that of its values
//   as an exponent of 2, and the inverse of that; four zeros behind the last ones. Byte 4 j + b of a row of
//   values belongs to token b / 2 * 8 + 2 j + b % 2: lane j of the softmax has its weight in byte b.
#define D 128                 // channels of a head
#define STRIP_BYTES (16 * D)  // of one head

INLINE const char* keys_of(const char* plane, int count, int head) { return plane + (size_t)head * count * STRIP_BYTES; }
INLINE const char* values_of(const char* plane, int count, int head) { return plane + (size_t)(HEADS + head) * count * STRIP_BYTES; }
INLINE const float4* scales_of(const char* plane, int count, int head) { return (const float4*)(plane + (size_t)2 * HEADS * count * STRIP_BYTES) + head * count; }

// Q and the KV plane of a frame from the product of the three linear layers, FROM [Q, K, V][HEADS][tokens][D] in
// BF16. The RMSNorms of the queries and keys take all heads together: SQUARES [Q, K][tokens][HEADS] has the sums of
// the squares; the norms' weights are in FROM already. tokens: H * W and more, whole windows. The rotary embedding turns
// the pairs of channels by ANGLES [H * W][D / 2][cos, sin], in FP16. From here to the attention's result the channels are
// in the order of FROM. A lane has the channels 32 g + 8 j ... 32 g + 8 j + 7 of the tokens r and r + 8: of Q and K, the
// bytes 4 j ... 4 j + 3 and 16 + 4 j ... 16 + 4 j + 3 of each 32. A warp has a head of a strip.
extern "C" __global__ PER_PROCESSOR void prepare(
       const uint4* __restrict__ FROM, const float2* __restrict__ SQUARES, const uint4* __restrict__ ANGLES,
       uint4* __restrict__ Q, float* __restrict__ Q_SCALE, char* __restrict__ PLANE, int H, int W) {
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, columns = (W + 3) / 4, count = (H + 3) / 4 * columns;
    const size_t tokens = (H * W + ROWS - 1) / ROWS * ROWS;
    // attend reads strips in pairs. With an odd number of columns the last pair's second one is not there: no key of
    // it counts, but its weight, 0, times a scale that is not a number would not be 0.
    if (blockIdx.x == 0 && threadIdx.x == 0) *(float4*)scales_of(PLANE, count, HEADS) = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < count * HEADS; unit += gridDim.x * WARPS) {
        const int strip = unit / HEADS, head = unit % HEADS, y = strip / columns * 4 + r / 4, x = strip % columns * 4 + r % 4;
        const bool inside[2] = {x < W && y < H, x < W && y + 2 < H};
        const int token[2] = {y * W + x, (y + 2) * W + x};
        const size_t at = (size_t)head * count + strip;
        auto read = [&](uint4 (&v)[2][4], int which) {
            UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < 4; ++g)
                v[h][g] = inside[h] ? FROM[((which * HEADS + head) * tokens + token[h]) * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
        };
        auto channel = [](const uint4& v, int k) {
            const unsigned two = k < 2 ? v.x : k < 4 ? v.y : k < 6 ? v.z : v.w;
            return k % 2 ? __uint_as_float(two & 0xFFFF0000) : to_float(two & 0xFFFF);
        };
        // The normalized and turned rows of the queries or keys as whole numbers, with one scale for each token (Q) or
        // for all 16 (K). No turn changes the largest length of a pair. words[h][g][b]: the bytes 16 b + 4 j ... of each 32.
        auto turn = [&](int which, unsigned (&words)[2][4][2], float (&scale)[2]) {
            uint4 v[2][4];
            float in[2][4][8];
            read(v, which);
            UNROLL for (int h = 0; h < 2; ++h) {
                float all = 0.f, high = 1e-20f;
                UNROLL for (int i = 0; i < HEADS / 8; ++i) {  // each lane adds up a quarter of the heads
                    const float2 two = inside[h] ? SQUARES[(which * tokens + token[h]) * (HEADS / 2) + i * 4 + j] : make_float2(0.f, 0.f);
                    all += two.x + two.y;
                }
                UNROLL for (int g = 0; g < 4; ++g) {
                    UNROLL for (int k = 0; k < 8; ++k) in[h][g][k] = channel(v[h][g], k);
                    UNROLL for (int k = 0; k < 8; k += 2) high = fmaxf(high, fmaf(in[h][g][k], in[h][g][k], in[h][g][k + 1] * in[h][g][k + 1]));
                }
                const float inverse = rsqrtf(sum_lanes(all, 4) / (HEADS * D) + EPS);
                scale[h] = sqrtf(over_lanes(high, 1, 4)) * inverse / 127.f;
                UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int k = 0; k < 8; ++k) in[h][g][k] *= inverse;
            }
            if (which) scale[0] = scale[1] = over_lanes(fmaxf(scale[0], scale[1]), 4, 32);
            UNROLL for (int h = 0; h < 2; ++h) {
                const float by = 1.f / scale[h];
                UNROLL for (int g = 0; g < 4; ++g) {
                    const uint4 turns = inside[h] ? ANGLES[(size_t)token[h] * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
                    const unsigned turn[4] = {turns.x, turns.y, turns.z, turns.w};
                    unsigned out[8];
                    UNROLL for (int e = 0; e < 4; ++e) {
                        const float2 t = from_pair16(turn[e]);
                        const float a = in[h][g][2 * e], b = in[h][g][2 * e + 1];
                        out[2 * e] = rounded(fmaf(a, t.x, -b * t.y), by);
                        out[2 * e + 1] = rounded(fmaf(a, t.y, b * t.x), by);
                    }
                    UNROLL for (int b = 0; b < 2; ++b) words[h][g][b] = bytes4(out[4 * b], out[4 * b + 1], out[4 * b + 2], out[4 * b + 3]);
                }
            }
        };
        unsigned words[2][4][2];
        float scale[2];
        turn(0, words, scale);
        UNROLL for (int g = 0; g < 4; ++g) Q[(at * 4 + g) * 32 + lane] = make_uint4(words[0][g][0], words[1][g][0], words[0][g][1], words[1][g][1]);
        if (j == 0) UNROLL for (int h = 0; h < 2; ++h) Q_SCALE[at * 16 + r + 8 * h] = scale[h];
        turn(1, words, scale);
        unsigned* keys = (unsigned*)(keys_of(PLANE, count, head) + (size_t)strip * STRIP_BYTES);
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int b = 0; b < 2; ++b)
            keys[((r + 8 * h) * D + 32 * g + 16 * b) / 4 + j] = words[h][g][b];

        uint4 v[2][4];
        read(v, 2);
        float high = 1e-20f;
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int k = 0; k < 8; ++k) high = fmaxf(high, fabsf(channel(v[h][g], k)));
        high = over_lanes(high, 1, 32);
        if (lane == 0) ((float4*)scales_of(PLANE, count, head))[strip] = make_float4(scale[0], log2f(high / 127.f), 127.f / high, 0.f);
        const float by = 127.f / high;
        unsigned* values = (unsigned*)(values_of(PLANE, count, head) + (size_t)strip * STRIP_BYTES);
        UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int half = 0; half < 2; ++half) {
            unsigned q[2];  // four channels of this lane's tokens
            UNROLL for (int h = 0; h < 2; ++h)
                q[h] = bytes4(rounded(channel(v[h][g], 4 * half), by), rounded(channel(v[h][g], 4 * half + 1), by), rounded(channel(v[h][g], 4 * half + 2), by), rounded(channel(v[h][g], 4 * half + 3), by));
            // The lanes of tokens 2 i and 2 i + 1 share the work: one takes channels 0 and 2, the other 1 and 3.
            const unsigned other[2] = {__shfl_xor_sync(ALL_LANES, q[0], 4), __shfl_xor_sync(ALL_LANES, q[1], 4)};
            const int odd = r & 1;
            UNROLL for (int e = 0; e < 2; ++e) {
                const int c = 2 * e + odd;
                const unsigned near = __byte_perm(q[0], q[1], c | (c + 4) << 4) & 0xFFFF, far = __byte_perm(other[0], other[1], c | (c + 4) << 4) & 0xFFFF;
                const unsigned even = odd ? far : near, uneven = odd ? near : far;  // tokens (2 i, 2 i + 8), (2 i + 1, 2 i + 9)
                values[(32 * g + 8 * j + 4 * half + c) * 4 + r / 2] = __byte_perm(even, uneven, 0x5140);
            }
        }
    }
}

// Cross-attention with the prompt, which is always the same: KEYS different tokens, each with the logarithm of how
// many there are as a bias. The result are the weights themselves, for a product that has the values in its weights
// (_fused_blocks.py): UINT8 rows, a step for two heads, times SIZES, those of the values.
//   Q, SCALES, SQUARES: of the product QUERY. K [HEADS][KEYS / 16][D / 32][32]: INT8, the registers of the products' B.
//   TERMS [HEADS][KEYS / 2]: the scales and biases of two keys. SIZES, the same: two numbers.
#define KEYS 64
extern "C" __global__ __launch_bounds__(8 * 32) void cross_attend(
       const uint4* __restrict__ Q, const float* __restrict__ SCALES, const float2* __restrict__ SQUARES, const uint4* __restrict__ K,
       const float4* __restrict__ TERMS, const float2* __restrict__ SIZES, char* __restrict__ OUT) {
    __shared__ float tops[2][ROWS];
    const int tid = threadIdx.x, lane = tid & 31, j = lane & 3, warp_m = tid >> 6, warp_n = tid >> 5 & 1;
    const int window = blockIdx.x, head = blockIdx.y * 2 + warp_n;
    const size_t at = (size_t)window * HEADS + head;
    unsigned a[2][D / 32][4];
    float scale[2][2];
    UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int h = 0; h < 2; ++h) {
        const int row = warp_m * 32 + m * 16 + h * 8 + (lane >> 2);
        float all = 0.f;
        UNROLL for (int i = 0; i < HEADS / 8; ++i) { const float2 two = SQUARES[((size_t)window * ROWS + row) * (HEADS / 2) + i * 4 + j]; all += two.x + two.y; }
        scale[m][h] = inverse_root(sum_lanes(all, 4) * (1.f / DIM) + EPS) * SCALES[at * ROWS + row];
    }
    UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int part = 0; part < D / 32; ++part) {
        const uint4 x = Q[((at * 8 + warp_m * 2 + m) * (D / 32) + part) * 32 + lane];
        a[m][part][0] = x.x; a[m][part][1] = x.y; a[m][part][2] = x.z; a[m][part][3] = x.w;
    }
    const Start start = start_of_sums();
    int sum[2][KEYS / 8][4];
    UNROLL for (int q = 0; q < KEYS / 16; ++q) UNROLL for (int part = 0; part < D / 32; ++part) {
        const uint4 v = K[((head * (KEYS / 16) + q) * (D / 32) + part) * 32 + lane];
        const unsigned b[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int n = 0; n < 2; ++n) multiply_signed(sum[m][q * 2 + n], a[m][part], b + 2 * n, part ? nullptr : &start);
    }
    float weight[2][KEYS / 8][4], all[2][2], high[2][2];
    UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int h = 0; h < 2; ++h) high[m][h] = -1e30f;
    UNROLL for (int n = 0; n < KEYS / 8; ++n) {
        const float4 term = TERMS[head * (KEYS / 2) + n * 4 + j];
        UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            weight[m][n][h * 2] = fmaf((__int_as_float(sum[m][n][h * 2]) - MAGIC) * term.x, scale[m][h], term.z);
            weight[m][n][h * 2 + 1] = fmaf((__int_as_float(sum[m][n][h * 2 + 1]) - MAGIC) * term.y, scale[m][h], term.w);
            high[m][h] = fmaxf(high[m][h], fmaxf(weight[m][n][h * 2], weight[m][n][h * 2 + 1]));
        }
    }
    UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int h = 0; h < 2; ++h) {
        high[m][h] = over_lanes(high[m][h], 1, 4);
        float total = 0.f, top = 0.f;
        UNROLL for (int n = 0; n < KEYS / 8; ++n) {
            const float2 size = SIZES[head * (KEYS / 2) + n * 4 + j];
            UNROLL for (int e = 0; e < 2; ++e) {
                float& w = weight[m][n][h * 2 + e];
                w = exp2_(w - high[m][h]);
                total += w;
                w *= e ? size.y : size.x;
                top = fmaxf(top, w);
            }
        }
        all[m][h] = reciprocal(sum_lanes(total, 4));
        high[m][h] = fmaxf(over_lanes(top, 1, 4) * all[m][h], 1e-12f);
        if (j == 0) tops[warp_n][warp_m * 32 + m * 16 + h * 8 + (lane >> 2)] = high[m][h];
    }
    __syncthreads();
    char* const out = OUT + ((size_t)window * (HEADS / 2) + blockIdx.y) * STEP_BYTES;
    UNROLL for (int m = 0; m < 2; ++m) UNROLL for (int h = 0; h < 2; ++h) {
        const int row = warp_m * 32 + m * 16 + h * 8 + (lane >> 2);
        const float top = fmaxf(high[m][h], tops[warp_n ^ 1][row]);  // of the row's 128 weights
        if (j == 0 && warp_n == 0) ((float*)(out + ROWS * 128))[row] = top * (1.f / 255.f);
        const float by = all[m][h] * 255.f * reciprocal(top);
        UNROLL for (int c = 0; c < KEYS / 16; ++c)
            ((unsigned*)(out + ((warp_n * 4 + c) * ROWS + row) * 16))[j] =
                bytes4(rounded(weight[m][2 * c][h * 2], by), rounded(weight[m][2 * c][h * 2 + 1], by),
                       rounded(weight[m][2 * c + 1][h * 2], by), rounded(weight[m][2 * c + 1][h * 2 + 1], by));
    }
}
