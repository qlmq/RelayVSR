// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Wan's attention in INT8. Rows of tokens (from and to the linear layers) are in the order of the frame,
// [H * W][channels]; the attention itself takes strips of 4 x 4 tokens (count of them), whose tokens
// outside the frame are zeros.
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

// Q and the KV plane of a frame from the output of the three linear layers, FROM [H * W][Q, K, V][HEADS][D] in
// BF16. The RMSNorms of the queries and keys take all heads together: SQUARES [H * W][Q, K, V][HEADS] has the sums of
// the squares. The rotary embedding turns the pairs of channels by ANGLES [H * W][D / 2][cos, sin], in FP16. A lane has
// the channels 32 g + 8 j ... 32 g + 8 j + 7 of the tokens r and r + 8: of Q and K, the bytes 4 j ... 4 j + 3 and 16 + 4 j ...
// 16 + 4 j + 3 of each 32. A warp has a head of a strip.
extern "C" __global__ PER_PROCESSOR void prepare(
       const uint4* __restrict__ FROM, const float2* __restrict__ SQUARES, const float4* __restrict__ Q_WEIGHT, const float4* __restrict__ K_WEIGHT,
       float q_eps, float k_eps, const uint4* __restrict__ ANGLES, uint4* __restrict__ Q, float* __restrict__ Q_SCALE, char* __restrict__ PLANE, int H, int W) {
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, columns = (W + 3) / 4, count = (H + 3) / 4 * columns;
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
                v[h][g] = inside[h] ? FROM[((size_t)token[h] * 3 * HEADS + which * HEADS + head) * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
        };
        auto channel = [](const uint4& v, int k) {
            const unsigned two = k < 2 ? v.x : k < 4 ? v.y : k < 6 ? v.z : v.w;
            return k % 2 ? __uint_as_float(two & 0xFFFF0000) : to_float(two & 0xFFFF);
        };
        // The normalized and turned rows of the queries or keys as whole numbers, with one scale for each token (Q) or
        // for all 16 (K). No turn changes the largest length of a pair. words[h][g][b]: the bytes 16 b + 4 j ... of each 32.
        auto turn = [&](int which, const float4* weight, float eps, unsigned (&words)[2][4][2], float (&scale)[2]) {
            uint4 v[2][4];
            float in[2][4][8];
            read(v, which);
            UNROLL for (int h = 0; h < 2; ++h) {
                float all = 0.f, high = 1e-20f;
                UNROLL for (int i = 0; i < HEADS / 8; ++i) {  // each lane adds up a quarter of the heads
                    const float2 two = inside[h] ? SQUARES[((size_t)token[h] * 3 + which) * (HEADS / 2) + i * 4 + j] : make_float2(0.f, 0.f);
                    all += two.x + two.y;
                }
                UNROLL for (int g = 0; g < 4; ++g) {
                    const float4 low = weight[(head * D + 32 * g) / 4 + 2 * j], up = weight[(head * D + 32 * g) / 4 + 2 * j + 1];
                    const float w[8] = {low.x, low.y, low.z, low.w, up.x, up.y, up.z, up.w};
                    UNROLL for (int k = 0; k < 8; ++k) in[h][g][k] = channel(v[h][g], k) * w[k];
                    UNROLL for (int k = 0; k < 8; k += 2) high = fmaxf(high, fmaf(in[h][g][k], in[h][g][k], in[h][g][k + 1] * in[h][g][k + 1]));
                }
                const float inverse = rsqrtf(sum_lanes(all, 4) / (HEADS * D) + eps);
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
        turn(0, Q_WEIGHT, q_eps, words, scale);
        UNROLL for (int g = 0; g < 4; ++g) Q[(at * 4 + g) * 32 + lane] = make_uint4(words[0][g][0], words[1][g][0], words[0][g][1], words[1][g][1]);
        if (j == 0) UNROLL for (int h = 0; h < 2; ++h) Q_SCALE[at * 16 + r + 8 * h] = scale[h];
        turn(1, K_WEIGHT, k_eps, words, scale);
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

// Cross-attention with the prompt, which is always the same and mostly padding: the padding tokens have the
// same key and value, so that KEYS keys are enough, one of them with the weight of all these. In BF16 and FP16.
//   FROM [rows][HEADS][D]: the output of the queries' linear layer, SQUARES [rows][HEADS] the sums of its squares, for
//   the RMSNorm. K [HEADS][2][KEYS][D / 2] in BF16 has that norm's weight in it and the scale of the softmax; V
//   [HEADS][D][KEYS] in FP16; both in the lanes' order (TileKernels.cross_terms). BIAS: log2 of how many keys each
//   one stands for. OUT: INT8 rows with a scale for each head.
// A block has one head and a part of the rows, a warp 16 of them at a time.
#define KEYS 64
#define MULTIPLY_FLOAT(NAME, TYPE)                                                                      \
INLINE void NAME(float* sum, const unsigned* a, const unsigned* b) {                                    \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE ".f32 "                         \
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"                                \
                 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])                               \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));                   \
}
MULTIPLY_FLOAT(multiply_bf16, "bf16")
MULTIPLY_FLOAT(multiply_fp16, "f16")

extern "C" __global__ __launch_bounds__(8 * 32, 2) void cross_attend(
       const uint4* __restrict__ FROM, const float2* __restrict__ SQUARES, const char* __restrict__ K, const char* __restrict__ V, const float* __restrict__ BIAS,
       char* __restrict__ OUT, float* __restrict__ OUT_SCALE, float eps, int rows) {
    __shared__ __align__(128) char keys[2 * KEYS * D], values[2 * KEYS * D];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3, r8 = lane >> 2, head = blockIdx.y;
    const int strips = (rows + 15) / 16, first = blockIdx.x * strips / gridDim.x, last = (blockIdx.x + 1) * strips / gridDim.x;
    const unsigned mine = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1), k_at = shared_address(keys), v_at = shared_address(values);
    UNROLL for (int at = 0; at < 2 * KEYS * D; at += 8 * 32 * 16) {
        copy16(k_at + at + tid * 16, K + (size_t)head * 2 * KEYS * D + at + tid * 16);
        copy16(v_at + at + tid * 16, V + (size_t)head * 2 * KEYS * D + at + tid * 16);
    }
    COMMIT_COPIES;
    float bias[KEYS / 8][2];
    UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int e = 0; e < 2; ++e) bias[g][e] = BIAS[8 * g + 2 * j + e];
    WAIT_FOR_COPIES;
    __syncthreads();
    for (int strip = first + warp; strip < last; strip += 8) {
        const int row = strip * 16 + r8;
        const bool inside[2] = {row < rows, row + 8 < rows};
        uint4 q[2][4];
        float inverse[2];
        UNROLL for (int h = 0; h < 2; ++h) {
            UNROLL for (int g = 0; g < 4; ++g) q[h][g] = inside[h] ? FROM[((size_t)(row + 8 * h) * HEADS + head) * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
            float all = 0.f;
            UNROLL for (int i = 0; i < HEADS / 8; ++i) {  // each lane has a quarter of the heads
                const float2 two = inside[h] ? SQUARES[(size_t)(row + 8 * h) * (HEADS / 2) + i * 4 + j] : make_float2(0.f, 0.f);
                all += two.x + two.y;
            }
            inverse[h] = rsqrtf(sum_lanes(all, 4) / (HEADS * D) + eps);
        }
        float score[KEYS / 8][4];
        UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int i = 0; i < 4; ++i) score[g][i] = 0.f;
        UNROLL for (int part = 0; part < D / 16; ++part) {
            const uint4 low = q[0][part / 2], high = q[1][part / 2];
            const unsigned a[4] = {part % 2 ? low.z : low.x, part % 2 ? high.z : high.x, part % 2 ? low.w : low.y, part % 2 ? high.w : high.y};
            UNROLL for (int g = 0; g < KEYS / 16; ++g) {
                unsigned b[4];
                load_matrix(k_at + (mine ^ (part % 4 << 5)) + part / 4 * KEYS * D + g * 2048, b);
                multiply_bf16(score[2 * g], a, b);
                multiply_bf16(score[2 * g + 1], a, b + 2);
            }
        }
        unsigned p[KEYS / 8][2];
        float sum[2];
        UNROLL for (int h = 0; h < 2; ++h) {
            float top = -1e30f;
            UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int e = 0; e < 2; ++e) {
                score[g][2 * h + e] = fmaf(score[g][2 * h + e], inverse[h], bias[g][e]);
                top = fmaxf(top, score[g][2 * h + e]);
            }
            top = over_lanes(top, 1, 4);
            float all = 0.f;
            UNROLL for (int g = 0; g < KEYS / 8; ++g) {
                const float x = exp2_(score[g][2 * h] - top), y = exp2_(score[g][2 * h + 1] - top);
                all += x + y;
                p[g][h] = pair16(x, y);
            }
            sum[h] = sum_lanes(all, 4);
        }
        float total[D / 8][4];
        UNROLL for (int n = 0; n < D / 8; ++n) UNROLL for (int i = 0; i < 4; ++i) total[n][i] = 0.f;
        UNROLL for (int part = 0; part < KEYS / 16; ++part) {
            const unsigned a[4] = {p[2 * part][0], p[2 * part][1], p[2 * part + 1][0], p[2 * part + 1][1]};
            UNROLL for (int n = 0; n < D / 16; ++n) {
                unsigned b[4];
                load_matrix(v_at + (mine ^ (part << 5)) + n * 2048, b);
                multiply_fp16(total[2 * n], a, b);
                multiply_fp16(total[2 * n + 1], a, b + 2);
            }
        }
        UNROLL for (int h = 0; h < 2; ++h) {
            float largest = 1e-20f;
            UNROLL for (int n = 0; n < D / 8; ++n) largest = fmaxf(largest, fmaxf(fabsf(total[n][2 * h]), fabsf(total[n][2 * h + 1])));
            largest = over_lanes(largest, 1, 4);
            const float by = 127.f / largest;
            const size_t to = (size_t)(row + 8 * h) * HEADS + head;
            if (j == 0 && inside[h]) OUT_SCALE[to] = largest / (127.f * sum[h]);
            UNROLL for (int i = 0; i < 2; ++i) {
                unsigned w[4];
                UNROLL for (int m = 0; m < 4; ++m) {
                    const int n = 8 * i + 2 * m;
                    w[m] = bytes4(rounded(total[n][2 * h], by), rounded(total[n][2 * h + 1], by), rounded(total[n + 1][2 * h], by), rounded(total[n + 1][2 * h + 1], by));
                }
                if (inside[h]) *(uint4*)(OUT + to * D + 64 * i + 16 * j) = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    }
}
