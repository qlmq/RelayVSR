// Added in this fork (2026-12-31; the encoders' biases and SiLU 2027-01-02). Licensed under the Apache
// License, Version 2.0, like the rest of RelayVSR (see LICENSE).

// Flash's transformer layers in INT8, but for the attention (layouts: flash_rows.cu), and what stands between
// the convolutions of its encoders, in BF16.

INLINE float silu(float v) { return fmaf(0.5f * v, tanh_(0.5f * v), 0.5f * v); }
// SiLU(X + BIAS) in place. X [vectors][8]: the output of a convolution, whose channels are ``groups`` vectors.
extern "C" __global__ __launch_bounds__(256) void activate(uint4* __restrict__ X, const float4* __restrict__ BIAS, int groups, int vectors) {
    UNROLL for (int k = 0; k < 4; ++k) {
        const int i = (blockIdx.x * 4 + k) * 256 + threadIdx.x;
        if (i >= vectors) return;
        const uint4 v = X[i];
        const float4 a = BIAS[i % groups * 2], b = BIAS[i % groups * 2 + 1];
        X[i] = make_uint4(pair(silu(to_float(v.x) + a.x), silu(to_float(v.x >> 16) + a.y)), pair(silu(to_float(v.y) + a.z), silu(to_float(v.y >> 16) + a.w)),
                          pair(silu(to_float(v.z) + b.x), silu(to_float(v.z >> 16) + b.y)), pair(silu(to_float(v.w) + b.z), silu(to_float(v.w >> 16) + b.w)));
    }
}

// The first X: the RMSNorm of FROM + BIAS, the output of an encoder (FROM: BF16 [H][W][DIM]), plus
// EMBEDDING. BIAS, WEIGHT, EMBEDDING [4][j][16 n][e]. A block for each strip, a warp for 128 channels.
extern "C" __global__ __launch_bounds__(128) void begin(const unsigned* __restrict__ FROM, int H, int W, const float2* __restrict__ BIAS, const float2* __restrict__ WEIGHT,
                                                         float eps, const float2* __restrict__ EMBEDDING, uint4* __restrict__ X) {
    __shared__ float found[4][16];
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, tile = threadIdx.x >> 5;
    const int y = blockIdx.y * 4 + r / 4, x = blockIdx.x * 4 + r % 4, strip = blockIdx.y * gridDim.x + blockIdx.x;
    float v[2][32];
    UNROLL for (int h = 0; h < 2; ++h) {
        const bool inside = x < W && y + 2 * h < H;
        const unsigned* from = FROM + (((size_t)(y + 2 * h) * W + x) * DIM + tile * 128) / 2 + j;
        UNROLL for (int n = 0; n < 16; ++n) {
            const unsigned two = inside ? from[4 * n] : 0;
            const float2 bias = BIAS[(tile * 4 + j) * 16 + n];
            v[h][2 * n] = inside ? to_float(two) + bias.x : 0.f;
            v[h][2 * n + 1] = inside ? to_float(two >> 16) + bias.y : 0.f;
        }
    }
    UNROLL for (int h = 0; h < 2; ++h) {
        float sum = 0.f;
        UNROLL for (int n = 0; n < 32; ++n) sum = fmaf(v[h][n], v[h][n], sum);
        sum = sum_lanes(sum, 4);
        if (j == 0) found[tile][r + 8 * h] = sum;
    }
    __syncthreads();
    UNROLL for (int h = 0; h < 2; ++h) {
        const float by = rsqrtf((found[0][r + 8 * h] + found[1][r + 8 * h] + found[2][r + 8 * h] + found[3][r + 8 * h]) / DIM + eps);
        UNROLL for (int p = 0; p < 4; ++p) {
            unsigned w[4];
            UNROLL for (int k = 0; k < 4; ++k) {
                const float2 a = WEIGHT[(tile * 4 + j) * 16 + 4 * p + k], b = EMBEDDING[(tile * 4 + j) * 16 + 4 * p + k];
                w[k] = pair(fmaf(v[h][8 * p + 2 * k] * by, a.x, b.x), fmaf(v[h][8 * p + 2 * k + 1] * by, a.y, b.y));
            }
            X[((size_t)strip * 32 + tile * 8 + h * 4 + p) * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

INLINE uint4 words8(const uint4& a, const uint4& b, const float* w, float by0, float by1) {
    // 8 BF16 of row h = 0 (a) and of h = 1 (b), times w and by
    const float s[8] = {w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]};
    const unsigned va[4] = {a.x, a.y, a.z, a.w}, vb[4] = {b.x, b.y, b.z, b.w};
    unsigned qa[8], qb[8];
    UNROLL for (int i = 0; i < 4; ++i) {
        qa[2 * i] = rounded(to_float(va[i]), s[2 * i] * by0); qa[2 * i + 1] = rounded(to_float(va[i] >> 16), s[2 * i + 1] * by0);
        qb[2 * i] = rounded(to_float(vb[i]), s[2 * i] * by1); qb[2 * i + 1] = rounded(to_float(vb[i] >> 16), s[2 * i + 1] * by1);
    }
    return make_uint4(bytes4(qa[0], qa[1], qa[2], qa[3]), bytes4(qb[0], qb[1], qb[2], qb[3]),
                      bytes4(qa[4], qa[5], qa[6], qa[7]), bytes4(qb[4], qb[5], qb[6], qb[7]));
}
// The RMSNorm of X (WEIGHT [4][j][16 n][e]; no norm if eps < 0) in INT8, A [count][16][32 lanes], with a
// scale for each token. A block for each strip, a warp for 128 channels.
extern "C" __global__ __launch_bounds__(128) void quantize(const uint4* __restrict__ X, const float* __restrict__ WEIGHT, float eps, uint4* __restrict__ A,
                                                            float* __restrict__ A_SCALE) {
    __shared__ float2 found[4][16];
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, tile = threadIdx.x >> 5, strip = blockIdx.x;
    const float4* weight = (const float4*)(WEIGHT + (tile * 4 + j) * 32);
    uint4 x[8];
    float w[32], sum[2] = {0.f, 0.f}, high[2] = {1e-12f, 1e-12f};
    UNROLL for (int i = 0; i < 8; ++i) x[i] = X[((size_t)strip * 32 + tile * 8 + i) * 32 + lane];
    UNROLL for (int i = 0; i < 8; ++i) { const float4 v = weight[i]; w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w; }
    UNROLL for (int i = 0; i < 8; ++i) {
        const unsigned v[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
        UNROLL for (int k = 0; k < 4; ++k) {
            const float a = to_float(v[k]), b = to_float(v[k] >> 16);
            sum[i / 4] = fmaf(b, b, fmaf(a, a, sum[i / 4]));
            high[i / 4] = fmaxf(high[i / 4], fmaxf(fabsf(a * w[i % 4 * 8 + 2 * k]), fabsf(b * w[i % 4 * 8 + 2 * k + 1])));
        }
    }
    UNROLL for (int h = 0; h < 2; ++h) {
        const float all = sum_lanes(sum[h], 4), most = over_lanes(high[h], 1, 4);
        if (j == 0) found[tile][r + 8 * h] = make_float2(all, most);
    }
    __syncthreads();
    float by[2];
    UNROLL for (int h = 0; h < 2; ++h) {
        float all = 0.f, most = 0.f;
        UNROLL for (int i = 0; i < 4; ++i) { const float2 f = found[i][r + 8 * h]; all += f.x; most = fmaxf(most, f.y); }
        by[h] = 127.f / most;
        if (tile == 0 && j == 0) A_SCALE[strip * 16 + r + 8 * h] = most / 127.f * (eps < 0.f ? 1.f : rsqrtf(all / DIM + eps));
    }
    UNROLL for (int p = 0; p < 4; ++p) A[((size_t)strip * 16 + tile * 4 + p) * 32 + lane] = words8(x[p], x[4 + p], w + p * 8, by[0], by[1]);
}

// The query, key and value of a frame from its rows A, straight to what the attention reads.
//   Q [HQ][count][2][32 lanes] with a scale for each token (Q_SCALE [HQ][count][16]).
//   Q_BEFORE [HQ][count][32 lanes][2]: its first 16 channels turned back by TIME [8 pairs][cos, sin], for
//   the previous frame's keys, which stay as they are; Q_EXTRA: what those scores (as exponents of 2) lack.
//   The keys of the KV plane and their scales. SHIFT [HK][D], about their mean, comes off the rotated
//   keys, which does not change the softmax.
//   VALUES [count][HK][h][2][32 lanes]: BF16, before the weights of their RMSNorm, with the highest of
//   each channel in HIGHEST [HK][D] (0 before) for quantize_values. HIGHEST_NEXT: 0 for the next layer.
// ROWS, COLUMNS [position][12 pairs][cos, sin]: the rotary embedding of pairs 8...19 and 20...31.
extern "C" __global__ PER_PROCESSOR void qkv(const uint4* __restrict__ A, const float* __restrict__ A_SCALE, const char* __restrict__ W, const float* __restrict__ TABLE,
                                             const float2* __restrict__ ROWS, const float2* __restrict__ COLUMNS, const float2* __restrict__ TIME,
                                             const float2* __restrict__ SHIFT, const float2* __restrict__ KEY_WEIGHT, float key_eps, float value_eps,
                                             uint4* __restrict__ Q, float* __restrict__ Q_SCALE, uint2* __restrict__ Q_BEFORE, float* __restrict__ Q_EXTRA,
                                             char* __restrict__ PLANE, uint4* __restrict__ VALUES, float* __restrict__ HIGHEST, float* __restrict__ HIGHEST_NEXT,
                                             int H, int width) {
    extern __shared__ __align__(128) char shared[];
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2;
    const float* table = (const float*)(shared + TILE) + j * 32;
    const unsigned weights = weights_at(shared, DIM);
    const int columns = (width + 3) / 4, count = (H + 3) / 4 * columns;
    unsigned* highest = (unsigned*)(shared + TILE + 3 * 512 + 4);  // of the values, on this processor
    if (threadIdx.x < HK * D) highest[threadIdx.x] = 0;
    if (blockIdx.x == 0 && threadIdx.x < HK * D) HIGHEST_NEXT[threadIdx.x] = 0.f;
    share(W, TABLE, 6, count, shared, 128, DIM, [&](int tile, int strip) {  // 4 tiles of queries, the keys, the values
        int sum[16][4];
        multiply_tile<DIM>(sum, A + (size_t)strip * (DIM / 32 * 32), weights);
        const float scale[2] = {A_SCALE[strip * 16 + r], A_SCALE[strip * 16 + r + 8]};
        const int y = strip / columns * 4 + r / 4, x = strip % columns * 4 + r % 4;
        UNROLL for (int half = 0; half < 2; ++half) {  // 64 channels: a head
            float v[8][4];
            UNROLL for (int n = 0; n < 8; ++n) {
                const float2 s = *(const float2*)(table + 16 * half + 2 * n), low = *(const float2*)(table + 128 + 16 * half + 2 * n), bias = *(const float2*)(table + 256 + 16 * half + 2 * n);
                UNROLL for (int h = 0; h < 2; ++h) {
                    v[n][2 * h] = fmaf(fmaf(__int_as_float(sum[8 * half + n][2 * h]), s.x, low.x), scale[h], bias.x);
                    v[n][2 * h + 1] = fmaf(fmaf(__int_as_float(sum[8 * half + n][2 * h + 1]), s.y, low.y), scale[h], bias.y);
                }
            }
            if (tile >= 4) {
                UNROLL for (int h = 0; h < 2; ++h) {
                    float all = 0.f;
                    UNROLL for (int n = 0; n < 8; ++n) all = fmaf(v[n][2 * h], v[n][2 * h], fmaf(v[n][2 * h + 1], v[n][2 * h + 1], all));
                    const float by = rsqrtf(sum_lanes(all, 4) / D + (tile == 4 ? key_eps : value_eps));
                    UNROLL for (int n = 0; n < 8; ++n) { v[n][2 * h] *= by; v[n][2 * h + 1] *= by; }
                }
            }
            if (tile == 5) {
                uint4* out = VALUES + ((size_t)strip * 8 + half * 4) * 32 + lane;
                UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int p = 0; p < 2; ++p)
                    out[(2 * h + p) * 32] = make_uint4(pair(v[4 * p][2 * h], v[4 * p][2 * h + 1]), pair(v[4 * p + 1][2 * h], v[4 * p + 1][2 * h + 1]),
                                                       pair(v[4 * p + 2][2 * h], v[4 * p + 2][2 * h + 1]), pair(v[4 * p + 3][2 * h], v[4 * p + 3][2 * h + 1]));
                UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int e = 0; e < 2; ++e) {
                    const float high = over_lanes(fmaxf(fabsf(v[n][e]), fabsf(v[n][2 + e])), 4, 32);
                    if (lane < 4) atomicMax(highest + half * D + n * 8 + 2 * j + e, __float_as_uint(high));  // the bits of positive floats are in order
                }
                continue;
            }
            if (tile == 4) UNROLL for (int n = 0; n < 8; ++n) {
                const float2 w = KEY_WEIGHT[4 * n + j];
                UNROLL for (int h = 0; h < 2; ++h) { v[n][2 * h] *= w.x; v[n][2 * h + 1] *= w.y; }
            }
            auto turn = [&](float* p, const float2& by) { const float a = p[0], b = p[1]; p[0] = fmaf(a, by.x, -b * by.y); p[1] = fmaf(a, by.y, b * by.x); };
            UNROLL for (int n = 0; n < 3; ++n) {
                turn(v[2 + n], ROWS[y * 12 + n * 4 + j]);
                turn(v[2 + n] + 2, ROWS[(y + 2) * 12 + n * 4 + j]);
                const float2 by = COLUMNS[x * 12 + n * 4 + j];
                turn(v[5 + n], by); turn(v[5 + n] + 2, by);
            }
            const float2* shift = SHIFT + (tile == 4 ? half : (tile * 2 + half) / (HQ / HK)) * 32 + j;
            float high[2] = {1e-12f, 1e-12f};
            if (tile == 4) {  // one scale for the strip
                const bool inside[2] = {x < width && y < H, x < width && y + 2 < H};
                UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int h = 0; h < 2; ++h) {
                    v[n][2 * h] = inside[h] ? v[n][2 * h] - shift[4 * n].x : 0.f; v[n][2 * h + 1] = inside[h] ? v[n][2 * h + 1] - shift[4 * n].y : 0.f;
                    high[0] = fmaxf(high[0], fmaxf(fabsf(v[n][2 * h]), fabsf(v[n][2 * h + 1])));
                }
                high[0] = over_lanes(high[0], 1, 32);
                const float by = 127.f / high[0];
                if (lane == 0) ((float*)key_scales_of(PLANE, count, half))[strip] = high[0] / 127.f;
                unsigned* out = (unsigned*)(keys_of(PLANE, count, half) + (size_t)strip * STRIP_BYTES) + r * 16 + j;
                UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int m = 0; m < 4; ++m)
                    out[h * 128 + m * 4] = bytes4(rounded(v[2 * m][2 * h], by), rounded(v[2 * m][2 * h + 1], by), rounded(v[2 * m + 1][2 * h], by), rounded(v[2 * m + 1][2 * h + 1], by));
                continue;
            }
            const size_t at = (size_t)(tile * 2 + half) * count + strip;
            float before[2][4], extra[2] = {0.f, 0.f};
            UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int h = 0; h < 2; ++h) {
                const float2 by = TIME[4 * n + j];
                const float a = v[n][2 * h], b = v[n][2 * h + 1];
                before[n][2 * h] = fmaf(a, by.x, b * by.y); before[n][2 * h + 1] = fmaf(b, by.x, -a * by.y);
                high[h] = fmaxf(high[h], fmaxf(fabsf(before[n][2 * h]), fabsf(before[n][2 * h + 1])));
                extra[h] = fmaf(before[n][2 * h] - a, shift[4 * n].x, fmaf(before[n][2 * h + 1] - b, shift[4 * n].y, extra[h]));
            }
            unsigned turned[2];
            float by[2];
            UNROLL for (int h = 0; h < 2; ++h) {
                UNROLL for (int n = 0; n < 8; ++n) high[h] = fmaxf(high[h], fmaxf(fabsf(v[n][2 * h]), fabsf(v[n][2 * h + 1])));
                high[h] = over_lanes(high[h], 1, 4); extra[h] = sum_lanes(extra[h], 4);
                by[h] = 127.f / high[h];
                if (j == 0) { Q_SCALE[at * 16 + r + 8 * h] = high[h] / 127.f; Q_EXTRA[at * 16 + r + 8 * h] = extra[h] * SOFTMAX_SCALE; }
                turned[h] = bytes4(rounded(before[0][2 * h], by[h]), rounded(before[0][2 * h + 1], by[h]), rounded(before[1][2 * h], by[h]), rounded(before[1][2 * h + 1], by[h]));
            }
            Q_BEFORE[at * 32 + lane] = make_uint2(turned[0], turned[1]);
            store_rows(Q + at * 64 + lane, v, 0, by);
        }
    });
    if (threadIdx.x < HK * D && highest[threadIdx.x]) atomicMax((unsigned*)HIGHEST + threadIdx.x, highest[threadIdx.x]);
}

// The values of a KV plane and their scales, from what qkv left. WEIGHT: of their RMSNorm.
// A block for each strip, a warp for each head.
extern "C" __global__ __launch_bounds__(HK * 32) void quantize_values(const uint4* __restrict__ VALUES, const float2* __restrict__ HIGHEST,
                                                                       const float2* __restrict__ WEIGHT, char* __restrict__ PLANE, int count) {
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, group = threadIdx.x >> 5, strip = blockIdx.x;
    float2 by[8];
    UNROLL for (int n = 0; n < 8; ++n) {
        const float2 high = HIGHEST[group * 32 + 4 * n + j], w = WEIGHT[4 * n + j];
        by[n] = make_float2(copysignf(127.f / fmaxf(high.x, 1e-12f), w.x), copysignf(127.f / fmaxf(high.y, 1e-12f), w.y));
        if (strip == 0 && r == 0)
            ((float2*)value_scales_of(PLANE, count, group))[4 * n + j] = make_float2(fmaxf(high.x * fabsf(w.x) / 127.f, 1e-20f), fmaxf(high.y * fabsf(w.y) / 127.f, 1e-20f));
    }
    unsigned q[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // [n]: of channels 2 j, 2 j + 1 of token r, then of token r + 8
    const uint4* in = VALUES + ((size_t)strip * 8 + group * 4) * 32 + lane;
    UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int p = 0; p < 2; ++p) {
        const uint4 v = in[(2 * h + p) * 32];
        const unsigned two[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int k = 0; k < 4; ++k) {
            const unsigned a = rounded(to_float(two[k]), by[4 * p + k].x), b = rounded(to_float(two[k] >> 16), by[4 * p + k].y);
            q[4 * p + k] = h ? __byte_perm(q[4 * p + k], __byte_perm(a, b, 0x0040), 0x5410) : __byte_perm(a, b, 0x0040);
        }
    }
    // The even tokens take the even channels of both, the odd tokens the odd ones.
    unsigned* out = (unsigned*)(values_of(PLANE, count, group) + (size_t)strip * STRIP_BYTES);
    UNROLL for (int n = 0; n < 8; ++n) {
        const unsigned other = __shfl_xor_sync(ALL_LANES, q[n], 4);
        const unsigned word = r & 1 ? __byte_perm(other, q[n], 0x7351) : __byte_perm(q[n], other, 0x6240);
        out[(n * 8 + 2 * j + (r & 1)) * 4 + r / 2] = word;
    }
}

// Adds OUTPUTS outputs (MAGIC * bias is still in total) to the rows of X.
template <int OUTPUTS> INLINE void add_to_rows(uint4* x, const float (&total)[OUTPUTS / 8][4], const float* bias, const float* table) {
    UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int p = 0; p < OUTPUTS / 32; ++p) {
        const uint4 old = x[(h * 4 + p) * 32];
        const unsigned v[4] = {old.x, old.y, old.z, old.w};
        unsigned w[4];
        UNROLL for (int k = 0; k < 4; ++k) {
            const int n = 4 * p + k;
            const float2 s = *(const float2*)(table + 2 * n), b = *(const float2*)(table + 2 * OUTPUTS + 2 * n);
            w[k] = pair(fmaf(fmaf(-MAGIC, bias[h], total[n][2 * h]), s.x, b.x) + to_float(v[k]),
                        fmaf(fmaf(-MAGIC, bias[h], total[n][2 * h + 1]), s.y, b.y) + to_float(v[k] >> 16));
        }
        x[(h * 4 + p) * 32] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}
// Adds to X the product of A, whose strips are strip_step chunks apart.
template <int CHUNKS, int OUTPUTS> INLINE void add_product(const uint4* A, const float* A_SCALE, const char* W, const float* TABLE, uint4* X, int count,
                                                           size_t strip_step, size_t chunk_step, char* shared) {
    const int row_bytes = (CHUNKS + 1) / 2 * 128, lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2;
    const float* table = (const float*)(shared + OUTPUTS * row_bytes) + j * OUTPUTS / 4;
    const unsigned weights = weights_at(shared, row_bytes);
    share(W, TABLE, DIM / OUTPUTS, count, shared, OUTPUTS, row_bytes, [&](int tile, int strip) {
        float total[OUTPUTS / 8][4], bias[2];
        sum_chunks<CHUNKS, OUTPUTS>(total, bias, A + strip * strip_step * 64 + lane, A_SCALE + strip * strip_step * 16 + r, chunk_step, weights, row_bytes);
        add_to_rows<OUTPUTS>(X + (size_t)strip * 1024 + tile * OUTPUTS / 128 * 256 + tile * OUTPUTS % 128 / 32 * 32 + lane, total, bias, table);
    });
}
// The attention's output layer, added to X. A [HQ][count][2][32 lanes]: a chunk is a head.
extern "C" __global__ PER_PROCESSOR void project(const uint4* __restrict__ A, const float* __restrict__ A_SCALE, const char* __restrict__ W,
                                                 const float* __restrict__ TABLE, uint4* __restrict__ X, int count) {
    extern __shared__ __align__(128) char shared[];
    add_product<HQ, 128>(A, A_SCALE, W, TABLE, X, count, 1, count, shared);
}

// SwiGLU's gate and up (outputs 16 m + c and 16 m + 8 + c of a tile: hidden channel 8 m + c), and
// silu(gate) * up in INT8, OUT [count][tiles][2][32 lanes] with a scale for each token and tile.
extern "C" __global__ PER_PROCESSOR void up(const uint4* __restrict__ A, const float* __restrict__ A_SCALE, const char* __restrict__ W,
                                            const float* __restrict__ TABLE, uint4* __restrict__ OUT, float* __restrict__ OUT_SCALE, int count) {
    extern __shared__ __align__(128) char shared[];
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, tiles = HIDDEN / 64;
    const float* table = (const float*)(shared + TILE) + j * 32;
    const unsigned weights = weights_at(shared, DIM);
    share(W, TABLE, tiles, count, shared, 128, DIM, [&](int tile, int strip) {
        int sum[16][4];
        multiply_tile<DIM>(sum, A + (size_t)strip * (DIM / 32 * 32), weights);
        float y[8][4], high[2] = {1e-20f, 1e-20f};
        const float half[2] = {A_SCALE[strip * 16 + r] * 0.5f, A_SCALE[strip * 16 + r + 8] * 0.5f};
        UNROLL for (int m = 0; m < 8; ++m) {
            const float2 gs = *(const float2*)(table + 4 * m), us = *(const float2*)(table + 4 * m + 2);
            const float2 g0 = *(const float2*)(table + 128 + 4 * m), u0 = *(const float2*)(table + 128 + 4 * m + 2);
            UNROLL for (int i = 0; i < 4; ++i) {
                const float gate = fmaf(__int_as_float(sum[2 * m][i]), i % 2 ? gs.y : gs.x, i % 2 ? g0.y : g0.x) * half[i / 2];
                const float up = fmaf(__int_as_float(sum[2 * m + 1][i]), i % 2 ? us.y : us.x, i % 2 ? u0.y : u0.x);
                y[m][i] = fmaf(gate, tanh_(gate), gate) * up;  // silu(g) = g / 2 * (1 + tanh(g / 2))
                high[i / 2] = fmaxf(high[i / 2], fabsf(y[m][i]));
            }
        }
        const size_t at = (size_t)strip * tiles + tile;
        float by[2];
        UNROLL for (int h = 0; h < 2; ++h) {
            high[h] = over_lanes(high[h], 1, 4);
            by[h] = 127.f / high[h];
            if (j == 0) OUT_SCALE[at * 16 + r + 8 * h] = high[h] * half[h] * (2.f / 127.f);
        }
        store_rows(OUT + at * 64 + lane, y, 0, by);
    });
}
// SwiGLU's second product, added to X: 64 outputs at a time, so that their weights fit in shared memory.
extern "C" __global__ PER_PROCESSOR void down(const uint4* __restrict__ A, const float* __restrict__ A_SCALE, const char* __restrict__ W,
                                              const float* __restrict__ TABLE, uint4* __restrict__ X, int count) {
    extern __shared__ __align__(128) char shared[];
    add_product<HIDDEN / 64, 64>(A, A_SCALE, W, TABLE, X, count, HIDDEN / 64, 1, shared);
}
