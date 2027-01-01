// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Flash's pixel head (layouts: flash_rows.cu): INT8 products from the rows to the FEATURES (with SiLU) and to
// the pixels, which are added to the enlarged input frame and written as finished RGB.

// OUT [count][16 chunks][2][32 lanes] with a scale for each token and chunk, 64 features.
extern "C" __global__ PER_PROCESSOR void features(const uint4* __restrict__ A, const float* __restrict__ A_SCALE, const char* __restrict__ W,
                                                  const float* __restrict__ TABLE, uint4* __restrict__ OUT, float* __restrict__ OUT_SCALE, int count) {
    extern __shared__ __align__(128) char shared[];
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, tiles = FEATURES / 128;
    const float* table = (const float*)(shared + TILE) + j * 32;
    const unsigned weights = weights_at(shared, DIM);
    share(W, TABLE, tiles, count, shared, 128, DIM, [&](int tile, int strip) {
        int sum[16][4];
        multiply_tile<DIM>(sum, A + (size_t)strip * (DIM / 32 * 32), weights);
        float y[16][4];
        const float scale[2] = {A_SCALE[strip * 16 + r], A_SCALE[strip * 16 + r + 8]};
        UNROLL for (int n = 0; n < 16; ++n) {
            const float2 s = *(const float2*)(table + 2 * n), low = *(const float2*)(table + 128 + 2 * n), bias = *(const float2*)(table + 256 + 2 * n);
            UNROLL for (int i = 0; i < 4; ++i) {
                const float half = 0.5f * fmaf(fmaf(__int_as_float(sum[n][i]), i % 2 ? s.y : s.x, i % 2 ? low.y : low.x), scale[i / 2], i % 2 ? bias.y : bias.x);
                y[n][i] = fmaf(half, tanh_(half), half);  // silu(x) = x / 2 * (1 + tanh(x / 2))
            }
        }
        UNROLL for (int chunk = 0; chunk < 2; ++chunk) {
            const size_t at = (size_t)strip * tiles * 2 + tile * 2 + chunk;
            float by[2];
            UNROLL for (int h = 0; h < 2; ++h) {
                float high = 1e-20f;
                UNROLL for (int n = 8 * chunk; n < 8 * chunk + 8; ++n) high = fmaxf(high, fmaxf(fabsf(y[n][2 * h]), fabsf(y[n][2 * h + 1])));
                high = over_lanes(high, 1, 4);
                by[h] = 127.f / high;
                if (j == 0) OUT_SCALE[at * 16 + r + 8 * h] = high / 127.f;
            }
            store_rows(OUT + at * 64 + lane, y, 8 * chunk, by);
        }
    });
}

// The input frame FROM (BF16 [3][h][w]) enlarged UPSCALE times, bicubic. TO: FP16 [out_h][out_w][3].
// Output row (or column) UPSCALE * i + UPSCALE / 2 + k takes input rows i - 1 ... i + 2 with the
// weights CUBIC [k]. A warp for a row of 64 pixels.
extern "C" __global__ __launch_bounds__(256) void enlarge(const u16* __restrict__ FROM, int h, int w, const float4* __restrict__ CUBIC, unsigned* __restrict__ TO,
                                                           int out_h, int out_w) {
    const int COLUMNS = 64 / UPSCALE + 4, lane = threadIdx.x & 31;
    __shared__ float rows[8][4 * 32];
    float* row = rows[threadIdx.x >> 5];
    const int y = blockIdx.y * 8 + (threadIdx.x >> 5), left = blockIdx.x * 64, x0 = blockIdx.x * (64 / UPSCALE) - 2;  // the first input column
    if (y >= out_h) return;
    const int up = (y + UPSCALE / 2) / UPSCALE - 1;
    const float4 c = CUBIC[y - UPSCALE / 2 - UPSCALE * up];
    const u16* line[4];
    UNROLL for (int n = 0; n < 4; ++n) line[n] = FROM + (size_t)min(max(up - 1 + n, 0), h - 1) * w;
    UNROLL for (int i = 0; i < 4; ++i) {
        const int at = i * 32 + lane;
        if (at < COLUMNS * 3) {
            const size_t x = (size_t)(at % 3) * h * w + min(max(x0 + at / 3, 0), w - 1);
            row[at] = c.x * to_float(line[0][x]) + c.y * to_float(line[1][x]) + c.z * to_float(line[2][x]) + c.w * to_float(line[3][x]);
        }
    }
    __syncwarp();
    unsigned* to = TO + ((size_t)y * out_w * 3 + left * 3) / 2 + lane;
    UNROLL for (int i = 0; i < 3; ++i) {  // two values at a time
        float v[2];
        UNROLL for (int e = 0; e < 2; ++e) {
            const int value = 2 * (i * 32 + lane) + e, x = value / 3, at = (x + UPSCALE / 2) / UPSCALE - 1;
            const float4 k = CUBIC[x - UPSCALE / 2 - UPSCALE * at];
            const float* from = row + (at + 1) * 3 + value % 3;
            v[e] = k.x * from[0] + k.y * from[3] + k.z * from[6] + k.w * from[9];
        }
        if (left * 3 + 2 * (i * 32 + lane) < out_w * 3) to[i * 32] = pair16(v[0], v[1]);
    }
}

// 96 outputs at a time: two rows of 16 pixels of a token. BASE: enlarge's frame. OUT [out_h][out_w][3]:
// uint8, or uint16 with white at WHITE (DEEP).
extern "C" __global__ PER_PROCESSOR void pixels(const uint4* __restrict__ A, const float* __restrict__ A_SCALE, const char* __restrict__ W,
                                                const float* __restrict__ TABLE, const unsigned* __restrict__ BASE, void* __restrict__ OUT, int count, int columns, int out_h, int out_w) {
    extern __shared__ __align__(128) char shared[];
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2;
    const float* table = (const float*)(shared + 96 * FEATURES) + j * 24;
    const unsigned weights = weights_at(shared, FEATURES);
    share(W, TABLE, 8, count, shared, 96, FEATURES, [&](int tile, int strip) {
        float total[12][4], bias[2];
        sum_chunks<FEATURES / 64, 96>(total, bias, A + (size_t)strip * FEATURES + lane, A_SCALE + strip * (FEATURES / 4) + r, 1, weights, FEATURES);
        const int left = (strip % columns * 4 + r % 4) * 48 + 2 * j, top = (strip / columns * 4 + r / 4) * 16 + tile * 2;
        unsigned base[2][12];
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int n = 0; n < 12; ++n) {  // all loads before their first use
            const int y = top + 32 * h + n / 6, x = left + n % 6 * 8;
            base[h][n] = y < out_h && x < out_w * 3 ? BASE[((size_t)y * out_w * 3 + x) / 2] : 0;
        }
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int n = 0; n < 12; ++n) {
            const int y = top + 32 * h + n / 6, x = left + n % 6 * 8;
            const float2 s = *(const float2*)(table + 2 * n), b = *(const float2*)(table + 192 + 2 * n), add = from_pair16(base[h][n]);
            const float u = fmaf(fmaf(-MAGIC, bias[h], total[n][2 * h]), s.x, b.x) + add.x;
            const float v = fmaf(fmaf(-MAGIC, bias[h], total[n][2 * h + 1]), s.y, b.y) + add.y;
            const size_t at = ((size_t)y * out_w * 3 + x) / 2;
#if DEEP
            const unsigned c = rounded(fminf(fmaxf(fmaf(u, WHITE / 2, WHITE / 2), 0.f), WHITE), 1.f), d = rounded(fminf(fmaxf(fmaf(v, WHITE / 2, WHITE / 2), 0.f), WHITE), 1.f);
            if (y < out_h && x < out_w * 3) ((unsigned*)OUT)[at] = __byte_perm(c, d, 0x5410);
#else
            const unsigned c = (unsigned)fminf(fmaxf(fmaf(u, 127.5f, 127.5f), 0.f), 255.f), d = (unsigned)fminf(fmaxf(fmaf(v, 127.5f, 127.5f), 0.f), 255.f);
            if (y < out_h && x < out_w * 3) ((u16*)OUT)[at] = (u16)(c | d << 8);
#endif
        }
    });
}
