// Added in this fork (2027-01-02). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE). Adapted from the FlashVSR+ fork's
// models/product_kernels.py (Apache License 2.0).

// out = f(rows * weights + bias) for the INT8 linear layers of Wan's blocks, and all that stands between a product
// and the next one (layouts: wan_rows.cu).
//
// One block of 8 warps stays on each processor and takes one tile after another: a window of ROWS tokens and TILE
// outputs. A warp has 32 of the tokens and 128 of the outputs. The products of 128 channels are a step; while the
// tensor cores multiply one, the next is copied to the other half of the shared memory. The sums of a step are added up
// in FP32, times the scales that its rows have.
//
// A LayerNorm before the product is part of what follows it: W (x - mean) / deviation = (W x - mean * W 1) / deviation.
//
// The build gives KIND, STEPS (0: only what follows a product), NORM (the rows lack their LayerNorm), UNSIGNED (the
// rows have no sign) and GROUP (the tiles that go over all windows before the next ones).
#define ADD 1      // to the hidden state; the rows of the next product are the sum's
#define GELU 2     // the rows of the next product, without a sign and LOWEST too high
#define PROJECT 3  // queries, keys and values for prepare, BF16 [3][HEADS][tokens][128]
#define QUERY 4    // queries for cross_attend, INT8 [windows][HEADS][8 strips][4 parts][32 lanes]
#define THREADS 256
#define TILE 256
#define A_DATA (ROWS * 128)
#define W_STEP (TILE * 128)  // [8 pieces][TILE][16]
#define STAGE (STEP_BYTES + W_STEP)
#define MT 2                 // a warp's 16s of rows
#define NT 16                // and 8s of outputs
#define PAIRS (NT / 2)
#define KS 4                 // products along a step
#define COPIES_A (A_DATA / 16 / THREADS)
#define COPIES_W (W_STEP / 16 / THREADS)
#define COPIES (COPIES_A + COPIES_W + 1)
#define LOWEST 0.17f         // GELU is above -LOWEST

#if UNSIGNED
#define MMA "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
#else
#define MMA "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
#endif
// The sums start at MAGIC_BITS: they are the bits of MAGIC + the product.
INLINE void multiply(unsigned* sum, const unsigned* a, const unsigned* b, bool first) {
    if (first)
        asm volatile(MMA "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                     : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(MAGIC_BITS));
    else
        asm volatile(MMA "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
INLINE void prefetch(const void* line) { asm volatile("prefetch.global.L2 [%0];" :: "l"(line)); }
// For a LayerNorm, 1 / the deviation of a row, and its mean times that, from the sums of its HEADS parts and of their
// squares. Each of the row's lanes has a quarter of them.
INLINE float2 row_norm(const float2* from) {
    float2 all = make_float2(0.f, 0.f);
    UNROLL for (int i = 0; i < HEADS / 4; ++i) { const float2 part = from[i]; all.x += part.x; all.y += part.y; }
    const float mean = sum_lanes(all.x, 4) * (1.f / DIM), square = sum_lanes(all.y, 4) * (1.f / DIM);
    const float factor = inverse_root(square - mean * mean + EPS);
    return make_float2(factor, mean * factor);
}
// GELU(2 * half) + more, with tanh.
INLINE float gelu(float half, float more) {
    return fmaf(half, tanh_(fmaf(half * half, 8.f * 0.7978845608f * 0.044715f, 2.f * 0.7978845608f) * half), half + more);
}

// A: the rows. STATS (NORM): [windows][ROWS][HEADS] the sums of 128 channels and of their squares. W: the weights,
// [tiles][STEPS][W_STEP]. COLUMNS [tiles][TILE / 2]: the gains and biases of two outputs. OTHERS, the same of two
// numbers: 1 / gain (ADD), or the sums of the weights (NORM). FACTORS, the same: what the next product's rows are
// multiplied by (ADD), or 1 / the RMSNorm's weights^2, which are in the gains (PROJECT, QUERY).
// HIDDEN: the hidden state (ADD). OUT: see KIND. SCALES (QUERY): [windows][HEADS][ROWS]. SUMS: like STATS (ADD), or the
// sums of the squares for the RMSNorm, [queries, keys][windows][ROWS][HEADS] (PROJECT, QUERY).
extern "C" __global__ __launch_bounds__(THREADS) void product(
        const char* A, const float2* STATS, const char* W, const float4* COLUMNS, const float2* OTHERS, const float2* FACTORS,
        uint4* HIDDEN, char* OUT, float* SCALES, float* SUMS, const int windows, const int tiles) {
    extern __shared__ __align__(128) char shared[];
    const unsigned base = shared_address(shared);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3, warp_m = warp >> 1, warp_n = warp & 1;
    const int items = windows * tiles, blocks = gridDim.x;
#if NORM   // the tiles of a group have the same rows, whose statistics are loaded once
    const int advance = 1, end = (int)((long long)items * (blockIdx.x + 1) / blocks);
    int item = (int)((long long)items * blockIdx.x / blocks);
#else
    const int advance = blocks, end = items;
    int item = blockIdx.x;
#endif
    if (item >= end) return;
    // The L2 cache holds the weights of a group and the rows of all windows, but not the weights of all tiles.
    auto tile_of = [&](int item) { return item / (windows * GROUP) * GROUP + item % GROUP; };
    auto window_of = [&](int item) { return item / GROUP % windows; };
    auto row_of = [&](int m, int h) { return warp_m * 32 + m * 16 + h * 8 + (lane >> 2); };
    float total[MT][NT][4];  // [..][output n * 8 + j * 2][row h * 8 + lane / 4: 2][2]
#if STEPS
    float scales[MT][2];     // the sums of the scales so far
    UNROLL for (int m = 0; m < MT; ++m) scales[m][0] = scales[m][1] = 0.f;
    const unsigned mine = base + tid * 16;
    const char *from_a, *from_w;  // the step to copy next
    bool on = true;               // is there one?
    auto find = [&](int item) {
        from_a = A + (size_t)window_of(item) * STEPS * STEP_BYTES + tid * 16;
        from_w = W + (size_t)tile_of(item) * STEPS * W_STEP + tid * 16;
        on = item < end;
    };
    auto copy = [&](int i, unsigned to) {
        if (i < COPIES_A) copy16(to + i * THREADS * 16, from_a + i * THREADS * 16);
        else if (i < COPIES_A + COPIES_W) copy16(to + STEP_BYTES + (i - COPIES_A) * THREADS * 16, from_w + (i - COPIES_A) * THREADS * 16);
        else if (i < COPIES && tid < ROWS / 4) copy16(to + A_DATA, from_a + A_DATA);
    };
    find(item);
    UNROLL for (int i = 0; i < COPIES; ++i) copy(i, mine);
    COMMIT_COPIES;
    WAIT_FOR_COPIES;
    __syncthreads();
    from_a += STEP_BYTES; from_w += W_STEP;

    const unsigned my_a = ((lane >> 4) * ROWS + warp_m * 16 * MT + (lane & 15)) * 16;
    const unsigned my_w = STEP_BYTES + ((lane >> 3 & 1) * TILE + warp_n * 8 * NT + (lane & 7) + (lane >> 4) * 8) * 16;
    const unsigned my_scales = A_DATA + (warp_m * 16 * MT + (lane >> 2)) * 4;
    float scale[MT][2];
    unsigned at = base, a[MT][KS][4], b[KS][4];
    auto load_a = [&](int k) { UNROLL for (int m = 0; m < MT; ++m) load_matrix(at + my_a + (k * 2 * ROWS + m * 16) * 16, a[m][k]); };
    auto load_w = [&](int k, int q) { load_matrix(at + my_w + (k * 2 * TILE + q * 16) * 16, b[k]); };
#endif
#if NORM
    float factor[MT][2], lift[MT][2];  // 1 / the rows' standard deviation, and their mean times that
    int window_before = -1;
#endif
    for (; item < end; item += advance) {
        const int window = window_of(item), tile = tile_of(item);
        const int two = tile * (TILE / 2) + warp_n * 64 + j;    // the lane's first two outputs
        const int part = (window * tiles + tile) * 2 + warp_n;  // 128 outputs of a window
#if NORM
        if (window != window_before) {
            window_before = window;
            UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
                const float2 norm = row_norm(STATS + ((size_t)window * ROWS + row_of(m, h)) * HEADS + j * (HEADS / 4));
                factor[m][h] = norm.x; lift[m][h] = norm.y;
            }
        }
#endif
#if KIND == ADD
        // The sums start from the hidden state, in units of the products.
        float2 inverse[NT];
        UNROLL for (int n = 0; n < NT; ++n) inverse[n] = STEPS ? OTHERS[two + n * 4] : make_float2(1.f, 1.f);
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int n = 0; n < NT; n += 4) {
            const uint4 v = HIDDEN[((size_t)part * 16 + n + j) * ROWS + row_of(m, h)];
            const unsigned r[4] = {v.x, v.y, v.z, v.w};
            UNROLL for (int i = 0; i < 4; ++i) total[m][n + i][h * 2] = __uint_as_float(r[i]);
        }
        UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            const float2 v = from_halves(__float_as_uint(total[m][n][h * 2]));
            total[m][n][h * 2] = v.x * inverse[n].x;
            total[m][n][h * 2 + 1] = v.y * inverse[n].y;
        }
#else
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 4; ++i) total[m][n][i] = 0.f;
#endif
#if STEPS
        unsigned sum[2][MT][2][4];
        // Adds a quarter of the products of a pair of 8 outputs.
        auto accumulate = [&](int q, int quarter) {
            const int m = quarter >> 1, n = quarter & 1;
            UNROLL for (int i = 0; i < 4; ++i)
                asm volatile("fma.rn.f32 %0, %1, %2, %0;" : "+f"(total[m][q * 2 + n][i]) : "f"(__uint_as_float(sum[q & 1][m][n][i])), "f"(scale[m][i / 2]));
        };
        auto load_scales = [&]() {
            UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
                float& to = scale[m][h];
                asm volatile("ld.shared.f32 %0, [%1];" : "=f"(to) : "r"(at + my_scales + (m * 16 + h * 8) * 4));
#if NORM
                to *= factor[m][h];
#endif
                scales[m][h] += to;
            }
        };
        load_scales();
        UNROLL for (int k = 0; k < KS; ++k) { load_a(k); load_w(k, 0); }
        _Pragma("unroll 1")
        for (int step = 0; step < STEPS; ++step) {
            const unsigned to = mine + ((at - base) ^ STAGE);
#if KIND == ADD
            if (step == (STEPS > 24 ? STEPS - 24 : STEPS - 4) && item + advance < end) {
                const size_t next = (size_t)window_of(item + advance) * tiles + tile_of(item + advance);
                const char* line = (const char*)HIDDEN + (next * 2 * THREADS + tid) * 128;
                prefetch(line); prefetch(line + THREADS * 128);
            }
#endif
            UNROLL for (int q = 0; q < PAIRS; ++q) {
                const bool last = q == PAIRS - 1;
                UNROLL for (int k = 0; k < KS; ++k) {
                    UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int n = 0; n < 2; ++n)
                        multiply(sum[q & 1][m][n], a[m][k], b[k] + 2 * n, k == 0);
                    if (q > 0) accumulate(q - 1, k);
                    if (!last) load_w(k, q + 1);
                    const int turn = q * KS + k;  // two copies at a time
                    if (turn % 2 == 0 && turn < COPIES && on) { copy(turn, to); copy(turn + 1, to); }
                    if (q == PAIRS - 2 && k == KS - 1) {  // all of the last pair is in registers
                        COMMIT_COPIES;
                        WAIT_FOR_COPIES;
                        __syncthreads();
                        at = base + ((at - base) ^ STAGE);
                        from_a += STEP_BYTES; from_w += W_STEP;
                        if (step == STEPS - 2) find(item + advance);
                    }
                    if (last) { load_a(k); load_w(k, 0); }  // (of the next tile: again, so that they need no registers until then)
                }
            }
            UNROLL for (int quarter = 0; quarter < 4; ++quarter) accumulate(PAIRS - 1, quarter);
            if (step + 1 < STEPS) load_scales();
        }

        // The sums are complete.
        float less[MT][2];
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) { less[m][h] = scales[m][h] * MAGIC; scales[m][h] = 0.f; }
        // Each load waits for the L2 cache: many at once.
        UNROLL for (int first = 0; first < NT; first += NT / 2) {
            float4 columns[NT / 2];
            float2 weights[NT / 2];
            UNROLL for (int n = 0; n < NT / 2; ++n) {
                columns[n] = COLUMNS[two + (first + n) * 4];
                if (NORM) weights[n] = OTHERS[two + (first + n) * 4];
            }
            UNROLL for (int k = 0; k < NT / 2; ++k) UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
                const float4 c = columns[k];
                const int n = first + k;
                float low = c.z, high = c.w;
#if NORM
                low = fmaf(-lift[m][h], weights[k].x, low); high = fmaf(-lift[m][h], weights[k].y, high);
#endif
                total[m][n][h * 2] = fmaf(total[m][n][h * 2] - less[m][h], c.x, low);
                total[m][n][h * 2 + 1] = fmaf(total[m][n][h * 2 + 1] - less[m][h], c.y, high);
            }
        }
#endif
#if KIND == ADD && STEPS
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int n = 0; n < NT; n += 4) {
            unsigned r[4];
            UNROLL for (int i = 0; i < 4; ++i) r[i] = to_halves(total[m][n + i][h * 2], total[m][n + i][h * 2 + 1]);
            HIDDEN[((size_t)part * 16 + n + j) * ROWS + row_of(m, h)] = make_uint4(r[0], r[1], r[2], r[3]);
        }
#endif
#if KIND == ADD || KIND == GELU  // the rows of the next product: a step has 128 of these outputs
#if KIND == ADD
        float2 factors[NT];
        UNROLL for (int n = 0; n < NT; ++n) factors[n] = FACTORS[two + n * 4];
#endif
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            Values v;
            const int row = row_of(m, h);
            UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int e = 0; e < 2; ++e) v[n][e] = total[m][n][h * 2 + e];
#if KIND == ADD
            float whole = 0.f, square = 0.f;
            UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int e = 0; e < 2; ++e) {
                whole += v[n][e]; square = fmaf(v[n][e], v[n][e], square);
                v[n][e] *= e ? factors[n].y : factors[n].x;
            }
            whole = sum_lanes(whole, 4); square = sum_lanes(square, 4);
            if (j == 0) ((float2*)SUMS)[((size_t)window * ROWS + row) * HEADS + tile * 2 + warp_n] = make_float2(whole, square);
            rotate(v);
            const float high = highest_of(v), levels = 127.f;
#else
            float high = 0.f;
            const float levels = 255.f;
            UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int e = 0; e < 2; ++e) {
                v[n][e] = gelu(v[n][e], LOWEST);  // (the gains are halved)
                high = fmaxf(high, v[n][e]);
            }
#endif
            const float top = fmaxf(over_lanes(high, 1, 4), 1e-8f);
            char* const out = OUT + (size_t)part * STEP_BYTES;
            if (j == 0) ((float*)(out + A_DATA))[row] = top * (1.f / levels);
            store_row(out, row, j, v, levels * reciprocal(top));
        }
#else
        const int kind = (tile * 2 + warp_n) / HEADS, head = (tile * 2 + warp_n) % HEADS;  // queries, keys, values
        if (kind < 2) {  // the sums of the squares, without the norm's weights
            float square[MT][2];
            UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) square[m][h] = 0.f;
            UNROLL for (int first = 0; first < NT; first += NT / 2) {
                float2 squares[NT / 2];
                UNROLL for (int n = 0; n < NT / 2; ++n) squares[n] = FACTORS[two + (first + n) * 4];
                UNROLL for (int k = 0; k < NT / 2; ++k) UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
                    const float low = total[m][first + k][h * 2], up = total[m][first + k][h * 2 + 1];
                    square[m][h] = fmaf(low * low, squares[k].x, fmaf(up * up, squares[k].y, square[m][h]));
                }
            }
            UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
                const float all = sum_lanes(square[m][h], 4);
                if (j == 0) SUMS[((size_t)(kind * windows + window) * ROWS + row_of(m, h)) * HEADS + head] = all;
            }
        }
#if KIND == PROJECT
        uint4* const out = (uint4*)OUT + ((size_t)(tile * 2 + warp_n) * windows + window) * (16 * ROWS) + j;
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int n = 0; n < NT; n += 4) {
            unsigned r[4];
            UNROLL for (int i = 0; i < 4; ++i) r[i] = pair(total[m][n + i][h * 2], total[m][n + i][h * 2 + 1]);
            out[row_of(m, h) * 16 + n] = make_uint4(r[0], r[1], r[2], r[3]);
        }
#else
        UNROLL for (int m = 0; m < MT; ++m) {
            unsigned r[2][8];
            UNROLL for (int h = 0; h < 2; ++h) {
                Values v;
                UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int e = 0; e < 2; ++e) v[n][e] = total[m][n][h * 2 + e];
                const float top = fmaxf(over_lanes(highest_of(v), 1, 4), 1e-8f);
                if (j == 0) SCALES[((size_t)window * HEADS + head) * ROWS + row_of(m, h)] = top * (1.f / 127.f);
                to_words(v, 127.f * reciprocal(top), r[h]);
            }
            uint4* const out = (uint4*)OUT + (((size_t)window * HEADS + head) * 8 + warp_m * 2 + m) * 128 + lane;
            UNROLL for (int c = 0; c < 4; ++c) out[c * 32] = make_uint4(r[0][2 * c], r[1][2 * c], r[0][2 * c + 1], r[1][2 * c + 1]);
        }
#endif
#endif
    }
}
