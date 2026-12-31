// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Wan's spatial attention (layouts: wan.cu): the queries of a tile of 8 x 16 tokens read the same STRIP_ROWS x
// STRIP_COLUMNS strips of keys in each frame. A query sees those of them that are in its own window,
// WINDOW_ROWS x WINDOW_COLUMNS tokens around it and inside the frame.
#define UNIT 4  // strips whose keys and values arrive together
#define SLOT (2 * UNIT * STRIP_BYTES)
#define SLOTS 3
#define TILE_WARPS 8
#define PAIRS (STRIP_ROWS * STRIP_COLUMNS / 2)
#define LOG2_254 7.9886847f  // the highest weight: 255 could reach 256 with the rounding errors and become 0

// PLANES: of one to four frames, the others null. OUT [H * W][HEADS][D] in INT8 with a scale for each token
// and head, OUT_SCALE [H * W][HEADS].
// STRIPS [tile][PAIRS]: pairs of neighbouring strips to read, the likely most important ones first: the
// first strip | its row among those of the tile << 24 | the column of the pair << 28. SEEN [tile][warp]: which
// of the pairs some of the 16 queries see (x, y & 255) and which of them all see whole (z, w & 255), the
// first row (y) and column (w) of the tile's strips << 8, and the strip of the queries (row: y, column: w) << 20.
//
// Two blocks stay on each processor and take a tile of one head after another; NEXT counts them (0 before
// and after). A warp has 16 queries. While the warps work on a unit, the next one arrives; they do not wait
// at barriers, but for how many of them have copied or finished a unit (see flash_attention.cu).
//
// The weighted sums stay in INT32: a weight is 255 * 2^(score - the highest so far), and the sums are made
// smaller when a higher one comes (5 to 10 times for a warp, as the strips are sorted). A pattern added before
// the rounding keeps the many small weights from vanishing.
extern "C" __global__ __launch_bounds__(TILE_WARPS * 32, 2) void attend(
       const uint4* __restrict__ Q, const float* __restrict__ Q_SCALE, const char* __restrict__ PLANE0, const char* __restrict__ PLANE1,
       const char* __restrict__ PLANE2, const char* __restrict__ PLANE3, uint4* __restrict__ OUT, float* __restrict__ OUT_SCALE,
       const int* __restrict__ STRIPS, const uint4* __restrict__ SEEN, int* NEXT, int tiles, int H, int W) {
    extern __shared__ __align__(128) char slots[];
    float4* scales = (float4*)(slots + SLOTS * SLOT);  // [slot][strip]
    int* list = (int*)(scales + SLOTS * UNIT);         // [PAIRS]
    int* item_ = list + PAIRS, *arrived = item_ + 1, *done = arrived + SLOTS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3, r = lane >> 2;
    const unsigned slots_at = shared_address(slots), scales_at = shared_address(scales);
    // For load_matrix: 16 keys with 32 bytes of their channels, and 16 channels with the 32 keys of two strips.
    // The values stay in lines of 128 bytes, as in the plane: scattered over the rows they arrive 2 times slower.
    const unsigned mine = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1), mine_values = (lane >> 3 & 1) * STRIP_BYTES + ((lane & 7) + (lane >> 4) * 8) * 16;
    const int count = (H + 3) / 4 * ((W + 3) / 4), seen_rows = min(H, WINDOW_ROWS), seen_columns = min(W, WINDOW_COLUMNS), each = PAIRS / 2;
    const int units = each * (PLANE3 ? 4 : PLANE2 ? 3 : PLANE1 ? 2 : 1);
    auto within = [](int v, int high) { return max(min(v, high), 0); };
    auto count_up = [&](int* counters, int unit) { KEEP_ORDER; if (lane == 0) atomicAdd(counters + unit % SLOTS, 1); };
    auto wait_for = [&](const int* counters, int unit) {
        if (unit >= 0) while (((const volatile int*)counters)[unit % SLOTS] < TILE_WARPS * (unit / SLOTS + 1)) {}
        KEEP_ORDER;
    };
    const Start start = start_of_sums();
    // Weights become bytes by adding this: then byte 1 of the bits is the weight, rounded after adding an
    // ordered dither over the strip's tokens (0 to 15 16ths, less 7.5 16ths).
    float pattern[4];
    UNROLL for (int i = 0; i < 4; ++i) pattern[i] = 49152.f + ((0x5D7F91B36E4CA280ull >> (i / 2 * 8 + 2 * j + i % 2) * 4 & 15) + 0.5f) / 16.f;
    for (;;) {
        if (tid == 0) {
            *item_ = atomicAdd(NEXT, 1);
            for (int i = 0; i < SLOTS; ++i) arrived[i] = done[i] = 0;
        }
        __syncthreads();
        const int item = *item_, items = tiles * HEADS;
        if (item >= items) {
            if (tid == 0 && item == items + (int)gridDim.x - 1) *NEXT = 0;  // the last one: for the next launch
            break;
        }
        const int head = item / tiles, tile = item % tiles;
        if (tid < PAIRS) list[tid] = STRIPS[tile * PAIRS + tid];
        const uint4 seen = SEEN[tile * TILE_WARPS + warp];
        const unsigned long long some = (unsigned long long)(seen.y & 255) << 32 | seen.x, whole = (unsigned long long)(seen.w & 255) << 32 | seen.z;
        const int by = seen.y >> 20, bx = seen.w >> 20, y0 = seen.y >> 8 & 0xFFF, x0 = seen.w >> 8 & 0xFFF;
        const bool busy = some != 0;
        __syncthreads();
        auto load = [&](int unit) {
            const char* plane = unit < each ? PLANE0 : unit < 2 * each ? PLANE1 : unit < 3 * each ? PLANE2 : PLANE3;
            const int p = tid >> 7, piece = tid & 127, strip = list[unit % each * 2 + p] & 0xFFFFFF;
            const unsigned to = slots_at + unit % SLOTS * SLOT + p * 2 * STRIP_BYTES;
            const size_t from = (size_t)strip * STRIP_BYTES + piece * 16;
            const char* keys = keys_of(plane, count, head) + from, *values = values_of(plane, count, head) + from;
            UNROLL for (int i = 0; i < 2; ++i) {
                copy16(to + place(piece >> 3, piece & 7) + i * STRIP_BYTES, keys + i * STRIP_BYTES);
                copy16(to + SLOT / 2 + piece * 16 + i * STRIP_BYTES, values + i * STRIP_BYTES);
            }
            if (piece < 2) copy16(scales_at + (unit % SLOTS * UNIT + p * 2 + piece) * 16, scales_of(plane, count, head) + strip + piece);
        };
        load(0);
        COMMIT_COPIES;
        // Which of the tile's rows and columns this lane's queries see: bits [h][n][row of strips] and
        // [q][e][column of pairs], for its keys 2 j + e + 8 n of a strip, the q-th of a pair.
        unsigned in_rows = 0, in_columns = 0;
        const int top[2] = {within(4 * by + r / 4 - WINDOW_ROWS / 2, H - seen_rows), within(4 * by + r / 4 + 2 - WINDOW_ROWS / 2, H - seen_rows)};
        const int left = within(4 * bx + r % 4 - WINDOW_COLUMNS / 2, W - seen_columns);
        UNROLL for (int i = 0; i < 4; ++i) {
            UNROLL for (int y = 0; y < STRIP_ROWS; ++y)
                if ((unsigned)(4 * (y0 + y) + 2 * (i & 1) + (j >> 1) - top[i >> 1]) < (unsigned)seen_rows) in_rows |= 1u << (8 * i + y);
            UNROLL for (int x = 0; x < STRIP_COLUMNS / 2; ++x)
                if ((unsigned)(4 * (x0 + 2 * x + (i >> 1)) + 2 * (j & 1) + (i & 1) - left) < (unsigned)seen_columns) in_columns |= 1u << (8 * i + x);
        }
        unsigned a[4][4];  // the queries
        int total[16][4];
        float q_scale[2], weight[2] = {0.f, 0.f}, highest[2] = {-1e6f, -1e6f};
        if (busy) {
            const size_t at = (size_t)head * count + by * ((W + 3) / 4) + bx;
            UNROLL for (int part = 0; part < 4; ++part) {
                const uint4 q = Q[(at * 4 + part) * 32 + lane];
                a[part][0] = q.x; a[part][1] = q.y; a[part][2] = q.z; a[part][3] = q.w;
            }
            UNROLL for (int h = 0; h < 2; ++h) q_scale[h] = Q_SCALE[at * 16 + r + 8 * h] * SOFTMAX_SCALE;
        }
        UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) total[n][i] = 0;

        // Half a unit: products with the 32 keys of two strips, softmax, products with their values.
        auto attend_half = [&](int unit, int half) {
            const int which = unit % each * 2 + half;
            if (!(some >> which & 1)) return;
            const bool all = whole >> which & 1;
            const unsigned slot = slots_at + unit % SLOTS * SLOT + half * 2 * STRIP_BYTES;
            int sum[4][4];  // [8 keys][row][2]: lane j of a row has 4 of 16 keys: 2 j, 2 j + 1, 8 + 2 j, 9 + 2 j
            UNROLL for (int q = 0; q < 2; ++q) UNROLL for (int part = 0; part < 4; ++part) {
                unsigned b[4];
                load_matrix(slot + (mine ^ part << 5) + q * STRIP_BYTES, b);
                multiply_signed(sum[2 * q], a[part], b, part ? nullptr : &start);
                multiply_signed(sum[2 * q + 1], a[part], b + 2, part ? nullptr : &start);
            }
            unsigned keep[2][2] = {{ALL_LANES, ALL_LANES}, {ALL_LANES, ALL_LANES}};  // the bytes of p that count
            if (!all) {
                const int where = list[which];
                const unsigned y = (in_rows >> (where >> 24 & 7) & 0x01010101) * 255, x = (in_columns >> (where >> 28) & 0x01010101) * 255;
                UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int q = 0; q < 2; ++q)
                    keep[h][q] = __byte_perm(y, y, h ? 0x3322 : 0x1100) & __byte_perm(x, x, q ? 0x3232 : 0x1010);
            }
            const float4 s[2] = {scales[unit % SLOTS * UNIT + half * 2], scales[unit % SLOTS * UNIT + half * 2 + 1]};
            float score[2][2][4], scale[2][2], high[2] = {-1e6f, -1e6f};
            UNROLL for (int h = 0; h < 2; ++h) {
                UNROLL for (int q = 0; q < 2; ++q) {
                    UNROLL for (int i = 0; i < 4; ++i) score[h][q][i] = __int_as_float(sum[2 * q + i / 2][2 * h + i % 2]) - MAGIC;
                    scale[h][q] = s[q].x * q_scale[h];
                    high[h] = fmaxf(high[h], fmaf(fmaxf(fmaxf(score[h][q][0], score[h][q][1]), fmaxf(score[h][q][2], score[h][q][3])), scale[h][q], s[q].y));
                }
                high[h] = over_lanes(high[h], 1, 4);
            }
            if (__any_sync(ALL_LANES, high[0] > highest[0] || high[1] > highest[1])) {
                UNROLL for (int h = 0; h < 2; ++h) {
                    if (!all) {  // of the keys that count
                        high[h] = -1e6f;
                        UNROLL for (int q = 0; q < 2; ++q) UNROLL for (int i = 0; i < 4; ++i)
                            if (keep[h][q] >> (8 * i) & 1) high[h] = fmaxf(high[h], fmaf(score[h][q][i], scale[h][q], s[q].y));
                        high[h] = over_lanes(high[h], 1, 4);
                    }
                    const float before = highest[h];
                    highest[h] = fmaxf(before, high[h]);
                    const float down = exp2_(before - highest[h]);
                    weight[h] *= down;
                    UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int e = 0; e < 2; ++e) total[n][2 * h + e] = __float2int_rn((float)total[n][2 * h + e] * down);
                }
            }
            unsigned p[2][2];
            UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int q = 0; q < 2; ++q) {
                const float offset = s[q].y - highest[h] + LOG2_254;
                unsigned v[4];
                UNROLL for (int i = 0; i < 4; ++i) v[i] = __float_as_uint(exp2_(fmaf(score[h][q][i], scale[h][q], offset)) + pattern[i]);
                p[h][q] = __byte_perm(__byte_perm(v[0], v[1], 0x0051), __byte_perm(v[2], v[3], 0x0051), 0x5410) & keep[h][q];
                weight[h] = fmaf((float)byte_sum(p[h][q], 0), s[q].z, weight[h]);
            }
            const unsigned w[4] = {p[0][0], p[1][0], p[0][1], p[1][1]};
            UNROLL for (int c = 0; c < 8; ++c) {  // 16 channels
                unsigned b[4];
                load_matrix(slot + mine_values + SLOT / 2 + c * 256, b);
                multiply_unsigned(total[2 * c], w, b, nullptr);
                multiply_unsigned(total[2 * c + 1], w, b + 2, nullptr);
            }
        };
        WAIT_FOR_COPIES;
        count_up(arrived, 0);
        for (int unit = 0; unit < units; ++unit) {
            const int next = unit + 1;
            wait_for(arrived, unit);
            if (next < units) { wait_for(done, next - SLOTS); load(next); }
            COMMIT_COPIES;
            if (busy) attend_half(unit, 0);
            WAIT_FOR_COPIES;
            count_up(arrived, next);
            if (busy) attend_half(unit, 1);
            count_up(done, unit);
        }
        if (busy) UNROLL for (int h = 0; h < 2; ++h) {
            const int y = 4 * by + r / 4 + 2 * h, x = 4 * bx + r % 4;
            const float all = sum_lanes(weight[h], 4);
            int most = 1;
            UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int e = 0; e < 2; ++e) most = max(most, abs(total[n][2 * h + e]));
            const float largest = over_lanes((float)most, 1, 4), inverse = 127.f / largest;
            // From channels 8 n + 2 j + e to 32 j ... 32 j + 31: every lane has 8 bytes for each of the 4.
            unsigned have[4][2], got[4][2];
            UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 2; ++i) {
                const int n = 4 * k + 2 * i;
                have[k][i] = bytes4(rounded((float)total[n][2 * h], inverse), rounded((float)total[n][2 * h + 1], inverse),
                                    rounded((float)total[n + 1][2 * h], inverse), rounded((float)total[n + 1][2 * h + 1], inverse));
            }
            auto pick = [&](const unsigned (&v)[4][2], int k, int i) { return k & 2 ? (k & 1 ? v[3][i] : v[2][i]) : (k & 1 ? v[1][i] : v[0][i]); };
            unsigned from[4][2];  // [distance]
            UNROLL for (int d = 0; d < 4; ++d) UNROLL for (int i = 0; i < 2; ++i) {
                const unsigned v = pick(have, j ^ d, i);
                from[d][i] = d ? __shfl_xor_sync(ALL_LANES, v, d) : v;
            }
            UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 2; ++i) got[k][i] = pick(from, j ^ k, i);
            if (x < W && y < H) {
                const size_t token = (size_t)y * W + x;
                UNROLL for (int i = 0; i < 2; ++i)
                    OUT[(token * HEADS + head) * (D / 16) + 2 * j + i] = make_uint4(
                        __byte_perm(got[0][i], got[1][i], 0x5410), __byte_perm(got[2][i], got[3][i], 0x5410),
                        __byte_perm(got[0][i], got[1][i], 0x7632), __byte_perm(got[2][i], got[3][i], 0x7632));
                if (j == 0) OUT_SCALE[token * HEADS + head] = largest / (127.f * all);
            }
        }
        __syncthreads();  // before the counters start again
    }
}
