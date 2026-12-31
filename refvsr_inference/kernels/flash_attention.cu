// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Flash's local attention (layouts: flash.cu): the queries of a tile of 8 x 16 tokens see the same keys,
// 24 x 32 of each keyframe and 16 x 24 of each video frame (those within HALF_WINDOW columns).
#define SLOTS 4
#define SLOT (2 * 8 * STRIP_BYTES)  // the keys and the values of 8 strips
#define MOST_UNITS 18

// PLANES 0, 1: the keyframes, 2: the current frame, 3: the previous one; the last ones may be null.
// ITEMS: what to do, the most work first: a tile, the first of its heads << 16 and how many << 20; the
// heads share their keys. Q and OUT: [HQ][count][2][32 lanes] with a scale for each token.
//
// One block of 16 warps stays on each processor and takes one item after another; NEXT counts them (0
// before and after). A warp has 16 queries (4 x 4 tokens) of one head. The keys and values arrive in
// units of 8 strips, the next ones while the warps work on these; the warps do not wait at barriers,
// but for how many of them have copied or finished a unit. Shared memory works in the order of the
// instructions, so these counters need no fences, which would wait for all copies under way.
extern "C" __global__ PER_PROCESSOR void attend(
       const uint4* __restrict__ Q, const float* __restrict__ Q_SCALE, const uint2* __restrict__ Q_BEFORE, const float* __restrict__ Q_EXTRA,
       const char* __restrict__ PLANE0, const char* __restrict__ PLANE1, const char* __restrict__ PLANE2, const char* __restrict__ PLANE3,
       uint4* __restrict__ OUT, float* __restrict__ OUT_SCALE, const int* __restrict__ ITEMS, int items, int* NEXT, int H, int W, int shift) {
    extern __shared__ __align__(128) char shared[];
    float* value_scales = (float*)(shared + SLOTS * SLOT);  // [plane][D]
    float* value_ratios = value_scales + 4 * D;             // of the plane before to this one
    unsigned* a_before = (unsigned*)(value_ratios + 4 * D); // [thread][2]: the first channels for plane 3
    float* extras = (float*)(a_before + WARPS * 64);        // [warp][16 queries]
    float* key_scales = extras + WARPS * 16;                // [units][8]
    int* list = (int*)(key_scales + MOST_UNITS * 8);            // [units][8]
    int* item_ = list + MOST_UNITS * 8, *arrived = item_ + 1, *done = arrived + SLOTS;
    const unsigned shared_at = shared_address(shared);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3, r8 = lane >> 2;
    // For load_matrix: 16 keys with 32 bytes of their channels, and 16 channels with the 32 keys of two strips.
    // The values stay in lines of 128 bytes, as in the plane: scattered over the rows they arrive 2 times slower.
    const unsigned mine = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1), mine_values = (lane >> 3 & 1) * STRIP_BYTES + ((lane & 7) + (lane >> 4) * 8) * 16;
    const int rows = (H + 3) / 4, columns = (W + 3) / 4, count = rows * columns, tile_columns = (columns + 2 * shift + 3) / 4;
    auto plane_at = [&](int plane) { return plane == 0 ? PLANE0 : plane == 1 ? PLANE1 : plane == 2 ? PLANE2 : PLANE3; };
    auto count_up = [&](int* counters, int unit) { KEEP_ORDER; if (lane == 0) atomicAdd(counters + unit % SLOTS, 1); };
    auto wait_for = [&](const int* counters, int unit) {
        if (unit >= 0) while (((const volatile int*)counters)[unit % SLOTS] < WARPS * (unit / SLOTS + 1)) {}
        KEEP_ORDER;
    };
    const Start start = start_of_sums();
    for (;;) {
        if (tid == 0) {
            *item_ = atomicAdd(NEXT, 1);
            for (int i = 0; i < 2 * SLOTS; ++i) arrived[i] = 0;
        }
        __syncthreads();
        const int item = *item_;
        if (item >= items) {
            if (tid == 0 && item == items + (int)gridDim.x - 1) *NEXT = 0;  // the last one: for the next launch
            break;
        }
        const int what = ITEMS[item], tile = what & 0xFFFF, first_head = what >> 16 & 15, group = first_head / (HQ / HK);
        // In blocks of 4 x 4 tokens: the tile (2 x 4), and the keys around it that are in the frame.
        const int top = 2 * (tile / tile_columns) - shift, left = 4 * (tile % tile_columns) - 2 * shift;
        const int cy0 = max(top - 2, 0), cy1 = min(top + 4, rows), cx0 = max(left - 2, 0), cx1 = min(left + 6, columns);
        const int vy0 = max(top - 1, 0), vy1 = min(top + 3, rows), vx0 = max(left - 1, 0), vx1 = min(left + 5, columns);
        const int nc = (cy1 - cy0) * (cx1 - cx0), nv = (vy1 - vy0) * (vx1 - vx0), uc = (nc + 7) / 8, uv = (nv + 7) / 8;
        const int still = (PLANE1 ? 2 : 1) * uc, units = still + (PLANE3 ? 2 : PLANE2 ? 1 : 0) * uv;
        auto plane_of = [&](int unit) { return unit < still ? (unit >= uc) : 2 + (unit >= still + uv); };
        auto blocks_of = [&](int unit) {
            return unit + 1 == uc || unit + 1 == still ? nc - (uc - 1) * 8 : unit + 1 == still + uv || unit + 1 == units ? nv - (uv - 1) * 8 : 8;
        };
        // What the units are: a block, and above it its column.
        if (tid < units * 8) {
            const int unit = tid >> 3, plane = plane_of(unit);
            const bool video = plane >= 2;
            const int x0 = video ? vx0 : cx0, width = video ? vx1 - vx0 : cx1 - cx0;
            const int at = (unit - (video ? still : 0)) % (video ? uv : uc) * 8 + (tid & 7);
            const int x = x0 + at % width, block = ((video ? vy0 : cy0) + at / width) * columns + x;
            const bool there = at < (video ? nv : nc);
            list[tid] = there ? x << 20 | block : -1;
            key_scales[tid] = there ? key_scales_of(plane_at(plane), count, group)[block] : 0.f;
        }
        auto load = [&](int unit) {
            const int piece = tid & 63, e = tid >> 6, block = list[unit * 8 + e];
            if (block < 0) return;
            const char* plane = plane_at(plane_of(unit));
            const size_t from = (size_t)(block & 0xFFFFF) * STRIP_BYTES + piece * 16;
            const unsigned to = shared_at + unit % SLOTS * SLOT;
            copy16(to + place((e & 3) * 16 + (piece >> 2), (e >> 2) * 4 + (piece & 3)), keys_of(plane, count, group) + from);
            copy16(to + SLOT / 2 + e * STRIP_BYTES + piece * 16, values_of(plane, count, group) + from);
        };
        // 4 x 4 queries of one head to a warp: those of the tile that are in the frame, for each head.
        const int qy0 = max(top, 0), qx0 = max(left, 0), q_columns = min(left + 4, columns) - qx0, each = (min(top + 2, rows) - qy0) * q_columns;
        const int head = warp < each * (what >> 20) ? first_head + warp / each : -1, by = qy0 + warp % each / q_columns, bx = qx0 + warp % each % q_columns;
        __syncthreads();
        load(0);
        if (units > 1) load(1);
        COMMIT_COPIES;
        if (tid < (PLANE3 ? 4 : PLANE2 ? 3 : PLANE1 ? 2 : 1) * D) {
            const int plane = tid >> 6;
            const float scale = value_scales_of(plane_at(plane), count, group)[tid & 63];
            value_scales[tid] = scale;
            if (plane) value_ratios[tid] = value_scales_of(plane_at(plane - 1), count, group)[tid & 63] / scale;
        }
        // The queries stay in registers, and so do their weighted sums so far, relative to 2^base and to
        // the scales of the current plane's values. MAGIC * bias is still in the sums.
        unsigned a[2][4];
        float q_scale[2], total[8][4], weight[2] = {0.f, 0.f}, base[2] = {0.f, 0.f}, bias[2] = {0.f, 0.f};
        if (head >= 0) {
            const size_t at = (size_t)head * count + by * columns + bx;
            UNROLL for (int part = 0; part < 2; ++part) {
                const uint4 q = Q[(at * 2 + part) * 32 + lane];
                a[part][0] = q.x; a[part][1] = q.y; a[part][2] = q.z; a[part][3] = q.w;
            }
            UNROLL for (int h = 0; h < 2; ++h) {
                q_scale[h] = Q_SCALE[at * 16 + r8 + 8 * h] * SOFTMAX_SCALE;
                if (PLANE3 && j == 0) extras[warp * 16 + r8 + 8 * h] = Q_EXTRA[at * 16 + r8 + 8 * h];
            }
            if (PLANE3) ((uint2*)a_before)[tid] = Q_BEFORE[at * 32 + lane];
        }
        UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int i = 0; i < 4; ++i) total[n][i] = 0.f;
        auto rescale = [&](const float* by) {
            UNROLL for (int n = 0; n < 8; ++n) {
                const float2 s = *(const float2*)(by + j * 2 + n * 8);
                UNROLL for (int h = 0; h < 2; ++h) {
                    total[n][2 * h] = fmaf(-MAGIC, bias[h], total[n][2 * h]) * s.x;
                    total[n][2 * h + 1] = fmaf(-MAGIC, bias[h], total[n][2 * h + 1]) * s.y;
                }
            }
            bias[0] = bias[1] = 0.f;
        };

        // Half a unit: products with 64 keys, softmax, products with the values.
        auto attend_half = [&](int unit, int half, int plane, int blocks, bool video) {
            const unsigned at = shared_at + unit % SLOTS * SLOT, slot = at + mine;
            int sum[8][4];  // [4 keys][row][2]: lane j of a row has 4 of 16 keys: 2 j, 2 j + 1, 8 + 2 j, 9 + 2 j
            UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int part = 0; part < 2; ++part) {
                unsigned b[4];
                load_matrix((slot + q * 2048) ^ ((half * 4 + part * 2) << 4), b);
                multiply_signed(sum[2 * q], a[part], b, part ? nullptr : &start);
                multiply_signed(sum[2 * q + 1], a[part], b + 2, part ? nullptr : &start);
            }
            float scale[2][4], top[2] = {-1e6f, -1e6f};
            UNROLL for (int q = 0; q < 4; ++q) {
                if (PARTIAL || video) {  // keys that a query may not see: outside the trained window or the frame
                    const int block = list[unit * 8 + half * 4 + q], kx = (block >> 20) * 4 + 2 * (j & 1);
                    UNROLL for (int e = 0; e < 2; ++e) {
                        const bool seen = !video || (unsigned)(kx + e - (bx * 4 + (r8 & 3)) + HALF_WINDOW) < 2 * HALF_WINDOW;
#if PARTIAL
                        const int ky = (block & 0xFFFFF) / columns * 4 + (j >> 1);
                        const bool ok[2] = {seen && kx + e < W && ky < H, seen && kx + e < W && ky + 2 < H};
#else
                        const bool ok[2] = {seen, seen};
#endif
                        UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int h = 0; h < 2; ++h)
                            sum[2 * q + n][2 * h + e] = ok[n] ? sum[2 * q + n][2 * h + e] : NEVER;
                    }
                }
                const float key_scale = key_scales[unit * 8 + half * 4 + q];
                UNROLL for (int h = 0; h < 2; ++h) {
                    float high = 0.f;
                    UNROLL for (int i = 0; i < 4; ++i) high = fmaxf(high, __int_as_float(sum[2 * q + i / 2][2 * h + i % 2]));
                    scale[h][q] = key_scale * q_scale[h];
                    if (q < blocks) top[h] = fmaxf(top[h], (high - MAGIC) * scale[h][q]);
                }
            }
            float beta[2];
            unsigned p[2][4], sums[2] = {0, 0};  // 255 * 2^(score - top)
            UNROLL for (int h = 0; h < 2; ++h) {
                top[h] = over_lanes(top[h], 1, 4);
                const float total_top = plane == 3 ? top[h] + extras[warp * 16 + r8 + 8 * h] : top[h];
                if (unit == 0 && half == 0) base[h] = total_top;
                if (total_top - base[h] > 60.f) {  // before the sums overflow
                    const float down = exp2_(base[h] - total_top);
                    weight[h] *= down;
                    bias[h] *= down;
                    UNROLL for (int n = 0; n < 8; ++n) { total[n][2 * h] *= down; total[n][2 * h + 1] *= down; }
                    base[h] = total_top;
                }
                beta[h] = exp2_(total_top - base[h]);
                UNROLL for (int c = 0; c < 4; ++c) {
                    const float offset = fmaf(-MAGIC, scale[h][c], LOG2_255 - top[h]);
                    unsigned q[4];
                    UNROLL for (int i = 0; i < 4; ++i) q[i] = to_byte(exp2_(fmaf(__int_as_float(sum[2 * c + i / 2][2 * h + i % 2]), scale[h][c], offset)));
                    p[h][c] = c < blocks ? bytes4(q[0], q[1], q[2], q[3]) : 0;
                    sums[h] = byte_sum(p[h][c], sums[h]);
                }
            }
            int products[8][4];
            UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int part = 0; part < 2; ++part) {  // 16 channels, 32 keys
                unsigned b[4];
                const unsigned w[4] = {p[0][2 * part], p[1][2 * part], p[0][2 * part + 1], p[1][2 * part + 1]};
                load_matrix(at + SLOT / 2 + (half * 2 + part) * 2 * STRIP_BYTES + q * 256 + mine_values, b);
                multiply_unsigned(products[2 * q], w, b, part ? nullptr : &start);
                multiply_unsigned(products[2 * q + 1], w, b + 2, part ? nullptr : &start);
            }
            UNROLL for (int h = 0; h < 2; ++h) {
                weight[h] = fmaf(beta[h], (float)sums[h], weight[h]);
                bias[h] += beta[h];
                UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int i = 0; i < 2; ++i)
                    total[n][2 * h + i] = fmaf(__int_as_float(products[n][2 * h + i]), beta[h], total[n][2 * h + i]);
            }
        };
        WAIT_FOR_COPIES;
        count_up(arrived, 0);
        count_up(arrived, 1);
        for (int unit = 0; unit < units; ++unit) {
            const int plane = plane_of(unit), blocks = blocks_of(unit), next = unit + 2;
            wait_for(arrived, unit);
            if (next < units) { wait_for(done, next - SLOTS); load(next); }
            COMMIT_COPIES;
            if (head >= 0) {
                if (unit && plane != plane_of(unit - 1)) {
                    rescale(value_ratios + plane * D);
                    if (plane == 3) { a[0][0] = a_before[tid * 2]; a[0][1] = a_before[tid * 2 + 1]; }
                }
                if (plane >= 2) attend_half(unit, 0, plane, blocks, true); else attend_half(unit, 0, plane, blocks, false);
            }
            WAIT_FOR_COPIES;
            count_up(arrived, next);
            if (head >= 0 && blocks > 4) {
                if (plane >= 2) attend_half(unit, 1, plane, blocks - 4, true); else attend_half(unit, 1, plane, blocks - 4, false);
            }
            count_up(done, unit);
        }
        if (head >= 0) {
            rescale(value_scales + (PLANE3 ? 3 : PLANE2 ? 2 : PLANE1 ? 1 : 0) * D);
            const size_t at = (size_t)head * count + by * columns + bx;
            float inverse[2];
            UNROLL for (int h = 0; h < 2; ++h) {
                const float all = sum_lanes(weight[h], 4);
                float largest = 1e-20f;
                UNROLL for (int n = 0; n < 8; ++n) largest = fmaxf(largest, fmaxf(fabsf(total[n][2 * h]), fabsf(total[n][2 * h + 1])));
                largest = over_lanes(largest, 1, 4);
                inverse[h] = 127.f / largest;
                if (j == 0) OUT_SCALE[at * 16 + r8 + 8 * h] = largest / (127.f * all);
            }
            store_rows(OUT + at * 64 + lane, total, 0, inverse);
        }
        __syncthreads();  // before the counters start again
    }
}
