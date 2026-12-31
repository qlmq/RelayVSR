// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of RelayVSR (see LICENSE).

// Products of INT8 rows with the INT8 weights of a linear layer.
//
// One block of WARPS warps stays on each processor, with the weights of a tile of the outputs in
// shared memory, and multiplies its part of the tokens, 16 (a strip) to a warp.
//   W [tiles][outputs][row_bytes]: 16-byte piece p of row r is at p ^ (r & 7), so that ldmatrix,
//   which reads 8 rows at once, finds them in different banks of the shared memory.
//   TABLE [tiles][3][j][outputs / 8 n][e]: scales, -MAGIC * scales and biases of the outputs.

// work(tile, strip) for this block's part of all tiles and strips.
template <class Work> INLINE void share(const char* W, const float* TABLE, int tiles, int count, char* shared, int outputs, int row_bytes, Work work) {
    const int tid = threadIdx.x, size = outputs * row_bytes;
    const long long total = (long long)tiles * count;
    const int first = blockIdx.x * total / gridDim.x, last = (blockIdx.x + 1) * total / gridDim.x;
    const unsigned to = shared_address(shared);
    int* taken = (int*)(shared + size + 3 * outputs * 4);
    for (int tile = first / count; tile * count < last; ++tile) {
        for (int at = tid * 16; at < size; at += WARPS * 32 * 16) copy16(to + at, W + (size_t)tile * size + at);
        if (tid < 3 * outputs) ((float*)(shared + size))[tid] = TABLE[tile * 3 * outputs + tid];
        const int from = max(first - tile * count, 0), until = min(last - tile * count, count);
        if (tid == 0) *taken = from;
        COMMIT_COPIES;
        WAIT_FOR_COPIES;
        __syncthreads();
        for (;;) {  // the warps do not run equally fast: each takes the next strip when it is done
            int strip = 0;
            if ((tid & 31) == 0) strip = atomicAdd(taken, 1);
            strip = __shfl_sync(ALL_LANES, strip, 0);
            if (strip >= until) break;
            work(tile, strip);
        }
        __syncthreads();
    }
}
INLINE unsigned weights_at(const char* shared, int row_bytes) {  // for load_matrix
    const int lane = threadIdx.x & 31, row = (lane & 7) + (lane >> 4) * 8;
    return shared_address(shared) + row * row_bytes + ((((lane >> 3) & 1) ^ (row & 7)) << 4);
}

// 128 outputs of INPUTS channels with one scale for each token (not applied yet). A [parts][32 lanes].
template <int INPUTS> INLINE void multiply_tile(int (&sum)[16][4], const uint4* __restrict__ A, unsigned weights) {
    const int lane = threadIdx.x & 31;
    const Start start = start_of_sums();
    uint4 next = A[lane];
    UNROLL for (int part = 0; part < INPUTS / 32; ++part) {
        const unsigned a[4] = {next.x, next.y, next.z, next.w};
        if (part + 1 < INPUTS / 32) next = A[(part + 1) * 32 + lane];
        UNROLL for (int q = 0; q < 8; ++q) {
            unsigned b[4];
            load_matrix((weights ^ (part % 4 << 5)) + part / 4 * 128 + q * 16 * INPUTS, b);
            multiply_signed(sum[2 * q], a, b, part ? nullptr : &start);
            multiply_signed(sum[2 * q + 1], a, b + 2, part ? nullptr : &start);
        }
    }
}

// OUTPUTS outputs of rows that have a scale for each 64 channels (a chunk) and token: chunk c is at
// a[c * chunk_step * 64], [2][32 lanes], and its scales at a_scale[c * chunk_step * 16], [16 tokens].
// MAGIC * bias is still in total.
template <int CHUNKS, int OUTPUTS> INLINE void sum_chunks(float (&total)[OUTPUTS / 8][4], float (&bias)[2], const uint4* a, const float* a_scale,
                                                          size_t chunk_step, unsigned weights, int row_bytes) {
    const Start start = start_of_sums();
    float next_scale[2] = {a_scale[0], a_scale[8]};
    uint4 next[2] = {a[0], a[32]};
    bias[0] = bias[1] = 0.f;
    UNROLL for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const uint4 now[2] = {next[0], next[1]};
        const float scale[2] = {next_scale[0], next_scale[1]};
        if (chunk + 1 < CHUNKS) UNROLL for (int p = 0; p < 2; ++p) {
            next[p] = a[(chunk + 1) * chunk_step * 64 + p * 32];
            next_scale[p] = a_scale[(chunk + 1) * chunk_step * 16 + p * 8];
        }
        UNROLL for (int h = 0; h < 2; ++h) bias[h] += scale[h];
        UNROLL for (int q = 0; q < OUTPUTS / 16; ++q) {
            int sum[2][4];
            UNROLL for (int p = 0; p < 2; ++p) {
                const unsigned four[4] = {now[p].x, now[p].y, now[p].z, now[p].w};
                unsigned b[4];
                load_matrix((weights ^ ((chunk * 2 + p) % 4 << 5)) + (chunk * 2 + p) / 4 * 128 + q * 16 * row_bytes, b);
                multiply_signed(sum[0], four, b, p ? nullptr : &start);
                multiply_signed(sum[1], four, b + 2, p ? nullptr : &start);
            }
            UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int i = 0; i < 4; ++i)
                total[2 * q + n][i] = chunk ? fmaf(__int_as_float(sum[n][i]), scale[i / 2], total[2 * q + n][i]) : __int_as_float(sum[n][i]) * scale[i / 2];
        }
    }
}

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
