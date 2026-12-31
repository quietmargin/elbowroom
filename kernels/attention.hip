// Attention: queries and keys, the indexer that picks cells, scores and sums.
#pragma once
#include "common.hip"

// The position of pair `pair` of a row: with a table, its three positions (in time, by row, by column) go to the
// pairs in turn; without one, `pos`. Text has the same number three times.
__device__ inline float elb_pair_pos(const int * pos3, int pos, int pair) {
    return (float) (pos3 ? pos3[pair % 3] : pos);
}

// Per head: RMS norm times gain, then the rotary position of the token.
// Head h is read at x + h * stride and written at out + h * d. Value i of the first rope_dims / 2 pairs
// rotates with value i + rope_dims / 2 by pos * rope_step^i. One block of d threads per head, d <= 256.
// pos3, if not null, is [tokens][3]: the positions of each token, see elb_pair_pos; pos is not read then.
extern "C" __global__ void elb_norm_rope(const float * __restrict__ x, int stride, const float * __restrict__ gain, int d, float eps,
                                         int pos, int rope_dims, float rope_step, float * __restrict__ out, int heads, int tok_stride,
                                         const int * __restrict__ pos3) {
    // one block per (token, head): head h of token t is at x + t * tok_stride + h * stride, its position is pos + t
    __shared__ float part[32];
    __shared__ float sh[256];
    const int i = threadIdx.x;
    const int tok = blockIdx.x / heads;
    pos += tok;
    const float v = x[(size_t) tok * tok_stride + (size_t) (blockIdx.x % heads) * stride + i];
    const float mean = block_sum(v * v, part) / (float) d;
    sh[i] = v * (1.0f / sqrtf(mean + eps)) * gain[i];
    __syncthreads();
    const int half = rope_dims / 2;
    float r = sh[i];
    if (i < rope_dims) {
        const int pair = i < half ? i : i - half;
        float theta = elb_pair_pos(pos3 ? pos3 + (size_t) tok * 3 : nullptr, pos, pair);
        for (int j = 0; j < pair; ++j) {
            theta *= rope_step;
        }
        const float c = cosf(theta), s = sinf(theta);
        r = i < half ? sh[i] * c - sh[i + half] * s : sh[i - half] * s + sh[i] * c;
    }
    out[(size_t) blockIdx.x * d + i] = r;
}

// dst[offset + i] = src[i] as f16: one row of a cache
extern "C" __global__ void elb_store_f16(const float * __restrict__ src, int n, uint16_t * __restrict__ dst, size_t offset) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        st_f16(dst + offset + i, src[i]);
    }
}

// elb_store_f16 for three rows of caches in one launch: dst_j[off_j + i] = src_j[i] for i < n_j
extern "C" __global__ void elb_store3_f16(const float * __restrict__ s0, int n0, uint16_t * __restrict__ d0, size_t off0,
                                          const float * __restrict__ s1, int n1, uint16_t * __restrict__ d1, size_t off1,
                                          const float * __restrict__ s2, int n2, uint16_t * __restrict__ d2, size_t off2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0) {
        st_f16(d0 + off0 + i, s0[i]);
    } else if (i < n0 + n1) {
        st_f16(d1 + off1 + i - n0, s1[i - n0]);
    } else if (i < n0 + n1 + n2) {
        st_f16(d2 + off2 + i - n0 - n1, s2[i - n0 - n1]);
    }
}

// out = mean of n_rows consecutive f16 rows of d values, the first at rows + first
extern "C" __global__ void elb_mean_f16(const uint16_t * __restrict__ rows, size_t first, int n_rows, int d, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) {
        return;
    }
    float acc = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        acc += ld_f16(rows + first + (size_t) r * d + i);
    }
    out[i] = acc * (1.0f / (float) n_rows);
}

// Indexer: scores[b] = weight * sum over the heads of max(0, q[h] . pooled[b]).
// One wave per block key; the block size must be 1024; heads <= 8.
extern "C" __global__ void elb_idx_score(const float * __restrict__ q, const uint16_t * __restrict__ pooled, int n_pools, int heads, int d,
                                         float weight, float * __restrict__ scores) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 32 + (threadIdx.x >> 5);
    if (b >= n_pools) {
        return;
    }
    const uint16_t * key = pooled + (size_t) b * d;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = lane; i < d; i += 32) {
        const float kv = ld_f16(key + i);
        for (int h = 0; h < heads; ++h) {
            acc[h] += q[(size_t) h * d + i] * kv;
        }
    }
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        score += fmaxf(wave_sum(acc[h]), 0.0f) * weight;
    }
    if (lane == 0) {
        scores[b] = score;
    }
}

// A score as an integer that orders the same way.
__device__ inline uint32_t elb_score_key(float v) {
    // -0 and +0 are equal as scores
    v = v == 0.0f ? 0.0f : v;
    uint32_t u;
    memcpy(&u, &v, 4);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

// The sum of a[0..tid) over the threads of a block; b is scratch. The block size must be a power of 2.
__device__ inline int elb_before(int * a, int * b) {
    const int tid = threadIdx.x;
    int * from = a;
    int * to = b;
    for (int step = 1; step < (int) blockDim.x; step <<= 1) {
        __syncthreads();
        to[tid] = from[tid] + (tid >= step ? from[tid - step] : 0);
        int * t = from;
        from = to;
        to = t;
    }
    __syncthreads();
    return tid > 0 ? from[tid - 1] : 0;
}

// The cells a token at `pos` reads, ascending: the `ratio` cells of each of the `n_keep` best blocks of n_pools
// by score, then the cells after the last complete block. Equal scores go to the earlier block.
// One block; its size must be a power of 2 from 256 to 1024; n_keep <= n_pools; ratio <= 256.
// The score of rank n_keep is found one byte of its key at a time, with a count of the scores per byte value.
extern "C" __global__ void elb_idx_pick(const float * __restrict__ scores, int n_pools, int n_keep, int ratio, int pos, int * __restrict__ cells) {
    __shared__ int hist[256];
    __shared__ int cnt[1024];
    __shared__ int tmp[1024];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rank;
    const int tid = threadIdx.x;
    // each thread has a run of blocks, in order
    const int len = (n_pools + (int) blockDim.x - 1) / (int) blockDim.x;
    const int begin = min(tid * len, n_pools);
    const int end = min(begin + len, n_pools);
    if (tid == 0) {
        s_prefix = 0;
        s_rank = n_keep;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t above = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int j = begin; j < end; ++j) {
            const uint32_t key = elb_score_key(scores[j]);
            if ((key & above) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        // thread t has byte value 255 - t: the scores with a larger byte are counted before it
        const int mine = tid < 256 ? hist[255 - tid] : 0;
        const int rank = s_rank;
        cnt[tid] = mine;
        const int larger = elb_before(cnt, tmp);
        __syncthreads();
        if (larger < rank && rank <= larger + mine) {
            s_rank = rank - larger;
            s_prefix = prefix | ((uint32_t) (255 - tid) << shift);
        }
        __syncthreads();
    }
    // blocks above the limit are kept, and the first `n_ties` of those at the limit
    const uint32_t limit = s_prefix;
    const int n_ties = s_rank;
    int n = 0;
    for (int j = begin; j < end; ++j) {
        n += elb_score_key(scores[j]) == limit;
    }
    cnt[tid] = n;
    const int ties_before = elb_before(cnt, tmp);
    __syncthreads();
    n = 0;
    int tie = ties_before;
    for (int j = begin; j < end; ++j) {
        const uint32_t key = elb_score_key(scores[j]);
        n += key > limit || (key == limit && tie++ < n_ties);
    }
    cnt[tid] = n;
    int at = elb_before(cnt, tmp) * ratio;
    tie = ties_before;
    for (int j = begin; j < end; ++j) {
        const uint32_t key = elb_score_key(scores[j]);
        if (key > limit || (key == limit && tie++ < n_ties)) {
            for (int r = 0; r < ratio; ++r) {
                cells[at++] = j * ratio + r;
            }
        }
    }
    if (tid <= pos - n_pools * ratio) {
        cells[n_keep * ratio + tid] = n_pools * ratio + tid;
    }
}

// The cell count of token `tok` of a step; a kernel takes one count per token.
__device__ inline int elb_tok_cells(int tok, int nc0, int nc1, int nc2, int nc3) {
    return tok == 0 ? nc0 : tok == 1 ? nc1 : tok == 2 ? nc2 : nc3;
}

// Attention scores: s[h * n_cells + c] = scale * q[h] . K[cells[c], kv head of h].
// K holds per cell n_head_kv rows of d f16 values. One wave per (token, kv head, cell): a key value is loaded
// once for the heads that share it, at most 8. The block size must be 1024.
extern "C" __global__ void elb_attn_scores(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells, int cells_stride,
                                           int nc0, int nc1, int nc2, int nc3, int n_head, int n_head_kv, int d, float scale, float * __restrict__ s,
                                           int per_tok, int s_stride) {
    // per_tok blocks per token; token t reads the list at cells + t * cells_stride, q at t * n_head * d, s at t * s_stride
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    const int n_cells = elb_tok_cells(tok, nc0, nc1, nc2, nc3);
    const unsigned w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int kv = (int) (w / (unsigned) n_cells), c = (int) (w - (unsigned) kv * n_cells);
    if (kv >= n_head_kv) {
        return;
    }
    const int per_kv = n_head / n_head_kv;
    const uint16_t * key = K + ((size_t) cells[(size_t) tok * cells_stride + c] * n_head_kv + kv) * d;
    q += ((size_t) tok * n_head + (size_t) kv * per_kv) * d;
    s += (size_t) tok * s_stride + (size_t) kv * per_kv * n_cells + c;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = lane; i < d; i += 32) {
        const float k = ld_f16(key + i);
        for (int j = 0; j < per_kv; ++j) {
            acc[j] += q[(size_t) j * d + i] * k;
        }
    }
    for (int j = 0; j < per_kv; ++j) {
        const float sum = wave_sum(acc[j]);
        if (lane == 0) {
            s[(size_t) j * n_cells] = sum * scale;
        }
    }
}

// Softmax over the cells of each head, in place. One block of 256 threads per (token, head).
extern "C" __global__ void elb_attn_softmax(float * __restrict__ s, int nc0, int nc1, int nc2, int nc3, int n_head, int s_stride) {
    __shared__ float part[32];
    const int tok = blockIdx.x / n_head;
    const int n_cells = elb_tok_cells(tok, nc0, nc1, nc2, nc3);
    float * row = s + (size_t) tok * s_stride + (size_t) (blockIdx.x % n_head) * n_cells;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        m = fmaxf(m, row[c]);
    }
    m = block_max(m, part);
    float sum = 0.0f;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        row[c] = expf(row[c] - m);
        sum += row[c];
    }
    sum = block_sum(sum, part);
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        row[c] /= sum;
    }
}

// out[h][i] = sum over the cells of p[h, c] * V[cells[c], kv head of h][i]. One wave per (token, kv head, i):
// lane l sums the cells l, l + 32, ..., then the lanes are summed; a value is loaded once for the heads that
// share it, at most 8. The block size must be 1024.
extern "C" __global__ void elb_attn_mix(const float * __restrict__ p, const uint16_t * __restrict__ V, const int * __restrict__ cells, int cells_stride,
                                        int nc0, int nc1, int nc2, int nc3, int n_head, int n_head_kv, int d, float * __restrict__ out, int p_stride,
                                        int per_tok) {
    // per_tok blocks per token, tokens as in elb_attn_scores; out is [tokens][n_head][d]
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    const int n_cells = elb_tok_cells(tok, nc0, nc1, nc2, nc3);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int kv = w / d, i = w % d;
    if (kv >= n_head_kv) {
        return;
    }
    const int per_kv = n_head / n_head_kv;
    cells += (size_t) tok * cells_stride;
    p += (size_t) tok * p_stride + (size_t) kv * per_kv * n_cells;
    V += (size_t) kv * d + i;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane; c < n_cells; c += 32) {
        const float v = ld_f16(V + (size_t) cells[c] * n_head_kv * d);
        for (int j = 0; j < per_kv; ++j) {
            acc[j] += p[(size_t) j * n_cells + c] * v;
        }
    }
    out += ((size_t) tok * n_head + (size_t) kv * per_kv) * d + i;
    for (int j = 0; j < per_kv; ++j) {
        const float sum = wave_sum(acc[j]);
        if (lane == 0) {
            out[(size_t) j * d] = sum;
        }
    }
}

// out = pregate * sigmoid(gate); q_full holds per head d query values, then the d gate values
extern "C" __global__ void elb_attn_gate(const float * __restrict__ pregate, const float * __restrict__ q_full, int d, int n, float * __restrict__ out,
                                         int8_t * __restrict__ q, float * __restrict__ dq) {
    // n is a multiple of 32; the output is written as floats and as elb_quant_q8_0 writes it
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float v = pregate[i] * sigmoidf(q_full[(size_t) (i / d) * 2 * d + d + i % d]);
    out[i] = v;
    const float amax = wave_max(fabsf(v));
    q[i] = (int8_t) __builtin_rintf(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
    if ((threadIdx.x & 31) == 0) {
        dq[i >> 5] = (float) (_Float16) (amax / 127.0f);
    }
}

// ---- attention for a wide step: one launch takes any count of tokens; token `tok` is at position pos0 + tok

// The cells token `tok` at `pos` reads. While all complete blocks fit under the limit: cells 0..=pos, the list
// at offset 0 of the cell lists. Past it: the list elb_idx_pick_w made for it, at row 1 + tok.
__device__ inline int elb_wide_cells(int pos, int ratio, int keep, int tok, int stride, size_t * off) {
    const int n_pools = (pos + 1) / ratio;
    if (n_pools <= keep) {
        *off = 0;
        return pos + 1;
    }
    *off = (size_t) (1 + tok) * stride;
    return keep * ratio + (pos + 1 - n_pools * ratio);
}

// The pooled keys of the blocks b0 .. b0 + grid: elb_mean_f16 of the block's `ratio` rows, elb_norm_rope at the
// block's first position, elb_store_f16. One block of d threads per pooled key, d <= 256.
// pos3, if not null, is [cells][3]: the positions of every cell, see elb_pair_pos.
extern "C" __global__ void elb_pool_w(const uint16_t * __restrict__ rows, int b0, int ratio, int d, const float * __restrict__ gain, float eps,
                                      int rope_dims, float rope_step, uint16_t * __restrict__ pooled, const int * __restrict__ pos3) {
    __shared__ float part[32];
    __shared__ float sh[256];
    const int i = threadIdx.x;
    const int b = b0 + blockIdx.x;
    const int pos = b * ratio;
    float acc = 0.0f;
    for (int r = 0; r < ratio; ++r) {
        acc += ld_f16(rows + ((size_t) pos + r) * d + i);
    }
    const float v = acc * (1.0f / (float) ratio);
    const float mean = block_sum(v * v, part) / (float) d;
    sh[i] = v * (1.0f / sqrtf(mean + eps)) * gain[i];
    __syncthreads();
    const int half = rope_dims / 2;
    float r = sh[i];
    if (i < rope_dims) {
        const int pair = i < half ? i : i - half;
        float theta = elb_pair_pos(pos3 ? pos3 + (size_t) pos * 3 : nullptr, pos, pair);
        for (int j = 0; j < pair; ++j) {
            theta *= rope_step;
        }
        const float c = cosf(theta), s = sinf(theta);
        r = i < half ? sh[i] * c - sh[i + half] * s : sh[i - half] * s + sh[i] * c;
    }
    st_f16(pooled + (size_t) b * d + i, r);
}

// elb_idx_score for the tokens past the limit: per_tok blocks per token, q is [tokens][heads][d], the scores of
// token tok go to scores + tok * s_stride.
extern "C" __global__ void elb_idx_score_w(const float * __restrict__ q, const uint16_t * __restrict__ pooled, int pos0, int ratio, int keep, int heads,
                                           int d, float weight, float * __restrict__ scores, int per_tok, int s_stride) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    const int n_pools = (pos0 + tok + 1) / ratio;
    const int b = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    if (n_pools <= keep || b >= n_pools) {
        return;
    }
    q += (size_t) tok * heads * d;
    const uint16_t * key = pooled + (size_t) b * d;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = lane; i < d; i += 32) {
        const float kv = ld_f16(key + i);
        for (int h = 0; h < heads; ++h) {
            acc[h] += q[(size_t) h * d + i] * kv;
        }
    }
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        score += fmaxf(wave_sum(acc[h]), 0.0f) * weight;
    }
    if (lane == 0) {
        scores[(size_t) tok * s_stride + b] = score;
    }
}

// elb_idx_pick for the tokens past the limit, one block per token: token tok0 + blockIdx of the step is at
// pos0 + blockIdx, its scores are at s + blockIdx * s_stride, its list goes to row 1 + tok0 + blockIdx of `lists`.
extern "C" __global__ void elb_idx_pick_w(const float * __restrict__ s, int s_stride, int pos0, int ratio, int n_keep, int * __restrict__ lists,
                                          int cells_stride, int tok0) {
    const int pos = pos0 + (int) blockIdx.x;
    const int n_pools = (pos + 1) / ratio;
    if (n_pools <= n_keep) {
        return;
    }
    const float * scores = s + (size_t) blockIdx.x * s_stride;
    int * cells = lists + (size_t) (1 + tok0 + blockIdx.x) * cells_stride;
    __shared__ int hist[256];
    __shared__ int cnt[1024];
    __shared__ int tmp[1024];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rank;
    const int tid = threadIdx.x;
    // each thread has a run of blocks, in order
    const int len = (n_pools + (int) blockDim.x - 1) / (int) blockDim.x;
    const int begin = min(tid * len, n_pools);
    const int end = min(begin + len, n_pools);
    if (tid == 0) {
        s_prefix = 0;
        s_rank = n_keep;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t above = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int j = begin; j < end; ++j) {
            const uint32_t key = elb_score_key(scores[j]);
            if ((key & above) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        // thread t has byte value 255 - t: the scores with a larger byte are counted before it
        const int mine = tid < 256 ? hist[255 - tid] : 0;
        const int rank = s_rank;
        cnt[tid] = mine;
        const int larger = elb_before(cnt, tmp);
        __syncthreads();
        if (larger < rank && rank <= larger + mine) {
            s_rank = rank - larger;
            s_prefix = prefix | ((uint32_t) (255 - tid) << shift);
        }
        __syncthreads();
    }
    // blocks above the limit are kept, and the first `n_ties` of those at the limit
    const uint32_t limit = s_prefix;
    const int n_ties = s_rank;
    int n = 0;
    for (int j = begin; j < end; ++j) {
        n += elb_score_key(scores[j]) == limit;
    }
    cnt[tid] = n;
    const int ties_before = elb_before(cnt, tmp);
    __syncthreads();
    n = 0;
    int tie = ties_before;
    for (int j = begin; j < end; ++j) {
        const uint32_t key = elb_score_key(scores[j]);
        n += key > limit || (key == limit && tie++ < n_ties);
    }
    cnt[tid] = n;
    int at = elb_before(cnt, tmp) * ratio;
    tie = ties_before;
    for (int j = begin; j < end; ++j) {
        const uint32_t key = elb_score_key(scores[j]);
        if (key > limit || (key == limit && tie++ < n_ties)) {
            for (int r = 0; r < ratio; ++r) {
                cells[at++] = j * ratio + r;
            }
        }
    }
    if (tid <= pos - n_pools * ratio) {
        cells[n_keep * ratio + tid] = n_pools * ratio + tid;
    }
}

// elb_attn_scores for any count of tokens; the cells of a token as elb_wide_cells gives them.
extern "C" __global__ void elb_attn_scores_w(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells, int cells_stride,
                                             int pos0, int ratio, int keep, int n_head, int n_head_kv, int d, float scale, float * __restrict__ s,
                                             int per_tok, int s_stride) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, ratio, keep, tok, cells_stride, &off);
    const unsigned w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int kv = (int) (w / (unsigned) n_cells), c = (int) (w - (unsigned) kv * n_cells);
    if (kv >= n_head_kv) {
        return;
    }
    const int per_kv = n_head / n_head_kv;
    const uint16_t * key = K + ((size_t) cells[off + c] * n_head_kv + kv) * d;
    q += ((size_t) tok * n_head + (size_t) kv * per_kv) * d;
    s += (size_t) tok * s_stride + (size_t) kv * per_kv * n_cells + c;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = lane; i < d; i += 32) {
        const float k = ld_f16(key + i);
        for (int j = 0; j < per_kv; ++j) {
            acc[j] += q[(size_t) j * d + i] * k;
        }
    }
    for (int j = 0; j < per_kv; ++j) {
        const float sum = wave_sum(acc[j]);
        if (lane == 0) {
            s[(size_t) j * n_cells] = sum * scale;
        }
    }
}

// elb_attn_softmax for any count of tokens. One block of 256 threads per (token, head).
extern "C" __global__ void elb_attn_softmax_w(float * __restrict__ s, int pos0, int ratio, int keep, int n_head, int s_stride) {
    __shared__ float part[32];
    const int tok = blockIdx.x / n_head;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, ratio, keep, tok, 0, &off);
    float * row = s + (size_t) tok * s_stride + (size_t) (blockIdx.x % n_head) * n_cells;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        m = fmaxf(m, row[c]);
    }
    m = block_max(m, part);
    float sum = 0.0f;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        row[c] = expf(row[c] - m);
        sum += row[c];
    }
    sum = block_sum(sum, part);
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        row[c] /= sum;
    }
}

// elb_attn_mix for any count of tokens.
extern "C" __global__ void elb_attn_mix_w(const float * __restrict__ p, const uint16_t * __restrict__ V, const int * __restrict__ cells, int cells_stride,
                                          int pos0, int ratio, int keep, int n_head, int n_head_kv, int d, float * __restrict__ out, int p_stride,
                                          int per_tok) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, ratio, keep, tok, cells_stride, &off);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int kv = w / d, i = w % d;
    if (kv >= n_head_kv) {
        return;
    }
    const int per_kv = n_head / n_head_kv;
    cells += off;
    p += (size_t) tok * p_stride + (size_t) kv * per_kv * n_cells;
    V += (size_t) kv * d + i;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane; c < n_cells; c += 32) {
        const float v = ld_f16(V + (size_t) cells[c] * n_head_kv * d);
        for (int j = 0; j < per_kv; ++j) {
            acc[j] += p[(size_t) j * n_cells + c] * v;
        }
    }
    out += ((size_t) tok * n_head + (size_t) kv * per_kv) * d + i;
    for (int j = 0; j < per_kv; ++j) {
        const float sum = wave_sum(acc[j]);
        if (lane == 0) {
            out[(size_t) j * d] = sum;
        }
    }
}

// elb_attn_scores_w with fewer loads: a wave holds the 8 queries of a token that share a key head and goes
// through `ch` cells, so a query value is loaded once per wave. The same sums. d must be 256 and 8 heads share a
// key head. per_tok blocks per token: ceil(n_head_kv * ceil(most cells / ch) / 32).
extern "C" __global__ void elb_attn_scores_q(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells,
                                             int cells_stride, int pos0, int ratio, int keep, int n_head, int n_head_kv, int d, float scale,
                                             float * __restrict__ s, int per_tok, int s_stride, int ch) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, ratio, keep, tok, cells_stride, &off);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int chunks = (n_cells + ch - 1) / ch;
    const int kv = w / chunks, c0 = (w % chunks) * ch;
    if (kv >= n_head_kv) {
        return;
    }
    q += ((size_t) tok * n_head + (size_t) kv * 8) * d;
    float qr[8][8];
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            qr[j][i] = q[(size_t) j * d + lane + 32 * i];
        }
    }
    s += (size_t) tok * s_stride + (size_t) kv * 8 * n_cells;
    const int c1 = c0 + ch < n_cells ? c0 + ch : n_cells;
#pragma clang loop unroll(disable)
    for (int c = c0; c < c1; ++c) {
        const uint16_t * key = K + ((size_t) cells[off + c] * n_head_kv + kv) * d + lane;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            const float k = ld_f16((const uint8_t *) (key + 32 * i));
            for (int j = 0; j < 8; ++j) {
                acc[j] += qr[j][i] * k;
            }
        }
        for (int j = 0; j < 8; ++j) {
            const float sum = wave_sum(acc[j]);
            if (lane == 0) {
                s[(size_t) j * n_cells + c] = sum * scale;
            }
        }
    }
}

// elb_attn_mix_w with fewer loads: a wave has 8 neighbouring output values of a key head, so a probability is
// loaded once for 8 values. The same sums. 8 heads share a key head, d is a multiple of 8.
// per_tok blocks per token: ceil(n_head_kv * d / 8 / 32).
extern "C" __global__ void elb_attn_mix_8(const float * __restrict__ p, const uint16_t * __restrict__ V, const int * __restrict__ cells, int cells_stride,
                                          int pos0, int ratio, int keep, int n_head, int n_head_kv, int d, float * __restrict__ out, int p_stride,
                                          int per_tok) {
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x / per_tok;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, ratio, keep, tok, cells_stride, &off);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int kv = w / (d / 8), i0 = (w % (d / 8)) * 8;
    if (kv >= n_head_kv) {
        return;
    }
    cells += off;
    p += (size_t) tok * p_stride + (size_t) kv * 8 * n_cells;
    V += (size_t) kv * d + i0;
    float acc[8][8];
    for (int j = 0; j < 8; ++j) {
        for (int r = 0; r < 8; ++r) {
            acc[j][r] = 0.0f;
        }
    }
#pragma clang loop unroll(disable)
    for (int c = lane; c < n_cells; c += 32) {
        _Float16 v[8];
        __builtin_memcpy(v, V + (size_t) cells[c] * n_head_kv * d, 16);
        for (int j = 0; j < 8; ++j) {
            const float pj = p[(size_t) j * n_cells + c];
            for (int r = 0; r < 8; ++r) {
                acc[j][r] += pj * (float) v[r];
            }
        }
    }
    out += ((size_t) tok * n_head + (size_t) kv * 8) * d + i0;
    for (int j = 0; j < 8; ++j) {
        for (int r = 0; r < 8; ++r) {
            const float sum = wave_sum(acc[j][r]);
            if (lane == 0) {
                out[(size_t) j * d + r] = sum;
            }
        }
    }
}

// ---- Attention scores with the float matrix instruction. Another order of sums than elb_attn_scores, the same
// for a step and a read. d is 256 and 8 heads share a key head.
// A wave has the 8 queries of a token that share a key head, each value as two f16 parts (the value rounded,
// and what the rounding left), and goes through CG groups of 16 cells from g0 on. An instruction takes 16 cells
// with the 16 parts over 16 values. A sum goes front to back over the 16 groups of values; the two parts are
// added last. A score does not depend on CG or on the place of its cell in a group.
// q: the 8 queries. cells: the list of the token. s: the 8 rows of scores, n_cells each.
// Inlined by force: with more than one caller the compiler makes it a call.
template <int CG>
__device__ __attribute__((always_inline)) inline void attn_scores_m(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells, int n_cells,
                                     int n_head_kv, int kv, int g0, float scale, float * __restrict__ s) {
    constexpr int d = 256;
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const float * qp = q + (size_t) (col & 7) * d + half * 8;
    elb_v8h qb[16];
    for (int c = 0; c < 16; ++c) {
        for (int i = 0; i < 8; ++i) {
            const float f = qp[c * 16 + i];
            const _Float16 h = (_Float16) f;
            qb[c][i] = col < 8 ? h : (_Float16) (f - (float) h);
        }
    }
    s += (size_t) (col & 7) * n_cells;
#pragma clang loop unroll(disable)
    for (int g = 0; g < CG; ++g) {
        const int c0 = g0 + g * 16;
        if (c0 >= n_cells) {
            break;
        }
        // a cell past the last is the last
        const int mine = c0 + col < n_cells ? c0 + col : n_cells - 1;
        const uint16_t * key = K + ((size_t) cells[mine] * n_head_kv + kv) * d + half * 8;
        elb_v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < 16; ++c) {
            elb_v8h a;
            __builtin_memcpy(&a, key + c * 16, 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, qb[c], acc);
        }
        for (int i = 0; i < 8; ++i) {
            const float v = acc[i] + __shfl_xor(acc[i], 8);
            const int cell = c0 + half * 8 + i;
            if (col < 8 && cell < n_cells) {
                s[cell] = v * scale;
            }
        }
    }
}

// The arguments of elb_attn_scores without d. per_tok blocks per token: ceil(n_head_kv * ceil(most cells / 16) / 32).
extern "C" __global__ void elb_attn_scores_m(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells,
                                             int cells_stride, int nc0, int nc1, int nc2, int nc3, int n_head, int n_head_kv, float scale,
                                             float * __restrict__ s, int per_tok, int s_stride) {
    const int tok = blockIdx.x / per_tok;
    const int n_cells = elb_tok_cells(tok, nc0, nc1, nc2, nc3);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int chunks = (n_cells + 15) / 16;
    const int kv = w / chunks;
    if (kv >= n_head_kv) {
        return;
    }
    attn_scores_m<1>(q + ((size_t) tok * n_head + (size_t) kv * 8) * 256, K, cells + (size_t) tok * cells_stride, n_cells, n_head_kv, kv,
                     (w % chunks) * 16, scale, s + (size_t) tok * s_stride + (size_t) kv * 8 * n_cells);
}

// The arguments of elb_attn_scores_q without d and ch: a wave takes 128 cells.
// per_tok blocks per token: ceil(n_head_kv * ceil(most cells / 128) / 32).
extern "C" __global__ void elb_attn_scores_mw(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells,
                                              int cells_stride, int pos0, int ratio, int keep, int n_head, int n_head_kv, float scale,
                                              float * __restrict__ s, int per_tok, int s_stride) {
    const int tok = blockIdx.x / per_tok;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, ratio, keep, tok, cells_stride, &off);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int chunks = (n_cells + 127) / 128;
    const int kv = w / chunks;
    if (kv >= n_head_kv) {
        return;
    }
    attn_scores_m<8>(q + ((size_t) tok * n_head + (size_t) kv * 8) * 256, K, cells + off, n_cells, n_head_kv, kv, (w % chunks) * 128, scale,
                     s + (size_t) tok * s_stride + (size_t) kv * 8 * n_cells);
}
