// Attention of Mistral 5 Nano: 16 query heads on one key head, no positions, and an indexer with a key per token.
// The kernels take any number of tokens, one after the other: token `tok` of a launch is at place pos0 + tok. It reads
// tokens 0..=pos while there are at most `top_k`, else the `top_k` that elb_idx_pick_w chose, see elb_wide_cells
// (attention.hip) with blocks of one token.
#pragma once
#include "attention.hip"

static constexpr int NA_WIDTH = 3072;
static constexpr int NA_HEADS = 16;
static constexpr int NA_HEAD = 256; // values of a query, a key, a value
static constexpr int NA_IDX_HEADS = 4;
static constexpr int NA_IDX = 128;  // values of an indexer key
static constexpr int NA_ROWS = 2 * NA_HEAD + NA_IDX;

// The rows the tokens leave for later ones, as f16: key, value, and the indexer's key after its LayerNorm. x is
// [n_tok][NA_ROWS]. One block of 256 threads per token.
extern "C" __global__ void elb_na_store(const float * __restrict__ x, int pos0, const float * __restrict__ gain, const float * __restrict__ bias,
                                        float eps, uint16_t * __restrict__ K, uint16_t * __restrict__ V, uint16_t * __restrict__ I) {
    const int i = threadIdx.x;
    const size_t cell = (size_t) pos0 + blockIdx.x;
    x += (size_t) blockIdx.x * NA_ROWS;
    st_f16(K + cell * NA_HEAD + i, x[i]);
    st_f16(V + cell * NA_HEAD + i, x[NA_HEAD + i]);
    if (i >= 32) {
        return;
    }
    constexpr int N = NA_IDX / 32;
    float v[N];
    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        v[j] = x[2 * NA_HEAD + j * 32 + i];
        sum += v[j];
    }
    const float mean = wave_sum(sum) / (float) NA_IDX;
    float sq = 0.0f;
    for (int j = 0; j < N; ++j) {
        v[j] -= mean;
        sq += v[j] * v[j];
    }
    const float scale = 1.0f / sqrtf(wave_sum(sq) / (float) NA_IDX + eps);
    for (int j = 0; j < N; ++j) {
        const int at = j * 32 + i;
        st_f16(I + cell * NA_IDX + at, v[j] * scale * gain[at] + bias[at]);
    }
}

// What the indexer takes from each token's input: its LayerNorm, as elb_quant_q8_0 writes it, and from the input as it is
// what each head counts for, W . x. W is [NA_IDX_HEADS][NA_WIDTH], weight [n_tok][NA_IDX_HEADS].
// One block of 1024 threads per token.
extern "C" __global__ void elb_na_norm(const float * __restrict__ x, const float * __restrict__ gain, const float * __restrict__ bias, float eps,
                                       const float * __restrict__ W, int8_t * __restrict__ q, float * __restrict__ d, float * __restrict__ weight) {
    __shared__ float part[32];
    constexpr int N = NA_WIDTH / 1024;
    const size_t base = (size_t) blockIdx.x * NA_WIDTH;
    float v[N];
    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        v[j] = x[base + j * 1024 + threadIdx.x];
        sum += v[j];
    }
    for (int h = 0; h < NA_IDX_HEADS; ++h) {
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) {
            acc += v[j] * W[h * NA_WIDTH + j * 1024 + threadIdx.x];
        }
        acc = block_sum(acc, part);
        if (threadIdx.x == 0) {
            weight[(size_t) blockIdx.x * NA_IDX_HEADS + h] = acc;
        }
    }
    const float mean = block_sum(sum, part) / (float) NA_WIDTH;
    float sq = 0.0f;
    for (int j = 0; j < N; ++j) {
        v[j] -= mean;
        sq += v[j] * v[j];
    }
    const float scale = 1.0f / sqrtf(block_sum(sq, part) / (float) NA_WIDTH + eps);
    for (int j = 0; j < N; ++j) {
        const int i = j * 1024 + threadIdx.x;
        const float y = v[j] * scale * gain[i] + bias[i];
        const float amax = wave_max(fabsf(y));
        q[base + i] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
        if ((threadIdx.x & 31) == 0) {
            d[(base + i) >> 5] = (float) (_Float16) (amax / 127.0f);
        }
    }
}

// The indexer's score of every earlier token and of the token itself: the sum over the heads, in their order, of the
// token's weight for the head times max(0, q . key). q is [n_tok][NA_IDX_HEADS][NA_IDX], weight [n_tok][NA_IDX_HEADS];
// the scores of a token go to scores + tok * s_stride. With the float matrix instruction, as attn_scores_m: an
// instruction takes 16 keys with a head's queries of 8 tokens, each value as two f16 parts, which are added last.
// A wave has 8 tokens, all their heads in registers, and NA_IDX_KEYS keys. A score depends neither on the number of
// tokens nor on the place of token or key, so steps and reads choose alike. Blocks that lie next to each other have the
// same keys, so that these come out of the cache. Grid: key blocks times ceil(n_tok / 8), blocks of NA_IDX_WAVES waves.
static constexpr int NA_IDX_KEYS = 64;
static constexpr int NA_IDX_WAVES = 4;

extern "C" __global__ void elb_na_index(const float * __restrict__ q, const float * __restrict__ weight, const uint16_t * __restrict__ I, int pos0,
                                        int n_tok, int top_k, float * __restrict__ scores, int groups, int s_stride) {
    constexpr int C = NA_IDX / 16;
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int t0 = blockIdx.x % groups * 8;
    const int nt = n_tok - t0 < 8 ? n_tok - t0 : 8;
    const int first = (blockIdx.x / groups * NA_IDX_WAVES + (threadIdx.x >> 5)) * NA_IDX_KEYS;
    // the last token of the group reads the most
    const int n = pos0 + t0 + nt;
    if (first >= n || n <= top_k) {
        return;
    }
    // a token past the last is the last, and is not stored
    const int mine = (col & 7) < nt ? (col & 7) : nt - 1;
    const int pos = pos0 + t0 + mine;
    const float * qp = q + (size_t) (t0 + mine) * NA_IDX_HEADS * NA_IDX + half * 8;
    elb_v8h qb[NA_IDX_HEADS][C];
    float w[NA_IDX_HEADS];
#pragma unroll
    for (int h = 0; h < NA_IDX_HEADS; ++h) {
        w[h] = weight[(size_t) (t0 + mine) * NA_IDX_HEADS + h];
#pragma unroll
        for (int c = 0; c < C; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float f = qp[h * NA_IDX + c * 16 + i];
                const _Float16 r = (_Float16) f;
                qb[h][c][i] = col < 8 ? r : (_Float16) (f - (float) r);
            }
        }
    }
    scores += (size_t) (t0 + mine) * s_stride;
    const bool stores = col < 8 && col < nt;
#pragma clang loop unroll(disable)
    for (int c0 = first; c0 < first + NA_IDX_KEYS && c0 < n; c0 += 16) {
        // a key past the last is the last
        const int cell = c0 + col < n ? c0 + col : n - 1;
        elb_v8h a[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            __builtin_memcpy(&a[c], I + (size_t) cell * NA_IDX + half * 8 + c * 16, 16);
        }
        float score[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < NA_IDX_HEADS; ++h) {
            elb_v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int c = 0; c < C; ++c) {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[c], qb[h][c], acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                score[i] += fmaxf(acc[i] + __shfl_xor(acc[i], 8), 0.0f) * w[h];
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int to = c0 + half * 8 + i;
            if (stores && to <= pos) {
                scores[to] = score[i];
            }
        }
    }
}

// Attention scores with attn_scores_m: a wave has 8 of the token's queries and CG * 16 of its cells. s is [n_tok] rows of
// s_stride, a head's scores end to end. per_tok blocks per token: ceil(2 * ceil(most cells / (CG * 16)) / 32).
template <int CG>
__device__ inline void na_scores(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ lists, int list_stride,
                                 int pos0, int top_k, float * __restrict__ s, int per_tok, int s_stride) {
    const int tok = blockIdx.x / per_tok;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, 1, top_k, tok, list_stride, &off);
    const int w = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    const int chunks = (n_cells + CG * 16 - 1) / (CG * 16);
    const int g = w / chunks;
    if (g >= NA_HEADS / 8) {
        return;
    }
    attn_scores_m<CG>(q + ((size_t) tok * NA_HEADS + g * 8) * NA_HEAD, K, lists + off, n_cells, 1, 0, (w % chunks) * CG * 16,
                      1.0f / sqrtf((float) NA_HEAD), s + (size_t) tok * s_stride + (size_t) g * 8 * n_cells);
}

extern "C" __global__ void elb_na_scores_1(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ lists,
                                           int list_stride, int pos0, int top_k, float * __restrict__ s, int per_tok, int s_stride) {
    na_scores<1>(q, K, lists, list_stride, pos0, top_k, s, per_tok, s_stride);
}

extern "C" __global__ void elb_na_scores_8(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ lists,
                                           int list_stride, int pos0, int top_k, float * __restrict__ s, int per_tok, int s_stride) {
    na_scores<8>(q, K, lists, list_stride, pos0, top_k, s, per_tok, s_stride);
}

// The values summed with the probabilities p, as they are and as elb_quant_q8_0 writes them: [n_tok][NA_HEADS][NA_HEAD].
// A wave has R neighbouring values of 8 heads, see elb_attn_mix_8, a block 32 * R of them. Blocks of 1024 threads.
template <int R>
__device__ inline void na_mix(const float * __restrict__ p, const uint16_t * __restrict__ V, const int * __restrict__ lists, int list_stride,
                              int pos0, int top_k, int p_stride, float * __restrict__ out, int8_t * __restrict__ q, float * __restrict__ d) {
    constexpr int N = 32 * R, PARTS = NA_HEAD / N;
    __shared__ float xs[8 * N];
    const int lane = threadIdx.x & 31;
    const int per_tok = NA_HEADS / 8 * PARTS;
    const int tok = blockIdx.x / per_tok, g = blockIdx.x % per_tok / PARTS, first = blockIdx.x % PARTS * N;
    size_t off;
    const int n_cells = elb_wide_cells(pos0 + tok, 1, top_k, tok, list_stride, &off);
    const int i0 = (threadIdx.x >> 5) * R;
    lists += off;
    p += (size_t) tok * p_stride + (size_t) g * 8 * n_cells;
    float acc[8][R];
    for (int j = 0; j < 8; ++j) {
        for (int r = 0; r < R; ++r) {
            acc[j][r] = 0.0f;
        }
    }
#pragma clang loop unroll(disable)
    for (int c = lane; c < n_cells; c += 32) {
        _Float16 v[R];
        __builtin_memcpy(v, V + (size_t) lists[c] * NA_HEAD + first + i0, 2 * R);
        for (int j = 0; j < 8; ++j) {
            const float pj = p[(size_t) j * n_cells + c];
            for (int r = 0; r < R; ++r) {
                acc[j][r] += pj * (float) v[r];
            }
        }
    }
    for (int j = 0; j < 8; ++j) {
        for (int r = 0; r < R; ++r) {
            const float sum = wave_sum(acc[j][r]);
            if (lane == 0) {
                xs[j * N + i0 + r] = sum;
            }
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < 8 * N; j += 1024) {
        const size_t i = ((size_t) tok * NA_HEADS + g * 8 + j / N) * NA_HEAD + first + j % N;
        const float y = xs[j];
        out[i] = y;
        const float amax = wave_max(fabsf(y));
        q[i] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
        if (lane == 0) {
            d[i >> 5] = (float) (_Float16) (amax / 127.0f);
        }
    }
}

extern "C" __global__ void elb_na_mix_4(const float * __restrict__ p, const uint16_t * __restrict__ V, const int * __restrict__ lists, int list_stride,
                                        int pos0, int top_k, int p_stride, float * __restrict__ out, int8_t * __restrict__ q, float * __restrict__ d) {
    na_mix<4>(p, V, lists, list_stride, pos0, top_k, p_stride, out, q, d);
}

extern "C" __global__ void elb_na_mix_8(const float * __restrict__ p, const uint16_t * __restrict__ V, const int * __restrict__ lists, int list_stride,
                                        int pos0, int top_k, int p_stride, float * __restrict__ out, int8_t * __restrict__ q, float * __restrict__ d) {
    na_mix<8>(p, V, lists, list_stride, pos0, top_k, p_stride, out, q, d);
}
