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

// The indexer's score of every earlier token and of the token itself: the sum over the heads of the token's weight for
// the head times max(0, q . key). q is [n_tok][NA_IDX_HEADS][NA_IDX], weight [n_tok][NA_IDX_HEADS]; the scores of a token
// go to scores + tok * s_stride. One wave per key and group of T tokens, which reads the key once.
template <int T>
__device__ inline void na_index(const float * __restrict__ q, const float * __restrict__ weight, const uint16_t * __restrict__ I, int pos0, int n_tok,
                                int top_k, float * __restrict__ scores, int per_group, int s_stride) {
    constexpr int N = NA_IDX / 32;
    const int lane = threadIdx.x & 31;
    const int t0 = blockIdx.x / per_group * T;
    const int nt = n_tok - t0 < T ? n_tok - t0 : T;
    const int cell = (blockIdx.x % per_group) * 32 + (threadIdx.x >> 5);
    // the last token of the group reads the most
    if (cell > pos0 + t0 + nt - 1 || pos0 + t0 + nt <= top_k) {
        return;
    }
    float k[N];
    for (int j = 0; j < N; ++j) {
        k[j] = ld_f16(I + (size_t) cell * NA_IDX + j * 32 + lane);
    }
    for (int t = t0; t < t0 + nt; ++t) {
        if (cell > pos0 + t) {
            continue;
        }
        float score = 0.0f;
        for (int h = 0; h < NA_IDX_HEADS; ++h) {
            const float * qh = q + ((size_t) t * NA_IDX_HEADS + h) * NA_IDX + lane;
            float acc = 0.0f;
            for (int j = 0; j < N; ++j) {
                acc += qh[j * 32] * k[j];
            }
            score += fmaxf(wave_sum(acc), 0.0f) * weight[(size_t) t * NA_IDX_HEADS + h];
        }
        if (lane == 0) {
            scores[(size_t) t * s_stride + cell] = score;
        }
    }
}

extern "C" __global__ void elb_na_index_1(const float * __restrict__ q, const float * __restrict__ weight, const uint16_t * __restrict__ I, int pos0,
                                          int n_tok, int top_k, float * __restrict__ scores, int per_group, int s_stride) {
    na_index<1>(q, weight, I, pos0, n_tok, top_k, scores, per_group, s_stride);
}

extern "C" __global__ void elb_na_index_4(const float * __restrict__ q, const float * __restrict__ weight, const uint16_t * __restrict__ I, int pos0,
                                          int n_tok, int top_k, float * __restrict__ scores, int per_group, int s_stride) {
    na_index<4>(q, weight, I, pos0, n_tok, top_k, scores, per_group, s_stride);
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
