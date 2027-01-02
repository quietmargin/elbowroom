// The feed-forward parts of Mistral 5 Nano: routing by sigmoid, experts in MXFP4 (768 -> 4096 -> 768, no gate), their
// activation, and the way from the experts' sum to the last product.
#pragma once
#include "common.hip"

static constexpr int NX_LATENT = 768;
static constexpr int NX_FF = 4096;
static constexpr int NX_EXPERTS = 512;
static constexpr int NX_SPLIT = 8; // groups of 512 columns that elb_mxs_down_cols and elb_mx_rows take on their own
static constexpr int MX_BLK = 17; // 32 weights: a byte e, then 16 bytes: the low nibbles are weights 0 to 15, the high ones 16 to 31; the scale is 2^(e - 128)

// The k experts with the largest sigmoid(logit) + bias, equal ones: the lower index; their weights are sigmoid(logit)
// without the bias, over the sum of those of the chosen, times scale. One block of NX_EXPERTS threads per token.
extern "C" __global__ void elb_nx_route(const float * __restrict__ logits, const float * __restrict__ bias, int k, float scale,
                                        int * __restrict__ ids, float * __restrict__ weights) {
    __shared__ float key[NX_EXPERTS];
    __shared__ float sel[64];
    const int i = threadIdx.x;
    logits += (size_t) blockIdx.x * NX_EXPERTS;
    ids += (size_t) blockIdx.x * k;
    weights += (size_t) blockIdx.x * k;
    const float p = sigmoidf(logits[i]);
    const float mine = p + bias[i];
    key[i] = mine;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < NX_EXPERTS; ++j) {
        rank += key[j] > mine || (key[j] == mine && j < i);
    }
    if (rank < k) {
        ids[rank] = i;
        sel[rank] = p;
    }
    __syncthreads();
    if (i < k) {
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum += sel[j];
        }
        weights[i] = sel[i] / sum * scale;
    }
}

// f(x) = max(0, 16 tanh(x / 16))^2 of n_row rows of `width` values, as elb_quant_q8_0 writes it; a row of q is q_stride
// long. width is a multiple of 256. Blocks of 256 threads.
extern "C" __global__ void elb_nx_act(const float * __restrict__ x, int width, int8_t * __restrict__ q, float * __restrict__ d, int q_stride) {
    const int per_row = width / 256;
    const int i = (blockIdx.x % per_row) * 256 + threadIdx.x;
    const size_t row = blockIdx.x / per_row;
    const float t = fmaxf(16.0f * tanhf(x[row * width + i] * 0.0625f), 0.0f);
    const float y = t * t;
    const float amax = wave_max(y);
    q[row * q_stride + i] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
    if ((threadIdx.x & 31) == 0) {
        d[(row * q_stride + i) >> 5] = (float) (_Float16) (amax / 127.0f);
    }
}

// The k experts' outputs of a token summed with their weights, through an RMS norm and the gain, as elb_quant_q8_0 writes
// it; a row of q is q_stride long. down is [n_tok][k][NX_LATENT], or with SPLIT [n_tok][k][NX_SPLIT][NX_LATENT], see
// elb_mxs_down_cols. One block of NX_LATENT threads per token.
template <bool SPLIT>
__device__ inline void nx_sum(const float * __restrict__ down, const float * __restrict__ weights, int k, const float * __restrict__ gain, float eps,
                              int8_t * __restrict__ q, float * __restrict__ d, int q_stride) {
    __shared__ float part[NX_LATENT / 32];
    const int i = threadIdx.x;
    const size_t tok = blockIdx.x;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        if constexpr (SPLIT) {
            static_assert(NX_SPLIT == 8);
            const float * p = down + (tok * k + s) * NX_SPLIT * NX_LATENT + i;
            const auto at = [&](int g) { return p[g * NX_LATENT]; };
            acc += weights[tok * k + s] * (((at(0) + at(1)) + (at(2) + at(3))) + ((at(4) + at(5)) + (at(6) + at(7))));
        } else {
            acc += weights[tok * k + s] * down[(tok * k + s) * NX_LATENT + i];
        }
    }
    const float y = acc * (1.0f / sqrtf(block_sum(acc * acc, part) / (float) NX_LATENT + eps)) * gain[i];
    const float amax = wave_max(fabsf(y));
    q[tok * q_stride + i] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
    if ((i & 31) == 0) {
        d[(tok * q_stride + i) >> 5] = (float) (_Float16) (amax / 127.0f);
    }
}

extern "C" __global__ void elb_nx_sum(const float * __restrict__ down, const float * __restrict__ weights, int k, const float * __restrict__ gain,
      float eps, int8_t * __restrict__ q, float * __restrict__ d, int q_stride) {
    nx_sum<false>(down, weights, k, gain, eps, q, d, q_stride);
}

extern "C" __global__ void elb_nx_sum_split(const float * __restrict__ down, const float * __restrict__ weights, int k, const float * __restrict__ gain,
      float eps, int8_t * __restrict__ q, float * __restrict__ d, int q_stride) {
    nx_sum<true>(down, weights, k, gain, eps, q, d, q_stride);
}

// ---- products with MXFP4 matrices. A weight is a whole number from -12 to 12 times the scale of its 32, so a block's
// sum is exact in integers. The order of the floating-point sums, the same for a step and a read: a row is P parts of S
// blocks, each summed front to back from zero; the parts are added as a tree that pairs neighbours first.
// P is 8 for the short rows of up and 32 for those of down: with 8, a step had too few waves to fill the card.

// Four nibbles, one a byte, to the weights they stand for: the low three bits pick from 0 1 2 3 4 6 8 12, the top one is the sign.
__device__ __attribute__((always_inline)) inline uint32_t mx_values(uint32_t n) {
    const uint32_t pick = n & 0x07070707u;
    const uint32_t plus = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, pick);
    const uint32_t minus = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, pick);
    const uint32_t sign = ((n >> 3) & 0x01010101u) * 255u;
    return (minus & sign) | (plus & ~sign);
}

// Step form. One matrix of each distinct chosen expert times the activations of the up to 4 selections that chose it; chunks,
// per_chunk, uniq, slot_bytes, mat_off and x_div as elb_mv_q6_k takes them. A wave has 32 / P rows, a lane one part of a row.
// Blocks of 1024 threads; the grid is n_uniq * n_out * P / 1024 blocks.
template <int P, int S>
__device__ inline void mx_step(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes, size_t mat_off,
                               const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_out, float * __restrict__ y) {
    constexpr int n_blk = P * S;
    const int lane = threadIdx.x & 31, seg = lane % P;
    const int per = n_out * P / 1024;
    const int row = ((blockIdx.x % per) * 32 + (threadIdx.x >> 5)) * (32 / P) + lane / P;
    int e[5];
    __builtin_memcpy(e, uniq + (size_t) (blockIdx.x / per) * 5, sizeof(e));
    if (e[0] < 0) {
        return;
    }
    const uint8_t * w = chunks[e[0] / per_chunk] + (size_t) (e[0] % per_chunk) * slot_bytes + mat_off + ((size_t) row * n_blk + seg * S) * MX_BLK;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < S; ++b, w += MX_BLK) {
        const int ex = (int) w[0] - 128;
        int v[8];
        __builtin_memcpy(v, w + 1, 16);
        for (int p = 0; p < 4; ++p) {
            v[4 + p] = (int) mx_values(((uint32_t) v[p] >> 4) & 0x0f0f0f0fu);
            v[p] = (int) mx_values((uint32_t) v[p] & 0x0f0f0f0fu);
        }
        for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
            const size_t xb = (size_t) (e[1 + j] / x_div) * n_blk + seg * S + b;
            int u[8];
            __builtin_memcpy(u, xq + xb * 32, 32);
            int sum = 0;
            for (int p = 0; p < 8; ++p) {
                sum = dp4a(v[p], u[p], sum);
            }
            acc[j] += __builtin_ldexpf((float) sum * xd[xb], ex);
        }
    }
    for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
        float v = acc[j];
        for (int o = 1; o < P; o <<= 1) {
            v += __shfl_xor(v, o);
        }
        if (seg == 0) {
            y[(size_t) e[1 + j] * n_out + row] = v;
        }
    }
}

extern "C" __global__ void elb_mxs_up(const uint8_t * const * chunks, int per_chunk, const int * uniq, size_t slot_bytes, size_t mat_off,
                                      const int8_t * xq, const float * xd, int x_div, float * y) {
    mx_step<8, NX_LATENT / 256>(chunks, per_chunk, uniq, slot_bytes, mat_off, xq, xd, x_div, NX_FF, y);
}

extern "C" __global__ void elb_mxs_down(const uint8_t * const * chunks, int per_chunk, const int * uniq, size_t slot_bytes, size_t mat_off,
                                        const int8_t * xq, const float * xd, int x_div, float * y) {
    mx_step<32, NX_FF / 1024>(chunks, per_chunk, uniq, slot_bytes, mat_off, xq, xd, x_div, NX_LATENT, y);
}

// The parts p0 .. p0 + 2^LEV as a tree that pairs neighbours first, for G groups at once.
template <int LEV, int G, typename F>
__device__ __attribute__((always_inline)) inline void mx_tree(int p0, F & leaf, float (&out)[G][8]) {
    leaf(p0, out);
    if constexpr (LEV > 0) {
        static_assert(LEV == 2);
        float b[G][8], c[G][8], d[G][8];
        leaf(p0 + 1, b);
        leaf(p0 + 2, c);
        leaf(p0 + 3, d);
        for (int g = 0; g < G; ++g) {
            for (int q = 0; q < 8; ++q) {
                out[g][q] = (out[g][q] + b[g][q]) + (c[g][q] + d[g][q]);
            }
        }
    }
}

// Read form, with the integer matrix instruction: a wave has 16 rows of an expert and up to G groups of 16 of its
// selections, and unpacks a block's weights once for them. addr, span, sels and work as mvq_q6_k takes them.
// Blocks of 512 threads; the grid is n_work * n_out / 256 blocks.
template <int G, int P, int S>
__device__ inline void mx_read(const uint64_t * __restrict__ addr, const int * __restrict__ span, const int * __restrict__ sels,
                               const int * __restrict__ work, size_t mat_off, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div,
                               int n_out, float * __restrict__ y) {
    constexpr int n_blk = P * S;
    __shared__ float s_ud[G * n_blk * 16];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int per = n_out / 256;
    const int * wk = work + (size_t) (blockIdx.x / per) * 3;
    const int row = ((blockIdx.x % per) * 16 + (threadIdx.x >> 5)) * 16 + col;
    const int first = span[2 * wk[0]], count = span[2 * wk[0] + 1];
    const int ng = wk[2] - wk[1];
    // the selections' scales as [group][block][selection]; a selection past the last is the last
    for (int i = threadIdx.x; i < ng * n_blk * 16; i += blockDim.x) {
        const int c = (wk[1] + i / (n_blk * 16)) * 16 + (i & 15);
        s_ud[i] = xd[(size_t) (sels[first + (c < count ? c : count - 1)] / x_div) * n_blk + ((i >> 4) % n_blk)];
    }
    __syncthreads();
    const uint8_t * w = (const uint8_t *) addr[wk[0]] + mat_off + (size_t) row * n_blk * MX_BLK;
    const int8_t * xb[G];
    for (int g = 0; g < G; ++g) {
        const int c = (wk[1] + (g < ng ? g : 0)) * 16 + col;
        xb[g] = xq + (size_t) (sels[first + (c < count ? c : count - 1)] / x_div) * n_blk * 32 + half * 8;
    }
    // one part of the row, for every group
    auto leaf = [&](int part, float (&out)[G][8]) __attribute__((always_inline)) {
        for (int g = 0; g < G; ++g) {
            for (int q = 0; q < 8; ++q) {
                out[g][q] = 0.0f;
            }
        }
#pragma clang loop unroll(disable)
        for (int b = part * S; b < (part + 1) * S; ++b) {
            const uint8_t * blk = w + (size_t) b * MX_BLK;
            const int ex = (int) blk[0] - 128;
            // a lane has 8 of weights 0 to 15 and the 8 that are 16 further on
            uint32_t raw[2];
            __builtin_memcpy(raw, blk + 1 + half * 8, 8);
            elb_v2i w0, w1;
            for (int i = 0; i < 2; ++i) {
                w0[i] = (int) mx_values(raw[i] & 0x0f0f0f0fu);
                w1[i] = (int) mx_values((raw[i] >> 4) & 0x0f0f0f0fu);
            }
            for (int g = 0; g < G; ++g) {
                if (g < ng) {
                    elb_v2i a0, a1;
                    __builtin_memcpy(&a0, xb[g] + (size_t) b * 32, 8);
                    __builtin_memcpy(&a1, xb[g] + (size_t) b * 32 + 16, 8);
                    elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, w0, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, w1, c, false);
                    const float * u = s_ud + ((size_t) g * n_blk + b) * 16 + half * 8;
                    for (int q = 0; q < 8; ++q) {
                        out[g][q] += __builtin_ldexpf((float) c[q] * u[q], ex);
                    }
                }
            }
        }
    };
    // the tree over the parts: 2^IN of them at once, and above that level l keeps the sum that waits for its neighbour
    constexpr int IN = 2, OUT = P == 32 ? 3 : 1;
    static_assert(P == 1 << (IN + OUT));
    float wait[OUT][G][8];
    float sum[G][8];
#pragma clang loop unroll(disable)
    for (int k = 0; k < 1 << OUT; ++k) {
        mx_tree<IN, G>(k << IN, leaf, sum);
        for (int l = 0; l < OUT; ++l) {
            const bool second = (k >> l) & 1;
            for (int g = 0; g < G; ++g) {
                for (int q = 0; q < 8; ++q) {
                    if (second) {
                        sum[g][q] = wait[l][g][q] + sum[g][q];
                    } else {
                        wait[l][g][q] = sum[g][q];
                    }
                }
            }
            if (!second) {
                break;
            }
        }
    }
    for (int g = 0; g < G; ++g) {
        for (int q = 0; q < 8; ++q) {
            const int c = (wk[1] + g) * 16 + half * 8 + q;
            if (g < ng && c < count) {
                y[(size_t) sels[first + c] * n_out + row] = sum[g][q];
            }
        }
    }
}

extern "C" __global__ void elb_mxr_up(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                      const float * xd, int x_div, float * y) {
    mx_read<2, 8, NX_LATENT / 256>(addr, span, sels, work, mat_off, xq, xd, x_div, NX_FF, y);
}

extern "C" __global__ void elb_mxr_down(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                        const float * xd, int x_div, float * y) {
    mx_read<2, 32, NX_FF / 1024>(addr, span, sels, work, mat_off, xq, xd, x_div, NX_LATENT, y);
}

// ---- experts whose down matrix is in page-locked RAM by column: about one input in seven of it is not zero, and the card
// reads only the columns of those. A matrix in this form: its scales as [NX_SPLIT][row][16 blocks], then NX_FF columns of
// NX_LATENT weights, 4 bits each, the even row in the low ones.

// elb_mxs_down for experts whose down matrix is in page-locked RAM by column: reads only the columns whose input is not
// zero for a selection, and multiplies while they arrive. Per entry of uniq two addresses in `at`: the scales, as
// [NX_SPLIT][row][16 blocks], and the columns, NX_LATENT weights of 4 bits each. y is [selection][NX_SPLIT][NX_LATENT]: the
// sums of 4 parts of a row each, which elb_nx_sum_split adds; together the same bits.
// NX_SPLIT blocks of NX_LATENT threads per entry, a thread a row.
extern "C" __global__ void elb_mxs_down_cols(const uint64_t * __restrict__ at, const int * __restrict__ uniq, const int8_t * __restrict__ xq,
                                             const float * __restrict__ xd, float * __restrict__ y) {
    constexpr int N_COL = NX_FF / NX_SPLIT, N_BLK = N_COL / 32, COLUMN = NX_LATENT / 2, PIECES = COLUMN / 16;
    constexpr int BATCH = NX_LATENT / PIECES, DEPTH = 4;
    __shared__ uint32_t s_x[N_COL];
    __shared__ uint32_t s_used[N_BLK];
    __shared__ uint16_t s_col[N_COL];
    __shared__ float s_d[N_BLK][4];
    __shared__ elb_v4i s_w[NX_LATENT];
    const int i = threadIdx.x, lane = i & 31, g = blockIdx.x % NX_SPLIT;
    const size_t entry = blockIdx.x / NX_SPLIT;
    int e[5];
    __builtin_memcpy(e, uniq + entry * 5, sizeof(e));
    if (e[0] < 0) {
        return;
    }
    int n = 1;
    while (n < 4 && e[1 + n] >= 0) {
        ++n;
    }
    const elb_v4i scales = ((const elb_v4i *) at[2 * entry])[(size_t) g * NX_LATENT + i];
    const elb_v4i * columns = (const elb_v4i *) (at[2 * entry + 1] + (size_t) g * N_COL * COLUMN);
    // the inputs, a byte a selection, and which columns any of them needs
    if (i < N_COL) {
        uint32_t x = 0;
        for (int j = 0; j < n; ++j) {
            x |= (uint32_t) (uint8_t) xq[(size_t) e[1 + j] * NX_FF + g * N_COL + i] << (8 * j);
        }
        s_x[i] = x;
        const uint32_t used = __builtin_amdgcn_ballot_w32(x != 0);
        if (lane == 0) {
            s_used[i >> 5] = used;
        }
    }
    if (i < N_BLK * 4 && (i & 3) < n) {
        s_d[i >> 2][i & 3] = xd[((size_t) e[1 + (i & 3)] * NX_FF + g * N_COL) / 32 + (i >> 2)];
    }
    __syncthreads();
    int count = 0, pos = 0;
    for (int b = 0; b < N_BLK; ++b) {
        const int c = __builtin_popcount(s_used[b]);
        pos += b < i >> 5 ? c : 0;
        count += c;
    }
    count = __builtin_amdgcn_readfirstlane(count);
    if (i < N_COL && s_x[i] != 0) {
        s_col[pos + __builtin_popcount(s_used[i >> 5] & ((1u << lane) - 1u))] = (uint16_t) i;
    }
    __syncthreads();
    float wait[2][4] = {}, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int sum[4] = {0, 0, 0, 0};
    int part = 0, blk = -1;
    const auto close_block = [&]() __attribute__((always_inline)) {
        if (blk >= 0) {
            const int ex = ((scales[blk >> 2] >> ((blk & 3) * 8)) & 255) - 128;
            for (int j = 0; j < n; ++j) {
                acc[j] += __builtin_ldexpf((float) sum[j] * s_d[blk][j], ex);
                sum[j] = 0;
            }
        }
    };
    // ends the parts before `to`; after the fourth acc has the sum of all
    const auto parts_to = [&](int to) __attribute__((always_inline)) {
        for (; part < to; ++part) {
            for (int j = 0; j < n; ++j) {
                if (part == 0 || part == 2) {
                    wait[part >> 1][j] = acc[j];
                    acc[j] = 0.0f;
                } else if (part == 1) {
                    wait[0][j] = wait[0][j] + acc[j];
                    acc[j] = 0.0f;
                } else {
                    acc[j] = wait[0][j] + (wait[1][j] + acc[j]);
                }
            }
        }
    };
    for (int c0 = 0; c0 < count; c0 += DEPTH * BATCH) {
        elb_v4i w[DEPTH];
#pragma clang loop unroll(full)
        for (int k = 0; k < DEPTH; ++k) {
            const int c = c0 + k * BATCH + i / PIECES;
            if (c < count) {
                w[k] = columns[(size_t) s_col[c] * PIECES + i % PIECES];
            }
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < DEPTH; ++k) {
            const int first = c0 + k * BATCH;
            if (first < count) {
                s_w[i] = w[k];
                __syncthreads();
                const int end = first + BATCH < count ? first + BATCH : count;
#pragma clang loop unroll(disable)
                for (int c = first; c < end; ++c) {
                    const int col = __builtin_amdgcn_readfirstlane((int) s_col[c]);
                    if (col >> 5 != blk) {
                        close_block();
                        blk = col >> 5;
                        parts_to(blk >> 2);
                    }
                    const uint32_t word = ((const uint32_t *) s_w)[(c - first) * (COLUMN / 4) + (i >> 3)];
                    const int v = (int8_t) mx_values((word >> ((i & 7) * 4)) & 15u);
                    const uint32_t x = s_x[col];
                    for (int j = 0; j < n; ++j) {
                        sum[j] += v * (int8_t) (x >> (8 * j));
                    }
                }
                __syncthreads();
            }
        }
    }
    close_block();
    parts_to(4);
    for (int j = 0; j < n; ++j) {
        y[((size_t) e[1 + j] * NX_SPLIT + g) * NX_LATENT + i] = acc[j];
    }
}

// Brings down matrices from page-locked RAM into the form elb_mxr_down takes, without the columns that no selection of the
// expert needs; those stay undefined, and their inputs are zero. Per expert three values in `at`: the matrix by column, where
// it goes, and 0 if something of it is there, 1 if not, 2 if not and every column is to come. Behind the matrix at its place stands which columns are there, a bit
// each. span and sels as mvq_q6_k takes them. NX_SPLIT blocks of NX_LATENT threads per expert, a thread a row.
extern "C" __global__ void elb_mx_rows(const uint64_t * __restrict__ at, const int * __restrict__ span, const int * __restrict__ sels,
                                       const int8_t * __restrict__ xq) {
    constexpr int N_BLK = NX_FF / 32, N_COL = NX_FF / NX_SPLIT, GROUP = N_COL / 32, COLUMN = NX_LATENT / 2, PIECES = COLUMN / 16, DEPTH = 4;
    static_assert(NX_LATENT == 32 * PIECES);
    __shared__ uint32_t s_need[GROUP];
    __shared__ uint8_t s_col[GROUP][32];
    __shared__ elb_v4i s_w[NX_LATENT];
    const int i = threadIdx.x, lane = i & 31, g = blockIdx.x % NX_SPLIT;
    const size_t x = blockIdx.x / NX_SPLIT;
    const uint8_t * from = (const uint8_t *) at[3 * x];
    uint8_t * to = (uint8_t *) at[3 * x + 1];
    const bool fresh = at[3 * x + 2] != 0, all = at[3 * x + 2] == 2;
    uint32_t * have = (uint32_t *) (to + (size_t) NX_LATENT * N_BLK * MX_BLK) + g * GROUP;
    const int first = span[2 * x], count = span[2 * x + 1];
    if (i < GROUP) {
        s_need[i] = all ? ~0u : 0u;
    }
    __syncthreads();
    // eight columns a thread, and every twelfth selection
    uint64_t any = 0;
    for (int s = i >> 6; s < count && !all; s += NX_LATENT / 64) {
        any |= ((const uint64_t *) (xq + (size_t) sels[first + s] * NX_FF + g * N_COL))[i & 63];
    }
    any |= any >> 4;
    any |= any >> 2;
    any |= any >> 1;
    const uint32_t eight = (uint32_t) (((any & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56);
    if (eight) {
        __atomic_fetch_or(&s_need[(i & 63) >> 2], eight << (8 * (i & 3)), __ATOMIC_RELAXED);
    }
    __syncthreads();
    if (i < GROUP) {
        const uint32_t held = fresh ? 0u : have[i];
        have[i] = held | s_need[i];
        s_need[i] &= ~held;
    }
    __syncthreads();
    if (i < GROUP * 32) {
        const uint32_t need = s_need[i >> 5];
        if ((need >> lane) & 1) {
            s_col[i >> 5][__builtin_popcount(need & ((1u << lane) - 1u))] = (uint8_t) lane;
        }
    }
    __syncthreads();
    const elb_v4i scales = fresh ? ((const elb_v4i *) from)[(size_t) g * NX_LATENT + i] : elb_v4i{0, 0, 0, 0};
    const elb_v4i * columns = (const elb_v4i *) (from + (size_t) NX_LATENT * N_BLK + (size_t) g * N_COL * COLUMN);
    uint8_t * row = to + ((size_t) i * N_BLK + g * GROUP) * MX_BLK;
    for (int b0 = 0; b0 < GROUP; b0 += DEPTH) {
        elb_v4i w[DEPTH];
#pragma clang loop unroll(full)
        for (int k = 0; k < DEPTH; ++k) {
            const int c = i / PIECES;
            if (c < __builtin_popcount(s_need[b0 + k])) {
                w[k] = columns[(size_t) ((b0 + k) * 32 + s_col[b0 + k][c]) * PIECES + i % PIECES];
            }
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < DEPTH; ++k) {
            const int b = b0 + k;
            uint8_t * blk = row + b * MX_BLK;
            if (fresh) {
                blk[0] = (uint8_t) (scales[b >> 2] >> ((b & 3) * 8));
            }
            const uint32_t need = __builtin_amdgcn_readfirstlane(s_need[b]);
            if (need == 0) {
                continue;
            }
            s_w[i] = w[k];
            __syncthreads();
            uint32_t v[4] = {0, 0, 0, 0}, mask[4] = {0, 0, 0, 0};
            uint32_t left = need;
#pragma clang loop unroll(disable)
            for (int c = 0; left; ++c, left &= left - 1) {
                // column c of a block is the low half of byte c, column c + 16 the high one
                const int col = __builtin_ctz(left), bit = (col & 3) * 8 + (col >> 4) * 4;
                const uint32_t nib = (((const uint32_t *) s_w)[c * (COLUMN / 4) + (i >> 3)] >> ((i & 7) * 4)) & 15u;
#pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    if (((col >> 2) & 3) == q) {
                        v[q] |= nib << bit;
                        mask[q] |= 15u << bit;
                    }
                }
            }
            __syncthreads();
            if (!fresh) {
                uint32_t old[4];
                __builtin_memcpy(old, blk + 1, 16);
                for (int q = 0; q < 4; ++q) {
                    v[q] |= old[q] & ~mask[q];
                }
            }
            __builtin_memcpy(blk + 1, v, 16);
        }
    }
}
