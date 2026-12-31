// The feed-forward parts of Mistral 5 Nano: routing by sigmoid, experts in MXFP4 (768 -> 4096 -> 768, no gate), their
// activation, and the way from the experts' sum to the last product.
#pragma once
#include "common.hip"

static constexpr int NX_LATENT = 768;
static constexpr int NX_FF = 4096;
static constexpr int NX_EXPERTS = 512;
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
// it; a row of q is q_stride long. down is [n_tok][k][NX_LATENT]. One block of NX_LATENT threads per token.
extern "C" __global__ void elb_nx_sum(const float * __restrict__ down, const float * __restrict__ weights, int k, const float * __restrict__ gain,
                                      float eps, int8_t * __restrict__ q, float * __restrict__ d, int q_stride) {
    __shared__ float part[NX_LATENT / 32];
    const int i = threadIdx.x;
    const size_t tok = blockIdx.x;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        acc += weights[tok * k + s] * down[(tok * k + s) * NX_LATENT + i];
    }
    const float y = acc * (1.0f / sqrtf(block_sum(acc * acc, part) / (float) NX_LATENT + eps)) * gain[i];
    const float amax = wave_max(fabsf(y));
    q[tok * q_stride + i] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
    if ((i & 31) == 0) {
        d[(tok * q_stride + i) >> 5] = (float) (_Float16) (amax / 127.0f);
    }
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
