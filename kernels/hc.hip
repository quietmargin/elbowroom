// Token table and residual streams (hyper-connections).
#pragma once
#include "common.hip"

// out[s * n_embd + i] = row `token` of the Q8_0 embedding table, for every stream s
extern "C" __global__ void elb_embd_q8_0(const uint8_t * __restrict__ W, int token, int n_embd, int hc, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) {
        return;
    }
    const uint8_t * blk = W + ((size_t) token * (n_embd / 32) + i / 32) * Q8_BLK;
    const float v = ld_f16(blk) * (float) (int8_t) blk[2 + i % 32];
    for (int s = 0; s < hc; ++s) {
        out[(size_t) s * n_embd + i] = v;
    }
}

// Value i of a row in Q6_K
__device__ inline float q6k_value(const uint8_t * row, int i) {
    const uint8_t * blk = row + (size_t) (i / 256) * Q6K_BLK;
    const int p = i % 256, half = p >> 7, quarter = (p >> 5) & 3, l = p & 31;
    const int nib = blk[half * 64 + (quarter & 1) * 32 + l];
    const int q = ((quarter >= 2 ? nib >> 4 : nib & 15) | (((blk[128 + half * 32 + l] >> (2 * quarter)) & 3) << 4)) - 32;
    return ld_f16(blk + 208) * (float) (int8_t) blk[192 + p / 16] * (float) q;
}

// elb_embd_q8_0 for a table in Q6_K
extern "C" __global__ void elb_embd_q6_k(const uint8_t * __restrict__ W, int token, int n_embd, int hc, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) {
        return;
    }
    const float v = q6k_value(W + (size_t) token * (n_embd / 256) * Q6K_BLK, i);
    for (int s = 0; s < hc; ++s) {
        out[(size_t) s * n_embd + i] = v;
    }
}

// RMS norm of each stream, then the per-value gain. One block per stream. The gain holds gain_streams streams
// and repeats after them, so that several tokens share it.
extern "C" __global__ void elb_hc_norm(const float * __restrict__ res, const float * __restrict__ gain, int n_embd, float eps,
                                       float * __restrict__ xn, int gain_streams, int8_t * __restrict__ q, float * __restrict__ dq) {
    __shared__ float part[32];
    const float * x = res + (size_t) blockIdx.x * n_embd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        acc += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(block_sum(acc, part) / (float) n_embd + eps);
    const float * g = gain + (size_t) (blockIdx.x % gain_streams) * n_embd;
    // q, dq, if given: also written as elb_quant_q8_0 writes it; the lanes of a wave hold 32 values in a row
    const size_t base = (size_t) blockIdx.x * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = x[i] * scale * g[i];
        xn[base + i] = v;
        if (q) {
            const float amax = wave_max(fabsf(v));
            q[base + i] = (int8_t) __builtin_rintf(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
            if ((threadIdx.x & 31) == 0) {
                dq[(base + i) >> 5] = (float) (_Float16) (amax / 127.0f);
            }
        }
    }
}

// elb_hc_combine for a layer's output, then elb_hc_norm of the streams it leaves, with every value as the
// kernels give it. One block per stream; res is [n_tok][hc][n_embd]. Without block_out the layer's output is
// what elb_ffn_sum makes of down, weights, shexp and shared_gate with k experts.
extern "C" __global__ void elb_hc_combine_norm(float * __restrict__ res, const float * __restrict__ block_out, const float * __restrict__ down,
                                               const float * __restrict__ weights, const float * __restrict__ shexp,
                                               const float * __restrict__ shared_gate, int k, const float * __restrict__ inject, int inject_stride,
                                               int hc, const float * __restrict__ gain, int n_embd, float eps, float * __restrict__ xn,
                                               int gain_streams, int8_t * __restrict__ q, float * __restrict__ dq) {
    // blocks of 1024 threads; the sum of squares is taken as a block of 256 threads takes it in elb_hc_norm
    __shared__ float part[32];
    __shared__ float xs[4096];
    const int t = blockIdx.x / hc;
    const int s = blockIdx.x % hc;
    float * x = res + (size_t) blockIdx.x * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float o;
        if (block_out) {
            o = block_out[(size_t) t * n_embd + i];
        } else {
            float moe = 0.0f;
            for (int e = 0; e < k; ++e) {
                moe += weights[t * k + e] * down[((size_t) t * k + e) * n_embd + i];
            }
            o = moe + sigmoidf(shared_gate[t]) * shexp[(size_t) t * n_embd + i];
        }
        x[i] += o * 2.0f * sigmoidf(inject[(size_t) t * inject_stride + s]);
        xs[i] = x[i];
    }
    __syncthreads();
    float acc = 0.0f;
    if (threadIdx.x < 256) {
        for (int i = threadIdx.x; i < n_embd; i += 256) {
            acc += xs[i] * xs[i];
        }
    }
    const float scale = 1.0f / sqrtf(block_sum(acc, part) / (float) n_embd + eps);
    const float * g = gain + (size_t) (blockIdx.x % gain_streams) * n_embd;
    const size_t base = (size_t) blockIdx.x * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xs[i] * scale * g[i];
        xn[base + i] = v;
        const float amax = wave_max(fabsf(v));
        q[base + i] = (int8_t) __builtin_rintf(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
        if ((threadIdx.x & 31) == 0) {
            dq[(base + i) >> 5] = (float) (_Float16) (amax / 127.0f);
        }
    }
}

// mixed[t][i] = mean over the streams of xn * sigmoid(gate), for each of n_tok tokens
extern "C" __global__ void elb_hc_mixed(const float * __restrict__ xn, const float * __restrict__ gate, int n_embd, int hc,
                                        float * __restrict__ mixed, int n_tok, int8_t * __restrict__ q0, float * __restrict__ d0,
                                        int8_t * __restrict__ qk, float * __restrict__ dk) {
    // blocks of 256 threads over n_embd * n_tok values, a multiple of 256
    // the result also as elb_quant_q8_0 (q0, d0) and as elb_quant_q8_k (qk, dk) write it
    __shared__ float part[32];
    __shared__ float vals[256];
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t base = (size_t) (i / n_embd) * hc * n_embd + i % n_embd;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t k = base + (size_t) s * n_embd;
        acc += xn[k] * sigmoidf(gate[k]);
    }
    const float v = acc / (float) hc;
    mixed[i] = v;
    vals[threadIdx.x] = v;
    const float wmax = wave_max(fabsf(v));
    q0[i] = (int8_t) __builtin_rintf(wmax > 0.0f ? v * (127.0f / wmax) : 0.0f);
    if ((threadIdx.x & 31) == 0) {
        d0[i >> 5] = (float) (_Float16) (wmax / 127.0f);
    }
    const float amax = block_max(fabsf(v), part);
    const float first = -block_max(fabsf(v) == amax ? -(float) threadIdx.x : -1024.0f, part);
    const float max = vals[(int) first];
    const float iscale = amax > 0.0f ? -127.0f / max : 0.0f;
    qk[i] = (int8_t) fminf(127.0f, __builtin_rintf(iscale * v));
    if (threadIdx.x == 0) {
        dk[blockIdx.x] = amax > 0.0f ? 1.0f / iscale : 0.0f;
    }
}

// res[t][s][i] += block_out[t][i] * 2 * sigmoid(inject[t * inject_stride + s]), for each of n_tok tokens
extern "C" __global__ void elb_hc_combine(float * __restrict__ res, const float * __restrict__ block_out, const float * __restrict__ inject,
                                          int n_embd, int hc, int n_tok, int inject_stride) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_embd * hc * n_tok) {
        return;
    }
    const int t = k / (n_embd * hc);
    const int s = k / n_embd % hc;
    res[k] += block_out[(size_t) t * n_embd + k % n_embd] * 2.0f * sigmoidf(inject[(size_t) t * inject_stride + s]);
}

// out[s] = [a[s], b[s]] for each of hc streams of n values
extern "C" __global__ void elb_cat2(const float * __restrict__ a, const float * __restrict__ b, int n, int hc, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * hc) {
        const int s = i / n;
        const int j = i % n;
        out[(size_t) s * 2 * n + j] = a[i];
        out[(size_t) s * 2 * n + n + j] = b[i];
    }
}

// elb_embd_q8_0 for n_tok tokens: out is [n_tok][hc][n_embd].
extern "C" __global__ void elb_embd_n_q8_0(const uint8_t * __restrict__ W, const int * __restrict__ tokens, int n_tok, int n_embd, int hc,
                                           float * __restrict__ out) {
    const size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t) n_tok * n_embd) {
        return;
    }
    const int t = (int) (k / n_embd);
    const int i = (int) (k % n_embd);
    const uint8_t * blk = W + ((size_t) tokens[t] * (n_embd / 32) + i / 32) * Q8_BLK;
    const float v = ld_f16(blk) * (float) (int8_t) blk[2 + i % 32];
    for (int s = 0; s < hc; ++s) {
        out[((size_t) t * hc + s) * n_embd + i] = v;
    }
}

// elb_embd_n_q8_0 for a table in Q6_K
extern "C" __global__ void elb_embd_n_q6_k(const uint8_t * __restrict__ W, const int * __restrict__ tokens, int n_tok, int n_embd, int hc,
                                           float * __restrict__ out) {
    const size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t) n_tok * n_embd) {
        return;
    }
    const int t = (int) (k / n_embd);
    const int i = (int) (k % n_embd);
    const float v = q6k_value(W + (size_t) tokens[t] * (n_embd / 256) * Q6K_BLK, i);
    for (int s = 0; s < hc; ++s) {
        out[((size_t) t * hc + s) * n_embd + i] = v;
    }
}

// Rows of n_embd values that stand where token embeddings would: each to all hc streams. out is [n_tok][hc][n_embd].
extern "C" __global__ void elb_embd_rows(const float * __restrict__ rows, int n_tok, int n_embd, int hc, float * __restrict__ out) {
    const size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t) n_tok * n_embd) {
        return;
    }
    const size_t t = k / n_embd, i = k % n_embd;
    for (int s = 0; s < hc; ++s) {
        out[(t * hc + s) * n_embd + i] = rows[k];
    }
}
