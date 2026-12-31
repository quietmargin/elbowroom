// The residual streams of Mistral 5 Nano: three of 3072 values, written and read with fixed weights.
#pragma once
#include "common.hip"

static constexpr int NS_WIDTH = 3072;
static constexpr int NS_STREAMS = 3;
static constexpr int NS_BLOCK = 1024;
static constexpr int NS_EACH = NS_WIDTH / NS_BLOCK; // values a thread has of each stream

// One input of a layer's part: v, a thread's values of the weighted sum, through an RMS norm and the gain; x gets it as
// it is, q and d as elb_quant_q8_0 writes it. The lanes of a wave hold 32 values in a row.
__device__ inline void ns_put(const float * v, const float * __restrict__ gain, float eps, float * __restrict__ x, int8_t * __restrict__ q,
                              float * __restrict__ d, float * part) {
    float acc = 0.0f;
    for (int j = 0; j < NS_EACH; ++j) {
        acc += v[j] * v[j];
    }
    const float scale = 1.0f / sqrtf(block_sum(acc, part) / (float) NS_WIDTH + eps);
    const size_t base = (size_t) blockIdx.x * NS_WIDTH;
    for (int j = 0; j < NS_EACH; ++j) {
        const int i = j * NS_BLOCK + threadIdx.x;
        const float y = v[j] * scale * gain[i];
        x[base + i] = y;
        const float amax = wave_max(fabsf(y));
        q[base + i] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
        if ((threadIdx.x & 31) == 0) {
            d[(base + i) >> 5] = (float) (_Float16) (amax / 127.0f);
        }
    }
}

// Writes the output of one part of a layer to the streams and reads the input of the next part from them: one block of
// 1024 threads per token. res is [n_tok][3][3072], out [n_tok][3072]; without out nothing is written.
// w: what each stream keeps of itself, its share of out, its weight in the first input, its weight in the second.
// The second input (gain2, x2, q2, d2) is that of the routed experts, which is taken before the mixer; without gain2 there is none.
extern "C" __global__ void elb_ns_pass(float * __restrict__ res, const float * __restrict__ out, const float * __restrict__ w, float eps,
                                       const float * __restrict__ gain, float * __restrict__ x, int8_t * __restrict__ q, float * __restrict__ d,
                                       const float * __restrict__ gain2, float * __restrict__ x2, int8_t * __restrict__ q2,
                                       float * __restrict__ d2) {
    __shared__ float part[NS_BLOCK / 32];
    const size_t t = blockIdx.x;
    float a[NS_EACH], b[NS_EACH];
    for (int j = 0; j < NS_EACH; ++j) {
        const int i = j * NS_BLOCK + threadIdx.x;
        const float o = out ? out[t * NS_WIDTH + i] : 0.0f;
        a[j] = 0.0f;
        b[j] = 0.0f;
        for (int s = 0; s < NS_STREAMS; ++s) {
            float * r = res + (t * NS_STREAMS + s) * NS_WIDTH + i;
            float v = *r;
            if (out) {
                v = v * w[s] + o * w[NS_STREAMS + s];
                *r = v;
            }
            a[j] += v * w[2 * NS_STREAMS + s];
            b[j] += v * w[3 * NS_STREAMS + s];
        }
    }
    ns_put(a, gain, eps, x, q, d, part);
    if (gain2) {
        ns_put(b, gain2, eps, x2, q2, d2, part);
    }
}
