// Engram: gate and convolution of the rows looked up.
#pragma once
#include "common.hip"

// Engram gate: per stream, gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))) with s = key . query / sqrt(n);
// gated = value * gate, the same value for every stream. One block per stream.
extern "C" __global__ void elb_ple_gate(const float * __restrict__ key, const float * __restrict__ query, const float * __restrict__ value, int n,
                                        float * __restrict__ gate, float * __restrict__ gated) {
    __shared__ float part[32];
    const size_t base = (size_t) blockIdx.x * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        acc += key[base + i] * query[base + i];
    }
    const float s = block_sum(acc, part) * (1.0f / sqrtf((float) n));
    const float sign = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f;
    const float g = sigmoidf(sign * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    if (threadIdx.x == 0) {
        gate[blockIdx.x] = g;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        gated[base + i] = value[i] * g;
    }
}

// Engram convolution and the sum into the residual streams, per channel:
// conv = silu(sum over the taps of w[t] * input (taps - 1 - t) * dil tokens back), res_out = res + gated + conv.
// hist holds per channel the last (taps - 1) * dil inputs, oldest first, and moves on by one. The taps are f16.
extern "C" __global__ void elb_ple_conv(const float * __restrict__ hist, float * __restrict__ hist_out, const float * __restrict__ x, const uint16_t * __restrict__ taps_w,
                                        int channels, int taps, int dil, const float * __restrict__ res, const float * __restrict__ gated,
                                        float * __restrict__ conv_out, float * __restrict__ res_out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int keep = (taps - 1) * dil;
    const float * h = hist + (size_t) c * keep;
    float * ho = hist_out + (size_t) c * keep;
    const uint16_t * w = taps_w + (size_t) c * taps;
    float sum = x[c] * ld_f16(w + taps - 1);
    for (int t = 0; t < taps - 1; ++t) {
        sum += h[t * dil] * ld_f16(w + t);
    }
    for (int t = 0; t < keep - 1; ++t) {
        ho[t] = h[t + 1];
    }
    ho[keep - 1] = x[c];
    const float conv = sum * sigmoidf(sum);
    conv_out[c] = conv;
    res_out[c] = res[c] + (gated[c] + conv);
}

// elb_ple_gate for many tokens: key, query and gated are [tokens][hc][n], value is [tokens][n]. One block per
// (token, stream).
extern "C" __global__ void elb_ple_gate_w(const float * __restrict__ key, const float * __restrict__ query, const float * __restrict__ value, int n,
                                          int hc, float * __restrict__ gated) {
    __shared__ float part[32];
    const size_t base = (size_t) blockIdx.x * n;
    value += (size_t) (blockIdx.x / hc) * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        acc += key[base + i] * query[base + i];
    }
    const float s = block_sum(acc, part) * (1.0f / sqrtf((float) n));
    const float sign = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f;
    const float g = sigmoidf(sign * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        gated[base + i] = value[i] * g;
    }
}

// elb_ple_conv for n_tok tokens, one after the other: x, res, gated and res_out are [n_tok][channels]. A thread
// has one channel and goes through the tokens; an input from before the step comes from hist. The history after
// the last token goes to hist_out, which is not hist.
extern "C" __global__ void elb_ple_conv_w(const float * __restrict__ hist, float * __restrict__ hist_out, const float * __restrict__ x, const uint16_t * __restrict__ taps_w,
                                          int channels, int taps, int dil, const float * __restrict__ res, const float * __restrict__ gated,
                                          float * __restrict__ res_out, int n_tok) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int keep = (taps - 1) * dil;
    const float * h = hist + (size_t) c * keep;
    const uint16_t * w = taps_w + (size_t) c * taps;
    for (int tok = 0; tok < n_tok; ++tok) {
        const size_t at = (size_t) tok * channels + c;
        float sum = x[at] * ld_f16(w + taps - 1);
        for (int t = 0; t < taps - 1; ++t) {
            const int from = tok - (taps - 1 - t) * dil;
            sum += (from >= 0 ? x[(size_t) from * channels + c] : h[keep + from]) * ld_f16(w + t);
        }
        const float conv = sum * sigmoidf(sum);
        res_out[at] = res[at] + (gated[at] + conv);
    }
    float * ho = hist_out + (size_t) c * keep;
    for (int j = 1; j <= keep; ++j) {
        const int from = n_tok - j;
        ho[keep - j] = from >= 0 ? x[(size_t) from * channels + c] : h[keep + from];
    }
}
