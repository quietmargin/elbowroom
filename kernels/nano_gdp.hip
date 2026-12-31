// The recurrent layers of Mistral 5 Nano (GDP): a delta-net with one decay and three updates of the state per token.
// The convolution and the products are those of gdn.hip and products.hip.
#pragma once
#include "common.hip"

static constexpr int GDP_HEADS = 24;
static constexpr int GDP_KEY = 128;                 // values of a key, and of a row of the state
static constexpr int GDP_VALUE = 64;                // values of a head, a row of the state for each
static constexpr int GDP_UPDATES = 3;
static constexpr int GDP_INNER = GDP_HEADS * GDP_VALUE;
static constexpr int GDP_K_AT = GDP_HEADS * GDP_KEY; // where the keys start in a token's q, k, v: by update, then head
static constexpr int GDP_V_AT = GDP_K_AT * (1 + GDP_UPDATES);
static constexpr int GDP_CHANNELS = GDP_V_AT + GDP_UPDATES * GDP_INNER;
static constexpr int GDP_RATES = GDP_HEADS * (1 + GDP_UPDATES); // alpha of each head, then beta by update, then head
static constexpr int GDP_LANES = 8;                 // lanes of a wave for a row of the state, so 4 rows a wave
static constexpr int GDP_HOLD = GDP_KEY / GDP_LANES; // values of its row that a lane holds

// What a token brings for one head: the decay, and the rate of each update.
struct gdp_head {
    float dec;
    float rate[GDP_UPDATES];
};

__device__ inline gdp_head gdp_rates(const float * __restrict__ rates, const float * __restrict__ dt_bias, const float * __restrict__ a, int h) {
    gdp_head g;
    const float alpha = rates[h] + dt_bias[h];
    g.dec = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
#pragma unroll
    for (int u = 0; u < GDP_UPDATES; ++u) {
        g.rate[u] = sigmoidf(rates[(1 + u) * GDP_HEADS + h]);
    }
    return g;
}

__device__ inline float gdp_lanes_sum(float v) {
    for (int o = GDP_LANES / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o);
    }
    return v;
}

// A lane's part of a state row through one token: decay, the updates one after the other, then what q reads. qkv is
// the token's, r the row among those of all heads.
__device__ inline float gdp_token(float row[GDP_HOLD], const float * __restrict__ qkv, const gdp_head & g, int r, int l) {
    const int h = r / GDP_VALUE;
#pragma unroll
    for (int j = 0; j < GDP_HOLD; ++j) {
        row[j] *= g.dec;
    }
#pragma unroll
    for (int u = 0; u < GDP_UPDATES; ++u) {
        const float * key = qkv + GDP_K_AT + (u * GDP_HEADS + h) * GDP_KEY + l;
        float k[GDP_HOLD];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < GDP_HOLD; ++j) {
            k[j] = key[j * GDP_LANES];
            sum += row[j] * k[j];
        }
        const float delta = (qkv[GDP_V_AT + u * GDP_INNER + r] - gdp_lanes_sum(sum)) * g.rate[u];
#pragma unroll
        for (int j = 0; j < GDP_HOLD; ++j) {
            row[j] += k[j] * delta;
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < GDP_HOLD; ++j) {
        sum += row[j] * qkv[h * GDP_KEY + j * GDP_LANES + l];
    }
    return gdp_lanes_sum(sum) * (1.0f / sqrtf((float) GDP_KEY));
}

__device__ inline float gdp_gate(float x, float z) {
    return x * (z * sigmoidf(z));
}

// RMS norm with gain of a head's 64 gated values, two a lane, as they are and as elb_quant_q8_0 writes them.
__device__ inline void gdp_norm(float v0, float v1, const float * __restrict__ gain, float eps, float * __restrict__ out, int8_t * __restrict__ q,
                                float * __restrict__ dq) {
    const int lane = threadIdx.x & 31;
    const float v[2] = {v0, v1};
    const float sum = wave_sum(v0 * v0) + wave_sum(v1 * v1);
    const float scale = 1.0f / sqrtf(sum / (float) GDP_VALUE + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float y = v[i] * scale * gain[i * 32 + lane];
        out[i * 32 + lane] = y;
        const float amax = wave_max(fabsf(y));
        q[i * 32 + lane] = (int8_t) __builtin_rintf(amax > 0.0f ? y * (127.0f / amax) : 0.0f);
        if (lane == 0) {
            dq[i] = (float) (_Float16) (amax / 127.0f);
        }
    }
}

// A layer's state through 1 to 4 tokens, then gate and norm: one block of 512 threads per head. so[t] gets the state
// after token t. qkv is [n_tok][GDP_CHANNELS], rates [n_tok][GDP_RATES], z rows of z_stride; out, q and dq are the last
// product's input, [n_tok][GDP_INNER].
extern "C" __global__ void elb_gdp_steps(const float * S, float * so0, float * so1, float * so2, float * so3, const float * __restrict__ qkv,
                                         const float * __restrict__ rates, const float * __restrict__ dt_bias, const float * __restrict__ a,
                                         int n_tok, const float * __restrict__ z, int z_stride, const float * __restrict__ gain, float eps,
                                         float * __restrict__ out, int8_t * __restrict__ q, float * __restrict__ dq) {
    __shared__ float xs[4][GDP_VALUE];
    float * const so[4] = {so0, so1, so2, so3};
    const int lane = threadIdx.x & 31, l = lane % GDP_LANES, wave = threadIdx.x >> 5;
    const int h = blockIdx.x;
    const int of_head = threadIdx.x / GDP_LANES;
    const int r = h * GDP_VALUE + of_head;
    const size_t at = (size_t) r * GDP_KEY + l;
    float row[GDP_HOLD];
#pragma unroll
    for (int j = 0; j < GDP_HOLD; ++j) {
        row[j] = S[at + j * GDP_LANES];
    }
    for (int t = 0; t < n_tok; ++t) {
        const gdp_head g = gdp_rates(rates + (size_t) t * GDP_RATES, dt_bias, a, h);
        const float v = gdp_token(row, qkv + (size_t) t * GDP_CHANNELS, g, r, l);
        if (l == 0) {
            xs[t][of_head] = gdp_gate(v, z[(size_t) t * z_stride + r]);
        }
#pragma unroll
        for (int j = 0; j < GDP_HOLD; ++j) {
            so[t][at + j * GDP_LANES] = row[j];
        }
    }
    __syncthreads();
    // a wave per token
    if (wave < n_tok) {
        const size_t to = (size_t) wave * GDP_INNER + h * GDP_VALUE;
        gdp_norm(xs[wave][lane], xs[wave][32 + lane], gain + h * GDP_VALUE, eps, out + to, q + to, dq + to / 32);
    }
}

// The decay and the rates of each token and head, for elb_gdp_read. A thread for each.
extern "C" __global__ void elb_gdp_heads(const float * __restrict__ rates, const float * __restrict__ dt_bias, const float * __restrict__ a, int n_tok,
                                         float * __restrict__ heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_tok * GDP_HEADS) {
        ((gdp_head *) heads)[i] = gdp_rates(rates + (size_t) (i / GDP_HEADS) * GDP_RATES, dt_bias, a, i % GDP_HEADS);
    }
}

// elb_gdp_steps for any number of tokens, without gate and norm: a wave keeps its rows and goes through the tokens
// with them. so gets the state after the last one, attn [n_tok][GDP_INNER] what q reads. The same bits.
extern "C" __global__ void elb_gdp_read(const float * __restrict__ S, float * __restrict__ so, const float * __restrict__ qkv,
                                        const float * __restrict__ heads, int n_tok, float * __restrict__ attn) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / GDP_LANES;
    const int l = threadIdx.x % GDP_LANES;
    if (r >= GDP_INNER) {
        return;
    }
    const size_t at = (size_t) r * GDP_KEY + l;
    float row[GDP_HOLD];
#pragma unroll
    for (int j = 0; j < GDP_HOLD; ++j) {
        row[j] = S[at + j * GDP_LANES];
    }
    for (int t = 0; t < n_tok; ++t) {
        const gdp_head g = ((const gdp_head *) heads)[(size_t) t * GDP_HEADS + r / GDP_VALUE];
        const float v = gdp_token(row, qkv + (size_t) t * GDP_CHANNELS, g, r, l);
        if (l == 0) {
            attn[(size_t) t * GDP_INNER + r] = v;
        }
    }
#pragma unroll
    for (int j = 0; j < GDP_HOLD; ++j) {
        so[at + j * GDP_LANES] = row[j];
    }
}

// Gate, then RMS norm per head, for the outputs of elb_gdp_read: a wave per token and head. z is rows of z_stride.
extern "C" __global__ void elb_gdp_out(const float * __restrict__ attn, const float * __restrict__ z, int z_stride, const float * __restrict__ gain,
                                       float eps, int n_tok, float * __restrict__ out, int8_t * __restrict__ q, float * __restrict__ dq) {
    const int i = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (i >= n_tok * GDP_HEADS) {
        return;
    }
    const int lane = threadIdx.x & 31, t = i / GDP_HEADS, h = i % GDP_HEADS;
    const size_t at = (size_t) i * GDP_VALUE;
    const float * zh = z + (size_t) t * z_stride + h * GDP_VALUE;
    gdp_norm(gdp_gate(attn[at + lane], zh[lane]), gdp_gate(attn[at + 32 + lane], zh[32 + lane]), gain + h * GDP_VALUE, eps, out + at, q + at, dq + at / 32);
}
