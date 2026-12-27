// Delta-net layers: convolution, state steps, output.
#pragma once
#include "common.hip"

// Delta-net: causal convolution over the last `taps` inputs of each channel, then silu, for n_tok tokens.
// One block per group of d channels; the first n_l2 groups (q and k) are then scaled to unit length. x is [n_tok] rows of x_stride,
// out is [n_tok][channels]. ho[t] gets the history after token t. pre, if given, gets out before the unit length.
extern "C" __global__ void elb_gdn_conv_l2(const float * __restrict__ hist, float * ho0, float * ho1, float * ho2, float * ho3,
                                           const float * __restrict__ x, int x_stride, const float * __restrict__ taps_w, int channels, int taps,
                                           int d, int n_l2, float eps, int n_tok, float * __restrict__ out, float * pre) {
    __shared__ float part[32];
    float * const ho[4] = {ho0, ho1, ho2, ho3};
    const int c0 = blockIdx.x * d;
    for (int t = 0; t < n_tok; ++t) {
        float * o = out + (size_t) t * channels;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            const int c = c0 + i;
            const float * h = hist + (size_t) c * (taps - 1);
            const float * k = taps_w + (size_t) c * taps;
            // input j of the window of token t: the old history, then the tokens of this launch
            #define ELBOW_WIN(j) ((j) < taps - 1 ? h[(j)] : x[(size_t) ((j) - (taps - 1)) * x_stride + c])
            float sum = x[(size_t) t * x_stride + c] * k[taps - 1];
            for (int j = 0; j < taps - 1; ++j) {
                sum += ELBOW_WIN(t + j) * k[j];
            }
            float * hw = ho[t] + (size_t) c * (taps - 1);
            for (int j = 0; j < taps - 1; ++j) {
                hw[j] = ELBOW_WIN(t + 1 + j);
            }
            #undef ELBOW_WIN
            const float v = sum * sigmoidf(sum);
            o[c] = v;
            if (pre) {
                pre[(size_t) t * channels + c] = v;
            }
            acc += v * v;
        }
        if ((int) blockIdx.x < n_l2) {
            const float scale = 1.0f / sqrtf(block_sum(acc, part) + eps);
            for (int i = threadIdx.x; i < d; i += blockDim.x) {
                o[c0 + i] *= scale;
            }
        }
    }
}

// Delta-net state step for n_tok tokens, token after token: per head and state row, decay, read with k,
// rank-1 update, read with q. One wave per row. so[t] gets the state after token t. qkv is [n_tok][channels], ba is [n_tok][2 * v_heads], attn is [n_tok][v_heads * d].
extern "C" __global__ void elb_gdn_steps(const float * S, float * so0, float * so1, float * so2, float * so3, const float * __restrict__ qkv,
                                         int channels, const float * __restrict__ ba, const float * __restrict__ dt_bias,
                                         const float * __restrict__ a, int d, int k_heads, int v_heads, int n_tok, float * __restrict__ attn) {
    float * const so[4] = {so0, so1, so2, so3};
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); // head * d + row
    if (r >= v_heads * d) {
        return;
    }
    const int h = r / d;
    for (int t = 0; t < n_tok; ++t) {
        const float * row = (t == 0 ? S : so[t - 1]) + (size_t) r * d;
        float * row_out = so[t] + (size_t) r * d;
        const float * q = qkv + (size_t) t * channels;
        const float * qh = q + (size_t) (h % k_heads) * d;
        const float * kh = q + (size_t) (k_heads + h % k_heads) * d;
        const float * v = q + (size_t) 2 * k_heads * d;
        const float * bat = ba + (size_t) t * 2 * v_heads;
        const float alpha = bat[v_heads + h] + dt_bias[h];
        const float beta = sigmoidf(bat[h]);
        const float dec = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
        float sk = 0.0f;
        for (int i = lane; i < d; i += 32) {
            sk += row[i] * dec * kh[i];
        }
        const float delta = (v[r] - wave_sum(sk)) * beta;
        float sq = 0.0f;
        for (int i = lane; i < d; i += 32) {
            const float s = row[i] * dec + kh[i] * delta;
            row_out[i] = s;
            sq += s * qh[i];
        }
        sq = wave_sum(sq);
        if (lane == 0) {
            attn[(size_t) t * v_heads * d + r] = sq / sqrtf((float) d);
        }
    }
}

// Delta-net output: RMS norm per head with gain, times sigmoid(z), written as floats and as elb_quant_q8_0 writes it.
// One block per (token, head). attn and out are [n_tok][groups * d]; z is rows of z_stride.
extern "C" __global__ void elb_gdn_norm_gate_q(const float * __restrict__ attn, const float * __restrict__ gain, const float * __restrict__ z,
                                               int z_stride, int groups, int d, float eps, float * __restrict__ out, int8_t * __restrict__ q,
                                               float * __restrict__ dq) {
    __shared__ float part[32];
    const size_t base = (size_t) blockIdx.x * d;
    const float * zg = z + (size_t) (blockIdx.x / groups) * z_stride + (size_t) (blockIdx.x % groups) * d;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        acc += attn[base + i] * attn[base + i];
    }
    const float scale = 1.0f / sqrtf(block_sum(acc, part) / (float) d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = attn[base + i] * scale * gain[i] * sigmoidf(zg[i]);
        out[base + i] = v;
        const float amax = wave_max(fabsf(v));
        q[base + i] = (int8_t) __builtin_rintf(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
        if ((threadIdx.x & 31) == 0) {
            dq[(base + i) >> 5] = (float) (_Float16) (amax / 127.0f);
        }
    }
}

// elb_gdn_conv_l2 for many tokens: one block per token and group of d channels. ho gets the history after the
// last token only. Every value is taken as elb_gdn_conv_l2 takes it.
extern "C" __global__ void elb_gdn_conv_l2_w(const float * __restrict__ hist, float * __restrict__ ho, const float * __restrict__ x, int x_stride,
                                             const float * __restrict__ taps_w, int channels, int taps, int d, int n_l2, float eps, int n_tok,
                                             float * __restrict__ out) {
    __shared__ float part[32];
    const int groups = channels / d;
    const int t = blockIdx.x / groups;
    const int g = blockIdx.x % groups;
    const int c0 = g * d;
    float * o = out + (size_t) t * channels;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const int c = c0 + i;
        const float * h = hist + (size_t) c * (taps - 1);
        const float * k = taps_w + (size_t) c * taps;
        #define ELBOW_WIN(j) ((j) < taps - 1 ? h[(j)] : x[(size_t) ((j) - (taps - 1)) * x_stride + c])
        float sum = x[(size_t) t * x_stride + c] * k[taps - 1];
        for (int j = 0; j < taps - 1; ++j) {
            sum += ELBOW_WIN(t + j) * k[j];
        }
        if (t == n_tok - 1) {
            float * hw = ho + (size_t) c * (taps - 1);
            for (int j = 0; j < taps - 1; ++j) {
                hw[j] = ELBOW_WIN(t + 1 + j);
            }
        }
        #undef ELBOW_WIN
        const float v = sum * sigmoidf(sum);
        o[c] = v;
        acc += v * v;
    }
    if (g < n_l2) {
        const float scale = 1.0f / sqrtf(block_sum(acc, part) + eps);
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            o[c0 + i] *= scale;
        }
    }
}

// elb_gdn_steps for many tokens: a wave keeps its state row and goes through the tokens with it. so gets the
// state after the last token only. d is at most 256. Every value is taken as elb_gdn_steps takes it.
extern "C" __global__ void elb_gdn_steps_w(const float * __restrict__ S, float * __restrict__ so, const float * __restrict__ qkv, int channels,
                                           const float * __restrict__ ba, const float * __restrict__ dt_bias, const float * __restrict__ a, int d,
                                           int k_heads, int v_heads, int n_tok, float * __restrict__ attn) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); // head * d + row
    if (r >= v_heads * d) {
        return;
    }
    const int h = r / d;
    float row[8];
    for (int i = lane, j = 0; i < d; i += 32, ++j) {
        row[j] = S[(size_t) r * d + i];
    }
    for (int t = 0; t < n_tok; ++t) {
        const float * q = qkv + (size_t) t * channels;
        const float * qh = q + (size_t) (h % k_heads) * d;
        const float * kh = q + (size_t) (k_heads + h % k_heads) * d;
        const float * v = q + (size_t) 2 * k_heads * d;
        const float * bat = ba + (size_t) t * 2 * v_heads;
        const float alpha = bat[v_heads + h] + dt_bias[h];
        const float beta = sigmoidf(bat[h]);
        const float dec = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
        float sk = 0.0f;
        for (int i = lane, j = 0; i < d; i += 32, ++j) {
            sk += row[j] * dec * kh[i];
        }
        const float delta = (v[r] - wave_sum(sk)) * beta;
        float sq = 0.0f;
        for (int i = lane, j = 0; i < d; i += 32, ++j) {
            const float s = row[j] * dec + kh[i] * delta;
            row[j] = s;
            sq += s * qh[i];
        }
        sq = wave_sum(sq);
        if (lane == 0) {
            attn[(size_t) t * v_heads * d + r] = sq / sqrtf((float) d);
        }
    }
    for (int i = lane, j = 0; i < d; i += 32, ++j) {
        so[(size_t) r * d + i] = row[j];
    }
}

// The gate and the decay of elb_gdn_steps_w for each token and head, once: gates is [n_tok][2 * v_heads], the
// gates then the decays. A thread per token and head.
extern "C" __global__ void elb_gdn_gates(const float * __restrict__ ba, const float * __restrict__ dt_bias, const float * __restrict__ a, int v_heads,
                                         int n_tok, float * __restrict__ gates) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tok * v_heads) {
        return;
    }
    const int t = i / v_heads, h = i % v_heads;
    const float * bat = ba + (size_t) t * 2 * v_heads;
    const float alpha = bat[v_heads + h] + dt_bias[h];
    gates[(size_t) t * 2 * v_heads + h] = sigmoidf(bat[h]);
    gates[(size_t) t * 2 * v_heads + v_heads + h] = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
}

// elb_gdn_steps_w with the gates of elb_gdn_gates and two state rows of a head in a wave. d is even.
extern "C" __global__ void elb_gdn_steps_w2(const float * __restrict__ S, float * __restrict__ so, const float * __restrict__ qkv, int channels,
                                            const float * __restrict__ gates, int d, int k_heads, int v_heads, int n_tok, float * __restrict__ attn) {
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5)) * 2; // head * d + row
    if (r0 >= v_heads * d) {
        return;
    }
    const int h = r0 / d;
    float row[2][8];
    for (int n = 0; n < 2; ++n) {
        for (int i = lane, j = 0; i < d; i += 32, ++j) {
            row[n][j] = S[(size_t) (r0 + n) * d + i];
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        const float * q = qkv + (size_t) t * channels;
        const float * qh = q + (size_t) (h % k_heads) * d;
        const float * kh = q + (size_t) (k_heads + h % k_heads) * d;
        const float * v = q + (size_t) 2 * k_heads * d;
        const float beta = gates[(size_t) t * 2 * v_heads + h];
        const float dec = gates[(size_t) t * 2 * v_heads + v_heads + h];
        for (int n = 0; n < 2; ++n) {
            float sk = 0.0f;
            for (int i = lane, j = 0; i < d; i += 32, ++j) {
                sk += row[n][j] * dec * kh[i];
            }
            const float delta = (v[r0 + n] - wave_sum(sk)) * beta;
            float sq = 0.0f;
            for (int i = lane, j = 0; i < d; i += 32, ++j) {
                const float s = row[n][j] * dec + kh[i] * delta;
                row[n][j] = s;
                sq += s * qh[i];
            }
            sq = wave_sum(sq);
            if (lane == 0) {
                attn[(size_t) t * v_heads * d + r0 + n] = sq / sqrtf((float) d);
            }
        }
    }
    for (int n = 0; n < 2; ++n) {
        for (int i = lane, j = 0; i < d; i += 32, ++j) {
            so[(size_t) (r0 + n) * d + i] = row[n][j];
        }
    }
}

// The delta-net state step with 4 state rows of a head in a wave: a row has 8 lanes, a lane holds d / 8 values of
// its row (at most 16), and the lanes of a row add up among themselves. After llama.cpp's gated_delta_net_cuda.
// Another order of sums than elb_gdn_steps, the same in both forms. STEP: so[t] gets the state after token t and
// the gates are worked out here as elb_gdn_gates does; else so[0] gets the state after the last token.
template <bool STEP>
__device__ inline void gdn_steps_c(const float * __restrict__ S, float * const * so, const float * __restrict__ qkv, int channels,
                                   const float * __restrict__ gates, const float * __restrict__ ba, const float * __restrict__ dt_bias,
                                   const float * __restrict__ a, int d, int k_heads, int v_heads, int n_tok, float * __restrict__ attn) {
    constexpr int V = 16;
    const int lane = threadIdx.x & 31;
    const int l = lane & 7;
    const int r = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5)) * 4 + (lane >> 3); // head * d + row
    if (r >= v_heads * d) {
        return;
    }
    const int h = r / d;
    const int n = d / 8;
    const float scale = 1.0f / sqrtf((float) d);
    float row[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        row[j] = j < n ? S[(size_t) r * d + j * 8 + l] : 0.0f;
    }
    for (int t = 0; t < n_tok; ++t) {
        const float * q = qkv + (size_t) t * channels;
        const float * qh = q + (size_t) (h % k_heads) * d;
        const float * kh = q + (size_t) (k_heads + h % k_heads) * d;
        const float * v = q + (size_t) 2 * k_heads * d;
        float beta, dec;
        if constexpr (STEP) {
            const float * bat = ba + (size_t) t * 2 * v_heads;
            const float alpha = bat[v_heads + h] + dt_bias[h];
            beta = sigmoidf(bat[h]);
            dec = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
        } else {
            beta = gates[(size_t) t * 2 * v_heads + h];
            dec = gates[(size_t) t * 2 * v_heads + v_heads + h];
        }
        float k[V], qq[V];
#pragma unroll
        for (int j = 0; j < V; ++j) {
            k[j] = j < n ? kh[j * 8 + l] : 0.0f;
            qq[j] = j < n ? qh[j * 8 + l] : 0.0f;
        }
        float sk = 0.0f;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            sk += row[j] * k[j];
        }
        for (int o = 4; o > 0; o >>= 1) {
            sk += __shfl_xor(sk, o);
        }
        const float delta = (v[r] - dec * sk) * beta;
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            row[j] = dec * row[j] + k[j] * delta;
            sq += row[j] * qq[j];
        }
        for (int o = 4; o > 0; o >>= 1) {
            sq += __shfl_xor(sq, o);
        }
        if (l == 0) {
            attn[(size_t) t * v_heads * d + r] = sq * scale;
        }
        if constexpr (STEP) {
#pragma unroll
            for (int j = 0; j < V; ++j) {
                if (j < n) {
                    so[t][(size_t) r * d + j * 8 + l] = row[j];
                }
            }
        }
    }
    if constexpr (!STEP) {
#pragma unroll
        for (int j = 0; j < V; ++j) {
            if (j < n) {
                so[0][(size_t) r * d + j * 8 + l] = row[j];
            }
        }
    }
}

// The arguments of elb_gdn_steps. d is a multiple of 8, at most 128; v_heads * d is a multiple of 4.
extern "C" __global__ void elb_gdn_steps_c(const float * S, float * so0, float * so1, float * so2, float * so3, const float * __restrict__ qkv,
                                           int channels, const float * __restrict__ ba, const float * __restrict__ dt_bias,
                                           const float * __restrict__ a, int d, int k_heads, int v_heads, int n_tok, float * __restrict__ attn) {
    float * const so[4] = {so0, so1, so2, so3};
    gdn_steps_c<true>(S, so, qkv, channels, nullptr, ba, dt_bias, a, d, k_heads, v_heads, n_tok, attn);
}

// The arguments of elb_gdn_steps_w2, for any number of tokens.
extern "C" __global__ void elb_gdn_steps_cw(const float * __restrict__ S, float * __restrict__ so, const float * __restrict__ qkv, int channels,
                                            const float * __restrict__ gates, int d, int k_heads, int v_heads, int n_tok, float * __restrict__ attn) {
    float * const o[1] = {so};
    gdn_steps_c<false>(S, o, qkv, channels, gates, nullptr, nullptr, nullptr, d, k_heads, v_heads, n_tok, attn);
}
