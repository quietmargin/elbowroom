// Device code of the engine. Compiled by build.rs into one code object and loaded with hipModuleLoadData.
// Every kernel is extern "C" so the host can find it by name. Each one has a typed wrapper in src/hip.rs:
// change a parameter list here and there together.
//
// The first part are plain kernels: one token, one job each. The faster forms of them come after.
// Kernels that use wave_sum / wave_max need 32 lanes per wave and a block size that is a multiple of 32.
#include <hip/hip_runtime.h>
#include <stdint.h>

static constexpr int Q8_BLK  = 34;  // f16 scale + 32 x int8
static constexpr int Q5K_BLK = 176; // 256 weights: f16 scale, f16 scale of the minimums, 12 bytes of scales and minimums, 32 of high bits, 128 low nibbles
static constexpr int Q6K_BLK = 210; // 256 weights: 128 low nibbles, 64 high bit pairs, 16 x int8 scales, f16 scale

__device__ inline float ld_f16(const uint8_t * p) {
    _Float16 h;
    __builtin_memcpy(&h, p, 2);
    return (float) h;
}

__device__ inline float wave_sum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o);
    }
    return v;
}

__device__ inline float wave_max(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor(v, o));
    }
    return v;
}

// Sum of v over all threads of the block. `part` is shared memory for one float per wave.
// Every thread of the block must call it, and at the same point.
__device__ inline float block_sum(float v, float * part) {
    v = wave_sum(v);
    if ((threadIdx.x & 31) == 0) {
        part[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float sum = 0.0f;
    for (unsigned w = 0; w < blockDim.x / 32; ++w) {
        sum += part[w];
    }
    // part is free for the next reduction once every thread has read it
    __syncthreads();
    return sum;
}

// Maximum of v over all threads of the block, same rules as block_sum.
__device__ inline float block_max(float v, float * part) {
    v = wave_max(v);
    if ((threadIdx.x & 31) == 0) {
        part[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float m = part[0];
    for (unsigned w = 1; w < blockDim.x / 32; ++w) {
        m = fmaxf(m, part[w]);
    }
    __syncthreads();
    return m;
}

__device__ inline int dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void elb_selftest_scale(const float * x, float * y, float a, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i];
    }
}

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

// Activations to Q8_0, as ggml does before a product with Q8_0 weights. One wave per block of 32 values.
// The scale goes through f16, as it does in ggml's block format.
extern "C" __global__ void elb_quant_q8_0(const float * __restrict__ x, int n_blk, int8_t * __restrict__ q, float * __restrict__ d) {
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= n_blk) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const float v = x[(size_t) b * 32 + lane];
    const float amax = wave_max(fabsf(v));
    q[(size_t) b * 32 + lane] = (int8_t) __builtin_rintf(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
    if (lane == 0) {
        d[b] = (float) (_Float16) (amax / 127.0f);
    }
}

// y[t][r] = scale * (W[r, :] . x[t]) for n_tok tokens, W is Q8_0 with n_in values per row, x is Q8_0 activations
// (xq, xd). Token t reads x at t * x_stride values and writes y at t * y_stride. Rows below silu_rows get SiLU
// after the scale. One wave per row and group of 4 tokens, which reads the row once; the block size must be 1024.
extern "C" __global__ void elb_mv_q8_0(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                       float * __restrict__ y, int n_in, int n_out, float scale, int silu_rows,
                                       int n_tok, int x_stride, int y_stride, int8_t * __restrict__ yq, float * __restrict__ yd) {
    // yq, yd, if given: y also as elb_quant_q8_0 writes it, for the blocks of 32 rows that are complete; y_stride is then a multiple of 32
    __shared__ float sh[4][32];
    const int lane = threadIdx.x & 31;
    const int blocks_per_group = (n_out + 31) / 32;
    const int t0 = (blockIdx.x / blocks_per_group) * 4;
    const int row = (blockIdx.x % blocks_per_group) * 32 + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nt = n_tok - t0 < 4 ? n_tok - t0 : 4;
    const int n_blk = n_in / 32;
    const uint8_t * wr = W + (size_t) row * n_blk * Q8_BLK;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < n_blk; b += 32) {
        const uint8_t * p = wr + (size_t) b * Q8_BLK;
        int w[8];
        __builtin_memcpy(w, p + 2, 32);
        const float wd = ld_f16(p);
        for (int t = 0; t < nt; ++t) {
            const size_t xo = (size_t) (t0 + t) * x_stride;
            int u[8];
            __builtin_memcpy(u, xq + xo + (size_t) b * 32, 32);
            int sumi = 0;
            for (int j = 0; j < 8; ++j) {
                sumi = dp4a(w[j], u[j], sumi);
            }
            acc[t] += wd * xd[xo / 32 + b] * (float) sumi;
        }
    }
    for (int t = 0; t < nt; ++t) {
        const float v = wave_sum(acc[t]) * scale;
        if (lane == 0) {
            const float o = row < silu_rows ? v * sigmoidf(v) : v;
            y[(size_t) (t0 + t) * y_stride + row] = o;
            sh[t][threadIdx.x >> 5] = o;
        }
    }
    const int row0 = (blockIdx.x % blocks_per_group) * 32;
    // no thread of a complete block has returned above
    if (yq && row0 + 32 <= n_out) {
        __syncthreads();
        const int t = threadIdx.x >> 5;
        if (t < nt) {
            const float o = sh[t][lane];
            const float amax = wave_max(fabsf(o));
            const size_t at = (size_t) (t0 + t) * y_stride + row0 + lane;
            yq[at] = (int8_t) __builtin_rintf(amax > 0.0f ? o * (127.0f / amax) : 0.0f);
            if (lane == 0) {
                yd[at >> 5] = (float) (_Float16) (amax / 127.0f);
            }
        }
    }
}

// y[i] = W[rows[i], :] . x for the n_rows rows listed; W is Q8_0 with n_in values per row, x is Q8_0 activations.
// One wave per row; the block size must be a multiple of 32.
extern "C" __global__ void elb_mv_q8_0_rows(const uint8_t * __restrict__ W, const int * __restrict__ rows, int n_rows,
                                            const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y, int n_in) {
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= n_rows) {
        return;
    }
    const int n_blk = n_in / 32;
    const uint8_t * wr = W + (size_t) rows[i] * n_blk * Q8_BLK;
    float acc = 0.0f;
    for (int b = lane; b < n_blk; b += 32) {
        const uint8_t * p = wr + (size_t) b * Q8_BLK;
        int w[8];
        int u[8];
        __builtin_memcpy(w, p + 2, 32);
        __builtin_memcpy(u, xq + (size_t) b * 32, 32);
        int sumi = 0;
        for (int j = 0; j < 8; ++j) {
            sumi = dp4a(w[j], u[j], sumi);
        }
        acc += ld_f16(p) * xd[b] * (float) sumi;
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[i] = acc;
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

// y[r] = W[r, :] . x for an f32 matrix. One wave per row; the block size must be 1024.
extern "C" __global__ void elb_mv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int n_in, int n_out,
                                      int n_tok) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_tok = (n_out + 31) / 32;
    const int t = blockIdx.x / blocks_per_tok;
    const int row = (blockIdx.x % blocks_per_tok) * 32 + (threadIdx.x >> 5);
    if (row >= n_out || t >= n_tok) {
        return;
    }
    const float * w = W + (size_t) row * n_in;
    const float * xt = x + (size_t) t * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        acc += w[i] * xt[i];
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[(size_t) t * n_out + row] = acc;
    }
}

// elb_mv_f32 for two matrices of one x in one launch: rows below r1 are W0's and go to y0, the others W1's to y1.
// The same bits as a launch each. The block size must be 1024.
extern "C" __global__ void elb_mv2_f32(const float * __restrict__ W0, const float * __restrict__ W1, const float * __restrict__ x, float * __restrict__ y0,
                                       float * __restrict__ y1, int n_in, int r1, int n_out, int n_tok) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_tok = (n_out + 31) / 32;
    const int t = blockIdx.x / blocks_per_tok;
    const int row = (blockIdx.x % blocks_per_tok) * 32 + (threadIdx.x >> 5);
    if (row >= n_out || t >= n_tok) {
        return;
    }
    const float * w = row < r1 ? W0 + (size_t) row * n_in : W1 + (size_t) (row - r1) * n_in;
    const float * xt = x + (size_t) t * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        acc += w[i] * xt[i];
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        if (row < r1) {
            y0[(size_t) t * r1 + row] = acc;
        } else {
            y1[(size_t) t * (n_out - r1) + row - r1] = acc;
        }
    }
}

// Expert routing: softmax over the n logits, the k most probable experts (ties to the lower index),
// their probabilities scaled to sum 1. One block of exactly n threads; n is a multiple of 32, at most 1024.
extern "C" __global__ void elb_route(const float * __restrict__ logits, int n, int k, int * __restrict__ ids, float * __restrict__ weights) {
    __shared__ float part[32];
    __shared__ float p[1024];
    __shared__ float sel[64];
    const int i = threadIdx.x;
    // one block per token
    logits += (size_t) blockIdx.x * n;
    ids += (size_t) blockIdx.x * k;
    weights += (size_t) blockIdx.x * k;
    const float m = block_max(logits[i], part);
    const float e = expf(logits[i] - m);
    const float sum = block_sum(e, part);
    p[i] = e / sum;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < n; ++j) {
        rank += p[j] > p[i] || (p[j] == p[i] && j < i);
    }
    if (rank < k) {
        ids[rank] = i;
        sel[rank] = p[i];
    }
    __syncthreads();
    if (i < k) {
        float chosen = 0.0f;
        for (int j = 0; j < k; ++j) {
            chosen += sel[j];
        }
        weights[i] = sel[i] / fmaxf(chosen, 6.103515625e-5f);
    }
}

// Activations to ggml's Q8_K, as ggml does before a product with K-quant weights: per block of 256 values
// one f32 scale that carries the sign of the largest value. One block of 256 threads per block of values.
extern "C" __global__ void elb_quant_q8_k(const float * __restrict__ x, int8_t * __restrict__ q, float * __restrict__ d) {
    __shared__ float part[32];
    const size_t base = (size_t) blockIdx.x * 256;
    const float v = x[base + threadIdx.x];
    const float amax = block_max(fabsf(v), part);
    // the first value that has the largest magnitude decides the sign
    const float first = -block_max(fabsf(v) == amax ? -(float) threadIdx.x : -1024.0f, part);
    const float max = x[base + (int) first];
    const float iscale = amax > 0.0f ? -127.0f / max : 0.0f;
    q[base + threadIdx.x] = (int8_t) fminf(127.0f, __builtin_rintf(iscale * v));
    if (threadIdx.x == 0) {
        d[blockIdx.x] = amax > 0.0f ? 1.0f / iscale : 0.0f;
    }
}

// The 16 consecutive Q6_K weights of one sub-block of a block, as 6-bit values, with their scale.
// `within` runs over the 16 sub-blocks in an order of its own; pos is where the weights sit in the block.
struct q6k_sub {
    int   v[4];
    float dsc;
    int   pos;
};

__device__ inline q6k_sub q6k_load16(const uint8_t * blk, int within) {
    const int half = within >> 3;       // 128 weights each
    const int qd   = (within & 7) >> 1; // quarter of the half: which 2 bits of qh and which nibble of ql
    const int lh   = (within & 1) * 16;
    int l[4], h[4];
    __builtin_memcpy(l, blk + half * 64 + lh + (qd & 1) * 32, 16);
    __builtin_memcpy(h, blk + 128 + half * 32 + lh, 16);
    q6k_sub r;
    for (int j = 0; j < 4; ++j) {
        const int lo = (qd >= 2 ? l[j] >> 4 : l[j]) & 0x0F0F0F0F;
        r.v[j] = lo | (((h[j] >> (2 * qd)) & 0x03030303) << 4);
    }
    r.dsc = ld_f16(blk + 208) * (float) (int8_t) blk[192 + half * 8 + (lh >> 4) + 2 * qd];
    r.pos = half * 128 + qd * 32 + lh;
    return r;
}

// uq points at the 256 quantized activations that face the block
__device__ inline float q6k_dot16(const q6k_sub & w, const int8_t * uq) {
    int u[4];
    __builtin_memcpy(u, uq + w.pos, 16);
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        sumi = dp4a(w.v[j], u[j], sumi);
        sumi = dp4a(0xE0E0E0E0, u[j], sumi); // the -32 of every weight
    }
    return w.dsc * (float) sumi;
}

// One Q6_K matrix of each distinct chosen expert times the Q8_K activation vectors of the selections that chose it.
// The experts sit in slots of slot_bytes each, per_chunk slots in each of the allocations `chunks` lists. `uniq` holds 5 ints per distinct expert: its slot, then the up to
// 4 selections that chose it, -1 after the last. The matrix starts mat_off bytes into a slot and has n_out rows
// of n_in values. y[sel * n_out + r] = W[r, :] . x[sel / x_div]: one x per selection (x_div = 1) or per token.
// One wave per (distinct expert, row), so a weight is loaded once however many tokens chose the expert.
// The block size must be 1024; the grid is n_uniq * ceil(n_out / 32) blocks.
extern "C" __global__ void elb_mv_q6_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes, size_t mat_off,
                                       const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div,
                                       int n_in, int n_out, float * __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_sel = (n_out + 31) / 32;
    const int row = (blockIdx.x % blocks_per_sel) * 32 + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    int e[5];
    __builtin_memcpy(e, uniq + (size_t) (blockIdx.x / blocks_per_sel) * 5, sizeof(e));
    // the end of a list that elb_plan made
    if (e[0] < 0) {
        return;
    }
    const int n_blk = n_in / 256;
    const uint8_t * w = chunks[e[0] / per_chunk] + (size_t) (e[0] % per_chunk) * slot_bytes + mat_off + (size_t) row * n_blk * Q6K_BLK;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = lane; s < n_in / 16; s += 32) {
        const int b = s >> 4;
        const q6k_sub sub = q6k_load16(w + (size_t) b * Q6K_BLK, s & 15);
        for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
            const size_t x = e[1 + j] / x_div;
            acc[j] += q6k_dot16(sub, xq + x * n_in + (size_t) b * 256) * xd[x * n_blk + b];
        }
    }
    for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
        const float sum = wave_sum(acc[j]);
        if (lane == 0) {
            y[(size_t) e[1 + j] * n_out + row] = sum;
        }
    }
}

// elb_mv_q6_k for two matrices of the same shape that take the same x, the second `mat_bytes` after the first:
// ya from the first, yb from the second. An activation is loaded once for both.
extern "C" __global__ void elb_mv2_q6_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes, size_t mat_bytes,
                                        const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div,
                                        int n_in, int n_out, float * __restrict__ ya, float * __restrict__ yb) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_sel = (n_out + 31) / 32;
    const int row = (blockIdx.x % blocks_per_sel) * 32 + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    int e[5];
    __builtin_memcpy(e, uniq + (size_t) (blockIdx.x / blocks_per_sel) * 5, sizeof(e));
    if (e[0] < 0) {
        return;
    }
    const int n_blk = n_in / 256;
    const uint8_t * w = chunks[e[0] / per_chunk] + (size_t) (e[0] % per_chunk) * slot_bytes + (size_t) row * n_blk * Q6K_BLK;
    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = lane; s < n_in / 16; s += 32) {
        const int b = s >> 4;
        const q6k_sub sub_a = q6k_load16(w + (size_t) b * Q6K_BLK, s & 15);
        const q6k_sub sub_b = q6k_load16(w + mat_bytes + (size_t) b * Q6K_BLK, s & 15);
        for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
            const size_t x = e[1 + j] / x_div;
            const int8_t * uq = xq + x * n_in + (size_t) b * 256;
            const float ud = xd[x * n_blk + b];
            acc_a[j] += q6k_dot16(sub_a, uq) * ud;
            acc_b[j] += q6k_dot16(sub_b, uq) * ud;
        }
    }
    for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
        const float sum_a = wave_sum(acc_a[j]);
        const float sum_b = wave_sum(acc_b[j]);
        if (lane == 0) {
            ya[(size_t) e[1 + j] * n_out + row] = sum_a;
            yb[(size_t) e[1 + j] * n_out + row] = sum_b;
        }
    }
}

// The same product as elb_mv_q6_k for experts stored as Q8_0, with Q8_0 activations.
extern "C" __global__ void elb_mv_q8_0_sel(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ slots, size_t slot_bytes, size_t mat_off,
                                           const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div,
                                           int n_in, int n_out, float * __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_sel = (n_out + 31) / 32;
    const int sel = blockIdx.x / blocks_per_sel;
    const int row = (blockIdx.x % blocks_per_sel) * 32 + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int n_blk = n_in / 32;
    const uint8_t * wr = chunks[slots[sel] / per_chunk] + (size_t) (slots[sel] % per_chunk) * slot_bytes + mat_off + (size_t) row * n_blk * Q8_BLK;
    const int8_t * uq = xq + (size_t) (sel / x_div) * n_in;
    const float * ud = xd + (size_t) (sel / x_div) * n_blk;
    float acc = 0.0f;
    for (int b = lane; b < n_blk; b += 32) {
        const uint8_t * p = wr + (size_t) b * Q8_BLK;
        int w[8];
        int u[8];
        __builtin_memcpy(w, p + 2, 32);
        __builtin_memcpy(u, uq + (size_t) b * 32, 32);
        int sumi = 0;
        for (int j = 0; j < 8; ++j) {
            sumi = dp4a(w[j], u[j], sumi);
        }
        acc += ld_f16(p) * ud[b] * (float) sumi;
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[(size_t) sel * n_out + row] = acc;
    }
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

struct elb_u128 {
    uint64_t lo, hi;
};

// Copies n chunks of chunk16 * 16 bytes from pinned host memory into device memory: chunk m from
// src + src_off[m] * 16 to the device address dst[m]. Blocks m * blocks_per_chunk and on stride over chunk m,
// four loads in flight per thread before the stores.
extern "C" __global__ void elb_fetch(const elb_u128 * __restrict__ src, const uint64_t * __restrict__ src_off,
                                     elb_u128 * const * __restrict__ dst, size_t chunk16, int blocks_per_chunk, const int * __restrict__ count) {
    const int m = blockIdx.x / blocks_per_chunk;
    // count, if given: how many of the chunks the lists hold
    if (count && m >= *count) {
        return;
    }
    const elb_u128 * s = src + src_off[m];
    elb_u128 * d = dst[m];
    const size_t stride = (size_t) blocks_per_chunk * blockDim.x;
    size_t i = (size_t) (blockIdx.x % blocks_per_chunk) * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < chunk16; i += 4 * stride) {
        const elb_u128 a = s[i], b = s[i + stride], c = s[i + 2 * stride], e = s[i + 3 * stride];
        d[i] = a;
        d[i + stride] = b;
        d[i + 2 * stride] = c;
        d[i + 3 * stride] = e;
    }
    for (; i < chunk16; i += stride) {
        d[i] = s[i];
    }
}

// Where the experts that elb_route chose are in the bank, with no word from the host. ids are the n_sel choices
// of a layer whose keys start at key0. slot_tab[key] is the slot of an expert or -1, key_tab[slot] the key in a
// slot or -1. An expert that is not in the bank takes the next slot of `victims` (a ring, *cursor the next
// entry, set to its start first with restart) that holds no expert of these choices; a elb_fetch after this
// kernel copies it there from pinned host memory, where the record of a key starts at key * slot16 * 16 bytes:
// its lists are src_off and dst, and *n_fetch the count. Writes slots[sel], the list elb_mv_q6_k takes (n_sel
// entries, a slot of -1 after the last used one), and log: the count of copies, then (expert, slot) of each. A
// count of -2: no slot was free. The count is written last. One block of 64 threads; n_sel <= 64.
// held and brought, if given: the entries of uniq again in two lists of the same form, the experts that were in
// the bank and the ones the fetch copies, so that the products of the first need not wait for the fetch.
extern "C" __global__ void elb_plan(const int * __restrict__ ids, int n_sel, int key0, int n_expert, int * __restrict__ slot_tab,
                                    int * __restrict__ key_tab, const int * __restrict__ victims, int n_victims, int * __restrict__ cursor,
                                    int * __restrict__ slots, int * __restrict__ uniq, int * __restrict__ log,
                                    uint64_t * __restrict__ src_off, uint64_t * __restrict__ dst, int * __restrict__ n_fetch,
                                    const uint64_t * __restrict__ chunks, int per_chunk, size_t slot16, int * __restrict__ held,
                                    int * __restrict__ brought, int restart) {
    __shared__ int sid[64];
    __shared__ int sslot[64];
    __shared__ int first[64];
    __shared__ int in_bank[64];
    __shared__ int n_miss;
    const int i = threadIdx.x;
    if (i < n_sel) {
        sid[i] = ids[i];
        sslot[i] = slot_tab[key0 + ids[i]];
        in_bank[i] = sslot[i] >= 0;
    }
    __syncthreads();
    if (i == 0) {
        int nm = 0;
        bool full = false;
        if (restart) {
            *cursor = 0;
        }
        for (int s = 0; s < n_sel; ++s) {
            if (sslot[s] >= 0) {
                continue;
            }
            // a choice before this one may have brought the expert in
            int slot = -1;
            for (int j = 0; j < s; ++j) {
                if (sid[j] == sid[s]) {
                    slot = sslot[j];
                    break;
                }
            }
            if (slot < 0) {
                int c = *cursor;
                for (int tries = 0; tries < n_victims && slot < 0; ++tries) {
                    const int v = victims[c];
                    c = c + 1 < n_victims ? c + 1 : 0;
                    const int kv = key_tab[v];
                    bool used = false;
                    if (kv >= key0 && kv < key0 + n_expert) {
                        for (int j = 0; j < n_sel; ++j) {
                            used |= sid[j] == kv - key0;
                        }
                    }
                    if (!used) {
                        slot = v;
                        if (kv >= 0) {
                            slot_tab[kv] = -1;
                        }
                    }
                }
                *cursor = c;
                if (slot < 0) {
                    full = true;
                    break;
                }
                key_tab[slot] = key0 + sid[s];
                slot_tab[key0 + sid[s]] = slot;
                src_off[nm] = (uint64_t) (key0 + sid[s]) * slot16;
                dst[nm] = chunks[slot / per_chunk] + (uint64_t) (slot % per_chunk) * slot16 * 16;
                log[1 + 2 * nm] = sid[s];
                log[2 + 2 * nm] = slot;
                ++nm;
            }
            sslot[s] = slot;
        }
        n_miss = full ? -2 : nm;
        *n_fetch = full ? 0 : nm;
    }
    __syncthreads();
    if (i < n_sel) {
        int f = 1;
        for (int j = 0; j < i; ++j) {
            f &= sslot[j] != sslot[i];
        }
        first[i] = f;
    }
    __syncthreads();
    if (i < n_sel) {
        slots[i] = sslot[i];
        int n_first = 0;
        int rank = 0;
        int n_held = 0;
        int rank_held = 0;
        for (int j = 0; j < n_sel; ++j) {
            n_first += first[j];
            rank += j < i ? first[j] : 0;
            n_held += first[j] & in_bank[j];
            rank_held += j < i ? first[j] & in_bank[j] : 0;
        }
        if (first[i]) {
            int e[5] = {sslot[i], i, -1, -1, -1};
            int n = 2;
            for (int j = i + 1; j < n_sel && n < 5; ++j) {
                if (sslot[j] == sslot[i]) {
                    e[n++] = j;
                }
            }
            __builtin_memcpy(uniq + (size_t) rank * 5, e, sizeof(e));
            if (held) {
                int * part = in_bank[i] ? held + (size_t) rank_held * 5 : brought + (size_t) (rank - rank_held) * 5;
                __builtin_memcpy(part, e, sizeof(e));
            }
        }
        if (i >= n_first) {
            uniq[(size_t) i * 5] = -1;
        }
        if (held && i >= n_held) {
            held[(size_t) i * 5] = -1;
        }
        if (held && i >= n_first - n_held) {
            brought[(size_t) i * 5] = -1;
        }
    }
    __syncthreads();
    if (i == 0) {
        log[0] = n_miss;
    }
}

// out = silu(gate) * up, as floats and as elb_quant_q8_k writes it; one block per 256 values
extern "C" __global__ void elb_swiglu_q8_k(const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ out,
                                           int8_t * __restrict__ q, float * __restrict__ d) {
    __shared__ float part[32];
    __shared__ float vals[256];
    const size_t base = (size_t) blockIdx.x * 256;
    const float g = gate[base + threadIdx.x];
    const float v = g * sigmoidf(g) * up[base + threadIdx.x];
    out[base + threadIdx.x] = v;
    vals[threadIdx.x] = v;
    const float amax = block_max(fabsf(v), part);
    const float first = -block_max(fabsf(v) == amax ? -(float) threadIdx.x : -1024.0f, part);
    const float max = vals[(int) first];
    const float iscale = amax > 0.0f ? -127.0f / max : 0.0f;
    q[base + threadIdx.x] = (int8_t) fminf(127.0f, __builtin_rintf(iscale * v));
    if (threadIdx.x == 0) {
        d[blockIdx.x] = amax > 0.0f ? 1.0f / iscale : 0.0f;
    }
}

// out = silu(gate) * up, as floats and as elb_quant_q8_0 writes it; n is a multiple of 32
extern "C" __global__ void elb_swiglu_q8_0(const float * __restrict__ gate, const float * __restrict__ up, int n, float * __restrict__ out,
                                           int8_t * __restrict__ q, float * __restrict__ d) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n) {
        return;
    }
    const float v = gate[i] * sigmoidf(gate[i]) * up[i];
    out[i] = v;
    const float amax = wave_max(fabsf(v));
    q[i] = (int8_t) __builtin_rintf(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
    if ((threadIdx.x & 31) == 0) {
        d[i >> 5] = (float) (_Float16) (amax / 127.0f);
    }
}

// moe_out = sum over the k chosen experts of weights[s] * down[s]; out = moe_out + sigmoid(*shared_gate) * shexp
extern "C" __global__ void elb_ffn_sum(const float * __restrict__ down, const float * __restrict__ weights, const float * __restrict__ shexp,
                                       const float * __restrict__ shared_gate, int k, int n, int n_tok, float * __restrict__ moe_out, float * __restrict__ out) {
    // down is [n_tok][k][n], weights [n_tok][k], shared_gate [n_tok], the rest [n_tok][n]; the grid covers the tokens
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = at / n;
    const int i = at % n;
    if (tok >= n_tok) {
        return;
    }
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        acc += weights[tok * k + s] * down[((size_t) tok * k + s) * n + i];
    }
    moe_out[at] = acc;
    out[at] = acc + sigmoidf(shared_gate[tok]) * shexp[at];
}

__device__ inline float ld_f16(const uint16_t * p) {
    return ld_f16((const uint8_t *) p);
}

__device__ inline void st_f16(uint16_t * p, float v) {
    const _Float16 h = (_Float16) v;
    __builtin_memcpy(p, &h, 2);
}

// y[r] = W[r, :] . x for a BF16 matrix; x is rounded to BF16 first, as ggml does.
// One wave per row; the block size must be 1024.
extern "C" __global__ void elb_mv_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int n_in, int n_out) {
    // x is [tokens][n_in], y is [tokens][n_out]; the grid covers the tokens
    const int lane = threadIdx.x & 31;
    const int per_tok = (n_out + 31) / 32;
    const int row = (blockIdx.x % per_tok) * 32 + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    x += (size_t) (blockIdx.x / per_tok) * n_in;
    y += (size_t) (blockIdx.x / per_tok) * n_out;
    const uint16_t * w = W + (size_t) row * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        const uint32_t u = __builtin_bit_cast(uint32_t, x[i]);
        const uint32_t xr = ((u + (0x7fff + ((u >> 16) & 1))) >> 16) << 16; // round to nearest, ties to even
        acc += __builtin_bit_cast(float, (uint32_t) w[i] << 16) * __builtin_bit_cast(float, xr);
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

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

// elb_mv_q8_0 for many tokens: a wave holds the weights of R rows and goes through `chunk` tokens with them, so
// a row is read once per chunk and a token's values once per R rows. NB is the most blocks of a row a lane holds,
// n_in <= NB * 1024. Every sum is taken as elb_mv_q8_0 takes it. The block size must be 1024.
template <int NB, int R>
__device__ inline void mvw_q8_0(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y,
                                int n_in, int n_out, float scale, int silu_rows, int n_tok, int x_stride, int y_stride, int chunk) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_group = (n_out + 32 * R - 1) / (32 * R);
    const int t0 = (blockIdx.x / blocks_per_group) * chunk;
    const int row0 = ((blockIdx.x % blocks_per_group) * 32 + (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) {
        return;
    }
    const int t1 = t0 + chunk < n_tok ? t0 + chunk : n_tok;
    const int n_blk = n_in / 32;
    int   w[R][NB][8];
    float wd[R][NB];
    for (int r = 0; r < R; ++r) {
        // a row past the last one reads the last one again and writes nothing
        const int row = row0 + r < n_out ? row0 + r : n_out - 1;
        const uint8_t * wr = W + (size_t) row * n_blk * Q8_BLK;
        for (int i = 0; i < NB; ++i) {
            const int b = lane + 32 * i;
            if (b < n_blk) {
                __builtin_memcpy(w[r][i], wr + (size_t) b * Q8_BLK + 2, 32);
                wd[r][i] = ld_f16(wr + (size_t) b * Q8_BLK);
            }
        }
    }
    for (int t = t0; t < t1; ++t) {
        const size_t xo = (size_t) t * x_stride;
        float acc[R];
        for (int r = 0; r < R; ++r) {
            acc[r] = 0.0f;
        }
        for (int i = 0; i < NB; ++i) {
            const int b = lane + 32 * i;
            if (b < n_blk) {
                int u[8];
                __builtin_memcpy(u, xq + xo + (size_t) b * 32, 32);
                const float ud = xd[xo / 32 + b];
                for (int r = 0; r < R; ++r) {
                    int sumi = 0;
                    for (int j = 0; j < 8; ++j) {
                        sumi = dp4a(w[r][i][j], u[j], sumi);
                    }
                    acc[r] += wd[r][i] * ud * (float) sumi;
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            const float v = wave_sum(acc[r]) * scale;
            const int row = row0 + r;
            if (lane == 0 && row < n_out) {
                y[(size_t) t * y_stride + row] = row < silu_rows ? v * sigmoidf(v) : v;
            }
        }
    }
}

#define ELBOW_MVW(NB, R)                                                                                                                                \
    extern "C" __global__ void elb_mvw##NB##r##R##_q8_0(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, \
                                                        float * __restrict__ y, int n_in, int n_out, float scale, int silu_rows, int n_tok,           \
                                                        int x_stride, int y_stride, int chunk) {                                                      \
        mvw_q8_0<NB, R>(W, xq, xd, y, n_in, n_out, scale, silu_rows, n_tok, x_stride, y_stride, chunk);                                               \
    }
ELBOW_MVW(1, 1) ELBOW_MVW(1, 2) ELBOW_MVW(1, 4)
ELBOW_MVW(2, 1) ELBOW_MVW(2, 2) ELBOW_MVW(2, 4)
ELBOW_MVW(4, 1) ELBOW_MVW(4, 2) ELBOW_MVW(4, 4)
ELBOW_MVW(8, 1) ELBOW_MVW(8, 2)
#undef ELBOW_MVW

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

// elb_mv_q6_k and elb_mv2_q6_k for many tokens: a wave holds the weights of R rows of an expert (of NM matrices,
// the second mat_bytes after the first) and goes through every selection that chose the expert, so a weight is
// read once per expert. addr[e] is where expert e starts on the device, span[2 * e] the first of its entries in
// sels and span[2 * e + 1] their count. NS is the most groups of 16 weights of a row a lane holds, n_in <= NS * 512.
// x and y as in elb_mv_q6_k. Every sum is taken as elb_mv_q6_k takes it. The block size must be 1024; the grid is
// n_uniq * ceil(n_out / (32 * R)) blocks.
template <int NS, int R, int NM>
__device__ inline void mvw_q6_k(const uint64_t * __restrict__ addr, const int * __restrict__ span, const int * __restrict__ sels, size_t mat_off,
                                size_t mat_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in, int n_out,
                                float * __restrict__ ya, float * __restrict__ yb) {
    const int lane = threadIdx.x & 31;
    const int blocks_per_exp = (n_out + 32 * R - 1) / (32 * R);
    const int e = blockIdx.x / blocks_per_exp;
    const int row0 = ((blockIdx.x % blocks_per_exp) * 32 + (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) {
        return;
    }
    const int n_blk = n_in / 256;
    const int n_sub = n_in / 16;
    const uint8_t * base = (const uint8_t *) addr[e] + mat_off;
    q6k_sub w[NM][R][NS];
    for (int m = 0; m < NM; ++m) {
        for (int r = 0; r < R; ++r) {
            // a row past the last one reads the last one again and writes nothing
            const int row = row0 + r < n_out ? row0 + r : n_out - 1;
            const uint8_t * wr = base + (size_t) m * mat_bytes + (size_t) row * n_blk * Q6K_BLK;
            for (int i = 0; i < NS; ++i) {
                const int s = lane + 32 * i;
                if (s < n_sub) {
                    w[m][r][i] = q6k_load16(wr + (size_t) (s >> 4) * Q6K_BLK, s & 15);
                }
            }
        }
    }
    const int first = span[2 * e];
    const int count = span[2 * e + 1];
    for (int c = 0; c < count; ++c) {
        const int sel = sels[first + c];
        const size_t x = sel / x_div;
        float acc[NM][R];
        for (int m = 0; m < NM; ++m) {
            for (int r = 0; r < R; ++r) {
                acc[m][r] = 0.0f;
            }
        }
        for (int i = 0; i < NS; ++i) {
            const int s = lane + 32 * i;
            if (s < n_sub) {
                const int b = s >> 4;
                const int8_t * uq = xq + x * n_in + (size_t) b * 256;
                const float ud = xd[x * n_blk + b];
                for (int m = 0; m < NM; ++m) {
                    for (int r = 0; r < R; ++r) {
                        acc[m][r] += q6k_dot16(w[m][r][i], uq) * ud;
                    }
                }
            }
        }
        for (int m = 0; m < NM; ++m) {
            for (int r = 0; r < R; ++r) {
                const float sum = wave_sum(acc[m][r]);
                if (lane == 0 && row0 + r < n_out) {
                    (m == 0 ? ya : yb)[(size_t) sel * n_out + row0 + r] = sum;
                }
            }
        }
    }
}

#define ELBOW_MVW_Q6(NS, R, NM)                                                                                                                       \
    extern "C" __global__ void elb_mvw##NM##_q6_k_s##NS##r##R(const uint64_t * __restrict__ addr, const int * __restrict__ span,                      \
                                                             const int * __restrict__ sels, size_t mat_off, size_t mat_bytes,                        \
                                                             const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in,     \
                                                             int n_out, float * __restrict__ ya, float * __restrict__ yb) {                          \
        mvw_q6_k<NS, R, NM>(addr, span, sels, mat_off, mat_bytes, xq, xd, x_div, n_in, n_out, ya, yb);                                               \
    }
ELBOW_MVW_Q6(4, 1, 2) ELBOW_MVW_Q6(4, 2, 2)
ELBOW_MVW_Q6(1, 1, 1) ELBOW_MVW_Q6(1, 2, 1) ELBOW_MVW_Q6(1, 4, 1)
#undef ELBOW_MVW_Q6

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

// xd of n_tok tokens, n_blk scales each at a stride of `stride` floats, as out[b * n_tok + t]: the form
// elb_mvt*_q8_0 reads. Blocks of 256 threads over n_blk * n_tok values.
extern "C" __global__ void elb_xd_t(const float * __restrict__ xd, int stride, int n_blk, int n_tok, float * __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n_blk * n_tok) {
        out[i] = xd[(size_t) (i % n_tok) * stride + i / n_tok];
    }
}

// elb_mvw*_q8_0 with the integer matrix instruction, which multiplies 16 rows with 16 tokens over 16 values at
// once. A wave has 16 rows; per slice of the row it holds their weights in registers and goes through `chunk`
// groups of 16 tokens. Every sum is taken as elb_mv_q8_0 takes it: a lane of that kernel adds the blocks l, l + 32,
// ... (a leaf here), and wave_sum adds the lanes as a tree that pairs l with l + 16 first and odd with even last.
// A slice is M leaves that are a whole branch of that tree; the branches meet through `part`, which keeps
// log2(slices) floats per result between slices: [level][n_out / 16][groups of n_tok][256]. NBV is the blocks of
// a leaf: n_in / 1024, at least 1. xdt is the token scales as elb_xd_t writes them, 16 floats longer than that.
// n_out is a multiple of 16, n_in / 32 a power of two from 8. The block size must be 1024; the grid is
// ceil(n_out / 512) * ceil(ceil(n_tok / 16) / chunk) blocks.
typedef int elb_v2i __attribute__((ext_vector_type(2)));
typedef int elb_v8i __attribute__((ext_vector_type(8)));

template <int NBV, int M>
__device__ inline void mvt_q8_0(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xdt, float * __restrict__ y,
                                float * __restrict__ part, int n_in, int n_out, float scale, int silu_rows, int n_tok, int x_stride, int y_stride,
                                int chunk) {
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int n_rg = n_out / 16;
    const int bpg = (n_rg + 31) / 32;
    const int rg = (blockIdx.x % bpg) * 32 + (threadIdx.x >> 5);
    if (rg >= n_rg) {
        return;
    }
    const int row = rg * 16 + col;
    const int n_blk = n_in / 32;
    const int n_leaf = n_blk / NBV;
    const int bits = __builtin_ctz(n_leaf);
    const int n_slice = n_leaf / M;
    const int n_tg = (n_tok + 15) / 16;
    const int tg0 = (blockIdx.x / bpg) * chunk;
    const int tg1 = tg0 + chunk < n_tg ? tg0 + chunk : n_tg;
    const size_t plane = (size_t) n_rg * n_tg * 256;
    const uint8_t * wr = W + (size_t) row * n_blk * Q8_BLK;
    for (int j = 0; j < n_slice; ++j) {
        elb_v2i w0[M][NBV], w1[M][NBV];
        float wd[M][NBV];
        int blk[M];
        for (int i = 0; i < M; ++i) {
            blk[i] = (int) (__builtin_bitreverse32((unsigned) (j * M + i)) >> (32 - bits));
            for (int n = 0; n < NBV; ++n) {
                const uint8_t * p = wr + (size_t) (blk[i] + 32 * n) * Q8_BLK;
                wd[i][n] = ld_f16(p);
                __builtin_memcpy(&w0[i][n], p + 2 + half * 8, 8);
                __builtin_memcpy(&w1[i][n], p + 18 + half * 8, 8);
            }
        }
        for (int tg = tg0; tg < tg1; ++tg) {
            // the token whose values this lane gives, and the 8 tokens its results are for
            const int tc = tg * 16 + col < n_tok ? tg * 16 + col : n_tok - 1;
            const int8_t * xb = xq + (size_t) tc * x_stride + half * 8;
            const float * ud = xdt + tg * 16 + half * 8;
            float st[6][8];
            float cur[8];
            for (int i = 0; i < M; ++i) {
                for (int q = 0; q < 8; ++q) {
                    cur[q] = 0.0f;
                }
                for (int n = 0; n < NBV; ++n) {
                    const int b = blk[i] + 32 * n;
                    elb_v2i a0, a1;
                    __builtin_memcpy(&a0, xb + (size_t) b * 32, 8);
                    __builtin_memcpy(&a1, xb + (size_t) b * 32 + 16, 8);
                    elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, w0[i][n], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, w1[i][n], c, false);
                    for (int q = 0; q < 8; ++q) {
                        cur[q] += wd[i][n] * ud[(size_t) b * n_tok + q] * (float) c[q];
                    }
                }
                for (int lev = 0; (i >> lev) & 1; ++lev) {
                    for (int q = 0; q < 8; ++q) {
                        cur[q] = st[lev][q] + cur[q];
                    }
                }
                const int at = __builtin_ctz(~(unsigned) i);
                for (int q = 0; q < 8; ++q) {
                    st[at][q] = cur[q];
                }
            }
            float * pp = part + (((size_t) rg * n_tg + tg) * 32 + lane) * 8;
            int lev = 0;
            for (; (j >> lev) & 1; ++lev) {
                for (int q = 0; q < 8; ++q) {
                    cur[q] = pp[lev * plane + q] + cur[q];
                }
            }
            if (j + 1 < n_slice) {
                for (int q = 0; q < 8; ++q) {
                    pp[lev * plane + q] = cur[q];
                }
            } else {
                for (int q = 0; q < 8; ++q) {
                    const int t = tg * 16 + half * 8 + q;
                    if (t < n_tok) {
                        const float v = cur[q] * scale;
                        y[(size_t) t * y_stride + row] = row < silu_rows ? v * sigmoidf(v) : v;
                    }
                }
            }
        }
    }
}

#define ELBOW_MVT(NBV, M)                                                                                                                               \
    extern "C" __global__ void elb_mvt##NBV##m##M##_q8_0(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xdt, \
                                                         float * __restrict__ y, float * __restrict__ part, int n_in, int n_out, float scale,         \
                                                         int silu_rows, int n_tok, int x_stride, int y_stride, int chunk) {                           \
        mvt_q8_0<NBV, M>(W, xq, xdt, y, part, n_in, n_out, scale, silu_rows, n_tok, x_stride, y_stride, chunk);                                        \
    }
ELBOW_MVT(1, 8) ELBOW_MVT(1, 16) ELBOW_MVT(2, 8) ELBOW_MVT(4, 4)
#undef ELBOW_MVT

// 8 of the 16 weights of a sub-block (the first 8 or the last 8) less their 32, as signed bytes
__device__ inline elb_v2i q6k_load8s(const uint8_t * blk, int within, int h8) {
    const int half = within >> 3;
    const int qd   = (within & 7) >> 1;
    const int lh   = (within & 1) * 16;
    int l[2], h[2];
    __builtin_memcpy(l, blk + half * 64 + lh + (qd & 1) * 32 + h8 * 8, 8);
    __builtin_memcpy(h, blk + 128 + half * 32 + lh + h8 * 8, 8);
    elb_v2i r;
    for (int j = 0; j < 2; ++j) {
        const int lo = (qd >= 2 ? l[j] >> 4 : l[j]) & 0x0F0F0F0F;
        const int s  = (lo | (((h[j] >> (2 * qd)) & 0x03030303) << 4)) ^ 0x20202020;
        r[j] = s | ((s & 0x20202020) << 1) | ((s & 0x20202020) << 2);
    }
    return r;
}

// The sum of 2^LEV leaves from k0 on, as a tree that pairs neighbours first.
template <int LEV, typename F>
__device__ __attribute__((always_inline)) inline void elb_tree_sum(int k0, F & leaf, float (&out)[8]) {
    if constexpr (LEV == 0) {
        leaf(k0, out);
    } else {
        float a[8], b[8];
        elb_tree_sum<LEV - 1, F>(k0, leaf, a);
        elb_tree_sum<LEV - 1, F>(k0 + (1 << (LEV - 1)), leaf, b);
        for (int q = 0; q < 8; ++q) {
            out[q] = a[q] + b[q];
        }
    }
}

// elb_mvw1_q6_k for rows of 512 values and one x per selection, with the integer matrix instruction: 16 rows
// with 16 selections over a sub-block of 16 weights at once. A wave has 16 rows of an expert; it holds half of
// their weights in registers, goes through the expert's groups of 16 selections, then does the same for the
// other half. Every sum is taken as elb_mv_q6_k takes it: a lane of that kernel has one sub-block (a leaf here)
// and wave_sum adds the lanes as a tree that pairs l with l + 16 first; a half is a branch of that tree, and the
// first half's sums wait in part: [group][n_out / 16][256]. work has 4 ints per entry: the expert (its place in
// addr and span), its first group, the group after the last (at most 16 groups), and the first group's place in
// part. n_out is a multiple of 512. The block size must be 1024; the grid is n_work * n_out / 512 blocks.
extern "C" __global__ void elb_mvs_q6_k(const uint64_t * __restrict__ addr, const int * __restrict__ span, const int * __restrict__ sels,
                                        const int * __restrict__ work, size_t mat_off, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                        int n_out, float * __restrict__ y, float * __restrict__ part) {
    __shared__ float s_ud[16 * 2 * 16];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int bpe = n_out / 512;
    const int * wk = work + (size_t) (blockIdx.x / bpe) * 4;
    const int rg = (blockIdx.x % bpe) * 32 + (threadIdx.x >> 5);
    const int row = rg * 16 + col;
    const uint8_t * wr = (const uint8_t *) addr[wk[0]] + mat_off + (size_t) row * 2 * Q6K_BLK;
    const int first = span[2 * wk[0]];
    const int count = span[2 * wk[0] + 1];
    // the selections' scales as [group][block][selection]; a selection past the last is the last
    if ((int) threadIdx.x < (wk[2] - wk[1]) * 32) {
        const int c = (wk[1] + (threadIdx.x >> 5)) * 16 + col;
        s_ud[threadIdx.x] = xd[(size_t) sels[first + (c < count ? c : count - 1)] * 2 + half];
    }
    __syncthreads();
#pragma clang loop unroll(disable)
    for (int j = 0; j < 2; ++j) {
        elb_v2i w[16];
        float dsc[16];
        int pos[16];
        for (int i = 0; i < 16; ++i) {
            const int l = (int) (__builtin_bitreverse32((unsigned) (j * 16 + i)) >> 27);
            const uint8_t * blk = wr + (size_t) (l >> 4) * Q6K_BLK;
            const int within = l & 15, qd = (within & 7) >> 1;
            w[i] = q6k_load8s(blk, within, half);
            dsc[i] = ld_f16(blk + 208) * (float) (int8_t) blk[192 + (within >> 3) * 8 + (within & 1) + 2 * qd];
            pos[i] = (l >> 4) * 256 + (within >> 3) * 128 + qd * 32 + (within & 1) * 16;
        }
#pragma clang loop unroll(disable)
        for (int g = wk[1]; g < wk[2]; ++g) {
            const int tc = g * 16 + col < count ? g * 16 + col : count - 1;
            const int8_t * xb = xq + (size_t) sels[first + tc] * 512 + half * 8;
            const float * ud = s_ud + (g - wk[1]) * 32 + half * 8;
            auto leaf = [&](int i, float (&cur)[8]) __attribute__((always_inline)) {
                elb_v2i a;
                __builtin_memcpy(&a, xb + pos[i], 8);
                elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, w[i], c, false);
                for (int q = 0; q < 8; ++q) {
                    cur[q] = 0.0f;
                    cur[q] += (dsc[i] * (float) c[q]) * ud[(pos[i] >> 8) * 16 + q];
                }
            };
            float cur[8];
            elb_tree_sum<4>(0, leaf, cur);
            float * pp = part + ((((size_t) wk[3] + g - wk[1]) * (n_out / 16) + rg) * 32 + lane) * 8;
            if (j == 0) {
                for (int q = 0; q < 8; ++q) {
                    pp[q] = cur[q];
                }
            } else {
                for (int q = 0; q < 8; ++q) {
                    const int c = g * 16 + half * 8 + q;
                    if (c < count) {
                        y[(size_t) sels[first + c] * n_out + row] = pp[q] + cur[q];
                    }
                }
            }
        }
    }
}

// elb_mv_f32 for many tokens, the same bits: a wave has 4 rows and 8 tokens, so it loads 12 values for 32 products.
// The tiling in both directions is after rocBLAS's kernels. n_out is a multiple of 4. The block size must be 1024;
// the grid is ceil(n_tok / 8) * ceil(n_out / 128).
extern "C" __global__ void elb_mvt48_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int n_in, int n_out,
                                         int n_tok) {
    const int lane = threadIdx.x & 31;
    const int per = (n_out + 127) / 128;
    const int t0 = (blockIdx.x / per) * 8;
    const int row = ((blockIdx.x % per) * 32 + (threadIdx.x >> 5)) * 4;
    if (row >= n_out) {
        return;
    }
    const float * w = W + (size_t) row * n_in;
    const int nt = n_tok - t0 < 8 ? n_tok - t0 : 8;
    float acc[4][8] = {};
    for (int i = lane; i < n_in; i += 32) {
        float xv[8];
        for (int j = 0; j < 8; ++j) {
            // a token past the last is the last
            xv[j] = x[(size_t) (t0 + (j < nt ? j : nt - 1)) * n_in + i];
        }
        for (int r = 0; r < 4; ++r) {
            const float wv = w[(size_t) r * n_in + i];
            for (int j = 0; j < 8; ++j) {
                acc[r][j] += wv * xv[j];
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < 8; ++j) {
            const float sum = wave_sum(acc[r][j]);
            if (lane == 0 && j < nt) {
                y[(size_t) (t0 + j) * n_out + row + r] = sum;
            }
        }
    }
}

typedef short elb_v8s __attribute__((ext_vector_type(8)));
typedef float elb_v8f __attribute__((ext_vector_type(8)));
typedef unsigned elb_v8u __attribute__((ext_vector_type(8)));

// out = x rounded to BF16, to nearest with ties to even. One thread per value.
extern "C" __global__ void elb_to_bf16(const float * __restrict__ x, uint16_t * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t u = __builtin_bit_cast(uint32_t, x[i]);
        out[i] = (uint16_t) ((u + (0x7fff + ((u >> 16) & 1))) >> 16);
    }
}

// y = W x for a BF16 matrix and x rounded to BF16, with the float matrix instruction, as rocBLAS's BF16 kernels
// use it: a wave has 16 rows, 16 values of them at a time, and takes NG groups of 16 tokens past them. A sum is
// a chain of the instruction over the n_in / 16 runs of values, front to back: it depends on its row and token
// only, so any number of tokens and any NG give the same bits. PRE: x is BF16 already; else x is float and is
// rounded here. n_in and n_out are multiples of 16. The block size must be 1024; the grid is
// ceil(n_tok / (16 * NG)) * ceil(n_out / 512).
template <int NG, bool PRE>
__device__ inline void elb_mvm_bf16(const uint16_t * __restrict__ W, const void * __restrict__ xv, float * __restrict__ y, int n_in, int n_out,
                                    int n_tok) {
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int per = (n_out + 511) / 512;
    const int t0 = (blockIdx.x / per) * 16 * NG;
    const int row = ((blockIdx.x % per) * 32 + (threadIdx.x >> 5)) * 16 + col;
    if (row >= n_out) {
        return;
    }
    const uint16_t * w = W + (size_t) row * n_in + half * 8;
    size_t xs[NG];
    for (int g = 0; g < NG; ++g) {
        const int t = t0 + g * 16 + col;
        // a token past the last is the last
        xs[g] = (size_t) (t < n_tok ? t : n_tok - 1) * n_in + half * 8;
    }
    elb_v8f c[NG];
    for (int g = 0; g < NG; ++g) {
        c[g] = (elb_v8f) {0, 0, 0, 0, 0, 0, 0, 0};
    }
    for (int k = 0; k < n_in; k += 16) {
        elb_v8s b;
        __builtin_memcpy(&b, w + k, 16);
        for (int g = 0; g < NG; ++g) {
            elb_v8s a;
            if constexpr (PRE) {
                __builtin_memcpy(&a, (const uint16_t *) xv + xs[g] + k, 16);
            } else {
                elb_v8u u;
                __builtin_memcpy(&u, (const float *) xv + xs[g] + k, 32);
                a = __builtin_convertvector((u + (0x7fff + ((u >> 16) & 1))) >> 16, elb_v8s);
            }
            c[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c[g]);
        }
    }
    for (int g = 0; g < NG; ++g) {
        for (int q = 0; q < 8; ++q) {
            const int t = t0 + g * 16 + half * 8 + q;
            if (t < n_tok) {
                y[(size_t) t * n_out + row] = c[g][q];
            }
        }
    }
}

extern "C" __global__ void elb_mvm1_bf16(const uint16_t * W, const float * x, float * y, int n_in, int n_out, int n_tok) {
    elb_mvm_bf16<1, false>(W, x, y, n_in, n_out, n_tok);
}

extern "C" __global__ void elb_mvm4_bf16(const uint16_t * W, const uint16_t * xb, float * y, int n_in, int n_out, int n_tok) {
    elb_mvm_bf16<4, true>(W, xb, y, n_in, n_out, n_tok);
}

// Q8_0 products on regrouped weights: per group of 16 rows and block of 32 values a record of Q8G_REC bytes, the
// 16 f16 scales, then the 16 rows' values; rows past the last are zero. The integer matrix instruction multiplies
// 16 rows with 16 tokens; a lane has 8 of the rows and one token. A sum goes over segments of Q8G_SEG blocks, each
// front to back from zero, and the segments are added in order: the same for any number of tokens, so
// elb_mvg*_q8_0 and elb_mvgs*_q8_0 give the same bits. x is as elb_quant_q8_0 writes it. n_in is a multiple of
// 32 * Q8G_SEG.
// Q6: weights of a Q6_K matrix, with no other rounding than the file's. A block of 32 has two scales, for 16 values
// each, so its record has 2 * 16 f32 scales (block scale * sub-block scale, exact) before the values, and the sum
// takes the two halves of a block one after the other. x is the same.
// GLU: the rows are in groups of 4 gate rows, then the 4 up rows of the same indices; n_out counts both, and
// y[t][n_out / 2] is silu(gate) * up.
static constexpr int Q8G_REC = 544;
static constexpr int Q6G_REC = 640;
static constexpr int Q8G_SEG = 8;
typedef _Float16 elb_v8h __attribute__((ext_vector_type(8)));

// A lane's part of a record: for 8 rows their scales, and of one row the 16 values it brings to the products
template <bool Q6>
struct elb_mvg_w {
    static constexpr int REC = Q8G_REC;
    elb_v8h d;
    elb_v2i w0, w1;
    __device__ __attribute__((always_inline)) void load(const uint8_t * p, int col, int half) {
        __builtin_memcpy(&d, p + half * 16, 16);
        __builtin_memcpy(&w0, p + 32 + col * 32 + half * 16, 8);
        __builtin_memcpy(&w1, p + 32 + col * 32 + half * 16 + 8, 8);
    }
};
template <>
struct elb_mvg_w<true> {
    static constexpr int REC = Q6G_REC;
    float d0[8], d1[8];
    elb_v2i w0, w1;
    __device__ __attribute__((always_inline)) void load(const uint8_t * p, int col, int half) {
        __builtin_memcpy(d0, p + half * 32, 32);
        __builtin_memcpy(d1, p + 64 + half * 32, 32);
        __builtin_memcpy(&w0, p + 128 + col * 32 + half * 8, 8);
        __builtin_memcpy(&w1, p + 128 + col * 32 + half * 8 + 16, 8);
    }
};

// The 16 activations a lane brings to a block, for the values `elb_mvg_w` loads
template <bool Q6>
__device__ __attribute__((always_inline)) inline void mvg_load_x(const int8_t * p, int half, elb_v2i & a0, elb_v2i & a1) {
    __builtin_memcpy(&a0, p + half * (Q6 ? 8 : 16), 8);
    __builtin_memcpy(&a1, p + half * (Q6 ? 8 : 16) + (Q6 ? 16 : 8), 8);
}

// Adds a block's products to the sums of 8 rows. ud: the scale of the activations
template <bool Q6>
__device__ __attribute__((always_inline)) inline void mvg_add(const elb_mvg_w<Q6> & w, elb_v2i a0, elb_v2i a1, float ud, float (&seg)[8]) {
    elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, w.w0, true, a0, c, false);
    if constexpr (Q6) {
        elb_v8i e = {0, 0, 0, 0, 0, 0, 0, 0};
        e = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, w.w1, true, a1, e, false);
        for (int q = 0; q < 8; ++q) {
            seg[q] = __builtin_fmaf(w.d0[q] * ud, (float) c[q], seg[q]);
            seg[q] = __builtin_fmaf(w.d1[q] * ud, (float) e[q], seg[q]);
        }
    } else {
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, w.w1, true, a1, c, false);
        for (int q = 0; q < 8; ++q) {
            seg[q] = __builtin_fmaf((float) w.d[q] * ud, (float) c[q], seg[q]);
        }
    }
}

template <bool GLU>
__device__ __attribute__((always_inline)) inline void q8g_write(const float (&tot)[8], float * __restrict__ y, int rg, int half, int n_out, float scale,
                                                                int silu_rows) {
    if constexpr (GLU) {
        for (int q = 0; q < 4; ++q) {
            const int row = rg * 8 + half * 4 + q;
            if (row < n_out / 2) {
                y[row] = tot[q] * sigmoidf(tot[q]) * tot[q + 4];
            }
        }
    } else {
        for (int q = 0; q < 8; ++q) {
            const int row = rg * 16 + half * 8 + q;
            if (row < n_out) {
                const float v = tot[q] * scale;
                y[row] = row < silu_rows ? v * sigmoidf(v) : v;
            }
        }
    }
}

// Many tokens: a wave has 16 rows and NG groups of 16 tokens. The block size must be 1024; the grid is
// ceil(ceil(n_tok / 16) / NG) * ceil(n_out / 512).
template <bool Q6, int NG, bool GLU>
__device__ inline void mvg_g(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y,
                                int n_in, int n_out, float scale, int silu_rows, int n_tok, int x_stride, int y_stride) {
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int n_rg = (n_out + 15) / 16, per = (n_rg + 31) / 32;
    const int rg = (blockIdx.x % per) * 32 + (threadIdx.x >> 5);
    if (rg >= n_rg) {
        return;
    }
    const int n_blk = n_in / 32;
    const int tg0 = (blockIdx.x / per) * NG;
    constexpr int REC = elb_mvg_w<Q6>::REC;
    const uint8_t * wp = W + (size_t) rg * n_blk * REC;
    const int8_t * xp[NG];
    const float * dp[NG];
    for (int g = 0; g < NG; ++g) {
        // a token past the last is the last
        const int t = (tg0 + g) * 16 + col;
        const size_t tt = t < n_tok ? t : n_tok - 1;
        xp[g] = xq + tt * x_stride;
        dp[g] = xd + tt * (x_stride / 32);
    }
    float tot[NG][8];
#pragma clang loop unroll(disable)
    for (int b0 = 0; b0 < n_blk; b0 += Q8G_SEG) {
        elb_mvg_w<Q6> w[Q8G_SEG];
        for (int i = 0; i < Q8G_SEG; ++i) {
            w[i].load(wp + (size_t) (b0 + i) * REC, col, half);
        }
        float seg[NG][8];
        for (int g = 0; g < NG; ++g) {
            for (int q = 0; q < 8; ++q) {
                seg[g][q] = 0.0f;
            }
        }
        for (int i = 0; i < Q8G_SEG; ++i) {
            for (int g = 0; g < NG; ++g) {
                elb_v2i a0, a1;
                mvg_load_x<Q6>(xp[g] + (size_t) (b0 + i) * 32, half, a0, a1);
                mvg_add<Q6>(w[i], a0, a1, dp[g][b0 + i], seg[g]);
            }
        }
        for (int g = 0; g < NG; ++g) {
            for (int q = 0; q < 8; ++q) {
                tot[g][q] = b0 ? tot[g][q] + seg[g][q] : seg[g][q];
            }
        }
    }
    for (int g = 0; g < NG; ++g) {
        const int t = (tg0 + g) * 16 + col;
        if (t < n_tok) {
            q8g_write<GLU>(tot[g], y + (size_t) t * y_stride, rg, half, n_out, scale, silu_rows);
        }
    }
}

// At most 16 tokens: a block has 16 rows, a wave of it one segment. The block size must be n_in / Q8G_SEG, at
// most 1024; the grid is ceil(n_out / 16).
template <bool Q6, bool GLU>
__device__ inline void mvgs_g(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y,
                                 int n_in, int n_out, float scale, int silu_rows, int n_tok, int x_stride, int y_stride) {
    __shared__ float sh[32][32][8];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15, s = threadIdx.x >> 5;
    const int rg = blockIdx.x;
    const int n_blk = n_in / 32, n_seg = n_blk / Q8G_SEG;
    const size_t tt = col < n_tok ? col : n_tok - 1;
    constexpr int REC = elb_mvg_w<Q6>::REC;
    const uint8_t * wp = W + ((size_t) rg * n_blk + s * Q8G_SEG) * REC;
    const int8_t * xp = xq + tt * x_stride + (size_t) s * Q8G_SEG * 32;
    const float * dp = xd + tt * (x_stride / 32) + s * Q8G_SEG;
    elb_mvg_w<Q6> w[Q8G_SEG];
    elb_v2i a0[Q8G_SEG], a1[Q8G_SEG];
    float ud[Q8G_SEG];
    for (int i = 0; i < Q8G_SEG; ++i) {
        w[i].load(wp + (size_t) i * REC, col, half);
        ud[i] = dp[i];
        mvg_load_x<Q6>(xp + i * 32, half, a0[i], a1[i]);
    }
    float seg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < Q8G_SEG; ++i) {
        mvg_add<Q6>(w[i], a0[i], a1[i], ud[i], seg);
    }
    if (n_seg > 1) {
        for (int q = 0; q < 8; ++q) {
            sh[s][lane][q] = seg[q];
        }
        __syncthreads();
        if (s != 0) {
            return;
        }
#pragma clang loop unroll(disable)
        for (int j = 1; j < n_seg; ++j) {
            for (int q = 0; q < 8; ++q) {
                seg[q] = seg[q] + sh[j][lane][q];
            }
        }
    }
    if (col < n_tok) {
        q8g_write<GLU>(seg, y + (size_t) col * y_stride, rg, half, n_out, scale, silu_rows);
    }
}

// elb_mvgs_q8_0 with scale 1 and no silu rows, for up to three matrices of one x end to end in W: rows below r1
// go to y0, rows below r2 to y1, the others to y2, each with its own stride. r1 and r2 are multiples of 16.
// The same bits as a launch per matrix.
template <bool Q6>
__device__ inline void mvgsp_g(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y0,
                                          float * __restrict__ y1, float * __restrict__ y2, int n_in, int r1, int r2, int n_out, int n_tok, int x_stride,
                                          int s0, int s1, int s2) {
    __shared__ float sh[32][32][8];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15, s = threadIdx.x >> 5;
    const int rg = blockIdx.x;
    const int n_blk = n_in / 32, n_seg = n_blk / Q8G_SEG;
    const size_t tt = col < n_tok ? col : n_tok - 1;
    constexpr int REC = elb_mvg_w<Q6>::REC;
    const uint8_t * wp = W + ((size_t) rg * n_blk + s * Q8G_SEG) * REC;
    const int8_t * xp = xq + tt * x_stride + (size_t) s * Q8G_SEG * 32;
    const float * dp = xd + tt * (x_stride / 32) + s * Q8G_SEG;
    elb_mvg_w<Q6> w[Q8G_SEG];
    elb_v2i a0[Q8G_SEG], a1[Q8G_SEG];
    float ud[Q8G_SEG];
    for (int i = 0; i < Q8G_SEG; ++i) {
        w[i].load(wp + (size_t) i * REC, col, half);
        ud[i] = dp[i];
        mvg_load_x<Q6>(xp + i * 32, half, a0[i], a1[i]);
    }
    float seg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < Q8G_SEG; ++i) {
        mvg_add<Q6>(w[i], a0[i], a1[i], ud[i], seg);
    }
    if (n_seg > 1) {
        for (int q = 0; q < 8; ++q) {
            sh[s][lane][q] = seg[q];
        }
        __syncthreads();
        if (s != 0) {
            return;
        }
#pragma clang loop unroll(disable)
        for (int j = 1; j < n_seg; ++j) {
            for (int q = 0; q < 8; ++q) {
                seg[q] = seg[q] + sh[j][lane][q];
            }
        }
    }
    if (col < n_tok) {
        const int row0 = rg * 16;
        float * y = row0 < r1 ? y0 : row0 < r2 ? y1 : y2;
        const int base = row0 < r1 ? 0 : row0 < r2 ? r1 : r2;
        const int end = row0 < r1 ? r1 : row0 < r2 ? r2 : n_out;
        const int st = row0 < r1 ? s0 : row0 < r2 ? s1 : s2;
        for (int q = 0; q < 8; ++q) {
            const int row = row0 + half * 8 + q;
            if (row < end) {
                y[(size_t) col * st + row - base] = seg[q] * 1.0f;
            }
        }
    }
}

#define ELBOW_MVG(name, body)                                                                                                                    \
    extern "C" __global__ void name(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,           \
                                    float * __restrict__ y, int n_in, int n_out, float scale, int silu_rows, int n_tok, int x_stride,        \
                                    int y_stride) {                                                                                          \
        body(W, xq, xd, y, n_in, n_out, scale, silu_rows, n_tok, x_stride, y_stride);                                                        \
    }
ELBOW_MVG(elb_mvg1_q8_0, (mvg_g<false, 1, false>)) ELBOW_MVG(elb_mvg2_q8_0, (mvg_g<false, 2, false>)) ELBOW_MVG(elb_mvgs_q8_0, (mvgs_g<false, false>))
ELBOW_MVG(elb_mvg1_glu_q8_0, (mvg_g<false, 1, true>)) ELBOW_MVG(elb_mvg2_glu_q8_0, (mvg_g<false, 2, true>)) ELBOW_MVG(elb_mvgs_glu_q8_0, (mvgs_g<false, true>))
ELBOW_MVG(elb_mvg1_q6_k, (mvg_g<true, 1, false>)) ELBOW_MVG(elb_mvg2_q6_k, (mvg_g<true, 2, false>)) ELBOW_MVG(elb_mvgs_q6_k, (mvgs_g<true, false>))
ELBOW_MVG(elb_mvg1_glu_q6_k, (mvg_g<true, 1, true>)) ELBOW_MVG(elb_mvg2_glu_q6_k, (mvg_g<true, 2, true>)) ELBOW_MVG(elb_mvgs_glu_q6_k, (mvgs_g<true, true>))
#undef ELBOW_MVG

#define ELBOW_MVGSP(name, q6)                                                                                                                    \
    extern "C" __global__ void name(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,           \
                                    float * __restrict__ y0, float * __restrict__ y1, float * __restrict__ y2, int n_in, int r1, int r2,     \
                                    int n_out, int n_tok, int x_stride, int s0, int s1, int s2) {                                            \
        mvgsp_g<q6>(W, xq, xd, y0, y1, y2, n_in, r1, r2, n_out, n_tok, x_stride, s0, s1, s2);                                                \
    }
ELBOW_MVGSP(elb_mvgsp_q8_0, false) ELBOW_MVGSP(elb_mvgsp_q6_k, true)
#undef ELBOW_MVGSP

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

// ---- Q6_K expert products in tiles. Another order of sums than elb_mv_q6_k, the same for a step and a read:
// a block of 256 weights has 16 sub-blocks of 16; a quarter is 4 sub-blocks in a row, summed front to back from
// zero; the quarters of a row are added as a tree that pairs neighbours first.
// Read form: a wave has 16 rows of an expert and up to G groups of 16 of its selections, with the integer matrix
// instruction; the weights of a block are unpacked once for the G groups. After llama.cpp's mul_mat_q tiles.

// The 16 sub-blocks of a block for 16 rows and 16 selections: out = (q0 + q1) + (q2 + q3).
__device__ __attribute__((always_inline)) inline void q6k_tblock(const elb_v2i * w, const float * dsc, const int8_t * xb, const float * u, float (&out)[8]) {
    float h[2][8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float seg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 4 * k + i;
            elb_v2i a;
            __builtin_memcpy(&a, xb + p * 16, 8);
            elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, w[p], c, false);
            for (int q = 0; q < 8; ++q) {
                seg[q] = seg[q] + (dsc[p] * (float) c[q]) * u[q];
            }
        }
        for (int q = 0; q < 8; ++q) {
            h[k >> 1][q] = (k & 1) ? h[k >> 1][q] + seg[q] : seg[q];
        }
    }
    for (int q = 0; q < 8; ++q) {
        out[q] = h[0][q] + h[1][q];
    }
}

__device__ __attribute__((always_inline)) inline void q6k_tweights(const uint8_t * blk, int half, elb_v2i * w, float * dsc) {
    const float d = ld_f16(blk + 208);
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        w[p] = q6k_load8s(blk, p, half);
        dsc[p] = d * (float) (int8_t) blk[192 + p];
    }
}

// The blocks b0 .. b0 + 2^LEV as a tree that pairs neighbours first, for G groups at once.
template <int LEV, int G, typename F>
__device__ __attribute__((always_inline)) inline void q6k_ttree(int b0, F & leaf, float (&out)[G][8]) {
    if constexpr (LEV == 0) {
        leaf(b0, out);
    } else {
        float a[G][8], b[G][8];
        q6k_ttree<LEV - 1, G, F>(b0, leaf, a);
        q6k_ttree<LEV - 1, G, F>(b0 + (1 << (LEV - 1)), leaf, b);
        for (int g = 0; g < G; ++g) {
            for (int q = 0; q < 8; ++q) {
                out[g][q] = a[g][q] + b[g][q];
            }
        }
    }
}

// Tiles. work has 3 ints per entry: the expert (its place in addr and span), its first group of 16 selections and
// the group after the last, at most G groups. n_in is 256 << LB, n_out a multiple of 512.
// The block size must be 1024; the grid is n_work * n_out / 512 blocks.
template <int G, int LB>
__device__ inline void mvq_q6_k(const uint64_t * __restrict__ addr, const int * __restrict__ span, const int * __restrict__ sels,
                                const int * __restrict__ work, size_t mat_off, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                int x_div, int n_out, float * __restrict__ y) {
    constexpr int n_blk = 1 << LB, n_in = 256 << LB;
    __shared__ float s_ud[G * n_blk * 16];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int bpe = n_out / 512;
    const int * wk = work + (size_t) (blockIdx.x / bpe) * 3;
    const int row = ((blockIdx.x % bpe) * 32 + (threadIdx.x >> 5)) * 16 + col;
    const int first = span[2 * wk[0]];
    const int count = span[2 * wk[0] + 1];
    const int ng = wk[2] - wk[1];
    // the selections' scales as [group][block][selection]; a selection past the last is the last
    for (int i = threadIdx.x; i < ng * n_blk * 16; i += blockDim.x) {
        const int c = (wk[1] + i / (n_blk * 16)) * 16 + (i & 15);
        s_ud[i] = xd[(size_t) (sels[first + (c < count ? c : count - 1)] / x_div) * n_blk + ((i >> 4) % n_blk)];
    }
    __syncthreads();
    const uint8_t * wr = (const uint8_t *) addr[wk[0]] + mat_off + (size_t) row * n_blk * Q6K_BLK;
    const int8_t * xb[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int tc = (wk[1] + (g < ng ? g : 0)) * 16 + col;
        xb[g] = xq + (size_t) (sels[first + (tc < count ? tc : count - 1)] / x_div) * n_in + half * 8;
    }
    auto leaf = [&](int b, float (&out)[G][8]) __attribute__((always_inline)) {
        elb_v2i w[16];
        float dsc[16];
        q6k_tweights(wr + (size_t) b * Q6K_BLK, half, w, dsc);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < ng) {
                float u[8];
                __builtin_memcpy(u, s_ud + ((size_t) g * n_blk + b) * 16 + half * 8, 32);
                q6k_tblock(w, dsc, xb[g] + (size_t) b * 256, u, out[g]);
            }
        }
    };
    float tot[G][8];
    q6k_ttree<LB, G>(0, leaf, tot);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g < ng) {
            for (int q = 0; q < 8; ++q) {
                const int c = (wk[1] + g) * 16 + half * 8 + q;
                if (c < count) {
                    y[(size_t) sels[first + c] * n_out + row] = tot[g][q];
                }
            }
        }
    }
}

extern "C" __global__ void elb_mvq_q6_k_b3(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                           const float * xd, int x_div, int n_out, float * y) {
    mvq_q6_k<2, 3>(addr, span, sels, work, mat_off, xq, xd, x_div, n_out, y);
}
extern "C" __global__ void elb_mvq_q6_k_b1(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                           const float * xd, int x_div, int n_out, float * y) {
    mvq_q6_k<2, 1>(addr, span, sels, work, mat_off, xq, xd, x_div, n_out, y);
}

__device__ inline int q6k_dot16i(const q6k_sub & w, const int8_t * uq) {
    int u[4];
    __builtin_memcpy(u, uq + w.pos, 16);
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        sumi = dp4a(w.v[j], u[j], sumi);
        sumi = dp4a(0xE0E0E0E0, u[j], sumi);
    }
    return sumi;
}

// The step form: the arguments of elb_mv2_q6_k (NM = 2) or elb_mv_q6_k (NM = 1). A row takes LR lanes, one quarter
// each: LR = 32 for rows of 2,048 values, 8 for rows of 512 (4 rows a wave). n_out is a multiple of 32 / LR.
// The block size must be 1024; the grid is n_uniq * ceil(n_out / (32 * rows a wave)) blocks.
template <int NM, int LR>
__device__ inline void mvqs_q6_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes,
                                 size_t mat_off, size_t mat_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in,
                                 int n_out, float * __restrict__ ya, float * __restrict__ yb) {
    const int lane = threadIdx.x & 31;
    constexpr int n_blk = LR / 4, lr = LR, rw = 32 / LR;
    const int bps = (n_out + 32 * rw - 1) / (32 * rw);
    const int ql = lane % lr;
    const int row = ((blockIdx.x % bps) * 32 + (threadIdx.x >> 5)) * rw + lane / lr;
    if (row >= n_out) {
        return;
    }
    int e[5];
    __builtin_memcpy(e, uniq + (size_t) (blockIdx.x / bps) * 5, sizeof(e));
    if (e[0] < 0) {
        return;
    }
    const int b = ql >> 2, k = ql & 3;
    const uint8_t * w = chunks[e[0] / per_chunk] + (size_t) (e[0] % per_chunk) * slot_bytes + mat_off + (size_t) row * n_blk * Q6K_BLK + (size_t) b * Q6K_BLK;
    float seg[NM][4];
    for (int m = 0; m < NM; ++m) {
        for (int j = 0; j < 4; ++j) {
            seg[m][j] = 0.0f;
        }
    }
    for (int i = 0; i < 4; ++i) {
        q6k_sub sub[NM];
        for (int m = 0; m < NM; ++m) {
            sub[m] = q6k_load16(w + (size_t) m * mat_bytes, 4 * k + i);
        }
        for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
            const size_t x = e[1 + j] / x_div;
            const int8_t * uq = xq + x * n_in + (size_t) b * 256;
            const float ud = xd[x * n_blk + b];
            for (int m = 0; m < NM; ++m) {
                seg[m][j] = seg[m][j] + (sub[m].dsc * (float) q6k_dot16i(sub[m], uq)) * ud;
            }
        }
    }
    for (int j = 0; j < 4 && e[1 + j] >= 0; ++j) {
        for (int m = 0; m < NM; ++m) {
            float v = seg[m][j];
            for (int o = 1; o < lr; o <<= 1) {
                v += __shfl_xor(v, o);
            }
            if (ql == 0) {
                (m == 0 ? ya : yb)[(size_t) e[1 + j] * n_out + row] = v;
            }
        }
    }
}

extern "C" __global__ void elb_mvqs2_q6_k(const uint8_t * const * chunks, int per_chunk, const int * uniq, size_t slot_bytes, size_t mat_bytes,
                                          const int8_t * xq, const float * xd, int x_div, int n_in, int n_out, float * ya, float * yb) {
    mvqs_q6_k<2, 32>(chunks, per_chunk, uniq, slot_bytes, 0, mat_bytes, xq, xd, x_div, n_in, n_out, ya, yb);
}
extern "C" __global__ void elb_mvqs_q6_k(const uint8_t * const * chunks, int per_chunk, const int * uniq, size_t slot_bytes, size_t mat_off,
                                         const int8_t * xq, const float * xd, int x_div, int n_in, int n_out, float * y) {
    mvqs_q6_k<1, 8>(chunks, per_chunk, uniq, slot_bytes, mat_off, 0, xq, xd, x_div, n_in, n_out, y, nullptr);
}

// ---- Q5_K expert products in tiles, for the gate and up matrices. A weight is scale * q - minimum with q of 5 bits,
// and a scale and a minimum for 32 weights. The order of sums is that of the Q6_K tiles, but a quarter of a block (64
// weights) is its two scaled sums of integers, then less its minimums times the sums of the activations they face.
// The minimums' part of a quarter is one integer until it is scaled.

// The scale and the minimum of the 32 weights j of a block, 6 bits each
__device__ __attribute__((always_inline)) inline void q5k_scale_min(const uint8_t * blk, int j, int & sc, int & mn) {
    const uint8_t * s = blk + 4;
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// The N * 4 weights from weight 16 * p + at on as bytes from 0 to 31; within sub-block p of 16
template <int N>
__device__ __attribute__((always_inline)) inline void q5k_load(const uint8_t * blk, int p, int at, int (&w)[N]) {
    const int quarter = p >> 2, high = (p >> 1) & 1, l = (p & 1) * 16 + at;
    int lo[N], hi[N];
    __builtin_memcpy(lo, blk + 48 + quarter * 32 + l, 4 * N);
    __builtin_memcpy(hi, blk + 16 + l, 4 * N);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        w[j] = ((high ? lo[j] >> 4 : lo[j]) & 0x0F0F0F0F) | (((hi[j] >> (2 * quarter + high)) & 0x01010101) << 4);
    }
}

// Read form: the lists, the work and the grid of mvq_q6_k.
template <int G, int LB>
__device__ inline void mvq_q5_k(const uint64_t * __restrict__ addr, const int * __restrict__ span, const int * __restrict__ sels,
                                const int * __restrict__ work, size_t mat_off, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                int x_div, int n_out, float * __restrict__ y) {
    constexpr int n_blk = 1 << LB, n_in = 256 << LB;
    __shared__ float s_ud[G * n_blk * 16];
    // the sum of each 32 activations as [group][block][32 of the block][selection]
    __shared__ int s_sum[G * n_blk * 8 * 16];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int bpe = n_out / 512;
    const int * wk = work + (size_t) (blockIdx.x / bpe) * 3;
    const int row = ((blockIdx.x % bpe) * 32 + (threadIdx.x >> 5)) * 16 + col;
    const int first = span[2 * wk[0]];
    const int count = span[2 * wk[0] + 1];
    const int ng = wk[2] - wk[1];
    // a selection past the last is the last
    for (int i = threadIdx.x; i < ng * n_blk * 16; i += blockDim.x) {
        const int c = (wk[1] + i / (n_blk * 16)) * 16 + (i & 15);
        s_ud[i] = xd[(size_t) (sels[first + (c < count ? c : count - 1)] / x_div) * n_blk + ((i >> 4) % n_blk)];
    }
    for (int i = threadIdx.x; i < ng * n_blk * 8 * 16; i += blockDim.x) {
        const int c = (wk[1] + i / (n_blk * 8 * 16)) * 16 + (i & 15);
        int u[8];
        __builtin_memcpy(u, xq + (size_t) (sels[first + (c < count ? c : count - 1)] / x_div) * n_in + (size_t) ((i >> 4) % (n_blk * 8)) * 32, 32);
        int sum = 0;
        for (int j = 0; j < 8; ++j) {
            sum = dp4a(0x01010101, u[j], sum);
        }
        s_sum[i] = sum;
    }
    __syncthreads();
    const uint8_t * wr = (const uint8_t *) addr[wk[0]] + mat_off + (size_t) row * n_blk * Q5K_BLK;
    const int8_t * xb[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int tc = (wk[1] + (g < ng ? g : 0)) * 16 + col;
        xb[g] = xq + (size_t) (sels[first + (tc < count ? tc : count - 1)] / x_div) * n_in + half * 8;
    }
    auto leaf = [&](int b, float (&out)[G][8]) __attribute__((always_inline)) {
        const uint8_t * blk = wr + (size_t) b * Q5K_BLK;
        const float d = ld_f16(blk), dmin = ld_f16(blk + 2);
        elb_v2i w[16];
        float dsc[8];
        int mn[8];
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            int v[2];
            q5k_load<2>(blk, p, half * 8, v);
            w[p][0] = v[0];
            w[p][1] = v[1];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int sc;
            q5k_scale_min(blk, j, sc, mn[j]);
            dsc[j] = d * (float) sc;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < ng) {
                float u[8], h[2][8];
                __builtin_memcpy(u, s_ud + ((size_t) g * n_blk + b) * 16 + half * 8, 32);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float seg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    int low[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int j = 2 * k; j < 2 * k + 2; ++j) {
                        elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                        for (int p = 2 * j; p < 2 * j + 2; ++p) {
                            elb_v2i a;
                            __builtin_memcpy(&a, xb[g] + (size_t) b * 256 + p * 16, 8);
                            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, w[p], c, false);
                        }
                        int sums[8];
                        __builtin_memcpy(sums, s_sum + (((size_t) g * n_blk + b) * 8 + j) * 16 + half * 8, 32);
                        for (int q = 0; q < 8; ++q) {
                            seg[q] = seg[q] + (dsc[j] * (float) c[q]) * u[q];
                            low[q] += mn[j] * sums[q];
                        }
                    }
                    for (int q = 0; q < 8; ++q) {
                        seg[q] = seg[q] - (dmin * (float) low[q]) * u[q];
                        h[k >> 1][q] = (k & 1) ? h[k >> 1][q] + seg[q] : seg[q];
                    }
                }
                for (int q = 0; q < 8; ++q) {
                    out[g][q] = h[0][q] + h[1][q];
                }
            }
        }
    };
    float tot[G][8];
    q6k_ttree<LB, G>(0, leaf, tot);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g < ng) {
            for (int q = 0; q < 8; ++q) {
                const int c = (wk[1] + g) * 16 + half * 8 + q;
                if (c < count) {
                    y[(size_t) sels[first + c] * n_out + row] = tot[g][q];
                }
            }
        }
    }
}

extern "C" __global__ void elb_mvq_q5_k_b3(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                           const float * xd, int x_div, int n_out, float * y) {
    mvq_q5_k<2, 3>(addr, span, sels, work, mat_off, xq, xd, x_div, n_out, y);
}

// The step form, for two matrices at the start of a slot with rows of 2,048 values: the arguments and the grid of
// elb_mvqs2_q6_k. A row takes a wave, each lane a quarter of a block.
extern "C" __global__ void elb_mvqs2_q5_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes,
                                          size_t mat_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in, int n_out,
                                          float * __restrict__ ya, float * __restrict__ yb) {
    constexpr int n_blk = 8;
    const int lane = threadIdx.x & 31;
    const int bps = (n_out + 31) / 32;
    const int row = (blockIdx.x % bps) * 32 + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    int e[5];
    __builtin_memcpy(e, uniq + (size_t) (blockIdx.x / bps) * 5, sizeof(e));
    if (e[0] < 0) {
        return;
    }
    const int b = lane >> 2, k = lane & 3;
    const uint8_t * blk = chunks[e[0] / per_chunk] + (size_t) (e[0] % per_chunk) * slot_bytes + ((size_t) row * n_blk + b) * Q5K_BLK;
    float seg[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    int low[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (int j = 2 * k; j < 2 * k + 2; ++j) {
        int w[2][2][4], mn[2];
        float dsc[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const uint8_t * bm = blk + (size_t) m * mat_bytes;
            int sc;
            q5k_scale_min(bm, j, sc, mn[m]);
            dsc[m] = ld_f16(bm) * (float) sc;
            q5k_load<4>(bm, 2 * j, 0, w[m][0]);
            q5k_load<4>(bm, 2 * j + 1, 0, w[m][1]);
        }
        for (int s = 0; s < 4 && e[1 + s] >= 0; ++s) {
            const size_t x = e[1 + s] / x_div;
            int u[8];
            __builtin_memcpy(u, xq + x * n_in + (size_t) b * 256 + j * 32, 32);
            const float ud = xd[x * n_blk + b];
            int sum = 0, c[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum = dp4a(0x01010101, u[i], sum);
                c[0] = dp4a(w[0][i >> 2][i & 3], u[i], c[0]);
                c[1] = dp4a(w[1][i >> 2][i & 3], u[i], c[1]);
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                seg[m][s] = seg[m][s] + (dsc[m] * (float) c[m]) * ud;
                low[m][s] += mn[m] * sum;
            }
        }
    }
    const float dmin[2] = {ld_f16(blk + 2), ld_f16(blk + mat_bytes + 2)};
    for (int s = 0; s < 4 && e[1 + s] >= 0; ++s) {
        const float ud = xd[(size_t) (e[1 + s] / x_div) * n_blk + b];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float v = seg[m][s] - (dmin[m] * (float) low[m][s]) * ud;
            for (int o = 1; o < 32; o <<= 1) {
                v += __shfl_xor(v, o);
            }
            if (lane == 0) {
                (m == 0 ? ya : yb)[(size_t) e[1 + s] * n_out + row] = v;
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
template <int CG>
__device__ inline void attn_scores_m(const float * __restrict__ q, const uint16_t * __restrict__ K, const int * __restrict__ cells, int n_cells,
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

// ---- The vision encoder ----
// Heads of 72 values, 16 of them; a head's values are kept in rows of 80 for the matrix instruction.
static constexpr int V_D = 72, V_H = 16, V_DP = 80;

// x[i] += a[i]. One thread per value.
extern "C" __global__ void elb_v_add(float * __restrict__ x, const float * __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += a[i];
    }
}

// Layer norm of a row of d values: (x - mean) / sqrt(variance + eps) * gain + bias. One block per row.
extern "C" __global__ void elb_v_norm(const float * __restrict__ x, const float * __restrict__ gain, const float * __restrict__ bias, int d, float eps,
                                      float * __restrict__ out) {
    __shared__ float part[32];
    x += (size_t) blockIdx.x * d;
    out += (size_t) blockIdx.x * d;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        sum += x[i];
    }
    const float mean = block_sum(sum, part) / d;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float c = x[i] - mean;
        sq += c * c;
    }
    const float scale = 1.0f / sqrtf(block_sum(sq, part) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        out[i] = (x[i] - mean) * scale * gain[i] + bias[i];
    }
}

__device__ inline float v_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * x * (1.0f + 0.044715f * x * x)));
}

// y[t][r] += b[r], then GELU if asked. One thread per value of y.
extern "C" __global__ void elb_v_bias(float * __restrict__ y, const float * __restrict__ b, int n_out, int n, int gelu) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = y[i] + b[i % n_out];
        y[i] = gelu ? v_gelu(v) : v;
    }
}

// x[t][r] += y[t][r] + b[r]. One thread per value.
extern "C" __global__ void elb_v_add_bias(float * __restrict__ x, const float * __restrict__ y, const float * __restrict__ b, int n_out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += y[i] + b[i % n_out];
    }
}

// The product for queries, keys and values ([n][3 * 1152], without its bias) to what elb_v_attn reads: the bias
// added, queries and keys turned by the patch's row and column (cs is [n][72]: cos and sin for each of the 36
// pairs, value p with value p + 36), keys and values rounded to f16, the padding zero.
// Q is [n][V_H][V_D]; Kh is [V_H][np][V_DP]; Vt is [V_H][V_DP][np]; np is n rounded up to 16.
// One thread per value of Kh.
extern "C" __global__ void elb_v_split(const float * __restrict__ qkv, const float * __restrict__ bias, const float * __restrict__ cs,
                                       float * __restrict__ Q, _Float16 * __restrict__ Kh, _Float16 * __restrict__ Vt, int n) {
    const int np = (n + 15) & ~15, e = V_D * V_H;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) np * V_H * V_DP) {
        return;
    }
    const int d = i % V_DP, h = (i / V_DP) % V_H, t = i / (V_DP * V_H);
    _Float16 k = 0, v = 0;
    if (t < n && d < V_D) {
        const int p = d % (V_D / 2), at = h * V_D + p;
        const float * row = qkv + (size_t) t * 3 * e;
        const float c = cs[(size_t) t * V_D + 2 * p], s = cs[(size_t) t * V_D + 2 * p + 1];
        const float q0 = row[at] + bias[at], q1 = row[at + V_D / 2] + bias[at + V_D / 2];
        const float k0 = row[e + at] + bias[e + at], k1 = row[e + at + V_D / 2] + bias[e + at + V_D / 2];
        const bool first = d < V_D / 2;
        Q[((size_t) t * V_H + h) * V_D + d] = first ? q0 * c - q1 * s : q0 * s + q1 * c;
        k = (_Float16) (first ? k0 * c - k1 * s : k0 * s + k1 * c);
        v = (_Float16) (row[2 * e + h * V_D + d] + bias[2 * e + h * V_D + d]);
    }
    Kh[((size_t) h * np + t) * V_DP + d] = k;
    Vt[((size_t) h * V_DP + d) * np + t] = v;
}

// Every patch looks at every patch: scores, softmax and the mix of the values in one pass with the float matrix
// instruction. A wave has one head and 8 queries and goes over the keys 16 at a time. A query value and a
// probability go in as two f16 parts (the value rounded, and what the rounding left), so those sums are at f32
// accuracy; keys and values are f16. The softmax is kept as a running maximum and sum, the mixed values scaled
// down when the maximum rises. A result depends on its query and head and on n only.
// out is [n][V_H][V_D]. Blocks of 1024 threads, ceil(V_H * ceil(n / 8) / 32) of them.
extern "C" __global__ void elb_v_attn(const float * __restrict__ Q, const _Float16 * __restrict__ Kh, const _Float16 * __restrict__ Vt,
                                      float * __restrict__ out, int n, float scale) {
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15;
    const int wv = blockIdx.x * 32 + (threadIdx.x >> 5);
    const int nt = (n + 7) / 8;
    const int h = wv / nt, q0 = (wv % nt) * 8;
    if (h >= V_H) {
        return;
    }
    const int np = (n + 15) & ~15;
    const int qi = q0 + (col & 7) < n ? q0 + (col & 7) : n - 1;
    const float * qp = Q + ((size_t) qi * V_H + h) * V_D;
    elb_v8h qb[V_DP / 16];
    for (int c = 0; c < V_DP / 16; ++c) {
        for (int e = 0; e < 8; ++e) {
            const int d = c * 16 + half * 8 + e;
            const float x = d < V_D ? qp[d] : 0.0f;
            const _Float16 hi = (_Float16) x;
            qb[c][e] = col < 8 ? hi : (_Float16) (x - (float) hi);
        }
    }
    const _Float16 * kh = Kh + (size_t) h * np * V_DP;
    const _Float16 * vt = Vt + (size_t) h * V_DP * np;
    elb_v8f acc[V_DP / 16];
    for (int c = 0; c < V_DP / 16; ++c) {
        acc[c] = (elb_v8f) {0, 0, 0, 0, 0, 0, 0, 0};
    }
    float M = -INFINITY, S = 0.0f;
#pragma clang loop unroll(disable)
    for (int j0 = 0; j0 < n; j0 += 16) {
        elb_v8f sc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < V_DP / 16; ++c) {
            elb_v8h a;
            __builtin_memcpy(&a, kh + (size_t) (j0 + col) * V_DP + c * 16 + half * 8, 16);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, qb[c], sc);
        }
        // a lane has the scores of its query for 8 keys; the two parts of the query are 8 lanes apart
        float v[8];
        float m = -INFINITY;
        for (int e = 0; e < 8; ++e) {
            v[e] = j0 + half * 8 + e < n ? (sc[e] + __shfl_xor(sc[e], 8)) * scale : -INFINITY;
            m = fmaxf(m, v[e]);
        }
        m = fmaxf(m, __shfl_xor(m, 16));
        const float Mn = fmaxf(M, m);
        const float ms = expf(M - Mn);
        M = Mn;
        elb_v8h pa;
        float ps = 0.0f;
        for (int e = 0; e < 8; ++e) {
            const float p = expf(v[e] - Mn);
            ps += p;
            const _Float16 hi = (_Float16) p;
            pa[e] = col < 8 ? hi : (_Float16) (p - (float) hi);
        }
        S = S * ms + ps;
        // a lane has the mixed values of one value index for the 8 queries
        for (int e = 0; e < 8; ++e) {
            const float f = __shfl(ms, e);
            for (int c = 0; c < V_DP / 16; ++c) {
                acc[c][e] *= f;
            }
        }
        for (int c = 0; c < V_DP / 16; ++c) {
            elb_v8h b;
            __builtin_memcpy(&b, vt + (size_t) (c * 16 + col) * np + j0 + half * 8, 16);
            acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, b, acc[c]);
        }
    }
    const float St = S + __shfl_xor(S, 16);
    for (int e = 0; e < 8; ++e) {
        const float inv = 1.0f / __shfl(St, e);
        for (int c = 0; c < V_DP / 16; ++c) {
            const float val = acc[c][e] + __shfl_xor(acc[c][e], 16);
            const int dim = c * 16 + col;
            if (half == 0 && dim < V_D && q0 + e < n) {
                out[((size_t) (q0 + e) * V_H + h) * V_D + dim] = val * inv;
            }
        }
    }
}
