// The vision encoder.
#pragma once
#include "common.hip"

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
