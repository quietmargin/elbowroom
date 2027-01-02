// The image encoder of Mistral 5 Nano. Sums over all patches and the gate's other factor are in vision.hip and products.hip.
#pragma once
#include "common.hip"
#include "vision.hip"

// Values of a head; there are V_H of them, as in Qwen4's encoder.
static constexpr int NV_D = 128;

// RMS norm of a row of d values: x / sqrt(mean of squares + eps) * gain. One block per row.
extern "C" __global__ void elb_nv_norm(const float * __restrict__ x, const float * __restrict__ gain, int d, float eps, float * __restrict__ out) {
    __shared__ float part[32];
    x += (size_t) blockIdx.x * d;
    out += (size_t) blockIdx.x * d;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        sq += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(block_sum(sq, part) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        out[i] = x[i] * scale * gain[i];
    }
}

// Queries, keys and values ([n][V_H][NV_D] each) to what elb_nv_attn reads: queries and keys turned by the patch's row and
// column (cs is [n][NV_D]: cos and sin for each pair, value 2p with value 2p + 1), keys and values rounded to f16, the
// padding zero. Queries stay where they are. Kh is [V_H][np][NV_D]; Vt is [V_H][NV_D][np]; np is n rounded up to 16.
// One thread per pair of np patches.
extern "C" __global__ void elb_nv_heads(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, const float * __restrict__ cs,
                                        _Float16 * __restrict__ Kh, _Float16 * __restrict__ Vt, int n) {
    const int np = (n + 15) & ~15, half = NV_D / 2;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) np * V_H * half) {
        return;
    }
    const int p = i % half, h = (i / half) % V_H, t = i / (half * V_H);
    float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
    if (t < n) {
        const size_t at = ((size_t) t * V_H + h) * NV_D + 2 * p;
        const float c = cs[(size_t) t * NV_D + 2 * p], s = cs[(size_t) t * NV_D + 2 * p + 1];
        const float q0 = q[at], q1 = q[at + 1];
        q[at] = q0 * c - q1 * s;
        q[at + 1] = q0 * s + q1 * c;
        k0 = k[at] * c - k[at + 1] * s;
        k1 = k[at] * s + k[at + 1] * c;
        v0 = v[at];
        v1 = v[at + 1];
    }
    _Float16 * kh = Kh + ((size_t) h * np + t) * NV_D + 2 * p;
    _Float16 * vt = Vt + ((size_t) h * NV_D + 2 * p) * np + t;
    kh[0] = (_Float16) k0;
    kh[1] = (_Float16) k1;
    vt[0] = (_Float16) v0;
    vt[np] = (_Float16) v1;
}

// elb_v_attn for heads of NV_D values, which need no padding: see there how it works. out is [n][V_H][NV_D]. Blocks of 1024
// threads, ceil(V_H * ceil(n / 8) / 32) of them.
extern "C" __global__ void elb_nv_attn(const float * __restrict__ Q, const _Float16 * __restrict__ Kh, const _Float16 * __restrict__ Vt,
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
    const float * qp = Q + ((size_t) qi * V_H + h) * NV_D;
    elb_v8h qb[NV_D / 16];
    for (int c = 0; c < NV_D / 16; ++c) {
        for (int e = 0; e < 8; ++e) {
            const int d = c * 16 + half * 8 + e;
            const float x = qp[d];
            const _Float16 hi = (_Float16) x;
            qb[c][e] = col < 8 ? hi : (_Float16) (x - (float) hi);
        }
    }
    const _Float16 * kh = Kh + (size_t) h * np * NV_D;
    const _Float16 * vt = Vt + (size_t) h * NV_D * np;
    elb_v8f acc[NV_D / 16];
    for (int c = 0; c < NV_D / 16; ++c) {
        acc[c] = (elb_v8f) {0, 0, 0, 0, 0, 0, 0, 0};
    }
    float M = -INFINITY, S = 0.0f;
#pragma clang loop unroll(disable)
    for (int j0 = 0; j0 < n; j0 += 16) {
        elb_v8f sc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < NV_D / 16; ++c) {
            elb_v8h a;
            __builtin_memcpy(&a, kh + (size_t) (j0 + col) * NV_D + c * 16 + half * 8, 16);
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
            for (int c = 0; c < NV_D / 16; ++c) {
                acc[c][e] *= f;
            }
        }
        for (int c = 0; c < NV_D / 16; ++c) {
            elb_v8h b;
            __builtin_memcpy(&b, vt + (size_t) (c * 16 + col) * np + j0 + half * 8, 16);
            acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, b, acc[c]);
        }
    }
    const float St = S + __shfl_xor(S, 16);
    for (int e = 0; e < 8; ++e) {
        const float inv = 1.0f / __shfl(St, e);
        for (int c = 0; c < NV_D / 16; ++c) {
            const float val = acc[c][e] + __shfl_xor(acc[c][e], 16);
            const int dim = c * 16 + col;
            if (half == 0 && q0 + e < n) {
                out[((size_t) (q0 + e) * V_H + h) * NV_D + dim] = val * inv;
            }
        }
    }
}

// u[i] *= SiLU(g[i]). One thread per value.
extern "C" __global__ void elb_nv_gate(float * __restrict__ u, const float * __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        u[i] *= g[i] / (1.0f + expf(-g[i]));
    }
}

// y[i] = GELU(y[i]). One thread per value.
extern "C" __global__ void elb_nv_gelu(float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = v_gelu(y[i]);
    }
}

// Patches ([n][e], row by row of a grid gw wide) to cells of 2 x 2: [n / 4][e][row][column], the same value of a cell's four
// patches together. One thread per value.
extern "C" __global__ void elb_nv_cells(const float * __restrict__ x, float * __restrict__ out, int gw, int e, int n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * e) {
        return;
    }
    const int m = i % 4, c = i / (4 * (size_t) e), cw = gw / 2;
    const int row = c / cw * 2 + m / 2, col = c % cw * 2 + m % 2;
    out[i] = x[((size_t) row * gw + col) * e + (i / 4) % e];
}
