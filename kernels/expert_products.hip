// Products over the experts of a step or a read, Q6_K, Q5_K, Q4_K and Q8_0, and the activations they take.
#pragma once
#include "common.hip"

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

// ---- Q5_K and Q4_K expert products in tiles. A weight is scale * q - minimum with q of 5 or 4 bits, and a scale and a minimum for 32 weights. The order of sums is that of the Q6_K tiles, but a quarter of a block (64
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

// The N * 4 weights from weight 16 * p + at on as bytes from 0 to 31, or to 15 with Q4; within sub-block p of 16
template <bool Q4, int N>
__device__ __attribute__((always_inline)) inline void q5k_load(const uint8_t * blk, int p, int at, int (&w)[N]) {
    const int quarter = p >> 2, high = (p >> 1) & 1, l = (p & 1) * 16 + at;
    int lo[N];
    __builtin_memcpy(lo, blk + (Q4 ? 16 : 48) + quarter * 32 + l, 4 * N);
    if constexpr (Q4) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            w[j] = (high ? lo[j] >> 4 : lo[j]) & 0x0F0F0F0F;
        }
    } else {
        int hi[N];
        __builtin_memcpy(hi, blk + 16 + l, 4 * N);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            w[j] = ((high ? lo[j] >> 4 : lo[j]) & 0x0F0F0F0F) | (((hi[j] >> (2 * quarter + high)) & 0x01010101) << 4);
        }
    }
}

// Read form: the lists, the work and the grid of mvq_q6_k.
template <bool Q4, int G, int LB>
__device__ inline void mvq_q5_k(const uint64_t * __restrict__ addr, const int * __restrict__ span, const int * __restrict__ sels,
                                const int * __restrict__ work, size_t mat_off, const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                int x_div, int n_out, float * __restrict__ y) {
    constexpr int n_blk = 1 << LB, n_in = 256 << LB, BLK = Q4 ? Q4K_BLK : Q5K_BLK;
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
    const uint8_t * wr = (const uint8_t *) addr[wk[0]] + mat_off + (size_t) row * n_blk * BLK;
    const int8_t * xb[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int tc = (wk[1] + (g < ng ? g : 0)) * 16 + col;
        xb[g] = xq + (size_t) (sels[first + (tc < count ? tc : count - 1)] / x_div) * n_in + half * 8;
    }
    auto leaf = [&](int b, float (&out)[G][8]) __attribute__((always_inline)) {
        const uint8_t * blk = wr + (size_t) b * BLK;
        const float d = ld_f16(blk), dmin = ld_f16(blk + 2);
        elb_v2i w[16];
        float dsc[8];
        int mn[8];
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            int v[2];
            q5k_load<Q4, 2>(blk, p, half * 8, v);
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
    mvq_q5_k<false, 2, 3>(addr, span, sels, work, mat_off, xq, xd, x_div, n_out, y);
}
extern "C" __global__ void elb_mvq_q5_k_b1(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                           const float * xd, int x_div, int n_out, float * y) {
    mvq_q5_k<false, 2, 1>(addr, span, sels, work, mat_off, xq, xd, x_div, n_out, y);
}
extern "C" __global__ void elb_mvq_q4_k_b3(const uint64_t * addr, const int * span, const int * sels, const int * work, size_t mat_off, const int8_t * xq,
                                           const float * xd, int x_div, int n_out, float * y) {
    mvq_q5_k<true, 2, 3>(addr, span, sels, work, mat_off, xq, xd, x_div, n_out, y);
}

// The step form: the arguments and the grid of mvqs_q6_k, with NM and LR as there.
template <bool Q4, int NM, int LR>
__device__ inline void mvqs_q5_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes,
                                 size_t mat_off, size_t mat_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in,
                                 int n_out, float * __restrict__ ya, float * __restrict__ yb) {
    constexpr int n_blk = LR / 4, rw = 32 / LR, BLK = Q4 ? Q4K_BLK : Q5K_BLK;
    const int lane = threadIdx.x & 31, ql = lane % LR;
    const int bps = (n_out + 32 * rw - 1) / (32 * rw);
    const int row = ((blockIdx.x % bps) * 32 + (threadIdx.x >> 5)) * rw + lane / LR;
    if (row >= n_out) {
        return;
    }
    int e[5];
    __builtin_memcpy(e, uniq + (size_t) (blockIdx.x / bps) * 5, sizeof(e));
    if (e[0] < 0) {
        return;
    }
    const int b = ql >> 2, k = ql & 3;
    const uint8_t * blk = chunks[e[0] / per_chunk] + (size_t) (e[0] % per_chunk) * slot_bytes + mat_off + ((size_t) row * n_blk + b) * BLK;
    float seg[NM][4] = {};
    int low[NM][4] = {};
    for (int j = 2 * k; j < 2 * k + 2; ++j) {
        int w[NM][2][4], mn[NM];
        float dsc[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const uint8_t * bm = blk + (size_t) m * mat_bytes;
            int sc;
            q5k_scale_min(bm, j, sc, mn[m]);
            dsc[m] = ld_f16(bm) * (float) sc;
            q5k_load<Q4, 4>(bm, 2 * j, 0, w[m][0]);
            q5k_load<Q4, 4>(bm, 2 * j + 1, 0, w[m][1]);
        }
        for (int s = 0; s < 4 && e[1 + s] >= 0; ++s) {
            const size_t x = e[1 + s] / x_div;
            int u[8];
            __builtin_memcpy(u, xq + x * n_in + (size_t) b * 256 + j * 32, 32);
            const float ud = xd[x * n_blk + b];
            int sum = 0, c[NM] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum = dp4a(0x01010101, u[i], sum);
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    c[m] = dp4a(w[m][i >> 2][i & 3], u[i], c[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                seg[m][s] = seg[m][s] + (dsc[m] * (float) c[m]) * ud;
                low[m][s] += mn[m] * sum;
            }
        }
    }
    float dmin[NM];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        dmin[m] = ld_f16(blk + (size_t) m * mat_bytes + 2);
    }
    for (int s = 0; s < 4 && e[1 + s] >= 0; ++s) {
        const float ud = xd[(size_t) (e[1 + s] / x_div) * n_blk + b];
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            float v = seg[m][s] - (dmin[m] * (float) low[m][s]) * ud;
            for (int o = 1; o < LR; o <<= 1) {
                v += __shfl_xor(v, o);
            }
            if (ql == 0) {
                (m == 0 ? ya : yb)[(size_t) e[1 + s] * n_out + row] = v;
            }
        }
    }
}

extern "C" __global__ void elb_mvqs2_q5_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes,
                                          size_t mat_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in, int n_out,
                                          float * __restrict__ ya, float * __restrict__ yb) {
    mvqs_q5_k<false, 2, 32>(chunks, per_chunk, uniq, slot_bytes, 0, mat_bytes, xq, xd, x_div, n_in, n_out, ya, yb);
}
extern "C" __global__ void elb_mvqs2_q4_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes,
                                          size_t mat_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in, int n_out,
                                          float * __restrict__ ya, float * __restrict__ yb) {
    mvqs_q5_k<true, 2, 32>(chunks, per_chunk, uniq, slot_bytes, 0, mat_bytes, xq, xd, x_div, n_in, n_out, ya, yb);
}
extern "C" __global__ void elb_mvqs_q5_k(const uint8_t * const * __restrict__ chunks, int per_chunk, const int * __restrict__ uniq, size_t slot_bytes,
                                         size_t mat_off, const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_div, int n_in, int n_out,
                                         float * __restrict__ y) {
    mvqs_q5_k<false, 1, 8>(chunks, per_chunk, uniq, slot_bytes, mat_off, 0, xq, xd, x_div, n_in, n_out, y, nullptr);
}
