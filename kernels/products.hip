// Matrix products that are not over experts: Q8_0, regrouped Q8_0 and Q6_K, f32, BF16. First the self-test kernel.
#pragma once
#include "common.hip"

extern "C" __global__ void elb_selftest_scale(const float * x, float * y, float a, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i];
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

// Activations in 16 bits, for the products named _wide: 64 bytes per block of 32, see put_q16
extern "C" __global__ void elb_quant_q16(const float * __restrict__ x, int n_blk, int8_t * __restrict__ q, float * __restrict__ d) {
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b < n_blk) {
        const int lane = threadIdx.x & 31;
        put_q16(x[(size_t) b * 32 + lane], lane, q + (size_t) b * 64, d + b);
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
// Q5: weights of a Q5_K matrix, scale * q - minimum with q from 0 to 31, one scale and one minimum for a block of 32.
// A record has per row the block of 256's f16 scale and f16 scale of the minimums, then the 6-bit scale and minimum of
// the 32, a byte each, then the values. The minimums meet the sum of the 32 activations, which the matrix instruction
// gives for a row of ones.
// WIDE: x in 16 bits as elb_quant_q16 writes it, for the mixes. The high and the low bytes meet the same weights; the sum
// of a block stays below 2^28, so it is exact.
// GLU: the rows are in groups of 4 gate rows, then the 4 up rows of the same indices; n_out counts both, and
// y[t][n_out / 2] is silu(gate) * up.
static constexpr int Q8G_REC = 544;
static constexpr int Q6G_REC = 640;
static constexpr int Q5G_REC = 608;
static constexpr int Q8G_SEG = 8;

// A lane's part of a record: for 8 rows their scales, and of one row the 16 values it brings to the products
enum elb_mvg_fmt { G8, G6, G5 };
template <elb_mvg_fmt F>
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
struct elb_mvg_w<G6> {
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

template <>
struct elb_mvg_w<G5> {
    static constexpr int REC = Q5G_REC;
    elb_v8h d, dmin;
    uint8_t sc[8], mn[8];
    elb_v2i w0, w1;
    __device__ __attribute__((always_inline)) void load(const uint8_t * p, int col, int half) {
        __builtin_memcpy(&d, p + half * 16, 16);
        __builtin_memcpy(&dmin, p + 32 + half * 16, 16);
        __builtin_memcpy(sc, p + 64 + half * 8, 8);
        __builtin_memcpy(mn, p + 80 + half * 8, 8);
        __builtin_memcpy(&w0, p + 96 + col * 32 + half * 16, 8);
        __builtin_memcpy(&w1, p + 96 + col * 32 + half * 16 + 8, 8);
    }
};

// The 16 activations a lane brings to a block, for the values `elb_mvg_w` loads
template <elb_mvg_fmt F, bool WIDE>
struct elb_mvg_x {
    static constexpr int PER_VALUE = 1;  // bytes
    elb_v2i a0, a1;
    __device__ __attribute__((always_inline)) void load(const int8_t * p, int half) {
        __builtin_memcpy(&a0, p + half * (F == G6 ? 8 : 16), 8);
        __builtin_memcpy(&a1, p + half * (F == G6 ? 8 : 16) + (F == G6 ? 16 : 8), 8);
    }
};
template <elb_mvg_fmt F>
struct elb_mvg_x<F, true> {
    static constexpr int PER_VALUE = 2;
    elb_mvg_x<F, false> high, low;
    __device__ __attribute__((always_inline)) void load(const int8_t * p, int half) {
        high.load(p, half);
        low.load(p + 32, half);
    }
};

// Per row the integer sum of the products of w0 with a0 of x, or of w1 with a1, or of both
template <bool FIRST, bool SECOND, elb_mvg_fmt F>
__device__ __attribute__((always_inline)) inline elb_v8i mvg_sum(elb_v2i w0, elb_v2i w1, const elb_mvg_x<F, false> & x, elb_v8i c = {0, 0, 0, 0, 0, 0, 0, 0}) {
    if constexpr (FIRST) {
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, w0, true, x.a0, c, false);
    }
    if constexpr (SECOND) {
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, w1, true, x.a1, c, false);
    }
    return c;
}
template <bool FIRST, bool SECOND, elb_mvg_fmt F>
__device__ __attribute__((always_inline)) inline elb_v8i mvg_sum(elb_v2i w0, elb_v2i w1, const elb_mvg_x<F, true> & x) {
    return mvg_sum<FIRST, SECOND, F>(w0, w1, x.low, mvg_sum<FIRST, SECOND, F>(w0, w1, x.high) * 256);
}

// Adds a block's products to the sums of 8 rows. ud: the scale of the activations
template <elb_mvg_fmt F, bool WIDE>
__device__ __attribute__((always_inline)) inline void mvg_add(const elb_mvg_w<F> & w, const elb_mvg_x<F, WIDE> & x, float ud, float (&seg)[8]) {
    if constexpr (F == G6) {
        const elb_v8i c = mvg_sum<true, false, F>(w.w0, w.w1, x);
        const elb_v8i e = mvg_sum<false, true, F>(w.w0, w.w1, x);
        for (int q = 0; q < 8; ++q) {
            seg[q] = __builtin_fmaf(w.d0[q] * ud, (float) c[q], seg[q]);
            seg[q] = __builtin_fmaf(w.d1[q] * ud, (float) e[q], seg[q]);
        }
    } else if constexpr (F == G5) {
        const elb_v2i ones = {0x01010101, 0x01010101};
        const elb_v8i c = mvg_sum<true, true, F>(w.w0, w.w1, x);
        const elb_v8i e = mvg_sum<true, true, F>(ones, ones, x);
        for (int q = 0; q < 8; ++q) {
            const float low = ((float) w.dmin[q] * (float) w.mn[q]) * (float) e[q];
            seg[q] = __builtin_fmaf(__builtin_fmaf((float) w.d[q] * (float) w.sc[q], (float) c[q], -low), ud, seg[q]);
        }
    } else {
        const elb_v8i c = mvg_sum<true, true, F>(w.w0, w.w1, x);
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
template <elb_mvg_fmt F, int NG, bool GLU, bool WIDE = false>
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
    constexpr int REC = elb_mvg_w<F>::REC;
    const uint8_t * wp = W + (size_t) rg * n_blk * REC;
    const int8_t * xp[NG];
    const float * dp[NG];
    for (int g = 0; g < NG; ++g) {
        // a token past the last is the last
        const int t = (tg0 + g) * 16 + col;
        const size_t tt = t < n_tok ? t : n_tok - 1;
        xp[g] = xq + tt * x_stride * elb_mvg_x<F, WIDE>::PER_VALUE;
        dp[g] = xd + tt * (x_stride / 32);
    }
    float tot[NG][8];
#pragma clang loop unroll(disable)
    for (int b0 = 0; b0 < n_blk; b0 += Q8G_SEG) {
        elb_mvg_w<F> w[Q8G_SEG];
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
                elb_mvg_x<F, WIDE> x;
                x.load(xp[g] + (size_t) (b0 + i) * 32 * elb_mvg_x<F, WIDE>::PER_VALUE, half);
                mvg_add<F, WIDE>(w[i], x, dp[g][b0 + i], seg[g]);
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
// most 1024; the grid is ceil(n_out / 16). WIDE takes any number of tokens, for matrices with too few rows to keep the
// device busy in mvg_g: the grid is then ceil(n_out / 16) * ceil(n_tok / 16).
template <elb_mvg_fmt F, bool GLU, bool WIDE = false>
__device__ inline void mvgs_g(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y,
                                 int n_in, int n_out, float scale, int silu_rows, int n_tok, int x_stride, int y_stride) {
    __shared__ float sh[32][32][8];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15, s = threadIdx.x >> 5;
    const int n_rg = (n_out + 15) / 16;
    const int rg = WIDE ? blockIdx.x % n_rg : blockIdx.x;
    const int tok = WIDE ? (int) (blockIdx.x / n_rg) * 16 + col : col;
    const int n_blk = n_in / 32, n_seg = n_blk / Q8G_SEG;
    const size_t tt = tok < n_tok ? tok : n_tok - 1;
    constexpr int REC = elb_mvg_w<F>::REC;
    const uint8_t * wp = W + ((size_t) rg * n_blk + s * Q8G_SEG) * REC;
    const int8_t * xp = xq + tt * x_stride * elb_mvg_x<F, WIDE>::PER_VALUE + (size_t) s * Q8G_SEG * 32 * elb_mvg_x<F, WIDE>::PER_VALUE;
    const float * dp = xd + tt * (x_stride / 32) + s * Q8G_SEG;
    elb_mvg_w<F> w[Q8G_SEG];
    elb_mvg_x<F, WIDE> x[Q8G_SEG];
    float ud[Q8G_SEG];
    for (int i = 0; i < Q8G_SEG; ++i) {
        w[i].load(wp + (size_t) i * REC, col, half);
        ud[i] = dp[i];
        x[i].load(xp + i * 32 * elb_mvg_x<F, WIDE>::PER_VALUE, half);
    }
    float seg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < Q8G_SEG; ++i) {
        mvg_add<F, WIDE>(w[i], x[i], ud[i], seg);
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
    if (tok < n_tok) {
        q8g_write<GLU>(seg, y + (size_t) tok * y_stride, rg, half, n_out, scale, silu_rows);
    }
}

// elb_mvgs_q8_0 with scale 1 and no silu rows, for up to three matrices of one x end to end in W: rows below r1
// go to y0, rows below r2 to y1, the others to y2, each with its own stride. r1 and r2 are multiples of 16.
// The same bits as a launch per matrix.
template <elb_mvg_fmt F>
__device__ inline void mvgsp_g(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ y0,
                                          float * __restrict__ y1, float * __restrict__ y2, int n_in, int r1, int r2, int n_out, int n_tok, int x_stride,
                                          int s0, int s1, int s2) {
    __shared__ float sh[32][32][8];
    const int lane = threadIdx.x & 31, half = lane >> 4, col = lane & 15, s = threadIdx.x >> 5;
    const int rg = blockIdx.x;
    const int n_blk = n_in / 32, n_seg = n_blk / Q8G_SEG;
    const size_t tt = col < n_tok ? col : n_tok - 1;
    constexpr int REC = elb_mvg_w<F>::REC;
    const uint8_t * wp = W + ((size_t) rg * n_blk + s * Q8G_SEG) * REC;
    const int8_t * xp = xq + tt * x_stride * elb_mvg_x<F, false>::PER_VALUE + (size_t) s * Q8G_SEG * 32 * elb_mvg_x<F, false>::PER_VALUE;
    const float * dp = xd + tt * (x_stride / 32) + s * Q8G_SEG;
    elb_mvg_w<F> w[Q8G_SEG];
    elb_mvg_x<F, false> x[Q8G_SEG];
    float ud[Q8G_SEG];
    for (int i = 0; i < Q8G_SEG; ++i) {
        w[i].load(wp + (size_t) i * REC, col, half);
        ud[i] = dp[i];
        x[i].load(xp + i * 32 * elb_mvg_x<F, false>::PER_VALUE, half);
    }
    float seg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < Q8G_SEG; ++i) {
        mvg_add<F, false>(w[i], x[i], ud[i], seg);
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
ELBOW_MVG(elb_mvg1_q8_0, (mvg_g<G8, 1, false>)) ELBOW_MVG(elb_mvg2_q8_0, (mvg_g<G8, 2, false>)) ELBOW_MVG(elb_mvgs_q8_0, (mvgs_g<G8, false>))
ELBOW_MVG(elb_mvg1_glu_q8_0, (mvg_g<G8, 1, true>)) ELBOW_MVG(elb_mvg2_glu_q8_0, (mvg_g<G8, 2, true>)) ELBOW_MVG(elb_mvgs_glu_q8_0, (mvgs_g<G8, true>))
ELBOW_MVG(elb_mvg1_q6_k, (mvg_g<G6, 1, false>)) ELBOW_MVG(elb_mvg2_q6_k, (mvg_g<G6, 2, false>)) ELBOW_MVG(elb_mvgs_q6_k, (mvgs_g<G6, false>))
ELBOW_MVG(elb_mvg1_glu_q6_k, (mvg_g<G6, 1, true>)) ELBOW_MVG(elb_mvg2_glu_q6_k, (mvg_g<G6, 2, true>)) ELBOW_MVG(elb_mvgs_glu_q6_k, (mvgs_g<G6, true>))
ELBOW_MVG(elb_mvg1_q5_k, (mvg_g<G5, 1, false>)) ELBOW_MVG(elb_mvg2_q5_k, (mvg_g<G5, 2, false>)) ELBOW_MVG(elb_mvgs_q5_k, (mvgs_g<G5, false>))
ELBOW_MVG(elb_mvg1_glu_q5_k, (mvg_g<G5, 1, true>)) ELBOW_MVG(elb_mvg2_glu_q5_k, (mvg_g<G5, 2, true>)) ELBOW_MVG(elb_mvgs_glu_q5_k, (mvgs_g<G5, true>))
ELBOW_MVG(elb_mvg1_wide_q8_0, (mvg_g<G8, 1, false, true>)) ELBOW_MVG(elb_mvg2_wide_q8_0, (mvg_g<G8, 2, false, true>)) ELBOW_MVG(elb_mvgs_wide_q8_0, (mvgs_g<G8, false, true>))
ELBOW_MVG(elb_mvg1_wide_q6_k, (mvg_g<G6, 1, false, true>)) ELBOW_MVG(elb_mvg2_wide_q6_k, (mvg_g<G6, 2, false, true>)) ELBOW_MVG(elb_mvgs_wide_q6_k, (mvgs_g<G6, false, true>))
ELBOW_MVG(elb_mvg1_wide_q5_k, (mvg_g<G5, 1, false, true>)) ELBOW_MVG(elb_mvg2_wide_q5_k, (mvg_g<G5, 2, false, true>)) ELBOW_MVG(elb_mvgs_wide_q5_k, (mvgs_g<G5, false, true>))
#undef ELBOW_MVG

#define ELBOW_MVGSP(name, fmt)                                                                                                                   \
    extern "C" __global__ void name(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,           \
                                    float * __restrict__ y0, float * __restrict__ y1, float * __restrict__ y2, int n_in, int r1, int r2,     \
                                    int n_out, int n_tok, int x_stride, int s0, int s1, int s2) {                                            \
        mvgsp_g<fmt>(W, xq, xd, y0, y1, y2, n_in, r1, r2, n_out, n_tok, x_stride, s0, s1, s2);                                               \
    }
ELBOW_MVGSP(elb_mvgsp_q8_0, G8) ELBOW_MVGSP(elb_mvgsp_q6_k, G6) ELBOW_MVGSP(elb_mvgsp_q5_k, G5)
#undef ELBOW_MVGSP
