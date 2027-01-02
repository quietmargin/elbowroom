// What the kernels share: block layouts, reductions over a wave or a block, small vector types.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

static constexpr int Q8_BLK  = 34;  // f16 scale + 32 x int8
static constexpr int Q5K_BLK = 176; // 256 weights: f16 scale, f16 scale of the minimums, 12 bytes of scales and minimums, 32 of high bits, 128 low nibbles
static constexpr int Q4K_BLK = 144; // Q5_K without the 32 bytes of high bits
static constexpr int Q6K_BLK = 210; // 256 weights: 128 low nibbles, 64 high bit pairs, 16 x int8 scales, f16 scale

typedef int elb_v2i __attribute__((ext_vector_type(2)));
typedef int elb_v4i __attribute__((ext_vector_type(4)));
typedef int elb_v8i __attribute__((ext_vector_type(8)));
typedef short elb_v8s __attribute__((ext_vector_type(8)));
typedef float elb_v8f __attribute__((ext_vector_type(8)));
typedef unsigned elb_v8u __attribute__((ext_vector_type(8)));
typedef _Float16 elb_v8h __attribute__((ext_vector_type(8)));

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

__device__ inline float ld_f16(const uint16_t * p) {
    return ld_f16((const uint8_t *) p);
}

__device__ inline void st_f16(uint16_t * p, float v) {
    const _Float16 h = (_Float16) v;
    __builtin_memcpy(p, &h, 2);
}

// A wave's 32 activations in 16 bits, 256 * high + low with both from -128 to 127: q gets the 32 high bytes, then the 32 low
// ones, d the scale
__device__ __attribute__((always_inline)) inline void put_q16(float v, int lane, int8_t * __restrict__ q, float * __restrict__ d) {
    const float amax = wave_max(fabsf(v));
    const int i = (int) __builtin_rintf(amax > 0.0f ? v * (32639.0f / amax) : 0.0f);
    const int low = (int8_t) (i & 255);
    q[lane] = (int8_t) ((i - low) >> 8);
    q[32 + lane] = (int8_t) low;
    if (lane == 0) {
        *d = amax / 32639.0f;
    }
}
