// Experts, all but their products: routing, the plan and copies of the bank, activation and sum.
#pragma once
#include "common.hip"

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
