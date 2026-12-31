//! One sparse attention layer on the host, for one token of one sequence that starts at position 0.
//! Mirrors build_layer_attn(), build_qsa_sel() and build_attn_qsa() in llama.cpp's src/models/qwen4exp.cpp.
//!
//! Every token leaves one key and one value row per key/value head, and one raw indexer key.
//! Cells are grouped in blocks of `ratio` consecutive positions. A complete block has one pooled indexer key.
//! A token reads the cells of its best-scoring complete blocks and the cells of its own, still incomplete, block.

use crate::quant::{f16_to_f32, f32_to_f16, matvec_q8_0};
use crate::qwen4::model::{AttnWeights, Hparams};

/// What the earlier tokens left behind. All rows are f16, as llama.cpp keeps them.
pub struct AttnState {
    /// cells per block
    pub ratio: usize,
    /// tokens so far; also the position of the next token
    pub n: usize,
    /// per cell: n_head_kv * head_dim
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    /// per cell: idx_dim, before norm and rotation
    pub idx_raw: Vec<u16>,
    /// per complete block: idx_dim
    pub pooled: Vec<u16>,
    /// per cell: its positions in time, by row and by column
    pub pos: Vec<[u32; 3]>,
}

impl AttnState {
    pub fn new(hp: &Hparams, il: usize) -> AttnState {
        AttnState { ratio: hp.compress[il], n: 0, k: Vec::new(), v: Vec::new(), idx_raw: Vec::new(), pooled: Vec::new(), pos: Vec::new() }
    }
}

/// The layer's output and the intermediate values a check compares.
pub struct AttnOut {
    pub q_full: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v: Vec<f32>,
    /// after norm and rotation: [n_head][head_dim] and [n_head_kv][head_dim]
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub idx_k_raw: Vec<f32>,
    /// the pooled key of the block this token completed, if it completed one
    pub pool_new: Option<Vec<f32>>,
    pub idx_q: Vec<f32>,
    /// one per complete block
    pub scores: Vec<f32>,
    /// the cells the attention read, ascending
    pub cells: Vec<u32>,
    pub pregate: Vec<f32>,
    pub out: Vec<f32>,
}

pub(crate) fn to_bf16(x: f32) -> f32 {
    let i = x.to_bits();
    f32::from_bits((i.wrapping_add(0x7fff + ((i >> 16) & 1)) >> 16) << 16)
}

/// y = W x for a matrix stored as BF16: ggml rounds x to BF16 first.
pub fn matvec_bf16(w: &[f32], x: &[f32], y: &mut [f32]) {
    let xr: Vec<f32> = x.iter().map(|v| to_bf16(*v)).collect();
    for (out, row) in y.iter_mut().zip(w.chunks_exact(x.len())) {
        *out = row.iter().zip(&xr).map(|(a, b)| a * b).sum();
    }
}

fn rms_norm(x: &mut [f32], gain: &[f32], eps: f32) {
    for head in x.chunks_exact_mut(gain.len()) {
        let mean = head.iter().map(|v| v * v).sum::<f32>() / gain.len() as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        head.iter_mut().zip(gain).for_each(|(v, g)| *v = *v * scale * g);
    }
}

/// Rotary position: value i of the first `dims / 2` pairs with value i + dims / 2, by pos * base^(-2i / dims).
/// The rest of the head is left as it is. For text every position section holds the same position.
#[cfg(test)]
pub fn rope(head: &mut [f32], pos: usize, dims: usize, base: f32) {
    rope3(head, [pos as u32; 3], dims, base)
}

/// `rope` with three positions (in time, by row, by column): pair i turns by the position i % 3.
pub fn rope3(head: &mut [f32], pos: [u32; 3], dims: usize, base: f32) {
    let step = base.powf(-2.0 / dims as f32);
    let mut theta = pos.map(|p| p as f32);
    for i in 0..dims / 2 {
        let (sin, cos) = (theta[i % 3].sin(), theta[i % 3].cos());
        let (a, b) = (head[i], head[i + dims / 2]);
        head[i] = a * cos - b * sin;
        head[i + dims / 2] = a * sin + b * cos;
        theta.iter_mut().for_each(|t| *t *= step);
    }
}

fn from_f16(row: &[u16]) -> impl Iterator<Item = f32> + '_ {
    row.iter().map(|h| f16_to_f32(*h))
}

/// The cells a token at position `pos` reads: the cells of the `top_k / ratio` best complete blocks,
/// then its own incomplete block. `scores` has one entry per complete block. Ascending.
/// Equal scores go to the earlier block; llama.cpp leaves that order open.
pub fn select(scores: &[f32], pos: usize, ratio: usize, top_k: usize) -> Vec<u32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order.truncate(top_k / ratio);
    let mut cells: Vec<u32> = order.iter().flat_map(|b| (b * ratio..(b + 1) * ratio).map(|c| c as u32)).collect();
    cells.extend((scores.len() * ratio..=pos).map(|c| c as u32));
    cells.sort_unstable();
    cells
}

/// One token of text: its three positions are all its index. `st` takes the token in.
pub fn step(hp: &Hparams, w: &AttnWeights, st: &mut AttnState, x: &[f32]) -> AttnOut {
    step_at(hp, w, st, x, [st.n as u32; 3])
}

/// `step` for a token whose positions are not its index: `at` is its position in time, by row and by column.
pub fn step_at(hp: &Hparams, w: &AttnWeights, st: &mut AttnState, x: &[f32], at: [u32; 3]) -> AttnOut {
    let (d, nh, nkv, di) = (hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
    let pos = st.n;
    st.pos.push(at);

    // indexer: store this token's raw key, pool the block it completes, score the complete blocks
    let mut idx_k_raw = vec![0f32; di];
    matvec_bf16(&w.idx_k, x, &mut idx_k_raw);
    st.idx_raw.extend(idx_k_raw.iter().map(|v| f32_to_f16(*v)));
    let mut pool_new = None;
    if (pos + 1).is_multiple_of(st.ratio) {
        let first = pos + 1 - st.ratio;
        let mut pooled = vec![0f32; di];
        for cell in first..=pos {
            pooled.iter_mut().zip(from_f16(&st.idx_raw[cell * di..(cell + 1) * di])).for_each(|(p, v)| *p += v);
        }
        pooled.iter_mut().for_each(|p| *p *= 1.0 / st.ratio as f32);
        rms_norm(&mut pooled, &w.idx_k_norm, hp.rms_eps);
        // a block's key is rotated to the position of its first cell
        rope3(&mut pooled, st.pos[first], hp.rope_dims, hp.rope_base);
        st.pooled.extend(pooled.iter().map(|v| f32_to_f16(*v)));
        pool_new = Some(pooled);
    }
    let mut idx_q = vec![0f32; hp.idx_heads * di];
    matvec_bf16(&w.idx_q, x, &mut idx_q);
    rms_norm(&mut idx_q, &w.idx_q_norm, hp.rms_eps);
    idx_q.chunks_exact_mut(di).for_each(|h| rope3(h, at, hp.rope_dims, hp.rope_base));
    let head_weight = 1.0 / (di as f32).sqrt();
    let scores: Vec<f32> = st
        .pooled
        .chunks_exact(di)
        .map(|key| {
            let key: Vec<f32> = from_f16(key).collect();
            idx_q.chunks_exact(di).map(|q| q.iter().zip(&key).map(|(a, b)| a * b).sum::<f32>().max(0.0) * head_weight).sum()
        })
        .collect();
    let cells = select(&scores, pos, st.ratio, hp.idx_top_k);

    // query, key, value
    let mut q_full = vec![0f32; nh * 2 * d];
    let mut k_proj = vec![0f32; nkv * d];
    let mut v = vec![0f32; nkv * d];
    matvec_q8_0(&w.q, x, &mut q_full);
    matvec_q8_0(&w.k, x, &mut k_proj);
    matvec_q8_0(&w.v, x, &mut v);
    let mut q: Vec<f32> = q_full.chunks_exact(2 * d).flat_map(|h| h[..d].iter().copied()).collect();
    rms_norm(&mut q, &w.q_norm, hp.rms_eps);
    q.chunks_exact_mut(d).for_each(|h| rope3(h, at, hp.rope_dims, hp.rope_base));
    let mut k = k_proj.clone();
    rms_norm(&mut k, &w.k_norm, hp.rms_eps);
    k.chunks_exact_mut(d).for_each(|h| rope3(h, at, hp.rope_dims, hp.rope_base));
    st.k.extend(k.iter().map(|x| f32_to_f16(*x)));
    st.v.extend(v.iter().map(|x| f32_to_f16(*x)));
    st.n += 1;

    // attention over the chosen cells; each key/value head serves n_head / n_head_kv query heads
    let scale = 1.0 / (d as f32).sqrt();
    let mut pregate = vec![0f32; nh * d];
    for h in 0..nh {
        let kv = h / (nh / nkv);
        // the query stays f32; keys and values are read back as the f16 they were stored as
        let qh = &q[h * d..(h + 1) * d];
        let s: Vec<f32> = cells
            .iter()
            .map(|&c| {
                let at = (c as usize * nkv + kv) * d;
                from_f16(&st.k[at..at + d]).zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let max = s.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x));
        let acc = &mut pregate[h * d..(h + 1) * d];
        let mut sum = 0f32;
        for (&c, s) in cells.iter().zip(&s) {
            let p = (s - max).exp();
            sum += p;
            let at = (c as usize * nkv + kv) * d;
            acc.iter_mut().zip(from_f16(&st.v[at..at + d])).for_each(|(a, x)| *a += p * x);
        }
        acc.iter_mut().for_each(|a| *a /= sum);
    }

    // each query head gates its own output
    let gated: Vec<f32> = pregate.iter().enumerate().map(|(i, a)| a / (1.0 + (-q_full[(i / d) * 2 * d + d + i % d]).exp())).collect();
    let mut out = vec![0f32; hp.n_embd];
    matvec_q8_0(&w.out, &gated, &mut out);
    AttnOut { q_full, k_proj, v, q, k, idx_k_raw, pool_new, idx_q, scores, cells, pregate, out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_equal_positions_turn_as_one() {
        let h: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut a, mut b, mut c) = (h.clone(), h.clone(), h.clone());
        rope(&mut a, 1234, 64, 1e7);
        rope3(&mut b, [1234; 3], 64, 1e7);
        assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        // pair i turns by position i % 3: with the second position changed, pairs 1, 4, 7, ... change and no other
        rope3(&mut c, [1234, 99, 1234], 64, 1e7);
        for i in 0..32 {
            assert_eq!(a[i] != c[i] || a[i + 32] != c[i + 32], i % 3 == 1, "pair {i}");
        }
    }

    #[test]
    fn select_keeps_the_best_blocks_and_the_tail() {
        // position 13 with blocks of 4: blocks 0..2 are complete, cells 12 and 13 are the tail
        let scores = [0.5, 2.0, 1.0];
        assert_eq!(select(&scores, 13, 4, 8), [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
        assert_eq!(select(&scores, 13, 4, 4), [4, 5, 6, 7, 12, 13]);
        assert_eq!(select(&scores, 13, 4, 2048), (0..14).collect::<Vec<u32>>());
        // position 11 completes block 2: no tail
        assert_eq!(select(&scores, 11, 4, 4), [4, 5, 6, 7]);
        assert_eq!(select(&[], 2, 4, 2048), [0, 1, 2]);
        assert_eq!(select(&[0.0, 0.0, 0.0], 12, 4, 8), [0, 1, 2, 3, 4, 5, 6, 7, 12]);
    }

    #[test]
    fn rope_rotates_pairs_and_keeps_the_rest() {
        let mut h = vec![1.0f32; 8];
        rope(&mut h, 0, 4, 10000.0);
        assert_eq!(h, [1.0; 8]);
        rope(&mut h, 3, 4, 10000.0);
        let (s, c) = (3f32.sin(), 3f32.cos());
        assert!((h[0] - (c - s)).abs() < 1e-6 && (h[2] - (s + c)).abs() < 1e-6);
        assert_eq!(&h[4..], [1.0; 4]);
        assert!((h[0] * h[0] + h[2] * h[2] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(to_bf16(1.0), 1.0);
        assert_eq!(to_bf16(f32::from_bits(0x3f80_8000)), 1.0);
        assert_eq!(to_bf16(f32::from_bits(0x3f81_8000)).to_bits(), 0x3f82_0000);
    }
}
