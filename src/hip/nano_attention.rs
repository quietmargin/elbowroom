//! Wrappers of `kernels/nano_attention.hip`: the attention layers of Mistral 5 Nano.

use super::args::{args, NULL};
use super::memory::DevBuf;
use super::nano_streams::NS_WIDTH;
use super::{need, Gpu, Kernel};

/// The sizes the kernels are made for: query heads, values of a head; the same of the indexer.
pub const NA_HEADS: usize = 16;
pub const NA_HEAD: usize = 256;
pub const NA_IDX_HEADS: usize = 4;
pub const NA_IDX: usize = 128;
/// Values of a token's key, value and indexer key.
pub const NA_ROWS: usize = 2 * NA_HEAD + NA_IDX;
/// Values of a token's queries.
pub const NA_QUERY: usize = NA_HEADS * NA_HEAD;

/// The most tokens elb_na_pick chooses among, and the most it can choose.
pub const NA_PICK_MOST: usize = 262_144;
pub const NA_PICK_ROOM: usize = 4096;

/// The kernels of an attention layer.
pub struct NaKernels {
    store: Kernel,
    norm: Kernel,
    index: Kernel,
    pick: Kernel,
    /// for more tokens than that
    pick_any: Kernel,
    scores_1: Kernel,
    scores_8: Kernel,
    softmax: Kernel,
    mix_4: Kernel,
    mix_8: Kernel,
}

impl NaKernels {
    pub fn new(gpu: &Gpu) -> Result<NaKernels, String> {
        Ok(NaKernels {
            store: gpu.kernel("elb_na_store")?,
            norm: gpu.kernel("elb_na_norm")?,
            index: gpu.kernel("elb_na_index")?,
            pick: gpu.kernel("elb_na_pick")?,
            pick_any: gpu.kernel("elb_idx_pick_w")?,
            scores_1: gpu.kernel("elb_na_scores_1")?,
            scores_8: gpu.kernel("elb_na_scores_8")?,
            softmax: gpu.kernel("elb_attn_softmax_w")?,
            mix_4: gpu.kernel("elb_na_mix_4")?,
            mix_8: gpu.kernel("elb_na_mix_8")?,
        })
    }
}

/// Weight and bias of a LayerNorm.
pub struct LayerGain {
    pub gain: DevBuf<f32>,
    pub bias: DevBuf<f32>,
}

/// The rows of earlier tokens: [tokens][NA_HEAD] keys and values, [tokens][NA_IDX] indexer keys.
pub struct NaCaches {
    pub k: DevBuf<u16>,
    pub v: DevBuf<u16>,
    pub idx: DevBuf<u16>,
}

impl NaCaches {
    /// The tokens there is room for.
    pub fn cap(&self) -> usize {
        (self.k.len / NA_HEAD).min(self.v.len / NA_HEAD).min(self.idx.len / NA_IDX)
    }
}

/// Which tokens each token of a launch reads: `lists` has 0, 1, 2, ... in row 0, and in row 1 + i the `top_k` chosen
/// for token i, if it is past that many. Rows are `top_k` long.
pub struct NaLists {
    pub lists: DevBuf<i32>,
    pub top_k: usize,
}

impl Gpu {
    /// elb_na_store: the rows of `t` tokens from `pos0` on. x is [t][NA_ROWS].
    pub fn na_store(&self, k: &NaKernels, x: &DevBuf<f32>, pos0: usize, t: usize, norm: &LayerGain, eps: f32, to: &NaCaches) -> Result<(), String> {
        need(t > 0 && x.len >= t * NA_ROWS && norm.gain.len == NA_IDX && norm.bias.len == NA_IDX, "na_store: size mismatch")?;
        need(pos0 + t <= to.cap(), "na_store: outside the caches")?;
        // SAFETY: the parameters of elb_na_store in order, sizes checked above.
        unsafe {
            self.launch(&k.store, t as u32, 256, &args![x.arg(), pos0 as i32, norm.gain.arg(), norm.bias.arg(), eps, to.k.arg(), to.v.arg(), to.idx.arg()])
        }
    }

    /// elb_na_norm: LayerNorm of `t` inputs, [t][NS_WIDTH], for a Q8_0 product, and what each head of the indexer counts
    /// for: `w` . x, [t][NA_IDX_HEADS].
    pub fn na_norm(
        &self,
        k: &NaKernels,
        x: &DevBuf<f32>,
        t: usize,
        norm: &LayerGain,
        eps: f32,
        w: &DevBuf<f32>,
        (q, d, weight): (&DevBuf<i8>, &DevBuf<f32>, &DevBuf<f32>),
    ) -> Result<(), String> {
        let n = t * NS_WIDTH;
        need(t > 0 && x.len >= n && q.len >= n && d.len >= n / 32 && weight.len >= t * NA_IDX_HEADS, "na_norm: size mismatch")?;
        need(norm.gain.len == NS_WIDTH && norm.bias.len == NS_WIDTH && w.len == NA_IDX_HEADS * NS_WIDTH, "na_norm: weight size mismatch")?;
        // SAFETY: the parameters of elb_na_norm in order, sizes checked above.
        unsafe { self.launch(&k.norm, t as u32, 1024, &args![x.arg(), norm.gain.arg(), norm.bias.arg(), eps, w.arg(), q.arg(), d.arg(), weight.arg()]) }
    }

    /// elb_na_index and elb_na_pick: the lists of those of `t` tokens from `pos0` on that are past the limit. q is
    /// [t][NA_IDX_HEADS][NA_IDX], weight [t][NA_IDX_HEADS]. As many tokens go in a launch as `scores` has room for.
    pub fn na_choose(
        &self,
        k: &NaKernels,
        q: &DevBuf<f32>,
        weight: &DevBuf<f32>,
        rows: &NaCaches,
        pos0: usize,
        t: usize,
        scores: &DevBuf<f32>,
        to: &NaLists,
    ) -> Result<(), String> {
        let (n, iw) = (pos0 + t, NA_IDX_HEADS * NA_IDX);
        need(t > 0 && q.len >= t * iw && weight.len >= t * NA_IDX_HEADS && n <= rows.cap() && scores.len >= n, "na_choose: size mismatch")?;
        need(to.top_k > 0 && to.lists.len >= (1 + t) * to.top_k, "na_choose: lists too small")?;
        let top = to.top_k as i32;
        // the tokens before the limit read all
        let first = to.top_k.saturating_sub(pos0).min(t);
        let mut g = first;
        while g < t {
            let tg = (scores.len / n).min(t - g);
            // a block has 8 tokens and 256 keys
            let (p0, groups) = ((pos0 + g) as i32, tg.div_ceil(8));
            let grid = (groups * n.div_ceil(256)) as u32;
            let (qg, wg) = (q.slice(g * iw, tg * iw), weight.slice(g * NA_IDX_HEADS, tg * NA_IDX_HEADS));
            // SAFETY: the parameters of elb_na_index in order, sizes checked above.
            unsafe {
                self.launch(&k.index, grid, 128, &args![qg.arg(), wg.arg(), rows.idx.arg(), p0, tg as i32, top, scores.arg(), groups as i32, n as i32])?;
            }
            self.na_pick(k, scores, n, pos0 + g, tg, to, g, None)?;
            g += tg;
        }
        Ok(())
    }

    /// elb_na_pick: the lists of `t` tokens from `pos0` on, all past the limit, in the rows 1 + `row` and on. scores is
    /// [t][stride]. `looks` gets for each token how many limits it took, see the kernel.
    pub fn na_pick(
        &self,
        k: &NaKernels,
        scores: &DevBuf<f32>,
        stride: usize,
        pos0: usize,
        t: usize,
        to: &NaLists,
        row: usize,
        looks: Option<&DevBuf<i32>>,
    ) -> Result<(), String> {
        let (top, n) = (to.top_k, pos0 + t);
        need(t > 0 && top > 0 && pos0 >= top && n <= stride && scores.len >= t * stride, "na_pick: size mismatch")?;
        need(to.lists.len >= (1 + row + t) * top && looks.is_none_or(|l| l.len >= t), "na_pick: lists too small")?;
        let (s, p0, top_i, row) = (stride as i32, pos0 as i32, top as i32, row as i32);
        // SAFETY: the parameters of elb_na_pick and elb_idx_pick_w in order, sizes checked above.
        unsafe {
            if n <= NA_PICK_MOST && top <= NA_PICK_ROOM {
                self.launch(&k.pick, t as u32, 1024, &args![scores.arg(), s, p0, top_i, to.lists.arg(), row, looks.map_or(NULL, |l| l.arg())])
            } else {
                self.launch(&k.pick_any, t as u32, 1024, &args![scores.arg(), s, p0, 1i32, top_i, to.lists.arg(), top_i, row])
            }
        }
    }

    /// elb_na_scores, elb_attn_softmax_w and elb_na_mix: what `t` tokens from `pos0` on read, the input of the last
    /// product. q is [t][NA_QUERY]; `p` is scratch for [t][NA_HEADS][most tokens read]; out, oq and od get [t][NA_QUERY].
    pub fn na_read(
        &self,
        k: &NaKernels,
        q: &DevBuf<f32>,
        rows: &NaCaches,
        from: &NaLists,
        pos0: usize,
        t: usize,
        p: &DevBuf<f32>,
        (out, oq, od): (&DevBuf<f32>, &DevBuf<i8>, &DevBuf<f32>),
    ) -> Result<(), String> {
        let (n, most) = (t * NA_QUERY, (pos0 + t).min(from.top_k));
        need(t > 0 && q.len >= n && out.len >= n && oq.len >= n && od.len >= n / 32, "na_read: size mismatch")?;
        need(pos0 + t <= rows.cap() && from.lists.len >= (1 + t) * from.top_k && p.len >= n / NA_HEAD * most, "na_read: buffers too small")?;
        for i in 0..t {
            let (row, len) = if pos0 + i < from.top_k { (0, pos0 + i + 1) } else { (1 + i, from.top_k) };
            self.check_range("na_read: token", &from.lists.slice(row * from.top_k, len), len, pos0 + i + 1)?;
        }
        // for few tokens more waves with less each; the bits do not depend on it
        let (scores, cells, mix, values) = if t <= 4 { (&k.scores_1, 16, &k.mix_4, 128) } else { (&k.scores_8, 128, &k.mix_8, 256) };
        let per = (NA_HEADS / 8 * most.div_ceil(cells)).div_ceil(32);
        let (p0, top, ps) = (pos0 as i32, from.top_k as i32, (NA_HEADS * most) as i32);
        // SAFETY: the parameters of the kernels in order, sizes checked above; the tokens listed are `na_choose`'s part.
        unsafe {
            self.launch(scores, (t * per) as u32, 1024, &args![q.arg(), rows.k.arg(), from.lists.arg(), top, p0, top, p.arg(), per as i32, ps])?;
            self.launch(&k.softmax, (t * NA_HEADS) as u32, 256, &args![p.arg(), p0, 1i32, top, NA_HEADS as i32, ps])?;
            self.launch(
                mix,
                (t * NA_HEADS / 8 * (NA_HEAD / values)) as u32,
                1024,
                &args![p.arg(), rows.v.arg(), from.lists.arg(), top, p0, top, ps, out.arg(), oq.arg(), od.arg()],
            )
        }
    }
}
