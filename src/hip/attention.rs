//! Wrappers of `kernels/attention.hip`.

use super::args::{args, NULL};
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};

impl Gpu {
    /// elb_norm_rope(const float * x, int stride, const float * gain, int d, float eps, int pos, int rope_dims, float rope_step, float * out)
    /// `heads` heads of `gain.len` values each, head h read at h * stride.
    /// Head h of token i is at x[i * tok_stride + h * stride], its position is pos + i; out is [t][heads][d].
    /// `pos3`: the three positions of each token, [t][3], in place of `pos`.
    pub fn norm_rope(
        &self,
        k: &Kernel,
        x: &DevBuf<f32>,
        stride: usize,
        gain: &DevBuf<f32>,
        heads: usize,
        eps: f32,
        pos: usize,
        rope_dims: usize,
        rope_step: f32,
        out: &DevBuf<f32>,
        t: usize,
        tok_stride: usize,
        pos3: Option<&DevBuf<i32>>,
    ) -> Result<(), String> {
        let d = gain.len;
        need(pos3.is_none_or(|p| p.len >= 3 * t), "norm_rope: positions missing")?;
        let p3 = pos3.map_or(NULL, |p| p.arg());
        need(d.is_multiple_of(32) && d <= 256 && rope_dims.is_multiple_of(2) && rope_dims <= d, "norm_rope: unsupported head")?;
        need(
            t >= 1 && heads > 0 && stride >= d && (t - 1) * tok_stride + (heads - 1) * stride + d <= x.len && out.len == t * heads * d,
            "norm_rope: size mismatch",
        )?;
        let (st, di, p, rd, hi, ts) = (stride as i32, d as i32, pos as i32, rope_dims as i32, heads as i32, tok_stride as i32);
        // SAFETY: the parameters of elb_norm_rope in order, sizes checked above.
        unsafe { self.launch(k, (t * heads) as u32, d as u32, &args![x.arg(), st, gain.arg(), di, eps, p, rd, rope_step, out.arg(), hi, ts, p3]) }
    }

    /// elb_store_f16(const float * src, int n, uint16_t * dst, size_t offset), all of `src`
    pub fn store_f16(&self, k: &Kernel, src: &DevBuf<f32>, dst: &DevBuf<u16>, offset: usize) -> Result<(), String> {
        need(offset.checked_add(src.len).is_some_and(|end| end <= dst.len), "store_f16: outside the buffer")?;
        let n = src.len as i32;
        // SAFETY: the parameters of elb_store_f16 in order, sizes checked above.
        unsafe { self.launch(k, (src.len as u32).div_ceil(256), 256, &args![src.arg(), n, dst.arg(), offset]) }
    }

    /// elb_store3_f16: `store_f16` for three (src, dst, offset) in one launch
    pub fn store3_f16(&self, k: &Kernel, rows: [(&DevBuf<f32>, &DevBuf<u16>, usize); 3]) -> Result<(), String> {
        for (src, dst, offset) in rows {
            need(offset.checked_add(src.len).is_some_and(|end| end <= dst.len), "store3_f16: outside the buffer")?;
        }
        let [(s0, d0, o0), (s1, d1, o1), (s2, d2, o2)] = rows;
        let (n0, n1, n2) = (s0.len as i32, s1.len as i32, s2.len as i32);
        let grid = ((s0.len + s1.len + s2.len) as u32).div_ceil(256);
        // SAFETY: the parameters of elb_store3_f16 in order, sizes checked above.
        unsafe { self.launch(k, grid, 256, &args![s0.arg(), n0, d0.arg(), o0, s1.arg(), n1, d1.arg(), o1, s2.arg(), n2, d2.arg(), o2]) }
    }

    /// elb_mean_f16(const uint16_t * rows, size_t first, int n_rows, int d, float * out)
    pub fn mean_f16(&self, k: &Kernel, rows: &DevBuf<u16>, first: usize, n_rows: usize, out: &DevBuf<f32>) -> Result<(), String> {
        let d = out.len;
        need(n_rows > 0 && first + n_rows * d <= rows.len, "mean_f16: outside the buffer")?;
        let (nr, di) = (n_rows as i32, d as i32);
        // SAFETY: the parameters of elb_mean_f16 in order, sizes checked above.
        unsafe { self.launch(k, (d as u32).div_ceil(256), 256, &args![rows.arg(), first, nr, di, out.arg()]) }
    }

    /// elb_pool_w: the pooled keys of blocks `b0 .. b0 + n_b` from the indexer rows of their tokens.
    /// `pos3`: the three positions of every cell, [cells][3], in place of a cell's index.
    pub fn pool_w(
        &self,
        k: &Kernel,
        rows: &DevBuf<u16>,
        b0: usize,
        n_b: usize,
        ratio: usize,
        d: usize,
        gain: &DevBuf<f32>,
        eps: f32,
        rope_dims: usize,
        rope_step: f32,
        pooled: &DevBuf<u16>,
        pos3: Option<&DevBuf<i32>>,
    ) -> Result<(), String> {
        need(n_b > 0 && d <= 256 && gain.len == d && (b0 + n_b) * ratio * d <= rows.len && (b0 + n_b) * d <= pooled.len, "pool_w: size mismatch")?;
        need(pos3.is_none_or(|p| p.len >= 3 * (b0 + n_b) * ratio), "pool_w: positions missing")?;
        let (b, r, di, rd) = (b0 as i32, ratio as i32, d as i32, rope_dims as i32);
        let p3 = pos3.map_or(NULL, |p| p.arg());
        // SAFETY: the parameters of elb_pool_w in order, sizes checked above.
        unsafe { self.launch(k, n_b as u32, d as u32, &args![rows.arg(), b, r, di, gain.arg(), eps, rd, rope_step, pooled.arg(), p3]) }
    }

    /// elb_idx_score_w and elb_idx_pick_w: the cell lists of the tokens past the indexer limit among the `t`
    /// tokens from `pos0` on; token i is token `tok0 + i` of its step and its list goes to row `1 + tok0 + i` of
    /// `lists`. `q` is [t][heads][d]; `scores` is work room for t times the block count of the last token.
    pub fn idx_lists_w(
        &self,
        k_score: &Kernel,
        k_pick: &Kernel,
        q: &DevBuf<f32>,
        pooled: &DevBuf<u16>,
        pos0: usize,
        t: usize,
        tok0: usize,
        ratio: usize,
        keep: usize,
        heads: usize,
        d: usize,
        weight: f32,
        scores: &DevBuf<f32>,
        lists: &DevBuf<i32>,
        cells_stride: usize,
    ) -> Result<(), String> {
        let n_pools = (pos0 + t) / ratio;
        need(t > 0 && heads <= 8 && q.len == t * heads * d && n_pools * d <= pooled.len && scores.len >= t * n_pools, "idx_lists_w: size mismatch")?;
        need(cells_stride >= keep * ratio + ratio && lists.len >= (1 + tok0 + t) * cells_stride, "idx_lists_w: cell lists too small")?;
        let per_tok = n_pools.div_ceil(32);
        let (p0, r, kp, nh, di, pt, ss, cs, t0) =
            (pos0 as i32, ratio as i32, keep as i32, heads as i32, d as i32, per_tok as i32, n_pools as i32, cells_stride as i32, tok0 as i32);
        // SAFETY: the parameters of elb_idx_score_w and elb_idx_pick_w in order, sizes checked above.
        unsafe {
            self.launch(k_score, (t * per_tok) as u32, 1024, &args![q.arg(), pooled.arg(), p0, r, kp, nh, di, weight, scores.arg(), pt, ss])?;
            self.launch(k_pick, t as u32, 1024, &args![scores.arg(), ss, p0, r, kp, lists.arg(), cs, t0])
        }
    }

    /// elb_attn_scores_w (or elb_attn_scores_q), elb_attn_softmax_w and elb_attn_mix_w (or elb_attn_mix_8) for `t` tokens from `pos0` on: scores into `p`,
    /// softmax in place, the mix of the values into `out` [t][n_head][d]. `lists`: row 0 holds 0, 1, 2, ..., row
    /// 1 + i the list of token i if it is past the limit. `max_cells`: the most cells a token of the step reads.
    pub fn attn_w(
        &self,
        k: [&Kernel; 6],
        q: &DevBuf<f32>,
        kc: &DevBuf<u16>,
        vc: &DevBuf<u16>,
        lists: &DevBuf<i32>,
        cells_stride: usize,
        pos0: usize,
        t: usize,
        ratio: usize,
        keep: usize,
        max_cells: usize,
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        scale: f32,
        p: &DevBuf<f32>,
        p_stride: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(
            t > 0 && n_head.is_multiple_of(n_head_kv) && n_head / n_head_kv <= 8 && q.len == t * n_head * d && out.len == t * n_head * d,
            "attn_w: size mismatch",
        )?;
        need(
            max_cells <= cells_stride && lists.len >= (1 + t) * cells_stride && p_stride >= n_head * max_cells && p.len >= t * p_stride,
            "attn_w: buffers too small",
        )?;
        need((pos0 + t) * n_head_kv * d <= kc.len.min(vc.len), "attn_w: outside the caches")?;
        let (p0, r, kp, nh, nkv, di) = (pos0 as i32, ratio as i32, keep as i32, n_head as i32, n_head_kv as i32, d as i32);
        let (cs, ps) = (cells_stride as i32, p_stride as i32);
        // k[3] and k[4] are elb_attn_scores_q and elb_attn_mix_8, for the sizes they take; k[5] is elb_attn_scores_mw
        const CH: usize = 16;
        let fast = !self.attn_slow && d == 256 && n_head == 8 * n_head_kv;
        let pt_s = if fast { (n_head_kv * max_cells.div_ceil(CH)).div_ceil(32) } else { (n_head_kv * max_cells).div_ceil(32) };
        let pt_m = if fast { (n_head_kv * d / 8).div_ceil(32) } else { (n_head_kv * d).div_ceil(32) };
        let (pts, ptm) = (pt_s as i32, pt_m as i32);
        for i in 0..if self.check { t } else { 0 } {
            // as elb_wide_cells: up to the limit all cells from row 0, past it the kept blocks and the open one
            let (cells, blocks) = (pos0 + i + 1, (pos0 + i + 1) / ratio);
            let (row, n) = if blocks <= keep { (0, cells) } else { (1 + i, keep * ratio + cells - blocks * ratio) };
            need(n <= max_cells, "attn_w: a token reads more cells than there is room for")?;
            self.check_range("attn_w: cell", &lists.slice(row * cells_stride, n), n, cells)?;
        }
        // SAFETY: the parameters of the scores, softmax and mix kernels chosen in order, sizes checked above; the cells listed and `max_cells` are the caller's part.
        unsafe {
            if self.attn_m(d, n_head, n_head_kv) {
                let pt = (n_head_kv * max_cells.div_ceil(128)).div_ceil(32);
                self.launch(k[5], (t * pt) as u32, 1024, &args![q.arg(), kc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, scale, p.arg(), pt as i32, ps])?;
            } else if fast {
                self.launch(
                    k[3],
                    (t * pt_s) as u32,
                    1024,
                    &args![q.arg(), kc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, di, scale, p.arg(), pts, ps, CH as i32],
                )?;
            } else {
                self.launch(k[0], (t * pt_s) as u32, 1024, &args![q.arg(), kc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, di, scale, p.arg(), pts, ps])?;
            }
            self.launch(k[1], (t * n_head) as u32, 256, &args![p.arg(), p0, r, kp, nh, ps])?;
            self.launch(
                k[if fast { 4 } else { 2 }],
                (t * pt_m) as u32,
                1024,
                &args![p.arg(), vc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, di, out.arg(), ps, ptm],
            )
        }
    }

    /// elb_idx_score(const float * q, const uint16_t * pooled, int n_pools, int heads, int d, float weight, float * scores)
    /// The cells of a token at `pos` past the indexer limit, chosen on the device from the block scores
    /// by elb_idx_pick. Returns the cell count.
    pub fn idx_cells(&self, k: &Kernel, scores: &DevBuf<f32>, n_keep: usize, ratio: usize, pos: usize, cells: &DevBuf<i32>) -> Result<usize, String> {
        let n_pools = scores.len;
        need(
            (1..=256).contains(&ratio) && n_keep >= 1 && n_pools > n_keep && pos + 1 >= n_pools * ratio && pos + 1 < (n_pools + 1) * ratio,
            "idx_cells: size mismatch",
        )?;
        let tail = pos + 1 - n_pools * ratio;
        let n_cells = n_keep * ratio + tail;
        need(cells.len >= n_cells, "idx_cells: cell list too small")?;
        let (np, nk, r, p) = (n_pools as i32, n_keep as i32, ratio as i32, pos as i32);
        // SAFETY: the parameters of elb_idx_pick in order, sizes checked above.
        unsafe {
            self.launch(k, 1, 1024, &args![scores.arg(), np, nk, r, p, cells.arg()])?;
        }
        Ok(n_cells)
    }

    /// elb_idx_score: per block key, `weight` times the sum over the heads of max(0, q . key).
    /// `q` is [heads][d], at most 8 heads; `pooled` is [n_pools][d] in f16.
    pub fn idx_score(
        &self,
        k: &Kernel,
        q: &DevBuf<f32>,
        pooled: &DevBuf<u16>,
        n_pools: usize,
        d: usize,
        weight: f32,
        scores: &DevBuf<f32>,
    ) -> Result<(), String> {
        let heads = q.len / d;
        need(heads <= 8 && q.len == heads * d && n_pools > 0 && n_pools * d <= pooled.len && scores.len == n_pools, "idx_score: size mismatch")?;
        let (np, nh, di) = (n_pools as i32, heads as i32, d as i32);
        // SAFETY: the parameters of elb_idx_score in order, sizes checked above.
        unsafe { self.launch(k, (n_pools as u32).div_ceil(32), 1024, &args![q.arg(), pooled.arg(), np, nh, di, weight, scores.arg()]) }
    }

    /// The cell counts of up to four tokens as the attention kernels take them.
    fn tok_cells(counts: &[usize]) -> [i32; 4] {
        std::array::from_fn(|i| counts.get(i).map_or(0, |c| *c as i32))
    }

    /// True when the attention scores run with the float matrix instruction (elb_attn_scores_m, _mw): another
    /// order of sums than the kernels of before, the same for a step and a read. ELBOW_ATTN_OLD keeps those.
    pub fn attn_m(&self, d: usize, n_head: usize, n_head_kv: usize) -> bool {
        !self.attn_old && d == 256 && n_head == 8 * n_head_kv
    }

    /// `attn_scores` with elb_attn_scores_m, for the sizes of `attn_m`.
    pub fn attn_scores_m(
        &self,
        k: &Kernel,
        q: &DevBuf<f32>,
        kc: &DevBuf<u16>,
        cells: &DevBuf<i32>,
        cells_stride: usize,
        counts: &[usize],
        n_head: usize,
        n_head_kv: usize,
        scale: f32,
        s: &DevBuf<f32>,
        s_stride: usize,
    ) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need((1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && (t - 1) * cells_stride + last <= cells.len, "attn_scores_m: size mismatch")?;
        need(n_head == 8 * n_head_kv && q.len == t * n_head * 256, "attn_scores_m: size mismatch")?;
        need(s_stride >= n_head * last && s.len >= (t - 1) * s_stride + n_head * last, "attn_scores_m: score buffer too small")?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, nkv) = (n_head as i32, n_head_kv as i32);
        let per_tok = (n_head_kv * last.div_ceil(16)).div_ceil(32);
        let (cs, pt, ss) = (cells_stride as i32, per_tok as i32, s_stride as i32);
        for (i, &n) in counts.iter().enumerate() {
            self.check_range("attn_scores_m: cell", &cells.slice(i * cells_stride, n), n, kc.len / (n_head_kv * 256))?;
        }
        // SAFETY: the parameters of elb_attn_scores_m in order, sizes checked above; the cells listed are the caller's part.
        unsafe { self.launch(k, (t * per_tok) as u32, 1024, &args![q.arg(), kc.arg(), cells.arg(), cs, n0, n1, n2, n3, nh, nkv, scale, s.arg(), pt, ss]) }
    }

    /// Token i reads `counts[i]` cells from the list at `cells[i * cells_stride]`, its query is q[i], its scores go
    /// to s[i * s_stride]. The caller guarantees that every cell listed is a written cell of the cache.
    pub fn attn_scores(
        &self,
        k: &Kernel,
        q: &DevBuf<f32>,
        kc: &DevBuf<u16>,
        cells: &DevBuf<i32>,
        cells_stride: usize,
        counts: &[usize],
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        scale: f32,
        s: &DevBuf<f32>,
        s_stride: usize,
    ) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need((1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && (t - 1) * cells_stride + last <= cells.len, "attn_scores: size mismatch")?;
        need(n_head.is_multiple_of(n_head_kv) && n_head / n_head_kv <= 8 && q.len == t * n_head * d, "attn_scores: size mismatch")?;
        need(s_stride >= n_head * last && s.len >= (t - 1) * s_stride + n_head * last, "attn_scores: score buffer too small")?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, nkv, di) = (n_head as i32, n_head_kv as i32, d as i32);
        let per_tok = (n_head_kv * last).div_ceil(32);
        let (cs, pt, ss) = (cells_stride as i32, per_tok as i32, s_stride as i32);
        for (i, &n) in counts.iter().enumerate() {
            self.check_range("attn_scores: cell", &cells.slice(i * cells_stride, n), n, kc.len / (n_head_kv * d))?;
        }
        // SAFETY: the parameters of elb_attn_scores in order, sizes checked above; the cells listed are the caller's part.
        unsafe { self.launch(k, (t * per_tok) as u32, 1024, &args![q.arg(), kc.arg(), cells.arg(), cs, n0, n1, n2, n3, nh, nkv, di, scale, s.arg(), pt, ss]) }
    }

    /// Softmax over each head's row of scores, in place. Tokens as in `attn_scores`.
    pub fn attn_softmax(&self, k: &Kernel, s: &DevBuf<f32>, counts: &[usize], n_head: usize, s_stride: usize) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need(
            (1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && s_stride >= n_head * last && s.len >= (t - 1) * s_stride + n_head * last,
            "attn_softmax: size mismatch",
        )?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, ss) = (n_head as i32, s_stride as i32);
        // SAFETY: the parameters of elb_attn_softmax in order, sizes checked above.
        unsafe { self.launch(k, (t * n_head) as u32, 256, &args![s.arg(), n0, n1, n2, n3, nh, ss]) }
    }

    /// elb_attn_mix: out[h] = sum over the cells of p[h, c] * V[cells[c], kv head of h].
    /// Tokens as in `attn_scores`; out is [t][n_head][d].
    pub fn attn_mix(
        &self,
        k: &Kernel,
        p: &DevBuf<f32>,
        p_stride: usize,
        vc: &DevBuf<u16>,
        cells: &DevBuf<i32>,
        cells_stride: usize,
        counts: &[usize],
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need((1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && (t - 1) * cells_stride + last <= cells.len, "attn_mix: size mismatch")?;
        need(n_head.is_multiple_of(n_head_kv) && n_head / n_head_kv <= 8 && out.len == t * n_head * d, "attn_mix: size mismatch")?;
        need(p_stride >= n_head * last && p.len >= (t - 1) * p_stride + n_head * last, "attn_mix: weight buffer too small")?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, nkv, di, cs, ps) = (n_head as i32, n_head_kv as i32, d as i32, cells_stride as i32, p_stride as i32);
        let per_tok = (n_head_kv * d).div_ceil(32);
        let pt = per_tok as i32;
        for (i, &n) in counts.iter().enumerate() {
            self.check_range("attn_mix: cell", &cells.slice(i * cells_stride, n), n, vc.len / (n_head_kv * d))?;
        }
        // SAFETY: the parameters of elb_attn_mix in order, sizes checked above; the cells listed are the caller's part.
        unsafe { self.launch(k, (t * per_tok) as u32, 1024, &args![p.arg(), vc.arg(), cells.arg(), cs, n0, n1, n2, n3, nh, nkv, di, out.arg(), ps, pt]) }
    }

    /// elb_attn_gate(const float * pregate, const float * q_full, int d, int n, float * out)
    /// Any number of tokens; the output also quantized for a Q8_0 product.
    pub fn attn_gate(
        &self,
        k: &Kernel,
        pregate: &DevBuf<f32>,
        q_full: &DevBuf<f32>,
        d: usize,
        out: &DevBuf<f32>,
        q: &DevBuf<i8>,
        dq: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n = pregate.len;
        need(
            d > 0 && n.is_multiple_of(d) && n.is_multiple_of(32) && q_full.len == 2 * n && out.len == n && q.len >= n && dq.len >= n / 32,
            "attn_gate: size mismatch",
        )?;
        let (di, ni) = (d as i32, n as i32);
        // SAFETY: the parameters of elb_attn_gate in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![pregate.arg(), q_full.arg(), di, ni, out.arg(), q.arg(), dq.arg()]) }
    }
}
