//! One sparse attention layer on the GPU with the plain kernels. Keys, values, indexer keys and every
//! intermediate value stay on the device. While all complete blocks fit under the limit, the layer reads
//! every cell and the host is not involved; past it, the host reads the block scores back and picks the cells.

use crate::hip::{DevBuf, Gpu, Kernel, T_MAX};
use crate::qwen4::attn::AttnOut;
use crate::qwen4::gpu_hc::MixedQ;
use crate::qwen4::model::Model;

pub struct AttnKernels {
    mv_bf16: Kernel,
    norm_rope: Kernel,
    store: Kernel,
    store3: Kernel,
    mean: Kernel,
    idx_score: Kernel,
    idx_pick: Kernel,
    scores: Kernel,
    softmax: Kernel,
    mix: Kernel,
    gate: Kernel,
    quant: Kernel,
    pool_w: Kernel,
    idx_score_w: Kernel,
    idx_pick_w: Kernel,
    scores_w: Kernel,
    softmax_w: Kernel,
    mix_w: Kernel,
    scores_q: Kernel,
    mix_8: Kernel,
    // with the float matrix instruction, see `Gpu::attn_m`
    scores_m: Kernel,
    scores_mw: Kernel,
}

impl AttnKernels {
    pub fn new(gpu: &Gpu, _m: &Model) -> Result<AttnKernels, String> {
        Ok(AttnKernels {
            mv_bf16: gpu.kernel("elb_mv_bf16")?,
            norm_rope: gpu.kernel("elb_norm_rope")?,
            store: gpu.kernel("elb_store_f16")?,
            store3: gpu.kernel("elb_store3_f16")?,
            mean: gpu.kernel("elb_mean_f16")?,
            idx_score: gpu.kernel("elb_idx_score")?,
            idx_pick: gpu.kernel("elb_idx_pick")?,
            scores: gpu.kernel("elb_attn_scores")?,
            softmax: gpu.kernel("elb_attn_softmax")?,
            mix: gpu.kernel("elb_attn_mix")?,
            gate: gpu.kernel("elb_attn_gate")?,
            quant: gpu.kernel("elb_quant_q8_0")?,
            pool_w: gpu.kernel("elb_pool_w")?,
            idx_score_w: gpu.kernel("elb_idx_score_w")?,
            idx_pick_w: gpu.kernel("elb_idx_pick_w")?,
            scores_w: gpu.kernel("elb_attn_scores_w")?,
            softmax_w: gpu.kernel("elb_attn_softmax_w")?,
            mix_w: gpu.kernel("elb_attn_mix_w")?,
            scores_q: gpu.kernel("elb_attn_scores_q")?,
            scores_m: gpu.kernel("elb_attn_scores_m")?,
            scores_mw: gpu.kernel("elb_attn_scores_mw")?,
            mix_8: gpu.kernel("elb_attn_mix_8")?,
        })
    }
}

/// The weights of one layer on the device, the rows the tokens so far left behind, and the work buffers.
pub struct GpuAttn {
    pos: Option<DevBuf<i32>>,
    /// the rows of the q, k and v matrices, one after the other
    qkv_w: DevBuf<u8>,
    out_w: DevBuf<u8>,
    q_norm: DevBuf<f32>,
    k_norm: DevBuf<f32>,
    idx_k_w: DevBuf<u16>,
    idx_q_w: DevBuf<u16>,
    idx_k_norm: DevBuf<f32>,
    idx_q_norm: DevBuf<f32>,
    ratio: usize,
    /// cells the caches have room for
    cap: usize,
    n: usize,
    /// room for one token's attention weights in `p`
    p_stride: usize,
    /// cell lists made on the device, `max_cells` per token
    cells: DevBuf<i32>,
    max_cells: usize,
    kc: DevBuf<u16>,
    vc: DevBuf<u16>,
    idx_raw: DevBuf<u16>,
    pooled: DevBuf<u16>,
    // work buffers
    /// 0, 1, 2, ...: the cell list while every cell is read
    iota: DevBuf<i32>,
    idx_k_raw: DevBuf<f32>,
    mean: DevBuf<f32>,
    pool_new: DevBuf<f32>,
    idx_q_proj: DevBuf<f32>,
    idx_q: DevBuf<f32>,
    scores: DevBuf<f32>,
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    q_full: DevBuf<f32>,
    k_proj: DevBuf<f32>,
    v: DevBuf<f32>,
    q: DevBuf<f32>,
    key: DevBuf<f32>,
    p: DevBuf<f32>,
    pregate: DevBuf<f32>,
    gated: DevBuf<f32>,
    gq: DevBuf<i8>,
    gd: DevBuf<f32>,
    out: DevBuf<f32>,
}

/// The work buffers of a wide step, shared by all attention layers.
pub struct AttnWide {
    cap: usize,
    max_cells: usize,
    /// row 0: 0, 1, 2, ...; row 1 + i: the cells of token i when the indexer chose them
    lists: DevBuf<i32>,
    scores: DevBuf<f32>,
    idx_k_raw: DevBuf<f32>,
    idx_q_proj: DevBuf<f32>,
    idx_q: DevBuf<f32>,
    q_full: DevBuf<f32>,
    k_proj: DevBuf<f32>,
    v: DevBuf<f32>,
    q: DevBuf<f32>,
    key: DevBuf<f32>,
    p: DevBuf<f32>,
    pregate: DevBuf<f32>,
    gated: DevBuf<f32>,
    gq: DevBuf<i8>,
    gd: DevBuf<f32>,
    out: DevBuf<f32>,
}

/// Block scores a wide step has room for at a time; with more blocks the indexer takes fewer tokens a launch.
const WIDE_SCORES: usize = 1 << 21;

impl AttnWide {
    /// For steps of `cap` tokens through layers whose tokens read at most `max_cells` cells and whose caches
    /// hold at most `max_pools` blocks.
    pub fn new(gpu: &Gpu, m: &Model, cap: usize, max_cells: usize, max_pools: usize) -> Result<AttnWide, String> {
        let hp = &m.hp;
        let (n, d, nh, nkv, di) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
        let lists = gpu.alloc((1 + cap) * max_cells)?;
        gpu.put(&lists, &(0..max_cells as i32).collect::<Vec<i32>>())?;
        Ok(AttnWide {
            cap,
            max_cells,
            lists,
            scores: gpu.alloc(WIDE_SCORES.max(max_pools))?,
            idx_k_raw: gpu.alloc(cap * di)?,
            idx_q_proj: gpu.alloc(cap * hp.idx_heads * di)?,
            idx_q: gpu.alloc(cap * hp.idx_heads * di)?,
            q_full: gpu.alloc(cap * nh * 2 * d)?,
            k_proj: gpu.alloc(cap * nkv * d)?,
            v: gpu.alloc(cap * nkv * d)?,
            q: gpu.alloc(cap * nh * d)?,
            key: gpu.alloc(cap * nkv * d)?,
            p: gpu.alloc(cap * nh * max_cells)?,
            pregate: gpu.alloc(cap * nh * d)?,
            gated: gpu.alloc(cap * nh * d)?,
            gq: gpu.alloc(cap * nh * d)?,
            gd: gpu.alloc(cap * nh * d / 32)?,
            out: gpu.alloc(cap * n)?,
        })
    }
}

/// What `run` learned on the host side.
pub struct AttnRun {
    /// the block scores, if they were read back
    pub scores: Vec<f32>,
    /// the cells read, ascending
    pub cells: Vec<u32>,
    pub pooled: bool,
}

impl GpuAttn {
    /// The regrouped rows of the query (with its gate), key and value matrices in `qkv_w`.
    fn qkv_parts(&self, q_rows: usize, kv_rows: usize) -> (DevBuf<u8>, DevBuf<u8>, DevBuf<u8>) {
        let per_row = self.qkv_w.len() / (q_rows + 2 * kv_rows);
        (
            self.qkv_w.slice(0, q_rows * per_row),
            self.qkv_w.slice(q_rows * per_row, kv_rows * per_row),
            self.qkv_w.slice((q_rows + kv_rows) * per_row, kv_rows * per_row),
        )
    }

    /// `cap`: tokens the caches hold now. `max_cap`: the most `set_cap` will be asked for.
    pub fn new(gpu: &Gpu, m: &Model, il: usize, cap: usize, max_cap: usize) -> Result<GpuAttn, String> {
        let hp = &m.hp;
        let w = m.attn(il)?;
        // the values are exact BF16, so the upper half of the bits is all of them
        let bf16 = |v: &[f32]| v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
        let ratio = hp.compress[il];
        let (n, d, nh, nkv, di) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
        let max_cells = max_cap.max(cap).min(hp.idx_top_k + ratio).max(1);
        Ok(GpuAttn {
            qkv_w: gpu.upload(&crate::hip::regroup(&[&w.q, &w.k, &w.v]))?,
            out_w: gpu.upload(&crate::hip::regroup(&[&w.out]))?,
            q_norm: gpu.upload(&w.q_norm)?,
            k_norm: gpu.upload(&w.k_norm)?,
            idx_k_w: gpu.upload(&bf16(&w.idx_k))?,
            idx_q_w: gpu.upload(&bf16(&w.idx_q))?,
            idx_k_norm: gpu.upload(&w.idx_k_norm)?,
            idx_q_norm: gpu.upload(&w.idx_q_norm)?,
            ratio,
            cap,
            n: 0,
            pos: None,
            kc: gpu.alloc(cap * nkv * d)?,
            vc: gpu.alloc(cap * nkv * d)?,
            idx_raw: gpu.alloc(cap * di)?,
            pooled: gpu.alloc((cap / ratio).max(1) * di)?,
            iota: gpu.upload(&(0..max_cells as i32).collect::<Vec<i32>>())?,
            idx_k_raw: gpu.alloc(T_MAX * di)?,
            mean: gpu.alloc(di)?,
            pool_new: gpu.alloc(di)?,
            idx_q_proj: gpu.alloc(T_MAX * hp.idx_heads * di)?,
            idx_q: gpu.alloc(T_MAX * hp.idx_heads * di)?,
            cells: gpu.alloc(T_MAX * max_cells)?,
            max_cells,
            scores: gpu.alloc((cap / ratio).max(1))?,
            xq: gpu.alloc(T_MAX * n)?,
            xd: gpu.alloc(T_MAX * n / 32)?,
            q_full: gpu.alloc(T_MAX * nh * 2 * d)?,
            k_proj: gpu.alloc(T_MAX * nkv * d)?,
            v: gpu.alloc(T_MAX * nkv * d)?,
            q: gpu.alloc(T_MAX * nh * d)?,
            key: gpu.alloc(T_MAX * nkv * d)?,
            p: gpu.alloc(T_MAX * nh * max_cells)?,
            p_stride: nh * max_cells,
            pregate: gpu.alloc(T_MAX * nh * d)?,
            gated: gpu.alloc(T_MAX * nh * d)?,
            gq: gpu.alloc(T_MAX * nh * d)?,
            gd: gpu.alloc(T_MAX * nh * d / 32)?,
            out: gpu.alloc(T_MAX * n)?,
        })
    }

    /// Tokens the caches hold.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Tokens the caches have room for.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Bytes of device memory the caches take for `cap` tokens.
    pub fn cap_bytes(m: &Model, il: usize, cap: usize) -> usize {
        let hp = &m.hp;
        let pools = (cap / hp.compress[il]).max(1);
        2 * (2 * cap * hp.n_head_kv * hp.head_dim + cap * hp.idx_dim + pools * hp.idx_dim) + 4 * pools
    }

    /// Gives the caches room for `cap` tokens and keeps the tokens they hold. Waits for the device.
    pub fn set_cap(&mut self, gpu: &Gpu, m: &Model, cap: usize) -> Result<(), String> {
        let hp = &m.hp;
        let (kw, di) = (hp.n_head_kv * hp.head_dim, hp.idx_dim);
        if cap < self.n {
            return Err("the attention caches hold more tokens than the new size".into());
        }
        let pools = (cap / self.ratio).max(1);
        gpu.resize(&mut self.kc, cap * kw, self.n * kw)?;
        gpu.resize(&mut self.vc, cap * kw, self.n * kw)?;
        gpu.resize(&mut self.idx_raw, cap * di, self.n * di)?;
        gpu.resize(&mut self.pooled, pools * di, (self.n / self.ratio) * di)?;
        gpu.resize(&mut self.scores, pools, 0)?;
        self.cap = cap;
        Ok(())
    }

    /// The positions of the cells, [cells][3] (in time, by row, by column), once a cell's position is not its
    /// index: a view of a table the caller keeps and fills before the cells' tokens run. None: the index.
    pub fn set_pos(&mut self, table: Option<DevBuf<i32>>) {
        self.pos = table;
    }

    /// The table's part for `t` cells from `cell` on.
    fn pos_at(&self, cell: usize, t: usize) -> Result<Option<DevBuf<i32>>, String> {
        match &self.pos {
            Some(p) if (cell + t) * 3 > p.len() => Err("the position table is too small".into()),
            Some(p) => Ok(Some(p.slice(cell * 3, t * 3))),
            None => Ok(None),
        }
    }

    /// Forgets every token from position `n` on. The rows stay in the caches and the next tokens overwrite them.
    pub fn truncate(&mut self, n: usize) {
        self.n = self.n.min(n);
    }

    /// Launches the layer for `t` tokens, x is [t][n_embd], and returns its output [t][n_embd] and what the host
    /// learned per token. A token reads the rows of the tokens before it in the same call.
    /// `probe`: read the block scores back even when the selection does not need them.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        k: &AttnKernels,
        m: &Model,
        x: &DevBuf<f32>,
        pre: Option<&MixedQ>,
        t: usize,
        probe: bool,
    ) -> Result<(DevBuf<f32>, Vec<AttnRun>), String> {
        let hp = &m.hp;
        let (n, d, nh, nkv, di) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
        if self.n + t > self.cap {
            return Err("the attention caches are full".into());
        }
        let rope_step = hp.rope_base.powf(-2.0 / hp.rope_dims as f32);

        // query, key and value of every token
        let (xq, xd) = match pre {
            Some(p) => (p.q0.slice(0, t * n), p.d0.slice(0, t * n / 32)),
            None => {
                gpu.quant_q8_0(&k.quant, x, t * n, &self.xq, &self.xd)?;
                (self.xq.slice(0, t * n), self.xd.slice(0, t * n / 32))
            }
        };
        gpu.mvg_q8_0_parts(
            &self.qkv_w,
            n,
            &xq,
            &xd,
            &[(&self.q_full, nh * 2 * d, nh * 2 * d), (&self.k_proj, nkv * d, nkv * d), (&self.v, nkv * d, nkv * d)],
            t,
            n,
        )?;

        // indexer keys, and the key and value rows, of every token go to the caches before any attention reads them
        let pos0 = self.n;
        let (qw, kw) = (nh * d, nkv * d);
        let at = self.pos_at(pos0, t)?;
        let idx_k_raw = self.idx_k_raw.slice(0, t * di);
        gpu.mv_bf16_n(&k.mv_bf16, &self.idx_k_w, &x.slice(0, t * n), &idx_k_raw, t)?;
        let (q, key) = (self.q.slice(0, t * qw), self.key.slice(0, t * kw));
        gpu.norm_rope(&k.norm_rope, &self.q_full, 2 * d, &self.q_norm, nh, hp.rms_eps, pos0, hp.rope_dims, rope_step, &q, t, 2 * qw, at.as_ref())?;
        gpu.norm_rope(&k.norm_rope, &self.k_proj, d, &self.k_norm, nkv, hp.rms_eps, pos0, hp.rope_dims, rope_step, &key, t, kw, at.as_ref())?;
        gpu.store3_f16(&k.store3, [(&idx_k_raw, &self.idx_raw, pos0 * di), (&key, &self.kc, pos0 * kw), (&self.v.slice(0, t * kw), &self.vc, pos0 * kw)])?;
        self.n += t;

        // per token: the pooled key of the block it completes, and which cells it reads
        let keep = hp.idx_top_k / self.ratio;
        let iw = hp.idx_heads * di;
        // every complete block fits under the limit: all cells are read and the scores decide nothing
        let all_of = |pos: usize| (pos + 1) / self.ratio <= keep;
        if probe || !all_of(pos0 + t - 1) {
            let (proj, idx_q) = (self.idx_q_proj.slice(0, t * iw), self.idx_q.slice(0, t * iw));
            gpu.mv_bf16_n(&k.mv_bf16, &self.idx_q_w, &x.slice(0, t * n), &proj, t)?;
            gpu.norm_rope(&k.norm_rope, &proj, di, &self.idx_q_norm, hp.idx_heads, hp.rms_eps, pos0, hp.rope_dims, rope_step, &idx_q, t, iw, at.as_ref())?;
        }
        let mut runs = Vec::with_capacity(t);
        // the cell count of the tokens that read a list made on the device
        let mut listed: Vec<Option<usize>> = Vec::with_capacity(t);
        for i in 0..t {
            let pos = pos0 + i;
            let n_pools = (pos + 1) / self.ratio;
            let pooled = (pos + 1).is_multiple_of(self.ratio);
            if pooled {
                let first = pos + 1 - self.ratio;
                gpu.mean_f16(&k.mean, &self.idx_raw, first * di, self.ratio, &self.mean)?;
                gpu.norm_rope(
                    &k.norm_rope,
                    &self.mean,
                    di,
                    &self.idx_k_norm,
                    1,
                    hp.rms_eps,
                    first,
                    hp.rope_dims,
                    rope_step,
                    &self.pool_new,
                    1,
                    di,
                    self.pos_at(first, 1)?.as_ref(),
                )?;
                gpu.store_f16(&k.store, &self.pool_new, &self.pooled, (n_pools - 1) * di)?;
            }
            let all = all_of(pos);
            let (mut scores, mut cells) = (Vec::new(), Vec::new());
            let mut n_listed = None;
            if (probe || !all) && n_pools > 0 {
                let dev = self.scores.slice(0, n_pools);
                gpu.idx_score(&k.idx_score, &self.idx_q.slice(i * iw, iw), &self.pooled, n_pools, di, 1.0 / (di as f32).sqrt(), &dev)?;
                if !all {
                    let list = self.cells.slice(i * self.max_cells, self.max_cells);
                    n_listed = Some(gpu.idx_cells(&k.idx_pick, &dev, keep, self.ratio, pos, &list)?);
                }
                if probe {
                    gpu.sync()?;
                    scores = gpu.download(&dev)?;
                    cells = match n_listed {
                        Some(nc) => gpu.download(&self.cells.slice(i * self.max_cells, nc))?.iter().map(|c| *c as u32).collect(),
                        None => (0..=pos as u32).collect(),
                    };
                }
            } else if probe {
                cells = (0..=pos as u32).collect();
            }
            listed.push(n_listed);
            runs.push(AttnRun { scores, cells, pooled });
        }

        let scale = 1.0 / (d as f32).sqrt();
        let pregate = self.pregate.slice(0, t * qw);
        // which list each token reads and how much of it: the cells in order, or a list made on the device
        let mut groups: Vec<(DevBuf<i32>, usize, Vec<usize>, usize)> = Vec::new();
        if listed.iter().all(|l| l.is_none()) {
            groups.push((self.iota.slice(0, pos0 + t), 0, (0..t).map(|i| pos0 + i + 1).collect(), 0));
        } else if listed.iter().all(|l| l.is_some()) {
            groups.push((self.cells.slice(0, t * self.max_cells), self.max_cells, listed.iter().flatten().copied().collect(), 0));
        } else {
            // the step that crosses the indexer limit: token by token
            for (i, l) in listed.iter().enumerate() {
                groups.push(match l {
                    Some(nc) => (self.cells.slice(i * self.max_cells, *nc), 0, vec![*nc], i),
                    None => (self.iota.slice(0, pos0 + i + 1), 0, vec![pos0 + i + 1], i),
                });
            }
        }
        for (cells, stride, counts, first) in &groups {
            let n = counts.len();
            let p = self.p.slice(first * self.p_stride, n * self.p_stride);
            if gpu.attn_m(d, nh, nkv) {
                gpu.attn_scores_m(&k.scores_m, &q.slice(first * qw, n * qw), &self.kc, cells, *stride, counts, nh, nkv, scale, &p, self.p_stride)?;
            } else {
                gpu.attn_scores(&k.scores, &q.slice(first * qw, n * qw), &self.kc, cells, *stride, counts, nh, nkv, d, scale, &p, self.p_stride)?;
            }
            gpu.attn_softmax(&k.softmax, &p, counts, nh, self.p_stride)?;
            gpu.attn_mix(&k.mix, &p, self.p_stride, &self.vc, cells, *stride, counts, nh, nkv, d, &pregate.slice(first * qw, n * qw))?;
        }
        gpu.attn_gate(&k.gate, &pregate, &self.q_full.slice(0, t * 2 * qw), d, &self.gated.slice(0, t * qw), &self.gq, &self.gd)?;
        gpu.mvg_q8_0(&self.out_w, nh * d, n, &self.gq, &self.gd, &self.out, 1.0, 0, t, nh * d, n)?;
        Ok((self.out.slice(0, t * n), runs))
    }

    /// The most cells a token of this layer reads.
    pub fn max_cells(&self) -> usize {
        self.max_cells
    }

    /// `run` for up to `w.cap` tokens with the wide kernels: the same values, nothing read back.
    /// `rows_only`: only leave the tokens' rows in the caches; there is no output then.
    pub fn run_wide(
        &mut self,
        gpu: &Gpu,
        k: &AttnKernels,
        m: &Model,
        x: &DevBuf<f32>,
        pre: &MixedQ,
        t: usize,
        w: &AttnWide,
        rows_only: bool,
    ) -> Result<Option<DevBuf<f32>>, String> {
        let hp = &m.hp;
        let (n, d, nh, nkv, di) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
        if self.n + t > self.cap {
            return Err("the attention caches are full".into());
        }
        if t == 0 || t > w.cap || self.max_cells > w.max_cells {
            return Err("the wide attention buffers are too small".into());
        }
        let rope_step = hp.rope_base.powf(-2.0 / hp.rope_dims as f32);
        let (xq, xd) = (pre.q0.slice(0, t * n), pre.d0.slice(0, t * n / 32));
        let (qw, kw) = (nh * d, nkv * d);
        let (w_q, w_k, w_v) = self.qkv_parts(2 * qw, kw);
        let (pos0, ratio, keep) = (self.n, self.ratio, hp.idx_top_k / self.ratio);
        let at = self.pos_at(pos0, t)?;

        // key, value and indexer key of every token go to the caches, and the pooled keys of the blocks they complete
        if !rows_only {
            gpu.mvg_q8_0(&w_q, n, 2 * qw, &xq, &xd, &w.q_full, 1.0, 0, t, n, 2 * qw)?;
        }
        gpu.mvg_q8_0(&w_k, n, kw, &xq, &xd, &w.k_proj, 1.0, 0, t, n, kw)?;
        gpu.mvg_q8_0(&w_v, n, kw, &xq, &xd, &w.v, 1.0, 0, t, n, kw)?;
        let idx_k_raw = w.idx_k_raw.slice(0, t * di);
        gpu.mv_bf16_n(&k.mv_bf16, &self.idx_k_w, &x.slice(0, t * n), &idx_k_raw, t)?;
        let key = w.key.slice(0, t * kw);
        gpu.norm_rope(&k.norm_rope, &w.k_proj, d, &self.k_norm, nkv, hp.rms_eps, pos0, hp.rope_dims, rope_step, &key, t, kw, at.as_ref())?;
        gpu.store3_f16(&k.store3, [(&idx_k_raw, &self.idx_raw, pos0 * di), (&key, &self.kc, pos0 * kw), (&w.v.slice(0, t * kw), &self.vc, pos0 * kw)])?;
        self.n += t;
        let (b0, b1) = (pos0 / ratio, (pos0 + t) / ratio);
        if b1 > b0 {
            gpu.pool_w(
                &k.pool_w,
                &self.idx_raw,
                b0,
                b1 - b0,
                ratio,
                di,
                &self.idx_k_norm,
                hp.rms_eps,
                hp.rope_dims,
                rope_step,
                &self.pooled,
                self.pos.as_ref(),
            )?;
        }
        if rows_only {
            return Ok(None);
        }

        let q = w.q.slice(0, t * qw);
        gpu.norm_rope(&k.norm_rope, &w.q_full, 2 * d, &self.q_norm, nh, hp.rms_eps, pos0, hp.rope_dims, rope_step, &q, t, 2 * qw, at.as_ref())?;
        // the cells of the tokens past the limit
        let cells_of = |pos: usize| if (pos + 1) / ratio <= keep { pos + 1 } else { keep * ratio + (pos + 1) % ratio };
        let n_pools = b1;
        if n_pools > keep {
            let iw = hp.idx_heads * di;
            let (proj, idx_q) = (w.idx_q_proj.slice(0, t * iw), w.idx_q.slice(0, t * iw));
            gpu.mv_bf16_n(&k.mv_bf16, &self.idx_q_w, &x.slice(0, t * n), &proj, t)?;
            gpu.norm_rope(&k.norm_rope, &proj, di, &self.idx_q_norm, hp.idx_heads, hp.rms_eps, pos0, hp.rope_dims, rope_step, &idx_q, t, iw, at.as_ref())?;
            let per = (w.scores.len() / n_pools).clamp(1, t);
            for g in (0..t).step_by(per) {
                let tg = per.min(t - g);
                gpu.idx_lists_w(
                    &k.idx_score_w,
                    &k.idx_pick_w,
                    &idx_q.slice(g * iw, tg * iw),
                    &self.pooled,
                    pos0 + g,
                    tg,
                    g,
                    ratio,
                    keep,
                    hp.idx_heads,
                    di,
                    1.0 / (di as f32).sqrt(),
                    &w.scores,
                    &w.lists,
                    w.max_cells,
                )?;
            }
        }
        let most = (pos0..pos0 + t).map(cells_of).max().expect("at least one token");
        let pregate = w.pregate.slice(0, t * qw);
        gpu.attn_w(
            [&k.scores_w, &k.softmax_w, &k.mix_w, &k.scores_q, &k.mix_8, &k.scores_mw],
            &q,
            &self.kc,
            &self.vc,
            &w.lists,
            w.max_cells,
            pos0,
            t,
            ratio,
            keep,
            most,
            nh,
            nkv,
            d,
            1.0 / (d as f32).sqrt(),
            &w.p,
            nh * w.max_cells,
            &pregate,
        )?;
        gpu.attn_gate(&k.gate, &pregate, &w.q_full.slice(0, t * 2 * qw), d, &w.gated.slice(0, t * qw), &w.gq, &w.gd)?;
        gpu.mvg_q8_0(&self.out_w, qw, n, &w.gq, &w.gd, &w.out, 1.0, 0, t, qw, n)?;
        Ok(Some(w.out.slice(0, t * n)))
    }

    /// `run_wide` from host values, for a check: the output of every token.
    pub fn read(&mut self, gpu: &Gpu, k: &AttnKernels, m: &Model, x: &[f32], w: &AttnWide) -> Result<Vec<f32>, String> {
        let (n, t) = (m.hp.n_embd, x.len() / m.hp.n_embd);
        let x = gpu.upload(x)?;
        // attention takes no Q6_K products, so those two stay empty
        let pre = MixedQ { q0: gpu.alloc(t * n)?, d0: gpu.alloc(t * n / 32)?, qk: gpu.alloc(1)?, dk: gpu.alloc(1)? };
        gpu.quant_q8_0(&k.quant, &x, t * n, &pre.q0, &pre.d0)?;
        let out = self.run_wide(gpu, k, m, &x, &pre, t, w, false)?.expect("an output was asked for");
        gpu.sync()?;
        gpu.download(&out)
    }

    /// The rows the caches hold, each value's bits as a number, for a check.
    pub fn caches(&self, gpu: &Gpu, m: &Model) -> Result<Vec<f32>, String> {
        let (kw, di) = (m.hp.n_head_kv * m.hp.head_dim, m.hp.idx_dim);
        let mut out = Vec::new();
        for (buf, len) in [(&self.kc, self.n * kw), (&self.vc, self.n * kw), (&self.idx_raw, self.n * di), (&self.pooled, self.n / self.ratio * di)] {
            if len > 0 {
                out.extend(gpu.download(&buf.slice(0, len))?.iter().map(|v| *v as f32));
            }
        }
        Ok(out)
    }

    /// One token from host values, with every intermediate value downloaded.
    pub fn step(&mut self, gpu: &Gpu, k: &AttnKernels, m: &Model, x: &[f32]) -> Result<AttnOut, String> {
        let hp = &m.hp;
        let (d, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let x = gpu.upload(x)?;
        let (out, mut runs) = self.run(gpu, k, m, &x, None, 1, true)?;
        let info = runs.remove(0);
        gpu.sync()?;
        Ok(AttnOut {
            q_full: gpu.download(&self.q_full.slice(0, nh * 2 * d))?,
            k_proj: gpu.download(&self.k_proj.slice(0, nkv * d))?,
            v: gpu.download(&self.v.slice(0, nkv * d))?,
            q: gpu.download(&self.q.slice(0, nh * d))?,
            k: gpu.download(&self.key.slice(0, nkv * d))?,
            idx_k_raw: gpu.download(&self.idx_k_raw.slice(0, hp.idx_dim))?,
            pool_new: if info.pooled { Some(gpu.download(&self.pool_new)?) } else { None },
            idx_q: gpu.download(&self.idx_q.slice(0, hp.idx_heads * hp.idx_dim))?,
            scores: info.scores,
            cells: info.cells,
            pregate: gpu.download(&self.pregate.slice(0, nh * d))?,
            out: gpu.download(&out)?,
        })
    }
}
