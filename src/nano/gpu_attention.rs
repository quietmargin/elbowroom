//! An attention layer on the card. A token reads every token so far while there are at most `top_k`; past that the
//! indexer chooses, on the card too. Steps and reads are the same launches with another number of tokens.

use crate::hip::{regroup, DevBuf, Gpu, LayerGain, NaCaches, NaKernels, NaLists, PartIn, NA_HEAD, NA_HEADS, NA_IDX, NA_IDX_HEADS, NA_QUERY, NA_ROWS, NS_WIDTH};
use crate::nano::model::Nano;
use crate::quant::Matrix;

/// The weights of a layer as they go to the card.
pub struct AttnWeights<'a> {
    pub q: Matrix<'a>,
    /// key, value, the indexer's key
    pub rows: [Matrix<'a>; 3],
    pub out: Matrix<'a>,
    pub idx_q: Matrix<'a>,
    /// [NA_IDX_HEADS][NS_WIDTH]: what each head of the indexer counts for
    pub idx_weight: Vec<f32>,
    /// weight and bias of the LayerNorms
    pub idx_q_norm: [Vec<f32>; 2],
    pub idx_k_norm: [Vec<f32>; 2],
    pub eps: f32,
    pub top_k: usize,
}

impl<'a> AttnWeights<'a> {
    pub fn of(m: &Nano<'a>, il: usize) -> Result<AttnWeights<'a>, String> {
        let s = &m.s;
        if (s.n_embd, s.n_head, s.head_dim, s.idx_heads, s.idx_dim) != (NS_WIDTH, NA_HEADS, NA_HEAD, NA_IDX_HEADS, NA_IDX) {
            return Err(format!(
                "attention of {} heads of {}, indexer {} of {}: the kernels are not made for it",
                s.n_head, s.head_dim, s.idx_heads, s.idx_dim
            ));
        }
        let q8 = |t: &str, n_in, n_out| m.q8(&format!("blk.{il}.{t}.weight"), n_in, n_out);
        let f32s = |t: &str, len| m.f32s(&format!("blk.{il}.indexer.{t}"), len);
        Ok(AttnWeights {
            q: q8("attn_q", NS_WIDTH, NA_QUERY)?,
            rows: [q8("attn_k", NS_WIDTH, NA_HEAD)?, q8("attn_v", NS_WIDTH, NA_HEAD)?, q8("indexer.attn_k", NS_WIDTH, NA_IDX)?],
            out: q8("attn_output", NA_QUERY, NS_WIDTH)?,
            idx_q: q8("indexer.attn_q_b", NS_WIDTH, NA_IDX_HEADS * NA_IDX)?,
            idx_weight: f32s("proj.weight", NS_WIDTH * NA_IDX_HEADS)?,
            idx_q_norm: [f32s("q_norm.weight", NS_WIDTH)?, f32s("q_norm.bias", NS_WIDTH)?],
            idx_k_norm: [f32s("k_norm.weight", NA_IDX)?, f32s("k_norm.bias", NA_IDX)?],
            eps: s.ln_eps as f32,
            top_k: s.idx_top_k,
        })
    }
}

/// Room for the indexer's scores; with more tokens so far, fewer tokens go in one launch.
const SCORES: usize = 1 << 21;

/// Work buffers for up to `cap` tokens at once, which all layers share.
pub struct AttnWork {
    q: DevBuf<f32>,
    rows: DevBuf<f32>,
    normed: (DevBuf<i8>, DevBuf<f32>),
    idx_q: DevBuf<f32>,
    weight: DevBuf<f32>,
    scores: DevBuf<f32>,
    pub lists: NaLists,
    p: DevBuf<f32>,
    /// the input of the last product
    pub inner: DevBuf<f32>,
    inner_q: (DevBuf<i8>, DevBuf<f32>),
    out: DevBuf<f32>,
    cap: usize,
}

impl AttnWork {
    /// `max_len`: the most tokens a layer's caches will hold.
    pub fn new(gpu: &Gpu, cap: usize, top_k: usize, max_len: usize) -> Result<AttnWork, String> {
        let n = cap * NA_QUERY;
        let lists = gpu.alloc((1 + cap) * top_k)?;
        gpu.put(&lists, &(0..top_k as i32).collect::<Vec<_>>())?;
        Ok(AttnWork {
            q: gpu.alloc(n)?,
            rows: gpu.alloc(cap * NA_ROWS)?,
            normed: (gpu.alloc(cap * NS_WIDTH)?, gpu.alloc(cap * NS_WIDTH / 32)?),
            idx_q: gpu.alloc(cap * NA_IDX_HEADS * NA_IDX)?,
            weight: gpu.alloc(cap * NA_IDX_HEADS)?,
            scores: gpu.alloc(SCORES.max(max_len))?,
            lists: NaLists { lists, top_k },
            p: gpu.alloc(cap * NA_HEADS * top_k.min(max_len))?,
            inner: gpu.alloc(n)?,
            inner_q: (gpu.alloc(n)?, gpu.alloc(n / 32)?),
            out: gpu.alloc(cap * NS_WIDTH)?,
            cap,
        })
    }
}

/// The weights of one layer and the rows of the tokens so far.
pub struct GpuAttention {
    /// the queries' matrix, then those of the rows
    w: DevBuf<u8>,
    out_w: DevBuf<u8>,
    idx_q: DevBuf<u8>,
    idx_weight: DevBuf<f32>,
    q_norm: LayerGain,
    k_norm: LayerGain,
    eps: f32,
    top_k: usize,
    pub rows: NaCaches,
    n: usize,
}

/// The rows of a layer's tokens on the host: keys, values, the indexer's keys.
pub struct SavedRows([Vec<u16>; 3]);

impl SavedRows {
    pub fn bytes(&self) -> usize {
        self.0.iter().map(|r| std::mem::size_of_val(r.as_slice())).sum()
    }
}

impl GpuAttention {
    /// `cap`: tokens the caches have room for at first.
    pub fn new(gpu: &Gpu, w: &AttnWeights, cap: usize) -> Result<GpuAttention, String> {
        let norm = |n: &[Vec<f32>; 2]| Ok::<_, String>(LayerGain { gain: gpu.upload(&n[0])?, bias: gpu.upload(&n[1])? });
        let mut rows = regroup(&[&w.q]);
        rows.extend(regroup(&w.rows.iter().collect::<Vec<_>>()));
        Ok(GpuAttention {
            w: gpu.upload(&rows)?,
            out_w: gpu.upload(&regroup(&[&w.out]))?,
            idx_q: gpu.upload(&regroup(&[&w.idx_q]))?,
            idx_weight: gpu.upload(&w.idx_weight)?,
            q_norm: norm(&w.idx_q_norm)?,
            k_norm: norm(&w.idx_k_norm)?,
            eps: w.eps,
            top_k: w.top_k,
            rows: NaCaches { k: gpu.alloc(cap * NA_HEAD)?, v: gpu.alloc(cap * NA_HEAD)?, idx: gpu.alloc(cap * NA_IDX)? },
            n: 0,
        })
    }

    /// Tokens the caches have room for.
    pub fn cap(&self) -> usize {
        self.rows.cap()
    }

    /// Bytes of a layer's caches with room for `cap` tokens, and of the largest of them.
    pub fn cap_bytes(cap: usize) -> (usize, usize) {
        (2 * cap * (2 * NA_HEAD + NA_IDX), 2 * cap * NA_HEAD)
    }

    /// Gives the caches room for `cap` tokens and keeps the rows they hold.
    pub fn set_cap(&mut self, gpu: &Gpu, cap: usize) -> Result<(), String> {
        if cap < self.n {
            return Err("the attention caches hold more tokens than the new size".into());
        }
        gpu.resize(&mut self.rows.k, cap * NA_HEAD, self.n * NA_HEAD)?;
        gpu.resize(&mut self.rows.v, cap * NA_HEAD, self.n * NA_HEAD)?;
        gpu.resize(&mut self.rows.idx, cap * NA_IDX, self.n * NA_IDX)
    }

    /// Tokens the caches hold.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Forgets every token from place `n` on. The next ones overwrite their rows.
    pub fn truncate(&mut self, n: usize) {
        self.n = self.n.min(n);
    }

    /// The rows of its tokens. The caller has waited for the card.
    pub fn save(&self, gpu: &Gpu) -> Result<SavedRows, String> {
        let rows = |b: &DevBuf<u16>, width: usize| if self.n == 0 { Ok(Vec::new()) } else { gpu.download(&b.slice(0, self.n * width)) };
        Ok(SavedRows([rows(&self.rows.k, NA_HEAD)?, rows(&self.rows.v, NA_HEAD)?, rows(&self.rows.idx, NA_IDX)?]))
    }

    /// The rows of `s` in place of its own. There is room for them, and the caller has waited for the card.
    pub fn load(&mut self, gpu: &Gpu, s: &SavedRows) -> Result<(), String> {
        let n = s.0[0].len() / NA_HEAD;
        if n > self.rows.cap() {
            return Err("the attention caches have no room for a saved conversation".into());
        }
        self.n = 0;
        for (b, r) in [&self.rows.k, &self.rows.v, &self.rows.idx].into_iter().zip(&s.0).filter(|(_, r)| !r.is_empty()) {
            gpu.put(b, r)?;
        }
        self.n = n;
        Ok(())
    }

    /// For timing: from now on as if `n` tokens had run; their rows are the caller's part.
    pub fn pretend(&mut self, n: usize) {
        self.n = n.min(self.rows.cap());
    }

    /// The first part of `run` alone: the tokens leave their rows for those after them.
    pub fn leave(&mut self, gpu: &Gpu, k: &NaKernels, x: &PartIn, t: usize, w: &AttnWork) -> Result<(), String> {
        if self.n + t > self.rows.cap() || t > w.cap {
            return Err("the attention caches are full, or the work buffers do not fit".into());
        }
        // the matrices of the rows come after that of the queries
        let at = NA_QUERY * (NS_WIDTH / 32 * 34);
        gpu.mvg_q8_0(&self.w.slice(at, self.w.len() - at), NS_WIDTH, NA_ROWS, &x.q, &x.d, &w.rows, 1.0, 0, t, NS_WIDTH, NA_ROWS)?;
        gpu.na_store(k, &w.rows, self.n, t, &self.k_norm, self.eps, &self.rows)?;
        self.n += t;
        Ok(())
    }

    /// The layer for `t` tokens from their inputs in `x`: [t][NS_WIDTH], and their outputs.
    pub fn run(&mut self, gpu: &Gpu, k: &NaKernels, x: &PartIn, t: usize, w: &AttnWork) -> Result<DevBuf<f32>, String> {
        let pos0 = self.n;
        if pos0 + t > self.rows.cap() {
            return Err("the attention caches are full".into());
        }
        if t > w.cap || self.top_k != w.lists.top_k {
            return Err("attention: the work buffers do not fit".into());
        }
        gpu.mvg_q8_0_parts(&self.w, NS_WIDTH, &x.q, &x.d, &[(&w.q, NA_QUERY, NA_QUERY), (&w.rows, NA_ROWS, NA_ROWS)], t, NS_WIDTH)?;
        gpu.na_store(k, &w.rows, pos0, t, &self.k_norm, self.eps, &self.rows)?;
        self.n += t;
        if self.n > self.top_k {
            gpu.na_norm(k, &x.x, t, &self.q_norm, self.eps, &self.idx_weight, (&w.normed.0, &w.normed.1, &w.weight))?;
            let iw = NA_IDX_HEADS * NA_IDX;
            gpu.mvg_q8_0(&self.idx_q, NS_WIDTH, iw, &w.normed.0, &w.normed.1, &w.idx_q, 1.0, 0, t, NS_WIDTH, iw)?;
            gpu.na_choose(k, &w.idx_q, &w.weight, &self.rows, pos0, t, &w.scores, &w.lists)?;
        }
        gpu.na_read(k, &w.q, &self.rows, &w.lists, pos0, t, &w.p, (&w.inner, &w.inner_q.0, &w.inner_q.1))?;
        gpu.mvg_q8_0(&self.out_w, NA_QUERY, NS_WIDTH, &w.inner_q.0, &w.inner_q.1, &w.out, 1.0, 0, t, NA_QUERY, NS_WIDTH)?;
        Ok(w.out.slice(0, t * NS_WIDTH))
    }
}
