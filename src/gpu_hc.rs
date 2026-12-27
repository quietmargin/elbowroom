//! Embedding, hyper-connections and output head on the GPU, one token at a time, with the plain kernels.
//! The `_dev` calls keep every value on the device; the others upload their input and download their
//! result, for checks. The weights of every mixer used stay on the device.

use crate::hc::HcMix;
use crate::hip::{DevBuf, Gpu, Kernel, LayerOut, T_MAX};
use crate::model::Model;
use crate::quant::Format;
use std::collections::HashMap;

/// A layer input ([t][n_embd]) quantized on the device: for a Q8_0 product (q0, d0) and for a Q6_K product (qk, dk).
pub struct MixedQ {
    pub q0: DevBuf<i8>,
    pub d0: DevBuf<f32>,
    pub qk: DevBuf<i8>,
    pub dk: DevBuf<f32>,
}

/// The weights of the draft block's input.
struct DevMtp {
    eh_proj: DevBuf<u8>,
    /// enorm, once per stream
    enorm: DevBuf<f32>,
    hnorm: DevBuf<f32>,
    e: DevBuf<f32>,
    en: DevBuf<f32>,
    hn: DevBuf<f32>,
    cat: DevBuf<f32>,
    cq: DevBuf<i8>,
    cd: DevBuf<f32>,
    /// tokens the work buffers hold
    cap: usize,
}

struct DevHc {
    norm: DevBuf<f32>,
    down: DevBuf<u8>,
    n_down: usize,
    up: DevBuf<u8>,
}

/// The most tokens past the first ones that a draft may pick from, see `GpuHc::pick_among`.
const MORE_ROWS: usize = 16384;

/// The results of `mix_dev` for the tokens of a long read, kept until the experts ran over all of them.
struct Kept {
    mixed: DevBuf<f32>,
    mq: DevBuf<i8>,
    md: DevBuf<f32>,
    mkq: DevBuf<i8>,
    mkd: DevBuf<f32>,
    lo: DevBuf<f32>,
}

/// A token id with this bit set stands for a row of the image being read: the row's index is the rest of the id.
pub const ROW: u32 = 1 << 31;

pub struct GpuHc<'a> {
    m: &'a Model<'a>,
    gpu: Gpu,
    k_embd: Kernel,
    k_norm: Kernel,
    k_quant: Kernel,
    k_mv: Kernel,
    k_mv_rows: Kernel,
    k_embd_n: Kernel,
    k_embd_rows: Kernel,
    /// the rows of the image being read, [rows][n_embd]: a token id with `ROW` set names one of them
    rows: Option<DevBuf<f32>>,
    /// tokens the work buffers have room for
    cap: usize,
    tok_ids: DevBuf<i32>,
    /// rows of the output matrix past the first ones that a draft may also pick, see `pick_among`
    more_rows: crate::hip::Shared<i32>,
    /// if set, `pick_among` adds what it was sure of: the first logit less the second, and the first's probability among those read
    pub conf: Option<Vec<[f32; 2]>>,
    k_mixed: Kernel,
    k_combine: Kernel,
    k_combine_norm: Kernel,
    k_cat: Kernel,
    mtp: Option<DevMtp>,
    hc: HashMap<String, DevHc>,
    tok_embd: Option<(DevBuf<u8>, Format)>,
    output: Option<DevBuf<u8>>,
    // work buffers
    xn: DevBuf<f32>,
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    /// per token `lo_stride` values: the low-rank values, then one scatter weight per stream
    lo: DevBuf<f32>,
    lo_stride: usize,
    lq: DevBuf<i8>,
    ld: DevBuf<f32>,
    gate: DevBuf<f32>,
    mixed: DevBuf<f32>,
    mq: DevBuf<i8>,
    md: DevBuf<f32>,
    mkq: DevBuf<i8>,
    mkd: DevBuf<f32>,
    kept: Option<Kept>,
    logits: DevBuf<f32>,
}

impl<'a> GpuHc<'a> {
    pub fn new(m: &'a Model<'a>) -> Result<GpuHc<'a>, String> {
        let gpu = Gpu::new()?;
        let hp = &m.hp;
        let (n, wide) = (hp.n_embd, hp.n_embd * hp.hc);
        if !hp.hc_rank.is_multiple_of(32) {
            return Err("unsupported hyper-connection rank".into());
        }
        // whole blocks of 32, so that one call quantizes the low-rank values of every token
        let lo_stride = (hp.hc_rank + hp.hc).div_ceil(32) * 32;
        let lo = gpu.alloc(T_MAX * lo_stride)?;
        gpu.zero(&lo)?;
        let embd = if m.tok_embd()?.fmt == Format::Q6K { ["elb_embd_q6_k", "elb_embd_n_q6_k"] } else { ["elb_embd_q8_0", "elb_embd_n_q8_0"] };
        Ok(GpuHc {
            m,
            k_embd: gpu.kernel(embd[0])?,
            k_norm: gpu.kernel("elb_hc_norm")?,
            k_quant: gpu.kernel("elb_quant_q8_0")?,
            k_mv: gpu.kernel("elb_mv_q8_0")?,
            k_mv_rows: gpu.kernel("elb_mv_q8_0_rows")?,
            k_embd_n: gpu.kernel(embd[1])?,
            k_embd_rows: gpu.kernel("elb_embd_rows")?,
            rows: None,
            cap: T_MAX,
            tok_ids: gpu.alloc(T_MAX)?,
            more_rows: gpu.shared(MORE_ROWS)?,
            conf: None,
            k_mixed: gpu.kernel("elb_hc_mixed")?,
            k_combine: gpu.kernel("elb_hc_combine")?,
            k_combine_norm: gpu.kernel("elb_hc_combine_norm")?,
            k_cat: gpu.kernel("elb_cat2")?,
            mtp: None,
            hc: HashMap::new(),
            tok_embd: None,
            output: None,
            xn: gpu.alloc(T_MAX * wide)?,
            xq: gpu.alloc(T_MAX * wide)?,
            xd: gpu.alloc(T_MAX * wide / 32)?,
            lo,
            lo_stride,
            lq: gpu.alloc(T_MAX * lo_stride)?,
            ld: gpu.alloc(T_MAX * lo_stride / 32)?,
            gate: gpu.alloc(T_MAX * wide)?,
            mixed: gpu.alloc(T_MAX * n)?,
            mq: gpu.alloc(T_MAX * n)?,
            md: gpu.alloc(T_MAX * n / 32)?,
            mkq: gpu.alloc(T_MAX * n)?,
            mkd: gpu.alloc(T_MAX * n / 256)?,
            kept: None,
            logits: gpu.alloc(T_MAX * hp.n_vocab)?,
            gpu,
        })
    }

    /// The rows that token ids with `ROW` set stand for, [rows][n_embd]; None when the image has been read.
    pub fn set_rows(&mut self, rows: Option<DevBuf<f32>>) {
        self.rows = rows;
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Room for `cap` tokens in the work buffers. They hold nothing between two steps.
    pub fn grow(&mut self, cap: usize) -> Result<(), String> {
        if cap <= self.cap {
            return Ok(());
        }
        let hp = &self.m.hp;
        let (n, wide, ls, g) = (hp.n_embd, hp.n_embd * hp.hc, self.lo_stride, &self.gpu);
        // kernels of the step before may still read the old buffers
        g.sync()?;
        self.xn = g.alloc(cap * wide)?;
        self.xq = g.alloc(cap * wide)?;
        self.xd = g.alloc(cap * wide / 32)?;
        self.lo = g.alloc(cap * ls)?;
        g.zero(&self.lo)?;
        self.lq = g.alloc(cap * ls)?;
        self.ld = g.alloc(cap * ls / 32)?;
        self.gate = g.alloc(cap * wide)?;
        self.mixed = g.alloc(cap * n)?;
        self.mq = g.alloc(cap * n)?;
        self.md = g.alloc(cap * n / 32)?;
        self.mkq = g.alloc(cap * n)?;
        self.mkd = g.alloc(cap * n / 256)?;
        self.tok_ids = g.alloc(cap)?;
        self.cap = cap;
        Ok(())
    }

    /// The embedding of each token, once per stream, into `res`: [tokens][hc][n_embd].
    pub fn embd_dev(&mut self, tokens: &[u32], res: &DevBuf<f32>) -> Result<(), String> {
        let hp = &self.m.hp;
        let wide = hp.n_embd * hp.hc;
        if tokens.first().is_some_and(|t| t & ROW != 0) {
            // rows of an image come in order and never mixed with tokens
            let (first, rows) = ((tokens[0] & !ROW) as usize, self.rows.as_ref().ok_or("embedding: no image is being read")?);
            if tokens.iter().enumerate().any(|(i, t)| *t != ROW | (first + i) as u32) || (first + tokens.len()) * hp.n_embd > rows.len() {
                return Err("embedding: rows of an image out of order or out of range".into());
            }
            return self.gpu.embd_rows(
                &self.k_embd_rows,
                &rows.slice(first * hp.n_embd, tokens.len() * hp.n_embd),
                hp.n_embd,
                hp.hc,
                &res.slice(0, tokens.len() * wide),
            );
        }
        if self.tok_embd.is_none() {
            let table = self.m.tok_embd()?;
            self.tok_embd = Some((self.gpu.upload(table.data)?, table.fmt));
        }
        let (w, fmt) = self.tok_embd.as_ref().expect("loaded above");
        if tokens.len() > T_MAX {
            let rows = w.len() / fmt.bytes(hp.n_embd);
            if tokens.len() > self.cap || tokens.iter().any(|t| *t as usize >= rows) {
                return Err("embedding: too many tokens for the buffers, or a token out of range".into());
            }
            // kernels of the step before may still read the list
            self.gpu.sync()?;
            self.gpu.put(&self.tok_ids, &tokens.iter().map(|t| *t as i32).collect::<Vec<i32>>())?;
            return self.gpu.embd_n(&self.k_embd_n, w, *fmt, &self.tok_ids, tokens.len(), hp.n_embd, hp.hc, &res.slice(0, tokens.len() * wide));
        }
        for (t, &token) in tokens.iter().enumerate() {
            self.gpu.embd(&self.k_embd, w, *fmt, token, hp.n_embd, hp.hc, &res.slice(t * wide, wide))?;
        }
        Ok(())
    }

    /// The draft block's input streams for `tokens`, each with the streams `hs[t]` that the trunk (or the block
    /// itself) left one position earlier: eh_proj [norm(embedding) ; norm(h)_s] for each stream s.
    /// `out` is [tokens][hc][n_embd]; with one token it may be `hs[0]`. An entry of `hs` may hold the streams of
    /// several tokens in a row.
    pub fn mtp_input_dev(&mut self, tokens: &[u32], hs: &[DevBuf<f32>], out: &DevBuf<f32>) -> Result<(), String> {
        let hp = &self.m.hp;
        let (n, wide, t) = (hp.n_embd, hp.n_embd * hp.hc, tokens.len());
        self.load_mtp()?;
        if t > self.mtp.as_ref().unwrap().cap {
            // kernels of the step before may still read the old buffers
            self.gpu.sync()?;
            let (g, w) = (&self.gpu, self.mtp.as_mut().unwrap());
            w.e = g.alloc(t * wide)?;
            w.en = g.alloc(t * wide)?;
            w.hn = g.alloc(t * wide)?;
            w.cat = g.alloc(t * 2 * wide)?;
            w.cq = g.alloc(t * 2 * wide)?;
            w.cd = g.alloc(t * 2 * wide / 32)?;
            w.cap = t;
        }
        let e = self.mtp.as_ref().unwrap().e.slice(0, t * wide);
        self.embd_dev(tokens, &e)?;
        let (g, w) = (&self.gpu, self.mtp.as_ref().unwrap());
        g.hc_norm(&self.k_norm, &e, &w.enorm, n, hp.rms_eps, &w.en.slice(0, t * wide), None)?;
        // one RMS over all streams of h together
        let mut at = 0;
        for h in hs {
            g.hc_norm(&self.k_norm, h, &w.hnorm, wide, hp.rms_eps, &w.hn.slice(at, h.len()), None)?;
            at += h.len();
        }
        if at != t * wide {
            return Err("mtp_input_dev: the streams do not match the tokens".into());
        }
        g.cat2(&self.k_cat, &w.en.slice(0, t * wide), &w.hn.slice(0, t * wide), n, &w.cat.slice(0, t * 2 * wide))?;
        g.quant_q8_0(&self.k_quant, &w.cat, t * 2 * wide, &w.cq, &w.cd)?;
        g.mvg_q8_0(&w.eh_proj, 2 * n, n, &w.cq, &w.cd, out, 1.0, 0, t * hp.hc, 2 * n, n)
    }

    /// Mixes the streams in `res` ([t][hc][n_embd]) into one layer input per token, see `mixed()`, and keeps the
    /// scatter weights for `combine_dev`.
    pub fn mix_dev(&mut self, prefix: &str, res: &DevBuf<f32>, t: usize) -> Result<(), String> {
        let hp = &self.m.hp;
        let (n, wide) = (hp.n_embd, hp.n_embd * hp.hc);
        self.load(prefix)?;
        let w = &self.hc[prefix];
        self.gpu.hc_norm(&self.k_norm, &res.slice(0, t * wide), &w.norm, n, hp.rms_eps, &self.xn.slice(0, t * wide), Some((&self.xq, &self.xd)))?;
        self.mix_after_norm(prefix, t)
    }

    fn load(&mut self, prefix: &str) -> Result<(), String> {
        if !self.hc.contains_key(prefix) {
            let w = self.m.hc(prefix)?;
            let dev = DevHc {
                norm: self.gpu.upload(&w.norm)?,
                down: self.gpu.upload(&crate::hip::regroup_q8_0_mat(w.down.data, w.down.n_in))?,
                n_down: w.down.n_out,
                up: self.gpu.upload(&crate::hip::regroup_q8_0_mat(w.up.data, w.up.n_in))?,
            };
            self.hc.insert(prefix.to_string(), dev);
        }
        Ok(())
    }

    /// `combine_dev` of a layer's output, then `mix_dev` with the weights of `prefix` on the streams it leaves,
    /// with one launch less.
    pub fn combine_mix_dev(&mut self, res: &DevBuf<f32>, block_out: &LayerOut, prefix: &str, t: usize) -> Result<(), String> {
        let hp = &self.m.hp;
        let (n, wide) = (hp.n_embd, hp.n_embd * hp.hc);
        self.load(prefix)?;
        let w = &self.hc[prefix];
        // the scatter weights of the mix before; the products below write over them after this launch
        let inject = self.lo.slice(hp.hc_rank, self.lo.len() - hp.hc_rank);
        self.gpu.hc_combine_norm(
            &self.k_combine_norm,
            &res.slice(0, t * wide),
            block_out,
            &inject,
            n,
            hp.hc,
            self.lo_stride,
            &w.norm,
            hp.rms_eps,
            &self.xn.slice(0, t * wide),
            &self.xq,
            &self.xd,
        )?;
        self.mix_after_norm(prefix, t)
    }

    fn mix_after_norm(&self, prefix: &str, t: usize) -> Result<(), String> {
        let hp = &self.m.hp;
        let (n, wide) = (hp.n_embd, hp.n_embd * hp.hc);
        let w = &self.hc[prefix];
        let (g, ls) = (&self.gpu, self.lo_stride);
        let xn = self.xn.slice(0, t * wide);
        // a head's mixer has no scatter rows; the gate reads only the first hc_rank rows of each token
        g.mvg_q8_0(&w.down, wide, w.n_down, &self.xq, &self.xd, &self.lo, 1.0 / hp.hc as f32, hp.hc_rank, t, wide, ls)?;
        g.quant_q8_0(&self.k_quant, &self.lo, t * ls, &self.lq, &self.ld)?;
        g.mvg_q8_0(&w.up, hp.hc_rank, wide, &self.lq, &self.ld, &self.gate, 1.0, 0, t, ls, wide)?;
        g.hc_mixed(&self.k_mixed, &xn, &self.gate.slice(0, t * wide), n, hp.hc, &self.mixed.slice(0, t * n), &self.mq, &self.md, &self.mkq, &self.mkd)
    }

    /// The result of the last `mix_dev`: [t][n_embd].
    pub fn mixed(&self, t: usize) -> DevBuf<f32> {
        self.mixed.slice(0, t * self.m.hp.n_embd)
    }

    /// The result of the last `mix_dev`, quantized.
    pub fn mixed_q(&self, t: usize) -> MixedQ {
        let n = t * self.m.hp.n_embd;
        MixedQ { q0: self.mq.slice(0, n), d0: self.md.slice(0, n / 32), qk: self.mkq.slice(0, n), dk: self.mkd.slice(0, n / 256) }
    }

    /// `mixed` and `mixed_q` for the `t` tokens from token `first` of the last `mix_dev` on.
    pub fn mixed_at(&self, first: usize, t: usize) -> (DevBuf<f32>, MixedQ) {
        let n = self.m.hp.n_embd;
        let q = MixedQ {
            q0: self.mq.slice(first * n, t * n),
            d0: self.md.slice(first * n / 32, t * n / 32),
            qk: self.mkq.slice(first * n, t * n),
            dk: self.mkd.slice(first * n / 256, t * n / 256),
        };
        (self.mixed.slice(first * n, t * n), q)
    }

    /// Bytes of device memory `keep_room` takes per token.
    pub fn keep_bytes(&self) -> usize {
        let n = self.m.hp.n_embd;
        6 * n + n / 8 + n / 64 + 4 * self.lo_stride
    }

    /// Room to `keep` the mixes of `cap` tokens; 0 gives it back. Not while a step's kernels may still run.
    pub fn keep_room(&mut self, cap: usize) -> Result<(), String> {
        self.kept = None;
        if cap > 0 {
            let (n, g) = (self.m.hp.n_embd, &self.gpu);
            self.kept = Some(Kept {
                mixed: g.alloc(cap * n)?,
                mq: g.alloc(cap * n)?,
                md: g.alloc(cap * n / 32)?,
                mkq: g.alloc(cap * n)?,
                mkd: g.alloc(cap * n / 256)?,
                lo: g.alloc(cap * self.lo_stride)?,
            });
        }
        Ok(())
    }

    /// Keeps the last `mix_dev` of `t` tokens as tokens `first` on of the kept ones.
    pub fn keep(&self, first: usize, t: usize) -> Result<(), String> {
        let (n, ls, g) = (self.m.hp.n_embd, self.lo_stride, &self.gpu);
        let k = self.kept.as_ref().ok_or("keep: no room")?;
        g.copy(&self.mixed.slice(0, t * n), &k.mixed.slice(first * n, t * n))?;
        g.copy(&self.mq.slice(0, t * n), &k.mq.slice(first * n, t * n))?;
        g.copy(&self.md.slice(0, t * n / 32), &k.md.slice(first * n / 32, t * n / 32))?;
        g.copy(&self.mkq.slice(0, t * n), &k.mkq.slice(first * n, t * n))?;
        g.copy(&self.mkd.slice(0, t * n / 256), &k.mkd.slice(first * n / 256, t * n / 256))?;
        g.copy(&self.lo.slice(0, t * ls), &k.lo.slice(first * ls, t * ls))
    }

    /// `mixed_at` for the first `t` kept tokens.
    pub fn kept_at(&self, t: usize) -> Result<(DevBuf<f32>, MixedQ), String> {
        let n = self.m.hp.n_embd;
        let k = self.kept.as_ref().ok_or("kept_at: no room")?;
        let q = MixedQ { q0: k.mq.slice(0, t * n), d0: k.md.slice(0, t * n / 32), qk: k.mkq.slice(0, t * n), dk: k.mkd.slice(0, t * n / 256) };
        Ok((k.mixed.slice(0, t * n), q))
    }

    /// `combine_dev` for the kept tokens: `res` and `block_out` are theirs, from the first one on.
    pub fn combine_kept(&self, res: &DevBuf<f32>, block_out: &DevBuf<f32>) -> Result<(), String> {
        let hp = &self.m.hp;
        let k = self.kept.as_ref().ok_or("combine_kept: no room")?;
        let inject = k.lo.slice(hp.hc_rank, k.lo.len() - hp.hc_rank);
        self.gpu.hc_combine(&self.k_combine, res, block_out, &inject, hp.n_embd, hp.hc, self.lo_stride)
    }

    /// `combine_dev` for some of the tokens of the last `mix_dev`: `res` and `block_out` are those of the tokens
    /// from token `first` on.
    pub fn combine_dev_at(&self, res: &DevBuf<f32>, block_out: &DevBuf<f32>, first: usize) -> Result<(), String> {
        let hp = &self.m.hp;
        let at = first * self.lo_stride + hp.hc_rank;
        let inject = self.lo.slice(at, self.lo.len() - at);
        self.gpu.hc_combine(&self.k_combine, res, block_out, &inject, hp.n_embd, hp.hc, self.lo_stride)
    }

    /// Adds a layer's output ([t][n_embd]) to the streams in `res`, with the scatter weights of the last `mix_dev`.
    pub fn combine_dev(&self, res: &DevBuf<f32>, block_out: &DevBuf<f32>) -> Result<(), String> {
        let hp = &self.m.hp;
        let inject = self.lo.slice(hp.hc_rank, self.lo.len() - hp.hc_rank);
        self.gpu.hc_combine(&self.k_combine, &res.slice(0, block_out.len() * hp.hc), block_out, &inject, hp.n_embd, hp.hc, self.lo_stride)
    }

    /// Puts the output matrix on the device now, not at the first logits. With elastic memory it must be there
    /// before the expert bank takes what is left.
    pub fn load_output(&mut self) -> Result<(), String> {
        if self.output.is_none() {
            self.output = Some(self.gpu.upload(self.m.output()?.data)?);
        }
        Ok(())
    }

    /// The same for the buffers of the draft block's input.
    pub fn load_mtp(&mut self) -> Result<(), String> {
        let hp = &self.m.hp;
        let wide = hp.n_embd * hp.hc;
        if self.mtp.is_none() {
            let (eh_proj, enorm, hnorm) = self.m.mtp_input()?;
            let g = &self.gpu;
            self.mtp = Some(DevMtp {
                eh_proj: g.upload(&crate::hip::regroup_q8_0_mat(eh_proj.data, 2 * hp.n_embd))?,
                enorm: g.upload(&enorm.repeat(hp.hc))?,
                hnorm: g.upload(&hnorm)?,
                e: g.alloc(T_MAX * wide)?,
                en: g.alloc(T_MAX * wide)?,
                hn: g.alloc(T_MAX * wide)?,
                cat: g.alloc(T_MAX * 2 * wide)?,
                cq: g.alloc(T_MAX * 2 * wide)?,
                cd: g.alloc(T_MAX * 2 * wide / 32)?,
                cap: T_MAX,
            });
        }
        Ok(())
    }

    /// The logits for the result of the last `mix_dev`, per token, downloaded.
    pub fn logits_dev(&mut self, t: usize) -> Result<Vec<Vec<f32>>, String> {
        let hp = &self.m.hp;
        if self.output.is_none() {
            self.output = Some(self.gpu.upload(self.m.output()?.data)?);
        }
        let (n, v) = (hp.n_embd, hp.n_vocab);
        self.gpu.mv_q8_0_n(&self.k_mv, self.output.as_ref().unwrap(), n, v, &self.mq, &self.md, &self.logits, 1.0, 0, t, n, v)?;
        self.gpu.sync()?;
        let all = self.gpu.download(&self.logits.slice(0, t * v))?;
        Ok(all.chunks_exact(v).map(<[f32]>::to_vec).collect())
    }

    /// The token with the largest logit for the result of the last `mix_dev` (one token), among the first
    /// `n_first` tokens of the vocabulary and the tokens of `more`, which are all past those. The rows of the
    /// other tokens are not read. `more_changed`: `more` is not what the last call had.
    pub fn pick_among(&mut self, n_first: usize, more: &[u32], more_changed: bool) -> Result<u32, String> {
        let hp = &self.m.hp;
        if self.output.is_none() {
            self.output = Some(self.gpu.upload(self.m.output()?.data)?);
        }
        let (n, v) = (hp.n_embd, hp.n_vocab);
        let n_first = n_first.min(v);
        let n_more = more.len().min(MORE_ROWS).min(v - n_first);
        let w = self.output.as_ref().unwrap();
        self.gpu.mv_q8_0_n(&self.k_mv, &w.slice(0, n_first * (n / 32 * 34)), n, n_first, &self.mq, &self.md, &self.logits, 1.0, 0, 1, n, n_first)?;
        if n_more > 0 {
            if more_changed {
                // no kernel that reads the list is running: every call ends with a wait
                self.more_rows.write(&more[..n_more].iter().map(|t| *t as i32).collect::<Vec<i32>>());
            }
            let y = self.logits.slice(n_first, n_more);
            self.gpu.mv_q8_0_rows(&self.k_mv_rows, w, n, v, &self.more_rows.dev(), n_more, &self.mq, &self.md, &y)?;
        }
        self.gpu.sync()?;
        let got = self.gpu.download(&self.logits.slice(0, n_first + n_more))?;
        let (a, b) = crate::generate::top2(&got);
        if let Some(conf) = self.conf.as_mut() {
            let sum: f64 = got.iter().map(|l| ((*l - a.1) as f64).exp()).sum();
            conf.push([a.1 - b.1, (1.0 / sum) as f32]);
        }
        let best = a.0 as usize;
        Ok(if best < n_first { best as u32 } else { more[best - n_first] })
    }

    /// For checks: the streams of one token, copied to the host.
    pub fn embd(&mut self, token: u32) -> Result<Vec<f32>, String> {
        let res = self.gpu.alloc::<f32>(self.m.hp.n_embd * self.m.hp.hc)?;
        self.embd_dev(&[token], &res)?;
        self.gpu.sync()?;
        self.gpu.download(&res)
    }

    /// For checks: `hc::mix` on the card, from host values to host values.
    pub fn mix(&mut self, prefix: &str, res: &[f32]) -> Result<HcMix, String> {
        let hp = &self.m.hp;
        let res = self.gpu.upload(res)?;
        self.mix_dev(prefix, &res, 1)?;
        self.gpu.sync()?;
        let n_down = self.hc[prefix].n_down;
        Ok(HcMix {
            xn: self.gpu.download(&self.xn.slice(0, res.len()))?,
            mixed: self.gpu.download(&self.mixed(1))?,
            inject: self.gpu.download(&self.lo.slice(0, n_down))?.split_off(hp.hc_rank),
        })
    }

    /// For checks: `hc::combine` on the card, from host values to host values.
    pub fn combine(&mut self, res: &[f32], block_out: &[f32], inject: &[f32]) -> Result<Vec<f32>, String> {
        let hp = &self.m.hp;
        let res = self.gpu.upload(res)?;
        let block_out = self.gpu.upload(block_out)?;
        let inject = self.gpu.upload(inject)?;
        self.gpu.hc_combine(&self.k_combine, &res, &block_out, &inject, hp.n_embd, hp.hc, hp.hc)?;
        self.gpu.sync()?;
        self.gpu.download(&res)
    }

    /// For checks: the logits of one mixed row, from host values to host values.
    pub fn logits(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        self.gpu.put(&self.mixed, x)?;
        self.gpu.quant_q8_0(&self.k_quant, &self.mixed, x.len(), &self.mq, &self.md)?;
        Ok(self.logits_dev(1)?.remove(0))
    }
}
