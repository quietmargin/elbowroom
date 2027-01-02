//! The residual streams on the card: the embedding, the way from each part of a layer to the next, and the logits.
//! Every value stays on the device.

use crate::forward::ROW;
use crate::hip::{DevBuf, Gpu, Kernel, PartIn, NS_STREAMS, NS_WEIGHTS, NS_WIDTH, T_MAX};
use crate::nano::model::{Nano, Read, Write};
use crate::quant::{Format, Matrix};

/// The way from one part to the next: the weights of its launch, and the gains of the inputs it makes.
struct Place {
    w: DevBuf<f32>,
    gain: DevBuf<f32>,
    /// of the routed experts' input, where the next part is the mixer of a layer with experts
    routed: Option<DevBuf<f32>>,
}

pub struct GpuStreams {
    k_pass: Kernel,
    k_embd: Kernel,
    k_mv: Kernel,
    k_rows: Kernel,
    /// the rows of the image being read, [rows][NS_WIDTH]: a token id with `ROW` set names one of them
    rows: Option<DevBuf<f32>>,
    /// place p leads to part p, the parts in the order they run; the last one leads to the head
    places: Vec<Place>,
    eps: f32,
    output: DevBuf<u8>,
    n_vocab: usize,
}

/// Where the rows of the token table come from.
pub enum Table<'a> {
    /// the whole table is on the card
    Card(DevBuf<u8>),
    /// it stays in the file's memory; a step sends the rows of its tokens. Room for `cap` of them.
    Host { table: Matrix<'a>, rows: DevBuf<u8>, cap: usize },
}

impl<'a> Table<'a> {
    pub fn on_card(gpu: &Gpu, m: &Nano) -> Result<Table<'a>, String> {
        Ok(Table::Card(gpu.upload(m.q8("token_embd.weight", m.s.n_embd, m.s.n_vocab)?.data)?))
    }

    pub fn on_host(gpu: &Gpu, m: &Nano<'a>, cap: usize) -> Result<Table<'a>, String> {
        let table = m.q8("token_embd.weight", m.s.n_embd, m.s.n_vocab)?;
        Ok(Table::Host { rows: gpu.alloc(cap * table.row_bytes())?, table, cap })
    }
}

impl GpuStreams {
    pub fn new(gpu: &Gpu, m: &Nano) -> Result<GpuStreams, String> {
        GpuStreams::with(gpu, m, m.s.rms_eps as f32, &|_, _| ())
    }

    /// `new` with another `eps`, and with the weights of every place as `change` leaves them: for a check of the check.
    pub fn with(gpu: &Gpu, m: &Nano, eps: f32, change: &dyn Fn(usize, &mut [f32; NS_WEIGHTS])) -> Result<GpuStreams, String> {
        let s = &m.s;
        if (s.n_embd, s.hc) != (NS_WIDTH, NS_STREAMS) {
            return Err(format!("{} streams of {} values: the kernel is made for {NS_STREAMS} of {NS_WIDTH}", s.hc, s.n_embd));
        }
        let name = |il: usize, t: &str| format!("blk.{il}.{t}");
        // per part: how it reads, what is read with it, and how it writes
        let mut parts: Vec<(Read, Option<Read>, Option<Write>)> = Vec::new();
        for il in 0..s.n_layer {
            let routed = if s.ff_exp[il] > 0 { Some(m.read(&name(il, "hc_moe_read"), &name(il, "ffn_pre_exp_norm"))?) } else { None };
            parts.push((m.read(&name(il, "hc_attn_read"), &name(il, "attn_norm"))?, routed, Some(m.write(&name(il, "hc_attn"))?)));
            if s.ff[il].max(s.ff_exp[il]) > 0 {
                parts.push((m.read(&name(il, "hc_ffn_read"), &name(il, "ffn_norm"))?, None, Some(m.write(&name(il, "hc_ffn"))?)));
            }
        }
        parts.push((m.read("hc_head_read", "output_norm")?, None, None));
        let mut places = Vec::with_capacity(parts.len());
        let mut before: Option<&Write> = None;
        for (p, (read, routed, write)) in parts.iter().enumerate() {
            let mut w = [0f32; NS_WEIGHTS];
            let (keep, rest) = w.split_at_mut(NS_STREAMS);
            let (share, rest) = rest.split_at_mut(NS_STREAMS);
            let (first, second) = rest.split_at_mut(NS_STREAMS);
            if let Some(b) = before {
                keep.copy_from_slice(&b.keep);
                share.copy_from_slice(&b.share);
            }
            first.copy_from_slice(&read.weights);
            if let Some(r) = routed {
                second.copy_from_slice(&r.weights);
            }
            change(p, &mut w);
            places.push(Place { w: gpu.upload(&w)?, gain: gpu.upload(&read.norm)?, routed: routed.as_ref().map(|r| gpu.upload(&r.norm)).transpose()? });
            before = write.as_ref();
        }
        Ok(GpuStreams {
            k_pass: gpu.kernel("elb_ns_pass")?,
            k_embd: gpu.kernel("elb_embd_n_q8_0")?,
            k_mv: gpu.kernel("elb_mv_q8_0")?,
            k_rows: gpu.kernel("elb_embd_rows")?,
            rows: None,
            places,
            eps,
            output: gpu.upload(m.q8("output.weight", s.n_embd, s.n_vocab)?.data)?,
            n_vocab: s.n_vocab,
        })
    }

    /// The rows that token ids with `ROW` set stand for; None when the image has been read.
    pub fn set_rows(&mut self, rows: Option<DevBuf<f32>>) {
        self.rows = rows;
    }

    /// The number of parts; the place after the last leads to the head.
    pub fn n_parts(&self) -> usize {
        self.places.len() - 1
    }

    /// Whether the routed experts' input is made on the way to part `p`.
    pub fn has_routed(&self, p: usize) -> bool {
        self.places[p].routed.is_some()
    }

    /// The embedding of each token in all streams: [tokens][NS_STREAMS][NS_WIDTH]. `ids` has room for the tokens.
    pub fn embd(&self, gpu: &Gpu, table: &Table, tokens: &[u32], ids: &DevBuf<i32>, res: &DevBuf<f32>) -> Result<(), String> {
        self.embd_in(gpu, table, tokens, ids, NS_STREAMS, res)
    }

    /// `embd` in so many streams: [tokens][streams][NS_WIDTH].
    pub fn embd_in(&self, gpu: &Gpu, table: &Table, tokens: &[u32], ids: &DevBuf<i32>, streams: usize, res: &DevBuf<f32>) -> Result<(), String> {
        if tokens.first().is_some_and(|t| t & ROW != 0) {
            // rows of an image come in order and never mixed with tokens
            let (first, rows) = ((tokens[0] & !ROW) as usize, self.rows.as_ref().ok_or("embedding: no image is being read")?);
            if tokens.iter().enumerate().any(|(i, t)| *t != ROW | (first + i) as u32) || (first + tokens.len()) * NS_WIDTH > rows.len() {
                return Err("embedding: rows of an image out of order or out of range".into());
            }
            let n = tokens.len() * NS_WIDTH;
            return gpu.embd_rows(&self.k_rows, &rows.slice(first * NS_WIDTH, n), NS_WIDTH, streams, &res.slice(0, n * streams));
        }
        if tokens.iter().any(|t| *t as usize >= self.n_vocab) || tokens.len() > ids.len() {
            return Err("embedding: a token out of range, or too many tokens".into());
        }
        let res = res.slice(0, tokens.len() * streams * NS_WIDTH);
        let go = |w: &DevBuf<u8>, list: Vec<i32>| {
            gpu.put(ids, &list)?;
            gpu.embd_n(&self.k_embd, w, Format::Q8_0, ids, tokens.len(), NS_WIDTH, streams, &res)
        };
        // kernels of the step before may still read the list and the rows
        gpu.sync()?;
        match table {
            Table::Card(w) => go(w, tokens.iter().map(|t| *t as i32).collect()),
            Table::Host { table, rows, cap } => {
                if tokens.len() > *cap {
                    return Err("embedding: more tokens than there is room for rows".into());
                }
                let bytes: Vec<u8> = tokens.iter().flat_map(|t| table.row(*t as usize)).copied().collect();
                gpu.write(rows, 0, &bytes)?;
                // the rows are a small table of their own, in the order of the tokens
                go(rows, (0..tokens.len() as i32).collect())
            }
        }
    }

    /// The way to part `p` (or, past the last part, to the head): writes `out`, the output of the part before, to the
    /// streams in `res`, and makes the input of part `p` in `x`, and in `routed` that of the experts after it.
    pub fn pass(&self, gpu: &Gpu, p: usize, res: &DevBuf<f32>, out: Option<&DevBuf<f32>>, x: &PartIn, routed: &PartIn) -> Result<(), String> {
        let at = &self.places[p];
        if out.is_none() != (p == 0) {
            return Err("only the first part has none before it".into());
        }
        gpu.ns_pass(&self.k_pass, res, out, &at.w, self.eps, (&at.gain, x), at.routed.as_ref().map(|g| (g, routed)))
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    /// The logits of the first `n` tokens of the vocabulary, for one token's input in `x`.
    pub fn first_logits(&self, gpu: &Gpu, x: &PartIn, n: usize, y: &DevBuf<f32>) -> Result<(), String> {
        let rows = self.output.slice(0, n * (NS_WIDTH / 32 * 34));
        gpu.mv_q8_0_n(&self.k_mv, &rows, NS_WIDTH, n, &x.q, &x.d, y, 1.0, 0, 1, NS_WIDTH, n)
    }

    /// The logits of the first `n` tokens that `list` names, for one token's input in `x`. `k`: elb_mv_q8_0_rows.
    pub fn some_logits(&self, gpu: &Gpu, k: &Kernel, x: &PartIn, list: &DevBuf<i32>, n: usize, y: &DevBuf<f32>) -> Result<(), String> {
        gpu.mv_q8_0_rows(k, &self.output, NS_WIDTH, self.n_vocab, list, n, &x.q, &x.d, y)
    }

    /// The logits of `t` tokens from the head's input: [t][n_vocab].
    pub fn logits(&self, gpu: &Gpu, x: &PartIn, t: usize, y: &DevBuf<f32>) -> Result<(), String> {
        if t > T_MAX {
            return Err(format!("logits of at most {T_MAX} tokens at a time"));
        }
        gpu.mv_q8_0_n(&self.k_mv, &self.output, NS_WIDTH, self.n_vocab, &x.q, &x.d, y, 1.0, 0, t, NS_WIDTH, self.n_vocab)
    }
}
