//! Mistral 5 Nano's forward pass in f64 on the host. It is the description the kernels are built from and checked
//! against, as qwen4/exact.rs is for Qwen4.
//! `Rounding::None` leaves out what llama.cpp rounds on the way; `Rounding::Llama` rounds the input of a quantized
//! product and the kept keys and values as llama.cpp's processor code does.

use crate::gguf::Gguf;
use crate::math64::{dot, layer_norm, par_map, rms_norm, round_f32, sigmoid, stream_norm, to_f32, Math, Rounding};
use crate::nano::model::{Nano, Read, Sizes, Write, UPDATES};
use crate::quant::{Format, Matrix};

/// The activation is max(0, CAP * tanh(x / CAP))^2.
const CAP: f64 = 16.0;
/// The 1e-6 in the norms of the recurrent layers' queries and keys. It is not in the file.
pub const QK_EPS: f64 = 1e-6;

struct Gdp<'a> {
    q: Matrix<'a>,
    /// rows by update, then head
    k: Matrix<'a>,
    v: Matrix<'a>,
    gate: Matrix<'a>,
    alpha: Matrix<'a>,
    beta: Matrix<'a>,
    out: Matrix<'a>,
    /// per channel (q, k, v) the taps, oldest input first
    conv: Vec<f32>,
    /// below zero: the decay is exp(a * softplus(alpha + dt))
    a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
    /// the last inputs of the convolution, and per head the state, [value][key]
    hist: Vec<f64>,
    state: Vec<f64>,
}

struct Attn<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    out: Matrix<'a>,
    idx_q: Matrix<'a>,
    idx_k: Matrix<'a>,
    /// [n_embd] per indexer head
    idx_weight: Vec<f32>,
    /// weight and bias
    idx_q_norm: [Vec<f32>; 2],
    idx_k_norm: [Vec<f32>; 2],
    keys: Vec<f64>,
    values: Vec<f64>,
    idx_keys: Vec<f64>,
}

enum Mixer<'a> {
    Gdp(Gdp<'a>),
    Attn(Attn<'a>),
}

struct Experts<'a> {
    /// from the streams before the mixer
    read: Read,
    router: Vec<f32>,
    bias: Vec<f32>,
    latent_down: Matrix<'a>,
    latent_up: Matrix<'a>,
    latent_norm: Vec<f32>,
    /// all experts, one after the other
    up: &'a [u8],
    down: &'a [u8],
}

struct Ffn<'a> {
    read: Read,
    write: Write,
    /// the plain part, or the expert that every token uses
    up: Matrix<'a>,
    down: Matrix<'a>,
    experts: Option<Experts<'a>>,
}

/// Threads for what comes after the last layer: the product with the vocabulary is the largest there is.
const LAST: usize = 16;
/// Tokens that go through a layer together in `logits`, and through the product with the vocabulary.
const BATCH: usize = 512;
const LAST_BATCH: usize = 16;

struct Layer<'a> {
    read: Read,
    write: Write,
    mixer: Mixer<'a>,
    ffn: Option<Ffn<'a>>,
}

/// What went into one part of a layer (the mixer, or the feed-forward part) and what came out.
#[derive(Default, Clone)]
pub struct PartIo {
    pub x: Vec<f32>,
    /// the input of the routed experts, where the part has them; taken before the mixer
    pub routed: Option<Vec<f32>>,
    pub out: Vec<f32>,
    /// the streams with `out` written to them
    pub sum: Vec<f32>,
    /// of a recurrent mixer
    pub gdp: Option<GdpIo>,
}

/// What a recurrent layer had in hand for one token. The pass goes on from `hist`, `state` and `inner` as they are here.
#[derive(Default, Clone)]
pub struct GdpIo {
    /// after the token
    pub hist: Vec<f32>,
    pub state: Vec<f32>,
    /// q, k and v after the convolution, q and k with unit length
    pub qkv: Vec<f32>,
    /// alpha, then beta
    pub rates: Vec<f32>,
    /// the input of the last product
    pub inner: Vec<f32>,
}

/// What one token left at one layer, for comparisons.
#[derive(Default, Clone)]
pub struct Seen {
    /// chosen experts, best first
    pub experts: Vec<u32>,
    /// how many tokens the attention read
    pub cells: usize,
}

/// The first `k` of `scores` by size; of equal ones the first.
fn best(scores: &[f64], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order.truncate(k);
    order
}

fn activation(x: f64) -> f64 {
    let y = (CAP * (x / CAP).tanh()).max(0.0);
    y * y
}

fn activated(mut all: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    all.iter_mut().flatten().for_each(|v| *v = activation(*v));
    all
}

fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn refs(v: &[Vec<f64>]) -> Vec<&[f64]> {
    v.iter().map(Vec::as_slice).collect()
}

impl<'a> Nano<'a> {
    fn layer(&self, il: usize) -> Result<Layer<'a>, String> {
        let s = &self.s;
        let n = s.n_embd;
        let name = |t: &str| format!("blk.{il}.{t}");
        let q8 = |t: &str, n_in, n_out| self.q8(&name(&format!("{t}.weight")), n_in, n_out);
        let f32s = |t: &str, len| self.f32s(&name(t), len);
        let mixer = if s.recurrent[il] {
            let (keys, values) = (s.heads * s.key, s.heads * s.value);
            let channels = keys + UPDATES * (keys + values);
            Mixer::Gdp(Gdp {
                q: q8("attn_q", n, keys)?,
                k: q8("attn_k", n, UPDATES * keys)?,
                v: q8("attn_v", n, UPDATES * values)?,
                gate: q8("attn_gate", n, values)?,
                alpha: q8("ssm_alpha", n, s.heads)?,
                beta: q8("ssm_beta", n, UPDATES * s.heads)?,
                out: q8("attn_output", values, n)?,
                conv: f32s("ssm_conv1d.weight", s.taps * channels)?,
                a: f32s("ssm_a.weight", s.heads)?,
                dt: f32s("ssm_dt.bias", s.heads)?,
                norm: f32s("ssm_norm.weight", values)?,
                hist: vec![0.0; (s.taps - 1) * channels],
                state: vec![0.0; s.heads * s.value * s.key],
            })
        } else {
            let d = s.head_dim;
            Mixer::Attn(Attn {
                q: q8("attn_q", n, s.n_head * d)?,
                k: q8("attn_k", n, d)?,
                v: q8("attn_v", n, d)?,
                out: q8("attn_output", s.n_head * d, n)?,
                idx_q: q8("indexer.attn_q_b", n, s.idx_heads * s.idx_dim)?,
                idx_k: q8("indexer.attn_k", n, s.idx_dim)?,
                idx_weight: f32s("indexer.proj.weight", n * s.idx_heads)?,
                idx_q_norm: [f32s("indexer.q_norm.weight", n)?, f32s("indexer.q_norm.bias", n)?],
                idx_k_norm: [f32s("indexer.k_norm.weight", s.idx_dim)?, f32s("indexer.k_norm.bias", s.idx_dim)?],
                keys: Vec::new(),
                values: Vec::new(),
                idx_keys: Vec::new(),
            })
        };
        let ff = s.ff[il].max(s.ff_exp[il]);
        let ffn = if ff == 0 {
            None
        } else {
            let one = if s.ff_exp[il] > 0 { "_shexp" } else { "" };
            Some(Ffn {
                read: self.read(&name("hc_ffn_read"), &name("ffn_norm"))?,
                write: self.write(&name("hc_ffn"))?,
                up: q8(&format!("ffn_up{one}"), n, ff)?,
                down: q8(&format!("ffn_down{one}"), ff, n)?,
                experts: if s.ff_exp[il] == 0 {
                    None
                } else {
                    Some(Experts {
                        read: self.read(&name("hc_moe_read"), &name("ffn_pre_exp_norm"))?,
                        router: f32s("ffn_gate_inp.weight", n * s.n_expert)?,
                        bias: f32s("exp_probs_b.bias", s.n_expert)?,
                        latent_down: q8("ffn_latent_down", n, s.latent)?,
                        latent_up: q8("ffn_latent_up", s.latent, n)?,
                        latent_norm: f32s("ffn_routed_norm.weight", s.latent)?,
                        up: self.stack(&name("ffn_up_exps.weight"), s.latent, ff)?,
                        down: self.stack(&name("ffn_down_exps.weight"), ff, s.latent)?,
                    })
                },
            })
        };
        Ok(Layer { read: self.read(&name("hc_attn_read"), &name("attn_norm"))?, write: self.write(&name("hc_attn"))?, mixer, ffn })
    }

    /// Runs the first `n_layers` layers for tokens from the start of a sequence, `batch` of them together; `step` takes a layer
    /// and the streams of such tokens on, and what it returns comes back as [layer][batch]. `last` gets the place of a token and
    /// the streams of it and up to `LAST_BATCH` - 1 after it, after the last of these layers, in any order and from several
    /// threads.
    fn run_layers<T: Send>(
        &self,
        tokens: &[u32],
        n_layers: usize,
        batch: usize,
        step: impl Fn(&mut Layer, &mut [Vec<f64>]) -> T + Sync,
        last: impl Fn(usize, &[Vec<f64>]) + Sync,
    ) -> Result<Vec<Vec<T>>, String> {
        let s = &self.s;
        let table = self.q8("token_embd.weight", s.n_embd, s.n_vocab)?;
        if tokens.iter().any(|t| *t as usize >= s.n_vocab) {
            return Err("a token id beyond the vocabulary".into());
        }
        let mut layers = (0..s.n_layer.min(n_layers)).map(|il| self.layer(il)).collect::<Result<Vec<_>, _>>()?;
        let (step, last) = (&step, &last);
        Ok(std::thread::scope(|scope| {
            // a thread per layer, each handing its streams to the next
            let (first, mut from) = std::sync::mpsc::sync_channel::<Vec<Vec<f64>>>(2);
            scope.spawn(move || {
                for part in tokens.chunks(batch) {
                    let streams = |t: &u32| {
                        let mut row = vec![0f32; s.n_embd];
                        table.dequant_row(*t as usize, &mut row);
                        row.iter().map(|v| *v as f64).collect::<Vec<_>>().repeat(s.hc)
                    };
                    // it fails only if a layer's thread has panicked, which the join below reports
                    let _ = first.send(part.iter().map(streams).collect());
                }
            });
            let mut running = Vec::new();
            for layer in &mut layers {
                let (send, next) = std::sync::mpsc::sync_channel(2);
                let input = std::mem::replace(&mut from, next);
                running.push(scope.spawn(move || {
                    let mut kept = Vec::new();
                    for mut streams in input {
                        kept.push(step(layer, &mut streams));
                        let _ = send.send(streams);
                    }
                    kept
                }));
            }
            // takes the streams after the last layer off the line
            let parts = from.into_iter().flat_map(|mut all| {
                let mut parts = Vec::new();
                while !all.is_empty() {
                    let rest = all.split_off(LAST_BATCH.min(all.len()));
                    parts.push(std::mem::replace(&mut all, rest));
                }
                parts
            });
            let places = parts.scan(0, |at, part| {
                *at += part.len();
                Some((*at - part.len(), part))
            });
            let line = std::sync::Mutex::new(places);
            std::thread::scope(|ends| {
                for _ in 0..LAST {
                    ends.spawn(|| loop {
                        // the lock is let go before the work
                        let next = line.lock().unwrap().next();
                        let Some((i, streams)) = next else { break };
                        last(i, &streams);
                    });
                }
            });
            running.into_iter().map(|r| r.join().expect("a layer of the exact pass")).collect()
        }))
    }

    /// The streams after each of the first `n_layers` layers for tokens from the start of a sequence, [layer][token], and
    /// what was chosen there.
    pub fn trace(&self, rounding: Rounding, tokens: &[u32], n_layers: usize) -> Result<Vec<Vec<(Vec<f64>, Seen)>>, String> {
        // with few layers their threads leave cores idle
        let math = Math { rounding, spread: n_layers < 8 };
        self.run_layers(
            tokens,
            n_layers,
            1,
            |layer, streams| {
                let seen = layer.step(&self.s, math, &mut streams[0], None);
                (streams[0].clone(), seen)
            },
            |_, _| (),
        )
    }

    /// Gives the logits of the tokens from `first` on to `keep`, in any order and from several threads. Many tokens go through
    /// each matrix together, which changes no bit and takes a fraction of the time of `trace` and `head`.
    pub fn logits(&self, rounding: Rounding, tokens: &[u32], first: usize, keep: impl Fn(usize, &[f64]) + Sync) -> Result<(), String> {
        let math = Math { rounding, spread: false };
        let (read, output) = (self.read("hc_head_read", "output_norm")?, self.q8("output.weight", self.s.n_embd, self.s.n_vocab)?);
        let step = |layer: &mut Layer, batch: &mut [Vec<f64>]| layer.many(&self.s, math, batch);
        self.run_layers(tokens, self.s.n_layer, BATCH, step, |at, batch| {
            let skip = first.saturating_sub(at).min(batch.len());
            let xs: Vec<Vec<f64>> = batch[skip..].iter().map(|streams| read.of(&self.s, streams)).collect();
            for (i, logits) in math.many(&output, &refs(&xs)).iter().enumerate() {
                keep(at + skip + i, logits);
            }
        })?;
        Ok(())
    }

    /// Every part of every layer for tokens from the start of a sequence, [part][token], the parts in the order they run.
    pub fn parts(&self, rounding: Rounding, tokens: &[u32]) -> Result<Vec<Vec<PartIo>>, String> {
        let math = Math { rounding, spread: false };
        let layers = self.run_layers(
            tokens,
            self.s.n_layer,
            1,
            |layer, streams| {
                let mut io = Vec::new();
                layer.step(&self.s, math, &mut streams[0], Some(&mut io));
                io
            },
            |_, _| (),
        )?;
        // [layer][token][part] to [part][token]
        let mut out = Vec::new();
        for layer in layers {
            let mut parts: Vec<Vec<PartIo>> = Vec::new();
            for token in layer {
                parts.resize_with(token.len(), Vec::new);
                parts.iter_mut().zip(token).for_each(|(p, io)| p.push(io));
            }
            out.extend(parts);
        }
        Ok(out)
    }

    /// The normed input of the output matrix and the logits, from the streams after the last layer.
    pub fn head(&self, rounding: Rounding, streams: &[&[f64]]) -> Result<Vec<(Vec<f64>, Vec<f64>)>, String> {
        let read = self.read("hc_head_read", "output_norm")?;
        let output = self.q8("output.weight", self.s.n_embd, self.s.n_vocab)?;
        let math = Math { rounding, spread: false };
        Ok(par_map(streams.len(), |i| {
            let x = read.of(&self.s, streams[i]);
            let logits = math.mv_q8(&output, &x);
            (x, logits)
        }))
    }
}

impl Read {
    pub fn of(&self, s: &Sizes, streams: &[f64]) -> Vec<f64> {
        let mut sum = vec![0f64; s.n_embd];
        for (stream, w) in streams.chunks_exact(s.n_embd).zip(&self.weights) {
            sum.iter_mut().zip(stream).for_each(|(a, v)| *a += v * *w as f64);
        }
        rms_norm(&mut sum, &self.norm, s.rms_eps);
        sum
    }
}

impl Write {
    fn to(&self, s: &Sizes, streams: &mut [f64], out: &[f64]) {
        for ((stream, keep), share) in streams.chunks_exact_mut(s.n_embd).zip(&self.keep).zip(&self.share) {
            stream.iter_mut().zip(out).for_each(|(v, o)| *v = *v * *keep as f64 + o * *share as f64);
        }
    }
}

impl Layer<'_> {
    /// `io`: gets the values between the parts, and the pass goes on from those as f32, so that the card can be given
    /// exactly the same.
    fn step(&mut self, s: &Sizes, math: Math, streams: &mut [f64], mut io: Option<&mut Vec<PartIo>>) -> Seen {
        let mut seen = Seen::default();
        // the experts' input is taken before the mixer writes
        let mut routed = self.ffn.as_ref().and_then(|f| f.experts.as_ref()).map(|e| e.read.of(s, streams));
        let mut x = self.read.of(s, streams);
        let mut part = PartIo::default();
        if io.is_some() {
            part.x = round_f32(&mut x);
        }
        let mut out = match &mut self.mixer {
            Mixer::Gdp(w) => {
                part.gdp = io.is_some().then(GdpIo::default);
                w.step(s, math, &x, part.gdp.as_mut())
            }
            Mixer::Attn(w) => w.step(s, math, &x, &mut seen, io.is_some()),
        };
        if io.is_some() {
            part.out = round_f32(&mut out);
        }
        self.write.to(s, streams, &out);
        if let Some(io) = &mut io {
            part.sum = round_f32(streams);
            io.push(std::mem::take(&mut part));
        }
        if let Some(f) = &self.ffn {
            let mut x = f.read.of(s, streams);
            if io.is_some() {
                part.x = round_f32(&mut x);
                part.routed = routed.as_mut().map(|r| round_f32(r));
            }
            let mut out = f.run(s, math, &x, routed.as_deref(), &mut seen);
            if io.is_some() {
                part.out = round_f32(&mut out);
            }
            f.write.to(s, streams, &out);
            if let Some(io) = &mut io {
                part.sum = round_f32(streams);
                io.push(part);
            }
        }
        seen
    }

    /// `step` for tokens that follow each other, with the same bits.
    fn many(&mut self, s: &Sizes, math: Math, batch: &mut [Vec<f64>]) {
        let experts = self.ffn.as_ref().and_then(|f| f.experts.as_ref());
        let routed: Vec<Vec<f64>> = experts.iter().flat_map(|e| batch.iter().map(|b| e.read.of(s, b))).collect();
        let xs: Vec<Vec<f64>> = batch.iter().map(|b| self.read.of(s, b)).collect();
        let outs = match &mut self.mixer {
            Mixer::Gdp(w) => w.many(s, math, &xs),
            Mixer::Attn(w) => w.many(s, math, &xs),
        };
        batch.iter_mut().zip(&outs).for_each(|(b, o)| self.write.to(s, b, o));
        if let Some(f) = &self.ffn {
            let xs: Vec<Vec<f64>> = batch.iter().map(|b| f.read.of(s, b)).collect();
            let outs = f.many(s, math, &xs, &routed);
            batch.iter_mut().zip(&outs).for_each(|(b, o)| f.write.to(s, b, o));
        }
    }
}

/// The draft block: one attention layer with experts on a single stream. It reads a token and the trunk's normed output at the
/// token before it, and guesses the token after. For further guesses its own normed output takes the trunk's place.
pub struct Drafter<'a> {
    m: &'a Nano<'a>,
    math: Math,
    table: Matrix<'a>,
    /// of the token's row, and of the output before it
    norms: [Vec<f32>; 2],
    join: Matrix<'a>,
    layer: Layer<'a>,
    norm: Vec<f32>,
    output: Matrix<'a>,
}

/// One guess: the input of the output matrix, which the next guess reads, the logits, and the experts chosen.
pub struct Draft {
    pub out: Vec<f64>,
    pub logits: Vec<f64>,
    pub experts: Vec<u32>,
}

impl<'a> Drafter<'a> {
    /// `m`: the draft block's own file.
    pub fn new(m: &'a Nano<'a>, rounding: Rounding) -> Result<Drafter<'a>, String> {
        let (s, il) = (&m.s, m.s.n_layer - 1);
        if !m.is_draft || s.recurrent[il] {
            return Err("not a file with a draft block this pass knows".into());
        }
        let n = s.n_embd;
        let norm = |t: &str| m.f32s(&format!("blk.{il}.nextn.{t}.weight"), n);
        Ok(Drafter {
            m,
            math: Math { rounding, spread: false },
            table: m.q8("token_embd.weight", n, s.n_vocab)?,
            norms: [norm("enorm")?, norm("hnorm")?],
            join: m.q8(&format!("blk.{il}.nextn.eh_proj.weight"), 2 * n, n)?,
            layer: m.layer(il)?,
            norm: norm("shared_head_norm")?,
            output: m.q8("output.weight", n, s.n_vocab)?,
        })
    }

    /// Tokens whose rows the attention holds.
    pub fn len(&self) -> usize {
        match &self.layer.mixer {
            Mixer::Attn(w) => w.keys.len() / self.m.s.head_dim,
            Mixer::Gdp(_) => 0,
        }
    }

    fn joined(&self, token: u32, before: &[f64]) -> Vec<f64> {
        let (n, eps) = (self.m.s.n_embd, self.m.s.rms_eps);
        let mut row = vec![0f32; n];
        self.table.dequant_row(token as usize, &mut row);
        let mut x: Vec<f64> = row.iter().map(|v| *v as f64).collect();
        x.extend(before);
        x.chunks_exact_mut(n).zip(&self.norms).for_each(|(v, gain)| rms_norm(v, gain, eps));
        self.math.mv_q8(&self.join, &x)
    }

    /// Takes a token without guessing: it only leaves its rows in the attention.
    pub fn see(&mut self, token: u32, before: &[f64]) {
        let x = self.layer.read.of(&self.m.s, &self.joined(token, before));
        if let Mixer::Attn(w) = &mut self.layer.mixer {
            w.keep(&self.m.s, self.math, &x);
        }
    }

    pub fn draft(&mut self, token: u32, before: &[f64]) -> Draft {
        let mut x = self.joined(token, before);
        let seen = self.layer.step(&self.m.s, self.math, &mut x, None);
        rms_norm(&mut x, &self.norm, self.m.s.rms_eps);
        Draft { logits: self.math.mv_q8(&self.output, &x), out: x, experts: seen.experts }
    }

    /// Forgets the tokens after the first `n`.
    pub fn truncate(&mut self, n: usize) {
        if let Mixer::Attn(w) = &mut self.layer.mixer {
            w.keys.truncate(n * self.m.s.head_dim);
            w.values.truncate(n * self.m.s.head_dim);
            w.idx_keys.truncate(n * self.m.s.idx_dim);
        }
    }
}

/// What a feed-forward part with experts had in hand for one token.
pub struct FfnIo {
    /// the experts chosen, the most probable first, and their weights
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
    pub out: Vec<f32>,
}

impl Nano<'_> {
    /// The feed-forward part of layer `il` alone for one token, from its input and that of the routed experts.
    pub fn ffn(&self, il: usize, rounding: Rounding, x: &[f32], routed: Option<&[f32]>) -> Result<FfnIo, String> {
        let math = Math { rounding, spread: false };
        let f = self.layer(il)?.ffn.ok_or_else(|| format!("layer {il} has no feed-forward part"))?;
        let wide = |v: &[f32]| v.iter().map(|v| *v as f64).collect::<Vec<f64>>();
        let routed = routed.map(wide);
        let mut seen = Seen::default();
        let out = to_f32(&f.run(&self.s, math, &wide(x), routed.as_deref(), &mut seen));
        let weights = match (&f.experts, &routed) {
            (Some(e), Some(r)) => to_f32(&e.choose(&self.s, math, r).1),
            _ => Vec::new(),
        };
        Ok(FfnIo { experts: seen.experts, weights, out })
    }
}

impl Ffn<'_> {
    fn run(&self, s: &Sizes, math: Math, x: &[f64], routed: Option<&[f64]>, seen: &mut Seen) -> Vec<f64> {
        let hidden: Vec<f64> = math.mv_q8(&self.up, x).into_iter().map(activation).collect();
        let mut out = math.mv_q8(&self.down, &hidden);
        if let (Some(e), Some(routed)) = (&self.experts, routed) {
            let more = e.run(s, math, routed, self.up.n_out, seen);
            out.iter_mut().zip(more).for_each(|(o, m)| *o += m);
        }
        out
    }

    fn many(&self, s: &Sizes, math: Math, xs: &[Vec<f64>], routed: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let hidden = activated(math.many(&self.up, &refs(xs)));
        let mut outs = math.many(&self.down, &refs(&hidden));
        if let Some(e) = &self.experts {
            for (out, more) in outs.iter_mut().zip(e.many(s, math, routed, self.up.n_out)) {
                out.iter_mut().zip(more).for_each(|(o, m)| *o += m);
            }
        }
        outs
    }
}

impl Experts<'_> {
    /// The experts for `x`, and the weight of each.
    fn choose(&self, s: &Sizes, math: Math, x: &[f64]) -> (Vec<usize>, Vec<f64>) {
        let scores: Vec<f64> = math.mv_f(&self.router, x, false).into_iter().map(sigmoid).collect();
        let with_bias: Vec<f64> = scores.iter().zip(&self.bias).map(|(p, b)| p + *b as f64).collect();
        let chosen = best(&with_bias, s.n_expert_used);
        let sum: f64 = chosen.iter().map(|e| scores[*e]).sum();
        let weights = chosen.iter().map(|e| scores[*e] / sum * s.expert_scale).collect();
        (chosen, weights)
    }

    fn run(&self, s: &Sizes, math: Math, x: &[f64], ff: usize, seen: &mut Seen) -> Vec<f64> {
        let (chosen, weights) = self.choose(s, math, x);
        let small = math.mv_q8(&self.latent_down, x);
        let mut out = vec![0f64; s.latent];
        for (&e, weight) in chosen.iter().zip(&weights) {
            let (up, down) = self.expert(s, e, ff);
            let hidden: Vec<f64> = math.mv_mx(&up, &small).into_iter().map(activation).collect();
            out.iter_mut().zip(math.mv_mx(&down, &hidden)).for_each(|(o, v)| *o += v * weight);
        }
        rms_norm(&mut out, &self.latent_norm, s.rms_eps);
        seen.experts = chosen.iter().map(|e| *e as u32).collect();
        math.mv_q8(&self.latent_up, &out)
    }

    fn expert(&self, s: &Sizes, e: usize, ff: usize) -> (Matrix<'_>, Matrix<'_>) {
        (Matrix::of_stack(self.up, Format::Mxfp4, e, s.latent, ff), Matrix::of_stack(self.down, Format::Mxfp4, e, ff, s.latent))
    }

    /// Expert by expert, each for all tokens that chose it.
    fn many(&self, s: &Sizes, math: Math, xs: &[Vec<f64>], ff: usize) -> Vec<Vec<f64>> {
        let picks: Vec<_> = xs.iter().map(|x| self.choose(s, math, x)).collect();
        let small = math.many(&self.latent_down, &refs(xs));
        // per expert the tokens that chose it, and as which of theirs
        let mut users = vec![Vec::new(); s.n_expert];
        for (t, (chosen, _)) in picks.iter().enumerate() {
            chosen.iter().enumerate().for_each(|(nth, e)| users[*e].push((t, nth)));
        }
        let mut made: Vec<Vec<Vec<f64>>> = picks.iter().map(|p| vec![Vec::new(); p.0.len()]).collect();
        for (e, users) in users.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            let (up, down) = self.expert(s, e, ff);
            let hidden = activated(math.many(&up, &users.iter().map(|(t, _)| small[*t].as_slice()).collect::<Vec<_>>()));
            for ((t, nth), out) in users.iter().zip(math.many(&down, &refs(&hidden))) {
                made[*t][*nth] = out;
            }
        }
        // added in the order of each token's own choice, as in `run`
        let sum = |(made, (_, weights)): (&Vec<Vec<f64>>, &(Vec<usize>, Vec<f64>))| {
            let mut out = vec![0f64; s.latent];
            for (m, weight) in made.iter().zip(weights) {
                out.iter_mut().zip(m).for_each(|(o, v)| *o += v * weight);
            }
            rms_norm(&mut out, &self.latent_norm, s.rms_eps);
            out
        };
        math.many(&self.latent_up, &refs(&made.iter().zip(&picks).map(sum).collect::<Vec<_>>()))
    }
}

/// One token's step of a recurrent layer's state, [head][value][key]: decay, `UPDATES` updates, then the read with q.
/// `rates` is alpha of each head, then beta by update and head.
pub fn gdp_state(s: &Sizes, a: &[f32], dt: &[f32], qkv: &[f64], rates: &[f64], state: &mut [f64]) -> Vec<f64> {
    let (heads, dk, dv) = (s.heads, s.key, s.value);
    let (q, kv) = qkv.split_at(heads * dk);
    let (k, v) = kv.split_at(UPDATES * heads * dk);
    let (alpha, beta) = rates.split_at(heads);
    let mut out = vec![0f64; heads * dv];
    for h in 0..heads {
        let state = &mut state[h * dv * dk..(h + 1) * dv * dk];
        let decay = (softplus(alpha[h] + dt[h] as f64) * a[h] as f64).exp();
        state.iter_mut().for_each(|e| *e *= decay);
        for u in 0..UPDATES {
            let at = u * heads + h;
            let (key, rate) = (&k[at * dk..(at + 1) * dk], sigmoid(beta[at]));
            for (row, want) in state.chunks_exact_mut(dk).zip(&v[at * dv..(at + 1) * dv]) {
                let delta = (want - dot(row, key)) * rate;
                row.iter_mut().zip(key).for_each(|(e, k)| *e += k * delta);
            }
        }
        for (out, row) in out[h * dv..].iter_mut().zip(state.chunks_exact(dk)) {
            *out = dot(row, &q[h * dk..(h + 1) * dk]) / (dk as f64).sqrt();
        }
    }
    out
}

impl Gdp<'_> {
    fn step(&mut self, s: &Sizes, math: Math, x: &[f64], io: Option<&mut GdpIo>) -> Vec<f64> {
        let products = [&self.q, &self.k, &self.v, &self.alpha, &self.beta, &self.gate].map(|w| math.mv_q8(w, x));
        let inner = self.inner(s, products.each_ref().map(Vec::as_slice), io);
        math.mv_q8(&self.out, &inner)
    }

    fn many(&mut self, s: &Sizes, math: Math, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let products = [&self.q, &self.k, &self.v, &self.alpha, &self.beta, &self.gate].map(|w| math.many(w, &refs(xs)));
        let inner: Vec<Vec<f64>> = (0..xs.len()).map(|t| self.inner(s, products.each_ref().map(|p| p[t].as_slice()), None)).collect();
        math.many(&self.out, &refs(&inner))
    }

    /// The input of the last product, from the products of a token's input with q, k, v, alpha, beta and the gate.
    fn inner(&mut self, s: &Sizes, [q, k, v, alpha, beta, gate]: [&[f64]; 6], io: Option<&mut GdpIo>) -> Vec<f64> {
        let (heads, dk, dv, past) = (s.heads, s.key, s.value, s.taps - 1);
        let mut qkv = [q, k, v].concat();
        for ((v, hist), taps) in qkv.iter_mut().zip(self.hist.chunks_exact_mut(past)).zip(self.conv.chunks_exact(s.taps)) {
            let sum = hist.iter().zip(taps).map(|(h, t)| h * *t as f64).sum::<f64>() + *v * taps[past] as f64;
            hist.rotate_left(1);
            hist[past - 1] = *v;
            *v = sum * sigmoid(sum);
        }
        for head in qkv[..(1 + UPDATES) * heads * dk].chunks_exact_mut(dk) {
            let scale = 1.0 / (dot(head, head) + QK_EPS).sqrt();
            head.iter_mut().for_each(|e| *e *= scale);
        }
        let rates = [alpha, beta].concat();
        let mut out = gdp_state(s, &self.a, &self.dt, &qkv, &rates, &mut self.state);
        out.iter_mut().zip(gate).for_each(|(o, z)| *o = *o * z * sigmoid(*z));
        let mut inner = stream_norm(&out, &self.norm, dv, s.rms_eps);
        if let Some(io) = io {
            *io = GdpIo {
                hist: round_f32(&mut self.hist),
                state: round_f32(&mut self.state),
                qkv: to_f32(&qkv),
                rates: to_f32(&rates),
                inner: round_f32(&mut inner),
            };
        }
        inner
    }
}

/// What attention had in hand for one token.
#[derive(Default, Clone)]
pub struct AttnIo {
    /// the rows it left for later tokens: key, value, the indexer's key
    pub rows: [Vec<f32>; 3],
    /// the tokens it read, ascending
    pub cells: Vec<u32>,
    /// the input of the last product; the pass goes on from it as it is here
    pub inner: Vec<f32>,
    pub out: Vec<f32>,
}

impl Attn<'_> {
    /// Leaves a token's rows for itself and those after it.
    fn keep(&mut self, s: &Sizes, math: Math, x: &[f64]) {
        self.keep_rows(s, math, [&self.k, &self.v, &self.idx_k].map(|w| math.mv_q8(w, x)));
    }

    fn keep_rows(&mut self, s: &Sizes, math: Math, [key, value, mut idx_key]: [Vec<f64>; 3]) {
        let kept = |v: Vec<f64>| v.into_iter().map(|x| math.kept(x));
        self.keys.extend(kept(key));
        self.values.extend(kept(value));
        layer_norm(&mut idx_key, &self.idx_k_norm, s.ln_eps);
        self.idx_keys.extend(kept(idx_key));
    }

    fn idx_normed(&self, s: &Sizes, x: &[f64]) -> Vec<f64> {
        let mut normed = x.to_vec();
        layer_norm(&mut normed, &self.idx_q_norm, s.ln_eps);
        normed
    }

    /// The tokens that the newest one reads, best first where the indexer chooses.
    fn cells(&self, s: &Sizes, math: Math, x: &[f64], top_k: usize) -> Vec<usize> {
        let n = self.keys.len() / s.head_dim;
        if n <= top_k {
            return (0..n).collect();
        }
        self.chosen(s, math, x, &math.mv_q8(&self.idx_q, &self.idx_normed(s, x)), top_k)
    }

    /// `q`: the product of the normed `x` with the indexer's matrix.
    fn chosen(&self, s: &Sizes, math: Math, x: &[f64], q: &[f64], top_k: usize) -> Vec<usize> {
        let di = s.idx_dim;
        let weights = math.mv_f(&self.idx_weight, x, false);
        // the common factor 1 / sqrt(di * heads) does not change the choice
        let score = |key: &[f64]| q.chunks_exact(di).zip(&weights).map(|(q, w)| dot(q, key).max(0.0) * w).sum::<f64>();
        best(&self.idx_keys.chunks_exact(di).map(score).collect::<Vec<_>>(), top_k)
    }

    /// The input of the last product; `q`: the queries of all heads.
    fn read(&self, s: &Sizes, q: &[f64], cells: &[usize]) -> Vec<f64> {
        let d = s.head_dim;
        let mut read = vec![0f64; s.n_head * d];
        for (q, acc) in q.chunks_exact(d).zip(read.chunks_exact_mut(d)) {
            let scores: Vec<f64> = cells.iter().map(|c| dot(&self.keys[c * d..(c + 1) * d], q) / (d as f64).sqrt()).collect();
            let max = scores.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
            let mut sum = 0f64;
            for (c, score) in cells.iter().zip(&scores) {
                let p = (score - max).exp();
                sum += p;
                acc.iter_mut().zip(&self.values[c * d..(c + 1) * d]).for_each(|(a, v)| *a += p * v);
            }
            acc.iter_mut().for_each(|a| *a /= sum);
        }
        read
    }

    /// `handed`: the last product takes its input as f32, as `attention` hands it out.
    fn step(&mut self, s: &Sizes, math: Math, x: &[f64], seen: &mut Seen, handed: bool) -> Vec<f64> {
        self.keep(s, math, x);
        let cells = self.cells(s, math, x, s.idx_top_k);
        seen.cells = cells.len();
        let mut inner = self.read(s, &math.mv_q8(&self.q, x), &cells);
        if handed {
            round_f32(&mut inner);
        }
        math.mv_q8(&self.out, &inner)
    }

    /// `step` for tokens that follow each other: each reads only rows up to its own.
    fn many(&mut self, s: &Sizes, math: Math, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let held = self.keys.len() / s.head_dim;
        let [keys, values, idx_keys, q] = [&self.k, &self.v, &self.idx_k, &self.q].map(|w| math.many(w, &refs(xs)));
        // the choice needs the indexer's queries only once there is more than it takes
        let normed: Vec<Vec<f64>> = xs.iter().filter(|_| held + xs.len() > s.idx_top_k).map(|x| self.idx_normed(s, x)).collect();
        let idx_q = math.many(&self.idx_q, &refs(&normed));
        let mut inner = Vec::with_capacity(xs.len());
        for (t, rows) in keys.into_iter().zip(values).zip(idx_keys).map(|((k, v), i)| [k, v, i]).enumerate() {
            self.keep_rows(s, math, rows);
            let n = held + t + 1;
            let cells = if n <= s.idx_top_k { (0..n).collect() } else { self.chosen(s, math, &xs[t], &idx_q[t], s.idx_top_k) };
            inner.push(self.read(s, &q[t], &cells));
        }
        math.many(&self.out, &refs(&inner))
    }
}

impl Nano<'_> {
    /// Attention layer `il` alone on the inputs `xs`, one token each from the start of a sequence, reading at most `top_k`
    /// of them. Those before `first` only leave their rows.
    pub fn attention(&self, il: usize, rounding: Rounding, xs: &[&[f32]], top_k: usize, first: usize) -> Result<Vec<AttnIo>, String> {
        let s = &self.s;
        let math = Math { rounding, spread: false };
        let Mixer::Attn(mut w) = self.layer(il)?.mixer else { return Err(format!("layer {il} is not attention")) };
        let mut all = Vec::with_capacity(xs.len());
        for (t, x) in xs.iter().enumerate() {
            let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
            w.keep(s, math, &x);
            let rows = [(&w.keys, s.head_dim), (&w.values, s.head_dim), (&w.idx_keys, s.idx_dim)].map(|(v, n)| to_f32(&v[v.len() - n..]));
            let mut io = AttnIo { rows, ..AttnIo::default() };
            if t >= first {
                let mut cells = w.cells(s, math, &x, top_k);
                cells.sort_unstable();
                let mut inner = w.read(s, &math.mv_q8(&w.q, &x), &cells);
                io.inner = round_f32(&mut inner);
                io.out = to_f32(&math.mv_q8(&w.out, &inner));
                io.cells = cells.iter().map(|c| *c as u32).collect();
            }
            all.push(io);
        }
        Ok(all)
    }
}

/// `nano-exact <model> <token ids> <out>`: writes the streams after every layer (<out>.layers, f64, [token][layer]), the
/// head's input (<out>.head) and the logits (<out>.logits), and prints the most likely next tokens.
pub fn run(model: &str, ids: &str, out: &str, rounding: Rounding, n_layers: Option<usize>, top_k: Option<usize>) -> Result<(), String> {
    let g = Gguf::open(std::path::Path::new(model))?;
    let mut m = Nano::new(&g)?;
    // fewer than the model reads, to test the choice on a short text
    m.s.idx_top_k = top_k.unwrap_or(m.s.idx_top_k);
    let text = std::fs::read_to_string(ids).map_err(|e| format!("{ids}: {e}"))?;
    let numbers = text.split(|c: char| !c.is_ascii_digit()).filter(|w| !w.is_empty());
    let tokens = numbers.map(|w| w.parse::<u32>().map_err(|e| format!("{ids}: {w}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    if tokens.is_empty() {
        return Err(format!("{ids}: no token ids"));
    }
    let start = std::time::Instant::now();
    let layers = m.trace(rounding, &tokens, n_layers.unwrap_or(m.s.n_layer))?;
    let last = layers.last().ok_or("no layers")?;
    let whole = layers.len() == m.s.n_layer;
    let last = if whole { last.as_slice() } else { &[] };
    let head = m.head(rounding, &last.iter().map(|(v, _)| v.as_slice()).collect::<Vec<_>>())?;
    println!("{} tokens in {:.1} s", tokens.len(), start.elapsed().as_secs_f64());

    let save = |name: &str, values: &mut dyn Iterator<Item = &Vec<f64>>| {
        let bytes: Vec<u8> = values.flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{out}.{name}"), bytes).map_err(|e| format!("{out}.{name}: {e}"))
    };
    save("layers", &mut (0..tokens.len()).flat_map(|t| layers.iter().map(move |l| &l[t].0)))?;
    save("head", &mut head.iter().map(|h| &h.0))?;
    save("logits", &mut head.iter().map(|h| &h.1))?;
    let choices: String =
        layers.iter().enumerate().flat_map(|(il, l)| l.iter().enumerate().map(move |(t, (_, s))| format!("{il} {t} {} {:?}\n", s.cells, s.experts))).collect();
    std::fs::write(format!("{out}.choices"), choices).map_err(|e| format!("{out}.choices: {e}"))?;
    for (t, (_, logits)) in head.iter().enumerate() {
        println!("after {t} ({}): {:?}", tokens[t], best(logits, 5));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_is_capped_and_zero_below_zero() {
        assert_eq!(activation(-3.0), 0.0);
        assert!((activation(0.01) - 1e-4).abs() < 1e-9);
        assert!(activation(1e6) == CAP * CAP);
    }

    #[test]
    fn softplus_holds_at_both_ends() {
        assert!((softplus(0.0) - 2f64.ln()).abs() < 1e-15);
        assert_eq!(softplus(800.0), 800.0);
        assert!(softplus(-40.0) > 0.0);
    }

    #[test]
    fn best_takes_the_first_of_equal_ones() {
        assert_eq!(best(&[1.0, 3.0, 3.0, 2.0], 3), [1, 2, 3]);
    }
}
