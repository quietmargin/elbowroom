//! Mistral 5 Nano (`nemochonk`): its sizes, its weights as views of the GGUF, and its forward pass in f64 on
//! the host. The pass is the description the kernels are to be built from and checked against, as qwen4/exact.rs is for Qwen4.
//! `Rounding::None` leaves out what llama.cpp rounds on the way; `Rounding::Llama` rounds the input of a quantized
//! product and the kept keys and values as llama.cpp's processor code does.

use crate::gguf::{Gguf, Value};
use crate::quant::{Format, Matrix};
use crate::qwen4::exact::{dot, layer_norm, par_map, rms_norm, sigmoid, stream_norm, Math, Rounding};

const ARCH: &str = "nemochonk";
/// Updates of the recurrent state per token.
const UPDATES: usize = 3;
/// The activation is max(0, CAP * tanh(x / CAP))^2.
const CAP: f64 = 16.0;
/// The 1e-6 in the norms of the recurrent layers' queries and keys. It is not in the file.
const QK_EPS: f64 = 1e-6;

pub struct Sizes {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    /// residual streams
    pub hc: usize,
    rms_eps: f64,
    /// of the indexer's layer norms
    ln_eps: f64,
    /// per layer: true for a recurrent one, false for attention
    pub recurrent: Vec<bool>,
    /// per layer: width of the plain feed-forward part, 0 where there is none
    ff: Vec<usize>,
    /// per layer: width of an expert, 0 where there are none
    ff_exp: Vec<usize>,
    n_expert: usize,
    n_expert_used: usize,
    expert_scale: f64,
    /// width of the experts' input and output
    latent: usize,
    n_head: usize,
    head_dim: usize,
    idx_heads: usize,
    idx_dim: usize,
    pub idx_top_k: usize,
    /// recurrent layers: heads, width of a key and of a value, taps of the convolution
    heads: usize,
    key: usize,
    value: usize,
    taps: usize,
}

/// How a part of a layer writes to the streams: what each stream keeps of itself, and its share of the output.
struct Write {
    keep: Vec<f32>,
    share: Vec<f32>,
}

/// How a part of a layer reads the streams: a weight for each, then an RMS norm.
struct Read {
    weights: Vec<f32>,
    norm: Vec<f32>,
}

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

struct Layer<'a> {
    read: Read,
    write: Write,
    mixer: Mixer<'a>,
    ffn: Option<Ffn<'a>>,
}

/// What one token left at one layer, for comparisons.
#[derive(Default, Clone)]
pub struct Seen {
    /// chosen experts, best first
    pub experts: Vec<u32>,
    /// how many tokens the attention read
    pub cells: usize,
}

pub struct Nano<'a> {
    g: &'a Gguf,
    pub s: Sizes,
}

/// Sizes without the ones at the end: this file names four for every tensor.
fn trimmed(dims: &[u64]) -> &[u64] {
    &dims[..dims.iter().rposition(|d| *d != 1).map_or(0, |i| i + 1)]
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

fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

impl<'a> Nano<'a> {
    pub fn new(g: &'a Gguf) -> Result<Nano<'a>, String> {
        let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("");
        if arch != ARCH {
            return Err(format!("expected architecture {ARCH}, found {arch:?}"));
        }
        let value = |key: &str| g.meta.get(&format!("{ARCH}.{key}")).ok_or(format!("missing {ARCH}.{key}"));
        let int = |key: &str| value(key)?.as_u64().map(|v| v as usize).ok_or(format!("{ARCH}.{key}: not a count"));
        let float = |key: &str| match value(key)? {
            Value::F64(v) => Ok(*v),
            _ => Err(format!("{ARCH}.{key}: not a number")),
        };
        let per_layer = |key: &str| match value(key)? {
            Value::Ints(v) => Ok(v.iter().map(|x| *x as usize).collect::<Vec<_>>()),
            _ => Err(format!("{ARCH}.{key}: not a list")),
        };
        let n_layer = int("block_count")?;
        let heads = int("ssm.group_count")?;
        let s = Sizes {
            n_layer,
            n_embd: int("embedding_length")?,
            n_vocab: int("vocab_size")?,
            hc: int("hyper_connection.count")?,
            rms_eps: float("attention.layer_norm_rms_epsilon")?,
            ln_eps: float("attention.layer_norm_epsilon")?,
            recurrent: per_layer("attention.head_count_kv")?.iter().map(|n| *n == 0).collect(),
            ff: per_layer("feed_forward_length")?,
            ff_exp: per_layer("expert_feed_forward_length")?,
            n_expert: int("expert_count")?,
            n_expert_used: int("expert_used_count")?,
            expert_scale: float("expert_weights_scale")?,
            latent: int("moe_latent_size")?,
            n_head: int("attention.head_count")?,
            head_dim: int("attention.key_length")?,
            idx_heads: int("attention.indexer.head_count")?,
            idx_dim: int("attention.indexer.key_length")?,
            idx_top_k: int("attention.indexer.top_k")?,
            heads,
            key: int("ssm.state_size")?,
            value: int("ssm.inner_size")? / heads.max(1),
            taps: int("ssm.conv_kernel")?,
        };
        if [s.recurrent.len(), s.ff.len(), s.ff_exp.len()] != [n_layer; 3] {
            return Err("a list per layer has another length than the layers".into());
        }
        // what this pass takes for granted
        let text = |key: &str| value(key).ok().and_then(Value::as_str);
        if text("router_bias_space") != Some("score") || int("expert_gating_func")? != 2 || value("expert_weights_norm")?.as_bool() != Some(true) {
            return Err("another way of choosing experts than this pass knows".into());
        }
        if value("ssm.decay_min").is_ok()
            || int("ssm.time_step_rank")? != heads
            || int("expert_shared_count")? != 1
            || int("attention.value_length")? != s.head_dim
        {
            return Err("sizes this pass does not know".into());
        }
        Ok(Nano { g, s })
    }

    fn f32s(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "F32" || t.dims.iter().product::<u64>() != n as u64 {
            return Err(format!("{name}: expected F32 with {n} values, found {} {:?}", t.type_name(), t.dims));
        }
        Ok(self.g.data(t).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    fn q8(&self, name: &str, n_in: usize, n_out: usize) -> Result<Matrix<'a>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "Q8_0" || trimmed(&t.dims) != [n_in as u64, n_out as u64] {
            return Err(format!("{name}: expected Q8_0 [{n_in}, {n_out}], found {} {:?}", t.type_name(), t.dims));
        }
        Ok(Matrix { data: self.g.data(t), fmt: Format::Q8_0, n_in, n_out })
    }

    fn stack(&self, name: &str, n_in: usize, n_out: usize) -> Result<&'a [u8], String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "MXFP4" || trimmed(&t.dims) != [n_in as u64, n_out as u64, self.s.n_expert as u64] {
            return Err(format!("{name}: expected MXFP4 [{n_in}, {n_out}, {}], found {} {:?}", self.s.n_expert, t.type_name(), t.dims));
        }
        Ok(self.g.data(t))
    }

    fn write(&self, prefix: &str) -> Result<Write, String> {
        let hc = self.s.hc;
        let mix = self.f32s(&format!("{prefix}_mix.weight"), hc * hc)?;
        if mix.iter().enumerate().any(|(i, v)| i % (hc + 1) != 0 && *v != 0.0) {
            return Err(format!("{prefix}_mix.weight: a stream takes from another"));
        }
        Ok(Write { keep: (0..hc).map(|i| mix[i * (hc + 1)]).collect(), share: self.f32s(&format!("{prefix}_write.weight"), hc)? })
    }

    fn read(&self, weights: &str, norm: &str) -> Result<Read, String> {
        Ok(Read { weights: self.f32s(&format!("{weights}.weight"), self.s.hc)?, norm: self.f32s(&format!("{norm}.weight"), self.s.n_embd)? })
    }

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

    /// The streams after each of the first `n_layers` layers for tokens from the start of a sequence, [layer][token], and
    /// what was chosen there.
    pub fn trace(&self, rounding: Rounding, tokens: &[u32], n_layers: usize) -> Result<Vec<Vec<(Vec<f64>, Seen)>>, String> {
        let s = &self.s;
        // with few layers their threads leave cores idle
        let math = Math { rounding, spread: n_layers < 8 };
        let table = self.q8("token_embd.weight", s.n_embd, s.n_vocab)?;
        if tokens.iter().any(|t| *t as usize >= s.n_vocab) {
            return Err("a token id beyond the vocabulary".into());
        }
        let mut layers = (0..s.n_layer.min(n_layers)).map(|il| self.layer(il)).collect::<Result<Vec<_>, _>>()?;
        Ok(std::thread::scope(|scope| {
            // a thread per layer, each handing its streams to the next
            let (first, mut from) = std::sync::mpsc::sync_channel::<Vec<f64>>(2);
            scope.spawn(move || {
                for t in tokens {
                    let mut row = vec![0f32; s.n_embd];
                    table.dequant_row(*t as usize, &mut row);
                    // it fails only if a layer's thread has panicked, which the join below reports
                    let _ = first.send(row.iter().map(|v| *v as f64).collect::<Vec<_>>().repeat(s.hc));
                }
            });
            let mut running = Vec::new();
            for layer in &mut layers {
                let (send, next) = std::sync::mpsc::sync_channel(2);
                let input = std::mem::replace(&mut from, next);
                running.push(scope.spawn(move || {
                    let mut kept = Vec::new();
                    for mut streams in input {
                        let seen = layer.step(s, math, &mut streams);
                        kept.push((streams.clone(), seen));
                        let _ = send.send(streams);
                    }
                    kept
                }));
            }
            // takes the streams after the last layer off the line, so that it never fills
            from.into_iter().for_each(drop);
            running.into_iter().map(|r| r.join().expect("a layer of the exact pass")).collect()
        }))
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
    fn of(&self, s: &Sizes, streams: &[f64]) -> Vec<f64> {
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
    fn step(&mut self, s: &Sizes, math: Math, streams: &mut [f64]) -> Seen {
        let mut seen = Seen::default();
        // the experts' input is taken before the mixer writes
        let routed = self.ffn.as_ref().and_then(|f| f.experts.as_ref()).map(|e| e.read.of(s, streams));
        let x = self.read.of(s, streams);
        let out = match &mut self.mixer {
            Mixer::Gdp(w) => w.step(s, math, &x),
            Mixer::Attn(w) => w.step(s, math, &x, &mut seen),
        };
        self.write.to(s, streams, &out);
        if let Some(f) = &self.ffn {
            let x = f.read.of(s, streams);
            let hidden: Vec<f64> = math.mv_q8(&f.up, &x).into_iter().map(activation).collect();
            let mut out = math.mv_q8(&f.down, &hidden);
            if let (Some(e), Some(routed)) = (&f.experts, routed) {
                let more = e.run(s, math, &routed, f.up.n_out, &mut seen);
                out.iter_mut().zip(more).for_each(|(o, m)| *o += m);
            }
            f.write.to(s, streams, &out);
        }
        seen
    }
}

impl Experts<'_> {
    fn run(&self, s: &Sizes, math: Math, x: &[f64], ff: usize, seen: &mut Seen) -> Vec<f64> {
        let scores: Vec<f64> = math.mv_f(&self.router, x, false).into_iter().map(sigmoid).collect();
        let with_bias: Vec<f64> = scores.iter().zip(&self.bias).map(|(p, b)| p + *b as f64).collect();
        let chosen = best(&with_bias, s.n_expert_used);
        let sum: f64 = chosen.iter().map(|e| scores[*e]).sum();
        let small = math.mv_q8(&self.latent_down, x);
        let mut out = vec![0f64; s.latent];
        for &e in &chosen {
            let up = Matrix::of_stack(self.up, Format::Mxfp4, e, s.latent, ff);
            let down = Matrix::of_stack(self.down, Format::Mxfp4, e, ff, s.latent);
            let hidden: Vec<f64> = math.mv_mx(&up, &small).into_iter().map(activation).collect();
            let weight = scores[e] / sum * s.expert_scale;
            out.iter_mut().zip(math.mv_mx(&down, &hidden)).for_each(|(o, v)| *o += v * weight);
        }
        rms_norm(&mut out, &self.latent_norm, s.rms_eps);
        seen.experts = chosen.iter().map(|e| *e as u32).collect();
        math.mv_q8(&self.latent_up, &out)
    }
}

impl Gdp<'_> {
    fn step(&mut self, s: &Sizes, math: Math, x: &[f64]) -> Vec<f64> {
        let (heads, dk, dv, past) = (s.heads, s.key, s.value, s.taps - 1);
        let mut qkv = math.mv_q8(&self.q, x);
        qkv.extend(math.mv_q8(&self.k, x));
        qkv.extend(math.mv_q8(&self.v, x));
        for ((v, hist), taps) in qkv.iter_mut().zip(self.hist.chunks_exact_mut(past)).zip(self.conv.chunks_exact(s.taps)) {
            let sum = hist.iter().zip(taps).map(|(h, t)| h * *t as f64).sum::<f64>() + *v * taps[past] as f64;
            hist.rotate_left(1);
            hist[past - 1] = *v;
            *v = sum * sigmoid(sum);
        }
        let (qk, v) = qkv.split_at_mut((1 + UPDATES) * heads * dk);
        for head in qk.chunks_exact_mut(dk) {
            let scale = 1.0 / (dot(head, head) + QK_EPS).sqrt();
            head.iter_mut().for_each(|e| *e *= scale);
        }
        let (q, k) = qk.split_at(heads * dk);
        let alpha = math.mv_q8(&self.alpha, x);
        let beta = math.mv_q8(&self.beta, x);
        let gate = math.mv_q8(&self.gate, x);

        let mut out = vec![0f64; heads * dv];
        for h in 0..heads {
            let state = &mut self.state[h * dv * dk..(h + 1) * dv * dk];
            let decay = (softplus(alpha[h] + self.dt[h] as f64) * self.a[h] as f64).exp();
            state.iter_mut().for_each(|e| *e *= decay);
            for u in 0..UPDATES {
                let at = u * heads + h;
                let (key, rate) = (&k[at * dk..(at + 1) * dk], sigmoid(beta[at]));
                for (row, want) in state.chunks_exact_mut(dk).zip(&v[at * dv..(at + 1) * dv]) {
                    let delta = (want - dot(row, key)) * rate;
                    row.iter_mut().zip(key).for_each(|(e, k)| *e += k * delta);
                }
            }
            for (j, row) in state.chunks_exact(dk).enumerate() {
                let z = gate[h * dv + j];
                out[h * dv + j] = dot(row, &q[h * dk..(h + 1) * dk]) / (dk as f64).sqrt() * z * sigmoid(z);
            }
        }
        math.mv_q8(&self.out, &stream_norm(&out, &self.norm, dv, s.rms_eps))
    }
}

impl Attn<'_> {
    fn step(&mut self, s: &Sizes, math: Math, x: &[f64], seen: &mut Seen) -> Vec<f64> {
        let (d, di) = (s.head_dim, s.idx_dim);
        let kept = |v: Vec<f64>| v.into_iter().map(|x| math.kept(x));
        self.keys.extend(kept(math.mv_q8(&self.k, x)));
        self.values.extend(kept(math.mv_q8(&self.v, x)));
        let mut key = math.mv_q8(&self.idx_k, x);
        layer_norm(&mut key, &self.idx_k_norm, s.ln_eps);
        self.idx_keys.extend(kept(key));

        let n = self.keys.len() / d;
        let cells: Vec<usize> = if n <= s.idx_top_k {
            (0..n).collect()
        } else {
            let weights = math.mv_f(&self.idx_weight, x, false);
            let mut normed = x.to_vec();
            layer_norm(&mut normed, &self.idx_q_norm, s.ln_eps);
            let q = math.mv_q8(&self.idx_q, &normed);
            // the common factor 1 / sqrt(di * heads) does not change the choice
            let score = |key: &[f64]| q.chunks_exact(di).zip(&weights).map(|(q, w)| dot(q, key).max(0.0) * w).sum::<f64>();
            best(&self.idx_keys.chunks_exact(di).map(score).collect::<Vec<_>>(), s.idx_top_k)
        };
        seen.cells = cells.len();

        let q = math.mv_q8(&self.q, x);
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
        math.mv_q8(&self.out, &read)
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
