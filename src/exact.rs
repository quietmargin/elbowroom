//! The whole forward pass in f64 on the host, as a referee for checks: slow, one token at a time, no batching.
//! The weights are the stored ones, exactly. `Rounding::None` leaves out what llama.cpp rounds on the way
//! (the input of a quantized product to 8 bits, the input of a BF16 product to BF16, kept keys and values to f16);
//! `Rounding::Llama` rounds those as llama.cpp does and sums in f64.
//! The same steps as attn.rs, engram.rs, ffn.rs, gdn.rs, hc.rs and `HostForward`.

use crate::engram;
use crate::model::{AttnWeights, EngramWeights, FfnWeights, GdnWeights, HcWeights, Hparams, Model};
use crate::quant::{f16_to_f32, f32_to_f16, q6k_block_ints, Q6Matrix, Q8Matrix, Q6K_BLOCK, Q6K_BLOCK_BYTES, Q8_BLOCK, Q8_BLOCK_BYTES};

#[derive(Clone, Copy, PartialEq)]
pub enum Rounding {
    None,
    Llama,
}

/// What one token produced.
pub struct ExactStep {
    /// the residual streams after each layer
    pub layers: Vec<Vec<f64>>,
    pub head: Vec<f64>,
    pub logits: Option<Vec<f64>>,
}

/// y[r] = f(r), on all cores when there are many rows.
fn par(n: usize, f: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut y = vec![0f64; n];
    if n < 256 {
        y.iter_mut().enumerate().for_each(|(r, v)| *v = f(r));
        return y;
    }
    let per = n.div_ceil(std::thread::available_parallelism().map_or(1, |t| t.get()));
    std::thread::scope(|s| {
        for (c, chunk) in y.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || chunk.iter_mut().enumerate().for_each(|(i, v)| *v = f(c * per + i)));
        }
    });
    y
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm(x: &mut [f64], gain: &[f32], eps: f64) {
    for head in x.chunks_exact_mut(gain.len()) {
        let scale = 1.0 / (dot(head, head) / gain.len() as f64 + eps).sqrt();
        head.iter_mut().zip(gain).for_each(|(v, g)| *v = *v * scale * *g as f64);
    }
}

fn rope(head: &mut [f64], pos: [u32; 3], dims: usize, base: f64) {
    for i in 0..dims / 2 {
        let theta = pos[i % 3] as f64 * base.powf(-2.0 * i as f64 / dims as f64);
        let (a, b) = (head[i], head[i + dims / 2]);
        head[i] = a * theta.cos() - b * theta.sin();
        head[i + dims / 2] = a * theta.sin() + b * theta.cos();
    }
}

/// RMS norm over each stream, times a weight that covers all streams.
fn stream_norm(x: &[f64], gain: &[f32], n: usize, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, g) in x.chunks_exact(n).zip(gain.chunks_exact(n)) {
        let scale = 1.0 / (dot(stream, stream) / n as f64 + eps).sqrt();
        out.extend(stream.iter().zip(g).map(|(v, g)| v * scale * *g as f64));
    }
    out
}

#[derive(Clone, Copy)]
struct Math(Rounding);

impl Math {
    /// The input of a product with a Q8_0 (blocks of 32) or Q6_K (blocks of 256) matrix.
    fn act(&self, x: &[f64], block: usize) -> Vec<f64> {
        if self.0 == Rounding::None {
            return x.to_vec();
        }
        let mut out = Vec::with_capacity(x.len());
        for b in x.chunks_exact(block) {
            if block == Q8_BLOCK {
                let amax = b.iter().fold(0f64, |m, v| m.max(v.abs()));
                let mul = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let d = f16_to_f32(f32_to_f16((amax / 127.0) as f32)) as f64;
                out.extend(b.iter().map(|v| d * (v * mul).round_ties_even()));
            } else {
                let max = b.iter().fold(0f64, |m, &v| if v.abs() > m.abs() { v } else { m });
                let iscale = if max == 0.0 { 0.0 } else { -127.0 / max };
                out.extend(b.iter().map(|v| if max == 0.0 { 0.0 } else { (iscale * v).round_ties_even().min(127.0) / iscale }));
            }
        }
        out
    }

    /// A value llama.cpp keeps as f16 from one token to the next.
    fn kept(&self, x: f64) -> f64 {
        match self.0 {
            Rounding::None => x,
            Rounding::Llama => f16_to_f32(f32_to_f16(x as f32)) as f64,
        }
    }

    fn mv_q8(&self, w: &Q8Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in);
        let x = self.act(x, Q8_BLOCK);
        par(w.n_out, |r| {
            let mut sum = 0f64;
            for (block, xb) in w.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().zip(x.as_chunks::<Q8_BLOCK>().0) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]])) as f64;
                sum += d * block[2..].iter().zip(xb).map(|(a, b)| (*a as i8) as f64 * b).sum::<f64>();
            }
            sum
        })
    }

    fn mv_q6(&self, w: &Q6Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in);
        let x = self.act(x, Q6K_BLOCK);
        let bytes = w.row_bytes();
        par(w.n_out, |r| {
            let mut ints = [0i32; Q6K_BLOCK];
            let mut sum = 0f64;
            for (block, xb) in w.data[r * bytes..(r + 1) * bytes].as_chunks::<Q6K_BLOCK_BYTES>().0.iter().zip(x.as_chunks::<Q6K_BLOCK>().0) {
                q6k_block_ints(block, &mut ints);
                sum += f16_to_f32(u16::from_le_bytes([block[208], block[209]])) as f64 * ints.iter().zip(xb).map(|(a, b)| *a as f64 * b).sum::<f64>();
            }
            sum
        })
    }

    /// A product with a matrix of floats; llama.cpp rounds the input of a BF16 matrix to BF16.
    fn mv_f(&self, w: &[f32], x: &[f64], bf16: bool) -> Vec<f64> {
        let n = x.len();
        let x: Vec<f64> = if bf16 && self.0 == Rounding::Llama { x.iter().map(|v| crate::attn::to_bf16(*v as f32) as f64).collect() } else { x.to_vec() };
        par(w.len() / n, |r| w[r * n..(r + 1) * n].iter().zip(&x).map(|(a, b)| *a as f64 * b).sum())
    }
}

struct AttnState {
    ratio: usize,
    k: Vec<f64>,
    v: Vec<f64>,
    idx_raw: Vec<f64>,
    pooled: Vec<f64>,
    pos: Vec<[u32; 3]>,
}

struct GdnState {
    conv: Vec<f64>,
    s: Vec<f64>,
}

enum Mixer<'a> {
    Gdn(GdnWeights<'a>, GdnState),
    Attn(AttnWeights<'a>, AttnState),
}

struct Layer<'a> {
    hc_attn: HcWeights<'a>,
    hc_ffn: HcWeights<'a>,
    mixer: Mixer<'a>,
    ffn: FfnWeights<'a>,
}

pub struct Exact<'a> {
    m: &'a Model<'a>,
    math: Math,
    layers: Vec<Layer<'a>>,
    engram: EngramWeights<'a>,
    prev: Vec<u32>,
    hist: Vec<f64>,
    head: HcWeights<'a>,
    pos: u32,
}

/// The layer input and the scatter weights.
fn mix(hp: &Hparams, math: Math, w: &HcWeights, res: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (n, hc) = (hp.n_embd, hp.hc);
    let xn = stream_norm(res, &w.norm, n, hp.rms_eps as f64);
    let mut lo = math.mv_q8(&w.down, &xn);
    lo.iter_mut().for_each(|v| *v /= hc as f64);
    let inject = lo.split_off(hp.hc_rank);
    lo.iter_mut().for_each(|v| *v *= sigmoid(*v));
    let gate = math.mv_q8(&w.up, &lo);
    let mut mixed = vec![0f64; n];
    for s in 0..hc {
        for i in 0..n {
            mixed[i] += xn[s * n + i] * sigmoid(gate[s * n + i]);
        }
    }
    mixed.iter_mut().for_each(|v| *v /= hc as f64);
    (mixed, inject)
}

fn combine(hp: &Hparams, res: &mut [f64], out: &[f64], inject: &[f64]) {
    for (s, stream) in res.chunks_exact_mut(hp.n_embd).enumerate() {
        let w = 2.0 * sigmoid(inject[s]);
        stream.iter_mut().zip(out).for_each(|(r, b)| *r += b * w);
    }
}

fn attn(hp: &Hparams, math: Math, w: &AttnWeights, st: &mut AttnState, x: &[f64], at: [u32; 3]) -> Vec<f64> {
    let (d, nh, nkv, di) = (hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
    let (eps, base) = (hp.rms_eps as f64, hp.rope_base as f64);
    let pos = st.pos.len();
    st.pos.push(at);

    let raw = math.mv_f(&w.idx_k, x, true);
    st.idx_raw.extend(raw.iter().map(|v| math.kept(*v)));
    if (pos + 1).is_multiple_of(st.ratio) {
        let first = pos + 1 - st.ratio;
        let mut pooled = vec![0f64; di];
        for cell in first..=pos {
            pooled.iter_mut().zip(&st.idx_raw[cell * di..(cell + 1) * di]).for_each(|(p, v)| *p += v);
        }
        pooled.iter_mut().for_each(|p| *p /= st.ratio as f64);
        rms_norm(&mut pooled, &w.idx_k_norm, eps);
        rope(&mut pooled, st.pos[first], hp.rope_dims, base);
        st.pooled.extend(pooled.iter().map(|v| math.kept(*v)));
    }
    let mut idx_q = math.mv_f(&w.idx_q, x, true);
    rms_norm(&mut idx_q, &w.idx_q_norm, eps);
    idx_q.chunks_exact_mut(di).for_each(|h| rope(h, at, hp.rope_dims, base));
    let scores: Vec<f32> =
        st.pooled.chunks_exact(di).map(|key| (idx_q.chunks_exact(di).map(|q| dot(q, key).max(0.0)).sum::<f64>() / (di as f64).sqrt()) as f32).collect();
    let cells = crate::attn::select(&scores, pos, st.ratio, hp.idx_top_k);

    let q_full = math.mv_q8(&w.q, x);
    let mut k = math.mv_q8(&w.k, x);
    let v = math.mv_q8(&w.v, x);
    let mut q: Vec<f64> = q_full.chunks_exact(2 * d).flat_map(|h| h[..d].iter().copied()).collect();
    rms_norm(&mut q, &w.q_norm, eps);
    q.chunks_exact_mut(d).for_each(|h| rope(h, at, hp.rope_dims, base));
    rms_norm(&mut k, &w.k_norm, eps);
    k.chunks_exact_mut(d).for_each(|h| rope(h, at, hp.rope_dims, base));
    st.k.extend(k.iter().map(|x| math.kept(*x)));
    st.v.extend(v.iter().map(|x| math.kept(*x)));

    let mut pregate = vec![0f64; nh * d];
    for h in 0..nh {
        let kv = h / (nh / nkv);
        let qh = &q[h * d..(h + 1) * d];
        let s: Vec<f64> = cells.iter().map(|&c| dot(&st.k[(c as usize * nkv + kv) * d..][..d], qh) / (d as f64).sqrt()).collect();
        let max = s.iter().fold(f64::NEG_INFINITY, |m, x| m.max(*x));
        let acc = &mut pregate[h * d..(h + 1) * d];
        let mut sum = 0f64;
        for (&c, s) in cells.iter().zip(&s) {
            let p = (s - max).exp();
            sum += p;
            acc.iter_mut().zip(&st.v[(c as usize * nkv + kv) * d..][..d]).for_each(|(a, x)| *a += p * x);
        }
        acc.iter_mut().for_each(|a| *a /= sum);
    }
    let gated: Vec<f64> = pregate.iter().enumerate().map(|(i, a)| a * sigmoid(q_full[(i / d) * 2 * d + d + i % d])).collect();
    math.mv_q8(&w.out, &gated)
}

fn gdn(hp: &Hparams, math: Math, w: &GdnWeights, st: &mut GdnState, x: &[f64]) -> Vec<f64> {
    let (d, kh, vh, taps) = (hp.gdn_head, hp.gdn_k_heads, hp.gdn_v_heads, hp.gdn_conv);
    let channels = hp.gdn_channels();
    let eps = hp.rms_eps as f64;
    let qkvz = math.mv_q8(&w.qkv_gate, x);
    let ba = math.mv_q8(&w.beta_alpha, x);

    let mut conv = vec![0f64; channels];
    for c in 0..channels {
        let hist = &mut st.conv[c * (taps - 1)..(c + 1) * (taps - 1)];
        let k = &w.conv[c * taps..(c + 1) * taps];
        let sum = hist.iter().zip(k).map(|(h, k)| h * *k as f64).sum::<f64>() + qkvz[c] * k[taps - 1] as f64;
        hist.rotate_left(1);
        hist[taps - 2] = qkvz[c];
        conv[c] = sum * sigmoid(sum);
    }
    let (qk, v) = conv.split_at(2 * kh * d);
    let mut qk = qk.to_vec();
    for head in qk.chunks_exact_mut(d) {
        let scale = 1.0 / (dot(head, head) + eps).sqrt();
        head.iter_mut().for_each(|e| *e *= scale);
    }
    let (q, k) = qk.split_at(kh * d);

    let mut attn = vec![0f64; vh * d];
    for h in 0..vh {
        let beta = sigmoid(ba[h]);
        let alpha = ba[vh + h] + w.dt_bias[h] as f64;
        let softplus = if alpha > 20.0 { alpha } else { alpha.exp().ln_1p() };
        let decay = (softplus * w.a[h] as f64).exp();
        let (qh, kh_) = (&q[(h % kh) * d..][..d], &k[(h % kh) * d..][..d]);
        let s = &mut st.s[h * d * d..(h + 1) * d * d];
        for j in 0..d {
            let row = &mut s[j * d..(j + 1) * d];
            row.iter_mut().for_each(|e| *e *= decay);
            let delta = (v[h * d + j] - dot(row, kh_)) * beta;
            row.iter_mut().zip(kh_).for_each(|(e, kv)| *e += kv * delta);
            attn[h * d + j] = dot(row, qh) / (d as f64).sqrt();
        }
    }
    let z = &qkvz[channels..];
    let mut gated = vec![0f64; vh * d];
    for h in 0..vh {
        let a = &attn[h * d..(h + 1) * d];
        let scale = 1.0 / (dot(a, a) / d as f64 + eps).sqrt();
        for j in 0..d {
            gated[h * d + j] = a[j] * scale * w.norm[j] as f64 * sigmoid(z[h * d + j]);
        }
    }
    math.mv_q8(&w.out, &gated)
}

fn ffn(hp: &Hparams, math: Math, w: &FfnWeights, x: &[f64]) -> Vec<f64> {
    assert!(!w.q8_experts, "the host path reads Q6_K experts only");
    let (n, ff, k) = (hp.n_embd, hp.n_ff, hp.n_expert_used);
    let logits = math.mv_f(&w.router, x, false);
    let max = logits.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
    let exp: Vec<f64> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| exp[*b].total_cmp(&exp[*a]).then(a.cmp(b)));
    order.truncate(k);
    let chosen: f64 = order.iter().map(|&e| exp[e] / sum).sum();

    let silu_pair = |g: Vec<f64>, u: Vec<f64>| -> Vec<f64> { g.iter().zip(&u).map(|(g, u)| g * sigmoid(*g) * u).collect() };
    let mut out = vec![0f64; n];
    for &e in &order {
        let h = silu_pair(math.mv_q6(&Q6Matrix::of_stack(w.gate_exps, e, n, ff), x), math.mv_q6(&Q6Matrix::of_stack(w.up_exps, e, n, ff), x));
        let down = math.mv_q6(&Q6Matrix::of_stack(w.down_exps, e, ff, n), &h);
        let weight = exp[e] / sum / chosen.max(6.103515625e-5);
        out.iter_mut().zip(&down).for_each(|(o, v)| *o += v * weight);
    }
    let h = silu_pair(math.mv_q8(&w.gate_sh, x), math.mv_q8(&w.up_sh, x));
    let shared = math.mv_q8(&w.down_sh, &h);
    let gate = sigmoid(w.gate_inp_sh.iter().zip(x).map(|(a, b)| *a as f64 * b).sum());
    out.iter_mut().zip(&shared).for_each(|(o, s)| *o += s * gate);
    out
}

impl<'a> Exact<'a> {
    pub fn new(m: &'a Model<'a>, rounding: Rounding) -> Result<Exact<'a>, String> {
        let hp = &m.hp;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(Layer {
                hc_attn: m.hc(&format!("blk.{il}.hc_attn"))?,
                hc_ffn: m.hc(&format!("blk.{il}.hc_ffn"))?,
                mixer: if hp.recurrent[il] {
                    Mixer::Gdn(
                        m.gdn(il)?,
                        GdnState { conv: vec![0.0; (hp.gdn_conv - 1) * hp.gdn_channels()], s: vec![0.0; hp.gdn_v_heads * hp.gdn_head * hp.gdn_head] },
                    )
                } else {
                    Mixer::Attn(
                        m.attn(il)?,
                        AttnState { ratio: hp.compress[il], k: Vec::new(), v: Vec::new(), idx_raw: Vec::new(), pooled: Vec::new(), pos: Vec::new() },
                    )
                },
                ffn: m.ffn(il)?,
            });
        }
        let hist = vec![0.0; engram::EngramState::hist_len(hp) * hp.hc * hp.n_embd];
        Ok(Exact { m, math: Math(rounding), layers, engram: m.engram()?, prev: Vec::new(), hist, head: m.hc("output_hc")?, pos: 0 })
    }

    fn engram(&mut self, token: u32, res: &[f64]) -> Vec<f64> {
        let (hp, w, math) = (&self.m.hp, &self.engram, self.math);
        let (n, hc, eps) = (hp.n_embd, hp.hc, hp.rms_eps as f64);
        let rows = engram::rows(hp, token, &self.prev);
        self.prev.push(token);
        if self.prev.len() >= hp.ple_ngram {
            self.prev.remove(0);
        }
        let mut emb = vec![0f32; n];
        for (row, part) in rows.iter().zip(emb.chunks_exact_mut(hp.ple_dim)) {
            w.table.dequant_row(*row as usize, part);
        }
        let emb: Vec<f64> = emb.iter().map(|v| *v as f64).collect();
        let key = stream_norm(&math.mv_f(&w.key, &emb, true), &w.norm_key, n, eps);
        let value = math.mv_f(&w.value, &emb, true);
        let query = stream_norm(res, &w.norm_query, n, eps);
        let gate: Vec<f64> = key
            .chunks_exact(n)
            .zip(query.chunks_exact(n))
            .map(|(k, q)| {
                let s = dot(k, q) / (n as f64).sqrt();
                sigmoid(
                    if s > 0.0 {
                        1.0
                    } else if s < 0.0 {
                        -1.0
                    } else {
                        0.0
                    } * s.abs().max(1e-6).sqrt(),
                )
            })
            .collect();
        let gated: Vec<f64> = gate.iter().flat_map(|g| value.iter().map(move |v| v * g)).collect();
        let normalized = stream_norm(&gated, &w.norm_conv, n, eps);
        let (taps, dil, keep) = (hp.ple_conv, hp.ple_ngram, engram::EngramState::hist_len(hp));
        let mut out = Vec::with_capacity(hc * n);
        for c in 0..hc * n {
            let hist = &mut self.hist[c * keep..(c + 1) * keep];
            let k = &w.conv[c * taps..(c + 1) * taps];
            let sum = normalized[c] * k[taps - 1] as f64 + (0..taps - 1).map(|t| hist[t * dil] * k[t] as f64).sum::<f64>();
            hist.rotate_left(1);
            hist[keep - 1] = normalized[c];
            out.push(res[c] + (gated[c] + sum * sigmoid(sum)));
        }
        out
    }

    /// One row of n_embd values through the layers; `token` is what the engram takes it for.
    fn row(&mut self, row: &[f32], token: u32, at: [u32; 3], want_logits: bool) -> Result<ExactStep, String> {
        let m = self.m;
        let (hp, math) = (&m.hp, self.math);
        let mut res: Vec<f64> = row.iter().map(|v| *v as f64).collect::<Vec<_>>().repeat(hp.hc);
        let mut trace = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            if il == hp.ple_layer {
                res = self.engram(token, &res);
            }
            let layer = &mut self.layers[il];
            let (mixed, inject) = mix(hp, math, &layer.hc_attn, &res);
            let out = match &mut layer.mixer {
                Mixer::Gdn(w, st) => gdn(hp, math, w, st, &mixed),
                Mixer::Attn(w, st) => attn(hp, math, w, st, &mixed, at),
            };
            combine(hp, &mut res, &out, &inject);
            let (mixed, inject) = mix(hp, math, &layer.hc_ffn, &res);
            let out = ffn(hp, math, &layer.ffn, &mixed);
            combine(hp, &mut res, &out, &inject);
            trace.push(res.clone());
        }
        let head = mix(hp, math, &self.head, &res).0;
        let logits = if want_logits { Some(math.mv_q8(&m.output()?, &head)) } else { None };
        Ok(ExactStep { layers: trace, head, logits })
    }

    pub fn step(&mut self, token: u32, want_logits: bool) -> Result<ExactStep, String> {
        let mut row = vec![0f32; self.m.hp.n_embd];
        self.m.tok_embd()?.dequant_row(token as usize, &mut row);
        self.pos += 1;
        self.row(&row, token, [self.pos - 1; 3], want_logits)
    }

    /// The rows of an image of `nx` by `ny` rows in place of token embeddings.
    pub fn image(&mut self, rows: &[f32], nx: usize, ny: usize) -> Result<Vec<ExactStep>, String> {
        let hp = &self.m.hp;
        if !hp.rope_axes || nx == 0 || rows.len() != nx * ny * hp.n_embd {
            return Err("an image's rows do not fit the model".into());
        }
        let p0 = self.pos;
        let steps = rows.chunks_exact(hp.n_embd).enumerate().map(|(i, row)| self.row(row, hp.ple_image, crate::forward::row_pos(p0, nx, i), false)).collect();
        self.pos = p0 + nx.max(ny) as u32;
        steps
    }
}
