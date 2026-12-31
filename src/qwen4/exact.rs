//! The whole forward pass in f64 on the host, as a referee for checks: slow, no batching.
//! The weights are the stored ones, exactly. `Rounding::None` leaves out what llama.cpp rounds on the way
//! (the input of a quantized product to 8 bits, the input of a BF16 product to BF16, kept keys and values to f16);
//! `Rounding::Llama` rounds those as llama.cpp does and sums in f64.
//! The same steps as attn.rs, engram.rs, ffn.rs, gdn.rs, hc.rs and `HostForward`.

use crate::quant::{f16_to_f32, f32_to_f16, Format, Matrix, K_BLOCK, Q8_BLOCK, Q8_BLOCK_BYTES};
use crate::qwen4::engram;
use crate::qwen4::model::{AttnWeights, EngramWeights, FfnWeights, GdnWeights, HcWeights, Hparams, Model};

#[derive(Clone, Copy, PartialEq)]
pub enum Rounding {
    None,
    Llama,
    /// as `Llama`, but the mixes get their inputs in 16 bits, as the kernels do
    Engine,
}

/// What one token produced.
pub struct ExactStep {
    /// the residual streams after each layer
    pub layers: Vec<Vec<f64>>,
    pub head: Vec<f64>,
    pub logits: Option<Vec<f64>>,
}

/// What went into one part of a layer and what came out, for a check of that part alone. The f64 pass itself goes on
/// from these f32 values, so that the engine can be given exactly the same input.
pub struct PartIo {
    /// the streams before the mix, the mix, and the scatter weights before the sigmoid
    pub res: Vec<f32>,
    pub mixed: Vec<f32>,
    pub inject: Vec<f32>,
    /// the input of the last product: the gated values of attention and delta-net, the hidden values of the chosen experts
    pub inner: Vec<f32>,
    /// the chosen experts, most probable first; empty for attention and delta-net
    pub experts: Vec<u32>,
    pub out: Vec<f32>,
    /// the streams with `out` added
    pub sum: Vec<f32>,
}

/// One token through one layer: attention or delta-net, then the experts.
pub struct LayerIo {
    /// at the engram's layer: the streams before it, and what it adds to them
    pub engram: Option<(Vec<f32>, Vec<f32>)>,
    pub parts: [PartIo; 2],
}

/// A token that read many others in `long_attention`.
pub struct LongRead {
    pub scores: Vec<f32>,
    pub cells: Vec<u32>,
    pub inner: Vec<f32>,
    pub out: Vec<f32>,
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|x| *x as f32).collect()
}

/// `v` as f32, and `v` itself rounded to that.
fn round_f32(v: &mut [f64]) -> Vec<f32> {
    v.iter_mut().for_each(|x| *x = *x as f32 as f64);
    to_f32(v)
}

/// f(i) for i below n, on all cores.
pub fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |t| t.get()).min(n) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let v = f(i);
                done.lock().unwrap().push((i, v));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

/// y[r] = f(r), on all cores when there are many rows and `spread` is set.
fn par(n: usize, spread: bool, f: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut y = vec![0f64; n];
    if n < 256 || !spread {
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

/// The sum of f(a) * b, in eight sums side by side so that the compiler can use wide instructions.
fn sum_of<A: Copy>(a: &[A], b: &[f64], f: impl Fn(A) -> f64) -> f64 {
    let ((a8, a_rest), (b8, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut acc = [0f64; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            acc[i] += f(x[i]) * y[i];
        }
    }
    acc.iter().sum::<f64>() + a_rest.iter().zip(b_rest).map(|(x, y)| f(*x) * y).sum::<f64>()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum_of(a, b, |v| v)
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn rms_norm(x: &mut [f64], gain: &[f32], eps: f64) {
    for head in x.chunks_exact_mut(gain.len()) {
        let scale = 1.0 / (dot(head, head) / gain.len() as f64 + eps).sqrt();
        head.iter_mut().zip(gain).for_each(|(v, g)| *v = *v * scale * *g as f64);
    }
}

/// Mean and spread taken off, then a weight and a bias per value: `gain` has both.
pub fn layer_norm(x: &mut [f64], gain: &[Vec<f32>; 2], eps: f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    x.iter_mut().for_each(|v| *v -= mean);
    let scale = 1.0 / (dot(x, x) / n + eps).sqrt();
    x.iter_mut().zip(&gain[0]).zip(&gain[1]).for_each(|((v, w), b)| *v = *v * scale * *w as f64 + *b as f64);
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
pub fn stream_norm(x: &[f64], gain: &[f32], n: usize, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, g) in x.chunks_exact(n).zip(gain.chunks_exact(n)) {
        let scale = 1.0 / (dot(stream, stream) / n as f64 + eps).sqrt();
        out.extend(stream.iter().zip(g).map(|(v, g)| v * scale * *g as f64));
    }
    out
}

#[derive(Clone, Copy)]
pub struct Math {
    pub rounding: Rounding,
    /// a product on all cores; off where the callers already run side by side
    pub spread: bool,
}

impl Math {
    /// The input of a product with a Q8_0 matrix (blocks of 32) or a Q6_K, Q5_K or Q4_K one (blocks of 256).
    fn act(&self, x: &[f64], block: usize) -> Vec<f64> {
        if self.rounding == Rounding::None {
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
    pub fn kept(&self, x: f64) -> f64 {
        match self.rounding {
            Rounding::None => x,
            Rounding::Llama | Rounding::Engine => f16_to_f32(f32_to_f16(x as f32)) as f64,
        }
    }

    pub fn mv_q8(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in && w.fmt == Format::Q8_0);
        self.product_q8(w, &self.act(x, Q8_BLOCK))
    }

    /// The product in a mix. Those of the draft block are not Q8_0 in every file.
    fn mv_mix(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        let q8 = w.fmt == Format::Q8_0;
        if self.rounding != Rounding::Engine {
            return if q8 { self.mv_q8(w, x) } else { self.mv_k(w, x) };
        }
        let mut rounded = Vec::with_capacity(x.len());
        for b in x.as_chunks::<Q8_BLOCK>().0 {
            let step = b.iter().fold(0f64, |m, v| m.max(v.abs())) / 32639.0;
            rounded.extend(b.iter().map(|v| if step > 0.0 { step * (v / step).round_ties_even() } else { 0.0 }));
        }
        if q8 {
            self.product_q8(w, &rounded)
        } else {
            self.product_k(w, &rounded)
        }
    }

    fn product_q8(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in && w.fmt == Format::Q8_0);
        par(w.n_out, self.spread, |r| {
            let mut sum = 0f64;
            for (block, xb) in w.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().zip(x.as_chunks::<Q8_BLOCK>().0) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]])) as f64;
                sum += d * sum_of(&block[2..], xb, |v| (v as i8) as f64);
            }
            sum
        })
    }

    /// A product with an MXFP4 matrix; llama.cpp rounds its input as that of a Q8_0 one.
    pub fn mv_mx(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in && w.fmt == Format::Mxfp4);
        let x = self.act(x, Q8_BLOCK);
        par(w.n_out, self.spread, |r| {
            let mut sum = 0f64;
            for (block, xb) in w.row(r).as_chunks::<17>().0.iter().zip(x.as_chunks::<Q8_BLOCK>().0) {
                let (d, values) = crate::quant::mxfp4_block(block);
                sum += d * sum_of(&values, xb, |v| v as f64);
            }
            sum
        })
    }

    fn mv_k(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        self.product_k(w, &self.act(x, K_BLOCK))
    }

    fn product_k(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in);
        // for the minimums, one per 32 values
        let sums: Vec<f64> = x.as_chunks::<32>().0.iter().map(|b| b.iter().sum()).collect();
        par(w.n_out, self.spread, |r| {
            let mut sum = 0f64;
            for ((block, xb), sums) in w.k_blocks(r).zip(x.as_chunks::<K_BLOCK>().0).zip(sums.as_chunks::<8>().0) {
                sum += block.d as f64 * sum_of(&block.ints, xb, |v| v as f64);
                sum -= block.dmin as f64 * sum_of(&block.mins, sums, |v| v as f64);
            }
            sum
        })
    }

    /// A product with a matrix of floats; llama.cpp rounds the input of a BF16 matrix to BF16.
    pub fn mv_f(&self, w: &[f32], x: &[f64], bf16: bool) -> Vec<f64> {
        let n = x.len();
        let x: Vec<f64> =
            if bf16 && self.rounding != Rounding::None { x.iter().map(|v| crate::qwen4::attn::to_bf16(*v as f32) as f64).collect() } else { x.to_vec() };
        par(w.len() / n, self.spread, |r| sum_of(&w[r * n..(r + 1) * n], &x, |v| v as f64))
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

struct AttnRead {
    scores: Vec<f32>,
    cells: Vec<u32>,
    gated: Vec<f64>,
    out: Vec<f64>,
}

struct GdnState {
    conv: Vec<f64>,
    s: Vec<f64>,
}

enum Mixer<'a> {
    Gdn(GdnWeights<'a>, GdnState),
    Attn(AttnWeights<'a>, AttnState),
}

struct Engram<'a> {
    w: EngramWeights<'a>,
    prev: Vec<u32>,
    hist: Vec<f64>,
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
    engram: Engram<'a>,
    head: HcWeights<'a>,
    pos: u32,
}

/// The layer input and the scatter weights.
fn mix(hp: &Hparams, math: Math, w: &HcWeights, res: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (n, hc) = (hp.n_embd, hp.hc);
    let xn = stream_norm(res, &w.norm, n, hp.rms_eps as f64);
    let mut lo = math.mv_mix(&w.down, &xn);
    lo.iter_mut().for_each(|v| *v /= hc as f64);
    let inject = lo.split_off(hp.hc_rank);
    lo.iter_mut().for_each(|v| *v *= sigmoid(*v));
    let gate = math.mv_mix(&w.up, &lo);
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

/// What a token leaves in the caches: key, value and raw indexer key.
fn attn_row(hp: &Hparams, math: Math, w: &AttnWeights, x: &[f64], at: [u32; 3]) -> [Vec<f64>; 3] {
    let d = hp.head_dim;
    let raw = math.mv_f(&w.idx_k, x, true);
    let mut k = math.mv_q8(&w.k, x);
    let v = math.mv_q8(&w.v, x);
    rms_norm(&mut k, &w.k_norm, hp.rms_eps as f64);
    k.chunks_exact_mut(d).for_each(|h| rope(h, at, hp.rope_dims, hp.rope_base as f64));
    [k, v, raw].map(|r| r.iter().map(|x| math.kept(*x)).collect())
}

/// Takes the row of the next token in, and pools the block it completes.
fn attn_keep(hp: &Hparams, math: Math, w: &AttnWeights, st: &mut AttnState, [k, v, raw]: [Vec<f64>; 3], at: [u32; 3]) {
    let di = hp.idx_dim;
    let pos = st.pos.len();
    st.pos.push(at);
    st.k.extend(k);
    st.v.extend(v);
    st.idx_raw.extend(raw);
    if (pos + 1).is_multiple_of(st.ratio) {
        let first = pos + 1 - st.ratio;
        let mut pooled = vec![0f64; di];
        for cell in first..=pos {
            pooled.iter_mut().zip(&st.idx_raw[cell * di..(cell + 1) * di]).for_each(|(p, v)| *p += v);
        }
        pooled.iter_mut().for_each(|p| *p /= st.ratio as f64);
        rms_norm(&mut pooled, &w.idx_k_norm, hp.rms_eps as f64);
        rope(&mut pooled, st.pos[first], hp.rope_dims, hp.rope_base as f64);
        st.pooled.extend(pooled.iter().map(|v| math.kept(*v)));
    }
}

/// The output of the token at `pos`, whose row is in the caches; later ones may be there too.
fn attn_read(hp: &Hparams, math: Math, w: &AttnWeights, st: &AttnState, x: &[f64], pos: usize) -> AttnRead {
    let (d, nh, nkv, di) = (hp.head_dim, hp.n_head, hp.n_head_kv, hp.idx_dim);
    let (eps, base) = (hp.rms_eps as f64, hp.rope_base as f64);
    let at = st.pos[pos];
    let mut idx_q = math.mv_f(&w.idx_q, x, true);
    rms_norm(&mut idx_q, &w.idx_q_norm, eps);
    idx_q.chunks_exact_mut(di).for_each(|h| rope(h, at, hp.rope_dims, base));
    let scores: Vec<f32> = st
        .pooled
        .chunks_exact(di)
        .take((pos + 1) / st.ratio)
        .map(|key| (idx_q.chunks_exact(di).map(|q| dot(q, key).max(0.0)).sum::<f64>() / (di as f64).sqrt()) as f32)
        .collect();
    let cells = crate::qwen4::attn::select(&scores, pos, st.ratio, hp.idx_top_k);

    let q_full = math.mv_q8(&w.q, x);
    let mut q: Vec<f64> = q_full.chunks_exact(2 * d).flat_map(|h| h[..d].iter().copied()).collect();
    rms_norm(&mut q, &w.q_norm, eps);
    q.chunks_exact_mut(d).for_each(|h| rope(h, at, hp.rope_dims, base));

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
    AttnRead { out: math.mv_q8(&w.out, &gated), gated, scores, cells }
}

/// The output of one token, and the input of the last product.
fn attn(hp: &Hparams, math: Math, w: &AttnWeights, st: &mut AttnState, x: &[f64], at: [u32; 3]) -> (Vec<f64>, Vec<f64>) {
    let row = attn_row(hp, math, w, x, at);
    attn_keep(hp, math, w, st, row, at);
    let r = attn_read(hp, math, w, st, x, st.pos.len() - 1);
    (r.out, r.gated)
}

/// The output of one token, and the input of the last product.
fn gdn(hp: &Hparams, math: Math, w: &GdnWeights, st: &mut GdnState, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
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
    (math.mv_q8(&w.out, &gated), gated)
}

/// The output of one token, the hidden values of its experts, and the experts, most probable first.
fn ffn(hp: &Hparams, math: Math, w: &FfnWeights, x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    assert!(!w.q8_experts(), "the host path does not read Q8_0 experts");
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
    let mut hidden = Vec::with_capacity(k * ff);
    for &e in &order {
        let h = silu_pair(math.mv_k(&Matrix::of_stack(w.gate_exps, w.fmt.0, e, n, ff), x), math.mv_k(&Matrix::of_stack(w.up_exps, w.fmt.0, e, n, ff), x));
        let down = math.mv_k(&Matrix::of_stack(w.down_exps, w.fmt.1, e, ff, n), &h);
        let weight = exp[e] / sum / chosen.max(6.103515625e-5);
        out.iter_mut().zip(&down).for_each(|(o, v)| *o += v * weight);
        hidden.extend(h);
    }
    let h = silu_pair(math.mv_q8(&w.gate_sh, x), math.mv_q8(&w.up_sh, x));
    let shared = math.mv_q8(&w.down_sh, &h);
    let gate = sigmoid(w.gate_inp_sh.iter().zip(x).map(|(a, b)| *a as f64 * b).sum());
    out.iter_mut().zip(&shared).for_each(|(o, s)| *o += s * gate);
    (out, hidden, order.iter().map(|e| *e as u32).collect())
}

impl Engram<'_> {
    /// What a token's lookup adds to the streams.
    fn step(&mut self, hp: &Hparams, math: Math, token: u32, res: &[f64]) -> Vec<f64> {
        let w = &self.w;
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
            out.push(gated[c] + sum * sigmoid(sum));
        }
        out
    }
}

impl Layer<'_> {
    /// One token through the layer; `res` are its streams. With `trace` every part starts from f32 values, which are returned.
    fn step(&mut self, hp: &Hparams, math: Math, engram: Option<&mut Engram>, res: &mut [f64], token: u32, at: [u32; 3], trace: bool) -> Option<LayerIo> {
        let round = |v: &mut [f64]| if trace { round_f32(v) } else { Vec::new() };
        let before = round(res);
        let added = engram.map(|e| {
            let mut add = e.step(hp, math, token, res);
            let io = (before, round(&mut add));
            res.iter_mut().zip(&add).for_each(|(r, a)| *r += a);
            io
        });
        let mut part = |w: &HcWeights, run: &mut dyn FnMut(&[f64]) -> (Vec<f64>, Vec<f64>, Vec<u32>)| {
            let start = round(res);
            let (mut mixed, inject) = mix(hp, math, w, res);
            let x = round(&mut mixed);
            let (mut out, inner, experts) = run(&mixed);
            let y = round(&mut out);
            combine(hp, res, &out, &inject);
            trace.then(|| PartIo { res: start, mixed: x, inject: to_f32(&inject), inner: to_f32(&inner), experts, out: y, sum: to_f32(res) })
        };
        let mixer = &mut self.mixer;
        let first = part(&self.hc_attn, &mut |x| {
            let (out, inner) = match mixer {
                Mixer::Gdn(w, st) => gdn(hp, math, w, st, x),
                Mixer::Attn(w, st) => attn(hp, math, w, st, x, at),
            };
            (out, inner, Vec::new())
        });
        let second = part(&self.hc_ffn, &mut |x| ffn(hp, math, &self.ffn, x));
        Some(LayerIo { engram: added, parts: [first?, second?] })
    }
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
        let engram = Engram { w: m.engram()?, prev: Vec::new(), hist };
        Ok(Exact { m, math: Math { rounding, spread: true }, layers, engram, head: m.hc("output_hc")?, pos: 0 })
    }

    /// One row of n_embd values through the layers; `token` is what the engram takes it for.
    fn row(&mut self, row: &[f32], token: u32, at: [u32; 3], want_logits: bool) -> Result<ExactStep, String> {
        let m = self.m;
        let (hp, math) = (&m.hp, self.math);
        let mut res: Vec<f64> = row.iter().map(|v| *v as f64).collect::<Vec<_>>().repeat(hp.hc);
        let mut trace = Vec::with_capacity(hp.n_layer);
        for (il, layer) in self.layers.iter_mut().enumerate() {
            let engram = (il == hp.ple_layer).then_some(&mut self.engram);
            layer.step(hp, math, engram, &mut res, token, at, false);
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

    /// Tokens of text from the start of a sequence. Each layer runs on a thread of its own and hands its streams to the
    /// next, which keeps all cores busy; `ends` threads give those after the last layer to `end`, in any order.
    /// With `trace`, what went into and came out of every part: [layer][token].
    fn pipeline(mut self, tokens: &[u32], trace: bool, ends: usize, end: impl Fn(usize, Vec<f64>) + Sync) -> Result<Vec<Vec<LayerIo>>, String> {
        let (hp, math) = (&self.m.hp, Math { spread: false, ..self.math });
        let table = self.m.tok_embd()?;
        let mut engram = Some(&mut self.engram);
        Ok(std::thread::scope(|s| {
            let (first, mut streams) = std::sync::mpsc::sync_channel::<(usize, Vec<f64>)>(2);
            s.spawn(move || {
                for (i, t) in tokens.iter().enumerate() {
                    let mut row = vec![0f32; hp.n_embd];
                    table.dequant_row(*t as usize, &mut row);
                    // it fails only if a layer's thread has panicked, which the join below reports
                    let _ = first.send((i, row.iter().map(|v| *v as f64).collect::<Vec<_>>().repeat(hp.hc)));
                }
            });
            let mut running = Vec::with_capacity(hp.n_layer);
            for (il, layer) in self.layers.iter_mut().enumerate() {
                let (send, next) = std::sync::mpsc::sync_channel(2);
                let from = std::mem::replace(&mut streams, next);
                let mut engram = if il == hp.ple_layer { engram.take() } else { None };
                running.push(s.spawn(move || {
                    let mut io = Vec::new();
                    for (i, mut res) in from {
                        io.extend(layer.step(hp, math, engram.as_deref_mut(), &mut res, tokens[i], [i as u32; 3], trace));
                        let _ = send.send((i, res));
                    }
                    io
                }));
            }
            let streams = std::sync::Mutex::new(streams);
            let take = || streams.lock().unwrap().recv();
            std::thread::scope(|s| {
                for _ in 0..ends {
                    s.spawn(|| {
                        while let Ok((i, res)) = take() {
                            end(i, res);
                        }
                    });
                }
            });
            running.into_iter().map(|r| r.join().expect("a layer of the exact pass")).collect()
        }))
    }

    /// What went into and came out of every part for tokens of text from the start of a sequence: [layer][token].
    pub fn trace(m: &'a Model<'a>, rounding: Rounding, tokens: &[u32]) -> Result<Vec<Vec<LayerIo>>, String> {
        Exact::new(m, rounding)?.pipeline(tokens, true, 1, |_, _| {})
    }

    /// Gives the logits of the tokens from `first` on to `keep`, in any order and from several threads.
    pub fn logits(m: &'a Model<'a>, rounding: Rounding, tokens: &[u32], first: usize, keep: impl Fn(usize, &[f64]) + Sync) -> Result<(), String> {
        let (w, output, math) = (m.hc("output_hc")?, m.output()?, Math { rounding, spread: false });
        Exact::new(m, rounding)?.pipeline(tokens, false, 16, |i, res| {
            if i >= first {
                keep(i, &math.mv_q8(&output, &mix(&m.hp, math, &w, &res).0));
            }
        })?;
        Ok(())
    }

    /// The input of the output head and the logits, from the streams after the last layer.
    pub fn head(m: &Model, rounding: Rounding, streams: &[Vec<f32>]) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let (w, output, math) = (m.hc("output_hc")?, m.output()?, Math { rounding, spread: false });
        Ok(par_map(streams.len(), |i| {
            let res: Vec<f64> = streams[i].iter().map(|v| *v as f64).collect();
            let mut mixed = mix(&m.hp, math, &w, &res).0;
            let x = round_f32(&mut mixed);
            (x, to_f32(&math.mv_q8(&output, &mixed)))
        }))
    }

    /// The mix named `prefix` alone, see `Model::hc`: its values and scatter weights for each of `streams`.
    pub fn mixes(m: &Model, rounding: Rounding, prefix: &str, streams: &[Vec<f32>]) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let (w, math) = (m.hc(prefix)?, Math { rounding, spread: false });
        Ok(par_map(streams.len(), |i| {
            let res: Vec<f64> = streams[i].iter().map(|v| *v as f64).collect();
            let (mixed, inject) = mix(&m.hp, math, &w, &res);
            (to_f32(&mixed), to_f32(&inject))
        }))
    }

    /// The attention of layer `il` alone, over inputs of the caller's: what the last `reads` tokens read and put out.
    pub fn long_attention(m: &Model, rounding: Rounding, il: usize, xs: &[f32], at: &[[u32; 3]], reads: usize) -> Result<Vec<LongRead>, String> {
        let (hp, w, math) = (&m.hp, m.attn(il)?, Math { rounding, spread: false });
        let x = |i: usize| -> Vec<f64> { xs[i * hp.n_embd..(i + 1) * hp.n_embd].iter().map(|v| *v as f64).collect() };
        let mut st = AttnState { ratio: hp.compress[il], k: Vec::new(), v: Vec::new(), idx_raw: Vec::new(), pooled: Vec::new(), pos: Vec::new() };
        for (row, at) in par_map(at.len(), |i| attn_row(hp, math, &w, &x(i), at[i])).into_iter().zip(at) {
            attn_keep(hp, math, &w, &mut st, row, *at);
        }
        Ok(par_map(reads, |i| {
            let pos = at.len() - reads + i;
            let r = attn_read(hp, math, &w, &st, &x(pos), pos);
            LongRead { scores: r.scores, cells: r.cells, inner: to_f32(&r.gated), out: to_f32(&r.out) }
        }))
    }

    /// The rows of an image of `nx` by `ny` rows in place of token embeddings.
    pub fn image(&mut self, rows: &[f32], nx: usize, ny: usize) -> Result<Vec<ExactStep>, String> {
        let hp = &self.m.hp;
        if !hp.rope_axes || nx == 0 || rows.len() != nx * ny * hp.n_embd {
            return Err("an image's rows do not fit the model".into());
        }
        let p0 = self.pos;
        let steps =
            rows.chunks_exact(hp.n_embd).enumerate().map(|(i, row)| self.row(row, hp.ple_image, crate::qwen4::forward::row_pos(p0, nx, i), false)).collect();
        self.pos = p0 + nx.max(ny) as u32;
        steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_by_side_sums_take_every_value_once() {
        for n in 0..40 {
            let a: Vec<i32> = (0..n).map(|i| i * 3 - 20).collect();
            let b: Vec<f64> = (0..n).map(|i| f64::from(i * i % 17 - 5)).collect();
            // whole numbers this small add up exactly in any order
            let plain: f64 = a.iter().zip(&b).map(|(x, y)| f64::from(*x) * y).sum();
            assert_eq!(sum_of(&a, &b, f64::from), plain, "{n} values");
        }
    }
}
