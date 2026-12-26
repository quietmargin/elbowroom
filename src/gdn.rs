//! The gated delta-net layer on the host, one token per step. It is the token mixer of 30 of the 40 layers.
//! It has no KV cache: what it remembers is a short convolution history and one matrix per head.
//! Mirrors build_layer_attn_linear() in llama.cpp's src/models/qwen4exp.cpp and ggml's gated_delta_net op.

use crate::model::{GdnWeights, Hparams};
use crate::quant::matvec_q8_0;

/// What one layer carries from token to token.
pub struct GdnState {
    /// the last (taps - 1) convolution inputs of every channel, oldest first: [taps - 1] per channel
    pub conv: Vec<f32>,
    /// per value head a [head x head] matrix, row j holds S[.][j]
    pub s: Vec<f32>,
}

impl GdnState {
    pub fn new(hp: &Hparams) -> GdnState {
        GdnState {
            conv: vec![0.0; (hp.gdn_conv - 1) * hp.gdn_channels()],
            s: vec![0.0; hp.gdn_v_heads * hp.gdn_head * hp.gdn_head],
        }
    }
}

/// The layer's output and the intermediate values a check compares.
pub struct GdnOut {
    pub qkvz: Vec<f32>,
    pub conv_silu: Vec<f32>,
    pub attn: Vec<f32>,
    pub gated: Vec<f32>,
    pub out: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn step(hp: &Hparams, w: &GdnWeights, st: &mut GdnState, x: &[f32]) -> GdnOut {
    let (d, kh, vh, taps) = (hp.gdn_head, hp.gdn_k_heads, hp.gdn_v_heads, hp.gdn_conv);
    let channels = hp.gdn_channels();

    let mut qkvz = vec![0f32; w.qkv_gate.n_out];
    matvec_q8_0(&w.qkv_gate, x, &mut qkvz);
    let mut ba = vec![0f32; 2 * vh];
    matvec_q8_0(&w.beta_alpha, x, &mut ba);

    // causal convolution over the last `taps` inputs of each channel, then SiLU; the history moves on by one
    let mut conv = vec![0f32; channels];
    for c in 0..channels {
        let hist = &mut st.conv[c * (taps - 1)..(c + 1) * (taps - 1)];
        let k = &w.conv[c * taps..(c + 1) * taps];
        let sum = dot(hist, &k[..taps - 1]) + qkvz[c] * k[taps - 1];
        hist.rotate_left(1);
        hist[taps - 2] = qkvz[c];
        conv[c] = sum * sigmoid(sum);
    }

    // q and k: unit length per head
    let (qk, v) = conv.split_at(2 * kh * d);
    let mut qk = qk.to_vec();
    for head in qk.chunks_exact_mut(d) {
        let scale = 1.0 / (dot(head, head) + hp.rms_eps).sqrt();
        head.iter_mut().for_each(|e| *e *= scale);
    }
    let (q, k) = qk.split_at(kh * d);

    // per value head: decay the memory, write the part of v that k does not recall yet, read with q
    let mut attn = vec![0f32; vh * d];
    for h in 0..vh {
        let beta = sigmoid(ba[h]);
        let alpha = ba[vh + h] + w.dt_bias[h];
        let softplus = if alpha > 20.0 { alpha } else { alpha.exp().ln_1p() };
        let decay = (softplus * w.a[h]).exp();
        let (qh, kh_) = (&q[(h % kh) * d..][..d], &k[(h % kh) * d..][..d]);
        let s = &mut st.s[h * d * d..(h + 1) * d * d];
        for j in 0..d {
            let row = &mut s[j * d..(j + 1) * d];
            row.iter_mut().for_each(|e| *e *= decay);
            let delta = (v[h * d + j] - dot(row, kh_)) * beta;
            row.iter_mut().zip(kh_).for_each(|(e, kv)| *e += kv * delta);
            attn[h * d + j] = dot(row, qh) / (d as f32).sqrt();
        }
    }

    // RMS norm per head with a shared gain, then the sigmoid output gate z
    let z = &qkvz[channels..];
    let mut gated = vec![0f32; vh * d];
    for h in 0..vh {
        let a = &attn[h * d..(h + 1) * d];
        let scale = 1.0 / (dot(a, a) / d as f32 + hp.rms_eps).sqrt();
        for j in 0..d {
            gated[h * d + j] = a[j] * scale * w.norm[j] * sigmoid(z[h * d + j]);
        }
    }

    let mut out = vec![0f32; hp.n_embd];
    matvec_q8_0(&w.out, &gated, &mut out);
    GdnOut { qkvz, conv_silu: conv, attn, gated, out }
}
