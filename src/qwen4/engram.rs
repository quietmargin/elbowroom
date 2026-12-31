//! The engram lookup on the host, for one token: the token and the tokens before it are hashed into rows of a
//! large table; the gathered rows become a gated value that is added to every residual stream, plus a
//! convolution over the values of earlier tokens.
//! Mirrors llm_graph_input_qwen4exp_ple::set_input() and build_ple() in llama.cpp's src/models/qwen4exp.cpp.

use crate::qwen4::attn::matvec_bf16;
use crate::qwen4::model::{EngramWeights, Hparams};

/// What the earlier tokens left behind.
pub struct EngramState {
    /// the last ngram - 1 tokens, oldest first; shorter at the start of the sequence
    pub prev: Vec<u32>,
    /// per channel the (taps - 1) * ngram last convolution inputs, oldest first
    pub hist: Vec<f32>,
}

impl EngramState {
    pub fn new(hp: &Hparams) -> EngramState {
        EngramState { prev: Vec::new(), hist: vec![0.0; (hp.ple_conv - 1) * hp.ple_ngram * hp.hc * hp.n_embd] }
    }

    /// Convolution inputs kept per channel.
    pub fn hist_len(hp: &Hparams) -> usize {
        (hp.ple_conv - 1) * hp.ple_ngram
    }
}

/// The new residual streams and the intermediate values a check compares.
pub struct EngramOut {
    pub rows: Vec<u64>,
    pub emb: Vec<f32>,
    /// one per stream
    pub gate: Vec<f32>,
    pub gated: Vec<f32>,
    pub conv_out: Vec<f32>,
    pub res: Vec<f32>,
}

/// The table rows of a token: per n-gram length 2..=ngram one hash of the newest tokens, and
/// `heads_per_ngram` rows from it. `prev` holds the tokens before, oldest first.
/// A token before the start of the sequence reads as the end token, and so does everything before an end token.
pub fn rows(hp: &Hparams, token: u32, prev: &[u32]) -> Vec<u64> {
    let mut ctx = vec![token as u64];
    let mut cut = false;
    for back in 1..hp.ple_ngram {
        let t = if cut || back > prev.len() { hp.ple_eos } else { prev[prev.len() - back] };
        cut |= t == hp.ple_eos;
        ctx.push(t as u64);
    }
    let mut rows = Vec::with_capacity(hp.ple_offsets.len());
    for n in 2..=hp.ple_ngram {
        let mixed = (0..n).fold(0u64, |m, j| m ^ ctx[j].wrapping_mul(hp.ple_mult[j]));
        for g in 0..hp.ple_heads_per_ngram {
            let h = (n - 2) * hp.ple_heads_per_ngram + g;
            rows.push(mixed % hp.ple_vocab[h] + hp.ple_offsets[h]);
        }
    }
    rows
}

/// RMS norm over each stream, times a weight that covers all streams.
fn stream_norm(x: &[f32], gain: &[f32], n: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, g) in x.chunks_exact(n).zip(gain.chunks_exact(n)) {
        let mean = (stream.iter().map(|v| (v * v) as f64).sum::<f64>() / n as f64) as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        out.extend(stream.iter().zip(g).map(|(v, g)| v * scale * g));
    }
    out
}

/// `res` holds the residual streams that enter the engram's layer.
pub fn step(hp: &Hparams, w: &EngramWeights, st: &mut EngramState, token: u32, res: &[f32]) -> EngramOut {
    let (n, hc) = (hp.n_embd, hp.hc);
    let rows = rows(hp, token, &st.prev);
    st.prev.push(token);
    if st.prev.len() >= hp.ple_ngram {
        st.prev.remove(0);
    }

    let mut emb = vec![0f32; n];
    for (row, part) in rows.iter().zip(emb.chunks_exact_mut(hp.ple_dim)) {
        w.table.dequant_row(*row as usize, part);
    }
    let mut key = vec![0f32; hc * n];
    let mut value = vec![0f32; n];
    matvec_bf16(&w.key, &emb, &mut key);
    matvec_bf16(&w.value, &emb, &mut value);

    // per stream: how well the key fits the stream, as a signed square root, through a sigmoid
    let key = stream_norm(&key, &w.norm_key, n, hp.rms_eps);
    let query = stream_norm(res, &w.norm_query, n, hp.rms_eps);
    let gate: Vec<f32> = key
        .chunks_exact(n)
        .zip(query.chunks_exact(n))
        .map(|(k, q)| {
            let s = (k.iter().zip(q).map(|(a, b)| (a * b) as f64).sum::<f64>() as f32) * (1.0 / (n as f32).sqrt());
            let signed = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            } * s.abs().max(1e-6).sqrt();
            1.0 / (1.0 + (-signed).exp())
        })
        .collect();
    let gated: Vec<f32> = gate.iter().flat_map(|g| value.iter().map(move |v| v * g)).collect();

    // causal convolution per channel over every ngram-th input, newest last
    let normalized = stream_norm(&gated, &w.norm_conv, n, hp.rms_eps);
    let (taps, dil, keep) = (hp.ple_conv, hp.ple_ngram, EngramState::hist_len(hp));
    let mut conv_out = vec![0f32; hc * n];
    for c in 0..hc * n {
        let hist = &mut st.hist[c * keep..(c + 1) * keep];
        let k = &w.conv[c * taps..(c + 1) * taps];
        let mut sum = normalized[c] * k[taps - 1];
        for t in 0..taps - 1 {
            sum += hist[t * dil] * k[t];
        }
        hist.rotate_left(1);
        hist[keep - 1] = normalized[c];
        conv_out[c] = sum / (1.0 + (-sum).exp());
    }

    let res = res.iter().zip(&gated).zip(&conv_out).map(|((r, g), c)| r + (g + c)).collect();
    EngramOut { rows, emb, gate, gated, conv_out, res }
}
