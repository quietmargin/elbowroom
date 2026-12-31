//! Hyper-connections on the host, for one token. The residual is `hc` parallel streams of `n_embd` values,
//! stored stream after stream. A mixer reads all streams and gives the layer its `n_embd` input, plus `hc`
//! scatter weights; the combine step adds the layer's output back to every stream with its own weight.
//! Mirrors build_hc_mix() and build_hc_combine() in llama.cpp's src/models/qwen4exp.cpp.

use crate::quant::matvec_q8_0;
use crate::qwen4::model::{HcWeights, Hparams};

/// What a mixer makes of the streams.
pub struct HcMix {
    /// the normed streams, [n_embd * hc]
    pub xn: Vec<f32>,
    /// the layer input, [n_embd]
    pub mixed: Vec<f32>,
    /// raw scatter weights, [hc]; empty for the output head
    pub inject: Vec<f32>,
}

/// `res` is [hc][n_embd]; panics if it has another length.
pub fn mix(hp: &Hparams, w: &HcWeights, res: &[f32]) -> HcMix {
    let (n, hc) = (hp.n_embd, hp.hc);
    assert!(res.len() == n * hc);

    // RMS norm per stream, then the per-value gain
    let mut xn = vec![0f32; n * hc];
    for s in 0..hc {
        let x = &res[s * n..(s + 1) * n];
        let sum: f64 = x.iter().map(|v| (v * v) as f64).sum();
        let scale = 1.0 / ((sum / n as f64) as f32 + hp.rms_eps).sqrt();
        for i in 0..n {
            xn[s * n + i] = x[i] * scale * w.norm[s * n + i];
        }
    }

    let mut lo = vec![0f32; w.down.n_out];
    matvec_q8_0(&w.down, &xn, &mut lo);
    lo.iter_mut().for_each(|v| *v /= hc as f32);
    let inject = lo.split_off(hp.hc_rank);
    lo.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());

    let mut gate = vec![0f32; n * hc];
    matvec_q8_0(&w.up, &lo, &mut gate);

    // sigmoid gate, then the mean over the streams
    let mut mixed = vec![0f32; n];
    for s in 0..hc {
        for i in 0..n {
            mixed[i] += xn[s * n + i] / (1.0 + (-gate[s * n + i]).exp());
        }
    }
    mixed.iter_mut().for_each(|v| *v /= hc as f32);
    HcMix { xn, mixed, inject }
}

/// res[stream] += block_out * 2 * sigmoid(inject[stream])
pub fn combine(hp: &Hparams, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
    let n = hp.n_embd;
    for (s, stream) in res.chunks_exact_mut(n).enumerate() {
        let w = 2.0 / (1.0 + (-inject[s]).exp());
        for (r, b) in stream.iter_mut().zip(block_out) {
            *r += b * w;
        }
    }
}
