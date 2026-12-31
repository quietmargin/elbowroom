//! The feed-forward part of a layer on the host, for one token: a router picks 8 of 256 experts,
//! each is a gated two-matrix network, and one shared expert with its own gate runs for every token.
//! Mirrors build_layer_ffn() in llama.cpp's src/models/qwen4exp.cpp and build_moe_ffn() in src/llama-graph.cpp.

use crate::quant::{matvec_k, matvec_q8_0, Matrix};
use crate::qwen4::model::{FfnWeights, Hparams};

/// The layer's output and the intermediate values a check compares.
pub struct FfnOut {
    pub logits: Vec<f32>,
    /// the chosen experts, most probable first
    pub experts: Vec<u32>,
    /// their weights, summing to 1
    pub weights: Vec<f32>,
    /// silu(gate) * up per chosen expert, [n_ff] each
    pub hidden: Vec<f32>,
    /// the expert outputs before weighting, [n_embd] each
    pub down: Vec<f32>,
    pub moe_out: Vec<f32>,
    pub shexp: Vec<f32>,
    pub out: Vec<f32>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Softmax over all experts, the `k` most probable ones, and their probabilities renormalized to sum 1.
pub fn route(logits: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let exp: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exp.iter().map(|v| *v as f64).sum();
    let probs: Vec<f32> = exp.iter().map(|v| (*v as f64 / sum) as f32).collect();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    // ties go to the lower expert index
    order.sort_by(|a, b| probs[*b as usize].total_cmp(&probs[*a as usize]).then(a.cmp(b)));
    order.truncate(k);
    let chosen: f32 = order.iter().map(|&e| probs[e as usize]).sum();
    let weights = order.iter().map(|&e| probs[e as usize] / chosen.max(6.103515625e-5)).collect();
    (order, weights)
}

/// Panics if the experts are Q8_0: the host has only the products of Q6_K, Q5_K and Q4_K.
pub fn step(hp: &Hparams, w: &FfnWeights, x: &[f32]) -> FfnOut {
    assert!(!w.q8_experts(), "the host path does not read Q8_0 experts");
    let (n, ff, k) = (hp.n_embd, hp.n_ff, hp.n_expert_used);

    let logits: Vec<f32> = w.router.chunks_exact(n).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect();
    let (experts, weights) = route(&logits, k);

    let mut hidden = vec![0f32; k * ff];
    let mut down = vec![0f32; k * n];
    let mut moe_out = vec![0f32; n];
    let mut up = vec![0f32; ff];
    for (s, &e) in experts.iter().enumerate() {
        let h = &mut hidden[s * ff..(s + 1) * ff];
        matvec_k(&Matrix::of_stack(w.gate_exps, w.fmt.0, e as usize, n, ff), x, h);
        matvec_k(&Matrix::of_stack(w.up_exps, w.fmt.0, e as usize, n, ff), x, &mut up);
        h.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
        let d = &mut down[s * n..(s + 1) * n];
        matvec_k(&Matrix::of_stack(w.down_exps, w.fmt.1, e as usize, ff, n), h, d);
        moe_out.iter_mut().zip(d.iter()).for_each(|(o, v)| *o += v * weights[s]);
    }

    // the shared expert, scaled by a sigmoid gate that is one number per token
    let mut h = vec![0f32; ff];
    matvec_q8_0(&w.gate_sh, x, &mut h);
    matvec_q8_0(&w.up_sh, x, &mut up);
    h.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
    let mut shexp = vec![0f32; n];
    matvec_q8_0(&w.down_sh, &h, &mut shexp);
    let gate: f32 = w.gate_inp_sh.iter().zip(x).map(|(a, b)| a * b).sum();
    let gate = 1.0 / (1.0 + (-gate).exp());

    let out = moe_out.iter().zip(&shexp).map(|(m, s)| m + s * gate).collect();
    FfnOut { logits, experts, weights, hidden, down, moe_out, shexp, out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_picks_the_largest_and_normalizes() {
        let mut logits = vec![0f32; 256];
        logits[10] = 3.0;
        logits[200] = 4.0;
        logits[5] = 3.0;
        let (ids, w) = route(&logits, 3);
        assert_eq!(ids, [200, 5, 10]);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(w[0] > w[1] && w[1] == w[2]);
    }
}
