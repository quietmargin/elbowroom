//! Mistral 5 Nano's sizes, and its weights as views of the GGUF.

use crate::gguf::{Gguf, Value};
use crate::quant::{Format, Matrix};

const ARCH: &str = "nemochonk";
/// Updates of the recurrent state per token.
pub const UPDATES: usize = 3;
pub struct Sizes {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    /// residual streams
    pub hc: usize,
    pub rms_eps: f64,
    /// of the indexer's layer norms
    pub ln_eps: f64,
    /// per layer: true for a recurrent one, false for attention
    pub recurrent: Vec<bool>,
    /// per layer: width of the plain feed-forward part, 0 where there is none
    pub ff: Vec<usize>,
    /// per layer: width of an expert, 0 where there are none
    pub ff_exp: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_scale: f64,
    /// width of the experts' input and output
    pub latent: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// recurrent layers: heads, width of a key and of a value, taps of the convolution
    pub heads: usize,
    pub key: usize,
    pub value: usize,
    pub taps: usize,
}

/// How a part of a layer writes to the streams: what each stream keeps of itself, and its share of the output.
pub struct Write {
    pub keep: Vec<f32>,
    pub share: Vec<f32>,
}

/// How a part of a layer reads the streams: a weight for each, then an RMS norm.
pub struct Read {
    pub weights: Vec<f32>,
    pub norm: Vec<f32>,
}

pub struct Nano<'a> {
    pub g: &'a Gguf,
    pub s: Sizes,
    /// the file holds the draft block alone, as the last layer: its parts read and write a single stream
    pub is_draft: bool,
}

/// Sizes without the ones at the end: this file names four for every tensor.
fn trimmed(dims: &[u64]) -> &[u64] {
    &dims[..dims.iter().rposition(|d| *d != 1).map_or(0, |i| i + 1)]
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
        let is_draft = g.tensor(&format!("blk.{}.nextn.eh_proj.weight", n_layer.saturating_sub(1))).is_some();
        Ok(Nano { g, s, is_draft })
    }

    pub fn f32s(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "F32" || t.dims.iter().product::<u64>() != n as u64 {
            return Err(format!("{name}: expected F32 with {n} values, found {} {:?}", t.type_name(), t.dims));
        }
        Ok(self.g.data(t).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    pub fn q8(&self, name: &str, n_in: usize, n_out: usize) -> Result<Matrix<'a>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "Q8_0" || trimmed(&t.dims) != [n_in as u64, n_out as u64] {
            return Err(format!("{name}: expected Q8_0 [{n_in}, {n_out}], found {} {:?}", t.type_name(), t.dims));
        }
        Ok(Matrix { data: self.g.data(t), fmt: Format::Q8_0, n_in, n_out })
    }

    pub fn stack(&self, name: &str, n_in: usize, n_out: usize) -> Result<&'a [u8], String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "MXFP4" || trimmed(&t.dims) != [n_in as u64, n_out as u64, self.s.n_expert as u64] {
            return Err(format!("{name}: expected MXFP4 [{n_in}, {n_out}, {}], found {} {:?}", self.s.n_expert, t.type_name(), t.dims));
        }
        Ok(self.g.data(t))
    }

    pub fn write(&self, prefix: &str) -> Result<Write, String> {
        if self.is_draft {
            return Ok(Write { keep: vec![1.0], share: vec![1.0] });
        }
        let hc = self.s.hc;
        let mix = self.f32s(&format!("{prefix}_mix.weight"), hc * hc)?;
        if mix.iter().enumerate().any(|(i, v)| i % (hc + 1) != 0 && *v != 0.0) {
            return Err(format!("{prefix}_mix.weight: a stream takes from another"));
        }
        Ok(Write { keep: (0..hc).map(|i| mix[i * (hc + 1)]).collect(), share: self.f32s(&format!("{prefix}_write.weight"), hc)? })
    }

    pub fn read(&self, weights: &str, norm: &str) -> Result<Read, String> {
        let weights = if self.is_draft { vec![1.0] } else { self.f32s(&format!("{weights}.weight"), self.s.hc)? };
        Ok(Read { weights, norm: self.f32s(&format!("{norm}.weight"), self.s.n_embd)? })
    }
}
