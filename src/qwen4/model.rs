//! The model's weights as typed views of the GGUF, and its hyperparameters.

use crate::gguf::{Gguf, Value};
use crate::quant::{Format, Matrix};

pub struct Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    /// number of parallel residual streams
    pub hc: usize,
    pub hc_rank: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// inner width of a routed expert and of the shared expert
    pub n_ff: usize,
    /// attention: query heads, key/value heads (each serves n_head / n_head_kv query heads), width of a head
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// indexer: heads and width of the query, cells the attention may read per token
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// per layer: cells per indexer block, 0 where the layer has no sparse attention
    pub compress: Vec<usize>,
    /// rotary positions: values of a head that rotate, and the base of the frequencies
    pub rope_dims: usize,
    pub rope_base: f32,
    /// engram: the layer whose input it is added to, tokens per n-gram, table rows gathered per n-gram length,
    /// width of a table row, taps of its convolution, the token that ends a context
    pub ple_layer: usize,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_dim: usize,
    pub ple_conv: usize,
    pub ple_eos: u32,
    /// the token an image's row counts as in the lookup
    pub ple_image: u32,
    /// the rotary pairs go to three positions in turn (in time, by row, by column), which a row of an image needs
    pub rope_axes: bool,
    /// one hash multiplier per token of the n-gram, newest first
    pub ple_mult: Vec<u64>,
    /// per gathered row: where its part of the table starts, and how many rows the part has
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    /// delta-net: width of a head, for keys and for values
    pub gdn_head: usize,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_conv: usize,
    /// true for a delta-net layer, false for a sparse-attention layer
    pub recurrent: Vec<bool>,
}

impl Hparams {
    /// channels of the convolution: q and k (k_heads each) and v (v_heads), all of gdn_head values
    pub fn gdn_channels(&self) -> usize {
        self.gdn_head * (2 * self.gdn_k_heads + self.gdn_v_heads)
    }
    pub fn gdn_inner(&self) -> usize {
        self.gdn_head * self.gdn_v_heads
    }
}

/// The weights of one layer's feed-forward part: 256 routed experts, of which 8 run per token, and one shared expert.
pub struct FfnWeights<'a> {
    /// [n_embd] per expert
    pub router: Vec<f32>,
    /// the formats of the experts' gate and up, and of down: Q8_0 for all, as in the Q6 file's draft block, or Q6_K or
    /// Q5_K each
    pub fmt: (Format, Format),
    /// all experts of the layer, expert after expert: gate and up are [n_embd -> n_ff], down is [n_ff -> n_embd]
    pub gate_exps: &'a [u8],
    pub up_exps: &'a [u8],
    pub down_exps: &'a [u8],
    pub gate_sh: Matrix<'a>,
    pub up_sh: Matrix<'a>,
    pub down_sh: Matrix<'a>,
    /// [n_embd], its product with the input is the shared expert's gate before the sigmoid
    pub gate_inp_sh: Vec<f32>,
}

impl<'a> FfnWeights<'a> {
    pub fn all_experts(&self) -> crate::bank::Experts<'a> {
        [self.gate_exps, self.up_exps, self.down_exps]
    }

    pub fn q8_experts(&self) -> bool {
        self.fmt.0 == Format::Q8_0
    }
}

/// The weights of the engram lookup.
pub struct EngramWeights<'a> {
    /// [ple_dim] per row; the heads' parts one after the other
    pub table: Matrix<'a>,
    /// stored as BF16: [n_embd -> hc * n_embd] and [n_embd -> n_embd]
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    /// [hc * n_embd] each
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// stored as F16: per channel `ple_conv` taps, oldest input first
    pub conv: Vec<f32>,
}

/// The weights of one sparse attention layer.
pub struct AttnWeights<'a> {
    /// [n_embd -> n_head * 2 * head_dim]: per head the query, then its output gate
    pub q: Matrix<'a>,
    /// [n_embd -> n_head_kv * head_dim]
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    /// [n_head * head_dim -> n_embd]
    pub out: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// indexer, stored as BF16: [n_embd -> idx_dim] and [n_embd -> idx_heads * idx_dim], rows one after the other
    pub idx_k: Vec<f32>,
    pub idx_q: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
    pub idx_q_norm: Vec<f32>,
}

/// The weights of one delta-net layer.
pub struct GdnWeights<'a> {
    /// input -> q, k, v (gdn_channels rows), then the output gate z (gdn_inner rows)
    pub qkv_gate: Matrix<'a>,
    /// input -> beta (v_heads rows), then alpha (v_heads rows)
    pub beta_alpha: Matrix<'a>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    /// [gdn_conv taps] per channel
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Matrix<'a>,
}

/// The weights of one hyper-connection mixer. The output head's mixer has no injection rows.
pub struct HcWeights<'a> {
    /// [n_embd * hc], the converter folded it to (1 + w)
    pub norm: Vec<f32>,
    /// rows 0..hc_rank go to the gate, the last hc rows (if present) are the scatter weights
    pub down: Matrix<'a>,
    pub up: Matrix<'a>,
}

pub struct Model<'a> {
    pub g: &'a Gguf,
    pub hp: Hparams,
}

impl<'a> Model<'a> {
    /// Fails for another architecture, or if a hyperparameter the engine needs is missing.
    pub fn new(g: &'a Gguf) -> Result<Model<'a>, String> {
        let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("");
        if arch != "qwen4exp" {
            return Err(format!("unsupported architecture {arch:?}"));
        }
        let int = |key: &str| g.meta.get(&format!("qwen4exp.{key}")).and_then(Value::as_u64).map(|v| v as usize).ok_or(format!("missing qwen4exp.{key}"));
        let eps = match g.meta.get("qwen4exp.attention.layer_norm_rms_epsilon") {
            Some(Value::F64(v)) => *v as f32,
            _ => return Err("missing qwen4exp.attention.layer_norm_rms_epsilon".into()),
        };
        let ints = |key: &str| match g.meta.get(&format!("qwen4exp.{key}")) {
            Some(Value::Ints(v)) => Ok(v.iter().map(|x| *x as u64).collect::<Vec<u64>>()),
            _ => Err(format!("missing qwen4exp.{key}")),
        };
        let ple_layers = ints("ple.layers")?;
        if ple_layers.len() != 1 {
            return Err("expected one engram layer".into());
        }
        let hp = Hparams {
            // block_count includes the MTP block
            n_layer: int("block_count")? - int("nextn_predict_layers")?,
            n_embd: int("embedding_length")?,
            hc: int("hyper_connection.count")?,
            hc_rank: int("hyper_connection.low_rank")?,
            n_vocab: g.tensor("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or("missing token_embd.weight")? as usize,
            rms_eps: eps,
            n_expert: int("expert_count")?,
            n_expert_used: int("expert_used_count")?,
            n_ff: int("expert_feed_forward_length")?,
            n_head: int("attention.head_count")?,
            n_head_kv: int("attention.head_count_kv")?,
            head_dim: int("attention.key_length")?,
            idx_heads: int("attention.indexer.head_count")?,
            idx_dim: int("attention.indexer.key_length")?,
            idx_top_k: int("attention.indexer.top_k")?,
            compress: match g.meta.get("qwen4exp.attention.compress_ratios") {
                Some(Value::Ints(v)) => v.iter().map(|r| *r as usize).collect(),
                _ => return Err("missing qwen4exp.attention.compress_ratios".into()),
            },
            rope_dims: int("rope.dimension_count")?,
            rope_base: match g.meta.get("qwen4exp.rope.freq_base") {
                Some(Value::F64(v)) => *v as f32,
                _ => return Err("missing qwen4exp.rope.freq_base".into()),
            },
            ple_layer: ple_layers[0] as usize,
            ple_ngram: int("ple.ngram_size")?,
            ple_heads_per_ngram: int("ple.heads_per_ngram")?,
            ple_dim: int("embedding_length_per_layer_input")?,
            ple_conv: int("ple.conv_kernel")?,
            ple_eos: int("ple.eos_token_id")? as u32,
            ple_image: match int("ple.image_token_id") {
                Ok(t) if t != 0 => t as u32,
                _ => int("ple.eos_token_id")? as u32,
            },
            // llama.cpp gives pair p to section p % 3 while that section has pairs left
            rope_axes: match g.meta.get("qwen4exp.rope.dimension_sections") {
                Some(Value::Ints(s)) if s.len() >= 3 => (0..int("rope.dimension_count")? / 2).all(|p| (p as i64) < 3 * s[p % 3]),
                _ => false,
            },
            ple_mult: ints("ple.layer_multipliers")?,
            ple_offsets: ints("ple.head_offsets")?,
            ple_vocab: ints("ple.head_vocab_sizes")?,
            gdn_head: int("ssm.state_size")?,
            gdn_k_heads: int("ssm.group_count")?,
            gdn_v_heads: int("ssm.time_step_rank")?,
            gdn_conv: int("ssm.conv_kernel")?,
            recurrent: match g.meta.get("qwen4exp.attention.recurrent_layers") {
                Some(Value::Other(v)) => v.iter().map(|b| b.as_bool().ok_or("bad recurrent_layers")).collect::<Result<_, _>>()?,
                _ => return Err("missing qwen4exp.attention.recurrent_layers".into()),
            },
        };
        if int("expert_shared_feed_forward_length")? != hp.n_ff {
            return Err("the shared expert's width differs from the routed experts'".into());
        }
        if int("attention.value_length")? != hp.head_dim || !hp.n_head.is_multiple_of(hp.n_head_kv) || hp.rope_dims > hp.idx_dim.min(hp.head_dim) {
            return Err("unsupported attention shape".into());
        }
        if hp.compress.len() < hp.n_layer || (0..hp.n_layer).any(|il| !hp.recurrent[il] && hp.compress[il] == 0) {
            return Err("an attention layer without an indexer block size".into());
        }
        let ple_heads = (hp.ple_ngram.max(1) - 1) * hp.ple_heads_per_ngram;
        if hp.ple_ngram < 2 || hp.ple_mult.len() != hp.ple_ngram || hp.ple_offsets.len() != ple_heads || hp.ple_vocab.len() != ple_heads {
            return Err("engram metadata does not fit together".into());
        }
        if ple_heads * hp.ple_dim != hp.n_embd || hp.ple_vocab.contains(&0) || hp.ple_conv < 2 || hp.ple_layer >= hp.n_layer {
            return Err("unsupported engram shape".into());
        }
        if g.tensor("per_layer_token_embd.scale").is_some() {
            return Err("per_layer_token_embd.scale is not supported".into());
        }
        if hp.recurrent.len() < hp.n_layer {
            return Err("recurrent_layers is shorter than the layer count".into());
        }
        Ok(Model { g, hp })
    }

    /// A Q8_0 matrix, left in the file's mapping.
    pub fn q8(&self, name: &str, n_in: usize, n_out: usize) -> Result<Matrix<'a>, String> {
        self.matrix(name, n_in, n_out, &[Format::Q8_0])
    }

    /// A matrix that multiplies Q8_0 activations; the draft block has them in Q6_K or Q5_K in some files.
    fn shared(&self, name: &str, n_in: usize, n_out: usize) -> Result<Matrix<'a>, String> {
        self.matrix(name, n_in, n_out, &[Format::Q8_0, Format::Q6K, Format::Q5K])
    }

    /// A matrix or a table whose rows are looked up, left in the file's mapping. Fails if the format is not one of `allowed`.
    fn matrix(&self, name: &str, n_in: usize, n_out: usize, allowed: &[Format]) -> Result<Matrix<'a>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        match Format::of(t.type_name()).filter(|f| allowed.contains(f)) {
            Some(fmt) if t.dims == [n_in as u64, n_out as u64] => Ok(Matrix { data: self.g.data(t), fmt, n_in, n_out }),
            _ => Err(format!("{name}: expected {allowed:?} [{n_in}, {n_out}], found {} {:?}", t.type_name(), t.dims)),
        }
    }

    /// An F32 tensor of `n` values, copied out of the file.
    pub fn f32s(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "F32" || t.dims.iter().product::<u64>() != n as u64 {
            return Err(format!("{name}: expected F32 with {n} values, found {} {:?}", t.type_name(), t.dims));
        }
        Ok(self.g.data(t).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// A BF16 tensor as f32 values.
    pub fn bf16s(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "BF16" || t.dims.iter().product::<u64>() != n as u64 {
            return Err(format!("{name}: expected BF16 with {n} values, found {} {:?}", t.type_name(), t.dims));
        }
        Ok(self.g.data(t).as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect())
    }

    /// An F16 tensor as f32 values.
    pub fn f16s(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.type_name() != "F16" || t.dims.iter().product::<u64>() != n as u64 {
            return Err(format!("{name}: expected F16 with {n} values, found {} {:?}", t.type_name(), t.dims));
        }
        Ok(self.g.data(t).as_chunks::<2>().0.iter().map(|b| crate::quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
    }

    pub fn engram(&self) -> Result<EngramWeights<'a>, String> {
        let hp = &self.hp;
        let name = |n: &str| format!("blk.{}.{n}", hp.ple_layer);
        let (n, wide) = (hp.n_embd, hp.hc * hp.n_embd);
        let rows = hp.ple_offsets.iter().zip(&hp.ple_vocab).map(|(o, v)| o + v).max().unwrap_or(0);
        let t = self.g.tensor("per_layer_token_embd.weight").ok_or("missing tensor per_layer_token_embd.weight")?;
        if t.dims.len() != 2 || t.dims[0] != hp.ple_dim as u64 || t.dims[1] < rows {
            return Err(format!("per_layer_token_embd.weight: {:?} does not hold {rows} rows of {}", t.dims, hp.ple_dim));
        }
        Ok(EngramWeights {
            table: self.matrix("per_layer_token_embd.weight", hp.ple_dim, t.dims[1] as usize, &[Format::Q8_0, Format::Q5_1, Format::Iq4Nl])?,
            key: self.bf16s(&name("ple_key.weight"), n * wide)?,
            value: self.bf16s(&name("ple_value.weight"), n * n)?,
            norm_key: self.f32s(&name("ple_norm_key.weight"), wide)?,
            norm_query: self.f32s(&name("ple_norm_query.weight"), wide)?,
            norm_conv: self.f32s(&name("ple_norm_conv.weight"), wide)?,
            conv: self.f16s(&name("ple_conv1d.weight"), hp.ple_conv * wide)?,
        })
    }

    pub fn attn(&self, il: usize) -> Result<AttnWeights<'a>, String> {
        let hp = &self.hp;
        let name = |n: &str| format!("blk.{il}.{n}");
        let (n, d) = (hp.n_embd, hp.head_dim);
        Ok(AttnWeights {
            q: self.shared(&name("attn_q.weight"), n, hp.n_head * 2 * d)?,
            k: self.shared(&name("attn_k.weight"), n, hp.n_head_kv * d)?,
            v: self.shared(&name("attn_v.weight"), n, hp.n_head_kv * d)?,
            out: self.shared(&name("attn_output.weight"), hp.n_head * d, n)?,
            q_norm: self.f32s(&name("attn_q_norm.weight"), d)?,
            k_norm: self.f32s(&name("attn_k_norm.weight"), d)?,
            idx_k: self.bf16s(&name("indexer.k_proj.weight"), n * hp.idx_dim)?,
            idx_q: self.bf16s(&name("indexer.q_proj.weight"), n * hp.idx_heads * hp.idx_dim)?,
            idx_k_norm: self.f32s(&name("indexer.k_norm.weight"), hp.idx_dim)?,
            idx_q_norm: self.f32s(&name("indexer.q_norm.weight"), hp.idx_dim)?,
        })
    }

    /// `prefix` is "blk.<il>.hc_attn", "blk.<il>.hc_ffn", "output_hc" or, for the draft block, one that ends in "nextn.hc_head".
    pub fn hc(&self, prefix: &str) -> Result<HcWeights<'a>, String> {
        let hp = &self.hp;
        let wide = hp.n_embd * hp.hc;
        // a head's mixer writes nothing back to the streams, so it has no scatter rows
        let down = if prefix == "output_hc" || prefix.ends_with("nextn.hc_head") {
            self.shared(&format!("{prefix}_down.weight"), wide, hp.hc_rank)?
        } else {
            self.shared(&format!("{prefix}_down_inject.weight"), wide, hp.hc_rank + hp.hc)?
        };
        Ok(HcWeights { norm: self.f32s(&format!("{prefix}_norm.weight"), wide)?, down, up: self.shared(&format!("{prefix}_up.weight"), hp.hc_rank, wide)? })
    }

    pub fn gdn(&self, il: usize) -> Result<GdnWeights<'a>, String> {
        let hp = &self.hp;
        let name = |n: &str| format!("blk.{il}.{n}");
        Ok(GdnWeights {
            qkv_gate: self.q8(&name("attn_qkv_gate.weight"), hp.n_embd, hp.gdn_channels() + hp.gdn_inner())?,
            beta_alpha: self.q8(&name("ssm_beta_alpha.weight"), hp.n_embd, 2 * hp.gdn_v_heads)?,
            dt_bias: self.f32s(&name("ssm_dt.bias"), hp.gdn_v_heads)?,
            a: self.f32s(&name("ssm_a"), hp.gdn_v_heads)?,
            conv: self.f32s(&name("ssm_conv1d.weight"), hp.gdn_conv * hp.gdn_channels())?,
            norm: self.f32s(&name("ssm_norm.weight"), hp.gdn_head)?,
            out: self.q8(&name("ssm_out.weight"), hp.gdn_inner(), hp.n_embd)?,
        })
    }

    /// The data and format of a stack of `n_expert` matrices [n_in -> n_out].
    fn stack(&self, name: &str, n_in: usize, n_out: usize) -> Result<(&'a [u8], Format), String> {
        let t = self.g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let dims = [n_in as u64, n_out as u64, self.hp.n_expert as u64];
        match Format::of(t.type_name()) {
            Some(fmt @ (Format::Q8_0 | Format::Q6K | Format::Q5K | Format::Q4K)) if t.dims == dims => Ok((self.g.data(t), fmt)),
            _ => Err(format!("{name}: expected Q8_0, Q6_K, Q5_K or Q4_K {dims:?}, found {} {:?}", t.type_name(), t.dims)),
        }
    }

    /// The three expert stacks of a layer (gate, up, down) and their formats, see `FfnWeights::fmt`.
    fn experts(&self, il: usize) -> Result<([&'a [u8]; 3], (Format, Format)), String> {
        let hp = &self.hp;
        let name = |n: &str| format!("blk.{il}.ffn_{n}_exps.weight");
        let (gate, fmt) = self.stack(&name("gate"), hp.n_embd, hp.n_ff)?;
        let (up, fmt_up) = self.stack(&name("up"), hp.n_embd, hp.n_ff)?;
        let (down, fmt_down) = self.stack(&name("down"), hp.n_ff, hp.n_embd)?;
        use Format::{Q4K, Q5K, Q6K, Q8_0};
        let kernels = matches!((fmt, fmt_down), (Q8_0, Q8_0) | (Q6K, Q6K) | (Q5K | Q4K, Q6K | Q5K));
        if fmt_up != fmt || !kernels {
            return Err(format!("layer {il}: no kernels for experts in {fmt:?}, {fmt_up:?} and {fmt_down:?}"));
        }
        Ok(([gate, up, down], (fmt, fmt_down)))
    }

    /// Bytes of one expert's gate (or up) matrix and of its down matrix, in layer `il`.
    pub fn expert_bytes(&self, il: usize) -> Result<(usize, usize), String> {
        let (hp, (fmt, fmt_down)) = (&self.hp, self.experts(il)?.1);
        Ok((hp.n_ff * fmt.bytes(hp.n_embd), hp.n_embd * fmt_down.bytes(hp.n_ff)))
    }

    /// Bytes of one expert of each trunk layer.
    pub fn slot_bytes(&self) -> Result<Vec<usize>, String> {
        (0..self.hp.n_layer).map(|il| self.expert_bytes(il).map(|(gate, down)| 2 * gate + down)).collect()
    }

    pub fn ffn(&self, il: usize) -> Result<FfnWeights<'a>, String> {
        let hp = &self.hp;
        let name = |n: &str| format!("blk.{il}.{n}");
        let ([gate_exps, up_exps, down_exps], fmt) = self.experts(il)?;
        Ok(FfnWeights {
            router: self.f32s(&name("ffn_gate_inp.weight"), hp.n_embd * hp.n_expert)?,
            fmt,
            gate_exps,
            up_exps,
            down_exps,
            gate_sh: self.shared(&name("ffn_gate_shexp.weight"), hp.n_embd, hp.n_ff)?,
            up_sh: self.shared(&name("ffn_up_shexp.weight"), hp.n_embd, hp.n_ff)?,
            down_sh: self.shared(&name("ffn_down_shexp.weight"), hp.n_ff, hp.n_embd)?,
            gate_inp_sh: self.f32s(&name("ffn_gate_inp_shexp.weight"), hp.n_embd)?,
        })
    }

    /// The weights of the draft block's input: eh_proj [2 n_embd -> n_embd], enorm [n_embd], hnorm [hc n_embd].
    pub fn mtp_input(&self) -> Result<(Matrix<'a>, Vec<f32>, Vec<f32>), String> {
        let hp = &self.hp;
        let name = |n: &str| format!("blk.{}.nextn.{n}.weight", hp.n_layer);
        Ok((self.shared(&name("eh_proj"), 2 * hp.n_embd, hp.n_embd)?, self.f32s(&name("enorm"), hp.n_embd)?, self.f32s(&name("hnorm"), hp.hc * hp.n_embd)?))
    }

    pub fn tok_embd(&self) -> Result<Matrix<'a>, String> {
        self.matrix("token_embd.weight", self.hp.n_embd, self.hp.n_vocab, &[Format::Q8_0, Format::Q6K])
    }

    pub fn output(&self) -> Result<Matrix<'a>, String> {
        self.q8("output.weight", self.hp.n_embd, self.hp.n_vocab)
    }
}
