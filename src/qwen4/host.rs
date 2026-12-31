//! The forward pass on the host, one token at a time: slow and plain, the reference for the one on the card.

use crate::forward::{Forward, Step};
use crate::quant::matvec_q8_0;
use crate::qwen4::attn::{self, AttnState};
use crate::qwen4::engram::{self, EngramState};
use crate::qwen4::ffn;
use crate::qwen4::gdn::{self, GdnState};
use crate::qwen4::hc;
use crate::qwen4::model::{AttnWeights, EngramWeights, FfnWeights, GdnWeights, HcWeights, Model};

enum HostMixer<'a> {
    Gdn(GdnWeights<'a>, GdnState),
    Attn(AttnWeights<'a>, AttnState),
}

struct HostLayer<'a> {
    hc_attn: HcWeights<'a>,
    hc_ffn: HcWeights<'a>,
    mixer: HostMixer<'a>,
    ffn: FfnWeights<'a>,
}

/// The forward pass on the host: slow and plain, the reference for the one on the card.
pub struct HostForward<'a> {
    m: &'a Model<'a>,
    layers: Vec<HostLayer<'a>>,
    engram: (EngramWeights<'a>, EngramState),
    head: HcWeights<'a>,
    /// the position of the next token; an image takes fewer positions than it has rows
    pos: u32,
}

/// The positions of row `i` of an image of `nx` columns that starts at position `p0`: in time, by row, by column.
pub fn row_pos(p0: u32, nx: usize, i: usize) -> [u32; 3] {
    [p0, p0 + (i / nx) as u32, p0 + (i % nx) as u32]
}

impl<'a> HostForward<'a> {
    pub fn new(m: &'a Model<'a>) -> Result<HostForward<'a>, String> {
        let hp = &m.hp;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(HostLayer {
                hc_attn: m.hc(&format!("blk.{il}.hc_attn"))?,
                hc_ffn: m.hc(&format!("blk.{il}.hc_ffn"))?,
                mixer: if hp.recurrent[il] { HostMixer::Gdn(m.gdn(il)?, GdnState::new(hp)) } else { HostMixer::Attn(m.attn(il)?, AttnState::new(hp, il)) },
                ffn: m.ffn(il)?,
            });
        }
        Ok(HostForward { m, layers, engram: (m.engram()?, EngramState::new(hp)), head: m.hc("output_hc")?, pos: 0 })
    }

    /// The rows of an image of `nx` by `ny` rows ([nx * ny][n_embd], row after row) in place of token embeddings.
    pub fn image(&mut self, rows: &[f32], nx: usize, ny: usize) -> Result<Vec<Step>, String> {
        let hp = &self.m.hp;
        if !hp.rope_axes || nx == 0 || rows.len() != nx * ny * hp.n_embd {
            return Err("an image's rows do not fit the model".into());
        }
        let p0 = self.pos;
        let steps = rows.chunks_exact(hp.n_embd).enumerate().map(|(i, row)| self.row(row, hp.ple_image, row_pos(p0, nx, i), false)).collect();
        self.pos = p0 + nx.max(ny) as u32;
        steps
    }

    /// One row of n_embd values through the layers; `token` is what the engram takes it for.
    fn row(&mut self, row: &[f32], token: u32, at: [u32; 3], want_logits: bool) -> Result<Step, String> {
        let hp = &self.m.hp;
        let mut res = row.repeat(hp.hc);
        let mut trace = Vec::with_capacity(hp.n_layer);
        for (il, layer) in self.layers.iter_mut().enumerate() {
            if il == hp.ple_layer {
                res = engram::step(hp, &self.engram.0, &mut self.engram.1, token, &res).res;
            }
            let mix = hc::mix(hp, &layer.hc_attn, &res);
            let out = match &mut layer.mixer {
                HostMixer::Gdn(w, st) => gdn::step(hp, w, st, &mix.mixed).out,
                HostMixer::Attn(w, st) => attn::step_at(hp, w, st, &mix.mixed, at).out,
            };
            hc::combine(hp, &mut res, &out, &mix.inject);
            let mix = hc::mix(hp, &layer.hc_ffn, &res);
            let out = ffn::step(hp, &layer.ffn, &mix.mixed).out;
            hc::combine(hp, &mut res, &out, &mix.inject);
            trace.push(res.clone());
        }
        let head = hc::mix(hp, &self.head, &res).mixed;
        let logits = if want_logits {
            let mut y = vec![0f32; hp.n_vocab];
            matvec_q8_0(&self.m.output()?, &head, &mut y);
            Some(y)
        } else {
            None
        };
        Ok(Step { layers: trace, head, logits })
    }
}

impl Forward for HostForward<'_> {
    fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String> {
        let mut row = vec![0f32; self.m.hp.n_embd];
        self.m.tok_embd()?.dequant_row(token as usize, &mut row);
        self.pos += 1;
        self.row(&row, token, [self.pos - 1; 3], want_logits)
    }
}
