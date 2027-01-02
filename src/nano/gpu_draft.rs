//! The draft block on the card: one attention layer with experts that reads a token and what the trunk made of the token
//! before it, and guesses the token after. Its parts work on a single stream. They go through the kernel for three with
//! weights that leave the other two out, so the block has no kernel of its own.

use super::forward::Shared;
use crate::bank::ExpertBank;
use crate::draft_list::DraftList;
use crate::forward::ROW;
use crate::hip::{regroup, DevBuf, Gpu, Kernel, NS_STREAMS, NS_WEIGHTS, NS_WIDTH, WIDE_MAX};
use crate::nano::gpu_attention::{AttnWeights, GpuAttention};
use crate::nano::gpu_ffn::{FfnWeights, GpuFfn};
use crate::nano::gpu_streams::{GpuStreams, Table};
use crate::nano::model::Nano;
use crate::ram::RamExperts;
use std::cell::RefCell;
use std::rc::Rc;

/// A round's guesses end before the one at which the product of their shares falls below this. Fixed rounds of three would
/// slow down prose, see docs/FINDINGS.md.
const SURE: f32 = 0.6;
/// A logit so far below the best one adds nothing to the sum of the shares that matters here.
const FAR: f32 = 20.0;

pub struct GpuDraft<'a> {
    /// gains for the token's row, then for the output before it
    gains: DevBuf<f32>,
    join: DevBuf<u8>,
    pub attn: GpuAttention,
    ffn: GpuFfn<'a>,
    /// of the inputs of attention, the routed experts, the shared expert and the output matrix
    norms: [DevBuf<f32>; 4],
    /// of every pass: only the first stream counts
    one: DevBuf<f32>,
    eps: f32,
    k_pass: Kernel,
    k_cat: Kernel,
    k_norm: Kernel,
    k_quant: Kernel,
    k_mv_rows: Kernel,
    rows: DevBuf<f32>,
    pairs: DevBuf<f32>,
    normed: DevBuf<f32>,
    pairs_q: (DevBuf<i8>, DevBuf<f32>),
    /// [1 + WIDE_MAX][NS_WIDTH]: the trunk's input of the output matrix at the last tokens; row `last` is that of the newest
    heads: DevBuf<f32>,
    last: usize,
    pub list: DraftList,
    /// what the list has past the first tokens, for the card
    more: crate::hip::Shared<i32>,
    pub sure: f32,
}

/// What the block left, for a kept copy.
pub struct DraftKept {
    head: Vec<f32>,
    list: crate::draft_list::Mark,
}

/// All the block holds of a text but its rows, for a saved conversation.
pub struct DraftSaved {
    head: Vec<f32>,
    list: crate::draft_list::SavedList,
}

/// One guess, the chance the block gives it among the tokens of its list, and the experts it used.
pub struct Guess {
    pub token: u32,
    pub share: f32,
    pub experts: Vec<u32>,
}

impl<'a> GpuDraft<'a> {
    /// `m`: the block's own file. `cap`: tokens its attention caches have room for at first. `place`: its number among the
    /// layers with experts, of which the trunk's come first; `bank` holds them all.
    pub fn new(gpu: &Gpu, m: &Nano<'a>, cap: usize, place: usize, bank: Rc<RefCell<ExpertBank>>) -> Result<GpuDraft<'a>, String> {
        let (s, il, n) = (&m.s, m.s.n_layer - 1, NS_WIDTH);
        if !m.is_draft || s.recurrent[il] || s.ff_exp[il] == 0 || s.n_embd != n {
            return Err("not a file with a draft block this pass knows".into());
        }
        let norm = |t: &str| m.f32s(&format!("blk.{il}.{t}.weight"), n);
        let mut one = [0f32; NS_WEIGHTS];
        one.iter_mut().step_by(NS_STREAMS).for_each(|w| *w = 1.0);
        Ok(GpuDraft {
            gains: gpu.upload(&[norm("nextn.enorm")?, norm("nextn.hnorm")?].concat())?,
            join: gpu.upload(&regroup(&[&m.q8(&format!("blk.{il}.nextn.eh_proj.weight"), 2 * n, n)?]))?,
            attn: GpuAttention::new(gpu, &AttnWeights::of(m, il)?, cap)?,
            ffn: GpuFfn::new(gpu, &FfnWeights::of(m, il)?, place, bank)?,
            norms: [
                gpu.upload(&norm("attn_norm")?)?,
                gpu.upload(&norm("ffn_pre_exp_norm")?)?,
                gpu.upload(&norm("ffn_norm")?)?,
                gpu.upload(&norm("nextn.shared_head_norm")?)?,
            ],
            one: gpu.upload(&one)?,
            eps: s.rms_eps as f32,
            k_pass: gpu.kernel("elb_ns_pass")?,
            k_cat: gpu.kernel("elb_cat2")?,
            k_norm: gpu.kernel("elb_hc_norm")?,
            k_quant: gpu.kernel("elb_quant_q8_0")?,
            k_mv_rows: gpu.kernel("elb_mv_q8_0_rows")?,
            rows: gpu.alloc(WIDE_MAX * n)?,
            pairs: gpu.alloc(WIDE_MAX * 2 * n)?,
            normed: gpu.alloc(WIDE_MAX * 2 * n)?,
            pairs_q: (gpu.alloc(WIDE_MAX * 2 * n)?, gpu.alloc(WIDE_MAX * 2 * n / 32)?),
            heads: gpu.alloc((1 + WIDE_MAX) * n)?,
            last: 0,
            list: DraftList::whole(),
            more: gpu.shared(s.n_vocab)?,
            sure: std::env::var("ELBOW_DRAFT_SURE").ok().and_then(|v| v.parse().ok()).unwrap_or(SURE),
        })
    }

    /// The stream of each token from its row of the table and `before`, [tokens][NS_WIDTH]; then the inputs of attention and
    /// of the routed experts, in `w.x` and `w.routed`.
    fn enter(&self, gpu: &Gpu, streams: &GpuStreams, table: &Table, tokens: &[u32], before: &DevBuf<f32>, w: &Shared) -> Result<(), String> {
        let (t, n) = (tokens.len(), NS_WIDTH);
        let (rows, pairs, normed) = (self.rows.slice(0, t * n), self.pairs.slice(0, 2 * t * n), self.normed.slice(0, 2 * t * n));
        streams.embd_in(gpu, table, tokens, &w.ids, 1, &rows)?;
        gpu.cat2(&self.k_cat, &rows, before, n, &pairs)?;
        gpu.hc_norm(&self.k_norm, &pairs, &self.gains, n, self.eps, &normed, None)?;
        let (q, d) = &self.pairs_q;
        gpu.quant_q8_0(&self.k_quant, &normed, 2 * t * n, q, d)?;
        let res = w.res.slice(0, t * NS_STREAMS * n);
        gpu.mvg_q8_0(&self.join, 2 * n, n, q, d, &res, 1.0, 0, t, 2 * n, NS_STREAMS * n)?;
        gpu.ns_pass(&self.k_pass, &res, None, &self.one, self.eps, (&self.norms[0], &w.x), Some((&self.norms[1], &w.routed)))
    }

    /// Takes the trunk's newest tokens, whose inputs of the output matrix are in `w.x`, without guessing. `first`: the text
    /// starts with them. Its first token has no output before it, so the block never sees that one.
    pub(super) fn see(&mut self, gpu: &Gpu, streams: &GpuStreams, table: &Table, tokens: &[u32], first: bool, w: &Shared) -> Result<(), String> {
        let (t, n, skip) = (tokens.len(), NS_WIDTH, usize::from(first));
        if t == 0 || t > WIDE_MAX {
            return Err(format!("the draft block takes 1 to {WIDE_MAX} tokens"));
        }
        if self.last > 0 {
            gpu.copy(&self.heads.slice(self.last * n, n), &self.heads.slice(0, n))?;
        }
        gpu.copy(&w.x.x.slice(0, t * n), &self.heads.slice(n, t * n))?;
        self.last = t;
        if t > skip {
            self.enter(gpu, streams, table, &tokens[skip..], &self.heads.slice(skip * n, (t - skip) * n), w)?;
            self.attn.leave(gpu, &w.k_attn, &w.x, t - skip, &w.attn)?;
        }
        tokens.iter().filter(|t| **t & ROW == 0).for_each(|t| self.list.see(*t));
        Ok(())
    }

    /// Up to `depth` guesses after `token`, which the trunk has not seen yet. The last one may be one the block is not sure
    /// enough of, see `sure`. The block's input of the output matrix at the last guess stays in `w.x`.
    pub(super) fn guess(
        &mut self,
        gpu: &Gpu,
        streams: &GpuStreams,
        table: &Table,
        token: u32,
        depth: usize,
        w: &Shared,
        mut ram: Option<&mut RamExperts>,
    ) -> Result<Vec<Guess>, String> {
        let (n, held) = (NS_WIDTH, self.attn.len());
        let res = w.res.slice(0, NS_STREAMS * n);
        let mut before = self.heads.slice(self.last * n, n);
        let (mut token, mut chance, mut out) = (token, 1f32, Vec::with_capacity(depth));
        while out.len() < depth && chance >= self.sure {
            self.enter(gpu, streams, table, &[token], &before, w)?;
            let made = self.attn.run(gpu, &w.k_attn, &w.x, 1, &w.attn)?;
            gpu.ns_pass(&self.k_pass, &res, Some(&made), &self.one, self.eps, (&self.norms[2], &w.x), None)?;
            let (made, experts) = self.ffn.run(gpu, &w.k_ffn, &w.x, &w.routed, 1, &w.experts, ram.as_deref_mut())?;
            gpu.ns_pass(&self.k_pass, &res, Some(&made), &self.one, self.eps, (&self.norms[3], &w.x), None)?;
            let (t, share) = self.pick(gpu, streams, w)?;
            out.push(Guess { token: t, share, experts });
            chance *= share;
            token = t;
            // the next guess reads the block's own output
            before = w.x.x.slice(0, n);
        }
        // the trunk's tokens take the places of the guesses
        self.attn.truncate(held);
        Ok(out)
    }

    /// The best token of the list and its share among them.
    fn pick(&mut self, gpu: &Gpu, streams: &GpuStreams, w: &Shared) -> Result<(u32, f32), String> {
        let n_vocab = streams.n_vocab();
        let first = if self.list.first() == 0 { n_vocab } else { self.list.first().min(n_vocab) };
        streams.first_logits(gpu, &w.x, first, &w.logits)?;
        let (more, changed) = self.list.more();
        if !more.is_empty() {
            if changed {
                // no kernel that reads the list is running: every call ends with a wait
                self.more.write(&more.iter().map(|t| *t as i32).collect::<Vec<_>>());
            }
            streams.some_logits(gpu, &self.k_mv_rows, &w.x, &self.more.dev(), more.len(), &w.logits.slice(first, more.len()))?;
        }
        gpu.sync()?;
        let got = gpu.download(&w.logits.slice(0, first + more.len()))?;
        let a = crate::generate::top2(&got).0;
        let sum: f32 = got.iter().filter(|l| **l > a.1 - FAR).map(|l| (l - a.1).exp()).sum();
        let at = a.0 as usize;
        Ok((if at < first { a.0 } else { more[at - first] }, 1.0 / sum))
    }

    /// The trunk took back its last `n` tokens and has `held` left.
    pub fn back(&mut self, n: usize, held: usize) {
        self.last -= n.min(self.last);
        self.attn.truncate(held.saturating_sub(1));
    }

    pub fn reset(&mut self) {
        self.last = 0;
        self.attn.truncate(0);
        self.list.reset();
    }

    /// The trunk's inputs of the output matrix at the `t` tokens of the last step.
    pub fn heads(&self, t: usize) -> DevBuf<f32> {
        self.heads.slice((self.last + 1 - t) * NS_WIDTH, t * NS_WIDTH)
    }

    /// The caller has waited for the card. The rows in the attention caches stay where they are.
    pub fn keep(&self, gpu: &Gpu) -> Result<DraftKept, String> {
        Ok(DraftKept { head: gpu.download(&self.heads(1))?, list: self.list.mark() })
    }

    /// The caller has waited for the card, and saves the rows itself.
    pub fn save(&self, gpu: &Gpu) -> Result<DraftSaved, String> {
        Ok(DraftSaved { head: gpu.download(&self.heads(1))?, list: self.list.save() })
    }

    /// Back to a saved conversation, whose rows the caller loads.
    pub fn load(&mut self, gpu: &Gpu, s: &DraftSaved) -> Result<(), String> {
        gpu.put(&self.heads, &s.head)?;
        self.last = 0;
        self.list.load(&s.list);
        Ok(())
    }

    /// Whether `k` can be of the text so far.
    pub fn holds(&self, k: &DraftKept) -> bool {
        self.list.holds(&k.list)
    }

    /// Back to a kept copy, made when the trunk held `held` tokens. The caller has asked `holds`.
    pub fn restore(&mut self, gpu: &Gpu, k: &DraftKept, held: usize) -> Result<(), String> {
        gpu.put(&self.heads, &k.head)?;
        self.last = 0;
        self.attn.truncate(held.saturating_sub(1));
        self.list.back(&k.list);
        Ok(())
    }
}
