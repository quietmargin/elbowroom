//! The whole forward pass for one token of one sequence: embedding, the engram lookup, 40 layers of
//! (mix, attention or delta-net, combine, mix, experts, combine), the output mixer and the logits.
//! Mirrors the graph constructor in llama.cpp's src/models/qwen4exp.cpp.
//!
//! Both versions chain the pieces the checks cover. The GPU version keeps its values on the device. Per token
//! the host uploads the engram's table rows, reads each layer's expert choice back to fill the expert bank,
//! picks the attention cells once a sequence is past the cell limit, and downloads the logits when asked.

use crate::attn::{self, AttnState};
use crate::bank::Banks;
use crate::engram::{self, EngramState};
use crate::ffn;
use crate::gdn::{self, GdnState};
use crate::gguf::Gguf;
use crate::give_back::{GiveBack, Look, Rule, LOOK_EVERY};
use crate::gpu_attn::{AttnKernels, AttnWide, GpuAttn};
use crate::gpu_engram::{EngramKernels, GpuEngram};
use crate::gpu_ffn::{FfnKernels, FfnWide, GpuFfn};
use crate::gpu_gdn::{GdnKernels, GdnWide, GpuGdn};
use crate::gpu_hc::{GpuHc, ROW};
use crate::gpu_vision::GpuVision;
use crate::hc;
use crate::hip::{DevBuf, Gpu, LayerOut, T_MAX, WIDE_MAX};
use crate::model::{AttnWeights, EngramWeights, FfnWeights, GdnWeights, HcWeights, Model};
use crate::quant::matvec_q8_0;
use crate::vision::Vision;

/// What one token produced.
pub struct Step {
    /// the residual streams after each layer; empty when the pass was not asked to trace
    pub layers: Vec<Vec<f32>>,
    /// the output mixer's result, the input of the vocabulary projection
    pub head: Vec<f32>,
    pub logits: Option<Vec<f32>>,
}

/// One sequence, token by token: each step goes on from the one before.
pub trait Forward {
    /// Runs one token. The logits cost a product with the whole vocabulary, so they are optional.
    fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String>;
}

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

enum GpuMixer {
    Gdn(GpuGdn),
    Attn(GpuAttn),
}

/// The draft block: one sparse attention layer with its own caches and experts. It reads a token and the
/// streams of the position before it, and predicts the token after.
struct GpuMtp<'a> {
    attn: GpuAttn,
    ffn: GpuFfn<'a>,
    /// the block's streams, which the next draft step reads
    res: DevBuf<f32>,
}

impl GpuMtp<'_> {
    /// Tokens through the block. `hs`: per token the streams of the position before.
    /// `full`: also the experts, and the mix for the head; without them the call only leaves the tokens' rows in
    /// the attention caches.
    fn block(
        &mut self,
        hc: &mut GpuHc,
        k_attn: &AttnKernels,
        k_ffn: &FfnKernels,
        m: &Model,
        tokens: &[u32],
        hs: &[DevBuf<f32>],
        full: bool,
    ) -> Result<(), String> {
        let (il, t) = (m.hp.n_layer, tokens.len());
        hc.mtp_input_dev(tokens, hs, &self.res)?;
        hc.mix_dev(&format!("blk.{il}.hc_attn"), &self.res, t)?;
        let out = self.attn.run(hc.gpu(), k_attn, m, &hc.mixed(t), Some(&hc.mixed_q(t)), t, false)?.0;
        if full {
            hc.combine_mix_dev(&self.res, &LayerOut::Sum(out), &format!("blk.{il}.hc_ffn"), t)?;
            let out = self.ffn.run_parts(hc.gpu(), k_ffn, m, &hc.mixed(t), Some(&hc.mixed_q(t)), t)?.0;
            // the head's mix follows every full pass
            hc.combine_mix_dev(&self.res, &out, &format!("blk.{il}.nextn.hc_head"), t)?;
        } else {
            hc.combine_dev(&self.res, &out)?;
        }
        Ok(())
    }
}

/// The forward pass on the card. It holds one sequence, which `rollback` and `reset` can shorten.
pub struct GpuForward<'a> {
    m: &'a Model<'a>,
    hc: GpuHc<'a>,
    k_gdn: GdnKernels,
    k_attn: AttnKernels,
    k_ffn: FfnKernels,
    k_engram: EngramKernels,
    mixers: Vec<GpuMixer>,
    ffn: Vec<GpuFfn<'a>>,
    /// where the experts of the trunk layers are on the device
    banks: Banks,
    engram: GpuEngram<'a>,
    /// the residual streams of the last step and of the one before, [T_MAX][hc][n_embd] each; a step writes the
    /// buffer the last one did not
    res: [DevBuf<f32>; 2],
    /// which of the two the last step wrote, and its last token that still counts
    cur: usize,
    last: usize,
    /// a third buffer for the one layer that cannot work in place
    res_alt: DevBuf<f32>,
    /// the delta-net layers' buffers for a wide step; with them the buffers above hold `WIDE_MAX` tokens
    gdn_wide: Option<GdnWide>,
    /// the expert layers' buffers for a wide step, if the bank can fetch for one
    ffn_wide: Option<FfnWide>,
    /// the attention layers' buffers for a wide step; made anew when the draft block is loaded after them
    attn_wide: Option<AttnWide>,
    /// tokens taken so far, and how many of the last ones can still be taken back
    n: usize,
    undo: usize,
    /// The positions of every cell, [cells][3] (in time, by row, by column), from the first image on: after an
    /// image a cell's position is not its index. Every attention layer has a view of it.
    pos: Option<DevBuf<i32>>,
    /// cells so far minus positions so far
    shift: usize,
    /// columns of the image being read, and its first position
    image_nx: usize,
    image_p0: u32,
    /// download the streams after every layer, for a check
    pub trace: bool,
    /// with `trace`: the streams of all tokens of a step of more than one, layer after layer
    pub trace_rows: Vec<Vec<f32>>,
    mtp: Option<GpuMtp<'a>>,
    elastic: Option<Elastic>,
    /// a draft picks among the first tokens of the vocabulary, this many, and the tokens seen so far; 0 for all
    draft_vocab: usize,
    /// the most tokens of a wide step, and the experts such a step holds outside the bank at a time
    wide_cap: usize,
    wide_scratch: usize,
    /// the most tokens of a read that goes layer by layer
    long_cap: usize,
    /// the tokens seen so far that are past the first `draft_vocab`, in order of first sight
    seen_more: Vec<u32>,
    seen: std::collections::HashSet<u32>,
    seen_changed: bool,
}

/// Experts a wide step can hold outside the bank at a time, see `GpuFfn::run_wide`.
const WIDE_SCRATCH: usize = 128;

/// Scratch slots a long read with elastic memory has beyond the experts of a layer the bank has no slot for.
const SCRATCH_SPARE: usize = 4;

/// Tokens a layer's experts take at a time in a long read with elastic memory, if the bank has the room to give.
const FFN_STEP: usize = 8192;

/// Tokens of a read that goes layer by layer; their streams take 32 KiB each while it runs.
pub const LONG_MAX: usize = 16384;

/// Tokens the attention caches grow by.
const CTX_STEP: usize = 4096;

/// The attention caches start small and grow with the context; the expert bank takes the device memory they
/// leave under `budget` and gives it back as they grow.
struct Elastic {
    /// the most bytes of device buffers, see `hip::allocated`
    limit: usize,
    /// what the bank goes by: `limit`, or less while other programs need card memory, see `give_back`
    budget: usize,
    sharing: Option<Sharing>,
    max_ctx: usize,
    /// bytes of device buffers when the bank last got the slots the budget allows; 0 for not yet
    settled: usize,
}

impl Elastic {
    /// The bytes of device buffers to stay within when `need` more are wanted: the budget, or more if the bank
    /// would be left with fewer than `LEAST_SLOTS`, but never more than the limit.
    fn target(&self, banks: &Banks, need: usize) -> usize {
        let fixed = crate::hip::allocated().saturating_sub(banks.bytes());
        self.budget.max(fixed + need + LEAST_SLOTS * banks.chunk_bytes()).min(self.limit)
    }

    /// The bank gives up slots until `need` more bytes fit. False if they do not even then.
    fn make_room(&self, banks: &Banks, gpu: &Gpu, need: usize) -> Result<bool, String> {
        let target = self.target(banks, need);
        while crate::hip::allocated() + need > target && banks.drop_chunk(gpu)? {}
        Ok(crate::hip::allocated() + need <= self.limit)
    }

    /// Looks at what other programs need, if it is time to. True if the budget is another one now.
    fn look(&mut self) -> bool {
        let limit = self.limit;
        let Some(budget) = self.sharing.as_mut().and_then(|s| s.look(limit)) else { return false };
        std::mem::replace(&mut self.budget, budget) != budget
    }

    /// With ELBOW_MEM set: a line when the bank had `before` slots per layer and has `now`.
    fn report(&self, before: usize, now: usize) {
        if before != now && std::env::var_os("ELBOW_MEM").is_some() {
            println!("card memory: {} MiB for buffers, {} in use; {before} -> {now} slots per layer", self.budget >> 20, crate::hip::allocated() >> 20);
        }
    }
}

/// Slots per layer the bank keeps when other programs need card memory.
const LEAST_SLOTS: usize = 32;

/// Card memory given back to other programs, see `GpuForward::share_card`.
struct Sharing {
    rule: GiveBack,
    start: std::time::Instant,
    /// when the card was last looked at
    looked: Option<std::time::Instant>,
    /// ELBOW_BUDGET_JUMPS=<seed>: another size at every chance to look, whatever the card holds, for a check:
    /// where the experts are must not change a bit
    jumps: Option<u64>,
}

impl Sharing {
    /// The bytes the engine may take now, if it is time for another look.
    fn look(&mut self, limit: usize) -> Option<usize> {
        if let Some(x) = &mut self.jumps {
            // xorshift
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            return Some(limit - *x as usize % (limit / 2).max(1));
        }
        if self.looked.is_some_and(|t| t.elapsed() < LOOK_EVERY) {
            return None;
        }
        self.looked = Some(std::time::Instant::now());
        Some(self.rule.look(Look { at: self.start.elapsed(), card_used: crate::hip::card_used()?, engine: crate::hip::allocated() }))
    }
}

/// What `GpuForward::keep` copies.
pub struct Kept {
    /// tokens taken
    n: usize,
    shift: usize,
    /// whether cells had positions of their own
    placed: bool,
    engram: usize,
    seen_more: usize,
    /// the delta-net layers' carried state and the lookup's, buffer by buffer
    state: Vec<Vec<f32>>,
    /// the streams of the last token
    h_last: Vec<f32>,
}

impl Kept {
    pub fn n(&self) -> usize {
        self.n
    }
}

impl<'a> GpuForward<'a> {
    /// `n_ctx`: tokens the attention caches hold. `n_slots`: experts kept on the device, per layer on average.
    /// `pin`: keep the experts in page-locked host memory (as large as all of them), so the device fetches misses itself.
    pub fn new(m: &'a Model<'a>, n_ctx: usize, n_slots: usize, pin: bool) -> Result<GpuForward<'a>, String> {
        GpuForward::build(m, n_ctx, n_slots, pin, None)
    }

    /// As `new`, but with as many slots as fit in `budget` bytes of device buffers next to the context so far.
    /// `n_ctx` is the most tokens the context may reach.
    pub fn new_elastic(m: &'a Model<'a>, n_ctx: usize, budget: usize, pin: bool) -> Result<GpuForward<'a>, String> {
        GpuForward::build(m, n_ctx, 1, pin, Some(budget))
    }

    fn build(m: &'a Model<'a>, n_ctx: usize, n_slots: usize, pin: bool, budget: Option<usize>) -> Result<GpuForward<'a>, String> {
        let hp = &m.hp;
        let cap = if budget.is_some() { n_ctx.min(CTX_STEP) } else { n_ctx };
        let mut hc = GpuHc::new(m)?;
        if budget.is_some() {
            // not at the first logits, when the bank has taken what is left
            hc.load_output()?;
        }
        let gpu = hc.gpu();
        let mut mixers = Vec::with_capacity(hp.n_layer);
        let mut ffn = Vec::with_capacity(hp.n_layer);
        let banks = Banks::new(gpu, &m.slot_bytes()?, n_slots, hp.n_expert, T_MAX * hp.n_expert_used, pin, budget.is_some())?;
        for il in 0..hp.n_layer {
            mixers.push(if hp.recurrent[il] { GpuMixer::Gdn(GpuGdn::new(gpu, m, il)?) } else { GpuMixer::Attn(GpuAttn::new(gpu, m, il, cap, n_ctx)?) });
            ffn.push(GpuFfn::with_bank(gpu, m, il, banks.of(il))?);
        }
        if pin {
            let layers: Vec<_> = ffn.iter().map(|f| f.weights()).collect();
            // held twice, the experts would push the engram table and other programs out of memory
            let keep = std::env::var_os("ELBOW_KEEP_FILE").is_some();
            banks.pin_all(gpu, &layers, |part| {
                if !keep {
                    m.g.release(part)
                }
            })?;
        }
        let wide = T_MAX * hp.hc * hp.n_embd;
        let res = [gpu.alloc(wide)?, gpu.alloc(wide)?];
        // before the first token the draft block reads zeros
        gpu.zero(&res[0])?;
        Ok(GpuForward {
            m,
            k_gdn: GdnKernels::new(gpu, m)?,
            k_attn: AttnKernels::new(gpu, m)?,
            k_ffn: FfnKernels::new(gpu, m)?,
            k_engram: EngramKernels::new(gpu)?,
            mixers,
            ffn,
            banks,
            engram: GpuEngram::new(gpu, m)?,
            res,
            cur: 0,
            last: 0,
            res_alt: gpu.alloc(wide)?,
            gdn_wide: None,
            ffn_wide: None,
            attn_wide: None,
            n: 0,
            undo: 0,
            pos: None,
            shift: 0,
            image_nx: 0,
            image_p0: 0,
            trace: false,
            trace_rows: Vec::new(),
            mtp: None,
            elastic: budget.map(|budget| Elastic { limit: budget, budget, sharing: None, max_ctx: n_ctx, settled: 0 }),
            draft_vocab: 0,
            wide_cap: WIDE_MAX,
            wide_scratch: WIDE_SCRATCH,
            long_cap: LONG_MAX,
            seen_more: Vec::new(),
            seen: Default::default(),
            seen_changed: true,
            hc,
        })
    }

    /// Drafts pick among the first `n` tokens of the vocabulary and the tokens seen since the last `reset`,
    /// and do not read the rest of the output matrix; 0 for the whole vocabulary. Set it before the first token.
    /// The trunk checks every draft with the whole vocabulary, so this changes how many drafts hold, not the text.
    pub fn set_draft_vocab(&mut self, n: usize) {
        self.draft_vocab = n;
    }

    /// Gives the next `t` cells their positions, if a cell's position is no longer its index: the cells of
    /// `tokens`, or text if `tokens` is empty. Before the first image nothing is kept and nothing is written.
    fn place(&mut self, tokens: &[u32], t: usize) -> Result<(), String> {
        let image = tokens.first().is_some_and(|id| id & ROW != 0);
        if self.pos.is_none() && !image {
            return Ok(());
        }
        let need = 3 * (self.n + t + 2 * T_MAX);
        if self.pos.as_ref().is_none_or(|p| p.len() < need) {
            let gpu = self.hc.gpu();
            // the kernels launched so far read the old table
            gpu.sync()?;
            let caps = self.mixers.iter().filter_map(|l| if let GpuMixer::Attn(l) = l { Some(l.cap()) } else { None });
            let ctx = caps.chain(self.elastic.as_ref().map(|e| e.max_ctx)).max().unwrap_or(0);
            let table = gpu.alloc::<i32>(need.max(3 * (ctx + 2 * T_MAX)))?;
            match &self.pos {
                Some(old) => gpu.copy(&old.slice(0, 3 * self.n), &table)?,
                // so far a cell's position was its index
                None => gpu.put(&table, &(0..self.n as i32).flat_map(|c| [c; 3]).collect::<Vec<i32>>())?,
            }
            let attn = self.mixers.iter_mut().filter_map(|l| if let GpuMixer::Attn(l) = l { Some(l) } else { None });
            for l in attn.chain(self.mtp.as_mut().map(|b| &mut b.attn)) {
                l.set_pos(Some(table.slice(0, table.len())));
            }
            self.pos = Some(table);
        }
        let p0 = (self.n - self.shift) as u32;
        let cells: Vec<i32> = if image {
            tokens.iter().flat_map(|id| row_pos(self.image_p0, self.image_nx, (id & !ROW) as usize)).map(|p| p as i32).collect()
        } else {
            (0..t as i32).flat_map(|i| [p0 as i32 + i; 3]).collect()
        };
        self.hc.gpu().put(&self.pos.as_ref().expect("the table is made above").slice(3 * self.n, cells.len()), &cells)
    }

    /// The tokens as the engram takes them: a row of an image counts as the image token.
    fn engram_tokens(&self, tokens: &[u32]) -> Vec<u32> {
        tokens.iter().map(|t| if t & ROW != 0 { self.m.hp.ple_image } else { *t }).collect()
    }

    /// The rows of an image of `nx` by `ny` rows ([nx * ny][n_embd], row after row) in place of token embeddings,
    /// with the values of `HostForward::image`. No row can be taken back. The image takes max(nx, ny) positions.
    pub fn read_image(&mut self, rows: &[f32], nx: usize, ny: usize) -> Result<(), String> {
        self.read_image_as(rows, nx, ny, false)
    }

    /// `read_image`; with `steps` through `step_batch`, `T_MAX` rows at a time, for a check: the same values.
    pub fn read_image_as(&mut self, rows: &[f32], nx: usize, ny: usize, steps: bool) -> Result<(), String> {
        let hp = &self.m.hp;
        let n = nx * ny;
        if !hp.rope_axes || n == 0 || rows.len() != n * hp.n_embd {
            return Err("an image's rows do not fit the model".into());
        }
        if n > self.long_cap {
            return Err(format!("an image of {n} rows: a read takes at most {}", self.long_cap));
        }
        // the rows are on the card while they are read: the bank makes room for them
        self.make_room(4 * rows.len())?;
        let dev = self.hc.gpu().upload(rows)?;
        self.hc.set_rows(Some(dev));
        (self.image_nx, self.image_p0) = (nx, (self.n - self.shift) as u32);
        let ids: Vec<u32> = (0..n as u32).map(|i| ROW | i).collect();
        let done = if steps { ids.chunks(T_MAX).try_for_each(|c| self.step_batch(c, false).map(|_| ())) } else { self.read(&ids) };
        // the kernels launched so far read the rows
        self.hc.gpu().sync()?;
        self.hc.set_rows(None);
        done?;
        self.shift += n - nx.max(ny);
        self.undo = 0;
        Ok(())
    }

    fn see(&mut self, tokens: &[u32]) {
        for &t in tokens {
            if t & ROW != 0 {
                continue;
            }
            if self.draft_vocab > 0 && t as usize >= self.draft_vocab && self.seen.insert(t) {
                self.seen_more.push(t);
                self.seen_changed = true;
            }
        }
    }

    pub fn gpu(&self) -> &Gpu {
        self.hc.gpu()
    }

    /// Slots of the expert bank now, per layer on average.
    pub fn slots(&self) -> usize {
        self.banks.n_slots() / self.m.hp.n_layer
    }

    /// Sets the room of every attention cache to `cap` tokens.
    fn set_cap(&mut self, cap: usize) -> Result<(), String> {
        let (m, gpu) = (self.m, self.hc.gpu());
        for l in &mut self.mixers {
            if let GpuMixer::Attn(l) = l {
                l.set_cap(gpu, m, cap)?;
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.attn.set_cap(gpu, m, cap)?;
        }
        Ok(())
    }

    /// With elastic memory: from now on the bank gives up slots while other programs need card memory, so that
    /// `reserve` bytes stay free, and takes them back once the memory has stayed free for a while. What the
    /// context or an image needs still goes by the limit alone. False, and nothing changes, if the driver's count
    /// of the card's memory cannot be read.
    pub fn share_card(&mut self, reserve: usize) -> Result<bool, String> {
        let chunk = self.banks.chunk_bytes();
        let el = self.elastic.as_mut().ok_or("card memory can only be given back with --vram")?;
        let (Some(total), Some(_)) = (crate::hip::card_total(), crate::hip::card_used()) else {
            eprintln!("card memory is not given back to other programs: the driver's count of it cannot be read");
            return Ok(false);
        };
        el.sharing = Some(Sharing {
            rule: GiveBack::new(Rule { total, limit: el.limit, reserve, chunk, quiet: std::time::Duration::from_secs(30), release: crate::hip::release_time }),
            start: std::time::Instant::now(),
            looked: None,
            jumps: std::env::var("ELBOW_BUDGET_JUMPS").ok().and_then(|v| v.parse().ok()).map(|seed: u64| seed.max(1)),
        });
        self.give_back(false)?;
        Ok(true)
    }

    /// Looks at what other programs need, if it is time to, and gives the bank the slots that fits. `grow`: it may
    /// get more slots too, not only fewer. Between two steps, or between two layers of a read.
    pub fn give_back(&mut self, grow: bool) -> Result<(), String> {
        let Some(el) = self.elastic.as_mut() else { return Ok(()) };
        if !el.look() {
            return Ok(());
        }
        let slots = self.slots();
        // before the first step the bank waits for the buffers that step makes, see `fit`
        if grow && self.elastic.as_ref().is_some_and(|el| el.settled > 0) {
            self.settle()?;
        } else {
            self.make_room(0)?;
        }
        if let Some(el) = &self.elastic {
            el.report(slots, self.slots());
        }
        Ok(())
    }

    /// With elastic memory: the bank gives up slots until `need` more bytes fit. False if they do not even then.
    fn make_room(&self, need: usize) -> Result<bool, String> {
        self.elastic.as_ref().map_or(Ok(true), |el| el.make_room(&self.banks, self.hc.gpu(), need))
    }

    /// With elastic memory: the bank gets the slots the budget allows now.
    fn settle(&mut self) -> Result<(), String> {
        let Some(budget) = self.elastic.as_ref().map(|el| el.target(&self.banks, 0)) else { return Ok(()) };
        self.make_room(0)?;
        let gpu = self.hc.gpu();
        while crate::hip::allocated() + self.banks.chunk_bytes() <= budget {
            self.banks.add_chunk(gpu)?;
        }
        if let Some(el) = self.elastic.as_mut() {
            el.settled = crate::hip::allocated();
        }
        Ok(())
    }

    /// Runs `f` with the image encoder on the card and takes it off again: nothing of it stays.
    /// `work` is the device memory `f` takes at most besides the weights. With elastic memory the expert bank
    /// gives up slots first until both fit, and gets back what fits after; an expert that lost its slot is
    /// fetched again when it is chosen. `f` calls its last argument now and then: the bank then gives up slots if
    /// other programs need card memory, see `share_card`. Returns also the seconds to make room, to load, in `f`, and to give back.
    pub fn with_vision<R>(
        &mut self,
        file: &Gguf,
        v: &Vision,
        work: usize,
        f: impl FnOnce(&Gpu, &GpuVision, &mut dyn FnMut() -> Result<(), String>) -> Result<R, String>,
    ) -> Result<(R, [f64; 4]), String> {
        let need = GpuVision::weight_bytes(file, v)? + work;
        let mut at = [std::time::Instant::now(); 5];
        let gpu = self.hc.gpu();
        gpu.sync()?;
        if !self.make_room(need)? {
            return Err(format!("no device memory left for the image encoder, {} MiB", need >> 20));
        }
        at[1] = std::time::Instant::now();
        let vision = GpuVision::new(gpu, file, v)?;
        gpu.sync()?;
        at[2] = std::time::Instant::now();
        let (el, banks, per_layer) = (&mut self.elastic, &self.banks, self.m.hp.n_layer);
        let out = f(gpu, &vision, &mut || {
            let Some(el) = el.as_mut().filter(|el| el.sharing.is_some()) else { return Ok(()) };
            // launches do not wait: without this all looks would come before the work
            gpu.sync()?;
            if el.look() {
                let slots = banks.n_slots() / per_layer;
                el.make_room(banks, gpu, 0)?;
                el.report(slots, banks.n_slots() / per_layer);
            }
            Ok(())
        });
        // the scratch of the encoder's products is larger than the trunk needs
        gpu.trim_float_scratch()?;
        at[3] = std::time::Instant::now();
        drop(vision);
        // before the first token the bank waits for the buffers of the first step, see `fit`
        if self.n > 0 {
            self.settle()?;
        }
        at[4] = std::time::Instant::now();
        Ok((out?, std::array::from_fn(|i| (at[i + 1] - at[i]).as_secs_f64())))
    }

    /// With elastic memory: room for `need` tokens in the attention caches, and the slots that then fit.
    fn fit(&mut self, need: usize) -> Result<(), String> {
        let Some(el) = &self.elastic else { return Ok(()) };
        let (max_ctx, settled) = (el.max_ctx, el.settled);
        let m = self.m;
        let attn: Vec<usize> = (0..m.hp.n_layer).filter(|&il| !m.hp.recurrent[il]).chain(self.mtp.as_ref().map(|_| m.hp.n_layer)).collect();
        let cap = self.mixers.iter().find_map(|l| if let GpuMixer::Attn(l) = l { Some(l.cap()) } else { None }).unwrap_or(max_ctx);
        if need > cap {
            if need > max_ctx {
                return Err(format!("the context is full at {max_ctx} tokens"));
            }
            let new = need.div_ceil(CTX_STEP).saturating_mul(CTX_STEP).min(max_ctx);
            let grow: usize = attn.iter().map(|&il| GpuAttn::cap_bytes(m, il, new) - GpuAttn::cap_bytes(m, il, cap)).sum();
            // a cache is copied into its larger self, so the largest one is there twice for a moment
            let twice = 2 * new * m.hp.n_head_kv * m.hp.head_dim;
            if !self.make_room(grow + twice)? {
                return Err(format!("no device memory left for a context of {new} tokens"));
            }
            self.set_cap(new)?;
        } else if settled == crate::hip::allocated() || self.n == 0 {
            // some buffers are made in the first step: the bank waits for them with one allocation
            return Ok(());
        }
        self.settle()?;
        Ok(())
    }

    /// The streams the last token that counts left behind.
    fn h_last(&self) -> DevBuf<f32> {
        let wide = self.m.hp.hc * self.m.hp.n_embd;
        self.res[self.cur].slice(self.last * wide, wide)
    }

    /// Up to `T_MAX` tokens in one pass, each after the one before. Returns per token the logits, if asked for.
    /// All but the first can be taken back with `rollback` until the next step.
    pub fn step_batch(&mut self, tokens: &[u32], want_logits: bool) -> Result<(Vec<Vec<f32>>, Step), String> {
        let (m, hp, t) = (self.m, &self.m.hp, tokens.len());
        if t == 0 || t > T_MAX {
            return Err(format!("a step takes 1 to {T_MAX} tokens"));
        }
        self.give_back(true)?;
        // the draft block's cache holds the drafts after these tokens too
        self.fit(self.n + 2 * T_MAX)?;
        self.banks.begin_step()?;
        self.see(tokens);
        self.place(tokens, t)?;
        let (wide, nb) = (hp.hc * hp.n_embd, 1 - self.cur);
        self.hc.embd_dev(tokens, &self.res[nb])?;
        let mut trace = Vec::new();
        if self.trace && t > 1 {
            self.trace_rows.clear();
        }
        for il in 0..hp.n_layer {
            if il == hp.ple_layer {
                self.engram.run(self.hc.gpu(), &self.k_engram, m, &self.engram_tokens(tokens), &self.res[nb], &self.res_alt)?;
                std::mem::swap(&mut self.res[nb], &mut self.res_alt);
            }
            let res = &self.res[nb];
            // the layer before has launched this mix with its last combine, unless the engram came between
            if il == 0 || il == hp.ple_layer {
                self.hc.mix_dev(&format!("blk.{il}.hc_attn"), res, t)?;
            }
            let (x, xq) = (self.hc.mixed(t), self.hc.mixed_q(t));
            let out = match &mut self.mixers[il] {
                GpuMixer::Gdn(l) => l.run(self.hc.gpu(), &self.k_gdn, m, &x, Some(&xq), t, None)?,
                GpuMixer::Attn(l) => l.run(self.hc.gpu(), &self.k_attn, m, &x, Some(&xq), t, false)?.0,
            };
            self.hc.combine_mix_dev(res, &LayerOut::Sum(out), &format!("blk.{il}.hc_ffn"), t)?;
            let (x, xq) = (self.hc.mixed(t), self.hc.mixed_q(t));
            let out = self.ffn[il].run_parts(self.hc.gpu(), &self.k_ffn, m, &x, Some(&xq), t)?.0;
            if il + 1 == hp.ple_layer {
                let out = self.ffn[il].sum(self.hc.gpu(), &self.k_ffn, m, &out, t)?;
                self.hc.combine_dev(res, &out)?;
            } else {
                let next = if il + 1 == hp.n_layer { "output_hc".to_string() } else { format!("blk.{}.hc_attn", il + 1) };
                self.hc.combine_mix_dev(res, &out, &next, t)?;
            }
            if self.trace && t == 1 {
                self.hc.gpu().sync()?;
                trace.push(self.hc.gpu().download(&res.slice(0, wide))?);
            } else if self.trace {
                self.hc.gpu().sync()?;
                self.trace_rows.push(self.hc.gpu().download(&res.slice(0, t * wide))?);
            }
        }
        // the host follows the device's plans while the device works on the layers after them
        for f in self.ffn.iter_mut() {
            f.settle(self.hc.gpu())?;
        }
        let head = if self.trace && t == 1 {
            self.hc.gpu().sync()?;
            self.hc.gpu().download(&self.hc.mixed(1))?
        } else {
            Vec::new()
        };
        let logits = if want_logits { self.hc.logits_dev(t)? } else { Vec::new() };

        // the draft block sees every token, paired with the streams of the token before
        if let Some(mtp) = self.mtp.as_mut() {
            let mut hs = vec![self.res[self.cur].slice(self.last * wide, wide)];
            hs.extend((0..t - 1).map(|i| self.res[nb].slice(i * wide, wide)));
            mtp.block(&mut self.hc, &self.k_attn, &self.k_ffn, m, tokens, &hs, false)?;
        }
        self.cur = nb;
        self.last = t - 1;
        self.n += t;
        self.undo = t - 1;
        Ok((logits, Step { layers: trace, head, logits: None }))
    }

    /// Room for `WIDE_MAX` tokens in the buffers of a step.
    fn grow_wide(&mut self) -> Result<(), String> {
        if self.attn_wide.is_none() {
            let cells = self.mixers.iter().filter_map(|l| if let GpuMixer::Attn(l) = l { Some(l.max_cells()) } else { None });
            let cells = cells.chain(self.mtp.as_ref().map(|b| b.attn.max_cells())).max().unwrap_or(1);
            let caps = self.mixers.iter().filter_map(|l| if let GpuMixer::Attn(l) = l { Some(l.cap()) } else { None });
            let ctx = caps.chain(self.mtp.as_ref().map(|b| b.attn.cap())).chain(self.elastic.as_ref().map(|e| e.max_ctx)).max().unwrap_or(1);
            self.hc.gpu().sync()?;
            self.attn_wide = Some(AttnWide::new(self.hc.gpu(), self.m, self.wide_cap, cells, ctx)?);
        }
        if self.gdn_wide.is_some() {
            if self.ffn_wide.is_none() && self.banks.can_fetch() {
                // a long read failed and took them along
                let (gpu, m) = (self.hc.gpu(), self.m);
                let slot_bytes = m.slot_bytes()?.into_iter().max().unwrap_or(0);
                self.make_room(self.wide_cap * FfnWide::token_bytes(m) + self.wide_scratch * slot_bytes)?;
                // without them a read is slow but right, so if there is no memory yet the next read tries again
                self.ffn_wide = FfnWide::new(gpu, m, self.wide_cap, self.wide_scratch).ok();
            }
            return Ok(());
        }
        let (m, wide, cap) = (self.m, self.m.hp.hc * self.m.hp.n_embd, self.wide_cap);
        self.hc.grow(cap)?;
        let gpu = self.hc.gpu();
        for (i, buf) in self.res.iter_mut().enumerate() {
            // the streams the last token left are read by the draft block
            gpu.resize(buf, cap * wide, if i == self.cur { (self.last + 1) * wide } else { 0 })?;
        }
        gpu.resize(&mut self.res_alt, cap * wide, 0)?;
        self.engram.grow(gpu, m, cap)?;
        if self.banks.can_fetch() {
            self.ffn_wide = Some(FfnWide::new(gpu, m, cap, self.wide_scratch)?);
        }
        self.gdn_wide = Some(GdnWide::new(gpu, m, cap)?);
        Ok(())
    }

    /// Sets the most tokens of a wide step and the experts it holds outside the bank at a time. Before the first
    /// wide step only.
    pub fn set_wide(&mut self, cap: usize, scratch: usize) -> Result<(), String> {
        if self.gdn_wide.is_some() || self.attn_wide.is_some() {
            return Err("the buffers of a wide step are made already".into());
        }
        (self.wide_cap, self.wide_scratch) = (cap.max(T_MAX + 1), scratch.max(1));
        Ok(())
    }

    /// Up to `wide()` tokens in one pass, each after the one before, for reading a prompt: no logits, and no
    /// token can be taken back. The values are those of `step_batch`.
    /// The streams, the delta-net and attention layers, the draft block and, with every expert in page-locked
    /// memory, the experts take all tokens at once; the draft block only leaves its rows.
    pub fn step_wide(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (hp, t) = (&self.m.hp, tokens.len());
        if t <= T_MAX {
            return self.step_batch(tokens, false).map(|_| ());
        }
        if t > self.wide_cap {
            return Err(format!("a wide step takes at most {} tokens", self.wide_cap));
        }
        self.grow_wide()?;
        self.fit(self.n + t + 2 * T_MAX)?;
        self.see(tokens);
        self.place(tokens, t)?;
        let (wide, nb) = (hp.hc * hp.n_embd, 1 - self.cur);
        self.hc.embd_dev(tokens, &self.res[nb])?;
        let res = self.res[nb].slice(0, t * wide);
        if self.trace {
            self.trace_rows.clear();
        }
        for il in 0..hp.n_layer {
            self.give_back(false)?;
            self.layer_wide(il, tokens, &res, false)?;
            if self.trace {
                self.hc.gpu().sync()?;
                self.trace_rows.push(self.hc.gpu().download(&res)?);
            }
        }
        self.mtp_rows_wide(tokens, &[self.res[self.cur].slice(self.last * wide, wide), res.slice(0, (t - 1) * wide)])?;
        self.cur = nb;
        self.last = t - 1;
        self.n += t;
        self.undo = 0;
        Ok(())
    }

    /// The tokens through layer `il` with the wide kernels; `res` holds their streams, [tokens][hc][n_embd].
    fn layer_wide(&mut self, il: usize, tokens: &[u32], res: &DevBuf<f32>, no_ffn: bool) -> Result<(), String> {
        let (m, hp, t) = (self.m, &self.m.hp, tokens.len());
        let wide = hp.hc * hp.n_embd;
        if il == hp.ple_layer {
            let out = self.res_alt.slice(0, t * wide);
            self.engram.run(self.hc.gpu(), &self.k_engram, m, &self.engram_tokens(tokens), res, &out)?;
            self.hc.gpu().copy(&out, res)?;
        }
        self.hc.mix_dev(&format!("blk.{il}.hc_attn"), res, t)?;
        match &mut self.mixers[il] {
            GpuMixer::Gdn(l) => {
                let out = l.run_wide(self.hc.gpu(), &self.k_gdn, m, &self.hc.mixed_q(t), t, self.gdn_wide.as_ref().expect("`grow_wide` came first"))?;
                self.hc.combine_mix_dev(res, &LayerOut::Sum(out), &format!("blk.{il}.hc_ffn"), t)?;
            }
            GpuMixer::Attn(l) => {
                let out = l
                    .run_wide(
                        self.hc.gpu(),
                        &self.k_attn,
                        m,
                        &self.hc.mixed(t),
                        &self.hc.mixed_q(t),
                        t,
                        self.attn_wide.as_ref().expect("`grow_wide` came first"),
                        false,
                    )?
                    .expect("an output, as `rows_only` is false");
                self.hc.combine_mix_dev(res, &LayerOut::Sum(out), &format!("blk.{il}.hc_ffn"), t)?;
            }
        }
        if no_ffn {
            return Ok(());
        }
        if let Some(w) = self.ffn_wide.as_mut().filter(|_| !self.ffn[il].q8()) {
            let (x, xq) = self.hc.mixed_at(0, t);
            let out = self.ffn[il].run_wide(self.hc.gpu(), &self.k_ffn, m, &x, &xq, t, w)?;
            return self.hc.combine_dev_at(&res.slice(0, t * wide), &out, 0);
        }
        for g in (0..t).step_by(T_MAX) {
            let tg = T_MAX.min(t - g);
            // the device's last write of the plan before must have landed before the host starts the list over
            self.hc.gpu().sync()?;
            self.banks.begin_step()?;
            let (x, xq) = self.hc.mixed_at(g, tg);
            let parts = self.ffn[il].run_parts(self.hc.gpu(), &self.k_ffn, m, &x, Some(&xq), tg)?.0;
            let out = self.ffn[il].sum(self.hc.gpu(), &self.k_ffn, m, &parts, tg)?;
            self.hc.combine_dev_at(&res.slice(g * wide, tg * wide), &out, g)?;
            self.ffn[il].settle(self.hc.gpu())?;
        }
        Ok(())
    }

    /// The draft block's rows for the tokens of a wide step; `hs` as `GpuHc::mtp_input_dev` takes it.
    fn mtp_rows_wide(&mut self, tokens: &[u32], hs: &[DevBuf<f32>]) -> Result<(), String> {
        let (m, hp, t) = (self.m, &self.m.hp, tokens.len());
        if let Some(mtp) = self.mtp.as_mut() {
            // the block only has to leave the tokens' rows in its caches; `res_alt` is free after the layers
            let (il, input) = (hp.n_layer, self.res_alt.slice(0, t * hp.hc * hp.n_embd));
            self.hc.mtp_input_dev(tokens, hs, &input)?;
            self.hc.mix_dev(&format!("blk.{il}.hc_attn"), &input, t)?;
            mtp.attn.run_wide(
                self.hc.gpu(),
                &self.k_attn,
                m,
                &self.hc.mixed(t),
                &self.hc.mixed_q(t),
                t,
                self.attn_wide.as_ref().expect("`grow_wide` came first"),
                true,
            )?;
        }
        Ok(())
    }

    /// The most tokens `read` takes.
    pub fn long(&self) -> usize {
        self.long_cap
    }

    /// Sets the most tokens `read` takes.
    pub fn set_long(&mut self, cap: usize) {
        self.long_cap = cap.max(1);
    }

    /// Up to `long()` tokens for reading a prompt, with the values of `step_batch`: no logits, and no token can be
    /// taken back. More tokens than a wide step takes go layer by layer: all of them through one layer, a wide
    /// step's worth at a time, before the next layer starts, so a layer's experts are fetched once.
    pub fn read(&mut self, tokens: &[u32]) -> Result<(), String> {
        let t = tokens.len();
        if t <= self.wide_cap {
            return self.step_wide(tokens);
        }
        if t > self.long_cap {
            return Err(format!("a read takes at most {} tokens", self.long_cap));
        }
        let read = self.read_long(tokens);
        if read.is_err() && self.elastic.is_some() {
            // the larger buffers were for the time of the read; `grow_wide` makes those of a wide step again
            let _ = self.hc.gpu().sync();
            self.ffn_wide = None;
            self.hc.keep_room(0)?;
        }
        read
    }

    fn read_long(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (hp, t) = (&self.m.hp, tokens.len());
        self.grow_wide()?;
        self.fit(self.n + t + 2 * T_MAX)?;
        self.see(tokens);
        self.place(tokens, t)?;
        let (wide, nb) = (hp.hc * hp.n_embd, 1 - self.cur);
        // the streams of all tokens, for the time of the read; the bank makes room for them first
        self.make_room(4 * t * wide)?;
        let all = self.hc.gpu().alloc::<f32>(t * wide)?;
        // tokens a layer's experts take at a time; 0 for a wide step's worth, with the buffers as they are
        let mut ffn_step = 0;
        if let Some(el) = &self.elastic {
            self.make_room(0)?;
            let budget = el.target(&self.banks, 0);
            let gpu = self.hc.gpu();
            // For the time of the read the expert buffers take more tokens, so an expert's weights are read once
            // for many of them, and the scratch area has a slot for each expert of a layer the bank has none for,
            // so each is fetched once. The bank gives up the room.
            // ELBOW_SCRATCH_FIXED: the buffers stay as they are. ELBOW_FFN_STEP: the most tokens, FFN_STEP if not set.
            if self.ffn_wide.is_some() && std::env::var_os("ELBOW_SCRATCH_FIXED").is_none() {
                let slot_bytes = self.m.slot_bytes()?.into_iter().max().unwrap_or(0);
                let per_tok = FfnWide::token_bytes(self.m) + self.hc.keep_bytes();
                let most = std::env::var("ELBOW_FFN_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(FFN_STEP);
                let mut step = t.min(most).div_ceil(self.wide_cap).max(1) * self.wide_cap;
                gpu.sync()?;
                self.ffn_wide = None;
                let slots = loop {
                    let mut slots = (hp.n_expert.saturating_sub(self.banks.n_slots() / hp.n_layer) + SCRATCH_SPARE).min(hp.n_expert);
                    while crate::hip::allocated() + step * per_tok + slots * slot_bytes > budget && self.banks.drop_chunk(gpu)? {
                        slots = (slots + 1).min(hp.n_expert);
                    }
                    if crate::hip::allocated() + step * per_tok + slots * slot_bytes <= budget || step == self.wide_cap {
                        break slots;
                    }
                    step = (step / 2).div_ceil(self.wide_cap) * self.wide_cap;
                };
                self.ffn_wide = Some(FfnWide::new(gpu, self.m, step, slots)?);
                if step > self.wide_cap {
                    self.hc.keep_room(step)?;
                    ffn_step = step;
                }
            }
        }
        let chunks: Vec<(usize, usize)> = (0..t).step_by(self.wide_cap).map(|c| (c, self.wide_cap.min(t - c))).collect();
        if self.trace {
            self.trace_rows.clear();
        }
        for &(c, tc) in &chunks {
            self.hc.embd_dev(&tokens[c..c + tc], &all.slice(c * wide, tc * wide))?;
        }
        for il in 0..hp.n_layer {
            if ffn_step == 0 || self.ffn[il].q8() {
                for &(c, tc) in &chunks {
                    self.give_back(false)?;
                    self.layer_wide(il, &tokens[c..c + tc], &all.slice(c * wide, tc * wide), false)?;
                }
                if self.trace {
                    self.hc.gpu().sync()?;
                    self.trace_rows.push(self.hc.gpu().download(&all)?);
                }
                continue;
            }
            // the mixer of each wide step's worth, then the experts over all of them
            for group in chunks.chunks(ffn_step / self.wide_cap) {
                self.give_back(false)?;
                let (g0, tg) = (group[0].0, group.iter().map(|g| g.1).sum::<usize>());
                for &(c, tc) in group {
                    self.layer_wide(il, &tokens[c..c + tc], &all.slice(c * wide, tc * wide), true)?;
                    self.hc.keep(c - g0, tc)?;
                }
                let (x, xq) = self.hc.kept_at(tg)?;
                let out = self.ffn[il].run_wide(
                    self.hc.gpu(),
                    &self.k_ffn,
                    self.m,
                    &x,
                    &xq,
                    tg,
                    self.ffn_wide.as_mut().expect("made above, as `ffn_step` is not 0"),
                )?;
                self.hc.combine_kept(&all.slice(g0 * wide, tg * wide), &out)?;
            }
            if self.trace {
                self.hc.gpu().sync()?;
                self.trace_rows.push(self.hc.gpu().download(&all)?);
            }
        }
        for &(c, tc) in &chunks {
            let hs = if c == 0 {
                vec![self.res[self.cur].slice(self.last * wide, wide), all.slice(0, (tc - 1) * wide)]
            } else {
                vec![all.slice((c - 1) * wide, tc * wide)]
            };
            self.mtp_rows_wide(&tokens[c..c + tc], &hs)?;
        }
        // waits for the kernels that read `all`
        self.hc.gpu().copy(&all.slice((t - 1) * wide, wide), &self.res[nb])?;
        self.hc.gpu().sync()?;
        // the buffers of a wide step again; the bank takes the room back at the next step
        if self.elastic.is_some() && self.ffn_wide.is_some() && std::env::var_os("ELBOW_SCRATCH_FIXED").is_none() {
            self.ffn_wide = None;
            self.hc.keep_room(0)?;
            self.ffn_wide = Some(FfnWide::new(self.hc.gpu(), self.m, self.wide_cap, self.wide_scratch)?);
        }
        self.cur = nb;
        self.last = 0;
        self.n += t;
        self.undo = 0;
        Ok(())
    }

    /// What the tokens so far left behind, for a check: the last token's streams, each delta-net layer's
    /// convolution history and state, and the engram's history.
    pub fn state(&self) -> Result<Vec<(String, Vec<f32>)>, String> {
        let gpu = self.hc.gpu();
        gpu.sync()?;
        let mut out = vec![("streams".to_string(), gpu.download(&self.h_last())?)];
        for (il, l) in self.mixers.iter().enumerate() {
            if let GpuMixer::Gdn(l) = l {
                let (hist, s) = l.state(gpu)?;
                out.push((format!("layer {il} history"), hist));
                out.push((format!("layer {il} state"), s));
            }
        }
        out.push(("engram history".to_string(), self.engram.hist(gpu)?));
        for (il, l) in self.mixers.iter().enumerate() {
            if let GpuMixer::Attn(l) = l {
                out.push((format!("layer {il} caches"), l.caches(gpu, self.m)?));
            }
        }
        if let Some(b) = self.mtp.as_ref() {
            out.push(("draft block caches".to_string(), b.attn.caches(gpu, self.m)?));
        }
        Ok(out)
    }

    /// Forgets every token: the state of a new pass. The expert bank keeps what it holds.
    pub fn reset(&mut self) -> Result<(), String> {
        let gpu = self.hc.gpu();
        for l in &mut self.mixers {
            match l {
                GpuMixer::Gdn(l) => l.reset(gpu)?,
                GpuMixer::Attn(l) => l.truncate(0),
            }
        }
        self.engram.reset(gpu)?;
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.attn.truncate(0);
        }
        gpu.zero(&self.res[0])?;
        (self.cur, self.last, self.n, self.undo) = (0, 0, 0, 0);
        if self.pos.is_some() {
            // the kernels launched so far read the table
            gpu.sync()?;
            let attn = self.mixers.iter_mut().filter_map(|l| if let GpuMixer::Attn(l) = l { Some(l) } else { None });
            attn.chain(self.mtp.as_mut().map(|b| &mut b.attn)).for_each(|l| l.set_pos(None));
            (self.pos, self.shift) = (None, 0);
        }
        self.seen.clear();
        self.seen_more.clear();
        self.seen_changed = true;
        // a new pass starts with small caches again, and the bank gets their room at the next step
        if let Some(el) = self.elastic.as_mut() {
            el.settled = 0;
            let cap = el.max_ctx.min(CTX_STEP);
            self.set_cap(cap)?;
        }
        Ok(())
    }

    /// Router results that only came after a device wait, see `Gpu::await_ids`.
    pub fn late_ids(&self) -> u64 {
        self.hc.gpu().late_ids.get()
    }

    /// How many of the newest tokens `rollback` can take back now.
    pub fn undo(&self) -> usize {
        self.undo
    }

    /// Takes back the last `n` tokens of the last step: every layer's state, the attention caches and the streams.
    /// Fails if `n` is more than `undo()`.
    pub fn rollback(&mut self, n: usize) -> Result<(), String> {
        if n > self.undo {
            return Err(format!("cannot take back {n} tokens, only {}", self.undo));
        }
        self.n -= n;
        self.undo -= n;
        self.last -= n;
        for l in &mut self.mixers {
            match l {
                GpuMixer::Gdn(l) => l.back(n),
                GpuMixer::Attn(l) => l.truncate(self.n),
            }
        }
        self.engram.back(n);
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.attn.truncate(self.n);
        }
        Ok(())
    }

    /// Loads the draft block. Call before the first token: the block has to see every token.
    pub fn enable_mtp(&mut self, n_ctx: usize) -> Result<(), String> {
        let il = self.m.hp.n_layer;
        if self.elastic.is_some() {
            self.hc.load_mtp()?;
        }
        let (m, gpu) = (self.m, self.hc.gpu());
        // all of the block's experts stay on the device
        self.attn_wide = None;
        self.mtp = Some(GpuMtp {
            attn: GpuAttn::new(gpu, m, il, if self.elastic.is_some() { n_ctx.min(CTX_STEP) } else { n_ctx }, n_ctx)?,
            ffn: GpuFfn::new(gpu, m, il, m.hp.n_expert)?,
            res: gpu.alloc(T_MAX * m.hp.hc * m.hp.n_embd)?,
        });
        Ok(())
    }

    /// Drafts up to `depth` tokens that may follow `token`, which the trunk has not seen yet.
    /// The token after `token`, then the one after that, and so on; greedy.
    pub fn draft(&mut self, token: u32, depth: usize) -> Result<Vec<u32>, String> {
        let m = self.m;
        self.see(&[token]);
        // the drafts stand at the cells after the trunk's, as text
        self.place(&[], depth)?;
        let mut h = [self.h_last()];
        let mtp = self.mtp.as_mut().ok_or("the draft block is not loaded")?;
        let base = mtp.attn.len();
        let mut out = Vec::with_capacity(depth);
        let mut t = token;
        for _ in 0..depth {
            mtp.block(&mut self.hc, &self.k_attn, &self.k_ffn, m, &[t], &h, true)?;
            t = if self.draft_vocab > 0 {
                let t = self.hc.pick_among(self.draft_vocab, &self.seen_more, self.seen_changed)?;
                self.seen_changed = false;
                t
            } else {
                crate::generate::top2(&self.hc.logits_dev(1)?[0]).0 .0
            };
            out.push(t);
            // the next draft step reads the block's own streams
            h = [mtp.res.slice(0, h[0].len())];
        }
        // the drafted positions leave the caches; the trunk's tokens take them
        mtp.attn.truncate(base);
        Ok(out)
    }

    /// What the drafts since the last call were sure of, one entry a drafted token; see `GpuHc::conf`. Only with a draft vocabulary.
    pub fn draft_conf(&mut self) -> Vec<[f32; 2]> {
        self.hc.conf.replace(Vec::new()).unwrap_or_default()
    }

    /// Experts copied to the device so far, over all layers.
    pub fn expert_uploads(&self) -> usize {
        self.banks.uploads()
    }

    /// See `ExpertBank::fetch_cost`.
    pub fn fetch_cost(&self, blocks: usize, n: usize) -> Result<f64, String> {
        self.banks.fetch_cost(self.hc.gpu(), blocks, n)
    }

    /// Experts copied into page-locked host memory so far.
    pub fn expert_pins(&self) -> usize {
        self.banks.pinned()
    }

    /// Prints the kernel profile taken with ELBOW_PROFILE set, per token.
    pub fn print_profile(&self) {
        self.hc.gpu().print_profile(self.n as f64);
    }

    /// Prints the kernel profile per `per` (rounds, say) and starts it over, with the call times.
    pub fn take_profile(&self, per: f64) {
        self.hc.gpu().print_profile(per);
        self.hc.gpu().reset_profile();
    }

    /// Starts the kernel profile and the call times over.
    pub fn reset_profile(&self) {
        self.hc.gpu().reset_profile();
    }

    /// Seconds and calls per kind of device call so far, see `hip::CALLS`.
    pub fn spent(&self) -> [(f64, u64); 5] {
        self.hc.gpu().spent.get()
    }

    /// Kernel launches so far.
    pub fn launches(&self) -> u64 {
        self.hc.gpu().launches.get()
    }

    /// The buffers of `Kept::state`, in its order.
    fn carried(&self) -> Vec<&DevBuf<f32>> {
        let mut bufs: Vec<&DevBuf<f32>> =
            self.mixers.iter().filter_map(|l| if let GpuMixer::Gdn(l) = l { Some(l.carried()) } else { None }).flatten().collect();
        bufs.push(self.engram.state());
        bufs
    }

    /// A copy of what the pass carries from token to token, on the host: `restore` returns to this place as
    /// long as the pass has only gone on from it. Between steps only. The attention caches are not copied.
    pub fn keep(&self) -> Result<Kept, String> {
        let gpu = self.hc.gpu();
        gpu.sync()?;
        Ok(Kept {
            n: self.n,
            shift: self.shift,
            placed: self.pos.is_some(),
            engram: self.engram.len(),
            seen_more: self.seen_more.len(),
            state: self.carried().into_iter().map(|b| gpu.download(b)).collect::<Result<_, _>>()?,
            h_last: gpu.download(&self.h_last())?,
        })
    }

    /// Back to the place of `k`: the tokens after it are forgotten, none can be taken back.
    pub fn restore(&mut self, k: &Kept) -> Result<(), String> {
        if k.n > self.n || k.engram > self.engram.len() || k.seen_more > self.seen_more.len() || (k.placed && self.pos.is_none()) {
            return Err("a kept copy is not of this pass".into());
        }
        let gpu = self.hc.gpu();
        // the kernels launched so far read and write what is replaced
        gpu.sync()?;
        for (b, h) in self.carried().into_iter().zip(&k.state) {
            gpu.put(b, h)?;
        }
        let wide = self.m.hp.hc * self.m.hp.n_embd;
        gpu.put(&self.res[self.cur].slice(0, wide), &k.h_last)?;
        self.engram.cut(k.engram);
        for l in &mut self.mixers {
            if let GpuMixer::Attn(l) = l {
                l.truncate(k.n);
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.attn.truncate(k.n);
        }
        (self.last, self.n, self.undo, self.shift) = (0, k.n, 0, k.shift);
        if !k.placed && self.pos.is_some() {
            // as before the first image: a cell's position is its index
            let attn = self.mixers.iter_mut().filter_map(|l| if let GpuMixer::Attn(l) = l { Some(l) } else { None });
            attn.chain(self.mtp.as_mut().map(|b| &mut b.attn)).for_each(|l| l.set_pos(None));
            self.pos = None;
        }
        for t in self.seen_more.drain(k.seen_more..) {
            self.seen.remove(&t);
        }
        self.seen_changed = true;
        Ok(())
    }

    /// What a copy of the carried state of the recurrent layers and the lookup costs: its bytes, and the
    /// milliseconds to fetch it to the host, to write it back, and to copy it on the device, each the best of
    /// `n` with the device idle before and waited for after. The state is left as it was.
    pub fn state_copy_cost(&mut self, n: usize) -> Result<(usize, f64, f64, f64), String> {
        let gpu = self.hc.gpu();
        let bufs = self.carried();
        let bytes = 4 * bufs.iter().map(|b| b.len()).sum::<usize>();
        let spare: Vec<DevBuf<f32>> = bufs.iter().map(|b| gpu.alloc(b.len())).collect::<Result<_, _>>()?;
        let (mut fetch, mut put, mut dev) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..n {
            gpu.sync()?;
            let start = std::time::Instant::now();
            let host: Vec<Vec<f32>> = bufs.iter().map(|b| gpu.download(b)).collect::<Result<_, _>>()?;
            fetch = fetch.min(start.elapsed().as_secs_f64());
            let start = std::time::Instant::now();
            for (b, h) in bufs.iter().zip(&host) {
                gpu.put(b, h)?;
            }
            gpu.sync()?;
            put = put.min(start.elapsed().as_secs_f64());
            let start = std::time::Instant::now();
            for (b, s) in bufs.iter().zip(&spare) {
                gpu.copy(b, s)?;
            }
            gpu.sync()?;
            dev = dev.min(start.elapsed().as_secs_f64());
        }
        Ok((bytes, 1e3 * fetch, 1e3 * put, 1e3 * dev))
    }

    /// The cost of one launch of a kernel that does next to nothing, in microseconds: `n` launches, then one wait.
    pub fn launch_cost(&mut self, n: usize) -> Result<f64, String> {
        self.hc.gpu().sync()?;
        let small = self.res_alt.slice(0, self.m.hp.hc * self.m.hp.n_embd);
        let start = std::time::Instant::now();
        for _ in 0..n {
            self.hc.embd_dev(&[0], &small)?;
        }
        self.hc.gpu().sync()?;
        Ok(1e6 * start.elapsed().as_secs_f64() / n as f64)
    }

    /// Waits until every launched kernel is done.
    pub fn finish(&self) -> Result<(), String> {
        self.hc.gpu().sync()
    }
}

impl Forward for GpuForward<'_> {
    fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String> {
        let (mut logits, mut step) = self.step_batch(&[token], want_logits)?;
        step.logits = logits.pop();
        Ok(step)
    }
}
