//! Mistral 5 Nano's forward pass on the card: steps of up to `T_MAX` tokens, of which each can be taken back, and reads
//! of many; the rows of an image are read like tokens. With the draft block's file the pass can guess the tokens that may come next.

use crate::bank::Banks;
use crate::draft_list::DraftList;
use crate::forward::{read_in_pieces, Forward, Kept, OnCard, Pixels, Saved, Step, ROW};
use crate::gguf::Gguf;
use crate::hip::{DevBuf, Gpu, NaKernels, PartIn, NA_HEAD, NA_IDX, NS_STREAMS, NS_WIDTH, NX_EXPERTS, T_MAX, WIDE_MAX};
use crate::memory::Memory;
use crate::nano::columns::by_column;
use crate::nano::gpu_attention::{AttnWeights, AttnWork, GpuAttention, SavedRows};
use crate::nano::gpu_draft::{DraftKept, DraftSaved, GpuDraft, Guess};
use crate::nano::gpu_ffn::{FfnKernels, FfnWeights, FfnWork, GpuFfn, GpuPlain, PlainWork, Scratch, EXPERT_BYTES, FIRST_BYTES};
use crate::nano::gpu_gdp::{GdpLayerKernels, GdpWeights, GdpWork, GpuGdp};
use crate::nano::gpu_streams::{GpuStreams, Table};
use crate::nano::gpu_vision::GpuVision;
use crate::nano::model::Nano;
use crate::nano::vision::Vision;
use crate::ram::RamExperts;

enum Mixer {
    Gdp(GpuGdp),
    Attention(GpuAttention),
}

enum FeedForward<'a> {
    Plain(GpuPlain),
    Experts(GpuFfn<'a>),
}

struct Layer<'a> {
    mixer: Mixer,
    ffn: Option<FeedForward<'a>>,
}

/// Kernels and work buffers, which all layers share. The launches run in order, so one set of buffers is enough.
pub(super) struct Shared {
    pub(super) k_gdp: GdpLayerKernels,
    pub(super) k_attn: NaKernels,
    pub(super) k_ffn: FfnKernels,
    pub(super) gdp: GdpWork,
    pub(super) attn: AttnWork,
    pub(super) plain: PlainWork,
    pub(super) experts: FfnWork,
    /// the streams of a launch's tokens: [WIDE_MAX][NS_STREAMS][NS_WIDTH]
    pub(super) res: DevBuf<f32>,
    pub(super) x: PartIn,
    /// the input of the layer's experts, made before its mixer runs
    pub(super) routed: PartIn,
    pub(super) ids: DevBuf<i32>,
    pub(super) logits: DevBuf<f32>,
}

/// A launch takes up to `WIDE_MAX` tokens, and the work buffers hold as many. Experts outside the bank a read can hold at a
/// time while it is no longer than that:
const SCRATCH: Scratch = Scratch::Halves(16, 48);
/// In a longer read there is a slot for each down matrix of a layer, and one for each up matrix the bank has none for and so
/// many more: a layer may have fewer slots than the average.
const SCRATCH_SPARE: usize = 8;
/// The most tokens the experts take at a time in a long read.
const FFN_STEP: usize = 2048;
/// The most tokens of a read, if nothing else is asked for.
const LONG_MAX: usize = 16384;

/// What `keep` copies. The rows in the attention caches stay where they are.
struct Carried {
    state: Vec<Vec<f32>>,
    draft: Option<DraftKept>,
}

impl Carried {
    fn kept(self, n: usize) -> Kept {
        Kept::new(n, self.state.iter().map(|s| std::mem::size_of_val(s.as_slice())).sum(), self)
    }
}

/// The runs of tokens, (first, count), in which the mixers take a read of `t`: at most `WIDE_MAX` each, and one ends at each
/// place of `at`.
fn runs(t: usize, at: &[usize]) -> Vec<(usize, usize)> {
    let (mut out, mut first) = (Vec::new(), 0);
    while first < t {
        let end = at.iter().copied().find(|a| *a > first).unwrap_or(t).min(first + WIDE_MAX);
        out.push((first, end - first));
        first = end;
    }
    out
}

/// The runs, as ranges of their numbers, that the experts take together: at most `step` tokens, which no run is longer than.
fn groups(runs: &[(usize, usize)], step: usize) -> Vec<std::ops::Range<usize>> {
    let (mut out, mut first) = (Vec::new(), 0);
    for i in 1..=runs.len() {
        if runs.get(i).is_none_or(|(c, tc)| c + tc - runs[first].0 > step) {
            out.push(first..i);
            first = i;
        }
    }
    out
}

/// What `save` copies.
struct Conversation {
    state: Vec<Vec<f32>>,
    /// of each attention layer, the draft block's last
    rows: Vec<SavedRows>,
    draft: Option<DraftSaved>,
}

pub struct NanoForward<'a> {
    gpu: Gpu,
    streams: GpuStreams,
    table: Table<'a>,
    layers: Vec<Layer<'a>>,
    /// the draft block; it takes every token the trunk takes
    draft: Option<GpuDraft<'a>>,
    g: &'a Gguf,
    mem: Memory,
    ram: Option<RamExperts<'a>>,
    /// a step gives RAM back; not once `resize_ram` was used
    watch_ram: bool,
    shared: Shared,
    /// the image encoder's weights, in their file but while `encode` works
    encoder: Option<(&'a Gguf, Vision<'a>)>,
    n_vocab: usize,
    /// experts per token
    top: usize,
    long_cap: usize,
    /// tokens taken so far, and how many of the last ones can still be taken back
    n: usize,
    undo: usize,
}

impl<'a> NanoForward<'a> {
    /// `n_ctx`: tokens the attention caches hold. `n_slots`: experts kept on the card, per layer with experts. `ram`: the
    /// most bytes of page-locked RAM for the others, and how much stays free for other programs; None if they are copied
    /// from the file's mapping when they are chosen. `draft`: the draft block's file.
    pub fn new(m: &Nano<'a>, draft: Option<&Nano<'a>>, n_ctx: usize, n_slots: usize, ram: Option<(usize, usize)>) -> Result<NanoForward<'a>, String> {
        NanoForward::build(m, draft, n_ctx, n_slots, ram, None)
    }

    /// As `new`, but with as many slots as fit in `budget` bytes of device buffers next to the context so far. `n_ctx` is the
    /// most tokens the context may reach.
    pub fn new_elastic(m: &Nano<'a>, draft: Option<&Nano<'a>>, n_ctx: usize, budget: usize, ram: Option<(usize, usize)>) -> Result<NanoForward<'a>, String> {
        NanoForward::build(m, draft, n_ctx, 1, ram, Some(budget))
    }

    fn build(
        m: &Nano<'a>,
        draft: Option<&Nano<'a>>,
        n_ctx: usize,
        n_slots: usize,
        ram: Option<(usize, usize)>,
        budget: Option<usize>,
    ) -> Result<NanoForward<'a>, String> {
        let (gpu, s) = (Gpu::new()?, &m.s);
        let top = s.n_expert_used;
        // the bank counts only the layers that have experts
        let n_trunk = s.ff_exp.iter().filter(|w| **w > 0).count();
        let n_routed = n_trunk + usize::from(draft.is_some());
        // guesses stand at the places after the text
        let n_ctx = n_ctx + if draft.is_some() { T_MAX } else { 0 };
        let slot_bytes = if ram.is_some() { FIRST_BYTES } else { EXPERT_BYTES };
        let banks = Banks::new(&gpu, &vec![slot_bytes; n_routed], n_slots, NX_EXPERTS, T_MAX * top, false, budget.is_some())?;
        let cap = Memory::first_ctx(budget.is_some(), n_ctx);
        let mut layers = Vec::with_capacity(s.n_layer);
        let (mut place, mut experts) = (0, Vec::new());
        for il in 0..s.n_layer {
            let mixer = if s.recurrent[il] {
                Mixer::Gdp(GpuGdp::new(&gpu, &GdpWeights::of(m, il)?)?)
            } else {
                Mixer::Attention(GpuAttention::new(&gpu, &AttnWeights::of(m, il)?, cap)?)
            };
            let ffn = if s.ff_exp[il] > 0 {
                place += 1;
                let w = FfnWeights::of(m, il)?;
                experts.push((m.g, w.experts));
                Some(FeedForward::Experts(GpuFfn::new(&gpu, &w, place - 1, banks.of(place - 1))?))
            } else if s.ff[il] > 0 {
                Some(FeedForward::Plain(GpuPlain::new(&gpu, m, il)?))
            } else {
                None
            };
            layers.push(Layer { mixer, ffn });
        }
        let draft = match draft {
            Some(d) => {
                experts.push((d.g, FfnWeights::of(d, d.s.n_layer - 1)?.experts));
                Some(GpuDraft::new(&gpu, d, cap, n_trunk, banks.of(n_trunk))?)
            }
            None => None,
        };
        let shared = Shared {
            k_gdp: GdpLayerKernels::new(&gpu)?,
            k_attn: NaKernels::new(&gpu)?,
            k_ffn: FfnKernels::new(&gpu)?,
            gdp: GdpWork::new(&gpu, WIDE_MAX)?,
            attn: AttnWork::new(&gpu, WIDE_MAX, s.idx_top_k, n_ctx)?,
            plain: PlainWork::new(&gpu, WIDE_MAX, s.ff.iter().copied().max().unwrap_or(0))?,
            experts: FfnWork::new(&gpu, WIDE_MAX, top, ram.map(|_| SCRATCH))?,
            res: gpu.alloc(WIDE_MAX * NS_STREAMS * NS_WIDTH)?,
            x: PartIn::new(&gpu, WIDE_MAX)?,
            routed: PartIn::new(&gpu, WIDE_MAX)?,
            ids: gpu.alloc(WIDE_MAX)?,
            logits: gpu.alloc(T_MAX * s.n_vocab)?,
        };
        let ram = match ram {
            Some((most, reserve)) => Some(RamExperts::new(&gpu, experts, NX_EXPERTS, (EXPERT_BYTES, by_column), most, reserve)?),
            None => None,
        };
        Ok(NanoForward {
            streams: GpuStreams::new(&gpu, m)?,
            table: Table::on_host(&gpu, m, WIDE_MAX)?,
            layers,
            draft,
            g: m.g,
            mem: Memory::new(banks, n_routed, budget, n_ctx),
            ram,
            watch_ram: true,
            shared,
            encoder: None,
            n_vocab: s.n_vocab,
            top,
            long_cap: LONG_MAX,
            n: 0,
            undo: 0,
            gpu,
        })
    }

    pub fn set_encoder(&mut self, file: &'a Gguf) -> Result<(), String> {
        let v = Vision::open(file)?;
        if v.mm2.n_out != NS_WIDTH {
            return Err(format!("the image encoder makes rows of {} values, the model takes {NS_WIDTH}", v.mm2.n_out));
        }
        self.encoder = Some((file, v));
        Ok(())
    }

    /// `OnCard::encode`. With elastic memory the bank gives up slots until the encoder fits, and gets back what fits after.
    fn encode_with(&mut self, file: &Gguf, v: &Vision, images: &[Pixels]) -> Result<Vec<Vec<f32>>, String> {
        let need = GpuVision::weight_bytes(v) + images.iter().map(|(_, w, h)| GpuVision::work_bytes(v, *w, *h)).max().unwrap_or(0);
        self.gpu.sync()?;
        if !self.mem.make_room(&self.gpu, need)? {
            return Err(format!("no device memory left for the image encoder, {} MiB", need >> 20));
        }
        let (gpu, mem) = (&self.gpu, &mut self.mem);
        let vision = GpuVision::new(gpu, file, v)?;
        let out = images.iter().map(|(px, w, h)| vision.encode(gpu, v, px, *w, *h, &mut || mem.give_back_during(gpu), None)).collect();
        gpu.sync()?;
        // the scratch of the encoder's products is larger than the trunk needs
        gpu.trim_float_scratch()?;
        drop(vision);
        // before the first token the bank waits for the buffers of the first step, see `fit`
        if self.n > 0 {
            mem.settle(gpu)?;
        }
        out
    }

    /// `read_image`; with `steps` through `step_batch`, for a check: the same values.
    pub fn read_image_as(&mut self, rows: &[f32], nx: usize, ny: usize, steps: bool) -> Result<(), String> {
        let n = ((nx + 1) * ny).saturating_sub(1);
        if nx == 0 || ny == 0 || rows.len() != n * NS_WIDTH {
            return Err("an image's rows do not fit the model".into());
        }
        if n > self.long_cap {
            return Err(format!("an image of {n} rows: a read takes at most {}", self.long_cap));
        }
        // the rows are on the card while they are read: the bank makes room for them
        self.mem.make_room(&self.gpu, 4 * rows.len())?;
        let dev = self.gpu.upload(rows)?;
        self.streams.set_rows(Some(dev));
        let ids: Vec<u32> = (0..n as u32).map(|i| ROW | i).collect();
        let done = if steps { ids.chunks(T_MAX).try_for_each(|c| self.step_batch(c, false).map(|_| ())) } else { self.read(&ids) };
        // the kernels launched so far read the rows
        self.gpu.sync()?;
        self.streams.set_rows(None);
        self.undo = 0;
        done
    }

    /// The input of the output matrix for the `t` tokens of the last step: what the draft block reads.
    pub fn head_in(&self, t: usize) -> Result<Vec<Vec<f32>>, String> {
        self.gpu.sync()?;
        // the draft block writes over the work buffer
        let from = self.draft.as_ref().map_or_else(|| self.shared.x.slice(0, t).x, |d| d.heads(t));
        Ok(self.gpu.download(&from)?.chunks(NS_WIDTH).map(<[f32]>::to_vec).collect())
    }

    /// `Forward::draft`, with what the block was sure of, and its input of the output matrix at the last guess if `out`.
    pub fn guess(&mut self, token: u32, depth: usize, out: bool) -> Result<(Vec<Guess>, Vec<f32>), String> {
        self.fit(self.n + depth)?;
        let Self { gpu, streams, table, shared: w, ram, draft, .. } = self;
        let block = draft.as_mut().ok_or("the draft block is not loaded")?;
        let made = block.guess(gpu, streams, table, token, depth, w, ram.as_mut())?;
        Ok((made, if out { gpu.download(&w.x.slice(0, 1).x)? } else { Vec::new() }))
    }

    /// Guesses go on while the product of their shares is at least `sure`: 0 for always `depth` of them.
    pub fn set_sure(&mut self, sure: f32) {
        if let Some(d) = &mut self.draft {
            d.sure = sure;
        }
    }

    /// Experts copied to the card so far.
    pub fn uploads(&self) -> usize {
        self.mem.banks.uploads()
    }

    /// The experts in page-locked RAM, if there are any.
    pub fn ram(&self) -> Option<&RamExperts<'a>> {
        self.ram.as_ref()
    }

    /// Sets how many bytes of RAM they take, whatever other programs need from then on, see `RamExperts::resize`: for a check.
    pub fn resize_ram(&mut self, bytes: usize) -> Result<(), String> {
        self.watch_ram = false;
        self.ram.as_mut().map_or(Ok(()), |r| r.resize(&self.gpu, bytes))
    }

    /// `RamExperts::give_back`. A step does this by itself; while there are none it is the caller's part.
    pub fn give_back_ram(&mut self) -> Result<(), String> {
        self.ram.as_mut().map_or(Ok(()), |r| r.give_back(&self.gpu))
    }

    /// Tokens taken so far.
    pub fn len(&self) -> usize {
        self.n
    }

    fn load_all(&mut self, n: usize, s: &Conversation) -> Result<(), String> {
        self.fit(n)?;
        self.gpu.sync()?;
        for (b, h) in self.carried().zip(&s.state) {
            self.gpu.put(b, h)?;
        }
        let Self { gpu, layers, draft, .. } = self;
        let trunk = layers.iter_mut().filter_map(|l| if let Mixer::Attention(a) = &mut l.mixer { Some(a) } else { None });
        for (a, r) in trunk.chain(draft.as_mut().map(|d| &mut d.attn)).zip(&s.rows) {
            a.load(gpu, r)?;
        }
        if let (Some(d), Some(s)) = (draft, &s.draft) {
            d.load(gpu, s)?;
        }
        (self.n, self.undo) = (n, 0);
        Ok(())
    }

    fn attention(&mut self) -> impl Iterator<Item = &mut GpuAttention> + use<'_, 'a> {
        let trunk = self.layers.iter_mut().filter_map(|l| if let Mixer::Attention(a) = &mut l.mixer { Some(a) } else { None });
        trunk.chain(self.draft.as_mut().map(|d| &mut d.attn))
    }

    /// The history and the state of each recurrent layer.
    fn carried(&self) -> impl Iterator<Item = &DevBuf<f32>> + use<'_, 'a> {
        self.layers.iter().filter_map(|l| if let Mixer::Gdp(g) = &l.mixer { Some(g.carried()) } else { None }).flatten()
    }

    fn set_cap(&mut self, cap: usize) -> Result<(), String> {
        let Self { gpu, layers, draft, .. } = self;
        if let Some(d) = draft {
            d.attn.set_cap(gpu, cap)?;
        }
        for l in layers {
            if let Mixer::Attention(a) = &mut l.mixer {
                a.set_cap(gpu, cap)?;
            }
        }
        Ok(())
    }

    /// With elastic memory: the attention caches get room for `need` tokens, and the bank what they leave.
    fn fit(&mut self, need: usize) -> Result<(), String> {
        let Some(max_ctx) = self.mem.max_ctx() else { return Ok(()) };
        let (mut cap, mut n) = (max_ctx, 0);
        for a in self.attention() {
            (cap, n) = (a.cap(), n + 1);
        }
        if let Some(new) = self.mem.next_ctx(need, cap)? {
            let (all, largest) = GpuAttention::cap_bytes(new);
            // a cache is copied into its larger self, so the largest one is there twice for a moment
            if !self.mem.make_room(&self.gpu, n * (all - GpuAttention::cap_bytes(cap).0) + largest)? {
                return Err(format!("no device memory left for a context of {new} tokens"));
            }
            self.set_cap(new)?;
        } else if self.mem.is_settled() {
            return Ok(());
        }
        self.mem.settle(&self.gpu)
    }

    /// For a read of `t` tokens: a place in the scratch area for all of a layer's missing experts, and room for the experts to
    /// take more tokens at a time than the mixers, their inputs included, as far as the bank can give it up. Returns how many they take.
    fn grow_experts(&mut self, t: usize) -> Result<usize, String> {
        let Some(target) = self.mem.target() else { return Ok(WIDE_MAX) };
        let most = std::env::var("ELBOW_FFN_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(FFN_STEP);
        let mut step = t.min(most).div_ceil(WIDE_MAX).max(1) * WIDE_MAX;
        // the buffers that are there make way first
        self.shared.experts = FfnWork::new(&self.gpu, 1, self.top, None)?;
        loop {
            let mut slots = (NX_EXPERTS.saturating_sub(self.mem.slots()) + SCRATCH_SPARE).min(NX_EXPERTS);
            let area = |slots: usize| Scratch::Halves(slots, NX_EXPERTS);
            let fits = |slots: usize| crate::hip::allocated() + step * (FfnWork::token_bytes(self.top) + 2 * PartIn::BYTES) + area(slots).bytes() <= target;
            while !fits(slots) && self.mem.banks.drop_chunk(&self.gpu)? {
                slots = (slots + 1).min(NX_EXPERTS);
            }
            if fits(slots) || step == WIDE_MAX {
                let slots = if fits(slots) { area(slots) } else { SCRATCH };
                self.shared.experts = FfnWork::new(&self.gpu, step, self.top, Some(slots))?;
                return Ok(step);
            }
            step = (step / 2).div_ceil(WIDE_MAX) * WIDE_MAX;
        }
    }

    /// All of `tokens` through one layer, the mixer `WIDE_MAX` at a time, before the next layer starts: so a layer's experts
    /// are copied once. The bits are those of steps. Returns what is carried on after the first `at[i]` tokens, for each i.
    fn read_layers(&mut self, tokens: &[u32], at: &[usize]) -> Result<Vec<Carried>, String> {
        let (t, wide) = (tokens.len(), NS_STREAMS * NS_WIDTH);
        let chunks = runs(t, at);
        // for the time of the read: the streams of all tokens, what the last part made of them, and the experts' inputs
        let (mut all, mut step) = (None, WIDE_MAX);
        if chunks.len() > 1 {
            self.mem.make_room(&self.gpu, 4 * t * (wide + NS_WIDTH))?;
            let (res, made) = (self.gpu.alloc::<f32>(t * wide)?, self.gpu.alloc::<f32>(t * NS_WIDTH)?);
            step = self.grow_experts(t)?;
            all = Some((res, made, PartIn::new(&self.gpu, step)?, PartIn::new(&self.gpu, step)?));
        }
        let start = self.n == 0;
        let Self { gpu, streams, table, layers, draft, mem, ram, watch_ram, shared: w, .. } = self;
        let res_of = |c: usize, tc: usize| all.as_ref().map_or(w.res.slice(0, tc * wide), |a| a.0.slice(c * wide, tc * wide));
        for &(c, tc) in &chunks {
            streams.embd(gpu, table, &tokens[c..c + tc], &w.ids, &res_of(c, tc))?;
        }
        // what the last part made of a chunk; of several it is a copy in `all`, as they share the work buffers
        let keep = |c: usize, out: DevBuf<f32>| match &all {
            Some(a) => {
                let kept = a.1.slice(c * NS_WIDTH, out.len());
                gpu.copy(&out, &kept)?;
                Ok::<_, String>(kept)
            }
            None => Ok(out),
        };
        let (x_exp, routed) = all.as_ref().map_or((&w.x, &w.routed), |a| (&a.2, &a.3));
        let mut part = 0;
        let mut made: Vec<Option<DevBuf<f32>>> = chunks.iter().map(|_| None).collect();
        let groups = groups(&chunks, step);
        let mut carried: Vec<Carried> = at.iter().map(|_| Carried { state: Vec::new(), draft: None }).collect();
        // the place of `at` at which a chunk ends
        let place = |c: usize, tc: usize| at.iter().position(|a| *a == c + tc);
        for layer in layers.iter_mut() {
            for range in &groups {
                let (group, made) = (&chunks[range.clone()], &mut made[range.clone()]);
                let (first, tg) = (group[0].0, group.iter().map(|g| g.1).sum::<usize>());
                for (&(c, tc), made) in group.iter().zip(made.iter_mut()) {
                    mem.give_back(gpu, false)?;
                    if let Some(ram) = ram.as_mut().filter(|_| *watch_ram) {
                        ram.give_back(gpu)?;
                    }
                    let (res, routed) = (res_of(c, tc), routed.slice(c - first, tc));
                    streams.pass(gpu, part, &res, made.as_ref(), &w.x, &routed)?;
                    let out = match &mut layer.mixer {
                        Mixer::Gdp(l) => {
                            let out = l.run_wide(gpu, &w.k_gdp, &w.x, tc, &w.gdp)?;
                            if let Some(i) = place(c, tc) {
                                gpu.sync()?;
                                for b in l.carried() {
                                    carried[i].state.push(gpu.download(b)?);
                                }
                            }
                            out
                        }
                        Mixer::Attention(l) => l.run(gpu, &w.k_attn, &w.x, tc, &w.attn)?,
                    };
                    match &layer.ffn {
                        None => *made = Some(keep(c, out)?),
                        Some(FeedForward::Plain(l)) => {
                            streams.pass(gpu, part + 1, &res, Some(&out), &w.x, &routed)?;
                            *made = Some(keep(c, l.run(gpu, &w.k_ffn, &w.x, tc, &w.plain)?)?);
                        }
                        Some(FeedForward::Experts(_)) => streams.pass(gpu, part + 1, &res, Some(&out), &x_exp.slice(c - first, tc), &routed)?,
                    }
                }
                if let Some(FeedForward::Experts(l)) = &mut layer.ffn {
                    let out = l.run_wide(gpu, &w.k_ffn, x_exp, routed, tg, &mut w.experts, ram.as_mut(), groups.len() > 1)?.0;
                    for (&(c, tc), made) in group.iter().zip(made) {
                        *made = Some(keep(c, out.slice((c - first) * NS_WIDTH, tc * NS_WIDTH))?);
                    }
                }
            }
            part += 1 + layer.ffn.is_some() as usize;
        }
        if let Some(block) = draft {
            for (&(c, tc), made) in chunks.iter().zip(&made) {
                streams.pass(gpu, part, &res_of(c, tc), made.as_ref(), &w.x, &w.routed)?;
                block.see(gpu, streams, table, &tokens[c..c + tc], start && c == 0, w)?;
                if let Some(i) = place(c, tc) {
                    gpu.sync()?;
                    carried[i].draft = Some(block.keep(gpu)?);
                }
            }
        }
        // the launches so far read `all`; without the block nothing of the last part is carried on
        gpu.sync()?;
        Ok(carried)
    }

    /// The experts' buffers as steps and short reads use them.
    fn small_experts(&mut self) -> Result<(), String> {
        self.gpu.sync()?;
        self.shared.experts = FfnWork::new(&self.gpu, 1, self.top, None)?;
        self.shared.experts = FfnWork::new(&self.gpu, WIDE_MAX, self.top, Some(SCRATCH))?;
        Ok(())
    }
}

impl Forward for NanoForward<'_> {
    fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String> {
        let logits = self.step_batch(&[token], want_logits)?.pop();
        Ok(Step { layers: Vec::new(), head: Vec::new(), logits })
    }

    fn step_batch(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<Vec<f32>>, String> {
        let t = tokens.len();
        if t == 0 || t > T_MAX {
            return Err(format!("a step takes 1 to {T_MAX} tokens"));
        }
        self.mem.give_back(&self.gpu, true)?;
        if self.watch_ram {
            self.give_back_ram()?;
        }
        self.fit(self.n + t)?;
        let (gpu, w) = (&self.gpu, &self.shared);
        self.mem.banks.begin_step()?;
        // a step that fails half way leaves nothing to take back
        self.undo = 0;
        let res = w.res.slice(0, t * NS_STREAMS * NS_WIDTH);
        self.streams.embd(gpu, &self.table, tokens, &w.ids, &res)?;
        let mut part = 0;
        let mut out: Option<DevBuf<f32>> = None;
        for layer in &mut self.layers {
            self.streams.pass(gpu, part, &res, out.as_ref(), &w.x, &w.routed)?;
            part += 1;
            let mut made = match &mut layer.mixer {
                Mixer::Gdp(l) => l.run(gpu, &w.k_gdp, &w.x, t, &w.gdp)?,
                Mixer::Attention(l) => l.run(gpu, &w.k_attn, &w.x, t, &w.attn)?,
            };
            if let Some(ffn) = &mut layer.ffn {
                self.streams.pass(gpu, part, &res, Some(&made), &w.x, &w.routed)?;
                part += 1;
                made = match ffn {
                    FeedForward::Plain(l) => l.run(gpu, &w.k_ffn, &w.x, t, &w.plain)?,
                    FeedForward::Experts(l) => l.run(gpu, &w.k_ffn, &w.x, &w.routed, t, &w.experts, self.ram.as_mut())?.0,
                };
            }
            out = Some(made);
        }
        // to the head; also without logits, so that a step costs the same launches
        self.streams.pass(gpu, part, &res, out.as_ref(), &w.x, &w.routed)?;
        let mut logits = Vec::new();
        if want_logits {
            let y = w.logits.slice(0, t * self.n_vocab);
            self.streams.logits(gpu, &w.x, t, &y)?;
            gpu.sync()?;
            logits = gpu.download(&y)?.chunks(self.n_vocab).map(<[f32]>::to_vec).collect();
        }
        if let Some(block) = &mut self.draft {
            // after the logits, so that the card does it while the host chooses the next token
            block.see(gpu, &self.streams, &self.table, tokens, self.n == 0, w)?;
        }
        self.n += t;
        self.undo = t;
        Ok(logits)
    }

    fn long(&self) -> usize {
        self.long_cap
    }

    fn read(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.read_keeping(tokens, &[]).map(|_| ())
    }

    /// In steps if it is short, or if the experts are not in page-locked RAM. The copies are made while the read passes their
    /// places: to end it there would fetch the experts again for each.
    fn read_keeping(&mut self, tokens: &[u32], at: &[usize]) -> Result<Vec<Kept>, String> {
        if tokens.len() > self.long_cap {
            return Err(format!("a read takes at most {} tokens", self.long_cap));
        }
        if !at.is_empty() && (tokens.len() <= T_MAX || self.ram.is_none()) {
            return read_in_pieces(self, tokens, at);
        }
        if tokens.len() <= T_MAX || self.ram.is_none() {
            tokens.chunks(T_MAX).try_for_each(|c| self.step_batch(c, false).map(|_| ()))?;
            self.undo = 0;
            return Ok(Vec::new());
        }
        if !at.is_sorted_by(|a, b| a < b) || at.first().is_some_and(|a| *a == 0) || at.last().is_some_and(|a| *a >= tokens.len()) {
            return Err("the copies of a read are not at rising places inside it".into());
        }
        self.undo = 0;
        self.fit(self.n + tokens.len())?;
        if !self.shared.experts.can_read() {
            // a read before this one took the buffers along when it failed
            self.mem.make_room(&self.gpu, SCRATCH.bytes() + WIDE_MAX * FfnWork::token_bytes(self.top))?;
            self.small_experts()?;
        }
        let read = self.read_layers(tokens, at);
        if (tokens.len() > WIDE_MAX || !at.is_empty()) && self.mem.is_elastic() {
            // the bank takes the room back at the next step
            self.small_experts()?;
        }
        let before = self.n;
        let carried = read?;
        self.n += tokens.len();
        Ok(carried.into_iter().zip(at).map(|(c, a)| c.kept(before + a)).collect())
    }

    fn undo(&self) -> usize {
        self.undo
    }

    fn rollback(&mut self, n: usize) -> Result<(), String> {
        if n > self.undo {
            return Err(format!("cannot take back {n} tokens, only {}", self.undo));
        }
        self.n -= n;
        self.undo -= n;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Gdp(l) => l.back(n),
                Mixer::Attention(l) => l.truncate(self.n),
            }
        }
        if let Some(d) = &mut self.draft {
            d.back(n, self.n);
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), String> {
        self.gpu.sync()?;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Gdp(l) => l.reset(&self.gpu)?,
                Mixer::Attention(l) => l.truncate(0),
            }
        }
        if let Some(d) = &mut self.draft {
            d.reset();
        }
        (self.n, self.undo) = (0, 0);
        // a new pass starts with small caches again, and the bank gets their room at the next step
        if let Some(max_ctx) = self.mem.max_ctx() {
            self.mem.start_over();
            self.set_cap(Memory::first_ctx(true, max_ctx))?;
        }
        Ok(())
    }

    fn draft(&mut self, token: u32, depth: usize) -> Result<Vec<u32>, String> {
        let (made, _) = self.guess(token, depth, false)?;
        let sure = self.draft.as_ref().map_or(0.0, |d| d.sure);
        let mut chance = 1.0;
        // the last one may be one guess too many
        Ok(made
            .iter()
            .take_while(|g| {
                chance *= g.share;
                chance >= sure
            })
            .map(|g| g.token)
            .collect())
    }

    fn keep(&self) -> Result<Kept, String> {
        self.gpu.sync()?;
        let draft = self.draft.as_ref().map(|d| d.keep(&self.gpu)).transpose()?;
        let state = self.carried().map(|b| self.gpu.download(b)).collect::<Result<Vec<_>, _>>()?;
        Ok(Carried { state, draft }.kept(self.n))
    }

    fn restore(&mut self, kept: &Kept) -> Result<(), String> {
        let (n, k) = (kept.n(), kept.state::<Carried>()?);
        let held = |d: &GpuDraft| k.draft.as_ref().is_some_and(|k| d.holds(k));
        if n > self.n || !self.draft.as_ref().is_none_or(held) {
            return Err("a kept copy is not of this pass".into());
        }
        // the kernels launched so far read and write what is replaced
        self.gpu.sync()?;
        for (b, h) in self.carried().zip(&k.state) {
            self.gpu.put(b, h)?;
        }
        self.attention().for_each(|a| a.truncate(n));
        if let (Some(d), Some(k)) = (&mut self.draft, &k.draft) {
            d.restore(&self.gpu, k, n)?;
        }
        (self.n, self.undo) = (n, 0);
        Ok(())
    }

    fn can_save(&self) -> bool {
        true
    }

    fn save(&self) -> Result<Saved, String> {
        self.gpu.sync()?;
        let state = self.carried().map(|b| self.gpu.download(b)).collect::<Result<Vec<_>, _>>()?;
        let trunk = self.layers.iter().filter_map(|l| if let Mixer::Attention(a) = &l.mixer { Some(a) } else { None });
        let rows = trunk.chain(self.draft.as_ref().map(|d| &d.attn)).map(|a| a.save(&self.gpu)).collect::<Result<Vec<_>, _>>()?;
        let bytes = state.iter().map(|s| std::mem::size_of_val(s.as_slice())).sum::<usize>() + rows.iter().map(SavedRows::bytes).sum::<usize>();
        let draft = self.draft.as_ref().map(|d| d.save(&self.gpu)).transpose()?;
        Ok(Saved::new(self.n, bytes, Conversation { state, rows, draft }))
    }

    fn load(&mut self, s: &Saved) -> Result<(), String> {
        let all = s.state::<Conversation>()?;
        if all.draft.is_some() != self.draft.is_some() {
            return Err("a saved conversation is not of this pass".into());
        }
        self.reset()?;
        let loaded = self.load_all(s.n(), all);
        if loaded.is_err() {
            self.reset()?;
        }
        loaded
    }
}

impl OnCard for NanoForward<'_> {
    fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn memory(&self) -> &Memory {
        &self.mem
    }

    fn share_card(&mut self, reserve: usize) -> Result<bool, String> {
        self.mem.share(&self.gpu, reserve)
    }

    fn give_back(&mut self, grow: bool) -> Result<(), String> {
        self.mem.give_back(&self.gpu, grow)?;
        if self.watch_ram {
            self.give_back_ram()?;
        }
        Ok(())
    }

    fn experts_in_ram(&self) -> Option<usize> {
        self.ram.as_ref().map(RamExperts::bytes)
    }

    /// The block is there from the start, if its file was given: here only what it picks among.
    fn load_draft(&mut self, _n_ctx: usize, vocab: usize) -> Result<(), String> {
        let block = self.draft.as_mut().ok_or("this model's draft block is a file of its own: give it with --draft-model=<file>, or start without --draft")?;
        block.list = DraftList::new(self.g, self.n_vocab, vocab)?;
        Ok(())
    }

    fn encode(&mut self, images: &[Pixels]) -> Result<Vec<Vec<f32>>, String> {
        let (file, v) = self.encoder.take().ok_or("no image encoder")?;
        let rows = self.encode_with(file, &v, images);
        self.encoder = Some((file, v));
        rows
    }

    /// Between the lines of the grid stand the encoder's break rows: `ny - 1` rows more than cells.
    fn read_image(&mut self, rows: &[f32], nx: usize, ny: usize) -> Result<(), String> {
        self.read_image_as(rows, nx, ny, false)
    }

    fn set_long(&mut self, cap: usize) {
        self.long_cap = cap.max(1);
    }

    fn state(&self) -> Result<Vec<(String, Vec<f32>)>, String> {
        self.gpu.sync()?;
        let mut out = Vec::new();
        let rows = |of: &str, a: &GpuAttention, out: &mut Vec<(String, Vec<f32>)>| {
            for (name, rows, width) in [("keys", &a.rows.k, NA_HEAD), ("values", &a.rows.v, NA_HEAD), ("indexer", &a.rows.idx, NA_IDX)] {
                let bits = self.gpu.download(&rows.slice(0, a.len() * width))?;
                out.push((format!("{of} {name}"), bits.into_iter().map(f32::from).collect()));
            }
            Ok::<_, String>(())
        };
        for (il, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                Mixer::Gdp(g) => {
                    let [hist, state] = g.carried();
                    out.push((format!("layer {il} history"), self.gpu.download(hist)?));
                    out.push((format!("layer {il} state"), self.gpu.download(state)?));
                }
                Mixer::Attention(a) => rows(&format!("layer {il}"), a, &mut out)?,
            }
        }
        if let Some(d) = &self.draft {
            rows("draft block", &d.attn, &mut out)?;
            out.push(("draft block before".into(), self.gpu.download(&d.heads(1))?));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_is_cut_where_a_copy_is_due() {
        assert_eq!(runs(600, &[]), [(0, 256), (256, 256), (512, 88)]);
        assert_eq!(runs(600, &[10, 266, 590]), [(0, 10), (10, 256), (266, 256), (522, 68), (590, 10)]);
        assert_eq!(runs(5, &[2]), [(0, 2), (2, 3)]);
    }

    #[test]
    fn the_experts_take_as_many_runs_as_fit() {
        assert_eq!(groups(&runs(1100, &[]), 512), [0..2, 2..4, 4..5]);
        // 10 + 256 + 246, then the rest
        assert_eq!(groups(&runs(600, &[10, 512]), 512), [0..3, 3..4]);
        assert_eq!(groups(&runs(600, &[10]), 256), [0..1, 1..2, 2..3, 3..4]);
    }
}
