//! Mistral 5 Nano's forward pass on the card: steps of up to `T_MAX` tokens, of which each can be taken back. Text
//! only, without the draft block. A read goes in steps too. The generator does not use it yet.

use crate::bank::Banks;
use crate::forward::{Forward, Step};
use crate::hip::{DevBuf, Gpu, NaKernels, PartIn, NS_STREAMS, NS_WIDTH, NX_EXPERTS, T_MAX};
use crate::nano::gpu_attention::{AttnWeights, AttnWork, GpuAttention};
use crate::nano::gpu_ffn::{FfnKernels, FfnWeights, FfnWork, GpuFfn, GpuPlain, PlainWork, EXPERT_BYTES};
use crate::nano::gpu_gdp::{GdpLayerKernels, GdpWeights, GdpWork, GpuGdp};
use crate::nano::gpu_streams::{GpuStreams, Table};
use crate::nano::model::Nano;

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
struct Shared {
    k_gdp: GdpLayerKernels,
    k_attn: NaKernels,
    k_ffn: FfnKernels,
    gdp: GdpWork,
    attn: AttnWork,
    plain: PlainWork,
    experts: FfnWork,
    /// the streams of a step's tokens: [T_MAX][NS_STREAMS][NS_WIDTH]
    res: DevBuf<f32>,
    x: PartIn,
    /// the input of the layer's experts, made before its mixer runs
    routed: PartIn,
    ids: DevBuf<i32>,
    logits: DevBuf<f32>,
}

pub struct NanoForward<'a> {
    gpu: Gpu,
    streams: GpuStreams,
    table: Table<'a>,
    layers: Vec<Layer<'a>>,
    banks: Banks,
    shared: Shared,
    n_vocab: usize,
    /// tokens taken so far, and how many of the last ones can still be taken back
    n: usize,
    undo: usize,
}

impl<'a> NanoForward<'a> {
    /// `n_ctx`: tokens the attention caches hold. `n_slots`: experts kept on the card, per layer with experts. The others
    /// are copied from the file's mapping when they are chosen.
    pub fn new(m: &Nano<'a>, n_ctx: usize, n_slots: usize) -> Result<NanoForward<'a>, String> {
        let (gpu, s) = (Gpu::new()?, &m.s);
        let top = s.n_expert_used;
        // the bank counts only the layers that have experts
        let n_routed = s.ff_exp.iter().filter(|w| **w > 0).count();
        let banks = Banks::new(&gpu, &vec![EXPERT_BYTES; n_routed], n_slots, NX_EXPERTS, T_MAX * top, false, false)?;
        let mut layers = Vec::with_capacity(s.n_layer);
        let mut place = 0;
        for il in 0..s.n_layer {
            let mixer = if s.recurrent[il] {
                Mixer::Gdp(GpuGdp::new(&gpu, &GdpWeights::of(m, il)?)?)
            } else {
                Mixer::Attention(GpuAttention::new(&gpu, &AttnWeights::of(m, il)?, n_ctx)?)
            };
            let ffn = if s.ff_exp[il] > 0 {
                place += 1;
                Some(FeedForward::Experts(GpuFfn::new(&gpu, &FfnWeights::of(m, il)?, place - 1, banks.of(place - 1))?))
            } else if s.ff[il] > 0 {
                Some(FeedForward::Plain(GpuPlain::new(&gpu, m, il)?))
            } else {
                None
            };
            layers.push(Layer { mixer, ffn });
        }
        let shared = Shared {
            k_gdp: GdpLayerKernels::new(&gpu)?,
            k_attn: NaKernels::new(&gpu)?,
            k_ffn: FfnKernels::new(&gpu)?,
            gdp: GdpWork::new(&gpu, T_MAX)?,
            attn: AttnWork::new(&gpu, T_MAX, s.idx_top_k, n_ctx)?,
            plain: PlainWork::new(&gpu, T_MAX, s.ff.iter().copied().max().unwrap_or(0))?,
            experts: FfnWork::new(&gpu, T_MAX, top, None)?,
            res: gpu.alloc(T_MAX * NS_STREAMS * NS_WIDTH)?,
            x: PartIn::new(&gpu, T_MAX)?,
            routed: PartIn::new(&gpu, T_MAX)?,
            ids: gpu.alloc(T_MAX)?,
            logits: gpu.alloc(T_MAX * s.n_vocab)?,
        };
        Ok(NanoForward {
            streams: GpuStreams::new(&gpu, m)?,
            table: Table::on_host(&gpu, m, T_MAX)?,
            layers,
            banks,
            shared,
            n_vocab: s.n_vocab,
            n: 0,
            undo: 0,
            gpu,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Experts copied to the card so far.
    pub fn uploads(&self) -> usize {
        self.banks.uploads()
    }

    /// Tokens taken so far.
    pub fn len(&self) -> usize {
        self.n
    }
}

impl Forward for NanoForward<'_> {
    fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String> {
        let logits = self.step_batch(&[token], want_logits)?.pop();
        Ok(Step { layers: Vec::new(), head: Vec::new(), logits })
    }

    fn step_batch(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<Vec<f32>>, String> {
        let (gpu, w, t) = (&self.gpu, &self.shared, tokens.len());
        if t == 0 || t > T_MAX {
            return Err(format!("a step takes 1 to {T_MAX} tokens"));
        }
        self.banks.begin_step()?;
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
                    FeedForward::Experts(l) => l.run(gpu, &w.k_ffn, &w.x, &w.routed, t, &w.experts)?.0,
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
        self.n += t;
        self.undo = t;
        Ok(logits)
    }

    fn read(&mut self, tokens: &[u32]) -> Result<(), String> {
        tokens.chunks(T_MAX).try_for_each(|c| self.step_batch(c, false).map(|_| ()))?;
        self.undo = 0;
        Ok(())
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
        (self.n, self.undo) = (0, 0);
        Ok(())
    }
}
