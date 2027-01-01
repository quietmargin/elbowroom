//! The feed-forward parts on the card: the plain ones, and those with 512 experts, of which a token uses 10. The chosen
//! experts are copied into a bank of slots, see `bank.rs`; one expert that every token uses is always on the card.

use crate::bank::{ExpertBank, Experts};
use crate::hip::{regroup, DevBuf, Gpu, Kernel, NxKernels, NxMatrix, PartIn, Shared, NS_WIDTH, NX_EXPERTS, NX_FF, NX_LATENT, NX_MATRIX, T_MAX};
use crate::nano::model::Nano;
use crate::quant::Matrix;
use crate::ram::RamExperts;
use crate::read_experts::{by_expert, ReadExperts, Round};
use std::cell::RefCell;
use std::rc::Rc;

/// Bytes of an expert.
pub const EXPERT_BYTES: usize = 2 * NX_MATRIX;
/// The input of the last product of a layer with experts: the shared expert's inner values, then the normed sum of the
/// routed ones.
const JOINED: usize = NX_FF + NX_LATENT;

pub struct FfnKernels {
    nx: NxKernels,
    mv_f32: Kernel,
    mv_q8: Kernel,
    quant: Kernel,
}

impl FfnKernels {
    pub fn new(gpu: &Gpu) -> Result<FfnKernels, String> {
        Ok(FfnKernels { nx: NxKernels::new(gpu)?, mv_f32: gpu.kernel("elb_mv_f32")?, mv_q8: gpu.kernel("elb_mv_q8_0")?, quant: gpu.kernel("elb_quant_q8_0")? })
    }
}

/// A plain feed-forward part: up, the activation, down.
pub struct GpuPlain {
    up: DevBuf<u8>,
    /// as the file has it: its rows are too long for the products of `regroup`
    down: DevBuf<u8>,
    width: usize,
}

/// Work buffers of the plain parts for up to `cap` tokens.
pub struct PlainWork {
    hidden: DevBuf<f32>,
    q: (DevBuf<i8>, DevBuf<f32>),
    out: DevBuf<f32>,
}

impl PlainWork {
    pub fn new(gpu: &Gpu, cap: usize, width: usize) -> Result<PlainWork, String> {
        let n = cap * width;
        Ok(PlainWork { hidden: gpu.alloc(n)?, q: (gpu.alloc(n)?, gpu.alloc(n / 32)?), out: gpu.alloc(cap * NS_WIDTH)? })
    }
}

impl GpuPlain {
    pub fn new(gpu: &Gpu, m: &Nano, il: usize) -> Result<GpuPlain, String> {
        let width = m.s.ff[il];
        let up = m.q8(&format!("blk.{il}.ffn_up.weight"), NS_WIDTH, width)?;
        let down = m.q8(&format!("blk.{il}.ffn_down.weight"), width, NS_WIDTH)?;
        Ok(GpuPlain { up: gpu.upload(&regroup(&[&up]))?, down: gpu.upload(down.data)?, width })
    }

    /// The part for `t` tokens from their inputs in `x`, and their outputs: [t][NS_WIDTH].
    pub fn run(&self, gpu: &Gpu, k: &FfnKernels, x: &PartIn, t: usize, w: &PlainWork) -> Result<DevBuf<f32>, String> {
        let (n, (q, d)) = (self.width, &w.q);
        gpu.mvg_q8_0(&self.up, NS_WIDTH, n, &x.q, &x.d, &w.hidden, 1.0, 0, t, NS_WIDTH, n)?;
        gpu.nx_act(&k.nx, &w.hidden, t, n, q, d, n)?;
        gpu.mv_q8_0_n(&k.mv_q8, &self.down, n, NS_WIDTH, q, d, &w.out, 1.0, 0, t, n, NS_WIDTH)?;
        Ok(w.out.slice(0, t * NS_WIDTH))
    }
}

/// The weights of a layer with experts as they go to the card.
pub struct FfnWeights<'a> {
    pub router: Vec<f32>,
    pub bias: Vec<f32>,
    pub latent_down: Matrix<'a>,
    pub latent_up: Matrix<'a>,
    pub latent_norm: Vec<f32>,
    pub shared_up: Matrix<'a>,
    pub shared_down: Matrix<'a>,
    pub experts: Experts<'a>,
    pub top: usize,
    pub scale: f32,
    pub eps: f32,
}

impl<'a> FfnWeights<'a> {
    pub fn of(m: &Nano<'a>, il: usize) -> Result<FfnWeights<'a>, String> {
        let s = &m.s;
        if (s.n_embd, s.latent, s.ff_exp[il], s.n_expert) != (NS_WIDTH, NX_LATENT, NX_FF, NX_EXPERTS) {
            return Err(format!("layer {il}: {} experts of {} by {}: the kernels are not made for them", s.n_expert, s.latent, s.ff_exp[il]));
        }
        let name = |t: &str| format!("blk.{il}.{t}");
        let q8 = |t: &str, n_in, n_out| m.q8(&name(t), n_in, n_out);
        Ok(FfnWeights {
            router: m.f32s(&name("ffn_gate_inp.weight"), NS_WIDTH * NX_EXPERTS)?,
            bias: m.f32s(&name("exp_probs_b.bias"), NX_EXPERTS)?,
            latent_down: q8("ffn_latent_down.weight", NS_WIDTH, NX_LATENT)?,
            latent_up: q8("ffn_latent_up.weight", NX_LATENT, NS_WIDTH)?,
            latent_norm: m.f32s(&name("ffn_routed_norm.weight"), NX_LATENT)?,
            shared_up: q8("ffn_up_shexp.weight", NS_WIDTH, NX_FF)?,
            shared_down: q8("ffn_down_shexp.weight", NX_FF, NS_WIDTH)?,
            experts: [m.stack(&name("ffn_up_exps.weight"), NX_LATENT, NX_FF)?, m.stack(&name("ffn_down_exps.weight"), NX_FF, NX_LATENT)?, &[]],
            top: s.n_expert_used,
            scale: s.expert_scale as f32,
            eps: s.rms_eps as f32,
        })
    }
}

/// Work buffers of the layers with experts for up to `cap` tokens at once, which all of them share.
pub struct FfnWork {
    logits: DevBuf<f32>,
    ids: DevBuf<i32>,
    pub weights: DevBuf<f32>,
    small: DevBuf<f32>,
    small_q: (DevBuf<i8>, DevBuf<f32>),
    /// per selection, before and after the activation
    hidden: DevBuf<f32>,
    hidden_q: (DevBuf<i8>, DevBuf<f32>),
    down: DevBuf<f32>,
    shared: DevBuf<f32>,
    joined: (DevBuf<i8>, DevBuf<f32>),
    out: DevBuf<f32>,
    /// for reads
    lists: Option<(ReadExperts, DevBuf<i32>)>,
    cap: usize,
}

impl FfnWork {
    /// `scratch`: experts a read can hold outside the bank at a time; none if there are no reads.
    pub fn new(gpu: &Gpu, cap: usize, top: usize, scratch: Option<usize>) -> Result<FfnWork, String> {
        let sel = cap * top;
        let lists = match scratch {
            Some(slots) => Some((ReadExperts::new(gpu, NX_EXPERTS, sel, slots, EXPERT_BYTES)?, gpu.alloc(3 * (NX_EXPERTS + sel / 32 + 1))?)),
            None => None,
        };
        Ok(FfnWork {
            logits: gpu.alloc(cap * NX_EXPERTS)?,
            ids: gpu.alloc(sel)?,
            weights: gpu.alloc(sel)?,
            small: gpu.alloc(cap * NX_LATENT)?,
            small_q: (gpu.alloc(cap * NX_LATENT)?, gpu.alloc(cap * NX_LATENT / 32)?),
            hidden: gpu.alloc(sel * NX_FF)?,
            hidden_q: (gpu.alloc(sel * NX_FF)?, gpu.alloc(sel * NX_FF / 32)?),
            down: gpu.alloc(sel * NX_LATENT)?,
            shared: gpu.alloc(cap * NX_FF)?,
            joined: (gpu.alloc(cap * JOINED)?, gpu.alloc(cap * JOINED / 32)?),
            out: gpu.alloc(cap * NS_WIDTH)?,
            lists,
            cap,
        })
    }

    /// Bytes of these buffers for each token of `cap`, the scratch area left out.
    pub fn token_bytes(top: usize) -> usize {
        // values of 4 bytes, and rounded ones of 1 with a scale of 4 for each 32
        let (wide, rounded) = (4, |n: usize| n + n / 8);
        let each = wide * (NX_EXPERTS + NX_LATENT + NX_FF + NS_WIDTH) + rounded(NX_LATENT) + rounded(JOINED);
        each + top * (wide * (NX_FF + NX_LATENT + 3) + rounded(NX_FF) + 1)
    }

    pub fn can_read(&self) -> bool {
        self.lists.is_some()
    }
}

/// A layer with experts. The router and the experts take an input of their own (`routed`), which is made before the
/// layer's mixer runs; the shared expert takes `x`.
pub struct GpuFfn<'a> {
    router: DevBuf<f32>,
    bias: DevBuf<f32>,
    latent_down: DevBuf<u8>,
    latent_norm: DevBuf<f32>,
    shared_up: DevBuf<u8>,
    /// the shared expert's down matrix and the way up from the experts' width, side by side: one product, and their sum
    joined: DevBuf<u8>,
    experts: Experts<'a>,
    top: usize,
    scale: f32,
    eps: f32,
    /// the layer's number in its bank
    place: usize,
    bank: Rc<RefCell<ExpertBank>>,
    /// what the host and the device tell each other in a step
    ids: Shared<i32>,
    slots: Shared<i32>,
    uniq: Shared<i32>,
    plan_log: Shared<i32>,
    /// the tokens of a plan the host has not followed yet
    planned: usize,
}

impl<'a> GpuFfn<'a> {
    pub fn new(gpu: &Gpu, w: &FfnWeights<'a>, place: usize, bank: Rc<RefCell<ExpertBank>>) -> Result<GpuFfn<'a>, String> {
        let rows: Vec<u8> = (0..NS_WIDTH).flat_map(|r| [w.shared_down.row(r), w.latent_up.row(r)].concat()).collect();
        let joined = Matrix { data: &rows, n_in: JOINED, ..w.shared_down };
        let sel = T_MAX * w.top;
        Ok(GpuFfn {
            router: gpu.upload(&w.router)?,
            bias: gpu.upload(&w.bias)?,
            latent_down: gpu.upload(&regroup(&[&w.latent_down]))?,
            latent_norm: gpu.upload(&w.latent_norm)?,
            shared_up: gpu.upload(&regroup(&[&w.shared_up]))?,
            joined: gpu.upload(&regroup(&[&joined]))?,
            experts: w.experts,
            top: w.top,
            scale: w.scale,
            eps: w.eps,
            place,
            bank,
            ids: gpu.shared(sel)?,
            slots: gpu.shared(sel)?,
            uniq: gpu.shared(5 * sel)?,
            plan_log: gpu.shared(1 + 2 * sel)?,
            planned: 0,
        })
    }

    /// Before a step's first layer: `ExpertBank::begin_step` of the layer's bank.
    pub fn begin_step(&self) -> Result<(), String> {
        self.bank.borrow_mut().begin_step()
    }

    /// Which experts, with what weights, and the input they take.
    fn route(&self, gpu: &Gpu, k: &FfnKernels, routed: &PartIn, ids: &DevBuf<i32>, t: usize, w: &FfnWork) -> Result<(), String> {
        gpu.mv_f32_n(&k.mv_f32, &self.router, &routed.x.slice(0, t * NS_WIDTH), &w.logits.slice(0, t * NX_EXPERTS), t)?;
        gpu.nx_route(&k.nx, &w.logits, &self.bias, t, (self.top, self.scale), ids, &w.weights)?;
        gpu.mvg_q8_0(&self.latent_down, NS_WIDTH, NX_LATENT, &routed.q, &routed.d, &w.small, 1.0, 0, t, NS_WIDTH, NX_LATENT)?;
        gpu.quant_q8_0(&k.quant, &w.small, t * NX_LATENT, &w.small_q.0, &w.small_q.1)
    }

    /// The shared expert up to its last product.
    fn shared(&self, gpu: &Gpu, k: &FfnKernels, x: &PartIn, t: usize, w: &FfnWork) -> Result<(), String> {
        gpu.mvg_q8_0(&self.shared_up, NS_WIDTH, NX_FF, &x.q, &x.d, &w.shared, 1.0, 0, t, NS_WIDTH, NX_FF)?;
        gpu.nx_act(&k.nx, &w.shared, t, NX_FF, &w.joined.0, &w.joined.1, JOINED)
    }

    /// From the experts' outputs to the layer's.
    fn finish(&self, gpu: &Gpu, k: &FfnKernels, t: usize, w: &FfnWork) -> Result<DevBuf<f32>, String> {
        let (q, d) = &w.joined;
        // the experts' part of each token's row
        let to = (&q.slice(NX_FF, t * JOINED - NX_FF), &d.slice(NX_FF / 32, (t * JOINED - NX_FF) / 32), JOINED);
        gpu.nx_sum(&k.nx, &w.down, &w.weights, (t, self.top), (&self.latent_norm, self.eps), to)?;
        gpu.mvg_q8_0(&self.joined, JOINED, NS_WIDTH, q, d, &w.out, 1.0, 0, t, JOINED, NS_WIDTH)?;
        Ok(w.out.slice(0, t * NS_WIDTH))
    }

    /// The layer for up to `T_MAX` tokens, and the experts chosen, token after token. Where the device places the experts
    /// itself they come from `settle`, which the caller owes; the list here is then empty.
    /// `ram`: where the missing ones are copied from, by the layer's place there as in the bank; None for the model file.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        k: &FfnKernels,
        x: &PartIn,
        routed: &PartIn,
        t: usize,
        w: &FfnWork,
        ram: Option<&mut RamExperts>,
    ) -> Result<(DevBuf<f32>, Vec<u32>), String> {
        if t == 0 || t > T_MAX.min(w.cap) || self.planned > 0 {
            return Err("experts: too many tokens for a step, or a plan that is not settled".into());
        }
        let sel = t * self.top;
        let ids = self.ids.dev().slice(0, sel);
        self.ids.write(&vec![-1; sel]);
        self.route(gpu, k, routed, &ids, t, w)?;
        // the device works on this while the host places the experts
        self.shared(gpu, k, x, t, w)?;
        let mut bank = self.bank.borrow_mut();
        let (experts, uniq) = if bank.on_device() {
            self.plan_log.write(&vec![-1; 1 + 2 * sel]);
            let uniq = self.uniq.dev().slice(0, sel * 5);
            bank.launch_plan(gpu, self.place, &ids, sel, &self.slots.dev().slice(0, sel), &uniq, &self.plan_log.dev(), false)?;
            self.planned = t;
            (Vec::new(), uniq)
        } else {
            let experts = in_range(&gpu.await_ids(&self.ids, sel)?)?;
            let slots = match ram {
                Some(ram) => {
                    ram.fetch(gpu, self.place, &bank.place(self.place, &experts, t)?)?;
                    bank.slots_of(self.place, &experts)?
                }
                None => bank.plan(gpu, self.place, &experts, t, self.experts)?,
            };
            let uniq = Gpu::uniq_slots(&slots)?;
            self.uniq.write(&uniq);
            (experts, self.uniq.dev().slice(0, uniq.len()))
        };
        let (xq, xd) = (w.small_q.0.slice(0, t * NX_LATENT), w.small_q.1.slice(0, t * NX_LATENT / 32));
        gpu.mx_step(&k.nx, NxMatrix::Up, bank.mem(), &uniq, sel, &xq, &xd, &w.hidden)?;
        gpu.nx_act(&k.nx, &w.hidden, sel, NX_FF, &w.hidden_q.0, &w.hidden_q.1, NX_FF)?;
        let (hq, hd) = (w.hidden_q.0.slice(0, sel * NX_FF), w.hidden_q.1.slice(0, sel * NX_FF / 32));
        gpu.mx_step(&k.nx, NxMatrix::Down, bank.mem(), &uniq, sel, &hq, &hd, &w.down)?;
        Ok((self.finish(gpu, k, t, w)?, experts))
    }

    /// After a `run` whose experts the device placed: waits for its plan and lets the bank follow it. Returns the experts.
    /// Must come before the layer runs again and before the bank's next `begin_step`.
    pub fn settle(&mut self, gpu: &Gpu) -> Result<Vec<u32>, String> {
        let t = std::mem::take(&mut self.planned);
        if t == 0 {
            return Ok(Vec::new());
        }
        const WAIT: u128 = 200_000;
        let n = gpu.await_ids_for(&self.plan_log, 1, WAIT)?[0];
        if n < 0 {
            return Err("the expert bank is smaller than one step's experts".into());
        }
        // a value the device wrote earlier can reach the host later than the count: wait for each
        let log = gpu.await_ids_for(&self.plan_log, 1 + 2 * n as usize, WAIT)?;
        let copied: Vec<(u32, usize)> = log[1..].chunks(2).map(|c| (c[0] as u32, c[1] as usize)).collect();
        let experts = in_range(&gpu.await_ids_for(&self.ids, t * self.top, WAIT)?)?;
        self.bank.borrow_mut().follow(self.place, &experts, t, &copied)?;
        Ok(experts)
    }

    /// `run` for any number of tokens `w` has room for, the same bits. The host waits for the device once and reads the
    /// router's choice; each distinct expert is then read once. The bank does not change. `ram`: as for `run`; None for a
    /// bank that has them in page-locked memory itself.
    pub fn run_wide(
        &mut self,
        gpu: &Gpu,
        k: &FfnKernels,
        x: &PartIn,
        routed: &PartIn,
        t: usize,
        w: &mut FfnWork,
        mut ram: Option<&mut RamExperts>,
    ) -> Result<(DevBuf<f32>, Vec<u32>), String> {
        if t == 0 || t > w.cap || self.planned > 0 {
            return Err("experts: too many tokens for a read, or a plan that is not settled".into());
        }
        let sel = t * self.top;
        let ids = w.ids.slice(0, sel);
        self.route(gpu, k, routed, &ids, t, w)?;
        self.shared(gpu, k, x, t, w)?;
        gpu.sync()?;
        let chosen = gpu.download(&ids)?;
        let experts = in_range(&chosen)?;
        let by_exp = by_expert(&chosen, NX_EXPERTS).ok_or("experts: a choice out of range")?;
        let mut bank = self.bank.borrow_mut();
        let (lists, work) = w.lists.as_mut().ok_or("experts: no room for a read")?;
        let found = lists.list(gpu, &bank, self.place, &by_exp, ram.is_none())?;
        // per round its products' work, as (first int, ints)
        let (mut entries, mut parts) = (Vec::new(), Vec::new());
        for r in &found.rounds {
            let of = Gpu::mvq_work((r.first..r.first + r.count).map(|e| found.span[2 * e + 1] as usize));
            parts.push((entries.len(), of.len()));
            entries.extend(of);
        }
        gpu.put(work, &entries)?;
        let (xq, xd) = (w.small_q.0.slice(0, t * NX_LATENT), w.small_q.1.slice(0, t * NX_LATENT / 32));
        let (hq, hd) = (w.hidden_q.0.slice(0, sel * NX_FF), w.hidden_q.1.slice(0, sel * NX_FF / 32));
        for (r, &Round { first, count, .. }) in found.rounds.iter().enumerate() {
            match ram.as_deref_mut() {
                Some(ram) => {
                    let copies = found.copies(r);
                    if r > 0 && !copies.is_empty() {
                        // the copies of the round before read the same lists
                        gpu.sync()?;
                    }
                    ram.fetch(gpu, self.place, &copies)?;
                }
                None => lists.fetch(gpu, &mut bank, &found, r)?,
            }
            let at = (&lists.addr.slice(first, count), &lists.span.slice(2 * first, 2 * count));
            let work = work.slice(parts[r].0, parts[r].1);
            gpu.mx_read(&k.nx, NxMatrix::Up, at, &lists.sels, sel, &work, &xq, &xd, &w.hidden)?;
            // over all selections: those of a later round are done again then
            gpu.nx_act(&k.nx, &w.hidden, sel, NX_FF, &hq, &hd, NX_FF)?;
            gpu.mx_read(&k.nx, NxMatrix::Down, at, &lists.sels, sel, &work, &hq, &hd, &w.down)?;
        }
        Ok((self.finish(gpu, k, t, w)?, experts))
    }
}

/// The router's choice as the host gets it; what is not an expert comes from values that are not finite.
fn in_range(chosen: &[i32]) -> Result<Vec<u32>, String> {
    match chosen.iter().position(|e| *e < 0 || *e as usize >= NX_EXPERTS) {
        Some(at) => Err(format!("the router chose expert {} at place {at}: its input is not finite, or the launch failed", chosen[at])),
        None => Ok(chosen.iter().map(|e| *e as u32).collect()),
    }
}
