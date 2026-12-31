//! One layer's feed-forward part on the GPU with the plain kernels.
//! The routed experts are far too many to keep on the card, so the chosen ones are copied into a bank of
//! slots on first use, see `bank.rs`. The host reads the router's choice back to do that, as llama.cpp does today.

use crate::bank::{ExpertBank, Experts};
use crate::hip::{mvw_q6_name, DevBuf, Gpu, Kernel, LayerOut, Shared, MVS_MIN, T_MAX};
use crate::quant::Format;
use crate::qwen4::ffn::FfnOut;
use crate::qwen4::gpu_hc::MixedQ;
use crate::qwen4::model::{FfnWeights, Model};
use std::cell::RefCell;
use std::rc::Rc;

pub struct FfnKernels {
    mv_f32: Kernel,
    mv2_f32: Kernel,
    route: Kernel,
    quant_k: Kernel,
    mv_q6: Kernel,
    mv2_q6: Kernel,
    quant_0: Kernel,
    mv_q8_sel: Kernel,
    swiglu_0: Kernel,
    swiglu_k: Kernel,
    sum: Kernel,
    // for a wide step
    mvw_q6_in: Kernel,
    mvw_q6_down: Kernel,
    mvs_q6_down: Kernel,
    // in tiles, see `Gpu::q6_tiles`
    tiles_q6: Tiles,
    tiles_q5: Tiles,
    tiles_q4: Tiles,
}

/// The products in tiles for experts of one format.
struct Tiles {
    /// a read's gate or up
    read_in: Kernel,
    /// a step's gate and up together
    step_in: Kernel,
    /// the down matrix of a read and of a step; no file has it in Q4_K
    down: Option<(Kernel, Kernel)>,
}

impl Tiles {
    fn new(gpu: &Gpu, fmt: &str, down: bool) -> Result<Tiles, String> {
        Ok(Tiles {
            read_in: gpu.kernel(&format!("elb_mvq_{fmt}_b3"))?,
            step_in: gpu.kernel(&format!("elb_mvqs2_{fmt}"))?,
            down: if down { Some((gpu.kernel(&format!("elb_mvq_{fmt}_b1"))?, gpu.kernel(&format!("elb_mvqs_{fmt}"))?)) } else { None },
        })
    }
}

impl FfnKernels {
    fn tiles(&self, fmt: Format) -> Result<&Tiles, String> {
        match fmt {
            Format::Q6K => Ok(&self.tiles_q6),
            Format::Q5K => Ok(&self.tiles_q5),
            Format::Q4K => Ok(&self.tiles_q4),
            _ => Err(format!("no products in tiles for {fmt:?}")),
        }
    }

    /// The kernels for a down matrix in `fmt`, of a read and of a step.
    fn tiles_down(&self, fmt: Format) -> Result<&(Kernel, Kernel), String> {
        self.tiles(fmt)?.down.as_ref().ok_or_else(|| format!("no kernels for a down matrix in {fmt:?}"))
    }

    pub fn new(gpu: &Gpu, m: &Model) -> Result<FfnKernels, String> {
        Ok(FfnKernels {
            mvw_q6_in: gpu.kernel(&mvw_q6_name(m.hp.n_embd, 1, true))?,
            mvw_q6_down: gpu.kernel(&mvw_q6_name(m.hp.n_ff, 4, false))?,
            mvs_q6_down: gpu.kernel("elb_mvs_q6_k")?,
            tiles_q6: Tiles::new(gpu, "q6_k", true)?,
            tiles_q5: Tiles::new(gpu, "q5_k", true)?,
            tiles_q4: Tiles::new(gpu, "q4_k", false)?,
            mv_f32: gpu.kernel("elb_mv_f32")?,
            mv2_f32: gpu.kernel("elb_mv2_f32")?,
            route: gpu.kernel("elb_route")?,
            quant_k: gpu.kernel("elb_quant_q8_k")?,
            mv_q6: gpu.kernel("elb_mv_q6_k")?,
            mv2_q6: gpu.kernel("elb_mv2_q6_k")?,
            quant_0: gpu.kernel("elb_quant_q8_0")?,
            mv_q8_sel: gpu.kernel("elb_mv_q8_0_sel")?,
            swiglu_0: gpu.kernel("elb_swiglu_q8_0")?,
            swiglu_k: gpu.kernel("elb_swiglu_q8_k")?,
            sum: gpu.kernel("elb_ffn_sum")?,
        })
    }
}

/// The work buffers of a wide step, which all layers share, and the scratch area for the experts the bank does
/// not hold.
pub struct FfnWide {
    logits: DevBuf<f32>,
    ids: DevBuf<i32>,
    weights: DevBuf<f32>,
    sh_hidden: DevBuf<f32>,
    shq: DevBuf<i8>,
    shd: DevBuf<f32>,
    shexp: DevBuf<f32>,
    shared_gate: DevBuf<f32>,
    gate: DevBuf<f32>,
    up: DevBuf<f32>,
    hidden: DevBuf<f32>,
    hq: DevBuf<i8>,
    hd: DevBuf<f32>,
    down: DevBuf<f32>,
    moe_out: DevBuf<f32>,
    out: DevBuf<f32>,
    /// per distinct expert of a layer: where it is, and its selections in `sels`, see `Gpu::mvw_q6_k`
    addr: DevBuf<u64>,
    span: DevBuf<i32>,
    sels: DevBuf<i32>,
    /// the down product's lists: the experts with few selections as `addr` and `span`, the others as the work
    /// list of `Gpu::mvs_q6_k`
    few_addr: DevBuf<u64>,
    few_span: DevBuf<i32>,
    work: DevBuf<i32>,
    /// per expert to fetch: its record in page-locked memory and where it goes in `scratch`
    src_off: DevBuf<u64>,
    dst: DevBuf<u64>,
    scratch: DevBuf<u8>,
    scratch_slots: usize,
    /// the layer whose experts the scratch area holds, and the expert in each slot
    kept_il: usize,
    slot_exp: Vec<Option<usize>>,
}

impl FfnWide {
    /// Buffers for `cap` tokens and a scratch area of `scratch_slots` experts.
    pub fn new(gpu: &Gpu, m: &Model, cap: usize, scratch_slots: usize) -> Result<FfnWide, String> {
        let hp = &m.hp;
        let (n, ff, top, ne) = (hp.n_embd, hp.n_ff, hp.n_expert_used, hp.n_expert);
        let slot_bytes = m.slot_bytes()?.into_iter().max().unwrap_or(0);
        Ok(FfnWide {
            logits: gpu.alloc(cap * ne)?,
            ids: gpu.alloc(cap * top)?,
            weights: gpu.alloc(cap * top)?,
            sh_hidden: gpu.alloc(cap * ff)?,
            shq: gpu.alloc(cap * ff)?,
            shd: gpu.alloc(cap * ff / 32)?,
            shexp: gpu.alloc(cap * n)?,
            shared_gate: gpu.alloc(cap)?,
            gate: gpu.alloc(cap * top * ff)?,
            up: gpu.alloc(cap * top * ff)?,
            hidden: gpu.alloc(cap * top * ff)?,
            hq: gpu.alloc(cap * top * ff)?,
            hd: gpu.alloc(cap * top * ff / 256)?,
            down: gpu.alloc(cap * top * n)?,
            moe_out: gpu.alloc(cap * n)?,
            out: gpu.alloc(cap * n)?,
            addr: gpu.alloc(ne)?,
            span: gpu.alloc(2 * ne)?,
            sels: gpu.alloc(cap * top)?,
            few_addr: gpu.alloc(ne)?,
            few_span: gpu.alloc(2 * ne)?,
            work: gpu.alloc((4 * (ne + cap * top / 256 + 1)).max(3 * (ne + cap * top / 32 + 1)))?,
            src_off: gpu.alloc(ne)?,
            dst: gpu.alloc(ne)?,
            scratch: gpu.alloc(scratch_slots.max(1) * slot_bytes)?,
            scratch_slots: scratch_slots.max(1),
            kept_il: usize::MAX,
            slot_exp: vec![None; scratch_slots.max(1)],
        })
    }

    /// Bytes of device memory `new` takes per token of `cap`.
    pub fn token_bytes(m: &Model) -> usize {
        let hp = &m.hp;
        let (n, ff, top, ne) = (hp.n_embd, hp.n_ff, hp.n_expert_used, hp.n_expert);
        4 * ne + 16 * top + 5 * ff + ff / 8 + 12 * n + 4 + top * ff * 13 + top * ff / 64 + 4 * top * n + top / 16
    }
}

/// The weights of one layer on the device.
pub struct GpuFfn<'a> {
    w: FfnWeights<'a>,
    router: DevBuf<f32>,
    /// the shared expert's gate and up, as `regroup_glu` makes them
    gate_up_sh: DevBuf<u8>,
    down_sh: DevBuf<u8>,
    gate_inp_sh: DevBuf<f32>,
    /// bytes of an expert's gate (or up) and of its down; a slot has gate, up and down one after the other
    gate_bytes: usize,
    down_bytes: usize,
    /// the layer, and its bank, which layers may share
    il: usize,
    bank: Rc<RefCell<ExpertBank>>,
    // work buffers
    logits: DevBuf<f32>,
    ids: Shared<i32>,
    weights: DevBuf<f32>,
    slots: Shared<i32>,
    /// the distinct slots of a step and who chose them, see `Gpu::uniq_slots`
    uniq: Shared<i32>,
    /// what `elb_plan` reports, and the tokens of a plan the host has not followed yet
    plan_log: Shared<i32>,
    planned: usize,
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    gate: DevBuf<f32>,
    up: DevBuf<f32>,
    hidden: DevBuf<f32>,
    hq: DevBuf<i8>,
    hd: DevBuf<f32>,
    down: DevBuf<f32>,
    sq: DevBuf<i8>,
    sd: DevBuf<f32>,
    sh_hidden: DevBuf<f32>,
    shq: DevBuf<i8>,
    shd: DevBuf<f32>,
    shexp: DevBuf<f32>,
    shared_gate: DevBuf<f32>,
    moe_out: DevBuf<f32>,
    out: DevBuf<f32>,
}

impl<'a> GpuFfn<'a> {
    pub fn experts(&self) -> Experts<'a> {
        self.w.all_experts()
    }

    /// A layer with a bank of its own.
    pub fn new(gpu: &Gpu, m: &Model<'a>, il: usize, n_slots: usize) -> Result<GpuFfn<'a>, String> {
        let (gate_bytes, down_bytes) = m.expert_bytes(il)?;
        let bank = ExpertBank::new(gpu, 2 * gate_bytes + down_bytes, n_slots, m.hp.n_expert, vec![il], false, None)?;
        GpuFfn::with_bank(gpu, m, il, Rc::new(RefCell::new(bank)))
    }

    /// A layer that shares `bank` with others.
    pub fn with_bank(gpu: &Gpu, m: &Model<'a>, il: usize, bank: Rc<RefCell<ExpertBank>>) -> Result<GpuFfn<'a>, String> {
        let w = m.ffn(il)?;
        // values per activation block of the experts' weight type
        let blk = if w.q8_experts() { 32 } else { 256 };
        let (n, ff, top) = (m.hp.n_embd, m.hp.n_ff, m.hp.n_expert_used);
        if matches!(w.fmt.0, Format::Q5K | Format::Q4K) && (n, ff) != (2048, 512) {
            return Err(format!("layer {il}: the Q5_K and Q4_K kernels are for experts of 2048 by 512"));
        }
        let (gate_bytes, down_bytes) = m.expert_bytes(il)?;
        Ok(GpuFfn {
            gate_bytes,
            down_bytes,
            router: gpu.upload(&w.router)?,
            gate_up_sh: gpu.upload(&crate::hip::regroup_glu(&w.gate_sh, &w.up_sh))?,
            down_sh: gpu.upload(&crate::hip::regroup(&[&w.down_sh]))?,
            gate_inp_sh: gpu.upload(&w.gate_inp_sh)?,
            il,
            bank,
            logits: gpu.alloc(T_MAX * m.hp.n_expert)?,
            ids: gpu.shared(T_MAX * top)?,
            weights: gpu.alloc(T_MAX * top)?,
            slots: gpu.shared(T_MAX * top)?,
            uniq: gpu.shared(T_MAX * top * 5)?,
            plan_log: gpu.shared(1 + 2 * T_MAX * top)?,
            planned: 0,
            xq: gpu.alloc(T_MAX * n)?,
            xd: gpu.alloc(T_MAX * n / blk)?,
            gate: gpu.alloc(T_MAX * top * ff)?,
            up: gpu.alloc(T_MAX * top * ff)?,
            hidden: gpu.alloc(T_MAX * top * ff)?,
            hq: gpu.alloc(T_MAX * top * ff)?,
            hd: gpu.alloc(T_MAX * top * ff / blk)?,
            down: gpu.alloc(T_MAX * top * n)?,
            sq: gpu.alloc(T_MAX * n)?,
            sd: gpu.alloc(T_MAX * n / 32)?,
            sh_hidden: gpu.alloc(T_MAX * ff)?,
            shq: gpu.alloc(T_MAX * ff)?,
            shd: gpu.alloc(T_MAX * ff / 32)?,
            shexp: gpu.alloc(T_MAX * n)?,
            shared_gate: gpu.alloc(T_MAX)?,
            moe_out: gpu.alloc(T_MAX * n)?,
            out: gpu.alloc(T_MAX * n)?,
            w,
        })
    }

    /// Launches the layer for `t` tokens, x is [t][n_embd], and returns its output [t][n_embd] and the chosen
    /// experts, token after token. The host reads the router's choice back to place the experts in the bank;
    /// nothing else is read.
    pub fn run(&mut self, gpu: &Gpu, k: &FfnKernels, m: &Model, x: &DevBuf<f32>, pre: Option<&MixedQ>, t: usize) -> Result<(DevBuf<f32>, Vec<u32>), String> {
        let (parts, experts) = self.run_parts(gpu, k, m, x, pre, t)?;
        let out = self.sum(gpu, k, m, &parts, t)?;
        let experts = if self.planned > 0 { self.settle(gpu)? } else { experts };
        Ok((out, experts))
    }

    /// The layer's output from its parts, with a launch of its own.
    pub fn sum(&self, gpu: &Gpu, k: &FfnKernels, m: &Model, parts: &LayerOut, t: usize) -> Result<DevBuf<f32>, String> {
        let LayerOut::Ffn { down, weights, shexp, shared_gate, top } = parts else { return Err("not the parts of an expert layer".into()) };
        let n = m.hp.n_embd;
        gpu.ffn_sum(&k.sum, down, weights, shexp, shared_gate, *top, &self.moe_out.slice(0, t * n), &self.out.slice(0, t * n))?;
        Ok(self.out.slice(0, t * n))
    }

    /// After a `run_parts` whose experts the device placed: waits for its plan and lets the bank follow it.
    /// Returns the experts. Must come before the layer runs again and before the bank's next `begin_step`.
    pub fn settle(&mut self, gpu: &Gpu) -> Result<Vec<u32>, String> {
        let t = std::mem::take(&mut self.planned);
        if t == 0 {
            return Ok(Vec::new());
        }
        let top = self.ids.len() / T_MAX;
        // the plan comes long after the launch when the host is a step ahead of the device
        let n = gpu.await_ids_for(&self.plan_log, 1, 200_000)?[0];
        if n < 0 {
            return Err("the expert bank is smaller than one step's experts".into());
        }
        // a value the device wrote earlier can reach the host later than the count: wait for each
        let log = gpu.await_ids_for(&self.plan_log, 1 + 2 * n as usize, 200_000)?;
        let copied: Vec<(u32, usize)> = log[1..].chunks(2).map(|c| (c[0] as u32, c[1] as usize)).collect();
        let chosen = gpu.await_ids_for(&self.ids, t * top, 200_000)?;
        let ne = self.logits.len() / T_MAX;
        if chosen.iter().any(|&e| e < 0 || e as usize >= ne) {
            return Err(router_failure(gpu, self.il, &chosen, top, ne, &self.logits.slice(0, t * ne), None));
        }
        let experts: Vec<u32> = chosen.iter().map(|&e| e as u32).collect();
        self.bank.borrow_mut().follow(self.il, &experts, t, &copied)?;
        Ok(experts)
    }

    /// As `run`, without the last sum: the parts of the output, for a launch that adds them up itself. With a
    /// bank the device plans for, the experts come from `settle`, which the caller owes; the list here is empty.
    pub fn run_parts(&mut self, gpu: &Gpu, k: &FfnKernels, m: &Model, x: &DevBuf<f32>, pre: Option<&MixedQ>, t: usize) -> Result<(LayerOut, Vec<u32>), String> {
        let hp = &m.hp;
        let (n, ff, top, ne) = (hp.n_embd, hp.n_ff, hp.n_expert_used, hp.n_expert);
        let (gate_bytes, down_bytes) = (self.gate_bytes, self.down_bytes);
        let slot_bytes = 2 * gate_bytes + down_bytes;
        let blk = if self.w.q8_experts() { 32 } else { 256 };
        let x = x.slice(0, t * n);

        // router: which experts, and with what weights
        let ids = self.ids.dev().slice(0, t * top);
        self.ids.write(&vec![-1; t * top]);
        // the shared expert's gate reads the same x and goes with the router's product
        gpu.mv2_f32_n(&k.mv_f32, &k.mv2_f32, &self.router, &self.gate_inp_sh, &x, &self.logits.slice(0, t * ne), &self.shared_gate.slice(0, t), t)?;
        gpu.route(&k.route, &self.logits.slice(0, t * ne), ne, top, &ids, &self.weights.slice(0, t * top))?;

        // the shared expert, Q8_0, and its gate: launched before the host waits, so the device works on it while
        // the host places the routed experts
        let (sq, sd) = match pre {
            Some(p) => (p.q0.slice(0, t * n), p.d0.slice(0, t * n / 32)),
            None => {
                gpu.quant_q8_0(&k.quant_0, &x, t * n, &self.sq, &self.sd)?;
                (self.sq.slice(0, t * n), self.sd.slice(0, t * n / 32))
            }
        };
        let shared_in = || gpu.mvg_glu_q8_0(&self.gate_up_sh, n, ff, &sq, &sd, &self.sh_hidden, t, n);
        let shared_out = || {
            gpu.quant_q8_0(&k.quant_0, &self.sh_hidden, t * ff, &self.shq, &self.shd)?;
            gpu.mvg_q8_0(&self.down_sh, ff, n, &self.shq, &self.shd, &self.shexp, 1.0, 0, t, ff, n)
        };
        let sel = t * top;
        let mut bank = self.bank.borrow_mut();
        // the shared expert's first product and those of the experts in the bank run beside the copies; the rest waits
        let beside = gpu.overlap() && bank.on_device() && !self.w.q8_experts() && self.tiles(gpu, n, ff) && pre.is_some();
        if !beside {
            shared_in()?;
            shared_out()?;
        }
        let mut split = None;
        let (experts, uniq) = if bank.on_device() {
            if self.planned > 0 {
                return Err("the layer ran again before its plan was settled".into());
            }
            self.plan_log.write(&vec![-1; 1 + 2 * sel]);
            split =
                bank.launch_plan(gpu, self.il, &ids, sel, &self.slots.dev().slice(0, sel), &self.uniq.dev().slice(0, sel * 5), &self.plan_log.dev(), beside)?;
            self.planned = t;
            (Vec::new(), self.uniq.dev().slice(0, sel * 5))
        } else {
            let chosen = gpu.await_ids(&self.ids, sel)?;
            if chosen.iter().any(|&e| e < 0 || e as usize >= ne) {
                return Err(router_failure(gpu, self.il, &chosen, top, ne, &self.logits.slice(0, t * ne), Some(&x)));
            }
            let experts: Vec<u32> = chosen.iter().map(|&e| e as u32).collect();
            let slots = bank.plan(gpu, self.il, &experts, t, self.w.all_experts(), gate_bytes, down_bytes)?;
            self.slots.write(&slots);
            // tokens of a step share many experts: each distinct one is read once
            let uniq = Gpu::uniq_slots(&slots)?;
            self.uniq.write(&uniq);
            (experts, self.uniq.dev().slice(0, uniq.len()))
        };

        // the chosen experts: hidden = silu(gate x) * (up x), then down
        let slots = self.slots.dev().slice(0, sel);
        let (gate, up, hidden) = (self.gate.slice(0, sel * ff), self.up.slice(0, sel * ff), self.hidden.slice(0, sel * ff));
        let (hq, hd, down) = (self.hq.slice(0, sel * ff), self.hd.slice(0, sel * ff / blk), self.down.slice(0, sel * n));
        if self.w.q8_experts() {
            let (xq, xd) = (sq.slice(0, t * n), sd.slice(0, t * n / 32));
            gpu.mv_q8_0_sel(&k.mv_q8_sel, bank.mem(), &slots, slot_bytes, 0, &xq, &xd, n, ff, &gate)?;
            gpu.mv_q8_0_sel(&k.mv_q8_sel, bank.mem(), &slots, slot_bytes, gate_bytes, &xq, &xd, n, ff, &up)?;
            gpu.swiglu_q8_0(&k.swiglu_0, &gate, &up, &hidden, &hq, &hd)?;
            gpu.mv_q8_0_sel(&k.mv_q8_sel, bank.mem(), &slots, slot_bytes, 2 * gate_bytes, &hq, &hd, ff, n, &down)?;
        } else {
            let (xq, xd) = match pre {
                Some(p) => (p.qk.slice(0, t * n), p.dk.slice(0, t * n / 256)),
                None => {
                    let (xq, xd) = (self.xq.slice(0, t * n), self.xd.slice(0, t * n / blk));
                    gpu.quant_q8_k(&k.quant_k, &x, &xq, &xd)?;
                    (xq, xd)
                }
            };
            if self.tiles(gpu, n, ff) {
                let (fmt, fmt_down) = self.w.fmt;
                let (kernel, k_down) = (&k.tiles(fmt)?.step_in, &k.tiles_down(fmt_down)?.1);
                let gate_up = |list: &DevBuf<i32>| gpu.mvqs2_k(kernel, fmt, bank.mem(), list, sel, slot_bytes, gate_bytes, &xq, &xd, n, ff, &gate, &up);
                if let Some((held, brought)) = &split {
                    gpu.unordered(|| shared_in().and_then(|_| gate_up(held)))?;
                    gate_up(brought)?;
                    shared_out()?;
                } else {
                    gate_up(&uniq)?;
                }
                gpu.swiglu_q8_k(&k.swiglu_k, &gate, &up, &hidden, &hq, &hd)?;
                gpu.mvqs_k(k_down, fmt_down, bank.mem(), &uniq, sel, slot_bytes, 2 * gate_bytes, &hq, &hd, ff, n, &down)?;
            } else {
                gpu.mv2_q6_k(&k.mv2_q6, bank.mem(), &uniq, sel, slot_bytes, gate_bytes, &xq, &xd, n, ff, &gate, &up)?;
                gpu.swiglu_q8_k(&k.swiglu_k, &gate, &up, &hidden, &hq, &hd)?;
                gpu.mv_q6_k(&k.mv_q6, bank.mem(), &uniq, sel, slot_bytes, 2 * gate_bytes, &hq, &hd, ff, n, &down)?;
            }
        }

        let parts = LayerOut::Ffn {
            down: self.down.slice(0, t * top * n),
            weights: self.weights.slice(0, t * top),
            shexp: self.shexp.slice(0, t * n),
            shared_gate: self.shared_gate.slice(0, t),
            top,
        };
        Ok((parts, experts))
    }

    /// Whether the products of the experts run in tiles, those in Q5_K and Q4_K always.
    fn tiles(&self, gpu: &Gpu, n: usize, ff: usize) -> bool {
        matches!(self.w.fmt.0, Format::Q5K | Format::Q4K) || gpu.q6_tiles(n, ff)
    }

    /// Whether the layer's experts are Q8_0; a wide step takes experts in Q6_K, Q5_K and Q4_K only.
    pub fn q8(&self) -> bool {
        self.w.q8_experts()
    }

    /// `run` for any number of tokens the buffers of `w` hold, with the same values. The host waits for the
    /// device once and reads the router's choice; each distinct expert is then read once for every selection
    /// that chose it. The experts the bank holds are used where they are, the others are copied from page-locked
    /// memory into the scratch area of `w`, in rounds if they are more than it holds, and stay there while the
    /// calls that follow are for the same layer. The bank does not change.
    pub fn run_wide(&mut self, gpu: &Gpu, k: &FfnKernels, m: &Model, x: &DevBuf<f32>, pre: &MixedQ, t: usize, w: &mut FfnWide) -> Result<DevBuf<f32>, String> {
        let hp = &m.hp;
        let (n, ff, top, ne) = (hp.n_embd, hp.n_ff, hp.n_expert_used, hp.n_expert);
        let (gate_bytes, down_bytes) = (self.gate_bytes, self.down_bytes);
        let slot_bytes = 2 * gate_bytes + down_bytes;
        let sel = t * top;
        if self.w.q8_experts() || self.planned > 0 || sel > w.sels.len() {
            return Err("a wide step: Q8_0 experts, an unsettled plan, or too many tokens".into());
        }
        let x = x.slice(0, t * n);
        let (ids, weights) = (w.ids.slice(0, sel), w.weights.slice(0, sel));
        gpu.mv_f32_n(&k.mv_f32, &self.router, &x, &w.logits.slice(0, t * ne), t)?;
        gpu.route(&k.route, &w.logits.slice(0, t * ne), ne, top, &ids, &weights)?;
        // the shared expert and its gate: the device works on them while the host lists the experts
        let (sq, sd) = (pre.q0.slice(0, t * n), pre.d0.slice(0, t * n / 32));
        gpu.mvg_glu_q8_0(&self.gate_up_sh, n, ff, &sq, &sd, &w.sh_hidden, t, n)?;
        gpu.quant_q8_0(&k.quant_0, &w.sh_hidden, t * ff, &w.shq, &w.shd)?;
        gpu.mvg_q8_0(&self.down_sh, ff, n, &w.shq, &w.shd, &w.shexp, 1.0, 0, t, ff, n)?;
        gpu.mv_f32_n(&k.mv_f32, &self.gate_inp_sh, &x, &w.shared_gate.slice(0, t), t)?;
        gpu.sync()?;
        let chosen = gpu.download(&ids)?;

        // per distinct expert its selections; the experts the bank holds first, then the ones to fetch
        let mut by_exp: Vec<Vec<i32>> = vec![Vec::new(); ne];
        for (s, &e) in chosen.iter().enumerate() {
            let Some(of) = by_exp.get_mut(e as usize) else { return Err(router_failure(gpu, self.il, &chosen, top, ne, &w.logits.slice(0, t * ne), Some(&x))) };
            of.push(s as i32);
        }
        // the scratch area keeps what it holds while the same layer runs again
        if w.kept_il != self.il {
            w.kept_il = self.il;
            w.slot_exp.fill(None);
        }
        let mut in_scratch: Vec<Option<usize>> = vec![None; ne];
        for (slot, e) in w.slot_exp.iter().enumerate() {
            if let Some(e) = e {
                in_scratch[*e] = Some(slot);
            }
        }
        let mut bank = self.bank.borrow_mut();
        let slot_addr = |slot: usize| w.scratch.addr() + (slot * slot_bytes) as u64;
        let used: Vec<usize> = (0..ne).filter(|e| !by_exp[*e].is_empty()).collect();
        // where each used expert is: in the bank, in the scratch area, or to be fetched
        let (mut ready, mut misses): (Vec<(usize, u64)>, Vec<usize>) = (Vec::new(), Vec::new());
        for &e in &used {
            match (bank.addr_of(self.il, e), in_scratch[e]) {
                (Some(at), _) => ready.push((e, at)),
                (None, Some(slot)) => ready.push((e, slot_addr(slot))),
                (None, None) => misses.push(e),
            }
        }
        // round 0 fetches into the slots that hold nothing this call needs, the empty ones first; a later round
        // may write over any slot, since what was there is done
        let needed = |slot: usize, slot_exp: &[Option<usize>]| slot_exp[slot].is_some_and(|e| !by_exp[e].is_empty());
        let mut free: Vec<usize> = (0..w.scratch_slots).filter(|s| w.slot_exp[*s].is_none()).collect();
        free.extend((0..w.scratch_slots).filter(|s| w.slot_exp[*s].is_some() && !needed(*s, &w.slot_exp)));
        let fetch0 = misses.len().min(free.len());
        let (mut src_off, mut dst) = (Vec::with_capacity(misses.len()), Vec::with_capacity(misses.len()));
        let mut order = ready;
        for (i, &e) in misses.iter().enumerate() {
            let slot = if i < fetch0 { free[i] } else { (i - fetch0) % w.scratch_slots };
            w.slot_exp[slot] = Some(e);
            src_off.push(bank.record_of(self.il, e)?);
            dst.push(slot_addr(slot));
            order.push((e, slot_addr(slot)));
        }
        let n_ready = order.len() - misses.len();
        let (mut addr, mut span, mut sels) = (Vec::with_capacity(order.len()), Vec::with_capacity(2 * order.len()), Vec::with_capacity(sel));
        for (e, at) in &order {
            addr.push(*at);
            span.extend([sels.len() as i32, by_exp[*e].len() as i32]);
            sels.extend(&by_exp[*e]);
        }
        // round 0: the experts that are ready and the first fetches; then the fetches that are left
        let mut rounds: Vec<(usize, usize, usize)> = Vec::new();
        let (mut first, mut fetched) = (0, 0);
        while first < order.len() {
            let fetch = if first == 0 { fetch0 } else { (misses.len() - fetched).min(w.scratch_slots) };
            let count = if first == 0 { n_ready + fetch } else { fetch };
            rounds.push((first, count, fetch));
            first += count;
            fetched += fetch;
        }
        // the down product per round: experts with few selections stay with the wide kernel
        let tiles = self.tiles(gpu, n, ff);
        let mvs = !tiles && gpu.mvs_on() && ff == 512 && n % 512 == 0;
        let (mut few_addr, mut few_span, mut work) = (Vec::new(), Vec::new(), Vec::new());
        let mut down_plan: Vec<(usize, usize, Vec<(usize, usize)>)> = Vec::new();
        // in tiles: one work list per round for all three products, as (first int, ints)
        let mut tile_plan: Vec<(usize, usize)> = Vec::new();
        if tiles {
            for &(first, count, _) in &rounds {
                let entries = Gpu::mvq_work((0..count).map(|place| span[2 * (first + place) + 1] as usize));
                tile_plan.push((work.len(), entries.len()));
                work.extend(entries);
            }
        }
        if mvs {
            for &(first, count, _) in &rounds {
                let (few_first, mut many) = (few_addr.len(), Vec::new());
                for place in 0..count {
                    let chosen = span[2 * (first + place) + 1] as usize;
                    if chosen >= MVS_MIN {
                        many.push((place, chosen));
                    } else {
                        few_addr.push(addr[first + place]);
                        few_span.extend(&span[2 * (first + place)..2 * (first + place) + 2]);
                    }
                }
                let (entries, runs) = Gpu::mvs_work(&many, n);
                let base = work.len() / 4;
                work.extend(entries);
                down_plan.push((few_first, few_addr.len() - few_first, runs.into_iter().map(|(at, len)| (base + at, len)).collect()));
            }
        }
        gpu.put(&w.addr, &addr)?;
        gpu.put(&w.span, &span)?;
        gpu.put(&w.sels, &sels)?;
        if !few_addr.is_empty() {
            gpu.put(&w.few_addr, &few_addr)?;
            gpu.put(&w.few_span, &few_span)?;
        }
        if !work.is_empty() {
            gpu.put(&w.work, &work)?;
        }
        if !src_off.is_empty() {
            gpu.put(&w.src_off, &src_off)?;
            gpu.put(&w.dst, &dst)?;
        }

        let (xq, xd) = (pre.qk.slice(0, t * n), pre.dk.slice(0, t * n / 256));
        let (gate, up, hidden) = (w.gate.slice(0, sel * ff), w.up.slice(0, sel * ff), w.hidden.slice(0, sel * ff));
        let (hq, hd, down) = (w.hq.slice(0, sel * ff), w.hd.slice(0, sel * ff / 256), w.down.slice(0, sel * n));
        let mut fetched = 0;
        for (r, &(first, count, fetch)) in rounds.iter().enumerate() {
            if fetch > 0 {
                bank.fetch_to(gpu, &w.src_off.slice(fetched, fetch), &w.dst.slice(fetched, fetch), fetch)?;
            }
            let (a, sp) = (w.addr.slice(first, count), w.span.slice(2 * first, 2 * count));
            if tiles {
                let wk = w.work.slice(tile_plan[r].0, tile_plan[r].1);
                let (fmt, fmt_down) = self.w.fmt;
                let (k_in, k_down) = (&k.tiles(fmt)?.read_in, &k.tiles_down(fmt_down)?.0);
                gpu.mvq_k(k_in, fmt, &a, &sp, &w.sels, sel, &wk, 0, &xq, &xd, n, ff, &gate)?;
                gpu.mvq_k(k_in, fmt, &a, &sp, &w.sels, sel, &wk, gate_bytes, &xq, &xd, n, ff, &up)?;
                gpu.swiglu_q8_k(&k.swiglu_k, &gate, &up, &hidden, &hq, &hd)?;
                gpu.mvq_k(k_down, fmt_down, &a, &sp, &w.sels, sel, &wk, 2 * gate_bytes, &hq, &hd, ff, n, &down)?;
                fetched += fetch;
                continue;
            }
            gpu.mvw_q6_k(&k.mvw_q6_in, &a, &sp, count, &w.sels, sel, 0, gate_bytes, &xq, &xd, n, ff, &gate, Some(&up), 1)?;
            // over all selections: the ones of a later round are done again then
            gpu.swiglu_q8_k(&k.swiglu_k, &gate, &up, &hidden, &hq, &hd)?;
            if mvs {
                let (few_first, few, runs) = &down_plan[r];
                if *few > 0 {
                    let (fa, fs) = (w.few_addr.slice(*few_first, *few), w.few_span.slice(2 * few_first, 2 * few));
                    gpu.mvw_q6_k(&k.mvw_q6_down, &fa, &fs, *few, &w.sels, sel, 2 * gate_bytes, down_bytes, &hq, &hd, ff, n, &down, None, 4)?;
                }
                for &(at, len) in runs {
                    gpu.mvs_q6_k(&k.mvs_q6_down, &a, &sp, &w.sels, sel, &w.work.slice(4 * at, 4 * len), 2 * gate_bytes, &hq, &hd, n, &down)?;
                }
            } else {
                gpu.mvw_q6_k(&k.mvw_q6_down, &a, &sp, count, &w.sels, sel, 2 * gate_bytes, down_bytes, &hq, &hd, ff, n, &down, None, 4)?;
            }
            fetched += fetch;
        }
        let out = w.out.slice(0, t * n);
        gpu.ffn_sum(&k.sum, &down, &weights, &w.shexp.slice(0, t * n), &w.shared_gate.slice(0, t), top, &w.moe_out.slice(0, t * n), &out)?;
        Ok(out)
    }

    /// One token from host values, with every intermediate value downloaded.
    pub fn step(&mut self, gpu: &Gpu, k: &FfnKernels, m: &Model, x: &[f32]) -> Result<FfnOut, String> {
        let hp = &m.hp;
        let (n, ff, top) = (hp.n_embd, hp.n_ff, hp.n_expert_used);
        let x = gpu.upload(x)?;
        let (out, experts) = self.run(gpu, k, m, &x, None, 1)?;
        gpu.sync()?;
        Ok(FfnOut {
            logits: gpu.download(&self.logits.slice(0, hp.n_expert))?,
            experts,
            weights: gpu.download(&self.weights.slice(0, top))?,
            hidden: gpu.download(&self.hidden.slice(0, top * ff))?,
            down: gpu.download(&self.down.slice(0, top * n))?,
            moe_out: gpu.download(&self.moe_out.slice(0, n))?,
            shexp: gpu.download(&self.shexp.slice(0, n))?,
            out: gpu.download(&out)?,
        })
    }
}

/// What is known when a router's choice is not an expert: the layer, the token of the step, and whether the
/// router's logits and the layer's input hold values that are not finite.
fn router_failure(gpu: &Gpu, il: usize, chosen: &[i32], top: usize, ne: usize, logits: &DevBuf<f32>, x: Option<&DevBuf<f32>>) -> String {
    let fetch = |b: &DevBuf<f32>| gpu.sync().and_then(|_| gpu.download(b)).ok();
    describe_router_failure(il, chosen, top, ne, fetch(logits).as_deref(), x.and_then(fetch).as_deref())
}

fn describe_router_failure(il: usize, chosen: &[i32], top: usize, ne: usize, logits: Option<&[f32]>, x: Option<&[f32]>) -> String {
    let t = chosen.len() / top;
    let bad = |e: i32| e < 0 || e as usize >= ne;
    let at = chosen.iter().position(|&e| bad(e)).unwrap_or(0);
    let tokens = chosen.chunks(top).filter(|c| c.iter().any(|&e| bad(e))).count();
    let count = |name: &str, v: Option<&[f32]>, per: usize| match v {
        None => format!("{name} not read"),
        Some(v) => {
            let n = v.iter().filter(|f| !f.is_finite()).count();
            match v.iter().position(|f| !f.is_finite()) {
                None => format!("{name} all finite"),
                Some(first) => format!("{name}: {n} of {} values not finite, first in token {} ({})", v.len(), first / per, v[first]),
            }
        }
    };
    format!(
        "the router chose expert {} (layer {il}, token {} of the step's {t}, {tokens} token(s) with such a choice; {}; {})",
        chosen.get(at).map_or(0, |&e| e as u32),
        at / top,
        count("router logits", logits, ne),
        count("layer input", x, x.map_or(1, |x| x.len() / t.max(1)))
    )
}

#[cfg(test)]
mod tests {
    use super::describe_router_failure;

    #[test]
    fn router_failure_names_the_place() {
        let mut logits = vec![0.0f32; 3 * 4];
        logits[5] = f32::NAN;
        let m = describe_router_failure(7, &[0, 1, 0, -1, 2, 3], 2, 4, Some(&logits), None);
        assert_eq!(m, "the router chose expert 4294967295 (layer 7, token 1 of the step's 3, 1 token(s) with such a choice; router logits: 1 of 12 values not finite, first in token 1 (NaN); layer input not read)");
        let m = describe_router_failure(0, &[9, 1], 2, 4, Some(&[0.0; 4]), Some(&[1.0, f32::INFINITY]));
        assert_eq!(m, "the router chose expert 9 (layer 0, token 0 of the step's 1, 1 token(s) with such a choice; router logits all finite; layer input: 1 of 2 values not finite, first in token 0 (inf))");
    }
}
