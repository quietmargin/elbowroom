//! The feed-forward parts of Mistral 5 Nano on the card against the pass in 64-bit arithmetic, for `nano-parts`.

use super::parts::{quantile, rel};
use crate::bank::{Banks, ExpertBank};
use crate::gguf::Gguf;
use crate::hip::{Gpu, NxKernels, NxMatrix, PartIn, NS_WIDTH, NX_EXPERTS, NX_FF, NX_LATENT, NX_MATRIX, NX_ROWS, NX_SPLIT, T_MAX, WIDE_MAX};
use crate::math64::{par_map, Rounding};
use crate::nano::columns::by_column;
use crate::nano::exact::{FfnIo, PartIo};
use crate::nano::gpu_ffn::{FfnKernels, FfnWeights, FfnWork, GpuFfn, GpuPlain, PlainWork, Scratch, EXPERT_BYTES, FIRST_BYTES};
use crate::nano::model::Nano;
use crate::quant::{quantize_q8_0, Format, Matrix};
use crate::ram::RamExperts;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

/// Limits for the relative RMS distance of one token. A product alone, its input given in 8 bits: float rounding only.
/// For a whole layer the median and the worst: between its products values are rounded to 8 bits, and one next to a step
/// may go to the other side.
const MAX_PRODUCT: f64 = 5e-7;
const MAX_WEIGHTS: f64 = 2e-6;
const MAX_MEDIAN: f64 = 5e-6;
const MAX_WORST: f64 = 1e-2;
/// The part of the tokens for which other experts may be chosen: those with two scores next to each other.
const MAX_OTHER: f64 = 0.002;
/// Of a bank and a scratch area smaller than what the tokens use.
const FEW_SLOTS: usize = 48;

fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

/// The products of one layer's experts alone, in the forms of a step and of a read.
fn check_products(gpu: &Gpu, m: &Nano, il: usize, failed: &mut Vec<String>) -> Result<(), String> {
    // a step's most selections of an expert, and more than a read's wave takes at once
    const N_SEL: usize = 40;
    const EXPERTS: [usize; 3] = [0, 255, 511];
    let k = NxKernels::new(gpu)?;
    let all = FfnWeights::of(m, il)?.experts;
    let bytes: Vec<u8> = EXPERTS.iter().flat_map(|e| [&all[0][e * NX_MATRIX..][..NX_MATRIX], &all[1][e * NX_MATRIX..][..NX_MATRIX]].concat()).collect();
    let slots = gpu.upload(&bytes)?;
    let table = gpu.upload(&[slots.addr()])?;
    let addr = gpu.upload(&(0..EXPERTS.len()).map(|e| slots.addr() + (e * EXPERT_BYTES) as u64).collect::<Vec<_>>())?;
    let mut worst = 0f64;
    for (which, name, n_in, n_out) in [(NxMatrix::Up, "up", NX_LATENT, NX_FF), (NxMatrix::Down, "down", NX_FF, NX_LATENT)] {
        // whole range of the 8 bits; scales over some orders of magnitude
        let q: Vec<i8> = (0..N_SEL * n_in).map(|i| (((i * 7919 + i / 31 * 13) % 255) as i32 - 127) as i8).collect();
        let d: Vec<f32> = (0..N_SEL * n_in / 32).map(|i| 0.001 * (1 + i * 31 % 97) as f32).collect();
        let (xq, xd) = (gpu.upload(&q)?, gpu.upload(&d)?);
        let y = gpu.alloc::<f32>(N_SEL * n_out)?;
        // selection s chose expert s % 3
        let of = |e: usize| (0..N_SEL).filter(|s| s % EXPERTS.len() == e).map(|s| s as i32).collect::<Vec<_>>();
        let sels: Vec<i32> = (0..EXPERTS.len()).flat_map(of).collect();
        let span: Vec<i32> =
            (0..EXPERTS.len()).scan(0, |at, e| Some([std::mem::replace(at, *at + of(e).len() as i32), of(e).len() as i32])).flatten().collect();
        let work = Gpu::mvq_work((0..EXPERTS.len()).map(|e| of(e).len()));
        let at = (&addr, &gpu.upload(&span)?);
        gpu.mx_read(&k, which, at, &gpu.upload(&sels)?, N_SEL, &gpu.upload(&work)?, &xq, &xd, &y)?;
        gpu.sync()?;
        let read = gpu.download(&y)?;
        gpu.put(&y, &vec![f32::NAN; y.len()])?;
        let uniq: Vec<i32> = (0..EXPERTS.len())
            .flat_map(|e| of(e).chunks(4).flat_map(|c| [e as i32].into_iter().chain((0..4).map(|i| c.get(i).copied().unwrap_or(-1)))).collect::<Vec<_>>())
            .collect();
        gpu.mx_step(&k, which, (&table, EXPERTS.len()), EXPERT_BYTES, &gpu.upload(&uniq)?, N_SEL, &xq, &xd, &y)?;
        gpu.sync()?;
        let step = gpu.download(&y)?;
        if !bits(&read).eq(bits(&step)) {
            failed.push(format!("experts' {name} product: other bits in a read than in a step"));
        }
        let far = par_map(N_SEL, |s| {
            let e = EXPERTS[s % EXPERTS.len()];
            let w = Matrix::of_stack(all[(which == NxMatrix::Down) as usize], Format::Mxfp4, e, n_in, n_out);
            let mut row = vec![0f32; n_in];
            let want: Vec<f32> = (0..n_out)
                .map(|r| {
                    w.dequant_row(r, &mut row);
                    row.iter().enumerate().map(|(i, v)| *v as f64 * q[s * n_in + i] as f64 * d[(s * n_in + i) / 32] as f64).sum::<f64>() as f32
                })
                .collect();
            rel(&step[s * n_out..][..n_out], &want)
        });
        worst = far.iter().fold(worst, |a, b| if b.is_nan() { f64::NAN } else { a.max(*b) });
    }
    println!("experts' products alone, a step and a read: at most {worst:.1e}");
    if worst.is_nan() || worst > MAX_PRODUCT {
        failed.push(format!("experts' products: {worst:.1e}, limit {MAX_PRODUCT:.0e}"));
    }
    Ok(())
}

/// The sum of a value's parts in the order of a whole row.
fn joined(p: [f32; NX_SPLIT]) -> f32 {
    ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))
}

/// The down matrix by column: its products before anything is rounded against those with the matrix as the file has it, and
/// the sum of their parts on values of which little is left, so that another order of adding shows.
fn check_columns(gpu: &Gpu, m: &Nano, il: usize, failed: &mut Vec<String>) -> Result<(), String> {
    // three selections of one expert, one of another, and two inputs all zero
    const N_SEL: usize = 6;
    let k = NxKernels::new(gpu)?;
    let all = FfnWeights::of(m, il)?.experts;
    let file: Vec<u8> = [7, 400].iter().flat_map(|e| [&all[0][e * NX_MATRIX..][..NX_MATRIX], &all[1][e * NX_MATRIX..][..NX_MATRIX]].concat()).collect();
    let mut form = file.clone();
    form.chunks_mut(EXPERT_BYTES).for_each(|e| by_column(e, 1));
    let (slots, form) = (gpu.upload(&file)?, gpu.upload(&form)?);
    let table = gpu.upload(&[slots.addr()])?;
    let uniq = gpu.upload(&[0, 0, 2, 4, 5, 1, 1, 3, -1, -1])?;
    for dense in [false, true] {
        let used = |i: usize| i / NX_FF < 4 && (dense || i * 7919 % 100 < 14);
        let q: Vec<i8> = (0..N_SEL * NX_FF).map(|i| if used(i) { ((i * 6007 + i / 31 * 13) % 255) as i32 - 127 } else { 0 } as i8).collect();
        let d: Vec<f32> = (0..N_SEL * NX_FF / 32).map(|i| 0.001 * (1 + i * 31 % 97) as f32).collect();
        let (xq, xd) = (gpu.upload(&q)?, gpu.upload(&d)?);
        let y = gpu.alloc::<f32>(N_SEL * NX_SPLIT * NX_LATENT)?;
        gpu.mx_step(&k, NxMatrix::Down, (&table, 2), EXPERT_BYTES, &uniq, N_SEL, &xq, &xd, &y)?;
        gpu.sync()?;
        let want = gpu.download(&y.slice(0, N_SEL * NX_LATENT))?;

        let place = |e: usize| form.addr() + (e * EXPERT_BYTES) as u64;
        let at = gpu.upload(&[0, 1].map(|e| [place(e) + NX_MATRIX as u64, place(e) + FIRST_BYTES as u64]).concat())?;
        gpu.mx_step_columns(&k, &at, &uniq, N_SEL, &xq, &xd, &y)?;
        gpu.sync()?;
        let parts = gpu.download(&y)?;
        let step: Vec<f32> =
            (0..N_SEL * NX_LATENT).map(|i| joined(std::array::from_fn(|g| parts[(i / NX_LATENT * NX_SPLIT + g) * NX_LATENT + i % NX_LATENT]))).collect();

        let rows = gpu.alloc::<u8>(2 * NX_ROWS)?;
        let to = |e: usize| rows.addr() + (e * NX_ROWS) as u64;
        let (span, sels, work) = (gpu.upload(&[0, 4, 4, 2])?, gpu.upload(&[0, 2, 4, 5, 1, 3])?, gpu.upload(&Gpu::mvq_work([4, 2].into_iter()))?);
        gpu.mx_rows(&k, &gpu.upload(&[0, 1].map(|e| [place(e) + NX_MATRIX as u64, to(e), 1]).concat())?, &span, &sels, N_SEL, &xq)?;
        gpu.mx_read(&k, NxMatrix::DownAlone, (&gpu.upload(&[to(0), to(1)])?, &span), &sels, N_SEL, &work, &xq, &xd, &y)?;
        gpu.sync()?;
        let read = gpu.download(&y.slice(0, N_SEL * NX_LATENT))?;
        for (what, got) in [("step", &step), ("read", &read)] {
            if !bits(got).eq(bits(&want)) {
                failed.push(format!("down matrices by column, {what}, {} inputs: other bits", if dense { "all" } else { "few" }));
            }
        }
    }

    // parts up to a million times what they add up to
    let large = |i: usize| ((i * 7919 % 2003) as f32 - 1001.0) * 977.3;
    let parts: Vec<f32> = (0..NX_SPLIT * NX_LATENT)
        .map(|i| {
            let (g, r) = (i / NX_LATENT, i % NX_LATENT);
            if g < 4 {
                large(g * NX_LATENT + r)
            } else {
                -large((g - 4) * NX_LATENT + r) + (r % 5) as f32 * 0.1
            }
        })
        .collect();
    let whole: Vec<f32> = (0..NX_LATENT).map(|r| joined(std::array::from_fn(|g| parts[g * NX_LATENT + r]))).collect();
    let (one, gain) = (gpu.upload(&[1f32])?, gpu.upload(&vec![1f32; NX_LATENT])?);
    let sum = |v: &[f32], split: bool| -> Result<(Vec<i8>, Vec<f32>), String> {
        let (q, d) = (gpu.alloc::<i8>(NX_LATENT)?, gpu.alloc::<f32>(NX_LATENT / 32)?);
        gpu.nx_sum(&k, &gpu.upload(v)?, &one, (1, 1), (&gain, 1e-6), (&q, &d, NX_LATENT), split)?;
        gpu.sync()?;
        Ok((gpu.download(&q)?, gpu.download(&d)?))
    };
    if sum(&parts, true)? != sum(&whole, false)? {
        failed.push("the sum of a product's parts: another order".into());
    }
    println!("down matrices by column: products and sums compared");
    Ok(())
}

/// A layer's outputs and weights, token after token, and the experts it chose.
#[derive(Default)]
struct Got {
    out: Vec<f32>,
    weights: Vec<f32>,
    experts: Vec<u32>,
}

impl Got {
    fn same(&self, o: &Got) -> bool {
        self.experts == o.experts && bits(&self.weights).eq(bits(&o.weights)) && bits(&self.out).eq(bits(&o.out))
    }
}

impl Got {
    /// Where it differs from `o`, for a message.
    fn differs(&self, o: &Got, top: usize) -> String {
        let tokens =
            |n: usize, same: &dyn Fn(std::ops::Range<usize>) -> bool| (0..self.experts.len() / top).filter(|t| !same(t * n..(t + 1) * n)).collect::<Vec<_>>();
        let experts = tokens(top, &|r| self.experts[r.clone()] == o.experts[r]);
        let out = tokens(NS_WIDTH, &|r| bits(&self.out[r.clone()]).eq(bits(&o.out[r])));
        format!("other experts for tokens {experts:?}, another output for tokens {out:?}")
    }
}

struct Bench<'a> {
    gpu: &'a Gpu,
    k: FfnKernels,
    x: PartIn,
    routed: PartIn,
}

impl Bench<'_> {
    fn put(&self, to: &PartIn, v: &[f32]) -> Result<(), String> {
        let q = quantize_q8_0(v);
        self.gpu.sync()?;
        self.gpu.put(&to.x.slice(0, v.len()), v)?;
        self.gpu.put(&to.q.slice(0, v.len()), &q.q)?;
        self.gpu.put(&to.d.slice(0, q.d.len()), &q.d)
    }

    /// All tokens, `per` at a time; as a read where `wide`.
    fn run(&self, l: &mut GpuFfn, io: &[PartIo], per: usize, wide: bool, w: &mut FfnWork) -> Result<Got, String> {
        self.run_from(l, io, per, wide, w, None, false)
    }

    /// `run` with the experts in `ram`, if given; `again` as for `GpuFfn::run_wide`.
    fn run_from(
        &self,
        l: &mut GpuFfn,
        io: &[PartIo],
        per: usize,
        wide: bool,
        w: &mut FfnWork,
        mut ram: Option<&mut RamExperts>,
        again: bool,
    ) -> Result<Got, String> {
        let mut got = Got::default();
        for part in io.chunks(per) {
            self.put(&self.x, &part.iter().flat_map(|t| t.x.iter().copied()).collect::<Vec<_>>())?;
            self.put(&self.routed, &part.iter().flat_map(|t| t.routed.iter().flatten().copied()).collect::<Vec<_>>())?;
            l.begin_step()?;
            let (out, mut experts) = if wide {
                l.run_wide(self.gpu, &self.k, &self.x, &self.routed, part.len(), w, ram.as_deref_mut(), again)?
            } else {
                l.run(self.gpu, &self.k, &self.x, &self.routed, part.len(), w, ram.as_deref_mut())?
            };
            experts.extend(l.settle(self.gpu)?);
            self.gpu.sync()?;
            got.weights.extend(self.gpu.download(&w.weights.slice(0, experts.len()))?);
            got.out.extend(self.gpu.download(&out)?);
            got.experts.extend(experts);
        }
        Ok(got)
    }
}

#[derive(Default)]
struct Far {
    weights: Vec<f64>,
    out: Vec<f64>,
    other: usize,
    tokens: usize,
}

impl Far {
    fn add(&mut self, got: &Got, want: &[FfnIo]) {
        for (t, want) in want.iter().enumerate() {
            let top = want.experts.len();
            self.tokens += 1;
            if got.experts[t * top..][..top] == want.experts {
                self.weights.push(rel(&got.weights[t * top..][..top], &want.weights));
            } else {
                self.other += 1;
            }
            self.out.push(rel(&got.out[t * NS_WIDTH..][..NS_WIDTH], &want.out));
        }
    }

    /// What is over its limit.
    fn over(&self) -> Vec<String> {
        let mut found = Vec::new();
        for (name, v, median, worst) in [("weights", &self.weights, MAX_WEIGHTS, MAX_WEIGHTS), ("output", &self.out, MAX_MEDIAN, MAX_WORST)] {
            if v.is_empty() {
                found.push(format!("{name}: none to compare"));
                continue;
            }
            let (m, h) = (quantile(v, 0.5), quantile(v, 1.0));
            // not `>`, so that a NaN fails
            if m.is_nan() || h.is_nan() || m > median || h > worst {
                found.push(format!("{name}: median {m:.1e}, worst {h:.1e}, limits {median:.0e} and {worst:.0e}"));
            }
        }
        if self.other as f64 > MAX_OTHER * self.tokens as f64 {
            found.push(format!("{} of {} tokens chose others", self.other, self.tokens));
        }
        found
    }
}

/// The faults that go in through the weights.
type Fault = (&'static str, fn(&mut FfnWeights));

const FAULTS: [Fault; 7] = [
    ("the router without its bias", |w| w.bias.fill(0.0)),
    ("the experts' sum 0.1% off", |w| w.latent_norm.iter_mut().for_each(|v| *v *= 1.001)),
    ("the weights 0.1% off", |w| w.scale *= 1.001),
    ("each expert the one after it", |w| {
        w.experts[0] = &w.experts[0][NX_MATRIX..];
        w.experts[1] = &w.experts[1][NX_MATRIX..];
    }),
    ("the up matrices of the next expert", |w| w.experts[0] = &w.experts[0][NX_MATRIX..]),
    ("the way down from the shared expert's rows", |w| w.latent_down = Matrix { data: &w.shared_up.data[..w.latent_down.data.len()], ..w.latent_down }),
    ("one expert fewer", |w| w.top -= 1),
];

/// Every feed-forward part; `io` is [part][token] of the exact pass. What is wrong goes to `failed`.
pub fn check_ffn(gpu: &Gpu, m: &Nano, io: &[Vec<PartIo>], failed: &mut Vec<String>) -> Result<(), String> {
    let (n, top) = (io[0].len(), m.s.n_expert_used);
    let (mut plain, mut routed) = (Vec::new(), Vec::new());
    let mut p = 0;
    for il in 0..m.s.n_layer {
        if m.s.ff[il].max(m.s.ff_exp[il]) > 0 {
            if m.s.ff_exp[il] > 0 { &mut routed } else { &mut plain }.push((il, &io[p + 1]));
            p += 1;
        }
        p += 1;
    }
    let b = Bench { gpu, k: FfnKernels::new(gpu)?, x: PartIn::new(gpu, WIDE_MAX)?, routed: PartIn::new(gpu, WIDE_MAX)? };
    let mut other_bits = Vec::new();

    let mut far = Vec::new();
    for &(il, io) in &plain {
        let l = GpuPlain::new(gpu, m, il)?;
        let w = PlainWork::new(gpu, n, m.s.ff[il])?;
        let run = |per: usize| -> Result<Vec<f32>, String> {
            let mut all = Vec::new();
            for part in io.chunks(per) {
                b.put(&b.x, &part.iter().flat_map(|t| t.x.iter().copied()).collect::<Vec<_>>())?;
                let out = l.run(gpu, &b.k, &b.x, part.len(), &w)?;
                gpu.sync()?;
                all.extend(gpu.download(&out)?);
            }
            Ok(all)
        };
        let ones = run(1)?;
        if !bits(&run(T_MAX)?).eq(bits(&ones)) || !bits(&run(n)?).eq(bits(&ones)) {
            other_bits.push(il);
        }
        far.extend(ones.chunks(NS_WIDTH).zip(io.iter()).map(|(a, t)| rel(a, &t.out)));
    }
    println!("plain parts: output {:5}   {:.1e}  {:.1e}", far.len(), quantile(&far, 0.5), quantile(&far, 1.0));
    if quantile(&far, 1.0).is_nan() || quantile(&far, 0.5) > MAX_MEDIAN || quantile(&far, 1.0) > MAX_WORST {
        failed.push(format!("plain parts: median {:.1e}, worst {:.1e}", quantile(&far, 0.5), quantile(&far, 1.0)));
    }

    check_products(gpu, m, routed[0].0, failed)?;
    check_columns(gpu, m, routed[0].0, failed)?;
    let exact = par_map(routed.len() * n, |i| {
        let (il, io) = routed[i / n];
        m.ffn(il, Rounding::Engine, &io[i % n].x, io[i % n].routed.as_deref())
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    if exact.iter().enumerate().any(|(i, e)| !bits(&e.out).eq(bits(&routed[i / n].1[i % n].out))) {
        return Err("a feed-forward part of the exact pass gives another output alone".into());
    }
    let mut w = FfnWork::new(gpu, n, top, Some(Scratch::Whole(FEW_SLOTS)))?;
    // one bank for a layer after the other, with room for all its experts
    let bank = || Ok::<_, String>(Rc::new(RefCell::new(ExpertBank::new(gpu, EXPERT_BYTES, NX_EXPERTS, NX_EXPERTS, vec![0], false, None)?)));
    let mut far = Far::default();
    for (i, &(il, io)) in routed.iter().enumerate() {
        let mut l = GpuFfn::new(gpu, &FfnWeights::of(m, il)?, 0, bank()?)?;
        let ones = b.run(&mut l, io, 1, false, &mut w)?;
        far.add(&ones, &exact[i * n..][..n]);
        if !b.run(&mut l, io, T_MAX, false, &mut w)?.same(&ones) || !b.run(&mut l, io, n, true, &mut w)?.same(&ones) {
            other_bits.push(il);
        }
    }
    println!("experts: weights     {:5}   {:.1e}  {:.1e}", far.weights.len(), quantile(&far.weights, 0.5), quantile(&far.weights, 1.0));
    println!("experts: output      {:5}   {:.1e}  {:.1e}", far.out.len(), quantile(&far.out, 0.5), quantile(&far.out, 1.0));
    println!("experts: {} of {} tokens chose others than in the exact pass", far.other, far.tokens);
    failed.extend(far.over().into_iter().map(|f| format!("experts, {f}")));

    // the device places the experts itself, in too few slots, and reads fetch what is missing, in rounds
    for &(il, io) in [&routed[0], &routed[routed.len() - 1]] {
        let weights = FfnWeights::of(m, il)?;
        // a scratch area knows a layer by its place in the bank, so each bank needs its own
        let mut w = FfnWork::new(gpu, n, top, Some(Scratch::Whole(FEW_SLOTS)))?;
        let banks = Banks::new(gpu, &[EXPERT_BYTES], FEW_SLOTS, NX_EXPERTS, T_MAX * top, true, false)?;
        banks.pin_all(gpu, &[weights.experts], |_| ())?;
        let mut small = GpuFfn::new(gpu, &weights, 0, banks.of(0))?;
        let ones = b.run(&mut small, io, 1, false, &mut w)?;
        let mut large = GpuFfn::new(gpu, &weights, 0, bank()?)?;
        let want = b.run(&mut large, io, 1, false, &mut w)?;
        let (fours, read) = (b.run(&mut small, io, T_MAX, false, &mut w)?, b.run(&mut small, io, n, true, &mut w)?);
        for (what, got) in [("one by one", &ones), ("in fours", &fours), ("in a read", &read)] {
            if !got.same(&want) {
                failed.push(format!("experts, layer {il}, placed by the device, {what}: {}", got.differs(&want, top)));
            }
        }
        println!("layer {il} with {FEW_SLOTS} slots, the device placing the experts: {} copies", banks.uploads());
    }
    // experts in RAM by column: too few slots on the card, and RAM for 76 of them
    for &(il, io) in [&routed[0], &routed[routed.len() - 1]] {
        let weights = FfnWeights::of(m, il)?;
        let mut w = FfnWork::new(gpu, n, top, Some(Scratch::Whole(FEW_SLOTS)))?;
        let want = b.run(&mut GpuFfn::new(gpu, &weights, 0, bank()?)?, io, 1, false, &mut w)?;
        let mut ram = RamExperts::new(gpu, vec![(m.g, weights.experts)], NX_EXPERTS, (EXPERT_BYTES, by_column), 1, 0)?;
        for (few, scratch) in [("few", Scratch::Halves(FEW_SLOTS / 3, FEW_SLOTS)), ("enough", Scratch::Halves(NX_EXPERTS, NX_EXPERTS))] {
            let mut w = FfnWork::new(gpu, n, top, Some(scratch))?;
            let banks = Banks::new(gpu, &[FIRST_BYTES], FEW_SLOTS, NX_EXPERTS, T_MAX * top, false, false)?;
            let mut l = GpuFfn::new(gpu, &weights, 0, banks.of(0))?;
            // a read in parts finds columns of the part before
            for (what, per, wide, again) in [
                ("one by one", 1, false, false),
                ("in fours", T_MAX, false, false),
                ("in a read", n, true, false),
                ("in a read of parts", 7, true, false),
                ("in a read of parts, whole matrices", 7, true, true),
                ("in a read after that", n, true, false),
            ] {
                let got = b.run_from(&mut l, io, per, wide, &mut w, Some(&mut ram), again)?;
                if !got.same(&want) {
                    failed.push(format!("experts, layer {il}, in RAM by column, {few} places for a read, {what}: {}", got.differs(&want, top)));
                }
            }
        }
        println!("layer {il} with the experts in RAM by column: {} read from the file", ram.from_file);
    }
    if !other_bits.is_empty() {
        failed.push(format!("feed-forward parts: other bits with another number of tokens at a time, layers {other_bits:?}"));
    }

    println!("faults put in on purpose, and in how many of 4 layers they show:");
    for (name, change) in FAULTS {
        let mut seen = 0;
        for i in (0..routed.len()).step_by(routed.len().div_ceil(4)) {
            let (il, io) = routed[i];
            let mut weights = FfnWeights::of(m, il)?;
            change(&mut weights);
            // a bank wants all experts: those cut off at the front are missing at the end
            let short = weights.experts;
            let filled: Vec<Vec<u8>> =
                short.iter().map(|x| if x.is_empty() { Vec::new() } else { [x, &vec![0u8; NX_EXPERTS * NX_MATRIX - x.len()][..]].concat() }).collect();
            if short.iter().any(|x| !x.is_empty() && x.len() < NX_EXPERTS * NX_MATRIX) {
                weights.experts = std::array::from_fn(|i| filled[i].as_slice());
            }
            let mut l = GpuFfn::new(gpu, &weights, 0, bank()?)?;
            let got = b.run(&mut l, &io[..n.min(24)], 1, false, &mut w)?;
            let mut far = Far::default();
            if weights.top == top {
                far.add(&got, &exact[i * n..][..n.min(24)]);
            } else {
                far.out.extend(got.out.chunks(NS_WIDTH).zip(&exact[i * n..]).map(|(a, e)| rel(a, &e.out)));
                far.weights.push(0.0);
            }
            seen += !far.over().is_empty() as usize;
        }
        println!("  {name:48} {seen}");
        if seen == 0 {
            failed.push(format!("a fault does not show: {name}"));
        }
    }
    Ok(())
}

/// `bench-nano-ffn <model>`: the feed-forward parts with every expert in the bank, in microseconds a layer: best and
/// median.
pub fn bench_nano_ffn(model: &str) -> Result<(), String> {
    const ROUNDS: usize = 9;
    const LAYERS: usize = 4;
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let gpu = Gpu::new()?;
    let top = m.s.n_expert_used;
    let b = Bench { gpu: &gpu, k: FfnKernels::new(&gpu)?, x: PartIn::new(&gpu, WIDE_MAX)?, routed: PartIn::new(&gpu, WIDE_MAX)? };
    let some = |by: usize| (0..WIDE_MAX * NS_WIDTH).map(|i| (i * by % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<_>>();
    b.put(&b.x, &some(7919))?;
    b.put(&b.routed, &some(104_729))?;
    let mut w = FfnWork::new(&gpu, WIDE_MAX, top, Some(Scratch::Whole(1)))?;
    let which: Vec<usize> = (0..m.s.n_layer).filter(|il| m.s.ff_exp[*il] > 0).take(LAYERS).collect();
    let bank = Rc::new(RefCell::new(ExpertBank::new(&gpu, EXPERT_BYTES, LAYERS * NX_EXPERTS, NX_EXPERTS, (0..LAYERS).collect(), false, None)?));
    let mut layers = Vec::new();
    for (place, il) in which.iter().enumerate() {
        let weights = FfnWeights::of(&m, *il)?;
        // every expert has a slot, so that nothing is copied while the clock runs
        for e in (0..NX_EXPERTS as u32).collect::<Vec<_>>().chunks(64) {
            bank.borrow_mut().plan(&gpu, place, e, 1, weights.experts)?;
        }
        layers.push(GpuFfn::new(&gpu, &weights, place, bank.clone())?);
    }
    let time = |t: usize, what: &str, n: usize, f: &mut dyn FnMut() -> Result<(), String>| -> Result<(), String> {
        let mut took = Vec::new();
        for round in 0..=ROUNDS {
            gpu.sync()?;
            if round == 1 {
                gpu.reset_profile();
            }
            let start = Instant::now();
            f()?;
            gpu.sync()?;
            // the first round is a warm-up
            if round > 0 {
                took.push(1e6 * start.elapsed().as_secs_f64() / n as f64);
            }
        }
        took.sort_by(f64::total_cmp);
        println!("{what}, {t:3} at once: {:8.1} {:8.1} a layer", took[0], took[ROUNDS / 2]);
        gpu.take_profile((ROUNDS * n) as f64);
        Ok(())
    };
    for t in [1, T_MAX] {
        time(t, "experts, a step", LAYERS, &mut || layers.iter_mut().try_for_each(|l| l.run(&gpu, &b.k, &b.x, &b.routed, t, &w, None).map(|_| ())))?;
    }
    for t in [64, WIDE_MAX] {
        time(t, "experts, a read", LAYERS, &mut || {
            layers.iter_mut().try_for_each(|l| l.run_wide(&gpu, &b.k, &b.x, &b.routed, t, &mut w, None, false).map(|_| ()))
        })?;
    }
    let plain = GpuPlain::new(&gpu, &m, 0)?;
    let pw = PlainWork::new(&gpu, WIDE_MAX, m.s.ff[0])?;
    for t in [1, T_MAX, WIDE_MAX] {
        time(t, "a plain part", 1, &mut || plain.run(&gpu, &b.k, &b.x, t, &pw).map(|_| ()))?;
    }
    Ok(())
}
