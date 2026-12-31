//! The recurrent layers of Mistral 5 Nano on the card against the pass in 64-bit arithmetic, for `nano-parts`.

use super::parts::{quantile, rel};
use crate::gguf::Gguf;
use crate::hip::{Gpu, PartIn, GDP_CHANNELS, GDP_INNER, GDP_RATES, GDP_STATE, NS_WIDTH, T_MAX, WIDE_MAX};
use crate::math64::par_map;
use crate::nano::exact::{gdp_state, GdpIo, PartIo};
use crate::nano::gpu_gdp::{GdpLayerKernels, GdpWeights, GdpWork, GpuGdp};
use crate::nano::model::{Nano, UPDATES};
use crate::quant::quantize_q8_0;
use std::path::Path;
use std::time::Instant;

/// Limits for the relative RMS distance. The inputs of the first and of the last product are rounded to 8 bits, and where
/// a value lies next to a step, f32 and f64 may round it to different sides. For the first one the host can tell: a
/// token whose input rounds the same in both may show nothing but float rounding up to the last product (MAX_STATE). In
/// all else the median is held tightly, a single token only to what such a step explains.
const MAX_STATE: f64 = 1e-6;
/// the same for the state part alone after `LONG` tokens
const MAX_LONG: f64 = 1e-5;
const MAX_MEDIAN: f64 = 5e-6;
const MAX_WORST: f64 = 2e-2;
/// Tokens of the run of the state part alone, which shows whether errors pile up.
const LONG: usize = 2040;
/// Tokens that a fault is tried on.
const FAULT_TOKENS: usize = 12;

const NAMES: [&str; 4] = ["GDP: history", "GDP: state", "GDP: before the last product", "GDP: output"];

/// One recurrent layer of the exact pass, token by token.
struct Seen<'a> {
    il: usize,
    io: &'a [PartIo],
}

impl Seen<'_> {
    fn gdp(&self, t: usize) -> &GdpIo {
        self.io[t].gdp.as_ref().expect("a recurrent layer")
    }
}

/// Whether `quantize_q8_0` rounds every value as f64 does.
pub(super) fn rounds_alike(x: &[f32]) -> bool {
    let q = quantize_q8_0(x);
    x.as_chunks::<32>().0.iter().zip(q.q.as_chunks::<32>().0).all(|(x, q)| {
        let amax = x.iter().fold(0f64, |m, v| m.max((*v as f64).abs()));
        x.iter().zip(q).all(|(v, q)| amax == 0.0 || (*v as f64 * (127.0 / amax)).round_ties_even() == *q as f64)
    })
}

/// The device side of the check.
struct Bench<'a> {
    gpu: &'a Gpu,
    k: GdpLayerKernels,
    x: PartIn,
    w: GdpWork,
}

fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

impl Bench<'_> {
    fn put(&self, io: &[PartIo]) -> Result<(), String> {
        let q = quantize_q8_0(&io.iter().flat_map(|t| t.x.iter().copied()).collect::<Vec<_>>());
        self.gpu.sync()?;
        self.gpu.put(&self.x.q.slice(0, q.q.len()), &q.q)?;
        self.gpu.put(&self.x.d.slice(0, q.d.len()), &q.d)
    }

    fn carried(&self, dev: &GpuGdp) -> Result<[Vec<f32>; 2], String> {
        self.gpu.sync()?;
        let [hist, state] = dev.carried();
        Ok([self.gpu.download(hist)?, self.gpu.download(state)?])
    }

    /// Runs all of `io`, `per` tokens at a time, or in one go with `wide`: the inputs of the last product and the
    /// outputs, end to end.
    fn all(&self, dev: &mut GpuGdp, io: &[PartIo], per: usize, wide: bool) -> Result<[Vec<f32>; 2], String> {
        let mut got = [Vec::new(), Vec::new()];
        for part in io.chunks(per) {
            self.put(part)?;
            let out =
                if wide { dev.run_wide(self.gpu, &self.k, &self.x, part.len(), &self.w)? } else { dev.run(self.gpu, &self.k, &self.x, part.len(), &self.w)? };
            self.gpu.sync()?;
            got[0].extend(self.gpu.download(&self.w.inner.x.slice(0, part.len() * GDP_INNER))?);
            got[1].extend(self.gpu.download(&out)?);
        }
        Ok(got)
    }

    /// Each of the first `n` tokens alone, from the exact state before it: the distances of history, state, the last
    /// product's input, and output. Tokens whose input does not round alike are left out, apart from the output's.
    fn alone(&self, dev: &mut GpuGdp, seen: &Seen, n: usize) -> Result<[Vec<f64>; 4], String> {
        let mut far: [Vec<f64>; 4] = Default::default();
        dev.reset(self.gpu)?;
        for t in 0..n {
            if t > 0 {
                let before = seen.gdp(t - 1);
                let [hist, state] = dev.carried();
                self.gpu.put(hist, &before.hist)?;
                self.gpu.put(state, &before.state)?;
            }
            let [inner, out] = self.all(dev, &seen.io[t..t + 1], 1, false)?;
            let [hist, state] = self.carried(dev)?;
            let want = seen.gdp(t);
            for (far, (got, want)) in far.iter_mut().zip([(&hist, &want.hist), (&state, &want.state), (&inner, &want.inner), (&out, &seen.io[t].out)]) {
                far.push(rel(got, want));
            }
            if !rounds_alike(&seen.io[t].x) {
                far[..3].iter_mut().for_each(|f| f.truncate(f.len() - 1));
            }
        }
        Ok(far)
    }
}

/// The faults that go in through the weights: each must be over a limit somewhere.
type Fault = (&'static str, fn(&mut GdpWeights));

/// Where matrix `u`, `h` of the keys and of the values starts in `GdpWeights::qkvz`, and beta in `rates`.
const HEADS: usize = crate::hip::GDP_HEADS;
fn key_at(u: usize, h: usize) -> usize {
    1 + u * HEADS + h
}

const FAULTS: [Fault; 8] = [
    ("the first and the last update swapped", |w| {
        let d = [GDP_INNER * 2 * w.taps, GDP_INNER * w.taps];
        for h in 0..HEADS {
            let (first, last) = (key_at(0, h), key_at(UPDATES - 1, h));
            w.qkvz.swap(first, last);
            w.qkvz.swap(first + UPDATES * HEADS, last + UPDATES * HEADS);
            w.rates.swap(first - 1 + HEADS, last - 1 + HEADS);
        }
        // the taps go with their channels: q, then the keys, then the values
        let (k, v) = (d[0], d[0] * (1 + UPDATES));
        for (at, n) in [(k, d[0]), (v, d[1])] {
            let (a, b) = w.conv[at..at + UPDATES * n].split_at_mut((UPDATES - 1) * n);
            a[..n].swap_with_slice(b);
        }
    }),
    ("keys laid out by head first", |w| {
        let keys = w.qkvz[key_at(0, 0)..key_at(UPDATES, 0)].to_vec();
        for u in 0..UPDATES {
            for h in 0..HEADS {
                w.qkvz[key_at(u, h)] = keys[h * UPDATES + u];
            }
        }
    }),
    ("the decay three times", |w| w.a.iter_mut().for_each(|a| *a *= 3.0)),
    ("alpha and the first beta swapped", |w| w.rates.rotate_left(HEADS)),
    ("the rate of decay 0.1% off", |w| w.a.iter_mut().for_each(|a| *a *= 1.001)),
    ("one tap of one value 0.1% off", |w| {
        let last = w.conv.len() - 1;
        w.conv[last] *= 1.001;
    }),
    ("the norm's weights of two heads swapped", |w| {
        let (a, b) = w.norm.split_at_mut(crate::hip::GDP_VALUE);
        a.swap_with_slice(&mut b[..crate::hip::GDP_VALUE]);
    }),
    ("1e-5 for 1e-6 in the norm of q and k", |w| w.qk_eps *= 10.0),
];

/// Every recurrent layer; `io` is [part][token] of the exact pass. What is wrong goes to `failed`.
pub fn check_gdp(gpu: &Gpu, m: &Nano, io: &[Vec<PartIo>], failed: &mut Vec<String>) -> Result<(), String> {
    let mut layers = Vec::new();
    let mut p = 0;
    for il in 0..m.s.n_layer {
        if m.s.recurrent[il] {
            layers.push(Seen { il, io: &io[p] });
        }
        p += if m.s.ff[il].max(m.s.ff_exp[il]) > 0 { 2 } else { 1 };
    }
    let n = io[0].len();
    let b = Bench { gpu, k: GdpLayerKernels::new(gpu)?, x: PartIn::new(gpu, WIDE_MAX)?, w: GdpWork::new(gpu, WIDE_MAX)? };
    // with faults: every eighth layer
    let tried: Vec<usize> = (0..layers.len()).step_by(8).collect();
    let mut found = vec![(0usize, 0f64); FAULTS.len()];
    let mut far: [Vec<f64>; 4] = Default::default();
    let mut carried: [Vec<f64>; 4] = Default::default();
    let (mut other_bits, mut not_back) = (Vec::new(), Vec::new());
    let long: Vec<LongRun> = par_map(layers.len(), |i| LongRun::new(m, &layers[i]));
    let mut drift: [Vec<f64>; 2] = Default::default();
    for (i, seen) in layers.iter().enumerate() {
        let w = GdpWeights::of(m, seen.il)?;
        let mut dev = GpuGdp::new(gpu, &w)?;
        far.iter_mut().zip(b.alone(&mut dev, seen, n)?).for_each(|(all, v)| all.extend(v));

        // the card's own state from token to token; and the same tokens in fours and in one go
        dev.reset(gpu)?;
        let mut early = vec![b.carried(&dev)?];
        let mut ones = [Vec::new(), Vec::new()];
        for part in [&seen.io[..1], &seen.io[1..2], &seen.io[2..3], &seen.io[3..]] {
            ones.iter_mut().zip(b.all(&mut dev, part, 1, false)?).for_each(|(all, v)| all.extend(v));
            early.push(b.carried(&dev)?);
        }
        let end = early.pop().expect("one was pushed");
        let want = seen.gdp(n - 1);
        carried[0].push(rel(&end[0], &want.hist));
        carried[1].push(rel(&end[1], &want.state));
        for t in 0..n {
            carried[2].push(rel(&ones[0][t * GDP_INNER..][..GDP_INNER], &seen.gdp(t).inner));
            carried[3].push(rel(&ones[1][t * NS_WIDTH..][..NS_WIDTH], &seen.io[t].out));
        }
        let same = |a: &[Vec<f32>; 2], b: &[Vec<f32>; 2]| bits(&a[0]).eq(bits(&b[0])) && bits(&a[1]).eq(bits(&b[1]));
        for (per, wide) in [(T_MAX, false), (n, true), (n / 2 + 1, true)] {
            dev.reset(gpu)?;
            let got = b.all(&mut dev, seen.io, per, wide)?;
            if !same(&got, &ones) || !same(&b.carried(&dev)?, &end) {
                other_bits.push(format!("layer {} by {per}", seen.il));
            }
        }
        for back in 1..T_MAX {
            dev.reset(gpu)?;
            b.all(&mut dev, &seen.io[..T_MAX], T_MAX, false)?;
            dev.back(back);
            if !same(&b.carried(&dev)?, &early[T_MAX - back]) {
                not_back.push(format!("layer {} by {back}", seen.il));
            }
        }
        drift.iter_mut().zip(long[i].compare(&b, &mut dev, seen)?).for_each(|(all, v)| all.push(v));

        if tried.contains(&i) {
            drop(dev);
            for ((_, change), found) in FAULTS.iter().zip(&mut found) {
                let mut w = GdpWeights::of(m, seen.il)?;
                change(&mut w);
                let far = b.alone(&mut GpuGdp::new(gpu, &w)?, seen, FAULT_TOKENS.min(n))?;
                let worst = far[..3].iter().flatten().fold(0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(*b) });
                found.0 += (worst > MAX_STATE || quantile(&far[3], 0.5) > MAX_MEDIAN) as usize;
                found.1 = found.1.max(worst);
            }
        }
    }
    for (what, far, tight) in [("each token from the exact state", &far, 3), ("the card's own state carried on", &carried, 0)] {
        println!("{what}");
        for (i, (name, v)) in NAMES.iter().zip(far).enumerate() {
            let (median, worst) = (quantile(v, 0.5), quantile(v, 1.0));
            println!("{name:28} {:6}   {median:.1e}  {worst:.1e}", v.len());
            let (max_median, max_worst) = if i < tight { (MAX_STATE, MAX_STATE) } else { (MAX_MEDIAN, MAX_WORST) };
            // not `>`, so that a NaN fails
            if median.is_nan() || worst.is_nan() || median > max_median || worst > max_worst {
                failed.push(format!("{name}, {what}: median {median:.1e}, worst {worst:.1e}, limits {max_median:.0e} and {max_worst:.0e}"));
            }
        }
    }
    println!(
        "the state part alone over {LONG} tokens, {} layers: the last 60 reads at most {:.1e}, the last state {:.1e}",
        drift[0].len(),
        quantile(&drift[0], 1.0),
        quantile(&drift[1], 1.0)
    );
    for (name, v) in ["reads", "state"].into_iter().zip(&drift) {
        let worst = quantile(v, 1.0);
        if worst.is_nan() || worst > MAX_LONG {
            failed.push(format!("GDP over {LONG} tokens, {name}: {worst:.1e}, limit {MAX_LONG:.0e}"));
        }
    }
    if !other_bits.is_empty() {
        failed.push(format!("GDP: other bits with another number of tokens at a time: {other_bits:?}"));
    }
    if !not_back.is_empty() {
        failed.push(format!("GDP: taking tokens back does not give the earlier state: {not_back:?}"));
    }
    println!("faults put in on purpose, and in how many layers they show:");
    for ((name, _), (seen, worst)) in FAULTS.iter().zip(found) {
        println!("  {name:40} {seen} of {}, at most {worst:.1e}", tried.len());
        if seen == 0 {
            failed.push(format!("a fault does not show: {name}"));
        }
    }
    Ok(())
}

/// The state part in f64 over `LONG` tokens, put together from those of the text.
struct LongRun {
    reads: Vec<f32>,
    state: Vec<f32>,
}

/// The token of the text that stands at place `t`: all of them in every stretch of `n`, each stretch in another order.
fn long_token(t: usize, n: usize) -> usize {
    let step = (0..).map(|i| 2 * (t / n + i) + 1).find(|s| gcd(*s, n) == 1).expect("a step");
    (t % n * step + t / n) % n
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

impl LongRun {
    fn new(m: &Nano, seen: &Seen) -> LongRun {
        let f32s = |t: &str| m.f32s(&format!("blk.{}.{t}", seen.il), HEADS).expect("`GdpWeights::of` reads the same");
        let (a, dt) = (f32s("ssm_a.weight"), f32s("ssm_dt.bias"));
        let mut state = vec![0f64; GDP_STATE];
        let mut reads = Vec::new();
        let wide = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<_>>();
        for t in 0..LONG {
            let g = seen.gdp(long_token(t, seen.io.len()));
            let read = gdp_state(&m.s, &a, &dt, &wide(&g.qkv), &wide(&g.rates), &mut state);
            if t >= LONG - 60 {
                reads.extend(read.iter().map(|v| *v as f32));
            }
        }
        LongRun { reads, state: state.iter().map(|v| *v as f32).collect() }
    }

    fn compare(&self, b: &Bench, dev: &mut GpuGdp, seen: &Seen) -> Result<[f64; 2], String> {
        dev.reset(b.gpu)?;
        let mut reads = Vec::new();
        let order: Vec<usize> = (0..LONG).map(|t| long_token(t, seen.io.len())).collect();
        for part in order.chunks(WIDE_MAX) {
            let all = |f: fn(&GdpIo) -> &[f32]| part.iter().flat_map(|t| f(seen.gdp(*t)).iter().copied()).collect::<Vec<_>>();
            b.gpu.sync()?;
            b.gpu.put(&b.w.qkv.slice(0, part.len() * GDP_CHANNELS), &all(|g| &g.qkv))?;
            b.gpu.put(&b.w.rates.slice(0, part.len() * GDP_RATES), &all(|g| &g.rates))?;
            dev.read_states(b.gpu, &b.k, part.len(), &b.w)?;
            b.gpu.sync()?;
            reads.extend(b.gpu.download(&b.w.attn.slice(0, part.len() * GDP_INNER))?);
        }
        let state = b.carried(dev)?[1].clone();
        Ok([rel(&reads[reads.len() - self.reads.len()..], &self.reads), rel(&state, &self.state)])
    }
}

/// `bench-nano-gdp <model>`: the recurrent layers one after the other, in microseconds a layer: best and median.
pub fn bench_nano_gdp(model: &str) -> Result<(), String> {
    const ROUNDS: usize = 15;
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let gpu = Gpu::new()?;
    let (k, x, w) = (GdpLayerKernels::new(&gpu)?, PartIn::new(&gpu, WIDE_MAX)?, GdpWork::new(&gpu, WIDE_MAX)?);
    let recurrent: Vec<usize> = (0..m.s.n_layer).filter(|il| m.s.recurrent[*il]).collect();
    let mut layers = recurrent.iter().map(|il| GpuGdp::new(&gpu, &GdpWeights::of(&m, *il)?)).collect::<Result<Vec<_>, String>>()?;
    let q = quantize_q8_0(&(0..WIDE_MAX * NS_WIDTH).map(|i| (i * 7919 % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<_>>());
    gpu.put(&x.q, &q.q)?;
    gpu.put(&x.d, &q.d)?;
    for t in [1, T_MAX, 64, WIDE_MAX] {
        let mut took = Vec::new();
        for round in 0..=ROUNDS {
            gpu.sync()?;
            if round == 1 {
                gpu.reset_profile();
            }
            let start = Instant::now();
            for l in &mut layers {
                if t <= T_MAX {
                    l.run(&gpu, &k, &x, t, &w)?;
                } else {
                    l.run_wide(&gpu, &k, &x, t, &w)?;
                }
            }
            gpu.sync()?;
            // the first round is a warm-up
            if round > 0 {
                took.push(1e6 * start.elapsed().as_secs_f64() / layers.len() as f64);
            }
        }
        took.sort_by(f64::total_cmp);
        println!("GDP, {t:3} tokens: {:7.1} {:7.1} a layer, {:.2} ms a step", took[0], took[ROUNDS / 2], 1e-3 * took[ROUNDS / 2] * layers.len() as f64);
        gpu.take_profile((ROUNDS * layers.len()) as f64);
    }
    Ok(())
}
