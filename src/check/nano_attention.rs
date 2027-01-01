//! The attention layers of Mistral 5 Nano on the card against the pass in 64-bit arithmetic, for `nano-parts`.

use super::nano_gdp::rounds_alike;
use super::parts::{quantile, rel};
use crate::gguf::Gguf;
use crate::hip::{Gpu, NaKernels, NaLists, PartIn, NA_HEAD, NA_IDX, NA_PICK_ROOM, NA_QUERY, NS_WIDTH, T_MAX, WIDE_MAX};
use crate::math64::{par_map, Rounding};
use crate::nano::exact::{AttnIo, PartIo};
use crate::nano::gpu_attention::{AttnWeights, AttnWork, GpuAttention};
use crate::nano::model::Nano;
use crate::quant::{f16_to_f32, f32_to_f16, quantize_q8_0};
use std::path::Path;
use std::time::Instant;

/// The rows are kept as f16. A value that f32 and f64 round to different sides of a step is one step off; no value may
/// be further off (but for MAX_ROW_ERROR times the RMS of its row, which matters next to zero), nor more than
/// MAX_ROUNDED of them.
const MAX_ROUNDED: f64 = 2e-3;
const MAX_ROW_ERROR: f64 = 2e-6;
/// Limits for the relative RMS distance. MAX_INNER holds for tokens whose input rounds to the same 8 bits in f32 and
/// f64, and that read the same tokens; the others and the output only have a median and a loose limit.
const MAX_INNER: f64 = 5e-5;
/// The same where the rows are the card's own, some of them from inputs that round otherwise.
const MAX_CARRIED: f64 = 2e-4;
const MAX_MEDIAN: f64 = 5e-6;
const MAX_WORST: f64 = 2e-2;
/// The part of the tokens past the limit that may read others than the exact pass: scores next to each other.
const MAX_OTHER: f64 = 0.01;
/// A limit that a short text is past, and the long run: how far past the real one, and how many tokens are compared.
const SHORT_TOP: usize = 16;
const LONG_MORE: usize = 256;
const LONG_READS: usize = 32;

struct Bench<'a> {
    gpu: &'a Gpu,
    k: NaKernels,
    x: PartIn,
}

/// What a run of tokens left, end to end: the last product's input, the output, and per token what it read.
#[derive(Default)]
struct Got {
    inner: Vec<f32>,
    out: Vec<f32>,
    cells: Vec<Vec<u32>>,
}

fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

impl Got {
    fn same(&self, o: &Got) -> bool {
        self.cells == o.cells && bits(&self.inner).eq(bits(&o.inner)) && bits(&self.out).eq(bits(&o.out))
    }
}

impl Bench<'_> {
    fn run(&self, dev: &mut GpuAttention, xs: &[&[f32]], per: usize, w: &AttnWork) -> Result<Got, String> {
        let mut got = Got::default();
        for part in xs.chunks(per) {
            let x: Vec<f32> = part.concat();
            let q = quantize_q8_0(&x);
            self.gpu.sync()?;
            self.gpu.put(&self.x.x.slice(0, x.len()), &x)?;
            self.gpu.put(&self.x.q.slice(0, x.len()), &q.q)?;
            self.gpu.put(&self.x.d.slice(0, q.d.len()), &q.d)?;
            let (pos0, top) = (dev.len(), w.lists.top_k);
            let out = dev.run(self.gpu, &self.k, &self.x, part.len(), w)?;
            self.gpu.sync()?;
            got.inner.extend(self.gpu.download(&w.inner.slice(0, part.len() * NA_QUERY))?);
            got.out.extend(self.gpu.download(&out)?);
            for i in 0..part.len() {
                let (row, n) = if pos0 + i < top { (0, pos0 + i + 1) } else { (1 + i, top) };
                got.cells.push(self.gpu.download(&w.lists.lists.slice(row * top, n))?.iter().map(|c| *c as u32).collect());
            }
        }
        Ok(got)
    }

    /// The rows in the caches: keys, values, indexer keys of `n` tokens from the first.
    fn rows(&self, dev: &GpuAttention, n: usize) -> Result<[Vec<u16>; 3], String> {
        self.gpu.sync()?;
        let r = &dev.rows;
        Ok([self.gpu.download(&r.k.slice(0, n * NA_HEAD))?, self.gpu.download(&r.v.slice(0, n * NA_HEAD))?, self.gpu.download(&r.idx.slice(0, n * NA_IDX))?])
    }

    /// Puts the exact rows of token `t` into the caches.
    fn put_rows(&self, dev: &GpuAttention, t: usize, io: &AttnIo) -> Result<(), String> {
        let r = &dev.rows;
        for ((to, n), row) in [(&r.k, NA_HEAD), (&r.v, NA_HEAD), (&r.idx, NA_IDX)].into_iter().zip(&io.rows) {
            self.gpu.put(&to.slice(t * n, n), &row.iter().map(|v| f32_to_f16(*v)).collect::<Vec<_>>())?;
        }
        Ok(())
    }
}

/// Values of rows that differ from the exact pass.
#[derive(Default)]
struct RowsOff {
    values: usize,
    /// off at all, and by more than one step
    rounded: usize,
    wrong: usize,
}

impl RowsOff {
    fn add(&mut self, got: &[u16], want: &[f32]) {
        let room = MAX_ROW_ERROR * (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        self.values += got.len();
        for (g, w) in got.iter().zip(want) {
            let bits = f32_to_f16(*w);
            if *g == bits {
                continue;
            }
            self.rounded += 1;
            // the next f16 away from zero
            let step = (f16_to_f32(bits + 1) - f16_to_f32(bits)).abs() as f64;
            let off = (f16_to_f32(*g) as f64 - *w as f64).abs();
            // not `>`, so that a NaN counts
            if off.is_nan() || off > step * 1.001 + room {
                self.wrong += 1;
            }
        }
    }

    fn over(&self) -> bool {
        self.wrong > 0 || self.rounded as f64 > MAX_ROUNDED * self.values as f64
    }
}

#[derive(Default)]
struct Far {
    rows: RowsOff,
    inner: Vec<f64>,
    out: Vec<f64>,
    /// tokens past the limit that read others than in the exact pass, and the most tokens exchanged for one
    other: usize,
    exchanged: usize,
    chosen: usize,
}

impl Far {
    /// Token by token from place `from` on: each finds the exact rows of those before it. Those before `from` are in.
    fn alone(&mut self, b: &Bench, dev: &mut GpuAttention, xs: &[&[f32]], io: &[AttnIo], w: &AttnWork, from: usize) -> Result<(), String> {
        dev.truncate(from);
        for (t, x) in xs.iter().enumerate().skip(from) {
            let got = b.run(dev, &[x], 1, w)?;
            let own = [(&dev.rows.k, NA_HEAD), (&dev.rows.v, NA_HEAD), (&dev.rows.idx, NA_IDX)];
            for ((buf, n), want) in own.into_iter().zip(&io[t].rows) {
                if rounds_alike(x) {
                    self.rows.add(&b.gpu.download(&buf.slice(t * n, n))?, want);
                }
            }
            b.put_rows(dev, t, &io[t])?;
            self.compare(&got, 0, x, &io[t], w.lists.top_k, t);
        }
        Ok(())
    }

    fn compare(&mut self, got: &Got, at: usize, x: &[f32], want: &AttnIo, top_k: usize, t: usize) {
        self.chosen += (t >= top_k) as usize;
        if got.cells[at] != want.cells {
            self.other += 1;
            let missing = want.cells.iter().filter(|c| got.cells[at].binary_search(c).is_err()).count();
            self.exchanged = self.exchanged.max(missing);
        } else if rounds_alike(x) {
            self.inner.push(rel(&got.inner[at * NA_QUERY..][..NA_QUERY], &want.inner));
        }
        self.out.push(rel(&got.out[at * NS_WIDTH..][..NS_WIDTH], &want.out));
    }

    fn report(&self, what: &str, max_inner: f64, failed: &mut Vec<String>) {
        let r = &self.rows;
        if r.values > 0 {
            println!("attention, {what}: of {} values kept, {} are rounded to the other side and {} wrong", r.values, r.rounded, r.wrong);
        }
        if r.over() {
            failed.push(format!("attention, {what}: {} values kept are wrong, {} of {} rounded otherwise", r.wrong, r.rounded, r.values));
        }
        for (name, v, median, worst) in [("before the last product", &self.inner, max_inner, max_inner), ("output", &self.out, MAX_MEDIAN, MAX_WORST)] {
            if v.is_empty() {
                continue;
            }
            let (m, h) = (quantile(v, 0.5), quantile(v, 1.0));
            println!("attention, {what}: {name:24} {:5}   {m:.1e}  {h:.1e}", v.len());
            // not `>`, so that a NaN fails
            if m.is_nan() || h.is_nan() || m > median || h > worst {
                failed.push(format!("attention, {what}, {name}: median {m:.1e}, worst {h:.1e}, limits {median:.0e} and {worst:.0e}"));
            }
        }
        if self.chosen > 0 {
            println!("attention, {what}: {} of {} tokens read others than in the exact pass, at most {} exchanged", self.other, self.chosen, self.exchanged);
        }
        if self.other as f64 > MAX_OTHER * self.chosen as f64 {
            failed.push(format!("attention, {what}: {} of {} tokens read others", self.other, self.chosen));
        }
    }

    /// Whether a fault shows.
    fn over(&self) -> bool {
        let worst = |v: &[f64]| v.is_empty() || quantile(v, 1.0).is_nan() || quantile(v, 1.0) > MAX_INNER;
        self.rows.over() || worst(&self.inner) || quantile(&self.out, 0.5) > MAX_MEDIAN || self.other as f64 > MAX_OTHER * self.chosen as f64
    }
}

/// The faults that go in through the weights.
type Fault = (&'static str, fn(&mut AttnWeights));

const FAULTS: [Fault; 8] = [
    ("key and value swapped", |w| w.rows.swap(0, 1)),
    ("the weights of two indexer heads swapped", |w| {
        let (a, b) = w.idx_weight.split_at_mut(NS_WIDTH);
        a.swap_with_slice(&mut b[..NS_WIDTH]);
    }),
    ("the weight of one indexer head 1% off", |w| w.idx_weight[..NS_WIDTH].iter_mut().for_each(|v| *v *= 1.01)),
    ("the indexer key's norm without its bias", |w| w.idx_k_norm[1].fill(0.0)),
    ("the indexer query's norm without its bias", |w| w.idx_q_norm[1].fill(0.0)),
    ("one weight of the indexer key's norm 0.1% off", |w| {
        let i = (0..NA_IDX).max_by(|a, b| w.idx_k_norm[0][*a].abs().total_cmp(&w.idx_k_norm[0][*b].abs())).expect("weights");
        w.idx_k_norm[0][i] *= 1.001;
    }),
    ("1e-3 for 1e-6 in the indexer's norms", |w| w.eps = 1e-3),
    ("the indexer's query matrix from the wrong rows", |w| w.idx_q = crate::quant::Matrix { data: &w.q.data[..w.idx_q.data.len()], ..w.idx_q }),
];

/// Every attention layer; `io` is [part][token] of the exact pass. What is wrong goes to `failed`.
pub fn check_attention(gpu: &Gpu, m: &Nano, io: &[Vec<PartIo>], failed: &mut Vec<String>) -> Result<(), String> {
    let (n, top) = (io[0].len(), m.s.idx_top_k);
    let mut layers = Vec::new();
    let mut p = 0;
    for il in 0..m.s.n_layer {
        if !m.s.recurrent[il] {
            layers.push((il, &io[p]));
        }
        p += if m.s.ff[il].max(m.s.ff_exp[il]) > 0 { 2 } else { 1 };
    }
    if n <= SHORT_TOP + T_MAX {
        return Err(format!("attention: more than {} tokens are needed", SHORT_TOP + T_MAX));
    }
    let long_n = top + LONG_MORE;
    // sums of two inputs, no two tokens the same pair
    let long: Vec<Vec<Vec<f32>>> = layers
        .iter()
        .map(|(_, io)| (0..long_n).map(|i| io[i % n].x.iter().zip(&io[(i / n * 7 + i + 1) % n].x).map(|(a, b)| 0.8 * a + 0.6 * b).collect()).collect())
        .collect();
    fn refs(v: &[Vec<f32>]) -> Vec<&[f32]> {
        v.iter().map(Vec::as_slice).collect()
    }
    let short: Vec<Vec<&[f32]>> = layers.iter().map(|(_, io)| io.iter().map(|t| t.x.as_slice()).collect()).collect();
    // [layer * 3 + run]: all tokens read, the best 16, the long run
    let mut exact = par_map(layers.len() * 3, |i| {
        let (l, il) = (i / 3, layers[i / 3].0);
        match i % 3 {
            0 => m.attention(il, Rounding::Engine, &short[l], top, 0),
            1 => m.attention(il, Rounding::Engine, &short[l], SHORT_TOP, 0),
            _ => m.attention(il, Rounding::Engine, &refs(&long[l]), top, long_n - LONG_READS),
        }
    })
    .into_iter();

    let b = Bench { gpu, k: NaKernels::new(gpu)?, x: PartIn::new(gpu, WIDE_MAX)? };
    let work = AttnWork::new(gpu, WIDE_MAX, top, long_n)?;
    let small = AttnWork::new(gpu, WIDE_MAX, SHORT_TOP, n)?;
    let mut far: [Far; 4] = Default::default();
    let mut found = vec![0usize; FAULTS.len()];
    let mut other_bits = Vec::new();
    for (l, (il, _)) in layers.iter().enumerate() {
        let mut next = || exact.next().expect("three runs a layer");
        let (all, best, last) = (next()?, next()?, next()?);
        // the layer alone must be what the whole pass had
        if all.iter().zip(layers[l].1).any(|(a, b)| !bits(&a.out).eq(bits(&b.out))) {
            return Err(format!("layer {il}: the exact pass gives another output alone"));
        }
        let mut w = AttnWeights::of(m, *il)?;
        let mut dev = GpuAttention::new(gpu, &w, long_n)?;
        far[0].alone(&b, &mut dev, &short[l], &all, &work, 0)?;

        // the long run, in one go and in steps past the limit
        let xs = refs(&long[l]);
        dev.truncate(0);
        let got = b.run(&mut dev, &xs, WIDE_MAX, &work)?;
        for i in long_n - LONG_READS..long_n {
            far[2].compare(&got, i, xs[i], &last[i], top, i);
        }
        let rows = b.rows(&dev, long_n)?;
        // over the limit from before it, taking tokens back on the way
        let from = top - 2;
        dev.truncate(from);
        let cut = |a: usize, z: usize| Got {
            inner: got.inner[a * NA_QUERY..z * NA_QUERY].to_vec(),
            out: got.out[a * NS_WIDTH..z * NS_WIDTH].to_vec(),
            cells: got.cells[a..z].to_vec(),
        };
        let fours = b.run(&mut dev, &xs[from..from + 12], T_MAX, &work)?;
        dev.truncate(from + 9);
        let ones = b.run(&mut dev, &xs[from + 9..from + 14], 1, &work)?;
        if !fours.same(&cut(from, from + 12))
            || !ones.same(&cut(from + 9, from + 14))
            || b.rows(&dev, from + 14)?.iter().zip(&rows).any(|(a, b)| *a != b[..a.len()])
        {
            other_bits.push(format!("layer {il}, long"));
        }

        dev.pretend(long_n);
        (0..long_n - LONG_READS).try_for_each(|t| b.put_rows(&dev, t, &last[t]))?;
        far[3].alone(&b, &mut dev, &xs, &last, &work, long_n - LONG_READS)?;

        w.top_k = SHORT_TOP;
        let mut dev = GpuAttention::new(gpu, &w, n)?;
        far[1].alone(&b, &mut dev, &short[l], &best, &small, 0)?;
        let mut runs = Vec::new();
        for per in [1, T_MAX, n, n / 2 + 1] {
            dev.truncate(0);
            runs.push((b.run(&mut dev, &short[l], per, &small)?, b.rows(&dev, n)?));
        }
        if runs[1..].iter().any(|r| !r.0.same(&runs[0].0) || r.1 != runs[0].1) {
            other_bits.push(format!("layer {il}, short"));
        }
        for ((_, change), found) in FAULTS.iter().zip(&mut found) {
            let mut w = AttnWeights::of(m, *il)?;
            w.top_k = SHORT_TOP;
            change(&mut w);
            let mut far = Far::default();
            far.alone(&b, &mut GpuAttention::new(gpu, &w, n)?, &short[l], &best, &small, 0)?;
            *found += far.over() as usize;
        }
    }
    for (what, far) in [("all tokens read", MAX_INNER), ("the best 16", MAX_INNER), ("the best 2,048, own rows", MAX_CARRIED), ("the best 2,048", MAX_INNER)]
        .into_iter()
        .zip(&far)
    {
        far.report(what.0, what.1, failed);
    }
    if !other_bits.is_empty() {
        failed.push(format!("attention: other bits with another number of tokens at a time: {other_bits:?}"));
    }
    println!("faults put in on purpose, and in how many layers they show:");
    for ((name, _), seen) in FAULTS.iter().zip(found) {
        println!("  {name:48} {seen} of {}", layers.len());
        if seen == 0 {
            failed.push(format!("a fault does not show: {name}"));
        }
    }
    Ok(())
}

/// elb_na_pick against the host's sort, on made-up scores that are easy and hard for its sample: see `score`.
pub fn check_nano_pick(gpu: &Gpu) -> Result<(), String> {
    const T: usize = 3;
    const KINDS: [&str; 12] = [
        "even",
        "five values",
        "all zero",
        "both zeros and ones",
        "mostly zero",
        "in clumps",
        "best ones last",
        "three neighbours",
        "below zero",
        "lower in the sample",
        "higher in the sample",
        "best ones not in the sample",
    ];
    let k = NaKernels::new(gpu)?;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut cases, mut wrong) = (0, 0);
    // tokens by how many limits they took; the last place is for those that counted over all scores
    let mut took = [0; 5];
    for n in [2051usize, 2100, 4093, 4096, 4097, 5000, 16_384, 33_001, 65_536, 100_003, 131_072, 200_001] {
        // what the kernel's sample sees of the last token's scores: 1,024 runs of 4; the other tokens' differ by a place at most
        let mut seen = vec![n <= NA_PICK_ROOM; n];
        for run in 0..1024 {
            let at = run * (n - 4) / 1024;
            seen[at..at + 4].fill(true);
        }
        for (kind, name) in KINDS.iter().enumerate() {
            let scores: Vec<f32> = (0..T * n)
                .map(|at| {
                    let (r, i) = (next(), at % n);
                    let even = (r % 1_000_003) as f32 * 1e-6;
                    match kind {
                        0 => even,
                        1 => (r % 5) as f32,
                        2 => 0.0,
                        3 => [0.0, -0.0, 1.0, -1.0][(r % 4) as usize],
                        4 => (even - 0.985).max(0.0),
                        // 3,000 tokens in a row stand out of every 20,000
                        5 => even + if i % 20_000 < 3000 { 1.0 } else { 0.0 },
                        // 5,000 at the end, where a sample of few sees few
                        6 => even + if i + 5000 > n { 5.0 + (r % 7) as f32 } else { 0.0 },
                        7 => f32::from_bits(0x3f80_0000 + (r % 3) as u32),
                        8 => -even,
                        9 => even * if seen[i] { 0.97 } else { 1.0 },
                        10 => even * if seen[i] { 1.02 } else { 1.0 },
                        _ => even + if seen[i] { 0.0 } else { 2.0 },
                    }
                })
                .collect();
            for top_k in [1usize, 300, 2048] {
                let to = NaLists { lists: gpu.alloc((1 + T) * top_k)?, top_k };
                let (dev, looks) = (gpu.upload(&scores)?, gpu.alloc::<i32>(T)?);
                gpu.na_pick(&k, &dev, n, n - T, T, &to, 0, Some(&looks))?;
                gpu.sync()?;
                let (got, looks) = (gpu.download(&to.lists)?, gpu.download(&looks)?);
                for t in 0..T {
                    let s = &scores[t * n..][..n - T + t + 1];
                    let mut want: Vec<usize> = (0..s.len()).collect();
                    // equal ones, the two zeros too, stay in their order
                    want.sort_by(|a, b| s[*b].partial_cmp(&s[*a]).unwrap());
                    want.truncate(top_k);
                    want.sort_unstable();
                    cases += 1;
                    took[if looks[t] > 100 { 4 } else { looks[t] as usize }] += 1;
                    if got[(1 + t) * top_k..][..top_k].iter().zip(&want).any(|(g, w)| *g as usize != *w) {
                        wrong += 1;
                        println!("different: {} scores, {name}, the best {top_k}, limits tried {}", s.len(), looks[t]);
                    }
                }
            }
        }
    }
    println!("choices of Mistral 5 Nano that differ from the host's: {wrong} of {cases}");
    println!("limits tried: one {}, two {}, three {}, counted over all scores {}", took[1], took[2], took[3], took[4]);
    if wrong > 0 {
        return Err("check-pick failed".into());
    }
    if took[1..].contains(&0) {
        return Err("check-pick: a way through elb_na_pick was not tried".into());
    }
    Ok(())
}

/// `bench-nano-attention <model>`: the attention layers one after the other with so many tokens before, in microseconds a
/// layer: best and median.
pub fn bench_nano_attention(model: &str) -> Result<(), String> {
    const ROUNDS: usize = 9;
    const DEPTHS: [usize; 4] = [1000, 4000, 32_000, 128_000];
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let gpu = Gpu::new()?;
    let max = DEPTHS[DEPTHS.len() - 1] + WIDE_MAX;
    let (k, x, w) = (NaKernels::new(&gpu)?, PartIn::new(&gpu, WIDE_MAX)?, AttnWork::new(&gpu, WIDE_MAX, m.s.idx_top_k, max)?);
    let which = (0..m.s.n_layer).filter(|il| !m.s.recurrent[*il]);
    let mut layers = which.map(|il| GpuAttention::new(&gpu, &AttnWeights::of(&m, il)?, max)).collect::<Result<Vec<_>, String>>()?;
    let some = |n: usize, by: usize| (0..n).map(|i| (i * by % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<_>>();
    let xs = some(WIDE_MAX * NS_WIDTH, 7919);
    let q = quantize_q8_0(&xs);
    gpu.put(&x.x, &xs)?;
    gpu.put(&x.q, &q.q)?;
    gpu.put(&x.d, &q.d)?;
    let row: Vec<u16> = some(max * NA_HEAD, 104_729).iter().map(|v| f32_to_f16(*v)).collect();
    for l in &layers {
        gpu.put(&l.rows.k, &row)?;
        gpu.put(&l.rows.v, &row)?;
        gpu.put(&l.rows.idx, &row[..max * NA_IDX])?;
    }
    for depth in DEPTHS {
        for t in [1, T_MAX, WIDE_MAX] {
            let mut took = Vec::new();
            for round in 0..=ROUNDS {
                gpu.sync()?;
                if round == 1 {
                    gpu.reset_profile();
                }
                let start = Instant::now();
                for l in &mut layers {
                    l.pretend(depth);
                    l.run(&gpu, &k, &x, t, &w)?;
                }
                gpu.sync()?;
                // the first round is a warm-up
                if round > 0 {
                    took.push(1e6 * start.elapsed().as_secs_f64() / layers.len() as f64);
                }
            }
            took.sort_by(f64::total_cmp);
            println!("attention, {depth:6} tokens before, {t:3} at once: {:8.1} {:8.1} a layer", took[0], took[ROUNDS / 2]);
            gpu.take_profile((ROUNDS * layers.len()) as f64);
        }
    }
    Ok(())
}
