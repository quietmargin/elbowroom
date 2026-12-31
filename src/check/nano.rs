//! The parts of Mistral 5 Nano that run on the card, each alone against the pass in 64-bit arithmetic: the card gets
//! exactly the input the exact pass had. The residual streams are here, the recurrent
//! layers, the attention layers and the feed-forward parts in `nano_gdp.rs`, `nano_attention.rs` and `nano_ffn.rs`.

use super::argmax;
use super::nano_attention::check_attention;
use super::nano_ffn::check_ffn;
use super::nano_gdp::check_gdp;
use super::parts::{quantile, rel};
use crate::gguf::Gguf;
use crate::hip::{DevBuf, Gpu, PartIn, NS_STREAMS, NS_WEIGHTS, NS_WIDTH, T_MAX, WIDE_MAX};
use crate::math64::Rounding;
use crate::nano::exact::PartIo;
use crate::nano::gpu_streams::{GpuStreams, Table};
use crate::nano::model::Nano;
use crate::quant::quantize_q8_0;
use std::path::Path;
use std::time::Instant;

/// Limits for the relative RMS distance of one token at one place. The streams only add up f32 values, so nothing
/// but float rounding may show. For the logits, whose input is rounded to 8 bits, the median.
const MAX_STREAMS: f64 = 5e-7;
const MAX_LOGITS: f64 = 5e-6;

/// What one launch leaves: the streams, the input of the next part and that of the experts, each input also in 8 bits.
struct Left {
    streams: Vec<f32>,
    x: Vec<f32>,
    q: (Vec<i8>, Vec<f32>),
    routed: Option<(Vec<f32>, (Vec<i8>, Vec<f32>))>,
}

/// The device memory of a run.
struct Work {
    res: DevBuf<f32>,
    out: DevBuf<f32>,
    x: PartIn,
    routed: PartIn,
}

impl Work {
    fn new(gpu: &Gpu, cap: usize) -> Result<Work, String> {
        Ok(Work { res: gpu.alloc(cap * NS_STREAMS * NS_WIDTH)?, out: gpu.alloc(cap * NS_WIDTH)?, x: PartIn::new(gpu, cap)?, routed: PartIn::new(gpu, cap)? })
    }

    /// The way to part `p` for the tokens of `streams`, `per` of them at a time.
    fn run(&self, gpu: &Gpu, s: &GpuStreams, p: usize, streams: &[f32], out: Option<&[f32]>, per: usize) -> Result<Left, String> {
        let wide = NS_STREAMS * NS_WIDTH;
        let mut left = Left { streams: Vec::new(), x: Vec::new(), q: Default::default(), routed: s.has_routed(p).then(Default::default) };
        for (i, part) in streams.chunks(per * wide).enumerate() {
            let t = part.len() / wide;
            let res = self.res.slice(0, part.len());
            gpu.put(&res, part)?;
            let o = self.out.slice(0, t * NS_WIDTH);
            if let Some(out) = out {
                gpu.put(&o, &out[i * per * NS_WIDTH..][..t * NS_WIDTH])?;
            }
            s.pass(gpu, p, &res, out.map(|_| &o), &self.x, &self.routed)?;
            gpu.sync()?;
            left.streams.extend(gpu.download(&res)?);
            let get = |from: &PartIn, x: &mut Vec<f32>, q: &mut (Vec<i8>, Vec<f32>)| -> Result<(), String> {
                x.extend(gpu.download(&from.x.slice(0, t * NS_WIDTH))?);
                q.0.extend(gpu.download(&from.q.slice(0, t * NS_WIDTH))?);
                q.1.extend(gpu.download(&from.d.slice(0, t * NS_WIDTH / 32))?);
                Ok(())
            };
            get(&self.x, &mut left.x, &mut left.q)?;
            if let Some((x, q)) = &mut left.routed {
                get(&self.routed, x, q)?;
            }
        }
        Ok(left)
    }
}

fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

fn same_q(a: &(Vec<i8>, Vec<f32>), b: &(Vec<i8>, Vec<f32>)) -> bool {
    a.0 == b.0 && bits(&a.1).eq(bits(&b.1))
}

impl Left {
    fn same(&self, other: &Left) -> bool {
        let routed = match (&self.routed, &other.routed) {
            (Some(a), Some(b)) => bits(&a.0).eq(bits(&b.0)) && same_q(&a.1, &b.1),
            (None, None) => true,
            _ => false,
        };
        routed && bits(&self.streams).eq(bits(&other.streams)) && bits(&self.x).eq(bits(&other.x)) && same_q(&self.q, &other.q)
    }

    /// Whether the 8-bit form is what the host makes of the card's own values.
    fn rounds_as_host(&self) -> bool {
        let one = |x: &[f32], q: &(Vec<i8>, Vec<f32>)| {
            let want = quantize_q8_0(x);
            same_q(q, &(want.q, want.d))
        };
        one(&self.x, &self.q) && self.routed.as_ref().is_none_or(|(x, q)| one(x, q))
    }
}

/// What the exact pass says of one place.
struct Want {
    /// the streams before the launch and what it writes to them
    streams: Vec<f32>,
    out: Option<Vec<f32>>,
    /// what it must leave
    sum: Vec<f32>,
    x: Vec<f32>,
    routed: Option<Vec<f32>>,
}

/// The distances of one launch from the exact pass, token by token: streams, input, experts' input.
fn distances(got: &Left, want: &Want) -> [Vec<f64>; 3] {
    let each = |a: &[f32], b: &[f32], n: usize| a.chunks(n).zip(b.chunks(n)).map(|(a, b)| rel(a, b)).collect::<Vec<_>>();
    // before the first part nothing is written
    let streams = if want.out.is_some() { each(&got.streams, &want.sum, NS_STREAMS * NS_WIDTH) } else { Vec::new() };
    let routed = got.routed.as_ref().zip(want.routed.as_ref()).map_or(Vec::new(), |(a, b)| each(&a.0, b, NS_WIDTH));
    [streams, each(&got.x, &want.x, NS_WIDTH), routed]
}

fn flat(io: &[PartIo], f: impl Fn(&PartIo) -> &[f32]) -> Vec<f32> {
    io.iter().flat_map(|t| f(t).iter().copied()).collect()
}

/// `nano-parts <model> <token ids>`
pub fn check_nano_parts(model: &str, ids: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let text = std::fs::read_to_string(ids).map_err(|e| format!("{ids}: {e}"))?;
    let words = text.split(|c: char| !c.is_ascii_digit()).filter(|w| !w.is_empty());
    let tokens = words.map(|w| w.parse().map_err(|_| format!("{ids}: bad token id {w}"))).collect::<Result<Vec<u32>, String>>()?;
    if !(8..=WIDE_MAX).contains(&tokens.len()) || tokens.iter().any(|t| *t as usize >= m.s.n_vocab) {
        return Err(format!("{ids}: 8 to {WIDE_MAX} token ids of the model are needed"));
    }
    let start = Instant::now();
    let io = m.parts(Rounding::Engine, &tokens)?;
    let ends: Vec<Vec<f64>> = io[io.len() - 1].iter().map(|t| t.sum.iter().map(|v| *v as f64).collect()).collect();
    let head = m.head(Rounding::Llama, &ends.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
    println!("{} tokens through the exact pass: {:.0} s", tokens.len(), start.elapsed().as_secs_f64());

    let gpu = Gpu::new()?;
    let s = GpuStreams::new(&gpu, &m)?;
    if s.n_parts() != io.len() {
        return Err(format!("{} parts on the card, {} in the exact pass", s.n_parts(), io.len()));
    }
    let mut failed = Vec::new();

    // the embedding, with the table on the card and in the host's memory
    let table = m.q8("token_embd.weight", NS_WIDTH, m.s.n_vocab)?;
    let first: Vec<f32> = tokens
        .iter()
        .flat_map(|t| {
            let mut row = vec![0f32; NS_WIDTH];
            table.dequant_row(*t as usize, &mut row);
            row.repeat(NS_STREAMS)
        })
        .collect();
    let list = gpu.alloc::<i32>(WIDE_MAX)?;
    let work = Work::new(&gpu, WIDE_MAX)?;
    let embd = |from: &Table, per: usize| -> Result<Vec<f32>, String> {
        let mut all = Vec::new();
        for part in tokens.chunks(per) {
            s.embd(&gpu, from, part, &list, &work.res)?;
            gpu.sync()?;
            all.extend(gpu.download(&work.res.slice(0, part.len() * NS_STREAMS * NS_WIDTH))?);
        }
        Ok(all)
    };
    for (name, from) in [("on the card", Table::on_card(&gpu, &m)?), ("on the host", Table::on_host(&gpu, &m, WIDE_MAX)?)] {
        for per in [1, T_MAX, WIDE_MAX] {
            if !bits(&embd(&from, per)?).eq(bits(&first)) {
                failed.push(format!("the embedding, table {name}, {per} tokens at a time"));
            }
        }
    }

    let wants: Vec<Want> = (0..=io.len())
        .map(|p| {
            let before = |p: usize| if p == 0 { first.clone() } else { flat(&io[p - 1], |t| &t.sum) };
            Want {
                streams: before(p.saturating_sub(1)),
                out: (p > 0).then(|| flat(&io[p - 1], |t| &t.out)),
                sum: before(p),
                x: if p < io.len() { flat(&io[p], |t| &t.x) } else { head.iter().flat_map(|h| h.0.iter().map(|v| *v as f32)).collect() },
                routed: s.has_routed(p).then(|| flat(&io[p + 1], |t| t.routed.as_deref().unwrap_or(&[]))),
            }
        })
        .collect();
    let all_places = |s: &GpuStreams| -> Result<Vec<[Vec<f64>; 3]>, String> {
        wants.iter().enumerate().map(|(p, w)| Ok(distances(&work.run(&gpu, s, p, &w.streams, w.out.as_deref(), WIDE_MAX)?, w))).collect()
    };
    let (mut other_bits, mut other_rounding) = (Vec::new(), Vec::new());
    for (p, w) in wants.iter().enumerate() {
        let whole = work.run(&gpu, &s, p, &w.streams, w.out.as_deref(), tokens.len())?;
        if !whole.rounds_as_host() {
            other_rounding.push(p);
        }
        // in ones and fours, and among as many tokens as a wide step takes
        let more = |v: &[f32]| v.iter().copied().cycle().take(v.len() / tokens.len() * WIDE_MAX).collect::<Vec<f32>>();
        let wide = work.run(&gpu, &s, p, &more(&w.streams), w.out.as_deref().map(more).as_deref(), WIDE_MAX)?;
        let cut = |v: &[f32], n: usize| v[..n].to_vec();
        let cut_q = |q: &(Vec<i8>, Vec<f32>)| (q.0[..whole.q.0.len()].to_vec(), cut(&q.1, whole.q.1.len()));
        let wide = Left {
            streams: cut(&wide.streams, whole.streams.len()),
            x: cut(&wide.x, whole.x.len()),
            q: cut_q(&wide.q),
            routed: wide.routed.as_ref().map(|(x, q)| (cut(x, whole.x.len()), cut_q(q))),
        };
        let ones = work.run(&gpu, &s, p, &w.streams, w.out.as_deref(), 1)?;
        let fours = work.run(&gpu, &s, p, &w.streams, w.out.as_deref(), T_MAX)?;
        if ![&ones, &fours, &wide].into_iter().all(|o| o.same(&whole)) {
            other_bits.push(p);
        }
    }
    if !other_bits.is_empty() {
        failed.push(format!("other bits with another number of tokens at a time, on the way to parts {other_bits:?}"));
    }
    if !other_rounding.is_empty() {
        failed.push(format!("the 8-bit form is not the host's, on the way to parts {other_rounding:?}"));
    }

    println!("relative RMS distance of the card, each part given the exact input: {} places, {} parts", wants.len(), s.n_parts());
    println!("{:28} {:>6}   median   worst", "", "count");
    let right = all_places(&s)?;
    for (k, name) in ["streams after a part", "input of a part", "input of the experts"].into_iter().enumerate() {
        let v: Vec<f64> = right.iter().flat_map(|d| d[k].iter().copied()).collect();
        let worst = quantile(&v, 1.0);
        println!("{name:28} {:6}   {:.1e}  {worst:.1e}", v.len(), quantile(&v, 0.5));
        if worst.is_nan() || worst > MAX_STREAMS {
            failed.push(format!("{name}: worst {worst:.1e}, limit {MAX_STREAMS:.0e}"));
        }
    }
    let mut far = Vec::new();
    let y = gpu.alloc::<f32>(m.s.n_vocab)?;
    for (t, (x, want)) in head.iter().enumerate() {
        let x: Vec<f32> = x.iter().map(|v| *v as f32).collect();
        let q = quantize_q8_0(&x);
        gpu.put(&work.x.q.slice(0, q.q.len()), &q.q)?;
        gpu.put(&work.x.d.slice(0, q.d.len()), &q.d)?;
        s.logits(&gpu, &work.x, 1, &y)?;
        gpu.sync()?;
        let (got, want) = (gpu.download(&y)?, want.iter().map(|v| *v as f32).collect::<Vec<_>>());
        far.push(rel(&got, &want));
        if argmax(&got) != argmax(&want) {
            failed.push(format!("another top token after token {t}, from the same input of the output matrix"));
        }
    }
    println!("{:28} {:6}   {:.1e}  {:.1e}", "logits", far.len(), quantile(&far, 0.5), quantile(&far, 1.0));
    if quantile(&far, 0.5).is_nan() || quantile(&far, 0.5) > MAX_LOGITS {
        failed.push(format!("logits: median {:.1e}, limit {MAX_LOGITS:.0e}", quantile(&far, 0.5)));
    }

    // the check of the check: each of these faults must be over the limit somewhere
    type Change = fn(usize, &mut [f32; NS_WEIGHTS]);
    let eps = m.s.rms_eps as f32;
    let faults: [(&str, f32, Change); 6] = [
        ("two streams' weights swapped", eps, |_, w| w.swap(6, 7)),
        ("the experts' weights swapped", eps, |_, w| w.swap(9, 10)),
        ("keep and share swapped", eps, |_, w| w.swap(0, 3)),
        ("1e-6 for 1e-5 in the norm", 0.1 * eps, |_, _| ()),
        ("one stream's share 0.1% off", eps, |_, w| w[3] *= 1.001),
        ("one stream's weight 0.1% off", eps, |_, w| w[6] *= 1.001),
    ];
    println!("faults put in on purpose, and at how many places they show:");
    let over = |d: &[Vec<f64>; 3]| d.iter().flatten().any(|v| v.is_nan() || *v > MAX_STREAMS);
    let mut report = |name: &str, seen: usize, of: usize, worst: f64| {
        println!("  {name:32} {seen:3} of {of}, at most {worst:.1e}");
        if seen == 0 {
            failed.push(format!("a fault does not show: {name}"));
        }
    };
    for (name, eps, change) in faults {
        let found = all_places(&GpuStreams::with(&gpu, &m, eps, &change)?)?;
        let worst = found.iter().flatten().flatten().fold(0f64, |a, b| a.max(*b));
        report(name, found.iter().filter(|d| over(d)).count(), found.len(), worst);
    }
    // the experts' input taken after the mixer, as the exact pass would compute it
    let (mut late, mut n, mut p) = (Vec::new(), 0, 0);
    for il in 0..m.s.n_layer {
        if m.s.ff_exp[il] > 0 {
            n += 1;
            let read = m.read(&format!("blk.{il}.hc_moe_read"), &format!("blk.{il}.ffn_pre_exp_norm"))?;
            late.push(
                io[p]
                    .iter()
                    .zip(&io[p + 1])
                    .map(|(mixer, ffn)| {
                        let x = read.of(&m.s, &mixer.sum.iter().map(|v| *v as f64).collect::<Vec<_>>());
                        rel(&x.iter().map(|v| *v as f32).collect::<Vec<_>>(), ffn.routed.as_deref().unwrap_or(&[]))
                    })
                    .fold(0f64, f64::max),
            );
        }
        p += if m.s.ff[il].max(m.s.ff_exp[il]) > 0 { 2 } else { 1 };
    }
    report("experts' input after the mixer", late.iter().filter(|v| **v > MAX_STREAMS).count(), n, late.iter().fold(0f64, |a, b| a.max(*b)));
    check_gdp(&gpu, &m, &io, &mut failed)?;
    check_attention(&gpu, &m, &io, &mut failed)?;
    check_ffn(&gpu, &m, &io, &mut failed)?;
    println!("{:.0} s", start.elapsed().as_secs_f64());

    if !failed.is_empty() {
        return Err(format!("nano-parts FAILED\n  {}", failed.join("\n  ")));
    }
    println!("nano-parts ok");
    Ok(())
}

/// `bench-nano-streams <model>`: a launch of the streams' kernel, and the embedding with the table on the card and in
/// the host's memory, in microseconds: each the best and the median of several rounds.
pub fn bench_nano_streams(model: &str) -> Result<(), String> {
    const ROUNDS: usize = 15;
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let gpu = Gpu::new()?;
    let s = GpuStreams::new(&gpu, &m)?;
    let work = Work::new(&gpu, WIDE_MAX)?;
    gpu.put(&work.res, &(0..work.res.len()).map(|i| (i * 7919 % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<_>>())?;
    gpu.put(&work.out, &(0..work.out.len()).map(|i| (i * 104_729 % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<_>>())?;
    let time = |n: usize, f: &mut dyn FnMut(usize) -> Result<(), String>| -> Result<[f64; 2], String> {
        let mut took = Vec::new();
        for _ in 0..ROUNDS {
            gpu.sync()?;
            let start = Instant::now();
            (0..n).try_for_each(&mut *f)?;
            gpu.sync()?;
            took.push(1e6 * start.elapsed().as_secs_f64() / n as f64);
        }
        took.sort_by(f64::total_cmp);
        Ok([took[0], took[ROUNDS / 2]])
    };
    // one round of all places after the first, one after the other, as in a step
    for t in [1, T_MAX, 64, WIDE_MAX] {
        let (res, out) = (work.res.slice(0, t * NS_STREAMS * NS_WIDTH), work.out.slice(0, t * NS_WIDTH));
        let [best, median] = time(4 * s.n_parts(), &mut |i| s.pass(&gpu, i % s.n_parts() + 1, &res, Some(&out), &work.x, &work.routed))?;
        println!("streams, {t:3} tokens: {best:6.2} {median:6.2} a launch, {:.3} ms a step", 1e-3 * median * s.n_parts() as f64);
    }
    let list = gpu.alloc::<i32>(WIDE_MAX)?;
    let tables = [("card", Table::on_card(&gpu, &m)?), ("host", Table::on_host(&gpu, &m, WIDE_MAX)?)];
    // other tokens each time, as a text has them; the first pass over them reads the file
    let ids: Vec<u32> = (0..64 * WIDE_MAX as u64).map(|i| (i * 2_654_435_761 % 131_071) as u32).collect();
    for warm in &tables {
        ids.chunks(WIDE_MAX).try_for_each(|c| s.embd(&gpu, &warm.1, c, &list, &work.res))?;
    }
    for t in [1, T_MAX, WIDE_MAX] {
        for (name, table) in &tables {
            let [best, median] = time(64, &mut |i| s.embd(&gpu, table, &ids[i * t..(i + 1) * t], &list, &work.res))?;
            println!("embedding, {t:3} tokens, table on the {name}: {best:6.1} {median:6.1}");
        }
    }
    Ok(())
}
