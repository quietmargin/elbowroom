//! Every part of every layer alone, card against the pass in 64-bit arithmetic: the card gets exactly the input the
//! exact pass had, so what the layers before did to it hides nothing. No dump and no llama.cpp needed.

use super::{argmax, COARSE, FINE, PIECES};
use crate::gguf::Gguf;
use crate::hip::Gpu;
use crate::math64::Rounding;
use crate::qwen4::exact::{Exact, LayerIo, LongRead};
use crate::qwen4::gpu_attn::{AttnKernels, AttnWide, GpuAttn};
use crate::qwen4::gpu_engram::{EngramKernels, GpuEngram};
use crate::qwen4::gpu_ffn::{FfnKernels, GpuFfn};
use crate::qwen4::gpu_gdn::{GdnKernels, GpuGdn};
use crate::qwen4::gpu_hc::GpuHc;
use crate::qwen4::model::Model;
use std::path::Path;

/// The relative RMS distance of `got` from `want`.
pub(super) fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let err: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    let r = (err / norm.max(1e-60)).sqrt();
    PIECES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    COARSE.fetch_add((r > FINE) as u32, std::sync::atomic::Ordering::Relaxed);
    r
}

/// Limits, from correct builds on the Q6, Q5 and Q4 files (docs/FINDINGS.md, "What the checks can see"). Most tokens agree
/// to float rounding, but where a value lies next to an 8-bit step the card may round it to the other side: that token is
/// then off by 1e-4 to 6e-3, and in a delta-net layer those after it a little too. So the median over everything is
/// held tightly, that of one layer less so, and a single token only to what no such step explains.
const MAX_MEDIAN: f64 = 5e-6;
const MAX_LAYER: f64 = 3e-3;
/// for the values before a layer's last product, which have one rounding less behind them
const MAX_LAYER_INNER: f64 = 2e-4;
const MAX_WORST: f64 = 2e-2;
/// the part of the tokens that may choose other experts or cells, which equal scores can cause
const MAX_OTHER: f64 = 0.01;

/// The distances of one kind of value: per layer, one per token.
struct Piece {
    name: &'static str,
    layers: Vec<(usize, Vec<f64>)>,
}

/// The value that a part `p` of the sorted `v` stays below.
pub(super) fn quantile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

impl Piece {
    fn new(name: &'static str) -> Piece {
        Piece { name, layers: Vec::new() }
    }

    /// Prints the distances and returns the limits they are over.
    fn report(&self) -> Vec<String> {
        let all: Vec<f64> = self.layers.iter().flat_map(|l| l.1.iter().copied()).collect();
        let (il, high) = self.layers.iter().map(|(il, v)| (*il, quantile(v, 0.5))).max_by(|a, b| a.1.total_cmp(&b.1)).expect("a layer");
        println!(
            "{:34} {:5}   {:.1e}  {:.1e}  {:.1e}  {:.1e}   {high:.1e} (layer {il})",
            self.name,
            all.len(),
            quantile(&all, 0.5),
            quantile(&all, 0.9),
            quantile(&all, 0.99),
            quantile(&all, 1.0)
        );
        let of_layer = if self.name.contains("before") { MAX_LAYER_INNER } else { MAX_LAYER };
        let found = [("median", quantile(&all, 0.5), MAX_MEDIAN), ("median of a layer", high, of_layer), ("worst", quantile(&all, 1.0), MAX_WORST)];
        // not `>`, so that a NaN fails
        found
            .iter()
            .filter(|(_, v, limit)| v.is_nan() || v > limit)
            .map(|(what, v, limit)| format!("{}: {what} {v:.1e}, limit {limit:.0e}", self.name))
            .collect()
    }
}

/// Tokens of the long attention run whose output is compared, and how many are read in all: more than the
/// indexer lets a token read.
const LONG_READS: usize = 32;
const LONG_MORE: usize = 256;

pub fn check_parts(model_path: &str, ids: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let text = std::fs::read_to_string(ids).map_err(|e| format!("{ids}: {e}"))?;
    let tokens: Vec<u32> = text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|w| !w.is_empty())
        .map(|w| w.parse().map_err(|_| format!("{ids}: bad token id {w}")))
        .collect::<Result<_, _>>()?;
    if tokens.len() < 16 || tokens.iter().any(|t| *t as usize >= hp.n_vocab) {
        return Err(format!("{ids}: 16 token ids of the model or more are needed"));
    }

    let start = std::time::Instant::now();
    let io = Exact::trace(&m, Rounding::Engine, &tokens)?;
    let last: Vec<Vec<f32>> = io[hp.n_layer - 1].iter().rev().take(8).map(|t| t.parts[1].sum.clone()).collect();
    let head = Exact::head(&m, Rounding::Engine, &last)?;
    println!("{} tokens through the exact pass, rounded where the engine rounds: {:.0} s", tokens.len(), start.elapsed().as_secs_f64());

    let mut pieces = hyper_connections(&m, &tokens, &io, &last, &head)?;
    let gpu = Gpu::new()?;
    pieces.push(engram(&gpu, &m, &tokens, &io[hp.ple_layer])?);
    let (mut other_choice, mut over) = (0, Vec::new());
    pieces.extend(mixers(&gpu, &m, &io)?);
    pieces.extend(experts(&gpu, &m, &io, &mut other_choice)?);
    pieces.extend(long_attention(&gpu, &m, &io, &mut other_choice, &mut over)?);

    println!("relative RMS distance of the card, each part given the exact input");
    println!("{:34} {:>5}   median   90%      99%      worst     highest median of a layer", "", "count");
    over.extend(pieces.iter().flat_map(Piece::report));
    let choices: usize =
        pieces.iter().filter(|p| ["experts", "long attention"].contains(&p.name)).flat_map(|p| &p.layers).map(|l| l.1.len()).sum::<usize>() + other_choice;
    println!("{other_choice} of {choices} tokens with another choice of experts or cells; {:.0} s", start.elapsed().as_secs_f64());
    if other_choice as f64 > MAX_OTHER * choices as f64 {
        over.push(format!("another choice of experts or cells: {other_choice} of {choices}, limit {MAX_OTHER}"));
    }
    if !over.is_empty() {
        return Err(format!("check-parts FAILED\n  {}", over.join("\n  ")));
    }
    println!("check-parts ok");
    Ok(())
}

/// Embedding, every mix and combine, the output head.
fn hyper_connections(m: &Model, tokens: &[u32], io: &[Vec<LayerIo>], last: &[Vec<f32>], head: &[(Vec<f32>, Vec<f32>)]) -> Result<Vec<Piece>, String> {
    let hp = &m.hp;
    let mut hc = GpuHc::new(m)?;
    let mut embd = Piece::new("embedding");
    let first = &io[0];
    embd.layers.push((0, tokens.iter().zip(first).map(|(t, l)| Ok(rel(&hc.embd(*t)?, &l.parts[0].res))).collect::<Result<_, String>>()?));
    let (mut mixed, mut inject, mut sum) = (Piece::new("mix"), Piece::new("scatter weights"), Piece::new("streams after a part"));
    for (il, layer) in io.iter().enumerate() {
        for (p, name) in ["hc_attn", "hc_ffn"].iter().enumerate() {
            let prefix = format!("blk.{il}.{name}");
            let mut v = [Vec::new(), Vec::new(), Vec::new()];
            for t in layer {
                let want = &t.parts[p];
                let got = hc.mix(&prefix, &want.res)?;
                v[0].push(rel(&got.mixed, &want.mixed));
                v[1].push(rel(&got.inject, &want.inject));
                v[2].push(rel(&hc.combine(&want.res, &want.out, &want.inject)?, &want.sum));
            }
            for (piece, v) in [&mut mixed, &mut inject, &mut sum].into_iter().zip(v) {
                piece.layers.push((il, v));
            }
        }
    }
    let (mut out, mut logits) = (Vec::new(), Vec::new());
    for (res, (want, want_logits)) in last.iter().zip(head) {
        out.push(rel(&hc.mix("output_hc", res)?.mixed, want));
        let got = hc.logits(want)?;
        logits.push(rel(&got, want_logits));
        if argmax(&got) != argmax(want_logits) {
            return Err("check-parts FAILED: another top token from the same input of the output matrix".into());
        }
    }
    // the draft block's mixes, whose weights have another format in some files
    let mut draft = Piece::new("mix of the draft block");
    for name in ["hc_attn", "hc_ffn", "nextn.hc_head"] {
        let prefix = format!("blk.{}.{name}", hp.n_layer);
        let mut v = Vec::new();
        for (res, (mixed, inject)) in last.iter().zip(Exact::mixes(m, Rounding::Engine, &prefix, last)?) {
            let got = hc.mix(&prefix, res)?;
            v.push(rel(&got.mixed, &mixed));
            if !inject.is_empty() {
                v.push(rel(&got.inject, &inject));
            }
        }
        draft.layers.push((hp.n_layer, v));
    }
    let at = |name, v| Piece { name, layers: vec![(hp.n_layer, v)] };
    Ok(vec![embd, mixed, inject, sum, at("mix of the output head", out), draft, at("logits", logits)])
}

fn engram(gpu: &Gpu, m: &Model, tokens: &[u32], io: &[LayerIo]) -> Result<Piece, String> {
    let kernels = EngramKernels::new(gpu)?;
    let mut dev = GpuEngram::new(gpu, m)?;
    let mut v = Vec::new();
    for (t, io) in tokens.iter().zip(io) {
        let (res, add) = io.engram.as_ref().ok_or("the exact pass has no engram")?;
        let got = dev.step(gpu, &kernels, m, *t, res)?;
        v.push(rel(&got.gated.iter().zip(&got.conv_out).map(|(a, b)| a + b).collect::<Vec<_>>(), add));
    }
    Ok(Piece { name: "engram", layers: vec![(m.hp.ple_layer, v)] })
}

/// Delta-net and attention, a token at a time, their state their own.
fn mixers(gpu: &Gpu, m: &Model, io: &[Vec<LayerIo>]) -> Result<Vec<Piece>, String> {
    let hp = &m.hp;
    let (kg, ka) = (GdnKernels::new(gpu, m)?, AttnKernels::new(gpu, m)?);
    let mut pieces =
        [Piece::new("delta-net before its last product"), Piece::new("delta-net"), Piece::new("attention before its last product"), Piece::new("attention")];
    for (il, layer) in io.iter().enumerate() {
        let mut v = [Vec::new(), Vec::new()];
        let mut add = |inner: &[f32], out: &[f32], want: &LayerIo| {
            v[0].push(rel(inner, &want.parts[0].inner));
            v[1].push(rel(out, &want.parts[0].out));
        };
        if hp.recurrent[il] {
            let mut dev = GpuGdn::new(gpu, m, il)?;
            for t in layer {
                let got = dev.step(gpu, &kg, m, &t.parts[0].mixed)?;
                add(&got.gated, &got.out, t);
            }
        } else {
            let mut dev = GpuAttn::new(gpu, m, il, layer.len(), layer.len())?;
            for t in layer {
                let got = dev.step(gpu, &ka, m, &t.parts[0].mixed)?;
                add(&gated(hp.head_dim, &got.pregate, &got.q_full), &got.out, t);
            }
        }
        let first = if hp.recurrent[il] { 0 } else { 2 };
        for (piece, v) in pieces[first..].iter_mut().zip(v) {
            piece.layers.push((il, v));
        }
    }
    Ok(pieces.into())
}

/// The attention's output of each head times its gate, the second half of the head's query row. The card does not hand
/// out its own product, so a fault in that one shows only in the output.
fn gated(d: usize, pregate: &[f32], q_full: &[f32]) -> Vec<f32> {
    pregate.iter().enumerate().map(|(i, a)| a / (1.0 + (-q_full[(i / d) * 2 * d + d + i % d]).exp())).collect()
}

fn experts(gpu: &Gpu, m: &Model, io: &[Vec<LayerIo>], other_choice: &mut usize) -> Result<Vec<Piece>, String> {
    let hp = &m.hp;
    let kernels = FfnKernels::new(gpu, m)?;
    let mut pieces = [Piece::new("experts before their last product"), Piece::new("experts")];
    for (il, layer) in io.iter().enumerate() {
        // room for the experts of every token, so that none is dropped during a layer
        let mut dev = GpuFfn::new(gpu, m, il, (layer.len() * hp.n_expert_used).min(hp.n_expert))?;
        let mut v = [Vec::new(), Vec::new()];
        for t in layer {
            let want = &t.parts[1];
            let got = dev.step(gpu, &kernels, m, &want.mixed)?;
            if got.experts != want.experts {
                *other_choice += 1;
                continue;
            }
            v[0].push(rel(&got.hidden, &want.inner));
            v[1].push(rel(&got.out, &want.out));
        }
        for (piece, v) in pieces.iter_mut().zip(v) {
            piece.layers.push((il, v));
        }
    }
    Ok(pieces.into())
}

/// Attention past the number of cells a token may read, where the indexer chooses: read in one go and a token at a time.
/// The inputs are sums of two inputs of the short text, no two tokens the same. Every other layer has positions as in an image.
fn long_attention(gpu: &Gpu, m: &Model, io: &[Vec<LayerIo>], other_choice: &mut usize, over: &mut Vec<String>) -> Result<Vec<Piece>, String> {
    let hp = &m.hp;
    let n = hp.idx_top_k + LONG_MORE;
    let kernels = AttnKernels::new(gpu, m)?;
    let mut pieces = [Piece::new("long attention before its last"), Piece::new("long attention"), Piece::new("long attention, read in one go")];
    let mut wide = None;
    for (nth, il) in (0..hp.n_layer).filter(|il| !hp.recurrent[*il]).enumerate() {
        let row = |t: usize| &io[il][t].parts[0].mixed;
        let short = io[il].len();
        let mut xs = Vec::with_capacity(n * hp.n_embd);
        for i in 0..n {
            // every pair of rows once before one comes again
            let (a, b) = (i % short, (i / short + i + 1) % short);
            let part = 0.3 + 0.4 * (i as f32 / n as f32);
            xs.extend(row(a).iter().zip(row(b)).map(|(x, y)| x * part + y * (1.0 - part)));
        }
        let image = nth % 2 == 1;
        let at: Vec<[u32; 3]> = (0..n).map(|i| if image { crate::qwen4::host::row_pos(5, 48, i) } else { [i as u32; 3] }).collect();
        let want = Exact::long_attention(m, Rounding::Engine, il, &xs, &at, LONG_READS)?;

        let mut dev = GpuAttn::new(gpu, m, il, n, n)?;
        if image {
            dev.set_pos(Some(gpu.upload(&at.iter().flatten().map(|p| *p as i32).collect::<Vec<_>>())?));
        }
        if wide.is_none() {
            wide = Some(AttnWide::new(gpu, m, n, dev.max_cells(), n / hp.compress[il])?);
        }
        let first = n - LONG_READS;
        let at_once = dev.read(gpu, &kernels, m, &xs, wide.as_ref().expect("made above"))?;
        dev.truncate(first);
        let mut wrong = 0;
        let mut v = [Vec::new(), Vec::new(), Vec::new()];
        for (i, want) in want.iter().enumerate() {
            let t = (first + i) * hp.n_embd..(first + i + 1) * hp.n_embd;
            let got = dev.step(gpu, &kernels, m, &xs[t.clone()])?;
            if got.cells != want.cells {
                *other_choice += 1;
                wrong += !near_tie(want, &got.cells, hp.compress[il]) as usize;
                continue;
            }
            v[0].push(rel(&gated(hp.head_dim, &got.pregate, &got.q_full), &want.inner));
            v[1].push(rel(&got.out, &want.out));
            v[2].push(rel(&at_once[t], &want.out));
        }
        if wrong > 0 {
            over.push(format!("long attention: layer {il}, {wrong} of {LONG_READS} tokens read cells that are not among the best"));
        }
        for (piece, v) in pieces.iter_mut().zip(v) {
            piece.layers.push((il, v));
        }
    }
    Ok(pieces.into())
}

/// Whether `cells` differ from the exact choice only by blocks whose scores are as good as equal to the last one chosen.
fn near_tie(want: &LongRead, cells: &[u32], ratio: usize) -> bool {
    let blocks =
        |cells: &[u32]| -> std::collections::BTreeSet<usize> { cells.iter().map(|c| *c as usize / ratio).filter(|b| *b < want.scores.len()).collect() };
    let (a, b) = (blocks(&want.cells), blocks(cells));
    let least = a.iter().map(|b| want.scores[*b]).fold(f32::INFINITY, f32::min);
    cells.len() == want.cells.len() && a.len() == b.len() && a.symmetric_difference(&b).all(|b| (want.scores[*b] - least).abs() <= 1e-4 * least.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(name: &'static str, layers: Vec<Vec<f64>>) -> Piece {
        Piece { name, layers: layers.into_iter().enumerate().collect() }
    }

    #[test]
    fn a_few_tokens_past_a_rounding_step_pass_and_a_small_fault_everywhere_does_not() {
        let mut flips = vec![2e-7; 62];
        flips[5] = 6e-3;
        assert!(piece("experts", vec![flips.clone(), flips.clone()]).report().is_empty());
        assert_eq!(piece("experts", vec![vec![4e-5; 62]; 2]).report().len(), 1);
        // one bad layer of three, one bad token, one that is no number
        assert_eq!(piece("delta-net before", vec![vec![1e-7; 62], vec![1e-3; 62], vec![1e-7; 62]]).report().len(), 1);
        flips[5] = 0.1;
        assert_eq!(piece("experts", vec![flips.clone()]).report().len(), 1);
        flips[5] = f64::NAN;
        assert!(!piece("experts", vec![flips]).report().is_empty());
        assert!(!piece("experts", vec![vec![1e-7; 62], Vec::new()]).report().is_empty());
    }

    #[test]
    fn only_blocks_as_good_as_the_last_chosen_may_differ() {
        let want = LongRead { scores: vec![3.0, 1.0, 1.00001, 0.5], cells: vec![0, 1, 4, 5, 8], inner: Vec::new(), out: Vec::new() };
        assert!(near_tie(&want, &[0, 1, 2, 3, 8], 2));
        assert!(!near_tie(&want, &[0, 1, 6, 7, 8], 2));
        assert!(!near_tie(&want, &[2, 3, 4, 5, 8], 2));
        assert!(!near_tie(&want, &[0, 1, 4, 5], 2));
    }
}
