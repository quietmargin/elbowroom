//! Mistral 5 Nano's whole pass on the card: against the pass in 64-bit arithmetic, and against itself with other steps.

use super::argmax;
use super::parts::quantile;
use crate::forward::Forward;
use crate::gguf::Gguf;
use crate::hip::T_MAX;
use crate::math64::Rounding;
use crate::nano::forward::NanoForward;
use crate::nano::model::Nano;
use crate::tokenizer::Tokenizer;
use std::path::Path;
use std::time::Instant;

/// KL divergence of `q` from `p`, both as logits.
fn kl(p: &[f64], q: &[f64]) -> f64 {
    let logs = |v: &[f64]| {
        let top = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum = v.iter().map(|x| (x - top).exp()).sum::<f64>().ln();
        v.iter().map(|x| x - top - sum).collect::<Vec<_>>()
    };
    logs(p).iter().zip(logs(q)).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn same(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().flatten().map(|x| x.to_bits()).eq(b.iter().flatten().map(|x| x.to_bits()))
}

/// `nano-pass <model> <token ids> [--slots=N] [--n=N]`: the logits of a text, then `n` tokens the model goes on with.
pub fn check_nano_pass(model: &str, ids: &str, slots: usize, n: usize) -> Result<(), String> {
    /// Of the median token. Two passes that round the same way differ only where a value lies next to a step.
    const MAX_KL: f64 = 0.02;
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let text = std::fs::read_to_string(ids).map_err(|e| format!("{ids}: {e}"))?;
    let tokens = text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|w| !w.is_empty())
        .map(|w| w.parse().map_err(|_| format!("{ids}: bad token id {w}")))
        .collect::<Result<Vec<u32>, String>>()?;
    let start = Instant::now();
    let mut exact = Vec::new();
    for rounding in [Rounding::Engine, Rounding::None] {
        let layers = m.trace(rounding, &tokens, m.s.n_layer)?;
        let last = layers.last().ok_or("no layers")?;
        exact.push(m.head(rounding, &last.iter().map(|(v, _)| v.as_slice()).collect::<Vec<_>>())?.into_iter().map(|h| h.1).collect::<Vec<_>>());
    }
    println!("{} tokens, the exact pass twice: {:.1} s", tokens.len(), start.elapsed().as_secs_f64());

    let start = Instant::now();
    let mut fwd = NanoForward::new(&m, 4096.max(tokens.len() + n + T_MAX), slots)?;
    println!("on the card in {:.1} s: {} MiB, {slots} slots a layer", start.elapsed().as_secs_f64(), crate::hip::allocated() >> 20);
    let start = Instant::now();
    let ones = tokens.iter().map(|t| fwd.step(*t, true).map(|s| s.logits.unwrap_or_default())).collect::<Result<Vec<_>, _>>()?;
    println!("one by one: {:.1} ms a token, {} experts copied", 1e3 * start.elapsed().as_secs_f64() / tokens.len() as f64, fwd.uploads());

    let mut failed = Vec::new();
    let wide = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<_>>();
    let compare = |name: &str, a: &[Vec<f64>], b: &[Vec<f64>]| {
        let far: Vec<f64> = a.iter().zip(b).map(|(a, b)| kl(a, b)).collect();
        let top = |v: &[f64]| argmax(&v.iter().map(|x| *x as f32).collect::<Vec<_>>());
        let alike = a.iter().zip(b).filter(|(a, b)| top(a) == top(b)).count();
        println!("{name:44} KL median {:.1e}, worst {:.1e}; same top token {alike} of {}", quantile(&far, 0.5), quantile(&far, 1.0), a.len());
        quantile(&far, 0.5)
    };
    let card: Vec<Vec<f64>> = ones.iter().map(|v| wide(v)).collect();
    let far = compare("the card against the exact pass, rounding alike", &exact[0], &card);
    compare("the card against no rounding", &exact[1], &card);
    compare("the exact pass rounding, against no rounding", &exact[1], &exact[0]);
    if far.is_nan() || far > MAX_KL {
        failed.push(format!("KL {far:.1e} of the median token, limit {MAX_KL}"));
    }

    fwd.reset()?;
    let mut fours = Vec::new();
    for c in tokens.chunks(T_MAX) {
        fours.extend(fwd.step_batch(c, true)?);
    }
    if !same(&fours, &ones) {
        failed.push("steps of four: other bits than one by one".into());
    }
    // steps with wrong tokens at their ends, which are taken back; 1 to all but one of them
    fwd.reset()?;
    let (mut again, mut at) = (Vec::new(), 0);
    while at < tokens.len() {
        let keep = (1 + at % (T_MAX - 1)).min(tokens.len() - at);
        let mut c = tokens[at..at + keep].to_vec();
        c.resize(T_MAX, tokens[(at * 7) % tokens.len()]);
        again.extend(fwd.step_batch(&c, true)?.into_iter().take(keep));
        fwd.rollback(T_MAX - keep)?;
        at += keep;
    }
    if !same(&again, &ones) || fwd.len() != tokens.len() {
        failed.push("tokens taken back: other bits".into());
    }

    // goes on greedily; the clock starts when the bank has seen some of the text
    let mut next = argmax(ones.last().ok_or("no tokens")?) as u32;
    let (mut said, mut took) = (Vec::new(), Vec::new());
    let before = fwd.uploads();
    for _ in 0..n {
        said.push(next);
        let start = Instant::now();
        next = argmax(&fwd.step(next, true)?.logits.unwrap_or_default()) as u32;
        took.push(1e3 * start.elapsed().as_secs_f64());
    }
    if n > 0 {
        println!(
            "{n} more tokens: median {:.1} ms, mean {:.1} ms, best {:.1} ms; {:.1} experts copied a token",
            quantile(&took, 0.5),
            took.iter().sum::<f64>() / n as f64,
            quantile(&took, 0.0),
            (fwd.uploads() - before) as f64 / n as f64
        );
        match Tokenizer::from_gguf(&g) {
            Ok(tok) => println!("text: {:?}", String::from_utf8_lossy(&said.iter().flat_map(|t| tok.piece(*t)).collect::<Vec<_>>())),
            Err(e) => println!("tokens {said:?} (no tokenizer: {e})"),
        }
        fwd.gpu().take_profile(n as f64);
    }
    if failed.is_empty() {
        println!("nano-pass ok");
        return Ok(());
    }
    Err(format!("nano-pass FAILED\n  {}", failed.join("\n  ")))
}
