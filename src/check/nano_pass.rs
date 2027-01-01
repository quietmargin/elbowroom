//! Mistral 5 Nano's whole pass on the card: against the pass in 64-bit arithmetic, and against itself with other steps.

use super::argmax;
use super::parts::quantile;
use crate::forward::{Forward, OnCard};
use crate::gguf::Gguf;
use crate::hip::T_MAX;
use crate::math64::Rounding;
use crate::models::Room;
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

/// The token ids of a file, whatever stands between them.
pub(super) fn read_ids(path: &str) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    text.split(|c: char| !c.is_ascii_digit()).filter(|w| !w.is_empty()).map(|w| w.parse().map_err(|_| format!("{path}: bad token id {w}"))).collect()
}

pub(super) fn same(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().flatten().map(|x| x.to_bits()).eq(b.iter().flatten().map(|x| x.to_bits()))
}

/// One number for all bits, to compare runs of the program.
pub(super) fn digest(a: &[Vec<f32>]) -> u64 {
    a.iter().flatten().fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x0100_0000_01b3))
}

/// `nano-pass <model> <token ids> [--slots=N | --vram=MiB] [--n=N] [--ram=MiB] [--ram-reserve=MiB] [--no-exact]`: the logits of a text,
/// then `n` tokens the model goes on with. `ram`: see `NanoForward::new`. Without `against_exact` only the card against
/// itself, for a text that is too long for the pass in 64-bit arithmetic.
pub fn check_nano_pass(model: &str, ids: &str, room: Room, n: usize, ram: Option<(usize, usize)>, against_exact: bool) -> Result<(), String> {
    /// Of the median token. Two passes that round the same way differ only where a value lies next to a step.
    const MAX_KL: f64 = 0.02;
    let g = Gguf::open(Path::new(model))?;
    let m = Nano::new(&g)?;
    let tokens = read_ids(ids)?;
    let start = Instant::now();
    let mut exact = Vec::new();
    for rounding in [Rounding::Engine, Rounding::None].into_iter().filter(|_| against_exact) {
        let layers = m.trace(rounding, &tokens, m.s.n_layer)?;
        let last = layers.last().ok_or("no layers")?;
        exact.push(m.head(rounding, &last.iter().map(|(v, _)| v.as_slice()).collect::<Vec<_>>())?.into_iter().map(|h| h.1).collect::<Vec<_>>());
    }
    if against_exact {
        println!("{} tokens, the exact pass twice: {:.1} s", tokens.len(), start.elapsed().as_secs_f64());
    }

    let start = Instant::now();
    let n_ctx = 4096.max(tokens.len() + n + T_MAX);
    let mut fwd = match room {
        Room::Slots(slots) => NanoForward::new(&m, None, n_ctx, slots, ram)?,
        // the context may grow past its first size
        Room::Bytes(budget) => NanoForward::new_elastic(&m, None, 2 * n_ctx, budget, ram)?,
    };
    println!("on the card in {:.1} s: {} MiB, {} slots a layer", start.elapsed().as_secs_f64(), crate::hip::allocated() >> 20, fwd.memory().slots());
    let in_ram = |fwd: &NanoForward| fwd.ram().map_or((0, 0), |r| (r.bytes(), r.from_file));
    if let Some(r) = fwd.ram() {
        println!("{} MiB of experts in page-locked RAM, in blocks of {}", r.bytes() >> 20, r.block() >> 20);
    }
    let start = Instant::now();
    let ones = tokens.iter().map(|t| fwd.step(*t, true).map(|s| s.logits.unwrap_or_default())).collect::<Result<Vec<_>, _>>()?;
    println!("{} slots a layer", fwd.memory().slots());
    println!("one by one: {:.1} ms a token, {} experts copied", 1e3 * start.elapsed().as_secs_f64() / tokens.len() as f64, fwd.uploads());
    println!("logits {:016x}; {} experts read from the file", digest(&ones), in_ram(&fwd).1);

    let mut failed = Vec::new();
    let wide = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<_>>();
    let compare = |name: &str, a: &[Vec<f64>], b: &[Vec<f64>]| {
        let far: Vec<f64> = a.iter().zip(b).map(|(a, b)| kl(a, b)).collect();
        let top = |v: &[f64]| argmax(&v.iter().map(|x| *x as f32).collect::<Vec<_>>());
        let alike = a.iter().zip(b).filter(|(a, b)| top(a) == top(b)).count();
        println!("{name:44} KL median {:.1e}, worst {:.1e}; same top token {alike} of {}", quantile(&far, 0.5), quantile(&far, 1.0), a.len());
        quantile(&far, 0.5)
    };
    if let [engine, none] = &exact[..] {
        let card: Vec<Vec<f64>> = ones.iter().map(|v| wide(v)).collect();
        let far = compare("the card against the exact pass, rounding alike", engine, &card);
        compare("the card against no rounding", none, &card);
        compare("the exact pass rounding, against no rounding", none, engine);
        if far.is_nan() || far > MAX_KL {
            failed.push(format!("KL {far:.1e} of the median token, limit {MAX_KL}"));
        }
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

    // a part read at once, in a few ways, then the rest in steps
    if ram.is_some() {
        let half = tokens.len() / 2;
        for (read, first) in [(half, 0), (half, half / 3), (tokens.len() - 1, 1)] {
            fwd.reset()?;
            let mut after = Vec::new();
            for c in tokens[..first].chunks(T_MAX) {
                fwd.step_batch(c, false)?;
            }
            let (start, from) = (Instant::now(), in_ram(&fwd).1);
            tokens[first..read].chunks(fwd.long()).try_for_each(|c| fwd.read(c))?;
            fwd.gpu().sync()?;
            let s = start.elapsed().as_secs_f64();
            println!(
                "read {} tokens in {:.0} ms, {:.0} a second; {} experts from the file",
                read - first,
                1e3 * s,
                (read - first) as f64 / s,
                in_ram(&fwd).1 - from
            );
            println!("  {} MiB of buffers, at most {}", crate::hip::allocated() >> 20, crate::hip::take_peak() >> 20);
            let kept = fwd.keep()?;
            for c in tokens[read..].chunks(T_MAX) {
                after.extend(fwd.step_batch(c, true)?);
            }
            if !same(&after, &ones[read..]) {
                failed.push(format!("{} tokens read at once after {first}: other bits", read - first));
            }
            // back to where the read ended, and once more
            fwd.restore(&kept)?;
            let again = fwd.step_batch(&tokens[read..tokens.len().min(read + T_MAX)], true)?;
            if fwd.len() != read + again.len() || !same(&again, &ones[read..read + again.len()]) {
                failed.push("after a kept copy: other bits".into());
            }
        }
        // the whole text again, so that what follows goes on from it
        fwd.reset()?;
        for c in tokens.chunks(T_MAX) {
            fwd.step_batch(c, false)?;
        }
    }

    // goes on greedily; the clock starts when the bank has seen some of the text
    let mut next = argmax(ones.last().ok_or("no tokens")?) as u32;
    let (mut said, mut took) = (Vec::new(), Vec::new());
    let (before, (_, read)) = (fwd.uploads(), in_ram(&fwd));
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
        // a pause of the whole machine shows here and not in the median
        let slow: Vec<String> = took.iter().enumerate().filter(|t| *t.1 > 3.0 * quantile(&took, 0.5)).map(|(i, t)| format!("{i}: {t:.0} ms")).collect();
        println!("tokens over three times the median: {}", if slow.is_empty() { "none".into() } else { slow.join(", ") });
        if ram.is_some() {
            let (bytes, file) = in_ram(&fwd);
            println!("{:.2} experts read from the file a token; {} MiB in page-locked RAM at the end", (file - read) as f64 / n as f64, bytes >> 20);
        }
        match Tokenizer::from_gguf(&g) {
            Ok(tok) => println!("text: {:?}", String::from_utf8_lossy(&said.iter().flat_map(|t| tok.piece(*t)).collect::<Vec<_>>())),
            Err(e) => println!("tokens {said:?} (no tokenizer: {e})"),
        }
        fwd.gpu().take_profile(n as f64);
    }
    // the RAM jumps before every step, from one block to a few, so experts move, go and come back all the time
    if let Some(block) = fwd.ram().map(|r| r.block()) {
        const MOST: usize = 12;
        fwd.reset()?;
        let (mut jumping, mut x, read) = (Vec::new(), 1u32, in_ram(&fwd).1);
        for c in tokens[..tokens.len().min(256)].chunks(T_MAX) {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            fwd.resize_ram((1 + (x >> 16) as usize % MOST) * block)?;
            jumping.extend(fwd.step_batch(c, true)?);
        }
        println!("{} tokens while the RAM jumps: {} experts read from the file", jumping.len(), in_ram(&fwd).1 - read);
        if !same(&jumping, &ones[..jumping.len()]) {
            failed.push("the RAM jumps: other bits".into());
        }
    }
    if failed.is_empty() {
        println!("nano-pass ok");
        return Ok(());
    }
    Err(format!("nano-pass FAILED\n  {}", failed.join("\n  ")))
}
