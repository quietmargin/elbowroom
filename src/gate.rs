//! The accuracy gate: the engine's next-token distributions against a reference, over chunks of a text. The reference
//! is llama.cpp's, the file `llama-perplexity --kl-divergence-base` writes, or that of the exact pass in the same form
//! (`write-exact`). The numbers are computed the way `llama-perplexity --kl-divergence` computes them, so they compare
//! with that tool's.
//!
//! File: "_logits_", n_ctx, n_vocab, n_chunk (i32 each), n_chunk * n_ctx tokens (i32), then per chunk one
//! record for each position n_ctx/2 .. n_ctx-2: scale and lowest log-probability (f32 each), then one u16
//! per vocabulary entry (padded to an even count); log p = scale * u16 + lowest.
//! Every chunk starts from an empty context.

use crate::exact::{Exact, Rounding};
use crate::forward::{Forward, GpuForward, HostForward};
use crate::gguf::Gguf;
use crate::model::Model;
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"_logits_";
// when the limits come from two reference files: 1.17 times their KL (0.0384 on tests/gate-text.txt at Q6, so 0.045),
// and a point of same top tokens. Q5 in place of Q6 is well outside
const KL_ROOM: f64 = 1.17;
const TOP_ROOM: f64 = 1.0;
// when they come from the exact result and the same pass with our rounding. That pass is further from the exact result
// than llama.cpp is, so less room gives about the same limits as llama.cpp's distance with the room above
const KL_ROOM_ROUNDED: f64 = 1.09;
const TOP_ROOM_ROUNDED: f64 = 0.7;
/// The chunk length of the gate's reference files.
const EXACT_CTX: i32 = 4096;

fn record_len(n_vocab: usize) -> usize {
    2 * n_vocab.div_ceil(2) + 4
}

/// One position's distribution in the file's form.
fn encode(logits: &[f32], out: &mut Vec<u16>) {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let min = logits.iter().fold(f32::INFINITY, |m, v| m.min(*v)).max(max - 16.0);
    let sum: f64 = logits.iter().map(|v| (v - max).exp() as f64).sum();
    let lowest = min - max - sum.ln() as f32;
    let scale = (max - min) / 65535.0;
    out.clear();
    for v in [scale, lowest] {
        out.extend(v.to_le_bytes().as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]])));
    }
    let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
    out.extend(logits.iter().map(|v| if *v > min { (inv * (v - min)).round_ties_even() as u16 } else { 0 }));
    out.resize(record_len(logits.len()), 0);
}

/// KL(reference || engine) in nats, whether both have the same top token, and both negative log-likelihoods
/// of the token that came next.
fn compare(logits: &[f32], rec: &[u16], next: usize) -> (f64, bool, f64, f64) {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let sum: f64 = logits.iter().map(|v| (v - max).exp() as f64).sum();
    compare_with(logits, max + sum.ln() as f32, rec, next)
}

/// As `compare`, with the log of the sum of the exponentials given: 0 for log-probabilities out of a file. Those must
/// not be summed again, as the file lifts all unlikely tokens to one lowest value and the many of them add up.
fn compare_with(logits: &[f32], norm: f32, rec: &[u16], next: usize) -> (f64, bool, f64, f64) {
    let f = |i: usize| f32::from_le_bytes([rec[i].to_le_bytes(), rec[i + 1].to_le_bytes()].concat().try_into().unwrap());
    let (scale, lowest) = (f(0), f(2));
    let base = &rec[4..4 + logits.len()];
    let (mut max, mut imax) = (logits[0], 0);
    for (i, v) in logits.iter().enumerate() {
        if *v > max {
            (max, imax) = (*v, i);
        }
    }
    let (mut kl, mut base_max, mut ibase) = (0f64, f32::NEG_INFINITY, 0);
    for (i, (b, v)) in base.iter().zip(logits).enumerate() {
        let lp = scale * *b as f32 + lowest;
        if lp > base_max {
            (base_max, ibase) = (lp, i);
        }
        // llama-perplexity leaves out what the reference gives less than e^-16
        if lp > -16.0 {
            kl += (lp.exp() * (lp - v + norm)) as f64;
        }
    }
    (kl, imax == ibase, (norm - logits[next]) as f64, -(scale * base[next] as f32 + lowest) as f64)
}

fn read_i32(r: &mut impl Read) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("reference file: {e}"))?;
    Ok(i32::from_le_bytes(b))
}

fn forward<'a>(m: &'a Model<'a>, n_ctx: usize, on_gpu: bool, n_slots: usize) -> Result<Box<dyn Forward + 'a>, String> {
    Ok(if on_gpu { Box::new(GpuForward::new(m, n_ctx, n_slots, false)?) } else { Box::new(HostForward::new(m)?) })
}

/// Token ids separated by anything that is no digit, as `elbowroom tokenize` prints them.
fn read_ids(path: &str) -> Result<Vec<i32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    text.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).map(|t| t.parse().map_err(|_| format!("bad token {t}"))).collect()
}

/// Writes a reference file from the engine itself, for comparing its host and GPU versions.
/// `tokens_path`: token ids separated by white space, as `elbowroom tokenize` prints them.
pub fn write_base(model_path: &str, tokens_path: &str, out_path: &str, n_ctx: usize, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let tokens = read_ids(tokens_path)?;
    let n_chunk = tokens.len() / n_ctx.max(1);
    if n_ctx < 4 || n_chunk == 0 {
        return Err(format!("{} tokens do not fill one chunk of {n_ctx}", tokens.len()));
    }
    let mut out = BufWriter::new(std::fs::File::create(out_path).map_err(|e| format!("{out_path}: {e}"))?);
    let mut put = |b: &[u8]| out.write_all(b).map_err(|e| format!("{out_path}: {e}"));
    put(MAGIC)?;
    for v in [n_ctx as i32, m.hp.n_vocab as i32, n_chunk as i32] {
        put(&v.to_le_bytes())?;
    }
    for t in &tokens[..n_chunk * n_ctx] {
        put(&t.to_le_bytes())?;
    }
    let mut rec = Vec::new();
    for chunk in tokens.chunks_exact(n_ctx).take(n_chunk) {
        let mut fwd = forward(&m, n_ctx, on_gpu, 32)?;
        for (pos, &tok) in chunk[..n_ctx - 1].iter().enumerate() {
            let scored = pos >= n_ctx / 2;
            let step = fwd.step(tok as u32, scored)?;
            if let Some(logits) = step.logits {
                encode(&logits, &mut rec);
                for v in &rec {
                    put(&v.to_le_bytes())?;
                }
            }
        }
    }
    println!("wrote {n_chunk} chunks of {n_ctx} tokens to {out_path}");
    Ok(())
}

/// Writes a reference file from the pass in 64-bit arithmetic, `at_once` chunks side by side. `like` has the tokens: a
/// reference file, or token ids as `elbowroom tokenize` prints them, which are cut into chunks of `EXACT_CTX`.
pub fn write_exact(model_path: &str, like: &str, out_path: &str, rounding: Rounding, at_once: usize, max_chunks: Option<usize>) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let mut start = [0u8; 8];
    let is_base = std::fs::File::open(like).and_then(|mut f| f.read_exact(&mut start)).is_ok() && start == *MAGIC;
    let ([n_ctx, n_vocab, n_chunk], tokens) = if is_base {
        let (_, sizes, tokens) = open_base(like)?;
        (sizes, tokens)
    } else {
        let tokens = read_ids(like)?;
        let n_chunk = tokens.len() as i32 / EXACT_CTX;
        if n_chunk == 0 {
            return Err(format!("{like}: {} tokens do not fill one chunk of {EXACT_CTX}", tokens.len()));
        }
        ([EXACT_CTX, m.hp.n_vocab as i32, n_chunk], tokens)
    };
    if n_ctx < 4 || n_vocab as usize != m.hp.n_vocab || tokens.iter().any(|t| *t < 0 || *t >= n_vocab) {
        return Err(format!("{like} does not fit this model"));
    }
    let (n_ctx, n_chunk) = (n_ctx as usize, max_chunks.map_or(n_chunk as usize, |c| c.clamp(1, n_chunk as usize)));
    let tokens: Vec<u32> = tokens[..n_chunk * n_ctx].iter().map(|t| *t as u32).collect();
    // under another name until it is whole
    let part = format!("{out_path}.part");
    let bad = |e: std::io::Error| format!("{part}: {e}");
    let file = std::fs::File::create(&part).map_err(bad)?;
    let mut head = MAGIC.to_vec();
    for v in [n_ctx as u32, n_vocab as u32, n_chunk as u32].iter().chain(&tokens) {
        head.extend(v.to_le_bytes());
    }
    file.write_all_at(&head, 0).map_err(bad)?;
    let (first, bytes) = (n_ctx / 2, 2 * record_len(m.hp.n_vocab));
    let scored = n_ctx - 1 - first;
    let (next, failed, start) = (AtomicUsize::new(0), Mutex::new(None), Instant::now());
    std::thread::scope(|s| {
        for _ in 0..at_once.clamp(1, n_chunk) {
            s.spawn(|| loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= n_chunk || failed.lock().unwrap().is_some() {
                    break;
                }
                let keep = |pos: usize, logits: &[f64]| {
                    let mut rec = Vec::new();
                    encode(&logits.iter().map(|v| *v as f32).collect::<Vec<_>>(), &mut rec);
                    let rec: Vec<u8> = rec.iter().flat_map(|v| v.to_le_bytes()).collect();
                    if let Err(e) = file.write_all_at(&rec, (head.len() + (c * scored + pos - first) * bytes) as u64) {
                        *failed.lock().unwrap() = Some(bad(e));
                    }
                };
                match Exact::logits(&m, rounding, &tokens[c * n_ctx..(c + 1) * n_ctx - 1], first, keep) {
                    Ok(()) => println!("chunk {} of {n_chunk} done after {:.0} s", c + 1, start.elapsed().as_secs_f64()),
                    Err(e) => *failed.lock().unwrap() = Some(e),
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    file.sync_all().map_err(bad)?;
    std::fs::rename(&part, out_path).map_err(bad)?;
    println!("wrote {n_chunk} chunks of {n_ctx} tokens to {out_path}");
    Ok(())
}

/// The fixed limits are for tests/gate-text.txt at Q6. With `other`, a second reference file made with another batch
/// size, they are taken from the two files, so another text or quant can be used. `rounded`: `base_path` is the exact
/// result and `other` the same pass with `Rounding::Llama`.
pub fn gate(
    model_path: &str,
    base_path: &str,
    other: Option<&str>,
    rounded: bool,
    on_gpu: bool,
    n_slots: usize,
    max_chunks: Option<usize>,
) -> Result<(), String> {
    let (max_kl, min_top) = match other {
        Some(o) => {
            let (kl, top) = base_kl(base_path, o)?;
            if rounded {
                (kl * KL_ROOM_ROUNDED, top - TOP_ROOM_ROUNDED)
            } else {
                (kl * KL_ROOM, top - TOP_ROOM)
            }
        }
        None if rounded => return Err("--rounded needs both files: the exact result and the rounded pass".into()),
        None => (0.045, 94.0),
    };
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(base_path).map_err(|e| format!("{base_path}: {e}"))?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| format!("{base_path}: {e}"))?;
    if &magic != MAGIC {
        return Err(format!("{base_path} is not a file from llama-perplexity --kl-divergence-base"));
    }
    let (n_ctx, n_vocab, n_chunk) = (read_i32(&mut r)?, read_i32(&mut r)?, read_i32(&mut r)?);
    if n_ctx < 4 || n_chunk < 1 || n_vocab as usize != hp.n_vocab {
        return Err(format!("{base_path}: n_ctx {n_ctx}, n_vocab {n_vocab}, {n_chunk} chunks do not fit this model"));
    }
    let (n_ctx, n_chunk) = (n_ctx as usize, n_chunk as usize);
    let mut tokens = Vec::with_capacity(n_ctx * n_chunk);
    for _ in 0..n_ctx * n_chunk {
        let t = read_i32(&mut r)?;
        if t < 0 || t as usize >= hp.n_vocab {
            return Err(format!("{base_path}: token {t} is outside the vocabulary"));
        }
        tokens.push(t as u32);
    }
    let n_run = max_chunks.map_or(n_chunk, |c| c.min(n_chunk));
    let first = n_ctx / 2;
    println!("{n_run} of {n_chunk} chunks of {n_ctx} tokens; positions {first} to {} of each are compared", n_ctx - 2);

    let mut rec_bytes = vec![0u8; 2 * record_len(hp.n_vocab)];
    let mut rec = vec![0u16; record_len(hp.n_vocab)];
    let mut kls: Vec<f64> = Vec::new();
    let (mut same, mut nll, mut nll_base) = (0usize, 0f64, 0f64);
    let start = Instant::now();
    for (c, chunk) in tokens.chunks_exact(n_ctx).take(n_run).enumerate() {
        let mut fwd = forward(&m, n_ctx, on_gpu, n_slots)?;
        let (kl0, same0) = (kls.len(), same);
        for (pos, &tok) in chunk[..n_ctx - 1].iter().enumerate() {
            let scored = pos >= first;
            let step = fwd.step(tok, scored)?;
            if let Some(logits) = step.logits {
                r.read_exact(&mut rec_bytes).map_err(|e| format!("{base_path}: {e}"))?;
                rec.iter_mut().zip(rec_bytes.as_chunks::<2>().0).for_each(|(v, b)| *v = u16::from_le_bytes(*b));
                let (kl, top, a, b) = compare(&logits, &rec, chunk[pos + 1] as usize);
                kls.push(kl);
                same += top as usize;
                nll += a;
                nll_base += b;
            }
            if (pos + 1) % 256 == 0 {
                let done = c * (n_ctx - 1) + pos + 1;
                eprintln!("chunk {} token {}: {:.1} tokens/s", c + 1, pos + 1, done as f64 / start.elapsed().as_secs_f64());
            }
        }
        let n = kls.len() - kl0;
        println!("chunk {}: mean KL {:.4}, same top token {:.1}%", c + 1, kls[kl0..].iter().sum::<f64>() / n as f64, 100.0 * (same - same0) as f64 / n as f64);
    }

    let n = kls.len() as f64;
    let mean = kls.iter().sum::<f64>() / n;
    let var = kls.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let mut sorted = kls.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
    let top = 100.0 * same as f64 / n;
    println!("positions compared: {}", kls.len());
    println!("mean KL(reference || engine): {mean:.4} +- {:.4}", (var / n).sqrt());
    println!("KL median {:.4}, 99% {:.4}, largest {:.4}", pct(0.5), pct(0.99), pct(1.0));
    println!("same top token: {top:.1}%");
    println!("perplexity: engine {:.4}, reference {:.4}", (nll / n).exp(), (nll_base / n).exp());
    let limits = format!("mean KL at most {max_kl:.4} and same top token at least {min_top:.1}%");
    if mean > max_kl || top < min_top {
        return Err(format!("gate NOT passed: it takes {limits}"));
    }
    println!("gate passed: {limits}");
    Ok(())
}

/// Times the GPU forward pass over the first `n` tokens of a token id file, without and with logits.
pub fn bench(model_path: &str, tokens_path: &str, n: usize, n_slots: usize, per_step: usize, pin: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let text = std::fs::read_to_string(tokens_path).map_err(|e| format!("{tokens_path}: {e}"))?;
    let tokens: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).take(n).collect();
    if tokens.len() < 2 {
        return Err("not enough tokens".into());
    }
    let start = Instant::now();
    let mut fwd = GpuForward::new(&m, tokens.len(), n_slots, pin)?;
    println!("load: {:.1} s; {n_slots} expert slots per layer, {per_step} tokens per step", start.elapsed().as_secs_f64());
    // the first half without logits, as in a prompt; the second half with them, as in generation
    let half = tokens.len() / 2;
    for (name, part, logits) in [("without logits", &tokens[..half], false), ("with logits", &tokens[half..], true)] {
        let (start, up0, l0, p0, sp0) = (Instant::now(), fwd.expert_uploads(), fwd.launches(), fwd.expert_pins(), fwd.spent());
        // more than `T_MAX` tokens a step: wide steps, which give no logits
        let per_step = if logits { per_step.min(crate::hip::T_MAX) } else { per_step };
        for chunk in part.chunks(per_step) {
            if per_step > crate::hip::T_MAX {
                fwd.step_wide(chunk)?;
            } else {
                fwd.step_batch(chunk, logits)?;
            }
        }
        // a step that asks for no logits returns before its kernels are done
        fwd.finish()?;
        let s = start.elapsed().as_secs_f64();
        let ups = (fwd.expert_uploads() - up0) as f64 / part.len() as f64;
        let steps = part.len().div_ceil(per_step) as f64;
        let sp = fwd.spent();
        let mut known = 0.0;
        let split: Vec<String> = (0..sp.len())
            .map(|i| {
                known += sp[i].0 - sp0[i].0;
                format!("{} {:.2} ({:.0} calls)", crate::hip::CALLS[i], 1e3 * (sp[i].0 - sp0[i].0) / steps, (sp[i].1 - sp0[i].1) as f64 / steps)
            })
            .collect();
        println!("  ms per step: {}, the host's own work {:.2}", split.join(", "), 1e3 * (s - known) / steps);
        println!(
            "{} tokens {name}: {:.1} tokens/s, {:.2} ms per token, {ups:.1} experts copied ({:.1} first into pinned memory) and {} kernel launches per token",
            part.len(),
            part.len() as f64 / s,
            1e3 * s / part.len() as f64,
            (fwd.expert_pins() - p0) as f64 / part.len() as f64,
            (fwd.launches() - l0) / part.len() as u64
        );
    }
    fwd.print_profile();
    if pin {
        for n in [1, 3, 8, 32] {
            let row: Vec<String> = [4, 16, 64, 256].iter().map(|&b| fwd.fetch_cost(b, n).map(|us| format!("{b} blocks {us:.0}"))).collect::<Result<_, _>>()?;
            println!("fetch of {n} experts at a time, microseconds per expert: {}", row.join(", "));
        }
    }
    println!("a launch of a kernel with almost no work: {:.1} microseconds", fwd.launch_cost(20000)?);
    let (bytes, fetch, put, dev) = fwd.state_copy_cost(20)?;
    println!("the carried state of the recurrent layers and the lookup, {:.1} MiB: {fetch:.1} ms to fetch to the host, {put:.1} ms to write back, {dev:.1} ms to copy on the device", bytes as f64 / (1 << 20) as f64);
    Ok(())
}

/// Reads the first `n` tokens of a token id file three ways and checks that all leave the same bits behind (the
/// state, the drafts and the logits of the tokens after): in one go; in two parts split at `at`; and from a copy
/// kept at `at`, after the pass went on past it twice, once with the right tokens and once with others.
pub fn check_copies(
    model_path: &str,
    tokens_path: &str,
    n: usize,
    at: usize,
    n_slots: usize,
    pin: bool,
    draft: usize,
    vram: Option<usize>,
) -> Result<(), String> {
    const AFTER: usize = 8;
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let text = std::fs::read_to_string(tokens_path).map_err(|e| format!("{tokens_path}: {e}"))?;
    let tokens: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).take(n + AFTER).collect();
    if tokens.len() < n + AFTER || at == 0 || at >= n {
        return Err(format!("the file has fewer than {} tokens, or --at is not inside them", n + AFTER));
    }
    let mut fwd = match vram {
        Some(mib) => GpuForward::new_elastic(&m, tokens.len() + 16, mib.saturating_sub(crate::generate::VRAM_NOT_BUFFERS_MIB) << 20, pin)?,
        None => GpuForward::new(&m, tokens.len() + 16, n_slots, pin)?,
    };
    if draft > 0 {
        fwd.enable_mtp(tokens.len() + 16)?;
    }
    let read = |fwd: &mut GpuForward, part: &[u32]| {
        let per_step = fwd.long();
        part.chunks(per_step).try_for_each(|c| fwd.read(c))
    };
    let after = |fwd: &mut GpuForward| -> Result<Vec<(String, Vec<f32>)>, String> {
        fwd.finish()?;
        let mut left = fwd.state()?;
        if draft > 0 {
            left.push(("drafts".to_string(), fwd.draft(tokens[n], draft)?.iter().map(|t| *t as f32).collect()));
        }
        for (i, &token) in tokens[n..].iter().enumerate() {
            left.push((format!("logits of token {}", n + i), fwd.step_batch(&[token], true)?.0.remove(0)));
        }
        Ok(left)
    };
    let mut runs = Vec::new();
    fwd.reset()?;
    read(&mut fwd, &tokens[..n])?;
    runs.push(("in one go", after(&mut fwd)?));
    fwd.reset()?;
    read(&mut fwd, &tokens[..at])?;
    read(&mut fwd, &tokens[at..n])?;
    runs.push(("in two parts", after(&mut fwd)?));
    fwd.reset()?;
    read(&mut fwd, &tokens[..at])?;
    let start = Instant::now();
    let kept = fwd.keep()?;
    let t_keep = start.elapsed().as_secs_f64();
    read(&mut fwd, &tokens[at..n])?;
    after(&mut fwd)?;
    fwd.restore(&kept)?;
    read(&mut fwd, &tokens[..n - at])?;
    let start = Instant::now();
    fwd.restore(&kept)?;
    let t_restore = start.elapsed().as_secs_f64();
    read(&mut fwd, &tokens[at..n])?;
    runs.push(("from a kept copy", after(&mut fwd)?));
    println!("{n} tokens, a copy at {at}: {:.1} ms to keep, {:.1} ms to restore", 1e3 * t_keep, 1e3 * t_restore);
    let mut failed = 0;
    for (what, run) in &runs[1..] {
        let (mut values, mut bad) = (0usize, 0usize);
        for ((name, a), (_, b)) in runs[0].1.iter().zip(run) {
            let differ = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len());
            values += a.len();
            if differ > 0 {
                bad += 1;
                if bad <= 8 {
                    println!("  {what}, {name}: {differ} of {} values differ", a.len());
                }
            }
        }
        if bad > 0 {
            println!("{what}: {bad} of {} parts differ from the read in one go", run.len());
            failed += 1;
        } else {
            println!("{what}: the same bits as in one go in all {} parts, {values} values", run.len());
        }
    }
    if failed > 0 {
        Err("not the same bits".into())
    } else {
        Ok(())
    }
}

/// Reads the first `n` tokens of a token id file with steps of `T_MAX` tokens and again with wide steps of `wide`
/// tokens, and checks that both leave the same bits behind: the state, the drafts and the logits of the tokens after.
pub fn check_wide(
    model_path: &str,
    tokens_path: &str,
    n: usize,
    wide: usize,
    n_slots: usize,
    pin: bool,
    draft: usize,
    scratch: usize,
    long: usize,
    vram: Option<usize>,
) -> Result<(), String> {
    const AFTER: usize = 8;
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let text = std::fs::read_to_string(tokens_path).map_err(|e| format!("{tokens_path}: {e}"))?;
    let tokens: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).take(n + AFTER).collect();
    if tokens.len() < n + AFTER {
        return Err(format!("the file has fewer than {} tokens", n + AFTER));
    }
    let mut fwd = match vram {
        Some(mib) => GpuForward::new_elastic(&m, tokens.len() + 16, mib.saturating_sub(crate::generate::VRAM_NOT_BUFFERS_MIB) << 20, pin)?,
        None => GpuForward::new(&m, tokens.len() + 16, n_slots, pin)?,
    };
    if draft > 0 {
        fwd.enable_mtp(tokens.len() + 16)?;
    }
    fwd.set_wide(wide, scratch)?;
    fwd.set_long(long.max(wide));
    let mut runs = Vec::new();
    // the second reading: wide steps, or with `long` layer by layer
    for per_step in [crate::hip::T_MAX, long.max(wide)] {
        fwd.reset()?;
        fwd.reset_profile();
        let start = Instant::now();
        for chunk in tokens[..n].chunks(per_step) {
            fwd.read(chunk)?;
        }
        fwd.finish()?;
        let s = start.elapsed().as_secs_f64();
        // with ELBOW_PROFILE: the kernels of this reading alone, per token
        fwd.take_profile(n as f64);
        let mut left = fwd.state()?;
        if draft > 0 {
            left.push(("drafts".to_string(), fwd.draft(tokens[n], draft)?.iter().map(|t| *t as f32).collect()));
        }
        for (i, &token) in tokens[n..].iter().enumerate() {
            left.push((format!("logits of token {}", n + i), fwd.step_batch(&[token], true)?.0.remove(0)));
        }
        println!("{per_step} tokens a step: {n} tokens in {s:.2} s, {:.1} tokens/s", n as f64 / s);
        runs.push(left);
    }
    let (mut values, mut bad) = (0usize, 0usize);
    for ((name, a), (_, b)) in runs[0].iter().zip(&runs[1]) {
        let differ = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len());
        values += a.len();
        if differ > 0 {
            bad += 1;
            println!("  {name}: {differ} of {} values differ", a.len());
        }
    }
    if bad > 0 {
        return Err(format!("{bad} of {} parts differ", runs[0].len()));
    }
    println!("same bits in all {} parts, {values} values", runs[0].len());
    Ok(())
}

/// A reference file, read up to its first record: n_ctx, n_vocab, n_chunk, and the tokens.
fn open_base(p: &str) -> Result<(BufReader<std::fs::File>, [i32; 3], Vec<i32>), String> {
    let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(p).map_err(|e| format!("{p}: {e}"))?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| format!("{p}: {e}"))?;
    if &magic != MAGIC {
        return Err(format!("{p} is not a file from llama-perplexity --kl-divergence-base"));
    }
    let head = [read_i32(&mut r)?, read_i32(&mut r)?, read_i32(&mut r)?];
    if head.iter().any(|v| *v < 1) {
        return Err(format!("{p}: bad header"));
    }
    let tokens = (0..head[0] as usize * head[2] as usize).map(|_| read_i32(&mut r)).collect::<Result<_, _>>()?;
    Ok((r, head, tokens))
}

/// KL and top-token agreement between two reference files of the same text: `base` as the reference,
/// `other` in the place of the engine. Shows how far two runs of llama.cpp itself are apart.
pub fn base_kl(base_path: &str, other_path: &str) -> Result<(f64, f64), String> {
    let (mut a, head, tokens) = open_base(base_path)?;
    let (mut b, head_b, tokens_b) = open_base(other_path)?;
    // one of them may hold fewer chunks
    let n_chunk = head[2].min(head_b[2]) as usize;
    let n_tok = n_chunk * head[0] as usize;
    if head[..2] != head_b[..2] || tokens[..n_tok] != tokens_b[..n_tok] {
        return Err("the two files are not of the same text and settings".into());
    }
    let (n_ctx, n_vocab) = (head[0] as usize, head[1] as usize);
    let len = record_len(n_vocab);
    let (mut bytes, mut rec, mut logits) = (vec![0u8; 2 * len], vec![0u16; len], vec![0f32; n_vocab]);
    let mut read = |r: &mut BufReader<std::fs::File>, rec: &mut [u16]| -> Result<(), String> {
        r.read_exact(&mut bytes).map_err(|e| format!("reference file: {e}"))?;
        rec.iter_mut().zip(bytes.as_chunks::<2>().0).for_each(|(v, b)| *v = u16::from_le_bytes(*b));
        Ok(())
    };
    let (mut kl_sum, mut same, mut n) = (0f64, 0usize, 0usize);
    for c in 0..n_chunk {
        for pos in n_ctx / 2..n_ctx - 1 {
            read(&mut b, &mut rec)?;
            let f = |i: usize| f32::from_le_bytes([rec[i].to_le_bytes(), rec[i + 1].to_le_bytes()].concat().try_into().unwrap());
            let (scale, lowest) = (f(0), f(2));
            logits.iter_mut().zip(&rec[4..]).for_each(|(l, v)| *l = scale * *v as f32 + lowest);
            read(&mut a, &mut rec)?;
            let (kl, top, _, _) = compare_with(&logits, 0.0, &rec, tokens[c * n_ctx + pos + 1] as usize);
            kl_sum += kl;
            same += top as usize;
            n += 1;
        }
    }
    println!("positions compared: {n}");
    let (kl, top) = (kl_sum / n as f64, 100.0 * same as f64 / n as f64);
    println!("mean KL({base_path} || {other_path}): {kl:.4}");
    println!("same top token: {top:.1}%");
    Ok((kl, top))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_equal_records_with_many_unlikely_tokens() {
        let logits: Vec<f32> = (0..200_000).map(|i| if i < 3 { 20.0 - i as f32 } else { -(i as f32 % 7.0) }).collect();
        let mut rec = Vec::new();
        encode(&logits, &mut rec);
        let f = |i: usize| f32::from_le_bytes([rec[i].to_le_bytes(), rec[i + 1].to_le_bytes()].concat().try_into().unwrap());
        let logp: Vec<f32> = rec[4..].iter().map(|v| f(0) * *v as f32 + f(2)).collect();
        assert!(compare_with(&logp, 0.0, &rec, 0).0.abs() < 1e-6);
        assert!(compare(&logp, &rec, 0).0 > 1e-2, "summed again, the lifted tokens count");
    }

    #[test]
    fn a_distribution_against_its_own_record() {
        let logits: Vec<f32> = (0..1001).map(|i| ((i * 37 % 101) as f32) * 0.2 - 5.0).collect();
        let mut rec = Vec::new();
        encode(&logits, &mut rec);
        assert_eq!(rec.len(), record_len(1001));
        let (kl, top, a, b) = compare(&logits, &rec, 7);
        assert!(kl.abs() < 1e-4 && top && (a - b).abs() < 1e-3, "{kl} {a} {b}");
        // a different distribution has a clearly positive KL and another top token
        let other: Vec<f32> = logits.iter().rev().copied().collect();
        let (kl, top, _, _) = compare(&other, &rec, 7);
        assert!(kl > 0.1 && !top);
    }
}
