//! The engine against itself: the same prompt read again, and the image encoder fetched on demand.

use super::argmax;
use crate::forward::{Forward, OnCard};
use crate::gguf::Gguf;
use crate::hip::Gpu;
use crate::qwen4::forward::GpuForward;
use crate::qwen4::model::Model;
use std::path::Path;

/// What one run of `check_ondemand` leaves to compare.
struct Session {
    /// every image's rows, and every reply token with its logits, as bits
    bits: Vec<u32>,
    text: String,
    /// seconds: the encoder (room, load, encode, give back), the images through the trunk, the reply's first
    /// 16 tokens, its other tokens
    secs: [f64; 7],
    /// experts copied to the card: while the images went through the trunk, in the reply
    copied: [usize; 2],
    /// slots a layer before the images, while the encoder was on the card, after
    slots: [usize; 3],
    /// bytes of device buffers before the images, at most while the encoder was there, after
    mem: [usize; 3],
}

/// A turn of text, then a turn with `images`, in one session. `hold`: the encoder is on the card from the
/// start and stays; else it is there only while the images are encoded.
fn ondemand_session(
    m: &Model,
    tok: &crate::tokenizer::Tokenizer,
    file: &Gguf,
    first: &[u32],
    images: &[(Vec<f32>, usize, usize)],
    budget: usize,
    pin: bool,
    hold: bool,
    n: usize,
) -> Result<Session, String> {
    use crate::qwen4::{gpu_vision::GpuVision, vision::Vision};
    let vis = Vision::for_card(file)?;
    let work = images.iter().map(|(_, w, h)| GpuVision::work_bytes(&vis, *w, *h)).max().unwrap_or(0);
    let mut f = GpuForward::new_elastic(m, 16384, budget + if hold { GpuVision::weight_bytes(file, &vis)? + work } else { 0 }, pin)?;
    let held = if hold { Some(GpuVision::new(f.gpu(), file, &vis)?) } else { None };
    let mut s = Session { bits: Vec::new(), text: String::new(), secs: [0.0; 7], copied: [0; 2], slots: [0; 3], mem: [0; 3] };
    let special = |t: &str| tok.tokenize(t.as_bytes(), false, true);

    // the first turn: text only, so the bank is full of the experts a session uses
    f.read(&first[..first.len() - 1])?;
    let mut next = argmax(&f.step(first[first.len() - 1], true)?.logits.ok_or("no logits")?) as u32;
    let reply = |f: &mut GpuForward, next: &mut u32, s: &mut Session, count: usize| -> Result<Vec<f64>, String> {
        let mut at = Vec::with_capacity(count);
        for _ in 0..count {
            let start = std::time::Instant::now();
            let logits = f.step(*next, true)?.logits.ok_or("no logits")?;
            f.gpu().sync()?;
            at.push(start.elapsed().as_secs_f64());
            s.bits.push(*next);
            s.bits.extend(logits.iter().map(|v| v.to_bits()));
            s.text.push_str(&String::from_utf8_lossy(&tok.piece(*next)));
            *next = argmax(&logits) as u32;
        }
        Ok(at)
    };
    reply(&mut f, &mut next, &mut s, n)?;
    s.text.push_str("\n---\n");

    // the second turn: the images, then a question
    f.read(&special("<|im_end|>\n<|im_start|>user\n"))?;
    f.gpu().sync()?;
    (s.slots[0], s.mem[0]) = (f.memory().slots(), crate::hip::allocated());
    crate::hip::take_peak();
    let encode = |gpu: &Gpu, gv: &GpuVision, look: &mut dyn FnMut() -> Result<(), String>| {
        images.iter().map(|(px, w, h)| gv.encode(gpu, &vis, px, *w, *h, look, None)).collect::<Result<Vec<_>, String>>()
    };
    let start = std::time::Instant::now();
    let rows = match &held {
        Some(gv) => {
            let r = encode(f.gpu(), gv, &mut || Ok(()))?;
            s.secs[2] = start.elapsed().as_secs_f64();
            s.slots[1] = f.memory().slots();
            r
        }
        None => {
            let (r, secs) = f.with_vision(file, &vis, work, encode)?;
            s.secs[..4].copy_from_slice(&secs);
            r
        }
    };
    s.mem[1] = crate::hip::take_peak();
    (s.slots[2], s.mem[2]) = (f.memory().slots(), crate::hip::allocated());
    let copied = f.memory().banks.uploads();
    let start = std::time::Instant::now();
    for (r, (_, w, h)) in rows.iter().zip(images) {
        s.bits.extend(r.iter().map(|v| v.to_bits()));
        f.read(&special("<|vision_start|>"))?;
        f.read_image(r, w / (2 * vis.patch), h / (2 * vis.patch))?;
        f.read(&special("<|vision_end|>"))?;
    }
    let ask = special("What is in the picture? Answer in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    f.read(&ask[..ask.len() - 1])?;
    next = argmax(&f.step(ask[ask.len() - 1], true)?.logits.ok_or("no logits")?) as u32;
    f.gpu().sync()?;
    s.secs[4] = start.elapsed().as_secs_f64();
    s.copied[0] = f.memory().banks.uploads() - copied;
    let at = reply(&mut f, &mut next, &mut s, n)?;
    s.secs[5] = at.iter().take(16).sum();
    s.secs[6] = at.iter().skip(16).sum();
    s.copied[1] = f.memory().banks.uploads() - copied - s.copied[0];
    Ok(s)
}

/// The same prompt read from the start `reps` times as the server reads it: the images encoded with the encoder
/// loaded for that, then text, an image, text and so on through the trunk. Every reading must leave the bits
/// of the first: the images' rows, and the state after the prompt. Says which part differs, for each reading.
pub fn check_repeat(
    model_path: &str,
    mmproj: &str,
    tokens_path: &str,
    images: &[String],
    vram: usize,
    pin: bool,
    n: usize,
    reps: usize,
    draft: usize,
    draft_vocab: usize,
    n_reply: usize,
    n_ctx: usize,
) -> Result<(), String> {
    use crate::image;
    use crate::qwen4::{gpu_vision::GpuVision, vision::Vision};
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let text = std::fs::read_to_string(tokens_path).map_err(|e| format!("{tokens_path}: {e}"))?;
    let tokens: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).take(n).collect();
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = Vision::for_card(&file)?;
    let mut sized = Vec::new();
    for path in images {
        let img = image::decode(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?;
        let (w, h) = prep.target_size(img.w, img.h);
        sized.push((prep.normalize(&image::resize(&img, w, h)), w, h));
    }
    let rows_all: usize = sized.iter().map(|(_, w, h)| prep.tokens(*w, *h)).sum();
    let budget = vram.saturating_sub(crate::generate::VRAM_NOT_BUFFERS_MIB) << 20;
    let mut fwd = GpuForward::new_elastic(&m, n_ctx.max(tokens.len() + rows_all + n_reply + 64), budget, pin)?;
    if draft > 0 {
        fwd.enable_mtp(n_ctx.max(tokens.len() + rows_all + n_reply + 64))?;
        fwd.set_draft_vocab(draft_vocab)?;
    }
    let per = tokens.len() / (sized.len() + 1);
    let mut first: Option<(Vec<Vec<f32>>, Vec<(String, Vec<f32>)>)> = None;
    let mut failed = 0;
    for rep in 0..reps {
        fwd.reset()?;
        let work = sized.iter().map(|(_, w, h)| GpuVision::work_bytes(&vis, *w, *h)).max().unwrap_or(0);
        let rows = if sized.is_empty() {
            Vec::new()
        } else {
            fwd.with_vision(&file, &vis, work, |gpu, gv, look| {
                sized.iter().map(|(px, w, h)| gv.encode(gpu, &vis, px, *w, *h, look, None)).collect::<Result<Vec<_>, String>>()
            })?
            .0
        };
        for (i, part) in tokens.chunks(per.max(1)).enumerate() {
            let step = fwd.long();
            part.chunks(step).try_for_each(|c| fwd.read(c))?;
            if let Some(r) = rows.get(i) {
                let (nx, ny) = (sized[i].1 / (prep.patch * prep.merge), sized[i].2 / (prep.patch * prep.merge));
                fwd.read_image(r, nx, ny)?;
            }
        }
        fwd.gpu().sync()?;
        let mut state = fwd.state()?;
        if n_reply > 0 {
            // a reply at the largest logit, with drafts as the server makes it
            let logits = fwd.step_batch(&tokens[..1], true)?.remove(0);
            let r = crate::generate::reply(&mut fwd, logits, n_reply, draft, &[], &mut Vec::new(), &mut crate::sample::Sampler::greedy(), None, &mut |_| true)?;
            fwd.gpu().sync()?;
            state.push(("the reply's tokens".to_string(), r.tokens.iter().map(|t| *t as f32).collect()));
            state.extend(fwd.state()?.into_iter().map(|(name, v)| (format!("after the reply, {name}"), v)));
        }
        let count = |v: &[f32]| v.iter().filter(|f| !f.is_finite()).count();
        let bad_rows: usize = rows.iter().map(|r| count(r)).sum();
        let bad_state: usize = state.iter().map(|(_, v)| count(v)).sum();
        match &first {
            None => {
                println!(
                    "reading 1: {} tokens and {} image(s) of {rows_all} rows; values not finite: {bad_rows} in the rows, {bad_state} in the state",
                    tokens.len(),
                    sized.len()
                );
                first = Some((rows, state));
            }
            Some((rows0, state0)) => {
                let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let d_rows: Vec<String> = rows0
                    .iter()
                    .zip(&rows)
                    .enumerate()
                    .filter(|(_, (a, b))| differ(a, b) > 0)
                    .map(|(i, (a, b))| format!("image {i}: {} of {}", differ(a, b), a.len()))
                    .collect();
                let d_state: Vec<String> = state0
                    .iter()
                    .zip(&state)
                    .filter(|((_, a), (_, b))| differ(a, b) > 0)
                    .map(|((name, a), (_, b))| format!("{name}: {} of {}", differ(a, b), a.len()))
                    .collect();
                if d_rows.is_empty() && d_state.is_empty() && bad_rows + bad_state == 0 {
                    println!("reading {}: the same bits", rep + 1);
                } else {
                    failed += 1;
                    println!(
                        "reading {}: DIFFERENT. Rows: {}. State, {} parts: {}. Not finite: {bad_rows} in the rows, {bad_state} in the state",
                        rep + 1,
                        if d_rows.is_empty() { "the same".to_string() } else { d_rows.join(", ") },
                        d_state.len(),
                        d_state.iter().take(6).cloned().collect::<Vec<_>>().join("; ")
                    );
                }
            }
        }
    }
    if failed > 0 {
        Err(format!("{failed} of {} readings differ from the first", reps - 1))
    } else {
        Ok(())
    }
}

/// The image encoder on the card only while images are encoded, in a session under a memory budget, against
/// the same session with the encoder on the card throughout and the budget raised by what it takes
/// (`alone`: without that second session, which needs the memory for both).
pub fn check_ondemand(model_path: &str, mmproj: &str, prompt: &str, images: &[String], vram: usize, pin: bool, n: usize, alone: bool) -> Result<(), String> {
    use crate::image;
    use crate::qwen4::{gpu_vision::GpuVision, vision::Vision};
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
    let first = tok.tokenize(&std::fs::read(prompt).map_err(|e| format!("{prompt}: {e}"))?, false, true);
    let start = std::time::Instant::now();
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = Vision::for_card(&file)?;
    let opened = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let mut sized = Vec::new();
    for path in images {
        let img = image::decode(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?;
        let (w, h) = prep.target_size(img.w, img.h);
        sized.push((prep.normalize(&image::resize(&img, w, h)), w, h));
    }
    let budget = vram.saturating_sub(crate::generate::VRAM_NOT_BUFFERS_MIB) << 20;
    let mib = |b: usize| b >> 20;
    println!(
        "the encoder file opened in {opened:.3} s; {} image(s) read, resized and normalized on the host in {:.3} s: {} rows",
        images.len(),
        start.elapsed().as_secs_f64(),
        sized.iter().map(|(_, w, h)| prep.tokens(*w, *h).to_string()).collect::<Vec<_>>().join(", ")
    );
    println!(
        "weights {} MiB, work memory for the largest image {} MiB, budget for buffers {} MiB",
        mib(GpuVision::weight_bytes(&file, &vis)?),
        mib(sized.iter().map(|(_, w, h)| GpuVision::work_bytes(&vis, *w, *h)).max().unwrap_or(0)),
        mib(budget)
    );

    let a = ondemand_session(&m, &tok, &file, &first, &sized, budget, pin, false, n)?;
    println!("on demand:");
    println!("  room made in {:.3} s, weights loaded in {:.3} s, encoded in {:.3} s, given back in {:.3} s", a.secs[0], a.secs[1], a.secs[2], a.secs[3]);
    println!(
        "  buffers: {} MiB before, {} MiB at most with the encoder, {} MiB after; budget {} MiB{}",
        mib(a.mem[0]),
        mib(a.mem[1]),
        mib(a.mem[2]),
        mib(budget),
        if a.mem[1] > budget { "  OVER THE BUDGET" } else { "" }
    );
    println!("  expert slots a layer: {} before, {} after", a.slots[0], a.slots[2]);
    let line = |s: &Session| {
        println!("  images and question through the trunk in {:.2} s ({} experts copied); the reply's first 16 tokens in {:.2} s, the next {} in {:.2} s ({:.1} tokens/s; {} experts copied)", s.secs[4], s.copied[0], s.secs[5], n.saturating_sub(16), s.secs[6], n.saturating_sub(16) as f64 / s.secs[6].max(1e-9), s.copied[1]);
    };
    line(&a);
    if alone {
        println!("the session's text:\n{}", a.text);
        return if a.mem[1] > budget { Err("check-ondemand FAILED".into()) } else { Ok(()) };
    }
    let b = ondemand_session(&m, &tok, &file, &first, &sized, budget, pin, true, n)?;
    println!("the encoder on the card throughout, the budget raised by its weights and work memory:");
    println!("  encoded in {:.3} s; expert slots a layer {} before the images, {} after", b.secs[2], b.slots[0], b.slots[2]);
    line(&b);
    let extra = a.secs[..7].iter().sum::<f64>() - b.secs[..7].iter().sum::<f64>();
    println!("the turn with the image(s), on demand against throughout: {extra:+.2} s");
    let same = a.bits == b.bits;
    println!("rows, reply tokens and logits of both turns, {} values: {}", a.bits.len(), if same { "the same bits" } else { "DIFFERENT" });
    println!("the session's text:\n{}", a.text);
    if !same || a.mem[1] > budget {
        return Err("check-ondemand FAILED".into());
    }
    Ok(())
}
