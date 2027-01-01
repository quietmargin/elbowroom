//! Mistral 5 Nano with two conversations that take turns on the card: each goes on from RAM as if it had never left.

use super::argmax;
use super::nano_pass::{digest, read_ids};
use crate::forward::{Forward, OnCard, Saved};
use crate::gguf::Gguf;
use crate::hip::T_MAX;
use crate::models::Room;
use crate::nano::forward::NanoForward;
use crate::nano::model::Nano;
use std::path::Path;
use std::time::Instant;

const DEPTH: usize = T_MAX - 1;
/// Up to this length the state is also compared part by part; beyond it the copy would take gigabytes as 32-bit values.
const WHOLE: usize = 20_000;

/// The logits after every token of a greedy reply of `n` tokens with drafts, and the guesses on the way.
#[derive(PartialEq)]
struct Reply {
    logits: Vec<u64>,
    guesses: Vec<Vec<u32>>,
}

fn reply(fwd: &mut NanoForward, mut next: u32, n: usize) -> Result<Reply, String> {
    let mut r = Reply { logits: Vec::new(), guesses: Vec::new() };
    while r.logits.len() < n {
        let drafts = fwd.draft(next, DEPTH)?;
        let logits = fwd.step_batch(&[&[next], drafts.as_slice()].concat(), true)?;
        let mut held = 0;
        for (i, l) in logits.iter().enumerate() {
            r.logits.push(digest(std::slice::from_ref(l)));
            next = argmax(l) as u32;
            if drafts.get(i) != Some(&next) {
                break;
            }
            held += 1;
        }
        fwd.rollback(drafts.len() - held)?;
        r.guesses.push(drafts);
    }
    Ok(r)
}

/// A number for each part of the state.
fn parts(fwd: &NanoForward) -> Result<Vec<(String, u64)>, String> {
    Ok(fwd.state()?.into_iter().map(|(name, v)| (name, digest(&[v]))).collect())
}

fn timed<T>(f: impl FnOnce() -> Result<T, String>) -> Result<(T, f64), String> {
    let start = Instant::now();
    Ok((f()?, 1e3 * start.elapsed().as_secs_f64()))
}

/// `nano-save <model> <draft block> <token ids>`: `room`, `ram` as for `nano-pass`. `n`: tokens of each reply that is compared.
/// The text is the first conversation, its second half the other. With ELBOW_BUDGET_JUMPS the card's memory jumps, and the RAM
/// for the experts jumps with it.
pub fn check_nano_save(model: &str, draft: &str, ids: &str, room: Room, n: usize, ram: Option<(usize, usize)>) -> Result<(), String> {
    let (g, gd) = (Gguf::open(Path::new(model))?, Gguf::open(Path::new(draft))?);
    let (m, md) = (Nano::new(&g)?, Nano::new(&gd)?);
    let tokens = read_ids(ids)?;
    if tokens.len() < 64 {
        return Err("the text is too short".into());
    }
    let n_ctx = tokens.len() + n + 2 * T_MAX;
    let mut fwd = match room {
        Room::Slots(slots) => NanoForward::new(&m, Some(&md), n_ctx, slots, ram)?,
        Room::Bytes(budget) => NanoForward::new_elastic(&m, Some(&md), n_ctx, budget, ram)?,
    };
    fwd.load_draft(n_ctx, 65536)?;
    let jumps = std::env::var_os("ELBOW_BUDGET_JUMPS").is_some() && fwd.share_card(0)?;
    let texts = [&tokens[..], &tokens[tokens.len() / 2..]];
    let whole = tokens.len() <= WHOLE;
    let mut failed = Vec::new();

    // each alone: read, a copy kept, saved, and the reply without having left
    let (mut saved, mut kept, mut states, mut want): (Vec<Saved>, Vec<_>, Vec<_>, Vec<_>) = Default::default();
    for text in texts {
        fwd.reset()?;
        let (last, body) = text.split_last().ok_or("no text")?;
        let ((), read) = timed(|| body.chunks(fwd.long()).try_for_each(|c| fwd.read(c)).and_then(|()| fwd.gpu().sync()))?;
        kept.push(fwd.keep()?);
        let (s, ms) = timed(|| fwd.save())?;
        println!("{} tokens: read in {:.1} s, saved in {ms:.0} ms, {} MiB", s.n(), read / 1e3, s.bytes() >> 20);
        saved.push(s);
        states.push(if whole { parts(&fwd)? } else { Vec::new() });
        want.push(reply(&mut fwd, *last, n)?);
    }
    // in turns; each reply starts from the saved place, then again from the copy kept before the saving
    let mut x = 1u32;
    for turn in 0..4 {
        let i = turn % 2;
        if let Some(block) = fwd.ram().map(|r| r.block()).filter(|_| jumps) {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            fwd.resize_ram((8 + (x >> 16) as usize % 120) * block)?;
        }
        let last = *texts[i].last().ok_or("no text")?;
        let ((), ms) = timed(|| fwd.load(&saved[i]).and_then(|()| fwd.gpu().sync()))?;
        let mut off: Vec<String> = Vec::new();
        if whole {
            let got = parts(&fwd)?;
            off.extend(got.iter().zip(&states[i]).filter(|(a, b)| a != b).map(|(a, _)| a.0.clone()));
            if got.len() != states[i].len() {
                off.push("the number of parts".into());
            }
        }
        if reply(&mut fwd, last, n)? != want[i] {
            off.push("the reply".into());
        }
        fwd.restore(&kept[i])?;
        if reply(&mut fwd, last, n)? != want[i] {
            off.push("the reply from a kept copy".into());
        }
        // saved anew from where it was loaded, as the server will
        fwd.restore(&kept[i])?;
        let (s, again) = timed(|| fwd.save())?;
        saved[i] = s;
        let found = if off.is_empty() { "the same bits".into() } else { off.join(", ") };
        println!("turn {turn}, {} tokens: loaded in {ms:.0} ms, {} slots a layer, {found}; saved again in {again:.0} ms", saved[i].n(), fwd.memory().slots());
        if !off.is_empty() {
            failed.push(format!("turn {turn}: {found}"));
        }
    }
    if failed.is_empty() {
        println!("nano-save ok");
        return Ok(());
    }
    Err(format!("nano-save FAILED\n  {}", failed.join("\n  ")))
}
