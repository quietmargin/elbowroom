//! Mistral 5 Nano's draft block on the card: against the one in 64-bit arithmetic, and against itself with other steps.

use super::argmax;
use super::nano_pass::{digest, read_ids};
use super::parts::quantile;
use crate::forward::{Forward, OnCard};
use crate::gguf::Gguf;
use crate::hip::T_MAX;
use crate::math64::Rounding;
use crate::models::Room;
use crate::nano::exact::Drafter;
use crate::nano::forward::NanoForward;
use crate::nano::gpu_draft::Guess;
use crate::nano::model::Nano;
use std::path::Path;
use std::time::Instant;

const DEPTH: usize = 3;
/// Places compared with the exact block; each needs the whole output matrix a few times on the host.
const PLACES: usize = 30;
/// As many again at the end of the text, where a long one has more tokens than attention reads.
const AT_END: usize = 20;
/// Tokens taken while the memory jumps.
const JUMPING: usize = 256;
/// Relative error of the block's output at the median place, rounding alike.
const MAX_ERR: f64 = 0.02;

/// What a text leaves behind, and the guesses after it.
struct Left {
    state: Vec<(String, Vec<f32>)>,
    guesses: Vec<(u32, u32)>,
}

fn left(fwd: &mut NanoForward, next: u32) -> Result<Left, String> {
    let state = fwd.state()?;
    let guesses = fwd.guess(next, DEPTH, false)?.0.iter().map(|g| (g.token, g.share.to_bits())).collect();
    Ok(Left { state, guesses })
}

/// The names of what differs.
fn differs(a: &Left, b: &Left) -> Vec<String> {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut out: Vec<String> = a.state.iter().zip(&b.state).filter(|(a, b)| bits(&a.1) != bits(&b.1)).map(|(a, _)| a.0.clone()).collect();
    if a.state.len() != b.state.len() {
        out.push("the number of parts".into());
    }
    if a.guesses != b.guesses {
        out.push("the guesses".into());
    }
    out
}

fn err(got: &[f64], want: &[f64]) -> f64 {
    let sq = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>();
    (sq(&mut got.iter().zip(want).map(|(a, b)| a - b)) / sq(&mut want.iter().copied())).sqrt()
}

/// One place of the text: the guesses there, and the block's output at the first.
struct Place {
    at: usize,
    made: Vec<Guess>,
    out: Vec<f64>,
}

/// The card's guesses at `places` against the exact block's, which goes along the card's own guesses.
fn against_exact(md: &Nano, tokens: &[u32], heads: &[Vec<f64>], places: &[Place], failed: &mut Vec<String>) -> Result<(), String> {
    // per rounding: the output at each place, and how many guesses and sets of experts are the card's
    type Found = (Vec<Vec<f64>>, [usize; DEPTH], usize);
    let run = |rounding: Rounding| -> Result<Found, String> {
        let mut block = Drafter::new(md, rounding)?;
        let (mut outs, mut alike, mut experts) = (Vec::new(), [0; DEPTH], 0);
        for p in places {
            for i in block.len() + 1..p.at {
                block.see(tokens[i], &heads[i - 1]);
            }
            let held = block.len();
            let (mut token, mut before) = (tokens[p.at], heads[p.at - 1].clone());
            for (d, g) in p.made.iter().enumerate() {
                let want = block.draft(token, &before);
                let best = want.logits.iter().enumerate().fold(0, |b, (i, l)| if *l > want.logits[b] { i } else { b });
                alike[d] += usize::from(best as u32 == g.token);
                if d == 0 {
                    let sorted = |v: &[u32]| {
                        let mut v = v.to_vec();
                        v.sort_unstable();
                        v
                    };
                    experts += usize::from(sorted(&want.experts) == sorted(&g.experts));
                    outs.push(want.out.clone());
                }
                (token, before) = (g.token, want.out);
            }
            block.truncate(held);
        }
        Ok((outs, alike, experts))
    };
    let (engine, none) = std::thread::scope(|s| {
        let other = s.spawn(|| run(Rounding::None));
        let engine = run(Rounding::Engine);
        (engine, other.join().unwrap_or_else(|_| Err("the exact block stopped".into())))
    });
    let (engine, none) = (engine?, none?);
    let n = places.len();
    let show = |name: &str, a: &[Vec<f64>], b: &[Vec<f64>]| {
        let e: Vec<f64> = a.iter().zip(b).map(|(a, b)| err(a, b)).collect();
        println!("{name:44} error median {:.1e}, worst {:.1e}", quantile(&e, 0.5), quantile(&e, 1.0));
        quantile(&e, 0.5)
    };
    let card: Vec<Vec<f64>> = places.iter().map(|p| p.out.clone()).collect();
    let far = show("the card against the exact block, same rounding", &card, &engine.0);
    show("the card against no rounding", &card, &none.0);
    show("the exact block rounding, against none", &engine.0, &none.0);
    println!("of {n} places: same guess 1, 2, 3 as the exact block {:?}, without rounding {:?}; same experts {}, {}", engine.1, none.1, engine.2, none.2);
    if far.is_nan() || far > MAX_ERR {
        failed.push(format!("the block's output is off by {far:.1e} at the median place, limit {MAX_ERR}"));
    }
    Ok(())
}

/// `nano-draft <model> <draft block> <token ids>`: `room`, `ram` as for `nano-pass`. `n`: tokens over which a guess is timed.
/// Without `exact` only the card against itself. With ELBOW_BUDGET_JUMPS the card's memory jumps at the end, like the RAM.
pub fn check_nano_draft(model: &str, draft: &str, ids: &str, room: Room, n: usize, ram: Option<(usize, usize)>, exact: bool) -> Result<(), String> {
    let (g, gd) = (Gguf::open(Path::new(model))?, Gguf::open(Path::new(draft))?);
    let (m, md) = (Nano::new(&g)?, Nano::new(&gd)?);
    let tokens = read_ids(ids)?;
    if tokens.len() < 16 {
        return Err("the text is too short".into());
    }
    let n_ctx = 4096.max(tokens.len() + n + 2 * T_MAX);
    let mut fwd = match room {
        Room::Slots(slots) => NanoForward::new(&m, Some(&md), n_ctx, slots, ram)?,
        Room::Bytes(budget) => NanoForward::new_elastic(&m, Some(&md), n_ctx, budget, ram)?,
    };
    println!("{} MiB on the card, {} slots a layer", crate::hip::allocated() >> 20, fwd.memory().slots());
    let wide = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<f64>>();
    let mut failed = Vec::new();
    let (text, next) = (&tokens[..tokens.len() - 1], tokens[tokens.len() - 1]);

    // one by one, with guesses in between
    fwd.set_sure(0.0);
    let every = (text.len() / PLACES).max(1);
    // a number per token stands for its logits: those of a long text are gigabytes
    let (mut ones, mut heads, mut places) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in text.iter().enumerate() {
        if i > 0 && (i % every == 0 || i + AT_END >= text.len()) {
            let out = wide(&fwd.guess(*t, 1, true)?.1);
            places.push(Place { at: i, made: fwd.guess(*t, DEPTH, false)?.0, out });
        }
        ones.push(digest(&[fwd.step(*t, true)?.logits.unwrap_or_default()]));
        heads.push(wide(&fwd.head_in(1)?[0]));
    }
    if exact {
        against_exact(&md, text, &heads, &places, &mut failed)?;
    }
    let want = left(&mut fwd, next)?;

    // steps of four without a guess
    fwd.reset()?;
    let mut fours = Vec::new();
    for c in text.chunks(T_MAX) {
        fours.extend(fwd.step_batch(c, true)?.into_iter().map(|l| digest(&[l])));
    }
    if fours != ones {
        failed.push("the guesses change the logits".into());
    }
    let mut compare = |name: &str, fwd: &mut NanoForward| -> Result<(), String> {
        let off = differs(&left(fwd, next)?, &want);
        println!("{name}: {}", if off.is_empty() { "the same bits".into() } else { off.join(", ") });
        if !off.is_empty() {
            failed.push(format!("{name}: other bits"));
        }
        Ok(())
    };
    compare("steps of four", &mut fwd)?;
    // wrong tokens at the ends of steps, and guesses between them
    fwd.reset()?;
    let mut at = 0;
    while at < text.len() {
        let keep = (1 + at % (T_MAX - 1)).min(text.len() - at);
        let mut c = text[at..at + keep].to_vec();
        c.resize(T_MAX, text[(at * 7) % text.len()]);
        if at > 0 {
            fwd.guess(c[0], DEPTH, false)?;
        }
        fwd.step_batch(&c, false)?;
        fwd.rollback(T_MAX - keep)?;
        at += keep;
    }
    compare("tokens taken back", &mut fwd)?;
    let half = text.len() / 2;
    for (first, read) in [(0, half), (half / 3, half), (1, text.len())].into_iter().filter(|_| ram.is_some()) {
        fwd.reset()?;
        text[..first].chunks(T_MAX).try_for_each(|c| fwd.step_batch(c, false).map(|_| ()))?;
        text[first..read].chunks(fwd.long()).try_for_each(|c| fwd.read(c))?;
        let kept = fwd.keep()?;
        text[read..].chunks(T_MAX).try_for_each(|c| fwd.step_batch(c, false).map(|_| ()))?;
        compare(&format!("{first} tokens in steps, read up to {read}"), &mut fwd)?;
        fwd.restore(&kept)?;
        text[read..].chunks(T_MAX).try_for_each(|c| fwd.step_batch(c, false).map(|_| ()))?;
        compare("  again from a kept copy", &mut fwd)?;
    }
    if ram.is_some() && text.len() >= 16 {
        // copies made inside one read: close together, far apart, and one token before the end
        let n = text.len();
        let places = [3, 5, n / 3, n / 3 + 1, n / 2, n - 1];
        for first in [0, 2] {
            let places: Vec<usize> = places.iter().map(|p| p - first).filter(|p| *p > 0 && *p < n - first).collect();
            fwd.reset()?;
            text[..first].chunks(T_MAX).try_for_each(|c| fwd.step_batch(c, false).map(|_| ()))?;
            let (mut kept, mut done) = (Vec::new(), 0);
            let body = &text[first..];
            while done < body.len() {
                let t = fwd.long().min(body.len() - done);
                let at: Vec<usize> = places.iter().filter(|p| (done + 1..done + t).contains(p)).map(|p| p - done).collect();
                kept.extend(fwd.read_keeping(&body[done..done + t], &at)?);
                done += t;
            }
            compare(&format!("{first} tokens in steps, a read with {} copies", kept.len()), &mut fwd)?;
            for k in kept.iter().rev() {
                fwd.restore(k)?;
                text[k.n()..].chunks(fwd.long()).try_for_each(|c| fwd.read(c))?;
                compare(&format!("  from its copy at {}", k.n()), &mut fwd)?;
            }
        }
    }

    // the time of a guess, where the text goes on greedily
    for first in [65536, 0] {
        fwd.reset()?;
        fwd.load_draft(n_ctx, first)?;
        text.chunks(T_MAX).try_for_each(|c| fwd.step_batch(c, false).map(|_| ()))?;
        let (mut next, mut took, mut held) = (next, [Vec::new(), Vec::new(), Vec::new()], 0);
        let mut guess = None;
        for i in 0..n {
            held += usize::from(guess == Some(next));
            fwd.gpu().sync()?;
            let start = Instant::now();
            let depth = 1 + i % DEPTH;
            let made = fwd.guess(next, depth, false)?.0;
            took[depth - 1].push(1e3 * start.elapsed().as_secs_f64());
            guess = made.first().map(|g| g.token);
            next = argmax(&fwd.step(next, true)?.logits.unwrap_or_default()) as u32;
        }
        let ms: Vec<String> = took.iter().filter(|t| !t.is_empty()).map(|t| format!("{:.2}", quantile(t, 0.5))).collect();
        println!("list of {first}: median ms for 1, 2, 3 guesses {}; {held} of {n} first guesses held", ms.join(", "));
    }
    fwd.gpu().take_profile(n as f64);

    // memory that comes and goes between the steps, with guesses in between: experts of the block and the trunk move and go
    fwd.reset()?;
    fwd.load_draft(n_ctx, 0)?;
    let cards = std::env::var_os("ELBOW_BUDGET_JUMPS").is_some() && fwd.share_card(0)?;
    let block = fwd.ram().map(|r| r.block());
    let (mut x, mut low, mut high, mut moved, before) = (1u32, usize::MAX, 0, 0, fwd.ram().map_or(0, |r| r.from_file));
    // the end of a long text is enough: with so little RAM most experts come from the file
    let calm = text.len().saturating_sub(JUMPING) / T_MAX * T_MAX;
    text[..calm].chunks(fwd.long()).try_for_each(|c| fwd.read(c))?;
    for c in text[calm..].chunks(T_MAX) {
        if let Some(block) = block {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            fwd.resize_ram((1 + (x >> 16) as usize % 12) * block)?;
        }
        if fwd.len() > 0 {
            fwd.guess(c[0], DEPTH, false)?;
        }
        let slots = fwd.memory().slots();
        fwd.step_batch(c, false)?;
        let now = fwd.memory().slots();
        (low, high, moved) = (low.min(now), high.max(now), moved + usize::from(now != slots));
    }
    let read = fwd.ram().map_or(0, |r| r.from_file) - before;
    println!(
        "memory jumps: {read} experts read from the file; card {}: {moved} changes, {low} to {high} slots a layer",
        if cards { "too" } else { "as it is" }
    );
    compare("memory that jumps", &mut fwd)?;
    if failed.is_empty() {
        println!("nano-draft ok");
        return Ok(());
    }
    Err(format!("nano-draft FAILED\n  {}", failed.join("\n  ")))
}
