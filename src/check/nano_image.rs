//! An image in Mistral 5 Nano's pass: text, the image's rows and text again, read at once and in steps, with the draft block.

use crate::forward::{Forward, OnCard};
use crate::generate::top2;
use crate::gguf::Gguf;
use crate::hip::T_MAX;
use crate::models::{Room, Weights};
use crate::nano::forward::NanoForward;
use crate::nano::model::Nano;
use crate::tokenizer::Tokenizer;
use std::path::Path;
use std::time::Instant;

/// Reads the prompt in both ways; what the pass carries on, the draft block's part of it and the logits must have the same bits.
/// Then writes up to `n` tokens about the image, for somebody to read.
#[allow(clippy::too_many_arguments)]
pub fn check_nano_image(
    model: &str,
    draft: &str,
    mmproj: &str,
    image: &str,
    question: &str,
    room: Room,
    ram: Option<(usize, usize)>,
    n: usize,
) -> Result<(), String> {
    let (g, d, e) = (Gguf::open(Path::new(model))?, Gguf::open(Path::new(draft))?, Gguf::open(Path::new(mmproj))?);
    let (weights, block, tok) = (Weights::open(&g)?, Nano::new(&d)?, Tokenizer::from_gguf(&g)?);
    let Weights::Nano(m) = &weights else { return Err("not a Mistral 5 Nano file".into()) };
    let prep = weights.image_prep(&e)?;
    let img = prep.decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.size(img.w, img.h);
    let (nx, ny) = (w / prep.cell(), h / prep.cell());
    let n_ctx = prep.rows(w, h) + 2048 + n;
    let mut fwd = match room {
        Room::Slots(s) => NanoForward::new(m, Some(&block), n_ctx, s, ram)?,
        Room::Bytes(b) => NanoForward::new_elastic(m, Some(&block), n_ctx, b, ram)?,
    };
    fwd.set_encoder(&e)?;
    fwd.load_draft(n_ctx, 0)?;
    // longer than a step, so that it is a read of its own
    let system = "You describe pictures in plain words. ".repeat(40);
    let before = format!("[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][MODEL_SETTINGS]{{\"reasoning_effort\": \"low\"}}[/MODEL_SETTINGS][INST]");
    let before = tok.tokenize(before.as_bytes(), true, true);
    let after = tok.tokenize(format!("[IMG_END]{question}[/INST]").as_bytes(), false, true);
    let start = Instant::now();
    let rows = fwd.encode(&[(prep.pixels(&img, w, h), w, h)])?.remove(0);
    println!(
        "{} x {} to {w} x {h} pixels, {} rows, encoded in {:.2} s with the encoder's weights loaded",
        img.w,
        img.h,
        prep.rows(w, h),
        start.elapsed().as_secs_f64()
    );

    let mut first: Option<Vec<(String, Vec<f32>)>> = None;
    let mut differ = Vec::new();
    let mut logits = Vec::new();
    for steps in [true, false] {
        fwd.reset()?;
        let start = Instant::now();
        if steps {
            before.chunks(T_MAX).try_for_each(|c| fwd.step_batch(c, false).map(|_| ()))?;
        } else {
            fwd.read(&before)?;
        }
        fwd.read_image_as(&rows, nx, ny, steps)?;
        for t in &after {
            logits = fwd.step(*t, true)?.logits.ok_or("no logits")?;
        }
        let mut state = fwd.state()?;
        state.push(("logits".into(), logits.clone()));
        let bad = state.iter().flat_map(|s| &s.1).filter(|v| !v.is_finite()).count();
        println!("{} in {:.2} s; {bad} values not finite", if steps { "in steps" } else { "at once" }, start.elapsed().as_secs_f64());
        if bad > 0 {
            return Err("values that are not finite".into());
        }
        match &first {
            None => first = Some(state),
            Some(f) => {
                let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
                differ = f.iter().zip(&state).filter(|(a, b)| !same(&a.1, &b.1)).map(|(a, _)| a.0.clone()).collect();
                println!("{} parts of what is carried on compared, {} differ {differ:?}", state.len(), differ.len());
            }
        }
    }

    let end = crate::generate::end_tokens(&g, &tok);
    let mut text = Vec::new();
    for _ in 0..n {
        let t = top2(&logits).0 .0;
        if end.contains(&t) {
            break;
        }
        text.extend(tok.piece(t).iter());
        logits = fwd.step(t, true)?.logits.ok_or("no logits")?;
    }
    println!("{}", String::from_utf8_lossy(&text));
    if differ.is_empty() {
        Ok(())
    } else {
        Err("a read and steps do not leave the same".into())
    }
}
