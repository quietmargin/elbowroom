//! The rule of `give_back` over a log of `tools/card-memory.py`: what it would have given back and when, with other
//! programs asking for what they asked for then. Needs neither the card nor a model.

use crate::generate::VRAM_NOT_BUFFERS_MIB;
use crate::give_back::{GiveBack, Rule};
use crate::json::Json;
use crate::system::card::{release_time, Counted};
use std::time::Duration;

const MIB: usize = 1 << 20;
/// What the runtime and the kernels take on the card beside the engine's buffers: the driver's count less
/// `hip::allocated`, with the server at Q6. The limit allows `VRAM_NOT_BUFFERS_MIB` for it.
const RUNTIME: usize = 760 * MIB;
/// A slot per layer at Q6, about.
const CHUNK: usize = 100 * MIB;
/// From some 84 slots per layer down to 32.
const MOST_CHUNKS: usize = 52;
/// The free room at which the driver was seen to move memory off the card.
const EVICTS: usize = 190 * MIB;

struct Log {
    total: usize,
    /// seconds, and the bytes other programs wanted: what they had on the card and what was moved off it
    wanted: Vec<(f64, usize)>,
}

fn read_log(text: &str) -> Result<Log, String> {
    let (mut total, mut off_card, mut wanted) = (None, 0, Vec::new());
    for (n, line) in text.lines().enumerate() {
        let row = Json::parse(line).map_err(|e| format!("line {}: {e}", n + 1))?;
        let number = |key: &str| row.get(key).and_then(Json::as_f64);
        total = total.or(number("total"));
        if let Some(programs) = row.get("programs").and_then(Json::as_object) {
            let moved = programs.iter().filter(|(name, _)| name != "elbowroom").filter_map(|(_, sizes)| sizes.as_array()?.get(2)?.as_f64());
            off_card = (moved.sum::<f64>() * MIB as f64) as usize;
        }
        if let (Some(t), Some(vram), Some(engine)) = (number("t"), number("vram"), number("engine")) {
            wanted.push((t, (vram - engine).max(0.0) as usize + off_card));
        }
    }
    let total = total.ok_or("no line with the card's total: not a log of tools/card-memory.py")? as usize;
    if wanted.is_empty() {
        return Err("no samples".into());
    }
    Ok(Log { total, wanted })
}

/// `leave`: MiB the engine leaves at least, as LEAVE_MIB. `every`: looks at one sample in so many, a tenth of a second each.
pub fn run(path: &str, leave: usize, reserve: usize, quiet: usize, every: usize) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let log = read_log(&text).map_err(|e| format!("{path}: {e}"))?;
    let limit = log.total.checked_sub((leave + VRAM_NOT_BUFFERS_MIB) * MIB).ok_or("--leave is more than the card has")?;
    let floor = limit.saturating_sub(MOST_CHUNKS * CHUNK);
    let mut rule = GiveBack::new(Rule { limit, reserve: reserve * MIB, chunk: CHUNK, quiet: Duration::from_secs(quiet as u64) });
    let mut card = Counted::new(log.total, release_time);

    println!(
        "{path}: {} samples; the engine's buffers at most {} MiB, {reserve} kept free, a look every {:.1} s",
        log.wanted.len(),
        limit / MIB,
        0.1 * every.max(1) as f64
    );
    // The engine is some chunks below the limit. What it gives back at one sample is free for others at the next.
    let (mut chunks, mut held) = (0, 0);
    let (mut shrinks, mut grows, mut dropped) = (0, 0, 0);
    let (mut most, mut sum) = (0, 0);
    let (mut short, mut short_fixed, mut least) = (0, 0, (isize::MAX, 0.0));
    for (i, &(t, wanted)) in log.wanted.iter().enumerate() {
        let free = |engine: usize| log.total as isize - (wanted + RUNTIME + engine) as isize;
        let now = free(limit - held * CHUNK);
        // the first second only brings the engine to where it would have been all along
        if t >= log.wanted[0].0 + 1.0 {
            least = if now < least.0 { (now, t) } else { least };
            short += (now < EVICTS as isize) as usize;
            short_fixed += (free(limit) < EVICTS as isize) as usize;
        }
        let engine = limit - chunks * CHUNK;
        held = chunks;
        if i % every.max(1) == 0 {
            // never more than the card has: what does not fit there is not in its count
            let card_used = (wanted + RUNTIME + limit - held * CHUNK).min(log.total);
            let at = Duration::from_secs_f64(t);
            let budget = rule.look(at, card.room(at, card_used, engine)).max(floor);
            let next = (limit - budget).div_ceil(CHUNK);
            if next != chunks {
                println!("  {t:6.1} s  others {:5}  the engine {:5} -> {:5} MiB", wanted / MIB, engine / MIB, (limit - next * CHUNK) / MIB);
                shrinks += (next > chunks) as usize;
                grows += (next < chunks) as usize;
                dropped += next.saturating_sub(chunks);
            }
            chunks = next;
        }
        most = most.max(chunks);
        sum += chunks;
    }
    let mean = sum as f64 / log.wanted.len() as f64;
    println!(
        "  shrank {shrinks} times by {dropped} chunks in all, grew {grows} times; given back {} MiB at most, {:.0} on average",
        most * CHUNK / MIB,
        mean * (CHUNK / MIB) as f64
    );
    println!("  free at least {} MiB, at {:.1} s", least.0 / MIB as isize, least.1);
    println!("  under {} MiB free, where the driver moves memory: {short} samples; without the rule {short_fixed}", EVICTS / MIB);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_programs_wanted() {
        let text = r#"{"t": 0, "total": 17095983104, "card": "x"}
{"t": 0.1, "vram": 1000, "gtt": 5, "engine": 400, "engines": 1, "busy": null}
{"t": 0.2, "programs": {"a": [10, 0, 2.0], "elbowroom": [900, 0, 50.0]}, "took": 0.1}
{"t": 0.3, "mark": "browser"}
{"t": 0.4, "vram": 1000, "gtt": 5, "engine": 400, "engines": 1, "busy": 3}"#;
        let log = read_log(text).unwrap();
        assert_eq!(log.total, 17095983104);
        assert_eq!(log.wanted, [(0.1, 600), (0.4, 600 + 2 * MIB)]);
        assert!(read_log("{\"t\": 1}").is_err());
    }
}
