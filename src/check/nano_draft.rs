//! How often the guesses of Mistral 5 Nano's draft block hold. The card writes replies; then the block, in 64-bit arithmetic
//! on the host, guesses `DEPTH` tokens after every token of them, each time among lists of several sizes.

use crate::draft_list::DraftList;
use crate::forward::Forward;
use crate::gguf::Gguf;
use crate::hip::T_MAX;
use crate::json::Json;
use crate::math64::Rounding;
use crate::models::{Room, Weights};
use crate::nano::exact::{Draft, Drafter};
use crate::nano::forward::NanoForward;
use crate::nano::model::Nano;
use crate::sample::{SampleOpts, Sampler};
use crate::template::Chat;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const DEPTH: usize = 3;
/// The first so many tokens of the vocabulary that a list holds; 0 for all of it.
const LISTS: [usize; 5] = [32768, 65536, 98304, 131072, 0];
/// Places worked on at a time. Each needs the whole output matrix several times.
const AT_ONCE: usize = 16;

/// A text the trunk has written, and what it left at each of its tokens.
struct Text {
    name: String,
    temp: f32,
    tokens: Vec<u32>,
    /// length of the prompt
    prompt: usize,
    /// per token the input of the output matrix
    heads: Vec<Vec<f32>>,
    /// per token of the reply, and for the last one of the prompt before it, what may come next
    next: Vec<Vec<(u32, f32)>>,
    /// so many of the reply's first tokens are reasoning
    reasoning: usize,
}

fn write_text(fwd: &mut NanoForward, m: &Weights, tok: &Tokenizer, g: &Gguf, request: &Json) -> Result<Text, String> {
    let number = |key: &str| request.get(key).and_then(Json::as_f64);
    let form = m.chat_form(tok)?;
    let chat = Chat::from_request(request.get("body").ok_or("a request without a body")?, form.efforts(), form.efforts()[0])?;
    let mut tokens = tok.tokenize(form.render(&chat).0.as_bytes(), true, true);
    let prompt = tokens.len();
    let temp = number("temp").map(|t| t as f32);
    let mut sampler = Sampler::from_opts(&SampleOpts { on: true, temp, seed: Some(number("seed").unwrap_or(1.0) as u64), ..SampleOpts::default() }, g);
    let end = crate::generate::end_tokens(g, tok);
    // as the server ends the reasoning once its budget is spent
    let (thinking, most) = (form.thinking(&chat), number("think").map_or(usize::MAX, |n| n as usize));
    fwd.reset()?;
    let (mut heads, mut next, mut logits) = (Vec::new(), Vec::new(), Vec::new());
    for c in tokens.chunks(T_MAX) {
        logits = fwd.step_batch(c, true)?.pop().unwrap_or_default();
        heads.extend(fwd.head_in(c.len())?);
    }
    for _ in 0..number("n").unwrap_or(400.0) as usize {
        let (cand, probs) = sampler.candidates(&logits);
        next.push(cand.iter().zip(probs).map(|(c, p)| (c.0, *p)).collect());
        let picked = sampler.pick(&logits);
        let reply = &tokens[prompt..];
        let t = match thinking {
            Some(t) if reply.len() == most && t.start == reply.first().copied() && !reply.contains(&t.end) => t.end,
            _ => picked,
        };
        tokens.push(t);
        logits = fwd.step(t, true)?.logits.unwrap_or_default();
        heads.extend(fwd.head_in(1)?);
        if end.contains(&t) {
            break;
        }
    }
    let reply = &tokens[prompt..];
    let reasoning = match thinking {
        Some(t) if t.start.is_none() || t.start == reply.first().copied() => reply.iter().position(|x| *x == t.end).map_or(reply.len(), |e| e + 1),
        _ => 0,
    };
    let name = request.get("name").and_then(Json::as_str).unwrap_or("").to_string();
    Ok(Text { name, temp: sampler.temp, tokens, prompt, heads, next, reasoning })
}

/// The best of the tokens in `list`, by rising id, its share among them and its lead over the second.
fn choose(logits: &[f64], first: usize, more: &[u32]) -> (u32, f64, f64) {
    let all = (0..first as u32).chain(more.iter().copied()).map(|t| (t, logits[t as usize]));
    let (mut best, mut second) = ((0, f64::NEG_INFINITY), f64::NEG_INFINITY);
    for (t, l) in all.clone() {
        if l > best.1 {
            (second, best) = (best.1, (t, l));
        } else if l > second {
            second = l;
        }
    }
    let sum: f64 = all.map(|(_, l)| (l - best.1).exp()).sum();
    (best.0, 1.0 / sum, best.1 - second)
}

/// The guesses after each token of the reply, a line of JSON each.
fn probe(m: &Nano, text: &Text, g: &Gguf) -> Result<Vec<String>, String> {
    let wide = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<f64>>();
    let n_vocab = m.s.n_vocab;
    // what each list has beyond its first tokens, at each place
    let mut lists = LISTS.iter().filter(|n| **n > 0).map(|n| DraftList::new(g, n_vocab, *n)).collect::<Result<Vec<_>, _>>()?;
    let mut more: Vec<Vec<Vec<u32>>> = Vec::new();
    for (i, t) in text.tokens.iter().enumerate() {
        lists.iter_mut().for_each(|l| l.see(*t));
        if i >= text.prompt {
            more.push(lists.iter_mut().map(|l| l.more().0.to_vec()).collect());
        }
    }
    let places = text.tokens.len() - text.prompt - 1;
    let lines = Mutex::new(vec![String::new(); places]);
    let work = |worker: usize| -> Result<(), String> {
        let mut block = Drafter::new(m, Rounding::None)?;
        for place in (worker..places).step_by(AT_ONCE) {
            let at = text.prompt + place;
            // the first token has no output before it, so the block never sees it
            for i in block.len() + 1..at {
                block.see(text.tokens[i], &wide(&text.heads[i - 1]));
            }
            let held = block.len();
            let mut known: HashMap<Vec<u32>, Draft> = HashMap::new();
            let mut line = format!("{{\"name\":{:?},\"temp\":{},\"place\":{place},\"token\":{}", text.name, text.temp, text.tokens[at]);
            line += &format!(",\"reasoning\":{}", place < text.reasoning);
            for (li, &first) in LISTS.iter().enumerate() {
                let (mut path, mut out) = (Vec::new(), Vec::new());
                let more = more[place].get(li).map_or(&[][..], Vec::as_slice);
                block.truncate(held);
                for d in 0..DEPTH {
                    let token = path.last().copied().unwrap_or(text.tokens[at]);
                    if !known.contains_key(&path) {
                        // the rows of the guesses before this one, if another list's path had them last
                        block.truncate(held);
                        for k in 0..d {
                            let before = if k == 0 { wide(&text.heads[at - 1]) } else { known[&path[..k - 1].to_vec()].out.clone() };
                            block.see(if k == 0 { text.tokens[at] } else { path[k - 1] }, &before);
                        }
                        let before = if d == 0 { wide(&text.heads[at - 1]) } else { known[&path[..d - 1].to_vec()].out.clone() };
                        let made = block.draft(token, &before);
                        known.insert(path.clone(), made);
                    }
                    let made = &known[&path];
                    let (t, share, lead) = choose(&made.logits, if first == 0 { n_vocab } else { first }, more);
                    // the chance the trunk gives the guess, known where the text went along with those before it
                    let followed = path.iter().zip(&text.tokens[at + 1..]).all(|(a, b)| a == b);
                    let p = text.next.get(place + 1 + d).filter(|_| followed).map_or(-1.0, |n| n.iter().find(|c| c.0 == t).map_or(0.0, |c| c.1));
                    out.push(format!("[{t},{share:.4},{lead:.3},{p:.5}]"));
                    path.push(t);
                }
                line += &format!(",\"{first}\":[{}]", out.join(","));
            }
            let used: Vec<String> = known.iter().filter(|(path, _)| path.is_empty()).map(|(_, d)| format!("{:?}", d.experts)).collect();
            line += &format!(",\"experts\":{}}}", used.join(","));
            lines.lock().unwrap()[place] = line;
            block.truncate(held);
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..AT_ONCE)
            .map(|w| {
                s.spawn({
                    let work = &work;
                    move || work(w)
                })
            })
            .collect();
        all.into_iter().try_for_each(|t| t.join().map_err(|_| "a worker of the probe failed".to_string())?)
    })?;
    Ok(lines.into_inner().unwrap())
}

/// `nano-draft-probe <model> <draft block> <requests> <out>`. `requests`: a JSON list of {name, temp, seed, n, think, body}, `body` as for the
/// server and `temp` left out for the model's own sampling, `think` the most tokens of reasoning. `out` gets a line per token of the replies; the replies go to
/// `<out>.txt`.
pub fn probe_nano_draft(model: &str, draft: &str, requests: &str, out: &str, room: Room) -> Result<(), String> {
    let (g, gd) = (Gguf::open(Path::new(model))?, Gguf::open(Path::new(draft))?);
    let (m, md) = (Weights::open(&g)?, Nano::new(&gd)?);
    let Weights::Nano(nano) = &m else { return Err("only for Mistral 5 Nano".into()) };
    let tok = Tokenizer::from_gguf(&g)?;
    let read = std::fs::read_to_string(requests).map_err(|e| format!("{requests}: {e}"))?;
    let requests = Json::parse(&read)?;
    let create = |p: &str| std::fs::File::create(p).map_err(|e| format!("{p}: {e}"));
    let (mut file, mut replies) = (create(out)?, create(&format!("{out}.txt"))?);
    let mut fwd = match room {
        Room::Slots(slots) => NanoForward::new(nano, None, 8192, slots, None)?,
        Room::Bytes(budget) => NanoForward::new_elastic(nano, None, 8192, budget, None)?,
    };
    for request in requests.as_array().ok_or("the requests are not a list")? {
        let start = Instant::now();
        let text = write_text(&mut fwd, &m, &tok, &g, request)?;
        let written = start.elapsed().as_secs_f64();
        let words: Vec<u8> = text.tokens[text.prompt..].iter().flat_map(|t| tok.piece(*t)).collect();
        writeln!(replies, "=== {} at {}\n{}\n", text.name, text.temp, String::from_utf8_lossy(&words)).map_err(|e| e.to_string())?;
        for line in probe(&md, &text, &g)? {
            writeln!(file, "{line}").map_err(|e| e.to_string())?;
        }
        let (n, r) = (text.tokens.len() - text.prompt, text.reasoning);
        println!(
            "{} at {}: prompt {}, reply {n} tokens, {r} of them reasoning; {written:.1} s to write, {:.1} s to guess",
            text.name,
            text.temp,
            text.prompt,
            start.elapsed().as_secs_f64() - written
        );
    }
    Ok(())
}
