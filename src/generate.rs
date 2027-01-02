//! Text generation at temperature 0 on the GPU, and the comparison of its text with another engine's.

use crate::forward::Forward;
use crate::gguf::{Gguf, Value};
use crate::models::{CardOpts, Room, Weights};
use crate::sample::{SampleOpts, Sampler};
use crate::template::{Chat, Message, Role};
use crate::tokenizer::Tokenizer;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// The largest logit and the runner-up: (id, logit) each. Of equal logits the lower id wins, as in llama.cpp's greedy sampler.
pub fn top2(logits: &[f32]) -> ((u32, f32), (u32, f32)) {
    let (mut a, mut b) = ((0u32, f32::NEG_INFINITY), (0u32, f32::NEG_INFINITY));
    for (i, &l) in logits.iter().enumerate() {
        if l > a.1 {
            b = a;
            a = (i as u32, l);
        } else if l > b.1 {
            b = (i as u32, l);
        }
    }
    (a, b)
}

/// Tokens that end a generation: the model's EOS and the end-of-turn tokens llama.cpp also stops at.
pub fn end_tokens(g: &Gguf, tok: &Tokenizer) -> Vec<u32> {
    let mut end: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]
        .iter()
        .filter_map(|k| g.meta.get(*k).and_then(Value::as_u64).map(|v| v as u32))
        .collect();
    for name in [&b"<|im_end|>"[..], b"<|endoftext|>"] {
        if let Some(id) = tok.tokens.iter().position(|t| t == name) {
            end.push(id as u32);
        }
    }
    end.sort();
    end.dedup();
    end
}

/// One generated token, for the trace file.
struct Pick {
    id: u32,
    margin: f32,
    second: u32,
}

/// Writes the continuation of a prompt to stdout. `trace`: a file with one line per token: id, the logit margin
/// over the runner-up, the runner-up's id, and the token's text.
/// `draft`: tokens the draft block proposes per round, 0 for none. The trunk still checks them one at a time,
/// so this counts how many it would accept and does not make the run faster.
/// `verify`: run the drafted tokens through the trunk before it is known whether they hold, and take back the
/// ones that do not, as a step that checks them all at once will have to.
/// `draft_model`: the draft block's file, for a model that has it apart.
pub fn generate(
    model_path: &str,
    prompt_path: &str,
    n_predict: usize,
    n_slots: usize,
    trace: Option<&str>,
    draft: usize,
    verify: bool,
    pin: bool,
    draft_vocab: usize,
    draft_model: Option<&str>,
) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Weights::open(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let text = std::fs::read(prompt_path).map_err(|e| format!("{prompt_path}: {e}"))?;
    let prompt = tok.tokenize(&text, true, true);
    if prompt.is_empty() {
        return Err("the prompt has no tokens".into());
    }
    let end = end_tokens(&g, &tok);
    let block = draft_model.filter(|_| draft > 0).map(|path| Gguf::open(Path::new(path))).transpose()?;
    let mut fwd = m.on_card(&CardOpts { n_ctx: prompt.len() + n_predict, room: Room::Slots(n_slots), pin, draft: block.as_ref(), encoder: None })?;
    if draft > 0 {
        fwd.load_draft(prompt.len() + n_predict + draft, draft_vocab)?;
    }

    let start = Instant::now();
    let (last, body) = prompt.split_last().expect("not empty, checked above");
    for chunk in body.chunks(fwd.long()) {
        fwd.read(chunk)?;
    }
    let mut logits = fwd.step(*last, true)?.logits.expect("the step was asked for them");
    let t_prompt = start.elapsed().as_secs_f64();
    fwd.gpu().reset_profile();

    let start = Instant::now();
    let mut picks = Vec::new();
    let mut out = std::io::stdout().lock();
    // the draft of the current round, how many of its tokens matched so far, and the totals
    let (mut drafted, mut matched): (Vec<u32>, usize) = (Vec::new(), 0);
    let (mut rounds, mut n_drafted, mut n_accepted) = (0usize, 0usize, 0usize);
    let (mut t_draft, mut t_verify) = (0.0, 0.0);
    while verify && draft > 0 && picks.len() < n_predict {
        let (a, b) = top2(&logits);
        picks.push(Pick { id: a.0, margin: a.1 - b.1, second: b.0 });
        if end.contains(&a.0) {
            break;
        }
        out.write_all(&tok.piece(a.0)).and_then(|_| out.flush()).map_err(|e| e.to_string())?;
        if picks.len() == n_predict {
            break;
        }
        let t = Instant::now();
        drafted = fwd.draft(a.0, draft.min(n_predict - picks.len()))?;
        t_draft += t.elapsed().as_secs_f64();
        rounds += 1;
        n_drafted += drafted.len();
        // the sampled token and every drafted one go through the trunk in one step
        let mut batch = vec![a.0];
        batch.extend(&drafted);
        let t = Instant::now();
        let mut outs = fwd.step_batch(&batch, true)?;
        t_verify += t.elapsed().as_secs_f64();
        // a drafted token holds if the trunk chose it after the token before
        matched = 0;
        while matched < drafted.len() && top2(&outs[matched]).0 .0 == drafted[matched] {
            matched += 1;
        }
        fwd.rollback(drafted.len() - matched)?;
        n_accepted += matched;
        let mut ended = false;
        for i in 0..matched {
            let (a, b) = top2(&outs[i]);
            picks.push(Pick { id: a.0, margin: a.1 - b.1, second: b.0 });
            if end.contains(&a.0) {
                ended = true;
                break;
            }
            out.write_all(&tok.piece(a.0)).and_then(|_| out.flush()).map_err(|e| e.to_string())?;
        }
        if ended {
            break;
        }
        logits = outs.swap_remove(matched);
    }
    for i in 0..if verify && draft > 0 { 0 } else { n_predict } {
        let (a, b) = top2(&logits);
        picks.push(Pick { id: a.0, margin: a.1 - b.1, second: b.0 });
        if end.contains(&a.0) {
            break;
        }
        if draft > 0 {
            if matched < drafted.len() && drafted[matched] == a.0 {
                // a verify step would have accepted this token; the round goes on
                matched += 1;
                n_accepted += 1;
            } else {
                let t = Instant::now();
                drafted = fwd.draft(a.0, draft)?;
                t_draft += t.elapsed().as_secs_f64();
                matched = 0;
                rounds += 1;
                n_drafted += drafted.len();
            }
        }
        out.write_all(&tok.piece(a.0)).and_then(|_| out.flush()).map_err(|e| e.to_string())?;
        if i + 1 < n_predict {
            logits = fwd.step(a.0, true)?.logits.expect("the step was asked for them");
        }
    }
    let t_gen = start.elapsed().as_secs_f64();
    writeln!(out).map_err(|e| e.to_string())?;
    eprintln!(
        "prompt: {} tokens, {:.1} tokens/s; generated: {} tokens, {:.1} tokens/s",
        prompt.len(),
        prompt.len() as f64 / t_prompt,
        picks.len(),
        picks.len() as f64 / t_gen
    );
    if rounds > 0 {
        eprintln!(
            "draft depth {draft}: {rounds} rounds, {n_accepted} of {n_drafted} drafted tokens accepted ({:.1}%), {:.2} tokens per round; per round {:.1} ms: draft {:.1}, trunk step {:.1}",
            100.0 * n_accepted as f64 / n_drafted as f64,
            picks.len() as f64 / rounds as f64,
            1e3 * t_gen / rounds as f64,
            1e3 * t_draft / rounds as f64,
            1e3 * t_verify / rounds as f64
        );
    }
    fwd.gpu().take_profile(rounds.max(1) as f64);
    if let Some(path) = trace {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?);
        for p in &picks {
            let piece = String::from_utf8_lossy(&tok.piece(p.id)).escape_debug().to_string();
            let second = String::from_utf8_lossy(&tok.piece(p.second)).escape_debug().to_string();
            writeln!(f, "{}\t{:.4}\t{}\t{piece}\t{second}", p.id, p.margin, p.second).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Compares a trace from `generate` with the text another engine wrote for the same prompt.
/// Reports the first token where the texts part, and how close the engine's choice was there.
/// The comparison is by text, so a runner-up that also fits the other text hides a parting: when the
/// other engine took neither token at the mismatch, the last such token before it is reported too.
pub fn same_text(model_path: &str, trace_path: &str, other_path: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let tok = Tokenizer::from_gguf(&g)?;
    let end = end_tokens(&g, &tok);
    let trace = std::fs::read_to_string(trace_path).map_err(|e| format!("{trace_path}: {e}"))?;
    let other = std::fs::read(other_path).map_err(|e| format!("{other_path}: {e}"))?;
    let mut at = 0;
    let mut n = 0;
    let mut tightest = f32::INFINITY;
    // last token whose runner-up also fits the other text: index, margin, both pieces
    let mut hidden: Option<(usize, f32, Vec<u8>, Vec<u8>)> = None;
    for line in trace.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (id, margin, second): (usize, f32, usize) = match f.as_slice() {
            [id, margin, second, ..] => {
                (id.parse().map_err(|_| "bad trace line")?, margin.parse().map_err(|_| "bad trace line")?, second.parse().map_err(|_| "bad trace line")?)
            }
            _ => return Err("bad trace line".into()),
        };
        if end.contains(&(id as u32)) {
            break;
        }
        let (piece, runner_up) = (tok.piece(id as u32), tok.piece(second as u32));
        if !other[at..].starts_with(&piece) {
            let rest = &other[at..];
            // an end token prints nothing, so text that stops here is the other engine ending its turn
            let took_second =
                rest.iter().all(|b| b.is_ascii_whitespace()) && end.contains(&(second as u32)) || !runner_up.is_empty() && rest.starts_with(&runner_up);
            let theirs = if took_second {
                "the other engine took the engine's runner-up"
            } else {
                "the other engine took neither the engine's choice nor its runner-up"
            };
            println!("same text for {n} tokens; tightest margin on the way {tightest:.4}");
            println!(
                "token {n} differs: the engine chose {:?} with a logit margin of {margin:.4} over {:?}; {theirs}",
                String::from_utf8_lossy(&piece),
                String::from_utf8_lossy(&runner_up)
            );
            println!("the other text goes on: {:?}", String::from_utf8_lossy(&rest[..rest.len().min(60)]));
            if let (false, Some((i, m, p, r))) = (took_second, &hidden) {
                println!("the texts may have parted at token {i}, {} before: the runner-up {:?} fits the other text as well as the engine's {:?}, logit margin {m:.4}",
                    n - i, String::from_utf8_lossy(r), String::from_utf8_lossy(p));
            }
            return Ok(());
        }
        if runner_up != piece && !runner_up.is_empty() && other[at..].starts_with(&runner_up) {
            hidden = Some((n, margin, piece.to_vec(), runner_up.to_vec()));
        }
        at += piece.len();
        n += 1;
        tightest = tightest.min(margin);
    }
    let rest = &other[at..];
    if rest.iter().all(|b| b.is_ascii_whitespace()) {
        println!("same text: all {n} tokens; tightest margin {tightest:.4}");
    } else {
        println!("same text for all {n} tokens of the trace; the other text is longer by {} bytes", rest.len());
    }
    Ok(())
}

/// One request of a conversation: what was generated and how.
pub struct Reply {
    /// every token chosen, the end token included if one came
    pub tokens: Vec<u32>,
    pub ended: bool,
    /// `on` asked for the end
    pub stopped: bool,
    pub seconds: f64,
    pub drafted: usize,
    pub accepted: usize,
}

/// What `feed` did with a prompt.
pub struct Fed {
    /// after the prompt's last token
    pub logits: Vec<f32>,
    /// tokens of the prompt the trunk held already
    pub keep: usize,
    /// tokens the prompt and the trunk's began with alike, and how many the trunk held
    pub same: usize,
    pub held: usize,
}

/// Makes the trunk hold `prompt`, and `ctx` with it. The trunk keeps the tokens it holds that the prompt starts
/// with, if it can take back the others: a template that trims the last answer changes its last tokens.
/// `go_on` is asked now and then while the prompt is read; if it says false the reading ends there, the trunk
/// and `ctx` hold what was read, and there is no result.
pub fn feed(fwd: &mut dyn Forward, ctx: &mut Vec<u32>, prompt: &[u32], go_on: &mut dyn FnMut() -> bool) -> Result<Option<Fed>, String> {
    let held = ctx.len();
    let same = ctx.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let keep = if same < prompt.len() && held - same <= fwd.undo() { same } else { 0 };
    if keep > 0 {
        fwd.rollback(held - keep)?;
        ctx.truncate(keep);
    } else {
        fwd.reset()?;
        ctx.clear();
    }
    let (last, body) = prompt[keep..].split_last().ok_or("empty prompt")?;
    // wide steps: the same values as steps of `T_MAX` tokens, and none of their tokens can be taken back
    let per_step = fwd.long();
    for (i, chunk) in body.chunks(per_step).enumerate() {
        if i > 0 && !go_on() {
            return Ok(None);
        }
        fwd.read(chunk)?;
        ctx.extend(chunk);
    }
    let logits = fwd.step(*last, true)?.logits.expect("the step was asked for them");
    ctx.push(*last);
    Ok(Some(Fed { logits, keep, same, held }))
}

/// A limit for the reasoning at the start of a reply, as llama.cpp's reasoning budget: after `tokens` tokens of
/// it the next token is `end`, the token that ends the reasoning, whatever the model would choose.
pub struct Budget<'a> {
    /// the token a reply with reasoning begins with; None if it begins inside the reasoning
    pub start: Option<u32>,
    pub end: u32,
    pub tokens: usize,
    /// True if the bytes of these tokens end inside a character. Then the end waits, for a few tokens at most.
    pub open: &'a dyn Fn(&[u32]) -> bool,
    /// Tokens the reasoning gets before `end` once the budget is spent (llama.cpp's reasoning_budget_message).
    pub message: Vec<u32>,
    /// How many of `message` and `end` the reply has got so far.
    pub at: std::cell::Cell<usize>,
}

impl Budget<'_> {
    /// Tokens the end waits for a character to be whole.
    const WAIT: usize = 4;

    /// True if the reply so far, `before` then `more`, is all reasoning and has used the budget.
    fn spent(&self, before: &[u32], more: &[u32]) -> bool {
        let n = before.len() + more.len();
        if self.start.is_some() && before.first().or(more.first()).copied() != self.start {
            return false;
        }
        if n < self.tokens || before.contains(&self.end) || more.contains(&self.end) {
            return false;
        }
        let tail: Vec<u32> = before.iter().chain(more).skip(n.saturating_sub(Self::WAIT)).copied().collect();
        n >= self.tokens + Self::WAIT || !(self.open)(&tail)
    }

    /// The token the reply must take after `before` then `more`, if any: the message, then the end. Every
    /// token this gives must go into the reply, in order.
    fn force(&self, before: &[u32], more: &[u32]) -> Option<u32> {
        let at = self.at.get();
        if at > self.message.len() || (at == 0 && !self.spent(before, more)) {
            return None;
        }
        self.at.set(at + 1);
        Some(self.message.get(at).copied().unwrap_or(self.end))
    }
}

/// The most tokens a round drafts: a step takes the token before them too.
pub const DRAFT_MAX: usize = crate::hip::T_MAX - 1;

/// Decoding after a prompt whose last logits are `logits`, with draft and verify if `draft` is not 0.
/// `ctx` gets every token the trunk has taken; on return the trunk holds exactly `ctx`.
/// `on` gets the tokens as they become final, each once, and ends the reply by returning false.
/// `think`: the reply has reasoning at its start, which gets a budget.
pub fn reply(
    fwd: &mut dyn Forward,
    mut logits: Vec<f32>,
    n_predict: usize,
    draft: usize,
    end: &[u32],
    ctx: &mut Vec<u32>,
    sampler: &mut Sampler,
    think: Option<&Budget>,
    on: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<Reply, String> {
    let start = Instant::now();
    // the token at a place is the end of the reasoning, not the sampler's, once the budget is spent
    let pick = |sampler: &mut Sampler, before: &[u32], more: &[u32], logits: &[f32]| match think.and_then(|b| b.force(before, more)) {
        Some(t) => t,
        None => sampler.pick(logits),
    };
    let mut r = Reply { tokens: Vec::new(), ended: false, stopped: false, seconds: 0.0, drafted: 0, accepted: 0 };
    let mut sent = 0;
    // the token the trunk chose where a drafted one did not hold
    let mut chosen: Option<u32> = None;
    // ELBOW_DRAFT_PROBE=N: the reply is made without drafts, and N tokens are drafted after every token of the reply and held against
    // the tokens that came, to see what a window of each depth would have had accepted
    let probe: usize = if draft > 0 { std::env::var("ELBOW_DRAFT_PROBE").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 };
    let draft = if probe > 0 { 0 } else { draft };
    let mut probes: Vec<Vec<u32>> = Vec::new();
    let mut confs: Vec<Vec<[f32; 2]>> = Vec::new();
    if probe > 0 {
        fwd.draft_conf();
    }
    let prompt: Vec<u32> = if probe > 0 { ctx.clone() } else { Vec::new() };
    while r.tokens.len() < n_predict {
        // between rounds the trunk holds exactly `ctx`, so a reply can end here
        if sent < r.tokens.len() {
            if !on(&r.tokens[sent..]) {
                r.stopped = true;
                break;
            }
            sent = r.tokens.len();
        }
        let a = match chosen.take() {
            Some(a) => a,
            None => pick(sampler, &r.tokens, &[], &logits),
        };
        r.tokens.push(a);
        if end.contains(&a) {
            r.ended = true;
            break;
        }
        if r.tokens.len() == n_predict {
            break;
        }
        if draft == 0 {
            if probe > 0 {
                probes.push(fwd.draft(a, probe)?);
                confs.push(fwd.draft_conf());
            }
            logits = fwd.step(a, true)?.logits.expect("the step was asked for them");
            ctx.push(a);
            continue;
        }
        let drafted = fwd.draft(a, draft.min(n_predict - r.tokens.len()))?;
        r.drafted += drafted.len();
        let mut batch = vec![a];
        batch.extend(&drafted);
        let mut outs = fwd.step_batch(&batch, true)?;
        // a drafted token holds if the trunk chooses it after the token before: one choice per position,
        // as without drafts
        let mut matched = 0;
        while matched < drafted.len() && chosen.is_none() {
            let a = pick(sampler, &r.tokens, &drafted[..matched], &outs[matched]);
            if a == drafted[matched] {
                matched += 1;
            } else {
                chosen = Some(a);
            }
        }
        // an end token among the accepted ones ends the reply there
        if let Some(i) = drafted[..matched].iter().position(|t| end.contains(t)) {
            matched = i + 1;
            r.ended = true;
        }
        fwd.rollback(drafted.len() - matched)?;
        r.accepted += matched;
        ctx.push(a);
        ctx.extend(&drafted[..matched]);
        r.tokens.extend(&drafted[..matched]);
        if r.ended {
            break;
        }
        if chosen.is_none() {
            logits = outs.swap_remove(matched);
        }
    }
    if !r.stopped && sent < r.tokens.len() {
        on(&r.tokens[sent..]);
    }
    if probe > 0 {
        // drafts after token i that hold, one after the other, against the tokens after it
        let held: Vec<usize> = probes.iter().enumerate().map(|(i, d)| d.iter().zip(&r.tokens[i + 1..]).take_while(|(a, b)| a == b).count()).collect();
        let n = r.tokens.len();
        let by_depth: Vec<String> = (1..=probe).map(|k| format!("{}", held.iter().filter(|h| **h >= k).count())).collect();
        // rounds of a window of each depth over the same reply: a round takes its token and the drafts that hold
        let rounds: Vec<String> = (0..=probe)
            .map(|depth| {
                let (mut i, mut rounds) = (0, 0);
                while i < n {
                    i += 1 + held.get(i).map_or(0, |h| (*h).min(depth));
                    rounds += 1;
                }
                format!("{rounds}")
            })
            .collect();
        // ELBOW_DRAFT_PROBE_OUT=<file>: a line per reply with the prompt, the reply and the drafts that held, as token ids
        if let Ok(path) = std::env::var("ELBOW_DRAFT_PROBE_OUT") {
            use std::io::Write;
            let line = format!("{{\"prompt\":{prompt:?},\"reply\":{:?},\"held\":{held:?},\"conf\":{confs:?}}}\n", r.tokens);
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .and_then(|mut f| f.write_all(line.as_bytes()))
                .map_err(|e| format!("{path}: {e}"))?;
        }
        println!(
            "draft probe: {n} tokens; places where the first k drafts hold, k from 1: {}; rounds with a window of 0 to {probe}: {}",
            by_depth.join(" "),
            rounds.join(" ")
        );
    }
    r.seconds = start.elapsed().as_secs_f64();
    Ok(r)
}

/// What the model wrote in one turn.
#[derive(Default)]
struct Answer {
    /// empty if it is not to be sent back
    reasoning: String,
    content: String,
}

/// The request of a chat client: the turns so far, with the answers as they are to be sent back. Without `think` the model gets the
/// least reasoning effort it has, which for some is not none.
fn chat_of(efforts: &[&'static str], think: bool, users: &[String], answers: &[Answer]) -> Chat {
    let message = |role, content: &String, reasoning: &str| Message {
        role,
        content: content.clone(),
        images: Vec::new(),
        breaks: Vec::new(),
        reasoning: reasoning.to_string(),
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    let mut messages = Vec::new();
    for (i, user) in users.iter().enumerate() {
        messages.push(message(Role::User, user, ""));
        messages.extend(answers.get(i).map(|a| message(Role::Assistant, &a.content, &a.reasoning)));
    }
    let effort = if think { "high" } else { efforts[efforts.len() - 1] };
    Chat { messages, images: Vec::new(), tools: Vec::new(), effort, preserve_thinking: true, add_generation_prompt: true }
}

/// Device memory the engine takes that is not in its buffers: 810 to 960 MiB measured as the card's
/// use over the desktop's, less `hip::allocated`.
pub const VRAM_NOT_BUFFERS_MIB: usize = 950;

/// Runs conversations as a chat server would: every turn is a request with the whole conversation so far,
/// and the tokens the trunk already holds are not processed again. A conversation file has `think` or
/// `nothink` on its first line, then the user turns, separated by lines that hold only `<<<turn>>>`.
/// `draft_vocab`: see `OnCard::load_draft`. `draft_model`: as for `generate`.
/// `vram`: MiB of device memory the engine may take; then the slots are what fits next to the context so far,
/// and `n_slots` is not used. `give_back`: see `ServeOpts::give_back`.
/// `keep_reasoning`: the answers go back with their reasoning, as the server puts it back for clients that leave it out.
pub fn converse(
    model_path: &str,
    files: &[&str],
    n_predict: usize,
    n_slots: usize,
    draft: usize,
    pin: bool,
    n_ctx: usize,
    vram: Option<usize>,
    give_back: Option<usize>,
    draft_vocab: usize,
    draft_model: Option<&str>,
    keep_reasoning: bool,
    sample: &SampleOpts,
) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let mut sampler = Sampler::from_opts(sample, &g);
    if !sampler.is_greedy() {
        println!("sampling: {}", sampler.describe());
    }
    let m = Weights::open(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let end = end_tokens(&g, &tok);
    let form = m.chat_form(&tok)?;
    let block = draft_model.filter(|_| draft > 0).map(|path| Gguf::open(Path::new(path))).transpose()?;
    let mut fwd = m.on_card(&CardOpts { n_ctx, room: Room::of(vram, n_slots), pin, draft: block.as_ref(), encoder: None })?;
    if let Some(mib) = give_back {
        fwd.share_card(mib << 20)?;
    }
    if draft > 0 {
        fwd.load_draft(n_ctx, draft_vocab)?;
    }
    let mut ctx: Vec<u32> = Vec::new();
    let mut request = 0;
    let (mut all_tokens, mut all_seconds) = (0usize, 0.0f64);
    for file in files {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        let (head, body) = text.split_once('\n').ok_or_else(|| format!("{file}: empty"))?;
        let think = match head.trim() {
            "think" => true,
            "nothink" => false,
            other => return Err(format!("{file}: first line is {other:?}, not think or nothink")),
        };
        let turns: Vec<String> = body.split("\n<<<turn>>>\n").map(|t| t.trim_end_matches('\n').to_string()).collect();
        let name = Path::new(file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let mut answers: Vec<Answer> = Vec::new();
        let (mut conv_tokens, mut conv_seconds, mut conv_drafted, mut conv_accepted, mut conv_steps) = (0usize, 0.0f64, 0usize, 0usize, 0usize);
        for i in 0..turns.len() {
            let chat = chat_of(form.efforts(), think, &turns[..=i], &answers);
            let prompt = tok.tokenize(form.render(&chat).0.as_bytes(), true, true);
            if prompt.len() + n_predict + draft > n_ctx {
                return Err(format!("{file}: turn {} needs more than --ctx={n_ctx} tokens", i + 1));
            }
            let start = Instant::now();
            let undo = fwd.undo();
            let Fed { logits, keep, same, held } = feed(&mut *fwd, &mut ctx, &prompt, &mut || true)?.expect("a result, as nothing stops the read");
            if keep == 0 && i > 0 {
                println!("   the prompt parts from the {held} tokens held after {same}, {} more than can be taken back", (held - same).saturating_sub(undo));
            }
            let t_prompt = start.elapsed().as_secs_f64();

            fwd.gpu().take_profile(1.0);
            let faults = crate::system::process::disk_faults();
            let r = reply(&mut *fwd, logits, n_predict, draft, &end, &mut ctx, &mut sampler, None, &mut |_| true)?;
            // what a client gets: the reasoning and the text after it, without the end token
            let shown = &r.tokens[..r.tokens.len() - r.ended as usize];
            let (reasoning, content) = match form.thinking(&chat) {
                Some(t) if t.start.is_none_or(|s| shown.first() == Some(&s)) => {
                    let inside = &shown[t.start.is_some() as usize..];
                    inside.iter().position(|id| *id == t.end).map_or((inside, &shown[..0]), |p| (&inside[..p], &inside[p + 1..]))
                }
                _ => (&shown[..0], shown),
            };
            let text = |tokens: &[u32]| String::from_utf8_lossy(&tokens.iter().flat_map(|t| tok.piece(*t)).collect::<Vec<u8>>()).into_owned();
            answers.push(Answer { reasoning: if keep_reasoning { text(reasoning) } else { String::new() }, content: text(content) });
            request += 1;
            let steps = r.tokens.len() - r.accepted;
            println!(
                "request {request:2} ({name}): prompt {} tok ({} new, {:.1} s), {} tok at {:.1} t/s, drafted {}, accepted {}, {:.1} ms per round",
                prompt.len(),
                prompt.len() - keep,
                t_prompt,
                r.tokens.len(),
                r.tokens.len() as f64 / r.seconds,
                r.drafted,
                r.accepted,
                1e3 * r.seconds / steps.max(1) as f64
            );
            if !sampler.is_greedy() {
                // FNV-1a over the tokens: two runs wrote the same reply if this is the same
                let hash = r.tokens.iter().flat_map(|t| t.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
                println!("   reply tokens: {hash:016x}");
            }
            if vram.is_some() {
                println!(
                    "   {} slots per layer, {} MiB in device buffers, {} experts copied into the bank so far",
                    fwd.memory().slots(),
                    crate::hip::allocated() >> 20,
                    fwd.memory().banks.uploads()
                );
            }
            let spent = fwd.gpu().spent.get();
            let per = steps.max(1) as f64;
            println!(
                "   per round: {}, outside device calls {:.2} ms, {:.1} reads from disk on page faults",
                crate::hip::CALLS
                    .iter()
                    .zip(spent)
                    .map(|(c, (t, n))| format!("{c} {:.2} ms in {:.0}", 1e3 * t / per, n as f64 / per))
                    .collect::<Vec<_>>()
                    .join(", "),
                1e3 * (r.seconds - spent.iter().map(|s| s.0).sum::<f64>()) / per,
                (crate::system::process::disk_faults() - faults) as f64 / per
            );
            fwd.gpu().take_profile(steps.max(1) as f64);
            conv_tokens += r.tokens.len();
            conv_seconds += r.seconds;
            conv_drafted += r.drafted;
            conv_accepted += r.accepted;
            conv_steps += steps;
        }
        println!(
            "== {name}: {:.1} t/s, {:.2} tokens per step, {:.0}% of drafted tokens accepted",
            conv_tokens as f64 / conv_seconds,
            conv_tokens as f64 / conv_steps.max(1) as f64,
            100.0 * conv_accepted as f64 / conv_drafted.max(1) as f64
        );
        all_tokens += conv_tokens;
        all_seconds += conv_seconds;
    }
    println!("== all: {:.1} t/s", all_tokens as f64 / all_seconds);
    println!("device buffers at the end: {} MiB", crate::hip::allocated() >> 20);
    if fwd.gpu().late_ids.get() > 0 {
        println!("router results that needed a device wait: {}", fwd.gpu().late_ids.get());
    }
    Ok(())
}

#[cfg(test)]
mod budget_tests {
    use super::Budget;

    /// The tokens a reply of `n` places gets from the budget, with 7 where the model chooses.
    fn run(b: &Budget, n: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(b.force(&out, &[]).unwrap_or(7));
        }
        out
    }

    #[test]
    fn the_end_comes_at_the_budget() {
        let b = Budget { start: None, end: 1, tokens: 3, open: &|_| false, message: vec![], at: Default::default() };
        assert_eq!(run(&b, 6), [7, 7, 7, 1, 7, 7]);
    }

    #[test]
    fn the_end_waits_for_a_whole_character() {
        // token 8 opens a character and token 9 closes it
        let open = |t: &[u32]| t.last() == Some(&8);
        let b = Budget { start: None, end: 1, tokens: 2, open: &open, message: vec![], at: Default::default() };
        let mut out = vec![7, 8];
        assert_eq!(b.force(&out, &[]), None);
        out.push(9);
        assert_eq!(b.force(&out, &[]), Some(1));
        // a character that never closes is cut after 4 tokens
        let b = Budget { start: None, end: 1, tokens: 2, open: &|_| true, message: vec![], at: Default::default() };
        assert_eq!(run(&b, 8), [7, 7, 7, 7, 7, 7, 1, 7]);
    }

    #[test]
    fn the_message_comes_before_the_end() {
        let b = Budget { start: None, end: 1, tokens: 2, open: &|_| false, message: vec![4, 5], at: Default::default() };
        assert_eq!(run(&b, 7), [7, 7, 4, 5, 1, 7, 7]);
        // split between tokens before a round and drafted ones
        let b = Budget { start: None, end: 1, tokens: 2, open: &|_| false, message: vec![4, 5], at: Default::default() };
        assert_eq!(b.force(&[7], &[]), None);
        assert_eq!(b.force(&[7], &[7]), Some(4));
        assert_eq!(b.force(&[7], &[7, 4]), Some(5));
        assert_eq!(b.force(&[7, 7, 4, 5], &[]), Some(1));
        assert_eq!(b.force(&[7, 7, 4, 5, 1], &[]), None);
    }

    #[test]
    fn a_budget_for_reasoning_the_reply_opens_itself() {
        let b = Budget { start: Some(8), end: 1, tokens: 2, open: &|_| false, message: vec![], at: Default::default() };
        // no reasoning: no budget
        assert_eq!(b.force(&[], &[]), None);
        assert_eq!(b.force(&[5, 5, 5], &[]), None);
        assert_eq!(b.force(&[], &[8]), None);
        assert_eq!(b.force(&[8], &[5]), Some(1));
    }

    #[test]
    fn reasoning_that_ended_gets_nothing() {
        let b = Budget { start: None, end: 1, tokens: 3, open: &|_| false, message: vec![4], at: Default::default() };
        assert_eq!(b.force(&[7, 1, 7, 7], &[]), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::Step;

    const VOCAB: usize = 50;

    /// A model that is a rule: the token after a text follows from all of it. It drafts right, except that every
    /// third draft is wrong, and holds itself to what `Forward` promises.
    struct Rule {
        held: Vec<u32>,
        undo: usize,
        drafts: usize,
        /// the tokens that were read and stepped, those taken back too
        taken: usize,
    }

    impl Rule {
        fn new() -> Rule {
            Rule { held: Vec::new(), undo: 0, drafts: 0, taken: 0 }
        }

        fn next(text: &[u32]) -> u32 {
            text.iter().fold(7u32, |h, t| h.wrapping_mul(31).wrapping_add(*t)) % VOCAB as u32
        }
    }

    impl Forward for Rule {
        fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String> {
            self.held.push(token);
            self.taken += 1;
            self.undo = 0;
            let logits = want_logits.then(|| (0..VOCAB as u32).map(|t| if t == Rule::next(&self.held) { 1.0 } else { 0.0 }).collect());
            Ok(Step { layers: Vec::new(), head: Vec::new(), logits })
        }

        fn step_batch(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<Vec<f32>>, String> {
            let out = tokens.iter().map(|&t| self.step(t, want_logits).map(|s| s.logits.unwrap_or_default())).collect();
            self.undo = tokens.len() - 1;
            out
        }

        fn long(&self) -> usize {
            4
        }

        fn undo(&self) -> usize {
            self.undo
        }

        fn rollback(&mut self, n: usize) -> Result<(), String> {
            assert!(n <= self.undo);
            self.undo -= n;
            self.held.truncate(self.held.len() - n);
            Ok(())
        }

        fn reset(&mut self) -> Result<(), String> {
            (self.held, self.undo) = (Vec::new(), 0);
            Ok(())
        }

        fn draft(&mut self, token: u32, depth: usize) -> Result<Vec<u32>, String> {
            let mut text = self.held.clone();
            text.push(token);
            let from = text.len();
            for _ in 0..depth {
                self.drafts += 1;
                text.push((Rule::next(&text) + u32::from(self.drafts.is_multiple_of(3))) % VOCAB as u32);
            }
            Ok(text.split_off(from))
        }
    }

    fn run(m: &mut Rule, ctx: &mut Vec<u32>, prompt: &[u32], n: usize, draft: usize, end: &[u32]) -> Reply {
        let fed = feed(m, ctx, prompt, &mut || true).unwrap().unwrap();
        let r = reply(m, fed.logits, n, draft, end, ctx, &mut Sampler::greedy(), None, &mut |_| true).unwrap();
        assert_eq!(&m.held, ctx, "the trunk holds what `ctx` says");
        r
    }

    #[test]
    fn drafts_do_not_change_a_reply() {
        let prompt: Vec<u32> = (0..11).collect();
        let plain = run(&mut Rule::new(), &mut Vec::new(), &prompt, 100, 0, &[]).tokens;
        for draft in 1..=3 {
            let r = run(&mut Rule::new(), &mut Vec::new(), &prompt, 100, draft, &[]);
            assert_eq!(r.tokens, plain);
            assert!(r.accepted > 0 && r.accepted < r.drafted);
        }
    }

    #[test]
    fn an_end_token_ends_a_reply_also_among_drafts() {
        let plain = run(&mut Rule::new(), &mut Vec::new(), &[1, 2, 3], 60, 0, &[]).tokens;
        for end in plain.iter().copied() {
            let at = plain.iter().position(|t| *t == end).unwrap();
            let r = run(&mut Rule::new(), &mut Vec::new(), &[1, 2, 3], 60, 3, &[end]);
            assert_eq!((r.tokens.as_slice(), r.ended), (&plain[..=at], true));
        }
    }

    #[test]
    fn a_prompt_that_goes_on_is_not_read_again() {
        let (mut m, mut ctx) = (Rule::new(), Vec::new());
        let r = run(&mut m, &mut ctx, &[5, 6, 7, 8, 9], 20, 3, &[]);
        let (mut prompt, before) = (ctx.clone(), m.taken);
        prompt.extend([1, 2, 3]);
        let fed = feed(&mut m, &mut ctx, &prompt, &mut || true).unwrap().unwrap();
        assert_eq!((fed.keep, m.taken - before), (prompt.len() - 3, 3));
        assert_eq!(r.tokens.len(), 20);
        // one that parts from it early is read from the start
        let fed = feed(&mut m, &mut ctx, &[5, 6, 1], &mut || true).unwrap().unwrap();
        assert_eq!((fed.keep, fed.same, m.held.as_slice()), (0, 2, &[5, 6, 1][..]));
    }
}

#[cfg(test)]
mod converse_tests {
    use super::{chat_of, Answer};
    use crate::qwen4::chat::{render, EFFORTS};

    #[test]
    fn prompts_of_a_conversation() {
        let (users, answers) = (["Hi\nyou".to_string(), "Go on".to_string()], [Answer { content: "\n\nHello. ".to_string(), ..Answer::default() }]);
        let turns = "<|im_start|>user\nHi\nyou<|im_end|>\n<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n<|im_start|>user\nGo on<|im_end|>\n<|im_start|>assistant\n<think>";
        for (think, effort, end) in [(true, "high", ""), (false, "off", "</think>")] {
            let want = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n{turns}{end}");
            assert_eq!(render(&chat_of(&EFFORTS, think, &users, &answers)).0, want);
        }
        let kept = [Answer { reasoning: "A greeting.".to_string(), content: "Hello.".to_string() }];
        assert!(render(&chat_of(&EFFORTS, true, &users, &kept)).0.contains("<think>A greeting.</think>Hello.<|im_end|>"));
    }
}
