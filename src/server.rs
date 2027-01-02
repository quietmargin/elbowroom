//! The chat server: `/v1/chat/completions` with and without `stream`, `/v1/models` and `/health`, on 127.0.0.1.
//! One connection at a time and one request per connection: while a reply is written, the next client waits.

use crate::chat_form::ChatForm;
use crate::forward::{Forward, Kept, OnCard, ROW};
use crate::generate::{end_tokens, feed, reply, Budget, Fed};
use crate::gguf::Gguf;
use crate::image::{Prepare, Rgb};
use crate::json::{obj, Json};
use crate::models::{CardOpts, Room, Weights};
use crate::output::Part;
use crate::reasoning::Replies;
use crate::sample::{SampleOpts, Sampler};
use crate::saved::{usable, Shelf, Text, LEAST};
use crate::template::Chat;
use crate::tokenizer::Tokenizer;
use std::cell::RefCell;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct ServeOpts {
    pub port: u16,
    /// the model name the server answers to
    /// None: the model's own, `Weights::name`
    pub name: Option<String>,
    pub n_slots: usize,
    pub draft: usize,
    pub pin: bool,
    pub n_ctx: usize,
    /// MiB of card memory the engine may take; then `n_slots` is not used and the slots are what fits
    pub vram: Option<usize>,
    /// with `vram`: MiB kept free for other programs, for which the engine gives card memory back; None: it does not
    pub give_back: Option<usize>,
    pub draft_vocab: usize,
    /// the file of the draft block, for a model that has it apart
    pub draft_model: Option<String>,
    pub sample: SampleOpts,
    /// the file of the image encoder; without it a message with an image is refused
    pub mmproj: Option<String>,
    /// the most copies of the carried state the server keeps, see `Copies`; 0 for none
    pub copies: usize,
    /// MiB of RAM for conversations that wait while the card holds another one, see `Shelf`; 0 for none
    pub saved: usize,
    /// the most tokens of a prompt read at a time, see `READ_LEAST`
    pub read: Option<usize>,
    /// text the reasoning gets before its end when a request's budget is spent, unless the request has its own
    pub budget_message: String,
    /// the reasoning effort of a request that names none, one of `ChatForm::efforts`
    pub effort: String,
    /// a short reply that nobody sees before the first request, see `warm_up`
    pub warm_up: bool,
    /// reasoning that a client leaves out of older replies is put back where that saves reading, see `Replies`
    pub keep_reasoning: bool,
}

/// Tokens of a prompt between two kept copies while it is read.
const COPY_EVERY: usize = 4096;
/// The last messages of a prompt at whose starts a copy is kept: a client may change any of them in the next
/// request (a note taken off again, the reasoning of an older reply left out).
const COPY_MESSAGES: usize = 8;
/// The least `--read` may be: an image is read whole, and the largest has this many rows.
const READ_LEAST: usize = 4096;
/// The newest copies, which are not given up for older ones.
const COPY_NEWEST: usize = COPY_MESSAGES + 2;

/// Copies of the trunk's carried state at places of what it holds, in order. A prompt that leaves what is held
/// before its end, further back than the last step, goes on from the nearest copy before that place.
struct Copies {
    kept: Vec<Rc<Kept>>,
    most: usize,
}

impl Copies {
    /// The trunk holds `n` tokens of the old ones: the copies past them are of no use.
    fn cut(&mut self, n: usize) {
        self.kept.retain(|k| k.n() <= n);
    }

    /// A copy of the trunk as it is. When there are too many, the one that leaves the smallest gap goes, of the
    /// older ones if there are more than the `COPY_NEWEST` newest, and never one of the last two.
    fn add(&mut self, fwd: &dyn Forward) -> Result<(), String> {
        if self.most > 0 {
            self.put(fwd.keep()?);
        }
        Ok(())
    }

    /// `add` for a copy that was made before, past the newest one.
    fn put(&mut self, kept: Kept) {
        self.kept.retain(|k| k.n() < kept.n());
        self.kept.push(Rc::new(kept));
        while self.kept.len() > self.most.max(2) {
            let gap = |i: usize| self.kept[i + 1].n() - if i == 0 { 0 } else { self.kept[i - 1].n() };
            let older = self.kept.len().saturating_sub(COPY_NEWEST);
            let i = (0..if older > 0 { older } else { self.kept.len() - 2 }).min_by_key(|&i| gap(i)).expect("there are more than two copies");
            self.kept.remove(i);
        }
    }
}

/// Reasoning is put back only if this part of the context, or what the request allows, stays free for the reply.
const REPLY_ROOM: usize = 8;

const MAX_HEAD: usize = 64 << 10;
const MAX_BODY: usize = 512 << 20;

/// In `Engine::ctx` a row of an image is `ROW`, the image's number in the session, and the row in these bits.
const ROW_BITS: u32 = 13;

fn row_id(number: u32, row: usize) -> u32 {
    ROW | number << ROW_BITS | row as u32
}

/// An image the trunk holds, or is about to.
struct Picture {
    /// unique among the images that the trunk and the conversations that wait hold
    number: u32,
    /// the file as it was sent: two images are the same if these are
    file: Vec<u8>,
    /// the grid, in columns and rows of cells
    nx: usize,
    ny: usize,
    /// the rows it is for the model
    n: usize,
    /// what the encoder made of it, [n][n_embd], once it has: an image the trunk must read again, from a
    /// kept copy or from the start, is not encoded again
    rows: RefCell<Option<Rc<Vec<f32>>>>,
}

/// What the server reads images with.
struct Eye {
    prep: Box<dyn Prepare>,
    /// the images the trunk holds, and those of the conversations that wait
    held: Vec<Picture>,
}

/// Makes the trunk hold `prompt`, and `ctx` with it, as `generate::feed`; a prompt may have rows of images
/// (`row_id`), of which `pictures` has every one and `decoded` the pixels of those not in `eye.held`.
/// An image is read whole or not at all, and all images that must be read are encoded in one load of the
/// encoder.
/// Copies of the carried state are kept at `marks` (places in the prompt, text, rising), every `COPY_EVERY`
/// tokens and before the prompt's last token.
/// Returns also the images encoded, the seconds that took, and the place of the copy the reading went on from.
fn feed_pictures(
    fwd: &mut dyn OnCard,
    ctx: &mut Vec<u32>,
    copies: &mut Copies,
    prompt: &[u32],
    marks: &[usize],
    eye: Option<&Eye>,
    pictures: &[Picture],
    decoded: &[(u32, Rgb)],
    go_on: &mut dyn FnMut() -> bool,
) -> Result<Option<(Fed, usize, f64, Option<usize>)>, String> {
    let held = ctx.len();
    let same = ctx.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let (last, _) = prompt.split_last().filter(|(t, _)| **t & ROW == 0).ok_or("a prompt must end with text")?;
    let mut keep = if same < prompt.len() && held - same <= fwd.undo() { same } else { 0 };
    let mut from_copy = None;
    if keep > 0 {
        fwd.rollback(held - keep)?;
    } else if let Some(k) = usable(&copies.kept, same, prompt.len()) {
        fwd.restore(k)?;
        keep = k.n();
        from_copy = Some(keep);
    } else {
        fwd.reset()?;
    }
    ctx.truncate(keep);
    copies.cut(keep);
    let body = &prompt[keep..prompt.len() - 1];
    let of = |id: u32| pictures.iter().find(|p| p.number == (id & !ROW) >> ROW_BITS).ok_or("a row of an image that is not known");

    // the images to read: the rows of those encoded before, the others encoded together
    let mut rows: Vec<(u32, Rc<Vec<f32>>)> = Vec::new();
    let mut seconds = 0.0;
    let new: Vec<&Picture> = body.iter().filter(|t| **t & ROW != 0 && **t & ((1 << ROW_BITS) - 1) == 0).map(|t| of(*t)).collect::<Result<_, _>>()?;
    let mut fresh: Vec<&Picture> = Vec::new();
    // ELBOW_ROWS_AGAIN: no rows are taken from before, for a check
    let again = std::env::var_os("ELBOW_ROWS_AGAIN").is_some();
    for p in &new {
        if rows.iter().any(|(n, _)| *n == p.number) || fresh.iter().any(|f| f.number == p.number) {
            continue;
        }
        match p.rows.borrow().clone().filter(|_| !again) {
            Some(r) => rows.push((p.number, r)),
            None => fresh.push(p),
        }
    }
    let encoded = fresh.len();
    if !fresh.is_empty() {
        let eye = eye.ok_or("no image encoder")?;
        let start = Instant::now();
        let mut px = Vec::with_capacity(fresh.len());
        for p in &fresh {
            let (w, h) = (p.nx * eye.prep.cell(), p.ny * eye.prep.cell());
            let ready = match decoded.iter().find(|(n, _)| *n == p.number) {
                Some((_, img)) => eye.prep.pixels(img, w, h),
                // the trunk held it, and must read it again
                None => eye.prep.pixels(&eye.prep.decode(&p.file)?, w, h),
            };
            px.push((ready, w, h));
        }
        let out = fwd.encode(&px)?;
        for (p, o) in fresh.iter().zip(out) {
            let r = Rc::new(o);
            *p.rows.borrow_mut() = Some(r.clone());
            rows.push((p.number, r));
        }
        seconds = start.elapsed().as_secs_f64();
    }

    let per_step = fwd.long();
    let mut at = 0;
    let mut copied = copies.kept.last().map_or(0, |k| k.n());
    while at < body.len() {
        if at > 0 && !go_on() {
            return Ok(None);
        }
        if at > 0 && (keep + at - copied >= COPY_EVERY || marks.contains(&(keep + at))) {
            copies.add(fwd)?;
            copied = keep + at;
        }
        let n = if body[at] & ROW != 0 {
            let p = of(body[at])?;
            let n = p.n;
            let r = &rows.iter().find(|(n, _)| *n == p.number).ok_or("an image was not encoded")?.1;
            if at + n > body.len() || body[at] & ((1 << ROW_BITS) - 1) != 0 {
                return Err("part of an image in a prompt".into());
            }
            fwd.read_image(r, p.nx, p.ny)?;
            n
        } else {
            let n = body[at..].iter().take(per_step).take_while(|t| **t & ROW == 0).count();
            let inside = marks.iter().filter(|m| copies.most > 0 && (keep + at + 1..keep + at + n).contains(m)).map(|m| m - keep - at);
            for k in fwd.read_keeping(&body[at..at + n], &inside.collect::<Vec<_>>())? {
                copied = k.n();
                copies.put(k);
            }
            n
        };
        ctx.extend(&body[at..at + n]);
        at += n;
    }
    if !body.is_empty() || copies.kept.last().is_none_or(|k| k.n() != keep) {
        copies.add(fwd)?;
    }
    let logits = fwd.step(*last, true)?.logits.expect("the step was asked for them");
    ctx.push(*last);
    Ok(Some((Fed { logits, keep, same, held }, encoded, seconds, from_copy)))
}

/// Where `prompt` leaves what the trunk holds, for the log: nothing if the trunk holds nothing.
/// `undo` is how many of the last tokens held the trunk can take back.
fn first_difference(tok: &Tokenizer, held: &[u32], prompt: &[u32], undo: usize) -> Option<String> {
    if held.is_empty() {
        return None;
    }
    let same = held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if same == prompt.len() {
        return Some(format!(
            "it is the start of the {} tokens held, to their token {same}, and the trunk does not go back to the end of a prompt",
            held.len()
        ));
    }
    // a little before the place and after it, an image's rows as one mark
    let show = |ids: &[u32]| {
        let mut out = Vec::new();
        let mut last_image = None;
        for &id in &ids[same.saturating_sub(12)..ids.len().min(same + 24)] {
            if id & ROW != 0 {
                let number = (id & !ROW) >> ROW_BITS;
                if last_image != Some(number) {
                    out.extend(format!("[image {number}, from row {}]", id & ((1 << ROW_BITS) - 1)).bytes());
                }
                last_image = Some(number);
            } else {
                out.extend(tok.piece(id));
                last_image = None;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    };
    let kind = |ids: &[u32]| match ids.get(same) {
        None => "its end",
        Some(id) if id & ROW != 0 => "a row of an image",
        Some(_) => "text",
    };
    Some(format!(
        "the first {same} tokens are the same; there the trunk holds {} ({} more tokens, {undo} can be taken back) and the prompt has {} ({} more). Held: {:?}. Prompt: {:?}",
        kind(held), held.len() - same, kind(prompt), prompt.len() - same, show(held), show(prompt)
    ))
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// Why a request got no reply.
enum Fail {
    /// status, the error's type, message: the client's doing
    Request(u16, &'static str, String),
    /// the forward pass failed
    Engine(String),
    /// the client is gone
    Gone,
}

fn bad(message: impl Into<String>) -> Fail {
    Fail::Request(400, "invalid_request_error", message.into())
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        _ => "Internal Server Error",
    }
}

fn error_body(status: u16, kind: &str, message: &str) -> Json {
    obj([("error", obj([("code", Json::Int(status as i64)), ("message", Json::str(message)), ("type", Json::str(kind))]))])
}

fn respond(stream: &mut TcpStream, status: u16, body: &Json) -> std::io::Result<()> {
    let body = body.dump();
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status_text(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// False if the client has closed the connection.
fn connected(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    // no data yet: open. Closed: no bytes, or an error such as a reset, which a later call would not show again
    let open = match stream.peek(&mut [0u8; 1]) {
        Ok(n) => n > 0,
        Err(e) => e.kind() == std::io::ErrorKind::WouldBlock,
    };
    let _ = stream.set_nonblocking(false);
    open
}

/// A number of the request, None if it is not given.
fn number(body: &Json, key: &str) -> Result<Option<f64>, Fail> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| bad(format!("expected '{key}' to be a number"))),
    }
}

/// The fields of a chat request that are read.
const FIELDS: [&str; 18] = [
    "thinking_budget_tokens",
    "reasoning_budget_tokens",
    "reasoning_budget_message",
    "stop",
    "messages",
    "tools",
    "model",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "chat_template_kwargs",
    "add_generation_prompt",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
];

/// One event of a stream.
fn event(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(format!("data: {data}\n\n").as_bytes())?;
    stream.flush()
}

/// Reads one request. Err: the status to answer with and why.
fn read_request(stream: &mut TcpStream) -> Result<Request, (u16, String)> {
    let io = |e: std::io::Error| (408, format!("reading the request: {e}"));
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 16 << 10];
    let head_end = loop {
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if buf.len() > MAX_HEAD {
            return Err((431, "the request's header is too large".to_string()));
        }
        let n = stream.read(&mut chunk).map_err(io)?;
        if n == 0 {
            return Err((400, "the connection closed inside the request's header".to_string()));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| (400, "the request's header is not UTF-8".to_string()))?;
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let (method, target) = match (first.next(), first.next(), first.next()) {
        (Some(m), Some(t), Some(v)) if v.starts_with("HTTP/1.") => (m.to_string(), t),
        _ => return Err((400, "not an HTTP/1 request".to_string())),
    };
    let path = target.split(['?', '#']).next().unwrap_or("").to_string();
    let mut length = 0usize;
    let mut expect = false;
    for line in lines {
        let (name, value) = line.split_once(':').ok_or((400, "a header line without a colon".to_string()))?;
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = value.parse().map_err(|_| (400, "Content-Length is not a number".to_string()))?,
            "transfer-encoding" => return Err((501, "a body with Transfer-Encoding is not supported, send Content-Length".to_string())),
            "expect" => expect = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    if length > MAX_BODY {
        return Err((413, format!("the body is larger than {} MiB", MAX_BODY >> 20)));
    }
    let mut body = buf.split_off(head_end + 4);
    if expect && body.len() < length {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(io)?;
    }
    while body.len() < length {
        let n = stream.read(&mut chunk).map_err(io)?;
        if n == 0 {
            return Err((400, "the connection closed inside the request's body".to_string()));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(length);
    Ok(Request { method, path, body })
}

struct Engine<'a> {
    fwd: Box<dyn OnCard + 'a>,
    /// the tokens the trunk holds
    ctx: Vec<u32>,
    copies: Copies,
    /// how many of `ctx` the last request had, the reply not counted
    asked: usize,
    shelf: Shelf,
    /// None: older replies are read as the client sends them
    replies: Option<Replies>,
    form: Box<dyn ChatForm>,
    sampler: Sampler,
    tok: &'a Tokenizer,
    end: Vec<u32>,
    n_ctx: usize,
    draft: usize,
    budget_message: &'a str,
    /// the reasoning effort of a request that names none
    effort: &'static str,
    name: &'a str,
    requests: u64,
    /// the fields the last request had that are not read, to say so once
    ignored: String,
    eye: Option<Eye>,
}

fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

impl Engine<'_> {
    /// Before `prompt` is read: what the card holds goes to RAM if the prompt leaves it far before its end, and the
    /// conversation the prompt goes on from comes back from there. Without either the prompt is read as far as needed.
    fn change_text(&mut self, prompt: &[u32]) {
        if !self.fwd.can_save() {
            return;
        }
        let card = Text { ctx: std::mem::take(&mut self.ctx), asked: self.asked, kept: std::mem::take(&mut self.copies.kept) };
        let plan = self.shelf.plan(&card, self.fwd.undo(), prompt);
        let start = Instant::now();
        let mut said = Vec::new();
        let mut card = Some(card);
        if plan.save {
            match self.fwd.save() {
                Ok(s) if card.as_ref().is_some_and(|c| c.ctx.len() == s.n()) => {
                    said.push(format!("{} tokens saved to RAM", s.n()));
                    if plan.load.is_some() {
                        self.shelf.put(card.take().unwrap_or_default(), s);
                    } else if let Some(c) = &card {
                        // the trunk still holds it, and the prompt may go on from its beginning
                        self.shelf.put(Text { ctx: c.ctx.clone(), asked: c.asked, kept: c.kept.clone() }, s);
                    }
                }
                Ok(s) => eprintln!("request {}: a conversation was not saved: {} tokens are not those held", self.requests, s.n()),
                Err(e) => eprintln!("request {}: a conversation was not saved: {e}", self.requests),
            }
        }
        if let Some(i) = plan.load {
            match self.fwd.load(self.shelf.saved(i)) {
                Ok(()) => {
                    let text = self.shelf.take(i, prompt);
                    said.push(format!("{} tokens back from RAM", text.ctx.len()));
                    card = Some(text);
                }
                Err(e) => {
                    eprintln!("request {}: a saved conversation did not come back, it is read again: {e}", self.requests);
                    self.shelf.forget(i);
                    // the trunk holds nothing now
                    card = None;
                }
            }
        }
        let card = card.unwrap_or_default();
        (self.ctx, self.asked, self.copies.kept) = (card.ctx, card.asked, card.kept);
        let gone = self.shelf.trim();
        if !said.is_empty() {
            let ms = 1e3 * start.elapsed().as_secs_f64();
            let gone = if gone > 0 { format!(", {gone} given up for lack of room") } else { String::new() };
            println!("request {}: {} in {ms:.0} ms; {} wait there, {} MiB{gone}", self.requests, said.join(", "), self.shelf.len(), self.shelf.bytes() >> 20);
        }
    }

    /// Gives up conversations that wait if other programs need their RAM.
    fn share_ram(&mut self) {
        let Some(experts) = self.fwd.experts_in_ram() else { return };
        let gone = self.shelf.share(experts);
        if gone > 0 {
            println!("{gone} saved conversation(s) given up, other programs need the RAM; {} wait, {} MiB", self.shelf.len(), self.shelf.bytes() >> 20);
        }
    }

    fn chat(&mut self, stream: &mut TcpStream, body: &[u8]) -> Result<(), Fail> {
        let text = std::str::from_utf8(body).map_err(|_| bad("the body is not UTF-8"))?;
        let body = Json::parse(text).map_err(bad)?;
        let mut chat = Chat::from_request(&body, self.form.efforts(), self.effort).map_err(bad)?;
        let streaming = match body.get("stream") {
            None | Some(Json::Null) => false,
            Some(Json::Bool(b)) => *b,
            Some(_) => return Err(bad("expected 'stream' to be true or false")),
        };
        let with_usage = body.get("stream_options").and_then(|o| o.get("include_usage")) == Some(&Json::Bool(true));
        // the strings at which the answer ends: one or a list, as the API has it
        let stops: Vec<String> = match body.get("stop") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Str(s)) => vec![s.clone()],
            Some(v) => match v.as_array().map(|a| a.iter().map(|s| s.as_str().map(str::to_string)).collect::<Option<Vec<_>>>()) {
                Some(Some(list)) => list,
                _ => return Err(bad("expected 'stop' to be a string or a list of strings")),
            },
        };
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        // the most tokens of reasoning, under llama-server's two names; -1 or none: no limit
        let budget = match body.get("reasoning_budget_tokens").or(body.get("thinking_budget_tokens")) {
            None | Some(Json::Null) | Some(Json::Int(-1)) => None,
            Some(Json::Int(n)) if *n >= 0 => Some(*n as usize),
            Some(_) => return Err(bad("expected 'thinking_budget_tokens' to be a whole number, -1 for no limit")),
        };
        let budget_message = match body.get("reasoning_budget_message") {
            None | Some(Json::Null) => None,
            Some(Json::Str(s)) => Some(s.clone()),
            Some(_) => return Err(bad("expected 'reasoning_budget_message' to be a string")),
        };
        let limit = match body.get("max_completion_tokens").or(body.get("max_tokens")) {
            None | Some(Json::Null) => usize::MAX,
            Some(Json::Int(n)) if *n < 0 => usize::MAX,
            Some(Json::Int(n)) => *n as usize,
            Some(_) => return Err(bad("expected 'max_tokens' to be a whole number")),
        };
        if let Some(why) = self.form.refuses(&chat) {
            return Err(bad(why));
        }
        // every image of the request: one the trunk holds, or a new one with the next free number
        let mut pictures: Vec<Picture> = Vec::new();
        let mut decoded: Vec<(u32, Rgb)> = Vec::new();
        let mut of_file: Vec<usize> = Vec::with_capacity(chat.images.len());
        for file in &chat.images {
            let eye = self.eye.as_ref().ok_or_else(|| bad("image input is not supported: the server was started without --mmproj"))?;
            if let Some(at) = pictures.iter().position(|p| p.file == *file) {
                of_file.push(at);
                continue;
            }
            of_file.push(pictures.len());
            if let Some(p) = eye.held.iter().find(|p| p.file == *file) {
                pictures.push(Picture { number: p.number, file: file.clone(), nx: p.nx, ny: p.ny, n: p.n, rows: p.rows.clone() });
                continue;
            }
            let img = eye.prep.decode(file).map_err(|e| bad(format!("an image could not be read: {e}")))?;
            let (w, h) = eye.prep.size(img.w, img.h);
            let (nx, ny, n) = (w / eye.prep.cell(), h / eye.prep.cell(), eye.prep.rows(w, h));
            if n >= 1 << ROW_BITS || n > self.fwd.long() {
                return Err(bad(format!("an image of {n} rows is too large")));
            }
            let number = (0..).find(|n| !eye.held.iter().chain(&pictures).any(|p| p.number == *n)).expect("some number is free");
            decoded.push((number, img));
            pictures.push(Picture { number, file: file.clone(), nx, ny, n, rows: RefCell::new(None) });
        }
        let prompt_of = |chat: &Chat| {
            let (text, places) = self.form.render(chat);
            let (mut prompt, mut done) = (Vec::new(), 0);
            for &(at, file) in &places {
                let p = &pictures[of_file[file]];
                prompt.extend(self.tok.tokenize(&text.as_bytes()[done..at], done == 0, true));
                prompt.extend((0..p.n).map(|r| row_id(p.number, r)));
                done = at;
            }
            prompt.extend(self.tok.tokenize(&text.as_bytes()[done..], done == 0, true));
            prompt
        };
        let mut prompt = prompt_of(&chat);
        // how many replies got their reasoning back, and the tokens that need not be read for it
        let mut put_back = None;
        let changed = self.replies.as_ref().map_or(Vec::new(), |r| r.fill(&mut chat));
        if !changed.is_empty() {
            let full = prompt_of(&chat);
            let to_read = |p: &[u32]| p.len() - self.shelf.reuse((&self.ctx, &self.copies.kept), self.fwd.undo(), p);
            let saves = to_read(&prompt).saturating_sub(to_read(&full));
            // not at the cost of the room for the reply
            if saves >= LEAST && full.len() + self.draft + 1 + limit.min(self.n_ctx / REPLY_ROOM) <= self.n_ctx {
                put_back = Some((changed.len(), saves));
                prompt = full;
            } else {
                changed.iter().for_each(|&at| chat.messages[at].reasoning.clear());
            }
        }
        if prompt.len() + self.draft + 1 > self.n_ctx {
            return Err(Fail::Request(400, "exceed_context_size_error", format!("the request has {} tokens, the context holds {}", prompt.len(), self.n_ctx)));
        }
        let n_predict = limit.min(self.n_ctx - prompt.len() - self.draft);
        let ignored = body.as_object().map_or(String::new(), |o| {
            o.iter().filter(|(k, v)| !v.is_null() && k != "seed" && !FIELDS.contains(&k.as_str())).map(|(k, _)| k.as_str()).collect::<Vec<_>>().join(", ")
        });
        if ignored != self.ignored {
            if !ignored.is_empty() {
                println!("fields of the request that are not read: {ignored}");
            }
            self.ignored = ignored;
        }

        self.requests += 1;
        if let Some(r) = &mut self.replies {
            r.note(&chat);
        }
        if let Some((n, saves)) = put_back {
            println!("request {}: the client left out the reasoning of {n} older replies; it was put back, which saves reading {saves} tokens", self.requests);
        }
        // the request's values over the server's; without a seed each request draws its own way
        let d = &self.sampler;
        let seed = match body.get("seed") {
            None | Some(Json::Null) => d.seed.wrapping_add(self.requests.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            Some(Json::Int(s)) if *s >= 0 => *s as u64,
            // llama-server's "any seed"
            Some(Json::Int(-1)) => d.seed.wrapping_add(self.requests.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            Some(_) => return Err(bad("expected 'seed' to be a whole number")),
        };
        let mut sampler = Sampler::new(
            number(&body, "temperature")?.map_or(d.temp, |v| v as f32),
            number(&body, "top_k")?.map_or(d.top_k, |v| v.max(0.0) as usize),
            number(&body, "top_p")?.map_or(d.top_p, |v| v as f32),
            number(&body, "min_p")?.map_or(d.min_p, |v| v as f32),
            seed,
        );
        let id = format!("chatcmpl-{}-{}", now(), self.requests);
        let created = now();
        let name = self.name;
        let chunk = |delta: Json, finish: Json| {
            obj([
                ("id", Json::str(&id)),
                ("object", Json::str("chat.completion.chunk")),
                ("created", Json::Int(created)),
                ("model", Json::str(name)),
                ("choices", Json::Arr(vec![obj([("index", Json::Int(0)), ("delta", delta), ("finish_reason", finish)])])),
            ])
        };
        if streaming {
            // the header goes out before the prompt is read, which can take long
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
                .map_err(|_| Fail::Gone)?;
            event(stream, &chunk(obj([("role", Json::str("assistant")), ("content", Json::Null)]), Json::Null).dump()).map_err(|_| Fail::Gone)?;
        }

        // ELBOW_PROMPT_IDS=<file>: a line of each request's prompt as token ids, an image's rows as their numbers
        if let Some(file) = std::env::var_os("ELBOW_PROMPT_IDS") {
            use std::io::Write;
            let line: Vec<String> = prompt.iter().map(u32::to_string).collect();
            let _ = std::fs::OpenOptions::new().create(true).append(true).open(file).and_then(|mut f| writeln!(f, "{}", line.join(" ")));
        }
        self.change_text(&prompt);
        let differs = first_difference(self.tok, &self.ctx, &prompt, self.fwd.undo());
        let start = Instant::now();
        // the starts of the last messages that are whole
        let mut marks = self.form.message_starts(&prompt);
        marks.drain(..marks.len().saturating_sub(COPY_MESSAGES));
        let fed =
            feed_pictures(&mut *self.fwd, &mut self.ctx, &mut self.copies, &prompt, &marks, self.eye.as_ref(), &pictures, &decoded, &mut || connected(stream));
        self.asked = self.ctx.len();
        // the images the trunk or a conversation that waits holds now, whatever came of the request: the number of one that is
        // forgotten may go to another image
        if let Some(eye) = self.eye.as_mut() {
            let (ctx, shelf) = (&self.ctx, &self.shelf);
            let holds = |p: &Picture| ctx.contains(&row_id(p.number, 0)) || shelf.contains(row_id(p.number, 0));
            eye.held.retain(holds);
            let new: Vec<Picture> = pictures.into_iter().filter(|p| holds(p) && !eye.held.iter().any(|h| h.number == p.number)).collect();
            eye.held.extend(new);
        }
        let Some((fed, encoded, t_encode, from_copy)) = fed.map_err(Fail::Engine)? else {
            println!("request {}: the client left while the prompt was read, {} of {} tokens are held", self.requests, self.ctx.len(), prompt.len());
            return Err(Fail::Gone);
        };
        let t_prompt = start.elapsed().as_secs_f64();
        // ELBOW_SERVE_HASH: a digest of the trunk's state and of the logits after the prompt and after the reply,
        // to find where two runs of the same requests part
        let hashing = std::env::var_os("ELBOW_SERVE_HASH").is_some();
        let digest = |fwd: &dyn OnCard, more: &[f32]| -> Result<String, String> {
            fwd.gpu().sync()?;
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mut bad = 0usize;
            for v in fwd.state()?.iter().map(|(_, v)| v.as_slice()).chain([more]) {
                for f in v {
                    h = (h ^ f.to_bits() as u64).wrapping_mul(0x0100_0000_01b3);
                    bad += !f.is_finite() as usize;
                }
            }
            // with ELBOW_SERVE_HASH=parts every part of the state by itself too
            let parts = if std::env::var_os("ELBOW_SERVE_HASH").is_some_and(|v| v == "parts") {
                let one = |v: &[f32]| v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, f| (h ^ f.to_bits() as u64).wrapping_mul(0x0100_0000_01b3));
                format!(" parts: {}", fwd.state()?.iter().map(|(name, v)| format!("{name}={:08x}", one(v) as u32)).collect::<Vec<_>>().join(" "))
            } else {
                String::new()
            };
            Ok(format!("{h:016x}{}{parts}", if bad > 0 { format!(" ({bad} values not finite)") } else { String::new() }))
        };
        if hashing {
            println!("request {}: after the prompt {}", self.requests, digest(&*self.fwd, &fed.logits).map_err(Fail::Engine)?);
        }
        // ELBOW_MEM: the most the engine's buffers took while the prompt was read, by its own count
        let mem = std::env::var_os("ELBOW_MEM").is_some();
        if mem {
            println!(
                "request {}: buffers at most {} MiB while the prompt was read, {} MiB now; {} experts copied into the bank so far",
                self.requests,
                crate::hip::take_peak() >> 20,
                crate::hip::allocated() >> 20,
                self.fwd.memory().banks.uploads()
            );
        }
        match (differs, from_copy) {
            (Some(differs), Some(at)) => println!("request {}: read again from a kept copy at token {at}: {differs}", self.requests),
            (Some(differs), None) if fed.keep == 0 => println!("request {}: the whole prompt was read again: {differs}", self.requests),
            _ => {}
        }

        let mut output = self.form.reply(&chat);
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let call_json = |index: usize, call: &crate::template::ToolCall| {
            obj([
                ("index", Json::Int(index as i64)),
                ("id", Json::str(call.id.as_deref().unwrap_or(""))),
                ("type", Json::str("function")),
                ("function", obj([("name", Json::str(&call.name)), ("arguments", Json::Str(Json::Obj(call.arguments.clone()).dump()))])),
            ])
        };
        // the end of the answer that may be the start of a stop string, not sent yet; true once one was met
        let (mut held, hit) = (String::new(), std::cell::Cell::new(false));
        // keeps the parts and, in a stream, sends them; false if the client is gone or a stop string was met.
        // `last`: nothing follows, so what is held goes out.
        let mut emit = |parts: Vec<Part>, stream: &mut TcpStream, last: bool| {
            let send = |stream: &mut TcpStream, delta: Json| !streaming || event(stream, &chunk(delta, Json::Null).dump()).is_ok();
            for part in parts {
                // the answer in order: what is held goes before a part of another kind
                if !matches!(part, Part::Content(_)) && !held.is_empty() {
                    content += &held;
                    if !send(stream, obj([("content", Json::Str(std::mem::take(&mut held)))])) {
                        return false;
                    }
                }
                let delta = match part {
                    Part::Content(text) if !stops.is_empty() => {
                        held += &text;
                        let text = match stops.iter().filter_map(|s| held.find(s.as_str())).min() {
                            Some(at) => {
                                hit.set(true);
                                held.truncate(at);
                                std::mem::take(&mut held)
                            }
                            None => {
                                let keep =
                                    stops.iter().flat_map(|s| (1..s.len()).filter(|k| s.is_char_boundary(*k) && held.ends_with(&s[..*k]))).max().unwrap_or(0);
                                let rest = held.split_off(held.len() - keep);
                                std::mem::replace(&mut held, rest)
                            }
                        };
                        content += &text;
                        if !text.is_empty() && !send(stream, obj([("content", Json::Str(text))])) {
                            return false;
                        }
                        if hit.get() {
                            return false;
                        }
                        continue;
                    }
                    Part::Reasoning(text) => {
                        reasoning += &text;
                        obj([("reasoning_content", Json::Str(text))])
                    }
                    Part::Content(text) => {
                        content += &text;
                        obj([("content", Json::Str(text))])
                    }
                    Part::Call(mut call) => {
                        call.id = Some(format!("call_{created}_{}_{}", self.requests, calls.len()));
                        let delta = obj([("tool_calls", Json::Arr(vec![call_json(calls.len(), &call)]))]);
                        calls.push(call);
                        delta
                    }
                };
                if !send(stream, delta) {
                    return false;
                }
            }
            if last && !held.is_empty() {
                content += &held;
                return send(stream, obj([("content", Json::Str(std::mem::take(&mut held)))]));
            }
            true
        };
        let (tok, end) = (self.tok, &self.end);
        let mut on = |tokens: &[u32]| {
            if !connected(stream) {
                return false;
            }
            tokens.iter().filter(|t| !end.contains(t)).all(|&t| emit(output.push(t, &tok.piece(t)), stream, false))
        };
        let open = |tokens: &[u32]| {
            let bytes: Vec<u8> = tokens.iter().flat_map(|t| tok.piece(*t)).collect();
            // the last character's first byte says how long it is
            bytes.iter().rposition(|b| b & 0xc0 != 0x80).is_some_and(|i| {
                let need = match bytes[i] {
                    b if b >= 0xf0 => 4,
                    b if b >= 0xe0 => 3,
                    b if b >= 0xc0 => 2,
                    _ => 1,
                };
                bytes.len() - i < need
            })
        };
        let budget = budget.zip(self.form.thinking(&chat)).map(|(tokens, thinking)| Budget {
            start: thinking.start,
            end: thinking.end,
            tokens,
            open: &open,
            message: tok.tokenize(budget_message.as_deref().unwrap_or(self.budget_message).as_bytes(), false, true),
            at: Default::default(),
        });
        let r = reply(&mut *self.fwd, fed.logits, n_predict, self.draft, end, &mut self.ctx, &mut sampler, budget.as_ref(), &mut on).map_err(Fail::Engine)?;
        if !r.stopped {
            emit(output.finish(), stream, true);
        }
        // a stop string ends the reply as the model's own end does
        let stopped_at = hit.get();

        if hashing {
            let ids: Vec<f32> = r.tokens.iter().map(|t| *t as f32).collect();
            println!("request {}: after the reply {}", self.requests, digest(&*self.fwd, &ids).map_err(Fail::Engine)?);
        }
        if mem {
            let (waits, seconds) = crate::hip::free_waits();
            println!("request {}: buffers at most {} MiB in the reply, {} MiB now; {waits} waits for freed memory so far, {:.1} ms; {} experts copied into the bank so far", self.requests, crate::hip::take_peak() >> 20, crate::hip::allocated() >> 20, 1e3 * seconds, self.fwd.memory().banks.uploads());
        }
        let rounds = (r.tokens.len() - r.accepted).max(1);
        println!(
            "request {}: prompt {} tok ({} new, {:.1} s{}), {} tok at {:.1} t/s, drafted {}, accepted {}, {:.1} ms per round{}",
            self.requests,
            prompt.len(),
            prompt.len() - fed.keep,
            t_prompt,
            if encoded > 0 { format!(", of that {encoded} image(s) encoded in {t_encode:.2} s") } else { String::new() },
            r.tokens.len(),
            r.tokens.len() as f64 / r.seconds.max(1e-9),
            r.drafted,
            r.accepted,
            1e3 * r.seconds / rounds as f64,
            if stopped_at {
                ", ended at a stop string"
            } else if r.stopped {
                ", the client left"
            } else {
                ""
            }
        );
        if r.stopped && !stopped_at {
            return Err(Fail::Gone);
        }
        if let Some(known) = &mut self.replies {
            known.remember(calls.first().and_then(|c| c.id.as_deref()), &content, &reasoning);
        }
        let finish = Json::str(if !r.ended && !stopped_at {
            "length"
        } else if calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        });
        let usage = obj([
            ("prompt_tokens", Json::Int(prompt.len() as i64)),
            ("completion_tokens", Json::Int(r.tokens.len() as i64)),
            ("total_tokens", Json::Int((prompt.len() + r.tokens.len()) as i64)),
        ]);
        let timings = obj([
            ("cache_n", Json::Int(fed.keep as i64)),
            ("prompt_n", Json::Int((prompt.len() - fed.keep) as i64)),
            ("prompt_ms", Json::Float(1e3 * t_prompt)),
            ("predicted_n", Json::Int(r.tokens.len() as i64)),
            ("predicted_ms", Json::Float(1e3 * r.seconds)),
            ("predicted_per_second", Json::Float(r.tokens.len() as f64 / r.seconds.max(1e-9))),
            ("draft_n", Json::Int(r.drafted as i64)),
            ("draft_n_accepted", Json::Int(r.accepted as i64)),
        ]);
        if streaming {
            let send = |stream: &mut TcpStream, v: Json| event(stream, &v.dump()).map_err(|_| Fail::Gone);
            let Json::Obj(mut last) = chunk(obj([]), finish) else { unreachable!("`chunk` makes an object") };
            last.push(("timings".to_string(), timings));
            send(stream, Json::Obj(last))?;
            if with_usage {
                send(
                    stream,
                    obj([
                        ("id", Json::str(&id)),
                        ("object", Json::str("chat.completion.chunk")),
                        ("created", Json::Int(created)),
                        ("model", Json::str(name)),
                        ("choices", Json::Arr(Vec::new())),
                        ("usage", usage),
                    ]),
                )?;
            }
            return event(stream, "[DONE]").map_err(|_| Fail::Gone);
        }
        // content is null where there are only calls, as the API has it
        let mut message = vec![
            ("role".to_string(), Json::str("assistant")),
            ("content".to_string(), if content.is_empty() && !calls.is_empty() { Json::Null } else { Json::Str(content) }),
        ];
        if !reasoning.is_empty() {
            message.push(("reasoning_content".to_string(), Json::Str(reasoning)));
        }
        if !calls.is_empty() {
            message.push(("tool_calls".to_string(), Json::Arr(calls.iter().enumerate().map(|(i, c)| call_json(i, c)).collect())));
        }
        let answer = obj([
            ("id", Json::str(&id)),
            ("object", Json::str("chat.completion")),
            ("created", Json::Int(created)),
            ("model", Json::str(name)),
            ("choices", Json::Arr(vec![obj([("index", Json::Int(0)), ("message", Json::Obj(message)), ("finish_reason", finish)])])),
            ("usage", usage),
            ("timings", timings),
        ]);
        respond(stream, 200, &answer).map_err(|_| Fail::Gone)
    }

    fn take(&mut self, conn: std::io::Result<TcpStream>) -> Result<(), String> {
        match conn {
            Ok(mut stream) => self.handle(&mut stream),
            Err(e) => {
                eprintln!("accept: {e}");
                Ok(())
            }
        }
    }

    /// Answers one connection. Err: the forward pass failed and could not be started over.
    fn handle(&mut self, stream: &mut TcpStream) -> Result<(), String> {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_nodelay(true);
        let req = match read_request(stream) {
            Ok(req) => req,
            Err((status, message)) => {
                let _ = respond(stream, status, &error_body(status, "invalid_request_error", &message));
                return Ok(());
            }
        };
        let get = req.method == "GET" || req.method == "HEAD";
        let post = req.method == "POST";
        let sent = match req.path.as_str() {
            "/health" | "/v1/health" if get => respond(stream, 200, &obj([("status", Json::str("ok"))])),
            "/v1/models" | "/models" if get => respond(
                stream,
                200,
                &obj([
                    ("object", Json::str("list")),
                    (
                        "data",
                        Json::Arr(vec![obj([
                            ("id", Json::str(self.name)),
                            ("object", Json::str("model")),
                            ("created", Json::Int(now())),
                            ("owned_by", Json::str("elbowroom")),
                            (
                                "architecture",
                                obj([(
                                    "input_modalities",
                                    Json::Arr(if self.eye.is_some() { vec![Json::str("text"), Json::str("image")] } else { vec![Json::str("text")] }),
                                )]),
                            ),
                        ])]),
                    ),
                ]),
            ),
            "/v1/chat/completions" | "/chat/completions" if post => {
                // a stream has its header out already when something fails
                let streamed = |stream: &mut TcpStream, status: u16, kind: &str, message: &str| event(stream, &error_body(status, kind, message).dump());
                let streaming =
                    std::str::from_utf8(&req.body).ok().and_then(|t| Json::parse(t).ok()).is_some_and(|b| b.get("stream") == Some(&Json::Bool(true)));
                match self.chat(stream, &req.body) {
                    Ok(()) | Err(Fail::Gone) => Ok(()),
                    Err(Fail::Request(status, kind, message)) => respond(stream, status, &error_body(status, kind, &message)),
                    Err(Fail::Engine(message)) => {
                        eprintln!(
                            "request {}: {message}; the trunk held {} tokens and {} image(s)",
                            self.requests,
                            self.ctx.len(),
                            self.eye.as_ref().map_or(0, |e| e.held.len())
                        );
                        let _ = if streaming {
                            streamed(stream, 500, "server_error", &message)
                        } else {
                            respond(stream, 500, &error_body(500, "server_error", &message))
                        };
                        // what the trunk holds is not known now
                        self.ctx.clear();
                        self.copies.cut(0);
                        self.asked = 0;
                        if let Some(eye) = self.eye.as_mut() {
                            eye.held.clear();
                        }
                        self.fwd.reset().map_err(|e| format!("after a failed request the forward pass could not start over: {e}"))?;
                        Ok(())
                    }
                }
            }
            "/health" | "/v1/health" | "/v1/models" | "/models" | "/v1/chat/completions" | "/chat/completions" => {
                respond(stream, 405, &error_body(405, "invalid_request_error", &format!("{} does not take {}", req.path, req.method)))
            }
            _ => respond(stream, 404, &error_body(404, "not_found_error", &format!("no such path: {}", req.path))),
        };
        let _ = sent;
        Ok(())
    }
}

/// Tokens of the reply of `warm_up`: with 1 half of the first request's delay stays, 128 gain nothing sure over 32.
const WARM_UP: usize = 32;

/// Reads a short prompt and writes a reply that goes nowhere, so that the first request does not pay for what the
/// first tokens after a start cost: kernels and buffers used for the first time, the slots of the expert bank.
/// The trunk holds nothing afterwards, as after a start; no request number, seed or kept copy is used.
fn warm_up(fwd: &mut dyn OnCard, tok: &Tokenizer, form: &dyn ChatForm, draft: usize) -> Result<(), String> {
    let prompt = tok.tokenize(form.sample().as_bytes(), true, true);
    let mut ctx = Vec::new();
    // ELBOW_WARM_UP_TEST=<n>: fails after n tokens, to try what a failure leaves
    let fail: Option<usize> = std::env::var("ELBOW_WARM_UP_TEST").ok().and_then(|v| v.parse().ok());
    let r = feed(fwd, &mut ctx, &prompt, &mut || true).and_then(|fed| {
        let fed = fed.ok_or("the prompt was not read")?;
        // no end token: the length is always the same
        reply(fwd, fed.logits, fail.unwrap_or(WARM_UP), draft, &[], &mut ctx, &mut Sampler::new(0.0, 0, 1.0, 0.0, 0), None, &mut |_| true)?;
        fail.map_or(Ok(()), |n| Err(format!("asked to fail after {n} tokens")))
    });
    fwd.reset()?;
    r
}

pub fn serve(model_path: &str, o: &ServeOpts) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let mut sample = o.sample.clone();
    sample.on = true;
    let sampler = Sampler::from_opts(&sample, &g);
    let m = Weights::open(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let end = end_tokens(&g, &tok);
    let name = o.name.as_deref().unwrap_or(m.name());
    let form = m.chat_form(&tok)?;
    let efforts = form.efforts();
    let effort = crate::template::effort_name(efforts, &o.effort).ok_or_else(|| format!("--reasoning-effort takes one of {}", efforts.join(", ")))?;
    // the port is taken before the model is loaded, so a second server stops at once
    let listener = TcpListener::bind(("127.0.0.1", o.port)).map_err(|e| format!("127.0.0.1:{}: {e}", o.port))?;
    let mmproj = o.mmproj.as_ref().map(|path| Gguf::open(Path::new(path))).transpose()?;
    let eye = mmproj.as_ref().map(|file| m.image_prep(file).map(|prep| Eye { prep, held: Vec::new() })).transpose()?;
    let block = o.draft_model.as_ref().filter(|_| o.draft > 0).map(|path| Gguf::open(Path::new(path))).transpose()?;
    let mut fwd = m.on_card(&CardOpts { n_ctx: o.n_ctx, room: Room::of(o.vram, o.n_slots), pin: o.pin, draft: block.as_ref(), encoder: mmproj.as_ref() })?;
    if let Some(mib) = o.give_back {
        fwd.share_card(mib << 20)?;
    }
    if o.draft > 0 {
        fwd.load_draft(o.n_ctx, o.draft_vocab)?;
    }
    let read = o.read.unwrap_or(fwd.long());
    if !(READ_LEAST..=fwd.long()).contains(&read) {
        return Err(format!("--read must be {READ_LEAST} to {}", fwd.long()));
    }
    fwd.set_long(read);
    if o.warm_up && o.n_ctx >= 256 {
        let start = Instant::now();
        match warm_up(&mut *fwd, &tok, &*form, o.draft) {
            Ok(()) => println!("warm-up: {WARM_UP} tokens in {:.2} s", start.elapsed().as_secs_f64()),
            // the requests find out by themselves whether the device works
            Err(e) => eprintln!("warm-up: {e}; going on without it"),
        }
        crate::hip::take_peak();
    }
    println!("sampling: {}", sampler.describe());
    println!(
        "listening on http://127.0.0.1:{} as {}, context {} tokens, at most {} kept copies of the carried state, a prompt read {} tokens at a time",
        o.port, name, o.n_ctx, o.copies, read
    );
    let mut engine = Engine {
        fwd,
        ctx: Vec::new(),
        copies: Copies { kept: Vec::new(), most: o.copies },
        asked: 0,
        shelf: Shelf::new(o.saved << 20),
        replies: o.keep_reasoning.then(Replies::default),
        form,
        sampler,
        tok: &tok,
        end,
        n_ctx: o.n_ctx,
        draft: o.draft,
        budget_message: &o.budget_message,
        effort,
        name,
        requests: 0,
        ignored: String::new(),
        eye,
    };
    // Between requests too the memory is looked at, on this thread, as it owns the card; so another one waits for the
    // clients. It holds one connection at most, the rest wait in the system's queue as without it.
    let (send, conns) = std::sync::mpsc::sync_channel(0);
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            if send.send(conn).is_err() {
                return;
            }
        }
    });
    loop {
        match conns.recv_timeout(crate::give_back::LOOK_EVERY) {
            Ok(conn) => engine.take(conn)?,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Err("the thread that waits for clients has ended".into()),
        }
        engine.fwd.give_back(true)?;
        engine.share_ram();
    }
}
