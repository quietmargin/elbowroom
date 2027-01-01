//! The BPE tokenizer stored in the GGUF (`gpt2` model, `qwen4` or `tekken-num3` pre-tokenizer).
//! Follows llama.cpp's llm_tokenizer_bpe_session step by step: for qwen4 the output must be identical.

use crate::gguf::{Gguf, Value};
use crate::unicode;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const TYPE_UNKNOWN: i64 = 2;
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

pub struct Tokenizer {
    pub tokens: Vec<Vec<u8>>,
    types: Vec<i64>,
    token_to_id: HashMap<Vec<u8>, u32>,
    /// left + 0x00 + right -> merge rank
    ranks: HashMap<Vec<u8>, u32>,
    /// control, user-defined and unknown tokens, longest text first
    special: Vec<u32>,
    byte_to_cpt: [u32; 256],
    bos: Option<u32>,
    add_bos: bool,
    /// cuts a text into words, whose lengths it gives
    cut: fn(&[u32]) -> Vec<usize>,
}

enum Fragment {
    Raw(usize, usize),
    Token(u32),
}

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    n: usize,
    prev: i32,
    next: i32,
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let text = |key: &str| g.meta.get(key).and_then(Value::as_str).ok_or(format!("missing {key}"));
        let model = text("tokenizer.ggml.model")?;
        let pre = text("tokenizer.ggml.pre")?;
        let cut = match (model, pre) {
            ("gpt2", "qwen4") => unicode::split_qwen35,
            ("gpt2", "tekken-num3") => unicode::split_tekken,
            _ => return Err(format!("unsupported tokenizer: model {model}, pre-tokenizer {pre}")),
        };
        let Some(Value::Strs(tokens)) = g.meta.get("tokenizer.ggml.tokens") else {
            return Err("missing tokenizer.ggml.tokens".into());
        };
        let Some(Value::Ints(types)) = g.meta.get("tokenizer.ggml.token_type") else {
            return Err("missing tokenizer.ggml.token_type".into());
        };
        let Some(Value::Strs(merges)) = g.meta.get("tokenizer.ggml.merges") else {
            return Err("missing tokenizer.ggml.merges".into());
        };
        if types.len() < tokens.len() {
            return Err("tokenizer.ggml.token_type is shorter than the token list".into());
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        // a merge is "left right"; the separator is the first space after the first byte, and the first entry wins
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let sep = m.iter().skip(1).position(|&b| b == b' ').map(|p| p + 1);
            let (left, right) = match sep {
                Some(p) => (&m[..p], &m[p + 1..]),
                None => (&m[..0], &m[..0]),
            };
            let mut key = left.to_vec();
            key.push(0);
            key.extend_from_slice(right);
            ranks.entry(key).or_insert(i as u32);
        }

        // llama.cpp sorts these by length with std::sort, so the order of equal lengths is its
        // implementation's choice. It only matters if two special tokens of one length overlap in a text.
        let mut special: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&i| matches!(types[i as usize], TYPE_UNKNOWN | TYPE_CONTROL | TYPE_USER_DEFINED))
            .filter(|&i| !tokens[i as usize].is_empty())
            .collect();
        special.sort_by_key(|&i| Reverse(tokens[i as usize].len()));

        let bos = g.meta.get("tokenizer.ggml.bos_token_id").and_then(Value::as_u64).map(|v| v as u32);
        let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(false);
        if add_bos && bos.is_none_or(|b| b as usize >= tokens.len()) {
            return Err("add_bos_token is set but there is no valid BOS token".into());
        }

        Ok(Tokenizer { tokens: tokens.clone(), types: types.clone(), token_to_id, ranks, special, byte_to_cpt: unicode::byte_to_cpt(), bos, add_bos, cut })
    }

    /// The token that is written so.
    pub fn id(&self, text: &str) -> Result<u32, String> {
        self.tokens.iter().position(|t| t == text.as_bytes()).map(|i| i as u32).ok_or_else(|| format!("no {text} token"))
    }

    /// The bytes a token prints, as llama.cpp's token_to_piece gives them. Control and unknown tokens print nothing.
    pub fn piece(&self, id: u32) -> Vec<u8> {
        let text = &self.tokens[id as usize];
        match self.types[id as usize] {
            TYPE_UNKNOWN | TYPE_CONTROL => Vec::new(),
            TYPE_USER_DEFINED => text.clone(),
            // the vocabulary stores every byte as one code point
            _ => match std::str::from_utf8(text) {
                Ok(t) => t.chars().filter_map(|c| self.byte_to_cpt.iter().position(|&b| b == c as u32).map(|b| b as u8)).collect(),
                Err(_) => text.clone(),
            },
        }
    }

    /// The text of a token; None if it is a control token or holds a part of a character.
    pub fn text(&self, id: u32) -> Option<String> {
        String::from_utf8(self.piece(id)).ok().filter(|t| !t.is_empty())
    }

    /// `add_special` adds BOS if the model asks for it. `parse_special` turns the text of control tokens into those tokens.
    pub fn tokenize(&self, text: &[u8], add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.push(self.bos.expect("`from_gguf` checks it"));
        }
        for frag in self.partition(text, parse_special) {
            match frag {
                Fragment::Token(id) => out.push(id),
                Fragment::Raw(start, len) => self.bpe(&text[start..start + len], &mut out),
            }
        }
        out
    }

    /// Cuts the text at special tokens. Longer tokens are matched first, each one over the whole text.
    fn partition(&self, text: &[u8], parse_special: bool) -> Vec<Fragment> {
        let mut frags = Vec::new();
        if !text.is_empty() {
            frags.push(Fragment::Raw(0, text.len()));
        }
        for &id in &self.special {
            if !parse_special && matches!(self.types[id as usize], TYPE_CONTROL | TYPE_UNKNOWN) {
                continue;
            }
            let needle = &self.tokens[id as usize];
            let mut next = Vec::with_capacity(frags.len());
            for frag in frags {
                let Fragment::Raw(mut start, mut len) = frag else {
                    next.push(frag);
                    continue;
                };
                while let Some(at) = find(&text[start..start + len], needle) {
                    if at > 0 {
                        next.push(Fragment::Raw(start, at));
                    }
                    next.push(Fragment::Token(id));
                    start += at + needle.len();
                    len -= at + needle.len();
                }
                if len > 0 {
                    next.push(Fragment::Raw(start, len));
                }
            }
            frags = next;
        }
        frags
    }

    fn rank(&self, word: &[u8], l: &Symbol, r: &Symbol, key: &mut Vec<u8>) -> Option<u32> {
        key.clear();
        key.extend_from_slice(&word[l.start..l.start + l.n]);
        key.push(0);
        key.extend_from_slice(&word[r.start..r.start + r.n]);
        self.ranks.get(key.as_slice()).copied()
    }

    fn bpe(&self, text: &[u8], out: &mut Vec<u32>) {
        let cpts = unicode::decode(text);
        let mut word = Vec::new();
        let mut utf8 = Vec::new();
        let mut key = Vec::new();
        let mut symbols: Vec<Symbol> = Vec::new();
        let mut queue = BinaryHeap::new();
        let mut at = 0;

        for n_cpts in (self.cut)(&cpts) {
            // the word in the vocabulary's alphabet: every byte of its UTF-8 form becomes one codepoint
            utf8.clear();
            cpts[at..at + n_cpts].iter().for_each(|&c| unicode::encode(c, &mut utf8));
            at += n_cpts;
            word.clear();
            utf8.iter().for_each(|&b| unicode::encode(self.byte_to_cpt[b as usize], &mut word));

            // a word that is itself a token is not merged (ignore_merges)
            if let Some(&id) = self.token_to_id.get(word.as_slice()) {
                out.push(id);
                continue;
            }

            symbols.clear();
            queue.clear();
            let mut off = 0;
            while off < word.len() {
                // every codepoint of the alphabet is below U+0800: one or two bytes
                let n = if word[off] < 0x80 { 1 } else { 2 };
                let i = symbols.len() as i32;
                off += n;
                symbols.push(Symbol { start: off - n, n, prev: i - 1, next: if off == word.len() { -1 } else { i + 1 } });
            }

            // lowest rank first, then the leftmost pair
            let push = |symbols: &[Symbol], left: i32, right: i32, queue: &mut BinaryHeap<_>, key: &mut Vec<u8>| {
                if left == -1 || right == -1 {
                    return;
                }
                let (l, r) = (&symbols[left as usize], &symbols[right as usize]);
                if let Some(rank) = self.rank(&word, l, r, key) {
                    queue.push(Reverse((rank, left, right, l.n + r.n)));
                }
            };
            for i in 1..symbols.len() as i32 {
                push(&symbols, i - 1, i, &mut queue, &mut key);
            }

            while let Some(Reverse((_, left, right, size))) = queue.pop() {
                let (l, r) = (symbols[left as usize], symbols[right as usize]);
                // skip pairs whose symbols were merged away since they were queued
                if l.n == 0 || r.n == 0 || l.n + r.n != size {
                    continue;
                }
                symbols[left as usize].n += r.n;
                symbols[left as usize].next = r.next;
                symbols[right as usize].n = 0;
                if r.next >= 0 {
                    symbols[r.next as usize].prev = left;
                }
                push(&symbols, l.prev, left, &mut queue, &mut key);
                push(&symbols, left, r.next, &mut queue, &mut key);
            }

            for s in symbols.iter().filter(|s| s.n > 0) {
                let piece = &word[s.start..s.start + s.n];
                match self.token_to_id.get(piece) {
                    Some(&id) => out.push(id),
                    // llama.cpp falls back to one lookup per byte and drops the bytes that are not tokens
                    None => out.extend(piece.iter().filter_map(|&b| self.token_to_id.get(&[b][..]).copied())),
                }
            }
        }
    }
}
