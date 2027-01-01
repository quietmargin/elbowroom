//! Which tokens a draft may pick from. Reading the whole output matrix for a draft costs more than the few
//! tokens it adds are worth, so a draft picks among the first tokens of the vocabulary, which hold English and
//! code, the tokens seen so far, and every token of a script that the text uses now: the first tokens have next
//! to none of Chinese or Cyrillic. The trunk checks each draft with the whole vocabulary, so the list changes how
//! many drafts hold, not the text.

use std::collections::HashSet;

use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;

/// The scripts that get their tokens added, by the codepoints of their letters. Latin is not among them: the
/// first tokens have the common words, and measured on German and French the rest cost more than they gained.
const SCRIPTS: [&[(u32, u32)]; 12] = [
    // Han
    &[(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)],
    // Hiragana and Katakana
    &[(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)],
    // Hangul
    &[(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7A3)],
    // Cyrillic
    &[(0x0400, 0x052F)],
    // Greek
    &[(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    // Arabic
    &[(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFE)],
    // Hebrew
    &[(0x0590, 0x05FF)],
    // Armenian and Georgian
    &[(0x0530, 0x058F), (0x10A0, 0x10FF)],
    // Devanagari
    &[(0x0900, 0x097F)],
    // the other scripts of India and Sri Lanka
    &[(0x0980, 0x0DFF)],
    // Thai and Lao
    &[(0x0E00, 0x0EFF)],
    // Burmese and Khmer
    &[(0x1000, 0x109F), (0x1780, 0x17FF)],
];

/// `SCRIPTS` by number from 1; 0 for a token of none of them.
type Script = u8;

/// The script of the first letter of a token that has one.
fn script_of(text: &str) -> Script {
    let of = |c: char| SCRIPTS.iter().position(|s| s.iter().any(|&(a, b)| (a..=b).contains(&(c as u32))));
    text.chars().find_map(of).map_or(0, |i| i as Script + 1)
}

/// The scripts of the last tokens, and which are in use.
#[derive(Clone)]
struct Recent {
    ring: [Script; Recent::TOKENS],
    at: usize,
    count: [usize; SCRIPTS.len() + 1],
    used: [bool; SCRIPTS.len() + 1],
}

impl Recent {
    const TOKENS: usize = 128;
    /// So many of the last `TOKENS` put a script in use; it stays so until none is left. A name or a quoted word does not reach it.
    const TO_USE: usize = 8;

    fn new() -> Recent {
        let mut count = [0; SCRIPTS.len() + 1];
        count[0] = Recent::TOKENS;
        Recent { ring: [0; Recent::TOKENS], at: 0, count, used: [false; SCRIPTS.len() + 1] }
    }

    /// Takes the next token's script; true if a script came into use or went out of it.
    fn push(&mut self, s: Script) -> bool {
        let old = std::mem::replace(&mut self.ring[self.at], s);
        self.at = (self.at + 1) % Recent::TOKENS;
        self.count[old as usize] -= 1;
        self.count[s as usize] += 1;
        let mut changed = false;
        for i in [old, s].map(usize::from).into_iter().filter(|&i| i > 0) {
            let used = self.count[i] >= if self.used[i] { 1 } else { Recent::TO_USE };
            changed |= std::mem::replace(&mut self.used[i], used) != used;
        }
        changed
    }
}

/// A place to go back to, see `DraftList::back`.
pub struct Mark {
    seen: usize,
    recent: Recent,
}

/// What the text so far put into a list, see `DraftList::save`.
pub struct SavedList {
    seen: Vec<u32>,
    recent: Recent,
}

pub struct DraftList {
    /// the first tokens, always in the list; 0: drafts pick from the whole vocabulary and nothing is kept here
    first: usize,
    /// every token's script
    script: Vec<Script>,
    /// the tokens seen past the first ones, in order of first sight
    seen: Vec<u32>,
    is_seen: HashSet<u32>,
    recent: Recent,
    /// the tokens past the first ones, and whether they are out of date
    more: Vec<u32>,
    stale: bool,
}

impl DraftList {
    /// The whole vocabulary.
    pub fn whole() -> DraftList {
        DraftList { first: 0, script: Vec::new(), seen: Vec::new(), is_seen: HashSet::new(), recent: Recent::new(), more: Vec::new(), stale: true }
    }

    /// The first `first` tokens of a file's vocabulary of `n_vocab`, and what the text adds; 0 for the whole vocabulary.
    pub fn new(g: &Gguf, n_vocab: usize, first: usize) -> Result<DraftList, String> {
        if first == 0 {
            return Ok(DraftList::whole());
        }
        let tok = Tokenizer::from_gguf(g)?;
        // a token that is a part of a letter has no script of its own
        Ok(DraftList::of((0..n_vocab).map(|i| tok.text(i as u32).map_or(0, |t| script_of(&t))).collect(), first))
    }

    fn of(script: Vec<Script>, first: usize) -> DraftList {
        DraftList { first, script, ..DraftList::whole() }
    }

    pub fn first(&self) -> usize {
        self.first
    }

    /// Takes the next token of the text.
    pub fn see(&mut self, t: u32) {
        if self.first == 0 {
            return;
        }
        let s = self.script.get(t as usize).copied().unwrap_or(0);
        self.stale |= self.recent.push(s);
        if t as usize >= self.first && self.is_seen.insert(t) {
            self.seen.push(t);
            self.stale |= !self.recent.used[s as usize];
        }
    }

    /// The tokens past the first ones that a draft may pick, each once, and whether they are not those of the last call.
    pub fn more(&mut self) -> (&[u32], bool) {
        let changed = std::mem::replace(&mut self.stale, false);
        if changed {
            let used = |t: u32| self.recent.used[self.script.get(t as usize).copied().unwrap_or(0) as usize];
            self.more.clear();
            self.more.extend(&self.seen);
            if self.recent.used.contains(&true) {
                self.more.extend((self.first as u32..self.script.len() as u32).filter(|t| used(*t) && !self.is_seen.contains(t)));
            }
        }
        (&self.more, changed)
    }

    pub fn mark(&self) -> Mark {
        Mark { seen: self.seen.len(), recent: self.recent.clone() }
    }

    /// Whether `k` can be of the text so far.
    pub fn holds(&self, k: &Mark) -> bool {
        k.seen <= self.seen.len()
    }

    /// What the text put here, for a list with the same first tokens.
    pub fn save(&self) -> SavedList {
        SavedList { seen: self.seen.clone(), recent: self.recent.clone() }
    }

    /// As if the text of `s` had been seen and no other.
    pub fn load(&mut self, s: &SavedList) {
        self.seen.clone_from(&s.seen);
        self.is_seen = s.seen.iter().copied().collect();
        self.recent = s.recent.clone();
        self.stale = true;
    }

    /// Forgets the tokens after `k`.
    pub fn back(&mut self, k: &Mark) {
        for t in self.seen.drain(k.seen..) {
            self.is_seen.remove(&t);
        }
        self.recent = k.recent.clone();
        self.stale = true;
    }

    /// Forgets the text.
    pub fn reset(&mut self) {
        self.back(&Mark { seen: 0, recent: Recent::new() });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 40 tokens: the first 20 without a script, then ten Han, then ten Cyrillic.
    fn list() -> DraftList {
        DraftList::of((0..40).map(|i| if i < 20 { 0 } else { script_of(if i < 30 { "字" } else { "ж" }) }).collect(), 20)
    }

    fn more(l: &mut DraftList) -> Vec<u32> {
        let mut m = l.more().0.to_vec();
        m.sort_unstable();
        m
    }

    #[test]
    fn scripts_by_their_first_letter() {
        assert_eq!(script_of(" the"), 0);
        assert_eq!(script_of(" größer"), 0);
        assert_eq!(script_of("。"), 0);
        assert_eq!(script_of(" 灯塔"), script_of("字"));
        assert_ne!(script_of("ж"), script_of("字"));
        assert_ne!(script_of("の"), script_of("字"));
        assert_ne!(script_of("한"), 0);
    }

    #[test]
    fn a_few_words_add_only_themselves() {
        let mut l = list();
        for t in [1, 21, 2, 22, 21] {
            l.see(t);
        }
        assert_eq!(more(&mut l), [21, 22]);
        assert!(!l.more().1, "nothing new since");
    }

    #[test]
    fn a_saved_text_comes_back_with_its_marks() {
        let mut l = list();
        [1, 21, 35].into_iter().for_each(|t| l.see(t));
        let mark = l.mark();
        (0..Recent::TO_USE).for_each(|_| l.see(22));
        let (saved, want) = (l.save(), more(&mut l));
        l.reset();
        [36, 37, 38, 39].into_iter().for_each(|t| l.see(t));
        l.load(&saved);
        assert_eq!(more(&mut l), want);
        l.see(22);
        assert!(!l.more().1, "it knows what it has seen");
        assert!(l.holds(&mark));
        l.back(&mark);
        assert_eq!(more(&mut l), [21, 35]);
    }

    #[test]
    fn a_script_comes_and_goes() {
        let mut l = list();
        l.see(35);
        for _ in 0..Recent::TO_USE {
            l.see(21);
        }
        assert_eq!(more(&mut l), (20..30).chain([35]).collect::<Vec<u32>>());
        l.see(22);
        assert!(!l.more().1, "it was in the list with its script");
        for _ in 0..Recent::TOKENS - 1 {
            l.see(1);
        }
        assert_eq!(more(&mut l).len(), 11, "one is left among the last tokens");
        l.see(1);
        assert_eq!(more(&mut l), [21, 22, 35]);
    }

    #[test]
    fn going_back_gives_the_list_of_that_place() {
        let mut l = list();
        l.see(35);
        let k = l.mark();
        (0..20).for_each(|_| l.see(24));
        assert_eq!(more(&mut l).len(), 11);
        l.back(&k);
        assert_eq!(more(&mut l), [35]);
        (0..Recent::TO_USE as u32 - 1).for_each(|_| l.see(24));
        assert_eq!(more(&mut l), [24, 35], "what was forgotten does not count");
        l.reset();
        assert!(more(&mut l).is_empty() && !l.holds(&k));
    }

    #[test]
    fn the_whole_vocabulary_keeps_nothing() {
        let mut l = DraftList::whole();
        (0..20).for_each(|_| l.see(24));
        assert!(l.more().0.is_empty());
    }
}
