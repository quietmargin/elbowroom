//! Conversations that wait in RAM while the card holds another one. The card has room for one; clients with several (an
//! agent and its subagents, two chats) would have each read again whenever another one came in between.

use crate::forward::{Kept, Saved};
use std::rc::Rc;

/// Fewer tokens than this are read again rather than saved for.
pub const LEAST: usize = 1024;
/// The newest copies of the carried state that go along with a conversation: the next request goes on from the last one,
/// unless the client changed an older message.
const COPIES: usize = 4;
/// Other programs may take the RAM of this share of the experts before saved conversations go: a missing expert is read from
/// the file in about a millisecond, a long conversation again in a minute.
const EXPERTS_STAY: (usize, usize) = (4, 5);

/// A conversation, on the card or off it.
#[derive(Default)]
pub struct Text {
    pub ctx: Vec<u32>,
    /// how many of them its last request had: what follows is the reply, which clients often send back changed
    pub asked: usize,
    pub kept: Vec<Rc<Kept>>,
}

/// The newest copy from which a prompt of `len` tokens can go on, of which `same` are those held.
pub fn usable(kept: &[Rc<Kept>], same: usize, len: usize) -> Option<&Rc<Kept>> {
    kept.iter().rfind(|k| k.n() > 0 && k.n() <= same && k.n() < len)
}

/// The tokens of `prompt` that need not be read if it goes on from `ctx`, of which `undo` can be taken back.
fn reach(ctx: &[u32], kept: &[Rc<Kept>], undo: usize, prompt: &[u32]) -> usize {
    let same = ctx.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if same < prompt.len() && ctx.len() - same <= undo {
        return same;
    }
    usable(kept, same, prompt.len()).map_or(0, |k| k.n())
}

struct Waiting {
    text: Text,
    saved: Saved,
}

impl Waiting {
    fn bytes(&self) -> usize {
        self.saved.bytes() + self.text.kept.iter().map(|k| k.bytes()).sum::<usize>()
    }
}

/// What to do before a prompt is read.
#[derive(Debug, PartialEq)]
pub struct Plan {
    /// the conversation on the card is saved first
    pub save: bool,
    /// the prompt goes on from this one of those that wait
    pub load: Option<usize>,
}

/// The conversations that wait, the one used longest ago first.
pub struct Shelf {
    waiting: Vec<Waiting>,
    /// bytes they may take
    most: usize,
    /// the most bytes of experts there were in RAM, and what was given up here since there were too few
    experts: usize,
    given: usize,
}

impl Shelf {
    pub fn new(most: usize) -> Shelf {
        Shelf { waiting: Vec::new(), most, experts: 0, given: 0 }
    }

    pub fn len(&self) -> usize {
        self.waiting.len()
    }

    pub fn bytes(&self) -> usize {
        self.waiting.iter().map(Waiting::bytes).sum()
    }

    /// Whether token `id` is in a conversation that waits.
    pub fn contains(&self, id: u32) -> bool {
        self.waiting.iter().any(|w| w.text.ctx.contains(&id))
    }

    /// `card`: what the card holds, of which `undo` tokens can be taken back.
    pub fn plan(&self, card: &Text, undo: usize, prompt: &[u32]) -> Plan {
        let here = reach(&card.ctx, &card.kept, undo, prompt);
        let best = self.waiting.iter().enumerate().map(|(i, w)| (reach(&w.text.ctx, &w.text.kept, 0, prompt), i)).max();
        Plan { save: self.most > 0 && card.asked >= here + LEAST, load: best.filter(|(n, _)| *n >= here + LEAST).map(|(_, i)| i) }
    }

    /// The tokens of `prompt` that need not be read, whichever conversation it goes on from; `card` as for `plan`.
    pub fn reuse(&self, (ctx, kept): (&[u32], &[Rc<Kept>]), undo: usize, prompt: &[u32]) -> usize {
        let waiting = self.waiting.iter().map(|w| reach(&w.text.ctx, &w.text.kept, 0, prompt));
        waiting.fold(reach(ctx, kept, undo, prompt), usize::max)
    }

    /// Puts a conversation last. The caller asks for `trim` once it has taken out what it needs.
    pub fn put(&mut self, mut text: Text, saved: Saved) {
        text.kept.drain(..text.kept.len().saturating_sub(COPIES));
        self.waiting.push(Waiting { text, saved });
    }

    /// The saved state of number `i`, to load.
    pub fn saved(&self, i: usize) -> &Saved {
        &self.waiting[i].saved
    }

    /// Number `i` is on the card now, for `prompt`. It waits on as well if the prompt leaves it far before its end: then it is
    /// another conversation with the same beginning.
    pub fn take(&mut self, i: usize, prompt: &[u32]) -> Text {
        let w = self.waiting.remove(i);
        if w.text.asked < reach(&w.text.ctx, &w.text.kept, 0, prompt) + LEAST {
            return w.text;
        }
        let text = Text { ctx: w.text.ctx.clone(), asked: w.text.asked, kept: w.text.kept.clone() };
        self.waiting.push(w);
        text
    }

    /// Forgets number `i`, which could not be loaded.
    pub fn forget(&mut self, i: usize) {
        self.waiting.remove(i);
    }

    /// Forgets the oldest until the rest fits. Returns how many went.
    pub fn trim(&mut self) -> usize {
        let before = self.len();
        while self.bytes() > self.most {
            self.waiting.remove(0);
        }
        before - self.len()
    }

    /// With `experts` bytes of experts in RAM now: gives up the oldest conversations if other programs took more than the
    /// experts alone should bear. The experts get the room back later, so what was given counts until they have. Returns how
    /// many went.
    pub fn share(&mut self, experts: usize) -> usize {
        self.experts = self.experts.max(experts);
        let least = self.experts / EXPERTS_STAY.1 * EXPERTS_STAY.0;
        if experts >= least {
            self.given = 0;
        }
        let before = self.len();
        while experts + self.given < least && !self.waiting.is_empty() {
            self.given += self.waiting.remove(0).bytes();
        }
        before - self.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `same` tokens that all texts share, then `own` ones of text `id`; a copy before the last token and one at `same`.
    fn text(id: u32, same: usize, own: usize) -> Text {
        let ctx: Vec<u32> = (0..same as u32).chain((0..own as u32).map(|i| 1_000_000 * id + i)).collect();
        let asked = ctx.len();
        Text { kept: [same, asked - 1].map(|n| Rc::new(Kept::new(n, 1, ()))).into(), ctx, asked }
    }

    fn with_reply(mut t: Text, n: usize) -> Text {
        t.ctx.extend(std::iter::repeat_n(7, n));
        t
    }

    fn put(s: &mut Shelf, t: Text, bytes: usize) {
        let n = t.ctx.len();
        s.put(t, Saved::new(n, bytes, ()));
    }

    #[test]
    fn a_chat_that_goes_on_stays_on_the_card() {
        let s = Shelf::new(1 << 30);
        // the client sends the long reply back changed
        let card = with_reply(text(1, 2000, 5000), 3000);
        assert_eq!(s.plan(&card, 3, &text(1, 2000, 9000).ctx), Plan { save: false, load: None });
    }

    #[test]
    fn three_take_turns() {
        let mut s = Shelf::new(1 << 30);
        let mut card = with_reply(text(1, 2000, 5000), 100);
        for (id, load) in [(2, None), (3, None), (1, Some(0)), (2, Some(0)), (3, Some(0)), (1, Some(0))] {
            let prompt = text(id, 2000, 6000).ctx;
            assert_eq!(s.plan(&card, 3, &prompt), Plan { save: true, load }, "text {id}");
            put(&mut s, card, 10);
            card = match load {
                Some(i) => s.take(i, &prompt),
                None => text(id, 2000, 5000),
            };
            assert_eq!(card.ctx[2000], 1_000_000 * id);
        }
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn a_new_text_with_the_same_beginning_leaves_the_old_one() {
        let mut s = Shelf::new(1 << 30);
        put(&mut s, text(1, 5000, 5000), 10);
        let prompt = text(2, 5000, 100).ctx;
        assert_eq!(s.plan(&Text::default(), 0, &prompt), Plan { save: false, load: Some(0) });
        s.take(0, &prompt);
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn little_is_read_again_and_none_kept_without_room() {
        let card = text(1, 2000, LEAST - 1);
        assert!(!Shelf::new(1 << 30).plan(&card, 3, &text(2, 2000, 50).ctx).save);
        assert!(!Shelf::new(0).plan(&text(1, 2000, 5000), 3, &text(2, 2000, 50).ctx).save);
    }

    #[test]
    fn the_oldest_goes_first() {
        let mut s = Shelf::new(250);
        (1..=3).for_each(|id| put(&mut s, text(id, 2000, 5000), 100));
        assert_eq!(s.trim(), 1);
        assert_eq!(s.waiting[0].text.ctx[2000], 2_000_000);
    }

    #[test]
    fn experts_go_before_conversations_and_get_their_room() {
        let mut s = Shelf::new(1000);
        (1..=3).for_each(|id| put(&mut s, text(id, 2000, 5000), 100));
        assert_eq!(s.share(1000), 0);
        assert_eq!(s.share(800), 0);
        assert_eq!(s.share(750), 1);
        // the same shortage, looked at again before the experts are back
        assert_eq!(s.share(750), 0);
        assert_eq!(s.share(600), 1);
        assert_eq!(s.share(900), 0);
        assert_eq!(s.share(790), 1);
    }
}
