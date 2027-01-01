//! The reasoning of the server's own replies, for clients that leave it out of older ones. What the card holds has it, and
//! recurrent layers cannot take tokens out of their middle: without it, everything after the first such reply is read again.

use crate::template::{Chat, Message, Role};
use std::collections::VecDeque;

/// Bytes of text kept; the oldest replies go first.
const MOST: usize = 16 << 20;

struct Reply {
    /// the id of its first tool call, which the server made up, so no other reply has it
    call: Option<String>,
    content: String,
    reasoning: String,
    /// whether the last prompt with this reply had its reasoning
    shown: bool,
}

impl Reply {
    fn bytes(&self) -> usize {
        self.content.len() + self.reasoning.len()
    }
}

#[derive(Default)]
pub struct Replies {
    /// in the order they were written
    known: VecDeque<Reply>,
}

impl Replies {
    /// A reply that was written just now.
    pub fn remember(&mut self, call: Option<&str>, content: &str, reasoning: &str) {
        // without a call only the text tells it from others
        if reasoning.is_empty() || call.is_none() && content.is_empty() {
            return;
        }
        self.known.push_back(Reply { call: call.map(str::to_string), content: content.into(), reasoning: reasoning.into(), shown: true });
        let mut bytes: usize = self.known.iter().map(Reply::bytes).sum();
        while bytes > MOST {
            bytes -= self.known.pop_front().map_or(bytes, |r| r.bytes());
        }
    }

    /// The reply that `m` is. Those before `from` are passed over where only the text tells: a chat has its replies in order.
    fn find(&self, m: &Message, from: usize) -> Option<usize> {
        match m.tool_calls.first() {
            Some(c) => c.id.as_ref().and_then(|id| self.known.iter().position(|r| r.call.as_ref() == Some(id))),
            None => (from..self.known.len()).find(|&i| self.known[i].call.is_none() && self.known[i].content == m.content),
        }
    }

    /// Each message of `chat` that is a known reply, and which one.
    fn found(&self, chat: &Chat) -> Vec<(usize, usize)> {
        let (mut from, mut out) = (0, Vec::new());
        for (at, m) in chat.messages.iter().enumerate().filter(|(_, m)| m.role == Role::Assistant) {
            if let Some(i) = self.find(m, from) {
                out.push((at, i));
                from = i + 1;
            }
        }
        out
    }

    /// Gives the replies that came back without their reasoning what the last prompt had of it. Returns which messages changed.
    pub fn fill(&self, chat: &mut Chat) -> Vec<usize> {
        let mut changed = Vec::new();
        for (at, i) in self.found(chat) {
            let (m, r) = (&mut chat.messages[at], &self.known[i]);
            if m.reasoning.is_empty() && r.shown {
                m.reasoning.clone_from(&r.reasoning);
                changed.push(at);
            }
        }
        changed
    }

    /// `chat` is what the model reads now.
    pub fn note(&mut self, chat: &Chat) {
        for (at, i) in self.found(chat) {
            self.known[i].shown = !chat.messages[at].reasoning.is_empty();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    fn chat(messages: &str) -> Chat {
        Chat::from_request(&Json::parse(&format!(r#"{{"messages":[{messages}]}}"#)).unwrap(), &["high"], "high").unwrap()
    }

    fn reasoning(c: &Chat) -> Vec<&str> {
        c.messages.iter().filter(|m| m.role == Role::Assistant).map(|m| m.reasoning.as_str()).collect()
    }

    const USER: &str = r#"{"role":"user","content":"go"}"#;

    fn call(id: &str, reasoning: &str) -> String {
        format!(
            r#"{{"role":"assistant","content":null,"reasoning_content":"{reasoning}","tool_calls":[{{"id":"{id}","function":{{"name":"f","arguments":"{{}}"}}}}]}},{{"role":"tool","tool_call_id":"{id}","content":"r"}}"#
        )
    }

    fn text(content: &str) -> String {
        format!(r#"{{"role":"assistant","content":"{content}"}},{USER}"#)
    }

    #[test]
    fn what_was_left_out_comes_back() {
        let mut known = Replies::default();
        known.remember(Some("a"), "", "A");
        known.remember(None, "Done.", "B");
        known.remember(Some("c"), "", "C");
        let mut c = chat(&[USER.into(), call("a", ""), text("Done."), call("c", "its own"), call("other", "")].join(","));
        assert_eq!(known.fill(&mut c), [1, 3]);
        assert_eq!(reasoning(&c), ["A", "B", "its own", ""]);
    }

    #[test]
    fn what_the_last_prompt_did_not_have_stays_out() {
        let mut known = Replies::default();
        known.remember(Some("a"), "", "A");
        known.remember(Some("b"), "", "B");
        known.note(&chat(&[USER.into(), call("a", ""), call("b", "B")].join(",")));
        let mut c = chat(&[USER.into(), call("a", ""), call("b", "")].join(","));
        assert_eq!(known.fill(&mut c), [3]);
    }

    #[test]
    fn equal_texts_are_told_apart_by_their_order() {
        let mut known = Replies::default();
        known.remember(None, "Done.", "first");
        known.remember(None, "Done.", "second");
        let mut c = chat(&[USER.into(), text("Done."), text("Done.")].join(","));
        known.fill(&mut c);
        assert_eq!(reasoning(&c), ["first", "second"]);
    }

    #[test]
    fn the_oldest_goes_when_there_is_too_much() {
        let mut known = Replies::default();
        let long = "x".repeat(MOST / 2);
        ["a", "b", "c"].iter().for_each(|id| known.remember(Some(id), "", &long));
        assert_eq!(known.known.iter().map(|r| r.call.as_deref()).collect::<Vec<_>>(), [Some("b"), Some("c")]);
    }
}
