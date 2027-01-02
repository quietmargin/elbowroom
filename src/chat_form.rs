//! What the server asks of a model's way to write chats: a request becomes a prompt, and a reply comes apart into
//! reasoning, content and tool calls.

use crate::output::Part;
use crate::template::Chat;

/// Where a reply's reasoning is.
#[derive(Clone, Copy)]
pub struct Thinking {
    /// the token the reply must begin with for there to be any; None if the prompt ends inside the reasoning
    pub start: Option<u32>,
    pub end: u32,
}

pub trait ChatForm {
    /// The reasoning efforts the model takes, the most first; with "off" if its reasoning can be turned off.
    fn efforts(&self) -> &'static [&'static str];

    /// Why the model's template does not take this chat, if it does not.
    fn refuses(&self, _chat: &Chat) -> Option<&'static str> {
        None
    }

    /// The prompt, and for each image in it where its rows go (a byte offset, between the image's start and end tokens) and
    /// which of `Chat::images` it is, in the prompt's order.
    fn render(&self, chat: &Chat) -> (String, Vec<(usize, usize)>);

    /// The places in a prompt where its messages start, rising: without the first token, and without the reply's own start.
    fn message_starts(&self, prompt: &[u32]) -> Vec<usize>;

    /// None if the reply to this request has no reasoning.
    fn thinking(&self, chat: &Chat) -> Option<Thinking>;

    /// For the tokens of the reply to this request.
    fn reply<'t>(&self, chat: &'t Chat) -> Box<dyn ReplyForm + 't>;

    /// A short prompt, for a reply nobody reads.
    fn sample(&self) -> &'static str;
}

pub trait ReplyForm {
    /// Takes the next token, which prints `piece`, and returns the parts that are ready now, often none.
    fn push(&mut self, token: u32, piece: &[u8]) -> Vec<Part>;

    /// The end of the reply.
    fn finish(&mut self) -> Vec<Part>;
}
