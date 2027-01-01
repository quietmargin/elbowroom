//! The model's replies, taken apart token by token: reasoning is between `[THINK]` and `[/THINK]`, and a tool call is
//! `[TOOL_CALLS]`, the name, `[ARGS]` and the arguments as JSON, up to the next call or the end. The text is kept as the
//! model wrote it, since its template prints it untrimmed when it comes back.

use crate::json::Json;
use crate::output::{Part, Text};
use crate::template::ToolCall;

/// A generated token, as far as the reply's form goes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mark {
    ThinkStart,
    ThinkEnd,
    Call,
    Args,
}

enum State {
    Content,
    Reasoning,
    /// the name's bytes, and the arguments' once `[ARGS]` came
    Call(Vec<u8>, Option<Vec<u8>>),
}

pub struct Output {
    state: State,
    text: Text,
    /// without tools in the request, a tool call stays text
    tools: bool,
}

impl Output {
    pub fn new(tools: bool) -> Output {
        Output { state: State::Content, text: Text::raw(), tools }
    }

    fn part(&self, text: String, out: &mut Vec<Part>) {
        if !text.is_empty() {
            out.push(if matches!(self.state, State::Reasoning) { Part::Reasoning(text) } else { Part::Content(text) });
        }
    }

    /// Ends what came so far and goes on with `next`.
    fn turn(&mut self, next: State, out: &mut Vec<Part>) {
        let rest = self.text.end();
        self.part(rest, out);
        if let State::Call(name, args) = std::mem::replace(&mut self.state, next) {
            out.push(match call(&name, args.as_deref()) {
                Some(call) => Part::Call(call),
                // cut off, or not in the template's form
                None => {
                    let args = args.map_or(String::new(), |a| format!("[ARGS]{}", String::from_utf8_lossy(&a)));
                    Part::Content(format!("[TOOL_CALLS]{}{args}", String::from_utf8_lossy(&name)))
                }
            });
        }
    }

    /// Takes the next token, which prints `piece`.
    pub fn push(&mut self, mark: Option<Mark>, piece: &[u8]) -> Vec<Part> {
        let mut out = Vec::new();
        match (&mut self.state, mark) {
            (State::Content, Some(Mark::ThinkStart)) => self.turn(State::Reasoning, &mut out),
            (State::Reasoning, Some(Mark::ThinkEnd)) => self.turn(State::Content, &mut out),
            (_, Some(Mark::Call)) if self.tools => self.turn(State::Call(Vec::new(), None), &mut out),
            (State::Call(_, args @ None), Some(Mark::Args)) => *args = Some(Vec::new()),
            (State::Call(name, args), _) => args.as_mut().unwrap_or(name).extend_from_slice(piece),
            _ => {
                let text = self.text.push(piece);
                self.part(text, &mut out);
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        self.turn(State::Content, &mut out);
        out
    }
}

fn call(name: &[u8], args: Option<&[u8]>) -> Option<ToolCall> {
    let name = std::str::from_utf8(name).ok()?.trim();
    let args = std::str::from_utf8(args?).ok()?.trim();
    let arguments = match args {
        "" => Vec::new(),
        text => match Json::parse(text).ok()? {
            Json::Obj(o) => o,
            _ => return None,
        },
    };
    (!name.is_empty()).then(|| ToolCall { id: None, name: name.to_string(), arguments })
}

#[cfg(test)]
mod tests {
    use super::*;

    const THINK: (Option<Mark>, &str) = (Some(Mark::ThinkStart), "[THINK]");
    const END: (Option<Mark>, &str) = (Some(Mark::ThinkEnd), "[/THINK]");
    const CALL: (Option<Mark>, &str) = (Some(Mark::Call), "[TOOL_CALLS]");
    const ARGS: (Option<Mark>, &str) = (Some(Mark::Args), "[ARGS]");

    fn b(s: &str) -> (Option<Mark>, &str) {
        (None, s)
    }

    fn run(tools: bool, tokens: &[(Option<Mark>, &str)]) -> Vec<Part> {
        let mut o = Output::new(tools);
        let mut parts: Vec<Part> = tokens.iter().flat_map(|(m, s)| o.push(*m, s.as_bytes())).collect();
        parts.extend(o.finish());
        parts
    }

    fn text(s: &str) -> Part {
        Part::Content(s.into())
    }

    #[test]
    fn reasoning_then_content_as_written() {
        assert_eq!(run(false, &[THINK, b("Hm.\n"), END, b("\nYes. ")]), [Part::Reasoning("Hm.\n".into()), text("\nYes. ")]);
        assert_eq!(run(false, &[b("Yes."), END]), [text("Yes."), text("[/THINK]")]);
        assert_eq!(run(false, &[THINK, b("cut")]), [Part::Reasoning("cut".into())]);
        assert_eq!(run(false, &[]), []);
    }

    #[test]
    fn calls_end_at_the_next_one_or_at_the_end() {
        let call =
            |name: &str, args: &str| Part::Call(ToolCall { id: None, name: name.into(), arguments: Json::parse(args).unwrap().as_object().unwrap().to_vec() });
        let parts = run(true, &[THINK, b("Look."), END, CALL, b("re"), b("ad"), ARGS, b("{\"path\": "), b("\"a b\"}"), CALL, b("ls"), ARGS, b("{}")]);
        assert_eq!(parts, [Part::Reasoning("Look.".into()), call("read", r#"{"path":"a b"}"#), call("ls", "{}")]);
        // reasoning that was not closed
        assert_eq!(run(true, &[THINK, b("x"), CALL, b("f"), ARGS]), [Part::Reasoning("x".into()), call("f", "{}")]);
    }

    #[test]
    fn what_is_no_call_stays_text() {
        assert_eq!(run(true, &[CALL, b("f"), ARGS, b("{\"a\": 1")]), [text("[TOOL_CALLS]f[ARGS]{\"a\": 1")]);
        assert_eq!(run(true, &[CALL, b("f")]), [text("[TOOL_CALLS]f")]);
        assert_eq!(run(true, &[CALL, b("f"), ARGS, b("[1]")]), [text("[TOOL_CALLS]f[ARGS][1]")]);
        assert_eq!(run(false, &[CALL, b("f"), ARGS, b("{}")]), [text("[TOOL_CALLS]"), text("f"), text("[ARGS]"), text("{}")]);
    }
}
