//! The model's replies, taken apart token by token: the prompt ends inside the reasoning, `</think>` ends it, and a tool
//! call is XML between two tokens.

use crate::json::Json;
use crate::output::{Part, Text};
use crate::template::ToolCall;

/// A generated token, as far as the reply's form goes.
pub enum Tok<'a> {
    /// `</think>`
    ThinkEnd,
    /// `<tool_call>`
    CallStart,
    /// `</tool_call>`
    CallEnd,
    /// the bytes any other token prints
    Bytes(&'a [u8]),
}

#[derive(PartialEq)]
enum State {
    Reasoning,
    Content,
    Call,
}

pub struct Output<'a> {
    state: State,
    text: Text,
    call: Vec<u8>,
    /// the request's tools, as the template prints them; with none, a tool call stays text
    tools: &'a [Json],
}

impl<'a> Output<'a> {
    /// `reasoning`: the prompt ends inside the reasoning.
    pub fn new(reasoning: bool, tools: &'a [Json]) -> Output<'a> {
        Output { state: if reasoning { State::Reasoning } else { State::Content }, text: Text::default(), call: Vec::new(), tools }
    }

    fn part(&self, text: String, out: &mut Vec<Part>) {
        if !text.is_empty() {
            out.push(if self.state == State::Reasoning { Part::Reasoning(text) } else { Part::Content(text) });
        }
    }

    /// A call's text between its two tokens: the call, or the text as content if it is not in the template's form.
    fn close_call(&mut self, closed: bool, out: &mut Vec<Part>) {
        let raw = String::from_utf8_lossy(&std::mem::take(&mut self.call)).into_owned();
        self.state = State::Content;
        match if closed { parse_call(&raw, self.tools) } else { None } {
            Some(call) => out.push(Part::Call(call)),
            None => {
                let text = self.text.take(format!("<tool_call>{raw}{}", if closed { "</tool_call>" } else { "" }));
                self.part(text, out);
            }
        }
    }

    /// Takes the next token and returns the parts that are ready now, often none.
    pub fn push(&mut self, t: Tok) -> Vec<Part> {
        let mut out = Vec::new();
        match (&self.state, t) {
            (State::Reasoning, Tok::ThinkEnd) => {
                let rest = self.text.end();
                self.part(rest, &mut out);
                self.state = State::Content;
            }
            (State::Content, Tok::CallStart) if !self.tools.is_empty() => {
                // text that stopped inside a character ends here
                let rest = self.text.cut_off();
                self.part(rest, &mut out);
                self.state = State::Call;
            }
            (State::Call, Tok::CallEnd) => self.close_call(true, &mut out),
            (State::Call, Tok::Bytes(b)) => self.call.extend_from_slice(b),
            (State::Call, Tok::CallStart) => self.call.extend_from_slice(b"<tool_call>"),
            (State::Call, Tok::ThinkEnd) => self.call.extend_from_slice(b"</think>"),
            (_, t) => {
                let bytes: &[u8] = match t {
                    Tok::Bytes(b) => b,
                    Tok::ThinkEnd => b"</think>",
                    Tok::CallStart => b"<tool_call>",
                    Tok::CallEnd => b"</tool_call>",
                };
                let text = self.text.push(bytes);
                self.part(text, &mut out);
            }
        }
        out
    }

    /// The end of the reply.
    pub fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        if self.state == State::Call {
            self.close_call(false, &mut out);
        }
        let rest = self.text.end();
        self.part(rest, &mut out);
        out
    }
}

/// The JSON types a tool's schema allows for a parameter; empty if it does not say.
fn allowed<'t>(tools: &'t [Json], function: &str, parameter: &str) -> Vec<&'t str> {
    let ty = tools
        .iter()
        .filter_map(|t| t.get("function"))
        .find(|f| f.get("name").and_then(Json::as_str) == Some(function))
        .and_then(|f| f.get("parameters")?.get("properties")?.get(parameter)?.get("type"));
    match ty {
        Some(Json::Str(s)) => vec![s.as_str()],
        Some(Json::Arr(a)) => a.iter().filter_map(Json::as_str).collect(),
        _ => Vec::new(),
    }
}

/// A parameter's text as a value. The template prints a string as it is and every other value as JSON, so the
/// text alone does not say which it was: the schema's type decides, and without one what reads as JSON is JSON.
fn value(text: &str, types: &[&str]) -> Json {
    if types == ["string"] {
        return Json::str(text);
    }
    let fits = |v: &Json| {
        let name = match v {
            Json::Null => "null",
            Json::Bool(_) => "boolean",
            Json::Int(_) => "integer",
            Json::Float(_) => "number",
            Json::Arr(_) => "array",
            Json::Obj(_) => "object",
            Json::Str(_) => return false,
        };
        types.is_empty() || types.contains(&name) || (name == "integer" && types.contains(&"number"))
    };
    match Json::parse(text) {
        Ok(v) if fits(&v) => v,
        _ => Json::str(text),
    }
}

/// `<function=name>`, then `<parameter=name>`, a line break, the value, a line break, `</parameter>` for each
/// argument, then `</function>`.
fn parse_call(raw: &str, tools: &[Json]) -> Option<ToolCall> {
    let body = raw.trim().strip_prefix("<function=")?.strip_suffix("</function>")?;
    let (name, mut rest) = body.split_once('>')?;
    let mut arguments: Vec<(String, Json)> = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        // a value may hold the closing text itself: it ends where the next parameter or the end follows
        let mut from = 0;
        let end = loop {
            let at = from + after[from..].find("</parameter>")?;
            let next = after[at + "</parameter>".len()..].trim_start();
            if next.is_empty() || next.starts_with("<parameter=") {
                break at;
            }
            from = at + 1;
        };
        let text = &after[..end];
        let text = text.strip_prefix('\n').unwrap_or(text);
        let text = text.strip_suffix('\n').unwrap_or(text);
        arguments.push((key.to_string(), value(text, &allowed(tools, name, key))));
        rest = &after[end + "</parameter>".len()..];
    }
    Some(ToolCall { id: None, name: name.to_string(), arguments })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Json> {
        vec![Json::parse(r#"{"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"},"f":{"type":"number"},"maybe":{"type":["string","null"]},"list":{"type":"array"}}}}}"#).unwrap()]
    }

    fn run(reasoning: bool, tools: &[Json], toks: Vec<Tok>) -> Vec<Part> {
        let mut o = Output::new(reasoning, tools);
        let mut parts: Vec<Part> = toks.into_iter().flat_map(|t| o.push(t)).collect();
        parts.extend(o.finish());
        // text that came in several parts, as one
        let mut joined: Vec<Part> = Vec::new();
        for p in parts {
            match (joined.last_mut(), p) {
                (Some(Part::Reasoning(a)), Part::Reasoning(b)) => *a += &b,
                (Some(Part::Content(a)), Part::Content(b)) => *a += &b,
                (_, p) => joined.push(p),
            }
        }
        joined
    }

    fn b(s: &str) -> Tok<'_> {
        Tok::Bytes(s.as_bytes())
    }

    #[test]
    fn reasoning_then_content() {
        assert_eq!(
            run(true, &[], vec![b("\nThink"), b("ing. \n"), Tok::ThinkEnd, b("\n\nAn"), b("swer.\n")]),
            [Part::Reasoning("Thinking.".into()), Part::Content("Answer.".into())]
        );
        assert_eq!(run(false, &[], vec![b("Answer"), Tok::ThinkEnd, b(" on")]), [Part::Content("Answer</think> on".into())]);
        assert_eq!(run(true, &[], vec![b("cut off")]), [Part::Reasoning("cut off".into())]);
        assert_eq!(run(true, &[], vec![]), []);
    }

    #[test]
    fn tool_calls() {
        let tools = tools();
        let parts = run(true, &tools, vec![
            b("Edit."), Tok::ThinkEnd, b("I'll edit it.\n\n"), Tok::CallStart,
            b("\n<function=edit>\n<parameter=path>\na b.txt\n</parameter>\n<parameter=n>\n42\n</par"), b("ameter>\n<parameter=f>\n3\n</parameter>\n<parameter=maybe>\nnull\n</parameter>\n<parameter=list>\n[1, \"two\"]\n</parameter>\n<parameter=other>\n{\"k\": true}\n</parameter>\n</function>\n"),
            Tok::CallEnd, Tok::CallStart, b("\n<function=edit>\n</function>\n"), Tok::CallEnd,
        ]);
        let args = Json::parse(r#"{"path":"a b.txt","n":42,"f":3,"maybe":null,"list":[1,"two"],"other":{"k":true}}"#).unwrap();
        assert_eq!(
            parts,
            [
                Part::Reasoning("Edit.".into()),
                Part::Content("I'll edit it.".into()),
                Part::Call(ToolCall { id: None, name: "edit".into(), arguments: args.as_object().unwrap().to_vec() }),
                Part::Call(ToolCall { id: None, name: "edit".into(), arguments: Vec::new() }),
            ]
        );
    }

    #[test]
    fn a_value_is_text_where_the_schema_says_so() {
        let tools = tools();
        let call = |body: &str| match &run(false, &tools, vec![Tok::CallStart, b(body), Tok::CallEnd])[..] {
            [Part::Call(c)] => c.arguments.clone(),
            other => panic!("{other:?}"),
        };
        assert_eq!(call("<function=edit><parameter=path>\n42\n</parameter></function>"), [("path".to_string(), Json::str("42"))]);
        assert_eq!(call("<function=edit><parameter=path>\n\n two\nlines \n\n</parameter></function>"), [("path".to_string(), Json::str("\n two\nlines \n"))]);
        assert_eq!(
            call("<function=edit><parameter=path>\na </parameter> b\n</parameter>\n<parameter=n>\nx\n</parameter></function>"),
            [("path".to_string(), Json::str("a </parameter> b")), ("n".to_string(), Json::str("x"))]
        );
        assert_eq!(
            call("<function=edit><parameter=maybe>\ntrue\n</parameter><parameter=n>\n1.5\n</parameter><parameter=x>\n\"q\"\n</parameter></function>"),
            [("maybe".to_string(), Json::str("true")), ("n".to_string(), Json::str("1.5")), ("x".to_string(), Json::str("\"q\""))]
        );
        assert_eq!(call("<function=other><parameter=path>\n42\n</parameter></function>"), [("path".to_string(), Json::Int(42))]);
    }

    #[test]
    fn what_is_no_call_stays_text() {
        let tools = tools();
        assert_eq!(
            run(false, &tools, vec![b("a "), Tok::CallStart, b("not a call"), Tok::CallEnd, b(" b")]),
            [Part::Content("a <tool_call>not a call</tool_call> b".into())]
        );
        assert_eq!(
            run(false, &tools, vec![Tok::CallStart, b("\n<function=edit>\n<parameter=path>\ncut")]),
            [Part::Content("<tool_call>\n<function=edit>\n<parameter=path>\ncut".into())]
        );
        assert_eq!(
            run(false, &[], vec![b("x"), Tok::CallStart, b("<function=f></function>"), Tok::CallEnd]),
            [Part::Content("x<tool_call><function=f></function></tool_call>".into())]
        );
    }
}
