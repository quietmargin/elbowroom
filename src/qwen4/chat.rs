//! The model's chats: its template as code, and the tokens its replies are made of. The template is
//! `tokenizer.chat_template` of the GGUF.

use crate::chat_form::{ChatForm, ReplyForm, Thinking};
use crate::json::Json;
use crate::output::Part;
use crate::qwen4::reply::{Output, Tok};
use crate::template::{trim, Chat, Message, Role};
use crate::tokenizer::Tokenizer;

pub const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

pub struct Form {
    message_start: u32,
    think_end: u32,
    call_start: u32,
    call_end: u32,
}

impl Form {
    pub fn new(tok: &Tokenizer) -> Result<Form, String> {
        Ok(Form {
            message_start: tok.id("<|im_start|>")?,
            think_end: tok.id("</think>")?,
            call_start: tok.id("<tool_call>")?,
            call_end: tok.id("</tool_call>")?,
        })
    }
}

/// The prompt ends inside the reasoning, unless reasoning is off or a given answer is continued.
fn thinks(chat: &Chat) -> bool {
    chat.add_generation_prompt && chat.effort != "off"
}

impl ChatForm for Form {
    fn efforts(&self) -> &'static [&'static str] {
        &EFFORTS
    }

    fn render(&self, chat: &Chat) -> (String, Vec<(usize, usize)>) {
        render(chat)
    }

    /// The last one is the reply's.
    fn message_starts(&self, prompt: &[u32]) -> Vec<usize> {
        let mut starts: Vec<usize> = prompt.iter().enumerate().filter(|(i, t)| **t == self.message_start && *i > 0).map(|(i, _)| i).collect();
        starts.pop();
        starts
    }

    fn thinking(&self, chat: &Chat) -> Option<Thinking> {
        thinks(chat).then_some(Thinking { start: None, end: self.think_end })
    }

    fn reply<'t>(&self, chat: &'t Chat) -> Box<dyn ReplyForm + 't> {
        Box::new(Reply { think_end: self.think_end, call_start: self.call_start, call_end: self.call_end, output: Output::new(thinks(chat), &chat.tools) })
    }

    fn sample(&self) -> &'static str {
        "<|im_start|>user\nList some common tools and what they are used for.<|im_end|>\n<|im_start|>assistant\n"
    }
}

struct Reply<'t> {
    think_end: u32,
    call_start: u32,
    call_end: u32,
    output: Output<'t>,
}

impl ReplyForm for Reply<'_> {
    fn push(&mut self, token: u32, piece: &[u8]) -> Vec<Part> {
        self.output.push(match token {
            t if t == self.think_end => Tok::ThinkEnd,
            t if t == self.call_start => Tok::CallStart,
            t if t == self.call_end => Tok::CallEnd,
            _ => Tok::Bytes(piece),
        })
    }

    fn finish(&mut self) -> Vec<Part> {
        self.output.finish()
    }
}

/// The messages in the order they are printed. Tool results that follow each other are put in the order of
/// the calls of the assistant message before them, if each names one of those calls.
fn ordered(chat: &Chat) -> Vec<&Message> {
    let mut out: Vec<&Message> = Vec::with_capacity(chat.messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < chat.messages.len() {
        let m = &chat.messages[i];
        if m.role != Role::Tool {
            if m.role == Role::Assistant {
                call_ids = m.tool_calls.iter().filter_map(|c| c.id.as_deref()).collect();
            }
            out.push(m);
            i += 1;
            continue;
        }
        let run_end = chat.messages[i..].iter().position(|m| m.role != Role::Tool).map_or(chat.messages.len(), |n| i + n);
        let run = &chat.messages[i..run_end];
        let places: Vec<Option<usize>> = run.iter().map(|m| m.tool_call_id.as_deref().and_then(|id| call_ids.iter().position(|c| *c == id))).collect();
        let mut order: Vec<usize> = (0..run.len()).collect();
        if places.iter().all(Option::is_some) {
            order.sort_by_key(|&k| places[k]);
        }
        out.extend(order.into_iter().map(|k| &run[k]));
        i = run_end;
    }
    out
}

/// The prompt, and for each image in it where its rows go (a byte offset, between the image's start and
/// end tokens) and which of `images` it is, in the prompt's order.
pub fn render(chat: &Chat) -> (String, Vec<(usize, usize)>) {
    let mut places = Vec::new();
    let mut put = |p: &mut String, m: &Message| {
        let mut done = 0;
        for &(at, image) in &m.images {
            *p += &m.content[done..at];
            *p += "<|vision_start|>";
            places.push((p.len(), image));
            *p += "<|vision_end|>";
            done = at;
        }
        *p += &m.content[done..];
    };
    let mut p = format!("<|im_start|>system\nReasoning effort is set to {}.", chat.effort);
    if !chat.tools.is_empty() {
        p += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for tool in &chat.tools {
            p += &tool.dump_spaced();
            p += "\n";
        }
        p += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        p += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    p += "<|im_end|>\n";

    let messages = ordered(chat);
    let last_user = if chat.preserve_thinking { None } else { messages.iter().rposition(|m| m.role == Role::User) };
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::System | Role::User => {
                p += if m.role == Role::System { "<|im_start|>system\n" } else { "<|im_start|>user\n" };
                put(&mut p, m);
                p += "<|im_end|>\n";
            }
            Role::Assistant => {
                let reasoning = if last_user.is_some_and(|u| i < u) { "" } else { trim(&m.reasoning) };
                p += "<|im_start|>assistant\n<think>";
                p += reasoning;
                p += "</think>";
                p += trim(&m.content);
                for call in &m.tool_calls {
                    p += "<tool_call>\n<function=";
                    p += &call.name;
                    p += ">\n";
                    for (name, value) in &call.arguments {
                        p += "<parameter=";
                        p += name;
                        p += ">\n";
                        match value {
                            Json::Str(s) => p += s,
                            other => p += &other.dump_spaced(),
                        }
                        p += "\n</parameter>\n";
                    }
                    p += "</function>\n</tool_call>";
                }
                if i + 1 < messages.len() || chat.add_generation_prompt {
                    p += "<|im_end|>\n";
                }
            }
            Role::Tool => {
                p += "<|im_start|>tool\n";
                put(&mut p, m);
                p += "\n<|im_end|>\n";
            }
        }
    }
    if chat.add_generation_prompt {
        p += "<|im_start|>assistant\n<think>";
        if chat.effort == "off" {
            p += "</think>";
        }
    }
    (p, places)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    fn chat(body: &str) -> Result<Chat, String> {
        Chat::from_request(&Json::parse(body).unwrap(), &EFFORTS, "high")
    }

    fn prompt(body: &str) -> Result<String, String> {
        chat(body).map(|c| render(&c).0)
    }

    #[test]
    fn plain_chat() {
        let p = prompt(r#"{"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":" Hi \n"},{"role":"assistant","content":"\n Hello. ","reasoning_content":" A greeting.\n"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#).unwrap();
        assert_eq!(p, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n Hi \n<|im_end|>\n<|im_start|>assistant\n<think>A greeting.</think>Hello.<|im_end|>\n<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n<think>");
    }

    #[test]
    fn efforts() {
        let with = |extra: &str| prompt(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#));
        let tail = |extra: &str| with(extra).unwrap().split_once("<|im_end|>").unwrap().0.to_string() + with(extra).unwrap().rsplit_once('\n').unwrap().1;
        assert_eq!(tail(""), "<|im_start|>system\nReasoning effort is set to high.<think>");
        assert_eq!(tail(r#","reasoning_effort":"xhigh""#), "<|im_start|>system\nReasoning effort is set to xhigh.<think>");
        assert_eq!(tail(r#","reasoning_effort":"low""#), "<|im_start|>system\nReasoning effort is set to low.<think>");
        let with_default = |extra: &str, default| {
            Chat::from_request(&Json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)).unwrap(), &EFFORTS, default)
                .unwrap()
                .effort
        };
        assert_eq!(with_default("", "low"), "low");
        assert_eq!(with_default(r#","reasoning_effort":"xhigh""#, "low"), "xhigh");
        assert_eq!(with_default(r#","reasoning_effort":"off""#, "low"), "off");
        assert_eq!(with_default("", "off"), "off");
        assert_eq!(with_default(r#","chat_template_kwargs":{"enable_thinking":true}"#, "off"), "high");
        assert_eq!(tail(r#","reasoning_effort":"none""#), "<|im_start|>system\nReasoning effort is set to off.<think></think>");
        assert_eq!(tail(r#","chat_template_kwargs":{"enable_thinking":false}"#), "<|im_start|>system\nReasoning effort is set to off.<think></think>");
        assert_eq!(
            tail(r#","chat_template_kwargs":{"reasoning_effort":"low"},"reasoning_effort":"xhigh""#),
            "<|im_start|>system\nReasoning effort is set to xhigh.<think>"
        );
        assert!(with(r#","reasoning_effort":"medium""#).is_err());
        assert!(with(r#","reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}"#).is_err());
        assert!(with(r#","chat_template_kwargs":{"enable_thinking":"yes"}"#).is_err());
    }

    #[test]
    fn tools_and_calls() {
        let p = prompt(r#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"z":{"type":"number","default":0.5}}}}},{"name":"bare"}],
            "messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"z\": 1.5, \"s\": \"two\\nlines\", \"o\": {\"k\": [1, null]}}"}},{"id":"b","function":{"name":"g","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","tool_call_id":"a","content":"first"}]}"#).unwrap();
        let (head, rest) = p.split_once("<|im_end|>\n").unwrap();
        assert!(head.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"properties\": {\"z\": {\"type\": \"number\", \"default\": 0.5}}}}}\n{\"type\": \"function\", \"function\": {\"name\": \"bare\"}}\n</tools>\n"));
        assert!(head.ends_with("</function>\n</tool_call>"));
        assert_eq!(rest, "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n<parameter=z>\n1.5\n</parameter>\n<parameter=s>\ntwo\nlines\n</parameter>\n<parameter=o>\n{\"k\": [1, null]}\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>assistant\n<think>");
    }

    #[test]
    fn tool_results_keep_their_order_if_one_names_no_call() {
        let p = prompt(r#"{"messages":[{"role":"user","content":"go"},{"role":"assistant","content":"","tool_calls":[{"id":"a","function":{"name":"f","arguments":""}},{"id":"b","function":{"name":"f"}}]},
            {"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","content":"first"}]}"#).unwrap();
        assert!(p.contains("<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n"));
    }

    #[test]
    fn reasoning_left_out_before_the_last_user_turn() {
        let p = prompt(r#"{"chat_template_kwargs":{"preserve_thinking":false},"messages":[{"role":"user","content":"1"},{"role":"assistant","content":"a","reasoning_content":"r1"},{"role":"user","content":"2"},{"role":"assistant","content":"","reasoning_content":"r2","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"t"}]}"#).unwrap();
        assert!(p.contains("<think></think>a<|im_end|>"));
        assert!(p.contains("<think>r2</think><tool_call>"));
    }

    #[test]
    fn a_last_assistant_message_is_left_open() {
        let p = prompt(r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hel"}]}"#).unwrap();
        assert!(p.ends_with("<|im_start|>assistant\n<think></think>Hel"));
        assert!(prompt(r#"{"messages":[{"role":"assistant","content":"a"},{"role":"assistant","content":"b"}]}"#).is_err());
    }

    #[test]
    fn images_stand_where_their_parts_do() {
        let part = r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}"#;
        let other = r#"{"type":"image_url","image_url":"data:image/jpeg;base64,eA=="}"#;
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"One."}},{{"type":"text","text":"Two."}},{part},{other},{{"type":"text","text":"Three."}}]}}]}}"#
        );
        let chat = chat(&body).unwrap();
        assert_eq!(chat.images, [b"hello".to_vec(), b"x".to_vec()]);
        let (text, places) = render(&chat);
        // a newline between two texts, none next to an image
        assert!(text.contains("One.\nTwo.<|vision_start|><|vision_end|><|vision_start|><|vision_end|>Three.<|im_end|>"), "{text}");
        let start = "<|vision_start|>".len();
        let first = text.find("<|vision_start|>").unwrap() + start;
        assert_eq!(places, [(first, 0), (first + "<|vision_end|>".len() + start, 1)]);
        // without an image the parts are joined as they are
        assert!(prompt(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"One."},{"type":"text","text":"Two."}]}]}"#)
            .unwrap()
            .contains("One.Two."));
        for bad in [
            format!(r#"{{"messages":[{{"role":"user","content":"x"}},{{"role":"assistant","content":[{part}]}}]}}"#),
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}"#.to_string(),
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png,abc"}}]}]}"#.to_string(),
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"eA==","format":"wav"}}]}]}"#.to_string(),
        ] {
            assert!(prompt(&bad).is_err(), "{bad} was rendered");
        }
    }
}
