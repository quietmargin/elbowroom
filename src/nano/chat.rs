//! The model's chats: its template as code, for text, and the tokens its replies are made of. The template is
//! `tokenizer.chat_template` of the GGUF, which says of itself that it does what Mistral's own library does.

use crate::chat_form::{ChatForm, ReplyForm, Thinking};
use crate::json::{obj, Json};
use crate::nano::reply::{Mark, Output};
use crate::output::Part;
use crate::template::{Chat, Message, Role};
use crate::tokenizer::Tokenizer;

/// Its reasoning cannot be turned off.
pub const EFFORTS: [&str; 3] = ["max", "high", "low"];

pub struct Form {
    /// the tokens a message of the user, the system or a tool begins with, and those the first and the last end with
    starts: [u32; 3],
    ends: [u32; 2],
    /// each with how it is written: a control token prints nothing by itself
    marks: [(u32, Mark, &'static str); 4],
    think: Thinking,
}

impl Form {
    pub fn new(tok: &Tokenizer) -> Result<Form, String> {
        let (start, end) = (tok.id("[THINK]")?, tok.id("[/THINK]")?);
        Ok(Form {
            starts: [tok.id("[INST]")?, tok.id("[SYSTEM_PROMPT]")?, tok.id("[TOOL_RESULTS]")?],
            ends: [tok.id("[/INST]")?, tok.id("[/TOOL_RESULTS]")?],
            marks: [
                (start, Mark::ThinkStart, "[THINK]"),
                (end, Mark::ThinkEnd, "[/THINK]"),
                (tok.id("[TOOL_CALLS]")?, Mark::Call, "[TOOL_CALLS]"),
                (tok.id("[ARGS]")?, Mark::Args, "[ARGS]"),
            ],
            think: Thinking { start: Some(start), end },
        })
    }
}

impl ChatForm for Form {
    fn efforts(&self) -> &'static [&'static str] {
        &EFFORTS
    }

    fn refuses(&self, chat: &Chat) -> Option<&'static str> {
        let in_system = chat.messages.iter().any(|m| m.role == Role::System && !m.images.is_empty());
        in_system.then_some("this model takes images in messages of the user and of tools only")
    }

    /// An image's rows have no start token; `[IMG_END]` stands where the break after the last row of the grid would.
    fn render(&self, chat: &Chat) -> (String, Vec<(usize, usize)>) {
        render(chat)
    }

    /// A reply has no token of its own at its start: it is where the message before it ends.
    fn message_starts(&self, prompt: &[u32]) -> Vec<usize> {
        (1..prompt.len()).filter(|&i| self.starts.contains(&prompt[i]) || self.ends.contains(&prompt[i - 1])).collect()
    }

    fn thinking(&self, chat: &Chat) -> Option<Thinking> {
        chat.add_generation_prompt.then_some(self.think)
    }

    fn reply<'t>(&self, chat: &'t Chat) -> Box<dyn ReplyForm + 't> {
        Box::new(Reply { marks: self.marks, output: Output::new(!chat.tools.is_empty()) })
    }

    fn sample(&self) -> &'static str {
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]List some common tools and what they are used for.[/INST]"
    }
}

struct Reply {
    marks: [(u32, Mark, &'static str); 4],
    output: Output,
}

impl ReplyForm for Reply {
    fn push(&mut self, token: u32, piece: &[u8]) -> Vec<Part> {
        match self.marks.iter().find(|m| m.0 == token) {
            Some((_, mark, text)) => self.output.push(Some(*mark), text.as_bytes()),
            None => self.output.push(None, piece),
        }
    }

    fn finish(&mut self) -> Vec<Part> {
        self.output.finish()
    }
}

/// A tool as the template prints it: these three fields and no others.
fn tool(spec: &Json) -> Json {
    let f = spec.get("function").unwrap_or(spec);
    let or = |key: &str, none: Json| f.get(key).filter(|v| !v.is_null()).cloned().unwrap_or(none);
    let function = obj([("name", or("name", Json::str(""))), ("description", or("description", Json::str(""))), ("parameters", or("parameters", obj([])))]);
    obj([("type", Json::str("function")), ("function", function)])
}

/// The prompt's text, without the `<s>` the tokenizer puts before it. Messages of the same role that follow each other are
/// one turn, their texts with an empty line between. With it the place of each image's rows, see `ChatForm::render`.
pub fn render(chat: &Chat) -> (String, Vec<(usize, usize)>) {
    let (mut p, mut places) = (String::new(), Vec::new());
    let mut first_user = true;
    // the ids of the calls of the last assistant turn, for the order of their results
    let mut ids: Vec<&str> = Vec::new();
    for turn in chat.messages.chunk_by(|a, b| a.role == b.role) {
        match turn[0].role {
            Role::System => turn.iter().for_each(|m| p += &format!("[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]", m.content)),
            Role::User => {
                if std::mem::take(&mut first_user) {
                    if !chat.tools.is_empty() {
                        let tools: Vec<String> = chat.tools.iter().map(|t| tool(t).dump_spaced()).collect();
                        p += &format!("[AVAILABLE_TOOLS][{}][/AVAILABLE_TOOLS]", tools.join(", "));
                    }
                    p += &format!("[MODEL_SETTINGS]{}[/MODEL_SETTINGS]", obj([("reasoning_effort", Json::str(chat.effort))]).dump_spaced());
                }
                p += "[INST]";
                // the turn's only image goes before its text if it is the last thing in it
                let last = turn.iter().rfind(|m| !m.content.is_empty() || !m.images.is_empty());
                let ends = last.and_then(|m| m.images.last().filter(|i| i.0 == m.content.len()));
                let one = turn.iter().map(|m| m.images.len()).sum::<usize>() == 1;
                let moved = ends.filter(|_| one && turn.iter().any(|m| m.content.len() > m.breaks.len()));
                if let Some(image) = moved {
                    put_image(image.1, &mut p, &mut places);
                }
                let mut after_text = false;
                turn.iter().for_each(|m| put(m, moved.is_some(), &mut after_text, &mut p, &mut places));
                p += "[/INST]";
            }
            Role::Assistant => {
                assistant(turn, &mut p);
                let calls = || turn.iter().flat_map(|m| &m.tool_calls);
                for c in calls() {
                    p += &format!("[TOOL_CALLS]{}[ARGS]{}", c.name, Json::Obj(c.arguments.clone()).dump_spaced());
                }
                ids = calls().filter_map(|c| c.id.as_deref()).filter(|id| !id.is_empty()).collect();
                // a last answer that is to be continued stays open
                let last = turn.last().zip(chat.messages.last()).is_some_and(|(a, b)| std::ptr::eq(a, b));
                if !last || chat.add_generation_prompt {
                    p += "</s>";
                }
            }
            Role::Tool => {
                let of = |m: &Message, id: &str| m.tool_call_id.as_deref() == Some(id);
                let named = ids.iter().flat_map(|id| turn.iter().filter(move |m| of(m, id)));
                let others = turn.iter().filter(|m| !ids.iter().any(|id| of(m, id)));
                for m in named.chain(others) {
                    p += "[TOOL_RESULTS]";
                    put(m, false, &mut false, &mut p, &mut places);
                    p += "[/TOOL_RESULTS]";
                }
                ids.clear();
            }
        }
    }
    (p, places)
}

fn put_image(image: usize, p: &mut String, places: &mut Vec<(usize, usize)>) {
    places.push((p.len(), image));
    *p += "[IMG_END]";
}

/// The texts of a message and its images, unless its image stands at the start of the turn (`moved`). `after_text`: a text is
/// the last thing so far, and an empty line goes before the next message's.
fn put(m: &Message, moved: bool, after_text: &mut bool, p: &mut String, places: &mut Vec<(usize, usize)>) {
    let mut line = if *after_text { "\n\n" } else { "" };
    let mut text = |from: usize, to: usize, line: &mut &str, p: &mut String| {
        // without the new lines the template does not have
        let t: String = m.content[from..to].char_indices().filter(|(i, _)| !m.breaks.contains(&(from + i))).map(|(_, c)| c).collect();
        if !t.is_empty() {
            *p += std::mem::take(line);
            *p += &t;
            *after_text = true;
        }
    };
    let mut done = 0;
    for &(at, image) in &m.images {
        text(done, at, &mut line, p);
        done = at;
        if !moved {
            put_image(image, p, places);
            line = "";
        }
    }
    text(done, m.content.len(), &mut line, p);
    if !moved && m.images.last().is_some_and(|i| m.content[i.0..].is_empty()) {
        *after_text = false;
    }
}

/// The reasoning and the text of an assistant's turn.
fn assistant(turn: &[Message], p: &mut String) {
    // the last text of a turn without reasoning loses the spaces at its end
    let strip = turn.iter().rposition(|m| !m.content.is_empty()).filter(|_| turn.iter().all(|m| m.reasoning.is_empty()));
    let mut after_text = false;
    for (i, m) in turn.iter().enumerate() {
        if !m.reasoning.is_empty() {
            *p += &format!("[THINK]{}[/THINK]", m.reasoning);
            after_text = false;
        }
        if !m.content.is_empty() {
            *p += if after_text { "\n\n" } else { "" };
            *p += if strip == Some(i) { m.content.trim_end_matches(' ') } else { &m.content };
            after_text = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(body: &str) -> Result<String, String> {
        Chat::from_request(&Json::parse(body).unwrap(), &EFFORTS, "high").map(|c| render(&c).0)
    }

    #[test]
    fn plain_chat() {
        let p = text(
            r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":" Hi"},{"role":"user","content":"there"},{"role":"assistant","content":" Hello.  "},{"role":"user","content":"Go on"}]}"#,
        );
        assert_eq!(
            p.unwrap(),
            "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST] Hi\n\nthere[/INST] Hello.</s>[INST]Go on[/INST]"
        );
        let p = text(r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"R\n","content":"Hel "}]}"#).unwrap();
        assert!(p.ends_with("[INST]Hi[/INST][THINK]R\n[/THINK]Hel "));
    }

    #[test]
    fn tools_and_results_in_the_order_of_the_calls() {
        let p = text(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object"}}}],"reasoning_effort":"low",
            "messages":[{"role":"user","content":"go"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"a","function":{"name":"f","arguments":"{\"z\":1.5}"}},{"id":"b","function":{"name":"f","arguments":""}}]},
            {"role":"tool","content":"none"},{"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","tool_call_id":"a","content":"first"}]}"#,
        );
        assert_eq!(
            p.unwrap(),
            "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]go[/INST][TOOL_CALLS]f[ARGS]{\"z\": 1.5}[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS][TOOL_RESULTS]none[/TOOL_RESULTS]"
        );
    }

    #[test]
    fn images_stand_where_the_template_puts_them() {
        let of = |messages: &str| {
            let image = r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}"#;
            let body = format!(r#"{{"messages":[{}]}}"#, messages.replace("IMAGE", image));
            let (p, places) = render(&Chat::from_request(&Json::parse(&body).unwrap(), &EFFORTS, "high").unwrap());
            assert!(places.iter().all(|(at, _)| p[*at..].starts_with("[IMG_END]")));
            (p[p.find("[INST]").unwrap()..].to_string(), places.iter().map(|p| p.1).collect::<Vec<_>>())
        };
        let t = |s: &str| format!(r#"{{"type":"text","text":"{s}"}}"#);
        let user = |parts: &[&str]| format!(r#"{{"role":"user","content":[{}]}}"#, parts.join(","));
        let (a, b) = (&*t("a"), &*t("b"));
        // the only image, at the end, goes to the front; no new line between the texts
        assert_eq!(of(&user(&[a, b, "IMAGE"])), ("[INST][IMG_END]ab[/INST]".into(), vec![0]));
        assert_eq!(of(&[user(&[a]), user(&["IMAGE"])].join(",")), ("[INST][IMG_END]a[/INST]".into(), vec![0]));
        // elsewhere, alone or one of two it stays
        assert_eq!(of(&user(&[a, "IMAGE", b])).0, "[INST]a[IMG_END]b[/INST]");
        assert_eq!(of(&user(&["IMAGE"])).0, "[INST][IMG_END][/INST]");
        assert_eq!(of(&user(&["IMAGE", a, "IMAGE"])), ("[INST][IMG_END]a[IMG_END][/INST]".into(), vec![0, 1]));
        // an empty line between two messages only if a text comes before and after
        assert_eq!(of(&[user(&["IMAGE", a]), user(&[b])].join(",")).0, "[INST][IMG_END]a\n\nb[/INST]");
        assert_eq!(of(&[user(&[a, "IMAGE"]), user(&[b])].join(",")).0, "[INST]a[IMG_END]b[/INST]");
    }

    #[test]
    fn efforts() {
        let with = |extra: &str| text(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#));
        assert!(with(r#","reasoning_effort":"max""#).unwrap().contains("\"max\""));
        for refused in [r#","reasoning_effort":"none""#, r#","reasoning_effort":"xhigh""#, r#","chat_template_kwargs":{"enable_thinking":false}"#] {
            assert!(with(refused).is_err(), "{refused} was taken");
        }
    }
}
