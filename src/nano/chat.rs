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

    /// Images are not in it: the engine takes none for this model yet.
    fn render(&self, chat: &Chat) -> (String, Vec<(usize, usize)>) {
        (render(chat), Vec::new())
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
/// one turn, their texts with an empty line between.
pub fn render(chat: &Chat) -> String {
    let mut p = String::new();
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
                let texts: Vec<&str> = turn.iter().map(|m| m.content.as_str()).filter(|t| !t.is_empty()).collect();
                p += &format!("[INST]{}[/INST]", texts.join("\n\n"));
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
                named.chain(others).for_each(|m| p += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", m.content));
                ids.clear();
            }
        }
    }
    p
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
        Chat::from_request(&Json::parse(body).unwrap(), &EFFORTS, "high").map(|c| render(&c))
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
    fn efforts() {
        let with = |extra: &str| text(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#));
        assert!(with(r#","reasoning_effort":"max""#).unwrap().contains("\"max\""));
        for refused in [r#","reasoning_effort":"none""#, r#","reasoning_effort":"xhigh""#, r#","chat_template_kwargs":{"enable_thinking":false}"#] {
            assert!(with(refused).is_err(), "{refused} was taken");
        }
    }
}
