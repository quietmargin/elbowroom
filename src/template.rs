//! The model's chat template as code: a chat request in the form of `/v1/chat/completions` becomes the prompt text.
//! It follows `tokenizer.chat_template` of the GGUF and what llama-server does to a request before it renders it.
//! `elbowroom check-template` compares it with prompts that llama-server rendered (`tools/template-ref.py`).

use crate::json::Json;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Vec<(String, Json)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The images of `content`: where in it (a byte offset) and which of `Chat::images`. Not for an assistant.
    pub images: Vec<(usize, usize)>,
    /// Assistant only.
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    /// Tool only: the call this is the result of.
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Chat {
    pub messages: Vec<Message>,
    /// The image files of the request, PNG or JPEG, as they were sent.
    pub images: Vec<Vec<u8>>,
    /// Each one as the template prints it, an object with `type` and `function`.
    pub tools: Vec<Json>,
    /// `xhigh`, `high`, `low` or `off`.
    pub effort: &'static str,
    /// False: reasoning of assistant turns before the last user turn is left out.
    pub preserve_thinking: bool,
    /// False: the prompt ends after the last message. A last assistant message is then left open, to be continued.
    pub add_generation_prompt: bool,
}

/// What Python's `str.strip` takes off, which is what the template's `trim` does.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn trim(s: &str) -> &str {
    s.trim_matches(is_space)
}

pub fn effort_name(s: &str) -> Option<&'static str> {
    ["xhigh", "high", "low", "off"].into_iter().find(|e| *e == s)
}

/// The bytes of standard base64 text; white space is passed over.
fn base64(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut bits, mut ended) = (0u32, 0, false);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                ended = true;
                continue;
            }
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err("not base64".to_string()),
        };
        if ended {
            return Err("not base64".to_string());
        }
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    // what is left over must be padding bits
    if bits >= 6 || acc & ((1 << bits) - 1) != 0 {
        return Err("not base64".to_string());
    }
    Ok(out)
}

/// The file of an `image_url` part. Only a `data:` URL in base64 is read; nothing is fetched.
fn image_of(part: &Json) -> Result<Vec<u8>, String> {
    let url = match part.get("image_url") {
        Some(Json::Str(s)) => s.as_str(),
        Some(o) => o.get("url").and_then(Json::as_str).unwrap_or(""),
        None => "",
    };
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("an image must be a data: URL in base64; a file path or an address is not fetched".to_string());
    };
    let (head, data) = rest.split_once(',').ok_or("an image's data: URL has no comma")?;
    if !head.ends_with(";base64") {
        return Err("an image's data: URL must be base64".to_string());
    }
    let bytes = base64(data).map_err(|e| format!("an image's data: URL is {e}"))?;
    if bytes.is_empty() {
        return Err("an image's data: URL is empty".to_string());
    }
    Ok(bytes)
}

/// The text of a `content` or `reasoning_content`: a string, or a list of strings and text parts.
/// With `images`, parts of type image_url are taken too: each file is added to `images.0`, and its place in
/// the text and its number to `images.1`. As llama-server has it, a message with an image gets a new line
/// between two text parts that follow each other, and no other message does.
fn text_of(v: Option<&Json>, what: &str, mut images: Option<(&mut Vec<Vec<u8>>, &mut Vec<(usize, usize)>)>) -> Result<String, String> {
    match v {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(parts)) => {
            let kind_of = |part: &Json| part.get("type").and_then(Json::as_str).map(str::to_string);
            let with_image = parts.iter().any(|p| kind_of(p).as_deref() == Some("image_url"));
            let mut out = String::new();
            let (mut after_image, mut any_image) = (false, false);
            for part in parts {
                let text = match (part, kind_of(part).as_deref()) {
                    (Json::Str(s), _) => s.as_str(),
                    (_, Some("text")) => part.get("text").and_then(Json::as_str).unwrap_or(""),
                    (_, Some("image_url")) if images.is_some() => {
                        let (files, places) = images.as_mut().unwrap();
                        places.push((out.len(), files.len()));
                        files.push(image_of(part).map_err(|e| format!("{what}: {e}"))?);
                        (after_image, any_image) = (true, true);
                        continue;
                    }
                    (_, Some(kind @ ("image" | "image_url" | "video" | "video_url" | "input_video" | "audio" | "audio_url" | "input_audio"))) => {
                        return Err(format!("{what}: a part of type {kind} is not supported"))
                    }
                    (_, kind) => return Err(format!("{what}: unexpected part type {}", kind.unwrap_or("(none)"))),
                };
                if with_image && !after_image && (any_image || !out.is_empty()) {
                    out.push('\n');
                }
                after_image = false;
                out += text;
            }
            Ok(out)
        }
        Some(_) => Err(format!("{what}: expected a string or a list of parts")),
    }
}

fn id_of(v: Option<&Json>) -> Option<String> {
    match v {
        Some(Json::Str(s)) => Some(s.clone()),
        Some(Json::Int(i)) => Some(i.to_string()),
        _ => None,
    }
}

fn tool_call(v: &Json) -> Result<ToolCall, String> {
    // the function's name and arguments are in `function`, or beside the id
    let f = match v.get("function") {
        Some(f @ Json::Obj(_)) => f,
        _ => v,
    };
    let name = f.get("name").and_then(Json::as_str).unwrap_or("").to_string();
    let arguments = match f.get("arguments") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Obj(o)) => o.clone(),
        Some(Json::Str(s)) if trim(s).is_empty() => Vec::new(),
        // the usual form: the arguments as JSON text
        Some(Json::Str(s)) => match Json::parse(s).map_err(|e| format!("arguments of the call of {name}: {e}"))? {
            Json::Obj(o) => o,
            _ => return Err(format!("arguments of the call of {name}: expected an object")),
        },
        Some(_) => return Err(format!("arguments of the call of {name}: expected an object")),
    };
    Ok(ToolCall { id: id_of(v.get("id")), name, arguments })
}

fn message(v: &Json, files: &mut Vec<Vec<u8>>) -> Result<Message, String> {
    let role = match v.get("role").and_then(Json::as_str) {
        Some("system" | "developer") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        other => return Err(format!("unexpected message role {}; supported roles are system, developer, user, assistant and tool", other.unwrap_or("(none)"))),
    };
    let mut m = Message { role, content: String::new(), images: Vec::new(), reasoning: String::new(), tool_calls: Vec::new(), tool_call_id: None };
    match role {
        Role::Assistant => {
            if v.get("content").is_none() && v.get("tool_calls").is_none() {
                return Err("an assistant message must contain content or tool_calls".to_string());
            }
            m.content = text_of(v.get("content"), "assistant content", None)?;
            m.reasoning = text_of(v.get("reasoning_content"), "reasoning_content", None)?;
            match v.get("tool_calls") {
                None | Some(Json::Null) => {}
                Some(Json::Arr(calls)) => m.tool_calls = calls.iter().map(tool_call).collect::<Result<_, _>>()?,
                Some(_) => return Err("tool_calls: expected a list".to_string()),
            }
        }
        _ => {
            if v.get("content").is_none() {
                return Err("all non-assistant messages must contain content".to_string());
            }
            m.content = text_of(v.get("content"), "content", Some((files, &mut m.images)))?;
            if role == Role::Tool {
                m.tool_call_id = id_of(v.get("tool_call_id"));
            }
        }
    }
    Ok(m)
}

impl Chat {
    /// Reads the body of a chat request: `messages`, `tools`, `reasoning_effort`, `add_generation_prompt`, and
    /// `enable_thinking`, `reasoning_effort` and `preserve_thinking` in `chat_template_kwargs`.
    pub fn from_request(body: &Json) -> Result<Chat, String> {
        Chat::from_request_or(body, "high")
    }

    /// The same; `default` is the effort of a request that names none and does not turn thinking on or off.
    pub fn from_request_or(body: &Json, default: &'static str) -> Result<Chat, String> {
        let list = body.get("messages").ok_or("'messages' is required")?.as_array().ok_or("expected 'messages' to be an array")?;
        let mut images = Vec::new();
        let messages: Vec<Message> = list.iter().map(|m| message(m, &mut images)).collect::<Result<_, _>>()?;
        let n = messages.len();
        if n >= 2 && messages[n - 1].role == Role::Assistant && messages[n - 2].role == Role::Assistant {
            return Err("cannot have 2 or more assistant messages at the end of the list".to_string());
        }

        let mut tools = Vec::new();
        match body.get("tools") {
            None | Some(Json::Null) => {}
            Some(Json::Arr(list)) => {
                for tool in list {
                    if tool.as_object().is_none() {
                        return Err("unexpected tool spec, expected a function schema object".to_string());
                    }
                    tools.push(match tool.get("function") {
                        Some(_) if tool.get("type").and_then(Json::as_str) == Some("function") => tool.clone(),
                        Some(f) => Json::Obj(vec![("type".to_string(), Json::Str("function".to_string())), ("function".to_string(), f.clone())]),
                        None => Json::Obj(vec![("type".to_string(), Json::Str("function".to_string())), ("function".to_string(), tool.clone())]),
                    });
                }
            }
            Some(_) => return Err("expected 'tools' to be an array".to_string()),
        }

        let kwargs = body.get("chat_template_kwargs");
        let kwarg = |key: &str| kwargs.and_then(|k| k.get(key)).filter(|v| !v.is_null());
        let mut enable_thinking = match kwarg("enable_thinking") {
            None => None,
            Some(Json::Bool(b)) => Some(*b),
            Some(_) => return Err("unexpected enable_thinking, expected true, false or null".to_string()),
        };
        let mut effort = match kwarg("reasoning_effort") {
            None => None,
            Some(v) => Some(v.as_str().and_then(effort_name).ok_or("unexpected reasoning effort; supported efforts are xhigh, high, low and off")?),
        };
        let preserve_thinking = match kwarg("preserve_thinking") {
            None => true,
            Some(Json::Bool(b)) => *b,
            Some(_) => return Err("unexpected preserve_thinking, expected true, false or null".to_string()),
        };
        // the request's own field goes over the one in chat_template_kwargs
        match body.get("reasoning_effort") {
            None | Some(Json::Null) => {}
            Some(Json::Str(s)) if s.is_empty() => {}
            Some(Json::Str(s)) if s == "none" || s == "off" => {
                enable_thinking = Some(false);
                effort = None;
            }
            Some(Json::Str(s)) => match effort_name(s) {
                Some(e) => effort = Some(e),
                None => return Err(format!("reasoning_effort \"{s}\" is not supported by the chat template, supported levels: low, high, xhigh")),
            },
            Some(_) => return Err("expected 'reasoning_effort' to be a string".to_string()),
        }
        let effort = match (enable_thinking, effort) {
            (Some(true), Some("off")) => return Err("conflicting thinking settings: enable_thinking=true with reasoning_effort=off".to_string()),
            (Some(false), Some(e)) if e != "off" => return Err(format!("conflicting thinking settings: enable_thinking=false with reasoning_effort={e}")),
            (Some(false), _) => "off",
            (Some(true), None) if default == "off" => "high",
            (_, e) => e.unwrap_or(default),
        };

        let add_generation_prompt = match body.get("add_generation_prompt") {
            None | Some(Json::Null) => true,
            Some(Json::Bool(b)) => *b,
            Some(_) => return Err("expected 'add_generation_prompt' to be true or false".to_string()),
        };
        // a last assistant message is continued, as llama-server does it
        let add_generation_prompt = add_generation_prompt && messages.last().is_none_or(|m| m.role != Role::Assistant);
        Ok(Chat { messages, images, tools, effort, preserve_thinking, add_generation_prompt })
    }

    /// The messages in the order they are printed. Tool results that follow each other are put in the order of
    /// the calls of the assistant message before them, if each names one of those calls.
    fn ordered(&self) -> Vec<&Message> {
        let mut out: Vec<&Message> = Vec::with_capacity(self.messages.len());
        let mut call_ids: Vec<&str> = Vec::new();
        let mut i = 0;
        while i < self.messages.len() {
            let m = &self.messages[i];
            if m.role != Role::Tool {
                if m.role == Role::Assistant {
                    call_ids = m.tool_calls.iter().filter_map(|c| c.id.as_deref()).collect();
                }
                out.push(m);
                i += 1;
                continue;
            }
            let run_end = self.messages[i..].iter().position(|m| m.role != Role::Tool).map_or(self.messages.len(), |n| i + n);
            let run = &self.messages[i..run_end];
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

    pub fn render(&self) -> String {
        self.render_images().0
    }

    /// The prompt, and for each image in it where its rows go (a byte offset, between the image's start and
    /// end tokens) and which of `images` it is, in the prompt's order.
    pub fn render_images(&self) -> (String, Vec<(usize, usize)>) {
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
        let mut p = format!("<|im_start|>system\nReasoning effort is set to {}.", self.effort);
        if !self.tools.is_empty() {
            p += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for tool in &self.tools {
                p += &tool.dump_spaced();
                p += "\n";
            }
            p += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
            p += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        }
        p += "<|im_end|>\n";

        let messages = self.ordered();
        let last_user = if self.preserve_thinking { None } else { messages.iter().rposition(|m| m.role == Role::User) };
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
                    if i + 1 < messages.len() || self.add_generation_prompt {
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
        if self.add_generation_prompt {
            p += "<|im_start|>assistant\n<think>";
            if self.effort == "off" {
                p += "</think>";
            }
        }
        (p, places)
    }
}

/// Renders every case of a cases file and compares with the files `tools/template-ref.py` wrote: the text, the
/// token ids if a tokenizer is given, and that a request llama-server refused is refused here too.
pub fn check(cases_path: &str, ref_dir: &str, tok: Option<&crate::tokenizer::Tokenizer>) -> Result<(), String> {
    let text = std::fs::read_to_string(cases_path).map_err(|e| format!("{cases_path}: {e}"))?;
    let cases = Json::parse(&text)?;
    let cases = cases.as_object().ok_or("the cases file is not an object")?;
    let (mut bad, mut tokens) = (0, 0);
    for (name, body) in cases {
        let read = |ext: &str| std::fs::read(format!("{ref_dir}/{name}.{ext}")).ok();
        let got = Chat::from_request(body).map(|c| c.render());
        let line = match (read("txt"), read("error"), &got) {
            (None, None, _) => "NO REFERENCE".to_string(),
            (None, Some(_), Err(e)) => format!("ok        refused: {e}"),
            (None, Some(_), Ok(_)) => "MISMATCH  rendered, the reference is a refusal".to_string(),
            (Some(_), _, Err(e)) => format!("MISMATCH  refused: {e}"),
            (Some(want), _, Ok(p)) if want != p.as_bytes() => {
                let at = want.iter().zip(p.as_bytes()).position(|(a, b)| a != b).unwrap_or(want.len().min(p.len()));
                format!("MISMATCH  text differs at byte {at}")
            }
            (Some(_), _, Ok(p)) => match (tok, read("tokens")) {
                (None, _) => "ok        text".to_string(),
                (Some(_), None) => "NO REFERENCE for the tokens".to_string(),
                (Some(tok), Some(want)) => {
                    let ids = tok.tokenize(p.as_bytes(), true, true);
                    let ours = ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
                    tokens += ids.len();
                    if ours.as_bytes() == String::from_utf8_lossy(&want).trim_end().as_bytes() {
                        format!("ok        text, {} tokens", ids.len())
                    } else {
                        "MISMATCH  tokens differ".to_string()
                    }
                }
            },
        };
        if !line.starts_with("ok") {
            bad += 1;
        }
        println!("{line}  {name}");
    }
    println!("{} cases, {tokens} tokens compared, {bad} not ok", cases.len());
    if bad == 0 {
        Ok(())
    } else {
        Err(format!("{bad} cases not ok"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(body: &str) -> Result<String, String> {
        Chat::from_request(&Json::parse(body).unwrap()).map(|c| c.render())
    }

    #[test]
    fn plain_chat() {
        let p = render(r#"{"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":" Hi \n"},{"role":"assistant","content":"\n Hello. ","reasoning_content":" A greeting.\n"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#).unwrap();
        assert_eq!(p, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n Hi \n<|im_end|>\n<|im_start|>assistant\n<think>A greeting.</think>Hello.<|im_end|>\n<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n<think>");
    }

    #[test]
    fn efforts() {
        let with = |extra: &str| render(&format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#));
        let tail = |extra: &str| with(extra).unwrap().split_once("<|im_end|>").unwrap().0.to_string() + with(extra).unwrap().rsplit_once('\n').unwrap().1;
        assert_eq!(tail(""), "<|im_start|>system\nReasoning effort is set to high.<think>");
        assert_eq!(tail(r#","reasoning_effort":"xhigh""#), "<|im_start|>system\nReasoning effort is set to xhigh.<think>");
        assert_eq!(tail(r#","reasoning_effort":"low""#), "<|im_start|>system\nReasoning effort is set to low.<think>");
        let with_default = |extra: &str, default| {
            Chat::from_request_or(&Json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)).unwrap(), default).unwrap().effort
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
        let p = render(r#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"z":{"type":"number","default":0.5}}}}},{"name":"bare"}],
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
        let p = render(r#"{"messages":[{"role":"user","content":"go"},{"role":"assistant","content":"","tool_calls":[{"id":"a","function":{"name":"f","arguments":""}},{"id":"b","function":{"name":"f"}}]},
            {"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","content":"first"}]}"#).unwrap();
        assert!(p.contains("<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n"));
    }

    #[test]
    fn reasoning_left_out_before_the_last_user_turn() {
        let p = render(r#"{"chat_template_kwargs":{"preserve_thinking":false},"messages":[{"role":"user","content":"1"},{"role":"assistant","content":"a","reasoning_content":"r1"},{"role":"user","content":"2"},{"role":"assistant","content":"","reasoning_content":"r2","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"t"}]}"#).unwrap();
        assert!(p.contains("<think></think>a<|im_end|>"));
        assert!(p.contains("<think>r2</think><tool_call>"));
    }

    #[test]
    fn a_last_assistant_message_is_left_open() {
        let p = render(r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hel"}]}"#).unwrap();
        assert!(p.ends_with("<|im_start|>assistant\n<think></think>Hel"));
        assert!(render(r#"{"messages":[{"role":"assistant","content":"a"},{"role":"assistant","content":"b"}]}"#).is_err());
    }

    #[test]
    fn refusals() {
        for bad in [
            r#"{}"#,
            r#"{"messages":{}}"#,
            r#"{"messages":[{"role":"robot","content":"x"}]}"#,
            r#"{"messages":[{"role":"user"}]}"#,
            r#"{"messages":[{"role":"assistant"}]}"#,
            r#"{"messages":[{"role":"user","content":5}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"tools":["f"]}"#,
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]}"#,
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{"}}]}]}"#,
        ] {
            assert!(render(bad).is_err(), "{bad} was rendered");
        }
    }

    #[test]
    fn base64_as_sent() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
        assert_eq!(base64("/+8=").unwrap(), [0xff, 0xef]);
        assert_eq!(base64("").unwrap(), b"");
        // some senders leave the padding out
        assert_eq!(base64("aGVsbG8").unwrap(), b"hello");
        for bad in ["aGV=bG8h", "a*Vs", "a==="] {
            assert!(base64(bad).is_err(), "{bad} was taken");
        }
    }

    #[test]
    fn images_stand_where_their_parts_do() {
        let part = r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}"#;
        let other = r#"{"type":"image_url","image_url":"data:image/jpeg;base64,eA=="}"#;
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"One."}},{{"type":"text","text":"Two."}},{part},{other},{{"type":"text","text":"Three."}}]}}]}}"#
        );
        let chat = Chat::from_request(&Json::parse(&body).unwrap()).unwrap();
        assert_eq!(chat.images, [b"hello".to_vec(), b"x".to_vec()]);
        let (text, places) = chat.render_images();
        // a newline between two texts, none next to an image
        assert!(text.contains("One.\nTwo.<|vision_start|><|vision_end|><|vision_start|><|vision_end|>Three.<|im_end|>"), "{text}");
        let start = "<|vision_start|>".len();
        let first = text.find("<|vision_start|>").unwrap() + start;
        assert_eq!(places, [(first, 0), (first + "<|vision_end|>".len() + start, 1)]);
        // without an image the parts are joined as they are
        assert!(render(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"One."},{"type":"text","text":"Two."}]}]}"#)
            .unwrap()
            .contains("One.Two."));
        for bad in [
            format!(r#"{{"messages":[{{"role":"user","content":"x"}},{{"role":"assistant","content":[{part}]}}]}}"#),
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}"#.to_string(),
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png,abc"}}]}]}"#.to_string(),
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"eA==","format":"wav"}}]}]}"#.to_string(),
        ] {
            assert!(render(&bad).is_err(), "{bad} was rendered");
        }
    }
}
