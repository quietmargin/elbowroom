//! A reply in parts, as the chat API gives it: reasoning, content and tool calls, so that a stream can send each as it
//! comes. How a model writes them is its own, see `ReplyForm`.

use crate::template::ToolCall;

/// A part of the reply, ready to send.
#[derive(Debug, PartialEq)]
pub enum Part {
    Reasoning(String),
    Content(String),
    Call(ToolCall),
}

/// Text from token pieces: a character that is split over tokens waits for its last byte. Trimmed, unless `raw`: the white
/// space at the start is left out, and white space waits for text to follow it.
#[derive(Default)]
pub struct Text {
    wait: Vec<u8>,
    space: String,
    begun: bool,
    raw: bool,
}

impl Text {
    /// Text that is kept as the model wrote it.
    pub fn raw() -> Text {
        Text { raw: true, ..Text::default() }
    }

    pub fn push(&mut self, piece: &[u8]) -> String {
        self.wait.extend_from_slice(piece);
        let whole = match std::str::from_utf8(&self.wait) {
            Ok(_) => self.wait.len(),
            // an unfinished character at the end waits; bytes that can be no character go out as they are
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.wait.len(),
        };
        let new = String::from_utf8_lossy(&self.wait[..whole]).into_owned();
        self.wait.drain(..whole);
        self.take(new)
    }

    pub fn take(&mut self, new: String) -> String {
        if self.raw {
            return new;
        }
        let all = std::mem::take(&mut self.space) + &new;
        let text = all.trim_end_matches(crate::template::is_space);
        self.space = all[text.len()..].to_string();
        let text = if self.begun { text } else { text.trim_start_matches(crate::template::is_space) };
        self.begun |= !text.is_empty();
        text.to_string()
    }

    /// A character that waits for its last byte, as far as it came.
    pub fn cut_off(&mut self) -> String {
        let rest = String::from_utf8_lossy(&std::mem::take(&mut self.wait)).into_owned();
        self.take(rest)
    }

    /// What still waits, at the end of the part. The white space at its end is dropped.
    pub fn end(&mut self) -> String {
        let out = self.cut_off();
        *self = Text { raw: self.raw, ..Text::default() };
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_trimmed_and_whole() {
        let mut t = Text::default();
        assert_eq!(t.push(b"\n\n "), "");
        assert_eq!(t.push(b" a "), "a");
        assert_eq!(t.push(&"ä".as_bytes()[..1]), "");
        assert_eq!(t.push(&"ä".as_bytes()[1..]), " ä");
        let wave = "👋".as_bytes();
        assert_eq!(t.push(&wave[..3]), "");
        assert_eq!(t.push(&[wave[3], b'\n']), "👋");
        assert_eq!(t.push(&[0xff, b'x']), "\n\u{fffd}x");
        assert_eq!(t.push(b" \n"), "");
        assert_eq!(t.push(&wave[..2]), "");
        assert_eq!(t.end(), " \n\u{fffd}");
        assert_eq!(t.push(b"  "), "");
        assert_eq!(t.end(), "");
    }
}
