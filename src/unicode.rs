//! Codepoint handling that matches llama.cpp's src/unicode.cpp, including its quirks.
//! The tokenizer must agree with llama.cpp token for token, so do not "fix" behavior here.

use crate::unicode_data::{RANGES, WHITESPACE};

pub const NUMBER: u16 = 0x0002;
pub const LETTER: u16 = 0x0004;
pub const ACCENT_MARK: u16 = 0x0010;
pub const WHITESPACE_FLAG: u16 = 0x0100;

/// Category flags of a codepoint. Never 0 for a codepoint below 0x110000.
pub fn flags(cpt: u32) -> u16 {
    if cpt >= 0x110000 {
        return 0x0001;
    }
    let i = RANGES.partition_point(|&(start, _)| start <= cpt) - 1;
    let ws = if WHITESPACE.binary_search(&cpt).is_ok() { WHITESPACE_FLAG } else { 0 };
    RANGES[i].1 | ws
}

/// UTF-8 to codepoints. An invalid byte becomes U+FFFD and decoding resumes at the next byte.
/// Surrogates in 3-byte form are accepted, as llama.cpp accepts them.
pub fn decode(s: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    let cont = |j: usize| j < s.len() && s[j] & 0xC0 == 0x80;
    while i < s.len() {
        let b = s[i] as u32;
        let mut ok = None;
        if b & 0x80 == 0 {
            ok = Some((b, 1));
        } else if b & 0x40 == 0 {
            // continuation byte without a lead byte
        } else if b & 0x20 == 0 {
            if cont(i + 1) {
                let c = (b & 0x1F) << 6 | (s[i + 1] as u32 & 0x3F);
                if c >= 0x80 {
                    ok = Some((c, 2));
                }
            }
        } else if b & 0x10 == 0 {
            if cont(i + 1) && cont(i + 2) {
                let c = (b & 0x0F) << 12 | (s[i + 1] as u32 & 0x3F) << 6 | (s[i + 2] as u32 & 0x3F);
                if c >= 0x800 {
                    ok = Some((c, 3));
                }
            }
        } else if b & 0x08 == 0 && cont(i + 1) && cont(i + 2) && cont(i + 3) {
            let c = (b & 0x07) << 18 | (s[i + 1] as u32 & 0x3F) << 12 | (s[i + 2] as u32 & 0x3F) << 6 | (s[i + 3] as u32 & 0x3F);
            if (0x10000..=0x10FFFF).contains(&c) {
                ok = Some((c, 4));
            }
        }
        match ok {
            Some((c, n)) => {
                out.push(c);
                i += n;
            }
            None => {
                out.push(0xFFFD);
                i += 1;
            }
        }
    }
    out
}

pub fn encode(cpt: u32, out: &mut Vec<u8>) {
    if cpt < 0x80 {
        out.push(cpt as u8);
    } else if cpt < 0x800 {
        out.extend_from_slice(&[0xC0 | (cpt >> 6) as u8, 0x80 | (cpt & 0x3F) as u8]);
    } else if cpt < 0x10000 {
        out.extend_from_slice(&[0xE0 | (cpt >> 12) as u8, 0x80 | (cpt >> 6 & 0x3F) as u8, 0x80 | (cpt & 0x3F) as u8]);
    } else {
        out.extend_from_slice(&[
            0xF0 | (cpt >> 18) as u8,
            0x80 | (cpt >> 12 & 0x3F) as u8,
            0x80 | (cpt >> 6 & 0x3F) as u8,
            0x80 | (cpt & 0x3F) as u8,
        ]);
    }
}

/// GPT-2 byte encoding: the codepoint that stands for each raw byte in the vocabulary.
pub fn byte_to_cpt() -> [u32; 256] {
    let mut map = [0u32; 256];
    let mut n = 0;
    for ch in 0..256u32 {
        let printable = (0x21..=0x7E).contains(&ch) || (0xA1..=0xAC).contains(&ch) || (0xAE..=0xFF).contains(&ch);
        if printable {
            map[ch as usize] = ch;
        } else {
            map[ch as usize] = 256 + n;
            n += 1;
        }
    }
    map
}

/// Word lengths, in codepoints, of the qwen35/qwen4 pre-tokenizer.
/// Port of unicode_regex_split_custom_qwen35(), which stands for the regex
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn split_qwen35(cpts: &[u32]) -> Vec<usize> {
    const OUT_OF_RANGE: u32 = 0xFFFF_FFFF;
    let end = cpts.len();
    let get = |pos: usize| if pos < end { cpts[pos] } else { OUT_OF_RANGE };
    let fl = |pos: usize| if pos < end { flags(cpts[pos]) } else { 0 };
    let lower = |c: u32| if (b'A' as u32..=b'Z' as u32).contains(&c) { c + 32 } else { c };
    let is = |f: u16, mask: u16| f & mask != 0;
    const WORDLIKE: u16 = WHITESPACE_FLAG | LETTER | ACCENT_MARK | NUMBER;

    let mut words = Vec::new();
    let mut prev_end = 0;
    let mut add = |pos: usize, words: &mut Vec<usize>| {
        if pos > prev_end {
            words.push(pos - prev_end);
        }
        prev_end = pos;
    };

    let mut pos = 0;
    while pos < end {
        let cpt = get(pos);
        let f = fl(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < end {
            let n1 = lower(get(pos + 1));
            if [b's', b't', b'm', b'd'].iter().any(|&c| c as u32 == n1) {
                pos += 2;
                add(pos, &mut words);
                continue;
            }
            if pos + 2 < end {
                let n2 = lower(get(pos + 2));
                let pair = |a: u8, b: u8| n1 == a as u32 && n2 == b as u32;
                if pair(b'r', b'e') || pair(b'v', b'e') || pair(b'l', b'l') {
                    pos += 3;
                    add(pos, &mut words);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || is(f, NUMBER))
            && (is(f, LETTER | ACCENT_MARK) || is(fl(pos + 1), LETTER | ACCENT_MARK))
        {
            pos += 1;
            while is(fl(pos), LETTER | ACCENT_MARK) {
                pos += 1;
            }
            add(pos, &mut words);
            continue;
        }

        // \p{N}
        if is(f, NUMBER) {
            pos += 1;
            add(pos, &mut words);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let mut f2 = if cpt == ' ' as u32 { fl(pos + 1) } else { f };
        if !is(f2, WORDLIKE) && f != 0 {
            if cpt == ' ' as u32 {
                pos += 1;
            }
            while !is(f2, WORDLIKE) && f2 != 0 {
                pos += 1;
                f2 = fl(pos);
            }
            while get(pos) == '\r' as u32 || get(pos) == '\n' as u32 {
                pos += 1;
            }
            add(pos, &mut words);
            continue;
        }

        let mut n_ws = 0;
        let mut last_end_r_or_n = 0;
        while is(fl(pos + n_ws), WHITESPACE_FLAG) {
            let c = get(pos + n_ws);
            if c == '\r' as u32 || c == '\n' as u32 {
                last_end_r_or_n = pos + n_ws + 1;
            }
            n_ws += 1;
        }

        // \s*[\r\n]+
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add(pos, &mut words);
            continue;
        }

        // \s+(?!\S)
        if n_ws > 1 && get(pos + n_ws) != OUT_OF_RANGE {
            pos += n_ws - 1;
            add(pos, &mut words);
            continue;
        }

        // \s+
        if n_ws > 0 {
            pos += n_ws;
            add(pos, &mut words);
            continue;
        }

        pos += 1;
        add(pos, &mut words);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<String> {
        let cpts = decode(s.as_bytes());
        let mut out = Vec::new();
        let mut at = 0;
        for n in split_qwen35(&cpts) {
            let mut b = Vec::new();
            cpts[at..at + n].iter().for_each(|&c| encode(c, &mut b));
            out.push(String::from_utf8(b).unwrap());
            at += n;
        }
        assert_eq!(at, cpts.len());
        out
    }

    #[test]
    fn flags_of_known_codepoints() {
        assert!(flags('a' as u32) & LETTER != 0);
        assert!(flags('7' as u32) & NUMBER != 0);
        assert!(flags(' ' as u32) & WHITESPACE_FLAG != 0);
        assert!(flags(0x0301) & ACCENT_MARK != 0);
        assert!(flags(0x4E2D) & LETTER != 0);
        assert!(flags(0x3000) & WHITESPACE_FLAG != 0);
    }

    #[test]
    fn decode_replaces_invalid_bytes() {
        assert_eq!(decode(b"a\xFFb"), vec!['a' as u32, 0xFFFD, 'b' as u32]);
        assert_eq!(decode(b"\xC3"), vec![0xFFFD]);
        assert_eq!(decode("é€😀".as_bytes()), vec![0xE9, 0x20AC, 0x1F600]);
        assert_eq!(decode(b"\xC0\x80"), vec![0xFFFD, 0xFFFD]);
    }

    #[test]
    fn encode_round_trips() {
        for c in [0x41, 0xE9, 0x20AC, 0x1F600] {
            let mut b = Vec::new();
            encode(c, &mut b);
            assert_eq!(decode(&b), vec![c]);
        }
    }

    #[test]
    fn byte_map_matches_gpt2() {
        let m = byte_to_cpt();
        assert_eq!(m[b' ' as usize], 0x120); // the G with a dot
        assert_eq!(m[b'\n' as usize], 0x10A);
        assert_eq!(m[b'A' as usize], 0x41);
        assert_eq!(m[0xAD], 0x143);
    }

    #[test]
    fn splits_like_the_regex() {
        assert_eq!(split("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(split("it's 123"), ["it", "'s", " ", "1", "2", "3"]);
        assert_eq!(split("a  b"), ["a", " ", " b"]);
        assert_eq!(split("x\n\n  y"), ["x", "\n\n", " ", " y"]);
        assert_eq!(split("end  "), ["end", "  "]);
        assert_eq!(split("f(x);\n"), ["f", "(x", ");\n"]);
        assert_eq!(split("We'LL"), ["We", "'LL"]);
    }
}
