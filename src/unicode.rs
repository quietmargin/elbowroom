//! Codepoint handling that matches llama.cpp's src/unicode.cpp, including its quirks.
//! The tokenizer must agree with llama.cpp token for token, so do not "fix" behavior here.

use crate::unicode_data::{RANGES, WHITESPACE};

// the bits of llama.cpp's unicode_cpt_flags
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
        out.extend_from_slice(&[0xF0 | (cpt >> 18) as u8, 0x80 | (cpt >> 12 & 0x3F) as u8, 0x80 | (cpt >> 6 & 0x3F) as u8, 0x80 | (cpt & 0x3F) as u8]);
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
            if b"stmd".iter().any(|&c| c as u32 == n1) {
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
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || is(f, NUMBER)) && (is(f, LETTER | ACCENT_MARK) || is(fl(pos + 1), LETTER | ACCENT_MARK)) {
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

/// Letters that `char::is_lowercase` counts though their category is Lm or Lo, first and last of each range.
const LOWERCASE_CASELESS: [(u32, u32); 25] = [
    (0xAA, 0xAA),
    (0xBA, 0xBA),
    (0x2B0, 0x2B8),
    (0x2C0, 0x2C1),
    (0x2E0, 0x2E4),
    (0x37A, 0x37A),
    (0x10FC, 0x10FC),
    (0x1D2C, 0x1D6A),
    (0x1D78, 0x1D78),
    (0x1D9B, 0x1DBF),
    (0x2071, 0x2071),
    (0x207F, 0x207F),
    (0x2090, 0x209C),
    (0x2C7C, 0x2C7D),
    (0xA69C, 0xA69D),
    (0xA770, 0xA770),
    (0xA7F2, 0xA7F4),
    (0xA7F8, 0xA7F9),
    (0xAB5C, 0xAB5F),
    (0xAB69, 0xAB69),
    (0x10780, 0x10780),
    (0x10783, 0x10785),
    (0x10787, 0x107B0),
    (0x107B2, 0x107BA),
    (0x1E030, 0x1E06D),
];

/// Whether a letter or mark may stand in the upper and in the lower part of a word of `split_tekken`:
/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}].
fn case_parts(cpt: u32) -> (bool, bool) {
    let f = flags(cpt);
    if f & ACCENT_MARK != 0 {
        return (true, true);
    }
    let Some(c) = char::from_u32(cpt).filter(|_| f & LETTER != 0) else {
        return (false, false);
    };
    let caseless = LOWERCASE_CASELESS.iter().any(|&(first, last)| (first..=last).contains(&cpt));
    // a title-case letter is neither upper nor lower case, and changes both ways
    let title = !c.is_lowercase() && !c.to_uppercase().eq([c]);
    (caseless || !c.is_lowercase(), caseless || !(c.is_uppercase() || title))
}

/// Word lengths, in codepoints, of Mistral's pre-tokenizer (`tekken-num3`), for the regex in its tekken.json:
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|
/// \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// llama.cpp knows upper and lower case only for a to z here, so it cuts words of other scripts elsewhere.
pub fn split_tekken(cpts: &[u32]) -> Vec<usize> {
    let mut words = Vec::new();
    let mut pos = 0;
    while pos < cpts.len() {
        let n = tekken_word(&cpts[pos..]);
        words.push(n);
        pos += n;
    }
    words
}

/// The length of the first word of `s`, which is not empty.
fn tekken_word(s: &[u32]) -> usize {
    let run = |from: usize, test: &dyn Fn(u32) -> bool| s[from..].iter().take_while(|c| test(**c)).count();
    let has = |c: u32, mask: u16| flags(c) & mask != 0;
    let line_end = |c: u32| c == '\r' as u32 || c == '\n' as u32;
    let upper = |c: u32| case_parts(c).0;
    let lower = |c: u32| case_parts(c).1;

    // the character before a word goes with it, if it is no letter, digit or end of line
    let lead = !line_end(s[0]) && !has(s[0], LETTER | NUMBER);
    let starts = if lead { &[1, 0][..] } else { &[0][..] };
    // upper then lower case, with at least one that can be lower; the regex gives back upper ones until there is one
    for &at in starts {
        let n = run(at, &upper);
        if let Some(k) = (at..=at + n).rev().find(|k| s.get(*k).is_some_and(|c| lower(*c))) {
            return k + run(k, &lower);
        }
    }
    for &at in starts {
        let n = run(at, &upper);
        if n > 0 {
            return at + n;
        }
    }

    // digits in threes, counted from the right
    let digits = run(0, &|c| has(c, NUMBER));
    if digits > 0 {
        return (digits - 1) % 3 + 1;
    }

    let space = (s[0] == ' ' as u32) as usize;
    let signs = run(space, &|c| !has(c, WHITESPACE_FLAG | LETTER | NUMBER));
    if signs > 0 {
        let end = space + signs;
        return end + run(end, &|c| line_end(c) || c == '/' as u32);
    }

    let blanks = run(0, &|c| has(c, WHITESPACE_FLAG));
    if let Some(last) = s[..blanks].iter().rposition(|c| line_end(*c)) {
        return last + 1;
    }
    // the last blank goes with the word after it
    if blanks > 1 && blanks < s.len() {
        blanks - 1
    } else {
        blanks.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<String> {
        split_by(split_qwen35, s)
    }

    fn split_by(cut: fn(&[u32]) -> Vec<usize>, s: &str) -> Vec<String> {
        let cpts = decode(s.as_bytes());
        let mut out = Vec::new();
        let mut at = 0;
        for n in cut(&cpts) {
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

    #[test]
    fn tekken_splits_like_its_regex() {
        let split = |s| split_by(split_tekken, s);
        assert_eq!(split("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(split("1234567 12"), ["1", "234", "567", " ", "12"]);
        assert_eq!(split("parseHTTPRequest"), ["parse", "HTTPRequest"]);
        assert_eq!(split("etéÉtage"), ["eté", "Étage"]);
        assert_eq!(split("it's //\n x  y"), ["it", "'s", " //\n", " x", " ", " y"]);
        assert_eq!(split("\u{4e2d}AB"), ["\u{4e2d}", "AB"]);
        assert_eq!(split("a\u{1c5}b"), ["a", "\u{1c5}b"]);
        assert_eq!(split("a \n\n b  "), ["a", " \n\n", " b", "  "]);
    }
}
