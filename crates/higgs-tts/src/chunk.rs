//! Sentence-aware chunking of long targets. The backbone reads roughly
//! 130 Chinese characters in one prompt and drifts beyond that (skipping
//! ahead, then babble), so a target is split into sentence groups of at
//! most `budget` tokens — about 20 s of speech each.

use anyhow::{ensure, Result};

use crate::tokenizer::HiggsTokenizer;

/// Default budget: ≈ 100 Chinese characters ≈ 20 s of speech.
pub const DEFAULT_CHUNK_TOKENS: usize = 75;
/// A last chunk below this is merged into its predecessor: on its own it
/// would only add a seam.
pub const MIN_CHUNK_TOKENS: usize = 8;

/// Sentence enders; a run of them (`！！`, `？！`) belongs to one sentence.
/// Line breaks end a sentence too. ASCII `.` only when not followed by a
/// letter or digit.
const SENTENCE_END: &str = "。！？!?…\n.";
/// Quotes and brackets that attach to the sentence they close.
const CLOSING: &str = "”’」』）)]】》\"'";
/// Fallback boundaries for a sentence over the budget on its own.
const CLAUSE_END: &str = "，,、；;：:";
const TAG_OPEN: &str = "<|";
const TAG_CLOSE: &str = "|>";

/// Split `text` into chunks of at most `budget` tokens, cutting at sentence
/// ends (and line breaks), then at clause punctuation for an over-long
/// sentence, and at the budget for text without any punctuation. `<|...|>`
/// tags are never cut. Whitespace-only text yields no chunks.
pub fn split_chunks(tok: &HiggsTokenizer, text: &str, budget: usize) -> Result<Vec<String>> {
    let mut tokens_of = |s: &str| tok.encode(s).map(|ids| ids.len());
    split_text(text, budget, &mut tokens_of)
}

/// `split_chunks` with a pluggable token counter (char counts in tests).
pub fn split_text(
    text: &str,
    budget: usize,
    tokens_of: &mut dyn FnMut(&str) -> Result<usize>,
) -> Result<Vec<String>> {
    ensure!(budget > 0, "chunk budget must be positive");
    let tags = tag_ranges(text);
    let mut ranges = Vec::new();
    pack(text, &segments(text, 0, text.len(), SENTENCE_END, &tags), budget, tokens_of, &tags, 0, &mut ranges)?;
    if let [.., _, last] = ranges.as_slice() {
        let (ls, le) = (last.0, last.1);
        if tokens_of(text[ls..le].trim())? < MIN_CHUNK_TOKENS {
            let n = ranges.len();
            ranges[n - 2].1 = le;
            ranges.truncate(n - 1);
        }
    }
    Ok(ranges.iter().map(|&(s, e)| text[s..e].trim().to_string()).filter(|c| !c.is_empty()).collect())
}

/// Greedily pack consecutive `ranges` (byte ranges into `text`) into chunks
/// of at most `budget` tokens; a single range over the budget is split
/// further (`depth` 0: sentences → clauses, 1: clauses → hard cut).
fn pack(
    text: &str,
    ranges: &[(usize, usize)],
    budget: usize,
    tokens_of: &mut dyn FnMut(&str) -> Result<usize>,
    tags: &[(usize, usize)],
    depth: usize,
    out: &mut Vec<(usize, usize)>,
) -> Result<()> {
    let mut current: Option<(usize, usize)> = None;
    for &(s, e) in ranges {
        if text[s..e].trim().is_empty() {
            continue;
        }
        let fits = match current {
            Some(c) => tokens_of(text[c.0..e].trim())? <= budget,
            None => false,
        };
        current = match current {
            None => Some((s, e)),
            Some(c) if fits => Some((c.0, e)),
            Some(c) => {
                push_piece(text, c, budget, tokens_of, tags, depth, out)?;
                Some((s, e))
            }
        };
    }
    if let Some(c) = current {
        push_piece(text, c, budget, tokens_of, tags, depth, out)?;
    }
    Ok(())
}

fn push_piece(
    text: &str,
    (s, e): (usize, usize),
    budget: usize,
    tokens_of: &mut dyn FnMut(&str) -> Result<usize>,
    tags: &[(usize, usize)],
    depth: usize,
    out: &mut Vec<(usize, usize)>,
) -> Result<()> {
    if depth >= 2 || tokens_of(text[s..e].trim())? <= budget {
        out.push((s, e));
        return Ok(());
    }
    let sub = if depth == 0 {
        segments(text, s, e, CLAUSE_END, tags)
    } else {
        hard_split(text, s, e, budget, tokens_of, tags)?
    };
    pack(text, &sub, budget, tokens_of, tags, depth + 1, out)
}

/// Split `text[lo..hi]` after every ender (plus the closing marks and
/// whitespace that follow it). The ranges cover the range contiguously.
fn segments(text: &str, lo: usize, hi: usize, enders: &str, tags: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = lo;
    let mut i = lo;
    while i < hi {
        if let Some(&(_, te)) = tags.iter().find(|&&(ts, _)| ts == i) {
            i = te;
            continue;
        }
        let ch = text[i..].chars().next().expect("char boundary");
        let next = i + ch.len_utf8();
        let is_ender = enders.contains(ch)
            && (ch != '.' || !text[next..].chars().next().is_some_and(|c| c.is_ascii_alphanumeric()));
        if is_ender {
            let mut end = next;
            while end < hi {
                let c = text[end..].chars().next().expect("char boundary");
                if (enders.contains(c) && c != '.') || CLOSING.contains(c) {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            end += text[end..hi].chars().take_while(char::is_ascii_whitespace).map(char::len_utf8).sum::<usize>();
            out.push((start, end));
            start = end;
            i = end;
        } else {
            i = next;
        }
    }
    if start < hi {
        out.push((start, hi));
    }
    out
}

/// Cut `text[lo..hi]` at the budget, char by char, never inside a tag or
/// right after one (a tag stays with the text it modifies).
fn hard_split(
    text: &str,
    lo: usize,
    hi: usize,
    budget: usize,
    tokens_of: &mut dyn FnMut(&str) -> Result<usize>,
    tags: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    let mut start = lo;
    while start < hi {
        let mut end = start;
        let mut p = start;
        while p < hi {
            let next = p + text[p..].chars().next().expect("char boundary").len_utf8();
            if tokens_of(text[start..next].trim())? > budget {
                break;
            }
            p = next;
            if p == hi || cut_ok(tags, p) {
                end = p;
            }
        }
        if end == start {
            // The budget ran out inside a tag (or on one char): take the
            // tag and whatever follows it up to the next cut point.
            while p < hi && !cut_ok(tags, p) {
                p += text[p..].chars().next().expect("char boundary").len_utf8();
            }
            end = p;
        }
        out.push((start, end));
        start = end;
    }
    Ok(out)
}

fn cut_ok(tags: &[(usize, usize)], pos: usize) -> bool {
    tags.iter().all(|&(s, e)| pos <= s || e < pos)
}

/// Byte ranges of the `<|...|>` tags; an unclosed `<|` runs to the end.
fn tag_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut tags = Vec::new();
    let mut from = 0;
    while let Some(i) = text[from..].find(TAG_OPEN) {
        let start = from + i;
        let body = start + TAG_OPEN.len();
        let end = text[body..].find(TAG_CLOSE).map_or(text.len(), |j| body + j + TAG_CLOSE.len());
        tags.push((start, end));
        from = end;
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One token per char.
    fn chars(text: &str, budget: usize) -> Vec<String> {
        split_text(text, budget, &mut |s| Ok(s.chars().count())).unwrap()
    }

    #[test]
    fn empty_text_yields_no_chunks() {
        assert_eq!(chars("", 75), Vec::<String>::new());
        assert_eq!(chars("  \n\t ", 75), Vec::<String>::new());
    }

    #[test]
    fn short_text_stays_whole() {
        assert_eq!(chars("你好，世界。", 75), ["你好，世界。"]);
    }

    #[test]
    fn sentences_pack_to_the_budget() {
        let chunks = chars("aaaa. bbbbbbb. cc. ddddddddd.", 12);
        assert_eq!(chunks, ["aaaa.", "bbbbbbb. cc.", "ddddddddd."]);
    }

    #[test]
    fn closing_quotes_stay_with_their_sentence() {
        let chunks = chars("他说：\"走。\"然后他就走了很远的路。", 12);
        assert_eq!(chunks, ["他说：\"走。\"", "然后他就走了很远的路。"]);
    }

    #[test]
    fn line_breaks_are_boundaries() {
        assert_eq!(chars("第一行\n第二行\n\n第三行", 20), ["第一行\n第二行\n\n第三行"]);
        assert_eq!(chars("第一行\n第二行\n\n第三行", 6), ["第一行", "第二行\n\n第三行"]);
    }

    #[test]
    fn overlong_sentence_splits_at_clauses() {
        assert_eq!(chars("aaaa,bbbb,cccc,dddd.", 10), ["aaaa,bbbb,", "cccc,dddd."]);
    }

    #[test]
    fn unpunctuated_text_is_cut_at_the_budget() {
        assert_eq!(chars("abcdefghij", 4), ["abcd", "efghij"]);
    }

    #[test]
    fn tiny_last_chunk_merges_into_its_predecessor() {
        assert_eq!(
            chars("aaaaaaaaaaaaaaaaaa。aaaaaaaaaaaaaaaaaa。b。", 20),
            ["aaaaaaaaaaaaaaaaaa。", "aaaaaaaaaaaaaaaaaa。b。"]
        );
    }

    #[test]
    fn ascii_period_inside_a_number_is_not_a_boundary() {
        assert_eq!(chars("version 3.14 is here. next one.", 12), ["version 3.14", "is here.", "next one."]);
        assert_eq!(chars("Dr. Smith 来了。", 75), ["Dr. Smith 来了。"]);
    }

    #[test]
    fn tags_are_never_split() {
        // The tag's ':' is not a clause boundary, and a tag that overruns
        // the budget takes the next char with it.
        assert_eq!(
            chars("一二三<|emotion:happy|>四五六七八九十。", 6),
            ["一二三", "<|emotion:happy|>四", "五六七八九十。"]
        );
        assert_eq!(
            chars("<|emotion:happy|>一二三四五六七八九十。你好。", 12),
            ["<|emotion:happy|>一", "二三四五六七八九十。你好。"]
        );
        // A tag right after a sentence end opens the next chunk.
        assert_eq!(
            chars("第一句。<|emotion:sad|>第二句很长很长很长。", 20),
            ["第一句。", "<|emotion:sad|>第二句很长很长很长。"]
        );
    }

    #[test]
    fn chunks_lose_no_text() {
        let text = "严冬时节，鹅毛一样的大雪片在天空中到处飞舞着。王后说道：\"但愿我小女儿的皮肤长得白里透红！\"\n\n她抬头望去，一不留神，针刺进了手指。\n<|emotion:whisper|>有三点血滴落在雪花上…… version 3.14?";
        let squashed = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        for budget in [5, 9, 17, 40, 75, 400] {
            let chunks = chars(text, budget);
            assert!(!chunks.is_empty());
            assert_eq!(squashed(&chunks.join("")), squashed(text), "budget {budget}");
            for c in &chunks {
                assert_eq!(c, c.trim(), "budget {budget}: chunk not trimmed");
                assert!(!c.is_empty());
                if budget >= 20 {
                    assert!(c.chars().count() <= budget + MIN_CHUNK_TOKENS, "budget {budget}: {c:?}");
                }
            }
        }
        assert_eq!(chars(text, 400), [text]);
    }
}
