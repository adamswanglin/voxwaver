//! TTS prompt layout: the control tokens the fine-tuned Qwen3 backbone
//! expects around a text target and an optional voice reference.
//!
//! ```text
//! <|tts|> [<|ref_text|> transcript] [<|ref_audio|> -100 × (T_ref + N - 1)]
//!         <|text|> target <|audio|>
//! ```
//!
//! The reference audio occupies `T_ref` codec frames, which the delayed
//! code pattern expands to `T_ref + N - 1` rows (`N` = codebooks); prefill
//! writes the fused audio embeddings into those placeholder rows. The
//! reference implementation emits the transcript only together with
//! reference audio; here the two segments are independent, which differs
//! only for a transcript without audio (never produced by the app).

use crate::tokenizer::{ControlTokens, HiggsTokenizer};
use anyhow::Result;

/// Written where the reference-audio embeddings go during prefill.
pub const AUDIO_PLACEHOLDER: i32 = -100;

/// Optional voice-reference segments of the prompt.
#[derive(Debug, Clone, Copy, Default)]
pub struct Reference<'a> {
    /// Transcript of the reference clip.
    pub transcript: Option<&'a str>,
    /// Placeholder rows for the reference audio: `T_ref + N - 1`.
    /// `None` = no reference audio.
    pub audio_slots: Option<usize>,
}

/// Tokenize the text segments and assemble the prompt ids.
pub fn build_prompt(
    tok: &HiggsTokenizer,
    text: &str,
    reference: Reference<'_>,
) -> Result<Vec<i32>> {
    let transcript_tokens = match reference.transcript {
        Some(transcript) => Some(tok.encode(transcript)?),
        None => None,
    };
    let text_tokens = tok.encode(text)?;
    Ok(layout(
        tok.controls(),
        transcript_tokens.as_deref(),
        reference.audio_slots,
        &text_tokens,
    ))
}

/// Assemble already-tokenized segments into the prompt id sequence.
pub fn layout(
    controls: ControlTokens,
    transcript_tokens: Option<&[i32]>,
    audio_slots: Option<usize>,
    text_tokens: &[i32],
) -> Vec<i32> {
    let mut ids = layout_prefix(controls, transcript_tokens, audio_slots);
    ids.extend(layout_target(controls, text_tokens));
    ids
}

/// The voice-reference part, `[TTS][REF_TEXT] transcript [REF_AUDIO] slots`:
/// every chunk that clones one reference continues it, so a long text
/// prefills it once.
pub fn layout_prefix(
    controls: ControlTokens,
    transcript_tokens: Option<&[i32]>,
    audio_slots: Option<usize>,
) -> Vec<i32> {
    let mut ids = vec![controls.tts];
    if let Some(tokens) = transcript_tokens {
        ids.push(controls.ref_text);
        ids.extend_from_slice(tokens);
    }
    if let Some(slots) = audio_slots {
        ids.push(controls.ref_audio);
        ids.extend(std::iter::repeat(AUDIO_PLACEHOLDER).take(slots));
    }
    ids
}

/// One chunk's text target, `[TEXT] target [AUDIO]`.
pub fn layout_target(controls: ControlTokens, text_tokens: &[i32]) -> Vec<i32> {
    let mut ids = vec![controls.text];
    ids.extend_from_slice(text_tokens);
    ids.push(controls.audio);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTROLS: ControlTokens = ControlTokens {
        tts: 900,
        ref_text: 901,
        ref_audio: 902,
        text: 903,
        audio: 904,
    };
    const TARGET: [i32; 3] = [20, 21, 22];
    const TRANSCRIPT: [i32; 2] = [10, 11];

    fn assert_audio_block(ids: &[i32], expected_slots: usize) {
        let start = ids
            .iter()
            .position(|&id| id == CONTROLS.ref_audio)
            .expect("ref_audio token present");
        let block = &ids[start + 1..start + 1 + expected_slots];
        assert!(
            block.iter().all(|&id| id == AUDIO_PLACEHOLDER),
            "audio block holds only placeholders"
        );
        assert_ne!(ids.get(start + 1 + expected_slots), Some(&AUDIO_PLACEHOLDER));
    }

    #[test]
    fn without_reference_is_tts_text_audio() {
        let ids = layout(CONTROLS, None, None, &TARGET);
        assert_eq!(ids, [900, 903, 20, 21, 22, 904]);
    }

    #[test]
    fn transcript_without_audio_precedes_the_text_segment() {
        let ids = layout(CONTROLS, Some(&TRANSCRIPT), None, &TARGET);
        assert_eq!(ids, [900, 901, 10, 11, 903, 20, 21, 22, 904]);
    }

    #[test]
    fn audio_without_transcript_keeps_its_placeholder_block() {
        let ids = layout(CONTROLS, None, Some(12), &TARGET);
        assert_eq!(ids.len(), 2 + 12 + 1 + 3 + 1);
        assert_eq!(ids[..2], [900, 902]);
        assert_audio_block(&ids, 12);
        assert_eq!(ids[ids.len() - 5..], [903, 20, 21, 22, 904][..]);
    }

    #[test]
    fn both_segments_follow_the_documented_order() {
        let ids = layout(CONTROLS, Some(&TRANSCRIPT), Some(107), &TARGET);
        assert_eq!(&ids[..4], &[900, 901, 10, 11]);
        assert_audio_block(&ids, 107);
        assert_eq!(ids.len(), 1 + 3 + 108 + 4 + 1);
        assert_eq!(ids[ids.len() - 5..], [903, 20, 21, 22, 904][..]);
    }

    #[test]
    fn zero_slots_emit_the_ref_audio_token_without_placeholders() {
        let ids = layout(CONTROLS, None, Some(0), &TARGET);
        assert_eq!(ids, [900, 902, 903, 20, 21, 22, 904]);
    }

    #[test]
    fn the_layout_is_the_prefix_followed_by_the_target() {
        for (transcript, slots) in [(None, None), (Some(&TRANSCRIPT[..]), None), (None, Some(12)), (Some(&TRANSCRIPT[..]), Some(107))] {
            let mut split = layout_prefix(CONTROLS, transcript, slots);
            split.extend(layout_target(CONTROLS, &TARGET));
            assert_eq!(split, layout(CONTROLS, transcript, slots, &TARGET));
        }
        assert_eq!(layout_target(CONTROLS, &[]), [903, 904]);
    }
}
