//! Tokenizer + prompt builder against the official `tokenizer.json` and
//! the checked-in golden ids (produced by HuggingFace `tokenizers` 0.22.2).
//!
//! The tokenizer file is not checked in; set `HIGGS_TOKENIZER` or place it
//! at `models/higgs-tts3-q4_k/higgs_tts_v3_tokenizer.json` (repo root).
//! Tests skip when it is absent.

use higgs_tts::prompt::AUDIO_PLACEHOLDER;
use higgs_tts::{build_prompt, HiggsTokenizer, Reference};
use std::path::PathBuf;

fn tokenizer_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("HIGGS_TOKENIZER") {
        return Some(PathBuf::from(path));
    }
    let rel = "models/higgs-tts3-q4_k/higgs_tts_v3_tokenizer.json";
    // models/ may sit at the repo root or beside it (local dev layout).
    for up in ["../../", "../../../"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("{up}{rel}"));
        if path.is_file() {
            return Some(path);
        }
    }
    eprintln!("skipping: {rel} not found next to the repo; set HIGGS_TOKENIZER");
    None
}

fn golden_cases() -> Vec<(String, Vec<i32>)> {
    let raw = include_str!("fixtures/tokenizer_golden.txt");
    let lines: Vec<&str> = raw
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    lines
        .chunks_exact(2)
        .map(|pair| {
            let ids = pair[1]
                .split_whitespace()
                .map(|id| id.parse().expect("id in golden fixture"))
                .collect();
            (pair[0].to_string(), ids)
        })
        .collect()
}

#[test]
fn control_tokens_resolve_to_the_official_ids() {
    let Some(path) = tokenizer_path() else { return };
    let tok = HiggsTokenizer::load(&path).unwrap();
    let controls = tok.controls();
    assert_eq!(controls.tts, 151_667);
    assert_eq!(controls.ref_text, 151_680);
    assert_eq!(controls.ref_audio, 151_679);
    assert_eq!(controls.text, 151_672);
    assert_eq!(controls.audio, 151_670);
}

#[test]
fn encoding_matches_the_huggingface_golden_ids() {
    let Some(path) = tokenizer_path() else { return };
    let tok = HiggsTokenizer::load(&path).unwrap();
    let cases = golden_cases();
    assert_eq!(cases.len(), 5, "golden fixture covers five cases");
    for (text, expected) in &cases {
        let ids = tok.encode(text).unwrap();
        assert_eq!(&ids, expected, "ids for {text:?}");
    }
}

#[test]
fn emotion_tags_are_single_added_tokens() {
    let Some(path) = tokenizer_path() else { return };
    let tok = HiggsTokenizer::load(&path).unwrap();
    let ids = tok.encode("<|emotion:elation|>太棒了！Really?").unwrap();
    assert_eq!(ids.first(), Some(&151_681));
    assert!(ids.len() < 10, "tag is not spelled out: {ids:?}");
}

#[test]
fn prompt_assembles_the_reference_segments_around_the_target() {
    let Some(path) = tokenizer_path() else { return };
    let tok = HiggsTokenizer::load(&path).unwrap();
    let cases = golden_cases();
    let text = "I want a hero: an uncommon want";
    let target: Vec<i32> = cases
        .iter()
        .find(|(case, _)| case == text)
        .expect("golden case for the target text")
        .1
        .clone();

    let slots = 107; // T_ref = 100 frames + 7 delay rows
    let ids = build_prompt(
        &tok,
        text,
        Reference {
            transcript: Some(text),
            audio_slots: Some(slots),
        },
    )
    .unwrap();

    let mut offset = 0;
    let mut expect = |want: &[i32]| {
        assert_eq!(&ids[offset..offset + want.len()], want, "at {offset}");
        offset += want.len();
    };
    expect(&[151_667]);
    expect(&[151_680]);
    expect(&target);
    expect(&[151_679]);
    expect(&vec![AUDIO_PLACEHOLDER; slots]);
    expect(&[151_672]);
    expect(&target);
    expect(&[151_670]);
    assert_eq!(offset, ids.len());
}

#[test]
fn a_tokenizer_without_the_control_tokens_is_rejected() {
    // Any valid tokenizer.json lacking <|tts|> must fail loudly.
    let Some(path) = tokenizer_path() else { return };
    let dir = std::env::temp_dir().join("higgs-tts-tokenizer-test");
    std::fs::create_dir_all(&dir).unwrap();
    let stripped = dir.join("stripped-tokenizer.json");
    let raw = std::fs::read_to_string(&path).unwrap();
    let stripped_raw = raw.replace("<|tts|>", "<|not_tts|>");
    std::fs::write(&stripped, stripped_raw).unwrap();
    let err = HiggsTokenizer::load(&stripped).unwrap_err();
    assert!(err.to_string().contains("<|tts|>"), "unexpected error: {err}");
}
