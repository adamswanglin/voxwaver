//! Delayed-Stream generation on the real GGUF: greedy determinism, seeded
//! sampling reproducibility, cancellation, and the synthesize end-to-end
//! path. Skipped when the model file is absent.

use candle_core::Device;
use higgs_tts::config::HiggsConfig;
use higgs_tts::weights::load;
use higgs_tts::SampleParams;
use std::path::PathBuf;
use tts_common::{CancelFlag, NullSink};

fn model_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("HIGGS_GGUF") {
        return Some(PathBuf::from(path));
    }
    let rel = "models/higgs-tts3-q4_k/higgs-v3-tts-q4_k.gguf";
    // models/ may sit at the repo root or beside it (local dev layout).
    for up in ["../../", "../../../"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("{up}{rel}"));
        if path.is_file() {
            return Some(path);
        }
    }
    eprintln!("skipping: {rel} not found next to the repo; set HIGGS_GGUF");
    None
}

const TTS: i32 = 151667;
const TEXT: i32 = 151672;
const AUDIO: i32 = 151670;

fn text_prompt() -> Vec<i32> {
    vec![TTS, TEXT, 9707, 13, AUDIO]
}

fn assert_bounded(generated: &higgs_tts::Generated, max_new_tokens: usize) {
    let n = HiggsConfig::default().n_codebooks;
    assert_eq!(generated.codes.len(), generated.frames * n);
    assert!(generated.frames >= 1);
    assert!(
        generated.frames <= max_new_tokens - (n - 1),
        "{} frames exceed what {max_new_tokens} steps can produce",
        generated.frames
    );
    assert!(
        generated.codes.iter().all(|&c| (0..1024).contains(&c)),
        "BOC/EOC leftovers must be zeroed before decoding"
    );
}

#[test]
fn greedy_generation_is_deterministic_and_bounded() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let params = SampleParams { temperature: 0.0, max_new_tokens: 16, ..SampleParams::default() };
    let prompt = text_prompt();
    let cancel = CancelFlag::new();
    let a = weights.generate(&prompt, None, &params, &cancel, &NullSink).unwrap();
    let b = weights.generate(&prompt, None, &params, &cancel, &NullSink).unwrap();
    assert_bounded(&a, params.max_new_tokens);
    assert_eq!(a.frames, b.frames);
    assert_eq!(a.codes, b.codes, "greedy decode must be run-to-run identical");
    eprintln!("greedy: {} frames from 16 steps", a.frames);
}

#[test]
fn sampled_generation_repeats_for_the_same_seed() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let params = SampleParams { temperature: 0.8, top_k: 50, max_new_tokens: 12, seed: 7 };
    let prompt = text_prompt();
    let cancel = CancelFlag::new();
    let a = weights.generate(&prompt, None, &params, &cancel, &NullSink).unwrap();
    let b = weights.generate(&prompt, None, &params, &cancel, &NullSink).unwrap();
    assert_bounded(&a, params.max_new_tokens);
    assert_eq!(a.codes, b.codes, "same seed must replay the same draws");
}

#[test]
fn cancellation_before_the_first_step_errors() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let params = SampleParams { max_new_tokens: 4, ..SampleParams::default() };
    let cancel = CancelFlag::new();
    cancel.cancel();
    let err = weights
        .generate(&text_prompt(), None, &params, &cancel, &NullSink)
        .unwrap_err();
    assert!(err.to_string().contains("cancelled"), "unexpected error: {err}");
}

#[test]
fn synthesize_returns_finite_audio() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let params = SampleParams { temperature: 0.0, max_new_tokens: 16, ..SampleParams::default() };
    let pcm = weights
        .synthesize(&text_prompt(), None, &params, &CancelFlag::new(), &NullSink)
        .unwrap();
    assert!(!pcm.is_empty(), "decoder returned no samples");
    assert!(pcm.iter().all(|s| s.is_finite()), "pcm has non-finite samples");
    eprintln!(
        "synthesize: {:.2} s at {} Hz",
        pcm.len() as f32 / weights.config.sample_rate as f32,
        weights.config.sample_rate
    );
}
