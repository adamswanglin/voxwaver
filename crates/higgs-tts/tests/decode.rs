//! Acoustic decoder smoke test on the real GGUF: random codes decode to the
//! expected sample count with finite, bounded values, and BOC/EOC ids are
//! tolerated. Skipped when the model file is absent.

use candle_core::Device;
use higgs_tts::config::{HiggsConfig, HOP_LENGTH};
use higgs_tts::weights::load;
use std::path::PathBuf;
use tts_common::NullSink;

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

fn codes(frames: usize, seed: u64) -> Vec<i32> {
    let n = HiggsConfig::default().n_codebooks;
    let mut state = seed;
    (0..frames * n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 1024) as i32
        })
        .collect()
}

#[test]
fn random_codes_decode_to_finite_samples_of_the_expected_length() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let frames = 4;
    let pcm = weights.decode_acoustic(&codes(frames, 7), frames).unwrap();
    assert_eq!(pcm.len(), frames * HOP_LENGTH);
    assert!(pcm.iter().all(|s| s.is_finite()), "pcm has non-finite samples");
    assert!(pcm.iter().all(|s| s.abs() <= 1.0), "tanh output stays in [-1, 1]");
    assert!(
        pcm.iter().any(|s| s.abs() > 1e-3),
        "decoder output is not silent"
    );
}

#[test]
fn delay_pattern_leftovers_decode_as_entry_zero() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let n = HiggsConfig::default().n_codebooks;
    let frames = 3;
    let mut with_specials = codes(frames, 11);
    with_specials[0] = 1024; // BOC
    with_specials[n + 1] = 1025; // EOC
    let mut zeroed = with_specials.clone();
    zeroed[0] = 0;
    zeroed[n + 1] = 0;

    let a = weights.decode_acoustic(&with_specials, frames).unwrap();
    let b = weights.decode_acoustic(&zeroed, frames).unwrap();
    assert_eq!(a, b);
}
