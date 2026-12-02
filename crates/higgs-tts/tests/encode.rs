//! Reference-audio encoder parity against the C++ oracle's code dump.
//!
//! `ref_in.wav` is the 24 kHz mono clip the oracle encoded; `ref_codes.bin` is
//! the oracle's RVQ dump (frame-major rows of 8 i32, ggml ne0-fastest). The
//! oracle ran ggml on Metal, so its f16 rounding and matmul accumulation order
//! differ from candle's CPU path; the RVQ's nearest-entry argmax then flips
//! some codes. The parity standard for this ticket is therefore "same frame
//! count, ≥ 90% identical codes", not bit-exactness. Skipped when the model
//! file is absent.

use candle_core::Device;
use higgs_tts::weights::load;
use std::path::PathBuf;
use tts_common::wavio::read_wav_mono;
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

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

#[test]
fn reference_codes_agree_with_the_oracle() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();
    let n = weights.config.n_codebooks;

    let (pcm, sr) = read_wav_mono(&fixture("ref_in.wav")).unwrap();
    assert_eq!(sr, weights.config.sample_rate);
    let ours = weights.encode_reference(&pcm).unwrap();

    let raw = std::fs::read(fixture("ref_codes.bin")).unwrap();
    assert_eq!(raw.len() % (4 * n), 0);
    let oracle: Vec<i32> = raw
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let oracle_frames = oracle.len() / n;

    assert_eq!(
        ours.frames, oracle_frames,
        "encoder frame count: ours {} vs oracle {oracle_frames}",
        ours.frames
    );
    let mismatches = ours
        .codes
        .iter()
        .zip(oracle.iter())
        .filter(|(a, b)| a != b)
        .count();
    let total = ours.codes.len();
    let agreement = 100.0 * (total - mismatches) as f64 / total as f64;
    assert!(
        agreement >= 90.0,
        "RVQ agreement {agreement:.2}% ({mismatches} / {total} codes differ)"
    );
}

#[test]
fn empty_and_sub_frame_references_are_rejected_with_a_clear_error() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let err = weights.encode_reference(&[]).err().unwrap().to_string();
    assert!(err.contains("empty"), "unexpected error: {err}");
    let err = weights.encode_reference(&[0.1f32; 240]).err().unwrap().to_string();
    assert!(err.contains("too short"), "unexpected error: {err}");
}
