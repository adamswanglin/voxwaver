//! Oracle parity probe: decode a raw `[frames × n_codebooks]` i32 codes dump
//! (as written by the C++ reference CLI) and compare the PCM against the
//! reference's WAV.
//!
//! cargo run -p higgs-tts --release --example decode_codes -- \
//!     <model.gguf> <codes.bin> <reference.wav>

use anyhow::{Context, Result};
use candle_core::Device;
use higgs_tts::weights::load;
use std::path::PathBuf;
use tts_common::wavio::read_wav_mono;
use tts_common::NullSink;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let gguf = PathBuf::from(args.get(1).context("usage: decode_codes <gguf> <codes.bin> <ref.wav>")?);
    let codes_path = PathBuf::from(args.get(2).context("codes path")?);
    let ref_path = PathBuf::from(args.get(3).context("reference wav path")?);

    let weights = load(&gguf, &Device::Cpu, &NullSink)?;
    let n = weights.config.n_codebooks;
    let raw = std::fs::read(&codes_path)?;
    anyhow::ensure!(raw.len() % (4 * n) == 0, "codes file is not rows of {n} i32");
    let frames = raw.len() / (4 * n);
    let codes: Vec<i32> = raw
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    println!("codes: {frames} frames x {n} codebooks");
    for c in 0..n {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for t in 0..frames {
            lo = lo.min(codes[t * n + c]);
            hi = hi.max(codes[t * n + c]);
        }
        println!("  codebook {c}: range [{lo}, {hi}]");
    }

    let ours = weights.decode_acoustic(&codes, frames)?;
    let (reference, sr) = read_wav_mono(&ref_path)?;
    println!(
        "ours: {} samples ({:.2}s) rms {:.4} peak {:.4}",
        ours.len(),
        ours.len() as f64 / sr as f64,
        rms(&ours),
        peak(&ours)
    );
    println!(
        "ref:  {} samples ({:.2}s) rms {:.4} peak {:.4}",
        reference.len(),
        reference.len() as f64 / sr as f64,
        rms(&reference),
        peak(&reference)
    );

    let len = ours.len().min(reference.len());
    let mut max_abs = 0f64;
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for i in 0..len {
        let (a, b) = (ours[i] as f64, reference[i] as f64);
        max_abs = max_abs.max((a - b).abs());
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    println!(
        "over {len} samples: max abs {max_abs:.4}, correlation {:.4}",
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    );
    Ok(())
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |m, &v| m.max(v.abs()))
}
