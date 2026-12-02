//! Reference-audio encoder probe: 24 kHz WAV → RVQ codes, optionally compared
//! against the C++ reference CLI's codes dump.
//!
//! cargo run -p higgs-tts --release --example encode_ref -- \
//!     <model.gguf> <reference.wav> [oracle_codes.bin] [--device cpu|metal|auto]

use anyhow::{Context, Result};
use higgs_tts::device::select_device;
use higgs_tts::weights::load;
use std::path::PathBuf;
use std::time::Instant;
use tts_common::wavio::read_wav_mono;
use tts_common::NullSink;

fn main() -> Result<()> {
    let mut positional = Vec::new();
    let mut device = "auto".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--device" {
            device = args.next().context("--device needs a value")?;
        } else {
            positional.push(arg);
        }
    }
    let gguf = PathBuf::from(positional.first().context(
        "usage: encode_ref <gguf> <reference.wav> [oracle_codes.bin] [--device cpu|metal|auto]",
    )?);
    let wav_path = PathBuf::from(positional.get(1).context("reference wav path")?);

    let device = select_device(&device)?;
    let weights = load(&gguf, &device, &NullSink)?;
    let (pcm, sr) = read_wav_mono(&wav_path)?;
    anyhow::ensure!(sr == weights.config.sample_rate, "expected {} Hz, got {sr} Hz", weights.config.sample_rate);
    println!(
        "reference: {} samples ({:.2}s) on {device:?}",
        pcm.len(),
        pcm.len() as f64 / sr as f64
    );

    let t0 = Instant::now();
    let encoded = weights.encode_reference(&pcm)?;
    let elapsed = t0.elapsed();
    let n = weights.config.n_codebooks;
    println!(
        "codes: {} frames x {n} codebooks in {:.2}s ({:.2}x realtime)",
        encoded.frames,
        elapsed.as_secs_f64(),
        pcm.len() as f64 / sr as f64 / elapsed.as_secs_f64()
    );
    for c in 0..n {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for t in 0..encoded.frames {
            lo = lo.min(encoded.codes[t * n + c]);
            hi = hi.max(encoded.codes[t * n + c]);
        }
        println!("  codebook {c}: range [{lo}, {hi}]");
    }

    if let Some(oracle_path) = positional.get(2) {
        let raw = std::fs::read(oracle_path)?;
        anyhow::ensure!(raw.len() % (4 * n) == 0, "oracle codes are not rows of {n} i32");
        let oracle: Vec<i32> = raw
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let frames = oracle.len() / n;
        println!("oracle: {frames} frames x {n} codebooks");
        if frames != encoded.frames {
            println!("frame count differs: ours {} vs oracle {frames}", encoded.frames);
        }
        let common = frames.min(encoded.frames);
        let mut mismatches = 0;
        let mut per_cb = vec![0usize; n];
        for t in 0..common {
            for c in 0..n {
                if encoded.codes[t * n + c] != oracle[t * n + c] {
                    mismatches += 1;
                    per_cb[c] += 1;
                }
            }
        }
        println!(
            "agreement: {} / {} codes ({:.4}%); mismatches per codebook: {per_cb:?}",
            common * n - mismatches,
            common * n,
            100.0 * (common * n - mismatches) as f64 / (common * n).max(1) as f64
        );
        let mut shown = 0;
        for t in 0..common {
            for c in 0..n {
                if encoded.codes[t * n + c] != oracle[t * n + c] && shown < 10 {
                    println!(
                        "  first mismatch t={t} c={c}: ours {} vs oracle {}",
                        encoded.codes[t * n + c],
                        oracle[t * n + c]
                    );
                    shown += 1;
                }
            }
        }
    }
    Ok(())
}
