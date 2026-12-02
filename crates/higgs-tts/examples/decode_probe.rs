//! Decoder probe: decode random codes on the chosen device, check output
//! length/finiteness, and (for GPU devices) compare against the CPU decode.
//! Reports per-run timings; exits non-zero when a check fails.
//!
//! cargo run -p higgs-tts --features metal --release --example decode_probe -- \
//!     <model.gguf> [cpu|metal|cuda|auto] [frames]

use anyhow::{bail, Context, Result};
use candle_core::Device;
use higgs_tts::config::{HiggsConfig, HOP_LENGTH};
use higgs_tts::device::select_device;
use higgs_tts::weights::{self, Weights};
use std::path::PathBuf;
use std::time::Instant;
use tts_common::NullSink;

/// Metal vs CPU should agree to well within this; a wrong conv layout or
/// transposed-conv padding shows up as far larger differences. The PCM spans
/// roughly ±0.4 for random codes, so 2e-2 is ~5% of full scale.
const CROSS_DEVICE_TOLERANCE: f64 = 2e-2;

fn random_codes(frames: usize, seed: u64) -> Vec<i32> {
    let n = HiggsConfig::default().n_codebooks;
    let mut state = seed;
    (0..frames * n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 1024) as i32
        })
        .collect()
}

fn decode(weights: &Weights, codes: &[i32], frames: usize, label: &str) -> Result<Vec<f32>> {
    let t0 = Instant::now();
    let pcm = weights.decode_acoustic(codes, frames)?;
    let elapsed = t0.elapsed();
    if pcm.len() != frames * HOP_LENGTH {
        bail!("{label}: {} samples, expected {}", pcm.len(), frames * HOP_LENGTH);
    }
    if !pcm.iter().all(|s| s.is_finite()) {
        bail!("{label}: non-finite samples");
    }
    let peak = pcm.iter().fold(0f32, |m, s| m.max(s.abs()));
    println!(
        "{label}: {} frames → {} samples ({:.2} s audio) in {:.2?}; peak {peak:.3}",
        frames,
        pcm.len(),
        pcm.len() as f64 / 24_000.0,
        elapsed
    );
    Ok(pcm)
}

fn compare(cpu: &[f32], other: &[f32]) -> (f64, f64) {
    let mut max_abs = 0f64;
    let mut sq = 0f64;
    for (a, b) in cpu.iter().zip(other) {
        let d = (*a as f64 - *b as f64).abs();
        max_abs = max_abs.max(d);
        sq += d * d;
    }
    (max_abs, (sq / cpu.len() as f64).sqrt())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HIGGS_GGUF").map(PathBuf::from))
        .context("usage: decode_probe <model.gguf> [auto|cpu|metal|cuda] [frames] [seed]")?;
    let device = select_device(args.get(2).map(String::as_str).unwrap_or("auto"))?;
    let frames: usize = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(250);
    let seed: u64 = args.get(4).map(|a| a.parse()).transpose()?.unwrap_or(7);
    let codes = random_codes(frames, seed);
    println!("model: {} | device: {:?} | {frames} frames", path.display(), device);

    let cpu = decode(
        &weights::load(&path, &Device::Cpu, &NullSink)?,
        &codes,
        frames,
        "cpu",
    )?;
    if device.is_cpu() {
        return Ok(());
    }

    let other = decode(&weights::load(&path, &device, &NullSink)?, &codes, frames, &format!("{device:?}"))?;
    let (max_abs, rms) = compare(&cpu, &other);
    println!("cpu vs {device:?}: max abs {max_abs:.3e}, rms {rms:.3e}");
    if max_abs > CROSS_DEVICE_TOLERANCE {
        bail!("cpu vs {device:?} exceeds tolerance {CROSS_DEVICE_TOLERANCE:.1e}");
    }
    Ok(())
}
