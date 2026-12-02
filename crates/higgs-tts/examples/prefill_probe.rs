//! Backbone probe: prefill a prompt with a Reference Audio block on CPU and
//! on the chosen device, compare the next-step logits, and time prefill plus
//! one decode step.
//!
//! cargo run -p higgs-tts --features metal --release --example prefill_probe -- \
//!     <model.gguf> [auto|cpu|metal|cuda] [frames] [seed]

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use higgs_tts::config::HiggsConfig;
use higgs_tts::device::select_device;
use higgs_tts::weights::{self, Weights};
use higgs_tts::{KvCache, ReferenceCodes};
use std::path::PathBuf;
use std::time::Instant;
use tts_common::NullSink;

const TTS: i32 = 151667;
const REF_TEXT: i32 = 151680;
const REF_AUDIO: i32 = 151679;
const TEXT: i32 = 151672;
const AUDIO: i32 = 151670;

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

fn prompt(frames: usize) -> Vec<i32> {
    let n = HiggsConfig::default().n_codebooks;
    let mut ids = vec![TTS, REF_TEXT, 9707, 13, REF_AUDIO];
    ids.extend(std::iter::repeat(-100).take(frames + n - 1));
    ids.extend([TEXT, 9707, 1319, 13, AUDIO]);
    ids
}

fn prefill(weights: &Weights, prompt: &[i32], codes: &[i32], frames: usize, label: &str) -> Result<(Tensor, KvCache)> {
    let mut cache = KvCache::new(&weights.config, prompt.len() + 4, &weights.device)?;
    let reference = ReferenceCodes { codes, frames };
    let t0 = Instant::now();
    let logits = weights.prefill(prompt, Some(reference), &mut cache)?;
    let elapsed = t0.elapsed();
    let (codebooks, vocab) = logits.dims2()?;
    if (codebooks, vocab) != (weights.config.n_codebooks, weights.config.codec_vocab_size) {
        bail!("{label}: logits are [{codebooks}, {vocab}]");
    }
    println!(
        "{label}: prefill {} positions → logits [{codebooks}, {vocab}] in {:.2?}",
        prompt.len(),
        elapsed
    );
    Ok((logits, cache))
}

fn step(weights: &Weights, cache: &mut KvCache, codes: &[i32], label: &str) -> Result<Tensor> {
    let t0 = Instant::now();
    let logits = weights.step(codes, cache)?;
    println!("{label}: step in {:.2?}", t0.elapsed());
    Ok(logits)
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

fn compare(a: &Tensor, b: &Tensor) -> Result<(f64, f64, f64)> {
    let a = a.to_vec2::<f32>()?;
    let b = b.to_vec2::<f32>()?;
    let (mut max_abs, mut sq, mut n, mut scale) = (0f64, 0f64, 0usize, 0f64);
    for (ra, rb) in a.iter().zip(&b) {
        for (&x, &y) in ra.iter().zip(rb) {
            let d = (x as f64 - y as f64).abs();
            max_abs = max_abs.max(d);
            sq += d * d;
            n += 1;
            scale = scale.max((x as f64).abs());
        }
    }
    Ok((max_abs, (sq / n as f64).sqrt(), scale))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HIGGS_GGUF").map(PathBuf::from))
        .context("usage: prefill_probe <model.gguf> [auto|cpu|metal|cuda] [frames] [seed]")?;
    let device = select_device(args.get(2).map(String::as_str).unwrap_or("auto"))?;
    let frames: usize = args.get(3).map(|a| a.parse()).transpose()?.unwrap_or(50);
    let seed: u64 = args.get(4).map(|a| a.parse()).transpose()?.unwrap_or(7);
    let codes = random_codes(frames, seed);
    let ids = prompt(frames);
    println!("model: {} | device: {device:?} | {frames} reference frames", path.display());

    let cpu = weights::load(&path, &Device::Cpu, &NullSink)?;
    let (cpu_logits, mut cpu_cache) = prefill(&cpu, &ids, &codes, frames, "cpu")?;
    let step_codes = random_codes(1, 99);
    let cpu_step = step(&cpu, &mut cpu_cache, &step_codes, "cpu")?;
    if device.is_cpu() {
        return Ok(());
    }

    let gpu = weights::load(&path, &device, &NullSink)?;
    let (gpu_logits, mut gpu_cache) = prefill(&gpu, &ids, &codes, frames, &format!("{device:?}"))?;
    let gpu_step = step(&gpu, &mut gpu_cache, &step_codes, &format!("{device:?}"))?;

    let (prefill_max, prefill_rms, scale) = compare(&cpu_logits, &gpu_logits)?;
    let (step_max, step_rms, _) = compare(&cpu_step, &gpu_step)?;
    println!(
        "prefill cpu vs {device:?}: max abs {prefill_max:.3e} ({:.2}% of {scale:.1}), rms {prefill_rms:.3e}",
        prefill_max / scale * 100.0
    );
    println!("step cpu vs {device:?}: max abs {step_max:.3e}, rms {step_rms:.3e}");
    let picks_match = cpu_logits
        .to_vec2::<f32>()?
        .iter()
        .zip(gpu_logits.to_vec2::<f32>()?.iter())
        .all(|(a, b)| argmax(a) == argmax(b));
    println!("greedy picks match: {picks_match}");
    let tolerance = 0.05;
    if !picks_match || prefill_max / scale > tolerance {
        bail!("cpu vs {device:?} exceeds tolerance ({:.1}% of logit scale)", tolerance * 100.0);
    }
    Ok(())
}
