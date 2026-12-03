//! Backbone prefill and step on the real GGUF: logits shape, cache growth,
//! a prompt with a Reference Audio block, and the quantized-vs-dequantized
//! parity of the prefill logits. Skipped when the model file is absent.

use candle_core::Device;
use higgs_tts::config::HiggsConfig;
use higgs_tts::weights::load;
use higgs_tts::{KvCache, MatmulPath, ReferenceCodes};
use std::path::{Path, PathBuf};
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

const TTS: i32 = 151667;
const REF_TEXT: i32 = 151680;
const REF_AUDIO: i32 = 151679;
const TEXT: i32 = 151672;
const AUDIO: i32 = 151670;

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

fn text_prompt() -> Vec<i32> {
    vec![TTS, TEXT, 9707, 13, AUDIO]
}

fn reference_prompt(frames: usize) -> Vec<i32> {
    let n = HiggsConfig::default().n_codebooks;
    let mut ids = vec![TTS, REF_TEXT, 9707, REF_AUDIO];
    ids.extend(std::iter::repeat_n(-100, frames + n - 1));
    ids.extend([TEXT, 9707, 13, AUDIO]);
    ids
}

fn assert_logits(logits: &candle_core::Tensor, label: &str) {
    let (codebooks, vocab) = logits.dims2().unwrap();
    assert_eq!(codebooks, 8, "{label}: one row per codebook");
    assert_eq!(vocab, 1026, "{label}: full codec vocab");
    let rows = logits.to_vec2::<f32>().unwrap();
    for (c, row) in rows.iter().enumerate() {
        assert!(row.iter().all(|v| v.is_finite()), "{label}: codebook {c} has non-finite logits");
    }
    let spread = row_max(&rows[0]) - row_min(&rows[0]);
    assert!(spread > 0.1, "{label}: logits of codebook 0 are flat ({spread})");
}

fn row_max(row: &[f32]) -> f32 {
    row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v))
}

fn row_min(row: &[f32]) -> f32 {
    row.iter().fold(f32::INFINITY, |m, &v| m.min(v))
}

#[test]
fn prefill_without_reference_audio_returns_next_step_logits() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let prompt = text_prompt();
    let mut cache = KvCache::new(&weights.config, prompt.len() + 8, &Device::Cpu).unwrap();
    let logits = weights.prefill(&prompt, None, &mut cache).unwrap();
    assert_logits(&logits, "text prompt");
    assert_eq!(cache.len(), prompt.len(), "prefill fills the cache with the prompt");
}

#[test]
fn prefill_with_reference_audio_fills_the_placeholder_block() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let frames = 5;
    let prompt = reference_prompt(frames);
    let reference = ReferenceCodes { codes: &codes(frames, 3), frames };
    let mut cache = KvCache::new(&weights.config, prompt.len() + 8, &Device::Cpu).unwrap();
    let logits = weights.prefill(&prompt, Some(reference), &mut cache).unwrap();
    assert_logits(&logits, "reference prompt");
    assert_eq!(cache.len(), prompt.len());

    // The placeholder count is contractual: it must be frames + N - 1.
    let wrong = ReferenceCodes { codes: &codes(3, 3), frames: 3 };
    assert!(weights.prefill(&prompt, Some(wrong), &mut cache).is_err());
    // Placeholders without Reference Codes are rejected rather than silently zeroed.
    assert!(weights.prefill(&prompt, None, &mut cache).is_err());
}

#[test]
fn step_appends_one_frame_to_the_cache() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let prompt = text_prompt();
    let mut cache = KvCache::new(&weights.config, prompt.len() + 4, &Device::Cpu).unwrap();
    weights.prefill(&prompt, None, &mut cache).unwrap();

    let n = weights.config.n_codebooks;
    for step in 0..3usize {
        let frame = codes(1, 100 + step as u64);
        assert_eq!(frame.len(), n);
        let logits = weights.step(&frame, &mut cache).unwrap();
        assert_logits(&logits, "step");
        assert_eq!(cache.len(), prompt.len() + step + 1);
    }
}

/// A shared prefix is continued more than once: after `rewind` a second
/// target prefills as if the first had never been written (repeating the
/// first target's logits exactly when it runs again), and prefix + target
/// lands on the one-shot logits of the whole prompt.
#[test]
fn a_rewound_cache_continues_the_prefix_like_a_one_shot_prefill() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();
    let device = Device::Cpu;
    let prefix = [TTS, TEXT, 9707, 13];
    let a = [AUDIO, TTS, TEXT, 100, 101, 102, AUDIO];
    let b = [AUDIO, TTS, TEXT, 200, 201, AUDIO];
    let one_shot = |ids: &[i32]| -> candle_core::Tensor {
        let mut cache = KvCache::new(&weights.config, ids.len(), &device).unwrap();
        weights.prefill(ids, None, &mut cache).unwrap()
    };
    let mut whole = prefix.to_vec();
    whole.extend_from_slice(&a);
    let expected = one_shot(&whole).to_vec2::<f32>().unwrap();

    let mut cache = KvCache::new(&weights.config, prefix.len() + a.len(), &device).unwrap();
    weights.prefill(&prefix, None, &mut cache).unwrap();
    let first = weights.prefill(&a, None, &mut cache).unwrap().to_vec2::<f32>().unwrap();
    cache.rewind(prefix.len()).unwrap();
    assert_eq!(cache.len(), prefix.len());
    weights.prefill(&b, None, &mut cache).unwrap();
    cache.rewind(prefix.len()).unwrap();
    let again = weights.prefill(&a, None, &mut cache).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!(first, again, "the other target must not leak into a repeated one");

    let gap = first.iter().flatten().zip(expected.iter().flatten()).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    eprintln!("prefix + target vs one-shot prefill: logits max abs {gap:.3e}");
    assert!(gap < 0.5, "prefix + target strays {gap} from the one-shot prefill");
}

#[test]
fn dequantized_matmuls_track_the_quantized_path() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let frames = 3;
    let prompt = reference_prompt(frames);
    let reference = ReferenceCodes { codes: &codes(frames, 9), frames };
    let max_ctx = prompt.len() + 2;

    let mut quant_cache = KvCache::new(&weights.config, max_ctx, &Device::Cpu).unwrap();
    let quant = weights.prefill(&prompt, Some(reference), &mut quant_cache).unwrap();
    let mut dequant_cache = KvCache::new(&weights.config, max_ctx, &Device::Cpu).unwrap();
    let dequant = weights
        .prefill_with_path(&prompt, Some(reference), &mut dequant_cache, MatmulPath::Dequantized)
        .unwrap();

    let q = quant.to_vec2::<f32>().unwrap();
    let d = dequant.to_vec2::<f32>().unwrap();
    let max_abs = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    };
    // The dequantized path rounds every matmul input to F16, so the gap is
    // activation-precision, not weight error; it must stay small relative to
    // the logit scale and must not move the greedy pick.
    let mut worst_rel = 0f32;
    let mut flips = 0;
    for c in 0..q.len() {
        let err = max_abs(&q[c], &d[c]);
        let scale = q[c].iter().fold(0f32, |m, v| m.max(v.abs()));
        let rel = err / scale;
        worst_rel = worst_rel.max(rel);
        let (qa, da) = (argmax(&q[c]), argmax(&d[c]));
        if qa != da {
            flips += 1;
        }
        eprintln!(
            "codebook {c}: max abs {err:.3} ({:.2}% of {scale:.1}), greedy {qa} vs {da}",
            rel * 100.0
        );
    }
    eprintln!("worst max-abs {worst_rel:.4} of scale, greedy flips {flips}/{}", q.len());
    assert!(worst_rel < 0.05, "relative logit gap {worst_rel} exceeds 5%");
    assert_eq!(flips, 0, "greedy picks change under dequantization");
}

/// Prefill `prompt` then take `steps` steps on `device`, once through the
/// fused attention kernels and once through the explicit path; returns the
/// worst logit gap relative to the logit scale and the number of changed
/// greedy picks.
fn fused_vs_explicit(path: &Path, device: &Device, prompt: &[i32], reference: Option<ReferenceCodes<'_>>, steps: usize) -> (f32, usize) {
    let mut weights = load(path, device, &NullSink).unwrap();
    let mut run = |fused: bool| -> Vec<Vec<Vec<f32>>> {
        weights.fused_attention = fused;
        let mut cache = KvCache::new(&weights.config, prompt.len() + steps, device).unwrap();
        let mut logits = weights.prefill(prompt, reference, &mut cache).unwrap();
        let mut rows = vec![logits.to_vec2::<f32>().unwrap()];
        for step in 0..steps {
            let frame = codes(1, 100 + step as u64);
            logits = weights.step(&frame, &mut cache).unwrap();
            rows.push(logits.to_vec2::<f32>().unwrap());
        }
        rows
    };
    let (explicit, fused) = (run(false), run(true));
    let mut worst_rel = 0f32;
    let mut flips = 0;
    for (step, (e, g)) in explicit.iter().zip(&fused).enumerate() {
        for c in 0..e.len() {
            let scale = e[c].iter().fold(0f32, |m, v| m.max(v.abs()));
            let err = e[c].iter().zip(&g[c]).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            worst_rel = worst_rel.max(err / scale);
            if argmax(&e[c]) != argmax(&g[c]) {
                flips += 1;
                eprintln!("step {step} codebook {c}: greedy {} vs {}", argmax(&e[c]), argmax(&g[c]));
            }
        }
    }
    eprintln!("fused vs explicit attention: worst gap {worst_rel:.4} of scale, greedy flips {flips}");
    (worst_rel, flips)
}

fn assert_tracks_the_explicit_path(gap: (f32, usize)) {
    assert!(gap.0 < 0.05, "relative logit gap {} exceeds 5%", gap.0);
    assert_eq!(gap.1, 0, "greedy picks change under the fused attention kernels");
}

/// Metal runs a prefill block through the tiled kernel and each step through
/// the vector kernel (F16 q/K/V, GQA in-kernel); both must agree with the
/// explicit path on every greedy pick, with a gap small against the logit
/// scale.
#[test]
fn fused_step_attention_tracks_the_explicit_path() {
    let Some(path) = model_path() else { return };
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let frames = 3;
    let prompt = reference_prompt(frames);
    let reference = ReferenceCodes { codes: &codes(frames, 9), frames };
    assert_tracks_the_explicit_path(fused_vs_explicit(&path, &device, &prompt, Some(reference), 4));
}

/// A text-only prompt has no Reference Audio block, so the prefill block is
/// a longer run of text positions through the tiled kernel.
#[test]
fn fused_attention_tracks_the_explicit_path_without_reference() {
    let Some(path) = model_path() else { return };
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let mut prompt = vec![TTS, TEXT];
    prompt.extend(std::iter::repeat_n(9707, 60));
    prompt.push(AUDIO);
    assert_tracks_the_explicit_path(fused_vs_explicit(&path, &device, &prompt, None, 3));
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

#[test]
fn teacher_forcing_scores_every_reference_frame() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let frames = 5;
    let prompt = reference_prompt(frames);
    let reference = ReferenceCodes { codes: &codes(frames, 3), frames };
    let check = weights.teacher_forcing(&prompt, reference).unwrap();
    assert_eq!(check.frames, frames);
    assert!(check.top1 <= frames);
    assert!((0.0..=1.0).contains(&check.accuracy()));
    // A prompt without the Reference Audio block cannot be teacher-forced.
    let bare = ReferenceCodes { codes: &codes(1, 1), frames: 1 };
    assert!(weights.teacher_forcing(&text_prompt(), bare).is_err());
}
