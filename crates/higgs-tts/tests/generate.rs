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
fn decode_generated_returns_finite_audio() {
    let Some(path) = model_path() else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();

    let params = SampleParams { temperature: 0.0, max_new_tokens: 16, ..SampleParams::default() };
    let generated = weights.generate(&text_prompt(), None, &params, &CancelFlag::new(), &NullSink).unwrap();
    let pcm = weights.decode_generated(&generated, &NullSink).unwrap();
    assert!(!pcm.is_empty(), "decoder returned no samples");
    assert!(pcm.iter().all(|s| s.is_finite()), "pcm has non-finite samples");
    eprintln!(
        "decode: {:.2} s at {} Hz",
        pcm.len() as f32 / weights.config.sample_rate as f32,
        weights.config.sample_rate
    );
}

fn tokenizer_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("HIGGS_TOKENIZER") {
        return Some(PathBuf::from(path));
    }
    let rel = "models/higgs-tts3-q4_k/higgs_tts_v3_tokenizer.json";
    for up in ["../../", "../../../"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("{up}{rel}"));
        if path.is_file() {
            return Some(path);
        }
    }
    eprintln!("skipping: {rel} not found next to the repo; set HIGGS_TOKENIZER");
    None
}

#[derive(Default)]
struct RecSink(std::sync::Mutex<Vec<String>>);

impl tts_common::ProgressSink for RecSink {
    fn progress(&self, p: tts_common::Progress) {
        use tts_common::Progress::*;
        let label = match p {
            Chunks { total } => format!("chunks:{total}"),
            Prefill { chunk, total, .. } => format!("prefill:{chunk}/{total}"),
            Generating { chunk, total, .. } => format!("generating:{chunk}/{total}"),
            Decoding { chunk, total, .. } => format!("decoding:{chunk}/{total}"),
            Done { .. } => "done".to_string(),
            other => format!("{other:?}"),
        };
        self.0.lock().unwrap().push(label);
    }
}

/// Long text goes through the chunk loop: one `Chunks`, per-chunk stages
/// labelled 1/2 and 2/2, the second chunk cloned from the first, and a
/// single `Done` for the joined audio.
#[test]
fn synthesize_text_chunks_a_long_target_under_one_voice() {
    let (Some(path), Some(tokenizer)) = (model_path(), tokenizer_path()) else { return };
    let weights = load(&path, &Device::Cpu, &NullSink).unwrap();
    let tokenizer = higgs_tts::HiggsTokenizer::load(&tokenizer).unwrap();
    let chunks = higgs_tts::chunk::split_chunks(&tokenizer, LONG_TEXT, higgs_tts::DEFAULT_CHUNK_TOKENS).unwrap();
    assert_eq!(chunks.len(), 2, "{chunks:?}");

    let params = SampleParams { temperature: 0.0, max_new_tokens: 16, ..SampleParams::default() };
    let sink = RecSink::default();
    let out = weights
        .synthesize_text(&tokenizer, LONG_TEXT, None, &params, &CancelFlag::new(), &sink)
        .unwrap();
    let events = sink.0.lock().unwrap().clone();
    assert_eq!(events[0], "chunks:2");
    for wanted in ["prefill:1/2", "prefill:2/2", "decoding:1/2", "decoding:2/2"] {
        assert!(events.contains(&wanted.to_string()), "missing {wanted}: {events:?}");
    }
    assert_eq!(events.iter().filter(|e| e.as_str() == "done").count(), 1, "{events:?}");
    assert_eq!(*events.last().unwrap(), "done");

    // Each chunk ran at most 16 steps → at most 9 frames.
    assert_bounded(&out.first_chunk, 16);
    assert!(out.frames > out.first_chunk.frames && out.frames <= out.first_chunk.frames + 9, "{} frames", out.frames);
    assert!(out.samples.iter().all(|s| s.is_finite()));
}

/// Two sentences that overflow the 75-token budget.
const LONG_TEXT: &str = "严冬时节，鹅毛一样的大雪片在天空中到处飞舞着，有一个王后坐在王宫里的一扇窗子边，正在为她的女儿做针线活儿，寒风卷着雪片飘进了窗子，乌木窗台上飘落了不少雪花。她抬头向窗外望去，一不留神，针刺进了她的手指，红红的鲜血从针口流了出来，有三点血滴落在飘进窗子的雪花上。";

/// Three chunks' worth.
const LONGER_TEXT: &str = "严冬时节，鹅毛一样的大雪片在天空中到处飞舞着，有一个王后坐在王宫里的一扇窗子边，正在为她的女儿做针线活儿，寒风卷着雪片飘进了窗子，乌木窗台上飘落了不少雪花。她抬头向窗外望去，一不留神，针刺进了她的手指，红红的鲜血从针口流了出来，有三点血滴落在飘进窗子的雪花上。夜幕降临的时候，森林里静悄悄的，小鹿们回到各自的窝里，猫头鹰睁大了眼睛开始巡逻，微风穿过树梢发出沙沙的响声，远处的山峦在月光下显得格外安静而神秘。";

/// Metal keeps a second acoustic decoder on the CPU, read through the slot
/// filter; it decodes bit for bit like the decoder of a CPU-loaded model.
#[test]
fn cpu_decoder_matches_a_cpu_loaded_model() {
    let (Some(path), Ok(device)) = (model_path(), Device::new_metal(0)) else { return };
    let weights = load(&path, &device, &NullSink).unwrap();
    assert!(weights.cpu_decoder.is_some(), "Metal loads a CPU decoder");
    let reference = load(&path, &Device::Cpu, &NullSink).unwrap();
    assert!(reference.cpu_decoder.is_none(), "the CPU model needs no second decoder");

    let frames = 100;
    let n = HiggsConfig::default().n_codebooks;
    let mut state = 11u64;
    let codes: Vec<i32> = (0..frames * n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 1024) as i32
        })
        .collect();
    let cpu = weights.decode_generated(&higgs_tts::Generated { codes: codes.clone(), frames }, &NullSink).unwrap();
    let expected = reference.decode_acoustic(&codes, frames).unwrap();
    assert_eq!(cpu, expected);
    let gpu = weights.decode_acoustic(&codes, frames).unwrap();
    let max_abs = cpu.iter().zip(&gpu).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("cpu decoder vs gpu decoder: max abs {max_abs:.3e}");
}

/// With a CPU decoder a chunk's decode runs beside the next chunk's
/// generation: its `Decoding` lands while the next chunk is generating,
/// before the chunk after that starts; `Done` comes once, at the end.
#[test]
fn chunks_decode_beside_the_next_chunk_generation() {
    let (Some(path), Some(tokenizer), Ok(device)) = (model_path(), tokenizer_path(), Device::new_metal(0)) else { return };
    let weights = load(&path, &device, &NullSink).unwrap();
    let tokenizer = higgs_tts::HiggsTokenizer::load(&tokenizer).unwrap();
    assert_eq!(higgs_tts::chunk::split_chunks(&tokenizer, LONGER_TEXT, higgs_tts::DEFAULT_CHUNK_TOKENS).unwrap().len(), 3);

    let params = SampleParams::default();
    let sink = RecSink::default();
    let out = weights
        .synthesize_text(&tokenizer, LONGER_TEXT, None, &params, &CancelFlag::new(), &sink)
        .unwrap();
    let events = sink.0.lock().unwrap().clone();
    eprintln!("{events:?}");
    let pos = |label: &str| events.iter().position(|e| e == label).unwrap_or_else(|| panic!("missing {label}"));
    for chunk in 1..=3 {
        assert!(pos(&format!("generating:{chunk}/3")) < pos(&format!("decoding:{chunk}/3")), "{events:?}");
    }
    // Chunk 1's decode lands while chunk 2 generates, before chunk 3 starts.
    let d1 = pos("decoding:1/3");
    assert!(events[..d1].contains(&"generating:2/3".to_string()), "{events:?}");
    assert!(d1 < pos("prefill:3/3"), "{events:?}");
    assert_eq!(events.iter().filter(|e| e.as_str() == "done").count(), 1, "{events:?}");
    assert_eq!(events.last().unwrap(), "done");
    assert!(out.samples.iter().all(|s| s.is_finite()));
}

struct CancelOnGenerating {
    cancel: CancelFlag,
    at: std::sync::Mutex<Option<std::time::Instant>>,
}

impl tts_common::ProgressSink for CancelOnGenerating {
    fn progress(&self, p: tts_common::Progress) {
        if let tts_common::Progress::Generating { chunk: 2, .. } = p {
            let mut at = self.at.lock().unwrap();
            if at.is_none() {
                self.cancel.cancel();
                *at = Some(std::time::Instant::now());
            }
        }
    }
}

/// Cancelling while a chunk generates returns within a second, with the
/// CPU decode of the previous chunk stopped and its result dropped.
#[test]
fn cancelling_during_generation_stops_the_cpu_decode() {
    let (Some(path), Some(tokenizer), Ok(device)) = (model_path(), tokenizer_path(), Device::new_metal(0)) else { return };
    let weights = load(&path, &device, &NullSink).unwrap();
    let tokenizer = higgs_tts::HiggsTokenizer::load(&tokenizer).unwrap();
    let sink = CancelOnGenerating { cancel: CancelFlag::new(), at: std::sync::Mutex::new(None) };

    let err = weights
        .synthesize_text(&tokenizer, LONGER_TEXT, None, &SampleParams::default(), &sink.cancel, &sink)
        .unwrap_err();
    assert!(err.to_string().contains("cancelled"), "{err}");
    let waited = sink.at.lock().unwrap().unwrap().elapsed();
    eprintln!("cancelled during chunk 2: returned after {waited:.2?}");
    assert!(waited < std::time::Duration::from_secs(1), "cancellation took {waited:?}");
}
