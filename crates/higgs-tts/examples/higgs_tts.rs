//! End-to-end Higgs TTS 3 CLI: text (+ optional voice reference) → Delayed
//! Stream generation → Acoustic Decoder → WAV. Long text is split into
//! sentence chunks of ~20 s; without a voice reference the first chunk's
//! codes become the reference for the rest.
//!
//! cargo run -p higgs-tts --features metal --release --example higgs_tts -- \
//!     --gguf <model.gguf> --tokenizer <tokenizer.json> \
//!     --text "Hello there." --out out.wav \
//!     [--ref-wav ref.wav [--ref-text "reference transcript"]] [--tf-check] \
//!     [--ref-codes codes.bin] [--codes-out codes.bin] \
//!     [--temperature 0.8] [--top-k 50] [--max-new-tokens 1024] [--seed 0] \
//!     [--device auto|cpu|metal|cuda]
//!
//! `--max-new-tokens` caps every chunk; `--codes-out` writes the first
//! chunk's codes (frame-major `[T, 8]` i32), the format `--ref-codes` reads.

use anyhow::{bail, Context, Result};
use higgs_tts::config::FRAME_RATE;
use higgs_tts::device::select_device;
use higgs_tts::weights;
use higgs_tts::{build_prompt, VoiceRef, HiggsTokenizer, Reference, SampleParams};
use std::path::PathBuf;
use std::time::Instant;
use tts_common::wavio::{read_wav_mono, write_wav};
use tts_common::{CancelFlag, Progress, ProgressSink};

struct Cli {
    gguf: PathBuf,
    tokenizer: PathBuf,
    text: String,
    ref_wav: Option<PathBuf>,
    ref_codes: Option<PathBuf>,
    ref_text: Option<String>,
    tf_check: bool,
    codes_out: Option<PathBuf>,
    out: PathBuf,
    params: SampleParams,
    device: String,
}

fn parse_args() -> Result<Cli> {
    let mut args = std::env::args().skip(1);
    let mut gguf = None;
    let mut tokenizer = None;
    let mut text = None;
    let mut ref_wav = None;
    let mut ref_codes = None;
    let mut ref_text = None;
    let mut tf_check = false;
    let mut codes_out = None;
    let mut out = PathBuf::from("out.wav");
    let mut params = SampleParams::default();
    let mut device = "auto".to_string();
    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--gguf" => gguf = Some(PathBuf::from(value()?)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
            "--text" => text = Some(value()?),
            "--ref-wav" => ref_wav = Some(PathBuf::from(value()?)),
            "--ref-codes" => ref_codes = Some(PathBuf::from(value()?)),
            "--ref-text" => ref_text = Some(value()?),
            "--tf-check" => tf_check = true,
            "--codes-out" => codes_out = Some(PathBuf::from(value()?)),
            "--out" => out = PathBuf::from(value()?),
            "--temperature" => params.temperature = value()?.parse()?,
            "--top-k" => params.top_k = value()?.parse()?,
            "--max-new-tokens" => params.max_new_tokens = value()?.parse()?,
            "--seed" => params.seed = value()?.parse()?,
            "--device" => device = value()?,
            other => bail!("unknown argument {other:?}"),
        }
    }
    Ok(Cli {
        gguf: gguf.context("--gguf is required")?,
        tokenizer: tokenizer.context("--tokenizer is required")?,
        text: text.context("--text is required")?,
        ref_wav,
        ref_codes,
        ref_text,
        tf_check,
        codes_out,
        out,
        params,
        device,
    })
}

struct StderrProgress(Instant);

impl ProgressSink for StderrProgress {
    fn progress(&self, p: Progress) {
        let at = self.0.elapsed().as_secs_f64();
        match p {
            Progress::Chunks { total } => eprintln!("[{at:7.2}s] text split into {total} chunks"),
            Progress::Prefill { chunk, total, tokens } => {
                eprintln!("[{at:7.2}s] chunk {chunk}/{total}: prefilling {tokens} tokens")
            }
            Progress::Generating { chunk, total, frames, .. } => {
                eprintln!("[{at:7.2}s] chunk {chunk}/{total}: generated {frames} frames")
            }
            Progress::Decoding { chunk, total, frames_total } => {
                eprintln!("[{at:7.2}s] chunk {chunk}/{total}: decoding {frames_total} frames")
            }
            Progress::Done { frames, seconds } => {
                eprintln!("[{at:7.2}s] {frames} frames ({seconds:.2}s audio)")
            }
            _ => {}
        }
    }

    fn log(&self, msg: &str) {
        eprintln!("[{:7.2}s] {msg}", self.0.elapsed().as_secs_f64());
    }
}

fn main() -> Result<()> {
    let cli = parse_args()?;
    let start = Instant::now();
    let device = select_device(&cli.device)?;
    let tokenizer = HiggsTokenizer::load(&cli.tokenizer)?;
    eprintln!("[higgs] loading {} on {device:?}", cli.gguf.display());
    let sink = StderrProgress(start);
    let weights = weights::load(&cli.gguf, &device, &sink)?;

    let encoded = match (&cli.ref_wav, &cli.ref_codes) {
        (Some(_), Some(_)) => bail!("give either --ref-wav or --ref-codes, not both"),
        (Some(path), None) => {
            let (pcm, sr) = read_wav_mono(path)?;
            anyhow::ensure!(
                sr == weights.config.sample_rate,
                "reference WAV is {sr} Hz, expected {} Hz",
                weights.config.sample_rate
            );
            eprintln!(
                "[higgs] encoding {:.2}s reference: {}",
                pcm.len() as f64 / sr as f64,
                path.display()
            );
            Some(weights.encode_reference(&pcm)?)
        }
        (None, Some(path)) => {
            let n = weights.config.n_codebooks;
            let raw = std::fs::read(path)?;
            anyhow::ensure!(raw.len() % (4 * n) == 0, "{} is not rows of {n} i32", path.display());
            let codes: Vec<i32> = raw
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let frames = codes.len() / n;
            eprintln!("[higgs] reading {frames} reference frames from {}", path.display());
            Some(higgs_tts::EncodedReference { codes, frames })
        }
        (None, None) => None,
    };
    let voice = encoded
        .as_ref()
        .map(|codes| VoiceRef { codes, transcript: cli.ref_text.as_deref() });

    if cli.tf_check {
        let Some(voice) = voice else {
            bail!("--tf-check needs --ref-wav or --ref-codes");
        };
        let n = weights.config.n_codebooks;
        let prompt = build_prompt(
            &tokenizer,
            &cli.text,
            Reference { transcript: voice.transcript, audio_slots: Some(voice.codes.frames + n - 1) },
        )?;
        let check = weights.teacher_forcing(&prompt, voice.codes.reference())?;
        eprintln!(
            "[higgs] teacher forcing on the reference: codebook 0 top-1 {}/{} ({:.1}%)",
            check.top1,
            check.frames,
            100.0 * check.accuracy()
        );
    }

    let cancel = CancelFlag::new();
    let synthesized =
        weights.synthesize_text(&tokenizer, &cli.text, voice, &cli.params, &cancel, &sink)?;
    if let Some(path) = &cli.codes_out {
        let mut raw = Vec::with_capacity(synthesized.first_chunk.codes.len() * 4);
        for code in &synthesized.first_chunk.codes {
            raw.extend_from_slice(&code.to_le_bytes());
        }
        std::fs::write(path, &raw)?;
        eprintln!(
            "[higgs] wrote {} codes ({} frames × {}) to {}",
            synthesized.first_chunk.codes.len(),
            synthesized.first_chunk.frames,
            weights.config.n_codebooks,
            path.display()
        );
    }
    let pcm = synthesized.samples;
    if pcm.is_empty() {
        bail!("generation produced no audio");
    }
    write_wav(&cli.out, &pcm, weights.config.sample_rate, false)?;
    let seconds = pcm.len() as f64 / weights.config.sample_rate as f64;
    eprintln!(
        "[higgs] wrote {} ({seconds:.2}s @ {} Hz, {} frames @ {FRAME_RATE} fps)",
        cli.out.display(),
        weights.config.sample_rate,
        synthesized.frames,
    );
    Ok(())
}
