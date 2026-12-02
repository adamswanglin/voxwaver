//! End-to-end Higgs TTS 3 CLI: text (+ optional voice reference) → Delayed
//! Stream generation → Acoustic Decoder → WAV.
//!
//! cargo run -p higgs-tts --features metal --release --example higgs_tts -- \
//!     --gguf <model.gguf> --tokenizer <tokenizer.json> \
//!     --text "Hello there." --out out.wav \
//!     [--ref-wav ref.wav [--ref-text "reference transcript"]] [--tf-check] \
//!     [--ref-codes codes.bin] [--codes-out codes.bin] \
//!     [--temperature 0.8] [--top-k 50] [--max-new-tokens 1024] [--seed 0] \
//!     [--device auto|cpu|metal|cuda]

use anyhow::{bail, Context, Result};
use higgs_tts::config::FRAME_RATE;
use higgs_tts::device::select_device;
use higgs_tts::weights;
use higgs_tts::{build_prompt, HiggsTokenizer, Reference, SampleParams};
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
        match p {
            Progress::Prefill { tokens, .. } => eprintln!("[higgs] prefilling {tokens} tokens"),
            Progress::Generating { frames, .. } => eprintln!("[higgs] generated {frames} frames"),
            Progress::Decoding { frames_total, .. } => {
                eprintln!("[higgs] decoding {frames_total} frames")
            }
            Progress::Done { frames, seconds } => {
                eprintln!(
                    "[higgs] {frames} frames ({seconds:.2}s audio) in {:.2}s",
                    self.0.elapsed().as_secs_f64()
                );
            }
            _ => {}
        }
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
    let reference = encoded.as_ref().map(|e| e.reference());
    let prompt = build_prompt(
        &tokenizer,
        &cli.text,
        Reference {
            transcript: cli.ref_text.as_deref(),
            audio_slots: encoded
                .as_ref()
                .map(|e| e.frames + weights.config.n_codebooks - 1),
        },
    )?;
    eprintln!("[higgs] text → {} prompt positions", prompt.len());

    if cli.tf_check {
        let Some(reference) = reference else {
            bail!("--tf-check needs --ref-wav");
        };
        let check = weights.teacher_forcing(&prompt, reference)?;
        eprintln!(
            "[higgs] teacher forcing on the reference: codebook 0 top-1 {}/{} ({:.1}%)",
            check.top1,
            check.frames,
            100.0 * check.accuracy()
        );
    }

    let cancel = CancelFlag::new();
    let generated = weights.generate(&prompt, reference, &cli.params, &cancel, &sink)?;
    if let Some(path) = &cli.codes_out {
        let mut raw = Vec::with_capacity(generated.codes.len() * 4);
        for code in &generated.codes {
            raw.extend_from_slice(&code.to_le_bytes());
        }
        std::fs::write(path, &raw)?;
        eprintln!("[higgs] wrote {} codes ({} frames × {}) to {}", generated.frames, generated.frames, weights.config.n_codebooks, path.display());
    }
    let pcm = weights.decode_generated(&generated, &sink)?;
    if pcm.is_empty() {
        bail!("generation produced no audio");
    }
    write_wav(&cli.out, &pcm, weights.config.sample_rate, false)?;
    let seconds = pcm.len() as f64 / weights.config.sample_rate as f64;
    eprintln!(
        "[higgs] wrote {} ({seconds:.2}s @ {} Hz, {} frames @ {FRAME_RATE} fps)",
        cli.out.display(),
        weights.config.sample_rate,
        (seconds * FRAME_RATE).round() as usize,
    );
    Ok(())
}
