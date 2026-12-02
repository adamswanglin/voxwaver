//! Teacher-forcing probe: feed a pre-encoded Reference Codes dump (e.g. the
//! oracle's `/tmp/oracle_ref_codes.bin`) and report codebook-0 top-1 accuracy
//! over the reference segment.
//!
//! cargo run -p higgs-tts --release --example tf_check -- \
//!     <model.gguf> <tokenizer.json> <ref_codes.bin> <text> \
//!     [--ref-text "<reference transcript>"] [--device cpu|metal|auto]

use anyhow::{Context, Result};
use higgs_tts::device::select_device;
use higgs_tts::weights::load;
use higgs_tts::{build_prompt, HiggsTokenizer, Reference};
use std::path::PathBuf;
use tts_common::NullSink;

fn main() -> Result<()> {
    let mut positional = Vec::new();
    let mut ref_text: Option<String> = None;
    let mut device = "auto".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ref-text" => ref_text = Some(args.next().context("--ref-text needs a value")?),
            "--device" => device = args.next().context("--device needs a value")?,
            other => positional.push(other.to_string()),
        }
    }
    let gguf = PathBuf::from(positional.first().context(
        "usage: tf_check <gguf> <tokenizer.json> <ref_codes.bin> <text> [--ref-text <t>] [--device <d>]",
    )?);
    let tokenizer_path = PathBuf::from(positional.get(1).context("tokenizer path")?);
    let codes_path = PathBuf::from(positional.get(2).context("reference codes path")?);
    let text = positional.get(3).context("target text")?;

    let device = select_device(&device)?;
    let weights = load(&gguf, &device, &NullSink)?;
    let tokenizer = HiggsTokenizer::load(&tokenizer_path)?;
    let n = weights.config.n_codebooks;

    let raw = std::fs::read(&codes_path)?;
    anyhow::ensure!(raw.len() % (4 * n) == 0, "codes are not rows of {n} i32");
    let codes: Vec<i32> = raw
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let frames = codes.len() / n;
    println!("reference: {frames} frames × {n} codebooks from {}", codes_path.display());

    let prompt = build_prompt(
        &tokenizer,
        text,
        Reference { transcript: ref_text.as_deref(), audio_slots: Some(frames + n - 1) },
    )?;
    let check = weights.teacher_forcing(
        &prompt,
        higgs_tts::ReferenceCodes { codes: &codes, frames },
    )?;
    println!(
        "teacher forcing: codebook 0 top-1 {}/{} ({:.1}%)",
        check.top1,
        check.frames,
        100.0 * check.accuracy()
    );
    Ok(())
}
