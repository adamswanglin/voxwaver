//! Greedy parity dump: decode a fixed prompt to `frames` Audio Frames at
//! temperature 0 and print one line of codes per frame, so two builds can be
//! compared frame by frame (`diff` shows the first divergence).
//!
//! cargo run -p higgs-tts --features metal --release --example greedy_dump -- \
//!     <model.gguf> <tokenizer.json> [frames=200] [cpu|metal|cuda|auto]

use anyhow::{Context, Result};
use higgs_tts::backbone::ReferenceCodes;
use higgs_tts::config::HiggsConfig;
use higgs_tts::device::select_device;
use higgs_tts::generate::SampleParams;
use higgs_tts::prompt::{build_prompt, Reference};
use higgs_tts::tokenizer::HiggsTokenizer;
use higgs_tts::weights;
use std::path::PathBuf;
use tts_common::{CancelFlag, NullSink};

const REF_FRAMES: usize = 40;

fn reference_codes(frames: usize) -> Vec<i32> {
    let n = HiggsConfig::default().n_codebooks;
    let mut state = 0x5eedu64;
    (0..frames * n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 1024) as i32
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: greedy_dump <model.gguf> <tokenizer.json> [frames=200] [cpu|metal|cuda|auto]";
    let gguf = PathBuf::from(args.get(1).context(usage)?);
    let tok_path = PathBuf::from(args.get(2).context(usage)?);
    let frames: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(200);
    let device = select_device(args.get(4).map(String::as_str).unwrap_or("auto"))?;

    let w = weights::load(&gguf, &device, &NullSink)?;
    let tok = HiggsTokenizer::load(&tok_path)?;
    // GREEDY_NO_REF=1 drops the Reference Audio block for a text-only prompt.
    let with_ref = std::env::var_os("GREEDY_NO_REF").is_none();
    let codes = reference_codes(REF_FRAMES);
    let n = HiggsConfig::default().n_codebooks;
    let block = match with_ref {
        true => Reference { transcript: Some("参考音频的文本。"), audio_slots: Some(REF_FRAMES + n - 1) },
        false => Reference::default(),
    };
    let prompt = build_prompt(&tok, "这是一段用于对拍的文本，固定不变。", block)?;
    let params = SampleParams { temperature: 0.0, max_new_tokens: frames, seed: 0, ..SampleParams::default() };
    let t0 = std::time::Instant::now();
    let reference = with_ref.then(|| ReferenceCodes { codes: &codes, frames: REF_FRAMES });
    let generated = w.generate(&prompt, reference, &params, &CancelFlag::new(), &NullSink)?;
    eprintln!("{} frames in {:.1} s", generated.frames, t0.elapsed().as_secs_f64());
    for row in generated.codes.chunks_exact(n) {
        println!("{}", row.iter().map(i32::to_string).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}
