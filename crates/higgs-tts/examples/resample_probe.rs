//! Resampler parity probe: raw f32 mono 24 kHz in → raw f32 mono 16 kHz out.
//!
//! cargo run -p higgs-tts --release --example resample_probe -- <in.f32> <out.f32>

use anyhow::{bail, Result};
use higgs_tts::codec::resample::resample_polyphase;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        bail!("usage: resample_probe <in.f32> <out.f32>");
    }
    let raw = std::fs::read(&args[0])?;
    let input: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let out = resample_polyphase(&input, 24_000, 16_000);
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&args[1], bytes)?;
    println!("{} -> {}", input.len(), out.len());
    Ok(())
}
