# Technical Notes

Developer-facing documentation for voxwaver: building from source, the
inference pipeline, and the codebase layout. For installation and usage,
see [README.md](README.md) / [README.zh-CN.md](README.zh-CN.md).

## Build

```bash
# Desktop app (recommended entry point)
cd app
pnpm install
pnpm tauri dev      # development
pnpm tauri build    # bundle dmg / app (Metal feature enabled automatically on macOS)

# Plain CLI
cargo run -p omnivoice-cli --release -- --help
```

The candle dependency points to the fork branch
[adamswanglin/candle `voxwaver`](https://github.com/adamswanglin/candle/tree/voxwaver)
(a git dependency; the branch contains: precise bucketing fix for the large
buffer pool, a direct Metal conv1d kernel, and the MLX-ported multi-block
argsort wiring) — no local checkout required.

## Manual Model Setup

Models can be downloaded in one click from within the app (see the README);
alternatively fetch them manually and point the app at the local directory:

```bash
git lfs install
git clone https://huggingface.co/k2-fsa/OmniVoice
# ~3.3 GB; loading requires model.safetensors, tokenizer.json and
# audio_tokenizer/model.safetensors (LFS). The download_files list also
# includes config.json, tokenizer_config.json, chat_template.jinja,
# audio_tokenizer/config.json and audio_tokenizer/preprocessor_config.json.
```

The app validates a local folder against the three required files above
(`models::check_model_dir`); the remaining files are fetched by the in-app
downloader but are not required when importing a local copy.

## Inference Pipeline

A two-stage pipeline aligned with the upstream vllm-omn PyTorch implementation:

1. **generator** — bidirectional Qwen3 backbone + 32-step iterative unmasking,
   producing 8-codebook audio tokens (25 fps)
2. **dac** — HiggsAudioV2 RVQ + DAC decoder → 24 kHz audio

Reference audio (voice cloning) is encoded by the HuBERT semantic encoder +
the audio tokenizer into a reusable token cache; style instructions
(instruct) and language tags are fed directly into generation.

The engine is implemented in Rust (the `omnivoice` crate), on top of a
[huggingface/candle](https://github.com/huggingface/candle) fork, and
embedded directly into the **Tauri v2 + React + Vite + TypeScript** desktop
app — no sidecar process.

## Codebase Layout

| File | Contents |
| --- | --- |
| `crates/omnivoice/src/engine.rs` | Inference engine: resident model, progress callbacks, cancellation, reference-audio encoding, long-text chunking and post-processing |
| `crates/omnivoice/src/generator.rs` | Qwen3 backbone + iterative unmasking sampling |
| `crates/omnivoice/src/qwen3.rs` | Qwen3 transformer weights and forward pass |
| `crates/omnivoice/src/dac.rs` | HiggsAudioV2 RVQ + DAC decoder |
| `crates/omnivoice/src/encoder.rs` | Cloning reference encoding (HuBERT + audio tokenizer) |
| `crates/omnivoice/src/hubert.rs` | HuBERT semantic encoder |
| `crates/omnivoice/src/duration.rs` | Duration estimation (reference calibration + speed) |
| `crates/omnivoice/src/text.rs` | Long-text splitting (punctuation-based sentence split, abbreviation protection, min-chunk merging) |
| `crates/omnivoice/src/bin/cli.rs` | `omnivoice-cli` command line |
| `crates/tts-common/` | Cancel flags, progress events, WAV I/O and resampling |
| `app/` | Tauri desktop app (Rust backend + React frontend) |

## Higgs TTS 3 Performance

Reproduce with the probe (numbers below: M4 base, 16 GB, Metal, Q4_K GGUF,
2026-12-02, GPU otherwise idle; `PERF_EXPLICIT=1` switches the decode step
back to the explicit attention path):

```
cargo run -p higgs-tts --features metal --release --example perf_probe -- \
    <model.gguf> <tokenizer.json> 20 metal
```

| Scenario | Time | Notes |
| --- | --- | --- |
| Decode step, cache length 286 / 526 / 1086 | 51 / 70 / 115 ms | fused `sdpa` vector kernel over the F16 cache; the explicit path took 193 / 327 / 654 ms (3.6–5.7× faster in back-to-back runs) |
| KV cache copies per step (k, v × 36 layers) at L = 286 / 526 / 1086 | 18 / 34 / 77 ms | the `transpose + contiguous()` the fused kernel needs on the `[L, kv heads, dim]` cache: the generic strided copy runs at a few GB/s, and is now what makes the step grow with L |
| Weight reads per step (7 QMatMul × 36 layers) | 25 ms | q/k/v/o 78 GB/s, gate/up/down 81 GB/s of 120 GB/s peak; the floor for a decode step |
| Fused-attention floor (`sdpa` × 36) at L = 307 / 547 / 1107 | 0.8 / 1.3 / 3.4 ms | the attention block itself, now what the step runs |
| Prefill, 526 positions | 3.7 s | MM path 2.09 s (2.17 TFLOPS); attention glue 0.7 s |
| QMatMul MM path, 2–32 input rows | ~123 ms per step | flat: the kernel works in 32-row tiles, so batching only pays from ~4 sequences up (m = 7 → 2.6×, m = 14 → 5× per sequence) |
| Acoustic Decoder, 10 s of audio | 2.3 s | real-time factor 0.23 |
