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
and the prefill back to the explicit attention path):

```
cargo run -p higgs-tts --features metal --release --example perf_probe -- \
    <model.gguf> <tokenizer.json> 20 metal
```

| Scenario | Time | Notes |
| --- | --- | --- |
| Decode step, cache length 286 / 526 / 1086 | 27 / 28 / 30 ms | flat in the cache length: the fused `sdpa` vector kernel reads the F16 KV cache in place, so a step is the weight reads plus launch overhead. Explicit attention over a copy-grown cache took 193 / 327 / 654 ms |
| Appending one position to the KV cache (k, v × 36 layers) | 0.1–0.3 ms | `slice_set` into preallocated `[kv heads, max_ctx, dim]` buffers |
| Weight reads per step (7 QMatMul × 36 layers) | 25 ms | q/k/v/o 78 GB/s, gate/up/down 81 GB/s of 120 GB/s peak; the floor for a decode step |
| Fused-attention floor (`sdpa` × 36) at L = 307 / 547 / 1107 | 0.8 / 1.3 / 3.4 ms | the attention block itself, now what the step runs |
| Prefill, 286 / 526 / 1086 positions | 1.03 / 1.92 / 3.91 s | MM path 1.70 s (2.67 TFLOPS), tiled `sdpa` over the cache views 0.05 s (causal in-kernel, so no mask tensor), RoPE 0.06 s, bias adds 0.1 s, silu·up 0.03 s, norms and cache copies 0.05 s. The explicit attention took 0.7 s of a 3.7–4.3 s prefill |
| Binary op with a broadcast operand, [540, 32, 128] × [540, 1, 128] | 2.45 ms | 14× the contiguous kernel (0.18 ms): it runs the strided Metal kernel, so RoPE tables and biases are repeated per row (`cat` / block copy, 0.2 ms) before a contiguous op |
| QMatMul MM path, 2–32 input rows | ~123 ms per step | flat: the kernel works in 32-row tiles, so batching only pays from ~4 sequences up (m = 7 → 2.6×, m = 14 → 5× per sequence) |
| Acoustic Decoder, 10 s of audio | Metal 2.3 s, CPU 1.7 s | single-shot probe (real-time factor 0.23 / 0.17); inside a long-text run the Metal decode took ~3 s per 10 s, 17% of the wall time |
| Long text, 13 chunks / 237 s of audio, temperature 0.8, seed 0 | 383 → 329 s | chunk i decodes on the CPU while chunk i+1 generates (`Weights::cpu_decoder`: 62 MB of weights, +1.9 GB peak RSS from the CPU decode's intermediates). The 64 s of decodes leave the critical path; 7 s of waits remain for decodes that outlast the next chunk, and CPU contention slows the prefills by ~7 s. A CPU decode alone takes 3.7 s per 18 s of audio, 1.5–4× that beside generation |
| Chunk prefill under one voice, same 13 chunks | 603–649 → 31–77 positions per chunk, 46–48 → 6–7 s | the chunks after chunk 1 continue one shared prefix (572 positions: `[TTS][REF_TEXT]` chunk 0 `[REF_AUDIO]` its codes, prefilled once in 1.06 s) by rewinding the cache to it and prefilling only their `[TEXT] chunk [AUDIO]` target (`KvCache::rewind`); the seed-0 WAV is byte for byte that of the one-shot prompts. Wall time 322 → 307 s and 317 → 287 s (two A/B runs, reversed order): the generation steps run ~5% slower, as the CPU decode now overlaps them instead of a 3 s prefill |
