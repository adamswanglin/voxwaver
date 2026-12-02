# Higgs TTS 3 weights load from GGUF and run through candle's quantized matmul, in a dedicated engine crate

Voxwaver's second speech model, Higgs TTS 3, ships only as llama.cpp GGUF exports, so the engine reads them with candle's `gguf_file`/`QMatMul` instead of the safetensors + `MmapedSafetensors` path OmniVoice uses, and lives in its own crate rather than inside `crates/omnivoice`. The backbone matrices stay quantized on the GPU (real memory savings for a 4 B model), while the audio codec is dequantised at load because its transposed convolutions must run in fp32 anyway.

## Considered Options

- **Dequantise everything at load and reuse the plain-Tensor OmniVoice code shapes** — simplest, but forfeits the ~6 GB memory advantage that is the whole point of the Q4_K/Q6_K files.
- **Put Higgs TTS 3 inside the omnivoice crate as a module** — rejected: the two models share no architecture (bidirectional unmasking vs. causal delayed codebooks) and coupling them would make OmniVoice regressions likely.
- **Use the NVFP4 / MLX / AWQ community exports instead** — rejected: none of them are a complete model or a format candle can execute on Metal with real savings.

## Consequences

- Two engine crates coexist behind the app-level engine facade; `crates/omnivoice` is never touched for Higgs work.
- Correctness is anchored to a reference C++ implementation (HiggsTTS.cpp) via code- and sample-level parity tests rather than to a Python runtime, which is not available on the dev machine.
