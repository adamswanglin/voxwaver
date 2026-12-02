<div align="center">

<img src="app/app-icon.png" width="160" alt="VoxWeaver" />

# voxwaver

A local, offline text-to-speech (TTS) desktop app powered by
[OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) and
[Higgs TTS 3](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf)

Install and use right away · Fully offline · macOS Metal / NVIDIA CUDA acceleration

**English** | [简体中文](README.zh-CN.md)

</div>

## Screenshots

**Workspace** — type your text, pick a voice, generate speech in one click

![Workspace](example/workspace.jpg)

**Voice Library** — zero-shot voice cloning with instant preview

![Voice Library](example/voices.jpg)

## Installation

Grab the installer for your platform from
[GitHub Releases](https://github.com/adamswanglin/voxwaver/releases) — the app
works out of the box after installation:

| Platform | Installer | Acceleration |
| --- | --- | --- |
| macOS | `.dmg` | Metal |
| Windows | `.exe` installer | CUDA (automatic CPU fallback without an NVIDIA GPU) |
| Linux | `.AppImage` / `.deb` | CUDA (automatic CPU fallback without an NVIDIA GPU) |

**macOS: the app is not signed** (no Apple Developer account), so Gatekeeper
reports it as "damaged" on first launch. Clear the quarantine attribute once
after installing (and again after installing a new version), then open it
normally:

```sh
xattr -cr /Applications/VoxWeaver.app
```

## Getting Started

1. Install and open the app — no environment setup required.
2. On first use, download a model in **Settings → Models** (one time only):
   **OmniVoice** (~3.3 GB) or a **Higgs TTS 3** GGUF quantization
   (Q4_K 2.8 GB / Q6_K 4.0 GB / Q8_0 5.1 GB) — see [Models](#models) below.
   Prefer downloading the files yourself?
   - **OmniVoice**: fetch the model from
     [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (when cloning
     the repo, [Git LFS](https://git-lfs.com) is required for the audio
     tokenizer weights), then link it in **Settings → Models → Select local
     model folder**. The folder must contain `model.safetensors`,
     `tokenizer.json` and `audio_tokenizer/model.safetensors`.
   - **Higgs TTS 3**: put `higgs_tts_v3_tokenizer.json` and the `.gguf` of the
     variant you want (`higgs-v3-tts-q4_k.gguf`, `higgs-v3-tts-q6_k.gguf` or
     `higgs-v3-tts-q8_0.gguf`) from
     [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf)
     in one folder and link it the same way.
3. Go to the **Workspace**, type your text, pick a voice and generate.
   The same seed always produces identical output. Switch between installed
   models in **Settings → Models** at any time — the parameter panel follows
   the active model.
4. Want to replicate someone's voice? Follow the wizard in the
   **Voice Library**: upload a WAV sample and clone it zero-shot. Voices work
   with both models.

All inference runs on your machine — the app works without a network
connection. Your data (settings / voices / history / audio / downloaded
models) is stored in the system app-data directory, e.g.
`~/Library/Application Support/com.voxwaver.app/` on macOS.

## Models

VoxWeaver ships with two engines. Both run fully offline, output 24 kHz mono
audio, clone a voice from a short reference clip and reproduce a generation
exactly with the same seed; they differ in what you can steer and how the
weights are licensed.

| | OmniVoice | Higgs TTS 3 |
| --- | --- | --- |
| Weights | `model.safetensors` + `audio_tokenizer/model.safetensors`, ~3.3 GB | GGUF quantizations: Q4_K 2.8 GB · Q6_K 4.0 GB · Q8_0 5.1 GB (the larger, the closer to the full-precision model) |
| Download | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf) — the three variants share one repository and tokenizer |
| Voice | zero-shot cloning + style instructions (speaker attributes) | zero-shot cloning — the reference clip alone defines the voice |
| Parameters | 14 controls (speed, denoising steps, guidance, temperatures, chunking, …) | temperature 0.8 · top-k 50 · max tokens 1024 · seed 0 (official defaults) |
| Output language tag | optional (follows the text by default) | not supported |
| License | CC-BY-NC | research / non-commercial use only (`boson-higgs-tts3-research-and-non-commercial-license`) |

Higgs TTS 3 is a causal model (Qwen3-4B backbone + RVQ audio codec) that
generates speech one audio frame at a time and stops by itself at the end of
the utterance. Reference audio is encoded once per engine into a token cache
(the three Higgs TTS 3 variants share one), so a Voice created for OmniVoice
works with Higgs TTS 3 unchanged (and vice versa), and parameter values are
remembered per model.

## Features

- **Workspace** — text editing (word count / duration estimate, .txt import),
  voice selection, style instructions (OmniVoice), per-model sampling
  parameters (temperature / seed, fully reproducible with the same seed),
  generation progress with mid-run cancel
- **Voice Library** — zero-shot cloning wizard
  (define a person → upload a WAV sample → confirm transcription & encode).
  Reference audio is encoded once per engine into a token cache and
  reused for every generation, so every voice works with both models; voice
  cards offer instant preview playback
- **History** — local persistence (JSON metadata + wav), batch MP3 export /
  delete / reveal in folder
- **Player** — real-waveform playback bar with seek / fast-forward / rewind
- **Settings** — device switching (auto/CPU/Metal/CUDA), model management
  (OmniVoice and the Higgs TTS 3 variants: HuggingFace download, import local
  directory, delete copies), UI language (13 languages, also used as the
  synthesis language tag)

## Documentation

Build instructions, the inference pipeline and the codebase layout are
covered in [TECHNICAL.md](TECHNICAL.md).

## License

The code in this repository is released under [Apache-2.0](LICENSE); model
weights follow their original licenses: OmniVoice is CC-BY-NC (constrained by
training data such as Emilia), see
[k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice); Higgs TTS 3 is
licensed for research and non-commercial use only
(`boson-higgs-tts3-research-and-non-commercial-license`), see
[NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf).
