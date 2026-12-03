//! Higgs Audio v3 TTS engine: a Qwen3-4B causal backbone over a fused
//! text/audio vocabulary, 8 delayed-stream RVQ codebooks and the acoustic
//! codec (decoder for synthesis, encoder + semantic model for references).
//!
//! Weights come from a GGUF file (`weights`); `config` holds the
//! hyper-parameters read from its metadata. Long targets are split into
//! sentence chunks (`chunk`) that are generated under one voice and joined
//! (`audio`).

pub mod audio;
pub mod backbone;
pub mod chunk;
pub mod codec;
pub mod config;
pub mod delayed;
pub mod device;
pub mod generate;
pub mod prompt;
pub mod tokenizer;
pub mod weights;

pub use audio::SILENCE_DB;
pub use backbone::{KvCache, MatmulPath, ReferenceCodes, TeacherForcing};
pub use chunk::DEFAULT_CHUNK_TOKENS;
pub use codec::EncodedReference;
pub use config::HiggsConfig;
pub use generate::{Generated, SampleParams, Synthesized, VoiceRef};
pub use prompt::{build_prompt, Reference};
pub use tokenizer::{ControlTokens, HiggsTokenizer};
pub use weights::Weights;
