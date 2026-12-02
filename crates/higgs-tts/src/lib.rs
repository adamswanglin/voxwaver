//! Higgs Audio v3 TTS engine: a Qwen3-4B causal backbone over a fused
//! text/audio vocabulary, 8 delayed-stream RVQ codebooks and the acoustic
//! codec (decoder for synthesis, encoder + semantic model for references).
//!
//! Weights come from a GGUF file (`weights`); `config` holds the
//! hyper-parameters read from its metadata.

pub mod backbone;
pub mod codec;
pub mod config;
pub mod delayed;
pub mod device;
pub mod generate;
pub mod prompt;
pub mod tokenizer;
pub mod weights;

pub use backbone::{KvCache, MatmulPath, ReferenceCodes, TeacherForcing};
pub use codec::EncodedReference;
pub use config::HiggsConfig;
pub use generate::{Generated, SampleParams};
pub use prompt::{build_prompt, Reference};
pub use tokenizer::{ControlTokens, HiggsTokenizer};
pub use weights::Weights;
