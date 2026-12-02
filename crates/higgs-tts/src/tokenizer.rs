//! Text tokenizer: the model ships a standard HuggingFace `tokenizer.json`
//! (a Qwen2 vocab with GPT-2 byte-level BPE), plus 84 added tokens — the
//! `<|...|>` control tokens and the emotion / style / sfx / prosody tags.
//!
//! The added tokens are matched inside plain text, so a target like
//! `<|emotion:elation|>太棒了` comes back as one id for the tag followed by
//! the ordinary BPE ids of the rest.

use anyhow::{anyhow, bail, Result};
use std::path::Path;
use tokenizers::Tokenizer;

/// Ids of the prompt control tokens, resolved from the tokenizer file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlTokens {
    pub tts: i32,
    pub ref_text: i32,
    pub ref_audio: i32,
    pub text: i32,
    pub audio: i32,
}

#[derive(Debug)]
pub struct HiggsTokenizer {
    inner: Tokenizer,
    controls: ControlTokens,
}

impl HiggsTokenizer {
    /// Load a `tokenizer.json`. Fails if it is not the TTS tokenizer, i.e.
    /// if any of the five control tokens is absent.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = Tokenizer::from_file(path)
            .map_err(|e| anyhow!("loading tokenizer {}: {e}", path.display()))?;
        let lookup = |name: &str| -> Result<i32> {
            match inner.token_to_id(name) {
                Some(id) => Ok(id as i32),
                None => bail!("tokenizer {} has no {name} token", path.display()),
            }
        };
        let controls = ControlTokens {
            tts: lookup("<|tts|>")?,
            ref_text: lookup("<|ref_text|>")?,
            ref_audio: lookup("<|ref_audio|>")?,
            text: lookup("<|text|>")?,
            audio: lookup("<|audio|>")?,
        };
        Ok(Self { inner, controls })
    }

    pub fn controls(&self) -> ControlTokens {
        self.controls
    }

    /// Encode text without BOS/EOS (`add_special_tokens=false`). Control
    /// tags that appear literally in `text` are matched as added tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing {text:?}: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }
}
