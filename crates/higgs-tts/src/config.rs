//! Hyper-parameters read from the GGUF metadata (`higgs.*` keys), plus the
//! structural constants of the codec that the file does not describe.

use anyhow::{Context, Result};
use candle_core::quantized::gguf_file::Value;
use std::collections::HashMap;

/// Audio samples per codec frame (24 kHz at 25 fps). The GGUF's
/// `higgs.codec.hop_length` says 320, which is the 8 kHz HuBERT hop of the
/// semantic model, not the acoustic codec's.
pub const HOP_LENGTH: usize = 960;
pub const FRAME_RATE: f64 = 25.0;
/// Output sample rate of every v3 GGUF (the metadata's `higgs.codec.sample_rate`).
pub const SAMPLE_RATE: u32 = 24_000;

#[derive(Debug, Clone, PartialEq)]
pub struct HiggsConfig {
    // text backbone (Qwen3-4B)
    pub n_layers: usize,
    pub d_model: usize,
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ff_dim: usize,
    pub vocab_size: usize,
    pub max_pos: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    // codec
    pub n_codebooks: usize,
    pub codec_vocab_size: usize,
    pub codec_out_dim: usize,
    pub sample_rate: u32,
    /// Placeholder id standing in for audio positions in the fused sequence
    /// (-100 in the HF config, stored as u32 in the GGUF).
    pub audio_token_id: i64,
    pub ignore_index: i64,
}

impl Default for HiggsConfig {
    fn default() -> Self {
        Self {
            n_layers: 36,
            d_model: 2560,
            head_dim: 128,
            n_heads: 32,
            n_kv_heads: 8,
            ff_dim: 9728,
            vocab_size: 151_936,
            max_pos: 32_768,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            n_codebooks: 8,
            codec_vocab_size: 1026,
            codec_out_dim: 2560,
            sample_rate: SAMPLE_RATE,
            audio_token_id: -100,
            ignore_index: -100,
        }
    }
}

impl HiggsConfig {
    /// Blocks of the acoustic encoder/decoder, each with `RES_UNITS`
    /// residual units.
    pub const AC_BLOCKS: usize = 5;
    pub const RES_UNITS: usize = 3;
    /// Channels entering block b of the decoder (`AC_DEC_CH[b]`); the encoder
    /// mirrors it (`AC_ENC_CH[b]`, block b outputs `AC_ENC_CH[b + 1]`).
    pub const AC_DEC_CH: [usize; 6] = [1024, 512, 256, 128, 64, 32];
    pub const AC_ENC_CH: [usize; 6] = [64, 128, 256, 512, 1024, 2048];
    /// Compressed channel count between `fc2` / the decoder's `conv1`.
    pub const AC_COMPRESSED: usize = 256;
    pub const AC_KERNEL: [usize; 5] = [16, 10, 8, 4, 6];
    pub const AC_STRIDE: [usize; 5] = [8, 5, 4, 2, 3];
    /// Latent dimension each VQ codebook quantizes (`project_in` 1024 → 64,
    /// `project_out` 64 → 1024; the per-codebook outputs are summed).
    pub const QUANT_DIM: usize = 64;
    /// Entries per VQ codebook; `codec_vocab_size` (1026) is this plus two
    /// special ids the fused head can emit.
    pub const VQ_ENTRIES: usize = 1024;
    // semantic model (HuBERT-style wav2vec 2.0, 12 layers, dim 768)
    pub const SEM_DIM: usize = 768;
    pub const SEM_FFN_DIM: usize = 3072;
    pub const SEM_ENC_LAYERS: usize = 12;
    pub const SEM_FE_DIM: usize = 512;
    pub const SEM_FE_KERNEL: [usize; 7] = [10, 3, 3, 3, 3, 2, 2];
    /// Conv blocks of `enc_sem` / `dec_sem`, each with two residual units.
    pub const SEM_CONV_BLOCKS: usize = 2;
    pub const SEM_CONV_RES_UNITS: usize = 2;

    /// Rows of the fused audio head: one vocab per codebook.
    pub fn fused_vocab(&self) -> usize {
        self.n_codebooks * self.codec_vocab_size
    }

    pub fn from_metadata(md: &HashMap<String, Value>) -> Result<Self> {
        let arch = md
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .context("general.architecture missing")?;
        anyhow::ensure!(arch == "higgs-tts", "not a Higgs TTS GGUF (architecture {arch:?})");
        let us = |k: &str| -> Result<usize> {
            let v = md
                .get(k)
                .with_context(|| format!("metadata {k} missing"))?
                .to_u32()
                .with_context(|| format!("metadata {k} is not a u32"))?;
            Ok(v as usize)
        };
        let fs = |k: &str| -> Result<f64> {
            let v = md
                .get(k)
                .with_context(|| format!("metadata {k} missing"))?
                .to_f32()
                .with_context(|| format!("metadata {k} is not an f32"))?;
            Ok(v as f64)
        };
        let i32_of = |k: &str| -> Result<i64> {
            let v = md
                .get(k)
                .with_context(|| format!("metadata {k} missing"))?
                .to_u32()
                .with_context(|| format!("metadata {k} is not a u32"))?;
            Ok(v as i32 as i64)
        };
        let cfg = Self {
            n_layers: us("higgs.text.n_layers")?,
            d_model: us("higgs.text.d_model")?,
            head_dim: us("higgs.text.head_dim")?,
            n_heads: us("higgs.text.n_heads")?,
            n_kv_heads: us("higgs.text.n_kv_heads")?,
            ff_dim: us("higgs.text.ff_dim")?,
            vocab_size: us("higgs.text.vocab_size")?,
            max_pos: us("higgs.text.max_pos")?,
            rope_theta: fs("higgs.text.rope_theta")?,
            rms_norm_eps: fs("higgs.text.rms_norm_eps")?,
            n_codebooks: us("higgs.codec.n_codebooks")?,
            codec_vocab_size: us("higgs.codec.vocab_size")?,
            codec_out_dim: us("higgs.codec.out_dim")?,
            sample_rate: us("higgs.codec.sample_rate")? as u32,
            audio_token_id: i32_of("higgs.audio_token_id")?,
            ignore_index: i32_of("higgs.ignore_index")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Refuse files whose backbone width the codec weights do not match.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.codec_out_dim == self.d_model,
            "codec out_dim {} != backbone d_model {}",
            self.codec_out_dim,
            self.d_model
        );
        anyhow::ensure!(
            self.codec_vocab_size == Self::VQ_ENTRIES + 2,
            "codec vocab_size {} is not {} codes + 2 specials",
            self.codec_vocab_size,
            Self::VQ_ENTRIES
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::gguf_file::Value;

    fn metadata() -> HashMap<String, Value> {
        let mut md = HashMap::new();
        md.insert("general.architecture".into(), Value::String("higgs-tts".into()));
        let u = |md: &mut HashMap<String, Value>, k: &str, v: u32| {
            md.insert(k.into(), Value::U32(v));
        };
        u(&mut md, "higgs.text.n_layers", 36);
        u(&mut md, "higgs.text.d_model", 2560);
        u(&mut md, "higgs.text.head_dim", 128);
        u(&mut md, "higgs.text.n_heads", 32);
        u(&mut md, "higgs.text.n_kv_heads", 8);
        u(&mut md, "higgs.text.ff_dim", 9728);
        u(&mut md, "higgs.text.vocab_size", 151_936);
        u(&mut md, "higgs.text.max_pos", 32_768);
        md.insert("higgs.text.rope_theta".into(), Value::F32(1_000_000.0));
        md.insert("higgs.text.rms_norm_eps".into(), Value::F32(1e-6));
        u(&mut md, "higgs.codec.n_codebooks", 8);
        u(&mut md, "higgs.codec.vocab_size", 1026);
        u(&mut md, "higgs.codec.out_dim", 2560);
        u(&mut md, "higgs.codec.sample_rate", 24_000);
        u(&mut md, "higgs.audio_token_id", (-100i32) as u32);
        u(&mut md, "higgs.ignore_index", (-100i32) as u32);
        md
    }

    #[test]
    fn reads_the_official_metadata_and_decodes_negative_sentinels() {
        let cfg = HiggsConfig::from_metadata(&metadata()).unwrap();
        let reference = HiggsConfig::default();
        // f32 metadata cannot represent 1e-6 exactly
        let HiggsConfig { rms_norm_eps, .. } = cfg.clone();
        let HiggsConfig { rms_norm_eps: e, .. } = reference.clone();
        assert!((rms_norm_eps - e).abs() < 1e-12);
        assert_eq!(HiggsConfig { rms_norm_eps: e, ..cfg }, reference);
        assert_eq!(cfg.fused_vocab(), 8208);
    }

    #[test]
    fn rejects_other_architectures_and_mismatched_dims() {
        let mut md = metadata();
        md.insert("general.architecture".into(), Value::String("llama".into()));
        assert!(HiggsConfig::from_metadata(&md).is_err());
        let mut md = metadata();
        md.insert("higgs.codec.out_dim".into(), Value::U32(2048));
        assert!(HiggsConfig::from_metadata(&md).is_err());
    }
}
