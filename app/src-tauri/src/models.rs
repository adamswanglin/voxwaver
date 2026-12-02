//! Model registry: the models the app can drive, their required files,
//! download sources, and directory validation. Keyed by model id — several
//! specs (e.g. quantized variants) may share one `ModelKind`.

use anyhow::Result;
use serde::Serialize;
use std::path::Path;

/// The engine families the app can drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ModelKind {
    /// k2-fsa OmniVoice via the omnivoice crate (Qwen3 unmasking + HiggsAudioV2, 24 kHz).
    OmniVoice,
    /// boson Higgs TTS v3 GGUF via the higgs-tts crate (Qwen3-4B + RVQ codec, 24 kHz).
    HiggsTts3,
}

impl ModelKind {
    pub const ALL: [ModelKind; 2] = [ModelKind::OmniVoice, ModelKind::HiggsTts3];
}

pub struct ModelSpec {
    pub kind: ModelKind,
    /// Stable id used in settings / history entries / the models directory.
    pub id: &'static str,
    pub display_name: &'static str,
    /// One-line description shown in the model list (license notes included).
    pub description: &'static str,
    /// Files that must exist for the directory to be loadable.
    pub required_files: &'static [&'static str],
    /// The weights file inside `required_files` the engine opens.
    pub weights_file: &'static str,
    /// Files fetched on download (may include subdirectories).
    pub download_files: &'static [&'static str],
    pub hf_repo: &'static str,
    pub hf_rev: &'static str,
    /// ModelScope mirror, when one exists.
    pub ms_repo: Option<&'static str>,
    pub size_hint: &'static str,
}

/// Tokenizer file shared by every Higgs TTS 3 tier.
pub const HIGGS_TOKENIZER: &str = "higgs_tts_v3_tokenizer.json";
#[cfg(test)]
const HIGGS_LICENSE: &str = "仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）";

pub const REGISTRY: [ModelSpec; 4] = [
    ModelSpec {
        kind: ModelKind::OmniVoice,
        id: "omnivoice",
        display_name: "OmniVoice",
        description: "Bidirectional iterative-unmasking TTS with zero-shot voice cloning.",
        required_files: &[
            "model.safetensors",
            "tokenizer.json",
            "audio_tokenizer/model.safetensors",
        ],
        weights_file: "model.safetensors",
        download_files: &[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "model.safetensors",
            "audio_tokenizer/config.json",
            "audio_tokenizer/model.safetensors",
            "audio_tokenizer/preprocessor_config.json",
        ],
        hf_repo: "k2-fsa/OmniVoice",
        hf_rev: "main",
        ms_repo: None,
        size_hint: "~3.3 GB",
    },
    ModelSpec {
        kind: ModelKind::HiggsTts3,
        id: "higgs-tts3-q4_k",
        display_name: "Higgs TTS 3 (Q4_K)",
        description: "Higgs TTS 3 (Q4_K) · 24 kHz · GGUF 2.8 GB · \
                      仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）",
        required_files: &["higgs-v3-tts-q4_k.gguf", HIGGS_TOKENIZER],
        weights_file: "higgs-v3-tts-q4_k.gguf",
        download_files: &[HIGGS_TOKENIZER, "higgs-v3-tts-q4_k.gguf"],
        hf_repo: "NeemaShioSe/HiggsTTS3.gguf",
        hf_rev: "main",
        ms_repo: None,
        size_hint: "2.8 GB",
    },
    ModelSpec {
        kind: ModelKind::HiggsTts3,
        id: "higgs-tts3-q6_k",
        display_name: "Higgs TTS 3 (Q6_K)",
        description: "Higgs TTS 3 (Q6_K) · 24 kHz · GGUF 4.0 GB · \
                      仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）",
        required_files: &["higgs-v3-tts-q6_k.gguf", HIGGS_TOKENIZER],
        weights_file: "higgs-v3-tts-q6_k.gguf",
        download_files: &[HIGGS_TOKENIZER, "higgs-v3-tts-q6_k.gguf"],
        hf_repo: "NeemaShioSe/HiggsTTS3.gguf",
        hf_rev: "main",
        ms_repo: None,
        size_hint: "4.0 GB",
    },
    ModelSpec {
        kind: ModelKind::HiggsTts3,
        id: "higgs-tts3-q8_0",
        display_name: "Higgs TTS 3 (Q8_0)",
        description: "Higgs TTS 3 (Q8_0) · 24 kHz · GGUF 5.1 GB · \
                      仅限研究/非商用（boson-higgs-tts3-research-and-non-commercial-license）",
        required_files: &["higgs-v3-tts-q8_0.gguf", HIGGS_TOKENIZER],
        weights_file: "higgs-v3-tts-q8_0.gguf",
        download_files: &[HIGGS_TOKENIZER, "higgs-v3-tts-q8_0.gguf"],
        hf_repo: "NeemaShioSe/HiggsTTS3.gguf",
        hf_rev: "main",
        ms_repo: None,
        size_hint: "5.1 GB",
    },
];

pub fn spec_by_id(id: &str) -> Option<&'static ModelSpec> {
    REGISTRY.iter().find(|s| s.id == id)
}

pub fn kind_from_id(id: &str) -> Option<ModelKind> {
    spec_by_id(id).map(|s| s.kind)
}

/// Validate that `dir` contains a loadable copy of `spec`; returns the
/// missing file names (empty when complete).
pub fn check_model_dir(spec: &ModelSpec, dir: &Path) -> Result<Vec<String>> {
    let mut missing = Vec::new();
    for f in spec.required_files {
        if !dir.join(f).is_file() {
            missing.push((*f).to_string());
        }
    }
    Ok(missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_every_required_file_is_downloaded() {
        for (i, s) in REGISTRY.iter().enumerate() {
            assert!(REGISTRY.iter().skip(i + 1).all(|o| o.id != s.id), "duplicate id {}", s.id);
            for f in s.required_files {
                assert!(s.download_files.contains(f), "{} requires {f} but never downloads it", s.id);
            }
            assert!(s.required_files.contains(&s.weights_file), "{} weights file is not required", s.id);
        }
    }

    #[test]
    fn higgs_tiers_share_the_repo_and_carry_the_license_note() {
        let tiers: Vec<&ModelSpec> = REGISTRY.iter().filter(|s| s.kind == ModelKind::HiggsTts3).collect();
        let ids: Vec<&str> = tiers.iter().map(|s| s.id).collect();
        assert_eq!(ids, ["higgs-tts3-q4_k", "higgs-tts3-q6_k", "higgs-tts3-q8_0"], "Q4_K is the default tier");
        for s in tiers {
            assert_eq!(s.hf_repo, "NeemaShioSe/HiggsTTS3.gguf");
            assert_eq!(s.hf_rev, "main");
            assert!(s.ms_repo.is_none());
            assert_eq!(s.required_files.len(), 2);
            assert!(s.required_files.contains(&"higgs_tts_v3_tokenizer.json"), "{}", s.id);
            assert!(s.description.contains(HIGGS_LICENSE), "{}", s.id);
            assert!(s.description.contains(s.size_hint), "{}", s.id);
            assert!(s.weights_file.ends_with(".gguf") && s.weights_file.starts_with("higgs-v3-tts-"), "{}", s.id);
        }
        assert_eq!(REGISTRY[1].size_hint, "2.8 GB");
        assert_eq!(REGISTRY[2].size_hint, "4.0 GB");
        assert_eq!(REGISTRY[3].size_hint, "5.1 GB");
    }
}
