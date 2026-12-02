//! App-level engine facade: every Model Kind is driven through one trait, so
//! the rest of the app never touches a concrete engine type.

pub mod higgs;
pub mod omni;
pub mod params;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use tts_common::{CancelFlag, ProgressSink};

pub use params::{schema_for, GenParamsMap, ParamKind, ParamSpec};

use crate::models::{self, ModelKind, HIGGS_TOKENIZER};
use crate::store::{EngineFingerprint, Settings};

/// One voice-cloning reference: transcript + `[8][T]` audio codes + the
/// reference waveform's RMS (for output volume matching). The codes are the
/// active engine's own encoding of the clip.
pub struct RefMat {
    pub transcript: String,
    pub codes: Vec<Vec<u32>>,
    pub rms: Option<f64>,
}

/// A generation request.
pub struct GenJob {
    pub text: String,
    pub instruct: Option<String>,
    /// Language tag for OmniVoice (e.g. "zh", "en"); None = auto (the
    /// engine emits its trained "None" sentinel).
    pub lang: Option<String>,
    pub seed: u64,
    /// Generation parameters keyed by the engine's schema ids; absent or
    /// null entries keep the engine defaults.
    pub params: GenParamsMap,
}

pub struct GenAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// A reference clip encoded by the engine that will consume it.
pub struct EncodedRef {
    pub codes: Vec<Vec<u32>>,
    pub rms: f64,
}

/// What every engine offers the app. The parameter schema of each kind lives
/// in `params::schema_for` and is static data, so it is not part of the trait.
pub trait EngineBackend: Send {
    fn kind(&self) -> ModelKind;
    /// The full pipeline. Synchronous and blocking.
    fn generate(
        &mut self,
        job: &GenJob,
        ref_mat: Option<&RefMat>,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<GenAudio>;
    /// Encode a reference WAV (any common sample rate) into this engine's
    /// audio codes; `sink` gets an `EncodingRef` progress event.
    fn encode_reference(&mut self, wav_path: &Path, sink: &dyn ProgressSink) -> Result<EncodedRef>;
    /// Output sample rate; reference caches (`ref.wav`) are stored at it too.
    fn sample_rate(&self) -> u32;
}

/// Sample rate of a kind without loading it (reference caches and recorded
/// samples are written at it before any engine exists).
pub fn sample_rate_of(kind: ModelKind) -> u32 {
    match kind {
        ModelKind::OmniVoice => omnivoice::config::SAMPLE_RATE,
        ModelKind::HiggsTts3 => higgs_tts::config::SAMPLE_RATE,
    }
}

pub fn waveform_rms(samples: &[f32]) -> f64 {
    let n = samples.len().max(1);
    (samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / n as f64).sqrt()
}

/// Resident engine plus the settings it was built with, so the app knows
/// when a rebuild is required.
pub struct Engine {
    pub backend: Box<dyn EngineBackend>,
    pub fingerprint: EngineFingerprint,
}

impl Engine {
    /// Load the engine for the active model in `settings`. Loads everything
    /// eagerly — run on a blocking thread with a progress sink.
    pub fn build(settings: &Settings, sink: &dyn ProgressSink) -> Result<Self> {
        let spec = models::spec_by_id(&settings.model).context("unknown model")?;
        let dir = settings
            .model_dir_of(spec.id)
            .map(PathBuf::from)
            .with_context(|| format!("no {} model directory configured", spec.display_name))?;
        let missing = models::check_model_dir(spec, &dir)?;
        anyhow::ensure!(
            missing.is_empty(),
            "{} model directory missing files: {}",
            spec.display_name,
            missing.join(", ")
        );
        let backend: Box<dyn EngineBackend> = match spec.kind {
            ModelKind::OmniVoice => Box::new(omni::OmniVoiceBackend::load(&dir, &settings.device, sink)?),
            ModelKind::HiggsTts3 => Box::new(higgs::HiggsBackend::load(
                &dir.join(spec.weights_file),
                &dir.join(HIGGS_TOKENIZER),
                &settings.device,
                sink,
            )?),
        };
        Ok(Engine { backend, fingerprint: settings.engine_fields() })
    }

    pub fn kind(&self) -> ModelKind {
        self.backend.kind()
    }

    pub fn generate(
        &mut self,
        job: &GenJob,
        ref_mat: Option<&RefMat>,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<GenAudio> {
        self.backend.generate(job, ref_mat, cancel, sink)
    }

    pub fn encode_reference(&mut self, wav_path: &Path, sink: &dyn ProgressSink) -> Result<EncodedRef> {
        self.backend.encode_reference(wav_path, sink)
    }

    pub fn sample_rate(&self) -> u32 {
        self.backend.sample_rate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tts_common::Progress;

    /// Records every progress event of a load.
    #[derive(Default)]
    struct RecSink(std::sync::Mutex<Vec<Progress>>);

    impl ProgressSink for RecSink {
        fn progress(&self, p: Progress) {
            self.0.lock().unwrap().push(p);
        }
        fn log(&self, msg: &str) {
            eprintln!("[load] {msg}");
        }
    }

    /// The real Q4_K GGUF on Metal, through the same path `warmup_engine`
    /// takes: the header is parsed, the tokenizer loads, and the load reports
    /// the backbone and codec phases.
    #[test]
    #[ignore = "needs the Higgs TTS 3 Q4_K model: HIGGS_TTS3_Q4_K_DIR=<dir with the gguf + tokenizer>"]
    fn higgs_q4_k_builds_on_metal_with_progress_events() {
        let dir = std::env::var("HIGGS_TTS3_Q4_K_DIR").expect("set HIGGS_TTS3_Q4_K_DIR");
        let settings = Settings {
            model: "higgs-tts3-q4_k".into(),
            model_dirs: std::collections::BTreeMap::from([("higgs-tts3-q4_k".into(), dir)]),
            device: "metal".into(),
            ..Settings::default()
        };
        let sink = RecSink::default();
        let t0 = std::time::Instant::now();
        let engine = Engine::build(&settings, &sink).unwrap();
        eprintln!("built in {:.1?}", t0.elapsed());
        assert_eq!(engine.kind(), ModelKind::HiggsTts3);
        assert_eq!(engine.fingerprint, settings.engine_fields());
        assert_eq!(engine.sample_rate(), sample_rate_of(ModelKind::HiggsTts3));
        assert_eq!(engine.sample_rate(), 24000);
        let events = sink.0.lock().unwrap();
        let lm = events.iter().position(|p| matches!(p, Progress::LoadingLm)).expect("no loading_lm event");
        let codec = events.iter().position(|p| matches!(p, Progress::LoadingCodec)).expect("no loading_codec event");
        assert!(lm < codec, "codec must be loaded after the backbone");
    }
}
