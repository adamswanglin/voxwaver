//! Higgs TTS 3 backend: drives the higgs-tts crate through the engine facade.
//! Voice cloning re-encodes the stored `ref.wav` with this Kind's audio
//! tokenizer; the reference codes are cached per Kind by the app.

use anyhow::{Context, Result};
use std::path::Path;
use tts_common::{wavio, CancelFlag, Progress, ProgressSink};

use super::params::{f64_param, i64_param, GenParamsMap};
use super::{waveform_rms, EncodedRef, EngineBackend, GenAudio, GenJob, RefMat};
use crate::models::ModelKind;
use higgs_tts::{EncodedReference, HiggsTokenizer, Reference, SampleParams, Weights};

pub struct HiggsBackend {
    weights: Weights,
    tokenizer: HiggsTokenizer,
}

impl HiggsBackend {
    /// `gguf` is the tier's weights file and `tokenizer` the shared
    /// `higgs_tts_v3_tokenizer.json`, both inside the model directory.
    pub fn load(gguf: &Path, tokenizer: &Path, device: &str, sink: &dyn ProgressSink) -> Result<Self> {
        let device = higgs_tts::device::select_device(device)?;
        let tokenizer = HiggsTokenizer::load(tokenizer)?;
        let weights = higgs_tts::weights::load(gguf, &device, sink)?;
        Ok(Self { weights, tokenizer })
    }
}

impl EngineBackend for HiggsBackend {
    fn kind(&self) -> ModelKind {
        ModelKind::HiggsTts3
    }

    /// `instruct` and `lang` have no Higgs equivalent.
    fn generate(
        &mut self,
        job: &GenJob,
        ref_mat: Option<&RefMat>,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<GenAudio> {
        let params = sample_params(&job.params, job.seed);
        let n = self.weights.config.n_codebooks;
        let reference = ref_mat.map(|r| reference_codes(n, r)).transpose()?;
        let prompt = higgs_tts::build_prompt(
            &self.tokenizer,
            &job.text,
            Reference {
                // a blank transcript (voice without any cache) is "none",
                // not an empty <|ref_text|> block
                transcript: ref_mat.and_then(|r| (!r.transcript.trim().is_empty()).then_some(r.transcript.as_str())),
                // placeholder rows for the Reference Audio slot: T_ref + N - 1
                audio_slots: reference.as_ref().map(|e| e.frames + n - 1),
            },
        )
        .context("tokenizing the text")?;
        let samples = self.weights.synthesize(&prompt, reference.as_ref().map(|e| e.reference()), &params, cancel, sink)?;
        Ok(GenAudio { samples, sample_rate: self.weights.config.sample_rate })
    }

    /// Encode a reference WAV (any common sample rate) into Reference Codes
    /// (codebook-major `[8][T]`, the cache layout shared with OmniVoice).
    fn encode_reference(&mut self, wav_path: &Path, sink: &dyn ProgressSink) -> Result<EncodedRef> {
        let (samples, sr) = wavio::read_wav_mono(wav_path)?;
        sink.progress(Progress::EncodingRef {
            seconds: samples.len() as f32 / sr as f32,
        });
        let rate = self.weights.config.sample_rate;
        let pcm = wavio::resample(&samples, sr, rate);
        let encoded = self.weights.encode_reference(&pcm)?;
        let codes = codebooks(&encoded, self.weights.config.n_codebooks);
        Ok(EncodedRef { codes, rms: waveform_rms(&pcm) })
    }

    fn sample_rate(&self) -> u32 {
        self.weights.config.sample_rate
    }
}

/// The crate's Reference Codes are frame-major `[T, N]`; the app caches
/// them codebook-major like OmniVoice's codes.
fn codebooks(encoded: &EncodedReference, n: usize) -> Vec<Vec<u32>> {
    let mut codes = vec![Vec::with_capacity(encoded.frames); n];
    for frame in encoded.codes.chunks_exact(n) {
        for (codebook, code) in frame.iter().enumerate() {
            codes[codebook].push(*code as u32);
        }
    }
    codes
}

/// Rebuild the frame-major Reference Codes from a cached `[N][T]` reference.
fn reference_codes(n: usize, r: &RefMat) -> Result<EncodedReference> {
    let frames = r.codes.first().map_or(0, Vec::len);
    anyhow::ensure!(
        r.codes.len() == n && frames > 0 && r.codes.iter().all(|c| c.len() == frames),
        "reference codes have shape [{}][{}] but this model needs {n} codebooks",
        r.codes.len(),
        r.codes.first().map_or(0, Vec::len)
    );
    let mut codes = Vec::with_capacity(frames * n);
    for f in 0..frames {
        for codebook in &r.codes {
            codes.push(codebook[f] as i32);
        }
    }
    Ok(EncodedReference { codes, frames })
}

/// Sampling starts from the official defaults and takes the request's
/// parameters on top.
pub(crate) fn sample_params(params: &GenParamsMap, seed: u64) -> SampleParams {
    let mut p = SampleParams { seed, ..Default::default() };
    if let Some(v) = f64_param(params, "temperature") {
        p.temperature = v.max(0.0);
    }
    if let Some(v) = i64_param(params, "topK") {
        p.top_k = v.max(1) as usize;
    }
    if let Some(v) = i64_param(params, "maxNewTokens") {
        p.max_new_tokens = v.max(1) as usize;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_parameters_start_from_the_official_defaults() {
        let d = SampleParams::default();
        assert_eq!((d.temperature, d.top_k, d.max_new_tokens), (0.8, 50, 1024));
        let empty = GenParamsMap::new();
        let p = sample_params(&empty, 7);
        assert_eq!((p.temperature, p.top_k, p.max_new_tokens, p.seed), (0.8, 50, 1024, 7));

        let m: GenParamsMap = serde_json::from_value(serde_json::json!({
            "temperature": null, "topK": null, "maxNewTokens": null
        }))
        .unwrap();
        assert_eq!(sample_params(&m, 1).max_new_tokens, 1024);
    }

    #[test]
    fn reference_codes_round_trip_between_frame_major_and_codebooks() {
        // frame-major [T=3, N=2] as the crate emits it
        let encoded = EncodedReference { codes: vec![10, 20, 11, 21, 12, 22], frames: 3 };
        let books = codebooks(&encoded, 2);
        assert_eq!(books, vec![vec![10, 11, 12], vec![20, 21, 22]]);
        let back = reference_codes(2, &RefMat { transcript: "t".into(), codes: books, rms: None }).unwrap();
        assert_eq!(back.frames, encoded.frames);
        assert_eq!(back.reference().codes, encoded.codes.as_slice());
        assert_eq!(back.codes, encoded.codes);
    }

    #[test]
    fn reference_codes_reject_a_foreign_layout() {
        let mk = |codes: Vec<Vec<u32>>| RefMat { transcript: String::new(), codes, rms: None };
        assert!(reference_codes(8, &mk(vec![vec![1; 5]; 8])).is_ok());
        // OmniVoice-shaped or ragged caches must not be fed to this model
        let err = reference_codes(8, &mk(vec![vec![1; 5]; 4])).err().unwrap().to_string();
        assert!(err.contains("needs 8 codebooks"), "{err}");
        assert!(reference_codes(8, &mk(vec![vec![1; 5], vec![1; 4]])).is_err());
        assert!(reference_codes(8, &mk(vec![])).is_err());
        assert!(reference_codes(8, &mk(vec![vec![]; 8])).is_err());
    }

    #[test]
    fn request_parameters_are_applied_and_clamped() {
        let m: GenParamsMap = serde_json::from_value(serde_json::json!({
            "temperature": 0.3, "topK": 0, "maxNewTokens": 300, "unknown": 1
        }))
        .unwrap();
        let p = sample_params(&m, 42);
        assert_eq!(p.temperature, 0.3);
        assert_eq!(p.top_k, 1);
        assert_eq!(p.max_new_tokens, 300);
        assert_eq!(p.seed, 42);
    }
}
