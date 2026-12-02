//! OmniVoice backend: maps the generic generation parameters onto the
//! omnivoice crate's own option types.

use anyhow::Result;
use std::path::Path;
use tts_common::{CancelFlag, Progress, ProgressSink};

use super::params::{bool_param, f64_param, i64_param, GenParamsMap};
use super::{EncodedRef, EngineBackend, GenAudio, GenJob, RefMat};
use crate::models::ModelKind;

pub struct OmniVoiceBackend {
    engine: omnivoice::engine::Engine,
}

impl OmniVoiceBackend {
    pub fn load(dir: &Path, device: &str, sink: &dyn ProgressSink) -> Result<Self> {
        let device = omnivoice::select_device(device)?;
        let engine = omnivoice::engine::Engine::load_on_with(dir, &device, sink)?;
        Ok(Self { engine })
    }
}

impl EngineBackend for OmniVoiceBackend {
    fn kind(&self) -> ModelKind {
        ModelKind::OmniVoice
    }

    /// The full pipeline. Synchronous and blocking.
    fn generate(
        &mut self,
        job: &GenJob,
        ref_mat: Option<&RefMat>,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<GenAudio> {
        let params = gen_params(&job.params);
        let opts = speak_options(&job.params, ref_mat.and_then(|r| r.rms));
        let (ref_codes, ref_text) = match ref_mat {
            Some(r) => (Some(r.codes.as_slice()), Some(r.transcript.as_str())),
            None => (None, None),
        };
        let wave = self.engine.tts_with(
            &job.text,
            job.lang.as_deref(),
            job.instruct.as_deref(),
            Some(job.seed),
            &params,
            ref_codes,
            ref_text,
            &opts,
            cancel,
            sink,
        )?;
        Ok(GenAudio { samples: wave, sample_rate: omnivoice::config::SAMPLE_RATE })
    }

    /// Encode a reference WAV (any common sample rate) into audio codes,
    /// together with the waveform's RMS for volume matching.
    /// `sink` gets an `EncodingRef` progress event.
    fn encode_reference(&mut self, wav_path: &Path, sink: &dyn ProgressSink) -> Result<EncodedRef> {
        let (samples, sr) = omnivoice::wavio::read_wav(wav_path)?;
        sink.progress(Progress::EncodingRef {
            seconds: samples.len() as f32 / sr as f32,
        });
        let rms = omnivoice::engine::ref_rms(&samples, sr);
        let codes = self.engine.encode_ref(&samples, sr)?;
        Ok(EncodedRef { codes, rms })
    }

    fn sample_rate(&self) -> u32 {
        omnivoice::config::SAMPLE_RATE
    }
}

/// Unmasking hyper-parameters start from the engine defaults (greedy decode)
/// and take the request's parameters on top.
pub(crate) fn gen_params(params: &GenParamsMap) -> omnivoice::generator::GenParams {
    let mut p = omnivoice::generator::GenParams::default();
    if let Some(v) = i64_param(params, "numStep") {
        // `get_time_steps` divides by num_step - 1; keep >= 2.
        p.num_step = v.max(2) as usize;
    }
    if let Some(v) = f64_param(params, "guidanceScale") {
        p.guidance_scale = v.max(0.0);
    }
    if let Some(v) = f64_param(params, "tShift") {
        // t_shift = 0 hits 0/0 at s = 1 in the shifted schedule; keep
        // a small positive epsilon.
        p.t_shift = v.clamp(1e-3, 1.0);
    }
    if let Some(v) = f64_param(params, "positionTemperature") {
        p.position_temperature = v.max(0.0);
    }
    if let Some(v) = f64_param(params, "classTemperature") {
        p.class_temperature = v.max(0.0);
    }
    if let Some(v) = f64_param(params, "layerPenaltyFactor") {
        p.layer_penalty_factor = v.max(0.0);
    }
    p
}

pub(crate) fn speak_options(
    params: &GenParamsMap,
    ref_rms: Option<f64>,
) -> omnivoice::engine::SpeakOptions {
    let mut opts = omnivoice::engine::SpeakOptions {
        ref_rms,
        ..Default::default()
    };
    if let Some(s) = f64_param(params, "speed") {
        opts.speed = s.max(0.1);
    }
    if let Some(d) = f64_param(params, "duration") {
        opts.duration = Some(d.max(0.0));
    }
    if let Some(d) = bool_param(params, "denoise") {
        opts.denoise = d;
    }
    if let Some(v) = bool_param(params, "postprocessOutput") {
        opts.postprocess_output = v;
    }
    if let Some(v) = f64_param(params, "padDuration") {
        opts.pad_duration = v.max(0.0);
    }
    if let Some(v) = f64_param(params, "fadeDuration") {
        opts.fade_duration = v.max(0.0);
    }
    if let Some(v) = f64_param(params, "audioChunkDuration") {
        opts.audio_chunk_duration = v.max(0.0);
    }
    if let Some(v) = f64_param(params, "audioChunkThreshold") {
        opts.audio_chunk_threshold = v.max(0.0);
    }
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(v: serde_json::Value) -> GenParamsMap {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn empty_or_null_parameters_keep_engine_defaults() {
        let d = omnivoice::generator::GenParams::default();
        for m in [GenParamsMap::new(), map(serde_json::json!({ "numStep": null, "tShift": null, "speed": null }))] {
            let p = gen_params(&m);
            assert_eq!(p.num_step, d.num_step);
            assert_eq!(p.guidance_scale, d.guidance_scale);
            assert_eq!(p.t_shift, d.t_shift);
            assert_eq!(p.position_temperature, d.position_temperature);
            assert_eq!(p.class_temperature, d.class_temperature);
            assert_eq!(p.layer_penalty_factor, d.layer_penalty_factor);
            let o = speak_options(&m, None);
            assert_eq!(o.speed, 1.0);
            assert!(o.duration.is_none());
            assert!(o.denoise);
            assert!(o.postprocess_output);
        }
    }

    #[test]
    fn parameters_are_applied_with_the_same_clamps_as_before() {
        let p = gen_params(&map(serde_json::json!({
            "numStep": 1, "guidanceScale": 3.5, "tShift": 0.0, "positionTemperature": 7.0,
            "classTemperature": 0.2, "layerPenaltyFactor": -1.0, "unknown": 1
        })));
        assert_eq!(p.num_step, 2);
        assert_eq!(p.guidance_scale, 3.5);
        assert!((p.t_shift - 1e-3).abs() < 1e-12);
        assert_eq!(p.position_temperature, 7.0);
        assert_eq!(p.class_temperature, 0.2);
        assert_eq!(p.layer_penalty_factor, 0.0);

        let p = gen_params(&map(serde_json::json!({ "numStep": 64, "tShift": 2.0 })));
        assert_eq!(p.num_step, 64);
        assert_eq!(p.t_shift, 1.0);

        let o = speak_options(
            &map(serde_json::json!({
                "speed": 0.0, "duration": 12.5, "denoise": false, "postprocessOutput": false,
                "padDuration": -1.0, "fadeDuration": 0.25, "audioChunkDuration": 0.0,
                "audioChunkThreshold": 45.0
            })),
            Some(0.05),
        );
        assert_eq!(o.speed, 0.1);
        assert_eq!(o.duration, Some(12.5));
        assert!(!o.denoise);
        assert!(!o.postprocess_output);
        assert_eq!(o.pad_duration, 0.0);
        assert_eq!(o.fade_duration, 0.25);
        assert_eq!(o.audio_chunk_duration, 0.0);
        assert_eq!(o.audio_chunk_threshold, 45.0);
        assert_eq!(o.ref_rms, Some(0.05));
    }
}
