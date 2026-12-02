//! Generation parameters are declared per Model Kind as a schema (id, type,
//! range, default, plus the UI hints: i18n keys, section, unit, widget)
//! instead of one typed struct shared by every engine. The `generate`
//! command receives a generic map and each engine reads the ids it knows;
//! the UI renders its controls from the schema alone.

use serde::Serialize;
use std::collections::BTreeMap;

use crate::models::ModelKind;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase", tag = "type")]
pub enum ParamKind {
    Float { min: f64, max: f64, step: f64, default: f64 },
    Int { min: i64, max: i64, step: i64, default: i64 },
    Bool { default: bool },
}

/// Alternative control for a numeric parameter; absent = slider.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ParamWidget {
    /// Free numeric input; empty = keep the engine default.
    Number,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ParamSpec {
    pub id: &'static str,
    /// i18n key of the control label.
    pub label: &'static str,
    /// i18n key of the one-line hint under the control.
    pub hint: &'static str,
    /// i18n key of the section header; consecutive parameters sharing one
    /// are rendered as a group.
    pub section: &'static str,
    /// Value suffix shown next to the number ("×", "s").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub widget: Option<ParamWidget>,
    #[serde(flatten)]
    pub kind: ParamKind,
}

/// One generation's parameter values keyed by schema id. Values stay raw JSON
/// so unknown ids and `null`s ("keep the engine default") pass through
/// harmlessly; readers use the typed accessors below.
pub type GenParamsMap = BTreeMap<String, serde_json::Value>;

pub fn f64_param(params: &GenParamsMap, id: &str) -> Option<f64> {
    params.get(id).and_then(|v| v.as_f64())
}

pub fn i64_param(params: &GenParamsMap, id: &str) -> Option<i64> {
    params.get(id).and_then(|v| v.as_i64())
}

pub fn bool_param(params: &GenParamsMap, id: &str) -> Option<bool> {
    params.get(id).and_then(|v| v.as_bool())
}

const fn float(id: &'static str, min: f64, max: f64, step: f64, default: f64) -> ParamSpec {
    ParamSpec {
        id,
        label: "",
        hint: "",
        section: "",
        unit: None,
        widget: None,
        kind: ParamKind::Float { min, max, step, default },
    }
}

const fn int(id: &'static str, min: i64, max: i64, step: i64, default: i64) -> ParamSpec {
    ParamSpec {
        id,
        label: "",
        hint: "",
        section: "",
        unit: None,
        widget: None,
        kind: ParamKind::Int { min, max, step, default },
    }
}

const fn boolean(id: &'static str, default: bool) -> ParamSpec {
    ParamSpec {
        id,
        label: "",
        hint: "",
        section: "",
        unit: None,
        widget: None,
        kind: ParamKind::Bool { default },
    }
}

impl ParamSpec {
    /// Attach the i18n keys of the label, hint and section header.
    const fn ui(mut self, label: &'static str, hint: &'static str, section: &'static str) -> Self {
        self.label = label;
        self.hint = hint;
        self.section = section;
        self
    }

    /// Render the value with a unit suffix ("×", "s").
    const fn unit(mut self, unit: &'static str) -> Self {
        self.unit = Some(unit);
        self
    }

    /// Render a slider-like float as a free numeric input instead (empty =
    /// keep the engine default).
    const fn number(mut self) -> Self {
        self.widget = Some(ParamWidget::Number);
        self
    }
}

/// The parameter schema of one Model Kind.
pub fn schema_for(kind: ModelKind) -> &'static [ParamSpec] {
    match kind {
        ModelKind::OmniVoice => &OMNIVOICE,
        ModelKind::HiggsTts3 => &HIGGS_TTS3,
    }
}

/// Mirrors the official `OmniVoiceGenerationConfig` fields the UI exposes,
/// in the order the advanced panel has always shown them.
static OMNIVOICE: [ParamSpec; 14] = [
    float("speed", 0.5, 2.0, 0.05, 1.0).ui("workspace.speed", "workspace.speedHint", "workspace.secSpeed").unit("×"),
    // 0 = auto (speed-based estimate); overrides `speed` when > 0.
    float("duration", 0.0, 300.0, 0.5, 0.0).number().ui("workspace.fixedDuration", "workspace.fixedDurationHint", "workspace.secSpeed"),
    int("numStep", 4, 64, 1, 32).ui("workspace.numStep", "workspace.numStepHint", "workspace.decoding"),
    float("guidanceScale", 0.0, 5.0, 0.1, 2.0).ui("workspace.guidance", "workspace.guidanceHint", "workspace.decoding"),
    float("tShift", 0.02, 0.5, 0.01, 0.1).ui("workspace.tShift", "workspace.tShiftHint", "workspace.decoding"),
    float("positionTemperature", 0.0, 10.0, 0.5, 5.0).ui("workspace.positionTemp", "workspace.positionTempHint", "workspace.sampling"),
    float("classTemperature", 0.0, 2.0, 0.05, 0.0).ui("workspace.classTemp", "workspace.classTempHint", "workspace.sampling"),
    float("layerPenaltyFactor", 0.0, 10.0, 0.5, 5.0).ui("workspace.layerPenalty", "workspace.layerPenaltyHint", "workspace.sampling"),
    boolean("denoise", true).ui("workspace.denoise", "workspace.denoiseHint", "workspace.outputProc"),
    boolean("postprocessOutput", true).ui("workspace.postprocess", "workspace.postprocessHint", "workspace.outputProc"),
    float("padDuration", 0.0, 0.5, 0.01, 0.1).ui("workspace.pad", "workspace.padHint", "workspace.outputProc").unit("s"),
    float("fadeDuration", 0.0, 0.5, 0.01, 0.1).ui("workspace.fade", "workspace.fadeHint", "workspace.outputProc").unit("s"),
    float("audioChunkDuration", 5.0, 30.0, 1.0, 15.0).ui("workspace.chunkDur", "workspace.chunkDurHint", "workspace.chunking").unit("s"),
    float("audioChunkThreshold", 10.0, 60.0, 5.0, 30.0).ui("workspace.chunkThresh", "workspace.chunkThreshHint", "workspace.chunking").unit("s"),
];

/// Mirrors the official `SampleParams` of the Higgs TTS v3 reference
/// implementation (temperature / top-k / max_new_tokens), whose defaults
/// are also the crate's `SampleParams::default()`.
static HIGGS_TTS3: [ParamSpec; 3] = [
    float("temperature", 0.0, 2.0, 0.05, 0.8).ui("workspace.temperature", "workspace.temperatureHint", "workspace.sampling"),
    int("topK", 1, 1024, 1, 50).ui("workspace.topK", "workspace.topKHint", "workspace.sampling"),
    int("maxNewTokens", 25, 4096, 25, 1024).ui("workspace.maxNewTokens", "workspace.maxNewTokensHint", "workspace.length"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_ids_are_unique_and_defaults_in_range() {
        for kind in ModelKind::ALL {
            let schema = schema_for(kind);
            for (i, p) in schema.iter().enumerate() {
                assert!(schema.iter().skip(i + 1).all(|o| o.id != p.id), "duplicate {}", p.id);
                match p.kind {
                    ParamKind::Float { min, max, default, .. } => assert!((min..=max).contains(&default), "{}", p.id),
                    ParamKind::Int { min, max, default, .. } => assert!((min..=max).contains(&default), "{}", p.id),
                    ParamKind::Bool { .. } => {}
                }
            }
        }
    }

    #[test]
    fn schema_serializes_in_the_shape_the_ui_expects() {
        let v = serde_json::to_value(schema_for(ModelKind::OmniVoice)).unwrap();
        assert_eq!(
            v[0],
            serde_json::json!({
                "id": "speed", "label": "workspace.speed", "hint": "workspace.speedHint",
                "section": "workspace.secSpeed", "unit": "×",
                "type": "float", "min": 0.5, "max": 2.0, "step": 0.05, "default": 1.0,
            })
        );
        assert_eq!(
            v[1],
            serde_json::json!({
                "id": "duration", "label": "workspace.fixedDuration", "hint": "workspace.fixedDurationHint",
                "section": "workspace.secSpeed", "widget": "number",
                "type": "float", "min": 0.0, "max": 300.0, "step": 0.5, "default": 0.0,
            })
        );
        assert_eq!(
            v[8],
            serde_json::json!({ "id": "denoise", "label": "workspace.denoise", "hint": "workspace.denoiseHint", "section": "workspace.outputProc", "type": "bool", "default": true })
        );
        let ids: Vec<&str> = v.as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect();
        assert_eq!(
            ids,
            [
                "speed", "duration", "numStep", "guidanceScale", "tShift", "positionTemperature",
                "classTemperature", "layerPenaltyFactor", "denoise", "postprocessOutput", "padDuration",
                "fadeDuration", "audioChunkDuration", "audioChunkThreshold",
            ]
        );
    }

    #[test]
    fn sections_are_contiguous_so_the_ui_can_group_by_run() {
        for kind in ModelKind::ALL {
            let schema = schema_for(kind);
            let mut seen: Vec<&str> = Vec::new();
            let mut current: Option<&str> = None;
            for p in schema {
                assert!(!p.label.is_empty() && !p.hint.is_empty() && !p.section.is_empty(), "{}", p.id);
                if current != Some(p.section) {
                    assert!(!seen.contains(&p.section), "section {} is split", p.section);
                    seen.push(p.section);
                    current = Some(p.section);
                }
            }
        }
    }

    #[test]
    fn higgs_schema_matches_the_official_sampling_defaults() {
        let v = serde_json::to_value(schema_for(ModelKind::HiggsTts3)).unwrap();
        assert_eq!(
            v,
            serde_json::json!([
                { "id": "temperature", "type": "float", "min": 0.0, "max": 2.0, "step": 0.05, "default": 0.8,
                  "label": "workspace.temperature", "hint": "workspace.temperatureHint", "section": "workspace.sampling" },
                { "id": "topK", "type": "int", "min": 1, "max": 1024, "step": 1, "default": 50,
                  "label": "workspace.topK", "hint": "workspace.topKHint", "section": "workspace.sampling" },
                { "id": "maxNewTokens", "type": "int", "min": 25, "max": 4096, "step": 25, "default": 1024,
                  "label": "workspace.maxNewTokens", "hint": "workspace.maxNewTokensHint", "section": "workspace.length" },
            ])
        );
        let d = higgs_tts::SampleParams::default();
        assert_eq!(d.temperature, 0.8);
        assert_eq!(d.top_k, 50);
        assert_eq!(d.max_new_tokens, 1024);
    }

    #[test]
    fn accessors_ignore_null_unknown_and_wrong_type() {
        let m: GenParamsMap = serde_json::from_value(serde_json::json!({
            "speed": 1.5, "numStep": null, "denoise": "yes", "other": 7
        }))
        .unwrap();
        assert_eq!(f64_param(&m, "speed"), Some(1.5));
        assert_eq!(f64_param(&m, "numStep"), None);
        assert_eq!(i64_param(&m, "other"), Some(7));
        assert_eq!(bool_param(&m, "denoise"), None);
        assert_eq!(f64_param(&m, "missing"), None);
    }
}
