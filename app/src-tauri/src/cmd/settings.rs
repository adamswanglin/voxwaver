//! Settings, device probing, and model install status commands.

use serde::Serialize;
use std::path::PathBuf;
use tauri::{AppHandle, Manager, State};

use crate::i18n;
use crate::models::{self, ModelKind, ModelSpec, REGISTRY};
use crate::state::{AppCtx, AppState};
use crate::store::{self, Settings};

#[tauri::command]
pub fn get_settings(state: State<'_, AppState>) -> Settings {
    state.settings.read().unwrap().clone()
}

/// Persist new settings; drops the resident engine when the engine-config
/// fingerprint changed (it rebuilds lazily on the next generation).
/// Returns whether the resident weights were invalidated (will reload).
#[tauri::command]
pub fn set_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    settings: Settings,
) -> Result<bool, String> {
    let ctx = app.state::<AppCtx>();
    store::write_json(&ctx.dirs().settings_path(), &settings).map_err(|e| e.to_string())?;
    let needs_reload = {
        let mut guard = state.settings.write().unwrap();
        let changed = guard.engine_fields() != settings.engine_fields();
        *guard = settings.clone();
        changed
    };
    i18n::set_ui_lang(&settings.language);
    if needs_reload {
        // either engine kind may be affected: drop and rebuild on demand
        *state.engine.lock().unwrap() = None;
    }
    Ok(needs_reload)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceProbe {
    pub metal: bool,
    pub cuda: bool,
}

#[tauri::command]
pub fn probe_devices() -> DeviceProbe {
    DeviceProbe {
        metal: omnivoice::select_device("metal").is_ok(),
        cuda: omnivoice::select_device("cuda").is_ok(),
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ModelStatus {
    /// Model Spec id.
    pub model: String,
    pub display_name: String,
    pub kind: ModelKind,
    pub description: &'static str,
    pub size_hint: &'static str,
    pub installed: bool,
    pub path: Option<String>,
    pub missing_files: Vec<String>,
    /// A download into app-data is in progress.
    pub downloading: bool,
    /// True when this is the active engine.
    pub active: bool,
}

fn status_for(ctx: &AppCtx, state: &AppState, s: &ModelSpec) -> ModelStatus {
    let settings = state.settings.read().unwrap();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = settings.model_dir_of(s.id) {
        candidates.push(PathBuf::from(p));
    }
    let dl = ctx.dirs().model_download_dir(s.id);
    candidates.push(dl.clone());
    let downloading = state.downloading.load(std::sync::atomic::Ordering::Relaxed);
    let active = settings.model == s.id;
    for dir in candidates {
        let missing = models::check_model_dir(s, &dir).unwrap_or_default();
        if missing.is_empty() {
            return ModelStatus {
                model: s.id.into(),
                display_name: s.display_name.into(),
                kind: s.kind,
                description: s.description,
                size_hint: s.size_hint,
                installed: true,
                path: Some(dir.to_string_lossy().into_owned()),
                missing_files: Vec::new(),
                downloading,
                active,
            };
        }
    }
    let missing = models::check_model_dir(s, &dl).unwrap_or_default();
    ModelStatus {
        model: s.id.into(),
        display_name: s.display_name.into(),
        kind: s.kind,
        description: s.description,
        size_hint: s.size_hint,
        installed: false,
        path: None,
        missing_files: missing,
        downloading,
        active,
    }
}

/// Install status for one Model Spec (`None` or an unknown id = the active
/// model; kept for the pre-multi-model frontend call shape).
#[tauri::command]
pub fn get_model_status(
    app: AppHandle,
    state: State<'_, AppState>,
    model: Option<String>,
) -> ModelStatus {
    let ctx = app.state::<AppCtx>();
    let known = model.filter(|m| models::spec_by_id(m).is_some());
    let id = known.unwrap_or_else(|| state.settings.read().unwrap().model.clone());
    let spec = models::spec_by_id(&id).expect("settings.model is validated on load");
    status_for(&ctx, &state, spec)
}

/// Install status for every Model Spec in the registry.
#[tauri::command]
pub fn list_model_status(app: AppHandle, state: State<'_, AppState>) -> Vec<ModelStatus> {
    let ctx = app.state::<AppCtx>();
    REGISTRY.iter().map(|s| status_for(&ctx, &state, s)).collect()
}

/// Pick a local model folder via the native dialog; validates and saves it.
#[tauri::command]
pub async fn import_local_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model: String,
) -> Result<Option<String>, String> {
    let spec = models::spec_by_id(&model).ok_or_else(|| format!("unknown model {model:?}"))?;
    let picked = {
        let app = app.clone();
        tokio::task::spawn_blocking(move || {
            use tauri_plugin_dialog::DialogExt;
            app.dialog().file().blocking_pick_folder()
        })
        .await
        .map_err(|e| e.to_string())?
    };
    let Some(path) = picked else {
        return Ok(None);
    };
    let dir = path.into_path().map_err(|e| e.to_string())?;
    let missing = models::check_model_dir(spec, &dir).map_err(|e| e.to_string())?;
    if !missing.is_empty() {
        return Err(rust_i18n::t!("missingFiles", files = missing.join(", ")).to_string());
    }
    let path_str = dir.to_string_lossy().into_owned();
    state.settings.write().unwrap().model_dirs.insert(spec.id.to_string(), path_str.clone());
    // persist + invalidate engine if this is the active model
    let settings = state.settings.read().unwrap().clone();
    set_settings(app, state, settings)?;
    Ok(Some(path_str))
}

/// Remove the model copy from app data and drop the settings reference.
/// Imported folders are only de-referenced — their files are never touched.
#[tauri::command]
pub fn delete_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model: String,
) -> Result<(), String> {
    let ctx = app.state::<AppCtx>();
    let spec = models::spec_by_id(&model).ok_or_else(|| format!("unknown model {model:?}"))?;
    let dl = ctx.dirs().model_download_dir(spec.id);
    // Only the app-data download copy is physically removed.
    if dl.exists() {
        std::fs::remove_dir_all(&dl).map_err(|e| e.to_string())?;
    }
    // De-reference the model in any case (downloaded or imported).
    state.settings.write().unwrap().model_dirs.remove(&model);
    let settings = state.settings.read().unwrap().clone();
    set_settings(app, state, settings)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn tmp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("voxwaver-model-status-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Install status of the Higgs tiers: missing files listed, then
    /// installed once an imported folder (settings) or a download (app-data
    /// `models/<id>`) holds the GGUF + tokenizer; de-referencing never
    /// touches an imported folder.
    #[test]
    fn higgs_tiers_report_missing_files_then_installed_once_imported() {
        let root = tmp_root("higgs");
        let ctx = AppCtx { dirs: Arc::new(crate::state::Dirs::init(&root).unwrap()) };
        let state = AppState::new(Settings::default());
        let q4 = models::spec_by_id("higgs-tts3-q4_k").unwrap();
        let q6 = models::spec_by_id("higgs-tts3-q6_k").unwrap();

        let status = status_for(&ctx, &state, q6);
        assert_eq!(status.kind, ModelKind::HiggsTts3);
        assert!(!status.installed && !status.active);
        assert_eq!(status.missing_files, vec!["higgs-v3-tts-q6_k.gguf", "higgs_tts_v3_tokenizer.json"]);

        // a folder holding exactly the two required files is importable
        let import_dir = root.join("import-me");
        std::fs::create_dir_all(&import_dir).unwrap();
        for f in q6.required_files {
            std::fs::write(import_dir.join(f), b"x").unwrap();
        }
        assert!(models::check_model_dir(q6, &import_dir).unwrap().is_empty());
        // the shared tokenizer alone does not make the other tiers importable
        assert_eq!(models::check_model_dir(q4, &import_dir).unwrap(), vec!["higgs-v3-tts-q4_k.gguf"]);

        // what `import_local_model` persists
        state.settings.write().unwrap().model_dirs.insert(q6.id.into(), import_dir.to_string_lossy().into_owned());
        let status = status_for(&ctx, &state, q6);
        assert!(status.installed);
        assert_eq!(status.path.as_deref(), Some(import_dir.to_string_lossy().as_ref()));
        assert!(status.missing_files.is_empty());
        assert!(status.description.contains("仅限研究/非商用"));

        // a downloaded copy in app-data counts for its own tier only
        let dl = ctx.dirs().model_download_dir(q4.id);
        std::fs::create_dir_all(&dl).unwrap();
        for f in q4.required_files {
            std::fs::write(dl.join(f), b"x").unwrap();
        }
        let status = status_for(&ctx, &state, q4);
        assert!(status.installed);
        assert_eq!(status.path.as_deref(), Some(dl.to_string_lossy().as_ref()));
        assert!(!status_for(&ctx, &state, models::spec_by_id("higgs-tts3-q8_0").unwrap()).installed);

        // what `delete_model` does to an imported folder: de-reference only
        state.settings.write().unwrap().model_dirs.remove(q6.id);
        assert!(!status_for(&ctx, &state, q6).installed);
        assert!(import_dir.join("higgs-v3-tts-q6_k.gguf").is_file());

        let _ = std::fs::remove_dir_all(&root);
    }
}
