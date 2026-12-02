//! Speech generation: engine lifecycle, progress events, cancellation.

use anyhow::Context as _;
use serde::Serialize;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, State};
use tts_common::{Progress, ProgressSink, wavio};

use crate::engine::{schema_for, Engine, GenJob, GenParamsMap, ParamSpec, RefMat};
use crate::models::ModelKind;
use crate::state::{AppCtx, AppState};
use crate::store::{self, GenParams, HistoryEntry};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub ready: bool,
    pub model: String,
    pub kind: ModelKind,
    /// Parameter schema of the active Model Kind (control ids, ranges,
    /// defaults); the UI renders its advanced panel from it.
    pub params: &'static [ParamSpec],
    pub model_dir: Option<String>,
    pub device: String,
}

#[tauri::command]
pub fn get_engine_status(state: State<'_, AppState>) -> EngineStatus {
    let settings = state.settings.read().unwrap();
    // sync command = main thread: never wait for the engine mutex, which the
    // generate loop holds for the whole synthesis — busy means loaded.
    let ready = match state.engine.try_lock() {
        Ok(eng) => eng.is_some(),
        Err(std::sync::TryLockError::WouldBlock) => true,
        Err(std::sync::TryLockError::Poisoned(_)) => false,
    };
    let kind = settings.kind();
    EngineStatus {
        ready,
        model: settings.model.clone(),
        kind,
        params: schema_for(kind),
        model_dir: settings.model_dir_of(&settings.model),
        device: settings.device.clone(),
    }
}

/// Load (or rebuild) the engine to match current settings. Cheap when the
/// engine already exists with the same config. When the model or its config
/// changed, the old engine is dropped first — the engine is GB-scale, so the
/// replacement must never coexist with the old one.
pub(crate) fn ensure_engine(state: &AppState, sink: &dyn ProgressSink) -> anyhow::Result<()> {
    let settings = state.settings.read().unwrap().clone();
    let mut eng = state.engine.lock().unwrap();
    // Eager-loaded; reuse only when built from the same model + device.
    if let Some(e) = eng.as_ref() {
        if e.fingerprint == settings.engine_fields() {
            return Ok(());
        }
    }
    // Drop the old engine (releasing its weights) before building the new one.
    *eng = None;
    *eng = Some(Engine::build(&settings, sink)?);
    Ok(())
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerateReq {
    pub text: String,
    pub voice_id: Option<String>,
    /// OmniVoice style instruction (e.g. "用愉快的语气").
    #[serde(default)]
    pub instruct: Option<String>,
    pub seed: u64,
    /// Generation parameters keyed by the active engine's schema ids (speed /
    /// duration / denoise / decoding / post-processing / chunking for
    /// OmniVoice); absent or null fields keep the engine defaults.
    #[serde(default, alias = "overrides")]
    pub params: GenParamsMap,
}

/// Forwarder channel payload: engine progress or a log line.
pub(crate) enum Fwd {
    Progress(Progress),
    Log(String),
}

pub(crate) struct ChannelSink {
    pub(crate) tx: mpsc::Sender<Fwd>,
}

impl ProgressSink for ChannelSink {
    fn progress(&self, p: Progress) {
        let _ = self.tx.send(Fwd::Progress(p));
    }
    fn log(&self, msg: &str) {
        let _ = self.tx.send(Fwd::Log(msg.to_string()));
    }
}

#[tauri::command]
pub async fn generate(
    app: AppHandle,
    state: State<'_, AppState>,
    req: GenerateReq,
) -> Result<HistoryEntry, String> {
    if state
        .generating
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err(rust_i18n::t!("genBusy").into());
    }
    let result = run_generate(&app, req).await;
    state.generating.store(false, Ordering::SeqCst);
    result
}

async fn run_generate(app: &AppHandle, req: GenerateReq) -> Result<HistoryEntry, String> {
    if req.text.trim().is_empty() {
        return Err(rust_i18n::t!("emptyText").into());
    }
    let state: State<'_, AppState> = app.state();
    let cancel = state.gen_cancel.clone();
    cancel.clear();

    // progress forwarder: mpsc -> throttled window emit
    let (tx, rx) = mpsc::channel::<Fwd>();
    let app_fwd = app.clone();
    let fwd = std::thread::spawn(move || forward_events(app_fwd, rx));

    let voice_id = req.voice_id.clone();
    let text = req.text.clone();
    let params = GenParams {
        // Sampling uses the engine defaults (class_temperature = 0, greedy);
        // the s1-era slots are kept in the persisted history schema for old
        // entries.
        temperature: 0.0,
        top_p: 0.0,
        repetition_penalty: 0.0,
        seed: req.seed,
    };
    let app_gen = app.clone();
    let app_blk = app.clone();
    let inner = tokio::task::spawn_blocking(move || -> anyhow::Result<HistoryEntry> {
        let state: State<'_, AppState> = app_blk.state();
        let ctx = app_blk.state::<AppCtx>();
        let sink = ChannelSink { tx: tx.clone() };
        ensure_engine(&state, &sink)?;
        let settings = state.settings.read().unwrap().clone();
        let ref_mat = voice_id
            .as_deref()
            .filter(|id| !id.is_empty() && *id != "default")
            .map(|id| load_or_encode_ref(&ctx, &state, id, &sink))
            .transpose()?;
        let job = GenJob {
            text: text.clone(),
            instruct: req.instruct.clone().filter(|s| !s.trim().is_empty()),
            params: req.params,
            // '' = auto: don't pass a lang tag, let the model follow the text
            lang: (!settings.output_language.is_empty())
                .then(|| settings.output_language.clone()),
            seed: params.seed,
        };
        let out = {
            let mut eng = state.engine.lock().unwrap();
            let eng = eng.as_mut().expect("engine ensured above");
            eng.generate(&job, ref_mat.as_ref(), &cancel, &sink)?
        };
        // ---- persist audio + history entry ----
        sink.progress(Progress::WritingWav);
        let id = uuid::Uuid::new_v4().to_string();
        let wav_path = ctx.dirs().audio_path(&id);
        wavio::write_wav(&wav_path, &out.samples, out.sample_rate, true)?;
        let duration_sec = out.samples.len() as f64 / out.sample_rate as f64;
        let entry = HistoryEntry {
            id: id.clone(),
            text: job.text.clone(),
            voice_id: voice_id.clone(),
            voice_name: voice_name(&ctx, voice_id.as_deref()),
            model: settings.model.clone(),
            duration_sec,
            file_size: std::fs::metadata(&wav_path).map(|m| m.len()).unwrap_or(0),
            wav_rel: format!("audio/{id}.wav"),
            created_at: now_ms(),
            params,
            gen_params: job.params.clone(),
            wav_abs: wav_path.to_string_lossy().into_owned(),
        };
        store::write_json(&ctx.dirs().history_path(&id), &entry)?;
        Ok(entry)
    })
    .await
    .map_err(|e| format!("generation task panicked: {e}"))?;

    // the closure's drop of `tx` closed the channel; drain remaining events
    let _ = fwd.join();

    match inner {
        Ok(entry) => {
            let _ = app_gen.emit("gen://done", &entry);
            Ok(entry)
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let cancelled = msg.contains("cancelled");
            let _ = app_gen.emit(
                "gen://error",
                serde_json::json!({ "message": msg, "cancelled": cancelled }),
            );
            Err(msg)
        }
    }
}

/// Drain the mpsc channel and emit `gen://progress` events. Chatty
/// `generating`/`unmasking`/log events are coalesced to ~4 Hz: while inside
/// the window only the newest one is kept and emitted when it expires, so the
/// UI always sees the latest iteration step instead of dropped updates.
fn forward_events(app: AppHandle, rx: mpsc::Receiver<Fwd>) {
    const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
    fn chatty(f: &Fwd) -> bool {
        matches!(f, Fwd::Log(_) | Fwd::Progress(Progress::Generating { .. }) | Fwd::Progress(Progress::Unmasking { .. }))
    }
    let mut last_emit = std::time::Instant::now() - std::time::Duration::from_secs(1);
    while let Ok(mut fwd) = rx.recv() {
        if chatty(&fwd) {
            while last_emit.elapsed() < WINDOW {
                match rx.recv_timeout(WINDOW - last_emit.elapsed()) {
                    // a newer chatty event replaces the coalesced one
                    Ok(f) if chatty(&f) => fwd = f,
                    // non-chatty events pass straight through
                    Ok(f) => {
                        emit_fwd(&app, f, &mut last_emit);
                    }
                    // window expired (or sender gone) — flush the coalesced event
                    Err(_) => break,
                }
            }
        }
        emit_fwd(&app, fwd, &mut last_emit);
    }
}

fn emit_fwd(app: &AppHandle, fwd: Fwd, last_emit: &mut std::time::Instant) {
    *last_emit = std::time::Instant::now();
    match fwd {
        Fwd::Progress(p) => {
            let _ = app.emit("gen://progress", &p);
        }
        Fwd::Log(m) => {
            let _ = app.emit("gen://log", m);
        }
    }
}

#[tauri::command]
pub fn cancel_generate(state: State<'_, AppState>) {
    state.gen_cancel.cancel();
}

/// Preload the engine so the first generation doesn't pay the load cost.
#[tauri::command]
pub async fn warmup_engine(app: AppHandle) -> Result<(), String> {
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let state: State<'_, AppState> = app.state();
        let sink = tts_common::NullSink;
        ensure_engine(&state, &sink)?;
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| format!("{e:#}"))
}

// ---- voice helpers (shared with voices.rs) ----

/// Persisted next to `ref.wav` as `<voice_dir>/ref.<kind>.json`.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct RefFile {
    pub transcript: String,
    pub codes: Vec<Vec<u32>>,
    /// Reference waveform RMS for output volume matching (absent in caches
    /// written before it was tracked).
    #[serde(default)]
    pub rms: Option<f64>,
}

/// Cache file name for the encoded reference codes of one Model Kind.
pub(crate) fn ref_cache_file_for(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::OmniVoice => "ref.omni.json",
        ModelKind::HiggsTts3 => "ref.higgs.json",
    }
}

/// Every file a voice may carry a transcript in: the per-Kind code caches
/// plus the legacy (pre-OmniVoice) `ref.json`.
fn all_ref_cache_files() -> Vec<&'static str> {
    ModelKind::ALL
        .iter()
        .map(|k| ref_cache_file_for(*k))
        .chain(["ref.json"])
        .collect()
}

/// The transcript lives inside each Kind's code cache and every cache of a
/// voice carries the same text, so the first readable file wins.
pub(crate) fn read_transcript(dir: &std::path::Path) -> Option<String> {
    all_ref_cache_files()
        .into_iter()
        .find_map(|f| store::read_json::<RefFile>(&dir.join(f)).ok())
        .map(|rf| rf.transcript)
}

/// Best-effort RMS recovery for caches written before `rms` was tracked:
/// recomputed from the stored `ref.wav` (already at the engine's rate)
/// without loading the engine.
fn cached_ref_rms(dir: &std::path::Path) -> Option<f64> {
    let (samples, _) = wavio::read_wav_mono(&dir.join("ref.wav")).ok()?;
    Some(crate::engine::waveform_rms(&samples))
}

/// Load a voice's reference as encoded by the active Model Kind. When that
/// Kind has no cache yet, the stored `ref.wav` is encoded through the
/// resident engine (the transcript is reused from a sibling cache) and the
/// cache is persisted for next time.
pub(crate) fn load_or_encode_ref(
    ctx: &AppCtx,
    state: &AppState,
    voice_id: &str,
    sink: &dyn ProgressSink,
) -> anyhow::Result<RefMat> {
    let dir = ctx.dirs().voice_dir(voice_id);
    let kind = state.settings.read().unwrap().kind();
    let cache = dir.join(ref_cache_file_for(kind));
    if let Ok(rf) = store::read_json::<RefFile>(&cache) {
        return Ok(RefMat {
            rms: rf.rms.or_else(|| cached_ref_rms(&dir)),
            transcript: rf.transcript,
            codes: rf.codes,
        });
    }
    let transcript = read_transcript(&dir).unwrap_or_default();
    let wav = dir.join("ref.wav");
    anyhow::ensure!(wav.is_file(), "voice {voice_id} has no reference sample");
    let encoded = {
        let mut eng = state.engine.lock().unwrap();
        let eng = eng.as_mut().context("engine not loaded")?;
        eng.encode_reference(&wav, sink)?
    };
    let mat = RefMat {
        transcript,
        rms: Some(encoded.rms),
        codes: encoded.codes.clone(),
    };
    let _ = store::write_json(
        &cache,
        &RefFile {
            transcript: mat.transcript.clone(),
            codes: encoded.codes,
            rms: Some(encoded.rms),
        },
    );
    Ok(mat)
}

pub(crate) fn voice_name(ctx: &AppCtx, id: Option<&str>) -> String {
    match id {
        Some(id) if !id.is_empty() && id != "default" => {
            store::load_voices(&ctx.dirs().voices_index())
                .into_iter()
                .find(|v| v.id == id)
                .map(|v| v.name)
                .unwrap_or_else(|| "未知声音".into())
        }
        // no reference voice: empty name (displayed as a dash by the UI)
        _ => String::new(),
    }
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn tmp_root(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("voxwaver-ref-cache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_ref(dir: &std::path::Path, name: &str, rf: &RefFile) {
        std::fs::create_dir_all(dir).unwrap();
        store::write_json(&dir.join(name), rf).unwrap();
    }

    /// Each Kind is served from its own cache (no engine involved), and the
    /// transcript is readable from either.
    #[test]
    fn reference_caches_are_per_kind() {
        let root = tmp_root("per-kind");
        let ctx = AppCtx { dirs: Arc::new(crate::state::Dirs::init(&root).unwrap()) };
        let dir = ctx.dirs().voice_dir("v1");
        let omni = RefFile { transcript: "hello".into(), codes: vec![vec![1, 2], vec![3, 4]], rms: Some(0.1) };
        let higgs = RefFile { transcript: "hello".into(), codes: vec![vec![9; 50]; 8], rms: None };
        write_ref(&dir, "ref.omni.json", &omni);
        write_ref(&dir, "ref.higgs.json", &higgs);

        for (model, want) in [("omnivoice", &omni), ("higgs-tts3-q4_k", &higgs), ("higgs-tts3-q8_0", &higgs)] {
            let state = AppState::new(crate::store::Settings { model: model.into(), ..Default::default() });
            let mat = load_or_encode_ref(&ctx, &state, "v1", &tts_common::NullSink).unwrap();
            assert_eq!(mat.codes, want.codes, "{model}");
            assert_eq!(mat.transcript, "hello");
            assert_eq!(mat.rms, want.rms, "{model}");
        }
        assert_eq!(read_transcript(&dir).as_deref(), Some("hello"));
        // the caches are untouched by a read
        assert_eq!(store::read_json::<RefFile>(&dir.join("ref.omni.json")).unwrap().codes, omni.codes);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[derive(Default)]
    struct RecSink(std::sync::Mutex<Vec<tts_common::Progress>>);

    impl ProgressSink for RecSink {
        fn progress(&self, p: tts_common::Progress) {
            self.0.lock().unwrap().push(p);
        }
        fn log(&self, msg: &str) {
            eprintln!("[engine] {msg}");
        }
    }

    /// Real Q4_K on Metal: an OmniVoice-era voice is cloned under Higgs TTS 3
    /// — its reference is encoded once and cached per Kind, generation runs
    /// with it, and switching back to OmniVoice still serves the untouched
    /// OmniVoice cache.
    #[test]
    #[ignore = "needs the Higgs TTS 3 Q4_K model and a reference clip: HIGGS_TTS3_Q4_K_DIR=<dir> HIGGS_REF_WAV=<wav>"]
    fn higgs_q4_k_clones_a_voice_and_caches_the_reference_per_kind() {
        use crate::engine::{GenJob, GenParamsMap};
        use std::time::Instant;
        use tts_common::Progress;

        let model_dir = std::env::var("HIGGS_TTS3_Q4_K_DIR").expect("set HIGGS_TTS3_Q4_K_DIR");
        let ref_wav = std::env::var("HIGGS_REF_WAV").expect("set HIGGS_REF_WAV to a reference clip");
        let root = tmp_root("clone");
        let ctx = AppCtx { dirs: Arc::new(crate::state::Dirs::init(&root).unwrap()) };
        let mut settings = crate::store::Settings { model: "higgs-tts3-q4_k".into(), ..Default::default() };
        settings.model_dirs.insert("higgs-tts3-q4_k".into(), model_dir);
        settings.device = "metal".into();
        let state = AppState::new(settings);

        // an OmniVoice-era voice: sample + OmniVoice cache, no Higgs cache
        let dir = ctx.dirs().voice_dir("v");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(&ref_wav, dir.join("ref.wav")).unwrap();
        let transcript = "This is the reference clip the voice was made from.";
        write_ref(&dir, "ref.omni.json", &RefFile { transcript: transcript.into(), codes: vec![vec![0; 10]; 8], rms: Some(0.05) });
        let omni_before = std::fs::read(dir.join("ref.omni.json")).unwrap();
        assert!(!dir.join("ref.higgs.json").exists());

        // first use under Higgs: encoded through the engine, cached for the Kind
        let sink = RecSink::default();
        ensure_engine(&state, &sink).unwrap();
        let t0 = Instant::now();
        let mat = load_or_encode_ref(&ctx, &state, "v", &sink).unwrap();
        eprintln!("reference encoded in {:.1?}", t0.elapsed());
        let frames = mat.codes[0].len();
        assert_eq!(mat.codes.len(), 8);
        assert!(frames > 0 && mat.codes.iter().all(|c| c.len() == frames), "8 equal-length codebooks");
        assert_eq!(mat.transcript, transcript);
        assert!(mat.rms.is_some());
        let cached: RefFile = store::read_json(&dir.join("ref.higgs.json")).unwrap();
        assert_eq!(cached.codes, mat.codes);
        assert_eq!(cached.transcript, transcript);
        assert_eq!(std::fs::read(dir.join("ref.omni.json")).unwrap(), omni_before, "the OmniVoice cache must stay byte-identical");
        assert!(sink.0.lock().unwrap().iter().any(|p| matches!(p, Progress::EncodingRef { .. })), "encoding_ref progress");

        // second use: served from the cache, no engine needed
        *state.engine.lock().unwrap() = None;
        let again = load_or_encode_ref(&ctx, &state, "v", &tts_common::NullSink).unwrap();
        assert_eq!(again.codes, mat.codes);
        // back on OmniVoice: the original cache
        state.settings.write().unwrap().model = "omnivoice".into();
        let omni = load_or_encode_ref(&ctx, &state, "v", &tts_common::NullSink).unwrap();
        assert_eq!(omni.codes, vec![vec![0; 10]; 8]);
        state.settings.write().unwrap().model = "higgs-tts3-q4_k".into();

        // generation with the voice: frame progress, decoding, WAV round trip
        ensure_engine(&state, &tts_common::NullSink).unwrap();
        let sink = RecSink::default();
        let job = GenJob {
            text: "Voice cloning through the app facade.".into(),
            instruct: None,
            lang: None,
            seed: 7,
            params: GenParamsMap::from([("maxNewTokens".to_string(), serde_json::json!(100))]),
        };
        let cancel = tts_common::CancelFlag::new();
        let t0 = Instant::now();
        let out = {
            let mut eng = state.engine.lock().unwrap();
            eng.as_mut().unwrap().generate(&job, Some(&mat), &cancel, &sink).unwrap()
        };
        let seconds = out.samples.len() as f64 / out.sample_rate as f64;
        eprintln!("generated {seconds:.2} s of audio in {:.1?}", t0.elapsed());
        assert_eq!(out.sample_rate, 24_000);
        assert!(seconds >= 0.25, "got {seconds:.2} s");
        assert!(seconds <= 100.0 / 25.0 + 0.1, "bounded by max_new_tokens: {seconds:.2} s");
        let stages: Vec<&str> = sink
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|p| match p {
                Progress::Prefill { .. } => "prefill",
                Progress::Generating { .. } => "generating",
                Progress::Decoding { .. } => "decoding",
                Progress::Done { .. } => "done",
                _ => "other",
            })
            .collect();
        for wanted in ["prefill", "generating", "decoding", "done"] {
            assert!(stages.contains(&wanted), "missing {wanted}: {stages:?}");
        }
        let wav = root.join("out.wav");
        wavio::write_wav(&wav, &out.samples, out.sample_rate, true).unwrap();
        let (back, sr) = wavio::read_wav_mono(&wav).unwrap();
        assert_eq!((back.len(), sr), (out.samples.len(), out.sample_rate));

        // a cancelled flag aborts the run with the sentinel the UI greps for
        cancel.cancel();
        let err = {
            let mut eng = state.engine.lock().unwrap();
            eng.as_mut().unwrap().generate(&job, Some(&mat), &cancel, &tts_common::NullSink)
        }
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("cancelled"), "{err}");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Caches written before `rms` was tracked get it from `ref.wav`; a
    /// legacy voice's transcript lives in `ref.json` and its old codes are
    /// never reused (they belong to no current Kind).
    #[test]
    fn rms_is_recovered_from_ref_wav_and_legacy_transcripts_are_kept() {
        let root = tmp_root("legacy");
        let ctx = AppCtx { dirs: Arc::new(crate::state::Dirs::init(&root).unwrap()) };
        let dir = ctx.dirs().voice_dir("v2");
        let samples = vec![0.5f32; 2400];
        std::fs::create_dir_all(&dir).unwrap();
        wavio::write_wav(&dir.join("ref.wav"), &samples, 24_000, true).unwrap();
        write_ref(&dir, "ref.omni.json", &RefFile { transcript: "old".into(), codes: vec![vec![7; 3]; 8], rms: None });

        let state = AppState::new(crate::store::Settings::default());
        let mat = load_or_encode_ref(&ctx, &state, "v2", &tts_common::NullSink).unwrap();
        assert_eq!(mat.rms, Some(0.5));
        assert_eq!(mat.codes[0], vec![7; 3]);

        let legacy = ctx.dirs().voice_dir("v3");
        write_ref(&legacy, "ref.json", &RefFile { transcript: "legacy".into(), codes: vec![vec![0; 9]], rms: None });
        assert_eq!(read_transcript(&legacy).as_deref(), Some("legacy"));
        // no ref.wav: nothing to encode for the active Kind
        let err = load_or_encode_ref(&ctx, &state, "v3", &tts_common::NullSink).err().unwrap().to_string();
        assert!(err.contains("has no reference sample"), "{err}");
        // with the sample but no engine loaded, encoding fails loudly instead
        // of reusing the legacy codes
        std::fs::copy(dir.join("ref.wav"), legacy.join("ref.wav")).unwrap();
        let err = load_or_encode_ref(&ctx, &state, "v3", &tts_common::NullSink).err().unwrap().to_string();
        assert_eq!(err, "engine not loaded");

        let _ = std::fs::remove_dir_all(&root);
    }
}
