//! Engine sidecar: Higgs TTS 3 behind a small HTTP API, so the browser dev
//! mode (ADR 0002) can synthesize through the real engine.
//!
//! cargo run -p higgs-tts --features metal --release --example higgs_serve -- \
//!     --model-dir <dir with the gguf + higgs_tts_v3_tokenizer.json> \
//!     [--port 8765] [--device auto|cpu|metal|cuda] [--timeout-secs 600]
//!   (or --gguf <model.gguf> --tokenizer <tokenizer.json>)
//!
//! GET  /health   {"model":"…","device":"Metal","sampleRate":24000,"busy":false}
//! POST /generate audio/wav (16-bit PCM, 24 kHz)
//!     {"text":"…","params":{"temperature":0.8,"topK":50,"maxNewTokens":1024},
//!      "refAudioPath":"/abs/ref.wav"|null,"refTranscript":"…"|null,"seed":0}
//!     `params.instruct` / `params.lang` are forwarded by the mock for every
//!     engine; they are accepted and ignored here. Errors are JSON
//!     `{"error":"…"}`: 400 bad request, 409 busy (one generation at a time),
//!     413 body too large, 504 generation timeout. CORS is open: the dev
//!     server (port 1420) calls this cross-origin.
//!
//! Every request and response is one JSON line on stdout
//! (`{"event":"request",…}` / `{"event":"response",…}`) so a test harness can
//! assert on what the engine was asked; engine progress goes to stderr.

use anyhow::{Context, Result};
use candle_core::Device;
use higgs_tts::device::select_device;
use higgs_tts::{weights, EncodedReference, HiggsTokenizer, SampleParams, VoiceRef, Weights};
use serde::Deserialize;
use std::io::{Cursor, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Request, Response, Server};
use tts_common::wavio::{read_wav_mono, resample, wav_bytes};
use tts_common::{CancelFlag, Progress, ProgressSink};

const TOKENIZER_FILE: &str = "higgs_tts_v3_tokenizer.json";
/// request bodies beyond this are refused before they are read
const MAX_BODY_BYTES: usize = 1024 * 1024;

struct Cli {
    gguf: PathBuf,
    tokenizer: PathBuf,
    port: u16,
    device: String,
    timeout: Duration,
}

fn parse_args() -> Result<Cli> {
    let mut gguf = None;
    let mut tokenizer = None;
    let mut model_dir = None;
    let mut port = 8765u16;
    let mut device = "auto".to_string();
    let mut timeout_secs = 600u64;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--gguf" => gguf = Some(PathBuf::from(value()?)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
            "--model-dir" => model_dir = Some(PathBuf::from(value()?)),
            "--port" => port = value()?.parse()?,
            "--device" => device = value()?,
            "--timeout-secs" => timeout_secs = value()?.parse()?,
            other => anyhow::bail!("unknown argument {other:?}"),
        }
    }
    let (gguf, tokenizer) = match (model_dir, gguf, tokenizer) {
        (Some(dir), None, None) => {
            let ggufs: Vec<PathBuf> = std::fs::read_dir(&dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
                .collect();
            anyhow::ensure!(
                ggufs.len() == 1,
                "{} must hold exactly one .gguf file, found {}",
                dir.display(),
                ggufs.len()
            );
            (ggufs[0].clone(), dir.join(TOKENIZER_FILE))
        }
        (None, Some(gguf), Some(tokenizer)) => (gguf, tokenizer),
        _ => anyhow::bail!("give --model-dir <dir>, or both --gguf and --tokenizer"),
    };
    Ok(Cli { gguf, tokenizer, port, device, timeout: Duration::from_secs(timeout_secs) })
}

// ---- request -----------------------------------------------------------------

/// Body of `POST /generate`, as the browser mock sends it.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GenerateReq {
    text: String,
    #[serde(default)]
    params: GenParams,
    ref_audio_path: Option<String>,
    ref_transcript: Option<String>,
    #[serde(default)]
    seed: u64,
}

/// The Higgs schema ids (ADR 0003); absent = official default.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GenParams {
    temperature: Option<f64>,
    top_k: Option<usize>,
    max_new_tokens: Option<usize>,
    #[serde(default, rename = "instruct")]
    _instruct: Option<serde::de::IgnoredAny>,
    #[serde(default, rename = "lang")]
    _lang: Option<serde::de::IgnoredAny>,
}

/// A validated request.
#[derive(Debug)]
struct Job {
    text: String,
    params: SampleParams,
    ref_wav: Option<PathBuf>,
    ref_transcript: Option<String>,
}

/// Rejects what the engine cannot work with; the message becomes the 400 body.
fn validate(req: GenerateReq) -> Result<Job, String> {
    if req.text.trim().is_empty() {
        return Err("text is empty".into());
    }
    let mut params = SampleParams { seed: req.seed, ..SampleParams::default() };
    if let Some(t) = req.params.temperature {
        if t < 0.0 {
            return Err(format!("params.temperature must be >= 0, got {t}"));
        }
        params.temperature = t;
    }
    if let Some(k) = req.params.top_k {
        if k < 1 {
            return Err(format!("params.topK must be >= 1, got {k}"));
        }
        params.top_k = k;
    }
    if let Some(n) = req.params.max_new_tokens {
        if n < 1 {
            return Err(format!("params.maxNewTokens must be >= 1, got {n}"));
        }
        params.max_new_tokens = n;
    }
    let ref_transcript = req.ref_transcript.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let ref_wav = match req.ref_audio_path.as_deref().map(str::trim) {
        None | Some("") => {
            if ref_transcript.is_some() {
                return Err("refTranscript needs refAudioPath".into());
            }
            None
        }
        Some(p) => {
            let path = PathBuf::from(p);
            if !path.is_absolute() {
                return Err(format!("refAudioPath must be an absolute path, got {p:?}"));
            }
            if !path.is_file() {
                return Err(format!("refAudioPath is not a file: {p}"));
            }
            Some(path)
        }
    };
    Ok(Job { text: req.text.trim().to_string(), params, ref_wav, ref_transcript })
}

/// Read the request body, refusing anything longer than `cap`.
fn read_body(request: &mut Request, cap: usize) -> Result<Vec<u8>, (u16, String)> {
    let too_large = || (413, format!("body larger than {cap} bytes"));
    if request.body_length().is_some_and(|n| n > cap) {
        return Err(too_large());
    }
    let mut body = Vec::new();
    request
        .as_reader()
        .take(cap as u64 + 1)
        .read_to_end(&mut body)
        .map_err(|e| (400, format!("reading the body: {e}")))?;
    if body.len() > cap {
        return Err(too_large());
    }
    Ok(body)
}

// ---- engine ------------------------------------------------------------------

struct Engine {
    weights: Arc<Mutex<Weights>>,
    tokenizer: HiggsTokenizer,
    model: String,
    device: String,
    sample_rate: u32,
    timeout: Duration,
}

/// The reference codes for `job`; everything that can be the client's
/// fault is reported here (→ 400).
fn prepare(weights: &Weights, job: &Job) -> Result<Option<EncodedReference>, String> {
    match &job.ref_wav {
        Some(path) => {
            let (pcm, sr) = read_wav_mono(path).map_err(|e| format!("reading {}: {e:#}", path.display()))?;
            let pcm = if sr == weights.config.sample_rate { pcm } else { resample(&pcm, sr, weights.config.sample_rate) };
            weights.encode_reference(&pcm).map(Some).map_err(|e| format!("encoding the reference: {e:#}"))
        }
        None => Ok(None),
    }
}

struct StderrProgress(Instant);

impl ProgressSink for StderrProgress {
    fn progress(&self, p: Progress) {
        match p {
            Progress::Chunks { total } => eprintln!("[serve] text split into {total} chunks"),
            Progress::Prefill { chunk, total, tokens, .. } => eprintln!("[serve] chunk {chunk}/{total}: prefilling {tokens} tokens"),
            Progress::Generating { chunk, total, frames, fps, .. } => {
                eprintln!("[serve] chunk {chunk}/{total}: generated {frames} frames ({fps:.1}/s)")
            }
            Progress::Decoding { chunk, total, frames_total } => eprintln!("[serve] chunk {chunk}/{total}: decoding {frames_total} frames"),
            Progress::Done { frames, seconds } => eprintln!("[serve] {frames} frames ({seconds:.2}s audio) in {:.2}s", self.0.elapsed().as_secs_f64()),
            _ => {}
        }
    }

    fn log(&self, msg: &str) {
        eprintln!("{msg}");
    }
}

/// The engine part of a request. The 504 marks a run the timeout cancelled.
fn synthesize(engine: &Engine, weights: &Weights, job: &Job) -> Result<Vec<f32>, (u16, String)> {
    let started = Instant::now();
    let encoded = prepare(weights, job).map_err(|msg| (400, msg))?;
    let voice = encoded.as_ref().map(|codes| VoiceRef { codes, transcript: job.ref_transcript.as_deref() });
    let cancel = CancelFlag::new();
    let timed_out = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = mpsc::channel::<()>();
    {
        let cancel = cancel.clone();
        let timed_out = timed_out.clone();
        let timeout = engine.timeout;
        std::thread::spawn(move || {
            if done_rx.recv_timeout(timeout).is_err() {
                timed_out.store(true, Ordering::SeqCst);
                cancel.cancel();
            }
        });
    }
    let result = weights
        .synthesize_text(&engine.tokenizer, &job.text, voice, &job.params, &cancel, &StderrProgress(started))
        .map(|out| out.samples)
        .map_err(|e| format!("{e:#}"))
        .and_then(|pcm| if pcm.is_empty() { Err("generation produced no audio".into()) } else { Ok(pcm) });
    let _ = done_tx.send(());
    result.map_err(|msg| {
        if timed_out.load(Ordering::SeqCst) { (504, format!("generation exceeded {} s", engine.timeout.as_secs())) } else { (500, msg) }
    })
}

// ---- HTTP --------------------------------------------------------------------

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("static ASCII header")
}

fn cors<R: Read>(mut response: Response<R>) -> Response<R> {
    response.add_header(header("Access-Control-Allow-Origin", "*"));
    response.add_header(header("Access-Control-Allow-Headers", "Content-Type"));
    response
}

fn json_response(status: u16, body: &str) -> Response<Cursor<Vec<u8>>> {
    cors(Response::from_string(body).with_status_code(status).with_header(header("Content-Type", "application/json")))
}

fn log_event(value: serde_json::Value) {
    println!("{value}");
}

/// Never blocks on a running generation: `busy` is a `try_lock`.
fn health(engine: &Engine) -> Response<Cursor<Vec<u8>>> {
    let body = serde_json::json!({
        "model": engine.model,
        "device": engine.device,
        "sampleRate": engine.sample_rate,
        "busy": engine.weights.try_lock().is_err(),
    });
    json_response(200, &body.to_string())
}

fn generate(request: &mut Request, engine: &Arc<Engine>) -> Response<Cursor<Vec<u8>>> {
    let body = match read_body(request, MAX_BODY_BYTES) {
        Ok(body) => body,
        Err((status, msg)) => return json_response(status, &serde_json::json!({ "error": msg }).to_string()),
    };
    let req: GenerateReq = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(e) => return json_response(400, &serde_json::json!({ "error": format!("invalid JSON body: {e}") }).to_string()),
    };
    let job = match validate(req) {
        Ok(job) => job,
        Err(msg) => return json_response(400, &serde_json::json!({ "error": msg }).to_string()),
    };
    log_event(serde_json::json!({
        "event": "request",
        "text": job.text,
        "params": { "temperature": job.params.temperature, "topK": job.params.top_k, "maxNewTokens": job.params.max_new_tokens },
        "refAudioPath": job.ref_wav,
        "refTranscript": job.ref_transcript,
        "seed": job.params.seed,
    }));

    let started = Instant::now();
    let Ok(weights) = engine.weights.try_lock() else {
        log_event(serde_json::json!({ "event": "response", "status": 409 }));
        return json_response(409, r#"{"error":"busy: another generation is running"}"#);
    };
    let result = synthesize(engine, &weights, &job);
    drop(weights);
    match result {
        Ok(pcm) => {
            let seconds = pcm.len() as f64 / engine.sample_rate as f64;
            let wav = wav_bytes(&pcm, engine.sample_rate, true);
            log_event(serde_json::json!({ "event": "response", "status": 200, "bytes": wav.len(), "seconds": seconds, "genSecs": started.elapsed().as_secs_f64() }));
            cors(Response::from_data(wav).with_header(header("Content-Type", "audio/wav")))
        }
        Err((status, msg)) => {
            log_event(serde_json::json!({ "event": "response", "status": status, "error": msg, "genSecs": started.elapsed().as_secs_f64() }));
            json_response(status, &serde_json::json!({ "error": msg }).to_string())
        }
    }
}

fn handle(mut request: Request, engine: &Arc<Engine>) {
    let method = request.method().clone();
    let path = request.url().split('?').next().unwrap_or("/").to_string();
    let response = match (method, path.as_str()) {
        (Method::Options, _) => {
            let mut preflight = cors(Response::empty(204));
            preflight.add_header(header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
            preflight.add_header(header("Access-Control-Max-Age", "86400"));
            preflight.boxed()
        }
        (Method::Get, "/health") => health(engine).boxed(),
        (Method::Post, "/generate") => generate(&mut request, engine).boxed(),
        _ => json_response(404, r#"{"error":"unknown route"}"#).boxed(),
    };
    let _ = request.respond(response);
}

fn main() -> Result<()> {
    let cli = parse_args()?;
    let device = select_device(&cli.device)?;
    let device_name = match &device {
        Device::Cpu => "cpu",
        Device::Cuda(_) => "cuda",
        Device::Metal(_) => "metal",
    };
    eprintln!("[serve] loading {} on {device_name}", cli.gguf.display());
    let started = Instant::now();
    let tokenizer = HiggsTokenizer::load(&cli.tokenizer)?;
    let weights = weights::load(&cli.gguf, &device, &StderrProgress(started))?;
    let model = cli.gguf.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let sample_rate = weights.config.sample_rate;
    let engine = Arc::new(Engine {
        weights: Arc::new(Mutex::new(weights)),
        tokenizer,
        model,
        device: device_name.to_string(),
        sample_rate,
        timeout: cli.timeout,
    });
    let server = Server::http(("127.0.0.1", cli.port)).map_err(|e| anyhow::anyhow!("listening on port {}: {e}", cli.port))?;
    log_event(serde_json::json!({
        "event": "listening",
        "url": format!("http://127.0.0.1:{}", cli.port),
        "model": engine.model,
        "device": engine.device,
        "loadSecs": started.elapsed().as_secs_f64(),
    }));
    for request in server.incoming_requests() {
        let engine = engine.clone();
        std::thread::spawn(move || handle(request, &engine));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(json: serde_json::Value) -> GenerateReq {
        serde_json::from_value(json).unwrap()
    }

    fn sample_wav() -> PathBuf {
        let path = std::env::temp_dir().join("higgs_serve_ref.wav");
        std::fs::write(&path, b"RIFF").unwrap();
        path
    }

    #[test]
    fn defaults_apply_and_engine_only_fields_are_tolerated() {
        let job = validate(req(serde_json::json!({
            "text": "  Hello there.  ",
            "params": { "instruct": null, "lang": "en" },
            "refAudioPath": null, "refTranscript": null, "seed": 7,
        })))
        .unwrap();
        assert_eq!(job.text, "Hello there.");
        assert_eq!(job.params.seed, 7);
        assert_eq!(job.params.temperature, 0.8);
        assert_eq!(job.params.top_k, 50);
        assert_eq!(job.params.max_new_tokens, 1024);
        assert!(job.ref_wav.is_none() && job.ref_transcript.is_none());
    }

    #[test]
    fn parameters_and_reference_are_validated() {
        let sample = sample_wav();
        let job = validate(req(serde_json::json!({
            "text": "Hi", "params": { "temperature": 0, "topK": 1, "maxNewTokens": 25 },
            "refAudioPath": sample, "refTranscript": " the clip ", "seed": 0,
        })))
        .unwrap();
        assert_eq!(job.params.temperature, 0.0);
        assert_eq!((job.params.top_k, job.params.max_new_tokens), (1, 25));
        assert_eq!(job.ref_wav.as_deref(), Some(sample.as_path()));
        assert_eq!(job.ref_transcript.as_deref(), Some("the clip"));

        let bad = |v: serde_json::Value| validate(req(v)).err().unwrap();
        assert_eq!(bad(serde_json::json!({ "text": "   " })), "text is empty");
        assert!(bad(serde_json::json!({ "text": "Hi", "params": { "temperature": -0.1 } })).contains("temperature"));
        assert!(bad(serde_json::json!({ "text": "Hi", "params": { "topK": 0 } })).contains("topK"));
        assert!(bad(serde_json::json!({ "text": "Hi", "params": { "maxNewTokens": 0 } })).contains("maxNewTokens"));
        assert!(bad(serde_json::json!({ "text": "Hi", "refAudioPath": "relative/ref.wav" })).contains("absolute"));
        assert!(bad(serde_json::json!({ "text": "Hi", "refAudioPath": "/nonexistent/ref.wav" })).contains("not a file"));
        assert_eq!(bad(serde_json::json!({ "text": "Hi", "refTranscript": "clip" })), "refTranscript needs refAudioPath");
        let _ = std::fs::remove_file(&sample);
    }

    #[test]
    fn the_body_shape_is_strict() {
        let parse = |s: &str| serde_json::from_str::<GenerateReq>(s).map(|_| ()).unwrap_err().to_string();
        assert!(parse("{}").contains("text"));
        assert!(parse(r#"{"text":"Hi","seed":-1}"#).contains("invalid value"));
        assert!(parse(r#"{"text":"Hi","params":{"speed":1}}"#).contains("speed"));
        assert!(parse(r#"{"text":"Hi","refAudioPath":42}"#).contains("invalid type"));
        assert!(serde_json::from_str::<GenerateReq>(r#"{"text":"Hi"}"#).is_ok());
    }
}
