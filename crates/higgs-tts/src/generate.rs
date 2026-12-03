//! Delayed-Stream generation: sample eight codes per step, force BOC into
//! the codebooks that have not started yet, stop six steps after EOC on
//! codebook 0, then realign the steps into Audio Frames. On top of the
//! single-prompt loop, `synthesize_text` chunks a long target into
//! sentences and chains the chunks under one voice: every chunk that clones
//! the reference continues one shared prefix of it, and each decodes on the
//! CPU beside the next chunk's generation where a CPU decoder exists.

use anyhow::{anyhow, bail, ensure, Result};
use candle_core::Tensor;
use std::collections::VecDeque;
use std::sync::{mpsc, Mutex};
use std::sync::mpsc::{Receiver, Sender};
use std::thread::{self, ScopedJoinHandle, Scope};
use std::time::{Duration, Instant};

use crate::audio::{join_chunks, trim_silence, CHUNK_FADE_MS, CHUNK_GAP_MS, SILENCE_DB};
use crate::backbone::{KvCache, ReferenceCodes};
use crate::chunk::{split_chunks, DEFAULT_CHUNK_TOKENS};
use crate::delayed::{restore, BOC, EOC};
use crate::prompt::{build_prompt, layout_prefix, layout_target, Reference};
use crate::tokenizer::HiggsTokenizer;
use crate::weights::{Decoder, Weights};
use crate::EncodedReference;
use tts_common::{CancelFlag, Progress, ProgressSink};

/// Temperatures at or below this decode greedily (no sampling).
pub const GREEDY_TEMPERATURE: f64 = 1e-5;

/// Official sampling defaults; `max_new_tokens` caps every chunk.
#[derive(Debug, Clone)]
pub struct SampleParams {
    pub temperature: f64,
    pub top_k: usize,
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self { temperature: 0.8, top_k: 50, max_new_tokens: 1024, seed: 0 }
    }
}

/// A finished Generation: `[frames, n_codebooks]` codes with BOC/EOC
/// leftovers (and the EOC itself) replaced by code 0.
#[derive(Debug, Clone)]
pub struct Generated {
    pub codes: Vec<i32>,
    pub frames: usize,
}

/// The voice every chunk is cloned from.
#[derive(Clone, Copy, Debug)]
pub struct VoiceRef<'a> {
    pub codes: &'a EncodedReference,
    pub transcript: Option<&'a str>,
}

impl VoiceRef<'_> {
    /// Placeholder rows the voice's Reference Audio takes in a prompt.
    pub fn audio_slots(&self, n_codebooks: usize) -> usize {
        self.codes.frames + n_codebooks - 1
    }
}

/// Output of [`Weights::synthesize_text`].
#[derive(Debug)]
pub struct Synthesized {
    /// The joined PCM of all chunks.
    pub samples: Vec<f32>,
    /// Frames generated across all chunks, before trimming.
    pub frames: usize,
    /// The first chunk: its codes (and text) are what later chunks cloned
    /// when no voice was given.
    pub first_chunk: Generated,
}

/// BOC forcing and EOC countdown across steps.
#[derive(Debug, Default, PartialEq, Eq)]
struct StreamState {
    /// Steps whose late codebooks were forced to BOC.
    forced: usize,
    /// Steps left after EOC on codebook 0 (`None` before it appears).
    countdown: Option<usize>,
}

impl StreamState {
    fn apply(&mut self, row: &mut [i32], n: usize) {
        if self.forced < n {
            let next = self.forced + 1;
            if next < n {
                row[next..].fill(BOC);
            }
            self.forced += 1;
        } else if let Some(left) = self.countdown.as_mut() {
            *left -= 1;
        } else if row[0] == EOC {
            self.countdown = Some(n - 2);
        }
    }

    fn finished(&self) -> bool {
        self.countdown == Some(0)
    }
}

impl Weights {
    /// Run the Delayed-Stream loop over a prefilled `prompt` and return the
    /// realigned codes.
    pub fn generate(
        &self,
        prompt: &[i32],
        reference: Option<ReferenceCodes<'_>>,
        params: &SampleParams,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<Generated> {
        ensure!(params.max_new_tokens > 0, "max_new_tokens must be positive");
        ensure!(params.top_k > 0, "top_k must be positive");
        let max_ctx = prompt.len() + params.max_new_tokens;
        ensure!(max_ctx <= self.config.max_pos, "prompt + max_new_tokens exceed the model context");

        sink.progress(Progress::Prefill { chunk: 1, total: 1, tokens: prompt.len() });
        let mut cache = KvCache::new(&self.config, max_ctx, &self.device)?;
        let logits = self.prefill(prompt, reference, &mut cache)?;
        self.sample(logits, &mut cache, params, cancel, sink)
    }

    /// The Delayed-Stream loop over a cache that already holds the prompt,
    /// from the logits of its last position.
    fn sample(
        &self,
        mut logits: Tensor,
        cache: &mut KvCache,
        params: &SampleParams,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<Generated> {
        let n = self.config.n_codebooks;
        let mut rng = Rng::new(params.seed);
        let mut state = StreamState::default();
        let mut steps: Vec<Vec<i32>> = Vec::new();
        for step in 0..params.max_new_tokens {
            if cancel.is_cancelled() {
                bail!("cancelled");
            }
            let rows = logits.to_vec2::<f32>()?;
            let mut codes: Vec<i32> = (0..n).map(|c| sample_row(&rows[c], params, &mut rng)).collect();
            state.apply(&mut codes, n);
            steps.push(codes.clone());
            if state.finished() {
                break;
            }
            if step + 1 == params.max_new_tokens {
                break;
            }
            logits = self.step(&codes, cache)?;
            if (step + 1) % 25 == 0 {
                sink.progress(Progress::Generating {
                    chunk: 1,
                    total: 1,
                    frames: step + 1,
                    max_frames: params.max_new_tokens,
                    fps: crate::config::FRAME_RATE as f32,
                });
            }
        }

        let rows: Vec<i32> = steps.concat();
        let (mut codes, frames) = restore(&rows, n);
        for code in &mut codes {
            if *code >= BOC {
                *code = 0;
            }
        }
        Ok(Generated { codes, frames })
    }

    /// Acoustic decoding of a finished Generation, untrimmed: through the
    /// CPU copy when there is one, else on the model device. Reports
    /// `Decoding` before the decode starts; the overlapped decodes of
    /// [`synthesize_text`](Self::synthesize_text) report it when they land.
    pub fn decode_generated(&self, generated: &Generated, sink: &dyn ProgressSink) -> Result<Vec<f32>> {
        sink.progress(Progress::Decoding { chunk: 1, total: 1, frames_total: generated.frames });
        let pcm = self.decoder().decode(&generated.codes, generated.frames, None)?;
        sink.progress(Progress::Done {
            frames: generated.frames,
            seconds: pcm.len() as f32 / self.config.sample_rate as f32,
        });
        Ok(pcm)
    }

    /// The acoustic decoder the pipeline decodes with.
    fn decoder(&self) -> &Decoder {
        self.cpu_decoder.as_ref().unwrap_or(&self.codec.decoder)
    }

    fn trimmed(&self, pcm: Vec<f32>) -> Vec<f32> {
        trim_silence(&pcm, self.config.sample_rate, SILENCE_DB).to_vec()
    }

    /// Long-form synthesis: split `text` into sentence chunks of at most
    /// [`DEFAULT_CHUNK_TOKENS`] tokens, generate and decode each one, trim
    /// its edges and join them. Without a `voice` the first chunk's codes
    /// and text become the reference for the rest, so the voice stays put.
    ///
    /// Every chunk that clones the reference continues one shared prefix
    /// (the control tokens, the reference transcript and audio): prefilled once,
    /// it is reused by rewinding the cache, so each chunk prefills only its
    /// own text target. A single chunk, and chunk 0 without a voice, run as
    /// one plain prompt.
    ///
    /// With a CPU decoder (Metal) chunk i decodes on a thread while chunk
    /// i+1 generates: the decode's `Decoding` is reported as soon as it
    /// lands, and the wave is collected before chunk i+2 starts.
    pub fn synthesize_text(
        &self,
        tok: &HiggsTokenizer,
        text: &str,
        voice: Option<VoiceRef<'_>>,
        params: &SampleParams,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<Synthesized> {
        let chunks = split_chunks(tok, text, DEFAULT_CHUNK_TOKENS)?;
        ensure!(!chunks.is_empty(), "text is empty");
        let total = chunks.len();
        if total > 1 {
            sink.progress(Progress::Chunks { total });
            sink.log(&format!("[higgs] text split into {total} chunks"));
        }
        let n = self.config.n_codebooks;
        let cpu_decoder = self.cpu_decoder.as_ref();
        let queue = Mutex::new(DecodeQueue::new());
        let targets: Vec<Vec<i32>> = chunks
            .iter()
            .map(|chunk| Ok(layout_target(tok.controls(), &tok.encode(chunk)?)))
            .collect::<Result<_>>()?;
        // The scope joins an in-flight decode before an error (cancellation
        // included) leaves; the decoder checks the flag between residual units.
        thread::scope(|scope| -> Result<Synthesized> {
            let mut anchor: Option<EncodedReference> = None;
            let mut prefix: Option<Prefix> = None;
            let mut first_chunk = Generated { codes: Vec::new(), frames: 0 };
            let mut frames = 0;
            let mut waves: Vec<Vec<f32>> = Vec::with_capacity(total);
            let mut pending: Option<ScopedJoinHandle<'_, ()>> = None;
            for (i, chunk) in chunks.iter().enumerate() {
                if cancel.is_cancelled() {
                    bail!("cancelled");
                }
                let chunk_sink = ChunkSink { inner: sink, chunk: i + 1, total, queue: &queue };
                let generated = if total > 1 && (voice.is_some() || i > 0) {
                    let first_use = prefix.is_none();
                    if first_use {
                        let reference = voice.unwrap_or_else(|| VoiceRef {
                            codes: anchor.as_ref().expect("chunk 0 became the reference"),
                            transcript: Some(chunks[0].as_str()),
                        });
                        prefix = Some(self.prefill_prefix(tok, reference, &targets, i, params, &chunk_sink)?);
                    }
                    let prefix = prefix.as_mut().expect("prefilled above");
                    let positions = if first_use { prefix.len + targets[i].len() } else { targets[i].len() };
                    chunk_sink.log(&format!("[higgs] chunk {}/{total}: {positions} prompt positions", i + 1));
                    if !first_use {
                        chunk_sink.progress(Progress::Prefill { chunk: 1, total: 1, tokens: positions });
                    }
                    self.continue_from(prefix, &targets[i], params, cancel, &chunk_sink)?
                } else {
                    let prompt = build_prompt(
                        tok,
                        chunk,
                        Reference {
                            transcript: voice.and_then(|v| v.transcript),
                            audio_slots: voice.map(|v| v.audio_slots(n)),
                        },
                    )?;
                    chunk_sink.log(&format!("[higgs] chunk {}/{total}: {} prompt positions", i + 1, prompt.len()));
                    self.generate(&prompt, voice.map(|v| v.codes.reference()), params, cancel, &chunk_sink)?
                };
                if cancel.is_cancelled() {
                    bail!("cancelled");
                }
                frames += generated.frames;
                match cpu_decoder {
                    Some(decoder) => {
                        if let Some(p) = pending.take() {
                            waves.push(self.trimmed(queue.lock().unwrap().collect(p, sink, total)?));
                        }
                        pending = Some(queue.lock().unwrap().spawn(scope, decoder, &generated, i + 1, cancel));
                    }
                    None => {
                        let pcm = self.decode_generated(&generated, &chunk_sink)?;
                        waves.push(self.trimmed(pcm));
                    }
                }
                if i == 0 {
                    if total > 1 && voice.is_none() {
                        anchor = Some(EncodedReference { codes: generated.codes.clone(), frames: generated.frames });
                    }
                    first_chunk = generated;
                }
            }
            if let Some(p) = pending.take() {
                waves.push(self.trimmed(queue.lock().unwrap().collect(p, sink, total)?));
            }
            if cancel.is_cancelled() {
                bail!("cancelled");
            }
            let samples = join_chunks(&waves, self.config.sample_rate, CHUNK_GAP_MS, CHUNK_FADE_MS);
            sink.progress(Progress::Done {
                frames,
                seconds: samples.len() as f32 / self.config.sample_rate as f32,
            });
            Ok(Synthesized { samples, frames, first_chunk })
        })
    }

    /// Prefills the shared prefix of `voice` — the control tokens, its
    /// transcript and Reference Audio — into a cache with room for the
    /// longest target. `chunk`, the first to continue from the prefix,
    /// reports its prefill as prefix plus own target through `sink`.
    fn prefill_prefix(
        &self,
        tok: &HiggsTokenizer,
        voice: VoiceRef<'_>,
        targets: &[Vec<i32>],
        chunk: usize,
        params: &SampleParams,
        sink: &dyn ProgressSink,
    ) -> Result<Prefix> {
        let transcript = match voice.transcript {
            Some(transcript) => Some(tok.encode(transcript)?),
            None => None,
        };
        let ids = layout_prefix(
            tok.controls(),
            transcript.as_deref(),
            Some(voice.audio_slots(self.config.n_codebooks)),
        );
        let longest = targets.iter().map(Vec::len).max().unwrap_or(0);
        let max_ctx = ids.len() + longest + params.max_new_tokens;
        ensure!(max_ctx <= self.config.max_pos, "prompt + max_new_tokens exceed the model context");
        sink.progress(Progress::Prefill { chunk: 1, total: 1, tokens: ids.len() + targets[chunk].len() });
        let started = Instant::now();
        let mut cache = KvCache::new(&self.config, max_ctx, &self.device)?;
        self.prefill(&ids, Some(voice.codes.reference()), &mut cache)?;
        sink.log(&format!("[higgs] shared prefix: {} positions in {:.2?}", ids.len(), started.elapsed()));
        Ok(Prefix { cache, len: ids.len() })
    }

    /// Generates one chunk from the shared prefix: rewinds the cache to it,
    /// prefills only the chunk's text target and samples.
    fn continue_from(
        &self,
        prefix: &mut Prefix,
        target: &[i32],
        params: &SampleParams,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<Generated> {
        prefix.cache.rewind(prefix.len)?;
        let logits = self.prefill(target, None, &mut prefix.cache)?;
        self.sample(logits, &mut prefix.cache, params, cancel, sink)
    }
}

/// The prefix every chunk cloning one reference continues from: its KV in
/// `cache` up to `len`; the positions after it are rewritten per chunk.
struct Prefix {
    cache: KvCache,
    len: usize,
}

struct Decoded {
    chunk: usize,
    frames: usize,
    elapsed: Duration,
    pcm: Result<Vec<f32>>,
}

/// Decodes running on CPU threads send their PCM here; `poll` reports the
/// ones that landed since the last call. Only the main thread locks the
/// queue and decode threads merely send, so a slow sink inside `poll` never
/// holds a decode up.
struct DecodeQueue {
    tx: Sender<Decoded>,
    rx: Receiver<Decoded>,
    finished: VecDeque<Decoded>,
}

impl DecodeQueue {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self { tx, rx, finished: VecDeque::new() }
    }

    fn spawn<'s>(
        &self,
        scope: &'s Scope<'s, '_>,
        decoder: &'s Decoder,
        generated: &Generated,
        chunk: usize,
        cancel: &'s CancelFlag,
    ) -> ScopedJoinHandle<'s, ()> {
        let tx = self.tx.clone();
        let (codes, frames) = (generated.codes.clone(), generated.frames);
        let handle = scope.spawn(move || {
            let t0 = Instant::now();
            let pcm = decoder.decode(&codes, frames, Some(cancel));
            let _ = tx.send(Decoded { chunk, frames, elapsed: t0.elapsed(), pcm });
        });
        handle
    }

    fn poll(&mut self, sink: &dyn ProgressSink, total: usize) {
        while let Ok(d) = self.rx.try_recv() {
            match &d.pcm {
                Ok(_) => {
                    sink.log(&format!(
                        "[higgs] chunk {}/{total} decoded on the cpu in {:.2?}",
                        d.chunk, d.elapsed
                    ));
                    sink.progress(Progress::Decoding { chunk: d.chunk, total, frames_total: d.frames });
                }
                Err(e) => sink.log(&format!("[higgs] chunk {}/{total} decode failed: {e}", d.chunk)),
            }
            self.finished.push_back(d);
        }
    }

    /// Waits for a spawned decode and returns its PCM.
    fn collect(&mut self, handle: ScopedJoinHandle<'_, ()>, sink: &dyn ProgressSink, total: usize) -> Result<Vec<f32>> {
        handle.join().map_err(|_| anyhow!("decoder thread panicked"))?;
        self.poll(sink, total);
        self.finished.pop_front().expect("a joined decode has sent its result").pcm
    }
}

/// Relabels the single-chunk progress of `generate`/`decode_generated` as
/// chunk `chunk` of `total`, reports the decodes that land meanwhile, and
/// holds back their `Done` (the chunk loop emits one for the whole text).
struct ChunkSink<'a> {
    inner: &'a dyn ProgressSink,
    chunk: usize,
    total: usize,
    queue: &'a Mutex<DecodeQueue>,
}

impl ProgressSink for ChunkSink<'_> {
    fn progress(&self, p: Progress) {
        self.queue.lock().unwrap().poll(self.inner, self.total);
        let (chunk, total) = (self.chunk, self.total);
        let relabelled = match p {
            Progress::Prefill { tokens, .. } => Progress::Prefill { chunk, total, tokens },
            Progress::Generating { frames, max_frames, fps, .. } => {
                Progress::Generating { chunk, total, frames, max_frames, fps }
            }
            Progress::Decoding { frames_total, .. } => Progress::Decoding { chunk, total, frames_total },
            Progress::Done { .. } => return,
            other => other,
        };
        self.inner.progress(relabelled);
    }

    fn log(&self, msg: &str) {
        self.queue.lock().unwrap().poll(self.inner, self.total);
        self.inner.log(msg)
    }
}

/// One codebook's pick: greedy, or top-k softmax at `temperature`.
fn sample_row(row: &[f32], params: &SampleParams, rng: &mut Rng) -> i32 {
    if params.temperature <= GREEDY_TEMPERATURE {
        return argmax(row) as i32;
    }
    let k = params.top_k.min(row.len());
    let mut cand: Vec<(f32, usize)> = row.iter().copied().zip(0..).collect();
    cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    cand.truncate(k);
    let max = cand[0].0;
    let weights: Vec<f64> = cand
        .iter()
        .map(|(v, _)| (((v - max) as f64) / params.temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let r = rng.next_f64() * total;
    let mut cum = 0.0;
    for (i, w) in weights.iter().enumerate() {
        cum += w;
        if r <= cum {
            return cand[i].1 as i32;
        }
    }
    cand[k - 1].1 as i32
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// SplitMix64: tiny, dependency-free, reproducible per seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 8;

    fn row(seed: i32) -> Vec<i32> {
        (0..N as i32).map(|c| (seed + c * 7) % 1000).collect()
    }

    #[test]
    fn early_steps_force_the_late_codebooks_to_boc() {
        let mut state = StreamState::default();
        let mut seen = Vec::new();
        for step in 0..N {
            let mut codes = row(step as i32);
            state.apply(&mut codes, N);
            seen.push(codes);
        }
        // Step k keeps codebooks 0..=k and forces the rest to BOC(1024).
        for (step, codes) in seen.iter().enumerate() {
            for c in 0..N {
                let expected = if c <= step { (step as i32 + c as i32 * 7) % 1000 } else { BOC };
                assert_eq!(codes[c], expected, "step {step} codebook {c}");
            }
        }
        assert_eq!(state.forced, N);
        assert_eq!(state.countdown, None);
    }

    #[test]
    fn eoc_counts_down_for_six_steps_and_then_finishes() {
        let mut state = StreamState { forced: N, countdown: None };
        let mut codes: Vec<i32> = vec![EOC; N];
        state.apply(&mut codes, N);
        assert_eq!(state.countdown, Some(N - 2));
        assert!(!state.finished());
        for left in (0..N - 2).rev() {
            state.apply(&mut codes, N);
            assert_eq!(state.countdown, Some(left));
            assert_eq!(state.finished(), left == 0);
        }
    }

    #[test]
    fn two_codebooks_stop_immediately_on_eoc() {
        let mut state = StreamState { forced: 2, countdown: None };
        let mut codes = vec![EOC; 2];
        state.apply(&mut codes, 2);
        assert!(state.finished());
    }

    #[test]
    fn greedy_is_the_argmax_and_sampling_is_seed_reproducible() {
        let mut logits = vec![-1f32; 1026];
        logits[7] = 5.0;
        let greedy = SampleParams { temperature: 0.0, ..SampleParams::default() };
        assert_eq!(sample_row(&logits, &greedy, &mut Rng::new(1)), 7);

        let sampled = SampleParams { temperature: 1.0, top_k: 3, ..SampleParams::default() };
        let draw = |seed: u64| {
            let mut rng = Rng::new(seed);
            (0..50).map(|_| sample_row(&logits, &sampled, &mut rng)).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        // The clear maximum dominates every draw.
        assert!(draw(42).iter().filter(|&&c| c == 7).count() >= 40);
    }

    #[test]
    fn delayed_rows_round_trip_through_apply() {
        let codes = row(3);
        let delayed = crate::delayed::apply(&codes, 1, N);
        let (back, frames) = restore(&delayed, N);
        assert_eq!(frames, 1);
        assert_eq!(back, codes);
    }
}
