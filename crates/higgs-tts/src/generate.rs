//! Delayed-Stream generation: sample eight codes per step, force BOC into
//! the codebooks that have not started yet, stop six steps after EOC on
//! codebook 0, then realign the steps into Audio Frames.

use anyhow::{bail, ensure, Result};

use crate::backbone::ReferenceCodes;
use crate::delayed::{restore, BOC, EOC};
use crate::weights::Weights;
use tts_common::{CancelFlag, Progress, ProgressSink};

/// Temperatures at or below this decode greedily (no sampling).
pub const GREEDY_TEMPERATURE: f64 = 1e-5;
/// Silence floor for the trailing trim, as in the reference CLI.
pub const TRIM_DB: f32 = -100.0;

/// Official sampling defaults.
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
        let n = self.config.n_codebooks;
        ensure!(params.max_new_tokens > 0, "max_new_tokens must be positive");
        ensure!(params.top_k > 0, "top_k must be positive");
        let max_ctx = prompt.len() + params.max_new_tokens;
        ensure!(max_ctx <= self.config.max_pos, "prompt + max_new_tokens exceed the model context");

        sink.progress(Progress::Prefill { chunk: 1, total: 1, tokens: prompt.len() });
        let mut cache = crate::KvCache::new(&self.config, max_ctx, &self.device)?;
        let mut logits = self.prefill(prompt, reference, &mut cache)?;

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
            logits = self.step(&codes, &mut cache)?;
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

    /// `generate` + Acoustic Decoder + trailing-silence trim: the PCM the app plays.
    pub fn synthesize(
        &self,
        prompt: &[i32],
        reference: Option<ReferenceCodes<'_>>,
        params: &SampleParams,
        cancel: &CancelFlag,
        sink: &dyn ProgressSink,
    ) -> Result<Vec<f32>> {
        let generated = self.generate(prompt, reference, params, cancel, sink)?;
        if cancel.is_cancelled() {
            bail!("cancelled");
        }
        self.decode_generated(&generated, sink)
    }

    /// Acoustic decoding of a finished Generation, with the trailing-silence trim.
    pub fn decode_generated(&self, generated: &Generated, sink: &dyn ProgressSink) -> Result<Vec<f32>> {
        sink.progress(Progress::Decoding { chunk: 1, total: 1, frames_total: generated.frames });
        let mut pcm = self.decode_acoustic(&generated.codes, generated.frames)?;
        trim_trailing_silence(&mut pcm, TRIM_DB);
        sink.progress(Progress::Done {
            frames: generated.frames,
            seconds: pcm.len() as f32 / self.config.sample_rate as f32,
        });
        Ok(pcm)
    }
}

/// Drop trailing near-silence, keeping up to 20 ms of it as a soft tail.
pub fn trim_trailing_silence(pcm: &mut Vec<f32>, db_threshold: f32) {
    let threshold = 10f32.powf(db_threshold / 20.0);
    let n = pcm.len();
    let mut cut = n;
    while cut > 0 && pcm[cut - 1].abs() < threshold {
        cut -= 1;
    }
    if cut < n {
        cut = (cut + 480).min(n);
        pcm.truncate(cut);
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
    fn trim_keeps_a_twenty_millisecond_tail() {
        let mut pcm = vec![0.5f32; 1000];
        pcm.extend(vec![0.0f32; 5000]);
        trim_trailing_silence(&mut pcm, TRIM_DB);
        assert_eq!(pcm.len(), 1000 + 480);
        // Cutting into nothing leaves at most the 20 ms tail: a fully silent
        // clip is unchanged (the reference clamps `cut` at 0, then keeps 480).
        let mut silent = vec![0.0f32; 100];
        trim_trailing_silence(&mut silent, TRIM_DB);
        assert_eq!(silent.len(), 100);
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
