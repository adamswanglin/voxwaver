//! Reference-audio encoder: mono 24 kHz PCM → RVQ codes for the prompt's
//! Reference Audio slot.
//!
//! Mirrors the reference `encode()` path: the audio is resampled 24 → 16 kHz
//! with 160 zero samples on each side, and drives the WavLM-style semantic
//! branch (7-conv feature extractor → feature projection → positional conv
//! embedding → 12 transformer layers → mean of the layer outputs → keep every
//! other frame → semantic conv encoder), while the untouched 24 kHz audio
//! drives the DAC acoustic encoder. The 768- and 256-channel streams are
//! concatenated, fused by `codec.fc`, and quantized by the 8 RVQ codebooks in
//! order (nearest codebook entry in `project_in` space, residual minus
//! `project_out`).
//!
//! GELU is the tanh approximation (matching the reference implementation's
//! `ggml_gelu`, not the exact erf form the HF model uses).

use anyhow::{anyhow, bail, ensure, Result};
use candle_core::Tensor;

use super::ops::{conv1d_f16, conv1d_strided_f16, layer_norm_last, norm_over_time, res_unit, snake};
use super::resample::resample_polyphase;
use crate::backbone::ReferenceCodes;
use crate::config::{HiggsConfig, HOP_LENGTH};
use crate::weights::{Conv1d, SemConv, SemLayer, Weights, PCE_IN_GROUPS, PCE_KERNEL};

const AUDIO_RATE: u32 = 24_000;
const SEM_RATE: u32 = 16_000;
/// `pad(160, 160)` on the 16 kHz audio before the feature extractor.
const SEM_PAD: usize = 160;
const FE_STRIDE: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];
const PCE_GROUPS: usize = HiggsConfig::SEM_DIM / PCE_IN_GROUPS;
const SEM_HEADS: usize = 12;
const SEM_HEAD_DIM: usize = HiggsConfig::SEM_DIM / SEM_HEADS;
/// Strided acoustic-encoder convs: padding is `ceil(stride / 2)`.
const AC_PAD: [usize; 5] = [4, 3, 2, 1, 2];
const NORM_EPS: f64 = 1e-5;

/// RVQ codes of a reference clip, frame-major `[frames × n_codebooks]`.
#[derive(Debug)]
pub struct EncodedReference {
    pub codes: Vec<i32>,
    pub frames: usize,
}

impl EncodedReference {
    pub fn reference(&self) -> ReferenceCodes<'_> {
        ReferenceCodes { codes: &self.codes, frames: self.frames }
    }
}

impl Weights {
    /// Encode mono 24 kHz PCM into Reference Codes.
    pub fn encode_reference(&self, pcm_24k: &[f32]) -> Result<EncodedReference> {
        ensure!(!pcm_24k.is_empty(), "reference audio is empty");
        // Below one hop the decaying conv stacks run out of frames; the
        // reference engine simply asserts, so reject it up front.
        ensure!(
            pcm_24k.len() >= HOP_LENGTH,
            "reference audio is too short to encode: {} samples, need at least {HOP_LENGTH}",
            pcm_24k.len()
        );
        let sem = self.encode_semantic(pcm_24k)?; // [T_sem, 768]
        let t_sem = sem.dim(0)?;

        // The two branches land on the same frame count up to one frame; the
        // reference pads half a hop on each side of the acoustic input in that
        // case, which adds exactly the missing frame.
        let t_ac_pred = acoustic_frames(pcm_24k.len());
        ensure!(t_sem > 0 && t_ac_pred > 0, "reference audio is too short to encode: {} samples", pcm_24k.len());
        let padded;
        let pcm = if t_sem == t_ac_pred {
            pcm_24k
        } else {
            ensure!(
                t_sem == t_ac_pred + 1,
                "reference audio of {} samples encodes to {t_sem} semantic but {t_ac_pred} acoustic frames; the clip is too short",
                pcm_24k.len()
            );
            padded = pad_half_hop(pcm_24k);
            padded.as_slice()
        };
        let ac = self.encode_acoustic(pcm)?; // [T_ac, 256]
        let t_ac = ac.dim(0)?;
        ensure!(t_ac == t_sem, "acoustic branch produced {t_ac} frames, semantic {t_sem}");

        let combined = Tensor::cat(&[&ac, &sem], 1)?.contiguous()?; // [T, 1024]
        let fused = self.codec.fc.forward(&combined)?;
        self.rvq_encode(&fused, t_sem)
    }

    /// WavLM-style semantic branch: 16 kHz audio → `[ceil(T_fe / 2), 768]`.
    fn encode_semantic(&self, pcm_24k: &[f32]) -> Result<Tensor> {
        let sem16 = resample_polyphase(pcm_24k, AUDIO_RATE, SEM_RATE);
        if sem16.is_empty() {
            bail!("reference audio is empty after resampling");
        }
        let mut input = vec![0f32; SEM_PAD];
        input.extend_from_slice(&sem16);
        input.resize(input.len() + SEM_PAD, 0.0);

        let sem = &self.codec.sem;
        let mut x = Tensor::from_vec(input, (1, 1, sem16.len() + 2 * SEM_PAD), &self.device)?;
        for (i, layer) in sem.fe.iter().enumerate() {
            x = conv1d_strided_f16(&x, &layer.conv, 0, FE_STRIDE[i])?;
            if let Some(ln) = &layer.ln {
                x = norm_over_time(&x, ln, NORM_EPS)?; // GroupNorm(C) over time
            }
            x = x.gelu()?;
        }
        let x = x.squeeze(0)?.transpose(0, 1)?.contiguous()?; // [T_fe, 512]
        let fe_frames = x.dim(0)?;
        ensure!(fe_frames > 0, "reference audio is too short: feature extractor produced no frames");

        let x = layer_norm_last(&x, &sem.fp_ln, NORM_EPS)?;
        let x = sem.fp_projection.forward(&x)?; // [T_fe, 768]
        let x = self.positional_conv(&x)?;
        let x = wavlm_mean(&x, &sem.enc)?; // [ceil(T/2), 768]
        let x = conv_encoder(&x, &self.codec.enc_sem)?;
        Ok(x)
    }

    /// Positional conv embedding: grouped conv (16 groups × 48 channels,
    /// kernel 128, padding 64) with weight-norm folded in, GELU, residual, LN.
    ///
    /// Kernel and padding are even, so the conv yields `T + 1` frames; the
    /// reference keeps the first `T` of them (`im2col` view in the C++
    /// implementation).
    fn positional_conv(&self, x: &Tensor) -> Result<Tensor> {
        let sem = &self.codec.sem;
        let frames = x.dim(0)?;
        let w = pce_weight(&sem.pce_orig0, &sem.pce_orig1)?; // [768, 48, 128]
        let xc = x.transpose(0, 1)?.contiguous()?.unsqueeze(0)?; // [1, 768, T]
        let y = xc.conv1d(&w, PCE_KERNEL / 2, 1, 1, PCE_GROUPS)?;
        let y = y.narrow(2, 0, frames)?;
        let y = y.broadcast_add(&sem.pce_bias.reshape((1, (), 1))?)?.gelu()?;
        let y = y.squeeze(0)?.transpose(0, 1)?.contiguous()?; // [T, 768]
        let x = x.broadcast_add(&y)?;
        layer_norm_last(&x, &sem.encoder_ln, NORM_EPS)
    }

    /// DAC acoustic encoder: 24 kHz PCM → `[T, 256]`.
    fn encode_acoustic(&self, pcm: &[f32]) -> Result<Tensor> {
        let ac = &self.codec.ac_enc;
        let mut x = Tensor::from_vec(pcm.to_vec(), (1, 1, pcm.len()), &self.device)?;
        x = conv1d_f16(&x, &ac.conv1, 3, 1)?;
        for (b, block) in ac.blocks.iter().enumerate() {
            for (r, unit) in block.res.iter().enumerate() {
                x = res_unit(&x, unit, 3usize.pow(r as u32), true)?;
            }
            x = snake(&x, &block.snake.alpha)?;
            x = conv1d_strided_f16(&x, &block.conv, AC_PAD[b], HiggsConfig::AC_STRIDE[b])?;
        }
        x = snake(&x, &ac.snake1.alpha)?;
        x = conv1d_f16(&x, &ac.conv2, 1, 1)?;
        Ok(x.squeeze(0)?.transpose(0, 1)?.contiguous()?) // [T, 256]
    }

    /// Quantize `[T, 1024]` fused features with the RVQ codebooks in order.
    fn rvq_encode(&self, fused: &Tensor, frames: usize) -> Result<EncodedReference> {
        let n = self.config.n_codebooks;
        let mut residual = fused.contiguous()?;
        let mut codes = vec![0i32; frames * n];
        for (q, quant) in self.codec.decoder.quant.iter().enumerate() {
            let z = quant.project_in.forward(&residual)?; // [T, 64]
            let cb = &quant.codebook; // [1024, 64]
            // Nearest entry in squared error, expanded:
            //     -||z−e||² = 2·z·e − ||z||² − ||e||², maximised per row.
            let dot = z.matmul(&cb.t()?.contiguous()?)?; // [T, 1024]
            let z2 = z.sqr()?.sum_keepdim(1)?; // [T, 1]
            let e2 = cb.sqr()?.sum_keepdim(1)?.t()?.contiguous()?; // [1, 1024]
            let score = dot.affine(2.0, 0.0)?.broadcast_sub(&z2)?.broadcast_sub(&e2)?;
            let ids = score.argmax(1)?.to_vec1::<u32>()?;
            ensure!(ids.len() == frames, "codebook {q}: {} ids for {frames} frames", ids.len());
            for (t, id) in ids.iter().enumerate() {
                codes[t * n + q] = *id as i32;
            }
            let ids = Tensor::new(ids.as_slice(), &self.device)?;
            let embed = cb.index_select(&ids, 0)?; // [T, 64]
            let projected = quant.project_out.forward(&embed)?; // [T, 1024]
            residual = residual.broadcast_sub(&projected)?;
        }
        Ok(EncodedReference { codes, frames })
    }
}

/// Fold the positional conv embedding's weight norm (`g · v / ‖v‖`, norm per
/// kernel position over all in/out channels) into `(OC, Cg, K)`.
fn pce_weight(gain: &Tensor, v: &Tensor) -> Result<Tensor> {
    let norm = v.sqr()?.sum(0)?.sum(0)?.sqrt()?; // [K]
    let scale = gain.div(&norm)?;
    Ok(v.broadcast_mul(&scale.reshape((1, 1, ()))?)?)
}

/// Run the 12 WavLM layers, average every layer output, keep even frames.
fn wavlm_mean(x: &Tensor, layers: &[SemLayer]) -> Result<Tensor> {
    let mut state = x.clone();
    let mut sum: Option<Tensor> = None;
    for layer in layers {
        state = sem_layer(&state, layer)?;
        sum = Some(match sum {
            None => state.clone(),
            Some(acc) => acc.add(&state)?,
        });
    }
    let sum = sum.ok_or_else(|| anyhow!("semantic model has no encoder layers"))?;
    let mean = (sum / layers.len() as f64)?;
    let frames = mean.dim(0)?;
    let keep = frames.div_ceil(2);
    let idx: Vec<u32> = (0..keep).map(|i| (2 * i) as u32).collect();
    let idx = Tensor::new(idx.as_slice(), &mean.device())?;
    Ok(mean.index_select(&idx, 0)?)
}

/// One post-norm WavLM layer: attention → `ln(residual)`, FFN → `fin_ln(residual)`.
fn sem_layer(x: &Tensor, layer: &SemLayer) -> Result<Tensor> {
    let t = x.dim(0)?;
    let heads = |y: Tensor| -> Result<Tensor> {
        Ok(y.reshape((t, SEM_HEADS, SEM_HEAD_DIM))?.transpose(0, 1)?.contiguous()?)
    };
    let q = heads(layer.attn_q.forward(x)?)?; // [H, T, D]
    let k = heads(layer.attn_k.forward(x)?)?;
    let v = heads(layer.attn_v.forward(x)?)?;
    let attn = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
    let attn = candle_nn::ops::softmax_last_dim(&attn.affine(1.0 / (SEM_HEAD_DIM as f64).sqrt(), 0.0)?)?;
    let ctx = attn.matmul(&v)?; // [H, T, D]
    let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((t, HiggsConfig::SEM_DIM))?;
    let attn = layer.attn_out.forward(&ctx)?;
    let h = layer_norm_last(&x.add(&attn)?, &layer.ln, NORM_EPS)?;
    let ffn = layer.ffn1.forward(&h)?.gelu()?;
    let ffn = layer.ffn2.forward(&ffn)?;
    layer_norm_last(&h.add(&ffn)?, &layer.fin_ln, NORM_EPS)
}

/// Semantic conv encoder: conv → 2 × (2 residual units → conv) on `[T, 768]`.
fn conv_encoder(x: &Tensor, encoder: &SemConv) -> Result<Tensor> {
    let mut h = conv_frames(x, &encoder.convs[0])?;
    for block in &encoder.blocks {
        for (conv1, conv2) in &block.ru {
            let input = conv_frames(&h.elu(1.0)?, conv1)?;
            let y = conv_frames(&input.elu(1.0)?, conv2)?;
            h = h.add(&y)?;
        }
        h = conv_frames(&h, &block.conv)?;
    }
    Ok(h)
}

/// Conv1d over frame-major `[T, C]` with symmetric kernel/2 padding.
fn conv_frames(x: &Tensor, conv: &Conv1d) -> Result<Tensor> {
    let kernel = conv.w.dims()[2];
    let x = x.transpose(0, 1)?.contiguous()?.unsqueeze(0)?; // [1, C, T]
    let y = conv1d_f16(&x, conv, kernel / 2, 1)?;
    Ok(y.squeeze(0)?.transpose(0, 1)?.contiguous()?)
}

/// Output frames of the acoustic encoder for `n` samples (before the
/// half-hop pad). Mirrors ggml's `ggml_calc_conv_output_size`:
/// `(in + 2p - (k - 1) - 1) / s + 1` with truncating division, and the oracle
/// aborts when a stage's width is not positive.
fn acoustic_frames(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut t = n as isize; // conv1: k 7, p 3, s 1
    for (k, s, p) in [
        (16isize, 8isize, 4isize),
        (10, 5, 3),
        (8, 4, 2),
        (4, 2, 1),
        (6, 3, 2),
    ] {
        t = (t + 2 * p - (k - 1) - 1) / s + 1;
        if t <= 0 {
            return 0;
        }
    }
    // conv2: k 3, p 1, s 1 (length preserved)
    t as usize
}

fn pad_half_hop(pcm: &[f32]) -> Vec<f32> {
    let pad = HOP_LENGTH / 2;
    let mut out = vec![0f32; pad];
    out.extend_from_slice(pcm);
    out.resize(out.len() + pad, 0.0);
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acoustic_frame_prediction_matches_the_conv_chain() {
        // One second of audio encodes to exactly one frame per 960 samples.
        assert_eq!(acoustic_frames(24_000), 25);
        assert_eq!(acoustic_frames(116_160), 121);
        assert_eq!(acoustic_frames(480), 1);
        // ggml truncates the negative numerator towards zero, so anything
        // non-empty still yields one frame (heavily zero-padded).
        assert_eq!(acoustic_frames(100), 1);
        assert_eq!(acoustic_frames(0), 0);
    }
}
