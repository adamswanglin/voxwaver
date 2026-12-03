//! Acoustic decoder: RVQ code indices → 24 kHz waveform, fp32.
//!
//! BigVGAN-style stack: `fc2` → conv1 (k7) → 5 × [Snake → transposed conv →
//! 3 residual units (dilations 1/3/9)] → Snake → conv2 (k7) → tanh.
//! Each block's transposed conv has kernel `2·stride`, so every frame
//! expands by `stride` samples; the strides multiply to 960 samples/frame.
//!
//! File naming quirk: the Snake after conv1 is block 0's input Snake
//! (`ac_dec.block.0.snake1.alpha`), and the final 32-channel Snake is
//! `ac_dec.snake1.alpha`.

use anyhow::{anyhow, bail, Result};
use candle_core::Tensor;
use tts_common::CancelFlag;

use super::ops::{add_bias, conv1d, res_unit, snake};
use crate::config::{HiggsConfig, HOP_LENGTH};
use crate::weights::{AcDecBlock, ConvT1d, Decoder, Weights};

impl Weights {
    /// Acoustic decoding on the model device; see [`Decoder::decode`]. The
    /// pipeline (`decode_generated`) prefers the CPU copy when there is one.
    pub fn decode_acoustic(&self, codes: &[i32], frames: usize) -> Result<Vec<f32>> {
        self.codec.decoder.decode(codes, frames, None)
    }
}

impl Decoder {
    /// Decode interleaved code indices (`codes[t * n + c]`, `n` codebooks)
    /// to `frames * HOP_LENGTH` samples at 24 kHz, each in [-1, 1]. Stops
    /// with "cancelled" before the next residual unit once `cancel` (if
    /// given) is set.
    ///
    /// Ids outside a codebook's range (BOC/EOC = 1024/1025, delay-pattern
    /// leftovers) decode as entry 0.
    pub fn decode(&self, codes: &[i32], frames: usize, cancel: Option<&CancelFlag>) -> Result<Vec<f32>> {
        let n = self.n_codebooks;
        if frames == 0 {
            bail!("decode: no frames");
        }
        if codes.len() != frames * n {
            bail!(
                "decode: {} codes, expected {frames} frames × {n} codebooks",
                codes.len()
            );
        }

        let quantized = self.dequantize(codes, frames)?; // [T, 1024]
        let x = self.fc2.forward(&quantized)?; // [T, 256]
        let mut x = x.transpose(0, 1)?.unsqueeze(0)?.contiguous()?; // [1, 256, T]

        let ac = &self.ac_dec;
        x = conv1d(&x, &ac.conv1, 3, 1)?;
        for (b, block) in ac.blocks.iter().enumerate() {
            x = decode_block(&x, block, HiggsConfig::AC_STRIDE[b], cancel)?;
        }
        x = snake(&x, &ac.snake1.alpha)?;
        x = conv1d(&x, &ac.conv2, 3, 1)?;
        let pcm = x.tanh()?;

        let expected = frames * HOP_LENGTH;
        if pcm.elem_count() != expected {
            bail!(
                "decode: {} samples for {frames} frames, expected {expected}",
                pcm.elem_count()
            );
        }
        Ok(pcm.flatten_all()?.to_vec1()?)
    }

    /// Sum of `project_out(embed(code))` over the codebooks — no
    /// normalization, matching the reference decoder.
    fn dequantize(&self, codes: &[i32], frames: usize) -> Result<Tensor> {
        let n = self.n_codebooks;
        let mut acc: Option<Tensor> = None;
        for (c, quant) in self.quant.iter().enumerate() {
            let entries = quant.codebook.dims()[0];
            let ids: Vec<u32> = (0..frames)
                .map(|t| match codes[t * n + c] {
                    id if id >= 0 && (id as usize) < entries => id as u32,
                    _ => 0,
                })
                .collect();
            let ids = Tensor::new(ids.as_slice(), &self.device)?;
            let embed = quant.codebook.index_select(&ids, 0)?; // [T, 64]
            let projected = quant.project_out.forward(&embed)?; // [T, 1024]
            acc = Some(match acc {
                None => projected,
                Some(sum) => sum.add(&projected)?,
            });
        }
        acc.ok_or_else(|| anyhow!("codec has no quantizers"))
    }
}

fn decode_block(x: &Tensor, block: &AcDecBlock, stride: usize, cancel: Option<&CancelFlag>) -> Result<Tensor> {
    let mut y = snake(x, &block.snake.alpha)?;
    y = conv_transposed(&y, &block.conv_t, stride)?;
    for (unit, res) in block.res.iter().enumerate() {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            bail!("cancelled");
        }
        y = res_unit(&y, res, 3usize.pow(unit as u32), false)?;
    }
    Ok(y)
}

/// DAC transposed conv: kernel `2·stride`, symmetric padding `ceil(s/2)`,
/// `output_padding = s % 2`, so the output is exactly `stride ×` the input.
fn conv_transposed(x: &Tensor, conv: &ConvT1d, stride: usize) -> Result<Tensor> {
    let y = x.conv_transpose1d(&conv.w, (stride + 1) / 2, stride % 2, stride, 1, 1)?;
    add_bias(y, conv.b.as_ref())
}
