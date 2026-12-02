//! Tensor ops shared by the codec's conv stacks (acoustic decoder and the
//! reference encoder's semantic branch).

use anyhow::Result;
use candle_core::{D, Tensor};

use crate::weights::{Conv1d, LayerNorm, ResUnit};

const SNAKE_EPS: f64 = 1e-9;

/// `x + sin²(α·x) / (α + 1e-9)`, α per channel; `x` is `[B, C, T]`.
pub(crate) fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let alpha = alpha.reshape((1, (), 1))?;
    let inner = x.broadcast_mul(&alpha)?.sin()?;
    let denom = alpha.affine(1.0, SNAKE_EPS)?;
    Ok(x.broadcast_add(&inner.sqr()?.broadcast_div(&denom)?)?)
}

pub(crate) fn conv1d(x: &Tensor, conv: &Conv1d, padding: usize, dilation: usize) -> Result<Tensor> {
    let y = x.conv1d(&conv.w, padding, 1, dilation, 1)?;
    add_bias(y, conv.b.as_ref())
}

/// [`conv1d`] for convs whose GGUF weights are F16: the reference engine's
/// f16 matmul rounds the activations to F16 before the F32 accumulation.
pub(crate) fn conv1d_f16(x: &Tensor, conv: &Conv1d, padding: usize, dilation: usize) -> Result<Tensor> {
    conv1d(&round_f16(x)?, conv, padding, dilation)
}

/// Like [`conv1d_f16`], with `stride > 1`.
pub(crate) fn conv1d_strided_f16(y: &Tensor, conv: &Conv1d, padding: usize, stride: usize) -> Result<Tensor> {
    conv1d_strided(&round_f16(y)?, conv, padding, stride)
}

fn round_f16(x: &Tensor) -> Result<Tensor> {
    Ok(x.to_dtype(candle_core::DType::F16)?.to_dtype(candle_core::DType::F32)?)
}

/// Like [`conv1d`], with `stride > 1` (the encoder's downsampling convs).
pub(crate) fn conv1d_strided(y: &Tensor, conv: &Conv1d, padding: usize, stride: usize) -> Result<Tensor> {
    let y = y.conv1d(&conv.w, padding, stride, 1, 1)?;
    add_bias(y, conv.b.as_ref())
}

pub(crate) fn add_bias(y: Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    match bias {
        Some(bias) => Ok(y.broadcast_add(&bias.reshape((1, (), 1))?)?),
        None => Ok(y),
    }
}

/// `x + conv2(Snake2(conv1(Snake1(x))))` at the given dilation (k=7/p=3·dil,
/// then k=1/p=0, so the length is unchanged).
pub(crate) fn res_unit(x: &Tensor, unit: &ResUnit, dilation: usize, f16_acts: bool) -> Result<Tensor> {
    let y = snake(x, &unit.snake1.alpha)?;
    let y = if f16_acts {
        conv1d_f16(&y, &unit.conv1, 3 * dilation, dilation)?
    } else {
        conv1d(&y, &unit.conv1, 3 * dilation, dilation)?
    };
    let y = snake(&y, &unit.snake2.alpha)?;
    let y = if f16_acts {
        conv1d_f16(&y, &unit.conv2, 0, 1)?
    } else {
        conv1d(&y, &unit.conv2, 0, 1)?
    };
    Ok(x.broadcast_add(&y)?)
}

/// LayerNorm over the last (channel) dim, with the affine pair from `ln`.
pub(crate) fn layer_norm_last(x: &Tensor, ln: &LayerNorm, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let y = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    Ok(y.broadcast_mul(&ln.w)?.broadcast_add(&ln.b)?)
}

/// LayerNorm over time (dim 2 of `[B, C, T]`) with per-channel affine — the
/// WavLM feature extractor's `GroupNorm(num_groups = C)`.
pub(crate) fn norm_over_time(x: &Tensor, ln: &LayerNorm, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(2)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(2)?;
    let y = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    let w = ln.w.reshape((1, (), 1))?;
    let b = ln.b.reshape((1, (), 1))?;
    Ok(y.broadcast_mul(&w)?.broadcast_add(&b)?)
}
