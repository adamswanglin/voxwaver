//! Weight organization: the typed structures the engine computes with, the
//! plan that maps every GGUF tensor name onto a slot (and storage layout) of
//! those structures, and the loader.
//!
//! GGUF storage conventions of the Higgs converter (verified against the
//! Q4_K file, see `tests/fixtures`):
//! - linear weights `[out, in]` (candle dims), Q4_K / Q4_0 / F16 → `QMatMul`
//! - embedding tables `[rows, d_model]` kept quantized (`QTensor::embedding`)
//! - conv1d weights `(OC, IC, K)` as-is, F16; the decoder's `conv2` has its
//!   singleton output channel squeezed off (`(IC, K)`)
//! - transposed-conv weights stored `[IC, OC, K]` reshaped to `[IC, K·OC]`
//!   and transposed, i.e. `[K·OC, IC]`, F32
//! - norms, biases, snake alphas: 1-D F32

use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file::{Content, TensorInfo};
use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;
use tts_common::{Progress, ProgressSink};

use crate::config::HiggsConfig;

/// Kernel of the semantic model's positional conv embedding; `orig1` is
/// `(SEM_DIM, PCE_IN_GROUPS, PCE_KERNEL)`, `orig0` the per-kernel gain.
pub const PCE_KERNEL: usize = 128;
pub const PCE_IN_GROUPS: usize = 48;

const LAYER_PARTS: [&str; 11] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

const SEM_LAYER_PARTS: [&str; 16] = [
    "ln.weight",
    "ln.bias",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_out.weight",
    "attn_out.bias",
    "ffn1.weight",
    "ffn1.bias",
    "ffn2.weight",
    "ffn2.bias",
    "fin_ln.weight",
    "fin_ln.bias",
];

// ---- plan: name -> slot + layout ------------------------------------------------

/// How a tensor's GGUF storage maps onto the engine tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// `[out, in]` linear weight kept quantized (`QMatMul`).
    QuantizedLinear,
    /// `[rows, d_model]` embedding table kept quantized (`QTensor::embedding`).
    QuantizedEmbedding,
    /// Stored as-is (any rank), dequantized to F32.
    Plain,
    /// Transposed-conv weight stored `[K·OC, IC]`; the loader transposes and
    /// reshapes it to `(IC, OC, K)`.
    ConvTranspose,
    /// `(IC, K)` conv1d weight whose singleton output channel was squeezed
    /// off; the loader restores `(1, IC, K)`.
    Conv1dSqueezedOut,
}

/// Where a tensor lives in [`Weights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    TokenEmbd,
    Output,
    OutputNorm,
    FusedEmbed,
    FusedHead,
    Layer(usize, LayerSlot),
    Codec(CodecSlot),
    /// Training-time state of the VQ codebooks; never read.
    Ignored,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerSlot {
    AttnNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnQNorm,
    AttnKNorm,
    AttnOutput,
    FfnNorm,
    FfnGate,
    FfnUp,
    FfnDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecSlot {
    FcWeight,
    FcBias,
    Fc1Weight,
    Fc1Bias,
    Fc2Weight,
    Fc2Bias,
    QuantProjectInWeight(usize),
    QuantProjectInBias(usize),
    QuantProjectOutWeight(usize),
    QuantProjectOutBias(usize),
    /// VQ codebook k: `(codec_vocab_size, QUANT_DIM)`.
    QuantCodebook(usize),
    AcDecConv1Weight,
    AcDecConv1Bias,
    AcDecConv2Weight,
    AcDecConv2Bias,
    AcDecSnake1Alpha,
    AcEncConv1Weight,
    AcEncConv1Bias,
    AcEncConv2Weight,
    AcEncConv2Bias,
    AcEncSnake1Alpha,
    AcDecBlock(usize, DecBlockSlot),
    AcEncBlock(usize, EncBlockSlot),
    SemEncoderLnWeight,
    SemEncoderLnBias,
    SemPceBias,
    SemPceOrig0,
    SemPceOrig1,
    SemFeConv(usize),
    SemFeLnWeight,
    SemFeLnBias,
    SemFpLnWeight,
    SemFpLnBias,
    SemFpProjectionWeight,
    SemFpProjectionBias,
    SemMaskedSpecEmbed,
    SemEnc(usize, SemEncSlot),
    EncSemConv,
    EncSemBlock(usize, SemConvBlockSlot),
    DecSemConv1,
    DecSemConv2,
    DecSemBlock(usize, SemConvBlockSlot),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecBlockSlot {
    ConvTWeight,
    ConvTBias,
    SnakeAlpha,
    Res(usize, ResSlot),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EncBlockSlot {
    ConvWeight,
    ConvBias,
    SnakeAlpha,
    Res(usize, ResSlot),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResSlot {
    Conv1Weight,
    Conv1Bias,
    Conv2Weight,
    Conv2Bias,
    Snake1Alpha,
    Snake2Alpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SemEncSlot {
    LnWeight,
    LnBias,
    AttnQWeight,
    AttnQBias,
    AttnKWeight,
    AttnKBias,
    AttnVWeight,
    AttnVBias,
    AttnOutWeight,
    AttnOutBias,
    Ffn1Weight,
    Ffn1Bias,
    Ffn2Weight,
    Ffn2Bias,
    FinLnWeight,
    FinLnBias,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SemConvBlockSlot {
    ConvWeight,
    ConvBias,
    Ru1Conv1,
    Ru1Conv2,
    Ru2Conv1,
    Ru2Conv2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlan {
    pub name: String,
    pub slot: Slot,
    pub layout: Layout,
    /// candle dims of the engine tensor, i.e. after the layout transform.
    pub shape: Vec<usize>,
}

impl TensorPlan {
    /// candle dims of the tensor as stored in the GGUF, i.e. before the
    /// layout transform.
    pub fn raw_shape(&self) -> Vec<usize> {
        match self.layout {
            Layout::ConvTranspose => {
                let [ic, oc, k] = [self.shape[0], self.shape[1], self.shape[2]];
                vec![oc * k, ic]
            }
            Layout::Conv1dSqueezedOut => self.shape[1..].to_vec(),
            _ => self.shape.clone(),
        }
    }
}

fn plan_of(name: &str, slot: Slot, layout: Layout, shape: Vec<usize>) -> TensorPlan {
    TensorPlan { name: name.to_string(), slot, layout, shape }
}

fn idx(s: &str, name: &str) -> Result<usize> {
    s.parse().with_context(|| format!("bad index {s:?} in tensor name {name:?}"))
}

/// Resolve one GGUF tensor name against the architecture `cfg` describes.
pub fn classify(cfg: &HiggsConfig, name: &str) -> Result<TensorPlan> {
    use CodecSlot as C;
    use Layout::*;
    use Slot::*;
    let seg: Vec<&str> = name.split('.').collect();
    let (kind, path) = seg.split_last().context("empty tensor name")?;
    // linear / conv1d "weight"+"bias" pair sharing one prefix; the bias has
    // the weight's output width.
    let wb = |weight: Slot, bias: Slot, w_shape: Vec<usize>, layout: Layout| -> Result<TensorPlan> {
        match *kind {
            "weight" => Ok(plan_of(name, weight, layout, w_shape)),
            "bias" => Ok(plan_of(name, bias, Plain, vec![w_shape[0]])),
            _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
        }
    };
    let emb = |slot: Slot, shape: Vec<usize>| -> Result<TensorPlan> {
        match *kind {
            "weight" => Ok(plan_of(name, slot, QuantizedEmbedding, shape)),
            _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
        }
    };
    let d = cfg.d_model;
    let q_head = cfg.head_dim * cfg.n_heads;
    let kv_head = cfg.head_dim * cfg.n_kv_heads;
    let wide = HiggsConfig::AC_DEC_CH[0];
    let qd = HiggsConfig::QUANT_DIM;
    let sem = HiggsConfig::SEM_DIM;
    // bias-free matrix (backbone)
    let w_only = |slot: Slot, shape: Vec<usize>| -> Result<TensorPlan> {
        match *kind {
            "weight" => Ok(plan_of(name, slot, QuantizedLinear, shape)),
            _ => bail!("{name:?}: backbone projections have no bias"),
        }
    };
    match path {
        ["token_embd"] => emb(TokenEmbd, vec![cfg.vocab_size, d]),
        ["output"] => w_only(Output, vec![cfg.vocab_size, d]),
        ["output_norm"] => wb(OutputNorm, OutputNorm, vec![d], Plain),
        ["fused_embed"] => emb(FusedEmbed, vec![cfg.fused_vocab(), d]),
        ["fused_head"] => w_only(FusedHead, vec![cfg.fused_vocab(), d]),
        ["blk", i, part] => {
            let i = idx(i, name)?;
            anyhow::ensure!(i < cfg.n_layers, "layer index {i} >= n_layers {}", cfg.n_layers);
            let (slot, layout, shape) = match *part {
                "attn_norm" => (LayerSlot::AttnNorm, Plain, vec![d]),
                "attn_q" => (LayerSlot::AttnQ, QuantizedLinear, vec![q_head, d]),
                "attn_k" => (LayerSlot::AttnK, QuantizedLinear, vec![kv_head, d]),
                "attn_v" => (LayerSlot::AttnV, QuantizedLinear, vec![kv_head, d]),
                "attn_q_norm" => (LayerSlot::AttnQNorm, Plain, vec![cfg.head_dim]),
                "attn_k_norm" => (LayerSlot::AttnKNorm, Plain, vec![cfg.head_dim]),
                "attn_output" => (LayerSlot::AttnOutput, QuantizedLinear, vec![d, q_head]),
                "ffn_norm" => (LayerSlot::FfnNorm, Plain, vec![d]),
                "ffn_gate" => (LayerSlot::FfnGate, QuantizedLinear, vec![cfg.ff_dim, d]),
                "ffn_up" => (LayerSlot::FfnUp, QuantizedLinear, vec![cfg.ff_dim, d]),
                "ffn_down" => (LayerSlot::FfnDown, QuantizedLinear, vec![d, cfg.ff_dim]),
                _ => bail!("unknown layer tensor {name:?}"),
            };
            anyhow::ensure!(*kind == "weight", "{name:?}: backbone layers have no bias");
            Ok(plan_of(name, Layer(i, slot), layout, shape))
        }
        ["codec", "fc"] => wb(Codec(C::FcWeight), Codec(C::FcBias), vec![wide, wide], QuantizedLinear),
        ["codec", "fc1"] => wb(Codec(C::Fc1Weight), Codec(C::Fc1Bias), vec![sem, wide], QuantizedLinear),
        ["codec", "fc2"] => wb(
            Codec(C::Fc2Weight),
            Codec(C::Fc2Bias),
            vec![HiggsConfig::AC_COMPRESSED, wide],
            QuantizedLinear,
        ),
        ["codec", "quant", k, "project_in"] => {
            let k = idx(k, name)?;
            anyhow::ensure!(k < cfg.n_codebooks, "codebook index {k} >= {}", cfg.n_codebooks);
            wb(Codec(C::QuantProjectInWeight(k)), Codec(C::QuantProjectInBias(k)), vec![qd, wide], QuantizedLinear)
        }
        ["codec", "quant", k, "project_out"] => {
            let k = idx(k, name)?;
            anyhow::ensure!(k < cfg.n_codebooks, "codebook index {k} >= {}", cfg.n_codebooks);
            wb(Codec(C::QuantProjectOutWeight(k)), Codec(C::QuantProjectOutBias(k)), vec![wide, qd], QuantizedLinear)
        }
        ["codec", "quant", k, "codebook"] => {
            let k = idx(k, name)?;
            anyhow::ensure!(k < cfg.n_codebooks, "codebook index {k} >= {}", cfg.n_codebooks);
            // the VQ codebooks hold 1024 entries; the two extra ids of the
            // codec vocabulary are specials the head emits, not codes
            let entries = HiggsConfig::VQ_ENTRIES;
            match *kind {
                "embed" => Ok(plan_of(name, Codec(C::QuantCodebook(k)), Plain, vec![entries, qd])),
                "embed_avg" => Ok(plan_of(name, Ignored, Plain, vec![entries, qd])),
                "cluster_size" => Ok(plan_of(name, Ignored, Plain, vec![entries])),
                "inited" => Ok(plan_of(name, Ignored, Plain, vec![1])),
                _ => bail!("unknown codebook tensor {name:?}"),
            }
        }
        ["codec", "ac_dec", "conv1"] => wb(
            Codec(C::AcDecConv1Weight),
            Codec(C::AcDecConv1Bias),
            vec![HiggsConfig::AC_DEC_CH[0], HiggsConfig::AC_COMPRESSED, 7],
            Plain,
        ),
        ["codec", "ac_dec", "conv2"] => wb(
            Codec(C::AcDecConv2Weight),
            Codec(C::AcDecConv2Bias),
            vec![1, HiggsConfig::AC_DEC_CH[5], 7],
            Conv1dSqueezedOut,
        ),
        ["codec", "ac_dec", "snake1"] => match *kind {
            "alpha" => Ok(plan_of(name, Codec(C::AcDecSnake1Alpha), Plain, vec![HiggsConfig::AC_DEC_CH[5]])),
            _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
        },
        ["codec", "ac_dec", "block", b, rest @ ..] => ac_block(false, b, rest, kind, name),
        ["codec", "ac_enc", "conv1"] => wb(
            Codec(C::AcEncConv1Weight),
            Codec(C::AcEncConv1Bias),
            vec![HiggsConfig::AC_ENC_CH[0], 1, 7],
            Plain,
        ),
        ["codec", "ac_enc", "conv2"] => wb(
            Codec(C::AcEncConv2Weight),
            Codec(C::AcEncConv2Bias),
            vec![HiggsConfig::AC_COMPRESSED, HiggsConfig::AC_ENC_CH[5], 3],
            Plain,
        ),
        ["codec", "ac_enc", "snake1"] => match *kind {
            "alpha" => Ok(plan_of(name, Codec(C::AcEncSnake1Alpha), Plain, vec![HiggsConfig::AC_ENC_CH[5]])),
            _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
        },
        ["codec", "ac_enc", "block", b, rest @ ..] => ac_block(true, b, rest, kind, name),
        ["codec", "sem"] => match *kind {
            "masked_spec_embed" => Ok(plan_of(name, Codec(C::SemMaskedSpecEmbed), Plain, vec![sem])),
            _ => bail!("unknown tensor {name:?}"),
        },
        ["codec", "sem", rest @ ..] => sem_part(rest, kind, name),
        ["codec", "enc_sem", rest @ ..] => sem_conv_part(true, rest, kind, name),
        ["codec", "dec_sem", rest @ ..] => sem_conv_part(false, rest, kind, name),
        _ => bail!("unknown tensor {name:?}"),
    }
}

/// Tensors of one acoustic decoder (`dec`) or encoder block; the decoder
/// block's strided conv is transposed, the encoder's is a plain conv1d.
fn ac_block(enc: bool, b: &str, rest: &[&str], kind: &str, name: &str) -> Result<TensorPlan> {
    use CodecSlot as C;
    use Layout::*;
    use Slot::Codec;
    let b = idx(b, name)?;
    anyhow::ensure!(b < HiggsConfig::AC_BLOCKS, "acoustic block {b} out of range");
    let (ic, oc, k) = if enc {
        (HiggsConfig::AC_ENC_CH[b], HiggsConfig::AC_ENC_CH[b + 1], HiggsConfig::AC_KERNEL[b])
    } else {
        (HiggsConfig::AC_DEC_CH[b], HiggsConfig::AC_DEC_CH[b + 1], HiggsConfig::AC_KERNEL[b])
    };
    let slot = |dec: DecBlockSlot, enc_slot: EncBlockSlot| -> Slot {
        if enc {
            Codec(C::AcEncBlock(b, enc_slot))
        } else {
            Codec(C::AcDecBlock(b, dec))
        }
    };
    match rest {
        [conv] if conv.starts_with("conv") => {
            let strided = slot(DecBlockSlot::ConvTWeight, EncBlockSlot::ConvWeight);
            match kind {
                "weight" if enc => Ok(plan_of(name, strided, Plain, vec![oc, ic, k])),
                "weight" => Ok(plan_of(name, strided, ConvTranspose, vec![ic, oc, k])),
                "bias" => Ok(plan_of(name, slot(DecBlockSlot::ConvTBias, EncBlockSlot::ConvBias), Plain, vec![oc])),
                _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
            }
        }
        ["snake1"] => match kind {
            "alpha" => Ok(plan_of(name, slot(DecBlockSlot::SnakeAlpha, EncBlockSlot::SnakeAlpha), Plain, vec![ic])),
            _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
        },
        [r, part] if r.starts_with("res_unit") => {
            // DAC blocks: encoder = res units on the input width, then snake
            // and the strided conv; decoder = snake, strided conv, then res
            // units on the output width. Res units are numbered from 1.
            let c = if enc { ic } else { oc };
            let n = idx(&r["res_unit".len()..], name)?;
            anyhow::ensure!((1..=HiggsConfig::RES_UNITS).contains(&n), "res unit {n} out of range");
            let r = n - 1;
            let res = |dec: ResSlot, enc_res: ResSlot| -> Slot {
                if enc {
                    Codec(C::AcEncBlock(b, EncBlockSlot::Res(r, enc_res)))
                } else {
                    Codec(C::AcDecBlock(b, DecBlockSlot::Res(r, dec)))
                }
            };
            match (kind, *part) {
                ("weight", "conv1") => Ok(plan_of(name, res(ResSlot::Conv1Weight, ResSlot::Conv1Weight), Plain, vec![c, c, 7])),
                ("bias", "conv1") => Ok(plan_of(name, res(ResSlot::Conv1Bias, ResSlot::Conv1Bias), Plain, vec![c])),
                ("weight", "conv2") => Ok(plan_of(name, res(ResSlot::Conv2Weight, ResSlot::Conv2Weight), Plain, vec![c, c, 1])),
                ("bias", "conv2") => Ok(plan_of(name, res(ResSlot::Conv2Bias, ResSlot::Conv2Bias), Plain, vec![c])),
                ("alpha", "snake1") => Ok(plan_of(name, res(ResSlot::Snake1Alpha, ResSlot::Snake1Alpha), Plain, vec![c])),
                ("alpha", "snake2") => Ok(plan_of(name, res(ResSlot::Snake2Alpha, ResSlot::Snake2Alpha), Plain, vec![c])),
                _ => bail!("unknown res-unit tensor {name:?}"),
            }
        }
        _ => bail!("unknown acoustic block tensor {name:?}"),
    }
}

fn sem_part(rest: &[&str], kind: &str, name: &str) -> Result<TensorPlan> {
    use CodecSlot as C;
    use Layout::*;
    use Slot::Codec;
    let sem = HiggsConfig::SEM_DIM;
    let sem_ffn = HiggsConfig::SEM_FFN_DIM;
    let fe = HiggsConfig::SEM_FE_DIM;
    let wb = |weight: C, bias: C, w_shape: Vec<usize>, layout: Layout| -> Result<TensorPlan> {
        match kind {
            "weight" => Ok(plan_of(name, Codec(weight), layout, w_shape)),
            "bias" => Ok(plan_of(name, Codec(bias), Plain, vec![w_shape[0]])),
            _ => bail!("unknown parameter {kind:?} in tensor name {name:?}"),
        }
    };
    match rest {
        ["encoder", "ln"] => wb(C::SemEncoderLnWeight, C::SemEncoderLnBias, vec![sem], Plain),
        ["encoder", "pce", "conv"] => match kind {
            "bias" => Ok(plan_of(name, Codec(C::SemPceBias), Plain, vec![sem])),
            _ => bail!("unknown tensor {name:?}"),
        },
        ["encoder", "pce", "conv", "pm", "weight"] => match kind {
            "orig0" => Ok(plan_of(name, Codec(C::SemPceOrig0), Plain, vec![PCE_KERNEL])),
            "orig1" => Ok(plan_of(name, Codec(C::SemPceOrig1), Plain, vec![sem, PCE_IN_GROUPS, PCE_KERNEL])),
            _ => bail!("unknown tensor {name:?}"),
        },
        ["fe", "cv", i, "conv"] => {
            let i = idx(i, name)?;
            anyhow::ensure!(i < HiggsConfig::SEM_FE_KERNEL.len(), "fe layer {i} out of range");
            match kind {
                "weight" => {
                    let cin = if i == 0 { 1 } else { fe };
                    Ok(plan_of(name, Codec(C::SemFeConv(i)), Plain, vec![fe, cin, HiggsConfig::SEM_FE_KERNEL[i]]))
                }
                _ => bail!("unknown tensor {name:?}"),
            }
        }
        ["fe", "cv", "0", "ln"] => wb(C::SemFeLnWeight, C::SemFeLnBias, vec![fe], Plain),
        ["fp", "ln"] => wb(C::SemFpLnWeight, C::SemFpLnBias, vec![fe], Plain),
        ["fp", "projection"] => wb(C::SemFpProjectionWeight, C::SemFpProjectionBias, vec![sem, fe], QuantizedLinear),
        ["enc", i, part] => {
            let i = idx(i, name)?;
            anyhow::ensure!(i < HiggsConfig::SEM_ENC_LAYERS, "semantic layer {i} out of range");
            match *part {
                "ln" => wb(C::SemEnc(i, SemEncSlot::LnWeight), C::SemEnc(i, SemEncSlot::LnBias), vec![sem], Plain),
                "fin_ln" => wb(C::SemEnc(i, SemEncSlot::FinLnWeight), C::SemEnc(i, SemEncSlot::FinLnBias), vec![sem], Plain),
                "attn_q" => wb(C::SemEnc(i, SemEncSlot::AttnQWeight), C::SemEnc(i, SemEncSlot::AttnQBias), vec![sem, sem], QuantizedLinear),
                "attn_k" => wb(C::SemEnc(i, SemEncSlot::AttnKWeight), C::SemEnc(i, SemEncSlot::AttnKBias), vec![sem, sem], QuantizedLinear),
                "attn_v" => wb(C::SemEnc(i, SemEncSlot::AttnVWeight), C::SemEnc(i, SemEncSlot::AttnVBias), vec![sem, sem], QuantizedLinear),
                "attn_out" => wb(C::SemEnc(i, SemEncSlot::AttnOutWeight), C::SemEnc(i, SemEncSlot::AttnOutBias), vec![sem, sem], QuantizedLinear),
                "ffn1" => wb(C::SemEnc(i, SemEncSlot::Ffn1Weight), C::SemEnc(i, SemEncSlot::Ffn1Bias), vec![sem_ffn, sem], QuantizedLinear),
                "ffn2" => wb(C::SemEnc(i, SemEncSlot::Ffn2Weight), C::SemEnc(i, SemEncSlot::Ffn2Bias), vec![sem, sem_ffn], QuantizedLinear),
                _ => bail!("unknown semantic layer tensor {name:?}"),
            }
        }
        _ => bail!("unknown semantic tensor {name:?}"),
    }
}

fn sem_conv_part(enc: bool, rest: &[&str], kind: &str, name: &str) -> Result<TensorPlan> {
    use CodecSlot as C;
    use Layout::*;
    use Slot::Codec;
    let sem = HiggsConfig::SEM_DIM;
    let top = match (rest, kind) {
        (["conv"], "weight") if enc => Some(C::EncSemConv),
        (["conv1"], "weight") if !enc => Some(C::DecSemConv1),
        (["conv2"], "weight") if !enc => Some(C::DecSemConv2),
        _ => None,
    };
    if let Some(slot) = top {
        return Ok(plan_of(name, Codec(slot), Plain, vec![sem, sem, 3]));
    }
    let ["blk", i, rest @ ..] = rest else {
        bail!("unknown tensor {name:?}");
    };
    let i = idx(i, name)?;
    anyhow::ensure!(i < HiggsConfig::SEM_CONV_BLOCKS, "conv block {i} out of range");
    let s = |e: SemConvBlockSlot, d: SemConvBlockSlot| -> Slot {
        Codec(if enc { C::EncSemBlock(i, e) } else { C::DecSemBlock(i, d) })
    };
    match rest {
        ["conv"] => match kind {
            "weight" => Ok(plan_of(name, s(SemConvBlockSlot::ConvWeight, SemConvBlockSlot::ConvWeight), Plain, vec![sem, sem, 3])),
            "bias" => Ok(plan_of(name, s(SemConvBlockSlot::ConvBias, SemConvBlockSlot::ConvBias), Plain, vec![sem])),
            _ => bail!("unknown tensor {name:?}"),
        },
        ["ru", r, part] => {
            let r = idx(r, name)?;
            anyhow::ensure!(r < HiggsConfig::SEM_CONV_RES_UNITS, "res unit {r} out of range");
            let (conv1, conv2) = if r == 0 {
                (SemConvBlockSlot::Ru1Conv1, SemConvBlockSlot::Ru1Conv2)
            } else {
                (SemConvBlockSlot::Ru2Conv1, SemConvBlockSlot::Ru2Conv2)
            };
            match (kind, *part) {
                ("weight", "conv1") => Ok(plan_of(name, s(conv1, conv1), Plain, vec![sem, sem, 3])),
                ("weight", "conv2") => Ok(plan_of(name, s(conv2, conv2), Plain, vec![sem, sem, 1])),
                _ => bail!("unknown tensor {name:?}"),
            }
        }
        _ => bail!("unknown tensor {name:?}"),
    }
}

/// Every tensor the engine expects, in load order (backbone first).
pub fn plan(cfg: &HiggsConfig) -> Result<Vec<TensorPlan>> {
    let mut names: Vec<String> = Vec::new();
    for n in ["token_embd.weight", "output.weight", "output_norm.weight", "fused_embed.weight", "fused_head.weight"] {
        names.push(n.into());
    }
    for i in 0..cfg.n_layers {
        for p in LAYER_PARTS {
            names.push(format!("blk.{i}.{p}"));
        }
    }
    for p in ["fc", "fc1", "fc2"] {
        names.push(format!("codec.{p}.weight"));
        names.push(format!("codec.{p}.bias"));
    }
    for k in 0..cfg.n_codebooks {
        for p in [
            "project_in.weight",
            "project_in.bias",
            "project_out.weight",
            "project_out.bias",
            "codebook.embed",
            "codebook.embed_avg",
            "codebook.cluster_size",
            "codebook.inited",
        ] {
            names.push(format!("codec.quant.{k}.{p}"));
        }
    }
    for (which, strided) in [("ac_dec", "conv_t1"), ("ac_enc", "conv1")] {
        for p in ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "snake1.alpha"] {
            names.push(format!("codec.{which}.{p}"));
        }
        for b in 0..HiggsConfig::AC_BLOCKS {
            for p in [format!("{strided}.weight"), format!("{strided}.bias"), "snake1.alpha".to_string()] {
                names.push(format!("codec.{which}.block.{b}.{p}"));
            }
            for r in 1..=HiggsConfig::RES_UNITS {
                for p in ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "snake1.alpha", "snake2.alpha"] {
                    names.push(format!("codec.{which}.block.{b}.res_unit{r}.{p}"));
                }
            }
        }
    }
    for p in [
        "encoder.ln.weight",
        "encoder.ln.bias",
        "encoder.pce.conv.bias",
        "encoder.pce.conv.pm.weight.orig0",
        "encoder.pce.conv.pm.weight.orig1",
    ] {
        names.push(format!("codec.sem.{p}"));
    }
    for i in 0..HiggsConfig::SEM_FE_KERNEL.len() {
        names.push(format!("codec.sem.fe.cv.{i}.conv.weight"));
        if i == 0 {
            names.push("codec.sem.fe.cv.0.ln.weight".into());
            names.push("codec.sem.fe.cv.0.ln.bias".into());
        }
    }
    for p in ["fp.ln.weight", "fp.ln.bias", "fp.projection.weight", "fp.projection.bias"] {
        names.push(format!("codec.sem.{p}"));
    }
    names.push("codec.sem.masked_spec_embed".into());
    for i in 0..HiggsConfig::SEM_ENC_LAYERS {
        for p in SEM_LAYER_PARTS {
            names.push(format!("codec.sem.enc.{i}.{p}"));
        }
    }
    names.push("codec.enc_sem.conv.weight".into());
    names.push("codec.dec_sem.conv1.weight".into());
    names.push("codec.dec_sem.conv2.weight".into());
    for which in ["enc_sem", "dec_sem"] {
        for i in 0..HiggsConfig::SEM_CONV_BLOCKS {
            names.push(format!("codec.{which}.blk.{i}.conv.weight"));
            names.push(format!("codec.{which}.blk.{i}.conv.bias"));
            for r in 0..HiggsConfig::SEM_CONV_RES_UNITS {
                names.push(format!("codec.{which}.blk.{i}.ru.{r}.conv1.weight"));
                names.push(format!("codec.{which}.blk.{i}.ru.{r}.conv2.weight"));
            }
        }
    }
    names.iter().map(|n| classify(cfg, n)).collect()
}

/// Fail loudly on both missing and unexpected tensor names.
pub fn check_names<'a>(plan: &[TensorPlan], present: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let expected: BTreeSet<&str> = plan.iter().map(|p| p.name.as_str()).collect();
    let present: BTreeSet<&str> = present.into_iter().collect();
    let missing: Vec<&str> = expected.difference(&present).copied().collect();
    let unexpected: Vec<&str> = present.difference(&expected).copied().collect();
    if !missing.is_empty() || !unexpected.is_empty() {
        bail!(
            "GGUF does not match the Higgs TTS weight plan\n  missing ({}): {}\n  unexpected ({}): {}",
            missing.len(),
            missing.join(", "),
            unexpected.len(),
            unexpected.join(", ")
        );
    }
    Ok(())
}

fn check_shapes(plan: &[TensorPlan], infos: &HashMap<String, TensorInfo>) -> Result<()> {
    for p in plan {
        let info = &infos[&p.name];
        if info.shape.dims() != p.raw_shape().as_slice() {
            bail!(
                "{}: shape {:?} in the file, expected {:?}",
                p.name,
                info.shape.dims(),
                p.raw_shape()
            );
        }
    }
    Ok(())
}

// ---- typed weights ---------------------------------------------------------------

pub struct Weights {
    pub config: HiggsConfig,
    pub device: Device,
    pub backbone: Backbone,
    pub codec: Codec,
    /// A second acoustic decoder on the CPU, loaded when the model is on
    /// Metal: `decode_generated` and the chunk loop decode through it, so a
    /// chunk's decode runs beside the next chunk's generation (and the CPU
    /// is the faster decoder). `decode_acoustic` stays on `device`.
    pub cpu_decoder: Option<Decoder>,
    /// Run attention through the fused kernels where the device has them
    /// (Metal: the vector kernel for a step, the tiled one for a prefill
    /// block); `false` forces the explicit path for parity checks.
    pub fused_attention: bool,
}

pub struct Backbone {
    pub token_embd: QTensor,
    pub output: QMatMul,
    pub output_norm: Tensor,
    pub fused_embed: QTensor,
    pub fused_head: QMatMul,
    pub layers: Vec<Layer>,
}

pub struct Layer {
    pub attn_norm: Tensor,
    pub attn_q: Linear,
    pub attn_k: Linear,
    pub attn_v: Linear,
    pub attn_q_norm: Tensor,
    pub attn_k_norm: Tensor,
    pub attn_output: Linear,
    pub ffn_norm: Tensor,
    pub ffn_gate: Linear,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
}

pub struct Linear {
    pub w: QMatMul,
    /// `None` for the bias-free backbone (Qwen3) projections.
    pub b: Option<Tensor>,
}

impl Linear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.w.forward(x)?;
        match &self.b {
            Some(b) => Ok(y.broadcast_add(b)?),
            None => Ok(y),
        }
    }
}

pub struct LayerNorm {
    pub w: Tensor,
    pub b: Tensor,
}

/// `Conv1d` weight `(OC, IC, K)`; `b` is `None` for the bias-free convs.
pub struct Conv1d {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

/// `ConvTranspose1d` weight `(IC, OC, K)`.
pub struct ConvT1d {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

pub struct Snake {
    pub alpha: Tensor,
}

pub struct ResUnit {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
    pub snake1: Snake,
    pub snake2: Snake,
}

pub struct AcEncBlock {
    pub conv: Conv1d,
    pub snake: Snake,
    pub res: Vec<ResUnit>,
}

pub struct AcDecBlock {
    pub conv_t: ConvT1d,
    pub snake: Snake,
    pub res: Vec<ResUnit>,
}

pub struct AcEncoder {
    pub conv1: Conv1d,
    pub snake1: Snake,
    pub blocks: Vec<AcEncBlock>,
    pub conv2: Conv1d,
}

pub struct AcDecoder {
    pub conv1: Conv1d,
    pub snake1: Snake,
    pub blocks: Vec<AcDecBlock>,
    pub conv2: Conv1d,
}

pub struct Quantizer {
    pub project_in: Linear,
    pub project_out: Linear,
    /// `(codec_vocab_size, QUANT_DIM)` F32.
    pub codebook: Tensor,
}

pub struct SemFeLayer {
    pub conv: Conv1d,
    pub ln: Option<LayerNorm>,
}

pub struct SemLayer {
    pub ln: LayerNorm,
    pub attn_q: Linear,
    pub attn_k: Linear,
    pub attn_v: Linear,
    pub attn_out: Linear,
    pub ffn1: Linear,
    pub ffn2: Linear,
    pub fin_ln: LayerNorm,
}

pub struct Sem {
    pub encoder_ln: LayerNorm,
    pub pce_bias: Tensor,
    pub pce_orig0: Tensor,
    pub pce_orig1: Tensor,
    pub fe: Vec<SemFeLayer>,
    pub fp_ln: LayerNorm,
    pub fp_projection: Linear,
    pub masked_spec_embed: Tensor,
    pub enc: Vec<SemLayer>,
}

pub struct SemConvBlock {
    pub conv: Conv1d,
    /// Two residual units, each `(conv k3, conv k1)`, both bias-free.
    pub ru: Vec<(Conv1d, Conv1d)>,
}

pub struct SemConv {
    /// `enc_sem` has one input conv, `dec_sem` two; all `(sem, sem, 3)`.
    pub convs: Vec<Conv1d>,
    pub blocks: Vec<SemConvBlock>,
}

pub struct Codec {
    pub fc: Linear,
    pub fc1: Linear,
    pub decoder: Decoder,
    pub ac_enc: AcEncoder,
    pub sem: Sem,
    pub enc_sem: SemConv,
    pub dec_sem: SemConv,
}

/// The acoustic decoder half of the codec — the RVQ quantizers, `fc2` and
/// the BigVGAN stack — kept together so a second copy can live on the CPU.
pub struct Decoder {
    pub n_codebooks: usize,
    pub device: Device,
    pub quant: Vec<Quantizer>,
    pub fc2: Linear,
    pub ac_dec: AcDecoder,
}

// ---- loading ---------------------------------------------------------------------

enum Loaded {
    Qt(QTensor),
    Mm(QMatMul),
    T(Tensor),
}

/// GGUF stores a transposed-conv weight as `(K*OC, IC)` holding the source
/// PyTorch `[IC, OC, K]` tensor's memory order: `(oc, k, ic)` with `ic`
/// fastest. Regroup it as `(oc, k, ic)` and move to `(IC, OC, K)`.
fn conv_transpose_to_torch(raw: &Tensor, ic: usize, oc: usize, k: usize) -> Result<Tensor> {
    Ok(raw.reshape((oc, k, ic))?.permute((2, 0, 1))?.contiguous()?)
}

impl Loaded {
    fn from(qt: QTensor, p: &TensorPlan, device: &Device) -> Result<Self> {
        Ok(match p.layout {
            Layout::QuantizedEmbedding => Loaded::Qt(qt),
            Layout::QuantizedLinear => Loaded::Mm(QMatMul::from_qtensor(qt)?),
            Layout::Plain => Loaded::T(qt.dequantize(device)?.to_dtype(DType::F32)?),
            Layout::ConvTranspose => {
                let [ic, oc, k] = [p.shape[0], p.shape[1], p.shape[2]];
                let raw = qt.dequantize(device)?.to_dtype(DType::F32)?;
                Loaded::T(conv_transpose_to_torch(&raw, ic, oc, k)?)
            }
            Layout::Conv1dSqueezedOut => {
                let [_, ic, k] = [p.shape[0], p.shape[1], p.shape[2]];
                Loaded::T(qt.dequantize(device)?.to_dtype(DType::F32)?.reshape((1, ic, k))?)
            }
        })
    }
}

/// Tensors by name, consumed as the typed structures are assembled.
#[derive(Default)]
struct Parts {
    map: BTreeMap<String, Loaded>,
}

impl Parts {
    fn take(&mut self, name: &str) -> Result<Loaded> {
        self.map.remove(name).with_context(|| format!("tensor {name} was not loaded"))
    }

    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    fn tensor(&mut self, name: &str) -> Result<Tensor> {
        match self.take(name)? {
            Loaded::T(t) => Ok(t),
            Loaded::Qt(q) => q.dequantize(&q.device()),
            Loaded::Mm(QMatMul::QTensor(q)) => q.dequantize(&q.device()),
            Loaded::Mm(QMatMul::Tensor(t)) => Ok(t),
            Loaded::Mm(QMatMul::TensorF16(t)) => t.to_dtype(DType::F32),
        }
        .with_context(|| format!("dequantizing {name}"))
    }

    fn qmatmul(&mut self, name: &str) -> Result<QMatMul> {
        match self.take(name)? {
            Loaded::Mm(m) => Ok(m),
            Loaded::Qt(q) => Ok(QMatMul::from_qtensor(q)?),
            Loaded::T(_) => bail!("{name}: expected a quantized weight, found a plain tensor"),
        }
    }

    fn qtensor(&mut self, name: &str) -> Result<QTensor> {
        match self.take(name)? {
            Loaded::Qt(q) => Ok(q),
            _ => bail!("{name}: expected an embedding table"),
        }
    }

    fn linear(&mut self, prefix: &str) -> Result<Linear> {
        let bias = format!("{prefix}.bias");
        Ok(Linear {
            w: self.qmatmul(&format!("{prefix}.weight"))?,
            b: if self.has(&bias) { Some(self.tensor(&bias)?) } else { None },
        })
    }

    fn layer_norm(&mut self, prefix: &str) -> Result<LayerNorm> {
        Ok(LayerNorm { w: self.tensor(&format!("{prefix}.weight"))?, b: self.tensor(&format!("{prefix}.bias"))? })
    }

    fn conv1d(&mut self, prefix: &str) -> Result<Conv1d> {
        let bias = format!("{prefix}.bias");
        Ok(Conv1d {
            w: self.tensor(&format!("{prefix}.weight"))?,
            b: if self.has(&bias) { Some(self.tensor(&bias)?) } else { None },
        })
    }

    fn conv_t1d(&mut self, prefix: &str) -> Result<ConvT1d> {
        let bias = format!("{prefix}.bias");
        Ok(ConvT1d {
            w: self.tensor(&format!("{prefix}.weight"))?,
            b: if self.has(&bias) { Some(self.tensor(&bias)?) } else { None },
        })
    }

    fn snake(&mut self, prefix: &str) -> Result<Snake> {
        Ok(Snake { alpha: self.tensor(&format!("{prefix}.alpha"))? })
    }

    fn res_unit(&mut self, prefix: &str) -> Result<ResUnit> {
        Ok(ResUnit {
            conv1: self.conv1d(&format!("{prefix}.conv1"))?,
            conv2: self.conv1d(&format!("{prefix}.conv2"))?,
            snake1: self.snake(&format!("{prefix}.snake1"))?,
            snake2: self.snake(&format!("{prefix}.snake2"))?,
        })
    }

    fn res_units(&mut self, prefix: &str) -> Result<Vec<ResUnit>> {
        (1..=HiggsConfig::RES_UNITS).map(|r| self.res_unit(&format!("{prefix}.res_unit{r}"))).collect()
    }
}

impl Backbone {
    fn build(cfg: &HiggsConfig, parts: &mut Parts) -> Result<Self> {
        Ok(Self {
            token_embd: parts.qtensor("token_embd.weight")?,
            output: parts.qmatmul("output.weight")?,
            output_norm: parts.tensor("output_norm.weight")?,
            fused_embed: parts.qtensor("fused_embed.weight")?,
            fused_head: parts.qmatmul("fused_head.weight")?,
            layers: (0..cfg.n_layers).map(|i| Layer::build(i, parts)).collect::<Result<Vec<_>>>()?,
        })
    }
}

impl Layer {
    fn build(i: usize, parts: &mut Parts) -> Result<Self> {
        let p = format!("blk.{i}");
        Ok(Self {
            attn_norm: parts.tensor(&format!("{p}.attn_norm.weight"))?,
            attn_q: parts.linear(&format!("{p}.attn_q"))?,
            attn_k: parts.linear(&format!("{p}.attn_k"))?,
            attn_v: parts.linear(&format!("{p}.attn_v"))?,
            attn_q_norm: parts.tensor(&format!("{p}.attn_q_norm.weight"))?,
            attn_k_norm: parts.tensor(&format!("{p}.attn_k_norm.weight"))?,
            attn_output: parts.linear(&format!("{p}.attn_output"))?,
            ffn_norm: parts.tensor(&format!("{p}.ffn_norm.weight"))?,
            ffn_gate: parts.linear(&format!("{p}.ffn_gate"))?,
            ffn_up: parts.linear(&format!("{p}.ffn_up"))?,
            ffn_down: parts.linear(&format!("{p}.ffn_down"))?,
        })
    }
}

impl Decoder {
    fn build(cfg: &HiggsConfig, parts: &mut Parts, device: &Device) -> Result<Self> {
        let quant = (0..cfg.n_codebooks)
            .map(|k| {
                Ok(Quantizer {
                    project_in: parts.linear(&format!("codec.quant.{k}.project_in"))?,
                    project_out: parts.linear(&format!("codec.quant.{k}.project_out"))?,
                    codebook: parts.tensor(&format!("codec.quant.{k}.codebook.embed"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let blocks = (0..HiggsConfig::AC_BLOCKS)
            .map(|b| {
                let p = format!("codec.ac_dec.block.{b}");
                Ok(AcDecBlock {
                    conv_t: parts.conv_t1d(&format!("{p}.conv_t1"))?,
                    snake: parts.snake(&format!("{p}.snake1"))?,
                    res: parts.res_units(&p)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            n_codebooks: cfg.n_codebooks,
            device: device.clone(),
            quant,
            fc2: parts.linear("codec.fc2")?,
            ac_dec: AcDecoder {
                conv1: parts.conv1d("codec.ac_dec.conv1")?,
                snake1: parts.snake("codec.ac_dec.snake1")?,
                blocks,
                conv2: parts.conv1d("codec.ac_dec.conv2")?,
            },
        })
    }
}

impl Codec {
    fn build(cfg: &HiggsConfig, parts: &mut Parts, device: &Device) -> Result<Self> {
        let decoder = Decoder::build(cfg, parts, device)?;
        let enc_blocks = (0..HiggsConfig::AC_BLOCKS)
            .map(|b| {
                let p = format!("codec.ac_enc.block.{b}");
                Ok(AcEncBlock {
                    conv: parts.conv1d(&format!("{p}.conv1"))?,
                    snake: parts.snake(&format!("{p}.snake1"))?,
                    res: parts.res_units(&p)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ac_enc = AcEncoder {
            conv1: parts.conv1d("codec.ac_enc.conv1")?,
            snake1: parts.snake("codec.ac_enc.snake1")?,
            blocks: enc_blocks,
            conv2: parts.conv1d("codec.ac_enc.conv2")?,
        };
        let fe = (0..HiggsConfig::SEM_FE_KERNEL.len())
            .map(|i| {
                Ok(SemFeLayer {
                    conv: parts.conv1d(&format!("codec.sem.fe.cv.{i}.conv"))?,
                    ln: if i == 0 { Some(parts.layer_norm("codec.sem.fe.cv.0.ln")?) } else { None },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let enc = (0..HiggsConfig::SEM_ENC_LAYERS)
            .map(|i| {
                let p = format!("codec.sem.enc.{i}");
                Ok(SemLayer {
                    ln: parts.layer_norm(&format!("{p}.ln"))?,
                    attn_q: parts.linear(&format!("{p}.attn_q"))?,
                    attn_k: parts.linear(&format!("{p}.attn_k"))?,
                    attn_v: parts.linear(&format!("{p}.attn_v"))?,
                    attn_out: parts.linear(&format!("{p}.attn_out"))?,
                    ffn1: parts.linear(&format!("{p}.ffn1"))?,
                    ffn2: parts.linear(&format!("{p}.ffn2"))?,
                    fin_ln: parts.layer_norm(&format!("{p}.fin_ln"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let sem = Sem {
            encoder_ln: parts.layer_norm("codec.sem.encoder.ln")?,
            pce_bias: parts.tensor("codec.sem.encoder.pce.conv.bias")?,
            pce_orig0: parts.tensor("codec.sem.encoder.pce.conv.pm.weight.orig0")?,
            pce_orig1: parts.tensor("codec.sem.encoder.pce.conv.pm.weight.orig1")?,
            fe,
            fp_ln: parts.layer_norm("codec.sem.fp.ln")?,
            fp_projection: parts.linear("codec.sem.fp.projection")?,
            masked_spec_embed: parts.tensor("codec.sem.masked_spec_embed")?,
            enc,
        };
        let conv_blocks = |parts: &mut Parts, which: &str| -> Result<Vec<SemConvBlock>> {
            (0..HiggsConfig::SEM_CONV_BLOCKS)
                .map(|i| {
                    let p = format!("codec.{which}.blk.{i}");
                    let ru = (0..HiggsConfig::SEM_CONV_RES_UNITS)
                        .map(|r| {
                            Ok((
                                parts.conv1d(&format!("{p}.ru.{r}.conv1"))?,
                                parts.conv1d(&format!("{p}.ru.{r}.conv2"))?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(SemConvBlock { conv: parts.conv1d(&format!("{p}.conv"))?, ru })
                })
                .collect()
        };
        let enc_sem = SemConv {
            convs: vec![parts.conv1d("codec.enc_sem.conv")?],
            blocks: conv_blocks(parts, "enc_sem")?,
        };
        let dec_sem = SemConv {
            convs: vec![parts.conv1d("codec.dec_sem.conv1")?, parts.conv1d("codec.dec_sem.conv2")?],
            blocks: conv_blocks(parts, "dec_sem")?,
        };
        Ok(Self {
            fc: parts.linear("codec.fc")?,
            fc1: parts.linear("codec.fc1")?,
            decoder,
            ac_enc,
            sem,
            enc_sem,
            dec_sem,
        })
    }
}

/// Read a Higgs TTS GGUF onto `device`: metadata, a full name/shape check
/// against the plan, then every tensor (backbone first, then the codec).
pub fn load(path: &Path, device: &Device, sink: &dyn ProgressSink) -> Result<Weights> {
    let t0 = Instant::now();
    let file = std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let content = Content::read(&mut reader).with_context(|| format!("{} is not a valid GGUF file", path.display()))?;
    let config = HiggsConfig::from_metadata(&content.metadata)?;
    let plan = plan(&config)?;
    check_names(&plan, content.tensor_infos.keys().map(|s| s.as_str()))?;
    check_shapes(&plan, &content.tensor_infos)?;
    let gb = content.tensor_infos.values().map(|i| i.shape.elem_count() * i.ggml_dtype.type_size() / i.ggml_dtype.block_size()).sum::<usize>() as f64 / 1e9;
    sink.log(&format!(
        "GGUF header: {} tensors, {gb:.2} GB, {} layers x {} codebooks, read in {:.2?}",
        plan.len(),
        config.n_layers,
        config.n_codebooks,
        t0.elapsed()
    ));

    let mut parts = Parts::default();
    let t0 = Instant::now();
    let mut codec_started = false;
    sink.progress(Progress::LoadingLm);
    for p in &plan {
        if p.slot == Slot::Ignored {
            continue;
        }
        if !codec_started && matches!(p.slot, Slot::Codec(_)) {
            device.synchronize()?;
            sink.log(&format!("backbone tensors loaded in {:.2?}", t0.elapsed()));
            sink.progress(Progress::LoadingCodec);
            codec_started = true;
        }
        let qt = content.tensor(&mut reader, &p.name, device).with_context(|| format!("reading tensor {}", p.name))?;
        let loaded = Loaded::from(qt, p, device)?;
        parts.map.insert(p.name.clone(), loaded);
    }
    device.synchronize()?;
    sink.log(&format!("all tensors loaded in {:.2?}", t0.elapsed()));

    let backbone = Backbone::build(&config, &mut parts)?;
    let codec = Codec::build(&config, &mut parts, device)?;
    if !parts.map.is_empty() {
        bail!("tensors loaded but never placed: {:?}", parts.map.keys().collect::<Vec<_>>());
    }
    let cpu_decoder = if device.is_metal() {
        Some(load_cpu_decoder(&config, &plan, &content, &mut reader, sink)?)
    } else {
        None
    };
    Ok(Weights { config, device: device.clone(), backbone, codec, cpu_decoder, fused_attention: true })
}

/// Whether the slot belongs to the acoustic decoder (see [`Decoder`]).
fn is_decoder_slot(slot: &Slot) -> bool {
    matches!(
        slot,
        Slot::Codec(
            CodecSlot::Fc2Weight
                | CodecSlot::Fc2Bias
                | CodecSlot::QuantProjectInWeight(_)
                | CodecSlot::QuantProjectInBias(_)
                | CodecSlot::QuantProjectOutWeight(_)
                | CodecSlot::QuantProjectOutBias(_)
                | CodecSlot::QuantCodebook(_)
                | CodecSlot::AcDecConv1Weight
                | CodecSlot::AcDecConv1Bias
                | CodecSlot::AcDecConv2Weight
                | CodecSlot::AcDecConv2Bias
                | CodecSlot::AcDecSnake1Alpha
                | CodecSlot::AcDecBlock(..)
        )
    )
}

/// The decoder's tensors of the plan, read once more onto the CPU for
/// [`Weights::cpu_decoder`].
fn load_cpu_decoder(
    cfg: &HiggsConfig,
    plan: &[TensorPlan],
    content: &Content,
    reader: &mut BufReader<std::fs::File>,
    sink: &dyn ProgressSink,
) -> Result<Decoder> {
    let t0 = Instant::now();
    let mut parts = Parts::default();
    let mut file_bytes = 0usize;
    for p in plan {
        if !is_decoder_slot(&p.slot) {
            continue;
        }
        let info = &content.tensor_infos[&p.name];
        file_bytes += info.shape.elem_count() * info.ggml_dtype.type_size() / info.ggml_dtype.block_size();
        let qt = content.tensor(reader, &p.name, &Device::Cpu).with_context(|| format!("reading tensor {}", p.name))?;
        let loaded = Loaded::from(qt, p, &Device::Cpu)?;
        parts.map.insert(p.name.clone(), loaded);
    }
    let decoder = Decoder::build(cfg, &mut parts, &Device::Cpu)?;
    if !parts.map.is_empty() {
        bail!("decoder tensors loaded but never placed: {:?}", parts.map.keys().collect::<Vec<_>>());
    }
    sink.log(&format!(
        "cpu decoder loaded in {:.2?}: {} tensors, {:.0} MB as stored",
        t0.elapsed(),
        plan.iter().filter(|p| is_decoder_slot(&p.slot)).count(),
        file_bytes as f64 / 1e6
    ));
    Ok(decoder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_is_self_consistent_and_complete() {
        let cfg = HiggsConfig::default();
        let p = plan(&cfg).unwrap();
        let names: BTreeSet<&str> = p.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names.len(), p.len(), "duplicate names in plan");
        assert_eq!(p.len(), 929, "official v3 layout: 401 backbone + 528 codec tensors");
        // every tensor classified identically by a second pass
        for t in &p {
            assert_eq!(&classify(&cfg, &t.name).unwrap(), t);
        }
        check_names(&p, names.iter().copied()).unwrap();
    }

    #[test]
    fn raw_shapes_undo_the_layout_transforms() {
        let cfg = HiggsConfig::default();
        let p = plan(&cfg).unwrap();
        let find = |n: &str| p.iter().find(|t| t.name == n).unwrap();
        assert_eq!(find("codec.ac_dec.block.0.conv_t1.weight").raw_shape(), vec![8192, 1024]);
        assert_eq!(find("codec.ac_dec.block.0.conv_t1.weight").shape, vec![1024, 512, 16]);
        assert_eq!(find("codec.ac_dec.conv2.weight").raw_shape(), vec![32, 7]);
        assert_eq!(find("codec.ac_dec.conv2.weight").shape, vec![1, 32, 7]);
        assert_eq!(find("blk.0.attn_q.weight").raw_shape(), vec![4096, 2560]);
    }

    /// The CPU decoder reads what the slots mark, which is the decoder's
    /// tensor families by name, minus the codebooks' training state.
    #[test]
    fn decoder_slots_are_the_decoder_tensors() {
        let p = plan(&HiggsConfig::default()).unwrap();
        let by_slot: BTreeSet<&str> = p.iter().filter(|t| is_decoder_slot(&t.slot)).map(|t| t.name.as_str()).collect();
        let by_name: BTreeSet<&str> = p
            .iter()
            .filter(|t| {
                !matches!(t.slot, Slot::Ignored)
                    && ["codec.quant.", "codec.fc2.", "codec.ac_dec."].iter().any(|f| t.name.starts_with(f))
            })
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(by_slot, by_name);
        assert_eq!(by_slot.len(), 152, "8 quantizers × 5 + fc2 × 2 + ac_dec × 110");
    }

    #[test]
    fn conv_transpose_weights_recover_torch_memory_order() {
        // The file holds the source [IC, OC, K] tensor's memory order; the
        // transform must land each weight back at (ic, oc, k).
        let (ic, oc, k) = (3usize, 2usize, 4usize);
        let n = ic * oc * k;
        let mem: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let raw = Tensor::from_vec(mem, (k * oc, ic), &Device::Cpu).unwrap();
        let w = conv_transpose_to_torch(&raw, ic, oc, k).unwrap();
        assert_eq!(w.dims(), &[ic, oc, k]);
        let got = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mut want = Vec::with_capacity(n);
        for i in 0..ic {
            for o in 0..oc {
                for kk in 0..k {
                    want.push(((o * k + kk) * ic + i) as f32);
                }
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn name_check_reports_missing_and_unexpected() {
        let cfg = HiggsConfig::default();
        let p = plan(&cfg).unwrap();
        let mut names: Vec<&str> = p.iter().map(|t| t.name.as_str()).collect();
        names.retain(|n| *n != "blk.3.attn_v.weight" && *n != "codec.fc2.bias");
        let err = check_names(&p, names.iter().copied()).unwrap_err().to_string();
        assert!(err.contains("blk.3.attn_v.weight"), "{err}");
        assert!(err.contains("codec.fc2.bias"), "{err}");
        names.push("blk.99.attn_v.weight");
        let err = check_names(&p, names).unwrap_err().to_string();
        assert!(err.contains("unexpected (1): blk.99.attn_v.weight"), "{err}");
    }
}
