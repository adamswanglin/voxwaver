//! Causal backbone: prompt prefill into a KV cache, then one step per
//! Audio Frame.
//!
//! Qwen3-4B layout per layer: RMSNorm → GQA attention (per-head RMSNorm on
//! Q and K, NeoX RoPE) → residual → RMSNorm → SwiGLU → residual. After 36
//! layers a final norm feeds the Fused Head, reshaped to
//! `[codebooks, codec_vocab]`; one step reads all eight codebooks at once.
//!
//! Activations run in F32: candle's quantized matmul kernels accept F32
//! input on both CPU and Metal (Metal asserts on F16), so an F16 activation
//! path would not run on the GPU. The KV cache stores F16 like the
//! reference implementation's cache; on Metal a step and a prefill block
//! both attend over it with the fused `sdpa` kernels (GQA in-kernel), while
//! CPU and the explicit parity path expand the KV heads.
//!
//! The RoPE cos/sin table is rounded to bf16 precision to match the bf16
//! arithmetic the model saw in training.

use anyhow::{bail, ensure, Result};
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::ops as nn_ops;

use crate::config::HiggsConfig;
use crate::prompt::AUDIO_PLACEHOLDER;
use crate::weights::{Backbone, Layer, Linear, Weights};

/// Where matmuls get their weights. `Dequantized` exists for the
/// quantized-vs-dequantized parity check; production uses `Quantized`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulPath {
    Quantized,
    /// Dequantizes each matrix to F16 on every call — only for parity tests.
    Dequantized,
}

/// Reference Codes feeding the prompt's Reference Audio slot.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceCodes<'a> {
    /// `[frames, n_codebooks]`, frame-major.
    pub codes: &'a [i32],
    pub frames: usize,
}

/// Teacher-forcing self-check over the Reference Audio slot.
#[derive(Clone, Copy, Debug)]
pub struct TeacherForcing {
    /// Reference frames checked (one codebook-0 prediction each).
    pub frames: usize,
    /// Predictions that hit the true codebook-0 code.
    pub top1: usize,
}

impl TeacherForcing {
    pub fn accuracy(&self) -> f64 {
        if self.frames == 0 {
            0.0
        } else {
            self.top1 as f64 / self.frames as f64
        }
    }
}

/// Per-layer K/V history, `[kv heads, max_ctx, head dim]` F16 with the
/// positions written in place. The head-major layout lets the fused
/// attention kernel read a prefix of the cache as a strided view, so a
/// decode step copies nothing but the row it appends.
pub struct KvCache {
    keys: Vec<Option<Tensor>>,
    values: Vec<Option<Tensor>>,
    len: usize,
    /// Positions written by the forward pass in progress; the layer loop
    /// writes before `len` advances.
    written: usize,
    max_ctx: usize,
    rope: RopeTable,
}

impl KvCache {
    pub fn new(cfg: &HiggsConfig, max_ctx: usize, device: &Device) -> Result<Self> {
        ensure!(max_ctx > 0 && max_ctx <= cfg.max_pos, "KV cache length {max_ctx} outside 1..={}", cfg.max_pos);
        Ok(Self {
            keys: vec![None; cfg.n_layers],
            values: vec![None; cfg.n_layers],
            len: 0,
            written: 0,
            max_ctx,
            rope: RopeTable::new(cfg, max_ctx, device)?,
        })
    }

    /// Positions already in the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Keeps the first `len` positions and drops the rest, so a shared
    /// prefix can be continued again: the next prefill overwrites them.
    pub fn rewind(&mut self, len: usize) -> Result<()> {
        ensure!(len <= self.len, "cannot rewind to {len} positions: the cache holds {}", self.len);
        self.len = len;
        self.written = len;
        Ok(())
    }

    /// Append `t` positions of `[t, kv heads, head dim]` F16 K and V.
    fn push(&mut self, layer: usize, k: Tensor, v: Tensor) -> Result<()> {
        let k = k.transpose(0, 1)?.contiguous()?; // [kv heads, t, hd]
        let v = v.transpose(0, 1)?.contiguous()?;
        let shape = (k.dim(0)?, self.max_ctx, k.dim(2)?);
        let slot = |old: Option<Tensor>| -> Result<Tensor> {
            match old {
                Some(old) => Ok(old),
                None => Ok(Tensor::zeros(shape, DType::F16, k.device())?),
            }
        };
        self.keys[layer] = Some(slot(self.keys[layer].take())?);
        self.values[layer] = Some(slot(self.values[layer].take())?);
        self.keys[layer].as_ref().unwrap().slice_set(&k, 1, self.len)?;
        self.values[layer].as_ref().unwrap().slice_set(&v, 1, self.len)?;
        self.written = self.len + k.dim(1)?;
        Ok(())
    }

    /// The positions written so far (`len` plus the block being run), as
    /// `[kv heads, written, head dim]` views into the layer's buffers.
    fn read(&self, layer: usize) -> Result<(Tensor, Tensor)> {
        let k = self.keys[layer].as_ref().expect("layer written before read");
        let v = self.values[layer].as_ref().expect("layer written before read");
        Ok((k.narrow(1, 0, self.written)?, v.narrow(1, 0, self.written)?))
    }
}

struct RopeTable {
    cos: Tensor,
    sin: Tensor,
}

impl RopeTable {
    fn new(cfg: &HiggsConfig, len: usize, device: &Device) -> Result<Self> {
        let half = cfg.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (cfg.rope_theta).powf(-((2 * i) as f64) / cfg.head_dim as f64) as f32)
            .collect();
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for pos in 0..len {
            for &freq in &inv_freq {
                let angle = pos as f32 * freq;
                cos.push(round_to_bf16(angle.cos()));
                sin.push(round_to_bf16(angle.sin()));
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (len, half), device)?,
            sin: Tensor::from_vec(sin, (len, half), device)?,
        })
    }

    /// Rotate `[t, heads, head_dim]` Q and K at positions `start..start + t`.
    fn apply(&self, q: &Tensor, k: &Tensor, start: usize) -> Result<(Tensor, Tensor)> {
        let t = q.dim(0)?;
        let cos = self.cos.narrow(0, start, t)?.unsqueeze(1)?; // [t, 1, half]
        let sin = self.sin.narrow(0, start, t)?.unsqueeze(1)?;
        Ok((rotate_half(q, &cos, &sin)?, rotate_half(k, &cos, &sin)?))
    }
}

/// NeoX rotation: pairs `(x[j], x[j + half])`, as Qwen3 applies it, written
/// as `x * cos‖cos + swap(x) * −sin‖sin` so every op runs over contiguous
/// rows instead of the strided halves (which each op would copy first).
///
/// The tables are repeated per head with `cat` rather than `broadcast_as`:
/// a binary op over a stride-0 operand takes the strided Metal kernel, about
/// ten times slower than the contiguous one over these shapes.
fn rotate_half(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = x.dim(2)? / 2;
    let heads = x.dim(1)?;
    let cos = Tensor::cat(&[cos, cos], 2)?; // [t, 1, hd]
    let sin = Tensor::cat(&[&sin.affine(-1., 0.)?, sin], 2)?; // [t, 1, hd]
    let (cos, sin) = (Tensor::cat(&vec![cos; heads], 1)?, Tensor::cat(&vec![sin; heads], 1)?);
    let swapped = Tensor::cat(&[&x.narrow(2, half, half)?, &x.narrow(2, 0, half)?], 2)?;
    Ok(x.mul(&cos)?.add(&swapped.mul(&sin)?)?)
}

/// Round to the nearest bf16 value, like torch's `.to(torch.bfloat16)`
/// (round-to-nearest-even on the top 16 bits).
fn round_to_bf16(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    f32::from_bits(rounded & 0xFFFF_0000)
}

fn qmatmul(w: &QMatMul, x: &Tensor, path: MatmulPath) -> Result<Tensor> {
    match path {
        MatmulPath::Quantized => Ok(w.forward(x)?),
        MatmulPath::Dequantized => Ok(w.forward_via_f16(x)?),
    }
}

/// `[rows, out] @ w^T + b`. The bias is repeated to the rows before the add:
/// a broadcast add runs the strided Metal kernel, several times slower than
/// the contiguous one plus this copy.
fn linear(l: &Linear, x: &Tensor, path: MatmulPath) -> Result<Tensor> {
    let y = qmatmul(&l.w, x, path)?;
    match &l.b {
        Some(b) => Ok(y.add(&b.broadcast_as(y.shape())?.contiguous()?)?),
        None => Ok(y),
    }
}

impl Weights {
    /// Prefill `prompt` (with Reference Codes filling its Reference Audio
    /// slot, if any) and return the next step's logits `[codebooks, codec_vocab]`.
    pub fn prefill(
        &self,
        prompt: &[i32],
        reference: Option<ReferenceCodes<'_>>,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        self.prefill_with_path(prompt, reference, cache, MatmulPath::Quantized)
    }

    pub fn prefill_with_path(
        &self,
        prompt: &[i32],
        reference: Option<ReferenceCodes<'_>>,
        cache: &mut KvCache,
        path: MatmulPath,
    ) -> Result<Tensor> {
        let embeds = self.embed_prompt(prompt, reference)?;
        let hidden = self.backbone.forward(&self.config, &embeds, cache, path, self.fused_attention)?;
        self.backbone.last_logits(&self.config, &hidden, path)
    }

    /// Feed one step's eight codes (BOC/EOC allowed) and return the next
    /// logits. The cache must already hold the prompt.
    pub fn step(&self, codes: &[i32], cache: &mut KvCache) -> Result<Tensor> {
        self.step_with_path(codes, cache, MatmulPath::Quantized)
    }

    pub fn step_with_path(&self, codes: &[i32], cache: &mut KvCache, path: MatmulPath) -> Result<Tensor> {
        let embeds = self.fused_embeddings(&[codes])?; // [1, D]
        let hidden = self.backbone.forward(&self.config, &embeds, cache, path, self.fused_attention)?;
        self.backbone.last_logits(&self.config, &hidden, path)
    }

    /// Text embeddings with the Reference Audio block replaced by the
    /// Delayed Stream of `reference`'s Fused Embeddings.
    pub fn embed_prompt(&self, prompt: &[i32], reference: Option<ReferenceCodes<'_>>) -> Result<Tensor> {
        let cfg = &self.config;
        ensure!(!prompt.is_empty(), "prompt is empty");
        let vocab = cfg.vocab_size as i64;
        let mut ids = Vec::with_capacity(prompt.len());
        for &t in prompt {
            if t == AUDIO_PLACEHOLDER {
                ids.push(0u32);
            } else if t < 0 || t as i64 >= vocab {
                bail!("prompt token {t} outside the text vocabulary");
            } else {
                ids.push(t as u32);
            }
        }
        let ids = Tensor::new(ids.as_slice(), &self.device)?;
        let text = self.backbone.token_embd.embedding(&ids)?.to_dtype(DType::F32)?;

        let Some(reference) = reference else {
            ensure!(
                !prompt.contains(&AUDIO_PLACEHOLDER),
                "prompt has audio placeholders but no Reference Codes"
            );
            return Ok(text);
        };

        let n = cfg.n_codebooks;
        ensure!(
            reference.codes.len() == reference.frames * n,
            "reference codes are {} ids, expected {} frames × {n}",
            reference.codes.len(),
            reference.frames
        );
        for &code in reference.codes {
            let in_vocab = (0..cfg.codec_vocab_size as i32).contains(&code);
            ensure!(in_vocab, "reference code {code} outside the codec vocab");
        }

        let rows = reference.frames + n - 1;
        let start = prompt
            .iter()
            .position(|&t| t == AUDIO_PLACEHOLDER)
            .expect("placeholder presence checked above");
        let slots = prompt[start..].iter().take_while(|&&t| t == AUDIO_PLACEHOLDER).count();
        ensure!(
            slots == rows,
            "prompt reserves {slots} audio rows for {} reference frames, expected {rows}",
            reference.frames
        );

        let delayed = crate::delayed::apply(reference.codes, reference.frames, n);
        let audio = self.fused_embeddings(&[&delayed])?; // [rows, D]
        let mut parts: Vec<&Tensor> = Vec::new();
        let head = text.narrow(0, 0, start)?;
        let tail_start = start + slots;
        let tail = text.narrow(0, tail_start, prompt.len() - tail_start)?;
        if start > 0 {
            parts.push(&head);
        }
        parts.push(&audio);
        if prompt.len() > tail_start {
            parts.push(&tail);
        }
        Ok(Tensor::cat(&parts, 0)?)
    }

    /// Sum of the codebooks' Fused Embeddings for each Delayed Stream row
    /// (`rows` is a list of `[step_count, n_codebooks]` blocks).
    fn fused_embeddings(&self, rows: &[&[i32]]) -> Result<Tensor> {
        let cfg = &self.config;
        let n = cfg.n_codebooks;
        for row in rows {
            ensure!(row.len() % n == 0, "row of {} ids is not a multiple of {n}", row.len());
        }
        let row_count: usize = rows.iter().map(|r| r.len() / n).sum();
        let mut acc: Option<Tensor> = None;
        for c in 0..n {
            let base = (c * cfg.codec_vocab_size) as i32;
            let mut ids = Vec::with_capacity(row_count);
            for row in rows {
                for frame in row.chunks_exact(n) {
                    let code = frame[c];
                    let in_vocab = (0..cfg.codec_vocab_size as i32).contains(&code);
                    ensure!(in_vocab, "code {code} outside the codec vocab");
                    ids.push((base + code) as u32);
                }
            }
            let ids = Tensor::new(ids.as_slice(), &self.device)?;
            // Row lookup dequantizes per row, identical to dequantize-then-index.
            let emb = self.backbone.fused_embed.embedding(&ids)?.to_dtype(DType::F32)?;
            acc = Some(match acc {
                None => emb,
                Some(sum) => sum.add(&emb)?,
            });
        }
        acc.ok_or_else(|| anyhow::anyhow!("no codebooks"))
    }

    /// Teacher-forcing self-check: run the prompt once and compare the
    /// codebook-0 argmax at each Reference Audio row against the true code.
    /// The `<|ref_audio|>` token's logits predict row 0, then each Delayed
    /// Stream row's logits predict the next row.
    pub fn teacher_forcing(&self, prompt: &[i32], reference: ReferenceCodes<'_>) -> Result<TeacherForcing> {
        self.teacher_forcing_with_path(prompt, reference, MatmulPath::Quantized)
    }

    pub fn teacher_forcing_with_path(
        &self,
        prompt: &[i32],
        reference: ReferenceCodes<'_>,
        path: MatmulPath,
    ) -> Result<TeacherForcing> {
        let cfg = &self.config;
        let n = cfg.n_codebooks;
        let start = prompt
            .iter()
            .position(|&t| t == AUDIO_PLACEHOLDER)
            .ok_or_else(|| anyhow::anyhow!("prompt has no audio placeholders"))?;
        ensure!(start > 0, "audio placeholders must follow the <|ref_audio|> token");

        let embeds = self.embed_prompt(prompt, Some(reference))?;
        let t = embeds.dim(0)?;
        ensure!(t <= cfg.max_pos, "prompt of {t} positions exceeds the model context");
        let mut cache = KvCache::new(cfg, t, &self.device)?;
        let hidden = self.backbone.forward_hidden(cfg, &embeds, &mut cache, path, self.fused_attention)?;

        let x = nn_ops::rms_norm(&hidden, &self.backbone.output_norm, cfg.rms_norm_eps as f32)?;
        let logits = qmatmul(&self.backbone.fused_head, &x, path)?; // [t, n * vocab]
        let logits = logits.reshape((t, n, cfg.codec_vocab_size))?;
        let cb0 = logits.narrow(1, 0, 1)?.squeeze(1)?; // [t, vocab]

        let frames = reference.frames;
        let rows = frames + n - 1;
        ensure!(start + rows <= t, "prompt audio block overruns the embedded sequence");
        let pick = cb0.narrow(0, start - 1, frames)?.argmax(1)?.to_vec1::<u32>()?;
        let delayed = crate::delayed::apply(reference.codes, frames, n);
        let top1 = (0..frames)
            .filter(|&r| pick[r] as i32 == delayed[r * n])
            .count();
        Ok(TeacherForcing { frames, top1 })
    }
}

impl Backbone {
    /// Run `T` positions through the layers, appending them to `cache`, and
    /// return the last position's hidden state `[d_model]`.
    fn forward(&self, cfg: &HiggsConfig, embeds: &Tensor, cache: &mut KvCache, path: MatmulPath, fused: bool) -> Result<Tensor> {
        let t = embeds.dim(0)?;
        let hidden = self.forward_hidden(cfg, embeds, cache, path, fused)?;
        Ok(hidden.narrow(0, t - 1, 1)?.squeeze(0)?)
    }

    /// Like [`Backbone::forward`], but returns every position's hidden state
    /// `[t, d_model]` (the teacher-forcing check needs all of them).
    fn forward_hidden(&self, cfg: &HiggsConfig, embeds: &Tensor, cache: &mut KvCache, path: MatmulPath, fused: bool) -> Result<Tensor> {
        let t = embeds.dim(0)?;
        ensure!(t > 0, "no positions to run");
        ensure!(
            cache.len + t <= cache.max_ctx,
            "context would reach {} positions, cache holds {}",
            cache.len + t,
            cache.max_ctx
        );
        let start = cache.len;
        let fused = fused && embeds.device().is_metal();
        let mask = if t > 1 && !fused { Some(causal_mask(t, start, embeds.device())?) } else { None };
        let eps = cfg.rms_norm_eps as f32;

        let mut x = embeds.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = nn_ops::rms_norm(&x, &layer.attn_norm, eps)?;
            let attn = self.attend(cfg, layer, &normed, cache, i, start, mask.as_ref(), path, fused)?;
            x = x.add(&attn)?;
            let normed = nn_ops::rms_norm(&x, &layer.ffn_norm, eps)?;
            let gate = linear(&layer.ffn_gate, &normed, path)?;
            let up = linear(&layer.ffn_up, &normed, path)?;
            let down = linear(&layer.ffn_down, &(gate.silu()? * up)?, path)?;
            x = x.add(&down)?;
        }
        cache.len = start + t;
        Ok(x)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        cfg: &HiggsConfig,
        layer: &Layer,
        x: &Tensor,
        cache: &mut KvCache,
        layer_idx: usize,
        start: usize,
        mask: Option<&Tensor>,
        path: MatmulPath,
        fused: bool,
    ) -> Result<Tensor> {
        let (hd, nh, nkv) = (cfg.head_dim, cfg.n_heads, cfg.n_kv_heads);
        let eps = cfg.rms_norm_eps as f32;
        let t = x.dim(0)?;

        let q = linear(&layer.attn_q, x, path)?.reshape((t, nh, hd))?;
        let k = linear(&layer.attn_k, x, path)?.reshape((t, nkv, hd))?;
        let v = linear(&layer.attn_v, x, path)?.reshape((t, nkv, hd))?;
        let q = nn_ops::rms_norm(&q, &layer.attn_q_norm, eps)?;
        let k = nn_ops::rms_norm(&k, &layer.attn_k_norm, eps)?;
        let (q, k) = cache.rope.apply(&q, &k, start)?;

        cache.push(layer_idx, k.to_dtype(DType::F16)?, v.to_dtype(DType::F16)?)?;
        let (k_all, v_all) = cache.read(layer_idx)?; // [nkv, Lk, hd] views
        let scale = 1.0 / (hd as f64).sqrt();
        if fused {
            // Fused kernels read the cache in place with GQA in-kernel: the
            // vector path for one query, the tiled path for a block, whose
            // causality follows from the cache length it continues from.
            let q = q.to_dtype(DType::F16)?.transpose(0, 1)?.unsqueeze(0)?; // [1, nh, t, hd], read through its strides
            let out = nn_ops::sdpa(&q, &k_all.unsqueeze(0)?, &v_all.unsqueeze(0)?, None, t > 1, scale as f32, 1.0)?;
            let out = out.to_dtype(DType::F32)?.squeeze(0)?; // [nh, t, hd]
            let out = if t == 1 {
                out.reshape((1, nh * hd))?
            } else {
                // Gathering the heads by `cat` runs one block copy per head;
                // the equivalent transpose takes the slow strided kernel.
                let heads: Vec<Tensor> = (0..nh).map(|h| -> Result<Tensor> { Ok(out.narrow(0, h, 1)?.squeeze(0)?) }).collect::<Result<Vec<_>>>()?;
                Tensor::cat(&heads, 1)? // [t, nh, hd] -> [t, nh * hd]
            };
            return linear(&layer.attn_output, &out, path);
        }

        let k_all = expand_kv(&k_all.contiguous()?.to_dtype(DType::F32)?, nh)?; // [nh, Lk, hd]
        let v_all = expand_kv(&v_all.contiguous()?.to_dtype(DType::F32)?, nh)?;

        let q = q.transpose(0, 1)?.contiguous()?; // [nh, t, hd]
        let k_t = k_all.transpose(1, 2)?.contiguous()?; // [nh, hd, Lk]
        let scores = q.matmul(&k_t)?; // [nh, t, Lk]
        let scores = (&scores * scale)?;
        let scores = match mask {
            Some(mask) => scores.broadcast_add(&mask.unsqueeze(0)?)?,
            None => scores,
        };
        let probs = nn_ops::softmax_last_dim(&scores)?;
        let out = probs.matmul(&v_all)?; // [nh, t, hd]
        let out = out.transpose(0, 1)?.contiguous()?.reshape((t, nh * hd))?;
        linear(&layer.attn_output, &out, path)
    }

    /// Final norm + Fused Head on the last position: `[codebooks, codec_vocab]`.
    fn last_logits(&self, cfg: &HiggsConfig, hidden: &Tensor, path: MatmulPath) -> Result<Tensor> {
        let x = hidden.unsqueeze(0)?; // [1, d_model]
        let x = nn_ops::rms_norm(&x, &self.output_norm, cfg.rms_norm_eps as f32)?;
        let logits = qmatmul(&self.fused_head, &x, path)?; // [1, codebooks * vocab]
        Ok(logits.reshape((cfg.n_codebooks, cfg.codec_vocab_size))?)
    }
}

/// Repeat each KV head `n_heads / n_kv` times, consecutively, for GQA.
/// `x` is `[kv heads, positions, head dim]`.
fn expand_kv(x: &Tensor, n_heads: usize) -> Result<Tensor> {
    let (n_kv, lk, hd) = x.dims3()?;
    let grp = n_heads / n_kv;
    if grp == 1 {
        return Ok(x.contiguous()?);
    }
    Ok(x.unsqueeze(1)?
        .broadcast_as((n_kv, grp, lk, hd))?
        .contiguous()?
        .reshape((n_heads, lk, hd))?)
}

/// Additive causal mask `[t, start + t]`: query `start + i` sees keys `0..=start + i`.
fn causal_mask(t: usize, start: usize, device: &Device) -> Result<Tensor> {
    let lk = start + t;
    let mut mask = Vec::with_capacity(t * lk);
    for i in 0..t {
        let visible = start + i + 1;
        for j in 0..lk {
            mask.push(if j < visible { 0f32 } else { f32::NEG_INFINITY });
        }
    }
    Ok(Tensor::from_vec(mask, (t, lk), device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_matches_the_half_crate() {
        let values = [0.0f32, 1.0, -1.0, 0.1, std::f32::consts::PI, 1e-4, 12345.678, -0.717];
        for &v in &values {
            let expected = Tensor::new(&[v], &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[0];
            assert_eq!(round_to_bf16(v), expected, "value {v}");
        }
    }

    #[test]
    fn causal_mask_hides_the_future() {
        let mask = causal_mask(3, 0, &Device::Cpu).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(mask[0], [0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert_eq!(mask[1], [0.0, 0.0, f32::NEG_INFINITY]);
        assert_eq!(mask[2], [0.0, 0.0, 0.0]);
        // Continuation: two cached positions, query rows start at position 2.
        let mask = causal_mask(1, 2, &Device::Cpu).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(mask[0], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn kv_expansion_repeats_each_head_consecutively() {
        // [kv heads, positions, head dim] = [2, 2, 2]
        let x = Tensor::arange(0f32, 2.0 * 2.0 * 2.0, &Device::Cpu)
            .unwrap()
            .reshape((2, 2, 2))
            .unwrap();
        let expanded = expand_kv(&x, 4).unwrap();
        let rows = expanded.to_vec3::<f32>().unwrap();
        // Heads 0,1 come from kv head 0; heads 2,3 from kv head 1.
        assert_eq!(rows[0], rows[1]);
        assert_eq!(rows[2], rows[3]);
        assert_ne!(rows[0], rows[2]);
    }

    #[test]
    fn kv_cache_appends_in_place_and_reads_the_prefix() -> Result<()> {
        let cfg = HiggsConfig::default();
        let (nkv, hd) = (cfg.n_kv_heads, cfg.head_dim);
        let max_ctx = 8;
        let mut cache = KvCache::new(&cfg, max_ctx, &Device::Cpu)?;
        let rows = |t: usize, offset: f32| -> Result<Tensor> {
            let n = (t * nkv * hd) as f32;
            Ok(Tensor::arange(offset, offset + n, &Device::Cpu)?.reshape((t, nkv, hd))?.to_dtype(DType::F16)?)
        };
        let (k0, v0, k1, v1) = (rows(3, 0.)?, rows(3, 100.)?, rows(1, 200.)?, rows(1, 300.)?);
        cache.push(0, k0.clone(), v0.clone())?;
        let (k, _) = cache.read(0)?;
        assert_eq!(k.dims(), &[nkv, 3, hd], "the current forward's rows are readable before len advances");
        cache.len = 3; // the forward pass advances the length once all layers are written
        cache.push(0, k1.clone(), v1.clone())?;
        let (k, v) = cache.read(0)?;
        assert_eq!(k.dims(), &[nkv, 4, hd]);
        // Head-major with room for the whole context: what the fused kernel indexes.
        assert_eq!(k.stride(), &[max_ctx * hd, hd, 1]);
        let want_k = Tensor::cat(&[&k0, &k1], 0)?.transpose(0, 1)?.to_dtype(DType::F32)?;
        let want_v = Tensor::cat(&[&v0, &v1], 0)?.transpose(0, 1)?.to_dtype(DType::F32)?;
        let diff = (k.to_dtype(DType::F32)? - want_k)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);
        let diff = (v.to_dtype(DType::F32)? - want_v)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);
        Ok(())
    }

    /// The tiled fused kernel continuing a cache must reproduce the explicit
    /// causal attention over the cache plus the new block.
    #[test]
    fn fused_sdpa_block_continues_the_cache_causally() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            eprintln!("skipping: no Metal device");
            return Ok(());
        };
        let (nh, nkv, hd, start, t) = (32usize, 8, 128, 3, 5);
        let scale = 1.0 / (hd as f64).sqrt();
        let rand = |shape: (usize, usize, usize)| -> Result<Tensor> {
            Ok(Tensor::randn(0f32, 1f32, shape, &device)?.to_dtype(DType::F16)?)
        };
        let cache = |x: Tensor| -> Result<Tensor> {
            let full = Tensor::zeros((nkv, start + t, hd), DType::F16, &device)?;
            full.slice_set(&x.transpose(0, 1)?.contiguous()?, 1, 0)?;
            Ok(full.unsqueeze(0)?)
        };
        let k = cache(rand((start + t, nkv, hd))?)?;
        let v = cache(rand((start + t, nkv, hd))?)?;
        let q = rand((t, nh, hd))?.transpose(0, 1)?.unsqueeze(0)?; // [1, nh, t, hd]
        let got = nn_ops::sdpa(&q, &k, &v, None, true, scale as f32, 1.0)?
            .to_dtype(DType::F32)?
            .squeeze(0)?
            .transpose(0, 1)?
            .reshape((t, nh * hd))?;

        let expand = |x: &Tensor| -> Result<Tensor> {
            let x = x.squeeze(0)?.to_dtype(DType::F32)?; // [nkv, start + t, hd]
            Ok(x.unsqueeze(1)?.broadcast_as((nkv, nh / nkv, start + t, hd))?.reshape((nh, start + t, hd))?)
        };
        let qf = q.squeeze(0)?.to_dtype(DType::F32)?; // [nh, t, hd]
        let scores = qf.matmul(&expand(&k)?.transpose(1, 2)?)?; // [nh, t, start + t]
        let scores = (&scores * scale)?.broadcast_add(&causal_mask(t, start, &device)?.unsqueeze(0)?)?;
        let want = nn_ops::softmax_last_dim(&scores)?.matmul(&expand(&v)?)?; // [nh, t, hd]
        let want = want.transpose(0, 1)?.reshape((t, nh * hd))?;
        let (g, w) = (got.to_vec2::<f32>()?, want.to_vec2::<f32>()?);
        let top = w.iter().flatten().fold(0f32, |m, x| m.max(x.abs()));
        let err = g.iter().zip(&w).flat_map(|(g, w)| g.iter().zip(w)).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        eprintln!("sdpa block vs explicit: max abs {err:.3e} of scale {top:.2}");
        assert!(err / top < 1e-2, "max abs {err:.3e} of scale {top:.2}");
        Ok(())
    }

    /// Prefilling the prompt in two blocks through the tiled kernel must land
    /// on the hidden states and logits of one prefill over the whole prompt.
    #[test]
    fn split_prefill_matches_the_one_shot_prefill() -> Result<()> {
        let path = match std::env::var_os("HIGGS_GGUF") {
            Some(p) => std::path::PathBuf::from(p),
            None => std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/higgs-tts3-q4_k/higgs-v3-tts-q4_k.gguf"),
        };
        if !path.is_file() {
            eprintln!("skipping: {} not found; set HIGGS_GGUF", path.display());
            return Ok(());
        }
        let Ok(device) = Device::new_metal(0) else {
            eprintln!("skipping: no Metal device");
            return Ok(());
        };
        let w = crate::weights::load(&path, &device, &tts_common::NullSink)?;
        let cfg = &w.config;
        // [TTS][REF_TEXT] 你[REF_AUDIO] <frames of placeholders> [TEXT] 你[AUDIO]
        let (frames, split) = (150, 100);
        let mut prompt = vec![151667, 151680, 9707, 151679];
        prompt.extend(std::iter::repeat_n(AUDIO_PLACEHOLDER, frames + cfg.n_codebooks - 1));
        prompt.extend([151672, 9707, 13, 151670]);
        let codes: Vec<i32> = (0..frames * cfg.n_codebooks).map(|i| (i as i32 * 7919) % 1024).collect();
        let reference = ReferenceCodes { codes: &codes, frames };
        let embeds = w.embed_prompt(&prompt, Some(reference))?;
        let path = MatmulPath::Quantized;
        let mut one = KvCache::new(cfg, prompt.len(), &device)?;
        let whole = w.backbone.forward_hidden(cfg, &embeds, &mut one, path, true)?;
        let mut two = KvCache::new(cfg, prompt.len(), &device)?;
        let head = w.backbone.forward_hidden(cfg, &embeds.narrow(0, 0, split)?, &mut two, path, true)?;
        let tail = w.backbone.forward_hidden(cfg, &embeds.narrow(0, split, prompt.len() - split)?, &mut two, path, true)?;
        assert_eq!(two.len(), one.len());

        // `last_logits` takes the last position's `[d_model]` hidden state.
        let logits = |hidden: &Tensor| -> Result<Vec<Vec<f32>>> {
            let last = hidden.narrow(0, hidden.dim(0)? - 1, 1)?.squeeze(0)?;
            Ok(w.backbone.last_logits(cfg, &last, path)?.to_vec2::<f32>()?)
        };
        let (whole_logits, tail_logits) = (logits(&whole)?, logits(&tail)?);
        let (whole, head, tail) = (whole.to_vec2::<f32>()?, head.to_vec2::<f32>()?, tail.to_vec2::<f32>()?);
        let mut worst = 0f32;
        for (x, y) in whole[..split].iter().zip(&head).chain(whole[split..].iter().zip(&tail)) {
            let scale = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let err = x.iter().zip(y).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            worst = worst.max(err / scale);
        }
        eprintln!("split prefill: worst hidden-state gap {worst:.2e} of scale");
        assert!(worst < 0.05, "relative hidden-state gap {worst} exceeds 5%");
        let scale = whole_logits.iter().flatten().fold(0f32, |m, x| m.max(x.abs()));
        let err = whole_logits.iter().zip(&tail_logits).flat_map(|(a, b)| a.iter().zip(b)).fold(0f32, |e, (x, y)| e.max((x - y).abs()));
        eprintln!("split prefill: logits max abs {err:.2e} of scale {scale:.1}");
        assert!(err / scale < 0.05, "relative logits gap {} exceeds 5%", err / scale);
        for c in 0..whole_logits.len() {
            let pick = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(pick(&whole_logits[c]), pick(&tail_logits[c]), "codebook {c}: greedy pick changes when the prefill is split");
        }
        Ok(())
    }

    /// The contiguous-row RoPE must be the NeoX rotation on the halved pairs.
    #[test]
    fn rope_matches_the_halved_pair_formula() -> Result<()> {
        let (t, h, hd) = (5, 4, 16);
        let half = hd / 2;
        let x = Tensor::randn(0f32, 1f32, (t, h, hd), &Device::Cpu)?;
        let cos = Tensor::randn(0f32, 1f32, (t, 1, half), &Device::Cpu)?;
        let sin = Tensor::randn(0f32, 1f32, (t, 1, half), &Device::Cpu)?;
        let x1 = x.narrow(2, 0, half)?;
        let x2 = x.narrow(2, half, half)?;
        let want = Tensor::cat(
            &[&x1.broadcast_mul(&cos)?.sub(&x2.broadcast_mul(&sin)?)?, &x2.broadcast_mul(&cos)?.add(&x1.broadcast_mul(&sin)?)?],
            2,
        )?;
        let got = rotate_half(&x, &cos, &sin)?;
        let (w, g) = (want.to_vec3::<f32>()?, got.to_vec3::<f32>()?);
        assert_eq!(w, g, "bitwise");
        Ok(())
    }

    /// The fused vector kernel over an F16 cache must reproduce the explicit
    /// GQA attention (consecutive head groups) in F32.
    #[test]
    fn fused_sdpa_matches_explicit_gqa() -> Result<()> {
        let Ok(device) = Device::new_metal(0) else {
            eprintln!("skipping: no Metal device");
            return Ok(());
        };
        let (nh, nkv, hd, l) = (32usize, 8, 128, 11);
        let scale = 1.0 / (hd as f64).sqrt();
        let q = Tensor::randn(0f32, 1f32, (1, nh, hd), &device).unwrap().to_dtype(DType::F16).unwrap().transpose(0, 1).unwrap().unsqueeze(0).unwrap();
        // K and V live in `[kv heads, max_ctx, hd]` buffers like the cache;
        // the kernel must read the `l`-position view of them.
        let max_ctx = 2 * l;
        let cache = |t: Tensor| -> Result<Tensor> {
            let t = t.transpose(0, 1)?.contiguous()?;
            let full = Tensor::zeros((nkv, max_ctx, hd), DType::F16, t.device())?;
            full.slice_set(&t, 1, 0)?;
            Ok(full.narrow(1, 0, l)?.unsqueeze(0)?)
        };
        let k = cache(Tensor::randn(0f32, 1f32, (l, nkv, hd), &device)?.to_dtype(DType::F16)?).unwrap();
        let v = cache(Tensor::randn(0f32, 1f32, (l, nkv, hd), &device)?.to_dtype(DType::F16)?).unwrap();
        let got = nn_ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.0).unwrap().to_dtype(DType::F32).unwrap().reshape((1, nh * hd)).unwrap();

        let expand = |t: &Tensor| -> Result<Tensor> {
            let t = t.squeeze(0)?.to_dtype(DType::F32)?;
            Ok(t.unsqueeze(1)?.broadcast_as((nkv, nh / nkv, l, hd))?.reshape((nh, l, hd))?)
        };
        let qf = q.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?; // [nh, hd]
        let scores = qf.unsqueeze(1)?.matmul(&expand(&k)?.transpose(1, 2)?)?; // [nh, 1, l]
        let probs = nn_ops::softmax_last_dim(&(scores * scale)?)?;
        let want = probs.matmul(&expand(&v)?)?.squeeze(1)?.reshape((1, nh * hd))?;
        let (g, w) = (got.to_vec2::<f32>().unwrap(), want.to_vec2::<f32>().unwrap());
        let top = w[0].iter().fold(0f32, |m, x| m.max(x.abs()));
        let err = g[0].iter().zip(&w[0]).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        eprintln!("sdpa vs explicit: max abs {err:.3e} of scale {top:.2}");
        assert!(err / top < 1e-2, "max abs {err:.3e} of scale {top:.2}");
        Ok(())
    }
}
