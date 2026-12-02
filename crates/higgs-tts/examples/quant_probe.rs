//! Quantization probe: load a Higgs TTS GGUF on a device and check the
//! quantized kernels against CPU F32 references — the seven matrices of
//! backbone layer 0 plus the fused head through `QMatMul` (quantized kernel
//! and `forward_via_f16`), and the quantized embedding lookups of
//! `token_embd` / `fused_embed`. Prints max errors and timings; exits
//! non-zero when an error exceeds the tolerance (which would point at a
//! wrong layout rather than quantization noise).
//!
//! cargo run -p higgs-tts --features metal --release --example quant_probe -- \
//!     <model.gguf> [cpu|metal|cuda|auto]

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use higgs_tts::device::select_device;
use higgs_tts::weights::{self, Weights};
use std::path::PathBuf;
use std::time::Instant;
use tts_common::{Progress, ProgressSink};

/// Max abs error relative to the largest reference output; Q4_K/Q4_0 kernels
/// sit well below this, a transposed or mis-strided weight does not.
const TOLERANCE: f64 = 0.02;

struct StderrSink;

impl ProgressSink for StderrSink {
    fn progress(&self, p: Progress) {
        eprintln!("[progress] {p:?}");
    }
    fn log(&self, msg: &str) {
        eprintln!("[load] {msg}");
    }
}

/// Deterministic inputs in [-1, 1].
struct Lcg(u64);

impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / 2f32.powi(24)) * 2.0 - 1.0
    }

    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn rand_tensor(device: &Device, shape: &[usize], rng: &mut Lcg) -> Result<Tensor> {
    let n = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
    Ok(Tensor::from_vec(v, shape, device)?)
}

/// (max abs error, that relative to the largest reference value)
fn error(got: &Tensor, want: &Tensor) -> Result<(f64, f64)> {
    let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let want = want.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let top = want.abs()?.max_all()?.to_scalar::<f32>()? as f64;
    let abs = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()? as f64;
    Ok((abs, if top > 0.0 { abs / top } else { 0.0 }))
}

fn reference_weight(w: &candle_core::quantized::QMatMul) -> Result<Tensor> {
    use candle_core::quantized::QMatMul;
    Ok(match w {
        QMatMul::QTensor(t) => t.dequantize(&t.device())?,
        QMatMul::Tensor(t) => t.clone(),
        QMatMul::TensorF16(t) => t.to_dtype(DType::F32)?,
    }
    .to_device(&Device::Cpu)?)
}

/// Commit and wait for the GPU work; `Device::synchronize` alone does not
/// commit the in-progress Metal command buffer.
fn sync(device: &Device) -> candle_core::Result<()> {
    match device {
        #[cfg(feature = "metal")]
        Device::Metal(d) => d.flush_and_wait_current().map_err(candle_core::Error::from),
        other => other.synchronize(),
    }
}

fn probe_matmul(label: &str, w: &candle_core::quantized::QMatMul, inn: usize, m: usize, device: &Device, rng: &mut Lcg) -> Result<bool> {
    let x = rand_tensor(device, &[m, inn], rng)?;
    let w_ref = reference_weight(w)?;
    let want = x.to_device(&Device::Cpu)?.matmul(&w_ref.t()?)?;
    let variants = [("quantized kernel", false), ("via f16", true)];
    let mut ok = true;
    for (name, via_f16) in variants {
        let run = || if via_f16 { w.forward_via_f16(&x) } else { w.forward(&x) };
        std::hint::black_box(run())?;
        sync(device)?;
        let t0 = Instant::now();
        let got = run()?;
        sync(device)?;
        let dt = t0.elapsed();
        let (abs, rel) = error(&got, &want)?;
        let verdict = if rel < TOLERANCE { "ok" } else { "FAIL" };
        println!("  {label:<22} {name:<17} m={m:<4} max_abs {abs:.2e}  rel {rel:.2e}  {verdict}  ({dt:.1?})");
        ok &= rel < TOLERANCE;
    }
    Ok(ok)
}

fn probe_embedding(label: &str, table: &candle_core::quantized::QTensor, rows: usize, n: usize, device: &Device, rng: &mut Lcg) -> Result<bool> {
    let ids: Vec<u32> = (0..n).map(|_| rng.below(rows) as u32).collect();
    let ids = Tensor::from_vec(ids, n, device)?;
    let want = table.dequantize(device)?.index_select(&ids, 0)?;
    sync(device)?;
    let t0 = Instant::now();
    let got = table.embedding(&ids)?;
    sync(device)?;
    let dt = t0.elapsed();
    let (abs, rel) = error(&got, &want)?;
    let verdict = if abs < 1e-3 { "ok" } else { "FAIL" };
    println!("  {label:<22} {:<17} n={n:<4} shape {:?} max_abs {abs:.2e}  rel {rel:.2e}  {verdict}  ({dt:.1?})", "embedding", got.dims());
    Ok(abs < 1e-3)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .cloned()
        .or_else(|| std::env::var("HIGGS_GGUF").ok())
        .context("usage: quant_probe <model.gguf> [cpu|metal|cuda|auto]")?;
    let device = select_device(args.get(2).map(String::as_str).unwrap_or("auto"))?;
    println!("device: {device:?}");
    let t0 = Instant::now();
    let w = weights::load(&PathBuf::from(&path), &device, &StderrSink)?;
    println!("loaded {} in {:.1?}", path, t0.elapsed());

    let Weights { backbone, config: cfg, .. } = &w;
    let layer = &backbone.layers[0];
    let d = cfg.d_model;
    let q = cfg.head_dim * cfg.n_heads;
    let ff = cfg.ff_dim;
    let mats = [
        ("blk.0.attn_q", &layer.attn_q.w, d),
        ("blk.0.attn_k", &layer.attn_k.w, d),
        ("blk.0.attn_v", &layer.attn_v.w, d),
        ("blk.0.attn_output", &layer.attn_output.w, q),
        ("blk.0.ffn_gate", &layer.ffn_gate.w, d),
        ("blk.0.ffn_up", &layer.ffn_up.w, d),
        ("blk.0.ffn_down", &layer.ffn_down.w, ff),
        ("fused_head", &backbone.fused_head, d),
    ];
    let mut rng = Lcg(0x5eed);
    let mut ok = true;
    for (label, w, inn) in mats {
        for m in [1usize, 16, 256] {
            ok &= probe_matmul(label, w, inn, m, &device, &mut rng)?;
        }
    }
    let (vocab, _) = backbone.token_embd.shape().dims2()?;
    let (fused, _) = backbone.fused_embed.shape().dims2()?;
    println!("embedding tables: token_embd {vocab} rows, fused_embed {fused} rows, dtype {:?}", backbone.token_embd.dtype());
    for n in [1usize, 64, 4096] {
        ok &= probe_embedding("token_embd", &backbone.token_embd, vocab, n, &device, &mut rng)?;
        ok &= probe_embedding("fused_embed", &backbone.fused_embed, fused, n, &device, &mut rng)?;
    }
    if !ok {
        bail!("probe found errors above the {TOLERANCE} tolerance");
    }
    println!("all probes within tolerance");
    Ok(())
}
