//! Performance probe for the Higgs TTS 3 engine: every number the
//! performance table in TECHNICAL.md quotes, from one command.
//!
//! cargo run -p higgs-tts --features metal --release --example perf_probe -- \
//!     <model.gguf> <tokenizer.json> [iters=20] [cpu|metal|cuda|auto]
//!
//! Sections: the decode step at three cache lengths and its in-place cache
//! append, the weight reads that bound it, the fused-attention floor,
//! prefill at three lengths, the tiled prefill attention and the elementwise
//! work around the matmuls, the prefill split, a QMatMul sweep over the
//! batch size and the Acoustic Decoder. Each section is warmed up once and
//! timed over `iters` runs with a single device sync at the end, so the
//! numbers are device time rather than launch latency. `PERF_EXPLICIT=1`
//! runs the explicit attention path instead of the fused kernels.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::ops as nn_ops;
use higgs_tts::backbone::{KvCache, ReferenceCodes};
use higgs_tts::device::select_device;
use higgs_tts::prompt::{build_prompt, Reference};
use higgs_tts::tokenizer::HiggsTokenizer;
use higgs_tts::weights::{self, Weights};
use std::path::PathBuf;
use std::time::Instant;
use tts_common::NullSink;

const STEP_LENGTHS: [usize; 3] = [300, 540, 1100];
const BATCH_SIZES: [usize; 8] = [1, 2, 4, 7, 8, 14, 16, 32];
const CODEC_FRAMES: usize = 250;

fn sync(device: &Device) -> candle_core::Result<()> {
    match device {
        #[cfg(feature = "metal")]
        Device::Metal(d) => d.flush_and_wait_current(),
        other => other.synchronize(),
    }
}

struct Reporter {
    rows: Vec<(&'static str, String, f64, String)>,
}

impl Reporter {
    fn new() -> Self {
        Reporter { rows: Vec::new() }
    }

    /// Warm up once, then time `iters` runs with one device sync at the end.
    /// Returns the milliseconds per run.
    fn bench<R>(&mut self, device: &Device, section: &'static str, label: String, iters: usize, mut f: impl FnMut() -> R) -> f64 {
        std::hint::black_box(f());
        sync(device).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(f());
        }
        sync(device).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        self.rows.push((section, label, ms, String::new()));
        ms
    }

    fn add(&mut self, section: &'static str, label: String, ms: f64, note: String) {
        self.rows.push((section, label, ms, note));
    }

    fn print(&self) {
        let mut last = "";
        for (section, label, ms, note) in &self.rows {
            if *section != last {
                println!("\n[{section}]");
                last = section;
            }
            println!("  {label:<40} {ms:9.2} ms  {note}");
        }
    }
}

fn rotate_half(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let half = x.dim(2)? / 2;
    let heads = x.dim(1)?;
    let cos = Tensor::cat(&[cos, cos], 2)?;
    let sin = Tensor::cat(&[&sin.affine(-1., 0.)?, sin], 2)?;
    let (cos, sin) = (Tensor::cat(&vec![cos; heads], 1)?, Tensor::cat(&vec![sin; heads], 1)?);
    let swapped = Tensor::cat(&[&x.narrow(2, half, half)?, &x.narrow(2, 0, half)?], 2)?;
    x.mul(&cos)?.add(&swapped.mul(&sin)?)
}

/// One prefill with a random `ref_frames`-frame reference, timed on its own.
fn prefill(w: &Weights, tok: &HiggsTokenizer, device: &Device, ref_frames: usize) -> Result<(KvCache, usize, f64)> {
    let n = w.config.n_codebooks;
    let codes: Vec<i32> = (0..ref_frames * n).map(|i| (i as i32 * 7919) % 1024).collect();
    let prompt = build_prompt(
        tok,
        "这是一段用于测速的文本。",
        Reference { transcript: Some("参考音频的文本。"), audio_slots: Some(ref_frames + n - 1) },
    )?;
    let mut cache = KvCache::new(&w.config, prompt.len() + 64, device)?;
    sync(device)?;
    let t0 = Instant::now();
    let _ = w.prefill(&prompt, Some(ReferenceCodes { codes: &codes, frames: ref_frames }), &mut cache)?;
    sync(device)?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((cache, prompt.len(), ms))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: perf_probe <model.gguf> <tokenizer.json> [iters=20] [cpu|metal|cuda|auto]";
    let gguf = PathBuf::from(args.get(1).context(usage)?);
    let tok_path = PathBuf::from(args.get(2).context(usage)?);
    let iters: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(20);
    let device = select_device(args.get(4).map(String::as_str).unwrap_or("auto"))?;
    let t0 = Instant::now();
    let mut w = weights::load(&gguf, &device, &NullSink)?;
    w.fused_attention = std::env::var("PERF_EXPLICIT").is_err();
    println!(
        "device {device:?}, iters {iters}, {} step attention, model loaded in {:.1} s",
        if w.fused_attention { "fused" } else { "explicit" },
        t0.elapsed().as_secs_f64()
    );
    let tok = HiggsTokenizer::load(&tok_path)?;
    let cfg = &w.config;
    let (nh, nkv, hd, d, n, ff, nl) =
        (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_model, cfg.n_codebooks, cfg.ff_dim, cfg.n_layers);
    let mut rep = Reporter::new();

    // [step] the real decode step after a reference of roughly L - 40 frames
    let step_codes: Vec<i32> = (0..n).map(|c| (c * 131) as i32).collect();
    let mut caches = Vec::new();
    for &l in &STEP_LENGTHS {
        let (mut cache, positions, prefill_ms) = prefill(&w, &tok, &device, l - 40)?;
        let len = cache.len();
        rep.add("prefill", format!("{positions} positions, single run"), prefill_ms, String::new());
        rep.bench(&device, "step", format!("L={len}"), iters, || {
            w.step(&step_codes, &mut cache).unwrap()
        });
        let k = Tensor::randn(0f32, 1f32, (len, nkv, hd), &device)?.to_dtype(DType::F16)?;
        let row = k.narrow(0, 0, 1)?.transpose(0, 1)?.contiguous()?;
        let full = Tensor::zeros((nkv, len + 64, hd), DType::F16, &device)?;
        rep.bench(&device, "step glue", format!("append one row in place, k,v x36 at L={len}"), iters, || {
            for _ in 0..nl {
                full.slice_set(&row, 1, len)?;
                full.slice_set(&row, 1, len)?;
            }
            Ok::<_, candle_core::Error>(())
        });
        caches.push(cache);
    }

    // [weights] the QMatMul reads that bound the step: 7 matrices x 36 layers
    let x = Tensor::randn(0f32, 1f32, (1, d), &device)?;
    let x_o = Tensor::randn(0f32, 1f32, (1, nh * hd), &device)?;
    let x_ff = Tensor::randn(0f32, 1f32, (1, ff), &device)?;
    let qkvo_bytes = (nl * (2 * d * nh * hd + 2 * d * nkv * hd)) as f64 * 0.5625;
    let mlp_bytes = (nl * 3 * d * ff) as f64 * 0.5625;
    let t_qkvo = rep.bench(&device, "weights", "q/k/v/o x36 at m=1".into(), iters, || {
        for l in &w.backbone.layers {
            let _ = (l.attn_q.w.forward(&x)?, l.attn_k.w.forward(&x)?, l.attn_v.w.forward(&x)?, l.attn_output.w.forward(&x_o)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    let t_mlp = rep.bench(&device, "weights", "gate/up/down x36 at m=1".into(), iters, || {
        for l in &w.backbone.layers {
            let _ = (l.ffn_gate.w.forward(&x)?, l.ffn_up.w.forward(&x)?, l.ffn_down.w.forward(&x_ff)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    let t_head = rep.bench(&device, "weights", "fused_head at m=1".into(), iters, || {
        w.backbone.fused_head.forward(&x)
    });
    rep.add("weights", "q/k/v/o bandwidth".into(), t_qkvo, format!("{:.0} GB/s", qkvo_bytes / (t_qkvo / 1e3) / 1e9));
    rep.add("weights", "gate/up/down bandwidth".into(), t_mlp, format!("{:.0} GB/s", mlp_bytes / (t_mlp / 1e3) / 1e9));
    rep.add("weights", "total per step".into(), t_qkvo + t_mlp + t_head, String::new());

    // [attention floor] the fused vector kernel x36, the same block the step
    // runs once per layer
    let scale = 1f32 / (hd as f32).sqrt();
    let q4 = Tensor::randn(0f32, 1f32, (1, nh, hd), &device)?.to_dtype(DType::F16)?.unsqueeze(2)?;
    for cache in &caches {
        let l = cache.len();
        let k = Tensor::randn(0f32, 1f32, (l, nkv, hd), &device)?.to_dtype(DType::F16)?;
        let v = Tensor::randn(0f32, 1f32, (l, nkv, hd), &device)?.to_dtype(DType::F16)?;
        let k4 = k.transpose(0, 1)?.unsqueeze(0)?;
        let v4 = v.transpose(0, 1)?.unsqueeze(0)?;
        rep.bench(&device, "attention floor", format!("sdpa x36 at L={l}"), iters, || {
            for _ in 0..nl {
                let o = nn_ops::sdpa(&q4, &k4, &v4, None, false, scale, 1.0).unwrap();
                let _ = o.to_dtype(DType::F32).unwrap().reshape((1, nh * hd)).unwrap();
            }
        });
    }

    // [prefill attention] the tiled kernel x36 over a cache the block
    // continues, with and without the transposes around it
    let p_iters = 3;
    let t = STEP_LENGTHS[1];
    let cache_l = t + 64;
    let kc = Tensor::randn(0f32, 1f32, (nkv, cache_l, hd), &device)?.to_dtype(DType::F16)?;
    let vc = Tensor::randn(0f32, 1f32, (nkv, cache_l, hd), &device)?.to_dtype(DType::F16)?;
    let kv = kc.narrow(1, 0, t)?.unsqueeze(0)?;
    let vv = vc.narrow(1, 0, t)?.unsqueeze(0)?;
    let qt = Tensor::randn(0f32, 1f32, (1, nh, t, hd), &device)?.to_dtype(DType::F16)?;
    let q3 = qt.squeeze(0)?.transpose(0, 1)?;
    rep.bench(&device, "prefill attention", format!("sdpa tiled x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = nn_ops::sdpa(&qt, &kv, &vv, None, true, scale, 1.0)?;
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill attention", format!("same, with q and out transposes, t={t}"), p_iters, || {
        for _ in 0..nl {
            let q = q3.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
            let o = nn_ops::sdpa(&q, &kv, &vv, None, true, scale, 1.0)?;
            let _ = o.to_dtype(DType::F32)?.squeeze(0)?.transpose(0, 1)?.contiguous()?;
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill attention", format!("same, with q strided and out gathered by cat of head slices, t={t}"), p_iters, || {
        for _ in 0..nl {
            let o = nn_ops::sdpa(&qt, &kv, &vv, None, true, scale, 1.0)?.to_dtype(DType::F32)?.squeeze(0)?; // [nh, t, hd]
            let heads: Vec<Tensor> = (0..nh).map(|h| -> candle_core::Result<Tensor> { o.narrow(0, h, 1)?.squeeze(0) }).collect::<candle_core::Result<Vec<_>>>()?;
            let _ = Tensor::cat(&heads, 1)?;
        }
        Ok::<_, candle_core::Error>(())
    });
    // [prefill glue] the per-layer elementwise work around the matmuls,
    // which only runs on contiguous operands: a binary op with a stride-0
    // operand takes the strided Metal kernel at about a tenth of the speed
    let half = hd / 2;
    let qa = Tensor::randn(0f32, 1f32, (t, nh, hd), &device)?;
    let ka = Tensor::randn(0f32, 1f32, (t, nkv, hd), &device)?;
    let cos = Tensor::randn(0f32, 1f32, (t, 1, half), &device)?;
    let sin = Tensor::randn(0f32, 1f32, (t, 1, half), &device)?;
    rep.bench(&device, "prefill glue", format!("rope on q and k x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = (rotate_half(&qa, &cos, &sin)?, rotate_half(&ka, &cos, &sin)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("  rope: cos/sin tables expanded by cat, q and k x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let cos2 = Tensor::cat(&[&cos, &cos], 2)?;
            let sin2 = Tensor::cat(&[&sin.affine(-1., 0.)?, &sin], 2)?;
            let _ = (Tensor::cat(&vec![cos2; nh], 1)?, Tensor::cat(&vec![sin2; nh], 1)?);
            let cos2 = Tensor::cat(&[&cos, &cos], 2)?;
            let sin2 = Tensor::cat(&[&sin.affine(-1., 0.)?, &sin], 2)?;
            let _ = (Tensor::cat(&vec![cos2; nkv], 1)?, Tensor::cat(&vec![sin2; nkv], 1)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("  rope: swapped halves by cat, q and k x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = (
                Tensor::cat(&[&qa.narrow(2, half, half)?, &qa.narrow(2, 0, half)?], 2)?,
                Tensor::cat(&[&ka.narrow(2, half, half)?, &ka.narrow(2, 0, half)?], 2)?,
            );
        }
        Ok::<_, candle_core::Error>(())
    });
    let cos2 = Tensor::cat(&[&cos, &cos], 2)?;
    let sin2 = Tensor::cat(&[&sin.affine(-1., 0.)?, &sin], 2)?;
    let cos_q = Tensor::cat(&vec![cos2; nh], 1)?;
    let sin_q = Tensor::cat(&vec![sin2; nh], 1)?;
    let swapped = Tensor::cat(&[&qa.narrow(2, half, half)?, &qa.narrow(2, 0, half)?], 2)?;
    rep.bench(&device, "prefill glue", format!("  rope: two muls + add on q, contiguous x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = qa.mul(&cos_q)?.add(&swapped.mul(&sin_q)?)?;
        }
        Ok::<_, candle_core::Error>(())
    });
    let xa = Tensor::randn(0f32, 1f32, (t, d), &device)?;
    rep.bench(&device, "prefill glue", format!("rms_norm [t, d] x36 at t={t}"), p_iters, || {
        for l in &w.backbone.layers {
            let _ = nn_ops::rms_norm(&xa, &l.attn_norm, 1e-6)?;
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("residual add [t, d] x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = (&xa + &xa)?;
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("q/k rms_norm on [t, heads, hd] x36 at t={t}"), p_iters, || {
        for l in &w.backbone.layers {
            let _ = (nn_ops::rms_norm(&qa, &l.attn_q_norm, 1e-6)?, nn_ops::rms_norm(&ka, &l.attn_k_norm, 1e-6)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("k to F16 + transpose contiguous [t, nkv, hd] x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = ka.to_dtype(DType::F16)?.transpose(0, 1)?.contiguous()?;
        }
        Ok::<_, candle_core::Error>(())
    });
    let bias = |rows: usize, out: usize| -> Result<(Tensor, Tensor, Tensor)> {
        let b = Tensor::randn(0f32, 1f32, (out,), &device)?;
        let x = Tensor::randn(0f32, 1f32, (rows, out), &device)?;
        Ok((x.clone(), b.broadcast_as((rows, out))?.contiguous()?, b))
    };
    let (xg, bg, b) = bias(t, d)?;
    let (xf, bf, _) = bias(t, ff)?;
    rep.bench(&device, "prefill glue", format!("bias add [t, d]+[d], repeated, q/k/v/o x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            for _ in 0..4 {
                let _ = xg.add(&bg)?;
            }
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("bias add [t, ff]+[ff], repeated, gate/up x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            for _ in 0..2 {
                let _ = xf.add(&bf)?;
            }
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("bias repeat [d] to [t, d], q/k/v/o x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            for _ in 0..4 {
                let _ = b.broadcast_as((t, d))?.contiguous()?;
            }
        }
        Ok::<_, candle_core::Error>(())
    });
    rep.bench(&device, "prefill glue", format!("silu*up on [t, ff] x36 at t={t}"), p_iters, || {
        for _ in 0..nl {
            let _ = (&xf * &xf)?.silu()?;
        }
        Ok::<_, candle_core::Error>(())
    });

    // [prefill split] the MM path over the same matrices at m=526
    let t = STEP_LENGTHS[1];
    let xt = Tensor::randn(0f32, 1f32, (t, d), &device)?;
    let xt_o = Tensor::randn(0f32, 1f32, (t, nh * hd), &device)?;
    let xt_ff = Tensor::randn(0f32, 1f32, (t, ff), &device)?;
    let p_qkvo = rep.bench(&device, "prefill split", format!("q/k/v/o x36 at m={t}"), p_iters, || {
        for l in &w.backbone.layers {
            let _ = (l.attn_q.w.forward(&xt)?, l.attn_k.w.forward(&xt)?, l.attn_v.w.forward(&xt)?, l.attn_output.w.forward(&xt_o)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    let p_mlp = rep.bench(&device, "prefill split", format!("gate/up/down x36 at m={t}"), p_iters, || {
        for l in &w.backbone.layers {
            let _ = (l.ffn_gate.w.forward(&xt)?, l.ffn_up.w.forward(&xt)?, l.ffn_down.w.forward(&xt_ff)?);
        }
        Ok::<_, candle_core::Error>(())
    });
    let flops = 2.0 * (nl as f64) * (4.0 * (d * nh * hd) as f64 + 3.0 * (d * ff) as f64) * t as f64;
    rep.add(
        "prefill split",
        "effective throughput".into(),
        p_qkvo + p_mlp,
        format!("{:.2} TFLOPS", flops / ((p_qkvo + p_mlp) / 1e3) / 1e12),
    );

    // [qmatmul batch sweep] what one step of m sequences costs in the MM path
    for &m in &BATCH_SIZES {
        let xm = Tensor::randn(0f32, 1f32, (m, d), &device)?;
        let xm_o = Tensor::randn(0f32, 1f32, (m, nh * hd), &device)?;
        let xm_ff = Tensor::randn(0f32, 1f32, (m, ff), &device)?;
        let ms = rep.bench(&device, "qmatmul batch sweep", format!("m={m:<2} all 7 matrices x36"), iters, || {
            for l in &w.backbone.layers {
                let _ = (l.attn_q.w.forward(&xm)?, l.attn_k.w.forward(&xm)?, l.attn_v.w.forward(&xm)?, l.attn_output.w.forward(&xm_o)?);
                let _ = (l.ffn_gate.w.forward(&xm)?, l.ffn_up.w.forward(&xm)?, l.ffn_down.w.forward(&xm_ff)?);
            }
            Ok::<_, candle_core::Error>(())
        });
        let last = rep.rows.len() - 1;
        rep.rows[last].3 = format!("{:.2} ms per sequence, {:.1}x the reads of m=1", ms / m as f64, (t_qkvo + t_mlp) * m as f64 / ms);
    }

    // [glue] norm / rope / swiglu over one step, x36
    let g = Tensor::randn(0f32, 1f32, (1, ff), &device)?;
    let u = Tensor::randn(0f32, 1f32, (1, ff), &device)?;
    let qh = Tensor::randn(0f32, 1f32, (1, nh, hd), &device)?;
    let cos = Tensor::randn(0f32, 1f32, (1, 1, hd / 2), &device)?;
    let sin = Tensor::randn(0f32, 1f32, (1, 1, hd / 2), &device)?;
    let l0 = &w.backbone.layers[0];
    rep.bench(&device, "glue", "norm / rope / swiglu x36".into(), iters, || {
        for _ in 0..nl {
            let normed = nn_ops::rms_norm(&x, &l0.attn_norm, 1e-6).unwrap();
            let _ = rotate_half(&rotate_half(&qh, &cos, &sin).unwrap(), &cos, &sin).unwrap();
            let xr = x.add(&normed).unwrap();
            let _ = nn_ops::rms_norm(&xr, &l0.ffn_norm, 1e-6).unwrap();
            let _ = (g.silu().unwrap() * &u).unwrap();
            let _ = xr.add(&normed).unwrap();
        }
    });

    // [codec] the Acoustic Decoder on CODEC_FRAMES random frames
    let codes: Vec<i32> = (0..CODEC_FRAMES * n).map(|i| (i as i32 * 7919) % 1024).collect();
    let codec_ms = rep.bench(&device, "codec", format!("decode {CODEC_FRAMES} frames (10 s audio)"), 3, || {
        w.decode_acoustic(&codes, CODEC_FRAMES).unwrap()
    });
    rep.rows.last_mut().unwrap().3 = format!("real-time factor {:.2}", codec_ms / 1e4);

    rep.print();
    Ok(())
}
