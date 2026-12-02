//! Polyphase Kaiser-windowed sinc resampler, ported from the reference
//! implementation's `core/audio_resample.cpp` (β = 8.6, 14 sinc zeros). The
//! semantic branch only sees 16 kHz audio, so the reference's exact filter
//! matters for code parity: a different resampler perturbs the semantic
//! features even though it is acoustically equivalent.
//!
//! Note the reference scales the output by `max(L, M)`, not by the actual
//! upsample factor `L`. For 24 → 16 kHz (`L = 2, M = 3`) that amplifies the
//! signal by 1.5×. It is kept verbatim: the oracle feeds the semantic branch
//! with the same 1.5×-louder audio, and its feature extractor normalises
//! afterwards.

/// Modified Bessel function of the first kind, order 0.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let xx_4 = x * x / 4.0;
    for k in 1..50 {
        term *= xx_4 / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-15 {
            break;
        }
    }
    sum
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Kaiser-windowed sinc taps for an `l:m` up/down-sampling ratio.
fn build_filter(l: usize, m: usize, num_zeros: usize, kaiser_beta: f64) -> Vec<f32> {
    let up = l.max(m);
    let half_len = num_zeros * up;
    let total_len = 2 * half_len + 1;
    let cutoff = 1.0 / up as f64;
    let i0_beta = bessel_i0(kaiser_beta);
    (0..total_len)
        .map(|n| {
            let k = n as f64 - half_len as f64;
            let sinc_arg = k * cutoff;
            let sinc = if k == 0.0 {
                1.0
            } else {
                (std::f64::consts::PI * sinc_arg).sin() / (std::f64::consts::PI * sinc_arg)
            };
            let t = k / half_len as f64;
            let w_arg = kaiser_beta * (1.0 - t * t).max(0.0).sqrt();
            let window = bessel_i0(w_arg) / i0_beta;
            (sinc * window * cutoff) as f32
        })
        .collect()
}

/// Resample `input` from `src_rate` to `dst_rate`; the output has
/// `ceil(n · dst / src)` samples.
pub fn resample_polyphase(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    const NUM_ZEROS: usize = 14;
    const KAISER_BETA: f64 = 8.6;
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }
    let n_in = input.len();
    let (src, dst) = (src_rate as usize, dst_rate as usize);
    let g = gcd(src, dst);
    let l = dst / g;
    let m = src / g;
    let n_out = (n_in * dst + src - 1) / src;
    if n_out == 0 {
        return Vec::new();
    }
    let h = build_filter(l, m, NUM_ZEROS, KAISER_BETA);
    let half_len = (h.len() - 1) / 2;
    let up = l.max(m);
    let mut out = vec![0f32; n_out];
    for (i, o) in out.iter_mut().enumerate() {
        let i_up = i * m;
        let j_center = i_up / l;
        let phase = i_up % l;
        let j_min = j_center.saturating_sub(NUM_ZEROS);
        let j_max = (j_center + NUM_ZEROS + 1).min(n_in - 1);
        let mut s = 0f64;
        for j in j_min..=j_max {
            let tap = (j_center as isize - j as isize) * l as isize + phase as isize + half_len as isize;
            if tap < 0 || tap >= h.len() as isize {
                continue;
            }
            s += input[j] as f64 * h[tap as usize] as f64;
        }
        *o = (s * up as f64) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_lengths_round_up_and_identity_passes_through() {
        let x = vec![0.25f32; 24_000];
        assert_eq!(resample_polyphase(&x, 24_000, 16_000).len(), 16_000);
        let short = vec![0.1f32; 5];
        assert_eq!(resample_polyphase(&short, 24_000, 16_000).len(), 4);
        assert_eq!(resample_polyphase(&short, 16_000, 16_000), short);
    }

    #[test]
    fn a_one_khz_tone_keeps_its_frequency() {
        let sr = 24_000u32;
        let f = 1_000.0f32;
        let x: Vec<f32> = (0..sr)
            .map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / sr as f32).sin())
            .collect();
        let y = resample_polyphase(&x, sr, 16_000);
        assert_eq!(y.len(), 16_000);
        // zero crossings in the interior ≈ 2·f·duration
        let crossings = y[160..y.len() - 160]
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
        assert!((crossings as f32 - 2.0 * f * 0.98).abs() < 8.0, "crossings {crossings}");
        // The reference's max(L, M) gain scales a unit sine to 1.5 peak.
        let peak = y.iter().fold(0f32, |m, &v| m.max(v.abs()));
        assert!((peak - 1.5).abs() < 1e-2, "peak {peak}");
    }

    #[test]
    fn dc_survives_the_interior_with_the_reference_gain() {
        let x = vec![0.5f32; 24_000];
        let y = resample_polyphase(&x, 24_000, 16_000);
        let mid = &y[100..y.len() - 100];
        // Flat DC in, flat DC out — at the reference's 1.5× gain (the finite
        // 14-zero window lands the settled value at ≈ 0.7492).
        let err: f32 = mid.iter().map(|v| (v - 0.75).abs()).sum::<f32>() / mid.len() as f32;
        assert!(err < 2e-3, "dc error {err}");
    }
}
