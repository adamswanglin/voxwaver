//! Edge trimming and joining of chunk audio.

/// RMS level under which a 10 ms window counts as silence (dBFS). The
/// decoder's own noise floor sits near -66 dBFS, so the reference CLI's
/// -100 dB never triggers here; this stays clear of that floor.
pub const SILENCE_DB: f32 = -55.0;
const WINDOW_MS: usize = 10;
/// Silence kept before the first and after the last voiced window, so the
/// speech does not start or stop abruptly.
const KEEP_HEAD_MS: usize = 80;
const KEEP_TAIL_MS: usize = 150;
/// Pause inserted between chunks, on top of their kept edges.
pub const CHUNK_GAP_MS: usize = 350;
/// Linear fade across each chunk junction.
pub const CHUNK_FADE_MS: usize = 10;

/// Drop the leading and trailing silence of `pcm` (10 ms RMS windows under
/// `db`), keeping `KEEP_*` of it as soft edges. Silence throughout yields
/// an empty slice.
pub fn trim_silence(pcm: &[f32], sample_rate: u32, db: f32) -> &[f32] {
    let ms = |ms: usize| sample_rate as usize * ms / 1000;
    let win = ms(WINDOW_MS);
    if pcm.len() < win {
        return pcm;
    }
    let threshold = 10f64.powf(db as f64 / 20.0);
    let mut first = None;
    let mut last = 0;
    for (i, w) in pcm.chunks_exact(win).enumerate() {
        let sum: f64 = w.iter().map(|&s| (s as f64) * (s as f64)).sum();
        if (sum / win as f64).sqrt() > threshold {
            first.get_or_insert(i);
            last = i;
        }
    }
    let Some(first) = first else { return &pcm[..0] };
    &pcm[(first * win).saturating_sub(ms(KEEP_HEAD_MS))..((last + 1) * win + ms(KEEP_TAIL_MS)).min(pcm.len())]
}

/// Concatenate the chunk waves with `gap_ms` of silence between them and a
/// `fade_ms` fade out / fade in across each junction.
pub fn join_chunks(waves: &[Vec<f32>], sample_rate: u32, gap_ms: usize, fade_ms: usize) -> Vec<f32> {
    let gap = sample_rate as usize * gap_ms / 1000;
    let fade = sample_rate as usize * fade_ms / 1000;
    let mut out = Vec::new();
    for (i, wave) in waves.iter().enumerate() {
        if i > 0 {
            let fout = fade.min(out.len());
            let base = out.len() - fout;
            for (k, s) in out[base..].iter_mut().enumerate() {
                *s *= 1.0 - (k + 1) as f32 / fout as f32;
            }
            out.resize(out.len() + gap, 0.0);
        }
        let fin = fade.min(wave.len());
        out.extend(wave[..fin].iter().enumerate().map(|(k, &s)| s * k as f32 / fin as f32));
        out.extend_from_slice(&wave[fin..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // 1 sample = 1 ms at this rate, so the constants read directly.
    const SR: u32 = 1000;

    #[test]
    fn trim_cuts_the_silence_but_keeps_soft_edges() {
        let mut pcm = vec![0.0; 1000];
        pcm.extend(vec![0.5; 1000]);
        pcm.extend(vec![0.0; 1000]);
        let kept = trim_silence(&pcm, SR, SILENCE_DB);
        assert_eq!(kept.len(), 80 + 1000 + 150);
        assert_eq!(&kept[..80], &pcm[920..1000]);
        assert_eq!(&kept[80..1080], &pcm[1000..2000]);
    }

    #[test]
    fn trim_leaves_speech_that_fills_the_clip() {
        let pcm = vec![0.5; 1000];
        assert_eq!(trim_silence(&pcm, SR, SILENCE_DB).len(), 1000);
        let short = vec![0.5; 5];
        assert_eq!(trim_silence(&short, SR, SILENCE_DB).len(), 5);
    }

    #[test]
    fn trim_treats_the_decoder_floor_as_silence_but_not_quiet_speech() {
        // -60 dBFS sits on the decoder's noise floor; -40 dBFS is speech.
        assert!(trim_silence(&[0.001; 2000], SR, SILENCE_DB).is_empty());
        assert_eq!(trim_silence(&[0.01; 2000], SR, SILENCE_DB).len(), 2000);
        assert!(trim_silence(&[0.0; 100], SR, SILENCE_DB).is_empty());
    }

    #[test]
    fn join_gaps_and_fades_every_junction() {
        let waves = vec![vec![0.5; 100], vec![0.5; 100], vec![]];
        let out = join_chunks(&waves, SR, CHUNK_GAP_MS, CHUNK_FADE_MS);
        assert_eq!(out.len(), 100 + 350 + 100 + 350);
        // every wave fades in; the junction fades out the tail before the gap
        assert_eq!(out[0], 0.0);
        assert!((out[5] - 0.25).abs() < 1e-6);
        assert_eq!(out[10..90], vec![0.5; 80][..]);
        assert!((out[95] - 0.2).abs() < 1e-6);
        assert_eq!(out[99], 0.0);
        assert_eq!(out[100..450], vec![0.0; 350][..]);
        assert_eq!(out[450], 0.0);
        assert!((out[455] - 0.25).abs() < 1e-6);
        assert_eq!(out[460..540], vec![0.5; 80][..]);
        assert_eq!(out[549], 0.0);
        assert_eq!(out[550..900], vec![0.0; 350][..]);
        assert_eq!(join_chunks(&[], SR, 1, 1).len(), 0);
        let single = join_chunks(&[vec![0.5; 100]], SR, 350, 10);
        assert_eq!(single.len(), 100);
        assert_eq!(single[0], 0.0);
        assert_eq!(single[10..], vec![0.5; 90][..]);
    }
}
