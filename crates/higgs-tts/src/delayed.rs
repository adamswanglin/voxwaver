//! Delayed Stream: codebook *c* is emitted *c* steps after codebook 0, so a
//! generated step holds one code per codebook at eight different frames.
//! `apply` lays Reference Codes out for the backbone prompt; `restore`
//! realigns a generated step sequence back to one frame per row.

/// Beginning-of-codebook marker; pads the first steps of the late codebooks.
pub const BOC: i32 = 1024;
/// End-of-codebook marker. On codebook 0 it ends the utterance.
pub const EOC: i32 = 1025;

/// Lay `frames` rows of `codes` (`[frames, n]`, t-major) out as a Delayed
/// Stream of `frames + n - 1` rows: codebook `c`'s frame `t` moves to row
/// `t + c`, rows above it hold BOC, and rows it never reaches hold EOC.
pub fn apply(codes: &[i32], frames: usize, n: usize) -> Vec<i32> {
    assert_eq!(codes.len(), frames * n, "codes must be [frames, {n}]");
    let rows = frames + n - 1;
    let mut out = vec![EOC; rows * n];
    for c in 0..n {
        for t in 0..c {
            out[t * n + c] = BOC;
        }
        for t in 0..frames {
            out[(c + t) * n + c] = codes[t * n + c];
        }
    }
    out
}

/// Realign generated Delayed Stream rows (`[rows, n]`) back to frames:
/// frame `t`, codebook `c` sits at row `t + c`. Fewer than `n` rows cannot
/// cover a frame; missing rows read as EOC.
pub fn restore(rows: &[i32], n: usize) -> (Vec<i32>, usize) {
    assert_eq!(rows.len() % n, 0, "rows must be [rows, {n}]");
    let produced = rows.len() / n;
    let frames = produced.saturating_sub(n - 1).max(1);
    let mut out = Vec::with_capacity(frames * n);
    for t in 0..frames {
        for c in 0..n {
            let row = t + c;
            out.push(if row < produced { rows[row * n + c] } else { EOC });
        }
    }
    (out, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 8;

    fn codes(frames: usize) -> Vec<i32> {
        (0..frames * N).map(|i| (i as i32) % 1000).collect()
    }

    #[test]
    fn markers_sit_at_the_top_of_the_codec_vocab() {
        assert_eq!(BOC, crate::config::HiggsConfig::VQ_ENTRIES as i32);
        assert_eq!(EOC, BOC + 1);
    }

    #[test]
    fn apply_offsets_each_codebook_and_pads_with_markers() {
        let frames = 5;
        let src = codes(frames);
        let delayed = apply(&src, frames, N);
        assert_eq!(delayed.len(), (frames + N - 1) * N);
        for t in 0..frames + N - 1 {
            for c in 0..N {
                let got = delayed[t * N + c];
                let want = if t < c {
                    BOC
                } else if t < c + frames {
                    src[(t - c) * N + c]
                } else {
                    EOC
                };
                assert_eq!(got, want, "row {t} codebook {c}");
            }
        }
    }

    #[test]
    fn restore_inverts_apply() {
        for frames in [1, 2, 7, 40] {
            let src = codes(frames);
            let (back, got_frames) = restore(&apply(&src, frames, N), N);
            assert_eq!(got_frames, frames);
            assert_eq!(back, src);
        }
    }

    #[test]
    fn fewer_rows_than_codebooks_yield_one_eoc_padded_frame() {
        let rows: Vec<i32> = (0..3 * N as i32).collect();
        let (back, frames) = restore(&rows, N);
        assert_eq!(frames, 1);
        // Rows 0..2 exist, so codebooks 0..2 carry real codes; the rest pad.
        assert_eq!(&back[..3], &[0, 9, 18]);
        assert_eq!(&back[3..], &[EOC; N - 3]);
    }
}
