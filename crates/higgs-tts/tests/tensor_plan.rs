//! The weight plan must cover exactly the tensor directory of the official
//! Q4_K GGUF: every name, every shape (in the file and after the layout
//! transform), and the quantized/plain split the converter chose.

use std::collections::BTreeSet;

use higgs_tts::config::HiggsConfig;
use higgs_tts::weights::{check_names, classify, plan, Layout, Slot};

const FIXTURE: &str = include_str!("fixtures/higgs-v3-tts-q4_k.tensors.txt");

struct FixtureTensor {
    name: String,
    ggml_type: u32,
    ne: Vec<usize>,
}

fn fixture() -> Vec<FixtureTensor> {
    FIXTURE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut parts = l.split('|');
            let name = parts.next().unwrap().to_string();
            let ggml_type = parts.next().unwrap().parse().unwrap();
            let ne = parts.next().unwrap().split(',').map(|d| d.parse().unwrap()).collect();
            FixtureTensor { name, ggml_type, ne }
        })
        .collect()
}

#[test]
fn plan_names_are_exactly_the_official_tensor_directory() {
    let fx = fixture();
    assert_eq!(fx.len(), 929);
    let cfg = HiggsConfig::default();
    let p = plan(&cfg).unwrap();
    let planned: BTreeSet<&str> = p.iter().map(|t| t.name.as_str()).collect();
    let official: BTreeSet<&str> = fx.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(planned, official);
    check_names(&p, official.iter().copied()).unwrap();
}

#[test]
fn plan_shapes_match_the_file_and_the_layout_transforms() {
    let cfg = HiggsConfig::default();
    let mut counts: [usize; 5] = [0; 5];
    for t in fixture() {
        let p = classify(&cfg, &t.name).unwrap_or_else(|e| panic!("{}: {e}", t.name));
        // candle reads GGUF ne dims innermost-first, so dims are reversed
        let mut file_dims = t.ne.clone();
        file_dims.reverse();
        assert_eq!(p.raw_shape(), file_dims, "{} raw shape", t.name);
        match p.layout {
            Layout::Plain | Layout::QuantizedLinear | Layout::QuantizedEmbedding => {
                assert_eq!(p.shape, file_dims, "{} shape", t.name);
            }
            Layout::ConvTranspose => {
                let [ic, oc, k] = [p.shape[0], p.shape[1], p.shape[2]];
                assert_eq!(ic, t.ne[0], "{} input channels", t.name);
                assert_eq!(oc * k, t.ne[1], "{} transposed storage", t.name);
            }
            Layout::Conv1dSqueezedOut => {
                assert_eq!(p.shape[0], 1, "{} restored output channel", t.name);
                assert_eq!(p.shape[1..], file_dims[..], "{} shape", t.name);
            }
        }
        counts[match p.layout {
            Layout::Plain => 0,
            Layout::QuantizedLinear => 1,
            Layout::QuantizedEmbedding => 2,
            Layout::ConvTranspose => 3,
            Layout::Conv1dSqueezedOut => 4,
        }] += 1;
        // the converter quantizes exactly the 2-D matrices and embedding
        // tables; everything else is F16/F32
        let quantized_type = matches!(t.ggml_type, 2 | 12);
        let quantized_layout = matches!(p.layout, Layout::QuantizedLinear | Layout::QuantizedEmbedding);
        assert_eq!(quantized_type, quantized_layout, "{} ggml type {}", t.name, t.ggml_type);
        // only the codebooks' training state is left unplaced
        let training_state = t.name.ends_with(".embed_avg") || t.name.ends_with(".cluster_size") || t.name.ends_with(".inited");
        assert_eq!(p.slot == Slot::Ignored, training_state, "{}", t.name);
    }
    // 340 Q4_K + 8 Q4_0 (project_out) matrices minus the two embedding tables,
    // plus the 5 transposed and 1 squeezed conv weights
    assert_eq!(counts, [575, 346, 2, 5, 1]);
}

#[test]
fn codebook_training_state_is_ignored_but_still_in_the_plan() {
    let cfg = HiggsConfig::default();
    for n in ["codec.quant.0.codebook.embed_avg", "codec.quant.7.codebook.cluster_size", "codec.quant.3.codebook.inited"] {
        let p = classify(&cfg, n).unwrap();
        assert_eq!(p.slot, Slot::Ignored, "{n}");
        assert_eq!(p.layout, Layout::Plain, "{n}");
    }
    assert_eq!(classify(&cfg, "codec.quant.0.codebook.embed").unwrap().slot, Slot::Codec(higgs_tts::weights::CodecSlot::QuantCodebook(0)));
}

#[test]
fn a_wrong_file_is_reported_by_name() {
    let cfg = HiggsConfig::default();
    let p = plan(&cfg).unwrap();
    let mut names: Vec<String> = p.iter().map(|t| t.name.clone()).collect();
    names.retain(|n| n != "blk.5.attn_k.weight" && n != "codec.ac_dec.conv2.weight" && n != "codec.sem.masked_spec_embed");
    names.push("blk.36.attn_q.weight".to_string());
    let err = check_names(&p, names.iter().map(String::as_str)).unwrap_err().to_string();
    assert!(err.contains("missing (3)"), "{err}");
    for n in ["blk.5.attn_k.weight", "codec.ac_dec.conv2.weight", "codec.sem.masked_spec_embed"] {
        assert!(err.contains(n), "{n} not reported: {err}");
    }
    assert!(err.contains("unexpected (1): blk.36.attn_q.weight"), "{err}");
    assert!(classify(&cfg, "blk.36.attn_q.weight").is_err(), "layer beyond n_layers");
    assert!(classify(&cfg, "codec.quant.8.project_in.weight").is_err(), "codebook beyond n_codebooks");
}
