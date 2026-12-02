//! Higgs codec: the acoustic decoder (RVQ codes → 24 kHz waveform) and the
//! reference encoder (24 kHz waveform → RVQ codes) with its semantic branch.

pub mod decoder;
pub mod encoder;
pub(crate) mod ops;
pub mod resample;

pub use encoder::EncodedReference;
