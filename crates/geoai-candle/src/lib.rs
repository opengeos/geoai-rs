//! Pure-Rust Candle inference backend for geoai-rs.
//!
//! Provides [`CandleSam`] (MobileSAM and SAM ViT-B/L/H), [`CandleDinoV2`]
//! (feature extraction and embedding change detection), [`CandleSegFormer`]
//! (semantic segmentation), and [`CandleClip`] / [`CandleSigLip`] (zero-shot
//! classification and text-guided ranking) using `huggingface/candle`.

#[cfg(feature = "vision-text")]
mod clip;
mod device;
mod dinov2;
mod error;
mod models;
mod prompt_encoder;
mod sam;
mod segformer;

#[cfg(feature = "vision-text")]
pub use clip::{CandleClip, CandleSigLip, ZeroShotModel};
pub use device::{DevicePreference, resolve_device};
pub use dinov2::{CandleDinoV2, DinoV2Model};
pub use error::{CandleError, Result};
pub use models::{ModelSpec, PresetSpec, SamModel, all_presets, find_preset};
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub use models::{
    cached_model_path, cached_preset_path, download_hf_file, download_model, download_preset,
};
pub use sam::{CandleSam, SamEmbeddings};
pub use segformer::{CandleSegFormer, SegFormerModel};
