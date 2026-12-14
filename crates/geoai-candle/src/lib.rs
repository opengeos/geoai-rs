//! Pure-Rust Candle inference backend for geoai-rs.
//!
//! Provides [`CandleSam`], implementing [`geoai_core::Segmenter`] for MobileSAM
//! (TinyViT-5M) and SAM ViT-B/L/H using `huggingface/candle`.

mod device;
mod error;
mod models;
mod prompt_encoder;
mod sam;

pub use device::{DevicePreference, resolve_device};
pub use error::{CandleError, Result};
pub use models::{ModelSpec, SamModel};
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub use models::{cached_model_path, download_hf_file, download_model};
pub use sam::{CandleSam, SamEmbeddings};
