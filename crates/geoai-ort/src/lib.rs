//! Optional ONNX Runtime inference backend (`geoai-ort`) for `geoai-rs`.
//!
//! Keeps default pure-Rust Candle and WebAssembly builds 100% free of C/C++ runtime
//! dependencies while enabling:
//!
//! - **SAM 2 / SAM 2.1 / SAM 3 ONNX** encoder + decoder session pairs ([`OrtSam`]).
//! - **Python `geoai` ONNX sidecar compatibility** (`<model>.onnx.json` via [`GeoAiOnnxMetadata`]),
//!   supporting custom semantic segmentation ([`OrtSemanticSegmenter`]), object detection /
//!   GroundingDINO ([`OrtDetector`]), and image classification ([`OrtImageClassifier`]).
//! - **Two-stage detection -> segmentation** ([`detect_and_segment`]) bridging any ONNX
//!   [`geoai_core::Detector`] directly into Candle MobileSAM or ONNX SAM 2.

mod error;
mod models;
mod pipeline;
mod sam;
mod sidecar;

use std::path::Path;

pub use error::{OrtError, Result};
pub use models::{OrtDetector, OrtImageClassifier, OrtSemanticSegmenter};
pub use ort::environment::Environment;
pub use pipeline::{DetectAndSegmentOptions, DetectedMask, detect_and_segment};
pub use sam::{OrtSam, OrtSamConfig, OrtSamEmbeddings};
pub use sidecar::{BoxFormat, GeoAiOnnxMetadata, OnnxNormalization, OnnxTask};

/// Creates a default ONNX Runtime [`Environment`].
///
/// When compiled with the default `load-dynamic` feature, this checks the `ORT_DYLIB_PATH`
/// environment variable first and otherwise searches standard dynamic library paths.
pub fn default_environment() -> Result<Environment> {
    #[cfg(feature = "load-dynamic")]
    if let Ok(path) = std::env::var("ORT_DYLIB_PATH")
        && !path.trim().is_empty()
    {
        return environment_from_dylib(Path::new(&path));
    }
    Ok(ort::init().with_name("geoai-ort").build()?)
}

/// Creates an ONNX Runtime [`Environment`] backed by an explicit `libonnxruntime` dynamic library.
#[cfg(feature = "load-dynamic")]
pub fn environment_from_dylib(dylib_path: &Path) -> Result<Environment> {
    let builder = ort::init_from(dylib_path).map_err(|e| {
        OrtError::InvalidConfig(format!("failed to load {}: {e}", dylib_path.display()))
    })?;
    Ok(builder.with_name("geoai-ort").build()?)
}
