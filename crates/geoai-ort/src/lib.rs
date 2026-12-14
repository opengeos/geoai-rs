//! Optional ONNX Runtime inference backend (`geoai-ort`) for `geoai-rs`.
//!
//! Keeps default pure-Rust Candle and WebAssembly builds 100% free of C/C++ runtime
//! dependencies while enabling:
//!
//! - **SAM 2 / SAM 2.1 / SAM 3 ONNX** encoder + decoder session pairs ([`OrtSam`]).
//! - **Python `geoai` ONNX sidecar compatibility** (`<model>.onnx.json` via [`GeoAiOnnxMetadata`]),
//!   supporting custom semantic segmentation ([`OrtSemanticSegmenter`]), object detection
//!   ([`OrtDetector`]), and image classification ([`OrtImageClassifier`]).
//! - **Two-stage detection -> segmentation** ([`detect_and_segment`]) bridging any
//!   [`geoai_core::Detector`] (such as `OrtDetector` or a custom GroundingDINO detector) directly
//!   into Candle MobileSAM or ONNX SAM 2.

mod error;
mod models;
mod pipeline;
mod sam;
mod sidecar;

use std::path::Path;
use std::sync::{Mutex, OnceLock};

pub use error::{OrtError, Result};
pub use models::{OrtDetector, OrtImageClassifier, OrtSemanticSegmenter};
pub use ort::environment::Environment;
pub use pipeline::{DetectAndSegmentOptions, DetectedMask, detect_and_segment};
pub use sam::{OrtSam, OrtSamConfig, OrtSamEmbeddings};
pub use sidecar::{BoxFormat, GeoAiOnnxMetadata, OnnxNormalization, OnnxTask, ScalarOrVec};

static SHARED_ENV: OnceLock<Mutex<Option<Environment>>> = OnceLock::new();

/// Returns a process-wide ONNX Runtime [`Environment`], initializing it on first call and
/// reusing it across subsequent session loads (as required by ONNX Runtime).
///
/// When compiled with the default `load-dynamic` feature, this checks the `ORT_DYLIB_PATH`
/// environment variable first and otherwise searches standard dynamic library paths.
pub fn default_environment() -> Result<Environment> {
    let lock = SHARED_ENV.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| OrtError::InvalidConfig("ONNX Runtime environment lock poisoned".into()))?;
    if let Some(ref env) = *guard {
        return Ok(env.clone());
    }
    let env = {
        #[cfg(feature = "load-dynamic")]
        if let Ok(path) = std::env::var("ORT_DYLIB_PATH")
            && !path.trim().is_empty()
        {
            let builder = ort::init_from(Path::new(&path))
                .map_err(|e| OrtError::InvalidConfig(format!("failed to load {path}: {e}")))?;
            builder.with_name("geoai-ort").build()?
        } else {
            ort::init().with_name("geoai-ort").build()?
        }
        #[cfg(not(feature = "load-dynamic"))]
        {
            ort::init().with_name("geoai-ort").build()?
        }
    };
    *guard = Some(env.clone());
    Ok(env)
}

/// Creates (or returns) the process-wide ONNX Runtime [`Environment`] backed by an explicit
/// `libonnxruntime` dynamic library.
#[cfg(feature = "load-dynamic")]
pub fn environment_from_dylib(dylib_path: &Path) -> Result<Environment> {
    let lock = SHARED_ENV.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| OrtError::InvalidConfig("ONNX Runtime environment lock poisoned".into()))?;
    if let Some(ref env) = *guard {
        return Ok(env.clone());
    }
    let builder = ort::init_from(dylib_path).map_err(|e| {
        OrtError::InvalidConfig(format!("failed to load {}: {e}", dylib_path.display()))
    })?;
    let env = builder.with_name("geoai-ort").build()?;
    *guard = Some(env.clone());
    Ok(env)
}
