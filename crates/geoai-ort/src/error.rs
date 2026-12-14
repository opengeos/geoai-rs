use thiserror::Error;

/// Errors returned by the `geoai-ort` ONNX Runtime backend.
#[derive(Debug, Error)]
pub enum OrtError {
    /// Underlying `ort` session, runtime loading, or execution error.
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),

    /// Filesystem I/O error while reading an ONNX model or `.onnx.json` sidecar.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid or malformed `.onnx.json` sidecar metadata or model configuration.
    #[error("invalid ONNX configuration: {0}")]
    InvalidConfig(String),

    /// Model output tensor did not match the expected shape or type.
    #[error("unexpected ONNX model output: {0}")]
    InvalidOutput(String),

    /// Error propagated from `geoai-core`.
    #[error(transparent)]
    Core(#[from] geoai_core::Error),
}

/// Convenience result alias for `geoai-ort`.
pub type Result<T> = std::result::Result<T, OrtError>;

impl From<OrtError> for geoai_core::Error {
    fn from(err: OrtError) -> Self {
        Self::Backend(Box::new(err))
    }
}
