/// Errors returned by the Candle inference backend.
#[derive(Debug, thiserror::Error)]
pub enum CandleError {
    /// An error from `candle-core` or `candle-nn`.
    #[error("candle runtime error: {0}")]
    Candle(#[from] candle_core::Error),
    /// An I/O error while reading local weights or cache files.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// A Hugging Face Hub error while downloading weights.
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    #[error("hugging face hub error: {0}")]
    Hub(#[from] hf_hub::HFError),
    /// Requested hardware accelerator was not enabled at compile time.
    #[error("device not available: {0}")]
    UnsupportedDevice(String),
    /// Requested model cannot be downloaded automatically without a local weights file.
    #[error("no default hub weights for {model}; supply a local safetensors file with --weights")]
    NoHubWeights { model: String },
    /// Downloaded weights did not match the expected SHA-256 digest.
    #[error("checksum mismatch for {model}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        model: String,
        expected: String,
        actual: String,
    },
    /// Invalid prompt or inference argument.
    #[error("invalid prompt: {0}")]
    InvalidPrompt(String),
    /// Invalid model configuration or tokenizer error.
    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),
}

/// Result type for `geoai-candle`.
pub type Result<T> = std::result::Result<T, CandleError>;

impl CandleError {
    /// Converts this backend error into [`geoai_core::Error::Backend`].
    pub fn into_core(self) -> geoai_core::Error {
        geoai_core::Error::Backend(Box::new(self))
    }
}
