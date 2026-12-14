/// Errors returned by the high-level `geoai` geospatial pipeline.
#[derive(Debug, thiserror::Error)]
pub enum GeoAiError {
    /// Error from `geoai-core` (transform, buffer, tiling, or backend).
    #[error(transparent)]
    Core(#[from] geoai_core::Error),
    /// Error from `terrio` raster, vector, or CRS operations.
    #[error("geospatial I/O error: {0}")]
    Terrio(#[from] terrio::Error),
    /// Error from the Candle model backend.
    #[cfg(feature = "candle")]
    #[error(transparent)]
    Candle(#[from] geoai_candle::CandleError),
    /// Invalid user input (for example out-of-bounds prompt or missing bands).
    #[error("invalid input: {0}")]
    InvalidInput(String),
}

/// Result type used throughout `geoai`.
pub type Result<T> = std::result::Result<T, GeoAiError>;
