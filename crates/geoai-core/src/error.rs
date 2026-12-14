/// Errors returned by geoai-core.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The geotransform cannot be inverted (its determinant is zero).
    #[error("geotransform is not invertible")]
    SingularTransform,
    /// A buffer's length does not match the dimensions it was given with.
    #[error("buffer has {actual} values, expected {expected}")]
    BufferSize { expected: usize, actual: usize },
    /// The buffer size implied by the dimensions does not fit in `usize`.
    #[error("dimensions {width} x {height} are too large")]
    DimensionOverflow { width: usize, height: usize },
    /// A configuration parameter is invalid.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// A model backend failed; the backend's own error is kept as the source.
    #[error("model backend failed")]
    Backend(#[source] Box<dyn std::error::Error + Send + Sync>),
}

/// Result type used throughout geoai-core.
pub type Result<T> = std::result::Result<T, Error>;
