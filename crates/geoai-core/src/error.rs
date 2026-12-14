/// Errors returned by geoai-core.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The geotransform cannot be inverted (its determinant is zero).
    #[error("geotransform is not invertible")]
    SingularTransform,
    /// A buffer's length does not match the dimensions it was given with.
    #[error("buffer has {actual} values, expected {expected}")]
    BufferSize { expected: usize, actual: usize },
}

/// Result type used throughout geoai-core.
pub type Result<T> = std::result::Result<T, Error>;
