use crate::{ImageTile, Mask, PixelPrompt, Result};

/// A model that segments an image tile from prompts.
///
/// Each model runtime (for example ONNX Runtime or candle) implements this
/// trait in its own backend crate, so the geospatial pipeline in this crate
/// never depends on a particular runtime.
pub trait Segmenter {
    /// Returns the masks for `prompts` on `tile`, best first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Backend`], carrying the backend's own error,
    /// when the model fails to run.
    fn segment(&mut self, tile: &ImageTile, prompts: &[PixelPrompt]) -> Result<Vec<Mask>>;
}
