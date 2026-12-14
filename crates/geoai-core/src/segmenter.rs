use crate::{ImageTile, Mask, PixelPrompt, Result};

/// Options controlling mask decoding on a tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentOptions {
    /// Return multiple ambiguous mask candidates (for example SAM's 3-mask output)
    /// instead of a single best mask.
    pub multimask_output: bool,
    /// Logit threshold used to binarize mask predictions (`0.0` for SAM).
    pub mask_threshold: f32,
    /// Logit offset used to compute the SAM stability score (`1.0` by default).
    pub stability_score_offset: f32,
}

impl Default for SegmentOptions {
    fn default() -> Self {
        Self {
            multimask_output: true,
            mask_threshold: 0.0,
            stability_score_offset: 1.0,
        }
    }
}

/// A model that segments an image tile from prompts.
///
/// Each model runtime (for example candle or ONNX Runtime) implements this
/// trait in its own backend crate, so the geospatial pipeline in this crate
/// never depends on a particular runtime.
///
/// Callers that issue multiple prompt queries on the same tile (interactive
/// refinement, MCP sessions, or automatic mask generation) should call
/// [`Segmenter::encode_tile`] once and reuse the resulting embeddings across
/// [`Segmenter::decode`] calls.
pub trait Segmenter {
    /// Cached image-encoder representation for a single tile.
    type Embeddings;

    /// Encodes `tile` once so subsequent prompt queries can decode quickly.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Backend`], carrying the backend's own error,
    /// when the image encoder fails.
    fn encode_tile(&mut self, tile: &ImageTile) -> Result<Self::Embeddings>;

    /// Returns the masks for `prompts` on previously encoded `embeddings`, best first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Backend`], carrying the backend's own error,
    /// when mask decoding fails.
    fn decode(
        &mut self,
        embeddings: &Self::Embeddings,
        prompts: &[PixelPrompt],
        options: &SegmentOptions,
    ) -> Result<Vec<Mask>>;

    /// Convenience helper that encodes `tile` and decodes `prompts` with default options.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Backend`] when encoding or decoding fails.
    fn segment(&mut self, tile: &ImageTile, prompts: &[PixelPrompt]) -> Result<Vec<Mask>> {
        let embeddings = self.encode_tile(tile)?;
        self.decode(&embeddings, prompts, &SegmentOptions::default())
    }
}
