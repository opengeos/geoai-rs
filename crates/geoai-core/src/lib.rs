//! Core types and runtime-independent pipeline algorithms for geoai-rs.
//!
//! This crate holds the parts of the pipeline that do not depend on a model
//! runtime or geospatial I/O library: the affine transform between map and
//! pixel coordinates, prompts, image tiles, masks, overlapping tile grids,
//! band normalization, automatic mask generation, and the [`Segmenter`] trait
//! that runtime backends implement.

mod auto_mask;
mod error;
mod image;
mod normalize;
mod prompt;
mod segmenter;
mod tile_grid;
mod transform;
mod vision;

pub use auto_mask::{
    AutoMaskConfig, auto_mask_tile, auto_mask_tile_with_valid, build_point_grid, nms_masks,
};
pub use error::{Error, Result};
pub use image::{ImageTile, Mask, MaskLogits, PixelBox, RasterTile};
pub use normalize::{BandStretch, compute_rgb_ranges, normalize_rgb_f32};
pub use prompt::{PixelPrompt, Prompt};
pub use segmenter::{SegmentOptions, Segmenter, compute_stability_score_rect};
pub use tile_grid::{PixelWindow, TileGrid, TileGridConfig};
pub use transform::GeoTransform;
pub use vision::{
    ClassificationScore, Detection, Detector, ImageEmbedder, PatchGrid, SemanticMap,
    SemanticSegmenter, TileEmbedding, ZeroShotClassifier, cosine_sim,
};
