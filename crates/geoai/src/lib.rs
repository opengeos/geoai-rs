//! High-level pure-Rust GeoAI inference pipeline built on `terrio` and `geoai-core`.
//!
//! Opens local GeoTIFFs and remote COGs lazily, transforms map-space prompts
//! into pixel coordinates (with CRS reprojection when needed), runs any
//! [`geoai_core::Segmenter`] backend (such as `geoai-candle`), and exports
//! georeferenced polygons or mask rasters.

mod cache;
mod error;
mod pipeline;
mod prompts;
mod raster;
mod vectorize;
mod vision;

pub use cache::{CachedTile, TileCacheKey, TileEmbeddingCache};
pub use error::{GeoAiError, Result};
#[cfg(feature = "candle")]
pub use geoai_candle as candle;
pub use geoai_core as core;
#[cfg(feature = "ort")]
pub use geoai_ort as ort;
pub use pipeline::{
    AutoMaskRequest, CachedSegmentOutput, PipelineOutput, SegmentRequest, auto_mask_raster,
    resolve_aoi_window, segment_raster, segment_raster_cached,
};
pub use prompts::{load_prompts_from_vector, reproject_prompts};
pub use raster::{GeoRaster, RasterInfo, RasterReadConfig};
pub use terrio::crs::SpatialRef;
pub use vectorize::{
    CroppedMask, VectorizeOptions, detections_to_layer_and_masks, mask_to_raster_dataset,
    masks_to_layer, write_masks_raster,
};
pub use vision::{
    ChangeDetectOutput, ChangeDetectRequest, ClassifyOutput, ClassifyRequest, SearchHit,
    SearchOutput, SearchRequest, SemanticSegmentOutput, SemanticSegmentRequest,
    change_detect_rasters, classify_raster, search_raster, semantic_segment_raster,
};
