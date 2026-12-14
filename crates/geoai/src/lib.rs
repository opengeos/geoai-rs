//! High-level pure-Rust GeoAI inference pipeline built on `terrio` and `geoai-core`.
//!
//! Opens local GeoTIFFs and remote COGs lazily, transforms map-space prompts
//! into pixel coordinates (with CRS reprojection when needed), runs any
//! [`geoai_core::Segmenter`] backend (such as `geoai-candle`), and exports
//! georeferenced polygons or mask rasters.

mod error;
mod pipeline;
mod prompts;
mod raster;
mod vectorize;

pub use error::{GeoAiError, Result};
#[cfg(feature = "candle")]
pub use geoai_candle as candle;
pub use geoai_core as core;
pub use pipeline::{
    AutoMaskRequest, PipelineOutput, SegmentRequest, auto_mask_raster, segment_raster,
};
pub use prompts::{load_prompts_from_vector, reproject_prompts};
pub use raster::{GeoRaster, RasterInfo, RasterReadConfig};
pub use terrio::crs::SpatialRef;
pub use vectorize::{
    CroppedMask, VectorizeOptions, mask_to_raster_dataset, masks_to_layer, write_masks_raster,
};
