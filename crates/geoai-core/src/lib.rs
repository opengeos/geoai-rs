//! Core types for geoai-rs.
//!
//! This crate holds the parts of the pipeline that do not depend on a model
//! runtime: the affine transform between map and pixel coordinates, prompts,
//! image tiles, masks and the [`Segmenter`] trait that runtime backends
//! implement.

mod error;
mod image;
mod prompt;
mod segmenter;
mod transform;

pub use error::{Error, Result};
pub use image::{ImageTile, Mask};
pub use prompt::{PixelPrompt, Prompt};
pub use segmenter::Segmenter;
pub use transform::GeoTransform;
