# Rust Library

The workspace is organized into layered crates so you can depend on only what you need:

- `geoai-core`: Runtime-independent types (`GeoTransform`, `Prompt`, `PixelPrompt`, `ImageTile`, `Mask`, `TileGrid`, `AutoMaskConfig`, `BandStretch`, `Segmenter`).
- `geoai-candle`: Pure-Rust Candle backend implementing `Segmenter` (`CandleSam`, `SamModel`, `DevicePreference`).
- `geoai`: High-level geospatial pipeline built on `terrio` (`GeoRaster`, `segment_raster`, `auto_mask_raster`, `VectorizeOptions`).

## Prompted Segmentation Example

```rust
use geoai::candle::{CandleSam, DevicePreference, SamModel};
use geoai::core::Prompt;
use geoai::{SegmentRequest, SpatialRef, segment_raster};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sam = CandleSam::from_hub(SamModel::MobileSam, DevicePreference::Auto)?;

    let mut req = SegmentRequest::new(
        "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif",
        vec![Prompt::Box {
            x0: -117.5995,
            y0: 47.6518,
            x1: -117.5988,
            y1: 47.6520,
        }],
    );
    req.prompt_crs = Some(SpatialRef::from_epsg(4326)?);

    let out = segment_raster(&mut sam, &req)?;
    out.write_vector("building.gpkg")?;
    Ok(())
}
```

## Reusing Tile Embeddings Across Interactive Prompts

When decoding multiple prompt refinements on the same tile, encode the image once via `Segmenter::encode_tile` and call `Segmenter::decode` repeatedly:

```rust
use geoai::core::{ImageTile, PixelPrompt, SegmentOptions, Segmenter};

fn refine<S: Segmenter>(
    seg: &mut S,
    tile: &ImageTile,
    first: PixelPrompt,
    second: PixelPrompt,
) -> geoai::core::Result<()> {
    let embeddings = seg.encode_tile(tile)?;
    let opts = SegmentOptions::default();

    let _masks_a = seg.decode(&embeddings, &[first], &opts)?;
    let _masks_b = seg.decode(&embeddings, &[first, second], &opts)?;
    Ok(())
}
```
