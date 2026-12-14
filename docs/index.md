# geoai-rs

[![crates.io](https://img.shields.io/crates/v/geoai.svg)](https://crates.io/crates/geoai) [![docs.rs](https://docs.rs/geoai/badge.svg)](https://docs.rs/geoai) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/opengeos/geoai-rs/blob/main/LICENSE)

Pure-Rust GeoAI inference: run Segment Anything (MobileSAM and SAM ViT-B/L/H) on local GeoTIFFs and remote Cloud Optimized GeoTIFFs (COGs), and write georeferenced vectors (GeoPackage, GeoJSON, FlatGeobuf, GeoParquet) or mask rasters back in the source CRS, with no Python, PyTorch, or GDAL.

geoai-rs builds on [terrio](https://github.com/opengeos/terrio) for pure-Rust geospatial I/O and [huggingface/candle](https://github.com/huggingface/candle) for pure-Rust tensor execution, bringing workflows from [segment-geospatial](https://github.com/opengeos/segment-geospatial) and [geoai](https://github.com/opengeos/geoai) to the opengeos Rust stack.

## Key Capabilities

- **Lazy COG reading**: Stream only the window around your prompts from remote HTTP, S3, GCS, or Azure COGs via `terrio::open_raster_lazy`.
- **Point, background point, box, and vector prompts**: Pass coordinates on the command line or load GeoJSON/GeoPackage prompt files, with automatic CRS reprojection via `terrio::crs`.
- **Tiled automatic mask generation**: Split large scenes into overlapping tiles, deduplicate masks across tile seams, and export polygons or instance-ID GeoTIFFs.
- **Two-stage embedding reuse**: Encode a tile once (`Segmenter::encode_tile`) and decode many prompt queries (`Segmenter::decode`) quickly.
- **Runtime-independent core**: `geoai-core` has no ML runtime or geospatial I/O dependency, keeping a clean path for WebAssembly (GeoLibre and RustGIS plugins), MCP, Python bindings, and optional alternative backends.

## Quick Example

```bash
# Inspect a remote GeoTIFF
geoai info https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif

# Segment a building with an EPSG:4326 bounding box into GeoPackage
geoai segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --box -117.5995,47.6518,-117.5988,47.6520 \
  --prompt-crs EPSG:4326 \
  -o building.gpkg

# Run tiled automatic mask generation over an aerial GeoTIFF
geoai auto-mask \
  https://huggingface.co/datasets/giswqs/geospatial/resolve/main/uc_berkeley.tif \
  --points-per-side 16 \
  -o uc_berkeley_masks.geojson
```
