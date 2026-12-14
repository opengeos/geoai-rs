# Changelog

All notable changes to `geoai-rs` will be documented in this file.

## [0.1.0] - 2026-12-14

Initial pure-Rust release of `geoai-rs` (`geoai-core`, `geoai-candle`, `geoai`, and `geoai-cli`) with zero Python, PyTorch, or GDAL dependencies.

### Highlights

- **`geoai-core`**: Runtime-independent `GeoTransform`, `Prompt` / `PixelPrompt`, `ImageTile`, `Mask`, two-stage `Segmenter` (`encode_tile` + `decode`), overlapping `TileGrid`, `AutoMaskConfig` + NMS, and `BandStretch` RGB normalization.
- **`geoai-candle`**: Pure-Rust `huggingface/candle` backend supporting MobileSAM (`TinyViT-5M`, default) and SAM ViT-B/L/H, with pinned Hugging Face commit revisions, SHA-256 checksum verification, 3D box + point prompt encoding, cached dense positional encodings, and optional `cuda`, `metal`, `accelerate`, and `mkl` features.
- **`geoai`**: Geospatial inference pipeline built on `terrio` and `geo`, supporting lazy local and remote COG reading, prompt/AOI CRS reprojection, vector prompt loading (GeoJSON, GeoPackage, Shapefile, FlatGeobuf, GeoParquet), tiled automatic mask generation with cross-tile deduplication, sieving, simplification, and export to GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, Shapefile, or instance-ID GeoTIFF.
- **`geoai-cli`**: Single `geoai` binary with `segment`, `auto-mask`, `info`, and `models` subcommands.
- **Documentation**: Zensical documentation site deployed at <https://rust.opengeoai.org>.
