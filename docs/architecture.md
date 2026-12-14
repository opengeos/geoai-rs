# Architecture & Roadmap

## Workspace Layout

```
crates/
  geoai-core/     Runtime-agnostic transforms, prompts, tiles, masks, tiling, NMS, normalization
  geoai-candle/   Pure-Rust Candle backend (MobileSAM, SAM ViT-B/L/H)
  geoai/          High-level geospatial pipeline built on terrio + geo
  geoai-cli/      `geoai` command-line tool
```

## Design Principles

- **Strict separation of geospatial pipeline and ML runtime**: `geoai-core` depends only on `thiserror`. Backends implement `geoai_core::Segmenter`, so future runtimes (such as an optional native `geoai-ort` backend for SAM 2/3, GroundingDINO, and custom PyTorch models exported to ONNX via Python `geoai`) plug into the exact same tiling, CRS, polygonization, and CLI pipeline.
- **Built on `terrio`**: Lazy window reads over local GeoTIFFs and remote COGs, CRS parsing and coordinate transformation (`terrio::crs`), polygonization (`terrio::ops::polygonize`), sieving (`terrio::ops::sieve`), and vector writing (GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, Shapefile) all run in pure Rust without GDAL.

## Roadmap

Progress is tracked in [GitHub Issue #4](https://github.com/opengeos/geoai-rs/issues/4):

- **M1 & M2 (Current)**: Core pipeline (`geoai-core`), Candle SAM backend (`geoai-candle`), `terrio` COG/vector pipeline (`geoai`), and `geoai-cli`.
- **M3**: Stdio MCP server (`geoai-mcp`) with cached tile embeddings, `geoai-wasm` + Web Worker JS wrapper (npm: `geoai-wasm`) for GeoLibre, and a `wasm32-unknown-unknown` plugin for RustGIS.
- **M4**: Python wheels (`pyo3` + `maturin`, PyPI: `geoai-rs`), additional Candle vision models (`dinov2`, `segformer`, `clip`/`siglip`), and optional native `geoai-ort` (ONNX Runtime) backend.
