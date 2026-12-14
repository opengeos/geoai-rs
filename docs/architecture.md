# Architecture & Roadmap

## Workspace Layout

```
crates/
  geoai-core/     Runtime-agnostic transforms, prompts, tiles, masks, tiling, NMS, vision traits
  geoai-candle/   Pure-Rust Candle backend (MobileSAM, SAM ViT-B/L/H, DINOv2, SegFormer, CLIP, SigLIP)
  geoai-ort/      Optional ONNX Runtime backend (SAM 2/2.1/3, Python geoai .onnx.json, detect_and_segment)
  geoai/          High-level geospatial pipeline built on terrio + geo
  geoai-mcp/      Model Context Protocol (MCP) stdio server with cached tile embeddings
  geoai-wasm/     WebAssembly (wasm32-unknown-unknown) bindings for browsers and edge runtimes
  geoai-cli/      `geoai` command-line tool
js/               `geoai-wasm` npm package (Web Worker client + TypeScript types)
python/           `geoai-rs` PyPI package (PyO3 + maturin wheels, NumPy interop)
plugins/
  geolibre/       MapLibre GL JS control for GeoLibre (in-browser WASM + backend modes)
  rustgis/        RustGIS ABI v1 WebAssembly plugin (.rgplugin)
```

## Design Principles

- **Strict separation of geospatial pipeline and ML runtime**: `geoai-core` depends only on `thiserror`. Backends implement `Segmenter`, `ImageEmbedder`, `SemanticSegmenter`, `ZeroShotClassifier`, or `Detector`, so both pure-Rust Candle (`geoai-candle`) and optional ONNX Runtime (`geoai-ort`) plug into the exact same tiling, CRS, polygonization, and export pipeline.
- **Built on `terrio`**: Lazy window reads over local GeoTIFFs and remote COGs, CRS parsing and coordinate transformation (`terrio::crs`), polygonization (`terrio::ops::polygonize`), sieving (`terrio::ops::sieve`), and vector writing (GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, Shapefile) all run in pure Rust without GDAL.
- **Zero-C-dep default**: Pure-Rust Candle is the default backend across native CLI, MCP, Python, and WebAssembly builds; ONNX Runtime (`geoai-ort`) is strictly opt-in via `--features ort`.

## Roadmap Milestones

Progress is tracked in [GitHub Issue #4](https://github.com/opengeos/geoai-rs/issues/4):

- **M1 & M2**: Core pipeline (`geoai-core`), Candle SAM backend (`geoai-candle`), `terrio` COG/vector pipeline (`geoai`), and `geoai-cli`.
- **M3**: Stdio MCP server (`geoai-mcp`) with cached tile embeddings, `geoai-wasm` + Web Worker JS wrapper (npm: `geoai-wasm`) for GeoLibre, and a `wasm32-unknown-unknown` plugin for RustGIS.
- **M4**: Python wheels (`pyo3` + `maturin`, PyPI: `geoai-rs`), additional Candle vision models (DINOv2, SegFormer, CLIP, SigLIP), and optional native `geoai-ort` (ONNX Runtime) backend.
