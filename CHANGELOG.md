# Changelog

All notable changes to `geoai-rs` will be documented in this file.

## [0.2.0] - 2026-12-14

Completes roadmap milestones M3 and M4 across MCP, WebAssembly, Python bindings, additional pure-Rust Candle vision models, and the optional ONNX Runtime backend.

### Highlights

- **MCP Server (`geoai-mcp` + `geoai mcp`)**: Stdio Model Context Protocol server with cached tile embeddings (`list_models`, `inspect_raster`, `segment_prompts`, `auto_mask_raster`), plus `geoai models path`.
- **WebAssembly & Plugins (`geoai-wasm`, `js/`, `plugins/geolibre/`, `plugins/rustgis/`)**: `wasm32-unknown-unknown` build with MobileSAM and `terrio::memory` in-memory GeoTIFF decoding, `geoai-wasm` npm package with browser Web Worker client, MapLibre GL JS control for GeoLibre, and RustGIS ABI v1 `.rgplugin` WASM plugin.
- **Python Bindings (`geoai-rs` on PyPI, `import geoai_rs`)**: PyO3 + maturin bindings with `Segmenter` LRU tile-embedding cache, remote COG streaming, and zero-copy `(H, W, 3)` `uint8` NumPy array segmentation (`segment_array`).
- **Additional Pure-Rust Candle Vision Models**: Runtime-independent vision traits in `geoai-core` (`ImageEmbedder`, `SemanticSegmenter`, `ZeroShotClassifier`, `Detector`), `CandleDinoV2`, `CandleSegFormer`, `CandleClip`, and `CandleSigLip` in `geoai-candle`, high-level pipelines in `geoai`, and new CLI subcommands (`geoai change-detect`, `geoai semantic-segment`, `geoai classify`).
- **Optional ONNX Runtime Backend (`geoai-ort`, opt-in `--features ort`)**: `OrtSam` (SAM 2/2.1/3 + SAM 1 ONNX pairs), automatic Python `geoai` `<model>.onnx.json` sidecar support (`GeoAiOnnxMetadata`), `OrtSemanticSegmenter`, `OrtDetector`, `OrtImageClassifier`, `detect_and_segment`, and runnable `ort_sidecar_segment` example.
- **Documentation & Showcase**: Refreshed README and Zensical docs with real-data showcase imagery, multi-interface quickstart tabs, architecture diagram, and `AGENTS.md`.

## [0.1.0] - 2026-12-14

Initial pure-Rust release of `geoai-rs` (`geoai-core`, `geoai-candle`, `geoai`, and `geoai-cli`) with zero Python, PyTorch, or GDAL dependencies.

### Highlights

- **`geoai-core`**: Runtime-independent `GeoTransform`, `Prompt` / `PixelPrompt`, `ImageTile`, `Mask`, two-stage `Segmenter` (`encode_tile` + `decode`), overlapping `TileGrid`, `AutoMaskConfig` + NMS, and `BandStretch` RGB normalization.
- **`geoai-candle`**: Pure-Rust `huggingface/candle` backend supporting MobileSAM (`TinyViT-5M`, default) and SAM ViT-B/L/H, with pinned Hugging Face commit revisions, SHA-256 checksum verification, 3D box + point prompt encoding, cached dense positional encodings, and optional `cuda`, `metal`, `accelerate`, and `mkl` features.
- **`geoai`**: Geospatial inference pipeline built on `terrio` and `geo`, supporting lazy local and remote COG reading, prompt/AOI CRS reprojection, vector prompt loading (GeoJSON, GeoPackage, Shapefile, FlatGeobuf, GeoParquet), tiled automatic mask generation with cross-tile deduplication, sieving, simplification, and export to GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, Shapefile, or instance-ID GeoTIFF.
- **`geoai-cli`**: Single `geoai` binary with `segment`, `auto-mask`, `info`, and `models` subcommands.
- **Documentation**: Zensical documentation site deployed at <https://rust.opengeoai.org>.
