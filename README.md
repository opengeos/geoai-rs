# geoai-rs

[![crates.io](https://img.shields.io/crates/v/geoai.svg)](https://crates.io/crates/geoai) [![docs.rs](https://docs.rs/geoai/badge.svg)](https://docs.rs/geoai) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Pure-Rust GeoAI inference: run Segment Anything and other models on
georeferenced rasters and get georeferenced vectors back, with no Python,
PyTorch or GDAL.

> **Status:** early development (M1 & M2 implemented: `geoai-core`, `geoai-candle`, `geoai`, and `geoai-cli`). Documentation: <https://rust.opengeoai.org>.

## Goals

- Point and box prompts on a Cloud Optimized GeoTIFF (COG), with output to
  GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, or mask GeoTIFF in the source CRS.
- Automatic mask generation over whole scenes, tiled and stitched so large
  images run on a laptop.
- One core library behind every interface: the `geoai` Rust crate, a CLI, an MCP
  server, Python bindings (`geoai-rs` on PyPI), and a WebAssembly build
  (`geoai-wasm` on npm) for the browser.
- Plugins for [RustGIS](https://github.com/opengeos/RustGIS) and
  [GeoLibre](https://github.com/opengeos/GeoLibre).

geoai-rs builds on [terrio](https://github.com/opengeos/terrio) for raster
and vector I/O and [huggingface/candle](https://github.com/huggingface/candle)
for pure-Rust inference, bringing what
[segment-geospatial](https://github.com/opengeos/segment-geospatial) and
[geoai](https://github.com/opengeos/geoai) do in Python to the opengeos Rust
stack.

## Workspace Crates

- `crates/geoai-core`: Runtime-independent pipeline types (`GeoTransform`,
  `Prompt`, `PixelPrompt`, `ImageTile`, `Mask`, `TileGrid`, `AutoMaskConfig`,
  `BandStretch`, and the two-stage `Segmenter` trait).
- `crates/geoai-candle`: Pure-Rust Candle backend (MobileSAM `TinyViT-5M`
  default plus SAM ViT-B/L/H, with optional `cuda`, `metal`, `accelerate`, and
  `mkl` features).
- `crates/geoai`: High-level geospatial pipeline built on `terrio` and `geo`.
- `crates/geoai-mcp`: Model Context Protocol (MCP) stdio server with cached tile embeddings.
- `crates/geoai-wasm` + `js/`: WebAssembly (`wasm32-unknown-unknown`) bindings and `geoai-wasm` Web Worker package.
- `plugins/geolibre/` and `plugins/rustgis/`: GeoLibre MapLibre control and RustGIS WASM plugin.
- `python/`: PyO3 + maturin Python bindings (`geoai-rs` on PyPI, `import geoai_rs`).
- `crates/geoai-cli`: `geoai` CLI (`segment`, `auto-mask`, `info`, `models`, `mcp`).

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Build the documentation site locally with [Zensical](https://zensical.org):

```bash
uvx --from zensical zensical build
```

## License

MIT
