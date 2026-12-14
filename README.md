# geoai-rs

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Pure-Rust GeoAI inference: run Segment Anything and other models on
georeferenced rasters and get georeferenced vectors back, with no Python,
PyTorch or GDAL.

> **Status:** early design. Nothing is published yet.

## Goals

- Point and box prompts on a Cloud Optimized GeoTIFF (COG), with output to
  GeoPackage or GeoJSON in the source CRS.
- Automatic mask generation over whole scenes, tiled and stitched so large
  images run on a laptop.
- One core library behind every interface: a Rust crate, a CLI, an MCP
  server, Python bindings and a WebAssembly build for the browser.
- Plugins for [RustGIS](https://github.com/opengeos/RustGIS) and
  [GeoLibre](https://github.com/opengeos/GeoLibre).

geoai-rs builds on [terrio](https://github.com/opengeos/terrio) for raster
and vector I/O, and brings what
[segment-geospatial](https://github.com/opengeos/segment-geospatial) and
[geoai](https://github.com/opengeos/geoai) do in Python to the opengeos Rust
stack.

## Development

The repository is a Cargo workspace. `crates/geoai-core` holds the
runtime-independent pipeline types: the map-to-pixel transform, prompts,
image tiles, masks and the `Segmenter` trait that each model backend
implements.

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## License

MIT
