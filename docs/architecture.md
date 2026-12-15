# Architecture & Roadmap

## Layered Architecture

```mermaid
flowchart TB
  subgraph Frontends["Interfaces & Plugins"]
    CLI["geoai-cli (CLI)"]
    MCP["geoai-mcp (MCP Server)"]
    PY["python/ (geoai-rs PyPI)"]
    WASM["geoai-wasm + js/ (npm)"]
    PLUGINS["GeoLibre & RustGIS Plugins"]
  end

  subgraph Pipeline["Geospatial Pipeline"]
    GEOAI["geoai (terrio + geo)"]
  end

  subgraph Core["Runtime-Independent Core"]
    CORE["geoai-core (Traits, TileGrid, Prompts, NMS)"]
  end

  subgraph Backends["ML Inference Backends"]
    CANDLE["geoai-candle (Pure Rust: SAM, DINOv2, SegFormer, CLIP, SigLIP)"]
    ORT["geoai-ort (Opt-in ONNX Runtime: SAM 2/3, DETR, .onnx.json)"]
  end

  CLI --> GEOAI
  MCP --> GEOAI
  PY --> GEOAI
  WASM --> CORE
  WASM --> CANDLE
  PLUGINS --> WASM
  PLUGINS --> CORE
  GEOAI --> CORE
  GEOAI --> CANDLE
  GEOAI -. optional --features ort .-> ORT
  CANDLE --> CORE
  ORT --> CORE
```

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

## Completed Roadmap Milestones

All milestones in the initial roadmap ([GitHub Issue #4](https://github.com/opengeos/geoai-rs/issues/4)) are complete:

- [x] **M1 & M2**: Core pipeline (`geoai-core`), Candle SAM backend (`geoai-candle`), `terrio` COG/vector pipeline (`geoai`), and `geoai-cli` (published as `v0.1.0` on crates.io).
- [x] **M3**: Stdio MCP server (`geoai-mcp`) with cached tile embeddings, `geoai-wasm` + Web Worker JS wrapper (`geoai-wasm` on npm) for GeoLibre, and a `wasm32-unknown-unknown` plugin for RustGIS (released in `v0.2.0`).
- [x] **M4**: Python wheels (`geoai-rs` on PyPI, `pyo3` + `maturin`), additional Candle vision models (DINOv2, SegFormer, CLIP, SigLIP), and optional native `geoai-ort` (ONNX Runtime) backend (released in `v0.2.0`).
- [x] **M5**: Smaller `geoai-wasm` bundle (`vision-text` feature-gating), `wasm-dev` linking fix, faster release wheels with Apple Silicon `accelerate`, and Python PEP 561 type stubs + `to_geodataframe()` (released in `v0.3.0`).
- [x] **M6**: Multi-model parity across Python (`geoai_rs`), MCP (`geoai-mcp`), and CLI (`geoai models` across all families + opt-in `--features ort` for ONNX SAM, semantic segmentation, and `geoai detect`) (released in `v0.3.0`).
- [x] **M7**: Scoped-thread COG tile prefetching, live zero-backend WASM browser playground (`https://rust.opengeoai.org/demo/`), one-line CLI installers (`install.sh`, `install.ps1`) + `cargo-binstall` metadata, and reproducible benchmarks (`docs/benchmarks.md`) (released in `v0.3.0`).
