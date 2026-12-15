# geoai-rs

[![crates.io](https://img.shields.io/crates/v/geoai.svg)](https://crates.io/crates/geoai) [![PyPI](https://img.shields.io/pypi/v/geoai-rs.svg)](https://pypi.org/project/geoai-rs/) [![npm](https://img.shields.io/npm/v/geoai-wasm.svg)](https://www.npmjs.com/package/geoai-wasm) [![CI](https://github.com/opengeos/geoai-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/opengeos/geoai-rs/actions/workflows/ci.yml) [![docs.rs](https://docs.rs/geoai/badge.svg)](https://docs.rs/geoai) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/opengeos/geoai-rs/blob/main/LICENSE)

Pure-Rust GeoAI inference: run Segment Anything, DINOv2 change detection, SegFormer semantic segmentation, CLIP/SigLIP zero-shot classification, and optional ONNX Runtime models on local GeoTIFFs and remote Cloud Optimized GeoTIFFs (COGs), and write georeferenced vectors or rasters back in the source CRS with zero Python, PyTorch, or GDAL dependencies.

Documentation: <https://rust.opengeoai.org> | Live WASM Playground: <https://rust.opengeoai.org/demo/> | Benchmarks: <https://rust.opengeoai.org/benchmarks/>

![geoai-rs real-data showcase](https://raw.githubusercontent.com/opengeos/geoai-rs/main/docs/assets/geoai_showcase.png)

`geoai-rs` builds on [terrio](https://github.com/opengeos/terrio) for pure-Rust geospatial I/O and [huggingface/candle](https://github.com/huggingface/candle) for pure-Rust tensor execution, bringing workflows from [segment-geospatial](https://github.com/opengeos/segment-geospatial) and [geoai](https://github.com/opengeos/geoai) to the opengeos Rust stack across CLI, Rust, Python, MCP, WebAssembly, [GeoLibre](https://github.com/opengeos/GeoLibre), and [RustGIS](https://github.com/opengeos/RustGIS).

## Key Features

- **Zero Python, PyTorch, or GDAL**: Single native binary or WebAssembly module with lazy HTTP/S3/GCS/Azure COG window reads, CRS reprojection, polygonization, sieving, simplification, and export to GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, Shapefile, or GeoTIFF.
- **Prompted & Automatic Segmentation**: Point, background point, bounding box, and vector-file prompts, plus tiled automatic mask generation with cross-tile seam deduplication.
- **Multi-Model Pure-Rust Vision Stack**: MobileSAM, SAM ViT-B/L/H, DINOv2 dense change detection, SegFormer tiled semantic segmentation, and CLIP/SigLIP zero-shot classification via Candle (with optional Metal, Accelerate, CUDA, and MKL acceleration).
- **Optional ONNX Runtime (`--features ort`)**: Run SAM 2/2.1/3 ONNX, DETR/RT-DETR, custom Python `geoai` `.onnx.json` sidecar exports, and `detect_and_segment` pipelines while keeping default builds 100% pure Rust.
- **One Core, Every Interface**: Rust crate (`geoai`), CLI (`geoai`), stdio MCP server with cached tile embeddings (`geoai mcp`), Python wheels (`geoai-rs` on PyPI), WebAssembly Web Worker package (`geoai-wasm` on npm), and plugins for GeoLibre and RustGIS.

## Installation

### CLI (Prebuilt Binaries / Rust)

```bash
# Linux & macOS one-line installer
curl -LsSf https://rust.opengeoai.org/install.sh | sh

# Windows PowerShell one-line installer
powershell -ExecutionPolicy ByPass -c "irm https://rust.opengeoai.org/install.ps1 | iex"

# Or install prebuilt binaries via cargo-binstall (no compile):
cargo binstall geoai-cli

# Or build from source via crates.io (Rust 1.95+):
cargo install geoai-cli
```

For Apple Silicon GPU (`--features metal`), macOS Accelerate (`--features accelerate`), NVIDIA CUDA (`--features cuda`), or Intel MKL (`--features mkl`), see the [Installation Guide](https://rust.opengeoai.org/installation/).

### Rust Library

```bash
cargo add geoai
# Optional ONNX Runtime backend:
cargo add geoai --features ort
```

### Python (`geoai-rs`)

```bash
pip install geoai-rs
```

### JavaScript / WebAssembly (`geoai-wasm`)

```bash
npm install geoai-wasm
```

## Quick Start

### Command Line

```bash
# Inspect a remote COG without downloading the whole file
geoai info https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif

# Segment a building from an EPSG:4326 bounding box into GeoPackage
geoai segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --box -117.5995,47.6518,-117.5988,47.6520 \
  --prompt-crs EPSG:4326 \
  -o building.gpkg

# Run tiled semantic segmentation with SegFormer
geoai semantic-segment scene.tif \
  --repo nvidia/segformer-b0-finetuned-ade-512-512 \
  -o landcover.tif

# Run dense DINOv2 change detection between two co-registered GeoTIFFs
geoai change-detect before.tif after.tif -o change.tif --polygons changes.geojson

# Zero-shot aerial scene classification with CLIP or SigLIP
geoai classify scene.tif \
  --label "residential buildings and roads" \
  --label "dense forest canopy" \
  --label "open water"
```

### Python

```python
import geoai_rs

seg = geoai_rs.Segmenter(model="mobile-sam", cache_size=8)
result = seg.segment(
    "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif",
    boxes=[(-117.5995, 47.6518, -117.5988, 47.6520)],
    prompt_crs="EPSG:4326",
    dst_crs="EPSG:4326",
    output_path="building.gpkg",
)
print(result["feature_count"], result["cache_hits"])
```

### Rust

```rust
use geoai::candle::{CandleSam, DevicePreference, SamModel};
use geoai::core::Prompt;
use geoai::{SegmentRequest, SpatialRef, segment_raster};

let mut sam = CandleSam::from_hub(SamModel::MobileSam, DevicePreference::Auto)?;
let mut req = SegmentRequest::new(
    "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif",
    vec![Prompt::Box { x0: -117.5995, y0: 47.6518, x1: -117.5988, y1: 47.6520 }],
);
req.prompt_crs = Some(SpatialRef::from_epsg(4326)?);
segment_raster(&mut sam, &req)?.write_vector("building.gpkg")?;
```

## Supported Models & Backends

| Model Family | Backend | Presets / Sources | CLI / Pipeline |
| --- | --- | --- | --- |
| **Segment Anything** | `geoai-candle` (pure Rust) | `mobile-sam` (~40 MB default), `sam-vit-b`, `sam-vit-l`, `sam-vit-h` | `geoai segment`, `geoai auto-mask`, MCP, Python, WASM |
| **DINOv2** | `geoai-candle` (pure Rust) | `dinov2-small` (Hub), `dinov2-base`, `dinov2-large` | `geoai change-detect`, `change_detect_rasters` |
| **SegFormer** | `geoai-candle` (pure Rust) | Hugging Face `--repo` (e.g. `nvidia/segformer-b0-finetuned-ade-512-512`), `segformer-b0..b5` | `geoai semantic-segment`, `semantic_segment_raster` |
| **CLIP & SigLIP** | `geoai-candle` (pure Rust) | `clip-vit-b-32`, `siglip-base-224` | `geoai classify`, `geoai search`, `classify_raster`, `search_raster` |
| **ONNX Models (SAM 2/2.1/3, DETR, Python `geoai` `.onnx.json`)** | `geoai-ort` (opt-in `--features ort`) | Local `.onnx` (+ automatic `<model>.onnx.json` sidecar) | `OrtSam`, `OrtSemanticSegmenter`, `OrtDetector`, `detect_and_segment` |

## Workspace Layout

- `crates/geoai-core`: Runtime-independent types and vision traits (`GeoTransform`, `Prompt`, `TileGrid`, `AutoMaskConfig`, `BandStretch`, `Segmenter`, `ImageEmbedder`, `SemanticSegmenter`, `ZeroShotClassifier`, `Detector`).
- `crates/geoai-candle`: Pure-Rust Candle backend with optional `cuda`, `metal`, `accelerate`, `mkl`, `vision-text` (CLIP/SigLIP tokenizer, enabled by default on native and omitted from `wasm`), and `wasm` features.
- `crates/geoai-ort`: Optional ONNX Runtime backend (`--features ort`).
- `crates/geoai`: High-level geospatial pipeline built on `terrio` and `geo`.
- `crates/geoai-mcp`: Model Context Protocol (MCP) stdio server with cached tile embeddings.
- `crates/geoai-wasm` + `js/`: WebAssembly (`wasm32-unknown-unknown`) bindings and `geoai-wasm` Web Worker package.
- `plugins/geolibre/` and `plugins/rustgis/`: GeoLibre MapLibre control and RustGIS ABI v1 WASM plugin.
- `python/`: PyO3 + maturin Python bindings (`geoai-rs` on PyPI, `import geoai_rs`).
- `crates/geoai-cli`: `geoai` CLI (`segment`, `auto-mask`, `change-detect`, `semantic-segment`, `classify`, `search`, `detect` with `--features ort`, `info`, `models`, `mcp`).

## Development

```bash
# Format, lint, and test the Rust workspace (excluding PyO3 cdylib)
cargo fmt --all -- --check
cargo clippy --workspace --exclude geoai-py --all-targets -- -D warnings
cargo clippy -p geoai --features ort --all-targets -- -D warnings
cargo test --workspace --exclude geoai-py

# Check WebAssembly target and TypeScript packages
cargo check --target wasm32-unknown-unknown -p geoai-wasm
npm --prefix js run typecheck && npm --prefix js run build

# Build and test Python bindings
cd python
python3 -m venv .venv && source .venv/bin/activate
pip install maturin pytest
maturin develop && pytest tests
```

Build the documentation site locally with [Zensical](https://zensical.org):

```bash
uvx --from zensical zensical build
```

## License

MIT
