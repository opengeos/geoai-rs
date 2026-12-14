# geoai-rs

[![CI](https://github.com/opengeos/geoai-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/opengeos/geoai-rs/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/geoai.svg)](https://crates.io/crates/geoai) [![docs.rs](https://docs.rs/geoai/badge.svg)](https://docs.rs/geoai) [![PyPI](https://img.shields.io/pypi/v/geoai-rs.svg)](https://pypi.org/project/geoai-rs/) [![npm](https://img.shields.io/npm/v/geoai-wasm.svg)](https://www.npmjs.com/package/geoai-wasm) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/opengeos/geoai-rs/blob/main/LICENSE)

Pure-Rust GeoAI inference: run Segment Anything (MobileSAM and SAM ViT-B/L/H), DINOv2 change detection, SegFormer semantic segmentation, CLIP/SigLIP zero-shot classification, and optional ONNX Runtime models on local GeoTIFFs and remote Cloud Optimized GeoTIFFs (COGs), and write georeferenced vectors (GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, Shapefile) or rasters back in the source CRS with no Python, PyTorch, or GDAL.

![geoai-rs real-data showcase](assets/geoai_showcase.png)

`geoai-rs` builds on [terrio](https://github.com/opengeos/terrio) for pure-Rust geospatial I/O and [huggingface/candle](https://github.com/huggingface/candle) for pure-Rust tensor execution, bringing workflows from [segment-geospatial](https://github.com/opengeos/segment-geospatial) and [geoai](https://github.com/opengeos/geoai) to the opengeos Rust stack.

## Key Capabilities

- **Lazy COG reading**: Stream only the window around your prompts or AOI from local GeoTIFFs and remote HTTP, S3, GCS, or Azure COGs via `terrio::open_raster_lazy`.
- **Prompted & automatic segmentation**: Pass point, background point, bounding box, or vector prompt files with automatic CRS reprojection via `terrio::crs`, or run tiled automatic mask generation with cross-tile seam deduplication.
- **Multi-model vision stack**: Pure-Rust Candle support for MobileSAM, SAM ViT-B/L/H, DINOv2 change detection, SegFormer semantic segmentation, and CLIP/SigLIP zero-shot classification, plus an opt-in ONNX Runtime backend (`--features ort`) for SAM 2/2.1/3, DETR/RT-DETR, and Python `geoai` `.onnx.json` sidecar exports.
- **Two-stage embedding reuse**: Encode a tile once (`Segmenter::encode_tile`) and decode many interactive prompt refinements (`Segmenter::decode`) in milliseconds, backed by an in-memory LRU cache in the MCP server, Python bindings, and WebAssembly worker.
- **One core, five interfaces**: Shipped as the `geoai` Rust crate, the `geoai` CLI, a stdio MCP server (`geoai mcp`), Python wheels (`geoai-rs` on PyPI), and WebAssembly (`geoai-wasm` on npm) with plugins for [GeoLibre](https://github.com/opengeos/GeoLibre) and [RustGIS](https://github.com/opengeos/RustGIS).

## Quick Examples

=== "CLI"

    ```bash
    # Inspect a remote COG without reading pixel data
    geoai info https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif

    # Segment a building with an EPSG:4326 bounding box into GeoPackage
    geoai segment \
      https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
      --box -117.5995,47.6518,-117.5988,47.6520 \
      --prompt-crs EPSG:4326 \
      -o building.gpkg

    # Run tiled semantic segmentation with SegFormer
    geoai semantic-segment scene.tif \
      --repo nvidia/segformer-b0-finetuned-ade-512-512 \
      -o landcover.tif
    ```

=== "Python"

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

=== "Rust"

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

=== "WebAssembly"

    ```ts
    import { GeoAiWorkerClient } from "geoai-wasm";

    const client = new GeoAiWorkerClient({ wasmModuleUrl: "/pkg/geoai_wasm.js" });
    await client.initFromUrl(
      "https://huggingface.co/lmz/candle-sam/resolve/8b4cb7c743f3b3cb8afd212a86ae15b1bbfdac97/mobile_sam-tiny-vitt.safetensors",
    );
    const cogUrl =
      "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif";
    const cogUint8Array = new Uint8Array(await (await fetch(cogUrl)).arrayBuffer());
    await client.setCogBytes(cogUint8Array);
    const geojson = await client.segment({
      points: [[-117.5991, 47.6519]],
      prompt_crs: "EPSG:4326",
      dst_crs: "EPSG:4326",
    });
    ```

=== "MCP"

    ```json
    {
      "mcpServers": {
        "geoai": {
          "command": "geoai",
          "args": ["mcp", "--cache-size", "8"]
        }
      }
    }
    ```
