# Models & Candle Integration

`crates/geoai-candle` integrates [huggingface/candle](https://github.com/huggingface/candle) as the primary pure-Rust inference backend for `geoai-rs`.

## Why Candle

1. **Zero C++/Python/GDAL runtime**: Builds cleanly with `cargo` on Linux, macOS, and Windows with default features, and for WebAssembly (`wasm32-unknown-unknown`) when compiled with `--no-default-features --features wasm` (disabling the native-only `hub` / `hf-hub` blocking client and `vision-text` tokenizer) and loading weights via `CandleSam::from_safetensors_bytes`.
2. **WASM compatibility**: Both GeoLibre (browser) and RustGIS plugins (`wasm32-unknown-unknown`) can run MobileSAM directly in WebAssembly.
3. **Two-stage embedding cache**: Image encoding runs once per tile; prompt decoding runs in milliseconds for interactive refinement and dense auto-mask point grids.
4. **Native accelerators**: Enable `metal`, `accelerate`, `cuda`, or `mkl` via Cargo features.

## Supported SAM Presets

| Slug | Backbone | Approx. Size | Default Weight Source | Notes |
| --- | --- | --- | --- | --- |
| `mobile-sam` | TinyViT-5M | ~40 MB | `hf://lmz/candle-sam/mobile_sam-tiny-vitt.safetensors` | Default; fast on CPU and WASM |
| `sam-vit-b` | ViT-Base | ~375 MB | `hf://lmz/candle-sam/sam_vit_b_01ec64.safetensors` | Higher accuracy; recommended with GPU |
| `sam-vit-l` | ViT-Large | ~1249 MB | Local `--weights` safetensors | Meta-format `image_encoder.*` keys |
| `sam-vit-h` | ViT-Huge | ~2564 MB | Local `--weights` safetensors | Meta-format `image_encoder.*` keys |

## SAM Preprocessing & Prompt Encoding Details

`CandleSam` follows Meta's Segment Anything geometry pipeline:

- Resizes each tile preserving aspect ratio so the longest side is `1024` pixels, normalizes with ImageNet mean/std, and pads bottom-right with zeros to `1024 x 1024`.
- Scales point and box coordinates into the resized `1024` coordinate frame and encodes both points (foreground/background) and 3D `[B, 2, 256]` box corner prompts.
- Computes stability scores on the raw `256 x 256` decoder logits (matching `candle-transformers`) before bilinearly upsampling, unpadding, and thresholding back to the tile's exact pixel grid.

## Additional Pure-Rust Candle Models

Beyond Segment Anything, `geoai-candle` ships three additional vision backbones from `candle-transformers`, wired into the high-level `geoai` pipeline and CLI:

| Family | Presets / Weight Sources | Trait (`geoai-core`) | CLI Command | Use Cases |
| --- | --- | --- | --- | --- |
| **DINOv2** | `dinov2-small` (auto-downloads from `lmz/candle-dino-v2`); `dinov2-base` and `dinov2-large` (local `--weights`) | `ImageEmbedder` | `geoai change-detect` | Global tile embeddings, dense patch similarity, change detection |
| **SegFormer** | `nvidia/segformer-b0-finetuned-ade-512-512` (Hub `--repo`); `segformer-b0` through `segformer-b5` (local `--weights` + optional `--config`) | `SemanticSegmenter` | `geoai semantic-segment` | Land-cover / land-use classification, tiled multi-class semantic masks |
| **CLIP & SigLIP** | `clip-vit-b-32` (`sentence-transformers/clip-ViT-B-32` `0_CLIPModel/model.safetensors` + `openai/clip-vit-base-patch32` `tokenizer.json`), `siglip-base-224` (`google/siglip-base-patch16-224`) | `ZeroShotClassifier` | `geoai classify` | Zero-shot tile and AOI labeling against arbitrary text prompts |

### Examples

```bash
# Dense DINOv2 patch-embedding change detection between two co-registered GeoTIFFs
geoai change-detect before.tif after.tif -o change.tif --polygons changes.geojson --threshold 0.35

# Tiled SegFormer semantic segmentation to a UInt16 class GeoTIFF or GeoPackage polygons
geoai semantic-segment scene.tif --repo nvidia/segformer-b0-finetuned-ade-512-512 -o classes.tif

# Zero-shot aerial scene classification with CLIP or SigLIP
geoai classify scene.tif --model clip-vit-b-32 \
  --label "residential buildings and suburban roads" \
  --label "dense forest canopy" \
  --label "open water and river"
```

## Optional ONNX Runtime Backend (`geoai-ort`)

For models that are not yet ported to Candle (such as SAM 2 / SAM 2.1 / SAM 3, DETR / RT-DETR, custom PyTorch models exported from Python `geoai`, or custom open-vocabulary `Detector` integrations like GroundingDINO), enable the optional `ort` feature on `geoai`:

```toml
geoai = { version = "0.3", features = ["ort"] }
```

Default builds keep `ort` disabled so pure-Rust CLI and `wasm32-unknown-unknown` builds stay free of C/C++ runtime dependencies. By default `geoai-ort` uses `ort`'s `load-dynamic` mode (loading `libonnxruntime` at runtime via `ORT_DYLIB_PATH` or standard system paths). To bundle prebuilt ONNX Runtime binaries automatically instead of dynamic loading, disable default features on `geoai-ort`:

```toml
geoai-ort = { version = "0.3", default-features = false, features = ["download-binaries"] }
```

### Supported ONNX Workflows

- **SAM 2 / SAM 2.1 / SAM 3 ONNX (`OrtSam`)**: Implements `geoai_core::Segmenter` with two-stage `encode_tile` (supporting both single-scale SAM 1 embeddings and multi-scale `high_res_feats_0`/`high_res_feats_1` feature pyramids) and fast `decode`.
- **Python `geoai` `.onnx.json` sidecars (`GeoAiOnnxMetadata`)**: Automatically reads `<model>.onnx.json` exported by Python `geoai.export_pytorch_to_onnx` and `geoai.export_to_onnx`, honoring `input_shape`, `id2label`, `box_format` (`cxcywh_norm`, `xyxy_px`, `xyxy_norm`), and `zscore`, `minmax`, `percentile`, `welford`, or `both` normalization.
- **Generic ONNX Models**: `OrtSemanticSegmenter` (implements `SemanticSegmenter`), `OrtDetector` (implements `Detector` with class-aware NMS and exact `id2label` class filtering for DETR, RT-DETR, and Python `geoai` detection exports), and `OrtImageClassifier`.
- **Detection-to-Segmentation (`detect_and_segment`)**: Bridges any `Detector` implementation (such as `OrtDetector` or a custom open-vocabulary GroundingDINO detector) into any `Segmenter` (Candle MobileSAM or ONNX SAM 2), encoding each tile once and decoding a refined polygon mask per detected box.
