# Models & Candle Integration

`crates/geoai-candle` integrates [huggingface/candle](https://github.com/huggingface/candle) as the primary pure-Rust inference backend for `geoai-rs`.

## Why Candle

1. **Zero C++/Python/GDAL runtime**: Builds cleanly with `cargo` on Linux, macOS, and Windows with default features, and for WebAssembly (`wasm32-unknown-unknown`) when compiled with `--no-default-features` (disabling the native-only `hub` / `hf-hub` blocking client) and loading weights via `CandleSam::from_safetensors_bytes`.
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
