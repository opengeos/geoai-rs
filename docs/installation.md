# Installation

`geoai-rs` ships across Rust (CLI and library crates), Python (`geoai-rs`), and JavaScript/WebAssembly (`geoai-wasm`).

## Command-Line Interface (`geoai`)

### Prebuilt Binary (One-Line Installer)

Install the latest prebuilt release binary with SHA-256 download integrity checking (no Rust toolchain required):

=== "Linux & macOS"

    ```bash
    curl -LsSf https://rust.opengeoai.org/install.sh | sh
    ```

=== "Windows (PowerShell)"

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://rust.opengeoai.org/install.ps1 | iex"
    ```

=== "cargo-binstall"

    ```bash
    cargo binstall geoai-cli
    ```

You can also download prebuilt archives directly from [GitHub Releases](https://github.com/opengeos/geoai-rs/releases).

### From crates.io

Requires Rust 1.95 or newer (edition 2024):

```bash
cargo install geoai-cli
```

### Build from Source with Hardware Acceleration

```bash
git clone https://github.com/opengeos/geoai-rs.git
cd geoai-rs
cargo build --release -p geoai-cli
```

The compiled binary is at `target/release/geoai`. Pass Cargo feature flags to enable native BLAS or GPU execution through Candle:

| Platform / Accelerator | Build Command |
| --- | --- |
| Default CPU (portable pure Rust) | `cargo build --release -p geoai-cli` |
| Apple Silicon (Metal GPU) | `cargo build --release -p geoai-cli --features metal` |
| macOS CPU (Apple Accelerate) | `cargo build --release -p geoai-cli --features accelerate` |
| NVIDIA GPU (CUDA, requires `nvcc`) | `cargo build --release -p geoai-cli --features cuda` |
| x86_64 CPU (Intel MKL) | `cargo build --release -p geoai-cli --features mkl` |

## Rust Library (`geoai`)

Add `geoai` to your `Cargo.toml`:

```bash
cargo add geoai
```

To enable the optional ONNX Runtime backend (`geoai-ort`) for SAM 2/2.1/3, DETR/RT-DETR, and Python `geoai` `.onnx.json` sidecar models:

```toml
geoai = { version = "0.3", features = ["ort"] }
```

By default `geoai` with `features = ["ort"]` enables `geoai-ort`'s `load-dynamic` feature, loading `libonnxruntime` at runtime via `ORT_DYLIB_PATH` or standard system library paths. Because Cargo unifies features across dependencies, adding `download-binaries` alongside `geoai/ort` will not disable `load-dynamic`; to bundle prebuilt ONNX Runtime binaries automatically instead, depend on `geoai` without the `ort` feature and add `geoai-ort` directly with `default-features = false, features = ["download-binaries"]`:

```toml
geoai = "0.3"
geoai-ort = { version = "0.3", default-features = false, features = ["download-binaries"] }
```

## Python Package (`geoai-rs`)

```bash
pip install geoai-rs
```

Or build from source in `python/` using `maturin`:

```bash
cd python
python3 -m venv .venv && source .venv/bin/activate
pip install maturin pytest
maturin develop --release
```

## JavaScript / WebAssembly (`geoai-wasm`)

```bash
npm install geoai-wasm
```

See [WebAssembly & Plugins](wasm.md) for building `crates/geoai-wasm` from source, configuring the Web Worker, and integrating the GeoLibre and RustGIS plugins.

## Model Weights & Offline Cache

On first run, `geoai` automatically downloads safetensors weights from Hugging Face Hub into the standard Hugging Face cache directory (`$HF_HUB_CACHE` or `~/.cache/huggingface/hub`):

- **SAM**: `lmz/candle-sam` (`mobile-sam`, `sam-vit-b`)
- **DINOv2**: `lmz/candle-dino-v2` (`dinov2-small`)
- **SegFormer**: Hugging Face repos containing root-level `config.json` and a single `model.safetensors` file passed via `--repo` (for example `nvidia/segformer-b0-finetuned-ade-512-512`)
- **CLIP / SigLIP**: `sentence-transformers/clip-ViT-B-32` + `openai/clip-vit-base-patch32` (`clip-vit-b-32`), `google/siglip-base-patch16-224` (`siglip-base-224`)

You can pre-download model weights, inspect cached file paths, or pass local `.safetensors` files (along with companion `config.json` for SegFormer or `tokenizer.json` for CLIP/SigLIP) for fully offline runs:

```bash
geoai models list
geoai models download mobile-sam
geoai models path mobile-sam
geoai segment scene.tif --weights /path/to/mobile_sam-tiny-vitt.safetensors --point 500150,4199850 -o out.gpkg
```
