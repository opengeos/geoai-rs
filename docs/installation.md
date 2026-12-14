# Installation

geoai-rs requires Rust 1.95 or newer (edition 2024).

## Build the CLI from Source

```bash
git clone https://github.com/opengeos/geoai-rs.git
cd geoai-rs
cargo build --release -p geoai-cli
```

The compiled binary is at `target/release/geoai`.

## Optional Hardware Acceleration

Pass Cargo feature flags to enable native BLAS or GPU execution through Candle:

| Platform / Accelerator | Build Command |
| --- | --- |
| Default CPU (portable pure Rust) | `cargo build --release -p geoai-cli` |
| Apple Silicon (Metal GPU) | `cargo build --release -p geoai-cli --features metal` |
| macOS CPU (Apple Accelerate) | `cargo build --release -p geoai-cli --features accelerate` |
| NVIDIA GPU (CUDA, requires `nvcc`) | `cargo build --release -p geoai-cli --features cuda` |
| x86_64 CPU (Intel MKL) | `cargo build --release -p geoai-cli --features mkl` |

## Model Weights

On first run, `geoai` downloads safetensors weights from Hugging Face Hub (`lmz/candle-sam`) into the standard Hugging Face cache directory (`$HF_HUB_CACHE` or `~/.cache/huggingface/hub`).

You can also pre-download weights explicitly or point to a local file offline:

```bash
geoai models list
geoai models download mobile-sam
geoai segment scene.tif --weights /path/to/mobile_sam-tiny-vitt.safetensors --point 500150,4199850 -o out.gpkg
```
