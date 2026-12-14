# Benchmarks

This page reports measured baseline numbers for `geoai-rs` on real public Cloud Optimized GeoTIFF (COG) data, together with reproducible commands so you can measure your own hardware and accelerators (CPU, Apple Metal / Accelerate, CUDA, or MKL).

## Test Environment

- **CPU**: Intel Xeon w7-3445 (40 logical CPUs, pure-Rust CPU backend, no BLAS or GPU feature enabled)
- **OS**: Linux `x86_64`
- **Build profile**: `cargo build --release -p geoai-cli` (symbols stripped) and `node js/build.mjs web release` (`--profile release` + `wasm-opt -Os`; see `wasm-release` for size-optimized fat-LTO builds)
- **Dataset**: [`wa_building_image.tif`](https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif) (public remote COG)
- **Model**: `mobile-sam` (`mobile_sam-tiny-vitt.safetensors`, ~40.6 MB)

## Summary Results

| Benchmark | Measured Result | Notes |
| --- | --- | --- |
| Cold CLI startup (`geoai --version`, median of 5 runs) | **2.0 ms** | Single static Rust binary; zero Python or GDAL import overhead |
| Stripped `geoai` CLI binary (`x86_64-unknown-linux-gnu`) | **81 MB** | Includes Candle CPU kernels, `terrio` COG/vector I/O, and MCP server |
| `geoai-wasm` optimized `.wasm` bundle (raw / gzip) | **11.1 MiB / 3.79 MiB** | Pure-Rust MobileSAM + in-memory GeoTIFF decoding (`tokenizers` excluded) |
| Remote COG metadata inspect (`geoai info`, no full download) | **1.00 s** | HTTP Range header + IFD read only |
| MobileSAM prompted segmentation on remote COG (CPU, cold tile) | **26.1 s** | Remote tile fetch + 1024x1024 ViT-Tiny encoder + mask decode + GeoJSON |
| Stateful tile embedding cache miss vs. hit (Python `Segmenter`, CPU) | **31.58 s -> 0.153 s (207x speedup)** | Second prompt inside the same tile reuses cached embedding and skips encoding |

> Hardware accelerators (`--features metal`, `--features accelerate`, `--features cuda`, or `--features mkl`) substantially reduce tile encoding latency compared with portable pure-Rust CPU execution. On Apple Silicon, prebuilt `aarch64-apple-darwin` release archives and Python wheels automatically enable `--features accelerate`.

## Concurrency & Caching Design

- **LRU tile embedding cache** (`TileEmbeddingCache`): Shared across `geoai-mcp`, `geoai-rs` Python `Segmenter`, and `geoai-wasm` `GeoAiSession`. Interactive follow-up prompts (adding foreground/background points or refining a box inside an already-encoded tile) skip both raster I/O and the image encoder, dropping latency from tens of seconds to ~150 ms on CPU.
- **COG tile prefetching**: Multi-tile pipelines (`auto_mask_raster`, `semantic_segment_raster`, and `change_detect_rasters`) prefetch upcoming tile windows on a scoped background thread (bounded to 2 buffered tiles) in deterministic order so remote HTTP Range fetches overlap with model inference without unbounded memory growth.

## Reproducing Locally

### 1. Cold CLI startup and remote COG metadata

```bash
cargo build --release -p geoai-cli
hyperfine --warmup 2 --runs 5 "./target/release/geoai --version"
./target/release/geoai info \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --json
```

### 2. Single-tile MobileSAM segmentation on a remote COG

```bash
./target/release/geoai segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --box -117.5995,47.6518,-117.5988,47.6520 \
  --prompt-crs EPSG:4326 \
  --dst-crs EPSG:4326 \
  --device auto \
  -o building.geojson
```

### 3. Stateful tile embedding cache speedup (Python)

```python
import time
import geoai_rs

url = "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif"
seg = geoai_rs.Segmenter(model="mobile-sam", device="auto", cache_size=8)

t0 = time.perf_counter()
r1 = seg.segment(
    url,
    boxes=[(-117.5995, 47.6518, -117.5988, 47.6520)],
    prompt_crs="EPSG:4326",
    dst_crs="EPSG:4326",
)
t1 = time.perf_counter()
r2 = seg.segment(
    url,
    boxes=[(-117.5991, 47.6514, -117.5984, 47.6516)],
    prompt_crs="EPSG:4326",
    dst_crs="EPSG:4326",
)
t2 = time.perf_counter()

print(f"Cache miss: {t1 - t0:.3f}s (misses={r1['cache_misses']})")
print(f"Cache hit:  {t2 - t1:.3f}s (hits={r2['cache_hits']})")
print(f"Speedup:    {(t1 - t0) / (t2 - t1):.1f}x")
```

### 4. WebAssembly bundle size

```bash
node js/build.mjs web release
ls -lh js/pkg/geoai_wasm_bg.wasm
gzip -c js/pkg/geoai_wasm_bg.wasm | wc -c
```
