# Command Line

The `geoai` binary exposes ten subcommands: `info`, `models`, `segment`, `auto-mask`, `change-detect`, `semantic-segment`, `classify`, `search`, `detect` (with `--features ort`), and `mcp`.

## `geoai info`

Inspects a local or remote raster's dimensions, bands, data type, CRS, bounds, overviews, and estimated tile count without reading pixel data:

```bash
geoai info https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif
geoai info scene.tif --tile-size 1024 --overlap 128 --json
```

## `geoai models`

Lists supported model presets across SAM, DINOv2, SegFormer, CLIP, and SigLIP, downloads hosted safetensors weights into the local Hugging Face cache, and prints cached weight paths:

```bash
geoai models list
geoai models list --json
geoai models download mobile-sam
geoai models download dinov2-small
geoai models download segformer-b0-ade
geoai models download clip-vit-b-32
geoai models path mobile-sam
```

## `geoai segment`

Segments objects from point prompts (`--point`), exclusion points (`--bg-point`), bounding boxes (`--box`), or vector prompt files (`--prompts`):

```bash
# Single building with an EPSG:4326 point prompt on a UTM/projected raster
geoai segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --point -117.599896,47.655345 \
  --prompt-crs EPSG:4326 \
  -o building_pt.gpkg

# Bounding box prompt, reprojected to EPSG:4326 GeoJSON with simplification
geoai segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --box -117.5995,47.6518,-117.5988,47.6520 \
  --prompt-crs EPSG:4326 \
  --simplify 0.5 \
  --dst-crs EPSG:4326 \
  -o building_box.geojson

# Vector file of box or point prompts (GeoJSON, GeoPackage, Shapefile)
geoai segment \
  wa_building_image.tif \
  --prompts building_bboxes.geojson \
  -o buildings.gpkg
```

### Shared Model, Raster, and Output Options

- `--model`: `mobile-sam` (default), `sam-vit-b`, `sam-vit-l`, or `sam-vit-h`.
- `--weights`: Local `.safetensors` path (bypasses Hugging Face Hub).
- `--onnx-encoder` / `--onnx-decoder`: Optional ONNX Runtime SAM 2 / SAM 2.1 / SAM 3 encoder and decoder sessions (requires building `geoai-cli` with `--features ort`).
- `--device`: `auto` (default), `cpu`, `cuda`, `cuda:N`, `metal`, `metal:N`.
- `--bands`: Three 1-based band indices such as `4,1,2` (defaults to `1,2,3`, or `1,1,1` for single-band rasters).
- `--stretch`: `auto` (pass-through for 8-bit rasters, 2-98% percentile stretch for 16-bit/float rasters), `u8`, `min-max`, or `percentile`.
- `--overview`: Optional 0-based overview level to read instead of full resolution.
- `-o, --output`: Output format is detected from the extension (`.gpkg`, `.geojson`, `.fgb`, `.parquet`, `.shp`, or `.tif` for a raster output).
- `--layer`: Output vector layer name (default: `masks`).
- `--simplify`, `--sieve`, `--min-area`, `--eight-connected`: Vectorization and filtering controls.
- `--dst-crs`: Reproject vector outputs to a target CRS (for example `EPSG:4326`); `.tif` raster outputs remain in the source raster CRS.
- `--json`: Print a machine-readable JSON summary to stdout.

## `geoai auto-mask`

Runs tiled automatic mask generation across a whole raster or an `--aoi` bounding box, dropping clipped internal seam fragments and deduplicating overlapping polygons across tiles:

```bash
geoai auto-mask \
  https://huggingface.co/datasets/giswqs/geospatial/resolve/main/uc_berkeley.tif \
  --tile-size 1024 \
  --overlap 128 \
  --points-per-side 16 \
  --min-area-px 100 \
  --simplify 0.5 \
  -o uc_berkeley.gpkg
```

Key flags: `--aoi X0,Y0,X1,Y1`, `--aoi-crs`, `--pred-iou-thresh` (default `0.86`), `--stability-thresh` (default `0.90`), `--box-nms-thresh` (default `0.70`), `--drop-border` (default `4`).

## `geoai change-detect`

Runs dense DINOv2 patch-embedding change detection between two co-registered rasters, writing a continuous `Float32` cosine-distance GeoTIFF and optional thresholded change polygons:

```bash
geoai change-detect before.tif after.tif \
  --model dinov2-small \
  --tile-size 518 \
  --overlap 64 \
  --threshold 0.35 \
  -o change_map.tif \
  --polygons changes.geojson
```

Supported presets: `dinov2-small` (auto-downloads from `lmz/candle-dino-v2`), `dinov2-base`, and `dinov2-large` (via local `--weights`). Pass `--aoi X0,Y0,X1,Y1` (and optional `--aoi-crs`) to restrict change detection to a sub-region.

`-o` always writes the change GeoTIFF in the source raster CRS. `--layer` (default `changes`), `--simplify`, `--sieve`, `--min-area`, `--eight-connected`, and `--dst-crs` apply only to the vector file written by `--polygons`. Passing any of them, or `--threshold`, without `--polygons` prints a warning to stderr.

## `geoai semantic-segment`

Runs tiled SegFormer semantic segmentation over a raster, writing either a `UInt16` class GeoTIFF (`.tif`) or polygonized class vectors (`.gpkg`, `.geojson`, `.fgb`, `.parquet`, `.shp`):

```bash
# Multi-class raster output from a Hugging Face SegFormer repo
geoai semantic-segment scene.tif \
  --repo nvidia/segformer-b0-finetuned-ade-512-512 \
  --tile-size 512 \
  --overlap 64 \
  -o classes.tif

# Vectorize all predicted classes to GeoPackage (omit --background-class for ADE20K where class 0 is "wall")
geoai semantic-segment scene.tif \
  --repo nvidia/segformer-b0-finetuned-ade-512-512 \
  --sieve 16 \
  -o classes.gpkg
```

For local weights without Hugging Face Hub, pass `--weights <model.safetensors>` along with `--config <config.json>` (or `--model segformer-b0..b5 --num-classes <N>`). Pass `--aoi X0,Y0,X1,Y1` (and optional `--aoi-crs`) to process a sub-region. When `geoai-cli` is built with `--features ort`, pass `--onnx <model.onnx>` to run a `geoai` ONNX semantic segmentation model (reading `<model>.onnx.json` sidecar metadata when present).

## `geoai classify`

Runs zero-shot image classification against candidate text labels using CLIP (`clip-vit-b-32`, default) or SigLIP (`siglip-base-224`):

```bash
geoai classify scene.tif \
  --model clip-vit-b-32 \
  --label "residential buildings and suburban roads" \
  --label "dense forest canopy" \
  --label "open water and river" \
  --json
```

Use `--max-size` (default `1024`) to bound the maximum raster edge read before classification, `--aoi X0,Y0,X1,Y1` (and optional `--aoi-crs`) to classify a sub-region, or `--weights` and `--tokenizer` for offline execution.

## `geoai search`

Runs tiled zero-shot visual search across a local GeoTIFF or remote COG for a natural-language query using batched CLIP or SigLIP inference, ranking the top-K matching tiles and optionally writing georeferenced tile footprints:

```bash
geoai search scene.tif \
  --query "solar panels" \
  --model clip-vit-b-32 \
  --tile-size 512 \
  --top-k 10 \
  --dst-crs EPSG:4326 \
  -o solar_hits.geojson
```

Key flags: `--aoi X0,Y0,X1,Y1`, `--aoi-crs`, `--overlap` (default `0`), `--min-score`, `--batch-size` (default `16`), `--layer` (default `search_hits`), and `--json`.

## `geoai detect` (ONNX Runtime)

Runs tiled ONNX object detection (`OrtDetector`) over a raster, optionally refining every detected bounding box with SAM (`--refine-sam`). Requires building `geoai-cli` with `--features ort`:

```bash
cargo build --release -p geoai-cli --features ort
geoai detect scene.tif \
  --onnx detector.onnx \
  --score-thresh 0.35 \
  --refine-sam \
  -o detections.gpkg
```

Pass `--aoi X0,Y0,X1,Y1` (and optional `--aoi-crs`) to restrict detection to a sub-region.

## `geoai mcp`

Starts the Model Context Protocol (MCP) stdio server with an in-memory LRU tile embedding cache for AI coding assistants and agents:

```bash
geoai mcp --device auto --cache-size 8 --output-dir ./outputs --input-dir ./data --no-remote --offline
```

See [MCP Server](mcp.md) for client configuration and tool schemas.
