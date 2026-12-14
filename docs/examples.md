# Examples & Visual Showcase

All examples below run pure-Rust GeoAI inference directly on public Cloud Optimized GeoTIFFs (COGs) with zero Python, PyTorch, or GDAL dependencies.

![geoai-rs real-data showcase](assets/geoai_showcase.png)

*Real-data outputs on `wa_building_image.tif` (Spokane, WA; EPSG:3857): prompted building segmentation (`geoai segment` + MobileSAM), automatic mask generation (`geoai auto-mask` + MobileSAM), and tiled semantic segmentation (`geoai semantic-segment` + SegFormer-B0).*

## 1. Prompted Building Segmentation (Remote COG)

Stream only the tile around your prompt from a remote COG, reproject EPSG:4326 prompt coordinates into the raster CRS, segment with MobileSAM, and write georeferenced polygons:

```bash
geoai segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --box -117.5995,47.6518,-117.5988,47.6520 \
  --prompt-crs EPSG:4326 \
  --simplify 0.25 \
  --dst-crs EPSG:4326 \
  -o building.geojson
```

## 2. Tiled Automatic Mask Generation

Segment an entire aerial image across overlapping tiles while dropping clipped internal seam fragments and deduplicating overlapping masks:

```bash
geoai auto-mask \
  https://huggingface.co/datasets/giswqs/geospatial/resolve/main/uc_berkeley.tif \
  --tile-size 1024 \
  --overlap 128 \
  --points-per-side 16 \
  --min-area-px 100 \
  --simplify 0.5 \
  -o uc_berkeley_masks.gpkg
```

## 3. Tiled Semantic Segmentation (SegFormer)

Classify pixels across a raster with any Hugging Face SegFormer checkpoint, exporting either a `UInt16` class GeoTIFF or polygonized vector layers:

```bash
geoai semantic-segment \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --repo nvidia/segformer-b0-finetuned-ade-512-512 \
  --tile-size 512 \
  --overlap 64 \
  -o landcover.tif
```

## 4. Dense Change Detection (DINOv2)

Compute per-patch cosine distance between two co-registered rasters, writing a continuous `Float32` change-intensity GeoTIFF and thresholded change polygons:

```bash
geoai change-detect before.tif after.tif \
  --model dinov2-small \
  --threshold 0.35 \
  -o change_intensity.tif \
  --polygons changes.geojson
```

## 5. Zero-Shot Scene Classification (CLIP / SigLIP)

Rank arbitrary candidate text descriptions against a raster tile:

```bash
geoai classify \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  --model clip-vit-b-32 \
  --label "residential buildings and suburban roads" \
  --label "dense forest canopy" \
  --label "open water and river" \
  --json
```

## 6. Python `geoai` ONNX Semantic Segmentation with `geoai-ort`

Run semantic segmentation models exported from Python `geoai.export_pytorch_to_onnx` with automatic `<model>.onnx.json` sidecar discovery (honoring normalization, `input_shape`, `id2label`, and `has_background_class`):

```bash
ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
  cargo run -p geoai --features ort --example ort_sidecar_segment -- \
  model.onnx \
  https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif \
  out_classes.tif \
  out_polygons.geojson
```
