# Python Bindings (`geoai-rs`)

`geoai-rs` ships pure-Rust Python bindings built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/) (`geoai-rs` on PyPI, imported as `geoai_rs`), delivering Segment Anything, DINOv2 change detection, SegFormer semantic segmentation, and CLIP/SigLIP zero-shot classification on local GeoTIFFs, remote Cloud Optimized GeoTIFFs (COGs), and NumPy arrays with zero PyTorch or GDAL dependencies. All path parameters accept both `str` and `os.PathLike` (such as `pathlib.Path`), and the package ships PEP 561 type stubs (`py.typed` and `_geoai.pyi`).

## Installation

```bash
pip install geoai-rs
```

Or build locally from source with `maturin`:

```bash
cd python
maturin develop --release
```

## Prompted Segmentation on Remote COGs

`Segmenter` keeps loaded Candle weights and an in-memory LRU tile embedding cache across calls:

```python
import geoai_rs

url = "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif"
info = geoai_rs.inspect_raster(url)
print(info["raster"]["crs_authority"], info["raster"]["width"], info["raster"]["height"])

seg = geoai_rs.Segmenter(model="mobile-sam", cache_size=8)

# First call encodes the tile once (cache_misses=1)
r1 = seg.segment(
    url,
    boxes=[(-117.5995, 47.6518, -117.5988, 47.6520)],
    prompt_crs="EPSG:4326",
    dst_crs="EPSG:4326",
    output_path="building1.gpkg",
)

# Follow-up prompts inside the same tile reuse the cached embedding (cache_hits=1)
r2 = seg.segment(
    url,
    boxes=[(-117.5991, 47.6514, -117.5984, 47.6516)],
    prompt_crs="EPSG:4326",
    dst_crs="EPSG:4326",
)
print(r2["feature_count"], r2["cache_hits"])
```

## NumPy Array Interop

Pass any `(H, W, 3)` `uint8` NumPy RGB image directly into `Segmenter.segment_array`:

```python
import numpy as np
import geoai_rs

seg = geoai_rs.Segmenter(model="mobile-sam")
masks, scores = seg.segment_array(rgb_array, points=[(128.0, 128.0)])
# masks has shape (N, H, W) and dtype bool
```

## Tiled Automatic Mask Generation

```python
result = seg.auto_mask(
    "https://huggingface.co/datasets/giswqs/geospatial/resolve/main/uc_berkeley.tif",
    output_path="uc_berkeley_masks.gpkg",
    points_per_side=16,
)
print(result["feature_count"], result["tile_count"])
```

Note that `Segmenter.segment()` includes `"geojson"` in the returned dict by default (`include_geojson=None` defaults to `True`), whereas `Segmenter.auto_mask()` omits inline `"geojson"` when `output_path` is provided to avoid duplicating large multi-tile outputs in memory (pass `include_geojson=True` to include it). The top-level `"crs"` key in `segment()` and `auto_mask()` responses describes the returned vector / GeoJSON layer (matching `dst_crs` when reprojected), while `.tif` mask raster files always remain in the source raster CRS.

## Converting Results to GeoPandas

Convert any `segment()` / `auto_mask()` result dictionary containing `"geojson"` (or a raw GeoJSON `FeatureCollection`) into a `geopandas.GeoDataFrame` (install with `pip install "geoai-rs[geo]"`):

```python
gdf = geoai_rs.to_geodataframe(r2)
print(gdf.head())
```

## Multi-Model Workflows & Stateful Sessions

One-shot functions (`change_detect`, `semantic_segment`, `classify`, `search`) and stateful classes (`ChangeDetector`, `SemanticSegmenter`, `ZeroShotClassifier`, which keep weights resident in memory across calls and support NumPy arrays) share the same pure-Rust Candle pipelines and support optional `aoi` / `aoi_crs` windowing:

```python
# Stateful DINOv2 change detector (raster + NumPy array APIs)
cd = geoai_rs.ChangeDetector(model="dinov2-small")
chg = cd.change_detect(
    "before.tif",
    "after.tif",
    output_path="change_map.tif",
    polygons_path="changes.geojson",
    threshold=0.35,
    aoi=(-122.30, 37.85, -122.24, 37.90),
    aoi_crs="EPSG:4326",
)
patch_diff = cd.change_detect_arrays(before_rgb, after_rgb)

# Stateful SegFormer semantic segmenter (raster + NumPy array APIs)
sem_model = geoai_rs.SemanticSegmenter(repo="nvidia/segformer-b0-finetuned-ade-512-512")
sem = sem_model.semantic_segment("scene.tif", output_path="classes.tif")
class_ids, confidence, class_names = sem_model.segment_array(rgb_array)

# Stateful CLIP / SigLIP classifier & tiled visual search
zs = geoai_rs.ZeroShotClassifier(model="clip-vit-b-32")
cls = zs.classify("scene.tif", labels=["residential buildings", "dense forest", "open water"])
hits = zs.search("scene.tif", "solar panels", top_k=5, include_geojson=True)
print(hits["hits"], hits["raster_crs"], hits.__geo_interface__["type"])

# One-shot equivalents (load model for a single call)
chg_once = geoai_rs.change_detect("before.tif", "after.tif", "change_map.tif")
sem_once = geoai_rs.semantic_segment("scene.tif", "classes.tif")
cls_once = geoai_rs.classify("scene.tif", ["buildings", "forest", "water"])
hits_once = geoai_rs.search("scene.tif", "solar panels", top_k=5)
```

Vector-producing helpers (`segment`, `auto_mask`, and `search`) return a `GeoResult` dictionary subclass that implements Python's `__geo_interface__` protocol whenever inline `"geojson"` is present. For `search()`, `hits[*]["bounds"]` is always in `raster_crs` while `geojson` and `crs` reflect `dst_crs` when reprojected.
