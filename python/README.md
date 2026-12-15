# geoai-rs

Pure-Rust GeoAI inference for Python, built on [terrio](https://github.com/opengeos/terrio) and [huggingface/candle](https://github.com/huggingface/candle) with zero PyTorch or GDAL dependencies. Supports Segment Anything (`Segmenter`, `Segmenter.segment_array`, `segment`, `auto_mask`), DINOv2 (`change_detect`), SegFormer (`semantic_segment`), CLIP/SigLIP (`classify`), and GeoPandas conversion (`to_geodataframe`).

## Quick Example

```python
import geoai_rs

info = geoai_rs.inspect_raster(
    "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif"
)
print(info["raster"]["crs_authority"], info["raster"]["width"], info["raster"]["height"])

seg = geoai_rs.Segmenter(model="mobile-sam")
result = seg.segment(
    "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif",
    boxes=[(-117.5995, 47.6518, -117.5988, 47.6520)],
    prompt_crs="EPSG:4326",
    dst_crs="EPSG:4326",
    output_path="building.gpkg",
)
print(result["feature_count"], result["cache_hits"])
```

Documentation: <https://rust.opengeoai.org>
