# Command Line

The `geoai` binary exposes four subcommands: `info`, `models`, `segment`, and `auto-mask`.

## `geoai info`

Inspects a local or remote raster's dimensions, bands, data type, CRS, bounds, overviews, and estimated tile count without reading pixel data:

```bash
geoai info https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif
geoai info scene.tif --tile-size 1024 --overlap 128 --json
```

## `geoai models`

Lists supported SAM presets and downloads hosted safetensors weights into the local Hugging Face cache:

```bash
geoai models list
geoai models list --json
geoai models download mobile-sam
geoai models download sam-vit-b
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

### Key Options

- `--model`: `mobile-sam` (default), `sam-vit-b`, `sam-vit-l`, or `sam-vit-h`.
- `--weights`: Local `.safetensors` path (bypasses Hugging Face Hub).
- `--device`: `auto` (default), `cpu`, `cuda`, `cuda:N`, `metal`, `metal:N`.
- `--bands`: Three 1-based band indices such as `4,1,2` (defaults to `1,2,3`, or `1,1,1` for single-band rasters).
- `--stretch`: `auto` (pass-through for 8-bit rasters, 2-98% percentile stretch for 16-bit/float rasters), `u8`, `min-max`, or `percentile`.
- `-o, --output`: Output format is detected from the extension (`.gpkg`, `.geojson`, `.fgb`, `.parquet`, `.shp`, or `.tif` for an instance-ID mask raster).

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
