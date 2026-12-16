use geo::{Area, Coord as GeoCoord, LineString, Polygon};
use geoai_core::{
    AutoMaskConfig, BandStretch, GeoTransform, ImageTile, Mask, PixelPrompt, Prompt,
    SegmentOptions, Segmenter, normalize_rgb_f32,
};
use serde::Deserialize;
use serde_json::{Value, json};
use terrio::crs::{SpatialRef, Transformer};
use terrio::ops::polygonize::{PolygonizeOptions, polygonize};
use terrio::raster::{DataType, Raster, RasterData};
use terrio::{
    Feature, FieldDef, FieldType, FieldValue, FloatReadOptions, Geometry, GeometryType, Layer,
    RasterDataset, VectorWriteOptions, Window,
};

/// JSON-deserializable prompt specification for [`Session::segment`] and [`Session::segment_cog_bytes`].
#[derive(Debug, Clone, Deserialize)]
pub struct PromptsInput {
    /// Foreground points as `[x, y]` pairs (map coordinates unless `prompt_space == "pixel"`).
    #[serde(default)]
    pub points: Vec<[f64; 2]>,
    /// Background exclusion points as `[x, y]` pairs.
    #[serde(default)]
    pub bg_points: Vec<[f64; 2]>,
    /// Bounding boxes as `[x0, y0, x1, y1]` arrays.
    #[serde(default)]
    pub boxes: Vec<[f64; 4]>,
    /// Coordinate space of input prompts: `"map"` (default) or `"pixel"`.
    #[serde(default = "default_prompt_space")]
    pub prompt_space: String,
    /// Optional CRS of map-space prompts (for example `"EPSG:4326"`). Defaults to the tile CRS.
    pub prompt_crs: Option<String>,
    /// Optional destination CRS for returned GeoJSON (for example `"EPSG:4326"`).
    pub dst_crs: Option<String>,
    /// Optional 1-based `[R, G, B]` band indices when decoding GeoTIFF bytes.
    pub bands: Option<[usize; 3]>,
    /// Keep only the highest-scoring mask (default `true`).
    #[serde(default = "default_true")]
    pub best_only: bool,
    /// Mask logit binarization threshold (default `0.0`).
    #[serde(default)]
    pub mask_threshold: f32,
}

/// JSON-deserializable configuration for [`Session::auto_mask`].
#[derive(Debug, Clone, Deserialize)]
pub struct AutoMaskInput {
    /// Points sampled along each tile edge (default `16`).
    #[serde(default = "default_points_per_side")]
    pub points_per_side: usize,
    /// Minimum predicted IoU threshold (default `0.86`).
    #[serde(default = "default_pred_iou")]
    pub pred_iou_thresh: f32,
    /// Minimum stability score threshold (default `0.90`).
    #[serde(default = "default_stability")]
    pub stability_score_thresh: f32,
    /// Box NMS threshold (default `0.7`).
    #[serde(default = "default_box_nms")]
    pub box_nms_thresh: f32,
    /// Minimum mask region area in pixels (default `100`).
    #[serde(default = "default_min_area_px")]
    pub min_mask_region_area: usize,
    /// Optional destination CRS for returned GeoJSON (for example `"EPSG:4326"`).
    pub dst_crs: Option<String>,
}

fn default_prompt_space() -> String {
    "map".into()
}

fn default_true() -> bool {
    true
}

fn default_points_per_side() -> usize {
    16
}

fn default_pred_iou() -> f32 {
    0.86
}

fn default_stability() -> f32 {
    0.90
}

fn default_box_nms() -> f32 {
    0.7
}

fn default_min_area_px() -> usize {
    100
}

pub(crate) struct DecodedCog {
    pub tile: ImageTile,
    pub valid: Vec<bool>,
    pub crs: SpatialRef,
    pub info: Value,
}

pub(crate) fn decode_cog_bytes_to_rgb(
    tif_bytes: Vec<u8>,
    bands: Option<[usize; 3]>,
    max_edge: usize,
) -> std::result::Result<DecodedCog, String> {
    let mut lazy = terrio::memory::open_raster_lazy_bytes(tif_bytes, "input.tif")
        .map_err(|e| format!("failed to decode GeoTIFF bytes: {e}"))?;
    let base_w = lazy.width();
    let base_h = lazy.height();
    let base_gt = GeoTransform(lazy.geo_transform());
    let band_count = lazy.band_count();
    if band_count == 0 {
        return Err("GeoTIFF has no bands".into());
    }

    // In 32-bit WebAssembly, select the finest valid overview at or below `max_edge` so
    // large COGs stay within WASM linear memory.
    let (overview, width, height, gt) = if base_w.max(base_h) > max_edge {
        let overviews = lazy.overviews();
        if let Some((idx, &(ow, oh))) = overviews
            .iter()
            .enumerate()
            .filter(|&(_, &(ow, oh))| ow > 0 && oh > 0 && ow.max(oh) <= max_edge)
            .max_by_key(|&(_, &(ow, oh))| ow.max(oh))
            .or_else(|| {
                overviews
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(ow, oh))| ow > 0 && oh > 0 && ow.max(oh) <= 2048)
                    .min_by_key(|&(_, &(ow, oh))| ow.max(oh))
            })
        {
            let sx = base_w as f64 / ow as f64;
            let sy = base_h as f64 / oh as f64;
            let c = base_gt.0;
            (
                Some(idx),
                ow,
                oh,
                GeoTransform([c[0], c[1] * sx, c[2] * sy, c[3], c[4] * sx, c[5] * sy]),
            )
        } else if base_w.max(base_h) <= 2048 {
            (None, base_w, base_h, base_gt)
        } else {
            return Err(format!(
                "GeoTIFF is {base_w}x{base_h} with no overview at or below 2048 px; add overviews (for example with gdaladdo) or use a smaller raster"
            ));
        }
    } else {
        (None, base_w, base_h, base_gt)
    };
    let chosen = match bands {
        Some(b) => b,
        None if band_count >= 3 => [1, 2, 3],
        None => [1, 1, 1],
    };
    for b in chosen {
        if b == 0 || b > band_count {
            return Err(format!(
                "band {b} is out of range (GeoTIFF has {band_count} band(s))"
            ));
        }
    }

    let mut unique_bands: Vec<usize> = Vec::with_capacity(3);
    let mut map_idx = [0usize; 3];
    for (slot, b) in chosen.into_iter().enumerate() {
        if let Some(pos) = unique_bands.iter().position(|&u| u == b) {
            map_idx[slot] = pos;
        } else {
            map_idx[slot] = unique_bands.len();
            unique_bands.push(b);
        }
    }

    let opts = FloatReadOptions {
        bands: unique_bands.clone(),
        overview,
        unscale: false,
    };
    let data = lazy
        .read_window_f32(Window::new(0, 0, width, height), &opts)
        .map_err(|e| format!("failed reading raster window: {e}"))?;
    let n = width
        .checked_mul(height)
        .ok_or_else(|| "raster dimensions overflow".to_string())?;
    let required_len = unique_bands
        .len()
        .checked_mul(n)
        .ok_or_else(|| "raster band buffer size overflow".to_string())?;
    if data.len() < required_len {
        return Err(format!(
            "truncated raster data: got {} floats, expected at least {required_len}",
            data.len()
        ));
    }
    let band_slice = |idx: usize| &data[idx * n..(idx + 1) * n];
    let stretch = if lazy.data_type() == DataType::U8 {
        BandStretch::PassThroughU8
    } else {
        BandStretch::default()
    };
    let (rgb, valid) = normalize_rgb_f32(
        [
            band_slice(map_idx[0]),
            band_slice(map_idx[1]),
            band_slice(map_idx[2]),
        ],
        width,
        height,
        stretch,
    )
    .map_err(|e| format!("RGB normalization failed: {e}"))?;

    let crs = lazy.crs();
    let tile =
        ImageTile::new(width, height, rgb, gt).map_err(|e| format!("invalid image tile: {e}"))?;
    let (min_x, min_y, max_x, max_y) = gt.bounds(width, height);
    let info = json!({
        "width": width,
        "height": height,
        "bands": band_count,
        "crs_label": crs.label(),
        "crs_authority": crs.authority_code(),
        "geotransform": gt.0,
        "bounds": [min_x, min_y, max_x, max_y],
    });
    Ok(DecodedCog {
        tile,
        valid,
        crs,
        info,
    })
}

struct ActiveTile<E> {
    embeddings: E,
    transform: GeoTransform,
    crs: SpatialRef,
    width: usize,
    height: usize,
    valid: Vec<bool>,
}

/// Runtime-generic interactive segmentation session holding one encoded tile in memory.
pub struct Session<S: Segmenter> {
    segmenter: S,
    active: Option<ActiveTile<S::Embeddings>>,
}

impl<S: Segmenter> Session<S> {
    /// Creates a new session wrapping `segmenter`.
    #[must_use]
    pub fn new(segmenter: S) -> Self {
        Self {
            segmenter,
            active: None,
        }
    }

    /// Returns `true` if a tile embedding is currently cached.
    #[must_use]
    pub fn has_tile(&self) -> bool {
        self.active.is_some()
    }

    /// Releases the currently cached tile embedding.
    pub fn clear_tile(&mut self) {
        self.active = None;
    }

    /// Encodes an RGB tile once and caches its image embeddings for fast interactive decoding.
    pub fn set_tile(
        &mut self,
        rgb_bytes: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: [f64; 6],
        crs_input: Option<&str>,
    ) -> std::result::Result<(), String> {
        if geotransform.iter().any(|v| !v.is_finite()) {
            return Err("geotransform coefficients must be finite".into());
        }
        let gt = GeoTransform(geotransform);
        if !(gt.pixel_area().is_finite() && gt.pixel_area() > 0.0) {
            return Err("geotransform must be non-degenerate".into());
        }
        let crs = match crs_input {
            Some(raw) if !raw.trim().is_empty() => {
                SpatialRef::parse(raw).map_err(|e| format!("invalid CRS `{raw}`: {e}"))?
            }
            _ => SpatialRef::default(),
        };
        let tile = ImageTile::new(width, height, rgb_bytes, gt)
            .map_err(|e| format!("invalid image tile: {e}"))?;
        let embeddings = self
            .segmenter
            .encode_tile(&tile)
            .map_err(|e| format!("image encoding failed: {e}"))?;
        let valid = vec![true; width * height];
        self.active = Some(ActiveTile {
            embeddings,
            transform: gt,
            crs,
            width,
            height,
            valid,
        });
        Ok(())
    }

    /// Decodes an in-memory GeoTIFF/COG via `terrio::memory::open_raster_lazy_bytes`, encodes
    /// it once, caches its embeddings, and returns raster summary metadata.
    pub fn set_cog_bytes(
        &mut self,
        tif_bytes: Vec<u8>,
        bands: Option<[usize; 3]>,
    ) -> std::result::Result<Value, String> {
        let decoded = decode_cog_bytes_to_rgb(tif_bytes, bands, 2048)?;
        let width = decoded.tile.width();
        let height = decoded.tile.height();
        let gt = *decoded.tile.transform();
        let embeddings = self
            .segmenter
            .encode_tile(&decoded.tile)
            .map_err(|e| format!("image encoding failed: {e}"))?;
        self.active = Some(ActiveTile {
            embeddings,
            transform: gt,
            crs: decoded.crs,
            width,
            height,
            valid: decoded.valid,
        });
        Ok(decoded.info)
    }

    /// Runs prompt decoding on the currently cached tile and returns a GeoJSON FeatureCollection string.
    pub fn segment(&mut self, input: PromptsInput) -> std::result::Result<String, String> {
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| "no tile is loaded; call set_tile or set_cog_bytes first".to_string())?;

        let pixel_prompts = build_pixel_prompts(&input, &active.transform, &active.crs)?;
        if pixel_prompts.is_empty() {
            return Err("provide at least one point, bg_point, or box prompt".into());
        }
        let (w, h) = (active.width as f64, active.height as f64);
        for p in &pixel_prompts {
            let outside = match *p {
                PixelPrompt::Point { col, row, .. } => {
                    !col.is_finite()
                        || !row.is_finite()
                        || col < 0.0
                        || row < 0.0
                        || col >= w
                        || row >= h
                }
                PixelPrompt::Box {
                    col_min,
                    row_min,
                    col_max,
                    row_max,
                } => {
                    !col_min.is_finite()
                        || !row_min.is_finite()
                        || !col_max.is_finite()
                        || !row_max.is_finite()
                        || col_max <= 0.0
                        || row_max <= 0.0
                        || col_min >= w
                        || row_min >= h
                }
            };
            if outside {
                return Err("prompt falls outside the tile bounds".into());
            }
        }

        let opts = SegmentOptions {
            multimask_output: true,
            mask_threshold: input.mask_threshold,
            ..SegmentOptions::default()
        };

        let point_prompts: Vec<PixelPrompt> = pixel_prompts
            .iter()
            .copied()
            .filter(|p| matches!(p, PixelPrompt::Point { .. }))
            .collect();
        let box_prompts: Vec<PixelPrompt> = pixel_prompts
            .iter()
            .copied()
            .filter(|p| matches!(p, PixelPrompt::Box { .. }))
            .collect();

        let masks = if box_prompts.len() > 1 {
            let mut combined = Vec::with_capacity(box_prompts.len());
            for b in box_prompts {
                let mut group = point_prompts.clone();
                group.push(b);
                let mut decoded = self
                    .segmenter
                    .decode(&active.embeddings, &group, &opts)
                    .map_err(|e| format!("decoding failed: {e}"))?;
                for m in &mut decoded {
                    m.apply_valid_mask(&active.valid)
                        .map_err(|e| format!("failed to apply valid mask: {e}"))?;
                }
                if input.best_only && decoded.len() > 1 {
                    decoded.truncate(1);
                }
                combined.extend(decoded);
            }
            combined
        } else {
            let mut decoded = self
                .segmenter
                .decode(&active.embeddings, &pixel_prompts, &opts)
                .map_err(|e| format!("decoding failed: {e}"))?;
            for m in &mut decoded {
                m.apply_valid_mask(&active.valid)
                    .map_err(|e| format!("failed to apply valid mask: {e}"))?;
            }
            if input.best_only && decoded.len() > 1 {
                decoded.truncate(1);
            }
            decoded
        };

        let dst_crs = match input.dst_crs.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(SpatialRef::parse(raw).map_err(|e| format!("invalid dst_crs `{raw}`: {e}"))?)
            }
            _ => None,
        };
        masks_to_geojson(&masks, &active.transform, &active.crs, dst_crs.as_ref())
    }

    /// Convenience one-shot helper: loads GeoTIFF bytes, encodes the tile, and decodes `input`.
    pub fn segment_cog_bytes(
        &mut self,
        tif_bytes: Vec<u8>,
        input: PromptsInput,
    ) -> std::result::Result<String, String> {
        let bands = input.bands;
        self.set_cog_bytes(tif_bytes, bands)?;
        self.segment(input)
    }

    /// Runs automatic mask generation over the currently loaded tile and returns GeoJSON.
    pub fn auto_mask(&mut self, input: AutoMaskInput) -> std::result::Result<String, String> {
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| "no tile is loaded; call set_tile or set_cog_bytes first".to_string())?;

        let cfg = AutoMaskConfig {
            points_per_side: input.points_per_side,
            pred_iou_thresh: input.pred_iou_thresh,
            stability_score_thresh: input.stability_score_thresh,
            box_nms_thresh: input.box_nms_thresh,
            min_mask_region_area: input.min_mask_region_area,
            ..AutoMaskConfig::default()
        };

        // Decode grid points directly against cached embeddings without allocating a dummy RGB buffer.
        let grid = geoai_core::build_point_grid(active.width, active.height, cfg.points_per_side)
            .map_err(|e| format!("auto-mask failed: {e}"))?;
        let decode_opts = SegmentOptions {
            multimask_output: true,
            mask_threshold: cfg.mask_threshold,
            stability_score_offset: cfg.stability_score_offset,
        };
        let mut candidates = Vec::new();
        for prompt in grid {
            if let PixelPrompt::Point { col, row, .. } = prompt {
                let c = (col.floor() as usize).min(active.width - 1);
                let r = (row.floor() as usize).min(active.height - 1);
                if !active.valid[r * active.width + c] {
                    continue;
                }
            }
            let decoded = self
                .segmenter
                .decode(&active.embeddings, &[prompt], &decode_opts)
                .map_err(|e| format!("auto-mask failed: {e}"))?;
            for mut mask in decoded {
                if !mask.score().is_finite() || mask.score() < cfg.pred_iou_thresh {
                    continue;
                }
                if let Some(stab) = mask.stability_score()
                    && (!stab.is_finite() || stab < cfg.stability_score_thresh)
                {
                    continue;
                }
                mask.apply_valid_mask(&active.valid)
                    .map_err(|e| format!("auto-mask failed: {e}"))?;
                if mask.area() < cfg.min_mask_region_area {
                    continue;
                }
                candidates.push(mask);
            }
        }
        let masks = geoai_core::nms_masks(candidates, cfg.box_nms_thresh);

        let dst_crs = match input.dst_crs.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(SpatialRef::parse(raw).map_err(|e| format!("invalid dst_crs `{raw}`: {e}"))?)
            }
            _ => None,
        };
        masks_to_geojson(&masks, &active.transform, &active.crs, dst_crs.as_ref())
    }
}

fn build_pixel_prompts(
    input: &PromptsInput,
    tile_gt: &GeoTransform,
    tile_crs: &SpatialRef,
) -> std::result::Result<Vec<PixelPrompt>, String> {
    let space = input.prompt_space.to_ascii_lowercase();
    if space != "map" && space != "pixel" {
        return Err(format!(
            "prompt_space must be \"map\" or \"pixel\", got `{}`",
            input.prompt_space
        ));
    }
    if space == "pixel" {
        if input.prompt_crs.is_some() {
            return Err("prompt_crs cannot be used when prompt_space is \"pixel\"".into());
        }
        let mut out = Vec::new();
        for &[col, row] in &input.points {
            out.push(PixelPrompt::Point {
                col,
                row,
                foreground: true,
            });
        }
        for &[col, row] in &input.bg_points {
            out.push(PixelPrompt::Point {
                col,
                row,
                foreground: false,
            });
        }
        for &[x0, y0, x1, y1] in &input.boxes {
            out.push(PixelPrompt::Box {
                col_min: x0.min(x1),
                row_min: y0.min(y1),
                col_max: x0.max(x1),
                row_max: y0.max(y1),
            });
        }
        return Ok(out);
    }

    let mut prompts = Vec::new();
    for &[x, y] in &input.points {
        prompts.push(Prompt::Point {
            x,
            y,
            foreground: true,
        });
    }
    for &[x, y] in &input.bg_points {
        prompts.push(Prompt::Point {
            x,
            y,
            foreground: false,
        });
    }
    for &[x0, y0, x1, y1] in &input.boxes {
        prompts.push(Prompt::Box { x0, y0, x1, y1 });
    }

    if let Some(raw_crs) = input.prompt_crs.as_deref()
        && !raw_crs.trim().is_empty()
    {
        let src_crs = SpatialRef::parse(raw_crs)
            .map_err(|e| format!("invalid prompt_crs `{raw_crs}`: {e}"))?;
        if !src_crs.same_as(tile_crs) {
            if tile_crs.is_unknown() {
                return Err(
                    "cannot reproject prompts from prompt_crs onto a tile with unknown CRS".into(),
                );
            }
            let tr = Transformer::new(&src_crs, tile_crs)
                .map_err(|e| format!("CRS transform failed: {e}"))?;
            prompts = prompts
                .into_iter()
                .map(|p| match p {
                    Prompt::Point { x, y, foreground } => {
                        let (tx, ty) = tr
                            .transform(x, y)
                            .map_err(|e| format!("point reprojection failed: {e}"))?;
                        Ok(Prompt::Point {
                            x: tx,
                            y: ty,
                            foreground,
                        })
                    }
                    Prompt::Box { x0, y0, x1, y1 } => {
                        let (bx0, by0, bx1, by1) = tr
                            .transform_bounds((x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)))
                            .map_err(|e| format!("box reprojection failed: {e}"))?;
                        Ok(Prompt::Box {
                            x0: bx0,
                            y0: by0,
                            x1: bx1,
                            y1: by1,
                        })
                    }
                })
                .collect::<std::result::Result<Vec<_>, String>>()?;
        }
    }

    prompts
        .iter()
        .map(|p| {
            p.to_pixel(tile_gt)
                .map_err(|e| format!("prompt transform error: {e}"))
        })
        .collect()
}

pub(crate) fn masks_to_geojson(
    masks: &[Mask],
    transform: &GeoTransform,
    crs: &SpatialRef,
    dst_crs: Option<&SpatialRef>,
) -> std::result::Result<String, String> {
    let mut layer = Layer::new("masks").with_geom_type(GeometryType::Polygon);
    if !crs.is_unknown() {
        crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("mask_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("score", FieldType::Float).not_null());
    layer.add_field(FieldDef::new("stability_score", FieldType::Float));
    layer.add_field(FieldDef::new("area_px", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("area_map", FieldType::Float).not_null());

    let pixel_area = transform.pixel_area();
    if !(pixel_area.is_finite() && pixel_area > 0.0) {
        return Err("invalid degenerate geotransform with zero pixel area".into());
    }
    let mut mask_id = 0u64;

    for mask in masks {
        let Some(bbox) = mask.bbox() else {
            continue;
        };
        // Crop each mask to its tight bounding box before polygonizing so auto-mask with
        // many masks avoids O(masks * tile_area) allocation churn in 32-bit WASM.
        let cropped = Mask::new(bbox.width(), bbox.height(), mask.crop(bbox), mask.score())
            .map_err(|e| format!("failed to crop mask: {e}"))?;
        let cropped_gt = transform.sub_transform(bbox.col_min, bbox.row_min);
        let ds = mask_to_raster_dataset(&cropped, &cropped_gt, crs);
        let poly_layer = polygonize(
            &ds,
            &PolygonizeOptions {
                band: 0,
                field_name: "DN".into(),
                layer_name: "masks".into(),
                connectedness8: false,
                ignore_nodata: false,
                mask: None,
            },
        )
        .map_err(|e| format!("polygonization failed: {e}"))?;

        for feat in poly_layer.features {
            let Some(geom) = feat.geometry else {
                continue;
            };
            for poly in terrio_geom_to_geo_polygons(&geom) {
                let area_map = poly.unsigned_area();
                if area_map <= 0.0 {
                    continue;
                }
                let area_px = (area_map / pixel_area).round().max(1.0) as i64;
                mask_id += 1;
                let mut f = Feature::new();
                f.fid = mask_id;
                f.geometry = Some(geo_polygon_to_terrio(&poly));
                f.attributes = vec![
                    FieldValue::Integer(mask_id as i64),
                    FieldValue::Float(f64::from(mask.score())),
                    match mask.stability_score() {
                        Some(stab) => FieldValue::Float(f64::from(stab)),
                        None => FieldValue::Null,
                    },
                    FieldValue::Integer(area_px),
                    FieldValue::Float(area_map),
                ];
                layer.push(f);
            }
        }
    }

    if let Some(target_crs) = dst_crs
        && !target_crs.is_unknown()
    {
        if crs.is_unknown() {
            return Err("cannot reproject masks to dst_crs because the tile CRS is unknown".into());
        }
        if !target_crs.same_as(crs) {
            layer = terrio::vector::reproject_layer(&layer, target_crs)
                .map_err(|e| format!("failed to reproject output layer: {e}"))?;
        }
    }

    let bytes = terrio::memory::write_vector_bytes(
        std::slice::from_ref(&layer),
        "masks.geojson",
        &VectorWriteOptions::default(),
    )
    .map_err(|e| format!("failed to serialize GeoJSON: {e}"))?;
    String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 in GeoJSON: {e}"))
}

pub(crate) fn mask_to_raster_dataset(
    mask: &Mask,
    transform: &GeoTransform,
    crs: &SpatialRef,
) -> RasterDataset {
    let cols = mask.width();
    let rows = mask.height();
    let buf: Vec<u8> = mask.data().iter().map(|&v| u8::from(v)).collect();
    let (min_x, min_y, _, _) = transform.bounds(cols, rows);
    let cell_x = transform.0[1].hypot(transform.0[4]).max(f64::EPSILON);
    let cell_y = transform.0[2].hypot(transform.0[5]).max(f64::EPSILON);
    let raster = Raster {
        cols,
        rows,
        bands: 1,
        x_min: min_x,
        y_min: min_y,
        cell_size_x: cell_x,
        cell_size_y: cell_y,
        nodata: 0.0,
        data_type: DataType::U8,
        crs: crs.to_crs_info(),
        metadata: Vec::new(),
        data: RasterData::U8(buf),
    };
    let mut ds = RasterDataset::new(raster, true);
    ds.set_geo_transform(transform.0);
    ds
}

pub(crate) fn terrio_geom_to_geo_polygons(geom: &Geometry) -> Vec<Polygon<f64>> {
    let close_coords = |mut coords: Vec<GeoCoord<f64>>| {
        if let (Some(&first), Some(&last)) = (coords.first(), coords.last())
            && first != last
        {
            coords.push(first);
        }
        LineString::new(coords)
    };
    match geom {
        Geometry::Polygon {
            exterior,
            interiors,
        } => {
            let ext = close_coords(
                exterior
                    .0
                    .iter()
                    .map(|c| GeoCoord { x: c.x, y: c.y })
                    .collect(),
            );
            let ints: Vec<LineString<f64>> = interiors
                .iter()
                .map(|r| close_coords(r.0.iter().map(|c| GeoCoord { x: c.x, y: c.y }).collect()))
                .collect();
            vec![Polygon::new(ext, ints)]
        }
        Geometry::MultiPolygon(parts) => parts
            .iter()
            .map(|(ext, ints)| {
                let ext_ls =
                    close_coords(ext.0.iter().map(|c| GeoCoord { x: c.x, y: c.y }).collect());
                let int_ls = ints
                    .iter()
                    .map(|r| {
                        close_coords(r.0.iter().map(|c| GeoCoord { x: c.x, y: c.y }).collect())
                    })
                    .collect();
                Polygon::new(ext_ls, int_ls)
            })
            .collect(),
        _ => Vec::new(),
    }
}

pub(crate) fn geo_polygon_to_terrio(poly: &Polygon<f64>) -> Geometry {
    let to_ring = |ls: &LineString<f64>| {
        let coords =
            ls.0.iter()
                .map(|c| match Geometry::point(c.x, c.y) {
                    Geometry::Point(pt) => pt,
                    _ => unreachable!(),
                })
                .collect();
        terrio::vector::open_ring(coords)
    };
    let exterior = to_ring(poly.exterior());
    let interiors = poly.interiors().iter().map(to_ring).collect();
    Geometry::Polygon {
        exterior,
        interiors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use terrio::RasterWriteOptions;

    struct MockSeg {
        encodes: usize,
    }

    impl Segmenter for MockSeg {
        type Embeddings = (usize, usize);

        fn encode_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<Self::Embeddings> {
            self.encodes += 1;
            Ok((tile.width(), tile.height()))
        }

        fn decode(
            &mut self,
            &(w, h): &Self::Embeddings,
            prompts: &[PixelPrompt],
            _options: &SegmentOptions,
        ) -> geoai_core::Result<Vec<Mask>> {
            let mut data = vec![false; w * h];
            for p in prompts {
                if let PixelPrompt::Point {
                    col,
                    row,
                    foreground: true,
                } = *p
                {
                    let c0 = (col as isize - 3).max(0) as usize;
                    let r0 = (row as isize - 3).max(0) as usize;
                    let c1 = (col as usize + 3).min(w);
                    let r1 = (row as usize + 3).min(h);
                    for r in r0..r1 {
                        for c in c0..c1 {
                            data[r * w + c] = true;
                        }
                    }
                }
            }
            Ok(vec![
                Mask::new(w, h, data, 0.96)?.with_stability_score(0.99),
            ])
        }
    }

    #[test]
    fn session_reuses_tile_embedding_and_decodes_cog_bytes() {
        let width = 32;
        let height = 32;
        let data = vec![128u8; 3 * width * height];
        let crs = SpatialRef::from_epsg(32610).unwrap();
        let raster = Raster {
            cols: width,
            rows: height,
            bands: 3,
            x_min: 500_000.0,
            y_min: 4_200_000.0,
            cell_size_x: 1.0,
            cell_size_y: 1.0,
            nodata: f64::NAN,
            data_type: DataType::U8,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U8(data),
        };
        let mut ds = RasterDataset::new(raster, false);
        ds.set_geo_transform([500_000.0, 1.0, 0.0, 4_200_032.0, 0.0, -1.0]);
        let tif_bytes =
            terrio::memory::write_raster_bytes(&ds, "in.tif", &RasterWriteOptions::default())
                .unwrap();

        let mut session = Session::new(MockSeg { encodes: 0 });
        let info = session.set_cog_bytes(tif_bytes, None).unwrap();
        assert_eq!(info["width"], 32);
        assert!(session.has_tile());

        let geojson_str = session
            .segment(PromptsInput {
                points: vec![[500_016.0, 4_200_016.0]],
                bg_points: vec![],
                boxes: vec![],
                prompt_space: "map".into(),
                prompt_crs: None,
                dst_crs: Some("EPSG:4326".into()),
                bands: None,
                best_only: true,
                mask_threshold: 0.0,
            })
            .unwrap();
        let fc: Value = serde_json::from_str(&geojson_str).unwrap();
        assert_eq!(fc["type"], "FeatureCollection");
        assert_eq!(fc["features"].as_array().unwrap().len(), 1);

        // Second decode reuses the cached embedding without re-encoding.
        let _ = session
            .segment(PromptsInput {
                points: vec![[16.0, 16.0]],
                bg_points: vec![],
                boxes: vec![],
                prompt_space: "pixel".into(),
                prompt_crs: None,
                dst_crs: None,
                bands: None,
                best_only: true,
                mask_threshold: 0.0,
            })
            .unwrap();
        assert_eq!(session.segmenter.encodes, 1);

        // Auto-mask also reuses the cached tile embedding.
        let auto_str = session
            .auto_mask(AutoMaskInput {
                points_per_side: 2,
                pred_iou_thresh: 0.5,
                stability_score_thresh: 0.5,
                box_nms_thresh: 0.7,
                min_mask_region_area: 1,
                dst_crs: None,
            })
            .unwrap();
        let auto_fc: Value = serde_json::from_str(&auto_str).unwrap();
        assert_eq!(auto_fc["type"], "FeatureCollection");
        assert_eq!(session.segmenter.encodes, 1);

        // NaN prompt coordinates must be rejected.
        assert!(
            session
                .segment(PromptsInput {
                    points: vec![[f64::NAN, 16.0]],
                    bg_points: vec![],
                    boxes: vec![],
                    prompt_space: "pixel".into(),
                    prompt_crs: None,
                    dst_crs: None,
                    bands: None,
                    best_only: true,
                    mask_threshold: 0.0,
                })
                .is_err()
        );

        // Degenerate geotransform must be rejected before encoding.
        assert!(
            session
                .set_tile(
                    vec![0u8; 4 * 4 * 3],
                    4,
                    4,
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    None
                )
                .is_err()
        );
    }
}
