use std::collections::HashMap;

use geo::{Area, Simplify};
use geoai_core::{
    ClassificationScore, GeoTransform, ImageEmbedder, Mask, PixelWindow, SemanticSegmenter,
    TileGrid, TileGridConfig, ZeroShotClassifier,
};
use terrio::crs::SpatialRef;
use terrio::ops::polygonize::{PolygonizeOptions, polygonize};
use terrio::ops::sieve::{SieveMask, SieveOptions, sieve};
use terrio::raster::{DataType, Raster, RasterData};
use terrio::{
    Feature, FieldDef, FieldType, FieldValue, GeometryType, Layer, RasterDataset,
    RasterWriteOptions, VectorWriteOptions,
};

use crate::pipeline::grid_tile_count;
use crate::raster::{for_each_prefetched_tile, for_each_prefetched_tile_pair};
use crate::vectorize::{
    VectorizeOptions, build_layer_and_masks, extract_mask_polygons, geo_polygon_to_terrio,
    terrio_geom_to_geo_polygons,
};
use crate::{GeoAiError, GeoRaster, RasterInfo, RasterReadConfig, Result};

/// Safety limit on full-raster dense outputs (`256M` pixels).
const MAX_VISION_RASTER_PIXELS: usize = 256 * 1024 * 1024;
/// Safety limit on tile windows processed in a single tiled vision call.
const MAX_VISION_TILES: usize = 4096;

/// Request for dense patch-embedding change detection between two co-registered rasters.
#[derive(Debug, Clone)]
pub struct ChangeDetectRequest {
    /// Path or URL to the earlier ("before") raster.
    pub before_path: String,
    /// Path or URL to the later ("after") raster.
    pub after_path: String,
    /// Raster band selection, stretch, and overview configuration.
    pub read: RasterReadConfig,
    /// Tile grid configuration (default `518` px with `64` px overlap for DINOv2).
    pub tile_grid: TileGridConfig,
    /// Optional cosine-distance threshold (`0.0..=1.0`) used to vectorize change polygons.
    pub threshold: Option<f32>,
    /// Vectorization options when `threshold` is set.
    pub vectorize: VectorizeOptions,
}

impl ChangeDetectRequest {
    /// Creates a change-detection request with sensible defaults for DINOv2.
    pub fn new(before_path: impl Into<String>, after_path: impl Into<String>) -> Self {
        Self {
            before_path: before_path.into(),
            after_path: after_path.into(),
            read: RasterReadConfig::default(),
            tile_grid: TileGridConfig {
                tile_size: 518,
                overlap: 64,
            },
            threshold: None,
            vectorize: VectorizeOptions {
                layer_name: "changes".into(),
                ..VectorizeOptions::default()
            },
        }
    }
}

/// Output from [`change_detect_rasters`].
#[derive(Debug)]
pub struct ChangeDetectOutput {
    /// Width of the output change map in pixels.
    pub width: usize,
    /// Height of the output change map in pixels.
    pub height: usize,
    /// Row-major `f32` cosine-distance change intensity (`0.0` identical, `1.0` orthogonal,
    /// `-1.0` NoData).
    pub change_map: Vec<f32>,
    /// Geotransform of the change map.
    pub transform: GeoTransform,
    /// CRS of the change map.
    pub crs: SpatialRef,
    /// Number of tiles processed.
    pub tile_count: usize,
    /// Mean change intensity across valid pixels.
    pub mean_change: f32,
    /// Maximum change intensity across valid pixels.
    pub max_change: f32,
    /// Mean global cosine similarity across tiles.
    pub global_similarity: f32,
    /// Optional thresholded vector polygons (present when `threshold` was set).
    pub layer: Option<Layer>,
    /// Metadata of the "before" raster.
    pub raster_info: RasterInfo,
}

impl ChangeDetectOutput {
    /// Builds a 1-band `Float32` [`RasterDataset`] containing cosine-distance change scores.
    pub fn to_raster_dataset(&self) -> RasterDataset {
        let (min_x, min_y, _, _) = self.transform.bounds(self.width, self.height);
        let cell_x = self.transform.0[1]
            .hypot(self.transform.0[4])
            .max(f64::EPSILON);
        let cell_y = self.transform.0[2]
            .hypot(self.transform.0[5])
            .max(f64::EPSILON);
        let raster = Raster {
            cols: self.width,
            rows: self.height,
            bands: 1,
            x_min: min_x,
            y_min: min_y,
            cell_size_x: cell_x,
            cell_size_y: cell_y,
            nodata: -1.0,
            data_type: DataType::F32,
            crs: self.crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::F32(self.change_map.clone()),
        };
        let mut ds = RasterDataset::new(raster, true);
        ds.set_geo_transform(self.transform.0);
        ds
    }

    /// Writes the continuous `Float32` change-intensity raster to a GeoTIFF.
    pub fn write_change_raster(&self, path: &str) -> Result<()> {
        let ds = self.to_raster_dataset();
        terrio::write_raster_dataset(&ds, path, &RasterWriteOptions::default())?;
        Ok(())
    }

    /// Writes thresholded change polygons to any `terrio` vector format.
    pub fn write_polygons(&self, path: &str) -> Result<()> {
        let layer = self.layer.as_ref().ok_or_else(|| {
            GeoAiError::InvalidInput("no change polygons available; set threshold first".into())
        })?;
        terrio::write_vector(
            std::slice::from_ref(layer),
            path,
            &VectorWriteOptions::default(),
        )?;
        Ok(())
    }
}

/// Runs tiled dense patch-embedding change detection on two co-registered rasters.
///
/// Both rasters must share the same pixel dimensions at the requested overview level.
/// Returns a continuous `Float32` cosine-distance map (`1 - cos_sim`) and optional
/// thresholded change polygons.
pub fn change_detect_rasters<E: ImageEmbedder>(
    embedder: &mut E,
    req: &ChangeDetectRequest,
) -> Result<ChangeDetectOutput> {
    let mut before = GeoRaster::open(&req.before_path)?;
    let mut after = GeoRaster::open(&req.after_path)?;

    if let Some(thresh) = req.threshold
        && !(thresh.is_finite() && (0.0..=1.0).contains(&thresh))
    {
        return Err(GeoAiError::InvalidInput(format!(
            "change threshold must be finite and within 0.0..=1.0, got {thresh}"
        )));
    }

    let (bw, bh, b_gt) = before.level_geometry(req.read.overview)?;
    let (aw, ah, a_gt) = after.level_geometry(req.read.overview)?;
    if bw != aw || bh != ah {
        return Err(GeoAiError::InvalidInput(format!(
            "before ({bw}x{bh}) and after ({aw}x{ah}) rasters must have identical dimensions"
        )));
    }
    let px_x = b_gt.0[1].hypot(b_gt.0[4]).max(f64::EPSILON);
    let px_y = b_gt.0[2].hypot(b_gt.0[5]).max(f64::EPSILON);
    let max_dim = bw.max(bh).max(1) as f64;
    let origin_tol_x = 1e-3 * px_x;
    let origin_tol_y = 1e-3 * px_y;
    let coeff_tol_x = 1e-3 * px_x / max_dim;
    let coeff_tol_y = 1e-3 * px_y / max_dim;
    let gt_mismatch = (b_gt.0[0] - a_gt.0[0]).abs() > origin_tol_x
        || (b_gt.0[3] - a_gt.0[3]).abs() > origin_tol_y
        || (b_gt.0[1] - a_gt.0[1]).abs() > coeff_tol_x
        || (b_gt.0[2] - a_gt.0[2]).abs() > coeff_tol_y
        || (b_gt.0[4] - a_gt.0[4]).abs() > coeff_tol_x
        || (b_gt.0[5] - a_gt.0[5]).abs() > coeff_tol_y;
    if gt_mismatch {
        return Err(GeoAiError::InvalidInput(
            "before and after rasters must share the same pixel grid (geotransforms differ)".into(),
        ));
    }
    let before_crs = before.crs();
    let after_crs = after.crs();
    if !before_crs.is_unknown() && !after_crs.is_unknown() && !before_crs.same_as(&after_crs) {
        return Err(GeoAiError::InvalidInput(format!(
            "before ({}) and after ({}) rasters have different CRSs",
            before_crs.label(),
            after_crs.label()
        )));
    }
    let total_px = bw
        .checked_mul(bh)
        .ok_or_else(|| GeoAiError::InvalidInput("raster dimensions overflow".into()))?;
    if total_px > MAX_VISION_RASTER_PIXELS {
        return Err(GeoAiError::InvalidInput(format!(
            "change map {bw}x{bh} exceeds maximum pixel limit ({MAX_VISION_RASTER_PIXELS}); pass --overview"
        )));
    }

    // Derive one shared stretch so identical radiometry maps to identical RGB across both dates.
    let shared_stretch = before.resolve_global_stretch(&req.read)?;
    let shared_cfg = RasterReadConfig {
        stretch: Some(shared_stretch),
        ..req.read.clone()
    };

    let grid = TileGrid::new(bw, bh, req.tile_grid)?;
    let planned_tiles = grid_tile_count(&grid);
    if planned_tiles > MAX_VISION_TILES {
        return Err(GeoAiError::InvalidInput(format!(
            "tile grid has {planned_tiles} tiles (limit {MAX_VISION_TILES}); increase --tile-size or reduce --overlap"
        )));
    }
    let mut sum_buf = vec![0.0f32; total_px];
    let mut count_buf = vec![0u32; total_px];
    let mut sim_sum = 0.0f64;
    let mut processed_tiles = 0usize;

    let windows = grid.windows();
    for_each_prefetched_tile_pair(
        &mut before,
        &mut after,
        &windows,
        &shared_cfg,
        |_tile_idx, win, b_tile, b_valid, a_tile, a_valid| {
            if !b_valid.iter().zip(a_valid.iter()).any(|(&a, &b)| a && b) {
                return Ok(());
            }
            let b_emb = embedder.embed_tile(&b_tile)?;
            let a_emb = embedder.embed_tile(&a_tile)?;
            sim_sum += f64::from(b_emb.cosine_similarity(&a_emb));
            processed_tiles += 1;

            let (gh, gw, patch_diff) = b_emb.patch_change_map(&a_emb).ok_or_else(|| {
                GeoAiError::InvalidInput(
                    "embedder did not return matching dense patch grids for change detection"
                        .into(),
                )
            })?;
            if gh == 0 || gw == 0 || patch_diff.len() != gh * gw {
                return Err(GeoAiError::InvalidInput(format!(
                    "invalid patch change map shape ({gh}x{gw}, len={})",
                    patch_diff.len()
                )));
            }

            for row in 0..win.height {
                let pr = ((row * gh) / win.height).min(gh - 1);
                for col in 0..win.width {
                    let local = row * win.width + col;
                    if !b_valid[local] || !a_valid[local] {
                        continue;
                    }
                    let pc = ((col * gw) / win.width).min(gw - 1);
                    let val = patch_diff[pr * gw + pc];
                    let dst = (win.row_off + row) * bw + (win.col_off + col);
                    sum_buf[dst] += val;
                    count_buf[dst] += 1;
                }
            }
            Ok(())
        },
    )?;

    // Convert `sum_buf` in place into `change_map` to avoid holding a third full-raster f32 buffer.
    let mut valid_count = 0usize;
    let mut valid_sum = 0.0f64;
    let mut max_change = 0.0f32;
    for i in 0..total_px {
        if count_buf[i] > 0 {
            let v = sum_buf[i] / count_buf[i] as f32;
            sum_buf[i] = v;
            valid_sum += f64::from(v);
            valid_count += 1;
            if v > max_change {
                max_change = v;
            }
        } else {
            sum_buf[i] = -1.0;
        }
    }
    let change_map = sum_buf;
    let mean_change = if valid_count > 0 {
        (valid_sum / valid_count as f64) as f32
    } else {
        0.0
    };
    let global_similarity = if processed_tiles > 0 {
        (sim_sum / processed_tiles as f64) as f32
    } else {
        0.0
    };

    let crs = before_crs;
    let layer = if let Some(thresh) = req.threshold {
        let valid_mask: Vec<bool> = count_buf.into_iter().map(|c| c > 0).collect();
        let bin: Vec<bool> = change_map
            .iter()
            .zip(valid_mask.iter())
            .map(|(&v, &ok)| ok && v >= thresh)
            .collect();
        let mask = Mask::new(bw, bh, bin, max_change)?;
        let polys =
            extract_mask_polygons(&mask, &b_gt, &crs, Some(&valid_mask), 0, &req.vectorize)?;
        let (built, _) = build_layer_and_masks(polys, &crs, &req.vectorize)?;
        Some(built)
    } else {
        drop(count_buf);
        None
    };

    Ok(ChangeDetectOutput {
        width: bw,
        height: bh,
        change_map,
        transform: b_gt,
        crs,
        tile_count: processed_tiles,
        mean_change,
        max_change,
        global_similarity,
        layer,
        raster_info: before.info(),
    })
}

/// Request for tiled semantic segmentation on a local or remote raster.
#[derive(Debug, Clone)]
pub struct SemanticSegmentRequest {
    /// Input raster path or URL.
    pub raster_path: String,
    /// Raster read configuration.
    pub read: RasterReadConfig,
    /// Tile grid configuration.
    pub tile_grid: TileGridConfig,
    /// Optional class ID treated as background and skipped during vectorization.
    pub background_class: Option<u16>,
    /// Optional human-readable class labels (`id -> name`) overriding model defaults.
    pub class_labels: HashMap<u16, String>,
    /// Whether to polygonize classes into `SemanticSegmentOutput::layer` (set `false` when only
    /// writing a `UInt16` class GeoTIFF).
    pub polygonize: bool,
    /// Vectorization options when exporting semantic polygons.
    pub vectorize: VectorizeOptions,
}

impl SemanticSegmentRequest {
    /// Creates a semantic segmentation request with `512` px tiles and `64` px overlap.
    pub fn new(raster_path: impl Into<String>) -> Self {
        Self {
            raster_path: raster_path.into(),
            read: RasterReadConfig::default(),
            tile_grid: TileGridConfig {
                tile_size: 512,
                overlap: 64,
            },
            background_class: Some(0),
            class_labels: HashMap::new(),
            polygonize: true,
            vectorize: VectorizeOptions {
                layer_name: "semantic".into(),
                ..VectorizeOptions::default()
            },
        }
    }
}

/// Output from [`semantic_segment_raster`].
#[derive(Debug)]
pub struct SemanticSegmentOutput {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Row-major `u16` class IDs (`u16::MAX` marks NoData).
    pub class_ids: Vec<u16>,
    /// Per-class pixel counts across valid pixels.
    pub class_histogram: HashMap<u16, usize>,
    /// Geotransform of the semantic raster.
    pub transform: GeoTransform,
    /// Source CRS.
    pub crs: SpatialRef,
    /// Number of tiles processed.
    pub tile_count: usize,
    /// Polygonized vector layer (one feature per connected class region).
    pub layer: Layer,
    /// Input raster metadata.
    pub raster_info: RasterInfo,
}

impl SemanticSegmentOutput {
    /// Builds a 1-band `UInt16` [`RasterDataset`] containing predicted class IDs.
    pub fn to_raster_dataset(&self) -> RasterDataset {
        let (min_x, min_y, _, _) = self.transform.bounds(self.width, self.height);
        let cell_x = self.transform.0[1]
            .hypot(self.transform.0[4])
            .max(f64::EPSILON);
        let cell_y = self.transform.0[2]
            .hypot(self.transform.0[5])
            .max(f64::EPSILON);
        let raster = Raster {
            cols: self.width,
            rows: self.height,
            bands: 1,
            x_min: min_x,
            y_min: min_y,
            cell_size_x: cell_x,
            cell_size_y: cell_y,
            nodata: f64::from(u16::MAX),
            data_type: DataType::U16,
            crs: self.crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U16(self.class_ids.clone()),
        };
        let mut ds = RasterDataset::new(raster, true);
        ds.set_geo_transform(self.transform.0);
        ds
    }

    /// Writes the `UInt16` class-ID GeoTIFF or vector polygons depending on file extension.
    pub fn write_output(&self, path: &str) -> Result<()> {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".tif") || lower.ends_with(".tiff") {
            let ds = self.to_raster_dataset();
            terrio::write_raster_dataset(&ds, path, &RasterWriteOptions::default())?;
        } else {
            terrio::write_vector(
                std::slice::from_ref(&self.layer),
                path,
                &VectorWriteOptions::default(),
            )?;
        }
        Ok(())
    }
}

/// Runs tiled semantic segmentation over a raster, stitching overlapping tiles by nearest
/// tile interior center and polygonizing each predicted class into a georeferenced layer.
pub fn semantic_segment_raster<S: SemanticSegmenter>(
    segmenter: &mut S,
    req: &SemanticSegmentRequest,
) -> Result<SemanticSegmentOutput> {
    let mut raster = GeoRaster::open(&req.raster_path)?;
    let (w, h, gt) = raster.level_geometry(req.read.overview)?;
    let total_px = w
        .checked_mul(h)
        .ok_or_else(|| GeoAiError::InvalidInput("raster dimensions overflow".into()))?;
    if total_px > MAX_VISION_RASTER_PIXELS {
        return Err(GeoAiError::InvalidInput(format!(
            "semantic raster {w}x{h} exceeds maximum pixel limit ({MAX_VISION_RASTER_PIXELS}); pass --overview"
        )));
    }

    let stretch = raster.resolve_global_stretch(&req.read)?;
    let read_cfg = RasterReadConfig {
        stretch: Some(stretch),
        ..req.read.clone()
    };

    let grid = TileGrid::new(w, h, req.tile_grid)?;
    let planned_tiles = grid_tile_count(&grid);
    if planned_tiles > MAX_VISION_TILES {
        return Err(GeoAiError::InvalidInput(format!(
            "tile grid has {planned_tiles} tiles (limit {MAX_VISION_TILES}); increase --tile-size or reduce --overlap"
        )));
    }
    let windows = grid.windows();
    let needs_blend = windows.len() > 1 && req.tile_grid.overlap > 0;
    let mut class_ids = vec![u16::MAX; total_px];
    let mut best_dist = if needs_blend {
        vec![f32::INFINITY; total_px]
    } else {
        Vec::new()
    };
    let mut model_class_names: Vec<String> = Vec::new();
    let mut processed_tiles = 0usize;

    for_each_prefetched_tile(
        &mut raster,
        &windows,
        &read_cfg,
        |_tile_idx, win, tile, valid| {
            if !valid.iter().any(|&v| v) {
                return Ok(());
            }
            let map = segmenter.segment_semantic(&tile)?;
            processed_tiles += 1;
            let expected_len = win.width * win.height;
            if map.width != win.width
                || map.height != win.height
                || map.class_ids.len() != expected_len
            {
                return Err(GeoAiError::InvalidInput(format!(
                    "segmenter returned {}x{} (len={}) for {}x{} tile",
                    map.width,
                    map.height,
                    map.class_ids.len(),
                    win.width,
                    win.height
                )));
            }
            if model_class_names.is_empty() && !map.class_names.is_empty() {
                model_class_names = map.class_names;
            }
            let cx = (win.width as f32 - 1.0) * 0.5;
            let cy = (win.height as f32 - 1.0) * 0.5;
            for row in 0..win.height {
                for col in 0..win.width {
                    let local = row * win.width + col;
                    if !valid[local] {
                        continue;
                    }
                    let cid = map.class_ids[local];
                    if cid == u16::MAX {
                        return Err(GeoAiError::InvalidInput(
                            "semantic class ID 65535 collides with the UInt16 NoData sentinel"
                                .into(),
                        ));
                    }
                    let dst = (win.row_off + row) * w + (win.col_off + col);
                    if needs_blend {
                        let dx = col as f32 - cx;
                        let dy = row as f32 - cy;
                        let dist = dx * dx + dy * dy;
                        if dist < best_dist[dst] {
                            best_dist[dst] = dist;
                            class_ids[dst] = cid;
                        }
                    } else {
                        class_ids[dst] = cid;
                    }
                }
            }
            Ok(())
        },
    )?;
    drop(best_dist);

    let mut class_histogram: HashMap<u16, usize> = HashMap::new();
    for &cid in &class_ids {
        if cid != u16::MAX {
            *class_histogram.entry(cid).or_default() += 1;
        }
    }

    let crs = raster.crs();
    let mut layer = Layer::new(&req.vectorize.layer_name).with_geom_type(GeometryType::Polygon);
    if !crs.is_unknown() {
        crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("class_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("label", FieldType::Text));
    layer.add_field(FieldDef::new("area_px", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("area_map", FieldType::Float).not_null());

    if req.polygonize && !class_histogram.is_empty() {
        // Run multi-class sieve and polygonize in a single pass over the UInt16 class raster
        // instead of repeating a full-raster pass for every predicted class.
        let (min_x, min_y, _, _) = gt.bounds(w, h);
        let cell_x = gt.0[1].hypot(gt.0[4]).max(f64::EPSILON);
        let cell_y = gt.0[2].hypot(gt.0[5]).max(f64::EPSILON);
        let raster_u16 = Raster {
            cols: w,
            rows: h,
            bands: 1,
            x_min: min_x,
            y_min: min_y,
            cell_size_x: cell_x,
            cell_size_y: cell_y,
            nodata: f64::from(u16::MAX),
            data_type: DataType::U16,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U16(class_ids.clone()),
        };
        let mut ds = RasterDataset::new(raster_u16, true);
        ds.set_geo_transform(gt.0);
        if req.vectorize.sieve_threshold > 1 {
            let sieve_opts = SieveOptions {
                band: 1,
                threshold: req.vectorize.sieve_threshold,
                eight_connected: req.vectorize.eight_connected,
                mask: SieveMask::Default,
            };
            ds = sieve(&ds, &sieve_opts)?;
            ds.set_geo_transform(gt.0);
        }
        let poly_opts = PolygonizeOptions {
            band: 0,
            field_name: "DN".into(),
            layer_name: req.vectorize.layer_name.clone(),
            connectedness8: req.vectorize.eight_connected,
            ignore_nodata: false,
            mask: None,
        };
        let raw_layer = polygonize(&ds, &poly_opts)?;
        let dn_idx = raw_layer.schema.field_index("DN").ok_or_else(|| {
            GeoAiError::InvalidInput("polygonize output is missing expected `DN` field".into())
        })?;
        let px_area = gt.pixel_area();
        let mut fid = 0u64;

        for feat in raw_layer.features {
            let dn = match feat.attributes.get(dn_idx) {
                Some(FieldValue::Integer(v)) => *v,
                Some(FieldValue::Float(v)) if v.is_finite() => v.round() as i64,
                other => {
                    return Err(GeoAiError::InvalidInput(format!(
                        "unexpected polygonize `DN` attribute value: {other:?}"
                    )));
                }
            };
            if dn < 0 || dn >= i64::from(u16::MAX) {
                continue;
            }
            let cid = dn as u16;
            if req.background_class == Some(cid) {
                continue;
            }
            let Some(geom) = feat.geometry else {
                continue;
            };
            let label = req
                .class_labels
                .get(&cid)
                .cloned()
                .or_else(|| model_class_names.get(usize::from(cid)).cloned())
                .unwrap_or_else(|| format!("class_{cid}"));

            for mut poly in terrio_geom_to_geo_polygons(&geom) {
                if let Some(tol) = req.vectorize.simplify_tolerance
                    && tol > 0.0
                {
                    poly = poly.simplify(tol);
                }
                let area_map = poly.unsigned_area();
                if area_map <= 0.0 {
                    continue;
                }
                if let Some(min_area) = req.vectorize.min_area_map
                    && area_map < min_area
                {
                    continue;
                }
                let area_px = if px_area > 0.0 {
                    (area_map / px_area).round().max(1.0) as i64
                } else {
                    1
                };
                fid += 1;
                let mut out_feat = Feature::new();
                out_feat.fid = fid;
                out_feat.geometry = Some(geo_polygon_to_terrio(&poly));
                out_feat.attributes = vec![
                    FieldValue::Integer(i64::from(cid)),
                    FieldValue::Text(label.clone()),
                    FieldValue::Integer(area_px),
                    FieldValue::Float(area_map),
                ];
                layer.push(out_feat);
            }
        }

        if let Some(ref target_crs) = req.vectorize.dst_crs
            && !target_crs.is_unknown()
        {
            if crs.is_unknown() {
                return Err(GeoAiError::InvalidInput(
                    "cannot reproject output to dst_crs because the source raster CRS is unknown"
                        .into(),
                ));
            }
            if !target_crs.same_as(&crs) {
                layer = terrio::vector::reproject_layer(&layer, target_crs)?;
            }
        }
    }

    Ok(SemanticSegmentOutput {
        width: w,
        height: h,
        class_ids,
        class_histogram,
        transform: gt,
        crs,
        tile_count: processed_tiles,
        layer,
        raster_info: raster.info(),
    })
}

/// Request for zero-shot classification of a raster (or centered crop / overview).
#[derive(Debug, Clone)]
pub struct ClassifyRequest {
    /// Input raster path or URL.
    pub raster_path: String,
    /// Candidate text labels to score against the image.
    pub labels: Vec<String>,
    /// Raster read configuration.
    pub read: RasterReadConfig,
    /// Maximum edge length (in pixels) read from the raster; larger rasters read a centered
    /// crop unless `read.overview` selects a coarser overview.
    pub max_size: usize,
}

impl ClassifyRequest {
    /// Creates a zero-shot classification request with a `1024` px default window cap.
    pub fn new(raster_path: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            raster_path: raster_path.into(),
            labels,
            read: RasterReadConfig::default(),
            max_size: 1024,
        }
    }
}

/// Output from [`classify_raster`].
#[derive(Debug, Clone)]
pub struct ClassifyOutput {
    /// Ranked classification scores (highest first).
    pub scores: Vec<ClassificationScore>,
    /// Metadata of the classified raster.
    pub raster_info: RasterInfo,
}

/// Classifies a georeferenced raster against candidate text labels using any
/// [`ZeroShotClassifier`] backend (such as `CandleClip` or `CandleSigLip`).
pub fn classify_raster<C: ZeroShotClassifier>(
    classifier: &mut C,
    req: &ClassifyRequest,
) -> Result<ClassifyOutput> {
    if req.labels.is_empty() {
        return Err(GeoAiError::InvalidInput(
            "classify_raster requires at least one candidate label".into(),
        ));
    }
    if req.max_size == 0 {
        return Err(GeoAiError::InvalidInput(
            "classify_raster max_size must be non-zero".into(),
        ));
    }
    let mut raster = GeoRaster::open(&req.raster_path)?;
    let info = raster.info();

    // Auto-select the finest overview <= max_size when the caller did not pin one.
    let mut cfg = req.read.clone();
    if cfg.overview.is_none()
        && info.width.max(info.height) > req.max_size
        && let Some((idx, _)) = info
            .overviews
            .iter()
            .enumerate()
            .filter(|&(_, &(ow, oh))| ow > 0 && oh > 0 && ow.max(oh) <= req.max_size)
            .max_by_key(|&(_, &(ow, oh))| ow.max(oh))
            .or_else(|| {
                info.overviews
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(ow, oh))| ow > 0 && oh > 0)
                    .min_by_key(|&(_, &(ow, oh))| ow.max(oh))
            })
    {
        cfg.overview = Some(idx);
    }

    let (w, h, _) = raster.level_geometry(cfg.overview)?;
    let win_w = w.min(req.max_size);
    let win_h = h.min(req.max_size);
    let col_off = (w - win_w) / 2;
    let row_off = (h - win_h) / 2;
    let (tile, valid) = raster.read_tile(
        PixelWindow {
            col_off,
            row_off,
            width: win_w,
            height: win_h,
        },
        &cfg,
    )?;
    if !valid.iter().any(|&v| v) {
        return Err(GeoAiError::InvalidInput(
            "selected raster window contains only NoData pixels".into(),
        ));
    }

    let label_refs: Vec<&str> = req.labels.iter().map(String::as_str).collect();
    let scores = classifier.classify_tile(&tile, &label_refs)?;
    Ok(ClassifyOutput {
        scores,
        raster_info: info,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::{ImageTile, PatchGrid, SemanticMap, TileEmbedding};

    struct MockEmbedder;

    impl ImageEmbedder for MockEmbedder {
        fn embed_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<TileEmbedding> {
            let mean = tile.rgb().iter().map(|&b| f32::from(b)).sum::<f32>()
                / tile.rgb().len().max(1) as f32;
            let gw = 4;
            let gh = 4;
            let mut vectors = Vec::with_capacity(gw * gh * 2);
            for pr in 0..gh {
                for pc in 0..gw {
                    let c = (pc * tile.width()) / gw;
                    let r = (pr * tile.height()) / gh;
                    let idx = (r * tile.width() + c) * 3;
                    let v = f32::from(tile.rgb()[idx]) / 255.0;
                    vectors.push(v);
                    vectors.push(1.0 - v);
                }
            }
            Ok(TileEmbedding {
                vector: vec![mean / 255.0, 1.0 - mean / 255.0],
                patch_grid: Some(PatchGrid::new(gh, gw, 2, vectors)?),
            })
        }
    }

    struct MockSemantic;

    impl SemanticSegmenter for MockSemantic {
        fn segment_semantic(&mut self, tile: &ImageTile) -> geoai_core::Result<SemanticMap> {
            let mut ids = Vec::with_capacity(tile.width() * tile.height());
            let mut confs = Vec::with_capacity(tile.width() * tile.height());
            for chunk in tile.rgb().as_chunks::<3>().0 {
                ids.push(if chunk[0] > 128 { 1 } else { 0 });
                confs.push(0.95);
            }
            SemanticMap::new(
                tile.width(),
                tile.height(),
                2,
                ids,
                confs,
                vec!["background".into(), "building".into()],
            )
        }
    }

    struct MockClassifier;

    impl ZeroShotClassifier for MockClassifier {
        fn classify_tile(
            &mut self,
            tile: &ImageTile,
            labels: &[&str],
        ) -> geoai_core::Result<Vec<ClassificationScore>> {
            let avg_r = tile
                .rgb()
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| f32::from(c[0]))
                .sum::<f32>()
                / (tile.width() * tile.height()).max(1) as f32;
            let mut out: Vec<ClassificationScore> = labels
                .iter()
                .enumerate()
                .map(|(i, &label)| {
                    let s = if i == 0 {
                        avg_r / 255.0
                    } else {
                        1.0 - avg_r / 255.0
                    };
                    ClassificationScore {
                        label: label.to_string(),
                        score: s,
                        logit: s * 10.0,
                    }
                })
                .collect();
            out.sort_by(|a, b| b.score.total_cmp(&a.score));
            Ok(out)
        }
    }

    fn write_rgb_tif(
        path: &std::path::Path,
        w: usize,
        h: usize,
        fill: impl Fn(usize, usize) -> [u8; 3],
    ) {
        let mut r = Vec::with_capacity(w * h);
        let mut g = Vec::with_capacity(w * h);
        let mut b = Vec::with_capacity(w * h);
        for row in 0..h {
            for col in 0..w {
                let px = fill(col, row);
                r.push(px[0]);
                g.push(px[1]);
                b.push(px[2]);
            }
        }
        let mut data = r;
        data.extend(g);
        data.extend(b);
        let crs = SpatialRef::from_epsg(3857).unwrap();
        let gt = [500_000.0, 1.0, 0.0, 4_200_000.0 + h as f64, 0.0, -1.0];
        let raster = Raster {
            cols: w,
            rows: h,
            bands: 3,
            x_min: 500_000.0,
            y_min: 4_200_000.0,
            cell_size_x: 1.0,
            cell_size_y: 1.0,
            nodata: -9999.0,
            data_type: DataType::U8,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U8(data),
        };
        let mut ds = RasterDataset::new(raster, true);
        ds.set_geo_transform(gt);
        terrio::write_raster_dataset(&ds, path.to_str().unwrap(), &RasterWriteOptions::default())
            .unwrap();
    }

    #[test]
    fn change_detect_semantic_and_classify_pipelines_work_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let before = dir.path().join("before.tif");
        let after = dir.path().join("after.tif");

        write_rgb_tif(&before, 16, 16, |_, _| [10, 10, 10]);
        write_rgb_tif(&after, 16, 16, |c, r| {
            if c >= 8 && r >= 8 {
                [245, 245, 245]
            } else {
                [10, 10, 10]
            }
        });

        let mut req = ChangeDetectRequest::new(before.to_str().unwrap(), after.to_str().unwrap());
        req.tile_grid = TileGridConfig {
            tile_size: 16,
            overlap: 0,
        };
        req.threshold = Some(0.5);
        let cd = change_detect_rasters(&mut MockEmbedder, &req).unwrap();
        assert!(cd.max_change > 0.7);
        assert!(!cd.layer.as_ref().unwrap().features.is_empty());
        let cd_tif = dir.path().join("change.tif");
        cd.write_change_raster(cd_tif.to_str().unwrap()).unwrap();
        assert!(cd_tif.exists());

        let mut sreq = SemanticSegmentRequest::new(after.to_str().unwrap());
        sreq.tile_grid = TileGridConfig {
            tile_size: 16,
            overlap: 0,
        };
        let sem = semantic_segment_raster(&mut MockSemantic, &sreq).unwrap();
        assert_eq!(sem.class_histogram.get(&1), Some(&64));
        assert_eq!(sem.layer.features.len(), 1);
        let sem_tif = dir.path().join("sem.tif");
        sem.write_output(sem_tif.to_str().unwrap()).unwrap();
        assert!(sem_tif.exists());

        let creq = ClassifyRequest::new(
            after.to_str().unwrap(),
            vec!["urban".into(), "forest".into()],
        );
        let cls = classify_raster(&mut MockClassifier, &creq).unwrap();
        assert_eq!(cls.scores.len(), 2);
        assert_eq!(cls.scores[0].label, "forest");
    }

    #[test]
    fn change_detect_rejects_shifted_geographic_4326_rasters() {
        let dir = tempfile::tempdir().unwrap();
        let a_path = dir.path().join("a_4326.tif");
        let b_path = dir.path().join("b_4326.tif");

        let write_geo = |path: &std::path::Path, origin_x: f64| {
            let gt = [origin_x, 1e-5, 0.0, 47.0, 0.0, -1e-5];
            let raster = Raster {
                cols: 8,
                rows: 8,
                bands: 3,
                x_min: origin_x,
                y_min: 47.0 - 8.0 * 1e-5,
                cell_size_x: 1e-5,
                cell_size_y: 1e-5,
                nodata: 0.0,
                data_type: DataType::U8,
                crs: SpatialRef::from_epsg(4326).unwrap().to_crs_info(),
                metadata: Vec::new(),
                data: RasterData::U8(vec![50u8; 8 * 8 * 3]),
            };
            let mut ds = RasterDataset::new(raster, true);
            ds.set_geo_transform(gt);
            terrio::write_raster_dataset(
                &ds,
                path.to_str().unwrap(),
                &RasterWriteOptions::default(),
            )
            .unwrap();
        };

        // Shift by 5 pixels (5e-5 degrees < 1e-4 old tolerance): must be rejected.
        write_geo(&a_path, -117.0);
        write_geo(&b_path, -117.0 + 5e-5);
        let req = ChangeDetectRequest::new(a_path.to_str().unwrap(), b_path.to_str().unwrap());
        assert!(change_detect_rasters(&mut MockEmbedder, &req).is_err());
    }
}
