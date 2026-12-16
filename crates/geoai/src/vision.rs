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

use crate::pipeline::{grid_tile_count, resolve_aoi_bounds, resolve_aoi_window};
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
    /// Optional map-space area of interest `(min_x, min_y, max_x, max_y)` restricting processing.
    pub aoi: Option<(f64, f64, f64, f64)>,
    /// Optional CRS of `aoi` (defaults to the raster CRS when `None`).
    pub aoi_crs: Option<SpatialRef>,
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
            aoi: None,
            aoi_crs: None,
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
    let out_win = resolve_aoi_window(
        &before,
        &before_crs,
        req.aoi,
        req.aoi_crs.as_ref(),
        req.read.overview,
    )?
    .unwrap_or(PixelWindow {
        col_off: 0,
        row_off: 0,
        width: bw,
        height: bh,
    });
    let out_w = out_win.width;
    let out_h = out_win.height;
    let out_gt = b_gt.sub_transform(out_win.col_off, out_win.row_off);
    let total_px = out_w
        .checked_mul(out_h)
        .ok_or_else(|| GeoAiError::InvalidInput("raster dimensions overflow".into()))?;
    if total_px > MAX_VISION_RASTER_PIXELS {
        return Err(GeoAiError::InvalidInput(format!(
            "change map {out_w}x{out_h} exceeds maximum pixel limit ({MAX_VISION_RASTER_PIXELS}); pass --overview or --aoi"
        )));
    }

    // Derive one shared stretch so identical radiometry maps to identical RGB across both dates.
    let shared_stretch = before.resolve_global_stretch(&req.read)?;
    let shared_cfg = RasterReadConfig {
        stretch: Some(shared_stretch),
        ..req.read.clone()
    };

    let grid = TileGrid::for_window(out_win, req.tile_grid)?;
    let planned_tiles = grid_tile_count(&grid);
    if planned_tiles > MAX_VISION_TILES {
        return Err(GeoAiError::InvalidInput(format!(
            "tile grid has {planned_tiles} tiles (limit {MAX_VISION_TILES}); increase --tile-size, reduce --overlap, or restrict with --aoi"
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
                    let dst = (win.row_off - out_win.row_off + row) * out_w
                        + (win.col_off - out_win.col_off + col);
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
        let mask = Mask::new(out_w, out_h, bin, max_change)?;
        let polys =
            extract_mask_polygons(&mask, &out_gt, &crs, Some(&valid_mask), 0, &req.vectorize)?;
        let (built, _) = build_layer_and_masks(polys, &crs, &req.vectorize)?;
        Some(built)
    } else {
        drop(count_buf);
        None
    };

    Ok(ChangeDetectOutput {
        width: out_w,
        height: out_h,
        change_map,
        transform: out_gt,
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
    /// Optional map-space area of interest `(min_x, min_y, max_x, max_y)` restricting processing.
    pub aoi: Option<(f64, f64, f64, f64)>,
    /// Optional CRS of `aoi` (defaults to the raster CRS when `None`).
    pub aoi_crs: Option<SpatialRef>,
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
    ///
    /// Defaults `background_class` to `None` (matching CLI and MCP) so multi-class models such as
    /// ADE20K do not silently drop class `0`; set `background_class = Some(0)` explicitly when
    /// class `0` represents background.
    pub fn new(raster_path: impl Into<String>) -> Self {
        Self {
            raster_path: raster_path.into(),
            read: RasterReadConfig::default(),
            tile_grid: TileGridConfig {
                tile_size: 512,
                overlap: 64,
            },
            aoi: None,
            aoi_crs: None,
            background_class: None,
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
    let crs = raster.crs();
    let (level_w, level_h, level_gt) = raster.level_geometry(req.read.overview)?;
    let out_win = resolve_aoi_window(
        &raster,
        &crs,
        req.aoi,
        req.aoi_crs.as_ref(),
        req.read.overview,
    )?
    .unwrap_or(PixelWindow {
        col_off: 0,
        row_off: 0,
        width: level_w,
        height: level_h,
    });
    let w = out_win.width;
    let h = out_win.height;
    let gt = level_gt.sub_transform(out_win.col_off, out_win.row_off);
    let total_px = w
        .checked_mul(h)
        .ok_or_else(|| GeoAiError::InvalidInput("raster dimensions overflow".into()))?;
    if total_px > MAX_VISION_RASTER_PIXELS {
        return Err(GeoAiError::InvalidInput(format!(
            "semantic raster {w}x{h} exceeds maximum pixel limit ({MAX_VISION_RASTER_PIXELS}); pass --overview or --aoi"
        )));
    }

    let stretch = raster.resolve_global_stretch(&req.read)?;
    let read_cfg = RasterReadConfig {
        stretch: Some(stretch),
        ..req.read.clone()
    };

    let grid = TileGrid::for_window(out_win, req.tile_grid)?;
    let planned_tiles = grid_tile_count(&grid);
    if planned_tiles > MAX_VISION_TILES {
        return Err(GeoAiError::InvalidInput(format!(
            "tile grid has {planned_tiles} tiles (limit {MAX_VISION_TILES}); increase --tile-size, reduce --overlap, or restrict with --aoi"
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
                    let dst = (win.row_off - out_win.row_off + row) * w
                        + (win.col_off - out_win.col_off + col);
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

/// Request for zero-shot classification of a raster (or centered crop / overview / AOI).
#[derive(Debug, Clone)]
pub struct ClassifyRequest {
    /// Input raster path or URL.
    pub raster_path: String,
    /// Candidate text labels to score against the image.
    pub labels: Vec<String>,
    /// Raster read configuration.
    pub read: RasterReadConfig,
    /// Optional map-space area of interest `(min_x, min_y, max_x, max_y)` restricting classification.
    pub aoi: Option<(f64, f64, f64, f64)>,
    /// Optional CRS of `aoi` (defaults to the raster CRS when `None`).
    pub aoi_crs: Option<SpatialRef>,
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
            aoi: None,
            aoi_crs: None,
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
    let crs = raster.crs();

    let mut cfg = req.read.clone();
    let base_win = if let Some(aoi_bounds) = req.aoi {
        // Reproject the AOI into the raster CRS once before inspecting overviews.
        let raster_bounds = resolve_aoi_bounds(&crs, aoi_bounds, req.aoi_crs.as_ref())?;
        // When an explicit AOI is given and no overview is pinned, only step down to an
        // overview if the AOI itself exceeds `max_size` at full resolution.
        if cfg.overview.is_none() {
            let full_win = raster.window_for_bounds(raster_bounds, None)?;
            if full_win.width.max(full_win.height) > req.max_size && !info.overviews.is_empty() {
                let mut best_fit: Option<(usize, usize)> = None;
                let mut smallest: Option<(usize, usize)> = None;
                for (idx, &(ow, oh)) in info.overviews.iter().enumerate() {
                    if ow == 0 || oh == 0 {
                        continue;
                    }
                    let ov_win = raster.window_for_bounds(raster_bounds, Some(idx))?;
                    let edge = ov_win.width.max(ov_win.height);
                    if edge <= req.max_size && best_fit.is_none_or(|(_, prev)| edge > prev) {
                        best_fit = Some((idx, edge));
                    }
                    if smallest.is_none_or(|(_, prev)| edge < prev) {
                        smallest = Some((idx, edge));
                    }
                }
                if let Some((idx, _)) = best_fit.or(smallest) {
                    cfg.overview = Some(idx);
                }
            }
        }
        raster.window_for_bounds(raster_bounds, cfg.overview)?
    } else {
        // Auto-select the finest overview <= max_size when the caller did not pin one.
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
        PixelWindow {
            col_off: 0,
            row_off: 0,
            width: w,
            height: h,
        }
    };

    let win_w = base_win.width.min(req.max_size);
    let win_h = base_win.height.min(req.max_size);
    let col_off = base_win.col_off + (base_win.width - win_w) / 2;
    let row_off = base_win.row_off + (base_win.height - win_h) / 2;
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

/// Request for tiled zero-shot visual search over a local GeoTIFF or remote COG.
#[derive(Debug, Clone)]
pub struct SearchRequest {
    /// Input raster path or URL.
    pub raster_path: String,
    /// Natural-language visual query scored against each tile (for example `"solar panels"`).
    pub query: String,
    /// Raster read configuration.
    pub read: RasterReadConfig,
    /// Tile grid configuration (default `512` px with `0` px overlap).
    pub tile_grid: TileGridConfig,
    /// Optional map-space area of interest `(min_x, min_y, max_x, max_y)` limiting the search.
    pub aoi: Option<(f64, f64, f64, f64)>,
    /// Optional CRS of `aoi` (defaults to the raster CRS when `None`).
    pub aoi_crs: Option<SpatialRef>,
    /// Maximum number of top-scoring tile hits to return (default `10`).
    pub top_k: usize,
    /// Optional minimum raw model logit/similarity score to retain a hit.
    pub min_score: Option<f32>,
    /// Number of tiles scored per [`ZeroShotClassifier::rank_tiles`] batch (default `16`).
    pub batch_size: usize,
    /// Optional destination CRS for exported tile footprint polygons.
    pub dst_crs: Option<SpatialRef>,
    /// Layer name for exported footprint polygons (default `"search_hits"`).
    pub layer_name: String,
}

impl SearchRequest {
    /// Creates a tiled visual search request with sensible defaults (`512` px tiles, `top_k = 10`).
    pub fn new(raster_path: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            raster_path: raster_path.into(),
            query: query.into(),
            read: RasterReadConfig::default(),
            tile_grid: TileGridConfig {
                tile_size: 512,
                overlap: 0,
            },
            aoi: None,
            aoi_crs: None,
            top_k: 10,
            min_score: None,
            batch_size: 16,
            dst_crs: None,
            layer_name: "search_hits".into(),
        }
    }
}

/// A single ranked tile match returned by [`search_raster`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SearchHit {
    /// 1-based rank (`1` is the strongest match).
    pub rank: usize,
    /// Zero-based index of the tile in the planned grid.
    pub tile_idx: usize,
    /// Raw model logit / similarity score for `query`.
    pub score: f32,
    /// Pixel window `(col_off, row_off, width, height)` at the read overview level.
    pub window: (usize, usize, usize, usize),
    /// Tile footprint bounds `(min_x, min_y, max_x, max_y)` in the raster CRS.
    pub bounds: (f64, f64, f64, f64),
}

/// Output from [`search_raster`].
#[derive(Debug)]
pub struct SearchOutput {
    /// Natural-language query that was scored.
    pub query: String,
    /// Top-K ranked tile hits (highest score first).
    pub hits: Vec<SearchHit>,
    /// Number of non-NoData tiles scored.
    pub tile_count: usize,
    /// Source CRS of the raster.
    pub crs: SpatialRef,
    /// Georeferenced polygon layer of ranked tile footprints (`rank`, `tile_idx`, `score`, `query`).
    pub layer: Layer,
    /// Input raster metadata.
    pub raster_info: RasterInfo,
}

impl SearchOutput {
    /// Writes ranked tile footprints to any vector format supported by `terrio`.
    pub fn write_vector(&self, path: &str) -> Result<()> {
        terrio::write_vector(
            std::slice::from_ref(&self.layer),
            path,
            &VectorWriteOptions::default(),
        )?;
        Ok(())
    }

    /// Serializes ranked tile footprints to a GeoJSON `FeatureCollection` string.
    pub fn to_geojson_string(&self) -> Result<String> {
        let bytes = terrio::memory::write_vector_bytes(
            std::slice::from_ref(&self.layer),
            "search_hits.geojson",
            &VectorWriteOptions::default(),
        )?;
        String::from_utf8(bytes)
            .map_err(|e| GeoAiError::InvalidInput(format!("invalid UTF-8 in GeoJSON output: {e}")))
    }
}

/// Scores every non-NoData tile in a raster (or optional AOI) against a natural-language
/// `query` using batched [`ZeroShotClassifier::rank_tiles`] inference and returns the top-K
/// matching tiles together with a georeferenced footprint [`Layer`].
pub fn search_raster<C: ZeroShotClassifier>(
    classifier: &mut C,
    req: &SearchRequest,
) -> Result<SearchOutput> {
    if req.query.trim().is_empty() {
        return Err(GeoAiError::InvalidInput(
            "search_raster requires a non-empty query".into(),
        ));
    }
    if req.top_k == 0 {
        return Err(GeoAiError::InvalidInput(
            "search_raster top_k must be non-zero".into(),
        ));
    }
    if req.batch_size == 0 {
        return Err(GeoAiError::InvalidInput(
            "search_raster batch_size must be non-zero".into(),
        ));
    }
    if let Some(min_s) = req.min_score
        && !min_s.is_finite()
    {
        return Err(GeoAiError::InvalidInput(format!(
            "search_raster min_score must be finite, got {min_s}"
        )));
    }

    let mut raster = GeoRaster::open(&req.raster_path)?;
    let info = raster.info();
    let crs = raster.crs();
    if let Some(ref target_crs) = req.dst_crs
        && !target_crs.is_unknown()
        && crs.is_unknown()
    {
        return Err(GeoAiError::InvalidInput(
            "cannot reproject output to dst_crs because the source raster CRS is unknown".into(),
        ));
    }
    let (level_w, level_h, _level_gt) = raster.level_geometry(req.read.overview)?;
    let out_win = resolve_aoi_window(
        &raster,
        &crs,
        req.aoi,
        req.aoi_crs.as_ref(),
        req.read.overview,
    )?
    .unwrap_or(PixelWindow {
        col_off: 0,
        row_off: 0,
        width: level_w,
        height: level_h,
    });

    let grid = TileGrid::for_window(out_win, req.tile_grid)?;
    let planned_tiles = grid_tile_count(&grid);
    if planned_tiles > MAX_VISION_TILES {
        return Err(GeoAiError::InvalidInput(format!(
            "tile grid has {planned_tiles} tiles (limit {MAX_VISION_TILES}); increase --tile-size, reduce --overlap, or restrict with --aoi"
        )));
    }
    let windows = grid.windows();

    let mut read_cfg = req.read.clone();
    if planned_tiles > 1 {
        read_cfg.stretch = Some(raster.resolve_global_stretch(&req.read)?);
    }

    struct ScoredTile {
        tile_idx: usize,
        score: f32,
        win: PixelWindow,
        transform: GeoTransform,
    }

    let mut batch_tiles = Vec::with_capacity(req.batch_size.min(windows.len()));
    let mut batch_meta: Vec<(usize, PixelWindow, GeoTransform)> =
        Vec::with_capacity(req.batch_size.min(windows.len()));
    let mut scored: Vec<ScoredTile> = Vec::new();
    let mut processed_tiles = 0usize;

    let flush_batch = |classifier: &mut C,
                       batch_tiles: &mut Vec<geoai_core::ImageTile>,
                       batch_meta: &mut Vec<(usize, PixelWindow, GeoTransform)>,
                       scored: &mut Vec<ScoredTile>|
     -> Result<()> {
        if batch_tiles.is_empty() {
            return Ok(());
        }
        let refs: Vec<&geoai_core::ImageTile> = batch_tiles.iter().collect();
        let ranked = classifier.rank_tiles(&refs, &req.query)?;
        for (local_idx, score) in ranked {
            if !score.is_finite() {
                continue;
            }
            if let Some(min_s) = req.min_score
                && score < min_s
            {
                continue;
            }
            if let Some(&(tile_idx, win, transform)) = batch_meta.get(local_idx) {
                scored.push(ScoredTile {
                    tile_idx,
                    score,
                    win,
                    transform,
                });
            }
        }
        batch_tiles.clear();
        batch_meta.clear();
        Ok(())
    };

    for_each_prefetched_tile(
        &mut raster,
        &windows,
        &read_cfg,
        |tile_idx, win, tile, valid| {
            if !valid.iter().any(|&v| v) {
                return Ok(());
            }
            processed_tiles += 1;
            let tf = *tile.transform();
            batch_tiles.push(tile);
            batch_meta.push((tile_idx, win, tf));
            if batch_tiles.len() >= req.batch_size {
                flush_batch(classifier, &mut batch_tiles, &mut batch_meta, &mut scored)?;
            }
            Ok(())
        },
    )?;
    flush_batch(classifier, &mut batch_tiles, &mut batch_meta, &mut scored)?;

    scored.sort_by(|a, b| {
        match (a.score.is_nan(), b.score.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b.score.total_cmp(&a.score),
        }
        .then_with(|| a.tile_idx.cmp(&b.tile_idx))
    });
    scored.truncate(req.top_k);

    let mut layer = Layer::new(&req.layer_name).with_geom_type(GeometryType::Polygon);
    if !crs.is_unknown() {
        crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("rank", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("tile_idx", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("score", FieldType::Float).not_null());
    layer.add_field(FieldDef::new("query", FieldType::Text).not_null());

    let mut hits = Vec::with_capacity(scored.len());
    for (i, item) in scored.into_iter().enumerate() {
        let rank = i + 1;
        let bounds = item.transform.bounds(item.win.width, item.win.height);
        let w = item.win.width as f64;
        let h = item.win.height as f64;
        let p00 = item.transform.pixel_to_map(0.0, 0.0);
        let p10 = item.transform.pixel_to_map(w, 0.0);
        let p11 = item.transform.pixel_to_map(w, h);
        let p01 = item.transform.pixel_to_map(0.0, h);
        let poly = geo::Polygon::new(
            geo::LineString::from(vec![p00, p10, p11, p01, p00]),
            Vec::new(),
        );
        let mut feat = Feature::new();
        feat.fid = rank as u64;
        feat.geometry = Some(geo_polygon_to_terrio(&poly));
        feat.attributes = vec![
            FieldValue::Integer(rank as i64),
            FieldValue::Integer(item.tile_idx as i64),
            FieldValue::Float(f64::from(item.score)),
            FieldValue::Text(req.query.clone()),
        ];
        layer.push(feat);

        hits.push(SearchHit {
            rank,
            tile_idx: item.tile_idx,
            score: item.score,
            window: (
                item.win.col_off,
                item.win.row_off,
                item.win.width,
                item.win.height,
            ),
            bounds,
        });
    }

    if let Some(ref target_crs) = req.dst_crs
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

    Ok(SearchOutput {
        query: req.query.clone(),
        hits,
        tile_count: processed_tiles,
        crs,
        layer,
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
        assert_eq!(sreq.background_class, None);
        sreq.tile_grid = TileGridConfig {
            tile_size: 16,
            overlap: 0,
        };
        let sem_all = semantic_segment_raster(&mut MockSemantic, &sreq).unwrap();
        assert_eq!(sem_all.class_histogram.get(&1), Some(&64));
        // Default background_class is None, so both class 0 and class 1 polygons are emitted.
        assert_eq!(sem_all.layer.features.len(), 2);

        sreq.background_class = Some(0);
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
    fn windowed_aoi_and_tiled_visual_search_work_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let before = dir.path().join("before.tif");
        let after = dir.path().join("after.tif");

        // 16x16 raster in EPSG:3857: x in [500_000, 500_016], y in [4_200_000, 4_200_016].
        // Top-left 8x8 is dark (r=10), bottom-right 8x8 (cols 8..16, rows 8..16 =>
        // x in [500_008, 500_016], y in [4_200_000, 4_200_008]) is bright (r=245).
        write_rgb_tif(&before, 16, 16, |_, _| [10, 10, 10]);
        write_rgb_tif(&after, 16, 16, |c, r| {
            if c >= 8 && r >= 8 {
                [245, 245, 245]
            } else {
                [10, 10, 10]
            }
        });

        let br_aoi = (500_008.0, 4_200_000.0, 500_016.0, 4_200_008.0);

        // 1. Change detection restricted to the 8x8 changed quadrant.
        let mut cd_req =
            ChangeDetectRequest::new(before.to_str().unwrap(), after.to_str().unwrap());
        cd_req.aoi = Some(br_aoi);
        cd_req.tile_grid = TileGridConfig {
            tile_size: 8,
            overlap: 0,
        };
        let cd = change_detect_rasters(&mut MockEmbedder, &cd_req).unwrap();
        assert_eq!((cd.width, cd.height), (8, 8));
        assert_eq!(cd.tile_count, 1);
        assert!(cd.mean_change > 0.7);

        // 2. Semantic segmentation restricted to the 8x8 changed quadrant.
        let mut sem_req = SemanticSegmentRequest::new(after.to_str().unwrap());
        sem_req.aoi = Some(br_aoi);
        sem_req.tile_grid = TileGridConfig {
            tile_size: 8,
            overlap: 0,
        };
        let sem = semantic_segment_raster(&mut MockSemantic, &sem_req).unwrap();
        assert_eq!((sem.width, sem.height), (8, 8));
        assert_eq!(sem.class_histogram.get(&1), Some(&64));
        assert_eq!(sem.class_histogram.get(&0), None);

        // 3. Classify restricted to the bright quadrant -> "urban" (first label) wins.
        let mut cls_req = ClassifyRequest::new(
            after.to_str().unwrap(),
            vec!["urban".into(), "forest".into()],
        );
        cls_req.aoi = Some(br_aoi);
        let cls = classify_raster(&mut MockClassifier, &cls_req).unwrap();
        assert_eq!(cls.scores[0].label, "urban");

        // 4. Tiled visual search across all four 8x8 quadrants finds the bright tile as rank 1.
        let mut search_req = SearchRequest::new(after.to_str().unwrap(), "solar panels");
        search_req.tile_grid = TileGridConfig {
            tile_size: 8,
            overlap: 0,
        };
        search_req.top_k = 2;
        search_req.batch_size = 2;
        search_req.dst_crs = Some(SpatialRef::from_epsg(4326).unwrap());
        let found = search_raster(&mut MockClassifier, &search_req).unwrap();
        assert_eq!(found.tile_count, 4);
        assert_eq!(found.hits.len(), 2);
        assert_eq!(found.hits[0].rank, 1);
        assert_eq!(found.hits[0].window, (8, 8, 8, 8));
        assert!(found.hits[0].score > found.hits[1].score);
        assert_eq!(found.layer.features.len(), 2);
        assert_eq!(found.layer.crs_epsg(), Some(4326));
        let geojson = found.to_geojson_string().unwrap();
        assert!(geojson.contains("\"solar panels\""));

        // 5. min_score filters out dark tiles.
        search_req.min_score = Some(5.0);
        let filtered = search_raster(&mut MockClassifier, &search_req).unwrap();
        assert_eq!(filtered.hits.len(), 1);
        assert_eq!(filtered.hits[0].window, (8, 8, 8, 8));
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

    #[test]
    fn classify_raster_aoi_reprojection_and_overview_selection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("with_overviews.tif");
        let (w, h) = (64usize, 64usize);
        let mut r = Vec::with_capacity(w * h);
        let mut g = Vec::with_capacity(w * h);
        let mut b = Vec::with_capacity(w * h);
        for row in 0..h {
            for col in 0..w {
                if col >= 32 && row >= 32 {
                    r.push(245);
                    g.push(10);
                    b.push(10);
                } else {
                    r.push(10);
                    g.push(10);
                    b.push(10);
                }
            }
        }
        let mut data = r;
        data.extend(g);
        data.extend(b);
        let epsg3857 = SpatialRef::from_epsg(3857).unwrap();
        let epsg4326 = SpatialRef::from_epsg(4326).unwrap();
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
            crs: epsg3857.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U8(data),
        };
        let mut ds = RasterDataset::new(raster, true);
        ds.set_geo_transform(gt);
        terrio::write_raster_dataset(
            &ds,
            path.to_str().unwrap(),
            &RasterWriteOptions {
                overviews: vec![2, 4],
                ..RasterWriteOptions::default()
            },
        )
        .unwrap();

        struct RecordingClassifier {
            seen_dims: Vec<(usize, usize)>,
        }
        impl ZeroShotClassifier for RecordingClassifier {
            fn classify_tile(
                &mut self,
                tile: &ImageTile,
                labels: &[&str],
            ) -> geoai_core::Result<Vec<ClassificationScore>> {
                self.seen_dims.push((tile.width(), tile.height()));
                MockClassifier.classify_tile(tile, labels)
            }
        }

        // Convert bottom-right 32x32 quadrant from EPSG:3857 into EPSG:4326 to exercise `aoi_crs`.
        let br_3857 = (500_032.0, 4_200_000.0, 500_064.0, 4_200_032.0);
        let br_4326 = resolve_aoi_bounds(&epsg4326, br_3857, Some(&epsg3857)).unwrap();

        let mut clf = RecordingClassifier {
            seen_dims: Vec::new(),
        };

        // 1. max_size = 40 fits the full-resolution ~32x32 AOI (with minor CRS round-trip margin)
        // without stepping down to an overview.
        let mut req_full = ClassifyRequest::new(
            path.to_str().unwrap(),
            vec!["urban".into(), "forest".into()],
        );
        req_full.aoi = Some(br_4326);
        req_full.aoi_crs = Some(epsg4326.clone());
        req_full.max_size = 40;
        let out_full = classify_raster(&mut clf, &req_full).unwrap();
        assert!(!out_full.raster_info.overviews.is_empty());
        assert_eq!(out_full.scores[0].label, "urban");
        assert!(
            (32..=34).contains(&clf.seen_dims[0].0) && (32..=34).contains(&clf.seen_dims[0].1),
            "expected full-res ~32x32 AOI, got {:?}",
            clf.seen_dims[0]
        );

        // 2. max_size = 20 (< full-res 32px AOI) forces automatic overview selection (overview 0
        // is 32x32 => AOI is ~16x16).
        let mut req_ov = ClassifyRequest::new(
            path.to_str().unwrap(),
            vec!["urban".into(), "forest".into()],
        );
        req_ov.aoi = Some(br_4326);
        req_ov.aoi_crs = Some(epsg4326);
        req_ov.max_size = 20;
        let out_ov = classify_raster(&mut clf, &req_ov).unwrap();
        assert_eq!(out_ov.scores[0].label, "urban");
        assert!(
            (15..=18).contains(&clf.seen_dims[1].0) && (15..=18).contains(&clf.seen_dims[1].1),
            "expected overview-0 ~16x16 AOI, got {:?}",
            clf.seen_dims[1]
        );
    }
}
