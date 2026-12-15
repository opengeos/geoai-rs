use std::sync::Arc;

use geoai_core::{
    AutoMaskConfig, GeoTransform, Mask, PixelPrompt, PixelWindow, Prompt, SegmentOptions,
    Segmenter, TileGrid, TileGridConfig, auto_mask_tile_with_valid,
};
use terrio::crs::{SpatialRef, Transformer};
use terrio::{Layer, VectorWriteOptions};

use crate::cache::{CachedTile, StretchCacheKey, TileCacheKey, TileEmbeddingCache};
use crate::prompts::reproject_prompts;
use crate::raster::for_each_prefetched_tile;
use crate::vectorize::{
    CroppedMask, VectorizeOptions, build_layer_and_masks, deduplicate_polygons,
    extract_mask_polygons, write_masks_raster,
};
use crate::{GeoAiError, GeoRaster, RasterInfo, RasterReadConfig, Result};

/// Request for prompted segmentation on a georeferenced raster.
#[derive(Debug, Clone)]
pub struct SegmentRequest {
    /// Local path or remote URL (`http://`, `https://`, `s3://`, `gs://`, `az://`).
    pub raster_path: String,
    /// Point and/or box prompts in `prompt_crs` (or the raster CRS if `prompt_crs` is `None`).
    pub prompts: Vec<Prompt>,
    /// Optional CRS of `prompts` (for example `EPSG:4326` for lat/lon clicks on a UTM raster).
    pub prompt_crs: Option<SpatialRef>,
    /// Raster band selection, normalization stretch, and overview options.
    pub read: RasterReadConfig,
    /// Model decoding options (multimask, threshold, stability offset).
    pub segment: SegmentOptions,
    /// Polygonization, simplification, and destination CRS options.
    pub vectorize: VectorizeOptions,
    /// Target window size in pixels read around the prompt(s) (default `1024`).
    pub tile_size: usize,
    /// Keep only the highest-scoring mask per prompt group (default `true`).
    pub best_only: bool,
}

impl SegmentRequest {
    /// Creates a prompted segmentation request with sensible defaults.
    pub fn new(raster_path: impl Into<String>, prompts: Vec<Prompt>) -> Self {
        Self {
            raster_path: raster_path.into(),
            prompts,
            prompt_crs: None,
            read: RasterReadConfig::default(),
            segment: SegmentOptions::default(),
            vectorize: VectorizeOptions::default(),
            tile_size: 1024,
            best_only: true,
        }
    }
}

/// Request for tiled automatic mask generation over a whole raster or AOI.
#[derive(Debug, Clone)]
pub struct AutoMaskRequest {
    /// Local path or remote URL.
    pub raster_path: String,
    /// Optional map-space AOI `(min_x, min_y, max_x, max_y)`.
    pub aoi: Option<(f64, f64, f64, f64)>,
    /// CRS of `aoi` (defaults to the raster CRS).
    pub aoi_crs: Option<SpatialRef>,
    /// Raster reading and normalization config.
    pub read: RasterReadConfig,
    /// Overlapping tile grid parameters.
    pub tile_grid: TileGridConfig,
    /// Per-tile automatic mask generation parameters.
    pub auto_mask: AutoMaskConfig,
    /// Polygonization and vector post-processing options.
    pub vectorize: VectorizeOptions,
    /// Margin in pixels along internal tile seams used to drop edge-clipped masks (default `4`).
    pub drop_border_margin: usize,
}

impl AutoMaskRequest {
    /// Creates an automatic mask generation request with sensible defaults.
    pub fn new(raster_path: impl Into<String>) -> Self {
        Self {
            raster_path: raster_path.into(),
            aoi: None,
            aoi_crs: None,
            read: RasterReadConfig::default(),
            tile_grid: TileGridConfig::default(),
            auto_mask: AutoMaskConfig::default(),
            vectorize: VectorizeOptions::default(),
            drop_border_margin: 4,
        }
    }
}

/// Output produced by [`segment_raster`] or [`auto_mask_raster`].
#[derive(Debug, Clone)]
pub struct PipelineOutput {
    /// Georeferenced vector polygon layer in the raster (or requested destination) CRS.
    pub layer: Layer,
    /// Deduplicated, bbox-cropped masks ordered 1-to-1 with `layer` (`mask_id = index + 1`).
    pub masks: Vec<CroppedMask>,
    /// Number of tiles processed.
    pub tile_count: usize,
    /// Source raster metadata summary.
    pub raster_info: RasterInfo,
    /// Effective raster dimensions `(width, height)` for the overview level processed.
    pub level_size: (usize, usize),
    /// Effective geotransform for the overview level processed.
    pub level_transform: GeoTransform,
    /// Source raster CRS.
    pub raster_crs: SpatialRef,
}

impl PipelineOutput {
    /// Writes the vector layer to GeoPackage (`.gpkg`), GeoJSON (`.geojson`),
    /// FlatGeobuf (`.fgb`), GeoParquet (`.parquet`), or Shapefile (`.shp`) via `terrio`.
    ///
    /// # Errors
    ///
    /// Returns [`GeoAiError::Terrio`] if the format is unsupported or writing fails.
    pub fn write_vector(&self, path: &str) -> Result<()> {
        terrio::write_vector(
            std::slice::from_ref(&self.layer),
            path,
            &VectorWriteOptions::default(),
        )?;
        Ok(())
    }

    /// Serializes the vector layer to a GeoJSON `FeatureCollection` string.
    ///
    /// # Errors
    ///
    /// Returns [`GeoAiError::Terrio`] if GeoJSON serialization fails.
    pub fn to_geojson_string(&self) -> Result<String> {
        let bytes = terrio::memory::write_vector_bytes(
            std::slice::from_ref(&self.layer),
            "masks.geojson",
            &VectorWriteOptions::default(),
        )?;
        String::from_utf8(bytes)
            .map_err(|e| GeoAiError::InvalidInput(format!("invalid UTF-8 in GeoJSON output: {e}")))
    }

    /// Writes the retained masks as an instance-ID GeoTIFF (`0` = background,
    /// `1..=N` matching `mask_id` in [`PipelineOutput::layer`]).
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails.
    pub fn write_mask_raster(&self, path: &str) -> Result<()> {
        write_masks_raster(
            &self.masks,
            self.level_size.0,
            self.level_size.1,
            &self.level_transform,
            &self.raster_crs,
            path,
        )
    }

    /// Writes either a mask GeoTIFF (when `path` ends with `.tif` or `.tiff`) or
    /// a vector file via [`PipelineOutput::write_vector`].
    ///
    /// # Errors
    ///
    /// Returns an error if writing fails.
    pub fn write_output(&self, path: &str) -> Result<()> {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".tif") || lower.ends_with(".tiff") {
            self.write_mask_raster(path)
        } else {
            self.write_vector(path)
        }
    }
}

/// Output produced by [`segment_raster_cached`], including embedding cache statistics.
#[derive(Debug, Clone)]
pub struct CachedSegmentOutput {
    /// Georeferenced vector layer, masks, and raster metadata.
    pub output: PipelineOutput,
    /// Number of prompt clusters served from cached tile embeddings (no image encoding).
    pub cache_hits: usize,
    /// Number of prompt clusters that required reading and encoding a fresh tile.
    pub cache_misses: usize,
}

fn decode_prompt_cluster<S: Segmenter>(
    segmenter: &mut S,
    embeddings: &S::Embeddings,
    pixel_prompts: &[PixelPrompt],
    valid: &[bool],
    opts: &SegmentOptions,
    best_only: bool,
) -> Result<Vec<Mask>> {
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

    if box_prompts.len() > 1 {
        let mut combined = Vec::with_capacity(box_prompts.len());
        for b in box_prompts {
            let mut group = point_prompts.clone();
            group.push(b);
            let mut decoded = segmenter.decode(embeddings, &group, opts)?;
            for mask in &mut decoded {
                mask.apply_valid_mask(valid)?;
            }
            if best_only && decoded.len() > 1 {
                decoded.truncate(1);
            }
            combined.extend(decoded);
        }
        Ok(combined)
    } else {
        let mut decoded = segmenter.decode(embeddings, pixel_prompts, opts)?;
        for mask in &mut decoded {
            mask.apply_valid_mask(valid)?;
        }
        if best_only && decoded.len() > 1 {
            decoded.truncate(1);
        }
        Ok(decoded)
    }
}

fn prompt_level_pixels(
    prompts: &[Prompt],
    level_gt: &GeoTransform,
    level_w: usize,
    level_h: usize,
) -> Result<Vec<(f64, f64)>> {
    let w = level_w as f64;
    let h = level_h as f64;
    let mut coords = Vec::with_capacity(prompts.len() * 2);
    for prompt in prompts {
        match prompt.to_pixel(level_gt)? {
            PixelPrompt::Point { col, row, .. } => coords.push((col, row)),
            PixelPrompt::Box {
                col_min,
                row_min,
                col_max,
                row_max,
            } => {
                coords.push((col_min.clamp(0.0, w), row_min.clamp(0.0, h)));
                coords.push((col_max.clamp(0.0, w), row_max.clamp(0.0, h)));
            }
        }
    }
    Ok(coords)
}

/// Computes the exact tile count of a [`TileGrid`] in `O(1)` without allocating windows.
pub(crate) fn grid_tile_count(grid: &TileGrid) -> usize {
    let aoi = grid.aoi();
    let cfg = grid.config();
    let stride = cfg.tile_size - cfg.overlap;
    let axis = |len: usize| {
        if len <= cfg.tile_size {
            1
        } else {
            1 + (len - cfg.tile_size).div_ceil(stride)
        }
    };
    axis(aoi.width).saturating_mul(axis(aoi.height))
}

/// Runs prompted segmentation on a georeferenced raster, reusing cached tile
/// embeddings from `cache` whenever an already-encoded tile with matching read
/// settings and `tile_size` covers the prompt cluster.
///
/// Interactive workflows (MCP sessions, GUI tools, iterative prompt refinement)
/// avoid re-running the image encoder on follow-up prompts inside the same tile.
/// Note that for window-independent stretches (`PassThroughU8`, `FixedRange`,
/// `FixedPerBand`), reusing an already-encoded containing crop preserves the
/// original tile framing for speed and can differ slightly from re-centering a
/// fresh window on the updated prompts. Window-dependent stretches (`MinMax`,
/// `Percentile`) only reuse an exact matching window.
///
/// # Errors
///
/// Returns an error if the raster cannot be opened, prompts cannot be transformed or any
/// prompt falls outside the raster, inference fails, or polygonization fails.
pub fn segment_raster_cached<S: Segmenter>(
    segmenter: &mut S,
    cache: &mut TileEmbeddingCache<S::Embeddings>,
    model_key: &str,
    req: &SegmentRequest,
) -> Result<CachedSegmentOutput> {
    let mut raster = GeoRaster::open(&req.raster_path)?;
    let raster_info = raster.info();
    let raster_crs = raster.crs();
    let (level_w, level_h, level_gt) = raster.level_geometry(req.read.overview)?;

    let prompts = match &req.prompt_crs {
        Some(prompt_crs) => reproject_prompts(&req.prompts, prompt_crs, &raster_crs)?,
        None => req.prompts.clone(),
    };

    let clusters = raster.windows_for_prompts(&prompts, req.tile_size, req.read.overview)?;
    let tile_count = clusters.len();

    let mut read_cfg = req.read.clone();
    if tile_count > 1 {
        let (req_bands, req_stretch) = raster.resolved_bands_and_stretch(&req.read)?;
        let skey =
            StretchCacheKey::new(&req.raster_path, req_bands, req.read.overview, req_stretch);
        let resolved = if let Some(cached) = cache.cached_global_stretch(&skey) {
            cached
        } else {
            let computed = raster.resolve_global_stretch(&req.read)?;
            cache.insert_global_stretch(skey, computed);
            computed
        };
        read_cfg.stretch = Some(resolved);
    }

    let (resolved_bands, resolved_stretch) = raster.resolved_bands_and_stretch(&read_cfg)?;
    let stretch_is_window_dependent = matches!(
        resolved_stretch,
        geoai_core::BandStretch::MinMax | geoai_core::BandStretch::Percentile { .. }
    );
    let cache_key = TileCacheKey::new(
        &req.raster_path,
        model_key,
        resolved_bands,
        read_cfg.overview,
        req.tile_size,
        resolved_stretch,
    );

    let mut polys = Vec::new();
    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;

    for (cluster_idx, (window, cluster_prompts)) in clusters.into_iter().enumerate() {
        let level_pixels = prompt_level_pixels(&cluster_prompts, &level_gt, level_w, level_h)?;
        let exact_window = stretch_is_window_dependent.then_some(window);

        let (embeddings, tile_gt, valid) = if let Some(hit) =
            cache.find_containing(&cache_key, &level_pixels, level_w, level_h, exact_window)
        {
            cache_hits += 1;
            (
                Arc::clone(&hit.embeddings),
                hit.tile_gt,
                Arc::clone(&hit.valid),
            )
        } else {
            cache_misses += 1;
            let (tile, valid_vec) = raster.read_tile(window, &read_cfg)?;
            let tile_gt = *tile.transform();
            let valid: Arc<[bool]> = valid_vec.into();
            let embeddings = Arc::new(segmenter.encode_tile(&tile)?);
            cache.insert(
                cache_key.clone(),
                CachedTile {
                    window,
                    tile_gt,
                    valid: Arc::clone(&valid),
                    embeddings: Arc::clone(&embeddings),
                },
            );
            (embeddings, tile_gt, valid)
        };

        let pixel_prompts: Vec<PixelPrompt> = cluster_prompts
            .iter()
            .map(|p| p.to_pixel(&tile_gt))
            .collect::<geoai_core::Result<_>>()?;

        let masks = decode_prompt_cluster(
            segmenter,
            embeddings.as_ref(),
            &pixel_prompts,
            &valid,
            &req.segment,
            req.best_only,
        )?;

        for mask in masks {
            polys.extend(extract_mask_polygons(
                &mask,
                &tile_gt,
                &raster_crs,
                Some(&valid),
                cluster_idx,
                &req.vectorize,
            )?);
        }
    }

    let (layer, masks) = build_layer_and_masks(polys, &raster_crs, &req.vectorize)?;

    Ok(CachedSegmentOutput {
        output: PipelineOutput {
            layer,
            masks,
            tile_count,
            raster_info,
            level_size: (level_w, level_h),
            level_transform: level_gt,
            raster_crs,
        },
        cache_hits,
        cache_misses,
    })
}

/// Runs prompted segmentation on a georeferenced raster and returns georeferenced polygons.
///
/// Reads only the window(s) around the prompts lazily via `terrio`, normalizes
/// bands to RGB, suppresses NoData pixels, and polygonizes masks in the source
/// (or requested) CRS. Widely scattered multi-box prompts are clustered into
/// `tile_size x tile_size` windows so large COGs are never read in full.
///
/// # Errors
///
/// Returns an error if the raster cannot be opened, prompts cannot be transformed or any
/// prompt falls outside the raster, inference fails, or polygonization fails.
pub fn segment_raster<S: Segmenter>(
    segmenter: &mut S,
    req: &SegmentRequest,
) -> Result<PipelineOutput> {
    let mut no_cache = TileEmbeddingCache::new(0);
    Ok(segment_raster_cached(segmenter, &mut no_cache, "", req)?.output)
}

/// Reprojects a map-space AOI `(min_x, min_y, max_x, max_y)` from `aoi_crs` into `raster_crs`.
pub(crate) fn resolve_aoi_bounds(
    raster_crs: &SpatialRef,
    bounds: (f64, f64, f64, f64),
    aoi_crs: Option<&SpatialRef>,
) -> Result<(f64, f64, f64, f64)> {
    match aoi_crs {
        Some(src_crs) if !src_crs.is_unknown() => {
            if raster_crs.is_unknown() {
                return Err(GeoAiError::InvalidInput(
                    "cannot reproject --aoi from an explicit CRS onto a raster with unknown CRS"
                        .into(),
                ));
            }
            if src_crs.same_as(raster_crs) {
                Ok(bounds)
            } else {
                let tr = Transformer::new(src_crs, raster_crs)?;
                Ok(tr.transform_bounds(bounds)?)
            }
        }
        _ => Ok(bounds),
    }
}

/// Resolves an optional map-space AOI `(min_x, min_y, max_x, max_y)` (optionally in
/// `aoi_crs`) into a clamped [`PixelWindow`] at `overview`.
pub(crate) fn resolve_aoi_window(
    raster: &GeoRaster,
    raster_crs: &SpatialRef,
    aoi: Option<(f64, f64, f64, f64)>,
    aoi_crs: Option<&SpatialRef>,
    overview: Option<usize>,
) -> Result<Option<PixelWindow>> {
    let Some(bounds) = aoi else {
        return Ok(None);
    };
    let raster_bounds = resolve_aoi_bounds(raster_crs, bounds, aoi_crs)?;
    let win = raster.window_for_bounds(raster_bounds, overview)?;
    Ok(Some(win))
}

/// Runs tiled automatic mask generation over a whole raster (or optional AOI) and
/// stitches/deduplicates polygons across overlapping tiles.
///
/// For multi-tile runs on non-8-bit rasters, resolves a single global band
/// stretch up front so overlapping tiles normalize brightness consistently.
///
/// # Errors
///
/// Returns an error if the raster cannot be opened, the AOI is invalid, inference
/// fails, or polygonization fails.
pub fn auto_mask_raster<S: Segmenter>(
    segmenter: &mut S,
    req: &AutoMaskRequest,
) -> Result<PipelineOutput> {
    let mut raster = GeoRaster::open(&req.raster_path)?;
    let raster_info = raster.info();
    let raster_crs = raster.crs();
    let (level_w, level_h, level_gt) = raster.level_geometry(req.read.overview)?;

    let grid = match resolve_aoi_window(
        &raster,
        &raster_crs,
        req.aoi,
        req.aoi_crs.as_ref(),
        req.read.overview,
    )? {
        Some(aoi_win) => TileGrid::for_window(aoi_win, req.tile_grid)?,
        None => TileGrid::new(level_w, level_h, req.tile_grid)?,
    };

    const MAX_AUTO_MASK_TILES: usize = 16_384;
    let planned_tiles = grid_tile_count(&grid);
    if planned_tiles > MAX_AUTO_MASK_TILES {
        return Err(GeoAiError::InvalidInput(format!(
            "tile grid has {planned_tiles} tiles (limit {MAX_AUTO_MASK_TILES}); increase tile_size, reduce overlap, or restrict with an AOI/overview"
        )));
    }
    let windows = grid.windows();
    if windows.is_empty() {
        return Err(GeoAiError::InvalidInput(
            "tile grid produced no windows".into(),
        ));
    }
    let aoi = grid.aoi();
    let overlap = req.tile_grid.overlap;

    let mut read_cfg = req.read.clone();
    if planned_tiles > 1 {
        read_cfg.stretch = Some(raster.resolve_global_stretch(&req.read)?);
    }

    let mut all_polys = Vec::new();
    let mut processed_tiles = 0usize;

    for_each_prefetched_tile(
        &mut raster,
        &windows,
        &read_cfg,
        |tile_idx, window, tile, valid| {
            if !valid.iter().any(|&v| v) {
                return Ok(());
            }
            let tile_gt = *tile.transform();
            let masks = auto_mask_tile_with_valid(segmenter, &tile, Some(&valid), &req.auto_mask)?;
            processed_tiles += 1;

            let check_left = window.col_off > aoi.col_off;
            let check_top = window.row_off > aoi.row_off;
            let check_right = window.end_col() < aoi.end_col();
            let check_bottom = window.end_row() < aoi.end_row();

            for mask in masks {
                if req.drop_border_margin > 0
                    && planned_tiles > 1
                    && should_drop_clipped_seam_mask(
                        &mask,
                        req.drop_border_margin,
                        overlap,
                        check_left,
                        check_top,
                        check_right,
                        check_bottom,
                    )
                {
                    continue;
                }
                let extracted = extract_mask_polygons(
                    &mask,
                    &tile_gt,
                    &raster_crs,
                    Some(&valid),
                    tile_idx,
                    &req.vectorize,
                )?;
                all_polys.extend(extracted);
            }
            Ok(())
        },
    )?;

    let deduped = deduplicate_polygons(all_polys, req.vectorize.cross_tile_iou_thresh);
    let (layer, masks) = build_layer_and_masks(deduped, &raster_crs, &req.vectorize)?;

    Ok(PipelineOutput {
        layer,
        masks,
        tile_count: processed_tiles,
        raster_info,
        level_size: (level_w, level_h),
        level_transform: level_gt,
        raster_crs,
    })
}

/// Drops a mask clipped at an internal tile seam only when its span perpendicular
/// to that seam is strictly narrower than `overlap - 2 * margin`, guaranteeing the
/// neighboring tile covers the whole object outside its own border margin. Wider
/// objects are retained on both sides and resolved by cross-tile polygon deduplication.
fn should_drop_clipped_seam_mask(
    mask: &Mask,
    margin: usize,
    overlap: usize,
    check_left: bool,
    check_top: bool,
    check_right: bool,
    check_bottom: bool,
) -> bool {
    let Some(bbox) = mask.bbox() else {
        return true;
    };
    let safe_span = overlap.saturating_sub(margin.saturating_mul(2));
    let touches_x = (check_left && bbox.col_min <= margin)
        || (check_right && bbox.col_max >= mask.width().saturating_sub(margin));
    if touches_x && bbox.width() < safe_span {
        return true;
    }
    let touches_y = (check_top && bbox.row_min <= margin)
        || (check_bottom && bbox.row_max >= mask.height().saturating_sub(margin));
    touches_y && bbox.height() < safe_span
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::ImageTile;
    use terrio::raster::{DataType, Raster, RasterData};
    use terrio::{FieldValue, RasterDataset, RasterWriteOptions, VectorOpenOptions};

    /// Deterministic mock segmenter that masks bright pixels (R >= 200) inside a
    /// local region around foreground prompts.
    struct BrightBoxSegmenter;

    impl Segmenter for BrightBoxSegmenter {
        type Embeddings = (usize, usize, Vec<u8>);

        fn encode_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<Self::Embeddings> {
            Ok((tile.width(), tile.height(), tile.rgb().to_vec()))
        }

        fn decode(
            &mut self,
            (width, height, rgb): &Self::Embeddings,
            prompts: &[PixelPrompt],
            _options: &SegmentOptions,
        ) -> geoai_core::Result<Vec<Mask>> {
            let mut data = vec![false; width * height];
            let Some(&prompt) = prompts.first() else {
                return Ok(Vec::new());
            };
            match prompt {
                PixelPrompt::Point { col, row, .. } => {
                    let pc = col.round() as isize;
                    let pr = row.round() as isize;
                    if pc < 0 || pr < 0 || pc >= *width as isize || pr >= *height as isize {
                        return Ok(Vec::new());
                    }
                    let idx = pr as usize * *width + pc as usize;
                    if rgb[idx * 3] < 200 {
                        return Ok(Vec::new());
                    }
                    let mut stack = vec![(pc as usize, pr as usize)];
                    data[idx] = true;
                    while let Some((c, r)) = stack.pop() {
                        for (dc, dr) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                            let nc = c as isize + dc;
                            let nr = r as isize + dr;
                            if nc >= 0 && nr >= 0 && nc < *width as isize && nr < *height as isize {
                                let (nc, nr) = (nc as usize, nr as usize);
                                let ni = nr * *width + nc;
                                if !data[ni] && rgb[ni * 3] >= 200 {
                                    data[ni] = true;
                                    stack.push((nc, nr));
                                }
                            }
                        }
                    }
                }
                PixelPrompt::Box {
                    col_min,
                    row_min,
                    col_max,
                    row_max,
                } => {
                    for r in 0..*height {
                        for c in 0..*width {
                            let cf = c as f64;
                            let rf = r as f64;
                            if cf >= col_min && cf <= col_max && rf >= row_min && rf <= row_max {
                                let i = r * *width + c;
                                if rgb[i * 3] >= 200 {
                                    data[i] = true;
                                }
                            }
                        }
                    }
                }
            }
            let mask = Mask::new(*width, *height, data, 0.96)?.with_stability_score(0.98);
            Ok(vec![mask])
        }
    }

    fn write_synthetic_geotiff(path: &str, squares: &[(usize, usize, usize, usize)]) {
        let cols = 64;
        let rows = 64;
        let mut buf = vec![20u8; cols * rows * 3];
        for band in 0..3 {
            let offset = band * cols * rows;
            for &(c0, r0, c1, r1) in squares {
                for r in r0..r1 {
                    for c in c0..c1 {
                        buf[offset + r * cols + c] = 240;
                    }
                }
            }
        }
        let crs = SpatialRef::from_epsg(32610).unwrap();
        let raster = Raster {
            cols,
            rows,
            bands: 3,
            x_min: 500_000.0,
            y_min: 4_199_360.0,
            cell_size_x: 10.0,
            cell_size_y: 10.0,
            nodata: 0.0,
            data_type: DataType::U8,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U8(buf),
        };
        let mut ds = RasterDataset::new(raster, false);
        ds.set_geo_transform([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0]);
        terrio::write_raster_dataset(&ds, path, &RasterWriteOptions::default()).unwrap();
    }

    #[test]
    fn segment_raster_writes_valid_geopackage_and_geojson_in_source_crs() {
        let dir = tempfile::tempdir().unwrap();
        let tif = dir.path().join("scene.tif");
        let gpkg = dir.path().join("out.gpkg");
        let geojson = dir.path().join("out.geojson");
        write_synthetic_geotiff(tif.to_str().unwrap(), &[(10, 10, 22, 22), (38, 36, 52, 50)]);

        let req = SegmentRequest::new(
            tif.to_str().unwrap(),
            vec![Prompt::Point {
                x: 500_150.0,
                y: 4_199_850.0,
                foreground: true,
            }],
        );
        let mut seg = BrightBoxSegmenter;
        let out = segment_raster(&mut seg, &req).unwrap();
        assert_eq!(out.layer.features.len(), 1);
        assert_eq!(out.layer.crs_epsg(), Some(32610));

        out.write_vector(gpkg.to_str().unwrap()).unwrap();
        out.write_vector(geojson.to_str().unwrap()).unwrap();

        let reopened =
            terrio::open_vector(gpkg.to_str().unwrap(), &VectorOpenOptions::default()).unwrap();
        assert_eq!(reopened.layers.len(), 1);
        assert_eq!(reopened.layers[0].features.len(), 1);
        assert_eq!(reopened.layers[0].crs_epsg(), Some(32610));

        let bbox = reopened.layers[0].features[0]
            .geometry
            .as_ref()
            .unwrap()
            .bbox()
            .unwrap();
        assert!((bbox.min_x - 500_100.0).abs() < 1e-6);
        assert!((bbox.max_x - 500_220.0).abs() < 1e-6);
        assert!((bbox.max_y - 4_199_900.0).abs() < 1e-6);
        assert!((bbox.min_y - 4_199_780.0).abs() < 1e-6);
    }

    #[test]
    fn mixed_inside_and_outside_prompts_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let tif = dir.path().join("scene.tif");
        write_synthetic_geotiff(tif.to_str().unwrap(), &[(10, 10, 22, 22)]);

        let req = SegmentRequest::new(
            tif.to_str().unwrap(),
            vec![
                Prompt::Point {
                    x: 500_150.0,
                    y: 4_199_850.0,
                    foreground: true,
                },
                Prompt::Point {
                    x: 999_999.0,
                    y: 4_199_850.0,
                    foreground: true,
                },
            ],
        );
        let mut seg = BrightBoxSegmenter;
        assert!(matches!(
            segment_raster(&mut seg, &req),
            Err(GeoAiError::InvalidInput(_))
        ));
    }

    #[test]
    fn auto_mask_raster_deduplicates_and_matches_mask_id_to_raster_values() {
        let dir = tempfile::tempdir().unwrap();
        let tif = dir.path().join("scene.tif");
        let mask_tif = dir.path().join("masks.tif");
        write_synthetic_geotiff(tif.to_str().unwrap(), &[(10, 10, 22, 22), (38, 36, 52, 50)]);

        let mut req = AutoMaskRequest::new(tif.to_str().unwrap());
        req.tile_grid = TileGridConfig {
            tile_size: 40,
            overlap: 16,
        };
        req.auto_mask = AutoMaskConfig {
            points_per_side: 8,
            min_mask_region_area: 20,
            ..Default::default()
        };
        req.drop_border_margin = 1;

        let mut seg = BrightBoxSegmenter;
        let out = auto_mask_raster(&mut seg, &req).unwrap();
        assert_eq!(out.tile_count, 4);
        assert_eq!(out.layer.features.len(), 2);
        assert_eq!(out.masks.len(), 2);

        out.write_mask_raster(mask_tif.to_str().unwrap()).unwrap();
        let reopened = terrio::open_raster(mask_tif.to_str().unwrap()).unwrap();
        let values = reopened.raster.band_to_vec_f64(0);
        let mask_id_idx = out.layer.schema.field_index("mask_id").unwrap();
        for feat in &out.layer.features {
            let FieldValue::Integer(mask_id) = feat.attributes[mask_id_idx] else {
                panic!("expected integer mask_id");
            };
            let bbox = feat.geometry.as_ref().unwrap().bbox().unwrap();
            let cx = 0.5 * (bbox.min_x + bbox.max_x);
            let cy = 0.5 * (bbox.min_y + bbox.max_y);
            let (col, row) = out.level_transform.map_to_pixel(cx, cy).unwrap();
            let px_val = values[row as usize * 64 + col as usize] as i64;
            assert_eq!(px_val, mask_id);
        }
    }

    #[test]
    fn object_wider_than_overlap_crossing_seam_is_not_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let tif = dir.path().join("wide.tif");
        // Single wide horizontal bar spanning cols [12..52] (width 40 > overlap 16)
        // crossing the vertical tile seam between [0..40] and [24..64].
        write_synthetic_geotiff(tif.to_str().unwrap(), &[(12, 20, 52, 32)]);

        let mut req = AutoMaskRequest::new(tif.to_str().unwrap());
        req.tile_grid = TileGridConfig {
            tile_size: 40,
            overlap: 16,
        };
        req.auto_mask = AutoMaskConfig {
            points_per_side: 8,
            min_mask_region_area: 20,
            ..Default::default()
        };
        req.drop_border_margin = 2;

        let mut seg = BrightBoxSegmenter;
        let out = auto_mask_raster(&mut seg, &req).unwrap();
        assert!(!out.layer.features.is_empty());
    }

    #[test]
    fn seam_object_between_overlap_minus_2margin_and_overlap_is_not_double_dropped() {
        // Tile 0: [0..40], Tile 1: [24..64] (overlap = 16, margin = 4 -> overlap - 2*margin = 8).
        // Object spans cols [26..38] (width 12): within margin 4 of Tile 0's right edge (40-4=36)
        // AND within margin 4 of Tile 1's left edge (24+4=28). Previously dropped from both tiles.
        let mut mask_t0 = vec![false; 40 * 40];
        let mut mask_t1 = vec![false; 40 * 40];
        for r in 10..20 {
            for c in 26..38 {
                mask_t0[r * 40 + c] = true;
                mask_t1[r * 40 + (c - 24)] = true;
            }
        }
        let m0 = Mask::new(40, 40, mask_t0, 0.95).unwrap();
        let m1 = Mask::new(40, 40, mask_t1, 0.95).unwrap();
        let dropped_t0 = should_drop_clipped_seam_mask(&m0, 4, 16, false, false, true, false);
        let dropped_t1 = should_drop_clipped_seam_mask(&m1, 4, 16, true, false, false, false);
        assert!(!(dropped_t0 && dropped_t1));
    }
}
