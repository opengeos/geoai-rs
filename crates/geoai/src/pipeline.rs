use geoai_core::{
    AutoMaskConfig, GeoTransform, Mask, PixelPrompt, Prompt, SegmentOptions, Segmenter, TileGrid,
    TileGridConfig, auto_mask_tile,
};
use terrio::crs::{SpatialRef, Transformer};
use terrio::{Layer, VectorWriteOptions};

use crate::prompts::reproject_prompts;
use crate::vectorize::{
    VectorizeOptions, build_layer, deduplicate_polygons, extract_mask_polygons, write_masks_raster,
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
    /// Keep only the highest-scoring mask (default `true`).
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
    /// Retained binary masks paired with their tile transforms (for optional raster export).
    pub masks: Vec<(Mask, GeoTransform)>,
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

    /// Writes the retained masks as an instance-ID GeoTIFF (`0` = background, `1..=N` = mask).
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

/// Runs prompted segmentation on a georeferenced raster and returns georeferenced polygons.
///
/// Reads only the window around the prompts lazily via `terrio`, normalizes bands to RGB,
/// suppresses NoData pixels, and polygonizes masks in the source (or requested) CRS.
///
/// # Errors
///
/// Returns an error if the raster cannot be opened, prompts cannot be transformed or fall
/// outside the raster, inference fails, or polygonization fails.
pub fn segment_raster<S: Segmenter>(
    segmenter: &mut S,
    req: &SegmentRequest,
) -> Result<PipelineOutput> {
    let mut raster = GeoRaster::open(&req.raster_path)?;
    let raster_info = raster.info();
    let raster_crs = raster.crs();
    let (level_w, level_h, level_gt) = raster.level_geometry(req.read.overview)?;

    let prompts = match &req.prompt_crs {
        Some(prompt_crs) => reproject_prompts(&req.prompts, prompt_crs, &raster_crs)?,
        None => req.prompts.clone(),
    };

    let window = raster.window_for_prompts(&prompts, req.tile_size, req.read.overview)?;
    let (tile, valid) = raster.read_tile(window, &req.read)?;
    let tile_gt = *tile.transform();

    let pixel_prompts: Vec<PixelPrompt> = prompts
        .iter()
        .map(|p| p.to_pixel(&tile_gt))
        .collect::<geoai_core::Result<_>>()?;

    let embeddings = segmenter.encode_tile(&tile)?;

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
            let mut decoded = segmenter.decode(&embeddings, &group, &req.segment)?;
            for mask in &mut decoded {
                mask.apply_valid_mask(&valid)?;
            }
            if req.best_only && decoded.len() > 1 {
                decoded.truncate(1);
            }
            combined.extend(decoded);
        }
        combined
    } else {
        let mut decoded = segmenter.decode(&embeddings, &pixel_prompts, &req.segment)?;
        for mask in &mut decoded {
            mask.apply_valid_mask(&valid)?;
        }
        if req.best_only && decoded.len() > 1 {
            decoded.truncate(1);
        }
        decoded
    };

    let mut polys = Vec::new();
    let mut mask_pairs = Vec::with_capacity(masks.len());
    for mask in masks {
        polys.extend(extract_mask_polygons(
            &mask,
            &tile_gt,
            &raster_crs,
            &req.vectorize,
        )?);
        mask_pairs.push((mask, tile_gt));
    }
    let layer = build_layer(polys, &raster_crs, &req.vectorize)?;

    Ok(PipelineOutput {
        layer,
        masks: mask_pairs,
        tile_count: 1,
        raster_info,
        level_size: (level_w, level_h),
        level_transform: level_gt,
        raster_crs,
    })
}

/// Runs tiled automatic mask generation over a whole raster (or optional AOI) and
/// stitches/deduplicates polygons across overlapping tiles.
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

    let grid = match req.aoi {
        Some(bounds) => {
            let bounds = match &req.aoi_crs {
                Some(aoi_crs)
                    if !aoi_crs.is_unknown()
                        && !raster_crs.is_unknown()
                        && !aoi_crs.same_as(&raster_crs) =>
                {
                    let tr = Transformer::new(aoi_crs, &raster_crs)?;
                    tr.transform_bounds(bounds)?
                }
                _ => bounds,
            };
            let aoi_win = raster.window_for_bounds(bounds, req.read.overview)?;
            TileGrid::for_window(aoi_win, req.tile_grid)?
        }
        None => TileGrid::new(level_w, level_h, req.tile_grid)?,
    };

    let windows = grid.windows();
    let tile_count = windows.len();
    if tile_count == 0 {
        return Err(GeoAiError::InvalidInput(
            "tile grid produced no windows".into(),
        ));
    }
    let aoi = grid.aoi();

    let mut all_polys = Vec::new();
    let mut all_masks = Vec::new();

    for window in windows {
        let (tile, valid) = raster.read_tile(window, &req.read)?;
        if !valid.iter().any(|&v| v) {
            continue;
        }
        let tile_gt = *tile.transform();
        let masks = auto_mask_tile(segmenter, &tile, &req.auto_mask)?;

        let check_left = window.col_off > aoi.col_off;
        let check_top = window.row_off > aoi.row_off;
        let check_right = window.end_col() < aoi.end_col();
        let check_bottom = window.end_row() < aoi.end_row();

        for mut mask in masks {
            mask.apply_valid_mask(&valid)?;
            if mask.area() < req.auto_mask.min_mask_region_area {
                continue;
            }
            if req.drop_border_margin > 0
                && tile_count > 1
                && mask.touches_border(
                    req.drop_border_margin,
                    check_left,
                    check_top,
                    check_right,
                    check_bottom,
                )
            {
                continue;
            }
            let extracted = extract_mask_polygons(&mask, &tile_gt, &raster_crs, &req.vectorize)?;
            all_polys.extend(extracted);
            all_masks.push((mask, tile_gt));
        }
    }

    let deduped = deduplicate_polygons(all_polys, req.vectorize.cross_tile_iou_thresh);
    let layer = build_layer(deduped, &raster_crs, &req.vectorize)?;

    Ok(PipelineOutput {
        layer,
        masks: all_masks,
        tile_count,
        raster_info,
        level_size: (level_w, level_h),
        level_transform: level_gt,
        raster_crs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::ImageTile;
    use terrio::raster::{DataType, Raster, RasterData};
    use terrio::{RasterDataset, RasterWriteOptions, VectorOpenOptions};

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
                    // Flood-fill bright pixels connected to the prompt.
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

    fn write_synthetic_geotiff(path: &str) {
        let cols = 64;
        let rows = 64;
        let mut buf = vec![20u8; cols * rows * 3];
        // Draw two bright squares: [10..22, 10..22] and [38..52, 36..50].
        for band in 0..3 {
            let offset = band * cols * rows;
            for r in 10..22 {
                for c in 10..22 {
                    buf[offset + r * cols + c] = 240;
                }
            }
            for r in 36..50 {
                for c in 38..52 {
                    buf[offset + r * cols + c] = 240;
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
        write_synthetic_geotiff(tif.to_str().unwrap());

        // Point inside first bright square [10..22, 10..22] -> map (500_150, 4_199_850)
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

        // 12 x 12 pixels at 10m x 10m = 14,400 m^2.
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
    fn auto_mask_raster_tiles_and_deduplicates_two_objects() {
        let dir = tempfile::tempdir().unwrap();
        let tif = dir.path().join("scene.tif");
        let mask_tif = dir.path().join("masks.tif");
        write_synthetic_geotiff(tif.to_str().unwrap());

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

        out.write_mask_raster(mask_tif.to_str().unwrap()).unwrap();
        let reopened = terrio::open_raster(mask_tif.to_str().unwrap()).unwrap();
        assert_eq!(reopened.raster.cols, 64);
        assert_eq!(reopened.raster.rows, 64);
    }
}
