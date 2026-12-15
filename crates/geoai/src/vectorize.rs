use geo::{
    Area, BooleanOps, BoundingRect, Contains, Coord as GeoCoord, InteriorPoint, LineString, Point,
    Polygon, Simplify,
};
use geoai_core::{GeoTransform, Mask, PixelBox};
use terrio::crs::SpatialRef;
use terrio::ops::polygonize::{PolygonizeOptions, polygonize};
use terrio::ops::sieve::{SieveMask, SieveOptions, sieve};
use terrio::raster::{DataType, Raster, RasterData};
use terrio::{
    Feature, FieldDef, FieldType, FieldValue, Geometry, GeometryType, Layer, RasterDataset,
    RasterWriteOptions,
};

use crate::{GeoAiError, Result};

/// Safety limit on total pixels allocated when exporting a full-raster `UInt32`
/// instance mask GeoTIFF (`256M` pixels = `1 GiB`). Larger COGs should export to
/// vector formats or crop with `--aoi` / `--overview`.
const MAX_MASK_RASTER_PIXELS: usize = 256 * 1024 * 1024;

/// Options controlling conversion of binary masks to vector polygons.
#[derive(Debug, Clone)]
pub struct VectorizeOptions {
    /// Output layer name (default `"masks"`).
    pub layer_name: String,
    /// Optional Douglas-Peucker simplification tolerance in map units.
    pub simplify_tolerance: Option<f64>,
    /// Optional `gdal_sieve`-style minimum region size in pixels before polygonization (`0` disables).
    pub sieve_threshold: usize,
    /// Optional minimum polygon area in squared map units.
    pub min_area_map: Option<f64>,
    /// Connect diagonal pixels (8-connectedness) when polygonizing.
    pub eight_connected: bool,
    /// Optional destination CRS to reproject output geometries into.
    pub dst_crs: Option<SpatialRef>,
    /// Cross-tile polygon overlap threshold for deduplication across overlapping tiles.
    pub cross_tile_iou_thresh: f64,
}

impl Default for VectorizeOptions {
    fn default() -> Self {
        Self {
            layer_name: "masks".into(),
            simplify_tolerance: None,
            sieve_threshold: 0,
            min_area_map: None,
            eight_connected: false,
            dst_crs: None,
            cross_tile_iou_thresh: 0.5,
        }
    }
}

/// Compact bounding-box-cropped mask paired with the transform of its cropped origin.
///
/// Storing only the tight foreground bounding box instead of the full tile buffer
/// keeps memory proportional to object area rather than `objects * tile_area`.
#[derive(Debug, Clone)]
pub struct CroppedMask {
    /// Width of the cropped mask in pixels.
    pub width: usize,
    /// Height of the cropped mask in pixels.
    pub height: usize,
    /// Row-major foreground booleans of length `width * height`.
    pub data: Vec<bool>,
    /// Affine transform of pixel `(0, 0)` of this cropped mask.
    pub transform: GeoTransform,
}

impl CroppedMask {
    /// Crops `mask` to its tight bounding box, returning `None` when empty.
    pub fn from_mask(mask: &Mask, tile_gt: &GeoTransform) -> Option<Self> {
        let bbox = mask.bbox()?;
        Some(Self::from_mask_box(mask, tile_gt, bbox))
    }

    fn from_mask_box(mask: &Mask, tile_gt: &GeoTransform, bbox: PixelBox) -> Self {
        Self {
            width: bbox.width(),
            height: bbox.height(),
            data: mask.crop(bbox),
            transform: tile_gt.sub_transform(bbox.col_min, bbox.row_min),
        }
    }

    /// Whether pixel `(col, row)` is foreground.
    pub fn get(&self, col: usize, row: usize) -> bool {
        col < self.width && row < self.height && self.data[row * self.width + col]
    }
}

/// A polygon extracted from one mask along with its model quality attributes,
/// source tile index, and compact cropped pixel mask.
#[derive(Debug, Clone)]
pub(crate) struct ScoredPolygon {
    pub polygon: Polygon<f64>,
    pub score: f32,
    pub stability_score: Option<f32>,
    pub area_px: usize,
    pub tile_id: usize,
    pub cropped_mask: CroppedMask,
}

/// Converts a single binary [`Mask`] into a georeferenced 1-band `UInt8`
/// [`RasterDataset`] (`1` inside mask, `0` nodata outside).
pub fn mask_to_raster_dataset(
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

/// Extracts map-space polygons from a single mask using `terrio::ops::polygonize`
/// (and optional `terrio::ops::sieve` and `geo::Simplify`).
///
/// When `valid` is provided and sieving is enabled, NoData pixels remain excluded
/// from `sieve` via `SieveMask::Raster` so NoData holes are never merged into
/// foreground polygons, and the full tile affine is restored after sieving.
pub(crate) fn extract_mask_polygons(
    mask: &Mask,
    transform: &GeoTransform,
    crs: &SpatialRef,
    valid: Option<&[bool]>,
    tile_id: usize,
    opts: &VectorizeOptions,
) -> Result<Vec<ScoredPolygon>> {
    let Some(initial_cropped) = CroppedMask::from_mask(mask, transform) else {
        return Ok(Vec::new());
    };

    // When sieving is disabled, polygonize only the tight foreground bounding box
    // rather than the full 1024x1024 tile (100x+ less allocation/scan on small masks).
    // When sieving is enabled, read back the sieved binary buffer so CroppedMask stays
    // synchronized with sieved polygons.
    let (work_mask, work_gt, ds) = if opts.sieve_threshold > 1 {
        let mut ds = mask_to_raster_dataset(mask, transform, crs);
        let valid_ds = valid.map(|v| {
            let valid_mask = Mask::new(mask.width(), mask.height(), v.to_vec(), 1.0)
                .expect("valid mask length matches tile dimensions");
            mask_to_raster_dataset(&valid_mask, transform, crs)
        });
        let sieve_opts = SieveOptions {
            band: 1,
            threshold: opts.sieve_threshold,
            eight_connected: opts.eight_connected,
            mask: match &valid_ds {
                Some(vds) => SieveMask::Raster(vds),
                None => SieveMask::None,
            },
        };
        ds = sieve(&ds, &sieve_opts)?;
        // Restore the exact tile affine (terrio::ops::sieve outputs a north-up grid).
        ds.set_geo_transform(transform.0);
        let sieved_data: Vec<bool> = match &ds.raster.data {
            RasterData::U8(v) => v.iter().map(|&b| b != 0).collect(),
            _ => ds
                .raster
                .band_to_vec_f64(0)
                .into_iter()
                .map(|v| v != 0.0)
                .collect(),
        };
        let sieved_mask = Mask::new(mask.width(), mask.height(), sieved_data, mask.score())?;
        (sieved_mask, *transform, ds)
    } else {
        let tight_mask = Mask::new(
            initial_cropped.width,
            initial_cropped.height,
            initial_cropped.data.clone(),
            mask.score(),
        )?;
        let ds = mask_to_raster_dataset(&tight_mask, &initial_cropped.transform, crs);
        (tight_mask, initial_cropped.transform, ds)
    };

    let Some(full_cropped) = CroppedMask::from_mask(&work_mask, &work_gt) else {
        return Ok(Vec::new());
    };

    let poly_opts = PolygonizeOptions {
        band: 0,
        field_name: "DN".into(),
        layer_name: opts.layer_name.clone(),
        connectedness8: opts.eight_connected,
        ignore_nodata: false,
        mask: None,
    };
    let raw_layer = polygonize(&ds, &poly_opts)?;
    let px_area = work_gt.pixel_area();

    let mut raw_polys = Vec::new();
    for feat in raw_layer.features {
        if let Some(geom) = feat.geometry {
            raw_polys.extend(terrio_geom_to_geo_polygons(&geom));
        }
    }
    let multi_component = raw_polys.len() > 1;

    // When a mask splits into multiple disconnected components, label connected
    // components once in O(pixels) so each polygon crops only its own component
    // without running O(pixels * vertices) point-in-polygon tests.
    let comp_labels = if multi_component {
        Some(label_connected_components(&work_mask, opts.eight_connected))
    } else {
        None
    };

    let mut out = Vec::new();
    for raw_poly in raw_polys {
        let mut poly = raw_poly.clone();
        if let Some(tol) = opts.simplify_tolerance
            && tol > 0.0
        {
            poly = poly.simplify(tol);
        }
        let area_map = poly.unsigned_area();
        if area_map <= 0.0 {
            continue;
        }
        if let Some(min_area) = opts.min_area_map
            && area_map < min_area
        {
            continue;
        }
        let area_px = if px_area > 0.0 {
            (area_map / px_area).round().max(1.0) as usize
        } else {
            work_mask.area()
        };
        // Crop mask to this polygon's own connected component so overlapping bboxes
        // from sibling components never overwrite each other in `write_masks_raster`.
        let cropped_mask = if let Some(ref labels) = comp_labels {
            raw_poly
                .bounding_rect()
                .and_then(|rect| {
                    polygon_pixel_box(rect, &work_gt, work_mask.width(), work_mask.height())
                })
                .map(|b| cropped_mask_for_component(&work_mask, labels, &work_gt, b, &raw_poly))
                .unwrap_or_else(|| full_cropped.clone())
        } else {
            full_cropped.clone()
        };
        out.push(ScoredPolygon {
            polygon: poly,
            score: mask.score(),
            stability_score: mask.stability_score(),
            area_px,
            tile_id,
            cropped_mask,
        });
    }
    Ok(out)
}

fn label_connected_components(mask: &Mask, eight_connected: bool) -> Vec<u32> {
    let w = mask.width();
    let h = mask.height();
    let mut labels = vec![0u32; w * h];
    let mut next_label = 0u32;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let dirs_4: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let dirs_8: [(isize, isize); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let dirs: &[(isize, isize)] = if eight_connected { &dirs_8 } else { &dirs_4 };

    for r in 0..h {
        for c in 0..w {
            let idx = r * w + c;
            if !mask.data()[idx] || labels[idx] != 0 {
                continue;
            }
            next_label += 1;
            labels[idx] = next_label;
            stack.push((c, r));
            while let Some((cc, cr)) = stack.pop() {
                for &(dc, dr) in dirs {
                    let nc = cc as isize + dc;
                    let nr = cr as isize + dr;
                    if nc < 0 || nr < 0 || nc >= w as isize || nr >= h as isize {
                        continue;
                    }
                    let (nu, nru) = (nc as usize, nr as usize);
                    let nidx = nru * w + nu;
                    if mask.data()[nidx] && labels[nidx] == 0 {
                        labels[nidx] = next_label;
                        stack.push((nu, nru));
                    }
                }
            }
        }
    }
    labels
}

fn cropped_mask_for_component(
    mask: &Mask,
    labels: &[u32],
    gt: &GeoTransform,
    bbox: PixelBox,
    component_poly: &Polygon<f64>,
) -> CroppedMask {
    let w = mask.width();
    // Locate this polygon's component label via a single interior point check, falling
    // back to scanning the first pixel inside `component_poly` if needed.
    let target_label = component_poly
        .interior_point()
        .and_then(|pt| gt.map_to_pixel(pt.x(), pt.y()).ok())
        .and_then(|(c, r)| {
            if c >= 0.0 && r >= 0.0 && (c as usize) < w && (r as usize) < mask.height() {
                let lbl = labels[r as usize * w + c as usize];
                (lbl != 0).then_some(lbl)
            } else {
                None
            }
        })
        .or_else(|| {
            for r in bbox.row_min..bbox.row_max.min(mask.height()) {
                for c in bbox.col_min..bbox.col_max.min(w) {
                    let lbl = labels[r * w + c];
                    if lbl != 0 {
                        let (mx, my) = gt.pixel_to_map(c as f64 + 0.5, r as f64 + 0.5);
                        if component_poly.contains(&Point::new(mx, my)) {
                            return Some(lbl);
                        }
                    }
                }
            }
            None
        });

    let mut cropped = CroppedMask::from_mask_box(mask, gt, bbox);
    if let Some(lbl) = target_label {
        for r in 0..cropped.height {
            let src_row = (bbox.row_min + r) * w;
            for c in 0..cropped.width {
                let idx = r * cropped.width + c;
                if cropped.data[idx] && labels[src_row + bbox.col_min + c] != lbl {
                    cropped.data[idx] = false;
                }
            }
        }
    }
    cropped
}

fn polygon_pixel_box(
    rect: geo::Rect<f64>,
    transform: &GeoTransform,
    width: usize,
    height: usize,
) -> Option<PixelBox> {
    let min = rect.min();
    let max = rect.max();
    let mut c0 = f64::INFINITY;
    let mut r0 = f64::INFINITY;
    let mut c1 = f64::NEG_INFINITY;
    let mut r1 = f64::NEG_INFINITY;
    for (x, y) in [
        (min.x, min.y),
        (max.x, min.y),
        (max.x, max.y),
        (min.x, max.y),
    ] {
        let (c, r) = transform.map_to_pixel(x, y).ok()?;
        c0 = c0.min(c);
        r0 = r0.min(r);
        c1 = c1.max(c);
        r1 = r1.max(r);
    }
    let col_min = (c0.floor() as isize).clamp(0, width as isize) as usize;
    let row_min = (r0.floor() as isize).clamp(0, height as isize) as usize;
    let col_max = (c1.ceil() as isize).clamp(0, width as isize) as usize;
    let row_max = (r1.ceil() as isize).clamp(0, height as isize) as usize;
    if col_max > col_min && row_max > row_min {
        Some(PixelBox {
            col_min,
            row_min,
            col_max,
            row_max,
        })
    } else {
        None
    }
}

/// Deduplicates polygons produced across overlapping tiles in map space.
///
/// Sorts candidates by descending score and drops lower-scoring polygons whose
/// IoU exceeds `iou_thresh`, or whose area is at least half the existing
/// polygon's area while `>= 85%` contained within it (handling slightly clipped
/// copies of the same object without suppressing smaller distinct objects inside
/// a larger region).
pub(crate) fn deduplicate_polygons(
    mut polys: Vec<ScoredPolygon>,
    iou_thresh: f64,
) -> Vec<ScoredPolygon> {
    if polys.len() <= 1 || iou_thresh >= 1.0 {
        return polys;
    }
    polys.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<(ScoredPolygon, geo::Rect<f64>, f64)> = Vec::new();
    for cand in polys {
        let Some(cand_rect) = cand.polygon.bounding_rect() else {
            continue;
        };
        let cand_area = cand.polygon.unsigned_area();
        if cand_area <= 0.0 {
            continue;
        }
        let duplicate = kept.iter().any(|(existing, ex_rect, ex_area)| {
            if cand.tile_id == existing.tile_id {
                return false;
            }
            if !rects_intersect(cand_rect, *ex_rect) {
                return false;
            }
            let inter = cand.polygon.intersection(&existing.polygon);
            let inter_area = inter.unsigned_area();
            if inter_area <= 0.0 {
                return false;
            }
            let union_area = cand_area + *ex_area - inter_area;
            let iou = if union_area > 0.0 {
                inter_area / union_area
            } else {
                0.0
            };
            let min_area = cand_area.min(*ex_area);
            let max_area = cand_area.max(*ex_area);
            let area_ratio = if max_area > 0.0 {
                min_area / max_area
            } else {
                0.0
            };
            let containment = if min_area > 0.0 {
                inter_area / min_area
            } else {
                0.0
            };
            iou >= iou_thresh || (area_ratio >= 0.5 && containment >= 0.85)
        });
        if !duplicate {
            kept.push((cand, cand_rect, cand_area));
        }
    }
    kept.into_iter().map(|(p, _, _)| p).collect()
}

/// Builds a georeferenced `terrio` [`Layer`] and matching ordered [`CroppedMask`]
/// list from deduplicated polygons so vector `mask_id` (`1..=N`) matches the
/// instance-ID GeoTIFF pixel values 1-to-1.
pub(crate) fn build_layer_and_masks(
    polys: Vec<ScoredPolygon>,
    src_crs: &SpatialRef,
    opts: &VectorizeOptions,
) -> Result<(Layer, Vec<CroppedMask>)> {
    let mut layer = Layer::new(&opts.layer_name).with_geom_type(GeometryType::Polygon);
    if !src_crs.is_unknown() {
        src_crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("mask_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("score", FieldType::Float).not_null());
    layer.add_field(FieldDef::new("stability_score", FieldType::Float));
    layer.add_field(FieldDef::new("area_px", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("area_map", FieldType::Float).not_null());

    let mut masks = Vec::with_capacity(polys.len());
    for (idx, item) in polys.into_iter().enumerate() {
        let area_map = item.polygon.unsigned_area();
        let geom = geo_polygon_to_terrio(&item.polygon);
        let mut feat = Feature::new();
        feat.fid = (idx + 1) as u64;
        feat.geometry = Some(geom);
        feat.attributes = vec![
            FieldValue::Integer((idx + 1) as i64),
            FieldValue::Float(f64::from(item.score)),
            match item.stability_score {
                Some(s) => FieldValue::Float(f64::from(s)),
                None => FieldValue::Null,
            },
            FieldValue::Integer(item.area_px as i64),
            FieldValue::Float(area_map),
        ];
        layer.push(feat);
        masks.push(item.cropped_mask);
    }

    if let Some(ref target_crs) = opts.dst_crs
        && !target_crs.is_unknown()
    {
        if src_crs.is_unknown() {
            return Err(GeoAiError::InvalidInput(
                "cannot reproject output to dst_crs because the source raster CRS is unknown"
                    .into(),
            ));
        }
        if !src_crs.same_as(target_crs) {
            layer = terrio::vector::reproject_layer(&layer, target_crs)?;
        }
    }

    Ok((layer, masks))
}

/// Converts a slice of `(Mask, GeoTransform)` pairs directly into a georeferenced
/// `terrio` [`Layer`].
///
/// # Errors
///
/// Returns an error when polygonization or CRS reprojection fails.
pub fn masks_to_layer(
    masks: &[(Mask, GeoTransform)],
    crs: &SpatialRef,
    opts: &VectorizeOptions,
) -> Result<Layer> {
    let mut polys = Vec::new();
    for (tile_id, (mask, gt)) in masks.iter().enumerate() {
        polys.extend(extract_mask_polygons(mask, gt, crs, None, tile_id, opts)?);
    }
    let polys = deduplicate_polygons(polys, opts.cross_tile_iou_thresh);
    let (layer, _) = build_layer_and_masks(polys, crs, opts)?;
    Ok(layer)
}

/// Converts deduplicated detection masks paired with `(Mask, GeoTransform, class_id, label)`
/// into a polygon [`Layer`] (including `mask_id`, `class_id`, `label`, `score`, `area_px`,
/// `area_map`) and matching 1-to-1 [`CroppedMask`]s without cross-suppressing overlapping
/// same-tile detections.
///
/// # Errors
///
/// Returns an error when polygonization or CRS reprojection fails.
pub fn detections_to_layer_and_masks(
    items: &[(Mask, GeoTransform, usize, String)],
    crs: &SpatialRef,
    opts: &VectorizeOptions,
) -> Result<(Layer, Vec<CroppedMask>)> {
    let mut layer = Layer::new(&opts.layer_name).with_geom_type(GeometryType::Polygon);
    if !crs.is_unknown() {
        crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("mask_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("class_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("label", FieldType::Text));
    layer.add_field(FieldDef::new("score", FieldType::Float).not_null());
    layer.add_field(FieldDef::new("stability_score", FieldType::Float));
    layer.add_field(FieldDef::new("area_px", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("area_map", FieldType::Float).not_null());

    let mut masks = Vec::with_capacity(items.len());
    let mut fid = 0u64;
    for (mask, gt, class_id, label) in items {
        let extracted = extract_mask_polygons(mask, gt, crs, None, 0, opts)?;
        for sp in extracted {
            fid += 1;
            let area_map = sp.polygon.unsigned_area();
            let mut feat = Feature::new();
            feat.fid = fid;
            feat.geometry = Some(geo_polygon_to_terrio(&sp.polygon));
            feat.attributes = vec![
                FieldValue::Integer(fid as i64),
                FieldValue::Integer(*class_id as i64),
                FieldValue::Text(label.clone()),
                FieldValue::Float(f64::from(sp.score)),
                match sp.stability_score {
                    Some(s) => FieldValue::Float(f64::from(s)),
                    None => FieldValue::Null,
                },
                FieldValue::Integer(sp.area_px as i64),
                FieldValue::Float(area_map),
            ];
            layer.push(feat);
            masks.push(sp.cropped_mask);
        }
    }

    if let Some(ref target_crs) = opts.dst_crs
        && !target_crs.is_unknown()
    {
        if crs.is_unknown() {
            return Err(GeoAiError::InvalidInput(
                "cannot reproject output to dst_crs because the source raster CRS is unknown"
                    .into(),
            ));
        }
        if !target_crs.same_as(crs) {
            layer = terrio::vector::reproject_layer(&layer, target_crs)?;
        }
    }

    Ok((layer, masks))
}

/// Writes instance-ID masks (`0` = background, `1..=N` = `mask_id`) to a
/// georeferenced GeoTIFF aligned to the source raster grid.
///
/// # Errors
///
/// Returns [`GeoAiError::InvalidInput`] if the output raster exceeds the
/// bounded allocation limit (`256M` pixels / `1 GiB`), or an error if
/// transforms cannot be inverted or writing fails.
pub fn write_masks_raster(
    masks: &[CroppedMask],
    raster_width: usize,
    raster_height: usize,
    raster_gt: &GeoTransform,
    crs: &SpatialRef,
    path: &str,
) -> Result<()> {
    let total_pixels = raster_width
        .checked_mul(raster_height)
        .filter(|&n| n <= MAX_MASK_RASTER_PIXELS)
        .ok_or_else(|| {
            GeoAiError::InvalidInput(format!(
                "mask GeoTIFF export for {raster_width} x {raster_height} exceeds the {MAX_MASK_RASTER_PIXELS}-pixel memory limit; export to a vector format (.gpkg/.geojson) or use --overview / --aoi"
            ))
        })?;
    let mut buf = vec![0u32; total_pixels];
    for (idx, mask) in masks.iter().enumerate() {
        let label = (idx + 1) as u32;
        let (origin_x, origin_y) = mask.transform.pixel_to_map(0.0, 0.0);
        let (col_off_f, row_off_f) = raster_gt.map_to_pixel(origin_x, origin_y)?;
        let col_off = col_off_f.round() as isize;
        let row_off = row_off_f.round() as isize;

        for r in 0..mask.height {
            let dst_r = row_off + r as isize;
            if dst_r < 0 || dst_r >= raster_height as isize {
                continue;
            }
            let dst_row_start = dst_r as usize * raster_width;
            for c in 0..mask.width {
                if !mask.get(c, r) {
                    continue;
                }
                let dst_c = col_off + c as isize;
                if dst_c < 0 || dst_c >= raster_width as isize {
                    continue;
                }
                let slot = dst_row_start + dst_c as usize;
                if buf[slot] == 0 {
                    buf[slot] = label;
                }
            }
        }
    }

    let (min_x, min_y, _, _) = raster_gt.bounds(raster_width, raster_height);
    let cell_x = raster_gt.0[1].hypot(raster_gt.0[4]).max(f64::EPSILON);
    let cell_y = raster_gt.0[2].hypot(raster_gt.0[5]).max(f64::EPSILON);

    let raster = Raster {
        cols: raster_width,
        rows: raster_height,
        bands: 1,
        x_min: min_x,
        y_min: min_y,
        cell_size_x: cell_x,
        cell_size_y: cell_y,
        nodata: 0.0,
        data_type: DataType::U32,
        crs: crs.to_crs_info(),
        metadata: Vec::new(),
        data: RasterData::U32(buf),
    };
    let mut ds = RasterDataset::new(raster, true);
    ds.set_geo_transform(raster_gt.0);
    terrio::write_raster_dataset(&ds, path, &RasterWriteOptions::default())?;
    Ok(())
}

fn rects_intersect(a: geo::Rect<f64>, b: geo::Rect<f64>) -> bool {
    a.min().x <= b.max().x
        && a.max().x >= b.min().x
        && a.min().y <= b.max().y
        && a.max().y >= b.min().y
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
    use geo::polygon;

    fn dummy_cropped() -> CroppedMask {
        CroppedMask {
            width: 1,
            height: 1,
            data: vec![true],
            transform: GeoTransform::north_up(0.0, 1.0, 1.0, 1.0),
        }
    }

    #[test]
    fn dedup_preserves_small_object_inside_large_region() {
        let large = ScoredPolygon {
            polygon: polygon![
                (x: 0.0, y: 0.0), (x: 100.0, y: 0.0), (x: 100.0, y: 100.0), (x: 0.0, y: 100.0), (x: 0.0, y: 0.0)
            ],
            score: 0.95,
            stability_score: Some(0.95),
            area_px: 10_000,
            tile_id: 0,
            cropped_mask: dummy_cropped(),
        };
        let small_inside = ScoredPolygon {
            polygon: polygon![
                (x: 40.0, y: 40.0), (x: 50.0, y: 40.0), (x: 50.0, y: 50.0), (x: 40.0, y: 50.0), (x: 40.0, y: 40.0)
            ],
            score: 0.90,
            stability_score: Some(0.95),
            area_px: 100,
            tile_id: 1,
            cropped_mask: dummy_cropped(),
        };
        let kept = deduplicate_polygons(vec![large, small_inside], 0.5);
        assert_eq!(kept.len(), 2);
    }

    #[test]
    fn multi_component_mask_sets_per_polygon_area_px() {
        let gt = GeoTransform::north_up(0.0, 10.0, 1.0, 1.0);
        let crs = SpatialRef::from_epsg(32610).unwrap();
        let mut data = vec![false; 10 * 10];
        // Blob A: 2x2 = 4 px
        for r in 1..3 {
            for c in 1..3 {
                data[r * 10 + c] = true;
            }
        }
        // Blob B: 3x3 = 9 px
        for r in 5..8 {
            for c in 5..8 {
                data[r * 10 + c] = true;
            }
        }
        let mask = Mask::new(10, 10, data, 0.95).unwrap();
        let polys =
            extract_mask_polygons(&mask, &gt, &crs, None, 0, &VectorizeOptions::default()).unwrap();
        let mut areas: Vec<usize> = polys.iter().map(|p| p.area_px).collect();
        areas.sort_unstable();
        assert_eq!(areas, vec![4, 9]);
    }

    #[test]
    fn overlapping_sibling_bboxes_keep_distinct_cropped_masks_in_raster() {
        let dir = tempfile::tempdir().unwrap();
        let out_tif = dir.path().join("masks.tif");
        let gt = GeoTransform::north_up(0.0, 10.0, 1.0, 1.0);
        let crs = SpatialRef::from_epsg(32610).unwrap();
        // L-shaped component wrapping around an enclosed 2x2 sibling blob so their
        // bounding boxes overlap completely.
        let mut data = vec![false; 10 * 10];
        for r in 1..8 {
            data[r * 10 + 1] = true;
            data[r * 10 + 2] = true;
        }
        for c in 1..8 {
            data[6 * 10 + c] = true;
            data[7 * 10 + c] = true;
        }
        // Enclosed sibling blob at rows 2..4, cols 4..6 (strictly inside L's bbox 1..8 x 1..8).
        for r in 2..4 {
            for c in 4..6 {
                data[r * 10 + c] = true;
            }
        }
        let mask = Mask::new(10, 10, data, 0.95).unwrap();
        let polys =
            extract_mask_polygons(&mask, &gt, &crs, None, 0, &VectorizeOptions::default()).unwrap();
        assert_eq!(polys.len(), 2);
        let (_, cropped_masks) =
            build_layer_and_masks(polys, &crs, &VectorizeOptions::default()).unwrap();
        assert_eq!(cropped_masks.len(), 2);

        write_masks_raster(&cropped_masks, 10, 10, &gt, &crs, out_tif.to_str().unwrap()).unwrap();
        let reopened = terrio::open_raster(out_tif.to_str().unwrap()).unwrap();
        let vals = reopened.raster.band_to_vec_f64(0);
        // Both mask_id 1 and mask_id 2 must be present at their respective pixels.
        let l_val = vals[11] as u32;
        let blob_val = vals[24] as u32;
        assert!(l_val == 1 || l_val == 2);
        assert!(blob_val == 1 || blob_val == 2);
        assert_ne!(l_val, blob_val);
    }

    #[test]
    fn dst_crs_on_unknown_source_crs_returns_error() {
        let gt = GeoTransform::north_up(0.0, 10.0, 1.0, 1.0);
        let unknown = SpatialRef::default();
        let mut data = vec![false; 10 * 10];
        for r in 2..5 {
            for c in 2..5 {
                data[r * 10 + c] = true;
            }
        }
        let mask = Mask::new(10, 10, data, 0.9).unwrap();
        let opts = VectorizeOptions {
            dst_crs: Some(SpatialRef::from_epsg(4326).unwrap()),
            ..VectorizeOptions::default()
        };
        let err = masks_to_layer(&[(mask.clone(), gt)], &unknown, &opts).unwrap_err();
        assert!(err.to_string().contains("unknown"));
        let err2 =
            detections_to_layer_and_masks(&[(mask, gt, 0, "building".into())], &unknown, &opts)
                .unwrap_err();
        assert!(err2.to_string().contains("unknown"));
    }
}
