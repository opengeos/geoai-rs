use geo::{Area, BooleanOps, BoundingRect, Coord as GeoCoord, LineString, Polygon, Simplify};
use geoai_core::{GeoTransform, Mask};
use terrio::crs::SpatialRef;
use terrio::ops::polygonize::{PolygonizeOptions, polygonize};
use terrio::ops::sieve::{SieveMask, SieveOptions, sieve};
use terrio::raster::{DataType, Raster, RasterData};
use terrio::{
    Feature, FieldDef, FieldType, FieldValue, Geometry, GeometryType, Layer, RasterDataset,
    RasterWriteOptions,
};

use crate::Result;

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

/// A polygon extracted from one mask along with its model quality attributes.
#[derive(Debug, Clone)]
pub(crate) struct ScoredPolygon {
    pub polygon: Polygon<f64>,
    pub score: f32,
    pub stability_score: Option<f32>,
    pub area_px: usize,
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
pub(crate) fn extract_mask_polygons(
    mask: &Mask,
    transform: &GeoTransform,
    crs: &SpatialRef,
    opts: &VectorizeOptions,
) -> Result<Vec<ScoredPolygon>> {
    if mask.area() == 0 {
        return Ok(Vec::new());
    }

    let mut ds = mask_to_raster_dataset(mask, transform, crs);
    if opts.sieve_threshold > 1 {
        let sieve_opts = SieveOptions {
            band: 1,
            threshold: opts.sieve_threshold,
            eight_connected: opts.eight_connected,
            mask: SieveMask::None,
        };
        ds = sieve(&ds, &sieve_opts)?;
    }

    let poly_opts = PolygonizeOptions {
        band: 0,
        field_name: "DN".into(),
        layer_name: opts.layer_name.clone(),
        connectedness8: opts.eight_connected,
        ignore_nodata: false,
        mask: None,
    };
    let raw_layer = polygonize(&ds, &poly_opts)?;

    let mut out = Vec::new();
    for feat in raw_layer.features {
        let Some(geom) = feat.geometry else {
            continue;
        };
        let polys = terrio_geom_to_geo_polygons(&geom);
        for mut poly in polys {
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
            out.push(ScoredPolygon {
                polygon: poly,
                score: mask.score(),
                stability_score: mask.stability_score(),
                area_px: mask.area(),
            });
        }
    }
    Ok(out)
}

/// Deduplicates polygons produced across overlapping tiles in map space.
///
/// Sorts candidates by descending score and drops lower-scoring polygons whose
/// overlap (`intersection_area / min(area_a, area_b)`) or IoU exceeds `iou_thresh`.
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
            let containment = if min_area > 0.0 {
                inter_area / min_area
            } else {
                0.0
            };
            iou >= iou_thresh || containment >= 0.85
        });
        if !duplicate {
            kept.push((cand, cand_rect, cand_area));
        }
    }
    kept.into_iter().map(|(p, _, _)| p).collect()
}

/// Builds a georeferenced `terrio` [`Layer`] from extracted polygons, applying
/// optional destination CRS reprojection.
pub(crate) fn build_layer(
    polys: Vec<ScoredPolygon>,
    src_crs: &SpatialRef,
    opts: &VectorizeOptions,
) -> Result<Layer> {
    let mut layer = Layer::new(&opts.layer_name).with_geom_type(GeometryType::Polygon);
    if !src_crs.is_unknown() {
        src_crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("mask_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("score", FieldType::Float).not_null());
    layer.add_field(FieldDef::new("stability_score", FieldType::Float));
    layer.add_field(FieldDef::new("area_px", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("area_map", FieldType::Float).not_null());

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
    }

    if let Some(ref target_crs) = opts.dst_crs
        && !src_crs.is_unknown()
        && !target_crs.is_unknown()
        && !src_crs.same_as(target_crs)
    {
        layer = terrio::vector::reproject_layer(&layer, target_crs)?;
    }

    Ok(layer)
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
    for (mask, gt) in masks {
        polys.extend(extract_mask_polygons(mask, gt, crs, opts)?);
    }
    let polys = deduplicate_polygons(polys, opts.cross_tile_iou_thresh);
    build_layer(polys, crs, opts)
}

/// Writes instance-ID masks (`0` = background, `1..=N` = mask ID) to a
/// georeferenced GeoTIFF aligned to the source raster grid.
///
/// # Errors
///
/// Returns an error if transforms cannot be inverted or writing fails.
pub fn write_masks_raster(
    masks: &[(Mask, GeoTransform)],
    raster_width: usize,
    raster_height: usize,
    raster_gt: &GeoTransform,
    crs: &SpatialRef,
    path: &str,
) -> Result<()> {
    let mut buf = vec![0u32; raster_width * raster_height];
    for (idx, (mask, tile_gt)) in masks.iter().enumerate() {
        let label = (idx + 1) as u32;
        let (origin_x, origin_y) = tile_gt.pixel_to_map(0.0, 0.0);
        let (col_off_f, row_off_f) = raster_gt.map_to_pixel(origin_x, origin_y)?;
        let col_off = col_off_f.round() as isize;
        let row_off = row_off_f.round() as isize;

        for r in 0..mask.height() {
            let dst_r = row_off + r as isize;
            if dst_r < 0 || dst_r >= raster_height as isize {
                continue;
            }
            let dst_row_start = dst_r as usize * raster_width;
            for c in 0..mask.width() {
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

fn terrio_geom_to_geo_polygons(geom: &Geometry) -> Vec<Polygon<f64>> {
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

fn geo_polygon_to_terrio(poly: &Polygon<f64>) -> Geometry {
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
