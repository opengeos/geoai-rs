use geoai_core::Prompt;
use terrio::crs::{SpatialRef, Transformer};
use terrio::{FieldValue, Geometry, VectorOpenOptions};

use crate::{GeoAiError, Result};

/// Reprojects `prompts` from `prompt_crs` to `raster_crs`.
///
/// Returns `prompts` unchanged if both spatial references are identical or
/// unknown.
///
/// # Errors
///
/// Returns [`GeoAiError::Terrio`] if the coordinate transform cannot be built
/// or fails on a coordinate.
pub fn reproject_prompts(
    prompts: &[Prompt],
    prompt_crs: &SpatialRef,
    raster_crs: &SpatialRef,
) -> Result<Vec<Prompt>> {
    if prompt_crs.is_unknown() || raster_crs.is_unknown() || prompt_crs.same_as(raster_crs) {
        return Ok(prompts.to_vec());
    }
    let transformer = Transformer::new(prompt_crs, raster_crs)?;
    let mut out = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        match *prompt {
            Prompt::Point { x, y, foreground } => {
                let (rx, ry) = transformer.transform(x, y)?;
                out.push(Prompt::Point {
                    x: rx,
                    y: ry,
                    foreground,
                });
            }
            Prompt::Box { x0, y0, x1, y1 } => {
                let (min_x, min_y, max_x, max_y) = transformer.transform_bounds((
                    x0.min(x1),
                    y0.min(y1),
                    x0.max(x1),
                    y0.max(y1),
                ))?;
                out.push(Prompt::Box {
                    x0: min_x,
                    y0: min_y,
                    x1: max_x,
                    y1: max_y,
                });
            }
        }
    }
    Ok(out)
}

/// Loads point and box prompts from a vector file (GeoJSON, GeoPackage,
/// Shapefile, FlatGeobuf, GeoParquet) via `terrio::open_vector`, reprojecting
/// them into `raster_crs`.
///
/// - Point and MultiPoint features become [`Prompt::Point`]. A feature with a
///   `foreground` or `label` attribute set to `false` or `0` becomes a
///   background prompt; all others are foreground prompts.
/// - Polygon and MultiPolygon features become [`Prompt::Box`] using their
///   bounding boxes.
///
/// # Errors
///
/// Returns an error if the file cannot be read, contains no usable prompts, or
/// CRS transformation fails.
pub fn load_prompts_from_vector(
    path: &str,
    raster_crs: &SpatialRef,
    fallback_crs: Option<&SpatialRef>,
) -> Result<Vec<Prompt>> {
    let ds = terrio::open_vector(path, &VectorOpenOptions::default())?;
    let mut all_prompts = Vec::new();

    for layer in &ds.layers {
        let layer_crs = SpatialRef::from_layer(layer);
        let src_crs = if !layer_crs.is_unknown() {
            layer_crs
        } else if let Some(fb) = fallback_crs {
            fb.clone()
        } else {
            // GeoJSON defaults to EPSG:4326 per RFC 7946 when no CRS is declared.
            if path.to_ascii_lowercase().ends_with(".geojson")
                || path.to_ascii_lowercase().ends_with(".json")
            {
                SpatialRef::from_epsg(4326)?
            } else {
                raster_crs.clone()
            }
        };

        let fg_idx = layer
            .schema
            .field_index("foreground")
            .or_else(|| layer.schema.field_index("label"));

        let mut layer_prompts = Vec::new();
        for feature in &layer.features {
            let foreground = fg_idx
                .and_then(|idx| feature.attributes.get(idx))
                .map(is_foreground_attr)
                .unwrap_or(true);

            let Some(geom) = &feature.geometry else {
                continue;
            };
            match geom {
                Geometry::Point(c) => {
                    layer_prompts.push(Prompt::Point {
                        x: c.x,
                        y: c.y,
                        foreground,
                    });
                }
                Geometry::MultiPoint(cs) => {
                    for c in cs {
                        layer_prompts.push(Prompt::Point {
                            x: c.x,
                            y: c.y,
                            foreground,
                        });
                    }
                }
                Geometry::Polygon { .. } | Geometry::MultiPolygon(_) => {
                    if let Some(bbox) = geom.bbox() {
                        layer_prompts.push(Prompt::Box {
                            x0: bbox.min_x,
                            y0: bbox.min_y,
                            x1: bbox.max_x,
                            y1: bbox.max_y,
                        });
                    }
                }
                _ => {}
            }
        }

        let projected = reproject_prompts(&layer_prompts, &src_crs, raster_crs)?;
        all_prompts.extend(projected);
    }

    if all_prompts.is_empty() {
        return Err(GeoAiError::InvalidInput(format!(
            "no point or polygon prompts found in '{path}'"
        )));
    }
    Ok(all_prompts)
}

fn is_foreground_attr(val: &FieldValue) -> bool {
    match val {
        FieldValue::Boolean(b) => *b,
        FieldValue::Integer(i) => *i != 0,
        FieldValue::Float(f) => *f != 0.0,
        FieldValue::Text(s) => !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "bg" | "background"
        ),
        _ => true,
    }
}
