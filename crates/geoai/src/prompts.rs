use geoai_core::Prompt;
use terrio::crs::{SpatialRef, Transformer};
use terrio::{FieldValue, Geometry, VectorOpenOptions};

use crate::{GeoAiError, Result};

/// Reprojects `prompts` from `prompt_crs` to `raster_crs`.
///
/// Returns `prompts` unchanged when both spatial references match or when
/// `prompt_crs` is unknown. Returns [`GeoAiError::InvalidInput`] when an
/// explicit `prompt_crs` is provided for a raster whose CRS is unknown.
///
/// # Errors
///
/// Returns [`GeoAiError::InvalidInput`] when `prompt_crs` is known and
/// `raster_crs` is unknown, or [`GeoAiError::Terrio`] if the coordinate
/// transform cannot be built or fails on a coordinate.
pub fn reproject_prompts(
    prompts: &[Prompt],
    prompt_crs: &SpatialRef,
    raster_crs: &SpatialRef,
) -> Result<Vec<Prompt>> {
    if prompt_crs.is_unknown() {
        return Ok(prompts.to_vec());
    }
    if raster_crs.is_unknown() {
        return Err(GeoAiError::InvalidInput(
            "cannot reproject prompts from an explicit CRS onto a raster with unknown CRS".into(),
        ));
    }
    if prompt_crs.same_as(raster_crs) {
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
/// - Polygon and MultiPolygon features become foreground [`Prompt::Box`] prompts
///   using their bounding boxes. Polygons labelled as background (`foreground =
///   false` or `label = 0`) return [`GeoAiError::InvalidInput`], because SAM
///   box prompts are always positive foreground prompts.
/// - GeoJSON layers without an explicit CRS default to `EPSG:4326` per RFC 7946.
///   Non-GeoJSON layers without a declared CRS require `fallback_crs` whenever
///   `raster_crs` is known; otherwise [`GeoAiError::InvalidInput`] is returned.
///
/// # Errors
///
/// Returns an error if the file cannot be read, contains no usable prompts,
/// contains a background-labelled polygon, lacks CRS metadata for a
/// georeferenced raster, or CRS transformation fails.
pub fn load_prompts_from_vector(
    path: &str,
    raster_crs: &SpatialRef,
    fallback_crs: Option<&SpatialRef>,
) -> Result<Vec<Prompt>> {
    let ds = terrio::open_vector(path, &VectorOpenOptions::default())?;
    let mut all_prompts = Vec::new();
    let has_geojson_ext = path.to_ascii_lowercase().ends_with(".geojson")
        || path.to_ascii_lowercase().ends_with(".json");
    let parsed_json = if has_geojson_ext || starts_with_json_object(path) {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok())
    } else {
        None
    };
    let is_geojson = has_geojson_ext
        || parsed_json
            .as_ref()
            .and_then(|v| v.get("type").and_then(serde_json::Value::as_str))
            .is_some_and(|t| {
                matches!(
                    t,
                    "FeatureCollection"
                        | "Feature"
                        | "Point"
                        | "MultiPoint"
                        | "LineString"
                        | "MultiLineString"
                        | "Polygon"
                        | "MultiPolygon"
                        | "GeometryCollection"
                )
            });
    let geojson_has_declared_crs = if is_geojson {
        parsed_json
            .as_ref()
            .and_then(|v| v.get("crs"))
            .is_some_and(|c| !c.is_null())
    } else {
        false
    };

    for layer in &ds.layers {
        let layer_crs = SpatialRef::from_layer(layer);
        // Terrio assigns EPSG:4326 implicitly to GeoJSON files without a "crs" member;
        // honour an explicit `fallback_crs` in that case instead of overriding it.
        let src_crs = if is_geojson && !geojson_has_declared_crs {
            match fallback_crs {
                Some(fb) => fb.clone(),
                None => SpatialRef::from_epsg(4326)?,
            }
        } else if !layer_crs.is_unknown() {
            layer_crs
        } else if let Some(fb) = fallback_crs {
            fb.clone()
        } else if raster_crs.is_unknown() {
            raster_crs.clone()
        } else {
            return Err(GeoAiError::InvalidInput(format!(
                "prompt layer '{}' in '{path}' has no declared CRS; supply --prompt-crs",
                layer.name
            )));
        };

        let fg_idx = layer.schema.field_index("foreground");
        let label_idx = layer.schema.field_index("label");

        let mut layer_prompts = Vec::new();
        for feature in &layer.features {
            let fg_val = fg_idx
                .and_then(|idx| feature.attributes.get(idx))
                .filter(|v| !matches!(v, FieldValue::Null));
            let label_val = label_idx
                .and_then(|idx| feature.attributes.get(idx))
                .filter(|v| !matches!(v, FieldValue::Null));
            let foreground = fg_val.or(label_val).map(is_foreground_attr).unwrap_or(true);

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
                Geometry::Polygon { .. } => {
                    if !foreground {
                        return Err(GeoAiError::InvalidInput(format!(
                            "polygon feature {} in '{path}' is labelled as background, but SAM box prompts are foreground only",
                            feature.fid
                        )));
                    }
                    if let Some(bbox) = geom.bbox() {
                        layer_prompts.push(Prompt::Box {
                            x0: bbox.min_x,
                            y0: bbox.min_y,
                            x1: bbox.max_x,
                            y1: bbox.max_y,
                        });
                    }
                }
                Geometry::MultiPolygon(parts) => {
                    if !foreground {
                        return Err(GeoAiError::InvalidInput(format!(
                            "polygon feature {} in '{path}' is labelled as background, but SAM box prompts are foreground only",
                            feature.fid
                        )));
                    }
                    for (exterior, _) in parts {
                        if !exterior.0.is_empty() {
                            let mut min_x = f64::INFINITY;
                            let mut min_y = f64::INFINITY;
                            let mut max_x = f64::NEG_INFINITY;
                            let mut max_y = f64::NEG_INFINITY;
                            for c in &exterior.0 {
                                min_x = min_x.min(c.x);
                                min_y = min_y.min(c.y);
                                max_x = max_x.max(c.x);
                                max_y = max_y.max(c.y);
                            }
                            if min_x.is_finite() && max_x.is_finite() {
                                layer_prompts.push(Prompt::Box {
                                    x0: min_x,
                                    y0: min_y,
                                    x1: max_x,
                                    y1: max_y,
                                });
                            }
                        }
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

fn starts_with_json_object(path: &str) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64];
    let Ok(n) = file.read(&mut buf) else {
        return false;
    };
    let slice = buf[..n].strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&buf[..n]);
    slice
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b == b'{')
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

#[cfg(test)]
mod tests {
    use super::*;
    use terrio::{Feature, FieldDef, FieldType, GeometryType, Layer, VectorWriteOptions};

    #[test]
    fn background_polygon_prompt_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bg_box.geojson");
        let geojson = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": { "foreground": false },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]
                }
            }]
        }"#;
        std::fs::write(&path, geojson).unwrap();
        let crs = SpatialRef::from_epsg(4326).unwrap();
        let err = load_prompts_from_vector(path.to_str().unwrap(), &crs, None).unwrap_err();
        assert!(matches!(err, GeoAiError::InvalidInput(_)));
    }

    #[test]
    fn non_geojson_without_crs_is_rejected_when_raster_has_crs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("no_crs.gpkg");
        let mut layer = Layer::new("pts").with_geom_type(GeometryType::Point);
        layer.add_field(FieldDef::new("id", FieldType::Integer));
        let mut feat = Feature::new();
        feat.fid = 1;
        feat.geometry = Some(Geometry::point(10.0, 20.0));
        feat.attributes = vec![FieldValue::Integer(1)];
        layer.push(feat);
        terrio::write_vector(
            &[layer],
            path.to_str().unwrap(),
            &VectorWriteOptions::default(),
        )
        .unwrap();

        let raster_crs = SpatialRef::from_epsg(32610).unwrap();
        let err = load_prompts_from_vector(path.to_str().unwrap(), &raster_crs, None).unwrap_err();
        assert!(matches!(err, GeoAiError::InvalidInput(_)));

        // Supplying fallback_crs succeeds.
        let prompts =
            load_prompts_from_vector(path.to_str().unwrap(), &raster_crs, Some(&raster_crs))
                .unwrap();
        assert_eq!(prompts.len(), 1);
    }
}
