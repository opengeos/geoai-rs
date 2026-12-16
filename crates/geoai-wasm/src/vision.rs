use std::collections::BTreeMap;

use geo::Area;
use geoai_core::{GeoTransform, ImageEmbedder, ImageTile, Mask, SemanticMap, SemanticSegmenter};
use serde::Deserialize;
use serde_json::{Value, json};
use terrio::crs::SpatialRef;
use terrio::ops::polygonize::{PolygonizeOptions, polygonize};
use terrio::raster::{DataType, Raster, RasterData};
use terrio::{
    Feature, FieldDef, FieldType, FieldValue, GeometryType, Layer, RasterDataset,
    VectorWriteOptions,
};

use crate::session::{decode_cog_bytes_to_rgb, geo_polygon_to_terrio, terrio_geom_to_geo_polygons};

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(BASE64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[(n & 0x3f) as usize] as char);
    }
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        out.push(BASE64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        out.push(BASE64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

/// Decodes an in-memory GeoTIFF / COG and returns a downsampled RGBA preview (`rgba_base64`)
/// fitting within `max_size x max_size` pixels together with raster metadata (`info`).
///
/// NoData pixels are encoded with `alpha = 0` so browser `<canvas>` or MapLibre image overlays
/// render transparent borders cleanly.
pub fn preview_cog_bytes(
    tif_bytes: Vec<u8>,
    max_size: usize,
    bands: Option<[usize; 3]>,
) -> std::result::Result<Value, String> {
    if max_size == 0 || max_size > 2048 {
        return Err(format!("max_size ({max_size}) must be in 1..=2048"));
    }
    let decoded = decode_cog_bytes_to_rgb(tif_bytes, bands, max_size)?;
    let src_w = decoded.tile.width();
    let src_h = decoded.tile.height();
    let (dst_w, dst_h) = if src_w.max(src_h) <= max_size {
        (src_w, src_h)
    } else {
        let scale = max_size as f64 / src_w.max(src_h) as f64;
        (
            ((src_w as f64 * scale).round() as usize).clamp(1, max_size),
            ((src_h as f64 * scale).round() as usize).clamp(1, max_size),
        )
    };

    let rgb = decoded.tile.rgb();
    let mut rgba = vec![0u8; dst_w * dst_h * 4];
    if dst_w == src_w && dst_h == src_h {
        for (i, (&ok, px)) in decoded
            .valid
            .iter()
            .zip(rgb.as_chunks::<3>().0.iter())
            .enumerate()
        {
            let o = i * 4;
            rgba[o] = px[0];
            rgba[o + 1] = px[1];
            rgba[o + 2] = px[2];
            rgba[o + 3] = if ok { 255 } else { 0 };
        }
    } else {
        // Box-average each source block to avoid nearest-neighbor aliasing on downscales.
        let sx = src_w as f64 / dst_w as f64;
        let sy = src_h as f64 / dst_h as f64;
        for r in 0..dst_h {
            let sr0 = ((r as f64) * sy).floor() as usize;
            let sr1 = (((r + 1) as f64) * sy).ceil() as usize;
            let sr0 = sr0.min(src_h - 1);
            let sr1 = sr1.clamp(sr0 + 1, src_h);
            for c in 0..dst_w {
                let sc0 = ((c as f64) * sx).floor() as usize;
                let sc1 = (((c + 1) as f64) * sx).ceil() as usize;
                let sc0 = sc0.min(src_w - 1);
                let sc1 = sc1.clamp(sc0 + 1, src_w);
                let mut r_sum = 0u64;
                let mut g_sum = 0u64;
                let mut b_sum = 0u64;
                let mut count = 0u64;
                for sr in sr0..sr1 {
                    for sc in sc0..sc1 {
                        let src_idx = sr * src_w + sc;
                        if decoded.valid[src_idx] {
                            r_sum += u64::from(rgb[src_idx * 3]);
                            g_sum += u64::from(rgb[src_idx * 3 + 1]);
                            b_sum += u64::from(rgb[src_idx * 3 + 2]);
                            count += 1;
                        }
                    }
                }
                let dst_o = (r * dst_w + c) * 4;
                if let Some(n) = std::num::NonZeroU64::new(count) {
                    let half = n.get() / 2;
                    rgba[dst_o] = ((r_sum + half) / n) as u8;
                    rgba[dst_o + 1] = ((g_sum + half) / n) as u8;
                    rgba[dst_o + 2] = ((b_sum + half) / n) as u8;
                    rgba[dst_o + 3] = 255;
                }
            }
        }
    }

    Ok(json!({
        "width": dst_w,
        "height": dst_h,
        "rgba_base64": encode_base64(&rgba),
        "info": decoded.info,
    }))
}

fn default_true() -> bool {
    true
}

fn default_change_threshold() -> Option<f32> {
    Some(0.35)
}

/// JSON-deserializable options for [`SegFormerSession`].
#[derive(Debug, Clone, Deserialize)]
pub struct SegFormerOptions {
    /// Optional 1-based `[R, G, B]` band indices when decoding GeoTIFF bytes.
    pub bands: Option<[usize; 3]>,
    /// Optional background class ID excluded from polygonized GeoJSON output.
    pub background_class: Option<u16>,
    /// Optional destination CRS for output GeoJSON (for example `"EPSG:4326"`).
    pub dst_crs: Option<String>,
    /// Whether to polygonize semantic class regions into GeoJSON (default `true`).
    #[serde(default = "default_true")]
    pub polygonize: bool,
    /// Whether to include the flat row-major per-pixel class ID array in the response (default `false`).
    #[serde(default)]
    pub include_classes: bool,
}

impl Default for SegFormerOptions {
    fn default() -> Self {
        Self {
            bands: None,
            background_class: None,
            dst_crs: None,
            polygonize: true,
            include_classes: false,
        }
    }
}

/// Runtime-generic semantic segmentation session (SegFormer) for WebAssembly.
pub struct SegFormerSession<S: SemanticSegmenter> {
    segmenter: S,
}

impl<S: SemanticSegmenter> SegFormerSession<S> {
    /// Creates a new semantic segmentation session wrapping `segmenter`.
    #[must_use]
    pub fn new(segmenter: S) -> Self {
        Self { segmenter }
    }

    /// Runs semantic segmentation on an 8-bit interleaved RGB tile and returns JSON results.
    pub fn segment_tile(
        &mut self,
        rgb_bytes: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: [f64; 6],
        crs_input: Option<&str>,
        options: SegFormerOptions,
    ) -> std::result::Result<Value, String> {
        let gt = validate_geotransform(geotransform)?;
        let crs = parse_optional_crs(crs_input)?;
        let tile = ImageTile::new(width, height, rgb_bytes, gt)
            .map_err(|e| format!("invalid image tile: {e}"))?;
        let valid = vec![true; width * height];
        self.run_tile(&tile, &valid, &crs, None, options)
    }

    /// Decodes GeoTIFF/COG bytes in memory and runs semantic segmentation.
    pub fn segment_cog_bytes(
        &mut self,
        tif_bytes: Vec<u8>,
        options: SegFormerOptions,
    ) -> std::result::Result<Value, String> {
        let decoded = decode_cog_bytes_to_rgb(tif_bytes, options.bands, 2048)?;
        self.run_tile(
            &decoded.tile,
            &decoded.valid,
            &decoded.crs,
            Some(decoded.info),
            options,
        )
    }

    fn run_tile(
        &mut self,
        tile: &ImageTile,
        valid: &[bool],
        crs: &SpatialRef,
        info: Option<Value>,
        options: SegFormerOptions,
    ) -> std::result::Result<Value, String> {
        // Parse and validate dst_crs before running model inference.
        let dst_crs = match options.dst_crs.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(SpatialRef::parse(raw).map_err(|e| format!("invalid dst_crs `{raw}`: {e}"))?)
            }
            _ => None,
        };
        if let Some(ref target) = dst_crs
            && !target.is_unknown()
            && crs.is_unknown()
        {
            return Err(
                "cannot reproject classes to dst_crs because the tile CRS is unknown".into(),
            );
        }

        let map = self
            .segmenter
            .segment_semantic(tile)
            .map_err(|e| format!("semantic segmentation failed: {e}"))?;

        if map.class_ids.contains(&u16::MAX) {
            return Err(format!(
                "class ID {} is reserved as the semantic NoData sentinel",
                u16::MAX
            ));
        }

        let mut histogram: BTreeMap<u16, usize> = BTreeMap::new();
        for (&cid, &ok) in map.class_ids.iter().zip(valid.iter()) {
            if ok {
                *histogram.entry(cid).or_insert(0) += 1;
            }
        }

        let mut resp = json!({
            "width": map.width,
            "height": map.height,
            "num_classes": map.num_classes,
            "class_names": map.class_names,
            "class_histogram": histogram,
        });
        if let Some(meta) = info {
            resp["info"] = meta;
        }
        if options.include_classes {
            resp["classes"] = json!(map.class_ids);
        }
        if options.polygonize {
            let geojson_str = semantic_map_to_geojson(
                &map,
                valid,
                tile.transform(),
                crs,
                dst_crs.as_ref(),
                options.background_class,
            )?;
            let geojson_val: Value = serde_json::from_str(&geojson_str)
                .map_err(|e| format!("invalid GeoJSON output: {e}"))?;
            resp["geojson"] = geojson_val;
        }
        Ok(resp)
    }
}

/// JSON-deserializable options for [`DinoV2Session::change_detect_tiles`].
///
/// Unlike native `ChangeDetectRequest` (which defaults `threshold` to `None` because it always
/// writes a Float32 GeoTIFF), browser usage defaults `threshold` to `Some(0.35)` (matching the
/// CLI and MCP server defaults) so map overlays receive change polygons out of the box. Pass
/// `"threshold": null` to skip polygonization and return only summary statistics / `change_map`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChangeDetectOptions {
    /// Cosine-distance threshold (`0.0..=1.0`, default `Some(0.35)`) for polygonizing changed
    /// areas, or `None` (`null` in JSON) to skip polygonization.
    #[serde(default = "default_change_threshold")]
    pub threshold: Option<f32>,
    /// Optional destination CRS for output GeoJSON (for example `"EPSG:4326"`).
    pub dst_crs: Option<String>,
    /// Whether to include the flat row-major `f32` change map in the JSON response (default `false`).
    #[serde(default)]
    pub include_change_map: bool,
}

impl Default for ChangeDetectOptions {
    fn default() -> Self {
        Self {
            threshold: default_change_threshold(),
            dst_crs: None,
            include_change_map: false,
        }
    }
}

/// Runtime-generic DINOv2 embedding and change-detection session for WebAssembly.
pub struct DinoV2Session<E: ImageEmbedder> {
    embedder: E,
}

impl<E: ImageEmbedder> DinoV2Session<E> {
    /// Creates a new DINOv2 session wrapping `embedder`.
    #[must_use]
    pub fn new(embedder: E) -> Self {
        Self { embedder }
    }

    /// Computes global and dense patch embeddings for an 8-bit RGB tile.
    pub fn embed_tile(
        &mut self,
        rgb_bytes: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: [f64; 6],
    ) -> std::result::Result<Value, String> {
        let gt = validate_geotransform(geotransform)?;
        let tile = ImageTile::new(width, height, rgb_bytes, gt)
            .map_err(|e| format!("invalid image tile: {e}"))?;
        let emb = self
            .embedder
            .embed_tile(&tile)
            .map_err(|e| format!("tile embedding failed: {e}"))?;
        let patch_grid = emb.patch_grid.as_ref().map(|pg| {
            json!({
                "rows": pg.rows,
                "cols": pg.cols,
                "dim": pg.dim,
            })
        });
        Ok(json!({
            "vector": emb.vector,
            "patch_grid": patch_grid,
        }))
    }

    /// Runs dense patch-embedding change detection between two co-registered 8-bit RGB tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn change_detect_tiles(
        &mut self,
        before_rgb: Vec<u8>,
        after_rgb: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: [f64; 6],
        crs_input: Option<&str>,
        options: ChangeDetectOptions,
    ) -> std::result::Result<Value, String> {
        if let Some(thresh) = options.threshold
            && !(thresh.is_finite() && (0.0..=1.0).contains(&thresh))
        {
            return Err(format!(
                "threshold must be finite and within 0.0..=1.0, got {thresh}"
            ));
        }
        let gt = validate_geotransform(geotransform)?;
        let crs = parse_optional_crs(crs_input)?;
        let dst_crs = match options.dst_crs.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(SpatialRef::parse(raw).map_err(|e| format!("invalid dst_crs `{raw}`: {e}"))?)
            }
            _ => None,
        };

        let before_tile = ImageTile::new(width, height, before_rgb, gt)
            .map_err(|e| format!("invalid before tile: {e}"))?;
        let after_tile = ImageTile::new(width, height, after_rgb, gt)
            .map_err(|e| format!("invalid after tile: {e}"))?;

        let before_emb = self
            .embedder
            .embed_tile(&before_tile)
            .map_err(|e| format!("before tile embedding failed: {e}"))?;
        let after_emb = self
            .embedder
            .embed_tile(&after_tile)
            .map_err(|e| format!("after tile embedding failed: {e}"))?;

        let change_map = match before_emb.patch_change_map(&after_emb) {
            Some((rows, cols, patch_dist)) => {
                upsample_grid_bilinear(&patch_dist, cols, rows, width, height)
            }
            None => {
                let dist = (1.0 - before_emb.cosine_similarity(&after_emb)).clamp(0.0, 1.0);
                vec![dist; width * height]
            }
        };

        let mut sum = 0.0f64;
        let mut max_change = 0.0f32;
        for &v in &change_map {
            sum += f64::from(v);
            if v > max_change {
                max_change = v;
            }
        }
        let mean_change = (sum / change_map.len().max(1) as f64) as f32;

        let mut resp = json!({
            "width": width,
            "height": height,
            "mean_change": mean_change,
            "max_change": max_change,
            "threshold": options.threshold,
        });
        if let Some(thresh) = options.threshold {
            let binary: Vec<bool> = change_map.iter().map(|&v| v >= thresh).collect();
            let mask = Mask::new(width, height, binary, max_change)
                .map_err(|e| format!("failed to build change mask: {e}"))?;
            let geojson_str =
                crate::session::masks_to_geojson(&[mask], &gt, &crs, dst_crs.as_ref())?;
            let geojson_val: Value = serde_json::from_str(&geojson_str)
                .map_err(|e| format!("invalid GeoJSON output: {e}"))?;
            resp["geojson"] = geojson_val;
        }
        if options.include_change_map {
            resp["change_map"] = json!(change_map);
        }
        Ok(resp)
    }
}

fn validate_geotransform(geotransform: [f64; 6]) -> std::result::Result<GeoTransform, String> {
    if geotransform.iter().any(|v| !v.is_finite()) {
        return Err("geotransform coefficients must be finite".into());
    }
    let gt = GeoTransform(geotransform);
    if !(gt.pixel_area().is_finite() && gt.pixel_area() > 0.0) {
        return Err("geotransform must be non-degenerate".into());
    }
    Ok(gt)
}

fn parse_optional_crs(crs_input: Option<&str>) -> std::result::Result<SpatialRef, String> {
    match crs_input {
        Some(raw) if !raw.trim().is_empty() => {
            SpatialRef::parse(raw).map_err(|e| format!("invalid CRS `{raw}`: {e}"))
        }
        _ => Ok(SpatialRef::default()),
    }
}

fn upsample_grid_bilinear(
    grid: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_w * dst_h];
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    for r in 0..dst_h {
        let sy = ((r as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for c in 0..dst_w {
            let sx = ((c as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let top = grid[y0 * src_w + x0] * (1.0 - fx) + grid[y0 * src_w + x1] * fx;
            let bot = grid[y1 * src_w + x0] * (1.0 - fx) + grid[y1 * src_w + x1] * fx;
            out[r * dst_w + c] = top * (1.0 - fy) + bot * fy;
        }
    }
    out
}

fn semantic_map_to_geojson(
    map: &SemanticMap,
    valid: &[bool],
    transform: &GeoTransform,
    crs: &SpatialRef,
    dst_crs: Option<&SpatialRef>,
    background_class: Option<u16>,
) -> std::result::Result<String, String> {
    let mut layer = Layer::new("classes").with_geom_type(GeometryType::Polygon);
    if !crs.is_unknown() {
        crs.apply_to_layer(&mut layer);
    }
    layer.add_field(FieldDef::new("class_id", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("label", FieldType::Text).not_null());
    layer.add_field(FieldDef::new("area_px", FieldType::Integer).not_null());
    layer.add_field(FieldDef::new("area_map", FieldType::Float).not_null());

    // Build a single UInt16 class raster using u16::MAX as the NoData sentinel for invalid
    // and background pixels so polygonization runs in one pass (matching native vision.rs).
    let mut class_buf = Vec::with_capacity(map.class_ids.len());
    let mut has_foreground = false;
    for (&cid, &ok) in map.class_ids.iter().zip(valid.iter()) {
        if !ok || background_class == Some(cid) || cid == u16::MAX {
            class_buf.push(u16::MAX);
        } else {
            has_foreground = true;
            class_buf.push(cid);
        }
    }

    if has_foreground {
        let (min_x, min_y, _, _) = transform.bounds(map.width, map.height);
        let cell_x = transform.0[1].hypot(transform.0[4]).max(f64::EPSILON);
        let cell_y = transform.0[2].hypot(transform.0[5]).max(f64::EPSILON);
        let raster_u16 = Raster {
            cols: map.width,
            rows: map.height,
            bands: 1,
            x_min: min_x,
            y_min: min_y,
            cell_size_x: cell_x,
            cell_size_y: cell_y,
            nodata: f64::from(u16::MAX),
            data_type: DataType::U16,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U16(class_buf),
        };
        let mut ds = RasterDataset::new(raster_u16, true);
        ds.set_geo_transform(transform.0);
        let poly_layer = polygonize(
            &ds,
            &PolygonizeOptions {
                band: 0,
                field_name: "DN".into(),
                layer_name: "classes".into(),
                connectedness8: false,
                ignore_nodata: false,
                mask: None,
            },
        )
        .map_err(|e| format!("polygonization failed: {e}"))?;
        let dn_idx = poly_layer
            .schema
            .field_index("DN")
            .ok_or_else(|| "polygonize output is missing expected `DN` field".to_string())?;
        let pixel_area = transform.pixel_area();
        let mut fid = 0u64;

        for feat in poly_layer.features {
            let dn = match feat.attributes.get(dn_idx) {
                Some(FieldValue::Integer(v)) => *v,
                Some(FieldValue::Float(v)) if v.is_finite() => v.round() as i64,
                other => {
                    return Err(format!("unexpected polygonize `DN` attribute: {other:?}"));
                }
            };
            if dn < 0 || dn >= i64::from(u16::MAX) {
                continue;
            }
            let class_id = dn as u16;
            if background_class == Some(class_id) {
                continue;
            }
            let Some(geom) = feat.geometry else {
                continue;
            };
            let label = map.class_name(class_id).to_string();
            for poly in terrio_geom_to_geo_polygons(&geom) {
                let area_map = poly.unsigned_area();
                if area_map <= 0.0 {
                    continue;
                }
                let area_px = (area_map / pixel_area).round().max(1.0) as i64;
                fid += 1;
                let mut f = Feature::new();
                f.fid = fid;
                f.geometry = Some(geo_polygon_to_terrio(&poly));
                f.attributes = vec![
                    FieldValue::Integer(i64::from(class_id)),
                    FieldValue::Text(label.clone()),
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
            return Err(
                "cannot reproject classes to dst_crs because the tile CRS is unknown".into(),
            );
        }
        if !target_crs.same_as(crs) {
            layer = terrio::vector::reproject_layer(&layer, target_crs)
                .map_err(|e| format!("failed to reproject output layer: {e}"))?;
        }
    }

    let bytes = terrio::memory::write_vector_bytes(
        std::slice::from_ref(&layer),
        "classes.geojson",
        &VectorWriteOptions::default(),
    )
    .map_err(|e| format!("failed to serialize GeoJSON: {e}"))?;
    String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 in GeoJSON: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::{PatchGrid, TileEmbedding};
    use terrio::raster::{DataType, Raster, RasterData};
    use terrio::{RasterDataset, RasterWriteOptions};

    struct MockSegFormer;
    impl SemanticSegmenter for MockSegFormer {
        fn segment_semantic(&mut self, tile: &ImageTile) -> geoai_core::Result<SemanticMap> {
            let mut ids = Vec::with_capacity(tile.width() * tile.height());
            let mut confs = Vec::with_capacity(tile.width() * tile.height());
            for px in tile.rgb().as_chunks::<3>().0 {
                ids.push(if px[0] > 128 { 1 } else { 0 });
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

    struct MockDinoV2;
    impl ImageEmbedder for MockDinoV2 {
        fn embed_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<TileEmbedding> {
            let gw = 4;
            let gh = 4;
            let mut vectors = Vec::with_capacity(gw * gh * 2);
            for pr in 0..gh {
                for pc in 0..gw {
                    let c = (pc * tile.width()) / gw;
                    let r = (pr * tile.height()) / gh;
                    let v = f32::from(tile.rgb()[(r * tile.width() + c) * 3]) / 255.0;
                    vectors.push(v);
                    vectors.push(1.0 - v);
                }
            }
            let mean = tile.rgb().iter().map(|&b| f32::from(b)).sum::<f32>()
                / tile.rgb().len().max(1) as f32
                / 255.0;
            Ok(TileEmbedding {
                vector: vec![mean, 1.0 - mean],
                patch_grid: Some(PatchGrid::new(gh, gw, 2, vectors)?),
            })
        }
    }

    fn make_test_tif_bytes(w: usize, h: usize, overviews: Vec<usize>) -> Vec<u8> {
        let mut r = Vec::with_capacity(w * h);
        let mut g = Vec::with_capacity(w * h);
        let mut b = Vec::with_capacity(w * h);
        for row in 0..h {
            for col in 0..w {
                if col >= w / 2 && row >= h / 2 {
                    r.push(240);
                    g.push(40);
                    b.push(40);
                } else {
                    r.push(20);
                    g.push(120);
                    b.push(20);
                }
            }
        }
        let mut data = r;
        data.extend(g);
        data.extend(b);
        let crs = SpatialRef::from_epsg(3857).unwrap();
        let raster = Raster {
            cols: w,
            rows: h,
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
        let mut ds = RasterDataset::new(raster, true);
        ds.set_geo_transform([500_000.0, 1.0, 0.0, 4_200_000.0 + h as f64, 0.0, -1.0]);
        terrio::memory::write_raster_bytes(
            &ds,
            "scene.tif",
            &RasterWriteOptions {
                overviews,
                ..RasterWriteOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn preview_cog_bytes_downsamples_and_encodes_rgba_base64() {
        let bytes = make_test_tif_bytes(64, 32, vec![2, 4]);
        let preview = preview_cog_bytes(bytes, 16, None).unwrap();
        assert_eq!(preview["width"], 16);
        assert_eq!(preview["height"], 8);
        let b64 = preview["rgba_base64"].as_str().unwrap();
        // 16 * 8 * 4 = 512 bytes => ceil(512/3)*4 = 684 base64 chars.
        assert_eq!(b64.len(), 684);
        assert_eq!(preview["info"]["bands"], 3);
    }

    #[test]
    fn segformer_session_segments_tile_and_cog_bytes() {
        let mut session = SegFormerSession::new(MockSegFormer);
        let bytes = make_test_tif_bytes(16, 16, Vec::new());
        let out = session
            .segment_cog_bytes(
                bytes,
                SegFormerOptions {
                    background_class: Some(0),
                    dst_crs: Some("EPSG:4326".into()),
                    polygonize: true,
                    include_classes: true,
                    ..SegFormerOptions::default()
                },
            )
            .unwrap();
        assert_eq!(out["width"], 16);
        assert_eq!(out["height"], 16);
        assert_eq!(out["num_classes"], 2);
        assert_eq!(out["class_histogram"]["1"], 64);
        assert_eq!(out["classes"].as_array().unwrap().len(), 256);
        let features = out["geojson"]["features"].as_array().unwrap();
        assert_eq!(features.len(), 1);
        assert_eq!(features[0]["properties"]["label"], "building");
    }

    #[test]
    fn dinov2_session_embeds_and_detects_changes() {
        let mut session = DinoV2Session::new(MockDinoV2);
        let gt = [500_000.0, 1.0, 0.0, 4_200_016.0, 0.0, -1.0];
        let before = vec![10u8; 16 * 16 * 3];
        let mut after = vec![10u8; 16 * 16 * 3];
        for r in 8..16 {
            for c in 8..16 {
                let o = (r * 16 + c) * 3;
                after[o] = 245;
                after[o + 1] = 245;
                after[o + 2] = 245;
            }
        }

        let emb = session.embed_tile(before.clone(), 16, 16, gt).unwrap();
        assert_eq!(emb["vector"].as_array().unwrap().len(), 2);
        assert_eq!(emb["patch_grid"]["rows"], 4);

        let cd = session
            .change_detect_tiles(
                before,
                after,
                16,
                16,
                gt,
                Some("EPSG:3857"),
                ChangeDetectOptions {
                    threshold: Some(0.5),
                    dst_crs: Some("EPSG:4326".into()),
                    include_change_map: true,
                },
            )
            .unwrap();
        assert!(cd["max_change"].as_f64().unwrap() > 0.7);
        assert_eq!(cd["change_map"].as_array().unwrap().len(), 256);
        assert!(!cd["geojson"]["features"].as_array().unwrap().is_empty());
    }
}
