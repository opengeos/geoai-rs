//! RustGIS WebAssembly plugin wrapping `geoai-core` and `geoai-candle` (MobileSAM).
//!
//! Follows the RustGIS plugin ABI v1 (`rustgis_plugin::export!`), keeping loaded
//! MobileSAM weights and the active tile's image embeddings in WASM memory so
//! repeated point and box prompts decode rapidly and add GeoJSON polygon layers
//! directly to the RustGIS map via `host::add_layer`.

use std::cell::RefCell;
use std::collections::HashMap;

use geoai_candle::{CandleSam, DevicePreference, SamEmbeddings, SamModel};
use geoai_core::{GeoTransform, ImageTile, Mask, PixelPrompt, Prompt, SegmentOptions, Segmenter};
use rustgis_plugin::{Request, Value, geojson, host, json};

struct ActiveTile {
    embeddings: SamEmbeddings,
    transform: GeoTransform,
    width: usize,
    height: usize,
}

struct PluginState {
    model_slug: Option<String>,
    sam: Option<CandleSam>,
    active_tile: Option<ActiveTile>,
}

thread_local! {
    static STATE: RefCell<PluginState> = const {
        RefCell::new(PluginState {
            model_slug: None,
            sam: None,
            active_tile: None,
        })
    };
}

fn handle(req: Request) -> Result<Value, String> {
    match req.id.as_str() {
        "model-status" => model_status(),
        "load-weights" => load_weights(&req),
        "encode-tile" => encode_tile(&req),
        "segment-point" => segment_point(&req),
        "segment-box" => segment_box(&req),
        other => Err(format!("geoai-sam plugin has no command '{other}'")),
    }
}

rustgis_plugin::export!(handle);

fn model_status() -> Result<Value, String> {
    let summary = STATE.with(|cell| {
        let s = cell.borrow();
        json!({
            "model_loaded": s.sam.is_some(),
            "model": s.model_slug,
            "tile_encoded": s.active_tile.is_some(),
            "tile_size": s.active_tile.as_ref().map(|t| [t.width, t.height]),
        })
    });
    let msg = if summary["model_loaded"].as_bool().unwrap_or(false) {
        format!(
            "GeoAI ready (model: {}, tile encoded: {}).",
            summary["model"].as_str().unwrap_or("mobile-sam"),
            summary["tile_encoded"].as_bool().unwrap_or(false)
        )
    } else {
        "GeoAI ready. Load MobileSAM weights with load-weights to begin.".into()
    };
    host::notify(&msg);
    Ok(summary)
}

fn load_weights(req: &Request) -> Result<Value, String> {
    let model_slug = req.str("model").unwrap_or("mobile-sam");
    let model: SamModel = model_slug.parse().map_err(|e| format!("{e}"))?;
    let b64 = req
        .str("weights_base64")
        .ok_or_else(|| "load-weights requires a 'weights_base64' string".to_string())?;
    let bytes = decode_base64(b64)?;
    let sam = CandleSam::from_safetensors_bytes(model, &bytes, DevicePreference::Cpu)
        .map_err(|e| format!("failed to load {model_slug} weights: {e}"))?;
    STATE.with(|cell| {
        let mut s = cell.borrow_mut();
        s.model_slug = Some(model.slug().to_string());
        s.sam = Some(sam);
        s.active_tile = None;
    });
    host::notify(&format!(
        "Loaded {} weights into GeoAI plugin.",
        model.slug()
    ));
    Ok(json!({ "model": model.slug(), "bytes": bytes.len() }))
}

fn encode_tile(req: &Request) -> Result<Value, String> {
    let width =
        req.params
            .get("width")
            .and_then(Value::as_u64)
            .ok_or_else(|| "encode-tile requires integer 'width'".to_string())? as usize;
    let height =
        req.params
            .get("height")
            .and_then(Value::as_u64)
            .ok_or_else(|| "encode-tile requires integer 'height'".to_string())? as usize;
    let b64 = req
        .str("rgb_base64")
        .ok_or_else(|| "encode-tile requires 'rgb_base64'".to_string())?;
    let rgb = decode_base64(b64)?;
    let gt = parse_geotransform(&req.params)?;
    let tile = ImageTile::new(width, height, rgb, gt).map_err(|e| format!("invalid tile: {e}"))?;

    STATE.with(|cell| {
        let mut s = cell.borrow_mut();
        let sam = s
            .sam
            .as_mut()
            .ok_or_else(|| "no model loaded; run load-weights first".to_string())?;
        let embeddings = sam
            .encode_tile(&tile)
            .map_err(|e| format!("tile encoding failed: {e}"))?;
        s.active_tile = Some(ActiveTile {
            embeddings,
            transform: gt,
            width,
            height,
        });
        Ok::<(), String>(())
    })?;

    host::notify(&format!(
        "Encoded {width}x{height} tile for interactive segmentation."
    ));
    Ok(json!({ "width": width, "height": height, "encoded": true }))
}

fn segment_point(req: &Request) -> Result<Value, String> {
    let (x, y) = match (
        req.params.get("x").and_then(Value::as_f64),
        req.params.get("y").and_then(Value::as_f64),
    ) {
        (Some(x), Some(y)) => (x, y),
        _ => {
            let view = host::view()?;
            let cx = view["center"][0].as_f64().unwrap_or(0.0);
            let cy = view["center"][1].as_f64().unwrap_or(0.0);
            (cx, cy)
        }
    };
    let layer_name = req.str("layer").unwrap_or("GeoAI Mask");
    let threshold = req
        .params
        .get("mask_threshold")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    run_prompt_and_add_layer(
        &[Prompt::Point {
            x,
            y,
            foreground: true,
        }],
        layer_name,
        threshold,
    )
}

fn segment_box(req: &Request) -> Result<Value, String> {
    let arr = req
        .params
        .get("box")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .ok_or_else(|| "segment-box requires 'box': [x0, y0, x1, y1]".to_string())?;
    let x0 = arr[0].as_f64().ok_or("box[0] must be a number")?;
    let y0 = arr[1].as_f64().ok_or("box[1] must be a number")?;
    let x1 = arr[2].as_f64().ok_or("box[2] must be a number")?;
    let y1 = arr[3].as_f64().ok_or("box[3] must be a number")?;
    let layer_name = req.str("layer").unwrap_or("GeoAI Mask");
    let threshold = req
        .params
        .get("mask_threshold")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    run_prompt_and_add_layer(&[Prompt::Box { x0, y0, x1, y1 }], layer_name, threshold)
}

fn run_prompt_and_add_layer(
    prompts: &[Prompt],
    layer_name: &str,
    threshold: f32,
) -> Result<Value, String> {
    let (mask, gt) = STATE.with(|cell| {
        let mut s = cell.borrow_mut();
        let PluginState {
            sam, active_tile, ..
        } = &mut *s;
        let sam = sam
            .as_mut()
            .ok_or_else(|| "no model loaded; run load-weights first".to_string())?;
        let tile = active_tile
            .as_ref()
            .ok_or_else(|| "no tile encoded; run encode-tile first".to_string())?;
        let pixel_prompts: Vec<_> = prompts
            .iter()
            .map(|p| p.to_pixel(&tile.transform))
            .collect::<geoai_core::Result<_>>()
            .map_err(|e| format!("prompt transform error: {e}"))?;
        let (w, h) = (tile.width as f64, tile.height as f64);
        for p in &pixel_prompts {
            let outside = match *p {
                PixelPrompt::Point { col, row, .. } => {
                    col < 0.0 || row < 0.0 || col >= w || row >= h
                }
                PixelPrompt::Box {
                    col_min,
                    row_min,
                    col_max,
                    row_max,
                } => col_max < 0.0 || row_max < 0.0 || col_min >= w || row_min >= h,
            };
            if outside {
                return Err("prompt falls outside the encoded tile bounds".into());
            }
        }
        let opts = SegmentOptions {
            multimask_output: true,
            mask_threshold: threshold,
            ..SegmentOptions::default()
        };
        let mut masks = sam
            .decode(&tile.embeddings, &pixel_prompts, &opts)
            .map_err(|e| format!("decoding failed: {e}"))?;
        let best = masks
            .drain(..)
            .next()
            .ok_or_else(|| "model returned no masks".to_string())?;
        Ok::<(Mask, GeoTransform), String>((best, tile.transform))
    })?;

    let fc = mask_to_geojson_feature_collection(&mask, &gt);
    host::add_layer(layer_name, fc.clone())?;
    host::notify(&format!(
        "Added GeoAI layer '{layer_name}' ({} foreground px, score {:.2}).",
        mask.area(),
        mask.score()
    ));
    Ok(json!({
        "layer": layer_name,
        "area_px": mask.area(),
        "score": mask.score(),
        "geojson": fc,
    }))
}

fn parse_geotransform(params: &Value) -> Result<GeoTransform, String> {
    let arr = params
        .get("geotransform")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 6)
        .ok_or_else(|| "geotransform must be an array of 6 numbers".to_string())?;
    let mut gt = [0.0f64; 6];
    for (i, v) in arr.iter().enumerate() {
        gt[i] = v
            .as_f64()
            .ok_or_else(|| format!("geotransform[{i}] must be a number"))?;
    }
    Ok(GeoTransform(gt))
}

/// Traces exact pixel-boundary polygon rings from `mask` and converts them to a
/// GeoJSON FeatureCollection in map coordinates (zero extra geometry dependencies).
pub fn mask_to_geojson_feature_collection(mask: &Mask, gt: &GeoTransform) -> Value {
    let rings = trace_mask_rings(mask);
    if rings.is_empty() {
        return geojson::collection(vec![]);
    }

    // Separate exterior rings (positive signed area in pixel coordinates) from holes.
    let mut exteriors: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut holes: Vec<Vec<(usize, usize)>> = Vec::new();
    for ring in rings {
        if signed_area_2(&ring) > 0 {
            exteriors.push(ring);
        } else {
            holes.push(ring);
        }
    }
    if exteriors.is_empty() {
        return geojson::collection(vec![]);
    }

    let to_map_ring = |ring: &[(usize, usize)]| -> Vec<Value> {
        let mut out: Vec<Value> = ring
            .iter()
            .map(|&(c, r)| {
                let (x, y) = gt.pixel_to_map(c as f64, r as f64);
                json!([x, y])
            })
            .collect();
        if let Some(first) = out.first().cloned() {
            out.push(first);
        }
        out
    };

    let props = json!({
        "area_px": mask.area(),
        "score": mask.score(),
        "stability_score": mask.stability_score(),
    });

    if exteriors.len() == 1 {
        let mut poly_rings = vec![to_map_ring(&exteriors[0])];
        for h in &holes {
            poly_rings.push(to_map_ring(h));
        }
        let geom = json!({
            "type": "Polygon",
            "coordinates": poly_rings,
        });
        geojson::collection(vec![geojson::feature(geom, props)])
    } else {
        let multi: Vec<Value> = exteriors
            .iter()
            .map(|ext| json!([to_map_ring(ext)]))
            .collect();
        let geom = json!({
            "type": "MultiPolygon",
            "coordinates": multi,
        });
        geojson::collection(vec![geojson::feature(geom, props)])
    }
}

fn trace_mask_rings(mask: &Mask) -> Vec<Vec<(usize, usize)>> {
    let Some(bbox) = mask.bbox() else {
        return Vec::new();
    };
    let mut adj: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for r in bbox.row_min..bbox.row_max {
        for c in bbox.col_min..bbox.col_max {
            if !mask.get(c, r) {
                continue;
            }
            if r == 0 || !mask.get(c, r - 1) {
                adj.entry((c, r)).or_default().push((c + 1, r));
            }
            if !mask.get(c + 1, r) {
                adj.entry((c + 1, r)).or_default().push((c + 1, r + 1));
            }
            if !mask.get(c, r + 1) {
                adj.entry((c + 1, r + 1)).or_default().push((c, r + 1));
            }
            if c == 0 || !mask.get(c - 1, r) {
                adj.entry((c, r + 1)).or_default().push((c, r));
            }
        }
    }

    let mut loops = Vec::new();
    while let Some(&start) = adj.keys().min() {
        let mut ring = Vec::new();
        let mut curr = start;
        loop {
            ring.push(curr);
            let next = match adj.get_mut(&curr) {
                Some(edges) if !edges.is_empty() => {
                    let nxt = edges.pop().unwrap();
                    if edges.is_empty() {
                        adj.remove(&curr);
                    }
                    nxt
                }
                _ => break,
            };
            curr = next;
            if curr == start {
                break;
            }
        }
        let simplified = simplify_collinear(&ring);
        if simplified.len() >= 3 {
            loops.push(simplified);
        }
    }
    loops
}

fn simplify_collinear(pts: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let dx1 = curr.0 as isize - prev.0 as isize;
        let dy1 = curr.1 as isize - prev.1 as isize;
        let dx2 = next.0 as isize - curr.0 as isize;
        let dy2 = next.1 as isize - curr.1 as isize;
        if dx1 * dy2 != dy1 * dx2 {
            out.push(curr);
        }
    }
    out
}

fn signed_area_2(pts: &[(usize, usize)]) -> i64 {
    let n = pts.len();
    let mut acc = 0i64;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        acc += x0 as i64 * y1 as i64 - x1 as i64 * y0 as i64;
    }
    acc
}

/// Minimal dependency-free RFC 4648 base64 decoder for passing binary weights/tiles over JSON.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".into());
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte: {b}")),
        }
    };
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("Z2VvYWk=").unwrap(), b"geoai");
        assert!(decode_base64("abc").is_err());
    }

    #[test]
    fn mask_geojson_preserves_map_coordinates() {
        let mut data = vec![false; 100];
        for r in 2..6 {
            for c in 3..7 {
                data[r * 10 + c] = true;
            }
        }
        let mask = Mask::new(10, 10, data, 0.94).unwrap();
        let gt = GeoTransform::north_up(500_000.0, 4_200_010.0, 1.0, 1.0);
        let fc = mask_to_geojson_feature_collection(&mask, &gt);
        assert_eq!(fc["type"], "FeatureCollection");
        assert_eq!(fc["features"].as_array().unwrap().len(), 1);
        assert_eq!(fc["features"][0]["properties"]["area_px"], 16);

        // L-shaped mask should trace a 6-corner polygon (7 closed ring coords), not a 4-corner bbox.
        let mut l_data = vec![false; 100];
        for r in 1..5 {
            l_data[r * 10 + 1] = true;
            l_data[r * 10 + 2] = true;
        }
        for c in 3..6 {
            l_data[4 * 10 + c] = true;
        }
        let l_mask = Mask::new(10, 10, l_data, 0.91).unwrap();
        let l_fc = mask_to_geojson_feature_collection(&l_mask, &gt);
        let ring = l_fc["features"][0]["geometry"]["coordinates"][0]
            .as_array()
            .unwrap();
        assert_eq!(ring.len(), 7);
    }
}
