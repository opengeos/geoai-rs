use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use geoai::candle::{
    CandleClip, CandleDinoV2, CandleSam, CandleSegFormer, CandleSigLip, DevicePreference,
    DinoV2Model, SamEmbeddings, SamModel, SegFormerModel, ZeroShotModel, all_presets,
    cached_preset_path, download_preset, find_preset,
};
use geoai::core::{
    AutoMaskConfig, BandStretch, GeoTransform, ImageEmbedder, ImageTile, PixelPrompt, Prompt,
    SegmentOptions, Segmenter as CoreSegmenter, SemanticSegmenter as CoreSemanticSegmenter,
    TileGrid, TileGridConfig, ZeroShotClassifier as CoreZeroShotClassifier,
};
use geoai::{
    AutoMaskRequest, ChangeDetectRequest, ClassifyRequest, GeoRaster, RasterReadConfig,
    SearchRequest, SegmentRequest, SemanticSegmentRequest, SpatialRef, TileEmbeddingCache,
    VectorizeOptions, auto_mask_raster, change_detect_rasters, classify_raster,
    load_prompts_from_vector, reproject_prompts, search_raster, segment_raster_cached,
    semantic_segment_raster,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn py_err(err: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

fn py_val_err(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

fn parse_stretch(raw: Option<&str>) -> PyResult<Option<BandStretch>> {
    match raw.unwrap_or("auto") {
        "auto" => Ok(None),
        "u8" => Ok(Some(BandStretch::PassThroughU8)),
        "minmax" => Ok(Some(BandStretch::MinMax)),
        "percentile" => Ok(Some(BandStretch::Percentile {
            low: 2.0,
            high: 98.0,
        })),
        other => Err(py_val_err(format!(
            "invalid stretch `{other}`; expected auto, u8, minmax, or percentile"
        ))),
    }
}

fn parse_crs(raw: Option<&str>) -> PyResult<Option<SpatialRef>> {
    raw.map(|s| SpatialRef::parse(s).map_err(|e| py_val_err(format!("invalid CRS `{s}`: {e}"))))
        .transpose()
}

fn parse_bands_opt(bands: Option<Vec<usize>>) -> PyResult<Option<[usize; 3]>> {
    match bands {
        Some(v) if v.len() == 3 => Ok(Some([v[0], v[1], v[2]])),
        Some(v) => Err(py_val_err(format!(
            "bands must have exactly 3 indices, got {}",
            v.len()
        ))),
        None => Ok(None),
    }
}

fn extract_rgb_tile(image: &PyReadonlyArray3<'_, u8>) -> PyResult<ImageTile> {
    let shape = image.shape();
    if shape.len() != 3 || shape[2] != 3 {
        return Err(py_val_err(format!(
            "expected RGB image of shape (H, W, 3), got {shape:?}"
        )));
    }
    let (height, width) = (shape[0], shape[1]);
    if height == 0 || width == 0 {
        return Err(py_val_err(format!(
            "image dimensions must be non-zero, got ({height}, {width}, 3)"
        )));
    }
    let rgb: Vec<u8> = if let Ok(slice) = image.as_slice() {
        slice.to_vec()
    } else {
        image.as_array().iter().copied().collect()
    };
    let gt = GeoTransform::north_up(0.0, height as f64, 1.0, 1.0);
    ImageTile::new(width, height, rgb, gt).map_err(py_err)
}

fn resolve_output_crs(out: &geoai::PipelineOutput, dst_crs: Option<&SpatialRef>) -> Option<String> {
    if let Some(epsg) = out.layer.crs_epsg() {
        return Some(format!("EPSG:{epsg}"));
    }
    // Features are reprojected only when both source and target CRSs are known
    // (see crates/geoai/src/vectorize.rs), so dst_crs labels the output only then.
    match dst_crs.filter(|d| !d.is_unknown() && !out.raster_crs.is_unknown()) {
        Some(dst) => dst.authority_code(),
        None => out.raster_crs.authority_code(),
    }
}

/// Lists available model presets across all families and their local Hugging Face cache status as JSON.
#[pyfunction]
fn list_models_json() -> PyResult<String> {
    let rows: Vec<serde_json::Value> = all_presets()
        .iter()
        .map(|s| {
            let local_path = cached_preset_path(s.slug).map(|p| p.display().to_string());
            serde_json::json!({
                "family": s.family,
                "name": s.slug,
                "description": s.description,
                "approx_size_mb": s.approx_size_mb,
                "hf_repo": s.hf_repo.map(|(o, r)| format!("{o}/{r}")),
                "hf_filename": s.hf_filename,
                "cached": local_path.is_some(),
                "local_path": local_path,
            })
        })
        .collect();
    serde_json::to_string(&rows).map_err(py_err)
}

/// Downloads (or verifies local cache of) any named model preset and returns its local path.
#[pyfunction]
#[pyo3(signature = (model = "mobile-sam"))]
fn download_model_py(py: Python<'_>, model: &str) -> PyResult<String> {
    let spec = find_preset(model).ok_or_else(|| {
        let supported: Vec<&str> = all_presets().iter().map(|p| p.slug).collect();
        py_val_err(format!(
            "unknown model `{model}`; expected one of: {}",
            supported.join(", ")
        ))
    })?;
    let slug = spec.slug.to_string();
    let path = py.detach(move || download_preset(&slug)).map_err(py_err)?;
    Ok(path.display().to_string())
}

/// Inspects a local GeoTIFF or remote COG URL and returns metadata + tile grid plan as JSON.
#[pyfunction]
#[pyo3(signature = (raster_path, tile_size = 1024, overlap = 128))]
fn inspect_raster_json(
    py: Python<'_>,
    raster_path: &str,
    tile_size: usize,
    overlap: usize,
) -> PyResult<String> {
    let path = raster_path.to_string();
    let payload = py
        .detach(move || -> Result<serde_json::Value, String> {
            let raster = GeoRaster::open(&path).map_err(|e| e.to_string())?;
            let info = raster.info();
            let grid = TileGrid::new(
                info.width,
                info.height,
                TileGridConfig { tile_size, overlap },
            )
            .map_err(|e| e.to_string())?;
            Ok(serde_json::json!({
                "raster": info,
                "tile_plan": {
                    "tile_size": tile_size,
                    "overlap": overlap,
                    "tile_count": grid.windows().len(),
                }
            }))
        })
        .map_err(py_err)?;
    serde_json::to_string(&payload).map_err(py_err)
}

struct SegmenterState {
    sam: CandleSam,
    cache: TileEmbeddingCache<SamEmbeddings>,
}

/// Pure-Rust Segment Anything session holding loaded Candle weights and a tile embedding cache.
#[pyclass(name = "Segmenter")]
struct PySegmenter {
    state: Arc<Mutex<SegmenterState>>,
    cached_tile_count: Arc<AtomicUsize>,
    model_slug: String,
    model_key: String,
    device_label: String,
}

#[pymethods]
impl PySegmenter {
    /// Creates a new Segmenter from Hugging Face Hub or a local `.safetensors` weights file.
    #[new]
    #[pyo3(signature = (model = "mobile-sam", weights = None, device = "auto", cache_size = 8))]
    fn new(
        py: Python<'_>,
        model: &str,
        weights: Option<String>,
        device: &str,
        cache_size: usize,
    ) -> PyResult<Self> {
        let sam_model: SamModel = model.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let weights_path = weights.as_deref().map(PathBuf::from);
        let model_key = format!(
            "{}|{}|{}",
            sam_model.slug(),
            weights.as_deref().unwrap_or("hub"),
            device
        );

        let sam = py
            .detach(move || match weights_path {
                Some(path) => CandleSam::from_safetensors_file(sam_model, &path, dev_pref),
                None => CandleSam::from_hub(sam_model, dev_pref),
            })
            .map_err(py_err)?;
        let device_label = format!("{:?}", sam.device());
        Ok(Self {
            state: Arc::new(Mutex::new(SegmenterState {
                sam,
                cache: TileEmbeddingCache::new(cache_size),
            })),
            cached_tile_count: Arc::new(AtomicUsize::new(0)),
            model_slug: sam_model.slug().to_string(),
            model_key,
            device_label,
        })
    }

    /// Creates a new Segmenter from in-memory `.safetensors` bytes.
    #[staticmethod]
    #[pyo3(signature = (weights_bytes, model = "mobile-sam", device = "auto", cache_size = 8))]
    fn from_bytes(
        py: Python<'_>,
        weights_bytes: &[u8],
        model: &str,
        device: &str,
        cache_size: usize,
    ) -> PyResult<Self> {
        let sam_model: SamModel = model.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let bytes = weights_bytes.to_vec();
        let sam = py
            .detach(move || CandleSam::from_safetensors_bytes(sam_model, &bytes, dev_pref))
            .map_err(py_err)?;
        let device_label = format!("{:?}", sam.device());
        let model_key = format!("{}|bytes|{}", sam_model.slug(), device);
        Ok(Self {
            state: Arc::new(Mutex::new(SegmenterState {
                sam,
                cache: TileEmbeddingCache::new(cache_size),
            })),
            cached_tile_count: Arc::new(AtomicUsize::new(0)),
            model_slug: sam_model.slug().to_string(),
            model_key,
            device_label,
        })
    }

    /// Canonical model preset slug (for example `"mobile-sam"`).
    #[getter]
    fn model(&self) -> &str {
        &self.model_slug
    }

    /// Active compute device name (for example `"Cpu"`, `"Cuda(...)"`, `"Metal(...)"`).
    #[getter]
    fn device(&self) -> &str {
        &self.device_label
    }

    /// Number of encoded tile embeddings currently resident in the LRU cache.
    #[getter]
    fn cached_tiles(&self) -> usize {
        self.cached_tile_count.load(Ordering::Relaxed)
    }

    /// Clears all cached tile embeddings.
    fn clear_cache(&self, py: Python<'_>) -> PyResult<()> {
        let state = Arc::clone(&self.state);
        let counter = Arc::clone(&self.cached_tile_count);
        py.detach(move || -> Result<(), String> {
            let mut guard = state
                .lock()
                .map_err(|_| "segmenter state lock poisoned".to_string())?;
            guard.cache.clear();
            counter.store(0, Ordering::Relaxed);
            Ok(())
        })
        .map_err(py_err)
    }

    /// Runs prompted segmentation on a local GeoTIFF or remote COG, returning a JSON string.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        raster_path,
        *,
        points = None,
        bg_points = None,
        boxes = None,
        prompts_file = None,
        prompt_crs = None,
        bands = None,
        stretch = "auto",
        overview = None,
        tile_size = 1024,
        all_masks = false,
        mask_threshold = 0.0,
        layer = "masks",
        simplify = None,
        sieve = 0,
        min_area = None,
        dst_crs = None,
        output_path = None,
        include_geojson = None,
    ))]
    fn segment_json(
        &self,
        py: Python<'_>,
        raster_path: &str,
        points: Option<Vec<(f64, f64)>>,
        bg_points: Option<Vec<(f64, f64)>>,
        boxes: Option<Vec<(f64, f64, f64, f64)>>,
        prompts_file: Option<String>,
        prompt_crs: Option<String>,
        bands: Option<[usize; 3]>,
        stretch: &str,
        overview: Option<usize>,
        tile_size: usize,
        all_masks: bool,
        mask_threshold: f32,
        layer: &str,
        simplify: Option<f64>,
        sieve: usize,
        min_area: Option<f64>,
        dst_crs: Option<String>,
        output_path: Option<String>,
        include_geojson: Option<bool>,
    ) -> PyResult<String> {
        let mut prompts = Vec::new();
        for (x, y) in points.unwrap_or_default() {
            prompts.push(Prompt::Point {
                x,
                y,
                foreground: true,
            });
        }
        for (x, y) in bg_points.unwrap_or_default() {
            prompts.push(Prompt::Point {
                x,
                y,
                foreground: false,
            });
        }
        for (x0, y0, x1, y1) in boxes.unwrap_or_default() {
            prompts.push(Prompt::Box { x0, y0, x1, y1 });
        }

        let parsed_prompt_crs = parse_crs(prompt_crs.as_deref())?;
        let parsed_stretch = parse_stretch(Some(stretch))?;
        let parsed_dst_crs = parse_crs(dst_crs.as_deref())?;
        if prompts.is_empty() && prompts_file.is_none() {
            return Err(py_val_err(
                "provide at least one of points, bg_points, boxes, or prompts_file",
            ));
        }

        let raster_path = raster_path.to_string();
        let layer_name = layer.to_string();
        let model_key = self.model_key.clone();
        let state = Arc::clone(&self.state);
        let counter = Arc::clone(&self.cached_tile_count);
        let emit_geojson = include_geojson.unwrap_or(true);

        py.detach(move || -> Result<String, (bool, String)> {
            let mut prompt_crs_opt = parsed_prompt_crs;
            if let Some(ref vec_path) = prompts_file {
                let raster = GeoRaster::open(&raster_path).map_err(|e| (false, e.to_string()))?;
                let raster_crs = raster.crs();
                let mut combined = match &prompt_crs_opt {
                    Some(crs) => reproject_prompts(&prompts, crs, &raster_crs)
                        .map_err(|e| (false, e.to_string()))?,
                    None => prompts,
                };
                combined.extend(
                    load_prompts_from_vector(vec_path, &raster_crs, prompt_crs_opt.as_ref())
                        .map_err(|e| (false, e.to_string()))?,
                );
                prompts = combined;
                prompt_crs_opt = None;
            }
            if prompts.is_empty() {
                return Err((
                    true,
                    "provide at least one of points, bg_points, boxes, or prompts_file".into(),
                ));
            }

            let mut req = SegmentRequest::new(&raster_path, prompts);
            req.prompt_crs = prompt_crs_opt;
            req.read = RasterReadConfig {
                bands,
                stretch: parsed_stretch,
                overview,
            };
            req.tile_size = tile_size;
            req.best_only = !all_masks;
            req.segment = SegmentOptions {
                mask_threshold,
                ..SegmentOptions::default()
            };
            req.vectorize = VectorizeOptions {
                layer_name,
                simplify_tolerance: simplify,
                sieve_threshold: sieve,
                min_area_map: min_area,
                dst_crs: parsed_dst_crs,
                ..VectorizeOptions::default()
            };

            let mut guard = state
                .lock()
                .map_err(|_| (false, "segmenter state lock poisoned".to_string()))?;
            let SegmenterState { sam, cache } = &mut *guard;
            let cached = segment_raster_cached(sam, cache, &model_key, &req)
                .map_err(|e| (false, e.to_string()))?;
            let cached_tiles = cache.len();
            counter.store(cached_tiles, Ordering::Relaxed);
            drop(guard);

            let out = cached.output;
            if let Some(ref path) = output_path {
                out.write_output(path).map_err(|e| (false, e.to_string()))?;
            }

            let output_crs = resolve_output_crs(&out, req.vectorize.dst_crs.as_ref());
            let mut resp = serde_json::json!({
                "feature_count": out.layer.features.len(),
                "tile_count": out.tile_count,
                "cache_hits": cached.cache_hits,
                "cache_misses": cached.cache_misses,
                "cached_tiles": cached_tiles,
                "output_path": output_path,
                "crs": output_crs,
            });
            if emit_geojson {
                let gj = out
                    .to_geojson_string()
                    .map_err(|e| (false, e.to_string()))?;
                resp["geojson"] = serde_json::from_str(&gj).map_err(|e| (false, e.to_string()))?;
            }
            serde_json::to_string(&resp).map_err(|e| (false, e.to_string()))
        })
        .map_err(|(is_val, msg)| if is_val { py_val_err(msg) } else { py_err(msg) })
    }

    /// Runs tiled automatic mask generation over a raster or AOI, returning a JSON summary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        raster_path,
        output_path = None,
        *,
        aoi = None,
        aoi_crs = None,
        bands = None,
        stretch = "auto",
        overview = None,
        tile_size = 1024,
        overlap = 128,
        points_per_side = 16,
        pred_iou_thresh = 0.86,
        stability_score_thresh = 0.90,
        box_nms_thresh = 0.7,
        min_mask_region_area = 100,
        layer = "masks",
        simplify = None,
        sieve = 0,
        min_area = None,
        dst_crs = None,
        include_geojson = None,
    ))]
    fn auto_mask_json(
        &self,
        py: Python<'_>,
        raster_path: &str,
        output_path: Option<String>,
        aoi: Option<(f64, f64, f64, f64)>,
        aoi_crs: Option<String>,
        bands: Option<[usize; 3]>,
        stretch: &str,
        overview: Option<usize>,
        tile_size: usize,
        overlap: usize,
        points_per_side: usize,
        pred_iou_thresh: f32,
        stability_score_thresh: f32,
        box_nms_thresh: f32,
        min_mask_region_area: usize,
        layer: &str,
        simplify: Option<f64>,
        sieve: usize,
        min_area: Option<f64>,
        dst_crs: Option<String>,
        include_geojson: Option<bool>,
    ) -> PyResult<String> {
        let mut req = AutoMaskRequest::new(raster_path);
        req.aoi = aoi;
        req.aoi_crs = parse_crs(aoi_crs.as_deref())?;
        req.read = RasterReadConfig {
            bands,
            stretch: parse_stretch(Some(stretch))?,
            overview,
        };
        req.tile_grid = TileGridConfig { tile_size, overlap };
        req.auto_mask = AutoMaskConfig {
            points_per_side,
            pred_iou_thresh,
            stability_score_thresh,
            box_nms_thresh,
            min_mask_region_area,
            ..AutoMaskConfig::default()
        };
        req.vectorize = VectorizeOptions {
            layer_name: layer.to_string(),
            simplify_tolerance: simplify,
            sieve_threshold: sieve,
            min_area_map: min_area,
            dst_crs: parse_crs(dst_crs.as_deref())?,
            ..VectorizeOptions::default()
        };

        let state = Arc::clone(&self.state);
        let emit_geojson = include_geojson.unwrap_or(output_path.is_none());

        py.detach(move || -> Result<String, String> {
            let mut guard = state
                .lock()
                .map_err(|_| "segmenter state lock poisoned".to_string())?;
            let out = auto_mask_raster(&mut guard.sam, &req).map_err(|e| e.to_string())?;
            drop(guard);

            if let Some(ref path) = output_path {
                out.write_output(path).map_err(|e| e.to_string())?;
            }

            let output_crs = resolve_output_crs(&out, req.vectorize.dst_crs.as_ref());
            let mut resp = serde_json::json!({
                "feature_count": out.layer.features.len(),
                "tile_count": out.tile_count,
                "output_path": output_path,
                "crs": output_crs,
                "raster": out.raster_info,
            });
            if emit_geojson {
                let gj = out.to_geojson_string().map_err(|e| e.to_string())?;
                resp["geojson"] = serde_json::from_str(&gj).map_err(|e| e.to_string())?;
            }
            serde_json::to_string(&resp).map_err(|e| e.to_string())
        })
        .map_err(py_err)
    }

    /// Segments an in-memory `(H, W, 3)` `uint8` NumPy RGB array with pixel-space prompts,
    /// returning `(masks_bool[N, H, W], scores)`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        image,
        *,
        points = None,
        bg_points = None,
        boxes = None,
        mask_threshold = 0.0,
        best_only = true,
    ))]
    fn segment_array<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArray3<'py, u8>,
        points: Option<Vec<(f64, f64)>>,
        bg_points: Option<Vec<(f64, f64)>>,
        boxes: Option<Vec<(f64, f64, f64, f64)>>,
        mask_threshold: f32,
        best_only: bool,
    ) -> PyResult<(Bound<'py, PyArray3<bool>>, Vec<f32>)> {
        let shape = image.shape();
        if shape.len() != 3 || shape[2] != 3 {
            return Err(py_val_err(format!(
                "expected RGB image of shape (H, W, 3), got {shape:?}"
            )));
        }
        let (height, width) = (shape[0], shape[1]);
        let rgb: Vec<u8> = if let Ok(slice) = image.as_slice() {
            slice.to_vec()
        } else {
            image.as_array().iter().copied().collect()
        };

        let mut point_prompts = Vec::new();
        for (col, row) in points.unwrap_or_default() {
            point_prompts.push(PixelPrompt::Point {
                col,
                row,
                foreground: true,
            });
        }
        for (col, row) in bg_points.unwrap_or_default() {
            point_prompts.push(PixelPrompt::Point {
                col,
                row,
                foreground: false,
            });
        }
        let box_prompts: Vec<PixelPrompt> = boxes
            .unwrap_or_default()
            .into_iter()
            .map(|(x0, y0, x1, y1)| PixelPrompt::Box {
                col_min: x0.min(x1),
                row_min: y0.min(y1),
                col_max: x0.max(x1),
                row_max: y0.max(y1),
            })
            .collect();
        if point_prompts.is_empty() && box_prompts.is_empty() {
            return Err(py_val_err(
                "provide at least one of points, bg_points, or boxes",
            ));
        }

        let state = Arc::clone(&self.state);
        let masks = py
            .detach(move || -> Result<Vec<geoai::core::Mask>, String> {
                let gt = GeoTransform::north_up(0.0, height as f64, 1.0, 1.0);
                let tile = ImageTile::new(width, height, rgb, gt).map_err(|e| e.to_string())?;
                let mut guard = state
                    .lock()
                    .map_err(|_| "segmenter state lock poisoned".to_string())?;
                let embeddings = guard.sam.encode_tile(&tile).map_err(|e| e.to_string())?;
                let opts = SegmentOptions {
                    multimask_output: true,
                    mask_threshold,
                    ..SegmentOptions::default()
                };

                // Match `geoai::pipeline::decode_prompt_cluster`: when two or more boxes are
                // provided, decode each box independently (including any point prompts in each
                // box's group) so `best_only=True` keeps the best mask per box.
                let mut out = Vec::new();
                if box_prompts.len() > 1 {
                    for bx in &box_prompts {
                        let mut group = point_prompts.clone();
                        group.push(*bx);
                        let mut box_masks = guard
                            .sam
                            .decode(&embeddings, &group, &opts)
                            .map_err(|e| e.to_string())?;
                        if best_only && box_masks.len() > 1 {
                            box_masks.truncate(1);
                        }
                        out.extend(box_masks);
                    }
                } else {
                    let mut combined = point_prompts;
                    combined.extend(box_prompts);
                    let mut decoded = guard
                        .sam
                        .decode(&embeddings, &combined, &opts)
                        .map_err(|e| e.to_string())?;
                    if best_only && decoded.len() > 1 {
                        decoded.truncate(1);
                    }
                    out.extend(decoded);
                }
                Ok(out)
            })
            .map_err(py_err)?;

        let n = masks.len();
        let mut flat = Vec::with_capacity(n * height * width);
        let mut scores = Vec::with_capacity(n);
        for m in masks {
            scores.push(m.score());
            flat.extend_from_slice(m.data());
        }
        let arr = PyArray1::from_vec(py, flat)
            .reshape([n, height, width])
            .map_err(py_err)?;
        Ok((arr, scores))
    }
}

/// Stateful DINOv2 image embedder and change detector keeping weights resident across calls.
#[pyclass(name = "ChangeDetector")]
struct PyChangeDetector {
    embedder: Arc<Mutex<CandleDinoV2>>,
    model_slug: String,
    device_label: String,
}

#[pymethods]
impl PyChangeDetector {
    #[new]
    #[pyo3(signature = (model = "dinov2-small", weights = None, device = "auto"))]
    fn new(py: Python<'_>, model: &str, weights: Option<String>, device: &str) -> PyResult<Self> {
        let dino_model: DinoV2Model = model.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let weights_path = weights.map(PathBuf::from);
        let embedder = py
            .detach(move || match weights_path {
                Some(ref p) => CandleDinoV2::from_safetensors_file(dino_model, p, dev_pref),
                None => CandleDinoV2::from_hub(dino_model, dev_pref),
            })
            .map_err(py_err)?;
        let device_label = format!("{:?}", embedder.device());
        Ok(Self {
            embedder: Arc::new(Mutex::new(embedder)),
            model_slug: dino_model.slug().to_string(),
            device_label,
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.model_slug
    }

    #[getter]
    fn device(&self) -> &str {
        &self.device_label
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        before_path,
        after_path,
        output_path,
        *,
        polygons_path = None,
        threshold = 0.35,
        aoi = None,
        aoi_crs = None,
        bands = None,
        stretch = "auto",
        overview = None,
        tile_size = 518,
        overlap = 64
    ))]
    fn change_detect_json(
        &self,
        py: Python<'_>,
        before_path: String,
        after_path: String,
        output_path: String,
        polygons_path: Option<String>,
        threshold: f32,
        aoi: Option<(f64, f64, f64, f64)>,
        aoi_crs: Option<String>,
        bands: Option<Vec<usize>>,
        stretch: &str,
        overview: Option<usize>,
        tile_size: usize,
        overlap: usize,
    ) -> PyResult<String> {
        let parsed_bands = parse_bands_opt(bands)?;
        let parsed_stretch = parse_stretch(Some(stretch))?;
        let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
        let embedder = Arc::clone(&self.embedder);
        let slug = self.model_slug.clone();

        let payload = py
            .detach(move || -> std::result::Result<serde_json::Value, String> {
                let mut guard = embedder
                    .lock()
                    .map_err(|_| "change detector lock poisoned".to_string())?;
                let mut req = ChangeDetectRequest::new(&before_path, &after_path);
                req.aoi = aoi;
                req.aoi_crs = parsed_aoi_crs;
                req.read = RasterReadConfig {
                    bands: parsed_bands,
                    stretch: parsed_stretch,
                    overview,
                };
                req.tile_grid = TileGridConfig { tile_size, overlap };
                if polygons_path.is_some() {
                    req.threshold = Some(threshold);
                }
                let out = change_detect_rasters(&mut *guard, &req).map_err(|e| e.to_string())?;
                out.write_change_raster(&output_path)
                    .map_err(|e| e.to_string())?;
                let polygon_count = if let Some(ref poly_path) = polygons_path {
                    out.write_polygons(poly_path).map_err(|e| e.to_string())?;
                    out.layer.as_ref().map_or(0, |l| l.features.len())
                } else {
                    0
                };
                Ok(serde_json::json!({
                    "output_path": output_path,
                    "polygons_path": polygons_path,
                    "polygon_count": polygon_count,
                    "model": slug,
                    "width": out.width,
                    "height": out.height,
                    "tile_count": out.tile_count,
                    "mean_change": out.mean_change,
                    "max_change": out.max_change,
                }))
            })
            .map_err(py_err)?;
        serde_json::to_string(&payload).map_err(py_err)
    }

    fn embed_array<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArray3<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let tile = extract_rgb_tile(&image)?;
        let embedder = Arc::clone(&self.embedder);
        let vec = py
            .detach(move || -> std::result::Result<Vec<f32>, String> {
                let mut guard = embedder
                    .lock()
                    .map_err(|_| "change detector lock poisoned".to_string())?;
                let emb = guard.embed_tile(&tile).map_err(|e| e.to_string())?;
                Ok(emb.vector)
            })
            .map_err(py_err)?;
        Ok(PyArray1::from_vec(py, vec))
    }

    fn change_detect_arrays<'py>(
        &self,
        py: Python<'py>,
        before: PyReadonlyArray3<'py, u8>,
        after: PyReadonlyArray3<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let before_tile = extract_rgb_tile(&before)?;
        let after_tile = extract_rgb_tile(&after)?;
        let embedder = Arc::clone(&self.embedder);
        let (gh, gw, diff) = py
            .detach(
                move || -> std::result::Result<(usize, usize, Vec<f32>), String> {
                    let mut guard = embedder
                        .lock()
                        .map_err(|_| "change detector lock poisoned".to_string())?;
                    let b_emb = guard.embed_tile(&before_tile).map_err(|e| e.to_string())?;
                    let a_emb = guard.embed_tile(&after_tile).map_err(|e| e.to_string())?;
                    b_emb.patch_change_map(&a_emb).ok_or_else(|| {
                        "embedder did not return matching dense patch grids".to_string()
                    })
                },
            )
            .map_err(py_err)?;
        PyArray1::from_vec(py, diff)
            .reshape([gh, gw])
            .map_err(py_err)
    }
}

/// Stateful SegFormer semantic segmenter keeping weights resident across calls.
#[pyclass(name = "SemanticSegmenter")]
struct PySemanticSegmenter {
    segmenter: Arc<Mutex<CandleSegFormer>>,
    model_label: String,
    device_label: String,
}

#[pymethods]
impl PySemanticSegmenter {
    #[new]
    #[pyo3(signature = (
        repo = None,
        *,
        model = None,
        weights = None,
        config = None,
        num_classes = 150,
        device = "auto"
    ))]
    fn new(
        py: Python<'_>,
        repo: Option<String>,
        model: Option<String>,
        weights: Option<String>,
        config: Option<String>,
        num_classes: usize,
        device: &str,
    ) -> PyResult<Self> {
        let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
        if weights.is_none() && (model.is_some() || config.is_some()) {
            return Err(py_val_err(
                "`model` and `config` require `weights`; pass `repo` to load a Hugging Face SegFormer model",
            ));
        }
        if weights.is_some() && repo.is_some() {
            return Err(py_val_err("`repo` cannot be combined with local `weights`"));
        }
        if config.is_some() && model.is_some() {
            return Err(py_val_err(
                "`model` cannot be combined with `config` (config.json defines the architecture)",
            ));
        }
        let preset_opt = match (&weights, &config, &model) {
            (Some(_), None, Some(m)) => Some(
                m.parse::<SegFormerModel>()
                    .map_err(|e| py_val_err(format!("{e}")))?,
            ),
            (Some(_), None, None) => Some(SegFormerModel::B0),
            _ => None,
        };
        let model_label = if let Some(ref r) = repo {
            r.clone()
        } else if let Some(ref m) = model {
            m.clone()
        } else if let Some(ref w) = weights {
            w.clone()
        } else {
            "nvidia/segformer-b0-finetuned-ade-512-512".into()
        };
        let weights_path = weights.map(PathBuf::from);
        let config_path = config.map(PathBuf::from);
        let seg = py
            .detach(move || {
                if let Some(ref wp) = weights_path {
                    if let Some(ref cp) = config_path {
                        CandleSegFormer::from_files(wp, cp, dev_pref)
                    } else {
                        CandleSegFormer::from_preset_file(
                            preset_opt.unwrap_or(SegFormerModel::B0),
                            num_classes,
                            Vec::new(),
                            wp,
                            dev_pref,
                        )
                    }
                } else {
                    let repo_id = repo
                        .as_deref()
                        .unwrap_or("nvidia/segformer-b0-finetuned-ade-512-512");
                    CandleSegFormer::from_hf_repo(repo_id, dev_pref)
                }
            })
            .map_err(py_err)?;
        let device_label = format!("{:?}", seg.device());
        Ok(Self {
            segmenter: Arc::new(Mutex::new(seg)),
            model_label,
            device_label,
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.model_label
    }

    #[getter]
    fn device(&self) -> &str {
        &self.device_label
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        raster_path,
        output_path,
        *,
        aoi = None,
        aoi_crs = None,
        bands = None,
        stretch = "auto",
        overview = None,
        tile_size = 512,
        overlap = 64,
        background_class = None,
        layer = "masks",
        simplify = None,
        sieve = 0,
        min_area = None,
        dst_crs = None
    ))]
    fn semantic_segment_json(
        &self,
        py: Python<'_>,
        raster_path: String,
        output_path: String,
        aoi: Option<(f64, f64, f64, f64)>,
        aoi_crs: Option<String>,
        bands: Option<Vec<usize>>,
        stretch: &str,
        overview: Option<usize>,
        tile_size: usize,
        overlap: usize,
        background_class: Option<u16>,
        layer: &str,
        simplify: Option<f64>,
        sieve: usize,
        min_area: Option<f64>,
        dst_crs: Option<String>,
    ) -> PyResult<String> {
        let parsed_bands = parse_bands_opt(bands)?;
        let parsed_stretch = parse_stretch(Some(stretch))?;
        let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
        let parsed_dst_crs = parse_crs(dst_crs.as_deref())?;
        let layer_name = layer.to_string();
        let segmenter = Arc::clone(&self.segmenter);

        let payload = py
            .detach(move || -> std::result::Result<serde_json::Value, String> {
                let mut guard = segmenter
                    .lock()
                    .map_err(|_| "semantic segmenter lock poisoned".to_string())?;
                let lower_out = output_path.to_ascii_lowercase();
                let is_raster_out = lower_out.ends_with(".tif") || lower_out.ends_with(".tiff");
                let mut req = SemanticSegmentRequest::new(&raster_path);
                req.aoi = aoi;
                req.aoi_crs = parsed_aoi_crs;
                req.polygonize = !is_raster_out;
                req.read = RasterReadConfig {
                    bands: parsed_bands,
                    stretch: parsed_stretch,
                    overview,
                };
                req.tile_grid = TileGridConfig { tile_size, overlap };
                req.background_class = background_class;
                req.vectorize = VectorizeOptions {
                    layer_name,
                    simplify_tolerance: simplify,
                    sieve_threshold: sieve,
                    min_area_map: min_area,
                    dst_crs: parsed_dst_crs,
                    ..VectorizeOptions::default()
                };
                let out = semantic_segment_raster(&mut *guard, &req).map_err(|e| e.to_string())?;
                out.write_output(&output_path).map_err(|e| e.to_string())?;
                Ok(serde_json::json!({
                    "output_path": output_path,
                    "width": out.width,
                    "height": out.height,
                    "tile_count": out.tile_count,
                    "classes_found": out.class_histogram.len(),
                    "class_histogram": out.class_histogram,
                    "feature_count": if is_raster_out { 0 } else { out.layer.features.len() },
                }))
            })
            .map_err(py_err)?;
        serde_json::to_string(&payload).map_err(py_err)
    }

    #[allow(clippy::type_complexity)]
    fn segment_array<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArray3<'py, u8>,
    ) -> PyResult<(
        Bound<'py, PyArray2<u16>>,
        Bound<'py, PyArray2<f32>>,
        Vec<String>,
    )> {
        let tile = extract_rgb_tile(&image)?;
        let segmenter = Arc::clone(&self.segmenter);
        let map = py
            .detach(
                move || -> std::result::Result<geoai::core::SemanticMap, String> {
                    let mut guard = segmenter
                        .lock()
                        .map_err(|_| "semantic segmenter lock poisoned".to_string())?;
                    guard.segment_semantic(&tile).map_err(|e| e.to_string())
                },
            )
            .map_err(py_err)?;
        let class_arr = PyArray1::from_vec(py, map.class_ids)
            .reshape([map.height, map.width])
            .map_err(py_err)?;
        let conf_arr = PyArray1::from_vec(py, map.confidences)
            .reshape([map.height, map.width])
            .map_err(py_err)?;
        Ok((class_arr, conf_arr, map.class_names))
    }
}

enum LoadedZeroShot {
    Clip(CandleClip),
    SigLip(CandleSigLip),
}

/// Stateful CLIP / SigLIP zero-shot classifier and visual search engine.
#[pyclass(name = "ZeroShotClassifier")]
struct PyZeroShotClassifier {
    clf: Arc<Mutex<LoadedZeroShot>>,
    model_slug: String,
    device_label: String,
}

#[pymethods]
impl PyZeroShotClassifier {
    #[new]
    #[pyo3(signature = (model = "clip-vit-b-32", weights = None, tokenizer = None, device = "auto"))]
    fn new(
        py: Python<'_>,
        model: &str,
        weights: Option<String>,
        tokenizer: Option<String>,
        device: &str,
    ) -> PyResult<Self> {
        let parsed_model: ZeroShotModel = model.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
        let weights_path = weights.map(PathBuf::from);
        let tokenizer_path = tokenizer.map(PathBuf::from);
        if weights_path.is_some() != tokenizer_path.is_some() {
            return Err(py_val_err(
                "provide both weights and tokenizer together, or neither to use Hub",
            ));
        }
        let (loaded, device_label) = py
            .detach(
                move || -> std::result::Result<(LoadedZeroShot, String), String> {
                    match parsed_model {
                        ZeroShotModel::ClipVitBasePatch32 => {
                            let c = match (&weights_path, &tokenizer_path) {
                                (Some(w), Some(t)) => CandleClip::from_files(w, t, dev_pref),
                                _ => CandleClip::from_hub(dev_pref),
                            }
                            .map_err(|e| e.to_string())?;
                            let d = format!("{:?}", c.device());
                            Ok((LoadedZeroShot::Clip(c), d))
                        }
                        ZeroShotModel::SigLipBasePatch16_224 => {
                            let s = match (&weights_path, &tokenizer_path) {
                                (Some(w), Some(t)) => CandleSigLip::from_files(w, t, dev_pref),
                                _ => CandleSigLip::from_hub(dev_pref),
                            }
                            .map_err(|e| e.to_string())?;
                            let d = format!("{:?}", s.device());
                            Ok((LoadedZeroShot::SigLip(s), d))
                        }
                    }
                },
            )
            .map_err(py_err)?;
        Ok(Self {
            clf: Arc::new(Mutex::new(loaded)),
            model_slug: parsed_model.slug().to_string(),
            device_label,
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.model_slug
    }

    #[getter]
    fn device(&self) -> &str {
        &self.device_label
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        raster_path,
        labels,
        *,
        aoi = None,
        aoi_crs = None,
        bands = None,
        stretch = "auto",
        overview = None,
        max_size = 1024
    ))]
    fn classify_json(
        &self,
        py: Python<'_>,
        raster_path: String,
        labels: Vec<String>,
        aoi: Option<(f64, f64, f64, f64)>,
        aoi_crs: Option<String>,
        bands: Option<Vec<usize>>,
        stretch: &str,
        overview: Option<usize>,
        max_size: usize,
    ) -> PyResult<String> {
        if labels.is_empty() {
            return Err(py_val_err("labels must contain at least one text prompt"));
        }
        let parsed_bands = parse_bands_opt(bands)?;
        let parsed_stretch = parse_stretch(Some(stretch))?;
        let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
        let clf = Arc::clone(&self.clf);
        let slug = self.model_slug.clone();

        let payload = py
            .detach(move || -> std::result::Result<serde_json::Value, String> {
                let mut req = ClassifyRequest::new(&raster_path, labels);
                req.aoi = aoi;
                req.aoi_crs = parsed_aoi_crs;
                req.read = RasterReadConfig {
                    bands: parsed_bands,
                    stretch: parsed_stretch,
                    overview,
                };
                req.max_size = max_size;
                let mut guard = clf
                    .lock()
                    .map_err(|_| "zero-shot classifier lock poisoned".to_string())?;
                let out = match &mut *guard {
                    LoadedZeroShot::Clip(c) => classify_raster(c, &req),
                    LoadedZeroShot::SigLip(s) => classify_raster(s, &req),
                }
                .map_err(|e| e.to_string())?;
                let scores: Vec<serde_json::Value> = out
                    .scores
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "label": s.label,
                            "score": s.score,
                            "logit": s.logit,
                        })
                    })
                    .collect();
                Ok(serde_json::json!({
                    "raster_path": raster_path,
                    "model": slug,
                    "scores": scores,
                }))
            })
            .map_err(py_err)?;
        serde_json::to_string(&payload).map_err(py_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        raster_path,
        query,
        *,
        aoi = None,
        aoi_crs = None,
        bands = None,
        stretch = "auto",
        overview = None,
        tile_size = 512,
        overlap = 0,
        top_k = 10,
        min_score = None,
        batch_size = 16,
        layer = "search_hits",
        dst_crs = None,
        output_path = None,
        include_geojson = false
    ))]
    fn search_json(
        &self,
        py: Python<'_>,
        raster_path: String,
        query: String,
        aoi: Option<(f64, f64, f64, f64)>,
        aoi_crs: Option<String>,
        bands: Option<Vec<usize>>,
        stretch: &str,
        overview: Option<usize>,
        tile_size: usize,
        overlap: usize,
        top_k: usize,
        min_score: Option<f32>,
        batch_size: usize,
        layer: &str,
        dst_crs: Option<String>,
        output_path: Option<String>,
        include_geojson: bool,
    ) -> PyResult<String> {
        if query.trim().is_empty() {
            return Err(py_val_err("query must be non-empty"));
        }
        if top_k == 0 {
            return Err(py_val_err("top_k must be non-zero"));
        }
        let parsed_bands = parse_bands_opt(bands)?;
        let parsed_stretch = parse_stretch(Some(stretch))?;
        let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
        let parsed_dst_crs = parse_crs(dst_crs.as_deref())?;
        let layer_name = layer.to_string();
        let clf = Arc::clone(&self.clf);
        let slug = self.model_slug.clone();

        let payload = py
            .detach(move || -> std::result::Result<serde_json::Value, String> {
                let mut req = SearchRequest::new(&raster_path, &query);
                req.aoi = aoi;
                req.aoi_crs = parsed_aoi_crs;
                req.read = RasterReadConfig {
                    bands: parsed_bands,
                    stretch: parsed_stretch,
                    overview,
                };
                req.tile_grid = TileGridConfig { tile_size, overlap };
                req.top_k = top_k;
                req.min_score = min_score;
                req.batch_size = batch_size;
                req.layer_name = layer_name;
                req.dst_crs = parsed_dst_crs.clone();

                let mut guard = clf
                    .lock()
                    .map_err(|_| "zero-shot classifier lock poisoned".to_string())?;
                let out = match &mut *guard {
                    LoadedZeroShot::Clip(c) => search_raster(c, &req),
                    LoadedZeroShot::SigLip(s) => search_raster(s, &req),
                }
                .map_err(|e| e.to_string())?;

                if let Some(ref path) = output_path {
                    out.write_vector(path).map_err(|e| e.to_string())?;
                }
                let out_crs = out
                    .layer
                    .crs_epsg()
                    .map(|e| format!("EPSG:{e}"))
                    .or_else(|| out.crs.authority_code());
                let mut resp = serde_json::json!({
                    "raster_path": raster_path,
                    "query": out.query,
                    "model": slug,
                    "tile_count": out.tile_count,
                    "hits": out.hits,
                    "crs": out_crs,
                });
                if let Some(path) = output_path {
                    resp["output_path"] = serde_json::Value::String(path);
                }
                if include_geojson {
                    let gj = out.to_geojson_string().map_err(|e| e.to_string())?;
                    resp["geojson"] = serde_json::from_str(&gj).map_err(|e| e.to_string())?;
                }
                Ok(resp)
            })
            .map_err(py_err)?;
        serde_json::to_string(&payload).map_err(py_err)
    }

    fn classify_array(
        &self,
        py: Python<'_>,
        image: PyReadonlyArray3<'_, u8>,
        labels: Vec<String>,
    ) -> PyResult<String> {
        if labels.is_empty() {
            return Err(py_val_err("labels must contain at least one text prompt"));
        }
        let tile = extract_rgb_tile(&image)?;
        let clf = Arc::clone(&self.clf);
        let scores = py
            .detach(
                move || -> std::result::Result<Vec<serde_json::Value>, String> {
                    let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                    let mut guard = clf
                        .lock()
                        .map_err(|_| "zero-shot classifier lock poisoned".to_string())?;
                    let res = match &mut *guard {
                        LoadedZeroShot::Clip(c) => c.classify_tile(&tile, &label_refs),
                        LoadedZeroShot::SigLip(s) => s.classify_tile(&tile, &label_refs),
                    }
                    .map_err(|e| e.to_string())?;
                    Ok(res
                        .into_iter()
                        .map(|s| {
                            serde_json::json!({
                                "label": s.label,
                                "score": s.score,
                                "logit": s.logit,
                            })
                        })
                        .collect())
                },
            )
            .map_err(py_err)?;
        serde_json::to_string(&scores).map_err(py_err)
    }

    fn rank_arrays(
        &self,
        py: Python<'_>,
        images: Vec<PyReadonlyArray3<'_, u8>>,
        query: String,
    ) -> PyResult<Vec<(usize, f32)>> {
        if query.trim().is_empty() {
            return Err(py_val_err("query must be non-empty"));
        }
        let mut tiles = Vec::with_capacity(images.len());
        for img in &images {
            tiles.push(extract_rgb_tile(img)?);
        }
        let clf = Arc::clone(&self.clf);
        py.detach(move || -> std::result::Result<Vec<(usize, f32)>, String> {
            let refs: Vec<&ImageTile> = tiles.iter().collect();
            let mut guard = clf
                .lock()
                .map_err(|_| "zero-shot classifier lock poisoned".to_string())?;
            match &mut *guard {
                LoadedZeroShot::Clip(c) => c.rank_tiles(&refs, &query),
                LoadedZeroShot::SigLip(s) => s.rank_tiles(&refs, &query),
            }
            .map_err(|e| e.to_string())
        })
        .map_err(py_err)
    }
}

/// Runs dense DINOv2 patch-embedding change detection between two co-registered rasters.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    before_path,
    after_path,
    output_path,
    *,
    polygons_path = None,
    threshold = 0.35,
    model = "dinov2-small",
    weights = None,
    device = "auto",
    aoi = None,
    aoi_crs = None,
    bands = None,
    stretch = "auto",
    overview = None,
    tile_size = 518,
    overlap = 64
))]
fn change_detect_json(
    py: Python<'_>,
    before_path: String,
    after_path: String,
    output_path: String,
    polygons_path: Option<String>,
    threshold: f32,
    model: &str,
    weights: Option<String>,
    device: &str,
    aoi: Option<(f64, f64, f64, f64)>,
    aoi_crs: Option<String>,
    bands: Option<Vec<usize>>,
    stretch: &str,
    overview: Option<usize>,
    tile_size: usize,
    overlap: usize,
) -> PyResult<String> {
    let dino_model: DinoV2Model = model.parse().map_err(|e| py_val_err(format!("{e}")))?;
    let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
    let parsed_bands = parse_bands_opt(bands)?;
    let parsed_stretch = parse_stretch(Some(stretch))?;
    let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
    let weights_path = weights.map(PathBuf::from);

    let payload = py
        .detach(move || -> std::result::Result<serde_json::Value, String> {
            let mut embedder = match weights_path {
                Some(ref p) => CandleDinoV2::from_safetensors_file(dino_model, p, dev_pref),
                None => CandleDinoV2::from_hub(dino_model, dev_pref),
            }
            .map_err(|e| e.to_string())?;
            let mut req = ChangeDetectRequest::new(&before_path, &after_path);
            req.aoi = aoi;
            req.aoi_crs = parsed_aoi_crs;
            req.read = RasterReadConfig {
                bands: parsed_bands,
                stretch: parsed_stretch,
                overview,
            };
            req.tile_grid = TileGridConfig { tile_size, overlap };
            if polygons_path.is_some() {
                req.threshold = Some(threshold);
            }
            let out = change_detect_rasters(&mut embedder, &req).map_err(|e| e.to_string())?;
            out.write_change_raster(&output_path)
                .map_err(|e| e.to_string())?;
            let polygon_count = if let Some(ref poly_path) = polygons_path {
                out.write_polygons(poly_path).map_err(|e| e.to_string())?;
                out.layer.as_ref().map_or(0, |l| l.features.len())
            } else {
                0
            };
            Ok(serde_json::json!({
                "output_path": output_path,
                "polygons_path": polygons_path,
                "polygon_count": polygon_count,
                "model": dino_model.slug(),
                "width": out.width,
                "height": out.height,
                "tile_count": out.tile_count,
                "mean_change": out.mean_change,
                "max_change": out.max_change,
            }))
        })
        .map_err(py_err)?;
    serde_json::to_string(&payload).map_err(py_err)
}

/// Runs tiled SegFormer semantic segmentation on a local or remote raster.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    raster_path,
    output_path,
    *,
    repo = None,
    model = None,
    weights = None,
    config = None,
    num_classes = 150,
    device = "auto",
    aoi = None,
    aoi_crs = None,
    bands = None,
    stretch = "auto",
    overview = None,
    tile_size = 512,
    overlap = 64,
    background_class = None,
    layer = "masks",
    simplify = None,
    sieve = 0,
    min_area = None,
    dst_crs = None
))]
fn semantic_segment_json(
    py: Python<'_>,
    raster_path: String,
    output_path: String,
    repo: Option<String>,
    model: Option<String>,
    weights: Option<String>,
    config: Option<String>,
    num_classes: usize,
    device: &str,
    aoi: Option<(f64, f64, f64, f64)>,
    aoi_crs: Option<String>,
    bands: Option<Vec<usize>>,
    stretch: &str,
    overview: Option<usize>,
    tile_size: usize,
    overlap: usize,
    background_class: Option<u16>,
    layer: &str,
    simplify: Option<f64>,
    sieve: usize,
    min_area: Option<f64>,
    dst_crs: Option<String>,
) -> PyResult<String> {
    let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
    let parsed_bands = parse_bands_opt(bands)?;
    let parsed_stretch = parse_stretch(Some(stretch))?;
    let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
    let parsed_dst_crs = parse_crs(dst_crs.as_deref())?;
    if weights.is_none() && (model.is_some() || config.is_some()) {
        return Err(py_val_err(
            "`model` and `config` require `weights`; pass `repo` to load a Hugging Face SegFormer model",
        ));
    }
    if weights.is_some() && repo.is_some() {
        return Err(py_val_err("`repo` cannot be combined with local `weights`"));
    }
    if config.is_some() && model.is_some() {
        return Err(py_val_err(
            "`model` cannot be combined with `config` (config.json defines the architecture)",
        ));
    }
    let preset_opt = match (&weights, &config, &model) {
        (Some(_), None, Some(m)) => Some(
            m.parse::<SegFormerModel>()
                .map_err(|e| py_val_err(format!("{e}")))?,
        ),
        (Some(_), None, None) => Some(SegFormerModel::B0),
        _ => None,
    };
    let weights_path = weights.map(PathBuf::from);
    let config_path = config.map(PathBuf::from);
    let layer_name = layer.to_string();

    let payload = py
        .detach(move || -> std::result::Result<serde_json::Value, String> {
            let mut seg = if let Some(ref wp) = weights_path {
                if let Some(ref cp) = config_path {
                    CandleSegFormer::from_files(wp, cp, dev_pref)
                } else {
                    CandleSegFormer::from_preset_file(
                        preset_opt.unwrap_or(SegFormerModel::B0),
                        num_classes,
                        Vec::new(),
                        wp,
                        dev_pref,
                    )
                }
            } else {
                let repo_id = repo
                    .as_deref()
                    .unwrap_or("nvidia/segformer-b0-finetuned-ade-512-512");
                CandleSegFormer::from_hf_repo(repo_id, dev_pref)
            }
            .map_err(|e| e.to_string())?;

            let lower_out = output_path.to_ascii_lowercase();
            let is_raster_out = lower_out.ends_with(".tif") || lower_out.ends_with(".tiff");
            let mut req = SemanticSegmentRequest::new(&raster_path);
            req.aoi = aoi;
            req.aoi_crs = parsed_aoi_crs;
            req.polygonize = !is_raster_out;
            req.read = RasterReadConfig {
                bands: parsed_bands,
                stretch: parsed_stretch,
                overview,
            };
            req.tile_grid = TileGridConfig { tile_size, overlap };
            req.background_class = background_class;
            req.vectorize = VectorizeOptions {
                layer_name,
                simplify_tolerance: simplify,
                sieve_threshold: sieve,
                min_area_map: min_area,
                dst_crs: parsed_dst_crs,
                ..VectorizeOptions::default()
            };
            let out = semantic_segment_raster(&mut seg, &req).map_err(|e| e.to_string())?;
            out.write_output(&output_path).map_err(|e| e.to_string())?;
            Ok(serde_json::json!({
                "output_path": output_path,
                "width": out.width,
                "height": out.height,
                "tile_count": out.tile_count,
                "classes_found": out.class_histogram.len(),
                "class_histogram": out.class_histogram,
                "feature_count": if is_raster_out { 0 } else { out.layer.features.len() },
            }))
        })
        .map_err(py_err)?;
    serde_json::to_string(&payload).map_err(py_err)
}

/// Runs zero-shot CLIP or SigLIP classification on a local or remote raster.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    raster_path,
    labels,
    *,
    model = "clip-vit-b-32",
    weights = None,
    tokenizer = None,
    device = "auto",
    aoi = None,
    aoi_crs = None,
    bands = None,
    stretch = "auto",
    overview = None,
    max_size = 1024
))]
fn classify_json(
    py: Python<'_>,
    raster_path: String,
    labels: Vec<String>,
    model: &str,
    weights: Option<String>,
    tokenizer: Option<String>,
    device: &str,
    aoi: Option<(f64, f64, f64, f64)>,
    aoi_crs: Option<String>,
    bands: Option<Vec<usize>>,
    stretch: &str,
    overview: Option<usize>,
    max_size: usize,
) -> PyResult<String> {
    if labels.is_empty() {
        return Err(py_val_err("labels must contain at least one text prompt"));
    }
    let parsed_model: ZeroShotModel = model.parse().map_err(|e| py_val_err(format!("{e}")))?;
    let dev_pref: DevicePreference = device.parse().map_err(|e| py_val_err(format!("{e}")))?;
    let parsed_bands = parse_bands_opt(bands)?;
    let parsed_stretch = parse_stretch(Some(stretch))?;
    let parsed_aoi_crs = parse_crs(aoi_crs.as_deref())?;
    let weights_path = weights.map(PathBuf::from);
    let tokenizer_path = tokenizer.map(PathBuf::from);
    if weights_path.is_some() != tokenizer_path.is_some() {
        return Err(py_val_err(
            "provide both weights and tokenizer together, or neither to use Hub",
        ));
    }

    let payload = py
        .detach(move || -> std::result::Result<serde_json::Value, String> {
            let mut req = ClassifyRequest::new(&raster_path, labels);
            req.aoi = aoi;
            req.aoi_crs = parsed_aoi_crs;
            req.read = RasterReadConfig {
                bands: parsed_bands,
                stretch: parsed_stretch,
                overview,
            };
            req.max_size = max_size;
            let out = match parsed_model {
                ZeroShotModel::ClipVitBasePatch32 => {
                    let mut clip = match (&weights_path, &tokenizer_path) {
                        (Some(w), Some(t)) => CandleClip::from_files(w, t, dev_pref),
                        _ => CandleClip::from_hub(dev_pref),
                    }
                    .map_err(|e| e.to_string())?;
                    classify_raster(&mut clip, &req).map_err(|e| e.to_string())?
                }
                ZeroShotModel::SigLipBasePatch16_224 => {
                    let mut siglip = match (&weights_path, &tokenizer_path) {
                        (Some(w), Some(t)) => CandleSigLip::from_files(w, t, dev_pref),
                        _ => CandleSigLip::from_hub(dev_pref),
                    }
                    .map_err(|e| e.to_string())?;
                    classify_raster(&mut siglip, &req).map_err(|e| e.to_string())?
                }
            };
            let scores: Vec<serde_json::Value> = out
                .scores
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "label": s.label,
                        "score": s.score,
                        "logit": s.logit,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "raster_path": raster_path,
                "model": parsed_model.slug(),
                "scores": scores,
            }))
        })
        .map_err(py_err)?;
    serde_json::to_string(&payload).map_err(py_err)
}

/// Runs tiled zero-shot CLIP or SigLIP visual search over a local or remote raster.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    raster_path,
    query,
    *,
    model = "clip-vit-b-32",
    weights = None,
    tokenizer = None,
    device = "auto",
    aoi = None,
    aoi_crs = None,
    bands = None,
    stretch = "auto",
    overview = None,
    tile_size = 512,
    overlap = 0,
    top_k = 10,
    min_score = None,
    batch_size = 16,
    layer = "search_hits",
    dst_crs = None,
    output_path = None,
    include_geojson = false
))]
fn search_json(
    py: Python<'_>,
    raster_path: String,
    query: String,
    model: &str,
    weights: Option<String>,
    tokenizer: Option<String>,
    device: &str,
    aoi: Option<(f64, f64, f64, f64)>,
    aoi_crs: Option<String>,
    bands: Option<Vec<usize>>,
    stretch: &str,
    overview: Option<usize>,
    tile_size: usize,
    overlap: usize,
    top_k: usize,
    min_score: Option<f32>,
    batch_size: usize,
    layer: &str,
    dst_crs: Option<String>,
    output_path: Option<String>,
    include_geojson: bool,
) -> PyResult<String> {
    if query.trim().is_empty() {
        return Err(py_val_err("query must be non-empty"));
    }
    if top_k == 0 {
        return Err(py_val_err("top_k must be non-zero"));
    }
    let clf = PyZeroShotClassifier::new(py, model, weights, tokenizer, device)?;
    clf.search_json(
        py,
        raster_path,
        query,
        aoi,
        aoi_crs,
        bands,
        stretch,
        overview,
        tile_size,
        overlap,
        top_k,
        min_score,
        batch_size,
        layer,
        dst_crs,
        output_path,
        include_geojson,
    )
}

#[pymodule]
fn _geoai(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(list_models_json, m)?)?;
    m.add_function(wrap_pyfunction!(download_model_py, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_raster_json, m)?)?;
    m.add_function(wrap_pyfunction!(change_detect_json, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_segment_json, m)?)?;
    m.add_function(wrap_pyfunction!(classify_json, m)?)?;
    m.add_function(wrap_pyfunction!(search_json, m)?)?;
    m.add_class::<PySegmenter>()?;
    m.add_class::<PyChangeDetector>()?;
    m.add_class::<PySemanticSegmenter>()?;
    m.add_class::<PyZeroShotClassifier>()?;
    Ok(())
}
