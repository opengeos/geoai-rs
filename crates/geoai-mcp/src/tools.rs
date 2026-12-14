#[cfg(feature = "candle")]
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use geoai::core::{
    AutoMaskConfig, BandStretch, Prompt, SegmentOptions, Segmenter, TileGrid, TileGridConfig,
};
use geoai::{
    AutoMaskRequest, GeoRaster, RasterReadConfig, SegmentRequest, SpatialRef, TileEmbeddingCache,
    VectorizeOptions, auto_mask_raster, load_prompts_from_vector, segment_raster_cached,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Metadata describing an available segmentation model preset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    /// Canonical model slug (for example `"mobile-sam"`).
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Approximate download size in megabytes.
    pub approx_size_mb: u32,
    /// Hugging Face repository ID, if downloadable from the Hub.
    pub hf_repo: Option<String>,
    /// Default safetensors filename in `hf_repo`.
    pub hf_filename: Option<String>,
    /// Whether the weights are currently cached locally.
    pub cached: bool,
    /// Local path to cached weights, if present.
    pub local_path: Option<String>,
}

/// Provider abstraction that loads and caches [`Segmenter`] instances for [`crate::McpServer`].
///
/// The default [`CandleModelProvider`] loads real Candle MobileSAM / SAM models, while
/// unit and protocol tests can supply a lightweight mock provider without model weights.
pub trait ModelProvider {
    /// Concrete segmenter implementation returned by this provider.
    type Segmenter: Segmenter;

    /// Lists available model presets and their local cache state.
    fn list_models(&self) -> Vec<ModelStatus>;

    /// Human-readable name of the default compute device.
    fn active_device(&self) -> String;

    /// Number of loaded model instances currently resident in memory.
    fn loaded_model_count(&self) -> usize;

    /// Resolves (loading on first use and caching thereafter) a segmenter for `(model, weights, device)`.
    ///
    /// Returns `(canonical_model_key, &mut Self::Segmenter)`.
    fn load_segmenter(
        &mut self,
        model: &str,
        weights: Option<&Path>,
        device: Option<&str>,
    ) -> std::result::Result<(String, &mut Self::Segmenter), String>;
}

/// Default [`ModelProvider`] backed by [`geoai_candle::CandleSam`].
#[cfg(feature = "candle")]
pub struct CandleModelProvider {
    default_device: String,
    max_loaded_models: usize,
    loaded: HashMap<String, geoai_candle::CandleSam>,
    load_order: Vec<String>,
}

#[cfg(feature = "candle")]
impl CandleModelProvider {
    /// Creates a provider using `default_device` (for example `"auto"`, `"cpu"`, `"cuda"`, `"metal"`).
    #[must_use]
    pub fn new(default_device: impl Into<String>) -> Self {
        Self {
            default_device: default_device.into(),
            max_loaded_models: 2,
            loaded: HashMap::new(),
            load_order: Vec::new(),
        }
    }

    /// Sets the maximum number of model weights kept loaded in memory simultaneously.
    #[must_use]
    pub fn with_max_loaded_models(mut self, max_loaded_models: usize) -> Self {
        self.max_loaded_models = max_loaded_models.max(1);
        self
    }
}

#[cfg(feature = "candle")]
impl Default for CandleModelProvider {
    fn default() -> Self {
        Self::new("auto")
    }
}

#[cfg(feature = "candle")]
impl ModelProvider for CandleModelProvider {
    type Segmenter = geoai_candle::CandleSam;

    fn list_models(&self) -> Vec<ModelStatus> {
        geoai_candle::SamModel::all()
            .iter()
            .map(|&m| {
                let spec = m.spec();
                let local_path =
                    geoai_candle::cached_model_path(m).map(|p| p.display().to_string());
                ModelStatus {
                    name: spec.slug.into(),
                    description: spec.description.into(),
                    approx_size_mb: spec.approx_size_mb,
                    hf_repo: spec.hf_repo.map(|(o, r)| format!("{o}/{r}")),
                    hf_filename: spec.hf_filename.map(Into::into),
                    cached: local_path.is_some(),
                    local_path,
                }
            })
            .collect()
    }

    fn active_device(&self) -> String {
        let pref = self
            .default_device
            .parse::<geoai_candle::DevicePreference>()
            .unwrap_or(geoai_candle::DevicePreference::Auto);
        match geoai_candle::resolve_device(pref) {
            Ok(dev) => format!("{dev:?}"),
            Err(_) => self.default_device.clone(),
        }
    }

    fn loaded_model_count(&self) -> usize {
        self.loaded.len()
    }

    fn load_segmenter(
        &mut self,
        model: &str,
        weights: Option<&Path>,
        device: Option<&str>,
    ) -> std::result::Result<(String, &mut Self::Segmenter), String> {
        let sam_model: geoai_candle::SamModel = model.parse().map_err(|e| format!("{e}"))?;
        let dev_str = device.unwrap_or(&self.default_device);
        let dev_pref: geoai_candle::DevicePreference =
            dev_str.parse().map_err(|e| format!("{e}"))?;
        let weights_key = match weights {
            Some(p) => {
                let fp = std::fs::metadata(p).ok().map(|m| {
                    let mtime = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_nanos());
                    (m.len(), mtime)
                });
                format!("{}:{fp:?}", p.display())
            }
            None => "hub".into(),
        };
        let key = format!("{}|{}|{}", sam_model.slug(), weights_key, dev_str);

        if self.loaded.contains_key(&key) {
            // Refresh LRU recency on hit.
            if let Some(pos) = self.load_order.iter().position(|k| k == &key) {
                let existing = self.load_order.remove(pos);
                self.load_order.push(existing);
            }
        } else {
            // Evict the least-recently-used model BEFORE loading a new one so peak
            // memory does not exceed `max_loaded_models`.
            while self.loaded.len() >= self.max_loaded_models {
                if let Some(evict) = self.load_order.first().cloned() {
                    self.load_order.remove(0);
                    self.loaded.remove(&evict);
                } else {
                    break;
                }
            }
            let sam = match weights {
                Some(path) => {
                    geoai_candle::CandleSam::from_safetensors_file(sam_model, path, dev_pref)
                }
                None => geoai_candle::CandleSam::from_hub(sam_model, dev_pref),
            }
            .map_err(|e| format!("failed to load model {}: {e}", sam_model.slug()))?;

            self.load_order.push(key.clone());
            self.loaded.insert(key.clone(), sam);
        }

        let seg = self
            .loaded
            .get_mut(&key)
            .ok_or_else(|| "internal error: model missing after insert".to_string())?;
        Ok((key, seg))
    }
}

/// Returns the MCP `tools/list` tool definitions for all GeoAI tools.
#[must_use]
pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "list_models",
            "description": "List available GeoAI segmentation model presets, their local Hugging Face cache status, active compute device, and current server embedding cache statistics.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        },
        {
            "name": "inspect_raster",
            "description": "Inspect a local GeoTIFF or remote Cloud Optimized GeoTIFF (http://, https://, s3://, gs://, az://) and return its dimensions, bands, data type, CRS, map bounds, overviews, and planned tile grid.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raster_path": {
                        "type": "string",
                        "description": "Local file path or remote COG URL."
                    },
                    "tile_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1024,
                        "description": "Tile size in pixels for estimating tiled auto-mask work."
                    },
                    "overlap": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 128,
                        "description": "Tile overlap in pixels for estimating tiled auto-mask work."
                    }
                },
                "required": ["raster_path"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            }
        },
        {
            "name": "segment_prompts",
            "description": "Run prompted Segment Anything inference (foreground points, background points, bounding boxes, and/or a vector prompt file) on a local or remote georeferenced raster. Caches encoded tile embeddings in memory so iterative prompt refinements on the same tile return rapidly. Returns GeoJSON features and/or writes GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, or mask GeoTIFF output.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raster_path": {
                        "type": "string",
                        "description": "Local raster path or remote COG URL."
                    },
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 2,
                            "maxItems": 2
                        },
                        "description": "Foreground point prompts as [x, y] pairs in prompt_crs (or raster CRS)."
                    },
                    "bg_points": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 2,
                            "maxItems": 2
                        },
                        "description": "Background (exclusion) point prompts as [x, y] pairs."
                    },
                    "boxes": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 4,
                            "maxItems": 4
                        },
                        "description": "Bounding box prompts as [min_x, min_y, max_x, max_y] arrays."
                    },
                    "prompts_file": {
                        "type": "string",
                        "description": "Optional vector dataset (GeoJSON, GeoPackage, Shapefile) providing point/polygon prompts."
                    },
                    "prompt_crs": {
                        "type": "string",
                        "description": "CRS of points/boxes (for example EPSG:4326). Defaults to the raster CRS."
                    },
                    "model": {
                        "type": "string",
                        "default": "mobile-sam",
                        "description": "Model preset slug (mobile-sam, sam-vit-b, sam-vit-l, sam-vit-h)."
                    },
                    "weights": {
                        "type": "string",
                        "description": "Optional local .safetensors weights path."
                    },
                    "device": {
                        "type": "string",
                        "description": "Optional compute device override (auto, cpu, cuda, metal)."
                    },
                    "bands": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Three 1-based band indices [R, G, B]."
                    },
                    "stretch": {
                        "type": "string",
                        "enum": ["auto", "u8", "minmax", "percentile"],
                        "default": "auto",
                        "description": "Band-to-RGB normalization strategy."
                    },
                    "overview": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional 0-based overview level to read."
                    },
                    "tile_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1024,
                        "description": "Window size in pixels read around the prompt(s)."
                    },
                    "all_masks": {
                        "type": "boolean",
                        "default": false,
                        "description": "Return all candidate masks instead of only the highest-scoring one."
                    },
                    "mask_threshold": {
                        "type": "number",
                        "default": 0.0,
                        "description": "Mask logit binarization threshold."
                    },
                    "layer": {
                        "type": "string",
                        "default": "masks",
                        "description": "Output vector layer name."
                    },
                    "simplify": {
                        "type": "number",
                        "description": "Optional Douglas-Peucker simplification tolerance in map units."
                    },
                    "sieve": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "Minimum connected pixel region size before polygonization (0 disables)."
                    },
                    "min_area": {
                        "type": "number",
                        "description": "Minimum polygon area in squared map units."
                    },
                    "dst_crs": {
                        "type": "string",
                        "description": "Optional destination CRS (for example EPSG:4326)."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional output file path (.gpkg, .geojson, .fgb, .parquet, .shp, or .tif)."
                    },
                    "include_geojson": {
                        "type": "boolean",
                        "description": "Include GeoJSON FeatureCollection in the tool response (defaults to true when output_path is omitted, false otherwise)."
                    }
                },
                "required": ["raster_path"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            }
        },
        {
            "name": "auto_mask_raster",
            "description": "Run tiled automatic mask generation over a whole georeferenced raster or AOI bounding box, deduplicating masks across tile overlaps, writing vector or mask GeoTIFF output, and returning summary metrics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raster_path": {
                        "type": "string",
                        "description": "Local raster path or remote COG URL."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output file path (.gpkg, .geojson, .fgb, .parquet, .shp, or .tif)."
                    },
                    "aoi": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional AOI bounding box [min_x, min_y, max_x, max_y]."
                    },
                    "aoi_crs": {
                        "type": "string",
                        "description": "CRS of aoi (defaults to the raster CRS)."
                    },
                    "model": {
                        "type": "string",
                        "default": "mobile-sam",
                        "description": "Model preset slug (mobile-sam, sam-vit-b, sam-vit-l, sam-vit-h)."
                    },
                    "weights": {
                        "type": "string",
                        "description": "Optional local .safetensors weights path."
                    },
                    "device": {
                        "type": "string",
                        "description": "Optional compute device override."
                    },
                    "bands": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Three 1-based band indices [R, G, B]."
                    },
                    "stretch": {
                        "type": "string",
                        "enum": ["auto", "u8", "minmax", "percentile"],
                        "default": "auto"
                    },
                    "overview": {
                        "type": "integer",
                        "minimum": 0
                    },
                    "tile_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1024
                    },
                    "overlap": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 128
                    },
                    "points_per_side": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 16
                    },
                    "pred_iou_thresh": {
                        "type": "number",
                        "default": 0.86
                    },
                    "stability_score_thresh": {
                        "type": "number",
                        "default": 0.90
                    },
                    "box_nms_thresh": {
                        "type": "number",
                        "default": 0.7
                    },
                    "min_mask_region_area": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 100
                    },
                    "layer": {
                        "type": "string",
                        "default": "masks"
                    },
                    "simplify": {
                        "type": "number"
                    },
                    "sieve": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0
                    },
                    "min_area": {
                        "type": "number"
                    },
                    "dst_crs": {
                        "type": "string"
                    },
                    "include_geojson": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include GeoJSON FeatureCollection in the response (off by default to keep large scene responses compact)."
                    }
                },
                "required": ["raster_path", "output_path"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            }
        }
    ])
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectRasterArgs {
    raster_path: String,
    #[serde(default = "default_tile_size")]
    tile_size: usize,
    #[serde(default = "default_overlap")]
    overlap: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentPromptsArgs {
    raster_path: String,
    #[serde(default)]
    points: Vec<[f64; 2]>,
    #[serde(default)]
    bg_points: Vec<[f64; 2]>,
    #[serde(default)]
    boxes: Vec<[f64; 4]>,
    prompts_file: Option<String>,
    prompt_crs: Option<String>,
    #[serde(default = "default_model")]
    model: String,
    weights: Option<String>,
    device: Option<String>,
    bands: Option<[usize; 3]>,
    #[serde(default)]
    stretch: Option<String>,
    overview: Option<usize>,
    #[serde(default = "default_tile_size")]
    tile_size: usize,
    #[serde(default)]
    all_masks: bool,
    #[serde(default)]
    mask_threshold: f32,
    #[serde(default = "default_layer")]
    layer: String,
    simplify: Option<f64>,
    #[serde(default)]
    sieve: usize,
    min_area: Option<f64>,
    dst_crs: Option<String>,
    output_path: Option<String>,
    include_geojson: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AutoMaskRasterArgs {
    raster_path: String,
    output_path: String,
    aoi: Option<[f64; 4]>,
    aoi_crs: Option<String>,
    #[serde(default = "default_model")]
    model: String,
    weights: Option<String>,
    device: Option<String>,
    bands: Option<[usize; 3]>,
    #[serde(default)]
    stretch: Option<String>,
    overview: Option<usize>,
    #[serde(default = "default_tile_size")]
    tile_size: usize,
    #[serde(default = "default_overlap")]
    overlap: usize,
    #[serde(default = "default_points_per_side")]
    points_per_side: usize,
    #[serde(default = "default_pred_iou_thresh")]
    pred_iou_thresh: f32,
    #[serde(default = "default_stability_score_thresh")]
    stability_score_thresh: f32,
    #[serde(default = "default_box_nms_thresh")]
    box_nms_thresh: f32,
    #[serde(default = "default_min_mask_region_area")]
    min_mask_region_area: usize,
    #[serde(default = "default_layer")]
    layer: String,
    simplify: Option<f64>,
    #[serde(default)]
    sieve: usize,
    min_area: Option<f64>,
    dst_crs: Option<String>,
    #[serde(default)]
    include_geojson: bool,
}

fn default_tile_size() -> usize {
    1024
}

fn default_overlap() -> usize {
    128
}

fn default_model() -> String {
    "mobile-sam".into()
}

fn default_layer() -> String {
    "masks".into()
}

fn default_points_per_side() -> usize {
    16
}

fn default_pred_iou_thresh() -> f32 {
    0.86
}

fn default_stability_score_thresh() -> f32 {
    0.90
}

fn default_box_nms_thresh() -> f32 {
    0.7
}

fn default_min_mask_region_area() -> usize {
    100
}

fn parse_stretch(raw: Option<&str>) -> std::result::Result<Option<BandStretch>, String> {
    match raw.unwrap_or("auto") {
        "auto" => Ok(None),
        "u8" => Ok(Some(BandStretch::PassThroughU8)),
        "minmax" => Ok(Some(BandStretch::MinMax)),
        "percentile" => Ok(Some(BandStretch::Percentile {
            low: 2.0,
            high: 98.0,
        })),
        other => Err(format!(
            "invalid stretch `{other}`; expected one of: auto, u8, minmax, percentile"
        )),
    }
}

fn parse_crs(raw: Option<&str>) -> std::result::Result<Option<SpatialRef>, String> {
    raw.map(|s| SpatialRef::parse(s).map_err(|e| format!("invalid CRS `{s}`: {e}")))
        .transpose()
}

fn validate_output_path(path: &str, allowed_dir: Option<&Path>) -> std::result::Result<(), String> {
    let Some(base) = allowed_dir else {
        return Ok(());
    };
    let canonical_base = base
        .canonicalize()
        .map_err(|e| format!("invalid configured output_dir `{}`: {e}", base.display()))?;
    let target = Path::new(path);
    let resolved_parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()
        .map_err(|e| format!("output directory for `{path}` does not exist: {e}"))?;
    if !resolved_parent.starts_with(&canonical_base) {
        return Err(format!(
            "output_path `{path}` is outside the configured output directory `{}`",
            canonical_base.display()
        ));
    }
    if let Ok(meta) = std::fs::symlink_metadata(target) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "output_path `{path}` cannot target a symbolic link when output_dir is set"
            ));
        }
        let canonical_target = target
            .canonicalize()
            .map_err(|e| format!("failed to resolve output_path `{path}`: {e}"))?;
        if !canonical_target.starts_with(&canonical_base) {
            return Err(format!(
                "output_path `{path}` resolves outside the configured output directory `{}`",
                canonical_base.display()
            ));
        }
    }
    Ok(())
}

/// Executes a single MCP tool call and returns a JSON payload string or an error message.
pub(crate) fn dispatch_tool<P: ModelProvider>(
    name: &str,
    arguments: Value,
    provider: &mut P,
    tile_cache: &mut TileEmbeddingCache<<P::Segmenter as Segmenter>::Embeddings>,
    allowed_output_dir: Option<&Path>,
) -> std::result::Result<Value, String> {
    match name {
        "list_models" => {
            if let Some(obj) = arguments.as_object()
                && !obj.is_empty()
            {
                return Err("list_models takes no arguments".into());
            }
            Ok(json!({
                "active_device": provider.active_device(),
                "loaded_models": provider.loaded_model_count(),
                "cached_tiles": tile_cache.len(),
                "tile_cache_capacity": tile_cache.capacity(),
                "models": provider.list_models(),
            }))
        }
        "inspect_raster" => {
            let args: InspectRasterArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid inspect_raster arguments: {e}"))?;
            let raster = GeoRaster::open(&args.raster_path)
                .map_err(|e| format!("failed to open raster `{}`: {e}", args.raster_path))?;
            let info = raster.info();
            let grid_cfg = TileGridConfig {
                tile_size: args.tile_size,
                overlap: args.overlap,
            };
            let grid = TileGrid::new(info.width, info.height, grid_cfg)
                .map_err(|e| format!("failed to plan tile grid: {e}"))?;
            Ok(json!({
                "raster": info,
                "tile_plan": {
                    "tile_size": args.tile_size,
                    "overlap": args.overlap,
                    "tile_count": grid.windows().len(),
                }
            }))
        }
        "segment_prompts" => {
            let args: SegmentPromptsArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid segment_prompts arguments: {e}"))?;
            let mut prompts = Vec::new();
            for [x, y] in args.points {
                prompts.push(Prompt::Point {
                    x,
                    y,
                    foreground: true,
                });
            }
            for [x, y] in args.bg_points {
                prompts.push(Prompt::Point {
                    x,
                    y,
                    foreground: false,
                });
            }
            for [x0, y0, x1, y1] in args.boxes {
                prompts.push(Prompt::Box { x0, y0, x1, y1 });
            }

            let mut prompt_crs = parse_crs(args.prompt_crs.as_deref())?;
            if let Some(ref vector_path) = args.prompts_file {
                let raster = GeoRaster::open(&args.raster_path)
                    .map_err(|e| format!("failed to open raster `{}`: {e}", args.raster_path))?;
                let raster_crs = raster.crs();
                let mut combined = match &prompt_crs {
                    Some(crs) => geoai::reproject_prompts(&prompts, crs, &raster_crs)
                        .map_err(|e| format!("failed to reproject prompts: {e}"))?,
                    None => prompts,
                };
                let file_prompts =
                    load_prompts_from_vector(vector_path, &raster_crs, prompt_crs.as_ref())
                        .map_err(|e| format!("failed to load prompts from `{vector_path}`: {e}"))?;
                combined.extend(file_prompts);
                prompts = combined;
                // All prompts are now in the raster CRS.
                prompt_crs = None;
            }

            if prompts.is_empty() {
                return Err(
                    "segment_prompts requires at least one of points, bg_points, boxes, or prompts_file"
                        .into(),
                );
            }

            if let Some(ref out_path) = args.output_path {
                validate_output_path(out_path, allowed_output_dir)?;
            }

            let stretch = parse_stretch(args.stretch.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;

            let mut req = SegmentRequest::new(args.raster_path, prompts);
            req.prompt_crs = prompt_crs;
            req.read = RasterReadConfig {
                bands: args.bands,
                stretch,
                overview: args.overview,
            };
            req.tile_size = args.tile_size;
            req.best_only = !args.all_masks;
            req.segment = SegmentOptions {
                mask_threshold: args.mask_threshold,
                ..SegmentOptions::default()
            };
            req.vectorize = VectorizeOptions {
                layer_name: args.layer,
                simplify_tolerance: args.simplify,
                sieve_threshold: args.sieve,
                min_area_map: args.min_area,
                dst_crs,
                ..VectorizeOptions::default()
            };

            let weights_path = args.weights.as_deref().map(PathBuf::from);
            let (model_key, segmenter) = provider.load_segmenter(
                &args.model,
                weights_path.as_deref(),
                args.device.as_deref(),
            )?;

            let cached_out = segment_raster_cached(segmenter, tile_cache, &model_key, &req)
                .map_err(|e| format!("segmentation failed: {e}"))?;
            let output = cached_out.output;

            if let Some(ref out_path) = args.output_path {
                output
                    .write_output(out_path)
                    .map_err(|e| format!("failed to write output `{out_path}`: {e}"))?;
            }

            let include_geojson = args.include_geojson.unwrap_or(args.output_path.is_none());
            let mut resp = json!({
                "feature_count": output.layer.features.len(),
                "tile_count": output.tile_count,
                "cache_hits": cached_out.cache_hits,
                "cache_misses": cached_out.cache_misses,
                "cached_tiles": tile_cache.len(),
            });
            if let Some(out_path) = args.output_path {
                resp["output_path"] = Value::String(out_path);
            }
            if include_geojson {
                let geojson_str = output
                    .to_geojson_string()
                    .map_err(|e| format!("failed to serialize GeoJSON: {e}"))?;
                let geojson_val: Value = serde_json::from_str(&geojson_str)
                    .map_err(|e| format!("invalid GeoJSON output: {e}"))?;
                resp["geojson"] = geojson_val;
            }
            Ok(resp)
        }
        "auto_mask_raster" => {
            let args: AutoMaskRasterArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid auto_mask_raster arguments: {e}"))?;
            validate_output_path(&args.output_path, allowed_output_dir)?;

            let aoi_crs = parse_crs(args.aoi_crs.as_deref())?;
            let stretch = parse_stretch(args.stretch.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;

            let mut req = AutoMaskRequest::new(args.raster_path);
            req.aoi = args.aoi.map(|b| (b[0], b[1], b[2], b[3]));
            req.aoi_crs = aoi_crs;
            req.read = RasterReadConfig {
                bands: args.bands,
                stretch,
                overview: args.overview,
            };
            req.tile_grid = TileGridConfig {
                tile_size: args.tile_size,
                overlap: args.overlap,
            };
            req.auto_mask = AutoMaskConfig {
                points_per_side: args.points_per_side,
                pred_iou_thresh: args.pred_iou_thresh,
                stability_score_thresh: args.stability_score_thresh,
                box_nms_thresh: args.box_nms_thresh,
                min_mask_region_area: args.min_mask_region_area,
                ..AutoMaskConfig::default()
            };
            req.vectorize = VectorizeOptions {
                layer_name: args.layer,
                simplify_tolerance: args.simplify,
                sieve_threshold: args.sieve,
                min_area_map: args.min_area,
                dst_crs,
                ..VectorizeOptions::default()
            };

            let weights_path = args.weights.as_deref().map(PathBuf::from);
            let (_model_key, segmenter) = provider.load_segmenter(
                &args.model,
                weights_path.as_deref(),
                args.device.as_deref(),
            )?;

            let output =
                auto_mask_raster(segmenter, &req).map_err(|e| format!("auto-mask failed: {e}"))?;
            output
                .write_output(&args.output_path)
                .map_err(|e| format!("failed to write output `{}`: {e}", args.output_path))?;

            let mut resp = json!({
                "feature_count": output.layer.features.len(),
                "tile_count": output.tile_count,
                "output_path": args.output_path,
                "raster": output.raster_info,
            });
            if args.include_geojson {
                let geojson_str = output
                    .to_geojson_string()
                    .map_err(|e| format!("failed to serialize GeoJSON: {e}"))?;
                let geojson_val: Value = serde_json::from_str(&geojson_str)
                    .map_err(|e| format!("invalid GeoJSON output: {e}"))?;
                resp["geojson"] = geojson_val;
            }
            Ok(resp)
        }
        other => Err(format!("unknown tool `{other}`")),
    }
}
