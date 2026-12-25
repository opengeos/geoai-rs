#[cfg(feature = "candle")]
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use geoai::core::{
    AutoMaskConfig, BandStretch, Prompt, SegmentOptions, Segmenter, TileGrid, TileGridConfig,
};
use geoai::{
    AutoMaskRequest, ChangeDetectOutput, ChangeDetectRequest, ClassifyOutput, ClassifyRequest,
    GeoRaster, RasterReadConfig, SearchOutput, SearchRequest, SegmentRequest,
    SemanticSegmentOutput, SemanticSegmentRequest, SpatialRef, TileEmbeddingCache,
    VectorizeOptions, auto_mask_raster, load_prompts_from_vector, segment_raster_cached,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Metadata describing an available model preset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    /// Model family (for example `"sam"`, `"dinov2"`, `"segformer"`, `"clip"`, `"siglip"`).
    #[serde(default)]
    pub family: String,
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

    /// Runs DINOv2 dense patch-embedding change detection on two co-registered rasters.
    fn run_change_detect(
        &mut self,
        _req: &ChangeDetectRequest,
        _model: &str,
        _weights: Option<&Path>,
        _device: Option<&str>,
    ) -> std::result::Result<ChangeDetectOutput, String> {
        Err("change_detect_rasters is not supported by this model provider".into())
    }

    /// Runs SegFormer tiled semantic segmentation on a raster.
    #[allow(clippy::too_many_arguments)]
    fn run_semantic_segment(
        &mut self,
        _req: &SemanticSegmentRequest,
        _repo: Option<&str>,
        _model: Option<&str>,
        _weights: Option<&Path>,
        _config: Option<&Path>,
        _num_classes: usize,
        _device: Option<&str>,
    ) -> std::result::Result<SemanticSegmentOutput, String> {
        Err("semantic_segment_raster is not supported by this model provider".into())
    }

    /// Runs zero-shot vision-language classification (CLIP or SigLIP) on a raster.
    fn run_classify(
        &mut self,
        _req: &ClassifyRequest,
        _model: &str,
        _weights: Option<&Path>,
        _tokenizer: Option<&Path>,
        _device: Option<&str>,
    ) -> std::result::Result<ClassifyOutput, String> {
        Err("classify_raster is not supported by this model provider".into())
    }

    /// Runs tiled zero-shot visual search (CLIP or SigLIP) over a raster or AOI.
    fn run_search(
        &mut self,
        _req: &SearchRequest,
        _model: &str,
        _weights: Option<&Path>,
        _tokenizer: Option<&Path>,
        _device: Option<&str>,
    ) -> std::result::Result<SearchOutput, String> {
        Err("search_raster is not supported by this model provider".into())
    }
}

/// Access policy enforced across MCP tool invocations, with configured directory roots
/// pre-canonicalized once at server construction time.
#[derive(Debug, Clone)]
pub(crate) struct AccessPolicy {
    pub output_dir: Option<std::result::Result<PathBuf, String>>,
    pub input_dirs: Vec<std::result::Result<PathBuf, String>>,
    pub allow_remote: bool,
}

fn canonicalize_policy_dir(dir: &Path, label: &str) -> std::result::Result<PathBuf, String> {
    let canonical = dir
        .canonicalize()
        .map_err(|e| format!("invalid configured {label} `{}`: {e}", dir.display()))?;
    if !canonical.is_dir() {
        return Err(format!(
            "configured {label} `{}` is not a directory",
            dir.display()
        ));
    }
    Ok(canonical)
}

impl AccessPolicy {
    pub(crate) fn from_config_eager(config: &crate::ServerConfig) -> Self {
        Self {
            output_dir: config
                .output_dir
                .as_deref()
                .map(|d| canonicalize_policy_dir(d, "output_dir")),
            input_dirs: config
                .input_dirs
                .iter()
                .map(|d| canonicalize_policy_dir(d, "input_dir"))
                .collect(),
            allow_remote: config.allow_remote,
        }
    }

    pub(crate) fn try_from_config(config: &crate::ServerConfig) -> std::io::Result<Self> {
        let output_dir = match config.output_dir.as_deref() {
            Some(d) => Some(Ok(canonicalize_policy_dir(d, "output_dir").map_err(
                |msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg),
            )?)),
            None => None,
        };
        let mut input_dirs = Vec::with_capacity(config.input_dirs.len());
        for d in &config.input_dirs {
            let canon = canonicalize_policy_dir(d, "input_dir")
                .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;
            input_dirs.push(Ok(canon));
        }
        Ok(Self {
            output_dir,
            input_dirs,
            allow_remote: config.allow_remote,
        })
    }
}

#[cfg(feature = "candle")]
enum CachedClassifier {
    Clip(geoai_candle::CandleClip),
    SigLip(geoai_candle::CandleSigLip),
}

/// Default [`ModelProvider`] backed by Candle vision models with in-memory model caching.
///
/// Up to `max_loaded_models` SAM models are kept resident via LRU eviction, plus at most one
/// most-recently-used cached instance per auxiliary vision family (DINOv2, SegFormer, CLIP/SigLIP).
#[cfg(feature = "candle")]
pub struct CandleModelProvider {
    default_device: String,
    max_loaded_models: usize,
    offline: bool,
    loaded: HashMap<String, geoai_candle::CandleSam>,
    load_order: Vec<String>,
    cached_dinov2: Option<(String, geoai_candle::CandleDinoV2)>,
    cached_segformer: Option<(String, geoai_candle::CandleSegFormer)>,
    cached_classifier: Option<(String, CachedClassifier)>,
    resolved_devices: HashMap<String, String>,
}

#[cfg(feature = "candle")]
impl CandleModelProvider {
    /// Creates a provider using `default_device` (for example `"auto"`, `"cpu"`, `"cuda"`, `"metal"`).
    #[must_use]
    pub fn new(default_device: impl Into<String>) -> Self {
        Self {
            default_device: default_device.into(),
            max_loaded_models: 2,
            offline: false,
            loaded: HashMap::new(),
            load_order: Vec::new(),
            cached_dinov2: None,
            cached_segformer: None,
            cached_classifier: None,
            resolved_devices: HashMap::new(),
        }
    }

    /// Sets the maximum number of model weights kept loaded in memory simultaneously.
    #[must_use]
    pub fn with_max_loaded_models(mut self, max_loaded_models: usize) -> Self {
        self.max_loaded_models = max_loaded_models.max(1);
        self
    }

    /// When `true`, forbids Hugging Face Hub downloads and requires local model files.
    #[must_use]
    pub fn with_offline(mut self, offline: bool) -> Self {
        self.offline = offline;
        self
    }

    fn ensure_classifier(
        &mut self,
        model: &str,
        weights: Option<&Path>,
        tokenizer: Option<&Path>,
        device: Option<&str>,
    ) -> std::result::Result<&mut CachedClassifier, String> {
        if self.offline && (weights.is_none() || tokenizer.is_none()) {
            return Err(
                "offline mode is enabled (--offline); provide local `weights` and `tokenizer` instead of downloading from Hugging Face Hub"
                    .into(),
            );
        }
        let parsed: geoai_candle::ZeroShotModel = model.parse().map_err(|e| format!("{e}"))?;
        let dev_str = device.unwrap_or(&self.default_device);
        let dev_pref: geoai_candle::DevicePreference =
            dev_str.parse().map_err(|e| format!("{e}"))?;
        let key = format!(
            "{}|{}|{}|{}",
            parsed.slug(),
            file_fingerprint(weights),
            file_fingerprint(tokenizer),
            self.canonical_device_key(dev_pref)
        );
        if self.cached_classifier.as_ref().map(|(k, _)| k.as_str()) != Some(key.as_str()) {
            let clf = match parsed {
                geoai_candle::ZeroShotModel::ClipVitBasePatch32 => {
                    let clip = match (weights, tokenizer) {
                        (Some(w), Some(t)) => geoai_candle::CandleClip::from_files(w, t, dev_pref),
                        (None, None) => geoai_candle::CandleClip::from_hub(dev_pref),
                        _ => {
                            return Err(
                                "provide both `weights` and `tokenizer` together, or neither to use Hub"
                                    .into(),
                            );
                        }
                    }
                    .map_err(|e| format!("failed to load CLIP model: {e}"))?;
                    CachedClassifier::Clip(clip)
                }
                geoai_candle::ZeroShotModel::SigLipBasePatch16_224 => {
                    let siglip = match (weights, tokenizer) {
                        (Some(w), Some(t)) => {
                            geoai_candle::CandleSigLip::from_files(w, t, dev_pref)
                        }
                        (None, None) => geoai_candle::CandleSigLip::from_hub(dev_pref),
                        _ => {
                            return Err(
                                "provide both `weights` and `tokenizer` together, or neither to use Hub"
                                    .into(),
                            );
                        }
                    }
                    .map_err(|e| format!("failed to load SigLIP model: {e}"))?;
                    CachedClassifier::SigLip(siglip)
                }
            };
            self.cached_classifier = Some((key, clf));
        }
        self.cached_classifier
            .as_mut()
            .map(|(_, clf)| clf)
            .ok_or_else(|| "internal error: classifier missing after cache insert".to_string())
    }

    fn canonical_device_key(&mut self, dev_pref: geoai_candle::DevicePreference) -> String {
        let pref_key = format!("{dev_pref:?}");
        if let Some(cached) = self.resolved_devices.get(&pref_key) {
            return cached.clone();
        }
        let resolved = match geoai_candle::resolve_device(dev_pref) {
            Ok(dev) => format!("{dev:?}"),
            Err(_) => pref_key.clone(),
        };
        self.resolved_devices.insert(pref_key, resolved.clone());
        resolved
    }
}

#[cfg(feature = "candle")]
impl Default for CandleModelProvider {
    fn default() -> Self {
        Self::new("auto")
    }
}

#[cfg(feature = "candle")]
fn file_fingerprint(path: Option<&Path>) -> String {
    match path {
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
    }
}

#[cfg(feature = "candle")]
impl ModelProvider for CandleModelProvider {
    type Segmenter = geoai_candle::CandleSam;

    fn list_models(&self) -> Vec<ModelStatus> {
        geoai_candle::all_presets()
            .iter()
            .map(|spec| {
                let local_path =
                    geoai_candle::cached_preset_path(spec.slug).map(|p| p.display().to_string());
                ModelStatus {
                    family: spec.family.into(),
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
            + usize::from(self.cached_dinov2.is_some())
            + usize::from(self.cached_segformer.is_some())
            + usize::from(self.cached_classifier.is_some())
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
        let weights_key = file_fingerprint(weights);
        let dev_key = self.canonical_device_key(dev_pref);
        let key = format!("{}|{}|{}", sam_model.slug(), weights_key, dev_key);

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
                None => {
                    if self.offline {
                        return Err(
                            "offline mode is enabled (--offline); provide local `weights` instead of downloading from Hugging Face Hub"
                                .into(),
                        );
                    }
                    geoai_candle::CandleSam::from_hub(sam_model, dev_pref)
                }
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

    fn run_change_detect(
        &mut self,
        req: &ChangeDetectRequest,
        model: &str,
        weights: Option<&Path>,
        device: Option<&str>,
    ) -> std::result::Result<ChangeDetectOutput, String> {
        let dino_model: geoai_candle::DinoV2Model = model.parse().map_err(|e| format!("{e}"))?;
        let dev_str = device.unwrap_or(&self.default_device);
        let dev_pref: geoai_candle::DevicePreference =
            dev_str.parse().map_err(|e| format!("{e}"))?;
        let key = format!(
            "{}|{}|{}",
            dino_model.slug(),
            file_fingerprint(weights),
            self.canonical_device_key(dev_pref)
        );
        if self.cached_dinov2.as_ref().map(|(k, _)| k.as_str()) != Some(key.as_str()) {
            let embedder = match weights {
                Some(path) => {
                    geoai_candle::CandleDinoV2::from_safetensors_file(dino_model, path, dev_pref)
                }
                None => {
                    if self.offline {
                        return Err(
                            "offline mode is enabled (--offline); provide local `weights` instead of downloading from Hugging Face Hub"
                                .into(),
                        );
                    }
                    geoai_candle::CandleDinoV2::from_hub(dino_model, dev_pref)
                }
            }
            .map_err(|e| format!("failed to load DINOv2 model `{model}`: {e}"))?;
            self.cached_dinov2 = Some((key, embedder));
        }
        let (_, embedder) = self
            .cached_dinov2
            .as_mut()
            .ok_or_else(|| "internal error: DINOv2 missing after cache insert".to_string())?;
        geoai::change_detect_rasters(embedder, req)
            .map_err(|e| format!("change detection failed: {e}"))
    }

    fn run_semantic_segment(
        &mut self,
        req: &SemanticSegmentRequest,
        repo: Option<&str>,
        model: Option<&str>,
        weights: Option<&Path>,
        config: Option<&Path>,
        num_classes: usize,
        device: Option<&str>,
    ) -> std::result::Result<SemanticSegmentOutput, String> {
        if weights.is_none() && (model.is_some() || config.is_some()) {
            return Err(
                "`model` and `config` require `weights`; pass `repo` to load a Hugging Face SegFormer model"
                    .into(),
            );
        }
        if weights.is_some() && repo.is_some() {
            return Err("`repo` cannot be combined with local `weights`".into());
        }
        if config.is_some() && model.is_some() {
            return Err(
                "`model` cannot be combined with `config` (config.json defines the architecture)"
                    .into(),
            );
        }

        let dev_str = device.unwrap_or(&self.default_device);
        let dev_pref: geoai_candle::DevicePreference =
            dev_str.parse().map_err(|e| format!("{e}"))?;
        let resolved_repo = if weights.is_some() {
            ""
        } else {
            repo.unwrap_or("nvidia/segformer-b0-finetuned-ade-512-512")
        };
        let resolved_preset = if weights.is_some() && config.is_none() {
            let p: geoai_candle::SegFormerModel = model
                .unwrap_or("segformer-b0")
                .parse()
                .map_err(|e| format!("{e}"))?;
            p.slug()
        } else {
            ""
        };
        let key = format!(
            "{resolved_repo}|{resolved_preset}|{}|{}|{num_classes}|{}",
            file_fingerprint(weights),
            file_fingerprint(config),
            self.canonical_device_key(dev_pref)
        );
        if self.cached_segformer.as_ref().map(|(k, _)| k.as_str()) != Some(key.as_str()) {
            let segmenter = if let Some(weights_path) = weights {
                if let Some(cfg_path) = config {
                    geoai_candle::CandleSegFormer::from_files(weights_path, cfg_path, dev_pref)
                } else {
                    let preset: geoai_candle::SegFormerModel = model
                        .unwrap_or("segformer-b0")
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    geoai_candle::CandleSegFormer::from_preset_file(
                        preset,
                        num_classes,
                        Vec::new(),
                        weights_path,
                        dev_pref,
                    )
                }
            } else {
                if self.offline {
                    return Err(
                        "offline mode is enabled (--offline); provide local `weights` instead of downloading from Hugging Face Hub"
                            .into(),
                    );
                }
                let repo_id = repo.unwrap_or("nvidia/segformer-b0-finetuned-ade-512-512");
                geoai_candle::CandleSegFormer::from_hf_repo(repo_id, dev_pref)
            }
            .map_err(|e| format!("failed to load SegFormer model: {e}"))?;
            self.cached_segformer = Some((key, segmenter));
        }
        let (_, segmenter) = self
            .cached_segformer
            .as_mut()
            .ok_or_else(|| "internal error: SegFormer missing after cache insert".to_string())?;
        geoai::semantic_segment_raster(segmenter, req)
            .map_err(|e| format!("semantic segmentation failed: {e}"))
    }

    fn run_classify(
        &mut self,
        req: &ClassifyRequest,
        model: &str,
        weights: Option<&Path>,
        tokenizer: Option<&Path>,
        device: Option<&str>,
    ) -> std::result::Result<ClassifyOutput, String> {
        let clf = self.ensure_classifier(model, weights, tokenizer, device)?;
        match clf {
            CachedClassifier::Clip(c) => geoai::classify_raster(c, req),
            CachedClassifier::SigLip(s) => geoai::classify_raster(s, req),
        }
        .map_err(|e| format!("classification failed: {e}"))
    }

    fn run_search(
        &mut self,
        req: &SearchRequest,
        model: &str,
        weights: Option<&Path>,
        tokenizer: Option<&Path>,
        device: Option<&str>,
    ) -> std::result::Result<SearchOutput, String> {
        let clf = self.ensure_classifier(model, weights, tokenizer, device)?;
        match clf {
            CachedClassifier::Clip(c) => geoai::search_raster(c, req),
            CachedClassifier::SigLip(s) => geoai::search_raster(s, req),
        }
        .map_err(|e| format!("visual search failed: {e}"))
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
        },
        {
            "name": "change_detect_rasters",
            "description": "Run dense DINOv2 patch-embedding change detection between two co-registered georeferenced rasters, writing a continuous Float32 cosine-distance GeoTIFF and optional thresholded change polygons.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "before_path": {
                        "type": "string",
                        "description": "Earlier ('before') raster path or remote COG URL."
                    },
                    "after_path": {
                        "type": "string",
                        "description": "Later ('after') raster path or remote COG URL."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output Float32 GeoTIFF path for continuous cosine-distance change intensity."
                    },
                    "polygons_path": {
                        "type": "string",
                        "description": "Optional output vector path (.geojson, .gpkg, .fgb) for thresholded change polygons."
                    },
                    "threshold": {
                        "type": "number",
                        "default": 0.35,
                        "description": "Cosine-distance change threshold (0.0..=1.0) used when polygons_path is set."
                    },
                    "model": {
                        "type": "string",
                        "default": "dinov2-small",
                        "description": "DINOv2 preset slug (dinov2-small, dinov2-base, dinov2-large)."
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
                        "maxItems": 3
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
                    "aoi": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional area of interest [min_x, min_y, max_x, max_y]."
                    },
                    "aoi_crs": {
                        "type": "string",
                        "description": "Optional CRS of aoi (for example 'EPSG:4326'). Defaults to the raster CRS."
                    },
                    "tile_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 518
                    },
                    "overlap": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 64
                    },
                    "layer": {
                        "type": "string",
                        "default": "changes",
                        "description": "Change polygon layer name. Applies only when polygons_path is set."
                    },
                    "simplify": {
                        "type": "number",
                        "description": "Optional Douglas-Peucker simplification tolerance in map units. Applies only when polygons_path is set."
                    },
                    "sieve": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "Minimum region size in pixels kept before polygonization (0 disables). Applies only when polygons_path is set."
                    },
                    "min_area": {
                        "type": "number",
                        "description": "Optional minimum polygon area in squared map units. Applies only when polygons_path is set."
                    },
                    "eight_connected": {
                        "type": "boolean",
                        "default": false,
                        "description": "Connect diagonal pixels when polygonizing. Applies only when polygons_path is set."
                    },
                    "dst_crs": {
                        "type": "string",
                        "description": "Optional destination CRS for change polygons (for example 'EPSG:4326'); the GeoTIFF keeps the raster CRS. Applies only when polygons_path is set."
                    }
                },
                "required": ["before_path", "after_path", "output_path"],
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
            "name": "semantic_segment_raster",
            "description": "Run tiled SegFormer semantic segmentation on a local or remote raster, writing a UInt16 class GeoTIFF (.tif) or polygonized class vectors (.gpkg, .geojson, .fgb, .parquet, .shp).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raster_path": {
                        "type": "string",
                        "description": "Local raster path or remote COG URL."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Output path (.tif for UInt16 class raster, or .gpkg/.geojson/.fgb/.parquet/.shp for polygons)."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Hugging Face repo ID (default: nvidia/segformer-b0-finetuned-ade-512-512)."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional SegFormer preset (segformer-b0..b5) used with local weights without config."
                    },
                    "weights": {
                        "type": "string",
                        "description": "Optional local .safetensors weights path."
                    },
                    "config": {
                        "type": "string",
                        "description": "Optional local config.json path (used with weights)."
                    },
                    "num_classes": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 150
                    },
                    "device": {
                        "type": "string"
                    },
                    "bands": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "minItems": 3,
                        "maxItems": 3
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
                    "aoi": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional area of interest [min_x, min_y, max_x, max_y]."
                    },
                    "aoi_crs": {
                        "type": "string",
                        "description": "Optional CRS of aoi (for example 'EPSG:4326'). Defaults to the raster CRS."
                    },
                    "tile_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 512
                    },
                    "overlap": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 64
                    },
                    "background_class": {
                        "type": "integer",
                        "minimum": 0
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
        },
        {
            "name": "classify_raster",
            "description": "Run zero-shot vision-language classification (CLIP or SigLIP) on a local GeoTIFF or remote COG URL against candidate text labels.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raster_path": {
                        "type": "string",
                        "description": "Local raster path or remote COG URL."
                    },
                    "labels": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "description": "Candidate text labels to rank against the raster."
                    },
                    "model": {
                        "type": "string",
                        "default": "clip-vit-b-32",
                        "description": "Zero-shot model slug (clip-vit-b-32 or siglip-base-224)."
                    },
                    "weights": {
                        "type": "string",
                        "description": "Optional local .safetensors weights path (requires tokenizer)."
                    },
                    "tokenizer": {
                        "type": "string",
                        "description": "Optional local tokenizer.json path (requires weights)."
                    },
                    "device": {
                        "type": "string"
                    },
                    "bands": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "minItems": 3,
                        "maxItems": 3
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
                    "aoi": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional area of interest [min_x, min_y, max_x, max_y]."
                    },
                    "aoi_crs": {
                        "type": "string",
                        "description": "Optional CRS of aoi (for example 'EPSG:4326'). Defaults to the raster CRS."
                    },
                    "max_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1024
                    }
                },
                "required": ["raster_path", "labels"],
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
            "name": "search_raster",
            "description": "Run tiled zero-shot visual search (CLIP or SigLIP) across a local GeoTIFF or remote COG for a natural-language query, returning top-K matching tile bounds/scores and optional footprint vectors.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raster_path": {
                        "type": "string",
                        "description": "Local raster path or remote COG URL."
                    },
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Natural-language visual query (for example 'solar panels' or 'swimming pool')."
                    },
                    "model": {
                        "type": "string",
                        "default": "clip-vit-b-32",
                        "description": "Zero-shot model slug (clip-vit-b-32 or siglip-base-224)."
                    },
                    "weights": {
                        "type": "string",
                        "description": "Optional local .safetensors weights path (requires tokenizer)."
                    },
                    "tokenizer": {
                        "type": "string",
                        "description": "Optional local tokenizer.json path (requires weights)."
                    },
                    "device": {
                        "type": "string"
                    },
                    "bands": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "minItems": 3,
                        "maxItems": 3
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
                    "aoi": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional area of interest [min_x, min_y, max_x, max_y]."
                    },
                    "aoi_crs": {
                        "type": "string",
                        "description": "Optional CRS of aoi (for example 'EPSG:4326'). Defaults to the raster CRS."
                    },
                    "tile_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 512
                    },
                    "overlap": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 10
                    },
                    "min_score": {
                        "type": "number"
                    },
                    "batch_size": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 16
                    },
                    "layer": {
                        "type": "string",
                        "default": "search_hits"
                    },
                    "dst_crs": {
                        "type": "string"
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional output vector path (.geojson, .gpkg, .fgb, .parquet, .shp) for ranked tile footprints."
                    },
                    "include_geojson": {
                        "type": "boolean",
                        "default": false
                    }
                },
                "required": ["raster_path", "query"],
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangeDetectRasterArgs {
    before_path: String,
    after_path: String,
    output_path: String,
    polygons_path: Option<String>,
    #[serde(default = "default_change_threshold")]
    threshold: f32,
    #[serde(default = "default_dinov2_model")]
    model: String,
    weights: Option<String>,
    device: Option<String>,
    bands: Option<[usize; 3]>,
    #[serde(default)]
    stretch: Option<String>,
    overview: Option<usize>,
    aoi: Option<[f64; 4]>,
    aoi_crs: Option<String>,
    #[serde(default = "default_dinov2_tile_size")]
    tile_size: usize,
    #[serde(default = "default_small_overlap")]
    overlap: usize,
    #[serde(default = "default_change_layer")]
    layer: String,
    simplify: Option<f64>,
    #[serde(default)]
    sieve: usize,
    min_area: Option<f64>,
    #[serde(default)]
    eight_connected: bool,
    dst_crs: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SemanticSegmentRasterArgs {
    raster_path: String,
    output_path: String,
    repo: Option<String>,
    model: Option<String>,
    weights: Option<String>,
    config: Option<String>,
    #[serde(default = "default_num_classes")]
    num_classes: usize,
    device: Option<String>,
    bands: Option<[usize; 3]>,
    #[serde(default)]
    stretch: Option<String>,
    overview: Option<usize>,
    aoi: Option<[f64; 4]>,
    aoi_crs: Option<String>,
    #[serde(default = "default_segformer_tile_size")]
    tile_size: usize,
    #[serde(default = "default_small_overlap")]
    overlap: usize,
    background_class: Option<u16>,
    #[serde(default = "default_layer")]
    layer: String,
    simplify: Option<f64>,
    #[serde(default)]
    sieve: usize,
    min_area: Option<f64>,
    dst_crs: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClassifyRasterArgs {
    raster_path: String,
    labels: Vec<String>,
    #[serde(default = "default_clip_model")]
    model: String,
    weights: Option<String>,
    tokenizer: Option<String>,
    device: Option<String>,
    bands: Option<[usize; 3]>,
    #[serde(default)]
    stretch: Option<String>,
    overview: Option<usize>,
    aoi: Option<[f64; 4]>,
    aoi_crs: Option<String>,
    #[serde(default = "default_tile_size")]
    max_size: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchRasterArgs {
    raster_path: String,
    query: String,
    #[serde(default = "default_clip_model")]
    model: String,
    weights: Option<String>,
    tokenizer: Option<String>,
    device: Option<String>,
    bands: Option<[usize; 3]>,
    #[serde(default)]
    stretch: Option<String>,
    overview: Option<usize>,
    aoi: Option<[f64; 4]>,
    aoi_crs: Option<String>,
    #[serde(default = "default_search_tile_size")]
    tile_size: usize,
    #[serde(default)]
    overlap: usize,
    #[serde(default = "default_top_k")]
    top_k: usize,
    min_score: Option<f32>,
    #[serde(default = "default_batch_size")]
    batch_size: usize,
    #[serde(default = "default_search_layer")]
    layer: String,
    dst_crs: Option<String>,
    output_path: Option<String>,
    #[serde(default)]
    include_geojson: bool,
}

fn default_search_tile_size() -> usize {
    512
}

fn default_top_k() -> usize {
    10
}

fn default_batch_size() -> usize {
    16
}

fn default_search_layer() -> String {
    "search_hits".into()
}

fn default_change_layer() -> String {
    "changes".to_string()
}

fn default_change_threshold() -> f32 {
    0.35
}

fn default_dinov2_model() -> String {
    "dinov2-small".into()
}

fn default_dinov2_tile_size() -> usize {
    518
}

fn default_segformer_tile_size() -> usize {
    512
}

fn default_small_overlap() -> usize {
    64
}

fn default_num_classes() -> usize {
    150
}

fn default_clip_model() -> String {
    "clip-vit-b-32".into()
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

fn path_to_utf8_string(path: PathBuf, label: &str) -> std::result::Result<String, String> {
    path.into_os_string()
        .into_string()
        .map_err(|_| format!("resolved {label} is not valid UTF-8"))
}

fn validate_output_path(
    path: &str,
    allowed_dir: Option<&std::result::Result<PathBuf, String>>,
) -> std::result::Result<String, String> {
    let Some(base_res) = allowed_dir else {
        return Ok(path.to_string());
    };
    let canonical_base = base_res.as_ref().map_err(Clone::clone)?;
    let target = Path::new(path);
    let file_name = target
        .file_name()
        .ok_or_else(|| format!("output_path `{path}` must include a file name"))?;
    let resolved_parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()
        .map_err(|e| format!("output directory for `{path}` does not exist: {e}"))?;
    if !resolved_parent.starts_with(canonical_base) {
        return Err(format!(
            "output_path `{path}` is outside the configured output directory `{}`",
            canonical_base.display()
        ));
    }
    let resolved_target = resolved_parent.join(file_name);
    if let Ok(meta) = std::fs::symlink_metadata(&resolved_target) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "output_path `{path}` cannot target a symbolic link when output_dir is set"
            ));
        }
        let canonical_target = resolved_target
            .canonicalize()
            .map_err(|e| format!("failed to resolve output_path `{path}`: {e}"))?;
        if !canonical_target.starts_with(canonical_base) {
            return Err(format!(
                "output_path `{path}` resolves outside the configured output directory `{}`",
                canonical_base.display()
            ));
        }
    }
    // Also reject pre-existing symlinks on multi-file vector/SQLite sidecar paths.
    let lower = path.to_ascii_lowercase();
    let mut sidecars: Vec<PathBuf> = Vec::new();
    if lower.ends_with(".shp") {
        for ext in ["dbf", "shx", "prj", "cpg"] {
            sidecars.push(resolved_target.with_extension(ext));
        }
    } else if lower.ends_with(".gpkg") {
        for suffix in ["-wal", "-shm"] {
            let mut os = resolved_target.as_os_str().to_os_string();
            os.push(suffix);
            sidecars.push(PathBuf::from(os));
        }
    }
    for sidecar in sidecars {
        if let Ok(meta) = std::fs::symlink_metadata(&sidecar)
            && meta.file_type().is_symlink()
        {
            return Err(format!(
                "output sidecar `{}` cannot be a symbolic link when output_dir is set",
                sidecar.display()
            ));
        }
    }
    path_to_utf8_string(resolved_target, "output_path")
}

const MAX_MCP_TILE_SIZE: usize = 4096;
const MAX_MCP_POINTS_PER_SIDE: usize = 64;
const MAX_MCP_MAX_SIZE: usize = 4096;
const MAX_MCP_PROMPTS: usize = 1024;
const MAX_MCP_SEARCH_TOP_K: usize = 256;
const MAX_MCP_SEARCH_BATCH_SIZE: usize = 128;

fn is_remote_uri(path: &str) -> bool {
    if let Some((scheme, _)) = path.split_once("://") {
        !scheme.is_empty()
            && !scheme.eq_ignore_ascii_case("file")
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    } else {
        false
    }
}

fn is_file_uri(path: &str) -> bool {
    path.get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file://"))
}

fn validate_input_path(
    path: &str,
    policy: &AccessPolicy,
    allow_remote_uri: bool,
) -> std::result::Result<String, String> {
    if path.starts_with("/vsi") && (!policy.allow_remote || !policy.input_dirs.is_empty()) {
        return Err(format!(
            "virtual filesystem path `{path}` is disallowed when --no-remote or --input-dir is configured"
        ));
    }
    if is_remote_uri(path) {
        if !allow_remote_uri {
            return Err(format!(
                "expected a local file path, got remote URI `{path}`"
            ));
        }
        if !policy.allow_remote {
            return Err(format!(
                "remote raster URI `{path}` is disallowed when --no-remote is enabled"
            ));
        }
        return Ok(path.to_string());
    }
    if policy.input_dirs.is_empty() {
        return Ok(path.to_string());
    }
    if is_file_uri(path) {
        return Err(format!(
            "file:// URI `{path}` is disallowed when --input-dir is configured; pass a local file path"
        ));
    }
    let canonical_target = Path::new(path)
        .canonicalize()
        .map_err(|e| format!("failed to resolve input path `{path}`: {e}"))?;
    let mut allowed = false;
    for dir_res in &policy.input_dirs {
        let canonical_root = dir_res.as_ref().map_err(Clone::clone)?;
        if canonical_target.starts_with(canonical_root) {
            allowed = true;
            break;
        }
    }
    if !allowed {
        return Err(format!(
            "input path `{path}` is outside the configured --input-dir allowlist"
        ));
    }
    path_to_utf8_string(canonical_target, "input_path")
}

/// Executes a single MCP tool call and returns a JSON payload string or an error message.
pub(crate) fn dispatch_tool<P: ModelProvider>(
    name: &str,
    arguments: Value,
    provider: &mut P,
    tile_cache: &mut TileEmbeddingCache<<P::Segmenter as Segmenter>::Embeddings>,
    policy: &AccessPolicy,
) -> std::result::Result<Value, String> {
    let allowed_output_dir = policy.output_dir.as_ref();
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
            let raster_path = validate_input_path(&args.raster_path, policy, true)?;
            let raster = GeoRaster::open(&raster_path)
                .map_err(|e| format!("failed to open raster `{raster_path}`: {e}"))?;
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
                    "tile_count": grid.tile_count(),
                }
            }))
        }
        "segment_prompts" => {
            let args: SegmentPromptsArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid segment_prompts arguments: {e}"))?;
            let raster_path = validate_input_path(&args.raster_path, policy, true)?;
            let prompts_file = args
                .prompts_file
                .as_deref()
                .map(|p| validate_input_path(p, policy, false))
                .transpose()?;
            let weights = args
                .weights
                .as_deref()
                .map(|w| validate_input_path(w, policy, false))
                .transpose()?;
            if args.tile_size == 0 || args.tile_size > MAX_MCP_TILE_SIZE {
                return Err(format!(
                    "tile_size ({}) must be in 1..={MAX_MCP_TILE_SIZE}",
                    args.tile_size
                ));
            }
            let total_prompts = args.points.len() + args.bg_points.len() + args.boxes.len();
            if total_prompts > MAX_MCP_PROMPTS {
                return Err(format!(
                    "too many prompts ({total_prompts}); limit is {MAX_MCP_PROMPTS}"
                ));
            }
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
            if let Some(ref vector_path) = prompts_file {
                let raster = GeoRaster::open(&raster_path)
                    .map_err(|e| format!("failed to open raster `{raster_path}`: {e}"))?;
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

            let output_path = args
                .output_path
                .as_deref()
                .map(|p| validate_output_path(p, allowed_output_dir))
                .transpose()?;

            let stretch = parse_stretch(args.stretch.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;

            let mut req = SegmentRequest::new(raster_path, prompts);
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

            let weights_path = weights.as_deref().map(PathBuf::from);
            let (model_key, segmenter) = provider.load_segmenter(
                &args.model,
                weights_path.as_deref(),
                args.device.as_deref(),
            )?;

            let cached_out = segment_raster_cached(segmenter, tile_cache, &model_key, &req)
                .map_err(|e| format!("segmentation failed: {e}"))?;
            let output = cached_out.output;

            if let Some(ref out_path) = output_path {
                output
                    .write_output(out_path)
                    .map_err(|e| format!("failed to write output `{out_path}`: {e}"))?;
            }

            let include_geojson = args.include_geojson.unwrap_or(output_path.is_none());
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
            let raster_path = validate_input_path(&args.raster_path, policy, true)?;
            let weights = args
                .weights
                .as_deref()
                .map(|w| validate_input_path(w, policy, false))
                .transpose()?;
            if args.tile_size == 0 || args.tile_size > MAX_MCP_TILE_SIZE {
                return Err(format!(
                    "tile_size ({}) must be in 1..={MAX_MCP_TILE_SIZE}",
                    args.tile_size
                ));
            }
            if args.points_per_side == 0 || args.points_per_side > MAX_MCP_POINTS_PER_SIDE {
                return Err(format!(
                    "points_per_side ({}) must be in 1..={MAX_MCP_POINTS_PER_SIDE}",
                    args.points_per_side
                ));
            }
            let output_path = validate_output_path(&args.output_path, allowed_output_dir)?;

            let aoi_crs = parse_crs(args.aoi_crs.as_deref())?;
            let stretch = parse_stretch(args.stretch.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;

            let mut req = AutoMaskRequest::new(raster_path);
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

            let weights_path = weights.as_deref().map(PathBuf::from);
            let (_model_key, segmenter) = provider.load_segmenter(
                &args.model,
                weights_path.as_deref(),
                args.device.as_deref(),
            )?;

            let output =
                auto_mask_raster(segmenter, &req).map_err(|e| format!("auto-mask failed: {e}"))?;
            output
                .write_output(&output_path)
                .map_err(|e| format!("failed to write output `{output_path}`: {e}"))?;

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
        "change_detect_rasters" => {
            let args: ChangeDetectRasterArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid change_detect_rasters arguments: {e}"))?;
            let before_path = validate_input_path(&args.before_path, policy, true)?;
            let after_path = validate_input_path(&args.after_path, policy, true)?;
            let weights = args
                .weights
                .as_deref()
                .map(|w| validate_input_path(w, policy, false))
                .transpose()?;
            if args.tile_size == 0 || args.tile_size > MAX_MCP_TILE_SIZE {
                return Err(format!(
                    "tile_size ({}) must be in 1..={MAX_MCP_TILE_SIZE}",
                    args.tile_size
                ));
            }
            let output_path = validate_output_path(&args.output_path, allowed_output_dir)?;
            let polygons_path = args
                .polygons_path
                .as_deref()
                .map(|p| validate_output_path(p, allowed_output_dir))
                .transpose()?;
            let stretch = parse_stretch(args.stretch.as_deref())?;
            let aoi_crs = parse_crs(args.aoi_crs.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;
            let mut req = ChangeDetectRequest::new(&before_path, &after_path);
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
            req.vectorize = VectorizeOptions {
                layer_name: args.layer,
                simplify_tolerance: args.simplify,
                sieve_threshold: args.sieve,
                min_area_map: args.min_area,
                eight_connected: args.eight_connected,
                dst_crs,
                ..VectorizeOptions::default()
            };
            if polygons_path.is_some() {
                req.threshold = Some(args.threshold);
            }
            let weights_path = weights.as_deref().map(PathBuf::from);
            let out = provider.run_change_detect(
                &req,
                &args.model,
                weights_path.as_deref(),
                args.device.as_deref(),
            )?;
            out.write_change_raster(&output_path)
                .map_err(|e| format!("failed to write change map `{output_path}`: {e}"))?;
            let polygon_count = if let Some(ref poly_path) = polygons_path {
                out.write_polygons(poly_path)
                    .map_err(|e| format!("failed to write polygons `{poly_path}`: {e}"))?;
                out.layer.as_ref().map_or(0, |l| l.features.len())
            } else {
                0
            };
            let polygon_crs = out
                .layer
                .as_ref()
                .and_then(|l| l.crs_epsg().map(|e| format!("EPSG:{e}")));
            Ok(json!({
                "output_path": args.output_path,
                "polygons_path": args.polygons_path,
                "polygon_count": polygon_count,
                "polygon_crs": polygon_crs,
                "width": out.width,
                "height": out.height,
                "tile_count": out.tile_count,
                "mean_change": out.mean_change,
                "max_change": out.max_change,
            }))
        }
        "semantic_segment_raster" => {
            let args: SemanticSegmentRasterArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid semantic_segment_raster arguments: {e}"))?;
            let raster_path = validate_input_path(&args.raster_path, policy, true)?;
            let weights = args
                .weights
                .as_deref()
                .map(|w| validate_input_path(w, policy, false))
                .transpose()?;
            let config = args
                .config
                .as_deref()
                .map(|c| validate_input_path(c, policy, false))
                .transpose()?;
            if args.tile_size == 0 || args.tile_size > MAX_MCP_TILE_SIZE {
                return Err(format!(
                    "tile_size ({}) must be in 1..={MAX_MCP_TILE_SIZE}",
                    args.tile_size
                ));
            }
            let output_path = validate_output_path(&args.output_path, allowed_output_dir)?;
            let stretch = parse_stretch(args.stretch.as_deref())?;
            let aoi_crs = parse_crs(args.aoi_crs.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;
            let lower_out = output_path.to_ascii_lowercase();
            let is_raster_out = lower_out.ends_with(".tif") || lower_out.ends_with(".tiff");

            let mut req = SemanticSegmentRequest::new(&raster_path);
            req.aoi = args.aoi.map(|b| (b[0], b[1], b[2], b[3]));
            req.aoi_crs = aoi_crs;
            req.polygonize = !is_raster_out;
            req.read = RasterReadConfig {
                bands: args.bands,
                stretch,
                overview: args.overview,
            };
            req.tile_grid = TileGridConfig {
                tile_size: args.tile_size,
                overlap: args.overlap,
            };
            req.background_class = args.background_class;
            req.vectorize = VectorizeOptions {
                layer_name: args.layer,
                simplify_tolerance: args.simplify,
                sieve_threshold: args.sieve,
                min_area_map: args.min_area,
                dst_crs,
                ..VectorizeOptions::default()
            };
            let weights_path = weights.as_deref().map(PathBuf::from);
            let config_path = config.as_deref().map(PathBuf::from);
            let out = provider.run_semantic_segment(
                &req,
                args.repo.as_deref(),
                args.model.as_deref(),
                weights_path.as_deref(),
                config_path.as_deref(),
                args.num_classes,
                args.device.as_deref(),
            )?;
            out.write_output(&output_path)
                .map_err(|e| format!("failed to write output `{output_path}`: {e}"))?;
            Ok(json!({
                "output_path": args.output_path,
                "width": out.width,
                "height": out.height,
                "tile_count": out.tile_count,
                "classes_found": out.class_histogram.len(),
                "class_histogram": out.class_histogram,
                "feature_count": if is_raster_out { 0 } else { out.layer.features.len() },
            }))
        }
        "classify_raster" => {
            let args: ClassifyRasterArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid classify_raster arguments: {e}"))?;
            let raster_path = validate_input_path(&args.raster_path, policy, true)?;
            let weights = args
                .weights
                .as_deref()
                .map(|w| validate_input_path(w, policy, false))
                .transpose()?;
            let tokenizer = args
                .tokenizer
                .as_deref()
                .map(|t| validate_input_path(t, policy, false))
                .transpose()?;
            if args.labels.is_empty() {
                return Err("classify_raster requires at least one label".into());
            }
            if args.max_size == 0 || args.max_size > MAX_MCP_MAX_SIZE {
                return Err(format!(
                    "max_size ({}) must be in 1..={MAX_MCP_MAX_SIZE}",
                    args.max_size
                ));
            }
            let stretch = parse_stretch(args.stretch.as_deref())?;
            let aoi_crs = parse_crs(args.aoi_crs.as_deref())?;
            let mut req = ClassifyRequest::new(&raster_path, args.labels);
            req.aoi = args.aoi.map(|b| (b[0], b[1], b[2], b[3]));
            req.aoi_crs = aoi_crs;
            req.read = RasterReadConfig {
                bands: args.bands,
                stretch,
                overview: args.overview,
            };
            req.max_size = args.max_size;
            let weights_path = weights.as_deref().map(PathBuf::from);
            let tokenizer_path = tokenizer.as_deref().map(PathBuf::from);
            let out = provider.run_classify(
                &req,
                &args.model,
                weights_path.as_deref(),
                tokenizer_path.as_deref(),
                args.device.as_deref(),
            )?;
            let scores: Vec<Value> = out
                .scores
                .iter()
                .map(|s| {
                    json!({
                        "label": s.label,
                        "score": s.score,
                        "logit": s.logit,
                    })
                })
                .collect();
            Ok(json!({
                "raster_path": args.raster_path,
                "model": args.model,
                "scores": scores,
            }))
        }
        "search_raster" => {
            let args: SearchRasterArgs = serde_json::from_value(arguments)
                .map_err(|e| format!("invalid search_raster arguments: {e}"))?;
            let raster_path = validate_input_path(&args.raster_path, policy, true)?;
            let weights = args
                .weights
                .as_deref()
                .map(|w| validate_input_path(w, policy, false))
                .transpose()?;
            let tokenizer = args
                .tokenizer
                .as_deref()
                .map(|t| validate_input_path(t, policy, false))
                .transpose()?;
            if args.query.trim().is_empty() {
                return Err("search_raster requires a non-empty `query`".into());
            }
            if args.tile_size == 0 || args.tile_size > MAX_MCP_TILE_SIZE {
                return Err(format!(
                    "tile_size ({}) must be in 1..={MAX_MCP_TILE_SIZE}",
                    args.tile_size
                ));
            }
            if args.top_k == 0 || args.top_k > MAX_MCP_SEARCH_TOP_K {
                return Err(format!(
                    "top_k ({}) must be in 1..={MAX_MCP_SEARCH_TOP_K}",
                    args.top_k
                ));
            }
            if args.batch_size == 0 || args.batch_size > MAX_MCP_SEARCH_BATCH_SIZE {
                return Err(format!(
                    "batch_size ({}) must be in 1..={MAX_MCP_SEARCH_BATCH_SIZE}",
                    args.batch_size
                ));
            }
            let output_path = args
                .output_path
                .as_deref()
                .map(|p| validate_output_path(p, allowed_output_dir))
                .transpose()?;
            let stretch = parse_stretch(args.stretch.as_deref())?;
            let aoi_crs = parse_crs(args.aoi_crs.as_deref())?;
            let dst_crs = parse_crs(args.dst_crs.as_deref())?;

            let mut req = SearchRequest::new(&raster_path, &args.query);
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
            req.top_k = args.top_k;
            req.min_score = args.min_score;
            req.batch_size = args.batch_size;
            req.dst_crs = dst_crs;
            req.layer_name = args.layer;

            let weights_path = weights.as_deref().map(PathBuf::from);
            let tokenizer_path = tokenizer.as_deref().map(PathBuf::from);
            let out = provider.run_search(
                &req,
                &args.model,
                weights_path.as_deref(),
                tokenizer_path.as_deref(),
                args.device.as_deref(),
            )?;

            if let Some(ref out_path) = output_path {
                out.write_vector(out_path)
                    .map_err(|e| format!("failed to write output `{out_path}`: {e}"))?;
            }

            let mut resp = json!({
                "raster_path": args.raster_path,
                "query": out.query,
                "model": args.model,
                "tile_count": out.tile_count,
                "hits": out.hits,
            });
            if let Some(out_path) = args.output_path {
                resp["output_path"] = Value::String(out_path);
            }
            if args.include_geojson {
                let geojson_str = out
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
