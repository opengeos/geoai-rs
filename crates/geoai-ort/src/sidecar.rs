use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use geoai_core::{ImageTile, RasterTile};
use serde::{Deserialize, Serialize};

use crate::{OrtError, Result};

/// Safety limit on allocated ONNX input tensor elements (`256M` floats = `1 GiB`).
const MAX_TENSOR_ELEMENTS: usize = 256 * 1024 * 1024;

/// Task type declared in a Python `geoai` `<model>.onnx.json` sidecar file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum OnnxTask {
    /// Per-pixel semantic segmentation (`"segmentation"` or `"semantic-segmentation"`).
    #[default]
    #[serde(alias = "segmentation", alias = "semantic_segmentation")]
    SemanticSegmentation,
    /// Whole-image or tile classification (`"classification"` or `"image-classification"`).
    #[serde(alias = "classification", alias = "image_classification")]
    ImageClassification,
    /// Bounding-box object detection (`"object-detection"` or `"detection"`).
    #[serde(alias = "detection", alias = "object_detection")]
    ObjectDetection,
    /// Pixel-wise regression / depth estimation / super-resolution.
    #[serde(alias = "depth-estimation", alias = "super_resolution")]
    Regression,
}

/// Bounding-box coordinate encoding produced by ONNX object detection models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BoxFormat {
    /// Normalized `[cx, cy, w, h]` in `[0, 1]` relative to model input size (DETR / GroundingDINO).
    #[default]
    CxcywhNorm,
    /// Absolute `[x1, y1, x2, y2]` in model input pixel coordinates.
    XyxyPx,
    /// Normalized `[x1, y1, x2, y2]` in `[0, 1]` relative to model input size.
    XyxyNorm,
}

/// Represents either a single scalar percentile rank (e.g. `2.0`) or precomputed per-channel
/// intensity bounds exported by Python `geoai` (e.g. `[10.0, 20.0, 30.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScalarOrVec {
    /// Single scalar value.
    Scalar(f32),
    /// Per-channel array of precomputed values.
    PerChannel(Vec<f32>),
}

/// Normalization configuration matching Python `geoai/onnx.py` sidecar JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OnnxNormalization {
    /// Normalization strategy (`"zscore"`, `"minmax"`, `"percentile"`, `"welford"`, `"both"`).
    #[serde(default, alias = "mode")]
    pub method: Option<String>,
    /// Per-channel mean values (used by `"zscore"`, `"welford"`, `"both"`).
    #[serde(default)]
    pub mean: Option<Vec<f32>>,
    /// Alternate key spelling written by some Python `geoai` exporters.
    #[serde(default)]
    pub means: Option<Vec<f32>>,
    /// Per-channel standard deviations (used by `"zscore"`, `"welford"`, `"both"`).
    #[serde(default)]
    pub std: Option<Vec<f32>>,
    /// Alternate key spelling written by some Python `geoai` exporters.
    #[serde(default)]
    pub stds: Option<Vec<f32>>,
    /// Multiplicative rescale factor applied prior to mean/std (defaults to `1.0` for nested
    /// `normalization` blocks so raw-pixel training stats are not erroneously rescaled).
    #[serde(default)]
    pub scale: Option<f32>,
    /// Alternate rescale factor key inside `normalization`.
    #[serde(default)]
    pub rescale_factor: Option<f32>,
    /// Lower percentile rank (scalar, default `2.0`) or precomputed per-channel lower bounds.
    #[serde(default)]
    pub p_low: Option<ScalarOrVec>,
    /// Upper percentile rank (scalar, default `98.0`) or precomputed per-channel upper bounds.
    #[serde(default)]
    pub p_high: Option<ScalarOrVec>,
    /// Per-channel minimum values for `"minmax"` or `"both"`.
    #[serde(default)]
    pub mins: Option<Vec<f32>>,
    /// Alternate key spelling for per-channel minimums.
    #[serde(default)]
    pub min: Option<Vec<f32>>,
    /// Per-channel maximum values for `"minmax"` or `"both"`.
    #[serde(default)]
    pub maxs: Option<Vec<f32>>,
    /// Alternate key spelling for per-channel maximums.
    #[serde(default)]
    pub max: Option<Vec<f32>>,
    /// Optional NoData sentinel value excluded from dynamic stats and zeroed after normalization.
    #[serde(default)]
    pub nodata: Option<f32>,
}

impl OnnxNormalization {
    fn resolved_mean(&self) -> Option<&[f32]> {
        self.mean.as_deref().or(self.means.as_deref())
    }

    fn resolved_std(&self) -> Option<&[f32]> {
        self.std.as_deref().or(self.stds.as_deref())
    }

    fn resolved_mins(&self) -> Option<&[f32]> {
        self.mins.as_deref().or(self.min.as_deref())
    }

    fn resolved_maxs(&self) -> Option<&[f32]> {
        self.maxs.as_deref().or(self.max.as_deref())
    }
}

/// Metadata parsed from a Python `geoai` `<model>.onnx.json` sidecar file.
///
/// Supports both `geoai.export_pytorch_to_onnx` and Hugging Face `geoai.export_to_onnx`
/// sidecar schemas (including files that write both `input_channels`/`in_channels` or both
/// `num_classes`/`num_labels` simultaneously).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct GeoAiOnnxMetadata {
    /// Optional model task family declared in the sidecar.
    #[serde(default)]
    pub task: Option<OnnxTask>,
    /// Optional input tensor shape `[N, C, H, W]`.
    #[serde(default)]
    pub input_shape: Option<Vec<i64>>,
    /// Explicit input height in pixels (overrides `input_shape[2]` when set).
    #[serde(default)]
    pub input_height: Option<usize>,
    /// Explicit input width in pixels (overrides `input_shape[3]` when set).
    #[serde(default)]
    pub input_width: Option<usize>,
    /// Number of input channels (default `3`).
    #[serde(default)]
    pub input_channels: Option<usize>,
    /// Alternate input channel count key emitted alongside `input_channels` by PyTorch exports.
    #[serde(default)]
    pub in_channels: Option<usize>,
    /// Number of output classes.
    #[serde(default)]
    pub num_classes: Option<usize>,
    /// Alternate label count key emitted alongside `num_classes` or by Hugging Face exports.
    #[serde(default)]
    pub num_labels: Option<usize>,
    /// Optional ordered ONNX output tensor names (for example `["logits", "pred_boxes"]`).
    #[serde(default)]
    pub output_names: Vec<String>,
    /// Detection bounding-box coordinate format.
    #[serde(default)]
    pub box_format: BoxFormat,
    /// Whether the model includes an explicit background/no-object class.
    #[serde(default)]
    pub has_background_class: Option<bool>,
    /// Optional architecture name (for example `"unet"`, `"segformer"`, `"detr"`).
    #[serde(default)]
    pub architecture: Option<String>,
    /// Optional encoder backbone name (for example `"resnet34"`).
    #[serde(default)]
    pub encoder_name: Option<String>,
    /// Class ID (`"0"`, `"1"`, ...) to human-readable label mapping.
    #[serde(default)]
    pub id2label: HashMap<String, String>,
    /// Hugging Face `do_normalize` flag.
    #[serde(default)]
    pub do_normalize: Option<bool>,
    /// Top-level Hugging Face per-channel mean (`[R, G, B]`).
    #[serde(default)]
    pub image_mean: Option<Vec<f32>>,
    /// Top-level Hugging Face per-channel std (`[R, G, B]`).
    #[serde(default)]
    pub image_std: Option<Vec<f32>>,
    /// Top-level Hugging Face rescale factor (default `1.0 / 255.0`).
    #[serde(default)]
    pub rescale_factor: Option<f32>,
    /// Nested `geoai` normalization block.
    #[serde(default)]
    pub normalization: Option<OnnxNormalization>,
}

impl GeoAiOnnxMetadata {
    /// Computes the conventional sidecar path `<model>.onnx.json` for `<model>.onnx`.
    #[must_use]
    pub fn sidecar_path_for(onnx_path: &Path) -> PathBuf {
        let mut os = onnx_path.as_os_str().to_os_string();
        os.push(".json");
        PathBuf::from(os)
    }

    /// Loads sidecar metadata from an explicit JSON file path.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Loads `<model>.onnx.json` alongside `onnx_path`, returning `Ok(None)` only when the
    /// sidecar file does not exist (propagating permission, symlink-loop, or JSON parse errors).
    pub fn load_for_model(onnx_path: &Path) -> Result<Option<Self>> {
        let sidecar = Self::sidecar_path_for(onnx_path);
        match std::fs::read_to_string(&sidecar) {
            Ok(raw) => Ok(Some(Self::from_json_str(&raw)?)),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
            Err(err) => Err(OrtError::Io(err)),
        }
    }

    /// Parses sidecar metadata from a JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        serde_json::from_str(raw)
            .map_err(|e| OrtError::InvalidConfig(format!("invalid .onnx.json sidecar: {e}")))
    }

    /// Declared class/label count from `num_classes`, `num_labels`, or `id2label`.
    #[must_use]
    pub fn effective_num_classes(&self) -> Option<usize> {
        self.num_classes
            .or(self.num_labels)
            .or_else(|| (!self.id2label.is_empty()).then_some(self.id2label.len()))
    }

    /// Effective `(channels, height, width)` expected by the model, falling back to `(3, tile_h, tile_w)`.
    #[must_use]
    pub fn resolved_input_chw(
        &self,
        fallback_h: usize,
        fallback_w: usize,
    ) -> (usize, usize, usize) {
        let shape_c = self
            .input_shape
            .as_ref()
            .and_then(|s| s.get(1))
            .and_then(|&v| usize::try_from(v).ok())
            .filter(|&v| v > 0);
        let shape_h = self
            .input_shape
            .as_ref()
            .and_then(|s| s.get(2))
            .and_then(|&v| usize::try_from(v).ok())
            .filter(|&v| v > 0);
        let shape_w = self
            .input_shape
            .as_ref()
            .and_then(|s| s.get(3))
            .and_then(|&v| usize::try_from(v).ok())
            .filter(|&v| v > 0);

        let c = self
            .input_channels
            .or(self.in_channels)
            .or(shape_c)
            .unwrap_or(3);
        let h = self.input_height.or(shape_h).unwrap_or(fallback_h);
        let w = self.input_width.or(shape_w).unwrap_or(fallback_w);
        (c, h, w)
    }

    /// Returns an ordered `Vec<String>` of class names indexed by `0..count`.
    #[must_use]
    pub fn class_names(&self, count: usize) -> Vec<String> {
        (0..count)
            .map(|i| {
                self.id2label
                    .get(&i.to_string())
                    .cloned()
                    .unwrap_or_else(|| format!("class_{i}"))
            })
            .collect()
    }

    /// Resizes and normalizes an RGB [`ImageTile`] into a contiguous NCHW `[1, C, H, W]` `f32`
    /// buffer honoring the sidecar's preprocessing parameters.
    pub fn preprocess_tile(&self, tile: &ImageTile) -> Result<(Vec<f32>, [usize; 4])> {
        if tile.width() == 0 || tile.height() == 0 {
            return Err(OrtError::InvalidConfig(
                "source tile has zero width or height".into(),
            ));
        }
        let (channels, target_h, target_w) = self.resolved_input_chw(tile.height(), tile.width());
        if channels == 0 || target_h == 0 || target_w == 0 {
            return Err(OrtError::InvalidConfig(format!(
                "invalid ONNX input dimensions ({channels}, {target_h}, {target_w})"
            )));
        }
        if channels > 3 {
            return Err(OrtError::InvalidConfig(format!(
                "ImageTile provides 3 RGB bands, but sidecar requires {channels} input channels"
            )));
        }
        let total_elems = channels
            .checked_mul(target_h)
            .and_then(|n| n.checked_mul(target_w))
            .ok_or_else(|| {
                OrtError::InvalidConfig("ONNX input tensor dimensions overflow".into())
            })?;
        if total_elems > MAX_TENSOR_ELEMENTS {
            return Err(OrtError::InvalidConfig(format!(
                "ONNX input tensor ({channels}x{target_h}x{target_w}) exceeds maximum element limit ({MAX_TENSOR_ELEMENTS})"
            )));
        }

        let mut chw = resize_rgb_to_chw_f32(
            tile.rgb(),
            tile.width(),
            tile.height(),
            target_w,
            target_h,
            channels,
        );
        self.normalize_chw(&mut chw, channels, target_h * target_w)?;
        Ok((chw, [1, channels, target_h, target_w]))
    }

    /// Resizes and normalizes an arbitrary-band `f32` [`RasterTile`] (including 4-band RGB+NIR,
    /// Sentinel-2, or Landsat stacks) into a contiguous NCHW `[1, C, H, W]` `f32` buffer without
    /// quantizing to 8-bit RGB.
    ///
    /// Uses the first `C` bands (`0..C`) in order. Use [`Self::preprocess_raster_tile_bands`] to
    /// select an explicit 0-based band mapping when `tile.bands() > C` or band order differs.
    pub fn preprocess_raster_tile(&self, tile: &RasterTile) -> Result<(Vec<f32>, [usize; 4])> {
        self.preprocess_raster_tile_bands(tile, None)
    }

    /// Like [`Self::preprocess_raster_tile`], with optional explicit 0-based `band_indices`
    /// mapping each model input channel `0..C` to a band in `tile`.
    pub fn preprocess_raster_tile_bands(
        &self,
        tile: &RasterTile,
        band_indices: Option<&[usize]>,
    ) -> Result<(Vec<f32>, [usize; 4])> {
        if tile.width() == 0 || tile.height() == 0 {
            return Err(OrtError::InvalidConfig(
                "source raster tile has zero width or height".into(),
            ));
        }
        let (channels, target_h, target_w) = self.resolved_input_chw(tile.height(), tile.width());
        if channels == 0 || target_h == 0 || target_w == 0 {
            return Err(OrtError::InvalidConfig(format!(
                "invalid ONNX input dimensions ({channels}, {target_h}, {target_w})"
            )));
        }
        let selected_bands: Vec<usize> = match band_indices {
            Some(indices) => {
                if indices.len() != channels {
                    return Err(OrtError::InvalidConfig(format!(
                        "band_indices has {} entry/entries, but sidecar requires {channels} input channel(s)",
                        indices.len()
                    )));
                }
                for &b in indices {
                    if b >= tile.bands() {
                        return Err(OrtError::InvalidConfig(format!(
                            "band index {b} out of range for {}-band RasterTile",
                            tile.bands()
                        )));
                    }
                }
                indices.to_vec()
            }
            None => {
                if tile.bands() < channels {
                    return Err(OrtError::InvalidConfig(format!(
                        "RasterTile provides {} band(s), but sidecar requires {channels} input channel(s)",
                        tile.bands()
                    )));
                }
                (0..channels).collect()
            }
        };
        let total_elems = channels
            .checked_mul(target_h)
            .and_then(|n| n.checked_mul(target_w))
            .ok_or_else(|| {
                OrtError::InvalidConfig("ONNX input tensor dimensions overflow".into())
            })?;
        if total_elems > MAX_TENSOR_ELEMENTS {
            return Err(OrtError::InvalidConfig(format!(
                "ONNX input tensor ({channels}x{target_h}x{target_w}) exceeds maximum element limit ({MAX_TENSOR_ELEMENTS})"
            )));
        }

        let nodata = self.normalization.as_ref().and_then(|n| n.nodata);
        let mut chw = resize_chw_f32(
            tile.data(),
            tile.width(),
            tile.height(),
            target_w,
            target_h,
            &selected_bands,
            tile.valid(),
            nodata,
        );
        self.normalize_chw(&mut chw, channels, target_h * target_w)?;
        Ok((chw, [1, channels, target_h, target_w]))
    }

    fn normalize_chw(&self, chw: &mut [f32], channels: usize, hw: usize) -> Result<()> {
        if let Some(ref norm) = self.normalization {
            // Nested `normalization` blocks exported by Python `geoai` default to raw pixel scale
            // (`1.0`) when `scale`/`rescale_factor` is omitted.
            let rescale = norm.scale.or(norm.rescale_factor).unwrap_or(1.0);
            if !rescale.is_finite() {
                return Err(OrtError::InvalidConfig(format!(
                    "normalization rescale factor must be finite, got {rescale}"
                )));
            }
            if let Some(nd) = norm.nodata
                && !nd.is_finite()
            {
                return Err(OrtError::InvalidConfig(format!(
                    "normalization nodata must be finite, got {nd}"
                )));
            }
            let nodata_mask: Option<Vec<bool>> = chw
                .iter()
                .any(|&v| is_nodata(v, norm.nodata))
                .then(|| chw.iter().map(|&v| is_nodata(v, norm.nodata)).collect());
            let method = norm
                .method
                .as_deref()
                .unwrap_or("zscore")
                .to_ascii_lowercase();
            match method.as_str() {
                "minmax" => {
                    apply_minmax(
                        chw,
                        channels,
                        hw,
                        norm.resolved_mins(),
                        norm.resolved_maxs(),
                        norm.nodata,
                    )?;
                }
                "percentile" => match (&norm.p_low, &norm.p_high) {
                    (Some(ScalarOrVec::PerChannel(lo)), Some(ScalarOrVec::PerChannel(hi))) => {
                        apply_minmax(chw, channels, hw, Some(lo), Some(hi), norm.nodata)?;
                    }
                    (lo_opt, hi_opt) => {
                        let p_low = match lo_opt {
                            Some(ScalarOrVec::Scalar(v)) => *v,
                            None => 2.0,
                            Some(ScalarOrVec::PerChannel(_)) => {
                                return Err(OrtError::InvalidConfig(
                                    "p_low and p_high must both be scalars or both be per-channel arrays".into(),
                                ));
                            }
                        };
                        let p_high = match hi_opt {
                            Some(ScalarOrVec::Scalar(v)) => *v,
                            None => 98.0,
                            Some(ScalarOrVec::PerChannel(_)) => {
                                return Err(OrtError::InvalidConfig(
                                    "p_low and p_high must both be scalars or both be per-channel arrays".into(),
                                ));
                            }
                        };
                        if !(p_low.is_finite()
                            && p_high.is_finite()
                            && (0.0..=100.0).contains(&p_low)
                            && (0.0..=100.0).contains(&p_high)
                            && p_low < p_high)
                        {
                            return Err(OrtError::InvalidConfig(format!(
                                "invalid percentile bounds p_low={p_low}, p_high={p_high} (must satisfy 0 <= p_low < p_high <= 100)"
                            )));
                        }
                        apply_percentile(chw, channels, hw, p_low, p_high, norm.nodata);
                    }
                },
                "both" => {
                    let mean = norm.resolved_mean().ok_or_else(|| {
                        OrtError::InvalidConfig("normalization method 'both' requires mean".into())
                    })?;
                    let std = norm.resolved_std().ok_or_else(|| {
                        OrtError::InvalidConfig("normalization method 'both' requires std".into())
                    })?;
                    apply_minmax(
                        chw,
                        channels,
                        hw,
                        norm.resolved_mins(),
                        norm.resolved_maxs(),
                        norm.nodata,
                    )?;
                    apply_zscore(chw, channels, hw, mean, std, 1.0)?;
                }
                "zscore" | "welford" => {
                    let mean = norm.resolved_mean().ok_or_else(|| {
                        OrtError::InvalidConfig(format!(
                            "normalization method '{method}' requires mean"
                        ))
                    })?;
                    let std = norm.resolved_std().ok_or_else(|| {
                        OrtError::InvalidConfig(format!(
                            "normalization method '{method}' requires std"
                        ))
                    })?;
                    apply_zscore(chw, channels, hw, mean, std, rescale)?;
                }
                "none" => {
                    for v in chw.iter_mut() {
                        *v *= rescale;
                    }
                }
                other => {
                    return Err(OrtError::InvalidConfig(format!(
                        "unsupported normalization method `{other}` in .onnx.json sidecar"
                    )));
                }
            }
            if let Some(mask) = nodata_mask {
                for (v, is_nd) in chw.iter_mut().zip(mask) {
                    if is_nd {
                        *v = 0.0;
                    }
                }
            }
        } else {
            let rescale = self.rescale_factor.unwrap_or(1.0 / 255.0);
            if !rescale.is_finite() {
                return Err(OrtError::InvalidConfig(format!(
                    "rescale_factor must be finite, got {rescale}"
                )));
            }
            let non_finite_mask: Option<Vec<bool>> = chw
                .iter()
                .any(|v| !v.is_finite())
                .then(|| chw.iter().map(|v| !v.is_finite()).collect());
            let do_norm = self
                .do_normalize
                .unwrap_or(self.image_mean.is_some() || self.image_std.is_some());
            if do_norm {
                let default_mean = [0.485f32, 0.456, 0.406];
                let default_std = [0.229f32, 0.224, 0.225];
                let mean = self.image_mean.as_deref().unwrap_or(&default_mean);
                let std = self.image_std.as_deref().unwrap_or(&default_std);
                apply_zscore(chw, channels, hw, mean, std, rescale)?;
            } else {
                for v in chw.iter_mut() {
                    *v *= rescale;
                }
            }
            if let Some(mask) = non_finite_mask {
                for (v, is_nf) in chw.iter_mut().zip(mask) {
                    if is_nf {
                        *v = 0.0;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Bilinearly resizes planar CHW `f32` bands into `[channels, dst_h, dst_w]`.
///
/// Pixels marked invalid in `valid` (or non-finite) are excluded from bilinear interpolation and
/// written as `f32::NAN` when no valid neighbor contributes so downstream normalization treats them
/// as NoData and zeros them cleanly.
#[allow(clippy::too_many_arguments)]
fn resize_chw_f32(
    data: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    band_indices: &[usize],
    valid: Option<&[bool]>,
    nodata: Option<f32>,
) -> Vec<f32> {
    let channels = band_indices.len();
    let src_hw = src_w * src_h;
    let dst_hw = dst_w * dst_h;
    let mut out = vec![0.0f32; channels * dst_hw];

    if src_w == dst_w && src_h == dst_h {
        for (ch, &src_band) in band_indices.iter().enumerate() {
            let src_plane = &data[src_band * src_hw..(src_band + 1) * src_hw];
            let dst_plane = &mut out[ch * dst_hw..(ch + 1) * dst_hw];
            if let Some(mask) = valid {
                for (i, (&val, &ok)) in src_plane.iter().zip(mask).enumerate() {
                    dst_plane[i] = if ok { val } else { f32::NAN };
                }
            } else {
                dst_plane.copy_from_slice(src_plane);
            }
        }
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

            let idx = [
                y0 * src_w + x0,
                y0 * src_w + x1,
                y1 * src_w + x0,
                y1 * src_w + x1,
            ];
            let weights = [
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ];
            let dst = r * dst_w + c;
            for (ch, &src_band) in band_indices.iter().enumerate() {
                let base = src_band * src_hw;
                let mut sum = 0.0f32;
                let mut wsum = 0.0f32;
                for (&p, &w) in idx.iter().zip(&weights) {
                    if valid.is_some_and(|m| !m[p]) {
                        continue;
                    }
                    let v = data[base + p];
                    if !is_nodata(v, nodata) {
                        sum += v * w;
                        wsum += w;
                    }
                }
                out[ch * dst_hw + dst] = if wsum > 0.0 { sum / wsum } else { f32::NAN };
            }
        }
    }
    out
}

/// Bilinearly resizes interleaved RGB bytes into planar `[C, dst_h, dst_w]` `f32` values in `[0, 255]`.
pub(crate) fn resize_rgb_to_chw_f32(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<f32> {
    let hw = dst_h * dst_w;
    let mut out = vec![0.0f32; channels * hw];
    if src_w == dst_w && src_h == dst_h {
        for r in 0..dst_h {
            for c in 0..dst_w {
                let src = (r * src_w + c) * 3;
                let dst = r * dst_w + c;
                for ch in 0..channels {
                    out[ch * hw + dst] = f32::from(rgb[src + ch]);
                }
            }
        }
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

            let p00 = (y0 * src_w + x0) * 3;
            let p01 = (y0 * src_w + x1) * 3;
            let p10 = (y1 * src_w + x0) * 3;
            let p11 = (y1 * src_w + x1) * 3;
            let dst = r * dst_w + c;

            for ch in 0..channels {
                let top = f32::from(rgb[p00 + ch]) * (1.0 - fx) + f32::from(rgb[p01 + ch]) * fx;
                let bot = f32::from(rgb[p10 + ch]) * (1.0 - fx) + f32::from(rgb[p11 + ch]) * fx;
                out[ch * hw + dst] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    out
}

fn is_nodata(v: f32, nodata: Option<f32>) -> bool {
    !v.is_finite() || nodata.is_some_and(|nd| (v - nd).abs() <= 1e-6)
}

fn apply_zscore(
    chw: &mut [f32],
    channels: usize,
    hw: usize,
    mean: &[f32],
    std: &[f32],
    rescale: f32,
) -> Result<()> {
    if mean.len() < channels || std.len() < channels {
        return Err(OrtError::InvalidConfig(format!(
            "z-score normalization needs at least {channels} mean/std values (got {}, {})",
            mean.len(),
            std.len()
        )));
    }
    for ch in 0..channels {
        let m = mean[ch];
        let s = std[ch];
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return Err(OrtError::InvalidConfig(format!(
                "z-score normalization requires finite mean and positive finite std for channel {ch} (got mean={m}, std={s})"
            )));
        }
        let plane = &mut chw[ch * hw..(ch + 1) * hw];
        for v in plane {
            *v = (*v * rescale - m) / s;
        }
    }
    Ok(())
}

fn apply_minmax(
    chw: &mut [f32],
    channels: usize,
    hw: usize,
    mins: Option<&[f32]>,
    maxs: Option<&[f32]>,
    nodata: Option<f32>,
) -> Result<()> {
    if let Some(m) = mins
        && m.len() < channels
    {
        return Err(OrtError::InvalidConfig(format!(
            "minmax normalization mins has {} values, expected at least {channels}",
            m.len()
        )));
    }
    if let Some(m) = maxs
        && m.len() < channels
    {
        return Err(OrtError::InvalidConfig(format!(
            "minmax normalization maxs has {} values, expected at least {channels}",
            m.len()
        )));
    }
    for ch in 0..channels {
        let plane = &mut chw[ch * hw..(ch + 1) * hw];
        let lo = match mins {
            Some(v) => {
                let x = v[ch];
                if !x.is_finite() {
                    return Err(OrtError::InvalidConfig(format!(
                        "minmax normalization mins[{ch}] must be finite, got {x}"
                    )));
                }
                x
            }
            None => plane
                .iter()
                .copied()
                .filter(|&v| !is_nodata(v, nodata))
                .fold(f32::INFINITY, f32::min),
        };
        let hi = match maxs {
            Some(v) => {
                let x = v[ch];
                if !x.is_finite() {
                    return Err(OrtError::InvalidConfig(format!(
                        "minmax normalization maxs[{ch}] must be finite, got {x}"
                    )));
                }
                x
            }
            None => plane
                .iter()
                .copied()
                .filter(|&v| !is_nodata(v, nodata))
                .fold(f32::NEG_INFINITY, f32::max),
        };
        if !lo.is_finite() || !hi.is_finite() {
            for v in plane {
                *v = 0.0;
            }
            continue;
        }
        if lo > hi {
            return Err(OrtError::InvalidConfig(format!(
                "minmax normalization bounds inverted for channel {ch}: min={lo} > max={hi}"
            )));
        }
        let span = (hi - lo).max(1e-6);
        for v in plane {
            if is_nodata(*v, nodata) {
                *v = 0.0;
            } else {
                *v = ((*v - lo) / span).clamp(0.0, 1.0);
            }
        }
    }
    Ok(())
}

fn apply_percentile(
    chw: &mut [f32],
    channels: usize,
    hw: usize,
    p_low: f32,
    p_high: f32,
    nodata: Option<f32>,
) {
    for ch in 0..channels {
        let plane = &mut chw[ch * hw..(ch + 1) * hw];
        let mut valid: Vec<f32> = plane
            .iter()
            .copied()
            .filter(|&v| !is_nodata(v, nodata))
            .collect();
        if valid.is_empty() {
            for v in plane {
                *v = 0.0;
            }
            continue;
        }
        let last = valid.len() - 1;
        let lo_idx =
            ((f64::from(p_low.clamp(0.0, 100.0)) / 100.0 * last as f64).round() as usize).min(last);
        let hi_idx = ((f64::from(p_high.clamp(0.0, 100.0)) / 100.0 * last as f64).round() as usize)
            .min(last);
        let (_, &mut lo, _) = valid.select_nth_unstable_by(lo_idx, f32::total_cmp);
        let (_, &mut hi, _) = valid.select_nth_unstable_by(hi_idx, f32::total_cmp);
        let span = (hi - lo).max(1e-6);
        for v in plane {
            if is_nodata(*v, nodata) {
                *v = 0.0;
            } else {
                *v = ((*v - lo) / span).clamp(0.0, 1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::GeoTransform;

    #[test]
    fn parses_pytorch_and_hf_geoai_sidecars() {
        // PyTorch geoai exporter writes both input_channels/in_channels and num_classes/num_labels.
        let pytorch_json = r#"{
            "task": "segmentation",
            "input_shape": [1, 3, 256, 256],
            "input_channels": 3,
            "in_channels": 3,
            "num_classes": 2,
            "num_labels": 2,
            "architecture": "unet",
            "encoder_name": "resnet34",
            "has_background_class": true,
            "id2label": {"0": "background", "1": "building"},
            "normalization": {
                "method": "zscore",
                "mean": [128.0, 128.0, 128.0],
                "std": [16.0, 16.0, 16.0]
            }
        }"#;
        let meta = GeoAiOnnxMetadata::from_json_str(pytorch_json).unwrap();
        assert_eq!(meta.task, Some(OnnxTask::SemanticSegmentation));
        assert_eq!(meta.resolved_input_chw(512, 512), (3, 256, 256));
        assert_eq!(meta.class_names(2), vec!["background", "building"]);

        // Native raw-pixel zscore (scale omitted -> 1.0) maps pixel 128 to 0.0.
        let tile = ImageTile::new(
            4,
            4,
            vec![128u8; 4 * 4 * 3],
            GeoTransform::north_up(0.0, 4.0, 1.0, 1.0),
        )
        .unwrap();
        let mut raw_meta = meta.clone();
        raw_meta.input_height = Some(4);
        raw_meta.input_width = Some(4);
        let (buf, _) = raw_meta.preprocess_tile(&tile).unwrap();
        assert!(buf.iter().all(|&v| v.abs() < 1e-5));

        // Per-channel precomputed percentile arrays parse and normalize cleanly.
        let pct_json = r#"{
            "input_height": 4,
            "input_width": 4,
            "normalization": {
                "method": "percentile",
                "p_low": [0.0, 0.0, 0.0],
                "p_high": [256.0, 256.0, 256.0]
            }
        }"#;
        let pct_meta = GeoAiOnnxMetadata::from_json_str(pct_json).unwrap();
        let (pbuf, _) = pct_meta.preprocess_tile(&tile).unwrap();
        assert!(pbuf.iter().all(|&v| (v - 0.5).abs() < 1e-4));

        let hf_json = r#"{
            "task": "object-detection",
            "input_height": 640,
            "input_width": 640,
            "output_names": ["logits", "pred_boxes"],
            "box_format": "cxcywh_norm",
            "do_normalize": true,
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225],
            "id2label": {"0": "building", "1": "road"}
        }"#;
        let det_meta = GeoAiOnnxMetadata::from_json_str(hf_json).unwrap();
        assert_eq!(det_meta.task, Some(OnnxTask::ObjectDetection));
        assert_eq!(det_meta.box_format, BoxFormat::CxcywhNorm);
        assert_eq!(det_meta.resolved_input_chw(128, 128), (3, 640, 640));

        let sidecar = GeoAiOnnxMetadata::sidecar_path_for(Path::new("/tmp/model.onnx"));
        assert_eq!(sidecar, PathBuf::from("/tmp/model.onnx.json"));
    }

    #[test]
    fn preprocess_tile_applies_resize_and_normalization_modes() {
        let tile = ImageTile::new(
            8,
            8,
            vec![128u8; 8 * 8 * 3],
            GeoTransform::north_up(0.0, 8.0, 1.0, 1.0),
        )
        .unwrap();

        let meta = GeoAiOnnxMetadata {
            input_height: Some(4),
            input_width: Some(4),
            do_normalize: Some(true),
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.5, 0.5, 0.5]),
            rescale_factor: Some(1.0 / 255.0),
            ..GeoAiOnnxMetadata::default()
        };
        let (buf, shape) = meta.preprocess_tile(&tile).unwrap();
        assert_eq!(shape, [1, 3, 4, 4]);
        assert_eq!(buf.len(), 48);
        assert!(buf.iter().all(|&v| v.abs() < 0.02));

        let mm = GeoAiOnnxMetadata {
            input_height: Some(4),
            input_width: Some(4),
            normalization: Some(OnnxNormalization {
                method: Some("minmax".into()),
                mins: Some(vec![0.0, 0.0, 0.0]),
                maxs: Some(vec![255.0, 255.0, 255.0]),
                ..OnnxNormalization::default()
            }),
            ..GeoAiOnnxMetadata::default()
        };
        let (mm_buf, _) = mm.preprocess_tile(&tile).unwrap();
        assert!(mm_buf.iter().all(|&v| (v - 128.0 / 255.0).abs() < 1e-4));
    }

    #[test]
    fn preprocess_tile_zeros_nodata_across_methods_and_rejects_invalid_params() {
        // 2x1 tile: pixel 0 is RGB(0, 0, 0) (nodata = 0.0), pixel 1 is RGB(100, 100, 100).
        let tile = ImageTile::new(
            2,
            1,
            vec![0, 0, 0, 100, 100, 100],
            GeoTransform::north_up(0.0, 1.0, 1.0, 1.0),
        )
        .unwrap();

        for method in ["both", "zscore", "none"] {
            let meta = GeoAiOnnxMetadata {
                input_height: Some(1),
                input_width: Some(2),
                normalization: Some(OnnxNormalization {
                    method: Some(method.into()),
                    mean: Some(vec![0.5, 0.5, 0.5]),
                    std: Some(vec![0.5, 0.5, 0.5]),
                    mins: Some(vec![0.0, 0.0, 0.0]),
                    maxs: Some(vec![200.0, 200.0, 200.0]),
                    nodata: Some(0.0),
                    ..OnnxNormalization::default()
                }),
                ..GeoAiOnnxMetadata::default()
            };
            let (buf, _) = meta.preprocess_tile(&tile).unwrap();
            // Pixel 0 in every channel must be strictly 0.0 (nodata zeroed after normalization).
            assert_eq!(buf[0], 0.0, "method={method} ch0 nodata");
            assert_eq!(buf[2], 0.0, "method={method} ch1 nodata");
            assert_eq!(buf[4], 0.0, "method={method} ch2 nodata");
        }

        // Non-positive std rejected.
        let bad_std = GeoAiOnnxMetadata {
            input_height: Some(1),
            input_width: Some(2),
            normalization: Some(OnnxNormalization {
                method: Some("zscore".into()),
                mean: Some(vec![0.0, 0.0, 0.0]),
                std: Some(vec![0.0, 1.0, 1.0]),
                ..OnnxNormalization::default()
            }),
            ..GeoAiOnnxMetadata::default()
        };
        assert!(bad_std.preprocess_tile(&tile).is_err());

        // Out-of-range percentile rejected.
        let bad_pct = GeoAiOnnxMetadata {
            input_height: Some(1),
            input_width: Some(2),
            normalization: Some(OnnxNormalization {
                method: Some("percentile".into()),
                p_low: Some(ScalarOrVec::Scalar(10.0)),
                p_high: Some(ScalarOrVec::Scalar(150.0)),
                ..OnnxNormalization::default()
            }),
            ..GeoAiOnnxMetadata::default()
        };
        assert!(bad_pct.preprocess_tile(&tile).is_err());
    }

    #[test]
    fn preprocess_raster_tile_supports_multispectral_f32_and_valid_mask() {
        // 4-band (R, G, B, NIR) 2x2 reflectance tile with pixel 0 marked invalid.
        let data = vec![
            // Band 0 (R)
            9999.0, 1000.0, 1000.0, 1000.0, // Band 1 (G)
            9999.0, 2000.0, 2000.0, 2000.0, // Band 2 (B)
            9999.0, 3000.0, 3000.0, 3000.0, // Band 3 (NIR)
            9999.0, 4000.0, 4000.0, 4000.0,
        ];
        let tile = RasterTile::new(2, 2, 4, data, GeoTransform::north_up(0.0, 2.0, 1.0, 1.0))
            .unwrap()
            .with_valid(vec![false, true, true, true])
            .unwrap();

        let meta = GeoAiOnnxMetadata {
            input_channels: Some(4),
            input_height: Some(2),
            input_width: Some(2),
            normalization: Some(OnnxNormalization {
                method: Some("zscore".into()),
                mean: Some(vec![1000.0, 2000.0, 3000.0, 4000.0]),
                std: Some(vec![500.0, 500.0, 500.0, 500.0]),
                ..OnnxNormalization::default()
            }),
            ..GeoAiOnnxMetadata::default()
        };
        let (buf, shape) = meta.preprocess_raster_tile(&tile).unwrap();
        assert_eq!(shape, [1, 4, 2, 2]);
        assert_eq!(buf.len(), 16);
        for ch in 0..4 {
            assert_eq!(buf[ch * 4], 0.0, "invalid pixel must be zeroed");
            for px in 1..4 {
                assert!(buf[ch * 4 + px].abs() < 1e-5);
            }
        }

        // Resizing a 4-band tile to 4x4 preserves all 4 channels.
        let mut resized_meta = meta.clone();
        resized_meta.input_height = Some(4);
        resized_meta.input_width = Some(4);
        let (rbuf, rshape) = resized_meta.preprocess_raster_tile(&tile).unwrap();
        assert_eq!(rshape, [1, 4, 4, 4]);
        assert_eq!(rbuf.len(), 64);
        assert!(rbuf.iter().all(|v| v.is_finite()));

        // Explicit band subset/reordering via preprocess_raster_tile_bands (e.g. NIR + R).
        let subset_meta = GeoAiOnnxMetadata {
            input_channels: Some(2),
            input_height: Some(2),
            input_width: Some(2),
            normalization: Some(OnnxNormalization {
                method: Some("none".into()),
                ..OnnxNormalization::default()
            }),
            ..GeoAiOnnxMetadata::default()
        };
        let (sbuf, sshape) = subset_meta
            .preprocess_raster_tile_bands(&tile, Some(&[3, 0]))
            .unwrap();
        assert_eq!(sshape, [1, 2, 2, 2]);
        assert_eq!(sbuf[0], 0.0); // invalid pixel zeroed
        assert_eq!(sbuf[1], 4000.0); // band 3 (NIR)
        assert_eq!(sbuf[5], 1000.0); // band 0 (R)
        assert!(
            subset_meta
                .preprocess_raster_tile_bands(&tile, Some(&[3, 9]))
                .is_err()
        );

        // Configured NoData sentinel must be excluded before bilinear interpolation.
        let nd_tile = RasterTile::new(
            2,
            1,
            1,
            vec![-9999.0, 100.0],
            GeoTransform::north_up(0.0, 1.0, 1.0, 1.0),
        )
        .unwrap();
        let nd_meta = GeoAiOnnxMetadata {
            input_channels: Some(1),
            input_height: Some(1),
            input_width: Some(1),
            normalization: Some(OnnxNormalization {
                method: Some("none".into()),
                nodata: Some(-9999.0),
                ..OnnxNormalization::default()
            }),
            ..GeoAiOnnxMetadata::default()
        };
        let (nd_buf, _) = nd_meta.preprocess_raster_tile(&nd_tile).unwrap();
        assert!((nd_buf[0] - 100.0).abs() < 1e-4, "got {}", nd_buf[0]);

        // Requesting more channels than the RasterTile provides returns an error.
        let mut too_many = meta;
        too_many.input_channels = Some(6);
        assert!(too_many.preprocess_raster_tile(&tile).is_err());
    }
}
