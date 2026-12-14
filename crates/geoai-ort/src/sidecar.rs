use std::collections::HashMap;
use std::path::{Path, PathBuf};

use geoai_core::ImageTile;
use serde::{Deserialize, Serialize};

use crate::{OrtError, Result};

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

/// Normalization configuration matching Python `geoai/onnx.py` sidecar JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OnnxNormalization {
    /// Normalization strategy (`"zscore"`, `"minmax"`, `"percentile"`, `"welford"`, `"both"`).
    #[serde(default, alias = "mode")]
    pub method: Option<String>,
    /// Per-channel mean values (used by `"zscore"`, `"welford"`, `"both"`).
    #[serde(default, alias = "means")]
    pub mean: Option<Vec<f32>>,
    /// Per-channel standard deviations (used by `"zscore"`, `"welford"`, `"both"`).
    #[serde(default, alias = "stds")]
    pub std: Option<Vec<f32>>,
    /// Multiplicative rescale factor applied prior to mean/std (e.g. `1.0 / 255.0`).
    #[serde(default, alias = "rescale_factor")]
    pub scale: Option<f32>,
    /// Lower percentile for `"percentile"` stretching (default `2.0`).
    #[serde(default)]
    pub p_low: Option<f32>,
    /// Upper percentile for `"percentile"` stretching (default `98.0`).
    #[serde(default)]
    pub p_high: Option<f32>,
    /// Per-channel minimum values for `"minmax"` or `"both"`.
    #[serde(default, alias = "min")]
    pub mins: Option<Vec<f32>>,
    /// Per-channel maximum values for `"minmax"` or `"both"`.
    #[serde(default, alias = "max")]
    pub maxs: Option<Vec<f32>>,
    /// Optional NoData sentinel value ignored during dynamic percentile/minmax stats.
    #[serde(default)]
    pub nodata: Option<f32>,
}

/// Metadata parsed from a Python `geoai` `<model>.onnx.json` sidecar file.
///
/// Supports both `geoai.export_pytorch_to_onnx` and Hugging Face `geoai.export_to_onnx`
/// sidecar schemas out of the box.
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
    #[serde(default, alias = "in_channels")]
    pub input_channels: Option<usize>,
    /// Number of output classes.
    #[serde(default, alias = "num_labels")]
    pub num_classes: Option<usize>,
    /// Optional ordered ONNX output tensor names (for example `["logits", "pred_boxes"]`).
    #[serde(default)]
    pub output_names: Vec<String>,
    /// Detection bounding-box coordinate format.
    #[serde(default)]
    pub box_format: BoxFormat,
    /// Whether class `0` represents background.
    #[serde(default)]
    pub has_background_class: Option<bool>,
    /// Optional architecture name (for example `"unet"`, `"segformer"`, `"grounding-dino"`).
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

    /// Loads `<model>.onnx.json` if it exists alongside `onnx_path`, or returns `Ok(None)`.
    pub fn load_for_model(onnx_path: &Path) -> Result<Option<Self>> {
        let sidecar = Self::sidecar_path_for(onnx_path);
        if sidecar.exists() {
            Ok(Some(Self::from_file(&sidecar)?))
        } else {
            Ok(None)
        }
    }

    /// Parses sidecar metadata from a JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        serde_json::from_str(raw)
            .map_err(|e| OrtError::InvalidConfig(format!("invalid .onnx.json sidecar: {e}")))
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

        let c = self.input_channels.or(shape_c).unwrap_or(3);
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

        let mut chw = resize_rgb_to_chw_f32(
            tile.rgb(),
            tile.width(),
            tile.height(),
            target_w,
            target_h,
            channels,
        );
        let hw = target_h * target_w;

        let rescale = self
            .normalization
            .as_ref()
            .and_then(|n| n.scale)
            .or(self.rescale_factor)
            .unwrap_or(1.0 / 255.0);

        if let Some(ref norm) = self.normalization {
            let method = norm
                .method
                .as_deref()
                .unwrap_or("zscore")
                .to_ascii_lowercase();
            match method.as_str() {
                "minmax" => {
                    apply_minmax(
                        &mut chw,
                        channels,
                        hw,
                        norm.mins.as_deref(),
                        norm.maxs.as_deref(),
                        norm.nodata,
                    );
                }
                "percentile" => {
                    let p_low = norm.p_low.unwrap_or(2.0);
                    let p_high = norm.p_high.unwrap_or(98.0);
                    if !(p_low.is_finite() && p_high.is_finite() && p_low < p_high) {
                        return Err(OrtError::InvalidConfig(format!(
                            "invalid percentile bounds p_low={p_low}, p_high={p_high}"
                        )));
                    }
                    apply_percentile(&mut chw, channels, hw, p_low, p_high, norm.nodata);
                }
                "both" => {
                    apply_minmax(
                        &mut chw,
                        channels,
                        hw,
                        norm.mins.as_deref(),
                        norm.maxs.as_deref(),
                        norm.nodata,
                    );
                    apply_zscore(
                        &mut chw,
                        channels,
                        hw,
                        norm.mean.as_deref(),
                        norm.std.as_deref(),
                        1.0,
                    );
                }
                "zscore" | "welford" => {
                    apply_zscore(
                        &mut chw,
                        channels,
                        hw,
                        norm.mean.as_deref(),
                        norm.std.as_deref(),
                        rescale,
                    );
                }
                "none" => {
                    for v in &mut chw {
                        *v *= rescale;
                    }
                }
                other => {
                    return Err(OrtError::InvalidConfig(format!(
                        "unsupported normalization method `{other}` in .onnx.json sidecar"
                    )));
                }
            }
        } else {
            let do_norm = self
                .do_normalize
                .unwrap_or(self.image_mean.is_some() || self.image_std.is_some());
            if do_norm {
                let default_mean = [0.485f32, 0.456, 0.406];
                let default_std = [0.229f32, 0.224, 0.225];
                let mean = self.image_mean.as_deref().unwrap_or(&default_mean);
                let std = self.image_std.as_deref().unwrap_or(&default_std);
                apply_zscore(&mut chw, channels, hw, Some(mean), Some(std), rescale);
            } else {
                for v in &mut chw {
                    *v *= rescale;
                }
            }
        }

        Ok((chw, [1, channels, target_h, target_w]))
    }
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

fn apply_zscore(
    chw: &mut [f32],
    channels: usize,
    hw: usize,
    mean: Option<&[f32]>,
    std: Option<&[f32]>,
    rescale: f32,
) {
    for ch in 0..channels {
        let m = mean.and_then(|v| v.get(ch)).copied().unwrap_or(0.0);
        let s = std
            .and_then(|v| v.get(ch))
            .copied()
            .unwrap_or(1.0)
            .max(1e-6);
        let plane = &mut chw[ch * hw..(ch + 1) * hw];
        for v in plane {
            *v = (*v * rescale - m) / s;
        }
    }
}

fn apply_minmax(
    chw: &mut [f32],
    channels: usize,
    hw: usize,
    mins: Option<&[f32]>,
    maxs: Option<&[f32]>,
    nodata: Option<f32>,
) {
    for ch in 0..channels {
        let plane = &mut chw[ch * hw..(ch + 1) * hw];
        let lo = mins.and_then(|v| v.get(ch)).copied().unwrap_or_else(|| {
            plane
                .iter()
                .copied()
                .filter(|v| v.is_finite() && nodata.is_none_or(|nd| (*v - nd).abs() > 1e-6))
                .fold(f32::INFINITY, f32::min)
        });
        let hi = maxs.and_then(|v| v.get(ch)).copied().unwrap_or_else(|| {
            plane
                .iter()
                .copied()
                .filter(|v| v.is_finite() && nodata.is_none_or(|nd| (*v - nd).abs() > 1e-6))
                .fold(f32::NEG_INFINITY, f32::max)
        });
        if !lo.is_finite() || !hi.is_finite() {
            for v in plane {
                *v = 0.0;
            }
            continue;
        }
        let span = (hi - lo).max(1e-6);
        for v in plane {
            *v = ((*v - lo) / span).clamp(0.0, 1.0);
        }
    }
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
            .filter(|v| v.is_finite() && nodata.is_none_or(|nd| (*v - nd).abs() > 1e-6))
            .collect();
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(f32::total_cmp);
        let lo_idx = (((p_low.clamp(0.0, 100.0) / 100.0) * (valid.len() - 1) as f32).round()
            as usize)
            .min(valid.len() - 1);
        let hi_idx = (((p_high.clamp(0.0, 100.0) / 100.0) * (valid.len() - 1) as f32).round()
            as usize)
            .min(valid.len() - 1);
        let lo = valid[lo_idx];
        let hi = valid[hi_idx];
        if !lo.is_finite() || !hi.is_finite() {
            for v in plane {
                *v = 0.0;
            }
            continue;
        }
        let span = (hi - lo).max(1e-6);
        for v in plane {
            *v = ((*v - lo) / span).clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::GeoTransform;

    #[test]
    fn parses_pytorch_and_hf_geoai_sidecars() {
        let pytorch_json = r#"{
            "task": "segmentation",
            "input_shape": [1, 3, 256, 256],
            "num_classes": 2,
            "architecture": "unet",
            "encoder_name": "resnet34",
            "has_background_class": true,
            "id2label": {"0": "background", "1": "building"},
            "normalization": {
                "method": "zscore",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "scale": 0.00392156862745098
            }
        }"#;
        let meta = GeoAiOnnxMetadata::from_json_str(pytorch_json).unwrap();
        assert_eq!(meta.task, Some(OnnxTask::SemanticSegmentation));
        assert_eq!(meta.resolved_input_chw(512, 512), (3, 256, 256));
        assert_eq!(meta.class_names(2), vec!["background", "building"]);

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
}
