use std::path::Path;

use geoai_core::{
    ClassificationScore, Detection, Detector, ImageTile, PixelBox, RasterTile, SemanticMap,
    SemanticSegmenter,
};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::{DynValue, Tensor};

use crate::sidecar::{BoxFormat, GeoAiOnnxMetadata, OnnxTask};
use crate::{OrtError, Result, default_environment};

fn validate_task(metadata: &GeoAiOnnxMetadata, expected: OnnxTask) -> Result<()> {
    if let Some(actual) = metadata.task
        && actual != expected
    {
        return Err(OrtError::InvalidConfig(format!(
            "ONNX sidecar declares task {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

/// ONNX Runtime semantic segmentation model driven by a Python `geoai` `.onnx.json` sidecar.
pub struct OrtSemanticSegmenter {
    session: Session,
    metadata: GeoAiOnnxMetadata,
}

impl OrtSemanticSegmenter {
    /// Loads `<model>.onnx` and automatically parses `<model>.onnx.json` when present.
    pub fn from_file(model_path: &Path) -> Result<Self> {
        let metadata = GeoAiOnnxMetadata::load_for_model(model_path)?.unwrap_or_default();
        Self::from_file_with_metadata(model_path, metadata)
    }

    /// Loads `<model>.onnx` with explicit [`GeoAiOnnxMetadata`].
    pub fn from_file_with_metadata(model_path: &Path, metadata: GeoAiOnnxMetadata) -> Result<Self> {
        let env = default_environment()?;
        Self::from_file_with_env(&env, model_path, metadata)
    }

    /// Loads `<model>.onnx` using an explicit [`Environment`] and metadata.
    pub fn from_file_with_env(
        env: &Environment,
        model_path: &Path,
        metadata: GeoAiOnnxMetadata,
    ) -> Result<Self> {
        validate_task(&metadata, OnnxTask::SemanticSegmentation)?;
        let session = Session::builder(env)?.commit_from_file(model_path)?;
        Ok(Self { session, metadata })
    }

    /// Loads an ONNX semantic segmentation model from in-memory bytes.
    pub fn from_bytes(model_bytes: &[u8], metadata: GeoAiOnnxMetadata) -> Result<Self> {
        validate_task(&metadata, OnnxTask::SemanticSegmentation)?;
        let env = default_environment()?;
        let session = Session::builder(&env)?.commit_from_memory(model_bytes)?;
        Ok(Self { session, metadata })
    }

    /// Returns the parsed sidecar metadata.
    #[must_use]
    pub fn metadata(&self) -> &GeoAiOnnxMetadata {
        &self.metadata
    }

    /// Runs semantic segmentation directly on an arbitrary-band `f32` [`RasterTile`] (including
    /// 4-band RGB+NIR or multi-band satellite imagery) using [`GeoAiOnnxMetadata::preprocess_raster_tile`].
    pub fn segment_raster_tile(&mut self, tile: &RasterTile) -> geoai_core::Result<SemanticMap> {
        let (buf, shape) = self.metadata.preprocess_raster_tile(tile)?;
        self.run_preprocessed(buf, shape, tile.width(), tile.height())
    }

    fn run_preprocessed(
        &mut self,
        buf: Vec<f32>,
        shape: [usize; 4],
        out_width: usize,
        out_height: usize,
    ) -> geoai_core::Result<SemanticMap> {
        let input_name = self
            .session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| OrtError::InvalidConfig("ONNX model has no inputs".into()))?;
        let output_name = self
            .metadata
            .output_names
            .first()
            .cloned()
            .or_else(|| self.session.outputs().first().map(|o| o.name().to_string()))
            .ok_or_else(|| OrtError::InvalidConfig("ONNX model has no outputs".into()))?;

        let tensor = Tensor::from_array((shape, buf)).map_err(OrtError::from)?;
        let outputs = self
            .session
            .run(vec![(input_name, DynValue::from(tensor))])
            .map_err(OrtError::from)?;
        let out_val = outputs.get(output_name.as_str()).ok_or_else(|| {
            OrtError::InvalidConfig(format!(
                "configured ONNX output `{output_name}` not found in model outputs"
            ))
        })?;
        let (out_shape, logits) = out_val
            .try_extract_tensor::<f32>()
            .map_err(OrtError::from)?;

        if out_shape.len() != 4 || out_shape.iter().any(|&d| d < 0) {
            return Err(OrtError::InvalidOutput(format!(
                "expected 4D non-negative segmentation logits [N, C, H, W], got {out_shape:?}"
            ))
            .into());
        }
        let num_classes = out_shape[1] as usize;
        let lh = out_shape[2] as usize;
        let lw = out_shape[3] as usize;
        if num_classes == 0 || num_classes > usize::from(u16::MAX) || lh == 0 || lw == 0 {
            return Err(OrtError::InvalidOutput(format!(
                "invalid segmentation logits dimensions ({num_classes}, {lh}, {lw})"
            ))
            .into());
        }
        let expected_elems = num_classes
            .checked_mul(lh)
            .and_then(|n| n.checked_mul(lw))
            .ok_or_else(|| OrtError::InvalidOutput("segmentation logits overflow".into()))?;
        if logits.len() < expected_elems {
            return Err(OrtError::InvalidOutput(format!(
                "segmentation logits length {} smaller than expected {expected_elems}",
                logits.len()
            ))
            .into());
        }
        if logits[..expected_elems].iter().any(|v| !v.is_finite()) {
            return Err(OrtError::InvalidOutput(
                "segmentation logits contain non-finite values".into(),
            )
            .into());
        }

        let (class_ids, confidences) =
            logits_to_semantic(logits, num_classes, lw, lh, out_width, out_height);
        let (out_classes, class_names) = if num_classes == 1 {
            let mut names = self.metadata.class_names(2);
            if self.metadata.id2label.len() == 1
                && let Some(fg) = self.metadata.id2label.get("0").cloned()
            {
                names = vec!["background".into(), fg];
            }
            (2, names)
        } else {
            (num_classes, self.metadata.class_names(num_classes))
        };
        SemanticMap::new(
            out_width,
            out_height,
            out_classes,
            class_ids,
            confidences,
            class_names,
        )
    }
}

impl SemanticSegmenter for OrtSemanticSegmenter {
    fn segment_semantic(&mut self, tile: &ImageTile) -> geoai_core::Result<SemanticMap> {
        let (buf, shape) = self.metadata.preprocess_tile(tile)?;
        self.run_preprocessed(buf, shape, tile.width(), tile.height())
    }
}

/// ONNX Runtime object detector implementing [`Detector`] for fixed-vocabulary ONNX
/// detectors (DETR, RT-DETR, and Python `geoai` object-detection ONNX exports).
///
/// When a `text_prompt` is passed to [`Detector::detect`], `OrtDetector` filters detections by
/// exact case-insensitive class label match against `.onnx.json` `id2label` entries.
pub struct OrtDetector {
    session: Session,
    metadata: GeoAiOnnxMetadata,
    nms_iou_thresh: f32,
}

impl OrtDetector {
    /// Loads `<model>.onnx` and automatically discovers `<model>.onnx.json` if present.
    pub fn from_file(model_path: &Path) -> Result<Self> {
        let metadata = GeoAiOnnxMetadata::load_for_model(model_path)?.unwrap_or_default();
        Self::from_file_with_metadata(model_path, metadata)
    }

    /// Loads `<model>.onnx` with explicit [`GeoAiOnnxMetadata`].
    pub fn from_file_with_metadata(model_path: &Path, metadata: GeoAiOnnxMetadata) -> Result<Self> {
        let env = default_environment()?;
        Self::from_file_with_env(&env, model_path, metadata)
    }

    /// Loads `<model>.onnx` using an explicit [`Environment`] and metadata.
    pub fn from_file_with_env(
        env: &Environment,
        model_path: &Path,
        metadata: GeoAiOnnxMetadata,
    ) -> Result<Self> {
        validate_task(&metadata, OnnxTask::ObjectDetection)?;
        let session = Session::builder(env)?.commit_from_file(model_path)?;
        Ok(Self {
            session,
            metadata,
            nms_iou_thresh: 0.5,
        })
    }

    /// Loads an ONNX object detector from in-memory bytes.
    pub fn from_bytes(model_bytes: &[u8], metadata: GeoAiOnnxMetadata) -> Result<Self> {
        validate_task(&metadata, OnnxTask::ObjectDetection)?;
        let env = default_environment()?;
        let session = Session::builder(&env)?.commit_from_memory(model_bytes)?;
        Ok(Self {
            session,
            metadata,
            nms_iou_thresh: 0.5,
        })
    }

    /// Overrides the class-aware NMS IoU threshold (default `0.5`).
    #[must_use]
    pub fn with_nms_threshold(mut self, thresh: f32) -> Self {
        self.nms_iou_thresh = thresh;
        self
    }

    /// Returns the parsed sidecar metadata.
    #[must_use]
    pub fn metadata(&self) -> &GeoAiOnnxMetadata {
        &self.metadata
    }
}

impl Detector for OrtDetector {
    fn detect(
        &mut self,
        tile: &ImageTile,
        text_prompt: Option<&str>,
        score_threshold: f32,
    ) -> geoai_core::Result<Vec<Detection>> {
        let (buf, shape) = self.metadata.preprocess_tile(tile)?;
        let model_h = shape[2];
        let model_w = shape[3];
        let input_name = self
            .session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| OrtError::InvalidConfig("ONNX detector has no inputs".into()))?;
        let out_names: Vec<String> = if !self.metadata.output_names.is_empty() {
            self.metadata.output_names.clone()
        } else {
            self.session
                .outputs()
                .iter()
                .map(|o| o.name().to_string())
                .collect()
        };
        if out_names.len() < 2 {
            return Err(OrtError::InvalidOutput(
                "ONNX detector must expose at least two outputs (logits and boxes)".into(),
            )
            .into());
        }

        let tensor = Tensor::from_array((shape, buf)).map_err(OrtError::from)?;
        let outputs = self
            .session
            .run(vec![(input_name, DynValue::from(tensor))])
            .map_err(OrtError::from)?;

        let (logits_name, boxes_name) = select_detector_outputs(&out_names);

        let logits_val = outputs.get(logits_name.as_str()).ok_or_else(|| {
            OrtError::InvalidConfig(format!(
                "configured detector logits output `{logits_name}` not found in model outputs"
            ))
        })?;
        let boxes_val = outputs.get(boxes_name.as_str()).ok_or_else(|| {
            OrtError::InvalidConfig(format!(
                "configured detector boxes output `{boxes_name}` not found in model outputs"
            ))
        })?;
        let (l_shape, l_data) = logits_val
            .try_extract_tensor::<f32>()
            .map_err(OrtError::from)?;
        let (b_shape, b_data) = boxes_val
            .try_extract_tensor::<f32>()
            .map_err(OrtError::from)?;
        if l_shape.iter().any(|&d| d < 0) || b_shape.iter().any(|&d| d < 0) {
            return Err(OrtError::InvalidOutput(format!(
                "negative detector output dimension in logits {l_shape:?} or boxes {b_shape:?}"
            ))
            .into());
        }

        let mut detections = decode_detr_outputs(
            l_data,
            &l_shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
            b_data,
            &b_shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
            self.metadata.box_format,
            model_w,
            model_h,
            tile.width(),
            tile.height(),
            &self.metadata,
            score_threshold,
            self.nms_iou_thresh,
        )?;
        if let Some(prompt) = text_prompt
            && !prompt.trim().is_empty()
        {
            let terms: Vec<String> = prompt
                .split(['.', ',', ';'])
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect();
            if !terms.is_empty() {
                detections.retain(|d| terms.contains(&d.label.to_ascii_lowercase()));
            }
        }
        Ok(detections)
    }
}

/// ONNX Runtime image classifier driven by a Python `geoai` `.onnx.json` sidecar.
pub struct OrtImageClassifier {
    session: Session,
    metadata: GeoAiOnnxMetadata,
}

impl OrtImageClassifier {
    /// Loads `<model>.onnx` and automatically parses `<model>.onnx.json` when present.
    pub fn from_file(model_path: &Path) -> Result<Self> {
        let metadata = GeoAiOnnxMetadata::load_for_model(model_path)?.unwrap_or_default();
        Self::from_file_with_metadata(model_path, metadata)
    }

    /// Loads `<model>.onnx` with explicit [`GeoAiOnnxMetadata`].
    pub fn from_file_with_metadata(model_path: &Path, metadata: GeoAiOnnxMetadata) -> Result<Self> {
        let env = default_environment()?;
        Self::from_file_with_env(&env, model_path, metadata)
    }

    /// Loads `<model>.onnx` using an explicit [`Environment`] and metadata.
    pub fn from_file_with_env(
        env: &Environment,
        model_path: &Path,
        metadata: GeoAiOnnxMetadata,
    ) -> Result<Self> {
        validate_task(&metadata, OnnxTask::ImageClassification)?;
        let session = Session::builder(env)?.commit_from_file(model_path)?;
        Ok(Self { session, metadata })
    }

    /// Loads an ONNX classifier from in-memory bytes.
    pub fn from_bytes(model_bytes: &[u8], metadata: GeoAiOnnxMetadata) -> Result<Self> {
        validate_task(&metadata, OnnxTask::ImageClassification)?;
        let env = default_environment()?;
        let session = Session::builder(&env)?.commit_from_memory(model_bytes)?;
        Ok(Self { session, metadata })
    }

    /// Returns the parsed sidecar metadata.
    #[must_use]
    pub fn metadata(&self) -> &GeoAiOnnxMetadata {
        &self.metadata
    }

    /// Classifies `tile` and returns all classes sorted descending by softmax probability.
    pub fn classify_tile(&mut self, tile: &ImageTile) -> Result<Vec<ClassificationScore>> {
        let (buf, shape) = self.metadata.preprocess_tile(tile)?;
        let input_name = self
            .session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| OrtError::InvalidConfig("ONNX classifier has no inputs".into()))?;
        let output_name = self
            .metadata
            .output_names
            .first()
            .cloned()
            .or_else(|| self.session.outputs().first().map(|o| o.name().to_string()))
            .ok_or_else(|| OrtError::InvalidConfig("ONNX classifier has no outputs".into()))?;

        let tensor = Tensor::from_array((shape, buf))?;
        let outputs = self
            .session
            .run(vec![(input_name, DynValue::from(tensor))])?;
        let out_val = outputs.get(output_name.as_str()).ok_or_else(|| {
            OrtError::InvalidConfig(format!(
                "configured classifier output `{output_name}` not found in model outputs"
            ))
        })?;
        let (out_shape, logits) = out_val.try_extract_tensor::<f32>()?;
        let num_classes = match out_shape.as_ref() {
            [c] if *c > 0 => *c as usize,
            [1, c] if *c > 0 => *c as usize,
            _ => {
                return Err(OrtError::InvalidOutput(format!(
                    "expected 1D [C] or 2D [1, C] classification logits, got {out_shape:?}"
                )));
            }
        };
        if logits.len() < num_classes {
            return Err(OrtError::InvalidOutput(format!(
                "classification logits length {} smaller than expected {num_classes}",
                logits.len()
            )));
        }
        let logits = &logits[..num_classes];
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(OrtError::InvalidOutput(
                "classification logits contain non-finite values".into(),
            ));
        }

        let probs = softmax(logits);
        let names = self.metadata.class_names(logits.len());
        let mut out: Vec<ClassificationScore> = names
            .into_iter()
            .zip(probs.into_iter().zip(logits.iter().copied()))
            .map(|(label, (score, logit))| ClassificationScore {
                label,
                score,
                logit,
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(out)
    }
}

/// Bilinearly upsamples `[C, lh, lw]` logits to `(dst_w, dst_h)` and computes per-pixel argmax
/// class IDs and softmax confidences.
pub(crate) fn logits_to_semantic(
    logits: &[f32],
    num_classes: usize,
    lw: usize,
    lh: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<u16>, Vec<f32>) {
    let hw = lw * lh;
    let mut class_ids = Vec::with_capacity(dst_w * dst_h);
    let mut confidences = Vec::with_capacity(dst_w * dst_h);
    let mut row_vals = vec![0.0f32; num_classes];

    // Precompute horizontal bilinear interpolation parameters once instead of per row.
    let x_interp: Vec<(usize, usize, f32)> = (0..dst_w)
        .map(|c| {
            let sx = if lw == dst_w {
                c as f32
            } else {
                ((c as f32 + 0.5) * lw as f32 / dst_w as f32 - 0.5).clamp(0.0, (lw - 1) as f32)
            };
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(lw - 1);
            (x0, x1, sx - x0 as f32)
        })
        .collect();

    for r in 0..dst_h {
        let sy = if lh == dst_h {
            r as f32
        } else {
            ((r as f32 + 0.5) * lh as f32 / dst_h as f32 - 0.5).clamp(0.0, (lh - 1) as f32)
        };
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(lh - 1);
        let fy = sy - y0 as f32;

        if num_classes == 1 {
            let plane = &logits[..hw];
            for &(x0, x1, fx) in &x_interp {
                let top = plane[y0 * lw + x0] * (1.0 - fx) + plane[y0 * lw + x1] * fx;
                let bot = plane[y1 * lw + x0] * (1.0 - fx) + plane[y1 * lw + x1] * fx;
                let v = top * (1.0 - fy) + bot * fy;
                let p = sigmoid(v);
                if v > 0.0 {
                    class_ids.push(1u16);
                    confidences.push(p.clamp(0.0, 1.0));
                } else {
                    class_ids.push(0u16);
                    confidences.push((1.0 - p).clamp(0.0, 1.0));
                }
            }
            continue;
        }

        for &(x0, x1, fx) in &x_interp {
            let mut best_c = 0usize;
            let mut max_v = f32::NEG_INFINITY;
            for (ch, slot) in row_vals.iter_mut().enumerate() {
                let plane = &logits[ch * hw..(ch + 1) * hw];
                let top = plane[y0 * lw + x0] * (1.0 - fx) + plane[y0 * lw + x1] * fx;
                let bot = plane[y1 * lw + x0] * (1.0 - fx) + plane[y1 * lw + x1] * fx;
                let v = top * (1.0 - fy) + bot * fy;
                *slot = v;
                if v > max_v {
                    max_v = v;
                    best_c = ch;
                }
            }
            let sum_exp: f32 = row_vals.iter().map(|&v| (v - max_v).exp()).sum();
            let conf = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            class_ids.push(best_c as u16);
            confidences.push(conf);
        }
    }
    (class_ids, confidences)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_detr_outputs(
    logits: &[f32],
    l_shape: &[usize],
    boxes: &[f32],
    b_shape: &[usize],
    box_format: BoxFormat,
    model_w: usize,
    model_h: usize,
    tile_w: usize,
    tile_h: usize,
    metadata: &GeoAiOnnxMetadata,
    score_threshold: f32,
    nms_iou_thresh: f32,
) -> Result<Vec<Detection>> {
    if l_shape.len() != 3 || b_shape.len() != 3 || b_shape[2] != 4 {
        return Err(OrtError::InvalidOutput(format!(
            "expected [1, Q, C] logits and [1, Q, 4] boxes, got {l_shape:?} and {b_shape:?}"
        )));
    }
    if l_shape[0] != 1 || b_shape[0] != 1 || l_shape[1] != b_shape[1] || l_shape[2] == 0 {
        return Err(OrtError::InvalidOutput(format!(
            "mismatched or empty detector output shapes: {l_shape:?} and {b_shape:?}"
        )));
    }
    let num_queries = l_shape[1];
    let num_classes = l_shape[2];
    let needed_logits = num_queries
        .checked_mul(num_classes)
        .ok_or_else(|| OrtError::InvalidOutput("detector logits dimensions overflow".into()))?;
    let needed_boxes = num_queries
        .checked_mul(4)
        .ok_or_else(|| OrtError::InvalidOutput("detector boxes dimensions overflow".into()))?;
    if logits.len() < needed_logits || boxes.len() < needed_boxes {
        return Err(OrtError::InvalidOutput(format!(
            "detector buffers ({}, {}) too small for {num_queries} queries and {num_classes} classes",
            logits.len(),
            boxes.len()
        )));
    }
    if logits[..needed_logits].iter().any(|v| !v.is_finite())
        || boxes[..needed_boxes].iter().any(|v| !v.is_finite())
    {
        return Err(OrtError::InvalidOutput(
            "detector outputs contain non-finite values".into(),
        ));
    }
    // Infer DETR's trailing no-object class when explicitly flagged OR when Hugging Face
    // exports `num_labels = K` alongside `K + 1` logits.
    let has_bg = metadata.has_background_class.unwrap_or_else(|| {
        metadata
            .effective_num_classes()
            .is_some_and(|declared| declared + 1 == num_classes)
    });
    let names = metadata.class_names(num_classes);

    let mut dets = Vec::new();
    let fg_classes = if has_bg && num_classes > 1 {
        num_classes - 1
    } else {
        num_classes
    };
    for q in 0..num_queries {
        let q_logits = &logits[q * num_classes..(q + 1) * num_classes];
        // Use softmax for DETR heads with an explicit background/no-object class; use
        // independent per-class sigmoid for multi-label / GroundingDINO-style heads.
        let (best_c, best_score) = if has_bg && num_classes > 1 {
            let max_v = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for &v in q_logits {
                sum_exp += (v - max_v).exp();
            }
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (c, &v) in q_logits[..fg_classes].iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            let score = if sum_exp > 0.0 {
                (best_v - max_v).exp() / sum_exp
            } else {
                0.0
            };
            (best_c, score)
        } else {
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (c, &v) in q_logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            (best_c, sigmoid(best_v))
        };
        if !best_score.is_finite() || best_score < score_threshold {
            continue;
        }

        let b = &boxes[q * 4..(q + 1) * 4];
        let (x0, y0, x1, y1) = match box_format {
            BoxFormat::CxcywhNorm => {
                let cx = b[0] * tile_w as f32;
                let cy = b[1] * tile_h as f32;
                let bw = b[2] * tile_w as f32;
                let bh = b[3] * tile_h as f32;
                (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh)
            }
            BoxFormat::XyxyNorm => (
                b[0] * tile_w as f32,
                b[1] * tile_h as f32,
                b[2] * tile_w as f32,
                b[3] * tile_h as f32,
            ),
            BoxFormat::XyxyPx => {
                let sx = tile_w as f32 / model_w.max(1) as f32;
                let sy = tile_h as f32 / model_h.max(1) as f32;
                (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
            }
        };

        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let col_min = (x0.floor().max(0.0) as usize).min(tile_w);
        let row_min = (y0.floor().max(0.0) as usize).min(tile_h);
        let col_max = (x1.ceil().max(0.0) as usize).min(tile_w);
        let row_max = (y1.ceil().max(0.0) as usize).min(tile_h);
        if col_max <= col_min || row_max <= row_min {
            continue;
        }

        dets.push(Detection {
            bbox: PixelBox {
                col_min,
                row_min,
                col_max,
                row_max,
            },
            score: best_score,
            class_id: best_c,
            label: names
                .get(best_c)
                .cloned()
                .unwrap_or_else(|| format!("class_{best_c}")),
        });
    }

    Ok(class_aware_nms(dets, nms_iou_thresh))
}

fn select_detector_outputs(out_names: &[String]) -> (&String, &String) {
    let logits_idx = out_names
        .iter()
        .position(|n| {
            let lower = n.to_ascii_lowercase();
            lower.contains("logit") || lower.contains("score")
        })
        .unwrap_or(0);
    let boxes_idx = out_names
        .iter()
        .enumerate()
        .find(|&(i, n)| i != logits_idx && n.to_ascii_lowercase().contains("box"))
        .map(|(i, _)| i)
        .unwrap_or_else(|| if logits_idx == 0 { 1 } else { 0 });
    (&out_names[logits_idx], &out_names[boxes_idx])
}

fn class_aware_nms(mut dets: Vec<Detection>, iou_thresh: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::new();
    for cand in dets {
        let suppressed = kept.iter().any(|existing| {
            existing.class_id == cand.class_id && existing.bbox.iou(&cand.bbox) > iou_thresh
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax(xs: &[f32]) -> Vec<f32> {
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = xs.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 {
        vec![0.0; xs.len()]
    } else {
        exps.into_iter().map(|e| e / sum).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_detr_outputs_handles_cxcywh_and_nms() {
        let mut meta = GeoAiOnnxMetadata::default();
        meta.id2label.insert("0".into(), "building".into());
        meta.id2label.insert("1".into(), "tree".into());

        // 3 queries, 2 classes: two overlapping building detections + one tree detection.
        let logits = vec![
            4.0, 0.0, // q0: building (high)
            3.0, 0.0, // q1: overlapping building (lower -> suppressed by NMS)
            0.0, 3.5, // q2: tree
        ];
        let boxes = vec![
            0.5, 0.5, 0.4, 0.4, // [30, 30, 70, 70]
            0.51, 0.5, 0.4, 0.4, // heavily overlaps q0
            0.15, 0.15, 0.2, 0.2, // [5, 5, 25, 25]
        ];

        let dets = decode_detr_outputs(
            &logits,
            &[1, 3, 2],
            &boxes,
            &[1, 3, 4],
            BoxFormat::CxcywhNorm,
            100,
            100,
            100,
            100,
            &meta,
            0.5,
            0.5,
        )
        .unwrap();

        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].label, "building");
        assert_eq!(
            dets[0].bbox,
            PixelBox {
                col_min: 30,
                row_min: 30,
                col_max: 70,
                row_max: 70
            }
        );
        assert_eq!(dets[1].label, "tree");
    }

    #[test]
    fn logits_to_semantic_upsamples_and_computes_confidence() {
        // 2 classes, 2x2 logits upsampled to 4x4.
        let logits = vec![
            5.0, 0.0, 0.0, 0.0, // class 0 high at (0,0)
            0.0, 5.0, 5.0, 5.0, // class 1 high elsewhere
        ];
        let (ids, confs) = logits_to_semantic(&logits, 2, 2, 2, 4, 4);
        assert_eq!(ids.len(), 16);
        assert_eq!(ids[0], 0);
        assert_eq!(ids[15], 1);
        assert!(confs.iter().all(|&c| (0.5..=1.0).contains(&c)));
    }

    #[test]
    fn logits_to_semantic_handles_binary_single_channel_sigmoid() {
        let logits = vec![-4.0f32, 4.0, 0.0, 2.0];
        let (ids, confs) = logits_to_semantic(&logits, 1, 2, 2, 2, 2);
        assert_eq!(ids, vec![0, 1, 0, 1]);
        assert!(confs[0] > 0.95);
        assert!(confs[1] > 0.95);
    }

    #[test]
    fn detector_helpers_handle_mixed_case_and_shape_mismatches() {
        let names = vec!["Boxes".to_string(), "Logits".to_string()];
        let (l, b) = select_detector_outputs(&names);
        assert_eq!(l, "Logits");
        assert_eq!(b, "Boxes");

        let meta = GeoAiOnnxMetadata::default();
        assert!(
            decode_detr_outputs(
                &[1.0; 6],
                &[1, 3, 2],
                &[0.5; 8],
                &[1, 2, 4],
                BoxFormat::CxcywhNorm,
                100,
                100,
                100,
                100,
                &meta,
                0.5,
                0.5,
            )
            .is_err()
        );
    }
}
