use std::path::Path;

use geoai_core::{ImageTile, Mask, PixelPrompt, SegmentOptions, Segmenter};
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorRef};

use crate::sidecar::resize_rgb_to_chw_f32;
use crate::{OrtError, Result, default_environment};

/// Configuration for a two-stage ONNX Segment Anything encoder + decoder session pair
/// (supports SAM 1, MobileSAM, SAM 2, SAM 2.1, and SAM 3 ONNX exports).
#[derive(Debug, Clone)]
pub struct OrtSamConfig {
    /// Expected encoder input edge length in pixels (default `1024`).
    pub input_size: usize,
    /// Per-channel mean matching the input scale (`[0.485, 0.456, 0.406]` when
    /// `rescale_to_unit = true`, or `[123.675, 116.28, 103.53]` for `OrtSamConfig::sam1()`).
    pub mean: [f32; 3],
    /// Per-channel std matching the input scale (`[0.229, 0.224, 0.225]` when
    /// `rescale_to_unit = true`, or `[58.395, 57.12, 57.375]` for `OrtSamConfig::sam1()`).
    pub std: [f32; 3],
    /// Whether pixel values are divided by `255.0` before subtracting `mean` and dividing by `std`.
    pub rescale_to_unit: bool,
    /// Optional explicit encoder input tensor name (defaults to the session's first input).
    pub encoder_input_name: Option<String>,
}

impl Default for OrtSamConfig {
    fn default() -> Self {
        Self {
            input_size: 1024,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            rescale_to_unit: true,
            encoder_input_name: None,
        }
    }
}

impl OrtSamConfig {
    /// Preset for classic SAM 1 / MobileSAM ONNX exports that normalize `[0, 255]` pixels
    /// directly with pixel-scale ImageNet statistics (`[123.675, 116.28, 103.53]`).
    #[must_use]
    pub fn sam1() -> Self {
        Self {
            input_size: 1024,
            mean: [123.675, 116.28, 103.53],
            std: [58.395, 57.12, 57.375],
            rescale_to_unit: false,
            encoder_input_name: None,
        }
    }
}

/// Cached encoder outputs for a single tile, supporting both single-scale (SAM 1 / MobileSAM)
/// and multi-scale high-resolution feature maps (SAM 2 / SAM 2.1 / SAM 3).
#[derive(Debug, Clone)]
pub struct OrtSamEmbeddings {
    /// Primary image embedding tensor `(name, shape, data)`.
    pub image_embed: (String, Vec<usize>, Vec<f32>),
    /// Optional additional high-resolution feature maps (`high_res_feats_0`, `high_res_feats_1`).
    pub extra_features: Vec<(String, Vec<usize>, Vec<f32>)>,
    /// Original tile width in pixels.
    pub orig_width: usize,
    /// Original tile height in pixels.
    pub orig_height: usize,
    /// Resized width inside the encoder input frame.
    pub resized_width: usize,
    /// Resized height inside the encoder input frame.
    pub resized_height: usize,
}

/// ONNX Runtime two-stage Segment Anything backend (`SAM 2`, `SAM 2.1`, `SAM 3`, or `SAM 1`).
pub struct OrtSam {
    encoder: Session,
    decoder: Session,
    config: OrtSamConfig,
}

impl OrtSam {
    /// Loads a SAM encoder/decoder ONNX session pair from disk using [`default_environment`].
    pub fn from_files(
        encoder_path: &Path,
        decoder_path: &Path,
        config: OrtSamConfig,
    ) -> Result<Self> {
        let env = default_environment()?;
        Self::from_files_with_env(&env, encoder_path, decoder_path, config)
    }

    /// Loads a SAM encoder/decoder ONNX session pair from disk using an explicit [`Environment`].
    pub fn from_files_with_env(
        env: &Environment,
        encoder_path: &Path,
        decoder_path: &Path,
        config: OrtSamConfig,
    ) -> Result<Self> {
        let encoder = Session::builder(env)?.commit_from_file(encoder_path)?;
        let decoder = Session::builder(env)?.commit_from_file(decoder_path)?;
        Ok(Self {
            encoder,
            decoder,
            config,
        })
    }

    /// Loads a SAM encoder/decoder ONNX session pair from in-memory `.onnx` byte slices.
    pub fn from_bytes(
        encoder_bytes: &[u8],
        decoder_bytes: &[u8],
        config: OrtSamConfig,
    ) -> Result<Self> {
        let env = default_environment()?;
        Self::from_bytes_with_env(&env, encoder_bytes, decoder_bytes, config)
    }

    /// Loads a SAM encoder/decoder ONNX session pair from in-memory bytes using an explicit [`Environment`].
    pub fn from_bytes_with_env(
        env: &Environment,
        encoder_bytes: &[u8],
        decoder_bytes: &[u8],
        config: OrtSamConfig,
    ) -> Result<Self> {
        let encoder = Session::builder(env)?.commit_from_memory(encoder_bytes)?;
        let decoder = Session::builder(env)?.commit_from_memory(decoder_bytes)?;
        Ok(Self {
            encoder,
            decoder,
            config,
        })
    }

    /// Returns the active [`OrtSamConfig`].
    #[must_use]
    pub fn config(&self) -> &OrtSamConfig {
        &self.config
    }
}

impl Segmenter for OrtSam {
    type Embeddings = OrtSamEmbeddings;

    fn encode_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<Self::Embeddings> {
        let input_size = self.config.input_size;
        if input_size == 0 {
            return Err(OrtError::InvalidConfig("SAM input_size must be non-zero".into()).into());
        }
        let orig_w = tile.width();
        let orig_h = tile.height();
        if orig_w == 0 || orig_h == 0 {
            return Err(OrtError::InvalidConfig("tile dimensions must be non-zero".into()).into());
        }
        let scale = input_size as f32 / orig_w.max(orig_h) as f32;
        let resized_w = ((orig_w as f32 * scale).round() as usize).clamp(1, input_size);
        let resized_h = ((orig_h as f32 * scale).round() as usize).clamp(1, input_size);

        let hw_pad = input_size
            .checked_mul(input_size)
            .ok_or_else(|| OrtError::InvalidConfig("SAM input_size dimensions overflow".into()))?;
        let total_padded = 3usize
            .checked_mul(hw_pad)
            .filter(|&n| n <= 64 * 1024 * 1024)
            .ok_or_else(|| {
                OrtError::InvalidConfig(format!(
                    "SAM input tensor (3x{input_size}x{input_size}) exceeds maximum element limit"
                ))
            })?;
        let resized = resize_rgb_to_chw_f32(tile.rgb(), orig_w, orig_h, resized_w, resized_h, 3);
        let hw_res = resized_w * resized_h;
        let mut padded = vec![0.0f32; total_padded];
        let rescale = if self.config.rescale_to_unit {
            1.0 / 255.0
        } else {
            1.0
        };
        for ch in 0..3 {
            let m = self.config.mean[ch];
            let s = self.config.std[ch].max(1e-6);
            for r in 0..resized_h {
                for c in 0..resized_w {
                    let v = resized[ch * hw_res + r * resized_w + c] * rescale;
                    padded[ch * hw_pad + r * input_size + c] = (v - m) / s;
                }
            }
        }

        let input_name = self
            .config
            .encoder_input_name
            .clone()
            .or_else(|| self.encoder.inputs().first().map(|i| i.name().to_string()))
            .ok_or_else(|| OrtError::InvalidConfig("SAM encoder ONNX has no inputs".into()))?;
        let output_names: Vec<String> = self
            .encoder
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        let tensor = Tensor::from_array(([1usize, 3, input_size, input_size], padded))
            .map_err(OrtError::from)?;
        let outputs = self
            .encoder
            .run(vec![(input_name, SessionInputValue::from(tensor))])
            .map_err(OrtError::from)?;

        let mut extracted = Vec::with_capacity(output_names.len());
        for name in &output_names {
            let val = outputs.get(name.as_str()).ok_or_else(|| {
                OrtError::InvalidOutput(format!("missing SAM encoder output `{name}`"))
            })?;
            let (shape, data) = val.try_extract_tensor::<f32>().map_err(OrtError::from)?;
            if shape.iter().any(|&d| d < 0) {
                return Err(OrtError::InvalidOutput(format!(
                    "SAM encoder output `{name}` has negative dimension in shape {shape:?}"
                ))
                .into());
            }
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            extracted.push((name.clone(), dims, data.to_vec()));
        }
        if extracted.is_empty() {
            return Err(OrtError::InvalidOutput("SAM encoder produced no outputs".into()).into());
        }

        // Prefer an output named `image_embed` / `image_embeddings` as primary, falling back to index 0.
        let primary_idx = extracted
            .iter()
            .position(|(n, _, _)| n.contains("image_embed"))
            .unwrap_or(0);
        let image_embed = extracted.remove(primary_idx);

        Ok(OrtSamEmbeddings {
            image_embed,
            extra_features: extracted,
            orig_width: orig_w,
            orig_height: orig_h,
            resized_width: resized_w,
            resized_height: resized_h,
        })
    }

    fn decode(
        &mut self,
        embeddings: &Self::Embeddings,
        prompts: &[PixelPrompt],
        options: &SegmentOptions,
    ) -> geoai_core::Result<Vec<Mask>> {
        if prompts.is_empty() {
            return Err(geoai_core::Error::InvalidConfig(
                "decode requires at least one prompt".into(),
            ));
        }

        // Match `CandleSam::decode`: when multiple box prompts are passed, decode each box
        // independently (sharing any point prompts across boxes) so every box yields its masks.
        let mut points: Vec<PixelPrompt> = Vec::new();
        let mut boxes: Vec<PixelPrompt> = Vec::new();
        for &p in prompts {
            match p {
                PixelPrompt::Point { .. } => points.push(p),
                PixelPrompt::Box { .. } => boxes.push(p),
            }
        }

        let mut all_masks = Vec::new();
        if boxes.len() > 1 {
            for bx in boxes {
                let mut group = points.clone();
                group.push(bx);
                let mut decoded = self.decode_group(embeddings, &group, options)?;
                if !options.multimask_output && decoded.len() > 1 {
                    decoded.truncate(1);
                }
                all_masks.extend(decoded);
            }
            all_masks.sort_by(|a, b| b.score().total_cmp(&a.score()));
        } else {
            all_masks = self.decode_group(embeddings, prompts, options)?;
            if !options.multimask_output && all_masks.len() > 1 {
                all_masks.truncate(1);
            }
        }
        Ok(all_masks)
    }
}

impl OrtSam {
    fn decode_group(
        &mut self,
        embeddings: &OrtSamEmbeddings,
        prompts: &[PixelPrompt],
        options: &SegmentOptions,
    ) -> geoai_core::Result<Vec<Mask>> {
        let sx = embeddings.resized_width as f32 / embeddings.orig_width as f32;
        let sy = embeddings.resized_height as f32 / embeddings.orig_height as f32;
        let mut coords: Vec<f32> = Vec::new();
        let mut labels: Vec<f32> = Vec::new();
        let mut has_box = false;

        for p in prompts {
            match *p {
                PixelPrompt::Point {
                    col,
                    row,
                    foreground,
                } => {
                    if !col.is_finite() || !row.is_finite() {
                        return Err(OrtError::InvalidConfig(
                            "point prompt coordinates must be finite".into(),
                        )
                        .into());
                    }
                    coords.push(col as f32 * sx);
                    coords.push(row as f32 * sy);
                    labels.push(if foreground { 1.0 } else { 0.0 });
                }
                PixelPrompt::Box {
                    col_min,
                    row_min,
                    col_max,
                    row_max,
                } => {
                    if !col_min.is_finite()
                        || !row_min.is_finite()
                        || !col_max.is_finite()
                        || !row_max.is_finite()
                    {
                        return Err(OrtError::InvalidConfig(
                            "box prompt coordinates must be finite".into(),
                        )
                        .into());
                    }
                    has_box = true;
                    let (x0, x1) = (col_min.min(col_max), col_min.max(col_max));
                    let (y0, y1) = (row_min.min(row_max), row_min.max(row_max));
                    coords.push(x0 as f32 * sx);
                    coords.push(y0 as f32 * sy);
                    labels.push(2.0);
                    coords.push(x1 as f32 * sx);
                    coords.push(y1 as f32 * sy);
                    labels.push(3.0);
                }
            }
        }
        if !has_box {
            // Standard SAM ONNX padding point when no box prompt is present.
            coords.push(0.0);
            coords.push(0.0);
            labels.push(-1.0);
        }

        let num_pts = labels.len();
        let decoder_inputs: Vec<String> = self
            .decoder
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();

        // Borrow cached encoder feature buffers via `TensorRef::from_array_view` (zero copy).
        let mut feed: Vec<(String, SessionInputValue<'_>)> = Vec::new();
        for name in &decoder_inputs {
            if *name == embeddings.image_embed.0 || name.contains("image_embed") {
                let view = TensorRef::from_array_view((
                    embeddings.image_embed.1.as_slice(),
                    embeddings.image_embed.2.as_slice(),
                ))
                .map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(view)));
            } else if let Some((_, dims, data)) =
                embeddings.extra_features.iter().find(|(n, _, _)| n == name)
            {
                let view = TensorRef::from_array_view((dims.as_slice(), data.as_slice()))
                    .map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(view)));
            } else if name.contains("point_coords") {
                let t = Tensor::from_array(([1usize, num_pts, 2], coords.clone()))
                    .map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(t)));
            } else if name.contains("point_labels") {
                let t = Tensor::from_array(([1usize, num_pts], labels.clone()))
                    .map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(t)));
            } else if name.contains("mask_input") && !name.contains("has_") {
                let mask_side = (self.config.input_size / 4).max(1);
                let t = Tensor::from_array((
                    [1usize, 1, mask_side, mask_side],
                    vec![0.0f32; mask_side * mask_side],
                ))
                .map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(t)));
            } else if name.contains("has_mask_input") {
                let t = Tensor::from_array(([1usize], vec![0.0f32])).map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(t)));
            } else if name.contains("orig_im_size") {
                let t = Tensor::from_array((
                    [2usize],
                    vec![embeddings.orig_height as f32, embeddings.orig_width as f32],
                ))
                .map_err(OrtError::from)?;
                feed.push((name.clone(), SessionInputValue::from(t)));
            }
        }

        let decoder_outputs: Vec<String> = self
            .decoder
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        let outputs = self.decoder.run(feed).map_err(OrtError::from)?;

        let mask_name = decoder_outputs
            .iter()
            .find(|n| n.contains("mask"))
            .or_else(|| decoder_outputs.first())
            .ok_or_else(|| OrtError::InvalidOutput("SAM decoder produced no outputs".into()))?;
        // Only an explicit IoU output supplies per-mask quality scores; never fall back to
        // an unrelated positional output or non-IoU logits tensor.
        let iou_name = decoder_outputs.iter().find(|n| n.contains("iou"));

        let mask_val = outputs.get(mask_name.as_str()).ok_or_else(|| {
            OrtError::InvalidOutput(format!("missing SAM decoder output `{mask_name}`"))
        })?;
        let (m_shape, m_data) = mask_val
            .try_extract_tensor::<f32>()
            .map_err(OrtError::from)?;
        if m_shape.len() != 4 || m_shape.iter().any(|&d| d < 0) {
            return Err(OrtError::InvalidOutput(format!(
                "expected 4D non-negative mask logits [B, M, H, W], got {m_shape:?}"
            ))
            .into());
        }
        let num_masks = m_shape[1] as usize;
        let mh = m_shape[2] as usize;
        let mw = m_shape[3] as usize;
        let expected_elems = num_masks
            .checked_mul(mh)
            .and_then(|n| n.checked_mul(mw))
            .ok_or_else(|| OrtError::InvalidOutput("mask logits dimensions overflow".into()))?;
        if num_masks == 0 || mh == 0 || mw == 0 || m_data.len() < expected_elems {
            return Err(OrtError::InvalidOutput(format!(
                "invalid mask logits tensor shape {m_shape:?} for {} elements",
                m_data.len()
            ))
            .into());
        }

        let scores: Vec<f32> = if let Some(sname) = iou_name {
            let score_val = outputs.get(sname.as_str()).ok_or_else(|| {
                OrtError::InvalidOutput(format!("missing SAM decoder output `{sname}`"))
            })?;
            let (_, s_data) = score_val
                .try_extract_tensor::<f32>()
                .map_err(OrtError::from)?;
            if s_data.len() < num_masks {
                return Err(OrtError::InvalidOutput(format!(
                    "IoU output `{sname}` has {} score(s), expected at least {num_masks}",
                    s_data.len()
                ))
                .into());
            }
            if s_data[..num_masks].iter().any(|v| !v.is_finite()) {
                return Err(OrtError::InvalidOutput(format!(
                    "IoU output `{sname}` contains non-finite values"
                ))
                .into());
            }
            s_data[..num_masks].to_vec()
        } else {
            vec![1.0; num_masks]
        };

        let selected_indices: Vec<usize> = if !options.multimask_output && scores.len() > 1 {
            let best_idx = scores
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx);
            vec![best_idx]
        } else {
            (0..scores.len()).collect()
        };

        let (valid_w, valid_h) = if mw == embeddings.orig_width && mh == embeddings.orig_height {
            (mw, mh)
        } else {
            (
                ((mw as f64 * embeddings.resized_width as f64 / self.config.input_size as f64)
                    .round() as usize)
                    .clamp(1, mw),
                ((mh as f64 * embeddings.resized_height as f64 / self.config.input_size as f64)
                    .round() as usize)
                    .clamp(1, mh),
            )
        };

        let mut masks = Vec::with_capacity(selected_indices.len());
        for m in selected_indices {
            let score = scores[m];
            let plane = &m_data[m * mh * mw..(m + 1) * mh * mw];
            let upsampled = unpad_and_resize_mask(
                plane,
                mw,
                mh,
                embeddings.resized_width,
                embeddings.resized_height,
                self.config.input_size,
                embeddings.orig_width,
                embeddings.orig_height,
                options.mask_threshold,
            );
            let stability = compute_stability_score_rect(
                plane,
                mw,
                valid_w,
                valid_h,
                options.mask_threshold,
                options.stability_score_offset,
            );
            masks.push(
                Mask::new(
                    embeddings.orig_width,
                    embeddings.orig_height,
                    upsampled,
                    score,
                )?
                .with_stability_score(stability),
            );
        }

        masks.sort_by(|a, b| b.score().total_cmp(&a.score()));
        Ok(masks)
    }
}

#[allow(clippy::too_many_arguments)]
fn unpad_and_resize_mask(
    logits: &[f32],
    mw: usize,
    mh: usize,
    resized_w: usize,
    resized_h: usize,
    input_size: usize,
    orig_w: usize,
    orig_h: usize,
    threshold: f32,
) -> Vec<bool> {
    if mw == orig_w && mh == orig_h {
        return logits.iter().map(|&v| v > threshold).collect();
    }
    // Map each original pixel into the valid (unpadded) fraction of the mask grid.
    let valid_w = (mw as f32 * (resized_w as f32 / input_size as f32)).max(1.0);
    let valid_h = (mh as f32 * (resized_h as f32 / input_size as f32)).max(1.0);
    let mut out = vec![false; orig_w * orig_h];
    for r in 0..orig_h {
        let sy = ((r as f32 + 0.5) * valid_h / orig_h as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(mh - 1);
        let fy = sy - y0 as f32;
        for c in 0..orig_w {
            let sx = ((c as f32 + 0.5) * valid_w / orig_w as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(mw - 1);
            let fx = sx - x0 as f32;

            let top = logits[y0 * mw + x0] * (1.0 - fx) + logits[y0 * mw + x1] * fx;
            let bot = logits[y1 * mw + x0] * (1.0 - fx) + logits[y1 * mw + x1] * fx;
            let val = top * (1.0 - fy) + bot * fy;
            out[r * orig_w + c] = val > threshold;
        }
    }
    out
}

fn compute_stability_score_rect(
    logits: &[f32],
    stride: usize,
    valid_w: usize,
    valid_h: usize,
    threshold: f32,
    offset: f32,
) -> f32 {
    let offset = offset.abs();
    let high = threshold + offset;
    let low = threshold - offset;
    let mut inter = 0usize;
    let mut union = 0usize;
    for r in 0..valid_h {
        let row_start = r * stride;
        let row_end = (row_start + valid_w).min(logits.len());
        if row_start >= row_end {
            break;
        }
        for &v in &logits[row_start..row_end] {
            if v > low {
                union += 1;
                if v > high {
                    inter += 1;
                }
            }
        }
    }
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpad_and_resize_mask_maps_non_square_tiles() {
        // 4x4 logit grid representing a 1024x1024 padded input whose top half (4x2) is valid
        // for a 16x8 landscape tile.
        let mut logits = vec![-2.0f32; 16];
        logits[0] = 3.0;
        logits[1] = 3.0;
        let mask = unpad_and_resize_mask(&logits, 4, 4, 1024, 512, 1024, 16, 8, 0.0);
        assert_eq!(mask.len(), 16 * 8);
        assert!(mask[0]);
        assert!(!mask[16 * 7 + 15]);
    }

    #[test]
    fn stability_score_rect_ignores_padded_rows() {
        let mut grid = vec![0.0f32; 16];
        for v in &mut grid[0..4] {
            *v = 5.0;
        }
        for v in &mut grid[4..8] {
            *v = -5.0;
        }
        assert!((compute_stability_score_rect(&grid, 4, 4, 2, 0.0, 1.0) - 1.0).abs() < 1e-6);
    }
}
