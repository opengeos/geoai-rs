#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::segment_anything::{
    image_encoder::ImageEncoderViT,
    mask_decoder::MaskDecoder,
    tiny_vit::{TinyViT, tiny_vit_5m},
};
use geoai_core::{ImageTile, Mask, MaskLogits, PixelPrompt, SegmentOptions, Segmenter};

use crate::prompt_encoder::SamPromptEncoder;
use crate::{CandleError, DevicePreference, Result, SamModel, resolve_device};

const IMAGE_SIZE: usize = 1024;
const VIT_PATCH_SIZE: usize = 16;
const PROMPT_EMBED_DIM: usize = 256;

#[derive(Debug)]
enum ImageEncoder {
    ViT(Box<ImageEncoderViT>),
    TinyViT(Box<TinyViT>),
}

impl Module for ImageEncoder {
    fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::ViT(vit) => vit.forward(xs),
            Self::TinyViT(vit) => vit.forward(xs),
        }
    }
}

/// Cached SAM image-encoder embeddings for a single [`ImageTile`].
#[derive(Debug, Clone)]
pub struct SamEmbeddings {
    image_embeddings: Tensor,
    original_width: usize,
    original_height: usize,
    resized_width: usize,
    resized_height: usize,
}

impl SamEmbeddings {
    /// Original tile width in pixels.
    pub fn original_width(&self) -> usize {
        self.original_width
    }

    /// Original tile height in pixels.
    pub fn original_height(&self) -> usize {
        self.original_height
    }
}

/// Pure-Rust Segment Anything (MobileSAM and SAM ViT-B/L/H) backed by Candle.
#[derive(Debug)]
pub struct CandleSam {
    model: SamModel,
    device: Device,
    image_encoder: ImageEncoder,
    prompt_encoder: SamPromptEncoder,
    mask_decoder: MaskDecoder,
    dense_pe: Tensor,
    pixel_mean: Tensor,
    pixel_std: Tensor,
}

impl CandleSam {
    /// Downloads (or loads from local cache) weights from Hugging Face Hub and
    /// initializes a [`CandleSam`] segmenter.
    ///
    /// # Errors
    ///
    /// Returns an error if the preset has no default Hub weights, download fails,
    /// device initialization fails, or safetensors loading fails.
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    pub fn from_hub(model: SamModel, device: DevicePreference) -> Result<Self> {
        let path = crate::download_model(model)?;
        Self::from_safetensors_file(model, path, device)
    }

    /// Loads a [`CandleSam`] model from a local `.safetensors` file using memory mapping.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot be initialized or the weights file
    /// cannot be loaded.
    #[cfg(not(target_family = "wasm"))]
    pub fn from_safetensors_file(
        model: SamModel,
        path: impl AsRef<Path>,
        device: DevicePreference,
    ) -> Result<Self> {
        let device = resolve_device(device)?;
        // SAFETY: The safetensors file is read-only for the lifetime of the loaded tensors.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device)? };
        Self::from_var_builder(model, device, vb)
    }

    /// Loads a [`CandleSam`] model from an in-memory `.safetensors` byte slice.
    ///
    /// Works on both native targets and WebAssembly.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot be initialized or the buffer is not
    /// valid safetensors weights for `model`.
    pub fn from_safetensors_bytes(
        model: SamModel,
        bytes: &[u8],
        device: DevicePreference,
    ) -> Result<Self> {
        let device = resolve_device(device)?;
        let vb = VarBuilder::from_slice_safetensors(bytes, DType::F32, &device)?;
        Self::from_var_builder(model, device, vb)
    }

    /// Builds a [`CandleSam`] from an already constructed Candle [`VarBuilder`].
    ///
    /// # Errors
    ///
    /// Returns [`CandleError::Candle`] if any expected weight tensor is missing
    /// or has the wrong shape.
    pub fn from_var_builder(model: SamModel, device: Device, vb: VarBuilder) -> Result<Self> {
        let image_embedding_size = IMAGE_SIZE / VIT_PATCH_SIZE;

        let image_encoder = match model.vit_config() {
            None => ImageEncoder::TinyViT(Box::new(tiny_vit_5m(vb.pp("image_encoder"))?)),
            Some((embed_dim, depth, num_heads, global_attn_indexes)) => {
                ImageEncoder::ViT(Box::new(ImageEncoderViT::new(
                    IMAGE_SIZE,
                    VIT_PATCH_SIZE,
                    3,
                    embed_dim,
                    depth,
                    num_heads,
                    PROMPT_EMBED_DIM,
                    true,
                    true,
                    true,
                    14,
                    global_attn_indexes,
                    vb.pp("image_encoder"),
                )?))
            }
        };

        let prompt_encoder = SamPromptEncoder::new(
            PROMPT_EMBED_DIM,
            (image_embedding_size, image_embedding_size),
            (IMAGE_SIZE, IMAGE_SIZE),
            16,
            vb.pp("prompt_encoder"),
        )?;

        let mask_decoder = MaskDecoder::new(PROMPT_EMBED_DIM, 3, 3, 256, vb.pp("mask_decoder"))?;

        let dense_pe = prompt_encoder.get_dense_pe()?;

        let pixel_mean =
            Tensor::new(&[123.675f32, 116.28, 103.53], &device)?.reshape((1, 3, 1, 1))?;
        let pixel_std = Tensor::new(&[58.395f32, 57.12, 57.375], &device)?.reshape((1, 3, 1, 1))?;

        Ok(Self {
            model,
            device,
            image_encoder,
            prompt_encoder,
            mask_decoder,
            dense_pe,
            pixel_mean,
            pixel_std,
        })
    }

    /// Returns the SAM variant loaded by this instance.
    pub fn model(&self) -> SamModel {
        self.model
    }

    /// Returns the Candle [`Device`] executing this model.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn preprocess_tile(&self, tile: &ImageTile) -> Result<(Tensor, usize, usize)> {
        let orig_w = tile.width();
        let orig_h = tile.height();
        if orig_w == 0 || orig_h == 0 {
            return Err(CandleError::InvalidPrompt(
                "image tile dimensions must be non-zero".into(),
            ));
        }

        let (resized_w, resized_h) = resized_longest_side(orig_w, orig_h, IMAGE_SIZE);
        let img = Tensor::from_slice(tile.rgb(), (orig_h, orig_w, 3), &self.device)?
            .permute((2, 0, 1))?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?;

        let img = if (resized_h, resized_w) != (orig_h, orig_w) {
            img.upsample_bilinear2d(resized_h, resized_w, false)?
        } else {
            img
        };

        let img = img
            .broadcast_sub(&self.pixel_mean)?
            .broadcast_div(&self.pixel_std)?;
        let img = img.pad_with_zeros(2, 0, IMAGE_SIZE - resized_h)?;
        let img = img.pad_with_zeros(3, 0, IMAGE_SIZE - resized_w)?;
        Ok((img, resized_w, resized_h))
    }

    fn decode_single_group(
        &self,
        embeddings: &SamEmbeddings,
        points: &[(f32, f32, bool)],
        box_prompt: Option<[f32; 4]>,
        mask_input: Option<&MaskLogits>,
        options: &SegmentOptions,
    ) -> Result<Vec<Mask>> {
        let points_tensors = if points.is_empty() {
            None
        } else {
            let n = points.len();
            let mut coords = Vec::with_capacity(n * 2);
            let mut labels = Vec::with_capacity(n);
            for &(x, y, fg) in points {
                coords.push(x);
                coords.push(y);
                labels.push(if fg { 1.0f32 } else { 0.0f32 });
            }
            let coords = Tensor::from_vec(coords, (1, n, 2), &self.device)?;
            let labels = Tensor::from_vec(labels, (1, n), &self.device)?;
            Some((coords, labels))
        };

        let box_tensor = match box_prompt {
            Some(b) => Some(Tensor::from_vec(b.to_vec(), (1, 4), &self.device)?),
            None => None,
        };

        let mask_tensor = match mask_input {
            Some(logits) => {
                let expected_side = IMAGE_SIZE / 4;
                if logits.width() != expected_side || logits.height() != expected_side {
                    return Err(CandleError::InvalidPrompt(format!(
                        "mask_input must have dimensions {expected_side}x{expected_side}, got {}x{}",
                        logits.width(),
                        logits.height()
                    )));
                }
                if logits.data().iter().any(|v| !v.is_finite()) {
                    return Err(CandleError::InvalidPrompt(
                        "mask_input logits must be finite".into(),
                    ));
                }
                Some(Tensor::from_slice(
                    logits.data(),
                    (1, 1, expected_side, expected_side),
                    &self.device,
                )?)
            }
            None => None,
        };

        let (sparse_pe, dense_pe) = self.prompt_encoder.forward(
            points_tensors.as_ref().map(|(c, l)| (c, l)),
            box_tensor.as_ref(),
            mask_tensor.as_ref(),
        )?;

        let (low_res_masks, iou_preds) = self.mask_decoder.forward(
            &embeddings.image_embeddings,
            &self.dense_pe,
            &sparse_pe,
            &dense_pe,
            options.multimask_output,
        )?;

        self.postprocess_decoder_batch(embeddings, &low_res_masks, &iou_preds, options, true)
            .map(|mut batch| batch.pop().unwrap_or_default())
    }

    fn decode_single_point_batch(
        &self,
        embeddings: &SamEmbeddings,
        points_batch: &[(f32, f32, bool)],
        options: &SegmentOptions,
    ) -> Result<Vec<Vec<Mask>>> {
        let batch_size = points_batch.len();
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let mut coords = Vec::with_capacity(batch_size * 2);
        let mut labels = Vec::with_capacity(batch_size);
        for &(x, y, fg) in points_batch {
            coords.push(x);
            coords.push(y);
            labels.push(if fg { 1.0f32 } else { 0.0f32 });
        }
        let coords_t = Tensor::from_vec(coords, (batch_size, 1, 2), &self.device)?;
        let labels_t = Tensor::from_vec(labels, (batch_size, 1), &self.device)?;
        let (sparse_pe, dense_pe) =
            self.prompt_encoder
                .forward(Some((&coords_t, &labels_t)), None, None)?;

        // Candle's `MaskDecoder::forward` expands image_embeddings / dense_pe to batch_size
        // via broadcast; pass them directly so all `batch_size` prompts decode in one pass.
        let (low_res_masks, iou_preds) = self.mask_decoder.forward(
            &embeddings.image_embeddings,
            &self.dense_pe,
            &sparse_pe,
            &dense_pe,
            options.multimask_output,
        )?;
        self.postprocess_decoder_batch(embeddings, &low_res_masks, &iou_preds, options, false)
    }

    fn postprocess_decoder_batch(
        &self,
        embeddings: &SamEmbeddings,
        low_res_masks: &Tensor,
        iou_preds: &Tensor,
        options: &SegmentOptions,
        attach_logits: bool,
    ) -> Result<Vec<Vec<Mask>>> {
        let batch_size = low_res_masks.dim(0)?;
        let num_masks = low_res_masks.dim(1)?;
        let low_res_h = low_res_masks.dim(2)?;
        let low_res_w = low_res_masks.dim(3)?;
        let valid_w = ((low_res_w as f64 * embeddings.resized_width as f64 / IMAGE_SIZE as f64)
            .round() as usize)
            .clamp(1, low_res_w);
        let valid_h = ((low_res_h as f64 * embeddings.resized_height as f64 / IMAGE_SIZE as f64)
            .round() as usize)
            .clamp(1, low_res_h);

        let low_res_cpu = low_res_masks.to_device(&Device::Cpu)?;
        let iou_cpu = iou_preds.to_device(&Device::Cpu)?;

        // Post-process masks on-device: upsample to 1024x1024 -> crop unpadded region ->
        // resize to original tile (skipping no-op crops/resizes) -> threshold to u8.
        let upsampled_1024 = low_res_masks.upsample_bilinear2d(IMAGE_SIZE, IMAGE_SIZE, false)?;
        let unpadded =
            if embeddings.resized_height == IMAGE_SIZE && embeddings.resized_width == IMAGE_SIZE {
                upsampled_1024
            } else {
                upsampled_1024.i((
                    ..,
                    ..,
                    ..embeddings.resized_height,
                    ..embeddings.resized_width,
                ))?
            };
        let upsampled = if embeddings.original_height == embeddings.resized_height
            && embeddings.original_width == embeddings.resized_width
        {
            unpadded
        } else {
            unpadded.contiguous()?.upsample_bilinear2d(
                embeddings.original_height,
                embeddings.original_width,
                false,
            )?
        };
        let thresh =
            Tensor::new(options.mask_threshold, &self.device)?.broadcast_as(upsampled.shape())?;
        let binary_u8 = upsampled
            .gt(&thresh)?
            .to_dtype(DType::U8)?
            .to_device(&Device::Cpu)?;

        let mut per_item = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let ious = iou_cpu.get(b)?.to_vec1::<f32>()?;
            let low_res_b = low_res_cpu.get(b)?;
            let bin_b = binary_u8.get(b)?;
            let mut masks = Vec::with_capacity(num_masks);
            for (m, &iou) in ious.iter().enumerate().take(num_masks) {
                let logits = low_res_b.get(m)?.flatten_all()?.to_vec1::<f32>()?;
                let stability = geoai_core::compute_stability_score_rect(
                    &logits,
                    low_res_w,
                    valid_w,
                    valid_h,
                    options.mask_threshold,
                    options.stability_score_offset,
                );
                let raw = bin_b.get(m)?.flatten_all()?.to_vec1::<u8>()?;
                let data: Vec<bool> = raw.into_iter().map(|v| v != 0).collect();
                let mut mask = Mask::new(
                    embeddings.original_width,
                    embeddings.original_height,
                    data,
                    iou,
                )
                .map_err(|e| CandleError::InvalidPrompt(e.to_string()))?
                .with_stability_score(stability);
                if attach_logits {
                    let low_res = MaskLogits::new(low_res_w, low_res_h, logits)
                        .map_err(|e| CandleError::InvalidPrompt(e.to_string()))?;
                    mask = mask.with_low_res_logits(low_res);
                }
                masks.push(mask);
            }
            sort_masks_desc(&mut masks);
            per_item.push(masks);
        }
        Ok(per_item)
    }
}

impl Segmenter for CandleSam {
    type Embeddings = SamEmbeddings;

    fn encode_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<Self::Embeddings> {
        let (input, resized_width, resized_height) =
            self.preprocess_tile(tile).map_err(CandleError::into_core)?;
        let image_embeddings = self
            .image_encoder
            .forward(&input)
            .map_err(|e| CandleError::from(e).into_core())?;
        Ok(SamEmbeddings {
            image_embeddings,
            original_width: tile.width(),
            original_height: tile.height(),
            resized_width,
            resized_height,
        })
    }

    /// Decodes `prompts` against cached `embeddings`, returning masks sorted by
    /// descending score.
    ///
    /// When multiple [`PixelPrompt::Box`] prompts are passed in one call, each
    /// box is decoded independently; any [`PixelPrompt::Point`] prompts passed
    /// in the same call are shared across every box group. To apply distinct
    /// point refinements to separate objects, call `decode` once per object
    /// reusing the same `embeddings`.
    fn decode(
        &mut self,
        embeddings: &Self::Embeddings,
        prompts: &[PixelPrompt],
        options: &SegmentOptions,
    ) -> geoai_core::Result<Vec<Mask>> {
        self.decode_with_mask(embeddings, prompts, None, options)
    }

    fn decode_with_mask(
        &mut self,
        embeddings: &Self::Embeddings,
        prompts: &[PixelPrompt],
        mask_input: Option<&MaskLogits>,
        options: &SegmentOptions,
    ) -> geoai_core::Result<Vec<Mask>> {
        if prompts.is_empty() {
            return Err(geoai_core::Error::InvalidConfig(
                "at least one point or box prompt is required".into(),
            ));
        }
        if let Some(logits) = mask_input {
            let expected_side = IMAGE_SIZE / 4;
            if logits.width() != expected_side || logits.height() != expected_side {
                return Err(geoai_core::Error::InvalidConfig(format!(
                    "mask_input must have dimensions {expected_side}x{expected_side}, got {}x{}",
                    logits.width(),
                    logits.height()
                )));
            }
            if logits.data().iter().any(|v| !v.is_finite()) {
                return Err(geoai_core::Error::InvalidConfig(
                    "mask_input logits must be finite".into(),
                ));
            }
        }

        let scale_x = embeddings.resized_width as f64 / embeddings.original_width as f64;
        let scale_y = embeddings.resized_height as f64 / embeddings.original_height as f64;

        let mut points = Vec::new();
        let mut boxes = Vec::new();
        for prompt in prompts {
            match *prompt {
                PixelPrompt::Point {
                    col,
                    row,
                    foreground,
                } => {
                    if !col.is_finite() || !row.is_finite() {
                        return Err(CandleError::InvalidPrompt(
                            "point prompt coordinates must be finite".into(),
                        )
                        .into_core());
                    }
                    points.push(((col * scale_x) as f32, (row * scale_y) as f32, foreground));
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
                        return Err(CandleError::InvalidPrompt(
                            "box prompt coordinates must be finite".into(),
                        )
                        .into_core());
                    }
                    let (x0, x1) = (col_min.min(col_max), col_min.max(col_max));
                    let (y0, y1) = (row_min.min(row_max), row_min.max(row_max));
                    boxes.push([
                        (x0 * scale_x) as f32,
                        (y0 * scale_y) as f32,
                        (x1 * scale_x) as f32,
                        (y1 * scale_y) as f32,
                    ]);
                }
            }
        }

        let mut masks = if boxes.is_empty() {
            self.decode_single_group(embeddings, &points, None, mask_input, options)
                .map_err(CandleError::into_core)?
        } else {
            let mut all = Vec::new();
            for b in boxes {
                let group_masks = self
                    .decode_single_group(embeddings, &points, Some(b), mask_input, options)
                    .map_err(CandleError::into_core)?;
                all.extend(group_masks);
            }
            all
        };

        sort_masks_desc(&mut masks);
        Ok(masks)
    }

    fn decode_batch(
        &mut self,
        embeddings: &Self::Embeddings,
        prompt_groups: &[&[PixelPrompt]],
        options: &SegmentOptions,
    ) -> geoai_core::Result<Vec<Vec<Mask>>> {
        // Bound peak upsampled mask tensor memory (~64 MiB of f32 = 16M elements) across
        // both the 1024x1024 intermediate upsample and the original tile resolution.
        const MAX_DECODE_BATCH: usize = 8;
        const TARGET_BATCH_FLOATS: usize = 16 * 1024 * 1024;

        // Fast path: every group is a single point prompt (e.g. automatic mask generation).
        let all_single_points = !prompt_groups.is_empty()
            && prompt_groups
                .iter()
                .all(|g| g.len() == 1 && matches!(g[0], PixelPrompt::Point { .. }));
        if !all_single_points {
            let mut results = Vec::with_capacity(prompt_groups.len());
            for group in prompt_groups {
                results.push(self.decode(embeddings, group, options)?);
            }
            return Ok(results);
        }

        let num_masks = if options.multimask_output { 3usize } else { 1 };
        let orig_pixels = embeddings
            .original_width
            .saturating_mul(embeddings.original_height);
        let max_plane = orig_pixels.max(IMAGE_SIZE * IMAGE_SIZE);
        let per_item_floats = num_masks.saturating_mul(max_plane).max(1);
        let batch_size = (TARGET_BATCH_FLOATS / per_item_floats).clamp(1, MAX_DECODE_BATCH);

        let scale_x = embeddings.resized_width as f64 / embeddings.original_width as f64;
        let scale_y = embeddings.resized_height as f64 / embeddings.original_height as f64;
        let mut scaled = Vec::with_capacity(prompt_groups.len());
        for group in prompt_groups {
            if let PixelPrompt::Point {
                col,
                row,
                foreground,
            } = group[0]
            {
                if !col.is_finite() || !row.is_finite() {
                    return Err(CandleError::InvalidPrompt(
                        "point prompt coordinates must be finite".into(),
                    )
                    .into_core());
                }
                scaled.push(((col * scale_x) as f32, (row * scale_y) as f32, foreground));
            }
        }

        let mut out = Vec::with_capacity(prompt_groups.len());
        for chunk in scaled.chunks(batch_size) {
            let batch_masks = self
                .decode_single_point_batch(embeddings, chunk, options)
                .map_err(CandleError::into_core)?;
            out.extend(batch_masks);
        }
        Ok(out)
    }
}

fn sort_masks_desc(masks: &mut [Mask]) {
    masks.sort_by(|a, b| match (a.score().is_nan(), b.score().is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.score().total_cmp(&a.score()),
    });
}

/// Computes target `(width, height)` scaling the longest side to `target_longest`.
pub(crate) fn resized_longest_side(
    width: usize,
    height: usize,
    target_longest: usize,
) -> (usize, usize) {
    let scale = target_longest as f64 / width.max(height) as f64;
    let new_w = ((width as f64 * scale) + 0.5).floor().max(1.0) as usize;
    let new_h = ((height as f64 * scale) + 0.5).floor().max(1.0) as usize;
    (new_w.min(target_longest), new_h.min(target_longest))
}

/// Computes SAM's mask stability score from raw logits.
#[cfg(test)]
pub(crate) fn compute_stability_score(logits: &[f32], threshold: f32, offset: f32) -> f32 {
    geoai_core::compute_stability_score_rect(
        logits,
        logits.len(),
        logits.len(),
        1,
        threshold,
        offset,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resized_longest_side_preserves_aspect_ratio() {
        assert_eq!(resized_longest_side(1024, 512, 1024), (1024, 512));
        assert_eq!(resized_longest_side(2048, 1024, 1024), (1024, 512));
        assert_eq!(resized_longest_side(256, 512, 1024), (512, 1024));
        assert_eq!(resized_longest_side(600, 400, 1024), (1024, 683));
    }

    #[test]
    fn stability_score_measures_sharp_vs_uncertain_logits() {
        let sharp = [5.0, 5.0, -5.0, -5.0];
        assert!((compute_stability_score(&sharp, 0.0, 1.0) - 1.0).abs() < 1e-6);

        let soft = [2.0, 0.5, -0.5, -2.0];
        // > 1.0: 1 value; > -1.0: 3 values -> 1/3
        assert!((compute_stability_score(&soft, 0.0, 1.0) - (1.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn stability_score_rect_ignores_zero_padded_region() {
        // 4x4 grid where top 4x2 (valid region) has sharp logits (+5/-5) and bottom 4x2
        // (padded area) has uncertain logits (0.0) that would otherwise tank stability.
        let mut grid = vec![0.0f32; 16];
        for v in &mut grid[0..4] {
            *v = 5.0;
        }
        for v in &mut grid[4..8] {
            *v = -5.0;
        }
        let rect_score = geoai_core::compute_stability_score_rect(&grid, 4, 4, 2, 0.0, 1.0);
        assert!((rect_score - 1.0).abs() < 1e-6);
        let full_score = compute_stability_score(&grid, 0.0, 1.0);
        assert!(full_score < 0.5);
    }

    #[test]
    fn decode_batch_and_mask_refinement_work_offline() {
        use candle_nn::VarMap;
        use geoai_core::{MaskLogits, PixelPrompt, SegmentOptions, Segmenter};

        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let mut sam = CandleSam::from_var_builder(SamModel::MobileSam, dev.clone(), vb).unwrap();

        let emb = SamEmbeddings {
            image_embeddings: Tensor::zeros((1, PROMPT_EMBED_DIM, 64, 64), DType::F32, &dev)
                .unwrap(),
            original_width: 64,
            original_height: 64,
            resized_width: 1024,
            resized_height: 1024,
        };
        let opts = SegmentOptions::default();

        let p0 = [PixelPrompt::Point {
            col: 16.0,
            row: 16.0,
            foreground: true,
        }];
        let p1 = [PixelPrompt::Point {
            col: 32.0,
            row: 32.0,
            foreground: true,
        }];
        let p2 = [PixelPrompt::Point {
            col: 48.0,
            row: 48.0,
            foreground: false,
        }];

        let seq0 = sam.decode(&emb, &p0, &opts).unwrap();
        let seq1 = sam.decode(&emb, &p1, &opts).unwrap();
        let seq2 = sam.decode(&emb, &p2, &opts).unwrap();

        // Low-res 256x256 logits are attached to every decoded mask.
        let prior = seq0[0].low_res_logits().expect("expected low_res_logits");
        assert_eq!((prior.width(), prior.height()), (256, 256));

        // Interactive refinement via decode_with_mask succeeds with prior logits and rejects invalid shapes/NaNs.
        let refined = sam.decode_with_mask(&emb, &p0, Some(prior), &opts).unwrap();
        assert_eq!(refined.len(), seq0.len());
        let bad_shape = MaskLogits::new(16, 16, vec![0.0; 256]).unwrap();
        assert!(
            sam.decode_with_mask(&emb, &p0, Some(&bad_shape), &opts)
                .is_err()
        );
        let bad_nan = MaskLogits::new(256, 256, vec![f32::NAN; 256 * 256]).unwrap();
        assert!(
            sam.decode_with_mask(&emb, &p0, Some(&bad_nan), &opts)
                .is_err()
        );

        // Batched single-point decoding matches sequential decode outputs.
        let batched = sam.decode_batch(&emb, &[&p0, &p1, &p2], &opts).unwrap();
        assert_eq!(batched.len(), 3);
        for (b_masks, s_masks) in batched.iter().zip([&seq0, &seq1, &seq2]) {
            assert_eq!(b_masks.len(), s_masks.len());
            for (bm, sm) in b_masks.iter().zip(s_masks.iter()) {
                assert_eq!(bm.data(), sm.data());
                assert!((bm.score() - sm.score()).abs() < 1e-4);
            }
        }
    }

    /// Opt-in end-to-end parity test against real MobileSAM weights on a clean synthetic
    /// foreground target, checking mask IoU, predicted score, stability score, and cached
    /// `encode_tile` + `decode` equivalence with one-shot `segment`.
    ///
    /// Run with: `cargo test -p geoai-candle -- --ignored`
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    #[test]
    #[ignore = "requires MobileSAM weights from Hugging Face Hub"]
    fn mobilesam_parity_matches_reference_box_and_point_masks() {
        use geoai_core::{GeoTransform, ImageTile, Mask, PixelPrompt, SegmentOptions, Segmenter};

        let (w, h) = (256usize, 256usize);
        let mut rgb = vec![18u8; w * h * 3];
        let mut ref_data = vec![false; w * h];
        for r in 80..176 {
            for c in 80..176 {
                let idx = (r * w + c) * 3;
                rgb[idx] = 240;
                rgb[idx + 1] = 240;
                rgb[idx + 2] = 240;
                ref_data[r * w + c] = true;
            }
        }
        let tile =
            ImageTile::new(w, h, rgb, GeoTransform::north_up(0.0, h as f64, 1.0, 1.0)).unwrap();
        let ref_mask = Mask::new(w, h, ref_data, 1.0).unwrap();

        let mut sam = CandleSam::from_hub(SamModel::MobileSam, DevicePreference::Cpu).unwrap();
        let emb = sam.encode_tile(&tile).unwrap();
        let opts = SegmentOptions::default();

        let pt_prompt = [PixelPrompt::Point {
            col: 128.0,
            row: 128.0,
            foreground: true,
        }];
        let pt_masks = sam.decode(&emb, &pt_prompt, &opts).unwrap();
        let best_pt = &pt_masks[0];
        let pt_iou = best_pt.iou(&ref_mask);
        assert!(
            pt_iou >= 0.85,
            "expected point mask IoU >= 0.85, got {pt_iou:.3}"
        );
        assert!(
            best_pt.score() >= 0.80,
            "low predicted IoU: {}",
            best_pt.score()
        );
        assert!(best_pt.stability_score().unwrap_or(0.0) >= 0.85);

        let box_prompt = [PixelPrompt::Box {
            col_min: 78.0,
            row_min: 78.0,
            col_max: 178.0,
            row_max: 178.0,
        }];
        let box_masks = sam.decode(&emb, &box_prompt, &opts).unwrap();
        let box_iou = box_masks[0].iou(&ref_mask);
        assert!(
            box_iou >= 0.90,
            "expected box mask IoU >= 0.90, got {box_iou:.3}"
        );

        // One-shot `segment` helper must match cached `encode_tile` + `decode`.
        let oneshot = sam.segment(&tile, &box_prompt).unwrap();
        assert_eq!(oneshot[0].data(), box_masks[0].data());
    }
}
