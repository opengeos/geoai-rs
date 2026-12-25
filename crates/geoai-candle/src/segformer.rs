use std::fmt;
use std::ops::Range;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;
use std::str::FromStr;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Activation, VarBuilder};
use candle_transformers::models::segformer::{
    Config as SegFormerConfig, SemanticSegmentationModel,
};
use geoai_core::{ImageTile, SemanticMap, SemanticSegmenter};

use crate::dinov2::preprocess_rgb_imagenet;
use crate::{CandleError, DevicePreference, Result, resolve_device};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const DEFAULT_SEGFORMER_SIZE: usize = 512;

/// Target `classes * rows * width` elements per upsampled row chunk (64 MiB of `f32`).
///
/// This is not a hard memory ceiling: softmax holds a few chunk-sized tensors at once, and a chunk
/// always covers at least one row.
const MAX_UPSAMPLE_CHUNK_ELEMENTS: usize = 16 * 1024 * 1024;

/// Supported SegFormer MiT encoder presets (`B0` through `B5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SegFormerModel {
    /// SegFormer MiT-B0 (lightweight default, 3.7M params).
    #[default]
    B0,
    /// SegFormer MiT-B1.
    B1,
    /// SegFormer MiT-B2.
    B2,
    /// SegFormer MiT-B3.
    B3,
    /// SegFormer MiT-B4.
    B4,
    /// SegFormer MiT-B5.
    B5,
}

impl SegFormerModel {
    /// Canonical CLI/API slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::B0 => "segformer-b0",
            Self::B1 => "segformer-b1",
            Self::B2 => "segformer-b2",
            Self::B3 => "segformer-b3",
            Self::B4 => "segformer-b4",
            Self::B5 => "segformer-b5",
        }
    }

    /// Returns the standard Hugging Face MiT [`SegFormerConfig`] for this preset.
    #[must_use]
    pub fn config(self) -> SegFormerConfig {
        let (depths, hidden_sizes, decoder_hidden_size) = match self {
            Self::B0 => (vec![2, 2, 2, 2], vec![32, 64, 160, 256], 256),
            Self::B1 => (vec![2, 2, 2, 2], vec![64, 128, 320, 512], 256),
            Self::B2 => (vec![3, 4, 6, 3], vec![64, 128, 320, 512], 768),
            Self::B3 => (vec![3, 4, 18, 3], vec![64, 128, 320, 512], 768),
            Self::B4 => (vec![3, 8, 27, 3], vec![64, 128, 320, 512], 768),
            Self::B5 => (vec![3, 6, 40, 3], vec![64, 128, 320, 512], 768),
        };
        SegFormerConfig {
            id2label: Default::default(),
            num_channels: 3,
            num_encoder_blocks: 4,
            depths,
            sr_ratios: vec![8, 4, 2, 1],
            hidden_sizes,
            patch_sizes: vec![7, 3, 3, 3],
            strides: vec![4, 2, 2, 2],
            num_attention_heads: vec![1, 2, 5, 8],
            mlp_ratios: vec![4, 4, 4, 4],
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-6,
            decoder_hidden_size,
        }
    }
}

impl fmt::Display for SegFormerModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

impl FromStr for SegFormerModel {
    type Err = CandleError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "segformer-b0" | "mit-b0" | "b0" => Ok(Self::B0),
            "segformer-b1" | "mit-b1" | "b1" => Ok(Self::B1),
            "segformer-b2" | "mit-b2" | "b2" => Ok(Self::B2),
            "segformer-b3" | "mit-b3" | "b3" => Ok(Self::B3),
            "segformer-b4" | "mit-b4" | "b4" => Ok(Self::B4),
            "segformer-b5" | "mit-b5" | "b5" => Ok(Self::B5),
            _ => Err(CandleError::InvalidConfig(format!(
                "unknown SegFormer variant `{s}` (expected segformer-b0 through segformer-b5)"
            ))),
        }
    }
}

/// Pure-Rust Candle SegFormer backend implementing [`SemanticSegmenter`].
pub struct CandleSegFormer {
    model: SemanticSegmentationModel,
    num_labels: usize,
    class_names: Vec<String>,
    device: Device,
    input_size: usize,
}

/// Finds the pinned SegFormer preset for a Hub repository. Hub repo ids are case-insensitive, so
/// a different spelling of a catalog repository must not skip its pins.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn pinned_preset(owner: &str, repo: &str) -> Option<&'static crate::PresetSpec> {
    crate::all_presets().iter().find(|p| {
        p.family == "segformer"
            && p.hf_repo
                .is_some_and(|(o, r)| o.eq_ignore_ascii_case(owner) && r.eq_ignore_ascii_case(repo))
    })
}

impl CandleSegFormer {
    /// Downloads a SegFormer checkpoint (`model.safetensors` + `config.json`) from a
    /// Hugging Face repository (for example `"nvidia/segformer-b0-finetuned-ade-512-512"`).
    /// Known catalog presets use their pinned commit revision and SHA-256 digests.
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    pub fn from_hf_repo(repo_id: &str, device: DevicePreference) -> Result<Self> {
        let (owner, repo) = repo_id.split_once('/').ok_or_else(|| {
            CandleError::InvalidConfig(format!(
                "invalid Hugging Face repo id `{repo_id}` (expected owner/repo)"
            ))
        })?;
        let (weights_path, config_path) = if let Some(preset) = pinned_preset(owner, repo) {
            let (w, c) = crate::models::download_preset_files(preset.slug)?;
            let c = c.ok_or_else(|| {
                CandleError::InvalidConfig(format!(
                    "SegFormer preset `{}` is missing config.json companion",
                    preset.slug
                ))
            })?;
            (w, c)
        } else {
            let config_path = crate::download_hf_file(owner, repo, "config.json")?;
            let weights_path = crate::download_hf_file(owner, repo, "model.safetensors")?;
            (weights_path, config_path)
        };
        Self::from_files(&weights_path, &config_path, device)
    }

    /// Loads a SegFormer semantic segmentation checkpoint from a local `.safetensors` file
    /// and a Hugging Face `config.json` file (which supplies architecture hyperparameters and `id2label`).
    #[cfg(not(target_family = "wasm"))]
    pub fn from_files(
        weights_path: &Path,
        config_path: &Path,
        device: DevicePreference,
    ) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(config_path)?;
        let (cfg, num_labels, class_names) = parse_segformer_config_json(&cfg_text)?;
        let dev = resolve_device(device)?;
        // SAFETY: Read-only mmap of safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &dev)? };
        Self::from_var_builder(&cfg, num_labels, class_names, vb, dev)
    }

    /// Loads SegFormer weights from a local `.safetensors` file using a named [`SegFormerModel`] preset.
    #[cfg(not(target_family = "wasm"))]
    pub fn from_preset_file(
        preset: SegFormerModel,
        num_labels: usize,
        class_names: Vec<String>,
        weights_path: &Path,
        device: DevicePreference,
    ) -> Result<Self> {
        let dev = resolve_device(device)?;
        // SAFETY: Read-only mmap of safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &dev)? };
        Self::from_var_builder(&preset.config(), num_labels, class_names, vb, dev)
    }

    /// Loads SegFormer weights from in-memory `.safetensors` bytes (works on WASM).
    pub fn from_safetensors_bytes(
        config: &SegFormerConfig,
        num_labels: usize,
        class_names: Vec<String>,
        bytes: &[u8],
        device: DevicePreference,
    ) -> Result<Self> {
        let dev = resolve_device(device)?;
        let vb = VarBuilder::from_slice_safetensors(bytes, DType::F32, &dev)?;
        Self::from_var_builder(config, num_labels, class_names, vb, dev)
    }

    /// Loads SegFormer weights from in-memory Hugging Face `config.json` text and `.safetensors`
    /// bytes (works on WASM without filesystem access).
    pub fn from_config_json_and_bytes(
        config_json: &str,
        bytes: &[u8],
        device: DevicePreference,
    ) -> Result<Self> {
        let (cfg, num_labels, class_names) = parse_segformer_config_json(config_json)?;
        Self::from_safetensors_bytes(&cfg, num_labels, class_names, bytes, device)
    }

    /// Constructs [`CandleSegFormer`] from a Candle [`VarBuilder`].
    pub fn from_var_builder(
        config: &SegFormerConfig,
        num_labels: usize,
        class_names: Vec<String>,
        vb: VarBuilder,
        device: Device,
    ) -> Result<Self> {
        if num_labels == 0 || num_labels > usize::from(u16::MAX) + 1 {
            return Err(CandleError::InvalidConfig(format!(
                "SegFormer num_labels ({num_labels}) must be in 1..={}",
                usize::from(u16::MAX) + 1
            )));
        }
        validate_segformer_config(config)?;
        let model = SemanticSegmentationModel::new(config, num_labels, vb)?;
        let names = if class_names.is_empty() {
            extract_class_names(config, num_labels)
        } else {
            class_names
        };
        Ok(Self {
            model,
            num_labels,
            class_names: names,
            device,
            input_size: DEFAULT_SEGFORMER_SIZE,
        })
    }

    /// Overrides the square model input resolution (rounded to a multiple of 32).
    #[must_use]
    pub fn with_input_size(mut self, size: usize) -> Self {
        let rounded = size.max(32).div_ceil(32) * 32;
        self.input_size = rounded;
        self
    }

    /// Active compute device.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Number of semantic output classes.
    #[must_use]
    pub fn num_labels(&self) -> usize {
        self.num_labels
    }
}

fn parse_segformer_config_json(config_json: &str) -> Result<(SegFormerConfig, usize, Vec<String>)> {
    let cfg: SegFormerConfig = serde_json::from_str(config_json)
        .map_err(|e| CandleError::InvalidConfig(format!("invalid SegFormer config.json: {e}")))?;
    let num_labels = cfg.id2label.len().max(1);
    let class_names = extract_class_names(&cfg, num_labels);
    Ok((cfg, num_labels, class_names))
}

fn extract_class_names(cfg: &SegFormerConfig, num_labels: usize) -> Vec<String> {
    (0..num_labels)
        .map(|i| {
            cfg.id2label
                .get(&i.to_string())
                .cloned()
                .unwrap_or_else(|| format!("class_{i}"))
        })
        .collect()
}

impl SemanticSegmenter for CandleSegFormer {
    fn segment_semantic(&mut self, tile: &ImageTile) -> geoai_core::Result<SemanticMap> {
        let input = preprocess_rgb_imagenet(
            tile,
            self.input_size,
            self.input_size,
            IMAGENET_MEAN,
            IMAGENET_STD,
            &self.device,
        )
        .map_err(CandleError::into_core)?;

        // Output logits shape: [1, num_labels, H_out, W_out] (typically H/4, W/4).
        let logits = self
            .model
            .forward(&input)
            .map_err(|e| CandleError::Candle(e).into_core())?;

        logits_to_semantic_map(
            &logits,
            tile.width(),
            tile.height(),
            self.num_labels,
            self.class_names.clone(),
            MAX_UPSAMPLE_CHUNK_ELEMENTS,
        )
        .map_err(CandleError::into_core)
    }
}

fn validate_segformer_config(config: &SegFormerConfig) -> Result<()> {
    const MAX_ENCODER_BLOCKS: usize = 16;
    const MAX_BLOCK_DEPTH: usize = 256;

    let blocks = config.num_encoder_blocks;
    if blocks == 0 || blocks > MAX_ENCODER_BLOCKS {
        return Err(CandleError::InvalidConfig(format!(
            "SegFormer num_encoder_blocks ({blocks}) must be in 1..={MAX_ENCODER_BLOCKS}"
        )));
    }
    let checks: [(&str, usize); 7] = [
        ("depths", config.depths.len()),
        ("sr_ratios", config.sr_ratios.len()),
        ("hidden_sizes", config.hidden_sizes.len()),
        ("patch_sizes", config.patch_sizes.len()),
        ("strides", config.strides.len()),
        ("num_attention_heads", config.num_attention_heads.len()),
        ("mlp_ratios", config.mlp_ratios.len()),
    ];
    for (name, len) in checks {
        if len < blocks {
            return Err(CandleError::InvalidConfig(format!(
                "SegFormer config.{name} has length {len}, expected at least {blocks}"
            )));
        }
    }
    for i in 0..blocks {
        if config.depths[i] == 0 || config.depths[i] > MAX_BLOCK_DEPTH {
            return Err(CandleError::InvalidConfig(format!(
                "SegFormer config.depths[{i}] ({}) must be in 1..={MAX_BLOCK_DEPTH}",
                config.depths[i]
            )));
        }
        if config.hidden_sizes[i] == 0
            || config.num_attention_heads[i] == 0
            || config.sr_ratios[i] == 0
            || config.patch_sizes[i] == 0
            || config.strides[i] == 0
            || config.mlp_ratios[i] == 0
        {
            return Err(CandleError::InvalidConfig(format!(
                "SegFormer encoder block {i} hyperparameters must all be non-zero"
            )));
        }
        if !config.hidden_sizes[i].is_multiple_of(config.num_attention_heads[i]) {
            return Err(CandleError::InvalidConfig(format!(
                "SegFormer config.hidden_sizes[{i}] ({}) must be divisible by num_attention_heads[{i}] ({})",
                config.hidden_sizes[i], config.num_attention_heads[i]
            )));
        }
    }
    if config.num_channels == 0 || config.decoder_hidden_size == 0 {
        return Err(CandleError::InvalidConfig(
            "SegFormer num_channels and decoder_hidden_size must be non-zero".into(),
        ));
    }
    Ok(())
}

/// Bilinearly resamples `logits` (`[1, C, H, W]`) to `height x width` and returns only the output
/// rows in `rows`, as `[1, C, rows, width]`.
///
/// Rows sample the same source coordinates as
/// `logits.upsample_bilinear2d(height, width, false)`, so consecutive ranges join without seams.
fn upsample_logit_rows(
    logits: &Tensor,
    width: usize,
    height: usize,
    rows: Range<usize>,
) -> candle_core::Result<Tensor> {
    let (_, _, src_height, _) = logits.dims4()?;
    let device = logits.device();
    let count = rows.len();
    let scale = src_height as f64 / height as f64;
    let mut upper = Vec::with_capacity(count);
    let mut lower = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    for row in rows {
        let src = (scale * (row as f64 + 0.5) - 0.5).max(0.0);
        let top = (src.floor() as usize).min(src_height - 1);
        upper.push(top as u32);
        lower.push((top + 1).min(src_height - 1) as u32);
        weights.push((src - top as f64).clamp(0.0, 1.0) as f32);
    }

    let upper = logits.index_select(&Tensor::from_vec(upper, count, device)?, 2)?;
    let lower = logits.index_select(&Tensor::from_vec(lower, count, device)?, 2)?;
    let weights = Tensor::from_vec(weights, (1, 1, count, 1), device)?.to_dtype(logits.dtype())?;
    let blended = (&upper + (lower - &upper)?.broadcast_mul(&weights)?)?;
    // The height already matches, so this interpolates along the width only.
    blended.upsample_bilinear2d(count, width, false)
}

/// Resamples raw `[1, C, H, W]` logits to `width x height` and reduces them to per-pixel class
/// IDs and confidences.
///
/// Works in row chunks of at most `max_chunk_elements` upsampled values (but at least one row), so
/// peak memory does not grow with `height * num_classes`.
fn logits_to_semantic_map(
    logits: &Tensor,
    width: usize,
    height: usize,
    num_classes: usize,
    class_names: Vec<String>,
    max_chunk_elements: usize,
) -> Result<SemanticMap> {
    let logits = logits.contiguous()?;
    let chunk_rows = (max_chunk_elements / (num_classes * width).max(1)).max(1);
    let mut class_ids: Vec<u16> = Vec::with_capacity(width * height);
    let mut confidences: Vec<f32> = Vec::with_capacity(width * height);

    for start in (0..height).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(height);
        let chunk = upsample_logit_rows(&logits, width, height, start..end)?;

        if num_classes == 1 {
            let flat = chunk
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for v in flat {
                let p = 1.0 / (1.0 + (-v).exp());
                if v > 0.0 {
                    class_ids.push(1);
                    confidences.push(p.clamp(0.0, 1.0));
                } else {
                    class_ids.push(0);
                    confidences.push((1.0 - p).clamp(0.0, 1.0));
                }
            }
        } else {
            // Softmax over the class dimension, then reduce on-device so only class IDs and
            // confidences are copied to CPU RAM.
            let probs = candle_nn::ops::softmax(&chunk, 1)?.squeeze(0)?;
            let argmax = probs
                .argmax(0)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let max_probs = probs
                .max(0)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            class_ids.extend(argmax.into_iter().map(|c| c as u16));
            confidences.extend(max_probs.into_iter().map(|p| p.clamp(0.0, 1.0)));
        }
    }

    let (map_classes, names) = if num_classes > 1 {
        (num_classes, class_names)
    } else if class_names.len() >= 2 {
        (2, class_names)
    } else {
        let fg = class_names
            .into_iter()
            .next()
            .unwrap_or_else(|| "foreground".into());
        (2, vec!["background".into(), fg])
    };
    SemanticMap::new(width, height, map_classes, class_ids, confidences, names)
        .map_err(|e| CandleError::InvalidConfig(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::GeoTransform;

    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    #[test]
    fn pinned_preset_ignores_repo_id_case() {
        let repo = "segformer-b0-finetuned-ade-512-512";
        for (owner, repo) in [
            ("nvidia", repo.to_string()),
            ("NVIDIA", repo.to_uppercase()),
        ] {
            let preset = pinned_preset(owner, &repo).expect("catalog repository is pinned");
            assert_eq!(preset.slug, "segformer-b0-ade");
        }
        assert!(pinned_preset("nvidia", "segformer-b1-finetuned-ade-512-512").is_none());
        assert!(pinned_preset("someone", repo).is_none());
    }

    #[test]
    fn segformer_presets_and_forward_pass() {
        assert_eq!(
            "segformer-b0".parse::<SegFormerModel>().unwrap(),
            SegFormerModel::B0
        );
        assert_eq!(
            "mit-b5".parse::<SegFormerModel>().unwrap(),
            SegFormerModel::B5
        );

        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
        let cfg = SegFormerModel::B0.config();
        let mut seg = CandleSegFormer::from_var_builder(
            &cfg,
            3,
            vec!["background".into(), "building".into(), "road".into()],
            vb,
            Device::Cpu,
        )
        .unwrap()
        .with_input_size(64);

        let tile = ImageTile::new(
            48,
            40,
            vec![100u8; 48 * 40 * 3],
            GeoTransform::north_up(0.0, 40.0, 1.0, 1.0),
        )
        .unwrap();
        let map = seg.segment_semantic(&tile).unwrap();
        assert_eq!((map.width, map.height, map.num_classes), (48, 40, 3));
        assert_eq!(map.class_ids.len(), 48 * 40);
        assert_eq!(map.class_name(1), "building");
    }

    #[test]
    fn validate_segformer_config_rejects_zero_and_excessive_fields() {
        let mut cfg = SegFormerModel::B0.config();
        cfg.num_attention_heads[0] = 0;
        assert!(validate_segformer_config(&cfg).is_err());

        let mut cfg = SegFormerModel::B0.config();
        cfg.hidden_sizes[0] = 0;
        assert!(validate_segformer_config(&cfg).is_err());

        let mut cfg = SegFormerModel::B0.config();
        cfg.hidden_sizes[0] = 33;
        cfg.num_attention_heads[0] = 2;
        assert!(validate_segformer_config(&cfg).is_err());

        let mut cfg = SegFormerModel::B0.config();
        cfg.num_encoder_blocks = 100;
        assert!(validate_segformer_config(&cfg).is_err());

        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
        assert!(
            CandleSegFormer::from_var_builder(
                &SegFormerModel::B0.config(),
                usize::from(u16::MAX) + 2,
                vec![],
                vb,
                Device::Cpu,
            )
            .is_err()
        );
    }

    #[test]
    fn logits_to_semantic_map_supports_binary_sigmoid_and_multiclass_argmax() {
        // Binary (C = 1): negative -> class 0, positive -> class 1.
        let bin_logits =
            Tensor::from_vec(vec![-3.0f32, 3.0, 0.0, 2.0], (1, 1, 2, 2), &Device::Cpu).unwrap();
        let bin_map =
            logits_to_semantic_map(&bin_logits, 2, 2, 1, vec!["building".into()], 1024).unwrap();
        assert_eq!(bin_map.num_classes, 2);
        assert_eq!(bin_map.class_ids, vec![0, 1, 0, 1]);
        assert_eq!(bin_map.class_name(0), "background");
        assert_eq!(bin_map.class_name(1), "building");
        assert!(bin_map.confidences[0] > 0.9);
        assert!(bin_map.confidences[1] > 0.9);

        // Multi-class (C = 3): verify on-device argmax/max match expected classes.
        let mc_logits = Tensor::from_vec(
            vec![
                5.0f32, 0.0, 0.0, 0.0, // class 0
                0.0, 6.0, 0.0, 1.0, // class 1
                0.0, 0.0, 7.0, 2.0, // class 2
            ],
            (1, 3, 2, 2),
            &Device::Cpu,
        )
        .unwrap();
        let mc_map = logits_to_semantic_map(
            &mc_logits,
            2,
            2,
            3,
            vec!["a".into(), "b".into(), "c".into()],
            1024,
        )
        .unwrap();
        assert_eq!(mc_map.class_ids, vec![0, 1, 2, 2]);
        assert!(mc_map.confidences.iter().all(|&c| c > 0.5 && c <= 1.0));
    }

    /// Deterministic logits with distinct, well-separated values.
    fn varied_logits(classes: usize, h: usize, w: usize) -> Tensor {
        let data: Vec<f32> = (0..classes * h * w)
            .map(|i| ((i as f32 * 12.9898).sin() * 43_758.547).fract() * 8.0)
            .collect();
        Tensor::from_vec(data, (1, classes, h, w), &Device::Cpu).unwrap()
    }

    #[test]
    fn chunked_upsampling_matches_full_tile_upsampling() {
        // Upsampling (even and odd ratios), same size, downsampling, mixed axes, single row/column.
        let sizes = [(32, 32), (37, 29), (8, 9), (5, 3), (4, 31), (31, 4), (1, 1)];
        for classes in [1usize, 5] {
            let logits = varied_logits(classes, 9, 8);
            for (width, height) in sizes {
                let full = logits.upsample_bilinear2d(height, width, false).unwrap();
                let (ids, confs) = if classes == 1 {
                    let v = full.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    v.iter()
                        .map(|&v| {
                            let p = 1.0 / (1.0 + (-v).exp());
                            if v > 0.0 { (1, p) } else { (0, 1.0 - p) }
                        })
                        .unzip()
                } else {
                    let probs = candle_nn::ops::softmax(&full, 1)
                        .unwrap()
                        .squeeze(0)
                        .unwrap();
                    let ids = probs.argmax(0).unwrap().flatten_all().unwrap();
                    let max = probs.max(0).unwrap().flatten_all().unwrap();
                    (ids.to_vec1::<u32>().unwrap(), max.to_vec1::<f32>().unwrap())
                };

                // Fewer elements than one row, 1, 2 and 7 rows per chunk, and a single chunk.
                for rows in [0, 1, 2, 7, height] {
                    let map = logits_to_semantic_map(
                        &logits,
                        width,
                        height,
                        classes,
                        vec![],
                        rows * classes * width,
                    )
                    .unwrap();
                    let case = format!("{classes} classes, {width}x{height}, {rows} rows");
                    assert_eq!(map.class_ids.len(), width * height, "{case}");
                    assert!(
                        map.class_ids
                            .iter()
                            .zip(&ids)
                            .all(|(&a, &b)| u32::from(a) == b),
                        "class IDs differ: {case}"
                    );
                    assert!(
                        map.confidences
                            .iter()
                            .zip(&confs)
                            .all(|(a, b)| (a - b).abs() < 1e-5),
                        "confidences differ: {case}"
                    );
                }
            }
        }
    }
}
