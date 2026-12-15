use std::fmt;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;
use std::str::FromStr;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::clip::{ClipConfig, ClipModel};
use candle_transformers::models::siglip::{Config as SigLipConfig, Model as SigLipModel};
use geoai_core::{ClassificationScore, ImageTile, ZeroShotClassifier};
use tokenizers::Tokenizer;

use crate::dinov2::preprocess_rgb_imagenet;
use crate::{CandleError, DevicePreference, Result, resolve_device};

const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const SIGLIP_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const SIGLIP_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Supported CLIP / SigLIP zero-shot classification presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeroShotModel {
    /// OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`).
    #[default]
    ClipVitBasePatch32,
    /// Google SigLIP Base Patch16-224 (`google/siglip-base-patch16-224`).
    SigLipBasePatch16_224,
}

impl ZeroShotModel {
    /// Canonical CLI/API slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ClipVitBasePatch32 => "clip-vit-b-32",
            Self::SigLipBasePatch16_224 => "siglip-base-224",
        }
    }

    /// Default Hugging Face `(owner, repo, filename)` for the safetensors weights.
    #[must_use]
    pub const fn hf_weights_source(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::ClipVitBasePatch32 => (
                "sentence-transformers",
                "clip-ViT-B-32",
                "0_CLIPModel/model.safetensors",
            ),
            Self::SigLipBasePatch16_224 => {
                ("google", "siglip-base-patch16-224", "model.safetensors")
            }
        }
    }

    /// Default Hugging Face `(owner, repo, filename)` for the tokenizer JSON.
    #[must_use]
    pub const fn hf_tokenizer_source(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::ClipVitBasePatch32 => ("openai", "clip-vit-base-patch32", "tokenizer.json"),
            Self::SigLipBasePatch16_224 => ("google", "siglip-base-patch16-224", "tokenizer.json"),
        }
    }
}

impl fmt::Display for ZeroShotModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

impl FromStr for ZeroShotModel {
    type Err = CandleError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "clip" | "clip-vit-b-32" | "clip-vit-base-patch32" => Ok(Self::ClipVitBasePatch32),
            "siglip" | "siglip-base-224" | "siglip-base-patch16-224" => {
                Ok(Self::SigLipBasePatch16_224)
            }
            _ => Err(CandleError::InvalidConfig(format!(
                "unknown zero-shot model `{s}` (expected clip-vit-b-32 or siglip-base-224)"
            ))),
        }
    }
}

/// Pure-Rust Candle CLIP zero-shot classifier implementing [`ZeroShotClassifier`].
pub struct CandleClip {
    model: ClipModel,
    tokenizer: Tokenizer,
    device: Device,
    image_size: usize,
    pad_id: u32,
    max_seq_len: usize,
}

impl CandleClip {
    /// Downloads CLIP ViT-B/32 weights and tokenizer from Hugging Face Hub.
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    pub fn from_hub(device: DevicePreference) -> Result<Self> {
        let (w_owner, w_repo, weights_file) = ZeroShotModel::ClipVitBasePatch32.hf_weights_source();
        let (t_owner, t_repo, tok_file) = ZeroShotModel::ClipVitBasePatch32.hf_tokenizer_source();
        let weights_path = crate::download_hf_file(w_owner, w_repo, weights_file)?;
        let tok_path = crate::download_hf_file(t_owner, t_repo, tok_file)?;
        Self::from_files(&weights_path, &tok_path, device)
    }

    /// Loads CLIP ViT-B/32 from local `.safetensors` and `tokenizer.json` files.
    #[cfg(not(target_family = "wasm"))]
    pub fn from_files(
        weights_path: &Path,
        tokenizer_path: &Path,
        device: DevicePreference,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            CandleError::InvalidConfig(format!("failed loading CLIP tokenizer: {e}"))
        })?;
        let dev = resolve_device(device)?;
        // SAFETY: Read-only mmap of safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &dev)? };
        Self::from_var_builder(ClipConfig::vit_base_patch32(), vb, tokenizer, dev)
    }

    /// Loads CLIP from in-memory `.safetensors` and `tokenizer.json` byte slices (WASM-safe).
    pub fn from_bytes(
        weights_bytes: &[u8],
        tokenizer_bytes: &[u8],
        device: DevicePreference,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes).map_err(|e| {
            CandleError::InvalidConfig(format!("failed parsing CLIP tokenizer: {e}"))
        })?;
        let dev = resolve_device(device)?;
        let vb = VarBuilder::from_slice_safetensors(weights_bytes, DType::F32, &dev)?;
        Self::from_var_builder(ClipConfig::vit_base_patch32(), vb, tokenizer, dev)
    }

    /// Constructs [`CandleClip`] from a [`ClipConfig`], [`VarBuilder`], and [`Tokenizer`].
    pub fn from_var_builder(
        cfg: ClipConfig,
        vb: VarBuilder,
        tokenizer: Tokenizer,
        device: Device,
    ) -> Result<Self> {
        let image_size = cfg.image_size;
        let max_seq_len = cfg.text_config.max_position_embeddings;
        let pad_id = tokenizer.token_to_id("<|endoftext|>").unwrap_or(
            cfg.text_config
                .pad_with
                .as_deref()
                .and_then(|t| tokenizer.token_to_id(t))
                .unwrap_or(0),
        );
        let model = ClipModel::new(vb, &cfg)?;
        Ok(Self {
            model,
            tokenizer,
            device,
            image_size,
            pad_id,
            max_seq_len,
        })
    }

    /// Returns the compute device backing this CLIP model.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn tokenize_batch(&self, labels: &[&str]) -> Result<Tensor> {
        tokenize_padded(
            &self.tokenizer,
            labels,
            self.pad_id,
            self.max_seq_len,
            false,
            true,
            &self.device,
        )
    }
}

impl ZeroShotClassifier for CandleClip {
    fn classify_tile(
        &mut self,
        tile: &ImageTile,
        labels: &[&str],
    ) -> geoai_core::Result<Vec<ClassificationScore>> {
        if labels.is_empty() {
            return Err(geoai_core::Error::InvalidConfig(
                "classify_tile requires at least one candidate label".into(),
            ));
        }
        let pixel_values = preprocess_rgb_imagenet(
            tile,
            self.image_size,
            self.image_size,
            CLIP_MEAN,
            CLIP_STD,
            &self.device,
        )
        .map_err(CandleError::into_core)?;
        let input_ids = self
            .tokenize_batch(labels)
            .map_err(CandleError::into_core)?;
        let (_logits_per_text, logits_per_image) = self
            .model
            .forward(&pixel_values, &input_ids)
            .map_err(|e| CandleError::Candle(e).into_core())?;

        let raw_logits = logits_per_image
            .squeeze(0)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| CandleError::Candle(e).into_core())?;
        let probs = softmax_slice(&raw_logits);
        Ok(build_sorted_scores(labels, &raw_logits, &probs))
    }

    fn rank_tiles(
        &mut self,
        tiles: &[&ImageTile],
        query: &str,
    ) -> geoai_core::Result<Vec<(usize, f32)>> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        const BATCH_SIZE: usize = 16;
        let input_ids = self
            .tokenize_batch(&[query])
            .map_err(CandleError::into_core)?;
        let mut ranked = Vec::with_capacity(tiles.len());
        for (chunk_idx, chunk) in tiles.chunks(BATCH_SIZE).enumerate() {
            let mut batch_tensors = Vec::with_capacity(chunk.len());
            for tile in chunk {
                batch_tensors.push(
                    preprocess_rgb_imagenet(
                        tile,
                        self.image_size,
                        self.image_size,
                        CLIP_MEAN,
                        CLIP_STD,
                        &self.device,
                    )
                    .map_err(CandleError::into_core)?,
                );
            }
            let pixel_batch =
                Tensor::cat(&batch_tensors, 0).map_err(|e| CandleError::Candle(e).into_core())?;
            let (_logits_per_text, logits_per_image) = self
                .model
                .forward(&pixel_batch, &input_ids)
                .map_err(|e| CandleError::Candle(e).into_core())?;
            let scores = logits_per_image
                .squeeze(1)
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| CandleError::Candle(e).into_core())?;
            let base = chunk_idx * BATCH_SIZE;
            for (offset, score) in scores.into_iter().enumerate() {
                ranked.push((base + offset, score));
            }
        }
        ranked.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b.1.total_cmp(&a.1),
        });
        Ok(ranked)
    }
}

/// Pure-Rust Candle SigLIP zero-shot classifier implementing [`ZeroShotClassifier`].
///
/// Unlike CLIP (softmax across labels), SigLIP calibrates each label independently via
/// sigmoid probabilities, making it well suited for multi-label geospatial tagging.
pub struct CandleSigLip {
    model: SigLipModel,
    tokenizer: Tokenizer,
    device: Device,
    image_size: usize,
    pad_id: u32,
    max_seq_len: usize,
}

impl CandleSigLip {
    /// Downloads SigLIP Base Patch16-224 weights and tokenizer from Hugging Face Hub.
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    pub fn from_hub(device: DevicePreference) -> Result<Self> {
        let (w_owner, w_repo, weights_file) =
            ZeroShotModel::SigLipBasePatch16_224.hf_weights_source();
        let (t_owner, t_repo, tok_file) =
            ZeroShotModel::SigLipBasePatch16_224.hf_tokenizer_source();
        let weights_path = crate::download_hf_file(w_owner, w_repo, weights_file)?;
        let tok_path = crate::download_hf_file(t_owner, t_repo, tok_file)?;
        Self::from_files(&weights_path, &tok_path, device)
    }

    /// Loads SigLIP from local `.safetensors` and `tokenizer.json` files.
    #[cfg(not(target_family = "wasm"))]
    pub fn from_files(
        weights_path: &Path,
        tokenizer_path: &Path,
        device: DevicePreference,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            CandleError::InvalidConfig(format!("failed loading SigLIP tokenizer: {e}"))
        })?;
        let dev = resolve_device(device)?;
        // SAFETY: Read-only mmap of safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &dev)? };
        Self::from_var_builder(SigLipConfig::base_patch16_224(), vb, tokenizer, dev)
    }

    /// Loads SigLIP from in-memory `.safetensors` and `tokenizer.json` byte slices (WASM-safe).
    pub fn from_bytes(
        weights_bytes: &[u8],
        tokenizer_bytes: &[u8],
        device: DevicePreference,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes).map_err(|e| {
            CandleError::InvalidConfig(format!("failed parsing SigLIP tokenizer: {e}"))
        })?;
        let dev = resolve_device(device)?;
        let vb = VarBuilder::from_slice_safetensors(weights_bytes, DType::F32, &dev)?;
        Self::from_var_builder(SigLipConfig::base_patch16_224(), vb, tokenizer, dev)
    }

    /// Constructs [`CandleSigLip`] from a [`SigLipConfig`], [`VarBuilder`], and [`Tokenizer`].
    pub fn from_var_builder(
        cfg: SigLipConfig,
        vb: VarBuilder,
        tokenizer: Tokenizer,
        device: Device,
    ) -> Result<Self> {
        let image_size = cfg.vision_config.image_size;
        let max_seq_len = cfg.text_config.max_position_embeddings;
        let pad_id = tokenizer
            .token_to_id("</s>")
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(1);
        let model = SigLipModel::new(&cfg, vb)?;
        Ok(Self {
            model,
            tokenizer,
            device,
            image_size,
            pad_id,
            max_seq_len,
        })
    }

    /// Returns the compute device backing this SigLIP model.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl ZeroShotClassifier for CandleSigLip {
    fn classify_tile(
        &mut self,
        tile: &ImageTile,
        labels: &[&str],
    ) -> geoai_core::Result<Vec<ClassificationScore>> {
        if labels.is_empty() {
            return Err(geoai_core::Error::InvalidConfig(
                "classify_tile requires at least one candidate label".into(),
            ));
        }
        let pixel_values = preprocess_rgb_imagenet(
            tile,
            self.image_size,
            self.image_size,
            SIGLIP_MEAN,
            SIGLIP_STD,
            &self.device,
        )
        .map_err(CandleError::into_core)?;
        // HF SigLIP uses padding="max_length" and unmasked final-token pooling, so every
        // sequence is padded to `self.max_seq_len` while preserving the terminal `</s>` token.
        let input_ids = tokenize_padded(
            &self.tokenizer,
            labels,
            self.pad_id,
            self.max_seq_len,
            true,
            true,
            &self.device,
        )
        .map_err(CandleError::into_core)?;

        let (_logits_per_text, logits_per_image) = self
            .model
            .forward(&pixel_values, &input_ids)
            .map_err(|e| CandleError::Candle(e).into_core())?;
        let raw_logits = logits_per_image
            .squeeze(0)
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| CandleError::Candle(e).into_core())?;
        let probs: Vec<f32> = raw_logits
            .iter()
            .map(|&x| 1.0 / (1.0 + (-x).exp()))
            .collect();
        Ok(build_sorted_scores(labels, &raw_logits, &probs))
    }

    fn rank_tiles(
        &mut self,
        tiles: &[&ImageTile],
        query: &str,
    ) -> geoai_core::Result<Vec<(usize, f32)>> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        const BATCH_SIZE: usize = 16;
        let input_ids = tokenize_padded(
            &self.tokenizer,
            &[query],
            self.pad_id,
            self.max_seq_len,
            true,
            true,
            &self.device,
        )
        .map_err(CandleError::into_core)?;
        let mut ranked = Vec::with_capacity(tiles.len());
        for (chunk_idx, chunk) in tiles.chunks(BATCH_SIZE).enumerate() {
            let mut batch_tensors = Vec::with_capacity(chunk.len());
            for tile in chunk {
                batch_tensors.push(
                    preprocess_rgb_imagenet(
                        tile,
                        self.image_size,
                        self.image_size,
                        SIGLIP_MEAN,
                        SIGLIP_STD,
                        &self.device,
                    )
                    .map_err(CandleError::into_core)?,
                );
            }
            let pixel_batch =
                Tensor::cat(&batch_tensors, 0).map_err(|e| CandleError::Candle(e).into_core())?;
            let (_logits_per_text, logits_per_image) = self
                .model
                .forward(&pixel_batch, &input_ids)
                .map_err(|e| CandleError::Candle(e).into_core())?;
            let scores = logits_per_image
                .squeeze(1)
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| CandleError::Candle(e).into_core())?;
            let base = chunk_idx * BATCH_SIZE;
            for (offset, score) in scores.into_iter().enumerate() {
                ranked.push((base + offset, score));
            }
        }
        ranked.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b.1.total_cmp(&a.1),
        });
        Ok(ranked)
    }
}

fn tokenize_padded(
    tokenizer: &Tokenizer,
    labels: &[&str],
    pad_id: u32,
    max_seq_len: usize,
    pad_to_max_length: bool,
    preserve_terminal_token: bool,
    device: &Device,
) -> Result<Tensor> {
    if max_seq_len == 0 {
        return Err(CandleError::InvalidConfig(
            "max_seq_len must be at least 1".into(),
        ));
    }
    let mut encoded: Vec<Vec<u32>> = Vec::with_capacity(labels.len());
    let mut target_len = if pad_to_max_length {
        max_seq_len
    } else {
        1usize
    };
    for &label in labels {
        let enc = tokenizer
            .encode(label, true)
            .map_err(|e| CandleError::InvalidConfig(format!("tokenization failed: {e}")))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.is_empty() {
            ids.push(pad_id);
        }
        if ids.len() > max_seq_len {
            let terminal = ids.last().copied();
            ids.truncate(max_seq_len);
            if preserve_terminal_token
                && let Some(eos) = terminal
                && let Some(last) = ids.last_mut()
            {
                *last = eos;
            }
        }
        if !pad_to_max_length {
            target_len = target_len.max(ids.len());
        }
        encoded.push(ids);
    }

    let mut flat = Vec::with_capacity(labels.len() * target_len);
    for mut ids in encoded {
        ids.resize(target_len, pad_id);
        flat.extend(ids);
    }
    Ok(Tensor::from_vec(flat, (labels.len(), target_len), device)?)
}

fn softmax_slice(logits: &[f32]) -> Vec<f32> {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= f32::EPSILON {
        vec![0.0; logits.len()]
    } else {
        exps.into_iter().map(|e| e / sum).collect()
    }
}

fn build_sorted_scores(labels: &[&str], logits: &[f32], probs: &[f32]) -> Vec<ClassificationScore> {
    let mut out: Vec<ClassificationScore> = labels
        .iter()
        .zip(logits.iter())
        .zip(probs.iter())
        .map(|((&label, &logit), &score)| ClassificationScore {
            label: label.to_string(),
            score,
            logit,
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::GeoTransform;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    fn test_tokenizer() -> Tokenizer {
        let vocab = ["<pad>", "</s>", "buildings", "forest", "water"]
            .into_iter()
            .enumerate()
            .map(|(idx, tok)| (tok.to_string(), idx as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<pad>".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace));
        tok
    }

    struct DeterministicBackend;

    impl candle_nn::var_builder::SimpleBackend for DeterministicBackend {
        fn get(
            &self,
            s: candle_core::Shape,
            _name: &str,
            _h: candle_nn::Init,
            dtype: DType,
            dev: &Device,
        ) -> candle_core::Result<Tensor> {
            let n = s.elem_count();
            let data: Vec<f32> = (0..n)
                .map(|i| (((i.wrapping_mul(2654435761) >> 24) as f32) / 255.0 - 0.5) * 0.05)
                .collect();
            Tensor::from_vec(data, s, dev)?.to_dtype(dtype)
        }

        fn get_unchecked(
            &self,
            _name: &str,
            dtype: DType,
            dev: &Device,
        ) -> candle_core::Result<Tensor> {
            Tensor::full(0.01f32, (), dev)?.to_dtype(dtype)
        }

        fn contains_tensor(&self, _name: &str) -> bool {
            true
        }
    }

    #[test]
    fn clip_and_siglip_forward_passes_work_offline() {
        assert_eq!(
            "clip-vit-b-32".parse::<ZeroShotModel>().unwrap(),
            ZeroShotModel::ClipVitBasePatch32
        );
        assert_eq!(
            "siglip-base-224".parse::<ZeroShotModel>().unwrap(),
            ZeroShotModel::SigLipBasePatch16_224
        );

        let tile = ImageTile::new(
            32,
            32,
            vec![120u8; 32 * 32 * 3],
            GeoTransform::north_up(0.0, 32.0, 1.0, 1.0),
        )
        .unwrap();

        let vb_clip =
            VarBuilder::from_backend(Box::new(DeterministicBackend), DType::F32, Device::Cpu);
        let mut clip = CandleClip::from_var_builder(
            ClipConfig::vit_base_patch32(),
            vb_clip,
            test_tokenizer(),
            Device::Cpu,
        )
        .unwrap();
        let scores = clip
            .classify_tile(&tile, &["buildings", "forest", "water"])
            .unwrap();
        assert_eq!(scores.len(), 3);
        let sum: f32 = scores.iter().map(|s| s.score).sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "expected softmax sum ~1.0, got {sum}"
        );

        let vb_siglip =
            VarBuilder::from_backend(Box::new(DeterministicBackend), DType::F32, Device::Cpu);
        let mut siglip = CandleSigLip::from_var_builder(
            SigLipConfig::base_patch16_224(),
            vb_siglip,
            test_tokenizer(),
            Device::Cpu,
        )
        .unwrap();
        let sig_scores = siglip
            .classify_tile(&tile, &["buildings", "forest"])
            .unwrap();
        assert_eq!(sig_scores.len(), 2);
        assert!(sig_scores.iter().all(|s| (0.0..=1.0).contains(&s.score)));

        // SigLIP pads to max_seq_len so adding a longer sibling label must not alter scores.
        let sig_scores_extra = siglip
            .classify_tile(&tile, &["buildings", "forest water buildings"])
            .unwrap();
        let b1 = sig_scores
            .iter()
            .find(|s| s.label == "buildings")
            .unwrap()
            .score;
        let b2 = sig_scores_extra
            .iter()
            .find(|s| s.label == "buildings")
            .unwrap()
            .score;
        assert!((b1 - b2).abs() < 1e-5, "SigLIP score shifted: {b1} vs {b2}");

        // rank_tiles batched override should match single-tile classify_tile logits.
        let tile2 = ImageTile::new(
            32,
            32,
            vec![40u8; 32 * 32 * 3],
            GeoTransform::north_up(0.0, 32.0, 1.0, 1.0),
        )
        .unwrap();
        let tiles = [&tile, &tile2];
        let ranked_clip = clip.rank_tiles(&tiles, "buildings").unwrap();
        assert_eq!(ranked_clip.len(), 2);
        for &(idx, score) in &ranked_clip {
            let single = clip.classify_tile(tiles[idx], &["buildings"]).unwrap()[0].logit;
            assert!(
                (score - single).abs() < 1e-4,
                "CLIP rank_tiles mismatch for tile {idx}: {score} vs {single}"
            );
        }
        assert!(ranked_clip[0].1 >= ranked_clip[1].1);

        let ranked_sig = siglip.rank_tiles(&tiles, "buildings").unwrap();
        assert_eq!(ranked_sig.len(), 2);
        for &(idx, score) in &ranked_sig {
            let single = siglip.classify_tile(tiles[idx], &["buildings"]).unwrap()[0].logit;
            assert!(
                (score - single).abs() < 1e-4,
                "SigLIP rank_tiles mismatch for tile {idx}: {score} vs {single}"
            );
        }
        assert!(ranked_sig[0].1 >= ranked_sig[1].1);
    }

    #[test]
    fn tokenize_padded_preserves_terminal_eos_for_siglip_long_prompts() {
        let tok = test_tokenizer();
        // 5 tokens ending with "water" (id = 4); truncating to max_seq_len = 4 with
        // preserve_terminal_token = true must retain the terminal token in slot 3.
        let ids = tokenize_padded(
            &tok,
            &["buildings forest buildings buildings water"],
            1,
            4,
            true,
            true,
            &Device::Cpu,
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<u32>()
        .unwrap();
        assert_eq!(ids, vec![2, 3, 2, 4]);
    }
}
