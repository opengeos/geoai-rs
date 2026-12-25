use std::fmt;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;
use std::str::FromStr;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::dinov2::DinoVisionTransformer;
use geoai_core::{ImageEmbedder, ImageTile, PatchGrid, TileEmbedding};

use crate::{CandleError, DevicePreference, Result, resolve_device};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const DINO_PATCH_SIZE: usize = 14;
const DEFAULT_INPUT_SIZE: usize = 518;

/// Supported DINOv2 ViT backbone variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DinoV2Model {
    /// DINOv2 ViT-Small/14 (384-d embeddings, 12 blocks, 6 heads).
    #[default]
    Small,
    /// DINOv2 ViT-Base/14 (768-d embeddings, 12 blocks, 12 heads).
    Base,
    /// DINOv2 ViT-Large/14 (1024-d embeddings, 24 blocks, 16 heads).
    Large,
}

impl DinoV2Model {
    /// Canonical CLI/API slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Small => "dinov2-small",
            Self::Base => "dinov2-base",
            Self::Large => "dinov2-large",
        }
    }

    /// Backbone hyperparameters `(depth, embed_dim, num_heads)`.
    #[must_use]
    pub const fn arch(self) -> (usize, usize, usize) {
        match self {
            Self::Small => (12, 384, 6),
            Self::Base => (12, 768, 12),
            Self::Large => (24, 1024, 16),
        }
    }

    /// Default Hugging Face `(owner, repo, filename)` for pre-converted safetensors weights.
    #[must_use]
    pub const fn hf_source(self) -> Option<(&'static str, &'static str, &'static str)> {
        match self {
            Self::Small => Some(("lmz", "candle-dino-v2", "dinov2_vits14.safetensors")),
            Self::Base | Self::Large => None,
        }
    }
}

impl fmt::Display for DinoV2Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

impl FromStr for DinoV2Model {
    type Err = CandleError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dinov2-small" | "dinov2-vits14" | "vits14" | "small" => Ok(Self::Small),
            "dinov2-base" | "dinov2-vitb14" | "vitb14" | "base" => Ok(Self::Base),
            "dinov2-large" | "dinov2-vitl14" | "vitl14" | "large" => Ok(Self::Large),
            _ => Err(CandleError::InvalidConfig(format!(
                "unknown DINOv2 model `{s}` (expected dinov2-small, dinov2-base, or dinov2-large)"
            ))),
        }
    }
}

/// Pure-Rust Candle DINOv2 feature extractor implementing [`ImageEmbedder`].
///
/// Extracts both an L2-normalized global tile descriptor and a dense spatial grid of
/// per-patch embeddings (`PatchGrid`) suitable for similarity search and embedding-based
/// change detection between co-registered imagery.
pub struct CandleDinoV2 {
    model: DinoVisionTransformer,
    variant: DinoV2Model,
    device: Device,
    input_size: usize,
}

impl CandleDinoV2 {
    /// Loads DINOv2 weights from Hugging Face Hub (`lmz/candle-dino-v2` for `dinov2-small`)
    /// at its pinned revision with SHA-256 verification.
    #[cfg(all(feature = "hub", not(target_family = "wasm")))]
    pub fn from_hub(variant: DinoV2Model, device: DevicePreference) -> Result<Self> {
        if variant.hf_source().is_none() {
            return Err(CandleError::NoHubWeights {
                model: variant.slug().to_string(),
            });
        }
        let path = crate::download_preset(variant.slug())?;
        Self::from_safetensors_file(variant, &path, device)
    }

    /// Loads DINOv2 weights from a local `.safetensors` file.
    #[cfg(not(target_family = "wasm"))]
    pub fn from_safetensors_file(
        variant: DinoV2Model,
        path: &Path,
        device: DevicePreference,
    ) -> Result<Self> {
        let dev = resolve_device(device)?;
        // SAFETY: The safetensors file is read-only for the duration of weight loading.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &dev)? };
        Self::from_var_builder(variant, vb, dev)
    }

    /// Loads DINOv2 weights from an in-memory `.safetensors` buffer (works on WASM).
    pub fn from_safetensors_bytes(
        variant: DinoV2Model,
        bytes: &[u8],
        device: DevicePreference,
    ) -> Result<Self> {
        let dev = resolve_device(device)?;
        let vb = VarBuilder::from_slice_safetensors(bytes, DType::F32, &dev)?;
        Self::from_var_builder(variant, vb, dev)
    }

    /// Builds [`CandleDinoV2`] from an arbitrary Candle [`VarBuilder`] (useful in tests).
    pub fn from_var_builder(variant: DinoV2Model, vb: VarBuilder, device: Device) -> Result<Self> {
        let (depth, embed_dim, num_heads) = variant.arch();
        let model = DinoVisionTransformer::new(vb, depth, embed_dim, num_heads)?;
        Ok(Self {
            model,
            variant,
            device,
            input_size: DEFAULT_INPUT_SIZE,
        })
    }

    /// Overrides the square input resolution (rounded up to a multiple of patch size `14`).
    #[must_use]
    pub fn with_input_size(mut self, input_size: usize) -> Self {
        let clamped = input_size.max(DINO_PATCH_SIZE);
        let rounded = clamped.div_ceil(DINO_PATCH_SIZE) * DINO_PATCH_SIZE;
        self.input_size = rounded;
        self
    }

    /// Returns the active compute device.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Returns the configured [`DinoV2Model`] variant.
    #[must_use]
    pub fn variant(&self) -> DinoV2Model {
        self.variant
    }

    fn preprocess_tile(&self, tile: &ImageTile) -> Result<Tensor> {
        preprocess_rgb_imagenet(
            tile,
            self.input_size,
            self.input_size,
            IMAGENET_MEAN,
            IMAGENET_STD,
            &self.device,
        )
    }
}

impl ImageEmbedder for CandleDinoV2 {
    fn embed_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<TileEmbedding> {
        let (depth, embed_dim, _) = self.variant.arch();
        let last_block = depth - 1;
        let input = self.preprocess_tile(tile).map_err(CandleError::into_core)?;

        // Shape returned by get_intermediate_layers(..., reshape=true, return_class_token=false, norm=true):
        // [num_layers=1, batch=1, embed_dim, grid_h, grid_w]
        let feats = self
            .model
            .get_intermediate_layers(&input, &[last_block], true, false, true)
            .map_err(|e| CandleError::Candle(e).into_core())?;
        let grid_c_h_w = feats
            .i((0, 0))
            .map_err(|e| CandleError::Candle(e).into_core())?;
        let (_, grid_h, grid_w) = grid_c_h_w
            .dims3()
            .map_err(|e| CandleError::Candle(e).into_core())?;

        // Transpose to [grid_h, grid_w, embed_dim] and L2-normalize each patch vector.
        let grid_h_w_c = grid_c_h_w
            .permute((1, 2, 0))
            .and_then(|t| t.contiguous())
            .map_err(|e| CandleError::Candle(e).into_core())?;
        let raw_patches = grid_h_w_c
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| CandleError::Candle(e).into_core())?;

        let mut norm_patches = vec![0.0f32; raw_patches.len()];
        let mut global = vec![0.0f32; embed_dim];
        let num_patches = grid_h * grid_w;
        for p in 0..num_patches {
            let start = p * embed_dim;
            let src = &raw_patches[start..start + embed_dim];
            let dst = &mut norm_patches[start..start + embed_dim];
            l2_normalize_into(src, dst);
            for (g, &v) in global.iter_mut().zip(dst.iter()) {
                *g += v;
            }
        }
        l2_normalize_in_place(&mut global);

        let patch_grid = PatchGrid::new(grid_h, grid_w, embed_dim, norm_patches)?;
        Ok(TileEmbedding {
            vector: global,
            patch_grid: Some(patch_grid),
        })
    }
}

pub(crate) fn preprocess_rgb_imagenet(
    tile: &ImageTile,
    target_h: usize,
    target_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
    device: &Device,
) -> Result<Tensor> {
    let h = tile.height();
    let w = tile.width();
    if h == 0 || w == 0 || target_h == 0 || target_w == 0 {
        return Err(CandleError::InvalidPrompt(
            "image tile and target dimensions must be non-zero".into(),
        ));
    }
    let rgb = tile.rgb();
    let mut chw = vec![0.0f32; 3 * h * w];
    let hw = h * w;
    for idx in 0..hw {
        let base = idx * 3;
        chw[idx] = (f32::from(rgb[base]) / 255.0 - mean[0]) / std[0];
        chw[hw + idx] = (f32::from(rgb[base + 1]) / 255.0 - mean[1]) / std[1];
        chw[2 * hw + idx] = (f32::from(rgb[base + 2]) / 255.0 - mean[2]) / std[2];
    }
    let t = Tensor::from_vec(chw, (1, 3, h, w), device)?;
    if h == target_h && w == target_w {
        Ok(t)
    } else {
        Ok(t.contiguous()?
            .upsample_bilinear2d(target_h, target_w, false)?)
    }
}

pub(crate) fn l2_normalize_into(src: &[f32], dst: &mut [f32]) {
    let norm = src
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if norm <= f64::EPSILON {
        dst.fill(0.0);
    } else {
        let inv = (1.0 / norm) as f32;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv;
        }
    }
}

pub(crate) fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm = vec
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if norm > f64::EPSILON {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::GeoTransform;

    #[test]
    fn dinov2_model_slug_round_trip() {
        for v in [DinoV2Model::Small, DinoV2Model::Base, DinoV2Model::Large] {
            assert_eq!(v.slug().parse::<DinoV2Model>().unwrap(), v);
        }
        assert!("invalid".parse::<DinoV2Model>().is_err());
    }

    #[test]
    fn dinov2_forward_produces_global_and_patch_grid_embeddings() {
        let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
        let mut embedder = CandleDinoV2::from_var_builder(DinoV2Model::Small, vb, Device::Cpu)
            .unwrap()
            .with_input_size(28);
        let tile = ImageTile::new(
            28,
            28,
            vec![128u8; 28 * 28 * 3],
            GeoTransform::north_up(0.0, 28.0, 1.0, 1.0),
        )
        .unwrap();
        let emb = embedder.embed_tile(&tile).unwrap();
        assert_eq!(emb.vector.len(), 384);
        let grid = emb.patch_grid.as_ref().unwrap();
        assert_eq!((grid.rows, grid.cols, grid.dim), (2, 2, 384));
        let (rows, cols, changes) = emb.patch_change_map(&emb).unwrap();
        assert_eq!((rows, cols), (2, 2));
        assert_eq!(changes.len(), 4);
    }

    #[test]
    fn preprocess_rgb_imagenet_rejects_zero_size_tile() {
        let tile =
            ImageTile::new(0, 0, vec![], GeoTransform::north_up(0.0, 0.0, 1.0, 1.0)).unwrap();
        let err = preprocess_rgb_imagenet(&tile, 28, 28, IMAGENET_MEAN, IMAGENET_STD, &Device::Cpu);
        assert!(err.is_err());
    }
}
