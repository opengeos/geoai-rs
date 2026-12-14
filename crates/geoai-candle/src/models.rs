use std::fmt;
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
use std::path::PathBuf;
use std::str::FromStr;

use crate::{CandleError, Result};

/// Supported Segment Anything architecture variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamModel {
    /// MobileSAM with TinyViT-5M backbone (~40 MB). Default for CPU and WASM.
    #[default]
    MobileSam,
    /// Original SAM ViT-Base (~375 MB).
    SamVitB,
    /// Original SAM ViT-Large (~1.25 GB, requires local safetensors weights).
    SamVitL,
    /// Original SAM ViT-Huge (~2.56 GB, requires local safetensors weights).
    SamVitH,
}

/// Static metadata describing a [`SamModel`] preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    /// Variant identifier.
    pub model: SamModel,
    /// CLI/API slug (for example `"mobile-sam"`).
    pub slug: &'static str,
    /// Short human-readable description.
    pub description: &'static str,
    /// Approximate weights size in megabytes.
    pub approx_size_mb: u32,
    /// Default Hugging Face `(owner, repo)` if pre-converted safetensors weights exist.
    pub hf_repo: Option<(&'static str, &'static str)>,
    /// Default filename within `hf_repo`.
    pub hf_filename: Option<&'static str>,
}

const ALL_MODELS: [SamModel; 4] = [
    SamModel::MobileSam,
    SamModel::SamVitB,
    SamModel::SamVitL,
    SamModel::SamVitH,
];

impl SamModel {
    /// Returns all supported SAM architecture variants.
    pub const fn all() -> &'static [Self] {
        &ALL_MODELS
    }

    /// Returns metadata for this variant.
    pub const fn spec(self) -> ModelSpec {
        match self {
            Self::MobileSam => ModelSpec {
                model: Self::MobileSam,
                slug: "mobile-sam",
                description: "MobileSAM (TinyViT-5M encoder, fast on CPU and WASM)",
                approx_size_mb: 40,
                hf_repo: Some(("lmz", "candle-sam")),
                hf_filename: Some("mobile_sam-tiny-vitt.safetensors"),
            },
            Self::SamVitB => ModelSpec {
                model: Self::SamVitB,
                slug: "sam-vit-b",
                description: "SAM ViT-Base (higher accuracy, recommended with GPU)",
                approx_size_mb: 375,
                hf_repo: Some(("lmz", "candle-sam")),
                hf_filename: Some("sam_vit_b_01ec64.safetensors"),
            },
            Self::SamVitL => ModelSpec {
                model: Self::SamVitL,
                slug: "sam-vit-l",
                description: "SAM ViT-Large (supply local Meta-format safetensors via --weights)",
                approx_size_mb: 1249,
                hf_repo: None,
                hf_filename: None,
            },
            Self::SamVitH => ModelSpec {
                model: Self::SamVitH,
                slug: "sam-vit-h",
                description: "SAM ViT-Huge (supply local Meta-format safetensors via --weights)",
                approx_size_mb: 2564,
                hf_repo: None,
                hf_filename: None,
            },
        }
    }

    /// Canonical CLI/API slug for this variant.
    pub const fn slug(self) -> &'static str {
        self.spec().slug
    }

    /// Encoder hyperparameters `(embed_dim, depth, num_heads, global_attn_indexes)` for ViT variants.
    pub(crate) const fn vit_config(self) -> Option<(usize, usize, usize, &'static [usize])> {
        match self {
            Self::MobileSam => None,
            Self::SamVitB => Some((768, 12, 12, &[2, 5, 8, 11])),
            Self::SamVitL => Some((1024, 24, 16, &[5, 11, 17, 23])),
            Self::SamVitH => Some((1280, 32, 16, &[7, 15, 23, 31])),
        }
    }
}

impl fmt::Display for SamModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

impl FromStr for SamModel {
    type Err = CandleError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mobile-sam" | "mobilesam" | "tiny" => Ok(Self::MobileSam),
            "sam-vit-b" | "vit-b" | "vit_b" | "base" => Ok(Self::SamVitB),
            "sam-vit-l" | "vit-l" | "vit_l" | "large" => Ok(Self::SamVitL),
            "sam-vit-h" | "vit-h" | "vit_h" | "huge" => Ok(Self::SamVitH),
            _ => Err(CandleError::InvalidPrompt(format!(
                "unknown SAM model '{s}' (expected mobile-sam, sam-vit-b, sam-vit-l, or sam-vit-h)"
            ))),
        }
    }
}

/// Downloads (or returns the cached path of) the safetensors weights for `model`
/// from Hugging Face Hub.
///
/// # Errors
///
/// Returns [`CandleError::NoHubWeights`] if `model` has no hosted default safetensors
/// file, or [`CandleError::Hub`] when the Hub request fails.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub fn download_model(model: SamModel) -> Result<PathBuf> {
    let spec = model.spec();
    let (Some((owner, repo)), Some(filename)) = (spec.hf_repo, spec.hf_filename) else {
        return Err(CandleError::NoHubWeights {
            model: spec.slug.to_string(),
        });
    };
    download_hf_file(owner, repo, filename)
}

/// Downloads a specific safetensors file from Hugging Face Hub into the local cache.
///
/// # Errors
///
/// Returns [`CandleError::Hub`] when the Hub client or download fails.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub fn download_hf_file(owner: &str, repo: &str, filename: &str) -> Result<PathBuf> {
    let client = hf_hub::HFClientSync::new()?;
    let path = client
        .model(owner, repo)
        .download_file()
        .filename(filename)
        .send()?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_slug_round_trip() {
        for &model in SamModel::all() {
            assert_eq!(model.slug().parse::<SamModel>().unwrap(), model);
            assert_eq!(model.to_string(), model.slug());
        }
        assert_eq!("tiny".parse::<SamModel>().unwrap(), SamModel::MobileSam);
        assert!("unknown".parse::<SamModel>().is_err());
    }
}
