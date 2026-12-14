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
    /// Pinned Hugging Face git commit revision for reproducible downloads.
    pub hf_revision: Option<&'static str>,
    /// Default filename within `hf_repo`.
    pub hf_filename: Option<&'static str>,
    /// Expected lowercase hex SHA-256 digest of the downloaded safetensors file.
    pub sha256: Option<&'static str>,
}

const ALL_MODELS: [SamModel; 4] = [
    SamModel::MobileSam,
    SamModel::SamVitB,
    SamModel::SamVitL,
    SamModel::SamVitH,
];

const CANDLE_SAM_REVISION: &str = "8b4cb7c743f3b3cb8afd212a86ae15b1bbfdac97";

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
                hf_revision: Some(CANDLE_SAM_REVISION),
                hf_filename: Some("mobile_sam-tiny-vitt.safetensors"),
                sha256: Some("5ad43a841b57cc798e2837e251c15aa9f602868a1780d195459383d117784cf7"),
            },
            Self::SamVitB => ModelSpec {
                model: Self::SamVitB,
                slug: "sam-vit-b",
                description: "SAM ViT-Base (higher accuracy, recommended with GPU)",
                approx_size_mb: 375,
                hf_repo: Some(("lmz", "candle-sam")),
                hf_revision: Some(CANDLE_SAM_REVISION),
                hf_filename: Some("sam_vit_b_01ec64.safetensors"),
                sha256: Some("65d59ca840f1ea3b60d6b1efe298b125948cbd0a4ea7b9f08eba2201f70cd865"),
            },
            Self::SamVitL => ModelSpec {
                model: Self::SamVitL,
                slug: "sam-vit-l",
                description: "SAM ViT-Large (supply local Meta-format safetensors via --weights)",
                approx_size_mb: 1249,
                hf_repo: None,
                hf_revision: None,
                hf_filename: None,
                sha256: None,
            },
            Self::SamVitH => ModelSpec {
                model: Self::SamVitH,
                slug: "sam-vit-h",
                description: "SAM ViT-Huge (supply local Meta-format safetensors via --weights)",
                approx_size_mb: 2564,
                hf_repo: None,
                hf_revision: None,
                hf_filename: None,
                sha256: None,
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

/// Returns the local path to already-cached safetensors weights for `model`
/// without performing any network requests, or `None` if the weights are not
/// yet cached in the Hugging Face Hub cache directory.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
#[must_use]
pub fn cached_model_path(model: SamModel) -> Option<PathBuf> {
    let spec = model.spec();
    let (Some((owner, repo)), Some(revision), Some(filename)) =
        (spec.hf_repo, spec.hf_revision, spec.hf_filename)
    else {
        return None;
    };
    let hub_cache = hf_hub_cache_dir()?;
    let candidate = hub_cache
        .join(format!("models--{owner}--{repo}"))
        .join("snapshots")
        .join(revision)
        .join(filename);
    candidate.is_file().then_some(candidate)
}

#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn hf_hub_cache_dir() -> Option<PathBuf> {
    // Matches hf-hub 1.0.0 (`constants.rs`):
    // HF_HUB_CACHE -> HUGGINGFACE_HUB_CACHE -> $HF_HOME/hub -> $XDG_CACHE_HOME/huggingface/hub -> ~/.cache/huggingface/hub
    for var in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Ok(dir) = std::env::var(var)
            && !dir.is_empty()
        {
            return Some(PathBuf::from(dir));
        }
    }
    if let Ok(home) = std::env::var("HF_HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join("hub"));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("huggingface").join("hub"));
    }
    let home_dir = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(
        PathBuf::from(home_dir)
            .join(".cache")
            .join("huggingface")
            .join("hub"),
    )
}

/// Downloads (or returns the cached path of) the safetensors weights for `model`
/// from Hugging Face Hub at its pinned commit revision, verifying its SHA-256
/// digest before returning the path.
///
/// # Errors
///
/// Returns [`CandleError::NoHubWeights`] if `model` has no hosted default safetensors
/// file, [`CandleError::Hub`] when the Hub request fails, or
/// [`CandleError::ChecksumMismatch`] if the file digest does not match.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub fn download_model(model: SamModel) -> Result<PathBuf> {
    let spec = model.spec();
    let (Some((owner, repo)), Some(filename)) = (spec.hf_repo, spec.hf_filename) else {
        return Err(CandleError::NoHubWeights {
            model: spec.slug.to_string(),
        });
    };
    let path = download_hf_file_at(owner, repo, filename, spec.hf_revision)?;
    if let Some(expected) = spec.sha256 {
        verify_sha256(&path, expected, spec.slug)?;
    }
    Ok(path)
}

/// Downloads a specific safetensors file from Hugging Face Hub into the local cache.
///
/// # Errors
///
/// Returns [`CandleError::Hub`] when the Hub client or download fails.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub fn download_hf_file(owner: &str, repo: &str, filename: &str) -> Result<PathBuf> {
    download_hf_file_at(owner, repo, filename, None)
}

#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn download_hf_file_at(
    owner: &str,
    repo: &str,
    filename: &str,
    revision: Option<&str>,
) -> Result<PathBuf> {
    let client = hf_hub::HFClientSync::new()?;
    let path = client
        .model(owner, repo)
        .download_file()
        .filename(filename)
        .maybe_revision(revision)
        .send()?;
    Ok(path)
}

#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn verify_sha256(path: &std::path::Path, expected_hex: &str, model: &str) -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut actual = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut actual, "{byte:02x}");
    }
    if actual != expected_hex {
        return Err(CandleError::ChecksumMismatch {
            model: model.to_string(),
            expected: expected_hex.to_string(),
            actual,
        });
    }
    Ok(())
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
