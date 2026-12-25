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
const CANDLE_DINOV2_REVISION: &str = "550d8ab8dc45ae1e23815176ea881ee3dfd47627";
const DINOV2_SMALL_SHA256: &str =
    "955569066831c824335ca9d6779b2225d3c06133e3a3e59ba176855135adc721";
const SEGFORMER_B0_ADE_REVISION: &str = "489d5cd81a0b59fab9b7ea758d3548ebe99677da";
const SEGFORMER_B0_ADE_SHA256: &str =
    "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9";
const SEGFORMER_B0_ADE_CONFIG_SHA256: &str =
    "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f";
const CLIP_VIT_B_32_WEIGHTS_REVISION: &str = "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f";
const CLIP_VIT_B_32_WEIGHTS_SHA256: &str =
    "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d";
const CLIP_VIT_B_32_TOKENIZER_REVISION: &str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268";
const CLIP_VIT_B_32_TOKENIZER_SHA256: &str =
    "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842";
const SIGLIP_BASE_224_REVISION: &str = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed";
const SIGLIP_BASE_224_WEIGHTS_SHA256: &str =
    "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8";
const SIGLIP_BASE_224_TOKENIZER_SHA256: &str =
    "c6e405cb7c670d56636a9402c81023a55bc6c3c53d89cf02b92f5c5005bfe920";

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
    download_verified(
        (owner, repo, filename),
        spec.hf_revision,
        spec.sha256,
        spec.slug,
    )
}

/// Downloads a specific safetensors file from Hugging Face Hub into the local cache.
///
/// # Errors
///
/// Returns [`CandleError::Hub`] when the Hub client or download fails.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub fn download_hf_file(owner: &str, repo: &str, filename: &str) -> Result<PathBuf> {
    download_hf_file_at(owner, repo, filename, None, false)
}

#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn download_hf_file_at(
    owner: &str,
    repo: &str,
    filename: &str,
    revision: Option<&str>,
    force: bool,
) -> Result<PathBuf> {
    let client = hf_hub::HFClientSync::new()?;
    let path = client
        .model(owner, repo)
        .download_file()
        .filename(filename)
        .maybe_revision(revision)
        .force_download(force)
        .send()?;
    Ok(path)
}

/// Downloads `(owner, repo, filename)` at `revision` and checks it against `sha256` when pinned.
///
/// hf-hub returns a cached snapshot of a pinned commit without checking its contents, so a
/// corrupted cache entry is fetched again once before the mismatch is reported.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn download_verified(
    (owner, repo, filename): (&str, &str, &str),
    revision: Option<&str>,
    sha256: Option<&str>,
    label: &str,
) -> Result<PathBuf> {
    let path = download_hf_file_at(owner, repo, filename, revision, false)?;
    let Some(expected) = sha256 else {
        return Ok(path);
    };
    match verify_sha256(&path, expected, label) {
        Err(mismatch @ CandleError::ChecksumMismatch { .. }) => {
            // If the refetch itself fails (for example offline), report the mismatch behind it.
            let Ok(path) = download_hf_file_at(owner, repo, filename, revision, true) else {
                return Err(mismatch);
            };
            verify_sha256(&path, expected, label)?;
            Ok(path)
        }
        other => other.map(|()| path),
    }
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

/// Unified static metadata describing any model preset across all supported Candle families
/// (SAM, DINOv2, SegFormer, CLIP, and SigLIP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetSpec {
    /// Model family (`"sam"`, `"dinov2"`, `"segformer"`, `"clip"`, `"siglip"`).
    pub family: &'static str,
    /// Canonical CLI/API slug (for example `"mobile-sam"`, `"dinov2-small"`, `"clip-vit-b-32"`).
    pub slug: &'static str,
    /// Short human-readable description.
    pub description: &'static str,
    /// Approximate weights size in megabytes.
    pub approx_size_mb: u32,
    /// Default Hugging Face `(owner, repo)` if pre-converted safetensors weights exist.
    pub hf_repo: Option<(&'static str, &'static str)>,
    /// Optional pinned Hugging Face git commit revision.
    pub hf_revision: Option<&'static str>,
    /// Default weights filename within `hf_repo`.
    pub hf_filename: Option<&'static str>,
    /// Optional expected SHA-256 hex digest of the primary weights file.
    pub sha256: Option<&'static str>,
    /// Optional companion Hugging Face `(owner, repo, filename)` (for example `config.json` or `tokenizer.json`).
    pub hf_companion: Option<(&'static str, &'static str, &'static str)>,
    /// Optional pinned Hugging Face git commit revision for `hf_companion`.
    pub hf_companion_revision: Option<&'static str>,
    /// Optional expected SHA-256 hex digest of `hf_companion`.
    pub hf_companion_sha256: Option<&'static str>,
}

const fn sam_preset(model: SamModel) -> PresetSpec {
    let s = model.spec();
    PresetSpec {
        family: "sam",
        slug: s.slug,
        description: s.description,
        approx_size_mb: s.approx_size_mb,
        hf_repo: s.hf_repo,
        hf_revision: s.hf_revision,
        hf_filename: s.hf_filename,
        sha256: s.sha256,
        hf_companion: None,
        hf_companion_revision: None,
        hf_companion_sha256: None,
    }
}

const ALL_PRESETS: &[PresetSpec] = &[
    sam_preset(SamModel::MobileSam),
    sam_preset(SamModel::SamVitB),
    sam_preset(SamModel::SamVitL),
    sam_preset(SamModel::SamVitH),
    PresetSpec {
        family: "dinov2",
        slug: "dinov2-small",
        description: "DINOv2 ViT-S/14 dense embeddings & change detection",
        approx_size_mb: 88,
        hf_repo: Some(("lmz", "candle-dino-v2")),
        hf_revision: Some(CANDLE_DINOV2_REVISION),
        hf_filename: Some("dinov2_vits14.safetensors"),
        sha256: Some(DINOV2_SMALL_SHA256),
        hf_companion: None,
        hf_companion_revision: None,
        hf_companion_sha256: None,
    },
    PresetSpec {
        family: "dinov2",
        slug: "dinov2-base",
        description: "DINOv2 ViT-B/14 (supply local safetensors via --weights)",
        approx_size_mb: 346,
        hf_repo: None,
        hf_revision: None,
        hf_filename: None,
        sha256: None,
        hf_companion: None,
        hf_companion_revision: None,
        hf_companion_sha256: None,
    },
    PresetSpec {
        family: "dinov2",
        slug: "dinov2-large",
        description: "DINOv2 ViT-L/14 (supply local safetensors via --weights)",
        approx_size_mb: 1216,
        hf_repo: None,
        hf_revision: None,
        hf_filename: None,
        sha256: None,
        hf_companion: None,
        hf_companion_revision: None,
        hf_companion_sha256: None,
    },
    PresetSpec {
        family: "segformer",
        slug: "segformer-b0-ade",
        description: "SegFormer-B0 fine-tuned on ADE20K (150 semantic classes)",
        approx_size_mb: 15,
        hf_repo: Some(("nvidia", "segformer-b0-finetuned-ade-512-512")),
        hf_revision: Some(SEGFORMER_B0_ADE_REVISION),
        hf_filename: Some("model.safetensors"),
        sha256: Some(SEGFORMER_B0_ADE_SHA256),
        hf_companion: Some((
            "nvidia",
            "segformer-b0-finetuned-ade-512-512",
            "config.json",
        )),
        hf_companion_revision: Some(SEGFORMER_B0_ADE_REVISION),
        hf_companion_sha256: Some(SEGFORMER_B0_ADE_CONFIG_SHA256),
    },
    PresetSpec {
        family: "clip",
        slug: "clip-vit-b-32",
        description: "CLIP ViT-B/32 zero-shot image-text classification",
        approx_size_mb: 605,
        hf_repo: Some(("sentence-transformers", "clip-ViT-B-32")),
        hf_revision: Some(CLIP_VIT_B_32_WEIGHTS_REVISION),
        hf_filename: Some("0_CLIPModel/model.safetensors"),
        sha256: Some(CLIP_VIT_B_32_WEIGHTS_SHA256),
        hf_companion: Some(("openai", "clip-vit-base-patch32", "tokenizer.json")),
        hf_companion_revision: Some(CLIP_VIT_B_32_TOKENIZER_REVISION),
        hf_companion_sha256: Some(CLIP_VIT_B_32_TOKENIZER_SHA256),
    },
    PresetSpec {
        family: "siglip",
        slug: "siglip-base-224",
        description: "SigLIP Base Patch16-224 zero-shot image-text classification",
        approx_size_mb: 813,
        hf_repo: Some(("google", "siglip-base-patch16-224")),
        hf_revision: Some(SIGLIP_BASE_224_REVISION),
        hf_filename: Some("model.safetensors"),
        sha256: Some(SIGLIP_BASE_224_WEIGHTS_SHA256),
        hf_companion: Some(("google", "siglip-base-patch16-224", "tokenizer.json")),
        hf_companion_revision: Some(SIGLIP_BASE_224_REVISION),
        hf_companion_sha256: Some(SIGLIP_BASE_224_TOKENIZER_SHA256),
    },
];

/// Returns the catalog of all named model presets across SAM, DINOv2, SegFormer, CLIP, and SigLIP.
#[must_use]
pub const fn all_presets() -> &'static [PresetSpec] {
    ALL_PRESETS
}

/// Looks up a named model preset by slug (case-insensitive, delegating to each family's parser).
#[must_use]
pub fn find_preset(slug: &str) -> Option<&'static PresetSpec> {
    let trimmed = slug.trim();
    if let Ok(sam) = trimmed.parse::<SamModel>() {
        return ALL_PRESETS.iter().find(|p| p.slug == sam.slug());
    }
    if let Ok(dino) = trimmed.parse::<crate::DinoV2Model>() {
        return ALL_PRESETS.iter().find(|p| p.slug == dino.slug());
    }
    #[cfg(feature = "vision-text")]
    if let Ok(zs) = trimmed.parse::<crate::ZeroShotModel>() {
        return ALL_PRESETS.iter().find(|p| p.slug == zs.slug());
    }
    let normalized = trimmed.to_ascii_lowercase();
    let canonical = match normalized.as_str() {
        "segformer" | "segformer-b0" => "segformer-b0-ade",
        #[cfg(not(feature = "vision-text"))]
        "clip" | "clip-vit-base-patch32" => "clip-vit-b-32",
        #[cfg(not(feature = "vision-text"))]
        "siglip" | "siglip-base-patch16-224" => "siglip-base-224",
        other => other,
    };
    ALL_PRESETS.iter().find(|p| p.slug == canonical)
}

#[cfg(all(feature = "hub", not(target_family = "wasm")))]
fn cached_hf_file_path(
    owner: &str,
    repo: &str,
    revision: Option<&str>,
    filename: &str,
) -> Option<PathBuf> {
    let hub_cache = hf_hub_cache_dir()?;
    let repo_dir = hub_cache.join(format!("models--{owner}--{repo}"));
    if let Some(rev) = revision {
        let candidate = repo_dir.join("snapshots").join(rev).join(filename);
        return candidate.is_file().then_some(candidate);
    }
    // Check refs/main first, then fall back to any cached snapshot containing `filename`.
    if let Ok(rev) = std::fs::read_to_string(repo_dir.join("refs").join("main")) {
        let rev = rev.trim();
        if !rev.is_empty() {
            let candidate = repo_dir.join("snapshots").join(rev).join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let snapshots_dir = repo_dir.join("snapshots");
    let entries = std::fs::read_dir(snapshots_dir).ok()?;
    for entry in entries.flatten() {
        let candidate = entry.path().join(filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Returns the local cached weights path for any preset slug across all supported model families,
/// without making network requests.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
#[must_use]
pub fn cached_preset_path(slug: &str) -> Option<PathBuf> {
    let spec = find_preset(slug)?;
    let (Some((owner, repo)), Some(filename)) = (spec.hf_repo, spec.hf_filename) else {
        return None;
    };
    cached_hf_file_path(owner, repo, spec.hf_revision, filename)
}

/// Downloads (or returns the cached path of) the weights and any companion config/tokenizer
/// for any preset slug across SAM, DINOv2, SegFormer, CLIP, and SigLIP, verifying SHA-256
/// checksums when pinned.
///
/// # Errors
///
/// Returns [`CandleError::InvalidPrompt`] for an unknown slug, [`CandleError::NoHubWeights`]
/// when a preset requires local `--weights`, [`CandleError::Hub`] on download errors, or
/// [`CandleError::ChecksumMismatch`] when a pinned SHA-256 verification fails.
#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub fn download_preset(slug: &str) -> Result<PathBuf> {
    let (weights_path, _companion) = download_preset_files(slug)?;
    Ok(weights_path)
}

#[cfg(all(feature = "hub", not(target_family = "wasm")))]
pub(crate) fn download_preset_files(slug: &str) -> Result<(PathBuf, Option<PathBuf>)> {
    let spec = find_preset(slug).ok_or_else(|| {
        let valid: Vec<&str> = ALL_PRESETS.iter().map(|p| p.slug).collect();
        CandleError::InvalidPrompt(format!(
            "unknown model preset '{slug}' (available: {})",
            valid.join(", ")
        ))
    })?;
    let (Some((owner, repo)), Some(filename)) = (spec.hf_repo, spec.hf_filename) else {
        return Err(CandleError::NoHubWeights {
            model: spec.slug.to_string(),
        });
    };
    let path = download_verified(
        (owner, repo, filename),
        spec.hf_revision,
        spec.sha256,
        spec.slug,
    )?;
    let companion_path = spec
        .hf_companion
        .map(|source| {
            download_verified(
                source,
                spec.hf_companion_revision,
                spec.hf_companion_sha256,
                &format!("{} ({})", spec.slug, source.2),
            )
        })
        .transpose()?;
    Ok((path, companion_path))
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

    #[test]
    fn preset_catalog_covers_all_families_and_aliases() {
        let families: std::collections::HashSet<&str> =
            all_presets().iter().map(|p| p.family).collect();
        for expected in ["sam", "dinov2", "segformer", "clip", "siglip"] {
            assert!(families.contains(expected), "missing family {expected}");
        }
        assert_eq!(find_preset("tiny").unwrap().slug, "mobile-sam");
        assert_eq!(find_preset("dinov2-small").unwrap().family, "dinov2");
        assert_eq!(find_preset("segformer-b0-ade").unwrap().family, "segformer");
        assert_eq!(find_preset("clip").unwrap().slug, "clip-vit-b-32");
        assert_eq!(find_preset("siglip").unwrap().slug, "siglip-base-224");
        assert!(find_preset("nonexistent").is_none());
    }

    #[test]
    fn all_hub_presets_pin_revisions_and_sha256() {
        let is_hex = |s: &str, len: usize| {
            s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        };
        for preset in all_presets() {
            if preset.hf_repo.is_some() {
                assert!(
                    preset.hf_revision.is_some_and(|r| is_hex(r, 40)),
                    "preset {} must pin a 40-char HF commit revision",
                    preset.slug
                );
                assert!(
                    preset.sha256.is_some_and(|h| is_hex(h, 64)),
                    "preset {} must pin a 64-char hex SHA-256 digest",
                    preset.slug
                );
            }
            if preset.hf_companion.is_some() {
                assert!(
                    preset.hf_companion_revision.is_some_and(|r| is_hex(r, 40)),
                    "preset {} companion must pin a 40-char HF commit revision",
                    preset.slug
                );
                assert!(
                    preset.hf_companion_sha256.is_some_and(|h| is_hex(h, 64)),
                    "preset {} companion must pin a 64-char hex SHA-256 digest",
                    preset.slug
                );
            }
        }
    }

    #[test]
    fn model_hub_sources_match_pinned_presets() {
        let weights = |slug: &str| {
            let p = find_preset(slug).unwrap();
            let (owner, repo) = p.hf_repo?;
            Some((owner, repo, p.hf_filename?))
        };
        for model in [
            crate::DinoV2Model::Small,
            crate::DinoV2Model::Base,
            crate::DinoV2Model::Large,
        ] {
            assert_eq!(model.hf_source(), weights(model.slug()), "{model}");
        }
        #[cfg(feature = "vision-text")]
        for model in [
            crate::ZeroShotModel::ClipVitBasePatch32,
            crate::ZeroShotModel::SigLipBasePatch16_224,
        ] {
            assert_eq!(
                Some(model.hf_weights_source()),
                weights(model.slug()),
                "{model}"
            );
            assert_eq!(
                Some(model.hf_tokenizer_source()),
                find_preset(model.slug()).unwrap().hf_companion,
                "{model}"
            );
        }
    }
}
