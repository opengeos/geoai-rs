//! WebAssembly (`wasm-bindgen`) bindings for `geoai-rs`.
//!
//! Runs pure-Rust MobileSAM (or SAM) inference inside the browser or Node.js using
//! `geoai-candle` and decodes GeoTIFF / COG bytes in memory via `terrio::memory`.

pub mod session;
pub mod vision;

use geoai_candle::{
    CandleDinoV2, CandleSam, CandleSegFormer, DevicePreference, DinoV2Model, SamModel,
    SegFormerModel,
};
use wasm_bindgen::prelude::*;

pub use session::{AutoMaskInput, PromptsInput, Session};
pub use vision::{
    ChangeDetectOptions, DinoV2Session, SegFormerOptions, SegFormerSession, preview_cog_bytes,
};

/// Installs `console_error_panic_hook` so Rust panics appear cleanly in the browser console.
#[wasm_bindgen]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

/// Returns the crate version string.
#[wasm_bindgen]
#[must_use]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Interactive browser/Node GeoAI segmentation session powered by Candle MobileSAM.
///
/// Compute tile embeddings once via [`GeoAiSession::set_tile`] or
/// [`GeoAiSession::set_cog_bytes`], then run fast prompt decodes via
/// [`GeoAiSession::segment`] or automatic mask generation via [`GeoAiSession::auto_mask`].
#[wasm_bindgen]
pub struct GeoAiSession {
    inner: Session<CandleSam>,
}

#[wasm_bindgen]
impl GeoAiSession {
    /// Creates a new MobileSAM session from in-memory `.safetensors` bytes.
    #[wasm_bindgen(js_name = fromWeights)]
    pub fn from_weights(safetensors_bytes: &[u8]) -> Result<Self, JsValue> {
        Self::from_model_weights("mobile-sam", safetensors_bytes)
    }

    /// Creates a new session for `model_slug` (`"mobile-sam"`, `"sam-vit-b"`, etc.)
    /// from in-memory `.safetensors` bytes.
    #[wasm_bindgen(js_name = fromModelWeights)]
    pub fn from_model_weights(model_slug: &str, safetensors_bytes: &[u8]) -> Result<Self, JsValue> {
        console_error_panic_hook::set_once();
        let model: SamModel = model_slug
            .parse()
            .map_err(|e| JsValue::from_str(&format!("{e}")))?;
        let sam =
            CandleSam::from_safetensors_bytes(model, safetensors_bytes, DevicePreference::Cpu)
                .map_err(|e| JsValue::from_str(&format!("failed to load model weights: {e}")))?;
        Ok(Self {
            inner: Session::new(sam),
        })
    }

    /// Encodes an 8-bit interleaved RGB tile (`width * height * 3` bytes) and caches its embedding.
    ///
    /// `geotransform` must have 6 GDAL-order affine coefficients
    /// `[origin_x, px_w, rot_x, origin_y, rot_y, px_h]`.
    #[wasm_bindgen(js_name = setTile)]
    pub fn set_tile(
        &mut self,
        rgb_bytes: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: &[f64],
        crs: Option<String>,
    ) -> Result<(), JsValue> {
        let gt: [f64; 6] = geotransform
            .try_into()
            .map_err(|_| JsValue::from_str("geotransform must contain exactly 6 numbers"))?;
        self.inner
            .set_tile(rgb_bytes, width, height, gt, crs.as_deref())
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Decodes an in-memory GeoTIFF / COG, caches its image embedding, and returns a JSON
    /// string describing the raster's dimensions, CRS, bounds, and geotransform.
    ///
    /// Pass optional 1-based `[R, G, B]` band indices in `bands` (length 3) for multi-band rasters.
    #[wasm_bindgen(js_name = setCogBytes)]
    pub fn set_cog_bytes(
        &mut self,
        tif_bytes: Vec<u8>,
        bands: Option<Vec<usize>>,
    ) -> Result<String, JsValue> {
        let parsed_bands: Option<[usize; 3]> = match bands {
            Some(v) => Some(
                v.try_into()
                    .map_err(|_| JsValue::from_str("bands must contain exactly 3 indices"))?,
            ),
            None => None,
        };
        let info = self
            .inner
            .set_cog_bytes(tif_bytes, parsed_bands)
            .map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&info).map_err(|e| JsValue::from_str(&format!("{e}")))
    }

    /// Runs prompted segmentation on the cached tile and returns a GeoJSON FeatureCollection string.
    #[wasm_bindgen]
    pub fn segment(&mut self, prompts_json: &str) -> Result<String, JsValue> {
        let input: PromptsInput = serde_json::from_str(prompts_json)
            .map_err(|e| JsValue::from_str(&format!("invalid prompts JSON: {e}")))?;
        self.inner.segment(input).map_err(|e| JsValue::from_str(&e))
    }

    /// Decodes GeoTIFF/COG bytes, encodes the tile, and runs prompted segmentation in one call.
    #[wasm_bindgen(js_name = segmentCogBytes)]
    pub fn segment_cog_bytes(
        &mut self,
        tif_bytes: Vec<u8>,
        prompts_json: &str,
    ) -> Result<String, JsValue> {
        let input: PromptsInput = serde_json::from_str(prompts_json)
            .map_err(|e| JsValue::from_str(&format!("invalid prompts JSON: {e}")))?;
        self.inner
            .segment_cog_bytes(tif_bytes, input)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Runs automatic mask generation on the cached tile and returns a GeoJSON FeatureCollection string.
    #[wasm_bindgen(js_name = autoMask)]
    pub fn auto_mask(&mut self, config_json: &str) -> Result<String, JsValue> {
        let input: AutoMaskInput = if config_json.trim().is_empty() {
            serde_json::from_str("{}")
        } else {
            serde_json::from_str(config_json)
        }
        .map_err(|e| JsValue::from_str(&format!("invalid autoMask config JSON: {e}")))?;
        self.inner
            .auto_mask(input)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Returns `true` if a tile embedding is currently cached in this session.
    #[wasm_bindgen(js_name = hasTile)]
    #[must_use]
    pub fn has_tile(&self) -> bool {
        self.inner.has_tile()
    }

    /// Clears the cached tile embedding to release memory.
    #[wasm_bindgen(js_name = clearTile)]
    pub fn clear_tile(&mut self) {
        self.inner.clear_tile();
    }
}

/// Decodes an in-memory GeoTIFF / COG and returns a JSON preview object
/// `{ width, height, rgba_base64, info }` fitting within `max_size x max_size` pixels.
///
/// NoData pixels receive `alpha = 0`. Pass optional 1-based `[R, G, B]` band indices in `bands`.
#[wasm_bindgen(js_name = previewCogBytes)]
pub fn wasm_preview_cog_bytes(
    tif_bytes: Vec<u8>,
    max_size: usize,
    bands: Option<Vec<usize>>,
) -> Result<String, JsValue> {
    console_error_panic_hook::set_once();
    let parsed_bands: Option<[usize; 3]> = match bands {
        Some(v) => Some(
            v.try_into()
                .map_err(|_| JsValue::from_str("bands must contain exactly 3 indices"))?,
        ),
        None => None,
    };
    let preview =
        preview_cog_bytes(tif_bytes, max_size, parsed_bands).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string(&preview).map_err(|e| JsValue::from_str(&format!("{e}")))
}

/// Browser/Node semantic segmentation session powered by Candle SegFormer (`B0`-`B5`).
#[wasm_bindgen]
pub struct GeoAiSegFormerSession {
    inner: SegFormerSession<CandleSegFormer>,
}

#[wasm_bindgen]
impl GeoAiSegFormerSession {
    /// Creates a SegFormer session from in-memory `.safetensors` bytes and Hugging Face `config.json` text.
    #[wasm_bindgen(js_name = fromWeightsAndConfig)]
    pub fn from_weights_and_config(
        safetensors_bytes: &[u8],
        config_json: &str,
    ) -> Result<Self, JsValue> {
        console_error_panic_hook::set_once();
        let model = CandleSegFormer::from_config_json_and_bytes(
            config_json,
            safetensors_bytes,
            DevicePreference::Cpu,
        )
        .map_err(|e| JsValue::from_str(&format!("failed to load SegFormer model: {e}")))?;
        Ok(Self {
            inner: SegFormerSession::new(model),
        })
    }

    /// Creates a SegFormer session from a named preset (`"segformer-b0"` through `"segformer-b5"`),
    /// class count, `.safetensors` bytes, and optional JSON array of class names.
    #[wasm_bindgen(js_name = fromPresetWeights)]
    pub fn from_preset_weights(
        preset_slug: &str,
        num_classes: usize,
        safetensors_bytes: &[u8],
        class_names_json: Option<String>,
    ) -> Result<Self, JsValue> {
        console_error_panic_hook::set_once();
        let preset: SegFormerModel = preset_slug
            .parse()
            .map_err(|e| JsValue::from_str(&format!("{e}")))?;
        let class_names: Vec<String> = match class_names_json {
            Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)
                .map_err(|e| JsValue::from_str(&format!("invalid class_names JSON: {e}")))?,
            _ => Vec::new(),
        };
        let model = CandleSegFormer::from_safetensors_bytes(
            &preset.config(),
            num_classes,
            class_names,
            safetensors_bytes,
            DevicePreference::Cpu,
        )
        .map_err(|e| JsValue::from_str(&format!("failed to load SegFormer model: {e}")))?;
        Ok(Self {
            inner: SegFormerSession::new(model),
        })
    }

    /// Segments an 8-bit interleaved RGB tile and returns a JSON result containing class histogram
    /// and optional GeoJSON polygons.
    #[wasm_bindgen(js_name = segmentTile)]
    pub fn segment_tile(
        &mut self,
        rgb_bytes: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: &[f64],
        crs: Option<String>,
        options_json: Option<String>,
    ) -> Result<String, JsValue> {
        let gt: [f64; 6] = geotransform
            .try_into()
            .map_err(|_| JsValue::from_str("geotransform must contain exactly 6 numbers"))?;
        let opts: SegFormerOptions = match options_json {
            Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)
                .map_err(|e| JsValue::from_str(&format!("invalid SegFormer options JSON: {e}")))?,
            _ => SegFormerOptions::default(),
        };
        let out = self
            .inner
            .segment_tile(rgb_bytes, width, height, gt, crs.as_deref(), opts)
            .map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&out).map_err(|e| JsValue::from_str(&format!("{e}")))
    }

    /// Decodes an in-memory GeoTIFF / COG and runs SegFormer semantic segmentation.
    #[wasm_bindgen(js_name = segmentCogBytes)]
    pub fn segment_cog_bytes(
        &mut self,
        tif_bytes: Vec<u8>,
        options_json: Option<String>,
    ) -> Result<String, JsValue> {
        let opts: SegFormerOptions = match options_json {
            Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)
                .map_err(|e| JsValue::from_str(&format!("invalid SegFormer options JSON: {e}")))?,
            _ => SegFormerOptions::default(),
        };
        let out = self
            .inner
            .segment_cog_bytes(tif_bytes, opts)
            .map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&out).map_err(|e| JsValue::from_str(&format!("{e}")))
    }
}

/// Browser/Node DINOv2 embedding and change-detection session powered by Candle DINOv2.
#[wasm_bindgen]
pub struct GeoAiDinoV2Session {
    inner: DinoV2Session<CandleDinoV2>,
}

#[wasm_bindgen]
impl GeoAiDinoV2Session {
    /// Creates a DINOv2 session for `model_slug` (`"dinov2-small"`, `"dinov2-base"`, `"dinov2-large"`)
    /// from in-memory `.safetensors` bytes.
    #[wasm_bindgen(js_name = fromModelWeights)]
    pub fn from_model_weights(model_slug: &str, safetensors_bytes: &[u8]) -> Result<Self, JsValue> {
        console_error_panic_hook::set_once();
        let variant: DinoV2Model = model_slug
            .parse()
            .map_err(|e| JsValue::from_str(&format!("{e}")))?;
        let model =
            CandleDinoV2::from_safetensors_bytes(variant, safetensors_bytes, DevicePreference::Cpu)
                .map_err(|e| JsValue::from_str(&format!("failed to load DINOv2 weights: {e}")))?;
        Ok(Self {
            inner: DinoV2Session::new(model),
        })
    }

    /// Computes global and dense patch embeddings for an 8-bit interleaved RGB tile.
    #[wasm_bindgen(js_name = embedTile)]
    pub fn embed_tile(
        &mut self,
        rgb_bytes: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: &[f64],
    ) -> Result<String, JsValue> {
        let gt: [f64; 6] = geotransform
            .try_into()
            .map_err(|_| JsValue::from_str("geotransform must contain exactly 6 numbers"))?;
        let out = self
            .inner
            .embed_tile(rgb_bytes, width, height, gt)
            .map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&out).map_err(|e| JsValue::from_str(&format!("{e}")))
    }

    /// Runs dense patch-embedding change detection between two co-registered 8-bit RGB tiles
    /// and returns JSON summary statistics plus thresholded change polygons GeoJSON.
    #[wasm_bindgen(js_name = changeDetectTiles)]
    #[allow(clippy::too_many_arguments)]
    pub fn change_detect_tiles(
        &mut self,
        before_rgb: Vec<u8>,
        after_rgb: Vec<u8>,
        width: usize,
        height: usize,
        geotransform: &[f64],
        crs: Option<String>,
        options_json: Option<String>,
    ) -> Result<String, JsValue> {
        let gt: [f64; 6] = geotransform
            .try_into()
            .map_err(|_| JsValue::from_str("geotransform must contain exactly 6 numbers"))?;
        let opts: ChangeDetectOptions = match options_json {
            Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw).map_err(|e| {
                JsValue::from_str(&format!("invalid changeDetect options JSON: {e}"))
            })?,
            _ => ChangeDetectOptions::default(),
        };
        let out = self
            .inner
            .change_detect_tiles(
                before_rgb,
                after_rgb,
                width,
                height,
                gt,
                crs.as_deref(),
                opts,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&out).map_err(|e| JsValue::from_str(&format!("{e}")))
    }
}
