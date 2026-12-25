//! Model Context Protocol (MCP) stdio server for `geoai-rs`.
//!
//! Exposes eight pure-Rust geospatial inference tools (`list_models`, `inspect_raster`,
//! `segment_prompts`, `auto_mask_raster`, `change_detect_rasters`, `semantic_segment_raster`,
//! `classify_raster`, `search_raster`) over newline-delimited JSON-RPC 2.0 on stdio, keeping
//! loaded model weights and recent tile image embeddings cached across calls.

mod tools;

use std::io::{self, BufRead, Read, Write};
#[cfg(feature = "candle")]
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;

use geoai::TileEmbeddingCache;
use geoai::core::Segmenter;
use serde_json::{Value, json};

#[cfg(feature = "candle")]
pub use tools::CandleModelProvider;
pub use tools::{ModelProvider, ModelStatus, tool_definitions};

/// MCP protocol versions spoken by this server, newest first.
const SUPPORTED_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// Largest JSON-RPC line accepted over stdio (16 MiB).
const MAX_MESSAGE_BYTES: usize = 16 << 20;

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

const SERVER_INSTRUCTIONS: &str = "geoai-rs runs pure-Rust GeoAI inference (Segment Anything, DINOv2 change detection, SegFormer semantic segmentation, and CLIP/SigLIP zero-shot classification and visual search) on local GeoTIFFs and remote Cloud Optimized GeoTIFFs (COGs) with zero Python, PyTorch, or GDAL.\n\
- Start with `list_models` to inspect presets across all model families and local cache status, and `inspect_raster` to inspect a raster's CRS, bounds, bands, and tile grid.\n\
- Use `segment_prompts` with point/background-point/box prompts (optionally in EPSG:4326 via `prompt_crs`). Tile image embeddings are cached in memory across calls so follow-up prompt refinements on the same tile run quickly.\n\
- Use `auto_mask_raster` for tiled automatic mask generation over a whole raster or AOI.\n\
- Use `change_detect_rasters` (DINOv2), `semantic_segment_raster` (SegFormer), `classify_raster` (CLIP/SigLIP), and `search_raster` (CLIP/SigLIP tiled visual search) for change detection, multi-class semantic segmentation, zero-shot labeling, and natural-language tile search.";

/// Configuration for [`McpServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Maximum number of encoded tile embeddings kept in the LRU cache (default `8`).
    pub tile_cache_capacity: usize,
    /// Optional directory restricting where tool `output_path` and `polygons_path` files
    /// may be written. When `None`, any path writable by the process is allowed.
    pub output_dir: Option<PathBuf>,
    /// Optional allowed root directories for local input files (rasters, prompt vectors,
    /// model weights, configs, tokenizers). When empty, any local path readable by the
    /// process is allowed.
    pub input_dirs: Vec<PathBuf>,
    /// Whether remote raster URLs (`http://`, `https://`, `s3://`, `gs://`, `az://`)
    /// are permitted (default `true`; `--no-remote` sets `false`).
    pub allow_remote: bool,
    /// When `true` (`--offline`), forbids Hugging Face Hub downloads in [`CandleModelProvider`]
    /// and requires explicit local model files.
    pub offline: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            tile_cache_capacity: 8,
            output_dir: None,
            input_dirs: Vec::new(),
            allow_remote: true,
            offline: false,
        }
    }
}

/// Stateful MCP JSON-RPC 2.0 server with a bounded tile embedding cache.
pub struct McpServer<P: ModelProvider> {
    provider: P,
    tile_cache: TileEmbeddingCache<<P::Segmenter as Segmenter>::Embeddings>,
    policy: tools::AccessPolicy,
}

impl<P: ModelProvider> McpServer<P> {
    /// Creates a new MCP server using `provider` and `config`.
    ///
    /// Configured `output_dir` and `input_dirs` roots are canonicalized eagerly when valid.
    /// Prefer [`Self::try_new`] when startup should fail immediately on invalid directory paths.
    #[must_use]
    pub fn new(provider: P, config: ServerConfig) -> Self {
        Self {
            provider,
            tile_cache: TileEmbeddingCache::new(config.tile_cache_capacity),
            policy: tools::AccessPolicy::from_config_eager(&config),
        }
    }

    /// Creates a new MCP server after validating and pre-canonicalizing configured
    /// `output_dir` and `input_dirs` roots.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any configured `output_dir` or `input_dirs` entry does not exist,
    /// is not a directory, or cannot be canonicalized.
    pub fn try_new(provider: P, config: ServerConfig) -> io::Result<Self> {
        let policy = tools::AccessPolicy::try_from_config(&config)?;
        Ok(Self {
            provider,
            tile_cache: TileEmbeddingCache::new(config.tile_cache_capacity),
            policy,
        })
    }

    /// Borrow the underlying model provider (useful in tests for inspecting call counts).
    #[must_use]
    pub fn provider(&self) -> &P {
        &self.provider
    }

    /// Number of tile embeddings currently cached.
    #[must_use]
    pub fn cached_tile_count(&self) -> usize {
        self.tile_cache.len()
    }

    /// Handles one newline-delimited JSON-RPC 2.0 message line.
    ///
    /// Returns `Some(reply_json)` for requests, or `None` for notifications.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return Some(error_reply(
                    Value::Null,
                    PARSE_ERROR,
                    format!("malformed JSON: {e}"),
                ));
            }
        };

        if let Some(batch) = msg.as_array() {
            if batch.is_empty() {
                return Some(error_reply(
                    Value::Null,
                    INVALID_REQUEST,
                    "empty JSON-RPC batch".into(),
                ));
            }
            let replies: Vec<Value> = batch
                .iter()
                .filter_map(|item| self.handle_value(item))
                .collect();
            if replies.is_empty() {
                None
            } else {
                serde_json::to_string(&Value::Array(replies)).ok()
            }
        } else {
            self.handle_value(&msg)
                .and_then(|v| serde_json::to_string(&v).ok())
        }
    }

    fn handle_value(&mut self, msg: &Value) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(error_value(
                Value::Null,
                INVALID_REQUEST,
                "JSON-RPC message must be an object".into(),
            ));
        };

        let raw_id = obj.get("id");
        let id = match raw_id {
            None => None,
            Some(v @ (Value::String(_) | Value::Number(_) | Value::Null)) => Some(v.clone()),
            Some(_) => {
                return Some(error_value(
                    Value::Null,
                    INVALID_REQUEST,
                    "jsonrpc id must be a string, number, or null".into(),
                ));
            }
        };
        let is_notification = id.is_none();

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(error_value(
                id.unwrap_or(Value::Null),
                INVALID_REQUEST,
                "jsonrpc field must be \"2.0\"".into(),
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(error_value(
                id.unwrap_or(Value::Null),
                INVALID_REQUEST,
                "missing string method field".into(),
            ));
        };

        let params = match obj.get("params") {
            None | Some(Value::Null) => json!({}),
            Some(v @ Value::Object(_)) => v.clone(),
            Some(_) => {
                return (!is_notification).then(|| {
                    error_value(
                        id.unwrap_or(Value::Null),
                        INVALID_PARAMS,
                        "jsonrpc params must be an object".into(),
                    )
                });
            }
        };

        // Notifications receive no reply.
        if is_notification {
            return None;
        }
        let req_id = id.unwrap_or(Value::Null);

        match method {
            "initialize" => {
                let requested = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or(SUPPORTED_VERSIONS[0]);
                let protocol_version = if SUPPORTED_VERSIONS.contains(&requested) {
                    requested
                } else {
                    SUPPORTED_VERSIONS[0]
                };
                Some(ok_value(
                    req_id,
                    json!({
                        "protocolVersion": protocol_version,
                        "capabilities": {
                            "tools": {
                                "listChanged": false
                            }
                        },
                        "serverInfo": {
                            "name": "geoai-mcp",
                            "version": env!("CARGO_PKG_VERSION")
                        },
                        "instructions": SERVER_INSTRUCTIONS
                    }),
                ))
            }
            "ping" => Some(ok_value(req_id, json!({}))),
            "tools/list" => Some(ok_value(
                req_id,
                json!({
                    "tools": tool_definitions()
                }),
            )),
            "tools/call" => {
                let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                    return Some(error_value(
                        req_id,
                        INVALID_PARAMS,
                        "tools/call requires a string `name`".into(),
                    ));
                };
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if !arguments.is_object() {
                    return Some(error_value(
                        req_id,
                        INVALID_PARAMS,
                        "tools/call `arguments` must be a JSON object".into(),
                    ));
                }

                match tools::dispatch_tool(
                    tool_name,
                    arguments,
                    &mut self.provider,
                    &mut self.tile_cache,
                    &self.policy,
                ) {
                    Ok(payload) => {
                        let text = serde_json::to_string_pretty(&payload)
                            .unwrap_or_else(|_| payload.to_string());
                        Some(ok_value(
                            req_id,
                            json!({
                                "content": [
                                    {
                                        "type": "text",
                                        "text": text
                                    }
                                ],
                                "structuredContent": payload,
                                "isError": false
                            }),
                        ))
                    }
                    Err(err_msg) => Some(ok_value(
                        req_id,
                        json!({
                            "content": [
                                {
                                    "type": "text",
                                    "text": err_msg
                                }
                            ],
                            "isError": true
                        }),
                    )),
                }
            }
            other => Some(error_value(
                req_id,
                METHOD_NOT_FOUND,
                format!("unknown method `{other}`"),
            )),
        }
    }
}

fn ok_value(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn error_value(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn error_reply(id: Value, code: i64, message: String) -> String {
    serde_json::to_string(&error_value(id, code, message)).unwrap_or_else(|_| {
        "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"serialization error\"}}"
            .into()
    })
}

/// Runs the MCP server loop over arbitrary buffered `reader` and `writer` streams.
///
/// Enforces a `16 MiB` maximum line length per incoming JSON-RPC message.
///
/// # Errors
///
/// Returns an I/O error if reading from `reader` or writing to `writer` fails.
pub fn serve_io<P: ModelProvider, R: BufRead, W: Write>(
    server: &mut McpServer<P>,
    mut reader: R,
    mut writer: W,
) -> io::Result<()> {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let limit = (MAX_MESSAGE_BYTES + 1) as u64;
        let read = (&mut reader).take(limit).read_until(b'\n', &mut buf)?;
        if read == 0 {
            break;
        }
        if buf.len() > MAX_MESSAGE_BYTES {
            // Drain the remainder of the oversized line in bounded chunks until newline or EOF.
            if !buf.ends_with(b"\n") {
                let mut discard = Vec::new();
                loop {
                    discard.clear();
                    let n = (&mut reader)
                        .take((MAX_MESSAGE_BYTES + 1) as u64)
                        .read_until(b'\n', &mut discard)?;
                    if n == 0 || discard.ends_with(b"\n") {
                        break;
                    }
                }
            }
            let reply = error_reply(
                Value::Null,
                INVALID_REQUEST,
                format!("message exceeds maximum size of {MAX_MESSAGE_BYTES} bytes"),
            );
            writeln!(writer, "{reply}")?;
            writer.flush()?;
            continue;
        }

        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s,
            Err(e) => {
                let reply = error_reply(
                    Value::Null,
                    PARSE_ERROR,
                    format!("invalid UTF-8 in JSON-RPC message: {e}"),
                );
                writeln!(writer, "{reply}")?;
                writer.flush()?;
                continue;
            }
        };

        if let Some(reply) = server.handle_line(line) {
            writeln!(writer, "{reply}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// Runs the MCP server on process stdin/stdout using the Candle model provider.
///
/// # Errors
///
/// Returns an I/O error if stdin or stdout fails.
#[cfg(feature = "candle")]
pub fn serve_stdio(device: &str, config: ServerConfig) -> io::Result<()> {
    let provider = CandleModelProvider::new(device).with_offline(config.offline);
    let mut server = McpServer::try_new(provider, config)?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_io(
        &mut server,
        BufReader::new(stdin.lock()),
        BufWriter::new(stdout.lock()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai::core::{ImageTile, Mask, PixelPrompt, SegmentOptions};
    use std::io::Cursor;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;
    use terrio::crs::SpatialRef;
    use terrio::raster::{DataType, Raster, RasterData};
    use terrio::{RasterDataset, RasterWriteOptions};

    #[derive(Debug)]
    struct MockEmbeddings {
        width: usize,
        height: usize,
    }

    struct CountingMockSegmenter {
        encode_calls: Arc<AtomicUsize>,
        decode_calls: Arc<AtomicUsize>,
    }

    impl Segmenter for CountingMockSegmenter {
        type Embeddings = MockEmbeddings;

        fn encode_tile(&mut self, tile: &ImageTile) -> geoai::core::Result<Self::Embeddings> {
            self.encode_calls.fetch_add(1, Ordering::SeqCst);
            Ok(MockEmbeddings {
                width: tile.width(),
                height: tile.height(),
            })
        }

        fn decode(
            &mut self,
            embeddings: &Self::Embeddings,
            prompts: &[PixelPrompt],
            _options: &SegmentOptions,
        ) -> geoai::core::Result<Vec<Mask>> {
            self.decode_calls.fetch_add(1, Ordering::SeqCst);
            let w = embeddings.width;
            let h = embeddings.height;
            let mut data = vec![false; w * h];
            for prompt in prompts {
                match *prompt {
                    PixelPrompt::Point {
                        col,
                        row,
                        foreground: true,
                    } => {
                        let c0 = (col as isize - 4).max(0) as usize;
                        let r0 = (row as isize - 4).max(0) as usize;
                        let c1 = (col as usize + 4).min(w);
                        let r1 = (row as usize + 4).min(h);
                        for r in r0..r1 {
                            for c in c0..c1 {
                                data[r * w + c] = true;
                            }
                        }
                    }
                    PixelPrompt::Point {
                        col,
                        row,
                        foreground: false,
                    } => {
                        let c0 = (col as isize - 1).max(0) as usize;
                        let r0 = (row as isize - 1).max(0) as usize;
                        let c1 = (col as usize + 2).min(w);
                        let r1 = (row as usize + 2).min(h);
                        for r in r0..r1 {
                            for c in c0..c1 {
                                data[r * w + c] = false;
                            }
                        }
                    }
                    PixelPrompt::Box {
                        col_min,
                        row_min,
                        col_max,
                        row_max,
                    } => {
                        let c0 = (col_min.floor() as isize).max(0) as usize;
                        let r0 = (row_min.floor() as isize).max(0) as usize;
                        let c1 = (col_max.ceil() as usize).min(w);
                        let r1 = (row_max.ceil() as usize).min(h);
                        for r in r0..r1 {
                            for c in c0..c1 {
                                data[r * w + c] = true;
                            }
                        }
                    }
                }
            }
            let mask = Mask::new(w, h, data, 0.95)?.with_stability_score(0.98);
            Ok(vec![mask])
        }
    }

    struct MockProvider {
        segmenter: CountingMockSegmenter,
        encode_calls: Arc<AtomicUsize>,
        decode_calls: Arc<AtomicUsize>,
    }

    impl MockProvider {
        fn new() -> Self {
            let encode_calls = Arc::new(AtomicUsize::new(0));
            let decode_calls = Arc::new(AtomicUsize::new(0));
            Self {
                segmenter: CountingMockSegmenter {
                    encode_calls: Arc::clone(&encode_calls),
                    decode_calls: Arc::clone(&decode_calls),
                },
                encode_calls,
                decode_calls,
            }
        }
    }

    impl ModelProvider for MockProvider {
        type Segmenter = CountingMockSegmenter;

        fn list_models(&self) -> Vec<ModelStatus> {
            vec![ModelStatus {
                family: "sam".into(),
                name: "mobile-sam".into(),
                description: "Mock MobileSAM".into(),
                approx_size_mb: 40,
                hf_repo: Some("lmz/candle-sam".into()),
                hf_filename: Some("mobile_sam-tiny-vitt.safetensors".into()),
                cached: true,
                local_path: Some("/tmp/mock.safetensors".into()),
            }]
        }

        fn active_device(&self) -> String {
            "Cpu".into()
        }

        fn loaded_model_count(&self) -> usize {
            1
        }

        fn load_segmenter(
            &mut self,
            model: &str,
            _weights: Option<&Path>,
            _device: Option<&str>,
        ) -> std::result::Result<(String, &mut Self::Segmenter), String> {
            if model == "invalid-model" {
                return Err("unknown model `invalid-model`".into());
            }
            Ok((format!("{model}|mock|cpu"), &mut self.segmenter))
        }

        fn run_change_detect(
            &mut self,
            req: &geoai::ChangeDetectRequest,
            _model: &str,
            _weights: Option<&Path>,
            _device: Option<&str>,
        ) -> std::result::Result<geoai::ChangeDetectOutput, String> {
            struct MockEmbedder;
            impl geoai::core::ImageEmbedder for MockEmbedder {
                fn embed_tile(
                    &mut self,
                    tile: &ImageTile,
                ) -> geoai::core::Result<geoai::core::TileEmbedding> {
                    let mean = tile.rgb().iter().map(|&v| f32::from(v)).sum::<f32>()
                        / tile.rgb().len().max(1) as f32;
                    let vec = vec![mean / 255.0, 1.0 - mean / 255.0];
                    let patch = geoai::core::PatchGrid::new(
                        2,
                        2,
                        2,
                        [vec.clone(), vec.clone(), vec.clone(), vec.clone()].concat(),
                    )?;
                    Ok(geoai::core::TileEmbedding {
                        vector: vec,
                        patch_grid: Some(patch),
                    })
                }
            }
            let mut emb = MockEmbedder;
            geoai::change_detect_rasters(&mut emb, req).map_err(|e| format!("{e}"))
        }

        fn run_semantic_segment(
            &mut self,
            req: &geoai::SemanticSegmentRequest,
            _repo: Option<&str>,
            _model: Option<&str>,
            _weights: Option<&Path>,
            _config: Option<&Path>,
            _num_classes: usize,
            _device: Option<&str>,
        ) -> std::result::Result<geoai::SemanticSegmentOutput, String> {
            struct MockSem;
            impl geoai::core::SemanticSegmenter for MockSem {
                fn segment_semantic(
                    &mut self,
                    tile: &ImageTile,
                ) -> geoai::core::Result<geoai::core::SemanticMap> {
                    let w = tile.width();
                    let h = tile.height();
                    let mut classes = vec![1u16; w * h];
                    for r in 0..(h / 2) {
                        for c in 0..(w / 2) {
                            classes[r * w + c] = 2;
                        }
                    }
                    geoai::core::SemanticMap::new(
                        w,
                        h,
                        3,
                        classes,
                        vec![0.9; w * h],
                        vec!["bg".into(), "road".into(), "building".into()],
                    )
                }
            }
            let mut seg = MockSem;
            geoai::semantic_segment_raster(&mut seg, req).map_err(|e| format!("{e}"))
        }

        fn run_classify(
            &mut self,
            req: &geoai::ClassifyRequest,
            _model: &str,
            _weights: Option<&Path>,
            _tokenizer: Option<&Path>,
            _device: Option<&str>,
        ) -> std::result::Result<geoai::ClassifyOutput, String> {
            struct MockCls;
            impl geoai::core::ZeroShotClassifier for MockCls {
                fn classify_tile(
                    &mut self,
                    _tile: &ImageTile,
                    labels: &[&str],
                ) -> geoai::core::Result<Vec<geoai::core::ClassificationScore>> {
                    Ok(labels
                        .iter()
                        .enumerate()
                        .map(|(i, l)| geoai::core::ClassificationScore {
                            label: (*l).to_string(),
                            score: if i == 0 { 0.8 } else { 0.2 },
                            logit: if i == 0 { 2.0 } else { 0.5 },
                        })
                        .collect())
                }
            }
            let mut cls = MockCls;
            geoai::classify_raster(&mut cls, req).map_err(|e| format!("{e}"))
        }

        fn run_search(
            &mut self,
            req: &geoai::SearchRequest,
            _model: &str,
            _weights: Option<&Path>,
            _tokenizer: Option<&Path>,
            _device: Option<&str>,
        ) -> std::result::Result<geoai::SearchOutput, String> {
            struct MockSearchClf;
            impl geoai::core::ZeroShotClassifier for MockSearchClf {
                fn classify_tile(
                    &mut self,
                    tile: &ImageTile,
                    labels: &[&str],
                ) -> geoai::core::Result<Vec<geoai::core::ClassificationScore>> {
                    let mean = tile.rgb().iter().map(|&b| f32::from(b)).sum::<f32>()
                        / tile.rgb().len().max(1) as f32;
                    Ok(labels
                        .iter()
                        .map(|&label| geoai::core::ClassificationScore {
                            label: label.to_string(),
                            score: mean / 255.0,
                            logit: mean / 10.0,
                        })
                        .collect())
                }
            }
            let mut clf = MockSearchClf;
            geoai::search_raster(&mut clf, req).map_err(|e| format!("{e}"))
        }
    }

    fn write_test_geotiff(path: &Path, width: usize, height: usize) {
        write_test_geotiff_with(path, width, height, |b, r, c| {
            ((c + r + b * 20) % 250 + 1) as u8
        });
    }

    fn write_test_geotiff_with(
        path: &Path,
        width: usize,
        height: usize,
        pixel: impl Fn(usize, usize, usize) -> u8,
    ) {
        let mut data = vec![0u8; 3 * width * height];
        for b in 0..3 {
            for r in 0..height {
                for c in 0..width {
                    data[b * width * height + r * width + c] = pixel(b, r, c);
                }
            }
        }
        let crs = SpatialRef::from_epsg(32610).unwrap();
        let raster = Raster {
            cols: width,
            rows: height,
            bands: 3,
            x_min: 500_000.0,
            y_min: 4_200_000.0,
            cell_size_x: 1.0,
            cell_size_y: 1.0,
            nodata: f64::NAN,
            data_type: DataType::U8,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U8(data),
        };
        let mut ds = RasterDataset::new(raster, false);
        ds.set_geo_transform([500_000.0, 1.0, 0.0, 4_200_000.0 + height as f64, 0.0, -1.0]);
        terrio::write_raster_dataset(&ds, path.to_str().unwrap(), &RasterWriteOptions::default())
            .unwrap();
    }

    #[test]
    fn mcp_protocol_and_embedding_cache_hits() {
        let dir = tempdir().unwrap();
        let tif_path = dir.path().join("scene.tif");
        let auto_out = dir.path().join("auto.gpkg");
        write_test_geotiff(&tif_path, 64, 64);

        let requests = vec![
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-06-18" }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "list_models", "arguments": {} }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "inspect_raster",
                    "arguments": { "raster_path": tif_path.to_str().unwrap() }
                }
            }),
            // First prompt call: cache miss (encodes tile once).
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "segment_prompts",
                    "arguments": {
                        "raster_path": tif_path.to_str().unwrap(),
                        "points": [[500_032.0, 4_200_032.0]]
                    }
                }
            }),
            // Refinement call on the same tile: cache hit (zero image encoding!).
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "segment_prompts",
                    "arguments": {
                        "raster_path": tif_path.to_str().unwrap(),
                        "points": [[500_032.0, 4_200_032.0], [500_040.0, 4_200_040.0]],
                        "bg_points": [[500_034.0, 4_200_034.0]]
                    }
                }
            }),
            // Auto-mask writing GeoPackage.
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "auto_mask_raster",
                    "arguments": {
                        "raster_path": tif_path.to_str().unwrap(),
                        "output_path": auto_out.to_str().unwrap(),
                        "points_per_side": 2,
                        "min_mask_region_area": 1
                    }
                }
            }),
            // Unknown tool returns structured isError: true.
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": { "name": "does_not_exist", "arguments": {} }
            }),
        ];

        let mut input = String::new();
        for req in &requests {
            input.push_str(&serde_json::to_string(req).unwrap());
            input.push('\n');
        }

        let mut server = McpServer::new(MockProvider::new(), ServerConfig::default());
        let mut output = Vec::new();
        serve_io(&mut server, Cursor::new(input.as_bytes()), &mut output).unwrap();

        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        // 8 requests + 1 notification -> 8 replies.
        assert_eq!(lines.len(), 8);

        // id=1 initialize
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "geoai-mcp");

        // id=2 tools/list
        let tools = lines[1]["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            vec![
                "list_models",
                "inspect_raster",
                "segment_prompts",
                "auto_mask_raster",
                "change_detect_rasters",
                "semantic_segment_raster",
                "classify_raster",
                "search_raster",
            ]
        );

        // id=3 list_models
        assert_eq!(lines[2]["result"]["isError"], false);
        assert_eq!(
            lines[2]["result"]["structuredContent"]["models"][0]["name"],
            "mobile-sam"
        );

        // id=4 inspect_raster
        assert_eq!(lines[3]["result"]["isError"], false);
        assert_eq!(
            lines[3]["result"]["structuredContent"]["raster"]["width"],
            64
        );
        assert_eq!(
            lines[3]["result"]["structuredContent"]["tile_plan"]["tile_count"],
            1
        );

        // id=5 first segment_prompts -> cache miss, returns GeoJSON
        let seg1 = &lines[4]["result"]["structuredContent"];
        assert_eq!(lines[4]["result"]["isError"], false);
        assert_eq!(seg1["cache_misses"], 1);
        assert_eq!(seg1["cache_hits"], 0);
        assert!(seg1["feature_count"].as_u64().unwrap() >= 1);
        assert_eq!(seg1["geojson"]["type"], "FeatureCollection");

        // id=6 second segment_prompts -> cache HIT!
        let seg2 = &lines[5]["result"]["structuredContent"];
        assert_eq!(lines[5]["result"]["isError"], false);
        assert_eq!(seg2["cache_misses"], 0);
        assert_eq!(seg2["cache_hits"], 1);
        assert!(seg2["feature_count"].as_u64().unwrap() >= 1);

        // id=7 auto_mask_raster -> wrote GeoPackage + encoded 1 tile
        assert_eq!(lines[6]["result"]["isError"], false);
        assert!(auto_out.exists());
        assert_eq!(lines[6]["result"]["structuredContent"]["tile_count"], 1);

        // Total encode_tile calls: 1 for segment_prompts (cached on 2nd call!) + 1 for auto_mask = 2
        assert_eq!(server.provider().encode_calls.load(Ordering::SeqCst), 2);
        assert!(server.provider().decode_calls.load(Ordering::SeqCst) >= 3);

        // id=8 unknown tool -> isError: true
        assert_eq!(lines[7]["result"]["isError"], true);
    }

    #[test]
    fn malformed_json_and_unknown_method_errors() {
        let mut server = McpServer::new(MockProvider::new(), ServerConfig::default());
        let bad: Value = serde_json::from_str(&server.handle_line("{not json").unwrap()).unwrap();
        assert_eq!(bad["error"]["code"], PARSE_ERROR);

        let unknown: Value = serde_json::from_str(
            &server
                .handle_line(r#"{"jsonrpc":"2.0","id":9,"method":"bogus/method"}"#)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(unknown["error"]["code"], METHOD_NOT_FOUND);
        assert_eq!(unknown["id"], 9);
    }

    #[test]
    fn output_dir_restriction_blocks_writes_outside_sandbox() {
        let dir = tempdir().unwrap();
        let allowed = dir.path().join("allowed");
        std::fs::create_dir_all(&allowed).unwrap();
        let tif_path = dir.path().join("scene.tif");
        write_test_geotiff(&tif_path, 32, 32);

        let mut server = McpServer::new(
            MockProvider::new(),
            ServerConfig {
                tile_cache_capacity: 4,
                output_dir: Some(allowed.clone()),
                ..ServerConfig::default()
            },
        );

        let outside = dir.path().join("escape.geojson");
        let req_bad = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "segment_prompts",
                "arguments": {
                    "raster_path": tif_path.to_str().unwrap(),
                    "points": [[500_016.0, 4_200_016.0]],
                    "output_path": outside.to_str().unwrap()
                }
            }
        });
        let resp_bad: Value =
            serde_json::from_str(&server.handle_line(&req_bad.to_string()).unwrap()).unwrap();
        assert_eq!(resp_bad["result"]["isError"], true);
        assert!(!outside.exists());

        let inside = allowed.join("ok.geojson");
        let req_ok = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "segment_prompts",
                "arguments": {
                    "raster_path": tif_path.to_str().unwrap(),
                    "points": [[500_016.0, 4_200_016.0]],
                    "output_path": inside.to_str().unwrap()
                }
            }
        });
        let resp_ok: Value =
            serde_json::from_str(&server.handle_line(&req_ok.to_string()).unwrap()).unwrap();
        assert_eq!(resp_ok["result"]["isError"], false);
        assert!(inside.exists());

        #[cfg(unix)]
        {
            let outside_target = dir.path().join("symlink_target.geojson");
            std::fs::write(&outside_target, "{}").unwrap();
            let link = allowed.join("link.geojson");
            std::os::unix::fs::symlink(&outside_target, &link).unwrap();
            let req_link = json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "segment_prompts",
                    "arguments": {
                        "raster_path": tif_path.to_str().unwrap(),
                        "points": [[500_016.0, 4_200_016.0]],
                        "output_path": link.to_str().unwrap()
                    }
                }
            });
            let resp_link: Value =
                serde_json::from_str(&server.handle_line(&req_link.to_string()).unwrap()).unwrap();
            assert_eq!(resp_link["result"]["isError"], true);
            assert_eq!(std::fs::read_to_string(&outside_target).unwrap(), "{}");
        }
    }

    #[test]
    fn mcp_change_detect_applies_vector_options() {
        let dir = tempdir().unwrap();
        let before = dir.path().join("before.tif");
        let after = dir.path().join("after.tif");
        write_test_geotiff_with(&before, 96, 64, |_, _, _| 20);
        // Two diagonally adjacent 32 px tiles change, touching only at a corner.
        write_test_geotiff_with(&after, 96, 64, |_, r, c| {
            if c < 64 && (r < 32) == (c < 32) {
                240
            } else {
                20
            }
        });
        let mut server = McpServer::new(
            MockProvider::new(),
            ServerConfig {
                output_dir: Some(dir.path().to_path_buf()),
                ..ServerConfig::default()
            },
        );
        let polygons = dir.path().join("changes.geojson");
        let mut call = |extra: Value| -> (Value, String) {
            let mut arguments = json!({
                "before_path": before.to_str().unwrap(),
                "after_path": after.to_str().unwrap(),
                "output_path": dir.path().join("change.tif").to_str().unwrap(),
                "polygons_path": polygons.to_str().unwrap(),
                "tile_size": 32,
                "overlap": 0
            });
            for (key, value) in extra.as_object().unwrap() {
                arguments[key] = value.clone();
            }
            let req = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": "change_detect_rasters", "arguments": arguments }
            });
            let resp: Value =
                serde_json::from_str(&server.handle_line(&req.to_string()).unwrap()).unwrap();
            assert_eq!(resp["result"]["isError"], false, "{resp}");
            (
                resp["result"]["structuredContent"].clone(),
                std::fs::read_to_string(&polygons).unwrap(),
            )
        };

        let (out, text) = call(json!({}));
        assert_eq!(out["polygon_count"], 2);
        assert_eq!(out["polygon_crs"], "EPSG:32610");
        let geojson: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(geojson["name"], "changes");

        let (out, _) = call(json!({"eight_connected": true}));
        assert_eq!(out["polygon_count"], 1);
        // Each changed tile covers 32 x 32 = 1024 pixels of 1 square map unit.
        let (out, _) = call(json!({"min_area": 1500.0}));
        assert_eq!(out["polygon_count"], 0);
        let (out, _) = call(json!({"sieve": 1500}));
        assert_eq!(out["polygon_count"], 0);
        let (out, text) = call(json!({"layer": "diff", "dst_crs": "EPSG:4326", "simplify": 0.5}));
        assert_eq!(out["polygon_count"], 2);
        assert_eq!(out["polygon_crs"], "EPSG:4326");
        let geojson: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(geojson["name"], "diff");
    }

    #[test]
    fn mcp_vision_tools_work_end_to_end() {
        let dir = tempdir().unwrap();
        let before = dir.path().join("before.tif");
        let after = dir.path().join("after.tif");
        write_test_geotiff(&before, 32, 32);
        write_test_geotiff(&after, 32, 32);

        let mut server = McpServer::new(
            MockProvider::new(),
            ServerConfig {
                tile_cache_capacity: 4,
                output_dir: Some(dir.path().to_path_buf()),
                ..ServerConfig::default()
            },
        );

        let list_req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"});
        let list_resp: Value =
            serde_json::from_str(&server.handle_line(&list_req.to_string()).unwrap()).unwrap();
        let names: Vec<&str> = list_resp["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"change_detect_rasters"));
        assert!(names.contains(&"semantic_segment_raster"));
        assert!(names.contains(&"classify_raster"));
        assert!(names.contains(&"search_raster"));

        let cd_out = dir.path().join("change.tif");
        let cd_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "change_detect_rasters",
                "arguments": {
                    "before_path": before.to_str().unwrap(),
                    "after_path": after.to_str().unwrap(),
                    "output_path": cd_out.to_str().unwrap(),
                    "tile_size": 32,
                    "overlap": 0
                }
            }
        });
        let cd_resp: Value =
            serde_json::from_str(&server.handle_line(&cd_req.to_string()).unwrap()).unwrap();
        assert_eq!(cd_resp["result"]["isError"], false);
        assert!(cd_out.exists());

        let sem_out = dir.path().join("classes.tif");
        let sem_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "semantic_segment_raster",
                "arguments": {
                    "raster_path": before.to_str().unwrap(),
                    "output_path": sem_out.to_str().unwrap(),
                    "tile_size": 32,
                    "overlap": 0
                }
            }
        });
        let sem_resp: Value =
            serde_json::from_str(&server.handle_line(&sem_req.to_string()).unwrap()).unwrap();
        assert_eq!(sem_resp["result"]["isError"], false);
        assert_eq!(sem_resp["result"]["structuredContent"]["classes_found"], 2);
        assert!(sem_out.exists());

        let cls_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "classify_raster",
                "arguments": {
                    "raster_path": before.to_str().unwrap(),
                    "labels": ["buildings", "forest"]
                }
            }
        });
        let cls_resp: Value =
            serde_json::from_str(&server.handle_line(&cls_req.to_string()).unwrap()).unwrap();
        assert_eq!(cls_resp["result"]["isError"], false);
        assert_eq!(
            cls_resp["result"]["structuredContent"]["scores"][0]["label"],
            "buildings"
        );

        let search_out = dir.path().join("hits.geojson");
        let search_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "search_raster",
                "arguments": {
                    "raster_path": before.to_str().unwrap(),
                    "query": "solar panels",
                    "tile_size": 16,
                    "overlap": 0,
                    "top_k": 2,
                    "output_path": search_out.to_str().unwrap()
                }
            }
        });
        let search_resp: Value =
            serde_json::from_str(&server.handle_line(&search_req.to_string()).unwrap()).unwrap();
        assert_eq!(search_resp["result"]["isError"], false);
        assert_eq!(search_resp["result"]["structuredContent"]["tile_count"], 4);
        assert_eq!(
            search_resp["result"]["structuredContent"]["hits"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert!(search_out.exists());
    }

    #[test]
    fn input_dir_no_remote_and_offline_policies_are_enforced() {
        let dir = tempdir().unwrap();
        let allowed_in = dir.path().join("inputs");
        std::fs::create_dir_all(&allowed_in).unwrap();
        let inside_tif = allowed_in.join("inside.tif");
        let outside_tif = dir.path().join("outside.tif");
        write_test_geotiff(&inside_tif, 16, 16);
        write_test_geotiff(&outside_tif, 16, 16);

        let mut server = McpServer::new(
            MockProvider::new(),
            ServerConfig {
                input_dirs: vec![allowed_in.clone()],
                allow_remote: false,
                ..ServerConfig::default()
            },
        );

        let ok_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "inspect_raster",
                "arguments": { "raster_path": inside_tif.to_str().unwrap() }
            }
        });
        let ok_resp: Value =
            serde_json::from_str(&server.handle_line(&ok_req.to_string()).unwrap()).unwrap();
        assert_eq!(ok_resp["result"]["isError"], false);

        let bad_local = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "inspect_raster",
                "arguments": { "raster_path": outside_tif.to_str().unwrap() }
            }
        });
        let bad_local_resp: Value =
            serde_json::from_str(&server.handle_line(&bad_local.to_string()).unwrap()).unwrap();
        assert_eq!(bad_local_resp["result"]["isError"], true);

        let bad_remote = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "inspect_raster",
                "arguments": { "raster_path": "https://example.com/scene.tif" }
            }
        });
        let bad_remote_resp: Value =
            serde_json::from_str(&server.handle_line(&bad_remote.to_string()).unwrap()).unwrap();
        assert_eq!(bad_remote_resp["result"]["isError"], true);

        // `file://` URI must be explicitly rejected under --input-dir (even if pointing inside),
        // and `/vsi*` paths must be blocked under --no-remote / --input-dir.
        let bad_file_uri = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_raster",
                "arguments": { "raster_path": format!("file://{}", inside_tif.display()) }
            }
        });
        let bad_file_resp: Value =
            serde_json::from_str(&server.handle_line(&bad_file_uri.to_string()).unwrap()).unwrap();
        assert_eq!(bad_file_resp["result"]["isError"], true);
        assert!(
            bad_file_resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("file:// URI")
        );

        let bad_vsi = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "inspect_raster",
                "arguments": { "raster_path": "/vsizip//etc/passwd" }
            }
        });
        let bad_vsi_resp: Value =
            serde_json::from_str(&server.handle_line(&bad_vsi.to_string()).unwrap()).unwrap();
        assert_eq!(bad_vsi_resp["result"]["isError"], true);
        assert!(
            bad_vsi_resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("virtual filesystem path")
        );

        #[cfg(feature = "candle")]
        {
            let mut provider = CandleModelProvider::new("cpu").with_offline(true);
            let err = provider
                .load_segmenter("mobile-sam", None, Some("cpu"))
                .unwrap_err();
            assert!(err.contains("offline"));
        }
    }

    #[test]
    fn jsonrpc_rejects_malformed_requests_without_id_and_caps_params() {
        let mut server = McpServer::new(MockProvider::new(), ServerConfig::default());

        // Malformed object lacking jsonrpc/method without id must return INVALID_REQUEST (-32600).
        let resp: Value =
            serde_json::from_str(&server.handle_line(r#"{"foo":"bar"}"#).unwrap()).unwrap();
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);
        assert_eq!(resp["id"], Value::Null);

        // Non-scalar id must return INVALID_REQUEST.
        let bad_id: Value = serde_json::from_str(
            &server
                .handle_line(r#"{"jsonrpc":"2.0","id":{},"method":"ping"}"#)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(bad_id["error"]["code"], INVALID_REQUEST);

        // Oversized points_per_side must be rejected before running inference.
        let bad_am = json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "auto_mask_raster",
                "arguments": {
                    "raster_path": "scene.tif",
                    "output_path": "out.gpkg",
                    "points_per_side": 500
                }
            }
        });
        let am_resp: Value =
            serde_json::from_str(&server.handle_line(&bad_am.to_string()).unwrap()).unwrap();
        assert_eq!(am_resp["result"]["isError"], true);
    }

    #[test]
    fn try_new_pre_canonicalizes_and_rejects_invalid_policy_dirs() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("not_a_dir.txt");
        std::fs::write(&file, "x").unwrap();

        let bad_in = McpServer::try_new(
            MockProvider::new(),
            ServerConfig {
                input_dirs: vec![dir.path().join("missing_dir")],
                ..ServerConfig::default()
            },
        );
        assert!(bad_in.is_err());

        let bad_out = McpServer::try_new(
            MockProvider::new(),
            ServerConfig {
                output_dir: Some(file),
                ..ServerConfig::default()
            },
        );
        assert!(bad_out.is_err());

        let ok = McpServer::try_new(
            MockProvider::new(),
            ServerConfig {
                input_dirs: vec![dir.path().to_path_buf()],
                output_dir: Some(dir.path().to_path_buf()),
                ..ServerConfig::default()
            },
        );
        assert!(ok.is_ok());
    }
}
