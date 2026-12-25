use std::path::PathBuf;
use std::process::ExitCode;

use clap::parser::ValueSource;
use clap::{ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use geoai::candle::{
    CandleClip, CandleDinoV2, CandleSam, CandleSegFormer, CandleSigLip, DevicePreference,
    DinoV2Model, SamModel, SegFormerModel, ZeroShotModel, all_presets, cached_preset_path,
    download_preset, find_preset,
};
use geoai::core::{AutoMaskConfig, BandStretch, Prompt, SegmentOptions, TileGrid, TileGridConfig};
use geoai::{
    AutoMaskRequest, ChangeDetectRequest, ClassifyRequest, GeoRaster, RasterReadConfig,
    SearchRequest, SegmentRequest, SemanticSegmentRequest, SpatialRef, VectorizeOptions,
    auto_mask_raster, change_detect_rasters, classify_raster, load_prompts_from_vector,
    search_raster, segment_raster, semantic_segment_raster,
};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "geoai",
    version,
    about = "Pure-Rust GeoAI inference on georeferenced rasters (zero Python, PyTorch, or GDAL)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Segment objects from point and/or box prompts on a raster or remote COG.
    Segment(SegmentArgs),
    /// Generate masks automatically across a whole raster or AOI using tiled inference.
    AutoMask(AutoMaskArgs),
    /// Run dense patch-embedding change detection on two co-registered rasters (DINOv2).
    ChangeDetect(ChangeDetectArgs),
    /// Run tiled semantic segmentation on a raster (SegFormer).
    SemanticSegment(SemanticSegmentArgs),
    /// Classify a raster against candidate text labels (CLIP or SigLIP).
    Classify(ClassifyArgs),
    /// Search a tiled raster or AOI for a natural-language visual query (CLIP or SigLIP).
    Search(SearchArgs),
    /// Run object detection with an ONNX model (+ optional .onnx.json sidecar; requires --features ort).
    Detect(DetectArgs),
    /// Inspect a local or remote raster's CRS, bounds, bands, and tile plan.
    Info(InfoArgs),
    /// List or download pre-trained model weights from Hugging Face Hub.
    Models(ModelsArgs),
    /// Run the Model Context Protocol (MCP) server over stdio.
    Mcp(McpArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum StretchArg {
    /// Pass-through for 8-bit rasters, 2-98% percentile stretch for wider types.
    Auto,
    /// Clamp values directly to 0..255.
    U8,
    /// Stretch each band linearly from min to max.
    MinMax,
    /// Stretch each band between 2nd and 98th percentiles.
    Percentile,
}

impl StretchArg {
    fn to_core(self) -> Option<BandStretch> {
        match self {
            Self::Auto => None,
            Self::U8 => Some(BandStretch::PassThroughU8),
            Self::MinMax => Some(BandStretch::MinMax),
            Self::Percentile => Some(BandStretch::Percentile {
                low: 2.0,
                high: 98.0,
            }),
        }
    }
}

#[derive(Debug, Args)]
struct ModelFlags {
    /// SAM model preset (mobile-sam, sam-vit-b, sam-vit-l, sam-vit-h).
    #[arg(long, default_value = "mobile-sam")]
    model: String,
    /// Path to a local .safetensors weights file (skips Hugging Face Hub).
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Optional ONNX SAM image encoder path (pair with --onnx-decoder; requires --features ort).
    #[arg(long)]
    onnx_encoder: Option<PathBuf>,
    /// Optional ONNX SAM prompt/mask decoder path (pair with --onnx-encoder; requires --features ort).
    #[arg(long)]
    onnx_decoder: Option<PathBuf>,
    /// Compute device (auto, cpu, cuda, cuda:N, metal, metal:N).
    #[arg(long, default_value = "auto")]
    device: String,
}

#[derive(Debug, Args)]
struct RasterFlags {
    /// Three 1-based band indices formatted as R,G,B (default: 1,2,3 or 1,1,1 for grayscale).
    #[arg(long)]
    bands: Option<String>,
    /// Pixel normalization strategy before feeding RGB tiles to the model.
    #[arg(long, value_enum, default_value_t = StretchArg::Auto)]
    stretch: StretchArg,
    /// Optional 0-based overview level to read instead of full resolution.
    #[arg(long)]
    overview: Option<usize>,
}

#[derive(Debug, Args)]
struct OutputFlags {
    /// Output path (.gpkg, .geojson, .fgb, .parquet, .shp, or .tif mask raster).
    #[arg(short, long)]
    output: String,
    /// Output vector layer name.
    #[arg(long, default_value = "masks")]
    layer: String,
    /// Douglas-Peucker simplification tolerance in map units.
    #[arg(long)]
    simplify: Option<f64>,
    /// Optional sieve filter threshold in pixels before polygonization (0 disables).
    #[arg(long, default_value_t = 0)]
    sieve: usize,
    /// Minimum polygon area in squared map units.
    #[arg(long)]
    min_area: Option<f64>,
    /// Use 8-connectedness instead of 4-connectedness when polygonizing.
    #[arg(long)]
    eight_connected: bool,
    /// Optional destination CRS (for example EPSG:4326).
    #[arg(long)]
    dst_crs: Option<String>,
    /// Print machine-readable JSON summary to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct SegmentArgs {
    /// Input raster path or URL (local GeoTIFF, HTTP/HTTPS COG, s3://, gs://, az://).
    input: String,
    /// Foreground point prompt `X,Y` (repeatable).
    #[arg(long = "point", value_name = "X,Y", allow_hyphen_values = true)]
    points: Vec<String>,
    /// Background (exclusion) point prompt `X,Y` (repeatable).
    #[arg(long = "bg-point", value_name = "X,Y", allow_hyphen_values = true)]
    bg_points: Vec<String>,
    /// Bounding box prompt `MIN_X,MIN_Y,MAX_X,MAX_Y` (repeatable).
    #[arg(long = "box", value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    boxes: Vec<String>,
    /// Optional vector file (GeoJSON, GeoPackage, Shapefile) providing point/polygon prompts.
    #[arg(long)]
    prompts: Option<String>,
    /// CRS of CLI prompts (for example EPSG:4326). Defaults to the raster CRS.
    #[arg(long)]
    prompt_crs: Option<String>,
    /// Window size in pixels read around the prompt(s).
    #[arg(long, default_value_t = 1024)]
    tile_size: usize,
    /// Return all candidate masks instead of only the highest-scoring one.
    #[arg(long)]
    all_masks: bool,
    /// Mask logit binarization threshold.
    #[arg(long, default_value_t = 0.0)]
    mask_threshold: f32,
    #[command(flatten)]
    model: ModelFlags,
    #[command(flatten)]
    raster: RasterFlags,
    #[command(flatten)]
    output: OutputFlags,
}

#[derive(Debug, Args)]
struct AutoMaskArgs {
    /// Input raster path or URL.
    input: String,
    /// Optional area of interest `MIN_X,MIN_Y,MAX_X,MAX_Y`.
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    aoi: Option<String>,
    /// CRS of `--aoi` (defaults to the raster CRS).
    #[arg(long)]
    aoi_crs: Option<String>,
    /// Tile edge length in pixels.
    #[arg(long, default_value_t = 1024)]
    tile_size: usize,
    /// Overlap between adjacent tiles in pixels.
    #[arg(long, default_value_t = 128)]
    overlap: usize,
    /// Grid points sampled per tile edge.
    #[arg(long, default_value_t = 16)]
    points_per_side: usize,
    /// Minimum predicted IoU quality score.
    #[arg(long, default_value_t = 0.86)]
    pred_iou_thresh: f32,
    /// Minimum SAM stability score.
    #[arg(long, default_value_t = 0.90)]
    stability_thresh: f32,
    /// Non-maximum suppression IoU threshold.
    #[arg(long, default_value_t = 0.70)]
    box_nms_thresh: f32,
    /// Minimum foreground area in pixels.
    #[arg(long, default_value_t = 100)]
    min_area_px: usize,
    /// Internal tile seam border margin in pixels for dropping clipped fragments.
    #[arg(long, default_value_t = 4)]
    drop_border: usize,
    #[command(flatten)]
    model: ModelFlags,
    #[command(flatten)]
    raster: RasterFlags,
    #[command(flatten)]
    output: OutputFlags,
}

#[derive(Debug, Args)]
#[command(
    mut_arg("output", |a| a.help(
        "Output Float32 GeoTIFF path for continuous cosine-distance change intensity"
    )),
    mut_arg("layer", |a| a
        .default_value("changes")
        .help("Output vector layer name used when --polygons is set")),
    mut_arg("dst_crs", |a| a.help(
        "Optional destination CRS for --polygons (for example EPSG:4326); the GeoTIFF keeps the raster CRS"
    ))
)]
struct ChangeDetectArgs {
    /// Earlier ("before") raster path or URL.
    before: String,
    /// Later ("after") raster path or URL.
    after: String,
    /// DINOv2 model preset (dinov2-small, dinov2-base, dinov2-large).
    #[arg(long, default_value = "dinov2-small")]
    model: String,
    /// Optional path to a local .safetensors weights file.
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Compute device (auto, cpu, cuda, metal).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Optional vector output path (.geojson, .gpkg, .fgb) for thresholded change polygons.
    #[arg(long)]
    polygons: Option<String>,
    /// Cosine-distance change threshold (0.0..=1.0) used when --polygons is set.
    #[arg(long, default_value_t = 0.35)]
    threshold: f32,
    /// Tile edge length in pixels.
    #[arg(long, default_value_t = 518)]
    tile_size: usize,
    /// Tile overlap in pixels.
    #[arg(long, default_value_t = 64)]
    overlap: usize,
    /// Optional area of interest `MIN_X,MIN_Y,MAX_X,MAX_Y`.
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    aoi: Option<String>,
    /// CRS of `--aoi` (defaults to the raster CRS).
    #[arg(long)]
    aoi_crs: Option<String>,
    #[command(flatten)]
    raster: RasterFlags,
    #[command(flatten)]
    output: OutputFlags,
}

#[derive(Debug, Args)]
struct SemanticSegmentArgs {
    /// Input raster path or URL.
    input: String,
    /// SegFormer preset (segformer-b0..b5) used with local --weights (without --config).
    #[arg(long)]
    model: Option<String>,
    /// Optional Hugging Face repo id (e.g. nvidia/segformer-b0-finetuned-ade-512-512).
    #[arg(long)]
    repo: Option<String>,
    /// Optional local .safetensors weights path.
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Optional ONNX semantic segmentation model path (auto-discovers <model>.onnx.json; requires --features ort).
    #[arg(long)]
    onnx: Option<PathBuf>,
    /// Optional local config.json path (used with --weights).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Number of output classes when using --weights without --config.
    #[arg(long, default_value_t = 150)]
    num_classes: usize,
    /// Compute device (auto, cpu, cuda, metal).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Tile edge length in pixels.
    #[arg(long, default_value_t = 512)]
    tile_size: usize,
    /// Tile overlap in pixels.
    #[arg(long, default_value_t = 64)]
    overlap: usize,
    /// Optional background class ID to exclude from vectorization (omit to keep all).
    #[arg(long)]
    background_class: Option<u16>,
    /// Optional area of interest `MIN_X,MIN_Y,MAX_X,MAX_Y`.
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    aoi: Option<String>,
    /// CRS of `--aoi` (defaults to the raster CRS).
    #[arg(long)]
    aoi_crs: Option<String>,
    #[command(flatten)]
    raster: RasterFlags,
    #[command(flatten)]
    output: OutputFlags,
}

#[derive(Debug, Args)]
struct ClassifyArgs {
    /// Input raster path or URL.
    input: String,
    /// Candidate text labels (repeatable, e.g. --label "residential buildings" --label "forest").
    #[arg(long = "label", required = true)]
    labels: Vec<String>,
    /// Zero-shot vision-language model (clip-vit-b-32, siglip-base-224).
    #[arg(long, default_value = "clip-vit-b-32")]
    model: String,
    /// Optional local .safetensors weights file.
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Optional local tokenizer.json path (required when --weights is set).
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Compute device (auto, cpu, cuda, metal).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Maximum pixel edge read from the raster.
    #[arg(long, default_value_t = 1024)]
    max_size: usize,
    /// Optional area of interest `MIN_X,MIN_Y,MAX_X,MAX_Y`.
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    aoi: Option<String>,
    /// CRS of `--aoi` (defaults to the raster CRS).
    #[arg(long)]
    aoi_crs: Option<String>,
    /// Print machine-readable JSON output.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    raster: RasterFlags,
}

#[derive(Debug, Args)]
struct SearchArgs {
    /// Input raster path or URL.
    input: String,
    /// Natural-language visual query (e.g. "solar panels", "swimming pool").
    #[arg(long)]
    query: String,
    /// Zero-shot vision-language model (clip-vit-b-32, siglip-base-224).
    #[arg(long, default_value = "clip-vit-b-32")]
    model: String,
    /// Optional local .safetensors weights file.
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Optional local tokenizer.json path (required when --weights is set).
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Compute device (auto, cpu, cuda, metal).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Tile edge length in pixels.
    #[arg(long, default_value_t = 512)]
    tile_size: usize,
    /// Tile overlap in pixels.
    #[arg(long, default_value_t = 0)]
    overlap: usize,
    /// Maximum number of top-scoring tiles to return.
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// Optional minimum model logit/similarity score to keep a hit.
    #[arg(long)]
    min_score: Option<f32>,
    /// Number of decoded tiles grouped per rank_tiles batch call.
    #[arg(long, default_value_t = 16)]
    batch_size: usize,
    /// Optional area of interest `MIN_X,MIN_Y,MAX_X,MAX_Y`.
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    aoi: Option<String>,
    /// CRS of `--aoi` (defaults to the raster CRS).
    #[arg(long)]
    aoi_crs: Option<String>,
    /// Optional output vector file (.geojson, .gpkg, .fgb, .parquet, .shp) for tile footprints.
    #[arg(short, long)]
    output: Option<String>,
    /// Output vector layer name.
    #[arg(long, default_value = "search_hits")]
    layer: String,
    /// Optional destination CRS for vector output (for example EPSG:4326).
    #[arg(long)]
    dst_crs: Option<String>,
    /// Print machine-readable JSON output.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    raster: RasterFlags,
}

#[derive(Debug, Args)]
struct DetectArgs {
    /// Input raster path or URL.
    input: String,
    /// Path to an ONNX object detection model (auto-discovers <model>.onnx.json sidecar).
    #[arg(long)]
    onnx: PathBuf,
    /// Optional text prompt forwarded to open-vocabulary detectors.
    #[arg(long)]
    text_prompt: Option<String>,
    /// Optional class label filter (repeatable, case-insensitive).
    #[arg(long = "label")]
    labels: Vec<String>,
    /// Minimum detection confidence score (0.0..=1.0).
    #[arg(long, default_value_t = 0.35)]
    score_thresh: f32,
    /// Refine each detected bounding box into a polygon mask with Candle SAM.
    #[arg(long)]
    refine_sam: bool,
    /// Tile edge length in pixels.
    #[arg(long, default_value_t = 1024)]
    tile_size: usize,
    /// Tile overlap in pixels.
    #[arg(long, default_value_t = 128)]
    overlap: usize,
    /// Optional area of interest `MIN_X,MIN_Y,MAX_X,MAX_Y`.
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    aoi: Option<String>,
    /// CRS of `--aoi` (defaults to the raster CRS).
    #[arg(long)]
    aoi_crs: Option<String>,
    #[command(flatten)]
    sam: ModelFlags,
    #[command(flatten)]
    raster: RasterFlags,
    #[command(flatten)]
    output: OutputFlags,
}

#[derive(Debug, Args)]
struct InfoArgs {
    /// Input raster path or URL.
    input: String,
    /// Tile size used to estimate the number of tiles.
    #[arg(long, default_value_t = 1024)]
    tile_size: usize,
    /// Tile overlap used to estimate the number of tiles.
    #[arg(long, default_value_t = 128)]
    overlap: usize,
    /// Print machine-readable JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    #[command(subcommand)]
    action: ModelsAction,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// List available model presets across SAM, DINOv2, SegFormer, CLIP, and SigLIP.
    List {
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Download (or verify cache of) a model preset from Hugging Face Hub.
    Download {
        /// Model slug (e.g. mobile-sam, sam-vit-b, dinov2-small, segformer-b0-ade, clip-vit-b-32, siglip-base-224).
        model: String,
    },
    /// Print the local cache path for a model preset (fails if not yet downloaded).
    Path {
        /// Model slug (e.g. mobile-sam, dinov2-small, segformer-b0-ade, clip-vit-b-32, siglip-base-224).
        model: String,
    },
}

#[derive(Debug, Args)]
struct McpArgs {
    /// Default compute device for MCP tool calls (auto, cpu, cuda, metal).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Maximum number of encoded tile embeddings cached in memory.
    #[arg(long, default_value_t = 8)]
    cache_size: usize,
    /// Optional directory confining where MCP tool calls may write output files.
    #[arg(long)]
    output_dir: Option<PathBuf>,
    /// Optional allowed input root directory for local rasters, prompts, and weights (repeatable).
    #[arg(long = "input-dir")]
    input_dirs: Vec<PathBuf>,
    /// Reject remote raster URIs (http://, https://, s3://, gs://, az://).
    #[arg(long)]
    no_remote: bool,
    /// Forbid Hugging Face Hub model downloads (require explicit local model files).
    #[arg(long)]
    offline: bool,
}

#[derive(Debug, Serialize)]
struct RunSummary {
    input: String,
    output: String,
    model: String,
    device: String,
    tiles_processed: usize,
    features_written: usize,
    crs: Option<String>,
}

fn main() -> ExitCode {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|err| err.exit());
    if let Some(warning) = ignored_polygon_flags_warning(&matches) {
        eprintln!("{warning}");
    }
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Builds a warning naming explicit `change-detect` flags that have no effect without `--polygons`.
///
/// Returns `None` for other subcommands, when `--polygons` is set, or when only defaults apply.
fn ignored_polygon_flags_warning(matches: &ArgMatches) -> Option<String> {
    let args = matches.subcommand_matches("change-detect")?;
    if args.contains_id("polygons") {
        return None;
    }
    let ignored: Vec<&str> = [
        ("threshold", "--threshold"),
        ("layer", "--layer"),
        ("simplify", "--simplify"),
        ("sieve", "--sieve"),
        ("min_area", "--min-area"),
        ("eight_connected", "--eight-connected"),
        ("dst_crs", "--dst-crs"),
    ]
    .into_iter()
    .filter(|(id, _)| args.value_source(id) == Some(ValueSource::CommandLine))
    .map(|(_, flag)| flag)
    .collect();
    if ignored.is_empty() {
        return None;
    }
    Some(format!(
        "warning: ignored without --polygons: {}",
        ignored.join(", ")
    ))
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Command::Info(args) => cmd_info(args),
        Command::Models(args) => cmd_models(args),
        Command::Segment(args) => cmd_segment(args),
        Command::AutoMask(args) => cmd_auto_mask(args),
        Command::ChangeDetect(args) => cmd_change_detect(args),
        Command::SemanticSegment(args) => cmd_semantic_segment(args),
        Command::Classify(args) => cmd_classify(args),
        Command::Search(args) => cmd_search(args),
        Command::Detect(args) => cmd_detect(args),
        Command::Mcp(args) => cmd_mcp(args),
    }
}

fn cmd_info(args: InfoArgs) -> Result<(), Box<dyn std::error::Error>> {
    let raster = GeoRaster::open(&args.input)?;
    let info = raster.info();
    let tile_count = TileGrid::new(
        info.width,
        info.height,
        TileGridConfig {
            tile_size: args.tile_size,
            overlap: args.overlap,
        },
    )?
    .windows()
    .len();

    if args.json {
        #[derive(Serialize)]
        struct InfoOut {
            #[serde(flatten)]
            info: geoai::RasterInfo,
            estimated_tiles: usize,
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&InfoOut {
                info,
                estimated_tiles: tile_count,
            })?
        );
    } else {
        println!("Raster:    {}", args.input);
        println!(
            "Size:      {} x {} px ({} band(s), {})",
            info.width, info.height, info.bands, info.data_type
        );
        println!(
            "CRS:       {} ({})",
            info.crs_label,
            info.crs_authority.as_deref().unwrap_or("unknown")
        );
        println!(
            "Bounds:    [{:.6}, {:.6}, {:.6}, {:.6}]",
            info.bounds[0], info.bounds[1], info.bounds[2], info.bounds[3]
        );
        println!("Overviews: {:?}", info.overviews);
        println!(
            "Tiles:     {} (at tile_size={}, overlap={})",
            tile_count, args.tile_size, args.overlap
        );
    }
    Ok(())
}

fn cmd_models(args: ModelsArgs) -> Result<(), Box<dyn std::error::Error>> {
    match args.action {
        ModelsAction::List { json } => {
            if json {
                #[derive(Serialize)]
                struct ModelRow {
                    family: &'static str,
                    slug: &'static str,
                    approx_size_mb: u32,
                    hub_repo: Option<String>,
                    hub_file: Option<&'static str>,
                    cached: bool,
                    local_path: Option<String>,
                    description: &'static str,
                }
                let rows: Vec<ModelRow> = all_presets()
                    .iter()
                    .map(|s| {
                        let cached_path = cached_preset_path(s.slug);
                        ModelRow {
                            family: s.family,
                            slug: s.slug,
                            approx_size_mb: s.approx_size_mb,
                            hub_repo: s.hf_repo.map(|(o, r)| format!("{o}/{r}")),
                            hub_file: s.hf_filename,
                            cached: cached_path.is_some(),
                            local_path: cached_path.map(|p| p.display().to_string()),
                            description: s.description,
                        }
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                for s in all_presets() {
                    let source = match (s.hf_repo, s.hf_filename) {
                        (Some((o, r)), Some(f)) => format!("hf://{o}/{r}/{f}"),
                        _ => "local --weights".into(),
                    };
                    println!(
                        "{:<10} {:<18} {:>5} MB  {:<54} {}",
                        s.family, s.slug, s.approx_size_mb, source, s.description
                    );
                }
            }
            Ok(())
        }
        ModelsAction::Download { model } => {
            let path = download_preset(&model)?;
            println!("{}", path.display());
            Ok(())
        }
        ModelsAction::Path { model } => {
            let spec = find_preset(&model).ok_or_else(|| {
                let valid: Vec<&str> = all_presets().iter().map(|p| p.slug).collect();
                format!("unknown model `{model}` (available: {})", valid.join(", "))
            })?;
            match cached_preset_path(spec.slug) {
                Some(path) => {
                    println!("{}", path.display());
                    Ok(())
                }
                None => Err(format!(
                    "model `{}` is not cached locally; run `geoai models download {}` first",
                    spec.slug, spec.slug
                )
                .into()),
            }
        }
    }
}

fn cmd_mcp(args: McpArgs) -> Result<(), Box<dyn std::error::Error>> {
    // Validate the device flag up front so invalid values fail immediately at startup.
    let _: DevicePreference = args.device.parse()?;
    let config = geoai_mcp::ServerConfig {
        tile_cache_capacity: args.cache_size,
        output_dir: args.output_dir,
        input_dirs: args.input_dirs,
        allow_remote: !args.no_remote,
        offline: args.offline,
    };
    geoai_mcp::serve_stdio(&args.device, config)?;
    Ok(())
}

fn load_sam(flags: &ModelFlags) -> Result<(CandleSam, String), Box<dyn std::error::Error>> {
    let model: SamModel = flags.model.parse()?;
    let pref: DevicePreference = flags.device.parse()?;
    let sam = match &flags.weights {
        Some(path) => CandleSam::from_safetensors_file(model, path, pref)?,
        None => CandleSam::from_hub(model, pref)?,
    };
    let dev_desc = format!("{:?}", sam.device());
    Ok((sam, dev_desc))
}

fn build_read_config(flags: &RasterFlags) -> Result<RasterReadConfig, Box<dyn std::error::Error>> {
    let bands = match &flags.bands {
        Some(s) => Some(parse_bands(s)?),
        None => None,
    };
    Ok(RasterReadConfig {
        bands,
        stretch: flags.stretch.to_core(),
        overview: flags.overview,
    })
}

fn build_vectorize_options(
    flags: &OutputFlags,
) -> Result<VectorizeOptions, Box<dyn std::error::Error>> {
    let dst_crs = match &flags.dst_crs {
        Some(s) => Some(SpatialRef::parse(s)?),
        None => None,
    };
    Ok(VectorizeOptions {
        layer_name: flags.layer.clone(),
        simplify_tolerance: flags.simplify,
        sieve_threshold: flags.sieve,
        min_area_map: flags.min_area,
        eight_connected: flags.eight_connected,
        dst_crs,
        ..Default::default()
    })
}

fn cmd_segment(args: SegmentArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut prompts = Vec::new();
    for raw in &args.points {
        let (x, y) = parse_pair(raw)?;
        prompts.push(Prompt::Point {
            x,
            y,
            foreground: true,
        });
    }
    for raw in &args.bg_points {
        let (x, y) = parse_pair(raw)?;
        prompts.push(Prompt::Point {
            x,
            y,
            foreground: false,
        });
    }
    for raw in &args.boxes {
        let (x0, y0, x1, y1) = parse_quad(raw)?;
        prompts.push(Prompt::Box { x0, y0, x1, y1 });
    }

    let prompt_crs = match &args.prompt_crs {
        Some(s) => Some(SpatialRef::parse(s)?),
        None => None,
    };

    if let Some(ref vec_path) = args.prompts {
        let raster = GeoRaster::open(&args.input)?;
        let raster_crs = raster.crs();
        // Reproject CLI prompts first if prompt_crs was specified, then combine with vector prompts in raster CRS.
        let mut combined = match &prompt_crs {
            Some(crs) => geoai::reproject_prompts(&prompts, crs, &raster_crs)?,
            None => prompts,
        };
        combined.extend(load_prompts_from_vector(
            vec_path,
            &raster_crs,
            prompt_crs.as_ref(),
        )?);
        prompts = combined;
    }

    if prompts.is_empty() {
        return Err("provide at least one --point, --bg-point, --box, or --prompts file".into());
    }

    let mut req = SegmentRequest::new(&args.input, prompts);
    if args.prompts.is_none() {
        req.prompt_crs = prompt_crs;
    }
    req.read = build_read_config(&args.raster)?;
    req.vectorize = build_vectorize_options(&args.output)?;
    req.tile_size = args.tile_size;
    req.best_only = !args.all_masks;
    req.segment = SegmentOptions {
        multimask_output: true,
        mask_threshold: args.mask_threshold,
        ..Default::default()
    };

    let (out, model_label, device_str) = match (&args.model.onnx_encoder, &args.model.onnx_decoder)
    {
        (Some(enc), Some(dec)) => {
            if args.model.weights.is_some() {
                return Err(
                    "`--weights` cannot be combined with `--onnx-encoder`/`--onnx-decoder`".into(),
                );
            }
            #[cfg(feature = "ort")]
            {
                let mut ort_sam =
                    geoai::ort::OrtSam::from_files(enc, dec, geoai::ort::OrtSamConfig::default())?;
                let out = segment_raster(&mut ort_sam, &req)?;
                (
                    out,
                    format!("onnx:{}", enc.display()),
                    "OnnxRuntime".to_string(),
                )
            }
            #[cfg(not(feature = "ort"))]
            {
                let _ = (enc, dec);
                return Err(
                        "ONNX SAM requires the `ort` feature; rebuild with `cargo build -p geoai-cli --features ort`"
                            .into(),
                    );
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err("provide both --onnx-encoder and --onnx-decoder together".into());
        }
        (None, None) => {
            let (mut sam, dev) = load_sam(&args.model)?;
            let slug = sam.model().slug().to_string();
            let out = segment_raster(&mut sam, &req)?;
            (out, slug, dev)
        }
    };
    out.write_output(&args.output.output)?;

    let (count, crs) = output_metadata(&out, &args.output.output);
    print_summary(
        &args.input,
        &args.output.output,
        &model_label,
        &device_str,
        out.tile_count,
        count,
        crs,
        args.output.json,
    )
}

fn cmd_auto_mask(args: AutoMaskArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut req = AutoMaskRequest::new(&args.input);
    req.aoi = match &args.aoi {
        Some(s) => Some(parse_quad(s)?),
        None => None,
    };
    req.aoi_crs = match &args.aoi_crs {
        Some(s) => Some(SpatialRef::parse(s)?),
        None => None,
    };
    req.read = build_read_config(&args.raster)?;
    req.tile_grid = TileGridConfig {
        tile_size: args.tile_size,
        overlap: args.overlap,
    };
    req.auto_mask = AutoMaskConfig {
        points_per_side: args.points_per_side,
        pred_iou_thresh: args.pred_iou_thresh,
        stability_score_thresh: args.stability_thresh,
        box_nms_thresh: args.box_nms_thresh,
        min_mask_region_area: args.min_area_px,
        ..Default::default()
    };
    req.vectorize = build_vectorize_options(&args.output)?;
    req.drop_border_margin = args.drop_border;

    let (out, model_label, device_str) = match (&args.model.onnx_encoder, &args.model.onnx_decoder)
    {
        (Some(enc), Some(dec)) => {
            if args.model.weights.is_some() {
                return Err(
                    "`--weights` cannot be combined with `--onnx-encoder`/`--onnx-decoder`".into(),
                );
            }
            #[cfg(feature = "ort")]
            {
                let mut ort_sam =
                    geoai::ort::OrtSam::from_files(enc, dec, geoai::ort::OrtSamConfig::default())?;
                let out = auto_mask_raster(&mut ort_sam, &req)?;
                (
                    out,
                    format!("onnx:{}", enc.display()),
                    "OnnxRuntime".to_string(),
                )
            }
            #[cfg(not(feature = "ort"))]
            {
                let _ = (enc, dec);
                return Err(
                        "ONNX SAM requires the `ort` feature; rebuild with `cargo build -p geoai-cli --features ort`"
                            .into(),
                    );
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err("provide both --onnx-encoder and --onnx-decoder together".into());
        }
        (None, None) => {
            let (mut sam, dev) = load_sam(&args.model)?;
            let slug = sam.model().slug().to_string();
            let out = auto_mask_raster(&mut sam, &req)?;
            (out, slug, dev)
        }
    };
    out.write_output(&args.output.output)?;

    let (count, crs) = output_metadata(&out, &args.output.output);
    print_summary(
        &args.input,
        &args.output.output,
        &model_label,
        &device_str,
        out.tile_count,
        count,
        crs,
        args.output.json,
    )
}

fn output_metadata(out: &geoai::PipelineOutput, output_path: &str) -> (usize, Option<String>) {
    let lower = output_path.to_ascii_lowercase();
    if lower.ends_with(".tif") || lower.ends_with(".tiff") {
        (out.masks.len(), out.raster_crs.authority_code())
    } else {
        (
            out.layer.features.len(),
            out.layer.crs_epsg().map(|e| format!("EPSG:{e}")),
        )
    }
}

fn cmd_change_detect(args: ChangeDetectArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model: DinoV2Model = args.model.parse()?;
    let device: DevicePreference = args.device.parse()?;
    let mut embedder = match args.weights {
        Some(ref path) => CandleDinoV2::from_safetensors_file(model, path, device)?,
        None => CandleDinoV2::from_hub(model, device)?,
    };

    let mut req = ChangeDetectRequest::new(&args.before, &args.after);
    req.aoi = args.aoi.as_deref().map(parse_quad).transpose()?;
    req.aoi_crs = args.aoi_crs.as_deref().map(SpatialRef::parse).transpose()?;
    req.read = RasterReadConfig {
        bands: args.raster.bands.as_deref().map(parse_bands).transpose()?,
        stretch: args.raster.stretch.to_core(),
        overview: args.raster.overview,
    };
    req.tile_grid = TileGridConfig {
        tile_size: args.tile_size,
        overlap: args.overlap,
    };
    req.vectorize = build_vectorize_options(&args.output)?;
    if args.polygons.is_some() {
        req.threshold = Some(args.threshold);
    }

    let out = change_detect_rasters(&mut embedder, &req)?;
    out.write_change_raster(&args.output.output)?;
    let poly_count = if let Some(ref poly_path) = args.polygons {
        out.write_polygons(poly_path)?;
        out.layer.as_ref().map_or(0, |l| l.features.len())
    } else {
        0
    };
    let polygon_crs = out
        .layer
        .as_ref()
        .and_then(|l| l.crs_epsg().map(|e| format!("EPSG:{e}")));

    if args.output.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "before": args.before,
                "after": args.after,
                "output": args.output.output,
                "polygons": args.polygons,
                "polygon_count": poly_count,
                "polygon_crs": polygon_crs,
                "model": model.slug(),
                "device": format!("{:?}", embedder.device()),
                "tiles_processed": out.tile_count,
                "mean_change": out.mean_change,
                "max_change": out.max_change,
            }))?
        );
    } else {
        println!(
            "Wrote change map {} ({}x{}, mean={:.3}, max={:.3}, {} tile(s), model={})",
            args.output.output,
            out.width,
            out.height,
            out.mean_change,
            out.max_change,
            out.tile_count,
            model.slug()
        );
        if let Some(ref poly_path) = args.polygons {
            println!("Wrote {poly_count} change polygon(s) to {poly_path}");
        }
    }
    Ok(())
}

fn cmd_semantic_segment(args: SemanticSegmentArgs) -> Result<(), Box<dyn std::error::Error>> {
    let lower_out = args.output.output.to_ascii_lowercase();
    let is_raster_out = lower_out.ends_with(".tif") || lower_out.ends_with(".tiff");

    let mut req = SemanticSegmentRequest::new(&args.input);
    req.aoi = args.aoi.as_deref().map(parse_quad).transpose()?;
    req.aoi_crs = args.aoi_crs.as_deref().map(SpatialRef::parse).transpose()?;
    req.polygonize = !is_raster_out;
    req.read = RasterReadConfig {
        bands: args.raster.bands.as_deref().map(parse_bands).transpose()?,
        stretch: args.raster.stretch.to_core(),
        overview: args.raster.overview,
    };
    req.tile_grid = TileGridConfig {
        tile_size: args.tile_size,
        overlap: args.overlap,
    };
    req.background_class = args.background_class;
    req.vectorize = VectorizeOptions {
        layer_name: args.output.layer.clone(),
        simplify_tolerance: args.output.simplify,
        sieve_threshold: args.output.sieve,
        min_area_map: args.output.min_area,
        eight_connected: args.output.eight_connected,
        dst_crs: args
            .output
            .dst_crs
            .as_deref()
            .map(SpatialRef::parse)
            .transpose()?,
        ..VectorizeOptions::default()
    };

    let (out, model_label, dev_str) = if let Some(ref onnx_path) = args.onnx {
        if args.weights.is_some()
            || args.model.is_some()
            || args.config.is_some()
            || args.repo.is_some()
        {
            return Err(
                "--onnx cannot be combined with Candle SegFormer flags (--repo, --weights, --model, --config)"
                    .into(),
            );
        }
        #[cfg(feature = "ort")]
        {
            let mut seg = geoai::ort::OrtSemanticSegmenter::from_file(onnx_path)?;
            if req.background_class.is_none() {
                req.background_class = seg
                    .metadata()
                    .has_background_class
                    .and_then(|b| b.then_some(0));
            }
            let out = semantic_segment_raster(&mut seg, &req)?;
            (
                out,
                format!("onnx:{}", onnx_path.display()),
                "OnnxRuntime".to_string(),
            )
        }
        #[cfg(not(feature = "ort"))]
        {
            let _ = onnx_path;
            return Err(
                "ONNX semantic segmentation requires the `ort` feature; rebuild with `cargo build -p geoai-cli --features ort`"
                    .into(),
            );
        }
    } else {
        let device: DevicePreference = args.device.parse()?;
        if args.repo.is_some() && args.weights.is_some() {
            return Err("`--repo` cannot be combined with local `--weights`".into());
        }
        let (mut segmenter, model_label) = if let Some(ref weights_path) = args.weights {
            let seg = if let Some(ref cfg_path) = args.config {
                if args.model.is_some() {
                    return Err(
                        "--model cannot be combined with --config (config.json defines the architecture)"
                            .into(),
                    );
                }
                CandleSegFormer::from_files(weights_path, cfg_path, device)?
            } else {
                let preset_name = args.model.as_deref().unwrap_or("segformer-b0");
                let preset: SegFormerModel = preset_name.parse()?;
                CandleSegFormer::from_preset_file(
                    preset,
                    args.num_classes,
                    Vec::new(),
                    weights_path,
                    device,
                )?
            };
            (
                seg,
                args.model
                    .clone()
                    .unwrap_or_else(|| weights_path.display().to_string()),
            )
        } else {
            if args.model.is_some() {
                return Err(
                    "--model presets apply only with local --weights; pass --repo <owner/repo> for Hugging Face Hub models"
                        .into(),
                );
            }
            if args.config.is_some() {
                return Err("--config requires --weights".into());
            }
            let repo = args
                .repo
                .as_deref()
                .unwrap_or("nvidia/segformer-b0-finetuned-ade-512-512");
            let seg = CandleSegFormer::from_hf_repo(repo, device)?;
            (seg, repo.to_string())
        };
        let dev_str = format!("{:?}", segmenter.device());
        let out = semantic_segment_raster(&mut segmenter, &req)?;
        (out, model_label, dev_str)
    };
    out.write_output(&args.output.output)?;

    let features_written = if is_raster_out {
        0
    } else {
        out.layer.features.len()
    };
    if args.output.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "input": args.input,
                "output": args.output.output,
                "model": model_label,
                "device": dev_str,
                "tiles_processed": out.tile_count,
                "classes_found": out.class_histogram.len(),
                "features_written": features_written,
            }))?
        );
    } else if is_raster_out {
        println!(
            "Wrote semantic class GeoTIFF to {} ({} class(es), {} tile(s), model={})",
            args.output.output,
            out.class_histogram.len(),
            out.tile_count,
            model_label
        );
    } else {
        println!(
            "Wrote semantic segmentation to {} ({} class(es), {} polygon(s), {} tile(s), model={})",
            args.output.output,
            out.class_histogram.len(),
            features_written,
            out.tile_count,
            model_label
        );
    }
    Ok(())
}

fn cmd_classify(args: ClassifyArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model: ZeroShotModel = args.model.parse()?;
    let device: DevicePreference = args.device.parse()?;
    let mut req = ClassifyRequest::new(&args.input, args.labels);
    req.aoi = args.aoi.as_deref().map(parse_quad).transpose()?;
    req.aoi_crs = args.aoi_crs.as_deref().map(SpatialRef::parse).transpose()?;
    req.read = RasterReadConfig {
        bands: args.raster.bands.as_deref().map(parse_bands).transpose()?,
        stretch: args.raster.stretch.to_core(),
        overview: args.raster.overview,
    };
    req.max_size = args.max_size;

    let (out, dev_str) = match model {
        ZeroShotModel::ClipVitBasePatch32 => {
            let mut clip = match (&args.weights, &args.tokenizer) {
                (Some(w), Some(t)) => CandleClip::from_files(w, t, device)?,
                (None, None) => CandleClip::from_hub(device)?,
                _ => {
                    return Err(
                        "provide both --weights and --tokenizer together, or neither to use Hub"
                            .into(),
                    );
                }
            };
            let d = format!("{:?}", clip.device());
            (classify_raster(&mut clip, &req)?, d)
        }
        ZeroShotModel::SigLipBasePatch16_224 => {
            let mut siglip = match (&args.weights, &args.tokenizer) {
                (Some(w), Some(t)) => CandleSigLip::from_files(w, t, device)?,
                (None, None) => CandleSigLip::from_hub(device)?,
                _ => {
                    return Err(
                        "provide both --weights and --tokenizer together, or neither to use Hub"
                            .into(),
                    );
                }
            };
            let d = format!("{:?}", siglip.device());
            (classify_raster(&mut siglip, &req)?, d)
        }
    };

    if args.json {
        let scores_json: Vec<serde_json::Value> = out
            .scores
            .iter()
            .map(|s| {
                serde_json::json!({
                    "label": s.label,
                    "score": s.score,
                    "logit": s.logit,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "input": args.input,
                "model": model.slug(),
                "device": dev_str,
                "scores": scores_json,
            }))?
        );
    } else {
        println!("Zero-shot classification ({}, {dev_str}):", model.slug());
        for s in &out.scores {
            println!("  {:>6.2}%  {}", s.score * 100.0, s.label);
        }
    }
    Ok(())
}

fn cmd_search(args: SearchArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model: ZeroShotModel = args.model.parse()?;
    let device: DevicePreference = args.device.parse()?;
    let mut req = SearchRequest::new(&args.input, &args.query);
    req.aoi = args.aoi.as_deref().map(parse_quad).transpose()?;
    req.aoi_crs = args.aoi_crs.as_deref().map(SpatialRef::parse).transpose()?;
    req.read = RasterReadConfig {
        bands: args.raster.bands.as_deref().map(parse_bands).transpose()?,
        stretch: args.raster.stretch.to_core(),
        overview: args.raster.overview,
    };
    req.tile_grid = TileGridConfig {
        tile_size: args.tile_size,
        overlap: args.overlap,
    };
    req.top_k = args.top_k;
    req.min_score = args.min_score;
    req.batch_size = args.batch_size;
    req.layer_name = args.layer;
    req.dst_crs = args.dst_crs.as_deref().map(SpatialRef::parse).transpose()?;

    let (out, dev_str) = match model {
        ZeroShotModel::ClipVitBasePatch32 => {
            let mut clip = match (&args.weights, &args.tokenizer) {
                (Some(w), Some(t)) => CandleClip::from_files(w, t, device)?,
                (None, None) => CandleClip::from_hub(device)?,
                _ => {
                    return Err(
                        "provide both --weights and --tokenizer together, or neither to use Hub"
                            .into(),
                    );
                }
            };
            let d = format!("{:?}", clip.device());
            (search_raster(&mut clip, &req)?, d)
        }
        ZeroShotModel::SigLipBasePatch16_224 => {
            let mut siglip = match (&args.weights, &args.tokenizer) {
                (Some(w), Some(t)) => CandleSigLip::from_files(w, t, device)?,
                (None, None) => CandleSigLip::from_hub(device)?,
                _ => {
                    return Err(
                        "provide both --weights and --tokenizer together, or neither to use Hub"
                            .into(),
                    );
                }
            };
            let d = format!("{:?}", siglip.device());
            (search_raster(&mut siglip, &req)?, d)
        }
    };

    if let Some(ref out_path) = args.output {
        out.write_vector(out_path)?;
    }

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "input": args.input,
                "query": out.query,
                "model": model.slug(),
                "device": dev_str,
                "tiles_processed": out.tile_count,
                "output": args.output,
                "hits": out.hits,
            }))?
        );
    } else {
        println!(
            "Visual search for {:?} ({}, {dev_str}, {} tile(s) scored):",
            out.query,
            model.slug(),
            out.tile_count
        );
        for hit in &out.hits {
            println!(
                "  #{:<2}  score={:>7.3}  tile={}  bounds=[{:.4}, {:.4}, {:.4}, {:.4}]",
                hit.rank,
                hit.score,
                hit.tile_idx,
                hit.bounds.0,
                hit.bounds.1,
                hit.bounds.2,
                hit.bounds.3
            );
        }
        if let Some(ref out_path) = args.output {
            println!("Wrote {} footprint(s) to {out_path}", out.hits.len());
        }
    }
    Ok(())
}

#[cfg(feature = "ort")]
fn cmd_detect(args: DetectArgs) -> Result<(), Box<dyn std::error::Error>> {
    use geoai::core::{Detector, GeoTransform, Mask};
    use geoai::ort::{DetectAndSegmentOptions, OrtDetector, detect_and_segment};

    if args.sam.onnx_encoder.is_some() || args.sam.onnx_decoder.is_some() {
        return Err(
            "--onnx-encoder and --onnx-decoder are not supported by `geoai detect` (use Candle SAM flags with --refine-sam)"
                .into(),
        );
    }

    let mut raster = GeoRaster::open(&args.input)?;
    let crs = raster.crs();
    let mut read_cfg = build_read_config(&args.raster)?;
    let vec_opts = build_vectorize_options(&args.output)?;
    let aoi = args.aoi.as_deref().map(parse_quad).transpose()?;
    let aoi_crs = args.aoi_crs.as_deref().map(SpatialRef::parse).transpose()?;
    let (level_w, level_h, level_gt) = raster.level_geometry(read_cfg.overview)?;
    let grid_cfg = TileGridConfig {
        tile_size: args.tile_size,
        overlap: args.overlap,
    };
    let grid =
        match geoai::resolve_aoi_window(&raster, &crs, aoi, aoi_crs.as_ref(), read_cfg.overview)? {
            Some(aoi_win) => TileGrid::for_window(aoi_win, grid_cfg)?,
            None => TileGrid::new(level_w, level_h, grid_cfg)?,
        };

    let mut detector = OrtDetector::from_file(&args.onnx)?;
    let mut sam_opt = if args.refine_sam {
        Some(load_sam(&args.sam)?.0)
    } else {
        None
    };

    let windows = grid.windows();
    if windows.len() > 1 {
        read_cfg.stretch = Some(raster.resolve_global_stretch(&read_cfg)?);
    }

    // Store tight bounding-box-cropped masks paired with class metadata, map bounds, and
    // tile index so memory stays proportional to object area and cross-tile overlap
    // duplicates are pruned per class without suppressing same-tile detections.
    struct DetectCandidate {
        mask: Mask,
        gt: GeoTransform,
        bounds: (f64, f64, f64, f64),
        tile_idx: usize,
        class_id: usize,
        label: String,
    }

    let mut candidates: Vec<DetectCandidate> = Vec::new();
    let mut tile_count = 0usize;
    for (tile_idx, win) in windows.iter().enumerate() {
        let (tile, valid) = raster.read_tile(*win, &read_cfg)?;
        if !valid.iter().any(|&v| v) {
            continue;
        }
        let tile_gt = level_gt.sub_transform(win.col_off, win.row_off);
        tile_count += 1;
        if let Some(ref mut sam) = sam_opt {
            let opts = DetectAndSegmentOptions {
                text_prompt: args.text_prompt.clone(),
                score_threshold: args.score_thresh,
                allowed_labels: args.labels.clone(),
                ..DetectAndSegmentOptions::default()
            };
            let refined = detect_and_segment(&mut detector, sam, &tile, &opts)?;
            for mut item in refined {
                item.mask.apply_valid_mask(&valid)?;
                if let Some(bbox) = item.mask.bbox() {
                    let tight_gt = tile_gt.sub_transform(bbox.col_min, bbox.row_min);
                    let tight_mask = Mask::new(
                        bbox.width(),
                        bbox.height(),
                        item.mask.crop(bbox),
                        item.mask.score(),
                    )?;
                    let bounds = tight_gt.bounds(bbox.width(), bbox.height());
                    candidates.push(DetectCandidate {
                        mask: tight_mask,
                        gt: tight_gt,
                        bounds,
                        tile_idx,
                        class_id: item.detection.class_id,
                        label: item.detection.label,
                    });
                }
            }
        } else {
            let mut dets =
                detector.detect(&tile, args.text_prompt.as_deref(), args.score_thresh)?;
            if !args.labels.is_empty() {
                dets.retain(|d| args.labels.iter().any(|l| l.eq_ignore_ascii_case(&d.label)));
            }
            let w = tile.width();
            let h = tile.height();
            for det in dets {
                let x0 = det.bbox.col_min.min(w);
                let y0 = det.bbox.row_min.min(h);
                let x1 = det.bbox.col_max.min(w);
                let y1 = det.bbox.row_max.min(h);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let bw = x1 - x0;
                let bh = y1 - y0;
                let mut data = Vec::with_capacity(bw * bh);
                for r in y0..y1 {
                    let row_start = r * w;
                    for c in x0..x1 {
                        data.push(valid[row_start + c]);
                    }
                }
                let mask = Mask::new(bw, bh, data, det.score)?;
                if let Some(bbox) = mask.bbox() {
                    let box_gt = tile_gt.sub_transform(x0 + bbox.col_min, y0 + bbox.row_min);
                    let tight_mask =
                        Mask::new(bbox.width(), bbox.height(), mask.crop(bbox), mask.score())?;
                    let bounds = box_gt.bounds(bbox.width(), bbox.height());
                    candidates.push(DetectCandidate {
                        mask: tight_mask,
                        gt: box_gt,
                        bounds,
                        tile_idx,
                        class_id: det.class_id,
                        label: det.label,
                    });
                }
            }
        }
    }

    // Greedy class-aware cross-tile box-IoU deduplication (highest score wins, NaN last).
    candidates.sort_by(
        |a, b| match (a.mask.score().is_nan(), b.mask.score().is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b.mask.score().total_cmp(&a.mask.score()),
        },
    );
    let iou_thresh = vec_opts.cross_tile_iou_thresh;
    let mut kept: Vec<DetectCandidate> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let duplicate = kept.iter().any(|existing| {
            if cand.tile_idx == existing.tile_idx || cand.class_id != existing.class_id {
                return false;
            }
            let (ax0, ay0, ax1, ay1) = cand.bounds;
            let (bx0, by0, bx1, by1) = existing.bounds;
            let ix0 = ax0.max(bx0);
            let iy0 = ay0.max(by0);
            let ix1 = ax1.min(bx1);
            let iy1 = ay1.min(by1);
            if ix1 <= ix0 || iy1 <= iy0 {
                return false;
            }
            let inter = (ix1 - ix0) * (iy1 - iy0);
            let area_a = (ax1 - ax0).max(0.0) * (ay1 - ay0).max(0.0);
            let area_b = (bx1 - bx0).max(0.0) * (by1 - by0).max(0.0);
            let union = area_a + area_b - inter;
            union > 0.0 && (inter / union) >= iou_thresh
        });
        if !duplicate {
            kept.push(cand);
        }
    }

    // Polygonize deduplicated detections preserving `class_id` and `label` while keeping
    // `layer` and `masks` 1-to-1 without suppressing overlapping same-tile detections.
    let det_items: Vec<(Mask, GeoTransform, usize, String)> = kept
        .into_iter()
        .map(|item| (item.mask, item.gt, item.class_id, item.label))
        .collect();
    let (layer, cropped_masks) = geoai::detections_to_layer_and_masks(&det_items, &crs, &vec_opts)?;

    let out = geoai::PipelineOutput {
        layer,
        masks: cropped_masks,
        tile_count,
        raster_info: raster.info(),
        level_size: (level_w, level_h),
        level_transform: level_gt,
        raster_crs: crs,
    };
    out.write_output(&args.output.output)?;

    let (count, crs_str) = output_metadata(&out, &args.output.output);
    print_summary(
        &args.input,
        &args.output.output,
        &format!("onnx:{}", args.onnx.display()),
        "OnnxRuntime",
        out.tile_count,
        count,
        crs_str,
        args.output.json,
    )
}

#[cfg(not(feature = "ort"))]
fn cmd_detect(_args: DetectArgs) -> Result<(), Box<dyn std::error::Error>> {
    Err(
        "ONNX object detection (`geoai detect`) requires the `ort` feature; rebuild with `cargo build -p geoai-cli --features ort`"
            .into(),
    )
}

#[allow(clippy::too_many_arguments)]
fn print_summary(
    input: &str,
    output: &str,
    model: &str,
    device: &str,
    tiles_processed: usize,
    features_written: usize,
    crs: Option<String>,
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if json {
        let summary = RunSummary {
            input: input.to_string(),
            output: output.to_string(),
            model: model.to_string(),
            device: device.to_string(),
            tiles_processed,
            features_written,
            crs,
        };
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Wrote {features_written} feature(s) to {output} ({tiles_processed} tile(s), model={model}, device={device})"
        );
    }
    Ok(())
}

fn parse_pair(s: &str) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 2 {
        return Err(format!("expected 'X,Y', got '{s}'").into());
    }
    Ok((parts[0].trim().parse()?, parts[1].trim().parse()?))
}

fn parse_quad(s: &str) -> Result<(f64, f64, f64, f64), Box<dyn std::error::Error>> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("expected 'X0,Y0,X1,Y1', got '{s}'").into());
    }
    Ok((
        parts[0].trim().parse()?,
        parts[1].trim().parse()?,
        parts[2].trim().parse()?,
        parts[3].trim().parse()?,
    ))
}

fn parse_bands(s: &str) -> Result<[usize; 3], Box<dyn std::error::Error>> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("expected 3 comma-separated 1-based band indices, got '{s}'").into());
    }
    Ok([
        parts[0].trim().parse()?,
        parts[1].trim().parse()?,
        parts[2].trim().parse()?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_helpers() {
        assert_eq!(parse_pair("-122.25, 37.87").unwrap(), (-122.25, 37.87));
        assert_eq!(parse_quad("1,2,3,4").unwrap(), (1.0, 2.0, 3.0, 4.0));
        assert_eq!(parse_bands("4,1,2").unwrap(), [4, 1, 2]);
        assert!(parse_pair("1,2,3").is_err());
        assert!(parse_bands("1,2").is_err());
    }

    #[test]
    fn clap_parses_segment_and_auto_mask() {
        let cli = Cli::try_parse_from([
            "geoai",
            "segment",
            "https://example.com/cog.tif",
            "--point",
            "-122.25,37.87",
            "--prompt-crs",
            "EPSG:4326",
            "-o",
            "out.gpkg",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Segment(_)));

        let cli = Cli::try_parse_from([
            "geoai",
            "auto-mask",
            "scene.tif",
            "--tile-size",
            "512",
            "--overlap",
            "64",
            "-o",
            "masks.geojson",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::AutoMask(_)));

        let cli = Cli::try_parse_from(["geoai", "models", "path", "mobile-sam"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Models(ModelsArgs {
                action: ModelsAction::Path { .. }
            })
        ));

        let cli =
            Cli::try_parse_from(["geoai", "mcp", "--device", "cpu", "--cache-size", "4"]).unwrap();
        assert!(matches!(cli.command, Command::Mcp(_)));

        let cli = Cli::try_parse_from([
            "geoai",
            "semantic-segment",
            "scene.tif",
            "-o",
            "classes.tif",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::SemanticSegment(_)));

        let cli = Cli::try_parse_from([
            "geoai",
            "classify",
            "scene.tif",
            "--label",
            "buildings",
            "--label",
            "forest",
            "--aoi",
            "-122.3,37.8,-122.2,37.9",
            "--aoi-crs",
            "EPSG:4326",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Classify(_)));

        let cli = Cli::try_parse_from([
            "geoai",
            "search",
            "scene.tif",
            "--query",
            "solar panels",
            "--top-k",
            "5",
            "--aoi",
            "-122.3,37.8,-122.2,37.9",
            "--aoi-crs",
            "EPSG:4326",
            "-o",
            "hits.geojson",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Search(_)));

        let cli = Cli::try_parse_from([
            "geoai",
            "mcp",
            "--input-dir",
            "/data",
            "--no-remote",
            "--offline",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Mcp(_)));
    }

    #[test]
    fn change_detect_flags_reach_vectorize_options() {
        let parse = |extra: &[&str]| {
            let base = ["geoai", "change-detect", "a.tif", "b.tif", "-o", "c.tif"];
            let cli = Cli::try_parse_from(base.iter().chain(extra)).unwrap();
            let Command::ChangeDetect(args) = cli.command else {
                panic!("expected change-detect");
            };
            args
        };

        // `change-detect` keeps its own default layer name, and an explicit value always wins.
        let args = parse(&[]);
        assert_eq!(args.output.output, "c.tif");
        let opts = build_vectorize_options(&args.output).unwrap();
        assert_eq!(opts.layer_name, "changes");
        let args = parse(&["--layer", "masks"]);
        let opts = build_vectorize_options(&args.output).unwrap();
        assert_eq!(opts.layer_name, "masks");

        let args = parse(&[
            "--polygons",
            "changes.geojson",
            "--simplify",
            "1.5",
            "--sieve",
            "16",
            "--min-area",
            "25.0",
            "--eight-connected",
            "--dst-crs",
            "EPSG:4326",
            "--json",
        ]);
        assert_eq!(args.polygons.as_deref(), Some("changes.geojson"));
        assert!(args.output.json);
        let opts = build_vectorize_options(&args.output).unwrap();
        assert_eq!(opts.simplify_tolerance, Some(1.5));
        assert_eq!(opts.sieve_threshold, 16);
        assert_eq!(opts.min_area_map, Some(25.0));
        assert!(opts.eight_connected);
        assert!(opts.dst_crs.is_some());
    }

    #[test]
    fn change_detect_warns_about_flags_ignored_without_polygons() {
        let warning = |extra: &[&str]| {
            let base = ["geoai", "change-detect", "a.tif", "b.tif", "-o", "c.tif"];
            let matches = Cli::command()
                .try_get_matches_from(base.iter().chain(extra))
                .unwrap();
            ignored_polygon_flags_warning(&matches)
        };
        let all = [
            "--threshold",
            "0.35",
            "--layer",
            "changes",
            "--simplify",
            "1.5",
            "--sieve",
            "0",
            "--min-area",
            "25.0",
            "--eight-connected",
            "--dst-crs",
            "EPSG:4326",
        ];

        // Defaults and flags that apply to the GeoTIFF never warn.
        assert_eq!(warning(&[]), None);
        assert_eq!(warning(&["--json", "--tile-size", "256"]), None);
        // Explicit values warn even when they equal the default.
        assert_eq!(
            warning(&all).as_deref(),
            Some(
                "warning: ignored without --polygons: --threshold, --layer, --simplify, --sieve, \
                 --min-area, --eight-connected, --dst-crs"
            )
        );
        assert_eq!(
            warning(&["--dst-crs", "EPSG:4326"]).as_deref(),
            Some("warning: ignored without --polygons: --dst-crs")
        );
        let with_polygons: Vec<&str> = all.into_iter().chain(["--polygons", "p.gpkg"]).collect();
        assert_eq!(warning(&with_polygons), None);

        let matches = Cli::command()
            .try_get_matches_from([
                "geoai", "detect", "a.tif", "--onnx", "d.onnx", "-o", "d.gpkg", "--layer", "x",
            ])
            .unwrap();
        assert_eq!(ignored_polygon_flags_warning(&matches), None);
    }

    #[test]
    fn detect_parses_aoi_and_keeps_masks_layer() {
        let cli = Cli::try_parse_from([
            "geoai",
            "detect",
            "scene.tif",
            "--onnx",
            "det.onnx",
            "--aoi",
            "-122.3,37.8,-122.2,37.9",
            "--aoi-crs",
            "EPSG:4326",
            "-o",
            "dets.geojson",
        ])
        .unwrap();
        let Command::Detect(args) = cli.command else {
            panic!("expected detect");
        };
        assert_eq!(
            parse_quad(args.aoi.as_deref().unwrap()).unwrap(),
            (-122.3, 37.8, -122.2, 37.9)
        );
        assert_eq!(args.aoi_crs.as_deref(), Some("EPSG:4326"));
        assert_eq!(args.output.layer, "masks");
    }
}
