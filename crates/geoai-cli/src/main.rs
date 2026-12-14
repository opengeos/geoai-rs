use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use geoai::candle::{
    CandleClip, CandleDinoV2, CandleSam, CandleSegFormer, CandleSigLip, DevicePreference,
    DinoV2Model, SamModel, SegFormerModel, ZeroShotModel, cached_model_path, download_model,
};
use geoai::core::{AutoMaskConfig, BandStretch, Prompt, SegmentOptions, TileGrid, TileGridConfig};
use geoai::{
    AutoMaskRequest, ChangeDetectRequest, ClassifyRequest, GeoRaster, RasterReadConfig,
    SegmentRequest, SemanticSegmentRequest, SpatialRef, VectorizeOptions, auto_mask_raster,
    change_detect_rasters, classify_raster, load_prompts_from_vector, segment_raster,
    semantic_segment_raster,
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
    /// Output Float32 GeoTIFF path for continuous cosine-distance change intensity.
    #[arg(short, long)]
    output: String,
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
    /// Print machine-readable JSON summary.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    raster: RasterFlags,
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
    /// Print machine-readable JSON output.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    raster: RasterFlags,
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
    /// List available SAM model presets.
    List {
        /// Print machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Download (or verify cache of) a model preset from Hugging Face Hub.
    Download {
        /// Model slug (mobile-sam or sam-vit-b).
        model: String,
    },
    /// Print the local cache path for a model preset (fails if not yet downloaded).
    Path {
        /// Model slug (mobile-sam or sam-vit-b).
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
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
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
                    slug: &'static str,
                    approx_size_mb: u32,
                    hub_repo: Option<String>,
                    hub_file: Option<&'static str>,
                    description: &'static str,
                }
                let rows: Vec<ModelRow> = SamModel::all()
                    .iter()
                    .map(|m| {
                        let s = m.spec();
                        ModelRow {
                            slug: s.slug,
                            approx_size_mb: s.approx_size_mb,
                            hub_repo: s.hf_repo.map(|(o, r)| format!("{o}/{r}")),
                            hub_file: s.hf_filename,
                            description: s.description,
                        }
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                for model in SamModel::all() {
                    let s = model.spec();
                    let source = match (s.hf_repo, s.hf_filename) {
                        (Some((o, r)), Some(f)) => format!("hf://{o}/{r}/{f}"),
                        _ => "local --weights".into(),
                    };
                    println!(
                        "{:<12} {:>5} MB  {:<48} {}",
                        s.slug, s.approx_size_mb, source, s.description
                    );
                }
            }
            Ok(())
        }
        ModelsAction::Download { model } => {
            let parsed: SamModel = model.parse()?;
            let path = download_model(parsed)?;
            println!("{}", path.display());
            Ok(())
        }
        ModelsAction::Path { model } => {
            let parsed: SamModel = model.parse()?;
            match cached_model_path(parsed) {
                Some(path) => {
                    println!("{}", path.display());
                    Ok(())
                }
                None => Err(format!(
                    "model `{}` is not cached locally; run `geoai models download {}` first",
                    parsed.slug(),
                    parsed.slug()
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

    let (mut sam, device_str) = load_sam(&args.model)?;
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

    let out = segment_raster(&mut sam, &req)?;
    out.write_output(&args.output.output)?;

    let (count, crs) = output_metadata(&out, &args.output.output);
    print_summary(
        &args.input,
        &args.output.output,
        sam.model().slug(),
        &device_str,
        out.tile_count,
        count,
        crs,
        args.output.json,
    )
}

fn cmd_auto_mask(args: AutoMaskArgs) -> Result<(), Box<dyn std::error::Error>> {
    let (mut sam, device_str) = load_sam(&args.model)?;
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

    let out = auto_mask_raster(&mut sam, &req)?;
    out.write_output(&args.output.output)?;

    let (count, crs) = output_metadata(&out, &args.output.output);
    print_summary(
        &args.input,
        &args.output.output,
        sam.model().slug(),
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
    req.read = RasterReadConfig {
        bands: args.raster.bands.as_deref().map(parse_bands).transpose()?,
        stretch: args.raster.stretch.to_core(),
        overview: args.raster.overview,
    };
    req.tile_grid = TileGridConfig {
        tile_size: args.tile_size,
        overlap: args.overlap,
    };
    if args.polygons.is_some() {
        req.threshold = Some(args.threshold);
    }

    let out = change_detect_rasters(&mut embedder, &req)?;
    out.write_change_raster(&args.output)?;
    let poly_count = if let Some(ref poly_path) = args.polygons {
        out.write_polygons(poly_path)?;
        out.layer.as_ref().map_or(0, |l| l.features.len())
    } else {
        0
    };

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "before": args.before,
                "after": args.after,
                "output": args.output,
                "polygons": args.polygons,
                "polygon_count": poly_count,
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
            args.output,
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
    let device: DevicePreference = args.device.parse()?;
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

    let lower_out = args.output.output.to_ascii_lowercase();
    let is_raster_out = lower_out.ends_with(".tif") || lower_out.ends_with(".tiff");

    let mut req = SemanticSegmentRequest::new(&args.input);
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

    let out = semantic_segment_raster(&mut segmenter, &req)?;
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
                "device": format!("{:?}", segmenter.device()),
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
            "change-detect",
            "before.tif",
            "after.tif",
            "-o",
            "change.tif",
            "--polygons",
            "changes.geojson",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::ChangeDetect(_)));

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
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Classify(_)));
    }
}
