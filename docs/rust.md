# Rust Library

The workspace is organized into layered crates so you can depend on only what you need:

- `geoai-core`: Runtime-independent types (`GeoTransform`, `Prompt`, `PixelPrompt`, `ImageTile`, `Mask`, `TileGrid`, `AutoMaskConfig`, `BandStretch`) and vision traits (`Segmenter`, `ImageEmbedder`, `SemanticSegmenter`, `ZeroShotClassifier`, `Detector`).
- `geoai-candle`: Pure-Rust Candle backend (`CandleSam`, `CandleDinoV2`, `CandleSegFormer`, `CandleClip`, `CandleSigLip`, `DevicePreference`).
- `geoai-ort`: Optional ONNX Runtime backend (`OrtSam`, `OrtSemanticSegmenter`, `OrtDetector`, `OrtImageClassifier`, `GeoAiOnnxMetadata`, `detect_and_segment`), re-exported as `geoai::ort` behind `--features ort`.
- `geoai`: High-level geospatial pipeline built on `terrio` (`GeoRaster`, `segment_raster`, `segment_raster_cached`, `auto_mask_raster`, `change_detect_rasters`, `semantic_segment_raster`, `classify_raster`, `VectorizeOptions`).

## Prompted Segmentation Example

```rust
use geoai::candle::{CandleSam, DevicePreference, SamModel};
use geoai::core::Prompt;
use geoai::{SegmentRequest, SpatialRef, segment_raster};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sam = CandleSam::from_hub(SamModel::MobileSam, DevicePreference::Auto)?;

    let mut req = SegmentRequest::new(
        "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif",
        vec![Prompt::Box {
            x0: -117.5995,
            y0: 47.6518,
            x1: -117.5988,
            y1: 47.6520,
        }],
    );
    req.prompt_crs = Some(SpatialRef::from_epsg(4326)?);

    let out = segment_raster(&mut sam, &req)?;
    out.write_vector("building.gpkg")?;
    Ok(())
}
```

## Reusing Tile Embeddings Across Interactive Prompts

When decoding multiple prompt refinements on the same tile, encode the image once via `Segmenter::encode_tile` and call `Segmenter::decode` repeatedly:

```rust
use geoai::core::{ImageTile, PixelPrompt, SegmentOptions, Segmenter};

fn refine<S: Segmenter>(
    seg: &mut S,
    tile: &ImageTile,
    first: PixelPrompt,
    second: PixelPrompt,
) -> geoai::core::Result<()> {
    let embeddings = seg.encode_tile(tile)?;
    let opts = SegmentOptions::default();

    let _masks_a = seg.decode(&embeddings, &[first], &opts)?;
    let _masks_b = seg.decode(&embeddings, &[first, second], &opts)?;
    Ok(())
}
```

For raster-level interactive workflows, retain a caller-owned nonzero-capacity `TileEmbeddingCache` across requests and pass it (along with a model cache key) to `segment_raster_cached`.

## DINOv2 Change Detection, SegFormer, and CLIP/SigLIP

```rust
use geoai::candle::{
    CandleClip, CandleDinoV2, CandleSegFormer, DevicePreference, DinoV2Model,
};
use geoai::{
    ChangeDetectRequest, ClassifyRequest, SemanticSegmentRequest, change_detect_rasters,
    classify_raster, semantic_segment_raster,
};

// 1. Dense DINOv2 patch-embedding change detection
let mut dino = CandleDinoV2::from_hub(DinoV2Model::Small, DevicePreference::Auto)?;
let mut cd_req = ChangeDetectRequest::new("before.tif", "after.tif");
cd_req.threshold = Some(0.35);
let cd_out = change_detect_rasters(&mut dino, &cd_req)?;
cd_out.write_change_raster("change_map.tif")?;

// 2. Tiled SegFormer semantic segmentation
let mut segformer = CandleSegFormer::from_hf_repo(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    DevicePreference::Auto,
)?;
let sem_out = semantic_segment_raster(&mut segformer, &SemanticSegmentRequest::new("scene.tif"))?;
sem_out.write_output("landcover.tif")?;

// 3. Zero-shot aerial classification with CLIP (ViT-B/32)
let mut clip = CandleClip::from_hub(DevicePreference::Auto)?;
let cls_out = classify_raster(
    &mut clip,
    &ClassifyRequest::new(
        "scene.tif",
        vec!["residential buildings".into(), "forest canopy".into(), "water".into()],
    ),
)?;
println!("Top class: {} ({:.3})", cls_out.scores[0].label, cls_out.scores[0].score);
```

## Optional ONNX Runtime Backend (`--features ort`)

Enable `geoai = { version = "0.2", features = ["ort"] }` to run SAM 2/2.1/3 ONNX pairs, DETR/RT-DETR detectors, and Python `geoai` models exported with `<model>.onnx.json` sidecar metadata through the exact same `geoai` geospatial pipeline:

```rust
use std::path::Path;
use geoai::ort::OrtSemanticSegmenter;
use geoai::{SemanticSegmentRequest, semantic_segment_raster};

// Automatically loads model.onnx alongside model.onnx.json sidecar metadata
let mut seg = OrtSemanticSegmenter::from_file(Path::new("model.onnx"))?;
let mut req = SemanticSegmentRequest::new("scene.tif");
req.polygonize = true;
req.background_class = seg
    .metadata()
    .has_background_class
    .and_then(|b| b.then_some(0));

let out = semantic_segment_raster(&mut seg, &req)?;
out.write_output("classes.tif")?;
out.write_output("classes.geojson")?;
```

See the runnable example in `crates/geoai/examples/ort_sidecar_segment.rs` and [Models & Candle](models.md#optional-onnx-runtime-backend-geoai-ort) for `OrtSam`, `OrtDetector`, and `detect_and_segment`.
