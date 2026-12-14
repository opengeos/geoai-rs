//! Runs a Python `geoai`-exported ONNX semantic segmentation model (with automatic
//! `<model>.onnx.json` sidecar discovery) on a georeferenced GeoTIFF via `geoai-ort`,
//! writing a `UInt16` class GeoTIFF and GeoJSON polygons.
//!
//! Usage:
//! ```bash
//! ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
//!   cargo run -p geoai --features ort --example ort_sidecar_segment -- \
//!   model.onnx input.tif out_classes.tif out_polygons.geojson
//! ```

use std::path::Path;

use geoai::ort::OrtSemanticSegmenter;
use geoai::{SemanticSegmentRequest, semantic_segment_raster};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "Usage: {} <model.onnx> <input.tif> <output.tif> [output.geojson]",
            args[0]
        );
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let raster_path = &args[2];
    let out_tif = &args[3];
    let out_vec = args.get(4);

    let mut seg = OrtSemanticSegmenter::from_file(model_path)?;
    let mut req = SemanticSegmentRequest::new(raster_path);
    req.polygonize = out_vec.is_some();
    req.background_class = seg
        .metadata()
        .has_background_class
        .and_then(|b| b.then_some(0));

    let out = semantic_segment_raster(&mut seg, &req)?;
    out.write_output(out_tif)?;
    if let Some(vec_path) = out_vec {
        out.write_output(vec_path)?;
        println!(
            "Segmented {} ({}x{}) with {} class(es), {} polygons -> {} and {}",
            raster_path,
            out.width,
            out.height,
            out.class_histogram.len(),
            out.layer.features.len(),
            out_tif,
            vec_path
        );
    } else {
        println!(
            "Segmented {} ({}x{}) with {} class(es) -> {}",
            raster_path,
            out.width,
            out.height,
            out.class_histogram.len(),
            out_tif
        );
    }
    Ok(())
}
