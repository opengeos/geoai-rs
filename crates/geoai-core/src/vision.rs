use crate::{Error, GeoTransform, ImageTile, Mask, PixelBox, Prompt, Result};

/// Feature embedding extracted from a single [`ImageTile`].
///
/// Always carries an L2-normalized global descriptor `vector`, and optionally carries
/// a spatial grid of per-patch embeddings `(grid_rows, grid_cols, dim, data)` for
/// dense similarity search and embedding-based change detection.
#[derive(Debug, Clone)]
pub struct TileEmbedding {
    /// Global L2-normalized embedding vector of length `dim`.
    pub vector: Vec<f32>,
    /// Optional dense patch embeddings laid out row-major as `grid_rows * grid_cols * dim`.
    pub patch_grid: Option<PatchGrid>,
}

/// Spatial grid of L2-normalized per-patch feature embeddings.
#[derive(Debug, Clone)]
pub struct PatchGrid {
    /// Number of patch rows.
    pub rows: usize,
    /// Number of patch columns.
    pub cols: usize,
    /// Embedding dimensionality per patch.
    pub dim: usize,
    /// Row-major `f32` values of length `rows * cols * dim`.
    pub data: Vec<f32>,
}

impl PatchGrid {
    /// Creates a validated [`PatchGrid`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if any dimension is zero or `data.len()` does not match.
    pub fn new(rows: usize, cols: usize, dim: usize, data: Vec<f32>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| Error::InvalidConfig("patch grid dimensions overflow".into()))?;
        if rows == 0 || cols == 0 || dim == 0 || data.len() != expected {
            return Err(Error::InvalidConfig(format!(
                "invalid patch grid ({rows}x{cols}x{dim}) for {} values",
                data.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            dim,
            data,
        })
    }

    /// Returns the embedding slice for patch `(row, col)`.
    #[must_use]
    pub fn patch(&self, row: usize, col: usize) -> Option<&[f32]> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        let start = (row * self.cols + col) * self.dim;
        Some(&self.data[start..start + self.dim])
    }
}

impl TileEmbedding {
    /// Computes cosine similarity in `[-1.0, 1.0]` between two global tile embeddings.
    #[must_use]
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        cosine_sim(&self.vector, &other.vector)
    }

    /// Computes a per-patch change intensity map in `[0.0, 1.0]` (`(1 - cos_sim) / 2`,
    /// clamped to `[0, 1]`, or `1 - cos_sim` clamped to `[0, 1]`) between two co-registered
    /// [`TileEmbedding`]s with matching patch grid shapes.
    ///
    /// Returns `(rows, cols, values)` where higher values indicate stronger visual change.
    #[must_use]
    pub fn patch_change_map(&self, other: &Self) -> Option<(usize, usize, Vec<f32>)> {
        let (a, b) = (self.patch_grid.as_ref()?, other.patch_grid.as_ref()?);
        if a.rows == 0
            || a.cols == 0
            || a.dim == 0
            || a.rows != b.rows
            || a.cols != b.cols
            || a.dim != b.dim
        {
            return None;
        }
        let expected = a.rows.checked_mul(a.cols)?.checked_mul(a.dim)?;
        if a.data.len() != expected || b.data.len() != expected {
            return None;
        }
        let mut out = Vec::with_capacity(a.rows * a.cols);
        for r in 0..a.rows {
            for c in 0..a.cols {
                let va = a.patch(r, c)?;
                let vb = b.patch(r, c)?;
                let change = (1.0 - cosine_sim(va, vb)).clamp(0.0, 1.0);
                out.push(change);
            }
        }
        Some((a.rows, a.cols, out))
    }
}

/// Computes cosine similarity between two equal-length vectors (`0.0` if empty or zero-norm).
#[must_use]
pub fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if !dot.is_finite() || !denom.is_finite() || denom <= f64::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Runtime-independent interface for image/patch feature extractors (for example DINOv2).
pub trait ImageEmbedder {
    /// Extracts a global and (when supported) dense spatial patch embedding from `tile`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if model execution fails.
    fn embed_tile(&mut self, tile: &ImageTile) -> Result<TileEmbedding>;
}

/// Dense per-pixel semantic segmentation map produced by a [`SemanticSegmenter`].
#[derive(Debug, Clone)]
pub struct SemanticMap {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Total number of classes in the model's label set.
    pub num_classes: usize,
    /// Row-major predicted class IDs (`0..num_classes`) of length `width * height`.
    pub class_ids: Vec<u16>,
    /// Row-major softmax probability of the winning class per pixel (`0.0..=1.0`).
    pub confidences: Vec<f32>,
    /// Optional human-readable class names indexed by class ID.
    pub class_names: Vec<String>,
}

impl SemanticMap {
    /// Creates a validated [`SemanticMap`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if dimensions overflow or slice lengths mismatch.
    pub fn new(
        width: usize,
        height: usize,
        num_classes: usize,
        class_ids: Vec<u16>,
        confidences: Vec<f32>,
        class_names: Vec<String>,
    ) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| Error::InvalidConfig("semantic map dimensions overflow".into()))?;
        if class_ids.len() != expected || confidences.len() != expected {
            return Err(Error::InvalidConfig(format!(
                "semantic map buffers ({}, {}) do not match {width}x{height}",
                class_ids.len(),
                confidences.len()
            )));
        }
        Ok(Self {
            width,
            height,
            num_classes,
            class_ids,
            confidences,
            class_names,
        })
    }

    /// Extracts a binary [`Mask`] for a single `class_id`, scoring it by the mean confidence
    /// over its foreground pixels.
    ///
    /// # Errors
    ///
    /// Returns an error if [`Mask::new`] fails.
    pub fn class_mask(&self, class_id: u16) -> Result<Mask> {
        let mut data = Vec::with_capacity(self.class_ids.len());
        let mut conf_sum = 0.0f64;
        let mut count = 0usize;
        for (&cid, &conf) in self.class_ids.iter().zip(self.confidences.iter()) {
            let hit = cid == class_id;
            data.push(hit);
            if hit {
                conf_sum += f64::from(conf);
                count += 1;
            }
        }
        let score = if count > 0 {
            (conf_sum / count as f64) as f32
        } else {
            0.0
        };
        Mask::new(self.width, self.height, data, score)
    }

    /// Human-readable label for `class_id`, falling back to `"class_<id>"`.
    #[must_use]
    pub fn class_name(&self, class_id: u16) -> String {
        self.class_names
            .get(usize::from(class_id))
            .cloned()
            .unwrap_or_else(|| format!("class_{class_id}"))
    }
}

/// Runtime-independent interface for dense semantic segmentation models (for example SegFormer or ONNX U-Net).
pub trait SemanticSegmenter {
    /// Predicts per-pixel semantic class IDs and confidences for `tile`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if model execution fails.
    fn segment_semantic(&mut self, tile: &ImageTile) -> Result<SemanticMap>;
}

/// Zero-shot classification score for a single candidate text label.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationScore {
    /// Candidate text label.
    pub label: String,
    /// Calibrated probability (`0.0..=1.0`, softmax for CLIP or sigmoid for SigLIP).
    pub score: f32,
    /// Raw similarity logit before activation.
    pub logit: f32,
}

/// Runtime-independent interface for vision-language zero-shot classifiers (for example CLIP / SigLIP).
pub trait ZeroShotClassifier {
    /// Scores `tile` against every candidate label in `labels`, sorted descending by `score`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] when `labels` is empty or [`Error::Backend`] on runtime failure.
    fn classify_tile(
        &mut self,
        tile: &ImageTile,
        labels: &[&str],
    ) -> Result<Vec<ClassificationScore>>;

    /// Ranks a slice of tiles by relevance to a single text `query`, returning `(tile_index, score)`
    /// sorted descending by score.
    ///
    /// # Errors
    ///
    /// Returns an error if classification fails for any tile.
    fn rank_tiles(&mut self, tiles: &[&ImageTile], query: &str) -> Result<Vec<(usize, f32)>> {
        let mut ranked = Vec::with_capacity(tiles.len());
        for (idx, tile) in tiles.iter().enumerate() {
            let scores = self.classify_tile(tile, &[query])?;
            let score = scores.first().map_or(0.0, |s| s.logit);
            ranked.push((idx, score));
        }
        ranked.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => b.1.total_cmp(&a.1),
        });
        Ok(ranked)
    }
}

/// An axis-aligned object detection in pixel coordinates of a tile.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Bounding box in tile pixel coordinates.
    pub bbox: PixelBox,
    /// Predicted class label or matched text phrase.
    pub label: String,
    /// Numeric class identifier (`0` when text-prompted).
    pub class_id: usize,
    /// Detection confidence score in `[0.0, 1.0]`.
    pub score: f32,
}

impl Detection {
    /// Converts this pixel-space detection box into a map-space [`Prompt::Box`] using `transform`,
    /// enabling two-stage `Detector` -> `Segmenter` workflows (such as GroundingDINO + SAM).
    #[must_use]
    pub fn to_prompt(&self, transform: &GeoTransform) -> Prompt {
        let corners = [
            transform.pixel_to_map(self.bbox.col_min as f64, self.bbox.row_min as f64),
            transform.pixel_to_map(self.bbox.col_max as f64, self.bbox.row_min as f64),
            transform.pixel_to_map(self.bbox.col_max as f64, self.bbox.row_max as f64),
            transform.pixel_to_map(self.bbox.col_min as f64, self.bbox.row_max as f64),
        ];
        let x0 = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
        let y0 = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
        let x1 = corners
            .iter()
            .map(|c| c.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let y1 = corners
            .iter()
            .map(|c| c.1)
            .fold(f64::NEG_INFINITY, f64::max);
        Prompt::Box { x0, y0, x1, y1 }
    }
}

/// Runtime-independent interface for object detectors (for example GroundingDINO or ONNX detectors).
pub trait Detector {
    /// Detects objects in `tile`, optionally conditioned on a `text_prompt`, keeping detections
    /// with confidence `>= score_threshold`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`] if model execution fails.
    fn detect(
        &mut self,
        tile: &ImageTile,
        text_prompt: Option<&str>,
        score_threshold: f32,
    ) -> Result<Vec<Detection>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_similarity_and_patch_change_map() {
        let g1 = PatchGrid::new(1, 2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let g2 = PatchGrid::new(1, 2, 2, vec![1.0, 0.0, 1.0, 0.0]).unwrap();
        let e1 = TileEmbedding {
            vector: vec![1.0, 0.0],
            patch_grid: Some(g1),
        };
        let e2 = TileEmbedding {
            vector: vec![0.0, 1.0],
            patch_grid: Some(g2),
        };
        assert!((e1.cosine_similarity(&e1) - 1.0).abs() < 1e-6);
        assert!(e1.cosine_similarity(&e2).abs() < 1e-6);

        let (rows, cols, changes) = e1.patch_change_map(&e2).unwrap();
        assert_eq!((rows, cols), (1, 2));
        // Patch 0 identical -> change 0.0; patch 1 orthogonal -> change 1.0.
        assert!(changes[0] < 1e-6);
        assert!((changes[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn semantic_map_extracts_class_mask_and_detection_to_prompt() {
        let map = SemanticMap::new(
            2,
            2,
            2,
            vec![0, 1, 1, 0],
            vec![0.9, 0.8, 0.6, 0.95],
            vec!["background".into(), "building".into()],
        )
        .unwrap();
        let mask = map.class_mask(1).unwrap();
        assert_eq!(mask.area(), 2);
        assert!((mask.score() - 0.7).abs() < 1e-6);
        assert_eq!(map.class_name(1), "building");

        let det = Detection {
            bbox: PixelBox {
                col_min: 10,
                row_min: 20,
                col_max: 30,
                row_max: 40,
            },
            label: "building".into(),
            class_id: 1,
            score: 0.92,
        };
        let gt = GeoTransform::north_up(500_000.0, 4_200_100.0, 1.0, 1.0);
        let Prompt::Box { x0, y0, x1, y1 } = det.to_prompt(&gt) else {
            panic!("expected Prompt::Box");
        };
        assert!((x0 - 500_010.0).abs() < 1e-6);
        assert!((x1 - 500_030.0).abs() < 1e-6);
        assert!((y0 - 4_200_060.0).abs() < 1e-6);
        assert!((y1 - 4_200_080.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_sim_returns_zero_on_non_finite_inputs() {
        assert_eq!(cosine_sim(&[f32::NAN, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_sim(&[f32::INFINITY, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(
            cosine_sim(&[f32::MAX, f32::MAX], &[f32::MAX, f32::MAX]),
            1.0
        );
    }
}
