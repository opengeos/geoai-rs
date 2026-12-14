use crate::{Error, ImageTile, Mask, PixelBox, PixelPrompt, Result, SegmentOptions, Segmenter};

/// Configuration for automatic mask generation over an image tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoMaskConfig {
    /// Number of foreground grid points sampled along each axis (e.g. `16` or `32`).
    pub points_per_side: usize,
    /// Minimum predicted IoU / quality score to keep a mask.
    pub pred_iou_thresh: f32,
    /// Minimum stability score to keep a mask (applied when the backend supplies one).
    pub stability_score_thresh: f32,
    /// Non-maximum suppression IoU threshold for deduplicating overlapping masks.
    pub box_nms_thresh: f32,
    /// Minimum foreground pixel area to keep a mask.
    pub min_mask_region_area: usize,
    /// Logit threshold passed to [`SegmentOptions`].
    pub mask_threshold: f32,
    /// Stability offset passed to [`SegmentOptions`].
    pub stability_score_offset: f32,
}

impl Default for AutoMaskConfig {
    fn default() -> Self {
        Self {
            points_per_side: 16,
            pred_iou_thresh: 0.86,
            stability_score_thresh: 0.90,
            box_nms_thresh: 0.70,
            min_mask_region_area: 100,
            mask_threshold: 0.0,
            stability_score_offset: 1.0,
        }
    }
}

/// Builds a centered regular grid of foreground point prompts across a `width x height` tile.
///
/// Matches SAM's grid sampling (`(i + 0.5) / points_per_side`).
///
/// # Errors
///
/// Returns [`Error::InvalidConfig`] when `points_per_side == 0` or either tile
/// dimension is zero.
pub fn build_point_grid(
    width: usize,
    height: usize,
    points_per_side: usize,
) -> Result<Vec<PixelPrompt>> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidConfig(
            "tile dimensions must be non-zero".into(),
        ));
    }
    if points_per_side == 0 {
        return Err(Error::InvalidConfig(
            "points_per_side must be at least 1".into(),
        ));
    }
    let total = points_per_side
        .checked_mul(points_per_side)
        .ok_or_else(|| {
            Error::InvalidConfig(format!(
                "points_per_side ({points_per_side}) squared overflows usize"
            ))
        })?;
    let n = points_per_side as f64;
    let mut points = Vec::new();
    points.try_reserve_exact(total).map_err(|_| {
        Error::InvalidConfig(format!("cannot allocate point grid of {total} points"))
    })?;
    for row in 0..points_per_side {
        let y = ((row as f64 + 0.5) / n) * height as f64;
        for col in 0..points_per_side {
            let x = ((col as f64 + 0.5) / n) * width as f64;
            points.push(PixelPrompt::Point {
                col: x,
                row: y,
                foreground: true,
            });
        }
    }
    Ok(points)
}

/// Greedy non-maximum suppression over masks sorted by descending score.
///
/// Suppresses a lower-scoring mask when both its bounding-box IoU and pixel IoU
/// meet or exceed `iou_thresh`.
pub fn nms_masks(masks: Vec<Mask>, iou_thresh: f32) -> Vec<Mask> {
    let mut indexed: Vec<(Mask, PixelBox, usize)> = masks
        .into_iter()
        .filter_map(|m| {
            let b = m.bbox()?;
            let area = m.area();
            Some((m, b, area))
        })
        .collect();
    indexed.sort_by(|a, b| {
        b.0.score()
            .partial_cmp(&a.0.score())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<(Mask, PixelBox, usize)> = Vec::new();
    for (candidate, cand_box, cand_area) in indexed {
        let duplicate = kept.iter().any(|(existing, ex_box, ex_area)| {
            let box_iou = cand_box.iou(ex_box);
            box_iou >= iou_thresh
                && candidate.iou_with_boxes(cand_box, cand_area, existing, *ex_box, *ex_area)
                    >= iou_thresh
        });
        if !duplicate {
            kept.push((candidate, cand_box, cand_area));
        }
    }
    kept.into_iter().map(|(m, _, _)| m).collect()
}

/// Runs automatic mask generation over a single [`ImageTile`].
///
/// Encodes `tile` once via [`Segmenter::encode_tile`], decodes every point in
/// the regular prompt grid, filters by quality, stability, and area, and
/// deduplicates overlapping masks with [`nms_masks`].
///
/// # Errors
///
/// Returns [`Error::InvalidConfig`] on invalid config or propagates backend errors.
pub fn auto_mask_tile<S: Segmenter>(
    segmenter: &mut S,
    tile: &ImageTile,
    config: &AutoMaskConfig,
) -> Result<Vec<Mask>> {
    auto_mask_tile_with_valid(segmenter, tile, None, config)
}

/// Runs automatic mask generation over a single [`ImageTile`], optionally
/// applying a per-pixel validity mask (`false` = NoData) BEFORE area filtering
/// and non-maximum suppression so invalid/NoData-dominated candidates never
/// suppress valid masks.
///
/// # Errors
///
/// Returns [`Error::InvalidConfig`] on invalid config, [`Error::BufferSize`]
/// when `valid_mask` length does not match `tile.width() * tile.height()`, or
/// propagates backend errors.
pub fn auto_mask_tile_with_valid<S: Segmenter>(
    segmenter: &mut S,
    tile: &ImageTile,
    valid_mask: Option<&[bool]>,
    config: &AutoMaskConfig,
) -> Result<Vec<Mask>> {
    let grid = build_point_grid(tile.width(), tile.height(), config.points_per_side)?;
    let embeddings = segmenter.encode_tile(tile)?;
    let decode_opts = SegmentOptions {
        multimask_output: true,
        mask_threshold: config.mask_threshold,
        stability_score_offset: config.stability_score_offset,
    };

    let mut candidates = Vec::new();
    for prompt in grid {
        let masks = segmenter.decode(&embeddings, &[prompt], &decode_opts)?;
        for mut mask in masks {
            if mask.score() < config.pred_iou_thresh {
                continue;
            }
            if let Some(stab) = mask.stability_score()
                && stab < config.stability_score_thresh
            {
                continue;
            }
            if let Some(valid) = valid_mask {
                mask.apply_valid_mask(valid)?;
            }
            if mask.area() < config.min_mask_region_area {
                continue;
            }
            candidates.push(mask);
        }
    }

    Ok(nms_masks(candidates, config.box_nms_thresh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GeoTransform;

    struct MockSegmenter {
        encode_calls: usize,
        decode_calls: usize,
    }

    impl Segmenter for MockSegmenter {
        type Embeddings = (usize, usize);

        fn encode_tile(&mut self, tile: &ImageTile) -> Result<Self::Embeddings> {
            self.encode_calls += 1;
            Ok((tile.width(), tile.height()))
        }

        fn decode(
            &mut self,
            &(width, height): &Self::Embeddings,
            prompts: &[PixelPrompt],
            _options: &SegmentOptions,
        ) -> Result<Vec<Mask>> {
            self.decode_calls += 1;
            let Some(&PixelPrompt::Point { col, row, .. }) = prompts.first() else {
                return Ok(Vec::new());
            };
            // Produce two distinct quadrants (left half vs right half) depending on prompt x.
            let left_side = col < (width as f64 / 2.0);
            let mut data = vec![false; width * height];
            let (c0, c1) = if left_side { (1, 5) } else { (6, 10) };
            for r in 2..6 {
                for c in c0..c1 {
                    data[r * width + c] = true;
                }
            }
            let score = if row < (height as f64 / 2.0) {
                0.95
            } else {
                0.90
            };
            Ok(vec![
                Mask::new(width, height, data, score)?.with_stability_score(0.96),
            ])
        }
    }

    #[test]
    fn auto_mask_encodes_once_and_deduplicates_masks() {
        let gt = GeoTransform::north_up(0.0, 10.0, 1.0, 1.0);
        let tile = ImageTile::new(10, 10, vec![0; 10 * 10 * 3], gt).unwrap();
        let mut seg = MockSegmenter {
            encode_calls: 0,
            decode_calls: 0,
        };
        let cfg = AutoMaskConfig {
            points_per_side: 4,
            min_mask_region_area: 10,
            ..Default::default()
        };

        let masks = auto_mask_tile(&mut seg, &tile, &cfg).unwrap();
        assert_eq!(seg.encode_calls, 1);
        assert_eq!(seg.decode_calls, 16);
        assert_eq!(masks.len(), 2);
        assert!((masks[0].score() - 0.95).abs() < 1e-6);
    }

    #[test]
    fn build_point_grid_centers_samples() {
        let pts = build_point_grid(100, 200, 2).unwrap();
        assert_eq!(pts.len(), 4);
        assert_eq!(
            pts[0],
            PixelPrompt::Point {
                col: 25.0,
                row: 50.0,
                foreground: true,
            }
        );
        assert_eq!(
            pts[3],
            PixelPrompt::Point {
                col: 75.0,
                row: 150.0,
                foreground: true,
            }
        );
    }
}
