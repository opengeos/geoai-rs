use geoai_core::{Detection, Detector, ImageTile, Mask, PixelPrompt, SegmentOptions, Segmenter};

/// Configuration for the two-stage [`detect_and_segment`] pipeline (for example
/// GroundingDINO ONNX detector feeding box prompts into Candle MobileSAM or ONNX SAM 2).
#[derive(Debug, Clone)]
pub struct DetectAndSegmentOptions {
    /// Optional text prompt forwarded to the [`Detector`] (for open-vocabulary detectors, or
    /// exact class-label filtering in [`crate::OrtDetector`]).
    pub text_prompt: Option<String>,
    /// Minimum detection confidence score kept before prompting the segmenter.
    pub score_threshold: f32,
    /// Optional class-label filter (case-insensitive); when empty, all detected classes are kept.
    pub allowed_labels: Vec<String>,
    /// Mask decoding options passed to the [`Segmenter`].
    pub segment: SegmentOptions,
}

impl Default for DetectAndSegmentOptions {
    fn default() -> Self {
        Self {
            text_prompt: None,
            score_threshold: 0.35,
            allowed_labels: Vec::new(),
            segment: SegmentOptions::default(),
        }
    }
}

/// A paired object [`Detection`] and its refined binary [`Mask`] produced by [`detect_and_segment`].
#[derive(Debug, Clone)]
pub struct DetectedMask {
    /// Bounding box, class ID, label, and detection score from the [`Detector`].
    pub detection: Detection,
    /// Refined segmentation mask decoded by the [`Segmenter`].
    pub mask: Mask,
}

/// Runs a [`Detector`] (such as `OrtDetector` / GroundingDINO ONNX) on `tile`, converts every
/// kept [`Detection`] into a [`geoai_core::PixelPrompt::Box`], encodes `tile` ONCE with `segmenter`
/// (such as `CandleSam` or `OrtSam`), and decodes one refined mask per detection.
pub fn detect_and_segment<D: Detector, S: Segmenter>(
    detector: &mut D,
    segmenter: &mut S,
    tile: &ImageTile,
    options: &DetectAndSegmentOptions,
) -> geoai_core::Result<Vec<DetectedMask>> {
    let mut detections = detector.detect(
        tile,
        options.text_prompt.as_deref(),
        options.score_threshold,
    )?;
    if !options.allowed_labels.is_empty() {
        detections.retain(|d| {
            options
                .allowed_labels
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(&d.label))
        });
    }
    if detections.is_empty() {
        return Ok(Vec::new());
    }

    let embeddings = segmenter.encode_tile(tile)?;
    let mut results = Vec::with_capacity(detections.len());
    for det in detections {
        let prompt = PixelPrompt::Box {
            col_min: det.bbox.col_min as f64,
            row_min: det.bbox.row_min as f64,
            col_max: det.bbox.col_max as f64,
            row_max: det.bbox.row_max as f64,
        };
        let mut masks = segmenter.decode(&embeddings, &[prompt], &options.segment)?;
        if let Some(best) = masks.drain(..).next() {
            results.push(DetectedMask {
                detection: det,
                mask: best,
            });
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::{GeoTransform, PixelBox, PixelPrompt};

    struct MockDetector;
    impl Detector for MockDetector {
        fn detect(
            &mut self,
            _tile: &ImageTile,
            _text_prompt: Option<&str>,
            score_threshold: f32,
        ) -> geoai_core::Result<Vec<Detection>> {
            let all = vec![
                Detection {
                    bbox: PixelBox {
                        col_min: 2,
                        row_min: 2,
                        col_max: 6,
                        row_max: 6,
                    },
                    score: 0.92,
                    class_id: 1,
                    label: "building".into(),
                },
                Detection {
                    bbox: PixelBox {
                        col_min: 8,
                        row_min: 8,
                        col_max: 12,
                        row_max: 12,
                    },
                    score: 0.78,
                    class_id: 2,
                    label: "tree".into(),
                },
            ];
            Ok(all
                .into_iter()
                .filter(|d| d.score >= score_threshold)
                .collect())
        }
    }

    struct MockBoxSegmenter {
        encode_calls: usize,
    }
    impl Segmenter for MockBoxSegmenter {
        type Embeddings = (usize, usize);

        fn encode_tile(&mut self, tile: &ImageTile) -> geoai_core::Result<Self::Embeddings> {
            self.encode_calls += 1;
            Ok((tile.width(), tile.height()))
        }

        fn decode(
            &mut self,
            &(w, h): &Self::Embeddings,
            prompts: &[PixelPrompt],
            _options: &SegmentOptions,
        ) -> geoai_core::Result<Vec<Mask>> {
            let mut data = vec![false; w * h];
            if let Some(PixelPrompt::Box {
                col_min,
                row_min,
                col_max,
                row_max,
            }) = prompts.first()
            {
                for r in (*row_min as usize)..(*row_max as usize).min(h) {
                    for c in (*col_min as usize)..(*col_max as usize).min(w) {
                        data[r * w + c] = true;
                    }
                }
            }
            Ok(vec![Mask::new(w, h, data, 0.95)?])
        }
    }

    #[test]
    fn detect_and_segment_encodes_once_and_filters_labels() {
        let tile = ImageTile::new(
            16,
            16,
            vec![100u8; 16 * 16 * 3],
            GeoTransform::north_up(0.0, 16.0, 1.0, 1.0),
        )
        .unwrap();
        let mut det = MockDetector;
        let mut seg = MockBoxSegmenter { encode_calls: 0 };

        let opts = DetectAndSegmentOptions {
            score_threshold: 0.5,
            allowed_labels: vec!["building".into()],
            ..DetectAndSegmentOptions::default()
        };
        let out = detect_and_segment(&mut det, &mut seg, &tile, &opts).unwrap();
        assert_eq!(seg.encode_calls, 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].detection.label, "building");
        assert_eq!(out[0].mask.area(), 16);
    }
}
