use std::sync::Arc;

use crate::{BandStretch, Error, GeoTransform, Result, normalize_rgb_f32};

/// Returns `width * height * channels`, or an error when it overflows.
fn buffer_len(width: usize, height: usize, channels: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .ok_or(Error::DimensionOverflow { width, height })
}

/// An 8-bit RGB image tile with the transform that places it on the map.
#[derive(Debug, Clone)]
pub struct ImageTile {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    transform: GeoTransform,
}

impl ImageTile {
    /// Creates a tile from interleaved RGB bytes, row by row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionOverflow`] when `width * height * 3` does
    /// not fit in `usize`, and [`Error::BufferSize`] when `rgb` does not hold
    /// exactly that many bytes.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>, transform: GeoTransform) -> Result<Self> {
        let expected = buffer_len(width, height, 3)?;
        if rgb.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: rgb.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgb,
            transform,
        })
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Interleaved RGB bytes, row by row.
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }

    /// The transform from this tile's pixels to map coordinates.
    pub fn transform(&self) -> &GeoTransform {
        &self.transform
    }
}

/// Half-open pixel bounding box `[col_min, col_max) x [row_min, row_max)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelBox {
    /// Inclusive left column.
    pub col_min: usize,
    /// Inclusive top row.
    pub row_min: usize,
    /// Exclusive right column.
    pub col_max: usize,
    /// Exclusive bottom row.
    pub row_max: usize,
}

impl PixelBox {
    /// Width of the box in pixels.
    pub fn width(&self) -> usize {
        self.col_max.saturating_sub(self.col_min)
    }

    /// Height of the box in pixels.
    pub fn height(&self) -> usize {
        self.row_max.saturating_sub(self.row_min)
    }

    /// Area of the box in pixels.
    pub fn area(&self) -> usize {
        self.width().saturating_mul(self.height())
    }

    /// Intersection over union with `other`.
    pub fn iou(&self, other: &Self) -> f32 {
        let inter_col_min = self.col_min.max(other.col_min);
        let inter_row_min = self.row_min.max(other.row_min);
        let inter_col_max = self.col_max.min(other.col_max);
        let inter_row_max = self.row_max.min(other.row_max);

        let inter_w = inter_col_max.saturating_sub(inter_col_min) as u128;
        let inter_h = inter_row_max.saturating_sub(inter_row_min) as u128;
        let inter = inter_w * inter_h;
        if inter == 0 {
            return 0.0;
        }
        let area_a = self.width() as u128 * self.height() as u128;
        let area_b = other.width() as u128 * other.height() as u128;
        let union = area_a + area_b - inter;
        if union == 0 {
            0.0
        } else {
            (inter as f64 / union as f64) as f32
        }
    }
}

/// Raw low-resolution mask logits (typically `256 x 256` for SAM) suitable for
/// passing back into [`crate::Segmenter::decode_with_mask`] during interactive
/// mask refinement.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskLogits {
    width: usize,
    height: usize,
    data: Arc<[f32]>,
}

impl MaskLogits {
    /// Creates a validated low-resolution logit grid (`width * height` values).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionOverflow`] on overflow or [`Error::BufferSize`] when
    /// `data.len() != width * height`.
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self> {
        let expected = buffer_len(width, height, 1)?;
        if data.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data: Arc::from(data),
        })
    }

    /// Grid width in pixels (for example `256`).
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Grid height in pixels (for example `256`).
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row-major `f32` logit buffer.
    #[must_use]
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}

/// Multi-band (`C >= 1`) floating-point CHW raster tile with optional pixel validity mask
/// and geotransform, enabling multispectral (`> 3` band) inference pipelines without
/// truncating imagery to 8-bit RGB.
#[derive(Debug, Clone)]
pub struct RasterTile {
    width: usize,
    height: usize,
    bands: usize,
    data: Vec<f32>,
    valid: Option<Vec<bool>>,
    transform: GeoTransform,
}

impl RasterTile {
    /// Creates a CHW (`bands x height x width`) multispectral tile.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] when `bands == 0`, [`Error::DimensionOverflow`]
    /// on overflow, or [`Error::BufferSize`] when `data.len() != bands * width * height`.
    pub fn new(
        width: usize,
        height: usize,
        bands: usize,
        data: Vec<f32>,
        transform: GeoTransform,
    ) -> Result<Self> {
        if bands == 0 {
            return Err(Error::InvalidConfig(
                "RasterTile requires at least 1 band".into(),
            ));
        }
        let expected = buffer_len(width, height, bands)?;
        if data.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            bands,
            data,
            valid: None,
            transform,
        })
    }

    /// Attaches a per-pixel validity mask (`width * height`, `false` = NoData).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferSize`] when `valid.len() != width * height`.
    pub fn with_valid(mut self, valid: Vec<bool>) -> Result<Self> {
        let expected = buffer_len(self.width, self.height, 1)?;
        if valid.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: valid.len(),
            });
        }
        self.valid = Some(valid);
        Ok(self)
    }

    /// Promotes an 8-bit interleaved RGB [`ImageTile`] into a 3-band `f32` CHW [`RasterTile`].
    #[must_use]
    pub fn from_image_tile(tile: &ImageTile) -> Self {
        let w = tile.width();
        let h = tile.height();
        let hw = w * h;
        let mut data = vec![0.0f32; 3 * hw];
        for (i, px) in tile.rgb().as_chunks::<3>().0.iter().enumerate() {
            data[i] = f32::from(px[0]);
            data[hw + i] = f32::from(px[1]);
            data[2 * hw + i] = f32::from(px[2]);
        }
        Self {
            width: w,
            height: h,
            bands: 3,
            data,
            valid: None,
            transform: *tile.transform(),
        }
    }

    /// Projects any three 0-based band indices `[r, g, b]` into an 8-bit RGB [`ImageTile`]
    /// using `stretch` (for example visualizing or feeding RGB-only models from 4-band RGBN
    /// or Sentinel-2 multispectral tiles).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] if any band index is out of range or `stretch` is invalid.
    pub fn to_image_tile_rgb(
        &self,
        band_indices: [usize; 3],
        stretch: BandStretch,
    ) -> Result<ImageTile> {
        for &idx in &band_indices {
            if idx >= self.bands {
                return Err(Error::InvalidConfig(format!(
                    "band index {idx} out of range for {}-band RasterTile",
                    self.bands
                )));
            }
        }
        let r = self.band_slice(band_indices[0]).expect("validated band");
        let g = self.band_slice(band_indices[1]).expect("validated band");
        let b = self.band_slice(band_indices[2]).expect("validated band");
        let (rgb, _valid) = if let Some(valid) = self.valid.as_deref() {
            let mask_band = |src: &[f32]| -> Vec<f32> {
                src.iter()
                    .zip(valid.iter())
                    .map(|(&v, &ok)| if ok { v } else { f32::NAN })
                    .collect()
            };
            let rm = mask_band(r);
            let gm = mask_band(g);
            let bm = mask_band(b);
            normalize_rgb_f32([&rm, &gm, &bm], self.width, self.height, stretch)?
        } else {
            normalize_rgb_f32([r, g, b], self.width, self.height, stretch)?
        };
        ImageTile::new(self.width, self.height, rgb, self.transform)
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of spectral bands.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.bands
    }

    /// Planar CHW (`bands x height x width`) `f32` pixel buffer.
    #[must_use]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Slice for 0-based `band` (`width * height` values), or `None` if out of range.
    #[must_use]
    pub fn band_slice(&self, band: usize) -> Option<&[f32]> {
        if band >= self.bands {
            return None;
        }
        let hw = self.width * self.height;
        Some(&self.data[band * hw..(band + 1) * hw])
    }

    /// Optional per-pixel validity mask (`false` = NoData).
    #[must_use]
    pub fn valid(&self) -> Option<&[bool]> {
        self.valid.as_deref()
    }

    /// Tile affine geotransform.
    #[must_use]
    pub fn transform(&self) -> &GeoTransform {
        &self.transform
    }
}

/// A binary mask returned by a model for one tile, with its quality score.
#[derive(Debug, Clone)]
pub struct Mask {
    width: usize,
    height: usize,
    data: Vec<bool>,
    score: f32,
    stability_score: Option<f32>,
    low_res_logits: Option<MaskLogits>,
}

impl Mask {
    /// Creates a mask from row-by-row values and the model's score.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionOverflow`] when `width * height` does not
    /// fit in `usize`, and [`Error::BufferSize`] when `data` does not hold
    /// exactly that many values.
    pub fn new(width: usize, height: usize, data: Vec<bool>, score: f32) -> Result<Self> {
        let expected = buffer_len(width, height, 1)?;
        if data.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
            score,
            stability_score: None,
            low_res_logits: None,
        })
    }

    /// Attaches a SAM-style mask stability score to this mask.
    pub fn with_stability_score(mut self, stability_score: f32) -> Self {
        self.stability_score = Some(stability_score);
        self
    }

    /// Attaches raw low-resolution mask logits (e.g. `256 x 256`) for interactive refinement.
    pub fn with_low_res_logits(mut self, logits: MaskLogits) -> Self {
        self.low_res_logits = Some(logits);
        self
    }

    /// Raw low-resolution mask logits if supplied by the backend.
    #[must_use]
    pub fn low_res_logits(&self) -> Option<&MaskLogits> {
        self.low_res_logits.as_ref()
    }

    /// Drops any attached low-resolution mask logits to reclaim memory when iterative refinement
    /// is not needed (for example during automatic mask generation).
    pub fn clear_low_res_logits(&mut self) {
        self.low_res_logits = None;
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Row-major boolean mask buffer.
    pub fn data(&self) -> &[bool] {
        &self.data
    }

    /// Whether the pixel at (column, row) is inside the mask.
    ///
    /// Returns `false` for a pixel outside the mask's bounds.
    pub fn get(&self, col: usize, row: usize) -> bool {
        col < self.width && row < self.height && self.data[row * self.width + col]
    }

    /// The model's predicted quality for this mask.
    pub fn score(&self) -> f32 {
        self.score
    }

    /// Optional stability score computed from raw mask logits.
    pub fn stability_score(&self) -> Option<f32> {
        self.stability_score
    }

    /// Number of pixels inside the mask.
    pub fn area(&self) -> usize {
        self.data.iter().filter(|&&v| v).count()
    }

    /// Tight bounding box of foreground pixels, or `None` when the mask is empty.
    pub fn bbox(&self) -> Option<PixelBox> {
        let mut col_min = usize::MAX;
        let mut row_min = usize::MAX;
        let mut col_max = 0;
        let mut row_max = 0;
        let mut any = false;
        for row in 0..self.height {
            let row_start = row * self.width;
            for col in 0..self.width {
                if self.data[row_start + col] {
                    any = true;
                    col_min = col_min.min(col);
                    row_min = row_min.min(row);
                    col_max = col_max.max(col + 1);
                    row_max = row_max.max(row + 1);
                }
            }
        }
        any.then_some(PixelBox {
            col_min,
            row_min,
            col_max,
            row_max,
        })
    }

    /// Pixel-level intersection over union with another mask of the same shape.
    ///
    /// Returns `0.0` when the masks have different dimensions or both are empty.
    pub fn iou(&self, other: &Self) -> f32 {
        if self.width != other.width || self.height != other.height {
            return 0.0;
        }
        let (Some(b1), Some(b2)) = (self.bbox(), other.bbox()) else {
            return 0.0;
        };
        self.iou_with_boxes(b1, self.area(), other, b2, other.area())
    }

    /// Fast pixel-level intersection over union using precomputed bounding boxes
    /// and pixel areas, scanning only the intersection of the two boxes.
    pub fn iou_with_boxes(
        &self,
        self_box: PixelBox,
        self_area: usize,
        other: &Self,
        other_box: PixelBox,
        other_area: usize,
    ) -> f32 {
        if self.width != other.width || self.height != other.height {
            return 0.0;
        }
        let c0 = self_box.col_min.max(other_box.col_min);
        let r0 = self_box.row_min.max(other_box.row_min);
        let c1 = self_box.col_max.min(other_box.col_max).min(self.width);
        let r1 = self_box.row_max.min(other_box.row_max).min(self.height);
        if c0 >= c1 || r0 >= r1 {
            return 0.0;
        }
        let mut inter = 0usize;
        for row in r0..r1 {
            let row_off = row * self.width;
            for col in c0..c1 {
                let idx = row_off + col;
                if self.data[idx] && other.data[idx] {
                    inter += 1;
                }
            }
        }
        let union = (self_area as u128 + other_area as u128).saturating_sub(inter as u128);
        if union == 0 {
            0.0
        } else {
            (inter as f64 / union as f64) as f32
        }
    }

    /// Extracts the mask cropped tightly to `bbox` in row-major order.
    pub fn crop(&self, bbox: PixelBox) -> Vec<bool> {
        let c0 = bbox.col_min.min(self.width);
        let r0 = bbox.row_min.min(self.height);
        let c1 = bbox.col_max.min(self.width);
        let r1 = bbox.row_max.min(self.height);
        let w = c1.saturating_sub(c0);
        let h = r1.saturating_sub(r0);
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(w * h);
        for row in r0..r1 {
            let start = row * self.width + c0;
            out.extend_from_slice(&self.data[start..start + w]);
        }
        out
    }

    /// Clears mask pixels where `valid[i]` is `false` (for example raster NoData).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferSize`] when `valid.len() != width * height`.
    pub fn apply_valid_mask(&mut self, valid: &[bool]) -> Result<()> {
        if valid.len() != self.data.len() {
            return Err(Error::BufferSize {
                expected: self.data.len(),
                actual: valid.len(),
            });
        }
        for (m, &ok) in self.data.iter_mut().zip(valid.iter()) {
            if !ok {
                *m = false;
            }
        }
        Ok(())
    }

    /// Returns `true` if any foreground pixel lies within `margin` pixels of any
    /// enabled edge (used to suppress objects clipped by internal tile seams).
    pub fn touches_border(
        &self,
        margin: usize,
        check_left: bool,
        check_top: bool,
        check_right: bool,
        check_bottom: bool,
    ) -> bool {
        let Some(bbox) = self.bbox() else {
            return false;
        };
        if check_left && bbox.col_min <= margin {
            return true;
        }
        if check_top && bbox.row_min <= margin {
            return true;
        }
        if check_right && bbox.col_max >= self.width.saturating_sub(margin) {
            return true;
        }
        if check_bottom && bbox.row_max >= self.height.saturating_sub(margin) {
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_rejects_wrong_buffer_size() {
        let gt = GeoTransform::north_up(0.0, 0.0, 1.0, 1.0);
        let err = ImageTile::new(2, 2, vec![0; 11], gt).unwrap_err();
        assert!(matches!(
            err,
            Error::BufferSize {
                expected: 12,
                actual: 11
            }
        ));
    }

    #[test]
    fn overflowing_dimensions_are_an_error() {
        let gt = GeoTransform::north_up(0.0, 0.0, 1.0, 1.0);
        let huge = 1usize << (usize::BITS - 1);
        assert!(matches!(
            ImageTile::new(huge, 2, Vec::new(), gt),
            Err(Error::DimensionOverflow { .. })
        ));
        assert!(matches!(
            Mask::new(huge, 2, Vec::new(), 1.0),
            Err(Error::DimensionOverflow { .. })
        ));
    }

    #[test]
    fn mask_lookup_area_bbox_and_iou() {
        let mask = Mask::new(
            3,
            3,
            vec![false, false, false, false, true, true, false, true, false],
            0.9,
        )
        .unwrap()
        .with_stability_score(0.95);
        assert!(mask.get(1, 1));
        assert!(!mask.get(0, 0));
        assert!(!mask.get(5, 5));
        assert_eq!(mask.area(), 3);
        assert_eq!(mask.stability_score(), Some(0.95));
        assert_eq!(
            mask.bbox(),
            Some(PixelBox {
                col_min: 1,
                row_min: 1,
                col_max: 3,
                row_max: 3,
            })
        );

        let other = Mask::new(
            3,
            3,
            vec![false, false, false, false, true, false, false, true, true],
            0.8,
        )
        .unwrap();
        assert!((mask.iou(&other) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mask_apply_valid_mask_clears_nodata() {
        let mut mask = Mask::new(2, 2, vec![true, true, true, false], 0.9).unwrap();
        mask.apply_valid_mask(&[true, false, true, true]).unwrap();
        assert_eq!(mask.data(), &[true, false, true, false]);
    }

    #[test]
    fn mask_crop_handles_out_of_bounds_and_inverted_boxes() {
        let mask = Mask::new(10, 10, vec![true; 100], 0.9).unwrap();
        assert!(
            mask.crop(PixelBox {
                col_min: 15,
                row_min: 9,
                col_max: 20,
                row_max: 10,
            })
            .is_empty()
        );
        assert!(
            mask.crop(PixelBox {
                col_min: usize::MAX,
                row_min: 0,
                col_max: usize::MAX,
                row_max: 1,
            })
            .is_empty()
        );
        assert!(
            mask.crop(PixelBox {
                col_min: 8,
                row_min: 8,
                col_max: 4,
                row_max: 4,
            })
            .is_empty()
        );
    }

    #[test]
    fn mask_iou_with_boxes_handles_inconsistent_and_large_areas() {
        let mask = Mask::new(2, 2, vec![true; 4], 0.9).unwrap();
        let full = PixelBox {
            col_min: 0,
            row_min: 0,
            col_max: 2,
            row_max: 2,
        };
        // Should not underflow or overflow even with mismatched caller-supplied areas.
        let iou_small = mask.iou_with_boxes(full, 0, &mask, full, 0);
        assert_eq!(iou_small, 0.0);
        let iou_huge = mask.iou_with_boxes(full, usize::MAX, &mask, full, usize::MAX);
        assert!(iou_huge.is_finite() && iou_huge >= 0.0);
    }

    #[test]
    fn raster_tile_supports_multispectral_bands_and_rgb_projection() {
        let gt = GeoTransform::north_up(0.0, 2.0, 1.0, 1.0);
        // 2x2 4-band RGBN tile (bands 0..4).
        let mut data = Vec::with_capacity(16);
        data.extend_from_slice(&[10.0, 20.0, 30.0, 40.0]); // R
        data.extend_from_slice(&[50.0, 60.0, 70.0, 80.0]); // G
        data.extend_from_slice(&[90.0, 100.0, 110.0, 120.0]); // B
        data.extend_from_slice(&[200.0, 210.0, 220.0, 230.0]); // NIR
        let rt = RasterTile::new(2, 2, 4, data, gt)
            .unwrap()
            .with_valid(vec![true, true, true, false])
            .unwrap();
        assert_eq!(rt.bands(), 4);
        assert_eq!(rt.band_slice(3).unwrap(), &[200.0, 210.0, 220.0, 230.0]);
        assert!(rt.band_slice(4).is_none());

        // Project NIR-R-G false color into an 8-bit ImageTile.
        let rgb = rt
            .to_image_tile_rgb([3, 0, 1], BandStretch::PassThroughU8)
            .unwrap();
        assert_eq!(rgb.rgb()[0..3], [200, 10, 50]);
        // Pixel 3 is invalid (NoData), so it maps to 0.
        assert_eq!(rgb.rgb()[9..12], [0, 0, 0]);

        // Round-trip ImageTile -> RasterTile.
        let promoted = RasterTile::from_image_tile(&rgb);
        assert_eq!(promoted.bands(), 3);
        assert_eq!(promoted.band_slice(0).unwrap()[0], 200.0);

        // Zero bands and out-of-range band projection are rejected.
        assert!(RasterTile::new(2, 2, 0, vec![], gt).is_err());
        assert!(
            rt.to_image_tile_rgb([4, 0, 1], BandStretch::PassThroughU8)
                .is_err()
        );
    }

    #[test]
    fn mask_logits_round_trip_on_mask() {
        let logits = MaskLogits::new(2, 2, vec![1.5, -1.5, 0.5, -0.5]).unwrap();
        assert!(MaskLogits::new(2, 2, vec![1.0]).is_err());
        let mask = Mask::new(2, 2, vec![true, false, true, false], 0.9)
            .unwrap()
            .with_low_res_logits(logits.clone());
        assert_eq!(mask.low_res_logits(), Some(&logits));
    }
}
