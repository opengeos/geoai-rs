use crate::{Error, Result};

/// Strategy for mapping floating-point raster pixel values to 8-bit RGB (`0..=255`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandStretch {
    /// Clamp values directly into `[0.0, 255.0]` (best for already 8-bit RGB imagery).
    PassThroughU8,
    /// Stretch each band linearly from its observed `[min, max]` over valid pixels.
    MinMax,
    /// Stretch each band linearly between the given lower and upper percentiles in `[0.0, 100.0]`.
    Percentile { low: f32, high: f32 },
    /// Stretch all bands linearly from a fixed `[min, max]` range.
    FixedRange { min: f32, max: f32 },
    /// Stretch each RGB band linearly using its own precomputed `(min, max)` range.
    FixedPerBand { ranges: [(f32, f32); 3] },
}

impl Default for BandStretch {
    fn default() -> Self {
        Self::Percentile {
            low: 2.0,
            high: 98.0,
        }
    }
}

/// Computes the per-band `(min, max)` normalization ranges for three `f32` bands
/// over pixels where all three bands are simultaneously finite (joint RGB validity).
///
/// Useful for computing a consistent stretch once over a coarse overview or sample
/// window and reusing it across multiple tiles via [`BandStretch::FixedPerBand`].
///
/// # Errors
///
/// Returns [`Error::BufferSize`] when bands do not have equal lengths, or
/// [`Error::InvalidConfig`] when `stretch` parameters are invalid.
pub fn compute_rgb_ranges(bands: [&[f32]; 3], stretch: BandStretch) -> Result<[(f32, f32); 3]> {
    let pixel_count = bands[0].len();
    for band in &bands[1..] {
        if band.len() != pixel_count {
            return Err(Error::BufferSize {
                expected: pixel_count,
                actual: band.len(),
            });
        }
    }
    validate_stretch(stretch)?;
    Ok(match stretch {
        BandStretch::FixedPerBand { ranges } => ranges,
        BandStretch::PassThroughU8 => [(0.0, 255.0); 3],
        BandStretch::FixedRange { min, max } => [(min, max); 3],
        other => {
            let valid: Vec<bool> = (0..pixel_count)
                .map(|i| {
                    bands[0][i].is_finite() && bands[1][i].is_finite() && bands[2][i].is_finite()
                })
                .collect();
            [
                band_range_valid(bands[0], &valid, other),
                band_range_valid(bands[1], &valid, other),
                band_range_valid(bands[2], &valid, other),
            ]
        }
    })
}

/// Converts three `f32` band buffers (where non-finite values mark NoData) into
/// interleaved 8-bit RGB bytes plus a per-pixel validity mask.
///
/// A pixel is marked valid when all three bands at that pixel are finite.
///
/// # Errors
///
/// Returns [`Error::DimensionOverflow`] when `width * height` overflows,
/// [`Error::BufferSize`] when any band does not have length `width * height`,
/// or [`Error::InvalidConfig`] when the stretch parameters are invalid.
pub fn normalize_rgb_f32(
    bands: [&[f32]; 3],
    width: usize,
    height: usize,
    stretch: BandStretch,
) -> Result<(Vec<u8>, Vec<bool>)> {
    let pixel_count = width
        .checked_mul(height)
        .ok_or(Error::DimensionOverflow { width, height })?;
    let rgb_len = pixel_count
        .checked_mul(3)
        .ok_or(Error::DimensionOverflow { width, height })?;
    for band in bands {
        if band.len() != pixel_count {
            return Err(Error::BufferSize {
                expected: pixel_count,
                actual: band.len(),
            });
        }
    }

    let ranges = compute_rgb_ranges(bands, stretch)?;

    let mut rgb = vec![0u8; rgb_len];
    let mut valid = vec![false; pixel_count];

    for i in 0..pixel_count {
        let r = bands[0][i];
        let g = bands[1][i];
        let b = bands[2][i];
        if r.is_finite() && g.is_finite() && b.is_finite() {
            valid[i] = true;
            let base = i * 3;
            rgb[base] = scale_to_u8(r, ranges[0]);
            rgb[base + 1] = scale_to_u8(g, ranges[1]);
            rgb[base + 2] = scale_to_u8(b, ranges[2]);
        }
    }

    Ok((rgb, valid))
}

fn validate_stretch(stretch: BandStretch) -> Result<()> {
    match stretch {
        BandStretch::PassThroughU8 | BandStretch::MinMax => Ok(()),
        BandStretch::Percentile { low, high } => {
            if !low.is_finite() || !high.is_finite() || low < 0.0 || high > 100.0 || low >= high {
                return Err(Error::InvalidConfig(format!(
                    "invalid percentile range [{low}, {high}]"
                )));
            }
            Ok(())
        }
        BandStretch::FixedRange { min, max } => {
            if !min.is_finite() || !max.is_finite() || min >= max {
                return Err(Error::InvalidConfig(format!(
                    "invalid fixed stretch range [{min}, {max}]"
                )));
            }
            Ok(())
        }
        BandStretch::FixedPerBand { ranges } => {
            for (min, max) in ranges {
                if !min.is_finite() || !max.is_finite() || min > max {
                    return Err(Error::InvalidConfig(format!(
                        "invalid per-band stretch range [{min}, {max}]"
                    )));
                }
            }
            Ok(())
        }
    }
}

fn band_range_valid(band: &[f32], valid: &[bool], stretch: BandStretch) -> (f32, f32) {
    match stretch {
        BandStretch::PassThroughU8 => (0.0, 255.0),
        BandStretch::FixedRange { min, max } => (min, max),
        BandStretch::FixedPerBand { ranges } => ranges[0],
        BandStretch::MinMax => {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for (&v, &ok) in band.iter().zip(valid.iter()) {
                if ok {
                    min = min.min(v);
                    max = max.max(v);
                }
            }
            if min.is_finite() && max.is_finite() {
                (min, max)
            } else {
                (0.0, 1.0)
            }
        }
        BandStretch::Percentile { low, high } => {
            let mut values: Vec<f32> = band
                .iter()
                .zip(valid.iter())
                .filter_map(|(&v, &ok)| ok.then_some(v))
                .collect();
            if values.is_empty() {
                return (0.0, 1.0);
            }
            let n = values.len() - 1;
            let lo_idx = (((low / 100.0) * n as f32).round() as usize).min(n);
            let hi_idx = (((high / 100.0) * n as f32).round() as usize).min(n);
            let (_, lo_val, right) = values.select_nth_unstable_by(lo_idx, |a, b| a.total_cmp(b));
            let lo = *lo_val;
            let hi = if hi_idx == lo_idx {
                lo
            } else {
                let rel = hi_idx - lo_idx - 1;
                let (_, hi_val, _) = right.select_nth_unstable_by(rel, |a, b| a.total_cmp(b));
                *hi_val
            };
            (lo, hi)
        }
    }
}

fn scale_to_u8(value: f32, (min, max): (f32, f32)) -> u8 {
    let min_f = f64::from(min);
    let max_f = f64::from(max);
    let span = max_f - min_f;
    if span <= 0.0 || !span.is_finite() {
        return 0;
    }
    let norm = ((f64::from(value) - min_f) / span).clamp(0.0, 1.0);
    (norm * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_handles_nodata() {
        let r = [0.0, 128.0, 255.0, f32::NAN];
        let g = [10.0, 20.0, 30.0, 40.0];
        let b = [5.0, 15.0, 25.0, 35.0];
        let (rgb, valid) =
            normalize_rgb_f32([&r, &g, &b], 2, 2, BandStretch::PassThroughU8).unwrap();
        assert_eq!(valid, vec![true, true, true, false]);
        assert_eq!(&rgb[0..3], &[0, 10, 5]);
        assert_eq!(&rgb[6..9], &[255, 30, 25]);
        assert_eq!(&rgb[9..12], &[0, 0, 0]);
    }

    #[test]
    fn fixed_range_stretches_16bit_reflectance() {
        let band = [0.0, 5000.0, 10000.0, 15000.0];
        let (rgb, valid) = normalize_rgb_f32(
            [&band, &band, &band],
            2,
            2,
            BandStretch::FixedRange {
                min: 0.0,
                max: 10000.0,
            },
        )
        .unwrap();
        assert_eq!(valid, vec![true; 4]);
        assert_eq!(rgb[0], 0);
        assert_eq!(rgb[3], 128);
        assert_eq!(rgb[6], 255);
        assert_eq!(rgb[9], 255);
    }

    #[test]
    fn invalid_percentile_is_rejected() {
        let band = [1.0, 2.0];
        assert!(
            normalize_rgb_f32(
                [&band, &band, &band],
                2,
                1,
                BandStretch::Percentile {
                    low: 98.0,
                    high: 2.0
                }
            )
            .is_err()
        );
    }
}
