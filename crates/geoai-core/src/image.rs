use crate::{Error, GeoTransform, Result};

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
    /// Returns [`Error::BufferSize`] when `rgb` does not hold exactly
    /// `width * height * 3` bytes.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>, transform: GeoTransform) -> Result<Self> {
        let expected = width * height * 3;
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

/// A binary mask returned by a model for one tile, with its quality score.
#[derive(Debug, Clone)]
pub struct Mask {
    width: usize,
    height: usize,
    data: Vec<bool>,
    score: f32,
}

impl Mask {
    /// Creates a mask from row-by-row values and the model's score.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferSize`] when `data` does not hold exactly
    /// `width * height` values.
    pub fn new(width: usize, height: usize, data: Vec<bool>, score: f32) -> Result<Self> {
        if data.len() != width * height {
            return Err(Error::BufferSize {
                expected: width * height,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
            score,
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

    /// Number of pixels inside the mask.
    pub fn area(&self) -> usize {
        self.data.iter().filter(|&&v| v).count()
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
    fn mask_lookup_and_area() {
        let mask = Mask::new(2, 2, vec![true, false, false, true], 0.9).unwrap();
        assert!(mask.get(0, 0));
        assert!(!mask.get(1, 0));
        assert!(mask.get(1, 1));
        assert!(!mask.get(5, 5));
        assert_eq!(mask.area(), 2);
    }
}
