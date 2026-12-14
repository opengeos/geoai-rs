use crate::{GeoTransform, Result};

/// A prompt in map coordinates, as a user or an agent gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prompt {
    /// A point; `foreground` is false for a point marking what to exclude.
    Point { x: f64, y: f64, foreground: bool },
    /// A map-aligned rectangle given by two opposite corners.
    Box { x0: f64, y0: f64, x1: f64, y1: f64 },
}

/// A prompt in pixel coordinates of one image tile, as a model takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PixelPrompt {
    /// A point at (column, row).
    Point {
        col: f64,
        row: f64,
        foreground: bool,
    },
    /// A box with its top-left corner first.
    Box {
        col_min: f64,
        row_min: f64,
        col_max: f64,
        row_max: f64,
    },
}

impl Prompt {
    /// Converts this prompt to pixel coordinates with the given transform.
    ///
    /// A box becomes the pixel bounding box of all four corners of the map
    /// rectangle, so it covers the whole rectangle under a rotated or skewed
    /// transform and does not depend on which diagonal it was built from.
    ///
    /// # Errors
    ///
    /// Returns an error when the transform cannot be inverted.
    pub fn to_pixel(&self, transform: &GeoTransform) -> Result<PixelPrompt> {
        match *self {
            Prompt::Point { x, y, foreground } => {
                let (col, row) = transform.map_to_pixel(x, y)?;
                Ok(PixelPrompt::Point {
                    col,
                    row,
                    foreground,
                })
            }
            Prompt::Box { x0, y0, x1, y1 } => {
                let mut col_min = f64::INFINITY;
                let mut row_min = f64::INFINITY;
                let mut col_max = f64::NEG_INFINITY;
                let mut row_max = f64::NEG_INFINITY;
                for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                    let (col, row) = transform.map_to_pixel(x, y)?;
                    col_min = col_min.min(col);
                    row_min = row_min.min(row);
                    col_max = col_max.max(col);
                    row_max = row_max.max(row);
                }
                Ok(PixelPrompt::Box {
                    col_min,
                    row_min,
                    col_max,
                    row_max,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_corners_are_ordered_in_pixel_space() {
        // North-up: a larger y on the map is a smaller row in the image.
        let gt = GeoTransform::north_up(0.0, 100.0, 1.0, 1.0);
        let prompt = Prompt::Box {
            x0: 10.0,
            y0: 90.0,
            x1: 20.0,
            y1: 80.0,
        };
        assert_eq!(
            prompt.to_pixel(&gt).unwrap(),
            PixelPrompt::Box {
                col_min: 10.0,
                row_min: 10.0,
                col_max: 20.0,
                row_max: 20.0,
            }
        );
    }

    #[test]
    fn skewed_box_covers_the_whole_rectangle_from_either_diagonal() {
        let gt = GeoTransform([0.0, 1.0, 1.0, 0.0, 1.0, -1.0]);
        let a = Prompt::Box {
            x0: 0.0,
            y0: 0.0,
            x1: 2.0,
            y1: 2.0,
        };
        let b = Prompt::Box {
            x0: 0.0,
            y0: 2.0,
            x1: 2.0,
            y1: 0.0,
        };
        let expected = PixelPrompt::Box {
            col_min: 0.0,
            row_min: -1.0,
            col_max: 2.0,
            row_max: 1.0,
        };
        assert_eq!(a.to_pixel(&gt).unwrap(), expected);
        assert_eq!(b.to_pixel(&gt).unwrap(), expected);
    }

    #[test]
    fn point_keeps_its_label() {
        let gt = GeoTransform::north_up(0.0, 100.0, 2.0, 2.0);
        let prompt = Prompt::Point {
            x: 4.0,
            y: 96.0,
            foreground: false,
        };
        assert_eq!(
            prompt.to_pixel(&gt).unwrap(),
            PixelPrompt::Point {
                col: 2.0,
                row: 2.0,
                foreground: false,
            }
        );
    }
}
