use crate::{GeoTransform, Result};

/// A prompt in map coordinates, as a user or an agent gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prompt {
    /// A point; `foreground` is false for a point marking what to exclude.
    Point { x: f64, y: f64, foreground: bool },
    /// A box given by two opposite corners.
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
    /// A box is returned with its corners ordered, whichever corners it was
    /// built from.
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
                let (c0, r0) = transform.map_to_pixel(x0, y0)?;
                let (c1, r1) = transform.map_to_pixel(x1, y1)?;
                Ok(PixelPrompt::Box {
                    col_min: c0.min(c1),
                    row_min: r0.min(r1),
                    col_max: c0.max(c1),
                    row_max: r0.max(r1),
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
