use crate::{Error, Result};

/// An affine transform from pixel to map coordinates, in GDAL order.
///
/// `x_map = c[0] + col * c[1] + row * c[2]` and
/// `y_map = c[3] + col * c[4] + row * c[5]`, where `col` and `row` are pixel
/// coordinates measured from the top-left corner of the raster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoTransform(pub [f64; 6]);

impl GeoTransform {
    /// Builds a north-up transform from the top-left corner and pixel size.
    ///
    /// `pixel_height` is the positive size of a pixel on the ground; the
    /// transform stores it negated, as north-up rasters do.
    pub fn north_up(origin_x: f64, origin_y: f64, pixel_width: f64, pixel_height: f64) -> Self {
        Self([origin_x, pixel_width, 0.0, origin_y, 0.0, -pixel_height])
    }

    /// Converts pixel coordinates (column, row) to map coordinates (x, y).
    pub fn pixel_to_map(&self, col: f64, row: f64) -> (f64, f64) {
        let c = self.0;
        (
            c[0] + col * c[1] + row * c[2],
            c[3] + col * c[4] + row * c[5],
        )
    }

    /// Converts map coordinates (x, y) to pixel coordinates (column, row).
    ///
    /// # Errors
    ///
    /// Returns [`Error::SingularTransform`] when the transform has no inverse.
    pub fn map_to_pixel(&self, x: f64, y: f64) -> Result<(f64, f64)> {
        let c = self.0;
        let det = c[1] * c[5] - c[2] * c[4];
        if det == 0.0 || !det.is_finite() {
            return Err(Error::SingularTransform);
        }
        let dx = x - c[0];
        let dy = y - c[3];
        Ok(((dx * c[5] - dy * c[2]) / det, (dy * c[1] - dx * c[4]) / det))
    }

    /// Returns the transform for a sub-window starting at `(col_off, row_off)`.
    pub fn sub_transform(&self, col_off: usize, row_off: usize) -> Self {
        let (origin_x, origin_y) = self.pixel_to_map(col_off as f64, row_off as f64);
        let c = self.0;
        Self([origin_x, c[1], c[2], origin_y, c[4], c[5]])
    }

    /// Returns the axis-aligned map bounds `(min_x, min_y, max_x, max_y)` of a
    /// raster with the given pixel dimensions.
    pub fn bounds(&self, width: usize, height: usize) -> (f64, f64, f64, f64) {
        let w = width as f64;
        let h = height as f64;
        let corners = [
            self.pixel_to_map(0.0, 0.0),
            self.pixel_to_map(w, 0.0),
            self.pixel_to_map(w, h),
            self.pixel_to_map(0.0, h),
        ];
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (x, y) in corners {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        (min_x, min_y, max_x, max_y)
    }

    /// Area of a single pixel in squared map units.
    pub fn pixel_area(&self) -> f64 {
        let c = self.0;
        (c[1] * c[5] - c[2] * c[4]).abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
    }

    #[test]
    fn north_up_round_trip() {
        let gt = GeoTransform::north_up(500_000.0, 4_200_000.0, 10.0, 10.0);
        assert_eq!(gt.pixel_to_map(0.0, 0.0), (500_000.0, 4_200_000.0));
        assert_eq!(gt.pixel_to_map(2.0, 3.0), (500_020.0, 4_199_970.0));
        let px = gt.map_to_pixel(500_020.0, 4_199_970.0).unwrap();
        assert!(close(px, (2.0, 3.0)));
    }

    #[test]
    fn rotated_round_trip() {
        let gt = GeoTransform([100.0, 2.0, 0.5, 200.0, 0.25, -3.0]);
        let map = gt.pixel_to_map(7.5, 4.25);
        let px = gt.map_to_pixel(map.0, map.1).unwrap();
        assert!(close(px, (7.5, 4.25)));
    }

    #[test]
    fn singular_transform_is_an_error() {
        let gt = GeoTransform([0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
        assert!(matches!(
            gt.map_to_pixel(1.0, 1.0),
            Err(Error::SingularTransform)
        ));
    }

    #[test]
    fn sub_transform_preserves_map_coordinates() {
        let gt = GeoTransform([100.0, 2.0, 0.5, 200.0, 0.25, -3.0]);
        let sub = gt.sub_transform(10, 20);
        assert!(close(
            sub.pixel_to_map(3.0, 4.0),
            gt.pixel_to_map(13.0, 24.0)
        ));
    }

    #[test]
    fn bounds_and_pixel_area() {
        let gt = GeoTransform::north_up(10.0, 50.0, 2.0, 5.0);
        assert_eq!(gt.bounds(10, 4), (10.0, 30.0, 30.0, 50.0));
        assert_eq!(gt.pixel_area(), 10.0);
    }
}
