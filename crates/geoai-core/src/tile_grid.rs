use crate::{Error, GeoTransform, Result};

/// A pixel window within a larger raster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelWindow {
    /// Starting column offset in the parent raster.
    pub col_off: usize,
    /// Starting row offset in the parent raster.
    pub row_off: usize,
    /// Width of the window in pixels.
    pub width: usize,
    /// Height of the window in pixels.
    pub height: usize,
}

impl PixelWindow {
    /// Exclusive right column in the parent raster.
    pub fn end_col(&self) -> usize {
        self.col_off + self.width
    }

    /// Exclusive bottom row in the parent raster.
    pub fn end_row(&self) -> usize {
        self.row_off + self.height
    }

    /// Returns the affine transform of this window given the parent raster's transform.
    pub fn sub_transform(&self, parent: &GeoTransform) -> GeoTransform {
        parent.sub_transform(self.col_off, self.row_off)
    }
}

/// Configuration for splitting a raster into overlapping tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGridConfig {
    /// Maximum tile edge length in pixels (typically `1024` for SAM).
    pub tile_size: usize,
    /// Minimum overlap between adjacent tiles in pixels.
    pub overlap: usize,
}

impl Default for TileGridConfig {
    fn default() -> Self {
        Self {
            tile_size: 1024,
            overlap: 128,
        }
    }
}

/// Planner that covers a raster or area of interest with overlapping [`PixelWindow`] tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGrid {
    aoi: PixelWindow,
    config: TileGridConfig,
}

impl TileGrid {
    /// Creates a tile grid covering a whole raster of size `width x height`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] when `width`, `height`, or `tile_size` is zero,
    /// or when `overlap >= tile_size`.
    pub fn new(width: usize, height: usize, config: TileGridConfig) -> Result<Self> {
        Self::for_window(
            PixelWindow {
                col_off: 0,
                row_off: 0,
                width,
                height,
            },
            config,
        )
    }

    /// Creates a tile grid covering an explicit pixel window.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] when the window has zero extent, `tile_size == 0`,
    /// or `overlap >= tile_size`, or [`Error::DimensionOverflow`] when `col_off + width`
    /// or `row_off + height` overflows `usize`.
    pub fn for_window(aoi: PixelWindow, config: TileGridConfig) -> Result<Self> {
        if aoi.width == 0 || aoi.height == 0 {
            return Err(Error::InvalidConfig(
                "raster or AOI dimensions must be non-zero".into(),
            ));
        }
        if aoi.col_off.checked_add(aoi.width).is_none()
            || aoi.row_off.checked_add(aoi.height).is_none()
        {
            return Err(Error::DimensionOverflow {
                width: aoi.width,
                height: aoi.height,
            });
        }
        if config.tile_size == 0 {
            return Err(Error::InvalidConfig("tile_size must be non-zero".into()));
        }
        if config.overlap >= config.tile_size {
            return Err(Error::InvalidConfig(format!(
                "overlap ({}) must be smaller than tile_size ({})",
                config.overlap, config.tile_size
            )));
        }
        Ok(Self { aoi, config })
    }

    /// Returns the AOI window covered by this grid.
    pub fn aoi(&self) -> PixelWindow {
        self.aoi
    }

    /// Returns the grid configuration.
    pub fn config(&self) -> TileGridConfig {
        self.config
    }

    /// Returns the total number of tiles in `O(1)` without allocating windows.
    #[must_use]
    pub fn tile_count(&self) -> usize {
        axis_count(self.aoi.width, self.config)
            .saturating_mul(axis_count(self.aoi.height, self.config))
    }

    /// Generates row-major overlapping tile windows covering the AOI.
    pub fn windows(&self) -> Vec<PixelWindow> {
        let cols = axis_ranges(self.aoi.col_off, self.aoi.width, self.config);
        let rows = axis_ranges(self.aoi.row_off, self.aoi.height, self.config);
        let mut out = Vec::with_capacity(cols.len() * rows.len());
        for &(row_off, height) in &rows {
            for &(col_off, width) in &cols {
                out.push(PixelWindow {
                    col_off,
                    row_off,
                    width,
                    height,
                });
            }
        }
        out
    }
}

fn axis_count(len: usize, cfg: TileGridConfig) -> usize {
    if len <= cfg.tile_size {
        return 1;
    }
    let stride = cfg.tile_size - cfg.overlap;
    let remaining = len - cfg.tile_size;
    1 + remaining.div_ceil(stride)
}

fn axis_ranges(start: usize, len: usize, cfg: TileGridConfig) -> Vec<(usize, usize)> {
    if len <= cfg.tile_size {
        return vec![(start, len)];
    }
    let stride = cfg.tile_size - cfg.overlap;
    let end = start + len;
    let last_start = end - cfg.tile_size;
    let mut ranges = Vec::with_capacity(axis_count(len, cfg));
    let mut pos = start;
    loop {
        if pos >= last_start {
            if ranges.last().copied() != Some((last_start, cfg.tile_size)) {
                ranges.push((last_start, cfg.tile_size));
            }
            break;
        }
        ranges.push((pos, cfg.tile_size));
        pos += stride;
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_raster_produces_single_tile() {
        let grid = TileGrid::new(
            512,
            300,
            TileGridConfig {
                tile_size: 1024,
                overlap: 128,
            },
        )
        .unwrap();
        assert_eq!(
            grid.windows(),
            vec![PixelWindow {
                col_off: 0,
                row_off: 0,
                width: 512,
                height: 300,
            }]
        );
    }

    #[test]
    fn large_raster_tiles_cover_every_pixel_with_overlap() {
        let grid = TileGrid::new(
            2000,
            1500,
            TileGridConfig {
                tile_size: 1024,
                overlap: 128,
            },
        )
        .unwrap();
        let windows = grid.windows();
        // Along X: [0..1024], [896..1920], [976..2000] -> 3 tiles
        // Along Y: [0..1024], [476..1500] -> 2 tiles
        assert_eq!(windows.len(), 6);
        assert_eq!(windows[0].col_off, 0);
        assert_eq!(windows[1].col_off, 896);
        assert_eq!(windows[2].end_col(), 2000);
        assert_eq!(windows[5].end_row(), 1500);
        // Adjacent tiles overlap by at least 128 px
        assert!(windows[0].end_col() - windows[1].col_off >= 128);
        assert!(windows[1].end_col() - windows[2].col_off >= 128);
        assert!(windows[0].end_row() - windows[3].row_off >= 128);
    }

    #[test]
    fn invalid_configs_are_rejected() {
        assert!(TileGrid::new(0, 100, TileGridConfig::default()).is_err());
        assert!(
            TileGrid::new(
                100,
                100,
                TileGridConfig {
                    tile_size: 64,
                    overlap: 64,
                }
            )
            .is_err()
        );
    }

    #[test]
    fn for_window_rejects_overflow_and_handles_high_offsets() {
        let cfg = TileGridConfig {
            tile_size: 1024,
            overlap: 128,
        };
        assert!(
            TileGrid::for_window(
                PixelWindow {
                    col_off: usize::MAX - 10,
                    row_off: 0,
                    width: 20,
                    height: 10,
                },
                cfg
            )
            .is_err()
        );

        let high = TileGrid::for_window(
            PixelWindow {
                col_off: usize::MAX - 2000,
                row_off: usize::MAX - 1500,
                width: 2000,
                height: 1500,
            },
            cfg,
        )
        .unwrap();
        let windows = high.windows();
        assert_eq!(high.tile_count(), windows.len());
        assert_eq!(windows.len(), 6);
        assert_eq!(windows.last().unwrap().end_col(), usize::MAX);
        assert_eq!(windows.last().unwrap().end_row(), usize::MAX);
    }

    #[test]
    fn tile_count_matches_windows_len() {
        for (w, h, ts, ov) in [
            (1, 1, 1024, 128),
            (1024, 1024, 1024, 128),
            (1025, 1025, 1024, 128),
            (2000, 1500, 1024, 128),
            (5000, 3000, 512, 64),
        ] {
            let grid = TileGrid::new(
                w,
                h,
                TileGridConfig {
                    tile_size: ts,
                    overlap: ov,
                },
            )
            .unwrap();
            assert_eq!(grid.tile_count(), grid.windows().len());
        }
    }
}
