use geoai_core::{
    BandStretch, GeoTransform, ImageTile, PixelPrompt, PixelWindow, Prompt, normalize_rgb_f32,
};
use serde::Serialize;
use terrio::crs::SpatialRef;
use terrio::raster::DataType;
use terrio::{FloatReadOptions, LazyRaster, Window};

use crate::{GeoAiError, Result};

/// Summary metadata for an opened georeferenced raster.
#[derive(Debug, Clone, Serialize)]
pub struct RasterInfo {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Number of bands.
    pub bands: usize,
    /// Data type name (for example `"UInt8"` or `"UInt16"`).
    pub data_type: String,
    /// Human-readable CRS label.
    pub crs_label: String,
    /// Authority code such as `"EPSG:32610"`, if known.
    pub crs_authority: Option<String>,
    /// GDAL-order affine geotransform `[origin_x, px_w, rot_x, origin_y, rot_y, px_h]`.
    pub geotransform: [f64; 6],
    /// Axis-aligned map bounds `[min_x, min_y, max_x, max_y]`.
    pub bounds: [f64; 4],
    /// Overview sizes `(width, height)` stored in the file.
    pub overviews: Vec<(usize, usize)>,
}

/// Options controlling how raster windows are read and normalized into RGB tiles.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RasterReadConfig {
    /// 1-based band indices `[red, green, blue]`. When `None`, picks `[1, 2, 3]`
    /// for multi-band rasters or `[1, 1, 1]` for single-band rasters.
    pub bands: Option<[usize; 3]>,
    /// Stretch strategy for converting pixel values to 8-bit RGB. When `None`,
    /// uses `PassThroughU8` for 8-bit rasters and 2% to 98% percentile stretch
    /// for wider integer or floating-point rasters.
    pub stretch: Option<BandStretch>,
    /// Optional 0-based overview level to read instead of full resolution.
    pub overview: Option<usize>,
}

/// A lazily opened local or remote georeferenced raster (GeoTIFF / COG / etc.).
pub struct GeoRaster {
    inner: LazyRaster,
}

impl GeoRaster {
    /// Opens a local file or remote URL (`http://`, `https://`, `s3://`, `gs://`, `az://`)
    /// lazily via `terrio::open_raster_lazy`.
    ///
    /// # Errors
    ///
    /// Returns [`GeoAiError::Terrio`] if the dataset cannot be opened.
    pub fn open(path: &str) -> Result<Self> {
        let inner = terrio::open_raster_lazy(path)?;
        Ok(Self { inner })
    }

    /// Width of the full-resolution raster in pixels.
    pub fn width(&self) -> usize {
        self.inner.width()
    }

    /// Height of the full-resolution raster in pixels.
    pub fn height(&self) -> usize {
        self.inner.height()
    }

    /// Number of bands in the raster.
    pub fn band_count(&self) -> usize {
        self.inner.band_count()
    }

    /// Affine geotransform of the full-resolution raster.
    pub fn geo_transform(&self) -> GeoTransform {
        GeoTransform(self.inner.geo_transform())
    }

    /// Spatial reference of the raster.
    pub fn crs(&self) -> SpatialRef {
        self.inner.crs()
    }

    /// Returns a serializable summary of raster dimensions, CRS, and bounds.
    pub fn info(&self) -> RasterInfo {
        let gt = self.geo_transform();
        let (min_x, min_y, max_x, max_y) = gt.bounds(self.width(), self.height());
        let crs = self.crs();
        RasterInfo {
            width: self.width(),
            height: self.height(),
            bands: self.band_count(),
            data_type: format!("{:?}", self.inner.data_type()),
            crs_label: crs.label(),
            crs_authority: crs.authority_code(),
            geotransform: gt.0,
            bounds: [min_x, min_y, max_x, max_y],
            overviews: self.inner.overviews(),
        }
    }

    /// Resolves effective dimensions and geotransform for the selected overview level.
    pub fn level_geometry(&self, overview: Option<usize>) -> Result<(usize, usize, GeoTransform)> {
        let base_w = self.width();
        let base_h = self.height();
        let base_gt = self.geo_transform();
        let Some(ovr_idx) = overview else {
            return Ok((base_w, base_h, base_gt));
        };
        let overviews = self.inner.overviews();
        let &(ovr_w, ovr_h) = overviews.get(ovr_idx).ok_or_else(|| {
            GeoAiError::InvalidInput(format!(
                "overview {ovr_idx} does not exist (raster has {} overviews)",
                overviews.len()
            ))
        })?;
        let sx = base_w as f64 / ovr_w as f64;
        let sy = base_h as f64 / ovr_h as f64;
        let c = base_gt.0;
        let gt = GeoTransform([c[0], c[1] * sx, c[2] * sy, c[3], c[4] * sx, c[5] * sy]);
        Ok((ovr_w, ovr_h, gt))
    }

    /// Reads `window` lazily and normalizes it into an 8-bit RGB [`ImageTile`]
    /// along with a per-pixel validity mask (`false` on NoData / masked pixels).
    ///
    /// # Errors
    ///
    /// Returns an error when bands are out of range, the window is outside the
    /// raster, or I/O fails.
    pub fn read_tile(
        &mut self,
        window: PixelWindow,
        config: &RasterReadConfig,
    ) -> Result<(ImageTile, Vec<bool>)> {
        let band_count = self.band_count();
        if band_count == 0 {
            return Err(GeoAiError::InvalidInput("raster has no bands".into()));
        }

        let requested = match config.bands {
            Some(b) => b,
            None if band_count >= 3 => [1, 2, 3],
            None => [1, 1, 1],
        };
        for &b in &requested {
            if b == 0 || b > band_count {
                return Err(GeoAiError::InvalidInput(format!(
                    "band {b} is out of range (raster has {band_count} band(s))"
                )));
            }
        }

        // Deduplicate band reads (e.g. grayscale [1, 1, 1] reads band 1 once).
        let mut unique_bands: Vec<usize> = Vec::with_capacity(3);
        let mut map_idx = [0usize; 3];
        for (slot, &b) in requested.iter().enumerate() {
            if let Some(pos) = unique_bands.iter().position(|&u| u == b) {
                map_idx[slot] = pos;
            } else {
                map_idx[slot] = unique_bands.len();
                unique_bands.push(b);
            }
        }

        let opts = FloatReadOptions {
            bands: unique_bands,
            overview: config.overview,
            unscale: false,
        };
        let terrio_win = Window::new(window.col_off, window.row_off, window.width, window.height);
        let data = self.inner.read_window_f32(terrio_win, &opts)?;
        let n = window.width * window.height;
        let band_slice = |idx: usize| &data[idx * n..(idx + 1) * n];

        let stretch = config.stretch.unwrap_or_else(|| {
            if self.inner.data_type() == DataType::U8 {
                BandStretch::PassThroughU8
            } else {
                BandStretch::default()
            }
        });

        let (rgb, valid) = normalize_rgb_f32(
            [
                band_slice(map_idx[0]),
                band_slice(map_idx[1]),
                band_slice(map_idx[2]),
            ],
            window.width,
            window.height,
            stretch,
        )?;

        let (_, _, level_gt) = self.level_geometry(config.overview)?;
        let tile_gt = window.sub_transform(&level_gt);
        let tile = ImageTile::new(window.width, window.height, rgb, tile_gt)?;
        Ok((tile, valid))
    }

    /// Computes a clamped [`PixelWindow`] of up to `tile_size x tile_size` pixels
    /// centered around `prompts` (in the raster's CRS) so sparse prompt queries
    /// only fetch the required tiles from a large COG.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts` is empty, the geotransform is singular, or
    /// the prompts fall completely outside the raster.
    pub fn window_for_prompts(
        &self,
        prompts: &[Prompt],
        tile_size: usize,
        overview: Option<usize>,
    ) -> Result<PixelWindow> {
        if prompts.is_empty() {
            return Err(GeoAiError::InvalidInput(
                "at least one prompt is required".into(),
            ));
        }
        if tile_size == 0 {
            return Err(GeoAiError::InvalidInput(
                "tile_size must be non-zero".into(),
            ));
        }

        let (level_w, level_h, level_gt) = self.level_geometry(overview)?;
        let mut col_min = f64::INFINITY;
        let mut row_min = f64::INFINITY;
        let mut col_max = f64::NEG_INFINITY;
        let mut row_max = f64::NEG_INFINITY;

        for prompt in prompts {
            match prompt.to_pixel(&level_gt)? {
                PixelPrompt::Point { col, row, .. } => {
                    col_min = col_min.min(col);
                    row_min = row_min.min(row);
                    col_max = col_max.max(col);
                    row_max = row_max.max(row);
                }
                PixelPrompt::Box {
                    col_min: c0,
                    row_min: r0,
                    col_max: c1,
                    row_max: r1,
                } => {
                    col_min = col_min.min(c0);
                    row_min = row_min.min(r0);
                    col_max = col_max.max(c1);
                    row_max = row_max.max(r1);
                }
            }
        }

        if col_max < 0.0 || row_max < 0.0 || col_min >= level_w as f64 || row_min >= level_h as f64
        {
            return Err(GeoAiError::InvalidInput(format!(
                "prompts fall outside raster pixel bounds ({level_w} x {level_h})"
            )));
        }

        // Expand around prompt span with generous context up to at least tile_size,
        // or larger if the prompt box itself exceeds tile_size.
        let span_w = (col_max - col_min).ceil().max(1.0) as usize;
        let span_h = (row_max - row_min).ceil().max(1.0) as usize;
        let target_w = span_w
            .saturating_add(tile_size / 2)
            .max(tile_size)
            .min(level_w);
        let target_h = span_h
            .saturating_add(tile_size / 2)
            .max(tile_size)
            .min(level_h);

        let center_c = 0.5 * (col_min + col_max);
        let center_r = 0.5 * (row_min + row_max);

        let col_off = (center_c - target_w as f64 / 2.0)
            .round()
            .clamp(0.0, (level_w - target_w) as f64) as usize;
        let row_off = (center_r - target_h as f64 / 2.0)
            .round()
            .clamp(0.0, (level_h - target_h) as f64) as usize;

        Ok(PixelWindow {
            col_off,
            row_off,
            width: target_w,
            height: target_h,
        })
    }

    /// Converts a map-space bounding box `(min_x, min_y, max_x, max_y)` in the
    /// raster CRS into a clamped [`PixelWindow`].
    ///
    /// # Errors
    ///
    /// Returns an error if the transform is singular or the AOI does not overlap
    /// the raster.
    pub fn window_for_bounds(
        &self,
        bounds: (f64, f64, f64, f64),
        overview: Option<usize>,
    ) -> Result<PixelWindow> {
        let (level_w, level_h, level_gt) = self.level_geometry(overview)?;
        let (x0, y0, x1, y1) = bounds;
        let prompt = Prompt::Box { x0, y0, x1, y1 };
        let PixelPrompt::Box {
            col_min,
            row_min,
            col_max,
            row_max,
        } = prompt.to_pixel(&level_gt)?
        else {
            unreachable!()
        };

        let c0 = col_min.floor().clamp(0.0, level_w as f64) as usize;
        let r0 = row_min.floor().clamp(0.0, level_h as f64) as usize;
        let c1 = col_max.ceil().clamp(0.0, level_w as f64) as usize;
        let r1 = row_max.ceil().clamp(0.0, level_h as f64) as usize;

        if c1 <= c0 || r1 <= r0 {
            return Err(GeoAiError::InvalidInput(
                "AOI bounds do not intersect the raster".into(),
            ));
        }

        Ok(PixelWindow {
            col_off: c0,
            row_off: r0,
            width: c1 - c0,
            height: r1 - r0,
        })
    }
}
