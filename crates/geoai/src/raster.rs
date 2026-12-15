use geoai_core::{
    BandStretch, GeoTransform, ImageTile, PixelPrompt, PixelWindow, Prompt, compute_rgb_ranges,
    normalize_rgb_f32,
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
    /// Data type name (for example `"U8"` or `"U16"`).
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

    fn resolve_bands(
        &self,
        config: &RasterReadConfig,
    ) -> Result<([usize; 3], Vec<usize>, [usize; 3])> {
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
        Ok((requested, unique_bands, map_idx))
    }

    fn effective_stretch(&self, config: &RasterReadConfig) -> BandStretch {
        config.stretch.unwrap_or_else(|| {
            if self.inner.data_type() == DataType::U8 {
                BandStretch::PassThroughU8
            } else {
                BandStretch::default()
            }
        })
    }

    /// Resolves the canonical 1-based `[R, G, B]` bands and effective stretch for caching.
    pub(crate) fn resolved_bands_and_stretch(
        &self,
        config: &RasterReadConfig,
    ) -> Result<([usize; 3], BandStretch)> {
        let (requested, _, _) = self.resolve_bands(config)?;
        Ok((requested, self.effective_stretch(config)))
    }

    /// Computes a consistent global [`BandStretch`] once across the raster (from
    /// the coarsest overview when available, or a centered sample window up to
    /// `1024 x 1024`) so multi-tile runs normalize overlapping tiles identically.
    ///
    /// Returns fixed stretches (`PassThroughU8`, `FixedRange`, `FixedPerBand`)
    /// immediately without reading pixels.
    ///
    /// # Errors
    ///
    /// Returns an error if band selection is invalid or the sample read fails.
    pub fn resolve_global_stretch(&mut self, config: &RasterReadConfig) -> Result<BandStretch> {
        let stretch = self.effective_stretch(config);
        match stretch {
            BandStretch::PassThroughU8
            | BandStretch::FixedRange { .. }
            | BandStretch::FixedPerBand { .. } => Ok(stretch),
            BandStretch::MinMax | BandStretch::Percentile { .. } => {
                let (_, unique_bands, map_idx) = self.resolve_bands(config)?;
                let overviews = self.inner.overviews();
                let coarsest_ovr = overviews
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(w, h))| w > 0 && h > 0)
                    .min_by_key(|&(_, &(w, h))| w.saturating_mul(h));
                let (sample_ovr, sample_win) = if let Some((coarsest, &(w, h))) = coarsest_ovr {
                    let sw = w.min(1024);
                    let sh = h.min(1024);
                    let col_off = (w - sw) / 2;
                    let row_off = (h - sh) / 2;
                    (Some(coarsest), Window::new(col_off, row_off, sw, sh))
                } else {
                    let (w, h, _) = self.level_geometry(config.overview)?;
                    let sw = w.min(1024);
                    let sh = h.min(1024);
                    let col_off = (w - sw) / 2;
                    let row_off = (h - sh) / 2;
                    (config.overview, Window::new(col_off, row_off, sw, sh))
                };
                let opts = FloatReadOptions {
                    bands: unique_bands,
                    overview: sample_ovr,
                    unscale: false,
                };
                let data = self.inner.read_window_f32(sample_win, &opts)?;
                let n = sample_win.width * sample_win.height;
                let band_slice = |idx: usize| &data[idx * n..(idx + 1) * n];
                let r_slice = band_slice(map_idx[0]);
                let g_slice = band_slice(map_idx[1]);
                let b_slice = band_slice(map_idx[2]);
                let any_valid = (0..n).any(|i| {
                    r_slice[i].is_finite() && g_slice[i].is_finite() && b_slice[i].is_finite()
                });
                if !any_valid {
                    return Ok(stretch);
                }
                let ranges = compute_rgb_ranges([r_slice, g_slice, b_slice], stretch)?;
                Ok(BandStretch::FixedPerBand { ranges })
            }
        }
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
        let (_, unique_bands, map_idx) = self.resolve_bands(config)?;

        let opts = FloatReadOptions {
            bands: unique_bands,
            overview: config.overview,
            unscale: false,
        };
        let terrio_win = Window::new(window.col_off, window.row_off, window.width, window.height);
        let data = self.inner.read_window_f32(terrio_win, &opts)?;
        let n = window.width * window.height;
        let band_slice = |idx: usize| &data[idx * n..(idx + 1) * n];

        let stretch = self.effective_stretch(config);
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

    /// Computes a clamped [`PixelWindow`] centered around `prompts` (in the
    /// raster's CRS) so sparse prompt queries only fetch the required tiles.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts` is empty, `tile_size == 0`, the transform
    /// is singular, or any prompt falls outside the raster bounds.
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

        for (idx, prompt) in prompts.iter().enumerate() {
            let (p_c0, p_r0, p_c1, p_r1) =
                validate_prompt_in_bounds(prompt, &level_gt, level_w, level_h, idx)?;
            col_min = col_min.min(p_c0);
            row_min = row_min.min(p_r0);
            col_max = col_max.max(p_c1);
            row_max = row_max.max(p_r1);
        }

        Ok(clamped_window_for_span(
            col_min, row_min, col_max, row_max, tile_size, level_w, level_h,
        ))
    }

    /// Groups prompts into one or more [`PixelWindow`] clusters of size up to
    /// `tile_size x tile_size` (expanding only if an individual prompt box is
    /// larger than `tile_size`) so widely scattered multi-box prompts do not
    /// force reading the entire raster into a single tile.
    ///
    /// Point prompts (or a single box + points refining one object) always stay
    /// in a single window. Independent box-only prompts that span wider than
    /// `tile_size` are greedily clustered into local `tile_size x tile_size`
    /// windows.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts` is empty, `tile_size == 0`, or any prompt
    /// lies outside the raster bounds.
    pub fn windows_for_prompts(
        &self,
        prompts: &[Prompt],
        tile_size: usize,
        overview: Option<usize>,
    ) -> Result<Vec<(PixelWindow, Vec<Prompt>)>> {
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
        let mut spans = Vec::with_capacity(prompts.len());
        let mut all_c0 = f64::INFINITY;
        let mut all_r0 = f64::INFINITY;
        let mut all_c1 = f64::NEG_INFINITY;
        let mut all_r1 = f64::NEG_INFINITY;
        let mut any_point = false;

        for (idx, prompt) in prompts.iter().enumerate() {
            if matches!(prompt, Prompt::Point { .. }) {
                any_point = true;
            }
            let span = validate_prompt_in_bounds(prompt, &level_gt, level_w, level_h, idx)?;
            all_c0 = all_c0.min(span.0);
            all_r0 = all_r0.min(span.1);
            all_c1 = all_c1.max(span.2);
            all_r1 = all_r1.max(span.3);
            spans.push((*prompt, span));
        }

        let total_w = (all_c1 - all_c0).ceil();
        let total_h = (all_r1 - all_r0).ceil();
        let max_span = tile_size as f64;
        if any_point || prompts.len() <= 1 || (total_w <= max_span && total_h <= max_span) {
            let win = clamped_window_for_span(
                all_c0, all_r0, all_c1, all_r1, tile_size, level_w, level_h,
            );
            return Ok(vec![(win, prompts.to_vec())]);
        }

        // Greedy spatial clustering of independent box prompts into <= tile_size clusters.
        // Leave a small margin so boxes are not flush against the window edge.
        let cluster_limit = (tile_size as f64 * 0.85).max(1.0);
        struct Cluster {
            c0: f64,
            r0: f64,
            c1: f64,
            r1: f64,
            prompts: Vec<Prompt>,
        }
        let mut clusters: Vec<Cluster> = Vec::new();
        for (prompt, (c0, r0, c1, r1)) in spans {
            let mut placed = false;
            for cl in &mut clusters {
                let nc0 = cl.c0.min(c0);
                let nr0 = cl.r0.min(r0);
                let nc1 = cl.c1.max(c1);
                let nr1 = cl.r1.max(r1);
                if (nc1 - nc0) <= cluster_limit && (nr1 - nr0) <= cluster_limit {
                    cl.c0 = nc0;
                    cl.r0 = nr0;
                    cl.c1 = nc1;
                    cl.r1 = nr1;
                    cl.prompts.push(prompt);
                    placed = true;
                    break;
                }
            }
            if !placed {
                clusters.push(Cluster {
                    c0,
                    r0,
                    c1,
                    r1,
                    prompts: vec![prompt],
                });
            }
        }

        Ok(clusters
            .into_iter()
            .map(|cl| {
                let win = clamped_window_for_span(
                    cl.c0, cl.r0, cl.c1, cl.r1, tile_size, level_w, level_h,
                );
                (win, cl.prompts)
            })
            .collect())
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
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(GeoAiError::InvalidInput(
                "AOI bounds coordinates must be finite".into(),
            ));
        }
        let mut col_min = f64::INFINITY;
        let mut row_min = f64::INFINITY;
        let mut col_max = f64::NEG_INFINITY;
        let mut row_max = f64::NEG_INFINITY;
        for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
            let (c, r) = level_gt.map_to_pixel(x, y)?;
            if !c.is_finite() || !r.is_finite() {
                return Err(GeoAiError::InvalidInput(
                    "AOI bounds mapped to non-finite pixel coordinates".into(),
                ));
            }
            col_min = col_min.min(c);
            row_min = row_min.min(r);
            col_max = col_max.max(c);
            row_max = row_max.max(r);
        }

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

fn validate_prompt_in_bounds(
    prompt: &Prompt,
    gt: &GeoTransform,
    level_w: usize,
    level_h: usize,
    idx: usize,
) -> Result<(f64, f64, f64, f64)> {
    let w = level_w as f64;
    let h = level_h as f64;
    match prompt.to_pixel(gt)? {
        PixelPrompt::Point { col, row, .. } => {
            if !col.is_finite()
                || !row.is_finite()
                || col < 0.0
                || row < 0.0
                || col >= w
                || row >= h
            {
                return Err(GeoAiError::InvalidInput(format!(
                    "prompt {idx} falls outside raster pixel bounds ({level_w} x {level_h})"
                )));
            }
            Ok((col, row, col, row))
        }
        PixelPrompt::Box {
            col_min,
            row_min,
            col_max,
            row_max,
        } => {
            if !col_min.is_finite()
                || !row_min.is_finite()
                || !col_max.is_finite()
                || !row_max.is_finite()
                || col_max <= 0.0
                || row_max <= 0.0
                || col_min >= w
                || row_min >= h
            {
                return Err(GeoAiError::InvalidInput(format!(
                    "box prompt {idx} falls outside raster pixel bounds ({level_w} x {level_h})"
                )));
            }
            Ok((
                col_min.clamp(0.0, w),
                row_min.clamp(0.0, h),
                col_max.clamp(0.0, w),
                row_max.clamp(0.0, h),
            ))
        }
    }
}

fn clamped_window_for_span(
    col_min: f64,
    row_min: f64,
    col_max: f64,
    row_max: f64,
    tile_size: usize,
    level_w: usize,
    level_h: usize,
) -> PixelWindow {
    // Compute the exact integer pixel range covering all prompts so even small
    // `tile_size` values never drop boundary prompts outside the returned window.
    let min_col = (col_min.floor() as isize).clamp(0, level_w.saturating_sub(1) as isize) as usize;
    let min_row = (row_min.floor() as isize).clamp(0, level_h.saturating_sub(1) as isize) as usize;
    let max_col_excl = ((col_max.floor() as isize) + 1).clamp(1, level_w as isize) as usize;
    let max_row_excl = ((row_max.floor() as isize) + 1).clamp(1, level_h as isize) as usize;

    let covered_w = max_col_excl.saturating_sub(min_col).max(1);
    let covered_h = max_row_excl.saturating_sub(min_row).max(1);

    let target_w = covered_w
        .saturating_add(tile_size / 2)
        .max(tile_size)
        .max(covered_w)
        .min(level_w);
    let target_h = covered_h
        .saturating_add(tile_size / 2)
        .max(tile_size)
        .max(covered_h)
        .min(level_h);

    let center_c = 0.5 * (min_col as f64 + max_col_excl as f64);
    let center_r = 0.5 * (min_row as f64 + max_row_excl as f64);

    let min_off_c = max_col_excl.saturating_sub(target_w);
    let max_off_c = min_col.min(level_w - target_w);
    let min_off_r = max_row_excl.saturating_sub(target_h);
    let max_off_r = min_row.min(level_h - target_h);

    let col_off = ((center_c - target_w as f64 / 2.0).round() as isize)
        .clamp(min_off_c as isize, max_off_c as isize) as usize;
    let row_off = ((center_r - target_h as f64 / 2.0).round() as isize)
        .clamp(min_off_r as isize, max_off_r as isize) as usize;

    PixelWindow {
        col_off,
        row_off,
        width: target_w,
        height: target_h,
    }
}

/// Number of tiles buffered ahead by the background prefetch thread.
const TILE_PREFETCH_DEPTH: usize = 2;

type TileItem = Result<(usize, PixelWindow, ImageTile, Vec<bool>)>;
type TilePairItem = Result<(
    usize,
    PixelWindow,
    ImageTile,
    Vec<bool>,
    ImageTile,
    Vec<bool>,
)>;

/// Reads `windows` from `raster` in deterministic order, overlapping disk or remote COG
/// I/O on a scoped background thread (bounded to [`TILE_PREFETCH_DEPTH`] buffered tiles)
/// with the caller's inference callback `f`.
pub(crate) fn for_each_prefetched_tile<F>(
    raster: &mut GeoRaster,
    windows: &[PixelWindow],
    config: &RasterReadConfig,
    mut f: F,
) -> Result<()>
where
    F: FnMut(usize, PixelWindow, ImageTile, Vec<bool>) -> Result<()>,
{
    if windows.len() <= 1 {
        for (tile_idx, &window) in windows.iter().enumerate() {
            let (tile, valid) = raster.read_tile(window, config)?;
            f(tile_idx, window, tile, valid)?;
        }
        return Ok(());
    }

    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<TileItem>(TILE_PREFETCH_DEPTH);
        scope.spawn(move || {
            for (tile_idx, &window) in windows.iter().enumerate() {
                let item = raster
                    .read_tile(window, config)
                    .map(|(tile, valid)| (tile_idx, window, tile, valid));
                let is_err = item.is_err();
                if tx.send(item).is_err() || is_err {
                    break;
                }
            }
        });

        let mut outcome = Ok(());
        for item in &rx {
            match item.and_then(|(tile_idx, window, tile, valid)| f(tile_idx, window, tile, valid))
            {
                Ok(()) => {}
                Err(err) => {
                    outcome = Err(err);
                    break;
                }
            }
        }
        // Drop the receiver before exiting the scope so the prefetch thread exits at its
        // next send (after any in-flight tile read completes) if `outcome` broke early.
        drop(rx);
        outcome
    })
}

/// Reads matching `windows` from `before` and `after` rasters in deterministic order,
/// overlapping tile I/O on a scoped background thread with the caller's inference callback.
pub(crate) fn for_each_prefetched_tile_pair<F>(
    before: &mut GeoRaster,
    after: &mut GeoRaster,
    windows: &[PixelWindow],
    config: &RasterReadConfig,
    mut f: F,
) -> Result<()>
where
    F: FnMut(usize, PixelWindow, ImageTile, Vec<bool>, ImageTile, Vec<bool>) -> Result<()>,
{
    if windows.len() <= 1 {
        for (tile_idx, &window) in windows.iter().enumerate() {
            let (b_tile, b_valid) = before.read_tile(window, config)?;
            let (a_tile, a_valid) = after.read_tile(window, config)?;
            f(tile_idx, window, b_tile, b_valid, a_tile, a_valid)?;
        }
        return Ok(());
    }

    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<TilePairItem>(TILE_PREFETCH_DEPTH);
        scope.spawn(move || {
            for (tile_idx, &window) in windows.iter().enumerate() {
                let item = before.read_tile(window, config).and_then(|(bt, bv)| {
                    after
                        .read_tile(window, config)
                        .map(|(at, av)| (tile_idx, window, bt, bv, at, av))
                });
                let is_err = item.is_err();
                if tx.send(item).is_err() || is_err {
                    break;
                }
            }
        });

        let mut outcome = Ok(());
        for item in &rx {
            match item
                .and_then(|(tile_idx, window, bt, bv, at, av)| f(tile_idx, window, bt, bv, at, av))
            {
                Ok(()) => {}
                Err(err) => {
                    outcome = Err(err);
                    break;
                }
            }
        }
        drop(rx);
        outcome
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use geoai_core::{TileGrid, TileGridConfig};
    use terrio::crs::SpatialRef;
    use terrio::raster::{DataType, Raster, RasterData};
    use terrio::{RasterDataset, RasterWriteOptions};

    #[test]
    fn prefetched_tile_reads_match_sequential_order_and_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi_tile.tif");
        let (w, h) = (32usize, 32usize);
        let mut data = vec![0u8; w * h * 3];
        for b in 0..3 {
            for r in 0..h {
                for c in 0..w {
                    data[b * w * h + r * w + c] = ((r * 7 + c * 3 + b * 41) % 251) as u8;
                }
            }
        }
        let crs = SpatialRef::from_epsg(32610).unwrap();
        let raster = Raster {
            cols: w,
            rows: h,
            bands: 3,
            x_min: 500_000.0,
            y_min: 4_199_968.0,
            cell_size_x: 1.0,
            cell_size_y: 1.0,
            nodata: f64::NAN,
            data_type: DataType::U8,
            crs: crs.to_crs_info(),
            metadata: Vec::new(),
            data: RasterData::U8(data),
        };
        let mut ds = RasterDataset::new(raster, true);
        ds.set_geo_transform([500_000.0, 1.0, 0.0, 4_200_000.0, 0.0, -1.0]);
        terrio::write_raster_dataset(&ds, path.to_str().unwrap(), &RasterWriteOptions::default())
            .unwrap();

        let grid = TileGrid::new(
            w,
            h,
            TileGridConfig {
                tile_size: 16,
                overlap: 4,
            },
        )
        .unwrap();
        let windows = grid.windows();
        assert!(windows.len() >= 4);

        let cfg = RasterReadConfig::default();
        let mut seq_raster = GeoRaster::open(path.to_str().unwrap()).unwrap();
        let mut expected = Vec::new();
        for (idx, &win) in windows.iter().enumerate() {
            let (tile, valid) = seq_raster.read_tile(win, &cfg).unwrap();
            expected.push((idx, win, tile.rgb().to_vec(), valid));
        }

        let mut pre_raster = GeoRaster::open(path.to_str().unwrap()).unwrap();
        let mut actual = Vec::new();
        for_each_prefetched_tile(&mut pre_raster, &windows, &cfg, |idx, win, tile, valid| {
            actual.push((idx, win, tile.rgb().to_vec(), valid));
            Ok(())
        })
        .unwrap();

        assert_eq!(actual, expected);

        // Verify paired prefetch (`change_detect_rasters`) matches sequential order too.
        let mut pre_before = GeoRaster::open(path.to_str().unwrap()).unwrap();
        let mut pre_after = GeoRaster::open(path.to_str().unwrap()).unwrap();
        let mut pair_actual = Vec::new();
        for_each_prefetched_tile_pair(
            &mut pre_before,
            &mut pre_after,
            &windows,
            &cfg,
            |idx, win, bt, bv, at, av| {
                assert_eq!(bt.rgb(), at.rgb());
                assert_eq!(bv, av);
                pair_actual.push((idx, win, bt.rgb().to_vec(), bv));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(pair_actual, expected);

        // Verify early consumer error terminates cleanly without hanging.
        let mut err_raster = GeoRaster::open(path.to_str().unwrap()).unwrap();
        let mut seen = 0usize;
        let err = for_each_prefetched_tile(&mut err_raster, &windows, &cfg, |idx, _, _, _| {
            seen += 1;
            if idx == 1 {
                return Err(GeoAiError::InvalidInput("stop early".into()));
            }
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("stop early"));
        assert_eq!(seen, 2);
    }
}
