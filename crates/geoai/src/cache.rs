use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use geoai_core::{BandStretch, GeoTransform, PixelWindow};

/// Canonical key identifying the raster, model, and read configuration of a cached tile.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TileCacheKey {
    /// Raster path or URL.
    pub raster_path: String,
    /// Optional local file identity `(byte_len, mtime_unix_nanos)` to invalidate stale entries on disk edits.
    pub file_fingerprint: Option<(u64, u128)>,
    /// Model identifier (preset name, local weights path, and compute device).
    pub model_key: String,
    /// Resolved 1-based `[R, G, B]` band indices.
    pub bands: [usize; 3],
    /// Selected overview level (`None` for full resolution).
    pub overview: Option<usize>,
    /// Requested window tile size in pixels.
    pub tile_size: usize,
    /// Canonical string describing the pixel normalization stretch.
    pub stretch_key: String,
}

impl TileCacheKey {
    /// Constructs a canonical cache key from raster/model parameters.
    #[must_use]
    pub fn new(
        raster_path: impl Into<String>,
        model_key: impl Into<String>,
        bands: [usize; 3],
        overview: Option<usize>,
        tile_size: usize,
        stretch: BandStretch,
    ) -> Self {
        let raster_path = raster_path.into();
        let file_fingerprint = local_file_fingerprint(&raster_path);
        Self {
            raster_path,
            file_fingerprint,
            model_key: model_key.into(),
            bands,
            overview,
            tile_size,
            stretch_key: canonical_stretch_key(stretch),
        }
    }
}

fn local_file_fingerprint(path: &str) -> Option<(u64, u128)> {
    if path.contains("://") {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((meta.len(), mtime))
}

fn canonical_stretch_key(stretch: BandStretch) -> String {
    match stretch {
        BandStretch::PassThroughU8 => "u8".into(),
        BandStretch::MinMax => "minmax".into(),
        BandStretch::Percentile { low, high } => {
            format!("pct:{:08x}:{:08x}", low.to_bits(), high.to_bits())
        }
        BandStretch::FixedRange { min, max } => {
            format!("fixed:{:08x}:{:08x}", min.to_bits(), max.to_bits())
        }
        BandStretch::FixedPerBand { ranges } => format!(
            "perband:{:08x}:{:08x}:{:08x}:{:08x}:{:08x}:{:08x}",
            ranges[0].0.to_bits(),
            ranges[0].1.to_bits(),
            ranges[1].0.to_bits(),
            ranges[1].1.to_bits(),
            ranges[2].0.to_bits(),
            ranges[2].1.to_bits(),
        ),
    }
}

/// Cached tile image embeddings paired with the window metadata needed to decode prompts.
#[derive(Debug)]
pub struct CachedTile<E> {
    /// Pixel window within the raster (or selected overview) that was encoded.
    pub window: PixelWindow,
    /// Affine geotransform of pixel `(0, 0)` of this tile.
    pub tile_gt: GeoTransform,
    /// Per-pixel NoData validity mask (`true` = valid) of length `window.width * window.height`.
    pub valid: Arc<[bool]>,
    /// Precomputed image encoder embeddings for this tile.
    pub embeddings: Arc<E>,
}

impl<E> CachedTile<E> {
    /// Returns `true` if every `(col, row)` coordinate (in full-level pixel space)
    /// falls comfortably inside this cached tile's window.
    ///
    /// Edges that touch the outer raster boundary (`0` or `level_w` / `level_h`) require
    /// zero margin; internal crop borders require a small margin so prompts near an
    /// internal seam trigger a fresh centered tile read instead of clipping objects.
    #[must_use]
    pub fn contains_all(
        &self,
        level_pixels: &[(f64, f64)],
        level_w: usize,
        level_h: usize,
    ) -> bool {
        if level_pixels.is_empty() {
            return false;
        }
        let margin_x = (self.window.width / 8).min(16) as f64;
        let margin_y = (self.window.height / 8).min(16) as f64;

        let left = self.window.col_off as f64
            + if self.window.col_off == 0 {
                0.0
            } else {
                margin_x
            };
        let right = (self.window.col_off + self.window.width) as f64
            - if self.window.col_off + self.window.width >= level_w {
                0.0
            } else {
                margin_x
            };
        let top = self.window.row_off as f64
            + if self.window.row_off == 0 {
                0.0
            } else {
                margin_y
            };
        let bottom = (self.window.row_off + self.window.height) as f64
            - if self.window.row_off + self.window.height >= level_h {
                0.0
            } else {
                margin_y
            };

        if left > right || top > bottom {
            return false;
        }

        level_pixels
            .iter()
            .all(|&(c, r)| c >= left && c <= right && r >= top && r <= bottom)
    }
}

struct CacheEntry<E> {
    key: TileCacheKey,
    tile: CachedTile<E>,
}

/// Key for caching a resolved global stretch across repeated multi-tile calls.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct StretchCacheKey {
    raster_path: String,
    file_fingerprint: Option<(u64, u128)>,
    bands: [usize; 3],
    overview: Option<usize>,
    requested_stretch: String,
}

impl StretchCacheKey {
    pub(crate) fn new(
        raster_path: impl Into<String>,
        bands: [usize; 3],
        overview: Option<usize>,
        requested_stretch: BandStretch,
    ) -> Self {
        let raster_path = raster_path.into();
        let file_fingerprint = local_file_fingerprint(&raster_path);
        Self {
            raster_path,
            file_fingerprint,
            bands,
            overview,
            requested_stretch: canonical_stretch_key(requested_stretch),
        }
    }
}

/// Bounded LRU cache of encoded tile embeddings for interactive segmentation sessions.
///
/// Reuses cached image embeddings across follow-up prompt calls (such as adding
/// foreground/background refinement points or drawing another box inside the same
/// tile) so only the fast prompt encoder + mask decoder run on cache hits.
pub struct TileEmbeddingCache<E> {
    max_entries: usize,
    entries: VecDeque<CacheEntry<E>>,
    global_stretches: HashMap<StretchCacheKey, BandStretch>,
}

impl<E> std::fmt::Debug for TileEmbeddingCache<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileEmbeddingCache")
            .field("max_entries", &self.max_entries)
            .field("len", &self.entries.len())
            .finish()
    }
}

impl<E> Default for TileEmbeddingCache<E> {
    fn default() -> Self {
        Self::new(8)
    }
}

impl<E> TileEmbeddingCache<E> {
    /// Creates a new cache holding at most `max_entries` encoded tiles.
    ///
    /// A `max_entries` of `0` disables caching.
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: VecDeque::with_capacity(max_entries.min(64)),
            global_stretches: HashMap::new(),
        }
    }

    /// Number of tiles currently stored in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no tiles are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Maximum number of cached tiles before LRU eviction.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_entries
    }

    /// Removes all cached tile embeddings and cached global stretches.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.global_stretches.clear();
    }

    pub(crate) fn cached_global_stretch(&self, key: &StretchCacheKey) -> Option<BandStretch> {
        self.global_stretches.get(key).copied()
    }

    pub(crate) fn insert_global_stretch(&mut self, key: StretchCacheKey, stretch: BandStretch) {
        if self.max_entries == 0 {
            return;
        }
        if self.global_stretches.len() >= self.max_entries.max(8) {
            self.global_stretches.clear();
        }
        self.global_stretches.insert(key, stretch);
    }

    /// Finds the most recently used cached tile matching `key` whose window contains
    /// all prompt pixel coordinates, promoting it to most-recently-used on hit.
    ///
    /// When `exact_window` is `Some(win)`, only a tile with the exact same `PixelWindow`
    /// matches (used for window-dependent stretches so cached pixels are identical to a
    /// fresh read).
    pub fn find_containing(
        &mut self,
        key: &TileCacheKey,
        level_pixels: &[(f64, f64)],
        level_w: usize,
        level_h: usize,
        exact_window: Option<PixelWindow>,
    ) -> Option<&CachedTile<E>> {
        let pos = self.entries.iter().rposition(|e| {
            &e.key == key
                && exact_window.is_none_or(|w| e.tile.window == w)
                && e.tile.contains_all(level_pixels, level_w, level_h)
        })?;
        let entry = self.entries.remove(pos)?;
        self.entries.push_back(entry);
        self.entries.back().map(|e| &e.tile)
    }

    /// Inserts an encoded tile, evicting the least-recently-used entry if full.
    pub fn insert(&mut self, key: TileCacheKey, tile: CachedTile<E>) {
        if self.max_entries == 0 {
            return;
        }
        // Replace an exact (key, window) entry if already present.
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.tile.window == tile.window)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(CacheEntry { key, tile });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_tile(window: PixelWindow) -> CachedTile<u32> {
        CachedTile {
            window,
            tile_gt: GeoTransform::north_up(0.0, 100.0, 1.0, 1.0),
            valid: vec![true; window.width * window.height].into(),
            embeddings: Arc::new(42),
        }
    }

    #[test]
    fn lru_eviction_and_promotion() {
        let mut cache = TileEmbeddingCache::new(2);
        let k1 = TileCacheKey::new(
            "a.tif",
            "m",
            [1, 2, 3],
            None,
            1024,
            BandStretch::PassThroughU8,
        );
        let k2 = TileCacheKey::new(
            "b.tif",
            "m",
            [1, 2, 3],
            None,
            1024,
            BandStretch::PassThroughU8,
        );
        let k3 = TileCacheKey::new(
            "c.tif",
            "m",
            [1, 2, 3],
            None,
            1024,
            BandStretch::PassThroughU8,
        );

        cache.insert(
            k1.clone(),
            dummy_tile(PixelWindow {
                col_off: 0,
                row_off: 0,
                width: 64,
                height: 64,
            }),
        );
        cache.insert(
            k2.clone(),
            dummy_tile(PixelWindow {
                col_off: 0,
                row_off: 0,
                width: 64,
                height: 64,
            }),
        );
        assert_eq!(cache.len(), 2);

        // Promote k1 by hitting it.
        assert!(
            cache
                .find_containing(&k1, &[(10.0, 10.0)], 64, 64, None)
                .is_some()
        );

        // Inserting k3 should evict k2 (least recently used), keeping k1.
        cache.insert(
            k3.clone(),
            dummy_tile(PixelWindow {
                col_off: 0,
                row_off: 0,
                width: 64,
                height: 64,
            }),
        );
        assert_eq!(cache.len(), 2);
        assert!(
            cache
                .find_containing(&k1, &[(10.0, 10.0)], 64, 64, None)
                .is_some()
        );
        assert!(
            cache
                .find_containing(&k2, &[(10.0, 10.0)], 64, 64, None)
                .is_none()
        );
        assert!(
            cache
                .find_containing(&k3, &[(10.0, 10.0)], 64, 64, None)
                .is_some()
        );
    }

    #[test]
    fn internal_edge_margin_prevents_clipped_reuse() {
        let tile = dummy_tile(PixelWindow {
            col_off: 100,
            row_off: 100,
            width: 128,
            height: 128,
        });
        // Center point is comfortably inside.
        assert!(tile.contains_all(&[(164.0, 164.0)], 512, 512));
        // Point 2px from an internal left crop border should miss so a centered window is read.
        assert!(!tile.contains_all(&[(102.0, 164.0)], 512, 512));
        // Full-raster tile at image edge allows prompts right at the outer border.
        let edge_tile = dummy_tile(PixelWindow {
            col_off: 0,
            row_off: 0,
            width: 128,
            height: 128,
        });
        assert!(edge_tile.contains_all(&[(0.5, 0.5)], 128, 128));
    }
}
