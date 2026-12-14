"""Pure-Rust GeoAI inference for Python (zero PyTorch or GDAL dependencies)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from geoai_rs._geoai import (
    Segmenter as _NativeSegmenter,
    __version__,
    download_model_py,
    inspect_raster_json,
    list_models_json,
)

__all__ = [
    "Segmenter",
    "__version__",
    "auto_mask",
    "download_model",
    "inspect_raster",
    "list_models",
    "segment",
]


def list_models() -> list[dict[str, Any]]:
    """Return available SAM model presets and their local Hugging Face cache status."""
    return json.loads(list_models_json())


def download_model(model: str = "mobile-sam") -> str:
    """Download (or verify cache of) a SAM model preset and return its local safetensors path."""
    return download_model_py(model)


def inspect_raster(
    raster_path: str,
    *,
    tile_size: int = 1024,
    overlap: int = 128,
) -> dict[str, Any]:
    """Inspect a local GeoTIFF or remote COG URL and return metadata and tile plan."""
    return json.loads(inspect_raster_json(raster_path, tile_size=tile_size, overlap=overlap))


class Segmenter:
    """Stateful pure-Rust Segment Anything session with an in-memory tile embedding cache."""

    def __init__(
        self,
        model: str = "mobile-sam",
        *,
        weights: str | None = None,
        device: str = "auto",
        cache_size: int = 8,
    ) -> None:
        self._inner = _NativeSegmenter(
            model=model,
            weights=weights,
            device=device,
            cache_size=cache_size,
        )

    @classmethod
    def from_bytes(
        cls,
        weights_bytes: bytes,
        *,
        model: str = "mobile-sam",
        device: str = "auto",
        cache_size: int = 8,
    ) -> Segmenter:
        """Construct a Segmenter directly from in-memory ``.safetensors`` bytes."""
        inst = cls.__new__(cls)
        inst._inner = _NativeSegmenter.from_bytes(
            weights_bytes,
            model=model,
            device=device,
            cache_size=cache_size,
        )
        return inst

    @property
    def model(self) -> str:
        """Canonical model preset slug."""
        return self._inner.model

    @property
    def device(self) -> str:
        """Active compute device label."""
        return self._inner.device

    @property
    def cached_tiles(self) -> int:
        """Number of encoded tile embeddings currently cached."""
        return self._inner.cached_tiles

    def clear_cache(self) -> None:
        """Clear all cached tile embeddings."""
        self._inner.clear_cache()

    def segment(
        self,
        raster_path: str,
        *,
        points: list[tuple[float, float]] | None = None,
        bg_points: list[tuple[float, float]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        prompts_file: str | None = None,
        prompt_crs: str | None = None,
        bands: tuple[int, int, int] | None = None,
        stretch: str = "auto",
        overview: int | None = None,
        tile_size: int = 1024,
        all_masks: bool = False,
        mask_threshold: float = 0.0,
        layer: str = "masks",
        simplify: float | None = None,
        sieve: int = 0,
        min_area: float | None = None,
        dst_crs: str | None = None,
        output_path: str | None = None,
        include_geojson: bool | None = None,
    ) -> dict[str, Any]:
        """Run prompted segmentation on a local GeoTIFF or remote COG URL."""
        raw = self._inner.segment_json(
            raster_path,
            points=points,
            bg_points=bg_points,
            boxes=boxes,
            prompts_file=prompts_file,
            prompt_crs=prompt_crs,
            bands=list(bands) if bands is not None else None,
            stretch=stretch,
            overview=overview,
            tile_size=tile_size,
            all_masks=all_masks,
            mask_threshold=mask_threshold,
            layer=layer,
            simplify=simplify,
            sieve=sieve,
            min_area=min_area,
            dst_crs=dst_crs,
            output_path=output_path,
            include_geojson=include_geojson,
        )
        return json.loads(raw)

    def auto_mask(
        self,
        raster_path: str,
        output_path: str | None = None,
        *,
        aoi: tuple[float, float, float, float] | None = None,
        aoi_crs: str | None = None,
        bands: tuple[int, int, int] | None = None,
        stretch: str = "auto",
        overview: int | None = None,
        tile_size: int = 1024,
        overlap: int = 128,
        points_per_side: int = 16,
        pred_iou_thresh: float = 0.86,
        stability_score_thresh: float = 0.90,
        box_nms_thresh: float = 0.7,
        min_mask_region_area: int = 100,
        layer: str = "masks",
        simplify: float | None = None,
        sieve: int = 0,
        min_area: float | None = None,
        dst_crs: str | None = None,
        include_geojson: bool | None = None,
    ) -> dict[str, Any]:
        """Run tiled automatic mask generation over a raster or AOI.

        Unlike :meth:`segment` (which embeds ``"geojson"`` by default), ``auto_mask`` omits
        inline GeoJSON when ``output_path`` is set unless ``include_geojson=True`` is passed,
        keeping large multi-tile responses compact.
        """
        raw = self._inner.auto_mask_json(
            raster_path,
            output_path=output_path,
            aoi=aoi,
            aoi_crs=aoi_crs,
            bands=list(bands) if bands is not None else None,
            stretch=stretch,
            overview=overview,
            tile_size=tile_size,
            overlap=overlap,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            box_nms_thresh=box_nms_thresh,
            min_mask_region_area=min_mask_region_area,
            layer=layer,
            simplify=simplify,
            sieve=sieve,
            min_area=min_area,
            dst_crs=dst_crs,
            include_geojson=include_geojson,
        )
        return json.loads(raw)

    def segment_array(
        self,
        image: np.ndarray,
        *,
        points: list[tuple[float, float]] | None = None,
        bg_points: list[tuple[float, float]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        mask_threshold: float = 0.0,
        best_only: bool = True,
    ) -> tuple[np.ndarray, list[float]]:
        """Segment an ``(H, W, 3)`` ``uint8`` NumPy RGB array with pixel-space prompts."""
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            raise TypeError(f"expected a uint8 RGB array, got {arr.dtype}")
        arr = np.ascontiguousarray(arr)
        return self._inner.segment_array(
            arr,
            points=points,
            bg_points=bg_points,
            boxes=boxes,
            mask_threshold=mask_threshold,
            best_only=best_only,
        )


def segment(
    raster_path: str,
    *,
    model: str = "mobile-sam",
    weights: str | None = None,
    device: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """One-shot prompted segmentation helper."""
    seg = Segmenter(model=model, weights=weights, device=device)
    return seg.segment(raster_path, **kwargs)


def auto_mask(
    raster_path: str,
    output_path: str | None = None,
    *,
    model: str = "mobile-sam",
    weights: str | None = None,
    device: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """One-shot tiled automatic mask generation helper."""
    seg = Segmenter(model=model, weights=weights, device=device)
    return seg.auto_mask(raster_path, output_path=output_path, **kwargs)
