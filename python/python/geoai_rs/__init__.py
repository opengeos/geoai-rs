"""Pure-Rust GeoAI inference for Python (zero PyTorch or GDAL dependencies)."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt

from geoai_rs._geoai import (
    Segmenter as _NativeSegmenter,
    __version__,
    change_detect_json,
    classify_json,
    download_model_py,
    inspect_raster_json,
    list_models_json,
    semantic_segment_json,
)

PathLikeStr = str | os.PathLike[str]

__all__ = [
    "PathLikeStr",
    "Segmenter",
    "__version__",
    "auto_mask",
    "change_detect",
    "classify",
    "download_model",
    "inspect_raster",
    "list_models",
    "segment",
    "semantic_segment",
    "to_geodataframe",
]


def _as_path(value: PathLikeStr) -> str:
    return os.fspath(value)


def _as_opt_path(value: PathLikeStr | None) -> str | None:
    return os.fspath(value) if value is not None else None


def list_models() -> list[dict[str, Any]]:
    """Return available SAM model presets and their local Hugging Face cache status."""
    return json.loads(list_models_json())


def download_model(model: str = "mobile-sam") -> str:
    """Download (or verify cache of) a SAM model preset and return its local safetensors path."""
    return download_model_py(model)


def inspect_raster(
    raster_path: PathLikeStr,
    *,
    tile_size: int = 1024,
    overlap: int = 128,
) -> dict[str, Any]:
    """Inspect a local GeoTIFF or remote COG URL and return metadata and tile plan."""
    return json.loads(
        inspect_raster_json(_as_path(raster_path), tile_size=tile_size, overlap=overlap)
    )


def _extract_fc_crs(fc: dict[str, Any]) -> str | None:
    """Extract a named CRS string from a GeoJSON FeatureCollection if present."""
    crs_obj = fc.get("crs")
    if isinstance(crs_obj, str):
        return crs_obj
    if isinstance(crs_obj, dict):
        props = crs_obj.get("properties")
        if isinstance(props, dict) and isinstance(props.get("name"), str):
            return props["name"]
    return None


def to_geodataframe(result: dict[str, Any], *, crs: str | None = None) -> Any:
    """Convert a ``segment()`` / ``auto_mask()`` result dict or GeoJSON FeatureCollection
    into a :class:`geopandas.GeoDataFrame`.

    If ``crs`` is provided, it overrides any CRS metadata inferred from ``result`` without
    reprojecting feature coordinates. Requires the optional ``geopandas`` package
    (``pip install "geoai-rs[geo]"``).
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "geopandas is required for to_geodataframe(); "
            'install it with `pip install "geoai-rs[geo]"` or `pip install geopandas`'
        ) from exc

    if result.get("type") == "FeatureCollection":
        fc = result
        inferred_crs = crs or _extract_fc_crs(fc)
    elif "geojson" in result and isinstance(result["geojson"], dict):
        fc = result["geojson"]
        inferred_crs = crs or result.get("crs") or _extract_fc_crs(fc)
    else:
        raise ValueError(
            "expected a GeoJSON FeatureCollection or a result dict containing a 'geojson' key "
            "(pass include_geojson=True to auto_mask() when output_path is set)"
        )

    features = fc.get("features", [])
    if not features:
        return gpd.GeoDataFrame(geometry=[], crs=inferred_crs)
    return gpd.GeoDataFrame.from_features(features, crs=inferred_crs)


class Segmenter:
    """Stateful pure-Rust Segment Anything session with an in-memory tile embedding cache."""

    def __init__(
        self,
        model: str = "mobile-sam",
        *,
        weights: PathLikeStr | None = None,
        device: str = "auto",
        cache_size: int = 8,
    ) -> None:
        self._inner = _NativeSegmenter(
            model=model,
            weights=_as_opt_path(weights),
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
        raster_path: PathLikeStr,
        *,
        points: list[tuple[float, float]] | None = None,
        bg_points: list[tuple[float, float]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        prompts_file: PathLikeStr | None = None,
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
        output_path: PathLikeStr | None = None,
        include_geojson: bool | None = None,
    ) -> dict[str, Any]:
        """Run prompted segmentation on a local GeoTIFF or remote COG URL."""
        raw = self._inner.segment_json(
            _as_path(raster_path),
            points=points,
            bg_points=bg_points,
            boxes=boxes,
            prompts_file=_as_opt_path(prompts_file),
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
            output_path=_as_opt_path(output_path),
            include_geojson=include_geojson,
        )
        return json.loads(raw)

    def auto_mask(
        self,
        raster_path: PathLikeStr,
        output_path: PathLikeStr | None = None,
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
            _as_path(raster_path),
            output_path=_as_opt_path(output_path),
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
        image: npt.ArrayLike,
        *,
        points: list[tuple[float, float]] | None = None,
        bg_points: list[tuple[float, float]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        mask_threshold: float = 0.0,
        best_only: bool = True,
    ) -> tuple[npt.NDArray[np.bool_], list[float]]:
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
    raster_path: PathLikeStr,
    *,
    model: str = "mobile-sam",
    weights: PathLikeStr | None = None,
    device: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """One-shot prompted segmentation helper."""
    seg = Segmenter(model=model, weights=weights, device=device)
    return seg.segment(raster_path, **kwargs)


def auto_mask(
    raster_path: PathLikeStr,
    output_path: PathLikeStr | None = None,
    *,
    model: str = "mobile-sam",
    weights: PathLikeStr | None = None,
    device: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """One-shot tiled automatic mask generation helper."""
    seg = Segmenter(model=model, weights=weights, device=device)
    return seg.auto_mask(raster_path, output_path=output_path, **kwargs)


def change_detect(
    before_path: PathLikeStr,
    after_path: PathLikeStr,
    output_path: PathLikeStr,
    *,
    polygons_path: PathLikeStr | None = None,
    threshold: float = 0.35,
    model: str = "dinov2-small",
    weights: PathLikeStr | None = None,
    device: str = "auto",
    bands: tuple[int, int, int] | None = None,
    stretch: str = "auto",
    overview: int | None = None,
    tile_size: int = 518,
    overlap: int = 64,
) -> dict[str, Any]:
    """Run dense DINOv2 patch-embedding change detection on two co-registered rasters."""
    raw = change_detect_json(
        _as_path(before_path),
        _as_path(after_path),
        _as_path(output_path),
        polygons_path=_as_opt_path(polygons_path),
        threshold=threshold,
        model=model,
        weights=_as_opt_path(weights),
        device=device,
        bands=list(bands) if bands is not None else None,
        stretch=stretch,
        overview=overview,
        tile_size=tile_size,
        overlap=overlap,
    )
    return json.loads(raw)


def semantic_segment(
    raster_path: PathLikeStr,
    output_path: PathLikeStr,
    *,
    repo: str | None = None,
    model: str | None = None,
    weights: PathLikeStr | None = None,
    config: PathLikeStr | None = None,
    num_classes: int = 150,
    device: str = "auto",
    bands: tuple[int, int, int] | None = None,
    stretch: str = "auto",
    overview: int | None = None,
    tile_size: int = 512,
    overlap: int = 64,
    background_class: int | None = None,
    layer: str = "masks",
    simplify: float | None = None,
    sieve: int = 0,
    min_area: float | None = None,
    dst_crs: str | None = None,
) -> dict[str, Any]:
    """Run tiled SegFormer semantic segmentation on a local GeoTIFF or remote COG."""
    raw = semantic_segment_json(
        _as_path(raster_path),
        _as_path(output_path),
        repo=repo,
        model=model,
        weights=_as_opt_path(weights),
        config=_as_opt_path(config),
        num_classes=num_classes,
        device=device,
        bands=list(bands) if bands is not None else None,
        stretch=stretch,
        overview=overview,
        tile_size=tile_size,
        overlap=overlap,
        background_class=background_class,
        layer=layer,
        simplify=simplify,
        sieve=sieve,
        min_area=min_area,
        dst_crs=dst_crs,
    )
    return json.loads(raw)


def classify(
    raster_path: PathLikeStr,
    labels: list[str],
    *,
    model: str = "clip-vit-b-32",
    weights: PathLikeStr | None = None,
    tokenizer: PathLikeStr | None = None,
    device: str = "auto",
    bands: tuple[int, int, int] | None = None,
    stretch: str = "auto",
    overview: int | None = None,
    max_size: int = 1024,
) -> dict[str, Any]:
    """Run zero-shot vision-language classification (CLIP or SigLIP) on a raster."""
    raw = classify_json(
        _as_path(raster_path),
        labels,
        model=model,
        weights=_as_opt_path(weights),
        tokenizer=_as_opt_path(tokenizer),
        device=device,
        bands=list(bands) if bands is not None else None,
        stretch=stretch,
        overview=overview,
        max_size=max_size,
    )
    return json.loads(raw)
