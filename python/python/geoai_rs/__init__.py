"""Pure-Rust GeoAI inference for Python (zero PyTorch or GDAL dependencies)."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt

from geoai_rs._geoai import (
    ChangeDetector as _NativeChangeDetector,
    Segmenter as _NativeSegmenter,
    SemanticSegmenter as _NativeSemanticSegmenter,
    ZeroShotClassifier as _NativeZeroShotClassifier,
    __version__,
    change_detect_json,
    classify_json,
    download_model_py,
    inspect_raster_json,
    list_models_json,
    search_json,
    semantic_segment_json,
)

PathLikeStr = str | os.PathLike[str]

__all__ = [
    "ChangeDetector",
    "GeoResult",
    "PathLikeStr",
    "Segmenter",
    "SemanticSegmenter",
    "ZeroShotClassifier",
    "__version__",
    "auto_mask",
    "change_detect",
    "classify",
    "download_model",
    "inspect_raster",
    "list_models",
    "search",
    "segment",
    "semantic_segment",
    "to_geodataframe",
]


def _as_path(value: PathLikeStr) -> str:
    return os.fspath(value)


def _as_opt_path(value: PathLikeStr | None) -> str | None:
    return os.fspath(value) if value is not None else None


def _as_uint8_rgb(image: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise TypeError(f"expected a uint8 RGB array, got {arr.dtype}")
    return np.ascontiguousarray(arr)


class GeoResult(dict[str, Any]):
    """Dictionary result from vector-producing pipelines with ``__geo_interface__`` support."""

    @property
    def __geo_interface__(self) -> dict[str, Any]:
        fc = self.get("geojson")
        if isinstance(fc, dict):
            return fc
        raise AttributeError(
            "this result does not include inline 'geojson' "
            "(pass include_geojson=True to populate __geo_interface__)"
        )


def list_models() -> list[dict[str, Any]]:
    """Return available model presets and their local Hugging Face cache status."""
    return json.loads(list_models_json())


def download_model(model: str = "mobile-sam") -> str:
    """Download (or verify cache of) a model preset and return its local safetensors path."""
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
    """Convert a ``segment()`` / ``auto_mask()`` / ``search()`` result dict or GeoJSON
    FeatureCollection into a :class:`geopandas.GeoDataFrame`.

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
            "(pass include_geojson=True to auto_mask() / search() when output_path is set)"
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
    ) -> GeoResult:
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
        return GeoResult(json.loads(raw))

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
    ) -> GeoResult:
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
        return GeoResult(json.loads(raw))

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
        arr = _as_uint8_rgb(image)
        return self._inner.segment_array(
            arr,
            points=points,
            bg_points=bg_points,
            boxes=boxes,
            mask_threshold=mask_threshold,
            best_only=best_only,
        )


class ChangeDetector:
    """Stateful pure-Rust DINOv2 embedder and change detector keeping weights loaded across calls."""

    def __init__(
        self,
        model: str = "dinov2-small",
        *,
        weights: PathLikeStr | None = None,
        device: str = "auto",
    ) -> None:
        self._inner = _NativeChangeDetector(
            model=model,
            weights=_as_opt_path(weights),
            device=device,
        )

    @property
    def model(self) -> str:
        """Canonical DINOv2 preset slug."""
        return self._inner.model

    @property
    def device(self) -> str:
        """Active compute device label."""
        return self._inner.device

    def change_detect(
        self,
        before_path: PathLikeStr,
        after_path: PathLikeStr,
        output_path: PathLikeStr,
        *,
        polygons_path: PathLikeStr | None = None,
        threshold: float = 0.35,
        aoi: tuple[float, float, float, float] | None = None,
        aoi_crs: str | None = None,
        bands: tuple[int, int, int] | None = None,
        stretch: str = "auto",
        overview: int | None = None,
        tile_size: int = 518,
        overlap: int = 64,
    ) -> dict[str, Any]:
        """Run dense patch-embedding change detection between two co-registered rasters or an AOI."""
        raw = self._inner.change_detect_json(
            _as_path(before_path),
            _as_path(after_path),
            _as_path(output_path),
            polygons_path=_as_opt_path(polygons_path),
            threshold=threshold,
            aoi=aoi,
            aoi_crs=aoi_crs,
            bands=list(bands) if bands is not None else None,
            stretch=stretch,
            overview=overview,
            tile_size=tile_size,
            overlap=overlap,
        )
        return json.loads(raw)

    def embed_array(self, image: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """Compute a 1D global DINOv2 embedding vector for an ``(H, W, 3)`` ``uint8`` RGB array."""
        arr = _as_uint8_rgb(image)
        return self._inner.embed_array(arr)

    def change_detect_arrays(
        self,
        before: npt.ArrayLike,
        after: npt.ArrayLike,
    ) -> npt.NDArray[np.float32]:
        """Compute a 2D patch cosine-distance change map between two ``(H, W, 3)`` ``uint8`` arrays."""
        before_arr = _as_uint8_rgb(before)
        after_arr = _as_uint8_rgb(after)
        return self._inner.change_detect_arrays(before_arr, after_arr)


class SemanticSegmenter:
    """Stateful pure-Rust SegFormer semantic segmenter keeping weights loaded across calls."""

    def __init__(
        self,
        repo: str | None = None,
        *,
        model: str | None = None,
        weights: PathLikeStr | None = None,
        config: PathLikeStr | None = None,
        num_classes: int = 150,
        device: str = "auto",
    ) -> None:
        self._inner = _NativeSemanticSegmenter(
            repo=repo,
            model=model,
            weights=_as_opt_path(weights),
            config=_as_opt_path(config),
            num_classes=num_classes,
            device=device,
        )

    @property
    def model(self) -> str:
        """Loaded SegFormer repository, preset, or weights identifier."""
        return self._inner.model

    @property
    def device(self) -> str:
        """Active compute device label."""
        return self._inner.device

    def semantic_segment(
        self,
        raster_path: PathLikeStr,
        output_path: PathLikeStr,
        *,
        aoi: tuple[float, float, float, float] | None = None,
        aoi_crs: str | None = None,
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
        """Run tiled semantic segmentation over a raster or AOI."""
        raw = self._inner.semantic_segment_json(
            _as_path(raster_path),
            _as_path(output_path),
            aoi=aoi,
            aoi_crs=aoi_crs,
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

    def segment_array(
        self,
        image: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.float32], list[str]]:
        """Run semantic segmentation on an ``(H, W, 3)`` ``uint8`` RGB array.

        Returns ``(class_ids, confidence, class_names)`` with ``class_ids`` of shape ``(H, W)``
        ``uint16`` and ``confidence`` of shape ``(H, W)`` ``float32``.
        """
        arr = _as_uint8_rgb(image)
        return self._inner.segment_array(arr)


class ZeroShotClassifier:
    """Stateful pure-Rust CLIP / SigLIP classifier and visual search engine."""

    def __init__(
        self,
        model: str = "clip-vit-b-32",
        *,
        weights: PathLikeStr | None = None,
        tokenizer: PathLikeStr | None = None,
        device: str = "auto",
    ) -> None:
        self._inner = _NativeZeroShotClassifier(
            model=model,
            weights=_as_opt_path(weights),
            tokenizer=_as_opt_path(tokenizer),
            device=device,
        )

    @property
    def model(self) -> str:
        """Canonical zero-shot model preset slug."""
        return self._inner.model

    @property
    def device(self) -> str:
        """Active compute device label."""
        return self._inner.device

    def classify(
        self,
        raster_path: PathLikeStr,
        labels: list[str],
        *,
        aoi: tuple[float, float, float, float] | None = None,
        aoi_crs: str | None = None,
        bands: tuple[int, int, int] | None = None,
        stretch: str = "auto",
        overview: int | None = None,
        max_size: int = 1024,
    ) -> dict[str, Any]:
        """Classify a raster (or AOI) against candidate text labels."""
        raw = self._inner.classify_json(
            _as_path(raster_path),
            labels,
            aoi=aoi,
            aoi_crs=aoi_crs,
            bands=list(bands) if bands is not None else None,
            stretch=stretch,
            overview=overview,
            max_size=max_size,
        )
        return json.loads(raw)

    def search(
        self,
        raster_path: PathLikeStr,
        query: str,
        *,
        aoi: tuple[float, float, float, float] | None = None,
        aoi_crs: str | None = None,
        bands: tuple[int, int, int] | None = None,
        stretch: str = "auto",
        overview: int | None = None,
        tile_size: int = 512,
        overlap: int = 0,
        top_k: int = 10,
        min_score: float | None = None,
        batch_size: int = 16,
        layer: str = "search_hits",
        dst_crs: str | None = None,
        output_path: PathLikeStr | None = None,
        include_geojson: bool = False,
    ) -> GeoResult:
        """Search a tiled raster or AOI for a natural-language visual query."""
        raw = self._inner.search_json(
            _as_path(raster_path),
            query,
            aoi=aoi,
            aoi_crs=aoi_crs,
            bands=list(bands) if bands is not None else None,
            stretch=stretch,
            overview=overview,
            tile_size=tile_size,
            overlap=overlap,
            top_k=top_k,
            min_score=min_score,
            batch_size=batch_size,
            layer=layer,
            dst_crs=dst_crs,
            output_path=_as_opt_path(output_path),
            include_geojson=include_geojson,
        )
        return GeoResult(json.loads(raw))

    def classify_array(
        self,
        image: npt.ArrayLike,
        labels: list[str],
    ) -> list[dict[str, Any]]:
        """Classify an ``(H, W, 3)`` ``uint8`` RGB NumPy array against candidate text labels."""
        arr = _as_uint8_rgb(image)
        return json.loads(self._inner.classify_array(arr, labels))

    def rank_arrays(
        self,
        images: list[npt.ArrayLike],
        query: str,
    ) -> list[tuple[int, float]]:
        """Rank a batch of ``(H, W, 3)`` ``uint8`` RGB NumPy arrays against one text query."""
        arrays = [_as_uint8_rgb(img) for img in images]
        return self._inner.rank_arrays(arrays, query)


def segment(
    raster_path: PathLikeStr,
    *,
    model: str = "mobile-sam",
    weights: PathLikeStr | None = None,
    device: str = "auto",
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
) -> GeoResult:
    """One-shot prompted segmentation helper."""
    seg = Segmenter(model=model, weights=weights, device=device)
    return seg.segment(
        raster_path,
        points=points,
        bg_points=bg_points,
        boxes=boxes,
        prompts_file=prompts_file,
        prompt_crs=prompt_crs,
        bands=bands,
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


def auto_mask(
    raster_path: PathLikeStr,
    output_path: PathLikeStr | None = None,
    *,
    model: str = "mobile-sam",
    weights: PathLikeStr | None = None,
    device: str = "auto",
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
) -> GeoResult:
    """One-shot tiled automatic mask generation helper."""
    seg = Segmenter(model=model, weights=weights, device=device)
    return seg.auto_mask(
        raster_path,
        output_path=output_path,
        aoi=aoi,
        aoi_crs=aoi_crs,
        bands=bands,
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
    aoi: tuple[float, float, float, float] | None = None,
    aoi_crs: str | None = None,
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
        aoi=aoi,
        aoi_crs=aoi_crs,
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
    aoi: tuple[float, float, float, float] | None = None,
    aoi_crs: str | None = None,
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
        aoi=aoi,
        aoi_crs=aoi_crs,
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
    aoi: tuple[float, float, float, float] | None = None,
    aoi_crs: str | None = None,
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
        aoi=aoi,
        aoi_crs=aoi_crs,
        bands=list(bands) if bands is not None else None,
        stretch=stretch,
        overview=overview,
        max_size=max_size,
    )
    return json.loads(raw)


def search(
    raster_path: PathLikeStr,
    query: str,
    *,
    model: str = "clip-vit-b-32",
    weights: PathLikeStr | None = None,
    tokenizer: PathLikeStr | None = None,
    device: str = "auto",
    aoi: tuple[float, float, float, float] | None = None,
    aoi_crs: str | None = None,
    bands: tuple[int, int, int] | None = None,
    stretch: str = "auto",
    overview: int | None = None,
    tile_size: int = 512,
    overlap: int = 0,
    top_k: int = 10,
    min_score: float | None = None,
    batch_size: int = 16,
    layer: str = "search_hits",
    dst_crs: str | None = None,
    output_path: PathLikeStr | None = None,
    include_geojson: bool = False,
) -> GeoResult:
    """Run tiled zero-shot visual search (CLIP or SigLIP) over a raster or AOI."""
    raw = search_json(
        _as_path(raster_path),
        query,
        model=model,
        weights=_as_opt_path(weights),
        tokenizer=_as_opt_path(tokenizer),
        device=device,
        aoi=aoi,
        aoi_crs=aoi_crs,
        bands=list(bands) if bands is not None else None,
        stretch=stretch,
        overview=overview,
        tile_size=tile_size,
        overlap=overlap,
        top_k=top_k,
        min_score=min_score,
        batch_size=batch_size,
        layer=layer,
        dst_crs=dst_crs,
        output_path=_as_opt_path(output_path),
        include_geojson=include_geojson,
    )
    return GeoResult(json.loads(raw))
