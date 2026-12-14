from __future__ import annotations

import numpy as np
import numpy.typing as npt

__version__: str

def list_models_json() -> str: ...
def download_model_py(model: str = "mobile-sam") -> str: ...
def inspect_raster_json(
    raster_path: str,
    tile_size: int = 1024,
    overlap: int = 128,
) -> str: ...
def change_detect_json(
    before_path: str,
    after_path: str,
    output_path: str,
    *,
    polygons_path: str | None = None,
    threshold: float = 0.35,
    model: str = "dinov2-small",
    weights: str | None = None,
    device: str = "auto",
    bands: list[int] | None = None,
    stretch: str = "auto",
    overview: int | None = None,
    tile_size: int = 518,
    overlap: int = 64,
) -> str: ...
def semantic_segment_json(
    raster_path: str,
    output_path: str,
    *,
    repo: str | None = None,
    model: str | None = None,
    weights: str | None = None,
    config: str | None = None,
    num_classes: int = 150,
    device: str = "auto",
    bands: list[int] | None = None,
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
) -> str: ...
def classify_json(
    raster_path: str,
    labels: list[str],
    *,
    model: str = "clip-vit-b-32",
    weights: str | None = None,
    tokenizer: str | None = None,
    device: str = "auto",
    bands: list[int] | None = None,
    stretch: str = "auto",
    overview: int | None = None,
    max_size: int = 1024,
) -> str: ...

class Segmenter:
    def __init__(
        self,
        model: str = "mobile-sam",
        weights: str | None = None,
        device: str = "auto",
        cache_size: int = 8,
    ) -> None: ...
    @staticmethod
    def from_bytes(
        weights_bytes: bytes,
        model: str = "mobile-sam",
        device: str = "auto",
        cache_size: int = 8,
    ) -> Segmenter: ...
    @property
    def model(self) -> str: ...
    @property
    def device(self) -> str: ...
    @property
    def cached_tiles(self) -> int: ...
    def clear_cache(self) -> None: ...
    def segment_json(
        self,
        raster_path: str,
        *,
        points: list[tuple[float, float]] | None = None,
        bg_points: list[tuple[float, float]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        prompts_file: str | None = None,
        prompt_crs: str | None = None,
        bands: list[int] | None = None,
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
    ) -> str: ...
    def auto_mask_json(
        self,
        raster_path: str,
        output_path: str | None = None,
        *,
        aoi: tuple[float, float, float, float] | None = None,
        aoi_crs: str | None = None,
        bands: list[int] | None = None,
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
    ) -> str: ...
    def segment_array(
        self,
        image: npt.NDArray[np.uint8],
        *,
        points: list[tuple[float, float]] | None = None,
        bg_points: list[tuple[float, float]] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        mask_threshold: float = 0.0,
        best_only: bool = True,
    ) -> tuple[npt.NDArray[np.bool_], list[float]]: ...
