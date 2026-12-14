from typing import Any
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
    def segment_json(self, raster_path: str, **kwargs: Any) -> str: ...
    def auto_mask_json(
        self,
        raster_path: str,
        output_path: str | None = None,
        **kwargs: Any,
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
