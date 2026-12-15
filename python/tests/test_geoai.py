import inspect
import struct
from pathlib import Path

import numpy as np
import pytest

import geoai_rs


def _write_minimal_geotiff(path: Path, width: int = 16, height: int = 16) -> None:
    """Write a minimal valid uncompressed 3-band 8-bit TIFF for offline testing."""
    pixels = bytes([((r + c) % 200 + 20) for r in range(height) for c in range(width) for _ in range(3)])
    # Standard little-endian classic TIFF header + single IFD (pixel interleaved RGB).
    header_size = 8
    num_entries = 10
    ifd_offset = header_size
    ifd_size = 2 + num_entries * 12 + 4
    extra_offset = ifd_offset + ifd_size
    bps_offset = extra_offset
    pixel_offset = bps_offset + 6

    def tag(code: int, typ: int, count: int, value: int) -> bytes:
        return struct.pack("<HHII", code, typ, count, value)

    entries = [
        tag(256, 4, 1, width),        # ImageWidth
        tag(257, 4, 1, height),       # ImageLength
        tag(258, 3, 3, bps_offset),   # BitsPerSample = [8, 8, 8]
        tag(259, 3, 1, 1),            # Compression = None
        tag(262, 3, 1, 2),            # PhotometricInterpretation = RGB
        tag(273, 4, 1, pixel_offset), # StripOffsets
        tag(277, 3, 1, 3),            # SamplesPerPixel = 3
        tag(278, 4, 1, height),       # RowsPerStrip
        tag(279, 4, 1, len(pixels)),  # StripByteCounts
        tag(284, 3, 1, 1),            # PlanarConfiguration = chunky
    ]
    buf = bytearray()
    buf += b"II" + struct.pack("<HI", 42, ifd_offset)
    buf += struct.pack("<H", num_entries)
    for e in entries:
        buf += e
    buf += struct.pack("<I", 0)
    buf += struct.pack("<HHH", 8, 8, 8)
    buf += pixels
    path.write_bytes(bytes(buf))


def test_version_and_list_models() -> None:
    assert geoai_rs.__version__
    models = geoai_rs.list_models()
    names = [m["name"] for m in models]
    assert "mobile-sam" in names
    assert "sam-vit-b" in names
    assert "dinov2-small" in names
    assert "segformer-b0-ade" in names
    assert "clip-vit-b-32" in names
    assert "siglip-base-224" in names


def test_vision_function_argument_validation(tmp_path: Path) -> None:
    tif = tmp_path / "sample.tif"
    _write_minimal_geotiff(tif)

    with pytest.raises(ValueError, match="labels must contain at least one"):
        geoai_rs.classify(tif, [])

    with pytest.raises(ValueError, match="both weights and tokenizer"):
        geoai_rs.classify(tif, ["buildings"], weights=tmp_path / "m.safetensors")

    with pytest.raises(ValueError, match="unknown DINOv2 model"):
        geoai_rs.change_detect(tif, tif, tmp_path / "out.tif", model="bad-dino")


def test_inspect_raster_accepts_pathlib_path(tmp_path: Path) -> None:
    tif = tmp_path / "sample.tif"
    _write_minimal_geotiff(tif, width=32, height=24)
    info = geoai_rs.inspect_raster(tif, tile_size=16, overlap=4)
    assert info["raster"]["width"] == 32
    assert info["raster"]["height"] == 24
    assert info["raster"]["bands"] == 3
    assert info["tile_plan"]["tile_count"] >= 4


def test_typing_markers_present() -> None:
    pkg_dir = Path(geoai_rs.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert (pkg_dir / "_geoai.pyi").is_file()


def test_to_geodataframe_handles_feature_collection_and_result_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    captured: dict[str, object] = {}

    class _FakeGeoDataFrame:
        def __init__(self, *, geometry: list[object], crs: str | None = None) -> None:
            captured["empty_geometry"] = geometry
            captured["crs"] = crs
            self.count = len(geometry)
            self.crs = crs

        @classmethod
        def from_features(cls, features: list[object], crs: str | None = None) -> dict[str, object]:
            captured["features"] = features
            captured["crs"] = crs
            return {"count": len(features), "crs": crs}

    fake_gpd = types.SimpleNamespace(GeoDataFrame=_FakeGeoDataFrame)
    monkeypatch.setitem(sys.modules, "geopandas", fake_gpd)

    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:32610"}},
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                },
                "properties": {"score": 0.95},
            }
        ],
    }
    # Native result dict with top-level `crs` emitted by segment() / auto_mask().
    res = geoai_rs.to_geodataframe({"geojson": fc, "crs": "EPSG:4326"})
    assert res == {"count": 1, "crs": "EPSG:4326"}
    assert captured["crs"] == "EPSG:4326"

    # Embedded GeoJSON named CRS is preserved when top-level `crs` is absent.
    res_embedded = geoai_rs.to_geodataframe({"geojson": fc, "crs": None})
    assert res_embedded == {"count": 1, "crs": "EPSG:32610"}
    res_fc_embedded = geoai_rs.to_geodataframe(fc)
    assert res_fc_embedded == {"count": 1, "crs": "EPSG:32610"}

    # Explicit `crs=` overrides both top-level and embedded CRS.
    res_fc = geoai_rs.to_geodataframe(fc, crs="EPSG:3857")
    assert res_fc == {"count": 1, "crs": "EPSG:3857"}

    # Empty FeatureCollection constructs GeoDataFrame(geometry=[], crs=...) cleanly.
    empty_fc = {"type": "FeatureCollection", "features": []}
    empty_gdf = geoai_rs.to_geodataframe(empty_fc, crs="EPSG:4326")
    assert empty_gdf.count == 0
    assert empty_gdf.crs == "EPSG:4326"
    assert captured["empty_geometry"] == []

    with pytest.raises(ValueError, match="FeatureCollection"):
        geoai_rs.to_geodataframe({"feature_count": 1})


def test_to_geodataframe_real_geopandas() -> None:
    gpd = pytest.importorskip("geopandas")
    empty_fc = {"type": "FeatureCollection", "features": []}
    empty_gdf = geoai_rs.to_geodataframe(empty_fc, crs="EPSG:4326")
    assert isinstance(empty_gdf, gpd.GeoDataFrame)
    assert len(empty_gdf) == 0
    assert empty_gdf.crs is not None
    assert empty_gdf.crs.to_string() == "EPSG:4326"

    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                },
                "properties": {"score": 0.95},
            }
        ],
    }
    gdf = geoai_rs.to_geodataframe({"geojson": fc, "crs": "EPSG:4326"})
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) == 1
    assert gdf.crs.to_string() == "EPSG:4326"
    assert gdf["score"].iloc[0] == pytest.approx(0.95)


def test_invalid_model_name_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        geoai_rs.download_model("bogus-model")

    with pytest.raises(ValueError, match="require `weights`"):
        geoai_rs.semantic_segment("a.tif", "out.tif", model="segformer-b5")

    with pytest.raises(ValueError, match="cannot be combined"):
        geoai_rs.semantic_segment("a.tif", "out.tif", weights="w.safetensors", repo="nvidia/segformer-b0-finetuned-ade-512-512")

    with pytest.raises(ValueError, match="cannot be combined"):
        geoai_rs.semantic_segment("a.tif", "out.tif", weights="w.safetensors", config="config.json", model="segformer-b0")

    with pytest.raises(ValueError, match="unknown SAM model"):
        geoai_rs.Segmenter(model="does-not-exist")


def test_segment_array_rejects_non_uint8() -> None:
    seg = object.__new__(geoai_rs.Segmenter)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        seg.segment_array(np.zeros((16, 16, 3), dtype=np.float32), points=[(8.0, 8.0)])


def test_geo_result_geo_interface() -> None:
    fc = {"type": "FeatureCollection", "features": []}
    res = geoai_rs.GeoResult({"feature_count": 0, "geojson": fc, "crs": "EPSG:4326"})
    assert isinstance(res, dict)
    assert res.__geo_interface__ == fc

    no_gj = geoai_rs.GeoResult({"feature_count": 0})
    with pytest.raises(AttributeError, match="inline 'geojson'"):
        _ = no_gj.__geo_interface__


def test_segment_and_auto_mask_expose_explicit_signatures() -> None:
    seg_params = inspect.signature(geoai_rs.segment).parameters
    assert "points" in seg_params and "dst_crs" in seg_params
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in seg_params.values())
    am_params = inspect.signature(geoai_rs.auto_mask).parameters
    assert "aoi" in am_params and "points_per_side" in am_params
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in am_params.values())


def test_stateful_classes_and_search_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown DINOv2 model"):
        geoai_rs.ChangeDetector(model="bad-dino")
    with pytest.raises(ValueError, match="require `weights`"):
        geoai_rs.SemanticSegmenter(model="segformer-b0")
    with pytest.raises(ValueError, match="both weights and tokenizer"):
        geoai_rs.ZeroShotClassifier(weights=tmp_path / "clip.safetensors")

    tif = tmp_path / "sample.tif"
    _write_minimal_geotiff(tif)
    shared = tmp_path / "same.gpkg"
    with pytest.raises(ValueError, match="must be distinct files"):
        geoai_rs.change_detect(tif, tif, shared, polygons_path=shared)
    with pytest.raises(ValueError, match="query must be non-empty"):
        geoai_rs.search(tif, "   ")
    with pytest.raises(ValueError, match="top_k must be non-zero"):
        geoai_rs.search(tif, "solar panels", top_k=0)


def test_stateful_classes_reject_non_uint8_arrays() -> None:
    u8 = np.zeros((16, 16, 3), dtype=np.uint8)
    f32 = np.zeros((16, 16, 3), dtype=np.float32)

    cd = object.__new__(geoai_rs.ChangeDetector)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        cd.embed_array(f32)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        cd.change_detect_arrays(f32, u8)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        cd.change_detect_arrays(u8, f32)

    sem = object.__new__(geoai_rs.SemanticSegmenter)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        sem.segment_array(f32)

    zs = object.__new__(geoai_rs.ZeroShotClassifier)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        zs.classify_array(f32, ["buildings"])
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        zs.rank_arrays([f32], "buildings")
