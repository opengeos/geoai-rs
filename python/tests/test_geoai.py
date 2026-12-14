import struct
import zlib
from pathlib import Path

import pytest

import geoai_rs


def _write_minimal_geotiff(path: Path, width: int = 16, height: int = 16) -> None:
    """Write a minimal valid uncompressed 3-band 8-bit TIFF for offline testing."""
    pixels = bytes([((r + c) % 200 + 20) for r in range(height) for c in range(width) for _ in range(3)])
    # Standard little-endian classic TIFF header + single IFD (pixel interleaved RGB).
    entries = []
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
    assert zlib.crc32(buf) != 0


def test_version_and_list_models() -> None:
    assert geoai_rs.__version__
    models = geoai_rs.list_models()
    names = [m["name"] for m in models]
    assert "mobile-sam" in names
    assert "sam-vit-b" in names


def test_inspect_raster(tmp_path: Path) -> None:
    tif = tmp_path / "sample.tif"
    _write_minimal_geotiff(tif, width=32, height=24)
    info = geoai_rs.inspect_raster(str(tif), tile_size=16, overlap=4)
    assert info["raster"]["width"] == 32
    assert info["raster"]["height"] == 24
    assert info["raster"]["bands"] == 3
    assert info["tile_plan"]["tile_count"] >= 4


def test_invalid_model_name_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unknown SAM model"):
        geoai_rs.Segmenter(model="does-not-exist")


def test_segment_array_rejects_non_uint8() -> None:
    import numpy as np

    seg = object.__new__(geoai_rs.Segmenter)
    with pytest.raises(TypeError, match="expected a uint8 RGB array"):
        seg.segment_array(np.zeros((16, 16, 3), dtype=np.float32), points=[(8.0, 8.0)])
