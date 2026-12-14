#!/usr/bin/env python3
"""Packages the geoai-sam RustGIS WASM plugin into dist/geoai-sam-<version>.rgplugin."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / "plugin.json").read_text())
PLUGIN_ID = MANIFEST["id"]
VERSION = MANIFEST["version"]

subprocess.run(
    ["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"],
    cwd=ROOT,
    check=True,
)

wasm_src = ROOT / "target" / "wasm32-unknown-unknown" / "release" / "geoai_rustgis_plugin.wasm"
dist = ROOT / "dist"
dist.mkdir(exist_ok=True)
out_zip = dist / f"{PLUGIN_ID}-{VERSION}.rgplugin"

fixed_time = (2024, 1, 1, 0, 0, 0)
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for arcname, src_path in [("plugin.json", ROOT / "plugin.json"), ("plugin.wasm", wasm_src)]:
        info = zipfile.ZipInfo(arcname, date_time=fixed_time)
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, src_path.read_bytes())

sha256 = hashlib.sha256(out_zip.read_bytes()).hexdigest()
print(f"Packaged {out_zip} ({out_zip.stat().st_size} bytes, sha256={sha256})")
