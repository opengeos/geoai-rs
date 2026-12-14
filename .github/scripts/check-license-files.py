"""Check that Python wheels and sdists carry geoai-rs's LICENSE file.

Usage: python .github/scripts/check-license-files.py python/dist/*.whl python/dist/*.tar.gz

A wheel must hold LICENSE in its ``.dist-info/licenses/`` directory, and an sdist
must hold LICENSE in both ``python/LICENSE`` (where maturin reads it when building
from the sdist) and at the archive root ``LICENSE`` (where PyPI looks for License-File).
"""

import glob
import os
import sys
import tarfile
import zipfile

NAMES = ("LICENSE",)


def expand_args(args: list[str]) -> list[str]:
    paths: list[str] = []
    for arg in args:
        if not os.path.exists(arg) and any(ch in arg for ch in "*?["):
            matched = sorted(glob.glob(arg))
            if not matched:
                print(f"no files matched pattern: {arg}", file=sys.stderr)
                sys.exit(1)
            paths.extend(matched)
        else:
            paths.append(arg)
    return paths


def members(path: str) -> list[str]:
    if path.endswith(".whl"):
        with zipfile.ZipFile(path) as wheel:
            return wheel.namelist()
    with tarfile.open(path) as sdist:
        return sdist.getnames()


def main() -> None:
    missing: list[str] = []
    paths = expand_args(sys.argv[1:])
    for path in paths:
        names = members(path)
        for name in NAMES:
            if path.endswith(".whl"):
                if not any(n.endswith(f".dist-info/licenses/{name}") for n in names):
                    missing.append(f"{path}: .dist-info/licenses/{name}")
                continue
            inside = {n.split("/", 1)[-1] for n in names}
            for place in (f"python/{name}", name):
                if place not in inside:
                    missing.append(f"{path}: {place}")
    if not paths:
        missing.append("no wheel or sdist given")
    for line in missing:
        print(f"missing {line}", file=sys.stderr)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
