# AGENTS.md

Operational guide for agents working in `opengeos/geoai-rs`.

## Architecture Invariants

- **Keep `crates/geoai-core` runtime-independent**: depend only on `thiserror` (zero ML runtime or geospatial I/O crates) so `geoai-candle`, `geoai-ort`, and `geoai-wasm` share identical transforms, prompts, tiling, NMS, and vision traits.
- **Keep default builds pure Rust**: zero Python, PyTorch, GDAL, or C/C++ runtime dependencies in default native and WASM builds. Keep ONNX Runtime strictly opt-in behind `--features ort` on `geoai`.
- **Preserve `wasm32-unknown-unknown` support**: `geoai-candle` must compile with `--no-default-features --features wasm` (`hub` / `hf-hub` is native-only), and `geoai-wasm` + `plugins/rustgis` must compile cleanly to `wasm32-unknown-unknown`.
- **Keep `plugins/rustgis` standalone**: it is excluded from the root Cargo workspace; run Cargo commands inside `plugins/rustgis/`.
- **Keep `README.md` crates.io-safe**: workspace crates set `readme = "../../README.md"`, so use absolute GitHub URLs for images and links in `README.md`.

## Verification Commands

Always pass `--exclude geoai-py` to workspace `clippy` and `test` runs so Cargo does not attempt to link the PyO3 extension outside `maturin`:

```bash
# Rust formatting, lints, and unit/integration tests
cargo fmt --all -- --check
cargo clippy --workspace --exclude geoai-py --all-targets -- -D warnings
cargo clippy -p geoai --features ort --all-targets -- -D warnings
cargo test --workspace --exclude geoai-py

# WebAssembly targets
cargo check --target wasm32-unknown-unknown -p geoai-core -p geoai-wasm
cargo check --target wasm32-unknown-unknown -p geoai-candle --no-default-features --features wasm
(cd plugins/rustgis && cargo fmt -- --check && cargo test && cargo check --target wasm32-unknown-unknown)

# TypeScript packages (run when editing js/ or plugins/geolibre/)
npm --prefix js run typecheck && npm --prefix js run build
npm --prefix plugins/geolibre run typecheck && npm --prefix plugins/geolibre run build

# Python bindings (run when editing python/)
(cd python && maturin build --out dist && maturin sdist --out dist && maturin develop && pytest tests)
python3 .github/scripts/check-license-files.py python/dist/*.whl python/dist/*.tar.gz

# Docs site (run when editing docs/ or zensical.toml)
uvx --from zensical zensical build
```

Opt-in MobileSAM parity test (downloads weights, run in release mode): `cargo test --release -p geoai-candle -- --ignored`.

## Runtime & Packaging Gotchas

- **`geoai-ort` (`ort` 2.0)**: `ort` permits only one `Environment` per process; use the shared process-wide environment helper in `crates/geoai-ort`. Default features use `load-dynamic` (`ORT_DYLIB_PATH`); bundled binaries require `default-features = false, features = ["download-binaries"]`.
- **CLIP safetensors**: `openai/clip-vit-base-patch32` has no `model.safetensors`; `ZeroShotModel::ClipVitBasePatch32` loads weights from `sentence-transformers/clip-ViT-B-32` (`0_CLIPModel/model.safetensors`) paired with `tokenizer.json` from `openai/clip-vit-base-patch32`.
- **Generated or downloaded files**: keep `*.safetensors`, `*.onnx`, and `js/LICENSE` (copied from root `LICENSE` by `js/build.mjs`) out of git.
- **PyPI license check**: both `.whl` and `.tar.gz` sdist archives must contain `LICENSE`, verified by `.github/scripts/check-license-files.py`.
- **Real-data smoke tests**: prefer public COGs (`https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif`, `https://huggingface.co/datasets/giswqs/geospatial/resolve/main/uc_berkeley.tif`) over synthetic-only verification for user-facing pipeline changes.

## Git & Release Conventions

- **Merge queue**: `main` uses a GitHub merge queue; merge approved green PRs with `gh pr merge <N> --squash` (omit `--delete-branch`).
- **Context pointers**:
  - Release workflow and Trusted Publishing (crates.io, PyPI, npm, GitHub Releases): read `.github/workflows/release.yml` and `.github/workflows/release-build.yml` before bumping versions, adding crates/packages, or cutting tags.
  - Documentation navigation and Zensical extensions (including Mermaid `custom_fences`): read `zensical.toml` and `docs/` when adding CLI subcommands, models, or public APIs.
  - Design principles and crate boundaries: read `docs/architecture.md` when introducing new crates or traits.
