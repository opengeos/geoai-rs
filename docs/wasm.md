# WebAssembly, GeoLibre, and RustGIS Plugins

`geoai-rs` compiles directly to `wasm32-unknown-unknown` using pure-Rust Candle (`geoai-candle` with the `wasm` feature) and `terrio::memory` for in-memory GeoTIFF decoding and GeoJSON export.

## Building `geoai-wasm`

Install the `wasm32-unknown-unknown` target and [`wasm-pack`](https://rustwasm.github.io/wasm-pack/):

```bash
rustup target add wasm32-unknown-unknown
node js/build.mjs web wasm-release
npm --prefix js install
npm --prefix js run build
```

This compiles `crates/geoai-wasm` into `js/pkg/` with the size-optimized `[profile.wasm-release]` profile (keeping `opt-level = 3` on Candle tensor math crates) and compiles the TypeScript worker wrapper into `js/dist/`. When integrating locally, install the `js/` package (for example with `npm install ./js`) and serve `js/pkg/` at the `wasmModuleUrl` path (such as `/pkg/geoai_wasm.js`).

## Browser Web Worker Usage (`geoai-wasm` npm package)

Use `GeoAiWorkerClient` from `js/` to keep model inference and GeoTIFF decoding off the browser UI thread. For example, with MobileSAM:

```ts
import { GeoAiWorkerClient } from "geoai-wasm";

const client = new GeoAiWorkerClient({
  wasmModuleUrl: "/pkg/geoai_wasm.js",
});

await client.initFromUrl(
  "https://huggingface.co/lmz/candle-sam/resolve/8b4cb7c743f3b3cb8afd212a86ae15b1bbfdac97/mobile_sam-tiny-vitt.safetensors",
  "mobile-sam",
  "<expected-sha256-hex>",
  {
    cacheName: "geoai-weights-v1",
    onProgress: ({ loaded, total }) => {
      console.log(`weights: ${loaded}/${total ?? "?"} bytes`);
    },
  },
);

// Decode a GeoTIFF / COG in memory and cache its MobileSAM image embedding
const info = await client.setCogBytes(cogUint8Array);

// Fast interactive prompt decoding reusing the cached embedding
const geojson = await client.segment({
  points: [[-117.5991, 47.6519]],
  prompt_crs: "EPSG:4326",
  dst_crs: "EPSG:4326",
});
```

`initFromUrl` also accepts an optional `AbortSignal` (`signal`), streaming progress callback (`onProgress`), and Web Cache API bucket (`cacheName`). Caching requires `expectedSha256` so only digest-verified weights are stored in or served from the Cache API.

## Multi-Model WASM Exports and GeoTIFF Previews

In addition to `GeoAiSession` (MobileSAM / SAM), `geoai-wasm` exports:

- **`GeoAiSegFormerSession`**: in-browser SegFormer (`B0`-`B5`) semantic segmentation (`fromWeightsAndConfig`, `fromPresetWeights`, `segmentTile`, `segmentCogBytes`), returning class histograms and polygonized GeoJSON.
- **`GeoAiDinoV2Session`**: in-browser DINOv2 (`dinov2-small`, `dinov2-base`, `dinov2-large`) global/patch tile embeddings (`embedTile`) and dense patch-embedding change detection (`changeDetectTiles`, defaulting `threshold` to `0.35` to emit polygons for map overlays, or `threshold: null` to skip polygonization).
- **`previewCogBytes(tifBytes, maxSize, bands?)`**: decodes an in-memory GeoTIFF or COG using an appropriate overview level and returns a box-filtered RGBA preview (`{ width, height, rgba_base64, info }`, with `alpha = 0` on NoData pixels) suitable for `<canvas>` or MapLibre image overlays. For large rasters in 32-bit WASM, include overviews (e.g. a Cloud Optimized GeoTIFF) so preview decoding avoids reading a full 2048 px base image.

`GeoAiWorkerClient` wraps all of these in the Web Worker:

| WASM export | `GeoAiWorkerClient` methods |
| --- | --- |
| `previewCogBytes` | `previewCogBytes` |
| `GeoAiSegFormerSession` | `initSegFormerFromConfig`, `initSegFormerFromPreset`, `segmentSemanticTile`, `segmentSemanticCogBytes`, `disposeSegFormer` |
| `GeoAiDinoV2Session` | `initDinoV2`, `embedTile`, `changeDetectTiles`, `disposeDinoV2` |

```ts
await client.initSegFormerFromConfig(segformerWeights, configJson);
const semantic = await client.segmentSemanticTile(
  rgb, width, height, geotransform, "EPSG:3857", { dst_crs: "EPSG:4326" },
);
console.log(semantic.class_histogram, semantic.geojson);
```

MobileSAM, SegFormer, and DINOv2 sessions can be loaded side by side, but they share one worker and one 32-bit WASM memory. If a call aborts inside WASM (typically out of memory), it rejects with `GeoAI WASM module aborted: ...`, every other pending call rejects too, and `client.failed` becomes `true`. All loaded sessions are lost, but the client is reusable: call an init method again for each model you need, and it starts a fresh worker. Use a second `GeoAiWorkerClient` for previews to isolate them from loaded models.

SegFormer upsamples and reduces its logits in row chunks, so peak memory no longer grows with `width * height * num_classes`. The per-pixel class IDs and confidences still scale with the tile. With SegFormer-B0 and 150 ADE20K classes, WASM memory peaked at about 420 MB for a 1734 x 1743 GeoTIFF with polygon output, and a 2048 x 2048 tile also fits. `segmentSemanticCogBytes` decodes up to 2048 px per side.

## GeoLibre Plugin (`plugins/geolibre/`)

`plugins/geolibre/` provides a MapLibre GL JS control following the `opengeos/geolibre-plugin-template` host API contract (`plugin.json` + `src/geolibre.ts`):

- **In-browser mode (default)**: captures the visible MapLibre canvas as an RGB tile, runs MobileSAM inside the `geoai-wasm` Web Worker, renders live polygon previews, and exports GeoJSON.
- **Local or remote backend mode**: forwards map-space prompts to an external HTTP endpoint configured via `GeoAiControlOptions.backendUrl` (accepting a JSON body `{ points, bg_points, prompt_space, prompt_crs, dst_crs, best_only }` and returning a GeoJSON `FeatureCollection`) for GPU-accelerated ViT-B/L/H models or large tiled COGs.

## RustGIS WASM Plugin (`plugins/rustgis/`)

`plugins/rustgis/` implements a RustGIS ABI v1 WebAssembly plugin (`rustgis-plugin`) wrapping `geoai-core` and `geoai-candle` (MobileSAM):

```bash
cd plugins/rustgis
cargo test
python3 scripts/package.py
```

The packaged `.rgplugin` archive contains `plugin.json` and `plugin.wasm`, exposing `model-status`, `load-weights`, `encode-tile`, `segment-point`, and `segment-box` commands that add segmented GeoJSON layers directly to the RustGIS map via `host::add_layer` (emitting reduced feature properties `area_px`, `score`, and `stability_score` for the top-scoring mask). For stateless ABI v1 hosts that create a fresh WASM instance per command, `segment-point` and `segment-box` accept `weights_base64`, `rgb_base64`, `width`, `height`, and `geotransform` directly in a single call.
