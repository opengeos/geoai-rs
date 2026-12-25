# geoai-wasm

Pure-Rust GeoAI inference in WebAssembly (`wasm32-unknown-unknown`) powered by [huggingface/candle](https://github.com/huggingface/candle) (MobileSAM, SegFormer, DINOv2) and [terrio](https://github.com/opengeos/terrio) (`terrio::memory` for in-memory GeoTIFF decoding and GeoJSON export), wrapped in a browser Web Worker client.

## Installation

```bash
npm install geoai-wasm
```

## Quick Example (Browser Web Worker)

Use `GeoAiWorkerClient` to keep MobileSAM image encoding and prompt decoding off the browser UI thread. Copy or serve `node_modules/geoai-wasm/pkg/` from your static public directory (for example `/pkg/geoai_wasm.js` alongside `/pkg/geoai_wasm_bg.wasm`), or pass a bundler-resolved asset URL (such as `new URL("geoai-wasm/wasm", import.meta.url).href`):

```ts
import { GeoAiWorkerClient } from "geoai-wasm";

const client = new GeoAiWorkerClient({
  wasmModuleUrl: "/pkg/geoai_wasm.js",
});

// Load MobileSAM safetensors weights (TinyViT-5M, ~40 MB)
await client.initFromUrl(
  "https://huggingface.co/lmz/candle-sam/resolve/8b4cb7c743f3b3cb8afd212a86ae15b1bbfdac97/mobile_sam-tiny-vitt.safetensors",
);

// Decode a GeoTIFF / COG in memory and cache its MobileSAM image embedding
const cogUrl =
  "https://github.com/opengeos/datasets/releases/download/places/wa_building_image.tif";
const cogUint8Array = new Uint8Array(await (await fetch(cogUrl)).arrayBuffer());
const info = await client.setCogBytes(cogUint8Array);
console.log(info.width, info.height, info.crs_authority);

// Fast interactive prompt decoding reusing the cached embedding
const geojson = await client.segment({
  points: [[-117.5991, 47.6519]],
  prompt_crs: "EPSG:4326",
  dst_crs: "EPSG:4326",
});
```

## SegFormer, DINOv2, and GeoTIFF Previews

The same client also drives SegFormer and DINOv2 sessions and decodes previews in the worker:

```ts
// RGBA preview of an in-memory GeoTIFF / COG (no model needed)
const preview = await client.previewCogBytes(cogUint8Array, 512);

// SegFormer semantic segmentation from Hugging Face weights and config.json
await client.initSegFormerFromConfig(segformerWeights, configJson);
const semantic = await client.segmentSemanticTile(
  rgb, width, height, geotransform, "EPSG:3857", { dst_crs: "EPSG:4326" },
);
console.log(semantic.class_histogram, semantic.geojson);

// DINOv2 change detection between two co-registered RGB tiles
await client.initDinoV2(dinov2Weights, "dinov2-small");
const change = await client.changeDetectTiles(
  beforeRgb, afterRgb, width, height, geotransform, "EPSG:3857", { threshold: 0.35 },
);
console.log(change.mean_change, change.geojson);
```

`segmentSemanticCogBytes` segments a GeoTIFF / COG directly; see the [WebAssembly docs](https://rust.opengeoai.org/wasm/) for its memory limits.

## Building from Source

Requires the `wasm32-unknown-unknown` target and [`wasm-pack`](https://rustwasm.github.io/wasm-pack/):

```bash
rustup target add wasm32-unknown-unknown
cd js
node build.mjs web wasm-release
npm install
npm run build
```

Documentation: <https://rust.opengeoai.org/wasm/>

## License

MIT
