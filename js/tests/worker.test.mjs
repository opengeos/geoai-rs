import test from "node:test";
import assert from "node:assert/strict";

// Fake wasm-bindgen module recording every call, imported by the worker through a data: URL.
const calls = [];
globalThis.__geoaiCalls = calls;
const fakeModule = `
const calls = globalThis.__geoaiCalls;
const record = (name, result = {}) => (...args) => {
  calls.push([name, ...args]);
  return JSON.stringify(result);
};
const session = (kind, methods) => {
  const s = { free: () => { calls.push([kind + ".free"]); } };
  for (const m of methods) {
    s[m] = (...args) => {
      if (globalThis.__geoaiThrow) throw globalThis.__geoaiThrow;
      return record(kind + "." + m, { from: m })(...args);
    };
  }
  return s;
};
export default async (url) => { calls.push(["instantiate", url]); };
export const version = () => "9.9.9";
export const previewCogBytes = record("previewCogBytes", { width: 1 });
export const GeoAiSession = {
  fromModelWeights(...args) { calls.push(["sam.load", ...args]); return session("sam", []); },
};
export const GeoAiSegFormerSession = {
  fromWeightsAndConfig(...args) {
    calls.push(["segformer.config", ...args]);
    return session("segformer", ["segmentTile", "segmentCogBytes"]);
  },
  fromPresetWeights(...args) {
    calls.push(["segformer.preset", ...args]);
    return session("segformer", ["segmentTile", "segmentCogBytes"]);
  },
};
export const GeoAiDinoV2Session = {
  fromModelWeights(...args) {
    calls.push(["dinov2.load", ...args]);
    return session("dinov2", ["embedTile", "changeDetectTiles"]);
  },
};
`;
const wasmModuleUrl = `data:text/javascript,${encodeURIComponent(fakeModule)}`;
const wasmBinaryUrl = "/fake/geoai_wasm_bg.wasm";

const responses = new Map();
globalThis.postMessage = (resp) => {
  responses.get(resp.id)(resp);
  responses.delete(resp.id);
};
await import("../dist/worker.js");

let nextId = 1;
function request(req) {
  const id = nextId++;
  return new Promise((resolve) => {
    responses.set(id, resolve);
    globalThis.onmessage({ data: { ...req, id } });
  });
}

const bytes = new Uint8Array([1, 2, 3]);
const gt = [0, 1, 0, 2, 0, -1];
const names = () => calls.map(([name]) => name);

test("worker forwards arguments to the WASM bindings in order and instantiates once", async () => {
  calls.length = 0;
  const load = { wasmModuleUrl, wasmBinaryUrl, weights: bytes };

  const early = await request({ type: "dinoV2EmbedTile", rgbBytes: bytes, width: 1, height: 1, geotransform: gt });
  assert.equal(early.ok, false);
  assert.match(early.error, /not initialized/);

  const preview = await request({
    type: "previewCogBytes", wasmModuleUrl, wasmBinaryUrl, tifBytes: bytes, maxSize: 64, bands: [4, 3, 2],
  });
  assert.deepEqual(preview.result, { width: 1 });
  await request({ type: "init", modelSlug: "mobile-sam", ...load });
  await request({ type: "initSegFormer", presetSlug: "segformer-b0", numClasses: 2, classNames: ["a", "b"], ...load });
  await request({
    type: "segFormerSegmentTile", rgbBytes: bytes, width: 1, height: 1, geotransform: gt, crs: "EPSG:3857",
    options: { polygonize: false },
  });
  await request({ type: "segFormerSegmentCogBytes", tifBytes: bytes });
  await request({ type: "initDinoV2", modelSlug: "dinov2-base", ...load });
  await request({ type: "dinoV2EmbedTile", rgbBytes: bytes, width: 1, height: 1, geotransform: gt });
  const change = await request({
    type: "dinoV2ChangeDetectTiles", beforeRgb: bytes, afterRgb: new Uint8Array([4]), width: 1, height: 1,
    geotransform: gt, options: { threshold: null },
  });
  assert.deepEqual(change.result, { from: "changeDetectTiles" });

  const affine = new Float64Array(gt);
  assert.deepEqual(calls, [
    ["instantiate", wasmBinaryUrl],
    ["previewCogBytes", bytes, 64, new Uint32Array([4, 3, 2])],
    ["sam.load", "mobile-sam", bytes],
    ["segformer.preset", "segformer-b0", 2, bytes, '["a","b"]'],
    ["segformer.segmentTile", bytes, 1, 1, affine, "EPSG:3857", '{"polygonize":false}'],
    ["segformer.segmentCogBytes", bytes, null],
    ["dinov2.load", "dinov2-base", bytes],
    ["dinov2.embedTile", bytes, 1, 1, affine],
    ["dinov2.changeDetectTiles", bytes, new Uint8Array([4]), 1, 1, affine, null, '{"threshold":null}'],
  ]);

  calls.length = 0;
  await request({ type: "dispose" });
  assert.deepEqual(names().sort(), ["dinov2.free", "sam.free", "segformer.free"]);
});

test("worker keeps the SegFormer session when an initSegFormer request is invalid", async () => {
  calls.length = 0;
  const load = { wasmModuleUrl, wasmBinaryUrl, weights: bytes };
  await request({ type: "initSegFormer", configJson: "{}", ...load });
  const invalid = await request({ type: "initSegFormer", presetSlug: "segformer-b0", ...load });
  assert.equal(invalid.ok, false);
  assert.match(invalid.error, /requires either 'configJson'/);
  assert.equal((await request({ type: "segFormerSegmentCogBytes", tifBytes: bytes })).ok, true);
  assert.deepEqual(names(), ["segformer.config", "segformer.segmentCogBytes"]);

  await request({ type: "initSegFormer", configJson: "{}", ...load });
  await request({ type: "disposeSegFormer" });
  assert.deepEqual(names().slice(2), ["segformer.free", "segformer.config", "segformer.free"]);
  assert.equal((await request({ type: "segFormerSegmentCogBytes", tifBytes: bytes })).ok, false);
});

// Keep this test last: an abort poisons the worker module, which is imported once per process.
test("worker reports a WASM trap as fatal and never touches the aborted instance again", async () => {
  const load = { wasmModuleUrl, wasmBinaryUrl, weights: bytes };
  const segment = { type: "segFormerSegmentCogBytes", tifBytes: bytes };
  await request({ type: "initSegFormer", configJson: "{}", ...load });

  try {
    globalThis.__geoaiThrow = new Error("bad options");
    const ordinary = await request(segment);
    assert.equal(ordinary.error, "bad options");
    assert.equal(ordinary.fatal, undefined);
    globalThis.__geoaiThrow = null;
    assert.equal((await request(segment)).ok, true);

    calls.length = 0;
    globalThis.__geoaiThrow = new WebAssembly.RuntimeError("unreachable");
    // Sent together, so the later requests are already queued when the first one traps.
    const results = Promise.all([
      request(segment),
      request({ type: "initSegFormer", configJson: "{}", ...load }),
      request({ type: "dispose" }),
    ]);
    for (const resp of await results) {
      assert.equal(resp.ok, false);
      assert.equal(resp.error, "unreachable");
      assert.equal(resp.fatal, true);
    }
    assert.deepEqual(calls, []);
  } finally {
    globalThis.__geoaiThrow = null;
  }
});
