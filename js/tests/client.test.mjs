import test from "node:test";
import assert from "node:assert/strict";
import { GeoAiWorkerClient } from "../dist/index.js";

function createMockWorker(handler) {
  let terminated = false;
  const worker = {
    onmessage: null,
    onerror: null,
    onmessageerror: null,
    terminated: () => terminated,
    postMessage(payload, transfer) {
      queueMicrotask(() => {
        if (terminated) return;
        handler(worker, payload, transfer);
        // Detach transferred buffers as a real Worker would, so tests catch a client that
        // transfers the caller's own buffer.
        for (const buffer of transfer ?? []) structuredClone(buffer, { transfer: [buffer] });
      });
    },
    terminate() {
      terminated = true;
    },
  };
  return worker;
}

test("GeoAiWorkerClient matches RPC responses and recovers after worker crash", async () => {
  let spawns = 0;
  let lastWorker = null;
  const client = new GeoAiWorkerClient({
    wasmModuleUrl: "/fake/geoai_wasm.js",
    createWorker: () => {
      spawns += 1;
      lastWorker = createMockWorker((w, req) => {
        if (req.type === "init") {
          w.onmessage?.({
            data: { id: req.id, ok: true, result: { version: "0.3.1", modelSlug: req.modelSlug } },
          });
        } else if (req.type === "segment") {
          w.onmessage?.({
            data: {
              id: req.id,
              ok: true,
              result: { type: "FeatureCollection", features: [] },
            },
          });
        } else if (req.type === "dispose") {
          w.onmessage?.({ data: { id: req.id, ok: true, result: { ok: true } } });
        }
      });
      return lastWorker;
    },
  });

  const info = await client.init(new Uint8Array([1, 2, 3]), "mobile-sam");
  assert.equal(info.version, "0.3.1");
  assert.equal(client.failed, false);
  assert.equal(spawns, 1);

  // Simulate worker crash; pending request rejects, failed becomes true, and next init respawns worker.
  const segPromise = client.segment({ points: [[0, 0]] });
  lastWorker.onerror?.({ message: "OOM", preventDefault() {} });
  await assert.rejects(segPromise, /OOM/);
  assert.equal(client.failed, true);

  const recovered = await client.init(new Uint8Array([4, 5]), "mobile-sam");
  assert.equal(recovered.modelSlug, "mobile-sam");
  assert.equal(client.failed, false);
  assert.equal(spawns, 2);

  await client.dispose();
  assert.equal(lastWorker.terminated(), true);
});

test("GeoAiWorkerClient.dispose does not hang on a busy worker", async () => {
  let workerRef = null;
  const client = new GeoAiWorkerClient({
    wasmModuleUrl: "/fake/geoai_wasm.js",
    createWorker: () => {
      workerRef = createMockWorker((_w, _req) => {
        // Deliberately never respond (simulates synchronous WASM busy loop).
      });
      return workerRef;
    },
  });

  const t0 = Date.now();
  await client.dispose();
  const elapsed = Date.now() - t0;
  assert.equal(workerRef.terminated(), true);
  assert.ok(elapsed < 1000, `dispose took too long: ${elapsed}ms`);
});

test("GeoAiWorkerClient.initFromUrl transfers fetched buffer without cloning and checks SHA-256", async () => {
  const originalFetch = globalThis.fetch;
  let receivedLen = 0;
  try {
    const payload = new Uint8Array([10, 20, 30, 40]);
    const digest = await globalThis.crypto.subtle.digest("SHA-256", payload);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");

    globalThis.fetch = async () =>
      new Response(payload.slice(), { status: 200 });

    const client = new GeoAiWorkerClient({
      wasmModuleUrl: "/fake/geoai_wasm.js",
      createWorker: () =>
        createMockWorker((w, req, transfer) => {
          if (req.type === "init") {
            receivedLen = req.weights.byteLength;
            assert.equal(transfer.length, 1);
            assert.equal(transfer[0], req.weights.buffer);
            w.onmessage?.({
              data: { id: req.id, ok: true, result: { version: "0.3.1", modelSlug: req.modelSlug } },
            });
          } else {
            w.onmessage?.({ data: { id: req.id, ok: true, result: { ok: true } } });
          }
        }),
    });

    await assert.rejects(
      client.initFromUrl("https://example.test/m.safetensors", "mobile-sam", "0".repeat(64)),
      /SHA-256 mismatch/,
    );

    const res = await client.initFromUrl("https://example.test/m.safetensors", "mobile-sam", hex);
    assert.equal(res.modelSlug, "mobile-sam");
    assert.equal(receivedLen, 4);
    await client.dispose();
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("GeoAiWorkerClient.initFromUrl supports onProgress, AbortSignal, and verified Cache API caching", async () => {
  const originalFetch = globalThis.fetch;
  const originalCaches = globalThis.caches;
  const cacheStore = new Map();
  let fetchCalls = 0;

  globalThis.caches = {
    async open(name) {
      if (!cacheStore.has(name)) cacheStore.set(name, new Map());
      const bucket = cacheStore.get(name);
      return {
        async match(key) {
          const saved = bucket.get(key);
          return saved ? saved.clone() : undefined;
        },
        async put(key, resp) {
          bucket.set(key, resp.clone());
        },
        async delete(key) {
          return bucket.delete(key);
        },
      };
    },
  };

  try {
    const part1 = new Uint8Array([1, 2, 3, 4]);
    const part2 = new Uint8Array([5, 6, 7, 8]);
    const full = new Uint8Array([...part1, ...part2]);
    const digest = await globalThis.crypto.subtle.digest("SHA-256", full);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");

    globalThis.fetch = async (_url, init) => {
      fetchCalls += 1;
      if (init?.signal?.aborted) {
        const err = new Error("aborted");
        err.name = "AbortError";
        throw err;
      }
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(part1.slice());
          controller.enqueue(part2.slice());
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Length": String(full.byteLength) },
      });
    };

    const client = new GeoAiWorkerClient({
      wasmModuleUrl: "/fake/geoai_wasm.js",
      createWorker: () =>
        createMockWorker((w, req) => {
          if (req.type === "init") {
            w.onmessage?.({
              data: { id: req.id, ok: true, result: { version: "0.3.1", modelSlug: req.modelSlug } },
            });
          } else {
            w.onmessage?.({ data: { id: req.id, ok: true, result: { ok: true } } });
          }
        }),
    });

    // 1. Pre-aborted signal fails without fetching.
    const aborted = new AbortController();
    aborted.abort();
    await assert.rejects(
      client.initFromUrl("https://example.test/weights.safetensors", "mobile-sam", hex, {
        signal: aborted.signal,
        cacheName: "geoai-test-cache",
      }),
      (err) => err?.name === "AbortError",
    );
    assert.equal(fetchCalls, 0);

    // 2. Unhashed downloads must NOT populate the Cache API (prevents stale/unverified caching).
    const unhashed = await client.initFromUrl(
      "https://example.test/weights.safetensors",
      "mobile-sam",
      undefined,
      { cacheName: "geoai-test-cache" },
    );
    assert.equal(unhashed.modelSlug, "mobile-sam");
    assert.equal(fetchCalls, 1);
    assert.equal(cacheStore.get("geoai-test-cache")?.size ?? 0, 0);

    // 3. Failed SHA-256 must NOT populate the cache.
    await assert.rejects(
      client.initFromUrl("https://example.test/weights.safetensors", "mobile-sam", "f".repeat(64), {
        cacheName: "geoai-test-cache",
      }),
      /SHA-256 mismatch/,
    );
    assert.equal(fetchCalls, 2);
    assert.equal(cacheStore.get("geoai-test-cache")?.size ?? 0, 0);

    // 4. Verified download streams progress events and populates the cache.
    const events = [];
    const res1 = await client.initFromUrl("https://example.test/weights.safetensors", "mobile-sam", hex, {
      cacheName: "geoai-test-cache",
      onProgress: (p) => events.push(p),
    });
    assert.equal(res1.modelSlug, "mobile-sam");
    assert.equal(fetchCalls, 3);
    assert.deepEqual(events, [
      { loaded: 4, total: 8 },
      { loaded: 8, total: 8 },
    ]);
    assert.equal(cacheStore.get("geoai-test-cache")?.size, 1);

    // 5. Subsequent call serves verified bytes from Cache API with zero additional fetch calls.
    const cachedEvents = [];
    const res2 = await client.initFromUrl("https://example.test/weights.safetensors", "mobile-sam", hex, {
      cacheName: "geoai-test-cache",
      onProgress: (p) => cachedEvents.push(p),
    });
    assert.equal(res2.modelSlug, "mobile-sam");
    assert.equal(fetchCalls, 3);
    assert.deepEqual(cachedEvents, [{ loaded: 8, total: 8 }]);

    await client.dispose();
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.caches = originalCaches;
  }
});

test("GeoAiWorkerClient dispatches previewCogBytes, SegFormer, and DINOv2 RPCs with transferable buffers", async () => {
  const seen = [];
  const client = new GeoAiWorkerClient({
    wasmModuleUrl: "/fake/geoai_wasm.js",
    wasmBinaryUrl: "/fake/geoai_wasm_bg.wasm",
    createWorker: () =>
      createMockWorker((w, req, transfer) => {
        seen.push({ type: req.type, transferLen: transfer.length });
        switch (req.type) {
          case "previewCogBytes":
            assert.equal(req.maxSize, 512);
            assert.deepEqual(req.bands, [4, 3, 2]);
            assert.equal(transfer[0], req.tifBytes.buffer);
            w.onmessage?.({
              data: {
                id: req.id,
                ok: true,
                result: { width: 2, height: 2, rgba_base64: "AAAA", info: { width: 2, height: 2, bands: 4, crs_label: "EPSG:4326", crs_authority: "EPSG:4326", geotransform: [0, 1, 0, 2, 0, -1], bounds: [0, 0, 2, 2] } },
              },
            });
            break;
          case "initSegFormer":
            assert.equal(transfer[0], req.weights.buffer);
            w.onmessage?.({
              data: {
                id: req.id,
                ok: true,
                result: {
                  version: "0.3.1",
                  modelSlug: req.configJson ? "segformer-config" : req.presetSlug,
                },
              },
            });
            break;
          case "segFormerSegmentTile":
            assert.equal(transfer[0], req.rgbBytes.buffer);
            w.onmessage?.({
              data: {
                id: req.id,
                ok: true,
                result: { width: 2, height: 2, num_classes: 2, class_names: ["bg", "building"], class_histogram: { "1": 4 } },
              },
            });
            break;
          case "segFormerSegmentCogBytes":
            assert.equal(transfer[0], req.tifBytes.buffer);
            w.onmessage?.({
              data: {
                id: req.id,
                ok: true,
                result: { width: 2, height: 2, num_classes: 2, class_names: ["bg", "building"], class_histogram: { "0": 4 } },
              },
            });
            break;
          case "initDinoV2":
            assert.equal(req.modelSlug, "dinov2-small");
            assert.equal(transfer[0], req.weights.buffer);
            w.onmessage?.({
              data: { id: req.id, ok: true, result: { version: "0.3.1", modelSlug: req.modelSlug } },
            });
            break;
          case "dinoV2EmbedTile":
            assert.equal(transfer[0], req.rgbBytes.buffer);
            w.onmessage?.({
              data: {
                id: req.id,
                ok: true,
                result: { vector: [0.5, 0.5], patch_grid: { rows: 1, cols: 1, dim: 2 } },
              },
            });
            break;
          case "dinoV2ChangeDetectTiles":
            assert.equal(transfer.length, 2);
            assert.equal(transfer[0], req.beforeRgb.buffer);
            assert.equal(transfer[1], req.afterRgb.buffer);
            w.onmessage?.({
              data: {
                id: req.id,
                ok: true,
                result: { width: 2, height: 2, mean_change: 0.25, max_change: 0.8, threshold: 0.35 },
              },
            });
            break;
          default:
            w.onmessage?.({ data: { id: req.id, ok: true, result: { ok: true } } });
        }
      }),
  });

  const gt = [0, 1, 0, 2, 0, -1];
  const rgb = new Uint8Array(2 * 2 * 3);
  const tif = new Uint8Array([73, 73, 42, 0]);
  const weights = new Uint8Array([1, 2, 3]);

  const preview = await client.previewCogBytes(tif, 512, [4, 3, 2]);
  assert.equal(preview.width, 2);

  const sf1 = await client.initSegFormerFromConfig(weights, "{}");
  assert.equal(sf1.modelSlug, "segformer-config");
  const sf2 = await client.initSegFormerFromPreset("segformer-b0", 2, weights, ["bg", "building"]);
  assert.equal(sf2.modelSlug, "segformer-b0");
  const segTile = await client.segmentSemanticTile(rgb, 2, 2, gt, "EPSG:4326", { polygonize: false });
  assert.equal(segTile.num_classes, 2);
  const segCog = await client.segmentSemanticCogBytes(tif, { background_class: 0 });
  assert.equal(segCog.num_classes, 2);
  await client.disposeSegFormer();

  const dino = await client.initDinoV2(weights, "dinov2-small");
  assert.equal(dino.modelSlug, "dinov2-small");
  const emb = await client.embedTile(rgb, 2, 2, gt);
  assert.deepEqual(emb.vector, [0.5, 0.5]);
  const chg = await client.changeDetectTiles(rgb, rgb, 2, 2, gt, "EPSG:4326", { threshold: 0.35 });
  assert.equal(chg.mean_change, 0.25);
  await client.disposeDinoV2();

  // Original caller buffers must remain intact (not detached).
  assert.equal(tif.byteLength, 4);
  assert.equal(rgb.byteLength, 12);
  assert.equal(weights.byteLength, 3);
  assert.deepEqual(
    seen.map((s) => s.type),
    [
      "previewCogBytes",
      "initSegFormer",
      "initSegFormer",
      "segFormerSegmentTile",
      "segFormerSegmentCogBytes",
      "disposeSegFormer",
      "initDinoV2",
      "dinoV2EmbedTile",
      "dinoV2ChangeDetectTiles",
      "disposeDinoV2",
    ],
  );

  await client.dispose();
});

test("GeoAiWorkerClient respawns the worker after a fatal response but not after an ordinary error", async () => {
  // First byte of a fake raster that tells the mock worker to report a WASM abort.
  const ABORT = 0xff;
  const workers = [];
  const client = new GeoAiWorkerClient({
    wasmModuleUrl: "/fake/geoai_wasm.js",
    createWorker: () => {
      const worker = createMockWorker((w, req) => {
        if (req.type === "segFormerSegmentCogBytes") {
          const fatal = req.tifBytes[0] === ABORT;
          w.onmessage?.({
            data: { id: req.id, ok: false, error: fatal ? "unreachable" : "bad options", ...(fatal && { fatal }) },
          });
        } else if (req.type === "initSegFormer") {
          w.onmessage?.({
            data: { id: req.id, ok: true, result: { version: "0.3.1", modelSlug: "segformer-config" } },
          });
        }
        // `segment` never answers, so it is still pending when the abort arrives.
      });
      workers.push(worker);
      return worker;
    },
  });
  const weights = new Uint8Array([1]);
  await client.initSegFormerFromConfig(weights, "{}");

  await assert.rejects(client.segmentSemanticCogBytes(new Uint8Array(1)), /^Error: bad options$/);
  assert.equal(client.failed, false);
  assert.equal(workers[0].terminated(), false);

  const pending = assert.rejects(client.segment({ points: [[0, 0]] }), /WASM module aborted: unreachable/);
  await assert.rejects(client.segmentSemanticCogBytes(new Uint8Array([ABORT])), /WASM module aborted: unreachable/);
  await pending;
  assert.equal(client.failed, true);
  assert.equal(workers[0].terminated(), true);
  await assert.rejects(client.segment({ points: [[0, 0]] }), /WASM module aborted/);
  assert.equal(workers.length, 1);

  await client.initSegFormerFromConfig(weights, "{}");
  assert.equal(client.failed, false);
  assert.equal(workers.length, 2);

  // A late message from the replaced worker must not fail its successor.
  workers[0].onmessage({ data: { id: 1, ok: false, error: "unreachable", fatal: true } });
  assert.equal(client.failed, false);
  assert.equal(workers[1].terminated(), false);

  await assert.rejects(client.segmentSemanticCogBytes(new Uint8Array([ABORT])), /WASM module aborted/);
  await client.dispose();
  await assert.rejects(client.segment({ points: [[0, 0]] }), /has been disposed/);
  assert.equal(workers.length, 2);
});

test("GeoAiWorkerClient.dispose settles when the WASM module aborts while disposing", async () => {
  let worker = null;
  const client = new GeoAiWorkerClient({
    wasmModuleUrl: "/fake/geoai_wasm.js",
    createWorker: () => {
      worker = createMockWorker((w, req) => {
        w.onmessage?.({ data: { id: req.id, ok: false, error: "unreachable", fatal: true } });
      });
      return worker;
    },
  });
  await client.dispose();
  assert.equal(worker.terminated(), true);
});

test("GeoAiWorkerClient.initFromUrl rejects when its worker was replaced during the download", async () => {
  const originalFetch = globalThis.fetch;
  let finishFetch;
  globalThis.fetch = () => new Promise((resolve) => { finishFetch = resolve; });
  try {
    const loaded = [];
    let worker = null;
    const client = new GeoAiWorkerClient({
      wasmModuleUrl: "/fake/geoai_wasm.js",
      createWorker: () => {
        worker = createMockWorker((w, req) => {
          if (req.type === "init") loaded.push([...req.weights]);
          const fatal = req.type === "segment";
          w.onmessage?.({
            data: fatal
              ? { id: req.id, ok: false, error: "unreachable", fatal }
              : { id: req.id, ok: true, result: { version: "0.3.1", modelSlug: req.modelSlug } },
          });
        });
        return worker;
      },
    });

    const stale = client.initFromUrl("https://example.test/a.safetensors");
    await assert.rejects(client.segment({ points: [[0, 0]] }), /WASM module aborted/);
    await client.init(new Uint8Array([7]));
    finishFetch(new Response(new Uint8Array([9]), { status: 200 }));

    await assert.rejects(stale, /worker was replaced/i);
    assert.deepEqual(loaded, [[7]]);
    assert.equal(client.failed, false);
    await client.dispose();
  } finally {
    globalThis.fetch = originalFetch;
  }
});
