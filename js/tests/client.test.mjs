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
