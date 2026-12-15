import test from "node:test";
import assert from "node:assert/strict";
import { GeoAiControl, plugin } from "../dist/geolibre.js";

test("GeoAiControl sanitizes mode, omits URLs from getState, and guards applyState", () => {
  // Malicious mode string must fall back to "wasm" rather than persisting unvalidated input.
  const ctrl = new GeoAiControl({
    mode: '<img src=x onerror=alert(1)>',
    backendUrl: "http://localhost:9000/secret?token=abc",
    weightsUrl: "https://internal.example/model.safetensors",
    collapsed: false,
  });

  const state = ctrl.getState();
  assert.deepEqual(state, { mode: "wasm", collapsed: false });
  assert.equal("backendUrl" in state, false);
  assert.equal("weightsUrl" in state, false);

  ctrl.applyState({
    mode: "backend",
    collapsed: true,
    backendUrl: "https://evil.example/steal",
    weightsUrl: "https://evil.example/bad.safetensors",
  });
  assert.deepEqual(ctrl.getState(), { mode: "backend", collapsed: true });
});

test("plugin.activate is idempotent and does not add duplicate map controls", () => {
  const added = [];
  const removed = [];
  const fakeApp = {
    addMapControl(ctrl, pos) {
      added.push({ ctrl, pos });
    },
    removeMapControl(ctrl) {
      removed.push(ctrl);
    },
  };

  const c1 = plugin.activate(fakeApp);
  const c2 = plugin.activate(fakeApp);
  assert.equal(c1, c2);
  assert.equal(added.length, 1);

  plugin.deactivate(fakeApp);
  assert.equal(removed.length, 1);
});

test("GeoAiControl.initWasm re-initializes when the underlying worker client failed", async () => {
  const ctrl = new GeoAiControl({ mode: "wasm" });
  let initCalls = 0;
  let failed = true;
  ctrl.client = {
    get failed() {
      return failed;
    },
    async initFromUrl() {
      initCalls += 1;
      failed = false;
      return { modelSlug: "mobile-sam", version: "0.3.1" };
    },
  };
  ctrl.modelLoaded = true;

  const ok = await ctrl.initWasm();
  assert.equal(ok, true);
  assert.equal(initCalls, 1);

  // Subsequent call while healthy must reuse the loaded session.
  const ok2 = await ctrl.initWasm();
  assert.equal(ok2, true);
  assert.equal(initCalls, 1);

  // Concurrent initWasm() during recovery must await the in-flight reload even if
  // initFromUrl clears client.failed before resolving.
  let resolveReload;
  failed = true;
  ctrl.client = {
    get failed() {
      return failed;
    },
    initFromUrl() {
      initCalls += 1;
      failed = false;
      return new Promise((resolve) => {
        resolveReload = () => resolve({ modelSlug: "mobile-sam", version: "0.3.1" });
      });
    },
  };
  let p2Settled = false;
  const p1 = ctrl.initWasm();
  const p2 = ctrl.initWasm().then((v) => {
    p2Settled = true;
    return v;
  });
  await Promise.resolve();
  assert.equal(initCalls, 2);
  assert.equal(p2Settled, false);
  resolveReload();
  assert.equal(await p1, true);
  assert.equal(await p2, true);
  assert.equal(p2Settled, true);
});
