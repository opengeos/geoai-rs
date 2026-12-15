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
