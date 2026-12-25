/// <reference lib="webworker" />

import type {
  GeoAiWasmDinoV2SessionLike,
  GeoAiWasmModuleLike,
  GeoAiWasmSegFormerSessionLike,
  GeoAiWasmSessionLike,
  WorkerRequest,
  WorkerResponse,
} from "./types.js";

let wasmMod: GeoAiWasmModuleLike | null = null;
let wasmModuleKey: string | null = null;
let session: GeoAiWasmSessionLike | null = null;
let segFormerSession: GeoAiWasmSegFormerSessionLike | null = null;
let dinoV2Session: GeoAiWasmDinoV2SessionLike | null = null;
// Message of the trap that aborted the WASM instance. An aborted call never unwinds, so its session
// stays borrowed and the heap may be inconsistent: nothing may run on this instance again.
let abortMessage: string | null = null;

async function ensureWasmModule(
  wasmModuleUrl: string,
  wasmBinaryUrl?: string,
): Promise<GeoAiWasmModuleLike> {
  const key = `${wasmModuleUrl}|${wasmBinaryUrl ?? ""}`;
  if (wasmMod && wasmModuleKey === key) {
    return wasmMod;
  }
  const mod = (await import(/* @vite-ignore */ wasmModuleUrl)) as GeoAiWasmModuleLike;
  if (typeof mod.default === "function") {
    await mod.default(wasmBinaryUrl);
  }
  if (typeof mod.init_panic_hook === "function") {
    mod.init_panic_hook();
  }
  wasmMod = mod;
  wasmModuleKey = key;
  return mod;
}

function requireSession(): GeoAiWasmSessionLike {
  if (!session) {
    throw new Error("GeoAiSession is not initialized; send an 'init' message first.");
  }
  return session;
}

function requireSegFormerSession(): GeoAiWasmSegFormerSessionLike {
  if (!segFormerSession) {
    throw new Error(
      "GeoAiSegFormerSession is not initialized; send an 'initSegFormer' message first.",
    );
  }
  return segFormerSession;
}

function requireDinoV2Session(): GeoAiWasmDinoV2SessionLike {
  if (!dinoV2Session) {
    throw new Error(
      "GeoAiDinoV2Session is not initialized; send an 'initDinoV2' message first.",
    );
  }
  return dinoV2Session;
}

async function handleRequest(req: WorkerRequest): Promise<unknown> {
  switch (req.type) {
    case "init": {
      const mod = await ensureWasmModule(req.wasmModuleUrl, req.wasmBinaryUrl);
      if (session) {
        session.free();
        session = null;
      }
      const slug = req.modelSlug ?? "mobile-sam";
      session = mod.GeoAiSession.fromModelWeights(slug, req.weights);
      return { version: mod.version(), modelSlug: slug };
    }
    case "setTile": {
      const s = requireSession();
      s.setTile(
        req.rgbBytes,
        req.width,
        req.height,
        new Float64Array(req.geotransform),
        req.crs ?? null,
      );
      return { ok: true };
    }
    case "setCogBytes": {
      const s = requireSession();
      const bands = req.bands ? new Uint32Array(req.bands) : null;
      return JSON.parse(s.setCogBytes(req.tifBytes, bands));
    }
    case "segment": {
      const s = requireSession();
      return JSON.parse(s.segment(JSON.stringify(req.prompts)));
    }
    case "segmentCogBytes": {
      const s = requireSession();
      return JSON.parse(s.segmentCogBytes(req.tifBytes, JSON.stringify(req.prompts)));
    }
    case "autoMask": {
      const s = requireSession();
      return JSON.parse(s.autoMask(JSON.stringify(req.options ?? {})));
    }
    case "clearTile": {
      if (session) {
        session.clearTile();
      }
      return { ok: true };
    }
    case "previewCogBytes": {
      const mod = await ensureWasmModule(req.wasmModuleUrl, req.wasmBinaryUrl);
      if (typeof mod.previewCogBytes !== "function") {
        throw new Error("This geoai-wasm module does not export previewCogBytes.");
      }
      const bands = req.bands ? new Uint32Array(req.bands) : null;
      return JSON.parse(mod.previewCogBytes(req.tifBytes, req.maxSize, bands));
    }
    case "initSegFormer": {
      const mod = await ensureWasmModule(req.wasmModuleUrl, req.wasmBinaryUrl);
      if (!mod.GeoAiSegFormerSession) {
        throw new Error("This geoai-wasm module does not export GeoAiSegFormerSession.");
      }
      const { configJson, presetSlug, numClasses } = req;
      if (configJson === undefined && (!presetSlug || numClasses === undefined)) {
        throw new Error(
          "initSegFormer requires either 'configJson' or both 'presetSlug' and 'numClasses'.",
        );
      }
      // Free the old session before loading (as `init` does): 32-bit WASM memory cannot shrink,
      // so holding two models at once would permanently raise the worker's footprint.
      if (segFormerSession) {
        segFormerSession.free();
        segFormerSession = null;
      }
      if (configJson !== undefined) {
        segFormerSession = mod.GeoAiSegFormerSession.fromWeightsAndConfig(
          req.weights,
          configJson,
        );
        return { version: mod.version(), modelSlug: "segformer-config" };
      }
      const classNamesJson = req.classNames ? JSON.stringify(req.classNames) : null;
      segFormerSession = mod.GeoAiSegFormerSession.fromPresetWeights(
        presetSlug!,
        numClasses!,
        req.weights,
        classNamesJson,
      );
      return { version: mod.version(), modelSlug: presetSlug! };
    }
    case "segFormerSegmentTile": {
      const s = requireSegFormerSession();
      const optionsJson = req.options ? JSON.stringify(req.options) : null;
      return JSON.parse(
        s.segmentTile(
          req.rgbBytes,
          req.width,
          req.height,
          new Float64Array(req.geotransform),
          req.crs ?? null,
          optionsJson,
        ),
      );
    }
    case "segFormerSegmentCogBytes": {
      const s = requireSegFormerSession();
      const optionsJson = req.options ? JSON.stringify(req.options) : null;
      return JSON.parse(s.segmentCogBytes(req.tifBytes, optionsJson));
    }
    case "disposeSegFormer": {
      if (segFormerSession) {
        segFormerSession.free();
        segFormerSession = null;
      }
      return { ok: true };
    }
    case "initDinoV2": {
      const mod = await ensureWasmModule(req.wasmModuleUrl, req.wasmBinaryUrl);
      if (!mod.GeoAiDinoV2Session) {
        throw new Error("This geoai-wasm module does not export GeoAiDinoV2Session.");
      }
      if (dinoV2Session) {
        dinoV2Session.free();
        dinoV2Session = null;
      }
      const slug = req.modelSlug ?? "dinov2-small";
      dinoV2Session = mod.GeoAiDinoV2Session.fromModelWeights(slug, req.weights);
      return { version: mod.version(), modelSlug: slug };
    }
    case "dinoV2EmbedTile": {
      const s = requireDinoV2Session();
      return JSON.parse(
        s.embedTile(req.rgbBytes, req.width, req.height, new Float64Array(req.geotransform)),
      );
    }
    case "dinoV2ChangeDetectTiles": {
      const s = requireDinoV2Session();
      const optionsJson = req.options ? JSON.stringify(req.options) : null;
      return JSON.parse(
        s.changeDetectTiles(
          req.beforeRgb,
          req.afterRgb,
          req.width,
          req.height,
          new Float64Array(req.geotransform),
          req.crs ?? null,
          optionsJson,
        ),
      );
    }
    case "disposeDinoV2": {
      if (dinoV2Session) {
        dinoV2Session.free();
        dinoV2Session = null;
      }
      return { ok: true };
    }
    case "dispose": {
      if (session) {
        session.free();
        session = null;
      }
      if (segFormerSession) {
        segFormerSession.free();
        segFormerSession = null;
      }
      if (dinoV2Session) {
        dinoV2Session.free();
        dinoV2Session = null;
      }
      return { ok: true };
    }
  }
}

const workerScope = globalThis as unknown as DedicatedWorkerGlobalScope;

// Serialize incoming messages so async `init` calls never overlap, leak WASM sessions,
// or race ahead of subsequent `setTile`/`segment` commands.
let requestQueue: Promise<void> = Promise.resolve();

workerScope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  requestQueue = requestQueue.then(async () => {
    if (abortMessage !== null) {
      const resp: WorkerResponse = { id: req.id, ok: false, error: abortMessage, fatal: true };
      workerScope.postMessage(resp);
      return;
    }
    try {
      const result = await handleRequest(req);
      const resp: WorkerResponse = { id: req.id, ok: true, result };
      workerScope.postMessage(resp);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const resp: WorkerResponse = { id: req.id, ok: false, error: message };
      if (err instanceof WebAssembly.RuntimeError) {
        abortMessage = message;
        resp.fatal = true;
      }
      workerScope.postMessage(resp);
    }
  }).catch((err) => {
    // Keep the request queue alive even if posting a response throws.
    console.error("GeoAI worker failed to post a response:", err);
  });
};
