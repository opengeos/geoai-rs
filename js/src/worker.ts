/// <reference lib="webworker" />

import type {
  GeoAiWasmModuleLike,
  GeoAiWasmSessionLike,
  WorkerRequest,
  WorkerResponse,
} from "./types.js";

let session: GeoAiWasmSessionLike | null = null;

function requireSession(): GeoAiWasmSessionLike {
  if (!session) {
    throw new Error("GeoAiSession is not initialized; send an 'init' message first.");
  }
  return session;
}

async function handleRequest(req: WorkerRequest): Promise<unknown> {
  switch (req.type) {
    case "init": {
      const mod = (await import(
        /* @vite-ignore */ req.wasmModuleUrl
      )) as GeoAiWasmModuleLike;
      if (typeof mod.default === "function") {
        await mod.default(req.wasmBinaryUrl);
      }
      if (typeof mod.init_panic_hook === "function") {
        mod.init_panic_hook();
      }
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
    case "dispose": {
      if (session) {
        session.free();
        session = null;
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
    try {
      const result = await handleRequest(req);
      const resp: WorkerResponse = { id: req.id, ok: true, result };
      workerScope.postMessage(resp);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const resp: WorkerResponse = { id: req.id, ok: false, error: message };
      workerScope.postMessage(resp);
    }
  }).catch((err) => {
    // Keep the request queue alive even if posting a response throws.
    console.error("GeoAI worker failed to post a response:", err);
  });
};
