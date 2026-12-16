import type {
  AutoMaskOptions,
  CogMetadata,
  GeoAiFeatureCollection,
  GeoAiPrompts,
  GeoTransform,
  InitFromUrlOptions,
  WorkerRequest,
  WorkerResponse,
} from "./types.js";

export interface GeoAiWorkerClientOptions {
  /** URL to the compiled `geoai-wasm` Web Worker module. */
  workerUrl?: string | URL;
  /** URL to the wasm-bindgen JS entry module (`geoai_wasm.js`). */
  wasmModuleUrl: string;
  /** Optional explicit URL to the `.wasm` binary (`geoai_wasm_bg.wasm`). */
  wasmBinaryUrl?: string;
  /** Optional custom Worker constructor (useful in tests or custom bundlers). */
  createWorker?: () => Worker;
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
type WorkerRequestBody = DistributiveOmit<WorkerRequest, "id">;

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

/**
 * Promise-based client driving a `geoai-wasm` MobileSAM session inside a dedicated Web Worker
 * so image encoding and decoding never block the MapLibre / browser UI thread.
 */
export class GeoAiWorkerClient {
  private worker: Worker;
  private readonly workerFactory: () => Worker;
  private readonly wasmModuleUrl: string;
  private readonly wasmBinaryUrl?: string;
  private nextId = 1;
  private readonly pending = new Map<number, PendingCall>();
  private workerError: Error | null = null;
  private disposing = false;
  private disposed = false;

  constructor(options: GeoAiWorkerClientOptions) {
    this.wasmModuleUrl = options.wasmModuleUrl;
    this.wasmBinaryUrl = options.wasmBinaryUrl;
    this.workerFactory =
      options.createWorker ??
      (() => {
        const url = options.workerUrl ?? new URL("./worker.js", import.meta.url);
        return new Worker(url, { type: "module" });
      });
    this.worker = this.spawnWorker();
  }

  private spawnWorker(): Worker {
    const worker = this.workerFactory();
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const call = this.pending.get(msg.id);
      if (!call) return;
      this.pending.delete(msg.id);
      if (msg.ok) {
        call.resolve(msg.result);
      } else {
        call.reject(new Error(msg.error));
      }
    };

    worker.onerror = (event: ErrorEvent) => {
      if (worker !== this.worker) return;
      event.preventDefault?.();
      const err = new Error(event.message || "GeoAI Web Worker crashed");
      this.workerError = err;
      this.rejectAllPending(err);
      worker.terminate();
    };
    worker.onmessageerror = () => {
      if (worker !== this.worker) return;
      const err = new Error("GeoAI Web Worker failed to deserialize a message");
      this.workerError = err;
      this.rejectAllPending(err);
      worker.terminate();
    };
    return worker;
  }

  /** Whether the underlying Web Worker has crashed and requires re-initialization. */
  get failed(): boolean {
    return this.workerError !== null;
  }

  private rejectAllPending(err: Error): void {
    for (const call of this.pending.values()) {
      call.reject(err);
    }
    this.pending.clear();
  }

  private send<T>(
    req: WorkerRequestBody,
    transfer: Transferable[] = [],
    allowDuringDispose = false,
  ): Promise<T> {
    if (this.disposed || (this.disposing && !allowDuringDispose)) {
      return Promise.reject(new Error("GeoAiWorkerClient has been disposed."));
    }
    if (this.workerError) {
      return Promise.reject(this.workerError);
    }
    const id = this.nextId++;
    const payload = { ...req, id } as WorkerRequest;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      try {
        this.worker.postMessage(payload, transfer);
      } catch (err) {
        this.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private initOwned(
    weights: Uint8Array,
    modelSlug: string,
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      return Promise.reject(new Error("GeoAiWorkerClient has been disposed."));
    }
    if (this.workerError) {
      // Recreate the worker after a startup or runtime crash so retries can recover.
      this.worker = this.spawnWorker();
      this.workerError = null;
    }
    return this.send(
      {
        type: "init",
        wasmModuleUrl: this.wasmModuleUrl,
        wasmBinaryUrl: this.wasmBinaryUrl,
        modelSlug,
        weights,
      },
      [weights.buffer],
    );
  }

  /** Loads MobileSAM (or another SAM variant) safetensors bytes into the worker session. */
  async init(
    weights: Uint8Array,
    modelSlug = "mobile-sam",
  ): Promise<{ version: string; modelSlug: string }> {
    const copy = new Uint8Array(weights);
    return this.initOwned(copy, modelSlug);
  }

  /**
   * Fetches safetensors weights from `weightsUrl`, optionally verifies SHA-256,
   * optionally caches verified weights via the Web Cache API, and initializes the worker session.
   */
  async initFromUrl(
    weightsUrl: string,
    modelSlug = "mobile-sam",
    expectedSha256?: string,
    options?: InitFromUrlOptions,
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      throw new Error("GeoAiWorkerClient has been disposed.");
    }
    throwIfAborted(options?.signal);
    if (expectedSha256 && !globalThis.crypto?.subtle) {
      throw new Error(
        "Cannot verify weights SHA-256: crypto.subtle is unavailable (secure context required).",
      );
    }
    if (this.workerError) {
      this.worker = this.spawnWorker();
      this.workerError = null;
    }

    let cache: Cache | null = null;
    if (options?.cacheName && expectedSha256 && typeof globalThis.caches?.open === "function") {
      try {
        cache = await globalThis.caches.open(options.cacheName);
      } catch {
        cache = null;
      }
    }

    let bytes: Uint8Array | null = null;
    let fromCache = false;
    if (cache && expectedSha256) {
      try {
        const cached = await cache.match(weightsUrl);
        if (cached && cached.ok) {
          const cachedBytes = new Uint8Array(await cached.arrayBuffer());
          throwIfAborted(options?.signal);
          const actualHex = await sha256Hex(cachedBytes);
          if (actualHex === expectedSha256.toLowerCase()) {
            bytes = cachedBytes;
            fromCache = true;
          } else {
            await cache.delete(weightsUrl).catch(() => {});
          }
        }
      } catch (err) {
        if (isAbortError(err)) throw err;
        bytes = null;
      }
    }

    if (bytes) {
      options?.onProgress?.({ loaded: bytes.byteLength, total: bytes.byteLength });
    } else {
      const fetchInit = options?.signal ? { signal: options.signal } : undefined;
      const resp = await fetch(weightsUrl, fetchInit);
      if (!resp.ok) {
        throw new Error(`Failed to fetch weights from ${weightsUrl}: HTTP ${resp.status}`);
      }
      if (this.workerError) {
        throw this.workerError;
      }
      bytes = await readResponseBytes(resp, options);
      throwIfAborted(options?.signal);
      if (expectedSha256) {
        const actualHex = await sha256Hex(bytes);
        if (actualHex !== expectedSha256.toLowerCase()) {
          throw new Error(
            `Weight SHA-256 mismatch for ${modelSlug}: expected ${expectedSha256}, got ${actualHex}`,
          );
        }
      }
      if (cache && expectedSha256 && !fromCache) {
        try {
          await cache.put(
            weightsUrl,
            new Response(bytes as Uint8Array<ArrayBuffer>, {
              status: 200,
              headers: {
                "Content-Type": "application/octet-stream",
                "Content-Length": String(bytes.byteLength),
              },
            }),
          );
        } catch {
          // Ignore Cache API quota/security errors; inference can still proceed.
        }
      }
    }

    throwIfAborted(options?.signal);
    if (this.workerError) {
      throw this.workerError;
    }
    // Transfer the freshly fetched buffer directly to avoid doubling peak memory.
    return this.initOwned(bytes, modelSlug);
  }

  /** Encodes an interleaved RGB tile once inside the worker and caches its embeddings. */
  async setTile(
    rgbBytes: Uint8Array,
    width: number,
    height: number,
    geotransform: GeoTransform,
    crs?: string,
  ): Promise<void> {
    const copy = new Uint8Array(rgbBytes);
    await this.send(
      {
        type: "setTile",
        rgbBytes: copy,
        width,
        height,
        geotransform,
        crs,
      },
      [copy.buffer],
    );
  }

  /** Decodes in-memory GeoTIFF / COG bytes, encodes the tile, and returns raster metadata. */
  async setCogBytes(tifBytes: Uint8Array, bands?: [number, number, number]): Promise<CogMetadata> {
    const copy = new Uint8Array(tifBytes);
    return this.send({ type: "setCogBytes", tifBytes: copy, bands }, [copy.buffer]);
  }

  /** Runs fast prompt decoding against the cached tile embedding and returns GeoJSON. */
  async segment(prompts: GeoAiPrompts): Promise<GeoAiFeatureCollection> {
    return this.send({ type: "segment", prompts });
  }

  /** Decodes GeoTIFF/COG bytes, encodes the tile, and segments prompts in one round-trip. */
  async segmentCogBytes(
    tifBytes: Uint8Array,
    prompts: GeoAiPrompts,
  ): Promise<GeoAiFeatureCollection> {
    const copy = new Uint8Array(tifBytes);
    return this.send({ type: "segmentCogBytes", tifBytes: copy, prompts }, [copy.buffer]);
  }

  /** Runs automatic mask generation on the cached tile and returns GeoJSON. */
  async autoMask(options?: AutoMaskOptions): Promise<GeoAiFeatureCollection> {
    return this.send({ type: "autoMask", options });
  }

  /** Releases the cached tile embedding inside the worker. */
  async clearTile(): Promise<void> {
    await this.send({ type: "clearTile" });
  }

  /** Frees the WASM session and terminates the Web Worker. */
  async dispose(): Promise<void> {
    if (this.disposed || this.disposing) return;
    this.disposing = true;
    try {
      if (!this.workerError) {
        let timer: ReturnType<typeof setTimeout> | undefined;
        await Promise.race([
          this.send({ type: "dispose" }, [], true),
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, 150);
          }),
        ]);
        if (timer !== undefined) clearTimeout(timer);
      }
    } catch {
      // Ignore worker shutdown race errors.
    } finally {
      this.disposed = true;
      this.rejectAllPending(new Error("GeoAiWorkerClient has been disposed."));
      this.worker.terminate();
    }
  }
}

function createAbortError(): Error {
  if (typeof DOMException === "function") {
    return new DOMException("The operation was aborted.", "AbortError");
  }
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw signal.reason instanceof Error ? signal.reason : createAbortError();
  }
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest(
    "SHA-256",
    bytes as Uint8Array<ArrayBuffer>,
  );
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function readResponseBytes(
  resp: Response,
  options?: InitFromUrlOptions,
): Promise<Uint8Array> {
  const onProgress = options?.onProgress;
  if (!onProgress || !resp.body || typeof resp.body.getReader !== "function") {
    const bytes = new Uint8Array(await resp.arrayBuffer());
    onProgress?.({ loaded: bytes.byteLength, total: bytes.byteLength });
    return bytes;
  }

  const rawLen = resp.headers?.get("content-length");
  const parsedLen = rawLen !== null && rawLen !== undefined ? Number(rawLen) : Number.NaN;
  const total = Number.isFinite(parsedLen) && parsedLen > 0 ? parsedLen : null;

  const reader = resp.body.getReader();
  // Preallocate when Content-Length is known (capped at 2 GiB) to avoid holding both the
  // chunk array and the concatenated output buffer in memory at once.
  const MAX_PREALLOC_BYTES = 2 * 1024 * 1024 * 1024;
  let prealloc: Uint8Array | null =
    total !== null && total <= MAX_PREALLOC_BYTES ? new Uint8Array(total) : null;
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  try {
    for (;;) {
      throwIfAborted(options?.signal);
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        if (prealloc) {
          if (loaded + value.byteLength <= prealloc.byteLength) {
            prealloc.set(value, loaded);
          } else {
            // Stream exceeded Content-Length (e.g. decompressed transfer encoding); spill to chunks.
            if (loaded > 0) {
              chunks.push(prealloc.slice(0, loaded));
            }
            prealloc = null;
            chunks.push(value);
          }
        } else {
          chunks.push(value);
        }
        loaded += value.byteLength;
        onProgress({ loaded, total });
      }
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  }

  if (prealloc) {
    return loaded === prealloc.byteLength ? prealloc : prealloc.slice(0, loaded);
  }

  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}
