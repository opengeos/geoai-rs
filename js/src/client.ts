import type {
  AutoMaskOptions,
  ChangeDetectOptions,
  ChangeDetectResult,
  CogMetadata,
  CogPreviewResult,
  DinoV2EmbedResult,
  GeoAiFeatureCollection,
  GeoAiPrompts,
  GeoTransform,
  InitFromUrlOptions,
  SegFormerOptions,
  SegFormerResult,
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
 * Promise-based client driving `geoai-wasm` MobileSAM / SAM, SegFormer, and DINOv2 sessions inside
 * a dedicated Web Worker so model inference never blocks the MapLibre / browser UI thread.
 *
 * The three sessions are independent but share one worker and one WASM memory, so a crash
 * drops all of them. Byte-array arguments are copied before being
 * transferred to the worker, so the caller's buffers stay usable.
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
      if (worker !== this.worker) return;
      const msg = event.data;
      if (!msg.ok && msg.fatal) {
        this.failWorker(worker, new Error(`GeoAI WASM module aborted: ${msg.error}`));
        return;
      }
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
      this.failWorker(worker, new Error(event.message || "GeoAI Web Worker crashed"));
    };
    worker.onmessageerror = () => {
      if (worker !== this.worker) return;
      this.failWorker(worker, new Error("GeoAI Web Worker failed to deserialize a message"));
    };
    return worker;
  }

  /** Terminates a broken worker and rejects its calls; the next init or preview call respawns it. */
  private failWorker(worker: Worker, err: Error): void {
    this.workerError = err;
    this.rejectAllPending(err);
    worker.terminate();
  }

  /**
   * Whether the Web Worker crashed or its WASM module aborted (typically out of memory). All
   * sessions are lost; the next init or `previewCogBytes` call starts a new worker.
   */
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

  private ensureWorkerReady(): void {
    if (this.workerError) {
      // Recreate the worker after a startup or runtime crash so retries can recover.
      this.worker = this.spawnWorker();
      this.workerError = null;
    }
  }

  /** Rejects a download that outlived its worker, so it cannot replace a session loaded since. */
  private throwIfWorkerLost(startedOn: Worker): void {
    if (this.workerError) {
      throw this.workerError;
    }
    if (this.worker !== startedOn) {
      throw new Error("GeoAI Web Worker was replaced while the weights were loading.");
    }
  }

  private initOwned(
    weights: Uint8Array,
    modelSlug: string,
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      return Promise.reject(new Error("GeoAiWorkerClient has been disposed."));
    }
    this.ensureWorkerReady();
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
    this.ensureWorkerReady();
    const startedOn = this.worker;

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
      this.throwIfWorkerLost(startedOn);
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
    this.throwIfWorkerLost(startedOn);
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

  /**
   * Decodes an in-memory GeoTIFF / COG and returns a downsampled RGBA preview
   * (`{ width, height, rgba_base64, info }`, with `alpha = 0` on NoData pixels).
   *
   * No model session is required. `maxSize` must be in `1..=2048`, and `bands` are 1-based.
   */
  async previewCogBytes(
    tifBytes: Uint8Array,
    maxSize = 1024,
    bands?: [number, number, number],
  ): Promise<CogPreviewResult> {
    if (this.disposed || this.disposing) {
      throw new Error("GeoAiWorkerClient has been disposed.");
    }
    this.ensureWorkerReady();
    const copy = new Uint8Array(tifBytes);
    return this.send(
      {
        type: "previewCogBytes",
        wasmModuleUrl: this.wasmModuleUrl,
        wasmBinaryUrl: this.wasmBinaryUrl,
        tifBytes: copy,
        maxSize,
        bands,
      },
      [copy.buffer],
    );
  }

  /**
   * Initializes a SegFormer session inside the worker from `.safetensors` bytes and HF `config.json`.
   *
   * Any previous SegFormer session is freed before the new weights load, so a failed load leaves
   * no SegFormer session.
   */
  async initSegFormerFromConfig(
    weights: Uint8Array,
    configJson: string,
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      throw new Error("GeoAiWorkerClient has been disposed.");
    }
    this.ensureWorkerReady();
    const copy = new Uint8Array(weights);
    return this.send(
      {
        type: "initSegFormer",
        wasmModuleUrl: this.wasmModuleUrl,
        wasmBinaryUrl: this.wasmBinaryUrl,
        weights: copy,
        configJson,
      },
      [copy.buffer],
    );
  }

  /**
   * Initializes a SegFormer session inside the worker from a preset (`"segformer-b0"`..`"segformer-b5"`).
   *
   * Any previous SegFormer session is freed before the new weights load, so a failed load leaves
   * no SegFormer session.
   */
  async initSegFormerFromPreset(
    presetSlug: string,
    numClasses: number,
    weights: Uint8Array,
    classNames?: string[],
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      throw new Error("GeoAiWorkerClient has been disposed.");
    }
    this.ensureWorkerReady();
    const copy = new Uint8Array(weights);
    return this.send(
      {
        type: "initSegFormer",
        wasmModuleUrl: this.wasmModuleUrl,
        wasmBinaryUrl: this.wasmBinaryUrl,
        weights: copy,
        presetSlug,
        numClasses,
        classNames,
      },
      [copy.buffer],
    );
  }

  /** Runs SegFormer semantic segmentation on an 8-bit interleaved RGB tile inside the worker. */
  async segmentSemanticTile(
    rgbBytes: Uint8Array,
    width: number,
    height: number,
    geotransform: GeoTransform,
    crs?: string,
    options?: SegFormerOptions,
  ): Promise<SegFormerResult> {
    const copy = new Uint8Array(rgbBytes);
    return this.send(
      {
        type: "segFormerSegmentTile",
        rgbBytes: copy,
        width,
        height,
        geotransform,
        crs,
        options,
      },
      [copy.buffer],
    );
  }

  /**
   * Decodes in-memory GeoTIFF / COG bytes and runs SegFormer semantic segmentation inside the worker.
   *
   * Rasters decode at up to 2048 px per side. Many-class models can exhaust 32-bit WASM memory at
   * that size; crop the raster or use `segmentSemanticTile` with smaller tiles.
   */
  async segmentSemanticCogBytes(
    tifBytes: Uint8Array,
    options?: SegFormerOptions,
  ): Promise<SegFormerResult> {
    const copy = new Uint8Array(tifBytes);
    return this.send({ type: "segFormerSegmentCogBytes", tifBytes: copy, options }, [copy.buffer]);
  }

  /** Frees the SegFormer session inside the worker without terminating the worker. */
  async disposeSegFormer(): Promise<void> {
    await this.send({ type: "disposeSegFormer" });
  }

  /**
   * Initializes a DINOv2 session (`"dinov2-small"`, `"dinov2-base"`, `"dinov2-large"`) inside the worker.
   *
   * Any previous DINOv2 session is freed before the new weights load, so a failed load leaves
   * no DINOv2 session.
   */
  async initDinoV2(
    weights: Uint8Array,
    modelSlug = "dinov2-small",
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      throw new Error("GeoAiWorkerClient has been disposed.");
    }
    this.ensureWorkerReady();
    const copy = new Uint8Array(weights);
    return this.send(
      {
        type: "initDinoV2",
        wasmModuleUrl: this.wasmModuleUrl,
        wasmBinaryUrl: this.wasmBinaryUrl,
        modelSlug,
        weights: copy,
      },
      [copy.buffer],
    );
  }

  /** Computes global and dense patch embeddings for an 8-bit interleaved RGB tile inside the worker. */
  async embedTile(
    rgbBytes: Uint8Array,
    width: number,
    height: number,
    geotransform: GeoTransform,
  ): Promise<DinoV2EmbedResult> {
    const copy = new Uint8Array(rgbBytes);
    return this.send(
      {
        type: "dinoV2EmbedTile",
        rgbBytes: copy,
        width,
        height,
        geotransform,
      },
      [copy.buffer],
    );
  }

  /** Runs dense DINOv2 patch-embedding change detection between two co-registered RGB tiles. */
  async changeDetectTiles(
    beforeRgb: Uint8Array,
    afterRgb: Uint8Array,
    width: number,
    height: number,
    geotransform: GeoTransform,
    crs?: string,
    options?: ChangeDetectOptions,
  ): Promise<ChangeDetectResult> {
    const beforeCopy = new Uint8Array(beforeRgb);
    const afterCopy = new Uint8Array(afterRgb);
    return this.send(
      {
        type: "dinoV2ChangeDetectTiles",
        beforeRgb: beforeCopy,
        afterRgb: afterCopy,
        width,
        height,
        geotransform,
        crs,
        options,
      },
      [beforeCopy.buffer, afterCopy.buffer],
    );
  }

  /** Frees the DINOv2 session inside the worker without terminating the worker. */
  async disposeDinoV2(): Promise<void> {
    await this.send({ type: "disposeDinoV2" });
  }

  /** Frees all WASM sessions and terminates the Web Worker. */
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
