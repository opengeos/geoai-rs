import type {
  AutoMaskOptions,
  CogMetadata,
  GeoAiFeatureCollection,
  GeoAiPrompts,
  GeoTransform,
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

  /** Fetches safetensors weights from `weightsUrl`, optionally verifies SHA-256, and initializes the worker session. */
  async initFromUrl(
    weightsUrl: string,
    modelSlug = "mobile-sam",
    expectedSha256?: string,
  ): Promise<{ version: string; modelSlug: string }> {
    if (this.disposed || this.disposing) {
      throw new Error("GeoAiWorkerClient has been disposed.");
    }
    if (expectedSha256 && !globalThis.crypto?.subtle) {
      throw new Error(
        "Cannot verify weights SHA-256: crypto.subtle is unavailable (secure context required).",
      );
    }
    if (this.workerError) {
      this.worker = this.spawnWorker();
      this.workerError = null;
    }
    const resp = await fetch(weightsUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch weights from ${weightsUrl}: HTTP ${resp.status}`);
    }
    if (this.workerError) {
      throw this.workerError;
    }
    const bytes = new Uint8Array(await resp.arrayBuffer());
    if (expectedSha256) {
      const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
      const actualHex = Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
      if (actualHex !== expectedSha256.toLowerCase()) {
        throw new Error(
          `Weight SHA-256 mismatch for ${modelSlug}: expected ${expectedSha256}, got ${actualHex}`,
        );
      }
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
