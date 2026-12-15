import {
  GeoAiWorkerClient,
  type GeoAiFeatureCollection,
  type GeoAiPrompts,
  type GeoTransform,
} from "geoai-wasm";
import type {
  MapLibreControlLike,
  MapLibreMapLike,
  MapLibreMouseEvent,
} from "./host-api.js";

export type ExecutionMode = "wasm" | "backend";

const DEFAULT_MOBILESAM_WEIGHTS_URL =
  "https://huggingface.co/lmz/candle-sam/resolve/8b4cb7c743f3b3cb8afd212a86ae15b1bbfdac97/mobile_sam-tiny-vitt.safetensors";
const DEFAULT_MOBILESAM_WEIGHTS_SHA256 =
  "5ad43a841b57cc798e2837e251c15aa9f602868a1780d195459383d117784cf7";

export interface GeoAiControlOptions {
  /** Initial execution mode ("wasm" runs MobileSAM in a browser Web Worker; "backend" calls backendUrl). */
  mode?: ExecutionMode;
  /** URL to the compiled `geoai_wasm.js` module (used in "wasm" mode). */
  wasmModuleUrl?: string;
  /** Optional explicit URL to `geoai_wasm_bg.wasm`. */
  wasmBinaryUrl?: string;
  /** Default MobileSAM safetensors weights URL for browser loading. */
  weightsUrl?: string;
  /** Optional expected SHA-256 hex digest for `weightsUrl` (defaults to the pinned MobileSAM hash when using the default URL). */
  weightsSha256?: string;
  /** Optional local or remote geoai HTTP endpoint (used in "backend" mode). */
  backendUrl?: string;
  /** Whether the control panel starts expanded. */
  collapsed?: boolean;
}

const SOURCE_ID = "geoai-rs-masks-source";
const FILL_LAYER_ID = "geoai-rs-masks-fill";
const LINE_LAYER_ID = "geoai-rs-masks-line";

/**
 * MapLibre GL JS control for interactive Segment Anything inference in GeoLibre.
 *
 * - In-browser mode (default): captures the visible map canvas as an RGB tile with its
 *   current EPSG:4326 bounds, runs MobileSAM inside a `geoai-wasm` Web Worker, renders
 *   live polygon overlays, and exports GeoJSON.
 * - Backend mode (optional): posts map-space prompts to a local or remote `geoai` HTTP
 *   endpoint for heavier models (SAM ViT-B/L/H) or large remote COGs.
 */
export class GeoAiControl implements MapLibreControlLike {
  private map: MapLibreMapLike | null = null;
  private container: HTMLElement | null = null;
  private panel: HTMLElement | null = null;
  private statusEl: HTMLElement | null = null;

  private mode: ExecutionMode;
  private wasmModuleUrl: string;
  private wasmBinaryUrl?: string;
  private weightsUrl: string;
  private weightsSha256?: string;
  private backendUrl: string;
  private collapsed: boolean;
  private promptActive = false;
  private modelLoaded = false;
  private initInFlight: Promise<boolean> | null = null;
  private encodeInFlight = false;

  private client: GeoAiWorkerClient | null = null;
  private points: Array<[number, number]> = [];
  private bgPoints: Array<[number, number]> = [];
  private lastResult: GeoAiFeatureCollection = { type: "FeatureCollection", features: [] };
  private segmentSeq = 0;
  private preserveSessionOnRemove = false;

  private readonly onMapClickBound = (e: MapLibreMouseEvent) => {
    void this.handleMapClick(e);
  };

  constructor(options: GeoAiControlOptions = {}) {
    this.mode = options.mode === "backend" ? "backend" : "wasm";
    // Relative to js/dist/worker.js so the default resolves to js/pkg/geoai_wasm.js.
    this.wasmModuleUrl = options.wasmModuleUrl ?? "../pkg/geoai_wasm.js";
    this.wasmBinaryUrl = options.wasmBinaryUrl;
    this.weightsUrl = options.weightsUrl ?? DEFAULT_MOBILESAM_WEIGHTS_URL;
    this.weightsSha256 =
      options.weightsSha256 ??
      (options.weightsUrl ? undefined : DEFAULT_MOBILESAM_WEIGHTS_SHA256);
    this.backendUrl = options.backendUrl ?? "";
    this.collapsed = options.collapsed ?? true;
  }

  onAdd(map: MapLibreMapLike): HTMLElement {
    this.map = map;

    const container = document.createElement("div");
    container.className = "maplibregl-ctrl maplibregl-ctrl-group geoai-ctrl";
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "geoai-ctrl-toggle";
    toggle.title = "GeoAI Segment Anything";
    toggle.textContent = "AI";
    toggle.addEventListener("click", () => this.togglePanel());
    container.appendChild(toggle);
    this.container = container;

    const panel = document.createElement("div");
    panel.className = `geoai-panel${this.collapsed ? " is-hidden" : ""}`;
    panel.innerHTML = `
      <div class="geoai-panel-header">
        <strong>GeoAI Segment Anything</strong>
        <select class="geoai-mode">
          <option value="wasm"${this.mode === "wasm" ? " selected" : ""}>In-Browser (MobileSAM WASM)</option>
          <option value="backend"${this.mode === "backend" ? " selected" : ""}>Local / Remote Backend</option>
        </select>
      </div>
      <div class="geoai-actions">
        <button type="button" class="geoai-btn-init">Load Model</button>
        <button type="button" class="geoai-btn-encode">Encode View</button>
        <button type="button" class="geoai-btn-prompt">Click Prompt: ${this.promptActive ? "On" : "Off"}</button>
        <button type="button" class="geoai-btn-clear">Clear</button>
        <button type="button" class="geoai-btn-export">Export GeoJSON</button>
      </div>
      <div class="geoai-status"></div>
    `;

    const modeSelect = panel.querySelector<HTMLSelectElement>(".geoai-mode");
    modeSelect?.addEventListener("change", () => {
      this.mode = modeSelect.value === "backend" ? "backend" : "wasm";
      this.segmentSeq += 1;
      this.setStatus(`Switched to ${this.mode} mode.`);
    });

    panel.querySelector(".geoai-btn-init")?.addEventListener("click", () => {
      void this.initWasm();
    });
    panel.querySelector(".geoai-btn-encode")?.addEventListener("click", () => {
      void this.encodeCurrentView();
    });
    const promptBtn = panel.querySelector<HTMLButtonElement>(".geoai-btn-prompt");
    promptBtn?.addEventListener("click", () => {
      this.promptActive = !this.promptActive;
      promptBtn.textContent = `Click Prompt: ${this.promptActive ? "On" : "Off"}`;
      if (this.promptActive) {
        this.map?.on("click", this.onMapClickBound);
      } else {
        this.map?.off("click", this.onMapClickBound);
      }
    });
    panel.querySelector(".geoai-btn-clear")?.addEventListener("click", () => {
      this.clearPrompts();
    });
    panel.querySelector(".geoai-btn-export")?.addEventListener("click", () => {
      this.downloadGeoJson();
    });

    this.statusEl = panel.querySelector<HTMLElement>(".geoai-status");
    this.setStatus(`Ready (${this.mode} mode). Shift+click adds a background point.`);
    map.getContainer().appendChild(panel);
    this.panel = panel;
    if (this.promptActive) {
      map.on("click", this.onMapClickBound);
    }
    if (this.lastResult.features.length > 0) {
      this.renderGeoJson(this.lastResult);
    }
    return container;
  }

  /** Preserves the active worker session and prompt state across a control reposition. */
  prepareReposition(): void {
    this.preserveSessionOnRemove = true;
  }

  onRemove(): void {
    const keepSession = this.preserveSessionOnRemove;
    this.preserveSessionOnRemove = false;
    this.map?.off("click", this.onMapClickBound);
    this.removeOverlayLayers();
    this.panel?.remove();
    this.container?.remove();
    this.panel = null;
    this.container = null;
    this.statusEl = null;
    this.map = null;
    if (!keepSession) {
      this.promptActive = false;
      this.modelLoaded = false;
      this.initInFlight = null;
      this.segmentSeq += 1;
      void this.client?.dispose();
      this.client = null;
    }
  }

  getState(): Record<string, unknown> {
    return {
      mode: this.mode,
      collapsed: this.collapsed,
    };
  }

  applyState(state: Record<string, unknown>): void {
    if (state.mode === "wasm" || state.mode === "backend") {
      this.mode = state.mode;
      this.segmentSeq += 1;
      const modeSelect = this.panel?.querySelector<HTMLSelectElement>(".geoai-mode");
      if (modeSelect) {
        modeSelect.value = this.mode;
      }
    }
    // Intentionally do not restore backendUrl or weightsUrl from saved project state so
    // untrusted project files cannot redirect prompt coordinates or model downloads to
    // a third-party host.
    if (typeof state.collapsed === "boolean") {
      this.collapsed = state.collapsed;
      this.panel?.classList.toggle("is-hidden", this.collapsed);
    }
  }

  private togglePanel(): void {
    this.collapsed = !this.collapsed;
    this.panel?.classList.toggle("is-hidden", this.collapsed);
  }

  private setStatus(msg: string): void {
    if (this.statusEl) {
      this.statusEl.textContent = msg;
    }
  }

  /** Initializes the MobileSAM Web Worker session in browser mode. */
  async initWasm(): Promise<boolean> {
    if (this.mode !== "wasm") {
      this.setStatus(`Backend mode active (${this.backendUrl}).`);
      return false;
    }
    if (this.modelLoaded && this.client && !this.client.failed) {
      return true;
    }
    if (this.initInFlight) {
      return this.initInFlight;
    }
    this.modelLoaded = false;
    let run: Promise<boolean> | null = null;
    run = (async () => {
      let client: GeoAiWorkerClient | null = null;
      try {
        this.setStatus("Loading MobileSAM weights into Web Worker...");
        if (!this.client) {
          this.client = new GeoAiWorkerClient({
            wasmModuleUrl: this.wasmModuleUrl,
            wasmBinaryUrl: this.wasmBinaryUrl,
          });
        }
        client = this.client;
        const info = await client.initFromUrl(
          this.weightsUrl,
          "mobile-sam",
          this.weightsSha256,
        );
        if (this.client !== client) {
          return false;
        }
        this.modelLoaded = true;
        this.setStatus(`Loaded ${info.modelSlug} (geoai-wasm ${info.version}).`);
        return true;
      } catch (err) {
        if (this.client === client) {
          this.modelLoaded = false;
          this.setStatus(`Model load failed: ${err instanceof Error ? err.message : String(err)}`);
        }
        return false;
      } finally {
        if (this.initInFlight === run) {
          this.initInFlight = null;
        }
      }
    })();
    this.initInFlight = run;
    return run;
  }

  /** Captures the current MapLibre canvas into an RGB tile and computes its MobileSAM embedding.
   *
   * Note: requires a north-up, unpitched Web Mercator view (`bearing == 0`, `pitch == 0`).
   * Triggers a fresh repaint when `triggerRepaint`/`once` are available so WebGL buffers
   * can be captured reliably even when `preserveDrawingBuffer` is false.
   */
  async encodeCurrentView(): Promise<void> {
    if (!this.map || this.encodeInFlight) return;
    if (this.mode !== "wasm") {
      this.setStatus("Backend mode encodes tiles on demand.");
      return;
    }
    const bearing = this.map.getBearing?.() ?? 0;
    const pitch = this.map.getPitch?.() ?? 0;
    if (Math.abs(bearing) > 1e-3 || Math.abs(pitch) > 1e-3) {
      this.setStatus("Reset map bearing and pitch to 0 before encoding the view.");
      return;
    }
    this.encodeInFlight = true;
    try {
      if (!this.modelLoaded || !this.client || this.client.failed) {
        const ok = await this.initWasm();
        if (!ok) return;
      }
      if (!this.map || !this.client || !this.modelLoaded) return;

      const map = this.map;
      const client = this.client;
      const captureRgb = (): { rgb: Uint8Array; width: number; height: number } => {
        const canvas = map.getCanvas();
        const width = canvas.width;
        const height = canvas.height;
        if (width <= 0 || height <= 0) {
          throw new Error("Map canvas has zero size.");
        }
        const offscreen = document.createElement("canvas");
        offscreen.width = width;
        offscreen.height = height;
        const ctx = offscreen.getContext("2d");
        if (!ctx) throw new Error("Unable to acquire 2D canvas context");
        ctx.drawImage(canvas, 0, 0);
        const rgba = ctx.getImageData(0, 0, width, height).data;
        const rgb = new Uint8Array(width * height * 3);
        for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
          rgb[j] = rgba[i];
          rgb[j + 1] = rgba[i + 1];
          rgb[j + 2] = rgba[i + 2];
        }
        return { rgb, width, height };
      };

      const { rgb, width, height } =
        typeof map.once === "function" && typeof map.triggerRepaint === "function"
          ? await new Promise<{ rgb: Uint8Array; width: number; height: number }>(
              (resolve, reject) => {
                map.once!("render", () => {
                  try {
                    resolve(captureRgb());
                  } catch (err) {
                    reject(err);
                  }
                });
                map.triggerRepaint!();
              },
            )
          : captureRgb();

      if (this.map !== map || this.client !== client || !this.modelLoaded) return;

      // Project viewport corners to Web Mercator (EPSG:3857) so rows are linear in map y.
      const bounds = map.getBounds();
      const lonToMercX = (lon: number): number => (lon * 20037508.342789244) / 180;
      const latToMercY = (lat: number): number => {
        const clamped = Math.max(-85.05112878, Math.min(85.05112878, lat));
        const rad = (clamped * Math.PI) / 180;
        return Math.log(Math.tan(Math.PI / 4 + rad / 2)) * 6378137.0;
      };
      const minX = lonToMercX(bounds.getWest());
      const maxX = lonToMercX(bounds.getEast());
      const minY = latToMercY(bounds.getSouth());
      const maxY = latToMercY(bounds.getNorth());
      if (!(maxX > minX) || !(maxY > minY)) {
        throw new Error("Viewport bounds must be non-degenerate and cannot span the antimeridian.");
      }
      const gt: GeoTransform = [
        minX,
        (maxX - minX) / width,
        0,
        maxY,
        0,
        -(maxY - minY) / height,
      ];

      this.segmentSeq += 1;
      this.points = [];
      this.bgPoints = [];
      this.setStatus(`Encoding ${width}x${height} view in Web Worker...`);
      await client.setTile(rgb, width, height, gt, "EPSG:3857");
      if (this.client !== client) return;
      this.setStatus("View encoded. Click on the map to segment objects.");
    } catch (err) {
      this.setStatus(`Encode failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      this.encodeInFlight = false;
    }
  }

  private async handleMapClick(event: MapLibreMouseEvent): Promise<void> {
    const coord: [number, number] = [event.lngLat.lng, event.lngLat.lat];
    const isBg = Boolean(event.originalEvent.shiftKey);
    const targetList = isBg ? this.bgPoints : this.points;
    targetList.push(coord);

    const prompts: GeoAiPrompts = {
      points: [...this.points],
      bg_points: [...this.bgPoints],
      prompt_space: "map",
      prompt_crs: "EPSG:4326",
      dst_crs: "EPSG:4326",
      best_only: true,
    };

    const seq = ++this.segmentSeq;
    try {
      this.setStatus("Decoding mask...");
      const fc =
        this.mode === "wasm"
          ? await this.runWasmSegment(prompts)
          : await this.runBackendSegment(prompts);
      if (seq !== this.segmentSeq) {
        return;
      }
      this.lastResult = fc;
      this.renderGeoJson(fc);
      this.setStatus(`Segmented ${fc.features.length} feature(s).`);
    } catch (err) {
      const idx = targetList.lastIndexOf(coord);
      if (idx !== -1) {
        targetList.splice(idx, 1);
      }
      if (seq !== this.segmentSeq) {
        return;
      }
      this.setStatus(`Segmentation failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private async runWasmSegment(prompts: GeoAiPrompts): Promise<GeoAiFeatureCollection> {
    if (!this.client || !this.modelLoaded || this.client.failed) {
      throw new Error("Load the model and encode the view first.");
    }
    return this.client.segment(prompts);
  }

  private async runBackendSegment(prompts: GeoAiPrompts): Promise<GeoAiFeatureCollection> {
    if (!this.backendUrl) {
      throw new Error("Configure backendUrl in GeoAiControlOptions before using backend mode.");
    }
    const resp = await fetch(this.backendUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(prompts),
    });
    if (!resp.ok) {
      throw new Error(`Backend HTTP ${resp.status}`);
    }
    return (await resp.json()) as GeoAiFeatureCollection;
  }

  private renderGeoJson(fc: GeoAiFeatureCollection): void {
    if (!this.map) return;
    const existing = this.map.getSource(SOURCE_ID);
    if (existing) {
      existing.setData(fc);
      return;
    }
    this.map.addSource(SOURCE_ID, { type: "geojson", data: fc });
    this.map.addLayer({
      id: FILL_LAYER_ID,
      type: "fill",
      source: SOURCE_ID,
      paint: { "fill-color": "#0ea5e9", "fill-opacity": 0.35 },
    });
    this.map.addLayer({
      id: LINE_LAYER_ID,
      type: "line",
      source: SOURCE_ID,
      paint: { "line-color": "#38bdf8", "line-width": 2 },
    });
  }

  private removeOverlayLayers(): void {
    if (!this.map) return;
    if (this.map.getLayer(LINE_LAYER_ID)) this.map.removeLayer(LINE_LAYER_ID);
    if (this.map.getLayer(FILL_LAYER_ID)) this.map.removeLayer(FILL_LAYER_ID);
    if (this.map.getSource(SOURCE_ID)) this.map.removeSource(SOURCE_ID);
  }

  private clearPrompts(): void {
    this.segmentSeq += 1;
    this.points = [];
    this.bgPoints = [];
    this.lastResult = { type: "FeatureCollection", features: [] };
    this.renderGeoJson(this.lastResult);
    this.setStatus("Cleared prompts and mask preview.");
  }

  private downloadGeoJson(): void {
    const blob = new Blob([JSON.stringify(this.lastResult, null, 2)], {
      type: "application/geo+json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "geoai_masks.geojson";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}
