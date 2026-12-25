/** GDAL-order 6-element affine geotransform: [originX, pixelWidth, rotX, originY, rotY, pixelHeight]. */
export type GeoTransform = [number, number, number, number, number, number];

/** Prompt input passed to `segment` and `segmentCogBytes`. */
export interface GeoAiPrompts {
  /** Foreground point prompts as [x, y] pairs. */
  points?: Array<[number, number]>;
  /** Background (exclusion) point prompts as [x, y] pairs. */
  bg_points?: Array<[number, number]>;
  /** Bounding box prompts as [x0, y0, x1, y1] arrays. */
  boxes?: Array<[number, number, number, number]>;
  /** Prompt coordinate space ("map" default, or "pixel"). */
  prompt_space?: "map" | "pixel";
  /** Optional CRS of map-space prompts (e.g. "EPSG:4326"). */
  prompt_crs?: string;
  /** Optional destination CRS for output GeoJSON (e.g. "EPSG:4326"). */
  dst_crs?: string;
  /** Optional 1-based [R, G, B] band indices when decoding GeoTIFF bytes. */
  bands?: [number, number, number];
  /** Return only the highest-scoring mask (default true). */
  best_only?: boolean;
  /** Mask logit binarization threshold (default 0.0). */
  mask_threshold?: number;
}

/** Configuration for tiled / single-tile automatic mask generation. */
export interface AutoMaskOptions {
  points_per_side?: number;
  pred_iou_thresh?: number;
  stability_score_thresh?: number;
  box_nms_thresh?: number;
  min_mask_region_area?: number;
  dst_crs?: string;
}

/** Raster metadata returned when loading GeoTIFF bytes into a session. */
export interface CogMetadata {
  width: number;
  height: number;
  bands: number;
  crs_label: string;
  crs_authority: string | null;
  geotransform: GeoTransform;
  bounds: [number, number, number, number];
}

export interface GeoJsonPolygon {
  type: "Polygon" | "MultiPolygon";
  coordinates: unknown;
}

export interface GeoAiFeature {
  type: "Feature";
  geometry: GeoJsonPolygon;
  properties: {
    mask_id: number;
    score: number;
    stability_score: number | null;
    area_px: number;
    area_map: number;
  };
}

export interface GeoAiFeatureCollection {
  type: "FeatureCollection";
  features: GeoAiFeature[];
}

/** Progress event emitted while streaming model weights in `GeoAiWorkerClient.initFromUrl`. */
export interface InitFromUrlProgress {
  /** Number of bytes received so far. */
  loaded: number;
  /** Total expected byte length from `Content-Length`, or `null` when unknown. */
  total: number | null;
}

/** Optional download, cancellation, and caching controls for `GeoAiWorkerClient.initFromUrl`. */
export interface InitFromUrlOptions {
  /** Optional `AbortSignal` to cancel the weight download before worker initialization. */
  signal?: AbortSignal;
  /** Optional streaming download progress callback. */
  onProgress?: (progress: InitFromUrlProgress) => void;
  /**
   * Optional Web Cache API cache name (for example `"geoai-weights-v1"`).
   *
   * Requires `expectedSha256`: weights are only read from or written to the Cache API when an
   * expected SHA-256 digest is supplied and verified, preventing stale or unverified mutable URLs
   * from persisting indefinitely.
   */
  cacheName?: string;
}

/** Minimal interface matching the wasm-bindgen generated module. */
export interface GeoAiWasmSessionLike {
  setTile(
    rgbBytes: Uint8Array,
    width: number,
    height: number,
    geotransform: Float64Array,
    crs?: string | null,
  ): void;
  setCogBytes(tifBytes: Uint8Array, bands?: Uint32Array | null): string;
  segment(promptsJson: string): string;
  segmentCogBytes(tifBytes: Uint8Array, promptsJson: string): string;
  autoMask(configJson: string): string;
  hasTile(): boolean;
  clearTile(): void;
  free(): void;
}

/** Options for `GeoAiSegFormerSession.segmentTile` and `segmentCogBytes`. */
export interface SegFormerOptions {
  /** Optional 1-based [R, G, B] band indices when decoding GeoTIFF bytes. */
  bands?: [number, number, number];
  /** Optional background class ID excluded from polygonized GeoJSON output. */
  background_class?: number;
  /** Optional destination CRS for output GeoJSON (e.g. "EPSG:4326"). */
  dst_crs?: string;
  /** Whether to polygonize semantic class regions into GeoJSON (default true). */
  polygonize?: boolean;
  /** Whether to include the flat row-major per-pixel class ID array (default false). */
  include_classes?: boolean;
}

/** RGBA preview image returned by `previewCogBytes`. */
export interface CogPreviewResult {
  width: number;
  height: number;
  rgba_base64: string;
  info: CogMetadata;
}

/** Semantic segmentation GeoJSON feature returned by `GeoAiSegFormerSession`. */
export interface SemanticFeature {
  type: "Feature";
  geometry: GeoJsonPolygon;
  properties: {
    class_id: number;
    label: string;
    area_px: number;
    area_map: number;
  };
}

export interface SemanticFeatureCollection {
  type: "FeatureCollection";
  features: SemanticFeature[];
}

/** Result returned by `GeoAiSegFormerSession.segmentTile` and `segmentCogBytes`. */
export interface SegFormerResult {
  width: number;
  height: number;
  num_classes: number;
  class_names: string[];
  class_histogram: Record<string, number>;
  info?: CogMetadata;
  classes?: number[];
  geojson?: SemanticFeatureCollection;
}

/** Result returned by `GeoAiDinoV2Session.embedTile`. */
export interface DinoV2EmbedResult {
  vector: number[];
  patch_grid: { rows: number; cols: number; dim: number } | null;
}

/** Options for `GeoAiDinoV2Session.changeDetectTiles`. */
export interface ChangeDetectOptions {
  /**
   * Cosine-distance threshold (`0.0..=1.0`, default `0.35`) for polygonizing changed areas,
   * or `null` to skip polygonization and return only summary statistics / `change_map`.
   */
  threshold?: number | null;
  /** Optional destination CRS for output GeoJSON (e.g. "EPSG:4326"). */
  dst_crs?: string;
  /** Whether to include the flat row-major `f32` change map in the response (default false). */
  include_change_map?: boolean;
}

/** Result returned by `GeoAiDinoV2Session.changeDetectTiles`. */
export interface ChangeDetectResult {
  width: number;
  height: number;
  mean_change: number;
  max_change: number;
  threshold: number | null;
  geojson?: GeoAiFeatureCollection;
  change_map?: number[];
}

/** Minimal interface matching the wasm-bindgen generated SegFormer session. */
export interface GeoAiWasmSegFormerSessionLike {
  segmentTile(
    rgbBytes: Uint8Array,
    width: number,
    height: number,
    geotransform: Float64Array,
    crs?: string | null,
    optionsJson?: string | null,
  ): string;
  segmentCogBytes(tifBytes: Uint8Array, optionsJson?: string | null): string;
  free(): void;
}

/** Minimal interface matching the wasm-bindgen generated DINOv2 session. */
export interface GeoAiWasmDinoV2SessionLike {
  embedTile(
    rgbBytes: Uint8Array,
    width: number,
    height: number,
    geotransform: Float64Array,
  ): string;
  changeDetectTiles(
    beforeRgb: Uint8Array,
    afterRgb: Uint8Array,
    width: number,
    height: number,
    geotransform: Float64Array,
    crs?: string | null,
    optionsJson?: string | null,
  ): string;
  free(): void;
}

export interface GeoAiWasmModuleLike {
  default?: (moduleOrPath?: string | URL | BufferSource) => Promise<unknown>;
  init_panic_hook?: () => void;
  version(): string;
  previewCogBytes?: (
    tifBytes: Uint8Array,
    maxSize: number,
    bands?: Uint32Array | null,
  ) => string;
  GeoAiSession: {
    fromWeights(safetensorsBytes: Uint8Array): GeoAiWasmSessionLike;
    fromModelWeights(modelSlug: string, safetensorsBytes: Uint8Array): GeoAiWasmSessionLike;
  };
  GeoAiSegFormerSession?: {
    fromWeightsAndConfig(
      safetensorsBytes: Uint8Array,
      configJson: string,
    ): GeoAiWasmSegFormerSessionLike;
    fromPresetWeights(
      presetSlug: string,
      numClasses: number,
      safetensorsBytes: Uint8Array,
      classNamesJson?: string | null,
    ): GeoAiWasmSegFormerSessionLike;
  };
  GeoAiDinoV2Session?: {
    fromModelWeights(
      modelSlug: string,
      safetensorsBytes: Uint8Array,
    ): GeoAiWasmDinoV2SessionLike;
  };
}

/** Message protocol between GeoAiWorkerClient and the Web Worker. */
export type WorkerRequest =
  | {
      id: number;
      type: "init";
      wasmModuleUrl: string;
      wasmBinaryUrl?: string;
      modelSlug?: string;
      weights: Uint8Array;
    }
  | {
      id: number;
      type: "setTile";
      rgbBytes: Uint8Array;
      width: number;
      height: number;
      geotransform: GeoTransform;
      crs?: string;
    }
  | {
      id: number;
      type: "setCogBytes";
      tifBytes: Uint8Array;
      bands?: [number, number, number];
    }
  | {
      id: number;
      type: "segment";
      prompts: GeoAiPrompts;
    }
  | {
      id: number;
      type: "segmentCogBytes";
      tifBytes: Uint8Array;
      prompts: GeoAiPrompts;
    }
  | {
      id: number;
      type: "autoMask";
      options?: AutoMaskOptions;
    }
  | {
      id: number;
      type: "clearTile";
    }
  | {
      id: number;
      type: "previewCogBytes";
      wasmModuleUrl: string;
      wasmBinaryUrl?: string;
      tifBytes: Uint8Array;
      maxSize: number;
      bands?: [number, number, number];
    }
  | {
      id: number;
      type: "initSegFormer";
      wasmModuleUrl: string;
      wasmBinaryUrl?: string;
      weights: Uint8Array;
      configJson?: string;
      presetSlug?: string;
      numClasses?: number;
      classNames?: string[];
    }
  | {
      id: number;
      type: "segFormerSegmentTile";
      rgbBytes: Uint8Array;
      width: number;
      height: number;
      geotransform: GeoTransform;
      crs?: string;
      options?: SegFormerOptions;
    }
  | {
      id: number;
      type: "segFormerSegmentCogBytes";
      tifBytes: Uint8Array;
      options?: SegFormerOptions;
    }
  | {
      id: number;
      type: "disposeSegFormer";
    }
  | {
      id: number;
      type: "initDinoV2";
      wasmModuleUrl: string;
      wasmBinaryUrl?: string;
      modelSlug?: string;
      weights: Uint8Array;
    }
  | {
      id: number;
      type: "dinoV2EmbedTile";
      rgbBytes: Uint8Array;
      width: number;
      height: number;
      geotransform: GeoTransform;
    }
  | {
      id: number;
      type: "dinoV2ChangeDetectTiles";
      beforeRgb: Uint8Array;
      afterRgb: Uint8Array;
      width: number;
      height: number;
      geotransform: GeoTransform;
      crs?: string;
      options?: ChangeDetectOptions;
    }
  | {
      id: number;
      type: "disposeDinoV2";
    }
  | {
      id: number;
      type: "dispose";
    };

export type WorkerResponse =
  | { id: number; ok: true; result: unknown }
  | {
      id: number;
      ok: false;
      error: string;
      /** Set when the WASM instance aborted, so the worker must be replaced before further use. */
      fatal?: boolean;
    };
