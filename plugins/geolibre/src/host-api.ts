/** Minimal MapLibre GL JS map interface needed by GeoAiControl (keeps host libraries external). */
export interface MapLibreLngLat {
  lng: number;
  lat: number;
}

export interface MapLibreBounds {
  getWest(): number;
  getSouth(): number;
  getEast(): number;
  getNorth(): number;
}

export interface MapLibreMouseEvent {
  lngLat: MapLibreLngLat;
  point: { x: number; y: number };
  originalEvent: MouseEvent;
}

export interface MapLibreGeoJsonSource {
  setData(data: unknown): void;
}

export interface MapLibreMapLike {
  getContainer(): HTMLElement;
  getCanvas(): HTMLCanvasElement;
  getBounds(): MapLibreBounds;
  getBearing?(): number;
  getPitch?(): number;
  triggerRepaint?(): void;
  once?(type: string, listener: () => void): void;
  getSource(id: string): MapLibreGeoJsonSource | undefined;
  addSource(id: string, source: Record<string, unknown>): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(layer: Record<string, unknown>): void;
  removeLayer(id: string): void;
  on(type: string, listener: (e: MapLibreMouseEvent) => void): void;
  off(type: string, listener: (e: MapLibreMouseEvent) => void): void;
}

export interface MapLibreControlLike {
  onAdd(map: MapLibreMapLike): HTMLElement;
  onRemove(): void;
}

export type ControlPosition = "top-left" | "top-right" | "bottom-left" | "bottom-right";

/** GeoLibre host plugin API contract (matches opengeos/geolibre-plugin-template). */
export interface GeoLibreAppAPI {
  addMapControl(control: MapLibreControlLike, position?: ControlPosition): void;
  removeMapControl(control: MapLibreControlLike): void;
}

export interface GeoLibrePlugin<TControl extends MapLibreControlLike = MapLibreControlLike> {
  id: string;
  name: string;
  version: string;
  urlParameterNames?: string[];
  activate(app: GeoLibreAppAPI): TControl | void;
  deactivate(app: GeoLibreAppAPI): void;
  getMapControlPosition?(): ControlPosition;
  setMapControlPosition?(app: GeoLibreAppAPI, nextPosition: ControlPosition): void;
  getProjectState?(): Record<string, unknown>;
  applyProjectState?(app: GeoLibreAppAPI, state: Record<string, unknown>): void;
}
