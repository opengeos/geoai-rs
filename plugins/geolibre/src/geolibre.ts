import { GeoAiControl, type GeoAiControlOptions } from "./GeoAiControl.js";
import type { ControlPosition, GeoLibreAppAPI, GeoLibrePlugin } from "./host-api.js";

export { GeoAiControl };
export type { GeoAiControlOptions };
export type { ControlPosition, GeoLibreAppAPI, GeoLibrePlugin };

let activeControl: GeoAiControl | null = null;
let currentPosition: ControlPosition = "top-right";

export const plugin: GeoLibrePlugin<GeoAiControl> = {
  id: "geoai-geolibre",
  name: "GeoAI Segment Anything",
  version: "0.3.1",
  activate(app: GeoLibreAppAPI) {
    if (activeControl) {
      return activeControl;
    }
    activeControl = new GeoAiControl();
    app.addMapControl(activeControl, currentPosition);
    return activeControl;
  },
  deactivate(app: GeoLibreAppAPI) {
    if (activeControl) {
      app.removeMapControl(activeControl);
      activeControl = null;
    }
  },
  getMapControlPosition() {
    return currentPosition;
  },
  setMapControlPosition(app: GeoLibreAppAPI, nextPosition: ControlPosition) {
    currentPosition = nextPosition;
    if (activeControl) {
      activeControl.prepareReposition();
      app.removeMapControl(activeControl);
      app.addMapControl(activeControl, currentPosition);
    }
  },
  getProjectState() {
    return activeControl ? activeControl.getState() : {};
  },
  applyProjectState(_app: GeoLibreAppAPI, state: Record<string, unknown>) {
    activeControl?.applyState(state);
  },
};

export default plugin;
