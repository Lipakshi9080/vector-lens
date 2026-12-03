declare module "plotly.js-gl2d-dist-min" {
  import type * as Plotly from "plotly.js";
  const PlotlyGL2D: typeof Plotly;
  export default PlotlyGL2D;
}

declare module "react-plotly.js/factory" {
  import type { ComponentType } from "react";
  import type { PlotParams } from "react-plotly.js";
  export default function createPlotlyComponent(plotly: unknown): ComponentType<PlotParams>;
}
