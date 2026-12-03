import Plotly from "plotly.js-gl2d-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

// Built with the factory pattern (rather than importing the default
// react-plotly.js export) so we pull in the slim gl2d bundle instead of
// full plotly.js, and so EmbeddingPlot can reach the same Plotly instance
// directly for relayout (zoom) and downloadImage calls.
const Plot = createPlotlyComponent(Plotly);

export { Plotly };
export default Plot;
