declare module 'react-plotly.js/factory' {
  const createPlotlyComponent: (plotly: any) => any;
  export default createPlotlyComponent;
}

declare module 'plotly.js-dist' {
  const Plotly: any;
  export default Plotly;
}
