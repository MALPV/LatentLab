import { useState, useEffect, useRef } from 'react';
import { 
  Play, 
  Terminal as TermIcon, 
  Activity, 
  Layers, 
  Compass, 
  History, 
  RefreshCw, 
  TrendingUp,
  Cpu,
  Brain,
  AlertCircle
} from 'lucide-react';
import createPlotlyComponentModule from 'react-plotly.js/factory';
import Plotly from 'plotly.js-dist';

// Vite/ESM handling: extract the default export if it's nested
const createPlotlyComponent = (createPlotlyComponentModule as any).default || createPlotlyComponentModule;
const Plot = createPlotlyComponent(Plotly);
import { ErrorBoundary } from './ErrorBoundary';

interface CognitiveState {
  confidence: number;
  doubt: number;
  surprise: number;
  curiosity: number;
}

interface Candidate {
  token_str: string;
  probability: number;
}

interface StepToken {
  step: number;
  token_str: string;
  entropy: number;
  cognitive_state: CognitiveState;
  top_candidates: Candidate[];
  projection_2d?: number[];
  projection_3d?: number[];
}

interface HistoricalSession {
  filename: string;
  timestamp: string;
  model: string;
  prompt: string;
  tokens_generated: number;
  full_text: string;
}

const API_BASE = "http://127.0.0.1:8000";

const DEFAULT_COGNITIVE: CognitiveState = { confidence: 0, doubt: 0, surprise: 0, curiosity: 0 };

// Normaliza steps de sesiones antiguas que pueden no tener cognitive_state
const normalizeStep = (s: any): StepToken => ({
  step: s.step ?? 0,
  token_str: s.token_str ?? '',
  entropy: s.entropy ?? 0,
  cognitive_state: s.cognitive_state ?? DEFAULT_COGNITIVE,
  top_candidates: s.top_candidates ?? [],
  projection_2d: s.projection_2d,
  projection_3d: s.projection_3d,
});

export default function App() {
  // Inputs
  const [prompt, setPrompt] = useState("Briefly explain the core difference between a database and a spreadsheet.");
  const [model, setModel] = useState("Qwen/Qwen2.5-0.5B-Instruct");
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(30);

  // App States
  const [isStreaming, setIsStreaming] = useState(false);
  const [tokens, setTokens] = useState<StepToken[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [sessions, setSessions] = useState<HistoricalSession[]>([]);
  const [selectedSession, setSelectedSession] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'3d' | 'metrics'>('3d');

  const tokenEndRef = useRef<HTMLDivElement>(null);

  // Check API health and Load Sessions
  const checkHealthAndLoad = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/models`);
      if (res.ok) {
        setApiOnline(true);
        loadSessions();
      } else {
        setApiOnline(false);
      }
    } catch {
      setApiOnline(false);
    }
  };

  const loadSessions = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/sessions`);
      if (res.ok) {
        const data = await res.json();
        setSessions(data.sessions);
      }
    } catch (e) {
      console.error("Failed to load sessions:", e);
    }
  };

  useEffect(() => {
    checkHealthAndLoad();
    const interval = setInterval(checkHealthAndLoad, 10000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (tokenEndRef.current) {
      tokenEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [tokens]);

  // Load selected historical session
  const handleLoadSession = async (filename: string) => {
    try {
      setIsStreaming(false);
      setSelectedSession(filename);
      setErrorMsg(null);
      const res = await fetch(`${API_BASE}/api/sessions/${filename}`);
      if (res.ok) {
        const data = await res.json();
        setTokens((data.steps || []).map(normalizeStep));
        if (data.metadata) {
          setPrompt(data.metadata.prompt);
          setModel(data.metadata.model);
          setTemperature(data.metadata.temperature);
          setMaxTokens(data.metadata.max_tokens);
        }
      }
    } catch (e) {
      setErrorMsg("Failed to retrieve session details.");
    }
  };

  // Trigger real-time streaming
  const handleStartScope = () => {
    if (!apiOnline) {
      setErrorMsg("API Server is offline. Please start it on port 8000 first.");
      return;
    }

    setIsStreaming(true);
    setTokens([]);
    setErrorMsg(null);
    setSelectedSession(null);

    const query = new URLSearchParams({
      prompt,
      temperature: temperature.toString(),
      max_tokens: maxTokens.toString(),
      model_name: model,
      top_k: "50"
    });

    const eventSource = new EventSource(`${API_BASE}/api/stream?${query.toString()}`);

    eventSource.addEventListener('token', (event) => {
      const data: StepToken = JSON.parse(event.data);
      setTokens(prev => [...prev, data]);
    });

    eventSource.addEventListener('complete', (event) => {
      const completeData = JSON.parse(event.data);
      // Map 2d & 3d coordinates received at the end of streaming to the generated tokens
      setTokens(prev => {
        return prev.map((t, idx) => {
          return {
            ...t,
            projection_2d: completeData.projection_2d[idx] || [0, 0],
            projection_3d: completeData.projection_3d[idx] || [0, 0, 0]
          };
        });
      });
      setIsStreaming(false);
      eventSource.close();
      loadSessions(); // reload session history list
    });

    eventSource.onerror = (event: any) => {
      if (eventSource.readyState === EventSource.CLOSED) {
        return;
      }
      console.error("SSE stream error:", event);
      setErrorMsg("Generation stream error occurred.");
      setIsStreaming(false);
      eventSource.close();
    };
  };

  // Helper to color token displays dynamically based on state
  const getTokenStyle = (token: StepToken) => {
    const s = token.cognitive_state;
    if (s.surprise > 0.45) {
      return "border-red-500/50 bg-red-950/20 text-red-300 shadow-red-500/10 shadow-sm";
    }
    if (s.doubt > 0.5) {
      return "border-amber-500/50 bg-amber-950/20 text-amber-300 shadow-amber-500/10 shadow-sm";
    }
    if (s.confidence > 0.85) {
      return "border-emerald-500/30 bg-emerald-950/10 text-emerald-200";
    }
    return "border-slate-800 bg-slate-900/50 text-slate-300";
  };

  // Extract Plotly Trace data
  const get3DTrace = () => {
    const validTokens = tokens.filter(t => t.projection_3d);
    if (validTokens.length === 0) return [];

    const x = validTokens.map(t => t.projection_3d![0]);
    const y = validTokens.map(t => t.projection_3d![1]);
    const z = validTokens.map(t => t.projection_3d![2]);
    const text = validTokens.map(t => {
      const c = t.cognitive_state;
      return `'${t.token_str.replace('\n', '\\n')}'<br>` +
        `Step: ${t.step}<br>` +
        `Confidence: ${c.confidence.toFixed(2)}<br>` +
        `Doubt: ${c.doubt.toFixed(2)}<br>` +
        `Surprise: ${c.surprise.toFixed(2)}<br>` +
        `Curiosity: ${c.curiosity.toFixed(2)}`;
    });

    // Color gradient based on Step progression
    const colors = validTokens.map(t => t.step);

    return [
      {
        x, y, z,
        text,
        type: 'scatter3d',
        mode: 'lines+markers',
        hoverinfo: 'text',
        line: {
          width: 4,
          color: '#a855f7', // Purple path
          colorscale: 'Viridis'
        },
        marker: {
          size: 6,
          color: colors,
          colorscale: 'Portland',
          opacity: 0.9,
          line: {
            color: '#1e293b',
            width: 1
          }
        }
      }
    ];
  };

  const getMetricsTrace = () => {
    const steps = tokens.map(t => t.step);
    const confidence = tokens.map(t => t.cognitive_state.confidence);
    const doubt = tokens.map(t => t.cognitive_state.doubt);
    const surprise = tokens.map(t => t.cognitive_state.surprise);
    const curiosity = tokens.map(t => t.cognitive_state.curiosity);

    return [
      {
        x: steps,
        y: confidence,
        name: 'Confidence',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#10b981', width: 2 } // Green
      },
      {
        x: steps,
        y: doubt,
        name: 'Doubt',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#f59e0b', width: 2 } // Amber
      },
      {
        x: steps,
        y: surprise,
        name: 'Surprise',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#ef4444', width: 2 } // Red
      },
      {
        x: steps,
        y: curiosity,
        name: 'Curiosity',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#3b82f6', width: 2 } // Blue
      }
    ];
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">

      {/* HEADER */}
      <header className="border-b border-slate-900 bg-slate-950/80 backdrop-blur-md py-4 px-6 flex justify-between items-center sticky top-0 z-50">
        <div className="flex items-center space-x-3">
          <div className="bg-gradient-to-tr from-purple-600 to-indigo-600 p-2.5 rounded-xl shadow-lg shadow-purple-500/20">
            <Brain className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight bg-gradient-to-r from-white via-slate-200 to-slate-400 bg-clip-text text-transparent m-0 leading-none">
              LatentLab
            </h1>
            <span className="text-[10px] text-purple-400 uppercase tracking-widest font-semibold">
              LLM Cognitive Observability Scope
            </span>
          </div>
        </div>

        {/* Status Indicator */}
        <div className="flex items-center space-x-4">
          <div className="flex items-center space-x-2 bg-slate-900/60 border border-slate-800 px-3 py-1.5 rounded-full text-xs">
            <span className={`w-2 h-2 rounded-full ${apiOnline ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`} />
            <span className="text-slate-400 font-medium">
              API Status: {apiOnline ? 'Online' : 'Offline'}
            </span>
          </div>
          <button
            onClick={checkHealthAndLoad}
            className="p-2 hover:bg-slate-900 rounded-lg border border-slate-900 transition-colors text-slate-400 hover:text-white"
            title="Reload backend sessions"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* MAIN CONTAINER */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 box-border">

        {/* LEFT COLUMN: Controls & Stream */}
        <section className="lg:col-span-5 flex flex-col space-y-6">

          {/* CONTROL PANEL */}
          <div className="glass rounded-2xl p-6 flex flex-col space-y-4">
            <div className="flex items-center space-x-2 border-b border-slate-850 pb-3 mb-1">
              <Cpu className="w-5 h-5 text-purple-400" />
              <h2 className="text-sm font-semibold tracking-wide uppercase text-slate-300 m-0">
                Scope Controller
              </h2>
            </div>

            {/* Model Selection */}
            <div className="flex flex-col space-y-1.5">
              <label className="text-xs font-semibold text-slate-400">Model Name</label>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                disabled={isStreaming}
                className="w-full bg-slate-950 border border-slate-850 rounded-xl px-3 py-2 text-sm font-medium focus:border-purple-500/80 outline-none text-slate-200"
              >
                <option value="Qwen/Qwen2.5-0.5B-Instruct">Qwen/Qwen2.5-0.5B-Instruct (Recommended)</option>
                <option value="sshleifer/tiny-gpt2">sshleifer/tiny-gpt2 (Fast toy model)</option>
              </select>
            </div>

            {/* Prompt Input */}
            <div className="flex flex-col space-y-1.5">
              <label className="text-xs font-semibold text-slate-400">Inference Prompt</label>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                disabled={isStreaming}
                rows={3}
                className="w-full bg-slate-950 border border-slate-850 rounded-xl px-3 py-2 text-sm focus:border-purple-500/80 outline-none resize-none text-slate-300"
                placeholder="Type prompt here..."
              />
            </div>

            {/* Slider Configs */}
            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col space-y-1.5">
                <div className="flex justify-between text-xs font-semibold text-slate-400">
                  <span>Temperature</span>
                  <span className="text-purple-400">{temperature.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.5"
                  step="0.05"
                  value={temperature}
                  onChange={(e) => setTemperature(parseFloat(e.target.value))}
                  disabled={isStreaming}
                  className="w-full accent-purple-500 bg-slate-900 rounded-lg cursor-pointer h-1.5"
                />
              </div>

              <div className="flex flex-col space-y-1.5">
                <div className="flex justify-between text-xs font-semibold text-slate-400">
                  <span>Max Tokens</span>
                  <span className="text-purple-400">{maxTokens}</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="100"
                  step="5"
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(parseInt(e.target.value))}
                  disabled={isStreaming}
                  className="w-full accent-purple-500 bg-slate-900 rounded-lg cursor-pointer h-1.5"
                />
              </div>
            </div>

            {/* Action Trigger */}
            <button
              onClick={handleStartScope}
              disabled={isStreaming}
              className="w-full py-2.5 px-4 bg-gradient-to-r from-purple-600 via-indigo-600 to-blue-600 hover:from-purple-500 hover:to-blue-500 disabled:from-slate-800 disabled:to-slate-850 disabled:text-slate-500 text-white font-semibold rounded-xl text-sm transition-all duration-300 flex items-center justify-center space-x-2 shadow-lg shadow-purple-500/10 cursor-pointer disabled:cursor-not-allowed"
            >
              {isStreaming ? (
                <>
                  <Activity className="w-4 h-4 animate-spin" />
                  <span>Streaming Observatory...</span>
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-current" />
                  <span>Start Observability Scope</span>
                </>
              )}
            </button>

            {errorMsg && (
              <div className="p-3 bg-red-950/30 border border-red-500/20 text-red-400 text-xs rounded-xl flex items-center space-x-2">
                <AlertCircle className="w-4 h-4 flex-shrink-0" />
                <span>{errorMsg}</span>
              </div>
            )}
          </div>

          {/* STREAM VIEW (INFERENCE STREAM) */}
          <div className="glass rounded-2xl p-6 flex-1 flex flex-col min-h-[350px]">
            <div className="flex justify-between items-center border-b border-slate-850 pb-3 mb-4">
              <div className="flex items-center space-x-2">
                <TermIcon className="w-5 h-5 text-emerald-400" />
                <h2 className="text-sm font-semibold tracking-wide uppercase text-slate-300 m-0">
                  Live Scope Terminal
                </h2>
              </div>
              {isStreaming && (
                <span className="text-[10px] bg-emerald-500/15 text-emerald-400 border border-emerald-500/20 px-2 py-0.5 rounded-full font-semibold animate-pulse">
                  Streaming
                </span>
              )}
            </div>

            {/* Interactive Stream Window */}
            <div className="flex-1 bg-slate-950/80 border border-slate-900 rounded-xl p-4 overflow-y-auto max-h-[350px] font-mono text-sm leading-relaxed flex flex-wrap content-start gap-1">
              {tokens.length === 0 ? (
                <div className="w-full text-center text-slate-500 my-auto py-8">
                  Run a scope or select a historical session to observe cognitive token streams.
                </div>
              ) : (
                tokens.map((t, idx) => (
                  <span
                    key={idx}
                    className={`inline-block border rounded px-1.5 py-0.5 text-sm cursor-help transition-all ${getTokenStyle(t)} group relative`}
                    title={`Entropy: ${t.entropy.toFixed(3)}\nConfidence: ${t.cognitive_state.confidence.toFixed(2)}\nDoubt: ${t.cognitive_state.doubt.toFixed(2)}\nSurprise: ${t.cognitive_state.surprise.toFixed(2)}`}
                  >
                    {t.token_str.replace('\n', '↵\n')}

                    {/* Floating Candidate Tooltip on Hover */}
                    <span className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 hidden group-hover:block glass rounded-lg p-2.5 z-40 text-xs w-64 pointer-events-none text-slate-200">
                      <div className="font-semibold text-purple-400 border-b border-slate-850 pb-1 mb-1">
                        Alternative Candidates
                      </div>
                      <div className="space-y-1">
                        {t.top_candidates && t.top_candidates.slice(0, 3).map((cand, cIdx) => (
                          <div key={cIdx} className="flex justify-between">
                            <span className="font-mono text-slate-400">{cand.token_str || '""'}</span>
                            <span className="text-slate-300">{(cand.probability * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    </span>
                  </span>
                ))
              )}
              <div ref={tokenEndRef} />
            </div>

            {/* Dynamic Metric Badges for Last Token */}
            {tokens.length > 0 && (
              <div className="mt-4 grid grid-cols-4 gap-2">
                {(() => {
                  const lastToken = tokens[tokens.length - 1];
                  const state = lastToken.cognitive_state;
                  return (
                    <>
                      <div className="bg-slate-900/40 border border-slate-850 rounded-lg p-2 text-center">
                        <div className="text-[10px] uppercase text-slate-500">Confid</div>
                        <div className="text-sm font-bold text-emerald-400">
                          {state.confidence.toFixed(2)}
                        </div>
                      </div>
                      <div className="bg-slate-900/40 border border-slate-850 rounded-lg p-2 text-center">
                        <div className="text-[10px] uppercase text-slate-500">Doubt</div>
                        <div className="text-sm font-bold text-amber-500">
                          {state.doubt.toFixed(2)}
                        </div>
                      </div>
                      <div className="bg-slate-900/40 border border-slate-850 rounded-lg p-2 text-center">
                        <div className="text-[10px] uppercase text-slate-500">Surprise</div>
                        <div className="text-sm font-bold text-rose-500">
                          {state.surprise.toFixed(2)}
                        </div>
                      </div>
                      <div className="bg-slate-900/40 border border-slate-850 rounded-lg p-2 text-center">
                        <div className="text-[10px] uppercase text-slate-500">Curios</div>
                        <div className="text-sm font-bold text-blue-400">
                          {state.curiosity.toFixed(2)}
                        </div>
                      </div>
                    </>
                  );
                })()}
              </div>
            )}
          </div>
        </section>

        {/* RIGHT COLUMN: Interactive Plots & Logs */}
        <section className="lg:col-span-7 flex flex-col space-y-6">

          {/* OBSERVABILITY VISUALIZATION */}
          <div className="glass rounded-2xl p-6 flex flex-col min-h-[450px]">
            {/* Visualizer Tabs */}
            <div className="flex justify-between items-center border-b border-slate-850 pb-3 mb-4">
              <div className="flex space-x-2">
                <button
                  onClick={() => setActiveTab('3d')}
                  className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-colors cursor-pointer ${activeTab === '3d'
                    ? 'bg-purple-600 text-white'
                    : 'bg-slate-900 border border-slate-850 text-slate-400 hover:text-white'
                    }`}
                >
                  <Compass className="w-3.5 h-3.5" />
                  <span>3D Mindmap Path</span>
                </button>
                <button
                  onClick={() => setActiveTab('metrics')}
                  className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase tracking-wider transition-colors cursor-pointer ${activeTab === 'metrics'
                    ? 'bg-purple-600 text-white'
                    : 'bg-slate-900 border border-slate-850 text-slate-400 hover:text-white'
                    }`}
                >
                  <TrendingUp className="w-3.5 h-3.5" />
                  <span>Cognitive Index Curves</span>
                </button>
              </div>
              <div className="flex items-center space-x-1 text-[10px] text-slate-500 uppercase tracking-widest font-semibold">
                <Layers className="w-3.5 h-3.5 text-purple-400" />
                <span>Geometrical Projection</span>
              </div>
            </div>

            {/* PLOT AREA */}
            <div className="flex-1 bg-slate-950/60 border border-slate-900 rounded-xl overflow-hidden flex items-center justify-center p-4">
              {tokens.length === 0 ? (
                <div className="text-slate-500 text-sm py-16 text-center">
                  Trajectory graphs will render here once the LLM generates tokens.
                </div>
              ) : activeTab === '3d' && get3DTrace().length === 0 ? (
                <div className="text-slate-500 text-sm py-16 text-center flex flex-col items-center space-y-2">
                  <Compass className="w-8 h-8 text-purple-500/30 animate-pulse" />
                  <span>{isStreaming ? 'Projections will compute after generation finishes...' : 'No 3D projection data available for this session.'}</span>
                </div>
              ) : activeTab === '3d' ? (
                <ErrorBoundary fallbackMessage="Failed to render 3D Trajectory. This usually occurs when WebGL is disabled or hardware acceleration is not supported by your browser environment. You can switch to the 'Cognitive Index Curves' tab to view 2D metrics.">
                  <Plot
                    data={get3DTrace()}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      margin: { l: 0, r: 0, b: 0, t: 0 },
                      scene: {
                        xaxis: {
                          title: 'PCA X',
                          backgroundcolor: 'rgb(8, 7, 16)',
                          gridcolor: '#1e293b',
                          showbackground: true,
                          zerolinecolor: '#334155',
                          tickfont: { color: '#94a3b8' }
                        },
                        yaxis: {
                          title: 'PCA Y',
                          backgroundcolor: 'rgb(8, 7, 16)',
                          gridcolor: '#1e293b',
                          showbackground: true,
                          zerolinecolor: '#334155',
                          tickfont: { color: '#94a3b8' }
                        },
                        zaxis: {
                          title: 'PCA Z',
                          backgroundcolor: 'rgb(8, 7, 16)',
                          gridcolor: '#1e293b',
                          showbackground: true,
                          zerolinecolor: '#334155',
                          tickfont: { color: '#94a3b8' }
                        },
                        camera: {
                          eye: { x: 1.5, y: 1.5, z: 1.2 }
                        }
                      }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '380px' }}
                  />
                </ErrorBoundary>
              ) : (
                <ErrorBoundary fallbackMessage="Failed to render 2D Curves.">
                  <Plot
                    data={getMetricsTrace()}
                    layout={{
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      margin: { l: 40, r: 20, b: 40, t: 20 },
                      legend: { font: { color: '#cbd5e1' } },
                      xaxis: {
                        title: 'Steps',
                        gridcolor: '#1e293b',
                        zerolinecolor: '#334155',
                        tickfont: { color: '#94a3b8' },
                        titlefont: { color: '#94a3b8' }
                      },
                      yaxis: {
                        title: 'Value',
                        range: [0, 1.05],
                        gridcolor: '#1e293b',
                        zerolinecolor: '#334155',
                        tickfont: { color: '#94a3b8' },
                        titlefont: { color: '#94a3b8' }
                      }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '380px' }}
                  />
                </ErrorBoundary>
              )}
            </div>
          </div>

          {/* HISTORICAL SESSIONS */}
          <div className="glass rounded-2xl p-6 flex flex-col max-h-[300px]">
            <div className="flex items-center space-x-2 border-b border-slate-850 pb-3 mb-4">
              <History className="w-5 h-5 text-indigo-400" />
              <h2 className="text-sm font-semibold tracking-wide uppercase text-slate-300 m-0">
                Observability History logs
              </h2>
            </div>

            <div className="overflow-y-auto flex-1 space-y-2">
              {sessions.length === 0 ? (
                <div className="text-center text-slate-500 text-xs py-8">
                  No historical scope sessions saved in storage/.
                </div>
              ) : (
                sessions.map((s, idx) => (
                  <div
                    key={idx}
                    onClick={() => handleLoadSession(s.filename)}
                    className={`p-3 rounded-xl border text-left transition-all cursor-pointer ${selectedSession === s.filename
                      ? 'border-purple-500 bg-purple-950/15 shadow-md shadow-purple-500/5'
                      : 'border-slate-850 hover:border-slate-750 bg-slate-900/30'
                      }`}
                  >
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-bold text-slate-200 truncate max-w-[200px]">
                        {s.prompt}
                      </span>
                      <span className="text-[10px] text-slate-500 font-mono">
                        {new Date(s.timestamp).toLocaleTimeString()}
                      </span>
                    </div>
                    <div className="flex justify-between items-center mt-1">
                      <span className="text-[10px] text-purple-400 font-semibold uppercase">
                        {s.model.split('/').pop()}
                      </span>
                      <span className="text-[10px] text-slate-400 font-mono bg-slate-950 px-1.5 py-0.5 rounded border border-slate-900">
                        {s.tokens_generated} tokens
                      </span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>

      </main>

      <footer className="border-t border-slate-900 py-3 text-center text-slate-600 text-xs bg-slate-950">
        LatentLab Experimental Laboratory. Press Start to initialize GPU inference.
      </footer>
    </div>
  );
}
