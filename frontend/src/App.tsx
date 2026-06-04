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
  const [hoveredToken, setHoveredToken] = useState<StepToken | null>(null);
  const [hoveredTokenPos, setHoveredTokenPos] = useState<{ x: number; y: number } | null>(null);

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
      return "border-[#ffb4ab]/40 bg-[#93000a]/15 text-[#ffdad6] hover:border-[#ffb4ab]/80";
    }
    if (s.doubt > 0.5) {
      return "border-[#feb700]/30 bg-[#feb700]/10 text-[#ffdb9d] hover:border-[#feb700]/70";
    }
    if (s.confidence > 0.85) {
      return "border-[#65f2b5]/30 bg-[#65f2b5]/10 text-[#d8ffe7] hover:border-[#65f2b5]/70";
    }
    return "border-[#2a2a2a] bg-[#1c1b1b]/50 text-slate-300 hover:border-[#849495]/40";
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
      return `<b>Chosen: '${t.token_str.replace('\n', '\\n')}'</b><br>` +
        `Step: ${t.step}<br>` +
        `Confidence: ${c.confidence.toFixed(2)}<br>` +
        `Doubt: ${c.doubt.toFixed(2)}<br>` +
        `Surprise: ${c.surprise.toFixed(2)}<br>` +
        `Curiosity: ${c.curiosity.toFixed(2)}`;
    });

    const colors = validTokens.map(t => t.step);

    // Alternative branches logic ("The Road Not Taken")
    const branchX: (number | null)[] = [];
    const branchY: (number | null)[] = [];
    const branchZ: (number | null)[] = [];

    const candX: number[] = [];
    const candY: number[] = [];
    const candZ: number[] = [];
    const candText: string[] = [];

    const directions = [
      [1.0, 0.5, -0.3],
      [-0.5, 1.0, 0.4],
      [-0.2, -0.4, 1.0]
    ];

    validTokens.forEach((token) => {
      if (!token.top_candidates || token.top_candidates.length === 0) return;
      const px = token.projection_3d![0];
      const py = token.projection_3d![1];
      const pz = token.projection_3d![2];

      // Filter alternatives to exclude the chosen token
      const alternatives = token.top_candidates
        .filter(c => c.token_str !== token.token_str)
        .slice(0, 3);

      alternatives.forEach((cand, idx) => {
        const dir = directions[idx % directions.length];
        const len = Math.sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
        const ndir = [dir[0]/len, dir[1]/len, dir[2]/len];

        // Closer distance for high probability, farther for low probability
        const distance = 15 + 25 * (1.0 - cand.probability);

        const cx = px + ndir[0] * distance;
        const cy = py + ndir[1] * distance;
        const cz = pz + ndir[2] * distance;

        // branch line segments
        branchX.push(px, cx, null);
        branchY.push(py, cy, null);
        branchZ.push(pz, cz, null);

        // candidate markers
        candX.push(cx);
        candY.push(cy);
        candZ.push(cz);
        candText.push(
          `<b>Candidate Alternative: '${cand.token_str.replace('\n', '\\n')}'</b><br>` +
          `Probability: ${(cand.probability * 100).toFixed(1)}%<br>` +
          `Step: ${token.step}<br>` +
          `Chosen Partner: '${token.token_str.replace('\n', '\\n')}'`
        );
      });
    });

    const traces: any[] = [];

    // 1. Branch Lines Trace
    if (branchX.length > 0) {
      traces.push({
        x: branchX,
        y: branchY,
        z: branchZ,
        type: 'scatter3d',
        mode: 'lines',
        hoverinfo: 'none',
        line: {
          width: 1.5,
          color: 'rgba(0, 240, 255, 0.2)',
          dash: 'dash'
        },
        name: 'Rejected Path'
      });
    }

    // 2. Candidate Markers Trace
    if (candX.length > 0) {
      traces.push({
        x: candX,
        y: candY,
        z: candZ,
        text: candText,
        type: 'scatter3d',
        mode: 'markers',
        hoverinfo: 'text',
        marker: {
          size: 3.5,
          color: '#feb700',
          opacity: 0.75,
          line: {
            color: '#0c0c0c',
            width: 1
          }
        },
        name: 'Alternatives'
      });
    }

    // 3. Primary Chosen Trajectory Trace
    traces.push({
      x, y, z,
      text,
      type: 'scatter3d',
      mode: 'lines+markers',
      hoverinfo: 'text',
      line: {
        width: 4,
        color: '#00f0ff'
      },
      marker: {
        size: 6,
        color: colors,
        colorscale: 'Viridis',
        opacity: 0.95,
        line: {
          color: '#0c0c0c',
          width: 1.5
        }
      },
      name: 'Inference Path'
    });

    return traces;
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
        line: { color: '#10b981', width: 3, shape: 'spline' } // Green
      },
      {
        x: steps,
        y: doubt,
        name: 'Doubt',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#f59e0b', width: 3, shape: 'spline' } // Amber
      },
      {
        x: steps,
        y: surprise,
        name: 'Surprise',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#f43f5e', width: 3, shape: 'spline' } // Rose/Red
      },
      {
        x: steps,
        y: curiosity,
        name: 'Curiosity',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#3b82f6', width: 3, shape: 'spline' } // Blue
      }
    ];
  };

  return (
    <div className="min-h-screen bg-[#0c0c0c] text-[#e5e2e1] flex flex-col font-sans selection:bg-[#00f0ff]/20 selection:text-[#dbfcff]">

      {/* HEADER */}
      <header className="border-b border-[#201f1f] bg-[#131313]/90 backdrop-blur-xl py-3 px-6 flex justify-between items-center sticky top-0 z-50">
        <div className="flex items-center space-x-3">
          <div className="border border-[#3b494b] bg-[#1c1b1b] p-2 rounded-sm">
            <Brain className="w-5 h-5 text-[#00f0ff]" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-white m-0 leading-none">
              LatentLab
            </h1>
            <span className="text-[10px] text-slate-500 font-mono font-bold tracking-wider uppercase">
              LLM Cognitive Observability Scope
            </span>
          </div>
        </div>

        {/* Status Indicator */}
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2 bg-[#1c1b1b] border border-[#2a2a2a] px-3.5 py-1.5 rounded-sm text-xs font-mono">
            <span className={`w-2 h-2 rounded-full ${apiOnline ? 'bg-[#65f2b5] status-active-pulse' : 'bg-[#ffb4ab] shadow-[0_0_6px_rgba(255,180,171,0.5)]'}`} />
            <span className="text-slate-300 font-semibold uppercase tracking-wide text-[10px]">
              API: {apiOnline ? 'Online' : 'Offline'}
            </span>
          </div>
          <button
            onClick={checkHealthAndLoad}
            className="p-2 bg-[#1c1b1b] border border-[#2a2a2a] hover:border-[#00f0ff]/40 rounded-sm transition-all text-[#849495] hover:text-[#00f0ff] hover:shadow-[0_0_8px_rgba(0,240,255,0.1)] cursor-pointer group"
            title="Reload backend sessions"
          >
            <RefreshCw className="w-4 h-4 group-hover:rotate-180 transition-transform duration-500" />
          </button>
        </div>
      </header>

      {/* MAIN CONTAINER */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 box-border">

        {/* LEFT COLUMN: Controls & Stream */}
        <section className="lg:col-span-5 flex flex-col space-y-6">

          {/* CONTROL PANEL */}
          <div className="glass rounded-sm p-6 flex flex-col space-y-4">
            <div className="flex items-center space-x-2 border-b border-[#201f1f] pb-3 mb-1">
              <Cpu className="w-4 h-4 text-[#00f0ff]" />
              <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-slate-400 m-0">
                Scope Controller
              </h2>
            </div>

            {/* Model Selection */}
            <div className="flex flex-col space-y-1.5">
              <label className="text-[10px] font-bold font-mono uppercase text-slate-500 tracking-wider">Model Name</label>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                disabled={isStreaming}
                className="w-full bg-[#0e0e0e]/80 border border-[#2a2a2a] rounded-sm px-3.5 py-2.5 text-xs font-mono focus:border-[#00f0ff]/80 focus:ring-1 focus:ring-[#00f0ff]/10 outline-none text-slate-300 transition-all cursor-pointer disabled:cursor-not-allowed"
              >
                <option value="Qwen/Qwen2.5-0.5B-Instruct">Qwen/Qwen2.5-0.5B-Instruct (Recommended)</option>
                <option value="sshleifer/tiny-gpt2">sshleifer/tiny-gpt2 (Fast toy model)</option>
              </select>
            </div>

            {/* Prompt Input */}
            <div className="flex flex-col space-y-1.5">
              <label className="text-[10px] font-bold font-mono uppercase text-slate-500 tracking-wider">Inference Prompt</label>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                disabled={isStreaming}
                rows={3}
                className="w-full bg-[#0e0e0e]/80 border border-[#2a2a2a] rounded-sm px-3.5 py-2.5 text-xs font-mono focus:border-[#00f0ff]/80 focus:ring-1 focus:ring-[#00f0ff]/10 outline-none resize-none text-slate-300 transition-all placeholder-slate-700 disabled:cursor-not-allowed"
                placeholder="Type prompt here..."
              />
            </div>

            {/* Slider Configs */}
            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col space-y-1.5">
                <div className="flex justify-between text-[10px] font-bold font-mono uppercase text-slate-500 tracking-wider">
                  <span>Temperature</span>
                  <span className="text-[#00f0ff] font-bold">{temperature.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.5"
                  step="0.05"
                  value={temperature}
                  onChange={(e) => setTemperature(parseFloat(e.target.value))}
                  disabled={isStreaming}
                  className="w-full cursor-pointer h-1 disabled:opacity-50 disabled:cursor-not-allowed"
                />
              </div>

              <div className="flex flex-col space-y-1.5">
                <div className="flex justify-between text-[10px] font-bold font-mono uppercase text-slate-500 tracking-wider">
                  <span>Max Tokens</span>
                  <span className="text-[#00f0ff] font-bold">{maxTokens}</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="100"
                  step="5"
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(parseInt(e.target.value))}
                  disabled={isStreaming}
                  className="w-full cursor-pointer h-1 disabled:opacity-50 disabled:cursor-not-allowed"
                />
              </div>
            </div>

            {/* Action Trigger */}
            <button
              onClick={handleStartScope}
              disabled={isStreaming}
              className="w-full py-2.5 px-4 bg-[#00f0ff] hover:bg-[#dbfcff] disabled:bg-[#1c1b1b] disabled:text-slate-600 text-black font-mono font-bold rounded-sm text-xs transition-all duration-200 flex items-center justify-center space-x-2 hover:shadow-[0_0_12px_rgba(0,240,255,0.25)] active:scale-[0.99] cursor-pointer disabled:cursor-not-allowed disabled:transform-none uppercase tracking-wider"
            >
              {isStreaming ? (
                <>
                  <Activity className="w-4 h-4 animate-spin text-black" />
                  <span>Streaming Observatory...</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>Start Observability Scope</span>
                </>
              )}
            </button>

            {errorMsg && (
              <div className="p-3.5 bg-[#93000a]/10 border border-[#93000a]/20 text-[#ffb4ab] text-xs font-mono rounded-sm flex items-start space-x-2">
                <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                <span>{errorMsg}</span>
              </div>
            )}
          </div>

          {/* STREAM VIEW (INFERENCE STREAM) */}
          <div className="glass rounded-sm p-6 flex-1 flex flex-col min-h-[350px]">
            <div className="flex justify-between items-center border-b border-[#201f1f] pb-3 mb-4">
              <div className="flex items-center space-x-3.5">
                {/* macOS style dots */}
                <div className="flex space-x-1.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#ffb4ab]/60" />
                  <span className="w-1.5 h-1.5 rounded-full bg-[#ffdb9d]/60" />
                  <span className="w-1.5 h-1.5 rounded-full bg-[#65f2b5]/60" />
                </div>
                <div className="flex items-center space-x-1.5 border-l border-[#201f1f] pl-3.5">
                  <TermIcon className="w-4 h-4 text-[#00f0ff]" />
                  <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-slate-400 m-0">
                    Live Scope Terminal
                  </h2>
                </div>
              </div>
              {isStreaming && (
                <span className="text-[9px] bg-[#65f2b5]/10 text-[#65f2b5] border border-[#65f2b5]/20 px-2.5 py-0.5 rounded-sm font-bold font-mono tracking-wider animate-pulse">
                  RUNNING
                </span>
              )}
            </div>

            {/* Interactive Stream Window */}
            <div className="flex-1 bg-[#0a0a0a] border border-[#201f1f] rounded-sm p-4 overflow-y-auto max-h-[350px] font-mono text-sm leading-relaxed flex flex-wrap content-start gap-1.5 selection:bg-[#00f0ff]/20 selection:text-[#dbfcff]">
              {tokens.length === 0 ? (
                <div className="w-full text-center text-slate-500 my-auto py-8 text-xs font-mono uppercase tracking-wider">
                  Initialize a Scope or load a historical session to observe cognitive token streams.
                </div>
              ) : (
                tokens.map((t, idx) => (
                  <span
                    key={idx}
                    className={`inline-block border rounded-sm px-2 py-0.5 text-xs cursor-help transition-all duration-150 ${getTokenStyle(t)}`}
                    onMouseEnter={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      setHoveredToken(t);
                      setHoveredTokenPos({
                        x: rect.left + window.scrollX + rect.width / 2,
                        y: rect.top + window.scrollY - 8
                      });
                    }}
                    onMouseLeave={() => {
                      setHoveredToken(null);
                      setHoveredTokenPos(null);
                    }}
                  >
                    {t.token_str.replace('\n', '↵\n')}
                  </span>
                ))
              )}
              <div ref={tokenEndRef} />
            </div>

            {/* Dynamic Metric Badges for Last Token (Micro-Dashboard) */}
            {tokens.length > 0 && (
              <div className="mt-4 grid grid-cols-2 md:grid-cols-4 gap-3">
                {(() => {
                  const lastToken = tokens[tokens.length - 1];
                  const state = lastToken.cognitive_state;
                  return (
                    <>
                      {/* Confidence Widget */}
                      <div className="bg-[#1c1b1b]/35 border border-[#2a2a2a] rounded-sm p-3 flex flex-col justify-between">
                        <div className="flex justify-between items-center text-[9px] uppercase font-bold font-mono text-slate-400 tracking-wider">
                          <span>Confidence</span>
                          <span className="w-1.5 h-1.5 rounded-full bg-[#65f2b5]" />
                        </div>
                        <div className="flex items-baseline justify-between mt-1">
                          <span className="text-xl font-bold text-[#65f2b5] font-mono tracking-tight">
                            {state.confidence.toFixed(2)}
                          </span>
                          <span className="text-[9px] font-mono uppercase text-slate-500 tracking-wider">level</span>
                        </div>
                        <div className="w-full bg-[#0a0a0a] rounded-sm h-1 mt-2 overflow-hidden border border-[#201f1f]">
                          <div 
                            className="bg-[#65f2b5] h-1 rounded-sm transition-all duration-350" 
                            style={{ width: `${state.confidence * 100}%` }}
                          />
                        </div>
                      </div>

                      {/* Doubt Widget */}
                      <div className="bg-[#1c1b1b]/35 border border-[#2a2a2a] rounded-sm p-3 flex flex-col justify-between">
                        <div className="flex justify-between items-center text-[9px] uppercase font-bold font-mono text-slate-400 tracking-wider">
                          <span>Doubt</span>
                          <span className="w-1.5 h-1.5 rounded-full bg-[#feb700]" />
                        </div>
                        <div className="flex items-baseline justify-between mt-1">
                          <span className="text-xl font-bold text-[#feb700] font-mono tracking-tight">
                            {state.doubt.toFixed(2)}
                          </span>
                          <span className="text-[9px] font-mono uppercase text-slate-500 tracking-wider">level</span>
                        </div>
                        <div className="w-full bg-[#0a0a0a] rounded-sm h-1 mt-2 overflow-hidden border border-[#201f1f]">
                          <div 
                            className="bg-[#feb700] h-1 rounded-sm transition-all duration-350" 
                            style={{ width: `${state.doubt * 100}%` }}
                          />
                        </div>
                      </div>

                      {/* Surprise Widget */}
                      <div className="bg-[#1c1b1b]/35 border border-[#2a2a2a] rounded-sm p-3 flex flex-col justify-between">
                        <div className="flex justify-between items-center text-[9px] uppercase font-bold font-mono text-slate-400 tracking-wider">
                          <span>Surprise</span>
                          <span className="w-1.5 h-1.5 rounded-full bg-[#ffb4ab]" />
                        </div>
                        <div className="flex items-baseline justify-between mt-1">
                          <span className="text-xl font-bold text-[#ffb4ab] font-mono tracking-tight">
                            {state.surprise.toFixed(2)}
                          </span>
                          <span className="text-[9px] font-mono uppercase text-slate-500 tracking-wider">level</span>
                        </div>
                        <div className="w-full bg-[#0a0a0a] rounded-sm h-1 mt-2 overflow-hidden border border-[#201f1f]">
                          <div 
                            className="bg-[#ffb4ab] h-1 rounded-sm transition-all duration-350" 
                            style={{ width: `${state.surprise * 100}%` }}
                          />
                        </div>
                      </div>

                      {/* Curiosity Widget */}
                      <div className="bg-[#1c1b1b]/35 border border-[#2a2a2a] rounded-sm p-3 flex flex-col justify-between">
                        <div className="flex justify-between items-center text-[9px] uppercase font-bold font-mono text-slate-400 tracking-wider">
                          <span>Curiosity</span>
                          <span className="w-1.5 h-1.5 rounded-full bg-[#00f0ff]" />
                        </div>
                        <div className="flex items-baseline justify-between mt-1">
                          <span className="text-xl font-bold text-[#00f0ff] font-mono tracking-tight">
                            {state.curiosity.toFixed(2)}
                          </span>
                          <span className="text-[9px] font-mono uppercase text-slate-500 tracking-wider">level</span>
                        </div>
                        <div className="w-full bg-[#0a0a0a] rounded-sm h-1 mt-2 overflow-hidden border border-[#201f1f]">
                          <div 
                            className="bg-[#00f0ff] h-1 rounded-sm transition-all duration-350" 
                            style={{ width: `${state.curiosity * 100}%` }}
                          />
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
          <div className="glass rounded-sm p-6 flex flex-col min-h-[450px]">
            {/* Visualizer Tabs */}
            <div className="flex justify-between items-center border-b border-[#201f1f] pb-3 mb-4">
              <div className="flex space-x-2">
                <button
                  onClick={() => setActiveTab('3d')}
                  className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-sm text-xs font-mono font-bold uppercase tracking-wider transition-colors cursor-pointer ${activeTab === '3d'
                    ? 'bg-[#00f0ff] text-black hover:bg-[#dbfcff] shadow-[0_0_8px_rgba(0,240,255,0.15)]'
                    : 'bg-[#1c1b1b] border border-[#2a2a2a] text-slate-400 hover:text-white'
                    }`}
                >
                  <Compass className="w-3.5 h-3.5" />
                  <span>3D Mindmap Path</span>
                </button>
                <button
                  onClick={() => setActiveTab('metrics')}
                  className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-sm text-xs font-mono font-bold uppercase tracking-wider transition-colors cursor-pointer ${activeTab === 'metrics'
                    ? 'bg-[#00f0ff] text-black hover:bg-[#dbfcff] shadow-[0_0_8px_rgba(0,240,255,0.15)]'
                    : 'bg-[#1c1b1b] border border-[#2a2a2a] text-slate-400 hover:text-white'
                    }`}
                >
                  <TrendingUp className="w-3.5 h-3.5" />
                  <span>Cognitive Index Curves</span>
                </button>
              </div>
              <div className="flex items-center space-x-1 text-[9px] font-mono font-bold text-slate-500 uppercase tracking-widest">
                <Layers className="w-3.5 h-3.5 text-[#00f0ff]" />
                <span>Geometrical Projection</span>
              </div>
            </div>

            {/* PLOT AREA */}
            <div className="flex-1 bg-[#0a0a0a] border border-[#201f1f] rounded-sm overflow-hidden flex flex-col p-0 min-h-[420px] relative">
              {tokens.length === 0 ? (
                <div className="flex-1 flex items-center justify-center text-slate-500 text-xs font-mono uppercase tracking-wider py-16 text-center">
                  Trajectory graphs will render here once the LLM generates tokens.
                </div>
              ) : activeTab === '3d' && get3DTrace().length === 0 ? (
                <div className="flex-1 flex flex-col items-center justify-center text-slate-500 text-xs font-mono uppercase tracking-wider py-16 text-center space-y-2">
                  <Compass className="w-8 h-8 text-[#00f0ff]/30 animate-pulse" />
                  <span>{isStreaming ? 'Projections will compute after generation finishes...' : 'No 3D projection data available for this session.'}</span>
                </div>
              ) : activeTab === '3d' ? (
                <ErrorBoundary fallbackMessage="Failed to render 3D Trajectory. This usually occurs when WebGL is disabled or hardware acceleration is not supported by your browser environment. You can switch to the 'Cognitive Index Curves' tab to view 2D metrics.">
                  <Plot
                    data={get3DTrace()}
                    layout={{
                      uirevision: selectedSession || 'constant',
                      autosize: true,
                      showlegend: false,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      margin: { l: 0, r: 0, b: 0, t: 0 },
                      scene: {
                        aspectmode: 'data',
                        xaxis: {
                          title: '',
                          showgrid: false,
                          showline: false,
                          zeroline: false,
                          showticklabels: false,
                          showbackground: false,
                        },
                        yaxis: {
                          title: '',
                          showgrid: false,
                          showline: false,
                          zeroline: false,
                          showticklabels: false,
                          showbackground: false,
                        },
                        zaxis: {
                          title: '',
                          showgrid: false,
                          showline: false,
                          zeroline: false,
                          showticklabels: false,
                          showbackground: false,
                        },
                        camera: {
                          eye: { x: 1.5, y: 1.5, z: 1.2 }
                        }
                      }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%', minHeight: '420px' }}
                  />
                  {/* Custom overlay legend */}
                  <div className="absolute bottom-4 right-4 flex flex-col space-y-1.5 bg-[#0a0a0a]/80 border border-[#201f1f] rounded-sm p-2.5 text-[9px] font-mono uppercase tracking-wider z-10 pointer-events-none select-none">
                    <div className="flex items-center space-x-1.5">
                      <span className="w-3 h-0.5 bg-[#00f0ff] inline-block" />
                      <span className="text-slate-350">Inference Path</span>
                    </div>
                    <div className="flex items-center space-x-1.5">
                      <span className="w-3 h-0.5 border-t border-dashed border-[#00f0ff]/40 inline-block" />
                      <span className="text-slate-500">Rejected Path</span>
                    </div>
                    <div className="flex items-center space-x-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#feb700] inline-block" />
                      <span className="text-slate-400">Alternatives</span>
                    </div>
                  </div>
                </ErrorBoundary>
              ) : (
                <ErrorBoundary fallbackMessage="Failed to render 2D Curves.">
                  <Plot
                    data={getMetricsTrace()}
                    layout={{
                      uirevision: selectedSession || 'constant',
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      margin: { l: 40, r: 20, b: 40, t: 20 },
                      legend: { font: { color: '#e5e2e1', family: 'JetBrains Mono', size: 10 } },
                      xaxis: {
                        title: 'Steps',
                        gridcolor: '#201f1f',
                        zerolinecolor: '#2a2a2a',
                        tickfont: { color: '#849495', family: 'JetBrains Mono', size: 9 },
                        titlefont: { color: '#849495', family: 'JetBrains Mono', size: 10 }
                      },
                      yaxis: {
                        title: 'Value',
                        range: [0, 1.05],
                        gridcolor: '#201f1f',
                        zerolinecolor: '#2a2a2a',
                        tickfont: { color: '#849495', family: 'JetBrains Mono', size: 9 },
                        titlefont: { color: '#849495', family: 'JetBrains Mono', size: 10 }
                      }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%', minHeight: '420px' }}
                  />
                </ErrorBoundary>
              )}
            </div>
          </div>

          {/* HISTORICAL SESSIONS */}
          <div className="glass rounded-sm p-6 flex flex-col max-h-[300px]">
            <div className="flex items-center space-x-2 border-b border-[#201f1f] pb-3 mb-4">
              <History className="w-4 h-4 text-[#00f0ff]" />
              <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-slate-400 m-0">
                Observability History logs
              </h2>
            </div>

            <div className="overflow-y-auto flex-1 space-y-2 pr-1">
              {sessions.length === 0 ? (
                <div className="text-center text-slate-500 text-xs font-mono uppercase tracking-wider py-8">
                  No historical scope sessions saved in storage/.
                </div>
              ) : (
                sessions.map((s, idx) => (
                  <div
                    key={idx}
                    onClick={() => handleLoadSession(s.filename)}
                    className={`p-3 rounded-sm border text-left transition-all duration-200 cursor-pointer ${selectedSession === s.filename
                      ? 'border-[#00f0ff] bg-[#00f0ff]/5 shadow-md shadow-[#00f0ff]/5'
                      : 'border-[#2a2a2a] hover:border-[#849495]/40 bg-[#1c1b1b]/20 hover:bg-[#1c1b1b]/50'
                      }`}
                  >
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-bold text-slate-200 truncate max-w-[280px]">
                        {s.prompt}
                      </span>
                      <span className="text-[10px] text-slate-500 font-mono">
                        {new Date(s.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                    <div className="flex justify-between items-center mt-2.5">
                      <span className="text-[9px] text-[#00f0ff] font-mono font-bold uppercase tracking-wider bg-[#00f0ff]/5 px-2 py-0.5 rounded-sm border border-[#00f0ff]/10">
                        {s.model.split('/').pop()}
                      </span>
                      <span className="text-[9px] text-slate-400 font-mono bg-[#0a0a0a] px-2 py-0.5 rounded-sm border border-[#201f1f]">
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

      <footer className="border-t border-[#201f1f] py-3 text-center text-slate-500 font-mono text-[9px] uppercase tracking-widest bg-[#131313]">
        LatentLab Experimental Laboratory. Press Start to initialize GPU inference.
      </footer>

      {/* Global Token Tooltip Portal */}
      {hoveredToken && hoveredTokenPos && (
        <div
          style={{
            position: 'absolute',
            left: `${hoveredTokenPos.x}px`,
            top: `${hoveredTokenPos.y}px`,
            transform: 'translate(-50%, -100%)'
          }}
          className="bg-[#0e0e0e] border border-[#00f0ff]/30 rounded-sm p-3.5 z-[9999] text-xs w-68 pointer-events-none text-slate-200 shadow-2xl shadow-black/90 animate-fade-in"
        >
          <div className="font-bold font-mono text-[#00f0ff] border-b border-[#201f1f] pb-1.5 mb-2 flex justify-between items-center text-[10px] uppercase tracking-wider">
            <span>Alternative Candidates</span>
            <span className="text-[9px] bg-[#00f0ff]/10 px-1.5 py-0.5 rounded-sm text-[#dbfcff]">Top 3</span>
          </div>
          <div className="space-y-1.5 font-mono">
            {hoveredToken.top_candidates && hoveredToken.top_candidates.slice(0, 3).map((cand, cIdx) => (
              <div key={cIdx} className="flex justify-between items-center">
                <span className="text-slate-400 truncate max-w-[130px] bg-[#0a0a0a] px-1.5 py-0.5 rounded-sm border border-[#201f1f]">
                  {cand.token_str === ' ' ? '␣' : cand.token_str === '\n' ? '↵' : (cand.token_str || '""')}
                </span>
                <span className="text-[#dbfcff] font-bold bg-[#1c1b1b] px-1.5 py-0.5 rounded-sm border border-[#2a2a2a]">{(cand.probability * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
