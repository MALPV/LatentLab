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
  AlertCircle,
  Info,
  BookOpen,
  Zap,
  Sliders,
  ChevronRight
} from 'lucide-react';
import createPlotlyComponentModule from 'react-plotly.js/factory';
import Plotly from 'plotly.js-dist';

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
  attention_weights?: number[];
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

const TRANSLATIONS = {
  en: {
    title: "LatentLab",
    subtitle: "Emergent Emotional Decodificator",
    api: "API",
    guide: "Laboratory Neuroscientific Guide",
    refresh: "Refresh Sessions",
    calibration: "Experiment Calibration",
    model: "Local Model",
    modelRecommended: "Qwen/Qwen2.5-0.5B-Instruct (Recommended)",
    modelToy: "sshleifer/tiny-gpt2 (Toy Model)",
    prompt: "Inference Prompt",
    temperature: "Temperature",
    maxTokens: "Max Tokens",
    startBtn: "Start Observation",
    scanningBtn: "Scanning Dynamics...",
    emotionalCore: "Emergent Emotional Core",
    step: "STEP",
    standby: "STANDBY",
    dominantEmotion: "DOMINANT EMOTION",
    neuralTerminal: "Neural Flow Terminal (ECG)",
    hoverTip: "HOVER = HIGHLIGHT ATTENTION",
    generatingStatus: "GENERATING",
    waitingSignal: "WAITING FOR SIGNAL...",
    noSessions: "No records in storage/.",
    historyLogs: "History Records (Data Tapes)",
    attentionSynapse: "Showing synapse map for token",
    decisionsInspector: "Decisions Inspector (Logit Anatomy)",
    logitCandidates: "EVALUATED CANDIDATES",
    chosenToken: "CHOSEN TOKEN",
    uncertainty: "UNCERTAINTY (ENTROPY)",
    inspectTip: "Inspect any token in the console to analyze its alternative logits.",
    manualTitle: "AI Neuroscience Manual",
    manualConf: "● CONFIDENCE",
    manualConfDesc: "Occurs when the logit distribution has a single very high probability option. Entropy is low.",
    manualDoubt: "● DOUBT (CONFUSION)",
    manualDoubtDesc: "Generated when the Shannon Entropy is high, indicating tight competition among multiple viable candidates.",
    manualSurp: "● SURPRISE",
    manualSurpDesc: "Computes the abrupt direction shift of the hidden state vector (Cosine Distance) in deep layers relative to the previous step.",
    manualCuri: "● CURIOSITY",
    manualCuriDesc: "Reflects high attention entropy, meaning the model distributes its focus across many elements of the previous context.",
    plot3d: "3D Path",
    plot2d: "2D Curves",
    geometry: "Geometry",
    plotTip: "The trajectory will be drawn here when generating.",
    plotProjCalc: "3D projections calculating upon completion...",
    footer: "LatentLab Experimental Observatory. Calibration ready for synapse analysis.",
    calibrating: "CALIBRATING",
    emotionConf: "RESOLUTE / CONFIDENT",
    emotionDoubt: "INDECISIVE / DOUBTING",
    emotionSurp: "SURPRISED / COGNITIVE SHIFT",
    emotionCuri: "EXPLORING / CURIOUS",
    chartConfidence: "Confidence",
    chartDoubt: "Doubt",
    chartSurprise: "Surprise",
    chartCuriosity: "Curiosity",
    chartSteps: "Steps",
    chartValue: "Value"
  },
  es: {
    title: "LatentLab",
    subtitle: "Decodificador de Emociones Emergentes",
    api: "API",
    guide: "Guía Neurocientífica de Laboratorio",
    refresh: "Actualizar Sesiones",
    calibration: "Calibración del Experimento",
    model: "Modelo Local",
    modelRecommended: "Qwen/Qwen2.5-0.5B-Instruct (Recomendado)",
    modelToy: "sshleifer/tiny-gpt2 (Modelo de Juguete)",
    prompt: "Prompt de Inferencia",
    temperature: "Temperatura",
    maxTokens: "Tokens Max",
    startBtn: "Iniciar Observación",
    scanningBtn: "Escaneando Dinámica...",
    emotionalCore: "Núcleo Emocional Emergente",
    step: "PASO",
    standby: "STANDBY",
    dominantEmotion: "EMOCIÓN PREDOMINANTE",
    neuralTerminal: "Terminal de Flujo Neural (ECG)",
    hoverTip: "HOVER = RESALTAR ATENCIÓN",
    generatingStatus: "GENERANDO",
    waitingSignal: "ESPERANDO SEÑAL...",
    noSessions: "Sin registros en storage/.",
    historyLogs: "Registros de Historial (Cintas de Datos)",
    attentionSynapse: "Mostrando mapa de sinapsis para el token",
    decisionsInspector: "Decisions Inspector (Anatomía del Logit)",
    logitCandidates: "CANDIDATOS EVALUADOS",
    chosenToken: "TOKEN ELEGIDO",
    uncertainty: "INCERTIDUMBRE (ENTROPÍA)",
    inspectTip: "Inspecciona cualquier token en la consola para analizar sus logits alternativos.",
    manualTitle: "Manual de Neurociencia de IA",
    manualConf: "● CONFIANZA",
    manualConfDesc: "Ocurre cuando la distribución de logits tiene una sola opción de muy alta probabilidad. La entropía es baja.",
    manualDoubt: "● DUDA (CONFUSIÓN)",
    manualDoubtDesc: "Se genera cuando la Entropía de Shannon es alta, indicando una competencia cerrada entre múltiples candidatos viables.",
    manualSurp: "● SORPRESA",
    manualSurpDesc: "Calcula el cambio brusco de dirección del vector de estados ocultos (Cosine Distance) en capas profundas respecto al paso anterior.",
    manualCuri: "● CURIOSIDAD",
    manualCuriDesc: "Refleja una alta entropía en la atención, lo que significa que el modelo distribuye su foco en muchos elementos del contexto previo.",
    plot3d: "Trayectoria 3D",
    plot2d: "Curvas 2D",
    geometry: "Geometría",
    plotTip: "La trayectoria se dibujará aquí al generar.",
    plotProjCalc: "Proyecciones 3D calculándose al terminar...",
    footer: "LatentLab Observatorio Experimental. Calibración lista para análisis de sinapsis.",
    calibrating: "CALIBRANDO",
    emotionConf: "RESOLUTO / CONFIADO",
    emotionDoubt: "INDECISO / DUDANDO",
    emotionSurp: "SORPRENDIDO / GIRO COGNITIVO",
    emotionCuri: "EXPLORANDO / CURIOSO",
    chartConfidence: "Confianza",
    chartDoubt: "Duda",
    chartSurprise: "Sorpresa",
    chartCuriosity: "Curiosidad",
    chartSteps: "Pasos",
    chartValue: "Valor"
  }
};

const normalizeStep = (s: any): StepToken => ({
  step: s.step ?? 0,
  token_str: s.token_str ?? '',
  entropy: s.entropy ?? 0,
  cognitive_state: s.cognitive_state ?? DEFAULT_COGNITIVE,
  top_candidates: s.top_candidates ?? [],
  projection_2d: s.projection_2d,
  projection_3d: s.projection_3d,
  attention_weights: s.attention_weights,
});

export default function App() {
  // Config Inputs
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
  const [activePlotTab, setActivePlotTab] = useState<'3d' | 'metrics'>('3d');
  
  // Translation Language
  const [lang, setLang] = useState<'en' | 'es'>('en');
  
  // Interactive Telemetry States
  const [hoveredTokenIndex, setHoveredTokenIndex] = useState<number | null>(null);
  const [selectedTokenIndex, setSelectedTokenIndex] = useState<number | null>(null);
  const [showScientificGuide, setShowScientificGuide] = useState(false);

  const t = TRANSLATIONS[lang];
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
      setSelectedTokenIndex(null);
      setHoveredTokenIndex(null);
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
    setSelectedTokenIndex(null);
    setHoveredTokenIndex(null);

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
      setTokens(prev => {
        return prev.map((tokenItem, idx) => {
          return {
            ...tokenItem,
            projection_2d: completeData.projection_2d[idx] || [0, 0],
            projection_3d: completeData.projection_3d[idx] || [0, 0, 0]
          };
        });
      });
      setIsStreaming(false);
      eventSource.close();
      loadSessions();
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

  // Determine active token to inspect
  const getActiveToken = (): StepToken | null => {
    if (tokens.length === 0) return null;
    if (selectedTokenIndex !== null && tokens[selectedTokenIndex]) {
      return tokens[selectedTokenIndex];
    }
    if (hoveredTokenIndex !== null && tokens[hoveredTokenIndex]) {
      return tokens[hoveredTokenIndex];
    }
    return tokens[tokens.length - 1];
  };

  const activeTokenInstance = getActiveToken();
  const activeCognitiveState = activeTokenInstance ? activeTokenInstance.cognitive_state : DEFAULT_COGNITIVE;

  // Blob layout animation variables
  const confidenceOpacityVal = 0.15 + activeCognitiveState.confidence * 0.75;
  const doubtOpacityVal = activeCognitiveState.doubt * 0.85;
  const surpriseOpacityVal = activeCognitiveState.surprise * 0.85;
  const curiosityOpacityVal = 0.15 + activeCognitiveState.curiosity * 0.75;

  const morphSpeedSec = 1.6 - (activeCognitiveState.doubt * 0.6 + activeCognitiveState.surprise * 0.6);
  const rotSpeedSec = 30 - (activeCognitiveState.surprise * 20);
  const coreScaleRatio = 0.9 + (activeCognitiveState.curiosity * 0.18) - (activeCognitiveState.doubt * 0.1);

  // Return localized text and color classes for dominant emotion
  const getDominantEmotionLabel = () => {
    const s = activeCognitiveState;
    const maxVal = Math.max(s.confidence, s.doubt, s.surprise, s.curiosity);
    if (maxVal === 0) return { text: t.calibrating, color: "text-gray-400" };
    if (maxVal === s.confidence) return { text: t.emotionConf, color: "text-emerald-400" };
    if (maxVal === s.doubt) return { text: t.emotionDoubt, color: "text-amber-400" };
    if (maxVal === s.surprise) return { text: t.emotionSurp, color: "text-rose-400" };
    return { text: t.emotionCuri, color: "text-violet-400" };
  };

  const dominantEmotionData = getDominantEmotionLabel();

  // Highlight border based on the dominant metric
  const getTokenBorderColor = (tokenItem: StepToken) => {
    const s = tokenItem.cognitive_state;
    if (s.surprise > 0.45) return "border-rose-500/40 bg-rose-950/20 text-rose-200";
    if (s.doubt > 0.5) return "border-amber-500/40 bg-amber-950/20 text-amber-200";
    if (s.confidence > 0.8) return "border-emerald-500/40 bg-emerald-950/20 text-emerald-200";
    if (s.curiosity > 0.6) return "border-violet-500/40 bg-violet-950/20 text-violet-200";
    return "border-gray-800 bg-gray-900/30 text-gray-300";
  };

  const getAttentionWeight = (index: number): number => {
    if (hoveredTokenIndex === null) return 0;
    const hToken = tokens[hoveredTokenIndex];
    if (hToken && hToken.attention_weights && hToken.attention_weights[index] !== undefined) {
      return hToken.attention_weights[index];
    }
    return 0;
  };

  // Plotly 3D trajectory data
  const get3DTrace = () => {
    const validTokens = tokens.filter(tokenItem => tokenItem.projection_3d);
    if (validTokens.length === 0) return [];

    const x = validTokens.map(tokenItem => tokenItem.projection_3d![0]);
    const y = validTokens.map(tokenItem => tokenItem.projection_3d![1]);
    const z = validTokens.map(tokenItem => tokenItem.projection_3d![2]);
    
    const textLabel = validTokens.map(tokenItem => {
      const c = tokenItem.cognitive_state;
      return `<b>Token: '${tokenItem.token_str.replace('\n', '\\n')}'</b><br>` +
        `Step: ${tokenItem.step}<br>` +
        `Confidence: ${c.confidence.toFixed(2)}<br>` +
        `Doubt: ${c.doubt.toFixed(2)}<br>` +
        `Surprise: ${c.surprise.toFixed(2)}<br>` +
        `Curiosity: ${c.curiosity.toFixed(2)}`;
    });

    const colors = validTokens.map(tokenItem => tokenItem.step);
    const traces: any[] = [];

    traces.push({
      x, y, z,
      text: textLabel,
      type: 'scatter3d',
      mode: 'lines+markers',
      hoverinfo: 'text',
      line: {
        width: 3.5,
        color: '#2979ff'
      },
      marker: {
        size: 5,
        color: colors,
        colorscale: 'Viridis',
        opacity: 0.9,
        line: {
          color: '#0b0f19',
          width: 1
        }
      },
      name: 'Inference Path'
    });

    return traces;
  };

  const getMetricsTrace = () => {
    const steps = tokens.map(tokenItem => tokenItem.step);
    const confidence = tokens.map(tokenItem => tokenItem.cognitive_state.confidence);
    const doubt = tokens.map(tokenItem => tokenItem.cognitive_state.doubt);
    const surprise = tokens.map(tokenItem => tokenItem.cognitive_state.surprise);
    const curiosity = tokens.map(tokenItem => tokenItem.cognitive_state.curiosity);

    return [
      {
        x: steps,
        y: confidence,
        name: t.chartConfidence,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#00e676', width: 2.5, shape: 'spline' }
      },
      {
        x: steps,
        y: doubt,
        name: t.chartDoubt,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#ff9100', width: 2.5, shape: 'spline' }
      },
      {
        x: steps,
        y: surprise,
        name: t.chartSurprise,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#ff1744', width: 2.5, shape: 'spline' }
      },
      {
        x: steps,
        y: curiosity,
        name: t.chartCuriosity,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#d500f9', width: 2.5, shape: 'spline' }
      }
    ];
  };

  return (
    <div className="min-h-screen bg-[#0b0f19] text-[#f3f4f6] flex flex-col font-sans selection:bg-[#2979ff]/30 selection:text-white">

      {/* TACTICAL HEADER */}
      <header className="border-b border-[#1f2937] bg-[#111827]/85 backdrop-blur-xl py-3 px-6 flex justify-between items-center sticky top-0 z-50">
        <div className="flex items-center space-x-3.5">
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-base font-bold tracking-tight text-white m-0 leading-none">
                {t.title}
              </h1>
              <span className="text-[9px] bg-blue-500/10 text-[#2979ff] border border-blue-500/20 px-1.5 py-0.5 rounded font-mono font-bold uppercase tracking-wider">
                V0.2
              </span>
            </div>
            <span className="text-[10px] text-gray-400 font-mono font-bold tracking-wider uppercase">
              {t.subtitle}
            </span>
          </div>
        </div>

        {/* Live telemetry/settings status indicators */}
        <div className="flex items-center space-x-3">
          {/* Language Selector BUTTONS */}
          <div className="flex border border-[#1f2937] rounded-md overflow-hidden text-[9px] font-mono">
            <button 
              onClick={() => setLang('en')} 
              className={`px-2.5 py-1.5 cursor-pointer font-bold transition-all ${lang === 'en' ? 'bg-[#2979ff] text-white' : 'bg-[#111827] text-gray-500 hover:text-white'}`}
            >
              EN
            </button>
            <button 
              onClick={() => setLang('es')} 
              className={`px-2.5 py-1.5 cursor-pointer font-bold transition-all ${lang === 'es' ? 'bg-[#2979ff] text-white' : 'bg-[#111827] text-gray-500 hover:text-white'}`}
            >
              ES
            </button>
          </div>

          <div className="flex items-center space-x-2 bg-[#111827] border border-[#1f2937] px-3 py-1.5 rounded-md text-xs font-mono">
            <span className={`w-2 h-2 rounded-full ${apiOnline ? 'bg-[#00e676] status-pulse-active' : 'bg-rose-500'}`} />
            <span className="text-gray-300 font-semibold uppercase tracking-wide text-[9px]">
              {t.api}: {apiOnline ? 'Online' : 'Offline'}
            </span>
          </div>

          <button
            onClick={() => setShowScientificGuide(!showScientificGuide)}
            className={`p-2 rounded-md border text-gray-400 hover:text-white transition-all cursor-pointer ${showScientificGuide ? 'bg-[#2979ff]/10 border-blue-500/30 text-white' : 'bg-[#111827] border-[#1f2937] hover:border-gray-700'}`}
            title={t.guide}
          >
            <BookOpen className="w-4 h-4" />
          </button>

          <button
            onClick={checkHealthAndLoad}
            className="p-2 bg-[#111827] border border-[#1f2937] hover:border-gray-700 rounded-md transition-all text-gray-400 hover:text-white cursor-pointer group"
            title={t.refresh}
          >
            <RefreshCw className="w-4 h-4 group-hover:rotate-180 transition-transform duration-500" />
          </button>
        </div>
      </header>

      {/* MAIN LAYOUT */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 box-border">

        {/* LEFT COLUMN: Controls & Emotional Core (4 columns) */}
        <section className="lg:col-span-4 flex flex-col space-y-6">

          {/* SCIENTIFIC CALIBRATION PANEL */}
          <div className="scientific-panel p-5 flex flex-col space-y-4">
            <div className="flex items-center space-x-2 border-b border-[#1f2937] pb-3 mb-1">
              <Sliders className="w-4 h-4 text-[#2979ff]" />
              <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-gray-400 m-0">
                {t.calibration}
              </h2>
            </div>

            {/* Model Selection */}
            <div className="flex flex-col space-y-1.5">
              <label className="text-[10px] font-bold font-mono uppercase text-gray-400 tracking-wider">{t.model}</label>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                disabled={isStreaming}
                className="w-full bg-[#0b0f19] border border-[#1f2937] rounded-md px-3 py-2 text-xs font-mono focus:border-blue-500/80 outline-none text-gray-300 transition-all cursor-pointer disabled:cursor-not-allowed"
              >
                <option value="Qwen/Qwen2.5-0.5B-Instruct">{t.modelRecommended}</option>
                <option value="sshleifer/tiny-gpt2">{t.modelToy}</option>
              </select>
            </div>

            {/* Prompt Input */}
            <div className="flex flex-col space-y-1.5">
              <label className="text-[10px] font-bold font-mono uppercase text-gray-400 tracking-wider">{t.prompt}</label>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                disabled={isStreaming}
                rows={3}
                className="w-full bg-[#0b0f19] border border-[#1f2937] rounded-md px-3 py-2 text-xs font-mono focus:border-blue-500/80 outline-none resize-none text-gray-300 transition-all placeholder-gray-700 disabled:cursor-not-allowed"
                placeholder="Type prompt here..."
              />
            </div>

            {/* Config Sliders */}
            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col space-y-1.5">
                <div className="flex justify-between text-[10px] font-bold font-mono uppercase text-gray-400 tracking-wider">
                  <span>{t.temperature}</span>
                  <span className="text-[#2979ff] font-bold">{temperature.toFixed(2)}</span>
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
                <div className="flex justify-between text-[10px] font-bold font-mono uppercase text-gray-400 tracking-wider">
                  <span>{t.maxTokens}</span>
                  <span className="text-[#2979ff] font-bold">{maxTokens}</span>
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

            {/* Observation Toggle button */}
            <button
              onClick={handleStartScope}
              disabled={isStreaming}
              className="w-full py-2.5 px-4 bg-[#2979ff] hover:bg-blue-600 disabled:bg-[#1f2937] disabled:text-gray-600 text-white font-mono font-bold rounded-md text-xs transition-all duration-200 flex items-center justify-center space-x-2 active:scale-[0.98] cursor-pointer disabled:cursor-not-allowed disabled:transform-none uppercase tracking-wider"
            >
              {isStreaming ? (
                <>
                  <Activity className="w-4 h-4 animate-spin text-white" />
                  <span>{t.scanningBtn}</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>{t.startBtn}</span>
                </>
              )}
            </button>

            {errorMsg && (
              <div className="p-3 bg-rose-950/20 border border-rose-500/20 text-rose-350 text-xs font-mono rounded-md flex items-start space-x-2">
                <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                <span>{errorMsg}</span>
              </div>
            )}
          </div>

          {/* EMERGENT EMOTIONAL CORE (EEC) */}
          <div className="scientific-panel p-5 flex flex-col justify-between flex-1 min-h-[300px]">
            <div className="flex justify-between items-center border-b border-[#1f2937] pb-3">
              <div className="flex items-center space-x-2">
                <Zap className="w-4 h-4 text-[#00e5ff]" />
                <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-gray-400 m-0">
                  {t.emotionalCore}
                </h2>
              </div>
              <span className="text-[8px] bg-blue-500/10 text-[#2979ff] px-2 py-0.5 rounded font-mono font-bold">
                {activeTokenInstance ? `${t.step} ${activeTokenInstance.step}` : t.standby}
              </span>
            </div>

            {/* Mutating Liquid Energy Sphere (EEC Blob) */}
            <div className="my-6 relative w-44 h-44 mx-auto flex items-center justify-center">
              {tokens.length === 0 ? (
                <div className="text-center text-gray-500 text-xs font-mono uppercase tracking-widest max-w-[120px]">
                  {t.waitingSignal}
                </div>
              ) : (
                <>
                  <div 
                    className="blob-core"
                    style={{
                      transform: `scale(${coreScaleRatio})`,
                      transition: 'transform 0.4s cubic-bezier(0.16, 1, 0.3, 1)'
                    }}
                  >
                    {/* Layer 1: Confidence (Emerald Green) */}
                    <div 
                      className="blob-layer blob-layer-1" 
                      style={{
                        backgroundColor: 'var(--confidence)',
                        opacity: confidenceOpacityVal,
                        animationDuration: `${morphSpeedSec * 12}s, ${rotSpeedSec}s`
                      }}
                    />
                    {/* Layer 2: Curiosity (Electric Violet) */}
                    <div 
                      className="blob-layer blob-layer-2" 
                      style={{
                        backgroundColor: 'var(--curiosity)',
                        opacity: curiosityOpacityVal,
                        animationDuration: `${morphSpeedSec * 8}s, ${rotSpeedSec * 0.7}s`
                      }}
                    />
                    {/* Layer 3: Doubt (Amber) */}
                    {activeCognitiveState.doubt > 0.1 && (
                      <div 
                        className="blob-layer blob-layer-3" 
                        style={{
                          backgroundColor: 'var(--doubt)',
                          opacity: doubtOpacityVal,
                          animationDuration: `${morphSpeedSec * 6}s, ${rotSpeedSec * 0.5}s`,
                          transform: 'scale(0.92)'
                        }}
                      />
                    )}
                    {/* Layer 4: Surprise (Crimson) */}
                    {activeCognitiveState.surprise > 0.1 && (
                      <div 
                        className="blob-layer blob-layer-3" 
                        style={{
                          backgroundColor: 'var(--surprise)',
                          opacity: surpriseOpacityVal,
                          animationDuration: `${morphSpeedSec * 4}s, ${rotSpeedSec * 0.35}s`,
                          transform: 'scale(1.08)'
                        }}
                      />
                    )}
                  </div>
                  {/* Instrumentation center overlay */}
                  <div className="absolute w-5 h-5 rounded-full bg-white/20 blur-[1px] border border-white/40" />
                </>
              )}
            </div>

            {/* Cognitive emotional state decoding logs */}
            <div className="border-t border-[#1f2937] pt-4">
              <div className="flex justify-between items-center text-[10px] font-mono text-gray-400">
                <span>{t.dominantEmotion}:</span>
                <span className={`font-bold ${dominantEmotionData.color}`}>
                  {dominantEmotionData.text}
                </span>
              </div>

              {/* Vertical signal spectrum/equalizer bars */}
              <div className="grid grid-cols-4 gap-2 mt-3.5">
                {/* Confidence Bar */}
                <div className="flex flex-col items-center">
                  <div className="h-16 w-3 bg-gray-900 rounded-sm overflow-hidden flex flex-col justify-end border border-gray-800">
                    <div 
                      className="bg-[#00e676] w-full transition-all duration-300"
                      style={{ height: `${activeCognitiveState.confidence * 100}%` }}
                    />
                  </div>
                  <span className="text-[8px] font-mono mt-1.5 text-gray-500">CONF</span>
                  <span className="text-[9px] font-mono font-bold text-[#00e676]">{activeCognitiveState.confidence.toFixed(2)}</span>
                </div>

                {/* Doubt Bar */}
                <div className="flex flex-col items-center">
                  <div className="h-16 w-3 bg-gray-900 rounded-sm overflow-hidden flex flex-col justify-end border border-gray-800">
                    <div 
                      className="bg-[#ff9100] w-full transition-all duration-300"
                      style={{ height: `${activeCognitiveState.doubt * 100}%` }}
                    />
                  </div>
                  <span className="text-[8px] font-mono mt-1.5 text-gray-500">DOUBT</span>
                  <span className="text-[9px] font-mono font-bold text-[#ff9100]">{activeCognitiveState.doubt.toFixed(2)}</span>
                </div>

                {/* Surprise Bar */}
                <div className="flex flex-col items-center">
                  <div className="h-16 w-3 bg-gray-900 rounded-sm overflow-hidden flex flex-col justify-end border border-gray-800">
                    <div 
                      className="bg-[#ff1744] w-full transition-all duration-300"
                      style={{ height: `${activeCognitiveState.surprise * 100}%` }}
                    />
                  </div>
                  <span className="text-[8px] font-mono mt-1.5 text-gray-500">SURP</span>
                  <span className="text-[9px] font-mono font-bold text-[#ff1744]">{activeCognitiveState.surprise.toFixed(2)}</span>
                </div>

                {/* Curiosity Bar */}
                <div className="flex flex-col items-center">
                  <div className="h-16 w-3 bg-gray-900 rounded-sm overflow-hidden flex flex-col justify-end border border-gray-800">
                    <div 
                      className="bg-[#d500f9] w-full transition-all duration-300"
                      style={{ height: `${activeCognitiveState.curiosity * 100}%` }}
                    />
                  </div>
                  <span className="text-[8px] font-mono mt-1.5 text-gray-500">CURI</span>
                  <span className="text-[9px] font-mono font-bold text-[#d500f9]">{activeCognitiveState.curiosity.toFixed(2)}</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* CENTER COLUMN: Neural Terminal & Decisions Inspector (5 columns) */}
        <section className="lg:col-span-5 flex flex-col space-y-6">

          {/* NEURAL FLUX TERMINAL */}
          <div className="scientific-panel p-5 flex flex-col flex-1 min-h-[380px]">
            <div className="flex justify-between items-center border-b border-[#1f2937] pb-3 mb-4">
              <div className="flex items-center space-x-2">
                <TermIcon className="w-4 h-4 text-[#2979ff]" />
                <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-gray-400 m-0">
                  {t.neuralTerminal}
                </h2>
              </div>
              <div className="flex items-center space-x-1.5">
                <span className="text-[8px] text-gray-500 font-mono">{t.hoverTip}</span>
                {isStreaming && (
                  <span className="text-[8px] bg-[#00e676]/10 text-[#00e676] border border-[#00e676]/20 px-2 py-0.5 rounded font-mono font-bold tracking-wider animate-pulse">
                    {t.generatingStatus}
                  </span>
                )}
              </div>
            </div>

            {/* Interactive streaming console window */}
            <div className="flex-1 bg-[#0b0f19] border border-[#1f2937] rounded-md p-4 overflow-y-auto max-h-[300px] font-mono text-sm leading-relaxed flex flex-wrap content-start gap-1.5 selection:bg-[#2979ff]/20 technical-grid technical-grid-fine">
              {tokens.length === 0 ? (
                <div className="w-full text-center text-gray-600 my-auto py-12 text-xs font-mono uppercase tracking-wider">
                  {lang === 'en' ? "Initialize scope or load historical simulation to inspect token stream." : "Inicia la observación o carga una sesión histórica para observar el flujo de tokens."}
                </div>
              ) : (
                tokens.map((tokenItem, idx) => {
                  const attnVal = getAttentionWeight(idx);
                  const isHovered = hoveredTokenIndex === idx;
                  const isSelected = selectedTokenIndex === idx;

                  // Highlight background depending on the attention weight of the token in hover
                  const attnStyle = hoveredTokenIndex !== null && hoveredTokenIndex >= idx
                    ? {
                        backgroundColor: attnVal > 0.015 
                          ? `rgba(0, 229, 255, ${Math.min(0.12 + attnVal * 0.7, 0.75)})` 
                          : 'transparent',
                        borderColor: attnVal > 0.04 ? 'rgba(0, 229, 255, 0.35)' : 'transparent',
                      }
                    : {};

                  return (
                    <span
                      key={idx}
                      style={attnStyle}
                      onClick={() => setSelectedTokenIndex(idx === selectedTokenIndex ? null : idx)}
                      onMouseEnter={() => setHoveredTokenIndex(idx)}
                      onMouseLeave={() => setHoveredTokenIndex(null)}
                      className={`inline-block border px-2 py-0.5 text-xs rounded-sm cursor-pointer transition-all duration-150 ${getTokenBorderColor(tokenItem)} ${
                        isHovered ? 'ring-1 ring-blue-500 scale-[1.03]' : ''
                      } ${isSelected ? 'ring-2 ring-blue-400 font-bold bg-[#2979ff]/10 scale-[1.05]' : ''}`}
                      title={`${t.step} ${tokenItem.step} | Entropy: ${tokenItem.entropy.toFixed(2)}`}
                    >
                      {tokenItem.token_str === ' ' ? '␣' : tokenItem.token_str.replace('\n', '↵\n')}
                    </span>
                  );
                })
              )}
              <div ref={tokenEndRef} />
            </div>

            {/* Interactive synapse connection description */}
            {hoveredTokenIndex !== null && (
              <div className="mt-2.5 text-[9px] font-mono text-[#00e5ff] flex items-center space-x-1 justify-end">
                <ChevronRight className="w-3 h-3 animate-pulse" />
                <span>{t.attentionSynapse} '{tokens[hoveredTokenIndex]?.token_str}'</span>
              </div>
            )}
          </div>

          {/* DECISIONS INSPECTOR (LOGIT ANATOMY) */}
          <div className="scientific-panel p-5 flex flex-col min-h-[220px]">
            <div className="flex justify-between items-center border-b border-[#1f2937] pb-3 mb-3">
              <div className="flex items-center space-x-2">
                <Cpu className="w-4 h-4 text-[#ff9100]" />
                <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-gray-400 m-0">
                  {t.decisionsInspector}
                </h2>
              </div>
              <span className="text-[8px] text-gray-500 font-mono">{t.logitCandidates}</span>
            </div>

            {activeTokenInstance ? (
              <div className="space-y-2.5 font-mono">
                <div className="text-[10px] text-gray-400 flex justify-between items-center mb-1">
                  <span>{t.chosenToken}: <strong className="text-white">'{activeTokenInstance.token_str}'</strong></span>
                  <span>{t.uncertainty}: <strong className="text-[#ff9100]">{activeTokenInstance.entropy.toFixed(2)} bits</strong></span>
                </div>

                <div className="space-y-2">
                  {activeTokenInstance.top_candidates && activeTokenInstance.top_candidates.slice(0, 5).map((cand, idx) => {
                    const pct = cand.probability * 100;
                    const isChosen = cand.token_str === activeTokenInstance.token_str;
                    return (
                      <div key={idx} className="flex flex-col space-y-1">
                        <div className="flex justify-between text-xs items-center">
                          <span className={`px-1.5 py-0.5 rounded border text-[11px] ${
                            isChosen 
                              ? 'bg-emerald-950/30 border-emerald-500/30 text-emerald-400 font-bold' 
                              : 'bg-[#0b0f19] border-gray-800 text-gray-400'
                          }`}>
                            {cand.token_str === ' ' ? '␣ (space)' : cand.token_str === '\n' ? '↵ (newline)' : cand.token_str}
                          </span>
                          <span className={isChosen ? 'text-emerald-400 font-bold' : 'text-gray-400'}>
                            {pct.toFixed(1)}% {isChosen && '✓'}
                          </span>
                        </div>
                        <div className="w-full bg-gray-900 rounded-sm h-1.5 border border-gray-800 overflow-hidden">
                          <div 
                            className={`h-full rounded-sm transition-all duration-300 ${isChosen ? 'bg-[#00e676]' : 'bg-[#2979ff]/60'}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="flex-1 flex items-center justify-center text-gray-650 text-xs font-mono uppercase tracking-wider py-8 text-center">
                {t.inspectTip}
              </div>
            )}
          </div>
        </section>

        {/* RIGHT COLUMN: Plot Graphs & Guides (3 columns) */}
        <section className="lg:col-span-3 flex flex-col space-y-6">

          {/* DIDACTIC NEUROSCIENCE MANUAL */}
          {showScientificGuide && (
            <div className="scientific-panel p-5 border-blue-500/20 bg-blue-950/10 flex flex-col space-y-3.5 animate-dropdown">
              <div className="flex items-center space-x-2 border-b border-blue-500/20 pb-2.5">
                <Info className="w-4 h-4 text-[#2979ff]" />
                <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-blue-300 m-0">
                  {t.manualTitle}
                </h2>
              </div>
              <div className="text-[11px] font-mono space-y-3 text-gray-300 leading-relaxed max-h-[220px] overflow-y-auto pr-1">
                <div>
                  <h4 className="text-emerald-400 font-bold uppercase text-[9px] tracking-wider mb-0.5">{t.manualConf}</h4>
                  <p>{t.manualConfDesc}</p>
                </div>
                <div>
                  <h4 className="text-amber-400 font-bold uppercase text-[9px] tracking-wider mb-0.5">{t.manualDoubt}</h4>
                  <p>{t.manualDoubtDesc}</p>
                </div>
                <div>
                  <h4 className="text-rose-400 font-bold uppercase text-[9px] tracking-wider mb-0.5">{t.manualSurp}</h4>
                  <p>{t.manualSurpDesc}</p>
                </div>
                <div>
                  <h4 className="text-violet-400 font-bold uppercase text-[9px] tracking-wider mb-0.5">{t.manualCuri}</h4>
                  <p>{t.manualCuriDesc}</p>
                </div>
              </div>
            </div>
          )}

          {/* PLOT GEOMETRICAL VISUALIZATION */}
          <div className="scientific-panel p-5 flex flex-col flex-1 min-h-[300px]">
            {/* Visualizer Tabs */}
            <div className="flex justify-between items-center border-b border-[#1f2937] pb-3 mb-4">
              <div className="flex space-x-1.5">
                <button
                  onClick={() => setActivePlotTab('3d')}
                  className={`flex items-center space-x-1 px-2.5 py-1.5 rounded text-[10px] font-mono font-bold uppercase tracking-wider transition-colors cursor-pointer ${
                    activePlotTab === '3d'
                      ? 'bg-[#2979ff] text-white font-bold'
                      : 'bg-[#111827] border border-[#1f2937] text-gray-400 hover:text-white'
                  }`}
                >
                  <Compass className="w-3 h-3" />
                  <span>{t.plot3d}</span>
                </button>
                <button
                  onClick={() => setActivePlotTab('metrics')}
                  className={`flex items-center space-x-1 px-2.5 py-1.5 rounded text-[10px] font-mono font-bold uppercase tracking-wider transition-colors cursor-pointer ${
                    activePlotTab === 'metrics'
                      ? 'bg-[#2979ff] text-white font-bold'
                      : 'bg-[#111827] border border-[#1f2937] text-gray-400 hover:text-white'
                  }`}
                >
                  <TrendingUp className="w-3 h-3" />
                  <span>{t.plot2d}</span>
                </button>
              </div>
              <div className="flex items-center space-x-1 text-[8px] font-mono font-bold text-gray-500 uppercase tracking-wider">
                <Layers className="w-3.5 h-3.5 text-[#00e5ff]" />
                <span>{t.geometry}</span>
              </div>
            </div>

            {/* PLOT AREA */}
            <div className="flex-1 bg-[#0b0f19] border border-[#1f2937] rounded-md overflow-hidden flex flex-col p-0 min-h-[220px]">
              {tokens.length === 0 ? (
                <div className="flex-1 flex items-center justify-center text-gray-650 text-[10px] font-mono uppercase tracking-wider py-8 text-center">
                  {t.plotTip}
                </div>
              ) : activePlotTab === '3d' && get3DTrace().length === 0 ? (
                <div className="flex-1 flex flex-col items-center justify-center text-gray-655 text-xs font-mono uppercase tracking-wider py-8 text-center space-y-2">
                  <Compass className="w-6 h-6 text-[#2979ff]/30 animate-pulse" />
                  <span>{t.plotProjCalc}</span>
                </div>
              ) : activePlotTab === '3d' ? (
                <ErrorBoundary fallbackMessage="WebGL acceleration error in browser. Switch to 2D tab to view curves.">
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
                          showgrid: true,
                          gridcolor: '#1f2937',
                          showline: false,
                          zeroline: false,
                          showticklabels: false,
                          showbackground: false,
                        },
                        yaxis: {
                          title: '',
                          showgrid: true,
                          gridcolor: '#1f2937',
                          showline: false,
                          zeroline: false,
                          showticklabels: false,
                          showbackground: false,
                        },
                        zaxis: {
                          title: '',
                          showgrid: true,
                          gridcolor: '#1f2937',
                          showline: false,
                          zeroline: false,
                          showticklabels: false,
                          showbackground: false,
                        },
                        camera: {
                          eye: { x: 1.4, y: 1.4, z: 1.1 }
                        }
                      }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%', minHeight: '220px' }}
                  />
                </ErrorBoundary>
              ) : (
                <ErrorBoundary fallbackMessage="Error rendering 2D curves.">
                  <Plot
                    data={getMetricsTrace()}
                    layout={{
                      uirevision: selectedSession || 'constant',
                      autosize: true,
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(0,0,0,0)',
                      margin: { l: 30, r: 10, b: 30, t: 10 },
                      legend: { 
                        font: { color: '#f3f4f6', family: 'JetBrains Mono', size: 8 },
                        orientation: 'h',
                        y: -0.2
                      },
                      xaxis: {
                        title: t.chartSteps,
                        gridcolor: '#1f2937',
                        zerolinecolor: '#1f2937',
                        tickfont: { color: '#9ca3af', family: 'JetBrains Mono', size: 8 },
                        titlefont: { color: '#9ca3af', family: 'JetBrains Mono', size: 8 }
                      },
                      yaxis: {
                        title: t.chartValue,
                        range: [0, 1.05],
                        gridcolor: '#1f2937',
                        zerolinecolor: '#1f2937',
                        tickfont: { color: '#9ca3af', family: 'JetBrains Mono', size: 8 },
                        titlefont: { color: '#9ca3af', family: 'JetBrains Mono', size: 8 }
                      }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%', minHeight: '220px' }}
                  />
                </ErrorBoundary>
              )}
            </div>
          </div>

          {/* HISTORICAL SESSIONS */}
          <div className="scientific-panel p-5 flex flex-col max-h-[220px]">
            <div className="flex items-center space-x-2 border-b border-[#1f2937] pb-3 mb-3">
              <History className="w-4 h-4 text-[#2979ff]" />
              <h2 className="text-[10px] font-bold font-mono tracking-wider uppercase text-gray-400 m-0">
                {t.historyLogs}
              </h2>
            </div>

            <div className="overflow-y-auto flex-1 space-y-2 pr-1">
              {sessions.length === 0 ? (
                <div className="text-center text-gray-650 text-xs font-mono py-6">
                  {t.noSessions}
                </div>
              ) : (
                sessions.map((s, idx) => (
                  <div
                    key={idx}
                    onClick={() => handleLoadSession(s.filename)}
                    className={`p-2.5 rounded-md border text-left transition-all duration-200 cursor-pointer ${
                      selectedSession === s.filename
                        ? 'border-blue-500 bg-blue-950/20 shadow-md'
                        : 'border-[#1f2937] hover:border-gray-700 bg-gray-900/10 hover:bg-gray-900/30'
                    }`}
                  >
                    <div className="flex justify-between items-center">
                      <span className="text-[11px] font-bold text-gray-200 truncate max-w-[180px]">
                        {s.prompt}
                      </span>
                      <span className="text-[9px] text-gray-500 font-mono">
                        {new Date(s.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                    <div className="flex justify-between items-center mt-2">
                      <span className="text-[9px] text-[#00e5ff] font-mono bg-blue-500/5 px-1.5 py-0.5 rounded border border-blue-500/10 uppercase">
                        {s.model.split('/').pop()}
                      </span>
                      <span className="text-[9px] text-gray-400 font-mono">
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

      <footer className="border-t border-[#1f2937] py-3 text-center text-gray-500 font-mono text-[9px] uppercase tracking-widest bg-[#111827]">
        {t.footer}
      </footer>
    </div>
  );
}
