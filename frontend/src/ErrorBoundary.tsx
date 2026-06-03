import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children?: ReactNode;
  fallbackMessage?: string;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null
  };

  public static getDerivedStateFromError(error: Error): State {
    // Update state so the next render will show the fallback UI.
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("ErrorBoundary caught an error:", error, errorInfo);
  }

  public render() {
    if (this.state.hasError) {
      return (
        <div className="p-6 bg-slate-900/60 border border-red-500/20 rounded-xl text-center flex flex-col items-center justify-center space-y-3 min-h-[300px]">
          <div className="bg-red-950/30 border border-red-500/20 text-red-400 p-2.5 rounded-full">
            <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" className="w-8 h-8">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
            </svg>
          </div>
          <h3 className="text-sm font-semibold text-slate-200">
            WebGL Visualization Failed
          </h3>
          <p className="text-xs text-slate-400 max-w-md leading-relaxed">
            {this.props.fallbackMessage || 
              "Failed to render the 3D Mindmap Path. This usually occurs when WebGL is disabled or hardware acceleration is not supported by your browser environment."}
          </p>
          <button
            onClick={() => this.setState({ hasError: false, error: null })}
            className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-xs font-semibold rounded-lg transition-colors cursor-pointer text-slate-300"
          >
            Retry Render
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}
