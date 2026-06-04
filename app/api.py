import os
import json
import time
import asyncio
from datetime import datetime
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from app.engine import LatentEngine
from app.metrics import calculate_entropy, analyze_attention_distribution, extract_top_k, calculate_cosine_similarity
from app.cognitive import compute_cognitive_profile
from app.projections import LatentProjector

app = FastAPI(
    title="LatentLab Cognitive API",
    description="Real-time LLM cognitive dynamics & latent space trajectories server."
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache loaded models in memory to avoid redundant disk I/O
_engine_cache = {}

def get_engine(model_name: str) -> LatentEngine:
    if model_name not in _engine_cache:
        _engine_cache[model_name] = LatentEngine(model_name=model_name)
    return _engine_cache[model_name]

@app.get("/api/models")
def list_models():
    """Returns available models."""
    return {"models": ["Qwen/Qwen2.5-0.5B-Instruct", "sshleifer/tiny-gpt2"]}

@app.get("/api/sessions")
def list_sessions():
    """Lists completed sessions inside storage/ directory."""
    storage_dir = "storage"
    if not os.path.exists(storage_dir):
        return {"sessions": []}
    
    sessions = []
    for f in os.listdir(storage_dir):
        if f.endswith(".json"):
            path = os.path.join(storage_dir, f)
            try:
                with open(path, "r", encoding="utf-8") as file:
                    data = json.load(file)
                    metadata = data.get("metadata", {})
                    sessions.append({
                        "filename": f,
                        "timestamp": metadata.get("timestamp"),
                        "model": metadata.get("model"),
                        "prompt": metadata.get("prompt"),
                        "tokens_generated": metadata.get("tokens_generated"),
                        "full_text": data.get("full_text", "")[:120] + "..."
                    })
            except Exception:
                continue
    # Sort sessions by timestamp descending
    sessions.sort(key=lambda x: x.get("timestamp") or "", reverse=True)
    return {"sessions": sessions}

@app.get("/api/sessions/{filename}")
def get_session(filename: str):
    """Retrieves full details of a saved session."""
    path = os.path.join("storage", filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stream")
def stream_observability(
    prompt: str = Query(..., description="Prompt input"),
    temperature: float = Query(0.7, description="Generation temperature"),
    max_tokens: int = Query(50, description="Max tokens to generate"),
    model_name: str = Query("Qwen/Qwen2.5-0.5B-Instruct", description="Model name"),
    top_k: int = Query(50, description="Top-K candidates")
):
    """
    Streams generated tokens and cognitive observability metrics in real-time.
    Calculates final PCA coordinates and saves session log on completion.
    """
    async def event_generator():
        try:
            engine = get_engine(model_name)
            engine.load_model()
        except Exception as e:
            yield {"event": "error", "data": json.dumps({"error": f"Model loading failed: {str(e)}"})}
            return

        steps_log = []
        hidden_states_history = []
        full_generated_text = ""
        previous_hidden = None
        previous_embedding = None
        
        start_time = time.time()
        
        try:
            generation_stream = engine.generate_with_observability(
                prompt=prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k
            )
            
            for data in generation_stream:
                step = data["step"]
                token_str = data["token_str"]
                probs = data["probabilities"]
                hidden = data["last_hidden_state"]
                embedding = data["embedding_state"]
                seq_len = data["sequence_len"]
                prompt_len = data["prompt_len"]
                raw_attns = data["raw_attentions"]
                
                hidden_states_history.append(hidden)
                full_generated_text += token_str
                
                ent_val = calculate_entropy(probs)
                
                surprise_val = 0.0
                if previous_hidden is not None:
                    surprise_val = 1.0 - calculate_cosine_similarity(hidden, previous_hidden)
                    
                embedding_drift = 0.0
                if previous_embedding is not None:
                    embedding_drift = 1.0 - calculate_cosine_similarity(embedding, previous_embedding)
                    
                attn_data = analyze_attention_distribution(raw_attns, seq_len, prompt_len)
                top_candidates = extract_top_k(probs, engine.tokenizer, k=5)
                
                cog_profile = compute_cognitive_profile(
                    entropy=ent_val,
                    surprise=surprise_val,
                    embedding_drift=embedding_drift,
                    attention_entropy=attn_data["attention_entropy"],
                    sequence_len=seq_len,
                    top_candidates=top_candidates
                )
                
                step_stats = {
                    "step": step,
                    "token_str": token_str,
                    "entropy": ent_val,
                    "cognitive_state": cog_profile,
                    "top_candidates": [
                        {"token_str": c["token_str"], "probability": c["probability"]}
                        for c in top_candidates
                    ],
                    "attention_weights": attn_data["attention_weights"]
                }
                steps_log.append(step_stats)
                
                previous_hidden = hidden
                previous_embedding = embedding
                
                yield {
                    "event": "token",
                    "data": json.dumps(step_stats)
                }
                
                # Micro-sleep to yield control to event loop for SSE flush
                await asyncio.sleep(0.01)
                
            # Post-processing: PCA coordinates
            elapsed_time = time.time() - start_time
            speed = len(steps_log) / elapsed_time if elapsed_time > 0 else 0
            
            coords_2d = []
            coords_3d = []
            if len(hidden_states_history) > 0:
                try:
                    projector = LatentProjector(hidden_states_history)
                    proj_2d_arr = projector.project_2d()
                    proj_3d_arr = projector.project_3d()
                    coords_2d = proj_2d_arr.tolist()
                    coords_3d = proj_3d_arr.tolist()
                    
                    for i, step_stats in enumerate(steps_log):
                        step_stats["projection_2d"] = coords_2d[i]
                        step_stats["projection_3d"] = coords_3d[i]
                except Exception as ex:
                    print(f"Failed to compute projections: {ex}")
            
            os.makedirs("storage", exist_ok=True)
            session_data = {
                "metadata": {
                    "model": model_name,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_k": top_k,
                    "timestamp": datetime.now().isoformat(),
                    "elapsed_seconds": elapsed_time,
                    "tokens_generated": len(steps_log),
                    "speed_tps": speed
                },
                "full_text": full_generated_text,
                "steps": steps_log
            }
            
            filename = f"storage/session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)
                
            yield {
                "event": "complete",
                "data": json.dumps({
                    "full_text": full_generated_text,
                    "filename": filename,
                    "elapsed_seconds": elapsed_time,
                    "speed_tps": speed,
                    "projection_2d": coords_2d,
                    "projection_3d": coords_3d
                })
            }
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            yield {"event": "error", "data": json.dumps({"error": str(e)})}

    return EventSourceResponse(event_generator())
