import math
from typing import Dict, Any, List

def compute_cognitive_profile(
    entropy: float,
    surprise: float,
    embedding_drift: float,
    attention_entropy: float,
    sequence_len: int,
    top_candidates: List[Dict[str, Any]],
    max_expected_entropy: float = 6.0,
    max_surprise: float = 1.2,
    max_embedding_drift: float = 0.5
) -> Dict[str, float]:
    """
    Computes compound cognitive states based on raw physical metrics.
    All outputs are normalized in the [0.0, 1.0] range.
    """
    # 1. Confidence Index (Inverse of normalized entropy)
    # Indicates how certain the model is about its top prediction.
    norm_entropy = min(entropy / max_expected_entropy, 1.0)
    confidence = 1.0 - norm_entropy

    # 2. Doubt Index (Normalized uncertainty + token probability competition)
    # Peaks when entropy is high AND the gap between the top two hypotheses is narrow.
    p1 = 0.0
    p2 = 0.0
    if len(top_candidates) >= 1:
        p1 = top_candidates[0].get("probability", 0.0)
    if len(top_candidates) >= 2:
        p2 = top_candidates[1].get("probability", 0.0)
    
    margin = max(p1 - p2, 0.0)
    doubt = (1.0 - margin) * norm_entropy

    # 3. Surprise Index (Normalized transition distance in last-layer latent space)
    # Normalizes the raw cosine distance shift between consecutive generated tokens.
    surprise_idx = min(surprise / max_surprise, 1.0)

    # 4. Curiosity/Exploration Index (Wide context attention + high embedding drift)
    # Measures the exploration of new semantic directions by combining flat attention spreads
    # (high attention entropy) with significant embedding transitions.
    if sequence_len > 1:
        max_attn_entropy = math.log2(sequence_len)
        norm_attn_entropy = min(attention_entropy / max_attn_entropy, 1.0) if max_attn_entropy > 0 else 0.0
    else:
        norm_attn_entropy = 0.0

    norm_drift = min(embedding_drift / max_embedding_drift, 1.0)
    curiosity = norm_attn_entropy * norm_drift

    return {
        "confidence": float(confidence),
        "doubt": float(doubt),
        "surprise": float(surprise_idx),
        "curiosity": float(curiosity)
    }
