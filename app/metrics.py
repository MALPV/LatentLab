import numpy as np
from scipy.stats import entropy
from typing import Dict, Any, List, Tuple, Optional

def calculate_entropy(probabilities: np.ndarray) -> float:
    """
    Computes Shannon Entropy of a probability distribution in base 2.
    Entropy measures prediction uncertainty: 
    - High entropy: many competitive options (high uncertainty).
    - Low entropy: single dominant option (high certainty).
    """
    # Clip to avoid division by zero or log of zero issues
    probs_clean = np.clip(probabilities, 1e-12, 1.0)
    # Re-normalize to ensure sum is exactly 1.0
    probs_clean = probs_clean / np.sum(probs_clean)
    return float(entropy(probs_clean, base=2))

def extract_top_k(
    probabilities: np.ndarray, 
    tokenizer: Any, 
    k: int = 5
) -> List[Dict[str, Any]]:
    """
    Extracts the Top-K tokens with the highest probabilities,
    decoding their text representation and matching their index.
    """
    top_indices = np.argsort(probabilities)[-k:][::-1]
    top_k_data = []
    
    for idx in top_indices:
        token_str = tokenizer.decode([int(idx)])
        prob = float(probabilities[idx])
        top_k_data.append({
            "token_id": int(idx),
            "token_str": token_str,
            "probability": prob
        })
    return top_k_data

def calculate_cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Computes the cosine similarity between two high-dimensional vectors.
    Returns value between -1.0 and 1.0.
    Used to track trajectory changes (surprise/drift) in latent space.
    """
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))

def analyze_attention_distribution(
    raw_attentions: Optional[Tuple[np.ndarray, ...]], 
    sequence_len: int,
    prompt_len: int
) -> Dict[str, Any]:
    """
    Processes the raw multi-head multi-layer attention matrices.
    Returns:
    - mean_attention_on_history: Average attention weight distributed across preceding tokens.
    - attention_entropy: Shannon entropy of the attention distribution (flat focus vs sharp focus).
    """
    # Safe check if attentions are missing entirely
    if raw_attentions is None or len(raw_attentions) == 0 or raw_attentions[0] is None:
        return {
            "attention_weights": [0.0] * sequence_len,
            "attention_entropy": 0.0,
            "prompt_attention_sum": 0.0,
            "generation_attention_sum": 0.0
        }

    # Raw attentions is a tuple of layers: each with shape (batch, num_heads, seq_len, seq_len)
    num_layers = len(raw_attentions)
    
    # We analyze the attention weights of the VERY LAST generated token (index sequence_len - 1)
    # relative to all preceding tokens (indices 0 to sequence_len - 1).
    # We aggregate attention across all layers and heads.
    
    # List to store the accumulated attention weights for the last token across layers
    accumulated_attn = np.zeros(sequence_len)
    
    total_heads = 0
    for layer in raw_attentions:
        # Convert PyTorch tensor to numpy if it isn't already
        layer_np = layer.cpu().float().numpy() if hasattr(layer, 'cpu') else layer
        # shape: (1, num_heads, seq_len, seq_len)
        num_heads = layer_np.shape[1]
        total_heads += num_heads
        
        # Select the attention of the last token: shape (num_heads, seq_len_key)
        last_token_attn = layer_np[0, :, -1, :] 
        # Sum across heads for this layer: shape (seq_len_key,)
        heads_sum = np.sum(last_token_attn, axis=0)
        
        # Safely align different sequence lengths due to caching/padding differences
        key_len = heads_sum.shape[0]
        if key_len == sequence_len:
            accumulated_attn += heads_sum
        elif key_len < sequence_len:
            accumulated_attn[:key_len] += heads_sum
        else:
            accumulated_attn += heads_sum[:sequence_len]

    # Average the weights across all heads and layers
    avg_attention = accumulated_attn / total_heads
    
    # Calculate entropy of attention distribution to measure focus width
    attn_entropy = float(entropy(np.clip(avg_attention, 1e-12, 1.0), base=2))
    
    return {
        "attention_weights": avg_attention.tolist(),
        "attention_entropy": attn_entropy,
        # Ratio of attention allocated to prompt vs newly generated tokens
        "prompt_attention_sum": float(np.sum(avg_attention[:prompt_len])),
        "generation_attention_sum": float(np.sum(avg_attention[prompt_len:]))
    }
