import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Generator, Dict, Any, Optional

class LatentEngine:
    """
    Engine responsible for loading the LLM local model and running inference
    while extracting internal activations (logits, hidden states, attention matrices).
    """
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self.model: Optional[AutoModelForCausalLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.device = self._detect_device()

    def _detect_device(self) -> str:
        """Detect the best available hardware accelerator or respect environment settings."""
        env_device = os.getenv("DEVICE", "auto").lower()
        if env_device != "auto":
            return env_device
            
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def load_model(self) -> None:
        """Lazy load the model and tokenizer to device."""
        if self.model is not None and self.tokenizer is not None:
            return

        hf_token = os.getenv("HF_TOKEN")
        if hf_token == "":
            hf_token = None

        print(f"Loading tokenizer for {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            token=hf_token
        )
        
        print(f"Loading model {self.model_name} on device: {self.device}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            device_map=None,  # Explicitly load to self.device
            attn_implementation="eager",  # Force eager attention to extract attention weights matrices
            token=hf_token
        ).to(self.device)
        self.model.eval()
        print("Model loaded successfully.")

    @torch.no_grad()
    def generate_with_observability(
        self, 
        prompt: str, 
        max_new_tokens: int = 150,
        temperature: float = 0.7,
        top_k: int = 50
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Runs autoregressive inference step-by-step.
        Yields a dictionary containing the generated token, text, logits,
        hidden states, and attention weights for each generation step.
        """
        self.load_model()
        assert self.model is not None and self.tokenizer is not None

        # Build chat format structure if supported by the model
        try:
            messages = [{"role": "user", "content": prompt}]
            text_prompt = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        except Exception:
            text_prompt = prompt
        
        inputs = self.tokenizer(text_prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        
        # Keep track of the original prompt length to only measure new tokens
        prompt_len = input_ids.shape[1]
        
        eos_token_id = self.tokenizer.eos_token_id

        for step in range(max_new_tokens):
            # Forward pass: request hidden states and attentions
            outputs = self.model(
                input_ids=input_ids,
                output_hidden_states=True,
                output_attentions=True,
                return_dict=True
            )
            
            # Extract logits for the last token position
            next_token_logits = outputs.logits[0, -1, :]
            
            # Apply temperature scaling if needed
            if temperature > 0:
                scaled_logits = next_token_logits / temperature
                probs = torch.softmax(scaled_logits, dim=-1)
                
                # Top-k filtering
                if top_k > 0:
                    top_values, top_indices = torch.topk(probs, top_k)
                    # Re-normalize top-k probabilities
                    probs = torch.zeros_like(probs)
                    probs.scatter_(0, top_indices, top_values / top_values.sum())
                    
                # Sample from the distribution
                next_token_id = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy selection
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                probs = torch.softmax(next_token_logits, dim=-1)

            # Append generated token to input_ids for next autoregressive step
            input_ids = torch.cat([input_ids, next_token_id.unsqueeze(0)], dim=-1)
            
            token_id_val = next_token_id.item()
            token_str = self.tokenizer.decode([token_id_val])

            # Extract internal signals:
            # - hidden_states: tuple of tensors (one per layer, including embedding layer)
            #   Each layer has shape: [batch, sequence_length, hidden_dimension]
            # - attentions: tuple of tensors (one per layer)
            #   Each layer has shape: [batch, num_heads, sequence_length, sequence_length]
            
            # We focus on the last layer's representation for the last generated token
            last_hidden_state_all_seq = outputs.hidden_states[-1][0]  # shape: [sequence_length, hidden_dim]
            last_token_hidden = last_hidden_state_all_seq[-1, :]      # shape: [hidden_dim]
            
            # Also extract the embedding layer representation to trace conceptual drift
            embedding_hidden = outputs.hidden_states[0][0][-1, :]
            
            # Prepare data package to yield
            yield {
                "step": step,
                "token_id": token_id_val,
                "token_str": token_str,
                "logits": next_token_logits.cpu().float().numpy(),
                "probabilities": probs.cpu().float().numpy(),
                "last_hidden_state": last_token_hidden.cpu().float().numpy(),
                "embedding_state": embedding_hidden.cpu().float().numpy(),
                # Attention metrics can be dense, we send raw details to helper methods later
                "raw_attentions": outputs.attentions,
                "sequence_len": input_ids.shape[1],
                "prompt_len": prompt_len
            }

            if token_id_val == eos_token_id:
                break
