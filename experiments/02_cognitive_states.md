# Experiment 02: Mapping Emergent Cognitive States

**Date:** June 3, 2026  
**Model:** `Qwen/Qwen2.5-0.5B-Instruct`  
**Purpose:** Formulate and calibrate four compound cognitive indices (Confidence, Doubt, Surprise, Curiosity) from raw activation and information metrics.

---

## 📐 Mathematical Formulations

We translate information-theory features into normalized indices bounded between `[0.0, 1.0]`:

### 1. Confidence Index (Certainty)
Measures the predictability of the output trajectory.
$$Confidence = 1.0 - \min\left(\frac{H}{H_{max}}, 1.0\right)$$
*Where $H$ is the current Shannon Entropy, and $H_{max} = 6.0$ (empirical threshold for maximum token entropy).*

### 2. Doubt Index (Internal Dilemma)
Spikes when the model faces high uncertainty ($H$) combined with a highly competitive probability split between the top two candidates.
$$Doubt = (1.0 - (p_1 - p_2)) \times \min\left(\frac{H}{H_{max}}, 1.0\right)$$
*Where $p_1$ and $p_2$ are the probabilities of the first and second candidates. If the difference $p_1 - p_2 \to 0$ and $H \to H_{max}$, then $Doubt \to 1.0$.*

### 3. Surprise Index (State Transition Discontinuity)
Tracks sudden spatial shifts in the final layer's hidden state coordinates.
$$Surprise = \min\left(\frac{1.0 - CosSim(h_t, h_{t-1})}{D_{max}}, 1.0\right)$$
*Where $h_t$ is the final layer activation vector, and $D_{max} = 1.2$ represents the maximum expected spatial drift.*

### 4. Curiosity/Exploration Index (Wide Attention & Embedding Drift)
Measures when the model distributes attention broadly across past history while shifting its input embedding trajectory.
$$Curiosity = \min\left(\frac{H_{attn}}{\log_2(t)}, 1.0\right) \times \min\left(\frac{Drift_{embed}}{Drift_{max}}, 1.0\right)$$
*Where $H_{attn}$ is attention entropy, $t$ is sequence length, $Drift_{embed}$ is token embedding cosine distance, and $Drift_{max} = 0.5$.*

---

## 🔬 Calibration & Empirical Observation

Running a technical prompt on Qwen2.5-0.5B-Instruct reveals distinct cognitive states at different stages of inference:

### Case A: Absolute Certainty (Predictive Flow)
* **Step 5 (`' database'`):**
  ```
  5     | ' database' |    0.00 |   1.00 |  0.00 |  0.18 |   0.00 | ' database' (100.0%)
  ```
  * **Observation:** The model has zero entropy. Confidence is maximum (`1.00`), Doubt is null (`0.00`). Generation flows deterministically.

### Case B: Cognitive Reorientation (New Sentence/Idea)
* **Step 22 (`' It'`):**
  ```
  21    | '.'         |    0.07 |   0.99 |  0.00 |  0.37 |   0.64 |
  22    | ' It'        |    0.43 |   0.93 |  0.00 |  0.68 |   0.68 |
  ```
  * **Observation:** After closing a sentence with `'.'`, the model initiates a new statement (`' It'`). The **Surprise Index jumps to 0.68**, indicating a significant geometric shift in the hidden states of the final layer to align with the new sentence structure.

### Case C: Syntactic Dilemma (Token Competition)
* **Step 29 (`' rows'`):**
  ```
  29    | ' rows'     |    3.82 |   0.36 |  0.61 |  0.38 |   0.62 | ' columns' (20.5%), ' relationships' (17.0%), ' which' (13.0%)
  ```
  * **Observation:** When listing parts of a database schema, several options are equally likely: `'columns'` (20.5%), `'relationships'` (17.0%), `'which'` (13.0%). The narrow probability margins cause **Doubt to spike to 0.61** and **Confidence to drop to 0.36**.

---

## 🛠️ Technical Insights: Activating Attention
To calculate the Curiosity Index, we require the raw attention matrices. By default, Hugging Face models employ hardware-specific optimizations (such as PyTorch's SDPA) that skip materializing attention matrices in memory, returning `None`.
To solve this, we explicitly load the model with:
```python
AutoModelForCausalLM.from_pretrained(..., attn_implementation="eager")
```
This forces eager attention computation, allowing head-by-head, layer-by-layer attention analysis during incremental generation.
