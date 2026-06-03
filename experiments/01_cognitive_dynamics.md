# Experiment 01: Cognitive Dynamics in Auto-Regressive Generation

**Date:** June 3, 2026  
**Model:** `Qwen/Qwen2.5-0.5B-Instruct`  
**Purpose:** Explore and map the mathematical behavior of Shannon Entropy (predictive uncertainty) and Space Surprise (geometric changes in hidden activations) across three distinct generation regimes.

---

## 📊 Summary of Cognitive Regimes

Through empirical testing, we mapped three archetypes of LLM information processing:

| Cognitive Regime | Entropy Profile | Surprise Profile | Mathematical Origin |
| :--- | :--- | :--- | :--- |
| **1. Technical Logic** | Deep syntactic valleys (near 0.0) with localized decision spikes. | Low and stable, peaking only at structural Markdown switches. | High probability mass concentrated on single logical next-tokens. |
| **2. Hallucination / Caos** | Sustained critical entropy (> 4.5). | Volatile surprise spikes in consecutive tokens. | Sampling from a low-probability tail on high-entropy states, which permanently corrupts the context window. |
| **3. Poetic Flow** | High, sustained entropy (2.0 - 4.0). | Remarkably low and continuous (< 0.35). | Rich vocabulary choices (multiple viable synonyms) bound within a highly cohesive emotional/semantic vector space. |

---

## 🔬 Empirical Data & Analyses

### Run 1: The Technical Path (Logical Reasoning)
**Prompt:** *"Explain the core difference between a database and a spreadsheet."*  
**Parameters:** `Temp = 0.7, Top-K = 50`

```
6     | ' core'         |  0.97 █░░░░░░░               | 0.177     | ' core' (82.8%), ' key' (11.4%), ' differences' (2.5%)
7     | ' differen…'    |  0.99 █░░░░░░░               | 0.155     | ' differences' (58.1%), ' difference' (41.8%), ' distinction' (0.0%)
8     | ' between'      |  0.04 ░░░░░░░░               | 0.490     | ' between' (99.7%), ' in' (0.2%), ' and' (0.1%)
...
15    | '1'             |  1.65 ██░░░░░░               | 0.863     | '1' (51.9%), '###' (35.1%), '**' (9.0%) 
16    | '.'             |  0.00 ░░░░░░░░               | 0.746     | '.' (100.0%), ').' (0.0%), ')' (0.0%)   
```

* **Observation:** The transition from prose into a list (Steps 15-16) causes an immediate **Surprise Spike (0.863)** because the latent space must align its coordinates for list generation. Syntactic helpers like `' between'` (99.7% certainty) drop entropy to near zero.

---

### Run 2: The Hallucination Spiral (Context Pollution)
**Prompt:** *"Explain the core difference between a database and a spreadsheet."*  
**Parameters:** *High temperature deviation*

```
21    | 'An'            |  3.07 ███░░░░░               | 0.722     | 'A' (39.8%), '-' (25.3%), '1' (11.0%)   
22    | ' **'           |  5.11 █████░░░               | 0.896     | ' database' (10.1%), ' Database' (9.1%), ' **' (7.3%)
23    | 'database'      |  4.87 █████░░░               | 0.718     | 'Database' (14.6%), 'database' (14.1%), 'SQL' (6.1%)
...
28    | 'Directory'     |  3.65 ████░░░░               | 0.774     | 'data' (28.0%), 'Data' (28.0%), 'Database' (5.9%)
29    | ' Online'       |  3.42 ███░░░░░               | 0.865     | ' of' (44.0%), '"' (15.7%), ' and' (4.5%)
```

* **Observation:** In Step 22, the model faced massive uncertainty (Entropy = **5.11**, the highest token having only 10.1% probability). Due to temperature sampling, it selected a low-probability token (`' **'`). 
* **The Cascading Effect:** This bad choice immediately corrupted the local generation context. Consequently, the entropy of the subsequent steps (`database`, `Directory`, `Online`) remained extremely high and volatile, leading to an irreversible semantic drift (hallucination).

---

### Run 3: The Poetic Path (Emotional Cohesion)
**Prompt:** *"Write a romantic poem about a broken GPU."*  
**Parameters:** `Temp = 0.7, Top-K = 50`

```
2     | ' depths'       |  2.61 ███░░░░░               | 0.237     | ' depths' (50.6%), ' heart' (19.8%), ' quiet' (7.3%)
...
5     | ' dark'         |  3.86 ████░░░░               | 0.140     | ' void' (23.9%), ' night' (17.5%), ' digital' (13.2%)
...
10    | ' heart'        |  2.98 ███░░░░░               | 0.245     | ' heart' (34.7%), ' fate' (25.0%), ' soul' (13.0%)
```

* **Observation:** Notice how entropy stays consistently high (e.g. **3.86** for `dark` since `void` and `night` are competitive options). However, the spatial surprise is incredibly low (e.g., **0.140** for `dark`, **0.245** for `heart`). 
* **Explanation:** In poetry, the search path is semantically open-ended (high entropy/diversity), but the hidden states remain bound to a tight emotional neighborhood (melancholy, decay, machines), preserving geometric smoothness (low surprise).

---

## 💡 Key Takeaway
We can represent LLM state stability as a vector trajectory. When entropy is low, the trajectory is narrow and predictable. When entropy is high and temperature is non-zero, the trajectory branches out. If the branch selected is too distant from the logical manifold, the model falls into a chaotic basin of attraction (hallucination).
