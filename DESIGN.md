---
name: Scientific Observability Console (SOC)
agent_stamp: "frontend-design-verified"
colors:
  primary: "#2979ff" # Precision Electric Blue for operations and vectors
  secondary: "#00e5ff" # Bright Cyan for curiosity and exploration paths
  surface: "#111827" # Technical dark gray-blue (slate-900)
  background: "#0b0f19" # Clean laboratory midnight-blue background
  border: "#1f2937" # Clear dividing lines (gray-800)
  on-surface: "#f3f4f6" # Crisp off-white for data reading (gray-100)
  muted: "#9ca3af" # Explanatory text and units (gray-400)
  
  # Cognitive & Emergent Emotional Palette
  confidence: "#00e676" # Emerald Green (Stable / Resolute / Dominant token)
  doubt: "#ff9100" # Safety Amber (Confused / High entropy competition)
  surprise: "#ff1744" # Crimson Red (Shock / Abrupt trajectory shift)
  curiosity: "#d500f9" # Electric Violet (Exploratory / Broad attention context)
typography:
  headings:
    fontFamily: "'Space Grotesk', sans-serif"
    fontWeight: 600
  body-md:
    fontFamily: "'JetBrains Mono', monospace"
    fontSize: "0.85rem"
    fontWeight: 400
rounded:
  sm: "3px" # Precise technical cuts
  md: "6px" # Standard component containers
  lg: "10px" # Visual dashboards
---

# Scientific Observability Console (SOC) - Emergent Emotional Observatory

## Overview
The core concept of LatentLab is not to simulate emotions using conversation prompts, but rather to **decode and visualize emergent emotional states derived from the actual real-time mathematical dynamics of an LLM**.

The **SOC** interface acts as a "cognitive microscope and decoder". Students, scientists, and developers observe the direct transition from:
`[Raw Mathematical Signals: Entropy, Embedding Drift, and Attention Spread]` ──> `[Signal Integration]` ──> `[Emergent Emotion Derivation]`.

To achieve this, the design focuses on:
1. **The Emergent Emotional Core (EEC)**: A dynamic, central visual widget (animated via fluid SVGs) that morphs in shape, speed, and color in real time based on the model's current mix of Confidence, Doubt, Surprise, and Curiosity.
2. **Signal Traceability**: The layout guides the eye sequentially from raw information metrics to their high-level cognitive interpretations.
3. **Scientific Didactics**: Explains the mathematical underpinnings of neural networks (such as Shannon entropy and hidden state cosine drift) and correlates them to intuitive cognitive concepts (like "Doubt" or "Surprise").

## Colors
- **Background (`#0b0f19`) and Surface (`#111827`)**: A dark laboratory aesthetic where experimental data stands out clearly.
- **Emergent Semantic Channels**:
  - **Confidence (Emerald Green - `#00e676`)**: Peaceful and determined state, where the model has a single dominant next-token prediction.
  - **Doubt (Safety Amber - `#ff9100`)**: Deliberative state, triggered by tight competition between multiple candidate tokens (high entropy).
  - **Surprise (Crimson Red - `#ff1744`)**: Sudden cognitive shift, marked by an abrupt trajectory drift (low cosine similarity) in hidden activations.
  - **Curiosity (Electric Violet - `#d500f9`)**: Exploratory state, characterized by broad attention entropy dispersed across preceding context tokens.

## Typography
- **Headings (Space Grotesk)**: Geometric, high-precision technical font ideal for dashboards and instrument panels.
- **Telemetry & Inspection (JetBrains Mono)**: Monospaced font optimized for scanning token distributions, logits, and raw telemetry logs.

## Components
- **The Emotional Core (EEC)**: An animated, organic visual blob. Its border tension, speed, and scale morph continuously as the 4 emotional signals shift.
- **Interactive Logit Inspector**: A clean logit distribution visualizer exposing alternative candidates evaluated at each step.
- **Attention Synergy Links**: Hoverable text elements that project attention synapses backward onto the generated context.

## Do's and Don'ts
### Do's
- Show the logical cascade from mathematical inputs to emergent emotions.
- Use smooth, organic CSS animations to represent state transitions, maintaining mathematical fidelity on graphs.
- Include tooltips and toggles explaining the theoretical definitions of metrics.

### Don'ts
- Do not use emojis to represent emergent states (which degrades the scientific console aesthetic).
- Avoid erratic flashing animations; transitions must follow the smooth or abrupt mathematical nature of inference.
