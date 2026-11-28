# AutopoieticMetabolismNet v2.0: 6-Agent Hierarchical Structural Metabolism & Periodic Enterprise Model Sculpting

**Author:** Arsenii Shabrov  
**Date:** November 2026  

---

## 1. Core Concept: Hierarchical Structural Metabolism

Conventional neural architectures remain structurally frozen after initialization, while standard fine-tuning or LoRA methods only adjust parameter values inside a fixed, generic topology.

**AutopoieticMetabolismNet v2.0** introduces a **6-agent, 3-phase hierarchical morphogenesis engine** inspired by biological autopoiesis and liquid neural adaptation. Instead of modifying all structural scales simultaneously—which causes interference between macro-level capacity and micro-level connections—the system evolves a base network sequentially from **Macro** to **Meso** to **Micro** scales, governed by user-defined metabolic turnover rates ($K_{\text{destroy}}\%$ and $K_{\text{build}}\%$) and a **Rolling Twin Anchor**.

---

## 2. The Six Specialized Controller Micro-Networks

### Phase 1: Macro-Scale Controllers (Sub-Network / Module Level)
1. **Sub-Network Catabolist (`Module Destroyer`):**
   * *Inputs:* Aggregated functional activity, redundancy score, and downstream error sensitivity of each multi-neuron sub-block.
   * *Action:* Identifies over-parameterized or low-utility sub-blocks and prunes the top $K_{\text{del\_mod}}\%$ modules.
2. **Sub-Network Anabolist (`Module Builder`):**
   * *Inputs:* Dual-stream representation combining functional group clustering with global network context.
   * *Action:* Detects high-error capacity bottlenecks and inserts complete, compact **3–4 unit non-linear micro-networks** into the top $K_{\text{add\_mod}}\%$ bottleneck regions.

### Phase 2: Meso-Scale Controllers (Individual Neuron Level)
*(Activated after Phase 1 stabilizes and is frozen)*
3. **Neuron Catabolist (`Node Destroyer`):**
   * *Inputs:* Aggregated incoming signal flow and outgoing activation profile $(\text{InFlow}_j, h_j)$.
   * *Action:* Prunes dead, collinear, or noise-generating individual units according to $K_{\text{del\_node}}\%$.
4. **Dual-Stream Neuron Anabolist (`Grouped Context Node Builder`):**
   * *Inputs:* Active edge graph and source neuron states split into a **Grouping Stream** (local cluster dynamics) and a **Global Context Stream** (macro homeostasis).
   * *Action:* Evaluates group-level capacity deficits and synthesizes new individual neurons inside the top $K_{\text{add\_node}}\%$ overloaded groups.

### Phase 3: Micro-Scale Controllers (Synaptic Edge Level)
*(Activated after Phase 2 stabilizes and is frozen)*
5. **Edge Catabolist (`Synapse Destroyer`):**
   * *Inputs:* Connected neuron states and synaptic weight $(h_i, h_j, w_{ij})$.
   * *Action:* Removes redundant or noise-amplifying connections ($K_{\text{del\_edge}}\%$).
6. **Edge Anabolist (`Synapse Builder`):**
   * *Inputs:* Unconnected neuron pairs $(h_i, h_j)$ and their topological layer distance.
   * *Action:* Forges targeted short- and long-range skip connections ($K_{\text{add\_edge}}\%$) to refine information flow.

---

## 3. Training & Evolution Protocol: Rolling Twin Anchor

To train all six discrete structural controllers without gradient collapse and enable unbounded improvement beyond the initial baseline:

1. **Initial Anchor:** The unmodified starting architecture (e.g., a standard MLP or pre-trained backbone) is stored as the initial reference twin $F_{\text{anchor}}$.
2. **Sequential Phase Execution:**
   * **Stage 1 (Macro):** `Module Builder` and `Module Destroyer` alternate for $T_1$ cycles, then freeze.
   * **Stage 2 (Meso):** `Node Builder` and `Node Destroyer` alternate for $T_2$ cycles, then freeze.
   * **Stage 3 (Micro):** `Edge Builder` and `Edge Destroyer` alternate for $T_3$ cycles, then freeze.
3. **Counterfactual Evaluation & Ratchet Update:**
   * On each cycle, the modified twin $F_{\text{mod}}$ is evaluated against the current anchor $F_{\text{anchor}}$ on validation data:
     $$\Delta \mathcal{L} = \mathcal{L}(F_{\text{anchor}}) - \mathcal{L}(F_{\text{mod}})$$
   * **Ratchet Promotion:** Whenever $\Delta \mathcal{L} > 0$, the modified network **replaces the previous anchor** ($F_{\text{anchor}} \leftarrow F_{\text{mod}}$), and the active Builder/Destroyer pair receives positive reinforcement.
   * **Rollback:** Whenever $\Delta \mathcal{L} \le 0$, the edit is discarded, $F_{\text{anchor}}$ is preserved, and the controllers are penalized.
4. **Tournament Selection:** Multiple candidate controller pairs are evaluated across evolutionary runs, retaining only the highest-performing controllers for deployment.

---

## 4. Commercial Application: Periodic Structural Sculpting for Enterprise LLMs

### The Enterprise AI Bottleneck
Organizations adopting open-source Large Language Models (e.g., *Llama*, *Qwen*, *Mistral*) face a structural dilemma: standard fine-tuning and LoRA adapt weights inside a rigid, one-size-fits-all architecture. Large models incur prohibitive GPU inference costs, while smaller models lack representational depth in specialized domains (medicine, law, quantitative finance, engineering).

### The Solution: Offline "Metabolic Sleep Cycles"
Rather than running structural controllers during real-time user inference—which would add latency—**AutopoieticMetabolismNet** operates as a **periodic background optimization service** (analogous to biological sleep consolidation and liquid neural adaptation):

1. **Domain-Specific Growth (Anabolism):** On proprietary enterprise workflows, `Module Builders` and `Node Builders` expand representational depth specifically in layers handling specialized domain logic and terminology.
2. **Task-Irrelevant Pruning (Catabolism):** In layers encoding irrelevant general-purpose knowledge, `Catabolists` prune 30–60% of redundant weights and units.
3. **Competitive Advantage:**
   * **Lower Inference TCO:** Produces a bespoke, hardware-efficient topology tailored to the company's exact workload.
   * **Outperforming Generic Open-Source Baselines:** Achieves higher domain accuracy than off-the-shelf models of equivalent parameter count used by competitors.
   * **Continual Adaptation Without Forgetting:** Periodic metabolic cycles integrate new corporate data into newly grown micro-blocks without overwriting core capabilities.
