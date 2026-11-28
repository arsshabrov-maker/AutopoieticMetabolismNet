# AutopoieticMetabolismNet: 6-Agent Hierarchical Structural Metabolism for Neural Networks
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24623831.svg)](https://doi.org/10.5281/zenodo.24623831)
**AutopoieticMetabolismNet** is a PyTorch research framework introducing **biological structural metabolism** into neural architectures. Instead of relying on static topologies or hand-crafted magnitude pruning heuristics, a base network is dynamically sculpted across **three sequential developmental phases (Macro → Meso → Micro)** by **six specialized controller micro-networks** trained via **Counterfactual Twin Training**.

---

## 💡 Core Architectural Innovations

1. **6-Agent Hierarchical Morphogenesis (`Macro → Meso → Micro`):**
   To prevent interference between large-scale capacity changes and fine-grained synaptic wiring, six learnable controllers operate in three sequential stages (freezing each pair upon stabilization):
   * **Phase 1 — Macro-Scale (`Module Builder` & `Module Destroyer`):** Inserts complete, zero-initialized compact non-linear micro-networks (3–4 unit sub-blocks) into high-error bottleneck regions and prunes redundant blocks.
   * **Phase 2 — Meso-Scale (`Dual-Stream Node Builder` & `Node Destroyer`):** Splits active graph states into a **Grouping Stream** (local cluster behavior) and a **Global Context Stream** (macro homeostasis) to synthesize or prune individual neurons.
   * **Phase 3 — Micro-Scale (`Synapse Builder` & `Synapse Destroyer`):** Refines individual connections and forges targeted long-range skip edges across non-adjacent layers.

2. **User-Controlled Metabolic Rates:**
   The exact percentages of catabolism (pruning) and anabolism (growth) act as external metabolic regulators—allowing users to steer the system toward **model compression** (e.g., 15% pruning / 5% growth) or **capacity expansion** (e.g., 5% pruning / 20% growth).

3. **Counterfactual Twin Training & Rolling Twin Anchor:**
   Discrete structural edits are trained by comparing a surgically modified copy ($F_{\text{mod}}$) against its unmodified reference twin ($F_{\text{anchor}}$) on validation data:
   $$\Delta \mathcal{L} = \mathcal{L}(F_{\text{anchor}}) - \mathcal{L}(F_{\text{mod}})$$
   Whenever $\Delta \mathcal{L} > 0$, the modified network **replaces the previous anchor** ($F_{\text{anchor}} \leftarrow F_{\text{mod}}$) and reinforces the active Builder/Destroyer pair; otherwise, edits are rolled back.

---

## 🏢 Enterprise Application: Periodic "Metabolic Sleep Cycles" for LLMs

Rather than running structural controllers during real-time user inference, **AutopoieticMetabolismNet** is designed as an offline background optimization engine for enterprise open-source LLMs (e.g., *Llama*, *Qwen*, *Mistral*):
* **Domain-Specific Growth:** Expands micro-block depth specifically in layers handling specialized corporate workflows (medicine, law, finance, engineering).
* **Task-Irrelevant Pruning:** Prunes 30–60% of redundant weights in unrelated general-purpose pathways to cut GPU inference costs.
* **Continual Adaptation Without Forgetting:** Integrates new proprietary documents into newly grown micro-blocks while preserving existing capabilities.

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python benchmark_autopoietic.py
```

---
## 📊 Live Prototype Verification (Real-World *Digits 8×8* Dataset)

Executed on GPU (`2.5s` total runtime) starting from a baseline 16-unit MLP anchor:

| Evolutionary Stage | Active Parameters | Validation Loss ↓ | Clean Test Accuracy ↑ |
| :--- | :---: | :---: | :---: |
| **Initial Baseline MLP Anchor** | `2,402` | `0.1983` | `94.67%` |
| Phase 1: Macro-Scale (`Module Builder/Destroyer`) | `2,402` | `0.1983` | `94.67%` |
| **Phase 2: Meso-Scale (Cycle 1 — Dual-Stream Node Agents)** | `2,443` | `0.1531` | `95.11%` |
| **Phase 2: Meso-Scale (Cycle 7 — Rolling Anchor Update)** | **`2,484`** | **`0.1515`** | **`96.00%`** |
| Phase 3: Micro-Scale (`Synapse Builder/Destroyer`) | `2,484` | `0.1515` | `96.00%` |

* **Key Observation:** Adding just `+82` active parameters (`+3.4%`) via the **Dual-Stream Grouped Context Node Builder & Destroyer** reduced validation cross-entropy loss by **23.6%** (`0.1983 -> 0.1515`) and improved clean test accuracy by **`+1.33%`** (`94.67% -> 96.00%`), while the **Rolling Twin Anchor** prevented over-parameterization during Macro and Micro phases.

## 📄 Preprint & Documentation
* Full architectural specification and enterprise roadmap: see [`CONCEPT.md`](./CONCEPT.md).
---

## 📜 Citation

If you use **AutopoieticMetabolismNet** in your research, please cite this preprint:

```bibtex
@software{autopoieticmetabolismnet_2026,
  author       = {Shabrov, Arsenii},
  title        = {AutopoieticMetabolismNet v1.0.0: Initial Release & Preprint},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24623831},
  url          = {https://doi.org}
}
```
