# Stage 0 Literature Synthesis — Candidate 1: Metabolically-Gated Dendritic–Astrocyte Dual-Substrate Network

> **Top-Line Summary:** A 3-track primary-source audit (2023–2026) confirms **no exact overlap** in AI literature: current work is fractured into plasticity-only resets (CBP/ReDo), static or oracle-gated dendritic networks (dANN/Numenta), and SNN-only or static astrocyte models (AGMP/Astrocyte-DAM). To pass hardware and Anti-Metaphor standards on GPUs, Candidate 1 must enforce **branch/low-rank-level metabolic states ($O(B)$/$O(R)$ instead of per-synapse $O(|\theta|)$)**, **batched dense dendritic GEMMs** (no unstructured masks), **zero Task-ID oracles**, and **dual-axis evaluation** (plasticity + replay-free Class-IL retention).

---

## 1. Track 1 — Primary Biomedical Mechanisms (2023–2026)

### 1.1 Astrocyte $\text{Ca}^{2+}$ Signaling, Metabolic Gating & Synaptic Caching (Gap #1)
- **Experimentally Proven:**
  - **ANLS / Glycogen–Lactate Plasticity Gating:** Marty-Lombardi et al. (*Nature Metabolism* 2024, [10.1038/s42255-024-01001-2](https://doi.org/10.1038/s42255-024-01001-2), PMID `38443722`) show astrocytic glycogen breakdown and lactate shuttling via MCTs actively fuel sustained neuronal plasticity; L-lactate also acts as an NMDA/GPR81 plasticity signal.
  - **Multiday Astrocytic Ensembles:** Dewa et al. (*Nature* 2025, [10.1038/s41586-025-09619-2](https://doi.org/10.1038/s41586-025-09619-2)) prove emotionally salient recall recruits delayed, coordinated multiday astrocytic *Fos* traces that stabilize long-term memory alongside neuronal engrams.
  - **Microdomain $\text{Ca}^{2+}$ & Slow Temporal Integration:** Cahill et al. (*Nature* 2024, [10.1038/s41586-024-07311-5](https://doi.org/10.1038/s41586-024-07311-5)) show cortical astrocytes encode local neurotransmitter hotspots via $\text{Ca}^{2+}$ microdomains; Rupprecht et al. (*Nature Neuroscience* 2024, [10.1038/s41593-024-01612-8](https://doi.org/10.1038/s41593-024-01612-8)) show centripetal slow integration gated by locus coeruleus noradrenaline.
  - **Purinergic / Adenosine Gating:** Dang et al. (*Nature Communications* 2024, [10.1038/s41467-024-52974-3](https://doi.org/10.1038/s41467-024-52974-3)) show astrocyte-derived ATP/adenosine signaling directly gates LTP/LTD switching and social memory.
- **Computational / Theoretical Theory:**
  - **Synaptic Caching:** Li & van Rossum (*eLife* 2020, [10.7554/eLife.50804](https://doi.org/10.7554/eLife.50804), PMID `32053100`) and van Rossum & Pache (*PLOS Comput. Biol.* 2024, [10.1371/journal.pcbi.1012553](https://doi.org/10.1371/journal.pcbi.1012553)) formulate storing transient updates in metabolically cheap labile states and consolidating only persistent updates into costly stable weights.

### 1.2 Active Dendrites, Compartmentalized Plasticity & DNTs (Gap #3)
- **Compartmentalized Branch Allocation (Proven):** Sehgal, Poirazi, Silva et al. (*Nature Neuroscience* 2025, [10.1038/s41593-025-01876-8](https://doi.org/10.1038/s41593-025-01876-8), PMID `39962274`) show branch-specific dendritic plasticity links temporally proximate contextual memories while separating distant ones.
- **Dendritic Nanotubes — DNTs (Proven Structure, Open Function):** Chang, Kwon et al. (*Science* Oct 2025, [10.1126/science.adr7403](https://doi.org/10.1126/science.adr7403), PMID `41037599`) discover ~3 $\mu$m actin-rich closed-end dendrite-to-dendrite bridges mediating $\text{Ca}^{2+}$ and small-molecule/$\text{A}\beta$ transport. **Epistemic caveat:** Their computational role in healthy credit assignment remains unproven; therefore **DNTs are intentionally omitted from Candidate 1 v1** to preserve minimalism without loss.

### 1.3 Dual-Substrate / Intracellular Molecular Persistence (Gap #4)
- **Theoretical Partition:** Gershman (*BioSystems* 2023, [10.1016/j.biosystems.2022.104825](https://doi.org/10.1016/j.biosystems.2022.104825)) proposes separating intracellular molecular memory (generative model / facts) from synaptic weights (amortized inference).
- **Proven Molecular Anchor:** Tsokas, Sacktor et al. (*Science Advances* 2024, [10.1126/sciadv.adl0030](https://doi.org/10.1126/sciadv.adl0030)) prove **KIBRA–$\text{PKM}\zeta$** complexes maintain remote memory persistence; disrupting KIBRA–$\text{PKM}\zeta$ selectively erases established remote memories without impairing baseline synaptic transmission or new learning.

### 1.4 Candidate Falsifiable Biological Anchors (for Stage 5)
- **Astrocyte microdomain vs. global $\text{Ca}^{2+}$ ($IP_3R_2$ KO):** Global somatic $IP_3R_2$ KO often spares baseline LTP, whereas local microdomain $\text{Ca}^{2+}$ tracks synaptic hotspots $\rightarrow$ falsifies scalar global gating in favor of **compartment/domain-level** astrocyte gating.
- **Glycogen/ANLS blockade (*GYS1* KO / MCT block + L-lactate rescue):** Maps to clamping metabolic budget to zero and testing rescue via exogenous budget injection.
- **KIBRA–$\text{PKM}\zeta$ disruption:** Maps to selectively zeroing the slow consolidated substrate while verifying fast synaptic inference and new-task acquisition remain intact.

---

## 2. Track 2 — AI SOTA & Overlap Audit (2022–2026)

| Silo | Key SOTA Papers | What They Solve | Why They Do NOT Overlap Candidate 1 |
| :--- | :--- | :--- | :--- |
| **Plasticity-Only** | Dohare, Sutton et al. (*Nature* 2024, [10.1038/s41586-024-07711-7](https://doi.org/10.1038/s41586-024-07711-7)) — **CBP**, Shrink-and-Perturb, ReDo | Sustains plasticity over $\ge 2,000$ tasks via weight shrinkage or low-utility unit resets. | Destroys/shrinks weights, directly worsening **catastrophic forgetting** when retention is required. |
| **Dendritic ANN / Active Dendrites** | Chavlis & Poirazi (*Nat. Comm.* 2025, [10.1038/s41467-025-56297-9](https://doi.org/10.1038/s41467-025-56297-9)) — **dANN**; Iyer et al. (*Front. Neurorob.* 2022, [arXiv:2201.00042](https://arxiv.org/abs/2201.00042)) | Parameter efficiency, mixed selectivity (dANN); sparse context-gated subnetworks (Iyer). | dANN is **static** (no CL/plasticity); Iyer requires **oracle Task ID** and saturates over long horizons. Neither has astrocyte metabolic gating or dual-substrate cache. |
| **Astrocyte AI** | Kozachkov et al. (*PNAS* 2023, [10.1073/pnas.2219150120](https://doi.org/10.1073/pnas.2219150120); *PNAS* May 2025, [10.1073/pnas.2417788122](https://doi.org/10.1073/pnas.2417788122)); **RMAAT** (*ICLR* 2025); Dong & He **AGMP** (*Front. Neurosci.* 2026, [10.3389/fnins.2025.1768235](https://doi.org/10.3389/fnins.2025.1768235)) | Static Attention/DAM equivalence (Kozachkov); linear-complexity astromorphic sequence model (RMAAT); online SNN continual learning (AGMP). | **AGMP** is the closest CL competitor, but is **SNN-only**, uses **point neurons** (no active dendrites), has **no dual-substrate synaptic cache**, and does not evaluate long-horizon **Loss of Plasticity**. |
| **Dual-System / Fast-Weight CL** | TFGN ([arXiv:2605.15053](https://arxiv.org/abs/2605.15053)), Fast Weight Attention ([arXiv:2608.27763](https://arxiv.org/abs/2608.27763)) | Orthogonal read/write gradients (LLM scale) or SSM fast weights. | No dendritic structural compartmentalization, no metabolic rejuvenation against dormant-unit collapse. |

**Overlap Verdict:** **CLEAR OPERATOR-LEVEL RESEARCH GAP.** No existing GPU-native deep learning architecture unifies (1) **batched active dendritic branches**, (2) **dual-substrate fast labile cache vs. slow consolidated weights**, and (3) **low-rank astrocyte metabolic plasticity gating** to *simultaneously* resolve Loss of Plasticity and Replay-Free Catastrophic Forgetting without Task-ID oracles.

---

## 3. Track 3 — Hardware Traps, Anti-Metaphor Failure Modes & Benchmark Semantics

### 3.1 Hard Constraints for Stage 1–2 (Derived from Pitfalls)
1. **Ban Unstructured Binary Masks (`weight * mask`):** On NVIDIA GPUs, unstructured masks waste HBM bandwidth and are slower in wall-clock than dense MLPs. Dendritic branches **must** use **grouped dense batched GEMMs** (`torch.bmm` / `einsum` / grouped `Conv1d`).
2. **Ban Per-Synapse Auxiliary States ($O(|\theta|)$):** EWC ($+2\times|\theta|$) and SI ($+2\text{--}3\times|\theta|$) lose VRAM Pareto vs. CBP ($O(\text{units})$). Metabolic debt & astrocyte states **must** be **per-branch or low-rank domain ($O(B)$ or $O(R)$, $R \ll |\theta|$)**; fast synaptic cache must be strictly memory-bounded (e.g., low-rank or shared branch-level) to stay competitive on total VRAM.
3. **Ban Materialized $O(N^2)$ / $O(N^3)$ Tripartite Tensors:** Factorize neuron–astrocyte coupling to $O(N \cdot R)$ ($R \ll N$).
4. **Ban Task-ID / Boundary Oracles:** Routing and consolidation must be **self-inferring and boundary-free** to survive strict Class-IL and blurry streams.

### 3.2 Mandatory Anti-Metaphor Baselines (to Prevent Collapse)
- **Collapse Risk 1 (Metabolic Decay $\to$ L2 / Shrink-and-Perturb / CBP):** Must beat parameter- & FLOP-matched **CBP** and **Shrink-and-Perturb** specifically in regimes requiring *simultaneous* plasticity AND retention (where uniform shrinkage/resets destroy old knowledge).
- **Collapse Risk 2 (Active Dendrites $\to$ 2-Layer SwiGLU MLP / Neuron-Granular MoE):** Must beat parameter- & FLOP-matched **SwiGLU MLP** and **Top-$k$ MoE** on effective rank, dormant-unit ratio, seed variance, and dual-axis accuracy.
- **Collapse Risk 3 (Astrocyte Gating $\to$ Scalar EMA / AGMP-ANN):** Must beat a **scalar slow-state gate** (ANN adaptation of AGMP) to prove domain-level low-rank astrocyte coupling + dual-substrate cache adds genuine operator value.

### 3.3 Dual-Axis Benchmark Semantics (Avoiding Blind Spots)
- **Continual ImageNet** (Dohare et al., *Nature* 2024; 2,000–5,000 sequential binary tasks): Measures **pure Loss of Plasticity** (standard nets drop ~89% $\to$ ~77%), **NOT forgetting** (full reset scores high!).
- **Replay-Free Split CIFAR-100 / Split EMNIST (strict Class-IL, no Task ID):** Measures **catastrophic forgetting & inter-task interference** without exemplar buffers.
- **Required Strategy:** Evaluate on **both** axes (or a unified non-stationary stream requiring both long-horizon plasticity and retention of recurring/past tasks) and log all **4 Pareto axes** + **dormant-unit ratio, effective rank, and $\ge 3\text{--}5$ seed variance**.

---

## 4. Unresolved Items / Gaps to Verify Later (Stage 4–5)
- Exact ATP-per-bit energy-savings numbers from full text of van Rossum & Pache (*PLOS Comput. Biol.* 2024) vs. Li & van Rossum (*eLife* 2020).
- Exact DOI/citation of the late-2024/2025 astrocytic *Ank2* structural enmeshment paper before citing in any manuscript.
- Verify local Python/PyTorch/GPU environment in this workspace before Stage 3 micro-prototyping.
