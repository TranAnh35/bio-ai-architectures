# TDAN Formal Certification (`formal/tdan/`) — Tasks 6 & 12 (Late-Stage Certification)

Machine-checked Lean 4 (`v4.36.0`) + Mathlib4 proofs of the five core non-trivial mathematical theorems for **TDAN (Tripartite Dendrite–Astrocyte Network)**, matching the exact operators implemented in `src/tdan/` (`dendrite.py`, `astrocyte_ca.py`, `plasticity.py`) and specified in `docs/tdan_master_spec.md` §1.2, §5 Task 6, and §7 Task 12.

## Modules & Theorems (`0 sorry`, `0 admit`, `0 custom axiom`)

1. **`TDAN/DendriteExpressivity.lean`** — Pillar 1 & Pillar 1×2 Synergy (`src/tdan/dendrite.py`):
   - `TDAN_Expressivity_Separation`: Proves strict impossibility of XOR separation for ANY monotone or antitone point neuron `f(w₁ x₁ + w₂ x₂ + b)` while constructively proving that a **single 3-parameter Dale-compliant dCaAP dendritic branch** (`w₁ = 1 > 0, w₂ = 1 > 0, b = 0`) using the exact `Real.exp` + `Real.tanh` transfer curve separates XOR with a wide strict margin.
   - `TDAN_DSerine_Context_Reversal_Switch`: Proves that shifting only the astrocyte D-serine threshold `θ_eff = θ_d (1 + β_θ ψ)` from `1` to `2` switches the **same frozen 3-parameter branch** from `XOR` to `OR` in one step during `eval()`.

2. **`TDAN/Ca2Dynamics.lean`** — Pillar 2 (`src/tdan/astrocyte_ca.py`):
   - `TDAN_Ca2_Diffusion_Dissipation_and_Invariance`: On any finite undirected non-negative Cx43 graph Laplacian `L_Cx43`, proves (a) discrete positivity & `[0, 1]` invariance under the exact explicit-Euler Hill SERCA + PMCA + Cx43 CFL condition (via AM-GM `2 K_s c ≤ K_s² + c²`), (b) strict discrete Lyapunov energy dissipation `E(c⁺) < E(c)` (`E(c) = ½ ‖c‖₂²`) accounting for the full second-order Euler term `½ Δt² ‖F(c)‖₂²` under subthreshold/resting dynamics, and (c) algebraic impossibility of permanent saturation lock-in (`c* = 1`) at any uniform steady state of the 2-variable `(c, r)` refractory system even under maximal sustained CICR drive.

3. **`TDAN/LocalPlasticity.lean`** — Pillar 3 (`src/tdan/plasticity.py`):
   - `TDAN_Local_3Factor_Lyapunov_Descent`: Proves (a) exact `0.0` drift invariance when the Ca²⁺ capture gate is closed (`c ≤ c_cap ⇒ Φ_cap(c) = 0`), (b) the explicit Euclidean Apical alignment angle threshold `⟨-g, e⟩ > ((κ_D - 1)/(κ_D + 1)) ‖g‖ ‖e‖` overcoming metaplasticity & capture-gate anisotropy `κ_D` to guarantee strict local Lyapunov descent `L(w + η D e) < L(w)` on `M`-smooth objectives without Backpropagation, and (c) exponential zero-weight-transport Kolen–Pollack convergence `‖W(t+1) - B(t+1)‖₂² = (1 - η Φ λ_kp)² ‖W(t) - B(t)‖₂²`.

4. **`TDAN/HybridDendrite.lean`** — Phase 2 Hybrid Basal NMDA + Resonant dCaAP (`src/tdan/dendrite.py`):
   - `TDAN_Hybrid_NMDA_Monotonicity_and_Cooperativity`: For every cooperative Basal NMDA gain `β ∈ (1/4, 1)` (strictly containing Python's `(0.25, 0.85]`, in dimensionless scaled coordinates `u = a / θ_eff`), proves (a) `basalNMDA β u = tanh(u) * (1 - β / (1 + u²))` has the exact analytical derivative `basalNMDADeriv β u > 0` for all `u ∈ ℝ` and is globally `StrictMono`, (b) strict sub-threshold supralinear cooperativity `basalNMDA β (2u) > 2 * basalNMDA β u` on the explicit non-empty interval `u ∈ (0, √((4β - 1) / 9))` via the exact `tanh(2u)` double-angle identity and `tanh u ≤ u`, and (c) existence of a Dale-compliant pre-divisive hybrid somatic potential (`K_res = 1, K_mono = 1, θ_eff = 1, α_tail = 1/20, b_branch = b_soma = 0`) with BOTH an active resonant dCaAP branch (`w_res = (1, 1) > 0`) and a strictly nonzero Basal NMDA branch (`w_mono = (1/10, 1/10) > 0`) separating XOR, while a pure Basal NMDA single branch cannot separate XOR.

5. **`TDAN/DivisiveSoftWTA.lean`** — Phase 2 Quadratic Divisive Soft-WTA (`src/tdan/dendrite.py`, `src/tdan/plasticity.py`):
   - `TDAN_Divisive_SoftWTA_Simplex_and_Descent`: Directly conjoins all 7 properties inside the main theorem for every `ε_q > 0, σ_wta > 0` (ZERO `exp`, ZERO `softmax`, ZERO `cross_entropy`): (a) strict open-simplex invariance `0 < p_c(v) < 1, ∑ p_c(v) < 1`, (b) exact algebraic equivalence of the cancellation-free rationalized negative-`v` formula `wtaRateRationalized = wtaRate`, (c) uniform strictly positive compact gain lower bound `2 / √(M² + ε_q) ≤ 2 / √(v_j² + ε_q)` on `[-M, M]` eliminating negative-orthant dead classes, (d) exact directional gradient `d/ds|_{s=0} L_div(v + s h) = -⟨δ^v, h⟩`, (e) global second-derivative upper bound `d²/ds² L_div(v + s h) ≤ (5 / ε_q) ‖h‖₂²` from first principles (zero external smoothness assumptions), and (f–g) strict monotone decrease in somatic potential space `v ↦ v + η δ^v` (`L_div(v + η δ^v) ≤ L_div(v) - η (1 - 5 η / (2 ε_q)) ‖δ^v‖₂² < L_div(v)`) for all `0 < η < 2 ε_q / 5` whenever `δ^v ≠ 0`.

> **Scope Note:** All 5 Lean 4 theorems are operator-level formal invariants (`v`-space descent for Soft-WTA; single-unit / single-step bounds for dendritic, Ca²⁺, and 3-factor operators), not a global multi-layer coupled convergence proof in synaptic weight space `W`. GitHub Actions CI runs `ruff` + `pytest` (including static Lean anti-triviality checks); `lake build` is verified locally via `python scripts/verify_ci_gate.py --lean`.

## Build & Verification

```bash
lake --dir formal/tdan exe cache get
lake --dir formal/tdan build
python scripts/verify_ci_gate.py --lean
```
