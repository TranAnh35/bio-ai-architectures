# TDAN Formal Certification (`formal/tdan/`) — Task 6 (Late-Stage Only)

Machine-checked Lean 4 + Mathlib4 proofs of the three core non-trivial mathematical theorems for **TDAN (Tripartite Dendrite–Astrocyte Network)**, matching the exact operators implemented in `src/tdan/` (`dendrite.py`, `astrocyte_ca.py`, `plasticity.py`) and specified in `docs/tdan_master_spec.md` §1.2 & §5 Task 6.

## Modules & Theorems (`0 sorry`, `0 admit`, `0 custom axiom`)

1. **`TDAN/DendriteExpressivity.lean`** — Pillar 1 & Pillar 1×2 Synergy (`src/tdan/dendrite.py`):
   - `TDAN_Expressivity_Separation`: Proves strict impossibility of XOR separation for ANY monotone or antitone point neuron `f(w₁ x₁ + w₂ x₂ + b)` while constructively proving that a **single 3-parameter Dale-compliant dCaAP dendritic branch** (`w₁ = 1 > 0, w₂ = 1 > 0, b = 0`) using the exact `Real.exp` + `Real.tanh` transfer curve separates XOR with a wide strict margin.
   - `TDAN_DSerine_Context_Reversal_Switch`: Proves that shifting only the astrocyte D-serine threshold `θ_eff = θ_d (1 + β_θ ψ)` from `1` to `2` switches the **same frozen 3-parameter branch** from `XOR` to `OR` in one step during `eval()`.

2. **`TDAN/Ca2Dynamics.lean`** — Pillar 2 (`src/tdan/astrocyte_ca.py`):
   - `TDAN_Ca2_Diffusion_Dissipation_and_Invariance`: On any finite undirected non-negative Cx43 graph Laplacian `L_Cx43`, proves (a) discrete positivity & `[0, 1]` invariance under the exact explicit-Euler Hill SERCA + PMCA + Cx43 CFL condition (via AM-GM `2 K_s c ≤ K_s² + c²`), (b) strict discrete Lyapunov energy dissipation `E(c⁺) < E(c)` (`E(c) = ½ ‖c‖₂²`) accounting for the full second-order Euler term `½ Δt² ‖F(c)‖₂²` under subthreshold/resting dynamics, and (c) algebraic impossibility of permanent saturation lock-in (`c* = 1`) at any uniform steady state of the 2-variable `(c, r)` refractory system even under maximal sustained CICR drive.

3. **`TDAN/LocalPlasticity.lean`** — Pillar 3 (`src/tdan/plasticity.py`):
   - `TDAN_Local_3Factor_Lyapunov_Descent`: Proves (a) exact `0.0` drift invariance when the Ca²⁺ capture gate is closed (`c ≤ c_cap ⇒ Φ_cap(c) = 0`), (b) the explicit Euclidean Apical alignment angle threshold `⟨-g, e⟩ > ((κ_D - 1)/(κ_D + 1)) ‖g‖ ‖e‖` overcoming metaplasticity & capture-gate anisotropy `κ_D` to guarantee strict local Lyapunov descent `L(w + η D e) < L(w)` on `M`-smooth objectives without Backpropagation, and (c) exponential zero-weight-transport Kolen–Pollack convergence `‖W(t+1) - B(t+1)‖₂² = (1 - η Φ λ_kp)² ‖W(t) - B(t)‖₂²`.

## Build & Verification

```bash
lake --dir formal/tdan exe cache get
lake --dir formal/tdan build
python scripts/verify_ci_gate.py --lean
```
