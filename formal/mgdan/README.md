# MGDAN Lean 4 Formalization — Scope & Limitations

Formal proofs for the MGDAN operator spec on official Mathlib `ℝ` (`lake build`, 0 `sorry`, 0 custom `axiom`).

## What is proven

Every theorem is a **conditional mathematical statement about the operator definitions** in this directory (e.g., `astroCaUpdate`, `metaplasticAdamStep`, `cascadeDiffusionStep`, `homeostaticBioStep`, `shiftGatedBudgetStep`). Proofs certify *structural properties* of the spec: contraction, conservation, boundedness, zero-drift conditions, unique optimality, orthogonality, closed-loop controller behavior.

## What is NOT proven (explicit scope limits)

1. **Biology.** Lean does not model or verify biological mechanisms. The bio-inspired names (`astro*`, `MEGF10`, `IP3R2`, `Benna–Fusi`, `Dohare`) are interpretive labels for mathematical objects; biological evidence is checked at Stage 0 (literature) and Stage 5 (falsifiable predictions), never by proof.
2. **Credit assignment.** Theorems take `grad` as an input (`StepInput.grad`). Properties of the *dynamics given a gradient signal* are proven; how gradients are computed (backprop vs local rules) is outside scope.
3. **Floating-point reality.** `ℝ` is exact; PyTorch runs float32/TF32. Discretization/rounding gaps are not formalized — bounds with slack (e.g., `MG2a`) are expected to be robust, but this is an assumption, not a theorem.
4. **Stochasticity.** All dynamics are deterministic; SGD noise, dropout, data-order randomness are not modeled.
5. **Deep composition.** Most bounds are per-layer or per-step (`F3b` soft-overlap `≤ 2ε` per layer). Compounding across L layers is NOT yet bounded — this is the main known coverage gap (see `docs/ROADMAP.md` WS-D1).
6. **Performance.** No theorem implies benchmark accuracy or forgetting rates; those are empirical claims requiring experiments.

## Contract map

For the theorem → definition → PyTorch symbol → hypothesis-discharge registry, see `docs/specs/07_lean_contract_map.md`. Any new theorem must add one row there.
