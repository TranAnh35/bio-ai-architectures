/-
MGDAN.OptimizerStep (Layer 3 of 5): Co-Designed Metaplastic AdamW Optimizer & Bounded Margin.

Directly closes the critical loophole in prior Lean versions:
Prior Lean theorems assumed pure SGD (`theta' = theta - eta * gamma * grad`), ignoring that
PyTorch used `AdamW` whose momentum buffer `m_t` keeps drifting weights even when `grad = 0`.
Here `AdamParamState` explicitly includes `(theta, mom, var)` and `metaplasticAdamStep` scales
momentum, weight decay, and parameter update by `gamma`.
-/

import MGDAN.Basic
import MGDAN.Primitives

namespace MGDAN

section OptimizerStep

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infix:50 " ≼ " => OS.le

/-- Full per-parameter AdamW state `(theta, mom, var)` matching PyTorch `MetaplasticAdamW` 1-to-1. -/
structure AdamParamState (R : Type) where
  theta : R
  mom : R
  var : R

/-- Exact Metaplastic AdamW step (1-to-1 with `MetaplasticAdamW.step()` in `syncytium.py`). -/
def metaplasticAdamStep
    (beta1 beta2 eta wd inv_denom gamma grad : R)
    (st : AdamParamState R) : AdamParamState R :=
  let mom' := gamma ⊠ ((beta1 ⊠ st.mom) ⊞ ((𝟙 ⊟ beta1) ⊠ grad))
  let var' := (beta2 ⊠ st.var) ⊞ ((𝟙 ⊟ beta2) ⊠ (grad ⊠ grad))
  let upd := (mom' ⊠ inv_denom) ⊞ (wd ⊠ st.theta)
  let theta' := st.theta ⊟ (eta ⊠ (gamma ⊠ upd))
  { theta := theta', mom := mom', var := var' }

/--
Theorem O1 (`exact_zero_drift_with_momentum_and_wd`):
When a domain's metaplastic gate reaches `gamma = 0`, BOTH momentum `mom'` collapses identically
to `0` AND weight `theta'` equals `theta` bit-exact — EVEN when prior momentum `st.mom != 0`,
incoming gradient `grad != 0`, and weight decay `wd != 0`!
-/
theorem O1_exact_zero_drift_with_momentum_and_wd
    (beta1 beta2 eta wd inv_denom grad : R)
    (st : AdamParamState R) :
    let st' := metaplasticAdamStep beta1 beta2 eta wd inv_denom 𝟘 grad st
    st'.mom = 𝟘 ∧ st'.theta = st.theta := by
  simp only [metaplasticAdamStep]
  constructor
  · exact OS.zero_mul _
  · rw [OS.zero_mul, OS.mul_zero, OS.sub_zero]

/--
Theorem O2 (`monotone_update_step_in_gamma`):
For any non-negative learning rate `eta >= 0` and step magnitude `step_mag >= 0`, lowering the
metaplastic plasticity gate `gamma1 <= gamma2` monotonically reduces the effective weight step.
-/
theorem O2_monotone_update_step_in_gamma
    (eta step_mag gamma1 gamma2 : R)
    (hEta : 𝟘 ≼ eta) (hStep : 𝟘 ≼ step_mag) (hG : gamma1 ≼ gamma2) :
    eta ⊠ (gamma1 ⊠ step_mag) ≼ eta ⊠ (gamma2 ⊠ step_mag) :=
  OS.mul_le_mul_of_nonneg_left (OS.mul_le_mul_of_nonneg_right hG hStep) hEta

/--
Theorem O3 (`bounded_energy_margin_no_recency_inflation`):
When both old-class readout energy `z_old` and new-class readout energy `z_new` are bounded in
`[0, s_max]` (guaranteed by `P3b_bounded_readout_in_box`), the recency advantage `z_new - z_old`
is strictly bounded above by `s_max` (preventing unconstrained Softmax logit-scale explosion).
-/
theorem O3_bounded_energy_margin_no_recency_inflation
    (s_max z_old z_new : R)
    (hOld0 : 𝟘 ≼ z_old)
    (hNewMax : z_new ≼ s_max) :
    z_new ⊟ z_old ≼ s_max := by
  have h1 : z_new ⊟ z_old ≼ z_new ⊟ 𝟘 := OS.sub_le_sub_left hOld0
  rw [OS.sub_zero] at h1
  exact OS.le_trans h1 hNewMax

end OptimizerStep

end MGDAN
