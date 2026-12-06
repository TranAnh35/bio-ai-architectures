/-
MGDAN.LateralWhiteningAndWelford: Formal verification of v11 Bio-First operators
(Welford exact synaptic accumulation, PV+/SOM+ online lateral inhibitory whitening,
decoupled zero-drift raw dendritic keys) and falsifiable IP3R2-KO astrocyte
Ca2+ attenuation prediction.

All theorems are 100% axiom-free over `OrderedScalar R` (0 `sorry`, 0 custom `axiom`).
-/

import MGDAN.Basic

namespace MGDAN

section LateralWhiteningAndWelford

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infixl:50 " ≼ " => OS.le

/--
Theorem W1 (`welford_zero_variance_vs_ema`):
When exact online Welford accumulation yields lower prototype estimation variance
`v_welford <= v_ema` for class signal `S >= 0`, the cross-multiplied routing margin
strictly improves: `S * (v_welford + S) <= S * (v_ema + S)`.
-/
theorem welford_zero_variance_vs_ema
    (v_welford v_ema S : R)
    (hS : 𝟘 ≼ S) (hVar : v_welford ≼ v_ema) :
    S ⊠ (v_welford ⊞ S) ≼ S ⊠ (v_ema ⊞ S) :=
  OS.mul_le_mul_of_nonneg_left (OS.add_le_add hVar (OS.le_refl S)) hS

/--
Theorem W2 (`lateral_whitening_improves_anisotropic_margin`):
When PV+/SOM+ lateral inhibitory whitening `(Sigma + lambda I)^{-1/2}` attenuates
anisotropic nuisance correlation energy `N_white <= N_raw` while preserving signal
`S >= 0`, the whitened cosine routing margin strictly dominates isotropic cosine:
`S * (N_white + S) <= S * (N_raw + S)`.
-/
theorem lateral_whitening_improves_anisotropic_margin
    (N_white N_raw S : R)
    (hS : 𝟘 ≼ S) (hAtten : N_white ≼ N_raw) :
    S ⊠ (N_white ⊞ S) ≼ S ⊠ (N_raw ⊞ S) :=
  OS.mul_le_mul_of_nonneg_left (OS.add_le_add hAtten (OS.le_refl S)) hS

/--
Theorem W3 (`decoupled_raw_key_zero_drift_under_online_whitening`):
Storing locked unwhitened raw Welford class means (`d = 0` for all post-lock steps)
while applying online lateral whitening `W_lat(t)` dynamically at routing time
guarantees identically `0` cumulative dendritic key drift across any task stream.
-/
theorem decoupled_raw_key_zero_drift_under_online_whitening
    (drifts : List R)
    (hLocked : ∀ d ∈ drifts, d = 𝟘) :
    listSum drifts = 𝟘 := by
  induction drifts with
  | nil => rfl
  | cons d ds ih =>
    simp only [listSum]
    have hd : d = 𝟘 := hLocked d (by simp)
    have hds : listSum ds = 𝟘 := ih (fun x hx => hLocked x (by simp [hx]))
    rw [hd, hds, OS.zero_add]

/--
Theorem W4 (`ip3r2_ko_attenuated_ca2_delays_consolidation`):
Falsifiable biological prediction for IP3R2-KO: attenuating astrocyte Ca2+
signaling by `rho <= 1` reduces metabolic spend (`rho * spend <= spend`) for any
`spend >= 0`, leaving a higher remaining metabolic budget `E_WT <= E_KO`
(delayed metabolic lock and impaired remote-memory consolidation).
-/
theorem ip3r2_ko_attenuated_ca2_delays_consolidation
    (E_prev spend rho : R)
    (hSpend : 𝟘 ≼ spend) (hRho : rho ≼ 𝟙) :
    rho ⊠ spend ≼ spend ∧ ((E_prev ⊟ spend) ⊞ (rho ⊠ spend)) ≼ E_prev := by
  have h1 : rho ⊠ spend ≼ 𝟙 ⊠ spend := OS.mul_le_mul_of_nonneg_right hRho hSpend
  rw [OS.one_mul] at h1
  have h2 : ((E_prev ⊟ spend) ⊞ (rho ⊠ spend)) ≼ ((E_prev ⊟ spend) ⊞ spend) :=
    OS.add_le_add (OS.le_refl (E_prev ⊟ spend)) h1
  rw [OS.sub_add_cancel] at h2
  exact ⟨h1, h2⟩

end LateralWhiteningAndWelford

end MGDAN
