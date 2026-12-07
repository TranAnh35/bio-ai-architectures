/-
MGDAN.MainTheorems (Layer 5 of 5): Unified Public Theorem Bundle for Full-Lifecycle Verification.

Re-exports and verifies the joint contract across all 4 foundational layers:
- Group A (Safety): S1 (Trajectory Zero-Drift under Full AdamW), S2 (Depth-L × Horizon-T Zero Drift), O1, O3
- Group B (Liveness): L1 (Zero Pre-Allocation Starvation), L2 (Plastic Capacity), H1 (Homeostatic Recovery)
- Group C (Expressivity & Efficiency): P1 (OOD Attenuation), P2 (Non-Dead Slope), P3 (Bounded Readout), F2, F3, F4
- Group D (No-Shortcut): F1 (`trainForward = evalForward` by type-level construction)
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow
import MGDAN.OptimizerStep
import MGDAN.DynamicalSystem

namespace MGDAN

/--
Master Theorem (`full_lifecycle_safety_and_liveness`):
In a single `M`-domain system with `m_old` consolidated (`gamma = 0` throughout) and `m_fresh`
unrecruited (`ca = 0, E = 1`, zero continuous routing mass `pi_bar = 0`), after ANY arbitrary
trajectory `batches`:
1. `m_old` suffers ZERO weight drift under full `MetaplasticAdamW` (Safety), AND
2. `m_fresh` preserves `ca = 0` and `E = 1` with 100% intact plasticity (Liveness).
-/
theorem full_lifecycle_safety_and_liveness
    {R : Type} [OS : OrderedScalar R] {M : Nat}
    (cfg : DynamicsConfig R)
    (m_old m_fresh : Fin M)
    (batches : List (StepInput R M))
    (s : SystemState R M)
    (hThetaNonneg : OS.le OS.zero cfg.theta_a)
    (hStayLocked : ∀ (s_cur : SystemState R M) (b : StepInput R M),
      cfg.gammaFn (s_cur m_old).astro.budgetE = OS.zero →
      cfg.gammaFn (systemStep cfg s_cur b m_old).astro.budgetE = OS.zero)
    (hOldLocked : cfg.gammaFn (s m_old).astro.budgetE = OS.zero)
    (hFreshCa : (s m_fresh).astro.ca = OS.zero)
    (hFreshE : (s m_fresh).astro.budgetE = OS.one)
    (hFreshQuiet : ∀ inp ∈ batches, inp.pi_bar m_fresh = OS.zero ∧ inp.replenish m_fresh = OS.zero) :
    (runTrajectory cfg s batches m_old).param.theta = (s m_old).param.theta ∧
    (runTrajectory cfg s batches m_fresh).astro.ca = OS.zero ∧
    (runTrajectory cfg s batches m_fresh).astro.budgetE = OS.one := by
  have hSafe := S1_consolidated_domain_zero_drift_trajectory cfg m_old batches s hStayLocked hOldLocked
  have hLive := L1_zero_preallocation_starvation cfg m_fresh hThetaNonneg batches s hFreshCa hFreshE hFreshQuiet
  exact ⟨hSafe, hLive.1, hLive.2⟩

end MGDAN
