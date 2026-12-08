/-
MGDAN.MainTheorems (Layer 5 of 5): Unified Public Master Guarantees for Deep-Bio Tripartite-MGDAN.

Re-exports and verifies the joint end-to-end contract across all 4 foundational layers:
- Group A (Safety & Track 2 Protection): S1, S2, O1, O3, O5a (Per-Spine Inheritance), PNN1 (Track 2 PNN)
- Group B (Liveness & Structural Plasticity): L1 (Zero Starvation), L2, H1, O4 (LC-NE Reset), D1a/D1b (Dynamic r_m)
- Group C (Bio-Geometry & Associative Memory): P0 (PV+ Shift Invariance), P1/P1c (BCM Radius),
  P9a/P9b (Commutative Astrocytic Associative Readout), P10 (Monotone Gram Floor)
- Group D (Topology & No-Shortcut): F1 (`trainForward = evalForward`), F2, F4, F5 (Pool Conservation),
  F6 (Zero-Init Synaptogenesis Continuity), F7 (Free-Spine Silence), F8 (Sparse Glial Orthogonality), F9
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow
import MGDAN.OptimizerStep
import MGDAN.DynamicalSystem

namespace MGDAN

/--
Master Theorem 1 (`full_lifecycle_safety_and_liveness`):
Preserves backward compatibility while proving joint Safety (0 drift on consolidated domain)
and Liveness (0 starvation on unrecruited domain) across arbitrary trajectories.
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

/--
Master Theorem 2 (`full_deep_bio_lifecycle_guarantee`):
Joint architectural, topological, optimizer, and associative-memory guarantee for the
Dynamic-Spine Multi-Layer Glial Syncytium + Track-2 Bio-PNN system:
1. Dynamic spine pool conservation `sum_m r_m(t) + r_free(t) = S` (`F5`)
2. Multi-layer sparse glial orthogonality between disjoint tasks (`F8`)
3. Exact task-order commutativity of Astrocytic Associative Readout (`P9b`)
4. Exclusive-owner spine locking (`O5a` + `O1`: locked territory locks its owned spine bit-exact)
5. Track 2 Bio-PNN zero shared-backbone drift after critical-period closure (`PNN1`)
-/
theorem full_deep_bio_lifecycle_guarantee
    {R : Type} [OS : OrderedScalar R] {M S : Nat}
    (cfg : DynamicsConfig R)
    (A : Fin M → Fin S → R)
    (piA piB : Fin M → R)
    (uA uB : Fin S → R)
    (domGamma : Fin M → R)
    (mLocked : Fin M) (sOwned : Fin S)
    (assocInit : AssocMemoryEntry R)
    (tasks1 tasks2 : List (R × R))
    (baseInit : AdamParamState R) (baseGrads : List R)
    (hNonOverlap : NonOverlappingOwnership A)
    (hDisj : ∀ m : Fin M, piA m = OS.zero ∨ piB m = OS.zero)
    (hOwn : A mLocked sOwned = OS.one)
    (hOther : ∀ m : Fin M, m ≠ mLocked → A m sOwned = OS.zero)
    (hDomLocked : domGamma mLocked = OS.zero) :
    (totalAllocatedSpines A |> fun alloc => OS.add alloc (totalFreeSpines A)) =
      finSum (fun _ : Fin S => (OS.one : R)) ∧
    finSum (fun s => OS.mul (sparseGlialCode piA A uA s) (sparseGlialCode piB A uB s)) = OS.zero ∧
    assocFold assocInit (tasks1 ++ tasks2) = assocFold assocInit (tasks2 ++ tasks1) ∧
    spineGamma A domGamma sOwned = OS.zero ∧
    (runPnnBackbone cfg OS.zero baseInit baseGrads).theta = baseInit.theta := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact F5_dynamic_spine_conservation_law A
  · exact F8_disjoint_territories_orthogonal_sparse_glial_code piA piB A uA uB hNonOverlap hDisj
  · exact P9b_assoc_fold_append_commutative assocInit tasks1 tasks2
  · rw [O5a_spine_inherits_exclusive_owner_gamma A domGamma mLocked sOwned hOwn hOther, hDomLocked]
  · exact PNN1_track2_bio_pnn_closed_zero_backbone_drift cfg baseGrads baseInit

end MGDAN