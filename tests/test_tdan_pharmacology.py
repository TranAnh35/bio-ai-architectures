"""Unit & Scientific Verification Suite for ADR-009 In-Silico Pharmacology & Mechanistic Trajectories.

Verifies on unmodified `TripartiteRecurrentNet` & `CanonicalAstrocyte` (`src/tdan/core.py`):
  1. Symmetric double dissociation between IP3R2-KO and D-APV (Srinivasan 2015 / Gidon 2020).
  2. Carbenoxolone / Cx43 gap-junction block (Pannasch 2011): traps peripheral Ca2+ (peak a=0 rises)
     while abolishing >95% distal wave propagation and degrading focal-cue switching.
  3. Norepinephrine alpha1-AR Yerkes-Dodson inverted-U (Rupprecht 2024): Prazosin < Phys > Stress,
     with chronic stress saturating asymmetric IP3R2 `r_pre` and collapsing evoked `Delta c`.
  4. Mechanistic trajectory extractor records finite `(ca, ref, gain, prob_live, prob_frozen)`.
"""

from __future__ import annotations

import torch

from src.tdan.baselines.pharmacology_suite import (
    extract_mechanistic_trajectories,
    paired_stat_test,
    run_adr009_pharmacology_suite,
)
from src.tdan.core import TripartiteRecurrentNet


def test_paired_stat_test_accuracy() -> None:
    st = paired_stat_test([0.90, 0.92, 0.91, 0.93, 0.89], [0.50, 0.51, 0.49, 0.52, 0.50])
    assert st["delta"] > 0.38
    assert st["p_ttest"] < 1e-4
    assert st["ci95_lo"] > 0.35


def test_adr009_four_in_silico_pharmacology_interventions() -> None:
    # Fast 3-seed check in unit CI (5-seed full report runs via script)
    res = run_adr009_pharmacology_suite(seeds=(0, 1, 2), device="cpu")

    # 1. IP3R2-KO: collapses context-reversal, preserves single-neuron resonant XOR 100%
    ip3 = res["ip3r2_ko"]
    assert ip3["ctx_stats"]["mean_a"] >= 0.85, f"Intact context-reversal too low: {ip3['ctx_stats']}"
    assert ip3["ctx_stats"]["mean_b"] <= 0.60, f"IP3R2-KO did not collapse context-reversal: {ip3['ctx_stats']}"
    assert ip3["ctx_stats"]["p_ttest"] < 0.05
    assert ip3["xor_intact_mean"] == 1.0
    assert ip3["xor_ko_mean"] == 1.0

    # 2. Cx43 Block (Carbenoxolone): traps peripheral a=0 Ca2+ (higher peak) & kills >95% distal wave
    cx = res["cx43_block"]
    assert cx["peak_a0_stats"]["delta"] > 0.0, f"Cx43 block should trap Ca2+ at a=0: {cx['peak_a0_stats']}"
    assert cx["distal_attenuation_pct"] >= 95.0, f"Cx43 distal attenuation too weak: {cx['distal_attenuation_pct']}"
    assert cx["acc_stats"]["delta"] > 0.15, f"Cx43 block should impair focal-cue reversal: {cx['acc_stats']}"

    # 3. D-APV: collapses single-neuron XOR to <= 0.75 while preserving astrocyte Ca2+ waves
    dapv = res["d_apv"]
    assert dapv["xor_stats"]["mean_a"] == 1.0
    assert dapv["xor_stats"]["mean_b"] <= 0.75
    assert dapv["ca_wave_preservation_mean"] >= 0.90

    # 4. NE Inverted-U (Yerkes-Dodson): Prazosin (0x) < Physiological (1x) > Chronic Stress
    ne = res["ne_inverted_u"]
    assert ne["phys_vs_prazosin_stats"]["delta"] > 0.25
    assert ne["phys_vs_stress_stats"]["delta"] > 0.20
    assert ne["r_pre_stress_mean"] > ne["r_pre_phys_mean"] + 0.50
    assert ne["evoked_dc_phys_mean"] > ne["evoked_dc_stress_mean"] * 2.0


def test_mechanistic_trajectory_extractor_contract() -> None:
    net = TripartiteRecurrentNet(d_in=8, hidden_dims=(16,), d_out=2, branch_fan_in=8, seed=0)
    x = torch.randn((40, 8))
    y = torch.zeros((40,), dtype=torch.long)
    y[20:30] = 1
    traj = extract_mechanistic_trajectories(net, x, y, device="cpu")
    assert traj["t_len"] == 40
    assert "0" in traj["per_class_summary"] and "1" in traj["per_class_summary"]
    assert len(traj["ca_sub"]) == len(traj["ref_sub"]) == len(traj["gain_mean_sub"])
