"""Task 7 & Pre-Task-7 Hardening Verification Suite (`tests/test_tdan_knockouts.py`).

Verifies:
1. Pre-Task-7 Hardening fixes:
   - Compact `int32` `branch_idx` / `branch_to_astro` and `int8` `dale_signs` / `branch_dale_signs` buffer compression.
   - Multi-output (`d_out > 1`) exact `tag_eligibility -> decay -> consolidate_delayed_error` in `TDANNet` (`atol=1e-9`).
   - Extended peer baselines (`EPropRSNN`, `EWCMLP`, `DenseMLP_CtxAware`) parameter parity `<= 5%` and functional learning.
   - Decoupled Pillar 1x2 D-serine (`beta_theta`) vs tripartite `W_mod` ablation.
   - Single Unified Dale-Compliant TDAN Configuration (`dale_layer0=True`, all 4 pillars ON) + `+/-20%` sensitivity.
2. Task 7 — All 4 Falsifiable In-Silico Pharmacological Knockouts:
   - Knockout 1: IP3R2-KO abolishes B1 context switching & B2 delayed credit while sparing 100% basal XOR.
   - Knockout 2: Carbenoxolone (`kappa_gap=0`) abolishes distal Cx43 wave (>90%) while sparing node `a=0` peak.
   - Knockout 3: D-APV collapses single-neuron XOR (`100% -> <=75%`) & degrades B3 while sparing astrocyte Ca2+ bursts.
   - Knockout 4: Norepinephrine alpha1-AR sweep produces a sharp Yerkes-Dodson inverted-U (`0x < 1x > 3x`)
     driven by IP3R2 refractory desensitization (`r` saturation & >50% burst-contrast drop under chronic tonic stress).
"""

from __future__ import annotations

from pathlib import Path

import torch

from src.tdan.baselines import build_extended_peer_baselines
from src.tdan.benchmarks import (
    run_dserine_vs_wmod_ablation,
    run_unified_dale_and_sensitivity_audit,
)
from src.tdan.in_silico_knockouts import (
    run_apv_nmda_block_prediction,
    run_carbenoxolone_cx43_knockout_prediction,
    run_ip3r2_knockout_prediction,
    run_norepinephrine_modulation_prediction,
)
from src.tdan.network import TDANNet

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_compact_index_buffers_and_multi_output_delayed_eligibility() -> None:
    """Verify `int32`/`int8` buffer compression AND exact `float64` multi-output (`d_out=3`) delayed eligibility."""
    net = TDANNet(
        dims=[4, 6, 3],
        num_branches=2,
        branch_fan_in=3,
        num_astrocytes=3,
        use_tripartite_mod=True,
        dale_layer0=True,
        lambda_e=0.25,
        c_cap=0.0,
        lr_struct=0.10,
        lr_mod=0.15,
        gamma_meta=0.0,
        eta_homeo=0.0,
        lambda_kp=0.0,
        lambda_mod_decay=0.0,
        tonic_background=0.50,
        seed=5,
    )
    # 1. Verify compact integer dtypes cut index & sign buffer bloat
    assert net.layers[0].dendrite.branch_idx.dtype == torch.int32
    assert net.layers[0].branch_to_astro.dtype == torch.int32
    assert net.layers[0].dendrite.dale_signs.dtype == torch.int8
    assert net.layers[0].dendrite.branch_dale_signs.dtype == torch.int8

    # Verify multi-output `memory_audit(delayed_mode=True)` strictly accounts for d_out=3 tags & psi_at_probe
    mem_d1 = TDANNet(dims=[4, 6, 1], num_branches=2, branch_fan_in=3, seed=5).memory_audit(batch_size=4, delayed_mode=True)
    mem_d3 = net.memory_audit(batch_size=4, delayed_mode=True)
    assert mem_d3["feedback_and_traces_kb"] > 2.0 * mem_d1["feedback_and_traces_kb"]

    # 2. Exact float64 differential verification of multi-output (`d_out = 3`) delayed eligibility tagging
    net64 = net.double()
    net64.layers[1].dendrite.ei_norm.pool_size = 1
    net64.reset_state(batch_size=4, device=torch.device("cpu"), dtype=torch.float64)
    gen = torch.Generator().manual_seed(42)
    x = torch.rand((4, 4), generator=gen, dtype=torch.float64) + 0.2
    err_vec = torch.randn((4, 3), generator=gen, dtype=torch.float64) * 0.4

    out_tag = net64.tag_eligibility(x, update_astrocytes=False)
    assert out_tag.shape == (4, 3)
    assert net64._delayed_buf is not None
    assert net64._delayed_buf.z_struct[0].shape == (4, 3, 6, 2, 3)

    # Decay by 2 steps and verify exact (1 - lambda_e)^2 scaling on multi-output sensitivity tensor
    z0_init = net64._delayed_buf.z_struct[0].clone()
    net64.decay_delayed_eligibility()
    net64.decay_delayed_eligibility()
    assert torch.allclose(net64._delayed_buf.z_struct[0], z0_init * ((1.0 - 0.25) ** 2), atol=1e-12, rtol=0.0)

    # Verify channel-specific credit assignment with pool_size=1 (no lateral PV coupling on readout):
    # zeroing error on channels 1 & 2 leaves exact 0.0 cross-channel leakage on readout neurons 1 & 2!
    w1_before = net64.layers[1].dendrite.W.detach().clone()
    err_ch0 = torch.zeros((4, 3), dtype=torch.float64)
    err_ch0[:, 0] = err_vec[:, 0]
    net64.consolidate_delayed_error(
        delayed_error=err_ch0, surprise=torch.full((4,), 1.5, dtype=torch.float64), use_ca_gating=False
    )
    dw1 = (net64.layers[1].dendrite.W - w1_before).detach()
    assert float(dw1[0].abs().max()) > 1e-5
    assert float(dw1[1:].abs().max()) <= 1e-12


def test_extended_peer_baselines_parity_and_dserine_decoupled_ablation() -> None:
    """Verify `EPropRSNN`, `EWCMLP`, `DenseMLP_CtxAware` <=5% parity & Pillar 1x2 D-serine isolated ablation."""
    p_target = 198
    peers_ctx = build_extended_peer_baselines(d_in=2, d_out=1, target_params=p_target, d_ctx=1, seed=0)
    for name, mod in peers_ctx.items():
        rel = abs(mod.count_learnable_params() - p_target) / float(p_target)
        assert rel <= 0.05, f"{name} violated <=5% parity: {mod.count_learnable_params()} vs {p_target}"
        mem = mod.memory_audit(batch_size=16, seq_len=38)
        assert mem["train_total_kb"] > 0.0 and mod.effective_synops() > 0

    peers_cl = build_extended_peer_baselines(d_in=2, d_out=1, target_params=294, d_ctx=0, seed=0)
    rel_ewc = abs(peers_cl["EWCMLP"].count_learnable_params() - 294) / 294.0
    assert rel_ewc <= 0.05

    # Regression guard: SoftMoE and FastWeightsFiLM MUST expose real non-placeholder hidden representations
    from src.tdan.baselines import build_matched_baselines
    from src.tdan.benchmarks import _measure_model_health

    matched_b = build_matched_baselines(d_in=2, d_out=1, target_params=p_target, d_ctx=1, seed=0)
    x_p = torch.randn(32, 2)
    c_p = torch.randn(32, 1)
    for b_nm in ("SoftMoE", "FastWeightsFiLM", "SmallGRU", "DenseMLP"):
        syn, _, er = _measure_model_health(matched_b[b_nm], x_p, ctx_probe=c_p)
        assert syn > 0 and er > 1.05, f"{b_nm} fell back to placeholder EffRank={er}"

    # Decoupled D-serine (`beta_theta`) vs `W_mod` ablation (full 5 seeds matching AGENTS.md & manifest)
    ab = run_dserine_vs_wmod_ablation(seeds=(0, 1, 2, 3, 4))
    sb = ab["single_branch_logic_switch"]
    assert sb["DSerine_ON"]["xor_at_rest"] == 1.0 and sb["DSerine_ON"]["or_during_wave"] == 1.0
    assert sb["DSerine_OFF"]["xor_at_rest"] == 1.0 and sb["DSerine_OFF"]["or_during_wave"] < 1.0
    b1_dec = ab["b1_decoupled_ablation"]
    assert b1_dec["TDAN_Full"]["acc_mean"] >= 0.90
    # Static Bayes ceiling on equal-weight orthogonal sin(2th)/cos(2th) ring is 0.75; match official Gate 4 spec (+15%)
    # across Azure AVX2 & AWS AVX-512 float32 SIMD kernels (p < 0.05 over 5 seeds).
    assert b1_dec["TDAN_Full"]["acc_mean"] > b1_dec["TDAN_wo_Both"]["acc_mean"] + 0.15
    assert b1_dec["TDAN_wo_Both"]["p_vs_full"] < 0.05


def test_unified_dale_configuration_and_sensitivity_audit() -> None:
    """Verify 1 unified Dale-compliant TDAN config (all 4 pillars ON) + `+/-20%` hyperparameter plateau."""
    audit = run_unified_dale_and_sensitivity_audit(seeds=(0, 1, 2))
    u = audit["unified_dale_config"]
    assert u["dale_layer0_enabled"] is True
    assert u["dale_violations"] == 0
    assert u["b1_nonneg_acc_mean"] >= 0.85, f"Unified Dale TDAN B1 too low: {u}"
    assert u["b4_all4pillars_late_mean"] >= 0.65, f"Unified Dale TDAN B4 late too low: {u}"
    assert u["b4_all4pillars_drop_mean"] <= 0.08, f"Unified Dale TDAN B4 drop too high: {u}"

    sens = audit["hyperparam_sensitivity_20pct"]
    # Confirm nominal plateau (>=0.90) and smooth non-collapse (> static Bayes ceiling 0.75 + 7% = 0.82) under +/-20%
    for pname in ("astro_tau_ref", "lambda_e", "gamma_meta"):
        assert sens[pname]["nominal"] >= 0.90, f"{pname} nominal too low: {sens[pname]}"
        assert sens[pname]["minus_20pct"] >= 0.82, f"{pname} -20% fragile: {sens[pname]}"
        assert sens[pname]["plus_20pct"] >= 0.82, f"{pname} +20% fragile: {sens[pname]}"


def test_task7_four_falsifiable_in_silico_knockouts() -> None:
    """Gate 7 Verification: All 4 falsifiable wet-lab knockouts exhibit clean double dissociation & inverted-U."""
    # 1. IP3R2-KO: collapses B1 & B2 while sparing 100% basal XOR
    k1 = run_ip3r2_knockout_prediction(seeds=(0, 1, 2))
    assert k1["b1_drop"] >= 0.30 and k1["b1_p_value"] < 0.05, f"IP3R2-KO B1 failed: {k1}"
    assert k1["b2_drop"] >= 0.25 and k1["b2_p_value"] < 0.05, f"IP3R2-KO B2 failed: {k1}"
    assert k1["basal_xor_spared_intact"] == 1.0 and k1["basal_xor_spared_ko"] == 1.0

    # 2. Carbenoxolone (Cx43-KO): spares node a=0 while abolishing (>90%) distal wave & degrading B1
    k2 = run_carbenoxolone_cx43_knockout_prediction(seeds=(0, 1, 2))
    assert k2["wave_carbenoxolone"]["peak_node0_local"] >= 0.95 * k2["wave_intact"]["peak_node0_local"]
    assert k2["remote_wave_attenuation_ratio"] >= 0.90, f"Carbenoxolone distal block too weak: {k2}"
    assert k2["b1_drop"] >= 0.10 and k2["b1_p_value"] < 0.05, f"Carbenoxolone B1 drop failed: {k2}"

    # 3. D-APV (Dendritic NMDA-dCaAP block): collapses XOR (100% -> <=75%) & B3 while sparing astrocyte Ca2+ bursts
    k3 = run_apv_nmda_block_prediction(seeds=(0, 1, 2))
    assert k3["single_neuron_xor_intact"] == 1.0 and k3["single_neuron_xor_apv"] <= 0.75
    assert k3["b3_drop"] > 0.05 and k3["b3_p_value"] < 0.05, f"D-APV B3 drop failed: {k3}"
    assert k3["astrocyte_ca_burst_spared_apv"] >= 0.95 * k3["astrocyte_ca_burst_spared_intact"]

    # 4. Norepinephrine alpha1-AR Inverted-U: 0x (Prazosin) < 1x (Physiological) > 3x (Chronic Stress)
    rup_dir = REPO_ROOT / "data" / "rupprecht2024"
    k4 = run_norepinephrine_modulation_prediction(seeds=(0, 1, 2), rupprecht_dir=rup_dir if rup_dir.is_dir() else None)
    bp = k4["biophysical_dynamics"]
    # Chronic tonic LC-NE hyperdrive saturates refractory `r` and crushes novel burst contrast > 50%
    assert bp["stress_tonic_3x"]["pre_stimulus_refractory_r"] > bp["physiological_1x"]["pre_stimulus_refractory_r"] + 0.25
    assert bp["stress_tonic_3x"]["novel_burst_contrast"] < 0.50 * bp["physiological_1x"]["novel_burst_contrast"]
    # Functional Yerkes-Dodson inverted-U on B2 delayed reward
    assert k4["b2_delayed_acc_physiological_1x"] > k4["b2_delayed_acc_prazosin_0x"] + 0.15
    assert k4["b2_delayed_acc_physiological_1x"] > k4["b2_delayed_acc_stress_3x"] + 0.05
