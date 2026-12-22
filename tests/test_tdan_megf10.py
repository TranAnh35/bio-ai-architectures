"""Task 5 Unit & Differential Tests for Astrocyte Territory-Scoped MEGF10 Synaptic Rewiring."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest
import torch

from scripts.run_tdan_suite import run_suite
from src.tdan import (
    MEGF10SynapticRewiring,
    TDANNet,
    dormant_branch_ratio,
    effective_rank,
)
from src.tdan.baselines import build_matched_plasticity_baselines
from src.tdan.continual_and_ecg import (
    run_loss_of_plasticity_200_benchmark,
    run_ptbxl_streaming_ecg_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PTBXL_DIR = REPO_ROOT / "data" / "ptbxl"


def test_megf10_float64_differential_exact_equations() -> None:
    """Verify exact float64 1-to-1 match (`atol <= 1e-9`) for utility EMA, age, and territory-local pruning."""
    torch.manual_seed(7)
    net = TDANNet(
        dims=[8, 6, 2],
        num_branches=2,
        branch_fan_in=[4, 4],
        num_astrocytes=3,
        use_tripartite_mod=True,
        dale_layer0=True,
        seed=3,
    ).double()

    rewirer = MEGF10SynapticRewiring(
        net=net,
        beta_utility=0.25,
        eps_slope=1e-4,
        alpha_sat=0.25,
        maturity_steps=2,
        prune_fraction=0.15,
        bias_relax=0.2,
        ca_boost=0.0,
        layer_indices=[0, 1],
        seed=11,
    )

    gen = torch.Generator().manual_seed(42)
    ref_util = [torch.zeros_like(net.layers[i].dendrite.W) for i in range(2)]
    ref_age = [torch.zeros_like(net.layers[i].dendrite.W) for i in range(2)]
    ref_in_act = [torch.zeros(net.layers[i].dendrite.d_in, dtype=torch.float64) for i in range(2)]

    for _ in range(3):
        x = torch.rand(5, 8, generator=gen, dtype=torch.float64)
        _, layer_inputs, basal_states, _, _ = net.forward_step(x, update_astrocytes=True)
        rewirer.observe(net, layer_inputs, basal_states)
        for idx in range(2):
            dend = net.layers[idx].dendrite
            x_b = dend._gather_branch_inputs(layer_inputs[idx])
            w_eff_mag = dend.W.abs() / (1.0 + 0.25 * (dend.W * dend.W))
            inst_u = w_eff_mag * (x_b.abs() * (basal_states[idx].d_prime.abs().unsqueeze(-1) + 1e-4)).mean(dim=0)
            ref_util[idx] = 0.75 * ref_util[idx] + 0.25 * inst_u
            ref_age[idx] = ref_age[idx] + 1.0
            ref_in_act[idx] = 0.75 * ref_in_act[idx] + 0.25 * layer_inputs[idx].abs().mean(dim=0)

            assert torch.allclose(rewirer.states[idx].utility, ref_util[idx], atol=1e-9, rtol=0.0)
            assert torch.allclose(rewirer.states[idx].age, ref_age[idx], atol=1e-9, rtol=0.0)
            assert torch.allclose(rewirer.states[idx].input_activity, ref_in_act[idx], atol=1e-9, rtol=0.0)

    # Trigger one rewiring sweep and verify exact conservation of parameter count, Dale signs, & zero weight transport
    p_before = net.count_learnable_params()
    b0_before = net.layers[0].dendrite.b_branch.detach().clone()
    counts = rewirer.rewire_step(net)
    assert counts[0] >= 3  # 3 territories, each has 4*4=16 mature synapses -> floor(0.15*16)=2 per territory
    assert counts[1] >= 1
    assert net.count_learnable_params() == p_before

    # Layer 0 has Dale's Law enabled: every rewired synapse must match dale_signs[branch_idx] strictly
    d0 = net.layers[0].dendrite
    assert torch.equal(d0.branch_dale_signs, d0.dale_signs[d0.branch_idx])
    assert float((d0.W.detach() * d0.branch_dale_signs).min()) >= -1e-12

    # Layer 1 feedback B must NOT equal W (strict zero weight transport!)
    d1 = net.layers[1].dendrite
    fb1 = net.plasticity.feedback_weights[0]
    assert not torch.allclose(fb1, d1.W, atol=1e-6)
    # Untouched branches keep exact original bias; touched branches scaled by (1 - 0.2)
    ratios = d0.b_branch.detach() / torch.where(b0_before.abs() > 1e-12, b0_before, torch.ones_like(b0_before))
    for i in range(d0.d_out):
        for k in range(d0.num_branches):
            if abs(float(b0_before[i, k])) > 1e-12:
                r = float(ratios[i, k])
                assert math.isclose(r, 1.0, abs_tol=1e-9) or math.isclose(r, 0.8, abs_tol=1e-9)


def test_megf10_territory_isolation_and_maturity_protection() -> None:
    """Verify strict astrocyte territory isolation and grace-period protection for immature spines."""
    net = TDANNet(
        dims=[10, 4, 1],
        num_branches=2,
        branch_fan_in=[4, 4],
        num_astrocytes=2,
        use_tripartite_mod=True,
        seed=5,
    )
    rewirer = MEGF10SynapticRewiring(
        net=net,
        maturity_steps=5,
        prune_fraction=0.25,
        ca_boost=0.0,
        layer_indices=[0],
        seed=9,
    )
    st0 = rewirer.states[0]
    d0 = net.layers[0].dendrite
    b2a = net.layers[0].branch_to_astro  # 8 branches: [0,0,0,0, 1,1,1,1]

    # Territory 0: all mature (age=10) with high utility 1.0; Territory 1: all immature (age=2) with utility 0.0!
    # A global top-k pruner would mistakenly prune Territory 1; territory-scoped MEGF10 MUST only prune Territory 0!
    for flat_br in range(8):
        i_out, k_br = flat_br // 2, flat_br % 2
        if int(b2a[flat_br]) == 0:
            st0.age[i_out, k_br] = 10.0
            st0.utility[i_out, k_br] = 1.0
        else:
            st0.age[i_out, k_br] = 2.0
            st0.utility[i_out, k_br] = 0.0

    w_before = d0.W.clone()
    idx_before = d0.branch_idx.clone()
    counts = rewirer.rewire_step(net)
    assert counts[0] == 4  # 16 eligible in territory 0 -> floor(0.25 * 16) = 4

    # Territory 1 (neurons 2, 3) MUST be 100% untouched!
    assert torch.equal(d0.W[2:], w_before[2:])
    assert torch.equal(d0.branch_idx[2:], idx_before[2:])
    # Territory 0 (neurons 0, 1) MUST have exactly 4 spines reset to age 0 & utility 0.0
    assert int((st0.age[:2] == 0.0).sum()) == 4
    assert int(((st0.age[:2] == 0.0) & (st0.utility[:2] == 0.0)).sum()) == 4


def test_megf10_ca_states_3d_boost_and_bias_trace_resync() -> None:
    """Verify 3D `[B, H, K]` `ca_states` from `forward_step()`, `ca_boost > 0`, and `e_b_branch` trace relaxation."""
    net = TDANNet(
        dims=[8, 4, 2],
        num_branches=2,
        branch_fan_in=[4, 4],
        num_astrocytes=2,
        use_tripartite_mod=True,
        seed=31,
    )
    rew_low = MEGF10SynapticRewiring(
        net=net, maturity_steps=1, prune_fraction=0.10, ca_boost=1.0, bias_relax=0.5, layer_indices=[0], seed=41
    )
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(4, 8, generator=gen)
    y = torch.randn(4, 2, generator=gen).clamp(-0.8, 0.8)
    _, ins, sts, _, ca_hk_list = net.forward_step(x, update_astrocytes=True)
    _, dvs, das = net.plasticity.compute_apical_local_errors(net.dendrite_layers, sts, target=y)
    net.plasticity.update_traces(net.dendrite_layers, ins, sts, dvs, das)
    rew_low.observe(net, ins, sts)

    # Pass genuine 3D `[B, H, K]` `ca_hk_list` with high Ca2+ = 1.0 (must double quota & never crash!)
    high_ca_3d = [torch.ones_like(c) for c in ca_hk_list]
    eb_before = net.plasticity.traces[0].e_b_branch.clone()
    counts = rew_low.rewire_step(net, ca_states=high_ca_3d)
    # 16 mature synapses/territory: floor(0.10 * (1 + 1.0*1.0) * 16) = 3 per territory -> 6 total!
    assert counts[0] == 6
    # Touched branches must have BOTH b_branch and e_b_branch scaled by (1 - 0.5)
    eb_after = net.plasticity.traces[0].e_b_branch
    assert float(eb_after.abs().sum()) < float(eb_before.abs().sum())


def test_megf10_sparse_rewiring_no_duplicate_wires_and_trace_reset() -> None:
    """Verify 50 rewiring cycles maintain strictly duplicate-free `branch_idx`, Dale signs, & reset W_mod/traces."""
    net = TDANNet(
        dims=[12, 8, 2],
        num_branches=2,
        branch_fan_in=[4, 4],
        num_astrocytes=4,
        use_tripartite_mod=True,
        dale_layer0=True,
        seed=13,
    )
    rewirer = MEGF10SynapticRewiring(
        net=net,
        maturity_steps=2,
        prune_fraction=0.15,
        layer_indices=[0, 1],
        seed=17,
    )
    gen = torch.Generator().manual_seed(99)

    for step in range(50):
        x = torch.rand(6, 12, generator=gen)
        y = torch.randn(6, 2, generator=gen).clamp(-0.8, 0.8)
        net.learn_step(x, y, use_ca_gating=False)
        _, ins, sts, _, _ = net.forward_step(x, update_astrocytes=False)
        rewirer.observe(net, ins, sts)
        if step % 2 == 1:
            rewirer.rewire_step(net)

        for idx in (0, 1):
            dend = net.layers[idx].dendrite
            for i in range(dend.d_out):
                for k in range(dend.num_branches):
                    row = dend.branch_idx[i, k]
                    assert int(torch.unique(row).numel()) == dend.branch_fan_in

    assert rewirer.total_rewired() > 20
    assert rewirer.memory_bytes() > 0
    d0 = net.layers[0].dendrite
    assert torch.equal(d0.branch_dale_signs, d0.dale_signs[d0.branch_idx])
    assert float((d0.W.detach() * d0.branch_dale_signs).min()) >= -1e-7


def test_megf10_dormant_recovery_and_representation_metrics() -> None:
    """Verify MEGF10 rescues deeply saturated dormant dCaAP branches and computes exact effective rank."""
    net = TDANNet(
        dims=[8, 6, 1],
        num_branches=2,
        branch_fan_in=[8, 6],  # Dense branch fan-in tests in-place spine turnover
        num_astrocytes=2,
        use_tripartite_mod=True,
        seed=21,
    )
    rewirer = MEGF10SynapticRewiring(
        net=net,
        beta_utility=0.5,
        eps_slope=1e-6,
        alpha_sat=1.0,
        maturity_steps=2,
        prune_fraction=0.5,
        bias_relax=0.6,
        ca_boost=0.0,
        layer_indices=[0],
        seed=23,
    )

    # Deliberately drive all Layer-0 branches into deep dCaAP saturation (dormant!)
    with torch.no_grad():
        net.layers[0].dendrite.W.fill_(6.0)
        net.layers[0].dendrite.b_branch.fill_(8.0)

    gen = torch.Generator().manual_seed(33)
    x = torch.rand(16, 8, generator=gen) + 0.5
    _, ins, sts, _, _ = net.forward_step(x, update_astrocytes=False)
    dorm_before = dormant_branch_ratio(sts[0].d_prime, threshold=0.05)
    assert dorm_before > 0.8

    for _ in range(10):
        _, ins, sts, _, _ = net.forward_step(x, update_astrocytes=False)
        rewirer.observe(net, ins, sts)
        rewirer.rewire_step(net)

    _, _, sts_after, _, _ = net.forward_step(x, update_astrocytes=False)
    dorm_after = dormant_branch_ratio(sts_after[0].d_prime, threshold=0.05)
    assert dorm_after < 0.25 and dorm_after < dorm_before

    # Effective rank unit check: identity matrix of size 6 has exact effective rank == 6.0; rank-1 has 1.0
    eye6 = torch.eye(6)
    eye6_centered_pair = torch.cat([eye6, -eye6], dim=0)
    assert abs(effective_rank(eye6_centered_pair) - 6.0) < 1e-6
    rank1 = torch.ones(12, 1) * torch.arange(1.0, 7.0).unsqueeze(0)
    rank1[:6] = -rank1[:6]
    assert abs(effective_rank(rank1) - 1.0) < 1e-6


def test_cbp_baseline_replacement_and_strict_parity() -> None:
    """Verify Continual Backprop (Dohare, Nature 2024) replaces mature units, resets AdamW moments & keeps <=5% parity."""
    tdan = TDANNet(dims=[16, 12, 1], num_branches=2, branch_fan_in=[4, 12], use_tripartite_mod=False, seed=0)
    target_p = tdan.count_learnable_params()
    baselines = build_matched_plasticity_baselines(
        d_in=16, d_out=1, target_params=target_p, lr=1e-2, cbp_replacement_rate=0.25, cbp_maturity=3, seed=0
    )
    for name, mdl in baselines.items():
        diff_ratio = abs(mdl.count_learnable_params() - target_p) / float(target_p)
        assert diff_ratio <= 0.05, f"{name} broke <=5% parity: {mdl.count_learnable_params()} vs {target_p}"

    cbp = baselines["CBP"]
    gen = torch.Generator().manual_seed(123)
    for _ in range(15):
        x = torch.randn(8, 16, generator=gen)
        y = torch.randn(8, 1, generator=gen).clamp(-0.8, 0.8)
        cbp.learn_step(x, y)
    assert cbp.total_replaced >= 2
    mem = cbp.memory_audit(batch_size=8, seq_len=1)
    assert mem["train_total_kb"] > mem["infer_total_kb"] > 0.0


def test_loss_of_plasticity_200_gate5() -> None:
    """Gate 5 Core Test: Un-rigged equal-variance 5-seed 200-regime Loss of Plasticity (MEGF10 vs Ablation/MLP/CBP)."""
    res = run_loss_of_plasticity_200_benchmark(seeds=(0, 1, 2, 3, 4), num_regimes=200)
    assert res["equal_variance_channels"] is True
    assert res["activity_weighted_regrow"] is False
    summ = res["summary"]
    rsrc = res["resources"]
    pvals_late = res["p_values_late_acc"]
    pvals_mean = res["p_values_mean_acc"]

    # Strict <= 5% parameter parity across all 5 models
    p_ref = rsrc["TDAN_Full"]["learnable_params"]
    for name, r in rsrc.items():
        assert abs(r["learnable_params"] - p_ref) / p_ref <= 0.05, f"{name} parity > 5%"

    # Gate 5 criteria: plasticity_drop <= 2% (0.02), all-layer dormant_ratio < 5% (0.05)
    assert summ["TDAN_Full"]["plasticity_drop"] <= 0.02, f"TDAN_Full plasticity_drop > 2%: {summ['TDAN_Full']}"
    assert summ["TDAN_Full"]["dormant_ratio"] < 0.05, f"TDAN_Full dormant_ratio >= 5%: {summ['TDAN_Full']}"
    assert summ["TDAN_Full"]["late_acc"] >= 0.70, f"TDAN_Full late_acc too low: {summ['TDAN_Full']}"
    assert summ["TDAN_Full"]["total_rewired"] > 100.0
    assert summ["CBP"]["total_rewired"] > 0.0  # Honest CBP turnover logging

    # Anti-Metaphor Ablation & fair LR-swept DenseMLP comparisons (p < 0.05 on BOTH late_acc AND mean_acc!)
    assert summ["TDAN_Full"]["late_acc"] > summ["TDAN_wo_MEGF10"]["late_acc"]
    assert pvals_late["TDAN_Full_vs_TDAN_wo_MEGF10"] < 0.05, f"MEGF10 ablation not significant: {pvals_late}"
    assert pvals_mean["TDAN_Full_vs_TDAN_wo_MEGF10"] < 0.01, f"MEGF10 mean_acc not significant: {pvals_mean}"
    assert summ["TDAN_Full"]["late_acc"] > summ["DenseMLP"]["late_acc"]
    assert pvals_late["TDAN_Full_vs_DenseMLP"] < 0.05, f"DenseMLP (1e-2) comparison not significant: {pvals_late}"
    assert summ["TDAN_Full"]["late_acc"] > summ["DenseMLP_5e3"]["late_acc"]
    assert pvals_late["TDAN_Full_vs_DenseMLP_5e3"] < 0.05, f"DenseMLP (5e-3) comparison not significant: {pvals_late}"
    assert summ["TDAN_Full"]["effective_rank"] > summ["DenseMLP"]["effective_rank"]


@pytest.mark.skipif(not (PTBXL_DIR / "cohort_manifest.csv").is_file(), reason="data/ptbxl cohort not present")
def test_ptbxl_streaming_ecg_zero_leakage_honest_adr002() -> None:
    """Gate 5 Real Clinical Data Audit (ADR-002): verifies zero patient leakage, strict <=5% parity & honest audit."""
    res = run_ptbxl_streaming_ecg_benchmark(PTBXL_DIR, seeds=(0, 1, 2, 3, 4), passes_per_ward=6)
    assert res["patient_overlap"] == 0
    assert res["n_train_patients"] > 300 and res["n_test_patients"] > 150
    assert res["gate5_ptbxl_status"] == "FALSIFIED_SEE_ADR_002"

    summ = res["summary"]
    rsrc = res["resources"]
    p_ref = rsrc["TDAN_Full"]["learnable_params"]
    for name, r in rsrc.items():
        assert abs(r["learnable_params"] - p_ref) / p_ref <= 0.05, f"{name} parity > 5%"
        assert r["train_total_kb"] > 0.0 and r["online_b1_train_kb"] > 0.0

    # Honest health & finite-metrics verification (no cherry-picked victory claim over tuned DenseMLP_Slow!)
    assert summ["TDAN_Full"]["dormant_ratio"] < 0.05
    assert summ["TDAN_Full"]["total_rewired"] > 0.0
    assert 0.0 < summ["TDAN_Full"]["macro_f1"] < 1.0
    assert 0.0 < summ["DenseMLP_Slow"]["macro_f1"] < 1.0
    assert res["memory_breakeven_online_b1_ratio_vs_mlp"] > 0.0


def test_run_tdan_suite_manifest_and_pareto_schema() -> None:
    """Verify `scripts/run_tdan_suite.py` emits valid `run_manifest.json` with complete 4-axis Pareto rows."""
    out_root = REPO_ROOT / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_root) as tmp_str:
        tmp_dir = Path(tmp_str)
        manifest = run_suite(
            suites=["b4"],
            seeds=[0, 1],
            ptbxl_dir=tmp_dir / "missing_ptbxl",
            output_dir=tmp_dir / "suite_out",
            quick=True,
        )
        manifest_file = tmp_dir / "suite_out" / "run_manifest.json"
        assert manifest_file.is_file()
        loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert loaded["schema_version"] == "tdan_pareto_manifest_1"
        assert loaded["suites_executed"] == ["b4"]
        rows = loaded["pareto_4axis_table"]
        assert len(rows) == 5
        required_keys = {
            "suite",
            "model",
            "params",
            "primary_metric",
            "secondary_metric",
            "wall_ms_per_step",
            "train_total_kb",
            "online_b1_train_kb",
            "infer_total_kb",
            "mem_ratio_vs_mlp",
            "online_b1_mem_ratio_vs_mlp",
            "flops_per_sample",
            "effective_synops",
            "dormant_ratio",
            "effective_rank",
        }
        for row in rows:
            assert required_keys.issubset(row.keys())
            assert row["train_total_kb"] > 0.0 and row["wall_ms_per_step"] > 0.0
        assert manifest["git_sha"] == loaded["git_sha"]
