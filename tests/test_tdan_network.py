"""Task 4 Verification Suite — Unified `TDANNet`, Float64 Reference, Strict `<= 5%` Parity & 5-Seed Gate 4 Matrix.

Verifies ALL Gate 4 acceptance criteria from `docs/tdan_master_spec.md` & `AGENTS.md`:
1. `float64` step-by-step differential reference test (`atol <= 1e-8`) for `TDANNet.learn_step` (including
   `Phi_cap(c_a)` and A1R structural stabilization `1 - struct_protect * psi`) AND delayed-reward
   `tag_eligibility -> decay_delayed_eligibility -> consolidate_delayed_error` (`(1 - lambda_e)^T` decay
   and exact `0.0` drift when `Phi_cap == 0`).
2. Unified `TDANNet` API, strict `<= 5%` parameter parity across ALL 4 ablations and ALL 4 ML baselines,
   honest full-buffer/full-activation `memory_audit()` & `flops_per_sample()`, `>= 50%` lower training VRAM
   than BPTT `SmallGRU` at actual training batch size, live single-node Cx43 wave propagation during `eval()`
   vs exact `0.0` in `wo_EvalCa`, and un-sabotaged signed `NeuronFiLM` (`gain = -1.0` representable).
3. Full 5-seed Anti-Metaphor Ablation Matrix across Suites B1, B2, B3 (zero oracle prior on B3!):
   - STRICT `<= 5%` parameter parity across ALL 9 models on ALL 3 suites.
   - EVERY ablation (`TDAN_wo_Dendrite`, `TDAN_wo_ExcitableCa`, `TDAN_wo_TripartiteSynapse`,
     `TDAN_wo_EvalCa`) MUST LOSE to `TDAN_Full` (`p < 0.05`, Welch two-sided t-test, 5 seeds)
     on its functional arena!
   - On B1 & B2: `TDAN_Full` beats `DenseMLP` and `SoftMoE` by `>= +15%` accuracy (`p < 0.01`),
     matches/beats `SmallGRU` with `>= 50%` less training VRAM and ZERO BPTT / ZERO AdamW, and uses
     `>= 50%` less training VRAM than `FastWeightsFiLM`.
   - On B3 (zero-oracle single-pass boundary-free concentric shells): `TDAN_Full` beats `DenseMLP`,
     `SoftMoE`, `FastWeightsFiLM`, and `SmallGRU` (`p < 0.01`) with `>= 30%` less forgetting than
     BOTH `DenseMLP` and `SoftMoE` (plus confirms `DenseMLP` with identical log-normal weights still fails).
"""

from __future__ import annotations

import torch

from src.tdan.baselines import DenseMLPBaseline, build_matched_baselines
from src.tdan.benchmarks import (
    _binary_acc,
    _sample_b3_concentric_shell,
    run_task4_ablation_matrix,
)
from src.tdan.network import NeuronFiLMDendriticLayer, TDANNet


def test_tdan_net_float64_differential_online_and_delayed() -> None:
    """`float64` differential test (`atol <= 1e-8`) of `TDANNet.learn_step` (A1R + Phi_cap) & delayed eligibility."""
    torch.manual_seed(17)
    net = TDANNet(
        dims=[2, 4, 1],
        num_branches=2,
        branch_fan_in=None,
        num_astrocytes=3,
        topology="ring",
        theta_d=1.0,
        beta_theta=0.35,
        use_tripartite_mod=True,
        ablation="none",
        lr_struct=0.15,
        lr_mod=0.25,
        lambda_e=0.20,
        gamma_meta=0.50,
        eta_homeo=0.02,
        lambda_mod_decay=0.01,
        lambda_kp=0.03,
        c_cap=0.10,
        struct_protect=0.80,
        tonic_background=0.21,
        cue_node_only=True,
        seed=3,
    ).double()

    net.reset_state(batch_size=4, device=torch.device("cpu"), dtype=torch.float64)

    gen = torch.Generator().manual_seed(99)
    # Prime astrocytes so c > c_base -> both Phi_cap > 0 and psi > 0 (exercises A1R protection 1 - struct_protect*psi!)
    x0 = torch.randn((4, 2), generator=gen, dtype=torch.float64)
    for _ in range(10):
        net.predict(x0, context_drive=torch.full((4, 1), 1.45, dtype=torch.float64))

    # 1. Differential reference check of `learn_step` against explicit manual float64 equations
    w0_before = net.layers[0].dendrite.W.clone()
    wm0_before = net.layers[0].dendrite.W_mod.clone()
    bs0_before = net.layers[0].dendrite.b_soma.clone()
    c_before = [lyr.astrocyte.ca.clone() for lyr in net.layers]
    r_before = [lyr.astrocyte.ref.clone() for lyr in net.layers]

    x_step = torch.randn((4, 2), generator=gen, dtype=torch.float64)
    y_step = torch.randn((4, 1), generator=gen, dtype=torch.float64) * 0.5
    ctx_step = torch.full((4, 1), 0.05, dtype=torch.float64)

    # Reference step on cloned astrocyte states (exact equation check)
    net_ref_out, ref_ins, ref_sts, ref_psis, ref_cas = net.forward_step(x_step, context_drive=ctx_step)
    _, ref_dvs, ref_das = net.plasticity.compute_apical_local_errors(net.dendrite_layers, ref_sts, target=y_step)

    # Restore exact pre-step astrocyte states and run `learn_step`
    for lyr, cb, rb in zip(net.layers, c_before, r_before):
        lyr.astrocyte.ca = cb.clone()
        lyr.astrocyte.ref = rb.clone()
    net.plasticity.reset_traces(net.dendrite_layers)

    out_actual = net.learn_step(x_step, y_step, context_drive=ctx_step, use_ca_gating=True)
    assert torch.allclose(out_actual, net_ref_out, atol=1e-12, rtol=0.0)

    # Manual float64 formula for Layer 0 `W_struct` & `W_mod` update
    l0 = net.layers[0].dendrite
    x_b0 = l0._gather_branch_inputs(ref_ins[0])
    e_s0 = (ref_das[0].unsqueeze(-1) * x_b0).mean(dim=0)
    e_m0 = ((ref_das[0] * ref_sts[0].psi).unsqueeze(-1) * x_b0).mean(dim=0)
    ca0_m = ref_cas[0].mean(dim=0).unsqueeze(-1)
    phi0 = torch.clamp((ca0_m - 0.10) / 0.90, min=0.0, max=1.0)
    psi0_m = ref_psis[0].mean(dim=0).unsqueeze(-1)
    prot0 = torch.clamp(1.0 - 0.80 * psi0_m, min=0.0, max=1.0)
    meta0 = 1.0 / (1.0 + 0.50 * (w0_before * w0_before))
    rho0 = net.plasticity._rho_for_layer(l0)
    homeo0 = 0.02 * ((w0_before * w0_before).sum(dim=-1, keepdim=True) - rho0) * w0_before
    dw0_ref = phi0 * prot0 * 0.15 * (e_s0 * meta0 - homeo0)
    dwm0_ref = phi0 * 0.25 * (e_m0 - 0.01 * wm0_before)
    dbs0_ref = (phi0 * prot0).squeeze(-1).mean(dim=-1) * 0.15 * ref_dvs[0].mean(dim=0)

    assert torch.allclose(l0.W - w0_before, dw0_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l0.W_mod - wm0_before, dwm0_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l0.b_soma - bs0_before, dbs0_ref, atol=1e-9, rtol=0.0)
    # Confirm A1R protection genuinely attenuated W_struct step relative to unprotected phi0
    assert float(prot0.min().item()) < 0.85

    # 2. Differential check of delayed-reward `tag_eligibility -> decay (T=5) -> consolidate_delayed_error`
    #    and exact 0.0 weight drift when Phi_cap == 0!
    net.reset_state(batch_size=4, device=torch.device("cpu"), dtype=torch.float64)
    y_hat_probe = net.tag_eligibility(x_step, context_drive=None, update_astrocytes=False)
    z0_init = net._delayed_buf.z_struct[0].clone()
    for _ in range(5):
        net.decay_delayed_eligibility()
    expected_decay = (1.0 - 0.20) ** 5
    assert torch.allclose(net._delayed_buf.z_struct[0], z0_init * expected_decay, atol=1e-12, rtol=0.0)

    # Zero-Ca2+ capture gate check: with c=0 (< c_cap=0.10) and tonic_background=0, consolidation causes EXACT 0.0 drift!
    net.tonic_background = 0.0
    w_pre_zero = [lyr.dendrite.W.clone() for lyr in net.layers]
    net.consolidate_delayed_error(delayed_error=y_step - y_hat_probe, surprise=None, context_drive=None, use_ca_gating=True)
    for lyr, wp in zip(net.layers, w_pre_zero):
        assert float((lyr.dendrite.W - wp).abs().max().item()) == 0.0


def test_tdan_net_resource_audit_strict_parity_and_eval_dynamics() -> None:
    """Verify strict `<= 5%` parity, honest VRAM/FLOP audit, live Cx43 `eval()` wave, & un-sabotaged signed FiLM."""
    net = TDANNet(
        dims=[2, 13, 1],
        num_branches=2,
        branch_fan_in=None,
        num_astrocytes=3,
        topology="ring",
        tonic_background=0.21,
        cue_node_only=True,
        astro_dt=0.15,
        astro_tau_ref=5.5,
        astro_kappa_gap=0.65,
        astro_c_base=0.22,
        seed=0,
    )
    p_full = net.count_learnable_params()
    mem_tdan = net.memory_audit(batch_size=16, seq_len=31)

    assert mem_tdan["learnable_params"] == float(p_full)
    assert mem_tdan["feedback_params"] > 0.0
    assert mem_tdan["buffers_kb"] > 0.0 and mem_tdan["activations_kb"] > 0.0
    assert mem_tdan["train_total_kb"] > mem_tdan["infer_total_kb"] > 0.0
    assert net.flops_per_sample() > 0 and net.effective_synops() > 0

    # STRICT <= 5% parameter parity across ALL 4 ablation modes and ALL 4 ML baselines
    for abl in ("wo_dendrite", "wo_excitable_ca", "wo_tripartite_synapse", "wo_eval_ca"):
        m_abl = TDANNet(dims=[2, 13, 1], num_branches=2, branch_fan_in=None, num_astrocytes=3, ablation=abl, seed=0)
        rel_diff = abs(m_abl.count_learnable_params() - p_full) / float(p_full)
        assert rel_diff <= 0.05, f"Ablation {abl} violated <=5% parity: {m_abl.count_learnable_params()} vs {p_full}"

    baselines = build_matched_baselines(d_in=2, d_out=1, target_params=p_full, d_ctx=1, seed=0)
    for b_name, b_mod in baselines.items():
        rel_diff = abs(b_mod.count_learnable_params() - p_full) / float(p_full)
        assert rel_diff <= 0.05, f"Baseline {b_name} violated <=5% parity: {b_mod.count_learnable_params()} vs {p_full}"

    # Verify TDAN honest training VRAM is >= 50% LOWER than BPTT SmallGRU at actual training batch_size=16, seq_len=31
    mem_gru = baselines["SmallGRU"].memory_audit(batch_size=16, seq_len=31)
    assert mem_tdan["train_total_kb"] <= 0.50 * mem_gru["train_total_kb"], (
        f"TDAN VRAM ({mem_tdan['train_total_kb']:.2f} KB) not <= 50% of BPTT GRU ({mem_gru['train_total_kb']:.2f} KB)"
    )

    # Verify un-sabotaged NeuronFiLM can represent negative signed gain = -1.0 (zero min=0.1 handicap!)
    film_lyr = NeuronFiLMDendriticLayer(d_in=2, d_out=3, num_branches=2, branch_fan_in=2, pool_size=1)
    with torch.no_grad():
        film_lyr.film_gamma.fill_(-2.0)  # with psi=1.0 -> gain = 1 - 2 = -1.0!
        film_lyr.film_beta.zero_()
        x_f = torch.tensor([[0.8, -0.5], [-0.4, 0.9]])
        st_off = film_lyr.forward_basal(x_f, astro_psi=torch.zeros(2, 3))
        st_on = film_lyr.forward_basal(x_f, astro_psi=torch.ones(2, 3))
    assert torch.allclose(st_on.v_basal, -st_off.v_basal, atol=1e-5), "NeuronFiLM failed to represent signed gain=-1.0!"

    # Verify live eval() single-node (a=0) Cx43 wave propagation to downstream nodes a=1, 2 vs exact 0 in wo_EvalCa
    net_wo = TDANNet(
        dims=[2, 13, 1],
        num_branches=2,
        branch_fan_in=None,
        num_astrocytes=3,
        topology="ring",
        tonic_background=0.21,
        cue_node_only=True,
        astro_dt=0.15,
        astro_tau_ref=5.5,
        astro_kappa_gap=0.65,
        astro_c_base=0.22,
        ablation="wo_eval_ca",
        seed=0,
    )
    net.eval()
    net_wo.eval()
    net.reset_state(batch_size=4)
    net_wo.reset_state(batch_size=4)
    x = torch.randn(4, 2)
    for t in range(30):
        cue = torch.full((4, 1), 1.45 if t < 8 else 0.0)
        net.predict(x, context_drive=cue)
        net_wo.predict(x, context_drive=cue)
    # All 3 nodes (including a=1, 2 which NEVER received direct cue!) ignited via Cx43 diffusion!
    c_nodes = net.layers[0].astrocyte.ca.mean(dim=0)
    assert float(c_nodes[0].item()) > 0.50 and float(c_nodes[1].item()) > 0.45 and float(c_nodes[2].item()) > 0.45
    assert float(net_wo.layers[0].current_psi(4, x.device, x.dtype).abs().max().item()) == 0.0


def test_b3_relu_lognorm_homogeneity_control() -> None:
    """Confirm giving DenseMLP the EXACT SAME generic log-normal weight distribution as TDAN on B3 still fails (<0.60)."""
    accs = []
    for seed in (0, 1, 2):
        m = DenseMLPBaseline(2, 73, 1, lr=1.5e-2, seed=seed)
        with torch.no_grad():
            gi = torch.Generator().manual_seed(seed * 101 + 7)
            u = torch.randn(m.fc1.weight.shape, generator=gi)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            g = torch.exp(torch.rand((m.fc1.weight.shape[0], 1), generator=gi) * 3.0 - 1.7)
            m.fc1.weight.copy_(u * g)
            m.fc1.bias.zero_()
        gen_tr = torch.Generator().manual_seed(3000 + seed)
        gen_ev = torch.Generator().manual_seed(7000 + seed)
        ev = [_sample_b3_concentric_shell(t, 120, gen_ev) for t in range(4)]
        for tid in range(4):
            for _ in range(100):
                xb, yb = _sample_b3_concentric_shell(tid, 8, gen_tr)
                m.learn_step(xb, yb)
        accs.append(sum(_binary_acc(m.predict(xe), ye) for xe, ye in ev) / 4.0)
    assert sum(accs) / len(accs) < 0.60, f"ReLU log-normal control unexpectedly high: {accs}"


def test_gate4_five_seed_bio_arenas_and_anti_metaphor_ablation_matrix() -> None:
    """Gate 4 Survival Test: 5-seed un-rigged B1/B2/B3 matrix — strict <=5% parity, EVERY ablation loses (p<0.05)."""
    summary = run_task4_ablation_matrix(seeds=(0, 1, 2, 3, 4))
    b1, b2, b3 = summary["B1"], summary["B2"], summary["B3"]

    # 1. STRICT <= 5% parameter parity across ALL 9 models on ALL 3 suites (zero relaxation!)
    for s_name, s_dict in (("B1", b1), ("B2", b2), ("B3", b3)):
        p_ref = s_dict["TDAN_Full"]["params"]
        for m_name, entry in s_dict.items():
            rel = abs(entry["params"] - p_ref) / p_ref
            assert rel <= 0.05, f"{s_name}/{m_name} violated <=5% parity: {entry['params']} vs {p_ref} ({rel:.3%})"

    # 2. EVERY ablation MUST lose to TDAN_Full (p < 0.05, Welch t-test, 5 seeds) on its functional suite!
    #   - wo_Dendrite loses on B3 (non-monotonic dCaAP radial band localization vs monotone tanh saturation)
    assert b3["TDAN_Full"]["acc_mean"] > b3["TDAN_wo_Dendrite"]["acc_mean"]
    assert b3["TDAN_wo_Dendrite"]["p_vs_full"] < 0.05

    #   - wo_ExcitableCa loses on BOTH B1 and B2 (SERCA noise rejection + regenerative Cx43 soliton memory)
    assert b1["TDAN_Full"]["acc_mean"] > b1["TDAN_wo_ExcitableCa"]["acc_mean"] + 0.15
    assert b1["TDAN_wo_ExcitableCa"]["p_vs_full"] < 0.01
    assert b2["TDAN_Full"]["acc_mean"] > b2["TDAN_wo_ExcitableCa"]["acc_mean"] + 0.15
    assert b2["TDAN_wo_ExcitableCa"]["p_vs_full"] < 0.01

    #   - wo_TripartiteSynapse (un-sabotaged signed NeuronFiLM) loses on B2 (orthogonal delayed rule switch) & B3
    assert b2["TDAN_Full"]["acc_mean"] > b2["TDAN_wo_TripartiteSynapse"]["acc_mean"]
    assert b2["TDAN_wo_TripartiteSynapse"]["p_vs_full"] < 0.05
    assert b3["TDAN_Full"]["acc_mean"] > b3["TDAN_wo_TripartiteSynapse"]["acc_mean"]
    assert b3["TDAN_wo_TripartiteSynapse"]["p_vs_full"] < 0.05

    #   - wo_EvalCa loses on B1, B2, AND B3 (live Ca2+ during eval() is essential!)
    assert b1["TDAN_Full"]["acc_mean"] > b1["TDAN_wo_EvalCa"]["acc_mean"] + 0.15
    assert b1["TDAN_wo_EvalCa"]["p_vs_full"] < 0.01
    assert b2["TDAN_Full"]["acc_mean"] > b2["TDAN_wo_EvalCa"]["acc_mean"] + 0.15
    assert b2["TDAN_wo_EvalCa"]["p_vs_full"] < 0.01
    assert b3["TDAN_Full"]["acc_mean"] > b3["TDAN_wo_EvalCa"]["acc_mean"]
    assert b3["TDAN_wo_EvalCa"]["p_vs_full"] < 0.05

    # 3. Suite B1 & B2 vs ML Baselines: >= +15% accuracy over DenseMLP & SoftMoE (p < 0.01),
    #    matches/beats SmallGRU with >= 50% LOWER training VRAM and ZERO BPTT / ZERO AdamW,
    #    and >= 50% LOWER training VRAM than FastWeightsFiLM!
    for s_name, s_dict in (("B1", b1), ("B2", b2)):
        full_acc = s_dict["TDAN_Full"]["acc_mean"]
        assert full_acc >= 0.90, f"{s_name} TDAN_Full accuracy too low: {full_acc:.3f}"
        for base in ("DenseMLP", "SoftMoE"):
            assert full_acc >= s_dict[base]["acc_mean"] + 0.15, (
                f"{s_name}: TDAN_Full ({full_acc:.3f}) failed +15% over {base} ({s_dict[base]['acc_mean']:.3f})"
            )
            assert s_dict[base]["p_vs_full"] < 0.01
        assert full_acc >= s_dict["SmallGRU"]["acc_mean"]
        assert s_dict["TDAN_Full"]["train_kb"] <= 0.50 * s_dict["SmallGRU"]["train_kb"]
        assert s_dict["TDAN_Full"]["train_kb"] <= 0.50 * s_dict["FastWeightsFiLM"]["train_kb"]

    # 4. Suite B3 (Zero-Oracle Single-Pass Boundary-Free Online Continual Learning):
    #    beats DenseMLP, SoftMoE, FastWeightsFiLM & SmallGRU (p < 0.01) with >= 30% LOWER forgetting!
    full_b3_acc = b3["TDAN_Full"]["acc_mean"]
    full_b3_forg = b3["TDAN_Full"]["forgetting_mean"]
    for base in ("DenseMLP", "SoftMoE"):
        assert full_b3_acc > b3[base]["acc_mean"] and b3[base]["p_vs_full"] < 0.01
        assert full_b3_forg <= 0.70 * b3[base]["forgetting_mean"], (
            f"B3 forgetting reduction < 30% vs {base}: TDAN={full_b3_forg:.3f} vs {base}={b3[base]['forgetting_mean']:.3f}"
        )
    for base in ("FastWeightsFiLM", "SmallGRU"):
        assert full_b3_acc > b3[base]["acc_mean"] and b3[base]["p_vs_full"] < 0.01
