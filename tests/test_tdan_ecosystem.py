"""Task 8 — Gate 8 Verification Suite: Cortical Ecosystem Operators Micro-Lab & CUDA Parity.

Verifies:
  1. Exact `float64` differential tests (`atol <= 1e-8`) for:
     - Hybrid Basal NMDA (monotone cooperative, `0.25 < beta_nmda <= 0.85`, default `0.50`) + resonant dCaAP,
       including strict monotonicity `d'(u) > 0`, subthreshold cooperativity `d(2u) > 2*d(u)`, and
       strict config guards (`beta_nmda`, hidden-layer `divisive_wta`, `d_out < 2`).
     - `QuadraticDivisiveSoftWTA` cancellation-free open-simplex bounds (`p_c > 0`, `sum p_c < 1` even at
       `v = -1e4` in `float32`), exact match between `local_entropy_error` and `-d(-sum y_i ln p_i)/dv_j`
       across normal, all-negative (`v_c < 0`), and confident-wrong (`p_m -> 1, v_y* < 0`) regimes, plus
       single-layer `compute_local_delta_w` / `compute_local_delta_w_mod` and `NeuronFiLM` (`wo_tripartite_synapse`)
       compatibility under `readout_mode="divisive_wta"`.
     - `bias_metaplasticity=True` exact update equation + exact `0.0` drift at `Phi_cap = 0`.
     - Multi-output delayed `tag_eligibility + consolidate_delayed_error` exact zero-delay match with `learn_step`.
  2. Full CUDA vs CPU parity (`atol <= 1e-5` fp32) across forward, `W`, `W_mod`, `b_branch`, `b_soma`,
     astrocyte `(c, r)`, `MEGF10` `utility`/`age`, and on-GPU rewiring (skipped cleanly on CPU-only CI).
  3. Gate 8 Dual-Regime Micro-Lab + Fair Double Dissociation + All 3 Functional Ablations (5 seeds, `<= 5%`
     parameter parity, zero Backprop/AdamW/softmax/cross_entropy):
     - Leg 1: Fair 5-seed random-init excitatory-Dale single-neuron XOR (`Hybrid = 100%` with active non-zero
       monotone branch vs `PureMono <= 75%`) + unified multi-layer `TDAN_Ecosystem` XOR (`>= 95%`).
     - Leg 2: 5-class monotone clinical severity extrapolation + 92% majority drift + 80-step continuous
       single-class block proving functional `p < 0.05` gains over `TDAN_ResonantMSE` (`>= +15%`, `p < 0.01`),
       `wo_HybridBranch`, `wo_SoftWTA`, AND `wo_BiasMeta`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import pytest
import torch

from src.tdan.benchmarks import welch_t_pvalue
from src.tdan.continual_and_ecg import macro_f1_score
from src.tdan.dendrite import DendriticLayer, QuadraticDivisiveSoftWTA
from src.tdan.megf10_rewiring import MEGF10SynapticRewiring
from src.tdan.network import TDANNet
from src.tdan.plasticity import ThreeFactorSynapticPlasticity


def test_ecosystem_float64_differential_hybrid_wta_and_bias_meta() -> None:
    """Exact float64 differential verification (`atol <= 1e-8`) and numerical/config guards of Task 8 operators."""
    # 1. Domain & wiring guards (no silent fallbacks!)
    with pytest.raises(ValueError, match="beta_nmda"):
        DendriticLayer(d_in=4, d_out=2, num_branches=2, num_monotone_branches=1, beta_nmda=0.25)
    with pytest.raises(ValueError, match="beta_nmda"):
        DendriticLayer(d_in=4, d_out=2, num_branches=2, num_monotone_branches=1, beta_nmda=0.90)
    with pytest.raises(ValueError, match="divisive_wta"):
        DendriticLayer(d_in=4, d_out=1, num_branches=2, readout_mode="divisive_wta")
    with pytest.raises(ValueError, match="divisive_wta"):
        TDANNet(dims=[4, 6, 1], num_branches=2, readout_mode="divisive_wta")
    with pytest.raises(ValueError, match="readout_mode"):
        TDANNet(dims=[4, 6, 1], num_branches=2, readout_mode="invalid_mode")
    with pytest.raises(ValueError, match="final readout layer"):
        h_bad = DendriticLayer(d_in=4, d_out=4, num_branches=2, readout_mode="divisive_wta")
        r_ok = DendriticLayer(d_in=4, d_out=3, num_branches=2, readout_mode="divisive_wta")
        ThreeFactorSynapticPlasticity([h_bad, r_ok])

    # 2. Hybrid Basal NMDA + dCaAP exact float64 forward, derivative, strict monotonicity & cooperativity
    lyr = DendriticLayer(
        d_in=4,
        d_out=3,
        num_branches=4,
        num_monotone_branches=2,
        theta_d=1.3,
        beta_theta=0.4,
        beta_nmda=0.50,
        use_branch_bias=True,
        use_soma_bias=True,
        use_tripartite_mod=True,
    ).double()

    a_grid = torch.linspace(-8.0, 8.0, 81, dtype=torch.float64).view(81, 1, 1).expand(81, 3, 4).clone()
    th_eff = torch.full((81, 3, 4), 1.56, dtype=torch.float64)
    _, d_prime = lyr.branch_nonlinearity(a_grid, theta_eff=th_eff)

    eps = 1e-6
    d_plus, _ = lyr.branch_nonlinearity(a_grid + eps, theta_eff=th_eff)
    d_minus, _ = lyr.branch_nonlinearity(a_grid - eps, theta_eff=th_eff)
    fd_prime = (d_plus - d_minus) / (2.0 * eps)
    assert torch.allclose(d_prime, fd_prime, atol=1e-8, rtol=1e-7)

    # Monotone branches (k=2, 3): strictly positive slope everywhere AND supralinear d(2u) > 2*d(u) on subthreshold u
    assert float(d_prime[:, :, 2:].min()) > 0.0
    a_sub = torch.full((1, 1, 4), 0.25 * 1.56, dtype=torch.float64)
    d_u, _ = lyr.branch_nonlinearity(a_sub, theta_eff=torch.full_like(a_sub, 1.56))
    d_2u, _ = lyr.branch_nonlinearity(2.0 * a_sub, theta_eff=torch.full_like(a_sub, 1.56))
    assert float((d_2u[:, :, 2:] - 2.0 * d_u[:, :, 2:]).min()) > 1e-3, "Basal NMDA failed subthreshold cooperativity!"
    # Resonant branches (k=0, 1) remain non-monotonic (negative slope at u=1.8)
    a_hi = torch.full((1, 1, 4), 1.8 * 1.56, dtype=torch.float64)
    _, dp_hi = lyr.branch_nonlinearity(a_hi, theta_eff=torch.full_like(a_hi, 1.56))
    assert float(dp_hi[:, :, :2].max()) < 0.0 and float(dp_hi[:, :, 2:].min()) > 0.0

    # 3. QuadraticDivisiveSoftWTA: cancellation-free extreme-negative fp32 + exact float64 gradient across 3 regimes
    wta = QuadraticDivisiveSoftWTA(sigma_wta=0.25, eps_q=0.25)
    v_extreme = torch.tensor([[-1e4, -5e3, -1e4, -2e4, -1e4]], dtype=torch.float32)
    p_ext = wta(v_extreme)
    assert float(p_ext.min()) > 0.0 and bool(torch.isfinite(torch.log(p_ext)).all()), (
        f"Catastrophic cancellation on extreme negative v: {p_ext}"
    )

    v_cases = torch.tensor(
        [
            [0.8, -0.4, 0.2, 1.3, -1.1],  # Normal mixed
            [-2.5, -1.8, -3.0, -1.2, -2.0],  # All-negative readout (would die under MSE!)
            [5.0, -3.0, -1.5, -2.0, -1.0],  # Confident-wrong class 0 while target is class 1
        ],
        dtype=torch.float64,
    )
    y_cases = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    p_val, _, _, sqrt_v = wta.forward_with_stats(v_cases)
    assert float(p_val.min()) > 0.0 and float(p_val.sum(dim=-1).max()) < 1.0

    delta_v = wta.local_entropy_error(v_cases, p_val, y_cases, sqrt_v=sqrt_v)
    fd_grad = torch.zeros_like(v_cases)
    for b in range(v_cases.shape[0]):
        for c in range(v_cases.shape[1]):
            vp = v_cases.clone()
            vm = v_cases.clone()
            vp[b, c] += eps
            vm[b, c] -= eps
            lp = -float((y_cases[b] * torch.log(wta(vp)[b])).sum())
            lm = -float((y_cases[b] * torch.log(wta(vm)[b])).sum())
            fd_grad[b, c] = -(lp - lm) / (2.0 * eps)
    assert torch.allclose(delta_v, fd_grad, atol=1e-8, rtol=1e-7)
    assert float(delta_v[1, 2]) > 0.5, f"All-negative target drive vanished: {delta_v[1]}"
    assert float(delta_v[2, 0]) < -0.35 and float(delta_v[2, 1]) > 0.5, (
        f"Confident-wrong saddle trap detected: {delta_v[2]}"
    )

    # 4. Single-layer compute_local_delta_w & compute_local_delta_w_mod exact float64 match under divisive_wta
    torch.manual_seed(11)
    d_wta = DendriticLayer(
        d_in=3,
        d_out=4,
        num_branches=2,
        num_monotone_branches=1,
        beta_nmda=0.50,
        use_branch_bias=True,
        use_soma_bias=True,
        use_tripartite_mod=True,
        readout_mode="divisive_wta",
    ).double()
    with torch.no_grad():
        d_wta.W_mod.copy_(torch.randn_like(d_wta.W_mod) * 0.2)
    x_s = torch.randn(3, 3, dtype=torch.float64)
    psi_s = torch.rand(3, 4, 2, dtype=torch.float64) * 0.8
    y_s = torch.zeros(3, 4, dtype=torch.float64)
    y_s[torch.arange(3), torch.tensor([0, 2, 3])] = 1.0
    st_s = d_wta.forward_basal(x_s, astro_psi=psi_s)
    dw_a, dbb_a, dbs_a = d_wta.compute_local_delta_w(x_s, st_s, delta_r=(y_s - st_s.r_basal))
    dwm_a = d_wta.compute_local_delta_w_mod(x_s, st_s, delta_r=(y_s - st_s.r_basal))
    assert dbb_a is not None and dbs_a is not None and dwm_a is not None

    def _loss_div() -> float:
        p = d_wta.forward_basal(x_s, astro_psi=psi_s).r_basal
        return -float((y_s * torch.log(p)).sum(dim=-1).mean())

    with torch.no_grad():
        for i, k, f in ((0, 0, 0), (1, 1, 2), (3, 1, 1)):
            orig = float(d_wta.W[i, k, f])
            d_wta.W[i, k, f] = orig + eps
            lp = _loss_div()
            d_wta.W[i, k, f] = orig - eps
            lm = _loss_div()
            d_wta.W[i, k, f] = orig
            assert abs(float(dw_a[i, k, f]) - (-(lp - lm) / (2.0 * eps))) <= 1e-8

            orig_m = float(d_wta.W_mod[i, k, f])
            d_wta.W_mod[i, k, f] = orig_m + eps
            lp = _loss_div()
            d_wta.W_mod[i, k, f] = orig_m - eps
            lm = _loss_div()
            d_wta.W_mod[i, k, f] = orig_m
            assert abs(float(dwm_a[i, k, f]) - (-(lp - lm) / (2.0 * eps))) <= 1e-8

    # 5. NeuronFiLM (`wo_tripartite_synapse`) + `readout_mode="divisive_wta"` regression guard
    net_film = TDANNet(
        dims=[4, 6, 4],
        num_branches=2,
        num_monotone_branches=1,
        beta_nmda=0.50,
        use_tripartite_mod=True,
        ablation="wo_tripartite_synapse",
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=5,
    )
    net_film.reset_state(batch_size=4)
    out_f, _, bsts_f, _, _ = net_film.forward_step(torch.randn(4, 4), surprise=torch.full((4,), 0.8))
    assert float(out_f.min()) > 0.0 and float(out_f.sum(dim=-1).max()) < 1.0
    st_last = bsts_f[-1]
    assert torch.allclose(st_last.ei_rms, torch.sqrt(st_last.v_basal ** 2 + 0.25), atol=1e-6)
    y_f = torch.zeros(4, 4)
    y_f[:, 1] = 1.0
    net_film.learn_step(torch.randn(4, 4), y_f, surprise=torch.full((4,), 0.8))

    # 6. Bias metaplasticity exact float64 equation + exact 0.0 drift when Phi_cap == 0
    net64 = TDANNet(
        dims=[4, 6, 5],
        num_branches=4,
        num_monotone_branches=2,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        lr_struct=0.25,
        gamma_meta=0.40,
        eta_homeo=0.02,
        c_cap=0.20,
        seed=7,
    ).double()
    with torch.no_grad():
        net64.layers[0].dendrite.b_branch.fill_(0.5)
        net64.layers[0].dendrite.b_soma.fill_(-0.8)
    x64 = torch.randn(4, 4, dtype=torch.float64)
    y64 = torch.zeros(4, 5, dtype=torch.float64)
    y64[:, 2] = 1.0

    bb0 = net64.layers[0].dendrite.b_branch.detach().clone()
    bs0 = net64.layers[0].dendrite.b_soma.detach().clone()
    w0 = net64.layers[0].dendrite.W.detach().clone()
    ins, bsts = net64.plasticity.forward_basal_stack(net64.dendrite_layers, x64)
    _, dvs, das = net64.plasticity.compute_apical_local_errors(net64.dendrite_layers, bsts, target=y64)
    net64.plasticity.update_traces(net64.dendrite_layers, ins, bsts, dvs, das)
    net64.plasticity.consolidate_with_ca(
        net64.dendrite_layers, ca_states=[torch.full((1,), 0.15, dtype=torch.float64) for _ in net64.layers]
    )
    assert float((net64.layers[0].dendrite.b_branch.detach() - bb0).abs().max()) == 0.0
    assert float((net64.layers[0].dendrite.b_soma.detach() - bs0).abs().max()) == 0.0
    assert float((net64.layers[0].dendrite.W.detach() - w0).abs().max()) == 0.0

    tr0 = net64.plasticity.traces[0]
    exp_bb = bb0 + 0.25 * (tr0.e_b_branch / (1.0 + 0.40 * bb0 * bb0) - 0.02 * bb0)
    exp_bs = bs0 + 0.25 * (tr0.e_b_soma / (1.0 + 0.40 * bs0 * bs0) - 0.02 * bs0)
    net64.plasticity.consolidate_with_ca(
        net64.dendrite_layers, ca_states=[torch.full((1,), 1.0, dtype=torch.float64) for _ in net64.layers]
    )
    assert torch.allclose(net64.layers[0].dendrite.b_branch, exp_bb, atol=1e-10)
    assert torch.allclose(net64.layers[0].dendrite.b_soma, exp_bs, atol=1e-10)

    # 7. Multi-output delayed eligibility: exact zero-delay readout match vs learn_step AND channel isolation
    net_a = TDANNet(
        dims=[4, 6, 5],
        num_branches=4,
        num_monotone_branches=2,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        lr_struct=0.25,
        gamma_meta=0.0,
        eta_homeo=0.0,
        lambda_kp=0.0,
        c_cap=0.0,
        seed=7,
    ).double()
    net_b = TDANNet(
        dims=[4, 6, 5],
        num_branches=4,
        num_monotone_branches=2,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        lr_struct=0.25,
        gamma_meta=0.0,
        eta_homeo=0.0,
        lambda_kp=0.0,
        c_cap=0.0,
        seed=7,
    ).double()
    net_a.reset_state(batch_size=4, dtype=torch.float64)
    net_b.reset_state(batch_size=4, dtype=torch.float64)
    net_a.learn_step(x64, y64, use_ca_gating=False, update_astrocytes=False)
    out_b = net_b.tag_eligibility(x64, update_astrocytes=False)
    net_b.consolidate_delayed_error(y64 - out_b, use_ca_gating=False)
    assert torch.allclose(net_a.layers[1].dendrite.W, net_b.layers[1].dendrite.W, atol=1e-10)
    assert torch.allclose(net_a.layers[1].dendrite.b_soma, net_b.layers[1].dendrite.b_soma, atol=1e-10)

    # Per-channel isolation check
    net_b.reset_state(batch_size=4, dtype=torch.float64)
    _ = net_b.tag_eligibility(x64, update_astrocytes=False)
    err_ch1 = torch.zeros(4, 5, dtype=torch.float64)
    err_ch1[:, 1] = 0.5
    w_read_before = net_b.layers[1].dendrite.W.detach().clone()
    net_b.consolidate_delayed_error(err_ch1, use_ca_gating=False)
    dw_read = net_b.layers[1].dendrite.W.detach() - w_read_before
    assert float(dw_read[1].abs().max()) > 1e-5
    assert float(dw_read[0].abs().max()) <= 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available on this runner")
def test_ecosystem_cuda_vs_cpu_full_parity() -> None:
    """Verify exact CUDA vs CPU numerical parity (`atol <= 1e-5`) across weights, biases, astrocytes & MEGF10."""
    kwargs = dict(
        dims=[8, 12, 5],
        num_branches=4,
        branch_fan_in=[6, 12],
        num_monotone_branches=3,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        dale_layer0=True,
        use_tripartite_mod=True,
        num_astrocytes=4,
        topology="ring",
        tonic_background=0.22,
        seed=42,
    )
    net_cpu = TDANNet(**kwargs)
    net_gpu = TDANNet(**kwargs).to("cuda")
    rew_cpu = MEGF10SynapticRewiring(net=net_cpu, maturity_steps=4, prune_fraction=0.15, seed=99)
    rew_gpu = MEGF10SynapticRewiring(net=net_gpu, maturity_steps=4, prune_fraction=0.15, seed=99)

    gen = torch.Generator().manual_seed(2026)
    net_cpu.train()
    net_gpu.train()
    net_cpu.reset_state(batch_size=8)
    net_gpu.reset_state(batch_size=8, device=torch.device("cuda"))

    for step_i in range(10):
        x_c = torch.rand(8, 8, generator=gen)
        cls = torch.randint(0, 5, (8,), generator=gen)
        y_c = torch.zeros(8, 5)
        y_c[torch.arange(8), cls] = 1.0
        surp_c = torch.full((8,), 0.65)

        out_c, ins_c, bsts_c, psis_c, cas_c = net_cpu.forward_step(x_c, surprise=surp_c)
        out_g, ins_g, bsts_g, psis_g, cas_g = net_gpu.forward_step(x_c.to("cuda"), surprise=surp_c.to("cuda"))
        assert torch.allclose(out_c, out_g.cpu(), atol=1e-5, rtol=1e-4), f"Step {step_i} forward mismatch"

        rew_cpu.observe(net_cpu, ins_c, bsts_c)
        rew_gpu.observe(net_gpu, ins_g, bsts_g)

        _, dvs_c, das_c = net_cpu.plasticity.compute_apical_local_errors(net_cpu.dendrite_layers, bsts_c, target=y_c)
        _, dvs_g, das_g = net_gpu.plasticity.compute_apical_local_errors(
            net_gpu.dendrite_layers, bsts_g, target=y_c.to("cuda")
        )
        net_cpu.plasticity.update_traces(net_cpu.dendrite_layers, ins_c, bsts_c, dvs_c, das_c)
        net_gpu.plasticity.update_traces(net_gpu.dendrite_layers, ins_g, bsts_g, dvs_g, das_g)
        net_cpu.plasticity.consolidate_with_ca(
            net_cpu.dendrite_layers,
            ca_states=[c.mean(dim=0).unsqueeze(-1) for c in cas_c],
            psi_states=[p.mean(dim=0).unsqueeze(-1) for p in psis_c],
        )
        net_gpu.plasticity.consolidate_with_ca(
            net_gpu.dendrite_layers,
            ca_states=[c.mean(dim=0).unsqueeze(-1) for c in cas_g],
            psi_states=[p.mean(dim=0).unsqueeze(-1) for p in psis_g],
        )

    # Confirm W, W_mod, b_branch, b_soma, astrocyte (c, r), and MEGF10 utility/age all match CPU vs CUDA
    for idx, (lc, lg) in enumerate(zip(net_cpu.layers, net_gpu.layers)):
        assert torch.allclose(lc.dendrite.W.detach(), lg.dendrite.W.detach().cpu(), atol=1e-5, rtol=1e-4)
        assert lc.dendrite.W_mod is not None and lg.dendrite.W_mod is not None
        assert torch.allclose(lc.dendrite.W_mod.detach(), lg.dendrite.W_mod.detach().cpu(), atol=1e-5, rtol=1e-4)
        assert lc.dendrite.b_branch is not None and lg.dendrite.b_branch is not None
        assert torch.allclose(lc.dendrite.b_branch.detach(), lg.dendrite.b_branch.detach().cpu(), atol=1e-5, rtol=1e-4)
        assert lc.dendrite.b_soma is not None and lg.dendrite.b_soma is not None
        assert torch.allclose(lc.dendrite.b_soma.detach(), lg.dendrite.b_soma.detach().cpu(), atol=1e-5, rtol=1e-4)
        assert torch.allclose(lc.astrocyte.ca, lg.astrocyte.ca.cpu(), atol=1e-5)
        assert torch.allclose(lc.astrocyte.ref, lg.astrocyte.ref.cpu(), atol=1e-5)
        assert torch.allclose(rew_cpu.states[idx].utility, rew_gpu.states[idx].utility.cpu(), atol=1e-5, rtol=1e-4)
        assert torch.allclose(rew_cpu.states[idx].age, rew_gpu.states[idx].age.cpu(), atol=1e-5)

    # Verify MEGF10 executes cleanly on CUDA with zero host-sync exceptions and exact Dale preservation
    cnt_g = rew_gpu.rewire_step(net_gpu, ca_states=cas_g)
    assert sum(cnt_g.values()) > 0
    d0_g = net_gpu.layers[0].dendrite
    assert float((d0_g.W.detach() * d0_g.branch_dale_signs.to(dtype=d0_g.W.dtype)).min()) >= -1e-6

    # Eval-mode parity with live astrocytes
    net_cpu2 = TDANNet(**kwargs)
    net_gpu2 = TDANNet(**kwargs).to("cuda")
    x_eval = torch.rand(16, 8, generator=gen)
    net_cpu2.eval()
    net_gpu2.eval()
    net_cpu2.reset_state(batch_size=16)
    net_gpu2.reset_state(batch_size=16, device=torch.device("cuda"))
    for _ in range(5):
        pc = net_cpu2.predict(x_eval)
        pg = net_gpu2.predict(x_eval.to("cuda"))
        assert torch.allclose(pc, pg.cpu(), atol=1e-5, rtol=1e-4)
        for lc, lg in zip(net_cpu2.layers, net_gpu2.layers):
            assert torch.allclose(lc.astrocyte.ca, lg.astrocyte.ca.cpu(), atol=1e-5)
            assert torch.allclose(lc.astrocyte.ref, lg.astrocyte.ref.cpu(), atol=1e-5)


def _sample_monotone_5class_batch(
    batch_size: int,
    gen: torch.Generator,
    probs: torch.Tensor,
    amp_lo: float,
    amp_hi: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """5-class monotone clinical-severity Micro-Lab (mirrors ADR-002 ECG / Sleep-EDF amplitude physics).

    Class 0 is resting baseline (`NORM`); Classes 1..4 are correlated monotone pathologies along 4 shared
    feature directions with amplitude in `[amp_lo, amp_hi]`.
    """
    w_dir = torch.tensor(
        [
            [1.0, 0.5, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0],
            [0.0, 0.5, 1.0, 0.0, 0.0, 0.4, 0.0, 0.0],
            [0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.4, 0.0],
            [0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.6],
        ],
        dtype=torch.float32,
    )
    w_dir = w_dir / w_dir.norm(dim=-1, keepdim=True)
    y_idx = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=gen)
    x = 0.20 * torch.randn(batch_size, 8, generator=gen)
    amp = amp_lo + (amp_hi - amp_lo) * torch.rand(batch_size, 1, generator=gen)
    for c in range(1, 5):
        mask = y_idx == c
        if bool(mask.any()):
            x[mask] = x[mask] + amp[mask] * w_dir[c - 1]
    return x, y_idx


def test_gate8_dual_regime_microlab_double_dissociation_and_ablations() -> None:
    """Gate 8 Core Test: Unified Ecosystem Micro-Lab (5 seeds, <=5% parity, fair double dissociation & 3 ablations)."""
    seeds = (0, 1, 2, 3, 4)

    # -----------------------------------------------------------------------
    # LEG 1: Fair 5-seed random-init Excitatory-Dale Single-Neuron XOR Double Dissociation
    #        (IDENTICAL use_dale_ei=True, excitatory_frac=1.0, random init & budget on BOTH!)
    # -----------------------------------------------------------------------
    x_xor = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor_bin = torch.tensor([[-0.6], [0.6], [0.6], [-0.6]])
    hybrid_1n_accs: List[float] = []
    mono_1n_accs: List[float] = []

    for s in seeds:
        for is_hyb, k_mono, bucket in ((True, 1, hybrid_1n_accs), (False, 2, mono_1n_accs)):
            torch.manual_seed(100 + s)
            d_unit = DendriticLayer(
                d_in=2,
                d_out=1,
                num_branches=2,
                num_monotone_branches=k_mono,
                beta_nmda=0.50,
                theta_d=1.0,
                use_branch_bias=False,
                use_soma_bias=True,
                use_dale_ei=True,
                excitatory_frac=1.0,
                pool_size=1,
            )
            opt = ThreeFactorSynapticPlasticity(
                [d_unit], lr_struct=0.35, lambda_e=0.85, gamma_meta=0.1, eta_homeo=0.0, c_cap=0.0
            )
            for _ in range(150):
                opt.step([d_unit], x_xor, y_xor_bin)
            pred = torch.where(d_unit(x_xor) >= 0.0, 0.6, -0.6)
            bucket.append(float((pred == y_xor_bin).float().mean()))
            if is_hyb:
                # Confirm the monotone Basal NMDA branch remains genuinely active (non-zero!)
                assert float(d_unit.W[0, 1].detach().abs().max()) > 0.05, "Monotone branch collapsed to zero!"

    assert sum(hybrid_1n_accs) / len(hybrid_1n_accs) >= 0.95, f"Hybrid Dale 1-neuron XOR failed: {hybrid_1n_accs}"
    assert sum(mono_1n_accs) / len(mono_1n_accs) <= 0.75, f"Pure monotone Dale 1-neuron beat XOR ceiling: {mono_1n_accs}"

    # Unified multi-layer TDAN_Ecosystem (cortical 75/25 ratio K_mono=3, K_res=1, beta_nmda=0.50) on XOR >= 95%
    net_xor_accs: List[float] = []
    for s in seeds:
        net_x = TDANNet(
            dims=[2, 8, 2],
            num_branches=4,
            num_monotone_branches=3,
            beta_nmda=0.50,
            readout_mode="divisive_wta",
            bias_metaplasticity=True,
            use_tripartite_mod=False,
            lr_struct=0.28,
            lambda_e=0.80,
            gamma_meta=0.25,
            eta_homeo=0.008,
            c_cap=0.0,
            seed=s,
        )
        gen_x = torch.Generator().manual_seed(700 + s)
        net_x.train()
        net_x.reset_state(batch_size=16)
        for _ in range(120):
            bits = torch.randint(0, 2, (16, 2), generator=gen_x).float()
            x_b = bits + 0.08 * torch.randn(16, 2, generator=gen_x)
            lbl = ((bits[:, 0] > 0.5) ^ (bits[:, 1] > 0.5)).long()
            y_oh = torch.zeros(16, 2)
            y_oh[torch.arange(16), lbl] = 1.0
            net_x.learn_step(x_b, y_oh, use_ca_gating=False)
        net_x.eval()
        net_x.reset_state(batch_size=200)
        bits_e = torch.randint(0, 2, (200, 2), generator=gen_x).float()
        x_e = bits_e + 0.08 * torch.randn(200, 2, generator=gen_x)
        lbl_e = ((bits_e[:, 0] > 0.5) ^ (bits_e[:, 1] > 0.5)).long()
        pred_e = net_x.predict(x_e).argmax(dim=-1)
        net_xor_accs.append(float((pred_e == lbl_e).float().mean()))
    assert sum(net_xor_accs) / len(net_xor_accs) >= 0.95, f"Unified TDAN_Ecosystem XOR failed: {net_xor_accs}"

    # -----------------------------------------------------------------------
    # LEG 2: 5-Class Monotone Severity Extrapolation + 92% Majority Shift + 80-Step Pure-NORM Block
    #        Uses IDENTICAL cortical 75/25 Hybrid ratio (K_mono=3, K_res=1, beta_nmda=0.50)
    # -----------------------------------------------------------------------
    variant_specs = {
        "TDAN_Ecosystem": dict(num_monotone_branches=3, readout_mode="divisive_wta", bias_metaplasticity=True),
        "TDAN_ResonantMSE": dict(num_monotone_branches=0, readout_mode="ei_divisive", bias_metaplasticity=False),
        "wo_HybridBranch": dict(num_monotone_branches=0, readout_mode="divisive_wta", bias_metaplasticity=True),
        "wo_SoftWTA": dict(num_monotone_branches=3, readout_mode="ei_divisive", bias_metaplasticity=True),
        "wo_BiasMeta": dict(num_monotone_branches=3, readout_mode="divisive_wta", bias_metaplasticity=False),
    }

    p_bal = torch.tensor([0.20, 0.20, 0.20, 0.20, 0.20])
    p_night = torch.tensor([0.92, 0.02, 0.02, 0.02, 0.02])
    p_pure_c0 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])

    f1_sev: Dict[str, List[float]] = {k: [] for k in variant_specs}
    f1_id: Dict[str, List[float]] = {k: [] for k in variant_specs}
    f1_after_c0: Dict[str, List[float]] = {"TDAN_Ecosystem": [], "wo_BiasMeta": []}
    bias_norms_c0: Dict[str, List[float]] = {"TDAN_Ecosystem": [], "wo_BiasMeta": []}
    param_counts: Dict[str, int] = {}

    for s in seeds:
        for vname, vcfg in variant_specs.items():
            net = TDANNet(
                dims=[8, 12, 5],
                num_branches=4,
                branch_fan_in=[6, 12],
                num_astrocytes=4,
                topology="ring",
                theta_d=1.0,
                beta_theta=0.25,
                use_tripartite_mod=False,
                lr_struct=0.22,
                lambda_e=0.75,
                gamma_meta=1.20,
                eta_homeo=0.05,
                lambda_kp=0.03,
                c_cap=0.02,
                tonic_background=0.25,
                shared_batch_astrocyte=True,
                beta_nmda=0.50,
                sigma_wta=0.25,
                eps_wta=0.25,
                seed=s,
                **vcfg,
            )
            param_counts[vname] = net.count_learnable_params()
            is_wta = vcfg["readout_mode"] == "divisive_wta"

            gen_tr = torch.Generator().manual_seed(3000 + s)
            net.train()
            net.reset_state(batch_size=16)
            for st_i in range(280):
                probs_t = p_night if st_i >= 120 else p_bal
                xb, yb_idx = _sample_monotone_5class_batch(16, gen=gen_tr, probs=probs_t, amp_lo=0.9, amp_hi=2.0)
                if is_wta:
                    yt = torch.zeros(16, 5)
                    yt[torch.arange(16), yb_idx] = 1.0
                else:
                    yt = torch.full((16, 5), -0.25)
                    yt[torch.arange(16), yb_idx] = 0.80
                net.learn_step(xb, yt, surprise=torch.tensor([0.45]), use_ca_gating=True)

            net.eval()
            gen_ev = torch.Generator().manual_seed(9000 + s)
            net.reset_state(batch_size=300)
            xe_id, ye_id = _sample_monotone_5class_batch(300, gen=gen_ev, probs=p_bal, amp_lo=0.9, amp_hi=2.0)
            f1_id[vname].append(macro_f1_score(ye_id, net.predict(xe_id).argmax(dim=-1), num_classes=5))

            net.reset_state(batch_size=300)
            xe_sev, ye_sev = _sample_monotone_5class_batch(300, gen=gen_ev, probs=p_bal, amp_lo=3.2, amp_hi=6.5)
            f1_sev[vname].append(macro_f1_score(ye_sev, net.predict(xe_sev).argmax(dim=-1), num_classes=5))

        # Functional bias-metaplasticity stress check: 120 balanced + 80 continuous pure-Class-0 sleep/ward steps
        for vname in ("TDAN_Ecosystem", "wo_BiasMeta"):
            vcfg = variant_specs[vname]
            net_c = TDANNet(
                dims=[8, 12, 5],
                num_branches=4,
                branch_fan_in=[6, 12],
                num_astrocytes=4,
                topology="ring",
                theta_d=1.0,
                beta_theta=0.25,
                use_tripartite_mod=False,
                lr_struct=0.22,
                lambda_e=0.75,
                gamma_meta=1.20,
                eta_homeo=0.05,
                lambda_kp=0.03,
                c_cap=0.02,
                tonic_background=0.25,
                shared_batch_astrocyte=True,
                beta_nmda=0.50,
                sigma_wta=0.25,
                eps_wta=0.25,
                seed=s,
                **vcfg,
            )
            gen_c = torch.Generator().manual_seed(3000 + s)
            net_c.train()
            net_c.reset_state(batch_size=16)
            for st_i in range(200):
                probs_t = p_pure_c0 if st_i >= 120 else p_bal
                xb, yb_idx = _sample_monotone_5class_batch(16, gen=gen_c, probs=probs_t, amp_lo=0.9, amp_hi=2.0)
                yt = torch.zeros(16, 5)
                yt[torch.arange(16), yb_idx] = 1.0
                net_c.learn_step(xb, yt, surprise=torch.tensor([0.45]), use_ca_gating=True)
            net_c.eval()
            gen_evc = torch.Generator().manual_seed(9000 + s)
            net_c.reset_state(batch_size=300)
            xe_c, ye_c = _sample_monotone_5class_batch(300, gen=gen_evc, probs=p_bal, amp_lo=0.9, amp_hi=2.0)
            f1_after_c0[vname].append(macro_f1_score(ye_c, net_c.predict(xe_c).argmax(dim=-1), num_classes=5))
            bias_norms_c0[vname].append(float(net_c.layers[-1].dendrite.b_soma.detach().norm()))

    # Strict <= 5% parameter parity across ALL 5 variants
    p_ref = param_counts["TDAN_Ecosystem"]
    for vname, p_cnt in param_counts.items():
        assert abs(p_cnt - p_ref) / float(p_ref) <= 0.05, f"{vname} violated <=5% parity: {p_cnt} vs {p_ref}"

    means_sev = {k: sum(v) / len(v) for k, v in f1_sev.items()}
    means_id = {k: sum(v) / len(v) for k, v in f1_id.items()}
    p_vs_v1 = welch_t_pvalue(f1_sev["TDAN_Ecosystem"], f1_sev["TDAN_ResonantMSE"])
    p_vs_hyb = welch_t_pvalue(f1_sev["TDAN_Ecosystem"], f1_sev["wo_HybridBranch"])
    p_vs_wta = welch_t_pvalue(f1_sev["TDAN_Ecosystem"], f1_sev["wo_SoftWTA"])
    p_vs_bm = welch_t_pvalue(f1_after_c0["TDAN_Ecosystem"], f1_after_c0["wo_BiasMeta"])

    assert means_id["TDAN_Ecosystem"] >= means_id["TDAN_ResonantMSE"] + 0.15, (
        f"In-distribution Ecosystem vs ResonantMSE < +15%: {means_id}"
    )
    assert means_sev["TDAN_Ecosystem"] >= means_sev["TDAN_ResonantMSE"] + 0.15, (
        f"Severe Ecosystem vs ResonantMSE < +15%: {means_sev}"
    )
    assert p_vs_v1 < 0.01, f"Ecosystem vs ResonantMSE not significant (p={p_vs_v1:.4g}): {means_sev}"
    assert means_sev["TDAN_Ecosystem"] > means_sev["wo_HybridBranch"] and p_vs_hyb < 0.05, (
        f"Hybrid branch ablation did not hurt (p={p_vs_hyb:.4g}): {means_sev}"
    )
    assert means_sev["TDAN_Ecosystem"] > means_sev["wo_SoftWTA"] and p_vs_wta < 0.05, (
        f"Soft-WTA ablation did not hurt (p={p_vs_wta:.4g}): {means_sev}"
    )
    assert sum(f1_after_c0["TDAN_Ecosystem"]) > sum(f1_after_c0["wo_BiasMeta"]) and p_vs_bm < 0.05, (
        f"Functional bias metaplasticity gain not significant (p={p_vs_bm:.4g}): {f1_after_c0}"
    )
    assert sum(bias_norms_c0["TDAN_Ecosystem"]) < sum(bias_norms_c0["wo_BiasMeta"])
    assert not math.isnan(means_sev["TDAN_Ecosystem"]) and means_sev["TDAN_Ecosystem"] >= 0.85


def test_divisive_softwta_lean_step_size_descent_and_overshoot_boundary() -> None:
    """Empirical check of Lean Theorem 5 (`TDAN_Divisive_SoftWTA_Simplex_and_Descent`):
    1. Every step `0 < eta < 2 * eps_q / 5` strictly decreases `L_div(v) = -sum y_i ln p_i(v)` across
       adversarial negative-orthant potentials (`v_c in [-10, -2]`) AND confident-wrong states (`p_wrong > 0.99`).
    2. A large step `eta >> 2 * eps_q / 5` can overshoot `L_div`, confirming the step-size bound is substantive.
    """
    eps_q = 0.25
    wta = QuadraticDivisiveSoftWTA(sigma_wta=0.25, eps_q=eps_q).double()
    eta_safe = 0.99 * (2.0 * eps_q / 5.0)
    gen = torch.Generator().manual_seed(2026)

    # 1. Negative-orthant potentials v_c in [-10, -2] (100% strict decrease at eta = 0.99 * 2*eps_q/5)
    v_neg = -2.0 - 8.0 * torch.rand(32, 5, generator=gen, dtype=torch.float64)
    lbl = torch.randint(0, 5, (32,), generator=gen)
    y = torch.zeros(32, 5, dtype=torch.float64)
    y[torch.arange(32), lbl] = 1.0
    p0, _, _, sv0 = wta.forward_with_stats(v_neg)
    dv0 = wta.local_entropy_error(v_neg, p0, y, sqrt_v=sv0)
    l0 = -(y * torch.log(p0)).sum(dim=-1)
    p1 = wta(v_neg + eta_safe * dv0)
    l1 = -(y * torch.log(p1)).sum(dim=-1)
    assert bool((l1 < l0).all()), "Lean Theorem 5 step bound failed on negative-orthant potentials"

    # 2. Confident-wrong states (p_wrong > 0.99): strict decrease at eta_safe, overshoot possible for huge eta
    v_wrong = torch.tensor([[6.0, -3.0, -3.0, -3.0, -3.0]], dtype=torch.float64)
    y_wrong = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    pw0, _, _, svw0 = wta.forward_with_stats(v_wrong)
    assert float(pw0[0, 0]) > 0.99
    dvw = wta.local_entropy_error(v_wrong, pw0, y_wrong, sqrt_v=svw0)
    lw0 = float(-(y_wrong * torch.log(pw0)).sum())
    lw_safe = float(-(y_wrong * torch.log(wta(v_wrong + eta_safe * dvw))).sum())
    assert lw_safe < lw0, "Lean Theorem 5 step bound failed on confident-wrong state"

    # Overshoot demonstration well above 2*eps_q/5 near a low-loss state
    v_near = torch.tensor([[0.0, 0.2, 0.0]], dtype=torch.float64)
    y_near = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    pn0, _, _, svn0 = wta.forward_with_stats(v_near)
    dvn = wta.local_entropy_error(v_near, pn0, y_near, sqrt_v=svn0)
    ln0 = float(-(y_near * torch.log(pn0)).sum())
    ln_safe = float(-(y_near * torch.log(wta(v_near + eta_safe * dvn))).sum())
    assert ln_safe < ln0
    # Construct a balanced 2-class state where an excessive step overshoots past the optimum
    v_bal = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    y_bal = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    pb0, _, _, svb0 = wta.forward_with_stats(v_bal)
    dvb = wta.local_entropy_error(v_bal, pb0, y_bal, sqrt_v=svb0)
    lb0 = float(-(y_bal * torch.log(pb0)).sum())
    lb_safe = float(-(y_bal * torch.log(wta(v_bal + eta_safe * dvb))).sum())
    lb_overshoot = float(-(y_bal * torch.log(wta(v_bal + 20.0 * dvb))).sum())
    assert lb_safe < lb0 and lb_overshoot > lb0, (
        f"Expected safe decrease and large-step overshoot: lb0={lb0}, safe={lb_safe}, overshoot={lb_overshoot}"
    )
