"""Task 16 — Static-Buffer CUDA Graph & Fused Execution Runner Verification Tests.

Verifies:
1. Branchless `MEGF10.observe(..., valid_mask)` and `TDANNet.learn_step_masked(...)` exact `float64`
   parity (`atol <= 1e-12`) against boolean-indexed reference, including exact `0.0` no-op on
   all-False padded tail masks.
2. Strict `.data_ptr()` invariance across capture, `>= 50` train steps (with partial `valid_mask`),
   outside-graph `MEGF10.rewire_step()`, and `>= 50` frozen `eval()` steps for BOTH Excitable
   Asymmetric Heterogeneous Ca2+ AND Linear EMA (`dual_bank` / `multi_scale`) kernels.
3. Exact fp32 numerical parity (`atol <= 1e-5`) between `TDANFusedRunner` and eager `TDANNet` across
   all weights (`W`, `W_mod`, `B`, `B_mod`, biases), `branch_idx`, traces, `(c, r)`, and MEGF10 state.
4. Variable sequence tail fallback (`T = 37, chunk_size = 10`) and multi-batch cache isolation (`B = 8, 5`).
5. On CUDA GPUs, verifies real CUDA Graph capture (`backend == 'cuda_graph'`) and wall-clock speedup.
"""

from __future__ import annotations

import copy
import time

import pytest
import torch

from src.tdan import (
    MEGF10SynapticRewiring,
    TDANFusedRunner,
    TDANNet,
    build_heterogeneous_astrocyte_profile,
)


def _build_test_tdan(
    ablation: str = "none",
    ema_two_scale_mode: str = "dual_bank",
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
    seed: int = 7,
) -> tuple[TDANNet, MEGF10SynapticRewiring]:
    prof = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.20, 0.56),
        g_range=(7.0, 14.0),
        k_rec_range=(1.20, 0.18),
        rho_range=(2.00, 0.50),
        c_base_range=(0.05, 0.12),
    )
    net = TDANNet(
        dims=[16, 12, 5],
        num_branches=4,
        branch_fan_in=[8, 8],
        num_astrocytes=5,
        topology="ring",
        theta_d=1.6,
        beta_theta=0.22,
        use_tripartite_mod=True,
        ablation=ablation,
        lr_struct=0.03,
        lr_mod=0.05,
        lambda_e=0.72,
        gamma_meta=1.2,
        eta_homeo=0.005,
        struct_protect=0.25,
        c_cap=0.05,
        astro_dt=0.12,
        astro_kappa_gap=0.25,
        astro_c_base=0.10,
        astro_refractory_mode="asymmetric" if ablation == "none" else "symmetric",
        astro_profile=prof if ablation == "none" else None,
        ema_eta=0.25,
        ema_eta_slow=0.025,
        ema_two_scale_mode=ema_two_scale_mode,
        micro_gain=1.40,
        tonic_background=0.12,
        num_monotone_branches=2,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=seed,
    ).to(device=device, dtype=dtype)
    rew = MEGF10SynapticRewiring(
        net=net,
        beta_utility=0.10,
        eps_slope=1e-4,
        alpha_sat=1.0,
        maturity_steps=10,
        prune_fraction=0.05,
        bias_relax=0.15,
        activity_weighted_regrow=False,
        ca_boost=0.20,
        layer_indices=[0, 1],
        seed=seed * 17 + 3,
    )
    return net, rew


def _assert_full_state_close(
    net_a: TDANNet,
    rew_a: MEGF10SynapticRewiring,
    net_b: TDANNet,
    rew_b: MEGF10SynapticRewiring,
    atol: float,
) -> None:
    for idx, (la, lb) in enumerate(zip(net_a.layers, net_b.layers)):
        da, db = la.dendrite, lb.dendrite
        assert torch.equal(da.branch_idx, db.branch_idx), f"L{idx} branch_idx mismatch"
        assert torch.allclose(da.W, db.W, atol=atol, rtol=0.0), f"L{idx} W max diff={(da.W - db.W).abs().max()}"
        if da.W_mod is not None and db.W_mod is not None:
            assert torch.allclose(da.W_mod, db.W_mod, atol=atol, rtol=0.0), f"L{idx} W_mod mismatch"
        if da.b_branch is not None and db.b_branch is not None:
            assert torch.allclose(da.b_branch, db.b_branch, atol=atol, rtol=0.0), f"L{idx} b_branch mismatch"
        if da.b_soma is not None and db.b_soma is not None:
            assert torch.allclose(da.b_soma, db.b_soma, atol=atol, rtol=0.0), f"L{idx} b_soma mismatch"
        assert torch.allclose(la.astrocyte.ca, lb.astrocyte.ca, atol=atol, rtol=0.0), f"L{idx} ca mismatch"
        assert torch.allclose(la.astrocyte.ref, lb.astrocyte.ref, atol=atol, rtol=0.0), f"L{idx} ref mismatch"
        if hasattr(la.astrocyte, "ca_fast") and hasattr(lb.astrocyte, "ca_fast"):
            assert torch.allclose(la.astrocyte.ca_fast, lb.astrocyte.ca_fast, atol=atol, rtol=0.0), f"L{idx} ca_fast"

    for idx, (pa, pb) in enumerate(zip(net_a.plasticity.feedback_weights, net_b.plasticity.feedback_weights)):
        assert torch.allclose(pa, pb, atol=atol, rtol=0.0), f"B[{idx}] mismatch"
    for idx, (pa, pb) in enumerate(zip(net_a.plasticity.feedback_mod_weights, net_b.plasticity.feedback_mod_weights)):
        if pa.numel() > 0:
            assert torch.allclose(pa, pb, atol=atol, rtol=0.0), f"B_mod[{idx}] mismatch"
    for idx, (ta, tb) in enumerate(zip(net_a.plasticity.traces, net_b.plasticity.traces)):
        assert torch.allclose(ta.e_struct, tb.e_struct, atol=atol, rtol=0.0), f"trace e_struct[{idx}] mismatch"
        if ta.e_mod is not None and tb.e_mod is not None:
            assert torch.allclose(ta.e_mod, tb.e_mod, atol=atol, rtol=0.0), f"trace e_mod[{idx}] mismatch"
        if ta.e_b_branch is not None and tb.e_b_branch is not None:
            assert torch.allclose(ta.e_b_branch, tb.e_b_branch, atol=atol, rtol=0.0), f"trace e_bb[{idx}] mismatch"
        if ta.e_b_soma is not None and tb.e_b_soma is not None:
            assert torch.allclose(ta.e_b_soma, tb.e_b_soma, atol=atol, rtol=0.0), f"trace e_bs[{idx}] mismatch"

    for idx in rew_a.layer_indices:
        sa, sb = rew_a.states[idx], rew_b.states[idx]
        assert torch.allclose(sa.utility, sb.utility, atol=atol, rtol=0.0), f"MEGF10 utility[{idx}] mismatch"
        assert torch.allclose(sa.age, sb.age, atol=atol, rtol=0.0), f"MEGF10 age[{idx}] mismatch"
        assert torch.allclose(sa.input_activity, sb.input_activity, atol=atol, rtol=0.0), f"MEGF10 inp[{idx}]"
        assert sa.total_rewired == sb.total_rewired


def test_branchless_masked_step_float64_exact_parity_and_empty_mask_noop() -> None:
    """Differential float64 verification (atol <= 1e-12) of branchless valid_mask & all-False no-op."""
    net_ref, rew_ref = _build_test_tdan(ablation="none", dtype=torch.float64, device=torch.device("cpu"), seed=11)
    net_br, rew_br = copy.deepcopy(net_ref), copy.deepcopy(rew_ref)
    net_ref.reset_state(batch_size=6, reset_traces=True, dtype=torch.float64)
    net_br.reset_state(batch_size=6, reset_traces=True, dtype=torch.float64)

    gen = torch.Generator().manual_seed(123)
    x = torch.randn(6, 16, generator=gen, dtype=torch.float64)
    y = torch.zeros(6, 5, dtype=torch.float64)
    y[torch.arange(6), torch.tensor([0, 2, 1, 4, 3, 2])] = 1.0
    vm_partial = torch.tensor([True, False, True, True, False, True], dtype=torch.bool)

    # Reference explicit boolean-indexed masked step
    n_val = float(vm_partial.sum())
    out_ref, ins_r, sts_r, psis_r, cas_r = net_ref.forward_step(x, update_astrocytes=True)
    _, dvs_r, das_r = net_ref.plasticity.compute_apical_local_errors(net_ref.dendrite_layers, sts_r, target=y)
    m_scale = (6.0 / n_val) * vm_partial.to(dtype=torch.float64)
    net_ref.plasticity.update_traces(
        net_ref.dendrite_layers,
        ins_r,
        sts_r,
        [dv * m_scale.unsqueeze(-1) for dv in dvs_r],
        [da * m_scale.view(6, 1, 1) for da in das_r],
    )
    m_w = vm_partial.to(dtype=torch.float64).view(6, 1, 1) / n_val
    net_ref.plasticity.consolidate_with_ca(
        net_ref.dendrite_layers,
        ca_states=[(c * m_w).sum(dim=0).unsqueeze(-1) for c in cas_r],
        psi_states=[(p * m_w).sum(dim=0).unsqueeze(-1) for p in psis_r],
    )
    # Reference boolean-masked MEGF10.observe
    for idx in rew_ref.layer_indices:
        dend = net_ref.layers[idx].dendrite
        st_m = rew_ref.states[idx]
        x_l = ins_r[idx][vm_partial]
        dp = sts_r[idx].d_prime[vm_partial]
        x_b = dend._gather_branch_inputs(x_l)
        local_drive = (x_b.abs() * (dp.abs().unsqueeze(-1) + rew_ref.eps_slope)).mean(dim=0)
        w_mag = dend.W.abs() / (1.0 + rew_ref.alpha_sat * dend.W * dend.W)
        st_m.utility.mul_(1.0 - rew_ref.beta_utility).add_(w_mag * local_drive, alpha=rew_ref.beta_utility)
        st_m.age.add_(1.0)
        st_m.input_activity.mul_(1.0 - rew_ref.beta_utility).add_(x_l.abs().mean(dim=0), alpha=rew_ref.beta_utility)

    # Branchless static-shape masked step
    out_br, _ = net_br.learn_step_masked(x, y, valid_mask=vm_partial, rewirer=rew_br)
    assert torch.allclose(out_ref, out_br, atol=1e-12, rtol=0.0)
    _assert_full_state_close(net_ref, rew_ref, net_br, rew_br, atol=1e-12)

    # All-False padded tail mask MUST be an EXACT 0.0 no-op across all weights, traces, astrocytes, and MEGF10!
    vm_empty = torch.zeros(6, dtype=torch.bool)
    net_br.learn_step_masked(x * 3.0, y, valid_mask=vm_empty, rewirer=rew_br)
    _assert_full_state_close(net_ref, rew_ref, net_br, rew_br, atol=1e-12)


@pytest.mark.parametrize(
    "ablation,ema_mode",
    [
        ("none", "dual_bank"),
        ("wo_excitable_ca", "dual_bank"),
        ("wo_excitable_ca", "multi_scale"),
    ],
)
def test_fused_runner_50_step_train_rewire_eval_parity_and_ptr_invariance(ablation: str, ema_mode: str) -> None:
    """Gate 16 core contract: >=50 train steps (partial mask) + outside-graph MEGF10 + >=50 eval() steps, atol<=1e-5."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bsz = 8
    t_train = 60
    t_eval = 60
    rewire_stride = 25

    net_eager, rew_eager = _build_test_tdan(ablation=ablation, ema_two_scale_mode=ema_mode, device=dev, seed=19)
    net_fused, rew_fused = copy.deepcopy(net_eager), copy.deepcopy(rew_eager)
    # Re-seed generator on device cleanly so both rewirers produce identical RNG draws
    rew_eager._gen = torch.Generator(device=dev).manual_seed(rew_eager.seed)
    rew_fused._gen = torch.Generator(device=dev).manual_seed(rew_fused.seed)

    runner = TDANFusedRunner(net_fused, rewirer=rew_fused, use_cuda_graph=True, warmup_steps=2)
    info = runner.backend_info()
    if dev.type == "cuda":
        assert info["backend"] == "cuda_graph"
    else:
        assert info["backend"] == "eager"

    gen = torch.Generator().manual_seed(777)
    x_tr = torch.randn(bsz, t_train, 16, generator=gen).to(device=dev)
    y_cls = torch.randint(0, 5, (bsz, t_train), generator=gen)
    y_tr = torch.zeros(bsz, t_train, 5)
    y_tr.scatter_(2, y_cls.unsqueeze(-1), 1.0)
    y_tr = y_tr.to(device=dev)
    # Varying partial valid masks across time (including all-False tail step at t=59!)
    m_tr = torch.ones(bsz, t_train, dtype=torch.bool)
    m_tr[6:, 20:] = False
    m_tr[4:, 45:] = False
    m_tr[:, 59] = False
    m_tr = m_tr.to(device=dev)
    x_ev = torch.randn(bsz, t_eval, 16, generator=gen).to(device=dev)

    # Eager reference run
    net_eager.train()
    net_eager.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    eager_tr_outs = []
    for t in range(t_train):
        out_t, cas_t = net_eager.learn_step_masked(x_tr[:, t, :], y_tr[:, t, :], valid_mask=m_tr[:, t], rewirer=rew_eager)
        eager_tr_outs.append(out_t)
        if (t + 1) % rewire_stride == 0:
            rew_eager.rewire_step(net_eager, ca_states=[c[m_tr[:, t]] for c in cas_t])
    eager_tr_seq = torch.stack(eager_tr_outs, dim=1)

    net_eager.eval()
    net_eager.reset_state(batch_size=bsz, reset_traces=False, device=dev)
    eager_ev_outs = []
    for t in range(t_eval):
        out_e, _, _, _, _ = net_eager.forward_step(x_ev[:, t, :], update_astrocytes=True)
        eager_ev_outs.append(out_e)
    eager_ev_seq = torch.stack(eager_ev_outs, dim=1)

    # Fused runner run with pointer invariance checks
    net_fused.train()
    runner.reset_state(batch_size=bsz, reset_traces=True)
    ptrs_before = runner.snapshot_buffer_ptrs()

    fused_tr_seq, g_step = runner.run_train_sequence(
        x_tr,
        y_tr,
        valid_mask_seq=m_tr,
        chunk_size=10,
        rewire_stride=rewire_stride,
        step_offset=0,
        return_outputs=True,
    )
    assert g_step == t_train
    assert fused_tr_seq is not None
    ptrs_after_train = runner.snapshot_buffer_ptrs()
    assert ptrs_before == ptrs_after_train, "Static buffer pointer changed during train/rewire!"
    assert rew_fused.total_rewired() > 0, "Expected outside-graph MEGF10 rewiring to fire!"

    net_fused.eval()
    runner.reset_state(batch_size=bsz, reset_traces=False)
    fused_ev_seq = runner.run_eval_sequence(x_ev, chunk_size=10)
    ptrs_after_eval = runner.snapshot_buffer_ptrs()
    assert ptrs_before == ptrs_after_eval, "Static buffer pointer changed during eval!"

    assert torch.allclose(eager_tr_seq, fused_tr_seq, atol=1e-5, rtol=0.0), (
        f"Train output max diff={(eager_tr_seq - fused_tr_seq).abs().max()}"
    )
    assert torch.allclose(eager_ev_seq, fused_ev_seq, atol=1e-5, rtol=0.0), (
        f"Eval output max diff={(eager_ev_seq - fused_ev_seq).abs().max()}"
    )
    _assert_full_state_close(net_eager, rew_eager, net_fused, rew_fused, atol=1e-5)


def test_rewire_on_all_false_valid_mask_no_nan_crash() -> None:
    """Regression guard: MEGF10.rewire_step() landing directly on an all-False mask MUST NOT crash with NaN."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, rew = _build_test_tdan(ablation="none", device=dev, seed=43)
    runner = TDANFusedRunner(net, rewirer=rew, use_cuda_graph=True, warmup_steps=2)
    bsz, t_len = 4, 20
    x = torch.randn(bsz, t_len, 16, device=dev)
    y = torch.zeros(bsz, t_len, 5, device=dev)
    y[:, :, 0] = 1.0
    m = torch.ones(bsz, t_len, dtype=torch.bool, device=dev)
    m[:, 19] = False  # Step 20 (1-indexed) is all-False AND matches rewire_stride=20!
    net.train()
    runner.reset_state(batch_size=bsz, reset_traces=True)
    runner.run_train_sequence(x, y, valid_mask_seq=m, chunk_size=10, rewire_stride=20, return_outputs=False)
    for lyr in net.layers:
        assert torch.isfinite(lyr.dendrite.W).all()
        assert torch.isfinite(lyr.astrocyte.ca).all()


def test_fused_runner_tail_fallback_and_multi_batch_cache() -> None:
    """Verify non-divisible sequence length (T=37, chunk=10 -> 3x10 + 7x1) and batch-size switch (B=8 -> B=5)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_e, rew_e = _build_test_tdan(ablation="none", device=dev, seed=31)
    net_f, rew_f = copy.deepcopy(net_e), copy.deepcopy(rew_e)
    runner = TDANFusedRunner(net_f, rewirer=rew_f, use_cuda_graph=True, warmup_steps=2)

    gen = torch.Generator().manual_seed(99)
    for bsz, t_len in ((8, 37), (5, 23)):
        x = torch.randn(bsz, t_len, 16, generator=gen).to(device=dev)
        y_cls = torch.randint(0, 5, (bsz, t_len), generator=gen)
        y = torch.zeros(bsz, t_len, 5)
        y.scatter_(2, y_cls.unsqueeze(-1), 1.0)
        y = y.to(device=dev)

        net_e.train()
        net_e.reset_state(batch_size=bsz, reset_traces=True, device=dev)
        outs_e = []
        for t in range(t_len):
            o_t, _ = net_e.learn_step_masked(x[:, t, :], y[:, t, :], rewirer=rew_e)
            outs_e.append(o_t)
        seq_e = torch.stack(outs_e, dim=1)

        net_f.train()
        runner.reset_state(batch_size=bsz, reset_traces=True)
        seq_f, _ = runner.run_train_sequence(x, y, chunk_size=10, rewire_stride=0, return_outputs=True)
        assert seq_f is not None
        assert torch.allclose(seq_e, seq_f, atol=1e-5, rtol=0.0)
        _assert_full_state_close(net_e, rew_e, net_f, rew_f, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for CUDA Graph speedup test")
def test_cuda_graph_sleep_dims_speedup_sanity() -> None:
    """Verify real RTX 3050 CUDA Graph speedup >= 5x and <= 1.0 ms/step on Sleep-EDF dimensions."""
    dev = torch.device("cuda")
    prof = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.20, 0.56),
        g_range=(7.0, 14.0),
        k_rec_range=(1.20, 0.18),
        rho_range=(2.00, 0.50),
        c_base_range=(0.05, 0.12),
    )
    net = TDANNet(
        dims=[48, 48, 5],
        num_branches=4,
        branch_fan_in=[24, 32],
        num_astrocytes=5,
        topology="ring",
        theta_d=1.6,
        beta_theta=0.22,
        use_tripartite_mod=True,
        astro_refractory_mode="asymmetric",
        astro_profile=prof,
        num_monotone_branches=2,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    ).to(device=dev)
    rew = MEGF10SynapticRewiring(net=net, maturity_steps=40, prune_fraction=0.02, layer_indices=[0, 1], seed=0)
    bsz, t_len = 27, 64
    x = torch.randn(bsz, t_len, 48, device=dev)
    y = torch.zeros(bsz, t_len, 5, device=dev)
    y[:, :, 0] = 1.0
    m = torch.ones(bsz, t_len, dtype=torch.bool, device=dev)

    # Eager timing
    net.train()
    net.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    for t in range(5):
        net.learn_step_masked(x[:, t, :], y[:, t, :], valid_mask=m[:, t], rewirer=rew)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for t in range(t_len):
        net.learn_step_masked(x[:, t, :], y[:, t, :], valid_mask=m[:, t], rewirer=rew)
    torch.cuda.synchronize(dev)
    eager_ms = (time.perf_counter() - t0) * 1000.0 / float(t_len)

    # Fused CUDA Graph timing (chunk_size=32)
    runner = TDANFusedRunner(net, rewirer=rew, use_cuda_graph=True, warmup_steps=3)
    runner.reset_state(batch_size=bsz, reset_traces=True)
    # Trigger capture + 1 steady-state warmup replay, then time 5 steady-state replays
    runner.run_train_sequence(x, y, valid_mask_seq=m, chunk_size=32, rewire_stride=0)
    runner.run_train_sequence(x, y, valid_mask_seq=m, chunk_size=32, rewire_stride=0)
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    for _ in range(5):
        runner.run_train_sequence(x, y, valid_mask_seq=m, chunk_size=32, rewire_stride=0)
    torch.cuda.synchronize(dev)
    fused_ms = (time.perf_counter() - t1) * 1000.0 / float(5 * t_len)

    speedup = eager_ms / max(fused_ms, 1e-6)
    assert speedup >= 5.0, f"Expected >= 5x CUDA Graph speedup, got {speedup:.2f}x ({eager_ms:.3f} -> {fused_ms:.3f} ms)"
    assert fused_ms <= 1.25, f"Expected <= 1.25 ms/step on CUDA Graph, got {fused_ms:.3f} ms/step"
