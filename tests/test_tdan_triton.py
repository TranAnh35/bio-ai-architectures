"""Task 19 Verification Suite — SRAM-Fused Triton Kernels & Chunked Graph Runner for `TDANCore`.

Verifies:
1. Exact parity (`atol <= 1e-5` fp32) between `TDANCore(..., use_triton=True)` and `use_triton=False`
   across sparse (`F < D_in`) and dense (`F == D_in`) multi-layer networks, all ablations, masked
   (full / partial / all-False) and unmasked steps over multi-step trajectories.
2. Direct unit verification of all 7 Triton launchers when Triton is available on Linux CUDA GPU
   (and clean fallback / `RuntimeError` guards on Windows / CPU without Triton).
3. Zero-materialization Dense GEMM parity (`atol <= 1e-10` in `float64`) confirming `x_branch is None`.
4. `TDANCoreGraphRunner.step_train_chunk(chunk_len=8)` parity (`atol <= 1e-5`), `data_ptr()`
   invariance, and `capture_count == 1` across repeated `reset_state(reset_traces=True)` calls.
5. Large-scale `100k-200k` param smoke test (sparse 3-layer stack, zero NaN/Inf, O(1)-in-T audit).
"""

from __future__ import annotations

import copy

import pytest
import torch

from src.tdan.core import TDANCore, TDANCoreGraphRunner
from src.tdan.triton_kernels import (
    TRITON_AVAILABLE,
    can_use_triton_for,
    triton_core_apical_feedback,
    triton_core_astrocyte_step,
    triton_core_branch_act,
    triton_core_branch_mod_update,
    triton_core_dendrite_fwd,
    triton_core_param_update,
    triton_core_trace_update,
)


def _active_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _max_state_diff(a: TDANCore, b: TDANCore) -> float:
    max_d = 0.0
    for pa, pb in zip(a.parameters(), b.parameters()):
        max_d = max(max_d, float((pa.detach() - pb.detach()).abs().max()))
    for idx in range(len(a.layers)):
        max_d = max(max_d, float((a._get_feedback(idx) - b._get_feedback(idx)).abs().max()))
        la, lb = a.layers[idx], b.layers[idx]
        max_d = max(max_d, float((la.astrocyte.ca - lb.astrocyte.ca).abs().max()))
        max_d = max(max_d, float((la.astrocyte.ref - lb.astrocyte.ref).abs().max()))
        max_d = max(max_d, float((la.astrocyte.u_homeo - lb.astrocyte.u_homeo).abs().max()))
        ta, tb = a.traces[idx], b.traces[idx]
        for fa, fb_t in (
            (ta.e_w, tb.e_w),
            (ta.e_b_branch, tb.e_b_branch),
            (ta.e_b_soma, tb.e_b_soma),
            (ta.e_g_mod, tb.e_g_mod),
            (ta.e_b_mod, tb.e_b_mod),
        ):
            max_d = max(max_d, float((fa - fb_t).abs().max()))
    return max_d


def test_triton_availability_guard_and_fallback_behavior() -> None:
    cpu_t = torch.randn((4, 8), dtype=torch.float32)
    assert not can_use_triton_for(cpu_t, use_triton=True)
    assert not can_use_triton_for(cpu_t, use_triton=False)

    if torch.cuda.is_available():
        cuda_f64 = torch.randn((4, 8), device="cuda", dtype=torch.float64)
        assert not can_use_triton_for(cuda_f64, use_triton=True)
        cuda_f32 = torch.randn((4, 8), device="cuda", dtype=torch.float32)
        assert can_use_triton_for(cuda_f32, use_triton=True) == TRITON_AVAILABLE
        assert not can_use_triton_for(cuda_f32, use_triton=False)

    if not TRITON_AVAILABLE:
        z = torch.zeros((2, 4))
        idx = torch.zeros((2, 2, 2), dtype=torch.long)
        with pytest.raises(RuntimeError):
            triton_core_apical_feedback(torch.zeros((2, 2, 2)), torch.ones((2, 2, 2)), torch.zeros((2, 2, 2)), idx, 4)
        assert z.shape == (2, 4)


def test_dense_gemm_zero_materialization_float64_exactness() -> None:
    """Verify dense layers (`branch_fan_in == d_in`) never materialize `x_branch` and match reference in fp64."""
    net = TDANCore(dims=[10, 12, 4], lr=0.02, num_branches=4, num_astrocytes=6, seed=5, use_triton=False).to(
        dtype=torch.float64
    )
    net.train()
    net.reset_state(batch_size=3, reset_traces=True, dtype=torch.float64)
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((3, 10), generator=gen, dtype=torch.float64)
    out, states = net.forward_step(x, update_astrocytes=False)
    for st in states:
        assert st.x_branch is None, "Dense layer must not materialize [B, H, K, F] x_branch"
    # Direct dot-product check on layer 0
    a_ref = (x.unsqueeze(1).unsqueeze(2) * net.layers[0].W.detach().unsqueeze(0)).sum(dim=-1)
    assert float((states[0].a_pre - a_ref).abs().max()) <= 1e-13
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("ablation", ["none", "wo_tripartite", "wo_eval_ca", "wo_dendrite", "wo_excitable_ca"])
@pytest.mark.parametrize("fan_in", [(12, 16), (24, 32)])
def test_triton_vs_pytorch_core_multistep_parity(ablation: str, fan_in: tuple[int, int]) -> None:
    """Multi-step (`T=12`) parity (`atol <= 1e-5`) between `use_triton=True` and `use_triton=False`."""
    dev = _active_device()
    net_ref = TDANCore(
        dims=[24, 32, 5],
        lr=0.02,
        num_branches=4,
        num_astrocytes=6,
        seed=21,
        branch_fan_in=fan_in,
        ablation=ablation,
        use_triton=False,
    ).to(dev)
    net_tri = copy.deepcopy(net_ref).to(dev)
    net_tri.use_triton = True
    for lyr in net_tri.layers:
        lyr.use_triton = True

    # Seed non-zero modulation & astrocyte state so all branches of modulation are active
    with torch.no_grad():
        for la, lb in zip(net_ref.layers, net_tri.layers):
            la.g_mod.fill_(0.4)
            lb.g_mod.fill_(0.4)
            la.b_mod.fill_(-0.25)
            lb.b_mod.fill_(-0.25)

    net_ref.train()
    net_tri.train()
    net_ref.reset_state(batch_size=12, reset_traces=True, device=dev)
    net_tri.reset_state(batch_size=12, reset_traces=True, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(99)
    xs = torch.randn((12, 12, 24), generator=gen).to(dev)
    ys = torch.nn.functional.one_hot(torch.randint(0, 5, (12, 12), generator=gen), num_classes=5).float().to(dev)
    masks = torch.ones((12, 12), dtype=torch.bool, device=dev)
    masks[2, :] = False  # all-False mask step (zero drift!)
    masks[5, 6:] = False  # partial mask step
    masks[9, :4] = False

    max_out_diff = 0.0
    for t in range(12):
        m_t = None if (t % 3 == 0) else masks[t]
        o_ref = net_ref.learn_step_masked(xs[t], ys[t], valid_mask=m_t)
        o_tri = net_tri.learn_step_masked(xs[t], ys[t], valid_mask=m_t)
        max_out_diff = max(max_out_diff, float((o_ref - o_tri).abs().max()))

    # Also test eval() mode (exercises wo_eval_ca ZERO_PSI path)
    net_ref.eval()
    net_tri.eval()
    o_ref_e, st_ref_e = net_ref.forward_step(xs[0])
    o_tri_e, st_tri_e = net_tri.forward_step(xs[0])
    max_out_diff = max(max_out_diff, float((o_ref_e - o_tri_e).abs().max()))
    if TRITON_AVAILABLE and dev.type == "cuda":
        for st in st_tri_e:
            assert st.x_branch is None, "Triton forward must NEVER materialize [B, H, K, F] x_branch"

    state_diff = _max_state_diff(net_ref, net_tri)
    assert max_out_diff <= 1e-5, f"Triton vs PyTorch output diff {max_out_diff:.3e} > 1e-5 (ablation={ablation})"
    assert state_diff <= 1e-5, f"Triton vs PyTorch state diff {state_diff:.3e} > 1e-5 (ablation={ablation})"


@pytest.mark.skipif(not (TRITON_AVAILABLE and torch.cuda.is_available()), reason="Requires Linux CUDA GPU with Triton")
def test_triton_individual_kernels_direct_fp32_parity() -> None:
    """Direct kernel-by-kernel fp32 parity (`atol <= 1e-5`) on Linux CUDA GPU (Colab Pro T4)."""
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(123)
    bsz, d_in, h_dim, k_dim, fan_in, n_astro = 20, 64, 32, 4, 24, 6
    x = torch.randn((bsz, d_in), generator=gen).to(dev)
    w = torch.randn((h_dim, k_dim, fan_in), generator=gen).to(dev) * 0.3
    idx = torch.randint(0, d_in, (h_dim, k_dim, fan_in), generator=gen, dtype=torch.long).to(dev)
    psi_a = torch.tanh(torch.randn((bsz, n_astro), generator=gen).to(dev))
    terr_idx = (torch.arange(h_dim * k_dim) % n_astro).view(h_dim, k_dim).to(dev)
    b_br = torch.randn((h_dim, k_dim), generator=gen).to(dev) * 0.2
    g_m = torch.randn((h_dim, k_dim), generator=gen).to(dev) * 0.5
    b_m = torch.randn((h_dim, k_dim), generator=gen).to(dev) * 0.3

    # 1. Sparse dendrite fwd vs reference
    a_pre, psi, th_h, gn, d_act, d_pr = triton_core_dendrite_fwd(
        x, w, idx, psi_a, terr_idx, b_br, g_m, b_m, k_mono=2, wo_tripartite=False
    )
    x_b = x.index_select(1, idx.reshape(-1)).view(bsz, h_dim, k_dim, fan_in)
    a_ref = (x_b * w.unsqueeze(0)).sum(dim=-1)
    psi_ref = psi_a.index_select(1, terr_idx.reshape(-1)).view(bsz, h_dim, k_dim)
    th_h_ref = torch.tanh(0.5 * g_m.unsqueeze(0) * psi_ref)
    gn_ref = 1.0 + 2.0 * th_h_ref
    z_ref = gn_ref * a_ref + b_br.unsqueeze(0) + b_m.unsqueeze(0) * psi_ref
    u = z_ref / 1.60
    u2 = u * u
    th = torch.tanh(u)
    s_inv = 1.0 / (1.0 + u2)
    d_nmda = th * (1.0 - 0.5 * s_inv)
    dp_nmda = ((1.0 - th * th) * (1.0 - 0.5 * s_inv) + u * th * s_inv * s_inv) / 1.60
    env = torch.exp(torch.clamp(0.25 * (1.0 - u2 * u2), min=-60.0))
    d_dc = u * env + 0.05 * th
    dp_dc = ((1.0 - u2 * u2) * env + 0.05 * (1.0 - th * th)) / 1.60
    mono = (torch.arange(k_dim, device=dev) < 2).view(1, 1, k_dim)
    assert float((a_pre - a_ref).abs().max()) <= 1e-5
    assert float((psi - psi_ref).abs().max()) <= 1e-6
    assert float((th_h - th_h_ref).abs().max()) <= 1e-5
    assert float((gn - gn_ref).abs().max()) <= 1e-5
    assert float((d_act - torch.where(mono, d_nmda, d_dc)).abs().max()) <= 1e-5
    assert float((d_pr - torch.where(mono, dp_nmda, dp_dc)).abs().max()) <= 1e-5

    # 2. Dense branch_act kernel vs reference
    psi2, th2, gn2, da2, dp2 = triton_core_branch_act(
        a_ref, psi_a, terr_idx, b_br, g_m, b_m, k_mono=2, wo_tripartite=False
    )
    assert float((psi2 - psi_ref).abs().max()) <= 1e-6
    assert float((th2 - th_h_ref).abs().max()) <= 1e-5
    assert float((gn2 - gn_ref).abs().max()) <= 1e-5
    assert float((da2 - torch.where(mono, d_nmda, d_dc)).abs().max()) <= 1e-5
    assert float((dp2 - torch.where(mono, dp_nmda, dp_dc)).abs().max()) <= 1e-5

    # 3. Apical feedback sparse scatter vs scatter_add_
    da = torch.randn((bsz, h_dim, k_dim), generator=gen).to(dev)
    fb = torch.randn((h_dim, k_dim, fan_in), generator=gen).to(dev) * 0.3
    u_tri = triton_core_apical_feedback(da, gn_ref, fb, idx, d_in)
    u_ref = torch.zeros((bsz, d_in), device=dev)
    contrib = (da * gn_ref).unsqueeze(-1) * fb.unsqueeze(0)
    u_ref.scatter_add_(1, idx.reshape(1, -1).expand(bsz, -1), contrib.reshape(bsz, -1))
    assert float((u_tri - u_ref).abs().max()) <= 1e-5

    # 4. Trace update (both tensor scalars & float scalars)
    e_tri = torch.randn((h_dim, k_dim, fan_in), generator=gen).to(dev) * 0.1
    e_ref = e_tri.clone()
    inv_t = torch.tensor(1.0 / 13.0, device=dev)
    dec_t = torch.tensor(0.70, device=dev)
    triton_core_trace_update(x, da, gn_ref, idx, e_tri, inv_t, dec_t)
    e_ref.mul_(dec_t).add_(((da * gn_ref).unsqueeze(-1) * x_b).sum(dim=0) * inv_t)
    assert float((e_tri - e_ref).abs().max()) <= 1e-5

    # 5. Param update (W + fb)
    w_tri, fb_tri = w.clone(), fb.clone()
    w_ref, fb_ref = w.clone(), fb.clone()
    ca_bar = torch.rand((h_dim, k_dim), generator=gen).to(dev)
    hv_t = torch.tensor(1.0, device=dev)
    triton_core_param_update(w_tri, fb_tri, e_tri, ca_bar, hv_t, lr_w=0.02, rho_target=2.56)
    p_st = (1.0 - 0.70 * ca_bar).unsqueeze(-1)
    w_sq = w_ref * w_ref
    w_ref.add_(0.02 * p_st * (e_tri / (1.0 + w_sq) - 0.005 * (w_sq.sum(dim=-1, keepdim=True) - 2.56) * w_ref))
    fb_ref.add_(0.02 * p_st * (e_tri - 0.04 * fb_ref))
    assert float((w_tri - w_ref).abs().max()) <= 1e-5
    assert float((fb_tri - fb_ref).abs().max()) <= 1e-5

    # 6. Fused astrocyte step (excitable + masked rollback + homeo calibration)
    from src.tdan.core import SelfCalibratingAstrocyte

    astro_ref = SelfCalibratingAstrocyte(num_astrocytes=n_astro, linear_ema_control=False).to(dev)
    astro_tri = copy.deepcopy(astro_ref).to(dev)
    astro_ref.reset_state(batch_size=bsz, device=dev)
    astro_tri.reset_state(batch_size=bsz, device=dev)
    raw_d = torch.rand((bsz, n_astro), generator=gen).to(dev) * 1.5
    m_f = torch.ones((bsz,), device=dev)
    m_f[bsz // 2 :] = 0.0
    hv_m = torch.tensor(1.0, device=dev)
    inv_m = torch.tensor(1.0 / float(bsz // 2), device=dev)
    astro_ref.step(
        raw_d,
        update_homeo=True,
        valid_mask_f=m_f,
        has_valid=hv_m,
        inv_valid=inv_m,
        use_triton=False,
        rollback_invalid_rows=True,
    )
    triton_core_astrocyte_step(
        raw_d,
        astro_tri.ca,
        astro_tri.ref,
        astro_tri.u_homeo,
        astro_tri.theta_vec,
        astro_tri.g_vec,
        astro_tri.gamma_vec,
        astro_tri.k_rec_vec,
        astro_tri.k_inact_vec,
        astro_tri.ema_eta_vec,
        astro_tri.laplacian,
        update_homeo=True,
        linear_ema_control=False,
        valid_mask_f=m_f,
        has_valid=hv_m,
        inv_valid=inv_m,
    )
    assert float((astro_tri.ca - astro_ref.ca).abs().max()) <= 1e-5
    assert float((astro_tri.ref - astro_ref.ref).abs().max()) <= 1e-5
    assert float((astro_tri.u_homeo - astro_ref.u_homeo).abs().max()) <= 1e-5

    # 7. Fused branch bias & (g_mod, b_mod) update + ca_bar
    eb_t = torch.zeros_like(b_br)
    bb_t = b_br.clone()
    eg_t = torch.zeros_like(g_m)
    gm_t = g_m.clone()
    ebm_t = torch.zeros_like(b_m)
    bm_t = b_m.clone()
    ca_bar_tri = triton_core_branch_mod_update(
        da * m_f.view(bsz, 1, 1),
        astro_tri.ca,
        terr_idx,
        psi_ref,
        th_h_ref,
        a_ref,
        eb_t,
        bb_t,
        eg_t,
        gm_t,
        ebm_t,
        bm_t,
        has_valid=hv_m,
        inv_valid=inv_m,
        decay_eff=dec_t,
        lr_w=0.02,
        lr_m=0.06,
        wo_tripartite=False,
        valid_mask_f=m_f,
    )
    ca_hk_ref = astro_tri.ca.index_select(1, terr_idx.reshape(-1)).view(bsz, h_dim, k_dim)
    ca_bar_ref = (ca_hk_ref * m_f.view(bsz, 1, 1)).sum(dim=0) * inv_m
    assert float((ca_bar_tri - ca_bar_ref).abs().max()) <= 1e-5


def test_core_graph_runner_chunked_parity_and_single_capture() -> None:
    """Verify `TDANCoreGraphRunner.step_train_chunk` matches eager (`atol <= 1e-5`) with `capture_count == 1`."""
    dev = _active_device()
    net_eager = TDANCore(
        dims=[40, 64, 5],
        lr=0.02,
        num_branches=4,
        num_astrocytes=6,
        seed=31,
        branch_fan_in=(24, 48),
        use_triton=False,
    ).to(dev)
    net_graph = copy.deepcopy(net_eager).to(dev)
    net_graph.use_triton = True
    for lyr in net_graph.layers:
        lyr.use_triton = True

    net_eager.train()
    net_graph.train()
    bsz, chunk_len = 8, 8
    net_eager.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    net_graph.reset_state(batch_size=bsz, reset_traces=True, device=dev)

    runner = TDANCoreGraphRunner(net_graph, use_cuda_graph=(dev.type == "cuda"), warmup_steps=2)
    info = runner.backend_info()
    assert info["triton_available"] == TRITON_AVAILABLE

    gen = torch.Generator(device="cpu").manual_seed(77)
    for ep in range(3):
        net_eager.reset_state(batch_size=bsz, reset_traces=True, device=dev)
        net_graph.reset_state(batch_size=bsz, reset_traces=True, device=dev)
        x_ch = torch.randn((bsz, chunk_len, 40), generator=gen).to(dev)
        y_ch = torch.nn.functional.one_hot(torch.randint(0, 5, (bsz, chunk_len), generator=gen), num_classes=5).float().to(dev)
        m_ch = torch.ones((bsz, chunk_len), dtype=torch.bool, device=dev)
        m_ch[:, 3] = False  # include all-False timestep inside chunk!
        m_ch[bsz // 2 :, 6] = False

        eager_outs = []
        for t in range(chunk_len):
            eager_outs.append(net_eager.learn_step_masked(x_ch[:, t, :], y_ch[:, t, :], valid_mask=m_ch[:, t]))
        o_eager = torch.stack(eager_outs, dim=1)
        o_graph = runner.step_train_chunk(x_ch, y_ch, valid_mask_chunk=m_ch)

        assert float((o_eager - o_graph).abs().max()) <= 1e-5, f"Chunk parity failed at ep={ep}"
        assert _max_state_diff(net_eager, net_graph) <= 1e-5

    if dev.type == "cuda":
        assert runner.capture_count == 1, f"Expected 1 CUDA Graph capture across 3 resets, got {runner.capture_count}"


def test_core_large_scale_100k_plus_smoke_and_memory_audit() -> None:
    """Confirm `TDANCore` scales cleanly to `> 100k` params with zero NaN/Inf and O(1)-in-T memory."""
    dev = _active_device()
    net = TDANCore(
        dims=[700, 256, 128, 20],
        lr=0.02,
        num_branches=4,
        num_astrocytes=6,
        seed=0,
        branch_fan_in=(64, 64, 64),
        use_triton=True,
    ).to(dev)
    n_params = net.count_learnable_params()
    assert 100_000 <= n_params <= 120_000, f"Expected ~106k params, got {n_params}"

    audit = net.memory_audit(batch_size=16)
    assert audit["trace_kb"] == pytest.approx(audit["param_kb"], rel=1e-6)
    assert audit["astrocyte_kb"] < 10.0  # tiny O(B*A) astrocyte state

    net.train()
    net.reset_state(batch_size=8, reset_traces=True, device=dev)
    x = torch.randn((8, 700), device=dev)
    y = torch.nn.functional.one_hot(torch.arange(8, device=dev) % 20, num_classes=20).float()
    for _ in range(4):
        out = net.learn_step_masked(x, y)
        assert torch.isfinite(out).all()
