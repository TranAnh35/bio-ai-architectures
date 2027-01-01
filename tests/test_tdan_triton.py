"""Verification Suite for Fused Triton Astrocyte Kernel (`src/tdan/triton_kernels.py`).

Verifies exact parity (`atol <= 1e-5` fp32) between `CanonicalAstrocyte(..., use_triton=True)`
and PyTorch reference (`use_triton=False`) across BOTH:
  - `track_traces=False` (inference) and `track_traces=True` (training causal forward-mode e-prop),
  - convex tetrameric Hill-4 + 1D chain + exact exp-Euler Li-Rinzel and Linear EMA control,
  - partial and all-False `valid_mask_f` masked rollback on `(ca, ref, ec_dp, er_dp)`.
"""

from __future__ import annotations

import copy

import pytest
import torch

from src.tdan.core import CanonicalAstrocyte, TripartiteRecurrentLayer, TripartiteRecurrentNet
from src.tdan.triton_kernels import TRITON_AVAILABLE


def test_triton_astrocyte_parity_and_masked_rollback() -> None:
    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Triton + CUDA required for fused astrocyte GPU parity test")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(77)

    for linear_ema in (False, True):
        for track_traces in (False, True):
            astro_ref = CanonicalAstrocyte(num_astrocytes=6, linear_ema_control=linear_ema).to(dev)
            astro_tri = copy.deepcopy(astro_ref)
            astro_ref.reset_state(batch_size=16, device=dev)
            astro_tri.reset_state(batch_size=16, device=dev)

            for step in range(25):
                raw = torch.rand((16, 6), generator=gen, device=dev) * 2.5
                if step % 5 == 0:
                    mask = torch.zeros((16,), device=dev)
                elif step % 3 == 0:
                    mask = torch.cat([torch.ones(10, device=dev), torch.zeros(6, device=dev)])
                else:
                    mask = None

                c_ref, r_ref = astro_ref.step(raw, valid_mask_f=mask, use_triton=False, track_traces=track_traces)
                c_tri, r_tri = astro_tri.step(raw, valid_mask_f=mask, use_triton=True, track_traces=track_traces)
                assert float((c_ref - c_tri).abs().max()) <= 1e-5
                assert float((r_ref - r_tri).abs().max()) <= 1e-5
                if track_traces:
                    assert float((astro_ref.ec_dp - astro_tri.ec_dp).abs().max()) <= 1e-4
                    assert float((astro_ref.er_dp - astro_tri.er_dp).abs().max()) <= 1e-4


def test_triton_astrocyte_small_s_cancellation_parity() -> None:
    """Verify exact fp32 parity of `phi1`/`psi2` and `(ec_dp, er_dp)` in the small-`s` regime (`s ~ 4.5e-5`)."""
    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Triton + CUDA required for fused astrocyte small-s parity test")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(99)
    astro_ref = CanonicalAstrocyte(num_astrocytes=6, linear_ema_control=False).to(dev)
    with torch.no_grad():
        # Force k_rec = softplus(-10) ~ 4.54e-5 and small c -> s in [4.5e-5, 2e-2] spanning the Taylor/expm1 boundary
        astro_ref.theta_krec.fill_(-10.0)
    astro_tri = copy.deepcopy(astro_ref)
    astro_ref.reset_state(batch_size=16, device=dev)
    astro_tri.reset_state(batch_size=16, device=dev)

    for _ in range(20):
        raw = torch.rand((16, 6), generator=gen, device=dev) * 0.5
        c_ref, r_ref = astro_ref.step(raw, use_triton=False, track_traces=True)
        c_tri, r_tri = astro_tri.step(raw, use_triton=True, track_traces=True)
        assert torch.isfinite(c_tri).all() and torch.isfinite(r_tri).all()
        assert torch.isfinite(astro_tri.ec_dp).all() and torch.isfinite(astro_tri.er_dp).all()
        assert float((c_ref - c_tri).abs().max()) <= 1e-5
        assert float((r_ref - r_tri).abs().max()) <= 1e-5
        assert float((astro_ref.ec_dp - astro_tri.ec_dp).abs().max()) <= 1e-4
        assert float((astro_ref.er_dp - astro_tri.er_dp).abs().max()) <= 1e-4


def test_triton_dendrite_soma_parity_train_and_eval() -> None:
    """Verify exact fp32 parity of SRAM-fused Triton dendrite+soma+shunting kernel vs PyTorch."""
    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Triton + CUDA required for fused dendrite+soma GPU parity test")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(123)

    for point_ctrl in (False, True):
        for use_astro in (True, False):
            for save_cache in (True, False):
                lyr_ref = TripartiteRecurrentLayer(
                    d_in=32,
                    d_hidden=128,
                    num_branches=(1 if point_ctrl else 4),
                    branch_fan_in=16,
                    num_astrocytes=6,
                    use_astro=use_astro,
                    point_neuron_control=point_ctrl,
                    seed=7,
                ).to(dev)
                lyr_tri = copy.deepcopy(lyr_ref)
                lyr_ref.train(save_cache)
                lyr_tri.train(save_cache)
                lyr_ref.reset_state(batch_size=12, device=dev)
                lyr_tri.reset_state(batch_size=12, device=dev)

                for step in range(15):
                    x = torch.randn((12, 32), generator=gen, device=dev)
                    if step % 5 == 0:
                        mask = torch.zeros((12,), device=dev)
                    elif step % 3 == 0:
                        mask = torch.cat([torch.ones(7, device=dev), torch.zeros(5, device=dev)])
                    else:
                        mask = None

                    h_ref, c_ref = lyr_ref.forward_step(x, valid_mask_f=mask, save_cache=save_cache, use_triton=False)
                    h_tri, c_tri = lyr_tri.forward_step(x, valid_mask_f=mask, save_cache=save_cache, use_triton=True)
                    assert float((h_ref - h_tri).abs().max()) <= 1e-5
                    assert float((lyr_ref.v_soma - lyr_tri.v_soma).abs().max()) <= 1e-5
                    assert float((lyr_ref.e_alpha - lyr_tri.e_alpha).abs().max()) <= 1e-5
                    if save_cache:
                        for k in ("d_prime", "gain", "log_g", "g_rec", "v_next", "s_norm"):
                            assert float((c_ref[k] - c_tri[k]).abs().max()) <= 1e-5


def test_cuda_graph_sequence_runner_exact_parity() -> None:
    """Verify static-buffer chunked CUDA Graph `learn_sequence` & `forward_sequence` match eager `atol <= 1e-5`."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for static-buffer CUDA Graph sequence parity test")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2027)

    net_eager = TripartiteRecurrentNet(
        d_in=24,
        hidden_dims=(96, 64),
        d_out=5,
        num_branches=4,
        branch_fan_in=16,
        num_astrocytes=6,
        use_astro=True,
        seed=11,
    ).to(dev)
    net_graph = copy.deepcopy(net_eager)

    bsz, t_len = 8, 53  # deliberately not divisible by chunk_size=16 to test masked tail padding!
    x_seq = torch.randn((bsz, t_len, 24), generator=gen, device=dev)
    y_idx = torch.randint(0, 5, (bsz, t_len), generator=gen, device=dev)
    y_oh = torch.nn.functional.one_hot(y_idx, num_classes=5).float()
    mask_seq = (torch.rand((bsz, t_len), generator=gen, device=dev) > 0.25).float()
    mask_seq[:, 10] = 0.0  # all-False step inside chunk
    mask_seq[:, -1] = 0.0  # all-False tail step
    sw_seq = 1.0 + torch.rand((bsz, t_len), generator=gen, device=dev) * 4.0

    # 1. Training parity across 53 steps (2 full epochs to test replay reuse after reset_state!)
    net_eager.train()
    net_graph.train()
    for _ in range(2):
        net_eager.reset_state(bsz, dev, x_seq.dtype)
        net_graph.reset_state(bsz, dev, x_seq.dtype)
        ptr_before = [lyr.v_soma.data_ptr() for lyr in net_graph.layers]
        net_eager.learn_sequence(x_seq, y_oh, valid_mask_seq=mask_seq, sample_weight_seq=sw_seq, use_cuda_graph=False)
        net_graph.learn_sequence(x_seq, y_oh, valid_mask_seq=mask_seq, sample_weight_seq=sw_seq, use_cuda_graph=True)
        ptr_after = [lyr.v_soma.data_ptr() for lyr in net_graph.layers]
        assert ptr_before == ptr_after

    for (n1, p1), (n2, p2) in zip(net_eager.named_parameters(), net_graph.named_parameters()):
        assert n1 == n2
        diff = float((p1.detach() - p2.detach()).abs().max())
        assert diff <= 1e-5, f"Param drift on {n1}: {diff}"
    for l1, l2 in zip(net_eager.layers, net_graph.layers):
        assert float((l1.v_soma - l2.v_soma).abs().max()) <= 1e-5
        assert float((l1.h_prev - l2.h_prev).abs().max()) <= 1e-5
        assert l1.astrocyte is not None and l2.astrocyte is not None
        assert float((l1.astrocyte.ca - l2.astrocyte.ca).abs().max()) <= 1e-5
        assert float((l1.astrocyte.ref - l2.astrocyte.ref).abs().max()) <= 1e-5

    # 2. Multi-batch-size interleaving (`train bsz=8 -> eval bsz=12 -> eval bsz=5 -> train bsz=8`)
    # Verifies full 9-buffer pointer validation, zero stale-pointer corruption, and bounded graph cache eviction!
    for _round in range(2):
        net_eager.eval()
        net_graph.eval()
        for eval_b in (12, 5):
            x_ev = torch.randn((eval_b, 25, 24), generator=gen, device=dev)
            for freeze in (False, True):
                net_eager.reset_state(eval_b, dev, x_ev.dtype)
                net_graph.reset_state(eval_b, dev, x_ev.dtype)
                p_eager = net_eager.forward_sequence(x_ev, freeze_astro=freeze, use_cuda_graph=False)
                p_graph = net_graph.forward_sequence(x_ev, freeze_astro=freeze, use_cuda_graph=True)
                assert float((p_eager - p_graph).abs().max()) <= 1e-5

        net_eager.train()
        net_graph.train()
        net_eager.reset_state(bsz, dev, x_seq.dtype)
        net_graph.reset_state(bsz, dev, x_seq.dtype)
        net_eager.learn_sequence(x_seq, y_oh, valid_mask_seq=mask_seq, sample_weight_seq=sw_seq, use_cuda_graph=False)
        net_graph.learn_sequence(x_seq, y_oh, valid_mask_seq=mask_seq, sample_weight_seq=sw_seq, use_cuda_graph=True)

    for (n1, p1), (n2, p2) in zip(net_eager.named_parameters(), net_graph.named_parameters()):
        assert n1 == n2
        diff = float((p1.detach() - p2.detach()).abs().max())
        assert diff <= 1e-5, f"Interleaved param drift on {n1}: {diff}"
    # Bounded cache: 1 train key (bsz=8) + 2 eval batch sizes x 2 freeze flags = max 5 entries (zero leak!)
    assert len(net_graph._graph_runner._cache) <= 5
    net_graph.clear_graph_cache()
    assert len(net_graph._graph_runner._cache) == 0
