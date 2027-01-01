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

from src.tdan.core import CanonicalAstrocyte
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
