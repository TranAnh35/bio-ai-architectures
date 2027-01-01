"""Verification Suite for Fused Triton Astrocyte Kernel (`src/tdan/triton_kernels.py`).

Verifies exact parity (`atol <= 1e-5` fp32) between `CanonicalAstrocyte(..., use_triton=True)`
and PyTorch reference (`use_triton=False`) across both convex tetrameric Hill-4 + 1D chain +
exact exponential-Euler Li-Rinzel and Linear EMA control, including partial and all-False masks.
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

            c_ref, r_ref = astro_ref.step(raw, valid_mask_f=mask, use_triton=False, track_traces=False)
            c_tri, r_tri = astro_tri.step(raw, valid_mask_f=mask, use_triton=True, track_traces=False)
            assert float((c_ref - c_tri).abs().max()) <= 1e-5
            assert float((r_ref - r_tri).abs().max()) <= 1e-5
