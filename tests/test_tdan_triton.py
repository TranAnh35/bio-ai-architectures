"""Verification Suite for Fused Triton Astrocyte Kernel (`src/tdan/triton_kernels.py`).

Verifies exact parity (`atol <= 1e-5` fp32) between `SelfCalibratingAstrocyte(..., use_triton=True)`
and PyTorch reference (`use_triton=False`) across both excitable Li-Rinzel (with suprathreshold
IP3R2 inactivation) and Linear EMA control, including partial and all-False `valid_mask_f` rollback.
"""

from __future__ import annotations

import copy

import pytest
import torch

from src.tdan.core import SelfCalibratingAstrocyte
from src.tdan.triton_kernels import TRITON_AVAILABLE


def test_triton_astrocyte_parity_and_masked_rollback() -> None:
    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Triton + CUDA required for fused astrocyte GPU parity test")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(77)

    for linear_ema in (False, True):
        astro_ref = SelfCalibratingAstrocyte(num_astrocytes=6, linear_ema_control=linear_ema).to(dev)
        astro_tri = copy.deepcopy(astro_ref)
        astro_ref.reset_state(batch_size=16, device=dev)
        astro_tri.reset_state(batch_size=16, device=dev)

        for step in range(25):
            raw = torch.rand((16, 6), generator=gen, device=dev) * 2.0
            if step % 5 == 0:
                mask = torch.zeros((16,), device=dev)
                has_v = torch.zeros((), device=dev)
                inv_v = torch.zeros((), device=dev)
            elif step % 3 == 0:
                mask = torch.cat([torch.ones(10, device=dev), torch.zeros(6, device=dev)])
                has_v = torch.ones((), device=dev)
                inv_v = torch.tensor(1.0 / 10.0, device=dev)
            else:
                mask = None
                has_v = 1.0
                inv_v = None

            c_ref, p_ref = astro_ref.step(
                raw,
                update_homeo=True,
                valid_mask_f=mask,
                has_valid=has_v,
                inv_valid=inv_v,
                use_triton=False,
                rollback_invalid_rows=(mask is not None),
            )
            c_tri, p_tri = astro_tri.step(
                raw,
                update_homeo=True,
                valid_mask_f=mask,
                has_valid=has_v,
                inv_valid=inv_v,
                use_triton=True,
                rollback_invalid_rows=(mask is not None),
            )
            assert float((c_ref - c_tri).abs().max()) <= 1e-5
            assert float((astro_ref.ref - astro_tri.ref).abs().max()) <= 1e-5
            assert float((p_ref - p_tri).abs().max()) <= 1e-5
            assert float((astro_ref.u_homeo - astro_tri.u_homeo).abs().max()) <= 1e-5
