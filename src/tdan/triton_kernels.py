"""SRAM-Fused Triton Astrocyte Kernel for `CanonicalAstrocyte` (`src/tdan/core.py`).

Provides zero-host-sync, CUDA-Graph-compatible fused execution of the zero-magic-number convex
tetrameric Hill-4 + 1D radial chain Cx43 + exact exponential-Euler Li-Rinzel astrocyte step on
Linux CUDA GPUs (e.g., Colab Pro T4), with exact PyTorch fallback on Windows/CPU or `float64`.

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/.backward()/.item()).
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except Exception:  # pragma: no cover - Windows / non-Triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def can_use_triton_for(x: torch.Tensor, use_triton: bool = True) -> bool:
    """Return True iff Triton fused kernels are enabled and supported for tensor `x`."""
    return bool(use_triton and TRITON_AVAILABLE and x.is_cuda and x.dtype == torch.float32)


if TRITON_AVAILABLE:

    @triton.jit
    def _core_astrocyte_step_kernel(
        raw_drive_ptr,
        ca_ptr,
        ref_ptr,
        lam_c_ptr,
        kappa_ptr,
        theta_ptr,
        gamma_ptr,
        k_in_ptr,
        k_rec_ptr,
        eta_ptr,
        nbr_ptr,
        mask_ptr,
        B,
        A: tl.constexpr,
        BLOCK_A: tl.constexpr,
        BLOCK_B: tl.constexpr,
        LINEAR_EMA: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """Single-launch fused convex tetrameric Hill-4 + 1D chain Cx43 + exp-Euler Li-Rinzel step."""
        a_offs = tl.arange(0, BLOCK_A)
        a_mask = a_offs < A

        if LINEAR_EMA:
            eta_vec = tl.load(eta_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
        else:
            lam_c = tl.load(lam_c_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
            kappa = tl.load(kappa_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
            th = tl.maximum(tl.load(theta_ptr + a_offs, mask=a_mask, other=1.0).to(tl.float32), 1e-12)
            gam = tl.load(gamma_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
            kin = tl.load(k_in_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
            krec = tl.load(k_rec_ptr + a_offs, mask=a_mask, other=1.0).to(tl.float32)
            nbr = tl.load(
                nbr_ptr + a_offs[:, None] * A + a_offs[None, :],
                mask=a_mask[:, None] & a_mask[None, :],
                other=0.0,
            ).to(tl.float32)

        for b_start in range(0, B, BLOCK_B):
            b_offs = b_start + tl.arange(0, BLOCK_B)
            b_mask = b_offs < B
            ba_offs = b_offs[:, None] * A + a_offs[None, :]
            ba_mask = b_mask[:, None] & a_mask[None, :]

            u_raw = tl.load(raw_drive_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
            c_old = tl.load(ca_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
            r_old = tl.load(ref_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
            i_pos = tl.maximum(u_raw, 0.0)

            if LINEAR_EMA:
                c_cand = (1.0 - eta_vec[None, :]) * c_old + eta_vec[None, :] * i_pos
                r_cand = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
            else:
                c_nbr = tl.sum(c_old[:, :, None] * nbr[None, :, :], axis=1)
                c_diff = (1.0 - kappa[None, :]) * c_old + kappa[None, :] * c_nbr
                z_pos = tl.maximum(i_pos + gam[None, :] * c_old, 0.0)

                r_lo = z_pos / th[None, :]
                r2_lo = r_lo * r_lo
                r4_lo = r2_lo * r2_lo
                phi_lo = r4_lo / (1.0 + r4_lo)

                r_hi = th[None, :] / tl.maximum(z_pos, 1e-12)
                r2_hi = r_hi * r_hi
                r4_hi = r2_hi * r2_hi
                phi_hi = 1.0 / (1.0 + r4_hi)

                phi = tl.where(z_pos > th[None, :], phi_hi, phi_lo)
                c_cand = (1.0 - lam_c[None, :]) * c_diff + lam_c[None, :] * (1.0 - r_old) * phi

                s = kin[None, :] * c_old + krec[None, :]
                es = tl.exp(-s)
                small = s <= 1e-6
                s_safe = tl.where(small, 1.0, s)
                phi1 = tl.where(small, 1.0 - 0.5 * s, (1.0 - es) / s_safe)
                r_cand = es * r_old + (kin[None, :] * c_old) * phi1

            if HAS_MASK:
                m_b = tl.load(mask_ptr + b_offs, mask=b_mask, other=0.0).to(tl.float32)
                c_next = tl.where(m_b[:, None] > 0.0, c_cand, c_old)
                r_next = tl.where(m_b[:, None] > 0.0, r_cand, r_old)
            else:
                c_next = c_cand
                r_next = r_cand

            tl.store(ca_ptr + ba_offs, c_next, mask=ba_mask)
            tl.store(ref_ptr + ba_offs, r_next, mask=ba_mask)


def triton_core_astrocyte_step(
    raw_drive: torch.Tensor,
    ca: torch.Tensor,
    ref: torch.Tensor,
    lam_c: torch.Tensor,
    kappa: torch.Tensor,
    theta: torch.Tensor,
    gamma: torch.Tensor,
    k_in: torch.Tensor,
    k_rec: torch.Tensor,
    eta: torch.Tensor,
    nbr_avg_mat: torch.Tensor,
    *,
    linear_ema_control: bool,
    valid_mask_f: Optional[torch.Tensor] = None,
) -> None:
    """In-place 1-launch fused Triton step for `CanonicalAstrocyte` (zero magic constants, CUDA Graph safe)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not (ca.is_contiguous() and ref.is_contiguous()):
        raise ValueError("ca and ref must be contiguous tensors for in-place Triton update")
    rd_c = raw_drive.contiguous()
    bsz, n_astro = int(rd_c.shape[0]), int(rd_c.shape[1])
    if n_astro > 32:
        raise ValueError(f"triton_core_astrocyte_step supports num_astrocytes <= 32, got {n_astro}")
    block_a = 16 if n_astro <= 16 else 32
    block_b = 64 if bsz >= 64 else 32
    has_mask = valid_mask_f is not None
    mask_c = (
        valid_mask_f.to(device=ca.device, dtype=torch.float32).contiguous()
        if valid_mask_f is not None
        else ca
    )

    _core_astrocyte_step_kernel[(1,)](
        rd_c,
        ca,
        ref,
        lam_c.contiguous(),
        kappa.contiguous(),
        theta.contiguous(),
        gamma.contiguous(),
        k_in.contiguous(),
        k_rec.contiguous(),
        eta.contiguous(),
        nbr_avg_mat.contiguous(),
        mask_c,
        bsz,
        A=n_astro,
        BLOCK_A=block_a,
        BLOCK_B=block_b,
        LINEAR_EMA=bool(linear_ema_control),
        HAS_MASK=bool(has_mask),
    )
