"""SRAM-Fused Triton Astrocyte Kernel for `SelfCalibratingAstrocyte` (`src/tdan/core.py`).

Provides zero-host-sync, CUDA-Graph-compatible fused execution of the 2-variable excitable
Li-Rinzel + Cx43 Laplacian astrocyte step on Linux CUDA GPUs (e.g., Colab Pro T4), with
exact PyTorch fallback on Windows/CPU or `float64`.

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/.backward()/.item()).
"""

from __future__ import annotations

from typing import Optional, Union

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except Exception:  # pragma: no cover - Windows / non-Triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

ScalarOrTensor = Union[float, torch.Tensor]


def can_use_triton_for(x: torch.Tensor, use_triton: bool = True) -> bool:
    """Return True iff Triton fused kernels are enabled and supported for tensor `x`."""
    return bool(use_triton and TRITON_AVAILABLE and x.is_cuda and x.dtype == torch.float32)


if TRITON_AVAILABLE:

    @triton.jit
    def _tl_sigmoid(x):
        """Version-independent, overflow-free sigmoid(x) using only `tl.exp`."""
        ax = tl.abs(x)
        e = tl.exp(-ax)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _core_astrocyte_step_kernel(
        raw_drive_ptr,
        ca_ptr,
        ref_ptr,
        u_homeo_ptr,
        theta_ptr,
        g_ptr,
        gamma_ptr,
        k_rec_ptr,
        k_inact_ptr,
        ema_eta_ptr,
        lap_ptr,
        mask_ptr,
        has_valid_ptr,
        inv_valid_ptr,
        has_valid_val,
        inv_valid_val,
        B,
        A: tl.constexpr,
        BLOCK_A: tl.constexpr,
        BLOCK_B: tl.constexpr,
        UPDATE_HOMEO: tl.constexpr,
        LINEAR_EMA: tl.constexpr,
        HAS_MASK: tl.constexpr,
        ROLLBACK_INVALID: tl.constexpr,
        USE_TENSOR_SCALARS: tl.constexpr,
        HOMEO_SIGMA0: tl.constexpr,
        HOMEO_ETA: tl.constexpr,
        DT: tl.constexpr,
        V_SERCA: tl.constexpr,
        K_SERCA_SQ: tl.constexpr,
        LAMBDA_LEAK: tl.constexpr,
        KAPPA_GAP: tl.constexpr,
        C_BASE: tl.constexpr,
    ):
        """Single-launch fused homeostatic calibration + suprathreshold Li-Rinzel + Cx43 + masked rollback."""
        a_offs = tl.arange(0, BLOCK_A)
        a_mask = a_offs < A

        if USE_TENSOR_SCALARS:
            hv = tl.load(has_valid_ptr).to(tl.float32)
            inv_v = tl.load(inv_valid_ptr).to(tl.float32)
        else:
            hv = has_valid_val
            inv_v = inv_valid_val

        u_h = tl.load(u_homeo_ptr + a_offs, mask=a_mask, other=0.5).to(tl.float32)

        if UPDATE_HOMEO:
            sq_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)
            for b_start in range(0, B, BLOCK_B):
                b_offs = b_start + tl.arange(0, BLOCK_B)
                b_mask = b_offs < B
                u_raw = tl.load(
                    raw_drive_ptr + b_offs[:, None] * A + a_offs[None, :],
                    mask=b_mask[:, None] & a_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                u_pos = tl.maximum(u_raw, 0.0)
                if HAS_MASK:
                    m_b = tl.load(mask_ptr + b_offs, mask=b_mask, other=0.0).to(tl.float32)
                    sq_acc += tl.sum((u_pos * u_pos) * m_b[:, None], axis=0)
                else:
                    sq_acc += tl.sum(u_pos * u_pos, axis=0)
            u_rms = tl.sqrt(sq_acc * inv_v + 1e-8)
            u_h_cand = u_h + (u_rms - u_h) * (hv * HOMEO_ETA)
            u_h = tl.where(hv == 0.0, u_h, u_h_cand)
            tl.store(u_homeo_ptr + a_offs, u_h, mask=a_mask)

        inv_denom = 1.0 / (HOMEO_SIGMA0 + u_h)

        if LINEAR_EMA:
            eta_vec = tl.load(ema_eta_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
        else:
            th = tl.load(theta_ptr + a_offs, mask=a_mask, other=0.5).to(tl.float32)
            gv = tl.load(g_ptr + a_offs, mask=a_mask, other=6.0).to(tl.float32)
            gam = tl.load(gamma_ptr + a_offs, mask=a_mask, other=1.0).to(tl.float32)
            kr = tl.load(k_rec_ptr + a_offs, mask=a_mask, other=0.1).to(tl.float32)
            ki = tl.load(k_inact_ptr + a_offs, mask=a_mask, other=0.2).to(tl.float32)
            s0 = _tl_sigmoid(-gv * th)
            inv_sp = 1.0 / tl.maximum(1.0 - s0, 1e-12)
            lap = tl.load(
                lap_ptr + a_offs[:, None] * A + a_offs[None, :],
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

            u_pos = tl.maximum(u_raw, 0.0)
            u_tilde = tl.minimum(tl.maximum(u_pos * inv_denom[None, :], 0.0), 3.0)
            c_pos = tl.minimum(tl.maximum(c_old, 0.0), 1.0)
            r_pos = tl.minimum(tl.maximum(r_old, 0.0), 1.0)

            if LINEAR_EMA:
                c_cand = tl.minimum(tl.maximum((1.0 - eta_vec[None, :]) * c_pos + eta_vec[None, :] * u_tilde, 0.0), 1.0)
                r_cand = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
            else:
                z_cicr = u_tilde + gam[None, :] * c_pos
                sig_raw = _tl_sigmoid(gv[None, :] * (z_cicr - th[None, :]))
                cicr_open = tl.maximum((sig_raw - s0[None, :]) * inv_sp[None, :], 0.0)
                j_cicr = (1.0 - r_pos) * cicr_open
                c_sq = c_pos * c_pos
                j_serca = (V_SERCA * c_sq) / (K_SERCA_SQ + c_sq)
                j_leak = LAMBDA_LEAK * c_pos
                j_diff = tl.sum(c_pos[:, :, None] * lap[None, :, :], axis=1)
                dc = j_cicr - j_serca - j_leak - KAPPA_GAP * j_diff
                c_supra = tl.maximum(c_pos - C_BASE, 0.0)
                dr = ki[None, :] * c_supra * (1.0 - r_pos) - kr[None, :] * r_pos
                c_cand = tl.minimum(tl.maximum(c_pos + DT * dc, 0.0), 1.0)
                r_cand = tl.minimum(tl.maximum(r_pos + DT * dr, 0.0), 1.0)

            if HAS_MASK and ROLLBACK_INVALID:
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
    u_homeo: torch.Tensor,
    theta_vec: torch.Tensor,
    g_vec: torch.Tensor,
    gamma_vec: torch.Tensor,
    k_rec_vec: torch.Tensor,
    k_inact_vec: torch.Tensor,
    ema_eta_vec: torch.Tensor,
    laplacian: torch.Tensor,
    *,
    update_homeo: bool,
    linear_ema_control: bool,
    valid_mask_f: Optional[torch.Tensor] = None,
    rollback_invalid_rows: bool = False,
    has_valid: ScalarOrTensor = 1.0,
    inv_valid: Optional[ScalarOrTensor] = None,
    homeo_sigma0: float = 0.25,
    homeo_eta: float = 0.01,
    dt: float = 0.15,
    v_serca: float = 0.55,
    k_serca: float = 0.25,
    lambda_leak: float = 0.20,
    kappa_gap: float = 0.20,
    c_base: float = 0.10,
) -> None:
    """In-place 1-launch fused Triton astrocyte step (supports CUDA Graphs and exact masked rollback)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    rd_c = raw_drive.contiguous()
    bsz, n_astro = int(rd_c.shape[0]), int(rd_c.shape[1])
    block_a = 16 if n_astro <= 16 else 32
    block_b = 64 if bsz >= 64 else 32

    has_mask = valid_mask_f is not None
    mask_c = valid_mask_f.contiguous() if valid_mask_f is not None else ca

    use_tensor = (
        isinstance(has_valid, torch.Tensor)
        or isinstance(inv_valid, torch.Tensor)
        or (has_mask and inv_valid is None)
    )
    if use_tensor:
        hv_t = (
            has_valid.to(device=ca.device, dtype=torch.float32).reshape(())
            if isinstance(has_valid, torch.Tensor)
            else torch.tensor(float(has_valid), device=ca.device, dtype=torch.float32)
        )
        if inv_valid is None:
            iv_t = (
                (hv_t / torch.clamp(mask_c.sum(), min=1.0))
                if has_mask
                else torch.tensor(1.0 / float(max(1, bsz)), device=ca.device, dtype=torch.float32)
            )
        elif isinstance(inv_valid, torch.Tensor):
            iv_t = inv_valid.to(device=ca.device, dtype=torch.float32).reshape(())
        else:
            iv_t = torch.tensor(float(inv_valid), device=ca.device, dtype=torch.float32)
        hv_val = 1.0
        iv_val = 1.0
    else:
        hv_t = ca
        iv_t = ca
        hv_val = float(has_valid)
        iv_val = (1.0 / float(max(1, bsz))) if inv_valid is None else float(inv_valid)

    _core_astrocyte_step_kernel[(1,)](
        rd_c,
        ca,
        ref,
        u_homeo,
        theta_vec.contiguous(),
        g_vec.contiguous(),
        gamma_vec.contiguous(),
        k_rec_vec.contiguous(),
        k_inact_vec.contiguous(),
        ema_eta_vec.contiguous(),
        laplacian.contiguous(),
        mask_c,
        hv_t,
        iv_t,
        hv_val,
        iv_val,
        bsz,
        A=n_astro,
        BLOCK_A=block_a,
        BLOCK_B=block_b,
        UPDATE_HOMEO=bool(update_homeo),
        LINEAR_EMA=bool(linear_ema_control),
        HAS_MASK=bool(has_mask),
        ROLLBACK_INVALID=bool(rollback_invalid_rows),
        USE_TENSOR_SCALARS=bool(use_tensor),
        HOMEO_SIGMA0=float(homeo_sigma0),
        HOMEO_ETA=float(homeo_eta),
        DT=float(dt),
        V_SERCA=float(v_serca),
        K_SERCA_SQ=float(k_serca * k_serca),
        LAMBDA_LEAK=float(lambda_leak),
        KAPPA_GAP=float(kappa_gap),
        C_BASE=float(c_base),
    )
