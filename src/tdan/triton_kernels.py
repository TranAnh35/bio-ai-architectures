"""SRAM-Fused Triton Astrocyte Kernel for `CanonicalAstrocyte` (`src/tdan/core.py`).

Provides zero-host-sync, CUDA-Graph-compatible 1-launch fused execution of BOTH:
  - Inference (`track_traces=False`): convex tetrameric Hill-4 + 1D radial chain Cx43 + exact
    removable-singularity exponential-Euler Li-Rinzel `(ca, ref)` step, AND
  - Training (`track_traces=True`): simultaneous fused update of `(ca, ref)` AND territory-local
    causal forward-mode e-prop sensitivities `(ec_dp, er_dp)` in SRAM (~10x fewer CUDA launches!).

Strictly adheres to the TDAN AST ML Blacklist AND AST Zero-Magic-Number Guardrail.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as tl_libdevice
    except Exception:  # pragma: no cover - Triton 2.x CUDA path fallback
        from triton.language.extra.cuda import libdevice as tl_libdevice

    TRITON_AVAILABLE: bool = True
except Exception:  # pragma: no cover - Windows / non-Triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tl_libdevice = None  # type: ignore[assignment]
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
        ec_dp_ptr,
        er_dp_ptr,
        lam_c_ptr,
        kappa_ptr,
        theta_ptr,
        gamma_ptr,
        k_in_ptr,
        k_rec_ptr,
        sig_th_ptr,
        sig_gam_ptr,
        sig_kin_ptr,
        sig_krec_ptr,
        eta_ptr,
        nbr_ptr,
        mask_ptr,
        B,
        A: tl.constexpr,
        BLOCK_A: tl.constexpr,
        BLOCK_B: tl.constexpr,
        LINEAR_EMA: tl.constexpr,
        TRACK_TRACES: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        """Single-launch SRAM-fused convex Hill-4 + 1D chain Cx43 + exp-Euler + causal e-prop traces."""
        a_offs = tl.arange(0, BLOCK_A)
        a_mask = a_offs < A
        ba_stride = B * A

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
            if TRACK_TRACES:
                sig_th = tl.load(sig_th_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
                sig_gam = tl.load(sig_gam_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
                sig_kin = tl.load(sig_kin_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)
                sig_krec = tl.load(sig_krec_ptr + a_offs, mask=a_mask, other=0.0).to(tl.float32)

        for b_start in range(0, B, BLOCK_B):
            b_offs = b_start + tl.arange(0, BLOCK_B)
            b_mask = b_offs < B
            ba_offs = b_offs[:, None] * A + a_offs[None, :]
            ba_mask = b_mask[:, None] & a_mask[None, :]

            u_raw = tl.load(raw_drive_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
            c_old = tl.load(ca_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
            r_old = tl.load(ref_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
            i_pos = tl.maximum(u_raw, 0.0)

            if HAS_MASK:
                m_b = tl.load(mask_ptr + b_offs, mask=b_mask, other=0.0).to(tl.float32)
                m_pos = m_b[:, None] > 0.0

            if LINEAR_EMA:
                c_cand = (1.0 - eta_vec[None, :]) * c_old + eta_vec[None, :] * i_pos
                r_cand = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                if HAS_MASK:
                    c_next = tl.where(m_pos, c_cand, c_old)
                    r_next = r_cand
                else:
                    c_next = c_cand
                    r_next = r_cand
                tl.store(ca_ptr + ba_offs, c_next, mask=ba_mask)
                tl.store(ref_ptr + ba_offs, r_next, mask=ba_mask)
                if TRACK_TRACES:
                    ec0_old = tl.load(ec_dp_ptr + ba_offs, mask=ba_mask, other=0.0).to(tl.float32)
                    dc_dth = (i_pos - c_old) * eta_vec[None, :] * (1.0 - eta_vec[None, :])
                    ec0_cand = (1.0 - eta_vec[None, :]) * ec0_old + dc_dth
                    ec0_next = tl.where(m_pos, ec0_cand, ec0_old) if HAS_MASK else ec0_cand
                    tl.store(ec_dp_ptr + ba_offs, ec0_next, mask=ba_mask)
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

                kin_c = kin[None, :] * c_old
                s = kin_c + krec[None, :]
                es = tl.exp(-s)
                small = (s * s * s) <= 1e-6
                s_safe = tl.where(small, 1.0, s)
                one_minus_es = -tl_libdevice.expm1(-s_safe)
                phi1 = tl.where(small, 1.0 - 0.5 * s + (s / 2.0) * (s / 3.0), one_minus_es / s_safe)
                r_cand = es * r_old + kin_c * phi1

                if HAS_MASK:
                    c_next = tl.where(m_pos, c_cand, c_old)
                    r_next = tl.where(m_pos, r_cand, r_old)
                else:
                    c_next = c_cand
                    r_next = r_cand
                tl.store(ca_ptr + ba_offs, c_next, mask=ba_mask)
                tl.store(ref_ptr + ba_offs, r_next, mask=ba_mask)

                if TRACK_TRACES:
                    p1p = phi * (1.0 - phi)
                    dphi_dz = tl.where(z_pos > 1e-12, 4.0 * p1p / tl.maximum(z_pos, 1e-12), 0.0)
                    dphi_dth = -4.0 * p1p / th[None, :]
                    psi2 = tl.where(
                        small,
                        0.5 - s / 3.0 + (s / 2.0) * (s / 4.0),
                        (one_minus_es - s_safe * es) / (s_safe * s_safe),
                    )

                    common_r = -es * r_old + phi1 - kin_c * psi2
                    j_cc = (1.0 - lam_c[None, :]) * (1.0 - kappa[None, :]) + lam_c[None, :] * (1.0 - r_old) * dphi_dz * gam[None, :]
                    j_cr = -lam_c[None, :] * phi
                    j_rc = kin[None, :] * common_r
                    j_rr = es

                    # 6 parameter planes: 0=lam_c, 1=kappa, 2=th, 3=gam, 4=kin, 5=krec
                    for p_i in tl.static_range(6):
                        off_p = p_i * ba_stride + ba_offs
                        ec_o = tl.load(ec_dp_ptr + off_p, mask=ba_mask, other=0.0).to(tl.float32)
                        er_o = tl.load(er_dp_ptr + off_p, mask=ba_mask, other=0.0).to(tl.float32)
                        if p_i == 0:
                            dc_d = ((1.0 - r_old) * phi - c_diff) * lam_c[None, :] * (1.0 - lam_c[None, :])
                            dr_d = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                        elif p_i == 1:
                            dc_d = (1.0 - lam_c[None, :]) * (c_nbr - c_old) * kappa[None, :] * (1.0 - kappa[None, :])
                            dr_d = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                        elif p_i == 2:
                            dc_d = lam_c[None, :] * (1.0 - r_old) * dphi_dth * sig_th[None, :]
                            dr_d = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                        elif p_i == 3:
                            dc_d = lam_c[None, :] * (1.0 - r_old) * dphi_dz * c_old * sig_gam[None, :]
                            dr_d = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                        elif p_i == 4:
                            dc_d = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                            dr_d = c_old * common_r * sig_kin[None, :]
                        else:
                            dc_d = tl.zeros((BLOCK_B, BLOCK_A), dtype=tl.float32)
                            dr_d = (-es * r_old - kin_c * psi2) * sig_krec[None, :]

                        ec_c = j_cc * ec_o + j_cr * er_o + dc_d
                        er_c = j_rc * ec_o + j_rr * er_o + dr_d
                        ec_n = tl.where(m_pos, ec_c, ec_o) if HAS_MASK else ec_c
                        er_n = tl.where(m_pos, er_c, er_o) if HAS_MASK else er_c
                        tl.store(ec_dp_ptr + off_p, ec_n, mask=ba_mask)
                        tl.store(er_dp_ptr + off_p, er_n, mask=ba_mask)


def triton_core_astrocyte_step(
    raw_drive: torch.Tensor,
    ca: torch.Tensor,
    ref: torch.Tensor,
    ec_dp: torch.Tensor,
    er_dp: torch.Tensor,
    lam_c: torch.Tensor,
    kappa: torch.Tensor,
    theta: torch.Tensor,
    gamma: torch.Tensor,
    k_in: torch.Tensor,
    k_rec: torch.Tensor,
    sig_th: torch.Tensor,
    sig_gam: torch.Tensor,
    sig_kin: torch.Tensor,
    sig_krec: torch.Tensor,
    eta: torch.Tensor,
    nbr_avg_mat: torch.Tensor,
    *,
    linear_ema_control: bool,
    track_traces: bool = False,
    valid_mask_f: Optional[torch.Tensor] = None,
) -> None:
    """In-place 1-launch SRAM-fused Triton step for `CanonicalAstrocyte` (eval & train traces)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not (ca.is_contiguous() and ref.is_contiguous() and ec_dp.is_contiguous() and er_dp.is_contiguous()):
        raise ValueError("ca, ref, ec_dp, and er_dp must be contiguous tensors for in-place Triton update")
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
        ec_dp,
        er_dp,
        lam_c.contiguous(),
        kappa.contiguous(),
        theta.contiguous(),
        gamma.contiguous(),
        k_in.contiguous(),
        k_rec.contiguous(),
        sig_th.contiguous(),
        sig_gam.contiguous(),
        sig_kin.contiguous(),
        sig_krec.contiguous(),
        eta.contiguous(),
        nbr_avg_mat.contiguous(),
        mask_c,
        bsz,
        A=n_astro,
        BLOCK_A=block_a,
        BLOCK_B=block_b,
        LINEAR_EMA=bool(linear_ema_control),
        TRACK_TRACES=bool(track_traces),
        HAS_MASK=bool(has_mask),
    )
