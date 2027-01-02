"""SRAM-Fused Triton Kernels & Static-Buffer CUDA Graph Sequence Runner (`src/tdan/triton_kernels.py`).

Provides zero-host-sync, CUDA-Graph-compatible hardware acceleration with ZERO mathematical delta:
  1. `triton_core_astrocyte_step`: 1-launch SRAM-fused convex tetrameric Hill-4 + 1D radial chain
     Cx43 + exact removable-singularity exponential-Euler `(ca, ref)` + causal forward-mode e-prop
     sensitivities `(ec_dp, er_dp)` for both `eval()` and `train()`.
  2. `triton_core_dendrite_soma_step`: 1-launch SRAM-fused branch dual-receptor modulation +
     unit-slope hybrid NMDA/dCaAP (`tanh(u)` + `u/(1+u^4)`) + branch reduction + soma recurrent
     modulation + membrane integration + smooth Carandini-Heeger shunting + masked rollback.
  3. `TripartiteGraphSequenceRunner`: static-buffer chunked `torch.cuda.CUDAGraph` replay engine
     for `TripartiteRecurrentNet.learn_sequence()` and `forward_sequence()` (zero mutation during
     capture via `valid_mask_f = 0`, pointer-keyed cache preventing stale-pointer bugs).

Strictly adheres to the TDAN AST ML Blacklist AND AST Zero-Magic-Number Guardrail.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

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


if TRITON_AVAILABLE:

    @triton.jit
    def _core_dendrite_soma_step_kernel(
        a_syn_ptr,
        rec_raw_ptr,
        b_branch_ptr,
        b_soma_ptr,
        theta_alpha_ptr,
        mm_ptr,
        ca_ptr,
        ref_ptr,
        g_c_ptr,
        g_r_ptr,
        b_c_ptr,
        b_r_ptr,
        g_rec_c_ptr,
        g_rec_r_ptr,
        t_idx_ptr,
        st_idx_ptr,
        v_soma_ptr,
        h_prev_ptr,
        e_alpha_ptr,
        mask_ptr,
        v_cand_out_ptr,
        s_norm_out_ptr,
        d_prime_out_ptr,
        log_g_out_ptr,
        gain_out_ptr,
        c_br_out_ptr,
        r_br_out_ptr,
        c_sm_out_ptr,
        r_sm_out_ptr,
        log_rec_out_ptr,
        g_rec_out_ptr,
        inv_sqrt_f,
        inv_sqrt_h,
        inv_sqrt_k,
        inv_h_float,
        H,
        A,
        K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_ASTRO: tl.constexpr,
        POINT_NEURON: tl.constexpr,
        HAS_MASK: tl.constexpr,
        SAVE_CACHE: tl.constexpr,
    ):
        """1-launch SRAM-fused branch modulation + hybrid NMDA/dCaAP + soma integration + Carandini-Heeger shunting."""
        b = tl.program_id(0)
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        bh_offs = b * H + h_offs

        d_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(K):
            hk_offs = h_offs * K + k
            bhk_offs = bh_offs * K + k
            a_s = tl.load(a_syn_ptr + bhk_offs, mask=h_mask, other=0.0).to(tl.float32)
            b_br = tl.load(b_branch_ptr + hk_offs, mask=h_mask, other=0.0).to(tl.float32) * inv_sqrt_f

            if USE_ASTRO:
                ti = tl.load(t_idx_ptr + hk_offs, mask=h_mask, other=0)
                cb = tl.load(ca_ptr + b * A + ti, mask=h_mask, other=0.0).to(tl.float32)
                rb = tl.load(ref_ptr + b * A + ti, mask=h_mask, other=0.0).to(tl.float32)
                gc = tl.load(g_c_ptr + hk_offs, mask=h_mask, other=0.0).to(tl.float32)
                gr = tl.load(g_r_ptr + hk_offs, mask=h_mask, other=0.0).to(tl.float32)
                bc = tl.load(b_c_ptr + hk_offs, mask=h_mask, other=0.0).to(tl.float32)
                br = tl.load(b_r_ptr + hk_offs, mask=h_mask, other=0.0).to(tl.float32)
                lg = tl_libdevice.tanh(gc * cb + gr * rb)
                gn = tl.exp(lg)
                u = gn * a_s + b_br + bc * cb + br * rb
                if SAVE_CACHE:
                    tl.store(c_br_out_ptr + bhk_offs, cb, mask=h_mask)
                    tl.store(r_br_out_ptr + bhk_offs, rb, mask=h_mask)
                    tl.store(log_g_out_ptr + bhk_offs, lg, mask=h_mask)
                    tl.store(gain_out_ptr + bhk_offs, gn, mask=h_mask)
            else:
                u = a_s + b_br

            th_u = tl_libdevice.tanh(u)
            if POINT_NEURON:
                d_act = th_u
                dp = 1.0 - th_u * th_u
            else:
                u2 = u * u
                u4 = u2 * u2
                inv_d = 1.0 / (1.0 + u4)
                d_res = u * inv_d
                dp_res = (1.0 - 3.0 * u4) * (inv_d * inv_d)
                mm_k = tl.load(mm_ptr + k).to(tl.float32)
                d_act = mm_k * th_u + (1.0 - mm_k) * d_res
                dp = mm_k * (1.0 - th_u * th_u) + (1.0 - mm_k) * dp_res

            if SAVE_CACHE:
                tl.store(d_prime_out_ptr + bhk_offs, dp, mask=h_mask)
            d_sum = d_sum + d_act

        rec_r = tl.load(rec_raw_ptr + bh_offs, mask=h_mask, other=0.0).to(tl.float32)
        bsm = tl.load(b_soma_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32) * inv_sqrt_h
        if USE_ASTRO:
            sti = tl.load(st_idx_ptr + h_offs, mask=h_mask, other=0)
            cs = tl.load(ca_ptr + b * A + sti, mask=h_mask, other=0.0).to(tl.float32)
            rs = tl.load(ref_ptr + b * A + sti, mask=h_mask, other=0.0).to(tl.float32)
            grc = tl.load(g_rec_c_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            grr = tl.load(g_rec_r_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            lrec = tl_libdevice.tanh(grc * cs + grr * rs)
            grec = tl.exp(lrec)
            if SAVE_CACHE:
                tl.store(c_sm_out_ptr + bh_offs, cs, mask=h_mask)
                tl.store(r_sm_out_ptr + bh_offs, rs, mask=h_mask)
                tl.store(log_rec_out_ptr + bh_offs, lrec, mask=h_mask)
                tl.store(g_rec_out_ptr + bh_offs, grec, mask=h_mask)
        else:
            grec = tl.zeros((BLOCK_H,), dtype=tl.float32) + 1.0

        u_soma = d_sum * inv_sqrt_k + grec * rec_r + bsm
        al = tl.sigmoid(tl.load(theta_alpha_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32))
        v_p = tl.load(v_soma_ptr + bh_offs, mask=h_mask, other=0.0).to(tl.float32)
        h_p = tl.load(h_prev_ptr + bh_offs, mask=h_mask, other=0.0).to(tl.float32)
        ea_p = tl.load(e_alpha_ptr + bh_offs, mask=h_mask, other=0.0).to(tl.float32)

        v_cand = al * v_p + (1.0 - al) * u_soma
        ea_cand = al * ea_p + (v_p - u_soma)

        v2_sum = tl.sum(tl.where(h_mask, v_cand * v_cand, 0.0), axis=0)
        s_norm = tl.sqrt(1.0 + v2_sum * inv_h_float)
        h_cand = v_cand / s_norm

        if HAS_MASK:
            m_b = tl.load(mask_ptr + b).to(tl.float32)
            v_n = m_b * v_cand + (1.0 - m_b) * v_p
            h_n = m_b * h_cand + (1.0 - m_b) * h_p
            ea_n = m_b * ea_cand + (1.0 - m_b) * ea_p
        else:
            v_n = v_cand
            h_n = h_cand
            ea_n = ea_cand

        tl.store(v_soma_ptr + bh_offs, v_n, mask=h_mask)
        tl.store(h_prev_ptr + bh_offs, h_n, mask=h_mask)
        tl.store(e_alpha_ptr + bh_offs, ea_n, mask=h_mask)

        if SAVE_CACHE:
            tl.store(v_cand_out_ptr + bh_offs, v_cand, mask=h_mask)
            tl.store(s_norm_out_ptr + b, s_norm)


def triton_core_dendrite_soma_step(
    a_syn: torch.Tensor,
    rec_raw: torch.Tensor,
    b_branch: torch.Tensor,
    b_soma: torch.Tensor,
    theta_alpha: torch.Tensor,
    monotone_mask: torch.Tensor,
    ca: torch.Tensor,
    ref: torch.Tensor,
    g_c: torch.Tensor,
    g_r: torch.Tensor,
    b_c: torch.Tensor,
    b_r: torch.Tensor,
    g_rec_c: torch.Tensor,
    g_rec_r: torch.Tensor,
    territory_idx: torch.Tensor,
    soma_territory_idx: torch.Tensor,
    v_soma: torch.Tensor,
    h_prev: torch.Tensor,
    e_alpha: torch.Tensor,
    *,
    inv_sqrt_f: float,
    inv_sqrt_h: float,
    inv_sqrt_k: float,
    use_astro: bool,
    point_neuron_control: bool,
    save_cache: bool,
    valid_mask_f: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """In-place 1-launch SRAM-fused Triton dendrite+soma+shunting step returning training cache tensors."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    a_syn_c = a_syn.contiguous()
    rec_c = rec_raw.contiguous()
    bsz, n_hid, n_br = int(a_syn_c.shape[0]), int(a_syn_c.shape[1]), int(a_syn_c.shape[2])
    if n_hid > 1024 or n_br > 8:
        raise ValueError(f"triton_core_dendrite_soma_step supports H<=1024, K<=8; got H={n_hid}, K={n_br}")
    if not (v_soma.is_contiguous() and h_prev.is_contiguous() and e_alpha.is_contiguous()):
        raise ValueError("v_soma, h_prev, and e_alpha must be contiguous for in-place Triton update")

    block_h = max(32, 1 << (n_hid - 1).bit_length())
    has_mask = valid_mask_f is not None
    mask_c = (
        valid_mask_f.to(device=a_syn_c.device, dtype=torch.float32).contiguous()
        if valid_mask_f is not None
        else rec_c
    )
    n_astro = int(ca.shape[1]) if use_astro else 1

    if save_cache:
        v_cand_out = torch.empty((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
        s_norm_out = torch.empty((bsz, 1), device=a_syn_c.device, dtype=torch.float32)
        d_prime_out = torch.empty((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
        if use_astro:
            log_g_out = torch.empty((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            gain_out = torch.empty((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            c_br_out = torch.empty((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            r_br_out = torch.empty((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            c_sm_out = torch.empty((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
            r_sm_out = torch.empty((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
            log_rec_out = torch.empty((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
            g_rec_out = torch.empty((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
        else:
            log_g_out = torch.zeros((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            gain_out = torch.ones((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            c_br_out = torch.zeros((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            r_br_out = torch.zeros((bsz, n_hid, n_br), device=a_syn_c.device, dtype=torch.float32)
            c_sm_out = torch.zeros((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
            r_sm_out = torch.zeros((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
            log_rec_out = torch.zeros((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
            g_rec_out = torch.ones((bsz, n_hid), device=a_syn_c.device, dtype=torch.float32)
    else:
        v_cand_out = rec_c
        s_norm_out = rec_c
        d_prime_out = a_syn_c
        log_g_out = a_syn_c
        gain_out = a_syn_c
        c_br_out = a_syn_c
        r_br_out = a_syn_c
        c_sm_out = rec_c
        r_sm_out = rec_c
        log_rec_out = rec_c
        g_rec_out = rec_c

    _core_dendrite_soma_step_kernel[(bsz,)](
        a_syn_c,
        rec_c,
        b_branch.contiguous(),
        b_soma.contiguous(),
        theta_alpha.contiguous(),
        monotone_mask.reshape(-1).contiguous(),
        ca.contiguous(),
        ref.contiguous(),
        g_c.contiguous(),
        g_r.contiguous(),
        b_c.contiguous(),
        b_r.contiguous(),
        g_rec_c.contiguous(),
        g_rec_r.contiguous(),
        territory_idx.contiguous(),
        soma_territory_idx.contiguous(),
        v_soma,
        h_prev,
        e_alpha,
        mask_c,
        v_cand_out,
        s_norm_out,
        d_prime_out,
        log_g_out,
        gain_out,
        c_br_out,
        r_br_out,
        c_sm_out,
        r_sm_out,
        log_rec_out,
        g_rec_out,
        float(inv_sqrt_f),
        float(inv_sqrt_h),
        float(inv_sqrt_k),
        1.0 / float(n_hid),
        n_hid,
        n_astro,
        K=n_br,
        BLOCK_H=block_h,
        USE_ASTRO=bool(use_astro),
        POINT_NEURON=bool(point_neuron_control),
        HAS_MASK=bool(has_mask),
        SAVE_CACHE=bool(save_cache),
    )

    if not save_cache:
        return {}
    return {
        "c_br": c_br_out,
        "r_br": r_br_out,
        "log_g": log_g_out,
        "gain": gain_out,
        "d_prime": d_prime_out,
        "c_sm": c_sm_out,
        "r_sm": r_sm_out,
        "log_rec": log_rec_out,
        "g_rec": g_rec_out,
        "v_next": v_cand_out,
        "s_norm": s_norm_out,
    }


class TripartiteGraphSequenceRunner:
    """Static-buffer chunked `torch.cuda.CUDAGraph` replay engine for `TripartiteRecurrentNet`.

    Eliminates per-timestep Python/CUDA dispatch overhead across long sequences (`T=3610` CHB-MIT,
    `T=1000` Sleep-EDF, `T=50` SHD, `T=28` pMNIST, `T=32` sCIFAR-10) while guaranteeing:
      - ZERO weight or state mutation during warm-up and capture (`m_buf = 0` exact masking),
      - ZERO stale-pointer bugs (cache key includes live `.data_ptr()` of every layer's `v_soma`),
      - Exact `atol <= 1e-5` (fp32) parity against eager step-by-step execution.
    """

    def __init__(self) -> None:
        self._cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._streams: Dict[torch.device, torch.cuda.Stream] = {}

    def clear(self) -> None:
        self._cache.clear()
        self._streams.clear()

    def _get_stream(self, dev: torch.device) -> torch.cuda.Stream:
        if dev not in self._streams:
            self._streams[dev] = torch.cuda.Stream(device=dev)
        return self._streams[dev]

    @staticmethod
    def _state_ptrs(net: Any) -> Tuple[int, ...]:
        ptrs = [int(net.W_out.data_ptr())]
        for lyr in net.layers:
            ptrs.extend(
                (
                    int(lyr.v_soma.data_ptr()),
                    int(lyr.h_prev.data_ptr()),
                    int(lyr.e_alpha.data_ptr()),
                    int(lyr.x_filt_c.data_ptr()),
                    int(lyr.h_filt_c.data_ptr()),
                    int(lyr.a_bar.data_ptr()),
                    int(lyr.m_bar.data_ptr()),
                )
            )
            if lyr.astrocyte is not None:
                ptrs.extend(
                    (
                        int(lyr.astrocyte.ca.data_ptr()),
                        int(lyr.astrocyte.ref.data_ptr()),
                        int(lyr.astrocyte.ec_dp.data_ptr()),
                        int(lyr.astrocyte.er_dp.data_ptr()),
                    )
                )
        return tuple(ptrs)

    @torch.no_grad()
    def learn_sequence(
        self,
        net: Any,
        x_seq: torch.Tensor,
        y_oh_seq: torch.Tensor,
        valid_mask_seq: Optional[torch.Tensor] = None,
        sample_weight_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 16,
    ) -> None:
        bsz, t_len, d_in = int(x_seq.shape[0]), int(x_seq.shape[1]), int(x_seq.shape[2])
        dev, dtp = x_seq.device, x_seq.dtype
        c_len = min(int(chunk_size), t_len)
        if net.layers[0].v_soma.shape[0] != bsz or net.layers[0].v_soma.device != dev or net.layers[0].v_soma.dtype != dtp:
            net.reset_state(bsz, dev, dtp)

        key = ("learn", bool(net.training), bsz, c_len, d_in, int(net.d_out), dev, dtp)
        cur_ptrs = self._state_ptrs(net)
        entry = self._cache.get(key)
        if entry is None or entry["state_ptrs"] != cur_ptrs:
            if key in self._cache:
                del self._cache[key]
            x_buf = torch.zeros((c_len, bsz, d_in), device=dev, dtype=dtp)
            y_buf = torch.zeros((c_len, bsz, int(net.d_out)), device=dev, dtype=dtp)
            m_buf = torch.zeros((c_len, bsz), device=dev, dtype=dtp)
            sw_buf = torch.ones((c_len, bsz), device=dev, dtype=dtp)
            cap_stream = self._get_stream(dev)
            cap_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    for k in range(c_len):
                        net.learn_step(x_buf[k], y_buf[k], valid_mask_f=m_buf[k], sample_weight=sw_buf[k])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                for k in range(c_len):
                    net.learn_step(x_buf[k], y_buf[k], valid_mask_f=m_buf[k], sample_weight=sw_buf[k])
            torch.cuda.current_stream(dev).wait_stream(cap_stream)
            entry = {
                "state_ptrs": cur_ptrs,
                "graph": graph,
                "x_buf": x_buf,
                "y_buf": y_buf,
                "m_buf": m_buf,
                "sw_buf": sw_buf,
            }
            self._cache[key] = entry

        graph = entry["graph"]
        x_buf = entry["x_buf"]
        y_buf = entry["y_buf"]
        m_buf = entry["m_buf"]
        sw_buf = entry["sw_buf"]

        y_is_2d = y_oh_seq.ndim == 2
        if y_is_2d:
            y_buf.copy_(y_oh_seq.unsqueeze(0).expand(c_len, bsz, int(net.d_out)))

        for t0 in range(0, t_len, c_len):
            t1 = min(t_len, t0 + c_len)
            n_step = t1 - t0
            x_buf[:n_step].copy_(x_seq[:, t0:t1, :].transpose(0, 1))
            if not y_is_2d:
                y_buf[:n_step].copy_(y_oh_seq[:, t0:t1, :].transpose(0, 1))
            if valid_mask_seq is not None:
                m_buf[:n_step].copy_(valid_mask_seq[:, t0:t1].transpose(0, 1))
            else:
                m_buf[:n_step].fill_(1.0)
            if n_step < c_len:
                m_buf[n_step:].zero_()
            if sample_weight_seq is not None:
                sw_buf[:n_step].copy_(sample_weight_seq[:, t0:t1].transpose(0, 1))
            else:
                sw_buf[:n_step].fill_(1.0)
            graph.replay()

    @torch.no_grad()
    def forward_sequence(
        self,
        net: Any,
        x_seq: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 16,
    ) -> torch.Tensor:
        bsz, t_len, d_in = int(x_seq.shape[0]), int(x_seq.shape[1]), int(x_seq.shape[2])
        dev, dtp = x_seq.device, x_seq.dtype
        c_len = min(int(chunk_size), t_len)
        if net.layers[0].v_soma.shape[0] != bsz or net.layers[0].v_soma.device != dev or net.layers[0].v_soma.dtype != dtp:
            net.reset_state(bsz, dev, dtp)

        key = (
            "fwd",
            bool(net.training),
            bool(freeze_astro),
            bsz,
            c_len,
            d_in,
            int(net.d_out),
            dev,
            dtp,
        )
        cur_ptrs = self._state_ptrs(net)
        entry = self._cache.get(key)
        if entry is None or entry["state_ptrs"] != cur_ptrs:
            if key in self._cache:
                del self._cache[key]
            x_buf = torch.zeros((c_len, bsz, d_in), device=dev, dtype=dtp)
            m_buf = torch.zeros((c_len, bsz), device=dev, dtype=dtp)
            out_buf = torch.zeros((c_len, bsz, int(net.d_out)), device=dev, dtype=dtp)
            cap_stream = self._get_stream(dev)
            cap_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    for k in range(c_len):
                        p_k, _ = net.forward_step(
                            x_buf[k], freeze_astro=freeze_astro, valid_mask_f=m_buf[k], save_cache=False
                        )
                        out_buf[k].copy_(p_k)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                for k in range(c_len):
                    p_k, _ = net.forward_step(
                        x_buf[k], freeze_astro=freeze_astro, valid_mask_f=m_buf[k], save_cache=False
                    )
                    out_buf[k].copy_(p_k)
            torch.cuda.current_stream(dev).wait_stream(cap_stream)
            entry = {"state_ptrs": cur_ptrs, "graph": graph, "x_buf": x_buf, "m_buf": m_buf, "out_buf": out_buf}
            self._cache[key] = entry

        graph = entry["graph"]
        x_buf = entry["x_buf"]
        m_buf = entry["m_buf"]
        out_buf = entry["out_buf"]

        probs_out = torch.empty((bsz, t_len, int(net.d_out)), device=dev, dtype=dtp)
        for t0 in range(0, t_len, c_len):
            t1 = min(t_len, t0 + c_len)
            n_step = t1 - t0
            x_buf[:n_step].copy_(x_seq[:, t0:t1, :].transpose(0, 1))
            if valid_mask_seq is not None:
                m_buf[:n_step].copy_(valid_mask_seq[:, t0:t1].transpose(0, 1))
            else:
                m_buf[:n_step].fill_(1.0)
            if n_step < c_len:
                m_buf[n_step:].zero_()
            graph.replay()
            probs_out[:, t0:t1, :].copy_(out_buf[:n_step].transpose(0, 1))
        return probs_out
