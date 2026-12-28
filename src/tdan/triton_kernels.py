"""SRAM-Fused Triton Kernels for Minimal Self-Calibrating `TDANCore` (`src/tdan/core.py`).

Eliminates intermediate `[B, H, K, F]` HBM/VRAM materialization and fuses elementwise dendritic
nonlinearities & 3-factor local updates into 4 register/SRAM kernels on Linux CUDA GPUs (e.g.,
Colab Pro T4, 16 GB VRAM), with clean PyTorch/cuBLAS fallback on Windows/CPU or `float64`:

  1. `triton_core_dendrite_fwd`:
     Fuses sparse gather `x[:, branch_idx]` + dot with `W` + astrocyte territory gather `psi_a` +
     tripartite pre-nonlinearity modulation `(g_mod, b_mod)` + hybrid Gidon 2020 dCaAP / Polsky
     2004 NMDA activation & analytical derivative `d_prime`. Never writes `[B, H, K, F]` to VRAM.
  2. `triton_core_branch_act`:
     Fuses astrocyte territory gather + `(g_mod, b_mod)` + hybrid dCaAP/NMDA for dense layers
     (`branch_fan_in == d_in`) right after cuBLAS GEMM `a_pre = x @ W.T`.
  3. `triton_core_apical_feedback`:
     Fuses `da * gain * fb` and sparse `atomic_add` scatter into `u_ap [B, D_in]` without
     materializing `[B, H, K, F]`.
  4. `triton_core_trace_update` & `triton_core_param_update`:
     Fuses masked batch reduction + in-place `e_w` trace decay/accumulation and 2-pass L1-cached
     Benna-Fusi metaplasticity + Turrigiano branch-norm homeostasis + Kolen-Pollack feedback update
     strictly with zero host-device synchronization (100% CUDA Graph compatible).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/.backward()/.item()).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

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
    def _tl_tanh(x):
        """Version-independent, overflow-free tanh(x) using only `tl.exp` (Triton 2.x & 3.x safe)."""
        ax = tl.abs(x)
        e = tl.exp(-2.0 * ax)
        t = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0.0, t, -t)

    @triton.jit
    def _core_dendrite_fwd_kernel(
        x_ptr,
        w_ptr,
        branch_idx_ptr,
        psi_a_ptr,
        terr_idx_ptr,
        b_branch_ptr,
        g_mod_ptr,
        b_mod_ptr,
        out_a_pre_ptr,
        out_psi_ptr,
        out_tanh_half_ptr,
        out_gain_ptr,
        out_d_act_ptr,
        out_d_prime_ptr,
        B,
        HK,
        stride_xb,
        stride_pb,
        K: tl.constexpr,
        K_MONO: tl.constexpr,
        F: tl.constexpr,
        WO_TRIPARTITE: tl.constexpr,
        ZERO_PSI: tl.constexpr,
        INV_THETA: tl.constexpr,
        BETA_NMDA: tl.constexpr,
        ALPHA_TAIL: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        hk = tl.program_id(1)

        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < B

        # 1. Sparse gather + dot product in registers (zero [B, H, K, F] VRAM writes!)
        acc = tl.zeros((BLOCK_B,), dtype=tl.float32)
        base_hk_f = hk * F
        for f_start in range(0, F, BLOCK_F):
            f_offs = f_start + tl.arange(0, BLOCK_F)
            f_mask = f_offs < F
            idx = tl.load(branch_idx_ptr + base_hk_f + f_offs, mask=f_mask, other=0)
            w_vec = tl.load(w_ptr + base_hk_f + f_offs, mask=f_mask, other=0.0).to(tl.float32)
            x_ptrs = x_ptr + b_offs[:, None] * stride_xb + idx[None, :]
            x_tile = tl.load(x_ptrs, mask=b_mask[:, None] & f_mask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(x_tile * w_vec[None, :], axis=1)

        b_br = tl.load(b_branch_ptr + hk).to(tl.float32)

        # 2. Pre-nonlinearity tripartite branch modulation (g_mod, b_mod)
        if WO_TRIPARTITE:
            psi_vec = tl.zeros((BLOCK_B,), dtype=tl.float32)
            tanh_half = tl.zeros((BLOCK_B,), dtype=tl.float32)
            gain = tl.full((BLOCK_B,), 1.0, dtype=tl.float32)
            z = acc + b_br
        else:
            if ZERO_PSI:
                psi_vec = tl.zeros((BLOCK_B,), dtype=tl.float32)
            else:
                terr_a = tl.load(terr_idx_ptr + hk)
                psi_vec = tl.load(psi_a_ptr + b_offs * stride_pb + terr_a, mask=b_mask, other=0.0).to(tl.float32)
            g_m = tl.load(g_mod_ptr + hk).to(tl.float32)
            b_m = tl.load(b_mod_ptr + hk).to(tl.float32)
            tanh_half = _tl_tanh(0.5 * g_m * psi_vec)
            gain = 1.0 + 2.0 * tanh_half
            z = gain * acc + b_br + b_m * psi_vec

        # 3. Hybrid Polsky 2004 NMDA (monotone) / Gidon 2020 resonant dCaAP (branchless tl.where)
        u = z * INV_THETA
        u2 = u * u
        th = _tl_tanh(u)
        s_inv = 1.0 / (1.0 + u2)
        nmda_fac = 1.0 - BETA_NMDA * s_inv
        d_nmda = th * nmda_fac
        dp_nmda = ((1.0 - th * th) * nmda_fac + (2.0 * BETA_NMDA) * u * th * (s_inv * s_inv)) * INV_THETA

        u4 = u2 * u2
        arg = tl.maximum(0.25 * (1.0 - u4), -60.0)
        env = tl.exp(arg)
        d_dcaap = u * env + ALPHA_TAIL * th
        dp_dcaap = ((1.0 - u4) * env + ALPHA_TAIL * (1.0 - th * th)) * INV_THETA

        is_mono = (hk % K) < K_MONO
        d_act = tl.where(is_mono, d_nmda, d_dcaap)
        d_prime = tl.where(is_mono, dp_nmda, dp_dcaap)

        out_offs = b_offs * HK + hk
        tl.store(out_a_pre_ptr + out_offs, acc, mask=b_mask)
        tl.store(out_psi_ptr + out_offs, psi_vec, mask=b_mask)
        tl.store(out_tanh_half_ptr + out_offs, tanh_half, mask=b_mask)
        tl.store(out_gain_ptr + out_offs, gain, mask=b_mask)
        tl.store(out_d_act_ptr + out_offs, d_act, mask=b_mask)
        tl.store(out_d_prime_ptr + out_offs, d_prime, mask=b_mask)

    @triton.jit
    def _core_branch_act_kernel(
        a_pre_ptr,
        psi_a_ptr,
        terr_idx_ptr,
        b_branch_ptr,
        g_mod_ptr,
        b_mod_ptr,
        out_psi_ptr,
        out_tanh_half_ptr,
        out_gain_ptr,
        out_d_act_ptr,
        out_d_prime_ptr,
        B,
        HK,
        stride_pb,
        K: tl.constexpr,
        K_MONO: tl.constexpr,
        WO_TRIPARTITE: tl.constexpr,
        ZERO_PSI: tl.constexpr,
        INV_THETA: tl.constexpr,
        BETA_NMDA: tl.constexpr,
        ALPHA_TAIL: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        hk = tl.program_id(1)

        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < B
        io_offs = b_offs * HK + hk

        acc = tl.load(a_pre_ptr + io_offs, mask=b_mask, other=0.0).to(tl.float32)
        b_br = tl.load(b_branch_ptr + hk).to(tl.float32)

        if WO_TRIPARTITE:
            psi_vec = tl.zeros((BLOCK_B,), dtype=tl.float32)
            tanh_half = tl.zeros((BLOCK_B,), dtype=tl.float32)
            gain = tl.full((BLOCK_B,), 1.0, dtype=tl.float32)
            z = acc + b_br
        else:
            if ZERO_PSI:
                psi_vec = tl.zeros((BLOCK_B,), dtype=tl.float32)
            else:
                terr_a = tl.load(terr_idx_ptr + hk)
                psi_vec = tl.load(psi_a_ptr + b_offs * stride_pb + terr_a, mask=b_mask, other=0.0).to(tl.float32)
            g_m = tl.load(g_mod_ptr + hk).to(tl.float32)
            b_m = tl.load(b_mod_ptr + hk).to(tl.float32)
            tanh_half = _tl_tanh(0.5 * g_m * psi_vec)
            gain = 1.0 + 2.0 * tanh_half
            z = gain * acc + b_br + b_m * psi_vec

        u = z * INV_THETA
        u2 = u * u
        th = _tl_tanh(u)
        s_inv = 1.0 / (1.0 + u2)
        nmda_fac = 1.0 - BETA_NMDA * s_inv
        d_nmda = th * nmda_fac
        dp_nmda = ((1.0 - th * th) * nmda_fac + (2.0 * BETA_NMDA) * u * th * (s_inv * s_inv)) * INV_THETA

        u4 = u2 * u2
        arg = tl.maximum(0.25 * (1.0 - u4), -60.0)
        env = tl.exp(arg)
        d_dcaap = u * env + ALPHA_TAIL * th
        dp_dcaap = ((1.0 - u4) * env + ALPHA_TAIL * (1.0 - th * th)) * INV_THETA

        is_mono = (hk % K) < K_MONO
        d_act = tl.where(is_mono, d_nmda, d_dcaap)
        d_prime = tl.where(is_mono, dp_nmda, dp_dcaap)

        tl.store(out_psi_ptr + io_offs, psi_vec, mask=b_mask)
        tl.store(out_tanh_half_ptr + io_offs, tanh_half, mask=b_mask)
        tl.store(out_gain_ptr + io_offs, gain, mask=b_mask)
        tl.store(out_d_act_ptr + io_offs, d_act, mask=b_mask)
        tl.store(out_d_prime_ptr + io_offs, d_prime, mask=b_mask)

    @triton.jit
    def _core_apical_feedback_kernel(
        da_ptr,
        gain_ptr,
        fb_ptr,
        branch_idx_ptr,
        u_ap_ptr,
        B,
        HK,
        D_IN,
        F: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        hk = tl.program_id(1)

        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < B

        da_val = tl.load(da_ptr + b_offs * HK + hk, mask=b_mask, other=0.0).to(tl.float32)
        gn_val = tl.load(gain_ptr + b_offs * HK + hk, mask=b_mask, other=0.0).to(tl.float32)
        da_s = da_val * gn_val

        base_hk_f = hk * F
        for f_start in range(0, F, BLOCK_F):
            f_offs = f_start + tl.arange(0, BLOCK_F)
            f_mask = f_offs < F
            idx = tl.load(branch_idx_ptr + base_hk_f + f_offs, mask=f_mask, other=0)
            fb_vec = tl.load(fb_ptr + base_hk_f + f_offs, mask=f_mask, other=0.0).to(tl.float32)
            contrib = da_s[:, None] * fb_vec[None, :]
            u_ptrs = u_ap_ptr + b_offs[:, None] * D_IN + idx[None, :]
            tl.atomic_add(u_ptrs, contrib, mask=b_mask[:, None] & f_mask[None, :])

    @triton.jit
    def _core_trace_update_kernel(
        x_ptr,
        da_ptr,
        gain_ptr,
        branch_idx_ptr,
        e_w_ptr,
        inv_valid_ptr,
        decay_eff_ptr,
        inv_valid_val,
        decay_eff_val,
        B,
        HK,
        stride_xb,
        F: tl.constexpr,
        USE_TENSOR_SCALARS: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        hk = tl.program_id(0)
        pid_f = tl.program_id(1)

        f_offs = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        f_mask = f_offs < F
        base_hk_f = hk * F
        idx = tl.load(branch_idx_ptr + base_hk_f + f_offs, mask=f_mask, other=0)

        acc = tl.zeros((BLOCK_F,), dtype=tl.float32)
        for b_start in range(0, B, BLOCK_B):
            b_offs = b_start + tl.arange(0, BLOCK_B)
            b_mask = b_offs < B
            da_v = tl.load(da_ptr + b_offs * HK + hk, mask=b_mask, other=0.0).to(tl.float32)
            gn_v = tl.load(gain_ptr + b_offs * HK + hk, mask=b_mask, other=0.0).to(tl.float32)
            da_g = da_v * gn_v
            x_tile = tl.load(
                x_ptr + b_offs[:, None] * stride_xb + idx[None, :],
                mask=b_mask[:, None] & f_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(da_g[:, None] * x_tile, axis=0)

        if USE_TENSOR_SCALARS:
            inv_v = tl.load(inv_valid_ptr).to(tl.float32)
            dec_e = tl.load(decay_eff_ptr).to(tl.float32)
        else:
            inv_v = inv_valid_val
            dec_e = decay_eff_val

        e_old = tl.load(e_w_ptr + base_hk_f + f_offs, mask=f_mask, other=0.0).to(tl.float32)
        e_new = dec_e * e_old + inv_v * acc
        tl.store(e_w_ptr + base_hk_f + f_offs, e_new, mask=f_mask)

    @triton.jit
    def _core_param_update_kernel(
        w_ptr,
        fb_ptr,
        e_w_ptr,
        ca_bar_ptr,
        has_valid_ptr,
        has_valid_val,
        lr_w,
        rho_target,
        struct_protect,
        gamma_meta,
        eta_homeo,
        lambda_kp,
        F: tl.constexpr,
        USE_TENSOR_SCALAR: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        """2-pass L1-cached update of `W[hk, :]` and Kolen-Pollack `fb[hk, :]` in 1 kernel launch."""
        hk = tl.program_id(0)
        base = hk * F

        if USE_TENSOR_SCALAR:
            hv = tl.load(has_valid_ptr).to(tl.float32)
        else:
            hv = has_valid_val

        ca_b = tl.load(ca_bar_ptr + hk).to(tl.float32)
        scale_lr = hv * lr_w * (1.0 - struct_protect * ca_b)

        # Pass 1: exact branch L2 norm squared ||W[hk, :]||^2 (vectorized accumulation)
        norm_acc = tl.zeros((BLOCK_F,), dtype=tl.float32)
        for f_start in range(0, F, BLOCK_F):
            f_offs = f_start + tl.arange(0, BLOCK_F)
            f_mask = f_offs < F
            wv = tl.load(w_ptr + base + f_offs, mask=f_mask, other=0.0).to(tl.float32)
            norm_acc += wv * wv
        norm_sq = tl.sum(norm_acc, axis=0)

        homeo_coeff = eta_homeo * (norm_sq - rho_target)

        # Pass 2: update W and fb in-place
        for f_start in range(0, F, BLOCK_F):
            f_offs = f_start + tl.arange(0, BLOCK_F)
            f_mask = f_offs < F
            wv = tl.load(w_ptr + base + f_offs, mask=f_mask, other=0.0).to(tl.float32)
            ev = tl.load(e_w_ptr + base + f_offs, mask=f_mask, other=0.0).to(tl.float32)
            fv = tl.load(fb_ptr + base + f_offs, mask=f_mask, other=0.0).to(tl.float32)

            meta_w = 1.0 / (1.0 + gamma_meta * (wv * wv))
            w_cand = wv + scale_lr * (ev * meta_w - homeo_coeff * wv)
            f_cand = fv + scale_lr * (ev - lambda_kp * fv)
            w_new = tl.where(hv == 0.0, wv, w_cand)
            f_new = tl.where(hv == 0.0, fv, f_cand)

            tl.store(w_ptr + base + f_offs, w_new, mask=f_mask)
            tl.store(fb_ptr + base + f_offs, f_new, mask=f_mask)


def triton_core_dendrite_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    branch_idx: torch.Tensor,
    psi_a: Optional[torch.Tensor],
    territory_idx: torch.Tensor,
    b_branch: torch.Tensor,
    g_mod: torch.Tensor,
    b_mod: torch.Tensor,
    *,
    k_mono: int,
    wo_tripartite: bool,
    theta_dcaap: float = 1.60,
    beta_nmda: float = 0.50,
    alpha_tail: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch SRAM-fused sparse dendritic forward pass returning `(a_pre, psi, tanh_half, gain, d_act, d_prime)`."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton_core_dendrite_fwd requires Triton on Linux CUDA GPU.")
    x_c = x.contiguous()
    w_c = w.contiguous()
    idx_c = branch_idx.contiguous()
    terr_c = territory_idx.contiguous()
    bb_c = b_branch.contiguous()
    gm_c = g_mod.contiguous()
    bm_c = b_mod.contiguous()

    bsz = int(x_c.shape[0])
    h_dim, k_dim, fan_in = int(w_c.shape[0]), int(w_c.shape[1]), int(w_c.shape[2])
    hk = h_dim * k_dim

    zero_psi = psi_a is None
    psi_c = x_c if zero_psi else psi_a.contiguous()
    stride_pb = 0 if zero_psi else int(psi_c.stride(0))

    shape_bhk = (bsz, h_dim, k_dim)
    out_a_pre = torch.empty(shape_bhk, device=x_c.device, dtype=x_c.dtype)
    out_psi = torch.empty(shape_bhk, device=x_c.device, dtype=x_c.dtype)
    out_tanh_half = torch.empty(shape_bhk, device=x_c.device, dtype=x_c.dtype)
    out_gain = torch.empty(shape_bhk, device=x_c.device, dtype=x_c.dtype)
    out_d_act = torch.empty(shape_bhk, device=x_c.device, dtype=x_c.dtype)
    out_d_prime = torch.empty(shape_bhk, device=x_c.device, dtype=x_c.dtype)

    block_b = 16
    block_f = 32 if fan_in <= 32 else 64
    grid = (triton.cdiv(bsz, block_b), hk)

    _core_dendrite_fwd_kernel[grid](
        x_c,
        w_c,
        idx_c,
        psi_c,
        terr_c,
        bb_c,
        gm_c,
        bm_c,
        out_a_pre,
        out_psi,
        out_tanh_half,
        out_gain,
        out_d_act,
        out_d_prime,
        bsz,
        hk,
        int(x_c.stride(0)),
        stride_pb,
        K=k_dim,
        K_MONO=int(k_mono),
        F=fan_in,
        WO_TRIPARTITE=1 if wo_tripartite else 0,
        ZERO_PSI=1 if zero_psi else 0,
        INV_THETA=1.0 / float(theta_dcaap),
        BETA_NMDA=float(beta_nmda),
        ALPHA_TAIL=float(alpha_tail),
        BLOCK_B=block_b,
        BLOCK_F=block_f,
    )
    return out_a_pre, out_psi, out_tanh_half, out_gain, out_d_act, out_d_prime


def triton_core_branch_act(
    a_pre: torch.Tensor,
    psi_a: Optional[torch.Tensor],
    territory_idx: torch.Tensor,
    b_branch: torch.Tensor,
    g_mod: torch.Tensor,
    b_mod: torch.Tensor,
    *,
    k_mono: int,
    wo_tripartite: bool,
    theta_dcaap: float = 1.60,
    beta_nmda: float = 0.50,
    alpha_tail: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused tripartite modulation + hybrid NMDA/dCaAP on dense GEMM output `a_pre [B, H, K]`."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton_core_branch_act requires Triton on Linux CUDA GPU.")
    ap_c = a_pre.contiguous()
    terr_c = territory_idx.contiguous()
    bb_c = b_branch.contiguous()
    gm_c = g_mod.contiguous()
    bm_c = b_mod.contiguous()

    bsz, h_dim, k_dim = int(ap_c.shape[0]), int(ap_c.shape[1]), int(ap_c.shape[2])
    hk = h_dim * k_dim

    zero_psi = psi_a is None
    psi_c = ap_c if zero_psi else psi_a.contiguous()
    stride_pb = 0 if zero_psi else int(psi_c.stride(0))

    shape_bhk = (bsz, h_dim, k_dim)
    out_psi = torch.empty(shape_bhk, device=ap_c.device, dtype=ap_c.dtype)
    out_tanh_half = torch.empty(shape_bhk, device=ap_c.device, dtype=ap_c.dtype)
    out_gain = torch.empty(shape_bhk, device=ap_c.device, dtype=ap_c.dtype)
    out_d_act = torch.empty(shape_bhk, device=ap_c.device, dtype=ap_c.dtype)
    out_d_prime = torch.empty(shape_bhk, device=ap_c.device, dtype=ap_c.dtype)

    block_b = 16
    grid = (triton.cdiv(bsz, block_b), hk)
    _core_branch_act_kernel[grid](
        ap_c,
        psi_c,
        terr_c,
        bb_c,
        gm_c,
        bm_c,
        out_psi,
        out_tanh_half,
        out_gain,
        out_d_act,
        out_d_prime,
        bsz,
        hk,
        stride_pb,
        K=k_dim,
        K_MONO=int(k_mono),
        WO_TRIPARTITE=1 if wo_tripartite else 0,
        ZERO_PSI=1 if zero_psi else 0,
        INV_THETA=1.0 / float(theta_dcaap),
        BETA_NMDA=float(beta_nmda),
        ALPHA_TAIL=float(alpha_tail),
        BLOCK_B=block_b,
    )
    return out_psi, out_tanh_half, out_gain, out_d_act, out_d_prime


def triton_core_apical_feedback(
    da: torch.Tensor,
    gain: torch.Tensor,
    fb: torch.Tensor,
    branch_idx: torch.Tensor,
    d_in: int,
) -> torch.Tensor:
    """Fused sparse Kolen-Pollack apical feedback scatter `u_ap [B, D_in]` without `[B, H, K, F]`."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton_core_apical_feedback requires Triton on Linux CUDA GPU.")
    da_c = da.contiguous()
    gn_c = gain.contiguous()
    fb_c = fb.contiguous()
    idx_c = branch_idx.contiguous()

    bsz, h_dim, k_dim = int(da_c.shape[0]), int(da_c.shape[1]), int(da_c.shape[2])
    fan_in = int(fb_c.shape[2])
    hk = h_dim * k_dim

    u_ap = torch.zeros((bsz, int(d_in)), device=da_c.device, dtype=da_c.dtype)
    block_b = 16
    block_f = 32 if fan_in <= 32 else 64
    grid = (triton.cdiv(bsz, block_b), hk)

    _core_apical_feedback_kernel[grid](
        da_c,
        gn_c,
        fb_c,
        idx_c,
        u_ap,
        bsz,
        hk,
        int(d_in),
        F=fan_in,
        BLOCK_B=block_b,
        BLOCK_F=block_f,
    )
    return u_ap


def triton_core_trace_update(
    x: torch.Tensor,
    da: torch.Tensor,
    gain: torch.Tensor,
    branch_idx: torch.Tensor,
    e_w: torch.Tensor,
    inv_valid: ScalarOrTensor,
    decay_eff: ScalarOrTensor,
) -> None:
    """Fused sparse eligibility trace reduction + in-place update on `e_w [H, K, F]` (zero host-sync)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton_core_trace_update requires Triton on Linux CUDA GPU.")
    x_c = x.contiguous()
    da_c = da.contiguous()
    gn_c = gain.contiguous()
    idx_c = branch_idx.contiguous()
    if not e_w.is_contiguous():
        raise ValueError("e_w must be contiguous for in-place Triton trace update.")

    bsz = int(x_c.shape[0])
    h_dim, k_dim, fan_in = int(e_w.shape[0]), int(e_w.shape[1]), int(e_w.shape[2])
    hk = h_dim * k_dim

    use_tensor_scalars = isinstance(inv_valid, torch.Tensor) or isinstance(decay_eff, torch.Tensor)
    if use_tensor_scalars:
        inv_ptr = (
            inv_valid.to(dtype=torch.float32).contiguous()
            if isinstance(inv_valid, torch.Tensor)
            else torch.full((), float(inv_valid), device=x_c.device, dtype=torch.float32)
        )
        dec_ptr = (
            decay_eff.to(dtype=torch.float32).contiguous()
            if isinstance(decay_eff, torch.Tensor)
            else torch.full((), float(decay_eff), device=x_c.device, dtype=torch.float32)
        )
        inv_val = 0.0
        dec_val = 0.0
    else:
        inv_ptr = e_w
        dec_ptr = e_w
        inv_val = float(inv_valid)
        dec_val = float(decay_eff)

    block_b = 32
    block_f = 32 if fan_in <= 32 else 64
    grid = (hk, triton.cdiv(fan_in, block_f))

    _core_trace_update_kernel[grid](
        x_c,
        da_c,
        gn_c,
        idx_c,
        e_w,
        inv_ptr,
        dec_ptr,
        inv_val,
        dec_val,
        bsz,
        hk,
        int(x_c.stride(0)),
        F=fan_in,
        USE_TENSOR_SCALARS=1 if use_tensor_scalars else 0,
        BLOCK_B=block_b,
        BLOCK_F=block_f,
    )


def triton_core_param_update(
    w: torch.Tensor,
    fb: torch.Tensor,
    e_w: torch.Tensor,
    ca_bar: torch.Tensor,
    has_valid: ScalarOrTensor,
    *,
    lr_w: float,
    rho_target: float,
    struct_protect: float = 0.70,
    gamma_meta: float = 1.00,
    eta_homeo: float = 0.005,
    lambda_kp: float = 0.04,
) -> None:
    """Fused 2-pass L1-cached in-place update for `W [H, K, F]` and Kolen-Pollack `fb [H, K, F]`."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton_core_param_update requires Triton on Linux CUDA GPU.")
    if not (w.is_contiguous() and fb.is_contiguous() and e_w.is_contiguous()):
        raise ValueError("w, fb, and e_w must be contiguous for in-place Triton parameter update.")
    ca_c = ca_bar.contiguous()

    h_dim, k_dim, fan_in = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    hk = h_dim * k_dim

    use_tensor = isinstance(has_valid, torch.Tensor)
    hv_ptr = has_valid.to(dtype=torch.float32).contiguous() if use_tensor else w
    hv_val = 0.0 if use_tensor else float(has_valid)

    block_f = 32 if fan_in <= 32 else 64
    grid = (hk,)

    _core_param_update_kernel[grid](
        w,
        fb,
        e_w,
        ca_c,
        hv_ptr,
        hv_val,
        float(lr_w),
        float(rho_target),
        float(struct_protect),
        float(gamma_meta),
        float(eta_homeo),
        float(lambda_kp),
        F=fan_in,
        USE_TENSOR_SCALAR=1 if use_tensor else 0,
        BLOCK_F=block_f,
    )
