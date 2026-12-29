"""Wave 2 Diagnostic Probes (P1-SHD, P3-CHBMIT, P4-DualTimescale) on Colab Pro Tesla T4.

Isolated diagnostic probe suite answering the 3 decisive questions before committing to Direction 1:
  - P1-SHD: Does `TDANCore` (feedforward dendrite + slow astrocyte) stay weak on SHD even with a
            full BPTT+AdamW Oracle? (Separates architectural bottleneck vs local learning bottleneck.)
  - P3-CHBMIT: Does adding purely local Online-Prior Dopamine RPE to unchanged `TDANCore` lift
               `CHB-MIT` AUPRC / Event F1 / FAR/h toward `SmallGRU` while preserving `136x` VRAM?
  - P4-2x2 (SHD & CHB-MIT): Does combining Fast Leaky Recurrent Soma (`W_rec`) + Hybrid NMDA/dCaAP
                            Dendrites + Slow Excitable Astrocyte (100% local O(1)-VRAM) create
                            genuine dual-timescale synergy beating BOTH `EPropRSNN` and `wo_Astro`?
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.tdan.core as core_mod  # noqa: E402
from src.tdan.chbmit_benchmark import (  # noqa: E402
    CHBMIT_FEATURE_DIM,
    build_chbmit_tdan_variants,
    compute_seizure_event_metrics,
    load_chbmit_cohort,
    make_synthetic_chbmit_cohort,
    select_val_threshold,
)
from src.tdan.continual_and_ecg import macro_f1_score  # noqa: E402
from src.tdan.core import SelfCalibratingAstrocyte, TDANCore  # noqa: E402
from src.tdan.shd_benchmark import (  # noqa: E402
    SHD_NUM_CHANNELS,
    SHD_NUM_CLASSES,
    load_shd_dataset,
    make_synthetic_shd_dataset,
)


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = float(len(vals))
    m = sum(vals) / max(1.0, n)
    if len(vals) <= 1:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1.0))


def _pv_divisive_wta(v: torch.Tensor) -> torch.Tensor:
    q = v + torch.sqrt(v * v + core_mod._EPS_Q_WTA)
    return q / torch.clamp(q.sum(dim=-1, keepdim=True), min=1e-6)


# =============================================================================
# P1-SHD: BPTT+AdamW Oracle on Exact TDANCore Architecture (No Fast Recurrence)
# =============================================================================
class TDANCoreSHDOracle(nn.Module):
    """Differentiable forward-equivalent of `TDANCore` (`[700, 256, 128, 20]`, sparse `F=64`)."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.core = TDANCore(
            dims=[SHD_NUM_CHANNELS, 256, 128, SHD_NUM_CLASSES],
            lr=0.02,
            num_branches=4,
            num_astrocytes=6,
            seed=seed,
            branch_fan_in=(64, 64, 64),
            use_triton=False,
        )

    def forward_sequence(self, x_seq: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = x_seq.shape
        dev = x_seq.device
        ca_list = [torch.zeros(bsz, lyr.num_astrocytes, device=dev) for lyr in self.core.layers]
        ref_list = [torch.zeros(bsz, lyr.num_astrocytes, device=dev) for lyr in self.core.layers]
        out_acc = torch.zeros(bsz, SHD_NUM_CLASSES, device=dev)
        t_start = t_len // 2

        for t in range(t_len):
            h = x_seq[:, t, :]
            for idx, lyr in enumerate(self.core.layers):
                x_b = h[:, lyr.branch_idx]  # [B, H, K, F]
                a_pre = (x_b * lyr.W.unsqueeze(0)).sum(dim=-1)
                psi_a = torch.tanh(2.0 * (ca_list[idx] - core_mod._ASTRO_C_BASE))
                psi = psi_a[:, lyr.territory_idx]
                gain = 1.0 + 2.0 * torch.tanh(0.5 * lyr.g_mod.unsqueeze(0) * psi)
                z = gain * a_pre + lyr.b_branch.unsqueeze(0) + lyr.b_mod.unsqueeze(0) * psi

                s_nmda = torch.sigmoid(core_mod._BETA_NMDA * z)
                ex = torch.exp(-(z - core_mod._THETA_DCAAP).clamp(min=-20.0, max=20.0))
                s_dc = 1.0 / (1.0 + ex)
                d_res = 4.0 * s_dc * (1.0 - s_dc) + core_mod._ALPHA_TAIL * s_dc
                mm = lyr.monotone_mask.to(dtype=z.dtype).view(1, 1, -1)
                d_act = mm * s_nmda + (1.0 - mm) * d_res
                v_soma = d_act.sum(dim=-1) * lyr.inv_sqrt_k + lyr.b_soma.unsqueeze(0)

                raw_drive = torch.matmul(d_act.abs().reshape(bsz, -1), lyr.territory_avg_mat.to(device=dev, dtype=z.dtype))
                denom_h = core_mod._ASTRO_HOMEO_SIGMA0 + lyr.astrocyte.u_homeo.unsqueeze(0)
                u_tilde = (raw_drive.clamp(min=0.0) / denom_h).clamp(0.0, 3.0)
                ca_next, ref_next, _ = lyr.astrocyte.step_functional(ca_list[idx], ref_list[idx], u_tilde)
                ca_list[idx] = ca_next
                ref_list[idx] = ref_next

                if idx < len(self.core.layers) - 1:
                    rms = torch.sqrt((v_soma * v_soma).mean(dim=-1, keepdim=True) + 1e-6)
                    h = v_soma / (core_mod._SIGMA_EI + rms)
                else:
                    h = v_soma
            if t >= t_start:
                out_acc = out_acc + h
        return out_acc / float(max(1, t_len - t_start))


def run_shd_bptt_oracle(ds: Dict[str, Any], seed: int, epochs: int, batch_size: int, dev: torch.device) -> Dict[str, Any]:
    torch.manual_seed(seed)
    m = TDANCoreSHDOracle(seed=seed).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    tr_x, tr_y = ds["train_x"], ds["train_y"]
    va_x, va_y = ds["val_x"], ds["val_y"]
    te_x, te_y = ds["test_x"], ds["test_y"]
    n_tr = int(tr_x.shape[0])

    best_val = -1.0
    best_sd = None
    for ep in range(epochs):
        m.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = tr_x[idx].to(dev)
            yb = tr_y[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m.forward_sequence(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            preds = [m.forward_sequence(va_x[s : s + 128].to(dev)).argmax(dim=-1) for s in range(0, len(va_x), 128)]
            va_acc = float((torch.cat(preds) == va_y.to(dev)).float().mean())
        if va_acc > best_val:
            best_val = va_acc
            best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    assert best_sd is not None
    m.load_state_dict(best_sd)
    m.eval()
    with torch.no_grad():
        preds = torch.cat([m.forward_sequence(te_x[s : s + 128].to(dev)).argmax(dim=-1) for s in range(0, len(te_x), 128)])
        te_acc = float((preds == te_y.to(dev)).float().mean())
        te_f1 = float(macro_f1_score(te_y.to(dev), preds, num_classes=SHD_NUM_CLASSES))
    return {"params": int(m.core.count_learnable_params()), "val_acc": best_val, "test_acc": te_acc, "test_f1": te_f1}


# =============================================================================
# P4: Dual-Timescale Tripartite Recurrent Network (100% Local O(1)-VRAM!)
#     Fast Leaky Recurrent Soma (W_rec, tau_m) + Hybrid NMDA/dCaAP Dendrites
#     + Slow Excitable Li-Rinzel Astrocyte (ca, ref, u_homeo) + Online-Prior RPE
# =============================================================================
class DualTimescaleTripartiteNet(nn.Module):
    """100% local O(1)-VRAM Dual-Timescale Tripartite Network (zero BPTT, zero AdamW)."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_branches: int = 4,
        branch_fan_in: int = 64,
        num_astrocytes: int = 6,
        alpha_m: float = 0.85,
        lr: float = 0.02,
        use_astro: bool = True,
        linear_ema_astro: bool = False,
        use_dopamine_rpe: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.K = int(num_branches)
        self.F = min(int(branch_fan_in), self.d_in)
        self.inv_sqrt_k = 1.0 / math.sqrt(float(self.K))
        self.alpha_m = float(alpha_m)
        self.lr = float(lr)
        self.use_astro = bool(use_astro)
        self.use_dopamine_rpe = bool(use_dopamine_rpe)

        gen = torch.Generator().manual_seed(seed * 41 + 3)
        # Sparse dendritic branch routing [H, K, F]
        b_idx = torch.empty((self.d_hidden, self.K, self.F), dtype=torch.long)
        for h in range(self.d_hidden):
            for k in range(self.K):
                b_idx[h, k] = torch.randperm(self.d_in, generator=gen)[: self.F]
        self.register_buffer("branch_idx", b_idx)
        # Hybrid NMDA (half) / resonant dCaAP (half)
        mm = torch.zeros(self.K, dtype=torch.float32)
        mm[: max(1, self.K // 2)] = 1.0
        self.register_buffer("monotone_mask", mm.view(1, 1, self.K))

        w_scale = core_mod._THETA_DCAAP / math.sqrt(float(self.F))
        self.W_in = nn.Parameter(torch.randn((self.d_hidden, self.K, self.F), generator=gen) * w_scale)
        self.b_branch = nn.Parameter(torch.zeros((self.d_hidden, self.K)))
        self.g_mod = nn.Parameter(torch.zeros((self.d_hidden, self.K)))
        self.b_mod = nn.Parameter(torch.zeros((self.d_hidden, self.K)))

        # Fast neuronal recurrence W_rec [H, H] + astrocyte recurrent context gate g_rec_mod [H]
        rec_scale = 0.85 / math.sqrt(float(self.d_hidden))
        self.W_rec = nn.Parameter(torch.randn((self.d_hidden, self.d_hidden), generator=gen) * rec_scale)
        self.g_rec_mod = nn.Parameter(torch.zeros(self.d_hidden))
        self.b_soma = nn.Parameter(torch.zeros(self.d_hidden))

        # Readout weights [C, H] + Kolen-Pollack feedback B_out [C, H]
        out_scale = 1.0 / math.sqrt(float(self.d_hidden))
        self.W_out = nn.Parameter(torch.randn((self.d_out, self.d_hidden), generator=gen) * out_scale)
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_out", torch.randn((self.d_out, self.d_hidden), generator=gen) * out_scale)

        # Slow excitable astrocyte syncytium (identical SelfCalibratingAstrocyte from core.py!)
        self.astrocyte = SelfCalibratingAstrocyte(num_astrocytes=num_astrocytes, linear_ema_control=linear_ema_astro)
        t_idx = torch.arange(self.d_hidden * self.K, dtype=torch.long).view(self.d_hidden, self.K) % num_astrocytes
        self.register_buffer("territory_idx", t_idx)
        self.register_buffer("soma_territory_idx", torch.arange(self.d_hidden, dtype=torch.long) % num_astrocytes)
        t_avg = torch.zeros((self.d_hidden * self.K, num_astrocytes), dtype=torch.float32)
        flat_t = t_idx.reshape(-1)
        for a in range(num_astrocytes):
            ma = flat_t == a
            cnt = float(ma.sum().clamp(min=1))
            t_avg[ma, a] = 1.0 / cnt
        self.register_buffer("territory_avg_mat", t_avg)

        # Online tonic-prior running class frequency [C] for local Dopamine RPE (zero hardcode!)
        self.register_buffer("class_prior", torch.full((self.d_out,), 1.0 / float(self.d_out), dtype=torch.float32))
        self.rho_in = float(core_mod._THETA_DCAAP ** 2)
        self.rho_rec = 0.85 * 0.85

        # Dynamic states (O(1) in T!)
        self.v_soma: torch.Tensor = torch.zeros((1, self.d_hidden))
        self.h_prev: torch.Tensor = torch.zeros((1, self.d_hidden))
        self.x_filt: torch.Tensor = torch.zeros((1, self.d_in))
        self.h_filt: torch.Tensor = torch.zeros((1, self.d_hidden))

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @torch.no_grad()
    def reset_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.v_soma = torch.zeros((batch_size, self.d_hidden), device=device, dtype=dtype)
        self.h_prev = torch.zeros((batch_size, self.d_hidden), device=device, dtype=dtype)
        self.x_filt = torch.zeros((batch_size, self.d_in), device=device, dtype=dtype)
        self.h_filt = torch.zeros((batch_size, self.d_hidden), device=device, dtype=dtype)
        self.astrocyte.reset_state(batch_size=batch_size, device=device, dtype=dtype)

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz = int(x.shape[0])
        if self.v_soma.shape[0] != bsz or self.v_soma.device != x.device:
            self.reset_state(bsz, x.device, x.dtype)

        x_b = x[:, self.branch_idx]  # [B, H, K, F]
        a_pre = (x_b * self.W_in.unsqueeze(0)).sum(dim=-1)  # [B, H, K]

        if self.use_astro:
            psi_a = self.astrocyte.current_psi()  # [B, A]
            psi = psi_a[:, self.territory_idx]  # [B, H, K]
            tanh_half = torch.tanh(0.5 * self.g_mod.unsqueeze(0) * psi)
            gain = 1.0 + 2.0 * tanh_half
            z = gain * a_pre + self.b_branch.unsqueeze(0) + self.b_mod.unsqueeze(0) * psi
            psi_soma = psi_a[:, self.soma_territory_idx]  # [B, H]
            tanh_rec = torch.tanh(0.5 * self.g_rec_mod.unsqueeze(0) * psi_soma)
            g_rec = 1.0 + tanh_rec
        else:
            psi = torch.zeros_like(a_pre)
            tanh_half = torch.zeros_like(a_pre)
            gain = torch.ones_like(a_pre)
            z = a_pre + self.b_branch.unsqueeze(0)
            psi_soma = torch.zeros((bsz, self.d_hidden), device=x.device, dtype=x.dtype)
            tanh_rec = torch.zeros_like(psi_soma)
            g_rec = torch.ones_like(psi_soma)

        # Hybrid NMDA + resonant dCaAP & exact local derivative
        s_nmda = torch.sigmoid(core_mod._BETA_NMDA * z)
        dp_nmda = core_mod._BETA_NMDA * s_nmda * (1.0 - s_nmda)
        ex = torch.exp(-(z - core_mod._THETA_DCAAP).clamp(min=-20.0, max=20.0))
        s_dc = 1.0 / (1.0 + ex)
        d_res = 4.0 * s_dc * (1.0 - s_dc) + core_mod._ALPHA_TAIL * s_dc
        dp_res = 4.0 * s_dc * (1.0 - s_dc) * (1.0 - 2.0 * s_dc) + core_mod._ALPHA_TAIL * s_dc * (1.0 - s_dc)

        mm = self.monotone_mask
        d_act = mm * s_nmda + (1.0 - mm) * d_res
        d_prime = mm * dp_nmda + (1.0 - mm) * dp_res

        rec_raw = F.linear(self.h_prev, self.W_rec)
        u_soma = d_act.sum(dim=-1) * self.inv_sqrt_k + g_rec * rec_raw + self.b_soma.unsqueeze(0)

        # Fast leaky neuronal soma + E/I divisive normalization
        v_next = self.alpha_m * self.v_soma + (1.0 - self.alpha_m) * u_soma
        rms = torch.sqrt((v_next * v_next).mean(dim=-1, keepdim=True) + 1e-6)
        h_next = v_next / (core_mod._SIGMA_EI + rms)

        # Low-memory e-prop filtered presynaptic traces (strictly O(1) in T!)
        self.x_filt.mul_(self.alpha_m).add_(x, alpha=1.0 - self.alpha_m)
        self.h_filt.mul_(self.alpha_m).add_(self.h_prev, alpha=1.0 - self.alpha_m)

        # Update slow excitable astrocyte from dendritic branch drive
        if self.use_astro and not freeze_astro:
            raw_drive = torch.matmul(d_act.abs().reshape(bsz, -1), self.territory_avg_mat)
            self.astrocyte.step(
                raw_drive,
                update_homeo=self.training,
                valid_mask_f=valid_mask_f,
                rollback_invalid_rows=(valid_mask_f is not None),
            )

        # Readout via PV divisive-WTA
        v_out = F.linear(h_next, self.W_out, self.b_out)
        probs = _pv_divisive_wta(v_out)

        cache = {
            "a_pre": a_pre,
            "psi": psi,
            "tanh_half": tanh_half,
            "gain": gain,
            "d_prime": d_prime,
            "psi_soma": psi_soma,
            "tanh_rec": tanh_rec,
            "g_rec": g_rec,
            "rec_raw": rec_raw,
            "v_next": v_next,
            "h_next": h_next,
            "v_out": v_out,
        }
        self.v_soma = v_next
        self.h_prev = h_next
        return probs, cache

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target_onehot: torch.Tensor,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs, c = self.forward_step(x, freeze_astro=False, valid_mask_f=valid_mask_f)
        bsz = int(x.shape[0])

        if valid_mask_f is not None:
            v_sum = valid_mask_f.sum()
            if float(v_sum.item()) <= 0.0:
                return probs
            inv_b = 1.0 / float(v_sum.item())
            m_col = valid_mask_f.unsqueeze(-1)
        else:
            inv_b = 1.0 / float(max(1, bsz))
            m_col = None

        # Online tonic-prior Dopamine RPE (purely local, zero dataset hardcode!)
        if self.use_dopamine_rpe:
            if m_col is not None:
                y_mean = (target_onehot * m_col).sum(dim=0) * inv_b
            else:
                y_mean = target_onehot.mean(dim=0)
            self.class_prior.mul_(0.99).add_(y_mean, alpha=0.01)
            w_cls = torch.clamp(1.0 / (float(self.d_out) * self.class_prior.clamp(min=0.01)), 0.25, 12.0)
            w_sample = (target_onehot * w_cls.unsqueeze(0)).sum(dim=-1, keepdim=True)
        else:
            w_sample = None

        sv = torch.sqrt(c["v_out"] * c["v_out"] + core_mod._EPS_Q_WTA)
        err_out = (2.0 / sv) * (target_onehot - probs)
        if w_sample is not None:
            err_out = err_out * w_sample
        if m_col is not None:
            err_out = err_out * m_col

        # Readout update + Kolen-Pollack feedback alignment
        g_wout = torch.matmul(err_out.transpose(0, 1), c["h_next"]) * inv_b
        g_bout = err_out.sum(dim=0) * inv_b
        self.W_out.add_(torch.clamp(g_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(g_bout, -1.0, 1.0), alpha=self.lr)
        self.B_out.add_(torch.clamp(g_wout, -1.0, 1.0) - 0.04 * self.B_out, alpha=self.lr)

        # Apical feedback through E/I divisive VJP to hidden soma
        u_ap = torch.matmul(err_out, self.B_out)  # [B, H]
        v_p = c["v_next"]
        rms_p = torch.sqrt((v_p * v_p).mean(dim=-1, keepdim=True) + 1e-6)
        denom_p = core_mod._SIGMA_EI + rms_p
        delta_loc = (1.0 + 1.25 * v_p.abs()) * torch.tanh(u_ap)
        q_p = (delta_loc * v_p) / (denom_p * denom_p * rms_p)
        dv = (delta_loc / denom_p) - v_p * q_p.mean(dim=-1, keepdim=True)
        if m_col is not None:
            dv = dv * m_col

        # Fast recurrent update via filtered presynaptic h_filt (exact e-prop O(1) trace!)
        dv_rec = dv * c["g_rec"]
        g_wrec = torch.matmul(dv_rec.transpose(0, 1), self.h_filt) * inv_b
        rec_norm_sq = (self.W_rec * self.W_rec).sum(dim=-1, keepdim=True)
        homeo_rec = core_mod._ETA_HOMEO * (rec_norm_sq - self.rho_rec) * self.W_rec
        self.W_rec.add_(torch.clamp(g_wrec, -1.0, 1.0) - homeo_rec, alpha=self.lr)
        self.b_soma.add_(torch.clamp(dv.sum(dim=0) * inv_b, -1.0, 1.0), alpha=self.lr)

        # Dendritic branch update via filtered presynaptic x_filt + Homeostatic Norm
        da = (dv.unsqueeze(-1) * c["d_prime"]) * self.inv_sqrt_k  # [B, H, K]
        da_gain = da * c["gain"]
        xf_b = self.x_filt[:, self.branch_idx]  # [B, H, K, F]
        g_win = (da_gain.unsqueeze(-1) * xf_b).sum(dim=0) * inv_b
        meta_in = 1.0 / (1.0 + self.W_in * self.W_in)
        in_norm_sq = (self.W_in * self.W_in).sum(dim=-1, keepdim=True)
        homeo_in = core_mod._ETA_HOMEO * (in_norm_sq - self.rho_in) * self.W_in
        self.W_in.add_(torch.clamp(g_win, -1.0, 1.0) * meta_in - homeo_in, alpha=self.lr)
        self.b_branch.add_(torch.clamp(da.sum(dim=0) * inv_b, -1.0, 1.0), alpha=self.lr)

        if self.use_astro:
            lr_m = self.lr * core_mod._MOD_LR_RATIO
            dg_mod = (da * (1.0 - c["tanh_half"] * c["tanh_half"]) * c["psi"] * c["a_pre"]).sum(dim=0) * inv_b
            db_mod = (da * c["psi"]).sum(dim=0) * inv_b
            dg_rec = (dv * 0.5 * (1.0 - c["tanh_rec"] * c["tanh_rec"]) * c["psi_soma"] * c["rec_raw"]).sum(dim=0) * inv_b
            self.g_mod.add_(torch.clamp(dg_mod, -1.0, 1.0) - core_mod._LAMBDA_MOD_DECAY * self.g_mod, alpha=lr_m)
            self.b_mod.add_(torch.clamp(db_mod, -1.0, 1.0) - core_mod._LAMBDA_MOD_DECAY * self.b_mod, alpha=lr_m)
            self.g_rec_mod.add_(torch.clamp(dg_rec, -1.0, 1.0) - core_mod._LAMBDA_MOD_DECAY * self.g_rec_mod, alpha=lr_m)

        return probs


# =============================================================================
# P3 Helper: Unchanged TDANCore with Local Online-Prior Dopamine RPE on CHB-MIT
# =============================================================================
@torch.no_grad()
def _tdan_core_learn_step_dopamine_rpe(
    net: TDANCore,
    x: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    class_prior: torch.Tensor,
) -> torch.Tensor:
    """Exact `TDANCore.learn_step_masked` with ONLY local online-prior Dopamine RPE scaling on `delta_vs[-1]`."""
    bsz = int(x.shape[0])
    if len(net.traces) != len(net.layers) or net.traces[0].e_w.device != x.device:
        net._init_traces()
    mask_f = valid_mask.to(device=x.device, dtype=x.dtype)
    v_sum = mask_f.sum()
    has_valid = (v_sum > 0.0).to(dtype=x.dtype)
    inv_valid = has_valid / torch.clamp(v_sum, min=1.0)

    out, states = net.forward_step(
        x,
        update_astrocytes=True,
        valid_mask_f=mask_f,
        has_valid=has_valid,
        inv_valid=inv_valid,
        rollback_invalid_rows=True,
    )
    if float(v_sum.item()) <= 0.0:
        return out

    # Update local online tonic class prior & compute bounded inverse-prior surprise gain
    y_mean = (target * mask_f.unsqueeze(-1)).sum(dim=0) * inv_valid
    class_prior.mul_(0.995).add_(y_mean, alpha=0.005)
    w_cls = torch.clamp(1.0 / (2.0 * class_prior.clamp(min=0.01)), 0.25, 12.0)
    w_sample = (target * w_cls.unsqueeze(0)).sum(dim=-1, keepdim=True)

    # Local errors with Dopamine RPE scaling on readout (rest identical to TDANCore!)
    delta_vs, delta_as = net._compute_local_errors(states, target, valid_mask_f=mask_f)
    # Recompute back-propagated apical errors with Dopamine RPE scaled readout error
    n_layers = len(net.layers)
    v_last = states[-1].v_soma
    sv = torch.sqrt(v_last * v_last + core_mod._EPS_Q_WTA)
    delta_vs[-1] = ((2.0 / sv) * (target - states[-1].out)) * w_sample * mask_f.unsqueeze(-1)
    for idx in range(n_layers - 1, -1, -1):
        lyr = net.layers[idx]
        st = states[idx]
        dv = delta_vs[idx]
        da = (dv.unsqueeze(-1) * st.d_prime) * lyr.inv_sqrt_k
        delta_as[idx] = da
        if idx > 0:
            fb = net._get_feedback(idx)
            if lyr.branch_fan_in == lyr.d_in:
                u_ap = torch.matmul((da * st.gain).reshape(bsz, -1), fb.reshape(-1, lyr.d_in))
            else:
                contrib = (da * st.gain).unsqueeze(-1) * fb.unsqueeze(0)
                u_ap = torch.zeros((bsz, lyr.d_in), device=x.device, dtype=x.dtype)
                u_ap.scatter_add_(1, lyr.branch_idx.reshape(1, -1).expand(bsz, -1), contrib.reshape(bsz, -1))
            v_p = states[idx - 1].v_soma
            rms_p = torch.sqrt((v_p * v_p).mean(dim=-1, keepdim=True) + 1e-6)
            denom_p = core_mod._SIGMA_EI + rms_p
            delta_loc = (1.0 + 1.25 * v_p.abs()) * torch.tanh(u_ap)
            q_p = (delta_loc * v_p) / (denom_p * denom_p * rms_p)
            delta_vs[idx - 1] = ((delta_loc / denom_p) - v_p * q_p.mean(dim=-1, keepdim=True)) * mask_f.unsqueeze(-1)

    lr_w = net.lr
    lr_m = net.lr * core_mod._MOD_LR_RATIO
    decay_eff = 1.0 - has_valid * (1.0 - core_mod._LAMBDA_E)
    for idx, (lyr, st, tr) in enumerate(zip(net.layers, states, net.traces)):
        dv, da = delta_vs[idx], delta_as[idx]
        if lyr.branch_fan_in == lyr.d_in:
            g_w = torch.matmul((da * st.gain).reshape(bsz, -1).transpose(0, 1), st.x_in).view(lyr.W.shape) * inv_valid
        else:
            x_b = st.x_branch if st.x_branch is not None else lyr._gather_inputs(st.x_in)
            g_w = ((da * st.gain).unsqueeze(-1) * x_b).sum(dim=0) * inv_valid
        tr.e_w.mul_(decay_eff).add_(g_w)
        tr.e_b_soma.mul_(decay_eff).add_(dv.sum(dim=0) * inv_valid)
        lyr.b_soma.add_(has_valid * lr_w * (tr.e_b_soma / (1.0 + core_mod._GAMMA_META * lyr.b_soma * lyr.b_soma)))
        tr.e_b_branch.mul_(decay_eff).add_(da.sum(dim=0) * inv_valid)
        tr.e_g_mod.mul_(decay_eff).add_((da * (1.0 - st.tanh_half * st.tanh_half) * st.psi * st.a_pre).sum(dim=0) * inv_valid)
        tr.e_b_mod.mul_(decay_eff).add_((da * st.psi).sum(dim=0) * inv_valid)

        ca_bar = (lyr.current_ca_hk(bsz, x.device, x.dtype) * mask_f.view(bsz, 1, 1)).sum(dim=0) * inv_valid
        p_struct = (1.0 - core_mod._STRUCT_PROTECT * ca_bar).unsqueeze(-1)
        w_sq = lyr.W * lyr.W
        meta_w = 1.0 / (1.0 + core_mod._GAMMA_META * w_sq)
        homeo_w = core_mod._ETA_HOMEO * (w_sq.sum(dim=-1, keepdim=True) - lyr.rho_target) * lyr.W
        lyr.W.add_(has_valid * lr_w * p_struct * (tr.e_w * meta_w - homeo_w))
        fb = net._get_feedback(idx)
        fb.add_(has_valid * lr_w * p_struct * (tr.e_w - core_mod._LAMBDA_KP * fb))
        lyr.b_branch.add_(has_valid * lr_w * (tr.e_b_branch / (1.0 + core_mod._GAMMA_META * lyr.b_branch * lyr.b_branch)))
        lyr.g_mod.add_(has_valid * lr_m * (tr.e_g_mod / (1.0 + core_mod._GAMMA_META * lyr.g_mod * lyr.g_mod) - core_mod._LAMBDA_MOD_DECAY * lyr.g_mod))
        lyr.b_mod.add_(has_valid * lr_m * (tr.e_b_mod / (1.0 + core_mod._GAMMA_META * lyr.b_mod * lyr.b_mod) - core_mod._LAMBDA_MOD_DECAY * lyr.b_mod))
    return out


# =============================================================================
# Runners for SHD (P1-SHD + P4-2x2) & CHB-MIT (P3 + P4)
# =============================================================================
@torch.no_grad()
def _eval_dual_shd(net: DualTimescaleTripartiteNet, x_all: torch.Tensor, y_all: torch.Tensor, dev: torch.device, freeze_astro: bool = False) -> Tuple[float, float]:
    net.eval()
    t_len = int(x_all.shape[1])
    t_start = t_len // 2
    preds = []
    for s in range(0, len(x_all), 128):
        xb = x_all[s : s + 128].to(dev)
        bsz = xb.shape[0]
        net.reset_state(bsz, dev, xb.dtype)
        acc = torch.zeros((bsz, SHD_NUM_CLASSES), device=dev)
        for t in range(t_len):
            p_t, _ = net.forward_step(xb[:, t, :], freeze_astro=freeze_astro)
            if t >= t_start:
                acc.add_(p_t)
        preds.append(acc.argmax(dim=-1))
    p = torch.cat(preds)
    yt = y_all.to(dev)
    return float((p == yt).float().mean()), float(macro_f1_score(yt, p, num_classes=SHD_NUM_CLASSES))


def run_shd_dual_probe(
    ds: Dict[str, Any],
    seed: int,
    epochs: int,
    batch_size: int,
    dev: torch.device,
    use_astro: bool,
    linear_ema_astro: bool = False,
) -> Dict[str, Any]:
    # Parameter-matched ~108.9k params vs TDANCore 108,676 (+0.18%)
    net = DualTimescaleTripartiteNet(
        d_in=SHD_NUM_CHANNELS,
        d_hidden=216,
        d_out=SHD_NUM_CLASSES,
        num_branches=4,
        branch_fan_in=64,
        num_astrocytes=6,
        alpha_m=0.85,
        lr=0.02,
        use_astro=use_astro,
        linear_ema_astro=linear_ema_astro,
        use_dopamine_rpe=False,
        seed=seed,
    ).to(dev)
    tr_x, tr_y = ds["train_x"], ds["train_y"]
    va_x, va_y = ds["val_x"], ds["val_y"]
    te_x, te_y = ds["test_x"], ds["test_y"]
    n_tr, t_len = int(tr_x.shape[0]), int(tr_x.shape[1])
    t_start = t_len // 2

    best_val = -1.0
    best_sd = None
    for ep in range(epochs):
        net.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = tr_x[idx].to(dev)
            yb = tr_y[idx].to(dev)
            y_oh = F.one_hot(yb, num_classes=SHD_NUM_CLASSES).float()
            net.reset_state(batch_size, dev, xb.dtype)
            for t in range(t_len):
                if t < t_start:
                    net.forward_step(xb[:, t, :])
                else:
                    net.learn_step(xb[:, t, :], y_oh)
        va_acc, _ = _eval_dual_shd(net, va_x, va_y, dev)
        if va_acc > best_val:
            best_val = va_acc
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_sd is not None
    net.load_state_dict(best_sd)
    te_acc, te_f1 = _eval_dual_shd(net, te_x, te_y, dev, freeze_astro=False)
    out: Dict[str, Any] = {"params": net.count_learnable_params(), "val_acc": best_val, "test_acc": te_acc, "test_f1": te_f1}
    if use_astro and not linear_ema_astro:
        wo_acc, _ = _eval_dual_shd(net, te_x, te_y, dev, freeze_astro=True)
        out["wo_eval_ca_test_acc"] = wo_acc
    return out


def _pack_records(records: Sequence[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    n_rec = len(records)
    lens = [int(r["x"].shape[0]) for r in records]
    t_max = max(lens)
    d_in = int(records[0]["x"].shape[1])
    x_pad = torch.zeros((n_rec, t_max, d_in), dtype=torch.float32)
    y_pad = torch.zeros((n_rec, t_max), dtype=torch.long)
    m_pad = torch.zeros((n_rec, t_max), dtype=torch.bool)
    for i, r in enumerate(records):
        tl = lens[i]
        x_pad[i, :tl] = r["x"].to(dtype=torch.float32)
        y_pad[i, :tl] = r["y"].to(dtype=torch.long)
        m_pad[i, :tl] = True
    return x_pad, y_pad, m_pad, lens


def _slice_per_record(scores: torch.Tensor, labels: torch.Tensor, lens: Sequence[int]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    s_list = [scores[i, :tl].detach().cpu() for i, tl in enumerate(lens)]
    y_list = [labels[i, :tl].detach().cpu() for i, tl in enumerate(lens)]
    return y_list, s_list


@torch.no_grad()
def _eval_chbmit_scores_tdan(net: TDANCore, x_pad: torch.Tensor, dev: torch.device) -> torch.Tensor:
    net.eval()
    n_seq, t_len, _ = x_pad.shape
    scores = torch.empty((n_seq, t_len), dtype=torch.float32)
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb = x_pad[s0:s1].to(dev)
        net.reset_state(batch_size=s1 - s0, reset_traces=False, device=dev, dtype=xb.dtype)
        for t in range(t_len):
            out_t, _ = net.forward_step(xb[:, t, :], update_astrocytes=True)
            scores[s0:s1, t] = out_t[:, 1].detach().cpu()
    return scores


@torch.no_grad()
def _eval_chbmit_scores_dual(net: DualTimescaleTripartiteNet, x_pad: torch.Tensor, dev: torch.device, freeze_astro: bool = False) -> torch.Tensor:
    net.eval()
    n_seq, t_len, _ = x_pad.shape
    scores = torch.empty((n_seq, t_len), dtype=torch.float32)
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb = x_pad[s0:s1].to(dev)
        net.reset_state(s1 - s0, dev, xb.dtype)
        for t in range(t_len):
            p_t, _ = net.forward_step(xb[:, t, :], freeze_astro=freeze_astro)
            scores[s0:s1, t] = p_t[:, 1].detach().cpu()
    return scores


def run_chbmit_p3_dopamine(cohort: Dict[str, Any], seed: int, epochs: int, dev: torch.device) -> Dict[str, Any]:
    net = build_chbmit_tdan_variants(seed=seed)["TDANCore_Full"].to(dev)
    class_prior = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float32)
    tr_x, tr_y, tr_m, _ = _pack_records(cohort["train_records"])
    va_x, va_y, _, va_lens = _pack_records(cohort["val_records"])
    te_x, te_y, _, te_lens = _pack_records(cohort["test_records"])
    n_tr, t_tr, _ = tr_x.shape

    best_val = -1.0
    best_th = 0.5
    best_sd = None
    for ep in range(epochs):
        net.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s0 in range(0, n_tr, 16):
            idx = perm[s0 : s0 + 16]
            xb = tr_x[idx].to(dev)
            yb = tr_y[idx].to(dev)
            mb = tr_m[idx].to(dev)
            y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
            net.reset_state(batch_size=int(xb.shape[0]), reset_traces=True, device=dev, dtype=xb.dtype)
            for t in range(t_tr):
                _tdan_core_learn_step_dopamine_rpe(net, xb[:, t, :], y_oh[:, t, :], mb[:, t], class_prior)

        va_sc = _eval_chbmit_scores_tdan(net, va_x, dev)
        vy_l, vs_l = _slice_per_record(va_sc, va_y, va_lens)
        th = select_val_threshold(vy_l, vs_l)
        va_m_dict = compute_seizure_event_metrics(vy_l, vs_l, threshold=th)
        if float(va_m_dict["auprc"]) > best_val:
            best_val = float(va_m_dict["auprc"])
            best_th = float(th)
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_sd is not None
    net.load_state_dict(best_sd)
    te_sc = _eval_chbmit_scores_tdan(net, te_x, dev)
    ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
    te_m_dict = compute_seizure_event_metrics(ty_l, ts_l, threshold=best_th)
    return {
        "params": int(net.count_learnable_params()),
        "val_auprc": best_val,
        "test_auroc": float(te_m_dict["auroc"]),
        "test_auprc": float(te_m_dict["auprc"]),
        "test_event_f1": float(te_m_dict["event_f1"]),
        "test_far_h": float(te_m_dict["far_per_hour"]),
        "learned_prior": [round(float(x), 4) for x in class_prior.detach().cpu()],
    }


def run_chbmit_p4_dual(cohort: Dict[str, Any], seed: int, epochs: int, dev: torch.device, use_astro: bool) -> Dict[str, Any]:
    # Matched ~204k params vs TDANCore 205,466 (-0.7%)
    net = DualTimescaleTripartiteNet(
        d_in=CHBMIT_FEATURE_DIM,
        d_hidden=360,
        d_out=2,
        num_branches=4,
        branch_fan_in=48,
        num_astrocytes=6,
        alpha_m=0.85,
        lr=0.02,
        use_astro=use_astro,
        use_dopamine_rpe=True,
        seed=seed,
    ).to(dev)
    tr_x, tr_y, tr_m, _ = _pack_records(cohort["train_records"])
    va_x, va_y, _, va_lens = _pack_records(cohort["val_records"])
    te_x, te_y, _, te_lens = _pack_records(cohort["test_records"])
    n_tr, t_tr, _ = tr_x.shape

    best_val = -1.0
    best_th = 0.5
    best_sd = None
    for ep in range(epochs):
        net.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s0 in range(0, n_tr, 16):
            idx = perm[s0 : s0 + 16]
            xb = tr_x[idx].to(dev)
            yb = tr_y[idx].to(dev)
            mb = tr_m[idx].to(dev)
            y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
            net.reset_state(int(xb.shape[0]), dev, xb.dtype)
            for t in range(t_tr):
                net.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask_f=mb[:, t].float())

        va_sc = _eval_chbmit_scores_dual(net, va_x, dev)
        vy_l, vs_l = _slice_per_record(va_sc, va_y, va_lens)
        th = select_val_threshold(vy_l, vs_l)
        va_m_dict = compute_seizure_event_metrics(vy_l, vs_l, threshold=th)
        if float(va_m_dict["auprc"]) > best_val:
            best_val = float(va_m_dict["auprc"])
            best_th = float(th)
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_sd is not None
    net.load_state_dict(best_sd)
    te_sc = _eval_chbmit_scores_dual(net, te_x, dev, freeze_astro=False)
    ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
    te_m_dict = compute_seizure_event_metrics(ty_l, ts_l, threshold=best_th)
    res: Dict[str, Any] = {
        "params": net.count_learnable_params(),
        "val_auprc": best_val,
        "test_auroc": float(te_m_dict["auroc"]),
        "test_auprc": float(te_m_dict["auprc"]),
        "test_event_f1": float(te_m_dict["event_f1"]),
        "test_far_h": float(te_m_dict["far_per_hour"]),
    }
    if use_astro:
        te_sc_wo = _eval_chbmit_scores_dual(net, te_x, dev, freeze_astro=True)
        ty_wo, ts_wo = _slice_per_record(te_sc_wo, te_y, te_lens)
        wo_m = compute_seizure_event_metrics(ty_wo, ts_wo, threshold=best_th)
        res["wo_eval_ca_auroc"] = float(wo_m["auroc"])
        res["wo_eval_ca_auprc"] = float(wo_m["auprc"])
        res["wo_eval_ca_far_h"] = float(wo_m["far_per_hour"])
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 2 Diagnostic Probes (P1-SHD, P3-CHBMIT, P4-DualTimescale)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--shd_epochs", type=int, default=12)
    parser.add_argument("--chb_epochs", type=int, default=6)
    parser.add_argument("--shd_cache", type=str, default="/content/drive/MyDrive/tdan_datasets/shd")
    parser.add_argument("--chb_cache", type=str, default="/content/drive/MyDrive/tdan_datasets/chbmit")
    parser.add_argument("--out_dir", type=str, default="outputs/diagnostic_wave2")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Wave 2 Probes] Device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)

    # --- PART 1: SHD (P1-SHD BPTT Oracle + P4 Dual-Timescale 2x2) ---
    ds_shd = make_synthetic_shd_dataset(n_train=64, n_val=24, n_test=32, num_steps=20, seed=0) if args.synthetic else load_shd_dataset(cache_dir=args.shd_cache, num_steps=50)
    shd_results: Dict[str, List[Dict[str, Any]]] = {
        "TDANCore_BPTT_Oracle_SHD": [],
        "DualTimescale_Tripartite_SHD": [],
        "DualTimescale_LinearEMA_SHD": [],
        "FastRec_Dendrite_wo_Astro_SHD": [],
    }
    print("\n=== [Wave 2A] SHD 700-Ch (~109k): P1-BPTT Oracle + P4 Dual-Timescale 2x2 ===", flush=True)
    for seed in args.seeds:
        if seed == args.seeds[0]:
            r_ora = run_shd_bptt_oracle(ds_shd, seed, min(8, args.shd_epochs), 128, dev)
            shd_results["TDANCore_BPTT_Oracle_SHD"].append(r_ora)
            print(f"  [seed {seed}] TDANCore_BPTT_Oracle_SHD      : acc={r_ora['test_acc']:.4f} f1={r_ora['test_f1']:.4f} (params={r_ora['params']:,})", flush=True)

        r_dt = run_shd_dual_probe(ds_shd, seed, args.shd_epochs, 128, dev, use_astro=True, linear_ema_astro=False)
        shd_results["DualTimescale_Tripartite_SHD"].append(r_dt)
        print(f"  [seed {seed}] DualTimescale_Tripartite_SHD  : acc={r_dt['test_acc']:.4f} f1={r_dt['test_f1']:.4f} wo_EvalCa={r_dt['wo_eval_ca_test_acc']:.4f} (params={r_dt['params']:,})", flush=True)

        r_ema = run_shd_dual_probe(ds_shd, seed, args.shd_epochs, 128, dev, use_astro=True, linear_ema_astro=True)
        shd_results["DualTimescale_LinearEMA_SHD"].append(r_ema)
        print(f"  [seed {seed}] DualTimescale_LinearEMA_SHD   : acc={r_ema['test_acc']:.4f} f1={r_ema['test_f1']:.4f}", flush=True)

        r_wo = run_shd_dual_probe(ds_shd, seed, args.shd_epochs, 128, dev, use_astro=False)
        shd_results["FastRec_Dendrite_wo_Astro_SHD"].append(r_wo)
        print(f"  [seed {seed}] FastRec_Dendrite_wo_Astro_SHD : acc={r_wo['test_acc']:.4f} f1={r_wo['test_f1']:.4f}", flush=True)

    # Save intermediate after SHD
    (out_dir / "manifest.json").write_text(json.dumps({"shd": shd_results}, indent=2), encoding="utf-8")

    # --- PART 2: CHB-MIT 65h EEG (P3 Dopamine RPE + P4 Dual-Timescale) ---
    cohort = make_synthetic_chbmit_cohort(seq_len=120, seed=0) if args.synthetic else load_chbmit_cohort(cache_dir=args.chb_cache)
    chb_results: Dict[str, List[Dict[str, Any]]] = {
        "TDANCore_DopamineRPE_CHB": [],
        "DualTimescale_Tripartite_RPE_CHB": [],
        "FastRec_wo_Astro_RPE_CHB": [],
    }
    print("\n=== [Wave 2B] CHB-MIT 65h EEG (~205k, T=3600): P3 Dopamine RPE + P4 Dual-Timescale ===", flush=True)
    for seed in args.seeds:
        r_p3 = run_chbmit_p3_dopamine(cohort, seed, args.chb_epochs, dev)
        chb_results["TDANCore_DopamineRPE_CHB"].append(r_p3)
        print(f"  [seed {seed}] TDANCore_DopamineRPE_CHB         : AUROC={r_p3['test_auroc']:.4f} AUPRC={r_p3['test_auprc']:.4f} EvF1={r_p3['test_event_f1']:.4f} FAR/h={r_p3['test_far_h']:.2f} prior={r_p3['learned_prior']}", flush=True)

        r_p4 = run_chbmit_p4_dual(cohort, seed, args.chb_epochs, dev, use_astro=True)
        chb_results["DualTimescale_Tripartite_RPE_CHB"].append(r_p4)
        print(f"  [seed {seed}] DualTimescale_Tripartite_RPE_CHB : AUROC={r_p4['test_auroc']:.4f} AUPRC={r_p4['test_auprc']:.4f} EvF1={r_p4['test_event_f1']:.4f} FAR/h={r_p4['test_far_h']:.2f} (wo_EvalCa AUPRC={r_p4['wo_eval_ca_auprc']:.4f}, FAR={r_p4['wo_eval_ca_far_h']:.2f})", flush=True)

        r_p4wo = run_chbmit_p4_dual(cohort, seed, args.chb_epochs, dev, use_astro=False)
        chb_results["FastRec_wo_Astro_RPE_CHB"].append(r_p4wo)
        print(f"  [seed {seed}] FastRec_wo_Astro_RPE_CHB         : AUROC={r_p4wo['test_auroc']:.4f} AUPRC={r_p4wo['test_auprc']:.4f} EvF1={r_p4wo['test_event_f1']:.4f} FAR/h={r_p4wo['test_far_h']:.2f}", flush=True)

    # Render summary.md
    lines = [
        "# Wave 2 Diagnostic Probes — SHD (~109k) & CHB-MIT (~205k)",
        "",
        "## SHD 700-Ch (Reference Task 20: `TDANCore 0.1818`, `EPropRSNN 0.3699`, `SmallGRU 0.7447`)",
        "| Probe Model | Params | Test Acc (mean±std) | Macro-F1 (mean±std) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, runs in shd_results.items():
        am, asd = _mean_std([r["test_acc"] for r in runs])
        fm, fsd = _mean_std([r["test_f1"] for r in runs])
        lines.append(f"| `{k}` | {runs[0]['params']:,} | `{am:.4f} ± {asd:.4f}` | `{fm:.4f} ± {fsd:.4f}` |")

    lines += [
        "",
        "## CHB-MIT 65h EEG (Reference Task 20: `TDANCore 0.9019 / 0.2298 / 0.2916 / FAR 0.93`, `EProp 0.8148 / 0.1783`, `SmallGRU 0.8862 / 0.3381 / 0.3651 / FAR 0.59`)",
        "| Probe Model | Params | AUROC | AUPRC | Event F1 | FAR/h |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, runs in chb_results.items():
        rocm, _ = _mean_std([r["test_auroc"] for r in runs])
        prcm, _ = _mean_std([r["test_auprc"] for r in runs])
        f1m, _ = _mean_std([r["test_event_f1"] for r in runs])
        farm, _ = _mean_std([r["test_far_h"] for r in runs])
        lines.append(f"| `{k}` | {runs[0]['params']:,} | `{rocm:.4f}` | `{prcm:.4f}` | `{f1m:.4f}` | `{farm:.2f}` |")

    summary_md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({"shd": shd_results, "chbmit": chb_results}, indent=2), encoding="utf-8")
    print("\n" + summary_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
