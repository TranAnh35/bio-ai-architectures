"""Confirmation Probes before consolidating Direction 1 into `src/tdan/core.py`.

Tests two targeted, biophysically motivated hypotheses:
  - Probe A (`Zero-Baseline CICR Astrocyte`):
      Replaces `psi = tanh(2 * (c - c_base))` (non-zero -0.197 at rest!) with strictly
      zero-baseline thresholded gating `psi = tanh(2 * relu(c - c_base))` so the astrocyte
      is silent at baseline and only modulates during suprathreshold Ca2+ transients.
      Evaluated on `CHB-MIT 65h EEG` (~204k, T=3600) with 2 seeds.
  - Probe B (`EPSP-before-Dendrite`):
      Integrates sparse 0/1 input spikes through a fast AMPA/EPSP synaptic filter
      `x_epsp <- alpha_epsp * x_epsp + (1 - alpha_epsp) * x` BEFORE dendritic branch
      gathering, preventing resonant dCaAP branches from dying on 87.6%-sparse SHD spikes.
      Evaluated on `SHD 700-Ch` (~109k, T=50) with 2 seeds.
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
    compute_seizure_event_metrics,
    load_chbmit_cohort,
    make_synthetic_chbmit_cohort,
    select_val_threshold,
)
from src.tdan.continual_and_ecg import macro_f1_score  # noqa: E402
from src.tdan.core import SelfCalibratingAstrocyte  # noqa: E402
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


class ConfirmationDualTimescaleNet(nn.Module):
    """Dual-Timescale Tripartite Net with optional Zero-Baseline Astrocyte & EPSP-before-Dendrite."""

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
        zero_baseline_astro: bool = True,
        epsp_alpha: float = 0.0,
        epsp_gain: float = 1.0,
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
        self.zero_baseline_astro = bool(zero_baseline_astro)
        self.epsp_alpha = float(epsp_alpha)
        self.epsp_gain = float(epsp_gain)
        self.use_dopamine_rpe = bool(use_dopamine_rpe)

        gen = torch.Generator().manual_seed(seed * 41 + 3)
        b_idx = torch.empty((self.d_hidden, self.K, self.F), dtype=torch.long)
        for h in range(self.d_hidden):
            for k in range(self.K):
                b_idx[h, k] = torch.randperm(self.d_in, generator=gen)[: self.F]
        self.register_buffer("branch_idx", b_idx)

        mm = torch.zeros(self.K, dtype=torch.float32)
        mm[: max(1, self.K // 2)] = 1.0
        self.register_buffer("monotone_mask", mm.view(1, 1, self.K))

        w_scale = core_mod._THETA_DCAAP / math.sqrt(float(self.F))
        self.W_in = nn.Parameter(torch.randn((self.d_hidden, self.K, self.F), generator=gen) * w_scale)
        self.b_branch = nn.Parameter(torch.zeros((self.d_hidden, self.K)))
        self.g_mod = nn.Parameter(torch.zeros((self.d_hidden, self.K)))
        self.b_mod = nn.Parameter(torch.zeros((self.d_hidden, self.K)))

        rec_scale = 0.85 / math.sqrt(float(self.d_hidden))
        self.W_rec = nn.Parameter(torch.randn((self.d_hidden, self.d_hidden), generator=gen) * rec_scale)
        self.g_rec_mod = nn.Parameter(torch.zeros(self.d_hidden))
        self.b_soma = nn.Parameter(torch.zeros(self.d_hidden))

        out_scale = 1.0 / math.sqrt(float(self.d_hidden))
        self.W_out = nn.Parameter(torch.randn((self.d_out, self.d_hidden), generator=gen) * out_scale)
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_out", torch.randn((self.d_out, self.d_hidden), generator=gen) * out_scale)

        self.astrocyte = SelfCalibratingAstrocyte(num_astrocytes=num_astrocytes)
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

        self.register_buffer("class_prior", torch.full((self.d_out,), 1.0 / float(self.d_out), dtype=torch.float32))
        self.rho_in = float(core_mod._THETA_DCAAP ** 2)
        self.rho_rec = 0.85 * 0.85

        self.v_soma: torch.Tensor = torch.zeros((1, self.d_hidden))
        self.h_prev: torch.Tensor = torch.zeros((1, self.d_hidden))
        self.x_epsp: torch.Tensor = torch.zeros((1, self.d_in))
        self.x_filt: torch.Tensor = torch.zeros((1, self.d_in))
        self.h_filt: torch.Tensor = torch.zeros((1, self.d_hidden))

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @torch.no_grad()
    def reset_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.v_soma = torch.zeros((batch_size, self.d_hidden), device=device, dtype=dtype)
        self.h_prev = torch.zeros((batch_size, self.d_hidden), device=device, dtype=dtype)
        self.x_epsp = torch.zeros((batch_size, self.d_in), device=device, dtype=dtype)
        self.x_filt = torch.zeros((batch_size, self.d_in), device=device, dtype=dtype)
        self.h_filt = torch.zeros((batch_size, self.d_hidden), device=device, dtype=dtype)
        self.astrocyte.reset_state(batch_size=batch_size, device=device, dtype=dtype)

    @torch.no_grad()
    def _current_psi(self) -> torch.Tensor:
        if not self.zero_baseline_astro:
            return self.astrocyte.current_psi()
        # Zero-baseline thresholded CICR astrocyte: silent (0.0) when c <= c_base
        c = self.astrocyte.ca
        delta = (c - core_mod._ASTRO_C_BASE).clamp(min=0.0)
        return torch.tanh(2.0 * delta)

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

        if self.epsp_alpha > 0.0:
            self.x_epsp.mul_(self.epsp_alpha).add_(x, alpha=(1.0 - self.epsp_alpha) * self.epsp_gain)
            x_in = self.x_epsp
        else:
            x_in = x

        x_b = x_in[:, self.branch_idx]  # [B, H, K, F]
        a_pre = (x_b * self.W_in.unsqueeze(0)).sum(dim=-1)

        if self.use_astro:
            psi_a = self._current_psi()
            psi = psi_a[:, self.territory_idx]
            tanh_half = torch.tanh(0.5 * self.g_mod.unsqueeze(0) * psi)
            gain = 1.0 + 2.0 * tanh_half
            z = gain * a_pre + self.b_branch.unsqueeze(0) + self.b_mod.unsqueeze(0) * psi
            psi_soma = psi_a[:, self.soma_territory_idx]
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

        v_next = self.alpha_m * self.v_soma + (1.0 - self.alpha_m) * u_soma
        rms = torch.sqrt((v_next * v_next).mean(dim=-1, keepdim=True) + 1e-6)
        h_next = v_next / (core_mod._SIGMA_EI + rms)

        self.x_filt.mul_(self.alpha_m).add_(x_in, alpha=1.0 - self.alpha_m)
        self.h_filt.mul_(self.alpha_m).add_(self.h_prev, alpha=1.0 - self.alpha_m)

        if self.use_astro and not freeze_astro:
            raw_drive = torch.matmul(d_act.abs().reshape(bsz, -1), self.territory_avg_mat)
            self.astrocyte.step(
                raw_drive,
                update_homeo=self.training,
                valid_mask_f=valid_mask_f,
                rollback_invalid_rows=(valid_mask_f is not None),
            )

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

        if self.use_dopamine_rpe:
            y_mean = (target_onehot * m_col).sum(dim=0) * inv_b if m_col is not None else target_onehot.mean(dim=0)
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

        g_wout = torch.matmul(err_out.transpose(0, 1), c["h_next"]) * inv_b
        g_bout = err_out.sum(dim=0) * inv_b
        self.W_out.add_(torch.clamp(g_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(g_bout, -1.0, 1.0), alpha=self.lr)
        self.B_out.add_(torch.clamp(g_wout, -1.0, 1.0) - 0.04 * self.B_out, alpha=self.lr)

        u_ap = torch.matmul(err_out, self.B_out)
        v_p = c["v_next"]
        rms_p = torch.sqrt((v_p * v_p).mean(dim=-1, keepdim=True) + 1e-6)
        denom_p = core_mod._SIGMA_EI + rms_p
        delta_loc = (1.0 + 1.25 * v_p.abs()) * torch.tanh(u_ap)
        q_p = (delta_loc * v_p) / (denom_p * denom_p * rms_p)
        dv = (delta_loc / denom_p) - v_p * q_p.mean(dim=-1, keepdim=True)
        if m_col is not None:
            dv = dv * m_col

        dv_rec = dv * c["g_rec"]
        g_wrec = torch.matmul(dv_rec.transpose(0, 1), self.h_filt) * inv_b
        rec_norm_sq = (self.W_rec * self.W_rec).sum(dim=-1, keepdim=True)
        homeo_rec = core_mod._ETA_HOMEO * (rec_norm_sq - self.rho_rec) * self.W_rec
        self.W_rec.add_(torch.clamp(g_wrec, -1.0, 1.0) - homeo_rec, alpha=self.lr)
        self.b_soma.add_(torch.clamp(dv.sum(dim=0) * inv_b, -1.0, 1.0), alpha=self.lr)

        da = (dv.unsqueeze(-1) * c["d_prime"]) * self.inv_sqrt_k
        da_gain = da * c["gain"]
        xf_b = self.x_filt[:, self.branch_idx]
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
    return (
        [labels[i, :tl].detach().cpu() for i, tl in enumerate(lens)],
        [scores[i, :tl].detach().cpu() for i, tl in enumerate(lens)],
    )


@torch.no_grad()
def _eval_chbmit_scores(net: ConfirmationDualTimescaleNet, x_pad: torch.Tensor, dev: torch.device, freeze_astro: bool = False) -> torch.Tensor:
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


def run_chbmit_probe(cohort: Dict[str, Any], seed: int, epochs: int, dev: torch.device, use_astro: bool, zero_base: bool) -> Dict[str, Any]:
    net = ConfirmationDualTimescaleNet(
        d_in=CHBMIT_FEATURE_DIM,
        d_hidden=360,
        d_out=2,
        num_branches=4,
        branch_fan_in=48,
        num_astrocytes=6,
        alpha_m=0.85,
        lr=0.02,
        use_astro=use_astro,
        zero_baseline_astro=zero_base,
        epsp_alpha=0.0,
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
        va_sc = _eval_chbmit_scores(net, va_x, dev)
        vy_l, vs_l = _slice_per_record(va_sc, va_y, va_lens)
        th = select_val_threshold(vy_l, vs_l)
        va_m = compute_seizure_event_metrics(vy_l, vs_l, threshold=th)
        if float(va_m["auprc"]) > best_val:
            best_val = float(va_m["auprc"])
            best_th = float(th)
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_sd is not None
    net.load_state_dict(best_sd)
    te_sc = _eval_chbmit_scores(net, te_x, dev, freeze_astro=False)
    ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
    te_m = compute_seizure_event_metrics(ty_l, ts_l, threshold=best_th)
    out: Dict[str, Any] = {
        "params": net.count_learnable_params(),
        "val_auprc": best_val,
        "test_auroc": float(te_m["auroc"]),
        "test_auprc": float(te_m["auprc"]),
        "test_event_f1": float(te_m["event_f1"]),
        "test_far_h": float(te_m["far_per_hour"]),
    }
    if use_astro:
        te_wo = _eval_chbmit_scores(net, te_x, dev, freeze_astro=True)
        wy_l, ws_l = _slice_per_record(te_wo, te_y, te_lens)
        wm = compute_seizure_event_metrics(wy_l, ws_l, threshold=best_th)
        out["wo_eval_ca_auprc"] = float(wm["auprc"])
        out["wo_eval_ca_far_h"] = float(wm["far_per_hour"])
    return out


@torch.no_grad()
def _eval_shd(net: ConfirmationDualTimescaleNet, x_all: torch.Tensor, y_all: torch.Tensor, dev: torch.device, freeze_astro: bool = False) -> Tuple[float, float]:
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


def run_shd_probe(
    ds: Dict[str, Any],
    seed: int,
    epochs: int,
    dev: torch.device,
    use_astro: bool,
    zero_base: bool,
    epsp_alpha: float,
    epsp_gain: float,
) -> Dict[str, Any]:
    net = ConfirmationDualTimescaleNet(
        d_in=SHD_NUM_CHANNELS,
        d_hidden=216,
        d_out=SHD_NUM_CLASSES,
        num_branches=4,
        branch_fan_in=64,
        num_astrocytes=6,
        alpha_m=0.85,
        lr=0.02,
        use_astro=use_astro,
        zero_baseline_astro=zero_base,
        epsp_alpha=epsp_alpha,
        epsp_gain=epsp_gain,
        use_dopamine_rpe=False,
        seed=seed,
    ).to(dev)
    tr_x, tr_y = ds["train_x"], ds["train_y"]
    va_x, va_y = ds["val_x"], ds["val_y"]
    te_x, te_y = ds["test_x"], ds["test_y"]
    n_tr, t_len = int(tr_x.shape[0]), int(tr_x.shape[1])
    t_start = t_len // 2
    batch_size = 128 if n_tr >= 128 else 32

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
        va_acc, _ = _eval_shd(net, va_x, va_y, dev)
        if va_acc > best_val:
            best_val = va_acc
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_sd is not None
    net.load_state_dict(best_sd)
    te_acc, te_f1 = _eval_shd(net, te_x, te_y, dev)
    out: Dict[str, Any] = {"params": net.count_learnable_params(), "val_acc": best_val, "test_acc": te_acc, "test_f1": te_f1}
    if use_astro:
        wo_acc, _ = _eval_shd(net, te_x, te_y, dev, freeze_astro=True)
        out["wo_eval_ca_test_acc"] = wo_acc
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Final Confirmation Probes (Zero-Baseline Astro + EPSP-before-Dendrite)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--shd_epochs", type=int, default=12)
    parser.add_argument("--chb_epochs", type=int, default=6)
    parser.add_argument("--shd_cache", type=str, default="/content/drive/MyDrive/tdan_datasets/shd")
    parser.add_argument("--chb_cache", type=str, default="/content/drive/MyDrive/tdan_datasets/chbmit")
    parser.add_argument("--out_dir", type=str, default="outputs/confirmation_probes")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Confirmation Probes] Device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)

    # Probe B: EPSP-before-Dendrite on SHD
    ds_shd = make_synthetic_shd_dataset(n_train=64, n_val=24, n_test=32, num_steps=20, seed=0) if args.synthetic else load_shd_dataset(cache_dir=args.shd_cache, num_steps=50)
    shd_res: Dict[str, List[Dict[str, Any]]] = {
        "ZeroBase_EPSP_SHD": [],
        "wo_Astro_EPSP_SHD": [],
    }
    print("\n=== [Probe B] SHD 700-Ch (~109k): EPSP-before-Dendrite (alpha=0.80, gain=4.0) ===", flush=True)
    for seed in args.seeds:
        r_zb = run_shd_probe(ds_shd, seed, args.shd_epochs, dev, use_astro=True, zero_base=True, epsp_alpha=0.80, epsp_gain=4.0)
        shd_res["ZeroBase_EPSP_SHD"].append(r_zb)
        print(f"  [seed {seed}] ZeroBase_EPSP_SHD : acc={r_zb['test_acc']:.4f} f1={r_zb['test_f1']:.4f} wo_EvalCa={r_zb['wo_eval_ca_test_acc']:.4f}", flush=True)
        r_wo = run_shd_probe(ds_shd, seed, args.shd_epochs, dev, use_astro=False, zero_base=True, epsp_alpha=0.80, epsp_gain=4.0)
        shd_res["wo_Astro_EPSP_SHD"].append(r_wo)
        print(f"  [seed {seed}] wo_Astro_EPSP_SHD : acc={r_wo['test_acc']:.4f} f1={r_wo['test_f1']:.4f}", flush=True)

    # Probe A: Zero-Baseline CICR Astrocyte on CHB-MIT
    cohort = make_synthetic_chbmit_cohort(seq_len=120, seed=0) if args.synthetic else load_chbmit_cohort(cache_dir=args.chb_cache)
    chb_res: Dict[str, List[Dict[str, Any]]] = {
        "ZeroBase_RPE_CHB": [],
    }
    print("\n=== [Probe A] CHB-MIT 65h EEG (~204k): Zero-Baseline CICR Astrocyte ===", flush=True)
    for seed in args.seeds:
        r_a = run_chbmit_probe(cohort, seed, args.chb_epochs, dev, use_astro=True, zero_base=True)
        chb_res["ZeroBase_RPE_CHB"].append(r_a)
        print(f"  [seed {seed}] ZeroBase_RPE_CHB  : AUROC={r_a['test_auroc']:.4f} AUPRC={r_a['test_auprc']:.4f} EvF1={r_a['test_event_f1']:.4f} FAR/h={r_a['test_far_h']:.2f} (wo_EvalCa AUPRC={r_a['wo_eval_ca_auprc']:.4f}, FAR={r_a['wo_eval_ca_far_h']:.2f})", flush=True)

    lines = [
        "# Confirmation Probes — Zero-Baseline CICR Astrocyte & EPSP-before-Dendrite",
        "",
        "## Probe B: SHD 700-Ch (ref Wave 2: `Tripartite 0.1217`, `FastRec_wo_Astro 0.1504`, `EPropRSNN 0.3699`)",
        "| Variant | Params | Test Acc (mean±std) | Macro-F1 (mean±std) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, runs in shd_res.items():
        am, asd = _mean_std([r["test_acc"] for r in runs])
        fm, fsd = _mean_std([r["test_f1"] for r in runs])
        lines.append(f"| `{k}` | {runs[0]['params']:,} | `{am:.4f} ± {asd:.4f}` | `{fm:.4f} ± {fsd:.4f}` |")

    lines += [
        "",
        "## Probe A: CHB-MIT 65h EEG (ref Wave 2: `Tripartite 0.9028/0.3008/0.2955/FAR 0.85`, `FastRec_wo_Astro 0.9097/0.3087/0.3049/FAR 0.91`)",
        "| Variant | Params | AUROC | AUPRC | Event F1 | FAR/h |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, runs in chb_res.items():
        rocm, _ = _mean_std([r["test_auroc"] for r in runs])
        prcm, _ = _mean_std([r["test_auprc"] for r in runs])
        f1m, _ = _mean_std([r["test_event_f1"] for r in runs])
        farm, _ = _mean_std([r["test_far_h"] for r in runs])
        lines.append(f"| `{k}` | {runs[0]['params']:,} | `{rocm:.4f}` | `{prcm:.4f}` | `{f1m:.4f}` | `{farm:.2f}` |")

    md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({"shd": shd_res, "chbmit": chb_res}, indent=2), encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
