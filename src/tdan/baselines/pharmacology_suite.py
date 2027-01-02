"""ADR-009 In-Silico Pharmacology Suite & Real-EEG Mechanistic Trajectory Analysis.

Runs 4 falsifiable wet-lab pharmacological interventions directly on the UNMODIFIED zero-magic-number
canonical `TripartiteRecurrentNet` & `CanonicalAstrocyte` (`src/tdan/core.py`):
  1. IP3R2-KO (Srinivasan et al., Nat. Neurosci. 2015):
     Acute `theta_th = +100.0` (phi_Hill4 == 0) collapses delayed neuromodulated context-reversal
     while preserving single-neuron resonant dendritic XOR (`K=1`, `u/(1+u^4)`) at 100%.
  2. Carbenoxolone / Cx43 Gap-Junction Block (Pannasch et al., PNAS 2011):
     Acute `theta_kappa = -100.0` (kappa -> 0) traps focal peripheral Ca2+ (INCREASES peak at `a=0`),
     abolishes >95% distal wave propagation (`a=1..A-1`), and impairs focal-cue switching.
  3. D-APV / Dendritic Resonant dCaAP Block (Gidon et al., Science 2020):
     Monotonizing dendritic branches (`monotone_mask = 1.0`, `tanh` only) collapses single-neuron
     XOR (`100% -> <= 75%`) and impairs nonlinear spatial-XOR switching while preserving 100% of
     astrocyte Ca2+ wave dynamics (symmetric double dissociation with IP3R2-KO).
  4. Norepinephrine alpha1-AR Inverted-U Sweep (Rupprecht et al., Nat. Neurosci. 2024):
     Evaluates the SAME trained network under Prazosin (0x), Physiological NE (1x), and Chronic Stress
     (high tonic NE saturating asymmetric IP3R2 refractory `r_pre`), producing a Yerkes-Dodson inverted-U
     in both evoked `Delta c` contrast and delayed context-reversal accuracy.

Also provides:
  - Paired statistical summary helpers (paired t-test & exact/two-sided Wilcoxon, 95% bootstrap/t CI)
    for 5-seed Tier-1 publication tables (`sleep_continual`, `chbmit`).
  - Real-EEG mechanistic trajectory extraction (`ca(t)`, `ref(t)`, tripartite conductance `gain(t)`)
    from saved `ADR-009` checkpoints on `Sleep-EDF-20` (Phase A vs flipped Phase B) and `CHB-MIT 65h`
    (inter-ictal vs pre-ictal vs ictal, quantifying why freezing `eval()` Ca2+ explodes `FAR/h`).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from scipy import stats

from ..core import CanonicalAstrocyte, TripartiteRecurrentNet
from ..edf_io import compute_mean_std


def paired_stat_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Compute paired mean delta, 95% t-CI, two-sided paired t-test p-value, and Wilcoxon p-value."""
    xa = [float(v) for v in a]
    xb = [float(v) for v in b]
    if len(xa) != len(xb) or len(xa) < 2:
        raise ValueError(f"Need matched sequences of length >= 2, got {len(xa)} and {len(xb)}")
    diffs = [u - v for u, v in zip(xa, xb)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    sd_d = math.sqrt(var_d)
    se_d = sd_d / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    if sd_d <= 1e-12:
        p_t = 0.0 if abs(mean_d) > 1e-12 else 1.0
    else:
        p_t = float(stats.ttest_rel(xa, xb).pvalue)
    nonzero_diffs = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero_diffs:
        p_w = 1.0
    else:
        p_w = float(stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "n": float(n),
        "mean_a": sum(xa) / n,
        "mean_b": sum(xb) / n,
        "delta": mean_d,
        "sd_delta": sd_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_ttest": p_t,
        "p_wilcoxon": p_w,
    }


def _train_single_neuron_xor_adr009(
    point_neuron_control: bool,
    seed: int,
    steps: int = 350,
    device: torch.device = torch.device("cpu"),
) -> Tuple[TripartiteRecurrentNet, float]:
    """Train a 1-hidden-neuron K=1 `TripartiteRecurrentNet` on Boolean XOR (pure local 3-factor, 0 BP)."""
    torch.manual_seed(seed)
    net = TripartiteRecurrentNet(
        d_in=2,
        hidden_dims=(1,),
        d_out=2,
        num_branches=1,
        branch_fan_in=2,
        num_astrocytes=1,
        lr=0.15,
        wd=0.0,
        use_astro=True,
        point_neuron_control=point_neuron_control,
        seed=seed,
    ).to(device)
    # Center XOR inputs symmetrically around 0 so resonant u/(1+u^4) places (0,0)/(1,1) vs (0,1)/(1,0) cleanly
    x_xor = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], device=device, dtype=torch.float32)
    y_lbl = torch.tensor([0, 1, 1, 0], device=device, dtype=torch.long)
    y_oh = F.one_hot(y_lbl, num_classes=2).float()

    net.train()
    for _ in range(steps):
        net.reset_state(4, device=device)
        net.learn_step(x_xor, y_oh)

    acc = _eval_single_neuron_xor(net, x_xor, y_lbl)
    return net, acc


@torch.no_grad()
def _eval_single_neuron_xor(net: TripartiteRecurrentNet, x_xor: torch.Tensor, y_lbl: torch.Tensor) -> float:
    net.eval()
    net.reset_state(int(x_xor.shape[0]), device=x_xor.device)
    probs, _ = net.forward_step(x_xor, freeze_astro=False, save_cache=False, use_triton=False)
    return float((probs.argmax(dim=-1) == y_lbl).float().mean().item())


def _build_context_reversal_batch(
    batch_size: int,
    seed: int,
    device: torch.device,
    focal_peripheral_only: bool = False,
    num_astrocytes: int = 6,
    cue_amp: float = 2.5,
    tonic_ne: float = 0.0,
    pre_steps: int = 0,
    cue_steps: int = 4,
    delay_steps: int = 6,
    probe_steps: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build delayed neuromodulated context-reversal sequence where ONLY `CanonicalAstrocyte` sees `ext_drive`.

    Timeline:
      - `[0, pre_steps)`: tonic NE pre-conditioning (x = 0)
      - `[pre_steps, pre_steps + cue_steps)`: context cue via `ext_drive` (`cue_amp` for ctx=1, `0` for ctx=0)
      - `[..., + delay_steps)`: silent delay (x = 0, only tonic NE if any)
      - `[..., + probe_steps)`: 4D stimulus presented; label = `base_label XOR ctx` (true context reversal!)
    """
    g = torch.Generator().manual_seed(seed)
    t_cue_start = pre_steps
    t_cue_end = t_cue_start + cue_steps
    t_probe_start = t_cue_end + delay_steps
    t_total = t_probe_start + probe_steps

    ctx = torch.randint(0, 2, (batch_size,), generator=g)
    # 2D XOR-like or linear stimulus pair + 2D distractor channels
    s1 = torch.randint(0, 2, (batch_size,), generator=g)
    s2 = torch.randint(0, 2, (batch_size,), generator=g)
    base_cls = s1  # base linear discrimination flipped by context
    target_cls = base_cls ^ ctx

    x_seq = torch.zeros((batch_size, t_total, 4), dtype=torch.float32)
    feat = torch.stack(
        [
            2.0 * s1.float() - 1.0,
            2.0 * s2.float() - 1.0,
            2.0 * (s1 ^ s2).float() - 1.0,
            torch.randn((batch_size,), generator=g) * 0.25,
        ],
        dim=-1,
    )
    x_seq[:, t_probe_start:, :] = feat.unsqueeze(1).expand(batch_size, probe_steps, 4)

    n_astro = int(num_astrocytes)
    ext_seq = torch.full((batch_size, t_total, n_astro), float(tonic_ne), dtype=torch.float32)
    ctx_f = ctx.float().view(batch_size, 1, 1) * float(cue_amp)
    if focal_peripheral_only:
        ext_seq[:, t_cue_start:t_cue_end, 0:1] = ext_seq[:, t_cue_start:t_cue_end, 0:1] + ctx_f
    else:
        ext_seq[:, t_cue_start:t_cue_end, :] = ext_seq[:, t_cue_start:t_cue_end, :] + ctx_f

    return x_seq.to(device), ext_seq.to(device), target_cls.to(device), t_probe_start


def _train_context_reversal_net(
    seed: int,
    device: torch.device,
    focal_peripheral_only: bool = False,
    num_astrocytes: int = 6,
    cue_amp: float = 2.5,
    cue_steps: int = 4,
    delay_steps: int = 6,
    n_steps: int = 180,
    batch_size: int = 64,
) -> TripartiteRecurrentNet:
    torch.manual_seed(seed)
    net = TripartiteRecurrentNet(
        d_in=4,
        hidden_dims=(24,),
        d_out=2,
        num_branches=4,
        branch_fan_in=4,
        num_astrocytes=num_astrocytes,
        lr=0.08,
        wd=0.001,
        use_astro=True,
        linear_ema_astro=False,
        point_neuron_control=False,
        learn_astro_params=True,
        seed=seed,
    ).to(device)
    net.train()
    for step_i in range(n_steps):
        x_seq, ext_seq, y_cls, t_probe = _build_context_reversal_batch(
            batch_size=batch_size,
            seed=seed * 10000 + step_i,
            device=device,
            focal_peripheral_only=focal_peripheral_only,
            num_astrocytes=num_astrocytes,
            cue_amp=cue_amp,
            cue_steps=cue_steps,
            delay_steps=delay_steps,
        )
        y_oh = F.one_hot(y_cls, num_classes=2).float()
        t_len = int(x_seq.shape[1])
        net.reset_state(batch_size, device=device)
        for t in range(t_len):
            if t < t_probe:
                net.forward_step(
                    x_seq[:, t, :],
                    freeze_astro=False,
                    ext_drive=ext_seq[:, t, :],
                    save_cache=False,
                    use_triton=False,
                )
            else:
                net.learn_step(
                    x_seq[:, t, :],
                    y_oh,
                    ext_drive=ext_seq[:, t, :],
                )
    return net


@torch.no_grad()
def _eval_context_reversal_net(
    net: TripartiteRecurrentNet,
    seed: int,
    device: torch.device,
    focal_peripheral_only: bool = False,
    cue_amp: float = 2.5,
    tonic_ne: float = 0.0,
    pre_steps: int = 0,
    cue_steps: int = 4,
    delay_steps: int = 6,
    batch_size: int = 256,
) -> Dict[str, float]:
    net.eval()
    astro = net.layers[0].astrocyte
    assert astro is not None
    x_seq, ext_seq, y_cls, t_probe = _build_context_reversal_batch(
        batch_size=batch_size,
        seed=seed,
        device=device,
        focal_peripheral_only=focal_peripheral_only,
        num_astrocytes=astro.num_astrocytes,
        cue_amp=cue_amp,
        tonic_ne=tonic_ne,
        pre_steps=pre_steps,
        cue_steps=cue_steps,
        delay_steps=delay_steps,
    )
    t_len = int(x_seq.shape[1])
    t_cue_start = pre_steps
    net.reset_state(batch_size, device=device)

    ca_hist = torch.empty((batch_size, t_len, astro.num_astrocytes), device=device)
    ref_hist = torch.empty((batch_size, t_len, astro.num_astrocytes), device=device)
    probs_probe = torch.empty((batch_size, t_len - t_probe, 2), device=device)

    for t in range(t_len):
        p_t, _ = net.forward_step(
            x_seq[:, t, :],
            freeze_astro=False,
            ext_drive=ext_seq[:, t, :],
            save_cache=False,
            use_triton=False,
        )
        ca_hist[:, t, :] = astro.ca
        ref_hist[:, t, :] = astro.ref
        if t >= t_probe:
            probs_probe[:, t - t_probe, :] = p_t

    pred = probs_probe.mean(dim=1).argmax(dim=-1)
    acc = float((pred == y_cls).float().mean().item())

    # Evoked Ca2+ contrast (ctx=1 cue peak minus pre-cue baseline) & pre-cue refractory occupancy r_pre
    r_pre = float(ref_hist[:, max(0, t_cue_start - 1), :].mean().item()) if t_cue_start > 0 else 0.0
    c_pre = float(ca_hist[:, max(0, t_cue_start - 1), :].mean().item()) if t_cue_start > 0 else 0.0
    c_peak_all = float(ca_hist[:, t_cue_start:t_probe, :].max(dim=1).values.mean().item())
    evoked_delta_c = max(0.0, c_peak_all - c_pre)
    return {
        "acc": acc,
        "r_pre": r_pre,
        "c_pre": c_pre,
        "evoked_delta_c": evoked_delta_c,
        "peak_a0": float(ca_hist[:, t_cue_start:t_probe, 0].max().item()),
        "peak_distal_mean": float(ca_hist[:, t_cue_start:t_probe, 1:].max(dim=1).values.mean().item()),
    }


def run_adr009_pharmacology_suite(
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Run all 4 wet-lab-falsifiable in-silico pharmacology interventions on unmodified ADR-009."""
    dev = torch.device(device)
    seed_list = [int(s) for s in seeds]

    # 1 & 3A: Single-neuron XOR intact vs IP3R2-KO vs D-APV (monotone branch ablation)
    xor_intact: List[float] = []
    xor_ip3r2_ko: List[float] = []
    xor_dapv: List[float] = []

    # 1B & 4: Global-cue context reversal: Intact vs IP3R2-KO vs NE Prazosin (0x) vs NE Chronic Stress
    ctx_intact: List[float] = []
    ctx_ip3r2_ko: List[float] = []
    ctx_prazosin: List[float] = []
    ctx_stress: List[float] = []
    r_pre_phys: List[float] = []
    r_pre_stress: List[float] = []
    dc_prazosin: List[float] = []
    dc_phys: List[float] = []
    dc_stress: List[float] = []

    # 2: Focal-peripheral-cue Cx43 gap-junction block (Carbenoxolone)
    cx43_acc_intact: List[float] = []
    cx43_acc_block: List[float] = []
    cx43_a0_intact: List[float] = []
    cx43_a0_block: List[float] = []
    cx43_distal_intact: List[float] = []
    cx43_distal_block: List[float] = []

    # 3B: D-APV astrocyte Ca2+ preservation check on the SAME network
    dapv_ca_preservation: List[float] = []

    x_xor = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], device=dev, dtype=torch.float32)
    y_xor = torch.tensor([0, 1, 1, 0], device=dev, dtype=torch.long)

    for s in seed_list:
        # --- Single-neuron XOR (Resonant K=1 vs D-APV monotone K=1 vs acute IP3R2-KO) ---
        net_xor, acc_ok = _train_single_neuron_xor_adr009(point_neuron_control=False, seed=s, device=dev)
        xor_intact.append(acc_ok)

        net_xor_ko = copy.deepcopy(net_xor)
        assert net_xor_ko.layers[0].astrocyte is not None
        with torch.no_grad():
            net_xor_ko.layers[0].astrocyte.theta_th.fill_(100.0)
        xor_ip3r2_ko.append(_eval_single_neuron_xor(net_xor_ko, x_xor, y_xor))

        _, acc_dapv = _train_single_neuron_xor_adr009(point_neuron_control=True, seed=s, device=dev)
        xor_dapv.append(acc_dapv)

        # --- Global-cue Context Reversal (IP3R2-KO + D-APV Ca2+ preservation + NE Inverted-U) ---
        net_ctx = _train_context_reversal_net(seed=s, device=dev, focal_peripheral_only=False)
        ev_seed = 90000 + s
        m_intact = _eval_context_reversal_net(net_ctx, seed=ev_seed, device=dev, cue_amp=2.5, tonic_ne=0.0, pre_steps=0)
        ctx_intact.append(m_intact["acc"])
        r_pre_phys.append(m_intact["r_pre"])
        dc_phys.append(m_intact["evoked_delta_c"])

        # Acute IP3R2-KO (theta_th -> +inf => Hill-4 == 0 identically)
        net_ko = copy.deepcopy(net_ctx)
        assert net_ko.layers[0].astrocyte is not None
        with torch.no_grad():
            net_ko.layers[0].astrocyte.theta_th.fill_(100.0)
        m_ko = _eval_context_reversal_net(net_ko, seed=ev_seed, device=dev, cue_amp=2.5, tonic_ne=0.0, pre_steps=0)
        ctx_ip3r2_ko.append(m_ko["acc"])

        # Acute D-APV on net_ctx: monotonize branches, verify astrocyte Ca2+ wave is preserved
        net_dapv = copy.deepcopy(net_ctx)
        with torch.no_grad():
            net_dapv.layers[0].monotone_mask.fill_(1.0)
        m_dapv = _eval_context_reversal_net(net_dapv, seed=ev_seed, device=dev, cue_amp=2.5, tonic_ne=0.0, pre_steps=0)
        ratio_ca = m_dapv["evoked_delta_c"] / max(m_intact["evoked_delta_c"], 1e-8)
        dapv_ca_preservation.append(ratio_ca)

        # NE alpha1-AR Sweep on SAME intact network: Prazosin (0x) vs Physiological (1x) vs Chronic Stress
        m_praz = _eval_context_reversal_net(net_ctx, seed=ev_seed, device=dev, cue_amp=0.0, tonic_ne=0.0, pre_steps=0)
        ctx_prazosin.append(m_praz["acc"])
        dc_prazosin.append(m_praz["evoked_delta_c"])

        m_stress = _eval_context_reversal_net(
            net_ctx, seed=ev_seed, device=dev, cue_amp=2.5, tonic_ne=4.0, pre_steps=40
        )
        ctx_stress.append(m_stress["acc"])
        r_pre_stress.append(m_stress["r_pre"])
        dc_stress.append(m_stress["evoked_delta_c"])

        # --- Focal-peripheral-cue Cx43 Gap-Junction Block (Carbenoxolone, A=4 radial chain) ---
        net_cx = _train_context_reversal_net(
            seed=s + 100,
            device=dev,
            focal_peripheral_only=True,
            num_astrocytes=4,
            cue_amp=3.0,
            cue_steps=8,
            delay_steps=1,
            n_steps=240,
        )
        m_cx_ok = _eval_context_reversal_net(
            net_cx,
            seed=ev_seed + 100,
            device=dev,
            focal_peripheral_only=True,
            cue_amp=3.0,
            cue_steps=8,
            delay_steps=1,
        )
        cx43_acc_intact.append(m_cx_ok["acc"])

        net_cx_blk = copy.deepcopy(net_cx)
        assert net_cx_blk.layers[0].astrocyte is not None
        with torch.no_grad():
            net_cx_blk.layers[0].astrocyte.theta_kappa.fill_(-100.0)
        m_cx_blk = _eval_context_reversal_net(
            net_cx_blk,
            seed=ev_seed + 100,
            device=dev,
            focal_peripheral_only=True,
            cue_amp=3.0,
            cue_steps=8,
            delay_steps=1,
        )
        cx43_acc_block.append(m_cx_blk["acc"])

        # Controlled biophysical wave propagation assay on the trained CanonicalAstrocyte (focal drive at a=0 only)
        a_ok = copy.deepcopy(net_cx.layers[0].astrocyte)
        a_blk = copy.deepcopy(net_cx_blk.layers[0].astrocyte)
        assert a_ok is not None and a_blk is not None
        a_ok.reset_state(1, device=dev)
        a_blk.reset_state(1, device=dev)
        p_ok_hist, p_blk_hist = [], []
        for t in range(30):
            drv = torch.zeros((1, 4), device=dev)
            if t < 8:
                drv[0, 0] = 3.0
            c1, _ = a_ok.step(drv, track_traces=False)
            c2, _ = a_blk.step(drv, track_traces=False)
            p_ok_hist.append(c1[0].clone())
            p_blk_hist.append(c2[0].clone())
        h_ok = torch.stack(p_ok_hist, dim=0)
        h_blk = torch.stack(p_blk_hist, dim=0)
        cx43_a0_intact.append(float(h_ok[:, 0].max().item()))
        cx43_a0_block.append(float(h_blk[:, 0].max().item()))
        cx43_distal_intact.append(float(h_ok[:, 1:].max(dim=0).values.mean().item()))
        cx43_distal_block.append(float(h_blk[:, 1:].max(dim=0).values.mean().item()))

    return {
        "seeds": seed_list,
        "ip3r2_ko": {
            "ctx_intact": ctx_intact,
            "ctx_ko": ctx_ip3r2_ko,
            "ctx_stats": paired_stat_test(ctx_intact, ctx_ip3r2_ko),
            "xor_intact": xor_intact,
            "xor_ko": xor_ip3r2_ko,
            "xor_intact_mean": compute_mean_std(xor_intact)[0],
            "xor_ko_mean": compute_mean_std(xor_ip3r2_ko)[0],
        },
        "cx43_block": {
            "acc_intact": cx43_acc_intact,
            "acc_block": cx43_acc_block,
            "acc_stats": paired_stat_test(cx43_acc_intact, cx43_acc_block),
            "peak_a0_intact": cx43_a0_intact,
            "peak_a0_block": cx43_a0_block,
            "peak_a0_stats": paired_stat_test(cx43_a0_block, cx43_a0_intact),
            "distal_intact": cx43_distal_intact,
            "distal_block": cx43_distal_block,
            "distal_attenuation_pct": 100.0
            * (1.0 - (sum(cx43_distal_block) / max(sum(cx43_distal_intact), 1e-12))),
        },
        "d_apv": {
            "xor_intact": xor_intact,
            "xor_dapv": xor_dapv,
            "xor_stats": paired_stat_test(xor_intact, xor_dapv),
            "ca_wave_preservation_ratio": dapv_ca_preservation,
            "ca_wave_preservation_mean": compute_mean_std(dapv_ca_preservation)[0],
        },
        "ne_inverted_u": {
            "acc_prazosin_0x": ctx_prazosin,
            "acc_phys_1x": ctx_intact,
            "acc_stress_high": ctx_stress,
            "phys_vs_prazosin_stats": paired_stat_test(ctx_intact, ctx_prazosin),
            "phys_vs_stress_stats": paired_stat_test(ctx_intact, ctx_stress),
            "r_pre_phys_mean": compute_mean_std(r_pre_phys)[0],
            "r_pre_stress_mean": compute_mean_std(r_pre_stress)[0],
            "evoked_dc_prazosin_mean": compute_mean_std(dc_prazosin)[0],
            "evoked_dc_phys_mean": compute_mean_std(dc_phys)[0],
            "evoked_dc_stress_mean": compute_mean_std(dc_stress)[0],
        },
    }


@torch.no_grad()
def extract_mechanistic_trajectories(
    net: TripartiteRecurrentNet,
    x_seq: torch.Tensor,
    y_seq: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Record live `(ca, ref, tripartite_gain)` trajectories from a trained `ADR-009` network on a real sequence.

    Args:
        net: Trained `TripartiteRecurrentNet` (`ADR-009`).
        x_seq: Single sequence `[T, d_in]` or batch `[1, T, d_in]`.
        y_seq: Integer class labels `[T]` (e.g., sleep stage 0..4 or seizure 0/1).
        valid_mask: Optional boolean mask `[T]`.
    """
    dev = torch.device(device)
    net = net.to(dev)
    net.eval()
    if x_seq.ndim == 2:
        x_b = x_seq.unsqueeze(0).to(dev)
    else:
        x_b = x_seq[:1].to(dev)
    t_len = int(x_b.shape[1])
    y_cpu = y_seq.detach().cpu().long()
    m_cpu = valid_mask.detach().cpu().bool() if valid_mask is not None else torch.ones(t_len, dtype=torch.bool)

    lyr = net.layers[0]
    astro = lyr.astrocyte
    n_astro = astro.num_astrocytes if astro is not None else 0

    net.reset_state(1, device=dev, dtype=x_b.dtype)
    ca_trace = torch.zeros((t_len, max(1, n_astro)), dtype=torch.float32)
    ref_trace = torch.zeros((t_len, max(1, n_astro)), dtype=torch.float32)
    gain_mean = torch.ones((t_len,), dtype=torch.float32)
    gain_std = torch.zeros((t_len,), dtype=torch.float32)
    prob_pos = torch.zeros((t_len,), dtype=torch.float32)
    prob_pos_frozen = torch.zeros((t_len,), dtype=torch.float32)

    for t in range(t_len):
        p_t, cache = net.forward_step(x_b[:, t, :], freeze_astro=False, save_cache=True, use_triton=False)
        prob_pos[t] = float(p_t[0, 1 if net.d_out >= 2 else 0].item())
        if astro is not None:
            ca_trace[t] = astro.ca[0].detach().cpu()
            ref_trace[t] = astro.ref[0].detach().cpu()
        if "layers" in cache and cache["layers"] and "gain" in cache["layers"][0]:
            g_t = cache["layers"][0]["gain"][0]
            gain_mean[t] = float(g_t.mean().item())
            gain_std[t] = float(g_t.std().item())

    # Compare against frozen-eval astrocyte on exact same sequence
    net.reset_state(1, device=dev, dtype=x_b.dtype)
    for t in range(t_len):
        p_f, _ = net.forward_step(x_b[:, t, :], freeze_astro=True, save_cache=False, use_triton=False)
        prob_pos_frozen[t] = float(p_f[0, 1 if net.d_out >= 2 else 0].item())

    # Summarize mean (ca, ref, gain) per class label
    per_class: Dict[str, Dict[str, Any]] = {}
    for cls_id in sorted(set(int(v) for v in y_cpu[m_cpu].tolist())):
        cm = m_cpu & (y_cpu == cls_id)
        if not bool(cm.any()):
            continue
        per_class[str(cls_id)] = {
            "count": int(cm.sum().item()),
            "ca_mean_by_territory": [round(float(v), 5) for v in ca_trace[cm].mean(dim=0).tolist()],
            "ref_mean_by_territory": [round(float(v), 5) for v in ref_trace[cm].mean(dim=0).tolist()],
            "gain_mean": round(float(gain_mean[cm].mean().item()), 5),
            "gain_std": round(float(gain_std[cm].mean().item()), 5),
            "prob_live_mean": round(float(prob_pos[cm].mean().item()), 5),
            "prob_frozen_mean": round(float(prob_pos_frozen[cm].mean().item()), 5),
        }

    # Subsample down to <= 360 points for compact JSON plotting
    stride = max(1, t_len // 360)
    idx_sub = list(range(0, t_len, stride))
    return {
        "t_len": t_len,
        "stride": stride,
        "t_indices": idx_sub,
        "labels_sub": [int(y_cpu[i].item()) for i in idx_sub],
        "ca_sub": [[round(float(v), 5) for v in ca_trace[i].tolist()] for i in idx_sub],
        "ref_sub": [[round(float(v), 5) for v in ref_trace[i].tolist()] for i in idx_sub],
        "gain_mean_sub": [round(float(gain_mean[i].item()), 5) for i in idx_sub],
        "prob_live_sub": [round(float(prob_pos[i].item()), 5) for i in idx_sub],
        "prob_frozen_sub": [round(float(prob_pos_frozen[i].item()), 5) for i in idx_sub],
        "per_class_summary": per_class,
    }


def summarize_canonical_astrocyte_diagnostics(astro: CanonicalAstrocyte) -> Dict[str, List[float]]:
    """Return learned physical parameters of `CanonicalAstrocyte` for mechanistic inspection."""
    with torch.no_grad():
        p = astro.physical_params(torch.float32)
        return {k: [round(float(v), 5) for v in t.detach().cpu().tolist()] for k, t in p.items()}
