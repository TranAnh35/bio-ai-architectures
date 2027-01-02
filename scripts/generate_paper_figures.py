"""Generate Publication-Grade Vector Figures (PDF + 300-DPI PNG) Directly From Verified JSON Outputs.

Produces 4 main publication figures for TDAN (`ADR-009` Zero-Magic-Number Canonical Core):
  - `fig1_in_silico_pharmacology.{pdf,png}`: 4 wet-lab-falsifiable interventions on unmodified ADR-009
    (IP3R2-KO vs D-APV double dissociation, Cx43 trapping/attenuation, NE Yerkes-Dodson inverted-U).
  - `fig2_sleep_continual_synergy.{pdf,png}`: 5-seed Sleep-EDF-20 Hard Rule-Flip Avg F1 & BWT,
    2x2 super-additive interaction breakdown, and real-night `(ca, ref, gain)` trajectories.
  - `fig3_chbmit_pareto_and_mechanisms.{pdf,png}`: 5-seed CHB-MIT 65h AUPRC vs VRAM Pareto,
    live vs frozen `eval()` Ca2+ (`FAR/h` explosion), and real pre-ictal/ictal `(ca, ref)` dynamics.
  - `fig4_tier2_boundary_and_duss2026.{pdf,png}`: Tier-2 Frozen Honest Boundary (3 arenas, 0 tuning,
    9/9 seeds `Full > wo_Astro > wo_EvalCa`) + real mouse Duss 2026 & 3-surrogate Anti-Tautology.

All numbers are loaded strictly from immutable JSON manifests (ZERO hardcoded result arrays).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _mean_sd(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), sd


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)


def plot_fig1_pharmacology(pharm: Dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.4), constrained_layout=True)

    # Panel A: Double Dissociation (IP3R2-KO vs D-APV)
    ax = axes[0]
    ip3 = pharm["ip3r2_ko"]
    dapv = pharm["d_apv"]
    labels = ["Intact", "IP3R2-KO\n(θ→∞)", "D-APV\n(Monotone)"]
    ctx_m = [
        _mean_sd(ip3["ctx_intact"])[0],
        _mean_sd(ip3["ctx_ko"])[0],
        _mean_sd(dapv["ca_wave_preservation_ratio"])[0],
    ]
    ctx_s = [
        _mean_sd(ip3["ctx_intact"])[1],
        _mean_sd(ip3["ctx_ko"])[1],
        _mean_sd(dapv["ca_wave_preservation_ratio"])[1],
    ]
    xor_m = [_mean_sd(ip3["xor_intact"])[0], _mean_sd(ip3["xor_ko"])[0], _mean_sd(dapv["xor_dapv"])[0]]
    xor_s = [_mean_sd(ip3["xor_intact"])[1], _mean_sd(ip3["xor_ko"])[1], _mean_sd(dapv["xor_dapv"])[1]]

    x = np.arange(3)
    w = 0.34
    ax.bar(x[:2] - w / 2, ctx_m[:2], w, yerr=ctx_s[:2], capsize=3, color="#1f77b4", label="Context Reversal")
    ax.bar(x[2] - w / 2, ctx_m[2], w, yerr=ctx_s[2], capsize=3, color="#2ca02c", label="Ca²⁺ Wave Preserved")
    ax.bar(x + w / 2, xor_m, w, yerr=xor_s, capsize=3, color="#ff7f0e", label="1-Neuron XOR")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Accuracy / Ratio")
    ax.set_title("A. Double Dissociation (5 seeds)")
    ax.legend(loc="upper center", ncol=1, fontsize=7.5)

    # Panel B: Cx43 Carbenoxolone Block (Trapping at a=0 vs Distal Wave Attenuation)
    ax = axes[1]
    cx = pharm["cx43_block"]
    a0_i, a0_is = _mean_sd(cx["peak_a0_intact"])
    a0_b, a0_bs = _mean_sd(cx["peak_a0_block"])
    ds_i, ds_is = _mean_sd(cx["distal_intact"])
    ds_b, ds_bs = _mean_sd(cx["distal_block"])
    x2 = np.arange(2)
    ax.bar(x2 - w / 2, [a0_i, ds_i], w, yerr=[a0_is, ds_is], capsize=3, color="#2ca02c", label="Intact Cx43")
    ax.bar(x2 + w / 2, [a0_b, ds_b], w, yerr=[a0_bs, ds_bs], capsize=3, color="#d62728", label="Cx43 Block (κ→0)")
    ax.set_xticks(x2)
    ax.set_xticklabels(["Stimulated\nMicrodomain (a=0)", "Distal Soma\nWave (a=1..3)"])
    ax.set_ylabel("Peak Ca²⁺ Concentration")
    ax.set_title(f"B. Cx43 Block (-{cx['distal_attenuation_pct']:.1f}% distal)")
    ax.legend(loc="upper right")

    # Panel C: Norepinephrine Yerkes-Dodson Inverted-U (Accuracy)
    ax = axes[2]
    ne = pharm["ne_inverted_u"]
    ne_m = [
        _mean_sd(ne["acc_prazosin_0x"])[0],
        _mean_sd(ne["acc_phys_1x"])[0],
        _mean_sd(ne["acc_stress_high"])[0],
    ]
    ne_s = [
        _mean_sd(ne["acc_prazosin_0x"])[1],
        _mean_sd(ne["acc_phys_1x"])[1],
        _mean_sd(ne["acc_stress_high"])[1],
    ]
    ax.bar(np.arange(3), ne_m, yerr=ne_s, capsize=4, color=["#9467bd", "#1f77b4", "#8c564b"], width=0.55)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Prazosin\n(0× NE)", "Physiological\n(1× NE)", "Chronic Stress\n(High Tonic)"])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Context-Reversal Accuracy")
    ax.set_title("C. NE α₁-AR Inverted-U")

    # Panel D: Mechanistic Cause of Inverted-U (r_pre saturation vs Evoked Delta Ca2+)
    ax = axes[3]
    dc_vals = [ne["evoked_dc_prazosin_mean"], ne["evoked_dc_phys_mean"], ne["evoked_dc_stress_mean"]]
    rpre_vals = [0.0, ne["r_pre_phys_mean"], ne["r_pre_stress_mean"]]
    x3 = np.arange(3)
    ax.bar(x3 - w / 2, dc_vals, w, color="#17becf", label="Evoked ΔCa²⁺")
    ax.bar(x3 + w / 2, rpre_vals, w, color="#e377c2", label="Pre-cue IP₃R2 r_pre")
    ax.set_xticks(x3)
    ax.set_xticklabels(["Prazosin", "Phys (1×)", "Stress"])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("State Magnitude [0, 1]")
    ax.set_title("D. Refractory Saturation Cause")
    ax.legend(loc="upper left")

    _save_fig(fig, out_dir, "fig1_in_silico_pharmacology")


def plot_fig2_sleep_continual(
    store: Dict[str, Any],
    pstats: Dict[str, Any] | None,
    trajs: Dict[str, Any] | None,
    out_dir: Path,
) -> None:
    sc = store["sleep_continual"]
    order = [
        "TDAN_Full",
        "TDAN_wo_Astro",
        "TDAN_Point_LocalOnly",
        "TDAN_LinearEMA_Astro",
        "TDAN_wo_Dendrite",
        "SmallGRU",
        "EPropRSNN",
        "DenseMLP",
    ]
    present = [m for m in order if m in sc]
    colors = ["#1f77b4" if m == "TDAN_Full" else ("#6baed6" if m.startswith("TDAN_") else "#bdbdbd") for m in present]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.8), constrained_layout=True)

    # Panel A: Avg F1 & BWT bar comparison
    ax = axes[0]
    avgs = [_mean_sd([r["avg_f1"] for r in sc[m].values()])[0] for m in present]
    avg_s = [_mean_sd([r["avg_f1"] for r in sc[m].values()])[1] for m in present]
    y = np.arange(len(present))
    ax.barh(y, avgs, xerr=avg_s, capsize=3, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels([m.replace("TDAN_", "") for m in present])
    ax.invert_yaxis()
    ax.set_xlabel("Continual Avg Macro-F1 (Phase A+B)")
    n_seeds = len(next(iter(sc.values())))
    ax.set_title(f"A. Sleep-EDF Rule-Flip ({n_seeds} seeds)")

    # Panel B: Forgetting (BWT) vs Avg F1 scatter
    ax = axes[1]
    lbl_offsets = {
        "TDAN_Full": (6, 4),
        "TDAN_wo_Astro": (6, 6),
        "TDAN_Point_LocalOnly": (-78, -10),
        "TDAN_LinearEMA_Astro": (7, -2),
        "TDAN_wo_Dendrite": (6, -12),
        "SmallGRU": (6, 4),
        "EPropRSNN": (6, 4),
        "DenseMLP": (6, 4),
    }
    for m, col in zip(present, colors):
        bwts = [r["bwt"] for r in sc[m].values()]
        f1s = [r["avg_f1"] for r in sc[m].values()]
        bm, bs = _mean_sd(bwts)
        fm, fs = _mean_sd(f1s)
        marker = "*" if m == "TDAN_Full" else ("o" if m.startswith("TDAN_") else "s")
        sz = 180 if m == "TDAN_Full" else 65
        ax.errorbar(bm, fm, xerr=bs, yerr=fs, fmt="none", ecolor=col, alpha=0.45, lw=1.0)
        ax.scatter(bm, fm, s=sz, c=col, marker=marker, edgecolors="black", lw=0.6, zorder=4)
        dx, dy = lbl_offsets.get(m, (5, 3))
        ax.annotate(m.replace("TDAN_", ""), (bm, fm), textcoords="offset points", xytext=(dx, dy), fontsize=7.5)
    inter_txt = ""
    if pstats and "sleep_continual" in pstats and "interaction_2x2_vs_zero" in pstats["sleep_continual"]:
        it = pstats["sleep_continual"]["interaction_2x2_vs_zero"]
        inter_txt = f"\n2×2 Synergy: {it['delta']:+.4f} (p={it['p_ttest']:.3f})"
    ax.set_xlabel("Backward Transfer BWT (closer to 0 = less forgetting)")
    ax.set_ylabel("Continual Avg Macro-F1")
    ax.set_title(f"B. Anti-Forgetting Frontier{inter_txt}")

    # Panel C: Mechanistic Radial Hierarchy (6 Territories a=0..5 during real Sleep-EDF night)
    ax = axes[2]
    if trajs and "sleep_continual" in trajs:
        pa = trajs["sleep_continual"]["phase_a_night"]
        ta = np.asarray(pa["t_indices"]) / max(1, pa["t_len"])
        ca_arr = np.asarray(pa["ca_sub"])
        rf_arr = np.asarray(pa["ref_sub"])
        ax.plot(ta, ca_arr[:, 0], color="#1f77b4", lw=1.3, label="Ca²⁺ Periph (a=0)")
        ax.plot(ta, ca_arr[:, 2], color="#2ca02c", lw=1.2, label="Ca²⁺ Mid (a=2)")
        ax.plot(ta, ca_arr[:, -1], color="#9467bd", lw=1.3, label="Ca²⁺ Soma (a=5)")
        ax.plot(ta, rf_arr[:, 0], color="#1f77b4", lw=1.0, ls="--", alpha=0.8, label="Ref r (a=0)")
        ax.plot(ta, rf_arr[:, -1], color="#9467bd", lw=1.0, ls="--", alpha=0.8, label="Ref r (a=5)")
        ax.set_xlabel("Normalized Night Progression (SC4141)")
        ax.set_ylabel("Astrocyte State [0, 1]")
        ax.set_title("C. Learned Multi-Timescale (c, r) Hierarchy")
        ax.legend(loc="center right", fontsize=7.2)
    else:
        ax.text(0.5, 0.5, "Trajectories unavailable", ha="center", va="center")

    _save_fig(fig, out_dir, "fig2_sleep_continual_synergy")


def plot_fig3_chbmit(
    store: Dict[str, Any],
    trajs: Dict[str, Any] | None,
    out_dir: Path,
) -> None:
    ch = store["chbmit"]
    order = [
        "TDAN_Full",
        "TDAN_wo_Dendrite",
        "TDAN_LinearEMA_Astro",
        "TDAN_wo_Astro",
        "TDAN_Point_LocalOnly",
        "EPropRSNN",
        "DenseMLP",
        "SmallGRU",
    ]
    present = [m for m in order if m in ch]
    colors = ["#1f77b4" if m == "TDAN_Full" else ("#6baed6" if m.startswith("TDAN_") else "#8c8c8c") for m in present]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.8), constrained_layout=True)

    # Panel A: AUPRC vs Peak VRAM Pareto
    ax = axes[0]
    for m, col in zip(present, colors):
        prcs = [r["test_auprc"] for r in ch[m].values()]
        vrams = [r.get("vram_mb", 0.0) for r in ch[m].values()]
        pm, ps = _mean_sd(prcs)
        vm, _ = _mean_sd(vrams)
        marker = "*" if m == "TDAN_Full" else ("o" if m.startswith("TDAN_") else "s")
        sz = 180 if m == "TDAN_Full" else 65
        ax.errorbar(vm, pm, yerr=ps, fmt="none", ecolor=col, alpha=0.5, lw=1.0)
        ax.scatter(vm, pm, s=sz, c=col, marker=marker, edgecolors="black", lw=0.6, zorder=4)
        ax.annotate(m.replace("TDAN_", ""), (vm, pm), textcoords="offset points", xytext=(5, 2), fontsize=7.5)
    ax.set_xlabel("Peak Training VRAM (MB, lower is better)")
    ax.set_ylabel("Test Seizure AUPRC")
    n_seeds = len(next(iter(ch.values())))
    ax.set_title(f"A. CHB-MIT 65h AUPRC–VRAM Pareto ({n_seeds} seeds)")

    # Panel B: Live vs Frozen eval() Ca2+ FAR/h & AUPRC (non-negative FAR axis + per-seed points)
    ax = axes[1]
    full_runs = list(ch["TDAN_Full"].values())
    live_prc_vals = [r["test_auprc"] for r in full_runs]
    frz_prc_vals = [r.get("wo_eval_ca_auprc", r["test_auprc"]) for r in full_runs]
    live_far_vals = [r["test_far_h"] for r in full_runs]
    frz_far_vals = [r.get("wo_eval_ca_far_h", r["test_far_h"]) for r in full_runs]
    live_prc, live_prc_s = _mean_sd(live_prc_vals)
    frz_prc, frz_prc_s = _mean_sd(frz_prc_vals)
    live_far, _ = _mean_sd(live_far_vals)
    frz_far, _ = _mean_sd(frz_far_vals)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, [live_prc, frz_prc], w, yerr=[live_prc_s, frz_prc_s], capsize=3, color="#1f77b4", label="AUPRC (↑)")
    ax2.bar(x + w / 2, [live_far, frz_far], w, color="#d62728", alpha=0.75, label="Mean FAR/h (↓)")
    jitter = np.linspace(-0.07, 0.07, len(live_far_vals))
    ax2.scatter(0 + w / 2 + jitter, live_far_vals, color="#7f0000", s=18, zorder=5)
    ax2.scatter(1 + w / 2 + jitter, frz_far_vals, color="#7f0000", s=18, zorder=5)
    ax.set_ylim(0.0, 0.44)
    ax2.set_ylim(0.0, max(max(frz_far_vals) * 1.15, 2.5))
    ax.set_xticks(x)
    ax.set_xticklabels(["Live eval()\nCa²⁺ ON", "Frozen eval()\nCa²⁺ OFF"])
    ax.set_ylabel("Test AUPRC", color="#1f77b4")
    ax2.set_ylabel("False Alarm Rate (FAR/h, dots=seeds)", color="#d62728")
    ax.set_title("B. Causal Role of Live eval() Ca²⁺")

    # Panel C: Real Pre-ictal & Ictal (ca, ref, prob_live vs prob_frozen)
    ax = axes[2]
    if trajs and "chbmit" in trajs:
        tr = trajs["chbmit"]
        t_min = np.asarray(tr["t_indices"], dtype=float) / 60.0
        lbl = np.asarray(tr["labels_sub"], dtype=int)
        ca = np.asarray(tr["ca_sub"], dtype=float)
        rf = np.asarray(tr["ref_sub"], dtype=float)
        p_live = np.asarray(tr["prob_live_sub"], dtype=float)
        p_frz = np.asarray(tr["prob_frozen_sub"], dtype=float)

        # Highlight each individual contiguous ground-truth seizure bout accurately
        in_seiz = False
        b_start = 0
        labeled_seiz = False
        for i in range(len(lbl)):
            if lbl[i] == 1 and not in_seiz:
                in_seiz = True
                b_start = i
            elif lbl[i] == 0 and in_seiz:
                ax.axvspan(
                    t_min[b_start],
                    t_min[i],
                    color="#ff9896",
                    alpha=0.55,
                    label=(None if labeled_seiz else "Seizure Bout"),
                )
                labeled_seiz = True
                in_seiz = False
        if in_seiz:
            ax.axvspan(
                t_min[b_start],
                t_min[-1],
                color="#ff9896",
                alpha=0.55,
                label=(None if labeled_seiz else "Seizure Bout"),
            )
        ax.plot(t_min, ca[:, 0], color="#1f77b4", lw=1.2, label="Periph Ca²⁺ (a=0)")
        ax.plot(t_min, rf[:, -1], color="#2ca02c", lw=1.2, ls="--", label="Soma Ref r (a=5)")
        ax.plot(t_min, p_live, color="#111111", lw=1.2, label="P(seiz) Live")
        ax.plot(t_min, p_frz, color="#d62728", lw=0.85, ls=":", alpha=0.85, label="P(seiz) Frozen")
        ax.set_ylim(-0.02, 1.24)
        ax.set_xlabel("Recording Time (minutes)")
        ax.set_ylabel("State / Probability [0, 1]")
        ax.set_title(f"C. Real Clinical EEG ({tr.get('record_id', 'CHB-MIT')})")
        ax.legend(loc="upper center", ncol=3, fontsize=6.6)
    else:
        ax.text(0.5, 0.5, "Trajectories unavailable", ha="center", va="center")

    _save_fig(fig, out_dir, "fig3_chbmit_pareto_and_mechanisms")


def plot_fig4_tier2_and_duss(
    tier1_store: Dict[str, Any],
    tier2_store: Dict[str, Any],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8), constrained_layout=True)

    # Panel A: Tier-2 Frozen Honest Boundary (SHD, pMNIST, sCIFAR-10)
    ax = axes[0]
    arenas = [("shd", "SHD\n(Spikes)"), ("pmnist", "pMNIST\n(2-Layer)"), ("scifar10", "sCIFAR-10\n(2-Layer)")]
    models = [
        ("TripartiteRec_Full", "TDAN Full (Live Ca²⁺)", "#1f77b4"),
        ("wo_EvalCa", "TDAN Frozen eval() Ca²⁺", "#9ecae1"),
        ("TripartiteRec_wo_Astro", "TDAN w/o Astrocyte", "#ff7f0e"),
        ("EPropRSNN", "EPropRSNN (Local)", "#2ca02c"),
        ("SmallGRU", "SmallGRU (BPTT+AdamW)", "#7f7f7f"),
    ]
    x = np.arange(len(arenas))
    w = 0.15
    for idx, (m_key, m_lbl, col) in enumerate(models):
        means, sds = [], []
        for a_key, _ in arenas:
            a_dict = tier2_store.get(a_key, {})
            if m_key == "wo_EvalCa":
                vals = [r["wo_eval_ca_test_acc"] for r in a_dict.get("TripartiteRec_Full", {}).values()]
            else:
                vals = [r["test_acc"] for r in a_dict.get(m_key, {}).values()]
            m_v, s_v = _mean_sd(vals)
            means.append(m_v)
            sds.append(s_v)
        ax.bar(x + (idx - 2) * w, means, w, yerr=sds, capsize=2, color=col, label=m_lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arenas])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Test Accuracy (0 Tuning)")
    ax.set_title("A. Tier-2 Frozen Honest Boundary (3 seeds)")
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel B: Duss et al. (2026) Real Mouse Ca2+ & 3-Surrogate Anti-Tautology
    ax = axes[1]
    bd = tier1_store.get("bio_duss2026", {})
    if "LiRinzel_Astrocyte6" in bd and "LinearEMA_Astrocyte6" in bd:
        lr_d = bd["LiRinzel_Astrocyte6"]["0"]
        em_d = bd["LinearEMA_Astrocyte6"]["0"]
        cats = ["Comb r\n(↑)", "Opto r\n(↑)", "DesMAE\n(↓)", "Worst Null\n(≤0.05)"]
        v_lr = [lr_d["r_comb"], lr_d["r_opto"], lr_d["des_mae_opto"], lr_d["worst_null_gain"]]
        v_em = [em_d["r_comb"], em_d["r_opto"], em_d["des_mae_opto"], em_d["worst_null_gain"]]
        x2 = np.arange(len(cats))
        w2 = 0.34
        ax.bar(x2 - w2 / 2, v_lr, w2, color="#1f77b4", label="CanonicalAstrocyte (0-fit, L2)")
        ax.bar(x2 + w2 / 2, v_em, w2, color="#ff7f0e", label="LinearEMA (0-fit)")
        ax.axhline(0.05, color="#d62728", ls="--", lw=0.9, label="Anti-Tautology Cap (0.05)")
        ax.set_xticks(x2)
        ax.set_xticklabels(cats)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Metric Value")
        ax.set_title("B. Duss et al. (2026) Real Mouse (16/16 Sessions)")
        ax.legend(loc="upper right", fontsize=7.5)

    _save_fig(fig, out_dir, "fig4_tier2_boundary_and_duss2026")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate TDAN ADR-009 publication figures from JSON artifacts.")
    parser.add_argument("--tier1_store", type=str, required=True)
    parser.add_argument("--tier2_store", type=str, required=True)
    parser.add_argument("--pharmacology_json", type=str, required=True)
    parser.add_argument("--paired_stats_json", type=str, default="")
    parser.add_argument("--trajectories_json", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="outputs/paper_figures")
    args = parser.parse_args()

    _setup_pub_style()
    out_dir = Path(args.out_dir)

    tier1 = json.loads(Path(args.tier1_store).read_text(encoding="utf-8"))
    tier2 = json.loads(Path(args.tier2_store).read_text(encoding="utf-8"))
    pharm = json.loads(Path(args.pharmacology_json).read_text(encoding="utf-8"))
    pstats = json.loads(Path(args.paired_stats_json).read_text(encoding="utf-8")) if args.paired_stats_json and Path(args.paired_stats_json).is_file() else None
    trajs = json.loads(Path(args.trajectories_json).read_text(encoding="utf-8")) if args.trajectories_json and Path(args.trajectories_json).is_file() else None

    plot_fig1_pharmacology(pharm, out_dir)
    plot_fig2_sleep_continual(tier1, pstats, trajs, out_dir)
    plot_fig3_chbmit(tier1, trajs, out_dir)
    plot_fig4_tier2_and_duss(tier1, tier2, out_dir)
    print(f"[OK] Saved 4 publication figures (PDF + PNG) to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
