"""Unified Direction-1 Benchmark for `src.tdan.core.TripartiteRecurrentNet`.

Evaluates the single consolidated `TripartiteRecurrentNet` (100% local O(1)-VRAM, zero BPTT,
zero AdamW) on all three flagship arenas:
  1. CHB-MIT 65h Real EEG (~204k params, T=3600): zero-baseline CICR + Online-Prior Dopamine RPE.
  2. SHD 700-Ch Spiking Audio (~109k params, T=50): EPSP-before-Dendrite (alpha=0.80, gain=4.0).
  3. Permuted Row-Sequential MNIST (~158k params, T=28, fair supervision t>=14).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.chbmit_benchmark import (  # noqa: E402
    CHBMIT_FEATURE_DIM,
    compute_seizure_event_metrics,
    load_chbmit_cohort,
    make_synthetic_chbmit_cohort,
    select_val_threshold,
)
from src.tdan.continual_and_ecg import macro_f1_score  # noqa: E402
from src.tdan.core import TripartiteRecurrentNet  # noqa: E402
from src.tdan.pmnist_benchmark import load_pmnist_dataset  # noqa: E402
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
def _eval_seq_cls(net: TripartiteRecurrentNet, x_all: torch.Tensor, y_all: torch.Tensor, n_cls: int, dev: torch.device, freeze_astro: bool = False) -> Tuple[float, float]:
    net.eval()
    t_len = int(x_all.shape[1])
    t_start = t_len // 2
    preds = []
    for s in range(0, len(x_all), 256):
        xb = x_all[s : s + 256].to(dev)
        bsz = xb.shape[0]
        net.reset_state(bsz, dev, xb.dtype)
        acc = torch.zeros((bsz, n_cls), device=dev)
        for t in range(t_len):
            p_t, _ = net.forward_step(xb[:, t, :], freeze_astro=freeze_astro)
            if t >= t_start:
                acc.add_(p_t)
        preds.append(acc.argmax(dim=-1))
    p = torch.cat(preds)
    yt = y_all.to(dev)
    return float((p == yt).float().mean()), float(macro_f1_score(yt, p, num_classes=n_cls))


def run_seq_cls(
    ds: Dict[str, Any],
    d_in: int,
    d_hidden: int,
    d_out: int,
    branch_fan_in: int,
    epsp_alpha: float,
    epsp_gain: float,
    seed: int,
    epochs: int,
    batch_size: int,
    dev: torch.device,
    use_astro: bool = True,
) -> Dict[str, Any]:
    net = TripartiteRecurrentNet(
        d_in=d_in,
        d_hidden=d_hidden,
        d_out=d_out,
        num_branches=4,
        branch_fan_in=branch_fan_in,
        num_astrocytes=6,
        alpha_m=0.85,
        lr=0.02,
        use_astro=use_astro,
        zero_baseline_astro=True,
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
    bsz = min(batch_size, n_tr)

    best_val = -1.0
    best_sd = None
    for ep in range(epochs):
        net.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s in range(0, n_tr - bsz + 1, bsz):
            idx = perm[s : s + bsz]
            xb = tr_x[idx].to(dev)
            yb = tr_y[idx].to(dev)
            y_oh = F.one_hot(yb, num_classes=d_out).float()
            net.reset_state(bsz, dev, xb.dtype)
            for t in range(t_len):
                if t < t_start:
                    net.forward_step(xb[:, t, :])
                else:
                    net.learn_step(xb[:, t, :], y_oh)
        va_acc, _ = _eval_seq_cls(net, va_x, va_y, d_out, dev)
        if va_acc > best_val:
            best_val = va_acc
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert best_sd is not None
    net.load_state_dict(best_sd)
    te_acc, te_f1 = _eval_seq_cls(net, te_x, te_y, d_out, dev)
    out: Dict[str, Any] = {"params": net.count_learnable_params(), "val_acc": best_val, "test_acc": te_acc, "test_f1": te_f1}
    if use_astro:
        wo_acc, _ = _eval_seq_cls(net, te_x, te_y, d_out, dev, freeze_astro=True)
        out["wo_eval_ca_test_acc"] = wo_acc
    return out


@torch.no_grad()
def _eval_chbmit_scores(net: TripartiteRecurrentNet, x_pad: torch.Tensor, dev: torch.device, freeze_astro: bool = False) -> torch.Tensor:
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


def run_chbmit(cohort: Dict[str, Any], seed: int, epochs: int, dev: torch.device, use_astro: bool = True) -> Dict[str, Any]:
    net = TripartiteRecurrentNet(
        d_in=CHBMIT_FEATURE_DIM,
        d_hidden=360,
        d_out=2,
        num_branches=4,
        branch_fan_in=48,
        num_astrocytes=6,
        alpha_m=0.85,
        lr=0.02,
        use_astro=use_astro,
        zero_baseline_astro=True,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified Direction-1 TripartiteRecurrentNet Benchmark")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--pmnist_epochs", type=int, default=6)
    parser.add_argument("--shd_epochs", type=int, default=12)
    parser.add_argument("--chb_epochs", type=int, default=6)
    parser.add_argument("--pmnist_cache", type=str, default="/content/tdan_datasets/pmnist")
    parser.add_argument("--shd_cache", type=str, default="/content/tdan_datasets/shd")
    parser.add_argument("--chb_cache", type=str, default="/content/tdan_datasets/chbmit")
    parser.add_argument("--out_dir", type=str, default="outputs/direction1_benchmark")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Direction-1 Benchmark] Device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)

    # 1. pMNIST (t>=14 fair supervision, ~158k params)
    if args.synthetic:
        g_syn = torch.Generator().manual_seed(0)
        ds_pm = {
            "train_x": torch.randn((128, 28, 28), generator=g_syn),
            "train_y": torch.randint(0, 10, (128,), generator=g_syn),
            "val_x": torch.randn((32, 28, 28), generator=g_syn),
            "val_y": torch.randint(0, 10, (32,), generator=g_syn),
            "test_x": torch.randn((32, 28, 28), generator=g_syn),
            "test_y": torch.randint(0, 10, (32,), generator=g_syn),
        }
    else:
        pm_obj = load_pmnist_dataset(data_dir=args.pmnist_cache)
        ds_pm = {
            "train_x": pm_obj.train_x,
            "train_y": pm_obj.train_y,
            "val_x": pm_obj.val_x,
            "val_y": pm_obj.val_y,
            "test_x": pm_obj.test_x,
            "test_y": pm_obj.test_y,
        }
    pm_res: Dict[str, List[Dict[str, Any]]] = {"TripartiteRec_Full": [], "TripartiteRec_wo_Astro": []}
    print("\n=== [1/3] Permuted Row-Sequential MNIST (t>=14, ~158k) ===", flush=True)
    for s in args.seeds:
        rf = run_seq_cls(ds_pm, 28, 300, 10, 28, 0.0, 1.0, s, args.pmnist_epochs, 256, dev, use_astro=True)
        pm_res["TripartiteRec_Full"].append(rf)
        print(f"  [seed {s}] TripartiteRec_Full     : acc={rf['test_acc']:.4f} f1={rf['test_f1']:.4f} wo_EvalCa={rf['wo_eval_ca_test_acc']:.4f} (params={rf['params']:,})", flush=True)
        rw = run_seq_cls(ds_pm, 28, 300, 10, 28, 0.0, 1.0, s, args.pmnist_epochs, 256, dev, use_astro=False)
        pm_res["TripartiteRec_wo_Astro"].append(rw)
        print(f"  [seed {s}] TripartiteRec_wo_Astro : acc={rw['test_acc']:.4f} f1={rw['test_f1']:.4f}", flush=True)

    # 2. SHD 700-Ch (EPSP-before-Dendrite, ~109k params)
    ds_shd = make_synthetic_shd_dataset(n_train=64, n_val=24, n_test=32, num_steps=20, seed=0) if args.synthetic else load_shd_dataset(cache_dir=args.shd_cache, num_steps=50)
    shd_res: Dict[str, List[Dict[str, Any]]] = {"TripartiteRec_EPSP": []}
    print("\n=== [2/3] SHD 700-Ch Spiking Audio (EPSP, ~109k) ===", flush=True)
    for s in args.seeds:
        rs = run_seq_cls(ds_shd, SHD_NUM_CHANNELS, 216, SHD_NUM_CLASSES, 64, 0.80, 4.0, s, args.shd_epochs, 128, dev, use_astro=True)
        shd_res["TripartiteRec_EPSP"].append(rs)
        print(f"  [seed {s}] TripartiteRec_EPSP     : acc={rs['test_acc']:.4f} f1={rs['test_f1']:.4f} wo_EvalCa={rs['wo_eval_ca_test_acc']:.4f} (params={rs['params']:,})", flush=True)

    # 3. CHB-MIT 65h EEG (Zero-Baseline + Dopamine RPE, ~204k params)
    cohort = make_synthetic_chbmit_cohort(seq_len=120, seed=0) if args.synthetic else load_chbmit_cohort(cache_dir=args.chb_cache)
    chb_res: Dict[str, List[Dict[str, Any]]] = {"TripartiteRec_RPE": []}
    print("\n=== [3/3] CHB-MIT 65h Real EEG (ZeroBase + Dopamine RPE, ~204k) ===", flush=True)
    for s in args.seeds:
        rc = run_chbmit(cohort, s, args.chb_epochs, dev, use_astro=True)
        chb_res["TripartiteRec_RPE"].append(rc)
        print(f"  [seed {s}] TripartiteRec_RPE      : AUROC={rc['test_auroc']:.4f} AUPRC={rc['test_auprc']:.4f} EvF1={rc['test_event_f1']:.4f} FAR/h={rc['test_far_h']:.2f} (wo_EvalCa AUPRC={rc['wo_eval_ca_auprc']:.4f}, FAR={rc['wo_eval_ca_far_h']:.2f})", flush=True)

    lines = [
        "# Unified Direction-1 `TripartiteRecurrentNet` Benchmark (3 Seeds)",
        "",
        "## 1. pMNIST (`t>=14`, ~158k, ref Task 21: `TDANCore 0.6932`, `EPropRSNN 0.7634`, `DenseMLP 0.9294`)",
        "| Model | Params | Test Acc (mean±std) | Macro-F1 (mean±std) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, runs in pm_res.items():
        am, asd = _mean_std([r["test_acc"] for r in runs])
        fm, fsd = _mean_std([r["test_f1"] for r in runs])
        lines.append(f"| `{k}` | {runs[0]['params']:,} | `{am:.4f} ± {asd:.4f}` | `{fm:.4f} ± {fsd:.4f}` |")

    lines += [
        "",
        "## 2. SHD 700-Ch (EPSP, ~109k, ref Task 20: `TDANCore 0.1818`, `EPropRSNN 0.3699`)",
        "| Model | Params | Test Acc (mean±std) | Macro-F1 (mean±std) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, runs in shd_res.items():
        am, asd = _mean_std([r["test_acc"] for r in runs])
        fm, fsd = _mean_std([r["test_f1"] for r in runs])
        lines.append(f"| `{k}` | {runs[0]['params']:,} | `{am:.4f} ± {asd:.4f}` | `{fm:.4f} ± {fsd:.4f}` |")

    lines += [
        "",
        "## 3. CHB-MIT 65h EEG (~204k, ref Task 20: `TDANCore 0.9019/0.2298/0.2916/FAR 0.93`, `SmallGRU 0.8862/0.3381/0.3651/FAR 0.59`)",
        "| Model | Params | AUROC | AUPRC | Event F1 | FAR/h |",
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
    (out_dir / "manifest.json").write_text(json.dumps({"pmnist": pm_res, "shd": shd_res, "chbmit": chb_res}, indent=2), encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
