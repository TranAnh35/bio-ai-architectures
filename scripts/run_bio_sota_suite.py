"""Resumable Apples-to-Apples 2020-2026 Bio-AI SOTA Comparison Runner (Exact Parity with `76db829` & `7fe2d16`).

Runs the 5 peer-reviewed Bio-AI SOTA external baselines (2020-2026, parameter-matched `<= 5%`,
both 1-layer and 2-layer) on the EXACT SAME dataset splits, seeds, loss weights, and evaluation
protocols as the verified TDAN `ADR-009` 5-seed Tier-1 (`76db829`) and 3-seed Tier-2 (`7fe2d16`) runs:

  1. `sleep_continual` (Real Sleep-EDF-20 Hard Rule-Flip A->B, exact `perm_b` seed 999, `~232k` params, 5 seeds):
     - `KozachkovAstro_1L` (PNAS 2023 / NMI 2025)
     - `CfCLiquid_1L` (Hasani et al., NMI 2022)
     - `AdaptiveLSNN_1L` (Bellec et al., Nat. Comm. 2020 — local O(1)-VRAM e-prop)
     - `DendriticSNN_1L` (Zheng et al., Nat. Comm. 2024)
     - `SI_GRU_Online` (Zenke et al., ICML 2017 — boundary-free periodic consolidation, zero Task-ID)
  2. `chbmit` (Real CHB-MIT 65h Clinical EEG, `~374k` params, T=3610, exact `ce_weight`, 5 seeds):
     - `KozachkovAstro_1L`, `CfCLiquid_1L`, `AdaptiveLSNN_1L`, `DendriticSNN_1L`
  3. `pmnist` (Tier-2 Frozen Honest Boundary, 2-layer `~286k` params, exact `t >= 14`, 3 seeds):
     - `KozachkovAstro_2L`, `CfCLiquid_2L`, `DendriticSNN_2L`, `AdaptiveLSNN_1L`

Supports atomic per-seed checkpointing (`results_store.json`) and seamless `--resume`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.baselines.bio_sota_models import (  # noqa: E402
    AdaptiveLSNN,
    CfCLiquidNet,
    DendriticTemporalSNN,
    KozachkovAstrocyteNet,
    SynapticIntelligenceGRU,
)
from src.tdan.baselines.resumable_runner import (  # noqa: E402
    _measure_vram_mb,
    _pack_records,
    _reset_vram,
    _slice_per_record,
    load_or_fetch_sleep_edf,
    make_synthetic_seq_dataset,
)
from src.tdan.baselines.scaled_models import match_scaled_width  # noqa: E402
from src.tdan.chbmit_benchmark import (  # noqa: E402
    CHBMIT_FEATURE_DIM,
    compute_seizure_event_metrics,
    load_chbmit_cohort,
    make_synthetic_chbmit_cohort,
    select_val_threshold,
)
from src.tdan.core import TripartiteRecurrentNet  # noqa: E402
from src.tdan.edf_io import compute_mean_std, macro_f1_score, make_synthetic_sleep_cohort  # noqa: E402
from src.tdan.pmnist_benchmark import load_pmnist_dataset  # noqa: E402

BIO_SOTA_ARENAS: Tuple[str, ...] = ("sleep_continual", "chbmit", "pmnist")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _detach_state(st: Any) -> Any:
    if st is None:
        return None
    if isinstance(st, torch.Tensor):
        return st.detach()
    if isinstance(st, tuple):
        return tuple(_detach_state(x) for x in st)
    if isinstance(st, list):
        return [_detach_state(x) for x in st]
    return st


class BioSotaLedger:
    def __init__(self, out_dir: Path, resume: bool = True) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = out_dir / "results_store.json"
        self.results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        if resume and self.store_path.is_file():
            self.results = json.loads(self.store_path.read_text(encoding="utf-8"))

    def is_done(self, arena: str, model: str, seed: int) -> bool:
        return str(seed) in self.results.get(arena, {}).get(model, {})

    def record(self, arena: str, model: str, seed: int, metrics: Dict[str, Any]) -> None:
        self.results.setdefault(arena, {}).setdefault(model, {})[str(seed)] = metrics
        _atomic_write_json(self.store_path, self.results)
        self.render_summary()

    def render_summary(self) -> None:
        lines = [
            "# 2020-2026 Peer-Reviewed Bio-AI SOTA Comparison Suite (Apples-to-Apples vs ADR-009)",
            "",
            f"- Output directory: `{self.out_dir}`",
            f"- Updated UTC: `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
            "",
        ]
        if "sleep_continual" in self.results:
            lines += [
                "## Arena 1: `sleep_continual` — Sleep-EDF-20 Hard Rule-Flip A->B (Exact Parity with `76db829`)",
                "",
                "| Model | Params | Seeds | A0 | A1 | B1 | Avg F1 | BWT | VRAM MB |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m_name, smap in self.results["sleep_continual"].items():
                runs = [smap[k] for k in sorted(smap, key=int)]
                if not runs:
                    continue
                a0, _ = compute_mean_std([r["f1_a_before"] for r in runs])
                a1, _ = compute_mean_std([r["f1_a_after"] for r in runs])
                b1, _ = compute_mean_std([r["f1_b_after"] for r in runs])
                af_m, af_s = compute_mean_std([r["avg_f1"] for r in runs])
                bw_m, bw_s = compute_mean_std([r["bwt"] for r in runs])
                vr_m, _ = compute_mean_std([r["vram_mb"] for r in runs])
                lines.append(
                    f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{a0:.4f}` | `{a1:.4f}` | `{b1:.4f}` | "
                    f"`{af_m:.4f}±{af_s:.4f}` | `{bw_m:+.4f}±{bw_s:.4f}` | `{vr_m:.1f}` |"
                )
            lines.append("")

        if "chbmit" in self.results:
            lines += [
                "## Arena 2: `chbmit` — CHB-MIT 65h Real Clinical EEG (Exact Parity with `76db829`)",
                "",
                "| Model | Params | Seeds | AUROC | AUPRC | Event F1 | FAR/h | VRAM MB |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m_name, smap in self.results["chbmit"].items():
                runs = [smap[k] for k in sorted(smap, key=int)]
                if not runs:
                    continue
                roc_m, roc_s = compute_mean_std([r["test_auroc"] for r in runs])
                prc_m, prc_s = compute_mean_std([r["test_auprc"] for r in runs])
                ef1_m, _ = compute_mean_std([r["test_event_f1"] for r in runs])
                far_m, _ = compute_mean_std([r["test_far_h"] for r in runs])
                vr_m, _ = compute_mean_std([r["vram_mb"] for r in runs])
                lines.append(
                    f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{roc_m:.4f}±{roc_s:.4f}` | "
                    f"`{prc_m:.4f}±{prc_s:.4f}` | `{ef1_m:.4f}` | `{far_m:.2f}` | `{vr_m:.1f}` |"
                )
            lines.append("")

        if "pmnist" in self.results:
            lines += [
                "## Arena 3: `pmnist` — Tier-2 Frozen Multi-Layer Bio-AI SOTA (Exact Parity with `7fe2d16`)",
                "",
                "| Model | Params | Seeds | Test Acc | Test F1 | VRAM MB |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m_name, smap in self.results["pmnist"].items():
                runs = [smap[k] for k in sorted(smap, key=int)]
                if not runs:
                    continue
                ac_m, ac_s = compute_mean_std([r["test_acc"] for r in runs])
                f1_m, _ = compute_mean_std([r["test_f1"] for r in runs])
                vr_m, _ = compute_mean_std([r["vram_mb"] for r in runs])
                lines.append(
                    f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{ac_m:.4f}±{ac_s:.4f}` | "
                    f"`{f1_m:.4f}` | `{vr_m:.1f}` |"
                )
            lines.append("")

        _atomic_write_text(self.out_dir / "summary.md", "\n".join(lines) + "\n")


# =============================================================================
# Arena 1: Exact Sleep-EDF-20 Hard Rule-Flip A -> B (5 Seeds)
# =============================================================================
@torch.no_grad()
def _eval_sleep(model: nn.Module, kind: str, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, dev: torch.device) -> float:
    model.eval()
    n_seq, t_len, _ = x.shape
    preds, trues = [], []
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb, yb, mb = x[s0:s1].to(dev), y[s0:s1].to(dev), m[s0:s1].to(dev)
        if kind == "local_snn":
            assert isinstance(model, AdaptiveLSNN)
            model.reset_state(s1 - s0)
            out = torch.empty((s1 - s0, t_len, 5), device=dev)
            for t in range(t_len):
                out[:, t, :], _ = model.forward_step(xb[:, t, :])
        else:
            out, _ = model(xb)
        preds.append(out.argmax(dim=-1)[mb].cpu())
        trues.append(yb[mb].cpu())
    return float(macro_f1_score(torch.cat(trues), torch.cat(preds), num_classes=5))


def _train_sleep_phase_sota(
    model: nn.Module,
    kind: str,
    x_pad: torch.Tensor,
    y_pad: torch.Tensor,
    m_pad: torch.Tensor,
    epochs_local: int,
    seed: int,
    dev: torch.device,
) -> None:
    n_tr, t_tr, _ = x_pad.shape
    if kind == "local_snn":
        assert isinstance(model, AdaptiveLSNN)
        for ep in range(epochs_local):
            model.train()
            g = torch.Generator().manual_seed(seed * 1000 + ep)
            perm = torch.randperm(n_tr, generator=g)
            for s0 in range(0, n_tr, 16):
                idx = perm[s0 : s0 + 16]
                xb, yb, mb = x_pad[idx].to(dev), y_pad[idx].to(dev), m_pad[idx].to(dev)
                y_oh = F.one_hot(yb.clamp(min=0), num_classes=5).float()
                model.reset_state(int(xb.shape[0]))
                for t in range(t_tr):
                    model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t])
        return

    # Fast converged AdamW TBPTT (bsz=16, chunk_t=256, 16 epochs => ~96+ AdamW optimizer steps per phase!)
    n_ep_b = max(epochs_local * 2, 16) if kind != "si_gru" else max(epochs_local * 6, 48)
    bsz_b = 4 if kind == "si_gru" else 16
    chunk_t = t_tr if kind == "si_gru" else min(256, t_tr)
    for ep in range(n_ep_b):
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s0 in range(0, n_tr, bsz_b):
            idx = perm[s0 : s0 + bsz_b]
            xb, yb, mb = x_pad[idx].to(dev), y_pad[idx].to(dev), m_pad[idx].to(dev)
            st = None
            for tc0 in range(0, t_tr, chunk_t):
                tc1 = min(t_tr, tc0 + chunk_t)
                mc = mb[:, tc0:tc1]
                if not bool(mc.any()):
                    continue
                logits, st = model(xb[:, tc0:tc1, :], st)
                st = _detach_state(st)
                loss = F.cross_entropy(logits[mc], yb[:, tc0:tc1][mc])
                if kind == "si_gru":
                    assert isinstance(model, SynapticIntelligenceGRU)
                    model.step_with_si(loss)
                else:
                    model.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    model.opt.step()
        if kind == "si_gru" and (ep + 1) % max(1, n_ep_b // 2) == 0:
            assert isinstance(model, SynapticIntelligenceGRU)
            model.consolidate_si()


def run_sleep_bio_sota(
    cohort: Dict[str, Any],
    seeds: Sequence[int],
    epochs_per_phase: int,
    dev: torch.device,
    ledger: BioSotaLedger,
    hidden_dim: int = 384,
) -> None:
    d_in = int(cohort["d_in"])
    tr_nights = cohort["train_nights"]
    te_nights = cohort["test_nights"]
    mid_tr = max(1, len(tr_nights) // 2)
    mid_te = max(1, len(te_nights) // 2)

    tr_a_x, tr_a_y, tr_a_m, _ = _pack_records(tr_nights[:mid_tr])
    tr_b_x, tr_b_y, tr_b_m, _ = _pack_records(tr_nights[mid_tr:])
    te_a_x, te_a_y, te_a_m, _ = _pack_records(te_nights[:mid_te])
    te_b_x, te_b_y, te_b_m, _ = _pack_records(te_nights[mid_te:])

    # EXACT same perm_b (seed 999) as `resumable_runner.py` (`76db829`)!
    g_sh = torch.Generator().manual_seed(999)
    perm_b = torch.randperm(d_in, generator=g_sh)
    tr_b_x = -tr_b_x[:, :, perm_b]
    te_b_x = -te_b_x[:, :, perm_b]

    print(f"\n=== [Bio-SOTA Arena 1: sleep_continual] Exact A->B Parity (target H={hidden_dim}) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        ref = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(hidden_dim,), d_out=5, branch_fan_in=d_in, seed=seed)
        tp = ref.count_learnable_params()
        specs: List[Tuple[str, str, nn.Module]] = [
            ("KozachkovAstro_1L", "bptt", KozachkovAstrocyteNet(d_in, match_scaled_width(tp, lambda w: KozachkovAstrocyteNet(d_in, w, 5, 1, seed=seed)), 5, 1, seed=seed)),
            ("CfCLiquid_1L", "bptt", CfCLiquidNet(d_in, match_scaled_width(tp, lambda w: CfCLiquidNet(d_in, w, 5, 1, seed=seed)), 5, 1, seed=seed)),
            ("AdaptiveLSNN_1L", "local_snn", AdaptiveLSNN(d_in, match_scaled_width(tp, lambda w: AdaptiveLSNN(d_in, w, 5, seed=seed)), 5, seed=seed)),
            ("DendriticSNN_1L", "bptt", DendriticTemporalSNN(d_in, match_scaled_width(tp, lambda w: DendriticTemporalSNN(d_in, w, 5, 4, 1, seed=seed)), 5, 4, 1, seed=seed)),
            ("SI_GRU_Online", "si_gru", SynapticIntelligenceGRU(d_in, match_scaled_width(tp, lambda w: SynapticIntelligenceGRU(d_in, w, 5, seed=seed)), 5, seed=seed)),
        ]
        for m_name, m_kind, model in specs:
            if ledger.is_done("sleep_continual", m_name, seed):
                print(f"  [SKIP] sleep_continual/{m_name}/seed{seed}", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            _reset_vram(dev)
            t0 = time.monotonic()
            _train_sleep_phase_sota(model, m_kind, tr_a_x, tr_a_y, tr_a_m, epochs_per_phase, seed, dev)
            f1_a0 = _eval_sleep(model, m_kind, te_a_x, te_a_y, te_a_m, dev)
            _train_sleep_phase_sota(model, m_kind, tr_b_x, tr_b_y, tr_b_m, epochs_per_phase, seed + 50, dev)
            vram_mb = _measure_vram_mb(dev)
            elapsed_s = time.monotonic() - t0
            f1_a1 = _eval_sleep(model, m_kind, te_a_x, te_a_y, te_a_m, dev)
            f1_b1 = _eval_sleep(model, m_kind, te_b_x, te_b_y, te_b_m, dev)
            bwt = f1_a1 - f1_a0
            avg_f1 = 0.5 * (f1_a1 + f1_b1)
            ledger.record(
                "sleep_continual",
                m_name,
                seed,
                {
                    "params": params,
                    "f1_a_before": f1_a0,
                    "f1_a_after": f1_a1,
                    "f1_b_after": f1_b1,
                    "avg_f1": avg_f1,
                    "bwt": bwt,
                    "vram_mb": round(vram_mb, 2),
                    "elapsed_s": round(elapsed_s, 1),
                },
            )
            print(
                f"  [sleep] {m_name:18s} (s{seed}, {params:,}p): A0={f1_a0:.4f}->A1={f1_a1:.4f} B1={f1_b1:.4f} "
                f"Avg={avg_f1:.4f} BWT={bwt:+.4f} VRAM={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


# =============================================================================
# Arena 2: Exact CHB-MIT 65h Clinical EEG (5 Seeds)
# =============================================================================
@torch.no_grad()
def _eval_chbmit(model: nn.Module, kind: str, x_pad: torch.Tensor, dev: torch.device) -> torch.Tensor:
    model.eval()
    n_seq, t_len, _ = x_pad.shape
    scores = torch.empty((n_seq, t_len), dtype=torch.float32)
    chunk_t = 360
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb = x_pad[s0:s1].to(dev)
        if kind == "local_snn":
            assert isinstance(model, AdaptiveLSNN)
            model.reset_state(s1 - s0)
            for t in range(t_len):
                lg, _ = model.forward_step(xb[:, t, :])
                scores[s0:s1, t] = F.softmax(lg, dim=-1)[:, 1].cpu()
        else:
            st = None
            for tc0 in range(0, t_len, chunk_t):
                tc1 = min(t_len, tc0 + chunk_t)
                lg, st = model(xb[:, tc0:tc1, :], st)
                st = _detach_state(st)
                scores[s0:s1, tc0:tc1] = F.softmax(lg, dim=-1)[:, :, 1].cpu()
    return scores


def run_chbmit_bio_sota(
    cohort: Dict[str, Any],
    seeds: Sequence[int],
    epochs: int,
    dev: torch.device,
    ledger: BioSotaLedger,
    hidden_dim: int = 512,
) -> None:
    tr_x, tr_y, tr_m, _ = _pack_records(cohort["train_records"])
    va_x, va_y, _, va_lens = _pack_records(cohort["val_records"])
    te_x, te_y, _, te_lens = _pack_records(cohort["test_records"])
    n_tr, t_tr, _ = tr_x.shape
    valid_tr_y = tr_y[tr_m]
    n_pos = max(1.0, float((valid_tr_y == 1).sum().item()))
    n_neg = max(1.0, float((valid_tr_y == 0).sum().item()))
    ce_weight = torch.tensor([1.0, min(20.0, n_neg / n_pos)], device=dev, dtype=torch.float32)

    print(f"\n=== [Bio-SOTA Arena 2: chbmit] Exact 65h EEG Parity (target H={hidden_dim}, T={t_tr}) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        ref = TripartiteRecurrentNet(d_in=CHBMIT_FEATURE_DIM, hidden_dims=(hidden_dim,), d_out=2, branch_fan_in=48, seed=seed)
        tp = ref.count_learnable_params()
        specs: List[Tuple[str, str, nn.Module]] = [
            ("KozachkovAstro_1L", "bptt", KozachkovAstrocyteNet(CHBMIT_FEATURE_DIM, match_scaled_width(tp, lambda w: KozachkovAstrocyteNet(CHBMIT_FEATURE_DIM, w, 2, 1, seed=seed)), 2, 1, seed=seed)),
            ("CfCLiquid_1L", "bptt", CfCLiquidNet(CHBMIT_FEATURE_DIM, match_scaled_width(tp, lambda w: CfCLiquidNet(CHBMIT_FEATURE_DIM, w, 2, 1, seed=seed)), 2, 1, seed=seed)),
            ("AdaptiveLSNN_1L", "local_snn", AdaptiveLSNN(CHBMIT_FEATURE_DIM, match_scaled_width(tp, lambda w: AdaptiveLSNN(CHBMIT_FEATURE_DIM, w, 2, seed=seed)), 2, seed=seed)),
            ("DendriticSNN_1L", "bptt", DendriticTemporalSNN(CHBMIT_FEATURE_DIM, match_scaled_width(tp, lambda w: DendriticTemporalSNN(CHBMIT_FEATURE_DIM, w, 2, 4, 1, seed=seed)), 2, 4, 1, seed=seed)),
        ]
        for m_name, m_kind, model in specs:
            if ledger.is_done("chbmit", m_name, seed):
                print(f"  [SKIP] chbmit/{m_name}/seed{seed}", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            _reset_vram(dev)
            t0 = time.monotonic()
            best_val, best_th, best_sd = -1.0, 0.5, None
            chunk_t = min(360, t_tr)

            for ep in range(epochs):
                model.train()
                g = torch.Generator().manual_seed(seed * 1000 + ep)
                perm = torch.randperm(n_tr, generator=g)
                # Use bsz=16 for fast TBPTT chunks (~30 chunks/ep => ~180 converged AdamW steps over 6 epochs!)
                for s0 in range(0, n_tr, 16):
                    idx = perm[s0 : s0 + 16]
                    xb, yb, mb = tr_x[idx].to(dev), tr_y[idx].to(dev), tr_m[idx].to(dev)
                    if m_kind == "local_snn":
                        assert isinstance(model, AdaptiveLSNN)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        model.reset_state(int(xb.shape[0]))
                        for t in range(t_tr):
                            model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t], class_weight=ce_weight)
                    else:
                        st = None
                        for tc0 in range(0, t_tr, chunk_t):
                            tc1 = min(t_tr, tc0 + chunk_t)
                            mc = mb[:, tc0:tc1]
                            if not bool(mc.any()):
                                continue
                            model.opt.zero_grad(set_to_none=True)
                            lg, st = model(xb[:, tc0:tc1, :], st)
                            loss = F.cross_entropy(lg[mc], yb[:, tc0:tc1][mc], weight=ce_weight)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            model.opt.step()
                            st = _detach_state(st)

                va_sc = _eval_chbmit(model, m_kind, va_x, dev)
                vy_l, vs_l = _slice_per_record(va_sc, va_y, va_lens)
                th = float(select_val_threshold(vy_l, vs_l))
                va_m = compute_seizure_event_metrics(vy_l, vs_l, threshold=th)
                if float(va_m["auprc"]) > best_val:
                    best_val, best_th = float(va_m["auprc"]), th
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            vram_mb = _measure_vram_mb(dev)
            elapsed_s = time.monotonic() - t0
            assert best_sd is not None
            model.load_state_dict(best_sd)
            te_sc = _eval_chbmit(model, m_kind, te_x, dev)
            ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
            te_m = compute_seizure_event_metrics(ty_l, ts_l, threshold=best_th)
            ledger.record(
                "chbmit",
                m_name,
                seed,
                {
                    "params": params,
                    "val_auprc": best_val,
                    "test_auroc": float(te_m["auroc"]),
                    "test_auprc": float(te_m["auprc"]),
                    "test_event_f1": float(te_m["event_f1"]),
                    "test_far_h": float(te_m["far_per_hour"]),
                    "vram_mb": round(vram_mb, 2),
                    "elapsed_s": round(elapsed_s, 1),
                },
            )
            print(
                f"  [chbmit] {m_name:18s} (s{seed}, {params:,}p): AUROC={te_m['auroc']:.4f} AUPRC={te_m['auprc']:.4f} "
                f"EvF1={te_m['event_f1']:.4f} FAR/h={te_m['far_per_hour']:.2f} VRAM={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


# =============================================================================
# Arena 3: Exact Tier-2 pMNIST 2-Layer vs 1-Layer Bio-AI SOTA (3 Seeds)
# =============================================================================
@torch.no_grad()
def _eval_pmnist(model: nn.Module, kind: str, x: torch.Tensor, y: torch.Tensor, dev: torch.device) -> Tuple[float, float]:
    model.eval()
    n_tot, t_len, _ = x.shape
    preds = []
    for s0 in range(0, n_tot, 256):
        s1 = min(n_tot, s0 + 256)
        xb = x[s0:s1].to(dev)
        if kind == "local_snn":
            assert isinstance(model, AdaptiveLSNN)
            model.reset_state(s1 - s0)
            acc_lg = torch.zeros((s1 - s0, 10), device=dev)
            for t in range(t_len):
                lg, _ = model.forward_step(xb[:, t, :])
                if t >= t_len // 2:
                    acc_lg.add_(lg)
            out = acc_lg
        else:
            out_seq, _ = model(xb)
            out = out_seq[:, t_len // 2 :, :].mean(dim=1)
        preds.append(out.argmax(dim=-1).cpu())
    p_all = torch.cat(preds)
    return float((p_all == y).float().mean().item()), float(macro_f1_score(y, p_all, num_classes=10))


def run_pmnist_bio_sota(
    ds: Dict[str, Any],
    seeds: Sequence[int],
    epochs: int,
    dev: torch.device,
    ledger: BioSotaLedger,
) -> None:
    tr_x, tr_y = ds["train_x"], ds["train_y"]
    va_x, va_y = ds["val_x"], ds["val_y"]
    te_x, te_y = ds["test_x"], ds["test_y"]
    d_in, n_cls = int(ds["d_in"]), int(ds["n_classes"])
    n_tr, t_len, _ = tr_x.shape

    print(f"\n=== [Bio-SOTA Arena 3: pmnist] Exact 2-Layer vs 1-Layer Parity (T={t_len}) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        ref = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(320, 256), d_out=n_cls, branch_fan_in=d_in, seed=seed)
        tp = ref.count_learnable_params()
        specs: List[Tuple[str, str, nn.Module]] = [
            ("KozachkovAstro_2L", "bptt", KozachkovAstrocyteNet(d_in, match_scaled_width(tp, lambda w: KozachkovAstrocyteNet(d_in, w, n_cls, 2, seed=seed)), n_cls, 2, seed=seed)),
            ("CfCLiquid_2L", "bptt", CfCLiquidNet(d_in, match_scaled_width(tp, lambda w: CfCLiquidNet(d_in, w, n_cls, 2, seed=seed)), n_cls, 2, seed=seed)),
            ("DendriticSNN_2L", "bptt", DendriticTemporalSNN(d_in, match_scaled_width(tp, lambda w: DendriticTemporalSNN(d_in, w, n_cls, 4, 2, seed=seed)), n_cls, 4, 2, seed=seed)),
            ("AdaptiveLSNN_1L", "local_snn", AdaptiveLSNN(d_in, match_scaled_width(tp, lambda w: AdaptiveLSNN(d_in, w, n_cls, seed=seed)), n_cls, seed=seed)),
        ]
        for m_name, m_kind, model in specs:
            if ledger.is_done("pmnist", m_name, seed):
                print(f"  [SKIP] pmnist/{m_name}/seed{seed}", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            _reset_vram(dev)
            t0 = time.monotonic()
            best_val, best_sd = -1.0, None
            for ep in range(epochs):
                model.train()
                g = torch.Generator().manual_seed(seed * 1000 + ep)
                perm = torch.randperm(n_tr, generator=g)
                for s0 in range(0, n_tr, 128):
                    idx = perm[s0 : s0 + 128]
                    xb, yb = tr_x[idx].to(dev), tr_y[idx].to(dev)
                    if m_kind == "local_snn":
                        assert isinstance(model, AdaptiveLSNN)
                        y_oh = F.one_hot(yb, num_classes=n_cls).float()
                        model.reset_state(int(xb.shape[0]))
                        for t in range(t_len):
                            if t < t_len // 2:
                                model.forward_step(xb[:, t, :])
                            else:
                                model.learn_step(xb[:, t, :], y_oh)
                    else:
                        model.opt.zero_grad(set_to_none=True)
                        lg, _ = model(xb)
                        loss = F.cross_entropy(lg[:, t_len // 2 :, :].mean(dim=1), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        model.opt.step()
                v_acc, _ = _eval_pmnist(model, m_kind, va_x, va_y, dev)
                if v_acc > best_val:
                    best_val = v_acc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            vram_mb = _measure_vram_mb(dev)
            elapsed_s = time.monotonic() - t0
            assert best_sd is not None
            model.load_state_dict(best_sd)
            te_acc, te_f1 = _eval_pmnist(model, m_kind, te_x, te_y, dev)
            ledger.record(
                "pmnist",
                m_name,
                seed,
                {
                    "params": params,
                    "val_acc": best_val,
                    "test_acc": te_acc,
                    "test_f1": te_f1,
                    "vram_mb": round(vram_mb, 2),
                    "elapsed_s": round(elapsed_s, 1),
                },
            )
            print(
                f"  [pmnist] {m_name:18s} (s{seed}, {params:,}p): acc={te_acc:.4f} f1={te_f1:.4f} "
                f"VRAM={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Apples-to-Apples 2020-2026 Bio-AI SOTA Comparison Suite")
    parser.add_argument("--arenas", type=str, nargs="+", default=list(BIO_SOTA_ARENAS), choices=list(BIO_SOTA_ARENAS))
    parser.add_argument("--tier1_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--tier2_seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out_dir", type=str, default="outputs/bio_sota_suite")
    parser.add_argument("--data_root", type=str, default="/content/tdan_datasets")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    droot = Path(args.data_root)
    ledger = BioSotaLedger(out_dir, resume=args.resume)

    if "sleep_continual" in args.arenas:
        cohort_s = (
            make_synthetic_sleep_cohort(n_train=8, n_test=4, seq_len=40, seed=0)
            if args.synthetic
            else load_or_fetch_sleep_edf(droot / "sleep_edf")
        )
        run_sleep_bio_sota(
            cohort_s,
            seeds=args.tier1_seeds,
            epochs_per_phase=(2 if args.synthetic else 8),
            dev=dev,
            ledger=ledger,
            hidden_dim=(64 if args.synthetic else 384),
        )

    if "chbmit" in args.arenas:
        cohort_c = (
            make_synthetic_chbmit_cohort(seq_len=60, seed=0)
            if args.synthetic
            else load_chbmit_cohort(cache_dir=str(droot / "chbmit"))
        )
        run_chbmit_bio_sota(
            cohort_c,
            seeds=args.tier1_seeds,
            epochs=(2 if args.synthetic else 6),
            dev=dev,
            ledger=ledger,
            hidden_dim=(64 if args.synthetic else 512),
        )

    if "pmnist" in args.arenas:
        ds_p = (
            make_synthetic_seq_dataset(64, 32, 32, 28, 28, 10, seed=0)
            if args.synthetic
            else load_pmnist_dataset(data_dir=str(droot / "pmnist"))
        )
        run_pmnist_bio_sota(
            ds_p, seeds=args.tier2_seeds, epochs=(2 if args.synthetic else 10), dev=dev, ledger=ledger
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
