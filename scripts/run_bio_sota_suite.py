"""Resumable Multi-Seed Bio-AI SOTA Comparison Suite (TDAN Upgraded Core vs 2020-2026 Bio-AI & ML SOTA).

Evaluates the upgraded zero-magic-number TDAN (`src/tdan/core.py`: Presynaptic Predictive Surprise +
Tripartite Plasticity Gate `(1 + c_a) / (1 + r_a)`) against parameter-matched (`<= 5%`) 2020-2026
Bio-AI SOTA (both 1-layer and 2-layer stacks) and ML baselines across 3 arenas:

  1. `sleep_continual_4phase` (Real Sleep-EDF-20, 4 sequential hard rule-flip phases A->B->C->D,
     H=384 ~232k params, ZERO Task-ID, ZERO replay):
     `TDAN_Full`, `TDAN_LinearEMA_Astro`, `TDAN_wo_Astro`, `KozachkovAstro_1L` (PNAS 2023/NMI 2025),
     `CfCLiquid_1L` (NMI 2022), `AdaptiveLSNN_1L` (Nat. Comm. 2020), `DendriticSNN_1L` (Nat. Comm. 2024),
     `SI_GRU_Online` (ICML 2017, boundary-free periodic consolidation), `SmallGRU`, `DenseMLP`.
  2. `chbmit_bio_sota` (Real CHB-MIT 65h Clinical EEG, H=512 ~374k params, T=3610, O(1) vs O(T) VRAM):
     Same full Bio-AI SOTA + ML lineup (using fair causal TBPTT chunks=360 for differentiable Bio-ODE/SNNs),
     plus real `chb23_09.edf` seizure-locked `(ca, ref, gain)` trajectory extraction!
  3. `pmnist_multilayer_bio_sota` (Tier-2 Frozen Honest Boundary, 2-layer ~286k params, ZERO tuning):
     Fairly compares 2-layer Bio-AI SOTA (`TDAN_Full_2L`, `KozachkovAstro_2L`, `CfCLiquid_2L`,
     `DendriticSNN_2L`) alongside 1-layer local spiking SOTA (`AdaptiveLSNN_1L`, `EPropRSNN_1L`).

All runs use atomic per-seed checkpointing (`results_store.json`) and `--resume` recovery.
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
from src.tdan.baselines.pharmacology_suite import (  # noqa: E402
    extract_mechanistic_trajectories,
    paired_stat_test,
    summarize_canonical_astrocyte_diagnostics,
)
from src.tdan.baselines.resumable_runner import (  # noqa: E402
    _measure_vram_mb,
    _pack_records,
    _reset_vram,
    _slice_per_record,
    load_or_fetch_sleep_edf,
    make_synthetic_seq_dataset,
)
from src.tdan.baselines.scaled_models import (  # noqa: E402
    ScaledDenseMLP,
    ScaledEPropRSNN,
    ScaledGRU,
    match_scaled_width,
)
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

BIO_SOTA_ARENAS: Tuple[str, ...] = ("sleep_continual_4phase", "chbmit_bio_sota", "pmnist_multilayer_bio_sota")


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


class BioSotaLedger:
    def __init__(self, out_dir: Path, resume: bool = True) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.best_dir = out_dir / "best_weights"
        self.best_dir.mkdir(parents=True, exist_ok=True)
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

    def save_weights(self, arena: str, model: str, seed: int, sd: Dict[str, Any]) -> None:
        p = self.best_dir / f"{arena}__{model}__seed{seed}_best.pt"
        tmp = p.with_suffix(".pt.tmp")
        torch.save({k: v.detach().cpu() for k, v in sd.items()}, tmp)
        os.replace(tmp, p)

    def render_summary(self) -> None:
        lines = [
            "# TDAN (Presynaptic Surprise + Tripartite Plasticity Gate) vs 2020-2026 Bio-AI SOTA",
            "",
            f"- Output directory: `{self.out_dir}`",
            f"- Updated UTC: `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
            "",
        ]
        if "sleep_continual_4phase" in self.results:
            lines += [
                "## Arena 1: `sleep_continual_4phase` — Real Sleep-EDF-20 4-Phase Hard Rule-Flip (A->B->C->D, Zero Task-ID/Replay)",
                "",
                "| Model | Params | Seeds | Avg4 F1 | BWT (P0..P2) | P0 Retention | VRAM MB | Time s |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m_name, smap in self.results["sleep_continual_4phase"].items():
                runs = [smap[k] for k in sorted(smap, key=int)]
                if not runs:
                    continue
                af_m, af_s = compute_mean_std([r["avg4_f1"] for r in runs])
                bw_m, bw_s = compute_mean_std([r["bwt"] for r in runs])
                p0_m, _ = compute_mean_std([r["p0_final"] for r in runs])
                vr_m, _ = compute_mean_std([r["vram_mb"] for r in runs])
                tm_m, _ = compute_mean_std([r["elapsed_s"] for r in runs])
                lines.append(
                    f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{af_m:.4f}±{af_s:.4f}` | "
                    f"`{bw_m:+.4f}±{bw_s:.4f}` | `{p0_m:.4f}` | `{vr_m:.1f}` | `{tm_m:.1f}` |"
                )
            lines.append("")

        if "chbmit_bio_sota" in self.results:
            lines += [
                "## Arena 2: `chbmit_bio_sota` — Real CHB-MIT 65h Clinical EEG (T=3610, O(1) vs O(T) VRAM)",
                "",
                "| Model | Params | Seeds | AUROC | AUPRC | Event F1 | FAR/h | VRAM MB | Time s |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m_name, smap in self.results["chbmit_bio_sota"].items():
                runs = [smap[k] for k in sorted(smap, key=int)]
                if not runs:
                    continue
                roc_m, roc_s = compute_mean_std([r["test_auroc"] for r in runs])
                prc_m, prc_s = compute_mean_std([r["test_auprc"] for r in runs])
                ef1_m, _ = compute_mean_std([r["test_event_f1"] for r in runs])
                far_m, _ = compute_mean_std([r["test_far_h"] for r in runs])
                vr_m, _ = compute_mean_std([r["vram_mb"] for r in runs])
                tm_m, _ = compute_mean_std([r["elapsed_s"] for r in runs])
                lines.append(
                    f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{roc_m:.4f}±{roc_s:.4f}` | "
                    f"`{prc_m:.4f}±{prc_s:.4f}` | `{ef1_m:.4f}` | `{far_m:.2f}` | `{vr_m:.1f}` | `{tm_m:.1f}` |"
                )
            lines.append("")

        if "pmnist_multilayer_bio_sota" in self.results:
            lines += [
                "## Arena 3: `pmnist_multilayer_bio_sota` — Tier-2 Frozen Multi-Layer Bio-AI SOTA (2-Layer vs 1-Layer Local)",
                "",
                "| Model | Params | Seeds | Test Acc | Test F1 | VRAM MB |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m_name, smap in self.results["pmnist_multilayer_bio_sota"].items():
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


def _build_1layer_bio_sota_lineup(
    d_in: int, hidden_dim: int, d_out: int, branch_fan_in: int, seed: int, include_si: bool = True
) -> List[Tuple[str, str, nn.Module]]:
    full = TripartiteRecurrentNet(
        d_in=d_in, hidden_dims=(hidden_dim,), d_out=d_out, branch_fan_in=branch_fan_in, seed=seed
    )
    tp = full.count_learnable_params()
    w_no_ast = match_scaled_width(
        tp,
        lambda h: TripartiteRecurrentNet(
            d_in=d_in, hidden_dims=(h,), d_out=d_out, branch_fan_in=branch_fan_in, use_astro=False, seed=seed
        ),
        min_w=16,
        max_w=hidden_dim * 2,
    )
    specs: List[Tuple[str, str, nn.Module]] = [
        ("TDAN_Full", "tdan", full),
        (
            "TDAN_LinearEMA_Astro",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in,
                hidden_dims=(hidden_dim,),
                d_out=d_out,
                branch_fan_in=branch_fan_in,
                linear_ema_astro=True,
                seed=seed,
            ),
        ),
        (
            "TDAN_wo_Astro",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in, hidden_dims=(w_no_ast,), d_out=d_out, branch_fan_in=branch_fan_in, use_astro=False, seed=seed
            ),
        ),
        (
            "KozachkovAstro_1L",
            "bptt_seq",
            KozachkovAstrocyteNet(
                d_in, match_scaled_width(tp, lambda w: KozachkovAstrocyteNet(d_in, w, d_out, 1, seed=seed)), d_out, 1, seed=seed
            ),
        ),
        (
            "CfCLiquid_1L",
            "bptt_seq",
            CfCLiquidNet(d_in, match_scaled_width(tp, lambda w: CfCLiquidNet(d_in, w, d_out, 1, seed=seed)), d_out, 1, seed=seed),
        ),
        (
            "AdaptiveLSNN_1L",
            "local_snn",
            AdaptiveLSNN(d_in, match_scaled_width(tp, lambda w: AdaptiveLSNN(d_in, w, d_out, seed=seed)), d_out, seed=seed),
        ),
        (
            "DendriticSNN_1L",
            "bptt_seq",
            DendriticTemporalSNN(
                d_in, match_scaled_width(tp, lambda w: DendriticTemporalSNN(d_in, w, d_out, 4, 1, seed=seed)), d_out, 4, 1, seed=seed
            ),
        ),
    ]
    if include_si:
        specs.append(
            (
                "SI_GRU_Online",
                "si_gru",
                SynapticIntelligenceGRU(
                    d_in, match_scaled_width(tp, lambda w: SynapticIntelligenceGRU(d_in, w, d_out, seed=seed)), d_out, seed=seed
                ),
            )
        )
    specs += [
        ("SmallGRU", "bptt_seq", ScaledGRU(d_in, match_scaled_width(tp, lambda w: ScaledGRU(d_in, w, d_out, seed=seed)), d_out, seed=seed)),
        ("DenseMLP", "mlp", ScaledDenseMLP(d_in, match_scaled_width(tp, lambda w: ScaledDenseMLP(d_in, w, d_out, seed=seed)), d_out, seed=seed)),
    ]
    return specs


# =============================================================================
# Arena 1: Real Sleep-EDF-20 4-Phase Hard Rule-Flip (A -> B -> C -> D)
# =============================================================================
@torch.no_grad()
def _eval_sleep4(model: nn.Module, kind: str, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, dev: torch.device) -> float:
    model.eval()
    n_seq, t_len, _ = x.shape
    preds, trues = [], []
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb, yb, mb = x[s0:s1].to(dev), y[s0:s1].to(dev), m[s0:s1].to(dev)
        if kind == "tdan":
            assert isinstance(model, TripartiteRecurrentNet)
            model.reset_state(s1 - s0, dev, xb.dtype)
            out = model.forward_sequence(xb)
        elif kind == "local_snn":
            assert isinstance(model, (AdaptiveLSNN, ScaledEPropRSNN))
            model.reset_state(s1 - s0)
            out = torch.empty((s1 - s0, t_len, 5), device=dev)
            for t in range(t_len):
                out[:, t, :], _ = model.forward_step(xb[:, t, :])
        elif kind == "mlp":
            out = model(xb)
        else:
            out, _ = model(xb)
        preds.append(out.argmax(dim=-1)[mb].cpu())
        trues.append(yb[mb].cpu())
    return float(macro_f1_score(torch.cat(trues), torch.cat(preds), num_classes=5))


def run_sleep_4phase_arena(
    cohort: Dict[str, Any],
    seeds: Sequence[int],
    epochs_per_phase: int,
    dev: torch.device,
    ledger: BioSotaLedger,
    hidden_dim: int = 384,
) -> None:
    d_in = int(cohort["d_in"])
    tr_n = cohort["train_nights"]
    te_n = cohort["test_nights"]
    q_tr = max(1, len(tr_n) // 4)
    q_te = max(1, len(te_n) // 4)
    g = torch.Generator().manual_seed(2026)

    phases = []
    for p_i in range(4):
        tr_sl = tr_n[p_i * q_tr : (p_i + 1) * q_tr if p_i < 3 else len(tr_n)]
        te_sl = te_n[p_i * q_te : (p_i + 1) * q_te if p_i < 3 else len(te_n)]
        trx, try_, trm, _ = _pack_records(tr_sl)
        tex, tey, tem, _ = _pack_records(te_sl)
        if p_i > 0:
            perm = torch.randperm(d_in, generator=g)
            sign = 2.0 * torch.randint(0, 2, (d_in,), generator=g).float() - 1.0
            trx = trx[:, :, perm] * sign.view(1, 1, -1)
            tex = tex[:, :, perm] * sign.view(1, 1, -1)
        phases.append((trx, try_, trm, tex, tey, tem))

    print(f"\n=== [Arena 1: sleep_continual_4phase] H={hidden_dim}, 4 Phases A->B->C->D ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        specs = _build_1layer_bio_sota_lineup(d_in, hidden_dim, 5, d_in, seed, include_si=True)
        for m_name, m_kind, model in specs:
            if ledger.is_done("sleep_continual_4phase", m_name, seed):
                print(f"  [SKIP] sleep_continual_4phase/{m_name}/seed{seed}", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            _reset_vram(dev)
            t0 = time.monotonic()
            diag_f1s: List[float] = []

            for p_idx, (trx, try_, trm, tex, tey, tem) in enumerate(phases):
                n_tr, t_tr, _ = trx.shape
                if m_kind in ("tdan", "local_snn"):
                    for ep in range(epochs_per_phase):
                        model.train()
                        gp = torch.Generator().manual_seed(seed * 1000 + p_idx * 100 + ep)
                        perm = torch.randperm(n_tr, generator=gp)
                        xb = trx[perm].to(dev)
                        yb = try_[perm].to(dev)
                        mb = trm[perm].to(dev)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=5).float()
                        if m_kind == "tdan":
                            assert isinstance(model, TripartiteRecurrentNet)
                            model.reset_state(n_tr, dev, xb.dtype)
                            model.learn_sequence(xb, y_oh, valid_mask_seq=mb.float())
                        else:
                            assert isinstance(model, AdaptiveLSNN)
                            model.reset_state(n_tr)
                            for t in range(t_tr):
                                model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t])
                else:
                    # Converged AdamW baselines (~30 epochs per phase, causal TBPTT chunk=256 for Bio-ODE/SNN VRAM safety)
                    n_ep_b = max(epochs_per_phase * 4, 24)
                    chunk_t = 256 if m_name in ("KozachkovAstro_1L", "CfCLiquid_1L", "DendriticSNN_1L") else t_tr
                    for ep in range(n_ep_b):
                        model.train()
                        gp = torch.Generator().manual_seed(seed * 1000 + p_idx * 100 + ep)
                        perm = torch.randperm(n_tr, generator=gp)
                        for s0 in range(0, n_tr, 4):
                            idx = perm[s0 : s0 + 4]
                            xb, yb, mb = trx[idx].to(dev), try_[idx].to(dev), trm[idx].to(dev)
                            st = None
                            for tc0 in range(0, t_tr, chunk_t):
                                tc1 = min(t_tr, tc0 + chunk_t)
                                mc = mb[:, tc0:tc1]
                                if not bool(mc.any()):
                                    continue
                                if m_kind == "mlp":
                                    logits = model(xb[:, tc0:tc1, :])
                                else:
                                    logits, st = model(xb[:, tc0:tc1, :], st)
                                    st = _detach_state(st)
                                loss = F.cross_entropy(logits[mc], yb[:, tc0:tc1][mc])
                                if m_kind == "si_gru":
                                    assert isinstance(model, SynapticIntelligenceGRU)
                                    model.step_with_si(loss)
                                else:
                                    model.opt.zero_grad(set_to_none=True)
                                    loss.backward()
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                                    model.opt.step()
                        if m_kind == "si_gru" and (ep + 1) % max(1, n_ep_b // 2) == 0:
                            assert isinstance(model, SynapticIntelligenceGRU)
                            model.consolidate_si()
                diag_f1s.append(_eval_sleep4(model, m_kind, tex, tey, tem, dev))

            vram_mb = _measure_vram_mb(dev)
            elapsed_s = time.monotonic() - t0
            final_f1s = [_eval_sleep4(model, m_kind, tex, tey, tem, dev) for _, _, _, tex, tey, tem in phases]
            avg4 = sum(final_f1s) / 4.0
            bwt = sum(final_f1s[i] - diag_f1s[i] for i in range(3)) / 3.0
            if seed == 0 and m_name == "TDAN_Full":
                ledger.save_weights("sleep_continual_4phase", m_name, seed, model.state_dict())
            if isinstance(model, TripartiteRecurrentNet):
                model.clear_graph_cache()
            res = {
                "params": params,
                "diag_f1s": diag_f1s,
                "final_f1s": final_f1s,
                "avg4_f1": avg4,
                "bwt": bwt,
                "p0_final": final_f1s[0],
                "vram_mb": round(vram_mb, 2),
                "elapsed_s": round(elapsed_s, 1),
            }
            ledger.record("sleep_continual_4phase", m_name, seed, res)
            print(
                f"  [sleep4] {m_name:20s} (s{seed}, {params:,}p): Avg4={avg4:.4f} BWT={bwt:+.4f} "
                f"P0={diag_f1s[0]:.2f}->{final_f1s[0]:.2f} VRAM={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


# =============================================================================
# Arena 2: Real CHB-MIT 65h Clinical EEG vs Bio-AI SOTA
# =============================================================================
@torch.no_grad()
def _eval_chbmit_bio(model: nn.Module, kind: str, x_pad: torch.Tensor, dev: torch.device, freeze_astro: bool = False) -> torch.Tensor:
    model.eval()
    n_seq, t_len, _ = x_pad.shape
    scores = torch.empty((n_seq, t_len), dtype=torch.float32)
    chunk_t = 360
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb = x_pad[s0:s1].to(dev)
        if kind == "tdan":
            assert isinstance(model, TripartiteRecurrentNet)
            model.reset_state(s1 - s0, dev, xb.dtype)
            scores[s0:s1] = model.forward_sequence(xb, freeze_astro=freeze_astro)[:, :, 1].cpu()
        elif kind == "local_snn":
            assert isinstance(model, AdaptiveLSNN)
            model.reset_state(s1 - s0)
            for t in range(t_len):
                lg, _ = model.forward_step(xb[:, t, :])
                scores[s0:s1, t] = F.softmax(lg, dim=-1)[:, 1].cpu()
        elif kind == "mlp":
            scores[s0:s1] = F.softmax(model(xb), dim=-1)[:, :, 1].cpu()
        else:
            st = None
            for tc0 in range(0, t_len, chunk_t):
                tc1 = min(t_len, tc0 + chunk_t)
                lg, st = model(xb[:, tc0:tc1, :], st)
                st = _detach_state(st)
                scores[s0:s1, tc0:tc1] = F.softmax(lg, dim=-1)[:, :, 1].cpu()
    return scores


def run_chbmit_bio_sota_arena(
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

    print(f"\n=== [Arena 2: chbmit_bio_sota] H={hidden_dim}, T={t_tr} ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        specs = _build_1layer_bio_sota_lineup(CHBMIT_FEATURE_DIM, hidden_dim, 2, 48, seed, include_si=False)
        for m_name, m_kind, model in specs:
            if ledger.is_done("chbmit_bio_sota", m_name, seed):
                print(f"  [SKIP] chbmit_bio_sota/{m_name}/seed{seed}", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            _reset_vram(dev)
            t0 = time.monotonic()
            best_val, best_th, best_sd = -1.0, 0.5, None
            bsz_ep = 16 if m_kind in ("tdan", "local_snn") else 4
            chunk_t = min(360, t_tr)

            for ep in range(epochs):
                model.train()
                g = torch.Generator().manual_seed(seed * 1000 + ep)
                perm = torch.randperm(n_tr, generator=g)
                for s0 in range(0, n_tr, bsz_ep):
                    idx = perm[s0 : s0 + bsz_ep]
                    xb, yb, mb = tr_x[idx].to(dev), tr_y[idx].to(dev), tr_m[idx].to(dev)
                    if m_kind == "tdan":
                        assert isinstance(model, TripartiteRecurrentNet)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        sw_seq = ce_weight[yb.clamp(min=0)]
                        model.reset_state(int(xb.shape[0]), dev, xb.dtype)
                        model.learn_sequence(xb, y_oh, valid_mask_seq=mb.float(), sample_weight_seq=sw_seq)
                    elif m_kind == "local_snn":
                        assert isinstance(model, AdaptiveLSNN)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        model.reset_state(int(xb.shape[0]))
                        for t in range(t_tr):
                            model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t], class_weight=ce_weight)
                    elif m_kind == "mlp":
                        for tc0 in range(0, t_tr, chunk_t):
                            tc1 = min(t_tr, tc0 + chunk_t)
                            mc = mb[:, tc0:tc1]
                            if not bool(mc.any()):
                                continue
                            model.opt.zero_grad(set_to_none=True)
                            lg = model(xb[:, tc0:tc1, :])
                            loss = F.cross_entropy(lg[mc], yb[:, tc0:tc1][mc], weight=ce_weight)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            model.opt.step()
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

                va_sc = _eval_chbmit_bio(model, m_kind, va_x, dev)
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
            te_sc = _eval_chbmit_bio(model, m_kind, te_x, dev, freeze_astro=False)
            ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
            te_m = compute_seizure_event_metrics(ty_l, ts_l, threshold=best_th)
            res: Dict[str, Any] = {
                "params": params,
                "val_auprc": best_val,
                "test_auroc": float(te_m["auroc"]),
                "test_auprc": float(te_m["auprc"]),
                "test_event_f1": float(te_m["event_f1"]),
                "test_far_h": float(te_m["far_per_hour"]),
                "vram_mb": round(vram_mb, 2),
                "elapsed_s": round(elapsed_s, 1),
            }
            if m_kind == "tdan" and getattr(model, "use_astro", False):
                te_wo = _eval_chbmit_bio(model, m_kind, te_x, dev, freeze_astro=True)
                wy_l, ws_l = _slice_per_record(te_wo, te_y, te_lens)
                wm = compute_seizure_event_metrics(wy_l, ws_l, threshold=best_th)
                res["wo_eval_ca_auprc"] = float(wm["auprc"])
                res["wo_eval_ca_far_h"] = float(wm["far_per_hour"])
            if seed == 0 and m_name == "TDAN_Full":
                ledger.save_weights("chbmit_bio_sota", m_name, seed, best_sd)
            if isinstance(model, TripartiteRecurrentNet):
                model.clear_graph_cache()
            ledger.record("chbmit_bio_sota", m_name, seed, res)
            print(
                f"  [chbmit] {m_name:20s} (s{seed}, {params:,}p): AUROC={res['test_auroc']:.4f} "
                f"AUPRC={res['test_auprc']:.4f} EvF1={res['test_event_f1']:.4f} FAR/h={res['test_far_h']:.2f} "
                f"VRAM={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


# =============================================================================
# Arena 3: Tier-2 Frozen Multi-Layer Bio-AI SOTA (pMNIST, 2-Layer vs 1-Layer Local)
# =============================================================================
@torch.no_grad()
def _eval_pmnist(model: nn.Module, kind: str, x: torch.Tensor, y: torch.Tensor, dev: torch.device) -> Tuple[float, float]:
    model.eval()
    n_tot, t_len, _ = x.shape
    preds = []
    for s0 in range(0, n_tot, 256):
        s1 = min(n_tot, s0 + 256)
        xb = x[s0:s1].to(dev)
        if kind == "tdan":
            assert isinstance(model, TripartiteRecurrentNet)
            model.reset_state(s1 - s0, dev, xb.dtype)
            out = model.forward_sequence(xb)[:, t_len // 2 :, :].mean(dim=1)
        elif kind == "local_snn":
            assert isinstance(model, (AdaptiveLSNN, ScaledEPropRSNN))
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
    acc = float((p_all == y).float().mean().item())
    f1 = float(macro_f1_score(y, p_all, num_classes=10))
    return acc, f1


def run_pmnist_multilayer_bio_sota(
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

    print(f"\n=== [Arena 3: pmnist_multilayer_bio_sota] 2-Layer vs 1-Layer Bio-AI SOTA (T={t_len}) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        ref = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(320, 256), d_out=n_cls, branch_fan_in=d_in, seed=seed)
        tp = ref.count_learnable_params()
        specs: List[Tuple[str, str, nn.Module]] = [
            ("TDAN_Full_2L", "tdan", ref),
            (
                "KozachkovAstro_2L",
                "bptt_seq",
                KozachkovAstrocyteNet(
                    d_in, match_scaled_width(tp, lambda w: KozachkovAstrocyteNet(d_in, w, n_cls, 2, seed=seed)), n_cls, 2, seed=seed
                ),
            ),
            (
                "CfCLiquid_2L",
                "bptt_seq",
                CfCLiquidNet(d_in, match_scaled_width(tp, lambda w: CfCLiquidNet(d_in, w, n_cls, 2, seed=seed)), n_cls, 2, seed=seed),
            ),
            (
                "DendriticSNN_2L",
                "bptt_seq",
                DendriticTemporalSNN(
                    d_in, match_scaled_width(tp, lambda w: DendriticTemporalSNN(d_in, w, n_cls, 4, 2, seed=seed)), n_cls, 4, 2, seed=seed
                ),
            ),
            (
                "AdaptiveLSNN_1L",
                "local_snn",
                AdaptiveLSNN(d_in, match_scaled_width(tp, lambda w: AdaptiveLSNN(d_in, w, n_cls, seed=seed)), n_cls, seed=seed),
            ),
            (
                "EPropRSNN_1L",
                "local_snn",
                ScaledEPropRSNN(d_in, match_scaled_width(tp, lambda w: ScaledEPropRSNN(d_in, w, n_cls, seed=seed)), n_cls, seed=seed),
            ),
        ]

        for m_name, m_kind, model in specs:
            if ledger.is_done("pmnist_multilayer_bio_sota", m_name, seed):
                print(f"  [SKIP] pmnist_multilayer_bio_sota/{m_name}/seed{seed}", flush=True)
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
                    if m_kind == "tdan":
                        assert isinstance(model, TripartiteRecurrentNet)
                        y_oh = F.one_hot(yb, num_classes=n_cls).float()
                        m_seq = torch.zeros((int(xb.shape[0]), t_len), device=dev, dtype=xb.dtype)
                        m_seq[:, t_len // 2 :] = 1.0
                        model.reset_state(int(xb.shape[0]), dev, xb.dtype)
                        model.learn_sequence(xb, y_oh, valid_mask_seq=m_seq)
                    elif m_kind == "local_snn":
                        assert isinstance(model, (AdaptiveLSNN, ScaledEPropRSNN))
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
            if isinstance(model, TripartiteRecurrentNet):
                model.clear_graph_cache()
            ledger.record(
                "pmnist_multilayer_bio_sota",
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
                f"  [pmnist2L] {m_name:20s} (s{seed}, {params:,}p): acc={te_acc:.4f} f1={te_f1:.4f} "
                f"VRAM={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="TDAN vs 2020-2026 Bio-AI SOTA Benchmark Suite")
    parser.add_argument("--arenas", type=str, nargs="+", default=list(BIO_SOTA_ARENAS), choices=list(BIO_SOTA_ARENAS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out_dir", type=str, default="outputs/bio_sota_suite")
    parser.add_argument("--data_root", type=str, default="/content/tdan_datasets")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    droot = Path(args.data_root)
    ledger = BioSotaLedger(out_dir, resume=args.resume)

    trajs: Dict[str, Any] = {}
    if "sleep_continual_4phase" in args.arenas:
        cohort_s = (
            make_synthetic_sleep_cohort(n_train=8, n_test=4, seq_len=40, seed=0)
            if args.synthetic
            else load_or_fetch_sleep_edf(droot / "sleep_edf")
        )
        run_sleep_4phase_arena(
            cohort_s,
            seeds=args.seeds,
            epochs_per_phase=(2 if args.synthetic else 8),
            dev=dev,
            ledger=ledger,
            hidden_dim=(64 if args.synthetic else 384),
        )
        ckpt_s = ledger.best_dir / "sleep_continual_4phase__TDAN_Full__seed0_best.pt"
        if ckpt_s.is_file() and not args.synthetic:
            rec_a = cohort_s["test_nights"][0]
            net_s = TripartiteRecurrentNet(d_in=int(cohort_s["d_in"]), hidden_dims=(384,), d_out=5, branch_fan_in=int(cohort_s["d_in"]), seed=0)
            net_s.load_state_dict(torch.load(ckpt_s, map_location="cpu", weights_only=False))
            tr_s = extract_mechanistic_trajectories(net_s, rec_a["x"], rec_a["y"], device=dev)
            assert net_s.layers[0].astrocyte is not None
            tr_s["astrocyte_params"] = summarize_canonical_astrocyte_diagnostics(net_s.layers[0].astrocyte)
            trajs["sleep_continual_4phase"] = tr_s

    if "chbmit_bio_sota" in args.arenas:
        cohort_c = (
            make_synthetic_chbmit_cohort(seq_len=60, seed=0)
            if args.synthetic
            else load_chbmit_cohort(cache_dir=str(droot / "chbmit"))
        )
        run_chbmit_bio_sota_arena(
            cohort_c,
            seeds=args.seeds,
            epochs=(2 if args.synthetic else 6),
            dev=dev,
            ledger=ledger,
            hidden_dim=(64 if args.synthetic else 512),
        )
        ckpt_c = ledger.best_dir / "chbmit_bio_sota__TDAN_Full__seed0_best.pt"
        if ckpt_c.is_file() and not args.synthetic:
            best_rec = max(cohort_c["test_records"], key=lambda r: int(r["y"].sum().item()))
            net_c = TripartiteRecurrentNet(d_in=CHBMIT_FEATURE_DIM, hidden_dims=(512,), d_out=2, branch_fan_in=48, seed=0)
            net_c.load_state_dict(torch.load(ckpt_c, map_location="cpu", weights_only=False))
            tr_c = extract_mechanistic_trajectories(net_c, best_rec["x"], best_rec["y"], device=dev)
            assert net_c.layers[0].astrocyte is not None
            tr_c["record_id"] = str(best_rec.get("filename", "chbmit_test_seizure"))
            tr_c["seizure_seconds"] = int(best_rec["y"].sum().item())
            tr_c["astrocyte_params"] = summarize_canonical_astrocyte_diagnostics(net_c.layers[0].astrocyte)
            trajs["chbmit_bio_sota"] = tr_c

    if "pmnist_multilayer_bio_sota" in args.arenas:
        ds_p = (
            make_synthetic_seq_dataset(64, 32, 32, 28, 28, 10, seed=0)
            if args.synthetic
            else load_pmnist_dataset(data_dir=str(droot / "pmnist"))
        )
        run_pmnist_multilayer_bio_sota(
            ds_p, seeds=args.seeds, epochs=(2 if args.synthetic else 10), dev=dev, ledger=ledger
        )

    if trajs:
        _atomic_write_json(out_dir / "trajectories_surprise_eeg.json", trajs)

    # Compute paired stats on multi-seed Bio-AI SOTA results
    pstats: Dict[str, Any] = {}
    for arena, metric_k in (("sleep_continual_4phase", "avg4_f1"), ("chbmit_bio_sota", "test_auprc")):
        if arena not in ledger.results or "TDAN_Full" not in ledger.results[arena]:
            continue
        fmap = ledger.results[arena]["TDAN_Full"]
        cseeds = sorted(fmap.keys(), key=int)
        if len(cseeds) < 2:
            continue
        fvals = [float(fmap[s][metric_k]) for s in cseeds]
        comps = {}
        for m_name, omap in ledger.results[arena].items():
            if m_name == "TDAN_Full" or not all(s in omap for s in cseeds):
                continue
            comps[f"TDAN_Full_vs_{m_name}"] = paired_stat_test(fvals, [float(omap[s][metric_k]) for s in cseeds])
        pstats[arena] = {"seeds": [int(s) for s in cseeds], "metric": metric_k, "comparisons": comps}
    if pstats:
        _atomic_write_json(out_dir / "bio_sota_paired_stats.json", pstats)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
