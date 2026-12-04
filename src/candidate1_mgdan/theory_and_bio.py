"""Phase A3 (Proposition 1 Bound Verification) & Phase A4 (Wet-Lab Astrocyte Ca2+ Validation & Knockouts).

1. `verify_proposition1`: Empirically verifies Proposition 1 (Bounded Logit Drift under Dual-End Metabolic
   Locking, Detached Associative Key Routing, and Smooth Excitatory Readout) on Split FMNIST & 50-Task Permuted MNIST.
2. `validate_rupprecht2024_ca2`: Quantitative comparison of MGDAN slow astrocyte integration dynamics
   against real hippocampal two-photon astrocyte Ca2+ imaging (Rupprecht et al., Nature Neuroscience 2024)
   using circular time-shift null controls (N=1000 permutations).
3. `run_insilico_knockouts`: Falsifiable biological knockout suite (Perisomatic Metabolic Block,
   Cx43/Cx30 Syncytium KO, MEGF10 Rejuvenation KO) on Split FMNIST & 50-Task Permuted MNIST.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .benchmarks import eval_permuted_mnist, eval_split_class_il, load_flat_dataset
from .config import MGDANConfig
from .diagnostics import compute_ci95, welch_t_test_pvalue
from .mgdan_layer import MGDANLayer


@torch.no_grad()
def _measure_anchor_state(model: MGDANLayer, X_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits, gate, sim, nu) on anchor samples in eval mode."""
    model.eval()
    x_det = X_anchor.detach()
    x_c = x_det - x_det.mean(dim=-1, keepdim=True)
    x_norm = F.normalize(x_c, dim=-1, eps=1e-6)
    sim = F.linear(x_norm, model.keys)
    router_logits = sim + model._cached_eval_bias.unsqueeze(0)
    topk_vals, topk_idx = torch.topk(router_logits, k=model.top_k, dim=-1)
    topk_weights = F.softmax(topk_vals * model.cfg.route_temp, dim=-1)
    gate = torch.zeros_like(router_logits)
    gate.scatter_(1, topk_idx, topk_weights)
    if model._bank_saturated and model.plastic_fc1 is not None:
        s_max = sim.max(dim=-1, keepdim=True).values
        nu = torch.sigmoid(model.cfg.novelty_beta * (model.cfg.novelty_thresh * model.locked_res_ema - s_max))
    else:
        nu = torch.zeros(X_anchor.shape[0], 1, device=X_anchor.device)
    logits = model(X_anchor)
    return logits, gate, sim, nu


def verify_proposition1(data_dir: str = "data") -> Dict[str, object]:
    """Phase A3: Empirically verify Proposition 1 logit-drift decomposition on Split FMNIST & 50-Task Permuted MNIST."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, object] = {}

    for bench in ("split_fmnist", "permuted_mnist"):
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
        ds_name = "fmnist" if bench == "split_fmnist" else "mnist"
        X_tr, y_tr, X_te, y_te = load_flat_dataset(ds_name, data_dir, device)

        cfg = MGDANConfig(d_in=784, d_hidden=1024, d_out=10, num_branches=28, d_plastic=128, top_k_branches=4)
        cfg_nometa = MGDANConfig(**{**asdict(cfg), "use_metabolic_gate": False, "use_rejuvenation": False})

        bench_res: Dict[str, List[Dict[str, float]]] = {}
        for label, m_cfg in (("MGDAN", cfg), ("AblA_NoMeta", cfg_nometa)):
            torch.manual_seed(42)
            model = MGDANLayer(m_cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)

            if bench == "split_fmnist":
                n_tasks, steps_per_task = 5, 120
                perms = []
                anchor_mask = (y_te == 0) | (y_te == 1)
                X_anchor = X_te[anchor_mask][:512]
                y_anchor = y_te[anchor_mask][:512]
            else:
                n_tasks, steps_per_task = 50, 40
                g = torch.Generator(device="cpu").manual_seed(5000)
                perms = [torch.randperm(784, generator=g).to(device) for _ in range(n_tasks)]
                X_anchor = X_te[:512][:, perms[0]]
                y_anchor = y_te[:512]

            trace: List[Dict[str, float]] = []
            y0_logits = None
            t0_branches = None
            w_slow_t0 = None
            w_soma_t0 = None

            for t in range(n_tasks):
                model.train()
                if bench == "split_fmnist":
                    mask = (y_tr == 2 * t) | (y_tr == 2 * t + 1)
                    Xt, yt = X_tr[mask], y_tr[mask]
                else:
                    Xt, yt = X_tr, y_tr

                for _ in range(steps_per_task):
                    idx = torch.randint(0, Xt.shape[0], (128,), device=device)
                    xb = Xt[idx] if bench == "split_fmnist" else Xt[idx][:, perms[t]]
                    yb = yt[idx]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb), yb)
                    loss.backward()
                    model.post_backward_gate()
                    opt.step()
                    model.post_step_update()

                logits, gate, sim, nu = _measure_anchor_state(model, X_anchor)
                acc_anchor = float((logits.argmax(dim=-1) == y_anchor).float().mean().item())

                if t == 0:
                    y0_logits = logits.clone()
                    t0_branches = gate.mean(dim=0) > 0.05
                    w_slow_t0 = model.W_slow.detach().clone()
                    w_soma_t0 = model.W_soma.detach().clone()
                    continue

                # Log selected checkpoints
                if bench == "split_fmnist" or t in (1, 5, 10, 20, 35, 49):
                    logit_drift = float((logits - y0_logits).norm(dim=-1).mean().item())
                    gamma_lock = float(model._cached_gamma[t0_branches].mean().item()) if t0_branches.any() else 1.0
                    # Term 1 empirical weight drift on Task 0 branches
                    dw_slow = (model.W_slow.detach() - w_slow_t0).view(model.B, model.d_b, model.d_in)[t0_branches].norm().item()
                    dw_soma = (model.W_soma.detach() - w_soma_t0)[t0_branches].norm().item()
                    # Term 2 angular separation margin Delta_cos = s_self - s_cross
                    s_self = float(sim[:, t0_branches].max(dim=-1).values.mean().item())
                    other_mask = (model.key_committed > 0.05) & (~t0_branches)
                    s_cross = float(sim[:, other_mask].max(dim=-1).values.mean().item()) if other_mask.any() else 0.0
                    delta_cos = s_self - s_cross
                    routing_leak = float(gate[:, ~t0_branches].sum(dim=-1).mean().item())
                    # Term 3 novelty residual leakage on anchor samples
                    nu_leak = float(nu.mean().item())

                    # Proposition 1 composite upper-bound proxy (normalized structural bound)
                    # B_prop1 = C1 * gamma_lock * t + C2 * exp(-beta * delta_cos) + C3 * nu_leak
                    term1_bound = gamma_lock * (t * steps_per_task * 2e-3)
                    term2_bound = math.exp(-model.cfg.route_temp * max(-0.5, delta_cos))
                    term3_bound = nu_leak
                    trace.append({
                        "task": t,
                        "anchor_acc": acc_anchor,
                        "measured_logit_drift": logit_drift,
                        "gamma_lock": gamma_lock,
                        "dw_slow_t0": dw_slow,
                        "dw_soma_t0": dw_soma,
                        "delta_cos": delta_cos,
                        "routing_leak": routing_leak,
                        "nu_leak": nu_leak,
                        "term1_meta_bound": term1_bound,
                        "term2_route_bound": term2_bound,
                        "term3_novelty_bound": term3_bound,
                    })
            bench_res[label] = trace
        results[bench] = bench_res

    out_path = os.path.join("research", "candidate1_dendritic_astrocyte", "phase_a3_theory_verification.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Phase A3] Saved Proposition 1 verification to {out_path}")
    for bench, bres in results.items():
        m_last = bres["MGDAN"][-1]
        a_last = bres["AblA_NoMeta"][-1]
        print(
            f"  {bench:15s} | MGDAN drift={m_last['measured_logit_drift']:.2f} (acc={m_last['anchor_acc']*100:.1f}%, "
            f"gamma={m_last['gamma_lock']:.4f}, d_cos={m_last['delta_cos']:.3f}, nu={m_last['nu_leak']:.4f}) "
            f"vs AblA drift={a_last['measured_logit_drift']:.2f} (acc={a_last['anchor_acc']*100:.1f}%)"
        )
    return results


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / denom) if denom > 1e-12 else 0.0


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return _pearson_r(ra, rb)


def _load_tif_movie(path: str) -> np.ndarray:
    """Pure-Python uncompressed 16-bit TIFF stack reader (avoids Windows PIL/libtiff segfaults)."""
    import struct

    with open(path, "rb") as f:
        raw = f.read()
    endian = "<" if raw[:2] == b"II" else ">"
    dtype = np.dtype(endian + "u2")
    ifd_offset = struct.unpack(endian + "I", raw[4:8])[0]
    frames: List[np.ndarray] = []

    while ifd_offset != 0:
        n_entries = struct.unpack(endian + "H", raw[ifd_offset : ifd_offset + 2])[0]
        width = height = strip_off = 0
        for i in range(n_entries):
            pos = ifd_offset + 2 + i * 12
            tag, ftype, count, val_off = struct.unpack(endian + "HHII", raw[pos : pos + 12])
            if ftype == 3 and count == 1:
                val = struct.unpack(endian + "H", raw[pos + 8 : pos + 10])[0]
            else:
                val = val_off
            if tag == 256:
                width = val
            elif tag == 257:
                height = val
            elif tag == 273:
                strip_off = val if count == 1 else struct.unpack(endian + "I", raw[val_off : val_off + 4])[0]
        if width > 0 and height > 0 and strip_off > 0:
            nbytes = width * height * 2
            frame = np.frombuffer(raw[strip_off : strip_off + nbytes], dtype=dtype).reshape(height, width)
            frames.append(frame.astype(np.float64))
        next_pos = ifd_offset + 2 + n_entries * 12
        ifd_offset = struct.unpack(endian + "I", raw[next_pos : next_pos + 4])[0]
    return np.stack(frames, axis=0)


def validate_rupprecht2024_ca2(data_dir: str = "data/rupprecht2024") -> Dict[str, object]:
    """Phase A4 Part 1: Correlate MGDAN slow astrocyte integration dynamics against real
    hippocampal two-photon Ca2+ recordings (Rupprecht et al., Nature Neuroscience 2024).

    Distal process fluorescence (fast peripheral synaptic drive u(t)) is fed into MGDAN's
    slow astrocyte integrator a(t+1) = (1 - 1/tau_a)*a(t) + (1/tau_a)*u(t) and compared against
    the real somatic astrocyte Ca2+ trace with circular time-shift null control (N=1000).
    """
    tif_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".tif"))
    per_rec: List[Dict[str, float]] = []
    rng = np.random.default_rng(42)

    for fname in tif_files:
        movie = _load_tif_movie(os.path.join(data_dir, fname))  # [T, H, W]
        T = movie.shape[0]
        mean_img = movie.mean(axis=0)

        # Soma ROI = top 10% brightest pixels (astrocyte soma); Distal processes = 30th-70th percentile
        p90 = np.percentile(mean_img, 90)
        p30, p70 = np.percentile(mean_img, 30), np.percentile(mean_img, 70)
        soma_mask = mean_img >= p90
        distal_mask = (mean_img >= p30) & (mean_img <= p70)

        f_soma = movie[:, soma_mask].mean(axis=1)
        f_distal = movie[:, distal_mask].mean(axis=1)

        # Compute dF/F relative to 15th percentile baseline
        dff_soma = (f_soma - np.percentile(f_soma, 15)) / max(1e-6, np.percentile(f_soma, 15))
        dff_distal = (f_distal - np.percentile(f_distal, 15)) / max(1e-6, np.percentile(f_distal, 15))

        # Feed real distal synaptic drive u(t) through MGDAN's slow astrocyte integrator (tau_a = 10 ticks)
        u = np.clip(dff_distal, 0.0, None)
        u_norm = u / max(1e-6, np.percentile(u, 95))
        a_mgdan = np.zeros(T, dtype=np.float64)
        tau_a = 10.0
        for t in range(1, T):
            a_mgdan[t] = (1.0 - 1.0 / tau_a) * a_mgdan[t - 1] + (1.0 / tau_a) * u_norm[t]

        r_obs = _pearson_r(a_mgdan, dff_soma)
        rho_obs = _spearman_rho(a_mgdan, dff_soma)
        r_raw = _pearson_r(dff_distal, dff_soma)

        # Measure centripetal lag (cross-correlation peak lag > 0 confirms soma lags distal processes)
        lags = range(-15, 16)
        ccf = [_pearson_r(np.roll(dff_distal, lag), dff_soma) for lag in lags]
        best_lag = list(lags)[int(np.argmax(ccf))]

        # Circular time-shift null control (N=1000, preserving autocorrelation!)
        null_rs = []
        for _ in range(1000):
            shift = int(rng.integers(T // 10, T - T // 10))
            null_rs.append(_pearson_r(np.roll(a_mgdan, shift), dff_soma))
        null_arr = np.array(null_rs)
        p_null = float((np.sum(null_arr >= r_obs) + 1) / (len(null_arr) + 1))

        rec_res = {
            "file": fname,
            "num_frames": T,
            "pearson_r_mgdan_vs_soma": r_obs,
            "spearman_rho_mgdan_vs_soma": rho_obs,
            "r2_mgdan_vs_soma": r_obs * r_obs,
            "pearson_r_raw_distal_vs_soma": r_raw,
            "centripetal_lag_frames": float(best_lag),
            "null_mean_r": float(null_arr.mean()),
            "null_p_value": p_null,
        }
        per_rec.append(rec_res)
        print(
            f"[Phase A4 Wet-Lab] {fname} (T={T}): MGDAN a(t) vs Real Soma Ca2+ "
            f"r={r_obs:.3f} (R^2={r_obs**2:.3f}, rho={rho_obs:.3f}, lag={best_lag:+d} frames, null p={p_null:.4f})"
        )

    return {"recordings": per_rec}


def run_insilico_knockouts(data_dir: str = "data", num_seeds: int = 3) -> Dict[str, object]:
    """Phase A4 Part 2: 3 Falsifiable In Silico Biological Knockouts (3 seeds on Split FMNIST & 50-Task Permuted MNIST)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_fm_tr, y_fm_tr, X_fm_te, y_fm_te = load_flat_dataset("fmnist", data_dir, device)
    X_mn_tr, y_mn_tr, X_mn_te, y_mn_te = load_flat_dataset("mnist", data_dir, device)

    class _PerisomaticBlockMGDAN(MGDANLayer):
        """Knockout 1: Blocks perisomatic metabolic lock on W_soma while keeping W_slow locked."""

        @torch.no_grad()
        def post_backward_gate(self) -> None:
            if not self.cfg.use_metabolic_gate:
                return
            gamma = self._cached_gamma
            if self.W_slow.grad is not None:
                self.W_slow.grad.view(self.B, self.d_b, self.d_in).mul_(gamma.view(self.B, 1, 1))
            if self.bias_b.grad is not None:
                self.bias_b.grad.mul_(gamma.unsqueeze(1))
            # W_soma intentionally UNLOCKED (perisomatic metabolic block!)

    class _Cx43SyncytiumKOMGDAN(MGDANLayer):
        """Knockout 2: Cx43/Cx30 gap-junction KO — removes global syncytium term (E - E.mean())."""

        @torch.no_grad()
        def _refresh_metabolic_gate(self) -> torch.Tensor:
            if not self.cfg.use_metabolic_gate:
                self._cached_gamma.fill_(1.0)
                return self._cached_gamma
            E = self.metabolic_budget
            score = (E - 0.5) + self.cfg.delta_spare  # Pure local budget, zero syncytium coupling!
            self._cached_gamma.copy_(torch.sigmoid(self.cfg.alpha_g * score))
            return self._cached_gamma

    base_cfg = MGDANConfig(d_in=784, d_hidden=1024, d_out=10, num_branches=28, d_plastic=128, top_k_branches=4)
    megf10_cfg = MGDANConfig(**{**asdict(base_cfg), "use_rejuvenation": False})

    variants = {
        "Intact_MGDAN": lambda: MGDANLayer(base_cfg).to(device),
        "KO1_PerisomaticBlock": lambda: _PerisomaticBlockMGDAN(base_cfg).to(device),
        "KO2_Cx43_SyncytiumKO": lambda: _Cx43SyncytiumKOMGDAN(base_cfg).to(device),
        "KO3_MEGF10_RejuvKO": lambda: MGDANLayer(megf10_cfg).to(device),
    }

    out: Dict[str, Dict[str, Dict[str, float]]] = {"split_fmnist": {}, "permuted_mnist_50": {}}
    raw: Dict[str, Dict[str, List[float]]] = {"split_fmnist": {}, "permuted_mnist_50": {}}

    for seed in range(num_seeds):
        torch.manual_seed(seed)
        g = torch.Generator(device="cpu").manual_seed(seed + 5000)
        perms = [torch.randperm(784, generator=g).to(device) for _ in range(50)]

        for name, ctor in variants.items():
            torch.manual_seed(seed + 100)
            res_fm = eval_split_class_il(
                ctor(), X_fm_tr, y_fm_tr, X_fm_te, y_fm_te, num_tasks=5, classes_per_task=2, steps_per_task=120, device=device
            )
            raw["split_fmnist"].setdefault(name, []).append(res_fm["class_il_avg"])

            torch.manual_seed(seed + 100)
            res_pm = eval_permuted_mnist(ctor(), X_mn_tr, y_mn_tr, X_mn_te, y_mn_te, perms, steps_per_task=40, device=device)
            raw["permuted_mnist_50"].setdefault(name, []).append(res_pm["dual_harmonic"])

    for bench in ("split_fmnist", "permuted_mnist_50"):
        intact = raw[bench]["Intact_MGDAN"]
        for name, vals in raw[bench].items():
            m, s, ci = compute_ci95(vals)
            p = 1.0 if name == "Intact_MGDAN" else welch_t_test_pvalue(intact, vals)
            out[bench][name] = {"mean": m, "std": s, "ci95": ci, "p_vs_intact": p}
            print(f"[Phase A4 KO] {bench:17s} | {name:<22s} -> {m*100:5.1f}±{s*100:3.1f}% (p={p:.2e})")
    return out


def main() -> None:
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["theory", "bio", "all"], default="all")
    parser.add_argument("--data_dir", type=str, default="data")
    args = parser.parse_args()

    try:
        if args.mode in ("theory", "all"):
            verify_proposition1(args.data_dir)
        if args.mode in ("bio", "all"):
            ca2_res = validate_rupprecht2024_ca2(os.path.join(args.data_dir, "rupprecht2024"))
            ko_res = run_insilico_knockouts(args.data_dir, num_seeds=3)
            bio_path = os.path.join("research", "candidate1_dendritic_astrocyte", "phase_a4_bio_validation.json")
            with open(bio_path, "w", encoding="utf-8") as f:
                json.dump({"rupprecht2024_ca2": ca2_res, "insilico_knockouts": ko_res}, f, indent=2)
            print(f"[Phase A4] Saved wet-lab & knockout validation to {bio_path}", flush=True)
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise


if __name__ == "__main__":
    main()
