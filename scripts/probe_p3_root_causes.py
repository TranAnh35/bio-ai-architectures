"""Root-Cause Micro-Experiments (Probes A, B, C) for P3 on Local RTX 3050 GPU.

Tests 3 focused hypotheses without modifying frozen `src/candidate1_mgdan/p3_syncytium.py`:
  - Probe A: Permuted MNIST 100 Tasks (long-horizon Loss of Plasticity: DenseMLP vs CBP vs P3).
  - Probe B: Eq. 2 Debt Distribution Variants (`e_norm` vs `log(1+e)` vs `sqrt(e)` vs `tau=200`)
             on Static CIFAR-100 & Split FMNIST (`M=32`, `M=64`).
  - Probe C: Solving TP (Inter-Task OOD Calibration) on Split FMNIST (ZERO `x_hat`, ZERO replay,
             ZERO `task_id` at eval): C0 Global CE vs C1 Cosine Head vs C2 Online Proto(h) vs
             C3 Batch-Active CE + Proto(h), comparing `DenseMLP` vs `P3_Full(M=32, alpha=50)`.

Usage:
  python scripts/probe_p3_root_causes.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.candidate1_mgdan import datasets, protocols  # noqa: E402
from src.candidate1_mgdan.baselines_cl import CBP  # noqa: E402
from src.candidate1_mgdan.models_native import ContinualModelBase, DenseMLP  # noqa: E402
from src.candidate1_mgdan.p3_syncytium import P3Net, _rms_norm  # noqa: E402


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Probe B Helper: Subclass P3Net to test Eq. 2 debt normalization variants
# ---------------------------------------------------------------------------
class P3DebtVariant(P3Net):
    def __init__(self, *args: Any, debt_mode: str = "linear", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.debt_mode = debt_mode

    @torch.no_grad()
    def post_step_update(self) -> None:
        for lyr in self.layers:
            a_tilde, gamma = lyr.compute_homeostatic_gamma()
            if lyr.alpha > 0.0 and lyr._w_prev is not None:
                dw = lyr.W - lyr._w_prev
                lam = torch.expm1((lyr.alpha * a_tilde).clamp(max=16.0))
                u_tilde = torch.sqrt(lam).unsqueeze(-1) * lyr.U
                eye_m = torch.eye(lyr.M, device=lyr.U.device, dtype=lyr.U.dtype)
                s_m = eye_m + (u_tilde @ u_tilde.t())
                solved = torch.linalg.solve(s_m, (dw @ u_tilde.t()).t()).t()
                lyr.W.copy_(lyr._w_prev + (dw - solved @ u_tilde))
                lyr._w_prev = None
            if lyr.alpha > 0.0 and lyr.use_modulation and lyr._b_prev is not None:
                db = lyr.B - lyr._b_prev
                lyr.B.copy_(lyr._b_prev + db * gamma.unsqueeze(0))
                lyr._b_prev = None

            if lyr._last_x_hat is None:
                continue
            x_hat = lyr._last_x_hat
            lyr._last_x_hat = None
            inv_b = 1.0 / float(max(1, x_hat.shape[0]))
            r = x_hat @ lyr.U.t()
            e = r.pow(2).mean(dim=0)
            rtx = (r.t() @ x_hat) * inv_b
            rtr_tril = torch.tril((r.t() @ r) * inv_b)
            u_new = lyr.U + (gamma / lyr.tau).unsqueeze(-1) * (rtx - (rtr_tril @ lyr.U))
            lyr.U.copy_(F.normalize(u_new, dim=-1, eps=1e-8))

            if self.debt_mode == "log":
                e_eff = torch.log1p(e)
            elif self.debt_mode == "sqrt":
                e_eff = torch.sqrt(e + 1e-8)
            else:
                e_eff = e
            lyr.a.add_((1.0 / lyr.tau) * gamma * (e_eff / (e_eff.sum() + 1e-8)))


# ---------------------------------------------------------------------------
# Probe C Helpers: Cosine Head, Online Hidden Prototype TP (10 KB, zero x_hat),
# and Batch-Active CE (zero task_id, reads only labels in current mini-batch).
# ---------------------------------------------------------------------------
class CosineHeadWrapper(ContinualModelBase):
    """Row-normalized cosine output weights (Synaptic Scaling) on top of backbone hidden `h`."""

    def __init__(self, base: ContinualModelBase, d_hidden: int, d_out: int, scale: float = 15.0) -> None:
        super().__init__()
        self.base = base
        self.scale = float(scale)
        self.head_w = nn.Parameter(torch.empty(d_out, d_hidden))
        nn.init.kaiming_uniform_(self.head_w, a=5**0.5)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        x_flat = x.reshape(x.shape[0], -1) if x.ndim > 2 else x
        if isinstance(self.base, P3Net):
            cur = x_flat
            q = None
            for lyr in self.base.layers[:-1]:
                cur, q = lyr(cur, prev_q=q)
            h_grad = cur
            self.base._last_hidden = h_grad.detach()
        else:
            h_grad = self.base.in_norm(self.base._act_fn(self.base.in_proj(x_flat)))
            for fc, norm in zip(self.base.hidden_layers, self.base.hidden_norms):
                if self.base.alpha_res != 0.0:
                    h_grad = norm(h_grad + self.base.alpha_res * self.base._act_fn(fc(h_grad)))
                else:
                    h_grad = norm(self.base._act_fn(fc(h_grad)))
            self.base._last_h = h_grad.detach()
        return self.scale * F.linear(F.normalize(_rms_norm(h_grad), dim=-1), F.normalize(self.head_w, dim=-1))

    def post_backward_gate(self) -> None:
        self.base.post_backward_gate()

    def post_step_update(self) -> None:
        self.base.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()


class OnlineProtoWrapper(ContinualModelBase):
    """Online EMA class prototypes `mu_c` (10 KB) strictly on hidden `h` (ZERO x_hat, ZERO replay)."""

    def __init__(
        self,
        base: ContinualModelBase,
        d_hidden: int,
        d_out: int,
        batch_active_ce: bool = False,
        ema_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.d_out = d_out
        self.batch_active_ce = batch_active_ce
        self.ema_momentum = ema_momentum
        self.register_buffer("proto", torch.zeros(d_out, d_hidden))
        self.register_buffer("proto_seen", torch.zeros(d_out))

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        logits = self.base(x)
        if self.training or float(self.proto_seen.sum().item()) < 0.5:
            return logits
        h = self.base.get_last_hidden()
        assert h is not None
        h_n = F.normalize(h, dim=-1, eps=1e-6)
        p_n = F.normalize(self.proto, dim=-1, eps=1e-6)
        return h_n @ p_n.t()

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self.batch_active_ce:
            return F.cross_entropy(logits, targets)
        present = torch.unique(targets)
        sub_logits = logits.index_select(dim=1, index=present)
        # Map global class labels in `targets` to local indices in `present`
        local_y = (targets.unsqueeze(1) == present.unsqueeze(0)).long().argmax(dim=1)
        return F.cross_entropy(sub_logits, local_y)

    @torch.no_grad()
    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        h = self.base.get_last_hidden()
        if h is None:
            return
        h_n = F.normalize(h.detach(), dim=-1, eps=1e-6)
        for c in torch.unique(yb):
            ci = int(c.item())
            m = yb == c
            mean_h = F.normalize(h_n[m].mean(dim=0), dim=-1, eps=1e-6)
            if float(self.proto_seen[ci].item()) < 0.5:
                self.proto[ci].copy_(mean_h)
                self.proto_seen[ci] = 1.0
            else:
                self.proto[ci].mul_(1.0 - self.ema_momentum).add_(self.ema_momentum * mean_h)

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        self.base.eval()
        with torch.no_grad():
            hs = []
            for i in range(0, len(x_task), 512):
                self.base(x_task[i : i + 512])
                h = self.base.get_last_hidden()
                if h is not None:
                    hs.append(F.normalize(h, dim=-1, eps=1e-6))
            h_all = torch.cat(hs, dim=0)
            for c in torch.unique(y_task):
                ci = int(c.item())
                self.proto[ci].copy_(F.normalize(h_all[y_task == c].mean(dim=0), dim=-1, eps=1e-6))
                self.proto_seen[ci] = 1.0
        self.base.train()

    def post_backward_gate(self) -> None:
        self.base.post_backward_gate()

    def post_step_update(self) -> None:
        self.base.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()


@torch.no_grad()
def _eval_split_diagnostics(
    model: ContinualModelBase, X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor
) -> Dict[str, Any]:
    model.eval()
    logits = model(X_te)
    h_te = model.get_last_hidden()
    h_tr_list = []
    for i in range(0, len(X_tr), 512):
        model(X_tr[i : i + 512])
        h_tr_list.append(model.get_last_hidden())
    h_tr = torch.cat(h_tr_list, dim=0)
    cil, til = [], []
    for t in range(5):
        mask = (y_te >= 2 * t) & (y_te < 2 * t + 2)
        lt, yt = logits[mask], y_te[mask]
        cil.append(float((lt.argmax(-1) == yt).float().mean()))
        til.append(float(((lt[:, 2 * t : 2 * t + 2].argmax(-1) + 2 * t) == yt).float().mean()))
    H_tr = F.normalize(h_tr, dim=-1)
    H_te = F.normalize(h_te, dim=-1)
    Y_oh = F.one_hot(y_tr, 10).float()
    W_lp = torch.linalg.solve(H_tr.t() @ H_tr + torch.eye(H_tr.shape[1], device=H_tr.device), H_tr.t() @ Y_oh)
    lp_acc = float(((H_te @ W_lp).argmax(-1) == y_te).float().mean())
    locked = None
    base_m = getattr(model, "base", model)
    if isinstance(base_m, P3Net):
        locked = [int((lyr.compute_homeostatic_gamma()[1] < 0.1).sum().item()) for lyr in base_m.layers]
    return {
        "class_il_avg": sum(cil) / 5.0,
        "task_il_avg": sum(til) / 5.0,
        "linear_probe": lp_acc,
        "locked_modes": locked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="P3 Root-Cause Probes A/B/C.")
    parser.add_argument("--probes", nargs="+", default=["A", "B", "C"], help="Probes to run (A, B, C).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    data_dir = str(REPO_ROOT / "data")
    out_path = REPO_ROOT / "research" / "candidate1_dendritic_astrocyte" / "p3_probes_results.json"
    out: Dict[str, Any] = {"commit": _git_short_sha(), "device": dev_name, "probes": {}}
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            out["probes"].update(prev.get("probes", {}))
        except Exception:
            pass
    print(f"P3 Root-Cause Probes {args.probes} | commit={out['commit']} | device={dev_name}", flush=True)

    # ------------------------------------------------------------------
    # Probe A: Permuted MNIST 100 Tasks
    # ------------------------------------------------------------------
    if "A" in args.probes:
        print("\n=== [Probe A] Permuted MNIST 100 Tasks (seed=0) ===", flush=True)
        Xm_tr, ym_tr, Xm_te, ym_te = datasets.load_flat_dataset("mnist", data_dir, device)
        gen = torch.Generator(device="cpu").manual_seed(1000)
        perms = [torch.randperm(784, generator=gen).to(device) for _ in range(100)]
        probe_a: Dict[str, Any] = {}
        for name, fn in [
            ("DenseMLP", lambda: DenseMLP(784, 256, 10, num_layers=2)),
            ("CBP(2-layer)", lambda: CBP(784, 256, 10, num_layers=2)),
            ("P3_Full(M=16)", lambda: P3Net(784, 256, 10, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0)),
            ("P3_Full(M=32)", lambda: P3Net(784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0)),
        ]:
            t0 = time.perf_counter()
            torch.manual_seed(0)
            m = fn().to(device)
            res = protocols.eval_plasticity_stress(
                m, Xm_tr, ym_tr, Xm_te, ym_te, perms=perms, epochs_per_task=1, batch_size=128, lr=1e-2,
                device=device, optimizer_type="adam",
            )
            rec = {
                "early_plasticity": res["early_plasticity"],
                "late_plasticity": res["late_plasticity"],
                "plasticity_drop": res["plasticity_drop"],
                "dormant_ratio": res["dormant_ratio"],
                "effective_rank": res["effective_rank"],
                "total_mem_kb": res["total_mem_kb"],
                "ms_per_step": res["ms_per_step"],
            }
            probe_a[name] = rec
            print(
                f"  {name:16s} | early={rec['early_plasticity']*100:5.2f}% | late={rec['late_plasticity']*100:5.2f}% | "
                f"drop={rec['plasticity_drop']*100:+5.2f}% | rank={rec['effective_rank']:5.1f} | "
                f"mem={rec['total_mem_kb']:5.0f}KB | ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        out["probes"]["probe_a_permuted100"] = probe_a

    # ------------------------------------------------------------------
    # Probe B: Eq. 2 Debt Distribution Variants (CIFAR-100 & Split FMNIST)
    # ------------------------------------------------------------------
    Xf_tr = yf_tr = Xf_te = yf_te = None
    if "B" in args.probes or "C" in args.probes:
        Xf_tr, yf_tr, Xf_te, yf_te = datasets.load_flat_dataset("fmnist", data_dir, device)

    if "B" in args.probes:
        print("\n=== [Probe B] Eq. 2 Debt Variants (CIFAR-100 IID + Split FMNIST) ===", flush=True)
        Z_tr, y_tr, Z_te, y_te = datasets.load_cifar100_features(data_dir, "resnet18", device)
        assert Xf_tr is not None and yf_tr is not None and Xf_te is not None and yf_te is not None
        probe_b: Dict[str, Any] = {"cifar100": {}, "split_fmnist": {}}

        torch.manual_seed(0)
        r_dm = protocols.eval_static_iid(
            DenseMLP(512, 256, 100, 2).to(device), Z_tr, y_tr, Z_te, y_te, epochs=10, batch_size=128, lr=2e-3, device=device
        )
        probe_b["cifar100"]["DenseMLP"] = {"iid_acc": r_dm["iid_acc"], "effective_rank": r_dm["effective_rank"]}
        print(f"  [CIFAR100] DenseMLP         | acc={r_dm['iid_acc']*100:5.2f}% | rank={r_dm['effective_rank']:5.1f}", flush=True)

        for label, mode, tau_v in [
            ("B0_linear_tau50", "linear", 50.0),
            ("B1_log_tau50", "log", 50.0),
            ("B2_sqrt_tau50", "sqrt", 50.0),
            ("B3_linear_tau200", "linear", 200.0),
        ]:
            torch.manual_seed(0)
            mc = P3DebtVariant(512, 256, 100, 2, 16, tau=tau_v, alpha=10.0, debt_mode=mode).to(device)
            rc = protocols.eval_static_iid(mc, Z_tr, y_tr, Z_te, y_te, epochs=10, batch_size=128, lr=2e-3, device=device)
            probe_b["cifar100"][label] = {"iid_acc": rc["iid_acc"], "effective_rank": rc["effective_rank"]}
            print(f"  [CIFAR100] {label:16s} | acc={rc['iid_acc']*100:5.2f}% | rank={rc['effective_rank']:5.1f}", flush=True)

            for m_val in (32, 64):
                torch.manual_seed(0)
                mf = P3DebtVariant(784, 256, 10, 2, m_val, tau=tau_v, alpha=10.0, debt_mode=mode).to(device)
                protocols.eval_split_class_il(mf, Xf_tr, yf_tr, Xf_te, yf_te, 5, 2, 4, 128, 2e-3, device)
                diag = _eval_split_diagnostics(mf, Xf_tr, yf_tr, Xf_te, yf_te)
                key = f"{label}_M{m_val}"
                probe_b["split_fmnist"][key] = diag
                print(
                    f"  [FMNIST]   {key:20s} | CIL={diag['class_il_avg']*100:5.2f}% | TIL={diag['task_il_avg']*100:5.2f}% | "
                    f"LP={diag['linear_probe']*100:5.2f}% | locked={diag['locked_modes']}/{m_val}",
                    flush=True,
                )
        out["probes"]["probe_b_debt_variants"] = probe_b

    # ------------------------------------------------------------------
    # Probe C: Solving TP (OOD Calibration) on Split FMNIST (ZERO x_hat)
    # ------------------------------------------------------------------
    if "C" in args.probes:
        print("\n=== [Probe C] Solving TP on Split FMNIST (ZERO x_hat, ZERO replay) ===", flush=True)
        assert Xf_tr is not None and yf_tr is not None and Xf_te is not None and yf_te is not None
        probe_c: Dict[str, Any] = {}
        configs = [
            ("C0_Dense_CE", lambda: DenseMLP(784, 256, 10, 2)),
            ("C0_P3_CE", lambda: P3Net(784, 256, 10, 2, 32, tau=50.0, alpha=50.0)),
            ("C1_Dense_CosHead", lambda: CosineHeadWrapper(DenseMLP(784, 256, 10, 2), 256, 10)),
            ("C1_P3_CosHead", lambda: CosineHeadWrapper(P3Net(784, 256, 10, 2, 32, tau=50.0, alpha=50.0), 256, 10)),
            ("C2_Dense_ProtoTP", lambda: OnlineProtoWrapper(DenseMLP(784, 256, 10, 2), 256, 10, batch_active_ce=False)),
            (
                "C2_P3_ProtoTP",
                lambda: OnlineProtoWrapper(P3Net(784, 256, 10, 2, 32, tau=50.0, alpha=50.0), 256, 10, batch_active_ce=False),
            ),
            ("C3_Dense_BatchCE+Proto", lambda: OnlineProtoWrapper(DenseMLP(784, 256, 10, 2), 256, 10, batch_active_ce=True)),
            (
                "C3_P3_BatchCE+Proto",
                lambda: OnlineProtoWrapper(P3Net(784, 256, 10, 2, 32, tau=50.0, alpha=50.0), 256, 10, batch_active_ce=True),
            ),
        ]
        for name, fn in configs:
            torch.manual_seed(0)
            m = fn().to(device)
            res = protocols.eval_split_class_il(m, Xf_tr, yf_tr, Xf_te, yf_te, 5, 2, 4, 128, 2e-3, device)
            diag = _eval_split_diagnostics(m, Xf_tr, yf_tr, Xf_te, yf_te)
            diag["total_mem_kb"] = res["total_mem_kb"]
            probe_c[name] = diag
            print(
                f"  {name:24s} | CIL={diag['class_il_avg']*100:5.2f}% | TIL={diag['task_il_avg']*100:5.2f}% | "
                f"LP={diag['linear_probe']*100:5.2f}% | mem={diag['total_mem_kb']:5.0f}KB",
                flush=True,
            )
        out["probes"]["probe_c_tp_calibration"] = probe_c

    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved probe results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
