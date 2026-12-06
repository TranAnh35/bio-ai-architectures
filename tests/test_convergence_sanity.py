"""Zero-Trust Convergence Sanity Tests (Spec 03 & 04)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _make_separable_4class_split(n_tr_per_class: int = 80, n_te_per_class: int = 40, d: int = 16, seed: int = 701):
    g = torch.Generator().manual_seed(seed)
    centers = F.normalize(torch.randn(4, d, generator=g), dim=-1) * 3.5
    Xtr, ytr, Xte, yte = [], [], [], []
    for c in range(4):
        Xtr.append(centers[c] + 0.35 * torch.randn(n_tr_per_class, d, generator=g))
        ytr.append(torch.full((n_tr_per_class,), c, dtype=torch.long))
        Xte.append(centers[c] + 0.35 * torch.randn(n_te_per_class, d, generator=g))
        yte.append(torch.full((n_te_per_class,), c, dtype=torch.long))
    return torch.cat(Xtr, dim=0), torch.cat(ytr, dim=0), torch.cat(Xte, dim=0), torch.cat(yte, dim=0)


def test_dense_converges_with_cosine_schedule() -> None:
    """DenseMLP via protocols.eval_static_iid must converge cleanly (loss drop & acc > 0.85)."""
    from src.candidate1_mgdan.models_native import DenseMLP
    from src.candidate1_mgdan.protocols import eval_static_iid

    X_tr, y_tr, X_te, y_te = _make_separable_4class_split(80, 40, 16, seed=701)
    model = DenseMLP(d_in=16, d_hidden=64, d_out=4, num_layers=2)
    res = eval_static_iid(
        model, X_tr, y_tr, X_te, y_te, epochs=25, batch_size=32, lr=5e-3, device=torch.device("cpu")
    )
    assert res["iid_acc"] > 0.85, f"DenseMLP failed to converge: iid_acc={res['iid_acc']:.3f}"
    assert res["audit_stamp"].final_train_loss < 0.30, (
        f"DenseMLP train loss did not converge: {res['audit_stamp'].final_train_loss:.3f}"
    )


def test_ranpac_no_artificial_collapse_on_2task_class_il() -> None:
    """RanPAC via protocols.eval_split_class_il on 100% task data must retain old classes > 0.70."""
    from src.candidate1_mgdan.baselines_cl import RanPAC
    from src.candidate1_mgdan.protocols import eval_split_class_il

    X_tr, y_tr, X_te, y_te = _make_separable_4class_split(80, 40, 16, seed=703)
    model = RanPAC(d_in=16, d_out=4, d_proj=128, ridge_lambda=1.0)
    res = eval_split_class_il(
        model, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2,
        epochs_per_task=1, batch_size=32, lr=1e-3, device=torch.device("cpu"),
    )
    assert res["old_tasks_ret"] > 0.70, f"RanPAC collapsed on old task: old_tasks_ret={res['old_tasks_ret']:.3f}"
