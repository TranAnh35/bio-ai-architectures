"""Task 21 Tests: Permuted Row-Sequential MNIST (`~130k`, 3 Hidden Layers) & Guardrails."""

from __future__ import annotations

import torch

from src.tdan.baselines.scaled_models import (
    ScaledDenseMLP,
    ScaledEPropRSNN,
    ScaledGRU,
    match_scaled_width,
)
from src.tdan.core import TDANCore
from src.tdan.pmnist_benchmark import (
    build_permuted_row_mnist,
    compute_kolen_pollack_alignment,
    compute_multiclass_acc_f1,
    train_eval_tdan_pmnist,
)


def test_pmnist_deterministic_perm_and_train_only_norm() -> None:
    g = torch.Generator().manual_seed(42)
    tr_img = torch.rand(60, 784, generator=g)
    tr_lbl = torch.randint(0, 10, (60,), generator=g)
    te_img = torch.rand(20, 784, generator=g) + 5.0  # shifted test distribution
    te_lbl = torch.randint(0, 10, (20,), generator=g)

    ds1 = build_permuted_row_mnist(tr_img, tr_lbl, te_img, te_lbl, val_fraction=0.2)
    ds2 = build_permuted_row_mnist(tr_img, tr_lbl, te_img, te_lbl, val_fraction=0.2)

    assert torch.equal(ds1.train_x, ds2.train_x)
    assert ds1.train_x.shape == (48, 28, 28)
    assert ds1.val_x.shape == (12, 28, 28)
    assert ds1.test_x.shape == (20, 28, 28)
    # Train split is ~zero-mean; shifted test split stays shifted (proves train-only norm)
    assert abs(float(ds1.train_x.mean())) < 1e-4
    assert float(ds1.test_x.mean()) > 10.0


def test_pmnist_parameter_parity_3_hidden_layers() -> None:
    dims = (28, 160, 128, 96, 10)
    core = TDANCore(dims=dims, lr=0.02, num_branches=4, num_astrocytes=6, seed=0)
    target = core.count_learnable_params()
    assert 100_000 <= target <= 250_000, f"Expected 100k-250k params, got {target}"

    w_mlp = match_scaled_width(target, lambda w: ScaledDenseMLP(28, w, 10), max_w=8192)
    w_gru = match_scaled_width(target, lambda w: ScaledGRU(28, w, 10))
    w_eprop = match_scaled_width(target, lambda w: ScaledEPropRSNN(28, w, 10))

    peers = {
        "DenseMLP": ScaledDenseMLP(28, w_mlp, 10).count_learnable_params(),
        "SmallGRU": ScaledGRU(28, w_gru, 10).count_learnable_params(),
        "EPropRSNN": ScaledEPropRSNN(28, w_eprop, 10).count_learnable_params(),
        "wo_Dendrite": TDANCore(dims=(28, 336, 268, 200, 10), ablation="wo_dendrite").count_learnable_params(),
    }
    for name, p in peers.items():
        rel_diff = abs(p - target) / float(target)
        assert rel_diff <= 0.05, f"{name} param mismatch {p} vs {target} ({rel_diff:.4f})"


def test_pmnist_smoke_train_and_kp_alignment() -> None:
    g = torch.Generator().manual_seed(7)
    tr_img = torch.rand(64, 784, generator=g)
    tr_lbl = torch.randint(0, 10, (64,), generator=g)
    te_img = torch.rand(16, 784, generator=g)
    te_lbl = torch.randint(0, 10, (16,), generator=g)
    ds = build_permuted_row_mnist(tr_img, tr_lbl, te_img, te_lbl, val_fraction=0.25)

    res = train_eval_tdan_pmnist(
        ds,
        dims=(28, 32, 24, 16, 10),
        ablation="none",
        seed=0,
        epochs=1,
        batch_size=16,
        device=torch.device("cpu"),
    )
    assert 0.0 <= float(res["test_acc"]) <= 1.0
    assert 0.0 <= float(res["macro_f1"]) <= 1.0
    assert len(res["kp_cos_layers"]) == 4  # type: ignore[arg-type]

    acc, f1 = compute_multiclass_acc_f1(torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 2, 3]), n_classes=4)
    assert acc == 1.0 and f1 == 1.0

    m = TDANCore(dims=(28, 32, 24, 16, 10), seed=0)
    cos = compute_kolen_pollack_alignment(m)
    assert len(cos) == 4
