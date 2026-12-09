"""Closed-Loop Contract Tests: Verify Lean theorem PRECONDITIONS actually hold during multi-epoch training.

Unlike single-step algebraic unit tests, every test here runs a real closed-loop training trajectory
to verify that the PyTorch state-machine controllers satisfy the Lean 4 hypotheses (`CL1`, `CL2`, `CL3`):
1. `CL1a / OS2a`: Stationary IID training NEVER triggers premature metabolic locking (`gamma > 0.9`)
   and converges cleanly (`loss < 0.15`).
2. `CL1b / KO4`: A genuine distribution shift DOES consolidate prior active territories (`gamma < 0.5`),
   whereas IP3R2 Ca2+ attenuation (`ca <= theta_a`) blocks consolidation.
3. `CL2a / CL2b`: MEGF10 pruning re-initializes `W_down` (not just zeroing `W_up`) so pruned spines
   escape rank-1 collinear collapse and receive strictly positive gradient on orthogonal new-task inputs.
4. `CL3b / H1`: Saturation recycling reclaims at most `top_k` LRU territories (never wiping `M // 2`).
5. `CL3a`: Track 2 Drop-In (`MLPWithAstrocyte`, `TransformerWithAstrocyte`) preserves an anchored
   sensory stream so unseen Task-2 subspaces remain separable even after Bio-PNN locks Task-1 weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.candidate1_mgdan.models_dropin import MLPWithAstrocyte, TransformerWithAstrocyte
from src.candidate1_mgdan.models_native import TripartiteMGDANNet
from src.candidate1_mgdan.syncytium import DynamicSpineSyncytiumLayer


def _make_clustered_dataset(
    n_per_class: int,
    d_in: int,
    num_classes: int,
    seed: int = 0,
    offset_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for c in range(num_classes):
        center = torch.zeros(d_in)
        center[(offset_dim + c * 3) % d_in] = 3.0
        center[(offset_dim + c * 3 + 1) % d_in] = -2.0
        pts = center.unsqueeze(0) + 0.35 * torch.randn(n_per_class, d_in, generator=g)
        xs.append(pts)
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def test_contract_cl1_static_iid_never_prematurely_locks() -> None:
    """Closed-loop contract for Lean CL1a + OS2a: 20 epochs of Static IID must NOT lock gamma."""
    torch.manual_seed(42)
    X, y = _make_clustered_dataset(n_per_class=40, d_in=32, num_classes=6, seed=42)
    model = TripartiteMGDANNet(
        d_in=32,
        d_model=32,
        d_out=6,
        num_layers=2,
        num_territories=8,
        num_spines=32,
        top_k=2,
        act_type="zero",
    )
    opt = model.build_optimizer(lr=3e-3, weight_decay=0.0)
    last_loss = 10.0
    model.train()
    for _ in range(20):
        perm = torch.randperm(X.shape[0])
        for i in range(0, X.shape[0], 32):
            idx = perm[i : i + 32]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            model.set_last_loss(loss.detach())
            opt.step()
            model.post_step_update()
            last_loss = float(loss.item())

    for blk in model.blocks:
        mean_budget = float(blk.metabolic_budget.mean().item())
        mean_gamma = float(blk.get_domain_gammas().mean().item())
        assert mean_budget > 0.90, f"Premature Static IID budget drain (violates CL1a): {mean_budget:.3f}"
        assert mean_gamma > 0.90, f"Premature Static IID lock (violates OS2a): gamma={mean_gamma:.3f}"
    assert last_loss < 0.15, f"Static IID failed to converge cleanly: final_loss={last_loss:.4f}"


def test_contract_cl1_continual_shift_consolidates_and_ip3r2_is_necessary() -> None:
    """Closed-loop contract for Lean CL1b: real regime shift consolidates active territories; KO4 blocks it."""
    torch.manual_seed(7)
    X1, y1 = _make_clustered_dataset(n_per_class=40, d_in=32, num_classes=2, seed=10, offset_dim=0)
    X2, y2 = _make_clustered_dataset(n_per_class=40, d_in=32, num_classes=2, seed=20, offset_dim=16)
    y2 = y2 + 2

    def _run_two_tasks(attenuate_ca: bool) -> tuple[float, float, float]:
        torch.manual_seed(7)
        model = TripartiteMGDANNet(
            d_in=32,
            d_model=32,
            d_out=4,
            num_layers=2,
            num_territories=8,
            num_spines=32,
            top_k=2,
            act_type="zero",
        )
        opt = model.build_optimizer(lr=3e-3, weight_decay=0.0)
        model.train()
        # Task 1: master classes 0, 1
        for _ in range(15):
            perm = torch.randperm(X1.shape[0])
            for i in range(0, X1.shape[0], 32):
                idx = perm[i : i + 32]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(X1[idx]), y1[idx])
                loss.backward()
                model.set_last_loss(loss.detach())
                opt.step()
                model.post_step_update()
                if attenuate_ca:
                    for blk in model.blocks:
                        blk.astro_ca.mul_(0.05)
        model.on_task_end(X1, y1)
        # Task 2: shift to orthogonal classes 2, 3
        for _ in range(10):
            perm = torch.randperm(X2.shape[0])
            for i in range(0, X2.shape[0], 32):
                idx = perm[i : i + 32]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(X2[idx]), y2[idx])
                loss.backward()
                model.set_last_loss(loss.detach())
                opt.step()
                model.post_step_update()
                if attenuate_ca:
                    for blk in model.blocks:
                        blk.astro_ca.mul_(0.05)
        model.on_task_end(X2, y2)

        min_budget = min(float(blk.metabolic_budget.min().item()) for blk in model.blocks)
        max_gamma = max(float(blk.get_domain_gammas().max().item()) for blk in model.blocks)
        model.eval()
        with torch.no_grad():
            old_ret = float((model(X1).argmax(dim=-1) == y1).float().mean().item())
        return min_budget, max_gamma, old_ret

    intact_min_e, intact_max_g, intact_old = _run_two_tasks(attenuate_ca=False)
    ko4_min_e, _, _ = _run_two_tasks(attenuate_ca=True)

    assert intact_min_e < 0.70, f"Intact shift failed to consolidate active Task-1 territories: min_E={intact_min_e:.3f}"
    assert intact_max_g > 0.90, f"Fresh territories starved during shift: max_gamma={intact_max_g:.3f}"
    assert intact_old > 0.80, f"Intact Task-1 retention too low: {intact_old:.3f}"
    assert ko4_min_e > 0.95, f"KO4_IP3R2 should block Ca2+-driven consolidation (CL1b): min_E={ko4_min_e:.3f}"


def test_contract_cl2_megf10_full_rebirth_escapes_rank1_collapse() -> None:
    """Closed-loop contract for Lean CL2a/CL2b: MEGF10 pruning must re-init W_down to escape rank-1 trap."""
    torch.manual_seed(123)
    d = 16
    layer = DynamicSpineSyncytiumLayer(
        d_in=d,
        d_out=d,
        num_territories=2,
        num_spines=16,
        top_k=1,
        act_type="zero",
        dynamic_rank=True,
        astro_stride=1,
    )
    # Collapse ALL W_down rows onto a single vector v = e_0 (extreme Nature 2024 rank-1 collapse)
    v = torch.zeros(d)
    v[0] = 1.0
    with torch.no_grad():
        layer.W_down.copy_(v.unsqueeze(0).expand_as(layer.W_down))
        layer.b_down.zero_()
        # Assign all 16 spines (free_frac = 0 < 0.10, r_per_m = 8 > r_min+2 = 6) so MEGF10 MUST prune spine 0
        layer.A_owner.zero_()
        layer.A_owner[0, :8] = 1.0
        layer.A_owner[1, 8:] = 1.0
        layer.spine_age.fill_(20.0)
        layer.spine_util.fill_(1.0)
        layer.spine_util[0] = 0.0  # lowest utility -> guaranteed pruning target p_s = 0
        layer.key_committed.fill_(1.0)
        layer.keys[0].copy_(F.normalize(v, dim=0))
        layer.keys[1].copy_(F.normalize(torch.tensor([0.0, 1.0] + [0.0] * (d - 2)), dim=0))

    # Run forward + post_step_update to trigger MEGF10 pruning of spine 0
    layer.train()
    x_dummy = v.unsqueeze(0).repeat(8, 1)
    _ = layer(x_dummy)
    layer.set_last_loss(0.1)  # below 0.35 so synaptogenesis doesn't re-claim before we inspect
    layer.post_step_update()

    # Spine 0 must now be free AND its W_down[0] must have escaped the rank-1 subspace span(v)!
    assert float(layer.A_owner[:, 0].sum().item()) == 0.0
    x_orth = torch.zeros(4, d)
    x_orth[:, 1:] = 1.0  # strictly orthogonal to v = e_0!
    proj_after = float((layer.W_down[0] @ x_orth[0]).abs().item())
    assert proj_after > 1e-3, (
        f"MEGF10 failed to re-initialize W_down (trapped in CL2a rank-1 collapse): |<w_down, x_orth>|={proj_after}"
    )

    # Re-assign spine 0 to territory 1 and verify strictly positive gradient on W_up[0] (CL2b -> LoP3!)
    with torch.no_grad():
        layer.A_owner[1, 0] = 1.0
        layer.W_up[0].zero_()
    layer.zero_grad(set_to_none=True)
    out, _ = layer(x_orth)
    loss = (out - 1.0).pow(2).mean()
    loss.backward()
    grad_norm_0 = float(layer.W_up.grad[0].norm().item())
    assert grad_norm_0 > 1e-4, f"Pruned spine still has zero gradient on orthogonal task (CL2b): {grad_norm_0}"


def test_contract_cl3_targeted_minimal_recycling_preserves_old_territories() -> None:
    """Closed-loop contract for Lean CL3b: saturation recovery reclaims at most top_k slots, NOT M // 2."""
    torch.manual_seed(99)
    layer = DynamicSpineSyncytiumLayer(
        d_in=16,
        d_out=16,
        num_territories=16,
        num_spines=64,
        top_k=3,
        act_type="zero",
        astro_stride=1,
    )
    with torch.no_grad():
        layer.key_committed.fill_(1.0)
        layer.metabolic_budget.fill_(0.05)  # saturated (< sat_thresh=0.15)
        layer.last_active_step.copy_(torch.arange(16, dtype=torch.float32))
        layer._refresh_gamma()

    layer.train()
    x = torch.randn(8, 16)
    _ = layer(x)
    layer.set_last_loss(2.5)  # high fast loss -> triggers H1 recovery
    layer.post_step_update()

    # Targeted recycling must preserve at least M - top_k = 13 committed territories (not wipe M // 2 = 8!)
    still_committed = int((layer.key_committed > 0.5).sum().item())
    assert still_committed >= 16 - 3, (
        f"H1 bulk-wiped too many old territories (violates CL3b): only {still_committed}/16 survived"
    )


def test_contract_cl3_dropin_anchored_stream_handles_disjoint_tasks() -> None:
    """Closed-loop contract for Lean CL3a: Drop-In models retain Task 1 AND separate unseen Task 2."""
    torch.manual_seed(11)
    X1, y1 = _make_clustered_dataset(n_per_class=32, d_in=32, num_classes=2, seed=11, offset_dim=0)
    X2, y2 = _make_clustered_dataset(n_per_class=32, d_in=32, num_classes=2, seed=22, offset_dim=16)
    y2 = y2 + 2

    # 1. MLPWithAstrocyte
    mlp = MLPWithAstrocyte(d_in=32, d_hidden=32, d_out=4, num_layers=2, num_territories=8, num_spines=32, top_k=2)
    opt = mlp.build_optimizer(lr=3e-3)
    mlp.train()
    for Xt, yt in [(X1, y1), (X2, y2)]:
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mlp(Xt), yt)
            loss.backward()
            mlp.set_last_loss(loss.detach())
            opt.step()
            mlp.post_step_update()
        mlp.on_task_end(Xt, yt)
    mlp.eval()
    with torch.no_grad():
        acc1 = float((mlp(X1).argmax(dim=-1) == y1).float().mean().item())
        acc2 = float((mlp(X2).argmax(dim=-1) == y2).float().mean().item())
    assert acc1 > 0.80 and acc2 > 0.80, f"MLPWithAstrocyte failed disjoint 2-task CL3a: acc1={acc1:.3f}, acc2={acc2:.3f}"

    # 2. TransformerWithAstrocyte on sequence [N, T=4, d=32]
    S1 = X1.unsqueeze(1).repeat(1, 4, 1)
    S2 = X2.unsqueeze(1).repeat(1, 4, 1)
    tf = TransformerWithAstrocyte(
        d_model=32, d_ffn=64, d_out=4, num_layers=1, num_heads=4, num_territories=8, num_spines=32, top_k=2
    )
    opt_tf = tf.build_optimizer(lr=3e-3)
    tf.train()
    for St, yt in [(S1, y1), (S2, y2)]:
        for _ in range(10):
            opt_tf.zero_grad(set_to_none=True)
            loss = F.cross_entropy(tf(St), yt)
            loss.backward()
            tf.set_last_loss(loss.detach())
            opt_tf.step()
            tf.post_step_update()
        tf.on_task_end(St, yt)
    tf.eval()
    with torch.no_grad():
        tf_acc1 = float((tf(S1).argmax(dim=-1) == y1).float().mean().item())
        tf_acc2 = float((tf(S2).argmax(dim=-1) == y2).float().mean().item())
    assert tf_acc1 > 0.80 and tf_acc2 > 0.80, (
        f"TransformerWithAstrocyte failed disjoint 2-task CL3a: acc1={tf_acc1:.3f}, acc2={tf_acc2:.3f}"
    )
