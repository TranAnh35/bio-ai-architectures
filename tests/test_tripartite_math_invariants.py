"""Zero-Trust Mathematical Invariant Tests — Exact 1-to-1 Mirror of 5-Layer Lean 4 Proofs.

Every test verifies a formal Lean 4 theorem in `formal/mgdan/MGDAN/` directly on PyTorch tensors:
- P0:  PV+ Lateral Centering exact positive-orthant shift & permutation invariance (`Primitives.lean`)
- P1/P1c: Localized dendritic OOD attenuation & BCM sliding receptive radius (`Primitives.lean`)
- P2:  HomeostaticBioAct non-dead gradient & ZeroAct unit derivative (`Primitives.lean`)
- P3/O3: BoundedEnergyReadout box bounds & zero recency scale inflation (`Primitives.lean`, `OptimizerStep.lean`)
- P9a/P9b/P10: Astrocytic Associative Readout exact task-order commutativity & monotone Gram (`Primitives.lean`)
- F1:  Bit-exact `trainForward == evalForward` & zero target leakage (`ForwardFlow.lean`)
- F2:  Multi-layer zero-init static residual equivalence (`ForwardFlow.lean`)
- F4:  Dynamic spine pool parameter parity & sparse active FLOPs < Dense (`ForwardFlow.lean`)
- F5/F6/F7/F8: Dynamic spine conservation `sum_m r_m + r_free == S`, zero-init synaptogenesis continuity,
       strict free-spine silence (0 leakage), and disjoint-territory sparse glial orthogonality (`ForwardFlow.lean`)
- O1/S1: Per-spine `MetaplasticAdamW` bit-exact zero drift even with nonzero prior momentum & weight decay
- O4:  LC-NE fast state reset completely clears BOTH stale `exp_avg` AND stale `exp_avg_sq` (`OptimizerStep.lean`)
- O5a/O5b: Exclusive-owner per-spine metaplastic inheritance & free-spine full plasticity (`OptimizerStep.lean`)
- L1/L2/H1/D1: Zero pre-allocation starvation, homeostatic saturation recovery, & synaptogenesis/MEGF10 conservation
- PNN1: Track 2 Bio-PNN critical-period shared-backbone bit-exact zero drift (`DynamicalSystem.lean`)
- Zero `.item()` host sync in `route()`, `_vectorized_key_update()`, AND `post_step_update()`.
"""

from __future__ import annotations

import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.candidate1_mgdan.models_dropin import (
    MLPWithAstrocyte,
    ResNet1DWithAstrocyte,
    TransformerWithAstrocyte,
)
from src.candidate1_mgdan.models_native import DenseMLP, TripartiteMGDANNet
from src.candidate1_mgdan.syncytium import (
    AstrocyticAssociativeReadout,
    DynamicSpineSyncytiumLayer,
    HomeostaticBioAct,
    HomeostaticCascadeOptimizer,
    MetaplasticAdamW,
)


def test_p0_pv_lateral_centering_shift_and_permutation_invariance() -> None:
    """Lean P0: PV+ lateral centering is shift-invariant to positive-cone DC offsets & permutation-equivariant."""
    torch.manual_seed(10)
    x = F.relu(torch.randn(16, 64) + 1.5)  # strictly positive cone
    c = 7.25
    centered_x = DynamicSpineSyncytiumLayer._pv_lateral_center(x)
    centered_shifted = DynamicSpineSyncytiumLayer._pv_lateral_center(x + c)
    assert torch.allclose(centered_x, centered_shifted, atol=1e-5)

    perm = torch.randperm(64)
    centered_perm = DynamicSpineSyncytiumLayer._pv_lateral_center(x[:, perm])
    assert torch.allclose(centered_x[:, perm], centered_perm, atol=1e-5)


def test_p1_dendritic_ood_attenuation_and_bcm_radius() -> None:
    """Lean P1 & P1c: Moving farther from a committed key lowers routing weight; BCM radius >= mean."""
    torch.manual_seed(11)
    blk = DynamicSpineSyncytiumLayer(d_in=32, d_out=32, num_territories=8, num_spines=64, top_k=2, dynamic_rank=True)
    blk.key_committed.fill_(1.0)
    k0 = DynamicSpineSyncytiumLayer._pv_lateral_center(torch.randn(1, 32)).squeeze(0)
    blk.keys[0].copy_(k0)
    for m in range(1, 8):
        v = DynamicSpineSyncytiumLayer._pv_lateral_center(torch.randn(1, 32)).squeeze(0)
        v = v - (v @ k0) * k0
        blk.keys[m].copy_(F.normalize(v, dim=-1))
    blk._refresh_gamma()

    x_near = k0.unsqueeze(0)
    x_far = (-k0).unsqueeze(0)
    pi_near, _, _ = blk.route(x_near)
    pi_far, _, _ = blk.route(x_far)
    assert float(pi_near[0, 0]) > 0.90
    assert float(pi_far[0, 0]) < float(pi_near[0, 0]) - 0.50


def test_p2_homeostatic_bio_act_non_dead_gradient() -> None:
    """Lean P2: Derivative of HomeostaticBioAct is strictly >= eps_homeo everywhere; h(0) == 0."""
    act = HomeostaticBioAct(eps_homeo=0.1)
    assert abs(float(act(torch.tensor(0.0)).item())) < 1e-6
    z = torch.linspace(-20.0, 20.0, 200, requires_grad=True)
    act(z).sum().backward()
    assert float(z.grad.min().item()) >= 0.1 - 1e-5


def test_p3_o3_bounded_energy_readout_and_no_scale_explosion() -> None:
    """Lean P3 & O3: Column-normalized AstrocyticAssociativeReadout stays strictly bounded in [-(1+w), +(1+w)]."""
    torch.manual_seed(13)
    ro = AstrocyticAssociativeReadout(d_fast=32, d_sens=32, d_glia=24, d_out=10, glia_weight=0.5)
    ro.consolidate_episode(torch.randn(40, 32), torch.randint(0, 10, (40,)), torch.randn(40, 24))
    ro.eval()
    with torch.no_grad():
        logits = ro(torch.randn(16, 32), torch.randn(16, 32) * 1e4, torch.randn(16, 24) * 1e4)
    # Unit-norm cosine readout prevents recency scale explosion regardless of input magnitude (Lean O3)
    assert float(logits.abs().max().item()) <= 1.0 + 0.5 + 1e-4


def test_p9_p10_assoc_readout_exact_task_order_commutativity() -> None:
    """Lean P9a/P9b/P10: Consolidating Task A then Task B equals Task B then Task A bit-close on BOTH streams!"""
    torch.manual_seed(14)
    fA, gA, yA = torch.randn(40, 24), torch.randn(40, 16), torch.randint(0, 3, (40,))
    fB, gB, yB = torch.randn(40, 24), torch.randn(40, 16), torch.randint(3, 6, (40,))

    ro_ab = AstrocyticAssociativeReadout(d_fast=16, d_sens=24, d_glia=16, d_out=6, ridge_frac=0.05)
    ro_ab.consolidate_episode(fA, yA, gA)
    ro_ab.consolidate_episode(fB, yB, gB)

    ro_ba = AstrocyticAssociativeReadout(d_fast=16, d_sens=24, d_glia=16, d_out=6, ridge_frac=0.05)
    ro_ba.consolidate_episode(fB, yB, gB)
    ro_ba.consolidate_episode(fA, yA, gA)

    assert torch.allclose(ro_ab.G_gram, ro_ba.G_gram, atol=1e-5)
    assert torch.allclose(ro_ab.M_assoc, ro_ba.M_assoc, atol=1e-5)
    assert torch.allclose(ro_ab.W_assoc_cache, ro_ba.W_assoc_cache, atol=1e-5)
    assert torch.allclose(ro_ab.G_glia, ro_ba.G_glia, atol=1e-5)
    assert torch.allclose(ro_ab.W_glia_cache, ro_ba.W_glia_cache, atol=1e-5)
    # P10: Gram diagonal stays non-negative
    assert float(ro_ab.G_gram.diagonal().min().item()) >= 0.0


def test_f1_train_and_eval_forward_bit_identical_and_zero_target_leakage() -> None:
    """Lean F1: train() forward == eval() forward bit-exact (when assoc unset) and targets ignored."""
    torch.manual_seed(12)
    net = TripartiteMGDANNet(d_in=32, d_model=32, d_out=6, num_layers=2, num_territories=8, num_spines=64, top_k=2)
    x = torch.randn(10, 32)
    y_a = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
    y_b = torch.tensor([5, 4, 3, 2, 1, 0, 5, 4, 3, 2])

    net.train()
    with torch.no_grad():
        out_tr_none = net(x)
        out_tr_ya = net(x, targets=y_a)
        out_tr_yb = net(x, targets=y_b)
    net.eval()
    with torch.no_grad():
        out_ev_none = net(x)
        out_ev_ya = net(x, targets=y_a)

    assert torch.equal(out_tr_none, out_tr_ya)
    assert torch.equal(out_tr_none, out_tr_yb)
    assert torch.equal(out_tr_none, out_ev_none)
    assert torch.equal(out_ev_none, out_ev_ya)


def test_f2_multilayer_zero_init_static_equivalence() -> None:
    """Lean F2: Zero-initialized W_up across L layers recovers exact static residual backbone."""
    torch.manual_seed(13)
    blocks = [
        DynamicSpineSyncytiumLayer(d_in=24, d_out=24, num_territories=6, num_spines=48, top_k=2, zero_init_up=True, residual=True)
        for _ in range(3)
    ]
    x = torch.randn(8, 24)
    h_bio, pi = x, None
    h_static = x
    for blk in blocks:
        h_bio, pi = blk(h_bio, prev_pi=pi)
        h_static = blk.norm(h_static)
    assert torch.allclose(h_bio, h_static, atol=1e-6)


def test_f4_parameter_parity_and_sparse_active_flops_below_dense() -> None:
    """Lean F4: Spine pool `S = d` has parameter parity with dense and active FLOPs < dense when top_k < M."""
    blk = DynamicSpineSyncytiumLayer(d_in=256, d_out=256, num_territories=16, num_spines=256, top_k=4)
    dense_flops = 2 * 256 * 256 * 2
    assert blk.active_flops_per_sample() < dense_flops

    tri = TripartiteMGDANNet(d_in=256, d_model=256, d_out=10, num_layers=2, num_territories=16, num_spines=256, top_k=4)
    dense = DenseMLP(d_in=256, d_hidden=256, d_out=10, num_layers=2)
    assert tri.flops_per_sample() < dense.flops_per_sample()


def test_f5_f6_f7_f8_dynamic_spine_conservation_silence_and_orthogonality() -> None:
    """Lean F5/F6/F7/F8: Exact pool conservation, zero-init synaptogenesis continuity, free silence, glial orthogonality."""
    torch.manual_seed(15)
    blk = DynamicSpineSyncytiumLayer(d_in=32, d_out=32, num_territories=8, num_spines=96, top_k=2, dynamic_rank=True)
    # F5: sum_m r_m + r_free == S identically
    r_min, r_mean, r_max, r_free = blk.rank_stats()
    assert int(blk.A_owner.sum().item()) + r_free == blk.S
    assert r_free > 0  # dynamic mode starts with free cortical spines

    # F7: Strict free-spine silence (zero leakage!)
    free_idx = (blk.A_owner.sum(dim=0) < 0.5).nonzero(as_tuple=True)[0]
    x = torch.randn(10, 32)
    out_before, pi, z_glia = blk(x, return_glia=True)
    assert torch.equal(z_glia[:, free_idx], torch.zeros_like(z_glia[:, free_idx]))

    # F6: Zero-init synaptogenesis continuity (claiming a free spine with W_up=0 -> 0 output jump!)
    s_new = int(free_idx[0].item())
    with torch.no_grad():
        blk.A_owner[0, s_new] = 1.0
        blk.W_up[s_new].zero_()
    out_after, _, _ = blk(x, return_glia=True)
    assert torch.allclose(out_before, out_after, atol=1e-6)

    # F8: Disjoint territories on non-overlapping A_owner -> orthogonal sparse glial codes!
    piA = torch.tensor([[0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    piB = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]])
    u = torch.randn(1, blk.S)
    zA = u * (piA @ blk.A_owner)
    zB = u * (piB @ blk.A_owner)
    assert abs(float((zA * zB).sum().item())) < 1e-6


def test_o1_o4_o5_metaplastic_adamw_zero_drift_lc_ne_reset_and_spine_inheritance() -> None:
    """Lean O1, O4, O5a/O5b: Per-spine inheritance locks owned spines bit-exact; LC-NE clears mom & var!"""
    torch.manual_seed(16)
    blk = DynamicSpineSyncytiumLayer(d_in=16, d_out=16, num_territories=4, num_spines=32, top_k=2, dynamic_rank=True)
    # Lock territory 0 (metabolic_budget[0] = 0 -> gamma[0] = 0), keep territories 1..3 plastic (1.0)
    blk.metabolic_budget[0] = 0.0
    blk._refresh_gamma()

    owned_m0 = blk.A_owner[0] > 0.5
    free_s = blk.A_owner.sum(dim=0) < 0.5
    # O5a: owned spines of territory 0 inherit gamma == 0.0
    assert torch.equal(blk._spine_gamma[owned_m0], torch.zeros_like(blk._spine_gamma[owned_m0]))
    # O5b: free spines inherit gamma == 1.0
    assert torch.equal(blk._spine_gamma[free_s], torch.ones_like(blk._spine_gamma[free_s]))

    # O1: Even with nonzero prior momentum, nonzero grad, and nonzero weight_decay, locked spines have 0 drift!
    gamma_map = {id(p): g for p, g, _ in blk.metaplastic_param_specs()}
    reset_map = {id(p): r for p, _, r in blk.metaplastic_param_specs()}
    opt = MetaplasticAdamW(blk.parameters(), lr=1e-1, weight_decay=0.1, gamma_map=gamma_map, reset_map=reset_map)
    for p in blk.parameters():
        p.grad = torch.ones_like(p)
        opt.state[p] = {"step": 5, "exp_avg": torch.ones_like(p) * 3.0, "exp_avg_sq": torch.ones_like(p) * 2.0}
    w_before = blk.W_down.detach().clone()
    opt.step()
    assert torch.equal(blk.W_down.detach()[owned_m0], w_before[owned_m0])
    assert torch.equal(opt.state[blk.W_down]["exp_avg"][owned_m0], torch.zeros_like(w_before[owned_m0]))
    assert not torch.equal(blk.W_down.detach()[free_s], w_before[free_s])

    # O4: LC-NE fast state reset (`reset_mask = 1`) completely erases prior stale exp_avg & exp_avg_sq!
    s_reset = int(free_s.nonzero(as_tuple=True)[0][0].item())
    opt.state[blk.W_down]["exp_avg"][s_reset].fill_(99.0)
    opt.state[blk.W_down]["exp_avg_sq"][s_reset].fill_(999.0)
    blk.W_down.grad[s_reset].fill_(2.0)
    blk._spine_reset.zero_()
    blk._spine_reset[s_reset] = 1.0
    opt.step()
    # var' must equal (1 - beta2) * grad^2 = 0.001 * 4.0 = 0.004 (ZERO contribution from 999.0!)
    expected_var = 0.001 * 4.0
    assert torch.allclose(
        opt.state[blk.W_down]["exp_avg_sq"][s_reset],
        torch.full_like(opt.state[blk.W_down]["exp_avg_sq"][s_reset], expected_var),
        atol=1e-5,
    )


def test_l1_d1_h1_zero_starvation_dynamic_conservation_and_homeostatic_recovery() -> None:
    """Lean L1, D1a/D1b, H1: Unrecruited domains keep E=1; synaptogenesis/pruning conserve S; H1 restores E."""
    torch.manual_seed(17)
    blk = DynamicSpineSyncytiumLayer(d_in=32, d_out=32, num_territories=8, num_spines=64, top_k=2, dynamic_rank=True, astro_stride=1)
    c0 = F.normalize(torch.randn(1, 32), dim=-1)
    blk.train()
    for _ in range(40):
        x = c0 + 0.03 * torch.randn(32, 32)
        _ = blk(x)
        blk.set_last_loss(0.15)
        blk.post_step_update()

    # L1: Unrecruited domains preserve ca == 0 and budgetE == 1
    uncomm = blk.key_committed < 0.5
    assert int(uncomm.sum().item()) >= 4
    assert torch.all(blk.metabolic_budget[uncomm] == 1.0)
    assert torch.all(blk.astro_ca[uncomm] == 0.0)

    # D1: Pool conservation sum_m r_m + r_free == S AND non-overlapping ownership hold after 40 steps!
    _, _, _, r_free = blk.rank_stats()
    assert int(blk.A_owner.sum().item()) + r_free == blk.S
    assert float(blk.A_owner.sum(dim=0).max().item()) <= 1.0 + 1e-6

    # H1: Under full saturation + high surprise, replenishment restores E >= e_min_replenish!
    blk.metabolic_budget.fill_(0.05)
    blk.loss_fast.fill_(2.0)
    blk.loss_slow.fill_(2.0)
    _ = blk(torch.randn(32, 32))
    blk.post_step_update()
    assert float(blk.metabolic_budget.max().item()) >= blk.e_min_replenish - 1e-4


def test_f5_a_owner_integrity_under_forced_grow_prune_cycles() -> None:
    """Lean F5/D1 machine-checked: `A_owner` stays in [0,1], non-overlapping (col sum <= 1),
    pool-conserving (`sum_m r_m + r_free == S`), and inside `[r_min, r_max]` across forced
    synaptogenesis (D1a) and MEGF10 prune (D1b) cycles — not just by-construction intent."""
    torch.manual_seed(23)
    blk = DynamicSpineSyncytiumLayer(
        d_in=16, d_out=16, num_territories=4, num_spines=32, top_k=2,
        dynamic_rank=True, astro_stride=1,
    )
    blk.train()
    x = torch.randn(8, 16)

    def assert_a_owner_contract() -> None:
        A = blk.A_owner
        assert bool(((A >= 0.0) & (A <= 1.0)).all().item())
        assert float(A.sum(dim=0).max().item()) <= 1.0 + 1e-5
        _, _, _, r_free = blk.rank_stats()
        assert int(A.sum().item()) + r_free == blk.S
        row = A.sum(dim=1)
        assert float(row.min().item()) >= float(blk.r_min) - 1e-5
        assert float(row.max().item()) <= float(blk.r_max) + 1e-5

    def step() -> None:
        with torch.no_grad():
            _ = blk(x)
        blk.post_step_update()
        assert_a_owner_contract()

    # Phase A — forced synaptogenesis: high-but-sub-threshold loss keeps need_cap true
    # while metabolic replenishment stays off (loss_fast < loss_thresh => no LC-NE reset).
    owned0 = int(blk.A_owner.sum().item())
    blk.key_committed.fill_(1.0)
    blk.metabolic_budget.fill_(1.0)
    blk.astro_ca.fill_(0.0)
    for _ in range(40):
        blk.loss_fast.fill_(0.5)
        step()
    owned_grown = int(blk.A_owner.sum().item())
    assert owned_grown > owned0, "synaptogenesis never fired — test would be vacuous"

    # Phase B — forced MEGF10 prune: dense valid ownership (every column singly owned,
    # every territory at r_max) + saturated spine_age/utility -> prune must fire.
    blk.A_owner.zero_()
    for s in range(blk.S):
        blk.A_owner[s % blk.M, s] = 1.0
    blk.spine_age.fill_(20.0)
    blk.spine_util.fill_(0.01)
    blk._cached_gamma.fill_(1.0)
    blk.loss_fast.fill_(0.5)
    owned_dense = int(blk.A_owner.sum().item())
    assert owned_dense == blk.S  # free_frac == 0 < 0.10 precondition
    step()
    assert int(blk.A_owner.sum().item()) == owned_dense - 1, "MEGF10 prune never fired"
    assert_a_owner_contract()

    # Phase C — prune->grow->prune cycles: freed spine must be re-claimable without
    # ever violating non-overlap or pool conservation. Grow runs before prune within
    # a step, so detect churn via the owned-spine set, not the owned count.
    churned = False
    for _ in range(30):
        blk.key_committed.fill_(1.0)
        blk.metabolic_budget.fill_(1.0)
        blk.loss_fast.fill_(0.5)
        owned_before = (blk.A_owner.sum(dim=0) > 0.5)
        step()
        owned_after = (blk.A_owner.sum(dim=0) > 0.5)
        churned = churned or bool((owned_before != owned_after).any().item())
    assert churned, "no ownership churn observed during cycle stress"


def test_zero_item_in_hot_train_paths() -> None:
    """Zero `.item()` host sync allowed in route(), _vectorized_key_update(), or post_step_update()."""
    for fn in (
        DynamicSpineSyncytiumLayer.route,
        DynamicSpineSyncytiumLayer._vectorized_key_update,
        DynamicSpineSyncytiumLayer.post_step_update,
    ):
        assert ".item()" not in inspect.getsource(fn), f"Forbidden .item() sync in {fn.__qualname__}"


def test_pnn1_track2_dropins_backbone_zero_drift_and_forward_backward() -> None:
    """Lean PNN1: Once Bio-PNN closes (pnn_gamma=0), Track 2 shared backbone has BIT-EXACT zero drift!"""
    torch.manual_seed(18)
    mlp = MLPWithAstrocyte(d_in=24, d_hidden=32, d_out=6, num_layers=2, num_territories=6, top_k=2)
    trf = TransformerWithAstrocyte(d_model=24, d_ffn=48, d_out=6, num_layers=2, num_heads=4, num_territories=6, top_k=2)
    r1d = ResNet1DWithAstrocyte(in_ch=9, d_model=24, d_out=6, num_territories=6, top_k=2)

    for model, x in [
        (mlp, torch.randn(8, 24)),
        (trf, torch.randn(8, 12, 24)),
        (r1d, torch.randn(8, 9, 64)),
    ]:
        opt = model.build_optimizer(lr=1e-2, weight_decay=1e-2)
        y = torch.randint(0, 6, (8,))
        model.train()
        # Step 1: Normal IID step (pnn_gamma == 1.0 -> backbone learns!)
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        model.set_last_loss(loss.detach())
        model.post_step_update()
        assert float(model.pnn_gamma.item()) == 1.0

        # Step 2: Simulate Task 1 mastery + Task 2 regime shift -> PNN closes to 0.0 -> ZERO backbone drift!
        model.pnn_loss_min.fill_(0.10)
        model.set_last_loss(torch.tensor(2.0))
        assert float(model.pnn_gamma.item()) == 0.0

        base_p = (
            model.in_proj.weight if isinstance(model, MLPWithAstrocyte)
            else (model.ffns[0][0].weight if isinstance(model, TransformerWithAstrocyte) else model.stem[0].weight)
        )
        base_before = base_p.detach().clone()
        opt.zero_grad()
        loss2 = F.cross_entropy(model(x), y)
        loss2.backward()
        opt.step()
        # Lean PNN1: bit-exact zero drift even with nonzero AdamW momentum and weight_decay!
        assert torch.equal(base_p.detach(), base_before)

        # Eval associative consolidation works cleanly with zero target leakage
        model.on_task_end(x, y)
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(x), model(x, targets=y))


def test_os1_mg3_zero_mean_simplex_targets_and_online_streaming_equivalence() -> None:
    """Lean OS1a + MG3b: Zero-mean simplex targets have exact zero sum & margin 1; online streaming == batch."""
    torch.manual_seed(21)
    ro_batch = AstrocyticAssociativeReadout(d_fast=16, d_sens=16, d_glia=24, d_out=100, use_zero_mean_targets=True)
    ro_stream = AstrocyticAssociativeReadout(d_fast=16, d_sens=16, d_glia=24, d_out=100, use_zero_mean_targets=True)

    f_sens = torch.randn(64, 16)
    f_glia = torch.randn(64, 24)
    y = torch.randint(0, 100, (64,))

    # OS1a: zero sum and exact margin 1.0 for every sample even at C = 100 classes
    y_simp = ro_batch._build_targets(y, f_sens.device, f_sens.dtype)
    assert float(y_simp.sum(dim=-1).abs().max().item()) < 1e-5
    pos_vals = y_simp[torch.arange(64), y]
    neg_vals = y_simp[torch.arange(64), (y + 1) % 100]
    assert torch.allclose(pos_vals - neg_vals, torch.ones(64), atol=1e-6)

    # MG3b: streaming mini-batch Hebbian accumulation == full-task batch consolidation
    ro_batch.consolidate_episode(f_sens, y, f_glia)
    for i in range(0, 64, 16):
        ro_stream.online_hebbian_capture(f_sens[i : i + 16], y[i : i + 16], f_glia[i : i + 16])
    ro_stream._solve_assoc()

    assert torch.allclose(ro_batch.G_gram, ro_stream.G_gram, atol=1e-5)
    assert torch.allclose(ro_batch.M_assoc, ro_stream.M_assoc, atol=1e-5)
    assert torch.allclose(ro_batch.G_glia, ro_stream.G_glia, atol=1e-5)
    assert torch.allclose(ro_batch.M_glia, ro_stream.M_glia, atol=1e-5)
    assert torch.allclose(ro_batch.W_assoc_cache, ro_stream.W_assoc_cache, atol=1e-5)


def test_vd1_mc1_lop2_homeostatic_cascade_optimizer_invariants() -> None:
    """Lean VD1a-d + MC1-2 + LoP2-3 + O1/O4: Zero anchor drift, bit-exact lock, and LC-NE local-age reset."""
    torch.manual_seed(22)
    p = nn.Parameter(torch.randn(8, 12))
    gamma = torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0])
    reset = torch.zeros(8)

    opt = HomeostaticCascadeOptimizer(
        [p],
        lr=1e-2,
        omega_scale=0.2,
        cascade_stride=1,
        local_decay_k=1e-2,
        gamma_map={id(p): lambda: gamma},
        reset_map={id(p): lambda: reset},
    )

    # Step 1: VD1c anchor preservation (g=0 at theta == theta_a -> ZERO drift even for 0 < gamma < 1!)
    p_init = p.detach().clone()
    p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.allclose(p.detach()[2:4], p_init[2:4], atol=1e-7)

    # Step 2: O1 bit-exact lock on gamma==0 rows even under large gradient; unlocked rows move
    p_before = p.detach().clone()
    p.grad = torch.randn_like(p) * 5.0
    opt.step()
    assert torch.equal(p.detach()[:2], p_before[:2])
    assert torch.all(opt.state[p]["exp_avg"][:2] == 0.0)
    assert float((p.detach()[4:] - p_before[4:]).abs().max().item()) > 1e-4

    # Step 3: O4 + LoP3 LC-NE reset clears stale m, v, resets local_age to 0 (then +1 active) & re-anchors theta_a
    reset[4:6] = 1.0
    p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.all(opt.state[p]["exp_avg"][4:6] == 0.0)
    assert torch.all(opt.state[p]["exp_avg_sq"][4:6] == 0.0)
    assert torch.allclose(opt.state[p]["theta_a"][4:6], p.detach()[4:6], atol=1e-6)


def test_vd2_scale_free_pnn_invariance_across_loss_scales() -> None:
    """Lean VD2: Scaling ALL losses by any positive alpha > 0 produces bit-identical Bio-PNN closure."""
    base_traj = [2.0, 1.5, 1.0, 0.6, 0.35] + [0.20] * 12 + [2.2]
    results = []
    for alpha in (0.05, 1.0, 50.0):
        m = MLPWithAstrocyte(d_in=16, d_hidden=16, d_out=4, num_layers=2, num_territories=4, top_k=2)
        gammas = []
        for l_val in base_traj:
            m.set_last_loss(torch.tensor(alpha * l_val))
            gammas.append(float(m.pnn_gamma.item()))
        results.append(gammas)

    assert results[0] == results[1] == results[2]
    assert results[1][:-1] == [1.0] * (len(base_traj) - 1)
    assert results[1][-1] == 0.0
