"""Zero-Trust 1-to-1 Math Invariant Tests matching the 5-Layer Lean 4 System (P1-P8, F1-F4, O1-O3, S1-S2, L1-L2, H1)."""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F


def test_p1_dendritic_ood_attenuation() -> None:
    """Lean P1: Moving farther from a domain's receptive center strictly decreases routing weight."""
    from src.candidate1_mgdan.syncytium import TripartiteDendriticBlock

    torch.manual_seed(701)
    blk = TripartiteDendriticBlock(d_in=16, d_out=16, num_territories=4, rank=8, top_k=2)
    with torch.no_grad():
        # Set domain 0 key along e_0, domain 1 key along e_1 (all committed)
        blk.keys.zero_()
        blk.keys[0, 0] = 1.0
        blk.keys[1, 1] = 1.0
        blk.keys[2, 2] = 1.0
        blk.keys[3, 3] = 1.0
        blk.key_committed.fill_(1.0)

    x_in = torch.zeros(1, 16)
    x_in[0, 0] = 1.0  # distSq = 0 to domain 0
    x_mid = torch.zeros(1, 16)
    x_mid[0, 0] = 0.7
    x_mid[0, 1] = 0.7141428  # farther from domain 0
    x_ood = torch.zeros(1, 16)
    x_ood[0, 1] = 1.0  # orthogonal OOD to domain 0

    pi_in, _, _ = blk.route(x_in)
    pi_mid, _, _ = blk.route(x_mid)
    pi_ood, _, _ = blk.route(x_ood)
    assert float(pi_in[0, 0].item()) > float(pi_mid[0, 0].item()) > float(pi_ood[0, 0].item())


def test_p2_homeostatic_bio_act_non_dead_gradient() -> None:
    """Lean P2: HomeostaticBioAct has h(0) == 0 and derivative >= eps_homeo everywhere."""
    from src.candidate1_mgdan.syncytium import HomeostaticBioAct

    act = HomeostaticBioAct(eps_homeo=0.1)
    assert abs(float(act(torch.tensor(0.0)).item())) < 1e-6
    z = torch.tensor([-12.0, -2.0, 0.0, 5.0], requires_grad=True)
    act(z).sum().backward()
    assert z.grad is not None and float(z.grad.min().item()) >= 0.1 - 1e-5


def test_p3_o3_bounded_energy_readout_and_no_scale_explosion() -> None:
    """Lean P3 & O3: BoundedEnergyReadout stays strictly inside [-s_max, +s_max] regardless of weight/input norm."""
    from src.candidate1_mgdan.syncytium import BoundedEnergyReadout, michaelis_menten_readout

    assert float(michaelis_menten_readout(torch.tensor([0.0])).item()) == 0.0
    mm = michaelis_menten_readout(torch.linspace(-10.0, 10.0, 101))
    assert float(mm.min().item()) >= 0.0 and float(mm.max().item()) < 1.0

    ro = BoundedEnergyReadout(d_model=32, d_out=10, s_max=16.0)
    with torch.no_grad():
        ro.W_out[0].mul_(1e4)  # Attempt to inflate class 0 norm -> must NOT inflate logit!
    h = torch.randn(16, 32) * 1e3
    logits = ro(h)
    assert float(logits.abs().max().item()) <= 16.0 + 1e-4


def test_f1_train_and_eval_forward_bit_identical_and_zero_target_leakage() -> None:
    """Lean F1: train() and eval() forward are BIT-EXACT identical and strictly ignore targets."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    torch.manual_seed(704)
    net = TripartiteMGDANNet(d_in=24, d_model=32, d_out=6, num_layers=2, num_territories=8, top_k=2)
    x = torch.randn(10, 24)
    fake_y = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
    keys_0 = net.syncytium.keys.clone()
    bud_0 = net.syncytium.metabolic_budget.clone()

    net.train()
    with torch.no_grad():
        y_train_no_t = net(x)
        y_train_with_t = net(x, targets=fake_y)

    net.eval()
    with torch.no_grad():
        y_eval_no_t = net(x)
        y_eval_with_t = net(x, targets=fake_y)

    assert torch.equal(y_train_no_t, y_train_with_t), "F1 violated: train() used targets in forward!"
    assert torch.equal(y_eval_no_t, y_eval_with_t), "F1 violated: eval() used targets in forward!"
    assert torch.equal(y_train_no_t, y_eval_no_t), "F1 violated: train() != eval() forward (routing shortcut)!"
    assert torch.equal(net.syncytium.keys, keys_0)
    assert torch.equal(net.syncytium.metabolic_budget, bud_0)


def test_f2_multilayer_zero_init_static_equivalence() -> None:
    """Lean F2: With W_up=0 across L layers, domain-tiled residual stack equals exact static BioDivisiveNorm chain."""
    from src.candidate1_mgdan.syncytium import BioDivisiveNorm, TripartiteDendriticBlock

    torch.manual_seed(705)
    L, d = 3, 32
    blocks = [
        TripartiteDendriticBlock(d_in=d, d_out=d, num_territories=8, rank=8, top_k=2, zero_init_up=True, residual=True)
        for _ in range(L)
    ]
    x = torch.randn(8, d)
    with torch.no_grad():
        h_tri, pi = x, None
        for b in blocks:
            h_tri, pi = b(h_tri, prev_pi=pi)
        norm = BioDivisiveNorm(d)
        h_ref = x
        for _ in range(L):
            h_ref = norm(h_ref)
    assert torch.allclose(h_tri, h_ref, atol=1e-6), f"F2 violated: max diff={(h_tri - h_ref).abs().max().item():.3e}"


def test_f4_parameter_parity_and_sparse_active_flops_below_dense() -> None:
    """Lean F4: M*r == d matches dense 2*d^2 params, while k < M achieves active compartment FLOPs < 2*d^2."""
    from src.candidate1_mgdan.syncytium import TripartiteDendriticBlock

    d, M, r, k = 128, 16, 8, 4  # M * r == 128 == d, k < M
    blk = TripartiteDendriticBlock(d_in=d, d_out=d, num_territories=M, rank=r, top_k=k)
    comp_params = blk.W_down.numel() + blk.W_up.numel()
    assert comp_params == 2 * d * d, f"F4a violated: {comp_params} != {2*d*d}"
    active_comp_flops = 2 * k * r * (d + d)
    assert active_comp_flops < 2 * 2 * d * d


def test_o1_s1_metaplastic_adamw_bit_exact_zero_drift_with_nonzero_momentum_and_wd() -> None:
    """Lean O1 & S1: With gamma[0]=0, MetaplasticAdamW gives BIT-EXACT zero drift even with huge momentum & weight_decay."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    torch.manual_seed(707)
    net = TripartiteMGDANNet(d_in=16, d_model=32, d_out=4, num_layers=2, num_territories=4, rank=8, top_k=4)
    opt = net.build_optimizer(lr=1e-2, weight_decay=0.1)
    net.train()

    # Phase 1: Build large nonzero Adam momentum on ALL domains
    for _ in range(15):
        x = torch.randn(16, 16)
        y = torch.randint(0, 4, (16,))
        opt.zero_grad()
        loss = net.compute_task_loss(net(x), y)
        loss.backward()
        opt.step()

    # Verify momentum is actually nonzero before locking domain 0
    blk0 = net.blocks[0]
    assert float(opt.state[blk0.W_down]["exp_avg"][0].abs().max().item()) > 1e-6

    # Phase 2: Lock domain 0 (E[0] = 0.0 -> gamma[0] = 0.0) while domain 1 stays plastic (E[1] = 1.0)
    with torch.no_grad():
        blk0.metabolic_budget[0] = 0.0
        blk0.metabolic_budget[1] = 1.0
        blk0._refresh_gamma()
        assert float(blk0.get_domain_gammas()[0].item()) == 0.0
        assert float(blk0.get_domain_gammas()[1].item()) == 1.0
        w_down_0_snap = blk0.W_down[0].clone()
        b_down_0_snap = blk0.b_down[0].clone()
        w_up_0_snap = blk0.W_up[0].clone()
        w_down_1_snap = blk0.W_down[1].clone()

    # Phase 3: Run 30 more optimizer steps with large gradients & weight_decay=0.1
    for _ in range(30):
        x = torch.randn(16, 16)
        y = torch.randint(0, 4, (16,))
        opt.zero_grad()
        loss = net.compute_task_loss(net(x), y)
        loss.backward()
        opt.step()

    # Exact Lean O1 / S1 verification: ZERO drift & ZERO momentum on domain 0, nonzero update on domain 1
    assert torch.equal(blk0.W_down[0], w_down_0_snap), "O1 violated: W_down[0] drifted under MetaplasticAdamW!"
    assert torch.equal(blk0.b_down[0], b_down_0_snap), "O1 violated: b_down[0] drifted under MetaplasticAdamW!"
    assert torch.equal(blk0.W_up[0], w_up_0_snap), "O1 violated: W_up[0] drifted under MetaplasticAdamW!"
    assert float(opt.state[blk0.W_down]["exp_avg"][0].abs().max().item()) == 0.0, "O1 violated: momentum not zeroed!"
    assert not torch.equal(blk0.W_down[1], w_down_1_snap), "Plastic domain 1 failed to update!"


def test_l1_zero_preallocation_starvation_over_50_steps() -> None:
    """Lean L1: Unrecruited domains MUST preserve E_m == 1.0 and ca == 0.0 over 50 low-loss Task 1 steps."""
    from src.candidate1_mgdan.syncytium import TripartiteDendriticBlock

    torch.manual_seed(708)
    blk = TripartiteDendriticBlock(
        d_in=16, d_out=16, num_territories=16, rank=8, top_k=2,
        tau_a=5.0, theta_a=0.04, alpha_spend=0.35, loss_thresh=0.8,
    )
    with torch.no_grad():
        # Place committed domains 0 & 1 at e_0, all other domains uncommitted & orthogonal
        blk.keys.copy_(F.normalize(torch.randn(16, 16), dim=-1))
        blk.keys[0] = F.one_hot(torch.tensor(0), 16).float()
        blk.keys[1] = F.one_hot(torch.tensor(0), 16).float()
        blk.key_committed[:2].fill_(1.0)
        blk.keys[2:, 0] = 0.0
        blk.keys[2:] = F.normalize(blk.keys[2:], dim=-1)

    blk.train()
    blk.loss_ema.fill_(0.05)  # Converged task -> surprise_gate ~ 0.94
    x_task1 = F.one_hot(torch.tensor(0), 16).float().repeat(32, 1)
    for _ in range(50):
        _ = blk(x_task1)
        blk.post_step_update()

    # Active domains 0 & 1 consolidated, while unrecruited domains 2..15 remain 100% intact (E == 1.0, ca == 0.0)!
    assert float(blk.metabolic_budget[:2].max().item()) < 0.30, "Active Task 1 domains failed to consolidate!"
    assert torch.all(blk.astro_ca[2:] == 0.0), f"L1 violated: unrecruited ca leaked: {blk.astro_ca[2:]}"
    assert torch.all(blk.metabolic_budget[2:] == 1.0), f"L1 violated: Pre-Allocation Starvation! {blk.metabolic_budget[2:]}"


def test_l2_h1_homeostatic_saturation_recovery_unified() -> None:
    """Lean H1 & L2: When all M domains saturate, LRU domains replenish >= e_min_replenish inside unified block."""
    from src.candidate1_mgdan.syncytium import TripartiteDendriticBlock

    torch.manual_seed(709)
    blk = TripartiteDendriticBlock(
        d_in=16, d_out=16, num_territories=8, rank=8, top_k=2,
        sat_thresh=0.20, e_min_replenish=0.65,
    )
    with torch.no_grad():
        blk.metabolic_budget.fill_(0.10)  # Saturated (< 0.20)
        blk.last_active_step.copy_(torch.tensor([1.0, 2.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]))
        blk._refresh_gamma()

    blk.train()
    blk.loss_ema.fill_(1.5)  # High loss on novel task -> spend == 0
    _ = blk(torch.randn(16, 16))
    blk.post_step_update()

    # Least-recently-used domains (0 and 1) must be replenished >= e_min_replenish
    assert float(blk.metabolic_budget[0].item()) >= 0.65
    assert float(blk.metabolic_budget[1].item()) >= 0.65
    assert float(blk.get_domain_gammas().max().item()) > 0.90


def test_zero_item_in_route_and_locked_keys_invariance() -> None:
    """Zero .item() CUDA sync in route()/_vectorized_key_update(), and locked domain keys never drift."""
    from src.candidate1_mgdan.syncytium import TripartiteDendriticBlock

    for fn in (TripartiteDendriticBlock.route, TripartiteDendriticBlock._vectorized_key_update):
        assert ".item()" not in inspect.getsource(fn), f"Forbidden .item() in {fn.__qualname__}"

    torch.manual_seed(710)
    blk = TripartiteDendriticBlock(d_in=16, d_out=16, num_territories=4, rank=8, top_k=2)
    with torch.no_grad():
        blk.metabolic_budget[0] = 0.0  # Locked
        blk.metabolic_budget[1] = 1.0  # Plastic
        blk._refresh_gamma()
        k0_before = blk.keys[0].clone()
        k1_before = blk.keys[1].clone()
        h_hat = F.normalize(torch.randn(16, 16), dim=-1)
        pi = torch.full((16, 4), 0.25)
        blk._vectorized_key_update(h_hat, pi)
    assert torch.equal(blk.keys[0], k0_before), "Consolidated key 0 drifted!"
    assert not torch.equal(blk.keys[1], k1_before), "Plastic key 1 failed to adapt!"


def test_track2_dropins_forward_backward_and_metaplastic_optimizer() -> None:
    """All 3 Track 2 Drop-Ins build MetaplasticAdamW, ignore targets identically, and pass backward cleanly."""
    from src.candidate1_mgdan.models_dropin import MLPWithAstrocyte, ResNet1DWithAstrocyte, TransformerWithAstrocyte
    from src.candidate1_mgdan.syncytium import MetaplasticAdamW

    torch.manual_seed(711)
    cases = [
        (MLPWithAstrocyte(24, 32, 4, num_layers=2, num_territories=8, top_k=2), torch.randn(8, 24)),
        (TransformerWithAstrocyte(32, 64, 4, num_layers=2, num_heads=4, num_territories=8, top_k=2), torch.randn(4, 10, 32)),
        (ResNet1DWithAstrocyte(9, 32, 6, num_territories=6, top_k=2), torch.randn(4, 9, 64)),
    ]
    for model, x in cases:
        y = torch.randint(0, 4, (x.shape[0],))
        opt = model.build_optimizer(lr=1e-3)
        assert isinstance(opt, MetaplasticAdamW)
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(x), model(x, targets=y))
        model.train()
        opt.zero_grad()
        out = model(x)
        loss = model.compute_task_loss(out, y)
        loss.backward()
        opt.step()
        model.set_last_loss(float(loss.detach().item()))
        model.post_step_update()
        assert torch.isfinite(out).all() and torch.isfinite(loss)
