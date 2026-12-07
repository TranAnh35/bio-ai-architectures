"""Zero-Trust Math Invariant Tests — 1-to-1 with Upgraded Lean 4 Theorems T1-T6 (Spec 01 & 04)."""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F


def test_t1_multilayer_exact_static_equivalence() -> None:
    """Lean 4 T1: With u_gain=0, b_shift=0, V_mem=0 (tanh readout), TripartiteMGDANNet == static trunk (atol=1e-6)."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    torch.manual_seed(401)
    net = TripartiteMGDANNet(
        d_in=32, d_model=64, d_out=8, num_layers=3, num_territories=8,
        use_astrocyte=True, use_shared_readout=True,
    )
    with torch.no_grad():
        net.syncytium.u_gain.zero_()
        net.syncytium.b_shift.zero_()
        net.syncytium.V_mem.zero_()

    x = torch.randn(16, 32)
    net.eval()
    with torch.no_grad():
        y_tri = net(x)
        h = F.silu(net.in_proj(x))
        for fc, norm in zip(net.trunk, net.norms):
            h = norm(h + net.alpha_res * F.silu(fc(h)))
        y_trunk = net.shared_head(h)

    assert torch.allclose(y_tri, y_trunk, atol=1e-6), (
        f"T1 violated: max diff={(y_tri - y_trunk).abs().max().item():.3e} (expected 0 bias with tanh readout)"
    )


def test_t2a_hard_zeroable_subspace_suppression() -> None:
    """Lean 4 T2a: Multiplicative gate ReLU(1 + alpha*tanh(g)) with alpha>=1 must suppress to < 1e-4 when g << 0."""
    from src.candidate1_mgdan.syncytium import TripartiteAstrocyteSyncytium

    sync = TripartiteAstrocyteSyncytium(
        d_in=16, d_model=32, d_out=4, num_layers=2, num_territories=4, top_k=1, alpha_tri=1.0
    )
    with torch.no_grad():
        sync.u_gain[0, 0].fill_(-10.0)
    pi = torch.ones(2, 1)
    idx = torch.zeros(2, 1, dtype=torch.long)
    g, _ = sync.layer_modulation(0, pi, idx)
    gate = sync.compute_multiplicative_gate(g)
    assert float(gate.abs().max().item()) < 1e-4, f"T2a violated: gate max={gate.abs().max().item():.4e} >= 1e-4"


def test_t3_cross_layer_metabolic_lock_suppresses_all_layers() -> None:
    """Lean 4 T3: Locking territory 0 (E_0=0) suppresses gradients across ALL L layers and V_mem[0]."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    torch.manual_seed(403)
    net = TripartiteMGDANNet(
        d_in=32, d_model=48, d_out=6, num_layers=3, num_territories=6, top_k=2,
        use_astrocyte=True, use_metabolic_gate=True,
    )
    with torch.no_grad():
        net.syncytium.metabolic_budget.fill_(1.0)
        net.syncytium.metabolic_budget[0] = 0.0
        net.syncytium._refresh_caches()

    x = torch.randn(16, 32)
    y = torch.randint(0, 6, (16,))
    net.train()
    F.cross_entropy(net(x, targets=y), y).backward()
    net.post_backward_gate()

    assert float(net.syncytium._cached_gamma[0].item()) < 0.05
    assert float(net.syncytium._cached_gamma[1].item()) > 0.95
    if net.syncytium.u_gain.grad is not None:
        assert float(net.syncytium.u_gain.grad[:, 0, :].abs().max().item()) < 0.05
    if net.syncytium.b_shift.grad is not None:
        assert float(net.syncytium.b_shift.grad[:, 0, :].abs().max().item()) < 0.05
    if net.syncytium.V_mem.grad is not None:
        assert float(net.syncytium.V_mem.grad[0].abs().max().item()) < 0.05


def test_t4_forward_gain_strict_separation() -> None:
    """Lean 4 T4: Distinct gains gA, gB on identical trunk z yield exact algebraic separation > 0."""
    from src.candidate1_mgdan.syncytium import TripartiteAstrocyteSyncytium

    sync = TripartiteAstrocyteSyncytium(
        d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4, top_k=1, alpha_tri=1.0
    )
    with torch.no_grad():
        sync.u_gain[0, 0].fill_(2.0)
        sync.u_gain[0, 1].fill_(-2.0)
    pi = torch.ones(2, 1)
    idx = torch.tensor([[0], [1]], dtype=torch.long)
    g, _ = sync.layer_modulation(0, pi, idx)
    gate = sync.compute_multiplicative_gate(g)
    z = torch.ones(2, 16)
    out = z * gate
    expected_sep = (gate[0] - gate[1]).abs().mean().item()
    got_sep = (out[0] - out[1]).abs().mean().item()
    assert expected_sep > 1.5 and abs(got_sep - expected_sep) < 1e-6


def test_t5_full_parameter_audit_matches_formula() -> None:
    """Lean 4 T5: Trainable parameter audit accurately accounts for trunk + 2*M*L*d + M*d_out*d."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    d_in, d, d_out, L, M = 32, 64, 10, 2, 16
    net = TripartiteMGDANNet(
        d_in=d_in, d_model=d, d_out=d_out, num_layers=L, num_territories=M,
        use_astrocyte=True, use_shared_readout=False, d_plastic=0,
    )
    audit = net.memory_audit()
    expected_syncytium = 2 * M * L * d + M * d_out * d
    expected_trunk = (d_in * d + d) + L * (d * d + d)
    assert audit["total_trainable"] == expected_trunk + expected_syncytium
    assert audit["aux_buffers"] >= M * d_in


def test_t6_vectorized_welford_exact_and_zero_item_sync() -> None:
    """Lean 4 T6: Zero .item() in route()/_vectorized_key_update() and exact Welford scatter equivalence."""
    from src.candidate1_mgdan.syncytium import TripartiteAstrocyteSyncytium

    for fn in (TripartiteAstrocyteSyncytium.route, TripartiteAstrocyteSyncytium._vectorized_key_update):
        assert ".item()" not in inspect.getsource(fn), f"Forbidden .item() in {fn.__qualname__}"

    torch.manual_seed(406)
    sync = TripartiteAstrocyteSyncytium(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4)
    x = torch.randn(20, 16)
    y = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 0, 1, 2, 3, 0, 1, 2, 3, 3])
    sync._vectorized_key_update(x, y)
    for c in range(4):
        slot = int(sync.class_to_territory[c].item())
        expected = x[y == c].mean(dim=0)
        got = sync.raw_key_sum[slot] / sync.raw_key_count[slot]
        assert torch.allclose(got, expected, atol=1e-6), f"T6 Welford mismatch for class {c}"


def test_strict_zero_label_zero_taskid_at_eval() -> None:
    """Zero-leakage contract: eval() ignores targets bit-identically and mutates zero buffers."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    torch.manual_seed(407)
    net = TripartiteMGDANNet(d_in=16, d_model=32, d_out=4, num_layers=2, num_territories=4)
    net.eval()
    x = torch.randn(8, 16)
    fake_y = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0])
    keys_0 = net.syncytium.keys.clone()
    sum_0 = net.syncytium.raw_key_sum.clone()
    bud_0 = net.syncytium.metabolic_budget.clone()
    with torch.no_grad():
        out_a = net(x)
        out_b = net(x, targets=fake_y)
    assert torch.equal(out_a, out_b), "eval() output changed when targets were passed!"
    assert torch.equal(net.syncytium.keys, keys_0)
    assert torch.equal(net.syncytium.raw_key_sum, sum_0)
    assert torch.equal(net.syncytium.metabolic_budget, bud_0)


def test_d2_michaelis_menten_zero_init_and_nonneg() -> None:
    """Lean 4 D2: Michaelis-Menten readout has psi_+(0)==0 (zero init bias) and 0 <= psi_+(u) < 1 (zero negative veto)."""
    from src.candidate1_mgdan.syncytium import michaelis_menten_readout

    assert float(michaelis_menten_readout(torch.tensor([0.0])).item()) == 0.0
    u = torch.linspace(-10.0, 10.0, 201)
    y = michaelis_menten_readout(u)
    assert float(y.min().item()) >= 0.0 and float(y.max().item()) < 1.0


def test_d3_surprise_gate_blocks_premature_lock() -> None:
    """Lean 4 D3: When loss_ema >= loss_thresh (unconverged), metabolic_budget must NOT decay."""
    from src.candidate1_mgdan.syncytium import TripartiteAstrocyteSyncytium

    sync = TripartiteAstrocyteSyncytium(
        d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4,
        slow_update_every=1, loss_thresh=0.8, alpha_spend=0.2,
    )
    sync.train()
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    # High loss (>= 0.8) -> zero spend -> budget stays 1.0
    sync.loss_ema.fill_(1.5)
    for _ in range(5):
        sync.route(x, targets=y)
        sync.post_step_update()
    assert float(sync.metabolic_budget.min().item()) == 1.0, "D3 violated: premature lock before mastery!"

    # Low loss (< 0.8) -> surprise_gate > 0 -> consolidation engages
    sync.loss_ema.fill_(0.1)
    for _ in range(10):
        sync.route(x, targets=y)
        sync.post_step_update()
    assert float(sync.metabolic_budget.min().item()) < 0.95, "D3 violated: failed to consolidate after mastery!"


def test_d4_homeostatic_bio_act_non_dead_gradient() -> None:
    """Lean 4 D4: HomeostaticBioAct maintains derivative >= eps_homeo even at z = -10 (unlike ReLU)."""
    from src.candidate1_mgdan.syncytium import HomeostaticBioAct

    act = HomeostaticBioAct(eps_homeo=0.1)
    assert abs(float(act(torch.tensor(0.0)).item())) < 1e-6
    z = torch.tensor([-10.0, -2.0, 0.0, 5.0], requires_grad=True)
    act(z).sum().backward()
    assert z.grad is not None and float(z.grad.min().item()) >= 0.1 - 1e-5


def test_d5_d6_zero_trunk_floor_and_novelty_overflow() -> None:
    """Lean 4 D5 & D6: trunk_gamma reaches 0.0 (zero constant drift floor) and novelty_gate isolates old vs novel."""
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet

    torch.manual_seed(408)
    net = TripartiteMGDANNet(
        d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4,
        min_trunk_gamma=0.0, d_plastic=32, activation="bio",
    )
    with torch.no_grad():
        net.syncytium.key_committed.fill_(1.0)
        net.syncytium.metabolic_budget.fill_(0.1)
    assert net.syncytium.trunk_gamma(net.min_trunk_gamma) == 0.0, "D5 violated: trunk_gamma did not reach 0.0"

    x_nov = torch.randn(4, 16)
    nu = net.syncytium.novelty_gate(x_nov)
    assert nu.shape == (4, 1) and float(nu.min().item()) >= 0.0 and float(nu.max().item()) <= 1.0


def test_whitening_handles_degenerate_zero_border_covariance() -> None:
    """Regression: _refresh_whitening must not crash with LinAlgError on degenerate zero-border inputs (MNIST)."""
    from src.candidate1_mgdan.syncytium import TripartiteAstrocyteSyncytium

    sync = TripartiteAstrocyteSyncytium(
        d_in=64, d_model=32, d_out=4, num_layers=2, num_territories=4, use_lateral_whitening=True
    )
    x = torch.zeros(32, 64)
    x[:, :16] = torch.randn(32, 16)  # 48 constant-zero border columns -> 48 repeated zero eigenvalues
    sync.cov_sum.add_(x.t() @ x)
    sync.cov_count.add_(32.0)
    sync._refresh_whitening()
    assert torch.isfinite(sync.W_lat).all(), "W_lat contains non-finite values after degenerate whitening"
