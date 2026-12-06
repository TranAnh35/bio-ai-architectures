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
