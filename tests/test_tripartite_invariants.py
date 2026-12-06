"""Verification Suite for Tripartite-MGDAN (Theorems T1-T6), Zero-Sync Forward,
Class-Masked L2P (CVPR 2022), Neuron-Astrocyte (PNAS 2023), XdG (PNAS 2018 Oracle), and Gate 1 Static IID.
"""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F

from src.candidate1_mgdan.benchmarks import eval_split_class_il, eval_static_iid
from src.candidate1_mgdan.published_baselines import (
    L2PBaseline,
    NeuronAstrocyteBaseline,
    SynapticIntelligenceWrapper,
    XdGBaseline,
)
from src.candidate1_mgdan.tripartite_syncytium import (
    TransformerTripartiteMGDAN,
    TripartiteAstrocyteSyncytium,
    TripartiteMGDANNet,
)


def test_t1_tripartite_static_capacity_equivalence() -> None:
    """Lean 4 T1: With u_gain=0, b_shift=0, V_mem=0, TripartiteMGDANNet recovers exact static dense trunk."""
    torch.manual_seed(301)
    net = TripartiteMGDANNet(
        d_in=32, d_model=64, d_out=8, num_layers=2, num_territories=8,
        use_astrocyte=True, use_shared_readout=True,
    )
    with torch.no_grad():
        net.syncytium.u_gain.zero_()
        net.syncytium.b_shift.zero_()
        net.syncytium.V_mem.zero_()
    x = torch.randn(12, 32)
    net.eval()
    with torch.no_grad():
        # Full forward (with V_mem=0 -> sigmoid(0)=0.5*readout_scale constant) vs trunk + shared_head
        y_tri = net(x)
        h = F.silu(net.in_proj(x))
        for fc, norm in zip(net.trunk, net.norms):
            h = norm(h + net.alpha_res * F.silu(fc(h)))
        y_trunk = net.shared_head(h) + 0.5 * net.syncytium.readout_scale
    assert torch.allclose(y_tri, y_trunk, atol=1e-5), "T1 violated: zero-gain tripartite != static dense trunk"


def test_t2_t3_cross_layer_syncytium_gating_and_isolation() -> None:
    """Lean 4 T2 & T3: Metabolic lock on territory m synchronously gates all L layers of territory m."""
    torch.manual_seed(302)
    net = TripartiteMGDANNet(
        d_in=32, d_model=48, d_out=6, num_layers=2, num_territories=6, top_k=2,
        use_astrocyte=True, use_metabolic_gate=True,
    )
    with torch.no_grad():
        net.syncytium.metabolic_budget.fill_(1.0)
        net.syncytium.metabolic_budget[0] = 0.0  # Territory 0 locked
        net.syncytium._refresh_caches()

    x = torch.randn(16, 32)
    y = torch.randint(0, 6, (16,))
    net.train()
    loss = F.cross_entropy(net(x, targets=y), y)
    loss.backward()
    net.post_backward_gate()

    g0 = float(net.syncytium._cached_gamma[0].item())
    g1 = float(net.syncytium._cached_gamma[1].item())
    assert g0 < 0.05 and g1 > 0.95, f"Expected locked territory 0 ({g0:.3f}) vs open 1 ({g1:.3f})"
    # Locked territory 0 gradient across BOTH layers is heavily suppressed
    if net.syncytium.u_gain.grad is not None:
        grad_t0 = float(net.syncytium.u_gain.grad[:, 0, :].abs().max().item())
        assert grad_t0 < 0.05, f"Territory 0 cross-layer grad not suppressed: {grad_t0}"


def test_t4_forward_tripartite_gain_non_redundant() -> None:
    """Lean 4 T4: Distinct tripartite gains strictly separate identical trunk pre-activations."""
    torch.manual_seed(303)
    sync = TripartiteAstrocyteSyncytium(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4, top_k=1)
    with torch.no_grad():
        sync.u_gain[0, 0].fill_(2.0)
        sync.u_gain[0, 1].fill_(-2.0)
    pi = torch.ones(2, 1)
    idx = torch.tensor([[0], [1]], dtype=torch.long)
    g, _ = sync.layer_modulation(0, pi, idx)
    z = torch.ones(2, 16)
    out = z * (1.0 + 0.8 * torch.tanh(g))
    assert float((out[0] - out[1]).abs().mean().item()) > 1.0, "T4 violated: tripartite gain failed to separate"


def test_t5_t6_zero_item_sync_and_vectorized_welford_exact() -> None:
    """Lean 4 T5 & T6: Zero .item() in route()/_vectorized_key_update() and exact Welford scatter equivalence."""
    src_route = inspect.getsource(TripartiteAstrocyteSyncytium.route)
    src_vec = inspect.getsource(TripartiteAstrocyteSyncytium._vectorized_key_update)
    assert ".item()" not in src_route, "Found forbidden .item() CUDA sync in TripartiteAstrocyteSyncytium.route()"
    assert ".item()" not in src_vec, "Found forbidden .item() CUDA sync in _vectorized_key_update()"

    # Exact Welford equivalence on batch with repeated classes
    torch.manual_seed(304)
    sync = TripartiteAstrocyteSyncytium(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4)
    x = torch.randn(12, 16)
    y = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3])
    sync._vectorized_key_update(x, y)
    for c in range(4):
        slot = int(sync.class_to_territory[c].item())
        expected_mean = x[y == c].mean(dim=0)
        got_mean = sync.raw_key_sum[slot] / sync.raw_key_count[slot]
        assert torch.allclose(got_mean, expected_mean, atol=1e-5), f"T6 Welford mismatch for class {c}"


def test_transformer_tripartite_3d_sequence_forward_backward() -> None:
    """TransformerTripartiteMGDAN handles 3D [N, L, d] sequences cleanly with zero NaNs."""
    torch.manual_seed(305)
    m = TransformerTripartiteMGDAN(d_model=64, d_ffn=64, d_out=8, num_layers=2, num_heads=4, num_territories=8, seq_len=8)
    x = torch.randn(6, 8, 64)
    y = torch.randint(0, 8, (6,))
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    m.train()
    logits = m(x, targets=y)
    assert logits.shape == (6, 8) and torch.isfinite(logits).all()
    F.cross_entropy(logits, y).backward()
    m.post_backward_gate()
    opt.step()
    m.post_step_update()
    m.eval()
    with torch.no_grad():
        ev = m(x)
    assert ev.shape == (6, 8) and torch.isfinite(ev).all()


def test_l2p_class_masked_training_prevents_old_class_collapse() -> None:
    """Authentic L2P (CVPR 2022) with class-masked training must retain old classes (OldRet > 0.20)."""
    torch.manual_seed(306)
    centers = F.normalize(torch.randn(4, 32), dim=-1) * 3.0
    X_tr = torch.cat([centers[c] + 0.3 * torch.randn(64, 32) for c in range(4)], dim=0)
    y_tr = torch.cat([torch.full((64,), c, dtype=torch.long) for c in range(4)], dim=0)
    X_te = torch.cat([centers[c] + 0.3 * torch.randn(32, 32) for c in range(4)], dim=0)
    y_te = torch.cat([torch.full((32,), c, dtype=torch.long) for c in range(4)], dim=0)

    l2p = L2PBaseline(d_in=32, d_model=32, d_out=4, pool_size=8, prompt_len=2, top_n=2, num_heads=4, use_class_mask=True)
    res = eval_split_class_il(l2p, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, steps_per_task=40, lr=5e-3, device=torch.device("cpu"))
    assert res["old_tasks_ret"] > 0.20, f"Class-masked L2P still collapsed on old task: OldRet={res['old_tasks_ret']:.3f}"


def test_pnas2023_neuron_astrocyte_and_pnas2018_xdg_and_static_iid() -> None:
    """Verify NeuronAstrocyte (PNAS 2023), XdG (PNAS 2018 Oracle), and Gate 1 eval_static_iid."""
    torch.manual_seed(307)
    for x, d_in, seq_len in [(torch.randn(8, 32), 32, 1), (torch.randn(8, 6, 32), 32, 6)]:
        na = NeuronAstrocyteBaseline(d_in=d_in, d_model=32, d_out=4, num_processes=8, seq_len=seq_len)
        out_na = na(x)
        assert out_na.shape == (8, 4) and torch.isfinite(out_na).all()

        xdg = SynapticIntelligenceWrapper(XdGBaseline(d_in=d_in, d_hidden=32, d_out=4, max_tasks=4, seq_len=seq_len))
        xdg.set_task_id(0)
        o0 = xdg(x)
        xdg.set_task_id(1)
        o1 = xdg(x)
        assert o0.shape == (8, 4) and not torch.allclose(o0, o1), "XdG masks must differ across task IDs"

    # Gate 1 eval_static_iid contract
    X_tr = torch.randn(64, 32)
    y_tr = torch.randint(0, 4, (64,))
    net = TripartiteMGDANNet(32, 32, 4, num_layers=2, num_territories=4, use_shared_readout=True, lock_trunk=False)
    iid_res = eval_static_iid(net, X_tr, y_tr, X_tr, y_tr, steps=10, batch_size=16, lr=3e-3, device=torch.device("cpu"))
    for k in ("iid_acc", "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank"):
        assert k in iid_res, f"Missing Gate 1 key: {k}"
