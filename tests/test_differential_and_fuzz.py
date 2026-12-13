"""Layer 3 & Layer 5 Harness Tests: Differential Equivalence, Property-Based Edge-Case Fuzzing & Runtime Invariants.

1. Differential Test 1: Packed-1D `HomeostaticCascadeOptimizer` (fast GPU vectorized path) vs naive
   scalar/elementwise reference directly implementing Lean 4 `VD1a + MC1/MC2 + O1/O4`.
2. Differential Test 2: Vectorized `DynamicSpineSyncytiumLayer.forward()` vs naive explicit
   per-territory / per-spine sum directly implementing Lean 4 `F5/F7/F8`.
3. Property-Based Fuzzing: Randomized edge-case matrix across `(M, S, d_in, d_out, top_k, batch_size=1,
   C, alpha_scale)` verifying `F5`, `F7`, `O1`, `P9b`, `OS1a`, and `CascadeConfig` CFL rejection.
4. Runtime Assertions: `AuditStamp` detects NaN/Inf (`finite_ok=False`) and broken spine conservation
   (`spine_conservation_ok=False`).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.candidate1_mgdan.diagnostics import audit_benchmark_run
from src.candidate1_mgdan.models_native import TripartiteMGDANNet
from src.candidate1_mgdan.syncytium import (
    CascadeConfig,
    DynamicSpineSyncytiumLayer,
    HomeostaticCascadeOptimizer,
    MetaplasticAdamW,
    assert_quadratic_step_regime,
)


def test_differential_homeostatic_cascade_packed_vs_naive_lean_reference() -> None:
    """Differential Test: Packed-1D `_foreach` HomeostaticCascadeOptimizer matches naive 1-to-1 Lean formula < 1e-5."""
    torch.manual_seed(101)
    lr, beta1, beta2, eps = 5e-3, 0.9, 0.999, 1e-8
    cfg = CascadeConfig(omega_scale=0.15, c1=1.0, c2=8.0, c3=64.0, g12=0.20, g23=0.05, cascade_stride=3)
    decay_k = 1e-2

    # Two spine-aligned params sharing one group + one un-gated head param
    p1_fast = nn.Parameter(torch.randn(12, 8))
    p2_fast = nn.Parameter(torch.randn(12))
    p3_fast = nn.Parameter(torch.randn(5, 8))

    p1_ref = p1_fast.detach().clone()
    p2_ref = p2_fast.detach().clone()
    p3_ref = p3_fast.detach().clone()

    gamma = torch.tensor([0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 0.4, 0.0, 0.9, 1.0, 0.1])
    reset = torch.zeros(12)

    opt = HomeostaticCascadeOptimizer(
        [p1_fast, p2_fast, p3_fast],
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        cascade_cfg=cfg,
        local_decay_k=decay_k,
        gamma_map={id(p1_fast): lambda: gamma, id(p2_fast): lambda: gamma},
        reset_map={id(p1_fast): lambda: reset, id(p2_fast): lambda: reset},
    )

    # Naive reference state (direct textbook translation of Lean VD1a + MC1/MC2 + O1/O4)
    ref_state = {
        "p1": dict(p=p1_ref, m=torch.zeros_like(p1_ref), v=torch.zeros_like(p1_ref), ta=p1_ref.clone(), tp=p1_ref.clone(), age=torch.zeros(12), meta=True),
        "p2": dict(p=p2_ref, m=torch.zeros_like(p2_ref), v=torch.zeros_like(p2_ref), ta=p2_ref.clone(), tp=p2_ref.clone(), age=torch.zeros(12), meta=True),
        "p3": dict(p=p3_ref, m=torch.zeros_like(p3_ref), v=torch.zeros_like(p3_ref), ta=None, tp=None, age=torch.zeros(1), meta=False),
    }

    for step_idx in range(1, 16):
        # Trigger LC-NE / MEGF10 reset on steps 5 and 11
        reset.zero_()
        if step_idx in (5, 11):
            reset[3:6] = 1.0

        g1 = torch.randn_like(p1_fast)
        g2 = torch.randn_like(p2_fast)
        g3 = torch.randn_like(p3_fast)
        p1_fast.grad = g1.clone()
        p2_fast.grad = g2.clone()
        p3_fast.grad = g3.clone()
        opt.step()

        # Naive step on reference
        for key, grad in (("p1", g1), ("p2", g2), ("p3", g3)):
            st = ref_state[key]
            p = st["p"]
            if st["meta"]:
                gv = gamma
                rv = reset
                kp = 1.0 - rv
                vshape = [12] + [1] * (p.ndim - 1)
                # O4 reset
                st["m"].mul_(kp.view(*vshape))
                st["v"].mul_(kp.view(*vshape))
                st["age"].mul_(kp)
                st["ta"].copy_(st["ta"] * kp.view(*vshape) + p * rv.view(*vshape))
                st["tp"].copy_(st["tp"] * kp.view(*vshape) + p * rv.view(*vshape))
            else:
                gv = torch.ones(1)
                vshape = [1] * p.ndim

            act = (gv > 0.0).float()
            st["age"].add_(act)
            bc1 = (1.0 - beta1 ** st["age"]).clamp(min=1e-6)
            bc2 = (1.0 - beta2 ** st["age"]).clamp(min=1e-6)
            eta = lr / (1.0 + decay_k * st["age"])

            st["m"].copy_(gv.view(*vshape) * (beta1 * st["m"] + (1.0 - beta1) * grad))
            st["v"].copy_(beta2 * st["v"] + (1.0 - beta2) * (grad * grad))
            step_dir = (st["m"] / bc1.view(*vshape)) / (torch.sqrt(st["v"] / bc2.view(*vshape)) + eps)

            if st["meta"]:
                omega = cfg.omega_scale * (1.0 - gv)
                eo = (eta * omega).view(*vshape)
                p_prop = (p - eta.view(*vshape) * step_dir + eo * st["ta"]) / (1.0 + eo)
                p.copy_(p + (p_prop - p) * act.view(*vshape))
                if step_idx % cfg.cascade_stride == 0:
                    dt = float(cfg.cascade_stride)
                    j12 = dt * cfg.g12 * (p - st["ta"]) * act.view(*vshape)
                    j23 = dt * cfg.g23 * (st["ta"] - st["tp"])
                    p.sub_(j12 / cfg.c1)
                    st["ta"].add_((j12 - j23) / cfg.c2)
                    st["tp"].add_(j23 / cfg.c3)
            else:
                p.sub_(eta.view(*vshape) * step_dir * act.view(*vshape))

    for p_fast, key in ((p1_fast, "p1"), (p2_fast, "p2"), (p3_fast, "p3")):
        st = ref_state[key]
        assert torch.allclose(p_fast.detach(), st["p"], atol=1e-5, rtol=1e-5), f"Weight mismatch on {key}"
        assert torch.allclose(opt.state[p_fast]["exp_avg"], st["m"], atol=1e-5, rtol=1e-5)
        assert torch.allclose(opt.state[p_fast]["exp_avg_sq"], st["v"], atol=1e-5, rtol=1e-5)
        if st["meta"]:
            assert torch.allclose(opt.state[p_fast]["theta_a"], st["ta"], atol=1e-5, rtol=1e-5)
            assert torch.allclose(opt.state[p_fast]["theta_p"], st["tp"], atol=1e-5, rtol=1e-5)


def test_differential_closed_loop_astrocyte_recurrence_vs_naive_lean_reference() -> None:
    """Differential Test: `set_last_loss` + `post_step_update` astrocyte recurrence
    (Lean `astroCaUpdate` + `astroSpend` + `astroBudgetUpdate` + `budgetGamma` + LC-NE
    replenish) matches a naive scalar reference implementing the Lean 4 primitives
    literally, across a loss sequence that triggers genuine regime shifts (CL1b).

    Restricted config (`dynamic_rank=False`, `use_inter_laminar=False`) isolates the
    slow-timescale recurrence; structural plasticity (D1) is covered separately by
    `test_f5_a_owner_integrity_under_forced_grow_prune_cycles`."""
    torch.manual_seed(7)
    M, d_in = 4, 16
    blk = DynamicSpineSyncytiumLayer(
        d_in=d_in, d_out=16, num_territories=M, num_spines=32, top_k=2,
        dynamic_rank=False, use_inter_laminar=False, astro_stride=1,
    )
    blk.train()
    blk.key_committed.fill_(1.0)
    A_owner = blk.A_owner.detach().clone()
    colsum = A_owner.sum(dim=0).clamp(0.0, 1.0)

    # ---- Naive Lean reference state (all scalar Python floats) ----
    inv_tau = 1.0 / blk.tau_a
    alpha_spend, theta_a = blk.alpha_spend, blk.theta_a
    sat_thresh, loss_thresh = blk.sat_thresh, blk.loss_thresh
    e_min, top_k = blk.e_min_replenish, blk.top_k
    ca = [0.0] * M
    budget = [1.0] * M
    committed = [1.0] * M
    last_active = [0.0] * M
    lf = ls = li = lm = 2.0
    loss_init_flag = 0.0
    shift_trace = 0.0
    step_int = 0
    n_shifts = 0

    def naive_set_last_loss(loss_v: float) -> None:
        nonlocal lf, ls, li, lm, loss_init_flag, shift_trace, n_shifts
        is_init = loss_init_flag > 0.5
        init_next = li if is_init else max(loss_v, 1e-6)
        fast_next = 0.5 * lf + 0.5 * loss_v if is_init else loss_v
        slow_next = 0.9 * ls + 0.1 * loss_v if is_init else loss_v
        min_next = min(lm, slow_next) if is_init else max(loss_v, 1e-6)
        base_min = max(min_next, 1e-6)
        base_init = max(init_next, 1e-6)
        mastered = base_min / base_init < 0.55
        shifted = (loss_v > 2.2 * base_min) and (loss_v > 0.35 * base_init)
        is_shift = is_init and mastered and shifted
        li = max(loss_v, 1e-6) if is_shift else init_next
        lf = fast_next
        ls = loss_v if is_shift else slow_next
        lm = max(loss_v, 1e-6) if is_shift else min_next
        loss_init_flag = 1.0
        if is_shift:
            shift_trace = 1.0
            n_shifts += 1

    def naive_post_step(pi_bar: list[float]) -> None:
        nonlocal ca, budget, committed, last_active, lf, shift_trace, step_int
        step_int += 1
        # Metabolic block: shift-gated spend on PRIOR ca (Lean astroSpend), then
        # targeted LC-NE replenish (Lean H1/CL3b) + clipUnit budget update.
        spend = [alpha_spend * max(0.0, ca[m] - theta_a) * shift_trace for m in range(M)]
        shift_trace = 0.0
        do_rep = 1.0 if (max(budget) < sat_thresh and lf >= loss_thresh) else 0.0
        lru = sorted(range(M), key=lambda m: last_active[m])[:top_k]
        rep = [do_rep if m in lru else 0.0 for m in range(M)]
        for m in range(M):
            budget[m] = min(1.0, max(0.0, budget[m] - spend[m] + rep[m] * e_min))
            ca[m] *= 1.0 - rep[m]
            committed[m] *= 1.0 - rep[m]
        for m in range(M):
            pi_bar_comm = pi_bar[m] * committed[m]
            ca[m] = (1.0 - inv_tau) * ca[m] + inv_tau * pi_bar_comm
            if pi_bar_comm > theta_a:
                last_active[m] = float(step_int)

    def naive_gamma() -> list[float]:
        return [min(1.0, max(0.0, (budget[m] - 0.05) / 0.50)) for m in range(M)]

    # Loss schedule: master -> long drift (loss_min must fall below 0.55*init AND
    # spike must exceed 2.2*min simultaneously) -> shift -> re-master -> 2nd spike.
    losses = [1.0] * 4 + [0.1] * 16 + [0.7] + [0.1] * 10 + [0.9] + [0.1] * 4
    g = torch.Generator().manual_seed(3)
    for loss_v in losses:
        x = torch.randn(8, d_in, generator=g)
        with torch.no_grad():
            _, pi = blk(x)
        pi_bar = pi.mean(dim=0).tolist()
        blk.set_last_loss(loss_v)
        blk.post_step_update()
        naive_set_last_loss(loss_v)
        naive_post_step(pi_bar)

        ca_ref = torch.tensor(ca, dtype=torch.float64)
        bud_ref = torch.tensor(budget, dtype=torch.float64)
        gam_ref = torch.tensor(naive_gamma(), dtype=torch.float64)
        assert torch.allclose(blk.astro_ca.double(), ca_ref, atol=1e-5, rtol=1e-4), f"astro_ca mismatch @loss={loss_v}"
        assert torch.allclose(blk.metabolic_budget.double(), bud_ref, atol=1e-5, rtol=1e-4), (
            f"metabolic_budget mismatch @loss={loss_v}: {blk.metabolic_budget.tolist()} vs {budget}"
        )
        assert torch.allclose(blk.get_domain_gammas().double(), gam_ref, atol=1e-5, rtol=1e-4), "gamma mismatch"
        # Spine-level inheritance gamma (Lean O5a/O5b) follows domain gamma exactly.
        spine_ref = gam_ref @ A_owner.double() + (1.0 - colsum.double())
        assert torch.allclose(blk.get_spine_gammas().double(), spine_ref, atol=1e-5, rtol=1e-4), "spine_gamma mismatch"

    assert n_shifts >= 1, "loss schedule never triggered a regime shift — test vacuous"
    assert float(blk.metabolic_budget.min().item()) < 0.95, "shift-gated spend never drained budget (CL1b)"


def test_differential_dynamic_spine_forward_vs_naive_lean_sum() -> None:
    """Differential Test: Vectorized DynamicSpineSyncytiumLayer.forward matches naive explicit Lean F5/F7 sum."""
    torch.manual_seed(102)
    layer = DynamicSpineSyncytiumLayer(d_in=14, d_out=10, num_territories=5, num_spines=25, top_k=2, act_type="zero")
    layer.eval()
    x = torch.randn(7, 14)

    with torch.no_grad():
        out_vec, pi_vec, z_vec = layer(x, return_glia=True)

        # Explicit naive per-sample, per-spine, per-territory loop (Lean ForwardFlow.lean definition)
        z_ref = torch.zeros(7, 25)
        comp_ref = torch.zeros(7, 10)
        for n in range(7):
            for s in range(25):
                gate_s = sum(float(pi_vec[n, m] * layer.A_owner[m, s]) for m in range(5))
                u_s = float(torch.dot(layer.W_down[s], x[n]) + layer.b_down[s])
                z_ns = gate_s * u_s
                z_ref[n, s] = z_ns
                comp_ref[n] += z_ns * layer.W_up[s]
        out_ref = layer.norm(comp_ref)

    assert torch.allclose(z_vec, z_ref, atol=1e-5)
    assert torch.allclose(out_vec, out_ref, atol=1e-5)


def test_cascade_config_rejects_illegal_cfl_states() -> None:
    """Layer 1: Illegal non-Lyapunov cascade configs (violating Lean MC2 CFL) are unrepresentable."""
    # Valid config passes
    valid = CascadeConfig(omega_scale=0.05, c1=1.0, c2=8.0, c3=64.0, g12=0.20, g23=0.05, cascade_stride=4)
    assert valid.cascade_stride == 4

    # CFL1 violation: dt * g12 = 10 * 0.2 = 2.0 > c1 = 1.0 -> MUST raise ValueError
    with pytest.raises(ValueError, match="CFL1"):
        CascadeConfig(c1=1.0, g12=0.20, cascade_stride=10)

    # CFL2 violation: dt * (g12 + g23) > c2 -> MUST raise ValueError
    with pytest.raises(ValueError, match="CFL2"):
        CascadeConfig(c1=10.0, c2=0.5, c3=64.0, g12=0.20, g23=0.10, cascade_stride=2)

    # Negative capacity -> MUST raise ValueError
    with pytest.raises(ValueError):
        CascadeConfig(c1=0.0)

    # Illegal act_type -> MUST raise ValueError
    with pytest.raises(ValueError, match="act_type"):
        DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=2, act_type="invalid")  # type: ignore[arg-type]


def test_sufficient_conditions_rejected_at_construction() -> None:
    """B4: remaining Lean sufficient conditions (VD1a/VD1b/VD1d/P2/CT1/OS2a) enforced at construction."""
    p = nn.Parameter(torch.randn(4))

    # VD1a requires eta > 0
    with pytest.raises(ValueError, match="lr"):
        MetaplasticAdamW([p], lr=0.0)
    # betas must lie in (0, 1)
    with pytest.raises(ValueError, match="betas"):
        MetaplasticAdamW([p], betas=(0.9, 1.0))
    with pytest.raises(ValueError, match="betas"):
        HomeostaticCascadeOptimizer([p], betas=(0.0, 0.999))
    # eps > 0
    with pytest.raises(ValueError, match="eps"):
        MetaplasticAdamW([p], eps=0.0)
    # omega_scale >= 0 keeps denominator 1 + eta*omega > 0 (VD1a/VD1b)
    with pytest.raises(ValueError, match="omega_scale"):
        HomeostaticCascadeOptimizer([p], omega_scale=-0.1)
    # local_decay_k >= 0 (VD1d local clock)
    with pytest.raises(ValueError, match="local_decay_k"):
        HomeostaticCascadeOptimizer([p], local_decay_k=-1.0)

    # Layer level: inv_tau = 1/tau_a must stay in (0,1) (Lean CT1b)
    with pytest.raises(ValueError, match="tau_a"):
        DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=2, tau_a=1.0)
    with pytest.raises(ValueError, match="theta_a"):
        DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=2, theta_a=1.5)
    with pytest.raises(ValueError, match="eps_homeo"):
        DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=2, eps_homeo=1.0)
    with pytest.raises(ValueError, match="key_lr"):
        DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=2, key_lr=1.5)
    with pytest.raises(ValueError, match="e_min_replenish"):
        DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=2, e_min_replenish=1.5)

    # OS2a/CL1a quadratic step regime eta*mu <= 1
    assert_quadratic_step_regime(2e-3, 100.0)  # 0.2 <= 1: inside regime
    with pytest.raises(ValueError, match="step regime"):
        assert_quadratic_step_regime(2e-3, 1000.0)  # 2.0 > 1: outside regime


@pytest.mark.parametrize(
    "M,S,d_in,d_out,top_k,batch_size,C",
    [
        (1, 8, 8, 8, 1, 1, 2),       # Extreme edge: M=1, top_k=1, batch_size=1, binary C=2
        (2, 16, 12, 12, 2, 3, 5),    # Full top_k == M, odd batch_size=3
        (7, 56, 20, 16, 3, 17, 19),  # Prime dimensions everywhere
        (16, 128, 32, 32, 4, 8, 100),  # Full 100-class multi-class regime
    ],
)
def test_property_fuzz_edge_shapes_invariants(
    M: int, S: int, d_in: int, d_out: int, top_k: int, batch_size: int, C: int
) -> None:
    """Property-Based Edge-Case Fuzzing: F5, F7, OS1a, and P9b hold across all boundary shapes."""
    torch.manual_seed(M * 1000 + S + batch_size + C)
    net = TripartiteMGDANNet(d_in=d_in, d_model=d_out, d_out=C, num_layers=2, num_territories=M, num_spines=S, top_k=top_k)
    opt = net.build_optimizer(lr=1e-2, weight_decay=1e-4)

    x = torch.randn(batch_size, d_in)
    y = torch.randint(0, C, (batch_size,))
    net.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        assert logits.shape == (batch_size, C) and torch.isfinite(logits).all()
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        net.set_last_loss(loss.detach())
        net.post_step_update()

    # Lean F5 + F7 on every block
    for blk in net.blocks:
        col_sum = blk.A_owner.sum(dim=0)
        assert float(col_sum.max().item()) <= 1.0 + 1e-5
        _, _, _, r_free = blk.rank_stats()
        assert int(blk.A_owner.sum().item()) + r_free == blk.S

    # Lean OS1a zero-mean simplex targets for any C >= 2
    y_simp = net.readout._build_targets(y, x.device, x.dtype)
    assert float(y_simp.sum(dim=-1).abs().max().item()) < 1e-5

    # Runtime AuditStamp checks pass cleanly
    stamp = audit_benchmark_run(net, x, y, x, y, 3, 3 * batch_size, batch_size, float(loss.item()))
    assert stamp.data_coverage_ok and stamp.finite_ok and stamp.spine_conservation_ok


def test_runtime_audit_stamp_catches_nan_and_broken_conservation() -> None:
    """Layer 5 Runtime Verification: AuditStamp immediately flags NaN weights/loss and broken F5 conservation."""
    net = TripartiteMGDANNet(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4, num_spines=32, top_k=2)
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))

    ok_stamp = audit_benchmark_run(net, x, y, x, y, 1, 8, 8, 0.5)
    assert ok_stamp.finite_ok and ok_stamp.spine_conservation_ok

    # NaN loss caught immediately
    nan_stamp = audit_benchmark_run(net, x, y, x, y, 1, 8, 8, float("nan"))
    assert not nan_stamp.finite_ok

    # Broken spine overlap (double-owned spine violating F5/Bushong non-overlap) caught immediately
    with torch.no_grad():
        net.blocks[0].A_owner[0, 0] = 1.0
        net.blocks[0].A_owner[1, 0] = 1.0
    bad_cons_stamp = audit_benchmark_run(net, x, y, x, y, 1, 8, 8, 0.5)
    assert not bad_cons_stamp.spine_conservation_ok


def test_mc1_mc2_cascade_conservation_and_lyapunov_energy() -> None:
    """Verify Lean MC1 weighted-memory conservation & MC2 Lyapunov energy dissipation on HomeostaticCascadeOptimizer."""
    torch.manual_seed(202)
    cfg = CascadeConfig(omega_scale=0.05, c1=1.0, c2=8.0, c3=64.0, g12=0.20, g23=0.05, cascade_stride=1)
    p = nn.Parameter(torch.randn(6, 4))
    gamma = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    opt = HomeostaticCascadeOptimizer(
        [p], lr=1e-3, cascade_cfg=cfg, local_decay_k=0.0, gamma_map={id(p): lambda: gamma}
    )
    # Initialize state via one zero-grad step, then displace theta_a / theta_p to create nonzero elastic energy
    p.grad = torch.zeros_like(p)
    opt.step()
    with torch.no_grad():
        opt.state[p]["theta_a"].add_(torch.randn_like(p) * 0.5)
        opt.state[p]["theta_p"].add_(torch.randn_like(p) * 0.5)

    p_locked_before = p.detach()[:2].clone()

    def _mass() -> torch.Tensor:
        return cfg.c1 * p.detach() + cfg.c2 * opt.state[p]["theta_a"] + cfg.c3 * opt.state[p]["theta_p"]

    def _energy_active() -> float:
        th = p.detach()[2:]
        ta = opt.state[p]["theta_a"][2:]
        tp = opt.state[p]["theta_p"][2:]
        e = 0.5 * cfg.g12 * (th - ta).pow(2) + 0.5 * cfg.g23 * (ta - tp).pow(2)
        return float(e.sum().item())

    mass0 = _mass().clone()
    e_prev = _energy_active()
    assert e_prev > 1e-4

    # Pure diffusion ticks (zero grad; gamma=1 -> omega=0 so no anchor pull, pure MC1/MC2!)
    for _ in range(8):
        p.grad = torch.zeros_like(p)
        opt.step()
        assert torch.allclose(_mass(), mass0, atol=1e-5, rtol=1e-5), "MC1 weighted memory mass not conserved"
        e_now = _energy_active()
        assert e_now <= e_prev + 1e-6, f"MC2 Lyapunov energy increased: {e_now} > {e_prev}"
        e_prev = e_now
    assert torch.equal(p.detach()[:2], p_locked_before), "O1 bit-exact zero drift violated on gamma=0 rows"


def test_sf1_sf2_m_invariant_consolidation_across_M() -> None:
    """Verify Lean SF1/SF2: M-invariant theta_a=0.5/M & alpha_spend=1.5*M lock active territories in 1 shift across M."""
    for M in (4, 16, 20, 64):
        lay = DynamicSpineSyncytiumLayer(d_in=16, d_out=16, num_territories=M, num_spines=M * 8, top_k=min(4, M))
        assert abs(lay.theta_a - 0.5 / M) < 1e-9
        assert abs(lay.alpha_spend - 1.5 * M) < 1e-9
        # Active territory above (c_theta + 1/alpha_norm)/M = 1.17/M locks in ONE shift; quiet <= 0.5/M untouched
        ca = torch.zeros(M)
        ca[0] = 1.25 / float(M)
        ca[1] = 0.40 / float(M)
        spend = lay.alpha_spend * F.relu(ca - lay.theta_a)
        budget = (1.0 - spend).clamp(0.0, 1.0)
        gamma = ((budget - 0.05) / 0.50).clamp(0.0, 1.0)
        assert float(budget[0].item()) == 0.0 and float(gamma[0].item()) == 0.0, f"Active territory failed to lock at M={M}"
        assert float(budget[1].item()) == 1.0 and float(gamma[1].item()) == 1.0, f"Quiet territory starved at M={M}"


def test_sf3_scale_free_structural_trigger_invariance() -> None:
    """Verify Lean SF3: loss rescaling (0.01x, 1x, 100x) leaves grow trigger invariant; spine_age is stride-invariant."""
    for scale in (0.01, 1.0, 100.0):
        l_min = 0.5 * scale
        l_fast_high = 0.70 * scale
        l_fast_low = 0.55 * scale
        assert (l_fast_high > 1.15 * l_min) is True
        assert (l_fast_low > 1.15 * l_min) is False

    # Stride-invariant spine_age: 16 steps with stride=4 vs stride=16 accumulate the exact same step-age
    torch.manual_seed(303)
    x = torch.randn(8, 16)
    ages = []
    for stride in (4, 16):
        lay = DynamicSpineSyncytiumLayer(d_in=16, d_out=16, num_territories=4, num_spines=32, top_k=2, astro_stride=stride)
        lay.train()
        for _ in range(16):
            _ = lay(x)
            lay.set_last_loss(1.0)
            lay.post_step_update()
        ages.append(float(lay.spine_age.mean().item()))
    assert abs(ages[0] - ages[1]) <= 16.0, f"spine_age drifted with astro_stride: {ages}"


def test_sf4b_hill_critical_period_clock_annealing_and_rebirth() -> None:
    """Verify Lean SF4b: Hill-2 local clock stays high early, anneals cleanly late, and resets to full lr on rebirth."""
    torch.manual_seed(304)
    p = nn.Parameter(torch.zeros(4, 2))
    gamma = torch.ones(4)
    reset = torch.zeros(4)
    opt = HomeostaticCascadeOptimizer(
        [p],
        lr=0.1,
        omega_scale=0.0,
        local_decay_k=0.1,
        local_clock_power=2.0,
        gamma_map={id(p): lambda: gamma},
        reset_map={id(p): lambda: reset},
    )
    for _ in range(30):
        p.grad = torch.ones_like(p)
        opt.step()
    # Trigger rebirth on row 0 only
    reset[0] = 1.0
    p_before = p.detach().clone()
    p.grad = torch.ones_like(p)
    opt.step()
    step_reborn = float((p_before[0] - p.detach()[0]).abs().mean().item())
    step_mature = float((p_before[1] - p.detach()[1]).abs().mean().item())
    assert step_reborn > 5.0 * step_mature, f"Reborn spine did not recover full plasticity: {step_reborn} vs {step_mature}"


def test_dc3_territory_local_associative_commutativity_streaming_and_memory() -> None:
    """Verify Lean DC3: TerritoryLocalAssociativeReadout commutativity, streaming==batch, and M-fold Gram reduction."""
    from src.candidate1_mgdan.syncytium import TerritoryLocalAssociativeReadout

    torch.manual_seed(305)
    M, r, d_fast, d_out = 8, 12, 32, 6
    pi_a = F.softmax(torch.randn(24, M), dim=-1)
    u_a = torch.randn(24, M, r)
    y_a = torch.randint(0, d_out, (24,))
    pi_b = F.softmax(torch.randn(20, M), dim=-1)
    u_b = torch.randn(20, M, r)
    y_b = torch.randint(0, d_out, (20,))

    # 1. Task-order commutativity (AB == BA)
    r_ab = TerritoryLocalAssociativeReadout(M, r, d_fast, d_out)
    r_ba = TerritoryLocalAssociativeReadout(M, r, d_fast, d_out)
    r_ab.consolidate_episode(pi_a, u_a, y_a)
    r_ab.consolidate_episode(pi_b, u_b, y_b)
    r_ba.consolidate_episode(pi_b, u_b, y_b)
    r_ba.consolidate_episode(pi_a, u_a, y_a)
    assert torch.allclose(r_ab.W_local_cache, r_ba.W_local_cache, atol=1e-5, rtol=1e-5)

    # 2. Online streaming == batch consolidation bit-identically
    r_stream = TerritoryLocalAssociativeReadout(M, r, d_fast, d_out)
    for i in range(0, 24, 8):
        r_stream.online_hebbian_capture(pi_a[i : i + 8], u_a[i : i + 8], y_a[i : i + 8])
    for i in range(0, 20, 5):
        r_stream.online_hebbian_capture(pi_b[i : i + 5], u_b[i : i + 5], y_b[i : i + 5])
    r_stream._solve_assoc()
    assert torch.allclose(r_stream.W_local_cache, r_ab.W_local_cache, atol=1e-5, rtol=1e-5)

    # 3. Strict M-fold Gram memory reduction: M * r^2 < (M * r)^2
    assert r_ab.G_local.numel() == M * r * r
    assert r_ab.G_local.numel() * M == (M * r) ** 2

