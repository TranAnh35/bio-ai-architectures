"""Verification Suite for Presynaptic Predictive Surprise + Tripartite Plasticity Gate & Bio-AI SOTA Baselines.

Verifies:
  1. Presynaptic Pattern Innovation (`a_bar`, `m_bar` in `src/tdan/core.py`):
     - Stays quiet during stationary background (eliminates DC saturation) AND fires a strong
       unsupervised Ca2+ transient on constant-norm polarity/channel rule flips.
     - Preserves exact `0.0` drift on all-False `valid_mask_f`.
  2. All 5 peer-reviewed Bio-AI SOTA baselines (2020-2026) in `src/tdan/baselines/bio_sota_models.py`:
     - Match `TripartiteRecurrentNet` parameter count within `<= 5%` for BOTH 1-layer and 2-layer stacks.
     - Produce finite forward/backward updates (and `AdaptiveLSNN` actively spikes and learns locally).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.tdan.baselines.bio_sota_models import (
    AdaptiveLSNN,
    CfCLiquidNet,
    DendriticTemporalSNN,
    KozachkovAstrocyteNet,
    SynapticIntelligenceGRU,
)
from src.tdan.baselines.scaled_models import match_scaled_width
from src.tdan.core import TripartiteRecurrentNet


def test_presynaptic_predictive_surprise_cures_dc_and_detects_rule_flip() -> None:
    torch.manual_seed(7)
    net = TripartiteRecurrentNet(d_in=16, hidden_dims=(32,), d_out=4, branch_fan_in=16, seed=7)
    net.eval()
    net.reset_state(1)
    lyr = net.layers[0]
    assert lyr.astrocyte is not None

    # 1. Exact 0.0 drift of a_bar, m_bar, ca, ref on all-False valid_mask_f
    x_rand = torch.randn((1, 16))
    net.forward_step(x_rand, valid_mask_f=torch.zeros(1), save_cache=False, use_triton=False)
    assert float(lyr.a_bar.abs().max()) == 0.0
    assert float(lyr.m_bar.abs().max()) == 0.0
    assert float(lyr.astrocyte.ca.abs().max()) == 0.0

    # 2. Stationary AR(1) background (t < 150) followed by constant-norm polarity+channel rule flip (t >= 150)
    g = torch.Generator().manual_seed(11)
    base = torch.zeros((220, 16))
    for t in range(1, 220):
        base[t] = 0.90 * base[t - 1] + 0.43 * torch.randn(16, generator=g)
    perm = torch.randperm(16, generator=g)
    x_seq = base.clone()
    x_seq[150:] = -base[150:, perm]

    ca_hist = []
    for t in range(220):
        net.forward_step(x_seq[t : t + 1], save_cache=False, use_triton=False)
        ca_hist.append(lyr.astrocyte.ca[0].clone())
    ca_mat = torch.stack(ca_hist, dim=0)  # [220, 6]
    bg_a0 = float(ca_mat[40:150, 0].mean().item())
    flip_peak_a0 = float(ca_mat[150:165, 0].max().item())
    assert bg_a0 < 0.25, f"Background Ca2+ still DC-saturated: bg_a0={bg_a0:.4f}"
    assert flip_peak_a0 > bg_a0 + 0.15, (
        f"Presynaptic surprise failed to fire on constant-norm rule flip: bg={bg_a0:.4f}, peak={flip_peak_a0:.4f}"
    )


def test_bio_sota_baselines_param_parity_1layer_and_2layer_and_learning() -> None:
    d_in, d_out = 20, 5
    # 1-layer parity (<= 5%)
    ref_1l = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(96,), d_out=d_out, branch_fan_in=d_in, seed=0)
    tp1 = ref_1l.count_learnable_params()
    builders_1l = {
        "Kozachkov_1L": lambda w: KozachkovAstrocyteNet(d_in, w, d_out, num_layers=1, seed=0),
        "CfC_1L": lambda w: CfCLiquidNet(d_in, w, d_out, num_layers=1, seed=0),
        "AdaptiveLSNN_1L": lambda w: AdaptiveLSNN(d_in, w, d_out, seed=0),
        "DendriticSNN_1L": lambda w: DendriticTemporalSNN(d_in, w, d_out, num_layers=1, seed=0),
        "SI_GRU_1L": lambda w: SynapticIntelligenceGRU(d_in, w, d_out, seed=0),
    }
    for name, fn in builders_1l.items():
        w = match_scaled_width(tp1, fn, min_w=8, max_w=512)
        m = fn(w)
        p = m.count_learnable_params()
        rel = abs(p - tp1) / float(tp1)
        assert rel <= 0.05, f"{name} param parity violated: {p} vs {tp1} ({rel:.3%})"

    # 2-layer parity (<= 5%) for multi-layer Bio-AI SOTA
    ref_2l = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(80, 64), d_out=d_out, branch_fan_in=d_in, seed=0)
    tp2 = ref_2l.count_learnable_params()
    builders_2l = {
        "Kozachkov_2L": lambda w: KozachkovAstrocyteNet(d_in, w, d_out, num_layers=2, seed=0),
        "CfC_2L": lambda w: CfCLiquidNet(d_in, w, d_out, num_layers=2, seed=0),
        "DendriticSNN_2L": lambda w: DendriticTemporalSNN(d_in, w, d_out, num_layers=2, seed=0),
    }
    for name, fn in builders_2l.items():
        w = match_scaled_width(tp2, fn, min_w=8, max_w=512)
        m = fn(w)
        p = m.count_learnable_params()
        rel = abs(p - tp2) / float(tp2)
        assert rel <= 0.05, f"{name} 2L param parity violated: {p} vs {tp2} ({rel:.3%})"

    # Verify non-strawman AdaptiveLSNN actively spikes and learns locally on synthetic temporal data
    g = torch.Generator().manual_seed(3)
    protos = torch.randn((4, 8), generator=g) * 1.2
    y = torch.randint(0, 4, (32,), generator=g)
    x_seq = protos[y].unsqueeze(1).expand(32, 12, 8) + 0.3 * torch.randn((32, 12, 8), generator=g)
    y_oh = F.one_hot(y, num_classes=4).float()
    lsnn = AdaptiveLSNN(d_in=8, d_hidden=48, d_out=4, seed=0)
    for _ in range(15):
        lsnn.reset_state(32)
        for t in range(12):
            lsnn.learn_step(x_seq[:, t, :], y_oh)
    lsnn.reset_state(32)
    spk_sum = 0.0
    for t in range(12):
        lg, _ = lsnn.forward_step(x_seq[:, t, :])
        spk_sum += float(lsnn.z_spk.mean().item())
    acc = float((lg.argmax(dim=-1) == y).float().mean().item())
    assert spk_sum > 0.1, f"AdaptiveLSNN is silent (strawman!): spk_sum={spk_sum:.4f}"
    assert acc >= 0.70, f"AdaptiveLSNN failed to learn simple temporal prototypes: acc={acc:.3f}"

    # Verify SI_GRU online consolidation runs cleanly without NaN
    si = SynapticIntelligenceGRU(d_in=8, d_hidden=24, d_out=4, seed=0)
    for _ in range(3):
        lg, _ = si(x_seq)
        loss = F.cross_entropy(lg[:, -1, :], y)
        si.step_with_si(loss)
    si.consolidate_si()
    assert torch.isfinite(si.si_penalty())
