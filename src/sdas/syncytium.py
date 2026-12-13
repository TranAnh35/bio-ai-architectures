"""SDAS: Superposed Dendrite-Astrocyte Syncytium.

Exact 1-to-1 PyTorch implementation of `docs/sdas_equation_spec.md`:
- (Eq. 1) Cross-layer Astrocyte Syncytium `q^(l)` + soft dendritic modulation `g^(l) = 1 + tanh(B q^(l))`.
- (Eq. 2) Slow Sanger/Oja orthogonal subspace basis `U^(l)` + scale-free metabolic debt `a^(l)`.
- (Eq. 3) Syncytium gap-junction homeostasis `a_tilde = a - min(a)` + exact SPD step-level Woodbury
  subspace protection `(I_d + U_tilde^T U_tilde)^{-1}` with `lam = expm1(min(alpha * a_tilde, 16))`.
- (Eq. 4) Online 1/tau hidden class prototypes + zero-sync vectorized Batch-Active Local CE +
  zero-parameter coverage-adaptive WP/TP blending `w_wp = cov_ema` (ADR #5, Lean `SDAS_4`).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_baselines import ContinualModelBase


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class SyncytiumLayer(nn.Module):
    """Superposed Dendrite-Astrocyte Syncytium Layer (2 physical params: `tau`, `alpha`)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_astrocytes: int = 16,
        is_output: bool = False,
        tau: float = 50.0,
        alpha: float = 10.0,
        use_modulation: bool = True,
        use_interlaminar: bool = True,
    ) -> None:
        super().__init__()
        if d_in < 1 or d_out < 1:
            raise ValueError(f"d_in and d_out must be >= 1, got d_in={d_in}, d_out={d_out}")
        if num_astrocytes < 1:
            raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
        if tau <= 1.0:
            raise ValueError(f"tau must be > 1.0, got {tau}")
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0.0, got {alpha}")

        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.M = int(num_astrocytes)
        self.is_output = bool(is_output)
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.use_modulation = bool(use_modulation)
        self.use_interlaminar = bool(use_interlaminar)

        # Learnable weights: basal synapses W (no bias, exact Eq. 1) & astrocyte coupling B (zero-init -> g=1)
        self.W = nn.Parameter(torch.empty(self.d_out, self.d_in))
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(self.d_out, self.M))

        # Slow astrocyte states (non-backprop buffers): orthonormal subspace basis U & metabolic debt a
        if self.M <= self.d_in:
            q_mat, _ = torch.linalg.qr(torch.randn(self.d_in, self.M))
            u_init = q_mat.t().contiguous()
        else:
            u_init = F.normalize(torch.randn(self.M, self.d_in), dim=-1, eps=1e-8)
        self.register_buffer("U", u_init)
        self.register_buffer("a", torch.zeros(self.M))
        self._last_x_hat: Optional[torch.Tensor] = None
        self._w_prev: Optional[torch.Tensor] = None
        self._b_prev: Optional[torch.Tensor] = None

    def compute_homeostatic_gamma(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gap-junction pressure equilibration: `a_tilde = a - min(a)`, `gamma = exp(-alpha * a_tilde)`."""
        a_tilde = (self.a - self.a.min()).clamp(min=0.0)
        gamma = torch.exp(-self.alpha * a_tilde)
        return a_tilde, gamma

    def forward(
        self, x: torch.Tensor, prev_q: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Eq. 1: bit-identical train/eval forward with zero target dependence."""
        x_hat = _rms_norm(x)
        r = F.linear(x_hat, self.U)
        q_raw = (r + prev_q) if (self.use_interlaminar and prev_q is not None) else r
        q = _rms_norm(q_raw)

        lin = F.linear(x_hat, self.W)
        u = lin if self.is_output else F.silu(lin)
        if self.use_modulation:
            g = 1.0 + torch.tanh(F.linear(q, self.B))
            y = g * u
        else:
            y = u

        if self.training:
            self._last_x_hat = x_hat.detach().reshape(-1, self.d_in)
        return y, q

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        """Snapshot pre-step weights so `post_step_update` can project the exact optimizer step (AdamW-safe)."""
        if self.alpha <= 0.0:
            return
        self._w_prev = self.W.detach().clone()
        self._b_prev = self.B.detach().clone() if self.use_modulation else None

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Exact Eq. 3 (step-level SPD Woodbury projection) followed by Eq. 2 (Sanger/Oja U & debt a)."""
        a_tilde, gamma = self.compute_homeostatic_gamma()

        # Part A (Eq. 3): Step-level SPD Woodbury projection with lam = expm1(min(alpha * a_tilde, 16))
        if self.alpha > 0.0 and self._w_prev is not None:
            dw = self.W - self._w_prev
            lam = torch.expm1((self.alpha * a_tilde).clamp(max=16.0))
            u_tilde = torch.sqrt(lam).unsqueeze(-1) * self.U
            eye_m = torch.eye(self.M, device=self.U.device, dtype=self.U.dtype)
            s_m = eye_m + (u_tilde @ u_tilde.t())
            dw_u = dw @ u_tilde.t()
            solved = torch.linalg.solve(s_m, dw_u.t()).t()
            self.W.copy_(self._w_prev + (dw - solved @ u_tilde))
            self._w_prev = None
        if self.alpha > 0.0 and self.use_modulation and self._b_prev is not None:
            db = self.B - self._b_prev
            self.B.copy_(self._b_prev + db * gamma.unsqueeze(0))
            self._b_prev = None

        # Part B (Eq. 2): Sanger/Oja orthogonal subspace update for U and scale-free debt update for a
        if self._last_x_hat is None:
            return
        x_hat = self._last_x_hat
        self._last_x_hat = None
        inv_b = 1.0 / float(max(1, x_hat.shape[0]))

        r = x_hat @ self.U.t()
        e = r.pow(2).mean(dim=0)
        rtx = (r.t() @ x_hat) * inv_b
        rtr_tril = torch.tril((r.t() @ r) * inv_b)
        delta_u = rtx - (rtr_tril @ self.U)
        u_new = self.U + (gamma / self.tau).unsqueeze(-1) * delta_u
        self.U.copy_(F.normalize(u_new, dim=-1, eps=1e-8))

        e_norm = e / (e.sum() + 1e-8)
        self.a.add_((1.0 / self.tau) * gamma * e_norm)

    def flops_per_sample(self) -> int:
        mod_flops = (2 * self.d_out * self.M) if self.use_modulation else 0
        return 2 * self.d_out * self.d_in + 2 * self.M * self.d_in + mod_flops


class SDASNet(ContinualModelBase):
    """Multi-layer Superposed Dendrite-Astrocyte Syncytium Network (with ADR #5 coverage-adaptive WP+TP)."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 2,
        num_astrocytes: int = 16,
        tau: float = 50.0,
        alpha: float = 10.0,
        use_modulation: bool = True,
        use_interlaminar: bool = True,
        use_tp_readout: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {num_layers}")
        self.d_in = int(d_in)
        self.d_model = int(d_model)
        self.d_out = int(d_out)
        self.num_layers = int(num_layers)
        self.num_astrocytes = int(num_astrocytes)
        self.use_tp_readout = bool(use_tp_readout)

        dims = [self.d_in] + [self.d_model] * (self.num_layers - 1) + [self.d_out]
        self.layers = nn.ModuleList(
            [
                SyncytiumLayer(
                    d_in=dims[i],
                    d_out=dims[i + 1],
                    num_astrocytes=num_astrocytes,
                    is_output=(i == self.num_layers - 1),
                    tau=tau,
                    alpha=alpha,
                    use_modulation=use_modulation,
                    use_interlaminar=use_interlaminar,
                )
                for i in range(self.num_layers)
            ]
        )
        self.register_buffer("proto", torch.zeros(self.d_out, self.d_model))
        self.register_buffer("proto_count", torch.zeros(self.d_out))
        self.register_buffer("cov_ema", torch.tensor(1.0))
        self._has_proto: bool = False
        self._last_hidden: Optional[torch.Tensor] = None

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Eq. 4 (ADR #4 & #5): Online 1/tau hidden prototypes + coverage EMA + vectorized Batch-Active CE."""
        if not self.use_tp_readout:
            return F.cross_entropy(logits, targets)
        oh = F.one_hot(targets, self.d_out).to(logits.dtype)
        with torch.no_grad():
            cnt = oh.sum(dim=0)
            cov = (cnt > 0.5).to(logits.dtype).mean()
            inv_tau = 1.0 / self.layers[-1].tau
            self.cov_ema.mul_(1.0 - inv_tau).add_(inv_tau * cov)
            if self._last_hidden is not None:
                h_n = F.normalize(self._last_hidden, dim=-1, eps=1e-6)
                has = (cnt > 0.5).to(h_n.dtype)
                mean_h = (oh.t() @ h_n) / cnt.clamp(min=1.0).unsqueeze(-1)
                first = ((self.proto_count < 0.5) & (cnt > 0.5)).unsqueeze(-1)
                ema_w = (has * inv_tau).unsqueeze(-1)
                updated = self.proto * (1.0 - ema_w) + mean_h * ema_w
                self.proto.copy_(torch.where(first, mean_h, updated))
                self.proto_count.add_(cnt)
                self._has_proto = True
        present = cnt.unsqueeze(0) > 0.5
        masked_logits = logits.masked_fill(~present, -1e9)
        return F.cross_entropy(masked_logits, targets)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets  # Strictly zero target leakage in forward/eval
        h = x.reshape(x.shape[0], -1) if x.ndim > 2 else x
        q: Optional[torch.Tensor] = None
        last_idx = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            if i == last_idx:
                self._last_hidden = h.detach()
            h, q = layer(h, prev_q=q)
        if (not self.training) and self.use_tp_readout and self._has_proto and self._last_hidden is not None:
            h_n = F.normalize(self._last_hidden, dim=-1, eps=1e-6)
            p_n = F.normalize(self.proto, dim=-1, eps=1e-6)
            tp = h_n @ p_n.t()
            wp_z = (h - h.mean(dim=-1, keepdim=True)) / (h.std(dim=-1, keepdim=True, unbiased=False) + 1e-6)
            tp_z = (tp - tp.mean(dim=-1, keepdim=True)) / (tp.std(dim=-1, keepdim=True, unbiased=False) + 1e-6)
            w_wp = self.cov_ema.clamp(0.0, 1.0)
            return w_wp * wp_z + (1.0 - w_wp) * tp_z
        return h

    def post_backward_gate(self) -> None:
        for layer in self.layers:
            layer.post_backward_gate()

    def post_step_update(self) -> None:
        for layer in self.layers:
            layer.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_hidden

    def flops_per_sample(self) -> int:
        return sum(int(layer.flops_per_sample()) for layer in self.layers)
