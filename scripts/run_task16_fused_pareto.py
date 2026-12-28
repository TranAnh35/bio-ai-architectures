"""Task 16 — Fair Graph-vs-Graph & Allocated/Reserved VRAM Pareto Benchmark on RTX 3050.

Benchmarks BOTH real clinical streaming datasets (`PTB-XL 2,675` and `Sleep-EDF-20`) across 5 seeds:
  - Eager vs CUDA Graph (`chunk_size=1` and `chunk_size=10/32`) for `TDAN`
  - Fair Eager vs CUDA Graph (`chunk_size=1` and `chunk_size=10/32`) for `DenseMLP` (`AdamW(capturable=True)`
    + branchless masked CE) and `EPropRSNN` (in-place static buffers)
  - cuDNN `SmallGRU` reference for VRAM & wall-clock context

Transparently reports BOTH:
  - `delta_peak_allocated_mb` AND `delta_peak_reserved_mb` (including CUDA Graph private memory pool!)
  - End-to-end `wall_ms_per_step` (including one-time capture) AND steady-state `replay_ms_per_step`
  - Exact same-seed Macro-F1 parity & self-speedup ratios

Saves full reproducible manifest to `outputs/task16_fused_pareto.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan import (  # noqa: E402
    MEGF10SynapticRewiring,
    TDANFusedRunner,
    TDANNet,
    build_heterogeneous_astrocyte_profile,
)
from src.tdan.baselines import (  # noqa: E402
    DenseMLPClassifierBaseline,
    EPropRSNNClassifierBaseline,
    build_matched_ecg_baselines,
    build_matched_sleep_baselines,
)
from src.tdan.continual_and_ecg import (  # noqa: E402
    PTBXL_CLASSES,
    _build_online_patient_index_blocks,
    _make_one_hot_targets,
    load_ptbxl_streaming_cohort,
    macro_f1_score,
)
from src.tdan.sleep_staging import (  # noqa: E402
    SLEEP_STAGES,
    _eval_tdan_whole_night,
    _pack_nights_tensor,
    load_sleep_edf_cohort,
)


def _gpu_reset_and_baseline(dev: torch.device) -> Tuple[int, int]:
    if dev.type != "cuda":
        return 0, 0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    base_alloc = int(torch.cuda.memory_allocated(dev))
    base_res = int(torch.cuda.memory_reserved(dev))
    torch.cuda.reset_peak_memory_stats(dev)
    return base_alloc, base_res


def _gpu_peak_metrics(dev: torch.device, base_alloc: int, base_res: int) -> Dict[str, float]:
    if dev.type != "cuda":
        return {
            "delta_peak_allocated_mb": 0.0,
            "delta_peak_reserved_mb": 0.0,
            "abs_peak_allocated_mb": 0.0,
            "abs_peak_reserved_mb": 0.0,
        }
    torch.cuda.synchronize(dev)
    peak_alloc = int(torch.cuda.max_memory_allocated(dev))
    peak_res = int(torch.cuda.max_memory_reserved(dev))
    mb = 1024.0 * 1024.0
    return {
        "delta_peak_allocated_mb": float(max(0, peak_alloc - base_alloc)) / mb,
        "delta_peak_reserved_mb": float(max(0, peak_res - base_res)) / mb,
        "abs_peak_allocated_mb": float(peak_alloc) / mb,
        "abs_peak_reserved_mb": float(peak_res) / mb,
    }


def _agg_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = list(rows[0].keys())
    n = float(len(rows))
    out = {k: sum(r[k] for r in rows) / n for k in keys}
    for k in ("macro_f1", "wall_ms_per_step", "delta_peak_allocated_mb", "delta_peak_reserved_mb"):
        if k in out:
            mu = out[k]
            out[f"{k}_std"] = math.sqrt(sum((r[k] - mu) ** 2 for r in rows) / max(1.0, n - 1.0))
    return out


class _DenseMLPGraphRunner:
    """Fair CUDA Graph runner for `DenseMLPClassifierBaseline` using `AdamW(capturable=True)` + shared stream."""

    def __init__(
        self,
        mdl: DenseMLPClassifierBaseline,
        lr: float,
        device: torch.device,
        capture_stream: Optional[Any] = None,
    ) -> None:
        self.mdl = mdl
        self.dev = device
        # Recreate AdamW with `capturable=True` (identical math, enables CUDA Graph capture of AdamW step!)
        self.mdl.opt = torch.optim.AdamW(self.mdl.parameters(), lr=lr, weight_decay=1e-3, capturable=True)
        self._pool = torch.cuda.graphs.graph_pool_handle() if device.type == "cuda" else None
        self._stream = capture_stream if capture_stream is not None else (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._cache: Dict[Tuple[int, int, bool], Tuple[Any, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def _snapshot(self) -> Tuple[List[torch.Tensor], Dict[Any, Any]]:
        params = [p.detach().clone() for p in self.mdl.parameters()]
        opt_state: Dict[Any, Any] = {}
        for k, v in self.mdl.opt.state.items():
            opt_state[k] = {sk: sv.clone() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()}
        return params, opt_state

    def _restore(self, snap: Tuple[List[torch.Tensor], Dict[Any, Any]]) -> None:
        params, opt_state = snap
        with torch.no_grad():
            for p, ps in zip(self.mdl.parameters(), params):
                p.copy_(ps)
            for k, v in opt_state.items():
                cur = self.mdl.opt.state.get(k)
                if cur is not None:
                    for sk, sv in v.items():
                        if isinstance(sv, torch.Tensor) and sk in cur:
                            cur[sk].copy_(sv)

    def _get_or_capture(
        self, bsz: int, t_len: int, has_mask: bool
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        key = (bsz, t_len, has_mask)
        if key in self._cache:
            return self._cache[key]

        d_in = self.mdl.d_in
        x_buf = torch.zeros(bsz, t_len, d_in, device=self.dev, dtype=torch.float32)
        y_buf = torch.zeros(bsz, t_len, device=self.dev, dtype=torch.long)
        m_buf = torch.ones(bsz, t_len, device=self.dev, dtype=torch.bool) if has_mask else None

        # Pre-initialize AdamW state tensors on shared capture stream `s` so cuBLAS never leaks per-stream workspaces!
        w_init = [p.detach().clone() for p in self.mdl.parameters()]
        s = self._stream if self._stream is not None else torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            self.mdl.opt.zero_grad(set_to_none=False)
            loss_init = F.cross_entropy(self.mdl(x_buf[:, 0, :]), y_buf[:, 0])
            loss_init.backward()
            self.mdl.opt.step()
            del loss_init
        torch.cuda.current_stream(self.dev).wait_stream(s)
        with torch.no_grad():
            for p, wi in zip(self.mdl.parameters(), w_init):
                p.copy_(wi)
            for st in self.mdl.opt.state.values():
                for sk, sv in st.items():
                    if isinstance(sv, torch.Tensor):
                        sv.zero_()

        snap = self._snapshot()

        def _body() -> None:
            for ti in range(t_len):
                self.mdl.opt.zero_grad(set_to_none=False)
                logits = self.mdl(x_buf[:, ti, :])
                if m_buf is None:
                    loss = F.cross_entropy(logits, y_buf[:, ti])
                else:
                    per = F.cross_entropy(logits, y_buf[:, ti], reduction="none")
                    mf = m_buf[:, ti].to(dtype=per.dtype)
                    loss = (per * mf).sum() / mf.sum().clamp(min=1.0)
                loss.backward()
                self.mdl.opt.step()

        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                _body()
        torch.cuda.current_stream(self.dev).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool, stream=s):
            _body()
        torch.cuda.synchronize(self.dev)
        self._restore(snap)
        self._cache[key] = (g, x_buf, y_buf, m_buf)
        return self._cache[key]

    def run_sequence(
        self,
        x_seq: torch.Tensor,
        y_seq: torch.Tensor,
        m_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 10,
    ) -> None:
        bsz, t_total, _ = x_seq.shape
        pos = 0
        while pos + chunk_size <= t_total and chunk_size > 1:
            g, xb, yb, mb = self._get_or_capture(bsz, chunk_size, m_seq is not None)
            xb.copy_(x_seq[:, pos : pos + chunk_size, :])
            yb.copy_(y_seq[:, pos : pos + chunk_size])
            if m_seq is not None and mb is not None:
                mb.copy_(m_seq[:, pos : pos + chunk_size])
            g.replay()
            pos += chunk_size
        while pos < t_total:
            g, xb, yb, mb = self._get_or_capture(bsz, 1, m_seq is not None)
            xb.copy_(x_seq[:, pos : pos + 1, :])
            yb.copy_(y_seq[:, pos : pos + 1])
            if m_seq is not None and mb is not None:
                mb.copy_(m_seq[:, pos : pos + 1])
            g.replay()
            pos += 1


class _EPropGraphRunner:
    """Fair CUDA Graph runner for `EPropRSNNClassifierBaseline` using in-place static buffers & shared stream."""

    def __init__(
        self,
        mdl: EPropRSNNClassifierBaseline,
        device: torch.device,
        capture_stream: Optional[Any] = None,
    ) -> None:
        self.mdl = mdl
        self.dev = device
        self._pool = torch.cuda.graphs.graph_pool_handle() if device.type == "cuda" else None
        self._stream = capture_stream if capture_stream is not None else (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._cache: Dict[Tuple[int, int, bool], Tuple[Any, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def _snapshot(self) -> Dict[str, torch.Tensor]:
        return {
            "W_in": self.mdl.W_in.detach().clone(),
            "W_rec": self.mdl.W_rec.detach().clone(),
            "b_rec": self.mdl.b_rec.detach().clone(),
            "W_out": self.mdl.W_out.detach().clone(),
            "b_out": self.mdl.b_out.detach().clone(),
            "h_state": self.mdl.h_state.clone(),
            "e_in": self.mdl.e_in.clone(),
            "e_rec": self.mdl.e_rec.clone(),
            "e_b": self.mdl.e_b.clone(),
        }

    def _restore(self, snap: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.mdl.W_in.copy_(snap["W_in"])
            self.mdl.W_rec.copy_(snap["W_rec"])
            self.mdl.b_rec.copy_(snap["b_rec"])
            self.mdl.W_out.copy_(snap["W_out"])
            self.mdl.b_out.copy_(snap["b_out"])
            self.mdl.h_state.copy_(snap["h_state"])
            self.mdl.e_in.copy_(snap["e_in"])
            self.mdl.e_rec.copy_(snap["e_rec"])
            self.mdl.e_b.copy_(snap["e_b"])

    def _get_or_capture(
        self, bsz: int, t_len: int, has_mask: bool
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        key = (bsz, t_len, has_mask)
        if key in self._cache:
            return self._cache[key]
        if self.mdl.h_state.shape[0] != bsz or self.mdl.h_state.device != self.dev:
            self.mdl.reset_state(batch_size=bsz)
        snap = self._snapshot()
        x_buf = torch.zeros(bsz, t_len, self.mdl.d_in, device=self.dev, dtype=torch.float32)
        y_buf = torch.zeros(bsz, t_len, device=self.dev, dtype=torch.long)
        m_buf = torch.ones(bsz, t_len, device=self.dev, dtype=torch.bool) if has_mask else None

        def _body() -> None:
            for ti in range(t_len):
                if m_buf is None:
                    self.mdl.learn_step(x_buf[:, ti, :], y_buf[:, ti])
                else:
                    self.mdl.learn_step_masked(x_buf[:, ti, :], y_buf[:, ti], valid_mask=m_buf[:, ti])

        s = self._stream if self._stream is not None else torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                _body()
        torch.cuda.current_stream(self.dev).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool, stream=s):
            _body()
        torch.cuda.synchronize(self.dev)
        self._restore(snap)
        self._cache[key] = (g, x_buf, y_buf, m_buf)
        return self._cache[key]

    @torch.no_grad()
    def run_sequence(
        self,
        x_seq: torch.Tensor,
        y_seq: torch.Tensor,
        m_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 10,
    ) -> None:
        bsz, t_total, _ = x_seq.shape
        pos = 0
        while pos + chunk_size <= t_total and chunk_size > 1:
            g, xb, yb, mb = self._get_or_capture(bsz, chunk_size, m_seq is not None)
            xb.copy_(x_seq[:, pos : pos + chunk_size, :])
            yb.copy_(y_seq[:, pos : pos + chunk_size])
            if m_seq is not None and mb is not None:
                mb.copy_(m_seq[:, pos : pos + chunk_size])
            g.replay()
            pos += chunk_size
        while pos < t_total:
            g, xb, yb, mb = self._get_or_capture(bsz, 1, m_seq is not None)
            xb.copy_(x_seq[:, pos : pos + 1, :])
            yb.copy_(y_seq[:, pos : pos + 1])
            if m_seq is not None and mb is not None:
                mb.copy_(m_seq[:, pos : pos + 1])
            g.replay()
            pos += 1


def run_ptbxl_graph_pareto(
    data_dir: Path,
    dev: torch.device,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    num_epochs: int = 8,
    batch_size: int = 64,
    shared_capture_stream: Optional[Any] = None,
) -> Dict[str, Any]:
    """Benchmark PTB-XL 2,675 (exact Task 10 config): Eager vs CUDA Graph across TDAN, DenseMLP, EPropRSNN, SmallGRU."""
    cohort = load_ptbxl_streaming_cohort(data_dir, num_windows=10, manifest_name="scaled_cohort_manifest.csv")
    x_train = cohort["x_train"].to(device=dev)
    y_train = cohort["y_train"].to(device=dev)
    x_test = cohort["x_test"].to(device=dev)
    y_test = cohort["y_test"].to(device=dev)
    n_tr, t_win, d_in = x_train.shape
    n_te = x_test.shape[0]
    n_cls = len(PTBXL_CLASSES)
    hidden_dim = 80
    fan_list = [24, 60]
    rewire_stride = 197

    probe = TDANNet(
        dims=[d_in, hidden_dim, n_cls],
        num_branches=4,
        branch_fan_in=fan_list,
        num_astrocytes=8,
        topology="ring",
        theta_d=2.0,
        beta_theta=0.20,
        use_tripartite_mod=True,
        num_monotone_branches=3,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    )
    target_p = probe.count_learnable_params()
    del probe

    models_order = (
        "TDAN_Ecosystem_Eager",
        "TDAN_Ecosystem_Graph_C1",
        "TDAN_Ecosystem_Graph_C10",
        "DenseMLP_Eager",
        "DenseMLP_Graph_C1",
        "DenseMLP_Graph_C10",
        "EPropRSNN_Eager",
        "EPropRSNN_Graph_C1",
        "EPropRSNN_Graph_C10",
        "SmallGRU_T10",
    )
    per_seed: Dict[str, List[Dict[str, float]]] = {m: [] for m in models_order}
    params_map: Dict[str, int] = {}

    def _build_tdan(seed: int) -> Tuple[TDANNet, MEGF10SynapticRewiring]:
        net = TDANNet(
            dims=[d_in, hidden_dim, n_cls],
            num_branches=4,
            branch_fan_in=fan_list,
            num_astrocytes=8,
            topology="ring",
            theta_d=2.0,
            beta_theta=0.20,
            use_tripartite_mod=True,
            dale_layer0=False,
            ablation="none",
            lr_struct=0.06,
            lr_mod=0.04,
            lambda_e=0.70,
            gamma_meta=0.20,
            eta_homeo=0.002,
            lambda_mod_decay=0.015,
            lambda_kp=0.04,
            c_cap=0.05,
            struct_protect=0.10,
            micro_gain=1.35,
            tonic_background=0.35,
            astro_dt=0.16,
            astro_kappa_gap=0.40,
            shared_batch_astrocyte=False,
            num_monotone_branches=3,
            beta_nmda=0.50,
            readout_mode="divisive_wta",
            sigma_wta=0.25,
            eps_wta=0.25,
            bias_metaplasticity=True,
            seed=seed,
        ).to(device=dev)
        rew = MEGF10SynapticRewiring(
            net=net,
            beta_utility=0.10,
            eps_slope=1e-4,
            alpha_sat=1.0,
            maturity_steps=30,
            prune_fraction=0.005,
            bias_relax=0.15,
            activity_weighted_regrow=False,
            ca_boost=0.20,
            layer_indices=[0, 1],
            seed=seed * 19 + 5,
        )
        return net, rew

    for seed in seeds:
        idx_blocks = _build_online_patient_index_blocks(n_tr, seed=seed, num_epochs=num_epochs, batch_size=batch_size)
        dev_blocks = [[sl.to(device=dev) for sl in blk] for blk in idx_blocks]

        for name in models_order:
            base_alloc, base_res = _gpu_reset_and_baseline(dev)
            if name.startswith("TDAN_"):
                mdl, rew = _build_tdan(seed)
                is_graph = "Graph" in name
                c_size = 10 if name.endswith("C10") else 1
                runner = TDANFusedRunner(mdl, rewirer=rew, use_cuda_graph=is_graph, warmup_steps=3) if is_graph else None
            else:
                ml_map = build_matched_ecg_baselines(
                    d_in=d_in, n_classes=n_cls, target_params=target_p, mlp_lr=1e-3, gru_lr=1e-3, eprop_lr=8e-2, eprop_alpha=0.80, seed=seed
                )
                if name.startswith("DenseMLP"):
                    mdl = ml_map["DenseMLP"].to(device=dev)
                elif name.startswith("EPropRSNN"):
                    mdl = ml_map["EPropRSNN"].to(device=dev)
                else:
                    mdl = ml_map["SmallGRU"].to(device=dev)
                del ml_map
                rew = None
                runner = None

            if seed == seeds[0]:
                params_map[name] = int(mdl.count_learnable_params())

            mlp_gr = (
                _DenseMLPGraphRunner(mdl, lr=1e-3, device=dev, capture_stream=shared_capture_stream)
                if name.startswith("DenseMLP_Graph")
                else None
            )
            ep_gr = (
                _EPropGraphRunner(mdl, device=dev, capture_stream=shared_capture_stream)
                if name.startswith("EPropRSNN_Graph")
                else None
            )

            mdl.train()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            total_frames = 0
            capture_done_t: Optional[float] = None
            frames_after_capture = 0

            for ep_i, blk in enumerate(dev_blocks):
                for b_i, sl in enumerate(blk):
                    xb = x_train.index_select(0, sl)
                    yb = y_train.index_select(0, sl)
                    bsz = int(xb.shape[0])
                    if name.startswith("TDAN_"):
                        yv = _make_one_hot_targets(yb, n_cls=n_cls, dtype=xb.dtype)
                        if runner is not None:
                            # Static-shape padding with valid_mask=False for short tail batch (B < batch_size)
                            # so astrocyte buffers never reallocate & only ONE CUDA Graph is captured!
                            if bsz < batch_size:
                                pad_n = batch_size - bsz
                                xb_p = torch.cat([xb, xb.new_zeros(pad_n, t_win, d_in)], dim=0)
                                yv_p = torch.cat([yv, yv.new_zeros(pad_n, n_cls)], dim=0)
                                vm_p = torch.zeros(batch_size, t_win, device=dev, dtype=torch.bool)
                                vm_p[:bsz, :] = True
                            else:
                                xb_p = xb
                                yv_p = yv
                                vm_p = torch.ones(batch_size, t_win, device=dev, dtype=torch.bool)
                            yv_seq = yv_p.unsqueeze(1).expand(batch_size, t_win, n_cls)
                            runner.reset_state(batch_size=batch_size, reset_traces=True)
                            _, total_frames = runner.run_train_sequence(
                                xb_p,
                                yv_seq,
                                valid_mask_seq=vm_p,
                                chunk_size=c_size,
                                rewire_stride=rewire_stride,
                                step_offset=total_frames,
                            )
                        else:
                            mdl.reset_state(batch_size=bsz, reset_traces=True)
                            for t in range(t_win):
                                total_frames += 1
                                _, cas = mdl.learn_step_masked(xb[:, t, :], yv, rewirer=rew)
                                if rew is not None and total_frames % rewire_stride == 0:
                                    rew.rewire_step(mdl, ca_states=cas)
                    elif name.startswith("DenseMLP"):
                        if mlp_gr is not None:
                            c_sz = 10 if name.endswith("C10") else 1
                            if bsz < batch_size:
                                pad_n = batch_size - bsz
                                xb_p = torch.cat([xb, xb.new_zeros(pad_n, t_win, d_in)], dim=0)
                                yb_p = torch.cat([yb, yb.new_zeros(pad_n)], dim=0)
                                vm_p = torch.zeros(batch_size, t_win, device=dev, dtype=torch.bool)
                                vm_p[:bsz, :] = True
                            else:
                                xb_p = xb
                                yb_p = yb
                                vm_p = torch.ones(batch_size, t_win, device=dev, dtype=torch.bool)
                            mlp_gr.run_sequence(xb_p, yb_p.unsqueeze(1).expand(batch_size, t_win), m_seq=vm_p, chunk_size=c_sz)
                            total_frames += t_win
                        else:
                            for t in range(t_win):
                                mdl.learn_step(xb[:, t, :], yb)
                                total_frames += 1
                    elif name.startswith("EPropRSNN"):
                        if ep_gr is not None:
                            c_sz = 10 if name.endswith("C10") else 1
                            if bsz < batch_size:
                                pad_n = batch_size - bsz
                                xb_p = torch.cat([xb, xb.new_zeros(pad_n, t_win, d_in)], dim=0)
                                yb_p = torch.cat([yb, yb.new_zeros(pad_n)], dim=0)
                                vm_p = torch.zeros(batch_size, t_win, device=dev, dtype=torch.bool)
                                vm_p[:bsz, :] = True
                            else:
                                xb_p = xb
                                yb_p = yb
                                vm_p = torch.ones(batch_size, t_win, device=dev, dtype=torch.bool)
                            mdl.reset_state(batch_size=batch_size)
                            ep_gr.run_sequence(xb_p, yb_p.unsqueeze(1).expand(batch_size, t_win), m_seq=vm_p, chunk_size=c_sz)
                            total_frames += t_win
                        else:
                            mdl.reset_state(batch_size=bsz)
                            for t in range(t_win):
                                mdl.learn_step(xb[:, t, :], yb)
                                total_frames += 1
                    else:
                        mdl.learn_sequence_step(xb, yb)
                        total_frames += t_win

                    if ep_i == 0 and b_i == 1:
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        capture_done_t = time.perf_counter()
                        frames_after_capture = 0
                    elif capture_done_t is not None:
                        frames_after_capture += t_win

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            wall_ms = (t1 - t0) * 1000.0 / float(max(1, total_frames))
            replay_ms = (
                (t1 - capture_done_t) * 1000.0 / float(max(1, frames_after_capture))
                if capture_done_t is not None and frames_after_capture > 0
                else wall_ms
            )
            vram = _gpu_peak_metrics(dev, base_alloc, base_res)

            # Frozen evaluation
            mdl.eval()
            with torch.no_grad():
                if name.startswith("TDAN_"):
                    if runner is not None:
                        runner.reset_state(batch_size=n_te, reset_traces=False)
                        outs_te = runner.run_eval_sequence(x_test, chunk_size=c_size)
                        y_pred = outs_te.sum(dim=1).argmax(dim=-1)
                    else:
                        mdl.reset_state(batch_size=n_te, reset_traces=False)
                        accum = torch.zeros(n_te, n_cls, device=dev, dtype=x_test.dtype)
                        for t in range(t_win):
                            out_t, _, _, _, _ = mdl.forward_step(x_test[:, t, :], update_astrocytes=True)
                            accum = accum + out_t
                        y_pred = accum.argmax(dim=-1)
                elif name.startswith("DenseMLP"):
                    accum = torch.zeros(n_te, n_cls, device=dev)
                    for t in range(t_win):
                        accum = accum + mdl.predict_logits(x_test[:, t, :])
                    y_pred = accum.argmax(dim=-1)
                else:
                    y_pred = mdl.predict_sequence_logits(x_test).argmax(dim=-1)

            mf1 = macro_f1_score(y_test, y_pred, num_classes=n_cls)
            acc = float((y_pred == y_test).float().mean())
            per_seed[name].append(
                {
                    "macro_f1": mf1,
                    "accuracy": acc,
                    "wall_ms_per_step": wall_ms,
                    "replay_ms_per_step": replay_ms,
                    **vram,
                }
            )
            print(
                f"  [PTB-XL seed={seed}] {name:26s} F1={mf1:.4f} wall={wall_ms:.3f}ms replay={replay_ms:.3f}ms "
                f"dAlloc={vram['delta_peak_allocated_mb']:.2f}MB dRes={vram['delta_peak_reserved_mb']:.2f}MB",
                flush=True,
            )
            if runner is not None:
                runner.clear_cache()
            if mlp_gr is not None:
                mlp_gr.clear_cache()
            if ep_gr is not None:
                ep_gr.clear_cache()
            del mdl, rew, runner, mlp_gr, ep_gr
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    summary = {m: _agg_rows(per_seed[m]) for m in models_order}
    for m in models_order:
        summary[m]["learnable_params"] = float(params_map[m])
    eag_ms = summary["TDAN_Ecosystem_Eager"]["wall_ms_per_step"]
    g10_ms = summary["TDAN_Ecosystem_Graph_C10"]["wall_ms_per_step"]
    g1_ms = summary["TDAN_Ecosystem_Graph_C1"]["wall_ms_per_step"]
    return {
        "benchmark": "PTBXL_2675_Online_Streaming",
        "seeds": list(seeds),
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "tdan_self_speedup_c1": eag_ms / max(g1_ms, 1e-6),
        "tdan_self_speedup_c10": eag_ms / max(g10_ms, 1e-6),
        "mlp_self_speedup_c10": summary["DenseMLP_Eager"]["wall_ms_per_step"]
        / max(summary["DenseMLP_Graph_C10"]["wall_ms_per_step"], 1e-6),
        "eprop_self_speedup_c10": summary["EPropRSNN_Eager"]["wall_ms_per_step"]
        / max(summary["EPropRSNN_Graph_C10"]["wall_ms_per_step"], 1e-6),
        "tdan_f1_max_abs_diff_c10_vs_eager": max(
            abs(per_seed["TDAN_Ecosystem_Graph_C10"][i]["macro_f1"] - per_seed["TDAN_Ecosystem_Eager"][i]["macro_f1"])
            for i in range(len(seeds))
        ),
        "summary": summary,
        "per_seed": per_seed,
    }


def run_sleep_edf_graph_pareto(
    data_dir: Path,
    dev: torch.device,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    num_epochs: int = 6,
    shared_capture_stream: Optional[Any] = None,
) -> Dict[str, Any]:
    """Benchmark Sleep-EDF-20 (39 nights, B=27, exact Task 15 config): Eager vs CUDA Graph across TDAN & baselines."""
    cohort = load_sleep_edf_cohort(data_dir)
    train_nights = cohort["train_nights"]
    test_nights = cohort["test_nights"]
    d_in = int(cohort["d_in"])
    n_cls = len(SLEEP_STAGES)
    x_tr_all, y_tr_all, m_tr_all = _pack_nights_tensor(train_nights, device=dev)
    x_te_pad, y_te_pad, m_te_pad = _pack_nights_tensor(test_nights, device=dev)
    n_tr_nights = len(train_nights)
    t_te_max = int(x_te_pad.shape[1])
    n_te_nights = len(test_nights)
    rewire_stride = 197

    # Exact Task 15 val-selected Asymmetric Hetero profile (asym_c5_sharp_peripheral)
    prof = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.14, 0.62),
        g_range=(7.0, 14.0),
        k_rec_range=(1.60, 0.14),
        rho_range=(2.00, 0.40),
        c_base_range=(0.04, 0.14),
    )

    probe = TDANNet(
        dims=[d_in, 48, n_cls],
        num_branches=4,
        branch_fan_in=[24, 32],
        num_astrocytes=5,
        topology="ring",
        theta_d=1.6,
        use_tripartite_mod=True,
        num_monotone_branches=2,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    )
    target_p = probe.count_learnable_params()
    del probe

    models_order = (
        "TDAN_AsymHetero_Eager",
        "TDAN_AsymHetero_Graph_C1",
        "TDAN_AsymHetero_Graph_C32",
        "TDAN_EMA2_Graph_C32",
        "DenseMLP_Eager",
        "DenseMLP_Graph_C32",
        "EPropRSNN_Eager",
        "EPropRSNN_Graph_C32",
        "SmallGRU_T64",
        "SmallGRU_T128_4e3",
    )
    per_seed: Dict[str, List[Dict[str, float]]] = {m: [] for m in models_order}
    params_map: Dict[str, int] = {}

    def _build_sleep_tdan(is_ema2: bool, seed: int) -> Tuple[TDANNet, MEGF10SynapticRewiring]:
        net = TDANNet(
            dims=[d_in, 48, n_cls],
            num_branches=4,
            branch_fan_in=[24, 32],
            num_astrocytes=5,
            topology="ring",
            theta_d=1.6,
            beta_theta=0.22,
            use_tripartite_mod=True,
            dale_layer0=False,
            ablation="wo_excitable_ca" if is_ema2 else "none",
            lr_struct=0.025,
            lr_mod=0.050,
            lambda_e=0.72,
            gamma_meta=1.2,
            eta_homeo=0.005,
            lambda_mod_decay=0.015,
            lambda_kp=0.04,
            c_cap=0.05,
            struct_protect=0.25,
            micro_gain=1.40,
            tonic_background=0.12,
            astro_dt=0.12,
            astro_tau_ref=4.8,
            astro_kappa_gap=0.25,
            astro_c_base=0.08 if is_ema2 else 0.10,
            astro_refractory_mode="symmetric" if is_ema2 else "asymmetric",
            astro_profile=None if is_ema2 else prof,
            ema_eta=0.35 if is_ema2 else 0.25,
            ema_eta_slow=0.015 if is_ema2 else 0.025,
            ema_two_scale_mode="dual_bank",
            share_upstream_microdomain=False,
            excitatory_microdomain=True,
            ema_kappa_gap_linear=0.05,
            shared_batch_astrocyte=False,
            num_monotone_branches=2,
            beta_nmda=0.50,
            readout_mode="divisive_wta",
            sigma_wta=0.25,
            eps_wta=0.25,
            bias_metaplasticity=True,
            seed=seed,
        ).to(device=dev)
        rew = MEGF10SynapticRewiring(
            net=net,
            beta_utility=0.10,
            eps_slope=1e-4,
            alpha_sat=1.0,
            maturity_steps=40,
            prune_fraction=0.02,
            bias_relax=0.15,
            activity_weighted_regrow=False,
            ca_boost=0.20,
            layer_indices=[0, 1],
            seed=seed * 23 + 7,
        )
        return net, rew

    t_eff = int(m_tr_all.any(dim=0).sum())
    xb_full = x_tr_all[:, :t_eff, :]
    yb_full = y_tr_all[:, :t_eff]
    mb_full = m_tr_all[:, :t_eff]
    yv_oh_full = torch.zeros(n_tr_nights, t_eff, n_cls, device=dev, dtype=xb_full.dtype)
    yv_oh_full.scatter_(2, yb_full.unsqueeze(-1), 1.0)

    for seed in seeds:
        for name in models_order:
            base_alloc, base_res = _gpu_reset_and_baseline(dev)
            if name.startswith("TDAN_"):
                is_ema2 = "EMA2" in name
                mdl, rew = _build_sleep_tdan(is_ema2=is_ema2, seed=seed)
                is_graph = "Graph" in name
                c_size = 32 if name.endswith("C32") else 1
                runner = TDANFusedRunner(mdl, rewirer=rew, use_cuda_graph=is_graph, warmup_steps=3) if is_graph else None
            else:
                ml_map = build_matched_sleep_baselines(
                    d_in=d_in, n_classes=n_cls, target_params=target_p, seed=seed
                )
                if name.startswith("DenseMLP"):
                    mdl = ml_map["DenseMLP"].to(device=dev)
                elif name.startswith("EPropRSNN"):
                    mdl = ml_map["EPropRSNN"].to(device=dev)
                else:
                    mdl = ml_map[name].to(device=dev)
                del ml_map
                rew = None
                runner = None

            if seed == seeds[0]:
                params_map[name] = int(mdl.count_learnable_params())

            mlp_gr = (
                _DenseMLPGraphRunner(mdl, lr=1e-3, device=dev, capture_stream=shared_capture_stream)
                if name.startswith("DenseMLP_Graph")
                else None
            )
            ep_gr = (
                _EPropGraphRunner(mdl, device=dev, capture_stream=shared_capture_stream)
                if name.startswith("EPropRSNN_Graph")
                else None
            )

            mdl.train()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            total_steps = 0
            capture_done_t: Optional[float] = None
            steps_after_capture = 0

            for ep_i in range(num_epochs):
                if name.startswith("TDAN_"):
                    if runner is not None:
                        runner.reset_state(batch_size=n_tr_nights, reset_traces=True)
                        _, total_steps = runner.run_train_sequence(
                            xb_full,
                            yv_oh_full,
                            valid_mask_seq=mb_full,
                            chunk_size=c_size,
                            rewire_stride=rewire_stride,
                            step_offset=total_steps,
                        )
                    else:
                        mdl.reset_state(batch_size=n_tr_nights, reset_traces=True)
                        for t in range(t_eff):
                            mt = mb_full[:, t]
                            total_steps += 1
                            _, cas = mdl.learn_step_masked(xb_full[:, t, :], yv_oh_full[:, t, :], valid_mask=mt, rewirer=rew)
                            if rew is not None and total_steps % rewire_stride == 0:
                                rew.rewire_step(mdl, ca_states=[c[mt] for c in cas])
                elif name.startswith("DenseMLP"):
                    if mlp_gr is not None:
                        mlp_gr.run_sequence(xb_full, yb_full, m_seq=mb_full, chunk_size=32)
                        total_steps += t_eff
                    else:
                        for t in range(t_eff):
                            mt = mb_full[:, t]
                            mdl.learn_step(xb_full[mt, t, :], yb_full[mt, t])
                            total_steps += 1
                elif name.startswith("EPropRSNN"):
                    mdl.reset_state(batch_size=n_tr_nights)
                    if ep_gr is not None:
                        ep_gr.run_sequence(xb_full, yb_full, m_seq=mb_full, chunk_size=32)
                        total_steps += t_eff
                    else:
                        for t in range(t_eff):
                            mdl.learn_step_masked(xb_full[:, t, :], yb_full[:, t], valid_mask=mb_full[:, t])
                            total_steps += 1
                else:
                    c_len = 64 if name == "SmallGRU_T64" else 128
                    h_carry: Optional[torch.Tensor] = None
                    for t0_c in range(0, t_eff, c_len):
                        t1_c = min(t_eff, t0_c + c_len)
                        _, h_carry = mdl.learn_tbptt_chunk(
                            xb_full[:, t0_c:t1_c, :], yb_full[:, t0_c:t1_c], valid_mask=mb_full[:, t0_c:t1_c], h_init=h_carry
                        )
                        total_steps += t1_c - t0_c

                if ep_i == 0:
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    capture_done_t = time.perf_counter()
                    steps_after_capture = 0
                else:
                    steps_after_capture += t_eff

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            wall_ms = (t1 - t0) * 1000.0 / float(max(1, total_steps))
            replay_ms = (
                (t1 - capture_done_t) * 1000.0 / float(max(1, steps_after_capture))
                if capture_done_t is not None and steps_after_capture > 0
                else wall_ms
            )
            vram = _gpu_peak_metrics(dev, base_alloc, base_res)

            # Frozen eval()
            mdl.eval()
            with torch.no_grad():
                if name.startswith("TDAN_"):
                    if runner is not None:
                        runner.reset_state(batch_size=n_te_nights, reset_traces=False)
                        outs_pad = runner.run_eval_sequence(x_te_pad, chunk_size=c_size)
                        preds_pad = outs_pad.argmax(dim=-1)
                        y_true_flat = y_te_pad[m_te_pad]
                        y_pred_flat = preds_pad[m_te_pad]
                        mf1 = macro_f1_score(y_true_flat, y_pred_flat, num_classes=n_cls)
                        acc = float((y_true_flat == y_pred_flat).float().mean())
                    else:
                        ev = _eval_tdan_whole_night(mdl, x_te_pad, y_te_pad, m_te_pad, n_cls=n_cls)
                        mf1 = float(ev["macro_f1"])
                        acc = float(ev["accuracy"])
                elif name.startswith("DenseMLP"):
                    logits_pad = mdl.predict_logits(x_te_pad.reshape(n_te_nights * t_te_max, d_in)).view(
                        n_te_nights, t_te_max, n_cls
                    )
                    preds_pad = logits_pad.argmax(dim=-1)
                    y_true_flat = y_te_pad[m_te_pad]
                    y_pred_flat = preds_pad[m_te_pad]
                    mf1 = macro_f1_score(y_true_flat, y_pred_flat, num_classes=n_cls)
                    acc = float((y_true_flat == y_pred_flat).float().mean())
                else:
                    logits_pad = mdl.predict_night_logits(x_te_pad)
                    preds_pad = logits_pad.argmax(dim=-1)
                    y_true_flat = y_te_pad[m_te_pad]
                    y_pred_flat = preds_pad[m_te_pad]
                    mf1 = macro_f1_score(y_true_flat, y_pred_flat, num_classes=n_cls)
                    acc = float((y_true_flat == y_pred_flat).float().mean())

            per_seed[name].append(
                {
                    "macro_f1": mf1,
                    "accuracy": acc,
                    "wall_ms_per_step": wall_ms,
                    "replay_ms_per_step": replay_ms,
                    **vram,
                }
            )
            print(
                f"  [Sleep-EDF seed={seed}] {name:26s} F1={mf1:.4f} wall={wall_ms:.3f}ms replay={replay_ms:.3f}ms "
                f"dAlloc={vram['delta_peak_allocated_mb']:.2f}MB dRes={vram['delta_peak_reserved_mb']:.2f}MB",
                flush=True,
            )
            if runner is not None:
                runner.clear_cache()
            if mlp_gr is not None:
                mlp_gr.clear_cache()
            if ep_gr is not None:
                ep_gr.clear_cache()
            del mdl, rew, runner, mlp_gr, ep_gr
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    summary = {m: _agg_rows(per_seed[m]) for m in models_order}
    for m in models_order:
        summary[m]["learnable_params"] = float(params_map[m])
    eag_ms = summary["TDAN_AsymHetero_Eager"]["wall_ms_per_step"]
    g32_ms = summary["TDAN_AsymHetero_Graph_C32"]["wall_ms_per_step"]
    g1_ms = summary["TDAN_AsymHetero_Graph_C1"]["wall_ms_per_step"]
    return {
        "benchmark": "SleepEDF_20_WholeNight_Streaming",
        "seeds": list(seeds),
        "batch_nights": n_tr_nights,
        "num_epochs": num_epochs,
        "tdan_self_speedup_c1": eag_ms / max(g1_ms, 1e-6),
        "tdan_self_speedup_c32": eag_ms / max(g32_ms, 1e-6),
        "mlp_self_speedup_c32": summary["DenseMLP_Eager"]["wall_ms_per_step"]
        / max(summary["DenseMLP_Graph_C32"]["wall_ms_per_step"], 1e-6),
        "eprop_self_speedup_c32": summary["EPropRSNN_Eager"]["wall_ms_per_step"]
        / max(summary["EPropRSNN_Graph_C32"]["wall_ms_per_step"], 1e-6),
        "tdan_f1_max_abs_diff_c32_vs_eager": max(
            abs(per_seed["TDAN_AsymHetero_Graph_C32"][i]["macro_f1"] - per_seed["TDAN_AsymHetero_Eager"][i]["macro_f1"])
            for i in range(len(seeds))
        ),
        "summary": summary,
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 16 Graph-vs-Graph Pareto benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "outputs" / "task16_fused_pareto.json"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(f"=== Task 16 Fused CUDA Graph Pareto Benchmark on {gpu_name} (torch {torch.__version__}) ===", flush=True)

    # One-time cuBLAS/cuDNN warmup on BOTH default stream AND shared capture stream so no baseline
    # pays an unfair one-time cuBLAS workspace initialization tax or leaks per-stream workspaces!
    shared_stream: Optional[Any] = None
    if dev.type == "cuda":
        shared_stream = torch.cuda.Stream(device=dev)
        a = torch.randn(32, 32, device=dev)
        _ = a @ a
        shared_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(shared_stream):
            _ = a @ a
        torch.cuda.current_stream(dev).wait_stream(shared_stream)
        del a
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()

    ptbxl_res = run_ptbxl_graph_pareto(
        REPO_ROOT / "data" / "ptbxl", dev=dev, seeds=args.seeds, shared_capture_stream=shared_stream
    )
    sleep_res = run_sleep_edf_graph_pareto(
        REPO_ROOT / "data" / "sleep_edf", dev=dev, seeds=args.seeds, shared_capture_stream=shared_stream
    )

    payload = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "seeds": list(args.seeds),
        "ptbxl": ptbxl_res,
        "sleep_edf": sleep_res,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Task 16 Pareto manifest to {out_p}", flush=True)
    print(
        f"PTB-XL TDAN speedup: C1={ptbxl_res['tdan_self_speedup_c1']:.2f}x, "
        f"C10={ptbxl_res['tdan_self_speedup_c10']:.2f}x, "
        f"F1_max_diff={ptbxl_res['tdan_f1_max_abs_diff_c10_vs_eager']:.6f}",
        flush=True,
    )
    print(
        f"Sleep-EDF TDAN speedup: C1={sleep_res['tdan_self_speedup_c1']:.2f}x, "
        f"C32={sleep_res['tdan_self_speedup_c32']:.2f}x, "
        f"F1_max_diff={sleep_res['tdan_f1_max_abs_diff_c32_vs_eager']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
