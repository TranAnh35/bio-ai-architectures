"""Task 16 — Static-Buffer CUDA Graph & Fused Execution Runner for TDAN (`TDANFusedRunner`).

Eliminates Python/ATen kernel-launch overhead (~70-90 small GPU kernels per online timestep)
without changing a single biological or mathematical equation of TDAN:
  1. Static-Buffer In-Place Contract:
     All recurrent state tensors (`astrocyte.ca/ref/ca_fast`, `plasticity._traces`, `MEGF10`
     `utility/age/input_activity`, `branch_idx`, `W`, `W_mod`, `B`, `B_mod`, biases) remain at
     invariant memory addresses (`.data_ptr()`) across capture, replay, and outside-graph rewiring.
  2. Snapshot-Restore Capture:
     Warmup and `torch.cuda.CUDAGraph` capture run on a non-default stream with a shared graph
     memory pool (`graph_pool_handle()`), then restore all mutable weights/states in-place via
     `.copy_()` so capture introduces ZERO numerical drift before the first real replay.
  3. Single-Step (`chunk_size=1`) & Multi-Step Chunked (`chunk_size=10, 32`) Replay:
     Unrolls `chunk_len` online timesteps inside a single CUDA Graph for BOTH `train` (including
     branchless `valid_mask` + `MEGF10.observe`) and frozen `eval()`, with automatic `chunk_len=1`
     tail fallback and zero-overhead CPU/Windows fallback when CUDA is unavailable.
  4. Explicit Outside-Graph `MEGF10.rewire_step()`:
     Because structural rewiring uses `torch.nonzero` and `torch.Generator`, it runs strictly
     outside CUDA Graph on the default stream with stream synchronization, updating `branch_idx`
     and replaced spines strictly in-place (preserving `.data_ptr()`, zero recapture required).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/softmax/.backward()/.item()/.numpy()).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .megf10_rewiring import MEGF10SynapticRewiring
from .network import TDANNet

TRITON_AVAILABLE: bool = importlib.util.find_spec("triton") is not None


@dataclass
class _CapturedGraphEntry:
    """Static I/O buffers and captured `torch.cuda.CUDAGraph` for a fixed `(mode, B, T, mask)` key."""

    graph: Any  # torch.cuda.CUDAGraph
    x_buf: torch.Tensor
    target_buf: Optional[torch.Tensor]
    mask_buf: Optional[torch.Tensor]
    out_buf: torch.Tensor
    last_ca_bufs: List[torch.Tensor]
    last_d_prime_bufs: List[torch.Tensor]
    last_r0_buf: Optional[torch.Tensor]
    state_ptrs: Dict[str, int]


class TDANFusedRunner:
    """Static-buffer CUDA Graph & fused execution engine for `TDANNet` (+ optional `MEGF10SynapticRewiring`)."""

    def __init__(
        self,
        net: TDANNet,
        rewirer: Optional[MEGF10SynapticRewiring] = None,
        use_cuda_graph: bool = True,
        use_ca_gating: bool = True,
        update_astrocytes: bool = True,
        warmup_steps: int = 3,
    ) -> None:
        if warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps}")
        if net.ablation == "wo_tripartite_synapse":
            raise NotImplementedError(
                "TDANFusedRunner does not support ablation='wo_tripartite_synapse'; use eager TDANNet.learn_step()."
            )
        self.net = net
        self.rewirer = rewirer
        self.use_ca_gating = bool(use_ca_gating)
        self.update_astrocytes = bool(update_astrocytes)
        self.warmup_steps = int(warmup_steps)

        dev = self._net_device()
        self.cuda_graph_enabled = bool(use_cuda_graph and dev.type == "cuda" and torch.cuda.is_available())
        self._graph_pool: Optional[Any] = (
            torch.cuda.graphs.graph_pool_handle() if self.cuda_graph_enabled else None
        )
        self._capture_stream: Optional[Any] = (
            torch.cuda.Stream(device=dev) if self.cuda_graph_enabled else None
        )
        self._cache: Dict[Tuple[str, int, int, bool, bool, bool, str], _CapturedGraphEntry] = {}
        self._last_ca_states: Optional[List[torch.Tensor]] = None
        self._last_d_prime: Optional[List[torch.Tensor]] = None
        self._last_r0: Optional[torch.Tensor] = None

    def _net_device(self) -> torch.device:
        return self.net.layers[0].dendrite.W.device

    def _net_dtype(self) -> torch.dtype:
        return self.net.layers[0].dendrite.W.dtype

    def backend_info(self) -> Dict[str, Any]:
        """Return active execution backend metadata (CUDA Graph, optional Triton availability, cache size)."""
        dev = self._net_device()
        return {
            "backend": "cuda_graph" if self.cuda_graph_enabled else "eager",
            "cuda_available": bool(torch.cuda.is_available()),
            "triton_available": bool(TRITON_AVAILABLE),
            "device": str(dev),
            "cached_graphs": len(self._cache),
        }

    def clear_cache(self) -> None:
        """Release all captured CUDA Graphs (call if moving `net` across devices or dtypes)."""
        self._cache.clear()
        self._last_ca_states = None
        self._last_d_prime = None
        self._last_r0 = None

    def snapshot_buffer_ptrs(self) -> Dict[str, int]:
        """Record exact `.data_ptr()` addresses of all static weights, buffers, traces, and MEGF10 states."""
        ptrs: Dict[str, int] = {}
        for idx, lyr in enumerate(self.net.layers):
            dend = lyr.dendrite
            ptrs[f"L{idx}.W"] = int(dend.W.data_ptr())
            ptrs[f"L{idx}.branch_idx"] = int(dend.branch_idx.data_ptr())
            if dend.W_mod is not None:
                ptrs[f"L{idx}.W_mod"] = int(dend.W_mod.data_ptr())
            if dend.b_branch is not None:
                ptrs[f"L{idx}.b_branch"] = int(dend.b_branch.data_ptr())
            if dend.b_soma is not None:
                ptrs[f"L{idx}.b_soma"] = int(dend.b_soma.data_ptr())
            ptrs[f"L{idx}.astro.ca"] = int(lyr.astrocyte.ca.data_ptr())
            ptrs[f"L{idx}.astro.ref"] = int(lyr.astrocyte.ref.data_ptr())
            if hasattr(lyr.astrocyte, "ca_fast"):
                ptrs[f"L{idx}.astro.ca_fast"] = int(lyr.astrocyte.ca_fast.data_ptr())
            if hasattr(lyr.astrocyte, "micro"):
                ptrs[f"L{idx}.astro.micro"] = int(lyr.astrocyte.micro.data_ptr())
            if idx < len(self.net.plasticity.traces):
                tr = self.net.plasticity.traces[idx]
                ptrs[f"L{idx}.tr.e_struct"] = int(tr.e_struct.data_ptr())
                if tr.e_mod is not None:
                    ptrs[f"L{idx}.tr.e_mod"] = int(tr.e_mod.data_ptr())
                if tr.e_b_branch is not None:
                    ptrs[f"L{idx}.tr.e_b_branch"] = int(tr.e_b_branch.data_ptr())
                if tr.e_b_soma is not None:
                    ptrs[f"L{idx}.tr.e_b_soma"] = int(tr.e_b_soma.data_ptr())
            if idx > 0 and (idx - 1) < len(self.net.plasticity.feedback_weights):
                ptrs[f"L{idx - 1}.fb.B"] = int(self.net.plasticity.feedback_weights[idx - 1].data_ptr())
                if self.net.plasticity._has_fb_mod[idx - 1]:
                    ptrs[f"L{idx - 1}.fb.B_mod"] = int(self.net.plasticity.feedback_mod_weights[idx - 1].data_ptr())
        if self.rewirer is not None:
            for idx, st_m in self.rewirer.states.items():
                ptrs[f"MEGF10.L{idx}.utility"] = int(st_m.utility.data_ptr())
                ptrs[f"MEGF10.L{idx}.age"] = int(st_m.age.data_ptr())
                ptrs[f"MEGF10.L{idx}.input_activity"] = int(st_m.input_activity.data_ptr())
        return ptrs

    @torch.no_grad()
    def _ensure_static_state_allocated(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        """Ensure all dynamic state buffers have exact shape `(B, ...)` on `(device, dtype)` before capture."""
        eff_b = 1 if self.net.shared_batch_astrocyte else batch_size
        for lyr in self.net.layers:
            ca = lyr.astrocyte.ca
            if ca.shape != (eff_b, lyr.num_astrocytes) or ca.device != device or ca.dtype != dtype:
                lyr.reset_astrocyte(batch_size=eff_b, device=device, dtype=dtype)
        # Ensure plasticity trace buffers match layer device/dtype/shape
        need_tr_reset = len(self.net.plasticity.traces) != len(self.net.dendrite_layers)
        if not need_tr_reset:
            for lyr, tr in zip(self.net.dendrite_layers, self.net.plasticity.traces):
                if tr.e_struct.device != lyr.W.device or tr.e_struct.dtype != lyr.W.dtype:
                    need_tr_reset = True
                    break
        if need_tr_reset:
            self.net.plasticity.reset_traces(self.net.dendrite_layers)
        if self.rewirer is not None:
            for idx in self.rewirer.layer_indices:
                dend = self.net.layers[idx].dendrite
                st_m = self.rewirer.states[idx]
                if st_m.utility.device != dend.W.device or st_m.utility.dtype != dend.W.dtype:
                    st_m.utility = st_m.utility.to(device=dend.W.device, dtype=dend.W.dtype)
                    st_m.age = st_m.age.to(device=dend.W.device, dtype=dend.W.dtype)
                    st_m.input_activity = st_m.input_activity.to(device=dend.W.device, dtype=dend.W.dtype)

    @torch.no_grad()
    def _snapshot_mutable_state(self) -> Dict[str, Any]:
        """Clone all mutable weights, traces, astrocyte states, and MEGF10 states before capture warmup."""
        snap: Dict[str, Any] = {
            "weights": [],
            "fb": [p.clone() for p in self.net.plasticity.feedback_weights],
            "fb_mod": [p.clone() for p in self.net.plasticity.feedback_mod_weights],
            "traces": [],
            "astro": [],
            "megf10": {},
        }
        for lyr in self.net.layers:
            dend = lyr.dendrite
            snap["weights"].append(
                (
                    dend.W.clone(),
                    None if dend.W_mod is None else dend.W_mod.clone(),
                    None if dend.b_branch is None else dend.b_branch.clone(),
                    None if dend.b_soma is None else dend.b_soma.clone(),
                )
            )
            snap["astro"].append(
                (
                    lyr.astrocyte.ca.clone(),
                    lyr.astrocyte.ref.clone(),
                    lyr.astrocyte.ca_fast.clone() if hasattr(lyr.astrocyte, "ca_fast") else None,
                    lyr.astrocyte.micro.clone() if hasattr(lyr.astrocyte, "micro") else None,
                )
            )
        for tr in self.net.plasticity.traces:
            snap["traces"].append(
                (
                    tr.e_struct.clone(),
                    None if tr.e_mod is None else tr.e_mod.clone(),
                    None if tr.e_b_branch is None else tr.e_b_branch.clone(),
                    None if tr.e_b_soma is None else tr.e_b_soma.clone(),
                )
            )
        if self.rewirer is not None:
            for idx, st_m in self.rewirer.states.items():
                snap["megf10"][idx] = (st_m.utility.clone(), st_m.age.clone(), st_m.input_activity.clone())
        return snap

    @torch.no_grad()
    def _restore_mutable_state_inplace(self, snap: Dict[str, Any]) -> None:
        """Restore all snapshotted mutable tensors strictly in-place (`.copy_()`) preserving `.data_ptr()`."""
        for idx, lyr in enumerate(self.net.layers):
            dend = lyr.dendrite
            w_s, wm_s, bb_s, bs_s = snap["weights"][idx]
            dend.W.copy_(w_s)
            if dend.W_mod is not None and wm_s is not None:
                dend.W_mod.copy_(wm_s)
            if dend.b_branch is not None and bb_s is not None:
                dend.b_branch.copy_(bb_s)
            if dend.b_soma is not None and bs_s is not None:
                dend.b_soma.copy_(bs_s)
            ca_s, ref_s, cf_s, mi_s = snap["astro"][idx]
            lyr.astrocyte.ca.copy_(ca_s)
            lyr.astrocyte.ref.copy_(ref_s)
            if cf_s is not None and hasattr(lyr.astrocyte, "ca_fast"):
                lyr.astrocyte.ca_fast.copy_(cf_s)
            if mi_s is not None and hasattr(lyr.astrocyte, "micro"):
                lyr.astrocyte.micro.copy_(mi_s)
        for idx, p in enumerate(self.net.plasticity.feedback_weights):
            p.copy_(snap["fb"][idx])
        for idx, p in enumerate(self.net.plasticity.feedback_mod_weights):
            p.copy_(snap["fb_mod"][idx])
        for idx, tr in enumerate(self.net.plasticity.traces):
            es_s, em_s, ebb_s, ebs_s = snap["traces"][idx]
            tr.e_struct.copy_(es_s)
            if tr.e_mod is not None and em_s is not None:
                tr.e_mod.copy_(em_s)
            if tr.e_b_branch is not None and ebb_s is not None:
                tr.e_b_branch.copy_(ebb_s)
            if tr.e_b_soma is not None and ebs_s is not None:
                tr.e_b_soma.copy_(ebs_s)
        if self.rewirer is not None:
            for idx, (u_s, a_s, ia_s) in snap["megf10"].items():
                st_m = self.rewirer.states[idx]
                st_m.utility.copy_(u_s)
                st_m.age.copy_(a_s)
                st_m.input_activity.copy_(ia_s)

    @torch.no_grad()
    def _capture_graph(
        self,
        mode: str,
        batch_size: int,
        chunk_len: int,
        has_mask: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> _CapturedGraphEntry:
        """Capture a static-buffer CUDA Graph for `(mode, batch_size, chunk_len, has_mask)` with zero state drift."""
        d_in = self.net.dims[0]
        d_out = self.net.dims[-1]
        self._ensure_static_state_allocated(batch_size=batch_size, device=device, dtype=dtype)
        snap = self._snapshot_mutable_state()

        if chunk_len == 1:
            x_buf = torch.zeros(batch_size, d_in, device=device, dtype=dtype)
            target_buf = torch.zeros(batch_size, d_out, device=device, dtype=dtype) if mode == "train" else None
            mask_buf = torch.ones(batch_size, device=device, dtype=torch.bool) if (mode == "train" and has_mask) else None
            out_buf = torch.zeros(batch_size, d_out, device=device, dtype=dtype)
        else:
            x_buf = torch.zeros(batch_size, chunk_len, d_in, device=device, dtype=dtype)
            target_buf = (
                torch.zeros(batch_size, chunk_len, d_out, device=device, dtype=dtype) if mode == "train" else None
            )
            mask_buf = (
                torch.ones(batch_size, chunk_len, device=device, dtype=torch.bool)
                if (mode == "train" and has_mask)
                else None
            )
            out_buf = torch.zeros(batch_size, chunk_len, d_out, device=device, dtype=dtype)

        last_ca_bufs = [
            torch.zeros(batch_size, lyr.dendrite.d_out, lyr.dendrite.num_branches, device=device, dtype=dtype)
            for lyr in self.net.layers
        ]
        last_d_prime_bufs = (
            [
                torch.zeros(batch_size, lyr.dendrite.d_out, lyr.dendrite.num_branches, device=device, dtype=dtype)
                for lyr in self.net.layers
            ]
            if mode == "eval"
            else []
        )
        last_r0_buf = (
            torch.zeros(batch_size, self.net.layers[0].dendrite.d_out, device=device, dtype=dtype)
            if mode == "eval"
            else None
        )

        def _body() -> None:
            if mode == "train":
                assert target_buf is not None
                if chunk_len == 1:
                    out_t, cas_t = self.net.learn_step_masked(
                        x_buf,
                        target_buf,
                        valid_mask=mask_buf,
                        use_ca_gating=self.use_ca_gating,
                        update_astrocytes=self.update_astrocytes,
                        rewirer=self.rewirer,
                    )
                    out_buf.copy_(out_t)
                    for i_l, c_t in enumerate(cas_t):
                        last_ca_bufs[i_l].copy_(c_t)
                else:
                    cas_last: List[torch.Tensor] = []
                    for t_i in range(chunk_len):
                        m_i = None if mask_buf is None else mask_buf[:, t_i]
                        out_t, cas_last = self.net.learn_step_masked(
                            x_buf[:, t_i, :],
                            target_buf[:, t_i, :],
                            valid_mask=m_i,
                            use_ca_gating=self.use_ca_gating,
                            update_astrocytes=self.update_astrocytes,
                            rewirer=self.rewirer,
                        )
                        out_buf[:, t_i, :].copy_(out_t)
                    for i_l, c_t in enumerate(cas_last):
                        last_ca_bufs[i_l].copy_(c_t)
            else:
                if chunk_len == 1:
                    out_t, _, sts_t, _, cas_t = self.net.forward_step(
                        x_buf, update_astrocytes=self.update_astrocytes
                    )
                    out_buf.copy_(out_t)
                    for i_l, c_t in enumerate(cas_t):
                        last_ca_bufs[i_l].copy_(c_t)
                    for i_l, st_t in enumerate(sts_t):
                        last_d_prime_bufs[i_l].copy_(st_t.d_prime)
                    if last_r0_buf is not None:
                        last_r0_buf.copy_(sts_t[0].r_basal)
                else:
                    cas_last_e: List[torch.Tensor] = []
                    sts_last_e = []
                    for t_i in range(chunk_len):
                        out_t, _, sts_last_e, _, cas_last_e = self.net.forward_step(
                            x_buf[:, t_i, :], update_astrocytes=self.update_astrocytes
                        )
                        out_buf[:, t_i, :].copy_(out_t)
                    for i_l, c_t in enumerate(cas_last_e):
                        last_ca_bufs[i_l].copy_(c_t)
                    for i_l, st_t in enumerate(sts_last_e):
                        last_d_prime_bufs[i_l].copy_(st_t.d_prime)
                    if last_r0_buf is not None:
                        last_r0_buf.copy_(sts_last_e[0].r_basal)

        # Warmup and capture on ONE shared side stream so cuBLAS never allocates duplicate stream workspaces
        side_stream = self._capture_stream if self._capture_stream is not None else torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side_stream):
            for _ in range(self.warmup_steps):
                _body()
        torch.cuda.current_stream(device).wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool, stream=side_stream):
            _body()

        torch.cuda.synchronize(device)
        # Restore exact pre-capture weights/traces/states strictly in-place (zero drift!)
        self._restore_mutable_state_inplace(snap)

        return _CapturedGraphEntry(
            graph=graph,
            x_buf=x_buf,
            target_buf=target_buf,
            mask_buf=mask_buf,
            out_buf=out_buf,
            last_ca_bufs=last_ca_bufs,
            last_d_prime_bufs=last_d_prime_bufs,
            last_r0_buf=last_r0_buf,
            state_ptrs=self.snapshot_buffer_ptrs(),
        )

    def _get_or_capture(
        self,
        mode: str,
        batch_size: int,
        chunk_len: int,
        has_mask: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> _CapturedGraphEntry:
        self._ensure_static_state_allocated(batch_size=batch_size, device=device, dtype=dtype)
        key = (
            mode,
            int(batch_size),
            int(chunk_len),
            bool(has_mask),
            bool(self.net.training),
            self.rewirer is not None,
            str(self.net.ablation),
        )
        entry = self._cache.get(key)
        # Stale-pointer guard: if external batch-size switching reallocated astrocyte buffers, recapture cleanly!
        if entry is None or entry.state_ptrs != self.snapshot_buffer_ptrs():
            entry = self._capture_graph(
                mode=mode,
                batch_size=batch_size,
                chunk_len=chunk_len,
                has_mask=has_mask,
                device=device,
                dtype=dtype,
            )
            self._cache[key] = entry
        return entry

    @property
    def last_ca_states(self) -> Optional[List[torch.Tensor]]:
        """Return the most recent per-layer astrocyte `ca` buffers without host sync."""
        return self._last_ca_states

    @torch.no_grad()
    def reset_state(self, batch_size: int = 1, reset_traces: bool = True) -> None:
        """Reset `TDANNet` live astrocyte states (and optionally Early-LTP traces) in-place when shapes match."""
        dev = self._net_device()
        dtp = self._net_dtype()
        self.net.reset_state(batch_size=batch_size, reset_traces=reset_traces, device=dev, dtype=dtp)

    @torch.no_grad()
    def step_train(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_output: bool = True,
    ) -> Optional[torch.Tensor]:
        """Execute one online 3-factor `learn_step_masked` (+ `MEGF10.observe`) via CUDA Graph or eager fallback."""
        dev = self._net_device()
        dtp = self._net_dtype()
        x_d = x.to(device=dev, dtype=dtp)
        t_d = target.to(device=dev, dtype=dtp)
        m_d = None if valid_mask is None else valid_mask.to(device=dev, dtype=torch.bool)

        if not self.cuda_graph_enabled:
            out, cas = self.net.learn_step_masked(
                x_d,
                t_d,
                valid_mask=m_d,
                use_ca_gating=self.use_ca_gating,
                update_astrocytes=self.update_astrocytes,
                rewirer=self.rewirer,
            )
            self._last_ca_states = cas
            return out if return_output else None

        bsz = int(x_d.shape[0])
        entry = self._get_or_capture("train", bsz, 1, m_d is not None, dev, dtp)
        entry.x_buf.copy_(x_d)
        assert entry.target_buf is not None
        entry.target_buf.copy_(t_d)
        if m_d is not None and entry.mask_buf is not None:
            entry.mask_buf.copy_(m_d)
        entry.graph.replay()
        self._last_ca_states = entry.last_ca_bufs
        return entry.out_buf.clone() if return_output else None

    @torch.no_grad()
    def step_eval(self, x: torch.Tensor) -> torch.Tensor:
        """Execute one frozen `eval()` `forward_step` via CUDA Graph or eager fallback."""
        dev = self._net_device()
        dtp = self._net_dtype()
        x_d = x.to(device=dev, dtype=dtp)

        if not self.cuda_graph_enabled:
            out, _, sts, _, cas = self.net.forward_step(x_d, update_astrocytes=self.update_astrocytes)
            self._last_ca_states = cas
            self._last_d_prime = [st.d_prime for st in sts]
            self._last_r0 = sts[0].r_basal
            return out

        bsz = int(x_d.shape[0])
        entry = self._get_or_capture("eval", bsz, 1, False, dev, dtp)
        entry.x_buf.copy_(x_d)
        entry.graph.replay()
        self._last_ca_states = entry.last_ca_bufs
        self._last_d_prime = entry.last_d_prime_bufs
        self._last_r0 = entry.last_r0_buf
        return entry.out_buf.clone()

    @torch.no_grad()
    def run_train_chunk(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        valid_mask_seq: Optional[torch.Tensor] = None,
        return_output: bool = True,
    ) -> Optional[torch.Tensor]:
        """Execute a fixed-length chunk `[B, T_chunk, D]` in ONE CUDA Graph replay (or eager fallback)."""
        dev = self._net_device()
        dtp = self._net_dtype()
        x_d = x_seq.to(device=dev, dtype=dtp)
        t_d = target_seq.to(device=dev, dtype=dtp)
        m_d = None if valid_mask_seq is None else valid_mask_seq.to(device=dev, dtype=torch.bool)
        bsz, t_len = int(x_d.shape[0]), int(x_d.shape[1])

        if t_len == 1:
            m0 = None if m_d is None else m_d[:, 0]
            o0 = self.step_train(x_d[:, 0, :], t_d[:, 0, :], valid_mask=m0, return_output=return_output)
            return None if o0 is None else o0.unsqueeze(1)

        if not self.cuda_graph_enabled:
            outs = x_d.new_empty(bsz, t_len, self.net.dims[-1]) if return_output else None
            cas_last: List[torch.Tensor] = []
            for t_i in range(t_len):
                m_i = None if m_d is None else m_d[:, t_i]
                out_t, cas_last = self.net.learn_step_masked(
                    x_d[:, t_i, :],
                    t_d[:, t_i, :],
                    valid_mask=m_i,
                    use_ca_gating=self.use_ca_gating,
                    update_astrocytes=self.update_astrocytes,
                    rewirer=self.rewirer,
                )
                if outs is not None:
                    outs[:, t_i, :].copy_(out_t)
            self._last_ca_states = cas_last
            return outs

        entry = self._get_or_capture("train", bsz, t_len, m_d is not None, dev, dtp)
        entry.x_buf.copy_(x_d)
        assert entry.target_buf is not None
        entry.target_buf.copy_(t_d)
        if m_d is not None and entry.mask_buf is not None:
            entry.mask_buf.copy_(m_d)
        entry.graph.replay()
        self._last_ca_states = entry.last_ca_bufs
        return entry.out_buf.clone() if return_output else None

    @torch.no_grad()
    def run_eval_chunk(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Execute a fixed-length frozen `eval()` chunk `[B, T_chunk, D]` in ONE CUDA Graph replay."""
        dev = self._net_device()
        dtp = self._net_dtype()
        x_d = x_seq.to(device=dev, dtype=dtp)
        bsz, t_len = int(x_d.shape[0]), int(x_d.shape[1])

        if t_len == 1:
            return self.step_eval(x_d[:, 0, :]).unsqueeze(1)

        if not self.cuda_graph_enabled:
            outs = x_d.new_empty(bsz, t_len, self.net.dims[-1])
            cas_last: List[torch.Tensor] = []
            sts_last = []
            for t_i in range(t_len):
                out_t, _, sts_last, _, cas_last = self.net.forward_step(
                    x_d[:, t_i, :], update_astrocytes=self.update_astrocytes
                )
                outs[:, t_i, :].copy_(out_t)
            self._last_ca_states = cas_last
            self._last_d_prime = [st.d_prime for st in sts_last]
            self._last_r0 = sts_last[0].r_basal
            return outs

        entry = self._get_or_capture("eval", bsz, t_len, False, dev, dtp)
        entry.x_buf.copy_(x_d)
        entry.graph.replay()
        self._last_ca_states = entry.last_ca_bufs
        self._last_d_prime = entry.last_d_prime_bufs
        self._last_r0 = entry.last_r0_buf
        return entry.out_buf.clone()

    @torch.no_grad()
    def rewire_outside_graph(
        self,
        ca_states: Optional[List[torch.Tensor]] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[int, int]:
        """Execute `MEGF10.rewire_step()` explicitly OUTSIDE CUDA Graph on the default stream (in-place `branch_idx`)."""
        if self.rewirer is None:
            return {}
        dev = self._net_device()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        src_ca = self._last_ca_states if ca_states is None else ca_states
        if src_ca is not None and valid_mask is not None:
            vm = valid_mask.to(device=dev, dtype=torch.bool)
            ca_arg: Optional[List[torch.Tensor]] = [c[vm] for c in src_ca] if bool(vm.any()) else None
        else:
            ca_arg = src_ca
        counts = self.rewirer.rewire_step(self.net, ca_states=ca_arg)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return counts

    @torch.no_grad()
    def run_train_sequence(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        valid_mask_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 32,
        rewire_stride: int = 0,
        step_offset: int = 0,
        return_outputs: bool = False,
    ) -> Tuple[Optional[torch.Tensor], int]:
        """Run an arbitrary-length sequence `[B, T, D]` with chunked CUDA Graph replay + exact outside-graph MEGF10.

        Handles arbitrary `T` (including tails `< chunk_size`) cleanly via `chunk_len=1` fallback without
        exploding the graph cache, and splits chunks right at `rewire_stride` boundaries so `MEGF10.rewire_step()`
        triggers at the exact same global step index as eager execution.
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        dev = self._net_device()
        dtp = self._net_dtype()
        bsz, t_total, _ = x_seq.shape
        out_all = x_seq.new_empty(bsz, t_total, self.net.dims[-1], device=dev, dtype=dtp) if return_outputs else None

        pos = 0
        global_step = int(step_offset)
        while pos < t_total:
            rem = t_total - pos
            # Determine steps until next outside-graph MEGF10 rewire event (if enabled)
            if self.rewirer is not None and rewire_stride > 0:
                to_rewire = rewire_stride - (global_step % rewire_stride)
            else:
                to_rewire = rem

            seg = min(rem, to_rewire)
            # Execute full `chunk_size` blocks with multi-step graph, then short remainder with `chunk_len=1` graph
            while seg >= chunk_size and chunk_size > 1:
                m_sl = None if valid_mask_seq is None else valid_mask_seq[:, pos : pos + chunk_size]
                out_c = self.run_train_chunk(
                    x_seq[:, pos : pos + chunk_size, :],
                    target_seq[:, pos : pos + chunk_size, :],
                    valid_mask_seq=m_sl,
                    return_output=return_outputs,
                )
                if out_all is not None and out_c is not None:
                    out_all[:, pos : pos + chunk_size, :].copy_(out_c)
                pos += chunk_size
                global_step += chunk_size
                seg -= chunk_size

            while seg > 0:
                m_t = None if valid_mask_seq is None else valid_mask_seq[:, pos]
                out_t = self.step_train(
                    x_seq[:, pos, :], target_seq[:, pos, :], valid_mask=m_t, return_output=return_outputs
                )
                if out_all is not None and out_t is not None:
                    out_all[:, pos, :].copy_(out_t)
                pos += 1
                global_step += 1
                seg -= 1

            if self.rewirer is not None and rewire_stride > 0 and (global_step % rewire_stride == 0):
                m_last = None if valid_mask_seq is None else valid_mask_seq[:, pos - 1]
                self.rewire_outside_graph(valid_mask=m_last)

        return out_all, global_step

    @torch.no_grad()
    def run_eval_sequence(
        self,
        x_seq: torch.Tensor,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Run an arbitrary-length frozen `eval()` sequence `[B, T, D]` with chunked CUDA Graph replay."""
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        dev = self._net_device()
        dtp = self._net_dtype()
        bsz, t_total, _ = x_seq.shape
        out_all = x_seq.new_empty(bsz, t_total, self.net.dims[-1], device=dev, dtype=dtp)

        pos = 0
        while pos + chunk_size <= t_total and chunk_size > 1:
            out_c = self.run_eval_chunk(x_seq[:, pos : pos + chunk_size, :])
            out_all[:, pos : pos + chunk_size, :].copy_(out_c)
            pos += chunk_size
        while pos < t_total:
            out_t = self.step_eval(x_seq[:, pos, :])
            out_all[:, pos, :].copy_(out_t)
            pos += 1
        return out_all
