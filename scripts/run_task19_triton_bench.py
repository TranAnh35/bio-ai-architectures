"""Task 19 — Fused Triton Kernel Parity, Speedup & 100k-250k Scale Benchmark (`TDANCore`).

Benchmarks `TDANCore` (`src/tdan/core.py` + `src/tdan/triton_kernels.py`) across 4 regimes:
  1. `Sleep-EDF-10k` (`B=14, dims=[40, 80, 5], F=(24, 60)`, `9,985` params)
  2. `PTB-XL-10k`    (`B=32, dims=[60, 80, 5], F=(24, 60)`, `9,985` params)
  3. `SHD-106k`      (`B=32, dims=[700, 256, 128, 20], F=(64, 64, 64)`, `~106k` params)
  4. `EEG-200k`      (`B=32, dims=[128, 384, 256, 2], F=(64, 96, 64)`, `~203k` params)

Compares 5 execution backends + parameter-matched `DenseMLP` (Backprop + AdamW):
  - `PyTorch_Eager`      (`use_triton=False, graph=False`)
  - `PyTorch_Graph_C1`   (`use_triton=False, graph=True, chunk=1`)
  - `PyTorch_Graph_C10`  (`use_triton=False, graph=True, chunk=10`)
  - `Triton_Eager`       (`use_triton=True,  graph=False`, when Triton available)
  - `Triton_Graph_C1`    (`use_triton=True,  graph=True, chunk=1`, when Triton available)
  - `Triton_Graph_C10`   (`use_triton=True,  graph=True, chunk=10`, when Triton available)
  - `DenseMLP_Backprop`  (parameter-matched 2-3 layer MLP + AdamW baseline)

Outputs standardized `manifest.json` and concise `summary.md` (`< 80` lines) compatible with
`.agents/skills/colab-t4-experiment/SKILL.md` and `notebooks/tdan_colab_runner.ipynb`.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.core import TDANCore, TDANCoreGraphRunner  # noqa: E402
from src.tdan.triton_kernels import TRITON_AVAILABLE  # noqa: E402


REGIMES: List[Dict[str, Any]] = [
    {
        "name": "Sleep-EDF-10k",
        "batch_size": 14,
        "dims": [40, 80, 5],
        "fan_in": (24, 60),
        "steps": 200,
    },
    {
        "name": "PTB-XL-10k",
        "batch_size": 32,
        "dims": [60, 80, 5],
        "fan_in": (24, 60),
        "steps": 200,
    },
    {
        "name": "SHD-106k",
        "batch_size": 32,
        "dims": [700, 256, 128, 20],
        "fan_in": (64, 64, 64),
        "steps": 100,
    },
    {
        "name": "EEG-203k",
        "batch_size": 32,
        "dims": [128, 384, 256, 2],
        "fan_in": (64, 96, 64),
        "steps": 100,
    },
]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _reset_vram(dev: torch.device) -> Tuple[int, int]:
    if dev.type != "cuda":
        return 0, 0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    base_alloc = int(torch.cuda.memory_allocated(dev))
    base_res = int(torch.cuda.memory_reserved(dev))
    torch.cuda.reset_peak_memory_stats(dev)
    return base_alloc, base_res


def _measure_vram_delta_mb(dev: torch.device, base_alloc: int, base_res: int) -> Tuple[float, float]:
    if dev.type != "cuda":
        return 0.0, 0.0
    torch.cuda.synchronize(dev)
    d_alloc = max(0, int(torch.cuda.max_memory_allocated(dev)) - base_alloc) / (1024.0 * 1024.0)
    d_res = max(0, int(torch.cuda.max_memory_reserved(dev)) - base_res) / (1024.0 * 1024.0)
    return d_alloc, d_res


def _parity_check_regime(cfg: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
    bsz = int(cfg["batch_size"])
    dims = cfg["dims"]
    fan_in = cfg["fan_in"]
    n_cls = int(dims[-1])

    net_ref = TDANCore(
        dims=dims,
        lr=0.02,
        num_branches=4,
        num_astrocytes=6,
        seed=7,
        branch_fan_in=fan_in,
        use_triton=False,
    ).to(dev)
    net_tri = copy.deepcopy(net_ref).to(dev)
    net_tri.use_triton = True
    for lyr in net_tri.layers:
        lyr.use_triton = True

    with torch.no_grad():
        for la, lb in zip(net_ref.layers, net_tri.layers):
            la.g_mod.fill_(0.35)
            lb.g_mod.fill_(0.35)
            la.b_mod.fill_(-0.20)
            lb.b_mod.fill_(-0.20)

    net_ref.train()
    net_tri.train()
    net_ref.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    net_tri.reset_state(batch_size=bsz, reset_traces=True, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(42)
    t_steps = 10
    xs = torch.randn((bsz, t_steps, int(dims[0])), generator=gen).to(dev)
    ys = torch.nn.functional.one_hot(torch.randint(0, n_cls, (bsz, t_steps), generator=gen), num_classes=n_cls).float().to(dev)
    masks = torch.ones((bsz, t_steps), dtype=torch.bool, device=dev)
    masks[:, 4] = False
    masks[bsz // 2 :, 7] = False

    runner_tri = TDANCoreGraphRunner(net_tri, use_cuda_graph=(dev.type == "cuda"), warmup_steps=2)
    outs_ref = []
    for t in range(t_steps):
        outs_ref.append(net_ref.learn_step_masked(xs[:, t, :], ys[:, t, :], valid_mask=masks[:, t]))
    out_ref_all = torch.stack(outs_ref, dim=1)
    out_tri_all = runner_tri.step_train_chunk(xs, ys, valid_mask_chunk=masks)

    max_out_err = float((out_ref_all - out_tri_all).abs().max())
    max_param_err = 0.0
    for pa, pb in zip(net_ref.parameters(), net_tri.parameters()):
        max_param_err = max(max_param_err, float((pa.detach() - pb.detach()).abs().max()))
    for i in range(len(net_ref.layers)):
        max_param_err = max(max_param_err, float((net_ref._get_feedback(i) - net_tri._get_feedback(i)).abs().max()))
        max_param_err = max(max_param_err, float((net_ref.traces[i].e_w - net_tri.traces[i].e_w).abs().max()))
        max_param_err = max(
            max_param_err,
            float((net_ref.layers[i].astrocyte.ca - net_tri.layers[i].astrocyte.ca).abs().max()),
        )

    max_err = max(max_out_err, max_param_err)
    return {
        "triton_active": bool(runner_tri.backend_info()["triton_active"]),
        "max_out_err": max_out_err,
        "max_state_err": max_param_err,
        "max_err": max_err,
        "parity_pass_1e5": bool(max_err <= 1e-5),
    }


def _bench_tdan_backend(
    cfg: Dict[str, Any],
    dev: torch.device,
    *,
    use_triton: bool,
    use_graph: bool,
    chunk_len: int,
) -> Dict[str, Any]:
    bsz = int(cfg["batch_size"])
    dims = cfg["dims"]
    fan_in = cfg["fan_in"]
    steps = int(cfg["steps"])
    n_cls = int(dims[-1])

    base_alloc, base_res = _reset_vram(dev)
    net = TDANCore(
        dims=dims,
        lr=0.02,
        num_branches=4,
        num_astrocytes=6,
        seed=0,
        branch_fan_in=fan_in,
        use_triton=use_triton,
    ).to(dev)
    net.train()
    net.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    runner = TDANCoreGraphRunner(net, use_cuda_graph=(use_graph and dev.type == "cuda"), warmup_steps=2)

    gen = torch.Generator(device="cpu").manual_seed(17)
    x_seq = torch.randn((bsz, steps, int(dims[0])), generator=gen).to(dev)
    y_seq = torch.nn.functional.one_hot(torch.randint(0, n_cls, (bsz, steps), generator=gen), num_classes=n_cls).float().to(dev)
    m_seq = torch.ones((bsz, steps), dtype=torch.bool, device=dev)

    # Warmup (includes Triton JIT + CUDA Graph capture)
    if chunk_len == 1:
        for t in range(min(10, steps)):
            runner.step_train(x_seq[:, t, :], y_seq[:, t, :], valid_mask=m_seq[:, t])
    else:
        runner.step_train_chunk(x_seq[:, :chunk_len, :], y_seq[:, :chunk_len, :], valid_mask_chunk=m_seq[:, :chunk_len])

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    # Timed run (peak VRAM measured over the steady-state run)
    net.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    t0 = time.perf_counter()
    if chunk_len == 1:
        for t in range(steps):
            runner.step_train(x_seq[:, t, :], y_seq[:, t, :], valid_mask=m_seq[:, t])
    else:
        n_full = steps // chunk_len
        for ci in range(n_full):
            s0 = ci * chunk_len
            s1 = s0 + chunk_len
            runner.step_train_chunk(x_seq[:, s0:s1, :], y_seq[:, s0:s1, :], valid_mask_chunk=m_seq[:, s0:s1])
        rem = steps - n_full * chunk_len
        for t in range(steps - rem, steps):
            runner.step_train(x_seq[:, t, :], y_seq[:, t, :], valid_mask=m_seq[:, t])
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    d_alloc, d_res = _measure_vram_delta_mb(dev, base_alloc, base_res)

    return {
        "params": net.count_learnable_params(),
        "ms_per_step": dt_ms / float(steps),
        "d_alloc_mb": d_alloc,
        "d_res_mb": d_res,
        "capture_count": runner.capture_count,
        "triton_active": bool(runner.backend_info()["triton_active"]),
    }


def _match_mlp_hidden(d_in: int, d_out: int, target_params: int) -> int:
    # 2-layer MLP: d_in*h + h + h*d_out + d_out = h*(d_in + d_out + 1) + d_out
    h = max(8, int(round((target_params - d_out) / max(1, d_in + d_out + 1))))
    return h


def _bench_dense_mlp_baseline(
    cfg: Dict[str, Any], target_params: int, dev: torch.device, use_graph: bool = False
) -> Dict[str, Any]:
    bsz = int(cfg["batch_size"])
    d_in = int(cfg["dims"][0])
    d_out = int(cfg["dims"][-1])
    steps = int(cfg["steps"])
    h_dim = _match_mlp_hidden(d_in, d_out, target_params)

    base_alloc, base_res = _reset_vram(dev)
    mlp = nn.Sequential(nn.Linear(d_in, h_dim), nn.GELU(), nn.Linear(h_dim, d_out)).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, capturable=(use_graph and dev.type == "cuda"))
    loss_fn = nn.CrossEntropyLoss()

    gen = torch.Generator(device="cpu").manual_seed(17)
    x_seq = torch.randn((bsz, steps, d_in), generator=gen).to(dev)
    y_idx = torch.randint(0, d_out, (bsz, steps), generator=gen).to(dev)

    if use_graph and dev.type == "cuda":
        x_buf = x_seq[:, 0, :].clone()
        y_buf = y_idx[:, 0].clone()
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                loss = loss_fn(mlp(x_buf), y_buf)
                loss.backward()
                opt.step()
        torch.cuda.current_stream(dev).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            opt.zero_grad(set_to_none=False)
            loss = loss_fn(mlp(x_buf), y_buf)
            loss.backward()
            opt.step()
        torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for t in range(steps):
            x_buf.copy_(x_seq[:, t, :])
            y_buf.copy_(y_idx[:, t])
            graph.replay()
        torch.cuda.synchronize(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0
    else:
        for t in range(min(10, steps)):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(mlp(x_seq[:, t, :]), y_idx[:, t])
            loss.backward()
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for t in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(mlp(x_seq[:, t, :]), y_idx[:, t])
            loss.backward()
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0

    d_alloc, d_res = _measure_vram_delta_mb(dev, base_alloc, base_res)
    return {
        "params": int(sum(p.numel() for p in mlp.parameters())),
        "hidden_dim": h_dim,
        "ms_per_step": dt_ms / float(steps),
        "d_alloc_mb": d_alloc,
        "d_res_mb": d_res,
    }


def _render_summary_md(manifest: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Task 19 — Fused Triton Kernel Benchmark Summary (`TDANCore`)",
        "",
        f"- **GPU:** `{manifest['gpu_name']}` | **Torch:** `{manifest['torch_version']}` | **Triton:** `{manifest['triton_available']}` | **SHA:** `{manifest['commit_sha']}`",
        f"- **Timestamp (UTC):** `{manifest['timestamp_utc']}`",
        "",
        "## Numerical Parity (`atol <= 1e-5`, Triton/Graph vs PyTorch Eager)",
        "",
        "| Regime | Params | Triton Active | Max Out Err | Max State Err | Pass (`<=1e-5`) |",
        "| :--- | ---: | :---: | ---: | ---: | :---: |",
    ]
    for r in manifest["regimes"]:
        p = r["parity"]
        lines.append(
            f"| {r['name']} | {r['params']:,} | {p['triton_active']} | {p['max_out_err']:.2e} | {p['max_state_err']:.2e} | {'PASS' if p['parity_pass_1e5'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## Speed (`ms/step`) & Peak VRAM Delta (`dAlloc MB`)",
        "",
        "| Regime | Params | PyTorch Eager | PyTorch Graph C1 | PyTorch Graph C10 | Triton Eager | Triton Graph C1 | Triton Graph C10 | DenseMLP Eager | DenseMLP Graph C1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in manifest["regimes"]:
        b = r["backends"]

        def _fmt(k: str) -> str:
            if k not in b:
                return "N/A"
            return f"{b[k]['ms_per_step']:.3f}ms ({b[k]['d_alloc_mb']:.1f}MB)"

        lines.append(
            f"| {r['name']} | {r['params']:,} | {_fmt('PyTorch_Eager')} | {_fmt('PyTorch_Graph_C1')} | {_fmt('PyTorch_Graph_C10')} | {_fmt('Triton_Eager')} | {_fmt('Triton_Graph_C1')} | {_fmt('Triton_Graph_C10')} | {_fmt('DenseMLP_AdamW')} | {_fmt('DenseMLP_Graph_C1')} |"
        )

    g = manifest["gate19_check"]
    lines += [
        "",
        "## Gate 19 Readiness",
        f"- `triton_verified`: **{g['triton_verified']}** (`all_parity_pass_1e5`: **{g['all_parity_pass_1e5']}**)",
        f"- `sleep_edf_c1_ms`: **{g['sleep_edf_c1_ms']:.3f} ms/step** | `sleep_edf_best_ms`: **{g['sleep_edf_best_ms']:.3f} ms/step** (target `<= 0.300 ms/step` -> **{g['sleep_edf_pass']}**)",
        f"- `ptbxl_c1_ms`: **{g['ptbxl_c1_ms']:.3f} ms/step** | `ptbxl_best_ms`: **{g['ptbxl_best_ms']:.3f} ms/step** (target `<= 0.300 ms/step` -> **{g['ptbxl_pass']}**)",
        f"- `scale_200k_d_alloc_mb`: **{g['scale_200k_d_alloc_mb']:.2f} MB** (speedup vs PyTorch Eager: **{g['scale_200k_speedup_vs_eager']:.2f}x**)",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 19 Fused Triton Kernel Benchmark for TDANCore.")
    parser.add_argument("--out", type=str, default="outputs/task19_triton_bench.json", help="Output manifest.json path.")
    parser.add_argument("--out_dir", type=str, default="", help="Optional run directory (writes manifest.json & summary.md).")
    args = parser.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"[Task 19] Device={dev} ({gpu_name}) | torch={torch.__version__} | triton={TRITON_AVAILABLE}")
    if dev.type == "cuda":
        # Warm up cuBLAS handle before timing so the first regime's VRAM delta is not skewed by workspace init
        _w = torch.randn((8, 8), device=dev)
        _ = _w @ _w
        del _w
        torch.cuda.synchronize(dev)

    regimes_out: List[Dict[str, Any]] = []
    for cfg in REGIMES:
        print(f"\n--- Regime: {cfg['name']} (B={cfg['batch_size']}, dims={cfg['dims']}, F={cfg['fan_in']}) ---")
        parity = _parity_check_regime(cfg, dev)
        print(
            f"  Parity: max_out={parity['max_out_err']:.2e}, max_state={parity['max_state_err']:.2e} "
            f"(triton={parity['triton_active']}, pass={parity['parity_pass_1e5']})"
        )

        backends: Dict[str, Any] = {}
        plan = [
            ("PyTorch_Eager", False, False, 1),
            ("PyTorch_Graph_C1", False, True, 1),
            ("PyTorch_Graph_C10", False, True, 10),
        ]
        if TRITON_AVAILABLE and dev.type == "cuda":
            plan.extend(
                [
                    ("Triton_Eager", True, False, 1),
                    ("Triton_Graph_C1", True, True, 1),
                    ("Triton_Graph_C10", True, True, 10),
                ]
            )

        params = 0
        for label, use_tri, use_g, ch in plan:
            res = _bench_tdan_backend(cfg, dev, use_triton=use_tri, use_graph=use_g, chunk_len=ch)
            backends[label] = res
            params = int(res["params"])
            print(
                f"  {label:18s}: {res['ms_per_step']:.3f} ms/step | "
                f"dAlloc={res['d_alloc_mb']:.2f} MB | dRes={res['d_res_mb']:.2f} MB | cap={res['capture_count']}"
            )

        mlp_res = _bench_dense_mlp_baseline(cfg, params, dev, use_graph=False)
        backends["DenseMLP_AdamW"] = mlp_res
        print(
            f"  {'DenseMLP_AdamW':18s}: {mlp_res['ms_per_step']:.3f} ms/step | "
            f"dAlloc={mlp_res['d_alloc_mb']:.2f} MB | params={mlp_res['params']:,}"
        )
        if dev.type == "cuda":
            mlp_g = _bench_dense_mlp_baseline(cfg, params, dev, use_graph=True)
            backends["DenseMLP_Graph_C1"] = mlp_g
            print(
                f"  {'DenseMLP_Graph_C1':18s}: {mlp_g['ms_per_step']:.3f} ms/step | "
                f"dAlloc={mlp_g['d_alloc_mb']:.2f} MB | params={mlp_g['params']:,}"
            )

        regimes_out.append(
            {
                "name": cfg["name"],
                "batch_size": cfg["batch_size"],
                "dims": cfg["dims"],
                "fan_in": list(cfg["fan_in"]),
                "params": params,
                "parity": parity,
                "backends": backends,
            }
        )

    def _best_tdan_ms(r_dict: Dict[str, Any]) -> Tuple[float, float]:
        b = r_dict["backends"]
        cand = [v for k, v in b.items() if not k.startswith("DenseMLP")]
        best = min(cand, key=lambda d: d["ms_per_step"])
        return float(best["ms_per_step"]), float(best["d_alloc_mb"])

    def _best_c1_ms(r_dict: Dict[str, Any]) -> float:
        b = r_dict["backends"]
        c1_keys = [k for k in ("Triton_Graph_C1", "PyTorch_Graph_C1") if k in b]
        return float(min(b[k]["ms_per_step"] for k in c1_keys))

    r_sleep = regimes_out[0]
    r_ptb = regimes_out[1]
    r_200k = regimes_out[-1]
    sleep_ms, _ = _best_tdan_ms(r_sleep)
    ptb_ms, _ = _best_tdan_ms(r_ptb)
    sleep_c1_ms = _best_c1_ms(r_sleep)
    ptb_c1_ms = _best_c1_ms(r_ptb)
    s200_ms, s200_mb = _best_tdan_ms(r_200k)
    eager_200_ms = float(r_200k["backends"]["PyTorch_Eager"]["ms_per_step"])

    manifest: Dict[str, Any] = {
        "task": "Task 19 — Fused Triton Kernel Benchmark (TDANCore)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commit_sha": _git_short_sha(),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "triton_available": bool(TRITON_AVAILABLE),
        "regimes": regimes_out,
        "gate19_check": {
            "triton_verified": bool(
                TRITON_AVAILABLE
                and all(r["parity"]["triton_active"] and r["parity"]["parity_pass_1e5"] for r in regimes_out)
            ),
            "all_parity_pass_1e5": all(r["parity"]["parity_pass_1e5"] for r in regimes_out),
            "sleep_edf_c1_ms": sleep_c1_ms,
            "sleep_edf_best_ms": sleep_ms,
            "sleep_edf_pass": bool(sleep_ms <= 0.30),
            "ptbxl_c1_ms": ptb_c1_ms,
            "ptbxl_best_ms": ptb_ms,
            "ptbxl_pass": bool(ptb_ms <= 0.30),
            "scale_200k_best_ms": s200_ms,
            "scale_200k_d_alloc_mb": s200_mb,
            "scale_200k_speedup_vs_eager": eager_200_ms / max(s200_ms, 1e-9),
        },
    }

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"
        summary_path = out_dir / "summary.md"
    else:
        manifest_path = Path(args.out)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path = manifest_path.with_suffix(".md")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary_md = _render_summary_md(manifest)
    summary_path.write_text(summary_md, encoding="utf-8")
    print(f"\nSaved manifest -> {manifest_path}")
    print(f"Saved summary  -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
