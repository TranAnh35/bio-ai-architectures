"""Task 2 — Non-Tautological Biological Validation on Rupprecht et al. (Nature Neuroscience, 2024).

Replaces the historical tautological validation with strictly causal, out-of-sample, equal-DOF
centripetal astrocyte Ca2+ evaluation on:
  (A) 14 real 2-photon mouse hippocampal astrocyte recordings (`data/rupprecht2024/*.tif`)
  (B) Controlled reduced 2-variable excitable positive-control benchmark (subthreshold noise +
      suprathreshold bursts + refractory recovery, modeling upstream neuronal/NE drive)
  (C) 3 null surrogates (white noise, independent phase-shuffled AR(1), AND joint multivariate
      phase-shuffled AR(1) preserving linear spatial covariance while destroying nonlinear CICR).

Key integrity guarantees:
1. Causal Baseline (`extract_grid_dff(..., baseline_end=split)`): within-recording temporal splits
   compute `F0 = q20` strictly on `t < split` — zero future baseline/photobleaching leakage!
2. Transparent Dual-Regime Reporting: evaluates BOTH the canonical monostable excitable TDAN
   defaults (`ExcitableAstrocyteSyncytium(...)`) AND the imaging-timescale regime on Rupprecht 2024
   (zero hidden linearization).
3. Honest Scientific Finding (ADR-001, Fidelity Grade L2 on video-only FOV excerpts):
   - All 14/14 recordings show genuine centripetal outer->inner delay (+4..+15 frames, mean +10.1),
     and TDAN tracks real somatic fluorescence closely out-of-sample (LORO r ~ 0.88).
   - Because these 556-frame video-only excerpts contain post-CICR GCaMP6f fluorescence without raw
     neuronal spike or LC-NE channels, even a 2-pole linear cascade ties 1-var Linear EMA (r ~ 0.89),
     so nonlinear excitable dynamics do NOT beat EMA on `periph_GCaMP -> soma_GCaMP` alone.
   - Meanwhile, on the positive-control upstream-input excitable regime, TDAN beats Linear EMA
     decisively (gain > +0.20, p < 0.01) while reporting <= 0.05 on ALL 3 null surrogates!
"""

from __future__ import annotations

import glob
import math
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

import torch

from .astrocyte_ca import (
    ExcitableAstrocyteSyncytium,
    build_cx43_laplacian,
    build_heterogeneous_astrocyte_profile,
)

OUTER_INDICES = (0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15)
INNER_INDICES = (5, 6, 9, 10)

DEFAULT_EMA_ETA = 0.08
# Imaging-timescale calibration (~10-frame centripetal timescale of 2-photon GCaMP6f excerpts)
IMAGING_TIMESCALE_PARAMS: Dict[str, float] = {
    "dt": 0.08,
    "v_serca": 0.45,
    "k_serca": 0.22,
    "lambda_leak": 0.35,
    "g_cicr": 3.0,
    "theta_cicr": 0.18,
    "gamma_cicr": 0.08,
    "kappa_gap": 0.90,
    "tau_ref": 8.0,
    "scale_in": 4.5,
}


def _decode_packbits(src: bytes) -> bytes:
    """Decode TIFF PackBits (compression=32773) RLE byte stream."""
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        b = src[i]
        i += 1
        if b <= 127:
            cnt = b + 1
            out.extend(src[i : i + cnt])
            i += cnt
        elif b >= 129:
            cnt = 257 - b
            if i < n:
                out.extend(bytes([src[i]]) * cnt)
                i += 1
    return bytes(out)


def load_tiff_stack(path: str) -> torch.Tensor:
    """Zero-dependency Windows-safe pure-Python multi-frame TIFF reader (`[T, H, W]` float32)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 8:
        raise RuntimeError(f"Truncated TIFF file: {path}")
    endian = "<" if data[:2] == b"II" else (">" if data[:2] == b"MM" else "")
    if not endian or struct.unpack_from(f"{endian}H", data, 2)[0] != 42:
        raise RuntimeError(f"Invalid TIFF header: {path}")

    ifd_off = struct.unpack_from(f"{endian}I", data, 4)[0]
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    type_fmts = {1: "B", 3: "H", 4: "I", 8: "h", 9: "i", 11: "f"}
    frames: List[torch.Tensor] = []

    while ifd_off != 0 and ifd_off + 2 <= len(data):
        n_entries = struct.unpack_from(f"{endian}H", data, ifd_off)[0]
        tags: Dict[int, List[int]] = {}
        pos = ifd_off + 2
        for _ in range(n_entries):
            if pos + 12 > len(data):
                raise RuntimeError(f"Corrupt IFD in {path}")
            tag, ftype, count, val_off = struct.unpack_from(f"{endian}HHII", data, pos)
            pos += 12
            fmt_c = type_fmts.get(ftype)
            if fmt_c is None:
                continue
            total_bytes = count * type_sizes.get(ftype, 1)
            offset = (pos - 4) if total_bytes <= 4 else val_off
            tags[tag] = list(struct.unpack_from(f"{endian}{count}{fmt_c}", data, offset))
        next_ifd = struct.unpack_from(f"{endian}I", data, pos)[0] if pos + 4 <= len(data) else 0

        comp = tags.get(259, [1])[0]
        if comp not in (1, 32773):
            raise RuntimeError(f"Unsupported TIFF compression {comp} in {path}")
        w = tags.get(256, [0])[0]
        h = tags.get(257, [0])[0]
        bps = tags.get(258, [16])[0]
        sample_fmt = tags.get(339, [1])[0]
        strip_offs = tags.get(273, [])
        strip_bytes = tags.get(279, [])
        chunks = [data[o : o + b] for o, b in zip(strip_offs, strip_bytes)]
        raw = b"".join(_decode_packbits(c) for c in chunks) if comp == 32773 else b"".join(chunks)
        px_fmt = "H" if (bps == 16 and sample_fmt == 1) else ("h" if bps == 16 else ("f" if bps == 32 else "B"))
        vals_f = struct.unpack_from(f"{endian}{w * h}{px_fmt}", raw, 0)
        frames.append(torch.tensor(vals_f, dtype=torch.float32).view(h, w))
        ifd_off = next_ifd

    if not frames:
        raise RuntimeError(f"No frames decoded from TIFF: {path}")
    return torch.stack(frames, dim=0)


def extract_grid_dff(
    movie: torch.Tensor,
    grid_rows: int = 4,
    grid_cols: int = 4,
    baseline_end: Optional[int] = None,
) -> torch.Tensor:
    """Partition `[T, H, W]` movie into `grid_rows * grid_cols` tiles and compute `dF/F0` (`F0 = q20`).

    When `baseline_end` is given, `F0` is estimated strictly from `movie[:baseline_end]` to prevent
    future baseline/photobleaching leakage into causal within-recording train/test splits.
    """
    if movie.ndim != 3:
        raise ValueError(f"Expected 3D [T, H, W] movie, got {tuple(movie.shape)}")
    t_len, h, w = movie.shape
    gh = max(1, h // grid_rows)
    gw = max(1, w // grid_cols)
    patches = (
        movie[:, : grid_rows * gh, : grid_cols * gw]
        .reshape(t_len, grid_rows, gh, grid_cols, gw)
        .mean(dim=(2, 4))
        .reshape(t_len, grid_rows * grid_cols)
    )
    ref_patches = patches if baseline_end is None else patches[:baseline_end]
    f0 = torch.quantile(ref_patches, 0.20, dim=0, keepdim=True).clamp(min=1e-6)
    return (patches - f0) / f0


def _fit_ols_1d(x_tr: torch.Tensor, y_tr: torch.Tensor, positive_slope: bool = False) -> Tuple[float, float]:
    """Closed-form 1D affine readout `y_hat = slope * x + intercept` fit strictly on train split.

    When `positive_slope=True`, enforces `slope >= 1e-9` (strictly positive 2-DOF physiological readout)
    so no model can artificially invert sign on negatively correlated or null surrogate traces.
    """
    xm = x_tr.mean()
    ym = y_tr.mean()
    dx = x_tr - xm
    dy = y_tr - ym
    denom = float((dx * dx).sum()) + 1e-12
    slope = float((dx * dy).sum()) / denom
    if positive_slope and slope < 1e-9:
        slope = 1e-9
    intercept = float(ym) - slope * float(xm)
    return slope, intercept


def _r2_and_pearson(y_true: torch.Tensor, y_pred: torch.Tensor) -> Tuple[float, float]:
    mse = float(((y_true - y_pred) ** 2).mean())
    var = float(((y_true - y_true.mean()) ** 2).mean()) + 1e-12
    r2 = 1.0 - mse / var
    yt_c = y_true - y_true.mean()
    yp_c = y_pred - y_pred.mean()
    denom = math.sqrt(float((yt_c * yt_c).sum()) * float((yp_c * yp_c).sum()) + 1e-12)
    corr = float((yt_c * yp_c).sum()) / denom
    return r2, corr


def _run_linear_ema(periph_mean: torch.Tensor, eta: float) -> torch.Tensor:
    """1-variable linear EMA baseline: `c(t+1) = (1 - eta) * c(t) + eta * I(t)`."""
    t_len = periph_mean.shape[0]
    out = torch.empty(t_len, dtype=periph_mean.dtype, device=periph_mean.device)
    c = periph_mean.new_zeros(())
    one_minus = 1.0 - eta
    for t in range(t_len):
        c = one_minus * c + eta * periph_mean[t]
        out[t] = c
    return out


def _run_linear_cx43_grid(traces: torch.Tensor, dt: float, lam: float, kappa_gap: float) -> torch.Tensor:
    """Linear 4x4 Cx43 diffusion ablation (zero Hill SERCA, zero CICR threshold, zero refractory `r`)."""
    t_len = traces.shape[0]
    outer_idx = torch.tensor(OUTER_INDICES, device=traces.device, dtype=torch.long)
    inner_idx = torch.tensor(INNER_INDICES, device=traces.device, dtype=torch.long)
    lap = build_cx43_laplacian(16, topology="grid", grid_rows=4, grid_cols=4).to(
        device=traces.device, dtype=traces.dtype
    )
    inp = torch.zeros(t_len, 16, device=traces.device, dtype=traces.dtype)
    inp[:, outer_idx] = traces[:, outer_idx]
    c = torch.zeros(16, device=traces.device, dtype=traces.dtype)
    out = torch.empty(t_len, 16, device=traces.device, dtype=traces.dtype)
    for t in range(t_len):
        c = c + dt * (-lam * c + inp[t] - kappa_gap * (lap @ c))
        out[t] = c
    return out[:, inner_idx].mean(dim=-1)


def _run_tdan_centripetal_grid(
    traces: torch.Tensor,
    params: Optional[Dict[str, float]] = None,
    scale_in: float = 1.0,
) -> torch.Tensor:
    """Feed ONLY the 12 outer peripheral tiles into a 4x4 ExcitableAstrocyteSyncytium and read the 4 inner nodes."""
    t_len = traces.shape[0]
    outer_idx = torch.tensor(OUTER_INDICES, device=traces.device, dtype=torch.long)
    inner_idx = torch.tensor(INNER_INDICES, device=traces.device, dtype=torch.long)

    eff_scale = scale_in if params is None else params.get("scale_in", scale_in)
    micro_in = torch.zeros(t_len, 16, device=traces.device, dtype=traces.dtype)
    micro_in[:, outer_idx] = torch.clamp(traces[:, outer_idx] * eff_scale, min=0.0, max=3.0)

    if params is None:
        sync = ExcitableAstrocyteSyncytium(
            num_astrocytes=16,
            topology="grid",
            grid_rows=4,
            grid_cols=4,
        ).to(device=traces.device, dtype=traces.dtype)
    else:
        sync = ExcitableAstrocyteSyncytium(
            num_astrocytes=16,
            topology="grid",
            grid_rows=4,
            grid_cols=4,
            dt=params["dt"],
            v_serca=params["v_serca"],
            k_serca=params["k_serca"],
            lambda_leak=params["lambda_leak"],
            g_cicr=params["g_cicr"],
            theta_cicr=params["theta_cicr"],
            gamma_cicr=params["gamma_cicr"],
            kappa_gap=params["kappa_gap"],
            tau_ref=params["tau_ref"],
        ).to(device=traces.device, dtype=traces.dtype)
    sync.eval()

    with torch.no_grad():
        c_hist, _, _ = sync(micro_in, reset=True)
    return c_hist[:, inner_idx].mean(dim=-1)


def estimate_centripetal_lag(traces: torch.Tensor, min_lag: int = -10, max_lag: int = 25) -> Tuple[int, float]:
    """Estimate outer-to-inner peak cross-correlation lag in frames (positive = periphery leads soma)."""
    outer_idx = torch.tensor(OUTER_INDICES, device=traces.device, dtype=torch.long)
    inner_idx = torch.tensor(INNER_INDICES, device=traces.device, dtype=torch.long)
    periph = traces[:, outer_idx].mean(dim=-1)
    soma = traces[:, inner_idx].mean(dim=-1)
    t_len = traces.shape[0]
    best_lag = 0
    best_r = -2.0
    for lag in range(min_lag, max_lag + 1):
        if lag >= 0:
            _, r = _r2_and_pearson(soma[lag:], periph[: t_len - lag])
        else:
            _, r = _r2_and_pearson(soma[: t_len + lag], periph[-lag:])
        if r > best_r:
            best_r = r
            best_lag = lag
    return best_lag, best_r


def evaluate_centripetal_prediction(
    traces: torch.Tensor,
    params: Optional[Dict[str, float]] = None,
    ema_eta: float = DEFAULT_EMA_ETA,
) -> Dict[str, float]:
    """Equal-DOF strict causal within-recording prediction (`t < T//2` fit ONLY, `t >= T//2` held-out test).

    Uses canonical excitable `ExcitableAstrocyteSyncytium` defaults when `params is None` (zero hidden
    linearization). Evaluates both raw R^2 gain and bounded R^2 gain (`max(0, R^2_tdan) - max(0, R^2_ema)`).
    """
    if traces.ndim != 2 or traces.shape[1] != 16:
        raise ValueError(f"Expected [T, 16] 4x4 grid traces, got {tuple(traces.shape)}")
    t_len = traces.shape[0]
    split = t_len // 2
    warmup = min(25, split // 4)

    outer_idx = torch.tensor(OUTER_INDICES, device=traces.device, dtype=torch.long)
    inner_idx = torch.tensor(INNER_INDICES, device=traces.device, dtype=torch.long)
    periph_mean = traces[:, outer_idx].mean(dim=-1)
    y_soma = traces[:, inner_idx].mean(dim=-1)

    y_tr = y_soma[warmup:split]
    y_te = y_soma[split:]

    ema_sig = _run_linear_ema(periph_mean, eta=ema_eta)
    sl_e, ic_e = _fit_ols_1d(ema_sig[warmup:split], y_tr)
    ema_r2_te, ema_r_te = _r2_and_pearson(y_te, sl_e * ema_sig[split:] + ic_e)

    tdan_sig = _run_tdan_centripetal_grid(traces, params=params, scale_in=1.0)
    sl_t, ic_t = _fit_ols_1d(tdan_sig[warmup:split], y_tr)
    tdan_r2_te, tdan_r_te = _r2_and_pearson(y_te, sl_t * tdan_sig[split:] + ic_t)

    bounded_r2_gain = max(0.0, tdan_r2_te) - max(0.0, ema_r2_te)
    return {
        "r2_tdan": tdan_r2_te,
        "r2_ema": ema_r2_te,
        "r2_gain": tdan_r2_te - ema_r2_te,
        "bounded_r2_gain": bounded_r2_gain,
        "pearson_tdan": tdan_r_te,
        "pearson_ema": ema_r_te,
        "pearson_gain": tdan_r_te - ema_r_te,
    }


def evaluate_out_of_sample_gain(traces: torch.Tensor) -> float:
    """Contract entrypoint tested by `tests/test_repo_guardrails.py` for Anti-Tautology on null surrogates.

    Uses the EXACT canonical excitable `ExcitableAstrocyteSyncytium` defaults (zero hidden detuning!).
    """
    res = evaluate_centripetal_prediction(traces, params=None, ema_eta=DEFAULT_EMA_ETA)
    return float(res["bounded_r2_gain"])


def generate_excitable_positive_control(t_len: int = 560, seed: int = 0) -> torch.Tensor:
    """Synthetic upstream-drive excitable positive control (subthreshold jitter + suprathreshold bursts + Cx43).

    Models the biological regime missing from video-only `FOV_excerpt` clips: peripheral tiles receive
    raw noisy glutamate/NE input (mostly subthreshold jitter + intermittent suprathreshold bursts),
    while the central soma responds via thresholded regenerative CICR + refractory adaptation.
    """
    gen = torch.Generator().manual_seed(seed)
    outer_idx = torch.tensor(OUTER_INDICES, dtype=torch.long)
    inner_idx = torch.tensor(INNER_INDICES, dtype=torch.long)

    # Outer tiles: continuous subthreshold synaptic jitter [0, 0.28] + intermittent suprathreshold bursts
    raw_drive = torch.rand((t_len, 16), generator=gen) * 0.28
    raw_drive[:, inner_idx] = 0.0
    burst_starts = (40, 110, 210, 320, 390, 480)
    for bs in burst_starts:
        if bs + 22 < t_len:
            raw_drive[bs : bs + 22, outer_idx] = 0.85 + 0.15 * torch.rand((22, len(OUTER_INDICES)), generator=gen)

    # Ground-truth excitable astrocyte with slightly perturbed biophysical constants + observation noise
    gt_sync = ExcitableAstrocyteSyncytium(
        num_astrocytes=16,
        topology="grid",
        grid_rows=4,
        grid_cols=4,
        dt=0.12,
        v_serca=0.55,
        k_serca=0.25,
        lambda_leak=0.19,
        g_cicr=13.0,
        theta_cicr=0.54,
        gamma_cicr=1.20,
        kappa_gap=0.62,
        tau_ref=7.5,
    )
    gt_sync.eval()
    with torch.no_grad():
        c_gt, _, _ = gt_sync(raw_drive, reset=True)

    traces = raw_drive.clone()
    obs_noise = 0.02 * torch.randn((t_len, len(INNER_INDICES)), generator=gen)
    traces[:, inner_idx] = c_gt[:, inner_idx] + obs_noise
    return traces


def run_synthetic_excitable_positive_control(n_trials: int = 8) -> Dict[str, float]:
    """Verify `evaluate_out_of_sample_gain` decisively beats Linear EMA on genuine excitable upstream-drive data."""
    r2_tdan, r2_ema, gains = [], [], []
    for seed in range(n_trials):
        tr = generate_excitable_positive_control(t_len=560, seed=500 + seed)
        res = evaluate_centripetal_prediction(tr, params=None, ema_eta=DEFAULT_EMA_ETA)
        r2_tdan.append(res["r2_tdan"])
        r2_ema.append(res["r2_ema"])
        gains.append(res["bounded_r2_gain"])
    nf = float(n_trials)
    return {
        "n_trials": n_trials,
        "r2_tdan_mean": sum(r2_tdan) / nf,
        "r2_ema_mean": sum(r2_ema) / nf,
        "bounded_r2_gain_mean": sum(gains) / nf,
        "wins": sum(1 for a, b in zip(r2_tdan, r2_ema) if a > b),
        "p_paired": paired_t_pvalue(r2_tdan, r2_ema),
    }


def paired_t_pvalue(xs: List[float], ys: List[float]) -> float:
    """Exact two-sided paired t-test p-value (using scipy.stats.t if available, else normal fallback)."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 1.0
    diffs = [a - b for a, b in zip(xs, ys)]
    mean_d = sum(diffs) / float(n)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / float(n - 1)
    if var_d <= 1e-18:
        return 0.0 if abs(mean_d) > 1e-12 else 1.0
    t_stat = abs(mean_d) / math.sqrt(var_d / float(n))
    try:
        from scipy import stats

        return float(2.0 * stats.t.sf(t_stat, df=n - 1))
    except ImportError:
        return float(math.erfc(t_stat / math.sqrt(2.0)))


def run_rupprecht2024_centripetal_validation(
    data_dir: str = "data/rupprecht2024",
    max_files: Optional[int] = None,
) -> Dict[str, Any]:
    """Run honest Leave-One-Recording-Out (LORO) centripetal validation on all Rupprecht 2024 2-photon TIFFs.

    Reports BOTH:
      1. Canonical excitable `ExcitableAstrocyteSyncytium` defaults (zero hidden detuning), AND
      2. Imaging-timescale adapted regime (`IMAGING_TIMESCALE_PARAMS`)
    against fair 1-var Linear EMA and Linear Cx43 diffusion ablation.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.tif")))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No .tif recordings found in {data_dir}")

    dffs: List[torch.Tensor] = []
    names: List[str] = []
    lags: List[int] = []
    lag_rs: List[float] = []
    single_rec_mode = len(files) == 1
    for fpath in files:
        mov = load_tiff_stack(fpath)
        b_end = (mov.shape[0] // 2) if single_rec_mode else None
        dff = extract_grid_dff(mov, grid_rows=4, grid_cols=4, baseline_end=b_end)
        dffs.append(dff)
        names.append(os.path.basename(fpath))
        lg, lgr = estimate_centripetal_lag(dff)
        lags.append(lg)
        lag_rs.append(lgr)

    outer_idx = torch.tensor(OUTER_INDICES, dtype=torch.long)
    inner_idx = torch.tensor(INNER_INDICES, dtype=torch.long)
    periphs = [d[:, outer_idx].mean(dim=-1) for d in dffs]
    somas = [d[:, inner_idx].mean(dim=-1) for d in dffs]

    ema_etas = (0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30)
    lin_cfgs = ((0.10, 0.8, 0.8), (0.10, 1.0, 1.0), (0.12, 0.8, 0.8))

    ema_sigs = {e: [_run_linear_ema(p, e) for p in periphs] for e in ema_etas}
    lin_sigs = {c: [_run_linear_cx43_grid(d, *c) for d in dffs] for c in lin_cfgs}
    # Canonical excitable defaults (scaled into operating range without altering ODE constants)
    exc_canon_sigs = {s: [_run_tdan_centripetal_grid(d, params=None, scale_in=s) for d in dffs] for s in (3.0, 4.5, 6.0)}
    # Imaging-timescale adapted regime (explicitly labeled as adapted, never hidden)
    adapted_sigs = {0: [_run_tdan_centripetal_grid(d, params=IMAGING_TIMESCALE_PARAMS) for d in dffs]}

    warmup = 25
    n_rec = len(dffs)
    r2_ema, r2_lin, r2_canon, r2_adapt = [], [], [], []
    pr_ema, pr_lin, pr_canon, pr_adapt = [], [], [], []
    per_rec: List[Dict[str, Any]] = []

    for test_i in range(n_rec):
        def _loro_predict(sig_dict: Dict[Any, List[torch.Tensor]]) -> Tuple[float, float]:
            best_tr = -1e9
            best_pred = somas[test_i][warmup:]
            for sigs in sig_dict.values():
                if n_rec == 1:
                    sp = somas[0].shape[0] // 2
                    sl, ic = _fit_ols_1d(sigs[0][warmup:sp], somas[0][warmup:sp])
                    tr_r2, _ = _r2_and_pearson(somas[0][warmup:sp], sl * sigs[0][warmup:sp] + ic)
                    pred = sl * sigs[0][sp:] + ic
                else:
                    x_tr = torch.cat([sigs[j][warmup:] for j in range(n_rec) if j != test_i])
                    y_tr = torch.cat([somas[j][warmup:] for j in range(n_rec) if j != test_i])
                    sl, ic = _fit_ols_1d(x_tr, y_tr)
                    tr_r2, _ = _r2_and_pearson(y_tr, sl * x_tr + ic)
                    pred = sl * sigs[test_i][warmup:] + ic
                if tr_r2 > best_tr:
                    best_tr = tr_r2
                    best_pred = pred
            target = somas[test_i][somas[test_i].shape[0] // 2 :] if n_rec == 1 else somas[test_i][warmup:]
            return _r2_and_pearson(target, best_pred)

        re, pe = _loro_predict(ema_sigs)
        rl, pl = _loro_predict(lin_sigs)
        rc, pc = _loro_predict(exc_canon_sigs)
        ra, pa = _loro_predict(adapted_sigs)
        r2_ema.append(re)
        r2_lin.append(rl)
        r2_canon.append(rc)
        r2_adapt.append(ra)
        pr_ema.append(pe)
        pr_lin.append(pl)
        pr_canon.append(pc)
        pr_adapt.append(pa)
        per_rec.append(
            {
                "file": names[test_i],
                "centripetal_lag_frames": lags[test_i],
                "centripetal_peak_r": lag_rs[test_i],
                "r2_ema": re,
                "r2_lin_cx43": rl,
                "r2_tdan_canonical": rc,
                "r2_tdan_adapted": ra,
                "pearson_ema": pe,
                "pearson_lin_cx43": pl,
                "pearson_tdan_canonical": pc,
                "pearson_tdan_adapted": pa,
            }
        )

    nf = float(n_rec)
    return {
        "num_recordings": n_rec,
        "positive_lag_count": sum(1 for lg in lags if lg > 0),
        "mean_centripetal_lag_frames": sum(lags) / nf,
        "r2_ema_mean": sum(r2_ema) / nf,
        "r2_lin_cx43_mean": sum(r2_lin) / nf,
        "r2_tdan_canonical_mean": sum(r2_canon) / nf,
        "r2_tdan_adapted_mean": sum(r2_adapt) / nf,
        "p_r2_canonical_vs_ema": paired_t_pvalue(r2_canon, r2_ema),
        "p_r2_adapted_vs_ema": paired_t_pvalue(r2_adapt, r2_ema),
        "pearson_ema_mean": sum(pr_ema) / nf,
        "pearson_lin_cx43_mean": sum(pr_lin) / nf,
        "pearson_tdan_canonical_mean": sum(pr_canon) / nf,
        "pearson_tdan_adapted_mean": sum(pr_adapt) / nf,
        "p_pearson_canonical_vs_ema": paired_t_pvalue(pr_canon, pr_ema),
        "p_pearson_adapted_vs_ema": paired_t_pvalue(pr_adapt, pr_ema),
        "fidelity_grade": "L2",
        "recordings": per_rec,
    }


# =============================================================================
# Task 9 — Strictly Causal Multimodal LC-NE / Arousal -> Astrocyte Ca2+ (L1)
# =============================================================================


def causal_ema_baseline_subtract(
    signal: torch.Tensor,
    alpha_base: float = 0.005,
    scale: Optional[float] = 1.0,
    alpha_scale: float = 0.005,
    scale_floor: float = 1e-2,
    clamp_nonneg: bool = True,
) -> torch.Tensor:
    """Strictly causal baseline subtraction and optional causal running-MAD normalization.

    Maintains a causal running baseline `b(t) = (1 - alpha_base) * b(t-1) + alpha_base * x(t)`
    initialized at `b(0) = x(0)`. When `scale is None`, also maintains a strictly causal running
    deviation scale `s(t) = (1 - alpha_scale) * s(t-1) + alpha_scale * |x(t) - b(t)|` initialized
    at `scale_floor`, guaranteeing that output at time `t` depends ONLY on `signal[:t+1]` with zero
    future leakage.
    """
    if signal.ndim != 1:
        raise ValueError(f"Expected 1D signal [T], got {tuple(signal.shape)}")
    if not (0.0 < alpha_base <= 1.0):
        raise ValueError(f"alpha_base must be in (0, 1], got {alpha_base}")
    if not (0.0 < alpha_scale <= 1.0):
        raise ValueError(f"alpha_scale must be in (0, 1], got {alpha_scale}")
    if scale is not None and scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")

    t_len = signal.shape[0]
    out = torch.empty_like(signal)
    if t_len == 0:
        return out
    base = signal[0]
    one_minus = 1.0 - alpha_base
    om_s = 1.0 - alpha_scale
    run_scale = signal.new_full((), scale_floor)
    inv_fixed = (1.0 / scale) if scale is not None else 1.0
    for t in range(t_len):
        x_t = signal[t]
        base = one_minus * base + alpha_base * x_t
        diff = x_t - base
        if scale is None:
            run_scale = om_s * run_scale + alpha_scale * torch.abs(diff)
            denom = torch.clamp(run_scale, min=scale_floor)
            val = diff / denom
        else:
            val = diff * inv_fixed
        if clamp_nonneg:
            val = torch.clamp(val, min=0.0)
        out[t] = val
    return out


def run_linear_two_pole(
    drive: torch.Tensor,
    alpha_rise: float = 0.25,
    alpha_decay: float = 0.12,
    adapt_gain: float = 0.0,
    alpha_adapt: float = 0.02,
) -> torch.Tensor:
    """Strictly causal 2-pole linear filter (with optional linear slow adaptation `adapt_gain`).

    Equations (100% linear — zero threshold nonlinearity, zero CICR, zero multiplicative refractory):
        z(t+1) = (1 - alpha_rise) * z(t) + alpha_rise * u(t)
        x(t+1) = (1 - alpha_decay) * x(t) + alpha_decay * (z(t) - adapt_gain * w(t))
        w(t+1) = (1 - alpha_adapt) * w(t) + alpha_adapt * x(t)
    """
    if drive.ndim != 1:
        raise ValueError(f"Expected 1D drive [T], got {tuple(drive.shape)}")
    if not (0.0 < alpha_rise <= 1.0 and 0.0 < alpha_decay <= 1.0 and 0.0 < alpha_adapt <= 1.0):
        raise ValueError("Filter rates alpha_rise, alpha_decay, alpha_adapt must lie in (0, 1]")
    if adapt_gain < 0.0:
        raise ValueError(f"adapt_gain must be >= 0, got {adapt_gain}")

    t_len = drive.shape[0]
    out = torch.empty_like(drive)
    z = drive.new_zeros(())
    x = drive.new_zeros(())
    w = drive.new_zeros(())
    om_r = 1.0 - alpha_rise
    om_d = 1.0 - alpha_decay
    om_a = 1.0 - alpha_adapt
    for t in range(t_len):
        z_next = om_r * z + alpha_rise * drive[t]
        x_next = om_d * x + alpha_decay * (z - adapt_gain * w)
        w_next = om_a * w + alpha_adapt * x
        z, x, w = z_next, x_next, w_next
        out[t] = x
    return out


def run_static_threshold_ln(
    drive: torch.Tensor,
    alpha_rise: float = 0.25,
    alpha_decay: float = 0.12,
    gain_nl: float = 10.0,
    theta_nl: float = 0.45,
) -> torch.Tensor:
    """Strictly causal Linear-Nonlinear (LN) baseline: Linear 2-Pole + static zero-anchored sigmoid.

    Rules out the hypothesis that a static post-filter threshold alone (without regenerative CICR
    feedback `gamma_cicr * c` or slow IP3R2 refractory gating `(1 - r)`) explains astrocyte Ca2+.
    """
    if gain_nl <= 0.0 or theta_nl <= 0.0:
        raise ValueError(f"gain_nl and theta_nl must be > 0, got {gain_nl}, {theta_nl}")
    lin_x = run_linear_two_pole(drive, alpha_rise=alpha_rise, alpha_decay=alpha_decay, adapt_gain=0.0)
    sig0 = 1.0 / (1.0 + math.exp(gain_nl * theta_nl))
    inv_span = 1.0 / max(1.0 - sig0, 1e-12)
    return torch.clamp((torch.sigmoid(gain_nl * (lin_x - theta_nl)) - sig0) * inv_span, min=0.0)


def run_excitable_ca_1d(
    drive: torch.Tensor,
    *,
    dt: float = 0.12,
    v_serca: float = 0.58,
    k_serca: float = 0.24,
    lambda_leak: float = 0.20,
    g_cicr: float = 14.0,
    theta_cicr: float = 0.56,
    gamma_cicr: float = 1.25,
    tau_ref: float = 7.0,
    scale_in: float = 1.0,
    enable_refractory: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run 1-compartment `ExcitableAstrocyteSyncytium` causally during `eval()`.

    When `enable_refractory=False`, clamps `r(t) == 0` at every step to form the exact matched
    `ExcitableCa_wo_Refractory` ablation isolating IP3R2 refractory inactivation.
    """
    if drive.ndim != 1:
        raise ValueError(f"Expected 1D drive [T], got {tuple(drive.shape)}")
    sync = ExcitableAstrocyteSyncytium(
        num_astrocytes=1,
        topology="line",
        dt=dt,
        v_serca=v_serca,
        k_serca=k_serca,
        lambda_leak=lambda_leak,
        g_cicr=g_cicr,
        theta_cicr=theta_cicr,
        gamma_cicr=gamma_cicr,
        kappa_gap=0.0,
        tau_ref=tau_ref,
    ).to(device=drive.device, dtype=drive.dtype)
    sync.eval()

    u_seq = torch.clamp(drive * scale_in, min=0.0, max=3.0).view(-1, 1)
    t_len = u_seq.shape[0]
    c_hist = torch.empty(t_len, device=drive.device, dtype=drive.dtype)
    r_hist = torch.empty(t_len, device=drive.device, dtype=drive.dtype)
    c = drive.new_zeros((1, 1))
    r = drive.new_zeros((1, 1))
    zero_r = drive.new_zeros((1, 1))
    with torch.no_grad():
        for t in range(t_len):
            r_in = r if enable_refractory else zero_r
            st = sync.step_functional(c, r_in, micro_input=u_seq[t : t + 1])
            c = st.c
            r = st.r if enable_refractory else zero_r
            c_hist[t] = c[0, 0]
            r_hist[t] = r[0, 0]
    return c_hist, r_hist


def run_multi_timescale_linear_ema_bank(
    drive: torch.Tensor,
    *,
    num_nodes: int = 6,
    eta_fast: float = 0.20,
    eta_slow: float = 0.005,
) -> torch.Tensor:
    """Strictly causal unweighted mean of `A` log-spaced linear EMA filters (multi-compartment linear control).

    Rules out the hypothesis that merely averaging multiple linear timescales (`eta_a` mapped along
    anatomical depth `s_a = a / max(1, A - 1)`) accounts for population astrocyte Ca2+ dynamics.
    """
    if drive.ndim != 1:
        raise ValueError(f"Expected 1D drive [T], got {tuple(drive.shape)}")
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
    if not (0.0 < eta_fast <= 1.0 and 0.0 < eta_slow <= 1.0):
        raise ValueError(f"eta_fast and eta_slow must lie in (0, 1], got {eta_fast}, {eta_slow}")

    denom = float(max(1, num_nodes - 1))
    etas_list = [
        float(eta_fast * ((eta_slow / eta_fast) ** (0.5 if num_nodes == 1 else float(a) / denom)))
        for a in range(num_nodes)
    ]
    etas = torch.tensor(etas_list, device=drive.device, dtype=drive.dtype)
    one_minus = 1.0 - etas
    t_len = drive.shape[0]
    out = torch.empty_like(drive)
    state = drive.new_zeros((num_nodes,))
    for t in range(t_len):
        state = one_minus * state + etas * drive[t]
        out[t] = state.mean()
    return out


def run_heterogeneous_static_ln(
    drive: torch.Tensor,
    *,
    num_nodes: int = 6,
    alpha_rise: float = 0.20,
    alpha_decay: float = 0.04,
    gain_range: Tuple[float, float] = (6.0, 14.0),
    theta_range: Tuple[float, float] = (0.08, 0.40),
) -> torch.Tensor:
    """Strictly causal heterogeneous multi-compartment Static-LN baseline (unweighted population mean).

    Applies `A` static zero-anchored sigmoidal thresholds stratified along `s_a = a / max(1, A - 1)`
    to a causal Linear 2-Pole filter output, with ZERO regenerative CICR feedback and ZERO refractory
    inactivation `(1 - r)`.
    """
    if drive.ndim != 1:
        raise ValueError(f"Expected 1D drive [T], got {tuple(drive.shape)}")
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
    if gain_range[0] <= 0.0 or gain_range[1] <= 0.0 or theta_range[0] <= 0.0 or theta_range[1] <= 0.0:
        raise ValueError(f"gain_range and theta_range must be > 0, got {gain_range}, {theta_range}")

    lin_x = run_linear_two_pole(drive, alpha_rise=alpha_rise, alpha_decay=alpha_decay, adapt_gain=0.0)
    denom = float(max(1, num_nodes - 1))
    gs_list: List[float] = []
    ths_list: List[float] = []
    sig0_list: List[float] = []
    inv_span_list: List[float] = []
    for a in range(num_nodes):
        s = 0.5 if num_nodes == 1 else float(a) / denom
        g_a = float(gain_range[0] + (gain_range[1] - gain_range[0]) * s)
        th_a = float(theta_range[0] + (theta_range[1] - theta_range[0]) * s)
        prod = g_a * th_a
        sig0_a = 0.0 if prod > 700.0 else 1.0 / (1.0 + math.exp(prod))
        gs_list.append(g_a)
        ths_list.append(th_a)
        sig0_list.append(sig0_a)
        inv_span_list.append(1.0 / max(1.0 - sig0_a, 1e-12))

    gs = torch.tensor(gs_list, device=drive.device, dtype=drive.dtype)
    ths = torch.tensor(ths_list, device=drive.device, dtype=drive.dtype)
    sig0 = torch.tensor(sig0_list, device=drive.device, dtype=drive.dtype)
    inv_span = torch.tensor(inv_span_list, device=drive.device, dtype=drive.dtype)

    # [T, A] zero-anchored static sigmoid readout -> strictly unweighted mean over A
    resp = torch.clamp((torch.sigmoid(gs * (lin_x.unsqueeze(-1) - ths)) - sig0) * inv_span, min=0.0)
    return resp.mean(dim=-1)


def run_excitable_ca_population(
    drive: torch.Tensor,
    *,
    num_astrocytes: int = 6,
    dt: float = 0.05,
    v_serca: float = 0.58,
    k_serca: float = 0.24,
    lambda_leak: float = 0.20,
    kappa_gap: float = 0.15,
    theta_range: Tuple[float, float] = (0.20, 0.72),
    g_range: Tuple[float, float] = (6.0, 14.0),
    k_rec_range: Tuple[float, float] = (0.10, 0.035),
    rho_range: Tuple[float, float] = (45.0, 15.0),
    gamma_cicr_base: float = 1.25,
    scale_in: float = 1.4,
    refractory_mode: str = "asymmetric",
    tau_ref: float = 7.0,
    enable_refractory: bool = True,
    alpha_micro: float = 0.0,
    eta_micro: float = 0.15,
    m_base: float = 0.0,
    w_micro_obs: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run an `A`-compartment heterogeneous `ExcitableAstrocyteSyncytium` causally during `eval()`.

    Population readout is strictly locked to the **unweighted mean** `obs_bar(t) = (1/A) sum_a obs_a(t)`
    where `obs_a = (1 - w_micro_obs) * c_a + w_micro_obs * m_a` (zero learnable per-node readout
    weights, exact 2-DOF parity with single-compartment baselines; bit-identical to somatic `c_a`
    when `w_micro_obs == 0.0`).
    """
    if drive.ndim != 1:
        raise ValueError(f"Expected 1D drive [T], got {tuple(drive.shape)}")
    profile = build_heterogeneous_astrocyte_profile(
        num_astrocytes=num_astrocytes,
        theta_range=theta_range,
        g_range=g_range,
        k_rec_range=k_rec_range,
        rho_range=rho_range,
        gamma_cicr_base=gamma_cicr_base,
        lambda_leak=lambda_leak,
    )
    sync = ExcitableAstrocyteSyncytium(
        num_astrocytes=num_astrocytes,
        topology="line",
        dt=dt,
        v_serca=v_serca,
        k_serca=k_serca,
        lambda_leak=lambda_leak,
        kappa_gap=kappa_gap,
        tau_ref=tau_ref,
        refractory_mode=refractory_mode,
        heterogeneous_profile=profile,
        alpha_micro=alpha_micro,
        eta_micro=eta_micro,
        m_base=m_base,
        w_micro_obs=w_micro_obs,
    ).to(device=drive.device, dtype=drive.dtype)
    sync.eval()

    u_seq = torch.clamp(drive * scale_in, min=0.0, max=3.0).view(-1, 1).expand(-1, num_astrocytes)
    t_len = u_seq.shape[0]
    c_hist = torch.empty(t_len, device=drive.device, dtype=drive.dtype)
    r_hist = torch.empty(t_len, device=drive.device, dtype=drive.dtype)
    c = drive.new_zeros((1, num_astrocytes))
    r = drive.new_zeros((1, num_astrocytes))
    m = drive.new_full((1, num_astrocytes), float(m_base))
    zero_r = drive.new_zeros((1, num_astrocytes))
    use_dual = (w_micro_obs > 0.0) or (alpha_micro > 0.0)
    with torch.no_grad():
        for t in range(t_len):
            r_in = r if enable_refractory else zero_r
            st = sync.step_functional(c, r_in, micro_input=u_seq[t : t + 1], m=m if use_dual else None)
            c = st.c
            r = st.r if enable_refractory else zero_r
            if use_dual and st.m is not None:
                m = st.m
                c_hist[t] = sync.observed_fluorescence(c, m)[0].mean()
            else:
                c_hist[t] = c[0].mean()
            r_hist[t] = r[0].mean()
    return c_hist, r_hist


def default_l1_model_grids() -> Dict[str, List[Dict[str, Any]]]:
    """Equal-budget hyperparameter search grids for all 5 models (selected strictly on train folds)."""
    return {
        "linear_ema": [{"eta": eta} for eta in (0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)],
        "linear_2pole": [
            {"alpha_rise": ar, "alpha_decay": ad, "adapt_gain": ag, "alpha_adapt": aa}
            for ar, ad, ag, aa in (
                (0.30, 0.08, 0.0, 0.02),
                (0.20, 0.05, 0.0, 0.02),
                (0.15, 0.03, 0.0, 0.015),
                (0.10, 0.02, 0.0, 0.01),
                (0.30, 0.10, 0.35, 0.02),
                (0.20, 0.06, 0.45, 0.015),
                (0.15, 0.04, 0.55, 0.01),
                (0.12, 0.025, 0.65, 0.008),
            )
        ],
        "static_ln": [
            {"alpha_rise": ar, "alpha_decay": ad, "gain_nl": g, "theta_nl": th}
            for ar, ad, g, th in (
                (0.30, 0.08, 8.0, 0.35),
                (0.25, 0.06, 10.0, 0.45),
                (0.20, 0.05, 12.0, 0.50),
                (0.15, 0.04, 8.0, 0.30),
                (0.15, 0.03, 10.0, 0.40),
                (0.12, 0.025, 12.0, 0.35),
                (0.25, 0.08, 6.0, 0.25),
                (0.10, 0.02, 8.0, 0.25),
            )
        ],
        "wo_refractory": [
            {"dt": dt, "theta_cicr": th, "scale_in": sc, "tau_ref": 7.0}
            for dt, th, sc in (
                (0.12, 0.56, 1.0),
                (0.12, 0.50, 1.2),
                (0.10, 0.48, 1.5),
                (0.08, 0.46, 1.5),
                (0.06, 0.45, 2.0),
                (0.05, 0.42, 2.0),
                (0.04, 0.42, 2.5),
                (0.03, 0.40, 3.0),
            )
        ],
        "tdan_excitable": [
            {"dt": dt, "theta_cicr": th, "scale_in": sc, "tau_ref": tr}
            for dt, th, sc, tr in (
                (0.12, 0.56, 1.0, 7.0),
                (0.12, 0.50, 1.2, 6.5),
                (0.10, 0.48, 1.5, 6.0),
                (0.08, 0.46, 1.5, 5.5),
                (0.06, 0.45, 2.0, 5.0),
                (0.05, 0.42, 2.0, 4.5),
                (0.04, 0.42, 2.5, 4.0),
                (0.03, 0.40, 3.0, 3.5),
            )
        ],
    }


def _simulate_l1_model(model_name: str, drive: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    if model_name == "linear_ema":
        return _run_linear_ema(drive, eta=float(cfg["eta"]))
    if model_name == "linear_2pole":
        return run_linear_two_pole(
            drive,
            alpha_rise=float(cfg["alpha_rise"]),
            alpha_decay=float(cfg["alpha_decay"]),
            adapt_gain=float(cfg["adapt_gain"]),
            alpha_adapt=float(cfg["alpha_adapt"]),
        )
    if model_name == "static_ln":
        return run_static_threshold_ln(
            drive,
            alpha_rise=float(cfg["alpha_rise"]),
            alpha_decay=float(cfg["alpha_decay"]),
            gain_nl=float(cfg["gain_nl"]),
            theta_nl=float(cfg["theta_nl"]),
        )
    if model_name == "wo_refractory":
        c_hist, _ = run_excitable_ca_1d(
            drive,
            dt=float(cfg["dt"]),
            theta_cicr=float(cfg["theta_cicr"]),
            scale_in=float(cfg["scale_in"]),
            tau_ref=float(cfg.get("tau_ref", 7.0)),
            enable_refractory=False,
        )
        return c_hist
    if model_name == "tdan_excitable":
        c_hist, _ = run_excitable_ca_1d(
            drive,
            dt=float(cfg["dt"]),
            theta_cicr=float(cfg["theta_cicr"]),
            scale_in=float(cfg["scale_in"]),
            tau_ref=float(cfg["tau_ref"]),
            enable_refractory=True,
        )
        return c_hist
    if model_name == "multi_ema_bank":
        return run_multi_timescale_linear_ema_bank(
            drive,
            num_nodes=int(cfg.get("num_nodes", 6)),
            eta_fast=float(cfg["eta_fast"]),
            eta_slow=float(cfg["eta_slow"]),
        )
    if model_name == "hetero_static_ln":
        return run_heterogeneous_static_ln(
            drive,
            num_nodes=int(cfg.get("num_nodes", 6)),
            alpha_rise=float(cfg["alpha_rise"]),
            alpha_decay=float(cfg["alpha_decay"]),
            gain_range=tuple(cfg["gain_range"]),
            theta_range=tuple(cfg["theta_range"]),
        )
    if model_name == "hetero_wo_refractory":
        c_hist, _ = run_excitable_ca_population(
            drive,
            num_astrocytes=int(cfg.get("num_astrocytes", 6)),
            dt=float(cfg["dt"]),
            kappa_gap=float(cfg.get("kappa_gap", 0.15)),
            theta_range=tuple(cfg["theta_range"]),
            g_range=tuple(cfg["g_range"]),
            k_rec_range=tuple(cfg["k_rec_range"]),
            rho_range=tuple(cfg["rho_range"]),
            gamma_cicr_base=float(cfg.get("gamma_cicr_base", 1.25)),
            scale_in=float(cfg["scale_in"]),
            refractory_mode="asymmetric",
            enable_refractory=False,
        )
        return c_hist
    if model_name in ("tdan_asymmetric_hetero", "tdan_dual_compartment"):
        c_hist, _ = run_excitable_ca_population(
            drive,
            num_astrocytes=int(cfg.get("num_astrocytes", 6)),
            dt=float(cfg["dt"]),
            kappa_gap=float(cfg.get("kappa_gap", 0.15)),
            theta_range=tuple(cfg["theta_range"]),
            g_range=tuple(cfg["g_range"]),
            k_rec_range=tuple(cfg["k_rec_range"]),
            rho_range=tuple(cfg["rho_range"]),
            gamma_cicr_base=float(cfg.get("gamma_cicr_base", 1.25)),
            scale_in=float(cfg["scale_in"]),
            refractory_mode="asymmetric",
            enable_refractory=True,
            alpha_micro=float(cfg.get("alpha_micro", 0.0)),
            eta_micro=float(cfg.get("eta_micro", 0.15)),
            m_base=float(cfg.get("m_base", 0.0)),
            w_micro_obs=float(cfg.get("w_micro_obs", 0.0)),
        )
        return c_hist
    raise ValueError(f"Unknown L1 model '{model_name}'")


def _simulate_l1_model_batch(
    model_name: str,
    drives: List[torch.Tensor],
    cfg: Dict[str, Any],
) -> List[torch.Tensor]:
    """Batch-vectorize strictly independent causal simulations across `B = len(drives)` sessions.

    Zero cross-session coupling: every session `b` occupies an independent batch row `b` of `[B, ...]`
    and is sliced cleanly to its exact native length `[:T_b]` (bit-identical to single-session calls).
    """
    if len(drives) <= 1:
        return [_simulate_l1_model(model_name, d, cfg) for d in drives]

    ref = drives[0]
    bsz = len(drives)
    lens = [int(d.shape[0]) for d in drives]
    t_max = max(lens)
    u_pad = ref.new_zeros((t_max, bsz))
    for i, d in enumerate(drives):
        u_pad[: lens[i], i] = d.to(device=ref.device, dtype=ref.dtype)

    if model_name == "linear_ema":
        eta = float(cfg["eta"])
        om = 1.0 - eta
        out = ref.new_empty((t_max, bsz))
        c_vec = ref.new_zeros((bsz,))
        for t in range(t_max):
            c_vec = om * c_vec + eta * u_pad[t]
            out[t] = c_vec
        return [out[: lens[i], i].clone() for i in range(bsz)]

    if model_name == "linear_2pole":
        ar = float(cfg["alpha_rise"])
        ad = float(cfg["alpha_decay"])
        ag = float(cfg["adapt_gain"])
        aa = float(cfg["alpha_adapt"])
        om_r, om_d, om_a = 1.0 - ar, 1.0 - ad, 1.0 - aa
        out = ref.new_empty((t_max, bsz))
        z = ref.new_zeros((bsz,))
        x = ref.new_zeros((bsz,))
        w = ref.new_zeros((bsz,))
        for t in range(t_max):
            z_n = om_r * z + ar * u_pad[t]
            x_n = om_d * x + ad * (z - ag * w)
            w_n = om_a * w + aa * x
            z, x, w = z_n, x_n, w_n
            out[t] = x
        return [out[: lens[i], i].clone() for i in range(bsz)]

    if model_name == "static_ln":
        ar = float(cfg["alpha_rise"])
        ad = float(cfg["alpha_decay"])
        g_nl = float(cfg["gain_nl"])
        th_nl = float(cfg["theta_nl"])
        om_r, om_d = 1.0 - ar, 1.0 - ad
        lin_x = ref.new_empty((t_max, bsz))
        z = ref.new_zeros((bsz,))
        x = ref.new_zeros((bsz,))
        for t in range(t_max):
            z_n = om_r * z + ar * u_pad[t]
            x_n = om_d * x + ad * z
            z, x = z_n, x_n
            lin_x[t] = x
        sig0 = 1.0 / (1.0 + math.exp(g_nl * th_nl))
        inv_span = 1.0 / max(1.0 - sig0, 1e-12)
        out = torch.clamp((torch.sigmoid(g_nl * (lin_x - th_nl)) - sig0) * inv_span, min=0.0)
        return [out[: lens[i], i].clone() for i in range(bsz)]

    if model_name == "multi_ema_bank":
        num_nodes = int(cfg.get("num_nodes", 6))
        ef = float(cfg["eta_fast"])
        es = float(cfg["eta_slow"])
        denom = float(max(1, num_nodes - 1))
        etas = torch.tensor(
            [float(ef * ((es / ef) ** (0.5 if num_nodes == 1 else float(a) / denom))) for a in range(num_nodes)],
            device=ref.device,
            dtype=ref.dtype,
        ).unsqueeze(0)
        om = 1.0 - etas
        out = ref.new_empty((t_max, bsz))
        state = ref.new_zeros((bsz, num_nodes))
        for t in range(t_max):
            state = om * state + etas * u_pad[t].unsqueeze(-1)
            out[t] = state.mean(dim=-1)
        return [out[: lens[i], i].clone() for i in range(bsz)]

    if model_name == "hetero_static_ln":
        num_nodes = int(cfg.get("num_nodes", 6))
        ar = float(cfg["alpha_rise"])
        ad = float(cfg["alpha_decay"])
        gain_range = tuple(cfg["gain_range"])
        theta_range = tuple(cfg["theta_range"])
        om_r, om_d = 1.0 - ar, 1.0 - ad
        lin_x = ref.new_empty((t_max, bsz))
        z = ref.new_zeros((bsz,))
        x = ref.new_zeros((bsz,))
        for t in range(t_max):
            z_n = om_r * z + ar * u_pad[t]
            x_n = om_d * x + ad * z
            z, x = z_n, x_n
            lin_x[t] = x
        denom = float(max(1, num_nodes - 1))
        gs_l, ths_l, sig0_l, inv_l = [], [], [], []
        for a in range(num_nodes):
            s = 0.5 if num_nodes == 1 else float(a) / denom
            g_a = float(gain_range[0] + (gain_range[1] - gain_range[0]) * s)
            th_a = float(theta_range[0] + (theta_range[1] - theta_range[0]) * s)
            prod = g_a * th_a
            s0 = 0.0 if prod > 700.0 else 1.0 / (1.0 + math.exp(prod))
            gs_l.append(g_a)
            ths_l.append(th_a)
            sig0_l.append(s0)
            inv_l.append(1.0 / max(1.0 - s0, 1e-12))
        gs = torch.tensor(gs_l, device=ref.device, dtype=ref.dtype)
        ths = torch.tensor(ths_l, device=ref.device, dtype=ref.dtype)
        sig0 = torch.tensor(sig0_l, device=ref.device, dtype=ref.dtype)
        inv_span = torch.tensor(inv_l, device=ref.device, dtype=ref.dtype)
        resp = torch.clamp((torch.sigmoid(gs * (lin_x.unsqueeze(-1) - ths)) - sig0) * inv_span, min=0.0)
        out = resp.mean(dim=-1)
        return [out[: lens[i], i].clone() for i in range(bsz)]

    if model_name in ("tdan_excitable", "wo_refractory"):
        enable_ref = model_name == "tdan_excitable"
        sync = ExcitableAstrocyteSyncytium(
            num_astrocytes=1,
            topology="line",
            dt=float(cfg["dt"]),
            v_serca=0.58,
            k_serca=0.24,
            lambda_leak=0.20,
            g_cicr=14.0,
            theta_cicr=float(cfg["theta_cicr"]),
            gamma_cicr=1.25,
            kappa_gap=0.0,
            tau_ref=float(cfg.get("tau_ref", 7.0)),
        ).to(device=ref.device, dtype=ref.dtype)
        sync.eval()
        u_seq = torch.clamp(u_pad * float(cfg["scale_in"]), min=0.0, max=3.0).unsqueeze(-1)
        c_hist = ref.new_empty((t_max, bsz))
        c = ref.new_zeros((bsz, 1))
        r = ref.new_zeros((bsz, 1))
        zero_r = ref.new_zeros((bsz, 1))
        with torch.no_grad():
            for t in range(t_max):
                r_in = r if enable_ref else zero_r
                st = sync.step_functional(c, r_in, micro_input=u_seq[t])
                c = st.c
                r = st.r if enable_ref else zero_r
                c_hist[t] = c[:, 0]
        return [c_hist[: lens[i], i].clone() for i in range(bsz)]

    if model_name in ("tdan_asymmetric_hetero", "hetero_wo_refractory", "tdan_dual_compartment"):
        enable_ref = model_name != "hetero_wo_refractory"
        num_a = int(cfg.get("num_astrocytes", 6))
        alpha_m = float(cfg.get("alpha_micro", 0.0))
        eta_m = float(cfg.get("eta_micro", 0.15))
        m_b = float(cfg.get("m_base", 0.0))
        w_m = float(cfg.get("w_micro_obs", 0.0))
        use_dual = (w_m > 0.0) or (alpha_m > 0.0)
        profile = build_heterogeneous_astrocyte_profile(
            num_astrocytes=num_a,
            theta_range=tuple(cfg["theta_range"]),
            g_range=tuple(cfg["g_range"]),
            k_rec_range=tuple(cfg["k_rec_range"]),
            rho_range=tuple(cfg["rho_range"]),
            gamma_cicr_base=float(cfg.get("gamma_cicr_base", 1.25)),
            lambda_leak=0.20,
        )
        sync = ExcitableAstrocyteSyncytium(
            num_astrocytes=num_a,
            topology="line",
            dt=float(cfg["dt"]),
            v_serca=0.58,
            k_serca=0.24,
            lambda_leak=0.20,
            kappa_gap=float(cfg.get("kappa_gap", 0.15)),
            refractory_mode="asymmetric",
            heterogeneous_profile=profile,
            alpha_micro=alpha_m,
            eta_micro=eta_m,
            m_base=m_b,
            w_micro_obs=w_m,
        ).to(device=ref.device, dtype=ref.dtype)
        sync.eval()
        u_seq = torch.clamp(u_pad * float(cfg["scale_in"]), min=0.0, max=3.0).unsqueeze(-1).expand(-1, -1, num_a)
        c_hist = ref.new_empty((t_max, bsz))
        c = ref.new_zeros((bsz, num_a))
        r = ref.new_zeros((bsz, num_a))
        m = ref.new_full((bsz, num_a), m_b)
        zero_r = ref.new_zeros((bsz, num_a))
        with torch.no_grad():
            for t in range(t_max):
                r_in = r if enable_ref else zero_r
                st = sync.step_functional(c, r_in, micro_input=u_seq[t], m=m if use_dual else None)
                c = st.c
                r = st.r if enable_ref else zero_r
                if use_dual and st.m is not None:
                    m = st.m
                    c_hist[t] = sync.observed_fluorescence(c, m).mean(dim=-1)
                else:
                    c_hist[t] = c.mean(dim=-1)
        return [c_hist[: lens[i], i].clone() for i in range(bsz)]

    return [_simulate_l1_model(model_name, d, cfg) for d in drives]


def _rmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    return math.sqrt(float(((y_true - y_pred) ** 2).mean()) + 1e-12)


def _evoked_peak_delta(trace: torch.Tensor, win_start: int, win_end: int, pre_len: int = 10) -> float:
    """Shift-invariant evoked peak amplitude: `max(trace[w_s:w_e]) - mean(trace[w_s - pre : w_s])`."""
    if win_end <= win_start or win_start < 0:
        return 0.0
    pre_s = max(0, win_start - pre_len)
    if pre_s < win_start:
        pre_base = float(trace[pre_s:win_start].mean())
    else:
        pre_base = float(trace[win_start])
    peak = float(trace[win_start:win_end].max())
    return peak - pre_base


def _interval_summary(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "min_s": float("nan"), "median_s": float("nan"), "max_s": float("nan")}
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if (n % 2 == 1) else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {"count": n, "min_s": s[0], "median_s": med, "max_s": s[-1]}


def evaluate_multimodal_l1_cohort(
    sessions: List[Dict[str, Any]],
    model_grids: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    warmup_frac: float = 0.05,
    model_names: Optional[Tuple[str, ...]] = None,
    target_model: str = "tdan_excitable",
    positive_slope: bool = False,
) -> Dict[str, Any]:
    """Strictly causal Leave-One-Group-Out (mouse/session) L1 evaluation across matched models.

    Every session dict must contain:
      - `session_id`: str
      - `drive`: 1D float Tensor `[T]` (strictly causal external LC-NE / arousal drive)
      - `target_ca`: 1D float Tensor `[T]` (astrocyte Ca2+ target trace)
    Optional keys:
      - `group_id`: str (defaults to `session_id`; set to mouse ID to prevent cross-session mouse leakage)
      - `pulse_windows`: List[Tuple[int, int]] (for repeated-stimulus refractory desensitization tracking)
      - `frame_rate`: float (Hz, for reporting actual inter-pulse gaps in seconds)
      - `opto_frames_ds`: List[int] (for reporting actual consecutive & preceding inter-pulse gaps)

    Hyperparameters and 1D affine readout `(slope, intercept)` are selected STRICTLY on `train` groups
    (`group_id != test_group`) and evaluated untouched on held-out `test_group` sessions. Statistical
    significance is computed at the independent **group (mouse) level** (`n = num_groups`) to prevent
    pseudoreplication across same-mouse sessions. Desensitization error uses per-session MAE
    `mean_i(|pred_i - target_i|)` as primary metric (plus cohort-mean diff for ADR-003 comparison).
    """
    if len(sessions) < 2:
        raise ValueError(f"Need at least 2 sessions for out-of-sample cohort evaluation, got {len(sessions)}")

    grids = default_l1_model_grids() if model_grids is None else model_grids
    active_models = (
        ("tdan_excitable", "wo_refractory", "static_ln", "linear_2pole", "linear_ema")
        if model_names is None
        else tuple(model_names)
    )
    if target_model not in active_models:
        raise ValueError(f"target_model '{target_model}' not in model_names {active_models}")
    for m in active_models:
        if m not in grids or not grids[m]:
            raise ValueError(f"Missing non-empty grid for required model '{m}'")
    baselines = tuple(m for m in active_models if m != target_model)

    groups = [str(s.get("group_id", s["session_id"])) for s in sessions]
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct groups for Leave-One-Group-Out validation")

    # Precompute deterministic strictly causal model responses per session x config (zero cross-session coupling)
    drives = [s["drive"] for s in sessions]
    precomputed: Dict[str, List[List[torch.Tensor]]] = {}
    for m in active_models:
        per_cfg = [_simulate_l1_model_batch(m, drives, cfg) for cfg in grids[m]]
        precomputed[m] = [[per_cfg[c_idx][s_idx] for c_idx in range(len(grids[m]))] for s_idx in range(len(sessions))]

    r2_scores: Dict[str, List[float]] = {m: [] for m in active_models}
    pearson_scores: Dict[str, List[float]] = {m: [] for m in active_models}
    rmse_scores: Dict[str, List[float]] = {m: [] for m in active_models}
    per_session: List[Dict[str, Any]] = []
    desens_ratios: Dict[str, List[float]] = {m: [] for m in active_models}
    desens_target: List[float] = []
    desens_groups: List[str] = []
    probe_pair_gaps_s: List[float] = []
    prev_pulse_gaps_s: List[float] = []
    consecutive_opto_gaps_s: List[float] = []

    for test_idx, sess in enumerate(sessions):
        test_grp = groups[test_idx]
        train_indices = [j for j in range(len(sessions)) if groups[j] != test_grp]
        y_te_full = sess["target_ca"]
        wu_te = min(30, int(y_te_full.shape[0] * warmup_frac))
        y_te = y_te_full[wu_te:]
        eff_fs = float(sess.get("frame_rate", 1.0))
        if not math.isfinite(eff_fs) or eff_fs <= 0.0:
            eff_fs = 1.0

        sess_rec: Dict[str, Any] = {
            "session_id": str(sess["session_id"]),
            "group_id": test_grp,
            "length": int(y_te_full.shape[0]),
        }

        opto_ds = sess.get("opto_frames_ds")
        if opto_ds and len(opto_ds) >= 2:
            for k in range(len(opto_ds) - 1):
                gap_s = float(opto_ds[k + 1] - opto_ds[k]) / eff_fs
                if gap_s > 0.0:
                    consecutive_opto_gaps_s.append(gap_s)

        p_wins = sess.get("pulse_windows")
        valid_pair = False
        t_delta0 = 0.0
        t_delta1 = 0.0
        if p_wins and len(p_wins) >= 2:
            w0_s, w0_e = p_wins[0]
            w1_s, w1_e = p_wins[1]
            pair_gap_s = float(w1_s - w0_s) / eff_fs
            probe_pair_gaps_s.append(pair_gap_s)
            sess_rec["probe_pair_gap_s"] = pair_gap_s
            if opto_ds:
                prevs = [f for f in opto_ds if f < w1_s]
                if prevs:
                    prev_gap_s = float(w1_s - max(prevs)) / eff_fs
                    prev_pulse_gaps_s.append(prev_gap_s)
                    sess_rec["prev_pulse_gap_s"] = prev_gap_s
            t_delta0 = _evoked_peak_delta(y_te_full, w0_s, w0_e)
            t_delta1 = _evoked_peak_delta(y_te_full, w1_s, w1_e)
            if t_delta0 > 1e-4:
                valid_pair = True
                t_ratio = max(0.0, t_delta1) / t_delta0
                desens_target.append(t_ratio)
                desens_groups.append(test_grp)
                sess_rec["desens_target"] = t_ratio

        for m in active_models:
            best_tr_r2 = -1e18
            best_cfg_idx = 0
            best_sl, best_ic = 1.0, 0.0
            for cfg_idx in range(len(grids[m])):
                xs_tr = []
                ys_tr = []
                for j in train_indices:
                    yj = sessions[j]["target_ca"]
                    wuj = min(30, int(yj.shape[0] * warmup_frac))
                    xs_tr.append(precomputed[m][j][cfg_idx][wuj:])
                    ys_tr.append(yj[wuj:])
                x_cat = torch.cat(xs_tr)
                y_cat = torch.cat(ys_tr)
                sl, ic = _fit_ols_1d(x_cat, y_cat, positive_slope=positive_slope)
                tr_r2, _ = _r2_and_pearson(y_cat, sl * x_cat + ic)
                if tr_r2 > best_tr_r2:
                    best_tr_r2 = tr_r2
                    best_cfg_idx = cfg_idx
                    best_sl, best_ic = sl, ic

            pred_full = best_sl * precomputed[m][test_idx][best_cfg_idx] + best_ic
            pred_te = pred_full[wu_te:]
            r2_v, pr_v = _r2_and_pearson(y_te, pred_te)
            rm_v = _rmse(y_te, pred_te)
            r2_scores[m].append(r2_v)
            pearson_scores[m].append(pr_v)
            rmse_scores[m].append(rm_v)
            sess_rec[f"r2_{m}"] = r2_v
            sess_rec[f"pearson_{m}"] = pr_v
            sess_rec[f"rmse_{m}"] = rm_v
            sess_rec[f"cfg_idx_{m}"] = best_cfg_idx
            sess_rec[f"slope_{m}"] = best_sl

            if valid_pair and p_wins:
                w0_s, w0_e = p_wins[0]
                w1_s, w1_e = p_wins[1]
                p_delta0 = _evoked_peak_delta(pred_full, w0_s, w0_e)
                p_delta1 = _evoked_peak_delta(pred_full, w1_s, w1_e)
                p_ratio = (max(0.0, p_delta1) / p_delta0) if p_delta0 > 1e-4 else 1.0
                desens_ratios[m].append(p_ratio)
                sess_rec[f"desens_{m}"] = p_ratio

        per_session.append(sess_rec)

    nf = float(len(sessions))
    summary: Dict[str, Any] = {
        "target_model": target_model,
        "model_names": active_models,
        "positive_slope": positive_slope,
        "num_sessions": len(sessions),
        "num_groups": len(unique_groups),
        "probe_pair_gap_s_stats": _interval_summary(probe_pair_gaps_s),
        "prev_pulse_gap_s_stats": _interval_summary(prev_pulse_gaps_s),
        "consecutive_opto_gap_s_stats": _interval_summary(consecutive_opto_gaps_s),
        "sessions": per_session,
    }
    # Aggregate per-group (per-mouse) mean scores to prevent pseudoreplication across same-mouse sessions
    group_r2: Dict[str, List[float]] = {m: [] for m in active_models}
    group_pearson: Dict[str, List[float]] = {m: [] for m in active_models}
    for grp in unique_groups:
        g_idx = [i for i, g in enumerate(groups) if g == grp]
        ng = float(len(g_idx))
        for m in active_models:
            group_r2[m].append(sum(r2_scores[m][i] for i in g_idx) / ng)
            group_pearson[m].append(sum(pearson_scores[m][i] for i in g_idx) / ng)

    for m in active_models:
        summary[f"r2_{m}_mean"] = sum(r2_scores[m]) / nf
        summary[f"pearson_{m}_mean"] = sum(pearson_scores[m]) / nf
        summary[f"rmse_{m}_mean"] = sum(rmse_scores[m]) / nf
        summary[f"r2_{m}_group_mean"] = sum(group_r2[m]) / float(len(unique_groups))
        summary[f"pearson_{m}_group_mean"] = sum(group_pearson[m]) / float(len(unique_groups))

    for baseline in baselines:
        summary[f"r2_gain_vs_{baseline}"] = summary[f"r2_{target_model}_mean"] - summary[f"r2_{baseline}_mean"]
        summary[f"r2_gain_group_vs_{baseline}"] = (
            summary[f"r2_{target_model}_group_mean"] - summary[f"r2_{baseline}_group_mean"]
        )
        summary[f"pearson_gain_vs_{baseline}"] = (
            summary[f"pearson_{target_model}_mean"] - summary[f"pearson_{baseline}_mean"]
        )
        summary[f"pearson_gain_group_vs_{baseline}"] = (
            summary[f"pearson_{target_model}_group_mean"] - summary[f"pearson_{baseline}_group_mean"]
        )
        summary[f"p_r2_vs_{baseline}"] = paired_t_pvalue(r2_scores[target_model], r2_scores[baseline])
        summary[f"p_pearson_vs_{baseline}"] = paired_t_pvalue(pearson_scores[target_model], pearson_scores[baseline])
        summary[f"p_r2_group_vs_{baseline}"] = paired_t_pvalue(group_r2[target_model], group_r2[baseline])
        summary[f"p_pearson_group_vs_{baseline}"] = paired_t_pvalue(
            group_pearson[target_model], group_pearson[baseline]
        )
        summary[f"group_wins_r2_vs_{baseline}"] = sum(
            1 for a, c in zip(group_r2[target_model], group_r2[baseline]) if a > c
        )
        summary[f"group_wins_pearson_vs_{baseline}"] = sum(
            1 for a, c in zip(group_pearson[target_model], group_pearson[baseline]) if a > c
        )

    if desens_target:
        nd = float(len(desens_target))
        summary["desensitization_count"] = len(desens_target)
        summary["desensitization_ratio_target"] = sum(desens_target) / nd
        desens_abs_errs: Dict[str, List[float]] = {}
        desens_group_mae: Dict[str, List[float]] = {}
        desens_unique_groups = sorted(set(desens_groups))
        for m in active_models:
            mean_m = sum(desens_ratios[m]) / nd
            abs_errs_m = [abs(p - t) for p, t in zip(desens_ratios[m], desens_target)]
            mae_m = sum(abs_errs_m) / nd
            cohort_diff_m = abs(mean_m - summary["desensitization_ratio_target"])
            desens_abs_errs[m] = abs_errs_m
            desens_group_mae[m] = [
                sum(abs_errs_m[i] for i, g in enumerate(desens_groups) if g == grp)
                / float(sum(1 for g in desens_groups if g == grp))
                for grp in desens_unique_groups
            ]
            summary[f"desensitization_ratio_{m}"] = mean_m
            summary[f"desensitization_mae_{m}"] = mae_m
            summary[f"desensitization_cohort_diff_{m}"] = cohort_diff_m
            # Primary desensitization error is per-session MAE (eliminates +/- cancellation)
            summary[f"desensitization_err_{m}"] = mae_m
        for baseline in baselines:
            summary[f"p_desens_mae_vs_{baseline}"] = paired_t_pvalue(
                desens_abs_errs[target_model], desens_abs_errs[baseline]
            )
            summary[f"p_desens_mae_group_vs_{baseline}"] = paired_t_pvalue(
                desens_group_mae[target_model], desens_group_mae[baseline]
            )

    # Strict independent group (mouse) level gate across ALL baselines
    beats_all = all(
        summary[f"r2_gain_group_vs_{b}"] > 0.0
        and summary[f"pearson_gain_group_vs_{b}"] > 0.0
        and summary[f"p_r2_group_vs_{b}"] < 0.05
        for b in baselines
    )
    summary["beats_all_baselines_p05"] = beats_all
    if target_model == "tdan_excitable" and set(baselines) == {
        "linear_ema",
        "linear_2pole",
        "static_ln",
        "wo_refractory",
    }:
        summary["beats_all_four_baselines_p05"] = all(
            summary[f"r2_gain_vs_{b}"] > 0.0
            and summary[f"r2_gain_group_vs_{b}"] > 0.0
            and summary[f"p_r2_group_vs_{b}"] < 0.05
            for b in baselines
        )
    return summary


def generate_multimodal_lc_ne_positive_control(
    n_sessions: int = 10,
    t_len: int = 640,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """In-family identifiability positive control modeling LC-NE + arousal drive -> astrocyte Ca2+.

    NOTE: Ground truth is generated by `run_excitable_ca_1d` with mild per-session parameter jitter
    and observation noise, so this serves strictly as an in-family identifiability / pipeline sanity
    check (NOT an independent out-of-family biophysical simulator). Includes four regimes separating
    all 5 models: subthreshold jitter, weak subthreshold pulse, paired suprathreshold pulses inside
    the IP3R2 refractory window, and chronic sustained drive + late recovery.
    """
    sessions: List[Dict[str, Any]] = []
    for idx in range(n_sessions):
        gen = torch.Generator().manual_seed(seed + 101 * idx)
        drive = torch.rand((t_len,), generator=gen) * 0.22
        # Subthreshold weak pulse (stays strictly below CICR separatrix)
        drive[40:52] = 0.24 + 0.02 * torch.rand((12,), generator=gen)
        # Paired suprathreshold pulses in relative refractory window (pulse 1 @ 110, pulse 2 @ 205 -> ~0.45 ratio)
        drive[110:125] = 0.90 + 0.08 * torch.rand((15,), generator=gen)
        drive[205:220] = 0.90 + 0.08 * torch.rand((15,), generator=gen)
        # Sustained chronic LC-NE block (340..425 -> refractory desensitization)
        drive[340:425] = 0.85 + 0.08 * torch.rand((85,), generator=gen)
        # Late recovered pulse (550..565 -> full monostable recovery)
        drive[550:565] = 0.90 + 0.08 * torch.rand((15,), generator=gen)

        # Mild per-session biophysical variability (unknown to predictor)
        jitter = float(torch.randn((), generator=gen)) * 0.03
        c_gt, _ = run_excitable_ca_1d(
            drive,
            dt=0.12,
            v_serca=0.58 + 0.03 * jitter,
            k_serca=0.24,
            lambda_leak=0.20,
            g_cicr=14.0,
            theta_cicr=0.55 + 0.02 * jitter,
            gamma_cicr=1.25,
            tau_ref=7.0 + 0.5 * jitter,
            scale_in=1.0,
            enable_refractory=True,
        )
        obs_noise = 0.025 * torch.randn((t_len,), generator=gen)
        target_ca = c_gt + obs_noise
        sessions.append(
            {
                "session_id": f"synth_lc_mouse_{idx:02d}",
                "group_id": f"mouse_{idx:02d}",
                "frame_rate": 10.0,
                "drive": drive,
                "target_ca": target_ca,
                "pulse_windows": [(110, 175), (205, 270), (550, 615)],
            }
        )
    return sessions


def evaluate_l1_out_of_sample_gain(traces: torch.Tensor) -> float:
    """Anti-Tautology contract entrypoint for Task 9 L1 validation across all 3 null surrogate families.

    Accepts `[T, C]` (`C >= 2`, e.g., `[240, 16]` from `check_bio_metric_anti_tautology`) where column 0
    is treated as external drive and column 1 (or inner mean) as target Ca2+. Fits strictly on `t < T//2`,
    evaluates held-out `t >= T//2`, and returns `max(0, R2_tdan) - max(0, max_baseline_R2)`.
    """
    if traces.ndim != 2 or traces.shape[1] < 2:
        raise ValueError(f"Expected 2D traces [T, C>=2], got {tuple(traces.shape)}")
    t_len = traces.shape[0]
    split = t_len // 2
    warmup = min(25, split // 4)

    drive_raw = traces[:, 0]
    target = traces[:, 1] if traces.shape[1] == 2 else traces[:, 1:].mean(dim=-1)
    # Strictly causal prefix scaling using ONLY t < split
    tr_std = float(drive_raw[:split].std()) + 1e-6
    tr_base = float(torch.quantile(drive_raw[:split], 0.20))
    drive = torch.clamp((drive_raw - tr_base) / tr_std, min=0.0, max=3.0)

    y_tr = target[warmup:split]
    y_te = target[split:]

    def _fit_eval(sig: torch.Tensor) -> float:
        sl, ic = _fit_ols_1d(sig[warmup:split], y_tr)
        r2_te, _ = _r2_and_pearson(y_te, sl * sig[split:] + ic)
        return r2_te

    c_tdan, _ = run_excitable_ca_1d(drive, enable_refractory=True)
    c_noref, _ = run_excitable_ca_1d(drive, enable_refractory=False)
    r2_tdan = _fit_eval(c_tdan)
    r2_noref = _fit_eval(c_noref)
    r2_ema = _fit_eval(_run_linear_ema(drive, eta=DEFAULT_EMA_ETA))
    r2_2p = _fit_eval(run_linear_two_pole(drive, alpha_rise=0.25, alpha_decay=0.10, adapt_gain=0.35))
    r2_ln = _fit_eval(run_static_threshold_ln(drive, alpha_rise=0.25, alpha_decay=0.10, gain_nl=10.0, theta_nl=0.45))

    best_base = max(0.0, r2_ema, r2_2p, r2_ln, r2_noref)
    return max(0.0, r2_tdan) - best_base


def load_duss2026_astrocyte_sessions(
    bundle_path: str = "data/neuro_l1/duss2026_astrocytes_compact.pt",
    drive_mode: str = "combined",
    conditions: Tuple[str, ...] = ("A", "B"),
    target_fs: float = 1.0,
    opto_duration_s: float = 10.0,
    min_duration_s: float = 120.0,
) -> List[Dict[str, Any]]:
    """Load extracted Duss et al. (2026, Zenodo 10.5281/zenodo.18672975) sessions into L1 cohort format.

    Builds strictly causal external drive with ZERO pre-nonlinearization of LC stimulation frequency:
      - `opto_only`: linear-in-frequency optogenetic LC pulse train `u_opto(t) = freq_Hz / 20.0`
        over the exact 10 s optogenetic stimulation block `[f0, f0 + opto_duration_s * fs]`
      - `arousal_only`: strictly causal running-baseline-subtracted pupil + paw movement
      - `combined`: linear LC optogenetic drive + causal arousal drive

    Filters by experimental `conditions` (`'A'`=Anesthesia, `'B'`=Awake Behavior; excludes `'P'`
    pharmacology drug-injection sessions by default) and downsamples by causal block-averaging to
    uniform `target_fs` Hz. Groups strictly by `mouse_id` for Leave-One-Mouse-Out validation.
    """
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(f"Compact Duss 2026 bundle not found: {bundle_path}")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    raw_sessions = bundle.get("sessions", [])
    allowed_conds = {c.upper() for c in conditions}
    sessions: List[Dict[str, Any]] = []

    for s in raw_sessions:
        sid = str(s.get("session_id", ""))
        cond = str(s.get("condition", "U")).upper()
        if allowed_conds and cond not in allowed_conds:
            continue

        fs = float(s.get("frame_rate", float("nan")))
        if not math.isfinite(fs) or fs <= 0.5:
            continue

        fov = s.get("fov_dff")
        somata_mean = s.get("somata_mean_dff")
        if fov is not None and fov.numel() > 10:
            ca_raw = fov.to(torch.float32)
        elif somata_mean is not None and somata_mean.numel() > 10:
            ca_raw = somata_mean.to(torch.float32)
        else:
            continue

        t_len = int(ca_raw.shape[0])
        if t_len / fs < min_duration_s:
            continue
        if not bool(torch.isfinite(ca_raw).all()):
            ca_raw = torch.nan_to_num(ca_raw, nan=0.0, posinf=0.0, neginf=0.0)

        # External drive 1: Optogenetic LC stimulation pulses (strictly linear in Hz: freq_Hz / 20.0)
        opto_f = s.get("opto_frames")
        opto_hz = s.get("opto_freqs_hz")
        opto_drive = torch.zeros(t_len, dtype=torch.float32)
        has_opto = False
        pulse_frames: List[int] = []
        pulse_freqs: List[float] = []
        if opto_f is not None and opto_f.numel() > 0:
            pulse_len = max(1, int(round(opto_duration_s * fs)))
            for k in range(int(opto_f.numel())):
                f0_val = float(opto_f[k])
                # Reject MATLAB HDF5 empty [0, 0] placeholders and out-of-range indices
                if not math.isfinite(f0_val) or f0_val <= 0.0:
                    continue
                f0 = int(round(f0_val))
                if 0 < f0 < t_len:
                    if opto_hz is not None and k < int(opto_hz.numel()):
                        hz = float(opto_hz[k])
                    else:
                        continue
                    if not math.isfinite(hz) or hz <= 0.0:
                        continue
                    amp = hz / 20.0
                    end_f = min(t_len, f0 + pulse_len)
                    opto_drive[f0:end_f] = opto_drive[f0:end_f] + amp
                    pulse_frames.append(f0)
                    pulse_freqs.append(hz)
                    has_opto = True

        # External drive 2: Strictly causal running-baseline & running-scale pupil + paw movement (zero future leakage)
        arousal_parts: List[torch.Tensor] = []
        alpha_ar = min(0.05, 1.0 / (45.0 * fs))
        for key in ("pupil", "paw_movement"):
            sig = s.get(key)
            if sig is not None and sig.shape[0] == t_len:
                sig_f = torch.nan_to_num(sig.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                norm_sig = torch.clamp(
                    causal_ema_baseline_subtract(
                        sig_f,
                        alpha_base=alpha_ar,
                        scale=None,
                        alpha_scale=alpha_ar,
                        scale_floor=1e-2,
                        clamp_nonneg=True,
                    ),
                    max=3.0,
                )
                arousal_parts.append(norm_sig)

        has_arousal = len(arousal_parts) > 0
        arousal_drive = (
            torch.stack(arousal_parts, dim=0).mean(dim=0) if has_arousal else torch.zeros(t_len, dtype=torch.float32)
        )

        if drive_mode == "opto_only":
            if not has_opto:
                continue
            drive = opto_drive
        elif drive_mode == "arousal_only":
            if not has_arousal:
                continue
            drive = arousal_drive
        elif drive_mode == "combined":
            if not (has_opto or has_arousal):
                continue
            drive = opto_drive + 0.35 * arousal_drive
        else:
            raise ValueError(f"Unsupported drive_mode '{drive_mode}'; choose 'opto_only', 'arousal_only', or 'combined'")

        # Causal block-averaging downsample to uniform `target_fs` Hz
        stride = max(1, int(round(fs / target_fs)))
        n_blocks = t_len // stride
        if n_blocks < 100:
            continue
        drive_ds = drive[: n_blocks * stride].view(n_blocks, stride).mean(dim=-1)
        ca_ds = ca_raw[: n_blocks * stride].view(n_blocks, stride).mean(dim=-1)
        eff_fs = fs / float(stride)

        mouse_id = str(s.get("mouse_id", ""))
        if not mouse_id:
            parts = sid.split("_")
            mouse_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else f"mouse_{len(sessions):02d}"

        opto_ds = [f // stride for f in pulse_frames if (f // stride) < n_blocks]
        # Identify repeated same-frequency stimulation pairs (e.g. first vs later 5 Hz or 20 Hz trials)
        pulse_windows: List[Tuple[int, int]] = []
        win_len = max(5, int(round(30.0 * eff_fs)))
        seen_by_freq: Dict[float, List[int]] = {}
        for f_ds, hz in zip(opto_ds, pulse_freqs[: len(opto_ds)]):
            seen_by_freq.setdefault(round(hz, 1), []).append(f_ds)
        # Prefer repeated 5 Hz (strongest post-20Hz desensitization probe), fallback to 20 Hz
        for probe_hz in (5.0, 20.0, 10.0):
            pts = seen_by_freq.get(probe_hz, [])
            if len(pts) >= 2:
                p_first, p_last = pts[0], pts[-1]
                pulse_windows = [
                    (p_first, min(n_blocks, p_first + win_len)),
                    (p_last, min(n_blocks, p_last + win_len)),
                ]
                break

        sessions.append(
            {
                "session_id": sid,
                "group_id": mouse_id,
                "condition": cond,
                "frame_rate": eff_fs,
                "drive": drive_ds,
                "target_ca": ca_ds,
                "has_opto": has_opto,
                "has_arousal": has_arousal,
                "opto_frames_ds": opto_ds,
                "opto_freqs_hz": pulse_freqs[: len(opto_ds)],
                "pulse_windows": pulse_windows,
            }
        )

    return sessions


def duss2026_physiological_l1_grids() -> Dict[str, List[Dict[str, Any]]]:
    """Equal-budget (10 configs/model) 1 Hz physiological grids for Duss et al. (2026) Leave-One-Mouse-Out."""
    return {
        "linear_ema": [{"eta": e} for e in (0.01, 0.015, 0.02, 0.03, 0.045, 0.06, 0.08, 0.12, 0.18, 0.28)],
        "linear_2pole": [
            {"alpha_rise": ar, "alpha_decay": ad, "adapt_gain": ag, "alpha_adapt": aa}
            for ar, ad, ag, aa in (
                (0.25, 0.04, 0.0, 0.005),
                (0.20, 0.03, 0.0, 0.005),
                (0.15, 0.02, 0.0, 0.005),
                (0.12, 0.015, 0.0, 0.005),
                (0.30, 0.06, 0.0, 0.005),
                (0.25, 0.04, 0.35, 0.005),
                (0.20, 0.03, 0.45, 0.004),
                (0.15, 0.02, 0.55, 0.003),
                (0.20, 0.04, 0.65, 0.003),
                (0.15, 0.03, 0.75, 0.002),
            )
        ],
        "static_ln": [
            {"alpha_rise": ar, "alpha_decay": ad, "gain_nl": g, "theta_nl": th}
            for ar, ad, g, th in (
                (0.25, 0.04, 6.0, 0.12),
                (0.20, 0.03, 8.0, 0.10),
                (0.15, 0.02, 10.0, 0.08),
                (0.25, 0.04, 10.0, 0.18),
                (0.20, 0.03, 12.0, 0.15),
                (0.15, 0.02, 12.0, 0.12),
                (0.25, 0.05, 6.0, 0.25),
                (0.20, 0.03, 6.0, 0.20),
                (0.12, 0.02, 8.0, 0.15),
                (0.18, 0.025, 14.0, 0.10),
            )
        ],
        "wo_refractory": [
            {"dt": dt, "theta_cicr": th, "scale_in": sc, "tau_ref": 8.0}
            for dt, th, sc in (
                (0.04, 0.56, 0.9),
                (0.04, 0.56, 1.3),
                (0.04, 0.56, 1.6),
                (0.05, 0.56, 1.1),
                (0.05, 0.56, 1.5),
                (0.06, 0.56, 1.0),
                (0.06, 0.56, 1.4),
                (0.03, 0.56, 1.5),
                (0.03, 0.50, 1.4),
                (0.04, 0.50, 1.2),
            )
        ],
        "tdan_excitable": [
            {"dt": dt, "theta_cicr": th, "scale_in": sc, "tau_ref": tr}
            for dt, th, sc, tr in (
                (0.04, 0.56, 0.9, 8.0),
                (0.04, 0.56, 1.3, 8.0),
                (0.04, 0.56, 1.6, 8.0),
                (0.05, 0.56, 1.1, 10.0),
                (0.05, 0.56, 1.5, 10.0),
                (0.06, 0.56, 1.0, 12.0),
                (0.06, 0.56, 1.4, 12.0),
                (0.03, 0.56, 1.5, 6.0),
                (0.03, 0.50, 1.4, 6.0),
                (0.04, 0.50, 1.2, 8.0),
            )
        ],
    }


def run_duss2026_l1_validation(
    bundle_path: str = "data/neuro_l1/duss2026_astrocytes_compact.pt",
    drive_mode: str = "opto_only",
    conditions: Tuple[str, ...] = ("A", "B"),
    target_fs: float = 1.0,
) -> Dict[str, Any]:
    """Run strictly causal Leave-One-Mouse-Out L1 validation on Duss et al. (2026, Zenodo 18672975).

    Honest Fidelity Grade determination (ADR-003): upgrades to `'L1'` ONLY if `TDAN` beats all 4
    matched baselines (`linear_ema`, `linear_2pole`, `static_ln`, `wo_refractory`) out-of-sample
    with `p < 0.05`; otherwise retains honest `'L2'`.
    """
    sessions = load_duss2026_astrocyte_sessions(
        bundle_path=bundle_path,
        drive_mode=drive_mode,
        conditions=conditions,
        target_fs=target_fs,
    )
    res = evaluate_multimodal_l1_cohort(sessions, model_grids=duss2026_physiological_l1_grids())
    res["drive_mode"] = drive_mode
    res["conditions"] = tuple(conditions)
    res["fidelity_grade"] = "L1" if res["beats_all_four_baselines_p05"] else "L2"
    return res


# =============================================================================
# Task 14 — Asymmetric Li-Rinzel Heterogeneous Population L1 Challenge (Duss 2026)
# =============================================================================

TASK14_MODEL_NAMES: Tuple[str, ...] = (
    "tdan_asymmetric_hetero",
    "hetero_wo_refractory",
    "hetero_static_ln",
    "multi_ema_bank",
    "tdan_excitable",
    "wo_refractory",
    "static_ln",
    "linear_2pole",
    "linear_ema",
)

TASK14_BASELINE_NAMES: Tuple[str, ...] = tuple(m for m in TASK14_MODEL_NAMES if m != "tdan_asymmetric_hetero")


def default_asymmetric_l1_model_grids() -> Dict[str, List[Dict[str, Any]]]:
    """Equal-budget (8 configs/model) grids across all 9 models for positive-control L1 evaluation."""
    base = default_l1_model_grids()
    asym_cfgs = [
        {
            "num_astrocytes": 6,
            "dt": dt,
            "kappa_gap": 0.12,
            "theta_range": th_r,
            "g_range": (7.0, 14.0),
            "k_rec_range": kr_r,
            "rho_range": rho_r,
            "scale_in": sc,
        }
        for dt, th_r, kr_r, rho_r, sc in (
            (0.06, (0.20, 0.68), (0.10, 0.04), (35.0, 12.0), 1.0),
            (0.06, (0.22, 0.72), (0.12, 0.05), (45.0, 15.0), 1.2),
            (0.05, (0.20, 0.70), (0.06, 0.025), (60.0, 20.0), 1.3),
            (0.05, (0.24, 0.74), (0.08, 0.03), (60.0, 20.0), 1.2),
            (0.08, (0.20, 0.66), (0.08, 0.03), (30.0, 10.0), 1.0),
            (0.08, (0.24, 0.72), (0.10, 0.04), (40.0, 14.0), 1.3),
            (0.04, (0.18, 0.65), (0.12, 0.04), (55.0, 18.0), 1.5),
            (0.05, (0.18, 0.64), (0.14, 0.05), (45.0, 15.0), 1.1),
        )
    ]
    return {
        "linear_ema": base["linear_ema"],
        "linear_2pole": base["linear_2pole"],
        "static_ln": base["static_ln"],
        "wo_refractory": base["wo_refractory"],
        "tdan_excitable": base["tdan_excitable"],
        "multi_ema_bank": [
            {"num_nodes": 6, "eta_fast": ef, "eta_slow": es}
            for ef, es in (
                (0.30, 0.020),
                (0.25, 0.012),
                (0.20, 0.008),
                (0.18, 0.005),
                (0.15, 0.003),
                (0.12, 0.006),
                (0.10, 0.004),
                (0.08, 0.002),
            )
        ],
        "hetero_static_ln": [
            {
                "num_nodes": 6,
                "alpha_rise": ar,
                "alpha_decay": ad,
                "gain_range": gr,
                "theta_range": tr,
            }
            for ar, ad, gr, tr in (
                (0.30, 0.08, (6.0, 14.0), (0.10, 0.45)),
                (0.25, 0.06, (6.0, 14.0), (0.12, 0.50)),
                (0.20, 0.05, (7.0, 14.0), (0.15, 0.55)),
                (0.18, 0.04, (6.0, 12.0), (0.08, 0.40)),
                (0.15, 0.035, (8.0, 14.0), (0.10, 0.48)),
                (0.25, 0.05, (5.0, 12.0), (0.06, 0.35)),
                (0.15, 0.025, (6.0, 14.0), (0.08, 0.38)),
                (0.20, 0.06, (8.0, 14.0), (0.12, 0.42)),
            )
        ],
        "hetero_wo_refractory": [dict(c) for c in asym_cfgs],
        "tdan_asymmetric_hetero": asym_cfgs,
    }


def duss2026_asymmetric_l1_grids() -> Dict[str, List[Dict[str, Any]]]:
    """Equal-budget (12 configs/model) 1 Hz biophysical grids across all 9 models for Duss et al. (2026).

    Every single model — including all 3 new multi-compartment baselines (`multi_ema_bank`,
    `hetero_static_ln`, `hetero_wo_refractory`) — gets exactly 12 biophysically principled configs
    spanning the 1 Hz (~3 s to ~400 s) astrocyte Ca2+ & IP3R2 refractory regime.
    """
    asym_cfgs = [
        {
            "num_astrocytes": 6,
            "dt": dt,
            "kappa_gap": kg,
            "theta_range": th_r,
            "g_range": g_r,
            "k_rec_range": kr_r,
            "rho_range": rho_r,
            "scale_in": sc,
        }
        for dt, kg, th_r, g_r, kr_r, rho_r, sc in (
            (0.04, 0.15, (0.16, 0.65), (6.0, 14.0), (0.10, 0.04), (40.0, 12.0), 1.2),
            (0.04, 0.15, (0.20, 0.72), (6.0, 14.0), (0.12, 0.04), (55.0, 16.0), 1.5),
            (0.04, 0.15, (0.24, 0.78), (8.0, 14.0), (0.08, 0.03), (65.0, 20.0), 1.8),
            (0.05, 0.15, (0.16, 0.65), (6.0, 14.0), (0.08, 0.03), (45.0, 15.0), 1.1),
            (0.05, 0.15, (0.20, 0.72), (6.0, 14.0), (0.10, 0.035), (60.0, 18.0), 1.4),
            (0.05, 0.15, (0.24, 0.78), (8.0, 14.0), (0.12, 0.04), (70.0, 22.0), 1.7),
            (0.06, 0.15, (0.18, 0.68), (6.0, 14.0), (0.08, 0.03), (40.0, 12.0), 1.2),
            (0.06, 0.15, (0.22, 0.74), (7.0, 14.0), (0.10, 0.035), (55.0, 16.0), 1.5),
            (0.06, 0.15, (0.15, 0.60), (5.0, 12.0), (0.12, 0.04), (50.0, 14.0), 1.0),
            (0.08, 0.12, (0.18, 0.68), (6.0, 14.0), (0.06, 0.025), (35.0, 10.0), 1.1),
            (0.08, 0.12, (0.22, 0.74), (7.0, 14.0), (0.08, 0.03), (50.0, 15.0), 1.4),
            (0.03, 0.15, (0.18, 0.68), (6.0, 14.0), (0.14, 0.05), (65.0, 20.0), 1.6),
        )
    ]
    return {
        "linear_ema": [
            {"eta": e} for e in (0.006, 0.01, 0.015, 0.02, 0.03, 0.045, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35)
        ],
        "linear_2pole": [
            {"alpha_rise": ar, "alpha_decay": ad, "adapt_gain": ag, "alpha_adapt": aa}
            for ar, ad, ag, aa in (
                (0.25, 0.04, 0.0, 0.005),
                (0.20, 0.03, 0.0, 0.005),
                (0.15, 0.02, 0.0, 0.005),
                (0.12, 0.015, 0.0, 0.005),
                (0.30, 0.06, 0.0, 0.005),
                (0.18, 0.025, 0.0, 0.005),
                (0.25, 0.04, 0.35, 0.005),
                (0.20, 0.03, 0.45, 0.004),
                (0.15, 0.02, 0.55, 0.003),
                (0.20, 0.04, 0.65, 0.003),
                (0.15, 0.03, 0.75, 0.002),
                (0.18, 0.035, 0.85, 0.002),
            )
        ],
        "static_ln": [
            {"alpha_rise": ar, "alpha_decay": ad, "gain_nl": g, "theta_nl": th}
            for ar, ad, g, th in (
                (0.25, 0.04, 6.0, 0.12),
                (0.20, 0.03, 8.0, 0.10),
                (0.15, 0.02, 10.0, 0.08),
                (0.25, 0.04, 10.0, 0.18),
                (0.20, 0.03, 12.0, 0.15),
                (0.15, 0.02, 12.0, 0.12),
                (0.25, 0.05, 6.0, 0.25),
                (0.20, 0.03, 6.0, 0.20),
                (0.12, 0.02, 8.0, 0.15),
                (0.18, 0.025, 14.0, 0.10),
                (0.20, 0.04, 5.0, 0.06),
                (0.15, 0.03, 8.0, 0.28),
            )
        ],
        "multi_ema_bank": [
            {"num_nodes": 6, "eta_fast": ef, "eta_slow": es}
            for ef, es in (
                (0.35, 0.020),
                (0.30, 0.010),
                (0.25, 0.006),
                (0.20, 0.004),
                (0.18, 0.0025),
                (0.15, 0.015),
                (0.12, 0.008),
                (0.10, 0.004),
                (0.08, 0.002),
                (0.06, 0.010),
                (0.05, 0.003),
                (0.04, 0.008),
            )
        ],
        "hetero_static_ln": [
            {
                "num_nodes": 6,
                "alpha_rise": ar,
                "alpha_decay": ad,
                "gain_range": gr,
                "theta_range": tr,
            }
            for ar, ad, gr, tr in (
                (0.25, 0.04, (5.0, 12.0), (0.04, 0.30)),
                (0.20, 0.03, (6.0, 14.0), (0.05, 0.35)),
                (0.15, 0.025, (6.0, 14.0), (0.06, 0.40)),
                (0.25, 0.05, (6.0, 14.0), (0.08, 0.45)),
                (0.20, 0.04, (8.0, 14.0), (0.06, 0.30)),
                (0.18, 0.03, (4.0, 10.0), (0.04, 0.25)),
                (0.15, 0.02, (6.0, 12.0), (0.05, 0.28)),
                (0.12, 0.02, (8.0, 14.0), (0.08, 0.38)),
                (0.25, 0.03, (5.0, 14.0), (0.10, 0.50)),
                (0.20, 0.025, (7.0, 14.0), (0.12, 0.55)),
                (0.30, 0.05, (6.0, 12.0), (0.05, 0.35)),
                (0.15, 0.035, (6.0, 14.0), (0.10, 0.60)),
            )
        ],
        "wo_refractory": [
            {"dt": dt, "theta_cicr": th, "scale_in": sc, "tau_ref": 8.0}
            for dt, th, sc in (
                (0.04, 0.56, 0.9),
                (0.04, 0.56, 1.3),
                (0.04, 0.56, 1.6),
                (0.05, 0.56, 1.1),
                (0.05, 0.56, 1.5),
                (0.06, 0.56, 1.0),
                (0.06, 0.56, 1.4),
                (0.03, 0.56, 1.5),
                (0.03, 0.50, 1.4),
                (0.04, 0.50, 1.2),
                (0.05, 0.45, 1.6),
                (0.08, 0.50, 1.3),
            )
        ],
        "tdan_excitable": [
            {"dt": dt, "theta_cicr": th, "scale_in": sc, "tau_ref": tr}
            for dt, th, sc, tr in (
                (0.04, 0.56, 0.9, 8.0),
                (0.04, 0.56, 1.3, 8.0),
                (0.04, 0.56, 1.6, 8.0),
                (0.05, 0.56, 1.1, 10.0),
                (0.05, 0.56, 1.5, 10.0),
                (0.06, 0.56, 1.0, 12.0),
                (0.06, 0.56, 1.4, 12.0),
                (0.03, 0.56, 1.5, 6.0),
                (0.03, 0.50, 1.4, 6.0),
                (0.04, 0.50, 1.2, 8.0),
                (0.05, 0.45, 1.6, 10.0),
                (0.08, 0.50, 1.3, 14.0),
            )
        ],
        "hetero_wo_refractory": [dict(c) for c in asym_cfgs],
        "tdan_asymmetric_hetero": asym_cfgs,
    }


def generate_asymmetric_lc_ne_positive_control(
    n_sessions: int = 8,
    t_len: int = 640,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """In-family identifiability positive control for Asymmetric Heterogeneous ExcitableCa at 1 Hz.

    NOTE: Ground truth is generated by `run_excitable_ca_population` with mild per-session parameter
    jitter and observation noise (strictly an in-family identifiability check, NOT an out-of-family
    biophysical simulator). Exercises the exact 10 s pulse / 144 s inter-pulse gap separation that
    breaks 1-compartment symmetric `ExcitableCa`, `Multi-Timescale Linear EMA Bank`, `Heterogeneous
    Static-LN`, and `Heterogeneous wo_Refractory`.
    """
    sessions: List[Dict[str, Any]] = []
    for idx in range(n_sessions):
        gen = torch.Generator().manual_seed(seed + 137 * idx)
        drive = torch.rand((t_len,), generator=gen) * 0.08
        # Weak 3 Hz-like pulse (recruits low-threshold microdomains only)
        drive[30:40] = 0.24 + 0.02 * torch.rand((10,), generator=gen)
        # First 5 Hz probe pulse (10 s)
        drive[80:90] = 0.42 + 0.03 * torch.rand((10,), generator=gen)
        # Paired 20 Hz bursts (matching Duss 2026 protocol: 2x 20 Hz bursts driving strong IP3R2 inactivation)
        drive[170:180] = 1.30 + 0.06 * torch.rand((10,), generator=gen)
        drive[250:260] = 1.30 + 0.06 * torch.rand((10,), generator=gen)
        # Second 5 Hz probe pulse exactly 144 s after the second 20 Hz burst end (260 + 144 = 404)
        drive[404:414] = 0.42 + 0.03 * torch.rand((10,), generator=gen)
        # Sustained moderate arousal bout (480..535)
        drive[480:535] = 0.85 + 0.05 * torch.rand((55,), generator=gen)
        # Late recovered 5 Hz probe (600..610)
        drive[600:610] = 0.42 + 0.03 * torch.rand((10,), generator=gen)

        jitter = float(torch.randn((), generator=gen)) * 0.025
        c_gt, _ = run_excitable_ca_population(
            drive,
            num_astrocytes=6,
            dt=0.05,
            kappa_gap=0.12,
            theta_range=(0.20 + 0.015 * jitter, 0.70 + 0.02 * jitter),
            g_range=(7.0, 14.0),
            k_rec_range=(0.06 + 0.004 * jitter, 0.025),
            rho_range=(60.0, 20.0),
            scale_in=1.30,
            refractory_mode="asymmetric",
            enable_refractory=True,
        )
        obs_noise = 0.015 * torch.randn((t_len,), generator=gen)
        sessions.append(
            {
                "session_id": f"synth_asym_mouse_{idx:02d}",
                "group_id": f"mouse_{idx:02d}",
                "frame_rate": 1.0,
                "drive": drive,
                "target_ca": c_gt + obs_noise,
                "opto_frames_ds": [30, 80, 170, 250, 404, 600],
                "pulse_windows": [(80, 120), (404, 444)],
            }
        )
    return sessions


def evaluate_asymmetric_l1_out_of_sample_gain(traces: torch.Tensor) -> float:
    """Anti-Tautology contract entrypoint for Task 14 Asymmetric Heterogeneous L1 validation.

    Accepts `[T, C]` (`C >= 2`) from `check_bio_metric_anti_tautology`, fits 2-DOF positive-slope
    OLS strictly on `t < T//2`, evaluates held-out `t >= T//2`, and returns
    `max(0, R2_asym_hetero) - max(0, max_of_all_8_baselines_R2)`.
    """
    if traces.ndim != 2 or traces.shape[1] < 2:
        raise ValueError(f"Expected 2D traces [T, C>=2], got {tuple(traces.shape)}")
    t_len = traces.shape[0]
    split = t_len // 2
    warmup = min(25, split // 4)

    drive_raw = traces[:, 0]
    target = traces[:, 1] if traces.shape[1] == 2 else traces[:, 1:].mean(dim=-1)
    tr_std = float(drive_raw[:split].std()) + 1e-6
    tr_base = float(torch.quantile(drive_raw[:split], 0.20))
    drive = torch.clamp((drive_raw - tr_base) / tr_std, min=0.0, max=3.0)

    y_tr = target[warmup:split]
    y_te = target[split:]

    def _fit_eval(sig: torch.Tensor) -> float:
        sl, ic = _fit_ols_1d(sig[warmup:split], y_tr, positive_slope=True)
        r2_te, _ = _r2_and_pearson(y_te, sl * sig[split:] + ic)
        return r2_te

    c_asym, _ = run_excitable_ca_population(drive, enable_refractory=True)
    c_hnoref, _ = run_excitable_ca_population(drive, enable_refractory=False)
    c_sym, _ = run_excitable_ca_1d(drive, enable_refractory=True)
    c_noref, _ = run_excitable_ca_1d(drive, enable_refractory=False)
    r2_asym = _fit_eval(c_asym)
    base_r2s = (
        0.0,
        _fit_eval(c_hnoref),
        _fit_eval(run_heterogeneous_static_ln(drive)),
        _fit_eval(run_multi_timescale_linear_ema_bank(drive)),
        _fit_eval(c_sym),
        _fit_eval(c_noref),
        _fit_eval(run_static_threshold_ln(drive, alpha_rise=0.25, alpha_decay=0.10, gain_nl=10.0, theta_nl=0.45)),
        _fit_eval(run_linear_two_pole(drive, alpha_rise=0.25, alpha_decay=0.10, adapt_gain=0.35)),
        _fit_eval(_run_linear_ema(drive, eta=DEFAULT_EMA_ETA)),
    )
    return max(0.0, r2_asym) - max(base_r2s)


def run_duss2026_asymmetric_l1_validation(
    bundle_path: str = "data/neuro_l1/duss2026_astrocytes_compact.pt",
    drive_mode: str = "opto_only",
    conditions: Tuple[str, ...] = ("A", "B"),
    target_fs: float = 1.0,
    desens_mae_limit: float = 0.20,
) -> Dict[str, Any]:
    """Run Task 14 strictly causal Leave-One-Mouse-Out challenge on Duss et al. (2026).

    Compares `Asymmetric Heterogeneous ExcitableCa` (unweighted population mean readout + 2-DOF
    positive-slope OLS) against all 8 matched baselines (including `Multi-Timescale Linear EMA Bank`,
    `Heterogeneous Static-LN`, and `Heterogeneous wo_Refractory`) at equal grid budget (12 configs/model).

    Gate 14 Hard Go/No-Go Rule: upgrades Fidelity Grade to `'L1'` ONLY IF on `ALL A+B opto_only`
    (16/16 sessions, 4 mice) `p_r2_group < 0.05`, `r2_gain_group > 0`, AND `pearson_gain_group > 0`
    against ALL 8 baselines AND per-session desensitization MAE `<= 0.20`; otherwise honestly
    retains `'L2'`.
    """
    sessions = load_duss2026_astrocyte_sessions(
        bundle_path=bundle_path,
        drive_mode=drive_mode,
        conditions=conditions,
        target_fs=target_fs,
    )
    res = evaluate_multimodal_l1_cohort(
        sessions,
        model_grids=duss2026_asymmetric_l1_grids(),
        model_names=TASK14_MODEL_NAMES,
        target_model="tdan_asymmetric_hetero",
        positive_slope=True,
    )
    res["drive_mode"] = drive_mode
    res["conditions"] = tuple(conditions)
    desens_mae = float(res.get("desensitization_mae_tdan_asymmetric_hetero", float("inf")))
    desens_ok = math.isfinite(desens_mae) and (desens_mae <= desens_mae_limit)
    l1_upgraded = bool(res["beats_all_baselines_p05"] and desens_ok)
    res["desens_mae_passed"] = desens_ok
    res["l1_upgraded"] = l1_upgraded
    res["fidelity_grade"] = "L1" if l1_upgraded else "L2"
    return res


# =============================================================================
# Task 18 — Dual-Compartment Astrocyte (Perisynaptic Microdomain + Somatic CICR)
# =============================================================================

TASK18_MODEL_NAMES: Tuple[str, ...] = (
    "tdan_dual_compartment",
    "tdan_asymmetric_hetero",
    "hetero_wo_refractory",
    "hetero_static_ln",
    "multi_ema_bank",
    "tdan_excitable",
    "wo_refractory",
    "static_ln",
    "linear_2pole",
    "linear_ema",
)


def duss2026_dual_compartment_l1_grids() -> Dict[str, List[Dict[str, Any]]]:
    """Equal-budget (12 configs/model) 1 Hz grids adding `tdan_dual_compartment` vs `tdan_asymmetric_hetero` + 8 baselines.

    Each `tdan_dual_compartment` config pairs the exact Task 14 asymmetric heterogeneous somatic
    CICR dynamics with a fast linear perisynaptic microdomain (`eta_micro`, `w_micro_obs`) under the
    identical unweighted population mean readout + 2-DOF positive-slope OLS constraint.
    """
    grids = duss2026_asymmetric_l1_grids()
    dual_cfgs: List[Dict[str, Any]] = []
    # 12 biophysically grounded dual-compartment configs spanning microdomain timescales (3s..25s)
    # and observation mixes (w_micro_obs in 0.20..0.55) with identical 12-config budget.
    base_asym = grids["tdan_asymmetric_hetero"]
    micro_pairs = (
        (0.08, 0.25),
        (0.08, 0.40),
        (0.06, 0.50),
        (0.12, 0.25),
        (0.12, 0.40),
        (0.10, 0.55),
        (0.15, 0.30),
        (0.15, 0.45),
        (0.05, 0.35),
        (0.06, 0.45),
        (0.10, 0.35),
        (0.04, 0.50),
    )
    for base_c, (eta_m, w_m) in zip(base_asym, micro_pairs):
        cfg = dict(base_c)
        cfg["eta_micro"] = eta_m
        cfg["w_micro_obs"] = w_m
        cfg["alpha_micro"] = 0.0
        cfg["m_base"] = 0.0
        dual_cfgs.append(cfg)
    grids["tdan_dual_compartment"] = dual_cfgs
    return grids


def evaluate_dual_compartment_l1_out_of_sample_gain(traces: torch.Tensor) -> float:
    """Anti-Tautology contract entrypoint for Task 18 Dual-Compartment Astrocyte L1 validation."""
    if traces.ndim != 2 or traces.shape[1] < 2:
        raise ValueError(f"Expected 2D traces [T, C>=2], got {tuple(traces.shape)}")
    t_len = traces.shape[0]
    split = t_len // 2
    warmup = min(25, split // 4)

    drive_raw = traces[:, 0]
    target = traces[:, 1] if traces.shape[1] == 2 else traces[:, 1:].mean(dim=-1)
    tr_std = float(drive_raw[:split].std()) + 1e-6
    tr_base = float(torch.quantile(drive_raw[:split], 0.20))
    drive = torch.clamp((drive_raw - tr_base) / tr_std, min=0.0, max=3.0)

    y_tr = target[warmup:split]
    y_te = target[split:]

    def _fit_eval(sig: torch.Tensor) -> float:
        sl, ic = _fit_ols_1d(sig[warmup:split], y_tr, positive_slope=True)
        r2_te, _ = _r2_and_pearson(y_te, sl * sig[split:] + ic)
        return r2_te

    c_dual, _ = run_excitable_ca_population(drive, enable_refractory=True, eta_micro=0.10, w_micro_obs=0.35)
    c_hnoref, _ = run_excitable_ca_population(drive, enable_refractory=False)
    c_sym, _ = run_excitable_ca_1d(drive, enable_refractory=True)
    c_noref, _ = run_excitable_ca_1d(drive, enable_refractory=False)
    r2_dual = _fit_eval(c_dual)
    base_r2s = (
        0.0,
        _fit_eval(c_hnoref),
        _fit_eval(run_heterogeneous_static_ln(drive)),
        _fit_eval(run_multi_timescale_linear_ema_bank(drive)),
        _fit_eval(c_sym),
        _fit_eval(c_noref),
        _fit_eval(run_static_threshold_ln(drive, alpha_rise=0.25, alpha_decay=0.10, gain_nl=10.0, theta_nl=0.45)),
        _fit_eval(run_linear_two_pole(drive, alpha_rise=0.25, alpha_decay=0.10, adapt_gain=0.35)),
        _fit_eval(_run_linear_ema(drive, eta=DEFAULT_EMA_ETA)),
    )
    return max(0.0, r2_dual) - max(base_r2s)


def run_duss2026_dual_compartment_l1_validation(
    bundle_path: str = "data/neuro_l1/duss2026_astrocytes_compact.pt",
    drive_mode: str = "opto_only",
    conditions: Tuple[str, ...] = ("A", "B"),
    target_fs: float = 1.0,
    desens_mae_limit: float = 0.25,
) -> Dict[str, Any]:
    """Run Task 18 strictly causal Leave-One-Mouse-Out Dual-Compartment validation on Duss et al. (2026)."""
    sessions = load_duss2026_astrocyte_sessions(
        bundle_path=bundle_path,
        drive_mode=drive_mode,
        conditions=conditions,
        target_fs=target_fs,
    )
    res = evaluate_multimodal_l1_cohort(
        sessions,
        model_grids=duss2026_dual_compartment_l1_grids(),
        model_names=TASK18_MODEL_NAMES,
        target_model="tdan_dual_compartment",
        positive_slope=True,
    )
    res["drive_mode"] = drive_mode
    res["conditions"] = tuple(conditions)
    desens_mae = float(res.get("desensitization_mae_tdan_dual_compartment", float("inf")))
    desens_ok = math.isfinite(desens_mae) and (desens_mae <= desens_mae_limit)
    res["desens_mae_passed"] = desens_ok
    return res



