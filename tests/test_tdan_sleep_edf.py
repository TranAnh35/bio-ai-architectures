"""Task 11 — Unit, Causality, Parity & End-to-End Tests for Whole-Night Streaming Sleep-EDF (`sleep-edfx`).

CI-always tests (zero external files or libraries required):
  1. Pure-Python binary EDF PSG + EDF+ TAL Hypnogram round-trip, R&K 3+4 -> N3 merge, Movement/? drop,
     strict `+-30 min` (`+-60` epochs) in-bed trimming, and exact intra-epoch causality (`atol=0.0`).
  2. Exact `float64` differential verification (`atol <= 1e-12`) of the fair 2-timescale Linear EMA
     (`dual_bank` and `bandpass` modes) and 1-var backward compatibility.
  3. Strict `<= 5%` parameter parity, zero-autograd enforcement (`TDAN_Ecosystem` & `EPropRSNN`),
     zero test-normalization leakage, synthetic 12-model end-to-end streaming benchmark, and
     analytical `O(1)` vs `O(T)` VRAM-vs-horizon scaling audit.

Local real-data tests (automatically skipped on CI when `data/sleep_edf/` is absent):
  4. Real Sleep-EDF-20 (`SC400..SC419`, 39 whole nights) manifest & in-bed Wake-trimming audit.
  5. Isolated CUDA VRAM-vs-horizon scaling audit on RTX 3050 (`O(1)` TDAN vs `O(T)` SmallGRU).
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest
import torch

from src.tdan.baselines import build_matched_sleep_baselines
from src.tdan.network import LinearEMAAstrocyte, TDANNet
from src.tdan.sleep_staging import (
    SLEEP_STAGES,
    annotations_to_epoch_labels,
    build_synthetic_edf_pair,
    extract_sleep_epoch_features,
    load_sleep_edf_cohort,
    measure_sleep_vram_vs_horizon,
    parse_edf_header,
    read_edf_hypnogram_annotations,
    read_edf_signals,
    run_sleep_edf_benchmark,
    trim_in_bed_epochs,
)

REAL_SLEEP_DIR = Path(__file__).resolve().parent.parent / "data" / "sleep_edf"
HAS_REAL_SLEEP = (REAL_SLEEP_DIR / "sleep_edf_manifest.csv").is_file()


def test_pure_python_edf_roundtrip_causality_and_in_bed_trimming() -> None:
    # 90 pre-bed Wake + 120 sleep (N1/N2/N3/REM + 1 Movement/Unknown) + 90 post-wake Wake = 300 epochs
    stages = [0] * 90 + [1] * 15 + [2] * 40 + [3] * 30 + [4] * 30 + [9] * 5 + [0] * 90
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_path = Path(tmp_str)
        psg_p = tmp_path / "SYN01-PSG.edf"
        hyp_p = tmp_path / "SYN01-Hypnogram.edf"
        build_synthetic_edf_pair(psg_p, hyp_p, stage_sequence=stages, fs=100, epoch_sec=30, seed=7)

        hdr = parse_edf_header(psg_p)
        assert hdr.num_records == 300
        assert hdr.num_signals == 3
        assert hdr.record_duration_sec == 30.0

        sig, fs = read_edf_signals(psg_p)
        assert fs == 100.0
        assert tuple(sig.shape) == (3, 300 * 3000)
        assert torch.isfinite(sig).all()

        events = read_edf_hypnogram_annotations(hyp_p)
        labels = annotations_to_epoch_labels(events, num_psg_epochs=300, epoch_sec=30.0)
        # Also verify R&K Stage 4 merges into N3 (class 3)
        merged_test = annotations_to_epoch_labels([(0.0, 60.0, "Sleep stage 4")], num_psg_epochs=2, epoch_sec=30.0)
        assert torch.equal(merged_test, torch.tensor([3, 3], dtype=torch.long))
        # Movement/Unknown epochs marked -1
        assert int((labels == -1).sum()) == 5

        # Strict +-30 min (+-60 epochs) trimming around first sleep (ep 90) and last sleep (ep 204):
        # Keeps [30 .. 264] = 235 epochs minus 5 unknown epochs = 230 epochs (drops 65 daytime Wake!)
        keep_idx = trim_in_bed_epochs(labels, pad_epochs=60)
        assert int(keep_idx[0]) == 30
        assert int(keep_idx[-1]) == 264
        assert int(keep_idx.shape[0]) == 230
        assert int((labels[keep_idx] < 0).sum()) == 0

        # Strictly causal single-epoch features: mutating future epoch 5 produces exact 0.0 diff on epochs 0..4
        feats_a = extract_sleep_epoch_features(sig, fs=fs, epoch_sec=30.0, epoch_indices=keep_idx[:10])
        sig_mut = sig.clone()
        ep5_start = int(keep_idx[5]) * 3000
        sig_mut[:, ep5_start : ep5_start + 3000] *= 2.5
        feats_b = extract_sleep_epoch_features(sig_mut, fs=fs, epoch_sec=30.0, epoch_indices=keep_idx[:10])
        assert tuple(feats_a.shape) == (10, 48)
        assert torch.isfinite(feats_a).all()
        assert float((feats_a[:5] - feats_b[:5]).abs().max()) == 0.0
        assert float((feats_a[5] - feats_b[5]).abs().max()) > 0.1


def test_two_timescale_linear_ema_differential_float64() -> None:
    torch.manual_seed(11)
    n_a = 6
    eta_f, eta_s, k_lin, alpha = 0.25, 0.025, 0.04, 0.65
    u_seq = torch.rand((25, 2, n_a), dtype=torch.float64) * 0.8

    for mode in ("dual_bank", "bandpass"):
        mod = LinearEMAAstrocyte(
            num_astrocytes=n_a,
            topology="ring",
            eta=eta_f,
            c_base=0.12,
            kappa_gap_linear=k_lin,
            ema_eta_slow=eta_s,
            ema_two_scale_mode=mode,
            ema_adapt_alpha=alpha,
        ).to(dtype=torch.float64)
        mod.reset_state(batch_size=2, dtype=torch.float64)

        cf = torch.zeros((2, n_a), dtype=torch.float64)
        cs = torch.zeros((2, n_a), dtype=torch.float64)
        lap = mod.laplacian.to(dtype=torch.float64)
        slow_mask = (torch.arange(n_a) % 2) == 1

        max_err = 0.0
        for t in range(25):
            st = mod.step(u_seq[t])
            cf_ref = torch.clamp((1.0 - eta_f) * cf + eta_f * u_seq[t] - k_lin * (cf @ lap.t()), 0.0, 1.0)
            cs_ref = torch.clamp((1.0 - eta_s) * cs + eta_s * u_seq[t] - k_lin * (cs @ lap.t()), 0.0, 1.0)
            cf, cs = cf_ref, cs_ref
            if mode == "dual_bank":
                c_ref = torch.where(slow_mask.unsqueeze(0), cs, cf)
            else:
                c_ref = torch.clamp(cf - alpha * cs, 0.0, 1.0)
            max_err = max(max_err, float((st.c - c_ref).abs().max()))
        assert max_err <= 1e-12, f"2-timescale Linear EMA ({mode}) float64 mismatch: {max_err}"


def test_sleep_synthetic_cohort_parity_zero_leakage_and_e2e() -> None:
    # Build 4 train nights (2 subjects) + 2 test nights (1 subject), strictly subject-disjoint
    manifest_rows = []
    specs = [
        ("train", "SUB0", "SUB01", 101),
        ("train", "SUB0", "SUB02", 102),
        ("train", "SUB1", "SUB11", 103),
        ("train", "SUB1", "SUB12", 104),
        ("test", "SUB2", "SUB21", 201),
        ("test", "SUB2", "SUB22", 202),
    ]
    cycle = [0] * 10 + [1] * 8 + [2] * 20 + [3] * 14 + [2] * 12 + [4] * 16
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_path = Path(tmp_str)
        for split, sub, nid, seed in specs:
            psg_rel = f"cassette/{nid}-PSG.edf"
            hyp_rel = f"cassette/{nid}-Hypnogram.edf"
            build_synthetic_edf_pair(
                tmp_path / psg_rel, tmp_path / hyp_rel, stage_sequence=cycle, fs=100, epoch_sec=30, seed=seed
            )
            manifest_rows.append(
                {
                    "split": split,
                    "subject_id": sub,
                    "night_id": nid,
                    "night_num": nid[-1],
                    "psg_relpath": psg_rel,
                    "hyp_relpath": hyp_rel,
                    "psg_bytes": "0",
                    "hyp_bytes": "0",
                }
            )

        manifest_path = tmp_path / "sleep_edf_manifest.csv"
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)

        cohort = load_sleep_edf_cohort(tmp_path, pad_epochs=10, use_cache=False)
    assert cohort["subject_overlap"] == 0
    assert cohort["n_train_nights"] == 4 and cohort["n_test_nights"] == 2
    assert cohort["d_in"] == 48

    # Parameter parity check (<= 5%) + zero-autograd verification
    tdan = TDANNet(
        dims=[48, 24, 5],
        num_branches=4,
        branch_fan_in=[16, 16],
        num_astrocytes=6,
        topology="ring",
        num_monotone_branches=3,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    )
    target_p = tdan.count_learnable_params()
    baselines = build_matched_sleep_baselines(d_in=48, n_classes=5, target_params=target_p, seed=0)
    for b_name, mdl in baselines.items():
        diff_ratio = abs(mdl.count_learnable_params() - target_p) / float(target_p)
        assert diff_ratio <= 0.05, f"{b_name} exceeds 5% param parity: {diff_ratio:.3%}"

    # Verify EPropRSNN zero-autograd and SmallGRU TBPTT gradient flow
    ep = baselines["EPropRSNN"]
    ep.reset_state(batch_size=2)
    ep.learn_step_masked(torch.randn(2, 48), torch.tensor([0, 2]), valid_mask=torch.tensor([True, True]))
    assert all(p.grad is None for p in ep.parameters())

    gru = baselines["SmallGRU_T64"]
    _, h_c = gru.learn_tbptt_chunk(torch.randn(2, 8, 48), torch.randint(0, 5, (2, 8)))
    assert h_c.requires_grad is False
    assert any(p.grad is not None for p in gru.parameters())

    # Full 12-model 1-seed end-to-end synthetic run on CPU
    res = run_sleep_edf_benchmark(
        cohort=cohort,
        seeds=(0,),
        hidden_dim=24,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(16, 16),
        num_astrocytes=6,
        num_epochs=1,
        batch_nights=2,
        film_chunk_len=16,
        device="cpu",
        include_vram_curve=True,
    )
    assert res["subject_overlap"] == 0
    assert res["config"]["frozen_weight_eval_zero_labels"] is True
    assert res["config"]["masked_megf10_observation"] is True
    assert res["config"]["masked_stateful_hidden_rank_audit"] is True
    assert res["config"]["matched_weight_ema_wo_eval_ca_control"] is True
    assert len(res["summary"]) == 14
    assert "TDAN_EMA_wo_EvalCa" in res["summary"]
    assert "SmallGRU_T128_4e3" in res["summary"]
    assert res["summary"]["TDAN_EMA_wo_EvalCa"]["eval_ca_telemetry"]["psi_mean"] == 0.0
    for m_name, s in res["summary"].items():
        assert 0.0 <= s["macro_f1"] <= 1.0, f"Invalid Macro-F1 for {m_name}"
        assert set(s["per_class_f1"].keys()) == set(SLEEP_STAGES)
    assert "eval_ca_telemetry" in res["summary"]["TDAN_Ecosystem"]
    # Verify 2-timescale Linear EMA memory_audit accounts for extra ca_fast state + slow_mask
    assert res["resources"]["TDAN_wo_ExcitableCa"]["train_total_kb"] > res["resources"]["TDAN_Ecosystem"]["train_total_kb"]
    # Analytical O(1) vs O(T) VRAM scaling check
    vc = res["vram_vs_horizon"]["curve"]
    td_kbs = [pt["audit_train_kb"] for pt in vc["TDAN_Ecosystem"]]
    ep_kbs = [pt["audit_train_kb"] for pt in vc["EPropRSNN"]]
    gr_kbs = [pt["audit_train_kb"] for pt in vc["SmallGRU"]]
    assert max(td_kbs) == min(td_kbs), "TDAN analytical VRAM must be strictly O(1) in horizon T"
    assert max(ep_kbs) == min(ep_kbs), "EPropRSNN analytical VRAM must be strictly O(1) in horizon T"
    assert gr_kbs[-1] > gr_kbs[0] * 3.0, "SmallGRU analytical VRAM must grow strictly O(T)"


@pytest.mark.skipif(not HAS_REAL_SLEEP, reason="Real Sleep-EDF-20 dataset not present on CI")
def test_real_sleep_edf_cohort_integrity_and_in_bed_trimming() -> None:
    cohort = load_sleep_edf_cohort(REAL_SLEEP_DIR, pad_epochs=60, use_cache=True)
    assert cohort["subject_overlap"] == 0
    assert cohort["n_train_nights"] + cohort["n_test_nights"] >= 20
    assert cohort["n_train_epochs"] + cohort["n_test_epochs"] >= 25000
    assert cohort["d_in"] == 48

    # Confirm strict in-bed +-30 min trimming prevented >65% daytime Wake inflation
    for split_key in ("train_class_counts", "test_class_counts"):
        counts = cohort[split_key]
        tot = sum(counts.values())
        wake_frac = counts["W"] / float(tot)
        assert wake_frac < 0.40, f"{split_key} Wake fraction too high ({wake_frac:.2%}); check +-30m trimming!"
        for stg in SLEEP_STAGES:
            assert counts[stg] > 200, f"Class {stg} severely underrepresented in {split_key}: {counts[stg]}"


@pytest.mark.skipif(
    not (HAS_REAL_SLEEP and torch.cuda.is_available()),
    reason="Real Sleep-EDF-20 CUDA VRAM-vs-horizon test requires local GPU + dataset",
)
def test_real_sleep_edf_cuda_vram_vs_horizon_isolation() -> None:
    vc = measure_sleep_vram_vs_horizon(
        d_in=48,
        n_classes=5,
        hidden_dim=48,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 32),
        batch_size=14,
        horizons=(16, 64, 128, 256),
        device="cuda",
        seed=0,
    )
    td_mb = [pt["delta_peak_vram_mb"] for pt in vc["curve"]["TDAN_Ecosystem"]]
    gr_mb = [pt["delta_peak_vram_mb"] for pt in vc["curve"]["SmallGRU"]]
    # TDAN GPU VRAM stays flat O(1) across 16x horizon jump while SmallGRU grows substantially
    assert max(td_mb) - min(td_mb) < 1.5, f"TDAN CUDA VRAM drifted with T: {td_mb}"
    assert gr_mb[-1] > gr_mb[0] * 2.0, f"SmallGRU CUDA VRAM failed to scale with T: {gr_mb}"
