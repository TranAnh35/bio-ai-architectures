"""Task 20 Unit & Leakage-Guard Verification Suite (`SHD` ~109k & `CHB-MIT` ~205k Arenas).

Verifies before launching 5-seed Colab Pro T4 runs:
1. SHD causal spike binning, speaker-disjoint train/val split (`speaker_overlap == 0`), and `<= 5%`
   parameter parity across all 6 models around `~109k` params.
2. CHB-MIT `chbXX-summary.txt` parser (both single- and multi-seizure formats), strictly causal
   1-second physiological feature extraction (future perturbations yield exact `0.0` past drift),
   exact binary `AUROC / AUPRC / Event F1 / FAR/h` metrics, `subject_overlap == 0`, and `<= 5%`
   parameter parity across all 6 models around `~205k` params.
3. End-to-end synthetic smoke execution of both `scripts/run_task20_shd.py` and
   `scripts/run_task20_chbmit.py` verifying `best_weights/`, `manifest.json`, `summary.md`,
   `telemetry.jsonl`, and `--resume` checkpoint skip behavior.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import torch

from scripts import run_task20_chbmit, run_task20_shd
from src.tdan.baselines.scaled_models import build_matched_scaled_baselines
from src.tdan.chbmit_benchmark import (
    CHBMIT_FEATURE_DIM,
    build_chbmit_tdan_variants,
    build_seizure_labels,
    compute_binary_auroc_auprc,
    compute_seizure_event_metrics,
    extract_causal_1s_eeg_features,
    parse_chbmit_summary,
    select_chbmit_patient_files,
)
from src.tdan.shd_benchmark import (
    SHD_NUM_CHANNELS,
    SHD_NUM_CLASSES,
    bin_shd_sample_spikes,
    build_shd_tdan_variants,
    split_shd_train_val_by_speaker,
)


def test_shd_binning_speaker_disjoint_split_and_parameter_parity() -> None:
    # 1. Causal spike binning preserves bounds and sparsity
    grid = bin_shd_sample_spikes([0.05, 0.05, 0.50, 1.50], [10, 10, 699, 10], num_steps=50)
    assert grid.shape == (50, SHD_NUM_CHANNELS)
    assert float(grid[2, 10]) > 0.70  # tanh(2 * 0.5) = tanh(1) ~ 0.7616
    assert float(grid[25, 699]) > 0.40  # tanh(0.5) ~ 0.4621
    assert float((grid == 0.0).float().mean()) > 0.99

    # 2. Speaker-disjoint train/val split guarantees zero speaker overlap
    speakers = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    tr_idx, va_idx, tr_spks, va_spks = split_shd_train_val_by_speaker(speakers, num_val_speakers=2)
    assert set(tr_spks).isdisjoint(set(va_spks))
    assert len(tr_idx) == 8 and len(va_idx) == 4

    # 3. Strict <= 5% parameter parity across all 6 SHD models around ~109k params
    tdan_vars = build_shd_tdan_variants(seed=0)
    target_p = tdan_vars["TDANCore_Full"].count_learnable_params()
    assert 100_000 <= target_p <= 120_000
    baselines = build_matched_scaled_baselines(SHD_NUM_CHANNELS, SHD_NUM_CLASSES, target_p, seed=0)
    all_models = {**tdan_vars, **baselines}
    for name, mod in all_models.items():
        n_p = int(mod.count_learnable_params())  # type: ignore[operator]
        rel = abs(n_p - target_p) / float(target_p)
        assert rel <= 0.05, f"SHD parameter mismatch for {name}: {n_p} vs {target_p} ({rel*100:.2f}%)"


def test_chbmit_summary_parser_causality_metrics_and_parameter_parity() -> None:
    sample_summary = """
File Name: chb01_01.edf
File Start Time: 11:42:54
File End Time: 12:42:54
Number of Seizures in File: 0

File Name: chb01_03.edf
File Start Time: 13:43:04
File End Time: 14:43:04
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb01_21.edf
File Start Time: 07:33:46
File End Time: 08:33:46
Number of Seizures in File: 2
Seizure 1 Start Time: 327 seconds
Seizure 1 End Time: 420 seconds
Seizure 2 Start Time: 1862 seconds
Seizure 2 End Time: 1963 seconds
"""
    specs = parse_chbmit_summary(sample_summary, patient="chb01")
    assert len(specs) == 3
    assert specs[0].seizures == ()
    assert specs[1].seizures == ((2996, 3036),)
    assert specs[2].seizures == ((327, 420), (1862, 1963))
    chosen = select_chbmit_patient_files(specs, max_seizure_files=2, bg_files=1)
    assert len(chosen) == 3

    # Strict causality of 1-second EEG features: perturbing t >= 5s must cause EXACT 0.0 change for t < 5s
    gen = torch.Generator().manual_seed(5)
    sig_a = torch.randn((18, 10 * 256), generator=gen)
    sig_b = sig_a.clone()
    sig_b[:, 5 * 256 :] = sig_b[:, 5 * 256 :] * 5.0 + 3.0
    fa = extract_causal_1s_eeg_features(sig_a, fs=256.0)
    fb = extract_causal_1s_eeg_features(sig_b, fs=256.0)
    assert fa.shape == (10, CHBMIT_FEATURE_DIM)
    assert float((fa[:5] - fb[:5]).abs().max()) == 0.0
    assert float((fa[5:] - fb[5:]).abs().max()) > 0.1

    # Exact tie-aware AUROC / AUPRC / Event F1 / FAR/h on synthetic seizure trace
    y = build_seizure_labels(3600, [(1000, 1040), (2500, 2550)])
    # Constant predictor MUST yield exact AUROC == 0.5 (verifies tie-aware grouping)
    auroc_const, _ = compute_binary_auroc_auprc(y, torch.full((3600,), 0.5))
    assert abs(auroc_const - 0.5) < 1e-12

    scores = torch.full((3600,), 0.05)
    scores[1005:1035] = 0.92  # detects event 1 (30/40s)
    scores[2510:2540] = 0.88  # detects event 2 (30/50s)
    scores[300:310] = 0.85  # 1 false alarm (10s)
    auroc, auprc = compute_binary_auroc_auprc(y, scores)
    # 60/90 positives strictly above all negatives + 30/90 tied with 3500/3510 negatives -> ~0.833
    assert 0.82 < auroc < 0.85 and auprc > 0.65
    ev_m = compute_seizure_event_metrics([y], [scores], threshold=0.5)
    assert ev_m["detected_events"] == 2.0
    assert ev_m["false_alarms"] == 1.0
    assert ev_m["far_per_hour"] == 1.0
    assert abs(ev_m["event_f1"] - (2.0 * 1.0 * (2.0 / 3.0) / (1.0 + 2.0 / 3.0))) < 1e-6

    # Strict <= 5% parameter parity across all 6 CHB-MIT models around ~205k params
    tdan_vars = build_chbmit_tdan_variants(d_in=CHBMIT_FEATURE_DIM, seed=0)
    target_p = tdan_vars["TDANCore_Full"].count_learnable_params()
    assert 195_000 <= target_p <= 220_000
    baselines = build_matched_scaled_baselines(CHBMIT_FEATURE_DIM, 2, target_p, seed=0)
    for name, mod in {**tdan_vars, **baselines}.items():
        n_p = int(mod.count_learnable_params())  # type: ignore[operator]
        rel = abs(n_p - target_p) / float(target_p)
        assert rel <= 0.05, f"CHB-MIT parameter mismatch for {name}: {n_p} vs {target_p} ({rel*100:.2f}%)"


def test_task20_shd_and_chbmit_scripts_synthetic_e2e_and_resume() -> None:
    cache_root = Path(__file__).resolve().parent.parent / ".pytest_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="task20_e2e_", dir=str(cache_root)))
    try:
        shd_dir = tmp_dir / "shd_run"
        rc1 = run_task20_shd.main(
            ["--synthetic", "--seeds", "0", "--epochs", "1", "--batch_size", "32", "--out_dir", str(shd_dir)]
        )
        assert rc1 == 0
        assert (shd_dir / "manifest.json").is_file()
        assert (shd_dir / "summary.md").is_file()
        assert (shd_dir / "telemetry.jsonl").is_file()
        assert (shd_dir / "best_weights" / "TDANCore_Full_seed0_best.pt").is_file()
        assert (shd_dir / "best_weights" / "TDANCore_Full_seed0_best_meta.json").is_file()
        man_shd = json.loads((shd_dir / "manifest.json").read_text(encoding="utf-8"))
        assert man_shd["dataset_audit"]["speaker_overlap_train_val"] == 0
        assert "TDANCore_wo_EvalCa" in man_shd["summary"]

        # Resume must succeed cleanly without duplicating seed 0
        rc1_res = run_task20_shd.main(
            ["--synthetic", "--seeds", "0", "--epochs", "1", "--batch_size", "32", "--out_dir", str(shd_dir), "--resume"]
        )
        assert rc1_res == 0
        man_shd_res = json.loads((shd_dir / "manifest.json").read_text(encoding="utf-8"))
        assert len(man_shd_res["per_model_runs"]["TDANCore_Full"]) == 1

        chb_dir = tmp_dir / "chb_run"
        rc2 = run_task20_chbmit.main(["--synthetic", "--seeds", "0", "--epochs", "1", "--out_dir", str(chb_dir)])
        assert rc2 == 0
        assert (chb_dir / "manifest.json").is_file()
        assert (chb_dir / "summary.md").is_file()
        assert (chb_dir / "best_weights" / "TDANCore_Full_seed0_best.pt").is_file()
        man_chb = json.loads((chb_dir / "manifest.json").read_text(encoding="utf-8"))
        assert man_chb["cohort_audit"]["subject_overlap"] == 0
        assert len(man_chb["vram_horizon_curve"]) == 3
        assert "TDANCore_wo_EvalCa" in man_chb["summary"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
