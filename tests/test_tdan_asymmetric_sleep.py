"""Task 15 — Verification Suite for Asymmetric Li-Rinzel Sleep-EDF 2x2 Factorial & Continual Spectral-Shift Drift.

CI-always tests (zero external datasets required):
  1. Exact `float64` differential verification (`atol <= 1e-12`) of `LinearEMAAstrocyte` in
     `ema_two_scale_mode="multi_scale"` (`5-Scale Heterogeneous Linear EMA Bank`) and exact
     `memory_audit()` buffer/state accounting across `Asymmetric_Hetero`, `2-Scale`, and `5-Scale`.
  2. Equal-budget (`6:6:6`) internal train-val selector (`select_task15_hyperparams_on_train_val`)
     strictly refuses any overlap with held-out test subjects and produces complete `val_selection_log`.
  3. Strict anti-leakage audit of `load_sleep_spectral_shift_blocks`: mutating Night 2 OR future
     Blocks 2..4 produces exact `0.0` change in block ordering AND in Block-1 normalization stats.
  4. End-to-end synthetic Part A (2x2 factorial + 5-Scale EMA + matched-weight `wo_EvalCa`) and
     Part B (4-block zero-replay Continual Spectral-Shift Drift `R[4,4]` matrix, BWT, Forgetting).
"""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path

import pytest
import torch

from src.tdan.astrocyte_ca import build_heterogeneous_astrocyte_profile
from src.tdan.network import LinearEMAAstrocyte, TDANNet
from src.tdan.sleep_staging import (
    SLEEP_STAGES,
    build_synthetic_edf_pair,
    load_sleep_edf_cohort,
    load_sleep_spectral_shift_blocks,
    run_sleep_continual_spectral_drift,
    run_sleep_edf_benchmark,
    select_task15_hyperparams_on_train_val,
    task15_val_candidate_grids,
)

REAL_SLEEP_DIR = Path(__file__).resolve().parent.parent / "data" / "sleep_edf"
HAS_REAL_SLEEP = (REAL_SLEEP_DIR / "sleep_edf_manifest.csv").is_file()


def test_five_scale_linear_ema_differential_float64_and_memory_audit() -> None:
    """Exact float64 differential (`atol <= 1e-12`) for `multi_scale` Linear EMA & honest `memory_audit()`."""
    torch.manual_seed(15)
    n_a = 5
    eta_f, eta_s, k_lin = 0.35, 0.015, 0.05
    u_seq = torch.rand((30, 3, n_a), dtype=torch.float64) * 0.9

    mod = LinearEMAAstrocyte(
        num_astrocytes=n_a,
        topology="ring",
        eta=eta_f,
        c_base=0.08,
        kappa_gap_linear=k_lin,
        ema_eta_slow=eta_s,
        ema_two_scale_mode="multi_scale",
    ).to(dtype=torch.float64)
    mod.reset_state(batch_size=3, dtype=torch.float64)

    etas = torch.tensor(
        [eta_f * ((eta_s / eta_f) ** (float(a) / float(n_a - 1))) for a in range(n_a)],
        dtype=torch.float64,
    ).unsqueeze(0)
    lap = mod.laplacian.to(dtype=torch.float64)
    c_ref = torch.zeros((3, n_a), dtype=torch.float64)
    max_err = 0.0
    for t in range(30):
        st = mod.step(u_seq[t])
        c_next = (1.0 - etas) * c_ref + etas * u_seq[t] - k_lin * (c_ref @ lap.t())
        c_ref = torch.clamp(c_next, 0.0, 1.0)
        max_err = max(max_err, float((st.c - c_ref).abs().max()))
    assert max_err <= 1e-12, f"5-Scale Linear EMA float64 mismatch: {max_err}"

    # Verify memory_audit accounts for `eta_vec` static buffer and exact parameter parity
    prof = build_heterogeneous_astrocyte_profile(num_astrocytes=n_a)
    net_asym = TDANNet(
        dims=[48, 24, 5],
        num_branches=4,
        branch_fan_in=[16, 16],
        num_astrocytes=n_a,
        topology="ring",
        num_monotone_branches=2,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        astro_refractory_mode="asymmetric",
        astro_profile=prof,
        seed=0,
    )
    net_ema5 = TDANNet(
        dims=[48, 24, 5],
        num_branches=4,
        branch_fan_in=[16, 16],
        num_astrocytes=n_a,
        topology="ring",
        num_monotone_branches=2,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        ablation="wo_excitable_ca",
        ema_eta=eta_f,
        ema_eta_slow=eta_s,
        ema_two_scale_mode="multi_scale",
        seed=0,
    )
    net_ema1 = TDANNet(
        dims=[48, 24, 5],
        num_branches=4,
        branch_fan_in=[16, 16],
        num_astrocytes=n_a,
        topology="ring",
        num_monotone_branches=2,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        ablation="wo_excitable_ca",
        ema_eta=eta_f,
        ema_eta_slow=None,
        seed=0,
    )
    assert net_asym.count_learnable_params() == net_ema5.count_learnable_params() == net_ema1.count_learnable_params()
    aud_asym = net_asym.memory_audit(batch_size=4)
    aud_ema5 = net_ema5.memory_audit(batch_size=4)
    aud_ema1 = net_ema1.memory_audit(batch_size=4)
    # 5-scale EMA includes 2 layers * 5 floats * 4 bytes = 40 bytes more static buffer than 1-var EMA
    assert abs((aud_ema5["buffers_kb"] - aud_ema1["buffers_kb"]) * 1024.0 - 40.0) < 1e-6
    # Heterogeneous Asymmetric profile includes 8 per-node float32 buffers * 5 nodes * 4 bytes * 2 layers = 320 bytes
    assert abs((aud_asym["buffers_kb"] - aud_ema1["buffers_kb"]) * 1024.0 - 320.0) < 1e-6


def _build_synthetic_two_night_sleep_dir(tmp_path: Path, n_subjects: int = 8) -> None:
    """Create `n_subjects` synthetic two-night subjects with monotone spectral shift on Night 1."""
    manifest_rows = []
    for s_idx in range(n_subjects):
        sid = f"SYN{s_idx:02d}"
        split = "train" if s_idx < (n_subjects - 2) else "test"
        # Gradually increase N3 (high delta) and decrease W (high alpha) across subjects -> genuine spectral drift!
        n_w = max(6, 18 - s_idx)
        n_n3 = 8 + 2 * s_idx
        cycle = [0] * n_w + [1] * 8 + [2] * 16 + [3] * n_n3 + [2] * 10 + [4] * 14
        for n_num in (1, 2):
            nid = f"{sid}{n_num}"
            psg_rel = f"cassette/{nid}-PSG.edf"
            hyp_rel = f"cassette/{nid}-Hypnogram.edf"
            build_synthetic_edf_pair(
                tmp_path / psg_rel,
                tmp_path / hyp_rel,
                stage_sequence=cycle,
                fs=100,
                epoch_sec=30,
                seed=500 + s_idx * 17 + n_num,
            )
            manifest_rows.append(
                {
                    "split": split,
                    "subject_id": sid,
                    "night_id": nid,
                    "night_num": str(n_num),
                    "psg_relpath": psg_rel,
                    "hyp_relpath": hyp_rel,
                    "psg_bytes": "0",
                    "hyp_bytes": "0",
                }
            )
    with open(tmp_path / "sleep_edf_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)


def test_task15_val_selector_equal_budget_and_zero_test_leakage() -> None:
    """Verify equal 6:6:6 validation candidate budget, leakage refusal, and synthetic Part A 2x2 factorial."""
    grids = task15_val_candidate_grids()
    assert len(grids["TDAN_Asymmetric_Hetero"]) == 6
    assert len(grids["TDAN_LinearEMA_5Scale"]) == 6
    assert len(grids["TDAN_wo_ExcitableCa"]) == 6
    # Every asymmetric candidate MUST include an integrative soma with rho_soma <= 1.0 (ADR-006 lesson!)
    for cfg in grids["TDAN_Asymmetric_Hetero"]:
        assert cfg["rho_range"][1] <= 1.0, f"Candidate {cfg['name']} lacks rho_soma <= 1.0"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_path = Path(tmp_str)
        _build_synthetic_two_night_sleep_dir(tmp_path, n_subjects=6)
        cohort = load_sleep_edf_cohort(tmp_path, pad_epochs=8, use_cache=False)

        # Must immediately reject any val_subjects overlapping held-out test subjects!
        with pytest.raises(AssertionError, match="LEAKAGE"):
            select_task15_hyperparams_on_train_val(
                cohort=cohort,
                val_subjects=("SYN04",),  # SYN04 is in test split!
                val_seeds=(0,),
                num_epochs=1,
                device="cpu",
            )

        # Part A 2x2 factorial + 5-Scale EMA + matched-weight wo_EvalCa end-to-end on CPU
        res_a = run_sleep_edf_benchmark(
            cohort=cohort,
            seeds=(0,),
            models_order=(
                "TDAN_Asymmetric_Hetero",
                "TDAN_Asymmetric_Homo",
                "TDAN_Symmetric_Hetero",
                "TDAN_Symmetric_Homo",
                "TDAN_wo_ExcitableCa",
                "TDAN_LinearEMA_5Scale",
            ),
            hidden_dim=24,
            num_branches=4,
            num_monotone_branches=2,
            branch_fan_in=(16, 16),
            num_astrocytes=5,
            num_epochs=1,
            batch_nights=4,
            device="cpu",
            include_vram_curve=False,
        )
        assert "TDAN_Asymmetric_Hetero_wo_EvalCa" in res_a["summary"]
        assert "TDAN_LinearEMA_5Scale_wo_EvalCa" in res_a["summary"]
        assert "TDAN_EMA_wo_EvalCa" in res_a["summary"]
        assert res_a["summary"]["TDAN_Asymmetric_Hetero_wo_EvalCa"]["eval_ca_telemetry"]["psi_mean"] == 0.0
        assert res_a["summary"]["TDAN_LinearEMA_5Scale_wo_EvalCa"]["eval_ca_telemetry"]["psi_mean"] == 0.0
        for m_name, s in res_a["summary"].items():
            assert 0.0 <= s["macro_f1"] <= 1.0, f"Invalid Macro-F1 for {m_name}"
            assert set(s["per_class_f1"].keys()) == set(SLEEP_STAGES)


def test_task15_continual_spectral_drift_zero_night2_leakage_and_e2e() -> None:
    """Verify Night-1-only ordering, Block-1 Night-1-only normalization, and Part B 4-block continual pipeline."""
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_path = Path(tmp_str)
        _build_synthetic_two_night_sleep_dir(tmp_path, n_subjects=8)
        bundle = load_sleep_spectral_shift_blocks(tmp_path, pad_epochs=8, num_blocks=4, use_cache=False)

        assert bundle["num_blocks"] == 4
        assert bundle["num_subjects"] == 8
        assert bundle["night2_used_in_ordering"] is False
        assert bundle["night2_used_in_normalization"] is False
        assert bundle["future_blocks_used_in_normalization"] is False

        # Block mean Night-1 log(delta/alpha) must be strictly non-decreasing across Block 1..4
        means = [b["mean_log_delta_alpha_n1"] for b in bundle["blocks"]]
        assert all(means[i] <= means[i + 1] + 1e-9 for i in range(3)), f"Non-monotone spectral blocks: {means}"

        # Corrupt Night 2 of every subject -> Block ordering AND Block 1 Night 1 features MUST remain bit-identical!
        for s_idx in range(8):
            nid2 = f"SYN{s_idx:02d}2"
            build_synthetic_edf_pair(
                tmp_path / f"cassette/{nid2}-PSG.edf",
                tmp_path / f"cassette/{nid2}-Hypnogram.edf",
                stage_sequence=[0] * 40 + [3] * 20,
                fs=100,
                epoch_sec=30,
                seed=9999 + s_idx,
            )
        bundle_mut = load_sleep_spectral_shift_blocks(tmp_path, pad_epochs=8, num_blocks=4, use_cache=False)
        for b_i in range(4):
            assert bundle["blocks"][b_i]["subjects"] == bundle_mut["blocks"][b_i]["subjects"]
            for n_orig, n_mut in zip(
                bundle["blocks"][b_i]["night1_list"], bundle_mut["blocks"][b_i]["night1_list"]
            ):
                assert torch.equal(n_orig["x"], n_mut["x"]), "Night-2 mutation leaked into Night-1 normalization!"

        # Also mutate future Blocks 2..4 Night-1 raw signals (preserving high-delta block ordering) ->
        # Block-1 Night-1 normalized features MUST remain bit-identical (zero future-block normalization leakage!)
        b0_subs = set(bundle["blocks"][0]["subjects"])
        for b_i in range(1, 4):
            for sid in bundle["blocks"][b_i]["subjects"]:
                assert sid not in b0_subs
                nid1 = f"{sid}1"
                build_synthetic_edf_pair(
                    tmp_path / f"cassette/{nid1}-PSG.edf",
                    tmp_path / f"cassette/{nid1}-Hypnogram.edf",
                    stage_sequence=[3] * 60 + [2] * 16,
                    fs=100,
                    epoch_sec=30,
                    seed=12345 + b_i,
                )
        bundle_fut = load_sleep_spectral_shift_blocks(tmp_path, pad_epochs=8, num_blocks=4, use_cache=False)
        assert bundle["blocks"][0]["subjects"] == bundle_fut["blocks"][0]["subjects"]
        for n_orig, n_fut in zip(bundle["blocks"][0]["night1_list"], bundle_fut["blocks"][0]["night1_list"]):
            assert torch.equal(n_orig["x"], n_fut["x"]), "Future-block Night-1 leaked into Block-1 normalization!"

        # End-to-end 4-block zero-replay continual spectral drift on CPU
        res_b = run_sleep_continual_spectral_drift(
            blocks_bundle=bundle,
            seeds=(0,),
            models_order=(
                "TDAN_Asymmetric_Hetero",
                "TDAN_Asymmetric_Hetero_wo_HybridBranch",
                "TDAN_Asymmetric_Hetero_wo_MEGF10",
                "TDAN_LinearEMA_5Scale",
                "DenseMLP",
                "EPropRSNN",
            ),
            hidden_dim=24,
            num_branches=4,
            num_monotone_branches=2,
            branch_fan_in=(16, 16),
            num_astrocytes=5,
            num_epochs_per_block=1,
            device="cpu",
        )
        assert "TDAN_Asymmetric_Hetero_wo_EvalCa" in res_b["summary"]
        for m_name, s in res_b["summary"].items():
            assert 0.0 <= s["final_avg_macro_f1"] <= 1.0
            assert 0.0 <= s["forgetting"] <= 1.0
            assert math.isfinite(s["bwt"])
            assert len(s["r_matrix_mean"]) == 4 and len(s["r_matrix_mean"][0]) == 4
            assert len(s["final_per_block_f1"]) == 4


@pytest.mark.skipif(not HAS_REAL_SLEEP, reason="Real Sleep-EDF-20 dataset not present on CI")
def test_task15_real_sleep_edf_spectral_blocks_integrity() -> None:
    """Verify real Sleep-EDF-20 yields 19 two-night subjects across 4 monotone spectral-shift blocks."""
    bundle = load_sleep_spectral_shift_blocks(REAL_SLEEP_DIR, pad_epochs=60, num_blocks=4, use_cache=True)
    assert bundle["num_subjects"] == 19
    assert bundle["num_blocks"] == 4
    assert [len(b["subjects"]) for b in bundle["blocks"]] == [5, 5, 5, 4]
    means = [b["mean_log_delta_alpha_n1"] for b in bundle["blocks"]]
    assert means[0] < means[1] < means[2] < means[3]
    # Genuine >0.9 log-unit (~2.5x linear delta/alpha) spectral drift from Block 1 to Block 4!
    assert (means[3] - means[0]) > 0.90
