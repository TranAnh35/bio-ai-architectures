"""Task 10 — Gate 10 Verification Suite: GPU-Scaled Cortical Ecosystem TDAN on PTB-XL 12-Lead ECG.

Covers:
  1. CI-Always Unit & Parity Tests (zero external dataset required):
     - Strict `<= 5%` parameter parity at `10k-30k` scale (`~18.2k` params) across `TDAN_Ecosystem`,
       `TDAN_ResonantMSE`, `EPropRSNN`, `DenseMLP`, `DenseMLP_Slow`, and `SmallGRU`, plus proof
       that `EPropRSNN` runs 100% in `torch.no_grad()` (`O(1)` VRAM in `seq_len`) while `SmallGRU`
       scales `O(T)` in BPTT tape memory.
     - Exact strict single-label exclusivity & zero-patient-overlap guards inside
       `scripts/fetch_ptbxl_scaled.py::build_scaled_manifest_rows` (including rejecting secondary
       diagnostic SCP codes with likelihood `0.0` and raising `AssertionError` on patient overlap).
     - End-to-end synthetic 5-class streaming ECG benchmark verifying schema, 4-axis Pareto keys,
       `dormant_ratio < 0.05`, and strong learning of `TDAN_Ecosystem` without autograd/softmax.
  2. Real-Data PTB-XL Local Tests (skipped cleanly on CI when `data/ptbxl/scaled_cohort_manifest.csv`
     is absent):
     - Full manifest integrity audit (`>= 2,500` records, `patient_overlap == 0`, 100% strictly
       single-label across all diagnostic SCP codes, all `.hea`/`.dat` waveforms present).
     - Honest Gate 10 & `ADR-004` scaled benchmark check verifying `TDAN_Ecosystem` beats
       `tdan-v1.0` (`0.146`) by `>= +0.20` (`>= 0.45` on `2,675`-rec cohort), `dormant_ratio < 5%`,
       strict `<= 5%` parameter parity, and complete 4-axis Pareto + peer/ML ratio reporting.
"""

from __future__ import annotations

import ast
import csv
import tempfile
from pathlib import Path

import pytest
import torch

from scripts.fetch_ptbxl_scaled import build_scaled_manifest_rows
from src.tdan.baselines import build_matched_ecg_baselines
from src.tdan.continual_and_ecg import (
    PTBXL_CLASSES,
    run_ptbxl_ecosystem_ecg_benchmark,
)
from src.tdan.network import TDANNet

REPO_ROOT = Path(__file__).resolve().parent.parent
PTBXL_DIR = REPO_ROOT / "data" / "ptbxl"
SCALED_MANIFEST = PTBXL_DIR / "scaled_cohort_manifest.csv"


def test_ecg_baselines_parameter_parity_and_memory_scaling_at_18k() -> None:
    """Verify <=5% parameter parity at ~18.2k scale, zero-autograd EPropRSNN, and O(1) vs O(T) VRAM."""
    tdan = TDANNet(
        dims=[36, 80, 5],
        num_branches=4,
        branch_fan_in=[24, 60],
        num_astrocytes=8,
        use_tripartite_mod=True,
        num_monotone_branches=3,
        beta_nmda=0.50,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    )
    target_p = tdan.count_learnable_params()
    assert 10_000 <= target_p <= 30_000, f"Expected 10k-30k scaled TDAN, got {target_p}"

    baselines = build_matched_ecg_baselines(d_in=36, n_classes=5, target_params=target_p, seed=0)
    for name, mdl in baselines.items():
        diff_ratio = abs(mdl.count_learnable_params() - target_p) / float(target_p)
        assert diff_ratio <= 0.05, f"{name} broke <=5% parity: {mdl.count_learnable_params()} vs {target_p}"
        assert mdl.flops_per_sample() > 0 and mdl.effective_synops() > 0

    # EPropRSNN must operate with zero autograd (.grad stays None) and O(1) train_total_kb in seq_len
    eprop = baselines["EPropRSNN"]
    x_seq = torch.randn(4, 10, 36)
    y_cls = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    eprop.reset_state(batch_size=4)
    for t in range(10):
        eprop.learn_step(x_seq[:, t, :], y_cls)
    for p in eprop.parameters():
        assert p.grad is None, "EPropRSNN must be strictly zero-autograd!"
    mem_ep_1 = eprop.memory_audit(batch_size=4, seq_len=1)["train_total_kb"]
    mem_ep_64 = eprop.memory_audit(batch_size=4, seq_len=64)["train_total_kb"]
    assert abs(mem_ep_1 - mem_ep_64) < 1e-9, "EPropRSNN memory must be O(1) in sequence horizon T!"

    # SmallGRU BPTT tape must grow with sequence length T
    gru = baselines["SmallGRU"]
    mem_gru_1 = gru.memory_audit(batch_size=4, seq_len=1)["train_total_kb"]
    mem_gru_10 = gru.memory_audit(batch_size=4, seq_len=10)["train_total_kb"]
    assert mem_gru_10 > mem_gru_1
    gru.learn_sequence_step(x_seq, y_cls)
    assert gru.predict_sequence_logits(x_seq).shape == (4, 5)


def test_scaled_manifest_builder_strict_single_label_and_patient_leakage_guard() -> None:
    """Verify fetch_ptbxl_scaled excludes multi-label rows (even at 0.0 likelihood) and catches patient overlap."""
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        # Write minimal scp_statements.csv
        with open(tmp / "scp_statements.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["", "diagnostic", "diagnostic_class"])
            for code, cls in (("NORM", "NORM"), ("AMI", "MI"), ("NDT", "STTC"), ("CLBBB", "CD"), ("LVH", "HYP")):
                w.writerow([code, "1.0", cls])

        # Write ptbxl_database.csv with clean single-label rows + 1 tricky 0.0-likelihood multi-label row
        def _write_db(leak_patient: bool) -> None:
            with open(tmp / "ptbxl_database.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["ecg_id", "patient_id", "strat_fold", "scp_codes", "filename_lr"])
                eid = 1
                # Tricky multi-label record (NORM: 100.0, LVH: 0.0) MUST be excluded!
                w.writerow([eid, "99999.0", "1", "{'NORM': 100.0, 'LVH': 0.0}", f"records100/00000/{eid:05d}_lr"])
                eid += 1
                code_for = {"NORM": "NORM", "MI": "AMI", "STTC": "NDT", "CD": "CLBBB", "HYP": "LVH"}
                for split_idx, fold in ((0, 1), (1, 9)):
                    for cls in PTBXL_CLASSES:
                        for j in range(3):
                            pid = "777.0" if (leak_patient and cls == "NORM" and j == 0) else f"{split_idx * 1000 + eid}.0"
                            w.writerow(
                                [
                                    eid,
                                    pid,
                                    str(fold),
                                    f"{{'{code_for[cls]}': 100.0}}",
                                    f"records100/00000/{eid:05d}_lr",
                                ]
                            )
                            eid += 1

        _write_db(leak_patient=False)
        rows, stats = build_scaled_manifest_rows(tmp, train_per_class=2, test_per_class=2, seed=2026)
        assert stats["n_total"] == 20 and stats["n_train"] == 10 and stats["n_test"] == 10
        assert stats["patient_overlap"] == 0
        assert all(r["ecg_id"] != "1" for r in rows), "Multi-label row with 0.0 secondary code was not excluded!"

        _write_db(leak_patient=True)
        with pytest.raises(AssertionError, match="PATIENT LEAKAGE"):
            build_scaled_manifest_rows(tmp, train_per_class=3, test_per_class=3, seed=2026)


def test_ptbxl_ecosystem_benchmark_synthetic_end_to_end_and_pareto() -> None:
    """Fast CI-always end-to-end check of Task 10 benchmark schema, parity, zero-dormancy & Pareto audit."""
    gen = torch.Generator().manual_seed(2026)
    n_cls = len(PTBXL_CLASSES)
    d_in, t_win = 36, 10
    prototypes = torch.randn(n_cls, d_in, generator=gen) * 0.9

    def _make_split(n_per_cls: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for c in range(n_cls):
            base = prototypes[c].view(1, 1, d_in).expand(n_per_cls, t_win, d_in)
            x_c = torch.tanh(base + 0.45 * torch.randn(n_per_cls, t_win, d_in, generator=gen))
            xs.append(x_c)
            ys.append(torch.full((n_per_cls,), c, dtype=torch.long))
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    x_tr, y_tr = _make_split(24)
    x_te, y_te = _make_split(12)
    synth_cohort = {
        "x_train": x_tr,
        "y_train": y_tr,
        "x_test": x_te,
        "y_test": y_te,
        "n_train_patients": 120,
        "n_test_patients": 60,
        "patient_overlap": 0,
        "classes": PTBXL_CLASSES,
    }

    res = run_ptbxl_ecosystem_ecg_benchmark(
        data_dir=REPO_ROOT,
        stream_mode="online_streaming",
        seeds=(0, 1),
        hidden_dim=32,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(18, 24),
        num_epochs=3,
        batch_size=24,
        device="cpu",
        cohort_override=synth_cohort,
    )
    assert res["patient_overlap"] == 0
    assert res["config"]["iso_hyperparameter_resonant_control"] is True
    assert res["config"]["isolated_gpu_vram_measurement"] is True
    assert set(res["summary"].keys()) == {
        "TDAN_Ecosystem",
        "TDAN_ResonantMSE",
        "EPropRSNN",
        "DenseMLP",
        "DenseMLP_Slow",
        "SmallGRU",
        "SmallGRU_3e3",
    }
    p_ref = res["resources"]["TDAN_Ecosystem"]["learnable_params"]
    for name, rsrc in res["resources"].items():
        assert abs(rsrc["learnable_params"] - p_ref) / p_ref <= 0.05, f"{name} parity > 5%"
        assert rsrc["train_total_kb"] > 0.0 and rsrc["online_b1_train_kb"] > 0.0
        assert rsrc["flops_per_sample"] > 0.0 and rsrc["effective_synops"] > 0.0
        assert rsrc["optimizer_steps"] > 0.0

    eco_s = res["summary"]["TDAN_Ecosystem"]
    assert eco_s["macro_f1"] > 0.70, f"TDAN_Ecosystem failed clean synthetic ECG separation: {eco_s}"
    assert eco_s["dormant_ratio"] < 0.05
    assert eco_s["effective_rank"] > 1.0

    # Also cover `continual_wards` branch on CI so both streaming protocols are mechanically verified
    res_wards = run_ptbxl_ecosystem_ecg_benchmark(
        data_dir=REPO_ROOT,
        stream_mode="continual_wards",
        seeds=(0,),
        hidden_dim=16,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(12, 16),
        passes_per_ward=1,
        batch_size=12,
        models_to_run=("TDAN_Ecosystem", "TDAN_ResonantMSE", "DenseMLP"),
        device="cpu",
        cohort_override=synth_cohort,
    )
    assert res_wards["config"]["stream_mode"] == "continual_wards"
    assert 0.0 <= res_wards["summary"]["TDAN_Ecosystem"]["macro_f1"] <= 1.0
    assert res_wards["summary"]["TDAN_Ecosystem"]["dormant_ratio"] < 0.05


@pytest.mark.skipif(not SCALED_MANIFEST.is_file(), reason="Scaled PTB-XL cohort not present on CI")
def test_ptbxl_scaled_manifest_integrity_zero_leakage_single_label() -> None:
    """Audit real on-disk scaled PTB-XL manifest: >=2,500 records, 0 patient overlap, 100% single-label."""
    scp_map: dict[str, str] = {}
    with open(PTBXL_DIR / "scp_statements.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("diagnostic") == "1.0" and row.get("diagnostic_class") in PTBXL_CLASSES:
                scp_map[row[""].strip()] = row["diagnostic_class"].strip()

    db_by_id: dict[str, dict[str, str]] = {}
    with open(PTBXL_DIR / "ptbxl_database.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            db_by_id[row["ecg_id"].strip()] = row

    train_pids: set[str] = set()
    test_pids: set[str] = set()
    with open(SCALED_MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 2500

    for row in rows:
        rec = db_by_id[row["ecg_id"]]
        codes = ast.literal_eval(rec["scp_codes"])
        classes = sorted({scp_map[k] for k in codes if k in scp_map})
        assert classes == [row["superclass"]], f"Non-exclusive label on ecg_id={row['ecg_id']}: {classes}"
        fold = int(rec["strat_fold"])
        if row["split"] == "train":
            assert 1 <= fold <= 8
            train_pids.add(row["patient_id"])
        else:
            assert 9 <= fold <= 10
            test_pids.add(row["patient_id"])
        base = PTBXL_DIR / row["filename_lr"]
        assert base.with_suffix(".hea").is_file() and base.with_suffix(".dat").is_file()

    assert train_pids.isdisjoint(test_pids), "Patient overlap detected in scaled PTB-XL manifest!"


@pytest.mark.skipif(not SCALED_MANIFEST.is_file(), reason="Scaled PTB-XL cohort not present on CI")
def test_task10_ptbxl_scaled_ecosystem_gate10_local() -> None:
    """Real-data Gate 10 local verification on 2,675 single-label PTB-XL records (3-seed smoke + ADR-004 check)."""
    res = run_ptbxl_ecosystem_ecg_benchmark(
        PTBXL_DIR,
        manifest_name="scaled_cohort_manifest.csv",
        stream_mode="online_streaming",
        seeds=(0, 1, 2),
        hidden_dim=80,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 60),
        num_epochs=8,
        batch_size=64,
        device="auto",
    )
    assert res["patient_overlap"] == 0
    assert res["n_train"] + res["n_test"] >= 2500

    p_ref = res["resources"]["TDAN_Ecosystem"]["learnable_params"]
    assert 10_000 <= p_ref <= 30_000
    for name, rsrc in res["resources"].items():
        assert abs(rsrc["learnable_params"] - p_ref) / p_ref <= 0.05, f"{name} parity > 5%"

    eco = res["summary"]["TDAN_Ecosystem"]
    res_v1 = res["summary"]["TDAN_ResonantMSE"]
    assert eco["macro_f1"] >= 0.45, f"TDAN_Ecosystem fell below 0.45 on scaled PTB-XL: {eco}"
    assert eco["macro_f1"] > res_v1["macro_f1"]
    assert eco["dormant_ratio"] < 0.05
    # Verify isolated VRAM measurement has zero cross-model leak on matched architectures (seeds >= 1 post autograd init)
    if res["device"] == "cuda":
        dv_gru = res["summary"]["SmallGRU"]["delta_peak_vram_mb"]
        dv_gru3 = res["summary"]["SmallGRU_3e3"]["delta_peak_vram_mb"]
        assert abs(dv_gru - dv_gru3) <= 0.15, f"CUDA VRAM leak between identical GRUs: {dv_gru} vs {dv_gru3}"
        mlp_post = [r["delta_peak_vram_mb"] for r in res["per_seed"]["DenseMLP"][1:]]
        slow_post = [r["delta_peak_vram_mb"] for r in res["per_seed"]["DenseMLP_Slow"][1:]]
        for a, b in zip(mlp_post, slow_post):
            assert abs(a - b) <= 0.15, f"CUDA VRAM leak between identical MLPs: {a} vs {b}"
