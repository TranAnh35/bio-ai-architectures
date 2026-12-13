"""Zero-Trust Benchmark Protocol Contracts (Spec 03 & 04)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_randint_or_hardcoded_slices_in_protocols() -> None:
    """AST/source contract: protocols.py must NEVER use torch.randint, [:512], or [:2000]."""
    proto_path = REPO_ROOT / "src" / "sdas" / "protocols.py"
    assert proto_path.is_file(), f"Missing canonical protocols.py: {proto_path}"
    src = proto_path.read_text(encoding="utf-8")
    for forbidden in ("torch.randint", "[:512]", "[:2000]"):
        assert forbidden not in src, f"Forbidden shortcut '{forbidden}' found in protocols.py"


def test_full_epoch_coverage_exact() -> None:
    """Every training sample 0..N-1 must be seen exactly `epochs` times (no randint subsampling)."""
    from src.sdas.models_baselines import DenseMLP
    from src.sdas.protocols import eval_static_iid

    torch.manual_seed(602)
    N_tr, N_te, epochs = 100, 40, 3
    X_tr, y_tr = torch.randn(N_tr, 16), torch.randint(0, 4, (N_tr,))
    X_te, y_te = torch.randn(N_te, 16), torch.randint(0, 4, (N_te,))
    model = DenseMLP(16, 32, 4, num_layers=2)
    res = eval_static_iid(model, X_tr, y_tr, X_te, y_te, epochs=epochs, batch_size=32, lr=1e-2, device=torch.device("cpu"))
    stamp = res["audit_stamp"]
    assert stamp.train_samples_seen == epochs * N_tr
    assert stamp.train_dataset_size == N_tr
    assert stamp.data_coverage_ok is True


def test_on_task_end_receives_100_percent_task_data() -> None:
    """on_task_end MUST receive 100% of task training samples (catches Xt[:512] truncation)."""
    from src.sdas.models_baselines import ContinualModelBase
    from src.sdas.protocols import eval_split_class_il

    class _SpyModel(ContinualModelBase):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 4)
            self.seen_on_task_end: list[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

        def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
            self.seen_on_task_end.append(int(x_task.shape[0]))

        def flops_per_sample(self) -> int:
            return 64

    torch.manual_seed(603)
    # 700 samples per task (> 512!)
    X_tr = torch.randn(1400, 8)
    y_tr = torch.cat([torch.randint(0, 2, (700,)), torch.randint(2, 4, (700,))])
    X_te = torch.randn(100, 8)
    y_te = torch.randint(0, 4, (100,))
    spy = _SpyModel()
    _ = eval_split_class_il(
        spy, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, epochs_per_task=1,
        batch_size=128, lr=1e-2, device=torch.device("cpu"),
    )
    assert spy.seen_on_task_end == [700, 700], f"on_task_end truncated data: {spy.seen_on_task_end}"


def test_eval_uses_100_percent_test_set() -> None:
    """Evaluation MUST score 100% of X_te (N_te = 2500 > 2000 catches X_te[:2000] truncation)."""
    from src.sdas.models_baselines import DenseMLP
    from src.sdas.protocols import eval_plasticity_stress, eval_static_iid

    torch.manual_seed(604)
    X_tr, y_tr = torch.randn(64, 8), torch.randint(0, 4, (64,))
    X_te, y_te = torch.randn(2500, 8), torch.randint(0, 4, (2500,))
    m1 = DenseMLP(8, 16, 4, num_layers=2)
    r1 = eval_static_iid(m1, X_tr, y_tr, X_te, y_te, epochs=1, batch_size=32, lr=1e-2, device=torch.device("cpu"))
    assert r1["audit_stamp"].test_samples_eval == 2500

    m2 = DenseMLP(8, 16, 4, num_layers=2)
    perms = [torch.randperm(8), torch.randperm(8)]
    r2 = eval_plasticity_stress(m2, X_tr, y_tr, X_te, y_te, perms, epochs_per_task=1, batch_size=32, lr=1e-2, device=torch.device("cpu"))
    assert r2["audit_stamp"].test_samples_eval == 2500


def test_audit_stamp_mandatory_fields() -> None:
    """Every protocol evaluator must return a frozen AuditStamp with all 10 required fields."""
    import dataclasses
    from src.sdas.models_baselines import DenseMLP
    from src.sdas.protocols import eval_static_iid

    X_tr, y_tr = torch.randn(32, 8), torch.randint(0, 4, (32,))
    X_te, y_te = torch.randn(16, 8), torch.randint(0, 4, (16,))
    res = eval_static_iid(DenseMLP(8, 16, 4, num_layers=2), X_tr, y_tr, X_te, y_te, epochs=2, batch_size=16, lr=1e-2, device=torch.device("cpu"))
    stamp = res["audit_stamp"]
    assert dataclasses.is_dataclass(stamp)
    fields = {f.name for f in dataclasses.fields(stamp)}
    required = {
        "model_class", "trainable_params", "aux_buffers", "epochs_completed",
        "train_samples_seen", "train_dataset_size", "test_samples_eval",
        "test_dataset_size", "final_train_loss", "data_coverage_ok",
    }
    assert required.issubset(fields) and stamp.data_coverage_ok is True


def test_single_unified_sdas_architecture() -> None:
    """runner.py must NEVER reference legacy MGDAN classes and must register all 7 SDAS suites."""
    import src.sdas.runner as runner

    runner_path = REPO_ROOT / "src" / "sdas" / "runner.py"
    assert runner_path.is_file(), f"Missing canonical runner.py: {runner_path}"
    src = runner_path.read_text(encoding="utf-8")
    for legacy in ("DeepMGDANNet", "MGDANLayer", "TripartiteMGDANNet", "TransformerMGDANClassifier"):
        assert legacy not in src, f"Legacy architecture '{legacy}' leaked into runner.py"
    assert "SDASNet" in src
    assert len(runner.ALL_SUITES) == 9


def test_split_class_il_trains_all_tasks_nonzero_lr() -> None:
    """Contract: eval_split_class_il must reset LR per task so Task 1..T-1 actually train (catches lr=0 bug)."""
    import torch.nn.functional as F
    from src.sdas.models_baselines import DenseMLP
    from src.sdas.protocols import eval_split_class_il

    g = torch.Generator().manual_seed(609)
    C = F.normalize(torch.randn(6, 16, generator=g), dim=-1) * 3.5
    X_tr = torch.cat([C[c] + 0.35 * torch.randn(40, 16, generator=g) for c in range(6)])
    y_tr = torch.cat([torch.full((40,), c, dtype=torch.long) for c in range(6)])
    X_te = torch.cat([C[c] + 0.35 * torch.randn(20, 16, generator=g) for c in range(6)])
    y_te = torch.cat([torch.full((20,), c, dtype=torch.long) for c in range(6)])
    res = eval_split_class_il(
        DenseMLP(16, 32, 6, num_layers=2), X_tr, y_tr, X_te, y_te,
        num_tasks=3, classes_per_task=2, epochs_per_task=10, batch_size=32, lr=5e-3, device=torch.device("cpu"),
    )
    assert res["last_task_acc"] > 0.70, f"Task 2 did not train (lr=0 bug?): last_task_acc={res['last_task_acc']:.3f}"


def test_benchmark_audit_fixes_pure_timing_memory_and_notebook_pin() -> None:
    """Verify pure train ms/step + consolidation_ms, honest memory accounting, and pinned SDAS Colab notebook."""
    import json
    from src.sdas.diagnostics import compute_total_memory_kb
    from src.sdas.protocols import eval_static_iid
    from src.sdas.syncytium import SDASNet

    torch.manual_seed(7)
    X_tr = torch.randn(32, 16)
    y_tr = torch.randint(0, 4, (32,))
    X_te = torch.randn(16, 16)
    y_te = torch.randint(0, 4, (16,))
    net = SDASNet(d_in=16, d_model=16, d_out=4, num_layers=2, num_astrocytes=4)
    res = eval_static_iid(net, X_tr, y_tr, X_te, y_te, epochs=1, batch_size=16, lr=1e-2)
    assert "consolidation_ms" in res and res["consolidation_ms"] >= 0.0

    opt = net.build_optimizer(lr=1e-2, weight_decay=1e-4)
    mem = compute_total_memory_kb(net, opt)
    assert mem["total_kb"] > 0.0 and mem["buffers_kb"] > 0.0

    nb = json.load((REPO_ROOT / "notebooks" / "sdas_colab_benchmarks.ipynb").open(encoding="utf-8"))
    assert len(nb["cells"]) == 12


def _load_baseline_fidelity_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "baseline_fidelity", REPO_ROOT / "scripts" / "baseline_fidelity.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_baseline_fidelity_verdict_thresholds_and_record() -> None:
    """E2: spec 06 §4 verdict gates — <=20% PASS, 20-30% REVIEW, >30% FAIL; record writes JSON."""
    bf = _load_baseline_fidelity_module()
    assert bf.verdict_for(0.19) == "PASS"
    assert bf.verdict_for(0.20) == "PASS"
    assert bf.verdict_for(0.25) == "REVIEW"
    assert bf.verdict_for(0.30) == "REVIEW"
    assert bf.verdict_for(0.31) == "FAIL"
    assert abs(bf.deviation_pct(0.8, 1.0) - 0.2) < 1e-9

    # record_entry ghi đúng schema + tính lại verdict, ghi vào file tạm
    import tempfile

    tmp_dir = Path(tempfile.mkdtemp())
    bf.FIDELITY_JSON = tmp_dir / "baseline_fidelity.json"
    entry = {
        "baseline": "Online-EWC",
        "paper": {"doi": "10.1073/pnas.1611835114", "reported_value": 0.62},
        "reproduced": {"config": "smoke", "value": 0.60, "seeds": [0]},
        "deviation_pct": bf.deviation_pct(0.60, 0.62),
        "verdict": "PENDING",
        "notes": "sanity check",
    }
    out = bf.record_entry(entry)
    assert out["verdict"] == "PASS"
    import json

    data = json.loads((tmp_dir / "baseline_fidelity.json").read_text(encoding="utf-8"))
    assert data["entries"][0]["baseline"] == "Online-EWC"

    # REVIEW entry phải có review_reason
    entry2 = dict(entry, baseline="SI", deviation_pct=0.25)
    out2 = bf.record_entry(entry2)
    assert out2["verdict"] == "REVIEW" and "review_reason" in out2


def test_baseline_fidelity_registry_covers_deployed_baselines() -> None:
    """All 11 deployed baselines must exist in BASELINE_REGISTRY with valid math_check tests."""
    bf = _load_baseline_fidelity_module()
    fidelity_test_src = (REPO_ROOT / "tests" / "test_baselines_fidelity.py").read_text(encoding="utf-8")
    expected = (
        "Online-EWC",
        "SI",
        "RanPAC",
        "ACIL",
        "CBP",
        "XdG+SI",
        "NeuronAstrocyte (PNAS 2023)",
        "ActiveDendrites",
        "LwF",
        "AGEM",
        "DER",
    )
    for name in expected:
        assert name in bf.BASELINE_REGISTRY, f"{name} thiếu trong BASELINE_REGISTRY"
        mc = bf.BASELINE_REGISTRY[name]["math_check"]
        assert mc.startswith("test_") and f"def {mc}" in fidelity_test_src, (
            f"math_check {mc} for {name} not found in tests/test_baselines_fidelity.py"
        )


def test_ablation_suite_registered_and_sdas_flags_propagate() -> None:
    """ablation_suite is registered in runner.ALL_SUITES and SDASNet ablation flags propagate to all layers."""
    import src.sdas.runner as runner
    from src.sdas.syncytium import SDASNet

    assert "ablation_suite" in runner.ALL_SUITES

    full = SDASNet(16, 32, 4, num_layers=2, num_astrocytes=8)
    no_mod = SDASNet(16, 32, 4, num_layers=2, num_astrocytes=8, use_modulation=False)
    no_il = SDASNet(16, 32, 4, num_layers=2, num_astrocytes=8, use_interlaminar=False)
    no_tp = SDASNet(16, 32, 4, num_layers=2, num_astrocytes=8, use_tp_readout=False)

    assert all(lay.use_modulation and lay.use_interlaminar for lay in full.layers)
    assert all(not lay.use_modulation for lay in no_mod.layers)
    assert all(not lay.use_interlaminar for lay in no_il.layers)
    assert full.use_tp_readout is True and no_tp.use_tp_readout is False


def test_eval_split_class_il_zero_task_id_leakage_by_default() -> None:
    """Strict Class-IL must NOT call set_task_id during eval unless allow_task_id_eval=True, and must return AIA."""
    from src.sdas.models_baselines import ContinualModelBase
    from src.sdas.protocols import eval_split_class_il

    class _TaskIdSpy(ContinualModelBase):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 4)
            self.eval_task_id_calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

        def set_task_id(self, task_id: int) -> None:
            del task_id
            if not self.training:
                self.eval_task_id_calls += 1

        def flops_per_sample(self) -> int:
            return 64

    torch.manual_seed(702)
    X_tr = torch.randn(64, 8)
    y_tr = torch.cat([torch.randint(0, 2, (32,)), torch.randint(2, 4, (32,))])
    X_te = torch.randn(32, 8)
    y_te = torch.cat([torch.randint(0, 2, (16,)), torch.randint(2, 4, (16,))])
    spy = _TaskIdSpy()
    res = eval_split_class_il(
        spy, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, epochs_per_task=1, batch_size=16, lr=1e-2
    )
    assert spy.eval_task_id_calls == 0, f"Class-IL eval leaked task_id {spy.eval_task_id_calls} times"
    assert "aia" in res and 0.0 <= res["aia"] <= 1.0


def test_boundary_free_stream_protocol_contract() -> None:
    """eval_boundary_free_stream must visit 100% of samples with ZERO on_task_end calls."""
    from src.sdas.baselines_cl import ACIL, CosineNCM, DER
    from src.sdas.models_baselines import DenseMLP
    from src.sdas.protocols import eval_boundary_free_stream
    from src.sdas.syncytium import SDASNet

    torch.manual_seed(703)
    X_tr = torch.randn(80, 16)
    y_tr = torch.repeat_interleave(torch.arange(4), 20)
    X_te = torch.randn(40, 16)
    y_te = torch.repeat_interleave(torch.arange(4), 10)

    for model in (
        SDASNet(16, 16, 4, num_layers=2, num_astrocytes=4),
        ACIL(16, 4, d_proj=32, gamma=10.0),
        CosineNCM(16, 4),
        DER(DenseMLP(16, 24, 4, num_layers=2), memory_size=40, ref_batch_size=16, alpha=0.5, beta=0.5),
    ):
        res = eval_boundary_free_stream(
            model, X_tr, y_tr, X_te, y_te,
            num_segments=2, classes_per_segment=2, blurry_frac=0.25, epochs_per_segment=1, batch_size=16, lr=1e-2,
        )
        assert res["audit_stamp"].data_coverage_ok is True
        assert 0.0 <= res["class_il_avg"] <= 1.0


def test_parameter_parity_matched_pairs() -> None:
    """Matched DenseMLP and 2-layer CBP must stay within <= 5% trainable params of SDASNet."""
    from src.sdas.baselines_cl import CBP
    from src.sdas.models_baselines import DenseMLP, match_mlp_hidden
    from src.sdas.syncytium import SDASNet

    sdas_c100 = SDASNet(512, 256, 100, num_layers=2, num_astrocytes=16)
    p_c100 = sdas_c100.memory_audit()["total_trainable"]
    h_mlp = match_mlp_hidden(p_c100, 512, 100, num_layers=2)
    m = DenseMLP(512, h_mlp, 100, num_layers=2)
    rel = abs(m.memory_audit()["total_trainable"] - p_c100) / p_c100
    assert rel <= 0.05, f"DenseMLP CIFAR-100 param mismatch {rel*100:.1f}% > 5%"

    sdas_pm = SDASNet(784, 128, 10, num_layers=2, num_astrocytes=16)
    p_pm = sdas_pm.memory_audit()["total_trainable"]
    h_pm = match_mlp_hidden(p_pm, 784, 10, num_layers=2)
    cbp = CBP(784, h_pm, 10, num_layers=2)
    rel_cbp = abs(cbp.memory_audit()["total_trainable"] - p_pm) / p_pm
    assert rel_cbp <= 0.05, f"2-layer CBP Permuted-MNIST param mismatch {rel_cbp*100:.1f}% > 5%"


def test_runner_full_baseline_factories_and_json_merge_contract() -> None:
    """Verify full-mode factories (incl. XdG max_tasks, ActiveDendrites, adapters), JSON merge, and downloader skip."""
    import json
    import tempfile
    from src.sdas import datasets, runner
    from src.sdas.models_baselines import DenseMLP, FlattenWrapper, MeanPoolWrapper

    # 1. Full-mode Split Class-IL factories instantiate and forward cleanly (catches XdG num_tasks vs max_tasks bug)
    x = torch.randn(4, 32)
    for name, fn in runner._build_split_class_il_factories(32, 6, num_tasks=3, mode="full", d_model=32).items():
        m = fn()
        out = m(x)
        assert out.shape == (4, 6), f"{name} returned wrong shape {tuple(out.shape)}"

    # 2. Sequence & Flatten adapters preserve shape and delegate cleanly
    mp = MeanPoolWrapper(DenseMLP(16, 24, 4, num_layers=2))
    assert mp(torch.randn(3, 8, 16)).shape == (3, 4)
    fw = FlattenWrapper(DenseMLP(36, 24, 4, num_layers=2))
    assert fw(torch.randn(3, 3, 12)).shape == (3, 4)

    # 3. _merge_and_save_results preserves prior suites instead of overwriting
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        base_meta = {"architecture": "SDAS", "mode": "quick", "commit": "abc", "device": "CPU", "seeds": [0]}
        runner._merge_and_save_results(tmp_p, "quick", {**base_meta, "suites": {"static_iid": {"a": 1}}})
        merged_p = runner._merge_and_save_results(tmp_p, "quick", {**base_meta, "suites": {"split_fmnist": {"b": 2}}})
        merged = json.loads(merged_p.read_text(encoding="utf-8"))
        assert set(merged["suites"].keys()) == {"static_iid", "split_fmnist"}
        assert (tmp_p / "sdas_quick_static_iid.json").is_file()
        assert (tmp_p / "sdas_quick_split_fmnist.json").is_file()

        # 4. download_rupprecht2024_recordings skips already-present non-empty files offline
        bio_tmp = tmp_p / "rupprecht"
        bio_tmp.mkdir()
        for idx in range(1, 3):
            (bio_tmp / f"FOV_excerpt_recording_{idx:02d}.tif").write_bytes(b"II*\x00")
        got_dir = datasets.download_rupprecht2024_recordings(str(bio_tmp), num_recordings=2)
        assert got_dir == str(bio_tmp)


def test_hardened_metrics_and_ptbxl_zip_parser_offline() -> None:
    """Verify Macro-F1, Forgetting/BWT, WP/TP decomposition, and offline PTB-XL ZIP parser."""
    import tempfile
    import zipfile
    import numpy as np
    from src.sdas import datasets, diagnostics, protocols
    from src.sdas.models_baselines import DenseMLP

    # 1. Exact Macro-F1 on imbalanced classes
    y_true = torch.tensor([0, 0, 0, 0, 1, 1])
    y_pred = torch.tensor([0, 0, 0, 0, 0, 1])  # cls0: tp=4,fp=1,fn=0 -> 8/9; cls1: tp=1,fp=0,fn=1 -> 2/3
    expected_f1 = 0.5 * (8.0 / 9.0 + 2.0 / 3.0)
    assert abs(diagnostics.compute_macro_f1(y_pred, y_true, num_classes=2) - expected_f1) < 1e-6

    # 2. Split Class-IL returns forgetting, bwt, task_il_avg (WP), tp_acc (TP), macro_f1
    torch.manual_seed(709)
    X_tr = torch.randn(64, 12)
    y_tr = torch.cat([torch.randint(0, 2, (32,)), torch.randint(2, 4, (32,))])
    X_te = torch.randn(32, 12)
    y_te = torch.cat([torch.randint(0, 2, (16,)), torch.randint(2, 4, (16,))])
    res_cl = protocols.eval_split_class_il(
        DenseMLP(12, 24, 4, num_layers=2), X_tr, y_tr, X_te, y_te,
        num_tasks=2, classes_per_task=2, epochs_per_task=1, batch_size=16, lr=1e-2,
    )
    for k in ("macro_f1", "forgetting", "bwt", "task_il_avg", "tp_acc"):
        assert k in res_cl, f"Missing hardened metric '{k}' in eval_split_class_il"
    assert 0.0 <= res_cl["task_il_avg"] <= 1.0 and 0.0 <= res_cl["tp_acc"] <= 1.0
    assert res_cl["class_il_avg"] <= res_cl["task_il_avg"] + 1e-6

    # 3. Static IID & Streaming return macro_f1
    res_iid = protocols.eval_static_iid(
        DenseMLP(12, 24, 4, num_layers=2), X_tr, y_tr, X_te, y_te, epochs=1, batch_size=16, lr=1e-2
    )
    assert 0.0 <= res_iid["macro_f1"] <= 1.0

    # 4. Offline PTB-XL ZIP parser (zero network, exact [N, 12, 125] shape & patient-stratified split)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "fake_ptbxl.zip"
        scp_csv = ",diagnostic,diagnostic_subclass\nNORM,1.0,NORM\nIMI,1.0,IMI\n"
        db_csv = (
            "ecg_id,strat_fold,scp_codes,filename_lr\n"
            "1,1,\"{'NORM': 100.0}\",records100/00000/00001_lr\n"
            "2,2,\"{'IMI': 80.0}\",records100/00000/00002_lr\n"
            "3,9,\"{'NORM': 100.0}\",records100/00000/00003_lr\n"
            "4,10,\"{'NORM': 100.0, 'IMI': 100.0}\",records100/00000/00004_lr\n"  # multi-label -> skipped
        )
        sig_bytes = (np.arange(1000 * 12, dtype="<i2")).tobytes()
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("ptb-xl/scp_statements.csv", scp_csv)
            zf.writestr("ptb-xl/ptbxl_database.csv", db_csv)
            for i in range(1, 5):
                zf.writestr(f"ptb-xl/records100/00000/0000{i}_lr.dat", sig_bytes)
        Xtr_e, ytr_e, Xte_e, yte_e = datasets._parse_ptbxl_zip(str(zpath), downsample=8)
        assert Xtr_e.shape == (2, 12, 125) and ytr_e.tolist() == [0, 2]
        assert Xte_e.shape == (1, 12, 125) and yte_e.tolist() == [0]
