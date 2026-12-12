"""Zero-Trust Benchmark Protocol Contracts (Spec 03 & 04)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_randint_or_hardcoded_slices_in_protocols() -> None:
    """AST/source contract: protocols.py must NEVER use torch.randint, [:512], or [:2000]."""
    proto_path = REPO_ROOT / "src" / "candidate1_mgdan" / "protocols.py"
    assert proto_path.is_file(), f"Missing canonical protocols.py: {proto_path}"
    src = proto_path.read_text(encoding="utf-8")
    for forbidden in ("torch.randint", "[:512]", "[:2000]"):
        assert forbidden not in src, f"Forbidden shortcut '{forbidden}' found in protocols.py"


def test_full_epoch_coverage_exact() -> None:
    """Every training sample 0..N-1 must be seen exactly `epochs` times (no randint subsampling)."""
    from src.candidate1_mgdan.models_native import DenseMLP
    from src.candidate1_mgdan.protocols import eval_static_iid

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
    from src.candidate1_mgdan.models_native import ContinualModelBase
    from src.candidate1_mgdan.protocols import eval_split_class_il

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
    from src.candidate1_mgdan.models_native import DenseMLP
    from src.candidate1_mgdan.protocols import eval_plasticity_stress, eval_static_iid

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
    from src.candidate1_mgdan.models_native import DenseMLP
    from src.candidate1_mgdan.protocols import eval_static_iid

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


def test_single_unified_architecture_and_track2_registry() -> None:
    """runner.py must NEVER reference legacy DeepMGDANNet/MGDANLayer and must include all 3 Track 2 Drop-Ins."""
    runner_path = REPO_ROOT / "src" / "candidate1_mgdan" / "runner.py"
    assert runner_path.is_file(), f"Missing canonical runner.py: {runner_path}"
    src = runner_path.read_text(encoding="utf-8")
    for legacy in ("DeepMGDANNet", "MGDANLayer", "TransformerMGDANClassifier"):
        assert legacy not in src, f"Legacy architecture '{legacy}' leaked into runner.py"
    for track2 in ("MLPWithAstrocyte", "TransformerWithAstrocyte", "ResNet1DWithAstrocyte"):
        assert track2 in src, f"Missing Track 2 Drop-In '{track2}' in runner.py"


def test_split_class_il_trains_all_tasks_nonzero_lr() -> None:
    """Contract: eval_split_class_il must reset LR per task so Task 1..T-1 actually train (catches lr=0 bug)."""
    import torch.nn.functional as F
    from src.candidate1_mgdan.models_native import DenseMLP
    from src.candidate1_mgdan.protocols import eval_split_class_il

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


def test_smart_cache_skips_unchanged_and_invalidates_on_cfg_change() -> None:
    """Smart SHA-256 fingerprint cache reuses unchanged baselines and invalidates when config/protocol changes."""
    import tempfile
    from src.candidate1_mgdan.models_native import DenseMLP
    from src.candidate1_mgdan.runner import _load_cached_run, _save_cached_run, compute_run_fingerprint

    m = DenseMLP(16, 32, 4, num_layers=2)
    cfg1 = {"epochs": 10, "lr": 2e-3}
    cfg2 = {"epochs": 15, "lr": 2e-3}
    fp1 = compute_run_fingerprint("track1a", "full", 0, "DenseMLP", m, cfg1)
    fp1_again = compute_run_fingerprint("track1a", "full", 0, "DenseMLP", m, cfg1)
    fp2 = compute_run_fingerprint("track1a", "full", 0, "DenseMLP", m, cfg2)
    assert fp1 == fp1_again and fp1 != fp2

    with tempfile.TemporaryDirectory() as tmp:
        _save_cached_run(tmp, "track1a", "full", 0, "DenseMLP", fp1, {"iid_acc": 0.91})
        assert _load_cached_run(tmp, "track1a", "full", 0, "DenseMLP", fp1) == {"iid_acc": 0.91}
        assert _load_cached_run(tmp, "track1a", "full", 0, "DenseMLP", fp2) is None


def test_benchmark_audit_fixes_pure_timing_memory_and_no_placeholder_gate2() -> None:
    """Verify benchmark audit fixes: pure train ms/step + consolidation_ms, packed opt memory, no placeholder Gate 2."""
    from pathlib import Path
    from src.candidate1_mgdan.diagnostics import compute_total_memory_kb
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet
    from src.candidate1_mgdan.protocols import eval_static_iid

    # 1. Pure train timing + separate consolidation_ms
    torch.manual_seed(7)
    X_tr = torch.randn(32, 16)
    y_tr = torch.randint(0, 4, (32,))
    X_te = torch.randn(16, 16)
    y_te = torch.randint(0, 4, (16,))
    net = TripartiteMGDANNet(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4, top_k=2)
    res = eval_static_iid(net, X_tr, y_tr, X_te, y_te, epochs=1, batch_size=16, lr=1e-2)
    assert "consolidation_ms" in res and res["consolidation_ms"] >= 0.0

    # 2. Packed optimizer memory bytes accounted honestly in compute_total_memory_kb
    opt = net.build_optimizer(lr=1e-2, weight_decay=1e-4)
    net.train()
    loss = torch.nn.functional.cross_entropy(net(X_tr[:16]), y_tr[:16])
    loss.backward()
    opt.step()
    assert opt.extra_memory_bytes() > 0
    mem = compute_total_memory_kb(net, opt)
    assert mem["opt_and_grad_kb"] > opt.extra_memory_bytes() / 1024.0

    # 3. Zero fake {"placeholder": 0.01} in runner.py & valid Colab notebook JSON
    runner_src = (Path(__file__).resolve().parent.parent / "src" / "candidate1_mgdan" / "runner.py").read_text(encoding="utf-8")
    assert '"placeholder": 0.01' not in runner_src
    import json
    nb = json.load((Path(__file__).resolve().parent.parent / "notebooks" / "mgdan_colab_benchmarks.ipynb").open(encoding="utf-8"))
    # Cell count is pinned: 1 header + 13 cells (Track 3 ablation, fidelity
    # math-checks, --record runbook+generator added in E3-đợt-2/E4; update
    # this pin deliberately, never drift).
    assert len(nb["cells"]) == 14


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
    """Mọi baseline có math-fidelity test phải nằm trong registry của harness."""
    bf = _load_baseline_fidelity_module()
    for name in ("Online-EWC", "SI", "RanPAC", "CBP", "XdG+SI"):
        assert name in bf.BASELINE_REGISTRY, f"{name} thiếu trong BASELINE_REGISTRY"
        assert bf.BASELINE_REGISTRY[name]["math_check"].startswith("test_")


def test_track3_lifecycle_ablation_suite_registered_and_flags_propagate() -> None:
    """E4: track3_lifecycle_ablation must be a registered suite; each lifecycle flag must
    actually change the corresponding mechanism (not a no-op label)."""
    import src.candidate1_mgdan.runner as runner
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet
    from src.candidate1_mgdan.syncytium import DynamicSpineSyncytiumLayer

    assert "track3_lifecycle_ablation" in runner.ALL_SUITES

    torch.manual_seed(701)
    full = TripartiteMGDANNet(16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2)
    no_struct = TripartiteMGDANNet(
        16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2, use_structural_plasticity=False
    )
    no_cascade = TripartiteMGDANNet(
        16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2, use_cascade_optimizer=False
    )

    # Flag propagation: layer-level + model-level
    assert all(blk.use_structural_updates for blk in full.blocks)
    assert all(not blk.use_structural_updates for blk in no_struct.blocks)
    assert isinstance(full.build_optimizer(1e-3), __import__("src.candidate1_mgdan.syncytium", fromlist=["HomeostaticCascadeOptimizer"]).HomeostaticCascadeOptimizer)
    assert not isinstance(no_cascade.build_optimizer(1e-3), __import__("src.candidate1_mgdan.syncytium", fromlist=["HomeostaticCascadeOptimizer"]).HomeostaticCascadeOptimizer)

    # Structural OFF must freeze A_owner through a full forward/backward/step cycle,
    # while FULL may legitimately change it (grow/prune) — assert the OFF case is exact.
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    a_before = [blk.A_owner.clone() for blk in no_struct.blocks]
    for _ in range(3):
        logits = no_struct(x)
        loss = nn.functional.cross_entropy(logits, y) + no_struct.compute_extra_loss(x, logits)
        loss.backward()
        no_struct.post_backward_gate()
        no_struct.post_step_update()
        no_struct.set_last_loss(loss.detach())
    for blk, a0 in zip(no_struct.blocks, a_before):
        assert torch.equal(blk.A_owner, a0), "use_structural_plasticity=False failed to freeze A_owner"

    # Direct layer-level check: DynamicSpineSyncytiumLayer honors use_structural_updates
    lay = DynamicSpineSyncytiumLayer(d_in=8, d_out=8, num_territories=4, num_spines=16, top_k=2,
                                     use_structural_updates=False)
    assert lay.use_structural_updates is False
