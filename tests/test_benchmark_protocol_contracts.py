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


def test_track3_lifecycle_ablation_suite_registered_and_flags_propagate() -> None:
    """E4: track3_lifecycle_ablation registered, flags propagate, and associative_eval is decoupled."""
    import src.candidate1_mgdan.runner as runner
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet
    from src.candidate1_mgdan.syncytium import DynamicSpineSyncytiumLayer, HomeostaticCascadeOptimizer

    assert "track3_lifecycle_ablation" in runner.ALL_SUITES

    torch.manual_seed(701)
    full = TripartiteMGDANNet(16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2)
    no_struct = TripartiteMGDANNet(
        16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2, use_structural_plasticity=False
    )
    no_cascade = TripartiteMGDANNet(
        16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2, use_cascade_optimizer=False
    )
    no_meta = TripartiteMGDANNet(
        16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2, use_metabolic_gate=False
    )
    no_astro = TripartiteMGDANNet(
        16, 32, 4, num_layers=2, num_territories=8, rank=8, top_k=2, use_astrocyte=False
    )

    # Decoupling contract: disabling MetabolicBudget or AstrocyteCore must NOT secretly disable AssociativeReadout!
    assert no_meta.readout.use_associative_eval is True
    assert no_astro.readout.use_associative_eval is True

    assert all(blk.use_structural_updates for blk in full.blocks)
    assert all(not blk.use_structural_updates for blk in no_struct.blocks)
    assert isinstance(full.build_optimizer(1e-3), HomeostaticCascadeOptimizer)
    assert not isinstance(no_cascade.build_optimizer(1e-3), HomeostaticCascadeOptimizer)

    # Run enough steps (> astro_stride) with opt.step() so structural updates can fire on `full` while `no_struct` stays frozen
    x = torch.randn(8, 16)
    y = torch.randint(0, 4, (8,))
    a_before_no_struct = [blk.A_owner.clone() for blk in no_struct.blocks]
    opt_ns = no_struct.build_optimizer(1e-2)
    for _ in range(10):
        opt_ns.zero_grad(set_to_none=True)
        logits = no_struct(x)
        loss = nn.functional.cross_entropy(logits, y) + no_struct.compute_extra_loss(x, logits)
        loss.backward()
        no_struct.post_backward_gate()
        opt_ns.step()
        no_struct.set_last_loss(loss.detach())
        no_struct.post_step_update()
    for blk, a0 in zip(no_struct.blocks, a_before_no_struct):
        assert torch.equal(blk.A_owner, a0), "use_structural_plasticity=False failed to freeze A_owner"

    lay = DynamicSpineSyncytiumLayer(
        d_in=8, d_out=8, num_territories=4, num_spines=16, top_k=2, use_structural_updates=False
    )
    assert lay.use_structural_updates is False


def test_eval_split_class_il_zero_task_id_leakage_by_default() -> None:
    """Strict Class-IL must NOT call set_task_id during eval unless allow_task_id_eval=True, and must return AIA."""
    from src.candidate1_mgdan.models_native import ContinualModelBase
    from src.candidate1_mgdan.protocols import eval_split_class_il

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
    from src.candidate1_mgdan.baselines_cl import ACIL, CosineNCM, DER
    from src.candidate1_mgdan.models_native import DenseMLP, TripartiteMGDANNet
    from src.candidate1_mgdan.protocols import eval_boundary_free_stream

    torch.manual_seed(703)
    X_tr = torch.randn(80, 16)
    y_tr = torch.repeat_interleave(torch.arange(4), 20)
    X_te = torch.randn(40, 16)
    y_te = torch.repeat_interleave(torch.arange(4), 10)

    for model in (
        TripartiteMGDANNet(16, 16, 4, num_layers=2, num_territories=4, num_spines=16, top_k=2),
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
    """Matched MLP, ActiveDendrites, and 2-layer CBP must stay within <= 5% trainable params of TripartiteMGDANNet."""
    from src.candidate1_mgdan.baselines_bio import ActiveDendrites
    from src.candidate1_mgdan.baselines_cl import CBP
    from src.candidate1_mgdan.models_native import DenseMLP, TripartiteMGDANNet, match_mlp_hidden
    from src.candidate1_mgdan.runner import match_active_dendrites_hidden

    tri_c100 = TripartiteMGDANNet(512, 256, 100, num_layers=2, num_territories=20, rank=16, top_k=4)
    p_c100 = tri_c100.memory_audit()["total_trainable"]
    h_mlp = match_mlp_hidden(p_c100, 512, 100, num_layers=2)
    h_ad = match_active_dendrites_hidden(p_c100, 512, 100, num_segments=8)
    for m in (DenseMLP(512, h_mlp, 100, num_layers=2), ActiveDendrites(512, h_ad, 100, num_segments=8)):
        rel = abs(m.memory_audit()["total_trainable"] - p_c100) / p_c100
        assert rel <= 0.05, f"{type(m).__name__} CIFAR-100 param mismatch {rel*100:.1f}% > 5%"

    tri_pm = TripartiteMGDANNet(784, 128, 10, num_layers=2, num_territories=16, rank=16, top_k=4)
    p_pm = tri_pm.memory_audit()["total_trainable"]
    h_pm = match_mlp_hidden(p_pm, 784, 10, num_layers=2)
    cbp = CBP(784, h_pm, 10, num_layers=2)
    rel_cbp = abs(cbp.memory_audit()["total_trainable"] - p_pm) / p_pm
    assert rel_cbp <= 0.05, f"2-layer CBP Permuted-MNIST param mismatch {rel_cbp*100:.1f}% > 5%"
