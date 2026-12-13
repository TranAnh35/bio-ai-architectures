"""Executable repository guardrails for SDAS (Superposed Dendrite-Astrocyte Syncytium).

Mechanically enforces:
- No versioned duplicate modules (*_v2.py, *_v3.py, ...) under src/.
- Lean 4 formal proofs under formal/mgdan/ have 0 sorry, 0 admit, 0 custom axioms, and full import coverage.
- Memory footprint profiling counts auxiliary register_buffer states.
- 4-axis Pareto & diagnostic metrics contract exists (speed reported as speed_ratio, not hard fail).
- Frozen `SyncytiumLayer.__init__` parameter whitelist (2 physical params: tau, alpha).
- Zero host-device sync (.item/.tolist/.cpu/.numpy), zero .data, zero Python loops in hot paths.
- Zero raw-input x_hat shortcut & bit-exact eval() invariance when targets passed.
- Context hygiene: GEMINI.md <= 2000 bytes, zero file:/// URLs in docs, clean import boundaries.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

import torch

from src.sdas import diagnostics, protocols
from src.sdas.baselines_cl import AGEM
from src.sdas.syncytium import SDASNet, SyncytiumLayer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_lean_comments(source: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    return re.sub(r"--.*?$", "", no_block, flags=re.MULTILINE)


def test_no_versioned_duplicate_modules_in_src() -> None:
    src_dir = REPO_ROOT / "src"
    assert src_dir.is_dir()
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in src_dir.rglob("*.py")
        if "__pycache__" not in p.parts and re.search(r"_v\d+\.py$", p.name, flags=re.IGNORECASE)
    ]
    assert not offenders, f"Versioned duplicate modules found in src/: {offenders}"


def test_lean4_sdas_theorems_zero_sorry_zero_axioms_and_imported() -> None:
    formal_root = REPO_ROOT / "formal" / "mgdan"
    lakefile = (formal_root / "lakefile.toml").read_text(encoding="utf-8")
    assert 'name = "mathlib"' in lakefile

    root_lean = formal_root / "MGDAN.lean"
    mod_dir = formal_root / "MGDAN"
    lean_files = [root_lean] + sorted(mod_dir.glob("*.lean"))
    assert (mod_dir / "Basic.lean").is_file()
    assert (mod_dir / "SDASTheorems.lean").is_file()

    for lf in lean_files:
        cleaned = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        rel = str(lf.relative_to(REPO_ROOT))
        assert not re.search(r"\b(sorry|admit)\b", cleaned), f"Lean sorry/admit found in {rel}"
        assert not re.search(r"^\s*axiom\b", cleaned, flags=re.MULTILINE), f"Custom axiom found in {rel}"

    root_text = _strip_lean_comments(root_lean.read_text(encoding="utf-8"))
    for lf in sorted(mod_dir.glob("*.lean")):
        assert f"import MGDAN.{lf.stem}" in root_text, f"MGDAN.{lf.stem} missing from MGDAN.lean"


def test_auxiliary_buffers_included_in_memory_footprint() -> None:
    net = SDASNet(d_in=32, d_model=32, d_out=8, num_layers=2, num_astrocytes=8)
    opt = torch.optim.SGD(net.parameters(), lr=1e-2)
    mem = diagnostics.compute_total_memory_kb(net, opt)
    assert mem["buffers_kb"] > 0.0
    assert abs(mem["total_kb"] - (mem["weights_kb"] + mem["buffers_kb"] + mem["opt_and_grad_kb"])) < 1e-6


def test_pareto_and_diagnostics_contract() -> None:
    for fn_name in (
        "compute_dormant_ratio",
        "compute_effective_rank",
        "compute_total_memory_kb",
        "compute_ci95",
        "welch_t_test_pvalue",
        "audit_benchmark_run",
        "evaluate_gates",
    ):
        assert callable(getattr(diagnostics, fn_name, None))

    proto_src = (REPO_ROOT / "src" / "sdas" / "protocols.py").read_text(encoding="utf-8")
    for k in ("ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank", "audit_stamp"):
        assert k in proto_src


def test_always_loaded_rules_size_budget() -> None:
    gemini_md = REPO_ROOT / "GEMINI.md"
    assert gemini_md.is_file()
    assert gemini_md.stat().st_size <= 2000


def test_sdas_parameter_budget_whitelist_exact() -> None:
    expected = {
        "self",
        "d_in",
        "d_out",
        "num_astrocytes",
        "is_output",
        "tau",
        "alpha",
        "use_modulation",
        "use_interlaminar",
    }
    actual = set(inspect.signature(SyncytiumLayer.__init__).parameters.keys())
    assert actual == expected, f"SyncytiumLayer.__init__ drifted from frozen whitelist: {actual ^ expected}"


def test_sdas_hot_path_zero_sync_zero_legacy_zero_loops() -> None:
    forbidden_syncs = {"item", "tolist", "cpu", "numpy"}
    for fn in (
        SyncytiumLayer.forward,
        SyncytiumLayer.post_backward_gate,
        SyncytiumLayer.post_step_update,
        SDASNet.forward,
        SDASNet.compute_task_loss,
        protocols._train_step,
        AGEM.post_backward_gate,
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        sync_calls = [
            (node.lineno, node.func.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in forbidden_syncs
        ]
        assert not sync_calls, f"Forbidden host-device sync in {fn.__qualname__}: {sync_calls}"
        if fn in (SyncytiumLayer.forward, SyncytiumLayer.post_backward_gate, SyncytiumLayer.post_step_update):
            for_loops = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.For)]
            assert not for_loops, f"Unvectorized Python for-loop in {fn.__qualname__}: {for_loops}"

    src_path = REPO_ROOT / "src" / "sdas" / "syncytium.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    legacy_hits = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "data"]
    assert not legacy_hits, f"Deprecated .data access in src/sdas/syncytium.py at lines {legacy_hits}"


def test_sdas_zero_shortcut_and_eval_invariance() -> None:
    torch.manual_seed(11)
    net = SDASNet(d_in=16, d_model=24, d_out=6, num_layers=2, num_astrocytes=4)
    for mod in net.modules():
        assert not hasattr(mod, "G_gram"), "SDASNet must not contain Ridge G_gram shortcut"

    net.train()
    _ = net.compute_task_loss(net(torch.randn(5, 16)), torch.tensor([0, 1, 2, 3, 4]))
    assert net._has_proto is True

    net.eval()
    x = torch.randn(5, 16)
    fake_y = torch.tensor([0, 1, 2, 3, 4])
    u0 = [layer.U.clone() for layer in net.layers]
    a0 = [layer.a.clone() for layer in net.layers]
    p0, pc0, cov0 = net.proto.clone(), net.proto_count.clone(), net.cov_ema.clone()
    with torch.no_grad():
        assert torch.equal(net(x), net(x, targets=fake_y))
    for layer, u_prev, a_prev in zip(net.layers, u0, a0):
        assert torch.equal(layer.U, u_prev) and torch.equal(layer.a, a_prev)
    assert torch.equal(net.proto, p0) and torch.equal(net.proto_count, pc0) and torch.equal(net.cov_ema, cov0)

    with torch.no_grad():
        net.layers[0].W.zero_()
        assert torch.equal(net(x), torch.zeros(5, 6))


def test_architecture_import_boundaries() -> None:
    pkg = REPO_ROOT / "src" / "sdas"

    def _imported_modules(py_file: Path) -> set[str]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        return mods

    sync_imports = _imported_modules(pkg / "syncytium.py")
    for forbidden in ("datasets", "protocols", "runner"):
        assert not any(forbidden in m for m in sync_imports)

    for base_file in sorted(pkg.glob("baselines_*.py")):
        b_imports = _imported_modules(base_file)
        for forbidden in ("syncytium", "runner"):
            assert not any(forbidden in m for m in b_imports)


def test_docs_hygiene_no_file_urls_or_ci_traps() -> None:
    md_paths = (
        [REPO_ROOT / "README.md", REPO_ROOT / "formal" / "mgdan" / "README.md"]
        + sorted((REPO_ROOT / "docs").rglob("*.md"))
        + sorted((REPO_ROOT / ".agents" / "skills").rglob("*.md"))
    )
    for p in md_paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        assert "file:///" not in txt, f"Local file:/// URL found in {p}"
        assert "research/<candidate>/gate_decisions.md" not in txt


def test_evaluate_gates_reports_speed_ratio_without_hard_speed_fail() -> None:
    res_slow = diagnostics.evaluate_gates(0.70, 0.70, 20.0, 2.0, {"astro": 0.05})
    assert res_slow["gate1_pass"] is True and res_slow["gate2_pass"] is True
    assert res_slow["failures"] == []
    assert abs(float(res_slow["speed_ratio"]) - 10.0) < 1e-6

    res_low_acc = diagnostics.evaluate_gates(0.65, 0.70, 1.0, 2.0, {"astro": 0.05})
    assert res_low_acc["gate1_pass"] is False
