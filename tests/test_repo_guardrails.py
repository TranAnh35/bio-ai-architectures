"""Executable repository guardrails replacing prose rules in GEMINI.md.

Mechanically enforces:
- No versioned duplicate modules (*_v2.py, *_v3.py, ...) under src/.
- Lean 4 formal proofs under formal/ have 0 sorry, 0 admit, 0 custom axioms, and full import coverage.
- Memory footprint profiling counts auxiliary register_buffer states.
- 4-axis Pareto & diagnostic metrics contract exists in diagnostics & protocols.
- Zero .item() CUDA syncs in TripartiteAstrocyteSyncytium hot routing.
- Zero label leakage at eval() (bit-exact invariance when targets passed).
- Context hygiene: GEMINI.md <= 2000 bytes, zero dead legacy research/*.md bloat.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

import torch

from src.candidate1_mgdan import diagnostics, protocols
from src.candidate1_mgdan.baselines_cl import AGEM
from src.candidate1_mgdan.models_native import TripartiteMGDANNet
from src.candidate1_mgdan.p3_syncytium import P3Layer, P3Net
from src.candidate1_mgdan.syncytium import (
    AstrocyticAssociativeReadout,
    DynamicSpineSyncytiumLayer,
    HomeostaticCascadeOptimizer,
    MetaplasticAdamW,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_lean_comments(source: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    return re.sub(r"--.*?$", "", no_block, flags=re.MULTILINE)


def test_rule8_no_versioned_duplicate_modules_in_src() -> None:
    """Canonical modules only under src/; forbid *_v2.py, *_v3.py, etc."""
    src_dir = REPO_ROOT / "src"
    assert src_dir.is_dir()
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in src_dir.rglob("*.py")
        if "__pycache__" not in p.parts and re.search(r"_v\d+\.py$", p.name, flags=re.IGNORECASE)
    ]
    assert not offenders, f"Versioned duplicate modules found in src/: {offenders}"


def test_rule10_lean4_zero_sorry_zero_custom_axioms_and_all_imported() -> None:
    """Lean 4 + Mathlib files must have 0 sorry/admit, 0 custom axioms, 0 dead placeholders,
    use official Mathlib ℝ (no toy OrderedScalar), and import all Level 2-3 modules."""
    formal_root = REPO_ROOT / "formal" / "mgdan"
    lakefile = (formal_root / "lakefile.toml").read_text(encoding="utf-8")
    assert 'name = "mathlib"' in lakefile, "formal/mgdan/lakefile.toml must depend on official Mathlib"

    root_lean = formal_root / "MGDAN.lean"
    mod_dir = formal_root / "MGDAN"
    lean_files = [root_lean] + sorted(mod_dir.glob("*.lean"))
    assert len(lean_files) > 1

    sorry_hits, axiom_hits, placeholder_hits, toy_ring_hits = [], [], [], []
    for lf in lean_files:
        cleaned = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        rel = str(lf.relative_to(REPO_ROOT))
        if re.search(r"\b(sorry|admit)\b", cleaned):
            sorry_hits.append(rel)
        if re.search(r"^\s*axiom\b", cleaned, flags=re.MULTILINE):
            axiom_hits.append(rel)
        if re.search(r"\|\|\s*false\b|&&\s*true\b", cleaned):
            placeholder_hits.append(rel)
        if re.search(r"\bclass\s+OrderedScalar\b", cleaned):
            toy_ring_hits.append(rel)
    assert not sorry_hits, f"Lean 4 sorry/admit found in: {sorry_hits}"
    assert not axiom_hits, f"Custom Lean 4 axiom found in: {axiom_hits}"
    assert not placeholder_hits, f"Dead placeholder boolean logic found in Lean: {placeholder_hits}"
    assert not toy_ring_hits, f"Custom toy OrderedScalar ring forbidden; use Mathlib ℝ: {toy_ring_hits}"

    basic_cleaned = _strip_lean_comments((mod_dir / "Basic.lean").read_text(encoding="utf-8"))
    assert "import Mathlib" in basic_cleaned, "MGDAN/Basic.lean must import Mathlib"

    prim_cleaned = _strip_lean_comments((mod_dir / "Primitives.lean").read_text(encoding="utf-8"))
    assert "hSubAdd" not in prim_cleaned, "Tautological cancellation hypothesis hSubAdd forbidden on Mathlib ℝ"

    root_text = _strip_lean_comments(root_lean.read_text(encoding="utf-8"))
    missing = [f"import MGDAN.{lf.stem}" for lf in sorted(mod_dir.glob("*.lean")) if f"import MGDAN.{lf.stem}" not in root_text]
    assert not missing, f"Lean modules missing from MGDAN.lean: {missing}"

    for required_mod in (
        "Expressivity",
        "MemoryGeometry",
        "VariationalDynamics",
        "MultiTimescaleCascade",
        "PlasticityStability",
        "OptimizationAndScaling",
        "ClosedLoopControl",
    ):
        assert (mod_dir / f"{required_mod}.lean").is_file(), f"Missing core 1-to-1 Lean module: {required_mod}.lean"
        assert f"import MGDAN.{required_mod}" in root_text, f"{required_mod} not imported in MGDAN.lean"


def test_rule3_auxiliary_buffers_included_in_memory_footprint() -> None:
    """Total memory accounting must include auxiliary register_buffer states."""
    net = TripartiteMGDANNet(d_in=32, d_model=32, d_out=8, num_layers=2, num_territories=8)
    opt = torch.optim.SGD(net.parameters(), lr=1e-2)
    mem = diagnostics.compute_total_memory_kb(net, opt)
    assert mem["buffers_kb"] > 0.0
    assert abs(mem["total_kb"] - (mem["weights_kb"] + mem["buffers_kb"] + mem["opt_and_grad_kb"])) < 1e-6


def test_rule4_pareto_and_diagnostics_contract() -> None:
    """Mandatory 4-axis Pareto metrics, AuditStamp, and evaluate_gates must remain wired."""
    for fn_name in (
        "compute_dormant_ratio", "compute_effective_rank", "compute_total_memory_kb",
        "compute_ci95", "welch_t_test_pvalue", "audit_benchmark_run", "evaluate_gates",
    ):
        assert callable(getattr(diagnostics, fn_name, None)), f"diagnostics.py missing {fn_name}"

    proto_src = (REPO_ROOT / "src" / "candidate1_mgdan" / "protocols.py").read_text(encoding="utf-8")
    for k in ("ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank", "audit_stamp"):
        assert k in proto_src, f"protocols.py missing required key: {k}"


def test_always_loaded_rules_size_budget() -> None:
    """Context hygiene: Keep minimal root GEMINI.md concise (<= 2000 bytes after blinded ablation pruning)."""
    gemini_md = REPO_ROOT / "GEMINI.md"
    assert gemini_md.is_file()
    assert gemini_md.stat().st_size <= 2000


def test_tripartite_zero_item_in_route() -> None:
    """Mechanically enforce zero host-device sync calls (.item/.tolist/.cpu/.numpy) across ALL hot paths."""
    forbidden_syncs = {"item", "tolist", "cpu", "numpy"}
    for fn in (
        DynamicSpineSyncytiumLayer.route,
        DynamicSpineSyncytiumLayer._vectorized_key_update,
        DynamicSpineSyncytiumLayer.forward,
        DynamicSpineSyncytiumLayer.post_step_update,
        AstrocyticAssociativeReadout.forward,
        MetaplasticAdamW.step,
        HomeostaticCascadeOptimizer.step,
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


def test_no_deprecated_or_unvectorized_hot_path_patterns() -> None:
    """Mechanically enforce modern vectorized PyTorch (zero legacy .data/Variable & zero Python loops in hot layer ops)."""
    for rel in ("syncytium.py", "models_native.py", "models_dropin.py"):
        src_path = REPO_ROOT / "src" / "candidate1_mgdan" / rel
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        legacy_hits = [
            (node.lineno, ".data")
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "data"
        ]
        var_hits = [
            (node.lineno, "Variable")
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ((isinstance(node.func, ast.Name) and node.func.id == "Variable")
                 or (isinstance(node.func, ast.Attribute) and node.func.attr == "Variable"))
        ]
        assert not legacy_hits, f"Deprecated .data access in {rel}: {legacy_hits}"
        assert not var_hits, f"Deprecated torch.autograd.Variable in {rel}: {var_hits}"

    for fn in (
        DynamicSpineSyncytiumLayer.route,
        DynamicSpineSyncytiumLayer._vectorized_key_update,
        DynamicSpineSyncytiumLayer.forward,
        DynamicSpineSyncytiumLayer.post_step_update,
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for_loops = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.For)]
        assert not for_loops, f"Unvectorized Python for-loop in hot path {fn.__qualname__} at lines {for_loops}"


def test_tripartite_eval_ignores_targets_bit_exact() -> None:
    """Mechanically enforce zero label leakage at eval(): targets passed in eval() must be bit-exact no-op."""
    torch.manual_seed(77)
    net = TripartiteMGDANNet(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4)
    net.eval()
    x = torch.randn(6, 16)
    fake_y = torch.tensor([0, 1, 2, 3, 0, 1])
    keys_before = net.syncytium.keys.clone()
    with torch.no_grad():
        assert torch.equal(net(x), net(x, targets=fake_y))
    assert torch.equal(net.syncytium.keys, keys_before)


def test_no_legacy_research_md_bloat() -> None:
    """Prevent dead historical v1-v8 markdown prose from re-accumulating in research/."""
    legacy_dir = REPO_ROOT / "research" / "candidate1_dendritic_astrocyte"
    if legacy_dir.is_dir():
        assert len(list(legacy_dir.glob("*.md"))) == 0


def test_architecture_import_boundaries_and_no_dead_legacy_apis() -> None:
    """Enforce clean module boundaries (baselines isolated from syncytium; core ops isolated from datasets/runner)
    and forbid dead legacy APIs (BoundedEnergyReadout) from creeping back into syncytium.py."""
    pkg = REPO_ROOT / "src" / "candidate1_mgdan"

    def _imported_modules(py_file: Path) -> set[str]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        return mods

    # 1. Core bio-operators must stay pure (no datasets, protocols, or runner dependencies)
    for core_name in ("syncytium.py", "p3_syncytium.py"):
        core_imports = _imported_modules(pkg / core_name)
        for forbidden in ("datasets", "protocols", "runner"):
            assert not any(forbidden in m for m in core_imports), f"{core_name} must not import {forbidden}: {core_imports}"

    # 2. All baseline modules must remain 100% isolated from candidate1 syncytium / drop-in wrappers
    for base_file in sorted(pkg.glob("baselines_*.py")):
        b_imports = _imported_modules(base_file)
        for forbidden in ("syncytium", "models_dropin", "runner"):
            assert not any(forbidden in m for m in b_imports), (
                f"Baseline {base_file.name} leaked dependency on {forbidden}: {b_imports}"
            )

    # 3. Dead legacy APIs must not return to syncytium.py
    sync_src = (pkg / "syncytium.py").read_text(encoding="utf-8")
    assert "class BoundedEnergyReadout" not in sync_src, "Dead legacy BoundedEnergyReadout must stay deleted"
    assert "def michaelis_menten_readout" not in sync_src, "Dead legacy michaelis_menten_readout must stay deleted"


def test_lean_contract_map_symbols_resolve() -> None:
    """Every Lean theorem, Python symbol, and test in formal/mgdan/contract_map.json must resolve."""
    import importlib
    import json

    cmap_path = REPO_ROOT / "formal" / "mgdan" / "contract_map.json"
    assert cmap_path.is_file(), f"Missing {cmap_path}"
    data = json.loads(cmap_path.read_text(encoding="utf-8"))
    contracts = data.get("contracts", [])
    assert len(contracts) >= 8

    for row in contracts:
        lean_file = REPO_ROOT / "formal" / "mgdan" / row["lean_module"]
        assert lean_file.is_file(), f"Missing Lean module: {lean_file}"
        lean_text = lean_file.read_text(encoding="utf-8")
        assert row["lean_theorem"] in lean_text, (
            f"Lean theorem {row['lean_theorem']} not found in {row['lean_module']}"
        )

        mod_name, attr_path = row["python_symbol"].split(":", 1)
        obj = importlib.import_module(mod_name)
        for part in attr_path.split("."):
            assert hasattr(obj, part), f"Python symbol {row['python_symbol']} missing attribute {part}"
            obj = getattr(obj, part)

        test_rel, test_fn = row["test"].split(":", 1)
        test_file = REPO_ROOT / test_rel
        assert test_file.is_file(), f"Missing test file: {test_file}"
        assert f"def {test_fn}" in test_file.read_text(encoding="utf-8"), (
            f"Test function {test_fn} not found in {test_rel}"
        )


def test_docs_hygiene_no_file_urls_or_ci_traps() -> None:
    """Forbid local file:/// URLs and CI-breaking research/*.md instructions in live docs."""
    md_paths = (
        [REPO_ROOT / "README.md", REPO_ROOT / "formal" / "mgdan" / "README.md"]
        + sorted((REPO_ROOT / "docs").rglob("*.md"))
        + sorted((REPO_ROOT / ".agents" / "skills").rglob("*.md"))
    )
    file_url_hits = []
    ci_trap_hits = []
    for p in md_paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(REPO_ROOT))
        if "file:///" in txt:
            file_url_hits.append(rel)
        if "research/<candidate>/gate_decisions.md" in txt:
            ci_trap_hits.append(rel)
    assert not file_url_hits, f"Local file:/// URLs found in docs: {file_url_hits}"
    assert not ci_trap_hits, f"CI-violating research/<candidate>/gate_decisions.md path found in: {ci_trap_hits}"


def test_evaluate_gates_reports_speed_ratio_without_hard_speed_fail() -> None:
    """Speed is reported as a Pareto metric (`speed_ratio`), not a hard fail gate."""
    res_slow = diagnostics.evaluate_gates(0.70, 0.70, 20.0, 2.0, {"astro": 0.05})
    assert res_slow["gate1_pass"] is True
    assert res_slow["gate2_pass"] is True
    assert res_slow["failures"] == []
    assert abs(float(res_slow["speed_ratio"]) - 10.0) < 1e-6

    res_low_acc = diagnostics.evaluate_gates(0.65, 0.70, 1.0, 2.0, {"astro": 0.05})
    assert res_low_acc["gate1_pass"] is False
    assert any("Gate1-Accuracy FAIL" in f for f in res_low_acc["failures"])


def test_p3_parameter_budget_whitelist_exact() -> None:
    """Mechanically enforce frozen P3Layer.__init__ parameter whitelist (2 physical params: tau, alpha)."""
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
    actual = set(inspect.signature(P3Layer.__init__).parameters.keys())
    assert actual == expected, f"P3Layer.__init__ drifted from frozen whitelist: {actual ^ expected}"


def test_p3_hot_path_zero_sync_zero_legacy_zero_loops() -> None:
    """Mechanically enforce zero host-device sync, zero .data/Variable, and zero Python loops in P3Layer."""
    forbidden_syncs = {"item", "tolist", "cpu", "numpy"}
    for fn in (P3Layer.forward, P3Layer.post_backward_gate, P3Layer.post_step_update, P3Net.forward, P3Net.compute_task_loss):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        sync_calls = [
            (node.lineno, node.func.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in forbidden_syncs
        ]
        assert not sync_calls, f"Forbidden host-device sync in {fn.__qualname__}: {sync_calls}"
        if fn in (P3Layer.forward, P3Layer.post_backward_gate, P3Layer.post_step_update):
            for_loops = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.For)]
            assert not for_loops, f"Unvectorized Python for-loop in {fn.__qualname__}: {for_loops}"

    src_path = REPO_ROOT / "src" / "candidate1_mgdan" / "p3_syncytium.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    legacy_hits = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "data"]
    assert not legacy_hits, f"Deprecated .data access in p3_syncytium.py at lines {legacy_hits}"


def test_p3_zero_shortcut_and_eval_invariance() -> None:
    """Enforce zero raw-input shortcut, zero Ridge/G_gram crutch, and bit-exact eval invariance."""
    torch.manual_seed(11)
    net = P3Net(d_in=16, d_model=24, d_out=6, num_layers=2, num_astrocytes=4)
    for mod in net.modules():
        assert not hasattr(mod, "G_gram"), "P3Net must not contain Ridge G_gram shortcut"
        assert not isinstance(mod, AstrocyticAssociativeReadout), "P3Net must not use AstrocyticAssociativeReadout"

    # Exercise online prototype path so _has_proto = True, then verify eval invariance & zero shortcut
    net.train()
    x_tr = torch.randn(5, 16)
    y_tr = torch.tensor([0, 1, 2, 3, 4])
    _ = net.compute_task_loss(net(x_tr), y_tr)
    assert net._has_proto is True

    net.eval()
    x = torch.randn(5, 16)
    fake_y = torch.tensor([0, 1, 2, 3, 4])
    u0 = [layer.U.clone() for layer in net.layers]
    a0 = [layer.a.clone() for layer in net.layers]
    p0 = net.proto.clone()
    pc0 = net.proto_count.clone()
    with torch.no_grad():
        out_no_y = net(x)
        out_with_y = net(x, targets=fake_y)
        assert torch.equal(out_no_y, out_with_y)
    for layer, u_prev, a_prev in zip(net.layers, u0, a0):
        assert torch.equal(layer.U, u_prev)
        assert torch.equal(layer.a, a_prev)
    assert torch.equal(net.proto, p0)
    assert torch.equal(net.proto_count, pc0)

    # Zeroing hidden W must zero the output completely (proving zero raw-input x_hat bypass)
    with torch.no_grad():
        net.layers[0].W.zero_()
        assert torch.equal(net(x), torch.zeros(5, 6))
