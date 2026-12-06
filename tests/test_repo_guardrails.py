"""Executable repository guardrails replacing prose rules in GEMINI.md & bio-ai-research-standards.md.

Mechanically enforces:
- Rule 8: No versioned duplicate modules (*_v2.py, *_v3.py, ...) under src/.
- Rule 10: Lean 4 formal proofs under formal/ have 0 sorry, 0 admit, 0 custom axioms,
  and all modules under formal/mgdan/MGDAN/ are imported in formal/mgdan/MGDAN.lean.
- Rule 3: Memory footprint profiling counts auxiliary buffers (register_buffer states).
- Rule 4: 4-axis Pareto & diagnostic metrics contract exists in diagnostics & colab_runner.
- Context hygiene: Combined always-loaded rules stay within strict byte budget.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from src.candidate1_mgdan import diagnostics
from src.candidate1_mgdan.config import MGDANConfig
from src.candidate1_mgdan.mgdan_layer import MGDANLayer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_lean_comments(source: str) -> str:
    """Remove Lean 4 block comments (/- ... -/) and line comments (-- ...)."""
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    no_line = re.sub(r"--.*?$", "", no_block, flags=re.MULTILINE)
    return no_line


def test_rule8_no_versioned_duplicate_modules_in_src() -> None:
    """Rule 8: Canonical modules only under src/; forbid *_v2.py, *_v3.py, etc."""
    src_dir = REPO_ROOT / "src"
    assert src_dir.is_dir(), f"Missing src directory: {src_dir}"

    offenders = []
    for path in src_dir.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        if re.search(r"_v\d+\.py$", path.name, flags=re.IGNORECASE):
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert not offenders, f"Versioned duplicate modules found in src/: {offenders}"


def test_rule10_lean4_zero_sorry_zero_custom_axioms_and_all_imported() -> None:
    """Rule 10: Lean 4 files must have 0 sorry/admit, 0 custom axioms, and full import coverage."""
    formal_root = REPO_ROOT / "formal" / "mgdan"
    root_lean = formal_root / "MGDAN.lean"
    mod_dir = formal_root / "MGDAN"
    assert root_lean.is_file(), f"Missing root Lean file: {root_lean}"
    assert mod_dir.is_dir(), f"Missing Lean module directory: {mod_dir}"

    lean_files = [root_lean] + sorted(mod_dir.glob("*.lean"))
    assert len(lean_files) > 1, "No Lean module files found under formal/mgdan/MGDAN/"

    sorry_hits = []
    axiom_hits = []
    for lf in lean_files:
        cleaned = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        if re.search(r"\b(sorry|admit)\b", cleaned):
            sorry_hits.append(str(lf.relative_to(REPO_ROOT)))
        if re.search(r"^\s*axiom\b", cleaned, flags=re.MULTILINE):
            axiom_hits.append(str(lf.relative_to(REPO_ROOT)))

    assert not sorry_hits, f"Lean 4 sorry/admit found in: {sorry_hits}"
    assert not axiom_hits, f"Custom Lean 4 axiom declaration found in: {axiom_hits}"

    root_text = _strip_lean_comments(root_lean.read_text(encoding="utf-8"))
    missing_imports = []
    for lf in sorted(mod_dir.glob("*.lean")):
        expected_import = f"import MGDAN.{lf.stem}"
        if expected_import not in root_text:
            missing_imports.append(expected_import)

    assert not missing_imports, f"Lean modules missing from MGDAN.lean: {missing_imports}"


def test_rule3_auxiliary_buffers_included_in_memory_footprint() -> None:
    """Rule 3: Total memory accounting must include auxiliary register_buffer states."""
    cfg = MGDANConfig(
        d_in=32,
        d_hidden=32,
        d_plastic=0,
        num_branches=8,
        top_k_branches=2,
        d_out=16,
        use_lateral_whitening=True,
    )
    layer = MGDANLayer(cfg)
    opt = torch.optim.SGD(layer.parameters(), lr=1e-2)
    mem = diagnostics.compute_total_memory_kb(layer, opt)

    assert mem["buffers_kb"] > 0.0, "Auxiliary buffers (E, astro_ca, keys, W_lat) were not counted"
    reconstructed = mem["weights_kb"] + mem["buffers_kb"] + mem["opt_and_grad_kb"]
    assert abs(mem["total_kb"] - reconstructed) < 1e-6, (
        f"total_kb ({mem['total_kb']}) != sum of components ({reconstructed})"
    )


def test_rule4_pareto_and_diagnostics_contract() -> None:
    """Rule 4: Mandatory 4-axis Pareto metrics and Bio-AI diagnostics must remain wired."""
    required_fns = [
        "compute_dormant_ratio",
        "compute_effective_rank",
        "compute_total_memory_kb",
        "compute_ci95",
        "welch_t_test_pvalue",
    ]
    for fn_name in required_fns:
        assert callable(getattr(diagnostics, fn_name, None)), (
            f"diagnostics.py missing required callable: {fn_name}"
        )

    bench_path = REPO_ROOT / "src" / "candidate1_mgdan" / "benchmarks.py"
    bench_src = bench_path.read_text(encoding="utf-8")
    required_keys = ["ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank"]
    missing_keys = [k for k in required_keys if k not in bench_src]
    assert not missing_keys, f"benchmarks.py missing Pareto/diagnostic keys: {missing_keys}"


def test_always_loaded_rules_size_budget() -> None:
    """Context hygiene: Keep minimal root GEMINI.md concise (<= 2000 bytes after blinded ablation pruning)."""
    gemini_md = REPO_ROOT / "GEMINI.md"
    assert gemini_md.is_file()

    total_bytes = gemini_md.stat().st_size
    assert total_bytes <= 2000, (
        f"Always-loaded GEMINI.md exceeded 2000-byte budget: {total_bytes} bytes"
    )


def test_tripartite_zero_item_in_route() -> None:
    """Mechanically enforce zero .item() CUDA syncs inside TripartiteAstrocyteSyncytium hot routing."""
    import inspect
    from src.candidate1_mgdan.tripartite_syncytium import TripartiteAstrocyteSyncytium

    for fn in (TripartiteAstrocyteSyncytium.route, TripartiteAstrocyteSyncytium._vectorized_key_update):
        src = inspect.getsource(fn)
        assert ".item()" not in src, f"Forbidden .item() CUDA sync in {fn.__qualname__}"


def test_tripartite_eval_ignores_targets_bit_exact() -> None:
    """Mechanically enforce zero label leakage at eval(): targets passed in eval() must be bit-exact no-op."""
    from src.candidate1_mgdan.tripartite_syncytium import TripartiteMGDANNet

    torch.manual_seed(77)
    net = TripartiteMGDANNet(d_in=16, d_model=16, d_out=4, num_layers=2, num_territories=4)
    net.eval()
    x = torch.randn(6, 16)
    fake_y = torch.tensor([0, 1, 2, 3, 0, 1])
    keys_before = net.syncytium.keys.clone()
    with torch.no_grad():
        out_clean = net(x)
        out_with_y = net(x, targets=fake_y)
    assert torch.equal(out_clean, out_with_y), "eval() output changed when targets were passed!"
    assert torch.equal(net.syncytium.keys, keys_before), "eval() mutated syncytium.keys!"


def test_no_legacy_research_md_bloat() -> None:
    """Prevent dead historical v1-v8 markdown prose from re-accumulating in research/."""
    legacy_dir = REPO_ROOT / "research" / "candidate1_dendritic_astrocyte"
    if legacy_dir.is_dir():
        md_files = list(legacy_dir.glob("*.md"))
        assert len(md_files) == 0, f"Dead legacy markdown files found in research/: {[p.name for p in md_files]}"
