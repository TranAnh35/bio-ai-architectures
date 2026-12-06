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

import inspect
import re
from pathlib import Path

import torch

from src.candidate1_mgdan import diagnostics
from src.candidate1_mgdan.models_native import TripartiteMGDANNet
from src.candidate1_mgdan.syncytium import TripartiteAstrocyteSyncytium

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
    """Lean 4 files must have 0 sorry/admit, 0 custom axioms, and full import coverage."""
    formal_root = REPO_ROOT / "formal" / "mgdan"
    root_lean = formal_root / "MGDAN.lean"
    mod_dir = formal_root / "MGDAN"
    lean_files = [root_lean] + sorted(mod_dir.glob("*.lean"))
    assert len(lean_files) > 1

    sorry_hits, axiom_hits = [], []
    for lf in lean_files:
        cleaned = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        if re.search(r"\b(sorry|admit)\b", cleaned):
            sorry_hits.append(str(lf.relative_to(REPO_ROOT)))
        if re.search(r"^\s*axiom\b", cleaned, flags=re.MULTILINE):
            axiom_hits.append(str(lf.relative_to(REPO_ROOT)))
    assert not sorry_hits, f"Lean 4 sorry/admit found in: {sorry_hits}"
    assert not axiom_hits, f"Custom Lean 4 axiom found in: {axiom_hits}"

    root_text = _strip_lean_comments(root_lean.read_text(encoding="utf-8"))
    missing = [f"import MGDAN.{lf.stem}" for lf in sorted(mod_dir.glob("*.lean")) if f"import MGDAN.{lf.stem}" not in root_text]
    assert not missing, f"Lean modules missing from MGDAN.lean: {missing}"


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
    """Mechanically enforce zero .item() CUDA syncs inside TripartiteAstrocyteSyncytium hot routing."""
    for fn in (TripartiteAstrocyteSyncytium.route, TripartiteAstrocyteSyncytium._vectorized_key_update):
        assert ".item()" not in inspect.getsource(fn), f"Forbidden .item() CUDA sync in {fn.__qualname__}"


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
