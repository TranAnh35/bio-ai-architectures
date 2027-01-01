"""Unified Mechanical Repository, Git-First Hygiene & Anti-ML-Drift Guardrails for TDAN.

Mechanically enforces:
1. Git-First Hygiene:
   - Single active architecture package in `src/` (`src/tdan/` only — no frozen zombie folders).
   - Zero versioned or zombie naming (`_v2`, `v2`, `V2`, `_new`, `_old`, `_legacy`, `_backup`, `_tmp`)
     across BOTH directories and files in `src/`, `tests/`, `docs/`, `scripts/`, `formal/` AND on
     Python class/function definitions inside `src/`.
2. Context & Spec Hygiene:
   - `GEMINI.md <= 2000 bytes`; `AGENTS.md` contains all 6 Anti-ML-Drift & Git-First rules.
   - Zero local `file:///` URLs in any Markdown file.
   - `docs/tdan_master_spec.md` has complete `De-Biologization Matrix` (no empty/TODO cells),
     `Biological Provenance & Reduction Table` (DOI + Fidelity Grade L1/L2/L3), and all 8 Task Gates.
3. AST Static ML Blacklist Linter on `src/tdan/` (excluding `src/tdan/baselines/`):
   - Forbids `Adam`, `AdamW`, `RMSprop`, `CosineAnnealingLR`, `OneCycleLR`, `RMSNorm`, `LayerNorm`,
     `BatchNorm*`, `GroupNorm`, `MultiheadAttention`, `ReLU`/`relu`, `cross_entropy`, `.backward()`,
     host-device sync (`.item/.tolist/.cpu/.numpy`), and deprecated `.data`.
4. Anti-Tautology Contract:
   - Verifies biological validation metrics MUST NOT report false advantage on white-noise or
     FFT phase-shuffled surrogates (explicitly catching the historical `exp(-25x) < 0.5` bug).
5. Late-Stage Non-Trivial Lean Guard:
   - Does NOT require `formal/tdan/` before Task 6; once created, enforces `0 sorry`, `0 admit`,
     `0 custom axiom`, and rejects trivial 1-2 line `ring`/`linarith` theorems.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Callable, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
ACTIVE_ARCH_PKG = "tdan"
SPEC_PATH = REPO_ROOT / "docs" / "tdan_master_spec.md"
TDAN_SRC = REPO_ROOT / "src" / ACTIVE_ARCH_PKG
TDAN_FORMAL = REPO_ROOT / "formal" / ACTIVE_ARCH_PKG

VERSIONED_OR_ZOMBIE_NAME_RE = re.compile(
    r"(?:(?:^|[_\-])v\d+(?:$|[_\-.])|(?:^|[_\-])(?:new|old|legacy|backup|tmp|copy|archive|frozen)(?:$|[_\-.]))",
    flags=re.IGNORECASE,
)

VERSIONED_SYMBOL_RE = re.compile(
    r"(?:_v\d+|V\d+|_(?:new|old|legacy|backup|tmp|copy|archive|frozen))$",
    flags=re.IGNORECASE,
)

FORBIDDEN_ML_SYMBOLS = {
    "Adam",
    "AdamW",
    "RMSprop",
    "SGD",
    "CosineAnnealingLR",
    "OneCycleLR",
    "RMSNorm",
    "LayerNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "GroupNorm",
    "MultiheadAttention",
    "GRU",
    "LSTM",
    "ReLU",
    "relu",
    "GELU",
    "gelu",
    "SiLU",
    "silu",
    "softmax",
    "cross_entropy",
}

FORBIDDEN_CORE_METHODS = {
    "backward",
    "item",
    "tolist",
    "cpu",
    "numpy",
}


def lint_tdan_source(source: str, filename: str = "<memory>") -> List[str]:
    """Static AST linter enforcing the ML Blacklist, Zero-Sync & Clean Naming rules on `src/tdan/`."""
    tree = ast.parse(source, filename=filename)
    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if VERSIONED_SYMBOL_RE.search(node.name):
                violations.append(f"{filename}:{node.lineno}: versioned symbol name '{node.name}' is forbidden")
        elif isinstance(node, ast.ImportFrom):
            is_autograd = bool(node.module and "autograd" in node.module)
            for alias in node.names:
                if alias.name in FORBIDDEN_ML_SYMBOLS or (is_autograd and alias.name in {"grad", "backward", "Function"}):
                    violations.append(f"{filename}:{node.lineno}: forbidden ML import '{alias.name}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ML_SYMBOLS:
                violations.append(f"{filename}:{node.lineno}: forbidden ML symbol '.{node.attr}'")
            if node.attr == "data":
                violations.append(f"{filename}:{node.lineno}: deprecated '.data' tensor access")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_ML_SYMBOLS:
                violations.append(f"{filename}:{node.lineno}: forbidden ML call '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CORE_METHODS:
                violations.append(f"{filename}:{node.lineno}: forbidden call '.{node.func.attr}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                # Catch `.to("cpu")` or `.to(device="cpu")` host-sync bypasses
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.lower() == "cpu":
                        violations.append(f"{filename}:{node.lineno}: forbidden host-sync '.to(\"cpu\")'")
                for kw in node.keywords:
                    if (
                        kw.arg == "device"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                        and kw.value.value.lower() == "cpu"
                    ):
                        violations.append(f"{filename}:{node.lineno}: forbidden host-sync '.to(device=\"cpu\")'")
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "grad"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "autograd"
            ):
                violations.append(f"{filename}:{node.lineno}: forbidden autograd call 'autograd.grad()'")

    return violations


def phase_shuffle_1d(signal: torch.Tensor, seed: int = 0, joint: bool = False) -> torch.Tensor:
    """Create a phase-randomized surrogate preserving power spectrum while destroying nonlinear dynamics.

    When `joint=True`, applies the SAME random FFT phase shift across all spatial channels so linear
    cross-channel spatial covariance is preserved while nonlinear threshold/CICR dynamics are destroyed.
    """
    gen = torch.Generator(device=signal.device).manual_seed(seed)
    n = signal.shape[0]
    fft_vals = torch.fft.rfft(signal, dim=0)
    phase_shape = (fft_vals.shape[0], 1) if (joint and signal.ndim == 2) else fft_vals.shape
    phases = torch.rand(phase_shape, generator=gen, device=signal.device, dtype=signal.dtype) * (2.0 * torch.pi)
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    rotated = fft_vals.abs() * torch.exp(1j * (torch.angle(fft_vals) + phases if joint else phases))
    return torch.fft.irfft(rotated, n=n, dim=0)


def check_bio_metric_anti_tautology(
    score_fn: Callable[[torch.Tensor], float],
    max_allowed_null_score: float = 0.05,
    n_trials: int = 5,
) -> tuple[bool, float]:
    """Verify a biological validation score does NOT falsely claim positive advantage on ANY of 3 null families:
    (1) i.i.d. white noise, (2) independent phase-shuffled AR(1), and (3) joint multivariate
    phase-shuffled spatially correlated AR(1) preserving linear outer-to-inner covariance.
    Enforces the cap PER FAMILY so a negative linear-surrogate score can never mask a white-noise false positive.
    """
    wn_scores: List[float] = []
    ind_scores: List[float] = []
    joint_scores: List[float] = []
    for seed in range(n_trials):
        gen = torch.Generator().manual_seed(1000 + seed)
        white_noise = torch.randn((240, 16), generator=gen)
        wn_scores.append(float(score_fn(white_noise)))

        ar = torch.zeros((240, 16))
        for t in range(1, 240):
            ar[t] = 0.85 * ar[t - 1] + 0.15 * white_noise[t]
        shuf_ind = phase_shuffle_1d(ar, seed=2000 + seed, joint=False)
        ind_scores.append(float(score_fn(shuf_ind)))

        common = torch.zeros((240, 1))
        for t in range(1, 240):
            common[t] = 0.90 * common[t - 1] + 0.10 * white_noise[t, :1]
        corr_ar = 0.7 * common.expand(240, 16) + 0.3 * ar
        shuf_joint = phase_shuffle_1d(corr_ar, seed=3000 + seed, joint=True)
        joint_scores.append(float(score_fn(shuf_joint)))

    fam_means = (
        sum(wn_scores) / len(wn_scores),
        sum(ind_scores) / len(ind_scores),
        sum(joint_scores) / len(joint_scores),
    )
    worst_family_mean = max(fam_means)
    return (worst_family_mean <= max_allowed_null_score), worst_family_mean


def _strip_lean_comments(source: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    return re.sub(r"--.*?$", "", no_block, flags=re.MULTILINE)


def lint_lean_non_trivial(source: str, filename: str = "<lean>") -> List[str]:
    """Verify Lean 4 files have 0 sorry/admit/axiom and reject trivial 1-2 line ring/linarith theorems."""
    cleaned = _strip_lean_comments(source)
    violations: List[str] = []

    if re.search(r"\b(sorry|admit)\b", cleaned):
        violations.append(f"{filename}: contains forbidden sorry/admit")
    if re.search(r"^\s*axiom\b", cleaned, flags=re.MULTILINE):
        violations.append(f"{filename}: contains forbidden custom axiom")

    trivial_tactics = {"ring", "linarith", "nlinarith", "norm_num", "rfl", "simp"}
    thm_pattern = re.compile(
        r"theorem\s+([A-Za-z0-9_']+).*?:=\s*by\b(.*?)(?=\n(?:theorem|lemma|def|structure|end\b)|\Z)",
        flags=re.DOTALL,
    )
    for match in thm_pattern.finditer(cleaned):
        name = match.group(1)
        body_lines = [ln.strip().lstrip("·").strip() for ln in match.group(2).splitlines() if ln.strip()]
        if len(body_lines) <= 2 and body_lines and all(ln.split()[0] in trivial_tactics for ln in body_lines):
            violations.append(f"{filename}: theorem '{name}' is trivial ({body_lines}); reserve Lean 4 for deep theorems")

    return violations


def _extract_markdown_table_rows(md_text: str, section_heading: str) -> List[List[str]]:
    idx = md_text.find(section_heading)
    assert idx != -1, f"Missing required section '{section_heading}'"
    sub = md_text[idx + len(section_heading) :]
    next_sec = re.search(r"\n##\s+", sub)
    if next_sec:
        sub = sub[: next_sec.start()]

    rows: List[List[str]] = []
    for line in sub.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def test_no_versioned_or_zombie_names_repo_wide() -> None:
    """Forbid *_v2 / v2 / _new / _old / _legacy / _backup / _tmp on ALL directories & files."""
    checked_roots = [REPO_ROOT / d for d in ("src", "tests", "docs", "scripts", "formal")]
    offenders: List[str] = []
    for root in checked_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if any(part in {"__pycache__", ".lake"} for part in p.parts):
                continue
            if VERSIONED_OR_ZOMBIE_NAME_RE.search(p.name):
                offenders.append(str(p.relative_to(REPO_ROOT)))
    assert not offenders, f"Versioned or zombie file/directory names forbidden (use Git instead): {offenders}"


def test_single_active_architecture_in_src() -> None:
    """Enforce single active architecture in `src/` (retired architectures live in Git history, not frozen folders)."""
    src_dir = REPO_ROOT / "src"
    assert src_dir.is_dir()
    top_packages = sorted(
        p.name for p in src_dir.iterdir() if p.is_dir() and p.name != "__pycache__" and not p.name.startswith(".")
    )
    assert top_packages == [ACTIVE_ARCH_PKG], (
        f"Expected single active architecture ['{ACTIVE_ARCH_PKG}'] in src/, found {top_packages}. "
        "Retire obsolete architectures via Git instead of leaving frozen folders."
    )


def test_agents_gemini_and_docs_hygiene() -> None:
    gemini_path = REPO_ROOT / "GEMINI.md"
    agents_path = REPO_ROOT / "AGENTS.md"
    assert gemini_path.is_file()
    assert agents_path.is_file()
    assert gemini_path.stat().st_size <= 2000, f"GEMINI.md exceeds 2000-byte cap: {gemini_path.stat().st_size}"

    agents_txt = agents_path.read_text(encoding="utf-8")
    for required in (
        "Single Active Architecture",
        "De-Biologization",
        "Anti-Tautology",
        "Micro-Lab",
        "ML Blacklist",
        "Lean 4",
        "Provenance",
        "src/tdan/",
    ):
        assert required in agents_txt, f"AGENTS.md missing required protocol term: '{required}'"

    md_paths = (
        [REPO_ROOT / "README.md", gemini_path, agents_path]
        + sorted((REPO_ROOT / "docs").rglob("*.md"))
        + sorted((REPO_ROOT / ".agents" / "skills").rglob("*.md"))
    )
    for p in md_paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        assert "file:///" not in txt, f"Local file:/// URL found in {p}"
        assert "research/<candidate>/gate_decisions.md" not in txt


def test_tdan_master_spec_debiologization_provenance_and_gates() -> None:
    assert SPEC_PATH.is_file(), "Missing TDAN master specification docs/tdan_master_spec.md"
    txt = SPEC_PATH.read_text(encoding="utf-8")

    # 1. De-Biologization Matrix (Principle 1)
    debio_rows = _extract_markdown_table_rows(txt, "## 2. De-Biologization Matrix")
    assert len(debio_rows) >= 6, "De-Biologization Matrix must have header + >= 5 operator rows"
    for row in debio_rows[1:]:
        assert len(row) == 4
        for cell in row:
            assert cell and not re.search(r"\b(TODO|TBD)\b", cell, flags=re.IGNORECASE)

    # 2. Biological Provenance & Reduction Table (Principle 6)
    prov_rows = _extract_markdown_table_rows(txt, "## 3. Biological Provenance & Reduction Table")
    assert len(prov_rows) >= 5, "Provenance Table must have header + >= 4 biological operators"
    for row in prov_rows[1:]:
        assert len(row) == 6
        assert "10." in row[1], f"Missing DOI in Biological Provenance row: {row[0]}"
        assert re.search(r"\bL[123]\b", row[5]), f"Missing Fidelity Grade (L1/L2/L3) in row: {row[0]}"

    # 3. All 8 tasks (Task 0 .. Task 7) have explicit Go/No-Go Gate criteria
    for task_num in range(8):
        assert f"### Task {task_num} —" in txt, f"Missing Task {task_num} section in master spec"
        assert f"Gate {task_num}" in txt, f"Missing Gate {task_num} acceptance criteria in master spec"


def test_ml_blacklist_ast_linter_self_test_and_tdan_scan() -> None:
    bad_snippets = [
        "import torch\nopt = torch.optim.AdamW(params, lr=1e-3)\n",
        "from torch.nn import LayerNorm\nn = LayerNorm(16)\n",
        "import torch.nn.functional as F\ny = F.relu(x)\n",
        "loss.backward()\n",
        "val = tensor.item()\n",
        "z = tensor.to('cpu')\n",
        "z = tensor.to(device='cpu', dtype=torch.float64)\n",
        "w.data.copy_(z)\n",
        "class AstrocyteV2:\n    pass\n",
        "def update_ca_v3(x):\n    return x\n",
    ]
    for idx, bad in enumerate(bad_snippets):
        errs = lint_tdan_source(bad, filename=f"bad_{idx}.py")
        assert errs, f"AST linter failed to catch violation in bad_{idx}.py"

    clean_bio = (
        "import torch\n"
        "def ei_divisive_norm(v: torch.Tensor, sigma: float = 1e-2) -> torch.Tensor:\n"
        "    denom = sigma + torch.sqrt((v * v).mean(dim=-1, keepdim=True) + 1e-8)\n"
        "    return v / denom\n"
    )
    assert lint_tdan_source(clean_bio, filename="clean_bio.py") == []

    assert TDAN_SRC.is_dir(), "Active package src/tdan/ must exist"
    all_violations: List[str] = []
    for py_file in sorted(TDAN_SRC.rglob("*.py")):
        if "__pycache__" in py_file.parts or "baselines" in py_file.parts:
            continue
        rel = str(py_file.relative_to(REPO_ROOT))
        all_violations.extend(lint_tdan_source(py_file.read_text(encoding="utf-8"), filename=rel))
    assert not all_violations, "ML Blacklist / Naming violations in src/tdan/:\n" + "\n".join(all_violations)


def test_anti_tautology_contract_catches_tautology_and_accepts_honest_metric() -> None:
    def tautological_metric(traces: torch.Tensor) -> float:
        e_mag = traces.abs().mean(dim=0)
        e_tilde = torch.clamp(e_mag - e_mag.mean(), min=0.0)
        locked_intact = (torch.exp(-25.0 * e_tilde) < 0.5).float().mean().item()
        locked_ko = (torch.exp(-2.5 * e_tilde) < 0.5).float().mean().item()
        return locked_intact - locked_ko

    passed_bad, null_score_bad = check_bio_metric_anti_tautology(tautological_metric)
    assert not passed_bad, f"Anti-tautology guard failed to reject tautology (null_score={null_score_bad:.3f})"

    def honest_oos_gain(traces: torch.Tensor) -> float:
        y_true = traces[1:, 0]
        # Nonlinear thresholded predictor vs matched linear AR(1) baseline on the same channel
        y_pred_bio = 0.85 * torch.tanh(traces[:-1, 0])
        y_pred_base = 0.85 * traces[:-1, 0]
        mse_bio = float(((y_true - y_pred_bio) ** 2).mean().item())
        mse_base = float(((y_true - y_pred_base) ** 2).mean().item())
        var_y = float(((y_true - y_true.mean()) ** 2).mean().item()) + 1e-8
        return max(0.0, 1.0 - mse_bio / var_y) - max(0.0, 1.0 - mse_base / var_y)

    passed_good, null_score_good = check_bio_metric_anti_tautology(honest_oos_gain)
    assert passed_good, f"Honest OOS gain wrongly flagged as tautological (null_score={null_score_good:.3f})"

    bio_val = TDAN_SRC / "bio_validation.py"
    if bio_val.is_file():
        mod = importlib.import_module("src.tdan.bio_validation")
        assert hasattr(mod, "evaluate_out_of_sample_gain"), "bio_validation must expose evaluate_out_of_sample_gain"
        ok, null_val = check_bio_metric_anti_tautology(mod.evaluate_out_of_sample_gain)
        assert ok, f"src/tdan/bio_validation.py FAILED anti-tautology check (null_gain={null_val:.4f})"


ALLOWED_CORE_FLOAT_LITERALS = {0.0, 0.5, 1.0, 2.0, 3.0, 4.0}
EXEMPT_INIT_OPTIM_DEFAULTS = {"lr", "wd"}


def _eval_const_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _eval_const_number(node.operand)
        return (-inner) if inner is not None else None
    return None


def lint_zero_magic_numbers_core(source: str, filename: str = "src/tdan/core.py") -> List[str]:
    """Static AST guardrail enforcing Zero-Magic-Number Canonicalization on `core.py` & `triton_kernels.py`.

    1. Forbids module-level float constants (no hidden `_ASTRO_*` / `_THETA_*` / `_GAMMA_*` knobs).
    2. Exempts ONLY whitelisted optimizer `__init__` defaults (`lr`, `wd`) — no smuggling knobs via `__init__`.
    3. Forbids arbitrary float literals, `float("...")` string casts, and constant integer ratios (`5 / 4`)
       producing non-canonical floats outside `{0.0, 0.5, 1.0, 2.0, 3.0, 4.0}` and stability epsilons `<= 1e-6`.
    4. Forbids `.clamp`/`.clamp_` with negative lower bounds or any `max=` upper cap (only non-negative lower
       floors `min in {0.0, 1.0}` or `<= 1e-6` with no upper bound are permitted).
    """
    tree = ast.parse(source, filename=filename)
    violations: List[str] = []

    # 1. Forbid module-level float constants (Assign or AnnAssign at module scope)
    for stmt in tree.body:
        val = None
        if isinstance(stmt, ast.Assign):
            val = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            val = stmt.value
        if val is not None:
            for sub in ast.walk(val):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    violations.append(
                        f"{filename}:{sub.lineno}: module-level float constant {sub.value!r} forbidden"
                    )

    # 2. Exempt ONLY `lr` and `wd` default values in `__init__`
    exempt_default_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            pos_args = node.args.args
            n_def = len(node.args.defaults)
            for arg_node, def_node in zip(pos_args[len(pos_args) - n_def :], node.args.defaults):
                if arg_node.arg in EXEMPT_INIT_OPTIM_DEFAULTS:
                    for sub in ast.walk(def_node):
                        exempt_default_ids.add(id(sub))
            for arg_node, def_node in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if def_node is not None and arg_node.arg in EXEMPT_INIT_OPTIM_DEFAULTS:
                    for sub in ast.walk(def_node):
                        exempt_default_ids.add(id(sub))

    # 3 & 4. Scan floats, float("..."), constant integer divisions, and `.clamp*()` calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float) and id(node) not in exempt_default_ids:
            v = abs(float(node.value))
            if v not in ALLOWED_CORE_FLOAT_LITERALS and v > 1e-6:
                violations.append(f"{filename}:{node.lineno}: forbidden magic float literal {node.value!r}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            num = _eval_const_number(node.left)
            den = _eval_const_number(node.right)
            if num is not None and den is not None and den != 0.0:
                ratio = abs(num / den)
                if ratio not in ALLOWED_CORE_FLOAT_LITERALS and ratio > 1e-6:
                    violations.append(
                        f"{filename}:{node.lineno}: forbidden constant magic ratio {num!r}/{den!r} = {ratio:.6g}"
                    )
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "float"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                violations.append(f"{filename}:{node.lineno}: forbidden string float cast float({node.args[0].value!r})")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"clamp", "clamp_"}:
                is_torch_clamp = isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                bound_args = node.args[1:] if is_torch_clamp else node.args
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                # Any upper clamp (`max` kw or >=2 positional bound args) is forbidden in core
                if len(bound_args) >= 2 or ("max" in kw_map and not (isinstance(kw_map["max"], ast.Constant) and kw_map["max"].value is None)):
                    violations.append(f"{filename}:{node.lineno}: forbidden upper-bound clamp '{node.func.attr}()'")
                min_node = bound_args[0] if len(bound_args) >= 1 else kw_map.get("min")
                if min_node is not None:
                    min_val = _eval_const_number(min_node)
                    if min_val is None or min_val < 0.0 or (min_val not in {0.0, 1.0} and min_val > 1e-6):
                        violations.append(
                            f"{filename}:{node.lineno}: forbidden clamp lower bound '{min_val}' in '{node.func.attr}()'"
                        )

    return violations


def test_zero_magic_number_core_guardrail_self_test_and_scan() -> None:
    """Verify AST Zero-Magic-Number guardrail catches all bypasses and passes `core.py` & `triton_kernels.py`."""
    bad_core_snippets = [
        "_THETA_DCAAP: float = 1.60\n",
        "class M:\n    def __init__(self, theta_dcaap: float = 1.60):\n        pass\n",
        "def f(x, g, psi):\n    return 1.0 + 2.0 * torch.tanh(0.25 * g * psi)\n",
        "def f(v, u):\n    return (1.0 + 1.25 * v.abs()) * u\n",
        "def f(lyr):\n    lyr.theta_alpha.clamp_(-2.5, 1.8)\n",
        "def f(params):\n    for p in params:\n        p.clamp_(min=-2.0, max=2.0)\n",
        "def f(x):\n    return float('1.25') * x\n",
        "def f(x):\n    return (5 / 4) * x\n",
        "def f(s, d):\n    return 0.9998 * s + 0.05 * d\n",
    ]
    for idx, bad in enumerate(bad_core_snippets):
        errs = lint_zero_magic_numbers_core(bad, filename=f"bad_core_{idx}.py")
        assert errs, f"Zero-Magic-Number guardrail failed to catch bad_core_{idx}.py"

    clean_core = (
        "class M:\n"
        "    def __init__(self, lr: float = 0.02, wd: float = 0.001):\n"
        "        self.lr = lr\n"
        "    def step(self, u):\n"
        "        return torch.clamp(u, min=0.0) / (1.0 + u * u * u * u)\n"
    )
    assert lint_zero_magic_numbers_core(clean_core, filename="clean_core.py") == []

    for rel_name in ("core.py", "triton_kernels.py"):
        fpath = TDAN_SRC / rel_name
        assert fpath.is_file()
        violations = lint_zero_magic_numbers_core(fpath.read_text(encoding="utf-8"), filename=f"src/tdan/{rel_name}")
        assert not violations, f"Zero-Magic-Number violations in src/tdan/{rel_name}:\n" + "\n".join(violations)


def test_late_stage_lean_anti_triviality_guard() -> None:
    trivial_lean = "theorem TrivialAdd (a b : ℝ) : a + b = b + a := by\n  ring\n"
    assert lint_lean_non_trivial(trivial_lean, "Trivial.lean")

    sorry_lean = "theorem DeepThm (x : ℝ) : x = x := by\n  sorry\n"
    assert lint_lean_non_trivial(sorry_lean, "Sorry.lean")

    deep_lean = (
        "theorem DeepEnergyDecay (c : ℝ) (hc : 0 < c) : c ^ 2 > 0 := by\n"
        "  have h1 : 0 < c * c := mul_pos hc hc\n"
        "  have h2 : c ^ 2 = c * c := sq c\n"
        "  rw [h2]\n"
        "  exact h1\n"
    )
    assert lint_lean_non_trivial(deep_lean, "Deep.lean") == []

    if TDAN_FORMAL.is_dir():
        errs: List[str] = []
        for lf in sorted(TDAN_FORMAL.rglob("*.lean")):
            if ".lake" in lf.parts:
                continue
            errs.extend(lint_lean_non_trivial(lf.read_text(encoding="utf-8"), str(lf.relative_to(REPO_ROOT))))
        assert not errs, "Lean 4 TDAN anti-triviality/hygiene errors:\n" + "\n".join(errs)
