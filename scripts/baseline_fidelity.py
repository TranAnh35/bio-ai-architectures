"""Baseline Fidelity Harness (Spec 06 §4) — reproduction check & verdict gate.

Mỗi baseline được đưa vào bảng kết quả benchmark chỉ sau khi có entry
`verdict: PASS` trong `research/candidate1_dendritic_astrocyte/baseline_fidelity.json`.

Hai lớp kiểm tra:
1. `math` — implementation fidelity: baseline phải khớp định nghĩa paper
   (đã cover bởi `tests/test_baselines_fidelity.py`; harness re-run check đó).
2. `benchmark` — reproduction: chạy sanity config trên protocol đã freeze
   (spec 06 §2.1), đối chiếu metric với số paper báo cáo.

Usage:
    python scripts/baseline_fidelity.py --list
    python scripts/baseline_fidelity.py --record entry.json   # entry theo schema spec 06 §4
    python scripts/baseline_fidelity.py --math-check ranpac   # chạy math-fidelity check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
FIDELITY_JSON = REPO_ROOT / "research" / "candidate1_dendritic_astrocyte" / "baseline_fidelity.json"

# Ngưỡng deviation theo spec 06 §4
PASS_THRESHOLD = 0.20
REVIEW_THRESHOLD = 0.30

# Registry: baseline -> paper provenance + sanity config. `reported_value` để None
# cho tới khi có số paper trên đúng protocol (điền khi chạy reproduction thật).
BASELINE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "Online-EWC": {
        "paper": {"doi": "10.1073/pnas.1611835114", "venue": "PNAS 2017", "note": "EWC; online variant Schwarz ICML 2018"},
        "kind": "regularization",
        "math_check": "test_online_ewc_full_data_fisher_exact",
        "sanity_config": {"suite": "track1b_split_fmnist", "note": "smoke-mode slice trước khi full reproduction"},
    },
    "SI": {
        "paper": {"doi": "10.48550/arXiv.1703.04200", "venue": "ICML 2017 (Zenke et al., PMLR 70)"},
        "kind": "regularization",
        "math_check": "test_si_path_integral_exact",
        "sanity_config": {"suite": "track1b_split_fmnist"},
    },
    "RanPAC": {
        "paper": {"doi": "10.48550/arXiv.2307.02251", "venue": "NeurIPS 2023 (McDonnell et al.)"},
        "kind": "analytic",
        "math_check": "test_ranpac_matches_sklearn_ridge_exact",
        "sanity_config": {"suite": "track1b_vision_cifar100"},
    },
    "ACIL": {
        "paper": {"doi": "10.48550/arXiv.2205.14922", "venue": "NeurIPS 2022 (Zhuang et al.)"},
        "kind": "analytic",
        "math_check": "test_acil_matches_sklearn_ridge_and_streaming_exact",
        "sanity_config": {"suite": "track1b_vision_cifar100"},
    },
    "CBP": {
        "paper": {"doi": "10.1038/s41586-024-07711-7", "venue": "Nature 2024 (Dohare et al.)"},
        "kind": "plasticity",
        "math_check": "test_cbp_unit_replacement_exact",
        "sanity_config": {"suite": "track1b_permuted_mnist"},
    },
    "XdG+SI": {
        "paper": {"doi": "10.1073/pnas.1803839115", "venue": "PNAS 2018 (Masse et al.) + ICML 2017 (SI)"},
        "kind": "expansion",
        "math_check": "test_xdg_param_match_and_mask_orthogonality",
        "sanity_config": {"suite": "track1b_vision_cifar100"},
    },
    "NeuronAstrocyte (PNAS 2023)": {
        "paper": {
            "doi": "10.1073/pnas.2219150120",
            "venue": "PNAS 2023 (Kozachkov et al.; 2025 follow-up 10.1073/pnas.2417788122)",
        },
        "kind": "bio_neighbor",
        "math_check": "test_neuron_astrocyte_pnas2023_sequence_state_recurrence",
        "sanity_config": {"suite": "track1b_nlp_20ng"},
    },
    "ActiveDendrites": {
        "paper": {"doi": "10.48550/arXiv.2201.00042", "venue": "Frontiers in Neurorobotics 2022 (Iyer et al.)"},
        "kind": "bio_neighbor",
        "math_check": "test_active_dendrites_kwta_and_boosting",
        "sanity_config": {"suite": "track1b_vision_cifar100"},
    },
    "LwF": {
        "paper": {"doi": "10.1109/TPAMI.2017.2773081", "venue": "TPAMI 2017 (Li & Hoiem)"},
        "kind": "regularization",
        "math_check": "test_lwf_distillation_matches_manual_kl",
        "sanity_config": {"suite": "track1b_split_fmnist"},
    },
    "AGEM": {
        "paper": {"doi": "10.48550/arXiv.1812.00420", "venue": "ICLR 2019 (Chaudhry et al.)"},
        "kind": "replay_tiny_buffer",
        "math_check": "test_agem_gradient_projection_exact",
        "sanity_config": {"suite": "track1b_split_fmnist"},
    },
    "DER": {
        "paper": {"doi": "10.48550/arXiv.2004.07211", "venue": "NeurIPS 2020 (Buzzega et al., DER++)"},
        "kind": "replay_tiny_buffer",
        "math_check": "test_der_dark_knowledge_distillation_exact",
        "sanity_config": {"suite": "track1b_split_fmnist"},
    },
}


def deviation_pct(reproduced: float, reported: float) -> float:
    """|reproduced - reported| / |reported| — symmetric-safe cho reported=0."""
    denom = abs(reported) if abs(reported) > 1e-12 else 1.0
    return abs(reproduced - reported) / denom


def verdict_for(dev_pct: float) -> str:
    if dev_pct <= PASS_THRESHOLD:
        return "PASS"
    if dev_pct <= REVIEW_THRESHOLD:
        return "REVIEW"
    return "FAIL"


def load_fidelity_file() -> Dict[str, Any]:
    if FIDELITY_JSON.exists():
        return json.loads(FIDELITY_JSON.read_text(encoding="utf-8"))
    return {"spec": "06_benchmark_fidelity_spec.md", "entries": []}


def record_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Validate schema spec 06 §4, tính verdict, append vào baseline_fidelity.json."""
    required = {"baseline", "paper", "reproduced", "deviation_pct", "verdict", "notes"}
    missing = required - set(entry)
    if missing:
        raise ValueError(f"baseline_fidelity entry thiếu fields: {sorted(missing)}")
    dev = float(entry["deviation_pct"])
    entry["verdict"] = verdict_for(dev)
    if entry["verdict"] != "PASS" and "review_reason" not in entry:
        entry["review_reason"] = "deviation ngoài ngưỡng PASS — cần giải thích trước khi dùng trong bảng"

    data = load_fidelity_file()
    entries = [e for e in data["entries"] if e.get("baseline") != entry["baseline"] or e.get("config") != entry.get("config")]
    entries.append(entry)
    data["entries"] = entries
    FIDELITY_JSON.parent.mkdir(parents=True, exist_ok=True)
    FIDELITY_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


def list_registry() -> None:
    for name, meta in BASELINE_REGISTRY.items():
        print(f"{name:<32} {meta['kind']:<15} {meta['paper']['venue']:<28} math_check={meta['math_check']}")


def math_check(name: str) -> int:
    """Chạy pytest math-fidelity check tương ứng của baseline (hoặc 'all' cho toàn bộ registry)."""
    import subprocess

    if name.lower() == "all":
        rc = 0
        for bname, meta in BASELINE_REGISTRY.items():
            code = subprocess.call(
                [sys.executable, "-m", "pytest", "tests/test_baselines_fidelity.py", "-k", meta["math_check"], "-q"],
                cwd=REPO_ROOT,
            )
            if code != 0:
                print(f"[FAIL] {bname} ({meta['math_check']})", file=sys.stderr)
                rc = code
        return rc

    meta = BASELINE_REGISTRY.get(name)
    if meta is None:
        print(f"Unknown baseline: {name}", file=sys.stderr)
        return 2
    return subprocess.call(
        [sys.executable, "-m", "pytest", "tests/test_baselines_fidelity.py", "-k", meta["math_check"], "-q"],
        cwd=REPO_ROOT,
    )


def gate4_check() -> int:
    """Verify baseline_fidelity.json exists and every registered baseline has verdict == 'PASS'."""
    if not FIDELITY_JSON.exists():
        print(f"[Gate 4 FAIL] Missing {FIDELITY_JSON} (0/{len(BASELINE_REGISTRY)} baselines recorded).", file=sys.stderr)
        return 1
    data = load_fidelity_file()
    by_name = {e.get("baseline"): e for e in data.get("entries", [])}
    missing = [b for b in BASELINE_REGISTRY if b not in by_name]
    failing = [b for b in BASELINE_REGISTRY if b in by_name and by_name[b].get("verdict") != "PASS"]
    if missing or failing:
        if missing:
            print(f"[Gate 4 FAIL] Missing fidelity entries: {missing}", file=sys.stderr)
        if failing:
            print(f"[Gate 4 FAIL] Non-PASS fidelity entries: {failing}", file=sys.stderr)
        return 1
    print(f"[Gate 4 PASS] All {len(BASELINE_REGISTRY)} baselines verified PASS in {FIDELITY_JSON}.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="liệt kê baseline registry")
    ap.add_argument("--record", metavar="ENTRY_JSON", help="ghi 1 entry fidelity (schema spec 06 §4)")
    ap.add_argument(
        "--math-check",
        nargs="?",
        const="all",
        metavar="BASELINE",
        help="chạy math-fidelity test của baseline (mặc định 'all')",
    )
    ap.add_argument("--gate4-check", action="store_true", help="kiểm tra mọi baseline đã PASS trong baseline_fidelity.json")
    args = ap.parse_args()

    if args.list:
        list_registry()
        return 0
    if args.record:
        entry = json.loads(Path(args.record).read_text(encoding="utf-8"))
        out = record_entry(entry)
        print(f"recorded {out['baseline']}: verdict={out['verdict']} deviation={out['deviation_pct']:.3f}")
        return 0
    if args.math_check is not None:
        return math_check(args.math_check)
    if args.gate4_check:
        return gate4_check()
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
