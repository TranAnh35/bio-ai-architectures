"""Closed-Loop Local & GitHub Actions CI Verification Gate.

Usage:
  python scripts/verify_ci_gate.py                 # Local pre-push gate (ruff + pytest)
  python scripts/verify_ci_gate.py --lean          # Include Lean 4 + Mathlib4 lake build
  python scripts/verify_ci_gate.py --watch-ci      # Post-push: watch GitHub Actions via `gh` & dump logs on failure
  python scripts/verify_ci_gate.py --all           # Local gate + post-push `gh` CI watch
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], cwd: Path = REPO_ROOT) -> int:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd))
    return int(res.returncode)


def run_local_gate(include_lean: bool = False) -> int:
    if include_lean:
        formal_dir = REPO_ROOT / "formal" / "tdan"
        if formal_dir.is_dir():
            lake = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake.exe")
            if _run([lake, "--dir", "formal/tdan", "build"]) != 0:
                return 1
        else:
            print("[info] formal/tdan not created yet (scheduled for Task 6); skipping Lean build.")

    lint_targets = ["src/tdan", "tests", "scripts"]

    ruff = shutil.which("ruff")
    if ruff is not None:
        if _run([ruff, "check", *lint_targets]) != 0:
            return 1
    else:
        chk = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True)
        if chk.returncode == 0:
            if _run([sys.executable, "-m", "ruff", "check", *lint_targets]) != 0:
                return 1
        else:
            print("[warn] ruff not installed locally; install via `pip install ruff` for exact local lint parity.")

    return _run([sys.executable, "-m", "pytest", "tests/", "-v"])


def watch_github_ci(timeout_register_s: int = 45) -> int:
    gh = shutil.which("gh")
    if gh is None:
        print("[error] GitHub CLI (`gh`) not found on PATH.", file=sys.stderr)
        return 2

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=str(REPO_ROOT), text=True).strip()
    print(f"\n>>> Watching GitHub Actions CI for branch={branch} commit={sha[:8]} ...", flush=True)

    run_id: int | None = None
    run_url: str = ""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_register_s:
        out = subprocess.check_output(
            [
                gh,
                "run",
                "list",
                "--branch",
                branch,
                "--commit",
                sha,
                "--limit",
                "1",
                "--json",
                "databaseId,status,conclusion,url",
            ],
            cwd=str(REPO_ROOT),
            text=True,
        )
        runs = json.loads(out)
        if runs:
            run_id = int(runs[0]["databaseId"])
            run_url = str(runs[0].get("url", ""))
            break
        time.sleep(3)

    if run_id is None:
        print(f"[error] No GitHub Actions run appeared for {sha[:8]} within {timeout_register_s}s.", file=sys.stderr)
        return 1

    print(f">>> Found workflow run #{run_id}: {run_url}", flush=True)
    rc = _run([gh, "run", "watch", str(run_id), "--exit-status"])
    if rc == 0:
        print(f"\n[CI GREEN] GitHub Actions passed for {sha[:8]} ({run_url})", flush=True)
        return 0

    print(f"\n[CI FAILED] Dumping failed logs for run #{run_id} ({run_url}):", flush=True)
    _run([gh, "run", "view", str(run_id), "--log-failed"])
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop local & GitHub Actions CI verification gate.")
    parser.add_argument("--lean", action="store_true", help="Run Lean 4 `lake build` as part of local gate.")
    parser.add_argument("--watch-ci", action="store_true", help="Watch GitHub Actions for HEAD via `gh`.")
    parser.add_argument("--all", action="store_true", help="Run local gate then watch GitHub Actions.")
    args = parser.parse_args()

    if args.all:
        rc = run_local_gate(include_lean=args.lean)
        if rc != 0:
            return rc
        return watch_github_ci()
    if args.watch_ci:
        return watch_github_ci()
    return run_local_gate(include_lean=args.lean)


if __name__ == "__main__":
    raise SystemExit(main())
