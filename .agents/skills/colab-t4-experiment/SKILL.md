---
name: colab-t4-experiment
description: End-to-end Git-First autonomous workflow for running TDAN GPU experiments (training, inference, Triton benchmarks, ablation sweeps) on Google Colab Pro T4 GPU (16 GB VRAM, Linux) via dedicated Chrome profile + `chrome-devtools` MCP operated autonomously by a `Gemini Helium (Low)` subagent, saving timestamped best weights and standardized manifests to Google Drive.
---

# Colab T4 Autonomous Experiment Runner Skill (`colab-t4-experiment`)

## Purpose & Core Principle (Git-First Stateless Worker)
- **Local repo is the single source of truth:** All code (`src/tdan/`), Triton kernels, tests, experiment scripts, and `notebooks/tdan_colab_runner.ipynb` configuration are written, linted (`ruff`), guardrail-checked (`tests/test_repo_guardrails.py`), and pushed to GitHub **before** running on Colab.
- **Colab Pro T4 is a stateless Linux GPU worker (16 GB VRAM, CUDA, Triton, `nvcc`):** Never edit core architecture code inside Colab cells. Always run directly from the exact GitHub branch/commit URL:
  `https://colab.research.google.com/github/TranAnh35/bio-ai-architectures/blob/<BRANCH>/notebooks/tdan_colab_runner.ipynb`
- **Google Drive is persistent experiment storage:** Every run writes to an immutable timestamped directory so runs can be compared side-by-side without overwriting prior artifacts.

---

## 1. Google Drive Directory & Artifact Contract

Every experiment run MUST save under:

```text
/content/drive/MyDrive/tdan_experiments/<experiment_name>/<YYYYMMDD_HHMMSS>_<short_sha>/
├── manifest.json          # Full raw 5-seed metrics, p-values, VRAM (dAlloc/dRes), ms/step, config, commit_sha, gpu_name
├── summary.md             # Concise markdown summary (< 80 lines) for low-context agent inspection & cross-run comparison
├── telemetry.jsonl        # Per-epoch/per-step dynamical trajectories (ca_mean, r_mean, norm, dormant, grad_cos)
├── run.log                # Complete live stdout/stderr stream from pytest & experiment script
├── best_weights/          # Best checkpoint per model & seed
│   ├── <model>_seed0_best.pt
│   ├── <model>_seed0_best_meta.json
│   └── ...
└── checkpoints/           # Incremental `--resume` state saved after every seed/block (survives Colab disconnect)
```

### Mandatory Best-Weight Rules
- Save `best_weights/<model>_seed<k>_best.pt` strictly based on **internal validation metric** (NEVER test-set leakage!).
- Each `*_best_meta.json` records `{"model", "seed", "best_epoch", "val_metric", "val_metric_name", "commit_sha", "timestamp_utc"}`.
- Never overwrite an older `<YYYYMMDD_HHMMSS>_<short_sha>/` folder unless explicitly passing `--resume_dir <existing_folder>` to finish an interrupted run.

---

## 2. Autonomous Subagent Architecture (`Gemini Helium (Low)` + `chrome-devtools`)

### Infrastructure
- `chrome-devtools-mcp` runs against a dedicated persistent Chrome profile (`C:\Users\VoDanhDay\.cache\colab-chrome-profile`) signed into the user's **Google Colab Pro** account (one-time sign-in in normal Chrome; cookies persist across sessions).
- The parent agent delegates ALL Colab browser UI operations to a dedicated subagent (`colab-ui-operator`, `Model="Gemini Helium (Low)"`, `EnableMCPTools=true`).

### Autonomous Decision Tree (DO NOT ask the user for routine decisions)
The `colab-ui-operator` subagent MUST autonomously decide and act on all routine operational states without interrupting the user:

1. **Notebook Opening & Reloading:**
   - Open or reload `https://colab.research.google.com/github/TranAnh35/bio-ai-architectures/blob/<BRANCH>/notebooks/tdan_colab_runner.ipynb` directly (guarantees Cell 0 reflects the latest pushed experiment configuration).
   - Dismiss benign informational popups ("What's new", stray MCP dialog, Pro+ upsells).
2. **Runtime Selection & Verification:**
   - Check runtime badge. If not `T4`, autonomously click `Runtime -> Change runtime type -> T4 GPU -> Save`.
   - Always keep runtime at **T4 GPU** (never switch to A100/L4 unless explicitly instructed by the user) to maximize Colab Pro compute units.
3. **Execution & Routine Dialogs:**
   - Autonomously click `Runtime -> Run all`.
   - On `"Warning: This notebook was not authored by Google"` -> autonomously click **`Run anyway`**.
   - On `"Permit this notebook to access your Google Drive files?"` -> autonomously click **`Connect to Google Drive`**, select the already signed-in Colab Pro Google account, and click **`Continue` / `Allow`**.
4. **Disconnect / Long-Run Recovery:**
   - If Colab disconnects mid-run (`"Runtime disconnected"` / `"Reconnect"`), autonomously click **`Reconnect`**, note the existing `<RUN_DIR>` path, set `RESUME_DIR` (or report `<RUN_DIR>` cleanly to parent agent to trigger `--resume`), and continue from the last saved checkpoint.
5. **Failure & Completion Handling:**
   - If a cell fails with a Python traceback or CUDA OOM, autonomously capture the exact error message, failing cell, and last 30 log lines, and return immediately to the parent agent so the parent agent fixes code, pushes a new commit, and re-triggers execution automatically.
   - When Cell 5 completes, autonomously extract the Drive folder path, artifact sizes, `pytest` summary, and full `summary.md` (and `manifest.json` if concise) and return them to the parent agent.

### Hard Safety Stop Boundaries (ONLY stop for the user here)
The subagent MUST stop and escalate to the user ONLY when hitting one of these 3 boundaries:
1. Google prompts for a **password, 2FA code, or CAPTCHA / "Verify you are human"** challenge (NEVER attempt to bypass or solve CAPTCHAs).
2. Colab reports **exhausted GPU quota / zero compute units / T4 unavailable**.
3. An action would delete user data outside the experiment run folder.

---

## 3. Standard End-to-End Autonomous Loop

1. **Parent Agent (Local):**
   - Implement code & experiment script (`--out_dir`, `--resume`, `--save_best_weights`), update Cell 0 defaults in `notebooks/tdan_colab_runner.ipynb`.
   - Run `ruff check` and `pytest tests/test_repo_guardrails.py` (+ local unit tests).
   - Commit and push to GitHub branch; note `<short_sha>`.
2. **Subagent `colab-ui-operator` (`Gemini Helium (Low)` on Colab Pro T4):**
   - Autonomously opens/reloads the GitHub notebook URL, ensures `T4 GPU`, runs all cells, handles Drive mount, waits for completion, and returns the exact Drive path + `summary.md` + `pytest`/error status.
3. **Parent Agent (Retrieve, Audit & Iterate):**
   - Pull `manifest.json` / `summary.md` / `telemetry.jsonl` via `gdrive` (or directly from Cell 5 output / Drive mirror) into local `outputs/<experiment_name>/<timestamp>_<sha>/`.
   - If a bug/bottleneck is detected, fix locally, push a new commit, and re-invoke `colab-ui-operator` automatically until target metrics or honest falsification (`ADR-XXX`) are reached.
   - Run independent **Reviewer #2** audit before closing any Stage-Gate, then commit & push final docs and verify GitHub Actions CI.
