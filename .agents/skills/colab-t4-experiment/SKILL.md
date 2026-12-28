---
name: colab-t4-experiment
description: End-to-end Git-First workflow for running TDAN GPU experiments (training, inference, Triton benchmarks, ablation sweeps) on Google Colab Pro T4 GPU (16 GB VRAM, Linux), saving timestamped best weights and standardized manifests to Google Drive, and pulling results back to Local via the `gdrive` skill for analysis.
---

# Colab T4 Experiment Runner Skill (`colab-t4-experiment`)

## Purpose & Core Principle (Git-First Stateless Worker)
- **Local repo is the single source of truth:** All code (`src/tdan/`), Triton kernels, tests, and scripts are written, linted (`ruff`), guardrail-checked (`tests/test_repo_guardrails.py`), and pushed to GitHub **before** running on Colab.
- **Colab Pro T4 is a stateless Linux GPU worker (16 GB VRAM, CUDA, Triton, `nvcc`):** Never edit core architecture code inside Colab cells. Always pull an exact Git commit SHA.
- **Google Drive is persistent experiment storage:** Every run writes to an immutable timestamped directory so runs can be compared side-by-side without overwriting prior artifacts.

---

## 1. Google Drive Directory & Artifact Contract

Every experiment run MUST save under:

```text
/content/drive/MyDrive/tdan_experiments/<experiment_name>/<YYYYMMDD_HHMMSS>_<short_sha>/
├── manifest.json          # Full raw 5-seed metrics, p-values, VRAM (dAlloc/dRes), ms/step, config, commit_sha, gpu_name
├── summary.md             # Concise markdown summary (< 80 lines) for low-context agent inspection & cross-run comparison
├── telemetry.jsonl        # Per-epoch/per-step dynamical trajectories (ca_mean, r_mean, w_mod_norm, dormant, grad_cos)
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

## 2. Authentication & Safety Protocol (Colab Pro)

1. **Browser / OAuth Handoff:**
   - Opening Colab Pro requires Google account authentication.
   - A lightweight browser/UI helper subagent may navigate to the notebook URL if an authenticated browser session already exists.
   - **Hard Safety Boundary:** If Google prompts for **2FA, password entry, or any CAPTCHA / "verify you are human" challenge**, the agent MUST **stop immediately** and ask the user to complete authentication directly in the visible browser window. Never attempt to solve or bypass a CAPTCHA.
2. **Runtime Selection:**
   - Select **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`) to maximize Colab Pro compute-unit longevity while getting 16 GB VRAM + Linux Triton support.

---

## 3. Standard 4-Step Execution Workflow

### Step 1 — Prepare & Push Locally
1. Implement changes in `src/tdan/` and `scripts/run_<experiment>.py` (must accept `--out_dir`, `--resume`, `--save_best_weights`).
2. Run local checks:
   ```powershell
   ruff check src/tdan tests scripts
   pytest tests/test_repo_guardrails.py -v
   ```
3. Commit and push to the active GitHub branch; record `<branch>` and `<short_sha>`.

### Step 2 — Run on Colab Pro T4 (`notebooks/tdan_colab_runner.ipynb`)
1. Open `notebooks/tdan_colab_runner.ipynb` in Colab Pro with **T4 GPU**.
2. Set the top configuration cell:
   - `BRANCH = "feat/dual-compartment-scale"`
   - `COMMIT_SHA = "<short_sha>"` (or `"HEAD"`)
   - `EXPERIMENT_NAME = "<experiment_name>"`
   - `SCRIPT_CMD = "python scripts/run_<experiment>.py --seeds 0 1 2 3 4"`
   - `RESUME_DIR = ""` (optional: path to previous timestamped folder to resume)
3. Execute all 4 cells:
   - **Cell 1:** Mount Google Drive & verify T4 GPU + `triton` availability.
   - **Cell 2:** Clone/fetch repo and checkout exact `COMMIT_SHA`; install minimal dependencies (`ruff`, `pytest`, `triton` if missing).
   - **Cell 3:** Create timestamped folder `/content/drive/MyDrive/tdan_experiments/<EXPERIMENT_NAME>/<YYYYMMDD_HHMMSS>_<short_sha>/` and run `SCRIPT_CMD --out_dir <RUN_DIR> --resume`.
   - **Cell 4:** Verify `manifest.json`, `summary.md`, `telemetry.jsonl`, and `best_weights/` exist and print `summary.md`.

### Step 3 — Pull & Compare Results Locally (via `gdrive` skill)
1. Use the `gdrive` skill to list `/tdan_experiments/<experiment_name>/` sorted by timestamp folder name.
2. Download **`summary.md`** first (fast, low-context check of pass/fail & key metrics).
3. Download **`manifest.json`** (and `telemetry.jsonl` if diagnosing dynamical instability) into local `outputs/<experiment_name>/<timestamp>_<sha>/`.
4. Leave heavy `best_weights/*.pt` on Google Drive unless specifically needed for local inference/evaluation.

### Step 4 — Review & Record
1. Compare the new timestamped run against previous baseline runs (`tdan-phase3` or earlier timestamp folders).
2. Run independent **Reviewer #2** audit before closing any Stage-Gate.
3. Record honest results (including negative findings via `ADR-XXX`) in the active roadmap/spec and commit.
