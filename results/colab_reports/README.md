# Compact Colab Audit Reports (`results/colab_reports/`)

Colab notebook `notebooks/mgdan_colab_benchmarks.ipynb` (Cell 12 & Cell 13) exports timestamped reports here:
- `summary_<mode>_<YYYYMMDD_HHMMSS>_<gitsha>.md` — compact Markdown table (FAILURES & WEAKNESSES first)
- `summary_<mode>_<YYYYMMDD_HHMMSS>_<gitsha>.json` — full machine-readable Pareto & AuditStamp summary
- `run_manifest_<YYYYMMDD_HHMMSS>.json` — hardware, CUDA/PyTorch versions, and git SHA provenance
