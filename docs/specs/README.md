# Live Technical Specifications (`docs/specs/`)

Canonical architecture name: **Tripartite-MGDAN** (short: **MGDAN**; class `TripartiteMGDANNet` in `src/candidate1_mgdan/models_native.py`).
*(Obsolete Phase-0 specs `01`–`05` were retired; full history is preserved in Git.)*

| Document | Scope |
|---|---|
| [06_benchmark_fidelity_spec.md](06_benchmark_fidelity_spec.md) | Frozen benchmark protocols (11 suites), 3-tier baseline taxonomy, fidelity gate (`scripts/baseline_fidelity.py`) |
| [07_lean_contract_map.md](07_lean_contract_map.md) | Lean 4 ↔ PyTorch ↔ Test discharge map (mechanically checked via [contract_map.json](../../formal/mgdan/contract_map.json)) |
| [08_operator_novelty_audit.md](08_operator_novelty_audit.md) | Per-operator L1/L2/L3 bio-fidelity provenance + nearest ML analog novelty audit |
| [09_system_novelty_deepcheck.md](09_system_novelty_deepcheck.md) | 4-track system-level novelty survey (Stage 0 deep-check) |
| [../ROADMAP.md](../ROADMAP.md) | Living Stage-Gate workstream tracker |
| [../../formal/mgdan/README.md](../../formal/mgdan/README.md) | Explicit epistemological scope limits of Lean 4 proofs |
