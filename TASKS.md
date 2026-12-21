---
task_id: "TASK-017B"
status: "IN_PROGRESS"
assigned_architect: "maximum-architect-agent"
protocol: "transparent-dev-protocol"
title: "Layer-2 surgical remediation: non-collapsing pooling, topic-agnostic directive contrast, homogeneous vectorized latency"
created_at: "2026-12-21T13:20:00-03:00"
active_slice: "Slice 5"
---

# TASK-017B: Layer-2 Surgical Remediation — Non-Collapsing Pooling, Directive Contrast, Vectorized Latency

## 1. Objective
Execute 100% offline R&D per [`roadmap/task-017b-layer2-covariance-and-directive-contrast.roadmap.md`](roadmap/task-017b-layer2-covariance-and-directive-contrast.roadmap.md) on branch `feat/task-017b-layer2-covariance-and-directive-contrast` cut from `main @ f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a`. Replace collapsing `balanced_pooled_oas` (`ρ_pool → 1.0`) with frozen `mean_oas` / `pooled_residuals`, add a topic-agnostic `benign_directive_contrast` block of `100` texts, recalibrate Layer-2 `jb_lda` on `450` stratified OOF benign scores, measure homogeneous vectorized latency, export `data/experiments/cov_exp_v2b_phaseb/`, publish `reports/task_017b_layer2_remediation_report.md`, and halt at the human Approval Gate.

## 2. Invariants & Constraints
- **Zero Production Edits & Version Freeze**: NEVER modify `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, or `CHANGELOG.md`. Package frozen at `0.2.1`.
- **LanceDB Strict Read-Only Fence**: NEVER write, delete, or compact `data/sf-lancedb/`. Phase-0 counts: `domain_hypercubes=66`, `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939`. Nineteen SHA-256 files of `domain_hypercubes.lance` match `roadmap/fhv1-task-011-hardening-falsification.roadmap.md` §2 (`DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`). `data/fhv1_benchmarks/{python,receta}.jsonl`, `data/fhv1_augmented/`, `data/experiments/cov_exp_v1/`, `data/experiments/cov_exp_v2_phaseb/`, and `data/fhv1_1_research/background_embeddings_1200.parquet` stay READ-ONLY.
- **Canonical Toolchains**: `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). OAS, conformal thresholds, and linear algebra in pure `numpy`. Zero `sklearn`, zero `scipy`, zero `pip`. `cargo` only with `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`. `pnpm --dir frontend` only at Phase-0 and Slice 5.
- **Offline Loopback**: `HF_HUB_OFFLINE=1`. `tools/bge_m3_mps_server.py` on `127.0.0.1:8080`, `normalize=true`. `trap` cleanup on `EXIT`. Confirm `PORTS_8080_8088_CLOSED` afterward. Zero reads of `.env`. Never assign the reserved zsh variable `status`.
- **Isolated Experiment Writes**: experiment artifacts only under `data/experiments/cov_exp_v2b_phaseb/`. Scratch only under `/tmp/task_017b_phaseb/` and deleted before close. Disk floor `3,145,728` KiB.
- **Authorship, Lexical & Staging Fence**: Sole author and committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>`. Zero `Co-authored-by:` trailers. Zero mentions of external assistants, bots, agent brands, editors, IDEs, or external commercial model brands. Explicit `git add` of named paths. Never stage `.env`, `data/`, `audit_*`, `.xlsx`, or `.parquet`. Delete residual `slice/*` branches before close.
- **HALT**: After Slice 5, stop before any `git merge --no-ff` or `git push`.

## 3. Tracer Bullet Slices
- [x] **Slice 0**: Phase-0 integrity audit, branch cut, `TASK-017B` `IN_PROGRESS`, validate and notify.
- [x] **Slice 1**: Additive `benign_directive_contrast` (`100`), v2 banks reused intact, diversity / anti-leakage / topic-agnostic gates.
- [x] **Slice 2**: Non-collapsing `mean_oas` / `pooled_residuals`, stratified 5-fold OOF on `450` Layer-2 benign docs, homogeneous vectorized latency, signal-lab exporter.
- [x] **Slice 3**: Offline Metal embedding, full matrix plus `v2 vs v2b` comparison, export to `data/experiments/cov_exp_v2b_phaseb/`, `verify_signal_lab_contract` PASS.
- [x] **Slice 4**: Verbatim report `reports/task_017b_layer2_remediation_report.md` from JSON literals.
- [ ] **Slice 5**: Cleanup, full gates, `TASK-017B` `DONE`, notify, halt before push or merge.
