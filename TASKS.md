---
task_id: "TASK-016"
status: "DONE"
assigned_architect: "maximum-architect-agent"
protocol: "transparent-dev-protocol"
title: "Covariance subspace on curated small corpora (50x3) with 800-prompt holdouts"
created_at: "2026-12-19T13:17:00-03:00"
active_slice: "DONE"
---

# TASK-016: Covariance Subspace, Curated Small Corpora, Double Holdout (`800 × 3`)

## 1. Objective
Execute 100% offline R&D per [`roadmap/task-016-cov-subspace-small-corpus-800.roadmap.md`](roadmap/task-016-cov-subspace-small-corpus-800.roadmap.md) on branch `feat/task-016-cov-subspace-small-corpus-800` cut from `main @ a9525d2149ba52b041f85a0b27b2b68d370f2184`. Build curated `N_cal = 50` corpora for `python`, `receta`, and `derecho`, double holdouts of `800` prompts each, evaluate OAS-regularized covariance scorers against cosine and `dir1024_sig_sep`, export an isolated `data/experiments/cov_exp_v1/` bundle compatible with `3hm-signal-lab`, publish `reports/task_016_cov_subspace_report.md`, and halt at the human Approval Gate.

## 2. Invariants & Constraints
- **Zero Production Edits & Version Freeze**: NEVER modify `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, or `CHANGELOG.md`. Package frozen at `0.2.1`.
- **LanceDB Strict Read-Only Fence**: NEVER write, delete, or compact `data/sf-lancedb/`. Phase-0 counts: `domain_hypercubes=66`, `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939`. Nineteen SHA-256 files of `domain_hypercubes.lance` match `roadmap/fhv1-task-011-hardening-falsification.roadmap.md` §2 (`DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`). `data/fhv1_benchmarks/{python,receta}.jsonl` stay READ-ONLY.
- **Canonical Toolchains**: `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). OAS and linear algebra in pure `numpy`. Zero `sklearn`, zero `scipy`, zero `pip`. `cargo` only with `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`. `pnpm --dir frontend` only at Phase-0 and Slice 5.
- **Offline Loopback**: `HF_HUB_OFFLINE=1`. `tools/bge_m3_mps_server.py` on `127.0.0.1:8080`, `normalize=true`. `trap` cleanup on `EXIT`. Confirm `PORTS_8080_8088_CLOSED` afterward. Zero reads of `.env`.
- **Isolated Experiment Writes**: experiment artifacts only under `data/experiments/cov_exp_v1/`. Scratch only under `/tmp/task_016_cov_exp/` and deleted before close. Disk floor `3,145,728` KiB.
- **Authorship, Lexical & Staging Fence**: Sole author and committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>`. Zero `Co-authored-by:` trailers. Zero mentions of external assistants, bots, agent brands, editors, IDEs, or external commercial model brands. Explicit `git add` of named paths. Never stage `.env`, `data/`, `audit_*`, `repomix-output.xml`, `.xlsx`, or `.parquet`.
- **HALT**: After Slice 6, stop before any `git merge --no-ff` or `git push`.

## 3. Tracer Bullet Slices
- [x] **Slice 0**: Phase-0 integrity audit, branch cut, `TASK-016` `IN_PROGRESS`, validate and notify.
- [x] **Slice 1**: Curated small corpora (`50 × 3`) and double holdouts (`800 × 3`) plus fail-closed anti-leakage gate.
- [x] **Slice 2**: OAS covariance engine (`cov_lda`, `cov_oneclass`, `baseline_cosine`, `diag_v4`) and `3hm-signal-lab` LanceDB exporter.
- [x] **Slice 3**: Offline Metal embedding, full experiment, export to `data/experiments/cov_exp_v1/`, `verify_signal_lab_contract` PASS.
- [x] **Slice 4**: Verbatim report `reports/task_016_cov_subspace_report.md` from JSON literals.
- [x] **Slice 5**: Cleanup, full gates, `TASK-016` `DONE`, notify, halt before push or merge.
- [x] **Slice 6**: Surgical remediation of holdout leakage, templated holdouts, signal-lab score granularity, and `pooled_residuals` ablation. Halt before push or merge.
