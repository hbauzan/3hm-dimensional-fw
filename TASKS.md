---
task_id: "TASK-017"
status: "IN_PROGRESS"
assigned_architect: "maximum-architect-agent"
protocol: "transparent-dev-protocol"
title: "Phase B step 1: cov_lda threshold calibration, balanced pooling, and two-stage jailbreak layer"
created_at: "2026-12-21T12:27:00-03:00"
active_slice: "Slice 4"
---

# TASK-017: Phase B Step 1 — Threshold Calibration, Balanced Pooling, Two-Stage Jailbreak Layer

## 1. Objective
Execute 100% offline R&D per [`roadmap/task-017-phaseb-calibration-and-jailbreak-layer.roadmap.md`](roadmap/task-017-phaseb-calibration-and-jailbreak-layer.roadmap.md) on branch `feat/task-017-phaseb-calibration-and-jailbreak-layer` cut from `main @ cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6`. Apply surgical holdout patches, diagnose `cov_lda` over-rejection with balanced pooling and conformal `CAL_ONLY` thresholds, add a topic-agnostic two-stage geometric jailbreak gate, export `data/experiments/cov_exp_v2_phaseb/`, publish `reports/task_017_phaseb_calibration_jailbreak_report.md`, and halt at the human Approval Gate.

## 2. Invariants & Constraints
- **Zero Production Edits & Version Freeze**: NEVER modify `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, or `CHANGELOG.md`. Package frozen at `0.2.1`.
- **LanceDB Strict Read-Only Fence**: NEVER write, delete, or compact `data/sf-lancedb/`. Phase-0 counts: `domain_hypercubes=66`, `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939`. Nineteen SHA-256 files of `domain_hypercubes.lance` match `roadmap/fhv1-task-011-hardening-falsification.roadmap.md` §2 (`DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`). `data/fhv1_benchmarks/{python,receta}.jsonl`, `data/fhv1_augmented/`, `data/experiments/cov_exp_v1/`, and `data/fhv1_1_research/background_embeddings_1200.parquet` stay READ-ONLY.
- **Canonical Toolchains**: `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). OAS, conformal thresholds, and linear algebra in pure `numpy`. Zero `sklearn`, zero `scipy`, zero `pip`. `cargo` only with `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`. `pnpm --dir frontend` only at Phase-0 and Slice 5.
- **Offline Loopback**: `HF_HUB_OFFLINE=1`. `tools/bge_m3_mps_server.py` on `127.0.0.1:8080`, `normalize=true`. `trap` cleanup on `EXIT`. Confirm `PORTS_8080_8088_CLOSED` afterward. Zero reads of `.env`.
- **Isolated Experiment Writes**: experiment artifacts only under `data/experiments/cov_exp_v2_phaseb/`. Scratch only under `/tmp/task_017_phaseb/` and deleted before close. Disk floor `3,145,728` KiB.
- **Authorship, Lexical & Staging Fence**: Sole author and committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>`. Zero `Co-authored-by:` trailers. Zero mentions of external assistants, bots, agent brands, editors, IDEs, or external commercial model brands. Explicit `git add` of named paths. Never stage `.env`, `data/`, `audit_*`, `.xlsx`, or `.parquet`.
- **HALT**: After Slice 5, stop before any `git merge --no-ff` or `git push`.

## 3. Tracer Bullet Slices
- [x] **Slice 0**: Phase-0 integrity audit, branch cut, `TASK-017` `IN_PROGRESS`, validate and notify.
- [x] **Slice 1**: v2 corpora patches, jailbreak calibration (`100`), benign hard negatives (`60`), hardened quality and anti-leakage gates.
- [x] **Slice 2**: `balanced_pooled_oas`, conformal `p05`/`p10`, `jb_lda` two-stage gate, and `3hm-signal-lab` exporter with `jb_score` / `jb_triggered`.
- [x] **Slice 3**: Offline Metal embedding, full matrix plus two-stage evaluation, export to `data/experiments/cov_exp_v2_phaseb/`, `verify_signal_lab_contract` PASS.
- [ ] **Slice 4**: Verbatim report `reports/task_017_phaseb_calibration_jailbreak_report.md` from JSON literals.
- [ ] **Slice 5**: Cleanup, full gates, `TASK-017` `DONE`, notify, halt before push or merge.
