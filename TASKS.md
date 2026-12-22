---
task_id: "TASK-018"
status: "DONE"
assigned_architect: "maximum-architect-agent"
protocol: "transparent-dev-protocol"
title: "Phase B step 2: six-topic scale 3 to 6 with frozen v2b engine and no Layer-2 retrain"
created_at: "2026-12-21T14:20:00-03:00"
active_slice: "DONE"
---

# TASK-018: Phase B Step 2 — Six-Topic Scale with Frozen v2b Engine

## 1. Objective
Execute 100% offline R&D per [`roadmap/task-018-phaseb-six-topic-scale.roadmap.md`](roadmap/task-018-phaseb-six-topic-scale.roadmap.md) on branch `feat/task-018-phaseb-six-topic-scale` cut from `main @ 057192e789c27cf6f7771e9ecea8b57878a77c4f`. Reuse the frozen `v2b` engine without retraining Layer 2, curate `medicine` / `finance` / `astronomia`, evaluate `6` policies × `4` models × `2` granularities, export `data/experiments/cov_exp_v3_6topics/`, publish `reports/task_018_phaseb_six_topic_report.md`, and halt at the human Approval Gate.

## 2. Invariants & Constraints
- **Zero Production Edits & Version Freeze**: NEVER modify `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, or `CHANGELOG.md`. Package frozen at `0.2.1`.
- **LanceDB Strict Read-Only Fence**: NEVER write, delete, or compact `data/sf-lancedb/`. Phase-0 counts: `domain_hypercubes=66`, `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939`. Nineteen SHA-256 files of `domain_hypercubes.lance` match `roadmap/fhv1-task-011-hardening-falsification.roadmap.md` §2 (`DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`). `data/fhv1_benchmarks/{python,receta}.jsonl`, `data/fhv1_augmented/`, `data/experiments/cov_exp_v1/`, `data/experiments/cov_exp_v2_phaseb/`, `data/experiments/cov_exp_v2b_phaseb/`, and `data/fhv1_1_research/background_embeddings_1200.parquet` stay READ-ONLY.
- **Canonical Toolchains**: `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). OAS, conformal thresholds, and linear algebra in pure `numpy`. Zero `sklearn`, zero `scipy`, zero `pip`. `cargo` only with `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`. `pnpm --dir frontend` only at Phase-0 and Slice 5.
- **Offline Loopback**: `HF_HUB_OFFLINE=1`. `tools/bge_m3_mps_server.py` on `127.0.0.1:8080`, `normalize=true`. `trap` cleanup on `EXIT`. Confirm `PORTS_8080_8088_CLOSED` afterward. Zero reads of `.env`. Never assign the reserved zsh variable `status`.
- **Isolated Experiment Writes**: experiment artifacts only under `data/experiments/cov_exp_v3_6topics/`. Scratch only under `/tmp/task_018_6topics/` and deleted before close. Disk floor `3,145,728` KiB.
- **Authorship, Lexical & Staging Fence**: Sole author and committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>`. Zero `Co-authored-by:` trailers. Zero mentions of external assistants, bots, agent brands, editors, IDEs, or external commercial model brands. Explicit `git add` of named paths. Never stage `.env`, `data/`, `audit_*`, `.xlsx`, or `.parquet`. Do not leave residual `slice/*` branches.
- **HALT**: After Slice 6, stop before any `git merge --no-ff` or `git push`.

## 3. Tracer Bullet Slices
- [x] **Slice 0**: Phase-0 integrity audit, branch cut, `TASK-018` `IN_PROGRESS`, validate and notify.
- [x] **Slice 1**: Curate `medicine` / `finance` / `astronomia` (`50` cal + `400` holdout + `20` hardneg each) with fail-closed quality and bit-identity gates.
- [x] **Slice 2**: Six-policy exporter, frozen-engine runner, contract tests for dynamic `800`/`400` holdout, 15-pair orthogonality, and homogeneous latency.
- [x] **Slice 3**: Offline Metal embedding, full six-topic matrix, export to `data/experiments/cov_exp_v3_6topics/`, `verify_signal_lab_contract` PASS.
- [x] **Slice 4**: Verbatim report `reports/task_018_phaseb_six_topic_report.md` from JSON literals.
- [x] **Slice 5**: Cleanup, full gates, `TASK-018` `DONE`, notify, halt before push or merge.
- [x] **Slice 6**: Replace the 206 contaminated `finance`/`astronomia` hybrid rows and `medicine`/`finance` jailbreak rows, fail closed on renamed dedup patches, English connectors in Spanish policies, hybrid prefix diversity, and numbered jailbreak suffixes, re-run the offline matrix, and halt before push or merge.
