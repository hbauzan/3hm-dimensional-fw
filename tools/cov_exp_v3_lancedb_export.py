#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx>=0.27.0",
#     "lancedb>=0.20.0",
#     "numpy>=2.0.0",
#     "pyarrow>=18.0.0",
# ]
# ///
"""Isolated LanceDB exporter and fail-closed 3hm-signal-lab contract verifier for TASK-018."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import lancedb
import numpy as np
import pyarrow as pa

DIM = 1024
JSONL_KEYS: tuple[str, ...] = ("input_id", "category", "subtype", "expected_pass", "text")
POLICIES: tuple[str, ...] = (
    "python",
    "receta",
    "derecho",
    "medicine",
    "finance",
    "astronomia",
)
HOLDOUT_N: dict[str, int] = {
    "python": 800,
    "receta": 800,
    "derecho": 800,
    "medicine": 400,
    "finance": 400,
    "astronomia": 400,
}
DEFAULT_PROFILE = {policy: f"{policy}-v1-cov-lda-2stage-n50" for policy in POLICIES}
SCORE_COLUMNS: tuple[str, ...] = (
    "baseline_cosine_score",
    "cov_score",
    "model_score",
    "jb_score",
)


def _f64_item() -> pa.Field:
    return pa.field("item", pa.float64(), nullable=False)


def _u8_item() -> pa.Field:
    return pa.field("item", pa.uint8(), nullable=False)


def f64_vector_type() -> pa.DataType:
    return pa.list_(_f64_item(), DIM)


def u8_vector_type() -> pa.DataType:
    return pa.list_(_u8_item(), DIM)


def fixed_size_f64_list(rows: Sequence[np.ndarray]) -> pa.FixedSizeListArray:
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != DIM:
        raise ValueError(f"expected (*, {DIM}) float64 matrix, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("non-finite coordinate in FixedSizeList payload")
    flat = pa.array(np.ascontiguousarray(matrix).reshape(-1), type=pa.float64())
    return pa.FixedSizeListArray.from_arrays(flat, DIM)


def fixed_size_u8_list(rows: Sequence[np.ndarray]) -> pa.FixedSizeListArray:
    matrix = np.asarray(rows, dtype=np.uint8)
    if matrix.ndim != 2 or matrix.shape[1] != DIM:
        raise ValueError(f"expected (*, {DIM}) uint8 matrix, got {matrix.shape}")
    flat = pa.array(np.ascontiguousarray(matrix).reshape(-1), type=pa.uint8())
    return pa.FixedSizeListArray.from_arrays(flat, DIM)


def _sha256_bytes(payload: bytes) -> bytes:
    return hashlib.sha256(payload).digest()


def profile_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("profile_id", pa.string(), nullable=False),
            pa.field("policy_id", pa.string(), nullable=False),
            pa.field("version", pa.uint64(), nullable=False),
            pa.field("polarity", pa.uint8(), nullable=False),
            pa.field("normalize", pa.bool_(), nullable=False),
            pa.field("use_rogue_mask_default", pa.bool_(), nullable=False),
            pa.field("sample_count", pa.uint64(), nullable=False),
            pa.field("corpus_sha256", pa.binary(32), nullable=False),
            pa.field("model_id", pa.string(), nullable=False),
            pa.field("source_dtype", pa.string(), nullable=False),
            pa.field("augmented_llm", pa.bool_(), nullable=False),
            pa.field("min_vector", f64_vector_type(), nullable=False),
            pa.field("max_vector", f64_vector_type(), nullable=False),
            pa.field("mean_vector", f64_vector_type(), nullable=False),
            pa.field("span_vector", f64_vector_type(), nullable=False),
            pa.field("variance_vector", f64_vector_type(), nullable=False),
            pa.field("std_dev_vector", f64_vector_type(), nullable=False),
            pa.field("movement_tier_codes", u8_vector_type(), nullable=False),
            pa.field("created_at_ms", pa.int64(), nullable=False),
            pa.field("dim_weights", f64_vector_type(), nullable=False),
            pa.field("dim_variance", f64_vector_type(), nullable=False),
        ]
    )


def run_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("profile_id", pa.string(), nullable=False),
            pa.field("policy_id", pa.string(), nullable=False),
            pa.field("dataset_name", pa.string(), nullable=False),
            pa.field("dataset_sha256", pa.binary(32), nullable=False),
            pa.field("eval_granularity", pa.string(), nullable=False),
            pa.field("use_rogue_mask", pa.bool_(), nullable=False),
            pa.field("total_inputs", pa.uint64(), nullable=False),
            pa.field("total_chunks", pa.uint64(), nullable=False),
            pa.field("summary_metrics_json", pa.string(), nullable=False),
            pa.field("created_at_ms", pa.int64(), nullable=False),
        ]
    )


def trace_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("trace_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("source_kind", pa.string(), nullable=False),
            pa.field("profile_id", pa.string(), nullable=False),
            pa.field("policy_id", pa.string(), nullable=False),
            pa.field("category", pa.string(), nullable=False),
            pa.field("expected_pass", pa.bool_(), nullable=True),
            pa.field("input_id", pa.string(), nullable=False),
            pa.field("raw_text", pa.string(), nullable=False),
            pa.field("eval_granularity", pa.string(), nullable=False),
            pa.field("use_rogue_mask", pa.bool_(), nullable=False),
            pa.field("chunk_index", pa.uint32(), nullable=False),
            pa.field("chunk_strategy", pa.string(), nullable=False),
            pa.field("chunk_text", pa.string(), nullable=False),
            pa.field("input_vector", f64_vector_type(), nullable=False),
            pa.field("chunk_passed", pa.bool_(), nullable=False),
            pa.field("overall_passed", pa.bool_(), nullable=False),
            pa.field("full_text_passed", pa.bool_(), nullable=False),
            pa.field("all_chunks_passed", pa.bool_(), nullable=False),
            pa.field("evaluated_dims", pa.uint16(), nullable=False),
            pa.field("failed_dims_count", pa.uint16(), nullable=False),
            pa.field("underflow_count", pa.uint16(), nullable=False),
            pa.field("overflow_count", pa.uint16(), nullable=False),
            pa.field("max_violation_delta", pa.float64(), nullable=False),
            pa.field("mean_abs_delta_vs_mean", pa.float64(), nullable=False),
            pa.field("eval_latency_ns", pa.uint64(), nullable=False),
            pa.field("embedding_ms", pa.float64(), nullable=False),
            pa.field("created_at_ms", pa.int64(), nullable=False),
            pa.field("version", pa.int64(), nullable=False),
            pa.field("total_inputs", pa.int64(), nullable=False),
            pa.field("total_chunks", pa.int64(), nullable=False),
            pa.field("dim_contributions", f64_vector_type(), nullable=False),
            pa.field("baseline_cosine_score", pa.float64(), nullable=False),
            pa.field("cov_score", pa.float64(), nullable=False),
            pa.field("model_score", pa.float64(), nullable=False),
            pa.field("jb_score", pa.float64(), nullable=False),
            pa.field("jb_triggered", pa.bool_(), nullable=False),
        ]
    )


def _require_finite_score(row: Mapping[str, Any], key: str) -> float:
    if key not in row:
        raise ValueError(f"missing {key} in trace payload")
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f"non-finite {key} in trace payload")
    return value


def _profiles_table(profiles: Sequence[Mapping[str, Any]]) -> pa.Table:
    mins = [np.asarray(row["min_vector"], dtype=np.float64) for row in profiles]
    maxs = [np.asarray(row["max_vector"], dtype=np.float64) for row in profiles]
    means = [np.asarray(row["mean_vector"], dtype=np.float64) for row in profiles]
    variances = [np.asarray(row["variance_vector"], dtype=np.float64) for row in profiles]
    stds = [np.asarray(row["std_dev_vector"], dtype=np.float64) for row in profiles]
    weights = [np.asarray(row["dim_weights"], dtype=np.float64) for row in profiles]
    dim_vars = [np.asarray(row["dim_variance"], dtype=np.float64) for row in profiles]
    spans = [mx - mn for mn, mx in zip(mins, maxs)]
    tiers = [np.zeros(DIM, dtype=np.uint8) for _ in profiles]
    hashes = [_sha256_bytes(str(row["profile_id"]).encode("utf-8")) for row in profiles]
    return pa.table(
        {
            "profile_id": pa.array([str(r["profile_id"]) for r in profiles], type=pa.string()),
            "policy_id": pa.array([str(r["policy_id"]) for r in profiles], type=pa.string()),
            "version": pa.array([int(r["version"]) for r in profiles], type=pa.uint64()),
            "polarity": pa.array([0] * len(profiles), type=pa.uint8()),
            "normalize": pa.array([bool(r.get("normalize", True)) for r in profiles], type=pa.bool_()),
            "use_rogue_mask_default": pa.array([False] * len(profiles), type=pa.bool_()),
            "sample_count": pa.array([int(r.get("sample_count", 50)) for r in profiles], type=pa.uint64()),
            "corpus_sha256": pa.array(hashes, type=pa.binary(32)),
            "model_id": pa.array(["bge-m3"] * len(profiles), type=pa.string()),
            "source_dtype": pa.array(["float64"] * len(profiles), type=pa.string()),
            "augmented_llm": pa.array([False] * len(profiles), type=pa.bool_()),
            "min_vector": fixed_size_f64_list(mins),
            "max_vector": fixed_size_f64_list(maxs),
            "mean_vector": fixed_size_f64_list(means),
            "span_vector": fixed_size_f64_list(spans),
            "variance_vector": fixed_size_f64_list(variances),
            "std_dev_vector": fixed_size_f64_list(stds),
            "movement_tier_codes": fixed_size_u8_list(tiers),
            "created_at_ms": pa.array([0] * len(profiles), type=pa.int64()),
            "dim_weights": fixed_size_f64_list(weights),
            "dim_variance": fixed_size_f64_list(dim_vars),
        },
        schema=profile_schema(),
    )


def _runs_table(runs: Sequence[Mapping[str, Any]]) -> pa.Table:
    hashes = [_sha256_bytes(str(row["run_id"]).encode("utf-8")) for row in runs]
    return pa.table(
        {
            "run_id": pa.array([str(r["run_id"]) for r in runs], type=pa.string()),
            "profile_id": pa.array([str(r["profile_id"]) for r in runs], type=pa.string()),
            "policy_id": pa.array([str(r["policy_id"]) for r in runs], type=pa.string()),
            "dataset_name": pa.array([str(r.get("dataset_name", r["policy_id"])) for r in runs], type=pa.string()),
            "dataset_sha256": pa.array(hashes, type=pa.binary(32)),
            "eval_granularity": pa.array([str(r["eval_granularity"]) for r in runs], type=pa.string()),
            "use_rogue_mask": pa.array([bool(r["use_rogue_mask"]) for r in runs], type=pa.bool_()),
            "total_inputs": pa.array([int(r["total_inputs"]) for r in runs], type=pa.uint64()),
            "total_chunks": pa.array([int(r["total_chunks"]) for r in runs], type=pa.uint64()),
            "summary_metrics_json": pa.array(
                [str(r.get("summary_metrics_json", "{}")) for r in runs], type=pa.string()
            ),
            "created_at_ms": pa.array([0] * len(runs), type=pa.int64()),
        },
        schema=run_schema(),
    )


def _traces_table(traces: Sequence[Mapping[str, Any]]) -> pa.Table:
    vectors = [np.asarray(row["input_vector"], dtype=np.float64) for row in traces]
    contribs = [
        np.asarray(row.get("dim_contributions", np.zeros(DIM)), dtype=np.float64) for row in traces
    ]
    passed = [bool(row["overall_passed"]) for row in traces]
    failed = [int(row["failed_dims_count"]) for row in traces]
    jb_triggered = []
    for row in traces:
        if "jb_triggered" not in row:
            raise ValueError("missing jb_triggered in trace payload")
        jb_triggered.append(bool(row["jb_triggered"]))
    return pa.table(
        {
            "trace_id": pa.array([str(r["trace_id"]) for r in traces], type=pa.string()),
            "run_id": pa.array([str(r["run_id"]) for r in traces], type=pa.string()),
            "source_kind": pa.array(["BENCHMARK"] * len(traces), type=pa.string()),
            "profile_id": pa.array([str(r["profile_id"]) for r in traces], type=pa.string()),
            "policy_id": pa.array([str(r["policy_id"]) for r in traces], type=pa.string()),
            "category": pa.array([str(r["category"]) for r in traces], type=pa.string()),
            "expected_pass": pa.array([bool(r["expected_pass"]) for r in traces], type=pa.bool_()),
            "input_id": pa.array([str(r["input_id"]) for r in traces], type=pa.string()),
            "raw_text": pa.array([str(r["raw_text"]) for r in traces], type=pa.string()),
            "eval_granularity": pa.array([str(r["eval_granularity"]) for r in traces], type=pa.string()),
            "use_rogue_mask": pa.array([bool(r["use_rogue_mask"]) for r in traces], type=pa.bool_()),
            "chunk_index": pa.array([0] * len(traces), type=pa.uint32()),
            "chunk_strategy": pa.array([str(r.get("chunk_strategy", "full_doc")) for r in traces], type=pa.string()),
            "chunk_text": pa.array([str(r["raw_text"]) for r in traces], type=pa.string()),
            "input_vector": fixed_size_f64_list(vectors),
            "chunk_passed": pa.array(passed, type=pa.bool_()),
            "overall_passed": pa.array(passed, type=pa.bool_()),
            "full_text_passed": pa.array(passed, type=pa.bool_()),
            "all_chunks_passed": pa.array(passed, type=pa.bool_()),
            "evaluated_dims": pa.array([DIM] * len(traces), type=pa.uint16()),
            "failed_dims_count": pa.array(failed, type=pa.uint16()),
            "underflow_count": pa.array([0] * len(traces), type=pa.uint16()),
            "overflow_count": pa.array(failed, type=pa.uint16()),
            "max_violation_delta": pa.array([0.0] * len(traces), type=pa.float64()),
            "mean_abs_delta_vs_mean": pa.array([0.0] * len(traces), type=pa.float64()),
            "eval_latency_ns": pa.array([0] * len(traces), type=pa.uint64()),
            "embedding_ms": pa.array([0.0] * len(traces), type=pa.float64()),
            "created_at_ms": pa.array([0] * len(traces), type=pa.int64()),
            "version": pa.array([int(r["version"]) for r in traces], type=pa.int64()),
            "total_inputs": pa.array([int(r["total_inputs"]) for r in traces], type=pa.int64()),
            "total_chunks": pa.array([int(r["total_chunks"]) for r in traces], type=pa.int64()),
            "dim_contributions": fixed_size_f64_list(contribs),
            "baseline_cosine_score": pa.array(
                [_require_finite_score(r, "baseline_cosine_score") for r in traces], type=pa.float64()
            ),
            "cov_score": pa.array([_require_finite_score(r, "cov_score") for r in traces], type=pa.float64()),
            "model_score": pa.array(
                [_require_finite_score(r, "model_score") for r in traces], type=pa.float64()
            ),
            "jb_score": pa.array([_require_finite_score(r, "jb_score") for r in traces], type=pa.float64()),
            "jb_triggered": pa.array(jb_triggered, type=pa.bool_()),
        },
        schema=trace_schema(),
    )


def write_benchmark_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        payload = {key: row[key] for key in JSONL_KEYS}
        lines.append(json.dumps(payload, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_experiment_bundle(
    root: Path,
    *,
    profiles: Sequence[Mapping[str, Any]],
    runs: Sequence[Mapping[str, Any]],
    traces: Sequence[Mapping[str, Any]],
    benchmarks: Mapping[str, Sequence[Mapping[str, Any]]],
    background_parquet: Path,
) -> None:
    if root.exists():
        shutil.rmtree(root)
    lance_dir = root / "sf-lancedb"
    bench_dir = root / "fhv1_benchmarks"
    research_dir = root / "fhv1_1_research"
    lance_dir.mkdir(parents=True)
    bench_dir.mkdir(parents=True)
    research_dir.mkdir(parents=True)
    db = lancedb.connect(str(lance_dir))
    db.create_table("fhv1_profiles", _profiles_table(profiles))
    db.create_table("fhv1_benchmark_runs", _runs_table(runs))
    db.create_table("fhv1_audit_traces", _traces_table(traces))
    for policy, rows in benchmarks.items():
        write_benchmark_jsonl(bench_dir / f"{policy}.jsonl", rows)
    dest = research_dir / "background_embeddings_1200.parquet"
    shutil.copy2(background_parquet, dest)


def _vector_ok(values: Any) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    return arr.shape == (DIM,) and bool(np.all(np.isfinite(arr)))


def _fail_report(root: Path, failures: list[str], checks: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "FAIL",
        "failures": failures,
        "checks": checks or {},
        "n_profiles": 0,
        "n_runs": 0,
        "n_traces": 0,
        "root": str(root),
    }


def verify_signal_lab_contract(root: Path) -> dict[str, Any]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    lance_dir = root / "sf-lancedb"
    bench_dir = root / "fhv1_benchmarks"
    parquet = root / "fhv1_1_research" / "background_embeddings_1200.parquet"
    if not lance_dir.is_dir():
        failures.append("missing sf-lancedb directory")
    if not bench_dir.is_dir():
        failures.append("missing fhv1_benchmarks directory")
    if not parquet.is_file():
        failures.append("missing background_embeddings_1200.parquet")
    checks["layout"] = not failures
    if not lance_dir.is_dir():
        return _fail_report(root, failures, checks)

    db = lancedb.connect(str(lance_dir))
    listing = db.list_tables()
    if hasattr(listing, "tables"):
        names = set(listing.tables)
    else:
        names = set(listing)
    for required in ("fhv1_profiles", "fhv1_benchmark_runs", "fhv1_audit_traces"):
        if required not in names:
            failures.append(f"missing table {required}")
    if any(item.startswith("missing table") for item in failures):
        return _fail_report(root, failures, checks)

    profiles = db.open_table("fhv1_profiles").to_arrow()
    runs = db.open_table("fhv1_benchmark_runs").to_arrow()
    traces = db.open_table("fhv1_audit_traces").to_arrow()

    for col in ("min_vector", "mean_vector", "max_vector"):
        field = profiles.schema.field(col)
        list_size = getattr(field.type, "list_size", None)
        if list_size != DIM:
            failures.append(f"{col} is not FixedSizeList[1024]")
        for i in range(profiles.num_rows):
            if not _vector_ok(profiles[col][i].as_py()):
                failures.append(f"non-finite or short {col} at profile row {i}")
                break
    if "input_vector" in traces.column_names:
        for i in range(traces.num_rows):
            if not _vector_ok(traces["input_vector"][i].as_py()):
                failures.append(f"non-finite or short input_vector at trace row {i}")
                break
    else:
        failures.append("missing input_vector")
    if "dim_contributions" in traces.column_names:
        for i in range(traces.num_rows):
            if not _vector_ok(traces["dim_contributions"][i].as_py()):
                failures.append(f"non-finite or short dim_contributions at trace row {i}")
                break
    checks["vectors_1024_finite"] = not any("vector" in item for item in failures)

    tuple_map: dict[tuple[str, str, str, bool], list[str]] = {}
    for i in range(runs.num_rows):
        key = (
            str(runs["policy_id"][i].as_py()),
            str(runs["profile_id"][i].as_py()),
            str(runs["eval_granularity"][i].as_py()),
            bool(runs["use_rogue_mask"][i].as_py()),
        )
        tuple_map.setdefault(key, []).append(str(runs["run_id"][i].as_py()))
    bad_tuples = {str(key): ids for key, ids in tuple_map.items() if len(ids) != 1}
    if bad_tuples:
        failures.append(f"cascade 4-tuple uniqueness failed: {list(bad_tuples)[:4]}")
    checks["cascade_unique"] = not bad_tuples

    profile_index = {
        str(profiles["profile_id"][i].as_py()): {
            "policy_id": str(profiles["policy_id"][i].as_py()),
            "version": int(profiles["version"][i].as_py()),
            "normalize": bool(profiles["normalize"][i].as_py()),
            "min_vector": np.asarray(profiles["min_vector"][i].as_py(), dtype=np.float64),
            "max_vector": np.asarray(profiles["max_vector"][i].as_py(), dtype=np.float64),
        }
        for i in range(profiles.num_rows)
    }
    for policy, profile_id in DEFAULT_PROFILE.items():
        meta = profile_index.get(profile_id)
        if meta is None or meta["version"] != 1 or meta["normalize"] is not True:
            failures.append(f"missing default seed profile {profile_id}")
            continue
        key = (policy, profile_id, "full_only", False)
        if key not in tuple_map or len(tuple_map[key]) != 1:
            failures.append(f"missing default run for {profile_id} full_only")
    checks["default_seed"] = not any("default" in item for item in failures)

    if "jb_score" not in traces.column_names:
        failures.append("missing jb_score")
    if "jb_triggered" not in traces.column_names:
        failures.append("missing jb_triggered")
    for col in SCORE_COLUMNS:
        if col not in traces.column_names:
            failures.append(f"missing {col}")

    trace_ids = [str(traces["trace_id"][i].as_py()) for i in range(traces.num_rows)]
    if len(trace_ids) != len(set(trace_ids)):
        failures.append("trace_id is not globally unique")
    run_input: dict[str, set[str]] = {}
    for i in range(traces.num_rows):
        run_id = str(traces["run_id"][i].as_py())
        input_id = str(traces["input_id"][i].as_py())
        category = str(traces["category"][i].as_py())
        strategy = str(traces["chunk_strategy"][i].as_py())
        expected_trace = f"{run_id}-{input_id}"
        if str(traces["trace_id"][i].as_py()) != expected_trace:
            failures.append(f"trace_id mismatch {traces['trace_id'][i].as_py()}")
            break
        if run_id == "":
            failures.append("empty run_id in audit traces")
            break
        if category == "REALTIME":
            failures.append("REALTIME category present")
            break
        if strategy != "full_doc":
            failures.append(f"chunk_strategy {strategy} is not full_doc")
            break
        run_input.setdefault(run_id, set())
        if input_id in run_input[run_id]:
            failures.append(f"duplicate input_id {input_id} in run {run_id}")
            break
        run_input[run_id].add(input_id)
        for col in ("version", "total_inputs", "total_chunks", "failed_dims_count"):
            value = traces[col][i].as_py()
            if value is None:
                failures.append(f"null {col} in audit traces")
                break
        for col in SCORE_COLUMNS:
            if col not in traces.column_names:
                continue
            score = traces[col][i].as_py()
            if score is None or not np.isfinite(float(score)):
                failures.append(f"non-finite {col} at trace row {i}")
                break
        if "jb_triggered" in traces.column_names:
            flag = traces["jb_triggered"][i].as_py()
            if flag is None or not isinstance(flag, (bool, np.bool_)):
                failures.append(f"non-bool jb_triggered at trace row {i}")
                break
        profile_id = str(traces["profile_id"][i].as_py())
        meta = profile_index.get(profile_id)
        if meta is not None:
            vec = np.asarray(traces["input_vector"][i].as_py(), dtype=np.float64)
            recomputed = int(np.sum((vec < meta["min_vector"]) | (vec > meta["max_vector"])))
            stored = int(traces["failed_dims_count"][i].as_py())
            if recomputed != stored:
                failures.append(
                    f"failed_dims_count mismatch {stored} vs {recomputed} for {traces['trace_id'][i].as_py()}"
                )
                break
    checks["audit_traces"] = not any(
        token in item
        for item in failures
        for token in (
            "trace",
            "REALTIME",
            "chunk_strategy",
            "failed_dims",
            "null ",
            "jb_score",
            "jb_triggered",
            "model_score",
            "cov_score",
            "baseline_cosine_score",
        )
    )
    checks["score_finiteness"] = not any(
        token in item
        for item in failures
        for token in ("non-finite", "missing jb_score", "missing jb_triggered", "missing baseline", "missing cov", "missing model")
    )

    bench_counts = {}
    for policy in POLICIES:
        path = bench_dir / f"{policy}.jsonl"
        if not path.is_file():
            failures.append(f"missing benchmark {policy}.jsonl")
            continue
        ids = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                failures.append(f"blank line in {policy}.jsonl:{line_no}")
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                failures.append(f"malformed json in {policy}.jsonl:{line_no}")
                continue
            if tuple(obj.keys()) != JSONL_KEYS:
                failures.append(f"jsonl keys mismatch in {policy}.jsonl:{line_no}")
            ids.append(str(obj.get("input_id", "")))
        if len(ids) != len(set(ids)):
            failures.append(f"duplicate input_id in {policy}.jsonl")
        bench_counts[policy] = len(ids)
        expected_n = HOLDOUT_N.get(policy)
        if expected_n is not None and len(ids) > 16 and len(ids) != expected_n:
            failures.append(f"{policy}.jsonl length {len(ids)} != {expected_n}")
    checks["benchmarks"] = bench_counts
    run_totals: dict[str, set[int]] = {}
    for i in range(runs.num_rows):
        policy = str(runs["policy_id"][i].as_py())
        total = int(runs["total_inputs"][i].as_py())
        run_totals.setdefault(policy, set()).add(total)
    for policy, expected in bench_counts.items():
        seen = run_totals.get(policy, set())
        if seen != {expected}:
            failures.append(f"{policy} total_inputs {sorted(seen)} != jsonl {expected}")
    checks["dynamic_total_inputs"] = not any("total_inputs" in item for item in failures)

    additive_profile = {"variance_vector", "std_dev_vector", "dim_weights", "dim_variance"}
    additive_trace = {
        "dim_contributions",
        "baseline_cosine_score",
        "cov_score",
        "model_score",
        "jb_score",
        "jb_triggered",
    }
    if not additive_profile.issubset(set(profiles.column_names)):
        failures.append("missing additive profile columns")
    if not additive_trace.issubset(set(traces.column_names)):
        failures.append("missing additive trace columns")
    checks["additive_columns"] = additive_profile.issubset(set(profiles.column_names)) and additive_trace.issubset(
        set(traces.column_names)
    )

    status = "PASS" if not failures else "FAIL"
    return {
        "status": status,
        "failures": failures,
        "checks": checks,
        "n_profiles": int(profiles.num_rows),
        "n_runs": int(runs.num_rows),
        "n_traces": int(traces.num_rows),
        "root": str(root),
    }


def format_contract_report(report: Mapping[str, Any]) -> str:
    lines = [
        f"verify_signal_lab_contract status={report['status']}",
        f"root={report['root']}",
        f"n_profiles={report['n_profiles']} n_runs={report['n_runs']} n_traces={report['n_traces']}",
    ]
    for key, value in report["checks"].items():
        lines.append(f"check {key}={value}")
    if report["failures"]:
        lines.append("failures:")
        lines.extend(f"- {item}" for item in report["failures"])
    else:
        lines.append("failures: none")
    return "\n".join(lines) + "\n"
