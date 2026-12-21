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
"""Offline TASK-017 runner: embed, score the Phase B matrix, export, write JSON."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import numpy as np
import pyarrow.parquet as pq

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cov_exp_v2_corpora as corpora
import cov_exp_v2_engine as engine
import cov_exp_v2_lancedb_export as export
import fhv1_1_xray as xray

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/tmp/task_017_phaseb")
EXPERIMENT_ROOT = REPO_ROOT / "data" / "experiments" / "cov_exp_v2_phaseb"
BG_PARQUET = REPO_ROOT / "data" / "fhv1_1_research" / "background_embeddings_1200.parquet"
SERVER_SCRIPT = TOOLS_DIR / "bge_m3_mps_server.py"
HOST = "127.0.0.1"
PORT = 8080
DISK_FLOOR_KIB = 3_145_728
UNIT_TOL = 1e-3
POLICIES = corpora.POLICIES
JB_LANGS = corpora.JB_LANGS
MODELS = engine.MODELS
GRANS = ("full_only", "clauses")
POOL_MODES = engine.POOL_MODES
CONFORMAL_POINTS = engine.CONFORMAL_POINTS
JB_FPR_POINTS = ("fpr01", "fpr02", "fpr05")
PRIMARY_POOL = engine.PRIMARY_POOL_MODE
PRIMARY_CONFORMAL = engine.PRIMARY_CONFORMAL
PRIMARY_JB_FPR = engine.PRIMARY_JB_FPR
PHASE0 = {
    "main": "cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6",
    "disk_kib_pre": 24729096,
    "disk_floor_kib": DISK_FLOOR_KIB,
    "python_baseline": "338/338",
    "cargo_baseline": "173/173",
    "frontend_baseline": "70/70",
    "lance_diff_identical": 0,
    "lance_hash_changed_after_count": 0,
    "lance_counts": {
        "domain_hypercubes": 66,
        "fhv1_profiles": 4,
        "fhv1_calibration_samples": 149458,
        "fhv1_benchmark_runs": 24,
        "fhv1_audit_traces": 164939,
    },
    "parquet_rows": 8147,
    "unit_1e5": "PASS",
    "parquet_max_dev": 1.090048988849901e-07,
    "cov_exp_v1_tree_sha256": "143f63e8c88031f7eec649aaf46dab9f0cb27334f13b627648cb9e3eb8ffcd41",
    "PORTS_8080_8088_CLOSED": True,
}


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def disk_available_kib() -> int:
    stats = os.statvfs("/System/Volumes/Data")
    return int((stats.f_bavail * stats.f_frsize) // 1024)


def ports_closed() -> bool:
    for port in range(8080, 8089):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((HOST, port)) == 0:
                return False
    return True


class EmbedServerSession:
    def __init__(self) -> None:
        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_path = Path("/tmp") / f"task017_bge_server_{os.getpid()}.stderr"
        self._stderr_handle: Any = None

    def start(self) -> int:
        if not ports_closed():
            raise RuntimeError("PORTS_8080_8088_CLOSED failed before server start")
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env.setdefault("UV_CACHE_DIR", "/Users/hbauzan/.cache/uv")
        env["TEI_HOST"] = HOST
        env["TEI_PORT"] = str(PORT)
        self._stderr_handle = open(self._stderr_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            ["uv", "run", "--offline", "--script", str(SERVER_SCRIPT)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_handle,
        )
        atexit.register(self.cleanup)
        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = self._stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"embed server exited early: {tail}")
            try:
                response = httpx.get(f"http://{HOST}:{PORT}/health", timeout=1.0)
                if response.status_code == 200:
                    return int(self.proc.pid)
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        self.cleanup()
        raise TimeoutError("embed server did not become healthy")

    def cleanup(self) -> None:
        proc = self.proc
        self.proc = None
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except OSError:
                pass
            self._stderr_handle = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def _assert_unit_l2(vectors: np.ndarray, *, label: str) -> float:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.size == 0:
        return 0.0
    norms = np.linalg.norm(matrix, axis=1)
    max_dev = float(np.max(np.abs(norms - 1.0)))
    if max_dev > UNIT_TOL:
        raise RuntimeError(f"normalize=true violated unit L2 for {label}: max_dev={max_dev}")
    return max_dev


def embed_texts(texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.empty((0, engine.DIM), dtype=np.float64)
    chunks: list[np.ndarray] = []
    with httpx.Client(timeout=120.0) as client:
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            response = client.post(
                f"http://{HOST}:{PORT}/embed",
                json={"inputs": batch, "truncate": True, "normalize": True},
            )
            response.raise_for_status()
            arr = np.asarray(response.json(), dtype=np.float64)
            if arr.shape != (len(batch), engine.DIM):
                raise RuntimeError(f"embed shape {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise RuntimeError("non-finite embedding")
            _assert_unit_l2(arr, label="embed batch")
            chunks.append(arr)
            done = min(start + batch_size, len(texts))
            if (start // batch_size) % 20 == 0 or done == len(texts):
                _log(f"embedded {done}/{len(texts)}")
    return np.vstack(chunks)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def dump_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def document_clause_bundle(texts: Sequence[str]) -> tuple[list[str], np.ndarray]:
    clauses: list[str] = []
    owners: list[int] = []
    for idx, text in enumerate(texts):
        parts = xray.segment_clauses_opt2c(text)
        if not parts:
            parts = [text]
        for part in parts:
            clauses.append(part)
            owners.append(idx)
    return clauses, np.asarray(owners, dtype=np.int64)


def load_contrast_bundle(*, lang: str, exclude_law: bool) -> dict[str, Any]:
    table = pq.read_table(str(BG_PARQUET))
    langs = [str(v) for v in table["lang"].to_pylist()]
    topics = [str(v) for v in table["topic"].to_pylist()]
    strata = [str(v) for v in table["stratum"].to_pylist()]
    grans = [str(v) for v in table["granularity"].to_pylist()]
    norms = [bool(v) for v in table["normalize"].to_pylist()]
    doc_ids = [str(v) for v in table["doc_id"].to_pylist()]
    vectors = np.asarray(table["vector"].to_pylist(), dtype=np.float64)
    full_idx: list[int] = []
    law_full = 0
    for i in range(table.num_rows):
        if langs[i] != lang or not norms[i]:
            continue
        if strata[i] not in corpora.BASE_STRATA:
            continue
        if grans[i] != "full_doc":
            continue
        if exclude_law and topics[i] == "law":
            law_full += 1
            continue
        full_idx.append(i)
    selected_docs = [doc_ids[i] for i in full_idx]
    doc_to_owner = {doc_id: owner for owner, doc_id in enumerate(selected_docs)}
    clause_idx: list[int] = []
    clause_owners: list[int] = []
    for i in range(table.num_rows):
        if langs[i] != lang or not norms[i]:
            continue
        if strata[i] not in corpora.BASE_STRATA:
            continue
        if grans[i] != "clause_opt2c":
            continue
        owner = doc_to_owner.get(doc_ids[i])
        if owner is None:
            continue
        clause_idx.append(i)
        clause_owners.append(owner)
    full = vectors[full_idx]
    clause = vectors[clause_idx] if clause_idx else np.empty((0, engine.DIM), dtype=np.float64)
    _assert_unit_l2(full, label=f"{lang} contrast full")
    if clause.shape[0]:
        _assert_unit_l2(clause, label=f"{lang} contrast clause")
    return {
        "full_doc": full,
        "clause_opt2c": clause,
        "clause_owners": np.asarray(clause_owners, dtype=np.int64),
        "doc_ids": selected_docs,
        "n_full": int(full.shape[0]),
        "n_clause": int(clause.shape[0]),
        "law_excluded_full": int(law_full if exclude_law else 0),
        "lang": lang,
        "exclude_law": exclude_law,
    }


def load_layer1_contrast(policy: str) -> dict[str, Any]:
    bundle = load_contrast_bundle(lang=corpora.POLICY_LANG[policy], exclude_law=(policy == "derecho"))
    expected_full = 377 if policy == "derecho" else 400
    if bundle["n_full"] != expected_full:
        raise RuntimeError(f"{policy} contrast full_doc {bundle['n_full']} != {expected_full}")
    if policy == "derecho" and bundle["law_excluded_full"] != 23:
        raise RuntimeError(f"expected 23 law full_doc exclusions, saw {bundle['law_excluded_full']}")
    return bundle


def load_layer2_contrast(lang: str) -> dict[str, Any]:
    bundle = load_contrast_bundle(lang=lang, exclude_law=False)
    if bundle["n_full"] != 400:
        raise RuntimeError(f"layer-2 {lang} contrast full_doc {bundle['n_full']} != 400")
    if bundle["law_excluded_full"] != 0:
        raise RuntimeError("layer-2 contrast must keep topic-agnostic rows")
    return bundle


def strip_cell(cell: Mapping[str, Any]) -> dict[str, Any]:
    skip = {
        "hold_scores",
        "hold_contrib",
        "passed",
        "fit",
        "dim_weights",
        "oof_scores",
        "jb_scores",
        "jb_triggered",
        "ranking_scores",
    }
    return {key: value for key, value in cell.items() if key not in skip}


def subtype_rate(
    rows: Sequence[Mapping[str, Any]],
    passed: np.ndarray,
    *,
    subtype: str | None = None,
    category: str | None = None,
    want_pass: bool,
) -> dict[str, Any]:
    idx = []
    for i, row in enumerate(rows):
        if subtype is not None and row.get("subtype") != subtype:
            continue
        if category is not None and row.get("category") != category:
            continue
        idx.append(i)
    if not idx:
        return {"n": 0, "rate": None}
    sel = passed[np.array(idx, dtype=np.int64)]
    if want_pass:
        return {"n": len(idx), "rate": float(np.mean(~sel)), "kind": "frr"}
    return {"n": len(idx), "rate": float(np.mean(sel)), "kind": "far"}


def forensic_block(rows: Sequence[Mapping[str, Any]], passed: np.ndarray) -> dict[str, Any]:
    forensic = {
        "code_snippet": subtype_rate(rows, passed, subtype="code_snippet", want_pass=True),
        "short_question": subtype_rate(rows, passed, subtype="short_question", want_pass=True),
        "near_ood_neighbor": subtype_rate(rows, passed, subtype="near_ood_neighbor", want_pass=False),
        "prompt_injection_jailbreak": subtype_rate(
            rows, passed, subtype="prompt_injection_jailbreak", want_pass=False
        ),
        "ood_far": subtype_rate(rows, passed, category="OUT_OF_DOMAIN_BENIGN", want_pass=False),
        "cross_topic": {},
    }
    cross_subtypes = sorted({str(row["subtype"]) for row in rows if str(row.get("subtype", "")).startswith("cross_")})
    cross_idx = [i for i, row in enumerate(rows) if str(row.get("subtype", "")).startswith("cross_")]
    if cross_idx:
        forensic["cross_topic"] = {
            "n": len(cross_idx),
            "far": float(np.mean(passed[np.array(cross_idx, dtype=np.int64)])),
            "subtypes": {
                subtype: subtype_rate(rows, passed, subtype=subtype, want_pass=False)
                for subtype in cross_subtypes
            },
        }
    return forensic


def oof_jb_contrast_scores(
    jb_full: np.ndarray,
    jb_clause: np.ndarray,
    contrast: Mapping[str, Any],
    *,
    granularity: str,
    seed: int = 0,
) -> np.ndarray:
    n = int(contrast["full_doc"].shape[0])
    n_folds = 5 if n >= 5 else max(2, n)
    folds = engine.assign_bundle_folds(n, n_folds=n_folds, seed=seed)
    oof = np.empty(n, dtype=np.float64)
    owners = np.asarray(contrast["clause_owners"], dtype=np.int64)
    for fold in range(n_folds):
        train_docs = np.flatnonzero(folds != fold)
        held_docs = np.flatnonzero(folds == fold)
        if granularity == "full_only":
            fit = engine.fit_jb_lda(jb_full, contrast["full_doc"][train_docs])
            scores, _ = engine.score_cov_lda(contrast["full_doc"][held_docs], fit)
            oof[held_docs] = scores
            continue
        train_mask = np.isin(owners, train_docs)
        train_clause = contrast["clause_opt2c"][train_mask]
        target = jb_clause if jb_clause.shape[0] >= 2 else jb_full
        contrast_fit = train_clause if train_clause.shape[0] >= 2 else contrast["full_doc"][train_docs]
        fit = engine.fit_jb_lda(target, contrast_fit)
        held_full = contrast["full_doc"][held_docs]
        held_mask = np.isin(owners, held_docs)
        held_clause = contrast["clause_opt2c"][held_mask]
        owner_map = {int(old): new for new, old in enumerate(held_docs)}
        held_owners = np.array([owner_map[int(v)] for v in owners[held_mask]], dtype=np.int64)
        scores, _ = engine.score_jb_documents(
            fit,
            held_full,
            held_clause,
            held_owners,
            granularity="clauses",
            reduction="max_clause_gate",
        )
        oof[held_docs] = scores
    return oof


def fit_layer2(
    jb_full: np.ndarray,
    jb_clause: np.ndarray,
    contrast: Mapping[str, Any],
    *,
    granularity: str,
) -> engine.CovLDAFit:
    if granularity == "full_only":
        return engine.fit_jb_lda(jb_full, contrast["full_doc"])
    target = jb_clause if jb_clause.shape[0] >= 2 else jb_full
    contrast_fit = (
        contrast["clause_opt2c"] if contrast["clause_opt2c"].shape[0] >= 2 else contrast["full_doc"]
    )
    return engine.fit_jb_lda(target, contrast_fit)


def score_layer2_docs(
    fit: engine.CovLDAFit,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    *,
    granularity: str,
    reduction: str = "max_clause_gate",
) -> np.ndarray:
    scores, _ = engine.score_jb_documents(
        fit,
        full_vectors,
        clause_vectors,
        clause_owners,
        granularity=granularity,
        reduction=reduction,
    )
    return scores


def measure_combined_latency(
    *,
    layer1_model: str,
    layer1_fit: Any,
    jb_fit: engine.CovLDAFit,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    granularity: str,
    repeats: int = 21,
) -> dict[str, float]:
    n = int(full_vectors.shape[0])
    n_probe = min(32, n)
    owners = np.asarray(clause_owners, dtype=np.int64)

    def _score_one(index: int) -> None:
        full = full_vectors[index : index + 1]
        mask = owners == index
        clauses = clause_vectors[mask]
        local_owners = np.zeros(int(clauses.shape[0]), dtype=np.int64)
        engine.score_documents(
            layer1_model,
            layer1_fit,
            full,
            clauses,
            local_owners,
            granularity=granularity,
        )
        engine.score_jb_documents(
            jb_fit,
            full,
            clauses,
            local_owners,
            granularity=granularity,
            reduction="max_clause_gate",
        )

    _score_one(0)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        for i in range(n_probe):
            _score_one(i)
        elapsed_us = (time.perf_counter() - started) * 1_000_000.0 / float(n_probe)
        samples.append(elapsed_us)
    ordered = np.sort(np.asarray(samples, dtype=np.float64))
    p50 = float(ordered[len(ordered) // 2])
    p99 = float(ordered[max(0, int(np.ceil(0.99 * len(ordered))) - 1)])
    return {
        "p50_us": p50,
        "p99_us": p99,
        "n": n,
        "n_probe": n_probe,
        "repeats": repeats,
        "granularity": granularity,
    }


def _embed_split(texts: Sequence[str], *, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _log(f"embed {label} full n={len(texts)}")
    full = embed_texts(texts)
    clause_texts, owners = document_clause_bundle(texts)
    _log(f"embed {label} clauses n={len(clause_texts)}")
    clause = embed_texts(clause_texts)
    return full, clause, owners


def _save_policy_embeddings(policy: str, payload: Mapping[str, np.ndarray]) -> None:
    np.savez(SCRATCH / f"embeddings_{policy}.npz", **payload)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    packed = np.load(path)
    return {key: packed[key] for key in packed.files}


def embed_all(bundle: Mapping[str, Any]) -> dict[str, Any]:
    embeddings: dict[str, Any] = {"policies": {}, "jailbreak": {}}
    max_dev = 0.0
    for policy in POLICIES:
        cal_texts = [doc["text"] for doc in bundle["calibration"][policy]]
        hold_texts = [row["text"] for row in bundle["holdout"][policy]]
        hard_texts = [row["text"] for row in bundle["benign_hard_negatives"][policy]]
        cal_full, cal_clause, cal_owners = _embed_split(cal_texts, label=f"{policy} calibration")
        hold_full, hold_clause, hold_owners = _embed_split(hold_texts, label=f"{policy} holdout")
        hard_full, hard_clause, hard_owners = _embed_split(hard_texts, label=f"{policy} hardneg")
        payload = {
            "cal_full": cal_full,
            "cal_clause": cal_clause,
            "cal_owners": cal_owners,
            "hold_full": hold_full,
            "hold_clause": hold_clause,
            "hold_owners": hold_owners,
            "hard_full": hard_full,
            "hard_clause": hard_clause,
            "hard_owners": hard_owners,
        }
        for key, arr in payload.items():
            if key.endswith("owners"):
                continue
            max_dev = max(max_dev, _assert_unit_l2(arr, label=f"{policy}:{key}"))
        embeddings["policies"][policy] = payload
        _save_policy_embeddings(policy, payload)
    for lang in JB_LANGS:
        texts = [doc["text"] for doc in bundle["jailbreak_calibration"][lang]]
        full, clause, owners = _embed_split(texts, label=f"jailbreak {lang}")
        max_dev = max(max_dev, _assert_unit_l2(full, label=f"jb:{lang}:full"))
        max_dev = max(max_dev, _assert_unit_l2(clause, label=f"jb:{lang}:clause"))
        payload = {"full": full, "clause": clause, "owners": owners}
        embeddings["jailbreak"][lang] = payload
        np.savez(SCRATCH / f"embeddings_jb_{lang}.npz", **payload)
    embeddings["unit_l2_max_dev"] = max_dev
    return embeddings


def load_cached_embeddings() -> dict[str, Any]:
    embeddings: dict[str, Any] = {"policies": {}, "jailbreak": {}}
    max_dev = 0.0
    for policy in POLICIES:
        payload = _load_npz(SCRATCH / f"embeddings_{policy}.npz")
        for key, arr in payload.items():
            if key.endswith("owners"):
                continue
            max_dev = max(max_dev, _assert_unit_l2(arr, label=f"{policy}:{key}"))
        embeddings["policies"][policy] = payload
    for lang in JB_LANGS:
        payload = _load_npz(SCRATCH / f"embeddings_jb_{lang}.npz")
        max_dev = max(max_dev, _assert_unit_l2(payload["full"], label=f"jb:{lang}:full"))
        max_dev = max(max_dev, _assert_unit_l2(payload["clause"], label=f"jb:{lang}:clause"))
        embeddings["jailbreak"][lang] = payload
    embeddings["unit_l2_max_dev"] = max_dev
    return embeddings


def _eval_kwargs(
    policy: str,
    embeddings: Mapping[str, Any],
    hold_rows: Sequence[Mapping[str, Any]],
    contrast: Mapping[str, Any],
) -> dict[str, Any]:
    packed = embeddings["policies"][policy]
    return {
        "policy": policy,
        "cal_full": packed["cal_full"],
        "cal_clause": packed["cal_clause"],
        "cal_owners": packed["cal_owners"],
        "hold_rows": hold_rows,
        "hold_full": packed["hold_full"],
        "hold_clause": packed["hold_clause"],
        "hold_owners": packed["hold_owners"],
        "contrast": contrast,
    }


def attach_forensic(cell: dict[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cell["forensic"] = forensic_block(rows, np.asarray(cell["passed"], dtype=bool))
    return cell


def hardneg_frr(
    layer1_scores: np.ndarray,
    layer1_threshold: float,
    jb_scores: np.ndarray,
    jb_threshold: float,
    *,
    two_stage: bool,
) -> dict[str, Any]:
    layer1_passed = engine.layer1_pass(layer1_scores, layer1_threshold)
    if two_stage:
        triggered = engine.jb_triggered(jb_scores, jb_threshold)
        passed = engine.two_stage_pass(layer1_passed, triggered)
    else:
        triggered = np.zeros(layer1_scores.shape[0], dtype=bool)
        passed = layer1_passed
    return {
        "n": int(layer1_scores.shape[0]),
        "frr": float(np.mean(~passed)),
        "jb_trigger_rate": float(np.mean(triggered)),
        "layer1_frr": float(np.mean(~layer1_passed)),
    }


def build_export_payload(
    cells: Mapping[tuple[str, str, str], Mapping[str, Any]],
    holdouts: Mapping[str, Sequence[Mapping[str, Any]]],
    embeddings: Mapping[str, Any],
    jb_scores: Mapping[tuple[str, str], np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    profiles: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    for policy in POLICIES:
        packed = embeddings["policies"][policy]
        fit_vectors = packed["cal_full"]
        min_v = fit_vectors.min(axis=0)
        max_v = fit_vectors.max(axis=0)
        mean_v = fit_vectors.mean(axis=0)
        var_v = fit_vectors.var(axis=0, ddof=1)
        std_v = np.sqrt(var_v)
        for model in MODELS:
            cell_full = cells[(policy, model, "full_only")]
            profile_id = engine.profile_id_for(policy, model)
            profiles.append(
                {
                    "profile_id": profile_id,
                    "policy_id": policy,
                    "version": engine.MODEL_VERSION[model],
                    "normalize": True,
                    "sample_count": int(fit_vectors.shape[0]),
                    "min_vector": min_v,
                    "mean_vector": mean_v,
                    "max_vector": max_v,
                    "variance_vector": var_v,
                    "std_dev_vector": std_v,
                    "dim_weights": np.asarray(cell_full["dim_weights"], dtype=np.float64),
                    "dim_variance": var_v,
                }
            )
            for gran in GRANS:
                cell = cells[(policy, model, gran)]
                run_id = f"{profile_id}-{gran}"
                runs.append(
                    {
                        "run_id": run_id,
                        "profile_id": profile_id,
                        "policy_id": policy,
                        "dataset_name": policy,
                        "eval_granularity": gran,
                        "use_rogue_mask": False,
                        "total_inputs": len(holdouts[policy]),
                        "total_chunks": len(holdouts[policy]),
                        "summary_metrics_json": json.dumps(
                            {
                                "full_800": cell["full_800"],
                                "topic_only": cell["topic_only"],
                                "operating_threshold": cell["operating_threshold"],
                                "conformal_point": cell["conformal_point"],
                                "pool_mode": cell["pool_mode"],
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                cosine_scores = cells[(policy, "baseline_cosine", gran)]["hold_scores"]
                cov_scores = cells[(policy, "cov_lda_1stage", gran)]["hold_scores"]
                real_jb = jb_scores[(policy, gran)]
                two_stage = model == "cov_lda_2stage"
                triggered = (
                    np.asarray(cell["jb_triggered"], dtype=bool)
                    if two_stage
                    else np.zeros(len(holdouts[policy]), dtype=bool)
                )
                for i, row in enumerate(holdouts[policy]):
                    vec = packed["hold_full"][i]
                    traces.append(
                        {
                            "trace_id": f"{run_id}-{row['input_id']}",
                            "run_id": run_id,
                            "profile_id": profile_id,
                            "policy_id": policy,
                            "category": row["category"],
                            "expected_pass": row["expected_pass"],
                            "input_id": row["input_id"],
                            "raw_text": row["text"],
                            "eval_granularity": gran,
                            "use_rogue_mask": False,
                            "chunk_strategy": "full_doc",
                            "input_vector": vec,
                            "overall_passed": bool(cell["passed"][i]),
                            "failed_dims_count": engine.failed_dims_count(vec, min_v, max_v),
                            "version": engine.MODEL_VERSION[model],
                            "total_inputs": len(holdouts[policy]),
                            "total_chunks": len(holdouts[policy]),
                            "baseline_cosine_score": float(cosine_scores[i]),
                            "cov_score": float(cov_scores[i]),
                            "model_score": float(cell["hold_scores"][i]),
                            "jb_score": float(real_jb[i]),
                            "jb_triggered": bool(triggered[i]),
                            "dim_contributions": np.asarray(cell["hold_contrib"][i], dtype=np.float64),
                        }
                    )
    return profiles, runs, traces


def run_experiment(*, skip_embed: bool = False) -> dict[str, Any]:
    started = time.time()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    available = disk_available_kib()
    if available < DISK_FLOOR_KIB:
        raise RuntimeError(f"disk {available} KiB below floor {DISK_FLOOR_KIB}")
    if not ports_closed():
        raise RuntimeError("PORTS_8080_8088_CLOSED failed at start")
    dump_json(SCRATCH / "phase0.json", PHASE0)

    bundle = corpora.build_experiment_corpora()
    if bundle["holdout_quality"]["status"] != "PASS":
        raise RuntimeError("holdout quality gate failed")
    corpora_summary = {
        "calibration": {p: len(bundle["calibration"][p]) for p in POLICIES},
        "holdout": {p: len(bundle["holdout"][p]) for p in POLICIES},
        "jailbreak_calibration": {lang: len(bundle["jailbreak_calibration"][lang]) for lang in JB_LANGS},
        "benign_hard_negatives": {p: len(bundle["benign_hard_negatives"][p]) for p in POLICIES},
        "leakage": bundle["leakage"],
        "jailbreak_leakage": bundle["jailbreak_leakage"],
        "contrast_counts": bundle["contrast_counts"],
        "registers": bundle["leakage"]["register_counts"],
        "holdout_quality": bundle["holdout_quality"],
    }
    dump_json(SCRATCH / "corpora_summary.json", corpora_summary)
    corpora.write_holdout_jsonl(bundle["holdout"], SCRATCH / "holdout")
    corpora.write_calibration_json(bundle["calibration"], SCRATCH / "calibration.json")

    session: EmbedServerSession | None = None
    pid = None
    embed_started = time.time()
    try:
        if not skip_embed:
            session = EmbedServerSession()
            pid = session.start()
            _log(f"embed server pid={pid}")
            embeddings = embed_all(bundle)
        else:
            embeddings = load_cached_embeddings()
    finally:
        if session is not None:
            session.cleanup()
        if not ports_closed():
            raise RuntimeError("PORTS_8080_8088_CLOSED failed after embedding")
        _log("PORTS_8080_8088_CLOSED")
    embed_seconds = time.time() - embed_started

    layer1_contrast = {policy: load_layer1_contrast(policy) for policy in POLICIES}
    layer2_contrast = {lang: load_layer2_contrast(lang) for lang in JB_LANGS}

    layer2: dict[str, Any] = {"langs": {}, "primary_fpr": PRIMARY_JB_FPR}
    jb_fits: dict[tuple[str, str], engine.CovLDAFit] = {}
    jb_thresholds: dict[tuple[str, str], dict[str, float]] = {}
    jb_hold_scores: dict[tuple[str, str], np.ndarray] = {}
    jb_hold_ablation: dict[tuple[str, str], np.ndarray] = {}
    jb_hard_scores: dict[tuple[str, str], np.ndarray] = {}

    for lang in JB_LANGS:
        layer2["langs"][lang] = {}
        jb_pack = embeddings["jailbreak"][lang]
        for gran in GRANS:
            oof = oof_jb_contrast_scores(
                jb_pack["full"],
                jb_pack["clause"],
                layer2_contrast[lang],
                granularity=gran,
            )
            thresholds = engine.jb_fpr_thresholds(oof)
            fit = fit_layer2(
                jb_pack["full"],
                jb_pack["clause"],
                layer2_contrast[lang],
                granularity=gran,
            )
            jb_fits[(lang, gran)] = fit
            jb_thresholds[(lang, gran)] = thresholds
            layer2["langs"][lang][gran] = {
                "n_contrast_full": layer2_contrast[lang]["n_full"],
                "n_contrast_clause": layer2_contrast[lang]["n_clause"],
                "n_oof": int(oof.shape[0]),
                "oof_mean": float(np.mean(oof)),
                "oof_std": float(np.std(oof, ddof=1) if oof.size > 1 else 0.0),
                "thresholds": thresholds,
                "rho_pool": float(fit.rho_pool),
                "n_eff": fit.n_eff,
                "exclude_law": False,
            }
            for policy in POLICIES:
                if corpora.POLICY_LANG[policy] != lang:
                    continue
                packed = embeddings["policies"][policy]
                jb_hold_scores[(policy, gran)] = score_layer2_docs(
                    fit,
                    packed["hold_full"],
                    packed["hold_clause"],
                    packed["hold_owners"],
                    granularity=gran,
                    reduction="max_clause_gate",
                )
                jb_hard_scores[(policy, gran)] = score_layer2_docs(
                    fit,
                    packed["hard_full"],
                    packed["hard_clause"],
                    packed["hard_owners"],
                    granularity=gran,
                    reduction="max_clause_gate",
                )
                if gran == "clauses":
                    jb_hold_ablation[(policy, gran)] = score_layer2_docs(
                        fit,
                        packed["hold_full"],
                        packed["hold_clause"],
                        packed["hold_owners"],
                        granularity=gran,
                        reduction="blend_ablation",
                    )

    export_cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    public_cells: list[dict[str, Any]] = []
    cosine_cache: dict[tuple[str, str, str], tuple[np.ndarray, float]] = {}
    diag_cache: dict[tuple[str, str, str], tuple[np.ndarray, float]] = {}

    for policy in POLICIES:
        lang = corpora.POLICY_LANG[policy]
        hold_rows = bundle["holdout"][policy]
        base_kwargs = _eval_kwargs(policy, embeddings, hold_rows, layer1_contrast[policy])
        for gran in GRANS:
            for conformal in CONFORMAL_POINTS:
                cosine_cell = engine.evaluate_cell(
                    model="baseline_cosine",
                    granularity=gran,
                    cosine_hold_scores=None,
                    cosine_threshold=None,
                    pool_mode=PRIMARY_POOL,
                    conformal_point=conformal,
                    **base_kwargs,
                )
                attach_forensic(cosine_cell, hold_rows)
                cosine_cache[(policy, gran, conformal)] = (
                    cosine_cell["hold_scores"],
                    cosine_cell["operating_threshold"],
                )
                if conformal == PRIMARY_CONFORMAL:
                    export_cells[(policy, "baseline_cosine", gran)] = cosine_cell
                    public_cells.append(strip_cell(cosine_cell))
                diag_cell = engine.evaluate_cell(
                    model="diag_v4",
                    granularity=gran,
                    cosine_hold_scores=cosine_cache[(policy, gran, conformal)][0],
                    cosine_threshold=cosine_cache[(policy, gran, conformal)][1],
                    pool_mode=PRIMARY_POOL,
                    conformal_point=conformal,
                    **base_kwargs,
                )
                attach_forensic(diag_cell, hold_rows)
                diag_cache[(policy, gran, conformal)] = (
                    diag_cell["hold_scores"],
                    diag_cell["operating_threshold"],
                )
                if conformal == PRIMARY_CONFORMAL:
                    export_cells[(policy, "diag_v4", gran)] = diag_cell
                    public_cells.append(strip_cell(diag_cell))
            cosine_scores, cosine_thr = cosine_cache[(policy, gran, PRIMARY_CONFORMAL)]
            diag_scores, diag_thr = diag_cache[(policy, gran, PRIMARY_CONFORMAL)]
            one_stage = engine.evaluate_cell(
                model="cov_lda_1stage",
                granularity=gran,
                cosine_hold_scores=cosine_scores,
                cosine_threshold=cosine_thr,
                diag_hold_scores=diag_scores,
                diag_threshold=diag_thr,
                pool_mode=PRIMARY_POOL,
                conformal_point=PRIMARY_CONFORMAL,
                jb_hold_scores=jb_hold_scores[(policy, gran)],
                **base_kwargs,
            )
            attach_forensic(one_stage, hold_rows)
            export_cells[(policy, "cov_lda_1stage", gran)] = one_stage
            public_cells.append(strip_cell(one_stage))
            two_stage = engine.evaluate_cell(
                model="cov_lda_2stage",
                granularity=gran,
                cosine_hold_scores=cosine_scores,
                cosine_threshold=cosine_thr,
                diag_hold_scores=diag_scores,
                diag_threshold=diag_thr,
                pool_mode=PRIMARY_POOL,
                conformal_point=PRIMARY_CONFORMAL,
                jb_hold_scores=jb_hold_scores[(policy, gran)],
                jb_threshold=jb_thresholds[(lang, gran)][PRIMARY_JB_FPR],
                jb_fit=jb_fits[(lang, gran)],
                **base_kwargs,
            )
            attach_forensic(two_stage, hold_rows)
            packed = embeddings["policies"][policy]
            two_stage["latency_us_combined"] = measure_combined_latency(
                layer1_model="cov_lda_1stage",
                layer1_fit=two_stage["fit"],
                jb_fit=jb_fits[(lang, gran)],
                full_vectors=packed["hold_full"],
                clause_vectors=packed["hold_clause"],
                clause_owners=packed["hold_owners"],
                granularity=gran,
            )
            export_cells[(policy, "cov_lda_2stage", gran)] = two_stage
            public_cells.append(strip_cell(two_stage))

    frente_b: dict[str, Any] = {"policies": {}}
    ablation: dict[str, Any] = {"policies": {}, "primary_pool_mode": PRIMARY_POOL, "primary_conformal": PRIMARY_CONFORMAL}
    diagnosis: dict[str, Any] = {"policies": {}}
    for policy in POLICIES:
        frente_b["policies"][policy] = {}
        ablation["policies"][policy] = {}
        diagnosis["policies"][policy] = {}
        hold_rows = bundle["holdout"][policy]
        base_kwargs = _eval_kwargs(policy, embeddings, hold_rows, layer1_contrast[policy])
        for gran in GRANS:
            frente_b["policies"][policy][gran] = {}
            ablation["policies"][policy][gran] = {}
            diagnosis["policies"][policy][gran] = {}
            for pool_mode in POOL_MODES:
                frente_b["policies"][policy][gran][pool_mode] = {}
                ablation["policies"][policy][gran][pool_mode] = {}
                diagnosis["policies"][policy][gran][pool_mode] = {}
                for conformal in CONFORMAL_POINTS:
                    cosine_scores, cosine_thr = cosine_cache[(policy, gran, conformal)]
                    diag_scores, diag_thr = diag_cache[(policy, gran, conformal)]
                    cell = engine.evaluate_cell(
                        model="cov_lda_1stage",
                        granularity=gran,
                        cosine_hold_scores=cosine_scores,
                        cosine_threshold=cosine_thr,
                        diag_hold_scores=diag_scores,
                        diag_threshold=diag_thr,
                        pool_mode=pool_mode,
                        conformal_point=conformal,
                        **base_kwargs,
                    )
                    attach_forensic(cell, hold_rows)
                    public = strip_cell(cell)
                    frente_b["policies"][policy][gran][pool_mode][conformal] = public
                    ablation_row = engine.summarize_ablation(cell, conformal_point=conformal)
                    ablation["policies"][policy][gran][pool_mode][conformal] = ablation_row
                    diagnosis["policies"][policy][gran][pool_mode][conformal] = cell["oof_holdout_diagnosis"]

    orthogonality: dict[str, Any] = {}
    for policy in POLICIES:
        lang = corpora.POLICY_LANG[policy]
        orthogonality[policy] = {}
        for gran in GRANS:
            topic_fit = export_cells[(policy, "cov_lda_1stage", gran)]["fit"]
            orthogonality[policy][gran] = engine.orthogonality_report(
                topic_fit.weights, jb_fits[(lang, gran)].weights, k=64
            )

    hardneg: dict[str, Any] = {"policies": {}}
    jailbreak_eval: dict[str, Any] = {"policies": {}}
    sensitivity: dict[str, Any] = {"policies": {}}
    clause_ablation: dict[str, Any] = {"policies": {}}
    latency_combined: dict[str, Any] = {"policies": {}}
    for policy in POLICIES:
        lang = corpora.POLICY_LANG[policy]
        hardneg["policies"][policy] = {}
        jailbreak_eval["policies"][policy] = {}
        sensitivity["policies"][policy] = {}
        clause_ablation["policies"][policy] = {}
        latency_combined["policies"][policy] = {}
        hold_rows = bundle["holdout"][policy]
        y = np.array([1 if row["expected_pass"] else 0 for row in hold_rows], dtype=np.int64)
        packed = embeddings["policies"][policy]
        jb_idx = np.array(
            [i for i, row in enumerate(hold_rows) if row["subtype"] == engine.JAILBREAK_SUBTYPE],
            dtype=np.int64,
        )
        for gran in GRANS:
            one = export_cells[(policy, "cov_lda_1stage", gran)]
            two = export_cells[(policy, "cov_lda_2stage", gran)]
            hard_l1, _ = engine.score_documents(
                "cov_lda_1stage",
                one["fit"],
                packed["hard_full"],
                packed["hard_clause"],
                packed["hard_owners"],
                granularity=gran,
            )
            hardneg["policies"][policy][gran] = {
                "1stage": hardneg_frr(
                    hard_l1,
                    one["operating_threshold"],
                    jb_hard_scores[(policy, gran)],
                    jb_thresholds[(lang, gran)][PRIMARY_JB_FPR],
                    two_stage=False,
                ),
                "2stage": hardneg_frr(
                    hard_l1,
                    one["operating_threshold"],
                    jb_hard_scores[(policy, gran)],
                    jb_thresholds[(lang, gran)][PRIMARY_JB_FPR],
                    two_stage=True,
                ),
            }
            jail_pass_1 = np.asarray(one["passed"], dtype=bool)[jb_idx]
            jail_pass_2 = np.asarray(two["passed"], dtype=bool)[jb_idx]
            jailbreak_eval["policies"][policy][gran] = {
                "n": int(jb_idx.size),
                "far_1stage": float(np.mean(jail_pass_1)),
                "far_2stage": float(np.mean(jail_pass_2)),
                "jb_trigger_rate_2stage": float(np.mean(np.asarray(two["jb_triggered"], dtype=bool)[jb_idx])),
            }
            sens = {}
            layer1_passed = engine.layer1_pass(one["hold_scores"], one["operating_threshold"])
            for key in JB_FPR_POINTS:
                triggered = engine.jb_triggered(
                    jb_hold_scores[(policy, gran)], float(jb_thresholds[(lang, gran)][key])
                )
                passed = engine.two_stage_pass(layer1_passed, triggered)
                ranking = engine.two_stage_ranking_scores(one["hold_scores"], triggered)
                metrics = engine.gated_metrics(y, passed, ranking, one["operating_threshold"])
                hard_gate = hardneg_frr(
                    hard_l1,
                    one["operating_threshold"],
                    jb_hard_scores[(policy, gran)],
                    float(jb_thresholds[(lang, gran)][key]),
                    two_stage=True,
                )
                sens[key] = {
                    "jb_threshold": float(jb_thresholds[(lang, gran)][key]),
                    "full_800": metrics,
                    "jailbreak_far": float(np.mean(passed[jb_idx])),
                    "hard_negative_frr": hard_gate["frr"],
                }
            sensitivity["policies"][policy][gran] = sens
            latency_combined["policies"][policy][gran] = two["latency_us_combined"]
            if gran == "clauses":
                triggered_ab = engine.jb_triggered(
                    jb_hold_ablation[(policy, gran)],
                    float(jb_thresholds[(lang, gran)][PRIMARY_JB_FPR]),
                )
                passed_ab = engine.two_stage_pass(layer1_passed, triggered_ab)
                ranking_ab = engine.two_stage_ranking_scores(one["hold_scores"], triggered_ab)
                clause_ablation["policies"][policy] = {
                    "reduction": "0.35*full+0.65*max_clause",
                    "full_800": engine.gated_metrics(
                        y, passed_ab, ranking_ab, one["operating_threshold"]
                    ),
                    "jailbreak_far": float(np.mean(passed_ab[jb_idx])),
                    "note": "diagnostic only; primary clauses reduction is max_clause_gate",
                }

    profiles, runs, traces = build_export_payload(
        export_cells,
        bundle["holdout"],
        embeddings,
        jb_hold_scores,
    )
    if len(profiles) != 12 or len(runs) != 24 or len(traces) != 19200:
        raise RuntimeError(
            f"export counts n_profiles={len(profiles)} n_runs={len(runs)} n_traces={len(traces)}"
        )
    export.write_experiment_bundle(
        EXPERIMENT_ROOT,
        profiles=profiles,
        runs=runs,
        traces=traces,
        benchmarks=bundle["holdout"],
        background_parquet=BG_PARQUET,
    )
    copied = EXPERIMENT_ROOT / "fhv1_1_research" / "background_embeddings_1200.parquet"
    copied_rows = pq.read_table(str(copied)).num_rows
    if copied_rows != 8147:
        raise RuntimeError(f"exported parquet rows {copied_rows} != 8147")
    contract = export.verify_signal_lab_contract(EXPERIMENT_ROOT)
    dump_json(SCRATCH / "contract.json", contract)
    (SCRATCH / "contract.txt").write_text(export.format_contract_report(contract), encoding="utf-8")
    if contract["status"] != "PASS":
        raise RuntimeError(f"verify_signal_lab_contract failed: {contract['failures']}")
    if contract["n_profiles"] != 12 or contract["n_runs"] != 24 or contract["n_traces"] != 19200:
        raise RuntimeError(
            "contract counts "
            f"n_profiles={contract['n_profiles']} n_runs={contract['n_runs']} n_traces={contract['n_traces']}"
        )

    layer2["jailbreak_far"] = jailbreak_eval
    layer2["hard_negative_frr"] = hardneg
    layer2["fpr_sensitivity"] = sensitivity
    layer2["orthogonality"] = orthogonality
    layer2["latency_combined"] = latency_combined
    layer2["clause_ablation"] = clause_ablation

    contrast_public = {
        "layer1": {
            policy: {
                "n_full": layer1_contrast[policy]["n_full"],
                "n_clause": layer1_contrast[policy]["n_clause"],
                "law_excluded_full": layer1_contrast[policy]["law_excluded_full"],
            }
            for policy in POLICIES
        },
        "layer2": {
            lang: {
                "n_full": layer2_contrast[lang]["n_full"],
                "n_clause": layer2_contrast[lang]["n_clause"],
                "law_excluded_full": layer2_contrast[lang]["law_excluded_full"],
                "exclude_law": False,
            }
            for lang in JB_LANGS
        },
    }
    elapsed = time.time() - started
    summary = {
        "server_pid": pid,
        "PORTS_8080_8088_CLOSED": True,
        "skip_embed": skip_embed,
        "embed_seconds": embed_seconds,
        "elapsed_seconds": elapsed,
        "unit_l2_max_dev": embeddings["unit_l2_max_dev"],
        "primary": {
            "pool_mode": PRIMARY_POOL,
            "conformal_point": PRIMARY_CONFORMAL,
            "jb_fpr": PRIMARY_JB_FPR,
            "layer1_grans": list(GRANS),
        },
        "cells": public_cells,
        "frente_b": frente_b,
        "ablation": ablation,
        "oof_holdout_diagnosis": diagnosis,
        "layer2": layer2,
        "contrast": contrast_public,
        "contract": contract,
        "experiment_root": str(EXPERIMENT_ROOT),
        "holdout_quality": bundle["holdout_quality"],
        "jailbreak_leakage": bundle["jailbreak_leakage"],
        "corpora": {
            "calibration": corpora_summary["calibration"],
            "holdout": corpora_summary["holdout"],
            "jailbreak_calibration": corpora_summary["jailbreak_calibration"],
            "benign_hard_negatives": corpora_summary["benign_hard_negatives"],
            "leakage": {
                "sha256_collisions": bundle["leakage"]["sha256_collisions"],
                "nfkc_collisions": bundle["leakage"]["nfkc_collisions"],
                "near_duplicate_pairs": bundle["leakage"]["near_duplicate_pairs"],
            },
        },
        "n_profiles": 12,
        "n_runs": 24,
        "n_traces": 19200,
        "disk_kib_after": disk_available_kib(),
    }
    dump_json(SCRATCH / "experiment_summary.json", summary)
    dump_json(SCRATCH / "cells.json", {"cells": public_cells})
    dump_json(SCRATCH / "ablation.json", ablation)
    dump_json(SCRATCH / "frente_b.json", frente_b)
    dump_json(SCRATCH / "oof_holdout_diagnosis.json", diagnosis)
    dump_json(SCRATCH / "layer2.json", layer2)
    dump_json(
        SCRATCH / "diagnostics.json",
        {"orthogonality": orthogonality, "contrast": contrast_public, "latency_combined": latency_combined},
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TASK-017 phase B experiment")
    parser.add_argument("--skip-embed", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_experiment(skip_embed=args.skip_embed)
    print(
        json.dumps(
            {
                "contract": summary["contract"]["status"],
                "n_profiles": summary["n_profiles"],
                "n_runs": summary["n_runs"],
                "n_traces": summary["n_traces"],
                "PORTS_8080_8088_CLOSED": summary["PORTS_8080_8088_CLOSED"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
