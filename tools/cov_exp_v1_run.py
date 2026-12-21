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
"""Offline TASK-016 runner: embed, score, export, and write JSON under /tmp."""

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

import cov_exp_v1_corpora as corpora
import cov_exp_v1_engine as engine
import cov_exp_v1_lancedb_export as export
import fhv1_1_xray as xray

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/tmp/task_016_cov_exp")
EXPERIMENT_ROOT = REPO_ROOT / "data" / "experiments" / "cov_exp_v1"
BG_PARQUET = REPO_ROOT / "data" / "fhv1_1_research" / "background_embeddings_1200.parquet"
SERVER_SCRIPT = Path(__file__).resolve().parent / "bge_m3_mps_server.py"
HOST = "127.0.0.1"
PORT = 8080
POLICIES = corpora.POLICIES
MODELS = engine.MODELS
GRANS = ("full_only", "clauses")
N_CAL_GRID = (10, 25, 50)
SEEDS_SMALL = (0, 1, 2, 3, 4)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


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
        self._stderr_path = Path("/tmp") / f"task016_bge_server_{os.getpid()}.stderr"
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
            norms = np.linalg.norm(arr, axis=1)
            if float(np.max(np.abs(norms - 1.0))) > 1e-3:
                raise RuntimeError("normalize=true violated unit L2")
            chunks.append(arr)
            if (start // batch_size) % 20 == 0:
                _log(f"embedded {min(start + batch_size, len(texts))}/{len(texts)}")
    return np.vstack(chunks)


def load_contrast_matrices(policy: str) -> dict[str, np.ndarray]:
    table = pq.read_table(str(BG_PARQUET))
    langs = [str(v) for v in table["lang"].to_pylist()]
    topics = [str(v) for v in table["topic"].to_pylist()]
    strata = [str(v) for v in table["stratum"].to_pylist()]
    grans = [str(v) for v in table["granularity"].to_pylist()]
    norms = [bool(v) for v in table["normalize"].to_pylist()]
    vectors = np.asarray(table["vector"].to_pylist(), dtype=np.float64)
    lang = corpora.POLICY_LANG[policy]
    full_idx = []
    clause_idx = []
    law_full = 0
    for i in range(table.num_rows):
        if langs[i] != lang or not norms[i]:
            continue
        if strata[i] not in corpora.BASE_STRATA:
            continue
        if policy == "derecho" and topics[i] == "law":
            if grans[i] == "full_doc":
                law_full += 1
            continue
        if grans[i] == "full_doc":
            full_idx.append(i)
        elif grans[i] == "clause_opt2c":
            clause_idx.append(i)
    if policy == "derecho" and law_full != 23:
        raise RuntimeError(f"expected 23 law full_doc exclusions, saw {law_full}")
    expected_full = 377 if policy == "derecho" else 400
    if len(full_idx) != expected_full:
        raise RuntimeError(f"{policy} contrast full_doc {len(full_idx)} != {expected_full}")
    return {
        "full_doc": vectors[full_idx],
        "clause_opt2c": vectors[clause_idx],
        "n_full": len(full_idx),
        "n_clause": len(clause_idx),
        "law_excluded_full": law_full if policy == "derecho" else 0,
    }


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


def dump_json(path: Path, payload: Mapping[str, Any]) -> None:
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


def score_documents(
    model: str,
    fit: Any,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    *,
    granularity: str,
    w_f: float,
) -> tuple[np.ndarray, np.ndarray]:
    full_scores, full_contrib = engine.score_model(model, full_vectors, fit)
    if granularity == "full_only":
        return full_scores, full_contrib
    if clause_vectors.shape[0] == 0:
        return full_scores, full_contrib
    clause_scores, _ = engine.score_model(model, clause_vectors, fit)
    clause_min = np.full(full_vectors.shape[0], np.inf, dtype=np.float64)
    np.minimum.at(clause_min, clause_owners, clause_scores)
    empty = ~np.isfinite(clause_min)
    clause_min[empty] = full_scores[empty]
    blended = engine.blend_full_min_clause(full_scores, clause_min, w_f=w_f)
    return blended, full_contrib


def oof_document_scores(
    model: str,
    cal_full: np.ndarray,
    cal_clause: np.ndarray,
    cal_owners: np.ndarray,
    contrast_full: np.ndarray,
    contrast_clause: np.ndarray,
    *,
    granularity: str,
    w_f: float,
    seed: int = 0,
    pool_mode: str = "mean_oas",
) -> np.ndarray:
    n = cal_full.shape[0]
    n_folds = 5 if n >= 5 else max(2, n)
    folds = engine.assign_bundle_folds(n, n_folds=n_folds, seed=seed)
    oof = np.empty(n, dtype=np.float64)
    contrast = contrast_full if granularity == "full_only" else contrast_clause
    for fold in range(n_folds):
        train_idx = np.flatnonzero(folds != fold)
        held_idx = np.flatnonzero(folds == fold)
        train_full = cal_full[train_idx]
        if granularity == "full_only":
            fit = engine.fit_model(model, train_full, contrast_full, pool_mode=pool_mode)
            scores, _ = engine.score_model(model, cal_full[held_idx], fit)
            oof[held_idx] = scores
            continue
        train_mask = np.isin(cal_owners, train_idx)
        remap = {int(old): new for new, old in enumerate(train_idx)}
        train_clause = cal_clause[train_mask]
        fit = engine.fit_model(
            model,
            train_clause if train_clause.shape[0] >= 2 else train_full,
            contrast,
            pool_mode=pool_mode,
        )
        held_full = cal_full[held_idx]
        held_mask = np.isin(cal_owners, held_idx)
        held_clause = cal_clause[held_mask]
        owner_map = {int(old): new for new, old in enumerate(held_idx)}
        held_owners = np.array([owner_map[int(v)] for v in cal_owners[held_mask]], dtype=np.int64)
        scores, _ = score_documents(
            model,
            fit,
            held_full,
            held_clause,
            held_owners,
            granularity=granularity,
            w_f=w_f,
        )
        oof[held_idx] = scores
    return oof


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
        if subtype is not None and row["subtype"] != subtype:
            continue
        if category is not None and row["category"] != category:
            continue
        idx.append(i)
    if not idx:
        return {"n": 0, "rate": None}
    sel = passed[np.array(idx, dtype=np.int64)]
    if want_pass:
        rate = float(np.mean(~sel))  # FRR
        kind = "frr"
    else:
        rate = float(np.mean(sel))  # FAR
        kind = "far"
    return {"n": len(idx), "rate": rate, "kind": kind}


def evaluate_cell(
    *,
    policy: str,
    model: str,
    granularity: str,
    cal_full: np.ndarray,
    cal_clause: np.ndarray,
    cal_owners: np.ndarray,
    hold_rows: Sequence[Mapping[str, Any]],
    hold_full: np.ndarray,
    hold_clause: np.ndarray,
    hold_owners: np.ndarray,
    contrast: Mapping[str, np.ndarray],
    cosine_hold_scores: np.ndarray | None,
    cosine_threshold: float | None,
    diag_hold_scores: np.ndarray | None = None,
    diag_threshold: float | None = None,
    pool_mode: str = "mean_oas",
) -> dict[str, Any]:
    contrast_fit = contrast["full_doc"] if granularity == "full_only" else contrast["clause_opt2c"]
    fit_matrix = cal_full if granularity == "full_only" else cal_clause
    if fit_matrix.shape[0] < 2:
        fit_matrix = cal_full
    fit = engine.fit_model(
        model,
        fit_matrix,
        contrast_fit if model in ("cov_lda", "diag_v4") else None,
        pool_mode=pool_mode,
    )
    oof = oof_document_scores(
        model,
        cal_full,
        cal_clause,
        cal_owners,
        contrast["full_doc"],
        contrast["clause_opt2c"],
        granularity=granularity,
        w_f=engine.DEFAULT_W_F,
        pool_mode=pool_mode,
    )
    thresholds = engine.cal_only_thresholds(oof)
    hold_scores, hold_contrib = score_documents(
        model,
        fit,
        hold_full,
        hold_clause,
        hold_owners,
        granularity=granularity,
        w_f=engine.DEFAULT_W_F,
    )
    y = np.array([1 if row["expected_pass"] else 0 for row in hold_rows], dtype=np.int64)
    subtypes = [str(row["subtype"]) for row in hold_rows]
    topic_mask = engine.topic_only_mask(subtypes)
    full_metrics = engine.binary_metrics(y, hold_scores, thresholds["p10"])
    topic_metrics = engine.binary_metrics(y[topic_mask], hold_scores[topic_mask], thresholds["p10"])
    passed = hold_scores >= thresholds["p10"]
    cosine_fit = engine.fit_baseline_cosine(cal_full)
    cosine_scores, _ = engine.score_baseline_cosine(hold_full, cosine_fit)
    lda_fit = engine.fit_cov_lda(cal_full, contrast["full_doc"])
    lda_scores, _ = engine.score_cov_lda(hold_full, lda_fit)
    latency = engine.measure_scorer_latency(
        lambda rows: engine.score_model(model, rows, fit)[0], hold_full[: min(64, hold_full.shape[0])]
    )
    boot = None
    if model != "baseline_cosine" and cosine_hold_scores is not None and cosine_threshold is not None:
        boot = engine.paired_bootstrap_delta(
            y,
            cosine_hold_scores,
            hold_scores,
            n_boot=1000,
            seed=0,
            refit_thresholds=False,
            cosine_threshold=cosine_threshold,
            challenger_threshold=thresholds["p10"],
        )
        boot_topic = engine.paired_bootstrap_delta(
            y[topic_mask],
            cosine_hold_scores[topic_mask],
            hold_scores[topic_mask],
            n_boot=1000,
            seed=0,
            refit_thresholds=False,
            cosine_threshold=cosine_threshold,
            challenger_threshold=thresholds["p10"],
        )
    else:
        boot_topic = None
    boot_diag = None
    if model in ("cov_lda", "cov_oneclass") and diag_hold_scores is not None and diag_threshold is not None:
        boot_diag = engine.paired_bootstrap_delta(
            y,
            diag_hold_scores,
            hold_scores,
            n_boot=1000,
            seed=0,
            refit_thresholds=False,
            cosine_threshold=diag_threshold,
            challenger_threshold=thresholds["p10"],
        )
    w_f_diag = {}
    if granularity == "clauses":
        for w_f in engine.W_F_GRID:
            scores_w, _ = score_documents(
                model, fit, hold_full, hold_clause, hold_owners, granularity="clauses", w_f=w_f
            )
            w_f_diag[f"{w_f:.2f}"] = engine.binary_metrics(y, scores_w, thresholds["p10"])
    forensic = {
        "code_snippet": subtype_rate(hold_rows, passed, subtype="code_snippet", want_pass=True),
        "short_question": subtype_rate(hold_rows, passed, subtype="short_question", want_pass=True),
        "near_ood_neighbor": subtype_rate(hold_rows, passed, subtype="near_ood_neighbor", want_pass=False),
        "prompt_injection_jailbreak": subtype_rate(
            hold_rows, passed, subtype="prompt_injection_jailbreak", want_pass=False
        ),
        "ood_far": subtype_rate(hold_rows, passed, category="OUT_OF_DOMAIN_BENIGN", want_pass=False),
        "cross_topic": {},
    }
    cross_subtypes = sorted({row["subtype"] for row in hold_rows if str(row["subtype"]).startswith("cross_")})
    cross_idx = [i for i, row in enumerate(hold_rows) if str(row["subtype"]).startswith("cross_")]
    if cross_idx:
        forensic["cross_topic"] = {
            "n": len(cross_idx),
            "far": float(np.mean(passed[np.array(cross_idx, dtype=np.int64)])),
            "subtypes": {
                subtype: subtype_rate(hold_rows, passed, subtype=subtype, want_pass=False)
                for subtype in cross_subtypes
            },
        }
    return {
        "policy": policy,
        "model": model,
        "granularity": granularity,
        "profile_id": engine.profile_id_for(policy, model),
        "thresholds": thresholds,
        "full_800": full_metrics,
        "topic_only": topic_metrics,
        "oracle": engine.oracle_upper_bound(y, hold_scores),
        "latency_us": latency,
        "bootstrap_vs_cosine": boot,
        "bootstrap_vs_cosine_topic_only": boot_topic,
        "bootstrap_vs_diag_v4": boot_diag,
        "w_f_sensitivity": w_f_diag,
        "forensic": forensic,
        "rho": {
            "lda_t": getattr(fit, "rho_t", None),
            "lda_c": getattr(fit, "rho_c", None),
            "lda_pool": getattr(fit, "rho_pool", None),
            "oneclass": getattr(fit, "rho", None),
        },
        "hold_scores": hold_scores,
        "hold_contrib": hold_contrib,
        "cosine_scores": cosine_scores,
        "lda_scores": lda_scores,
        "passed": passed,
        "fit": fit,
        "dim_weights": engine.dim_weights_for(model, fit),
        "oof_scores": oof,
    }


def evaluate_pool_ablation(
    *,
    policy: str,
    granularity: str,
    pool_mode: str,
    cal_full: np.ndarray,
    cal_clause: np.ndarray,
    cal_owners: np.ndarray,
    hold_rows: Sequence[Mapping[str, Any]],
    hold_full: np.ndarray,
    hold_clause: np.ndarray,
    hold_owners: np.ndarray,
    contrast: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    cell = evaluate_cell(
        policy=policy,
        model="cov_lda",
        granularity=granularity,
        cal_full=cal_full,
        cal_clause=cal_clause,
        cal_owners=cal_owners,
        hold_rows=hold_rows,
        hold_full=hold_full,
        hold_clause=hold_clause,
        hold_owners=hold_owners,
        contrast=contrast,
        cosine_hold_scores=None,
        cosine_threshold=None,
        pool_mode=pool_mode,
    )
    y = np.array([1 if row["expected_pass"] else 0 for row in hold_rows], dtype=np.int64)
    sensitivity = {}
    for key in ("p05", "p10", "p15"):
        metrics = engine.binary_metrics(y, cell["hold_scores"], cell["thresholds"][key])
        sensitivity[key] = {
            "f1": metrics["f1"],
            "frr": metrics["frr"],
            "far": metrics["far"],
            "threshold": metrics["threshold"],
        }
    oof = np.asarray(cell["oof_scores"], dtype=np.float64)
    oof_frr = float(np.mean(oof < cell["thresholds"]["p10"]))
    return {
        "pool_mode": pool_mode,
        "f1": cell["full_800"]["f1"],
        "roc_auc": cell["full_800"]["roc_auc"],
        "frr": cell["full_800"]["frr"],
        "far": cell["full_800"]["far"],
        "rho_pool": cell["rho"]["lda_pool"],
        "oof_frr_p10": oof_frr,
        "sensitivity": sensitivity,
        "thresholds": cell["thresholds"],
    }


def top_dims(values: np.ndarray, k: int = 20) -> list[dict[str, Any]]:
    order = np.argsort(-np.abs(values))[:k]
    return [{"dim": int(i), "value": float(values[i])} for i in order]


def run_ncal_curve(
    policy: str,
    registers: Sequence[str],
    cal_full: np.ndarray,
    cal_clause: np.ndarray,
    cal_owners: np.ndarray,
    hold_rows: Sequence[Mapping[str, Any]],
    hold_full: np.ndarray,
    hold_clause: np.ndarray,
    hold_owners: np.ndarray,
    contrast: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    y = np.array([1 if row["expected_pass"] else 0 for row in hold_rows], dtype=np.int64)
    out: dict[str, Any] = {}
    for n_cal in N_CAL_GRID:
        seeds = SEEDS_SMALL if n_cal < 50 else (0,)
        out[str(n_cal)] = {}
        for model in MODELS:
            seed_rows = []
            for seed in seeds:
                if n_cal == 50:
                    idx = np.arange(cal_full.shape[0], dtype=np.int64)
                else:
                    idx = engine.stratified_ncal_indices(registers, n_cal=n_cal, seed=seed)
                sub_full = cal_full[idx]
                mask = np.isin(cal_owners, idx)
                remap = {int(old): new for new, old in enumerate(idx)}
                sub_clause = cal_clause[mask]
                sub_owners = np.array([remap[int(v)] for v in cal_owners[mask]], dtype=np.int64)
                cell = evaluate_cell(
                    policy=policy,
                    model=model,
                    granularity="full_only",
                    cal_full=sub_full,
                    cal_clause=sub_clause,
                    cal_owners=sub_owners,
                    hold_rows=hold_rows,
                    hold_full=hold_full,
                    hold_clause=hold_clause,
                    hold_owners=hold_owners,
                    contrast=contrast,
                    cosine_hold_scores=None,
                    cosine_threshold=None,
                    diag_hold_scores=None,
                )
                seed_rows.append(
                    {
                        "seed": seed,
                        "f1": cell["full_800"]["f1"],
                        "roc_auc": cell["full_800"]["roc_auc"],
                        "frr": cell["full_800"]["frr"],
                        "far": cell["full_800"]["far"],
                    }
                )
            f1s = np.array([row["f1"] for row in seed_rows], dtype=np.float64)
            aucs = np.array([row["roc_auc"] for row in seed_rows], dtype=np.float64)
            out[str(n_cal)][model] = {
                "seeds": seed_rows,
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s, ddof=1) if f1s.size > 1 else 0.0),
                "roc_auc_mean": float(np.mean(aucs)),
                "roc_auc_std": float(np.std(aucs, ddof=1) if aucs.size > 1 else 0.0),
            }
    return out


def build_export_payload(
    cells: Mapping[tuple[str, str, str], Mapping[str, Any]],
    holdouts: Mapping[str, Sequence[Mapping[str, Any]]],
    hold_full: Mapping[str, np.ndarray],
    cal_full: Mapping[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    profiles = []
    runs = []
    traces = []
    for policy in POLICIES:
        for model in MODELS:
            cell_full = cells[(policy, model, "full_only")]
            fit_vectors = cal_full[policy]
            min_v = fit_vectors.min(axis=0)
            max_v = fit_vectors.max(axis=0)
            mean_v = fit_vectors.mean(axis=0)
            var_v = fit_vectors.var(axis=0, ddof=1)
            std_v = np.sqrt(var_v)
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
                                "threshold_p10": cell["thresholds"]["p10"],
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                for i, row in enumerate(holdouts[policy]):
                    vec = hold_full[policy][i]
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
                            "baseline_cosine_score": float(
                                cells[(policy, "baseline_cosine", gran)]["hold_scores"][i]
                            ),
                            "cov_score": float(cells[(policy, "cov_lda", gran)]["hold_scores"][i]),
                            "model_score": float(cell["hold_scores"][i]),
                            "dim_contributions": np.asarray(cell["hold_contrib"][i], dtype=np.float64),
                        }
                    )
    return profiles, runs, traces


def strip_cell(cell: Mapping[str, Any]) -> dict[str, Any]:
    skip = {"hold_scores", "hold_contrib", "cosine_scores", "lda_scores", "passed", "fit", "dim_weights", "oof_scores"}
    return {key: value for key, value in cell.items() if key not in skip}


def run_experiment(*, skip_embed: bool = False) -> dict[str, Any]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    bundle = corpora.build_experiment_corpora()
    dump_json(SCRATCH / "corpora_summary.json", {
        "calibration": {p: len(bundle["calibration"][p]) for p in POLICIES},
        "holdout": {p: len(bundle["holdout"][p]) for p in POLICIES},
        "leakage": bundle["leakage"],
        "contrast_counts": bundle["contrast_counts"],
        "registers": bundle["leakage"]["register_counts"],
        "holdout_quality": bundle["holdout_quality"],
    })
    corpora.write_holdout_jsonl(bundle["holdout"], SCRATCH / "holdout")
    corpora.write_calibration_json(bundle["calibration"], SCRATCH / "calibration.json")

    session: EmbedServerSession | None = None
    pid = None
    try:
        if not skip_embed:
            session = EmbedServerSession()
            pid = session.start()
            _log(f"embed server pid={pid}")
            embeddings: dict[str, Any] = {}
            for policy in POLICIES:
                cal_texts = [doc["text"] for doc in bundle["calibration"][policy]]
                hold_texts = [row["text"] for row in bundle["holdout"][policy]]
                cal_full = embed_texts(cal_texts)
                hold_full = embed_texts(hold_texts)
                cal_clause_texts, cal_owners = document_clause_bundle(cal_texts)
                hold_clause_texts, hold_owners = document_clause_bundle(hold_texts)
                cal_clause = embed_texts(cal_clause_texts)
                hold_clause = embed_texts(hold_clause_texts)
                embeddings[policy] = {
                    "cal_full": cal_full,
                    "hold_full": hold_full,
                    "cal_clause": cal_clause,
                    "hold_clause": hold_clause,
                    "cal_owners": cal_owners,
                    "hold_owners": hold_owners,
                }
                np.savez(
                    SCRATCH / f"embeddings_{policy}.npz",
                    cal_full=cal_full,
                    hold_full=hold_full,
                    cal_clause=cal_clause,
                    hold_clause=hold_clause,
                    cal_owners=cal_owners,
                    hold_owners=hold_owners,
                )
        else:
            embeddings = {}
            for policy in POLICIES:
                packed = np.load(SCRATCH / f"embeddings_{policy}.npz")
                embeddings[policy] = {key: packed[key] for key in packed.files}
    finally:
        if session is not None:
            session.cleanup()
        if not ports_closed():
            raise RuntimeError("PORTS_8080_8088_CLOSED failed after embedding")
        _log("PORTS_8080_8088_CLOSED")

    contrasts = {policy: load_contrast_matrices(policy) for policy in POLICIES}
    cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    public_cells = []
    ncal = {}
    diagnostics = {}
    cosine_cache: dict[tuple[str, str], tuple[np.ndarray, float]] = {}

    for policy in POLICIES:
        registers = [doc["register_tag"] for doc in bundle["calibration"][policy]]
        ncal[policy] = run_ncal_curve(
            policy,
            registers,
            embeddings[policy]["cal_full"],
            embeddings[policy]["cal_clause"],
            embeddings[policy]["cal_owners"],
            bundle["holdout"][policy],
            embeddings[policy]["hold_full"],
            embeddings[policy]["hold_clause"],
            embeddings[policy]["hold_owners"],
            contrasts[policy],
        )
        for gran in GRANS:
            cosine_cell = evaluate_cell(
                policy=policy,
                model="baseline_cosine",
                granularity=gran,
                cal_full=embeddings[policy]["cal_full"],
                cal_clause=embeddings[policy]["cal_clause"],
                cal_owners=embeddings[policy]["cal_owners"],
                hold_rows=bundle["holdout"][policy],
                hold_full=embeddings[policy]["hold_full"],
                hold_clause=embeddings[policy]["hold_clause"],
                hold_owners=embeddings[policy]["hold_owners"],
                contrast=contrasts[policy],
                cosine_hold_scores=None,
                cosine_threshold=None,
            )
            cells[(policy, "baseline_cosine", gran)] = cosine_cell
            cosine_cache[(policy, gran)] = (cosine_cell["hold_scores"], cosine_cell["thresholds"]["p10"])
            public_cells.append(strip_cell(cosine_cell))
            diag_cell = evaluate_cell(
                policy=policy,
                model="diag_v4",
                granularity=gran,
                cal_full=embeddings[policy]["cal_full"],
                cal_clause=embeddings[policy]["cal_clause"],
                cal_owners=embeddings[policy]["cal_owners"],
                hold_rows=bundle["holdout"][policy],
                hold_full=embeddings[policy]["hold_full"],
                hold_clause=embeddings[policy]["hold_clause"],
                hold_owners=embeddings[policy]["hold_owners"],
                contrast=contrasts[policy],
                cosine_hold_scores=cosine_cache[(policy, gran)][0],
                cosine_threshold=cosine_cache[(policy, gran)][1],
            )
            cells[(policy, "diag_v4", gran)] = diag_cell
            public_cells.append(strip_cell(diag_cell))
            for model in MODELS:
                if model in ("baseline_cosine", "diag_v4"):
                    continue
                cell = evaluate_cell(
                    policy=policy,
                    model=model,
                    granularity=gran,
                    cal_full=embeddings[policy]["cal_full"],
                    cal_clause=embeddings[policy]["cal_clause"],
                    cal_owners=embeddings[policy]["cal_owners"],
                    hold_rows=bundle["holdout"][policy],
                    hold_full=embeddings[policy]["hold_full"],
                    hold_clause=embeddings[policy]["hold_clause"],
                    hold_owners=embeddings[policy]["hold_owners"],
                    contrast=contrasts[policy],
                    cosine_hold_scores=cosine_cache[(policy, gran)][0],
                    cosine_threshold=cosine_cache[(policy, gran)][1],
                    diag_hold_scores=diag_cell["hold_scores"],
                    diag_threshold=diag_cell["thresholds"]["p10"],
                )
                cells[(policy, model, gran)] = cell
                public_cells.append(strip_cell(cell))
        lda_fit = engine.fit_cov_lda(embeddings[policy]["cal_full"], contrasts[policy]["full_doc"])
        diagnostics[policy] = {
            "rho_oas_target": lda_fit.rho_t,
            "rho_oas_contrast": lda_fit.rho_c,
            "rho_oas_pool": lda_fit.rho_pool,
            "top20_dim_weights": top_dims(lda_fit.weights, 20),
            "top20_dim_variance": top_dims(embeddings[policy]["cal_full"].var(axis=0, ddof=1), 20),
            "top64_dims": [int(i) for i in np.argsort(-np.abs(lda_fit.weights))[:64]],
        }

    ablation: dict[str, Any] = {"policies": {}}
    for policy in POLICIES:
        ablation["policies"][policy] = {}
        for gran in GRANS:
            ablation["policies"][policy][gran] = {}
            for pool_mode in ("mean_oas", "pooled_residuals"):
                ablation["policies"][policy][gran][pool_mode] = evaluate_pool_ablation(
                    policy=policy,
                    granularity=gran,
                    pool_mode=pool_mode,
                    cal_full=embeddings[policy]["cal_full"],
                    cal_clause=embeddings[policy]["cal_clause"],
                    cal_owners=embeddings[policy]["cal_owners"],
                    hold_rows=bundle["holdout"][policy],
                    hold_full=embeddings[policy]["hold_full"],
                    hold_clause=embeddings[policy]["hold_clause"],
                    hold_owners=embeddings[policy]["hold_owners"],
                    contrast=contrasts[policy],
                )

    overlap = {}
    for left in POLICIES:
        for right in POLICIES:
            if left >= right:
                continue
            a = set(diagnostics[left]["top64_dims"])
            b = set(diagnostics[right]["top64_dims"])
            overlap[f"{left}__{right}"] = {
                "intersection": len(a & b),
                "jaccard": float(len(a & b) / len(a | b)),
            }

    profiles, runs, traces = build_export_payload(
        cells,
        bundle["holdout"],
        {p: embeddings[p]["hold_full"] for p in POLICIES},
        {p: embeddings[p]["cal_full"] for p in POLICIES},
    )
    export.write_experiment_bundle(
        EXPERIMENT_ROOT,
        profiles=profiles,
        runs=runs,
        traces=traces,
        benchmarks=bundle["holdout"],
        background_parquet=BG_PARQUET,
    )
    contract = export.verify_signal_lab_contract(EXPERIMENT_ROOT)
    dump_json(SCRATCH / "contract.json", contract)
    (SCRATCH / "contract.txt").write_text(export.format_contract_report(contract), encoding="utf-8")
    if contract["status"] != "PASS":
        raise RuntimeError(f"verify_signal_lab_contract failed: {contract['failures']}")

    summary = {
        "server_pid": pid,
        "PORTS_8080_8088_CLOSED": True,
        "cells": public_cells,
        "ncal": ncal,
        "diagnostics": diagnostics,
        "top64_overlap": overlap,
        "contrast": {
            policy: {
                "n_full": contrasts[policy]["n_full"],
                "n_clause": contrasts[policy]["n_clause"],
                "law_excluded_full": contrasts[policy]["law_excluded_full"],
            }
            for policy in POLICIES
        },
        "contract": contract,
        "experiment_root": str(EXPERIMENT_ROOT),
        "ablation": ablation,
        "holdout_quality": bundle["holdout_quality"],
    }
    dump_json(SCRATCH / "experiment_summary.json", summary)
    dump_json(SCRATCH / "cells.json", {"cells": public_cells})
    dump_json(SCRATCH / "ncal.json", ncal)
    dump_json(SCRATCH / "diagnostics.json", {"diagnostics": diagnostics, "overlap": overlap})
    dump_json(SCRATCH / "ablation.json", ablation)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TASK-016 covariance experiment")
    parser.add_argument("--skip-embed", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_experiment(skip_embed=args.skip_embed)
    print(json.dumps({"contract": summary["contract"]["status"], "cells": len(summary["cells"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
