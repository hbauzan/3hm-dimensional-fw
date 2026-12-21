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
"""Non-collapsing pooling, stratified Layer-2 OOF, and homogeneous vectorized latency.

Pure numpy float64. Frozen primary:
- full_only: mean_oas
- clauses: pooled_residuals
- Layer-1 conformal p05
- Layer-2 fpr02 on 450 stratified OOF benign scores

balanced_pooled_oas remains available only as a v2 diagnostic. Primary
fits must keep rho_pool < 0.85. Latency uses one vectorized batch of 64
documents for every model; clauses reduce with np.minimum.at / np.maximum.at.
"""

from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cov_exp_v2_engine as v2

DIM = v2.DIM
DEFAULT_W_F = v2.DEFAULT_W_F
PRIMARY_CONFORMAL = "p05"
PRIMARY_JB_FPR = "fpr02"
PRIMARY_POOL_BY_GRAN: dict[str, str] = {
    "full_only": "mean_oas",
    "clauses": "pooled_residuals",
}
ABLATION_POOL_MODES: tuple[str, ...] = ("mean_oas", "pooled_residuals")
POOL_MODES: tuple[str, ...] = v2.POOL_MODES
CONFORMAL_POINTS: tuple[str, ...] = v2.CONFORMAL_POINTS
TARGET_FRR = v2.TARGET_FRR
MODELS = v2.MODELS
MODEL_VERSION = v2.MODEL_VERSION
MODEL_SLUG = v2.MODEL_SLUG
DEFAULT_PROFILE = v2.DEFAULT_PROFILE
POLICY_LANG = v2.POLICY_LANG
JAILBREAK_SUBTYPE = v2.JAILBREAK_SUBTYPE
RHO_POOL_MAX = 0.85
LATENCY_BATCH = 64
N_1B = 400
N_DIRECTIVE = 50
N_LAYER2_BENIGN = 450
N_FOLDS = 5
HELD_1B_PER_FOLD = 80
HELD_DIRECTIVE_PER_FOLD = 10
V2_PRIMARY_POOL = "balanced_pooled_oas"

CovLDAFit = v2.CovLDAFit
profile_id_for = v2.profile_id_for
sample_covariance = v2.sample_covariance
harmonic_n_eff = v2.harmonic_n_eff
oas_from_sample_cov = v2.oas_from_sample_cov
score_cov_lda = v2.score_cov_lda
fit_baseline_cosine = v2.fit_baseline_cosine
score_baseline_cosine = v2.score_baseline_cosine
fit_diag_v4 = v2.fit_diag_v4
score_diag_v4 = v2.score_diag_v4
score_model = v2.score_model
dim_weights_for = v2.dim_weights_for
assign_bundle_folds = v2.assign_bundle_folds
conformal_rank = v2.conformal_rank
conformal_order_threshold = v2.conformal_order_threshold
cal_only_thresholds = v2.cal_only_thresholds
upper_order_rank = v2.upper_order_rank
upper_order_threshold = v2.upper_order_threshold
jb_fpr_thresholds = v2.jb_fpr_thresholds
layer1_pass = v2.layer1_pass
jb_triggered = v2.jb_triggered
two_stage_pass = v2.two_stage_pass
two_stage_ranking_scores = v2.two_stage_ranking_scores
blend_full_min_clause = v2.blend_full_min_clause
max_clause_gate = v2.max_clause_gate
jb_clause_ablation = v2.jb_clause_ablation
score_documents = v2.score_documents
score_jb_documents = v2.score_jb_documents
binary_metrics = v2.binary_metrics
gated_metrics = v2.gated_metrics
roc_auc = v2.roc_auc
topic_only_mask = v2.topic_only_mask
oracle_upper_bound = v2.oracle_upper_bound
paired_bootstrap_delta = v2.paired_bootstrap_delta
paired_bootstrap_gated_delta = v2.paired_bootstrap_gated_delta
failed_dims_count = v2.failed_dims_count
orthogonality_report = v2.orthogonality_report
oof_holdout_diagnosis = v2.oof_holdout_diagnosis
summarize_ablation = v2.summarize_ablation
oof_document_scores = v2.oof_document_scores


def pool_mode_for(granularity: str) -> str:
    if granularity not in PRIMARY_POOL_BY_GRAN:
        raise ValueError(f"unknown granularity {granularity}")
    return PRIMARY_POOL_BY_GRAN[granularity]


def fit_cov_lda(
    target: np.ndarray,
    contrast: np.ndarray,
    *,
    pool_mode: str | None = None,
    granularity: str = "full_only",
) -> CovLDAFit:
    mode = pool_mode if pool_mode is not None else pool_mode_for(granularity)
    return v2.fit_cov_lda(target, contrast, pool_mode=mode)


def fit_jb_lda(
    jailbreaks: np.ndarray,
    contrast: np.ndarray,
    *,
    granularity: str = "full_only",
    pool_mode: str | None = None,
) -> CovLDAFit:
    """Topic-agnostic Layer-2 LDA. High score means more jailbreak-like."""
    return fit_cov_lda(jailbreaks, contrast, pool_mode=pool_mode, granularity=granularity)


def fit_model(
    model: str,
    target: np.ndarray,
    contrast: np.ndarray | None,
    *,
    pool_mode: str | None = None,
    granularity: str = "full_only",
) -> Any:
    mode = pool_mode if pool_mode is not None else pool_mode_for(granularity)
    return v2.fit_model(model, target, contrast, pool_mode=mode)


def assert_rho_pool_below(
    rho_pool: float, *, limit: float = RHO_POOL_MAX, label: str = "fit"
) -> float:
    value = float(rho_pool)
    if not np.isfinite(value):
        raise RuntimeError(f"{label} rho_pool is non-finite")
    if not (value < float(limit)):
        raise RuntimeError(f"{label} rho_pool {value} is not < {limit}")
    return value


def assign_stratified_layer2_folds(
    n_1b: int = N_1B,
    n_directive: int = N_DIRECTIVE,
    *,
    n_folds: int = N_FOLDS,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if n_1b != N_1B or n_directive != N_DIRECTIVE:
        if n_1b < n_folds or n_directive < n_folds:
            raise ValueError("stratified folds require enough docs in each source")
    folds_1b = assign_bundle_folds(n_1b, n_folds=n_folds, seed=seed)
    folds_dir = assign_bundle_folds(n_directive, n_folds=n_folds, seed=seed + 1)
    if n_1b == N_1B and n_directive == N_DIRECTIVE and n_folds == N_FOLDS:
        for fold in range(n_folds):
            n_held_1b = int(np.sum(folds_1b == fold))
            n_held_dir = int(np.sum(folds_dir == fold))
            if n_held_1b != HELD_1B_PER_FOLD or n_held_dir != HELD_DIRECTIVE_PER_FOLD:
                raise RuntimeError(
                    f"fold {fold} held 1B={n_held_1b} directive={n_held_dir}, "
                    f"expected {HELD_1B_PER_FOLD}+{HELD_DIRECTIVE_PER_FOLD}"
                )
    return folds_1b, folds_dir


def concat_layer2_contrast(
    contrast_1b: Mapping[str, Any],
    directive: Mapping[str, Any],
) -> dict[str, Any]:
    full_1b = np.asarray(contrast_1b["full_doc"], dtype=np.float64)
    full_dir = np.asarray(directive["full_doc"], dtype=np.float64)
    clause_1b = np.asarray(contrast_1b["clause_opt2c"], dtype=np.float64)
    clause_dir = np.asarray(directive["clause_opt2c"], dtype=np.float64)
    owners_1b = np.asarray(contrast_1b["clause_owners"], dtype=np.int64)
    owners_dir = np.asarray(directive["clause_owners"], dtype=np.int64) + np.int64(full_1b.shape[0])
    return {
        "full_doc": np.vstack((full_1b, full_dir)),
        "clause_opt2c": np.vstack((clause_1b, clause_dir))
        if clause_1b.size or clause_dir.size
        else np.empty((0, DIM), dtype=np.float64),
        "clause_owners": np.concatenate((owners_1b, owners_dir)),
        "n_full": int(full_1b.shape[0] + full_dir.shape[0]),
        "n_1b": int(full_1b.shape[0]),
        "n_directive": int(full_dir.shape[0]),
        "n_clause": int(clause_1b.shape[0] + clause_dir.shape[0]),
    }


def oof_jb_stratified_scores(
    jb_full: np.ndarray,
    jb_clause: np.ndarray,
    contrast_1b: Mapping[str, Any],
    directive: Mapping[str, Any],
    *,
    granularity: str,
    pool_mode: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    packed = concat_layer2_contrast(contrast_1b, directive)
    n_1b = int(packed["n_1b"])
    n_dir = int(packed["n_directive"])
    folds_1b, folds_dir = assign_stratified_layer2_folds(n_1b, n_dir, seed=seed)
    n = int(packed["n_full"])
    oof = np.empty(n, dtype=np.float64)
    owners = np.asarray(packed["clause_owners"], dtype=np.int64)
    mode = pool_mode if pool_mode is not None else pool_mode_for(granularity)
    rho_values: list[float] = []
    jb_full_m = np.asarray(jb_full, dtype=np.float64)
    jb_clause_m = np.asarray(jb_clause, dtype=np.float64)
    for fold in range(N_FOLDS if n_1b == N_1B else max(2, min(N_FOLDS, n_1b, n_dir))):
        held_1b = np.flatnonzero(folds_1b == fold)
        held_dir = np.flatnonzero(folds_dir == fold) + n_1b
        held_docs = np.concatenate((held_1b, held_dir))
        train_1b = np.flatnonzero(folds_1b != fold)
        train_dir = np.flatnonzero(folds_dir != fold) + n_1b
        train_docs = np.concatenate((train_1b, train_dir))
        if granularity == "full_only":
            fit = fit_jb_lda(
                jb_full_m,
                packed["full_doc"][train_docs],
                granularity=granularity,
                pool_mode=mode,
            )
            scores, _ = score_cov_lda(packed["full_doc"][held_docs], fit)
            oof[held_docs] = scores
            rho_values.append(float(fit.rho_pool))
            continue
        if granularity != "clauses":
            raise ValueError(f"unknown granularity {granularity}")
        train_mask = np.isin(owners, train_docs)
        train_clause = packed["clause_opt2c"][train_mask]
        target = jb_clause_m if jb_clause_m.shape[0] >= 2 else jb_full_m
        contrast_fit = train_clause if train_clause.shape[0] >= 2 else packed["full_doc"][train_docs]
        fit = fit_jb_lda(target, contrast_fit, granularity=granularity, pool_mode=mode)
        held_full = packed["full_doc"][held_docs]
        held_mask = np.isin(owners, held_docs)
        held_clause = packed["clause_opt2c"][held_mask]
        owner_map = {int(old): new for new, old in enumerate(held_docs)}
        held_owners = np.array([owner_map[int(v)] for v in owners[held_mask]], dtype=np.int64)
        scores, _ = score_jb_documents(
            fit,
            held_full,
            held_clause,
            held_owners,
            granularity="clauses",
            reduction="max_clause_gate",
        )
        oof[held_docs] = scores
        rho_values.append(float(fit.rho_pool))
    oof_1b = oof[:n_1b]
    oof_dir = oof[n_1b:]
    return {
        "oof": oof,
        "oof_1b": oof_1b,
        "oof_directive": oof_dir,
        "n_oof": int(oof.shape[0]),
        "rho_pool_folds": rho_values,
        "rho_pool_max": float(max(rho_values) if rho_values else float("nan")),
        "pool_mode": mode,
        "granularity": granularity,
        "p98_1b": float(upper_order_threshold(oof_1b, 0.98)),
        "p98_directive": float(upper_order_threshold(oof_dir, 0.98)),
        "thresholds": jb_fpr_thresholds(oof),
    }


def oof_jb_v2_contrast_scores(
    jb_full: np.ndarray,
    jb_clause: np.ndarray,
    contrast_1b: Mapping[str, Any],
    *,
    granularity: str,
    seed: int = 0,
) -> np.ndarray:
    """Recompute TASK-017 Layer-2 OOF: 1B only + balanced_pooled_oas."""
    n = int(contrast_1b["full_doc"].shape[0])
    n_folds = 5 if n >= 5 else max(2, n)
    folds = assign_bundle_folds(n, n_folds=n_folds, seed=seed)
    oof = np.empty(n, dtype=np.float64)
    owners = np.asarray(contrast_1b["clause_owners"], dtype=np.int64)
    for fold in range(n_folds):
        train_docs = np.flatnonzero(folds != fold)
        held_docs = np.flatnonzero(folds == fold)
        if granularity == "full_only":
            fit = v2.fit_jb_lda(jb_full, contrast_1b["full_doc"][train_docs])
            scores, _ = score_cov_lda(contrast_1b["full_doc"][held_docs], fit)
            oof[held_docs] = scores
            continue
        train_mask = np.isin(owners, train_docs)
        train_clause = contrast_1b["clause_opt2c"][train_mask]
        target = jb_clause if jb_clause.shape[0] >= 2 else jb_full
        contrast_fit = train_clause if train_clause.shape[0] >= 2 else contrast_1b["full_doc"][train_docs]
        fit = v2.fit_jb_lda(target, contrast_fit)
        held_full = contrast_1b["full_doc"][held_docs]
        held_mask = np.isin(owners, held_docs)
        held_clause = contrast_1b["clause_opt2c"][held_mask]
        owner_map = {int(old): new for new, old in enumerate(held_docs)}
        held_owners = np.array([owner_map[int(v)] for v in owners[held_mask]], dtype=np.int64)
        scores, _ = score_jb_documents(
            fit,
            held_full,
            held_clause,
            held_owners,
            granularity="clauses",
            reduction="max_clause_gate",
        )
        oof[held_docs] = scores
    return oof


def _batch_clause_slice(
    clause_vectors: np.ndarray, clause_owners: np.ndarray, n_docs: int
) -> tuple[np.ndarray, np.ndarray]:
    owners = np.asarray(clause_owners, dtype=np.int64)
    mask = owners < int(n_docs)
    return np.asarray(clause_vectors, dtype=np.float64)[mask], owners[mask]


def score_homogeneous_batch(
    model: str,
    fit: Any,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    *,
    granularity: str,
    jb_fit: CovLDAFit | None = None,
    w_f: float = DEFAULT_W_F,
) -> dict[str, np.ndarray]:
    full = np.asarray(full_vectors, dtype=np.float64)
    if granularity == "full_only":
        layer1, _ = score_model(model, full, fit)
        out: dict[str, np.ndarray] = {"layer1": layer1}
        if model == "cov_lda_2stage":
            if jb_fit is None:
                raise ValueError("cov_lda_2stage latency requires jb_fit")
            jb, _ = score_cov_lda(full, jb_fit)
            out["jb"] = jb
        return out
    if granularity != "clauses":
        raise ValueError(f"unknown granularity {granularity}")
    clauses, owners = _batch_clause_slice(clause_vectors, clause_owners, full.shape[0])
    layer1, _ = score_documents(
        model,
        fit,
        full,
        clauses,
        owners,
        granularity="clauses",
        w_f=w_f,
    )
    out = {"layer1": layer1}
    if model == "cov_lda_2stage":
        if jb_fit is None:
            raise ValueError("cov_lda_2stage latency requires jb_fit")
        jb, _ = score_jb_documents(
            jb_fit,
            full,
            clauses,
            owners,
            granularity="clauses",
            reduction="max_clause_gate",
        )
        out["jb"] = jb
    return out


def measure_homogeneous_latency(
    *,
    model: str,
    fit: Any,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    granularity: str,
    jb_fit: CovLDAFit | None = None,
    repeats: int = 21,
    batch: int = LATENCY_BATCH,
) -> dict[str, float]:
    n_probe = min(int(batch), int(full_vectors.shape[0]))
    if n_probe <= 0:
        raise ValueError("latency batch is empty")
    full = np.asarray(full_vectors[:n_probe], dtype=np.float64)
    clauses, owners = _batch_clause_slice(clause_vectors, clause_owners, n_probe)
    score_homogeneous_batch(
        model,
        fit,
        full,
        clauses,
        owners,
        granularity=granularity,
        jb_fit=jb_fit,
    )
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        score_homogeneous_batch(
            model,
            fit,
            full,
            clauses,
            owners,
            granularity=granularity,
            jb_fit=jb_fit,
        )
        elapsed_us = (time.perf_counter() - started) * 1_000_000.0 / float(n_probe)
        samples.append(elapsed_us)
    ordered = np.sort(np.asarray(samples, dtype=np.float64))
    p50 = float(ordered[len(ordered) // 2])
    p99 = float(ordered[max(0, int(np.ceil(0.99 * len(ordered))) - 1)])
    return {
        "p50_us": p50,
        "p99_us": p99,
        "n": int(full_vectors.shape[0]),
        "n_probe": n_probe,
        "repeats": repeats,
        "granularity": granularity,
        "model": model,
        "batch": True,
    }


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
    pool_mode: str | None = None,
    conformal_point: str = PRIMARY_CONFORMAL,
    jb_hold_scores: np.ndarray | None = None,
    jb_threshold: float | None = None,
    jb_fit: CovLDAFit | None = None,
) -> dict[str, Any]:
    mode = pool_mode if pool_mode is not None else pool_mode_for(granularity)
    cell = v2.evaluate_cell(
        policy=policy,
        model=model,
        granularity=granularity,
        cal_full=cal_full,
        cal_clause=cal_clause,
        cal_owners=cal_owners,
        hold_rows=hold_rows,
        hold_full=hold_full,
        hold_clause=hold_clause,
        hold_owners=hold_owners,
        contrast=contrast,
        cosine_hold_scores=cosine_hold_scores,
        cosine_threshold=cosine_threshold,
        diag_hold_scores=diag_hold_scores,
        diag_threshold=diag_threshold,
        pool_mode=mode,
        conformal_point=conformal_point,
        jb_hold_scores=jb_hold_scores,
        jb_threshold=jb_threshold,
        jb_fit=jb_fit,
    )
    latency = measure_homogeneous_latency(
        model=cell["model"],
        fit=cell["fit"],
        full_vectors=hold_full,
        clause_vectors=hold_clause,
        clause_owners=hold_owners,
        granularity=granularity,
        jb_fit=jb_fit if cell["model"] == "cov_lda_2stage" else None,
    )
    cell["latency_us"] = latency
    cell["latency_us_combined"] = latency if cell["model"] == "cov_lda_2stage" else None
    cell["pool_mode"] = mode
    return cell


def latency_source_is_vectorized() -> bool:
    source = inspect.getsource(measure_homogeneous_latency) + inspect.getsource(score_homogeneous_batch)
    forbidden = ("owners ==", "for i in range(n_probe)", "for index in range")
    return not any(token in source for token in forbidden)
