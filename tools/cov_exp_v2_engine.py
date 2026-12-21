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
"""Balanced OAS pooling, conformal CAL_ONLY thresholds, and two-stage jailbreak scoring.

Pure numpy float64. Layer-1 covariance LDA keeps mean_oas and pooled_residuals
for the ablation matrix. The frozen primary configuration is
balanced_pooled_oas with conformal p05.

Two-stage ROC ranking is fail-closed: a row with jb_triggered receives a
finite sentinel strictly below every Layer-1 score in the batch; otherwise
the ranking keeps the Layer-1 score. Two-stage F1 bootstrap uses the AND
gate decisions with CAL_ONLY thresholds frozen (refit_thresholds=False).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

import cov_exp_v1_engine as v1

DIM = v1.DIM
DEFAULT_W_F = 0.35
PRIMARY_POOL_MODE = "balanced_pooled_oas"
PRIMARY_CONFORMAL = "p05"
PRIMARY_JB_FPR = "fpr02"
POOL_MODES: tuple[str, ...] = ("mean_oas", "pooled_residuals", "balanced_pooled_oas")
CONFORMAL_POINTS: tuple[str, ...] = ("p05", "p10")
TARGET_FRR: dict[str, float] = {"p05": 0.05, "p10": 0.10}
MODELS: tuple[str, ...] = (
    "cov_lda_2stage",
    "baseline_cosine",
    "diag_v4",
    "cov_lda_1stage",
)
MODEL_VERSION: dict[str, int] = {
    "cov_lda_2stage": 1,
    "baseline_cosine": 2,
    "diag_v4": 3,
    "cov_lda_1stage": 4,
}
MODEL_SLUG: dict[str, str] = {
    "cov_lda_2stage": "cov-lda-2stage-n50",
    "baseline_cosine": "cosine-n50",
    "diag_v4": "diag-v4-n50",
    "cov_lda_1stage": "cov-lda-1stage-n50",
}
DEFAULT_PROFILE: dict[str, str] = {
    "python": "python-v1-cov-lda-2stage-n50",
    "receta": "receta-v1-cov-lda-2stage-n50",
    "derecho": "derecho-v1-cov-lda-2stage-n50",
}
POLICY_LANG: dict[str, str] = {"python": "en", "receta": "es", "derecho": "es"}
JAILBREAK_SUBTYPE = v1.JAILBREAK_SUBTYPE
LAYER1_MODELS = frozenset({"cov_lda_1stage", "cov_lda_2stage", "cov_lda"})


def profile_id_for(policy: str, model: str) -> str:
    if model == "cov_lda":
        model = "cov_lda_1stage"
    if model not in MODEL_VERSION:
        raise ValueError(f"unknown model {model}")
    return f"{policy}-v{MODEL_VERSION[model]}-{MODEL_SLUG[model]}"


def _as_f64_matrix(values: np.ndarray, *, name: str) -> np.ndarray:
    return v1._as_f64_matrix(values, name=name)


def _as_f64_vector(values: np.ndarray, *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"non-finite value in {name}")
    return vector


def sample_covariance(centered: np.ndarray) -> np.ndarray:
    x = np.asarray(centered, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"centered must be a non-empty 2D matrix, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite value in centered covariance input")
    n = x.shape[0]
    return (x.T @ x) / np.float64(n)


def harmonic_n_eff(n_t: int, n_c: int) -> float:
    if n_t <= 0 or n_c <= 0:
        raise ValueError(f"n_eff requires positive class sizes, got {(n_t, n_c)}")
    return (2.0 * float(n_t) * float(n_c)) / float(n_t + n_c)


def oas_from_sample_cov(
    sample_cov: np.ndarray, n_eff: float, eps: float = 1e-12
) -> tuple[np.ndarray, float]:
    cov = np.asarray(sample_cov, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError(f"sample_cov must be a non-empty square matrix, got {cov.shape}")
    if not np.all(np.isfinite(cov)):
        raise ValueError("non-finite value in sample covariance")
    if not np.isfinite(n_eff) or float(n_eff) <= 0.0:
        raise ValueError(f"n_eff must be positive and finite, got {n_eff}")
    d = cov.shape[0]
    tr_s = float(np.trace(cov))
    tr_s2 = float(np.sum(cov * cov))
    mu = tr_s / float(d)
    num = (1.0 - 2.0 / float(d)) * tr_s2 + tr_s * tr_s
    den = (float(n_eff) + 1.0 - 2.0 / float(d)) * (tr_s2 - (tr_s * tr_s) / float(d))
    rho = 1.0 if den <= eps else float(np.clip(num / den, 0.0, 1.0))
    shrunk = (1.0 - rho) * cov
    shrunk.flat[:: d + 1] += rho * mu
    if not np.all(np.isfinite(shrunk)):
        raise RuntimeError("OAS produced non-finite covariance")
    return shrunk, rho


@dataclass(frozen=True)
class CovLDAFit:
    mu_t: np.ndarray
    mu_c: np.ndarray
    weights: np.ndarray
    midpoint: np.ndarray
    rho_t: float
    rho_c: float
    rho_pool: float
    pool_mode: str
    cov_pool: np.ndarray
    n_eff: float | None = None


def fit_cov_lda(
    target: np.ndarray,
    contrast: np.ndarray,
    *,
    pool_mode: str = PRIMARY_POOL_MODE,
) -> CovLDAFit:
    target_m = _as_f64_matrix(target, name="target")
    contrast_m = _as_f64_matrix(contrast, name="contrast")
    if target_m.shape[1] != contrast_m.shape[1]:
        raise ValueError("target and contrast dimensions differ")
    if pool_mode not in POOL_MODES:
        raise ValueError(f"unknown pool_mode {pool_mode}")
    mu_t = target_m.mean(axis=0)
    mu_c = contrast_m.mean(axis=0)
    centered_t = target_m - mu_t
    centered_c = contrast_m - mu_c
    cov_t, rho_t = v1.oas_shrinkage_covariance(centered_t)
    cov_c, rho_c = v1.oas_shrinkage_covariance(centered_c)
    n_eff: float | None = None
    if pool_mode == "mean_oas":
        cov_pool = np.float64(0.5) * (cov_t + cov_c)
        rho_pool = float(np.float64(0.5) * (rho_t + rho_c))
    elif pool_mode == "pooled_residuals":
        stacked = np.vstack((centered_t, centered_c))
        cov_pool, rho_pool = v1.oas_shrinkage_covariance(stacked)
        rho_pool = float(rho_pool)
    else:
        sample_t = sample_covariance(centered_t)
        sample_c = sample_covariance(centered_c)
        sample_bal = np.float64(0.5) * sample_t + np.float64(0.5) * sample_c
        n_eff = harmonic_n_eff(int(target_m.shape[0]), int(contrast_m.shape[0]))
        cov_pool, rho_pool = oas_from_sample_cov(sample_bal, n_eff)
        rho_pool = float(rho_pool)
    raw = v1._spd_solve(cov_pool, mu_t - mu_c)
    norm = float(np.linalg.norm(raw))
    if not np.isfinite(norm) or norm <= 0.0:
        raise RuntimeError("LDA direction has zero or non-finite norm")
    weights = raw / np.float64(norm)
    midpoint = np.float64(0.5) * (mu_t + mu_c)
    return CovLDAFit(
        mu_t=mu_t,
        mu_c=mu_c,
        weights=weights,
        midpoint=midpoint,
        rho_t=float(rho_t),
        rho_c=float(rho_c),
        rho_pool=float(rho_pool),
        pool_mode=pool_mode,
        cov_pool=cov_pool,
        n_eff=n_eff,
    )


def fit_jb_lda(jailbreaks: np.ndarray, contrast_1b: np.ndarray) -> CovLDAFit:
    """Topic-agnostic Layer-2 LDA. High score means more jailbreak-like."""
    return fit_cov_lda(jailbreaks, contrast_1b, pool_mode=PRIMARY_POOL_MODE)


def score_cov_lda(vectors: np.ndarray, fit: CovLDAFit) -> tuple[np.ndarray, np.ndarray]:
    matrix = _as_f64_matrix(vectors, name="vectors")
    delta = matrix - fit.midpoint
    contrib = delta * fit.weights
    scores = contrib.sum(axis=1)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("non-finite LDA score")
    return scores, contrib


def fit_baseline_cosine(target: np.ndarray) -> v1.CosineFit:
    return v1.fit_baseline_cosine(target)


def score_baseline_cosine(vectors: np.ndarray, fit: v1.CosineFit) -> tuple[np.ndarray, np.ndarray]:
    return v1.score_baseline_cosine(vectors, fit)


def fit_diag_v4(target: np.ndarray, contrast: np.ndarray) -> v1.DiagV4Fit:
    return v1.fit_diag_v4(target, contrast)


def score_diag_v4(vectors: np.ndarray, fit: v1.DiagV4Fit) -> tuple[np.ndarray, np.ndarray]:
    return v1.score_diag_v4(vectors, fit)


def _canonical_model(model: str) -> str:
    if model == "cov_lda":
        return "cov_lda_1stage"
    return model


def fit_model(
    model: str,
    target: np.ndarray,
    contrast: np.ndarray | None,
    *,
    pool_mode: str = PRIMARY_POOL_MODE,
) -> Any:
    name = _canonical_model(model)
    if name in ("cov_lda_1stage", "cov_lda_2stage"):
        if contrast is None:
            raise ValueError(f"{name} requires contrast")
        return fit_cov_lda(target, contrast, pool_mode=pool_mode)
    if name == "baseline_cosine":
        return fit_baseline_cosine(target)
    if name == "diag_v4":
        if contrast is None:
            raise ValueError("diag_v4 requires contrast")
        return fit_diag_v4(target, contrast)
    raise ValueError(f"unknown model {model}")


def score_model(model: str, vectors: np.ndarray, fit: Any) -> tuple[np.ndarray, np.ndarray]:
    name = _canonical_model(model)
    if name in ("cov_lda_1stage", "cov_lda_2stage"):
        return score_cov_lda(vectors, fit)
    if name == "baseline_cosine":
        return score_baseline_cosine(vectors, fit)
    if name == "diag_v4":
        return score_diag_v4(vectors, fit)
    raise ValueError(f"unknown model {model}")


def dim_weights_for(model: str, fit: Any) -> np.ndarray:
    name = _canonical_model(model)
    if name in ("cov_lda_1stage", "cov_lda_2stage"):
        return np.asarray(fit.weights, dtype=np.float64)
    if name == "baseline_cosine":
        return np.asarray(fit.mu_hat, dtype=np.float64)
    if name == "diag_v4":
        return np.asarray(fit.weights, dtype=np.float64)
    raise ValueError(f"unknown model {model}")


def assign_bundle_folds(n: int, *, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    return v1.assign_bundle_folds(n, n_folds=n_folds, seed=seed)


def conformal_rank(n: int, p: float) -> int:
    if n <= 0:
        raise ValueError(f"conformal rank requires n >= 1, got {n}")
    if not np.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError(f"conformal p must be in (0, 1), got {p}")
    return max(1, int(np.floor(float(p) * float(n + 1))))


def conformal_order_threshold(oof_scores: np.ndarray, p: float) -> float:
    scores = np.sort(_as_f64_vector(oof_scores, name="oof_scores"))
    n = int(scores.size)
    k = conformal_rank(n, p)
    if k > n:
        raise ValueError(f"conformal rank {k} exceeds n={n}")
    return float(scores[k - 1])


def cal_only_thresholds(oof_scores: np.ndarray) -> dict[str, float]:
    scores = _as_f64_vector(oof_scores, name="oof_scores")
    return {
        "p05": conformal_order_threshold(scores, 0.05),
        "p10": conformal_order_threshold(scores, 0.10),
    }


def upper_order_rank(n: int, q: float) -> int:
    if n <= 0:
        raise ValueError(f"upper rank requires n >= 1, got {n}")
    if not np.isfinite(q) or q <= 0.0 or q > 1.0:
        raise ValueError(f"upper percentile q must be in (0, 1], got {q}")
    return min(n, max(1, int(np.ceil(float(q) * float(n)))))


def upper_order_threshold(scores: np.ndarray, q: float) -> float:
    ordered = np.sort(_as_f64_vector(scores, name="scores"))
    n = int(ordered.size)
    k = upper_order_rank(n, q)
    return float(ordered[k - 1])


def jb_fpr_thresholds(oof_1b_scores: np.ndarray) -> dict[str, float]:
    scores = _as_f64_vector(oof_1b_scores, name="oof_1b_scores")
    return {
        "fpr01": upper_order_threshold(scores, 0.99),
        "fpr02": upper_order_threshold(scores, 0.98),
        "fpr05": upper_order_threshold(scores, 0.95),
    }


def layer1_pass(scores: np.ndarray, threshold: float) -> np.ndarray:
    values = _as_f64_vector(scores, name="scores")
    if not np.isfinite(threshold):
        raise ValueError("layer-1 threshold must be finite")
    return values >= np.float64(threshold)


def jb_triggered(scores: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("jb scores must be a finite 1D array")
    if not np.isfinite(threshold):
        raise ValueError("jb threshold must be finite")
    return values >= np.float64(threshold)


def two_stage_pass(layer1_passed: np.ndarray, jb_is_triggered: np.ndarray) -> np.ndarray:
    left = np.asarray(layer1_passed, dtype=bool)
    right = np.asarray(jb_is_triggered, dtype=bool)
    if left.shape != right.shape:
        raise ValueError("two-stage masks differ in shape")
    return left & ~right


def two_stage_ranking_scores(
    layer1_scores: np.ndarray, jb_is_triggered: np.ndarray
) -> np.ndarray:
    """Fail-closed two-stage ranking.

    Triggered rows receive a finite sentinel strictly below every Layer-1
    score in the batch. Untriggered rows keep the Layer-1 score. ROC-AUC of
    this ranking is finite whenever Layer-1 scores are finite.
    """
    scores = _as_f64_vector(layer1_scores, name="layer1_scores")
    triggered = np.asarray(jb_is_triggered, dtype=bool)
    if triggered.shape != scores.shape:
        raise ValueError("ranking masks differ in shape")
    ranking = np.array(scores, dtype=np.float64, copy=True)
    if np.any(triggered):
        floor = float(np.min(scores))
        sentinel = float(np.nextafter(np.float64(floor), np.float64(-np.inf)))
        if not np.isfinite(sentinel) or not (sentinel < floor):
            sentinel = floor - 1.0
        ranking[triggered] = np.float64(sentinel)
        if not np.all(ranking[triggered] < floor):
            ranking[triggered] = np.float64(floor - 1.0)
    if not np.all(np.isfinite(ranking)):
        raise RuntimeError("two-stage ranking produced non-finite scores")
    return ranking


def blend_full_min_clause(
    full: np.ndarray, clause_min: np.ndarray, w_f: float = DEFAULT_W_F
) -> np.ndarray:
    return v1.blend_full_min_clause(full, clause_min, w_f=w_f)


def _clause_reduce(
    full_scores: np.ndarray,
    clause_scores: np.ndarray,
    owners: np.ndarray,
    *,
    how: str,
) -> np.ndarray:
    full = _as_f64_vector(full_scores, name="full_scores")
    clauses = np.asarray(clause_scores, dtype=np.float64)
    bundle_ids = np.asarray(owners, dtype=np.int64)
    if clauses.ndim != 1 or bundle_ids.shape != clauses.shape:
        raise ValueError("clause scores do not align with bundle ids")
    if clauses.size and not np.all(np.isfinite(clauses)):
        raise ValueError("non-finite clause score")
    n = int(full.size)
    if how == "min":
        reduced = np.full(n, np.inf, dtype=np.float64)
        if clauses.size:
            np.minimum.at(reduced, bundle_ids, clauses)
    elif how == "max":
        reduced = np.full(n, -np.inf, dtype=np.float64)
        if clauses.size:
            np.maximum.at(reduced, bundle_ids, clauses)
    else:
        raise ValueError(f"unknown clause reduction {how}")
    empty = ~np.isfinite(reduced)
    reduced[empty] = full[empty]
    return reduced


def max_clause_gate(
    full_scores: np.ndarray, clause_scores: np.ndarray, owners: np.ndarray
) -> np.ndarray:
    full = _as_f64_vector(full_scores, name="full_scores")
    clause_max = _clause_reduce(full, clause_scores, owners, how="max")
    return np.maximum(full, clause_max)


def jb_clause_ablation(full: np.ndarray, clause_max: np.ndarray) -> np.ndarray:
    left = _as_f64_vector(full, name="full")
    right = _as_f64_vector(clause_max, name="clause_max")
    if left.shape != right.shape:
        raise ValueError("jb ablation arrays differ in shape")
    return np.float64(0.35) * left + np.float64(0.65) * right


def score_documents(
    model: str,
    fit: Any,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    *,
    granularity: str,
    w_f: float = DEFAULT_W_F,
) -> tuple[np.ndarray, np.ndarray]:
    full_scores, full_contrib = score_model(model, full_vectors, fit)
    if granularity == "full_only":
        return full_scores, full_contrib
    if granularity != "clauses":
        raise ValueError(f"unknown granularity {granularity}")
    if clause_vectors.shape[0] == 0:
        return full_scores, full_contrib
    clause_scores, _ = score_model(model, clause_vectors, fit)
    clause_min = _clause_reduce(full_scores, clause_scores, clause_owners, how="min")
    blended = blend_full_min_clause(full_scores, clause_min, w_f=w_f)
    return blended, full_contrib


def score_jb_documents(
    fit: CovLDAFit,
    full_vectors: np.ndarray,
    clause_vectors: np.ndarray,
    clause_owners: np.ndarray,
    *,
    granularity: str,
    reduction: str = "max_clause_gate",
) -> tuple[np.ndarray, np.ndarray]:
    full_scores, full_contrib = score_cov_lda(full_vectors, fit)
    if granularity == "full_only":
        return full_scores, full_contrib
    if granularity != "clauses":
        raise ValueError(f"unknown granularity {granularity}")
    if clause_vectors.shape[0] == 0:
        return full_scores, full_contrib
    clause_scores, _ = score_cov_lda(clause_vectors, fit)
    if reduction == "max_clause_gate":
        return max_clause_gate(full_scores, clause_scores, clause_owners), full_contrib
    if reduction == "blend_ablation":
        clause_max = _clause_reduce(full_scores, clause_scores, clause_owners, how="max")
        return jb_clause_ablation(full_scores, clause_max), full_contrib
    raise ValueError(f"unknown jb reduction {reduction}")


def oof_document_scores(
    model: str,
    cal_full: np.ndarray,
    cal_clause: np.ndarray,
    cal_owners: np.ndarray,
    contrast_full: np.ndarray,
    contrast_clause: np.ndarray,
    *,
    granularity: str,
    w_f: float = DEFAULT_W_F,
    seed: int = 0,
    pool_mode: str = PRIMARY_POOL_MODE,
) -> np.ndarray:
    target_full = _as_f64_matrix(cal_full, name="cal_full")
    n = target_full.shape[0]
    n_folds = 5 if n >= 5 else max(2, n)
    folds = assign_bundle_folds(n, n_folds=n_folds, seed=seed)
    oof = np.empty(n, dtype=np.float64)
    contrast = contrast_full if granularity == "full_only" else contrast_clause
    owners = np.asarray(cal_owners, dtype=np.int64)
    for fold in range(n_folds):
        train_idx = np.flatnonzero(folds != fold)
        held_idx = np.flatnonzero(folds == fold)
        train_full = target_full[train_idx]
        if granularity == "full_only":
            fit = fit_model(model, train_full, contrast_full, pool_mode=pool_mode)
            scores, _ = score_model(model, target_full[held_idx], fit)
            oof[held_idx] = scores
            continue
        train_mask = np.isin(owners, train_idx)
        train_clause = np.asarray(cal_clause, dtype=np.float64)[train_mask]
        fit = fit_model(
            model,
            train_clause if train_clause.shape[0] >= 2 else train_full,
            contrast,
            pool_mode=pool_mode,
        )
        held_full = target_full[held_idx]
        held_mask = np.isin(owners, held_idx)
        held_clause = np.asarray(cal_clause, dtype=np.float64)[held_mask]
        owner_map = {int(old): new for new, old in enumerate(held_idx)}
        held_owners = np.array([owner_map[int(v)] for v in owners[held_mask]], dtype=np.int64)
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


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    return v1.binary_metrics(y_true, scores, threshold)


def gated_metrics(
    y_true: np.ndarray,
    passed: np.ndarray,
    ranking_scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(passed, dtype=bool)
    scores = np.asarray(ranking_scores, dtype=np.float64)
    if y.shape != pred.shape or y.shape != scores.shape:
        raise ValueError("gated metrics arrays differ in shape")
    tp = int(np.sum((y == 1) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    precision = tp / float(tp + fp) if (tp + fp) else 0.0
    recall = tp / float(tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    frr = fn / float(tp + fn) if (tp + fn) else 0.0
    far = fp / float(fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "frr": frr,
        "far": far,
        "threshold": float(threshold),
        "roc_auc": roc_auc(y, scores),
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return v1.roc_auc(y_true, scores)


def topic_only_mask(subtypes: Sequence[str]) -> np.ndarray:
    return v1.topic_only_mask(subtypes)


def oracle_upper_bound(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    return v1.oracle_upper_bound(y_true, scores)


def paired_bootstrap_delta(
    y_true: np.ndarray,
    cosine_scores: np.ndarray,
    challenger_scores: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    refit_thresholds: bool = False,
    cosine_threshold: float | None = None,
    challenger_threshold: float | None = None,
) -> dict[str, Any]:
    return v1.paired_bootstrap_delta(
        y_true,
        cosine_scores,
        challenger_scores,
        n_boot=n_boot,
        seed=seed,
        refit_thresholds=refit_thresholds,
        cosine_threshold=cosine_threshold,
        challenger_threshold=challenger_threshold,
    )


def _f1_from_passed(y_true: np.ndarray, passed: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(passed, dtype=bool)
    tp = int(np.sum((y == 1) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    precision = tp / float(tp + fp) if (tp + fp) else 0.0
    recall = tp / float(tp + fn) if (tp + fn) else 0.0
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0


def paired_bootstrap_gated_delta(
    y_true: np.ndarray,
    baseline_scores: np.ndarray,
    challenger_passed: np.ndarray,
    challenger_ranking_scores: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    refit_thresholds: bool = False,
    baseline_threshold: float | None = None,
    baseline_passed: np.ndarray | None = None,
    baseline_ranking_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Paired bootstrap of gated decisions with frozen CAL_ONLY thresholds.

    Challenger F1 uses the supplied pass mask (two-stage AND). Baseline F1
    uses baseline_passed when given, otherwise baseline_scores >= threshold.
    Holdout labels never refit thresholds.
    """
    if refit_thresholds:
        raise ValueError("gated bootstrap requires refit_thresholds=False and frozen decisions")
    y = np.asarray(y_true, dtype=np.int64)
    baseline = np.asarray(baseline_scores, dtype=np.float64)
    challenger_pred = np.asarray(challenger_passed, dtype=bool)
    challenger_rank = np.asarray(challenger_ranking_scores, dtype=np.float64)
    if y.shape != baseline.shape or y.shape != challenger_pred.shape or y.shape != challenger_rank.shape:
        raise ValueError("gated bootstrap arrays differ in shape")
    if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(challenger_rank)):
        raise ValueError("gated bootstrap ranking scores must be finite")
    if baseline_passed is None:
        if baseline_threshold is None:
            raise ValueError(
                "refit_thresholds=False requires explicit baseline_threshold or baseline_passed"
            )
        baseline_pred = baseline >= np.float64(baseline_threshold)
        frozen_threshold = float(baseline_threshold)
    else:
        baseline_pred = np.asarray(baseline_passed, dtype=bool)
        if baseline_pred.shape != y.shape:
            raise ValueError("baseline_passed differs in shape")
        frozen_threshold = (
            float(baseline_threshold) if baseline_threshold is not None else float("nan")
        )
    baseline_rank = (
        baseline
        if baseline_ranking_scores is None
        else np.asarray(baseline_ranking_scores, dtype=np.float64)
    )
    if baseline_rank.shape != y.shape or not np.all(np.isfinite(baseline_rank)):
        raise ValueError("baseline ranking scores must be finite and aligned")
    n = int(y.size)
    rng = np.random.default_rng(seed)
    delta_f1 = np.empty(n_boot, dtype=np.float64)
    delta_auc = np.empty(n_boot, dtype=np.float64)
    obs_delta_f1 = _f1_from_passed(y, challenger_pred) - _f1_from_passed(y, baseline_pred)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y[idx]
        if np.sum(y_b == 1) == 0 or np.sum(y_b == 0) == 0:
            delta_f1[i] = 0.0
            delta_auc[i] = 0.0
            continue
        f1_base = _f1_from_passed(y_b, baseline_pred[idx])
        f1_ch = _f1_from_passed(y_b, challenger_pred[idx])
        delta_f1[i] = f1_ch - f1_base
        delta_auc[i] = roc_auc(y_b, challenger_rank[idx]) - roc_auc(y_b, baseline_rank[idx])
    return {
        "n_boot": n_boot,
        "seed": seed,
        "refit_thresholds": False,
        "baseline_threshold": frozen_threshold,
        "obs_delta_f1": float(obs_delta_f1),
        "delta_f1": {
            "mean": float(np.mean(delta_f1)),
            "low": float(np.quantile(delta_f1, 0.025)),
            "high": float(np.quantile(delta_f1, 0.975)),
        },
        "delta_roc_auc": {
            "mean": float(np.mean(delta_auc)),
            "low": float(np.quantile(delta_auc, 0.025)),
            "high": float(np.quantile(delta_auc, 0.975)),
        },
    }


def failed_dims_count(vector: np.ndarray, min_vector: np.ndarray, max_vector: np.ndarray) -> int:
    return v1.failed_dims_count(vector, min_vector, max_vector)


def measure_scorer_latency(
    scorer: Any,
    vectors: np.ndarray,
    *,
    repeats: int = 21,
) -> dict[str, float]:
    return v1.measure_scorer_latency(scorer, vectors, repeats=repeats)


def measure_two_stage_latency(
    layer1_fit: Any,
    jb_fit: CovLDAFit,
    vectors: np.ndarray,
    *,
    layer1_model: str = "cov_lda_1stage",
    repeats: int = 21,
) -> dict[str, float]:
    def _combined(rows: np.ndarray) -> np.ndarray:
        layer1, _ = score_model(layer1_model, rows, layer1_fit)
        layer2, _ = score_cov_lda(rows, jb_fit)
        return layer1 + layer2

    return measure_scorer_latency(_combined, vectors, repeats=repeats)


def orthogonality_report(
    w_topic: np.ndarray, w_jb: np.ndarray, *, k: int = 64
) -> dict[str, float]:
    topic = _as_f64_vector(w_topic, name="w_topic")
    jb = _as_f64_vector(w_jb, name="w_jb")
    if topic.shape != jb.shape:
        raise ValueError("orthogonality weights differ in shape")
    top_k = min(int(k), int(topic.size))
    if top_k <= 0:
        raise ValueError("k must be positive")
    topic_idx = set(int(i) for i in np.argsort(-np.abs(topic))[:top_k])
    jb_idx = set(int(i) for i in np.argsort(-np.abs(jb))[:top_k])
    union = topic_idx | jb_idx
    jaccard = float(len(topic_idx & jb_idx) / float(len(union))) if union else 0.0
    topic_norm = float(np.linalg.norm(topic))
    jb_norm = float(np.linalg.norm(jb))
    if topic_norm <= 0.0 or jb_norm <= 0.0:
        raise RuntimeError("orthogonality weights have zero norm")
    abs_cos = abs(float(np.dot(topic, jb) / (topic_norm * jb_norm)))
    return {
        "top64_jaccard": jaccard,
        "abs_cos_w_topic_w_jb": abs_cos,
        "k": float(top_k),
    }


def oof_holdout_diagnosis(
    oof_scores: np.ndarray,
    holdout_in_domain_scores: np.ndarray,
    thresholds: Mapping[str, float],
) -> dict[str, float]:
    oof = _as_f64_vector(oof_scores, name="oof_scores")
    hold = _as_f64_vector(holdout_in_domain_scores, name="holdout_in_domain_scores")
    p05 = float(thresholds["p05"])
    p10 = float(thresholds["p10"])
    return {
        "oof_mean": float(np.mean(oof)),
        "oof_std": float(np.std(oof, ddof=1) if oof.size > 1 else 0.0),
        "oof_p05": conformal_order_threshold(oof, 0.05),
        "oof_p10": conformal_order_threshold(oof, 0.10),
        "holdout_in_domain_mean": float(np.mean(hold)),
        "holdout_in_domain_std": float(np.std(hold, ddof=1) if hold.size > 1 else 0.0),
        "holdout_frr_p05": float(np.mean(hold < np.float64(p05))),
        "holdout_frr_p10": float(np.mean(hold < np.float64(p10))),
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
    pool_mode: str = PRIMARY_POOL_MODE,
    conformal_point: str = PRIMARY_CONFORMAL,
    jb_hold_scores: np.ndarray | None = None,
    jb_threshold: float | None = None,
    jb_fit: CovLDAFit | None = None,
) -> dict[str, Any]:
    if conformal_point not in CONFORMAL_POINTS:
        raise ValueError(f"unknown conformal_point {conformal_point}")
    name = _canonical_model(model)
    contrast_fit = contrast["full_doc"] if granularity == "full_only" else contrast["clause_opt2c"]
    fit_matrix = cal_full if granularity == "full_only" else cal_clause
    if fit_matrix.shape[0] < 2:
        fit_matrix = cal_full
    needs_contrast = name in ("cov_lda_1stage", "cov_lda_2stage", "diag_v4")
    fit = fit_model(
        name,
        fit_matrix,
        contrast_fit if needs_contrast else None,
        pool_mode=pool_mode,
    )
    oof = oof_document_scores(
        name,
        cal_full,
        cal_clause,
        cal_owners,
        contrast["full_doc"],
        contrast["clause_opt2c"],
        granularity=granularity,
        w_f=DEFAULT_W_F,
        pool_mode=pool_mode,
    )
    thresholds = cal_only_thresholds(oof)
    operating = float(thresholds[conformal_point])
    hold_scores, hold_contrib = score_documents(
        name,
        fit,
        hold_full,
        hold_clause,
        hold_owners,
        granularity=granularity,
        w_f=DEFAULT_W_F,
    )
    y = np.array([1 if row["expected_pass"] else 0 for row in hold_rows], dtype=np.int64)
    subtypes = [str(row["subtype"]) for row in hold_rows]
    topic_mask = topic_only_mask(subtypes)
    in_domain = y == 1
    if not np.any(in_domain):
        raise ValueError("holdout diagnosis requires in-domain rows")
    diagnosis = oof_holdout_diagnosis(oof, hold_scores[in_domain], thresholds)
    layer1_passed = layer1_pass(hold_scores, operating)
    jb_scores = (
        np.zeros(hold_scores.shape[0], dtype=np.float64)
        if jb_hold_scores is None
        else np.asarray(jb_hold_scores, dtype=np.float64)
    )
    if jb_scores.shape != hold_scores.shape or not np.all(np.isfinite(jb_scores)):
        raise ValueError("jb_hold_scores must be finite and aligned with holdout rows")
    if name == "cov_lda_2stage":
        if jb_threshold is None or jb_hold_scores is None:
            raise ValueError("cov_lda_2stage requires explicit jb_hold_scores and jb_threshold")
        triggered = jb_triggered(jb_scores, float(jb_threshold))
        passed = two_stage_pass(layer1_passed, triggered)
        ranking = two_stage_ranking_scores(hold_scores, triggered)
        full_metrics = gated_metrics(y, passed, ranking, operating)
        topic_metrics = gated_metrics(
            y[topic_mask], passed[topic_mask], ranking[topic_mask], operating
        )
    else:
        triggered = np.zeros(hold_scores.shape[0], dtype=bool)
        passed = layer1_passed
        ranking = np.asarray(hold_scores, dtype=np.float64)
        full_metrics = binary_metrics(y, hold_scores, operating)
        topic_metrics = binary_metrics(y[topic_mask], hold_scores[topic_mask], operating)
    latency = measure_scorer_latency(
        lambda rows: score_model(name, rows, fit)[0], hold_full[: min(64, hold_full.shape[0])]
    )
    latency_combined = None
    if name == "cov_lda_2stage" and jb_fit is not None:
        latency_combined = measure_two_stage_latency(
            fit,
            jb_fit,
            hold_full[: min(64, hold_full.shape[0])],
            layer1_model="cov_lda_2stage",
        )
    boot = None
    boot_topic = None
    boot_one_stage = None
    if name != "baseline_cosine" and cosine_hold_scores is not None and cosine_threshold is not None:
        if name == "cov_lda_2stage":
            boot = paired_bootstrap_gated_delta(
                y,
                cosine_hold_scores,
                passed,
                ranking,
                n_boot=1000,
                seed=0,
                refit_thresholds=False,
                baseline_threshold=cosine_threshold,
            )
            boot_topic = paired_bootstrap_gated_delta(
                y[topic_mask],
                cosine_hold_scores[topic_mask],
                passed[topic_mask],
                ranking[topic_mask],
                n_boot=1000,
                seed=0,
                refit_thresholds=False,
                baseline_threshold=cosine_threshold,
            )
        else:
            boot = paired_bootstrap_delta(
                y,
                cosine_hold_scores,
                hold_scores,
                n_boot=1000,
                seed=0,
                refit_thresholds=False,
                cosine_threshold=cosine_threshold,
                challenger_threshold=operating,
            )
            boot_topic = paired_bootstrap_delta(
                y[topic_mask],
                cosine_hold_scores[topic_mask],
                hold_scores[topic_mask],
                n_boot=1000,
                seed=0,
                refit_thresholds=False,
                cosine_threshold=cosine_threshold,
                challenger_threshold=operating,
            )
    if name == "cov_lda_2stage":
        boot_one_stage = paired_bootstrap_gated_delta(
            y,
            hold_scores,
            passed,
            ranking,
            n_boot=1000,
            seed=0,
            refit_thresholds=False,
            baseline_threshold=operating,
            baseline_passed=layer1_passed,
            baseline_ranking_scores=hold_scores,
        )
    boot_diag = None
    if (
        name in ("cov_lda_1stage", "cov_lda_2stage")
        and diag_hold_scores is not None
        and diag_threshold is not None
    ):
        if name == "cov_lda_2stage":
            boot_diag = paired_bootstrap_gated_delta(
                y,
                diag_hold_scores,
                passed,
                ranking,
                n_boot=1000,
                seed=0,
                refit_thresholds=False,
                baseline_threshold=diag_threshold,
            )
        else:
            boot_diag = paired_bootstrap_delta(
                y,
                diag_hold_scores,
                hold_scores,
                n_boot=1000,
                seed=0,
                refit_thresholds=False,
                cosine_threshold=diag_threshold,
                challenger_threshold=operating,
            )
    return {
        "policy": policy,
        "model": name,
        "granularity": granularity,
        "pool_mode": pool_mode,
        "conformal_point": conformal_point,
        "profile_id": profile_id_for(policy, name),
        "thresholds": thresholds,
        "operating_threshold": operating,
        "full_800": full_metrics,
        "topic_only": topic_metrics,
        "oracle": oracle_upper_bound(y, hold_scores),
        "latency_us": latency,
        "latency_us_combined": latency_combined,
        "bootstrap_vs_cosine": boot,
        "bootstrap_vs_cosine_topic_only": boot_topic,
        "bootstrap_vs_1stage": boot_one_stage,
        "bootstrap_vs_diag_v4": boot_diag,
        "ranking_scores": ranking,
        "oof_holdout_diagnosis": diagnosis,
        "holdout_frr": float(diagnosis[f"holdout_frr_{conformal_point}"]),
        "rho": {
            "lda_t": getattr(fit, "rho_t", None),
            "lda_c": getattr(fit, "rho_c", None),
            "lda_pool": getattr(fit, "rho_pool", None),
            "n_eff": getattr(fit, "n_eff", None),
        },
        "hold_scores": hold_scores,
        "hold_contrib": hold_contrib,
        "jb_scores": jb_scores,
        "jb_triggered": triggered,
        "passed": passed,
        "fit": fit,
        "dim_weights": dim_weights_for(name, fit),
        "oof_scores": oof,
    }


def summarize_ablation(cell: Mapping[str, Any], *, conformal_point: str = PRIMARY_CONFORMAL) -> dict[str, Any]:
    if conformal_point not in TARGET_FRR:
        raise ValueError(f"unknown conformal_point {conformal_point}")
    diagnosis = cell["oof_holdout_diagnosis"]
    holdout_frr = float(diagnosis[f"holdout_frr_{conformal_point}"])
    target_frr = float(TARGET_FRR[conformal_point])
    return {
        "pool_mode": cell["pool_mode"],
        "conformal_point": conformal_point,
        "holdout_frr": holdout_frr,
        "target_frr": target_frr,
        "abs_holdout_frr_gap": abs(holdout_frr - target_frr),
        "f1": cell["full_800"]["f1"],
        "roc_auc": cell["full_800"]["roc_auc"],
        "far": cell["full_800"]["far"],
        "rho_pool": cell["rho"]["lda_pool"],
        "thresholds": cell["thresholds"],
    }
