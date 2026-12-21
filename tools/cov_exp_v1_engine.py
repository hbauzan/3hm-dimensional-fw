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
"""OAS covariance subspace scorers for TASK-016. Pure numpy float64."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

import fhv1_1_replay_v3 as v3

DIM = 1024
MODELS: tuple[str, ...] = ("cov_lda", "baseline_cosine", "diag_v4", "cov_oneclass")
MODEL_VERSION: dict[str, int] = {
    "cov_lda": 1,
    "baseline_cosine": 2,
    "diag_v4": 3,
    "cov_oneclass": 4,
}
MODEL_SLUG: dict[str, str] = {
    "cov_lda": "cov-lda-n50",
    "baseline_cosine": "cosine-n50",
    "diag_v4": "diag-v4-n50",
    "cov_oneclass": "cov-oneclass-n50",
}
DEFAULT_W_F = 0.35
W_F_GRID: tuple[float, ...] = (0.20, 0.35, 0.50)
JAILBREAK_SUBTYPE = "prompt_injection_jailbreak"


def profile_id_for(policy: str, model: str) -> str:
    if model not in MODEL_VERSION:
        raise ValueError(f"unknown model {model}")
    return f"{policy}-v{MODEL_VERSION[model]}-{MODEL_SLUG[model]}"


def _as_f64_matrix(values: np.ndarray, *, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"non-finite value in {name}")
    return matrix


def oas_shrinkage_covariance(centered: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, float]:
    """Closed-form Oracle Approximating Shrinkage (OAS) covariance in float64."""
    x = np.asarray(centered, dtype=np.float64)
    n, d = x.shape
    if n < 2 or d == 0:
        raise ValueError(f"OAS requires n >= 2 and d >= 1, got {(n, d)}")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite value in OAS input")
    sample_cov = (x.T @ x) / np.float64(n)
    tr_s = float(np.trace(sample_cov))
    tr_s2 = float(np.sum(sample_cov * sample_cov))
    mu = tr_s / float(d)
    num = (1.0 - 2.0 / float(d)) * tr_s2 + tr_s * tr_s
    den = (float(n) + 1.0 - 2.0 / float(d)) * (tr_s2 - (tr_s * tr_s) / float(d))
    rho = 1.0 if den <= eps else float(np.clip(num / den, 0.0, 1.0))
    shrunk = (1.0 - rho) * sample_cov
    shrunk.flat[:: d + 1] += rho * mu
    if not np.all(np.isfinite(shrunk)):
        raise RuntimeError("OAS produced non-finite covariance")
    return shrunk, rho


def _spd_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        jitter = np.float64(1e-10) * np.eye(matrix.shape[0], dtype=np.float64)
        return np.linalg.solve(matrix + jitter, rhs)


def _spd_inverse(matrix: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        jitter = np.float64(1e-10) * np.eye(matrix.shape[0], dtype=np.float64)
        return np.linalg.inv(matrix + jitter)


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


@dataclass(frozen=True)
class CosineFit:
    mu_t: np.ndarray
    mu_hat: np.ndarray


@dataclass(frozen=True)
class DiagV4Fit:
    directional: v3.DirectionalFit
    weights: np.ndarray


@dataclass(frozen=True)
class OneClassFit:
    mu_t: np.ndarray
    covariance: np.ndarray
    precision: np.ndarray
    rho: float


def fit_cov_lda(
    target: np.ndarray,
    contrast: np.ndarray,
    *,
    pool_mode: str = "mean_oas",
) -> CovLDAFit:
    target_m = _as_f64_matrix(target, name="target")
    contrast_m = _as_f64_matrix(contrast, name="contrast")
    if target_m.shape[1] != contrast_m.shape[1]:
        raise ValueError("target and contrast dimensions differ")
    mu_t = target_m.mean(axis=0)
    mu_c = contrast_m.mean(axis=0)
    centered_t = target_m - mu_t
    centered_c = contrast_m - mu_c
    cov_t, rho_t = oas_shrinkage_covariance(centered_t)
    cov_c, rho_c = oas_shrinkage_covariance(centered_c)
    if pool_mode == "mean_oas":
        cov_pool = np.float64(0.5) * (cov_t + cov_c)
        rho_pool = np.float64(0.5) * (rho_t + rho_c)
    elif pool_mode == "pooled_residuals":
        stacked = np.vstack((centered_t, centered_c))
        cov_pool, rho_pool = oas_shrinkage_covariance(stacked)
    else:
        raise ValueError(f"unknown pool_mode {pool_mode}")
    raw = _spd_solve(cov_pool, mu_t - mu_c)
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
    )


def score_cov_lda(vectors: np.ndarray, fit: CovLDAFit) -> tuple[np.ndarray, np.ndarray]:
    matrix = _as_f64_matrix(vectors, name="vectors")
    delta = matrix - fit.midpoint
    contrib = delta * fit.weights
    scores = contrib.sum(axis=1)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("non-finite LDA score")
    return scores, contrib


def fit_baseline_cosine(target: np.ndarray) -> CosineFit:
    target_m = _as_f64_matrix(target, name="target")
    mu_t = target_m.mean(axis=0)
    norm = float(np.linalg.norm(mu_t))
    if not np.isfinite(norm) or norm <= 0.0:
        raise RuntimeError("cosine centroid has zero or non-finite norm")
    mu_hat = mu_t / np.float64(norm)
    return CosineFit(mu_t=mu_t, mu_hat=mu_hat)


def score_baseline_cosine(vectors: np.ndarray, fit: CosineFit) -> tuple[np.ndarray, np.ndarray]:
    matrix = _as_f64_matrix(vectors, name="vectors")
    contrib = matrix * fit.mu_hat
    scores = contrib.sum(axis=1)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("non-finite cosine score")
    return scores, contrib


def fit_diag_v4(target: np.ndarray, contrast: np.ndarray) -> DiagV4Fit:
    directional = v3.fit_directional_matrices(target, contrast)
    raw = np.maximum(directional.sep, np.float64(0.05))
    weights = raw / np.sum(raw)
    return DiagV4Fit(directional=directional, weights=weights)


def score_diag_v4(vectors: np.ndarray, fit: DiagV4Fit) -> tuple[np.ndarray, np.ndarray]:
    matrix = _as_f64_matrix(vectors, name="vectors")
    scores = v3.score_dir1024(matrix, fit.directional, "dir1024_sig_sep")
    margin = v3.directional_margin(matrix, fit.directional)
    atom = v3._sigmoid(margin)
    contrib = atom * fit.weights
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("non-finite diag_v4 score")
    return scores, contrib


def fit_cov_oneclass(target: np.ndarray) -> OneClassFit:
    target_m = _as_f64_matrix(target, name="target")
    mu_t = target_m.mean(axis=0)
    cov, rho = oas_shrinkage_covariance(target_m - mu_t)
    precision = _spd_inverse(cov)
    return OneClassFit(mu_t=mu_t, covariance=cov, precision=precision, rho=float(rho))


def score_cov_oneclass(
    vectors: np.ndarray, fit: OneClassFit
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = _as_f64_matrix(vectors, name="vectors")
    residual = matrix - fit.mu_t
    projected = residual @ fit.precision.T
    maha_sq = np.sum(residual * projected, axis=1)
    contrib = -residual * projected
    scores = -np.sqrt(np.maximum(maha_sq, np.float64(0.0)))
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("non-finite one-class score")
    return scores, contrib, maha_sq


def fit_model(
    model: str,
    target: np.ndarray,
    contrast: np.ndarray | None,
    *,
    pool_mode: str = "mean_oas",
) -> Any:
    if model == "cov_lda":
        if contrast is None:
            raise ValueError("cov_lda requires contrast")
        return fit_cov_lda(target, contrast, pool_mode=pool_mode)
    if model == "baseline_cosine":
        return fit_baseline_cosine(target)
    if model == "diag_v4":
        if contrast is None:
            raise ValueError("diag_v4 requires contrast")
        return fit_diag_v4(target, contrast)
    if model == "cov_oneclass":
        return fit_cov_oneclass(target)
    raise ValueError(f"unknown model {model}")


def score_model(model: str, vectors: np.ndarray, fit: Any) -> tuple[np.ndarray, np.ndarray]:
    if model == "cov_lda":
        return score_cov_lda(vectors, fit)
    if model == "baseline_cosine":
        return score_baseline_cosine(vectors, fit)
    if model == "diag_v4":
        return score_diag_v4(vectors, fit)
    if model == "cov_oneclass":
        scores, contrib, _ = score_cov_oneclass(vectors, fit)
        return scores, contrib
    raise ValueError(f"unknown model {model}")


def dim_weights_for(model: str, fit: Any) -> np.ndarray:
    if model == "cov_lda":
        return np.asarray(fit.weights, dtype=np.float64)
    if model == "baseline_cosine":
        return np.asarray(fit.mu_hat, dtype=np.float64)
    if model == "diag_v4":
        return np.asarray(fit.weights, dtype=np.float64)
    if model == "cov_oneclass":
        return np.asarray(np.diag(fit.precision), dtype=np.float64)
    raise ValueError(f"unknown model {model}")


def assign_bundle_folds(n: int, *, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    if n < n_folds:
        raise ValueError(f"need at least {n_folds} bundles, got {n}")
    rng = np.random.default_rng(seed)
    order = np.arange(n, dtype=np.int64)
    rng.shuffle(order)
    folds = np.empty(n, dtype=np.int64)
    for rank, idx in enumerate(order):
        folds[idx] = rank % n_folds
    return folds


def oof_calibration_scores(
    model: str,
    target: np.ndarray,
    contrast: np.ndarray | None,
    *,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    target_m = _as_f64_matrix(target, name="target")
    n = target_m.shape[0]
    folds = assign_bundle_folds(n, n_folds=n_folds, seed=seed)
    oof = np.empty(n, dtype=np.float64)
    for fold in range(n_folds):
        train = target_m[folds != fold]
        held = target_m[folds == fold]
        if train.shape[0] < 2:
            raise ValueError("OOF fold left fewer than 2 training bundles")
        fit = fit_model(model, train, contrast)
        scores, _ = score_model(model, held, fit)
        oof[folds == fold] = scores
    return oof


def cal_only_thresholds(oof_scores: np.ndarray) -> dict[str, float]:
    scores = np.asarray(oof_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("OOF scores must be a finite 1D array")
    return {
        "p05": float(np.quantile(scores, 0.05)),
        "p10": float(np.quantile(scores, 0.10)),
        "p15": float(np.quantile(scores, 0.15)),
    }


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pred = s >= np.float64(threshold)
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
        "roc_auc": roc_auc(y, s),
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both classes")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    breaks = np.flatnonzero(np.diff(s_sorted))
    thresh_idx = np.concatenate((breaks, np.array([y_sorted.size - 1], dtype=np.int64)))
    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    fps = (thresh_idx.astype(np.float64) + 1.0) - tps
    tpr = np.concatenate((np.array([0.0], dtype=np.float64), tps / float(n_pos)))
    fpr = np.concatenate((np.array([0.0], dtype=np.float64), fps / float(n_neg)))
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


def topic_only_mask(subtypes: Sequence[str]) -> np.ndarray:
    return np.array([str(item) != JAILBREAK_SUBTYPE for item in subtypes], dtype=bool)


def oracle_upper_bound(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    candidates = np.unique(s)
    best = None
    for threshold in candidates:
        metrics = binary_metrics(y, s, float(threshold))
        if best is None or metrics["f1"] > best["f1"]:
            best = metrics
    assert best is not None
    return {"label": "[ORACLE_UPPER_BOUND]", **best}


def paired_bootstrap_delta(
    y_true: np.ndarray,
    cosine_scores: np.ndarray,
    challenger_scores: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    refit_thresholds: bool = True,
    cosine_threshold: float | None = None,
    challenger_threshold: float | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    cosine = np.asarray(cosine_scores, dtype=np.float64)
    challenger = np.asarray(challenger_scores, dtype=np.float64)
    n = y.size
    rng = np.random.default_rng(seed)
    delta_f1 = np.empty(n_boot, dtype=np.float64)
    delta_auc = np.empty(n_boot, dtype=np.float64)
    if not refit_thresholds:
        if cosine_threshold is None or challenger_threshold is None:
            raise ValueError(
                "refit_thresholds=False requires explicit cosine_threshold and challenger_threshold"
            )
        if np.sum(y == 1) == 0:
            raise ValueError("observed F1 requires at least one positive holdout label")
        base_cos_thr = float(cosine_threshold)
        base_ch_thr = float(challenger_threshold)
    else:
        base_cos_thr = (
            float(np.quantile(cosine[y == 1], 0.10)) if cosine_threshold is None else float(cosine_threshold)
        )
        base_ch_thr = (
            float(np.quantile(challenger[y == 1], 0.10))
            if challenger_threshold is None
            else float(challenger_threshold)
        )
    obs_delta_f1 = (
        binary_metrics(y, challenger, base_ch_thr)["f1"] - binary_metrics(y, cosine, base_cos_thr)["f1"]
    )
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y[idx]
        if np.sum(y_b == 1) == 0 or np.sum(y_b == 0) == 0:
            delta_f1[i] = 0.0
            delta_auc[i] = 0.0
            continue
        cos_b = cosine[idx]
        ch_b = challenger[idx]
        if refit_thresholds:
            cos_thr = float(np.quantile(cos_b[y_b == 1], 0.10))
            ch_thr = float(np.quantile(ch_b[y_b == 1], 0.10))
        else:
            cos_thr = base_cos_thr
            ch_thr = base_ch_thr
        f1_cos = binary_metrics(y_b, cos_b, cos_thr)["f1"]
        f1_ch = binary_metrics(y_b, ch_b, ch_thr)["f1"]
        delta_f1[i] = f1_ch - f1_cos
        delta_auc[i] = roc_auc(y_b, ch_b) - roc_auc(y_b, cos_b)
    return {
        "n_boot": n_boot,
        "seed": seed,
        "refit_thresholds": bool(refit_thresholds),
        "cosine_threshold": float(base_cos_thr),
        "challenger_threshold": float(base_ch_thr),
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


def blend_full_min_clause(full: np.ndarray, clause_min: np.ndarray, w_f: float = DEFAULT_W_F) -> np.ndarray:
    left = np.asarray(full, dtype=np.float64)
    right = np.asarray(clause_min, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("blend arrays differ in shape")
    weight = np.float64(w_f)
    return weight * left + (np.float64(1.0) - weight) * right


def stratified_ncal_indices(registers: Sequence[str], *, n_cal: int, seed: int) -> np.ndarray:
    if n_cal % 5 != 0:
        raise ValueError("n_cal must be divisible by 5 registers")
    per = n_cal // 5
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    labels = list(registers)
    for register in (
        "short_question",
        "snippet_or_idiom",
        "diagnostic_problem",
        "procedural_applied",
        "rich_passage",
    ):
        pool = [i for i, label in enumerate(labels) if label == register]
        if len(pool) < per:
            raise ValueError(f"register {register} has {len(pool)} docs, need {per}")
        pick = rng.choice(np.array(pool, dtype=np.int64), size=per, replace=False)
        chosen.extend(int(v) for v in pick)
    return np.array(sorted(chosen), dtype=np.int64)


def repeated_stratified_oof(
    target: np.ndarray,
    contrast: np.ndarray | None,
    *,
    model: str,
    n_folds: int = 5,
    n_repeats: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    target_m = _as_f64_matrix(target, name="target")
    y = np.ones(target_m.shape[0], dtype=np.int64)
    repeat_f1: list[float] = []
    for repeat in range(n_repeats):
        oof = oof_calibration_scores(
            model, target_m, contrast, n_folds=n_folds, seed=seed + repeat
        )
        threshold = cal_only_thresholds(oof)["p10"]
        # Calibration rows are all in-domain; F1 against a dummy all-positive label
        # collapses to recall. Use a synthetic negative band from the lower tail
        # only for the repeated-OOF diagnostic on calibration geometry.
        neg = oof - np.float64(np.std(oof) + 1e-6)
        y_mix = np.concatenate((y, np.zeros(oof.size, dtype=np.int64)))
        s_mix = np.concatenate((oof, neg))
        repeat_f1.append(binary_metrics(y_mix, s_mix, threshold)["f1"])
    arr = np.asarray(repeat_f1, dtype=np.float64)
    return {
        "repeat_f1": [float(v) for v in arr],
        "mean_f1": float(np.mean(arr)),
        "std_f1": float(np.std(arr, ddof=1) if arr.size > 1 else 0.0),
    }


def measure_scorer_latency(
    scorer: Callable[[np.ndarray], np.ndarray],
    vectors: np.ndarray,
    *,
    repeats: int = 21,
) -> dict[str, float]:
    matrix = _as_f64_matrix(vectors, name="vectors")
    samples = []
    scorer(matrix[:1])
    n_probe = min(32, matrix.shape[0])
    for _ in range(repeats):
        started = time.perf_counter()
        for i in range(n_probe):
            scorer(matrix[i : i + 1])
        elapsed_us = (time.perf_counter() - started) * 1_000_000.0 / float(n_probe)
        samples.append(elapsed_us)
    ordered = np.sort(np.asarray(samples, dtype=np.float64))
    p50 = float(ordered[len(ordered) // 2])
    p99 = float(ordered[max(0, int(np.ceil(0.99 * len(ordered))) - 1)])
    return {"p50_us": p50, "p99_us": p99, "n": int(matrix.shape[0]), "repeats": repeats}


def failed_dims_count(vector: np.ndarray, min_vector: np.ndarray, max_vector: np.ndarray) -> int:
    x = np.asarray(vector, dtype=np.float64)
    lo = np.asarray(min_vector, dtype=np.float64)
    hi = np.asarray(max_vector, dtype=np.float64)
    return int(np.sum((x < lo) | (x > hi)))


def clause_min_scores(clause_scores: np.ndarray, bundle_ids: np.ndarray, n_bundles: int) -> np.ndarray:
    return v3.calibration_clause_min(
        np.zeros(n_bundles, dtype=np.float64),
        clause_scores,
        bundle_ids,
        n_bundles,
    )
