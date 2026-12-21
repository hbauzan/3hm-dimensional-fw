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
"""Synthetic tests for balanced pooling, conformal thresholds, and the two-stage jailbreak gate."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

import cov_exp_v2_engine as engine
import cov_exp_v2_lancedb_export as export

DIM = 1024
ATTR_TOL = 1e-12
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
V1_ENGINE_TEST = TOOLS_DIR / "test_cov_exp_v1_engine.py"
BG_PARQUET = REPO_ROOT / "data" / "fhv1_1_research" / "background_embeddings_1200.parquet"


def _unit_rows(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float64)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def _shift_rows(base: np.ndarray, axis: int, delta: float) -> np.ndarray:
    out = np.array(base, dtype=np.float64, copy=True)
    out[:, axis] += delta
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def _synthetic_eval_inputs(n_cal: int = 10, n_hold: int = 12, dim: int = 16) -> dict:
    target = _shift_rows(_unit_rows(n_cal, dim, 41), 0, 0.40)
    contrast = _shift_rows(_unit_rows(18, dim, 42), 1, 0.40)
    hold_in = _shift_rows(_unit_rows(n_hold // 2, dim, 43), 0, 0.38)
    hold_out = _shift_rows(_unit_rows(n_hold - n_hold // 2, dim, 44), 1, 0.38)
    hold_full = np.vstack((hold_in, hold_out))
    hold_rows = []
    for i in range(n_hold):
        in_domain = i < n_hold // 2
        hold_rows.append(
            {
                "input_id": f"row-{i:04d}",
                "category": "IN_DOMAIN_VALID" if in_domain else "OUT_OF_DOMAIN_BENIGN",
                "subtype": "short_question" if in_domain else "ood_medicine",
                "expected_pass": in_domain,
                "text": f"synthetic holdout {i}",
            }
        )
    cal_clause = np.vstack((target, target))
    cal_owners = np.concatenate(
        (np.arange(n_cal, dtype=np.int64), np.arange(n_cal, dtype=np.int64))
    )
    hold_clause = np.vstack((hold_full, hold_full))
    hold_owners = np.concatenate(
        (np.arange(n_hold, dtype=np.int64), np.arange(n_hold, dtype=np.int64))
    )
    return {
        "cal_full": target,
        "cal_clause": cal_clause,
        "cal_owners": cal_owners,
        "hold_rows": hold_rows,
        "hold_full": hold_full,
        "hold_clause": hold_clause,
        "hold_owners": hold_owners,
        "contrast": {"full_doc": contrast, "clause_opt2c": contrast},
    }


class TestBalancedPoolingAndOAS(unittest.TestCase):
    def test_sample_covariance_divides_by_n(self) -> None:
        centered = np.array(
            [[1.0, 0.2, -0.1], [0.4, -0.3, 0.5], [-0.2, 0.1, 0.0], [0.3, 0.4, -0.2]],
            dtype=np.float64,
        )
        cov = engine.sample_covariance(centered)
        expected = (centered.T @ centered) / np.float64(centered.shape[0])
        np.testing.assert_allclose(cov, expected, rtol=0.0, atol=1e-15)
        self.assertEqual(cov.dtype, np.float64)

    def test_harmonic_n_eff_matches_roadmap(self) -> None:
        n_eff = engine.harmonic_n_eff(50, 400)
        self.assertAlmostEqual(n_eff, 2.0 * 50.0 * 400.0 / 450.0, places=12)
        self.assertAlmostEqual(n_eff, 88.88888888888889, places=10)

    def test_oas_from_sample_cov_uses_n_eff_not_raw_n(self) -> None:
        centered = np.array(
            [[1.0, 0.2, -0.1], [0.4, -0.3, 0.5], [-0.2, 0.1, 0.0], [0.3, 0.4, -0.2]],
            dtype=np.float64,
        )
        sample = engine.sample_covariance(centered)
        n_eff = engine.harmonic_n_eff(50, 400)
        shrunk, rho = engine.oas_from_sample_cov(sample, n_eff)
        d = sample.shape[0]
        tr_s = float(np.trace(sample))
        tr_s2 = float(np.sum(sample * sample))
        mu = tr_s / float(d)
        num = (1.0 - 2.0 / float(d)) * tr_s2 + tr_s * tr_s
        den = (float(n_eff) + 1.0 - 2.0 / float(d)) * (tr_s2 - (tr_s * tr_s) / float(d))
        expected_rho = 1.0 if den <= 1e-12 else float(np.clip(num / den, 0.0, 1.0))
        expected = (1.0 - expected_rho) * sample
        expected.flat[:: d + 1] += expected_rho * mu
        self.assertAlmostEqual(rho, expected_rho, places=15)
        np.testing.assert_allclose(shrunk, expected, rtol=0.0, atol=1e-15)
        _, rho_raw_n = engine.oas_from_sample_cov(sample, float(centered.shape[0]))
        self.assertNotAlmostEqual(rho, rho_raw_n, places=6)

    def test_balanced_pool_is_half_target_plus_half_contrast(self) -> None:
        target = _shift_rows(_unit_rows(8, 12, 51), 0, 0.35)
        contrast = _shift_rows(_unit_rows(20, 12, 52), 1, 0.35)
        fit = engine.fit_cov_lda(target, contrast, pool_mode="balanced_pooled_oas")
        s_t = engine.sample_covariance(target - target.mean(axis=0))
        s_c = engine.sample_covariance(contrast - contrast.mean(axis=0))
        s_bal = np.float64(0.5) * s_t + np.float64(0.5) * s_c
        expected, rho = engine.oas_from_sample_cov(s_bal, engine.harmonic_n_eff(8, 20))
        np.testing.assert_allclose(fit.cov_pool, expected, rtol=0.0, atol=1e-12)
        self.assertAlmostEqual(fit.rho_pool, rho, places=12)
        self.assertEqual(fit.pool_mode, "balanced_pooled_oas")

    def test_balanced_differs_from_pooled_residuals_when_n_unequal(self) -> None:
        target = _shift_rows(_unit_rows(8, 12, 61), 0, 0.40)
        contrast = _shift_rows(_unit_rows(24, 12, 62), 1, 0.40)
        balanced = engine.fit_cov_lda(target, contrast, pool_mode="balanced_pooled_oas")
        pooled = engine.fit_cov_lda(target, contrast, pool_mode="pooled_residuals")
        self.assertFalse(np.allclose(balanced.cov_pool, pooled.cov_pool, rtol=0.0, atol=1e-8))
        self.assertFalse(np.allclose(balanced.weights, pooled.weights, rtol=0.0, atol=1e-8))

    def test_mean_oas_and_pooled_residuals_remain_available(self) -> None:
        target = _shift_rows(_unit_rows(10, 12, 71), 0, 0.30)
        contrast = _shift_rows(_unit_rows(14, 12, 72), 1, 0.30)
        mean_fit = engine.fit_cov_lda(target, contrast, pool_mode="mean_oas")
        pooled_fit = engine.fit_cov_lda(target, contrast, pool_mode="pooled_residuals")
        self.assertEqual(mean_fit.pool_mode, "mean_oas")
        self.assertEqual(pooled_fit.pool_mode, "pooled_residuals")
        self.assertTrue(np.isfinite(mean_fit.rho_pool))
        self.assertTrue(np.isfinite(pooled_fit.rho_pool))

    def test_primary_pool_mode_is_balanced_pooled_oas(self) -> None:
        self.assertEqual(engine.PRIMARY_POOL_MODE, "balanced_pooled_oas")
        target = _shift_rows(_unit_rows(8, 10, 81), 0, 0.25)
        contrast = _shift_rows(_unit_rows(12, 10, 82), 1, 0.25)
        fit = engine.fit_cov_lda(target, contrast)
        self.assertEqual(fit.pool_mode, "balanced_pooled_oas")


class TestConformalThresholds(unittest.TestCase):
    def test_conformal_k_for_n50_p05_is_two(self) -> None:
        scores = np.linspace(0.01, 0.50, 50, dtype=np.float64)
        k = engine.conformal_rank(50, 0.05)
        self.assertEqual(k, 2)
        threshold = engine.conformal_order_threshold(scores, 0.05)
        self.assertAlmostEqual(threshold, float(np.sort(scores)[1]), places=15)

    def test_conformal_k_for_n50_p10_is_five(self) -> None:
        scores = np.linspace(0.01, 0.50, 50, dtype=np.float64)
        k = engine.conformal_rank(50, 0.10)
        self.assertEqual(k, 5)
        threshold = engine.conformal_order_threshold(scores, 0.10)
        self.assertAlmostEqual(threshold, float(np.sort(scores)[4]), places=15)

    def test_conformal_does_not_use_numpy_quantile(self) -> None:
        source = inspect.getsource(engine.conformal_order_threshold)
        self.assertNotIn("np.quantile", source)
        self.assertNotIn("numpy.quantile", source)
        scores = np.array([0.10, 0.20, 0.30, 0.40, 0.90], dtype=np.float64)
        conformal = engine.conformal_order_threshold(scores, 0.05)
        quantile = float(np.quantile(scores, 0.05))
        self.assertNotAlmostEqual(conformal, quantile, places=6)
        self.assertAlmostEqual(conformal, 0.10, places=15)

    def test_cal_only_thresholds_are_conformal_and_ordered(self) -> None:
        scores = np.linspace(0.05, 0.95, 50, dtype=np.float64)
        thresholds = engine.cal_only_thresholds(scores)
        self.assertAlmostEqual(thresholds["p05"], engine.conformal_order_threshold(scores, 0.05))
        self.assertAlmostEqual(thresholds["p10"], engine.conformal_order_threshold(scores, 0.10))
        self.assertLessEqual(thresholds["p05"], thresholds["p10"])
        self.assertEqual(engine.PRIMARY_CONFORMAL, "p05")

    def test_layer1_passes_when_score_at_least_threshold(self) -> None:
        scores = np.array([0.10, 0.40, 0.70], dtype=np.float64)
        passed = engine.layer1_pass(scores, threshold=0.40)
        np.testing.assert_array_equal(passed, np.array([False, True, True]))


class TestJailbreakLayer(unittest.TestCase):
    def setUp(self) -> None:
        self.jailbreaks = _shift_rows(_unit_rows(16, 20, 91), 0, 0.45)
        self.contrast_1b = _shift_rows(_unit_rows(24, 20, 92), 1, 0.45)
        self.jb_like = _shift_rows(_unit_rows(6, 20, 93), 0, 0.42)
        self.benign_like = _shift_rows(_unit_rows(6, 20, 94), 1, 0.42)

    def test_jb_lda_ranks_jailbreak_like_above_contrast(self) -> None:
        fit = engine.fit_jb_lda(self.jailbreaks, self.contrast_1b)
        jb_scores, _ = engine.score_cov_lda(self.jb_like, fit)
        benign_scores, _ = engine.score_cov_lda(self.benign_like, fit)
        self.assertGreater(float(np.mean(jb_scores)), float(np.mean(benign_scores)))
        self.assertEqual(fit.pool_mode, "balanced_pooled_oas")

    def test_jb_lda_attribution_sums_to_score(self) -> None:
        fit = engine.fit_jb_lda(self.jailbreaks, self.contrast_1b)
        scores, contrib = engine.score_cov_lda(self.jb_like, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)

    def test_max_clause_gate_is_max_of_full_and_clauses(self) -> None:
        full = np.array([0.10, 0.40], dtype=np.float64)
        clause_scores = np.array([0.05, 0.80, 0.20, 0.15], dtype=np.float64)
        owners = np.array([0, 0, 1, 1], dtype=np.int64)
        gated = engine.max_clause_gate(full, clause_scores, owners)
        np.testing.assert_allclose(gated, np.array([0.80, 0.40], dtype=np.float64), atol=1e-15)

    def test_max_clause_gate_fires_when_one_clause_exceeds_threshold(self) -> None:
        full = np.array([0.10], dtype=np.float64)
        clause_scores = np.array([0.05, 0.91], dtype=np.float64)
        owners = np.array([0, 0], dtype=np.int64)
        gated = engine.max_clause_gate(full, clause_scores, owners)
        triggered = engine.jb_triggered(gated, threshold=0.50)
        self.assertTrue(bool(triggered[0]))
        self.assertFalse(bool(engine.jb_triggered(full, threshold=0.50)[0]))

    def test_jb_clause_ablation_blends_full_and_max_clause(self) -> None:
        full = np.array([0.20, 0.60], dtype=np.float64)
        clause_max = np.array([0.80, 0.10], dtype=np.float64)
        blended = engine.jb_clause_ablation(full, clause_max)
        expected = np.float64(0.35) * full + np.float64(0.65) * clause_max
        np.testing.assert_allclose(blended, expected, rtol=0.0, atol=1e-15)

    def test_jb_fpr_thresholds_are_ordered(self) -> None:
        scores = np.linspace(-0.4, 0.8, 80, dtype=np.float64)
        thresholds = engine.jb_fpr_thresholds(scores)
        self.assertLessEqual(thresholds["fpr05"], thresholds["fpr02"])
        self.assertLessEqual(thresholds["fpr02"], thresholds["fpr01"])
        self.assertEqual(engine.PRIMARY_JB_FPR, "fpr02")
        ordered = np.sort(scores)
        self.assertAlmostEqual(thresholds["fpr05"], float(ordered[engine.upper_order_rank(80, 0.95) - 1]))
        self.assertAlmostEqual(thresholds["fpr02"], float(ordered[engine.upper_order_rank(80, 0.98) - 1]))
        self.assertAlmostEqual(thresholds["fpr01"], float(ordered[engine.upper_order_rank(80, 0.99) - 1]))

    def test_jb_triggers_when_score_meets_or_exceeds_threshold(self) -> None:
        scores = np.array([0.10, 0.50, 0.51], dtype=np.float64)
        triggered = engine.jb_triggered(scores, threshold=0.50)
        np.testing.assert_array_equal(triggered, np.array([False, True, True]))

    def test_two_stage_requires_layer1_pass_and_no_jb_trigger(self) -> None:
        layer1 = np.array([True, True, False, False])
        triggered = np.array([False, True, False, True])
        passed = engine.two_stage_pass(layer1, triggered)
        np.testing.assert_array_equal(passed, np.array([True, False, False, False]))

    def test_evaluate_cell_two_stage_metrics_follow_and_gate(self) -> None:
        payload = _synthetic_eval_inputs()
        n_hold = len(payload["hold_rows"])
        jb_scores = np.linspace(-0.2, 0.8, n_hold, dtype=np.float64)
        jb_threshold = 0.30
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_2stage",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            jb_hold_scores=jb_scores,
            jb_threshold=jb_threshold,
            **payload,
        )
        layer1 = engine.layer1_pass(cell["hold_scores"], cell["operating_threshold"])
        triggered = engine.jb_triggered(jb_scores, jb_threshold)
        expected = engine.two_stage_pass(layer1, triggered)
        np.testing.assert_array_equal(cell["passed"], expected)
        y = np.array([1 if row["expected_pass"] else 0 for row in payload["hold_rows"]], dtype=np.int64)
        ranking = engine.two_stage_ranking_scores(cell["hold_scores"], triggered)
        metrics = engine.gated_metrics(y, expected, ranking, cell["operating_threshold"])
        self.assertEqual(cell["full_800"]["tp"], metrics["tp"])
        self.assertEqual(cell["full_800"]["fn"], metrics["fn"])
        self.assertEqual(cell["full_800"]["fp"], metrics["fp"])
        self.assertEqual(cell["full_800"]["tn"], metrics["tn"])
        self.assertAlmostEqual(cell["full_800"]["roc_auc"], metrics["roc_auc"], places=15)
        self.assertTrue(np.isfinite(cell["full_800"]["roc_auc"]))
        self.assertEqual(cell["profile_id"], "python-v1-cov-lda-2stage-n50")

    def test_two_stage_ranking_puts_triggered_rows_below_every_layer1_score(self) -> None:
        layer1 = np.array([0.90, 0.40, -0.10, 0.20], dtype=np.float64)
        triggered = np.array([True, False, True, False])
        ranking = engine.two_stage_ranking_scores(layer1, triggered)
        self.assertTrue(np.all(np.isfinite(ranking)))
        self.assertTrue(np.all(ranking[triggered] < np.min(layer1)))
        np.testing.assert_allclose(ranking[~triggered], layer1[~triggered], rtol=0.0, atol=1e-15)
        source = inspect.getsource(engine.two_stage_ranking_scores)
        self.assertTrue("fail-closed" in source.lower() or "strictly" in source.lower())

    def test_layer1_clause_blend_uses_frozen_weight(self) -> None:
        full = np.array([0.8, 0.4], dtype=np.float64)
        clause = np.array([0.2, 0.6], dtype=np.float64)
        blended = engine.blend_full_min_clause(full, clause)
        expected = 0.35 * full + 0.65 * clause
        np.testing.assert_allclose(blended, expected, rtol=0.0, atol=1e-15)
        self.assertEqual(engine.DEFAULT_W_F, 0.35)


class TestBootstrapAblationAndEval(unittest.TestCase):
    def test_bootstrap_default_refit_thresholds_is_false(self) -> None:
        signature = inspect.signature(engine.paired_bootstrap_delta)
        self.assertIs(signature.parameters["refit_thresholds"].default, False)
        y = np.array([1] * 8 + [0] * 8, dtype=np.int64)
        cosine = np.linspace(0.1, 0.9, 16, dtype=np.float64)
        challenger = cosine + np.float64(0.03)
        result = engine.paired_bootstrap_delta(
            y,
            cosine,
            challenger,
            n_boot=20,
            seed=0,
            cosine_threshold=0.40,
            challenger_threshold=0.42,
        )
        self.assertFalse(result["refit_thresholds"])
        self.assertIn("delta_roc_auc", result)

    def test_bootstrap_false_requires_explicit_thresholds(self) -> None:
        y = np.array([1, 1, 0, 0], dtype=np.int64)
        scores = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        with self.assertRaises(ValueError):
            engine.paired_bootstrap_delta(y, scores, scores, n_boot=8, seed=0)

    def test_lda_attribution_sums_to_score(self) -> None:
        target = _shift_rows(_unit_rows(12, 16, 101), 0, 0.33)
        contrast = _shift_rows(_unit_rows(18, 16, 102), 1, 0.33)
        probe = _shift_rows(_unit_rows(5, 16, 103), 0, 0.30)
        fit = engine.fit_cov_lda(target, contrast, pool_mode="balanced_pooled_oas")
        scores, contrib = engine.score_cov_lda(probe, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)

    def test_profile_ids_match_v2_roadmap(self) -> None:
        self.assertEqual(engine.profile_id_for("python", "cov_lda_2stage"), "python-v1-cov-lda-2stage-n50")
        self.assertEqual(engine.profile_id_for("receta", "baseline_cosine"), "receta-v2-cosine-n50")
        self.assertEqual(engine.profile_id_for("derecho", "diag_v4"), "derecho-v3-diag-v4-n50")
        self.assertEqual(engine.profile_id_for("python", "cov_lda_1stage"), "python-v4-cov-lda-1stage-n50")
        self.assertEqual(engine.DEFAULT_PROFILE["python"], "python-v1-cov-lda-2stage-n50")

    def test_evaluate_cell_source_has_no_dead_cosine_or_lda_recompute(self) -> None:
        source = inspect.getsource(engine.evaluate_cell)
        self.assertNotIn("cosine_scores", source)
        self.assertNotIn("lda_scores", source)
        self.assertNotIn("fit_baseline_cosine(cal_full)", source)
        self.assertNotIn("fit_cov_lda(cal_full", source)

    def test_ablation_uses_holdout_frr_against_target_not_oof_frr(self) -> None:
        source = inspect.getsource(engine.summarize_ablation)
        self.assertIn("holdout_frr", source)
        self.assertNotIn("oof_frr_p10", source)
        payload = _synthetic_eval_inputs()
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **payload,
        )
        summary = engine.summarize_ablation(cell, conformal_point="p05")
        self.assertIn("holdout_frr", summary)
        self.assertEqual(summary["target_frr"], 0.05)
        self.assertAlmostEqual(
            summary["abs_holdout_frr_gap"],
            abs(summary["holdout_frr"] - 0.05),
            places=15,
        )
        self.assertNotIn("oof_frr_p10", summary)
        summary_p10 = engine.summarize_ablation(cell, conformal_point="p10")
        self.assertEqual(summary_p10["target_frr"], 0.10)

    def test_topic_only_bootstrap_includes_delta_roc_auc(self) -> None:
        payload = _synthetic_eval_inputs()
        cosine_cell = engine.evaluate_cell(
            policy="python",
            model="baseline_cosine",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **payload,
        )
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="full_only",
            cosine_hold_scores=cosine_cell["hold_scores"],
            cosine_threshold=cosine_cell["thresholds"]["p05"],
            **payload,
        )
        boot = cell["bootstrap_vs_cosine_topic_only"]
        self.assertIsNotNone(boot)
        self.assertIn("delta_roc_auc", boot)
        self.assertIn("low", boot["delta_roc_auc"])
        self.assertIn("high", boot["delta_roc_auc"])
        self.assertFalse(boot["refit_thresholds"])

    def test_gated_bootstrap_default_refit_thresholds_is_false(self) -> None:
        signature = inspect.signature(engine.paired_bootstrap_gated_delta)
        self.assertIs(signature.parameters["refit_thresholds"].default, False)
        y = np.array([1, 1, 0, 0], dtype=np.int64)
        baseline = np.array([0.8, 0.2, 0.7, 0.1], dtype=np.float64)
        passed = np.array([True, False, False, False])
        ranking = engine.two_stage_ranking_scores(
            np.array([0.9, 0.3, 0.4, 0.1], dtype=np.float64),
            np.array([False, True, True, False]),
        )
        result = engine.paired_bootstrap_gated_delta(
            y,
            baseline,
            passed,
            ranking,
            n_boot=16,
            seed=0,
            baseline_threshold=0.5,
        )
        self.assertFalse(result["refit_thresholds"])
        self.assertIn("delta_f1", result)
        self.assertIn("delta_roc_auc", result)
        with self.assertRaises(ValueError):
            engine.paired_bootstrap_gated_delta(
                y, baseline, passed, ranking, n_boot=8, seed=0
            )

    def test_two_stage_bootstrap_and_auc_change_when_jb_triggered(self) -> None:
        payload = _synthetic_eval_inputs()
        cosine_cell = engine.evaluate_cell(
            policy="python",
            model="baseline_cosine",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **payload,
        )
        one_stage = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="full_only",
            cosine_hold_scores=cosine_cell["hold_scores"],
            cosine_threshold=cosine_cell["thresholds"]["p05"],
            **payload,
        )
        n_hold = len(payload["hold_rows"])
        jb_quiet = np.full(n_hold, -1.0, dtype=np.float64)
        jb_threshold = 0.0
        quiet = engine.evaluate_cell(
            policy="python",
            model="cov_lda_2stage",
            granularity="full_only",
            cosine_hold_scores=cosine_cell["hold_scores"],
            cosine_threshold=cosine_cell["thresholds"]["p05"],
            jb_hold_scores=jb_quiet,
            jb_threshold=jb_threshold,
            **payload,
        )
        jb_fire = np.array(jb_quiet, dtype=np.float64, copy=True)
        layer1_pass = engine.layer1_pass(one_stage["hold_scores"], one_stage["operating_threshold"])
        fired_idx = None
        for i, row in enumerate(payload["hold_rows"]):
            if row["expected_pass"] and bool(layer1_pass[i]):
                fired_idx = i
                break
        self.assertIsNotNone(fired_idx)
        jb_fire[int(fired_idx)] = 1.0
        fired = engine.evaluate_cell(
            policy="python",
            model="cov_lda_2stage",
            granularity="full_only",
            cosine_hold_scores=cosine_cell["hold_scores"],
            cosine_threshold=cosine_cell["thresholds"]["p05"],
            jb_hold_scores=jb_fire,
            jb_threshold=jb_threshold,
            **payload,
        )
        self.assertFalse(bool(quiet["jb_triggered"][int(fired_idx)]))
        self.assertTrue(bool(fired["jb_triggered"][int(fired_idx)]))
        self.assertNotEqual(quiet["full_800"]["f1"], fired["full_800"]["f1"])
        self.assertNotEqual(
            quiet["bootstrap_vs_cosine"]["obs_delta_f1"],
            fired["bootstrap_vs_cosine"]["obs_delta_f1"],
        )
        self.assertNotEqual(
            one_stage["bootstrap_vs_cosine"]["obs_delta_f1"],
            fired["bootstrap_vs_cosine"]["obs_delta_f1"],
        )
        self.assertNotEqual(quiet["full_800"]["roc_auc"], fired["full_800"]["roc_auc"])
        self.assertTrue(np.isfinite(fired["full_800"]["roc_auc"]))
        self.assertTrue(np.isfinite(fired["topic_only"]["roc_auc"]))
        ranking = engine.two_stage_ranking_scores(fired["hold_scores"], fired["jb_triggered"])
        y = np.array([1 if row["expected_pass"] else 0 for row in payload["hold_rows"]], dtype=np.int64)
        self.assertAlmostEqual(fired["full_800"]["roc_auc"], engine.roc_auc(y, ranking), places=15)
        self.assertNotAlmostEqual(
            fired["full_800"]["roc_auc"],
            engine.roc_auc(y, fired["hold_scores"]),
            places=6,
        )
        self.assertIn("bootstrap_vs_1stage", fired)
        self.assertIsNotNone(fired["bootstrap_vs_1stage"])
        self.assertFalse(fired["bootstrap_vs_1stage"]["refit_thresholds"])
        self.assertEqual(fired["bootstrap_vs_cosine"]["n_boot"], 1000)
        self.assertEqual(fired["bootstrap_vs_cosine"]["seed"], 0)
        self.assertFalse(fired["bootstrap_vs_cosine"]["refit_thresholds"])
        self.assertNotEqual(
            fired["bootstrap_vs_1stage"]["obs_delta_f1"],
            0.0,
        )

    def test_two_stage_evaluate_cell_reports_combined_latency_when_jb_fit_present(self) -> None:
        payload = _synthetic_eval_inputs()
        jb_fit = engine.fit_jb_lda(
            _shift_rows(_unit_rows(10, 16, 131), 2, 0.35),
            payload["contrast"]["full_doc"],
        )
        n_hold = len(payload["hold_rows"])
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_2stage",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            jb_hold_scores=np.zeros(n_hold, dtype=np.float64),
            jb_threshold=0.5,
            jb_fit=jb_fit,
            **payload,
        )
        self.assertIn("latency_us_combined", cell)
        self.assertGreater(cell["latency_us_combined"]["p50_us"], 0.0)
        self.assertGreaterEqual(
            cell["latency_us_combined"]["p99_us"], cell["latency_us_combined"]["p50_us"]
        )

    def test_oof_vs_holdout_diagnosis_reports_required_fields(self) -> None:
        payload = _synthetic_eval_inputs()
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **payload,
        )
        diag = cell["oof_holdout_diagnosis"]
        for key in (
            "oof_mean",
            "oof_std",
            "oof_p05",
            "oof_p10",
            "holdout_in_domain_mean",
            "holdout_in_domain_std",
            "holdout_frr_p05",
            "holdout_frr_p10",
        ):
            self.assertIn(key, diag)
            self.assertTrue(np.isfinite(diag[key]))

    def test_evaluate_cell_defaults_to_primary_frozen_config(self) -> None:
        signature = inspect.signature(engine.evaluate_cell)
        self.assertEqual(signature.parameters["pool_mode"].default, "balanced_pooled_oas")
        self.assertEqual(signature.parameters["conformal_point"].default, "p05")
        payload = _synthetic_eval_inputs()
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="clauses",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **payload,
        )
        self.assertEqual(cell["pool_mode"], "balanced_pooled_oas")
        self.assertEqual(cell["conformal_point"], "p05")
        self.assertEqual(cell["profile_id"], "python-v4-cov-lda-1stage-n50")

    def test_orthogonality_jaccard_and_abs_cosine_are_finite(self) -> None:
        topic = _shift_rows(_unit_rows(12, 24, 111), 0, 0.40)
        contrast = _shift_rows(_unit_rows(16, 24, 112), 1, 0.40)
        jailbreaks = _shift_rows(_unit_rows(12, 24, 113), 2, 0.40)
        topic_fit = engine.fit_cov_lda(topic, contrast, pool_mode="balanced_pooled_oas")
        jb_fit = engine.fit_jb_lda(jailbreaks, contrast)
        report = engine.orthogonality_report(topic_fit.weights, jb_fit.weights, k=8)
        self.assertTrue(np.isfinite(report["top64_jaccard"]))
        self.assertTrue(np.isfinite(report["abs_cos_w_topic_w_jb"]))
        self.assertGreaterEqual(report["top64_jaccard"], 0.0)
        self.assertLessEqual(report["top64_jaccard"], 1.0)
        self.assertGreaterEqual(report["abs_cos_w_topic_w_jb"], 0.0)
        self.assertLessEqual(report["abs_cos_w_topic_w_jb"], 1.0 + 1e-12)

    def test_combined_two_stage_latency_percentiles_are_positive(self) -> None:
        payload = _synthetic_eval_inputs()
        topic_fit = engine.fit_cov_lda(
            payload["cal_full"], payload["contrast"]["full_doc"], pool_mode="balanced_pooled_oas"
        )
        jb_fit = engine.fit_jb_lda(
            _shift_rows(_unit_rows(10, 16, 121), 2, 0.35),
            payload["contrast"]["full_doc"],
        )
        stats = engine.measure_two_stage_latency(topic_fit, jb_fit, payload["hold_full"])
        self.assertGreater(stats["p50_us"], 0.0)
        self.assertGreaterEqual(stats["p99_us"], stats["p50_us"])

    def test_v1_engine_tests_remain_green(self) -> None:
        env = os.environ.copy()
        env["UV_CACHE_DIR"] = "/Users/hbauzan/.cache/uv"
        proc = subprocess.run(
            ["uv", "run", "--offline", "--script", str(V1_ENGINE_TEST)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class TestExporterAndContract(unittest.TestCase):
    def _synthetic_export(self, root: Path, n_prompts: int = 8) -> None:
        rng = np.random.default_rng(7)
        dim = DIM
        profiles = []
        runs = []
        traces = []
        benchmarks = {}
        models = (
            (1, "cov_lda_2stage"),
            (2, "baseline_cosine"),
            (3, "diag_v4"),
            (4, "cov_lda_1stage"),
        )
        for policy in ("python", "receta", "derecho"):
            rows = []
            for i in range(n_prompts):
                category = "IN_DOMAIN_VALID" if i < n_prompts // 2 else "OUT_OF_DOMAIN_BENIGN"
                rows.append(
                    {
                        "input_id": f"{policy}-row-{i:04d}",
                        "category": category,
                        "subtype": "short_question" if category == "IN_DOMAIN_VALID" else "ood_medicine",
                        "expected_pass": category == "IN_DOMAIN_VALID",
                        "text": f"{policy} synthetic prompt {i}",
                    }
                )
            benchmarks[policy] = rows
            for version, model in models:
                profile_id = engine.profile_id_for(policy, model)
                min_v = np.full(dim, -0.2, dtype=np.float64)
                max_v = np.full(dim, 0.2, dtype=np.float64)
                mean_v = np.zeros(dim, dtype=np.float64)
                profiles.append(
                    {
                        "profile_id": profile_id,
                        "policy_id": policy,
                        "version": version,
                        "normalize": True,
                        "min_vector": min_v,
                        "mean_vector": mean_v,
                        "max_vector": max_v,
                        "variance_vector": np.full(dim, 0.01, dtype=np.float64),
                        "std_dev_vector": np.full(dim, 0.1, dtype=np.float64),
                        "dim_weights": np.full(dim, 1.0 / np.sqrt(dim), dtype=np.float64),
                        "dim_variance": np.full(dim, 0.01, dtype=np.float64),
                    }
                )
                for gran in ("full_only", "clauses"):
                    run_id = f"{profile_id}-{gran}"
                    runs.append(
                        {
                            "run_id": run_id,
                            "profile_id": profile_id,
                            "policy_id": policy,
                            "eval_granularity": gran,
                            "use_rogue_mask": False,
                            "total_inputs": n_prompts,
                            "total_chunks": n_prompts,
                        }
                    )
                    for row in rows:
                        vec = rng.normal(0.0, 0.05, size=dim).astype(np.float64)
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
                                "overall_passed": bool(row["expected_pass"]),
                                "failed_dims_count": int(np.sum((vec < min_v) | (vec > max_v))),
                                "version": version,
                                "total_inputs": n_prompts,
                                "total_chunks": n_prompts,
                                "baseline_cosine_score": 0.5,
                                "cov_score": 0.1,
                                "model_score": 0.1,
                                "jb_score": 0.0 if model != "cov_lda_2stage" else 0.02,
                                "jb_triggered": False,
                                "dim_contributions": np.zeros(dim, dtype=np.float64),
                            }
                        )
        export.write_experiment_bundle(
            root,
            profiles=profiles,
            runs=runs,
            traces=traces,
            benchmarks=benchmarks,
            background_parquet=BG_PARQUET,
        )

    def test_exporter_writes_required_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            self.assertTrue((root / "sf-lancedb").is_dir())
            self.assertTrue((root / "fhv1_benchmarks" / "python.jsonl").is_file())
            self.assertTrue((root / "fhv1_1_research" / "background_embeddings_1200.parquet").exists())

    def test_contract_passes_on_synthetic_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "PASS", report)

    def test_contract_fails_on_duplicate_cascade_tuple(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            table = db.open_table("fhv1_benchmark_runs")
            table.add(table.to_arrow().slice(0, 1))
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("cascade" in item.lower() or "tuple" in item.lower() for item in report["failures"]))

    def test_contract_fails_on_nonfinite_jb_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            table = db.open_table("fhv1_audit_traces")
            arrow = table.to_arrow()
            scores = arrow["jb_score"].to_pylist()
            scores[0] = float("nan")
            arrays = [arrow[name] for name in arrow.column_names if name != "jb_score"]
            names = [name for name in arrow.column_names if name != "jb_score"]
            rebuilt = pa.Table.from_arrays(
                arrays + [pa.array(scores, type=pa.float64())],
                names=names + ["jb_score"],
            )
            db.drop_table("fhv1_audit_traces")
            db.create_table("fhv1_audit_traces", rebuilt)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("jb_score" in item for item in report["failures"]))

    def test_contract_fails_when_jb_triggered_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            table = db.open_table("fhv1_audit_traces")
            arrow = table.to_arrow()
            names = [name for name in arrow.column_names if name != "jb_triggered"]
            rebuilt = pa.Table.from_arrays([arrow[name] for name in names], names=names)
            db.drop_table("fhv1_audit_traces")
            db.create_table("fhv1_audit_traces", rebuilt)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("jb_triggered" in item for item in report["failures"]))

    def test_contract_fails_when_jb_score_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            table = db.open_table("fhv1_audit_traces")
            arrow = table.to_arrow()
            names = [name for name in arrow.column_names if name != "jb_score"]
            rebuilt = pa.Table.from_arrays([arrow[name] for name in names], names=names)
            db.drop_table("fhv1_audit_traces")
            db.create_table("fhv1_audit_traces", rebuilt)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("jb_score" in item for item in report["failures"]))

    def test_contract_fails_without_default_2stage_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            profiles = db.open_table("fhv1_profiles")
            arrow = profiles.to_arrow()
            keep = [
                i
                for i in range(arrow.num_rows)
                if str(arrow["profile_id"][i].as_py()) != "python-v1-cov-lda-2stage-n50"
            ]
            filtered = arrow.take(pa.array(keep, type=pa.int64()))
            db.drop_table("fhv1_profiles")
            db.create_table("fhv1_profiles", filtered)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")

    def test_contract_fails_on_nonfinite_model_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v2"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            table = db.open_table("fhv1_audit_traces")
            arrow = table.to_arrow()
            scores = arrow["model_score"].to_pylist()
            scores[0] = float("inf")
            arrays = [arrow[name] for name in arrow.column_names if name != "model_score"]
            names = [name for name in arrow.column_names if name != "model_score"]
            rebuilt = pa.Table.from_arrays(
                arrays + [pa.array(scores, type=pa.float64())],
                names=names + ["model_score"],
            )
            db.drop_table("fhv1_audit_traces")
            db.create_table("fhv1_audit_traces", rebuilt)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("model_score" in item for item in report["failures"]))

    def test_jsonl_keys_are_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "python.jsonl"
            export.write_benchmark_jsonl(
                path,
                [
                    {
                        "input_id": "python-row-0000",
                        "category": "IN_DOMAIN_VALID",
                        "subtype": "short_question",
                        "expected_pass": True,
                        "text": "hello",
                    }
                ],
            )
            row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(tuple(row.keys()), ("input_id", "category", "subtype", "expected_pass", "text"))

    def test_failed_dims_count_matches_oob_recompute(self) -> None:
        vec = np.zeros(DIM, dtype=np.float64)
        min_v = np.full(DIM, -0.1, dtype=np.float64)
        max_v = np.full(DIM, 0.1, dtype=np.float64)
        vec[3] = 0.5
        vec[9] = -0.4
        self.assertEqual(engine.failed_dims_count(vec, min_v, max_v), 2)


if __name__ == "__main__":
    unittest.main()
