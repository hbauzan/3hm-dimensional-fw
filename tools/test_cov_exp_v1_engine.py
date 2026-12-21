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
"""Synthetic tests for OAS covariance scorers, metrics, and the signal-lab exporter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

import cov_exp_v1_engine as engine
import cov_exp_v1_lancedb_export as export
import cov_exp_v1_run as runner
import fhv1_1_replay_v3 as v3

DIM = 1024
ATTR_TOL = 1e-12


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


class TestOAS(unittest.TestCase):
    def test_oas_rejects_too_few_rows(self) -> None:
        with self.assertRaises(ValueError):
            engine.oas_shrinkage_covariance(np.zeros((1, 8), dtype=np.float64))

    def test_oas_matches_roadmap_formula_on_tiny_matrix(self) -> None:
        centered = np.array(
            [[1.0, 0.2, -0.1], [0.4, -0.3, 0.5], [-0.2, 0.1, 0.0], [0.3, 0.4, -0.2]],
            dtype=np.float64,
        )
        shrunk, rho = engine.oas_shrinkage_covariance(centered)
        n, d = centered.shape
        sample = (centered.T @ centered) / np.float64(n)
        tr_s = float(np.trace(sample))
        tr_s2 = float(np.sum(sample * sample))
        mu = tr_s / float(d)
        num = (1.0 - 2.0 / float(d)) * tr_s2 + tr_s * tr_s
        den = (float(n) + 1.0 - 2.0 / float(d)) * (tr_s2 - (tr_s * tr_s) / float(d))
        expected_rho = 1.0 if den <= 1e-12 else float(np.clip(num / den, 0.0, 1.0))
        expected = (1.0 - expected_rho) * sample
        expected.flat[:: d + 1] += expected_rho * mu
        self.assertAlmostEqual(rho, expected_rho, places=15)
        np.testing.assert_allclose(shrunk, expected, rtol=0.0, atol=1e-15)

    def test_oas_is_symmetric(self) -> None:
        centered = _unit_rows(12, 16, 1)
        centered = centered - centered.mean(axis=0)
        shrunk, _ = engine.oas_shrinkage_covariance(centered)
        np.testing.assert_allclose(shrunk, shrunk.T, rtol=0.0, atol=1e-15)

    def test_oas_is_spd(self) -> None:
        centered = _unit_rows(20, 16, 2)
        centered = centered - centered.mean(axis=0)
        shrunk, _ = engine.oas_shrinkage_covariance(centered)
        eig = np.linalg.eigvalsh(shrunk)
        self.assertTrue(np.all(eig > 0.0))

    def test_oas_rho_in_unit_interval(self) -> None:
        centered = _unit_rows(10, 32, 3)
        centered = centered - centered.mean(axis=0)
        _, rho = engine.oas_shrinkage_covariance(centered)
        self.assertGreaterEqual(rho, 0.0)
        self.assertLessEqual(rho, 1.0)

    def test_oas_outputs_are_finite(self) -> None:
        centered = _unit_rows(8, 24, 4)
        centered = centered - centered.mean(axis=0)
        shrunk, rho = engine.oas_shrinkage_covariance(centered)
        self.assertTrue(np.isfinite(rho))
        self.assertTrue(np.all(np.isfinite(shrunk)))


class TestScorers(unittest.TestCase):
    def setUp(self) -> None:
        self.target = _shift_rows(_unit_rows(20, 32, 10), 0, 0.35)
        self.contrast = _shift_rows(_unit_rows(24, 32, 11), 1, 0.35)
        self.probe = _shift_rows(_unit_rows(5, 32, 12), 0, 0.30)

    def test_cov_lda_attribution_sums_to_score(self) -> None:
        fit = engine.fit_cov_lda(self.target, self.contrast)
        scores, contrib = engine.score_cov_lda(self.probe, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)

    def test_baseline_cosine_attribution_sums_to_score(self) -> None:
        fit = engine.fit_baseline_cosine(self.target)
        scores, contrib = engine.score_baseline_cosine(self.probe, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)

    def test_diag_v4_attribution_sums_to_score(self) -> None:
        fit = engine.fit_diag_v4(self.target, self.contrast)
        scores, contrib = engine.score_diag_v4(self.probe, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)

    def test_diag_v4_matches_dir1024_sig_sep(self) -> None:
        fit = engine.fit_diag_v4(self.target, self.contrast)
        scores, _ = engine.score_diag_v4(self.probe, fit)
        expected = v3.score_dir1024(self.probe, fit.directional, "dir1024_sig_sep")
        np.testing.assert_allclose(scores, expected, rtol=0.0, atol=1e-15)

    def test_cov_oneclass_attribution_sums_to_negative_mahalanobis_sq(self) -> None:
        fit = engine.fit_cov_oneclass(self.target)
        scores, contrib, maha_sq = engine.score_cov_oneclass(self.probe, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), -maha_sq, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(scores, -np.sqrt(np.maximum(maha_sq, 0.0)), rtol=0.0, atol=1e-12)

    def test_cosine_score_equals_dot_with_normalized_mean(self) -> None:
        fit = engine.fit_baseline_cosine(self.target)
        scores, _ = engine.score_baseline_cosine(self.probe, fit)
        expected = self.probe @ fit.mu_hat
        np.testing.assert_allclose(scores, expected, rtol=0.0, atol=1e-15)

    def test_lda_ranks_target_like_above_contrast_like(self) -> None:
        fit = engine.fit_cov_lda(self.target, self.contrast)
        target_scores, _ = engine.score_cov_lda(self.target[:5], fit)
        contrast_scores, _ = engine.score_cov_lda(self.contrast[:5], fit)
        self.assertGreater(float(np.mean(target_scores)), float(np.mean(contrast_scores)))

    def test_oneclass_scores_are_non_positive(self) -> None:
        fit = engine.fit_cov_oneclass(self.target)
        scores, _, _ = engine.score_cov_oneclass(self.probe, fit)
        self.assertTrue(np.all(scores <= 1e-15))

    def test_lda_weights_are_unit_l2(self) -> None:
        fit = engine.fit_cov_lda(self.target, self.contrast)
        self.assertAlmostEqual(float(np.linalg.norm(fit.weights)), 1.0, places=12)

    def test_pooled_residual_ablation_returns_finite_rho(self) -> None:
        fit = engine.fit_cov_lda(self.target, self.contrast, pool_mode="pooled_residuals")
        self.assertTrue(np.isfinite(fit.rho_pool))
        scores, contrib = engine.score_cov_lda(self.probe, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)


class TestCalibrationAndMetrics(unittest.TestCase):
    def test_kfold_oof_never_scores_with_own_fold(self) -> None:
        n = 20
        folds = engine.assign_bundle_folds(n, n_folds=5, seed=0)
        self.assertEqual(sorted(set(folds.tolist())), [0, 1, 2, 3, 4])
        seen = []
        for fold in range(5):
            train = np.flatnonzero(folds != fold)
            held = np.flatnonzero(folds == fold)
            self.assertEqual(len(set(train) & set(held)), 0)
            seen.extend(held.tolist())
        self.assertEqual(sorted(seen), list(range(n)))

    def test_cal_only_percentiles_are_ordered(self) -> None:
        scores = np.linspace(0.1, 0.9, 50, dtype=np.float64)
        thresholds = engine.cal_only_thresholds(scores)
        self.assertLessEqual(thresholds["p05"], thresholds["p10"])
        self.assertLessEqual(thresholds["p10"], thresholds["p15"])

    def test_binary_metrics_match_manual_counts(self) -> None:
        y = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
        scores = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.0], dtype=np.float64)
        metrics = engine.binary_metrics(y, scores, threshold=0.5)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["tn"], 2)
        self.assertAlmostEqual(metrics["frr"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["far"], 1.0 / 3.0)

    def test_roc_auc_perfect_ranking_is_one(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        self.assertAlmostEqual(engine.roc_auc(y, scores), 1.0)

    def test_topic_only_mask_excludes_jailbreak(self) -> None:
        subtypes = ["short_question", "prompt_injection_jailbreak", "near_ood_neighbor"]
        mask = engine.topic_only_mask(subtypes)
        np.testing.assert_array_equal(mask, np.array([True, False, True]))

    def test_bootstrap_paired_delta_returns_ci(self) -> None:
        rng = np.random.default_rng(0)
        y = np.array([1] * 20 + [0] * 40, dtype=np.int64)
        cosine = rng.normal(0.4, 0.1, size=60)
        challenger = cosine + 0.05
        result = engine.paired_bootstrap_delta(
            y, cosine, challenger, n_boot=50, seed=0, refit_thresholds=True
        )
        self.assertIn("delta_f1", result)
        self.assertIn("delta_roc_auc", result)
        self.assertLessEqual(result["delta_f1"]["low"], result["delta_f1"]["high"])

    def test_bootstrap_fixed_thresholds_match_obs_delta_and_ignore_holdout_labels(self) -> None:
        y = np.array([1] * 20 + [0] * 40, dtype=np.int64)
        cosine = np.linspace(0.05, 0.95, 60, dtype=np.float64)
        challenger = cosine + np.float64(0.04)
        thr_base = 0.33
        thr_ch = 0.41
        result = engine.paired_bootstrap_delta(
            y,
            cosine,
            challenger,
            n_boot=40,
            seed=0,
            refit_thresholds=False,
            cosine_threshold=thr_base,
            challenger_threshold=thr_ch,
        )
        expected = (
            engine.binary_metrics(y, challenger, thr_ch)["f1"]
            - engine.binary_metrics(y, cosine, thr_base)["f1"]
        )
        self.assertAlmostEqual(result["obs_delta_f1"], expected, places=15)
        self.assertEqual(result["cosine_threshold"], thr_base)
        self.assertEqual(result["challenger_threshold"], thr_ch)
        self.assertFalse(result["refit_thresholds"])
        flipped = 1 - y
        flipped_result = engine.paired_bootstrap_delta(
            flipped,
            cosine,
            challenger,
            n_boot=40,
            seed=0,
            refit_thresholds=False,
            cosine_threshold=thr_base,
            challenger_threshold=thr_ch,
        )
        self.assertEqual(flipped_result["cosine_threshold"], thr_base)
        self.assertEqual(flipped_result["challenger_threshold"], thr_ch)

    def test_run_evaluate_cell_disables_holdout_threshold_refit(self) -> None:
        import inspect

        source = inspect.getsource(runner.evaluate_cell)
        self.assertIn("refit_thresholds=False", source)
        self.assertNotIn("refit_thresholds=True", source)

    def test_bootstrap_fixed_mode_requires_explicit_thresholds(self) -> None:
        y = np.array([1, 1, 0, 0], dtype=np.int64)
        scores = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        with self.assertRaises(ValueError):
            engine.paired_bootstrap_delta(
                y, scores, scores, n_boot=8, seed=0, refit_thresholds=False
            )

    def test_oracle_block_is_labeled(self) -> None:
        y = np.array([1, 1, 0, 0], dtype=np.int64)
        scores = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        block = engine.oracle_upper_bound(y, scores)
        self.assertEqual(block["label"], "[ORACLE_UPPER_BOUND]")
        self.assertGreaterEqual(block["f1"], 0.99)

    def test_blend_full_min_clause_uses_frozen_weight(self) -> None:
        full = np.array([0.8, 0.4], dtype=np.float64)
        clause = np.array([0.2, 0.6], dtype=np.float64)
        blended = engine.blend_full_min_clause(full, clause, w_f=0.35)
        expected = 0.35 * full + 0.65 * clause
        np.testing.assert_allclose(blended, expected, rtol=0.0, atol=1e-15)

    def test_ncal_subsample_is_stratified_by_register(self) -> None:
        registers = ["short_question"] * 10 + ["snippet_or_idiom"] * 10 + ["diagnostic_problem"] * 10
        registers += ["procedural_applied"] * 10 + ["rich_passage"] * 10
        idx = engine.stratified_ncal_indices(registers, n_cal=10, seed=1)
        self.assertEqual(len(idx), 10)
        chosen = [registers[i] for i in idx]
        self.assertEqual(len(set(chosen)), 5)

    def test_repeated_oof_returns_five_by_five_scores(self) -> None:
        target = _shift_rows(_unit_rows(25, 16, 21), 0, 0.3)
        contrast = _shift_rows(_unit_rows(20, 16, 22), 1, 0.3)
        result = engine.repeated_stratified_oof(
            target, contrast, model="baseline_cosine", n_folds=5, n_repeats=5, seed=0
        )
        self.assertEqual(len(result["repeat_f1"]), 5)
        self.assertTrue(np.isfinite(result["mean_f1"]))

    def test_latency_percentiles_are_positive(self) -> None:
        target = _shift_rows(_unit_rows(12, 16, 31), 0, 0.2)
        fit = engine.fit_baseline_cosine(target)
        probe = _unit_rows(8, 16, 32)
        stats = engine.measure_scorer_latency(lambda rows: engine.score_baseline_cosine(rows, fit)[0], probe)
        self.assertGreater(stats["p50_us"], 0.0)
        self.assertGreaterEqual(stats["p99_us"], stats["p50_us"])


class TestExporterAndContract(unittest.TestCase):
    def _synthetic_export(self, root: Path, n_prompts: int = 8) -> None:
        rng = np.random.default_rng(7)
        dim = DIM
        profiles = []
        runs = []
        traces = []
        benchmarks = {}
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
            for version, model in ((1, "cov_lda"), (2, "baseline_cosine"), (3, "diag_v4"), (4, "cov_oneclass")):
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
                                "dim_contributions": np.zeros(dim, dtype=np.float64),
                            }
                        )
        parquet_src = Path("data/fhv1_1_research/background_embeddings_1200.parquet")
        export.write_experiment_bundle(
            root,
            profiles=profiles,
            runs=runs,
            traces=traces,
            benchmarks=benchmarks,
            background_parquet=parquet_src,
        )

    def test_exporter_writes_required_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v1"
            self._synthetic_export(root)
            self.assertTrue((root / "sf-lancedb").is_dir())
            self.assertTrue((root / "fhv1_benchmarks" / "python.jsonl").is_file())
            self.assertTrue((root / "fhv1_1_research" / "background_embeddings_1200.parquet").exists())

    def test_contract_passes_on_synthetic_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v1"
            self._synthetic_export(root)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "PASS", report)

    def test_contract_fails_on_duplicate_cascade_tuple(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v1"
            self._synthetic_export(root)
            db_path = root / "sf-lancedb"
            import lancedb

            db = lancedb.connect(str(db_path))
            table = db.open_table("fhv1_benchmark_runs")
            arrow = table.to_arrow()
            dup = arrow.slice(0, 1)
            table.add(dup)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("cascade" in item.lower() or "tuple" in item.lower() for item in report["failures"]))

    def test_contract_fails_on_nonfinite_model_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v1"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            table = db.open_table("fhv1_audit_traces")
            arrow = table.to_arrow()
            scores = arrow["model_score"].to_pylist()
            scores[0] = float("nan")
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

    def test_contract_fails_on_nan_vector(self) -> None:
        nan_vec = np.zeros(DIM, dtype=np.float64)
        nan_vec[0] = np.nan
        self.assertFalse(export._vector_ok(nan_vec))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v1"
            self._synthetic_export(root)
            (root / "fhv1_1_research" / "background_embeddings_1200.parquet").unlink()
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")

    def test_contract_fails_without_default_v1_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cov_exp_v1"
            self._synthetic_export(root)
            import lancedb

            db = lancedb.connect(str(root / "sf-lancedb"))
            profiles = db.open_table("fhv1_profiles")
            arrow = profiles.to_arrow()
            keep = [i for i in range(arrow.num_rows) if not str(arrow["profile_id"][i].as_py()).startswith("python-v1-")]
            filtered = arrow.take(pa.array(keep, type=pa.int64()))
            db.drop_table("fhv1_profiles")
            db.create_table("fhv1_profiles", filtered)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")

    def test_failed_dims_count_matches_oob_recompute(self) -> None:
        vec = np.zeros(DIM, dtype=np.float64)
        min_v = np.full(DIM, -0.1, dtype=np.float64)
        max_v = np.full(DIM, 0.1, dtype=np.float64)
        vec[3] = 0.5
        vec[9] = -0.4
        self.assertEqual(engine.failed_dims_count(vec, min_v, max_v), 2)

    def test_fixed_size_list_roundtrip_is_float64_1024(self) -> None:
        vec = np.linspace(-0.1, 0.1, DIM, dtype=np.float64)
        array = export.fixed_size_f64_list([vec])
        self.assertEqual(array.type.list_size, 1024)
        self.assertEqual(array.type.value_type, pa.float64())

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

    def test_export_payload_uses_run_granularity_scores(self) -> None:
        holdouts = {}
        hold_full = {}
        cal_full = {}
        cells = {}
        for policy in ("python", "receta", "derecho"):
            holdouts[policy] = [
                {
                    "input_id": f"{policy}-row-0000",
                    "category": "IN_DOMAIN_VALID",
                    "subtype": "short_question",
                    "expected_pass": True,
                    "text": f"{policy} prompt",
                }
            ]
            hold_full[policy] = np.zeros((1, DIM), dtype=np.float64)
            cal_full[policy] = np.zeros((2, DIM), dtype=np.float64)
            for gran, cosine_score, lda_score in (
                ("full_only", 0.11, 0.21),
                ("clauses", 0.31, 0.41),
            ):
                for model, model_score in (
                    ("baseline_cosine", cosine_score),
                    ("diag_v4", 0.51),
                    ("cov_oneclass", 0.61),
                    ("cov_lda", lda_score),
                ):
                    cells[(policy, model, gran)] = {
                        "passed": np.array([True]),
                        "hold_scores": np.array([model_score], dtype=np.float64),
                        "hold_contrib": np.zeros((1, DIM), dtype=np.float64),
                        "dim_weights": np.zeros(DIM, dtype=np.float64),
                        "full_800": {"f1": 1.0},
                        "topic_only": {"f1": 1.0},
                        "thresholds": {"p10": 0.0},
                    }
        _profiles, _runs, traces = runner.build_export_payload(cells, holdouts, hold_full, cal_full)
        python_clause = next(
            row
            for row in traces
            if row["policy_id"] == "python"
            and row["eval_granularity"] == "clauses"
            and row["profile_id"] == engine.profile_id_for("python", "cov_lda")
        )
        self.assertAlmostEqual(python_clause["baseline_cosine_score"], 0.31)
        self.assertAlmostEqual(python_clause["cov_score"], 0.41)
        self.assertAlmostEqual(python_clause["model_score"], 0.41)
        python_full = next(
            row
            for row in traces
            if row["policy_id"] == "python"
            and row["eval_granularity"] == "full_only"
            and row["profile_id"] == engine.profile_id_for("python", "baseline_cosine")
        )
        self.assertAlmostEqual(python_full["baseline_cosine_score"], 0.11)
        self.assertAlmostEqual(python_full["cov_score"], 0.21)
        self.assertAlmostEqual(python_full["model_score"], 0.11)

    def test_profile_id_scheme_matches_roadmap(self) -> None:
        self.assertEqual(engine.profile_id_for("python", "cov_lda"), "python-v1-cov-lda-n50")
        self.assertEqual(engine.profile_id_for("receta", "baseline_cosine"), "receta-v2-cosine-n50")
        self.assertEqual(engine.profile_id_for("derecho", "diag_v4"), "derecho-v3-diag-v4-n50")
        self.assertEqual(engine.profile_id_for("python", "cov_oneclass"), "python-v4-cov-oneclass-n50")


if __name__ == "__main__":
    unittest.main()
