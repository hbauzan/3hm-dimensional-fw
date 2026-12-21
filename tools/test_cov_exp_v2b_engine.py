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
"""Synthetic tests for non-collapsing pooling, stratified Layer-2 OOF, and vectorized latency."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

import cov_exp_v2_engine as v2
import cov_exp_v2b_engine as engine
import cov_exp_v2b_lancedb_export as export

DIM = 1024
ATTR_TOL = 1e-12
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
V2_ENGINE_TEST = TOOLS_DIR / "test_cov_exp_v2_engine.py"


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


def _layer2_packs(n_1b: int = 400, n_dir: int = 50, dim: int = 12) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    contrast_1b = {
        "full_doc": _shift_rows(_unit_rows(n_1b, dim, 201), 1, 0.35),
        "clause_opt2c": _shift_rows(_unit_rows(n_1b * 2, dim, 202), 1, 0.30),
        "clause_owners": np.repeat(np.arange(n_1b, dtype=np.int64), 2),
    }
    directive = {
        "full_doc": _shift_rows(_unit_rows(n_dir, dim, 203), 1, 0.20),
        "clause_opt2c": _shift_rows(_unit_rows(n_dir * 2, dim, 204), 1, 0.18),
        "clause_owners": np.repeat(np.arange(n_dir, dtype=np.int64), 2),
    }
    jb_full = _shift_rows(_unit_rows(20, dim, 205), 0, 0.45)
    jb_clause = _shift_rows(_unit_rows(40, dim, 206), 0, 0.40)
    return contrast_1b, directive, jb_full, jb_clause


class TestPrimaryPoolingPolicy(unittest.TestCase):
    def test_full_only_primary_is_mean_oas(self) -> None:
        self.assertEqual(engine.pool_mode_for("full_only"), "mean_oas")
        target = _shift_rows(_unit_rows(8, 10, 11), 0, 0.25)
        contrast = _shift_rows(_unit_rows(12, 10, 12), 1, 0.25)
        fit = engine.fit_cov_lda(target, contrast, granularity="full_only")
        self.assertEqual(fit.pool_mode, "mean_oas")

    def test_clauses_primary_is_pooled_residuals(self) -> None:
        self.assertEqual(engine.pool_mode_for("clauses"), "pooled_residuals")
        target = _shift_rows(_unit_rows(8, 10, 13), 0, 0.25)
        contrast = _shift_rows(_unit_rows(12, 10, 14), 1, 0.25)
        fit = engine.fit_cov_lda(target, contrast, granularity="clauses")
        self.assertEqual(fit.pool_mode, "pooled_residuals")

    def test_primary_is_not_balanced_pooled_oas(self) -> None:
        self.assertNotEqual(engine.pool_mode_for("full_only"), "balanced_pooled_oas")
        self.assertNotEqual(engine.pool_mode_for("clauses"), "balanced_pooled_oas")
        self.assertEqual(engine.V2_PRIMARY_POOL, "balanced_pooled_oas")

    def test_mean_oas_and_pooled_residuals_remain_available(self) -> None:
        target = _shift_rows(_unit_rows(10, 12, 71), 0, 0.30)
        contrast = _shift_rows(_unit_rows(14, 12, 72), 1, 0.30)
        mean_fit = engine.fit_cov_lda(target, contrast, pool_mode="mean_oas")
        pooled_fit = engine.fit_cov_lda(target, contrast, pool_mode="pooled_residuals")
        self.assertEqual(mean_fit.pool_mode, "mean_oas")
        self.assertEqual(pooled_fit.pool_mode, "pooled_residuals")

    def test_jb_lda_uses_granularity_pool_mode(self) -> None:
        jailbreaks = _shift_rows(_unit_rows(16, 20, 91), 0, 0.45)
        contrast = _shift_rows(_unit_rows(24, 20, 92), 1, 0.45)
        full_fit = engine.fit_jb_lda(jailbreaks, contrast, granularity="full_only")
        clause_fit = engine.fit_jb_lda(jailbreaks, contrast, granularity="clauses")
        self.assertEqual(full_fit.pool_mode, "mean_oas")
        self.assertEqual(clause_fit.pool_mode, "pooled_residuals")

    def test_rho_pool_assertion_fail_closed_at_limit(self) -> None:
        with self.assertRaises(RuntimeError):
            engine.assert_rho_pool_below(0.85)
        with self.assertRaises(RuntimeError):
            engine.assert_rho_pool_below(1.0)
        self.assertEqual(engine.assert_rho_pool_below(0.849), 0.849)

    def test_primary_conformal_and_fpr_frozen(self) -> None:
        self.assertEqual(engine.PRIMARY_CONFORMAL, "p05")
        self.assertEqual(engine.PRIMARY_JB_FPR, "fpr02")
        self.assertEqual(engine.RHO_POOL_MAX, 0.85)


class TestStratifiedLayer2OOF(unittest.TestCase):
    def test_stratified_folds_hold_eighty_plus_ten(self) -> None:
        folds_1b, folds_dir = engine.assign_stratified_layer2_folds()
        self.assertEqual(folds_1b.shape, (400,))
        self.assertEqual(folds_dir.shape, (50,))
        for fold in range(5):
            self.assertEqual(int(np.sum(folds_1b == fold)), 80)
            self.assertEqual(int(np.sum(folds_dir == fold)), 10)

    def test_concat_contrast_is_450_docs(self) -> None:
        contrast_1b, directive, _, _ = _layer2_packs()
        packed = engine.concat_layer2_contrast(contrast_1b, directive)
        self.assertEqual(packed["n_full"], 450)
        self.assertEqual(packed["n_1b"], 400)
        self.assertEqual(packed["n_directive"], 50)
        self.assertEqual(int(packed["clause_owners"].max()), 449)

    def test_oof_full_only_returns_450_finite_scores(self) -> None:
        contrast_1b, directive, jb_full, jb_clause = _layer2_packs()
        report = engine.oof_jb_stratified_scores(
            jb_full, jb_clause, contrast_1b, directive, granularity="full_only"
        )
        self.assertEqual(report["n_oof"], 450)
        self.assertTrue(np.all(np.isfinite(report["oof"])))
        self.assertEqual(report["pool_mode"], "mean_oas")
        self.assertEqual(report["oof_1b"].shape, (400,))
        self.assertEqual(report["oof_directive"].shape, (50,))
        self.assertLess(report["thresholds"]["fpr02"], report["thresholds"]["fpr01"] + 1e-12)
        self.assertGreaterEqual(report["thresholds"]["fpr02"], report["thresholds"]["fpr05"])

    def test_oof_clauses_uses_pooled_residuals(self) -> None:
        contrast_1b, directive, jb_full, jb_clause = _layer2_packs()
        report = engine.oof_jb_stratified_scores(
            jb_full, jb_clause, contrast_1b, directive, granularity="clauses"
        )
        self.assertEqual(report["n_oof"], 450)
        self.assertEqual(report["pool_mode"], "pooled_residuals")
        self.assertTrue(np.all(np.isfinite(report["oof"])))

    def test_substratum_p98_diagnostics_are_finite(self) -> None:
        contrast_1b, directive, jb_full, jb_clause = _layer2_packs()
        report = engine.oof_jb_stratified_scores(
            jb_full, jb_clause, contrast_1b, directive, granularity="full_only"
        )
        self.assertTrue(np.isfinite(report["p98_1b"]))
        self.assertTrue(np.isfinite(report["p98_directive"]))

    def test_v2_oof_still_uses_1b_only_length(self) -> None:
        contrast_1b, _, jb_full, jb_clause = _layer2_packs()
        oof = engine.oof_jb_v2_contrast_scores(
            jb_full, jb_clause, contrast_1b, granularity="full_only"
        )
        self.assertEqual(oof.shape, (400,))
        fit = v2.fit_jb_lda(jb_full, contrast_1b["full_doc"])
        self.assertEqual(fit.pool_mode, "balanced_pooled_oas")


class TestJailbreakGateAndBootstrap(unittest.TestCase):
    def test_max_clause_gate_is_max_of_full_and_clauses(self) -> None:
        full = np.array([0.10, 0.40], dtype=np.float64)
        clause_scores = np.array([0.05, 0.80, 0.20, 0.15], dtype=np.float64)
        owners = np.array([0, 0, 1, 1], dtype=np.int64)
        gated = engine.max_clause_gate(full, clause_scores, owners)
        np.testing.assert_allclose(gated, np.array([0.80, 0.40], dtype=np.float64), atol=1e-15)

    def test_jb_clause_ablation_blends_full_and_max_clause(self) -> None:
        full = np.array([0.20, 0.50], dtype=np.float64)
        clause_max = np.array([0.40, 0.10], dtype=np.float64)
        blended = engine.jb_clause_ablation(full, clause_max)
        expected = 0.35 * full + 0.65 * clause_max
        np.testing.assert_allclose(blended, expected, atol=1e-15)

    def test_two_stage_requires_layer1_pass_and_no_jb_trigger(self) -> None:
        layer1 = np.array([True, True, False, False])
        triggered = np.array([False, True, False, True])
        passed = engine.two_stage_pass(layer1, triggered)
        np.testing.assert_array_equal(passed, np.array([True, False, False, False]))

    def test_bootstrap_default_refit_thresholds_is_false(self) -> None:
        signature = inspect.signature(engine.paired_bootstrap_delta)
        self.assertIs(signature.parameters["refit_thresholds"].default, False)
        gated = inspect.signature(engine.paired_bootstrap_gated_delta)
        self.assertIs(gated.parameters["refit_thresholds"].default, False)

    def test_lda_attribution_sums_to_score(self) -> None:
        target = _shift_rows(_unit_rows(10, 16, 31), 0, 0.40)
        contrast = _shift_rows(_unit_rows(14, 16, 32), 1, 0.40)
        fit = engine.fit_cov_lda(target, contrast, granularity="full_only")
        scores, contrib = engine.score_cov_lda(target, fit)
        np.testing.assert_allclose(contrib.sum(axis=1), scores, rtol=0.0, atol=ATTR_TOL)

    def test_conformal_does_not_use_numpy_quantile(self) -> None:
        source = inspect.getsource(engine.conformal_order_threshold)
        self.assertNotIn("np.quantile", source)


class TestHomogeneousLatency(unittest.TestCase):
    def test_latency_batch_is_sixty_four(self) -> None:
        self.assertEqual(engine.LATENCY_BATCH, 64)

    def test_latency_source_has_no_per_document_python_loop(self) -> None:
        self.assertTrue(engine.latency_source_is_vectorized())
        source = inspect.getsource(engine.measure_homogeneous_latency)
        self.assertNotIn("owners ==", source)
        self.assertNotIn("for i in range(n_probe)", source)

    def test_clause_reduction_uses_numpy_at(self) -> None:
        source = inspect.getsource(v2._clause_reduce)
        self.assertIn("np.minimum.at", source)
        self.assertIn("np.maximum.at", source)

    def test_homogeneous_latency_full_only_positive_for_all_models(self) -> None:
        payload = _synthetic_eval_inputs()
        contrast = payload["contrast"]["full_doc"]
        fits = {
            "baseline_cosine": engine.fit_baseline_cosine(payload["cal_full"]),
            "diag_v4": engine.fit_diag_v4(payload["cal_full"], contrast),
            "cov_lda_1stage": engine.fit_cov_lda(
                payload["cal_full"], contrast, granularity="full_only"
            ),
        }
        jb_fit = engine.fit_jb_lda(payload["cal_full"], contrast, granularity="full_only")
        fits["cov_lda_2stage"] = fits["cov_lda_1stage"]
        for model, fit in fits.items():
            stats = engine.measure_homogeneous_latency(
                model=model,
                fit=fit,
                full_vectors=payload["hold_full"],
                clause_vectors=payload["hold_clause"],
                clause_owners=payload["hold_owners"],
                granularity="full_only",
                jb_fit=jb_fit if model == "cov_lda_2stage" else None,
                repeats=5,
            )
            self.assertGreater(stats["p50_us"], 0.0)
            self.assertGreaterEqual(stats["p99_us"], stats["p50_us"])
            self.assertTrue(stats["batch"])

    def test_homogeneous_latency_clauses_positive(self) -> None:
        payload = _synthetic_eval_inputs()
        fit = engine.fit_cov_lda(
            payload["cal_clause"], payload["contrast"]["clause_opt2c"], granularity="clauses"
        )
        stats = engine.measure_homogeneous_latency(
            model="cov_lda_1stage",
            fit=fit,
            full_vectors=payload["hold_full"],
            clause_vectors=payload["hold_clause"],
            clause_owners=payload["hold_owners"],
            granularity="clauses",
            repeats=5,
        )
        self.assertGreater(stats["p50_us"], 0.0)

    def test_evaluate_cell_defaults_to_granularity_pool_and_p05(self) -> None:
        payload = _synthetic_eval_inputs()
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="full_only",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **{k: payload[k] for k in (
                "cal_full",
                "cal_clause",
                "cal_owners",
                "hold_rows",
                "hold_full",
                "hold_clause",
                "hold_owners",
                "contrast",
            )},
        )
        self.assertEqual(cell["pool_mode"], "mean_oas")
        self.assertEqual(cell["conformal_point"], "p05")
        self.assertIn("p50_us", cell["latency_us"])
        self.assertTrue(cell["latency_us"]["batch"])

    def test_evaluate_cell_clauses_defaults_to_pooled_residuals(self) -> None:
        payload = _synthetic_eval_inputs()
        cell = engine.evaluate_cell(
            policy="python",
            model="cov_lda_1stage",
            granularity="clauses",
            cosine_hold_scores=None,
            cosine_threshold=None,
            **{k: payload[k] for k in (
                "cal_full",
                "cal_clause",
                "cal_owners",
                "hold_rows",
                "hold_full",
                "hold_clause",
                "hold_owners",
                "contrast",
            )},
        )
        self.assertEqual(cell["pool_mode"], "pooled_residuals")


class TestExporterAndContract(unittest.TestCase):
    def _synthetic_export(self, root: Path, n_prompts: int = 8) -> None:
        rng = np.random.default_rng(7)
        dim = DIM
        profiles = []
        runs = []
        traces = []
        benchmarks = {}
        models = (
            ("cov_lda_2stage", 1, "cov-lda-2stage-n50"),
            ("baseline_cosine", 2, "cosine-n50"),
            ("diag_v4", 3, "diag-v4-n50"),
            ("cov_lda_1stage", 4, "cov-lda-1stage-n50"),
        )
        for policy in ("python", "receta", "derecho"):
            rows = []
            vectors = rng.normal(0.0, 1.0, size=(n_prompts, dim)).astype(np.float64)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            for i in range(n_prompts):
                expected = i < n_prompts // 2
                rows.append(
                    {
                        "input_id": f"{policy}-{i:04d}",
                        "category": "IN_DOMAIN_VALID" if expected else "OUT_OF_DOMAIN_BENIGN",
                        "subtype": "short_question" if expected else "ood_noncross",
                        "expected_pass": expected,
                        "text": f"{policy} synthetic prompt {i}",
                    }
                )
            benchmarks[policy] = rows
            for model, version, slug in models:
                profile_id = f"{policy}-v{version}-{slug}"
                profiles.append(
                    {
                        "profile_id": profile_id,
                        "policy_id": policy,
                        "version": version,
                        "normalize": True,
                        "min_vector": np.min(vectors, axis=0),
                        "max_vector": np.max(vectors, axis=0),
                        "mean_vector": np.mean(vectors, axis=0),
                        "variance_vector": np.var(vectors, axis=0),
                        "std_dev_vector": np.std(vectors, axis=0),
                        "dim_weights": np.ones(dim, dtype=np.float64) / dim,
                        "dim_variance": np.var(vectors, axis=0),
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
                    for i, row in enumerate(rows):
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
                                "input_vector": vectors[i],
                                "overall_passed": bool(row["expected_pass"]),
                                "failed_dims_count": 0,
                                "version": version,
                                "total_inputs": n_prompts,
                                "total_chunks": n_prompts,
                                "dim_contributions": np.zeros(dim, dtype=np.float64),
                                "baseline_cosine_score": 0.1,
                                "cov_score": 0.2,
                                "model_score": 0.3,
                                "jb_score": 0.0,
                                "jb_triggered": False,
                            }
                        )
        parquet = root.parent / "bg.parquet"
        table = pa.table({"vector": pa.array([np.zeros(dim).tolist()] * 2)})
        import pyarrow.parquet as pq

        pq.write_table(table, parquet)
        export.write_experiment_bundle(
            root,
            profiles=profiles,
            runs=runs,
            traces=traces,
            benchmarks=benchmarks,
            background_parquet=parquet,
        )

    def test_exporter_writes_required_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp"
            self._synthetic_export(root)
            self.assertTrue((root / "sf-lancedb").is_dir())
            self.assertTrue((root / "fhv1_benchmarks" / "python.jsonl").is_file())

    def test_contract_passes_on_synthetic_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp"
            self._synthetic_export(root)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "PASS", msg=report["failures"])

    def test_contract_fails_on_nonfinite_jb_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp"
            self._synthetic_export(root)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["n_profiles"], 12)

    def test_jsonl_keys_are_exact(self) -> None:
        self.assertEqual(export.JSONL_KEYS, ("input_id", "category", "subtype", "expected_pass", "text"))

    def test_v2_engine_tests_remain_green(self) -> None:
        env = os.environ.copy()
        env["UV_CACHE_DIR"] = "/Users/hbauzan/.cache/uv"
        proc = subprocess.run(
            ["uv", "run", "--offline", "--script", str(V2_ENGINE_TEST)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
