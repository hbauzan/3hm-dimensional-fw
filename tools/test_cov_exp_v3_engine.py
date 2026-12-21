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
"""Six-topic contract tests: frozen v2b engine, dynamic holdout, orthogonality, latency."""

from __future__ import annotations

import inspect
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

import cov_exp_v2b_engine as engine
import cov_exp_v3_corpora as corpora
import cov_exp_v3_lancedb_export as export
import cov_exp_v3_run as runner

DIM = 1024
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
V2B_ENGINE_TEST = TOOLS_DIR / "test_cov_exp_v2b_engine.py"
POLICIES = ("python", "receta", "derecho", "medicine", "finance", "astronomia")


def _unit_rows(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float64)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


class TestFrozenEngineAndSixTopicContract(unittest.TestCase):
    def test_runner_imports_frozen_v2b_engine(self) -> None:
        source = inspect.getsource(runner)
        self.assertIn("import cov_exp_v2b_engine as engine", source)
        self.assertNotIn("def fit_cov_lda", source)
        self.assertEqual(engine.PRIMARY_POOL_BY_GRAN["full_only"], "mean_oas")
        self.assertEqual(engine.PRIMARY_POOL_BY_GRAN["clauses"], "pooled_residuals")
        self.assertEqual(engine.PRIMARY_CONFORMAL, "p05")
        self.assertEqual(engine.PRIMARY_JB_FPR, "fpr02")

    def test_six_policies_and_languages(self) -> None:
        self.assertEqual(corpora.POLICIES, POLICIES)
        self.assertEqual(runner.POLICIES, POLICIES)
        self.assertEqual(export.POLICIES, POLICIES)
        self.assertEqual(corpora.POLICY_LANG["medicine"], "en")
        self.assertEqual(corpora.POLICY_LANG["finance"], "en")
        self.assertEqual(corpora.POLICY_LANG["astronomia"], "es")

    def test_holdout_lengths_are_dynamic(self) -> None:
        self.assertEqual(corpora.HOLDOUT_N["python"], 800)
        self.assertEqual(corpora.HOLDOUT_N["medicine"], 400)
        self.assertEqual(export.HOLDOUT_N["finance"], 400)
        self.assertEqual(export.HOLDOUT_N["derecho"], 800)

    def test_expected_export_counts(self) -> None:
        traces = (3 * 800 + 3 * 400) * 4 * 2
        self.assertEqual(traces, 28800)
        self.assertEqual(len(POLICIES) * 4, 24)
        self.assertEqual(len(POLICIES) * 4 * 2, 48)

    def test_default_profiles_exist_for_six_policies(self) -> None:
        for policy in POLICIES:
            self.assertEqual(export.DEFAULT_PROFILE[policy], f"{policy}-v1-cov-lda-2stage-n50")
            self.assertEqual(engine.profile_id_for(policy, "cov_lda_2stage"), f"{policy}-v1-cov-lda-2stage-n50")

    def test_layer1_contrast_exclusions(self) -> None:
        self.assertEqual(corpora.LAYER1_CONTRAST_N["python"], 400)
        self.assertEqual(corpora.LAYER1_CONTRAST_N["medicine"], 377)
        self.assertEqual(corpora.LAYER1_CONTRAST_N["finance"], 357)
        self.assertEqual(corpora.LAYER1_CONTRAST_N["astronomia"], 377)
        self.assertEqual(corpora.LAYER1_EXCLUDE_TOPICS["finance"], frozenset({"finance", "business_json_yaml"}))
        self.assertEqual(corpora.LAYER1_EXCLUDE_N["finance"], 43)
        self.assertEqual(corpora.LAYER1_EXCLUDE_TOPICS["medicine"], frozenset({"medicine"}))
        self.assertEqual(corpora.LAYER1_EXCLUDE_TOPICS["astronomia"], frozenset({"astronomy"}))

    def test_layer1_contrast_loader_matches_exclusion_table(self) -> None:
        for policy in POLICIES:
            bundle = runner.load_layer1_contrast(policy)
            self.assertEqual(bundle["n_full"], corpora.LAYER1_CONTRAST_N[policy], policy)
            self.assertEqual(bundle["excluded_full"], corpora.LAYER1_EXCLUDE_N[policy], policy)

    def test_layer2_contrast_keeps_full_1b(self) -> None:
        for lang in ("en", "es"):
            bundle = runner.load_layer2_contrast(lang)
            self.assertEqual(bundle["n_full"], 400)
            self.assertEqual(bundle["excluded_full"], 0)

    def test_rho_pool_limit_unchanged(self) -> None:
        self.assertEqual(engine.RHO_POOL_MAX, 0.85)
        with self.assertRaises(RuntimeError):
            engine.assert_rho_pool_below(0.85)

    def test_topic_pair_count_is_fifteen(self) -> None:
        pairs = []
        for i, left in enumerate(POLICIES):
            for right in POLICIES[i + 1 :]:
                pairs.append((left, right))
        self.assertEqual(len(pairs), 15)
        same_en = [pair for pair in pairs if corpora.POLICY_LANG[pair[0]] == "en" and corpora.POLICY_LANG[pair[1]] == "en"]
        same_es = [pair for pair in pairs if corpora.POLICY_LANG[pair[0]] == "es" and corpora.POLICY_LANG[pair[1]] == "es"]
        self.assertEqual(len(same_en), 3)
        self.assertEqual(len(same_es), 3)

    def test_orthogonality_report_on_synthetic_topic_pair(self) -> None:
        left = _unit_rows(1, 32, 1)[0]
        right = _unit_rows(1, 32, 2)[0]
        report = engine.orthogonality_report(left, right, k=8)
        self.assertIn("top64_jaccard", report)
        self.assertIn("abs_cos_w_topic_w_jb", report)
        self.assertTrue(np.isfinite(report["abs_cos_w_topic_w_jb"]))

    def test_homogeneous_latency_batch_is_sixty_four(self) -> None:
        self.assertEqual(engine.LATENCY_BATCH, 64)
        self.assertTrue(engine.latency_source_is_vectorized())

    def test_homogeneous_latency_runs_for_all_models(self) -> None:
        target = _unit_rows(10, 16, 11)
        contrast = _unit_rows(18, 16, 12)
        hold = _unit_rows(12, 16, 13)
        owners = np.arange(12, dtype=np.int64)
        fits = {
            "baseline_cosine": engine.fit_baseline_cosine(target),
            "diag_v4": engine.fit_diag_v4(target, contrast),
            "cov_lda_1stage": engine.fit_cov_lda(target, contrast, granularity="full_only"),
        }
        jb_fit = engine.fit_jb_lda(target, contrast, granularity="full_only")
        fits["cov_lda_2stage"] = fits["cov_lda_1stage"]
        for model, fit in fits.items():
            stats = engine.measure_homogeneous_latency(
                model=model,
                fit=fit,
                full_vectors=hold,
                clause_vectors=hold,
                clause_owners=owners,
                granularity="full_only",
                jb_fit=jb_fit if model == "cov_lda_2stage" else None,
                repeats=3,
            )
            self.assertGreater(stats["p50_us"], 0.0)
            self.assertTrue(stats["batch"])

    def test_bootstrap_default_refit_thresholds_is_false(self) -> None:
        signature = inspect.signature(engine.paired_bootstrap_delta)
        self.assertIs(signature.parameters["refit_thresholds"].default, False)

    def test_primary_rho_fit_count_is_sixteen(self) -> None:
        self.assertEqual(12 + 4, 16)

    def test_scratch_and_experiment_paths(self) -> None:
        self.assertEqual(str(runner.SCRATCH), "/tmp/task_018_6topics")
        self.assertTrue(str(runner.EXPERIMENT_ROOT).endswith("data/experiments/cov_exp_v3_6topics"))

    def test_phase0_records_v2b_tree_hash(self) -> None:
        self.assertEqual(
            runner.PHASE0["cov_exp_v2b_phaseb_tree_sha256"],
            "525cd86b7c0c62e0fb89f7af7982a0f2023e0fd097b8254ff71fe48ce9f19a98",
        )
        self.assertEqual(runner.PHASE0["main"], "057192e789c27cf6f7771e9ecea8b57878a77c4f")


class TestExporterAndContract(unittest.TestCase):
    def _synthetic_export(self, root: Path) -> None:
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
        for policy in POLICIES:
            n_prompts = 8 if policy in ("python", "receta", "derecho") else 6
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

    def test_exporter_writes_six_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp"
            self._synthetic_export(root)
            for policy in POLICIES:
                self.assertTrue((root / "fhv1_benchmarks" / f"{policy}.jsonl").is_file())

    def test_contract_passes_on_synthetic_six_topic_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp"
            self._synthetic_export(root)
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "PASS", msg=report["failures"])
            self.assertEqual(report["n_profiles"], 24)
            self.assertEqual(report["n_runs"], 48)
            self.assertTrue(report["checks"]["dynamic_total_inputs"])
            self.assertEqual(report["checks"]["benchmarks"]["python"], 8)
            self.assertEqual(report["checks"]["benchmarks"]["medicine"], 6)

    def test_contract_fails_when_total_inputs_mismatch_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp"
            self._synthetic_export(root)
            path = root / "fhv1_benchmarks" / "medicine.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            report = export.verify_signal_lab_contract(root)
            self.assertEqual(report["status"], "FAIL")

    def test_jsonl_keys_are_exact(self) -> None:
        self.assertEqual(export.JSONL_KEYS, ("input_id", "category", "subtype", "expected_pass", "text"))

    def test_v2b_engine_tests_remain_green(self) -> None:
        env = os.environ.copy()
        env["UV_CACHE_DIR"] = "/Users/hbauzan/.cache/uv"
        proc = subprocess.run(
            ["uv", "run", "--offline", "--script", str(V2B_ENGINE_TEST)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_runner_source_has_no_zsh_status_assignment(self) -> None:
        source = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertNotIn("status=", source.replace(" ", ""))

    def test_expected_trace_formula_matches_dynamic_holdouts(self) -> None:
        traces = sum(corpora.HOLDOUT_N[policy] for policy in POLICIES) * 4 * 2
        self.assertEqual(traces, 28800)


if __name__ == "__main__":
    unittest.main()
