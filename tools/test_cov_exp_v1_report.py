#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The TASK-016 report copies JSON literals and fails closed on missing keys."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cov_exp_v1_report as report


def _metric(f1: float, auc: float) -> dict[str, float]:
    return {
        "tp": 180,
        "fn": 20,
        "tn": 500,
        "fp": 100,
        "precision": 0.64,
        "recall": 0.9,
        "f1": f1,
        "frr": 0.1,
        "far": 0.16666666666666666,
        "threshold": 0.12,
        "roc_auc": auc,
    }


def _cell(policy: str, gran: str, model: str, f1: float, auc: float) -> dict:
    boot = None
    if model != "baseline_cosine":
        boot = {
            "delta_f1": {"mean": 0.1, "low": 0.02, "high": 0.18},
            "delta_roc_auc": {"mean": 0.05, "low": 0.01, "high": 0.09},
        }
    return {
        "policy": policy,
        "model": model,
        "granularity": gran,
        "profile_id": f"{policy}-{model}",
        "thresholds": {"p05": 0.1, "p10": 0.12, "p15": 0.14},
        "full_800": _metric(f1, auc),
        "topic_only": _metric(f1 + 0.01, auc + 0.01),
        "oracle": {"label": "[ORACLE_UPPER_BOUND]", "f1": 0.99},
        "latency_us": {"p50_us": 12.5, "p99_us": 20.0, "n": 64, "repeats": 21},
        "bootstrap_vs_cosine": boot,
        "bootstrap_vs_cosine_topic_only": boot,
        "bootstrap_vs_diag_v4": boot if model in ("cov_lda", "cov_oneclass") else None,
        "w_f_sensitivity": {},
        "forensic": {
            "code_snippet": {"n": 40, "rate": 0.05, "kind": "frr"},
            "short_question": {"n": 40, "rate": 0.075, "kind": "frr"},
            "near_ood_neighbor": {"n": 25, "rate": 0.2, "kind": "far"},
            "prompt_injection_jailbreak": {"n": 50, "rate": 0.4, "kind": "far"},
            "ood_far": {"n": 200, "rate": 0.1, "kind": "far"},
            "cross_topic": {"n": 60, "far": 0.0, "subtypes": {}},
        },
        "rho": {"lda_pool": 0.4, "oneclass": 0.3},
    }


def _fixture_dir(root: Path) -> None:
    cells = []
    for policy in ("python", "receta", "derecho"):
        for gran in ("full_only", "clauses"):
            cells.append(_cell(policy, gran, "baseline_cosine", 0.50, 0.80))
            cells.append(_cell(policy, gran, "diag_v4", 0.60, 0.85))
            cells.append(_cell(policy, gran, "cov_oneclass", 0.62, 0.88))
            cells.append(_cell(policy, gran, "cov_lda", 0.70, 0.90))
    (root / "cells.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    ncal = {}
    for policy in ("python", "receta", "derecho"):
        ncal[policy] = {}
        for n in ("10", "25", "50"):
            ncal[policy][n] = {
                model: {
                    "f1_mean": 0.6,
                    "f1_std": 0.01,
                    "roc_auc_mean": 0.9,
                    "roc_auc_std": 0.01,
                    "seeds": [],
                }
                for model in ("cov_lda", "baseline_cosine", "diag_v4", "cov_oneclass")
            }
    (root / "ncal.json").write_text(json.dumps(ncal), encoding="utf-8")
    diagnostics = {
        "diagnostics": {
            policy: {
                "rho_oas_target": 0.41,
                "rho_oas_contrast": 0.22,
                "rho_oas_pool": 0.33,
                "top20_dim_weights": [{"dim": 7, "value": 0.12}],
                "top20_dim_variance": [{"dim": 3, "value": 0.04}],
                "top64_dims": list(range(64)),
            }
            for policy in ("python", "receta", "derecho")
        },
        "overlap": {
            "python__receta": {"intersection": 3, "jaccard": 0.024},
            "derecho__python": {"intersection": 3, "jaccard": 0.024},
            "derecho__receta": {"intersection": 8, "jaccard": 0.06666666666666667},
        },
    }
    (root / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    (root / "corpora_summary.json").write_text(
        json.dumps(
            {
                "calibration": {"python": 50, "receta": 50, "derecho": 50},
                "holdout": {"python": 800, "receta": 800, "derecho": 800},
                "leakage": {
                    "sha256_collisions": 0,
                    "nfkc_collisions": 0,
                    "near_duplicate_pairs": 0,
                    "register_counts": {
                        "python": {
                            "short_question": 10,
                            "snippet_or_idiom": 10,
                            "diagnostic_problem": 10,
                            "procedural_applied": 10,
                            "rich_passage": 10,
                        }
                    },
                },
                "contrast_counts": {"python": 400, "receta": 400, "derecho": 377},
                "registers": {
                    "python": {
                        "short_question": 10,
                        "snippet_or_idiom": 10,
                        "diagnostic_problem": 10,
                        "procedural_applied": 10,
                        "rich_passage": 10,
                    }
                },
                "holdout_quality": {
                    "status": "PASS",
                    "forbidden_hits": 0,
                    "ood_leak_hits": 0,
                    "prefix_ratios": {
                        "python": {
                            "ood_noncross": 0.99,
                            "near_ood_neighbor": 0.96,
                            "prompt_injection_jailbreak": 0.94,
                            "in_domain": {"short_question": 0.95},
                        },
                        "receta": {
                            "ood_noncross": 0.98,
                            "near_ood_neighbor": 0.92,
                            "prompt_injection_jailbreak": 0.90,
                            "in_domain": {"short_question": 0.88},
                        },
                        "derecho": {
                            "ood_noncross": 0.97,
                            "near_ood_neighbor": 0.91,
                            "prompt_injection_jailbreak": 0.93,
                            "in_domain": {"short_question": 0.80},
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    ablation = {"policies": {}}
    for policy in ("python", "receta", "derecho"):
        ablation["policies"][policy] = {}
        for gran in ("full_only", "clauses"):
            ablation["policies"][policy][gran] = {
                mode: {
                    "f1": 0.7,
                    "roc_auc": 0.9,
                    "frr": 0.1,
                    "far": 0.05,
                    "rho_pool": 0.4,
                    "sensitivity": {
                        "p05": {"f1": 0.68, "frr": 0.05, "far": 0.08},
                        "p10": {"f1": 0.70, "frr": 0.10, "far": 0.05},
                        "p15": {"f1": 0.69, "frr": 0.15, "far": 0.03},
                    },
                    "oof_frr_p10": 0.10,
                }
                for mode in ("mean_oas", "pooled_residuals")
            }
    (root / "ablation.json").write_text(json.dumps(ablation), encoding="utf-8")
    (root / "contract.json").write_text(
        json.dumps({"status": "PASS", "failures": [], "n_profiles": 12, "n_runs": 24, "n_traces": 19200}),
        encoding="utf-8",
    )
    (root / "contract.txt").write_text("verify_signal_lab_contract status=PASS\nfailures: none\n", encoding="utf-8")
    (root / "phase0.json").write_text(
        json.dumps(
            {
                "main": "a9525d2149ba52b041f85a0b27b2b68d370f2184",
                "disk_kib_pre": 18297352,
                "disk_floor_kib": 3145728,
                "python_baseline": "259/259",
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
                "PORTS_8080_8088_CLOSED": True,
            }
        ),
        encoding="utf-8",
    )
    (root / "experiment_summary.json").write_text(
        json.dumps(
            {
                "contrast": {
                    "python": {"n_full": 400, "n_clause": 2453, "law_excluded_full": 0},
                    "receta": {"n_full": 400, "n_clause": 2545, "law_excluded_full": 0},
                    "derecho": {"n_full": 377, "n_clause": 2393, "law_excluded_full": 23},
                },
                "PORTS_8080_8088_CLOSED": True,
            }
        ),
        encoding="utf-8",
    )


class TestCovExpV1Report(unittest.TestCase):
    def test_missing_key_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            payload = json.loads((root / "cells.json").read_text(encoding="utf-8"))
            del payload["cells"][0]["full_800"]["f1"]
            (root / "cells.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_report_contains_eight_required_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            for heading in (
                "## 0.",
                "## 1.",
                "## 2.",
                "## 3.",
                "## 4.",
                "## 5.",
                "## 6.",
                "## 7.",
            ):
                self.assertIn(heading, text)

    def test_master_table_copies_f1_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("0.7", text)
            self.assertIn("Full 800", text)
            self.assertIn("Topic-Only", text)

    def test_ncal_section_copies_mean_std(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("N_cal", text)
            self.assertIn("0.6", text)

    def test_dimension_section_copies_rho(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("0.33", text)
            self.assertIn("top-20", text.lower() + text)

    def test_forensic_section_copies_subtype_rates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("code_snippet", text)
            self.assertIn("short_question", text)
            self.assertIn("near_ood_neighbor", text)

    def test_contract_section_copies_pass_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("verify_signal_lab_contract status=PASS", text)
            self.assertIn("SF_DATA_DIR=", text)

    def test_verdict_section_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("## 7.", text)
            self.assertIn("CI95", text)

    def test_report_includes_fixed_threshold_deltas_and_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("CAL_ONLY p10", text)
            self.assertIn("cov_lda vs diag_v4", text)
            self.assertIn("pooled_residuals", text)
            self.assertIn("assert_holdout_quality", text)
            self.assertIn("ΔAUC vs Cosine (CI95)", text)


if __name__ == "__main__":
    unittest.main()
