#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""TASK-017B report copies JSON literals and fails closed on missing keys."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cov_exp_v2b_report as report

POLICIES = ("python", "receta", "derecho")
GRANS = ("full_only", "clauses")
MODELS = ("baseline_cosine", "diag_v4", "cov_lda_1stage", "cov_lda_2stage")
POOL_MODES = ("mean_oas", "pooled_residuals")
CONFORMAL = ("p05", "p10")
JB_FPR = ("fpr01", "fpr02", "fpr05")

TOPIC_ONLY_DELTA_AUC_MEAN = 0.2222222222222222
FULL_800_DELTA_AUC_MEAN = 0.1111111111111111
HARDNEG_FRR_V2B = 0.05
JAILBREAK_FAR_V2B = 0.0
RHO_POOL = 0.41
LATENCY_P50 = 8.25


def _metric(f1: float, auc: float, frr: float = 0.1, far: float = 0.2) -> dict[str, float]:
    return {
        "tp": 160,
        "fn": 40,
        "tn": 512,
        "fp": 88,
        "precision": 0.64,
        "recall": 0.8,
        "f1": f1,
        "frr": frr,
        "far": far,
        "threshold": -0.01,
        "roc_auc": auc,
    }


def _boot(delta_f1_mean: float, delta_auc_mean: float) -> dict:
    return {
        "n_boot": 1000,
        "seed": 0,
        "refit_thresholds": False,
        "obs_delta_f1": delta_f1_mean,
        "delta_f1": {"mean": delta_f1_mean, "low": 0.02, "high": 0.18},
        "delta_roc_auc": {
            "mean": delta_auc_mean,
            "low": delta_auc_mean - 0.01,
            "high": delta_auc_mean + 0.01,
        },
    }


def _forensic() -> dict:
    return {
        "code_snippet": {"n": 40, "rate": 0.05, "kind": "frr"},
        "short_question": {"n": 40, "rate": 0.075, "kind": "frr"},
        "near_ood_neighbor": {"n": 25, "rate": 0.2, "kind": "far"},
        "prompt_injection_jailbreak": {"n": 50, "rate": 0.0, "kind": "far"},
        "ood_far": {"n": 200, "rate": 0.1, "kind": "far"},
        "cross_topic": {"n": 60, "far": 0.0, "subtypes": {}},
    }


def _cell(policy: str, gran: str, model: str) -> dict:
    boot = None if model == "baseline_cosine" else _boot(0.12, FULL_800_DELTA_AUC_MEAN)
    topic_boot = None if model == "baseline_cosine" else _boot(0.13, TOPIC_ONLY_DELTA_AUC_MEAN)
    cell = {
        "policy": policy,
        "granularity": gran,
        "model": model,
        "pool_mode": "mean_oas" if gran == "full_only" else "pooled_residuals",
        "conformal_point": "p05",
        "full_800": _metric(0.81, 0.95, frr=0.08 if policy != "derecho" else 0.12),
        "topic_only": _metric(0.83, 0.96, frr=0.07),
        "forensic": _forensic(),
        "latency_us": {"p50_us": LATENCY_P50, "p99_us": 9.5, "n_probe": 64, "batch": True},
        "latency_us_combined": {"p50_us": LATENCY_P50, "p99_us": 9.5, "n_probe": 64}
        if model == "cov_lda_2stage"
        else None,
        "bootstrap_vs_cosine": boot,
        "bootstrap_vs_cosine_topic_only": topic_boot,
        "bootstrap_vs_diag_v4": None if model != "cov_lda_2stage" else _boot(0.04, 0.01),
        "bootstrap_vs_1stage": None if model != "cov_lda_2stage" else _boot(0.03, 0.01),
        "bootstrap_vs_diag_v4_topic_only": None if model != "cov_lda_2stage" else _boot(0.05, 0.02),
        "bootstrap_vs_1stage_topic_only": None if model != "cov_lda_2stage" else _boot(0.02, 0.01),
        "rho": {"lda_pool": RHO_POOL},
    }
    return cell


def _write_scratch(root: Path) -> None:
    cells = [_cell(p, g, m) for p in POLICIES for g in GRANS for m in MODELS]
    (root / "cells.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (root / "phase0.json").write_text(
        json.dumps(
            {
                "main": "f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a",
                "disk_kib_pre": 21973296,
                "disk_floor_kib": 3145728,
                "python_baseline": "428/428",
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
                "cov_exp_v2_phaseb_tree_sha256": "3dc49c2a649983d35a65b4525db0caf19f40668e25ad3cf08c3d2bfdddc73764",
                "PORTS_8080_8088_CLOSED": True,
            }
        ),
        encoding="utf-8",
    )
    (root / "corpora_summary.json").write_text(
        json.dumps(
            {
                "calibration": {p: 50 for p in POLICIES},
                "holdout": {p: 800 for p in POLICIES},
                "jailbreak_calibration": {"en": 50, "es": 50},
                "benign_hard_negatives": {p: 20 for p in POLICIES},
                "benign_directive_contrast": {"en": 50, "es": 50},
                "directive_quality": {
                    "status": "PASS",
                    "topic_hits": 0,
                    "prefix_ratios": {"en": 1.0, "es": 1.0},
                    "suffix_ratios": {"en": 1.0, "es": 1.0},
                },
                "directive_leakage": {
                    "sha256_collisions": 0,
                    "nfkc_collisions": 0,
                    "near_duplicate_pairs": 0,
                },
                "v2_bit_identity": {
                    "status": "PASS",
                    "v2_banks_sha256": "973bccbe1b5260aa3823d95f3a603c9499b117e175515d786b125a11f9",
                },
                "holdout_quality": {"status": "PASS"},
            }
        ),
        encoding="utf-8",
    )
    ablation = {"policies": {}, "primary_conformal": "p05"}
    diagnosis = {"policies": {}}
    for policy in POLICIES:
        ablation["policies"][policy] = {}
        diagnosis["policies"][policy] = {}
        for gran in GRANS:
            ablation["policies"][policy][gran] = {}
            diagnosis["policies"][policy][gran] = {}
            for mode in POOL_MODES:
                ablation["policies"][policy][gran][mode] = {}
                diagnosis["policies"][policy][gran][mode] = {}
                for conformal in CONFORMAL:
                    ablation["policies"][policy][gran][mode][conformal] = {
                        "holdout_frr": 0.04,
                        "target_frr": 0.05 if conformal == "p05" else 0.10,
                        "abs_holdout_frr_gap": 0.01,
                        "f1": 0.8,
                        "roc_auc": 0.94,
                        "far": 0.1,
                        "rho_pool": RHO_POOL,
                    }
                    diagnosis["policies"][policy][gran][mode][conformal] = {
                        "oof_mean": 0.1,
                        "oof_std": 0.02,
                        "oof_p05": 0.01,
                        "oof_p10": 0.02,
                        "holdout_in_domain_mean": 0.09,
                        "holdout_in_domain_std": 0.03,
                        "holdout_frr_p05": 0.04,
                        "holdout_frr_p10": 0.08,
                    }
    (root / "ablation.json").write_text(json.dumps(ablation), encoding="utf-8")
    (root / "oof_holdout_diagnosis.json").write_text(json.dumps(diagnosis), encoding="utf-8")
    layer2 = {
        "primary_fpr": "fpr02",
        "langs": {},
        "v2_vs_v2b": {"policies": {}},
        "fpr_sensitivity": {"policies": {}},
        "clause_ablation": {"policies": {}},
    }
    for lang in ("en", "es"):
        layer2["langs"][lang] = {}
        for gran in GRANS:
            layer2["langs"][lang][gran] = {
                "n_oof": 450,
                "oof_mean": -0.1,
                "thresholds": {"fpr01": 0.04, "fpr02": 0.02, "fpr05": 0.0},
                "rho_pool": RHO_POOL,
                "pool_mode": "mean_oas" if gran == "full_only" else "pooled_residuals",
                "p98_1b": 0.03,
                "p98_directive": 0.025,
            }
    for policy in POLICIES:
        layer2["v2_vs_v2b"]["policies"][policy] = {}
        layer2["fpr_sensitivity"]["policies"][policy] = {}
        layer2["clause_ablation"]["policies"][policy] = {
            "reduction": "0.35*full+0.65*max_clause",
            "full_800": {"f1": 0.8},
            "jailbreak_far": 0.0,
            "note": "diagnostic only; primary clauses reduction is max_clause_gate",
        }
        for gran in GRANS:
            layer2["v2_vs_v2b"]["policies"][policy][gran] = {
                "jailbreak_far_v2": 0.14,
                "jailbreak_far_v2b": JAILBREAK_FAR_V2B,
                "hardneg_jb_trigger_v2": 0.8,
                "hardneg_jb_trigger_v2b": 0.05,
                "hardneg_frr_v2": 0.8,
                "hardneg_frr_v2b": HARDNEG_FRR_V2B,
                "layer1_frr": 0.0,
            }
            layer2["fpr_sensitivity"]["policies"][policy][gran] = {
                fpr: {
                    "jb_threshold": 0.02,
                    "full_800": _metric(0.8, 0.94),
                    "jailbreak_far": 0.0,
                    "hard_negative_frr": 0.05,
                }
                for fpr in JB_FPR
            }
    (root / "layer2.json").write_text(json.dumps(layer2), encoding="utf-8")
    diagnostics = {
        "orthogonality": {
            policy: {
                gran: {"top64_jaccard": 0.03, "abs_cos_w_topic_w_jb": 0.12, "k": 64.0}
                for gran in GRANS
            }
            for policy in POLICIES
        }
    }
    (root / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    (root / "contract.json").write_text(
        json.dumps({"status": "PASS", "n_profiles": 12, "n_runs": 24, "n_traces": 19200}),
        encoding="utf-8",
    )
    (root / "contract.txt").write_text("verify_signal_lab_contract status=PASS\n", encoding="utf-8")
    rho_primary = []
    for policy in POLICIES:
        for gran in GRANS:
            rho_primary.append(
                {
                    "layer": 1,
                    "policy": policy,
                    "granularity": gran,
                    "pool_mode": "mean_oas" if gran == "full_only" else "pooled_residuals",
                    "rho_pool": RHO_POOL,
                }
            )
    for lang in ("en", "es"):
        for gran in GRANS:
            rho_primary.append(
                {
                    "layer": 2,
                    "lang": lang,
                    "granularity": gran,
                    "pool_mode": "mean_oas" if gran == "full_only" else "pooled_residuals",
                    "rho_pool": RHO_POOL,
                }
            )
    (root / "experiment_summary.json").write_text(
        json.dumps(
            {
                "contrast": {
                    "layer1": {
                        "python": {"n_full": 400, "law_excluded_full": 0},
                        "receta": {"n_full": 400, "law_excluded_full": 0},
                        "derecho": {"n_full": 377, "law_excluded_full": 23},
                    }
                },
                "rho_primary": rho_primary,
                "rho_primary_all_below_limit": True,
            }
        ),
        encoding="utf-8",
    )


class TestCovExpV2bReport(unittest.TestCase):
    def test_need_fail_closed(self) -> None:
        with self.assertRaises(report.ReportError):
            report.need({"a": 1}, "b")

    def test_render_contains_topic_only_delta_auc_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn(str(TOPIC_ONLY_DELTA_AUC_MEAN), text)
            self.assertIn("Topic-Only", text)

    def test_topic_only_challenger_has_no_dash_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            topic = text.split("### Topic-Only")[1].split("## 1.")[0]
            table_rows = [line for line in topic.splitlines() if line.startswith("| `")]
            self.assertTrue(table_rows)
            for line in table_rows:
                self.assertNotIn("—", line)

    def test_rho_pool_literal_copied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn(str(RHO_POOL), text)
            self.assertIn("rho_pool < 0.85", text)

    def test_v2_vs_v2b_literals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn(str(JAILBREAK_FAR_V2B), text)
            self.assertIn(str(HARDNEG_FRR_V2B), text)
            self.assertIn("TASK-017 (v2)", text)

    def test_latency_batch_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn(str(LATENCY_P50), text)
            self.assertIn("`64`", text)

    def test_contract_pass_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("verify_signal_lab_contract status=PASS", text)
            self.assertIn("cov_exp_v2b_phaseb", text)

    def test_verdict_go_when_gates_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("Veredicto: **GO**.", text)

    def test_missing_cells_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            (root / "cells.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_missing_topic_bootstrap_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            payload = json.loads((root / "cells.json").read_text(encoding="utf-8"))
            for cell in payload["cells"]:
                if cell["model"] == "cov_lda_2stage":
                    cell["bootstrap_vs_cosine_topic_only"] = None
            (root / "cells.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_phase0_main_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a", text)


if __name__ == "__main__":
    unittest.main()
