#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""TASK-018 report copies JSON literals and fails closed on missing keys."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cov_exp_v3_report as report

POLICIES = ("python", "receta", "derecho", "medicine", "finance", "astronomia")
GRANS = ("full_only", "clauses")
MODELS = ("baseline_cosine", "diag_v4", "cov_lda_1stage", "cov_lda_2stage")
POOL_MODES = ("mean_oas", "pooled_residuals")
CONFORMAL = ("p05", "p10")
JB_FPR = ("fpr01", "fpr02", "fpr05")

TOPIC_ONLY_DELTA_AUC_MEAN = 0.2222222222222222
FULL_DELTA_AUC_MEAN = 0.1111111111111111
RHO_POOL = 0.41
LATENCY_P50 = 8.25


def _metric(f1: float, auc: float, frr: float = 0.1, far: float = 0.2) -> dict[str, float]:
    return {
        "tp": 80,
        "fn": 20,
        "tn": 240,
        "fp": 60,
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
        "code_snippet": {"n": 0, "rate": None, "kind": "frr"},
        "snippet_or_idiom": {"n": 20, "rate": 0.05, "kind": "frr"},
        "short_question": {"n": 20, "rate": 0.075, "kind": "frr"},
        "near_ood_neighbor": {"n": 14, "rate": 0.2, "kind": "far"},
        "prompt_injection_jailbreak": {"n": 25, "rate": 0.0, "kind": "far"},
        "ood_far": {"n": 100, "rate": 0.1, "kind": "far"},
        "cross_topic": {"n": 30, "far": 0.0, "subtypes": {}},
    }


def _cell(policy: str, gran: str, model: str) -> dict:
    boot = None if model == "baseline_cosine" else _boot(0.12, FULL_DELTA_AUC_MEAN)
    topic_boot = None if model == "baseline_cosine" else _boot(0.13, TOPIC_ONLY_DELTA_AUC_MEAN)
    return {
        "policy": policy,
        "granularity": gran,
        "model": model,
        "pool_mode": "mean_oas" if gran == "full_only" else "pooled_residuals",
        "conformal_point": "p05",
        "full_800": _metric(0.81, 0.95),
        "topic_only": _metric(0.83, 0.96),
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


def _pairs() -> dict:
    out = {}
    for i, left in enumerate(POLICIES):
        for right in POLICIES[i + 1 :]:
            key = f"{left}__{right}"
            out[key] = {
                gran: {
                    "top64_jaccard": 0.12,
                    "abs_cos_w_i_w_j": 0.08,
                    "same_language": True,
                    "lang_left": "en",
                    "lang_right": "en",
                }
                for gran in GRANS
            }
    return out


def _write_scratch(root: Path) -> None:
    cells = [_cell(p, g, m) for p in POLICIES for g in GRANS for m in MODELS]
    (root / "cells.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (root / "phase0.json").write_text(
        json.dumps(
            {
                "main": "057192e789c27cf6f7771e9ecea8b57878a77c4f",
                "disk_kib_pre": 22389492,
                "disk_floor_kib": 3145728,
                "python_baseline": "494/494",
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
                "cov_exp_v2b_phaseb_tree_sha256": "525cd86b7c0c62e0fb89f7af7982a0f2023e0fd097b8254ff71fe48ce9f19a98",
                "PORTS_8080_8088_CLOSED": True,
            }
        ),
        encoding="utf-8",
    )
    hold_n = {p: (800 if p in ("python", "receta", "derecho") else 400) for p in POLICIES}
    contrast_n = {
        "python": 400,
        "receta": 400,
        "derecho": 377,
        "medicine": 377,
        "finance": 357,
        "astronomia": 377,
    }
    excl = {"python": 0, "receta": 0, "derecho": 23, "medicine": 23, "finance": 43, "astronomia": 23}
    (root / "corpora_summary.json").write_text(
        json.dumps(
            {
                "calibration": {p: 50 for p in POLICIES},
                "holdout": hold_n,
                "jailbreak_calibration": {"en": 50, "es": 50},
                "benign_hard_negatives": {p: 20 for p in POLICIES},
                "benign_directive_contrast": {"en": 50, "es": 50},
                "v2_v2b_bit_identity": {
                    "status": "PASS",
                    "v2_banks_sha256": "a" * 64,
                    "v2b_banks_sha256": "b" * 64,
                },
                "holdout_quality": {
                    "status": "PASS",
                    "forbidden_hits": 0,
                    "ood_leak_hits": 0,
                    "wrapper_hits": 0,
                },
                "leakage": {"sha256_collisions": 0, "nfkc_collisions": 0, "near_duplicate_pairs": 0},
                "jailbreak_leakage": {
                    "sha256_collisions": 0,
                    "nfkc_collisions": 0,
                    "near_duplicate_pairs": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    ablation = {"policies": {}}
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
                        "holdout_frr": 0.05,
                        "target_frr": 0.05,
                        "abs_holdout_frr_gap": 0.0,
                        "f1": 0.8,
                        "roc_auc": 0.9,
                        "far": 0.1,
                        "rho_pool": RHO_POOL,
                    }
                    diagnosis["policies"][policy][gran][mode][conformal] = {
                        "oof_mean": 0.1,
                        "oof_std": 0.02,
                        "oof_p05": 0.01,
                        "oof_p10": 0.02,
                        "holdout_in_domain_mean": 0.11,
                        "holdout_in_domain_std": 0.03,
                        "holdout_frr_p05": 0.04,
                        "holdout_frr_p10": 0.08,
                    }
    (root / "ablation.json").write_text(json.dumps(ablation), encoding="utf-8")
    (root / "oof_holdout_diagnosis.json").write_text(json.dumps(diagnosis), encoding="utf-8")
    jb_far = {"policies": {}}
    hard = {"policies": {}}
    sens = {"policies": {}}
    for policy in POLICIES:
        jb_far["policies"][policy] = {}
        hard["policies"][policy] = {}
        sens["policies"][policy] = {}
        for gran in GRANS:
            jb_far["policies"][policy][gran] = {
                "n": 25,
                "far_1stage": 0.2,
                "far_2stage": 0.0,
                "jb_trigger_rate_2stage": 1.0,
            }
            hard["policies"][policy][gran] = {
                "2stage": {"jb_trigger_rate": 0.05, "layer1_frr": 0.0, "frr": 0.05, "n": 20}
            }
            sens["policies"][policy][gran] = {
                fpr: {
                    "jb_threshold": 0.3,
                    "full_800": _metric(0.8, 0.9),
                    "jailbreak_far": 0.0,
                    "hard_negative_frr": 0.05,
                }
                for fpr in JB_FPR
            }
    (root / "layer2.json").write_text(
        json.dumps(
            {
                "primary_fpr": "fpr02",
                "jailbreak_far": jb_far,
                "hard_negative_frr": hard,
                "fpr_sensitivity": sens,
            }
        ),
        encoding="utf-8",
    )
    vs_jb = {
        policy: {gran: {"top64_jaccard": 0.1, "abs_cos_w_topic_w_jb": 0.07, "k": 64} for gran in GRANS}
        for policy in POLICIES
    }
    (root / "diagnostics.json").write_text(
        json.dumps({"orthogonality": {"vs_jb": vs_jb, "topic_pairs": _pairs()}}),
        encoding="utf-8",
    )
    (root / "contract.json").write_text(
        json.dumps({"status": "PASS", "n_profiles": 24, "n_runs": 48, "n_traces": 28800}),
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
                "rho_primary": rho_primary,
                "rho_primary_all_below_limit": True,
                "contrast": {
                    "layer1": {
                        policy: {"n_full": contrast_n[policy], "excluded_full": excl[policy]}
                        for policy in POLICIES
                    }
                },
            }
        ),
        encoding="utf-8",
    )


class TestCovExpV3Report(unittest.TestCase):
    def test_report_copies_topic_only_delta_auc_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn(str(TOPIC_ONLY_DELTA_AUC_MEAN), text)
            self.assertNotIn("—", text)

    def test_report_includes_six_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            for policy in POLICIES:
                self.assertIn(f"`{policy}`", text)

    def test_report_includes_phase0_v2b_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("525cd86b7c0c62e0fb89f7af7982a0f2023e0fd097b8254ff71fe48ce9f19a98", text)

    def test_report_includes_finance_exclusion_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("`357`", text)
            self.assertIn("`43`", text)

    def test_report_includes_fifteen_topic_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("`python__receta`", text)
            self.assertIn("`finance__astronomia`", text)

    def test_report_compares_medicine_finance_vs_python_hardneg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("medicine jb_trigger", text)
            self.assertIn("finance jb_trigger", text)

    def test_report_includes_fpr02_and_fpr05(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("`fpr02`", text)
            self.assertIn("`fpr05`", text)

    def test_missing_cell_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            payload = json.loads((root / "cells.json").read_text(encoding="utf-8"))
            payload["cells"] = payload["cells"][1:]
            (root / "cells.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_missing_bootstrap_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            payload = json.loads((root / "cells.json").read_text(encoding="utf-8"))
            for cell in payload["cells"]:
                if cell["model"] == "cov_lda_2stage":
                    cell["bootstrap_vs_cosine_topic_only"] = None
                    break
            (root / "cells.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_contract_section_and_task019_verdict_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("verify_signal_lab_contract status=PASS", text)
            self.assertIn("TASK-019", text)
            self.assertIn("28800", text)

    def test_rho_table_lists_sixteen_primary_fits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_scratch(root)
            text = report.render_report(root)
            self.assertIn("16/16", text)


if __name__ == "__main__":
    unittest.main()
