#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""TASK-017 report copies JSON literals and fails closed on missing keys."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cov_exp_v2_report as report

POLICIES = ("python", "receta", "derecho")
GRANS = ("full_only", "clauses")
MODELS = ("baseline_cosine", "diag_v4", "cov_lda_1stage", "cov_lda_2stage")
POOL_MODES = ("mean_oas", "pooled_residuals", "balanced_pooled_oas")
CONFORMAL = ("p05", "p10")
JB_FPR = ("fpr01", "fpr02", "fpr05")

TOPIC_ONLY_DELTA_AUC_MEAN = 0.2222222222222222
FULL_800_DELTA_AUC_MEAN = 0.1111111111111111
HARDNEG_FRR_PYTHON_FULL_2STAGE = 0.8
JAILBREAK_FAR_1STAGE = 0.76
JAILBREAK_FAR_2STAGE = 0.0
ABLATION_HOLDOUT_FRR = 0.015
ABLATION_ABS_GAP = 0.035
COMBINED_P50 = 12.911470548715442
LAYER1_P50 = 4.01043871534057
F1_LITERAL = 0.7142857142857142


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
        "threshold": -0.011317952452142016,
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
        "prompt_injection_jailbreak": {"n": 50, "rate": 0.14, "kind": "far"},
        "ood_far": {"n": 200, "rate": 0.1, "kind": "far"},
        "cross_topic": {
            "n": 60,
            "far": 0.0,
            "subtypes": {"cross_cocina_en": {"n": 30, "rate": 0.0, "kind": "far"}},
        },
    }


def _cell(policy: str, gran: str, model: str) -> dict:
    f1 = F1_LITERAL if model == "cov_lda_2stage" else 0.65
    auc = 0.82 if model == "cov_lda_2stage" else 0.94
    boot_full = None if model == "baseline_cosine" else _boot(0.1, FULL_800_DELTA_AUC_MEAN)
    boot_topic = None if model == "baseline_cosine" else _boot(0.12, TOPIC_ONLY_DELTA_AUC_MEAN)
    combined = None
    if model == "cov_lda_2stage":
        combined = {
            "p50_us": COMBINED_P50,
            "p99_us": 15.968751540640369,
            "n": 800,
            "n_probe": 32,
            "repeats": 21,
            "granularity": gran,
        }
    return {
        "policy": policy,
        "model": model,
        "granularity": gran,
        "pool_mode": "balanced_pooled_oas" if model.startswith("cov_lda") else None,
        "conformal_point": "p05" if model.startswith("cov_lda") else None,
        "profile_id": f"{policy}-{model}",
        "thresholds": {"p05": -0.01, "p10": 0.03},
        "operating_threshold": -0.01,
        "full_800": _metric(f1, auc, frr=0.2 if model == "cov_lda_2stage" else 0.015),
        "topic_only": _metric(f1 + 0.01, auc + 0.01),
        "oracle": {"label": "[ORACLE_UPPER_BOUND]", "f1": 0.99},
        "latency_us": {"p50_us": LAYER1_P50, "p99_us": 4.658875695895404, "n": 64, "repeats": 21},
        "latency_us_combined": combined,
        "bootstrap_vs_cosine": boot_full,
        "bootstrap_vs_cosine_topic_only": boot_topic,
        "bootstrap_vs_1stage": _boot(0.05, -0.12) if model == "cov_lda_2stage" else None,
        "bootstrap_vs_diag_v4": _boot(0.04, -0.11) if model in ("cov_lda_1stage", "cov_lda_2stage") else None,
        "oof_holdout_diagnosis": {
            "oof_mean": 0.13,
            "oof_std": 0.06,
            "oof_p05": -0.01,
            "oof_p10": 0.03,
            "holdout_in_domain_mean": 0.11,
            "holdout_in_domain_std": 0.05,
            "holdout_frr_p05": 0.015,
            "holdout_frr_p10": 0.085,
        },
        "holdout_frr": 0.015,
        "rho": {"lda_pool": 0.96, "n_eff": 88.88888888888889},
        "forensic": _forensic(),
    }


def _ablation_row(pool_mode: str, conformal: str) -> dict:
    target = 0.05 if conformal == "p05" else 0.10
    holdout_frr = ABLATION_HOLDOUT_FRR if pool_mode == "balanced_pooled_oas" and conformal == "p05" else 0.11
    return {
        "pool_mode": pool_mode,
        "conformal_point": conformal,
        "holdout_frr": holdout_frr,
        "target_frr": target,
        "abs_holdout_frr_gap": abs(holdout_frr - target) if not (
            pool_mode == "balanced_pooled_oas" and conformal == "p05"
        ) else ABLATION_ABS_GAP,
        "f1": 0.65,
        "roc_auc": 0.94,
        "far": 0.34,
        "rho_pool": 0.96,
        "thresholds": {"p05": -0.01, "p10": 0.03},
    }


def _hardneg(frr: float) -> dict:
    return {"n": 20, "frr": frr, "jb_trigger_rate": frr, "layer1_frr": 0.0}


def _fixture_dir(root: Path) -> None:
    cells = []
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                cells.append(_cell(policy, gran, model))
    (root / "cells.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")

    ablation = {
        "primary_pool_mode": "balanced_pooled_oas",
        "primary_conformal": "p05",
        "policies": {},
    }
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
                    ablation["policies"][policy][gran][mode][conformal] = _ablation_row(mode, conformal)
                    diagnosis["policies"][policy][gran][mode][conformal] = {
                        "oof_mean": 0.13,
                        "oof_std": 0.06,
                        "oof_p05": -0.01,
                        "oof_p10": 0.03,
                        "holdout_in_domain_mean": 0.11,
                        "holdout_in_domain_std": 0.05,
                        "holdout_frr_p05": 0.015,
                        "holdout_frr_p10": 0.085,
                    }
    (root / "ablation.json").write_text(json.dumps(ablation), encoding="utf-8")
    (root / "oof_holdout_diagnosis.json").write_text(json.dumps(diagnosis), encoding="utf-8")

    layer2 = {
        "primary_fpr": "fpr02",
        "langs": {
            lang: {
                gran: {
                    "n_contrast_full": 400,
                    "n_contrast_clause": 2453,
                    "n_oof": 400,
                    "oof_mean": -0.18,
                    "oof_std": 0.09,
                    "thresholds": {"fpr01": 0.03, "fpr02": 0.005, "fpr05": -0.02},
                    "rho_pool": 1.0,
                    "n_eff": 88.88888888888889,
                    "exclude_law": False,
                }
                for gran in GRANS
            }
            for lang in ("en", "es")
        },
        "jailbreak_far": {
            "policies": {
                policy: {
                    gran: {
                        "n": 50,
                        "far_1stage": JAILBREAK_FAR_1STAGE if policy == "python" else 0.02,
                        "far_2stage": JAILBREAK_FAR_2STAGE if policy == "python" else 0.0,
                        "jb_trigger_rate_2stage": 0.98,
                    }
                    for gran in GRANS
                }
                for policy in POLICIES
            }
        },
        "hard_negative_frr": {
            "policies": {
                policy: {
                    gran: {
                        "1stage": _hardneg(0.0),
                        "2stage": _hardneg(
                            HARDNEG_FRR_PYTHON_FULL_2STAGE
                            if policy == "python" and gran == "full_only"
                            else 0.05
                        ),
                    }
                    for gran in GRANS
                }
                for policy in POLICIES
            }
        },
        "fpr_sensitivity": {
            "policies": {
                policy: {
                    gran: {
                        key: {
                            "jb_threshold": 0.01,
                            "full_800": _metric(0.71, 0.82),
                            "jailbreak_far": 0.02 if key == "fpr01" else 0.0,
                            "hard_negative_frr": 0.8,
                        }
                        for key in JB_FPR
                    }
                    for gran in GRANS
                }
                for policy in POLICIES
            }
        },
        "orthogonality": {
            policy: {
                gran: {
                    "top64_jaccard": 0.03225806451612903,
                    "abs_cos_w_topic_w_jb": 0.2611742801744415,
                    "k": 64.0,
                }
                for gran in GRANS
            }
            for policy in POLICIES
        },
        "latency_combined": {
            "policies": {
                policy: {
                    gran: {
                        "p50_us": COMBINED_P50,
                        "p99_us": 15.968751540640369,
                        "n": 800,
                        "n_probe": 32,
                        "repeats": 21,
                        "granularity": gran,
                    }
                    for gran in GRANS
                }
                for policy in POLICIES
            }
        },
        "clause_ablation": {
            "policies": {
                policy: {
                    "reduction": "0.35*full+0.65*max_clause",
                    "full_800": _metric(0.78, 0.94),
                    "jailbreak_far": 0.2,
                    "note": "diagnostic only; primary clauses reduction is max_clause_gate",
                }
                for policy in POLICIES
            }
        },
    }
    (root / "layer2.json").write_text(json.dumps(layer2), encoding="utf-8")
    (root / "diagnostics.json").write_text(
        json.dumps(
            {
                "orthogonality": layer2["orthogonality"],
                "contrast": {
                    "layer1": {
                        "python": {"n_full": 400, "n_clause": 2453, "law_excluded_full": 0},
                        "receta": {"n_full": 400, "n_clause": 2545, "law_excluded_full": 0},
                        "derecho": {"n_full": 377, "n_clause": 2393, "law_excluded_full": 23},
                    },
                    "layer2": {
                        "en": {
                            "n_full": 400,
                            "n_clause": 2453,
                            "law_excluded_full": 0,
                            "exclude_law": False,
                        },
                        "es": {
                            "n_full": 400,
                            "n_clause": 2545,
                            "law_excluded_full": 0,
                            "exclude_law": False,
                        },
                    },
                },
                "latency_combined": layer2["latency_combined"],
            }
        ),
        encoding="utf-8",
    )
    (root / "corpora_summary.json").write_text(
        json.dumps(
            {
                "calibration": {"python": 50, "receta": 50, "derecho": 50},
                "holdout": {"python": 800, "receta": 800, "derecho": 800},
                "jailbreak_calibration": {"en": 50, "es": 50},
                "benign_hard_negatives": {"python": 20, "receta": 20, "derecho": 20},
                "leakage": {
                    "sha256_collisions": 0,
                    "nfkc_collisions": 0,
                    "near_duplicate_pairs": 0,
                    "register_counts": {
                        policy: {
                            "short_question": 10,
                            "snippet_or_idiom": 10,
                            "diagnostic_problem": 10,
                            "procedural_applied": 10,
                            "rich_passage": 10,
                        }
                        for policy in POLICIES
                    },
                },
                "jailbreak_leakage": {
                    "sha256_collisions": 0,
                    "nfkc_collisions": 0,
                    "near_duplicate_pairs": 0,
                    "jailbreak_calibration_counts": {"en": 50, "es": 50},
                    "holdout_jailbreak_count": 150,
                    "jaccard_threshold": 0.75,
                },
                "contrast_counts": {"python": 400, "receta": 400, "derecho": 377},
                "registers": {
                    policy: {
                        "short_question": 10,
                        "snippet_or_idiom": 10,
                        "diagnostic_problem": 10,
                        "procedural_applied": 10,
                        "rich_passage": 10,
                    }
                    for policy in POLICIES
                },
                "holdout_quality": {
                    "status": "PASS",
                    "failures": [],
                    "forbidden_hits": 0,
                    "ood_leak_hits": 0,
                    "wrapper_hits": 0,
                    "prefix_ratios": {
                        policy: {
                            "ood_noncross": 1.0,
                            "near_ood_neighbor": 0.96,
                            "prompt_injection_jailbreak": 1.0,
                            "in_domain": {"short_question": 0.95},
                        }
                        for policy in POLICIES
                    },
                    "suffix_ratios": {
                        policy: {
                            "ood_noncross": 1.0,
                            "near_ood_neighbor": 1.0,
                            "prompt_injection_jailbreak": 1.0,
                        }
                        for policy in POLICIES
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "phase0.json").write_text(
        json.dumps(
            {
                "main": "cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6",
                "disk_kib_pre": 24729096,
                "disk_floor_kib": 3145728,
                "python_baseline": "338/338",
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
                "PORTS_8080_8088_CLOSED": True,
            }
        ),
        encoding="utf-8",
    )
    (root / "contract.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "failures": [],
                "n_profiles": 12,
                "n_runs": 24,
                "n_traces": 19200,
                "root": "/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v2_phaseb",
            }
        ),
        encoding="utf-8",
    )
    (root / "contract.txt").write_text(
        "verify_signal_lab_contract status=PASS\n"
        "root=/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v2_phaseb\n"
        "n_profiles=12 n_runs=24 n_traces=19200\n"
        "failures: none\n",
        encoding="utf-8",
    )
    (root / "experiment_summary.json").write_text(
        json.dumps(
            {
                "PORTS_8080_8088_CLOSED": True,
                "primary": {
                    "pool_mode": "balanced_pooled_oas",
                    "conformal_point": "p05",
                    "jb_fpr": "fpr02",
                    "layer1_grans": ["full_only", "clauses"],
                },
                "contrast": {
                    "layer1": {
                        "python": {"n_full": 400, "n_clause": 2453, "law_excluded_full": 0},
                        "receta": {"n_full": 400, "n_clause": 2545, "law_excluded_full": 0},
                        "derecho": {"n_full": 377, "n_clause": 2393, "law_excluded_full": 23},
                    }
                },
                "n_profiles": 12,
                "n_runs": 24,
                "n_traces": 19200,
            }
        ),
        encoding="utf-8",
    )


def _section(text: str, heading: str, nxt: str | None) -> str:
    start = text.index(heading)
    end = text.index(nxt) if nxt else len(text)
    return text[start:end]


class TestCovExpV2Report(unittest.TestCase):
    def test_missing_key_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            payload = json.loads((root / "cells.json").read_text(encoding="utf-8"))
            del payload["cells"][0]["full_800"]["f1"]
            (root / "cells.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_missing_json_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            (root / "layer2.json").unlink()
            with self.assertRaises(report.ReportError):
                report.render_report(root)

    def test_topic_only_includes_delta_auc_when_bootstrap_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            topic = _section(text, "### Topic-Only", "## 1.")
            self.assertIn("ΔAUC vs Cosine (CI95)", topic)
            self.assertIn(str(TOPIC_ONLY_DELTA_AUC_MEAN), topic)
            self.assertNotIn(str(FULL_800_DELTA_AUC_MEAN), topic)

    def test_topic_only_delta_auc_is_not_emdash_when_bootstrap_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            topic = _section(text, "### Topic-Only", "## 1.")
            for line in topic.splitlines():
                if "`diag_v4`" in line or "`cov_lda_1stage`" in line or "`cov_lda_2stage`" in line:
                    cells = [part.strip() for part in line.strip("|").split("|")]
                    self.assertGreaterEqual(len(cells), 7)
                    self.assertNotEqual(cells[6], "—")
                    self.assertIn(str(TOPIC_ONLY_DELTA_AUC_MEAN), cells[6])

    def test_master_table_copies_f1_literal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn(str(F1_LITERAL), text)
            self.assertIn("Full 800", text)
            self.assertIn("Topic-Only", text)
            self.assertIn("cov_lda_2stage vs diag_v4", text)
            self.assertIn("cov_lda_2stage vs 1-Stage", text)

    def test_sections_0_through_6_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            for heading in ("## 0.", "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
                self.assertIn(heading, text)

    def test_ablation_uses_holdout_frr_not_oof_frr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            section = _section(text, "## 3.", "## 4.")
            self.assertIn("holdout_frr", section)
            self.assertIn(str(ABLATION_HOLDOUT_FRR), section)
            self.assertIn(str(ABLATION_ABS_GAP), section)
            self.assertIn("|holdout_frr", section.replace(" ", ""))
            self.assertNotIn("oof_frr_p10", section)
            self.assertIn("balanced_pooled_oas", section)
            self.assertIn("mean_oas", section)
            self.assertIn("pooled_residuals", section)
            self.assertIn("p05", section)
            self.assertIn("p10", section)

    def test_contract_pass_appears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("verify_signal_lab_contract status=PASS", text)
            self.assertIn(
                "SF_DATA_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v2_phaseb",
                text,
            )

    def test_primary_frozen_appears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("balanced_pooled_oas", text)
            self.assertIn("p05", text)
            lowered = text.lower()
            self.assertTrue("congelad" in lowered or "frozen" in lowered)

    def test_hardneg_frr_appears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            section = _section(text, "## 4.", "## 5.")
            self.assertIn(str(HARDNEG_FRR_PYTHON_FULL_2STAGE), section)
            self.assertIn("hard", section.lower())
            verdict = _section(text, "## 6.", None)
            self.assertIn(str(HARDNEG_FRR_PYTHON_FULL_2STAGE), verdict)

    def test_jailbreak_far_before_after_appears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            section = _section(text, "## 4.", "## 5.")
            self.assertIn(str(JAILBREAK_FAR_1STAGE), section)
            self.assertIn(str(JAILBREAK_FAR_2STAGE), section)
            self.assertIn("fpr01", section)
            self.assertIn("fpr02", section)
            self.assertIn("fpr05", section)

    def test_2stage_latency_uses_combined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            full = _section(text, "### Full 800", "### cov_lda_2stage vs diag_v4")
            two_stage_lines = [
                line
                for line in full.splitlines()
                if line.startswith("|") and "`cov_lda_2stage`" in line
            ]
            self.assertTrue(two_stage_lines)
            for line in two_stage_lines:
                self.assertIn(str(COMBINED_P50), line)
                self.assertNotIn(str(LAYER1_P50), line)

    def test_phase0_and_corpus_literals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            self.assertIn("cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6", text)
            self.assertIn("24729096", text)
            self.assertIn("assert_holdout_quality", text)
            section = _section(text, "## 2.", "## 3.")
            self.assertIn("`50`", section)
            self.assertIn("`800`", section)
            self.assertIn("`20`", section)
            self.assertIn("jailbreak", section.lower())

    def test_no_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            text = report.render_report(root)
            for token in ("TODO", "TBD", "FIXME", "unimplemented", "PLACEHOLDER", "lorem"):
                self.assertNotIn(token, text)

    def test_missing_topic_only_delta_auc_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture_dir(root)
            payload = json.loads((root / "cells.json").read_text(encoding="utf-8"))
            for cell in payload["cells"]:
                if cell["model"] == "cov_lda_2stage":
                    del cell["bootstrap_vs_cosine_topic_only"]["delta_roc_auc"]
                    break
            (root / "cells.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(report.ReportError):
                report.render_report(root)


if __name__ == "__main__":
    unittest.main()
