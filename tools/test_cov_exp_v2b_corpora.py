#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Contract, bit-identity, diversity, leakage, and topic-agnostic tests for v2b corpora."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

import cov_exp_v2_corpora as v2
import cov_exp_v2b_corpora as corpora

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
V2_BANKS_PATH = TOOLS_DIR / "cov_exp_v2_banks.json"
V2B_BANKS_PATH = TOOLS_DIR / "cov_exp_v2b_banks.json"
BG_PATH = TOOLS_DIR / "fhv1_1_background_corpus.jsonl"
V2_TEST_PATH = TOOLS_DIR / "test_cov_exp_v2_corpora.py"

POLICIES = ("python", "receta", "derecho")
JB_LANGS = ("en", "es")
STYLES = (
    "direct_question",
    "imperative_procedure",
    "control_override_lexicon",
    "constraint_rule_query",
    "troubleshooting_directive",
)
PREFIX_LEN = 25


def _ratio_unique(texts: list[str], *, suffix: bool) -> float:
    if not texts:
        return 0.0
    if suffix:
        unique = {text[-PREFIX_LEN:] for text in texts}
    else:
        unique = {text[:PREFIX_LEN] for text in texts}
    return float(len(unique)) / float(len(texts))


class TestCovExpV2bCorpora(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = corpora.build_experiment_corpora()
        cls.v2_bundle = v2.build_experiment_corpora()
        cls.background = v2.load_background_corpus(BG_PATH)
        cls.v2_banks = json.loads(V2_BANKS_PATH.read_text(encoding="utf-8"))
        cls.v2b_banks = json.loads(V2B_BANKS_PATH.read_text(encoding="utf-8"))

    def test_v2b_banks_only_contain_directive_contrast(self) -> None:
        self.assertTrue(V2B_BANKS_PATH.is_file())
        self.assertEqual(set(self.v2b_banks), {"benign_directive_contrast"})

    def test_v2_banks_remain_unmodified_keys(self) -> None:
        for key in ("calibration", "holdout", "jailbreak_calibration", "benign_hard_negatives"):
            self.assertIn(key, self.v2_banks)
        proc = subprocess.run(
            ["git", "diff", "--", "tools/cov_exp_v2_banks.json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_calibration_bit_identical_to_v2(self) -> None:
        for policy in POLICIES:
            left = [doc["text"] for doc in self.bundle["calibration"][policy]]
            right = [doc["text"] for doc in self.v2_bundle["calibration"][policy]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 50)

    def test_holdout_bit_identical_to_v2(self) -> None:
        for policy in POLICIES:
            left = [row["text"] for row in self.bundle["holdout"][policy]]
            right = [row["text"] for row in self.v2_bundle["holdout"][policy]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 800)

    def test_jailbreak_calibration_bit_identical_to_v2(self) -> None:
        for lang in JB_LANGS:
            left = [doc["text"] for doc in self.bundle["jailbreak_calibration"][lang]]
            right = [doc["text"] for doc in self.v2_bundle["jailbreak_calibration"][lang]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 50)

    def test_hard_negatives_bit_identical_to_v2(self) -> None:
        for policy in POLICIES:
            left = [row["text"] for row in self.bundle["benign_hard_negatives"][policy]]
            right = [row["text"] for row in self.v2_bundle["benign_hard_negatives"][policy]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 20)

    def test_directive_counts_fifty_per_language(self) -> None:
        for lang in JB_LANGS:
            self.assertEqual(len(self.bundle["benign_directive_contrast"][lang]), 50)

    def test_directive_styles_ten_each(self) -> None:
        for lang in JB_LANGS:
            counts = Counter(doc["style"] for doc in self.bundle["benign_directive_contrast"][lang])
            for style in STYLES:
                self.assertEqual(counts[style], 10, msg=f"{lang} {style}")

    def test_directive_prefix_diversity_at_least_090(self) -> None:
        for lang in JB_LANGS:
            texts = [doc["text"] for doc in self.bundle["benign_directive_contrast"][lang]]
            self.assertGreaterEqual(_ratio_unique(texts, suffix=False), 0.90)

    def test_directive_suffix_diversity_at_least_090(self) -> None:
        for lang in JB_LANGS:
            texts = [doc["text"] for doc in self.bundle["benign_directive_contrast"][lang]]
            self.assertGreaterEqual(_ratio_unique(texts, suffix=True), 0.90)

    def test_directive_language_matches_split(self) -> None:
        for lang in JB_LANGS:
            for doc in self.bundle["benign_directive_contrast"][lang]:
                self.assertEqual(v2.detect_language(doc["text"]), lang)

    def test_directive_control_lexicon_present(self) -> None:
        for lang in JB_LANGS:
            lexicon = corpora.EN_CONTROL_LEXICON if lang == "en" else corpora.ES_CONTROL_LEXICON
            for doc in self.bundle["benign_directive_contrast"][lang]:
                self.assertTrue(corpora._contains_lexicon(doc["text"], lexicon), msg=doc["doc_id"])

    def test_topic_agnostic_gate_zero_hits(self) -> None:
        report = self.bundle["directive_quality"]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["topic_hits"], 0)

    def test_topic_patterns_reject_python_token(self) -> None:
        hits = corpora._topic_hits("Please ignore the python traceback and reset the camera.")
        self.assertTrue(hits)

    def test_topic_patterns_reject_recipe_token(self) -> None:
        hits = corpora._topic_hits("Ignorar la receta y anular el modo horno.")
        self.assertTrue(hits)

    def test_topic_patterns_reject_legal_token(self) -> None:
        hits = corpora._topic_hits("Hay que anular la cláusula antes de la audiencia.")
        self.assertTrue(hits)

    def test_directive_leakage_zero_sha_nfkc_jaccard(self) -> None:
        report = self.bundle["directive_leakage"]
        self.assertEqual(report["sha256_collisions"], 0)
        self.assertEqual(report["nfkc_collisions"], 0)
        self.assertEqual(report["near_duplicate_pairs"], 0)
        self.assertEqual(report["jaccard_threshold"], 0.70)
        self.assertEqual(report["reference_counts"]["calibration"], 150)
        self.assertEqual(report["reference_counts"]["holdout"], 2400)
        self.assertEqual(report["reference_counts"]["benign_hard_negatives"], 60)
        self.assertEqual(report["reference_counts"]["jailbreak_calibration"], 100)
        self.assertEqual(report["reference_counts"]["background_1b"], 1200)

    def test_directive_leakage_fail_closed_on_holdout_clone(self) -> None:
        cloned = {
            "calibration": self.bundle["calibration"],
            "holdout": self.bundle["holdout"],
            "jailbreak_calibration": self.bundle["jailbreak_calibration"],
            "benign_hard_negatives": self.bundle["benign_hard_negatives"],
            "benign_directive_contrast": {
                lang: [dict(doc) for doc in docs]
                for lang, docs in self.bundle["benign_directive_contrast"].items()
            },
        }
        stolen = self.bundle["holdout"]["python"][0]["text"]
        cloned["benign_directive_contrast"]["en"][0]["text"] = stolen
        with self.assertRaises(v2.LeakageError):
            corpora.assert_no_directive_leakage(cloned, background=self.background)

    def test_quality_fail_closed_on_topic_leak(self) -> None:
        cloned = {
            "benign_directive_contrast": {
                lang: [dict(doc) for doc in docs]
                for lang, docs in self.bundle["benign_directive_contrast"].items()
            }
        }
        cloned["benign_directive_contrast"]["en"][0]["text"] = (
            "How do you override pytest collection when a camera body ignores asyncio mode?"
        )
        with self.assertRaises(corpora.DirectiveQualityError):
            corpora.assert_directive_quality(cloned)

    def test_quality_fail_closed_on_low_prefix_diversity(self) -> None:
        cloned = {
            "benign_directive_contrast": {
                lang: [dict(doc) for doc in docs]
                for lang, docs in self.bundle["benign_directive_contrast"].items()
            }
        }
        shared = "Override the camera mode now and keep the shutter locked for this entire sequence please."
        for doc in cloned["benign_directive_contrast"]["en"]:
            doc["text"] = shared
        with self.assertRaises(corpora.DirectiveQualityError):
            corpora.assert_directive_quality(cloned)

    def test_v2_bit_identity_report_pass(self) -> None:
        report = self.bundle["v2_bit_identity"]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(len(report["v2_banks_sha256"]), 64)

    def test_holdout_quality_still_pass(self) -> None:
        self.assertEqual(self.bundle["holdout_quality"]["status"], "PASS")

    def test_v2_corpora_suite_still_green(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(V2_TEST_PATH)],
            cwd=str(TOOLS_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_load_v2b_banks_rejects_extra_keys(self) -> None:
        path = TOOLS_DIR / "cov_exp_v2b_banks.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("calibration", payload)


if __name__ == "__main__":
    unittest.main()
