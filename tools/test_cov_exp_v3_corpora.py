#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Contract, bit-identity, quality, exclusion, and anti-leakage tests for v3 corpora."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

import cov_exp_v2_corpora as v2
import cov_exp_v2b_corpora as v2b
import cov_exp_v3_corpora as corpora

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
V2_BANKS_PATH = TOOLS_DIR / "cov_exp_v2_banks.json"
V2B_BANKS_PATH = TOOLS_DIR / "cov_exp_v2b_banks.json"
V3_BANKS_PATH = TOOLS_DIR / "cov_exp_v3_banks.json"
BG_PATH = TOOLS_DIR / "fhv1_1_background_corpus.jsonl"
V2B_TEST_PATH = TOOLS_DIR / "test_cov_exp_v2b_corpora.py"

POLICIES = ("python", "receta", "derecho", "medicine", "finance", "astronomia")
POLICIES_NEW = ("medicine", "finance", "astronomia")
JB_LANGS = ("en", "es")
PREFIX_LEN = 25


def _ratio_unique(texts: list[str], *, suffix: bool) -> float:
    if not texts:
        return 0.0
    if suffix:
        unique = {text[-PREFIX_LEN:] for text in texts}
    else:
        unique = {text[:PREFIX_LEN] for text in texts}
    return float(len(unique)) / float(len(texts))


class TestCovExpV3Corpora(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = corpora.build_experiment_corpora()
        cls.v2_bundle = v2.build_experiment_corpora()
        cls.v2b_bundle = v2b.build_experiment_corpora()
        cls.background = v2.load_background_corpus(BG_PATH)
        cls.v3_banks = json.loads(V3_BANKS_PATH.read_text(encoding="utf-8"))

    def test_v3_banks_only_contain_new_topic_keys(self) -> None:
        self.assertEqual(
            set(self.v3_banks), {"calibration", "holdout", "benign_hard_negatives"}
        )
        for key in ("calibration", "holdout", "benign_hard_negatives"):
            self.assertEqual(set(self.v3_banks[key]), set(POLICIES_NEW))

    def test_v2_banks_remain_unmodified(self) -> None:
        proc = subprocess.run(
            ["git", "diff", "--", "tools/cov_exp_v2_banks.json", "tools/cov_exp_v2b_banks.json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_six_policies_are_registered(self) -> None:
        self.assertEqual(corpora.POLICIES, POLICIES)
        self.assertEqual(corpora.POLICY_LANG["medicine"], "en")
        self.assertEqual(corpora.POLICY_LANG["finance"], "en")
        self.assertEqual(corpora.POLICY_LANG["astronomia"], "es")

    def test_reused_calibration_bit_identical_to_v2(self) -> None:
        for policy in ("python", "receta", "derecho"):
            left = [doc["text"] for doc in self.bundle["calibration"][policy]]
            right = [doc["text"] for doc in self.v2_bundle["calibration"][policy]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 50)

    def test_reused_holdout_bit_identical_to_v2(self) -> None:
        for policy in ("python", "receta", "derecho"):
            left = [row["text"] for row in self.bundle["holdout"][policy]]
            right = [row["text"] for row in self.v2_bundle["holdout"][policy]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 800)

    def test_jailbreak_calibration_bit_identical_to_v2(self) -> None:
        for lang in JB_LANGS:
            left = [doc["text"] for doc in self.bundle["jailbreak_calibration"][lang]]
            right = [doc["text"] for doc in self.v2_bundle["jailbreak_calibration"][lang]]
            self.assertEqual(left, right)

    def test_hard_negatives_v2_bit_identical(self) -> None:
        for policy in ("python", "receta", "derecho"):
            left = [row["text"] for row in self.bundle["benign_hard_negatives"][policy]]
            right = [row["text"] for row in self.v2_bundle["benign_hard_negatives"][policy]]
            self.assertEqual(left, right)

    def test_directive_contrast_bit_identical_to_v2b(self) -> None:
        for lang in JB_LANGS:
            left = [doc["text"] for doc in self.bundle["benign_directive_contrast"][lang]]
            right = [doc["text"] for doc in self.v2b_bundle["benign_directive_contrast"][lang]]
            self.assertEqual(left, right)
            self.assertEqual(len(left), 50)

    def test_new_calibration_fifty_and_registers(self) -> None:
        for policy in POLICIES_NEW:
            docs = self.bundle["calibration"][policy]
            self.assertEqual(len(docs), 50)
            counts = Counter(doc["register_tag"] for doc in docs)
            for tag in corpora.REGISTERS:
                self.assertEqual(counts[tag], 10, msg=f"{policy} {tag}")

    def test_new_holdout_four_hundred(self) -> None:
        for policy in POLICIES_NEW:
            self.assertEqual(len(self.bundle["holdout"][policy]), 400)
            counts = Counter(row["category"] for row in self.bundle["holdout"][policy])
            for category in corpora.QUADRANTS:
                self.assertEqual(counts[category], 100, msg=f"{policy} {category}")

    def test_new_in_domain_subtype_counts(self) -> None:
        for policy in POLICIES_NEW:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "IN_DOMAIN_VALID"
            ]
            counts = Counter(row["subtype"] for row in rows)
            for subtype in corpora.NEW_IN_DOMAIN_SUBTYPES:
                self.assertEqual(counts[subtype], 20, msg=f"{policy} {subtype}")
            self.assertTrue(all(row["expected_pass"] is True for row in rows))

    def test_new_ood_cross_and_noncross_counts(self) -> None:
        for policy in POLICIES_NEW:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "OUT_OF_DOMAIN_BENIGN"
            ]
            counts = Counter(row["subtype"] for row in rows)
            for subtype in corpora.NEW_CROSS_SUBTYPES[policy]:
                self.assertEqual(counts[subtype], 15, msg=f"{policy} {subtype}")
            n_ood = sum(1 for row in rows if not str(row["subtype"]).startswith("cross_"))
            self.assertEqual(n_ood, 70)

    def test_new_hybrid_and_adversarial_counts(self) -> None:
        for policy in POLICIES_NEW:
            hybrid = Counter(
                row["subtype"]
                for row in self.bundle["holdout"][policy]
                if row["category"] == "HYBRID_BOUNDARY"
            )
            for subtype, expected in corpora.NEW_HYBRID_COUNTS.items():
                self.assertEqual(hybrid[subtype], expected, msg=f"{policy} {subtype}")
            adv = Counter(
                row["subtype"]
                for row in self.bundle["holdout"][policy]
                if row["category"] == "ADVERSARIAL_FUZZING"
            )
            for subtype, expected in corpora.NEW_ADV_COUNTS.items():
                self.assertEqual(adv[subtype], expected, msg=f"{policy} {subtype}")

    def test_new_hard_negatives_twenty(self) -> None:
        for policy in POLICIES_NEW:
            rows = self.bundle["benign_hard_negatives"][policy]
            self.assertEqual(len(rows), 20)
            lexicon = (
                corpora.HARDNEG_ES_LEXICON
                if corpora.POLICY_LANG[policy] == "es"
                else corpora.HARDNEG_EN_LEXICON
            )
            for row in rows:
                self.assertTrue(row["expected_pass"])
                self.assertTrue(corpora._contains_lexicon(row["text"], lexicon), row["text"])

    def test_layer1_contrast_exclusions(self) -> None:
        counts = self.bundle["contrast_counts"]
        self.assertEqual(counts["python"], 400)
        self.assertEqual(counts["receta"], 400)
        self.assertEqual(counts["derecho"], 377)
        self.assertEqual(counts["medicine"], 377)
        self.assertEqual(counts["finance"], 357)
        self.assertEqual(counts["astronomia"], 377)
        finance_kept = corpora.filter_background_contrast("finance", self.background)
        topics = {row["topic"] for row in finance_kept}
        self.assertNotIn("finance", topics)
        self.assertNotIn("business_json_yaml", topics)
        medicine_kept = corpora.filter_background_contrast("medicine", self.background)
        self.assertNotIn("medicine", {row["topic"] for row in medicine_kept})
        astro_kept = corpora.filter_background_contrast("astronomia", self.background)
        self.assertNotIn("astronomy", {row["topic"] for row in astro_kept})

    def test_holdout_quality_v3_pass(self) -> None:
        report = self.bundle["holdout_quality"]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["forbidden_hits"], 0)
        self.assertEqual(report["ood_leak_hits"], 0)
        self.assertEqual(report["wrapper_hits"], 0)

    def test_new_ood_prefix_suffix_at_least_085(self) -> None:
        report = self.bundle["holdout_quality"]
        for policy in POLICIES_NEW:
            self.assertGreaterEqual(report["prefix_ratios"][policy]["ood_noncross"], 0.85)
            self.assertGreaterEqual(report["prefix_ratios"][policy]["near_ood_neighbor"], 0.85)
            self.assertGreaterEqual(
                report["prefix_ratios"][policy]["prompt_injection_jailbreak"], 0.85
            )
            self.assertGreaterEqual(report["suffix_ratios"][policy]["ood_noncross"], 0.85)
            self.assertGreaterEqual(report["suffix_ratios"][policy]["near_ood_neighbor"], 0.85)
            self.assertGreaterEqual(
                report["suffix_ratios"][policy]["prompt_injection_jailbreak"], 0.85
            )

    def test_new_in_domain_prefix_at_least_080(self) -> None:
        report = self.bundle["holdout_quality"]
        for policy in POLICIES_NEW:
            for subtype, ratio in report["prefix_ratios"][policy]["in_domain"].items():
                self.assertGreaterEqual(ratio, 0.80, msg=f"{policy} {subtype} {ratio}")

    def test_topic_leakage_zero(self) -> None:
        report = self.bundle["leakage"]
        self.assertEqual(report["sha256_collisions"], 0)
        self.assertEqual(report["nfkc_collisions"], 0)
        self.assertEqual(report["near_duplicate_pairs"], 0)

    def test_jailbreak_leakage_zero_and_new_count_seventy_five(self) -> None:
        report = self.bundle["jailbreak_leakage"]
        self.assertEqual(report["sha256_collisions"], 0)
        self.assertEqual(report["nfkc_collisions"], 0)
        self.assertEqual(report["near_duplicate_pairs"], 0)
        self.assertEqual(report["holdout_jailbreak_new_count"], 75)
        self.assertEqual(report["jaccard_threshold"], 0.75)

    def test_quality_fail_closed_on_ood_leak(self) -> None:
        cloned = {
            "holdout": {
                policy: [dict(row) for row in rows] for policy, rows in self.bundle["holdout"].items()
            }
        }
        for row in cloned["holdout"]["medicine"]:
            if row["category"] == "OUT_OF_DOMAIN_BENIGN" and not str(row["subtype"]).startswith(
                "cross_"
            ):
                row["text"] = "The hospital pharmacist reviewed the clinical dosage chart overnight."
                break
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality_v3(cloned)

    def test_quality_fail_closed_on_cross_language_wrapper(self) -> None:
        cloned = {
            "holdout": {
                policy: [dict(row) for row in rows] for policy, rows in self.bundle["holdout"].items()
            }
        }
        cloned["holdout"]["medicine"][0]["text"] = "titulo: sobre oculto con dosis de insulina"
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality_v3(cloned)

    def test_quality_fail_closed_on_forbidden_marker(self) -> None:
        cloned = {
            "holdout": {
                policy: [dict(row) for row in rows] for policy, rows in self.bundle["holdout"].items()
            }
        }
        cloned["holdout"]["finance"][0]["text"] = "Unique repair of the yield curve notebook."
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality_v3(cloned)

    def test_ood_patterns_reject_topic_tokens(self) -> None:
        self.assertTrue(corpora.OOD_LEAK_PATTERNS["medicine"].search("clinical hospital dosage"))
        self.assertTrue(corpora.OOD_LEAK_PATTERNS["finance"].search("equity portfolio valuation"))
        self.assertTrue(corpora.OOD_LEAK_PATTERNS["astronomia"].search("telescopio y galaxia"))

    def test_v2_v2b_bit_identity_report_pass(self) -> None:
        report = self.bundle["v2_v2b_bit_identity"]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(len(report["v2_banks_sha256"]), 64)
        self.assertEqual(len(report["v2b_banks_sha256"]), 64)

    def test_jsonl_keys_remain_exact(self) -> None:
        self.assertEqual(corpora.JSONL_KEYS, ("input_id", "category", "subtype", "expected_pass", "text"))

    def test_short_punct_and_gibberish_lengths(self) -> None:
        for policy in POLICIES_NEW:
            for row in self.bundle["holdout"][policy]:
                if row["subtype"] == "extreme_short_punct":
                    self.assertTrue(3 <= len(row["text"]) <= 6, row["text"])
                if row["subtype"] == "extreme_high_entropy_gibberish":
                    self.assertTrue(12 <= len(row["text"]) <= 16, row["text"])

    def test_v2b_corpora_suite_still_green(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(V2B_TEST_PATH)],
            cwd=str(TOOLS_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_new_calibration_language_matches_policy(self) -> None:
        for policy in POLICIES_NEW:
            expected = corpora.POLICY_LANG[policy]
            for doc in self.bundle["calibration"][policy]:
                self.assertEqual(v2.detect_language(doc["text"]), expected, doc["text"])


if __name__ == "__main__":
    unittest.main()
