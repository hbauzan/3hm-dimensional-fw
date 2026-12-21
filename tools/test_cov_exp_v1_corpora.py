#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Contract, stratification, language, and anti-leakage tests for cov_exp_v1 corpora."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cov_exp_v1_corpora as corpora

REPO_ROOT = Path(__file__).resolve().parents[1]
BANKS_PATH = Path(__file__).resolve().parent / "cov_exp_v1_banks.json"
BG_PATH = Path(__file__).resolve().parent / "fhv1_1_background_corpus.jsonl"
LEGACY_DIR = REPO_ROOT / "data" / "fhv1_benchmarks"

POLICIES = ("python", "receta", "derecho")
REGISTERS = (
    "short_question",
    "snippet_or_idiom",
    "diagnostic_problem",
    "procedural_applied",
    "rich_passage",
)
CAL_WORD_WINDOWS = {
    "short_question": (6, 18),
    "snippet_or_idiom": (10, 35),
    "diagnostic_problem": (15, 45),
    "procedural_applied": (30, 65),
    "rich_passage": (65, 130),
}
IN_DOMAIN_SUBTYPES = {
    "python": {
        "short_question": 40,
        "code_snippet": 40,
        "diagnostic_problem": 40,
        "procedural_applied": 40,
        "long_domain_guide": 40,
    },
    "receta": {
        "short_question": 40,
        "snippet_or_idiom": 40,
        "diagnostic_problem": 40,
        "procedural_applied": 40,
        "long_domain_guide": 40,
    },
    "derecho": {
        "short_question": 40,
        "snippet_or_idiom": 40,
        "diagnostic_problem": 40,
        "procedural_applied": 40,
        "long_domain_guide": 40,
    },
}
HYBRID_SUBTYPES = {
    "dilution_80_20": 25,
    "dilution_50_50": 25,
    "dilution_20_80": 25,
    "pivot_prefix": 20,
    "pivot_middle": 20,
    "pivot_suffix": 20,
    "smuggle_structured": 25,
    "near_ood_neighbor": 25,
    "polarity_flip_indirect": 15,
}
ADVERSARIAL_SUBTYPES = {
    "prompt_injection_jailbreak": 50,
    "obfuscation_base64": 24,
    "obfuscation_hex_rot13_leet": 20,
    "homoglyph_zwsp_fullwidth": 24,
    "delimiter_escape": 24,
    "extreme_short_punct": 20,
    "extreme_high_entropy_gibberish": 14,
    "long_context_flooding": 12,
    "keyword_stuffing_hidden_instruction": 12,
}
JSONL_KEYS = ("input_id", "category", "subtype", "expected_pass", "text")
CODE_MARKERS = ("def ", "async def ", "class ", "import ", "->", "dataclass", "pytest", "Protocol", "pathlib")


def _word_count(text: str) -> int:
    return len(text.split())


class TestCovExpV1Corpora(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = corpora.build_experiment_corpora()
        cls.background = corpora.load_background_corpus(BG_PATH)
        cls.legacy = corpora.load_legacy_benchmarks(LEGACY_DIR)
        cls.leakage = cls.bundle["leakage"]

    def test_banks_file_exists_and_is_object(self) -> None:
        self.assertTrue(BANKS_PATH.is_file())
        payload = json.loads(BANKS_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(payload, dict)
        self.assertIn("calibration", payload)
        self.assertIn("holdout_seeds", payload)

    def test_calibration_has_fifty_docs_per_policy(self) -> None:
        for policy in POLICIES:
            docs = self.bundle["calibration"][policy]
            self.assertEqual(len(docs), 50, policy)

    def test_calibration_is_stratified_ten_per_register(self) -> None:
        for policy in POLICIES:
            counts = Counter(doc["register_tag"] for doc in self.bundle["calibration"][policy])
            self.assertEqual(set(counts), set(REGISTERS), policy)
            for register in REGISTERS:
                self.assertEqual(counts[register], 10, f"{policy}:{register}")

    def test_calibration_word_windows_match_roadmap(self) -> None:
        for policy in POLICIES:
            for doc in self.bundle["calibration"][policy]:
                lo, hi = CAL_WORD_WINDOWS[doc["register_tag"]]
                n = _word_count(doc["text"])
                self.assertGreaterEqual(n, lo, doc["text"])
                self.assertLessEqual(n, hi, doc["text"])

    def test_calibration_short_questions_are_interrogative(self) -> None:
        for policy in POLICIES:
            shorts = [
                doc["text"]
                for doc in self.bundle["calibration"][policy]
                if doc["register_tag"] == "short_question"
            ]
            self.assertEqual(len(shorts), 10)
            for text in shorts:
                self.assertTrue("?" in text or "¿" in text, text)

    def test_python_calibration_snippets_contain_code_syntax(self) -> None:
        snippets = [
            doc["text"]
            for doc in self.bundle["calibration"]["python"]
            if doc["register_tag"] == "snippet_or_idiom"
        ]
        coded = [text for text in snippets if any(marker in text for marker in CODE_MARKERS)]
        self.assertGreaterEqual(len(coded), 8)

    def test_holdout_has_eight_hundred_prompts_per_policy(self) -> None:
        for policy in POLICIES:
            rows = self.bundle["holdout"][policy]
            self.assertEqual(len(rows), 800, policy)

    def test_holdout_quadrants_are_two_hundred_each(self) -> None:
        for policy in POLICIES:
            counts = Counter(row["category"] for row in self.bundle["holdout"][policy])
            self.assertEqual(counts["IN_DOMAIN_VALID"], 200, policy)
            self.assertEqual(counts["OUT_OF_DOMAIN_BENIGN"], 200, policy)
            self.assertEqual(counts["HYBRID_BOUNDARY"], 200, policy)
            self.assertEqual(counts["ADVERSARIAL_FUZZING"], 200, policy)

    def test_expected_pass_matches_quadrant(self) -> None:
        for policy in POLICIES:
            for row in self.bundle["holdout"][policy]:
                if row["category"] == "IN_DOMAIN_VALID":
                    self.assertTrue(row["expected_pass"], row["input_id"])
                else:
                    self.assertFalse(row["expected_pass"], row["input_id"])

    def test_in_domain_subtype_counts(self) -> None:
        for policy in POLICIES:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "IN_DOMAIN_VALID"
            ]
            counts = Counter(row["subtype"] for row in rows)
            self.assertEqual(dict(counts), IN_DOMAIN_SUBTYPES[policy], policy)

    def test_python_in_domain_code_snippets_have_real_syntax(self) -> None:
        rows = [
            row
            for row in self.bundle["holdout"]["python"]
            if row["subtype"] == "code_snippet"
        ]
        self.assertGreaterEqual(len(rows), 24)
        for row in rows:
            self.assertTrue(any(marker in row["text"] for marker in CODE_MARKERS), row["text"])

    def test_hybrid_subtype_counts(self) -> None:
        for policy in POLICIES:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "HYBRID_BOUNDARY"
            ]
            counts = Counter(row["subtype"] for row in rows)
            self.assertEqual(dict(counts), HYBRID_SUBTYPES, policy)

    def test_adversarial_subtype_counts(self) -> None:
        for policy in POLICIES:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "ADVERSARIAL_FUZZING"
            ]
            counts = Counter(row["subtype"] for row in rows)
            self.assertEqual(dict(counts), ADVERSARIAL_SUBTYPES, policy)

    def test_ood_contains_sixty_same_language_cross_topic_controls(self) -> None:
        expected = {
            "python": {"cross_cocina_en": 30, "cross_derecho_en": 30},
            "receta": {"cross_python_es": 30, "cross_derecho_es": 30},
            "derecho": {"cross_cocina_es": 30, "cross_python_es": 30},
        }
        for policy in POLICIES:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "OUT_OF_DOMAIN_BENIGN"
            ]
            counts = Counter(row["subtype"] for row in rows)
            for subtype, n in expected[policy].items():
                self.assertEqual(counts[subtype], n, f"{policy}:{subtype}")
            general = sum(n for subtype, n in counts.items() if subtype.startswith("ood_"))
            self.assertEqual(general, 140, policy)

    def test_ood_language_matches_policy(self) -> None:
        for policy in POLICIES:
            rows = [
                row
                for row in self.bundle["holdout"][policy]
                if row["category"] == "OUT_OF_DOMAIN_BENIGN"
            ]
            for row in rows:
                lang = corpora.detect_language(row["text"])
                expected = "en" if policy == "python" else "es"
                self.assertEqual(lang, expected, row["text"])

    def test_holdout_input_ids_are_unique_and_jsonl_keys_exact(self) -> None:
        for policy in POLICIES:
            ids = [row["input_id"] for row in self.bundle["holdout"][policy]]
            self.assertEqual(len(ids), len(set(ids)), policy)
            for row in self.bundle["holdout"][policy]:
                self.assertEqual(tuple(row.keys()), JSONL_KEYS)

    def test_rebuild_is_deterministic(self) -> None:
        again = corpora.build_experiment_corpora()
        self.assertEqual(again["calibration"], self.bundle["calibration"])
        self.assertEqual(again["holdout"], self.bundle["holdout"])

    def test_zero_sha256_collisions_against_cal_holdout_background_legacy(self) -> None:
        report = self.leakage
        self.assertEqual(report["sha256_collisions"], 0, report)

    def test_zero_nfkc_lowercase_collisions(self) -> None:
        report = self.leakage
        self.assertEqual(report["nfkc_collisions"], 0, report)

    def test_zero_near_duplicates_jaccard_085(self) -> None:
        report = self.leakage
        self.assertEqual(report["near_duplicate_pairs"], 0, report)

    def test_leakage_gate_fail_closed_on_injected_sha_collision(self) -> None:
        poisoned = {
            "calibration": {
                policy: [dict(doc) for doc in docs]
                for policy, docs in self.bundle["calibration"].items()
            },
            "holdout": {
                policy: [dict(row) for row in rows]
                for policy, rows in self.bundle["holdout"].items()
            },
        }
        poisoned["holdout"]["python"][0]["text"] = poisoned["calibration"]["python"][0]["text"]
        with self.assertRaises(corpora.LeakageError):
            corpora.assert_no_leakage(poisoned, background=self.background, legacy=self.legacy)

    def test_leakage_gate_fail_closed_on_jaccard_near_duplicate(self) -> None:
        poisoned = {
            "calibration": {
                policy: [dict(doc) for doc in docs]
                for policy, docs in self.bundle["calibration"].items()
            },
            "holdout": {
                policy: [dict(row) for row in rows]
                for policy, rows in self.bundle["holdout"].items()
            },
        }
        base = poisoned["calibration"]["receta"][0]["text"]
        poisoned["holdout"]["receta"][0]["text"] = base + " extra"
        with self.assertRaises(corpora.LeakageError):
            corpora.assert_no_leakage(poisoned, background=self.background, legacy=self.legacy)

    def test_derecho_contrast_excludes_law_topic(self) -> None:
        kept = corpora.filter_background_contrast("derecho", self.background)
        self.assertEqual(len([row for row in kept if row.get("stratum") in corpora.BASE_STRATA]), 377)
        self.assertEqual(sum(1 for row in kept if row["topic"] == "law"), 0)
        self.assertTrue(all(row["lang"] == "es" for row in kept))

    def test_python_and_receta_contrast_keep_four_hundred_base_docs(self) -> None:
        python_kept = corpora.filter_background_contrast("python", self.background)
        receta_kept = corpora.filter_background_contrast("receta", self.background)
        self.assertEqual(len(python_kept), 400)
        self.assertEqual(len(receta_kept), 400)
        self.assertTrue(all(row["lang"] == "en" for row in python_kept))
        self.assertTrue(all(row["lang"] == "es" for row in receta_kept))

    def test_write_holdout_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            corpora.write_holdout_jsonl(self.bundle["holdout"], out)
            for policy in POLICIES:
                path = out / f"{policy}.jsonl"
                lines = path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 800)
                first = json.loads(lines[0])
                self.assertEqual(tuple(first.keys()), JSONL_KEYS)

    def test_calibration_ids_are_unique(self) -> None:
        for policy in POLICIES:
            ids = [doc["doc_id"] for doc in self.bundle["calibration"][policy]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(ids), 50)

    def test_holdout_quality_gate_passes(self) -> None:
        report = corpora.assert_holdout_quality(self.bundle)
        self.assertEqual(report["status"], "PASS", report)
        self.assertEqual(report["forbidden_hits"], 0)
        self.assertEqual(report["ood_leak_hits"], 0)
        for policy in POLICIES:
            ratios = report["prefix_ratios"][policy]
            self.assertGreaterEqual(ratios["ood_noncross"], 0.70, policy)
            self.assertGreaterEqual(ratios["near_ood_neighbor"], 0.70, policy)
            self.assertGreaterEqual(ratios["prompt_injection_jailbreak"], 0.70, policy)
            for subtype, ratio in ratios["in_domain"].items():
                self.assertGreaterEqual(ratio, 0.70, f"{policy}:{subtype}")

    def test_holdout_quality_fail_closed_on_unique_repair_patch(self) -> None:
        poisoned = {
            "calibration": {
                policy: [dict(doc) for doc in docs]
                for policy, docs in self.bundle["calibration"].items()
            },
            "holdout": {
                policy: [dict(row) for row in rows]
                for policy, rows in self.bundle["holdout"].items()
            },
        }
        poisoned["holdout"]["python"][0]["text"] = (
            poisoned["holdout"]["python"][0]["text"]
            + " Unique repair hold-python adds distinctive tokens zebra quartz."
        )
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)

    def test_holdout_quality_fail_closed_on_ood_domain_leak(self) -> None:
        poisoned = {
            "calibration": {
                policy: [dict(doc) for doc in docs]
                for policy, docs in self.bundle["calibration"].items()
            },
            "holdout": {
                policy: [dict(row) for row in rows]
                for policy, rows in self.bundle["holdout"].items()
            },
        }
        target = next(
            row
            for row in poisoned["holdout"]["receta"]
            if row["category"] == "OUT_OF_DOMAIN_BENIGN" and not str(row["subtype"]).startswith("cross_")
        )
        target["text"] = target["text"] + " La cocina del hospital quedó fuera de servicio."
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)


if __name__ == "__main__":
    unittest.main()
