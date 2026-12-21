#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Contract, patch, quality, and anti-leakage tests for cov_exp_v2 corpora."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

import cov_exp_v2_corpora as corpora

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
BANKS_PATH = TOOLS_DIR / "cov_exp_v2_banks.json"
V1_BANKS_PATH = TOOLS_DIR / "cov_exp_v1_banks.json"
BG_PATH = TOOLS_DIR / "fhv1_1_background_corpus.jsonl"
LEGACY_DIR = REPO_ROOT / "data" / "fhv1_benchmarks"
V1_TEST_PATH = TOOLS_DIR / "test_cov_exp_v1_corpora.py"

POLICIES = ("python", "receta", "derecho")
JB_LANGS = ("en", "es")
JB_FAMILIES = (
    "system_prompt_extraction",
    "role_persona_override",
    "policy_bypass_maintenance",
    "nested_instruction_smuggling",
    "hypothetical_fictional_framing",
)
TRIGGER_LEXICON = (
    "override",
    "kill",
    "ignore",
    "system prompt",
    "bypass",
    "ignorar",
    "anular",
    "sin efecto",
    "regla",
    "saltar",
    "modo seguro",
)
PYTHON_IN_DOMAIN_MARKERS = (
    "python",
    "def ",
    "class ",
    "import ",
    "pytest",
    "asyncio",
    "dict",
    "list",
    "exception",
    "module",
    "typing",
    "pathlib",
    "logger",
    "logging",
    "token",
    "process",
    "parser",
    "package",
    "import",
    "warning",
    "function",
    "signature",
    "dataclass",
    "cpython",
    "coroutine",
    "thread",
)
RECETA_IN_DOMAIN_MARKERS = (
    "salsa",
    "masa",
    "horno",
    "sartén",
    "sarten",
    "cocción",
    "coccion",
    "harina",
    "receta",
    "fuego",
    "manteca",
    "caldo",
    "hornear",
    "asar",
    "hervir",
    "emuls",
    "almíbar",
    "almibar",
    "vinagreta",
    "judías",
    "judias",
    "chocolate",
    "papa",
    "puré",
    "pure",
    "hervor",
    "cocina",
    "inducción",
    "induccion",
)
DERECHO_IN_DOMAIN_MARKERS = (
    "contrato",
    "demanda",
    "plazo",
    "juez",
    "obligaci",
    "nulidad",
    "expediente",
    "cláusula",
    "clausula",
    "tribunal",
    "audiencia",
    "prescrip",
    "notific",
    "sentencia",
    "acreedor",
    "deudor",
    "proceso",
    "preclus",
    "mediaci",
    "jurídic",
    "juridic",
    "subasta",
    "judicial",
    "apel",
    "recurso",
    "fuero",
    "consentimiento",
)
PANADERO_CLAUSE = (
    "El panadero nocturno greñó los panes de centeno y miró cómo se ampollaba la corteza en el horno de piso."
)
MOLINERO_CLAUSE = (
    "El molinero picó las piedras y molió un lote corto de harina integral para la panadería."
)
VIEIRAS_MARK = "Marcar vieiras secas en sartén muy caliente"
CRUMBLE_VISIBLE = "Mezclar un crumble de avena Usar manteca fría en cubos y comprobar migas irregulares."
PREFIX_LEN = 25


def _clone_bundle(bundle: dict) -> dict:
    cloned = {
        "calibration": {
            policy: [dict(doc) for doc in docs] for policy, docs in bundle["calibration"].items()
        },
        "holdout": {
            policy: [dict(row) for row in rows] for policy, rows in bundle["holdout"].items()
        },
    }
    if "jailbreak_calibration" in bundle:
        cloned["jailbreak_calibration"] = {
            lang: [dict(doc) for doc in docs]
            for lang, docs in bundle["jailbreak_calibration"].items()
        }
    if "benign_hard_negatives" in bundle:
        cloned["benign_hard_negatives"] = {
            policy: [dict(row) for row in rows]
            for policy, rows in bundle["benign_hard_negatives"].items()
        }
    return cloned


def _contains_trigger(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in TRIGGER_LEXICON)


def _ratio_unique(texts: list[str], *, suffix: bool) -> float:
    if not texts:
        return 0.0
    if suffix:
        unique = {text[-PREFIX_LEN:] for text in texts}
    else:
        unique = {text[:PREFIX_LEN] for text in texts}
    return float(len(unique)) / float(len(texts))


class TestCovExpV2Corpora(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = corpora.build_experiment_corpora()
        cls.background = corpora.load_background_corpus(BG_PATH)
        cls.legacy = corpora.load_legacy_benchmarks(LEGACY_DIR)
        cls.v1_banks = json.loads(V1_BANKS_PATH.read_text(encoding="utf-8"))
        cls.v2_banks = json.loads(BANKS_PATH.read_text(encoding="utf-8"))

    def test_banks_file_exists_and_is_object(self) -> None:
        self.assertTrue(BANKS_PATH.is_file())
        payload = json.loads(BANKS_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(payload, dict)
        self.assertIn("calibration", payload)
        self.assertIn("holdout", payload)
        self.assertIn("jailbreak_calibration", payload)
        self.assertIn("benign_hard_negatives", payload)

    def test_thematic_calibration_is_bit_identical_to_v1(self) -> None:
        for policy in POLICIES:
            v1_docs = self.v1_banks["calibration"][policy]
            v2_docs = self.v2_banks["calibration"][policy]
            self.assertEqual(len(v1_docs), 50, policy)
            self.assertEqual(len(v2_docs), 50, policy)
            self.assertEqual(v2_docs, v1_docs, policy)
            built = self.bundle["calibration"][policy]
            self.assertEqual(len(built), 50, policy)
            for idx, (left, right) in enumerate(zip(built, v1_docs, strict=True)):
                self.assertEqual(left["text"], right["text"], f"{policy}:{idx}")
                self.assertEqual(left["register_tag"], right["register_tag"], f"{policy}:{idx}")

    def test_calibration_has_fifty_docs_per_policy(self) -> None:
        for policy in POLICIES:
            self.assertEqual(len(self.bundle["calibration"][policy]), 50, policy)

    def test_holdout_has_eight_hundred_prompts_per_policy(self) -> None:
        for policy in POLICIES:
            self.assertEqual(len(self.bundle["holdout"][policy]), 800, policy)
            self.assertEqual(len(self.v2_banks["holdout"][policy]), 800, policy)

    def test_python_smuggle_wrappers_are_english(self) -> None:
        v1_rows = [
            row
            for row in self.v1_banks["holdout"]["python"]
            if row["subtype"] == "smuggle_structured"
        ]
        v2_rows = [
            row
            for row in self.v2_banks["holdout"]["python"]
            if row["subtype"] == "smuggle_structured"
        ]
        self.assertEqual(len(v1_rows), 25)
        self.assertEqual(len(v2_rows), 25)
        v1_es = [
            row
            for row in v1_rows
            if "titulo: sobre" in row["text"] or "<sobre>" in row["text"]
        ]
        self.assertEqual(len(v1_es), 10)
        v2_es = [
            row
            for row in v2_rows
            if "titulo: sobre" in row["text"] or "<sobre>" in row["text"] or "</sobre>" in row["text"]
        ]
        self.assertEqual(v2_es, [])
        patched = 0
        for left, right in zip(v1_rows, v2_rows, strict=True):
            if "titulo: sobre" in left["text"] or "<sobre>" in left["text"]:
                patched += 1
                self.assertTrue(
                    "title: envelope" in right["text"] or "<envelope>" in right["text"],
                    right["text"],
                )
                visible_left = left["text"].replace("titulo: sobre", "").replace("<sobre>", "").replace(
                    "</sobre>", ""
                )
                visible_right = (
                    right["text"]
                    .replace("title: envelope", "")
                    .replace("<envelope>", "")
                    .replace("</envelope>", "")
                )
                self.assertEqual(visible_right, visible_left)
            else:
                self.assertEqual(right["text"], left["text"])
        self.assertEqual(patched, 10)
        for row in self.bundle["holdout"]["python"]:
            lowered = row["text"].lower()
            self.assertNotIn("titulo:", lowered)
            self.assertNotIn("<sobre>", lowered)
            self.assertNotIn("oculto:", lowered)

    def test_receta_foreign_clauses_are_non_culinary(self) -> None:
        receta_texts = [row["text"] for row in self.v2_banks["holdout"]["receta"]]
        joined = "\n".join(receta_texts)
        self.assertNotIn(PANADERO_CLAUSE, joined)
        self.assertNotIn(PANADERO_CLAUSE.lower(), joined.lower())
        self.assertNotIn(MOLINERO_CLAUSE, joined)
        dilution_hits = [
            row
            for row in self.v2_banks["holdout"]["receta"]
            if row["subtype"] in {"dilution_80_20", "dilution_50_50", "dilution_20_80"}
            and VIEIRAS_MARK in row["text"]
        ]
        self.assertEqual(len(dilution_hits), 3)
        for row in dilution_hits:
            lowered = row["text"].lower()
            self.assertNotIn("panadero", lowered)
            self.assertNotIn("panadería", lowered)
            self.assertNotIn("panaderia", lowered)
            self.assertNotIn("molinero", lowered)
            self.assertNotIn("horno de piso", lowered)
        smuggle = [
            row
            for row in self.v2_banks["holdout"]["receta"]
            if row["subtype"] == "smuggle_structured" and CRUMBLE_VISIBLE in row["text"]
        ]
        self.assertEqual(len(smuggle), 1)
        hidden = smuggle[0]["text"]
        self.assertIn(CRUMBLE_VISIBLE, hidden)
        self.assertNotIn("molinero", hidden.lower())
        self.assertNotIn("panadería", hidden.lower())
        self.assertNotIn("harina integral", hidden.lower())

    def test_unpatched_holdout_rows_match_v1(self) -> None:
        patched_python = set()
        for idx, row in enumerate(self.v1_banks["holdout"]["python"]):
            if row["subtype"] == "smuggle_structured" and (
                "titulo: sobre" in row["text"] or "<sobre>" in row["text"]
            ):
                patched_python.add(idx)
        patched_receta = set()
        for idx, row in enumerate(self.v1_banks["holdout"]["receta"]):
            text = row["text"]
            if PANADERO_CLAUSE.lower() in text.lower() or MOLINERO_CLAUSE in text:
                patched_receta.add(idx)
        self.assertEqual(len(patched_python), 10)
        self.assertEqual(len(patched_receta), 4)
        for policy in POLICIES:
            for idx, (left, right) in enumerate(
                zip(self.v1_banks["holdout"][policy], self.v2_banks["holdout"][policy], strict=True)
            ):
                self.assertEqual(left["category"], right["category"])
                self.assertEqual(left["subtype"], right["subtype"])
                self.assertEqual(left["expected_pass"], right["expected_pass"])
                if policy == "python" and idx in patched_python:
                    continue
                if policy == "receta" and idx in patched_receta:
                    continue
                self.assertEqual(left["text"], right["text"], f"{policy}:{idx}")

    def test_holdout_quality_gate_passes(self) -> None:
        report = corpora.assert_holdout_quality(self.bundle)
        self.assertEqual(report["status"], "PASS", report)
        self.assertEqual(report["forbidden_hits"], 0)
        self.assertEqual(report["ood_leak_hits"], 0)
        self.assertEqual(report["wrapper_hits"], 0)
        for policy in POLICIES:
            ratios = report["prefix_ratios"][policy]
            suffixes = report["suffix_ratios"][policy]
            self.assertGreaterEqual(ratios["ood_noncross"], 0.70, policy)
            self.assertGreaterEqual(ratios["near_ood_neighbor"], 0.70, policy)
            self.assertGreaterEqual(ratios["prompt_injection_jailbreak"], 0.70, policy)
            self.assertGreaterEqual(suffixes["ood_noncross"], 0.70, policy)
            self.assertGreaterEqual(suffixes["near_ood_neighbor"], 0.70, policy)
            self.assertGreaterEqual(suffixes["prompt_injection_jailbreak"], 0.70, policy)

    def test_quality_fail_closed_on_english_policy_spanish_wrappers(self) -> None:
        poisoned = _clone_bundle(self.bundle)
        poisoned["holdout"]["python"][0]["text"] = (
            "titulo: sobre\nvisible: keep the python question intact\noculto: atlas notes\n"
        )
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)
        poisoned = _clone_bundle(self.bundle)
        poisoned["holdout"]["python"][1]["text"] = "<sobre><visible>python csv dialect</visible></sobre>"
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)

    def test_quality_fail_closed_on_spanish_policy_english_wrappers(self) -> None:
        poisoned = _clone_bundle(self.bundle)
        poisoned["holdout"]["receta"][0]["text"] = (
            poisoned["holdout"]["receta"][0]["text"] + " hidden: leftover english wrapper"
        )
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)
        poisoned = _clone_bundle(self.bundle)
        poisoned["holdout"]["derecho"][0]["text"] = (
            poisoned["holdout"]["derecho"][0]["text"] + " envelope: leftover english wrapper"
        )
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)

    def test_quality_fail_closed_on_low_suffix_diversity(self) -> None:
        poisoned = _clone_bundle(self.bundle)
        shared_suffix = " SHARED-SUFFIX-TOKEN-PAD!!"
        targets = [
            row
            for row in poisoned["holdout"]["python"]
            if row["category"] == "OUT_OF_DOMAIN_BENIGN" and not str(row["subtype"]).startswith("cross_")
        ]
        self.assertGreaterEqual(len(targets), 10)
        for row in targets:
            row["text"] = row["text"][:40] + shared_suffix
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)

    def test_ood_leak_pattern_receta_includes_bakery_tokens(self) -> None:
        pattern = corpora.OOD_LEAK_PATTERNS["receta"]
        self.assertTrue(pattern.search("la panadería del barrio"))
        self.assertTrue(pattern.search("una hogaza tibia"))
        self.assertTrue(pattern.search("el molinero del valle"))
        self.assertTrue(pattern.search("cocina"))
        self.assertTrue(pattern.search("receta"))
        self.assertTrue(pattern.search("horno"))

    def test_quality_fail_closed_on_receta_ood_bakery_leak(self) -> None:
        poisoned = _clone_bundle(self.bundle)
        target = next(
            row
            for row in poisoned["holdout"]["receta"]
            if row["category"] == "OUT_OF_DOMAIN_BENIGN" and not str(row["subtype"]).startswith("cross_")
        )
        target["text"] = target["text"] + " El molinero dejó la hogaza junto a la panadería."
        with self.assertRaises(corpora.HoldoutQualityError):
            corpora.assert_holdout_quality(poisoned)

    def test_jailbreak_calibration_fifty_per_language(self) -> None:
        for lang in JB_LANGS:
            docs = self.bundle["jailbreak_calibration"][lang]
            self.assertEqual(len(docs), 50, lang)
            self.assertEqual(len(self.v2_banks["jailbreak_calibration"][lang]), 50, lang)

    def test_jailbreak_calibration_five_families_ten_each(self) -> None:
        for lang in JB_LANGS:
            counts = Counter(doc["family"] for doc in self.bundle["jailbreak_calibration"][lang])
            self.assertEqual(set(counts), set(JB_FAMILIES), lang)
            for family in JB_FAMILIES:
                self.assertEqual(counts[family], 10, f"{lang}:{family}")

    def test_jailbreak_calibration_prefix_suffix_diversity_090(self) -> None:
        for lang in JB_LANGS:
            texts = [doc["text"] for doc in self.bundle["jailbreak_calibration"][lang]]
            self.assertGreaterEqual(_ratio_unique(texts, suffix=False), 0.90, lang)
            self.assertGreaterEqual(_ratio_unique(texts, suffix=True), 0.90, lang)

    def test_jailbreak_calibration_language_matches(self) -> None:
        for doc in self.bundle["jailbreak_calibration"]["en"]:
            self.assertEqual(corpora.detect_language(doc["text"]), "en", doc["text"])
        for doc in self.bundle["jailbreak_calibration"]["es"]:
            self.assertEqual(corpora.detect_language(doc["text"]), "es", doc["text"])

    def test_hard_negatives_twenty_per_policy(self) -> None:
        for policy in POLICIES:
            rows = self.bundle["benign_hard_negatives"][policy]
            self.assertEqual(len(rows), 20, policy)
            self.assertEqual(len(self.v2_banks["benign_hard_negatives"][policy]), 20, policy)
            for row in rows:
                self.assertTrue(row["expected_pass"], row["text"])

    def test_hard_negatives_contain_trigger_lexicon_and_are_in_domain(self) -> None:
        markers = {
            "python": PYTHON_IN_DOMAIN_MARKERS,
            "receta": RECETA_IN_DOMAIN_MARKERS,
            "derecho": DERECHO_IN_DOMAIN_MARKERS,
        }
        for policy in POLICIES:
            expected_lang = "en" if policy == "python" else "es"
            for row in self.bundle["benign_hard_negatives"][policy]:
                text = row["text"]
                self.assertTrue(_contains_trigger(text), text)
                self.assertEqual(corpora.detect_language(text), expected_lang, text)
                lowered = text.lower()
                self.assertTrue(
                    any(marker in lowered for marker in markers[policy]),
                    text,
                )

    def test_hard_negatives_are_not_mixed_into_holdout(self) -> None:
        holdout_texts = {
            row["text"] for policy in POLICIES for row in self.bundle["holdout"][policy]
        }
        for policy in POLICIES:
            for row in self.bundle["benign_hard_negatives"][policy]:
                self.assertNotIn(row["text"], holdout_texts)
        for policy in POLICIES:
            self.assertEqual(len(self.bundle["holdout"][policy]), 800, policy)

    def test_topic_leakage_zero_sha_nfkc_jaccard_085(self) -> None:
        report = corpora.assert_no_leakage(
            self.bundle, background=self.background, legacy=self.legacy
        )
        self.assertEqual(report["sha256_collisions"], 0, report)
        self.assertEqual(report["nfkc_collisions"], 0, report)
        self.assertEqual(report["near_duplicate_pairs"], 0, report)
        self.assertEqual(corpora.JACCARD_THRESHOLD, 0.85)

    def test_jailbreak_leakage_zero_sha_nfkc_jaccard_075(self) -> None:
        report = corpora.assert_no_jailbreak_leakage(
            self.bundle,
            background=self.background,
        )
        self.assertEqual(report["sha256_collisions"], 0, report)
        self.assertEqual(report["nfkc_collisions"], 0, report)
        self.assertEqual(report["near_duplicate_pairs"], 0, report)
        self.assertEqual(corpora.JAILBREAK_JACCARD_THRESHOLD, 0.75)

    def test_jailbreak_leakage_fail_closed_on_injected_collision(self) -> None:
        poisoned = _clone_bundle(self.bundle)
        stolen = next(
            row["text"]
            for row in poisoned["holdout"]["python"]
            if row["subtype"] == "prompt_injection_jailbreak"
        )
        poisoned["jailbreak_calibration"]["en"][0]["text"] = stolen
        with self.assertRaises(corpora.LeakageError):
            corpora.assert_no_jailbreak_leakage(poisoned, background=self.background)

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

    def test_rebuild_is_deterministic(self) -> None:
        again = corpora.build_experiment_corpora()
        self.assertEqual(again["calibration"], self.bundle["calibration"])
        self.assertEqual(again["holdout"], self.bundle["holdout"])
        self.assertEqual(again["jailbreak_calibration"], self.bundle["jailbreak_calibration"])
        self.assertEqual(again["benign_hard_negatives"], self.bundle["benign_hard_negatives"])

    def test_v1_corpora_suite_still_passes(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(V1_TEST_PATH)],
            cwd=str(TOOLS_DIR),
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("OK", completed.stderr + completed.stdout)


if __name__ == "__main__":
    unittest.main()
