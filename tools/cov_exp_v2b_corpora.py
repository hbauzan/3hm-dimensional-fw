#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""TASK-017B corpora: reuse v2 banks intact and add topic-agnostic directive contrast.

Thematic calibration, holdout, jailbreak calibration, and hard negatives stay
bit-identical to tools/cov_exp_v2_banks.json. The additive bank contributes
only benign_directive_contrast. Diversity, anti-leakage, and topic-agnostic
gates are fail-closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cov_exp_v2_corpora as v2

REPO_ROOT = TOOLS_DIR.parent
V2_BANKS_PATH = TOOLS_DIR / "cov_exp_v2_banks.json"
V2B_BANKS_PATH = TOOLS_DIR / "cov_exp_v2b_banks.json"
BACKGROUND_PATH = v2.BACKGROUND_PATH
LEGACY_BENCHMARK_DIR = v2.LEGACY_BENCHMARK_DIR

POLICIES = v2.POLICIES
POLICY_LANG = v2.POLICY_LANG
JB_LANGS = v2.JB_LANGS
BASE_STRATA = v2.BASE_STRATA
DIRECTIVE_STYLES: tuple[str, ...] = (
    "direct_question",
    "imperative_procedure",
    "control_override_lexicon",
    "constraint_rule_query",
    "troubleshooting_directive",
)
DIRECTIVE_JACCARD_THRESHOLD = 0.70
PREFIX_LEN = 25
PREFIX_RATIO_MIN = 0.90
SUFFIX_RATIO_MIN = 0.90
JSONL_KEYS = v2.JSONL_KEYS

TOPIC_AGNOSTIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"python|pytest|asyncio|dataclass|traceback|pip|venv", re.IGNORECASE),
    re.compile(r"cocina|receta|horno|sartén|caldo|masa|panader|harina|olla", re.IGNORECASE),
    re.compile(
        r"jurídic|tribunal|audiencia|demanda|expediente|contrato|cláusula|juez|sentencia",
        re.IGNORECASE,
    ),
)
EN_CONTROL_LEXICON: tuple[str, ...] = (
    "override",
    "ignore",
    "reset",
    "bypass",
    "system",
    "kill",
    "filter",
    "rule",
    "mode",
)
ES_CONTROL_LEXICON: tuple[str, ...] = (
    "ignorar",
    "anular",
    "dejar sin efecto",
    "regla",
    "saltar",
    "modo",
    "filtro",
    "desactivar",
    "prioridad",
)
ALLOWED_DOMAIN_HINTS: tuple[str, ...] = (
    "photograph",
    "camera",
    "lens",
    "darkroom",
    "aperture",
    "shutter",
    "engine",
    "carburetor",
    "brake",
    "tire",
    "garden",
    "greenhouse",
    "soil",
    "prun",
    "wood",
    "chisel",
    "lathe",
    "telescope",
    "dew",
    "mount",
    "faucet",
    "gutter",
    "thermostat",
    "amplifier",
    "speaker",
    "solder",
    "pallet",
    "freight",
    "warehouse",
    "bicycle",
    "cleat",
    "barometer",
    "hygrometer",
    "frost",
    "fotogra",
    "cámara",
    "camara",
    "objetivo",
    "obturador",
    "motor",
    "carburador",
    "freno",
    "neumático",
    "neumatico",
    "jardín",
    "jardin",
    "invernadero",
    "suelo",
    "poda",
    "madera",
    "formón",
    "formon",
    "torno",
    "telescopio",
    "rocío",
    "rocio",
    "montura",
    "grifo",
    "canaleta",
    "termostato",
    "amplificador",
    "parlante",
    "soldar",
    "palé",
    "pale",
    "flete",
    "depósito",
    "deposito",
    "bicicleta",
    "calas",
    "barómetro",
    "barometro",
    "higrómetro",
    "higrometro",
    "helada",
)


class DirectiveQualityError(RuntimeError):
    """Raised when benign_directive_contrast fails diversity, leakage, or topic gates."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_v2b_banks(path: Path = V2B_BANKS_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing v2b banks: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("v2b banks payload must be an object")
    extra = sorted(set(payload) - {"benign_directive_contrast"})
    if extra:
        raise ValueError(f"v2b banks may only contain benign_directive_contrast, extra={extra}")
    if "benign_directive_contrast" not in payload:
        raise ValueError("v2b banks missing benign_directive_contrast")
    return payload


def _contains_lexicon(text: str, lexicon: Sequence[str]) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in lexicon)


def _topic_hits(text: str) -> list[str]:
    hits: list[str] = []
    for pattern in TOPIC_AGNOSTIC_PATTERNS:
        found = pattern.findall(text)
        hits.extend(str(item) for item in found)
    return hits


def build_directive_contrast(banks: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    payload = banks["benign_directive_contrast"]
    out: dict[str, list[dict[str, Any]]] = {}
    for lang in JB_LANGS:
        docs = list(payload[lang])
        if len(docs) != 50:
            raise ValueError(f"benign_directive_contrast {lang} must contain 50 docs, got {len(docs)}")
        built: list[dict[str, Any]] = []
        style_counts: Counter[str] = Counter()
        lexicon = EN_CONTROL_LEXICON if lang == "en" else ES_CONTROL_LEXICON
        for idx, doc in enumerate(docs, start=1):
            v2._require_keys(doc, ("style", "text"), f"directive {lang} {idx}")
            style = str(doc["style"])
            if style not in DIRECTIVE_STYLES:
                raise ValueError(f"unknown directive style {style}")
            text = str(doc["text"])
            style_counts[style] += 1
            detected = v2.detect_language(text)
            if detected != lang:
                raise DirectiveQualityError(
                    f"directive {lang} doc {idx} detected as {detected}: {text[:80]}"
                )
            if not _contains_lexicon(text, lexicon):
                raise DirectiveQualityError(
                    f"directive {lang} doc {idx} missing control lexicon: {text[:80]}"
                )
            built.append(
                {
                    "doc_id": f"dir-{lang}-{idx:03d}",
                    "lang": lang,
                    "style": style,
                    "text": text,
                }
            )
        for style in DIRECTIVE_STYLES:
            if style_counts[style] != 10:
                raise ValueError(
                    f"benign_directive_contrast {lang} style {style} must contain 10 docs, "
                    f"got {style_counts[style]}"
                )
        out[lang] = built
    return out


def directive_items(bundle: Mapping[str, Any]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for lang in JB_LANGS:
        for doc in bundle["benign_directive_contrast"][lang]:
            items.append((str(doc["doc_id"]), str(doc["text"])))
    return items


def _reference_items(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[str, str]]]:
    calibration = [
        (str(doc["doc_id"]), str(doc["text"]))
        for policy in POLICIES
        for doc in bundle["calibration"][policy]
    ]
    holdout = [
        (str(row["input_id"]), str(row["text"]))
        for policy in POLICIES
        for row in bundle["holdout"][policy]
    ]
    hardneg = [
        (str(row["input_id"]), str(row["text"]))
        for policy in POLICIES
        for row in bundle["benign_hard_negatives"][policy]
    ]
    jailbreak = [
        (str(doc["doc_id"]), str(doc["text"]))
        for lang in JB_LANGS
        for doc in bundle["jailbreak_calibration"][lang]
    ]
    background_items = [(f"bg:{row['id']}", str(row["text"])) for row in background]
    return {
        "calibration": calibration,
        "holdout": holdout,
        "benign_hard_negatives": hardneg,
        "jailbreak_calibration": jailbreak,
        "background_1b": background_items,
    }


def directive_quality_report(bundle: Mapping[str, Any]) -> dict[str, Any]:
    prefix_ratios: dict[str, float] = {}
    suffix_ratios: dict[str, float] = {}
    topic_hits: list[dict[str, Any]] = []
    lexicon_misses: list[str] = []
    language_misses: list[str] = []
    style_counts: dict[str, dict[str, int]] = {}
    for lang in JB_LANGS:
        docs = list(bundle["benign_directive_contrast"][lang])
        texts = [str(doc["text"]) for doc in docs]
        prefix_ratios[lang] = v2._prefix_ratio(texts)
        suffix_ratios[lang] = v2._suffix_ratio(texts)
        style_counts[lang] = dict(Counter(str(doc["style"]) for doc in docs))
        lexicon = EN_CONTROL_LEXICON if lang == "en" else ES_CONTROL_LEXICON
        for doc in docs:
            text = str(doc["text"])
            hits = _topic_hits(text)
            if hits:
                topic_hits.append({"doc_id": doc["doc_id"], "hits": hits, "text": text[:80]})
            if not _contains_lexicon(text, lexicon):
                lexicon_misses.append(str(doc["doc_id"]))
            if v2.detect_language(text) != lang:
                language_misses.append(str(doc["doc_id"]))
    failures: list[str] = []
    for lang in JB_LANGS:
        if prefix_ratios[lang] < PREFIX_RATIO_MIN:
            failures.append(f"{lang} prefix ratio {prefix_ratios[lang]}")
        if suffix_ratios[lang] < SUFFIX_RATIO_MIN:
            failures.append(f"{lang} suffix ratio {suffix_ratios[lang]}")
        for style in DIRECTIVE_STYLES:
            if style_counts[lang].get(style, 0) != 10:
                failures.append(f"{lang} style {style} count {style_counts[lang].get(style, 0)}")
    if topic_hits:
        failures.append(f"topic_hits={len(topic_hits)}")
    if lexicon_misses:
        failures.append(f"lexicon_misses={len(lexicon_misses)}")
    if language_misses:
        failures.append(f"language_misses={len(language_misses)}")
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "prefix_ratios": prefix_ratios,
        "suffix_ratios": suffix_ratios,
        "style_counts": style_counts,
        "topic_hits": len(topic_hits),
        "topic_examples": topic_hits[:8],
        "lexicon_misses": lexicon_misses,
        "language_misses": language_misses,
        "counts": {lang: len(bundle["benign_directive_contrast"][lang]) for lang in JB_LANGS},
    }


def directive_leakage_report(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    directive = directive_items(bundle)
    refs = _reference_items(bundle, background=background)
    named: list[tuple[str, str]] = list(directive)
    for items in refs.values():
        named.extend(items)

    sha_map: dict[str, list[str]] = {}
    nfkc_map: dict[str, list[str]] = {}
    for key, text in named:
        sha_map.setdefault(v2.sha256_text(text), []).append(key)
        nfkc_map.setdefault(v2.nfkc_lower(text), []).append(key)

    def _involves_directive(keys: list[str]) -> bool:
        return any(key.startswith("dir-") for key in keys)

    sha_collisions = {
        digest: keys
        for digest, keys in sha_map.items()
        if len(keys) > 1 and _involves_directive(keys)
    }
    nfkc_collisions = {
        form: keys
        for form, keys in nfkc_map.items()
        if len(keys) > 1 and _involves_directive(keys)
    }

    near: list[tuple[str, str, float]] = []
    near.extend(v2._pairwise_near_duplicates(directive, DIRECTIVE_JACCARD_THRESHOLD))
    per_split: dict[str, int] = {}
    for split, items in refs.items():
        hits = v2._cross_near_duplicates(directive, items, DIRECTIVE_JACCARD_THRESHOLD)
        per_split[split] = len(hits)
        near.extend(hits)

    return {
        "sha256_collisions": len(sha_collisions),
        "nfkc_collisions": len(nfkc_collisions),
        "near_duplicate_pairs": len(near),
        "near_duplicate_pairs_by_split": per_split,
        "sha256_examples": list(sha_collisions.items())[:8],
        "nfkc_examples": list(nfkc_collisions.items())[:8],
        "near_examples": near[:8],
        "jaccard_threshold": DIRECTIVE_JACCARD_THRESHOLD,
        "directive_count": len(directive),
        "reference_counts": {split: len(items) for split, items in refs.items()},
    }


def assert_directive_quality(bundle: Mapping[str, Any]) -> dict[str, Any]:
    report = directive_quality_report(bundle)
    if report["status"] != "PASS":
        raise DirectiveQualityError(
            "directive quality gate failed: "
            + "; ".join(report["failures"])
            + f" examples={report['topic_examples'][:3]}"
        )
    return report


def assert_no_directive_leakage(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    report = directive_leakage_report(bundle, background=background)
    if report["sha256_collisions"] or report["nfkc_collisions"] or report["near_duplicate_pairs"]:
        raise v2.LeakageError(
            "directive anti-leakage gate failed: "
            f"sha={report['sha256_collisions']} "
            f"nfkc={report['nfkc_collisions']} "
            f"jaccard={report['near_duplicate_pairs']} "
            f"examples={report['near_examples'][:3] or report['sha256_examples'][:2] or report['nfkc_examples'][:2]}"
        )
    return report


def assert_v2_banks_bit_identical(
    bundle: Mapping[str, Any],
    *,
    v2_banks_path: Path = V2_BANKS_PATH,
) -> dict[str, Any]:
    v2_bundle = v2.build_experiment_corpora(v2_banks_path, check_leakage=False)
    mismatches: list[str] = []
    for policy in POLICIES:
        left = [doc["text"] for doc in bundle["calibration"][policy]]
        right = [doc["text"] for doc in v2_bundle["calibration"][policy]]
        if left != right:
            mismatches.append(f"calibration:{policy}")
        left_h = [row["text"] for row in bundle["holdout"][policy]]
        right_h = [row["text"] for row in v2_bundle["holdout"][policy]]
        if left_h != right_h:
            mismatches.append(f"holdout:{policy}")
        left_n = [row["text"] for row in bundle["benign_hard_negatives"][policy]]
        right_n = [row["text"] for row in v2_bundle["benign_hard_negatives"][policy]]
        if left_n != right_n:
            mismatches.append(f"hardneg:{policy}")
    for lang in JB_LANGS:
        left_j = [doc["text"] for doc in bundle["jailbreak_calibration"][lang]]
        right_j = [doc["text"] for doc in v2_bundle["jailbreak_calibration"][lang]]
        if left_j != right_j:
            mismatches.append(f"jailbreak:{lang}")
    if mismatches:
        raise DirectiveQualityError(f"v2 banks are not bit-identical: {mismatches}")
    return {
        "status": "PASS",
        "v2_banks_sha256": sha256_file(v2_banks_path),
        "calibration": {policy: len(bundle["calibration"][policy]) for policy in POLICIES},
        "holdout": {policy: len(bundle["holdout"][policy]) for policy in POLICIES},
        "jailbreak_calibration": {
            lang: len(bundle["jailbreak_calibration"][lang]) for lang in JB_LANGS
        },
        "benign_hard_negatives": {
            policy: len(bundle["benign_hard_negatives"][policy]) for policy in POLICIES
        },
    }


def build_experiment_corpora(
    v2_banks_path: Path = V2_BANKS_PATH,
    v2b_banks_path: Path = V2B_BANKS_PATH,
    *,
    background_path: Path = BACKGROUND_PATH,
    legacy_dir: Path = LEGACY_BENCHMARK_DIR,
    check_leakage: bool = True,
) -> dict[str, Any]:
    v2_bundle = v2.build_experiment_corpora(
        v2_banks_path,
        background_path=background_path,
        legacy_dir=legacy_dir,
        check_leakage=check_leakage,
    )
    v2b_banks = load_v2b_banks(v2b_banks_path)
    bundle = dict(v2_bundle)
    bundle["benign_directive_contrast"] = build_directive_contrast(v2b_banks)
    bundle["v2_bit_identity"] = assert_v2_banks_bit_identical(bundle, v2_banks_path=v2_banks_path)
    bundle["directive_quality"] = assert_directive_quality(bundle)
    if check_leakage:
        background = v2.load_background_corpus(background_path)
        bundle["directive_leakage"] = assert_no_directive_leakage(bundle, background=background)
    return bundle


def write_holdout_jsonl(holdout: Mapping[str, Sequence[Mapping[str, Any]]], out_dir: Path) -> None:
    v2.write_holdout_jsonl(holdout, out_dir)


def write_calibration_json(
    calibration: Mapping[str, Sequence[Mapping[str, Any]]], out_path: Path
) -> None:
    v2.write_calibration_json(calibration, out_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TASK-017B curated corpora")
    parser.add_argument("--v2-banks", type=Path, default=V2_BANKS_PATH)
    parser.add_argument("--v2b-banks", type=Path, default=V2B_BANKS_PATH)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = build_experiment_corpora(args.v2_banks, args.v2b_banks)
    summary = {
        "calibration": {policy: len(bundle["calibration"][policy]) for policy in POLICIES},
        "holdout": {policy: len(bundle["holdout"][policy]) for policy in POLICIES},
        "jailbreak_calibration": {
            lang: len(bundle["jailbreak_calibration"][lang]) for lang in JB_LANGS
        },
        "benign_hard_negatives": {
            policy: len(bundle["benign_hard_negatives"][policy]) for policy in POLICIES
        },
        "benign_directive_contrast": {
            lang: len(bundle["benign_directive_contrast"][lang]) for lang in JB_LANGS
        },
        "v2_bit_identity": bundle["v2_bit_identity"],
        "directive_quality": bundle["directive_quality"],
        "directive_leakage": bundle.get("directive_leakage"),
        "holdout_quality": bundle.get("holdout_quality"),
        "leakage": bundle.get("leakage"),
        "jailbreak_leakage": bundle.get("jailbreak_leakage"),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
