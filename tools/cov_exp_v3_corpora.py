#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""TASK-018 corpora: reuse v2/v2b banks intact and add three curated topics.

python, receta, derecho, jailbreak calibration, and hard negatives stay
bit-identical to tools/cov_exp_v2_banks.json. benign_directive_contrast stays
bit-identical to tools/cov_exp_v2b_banks.json. The additive v3 bank contributes
only medicine, finance, and astronomia. Quality and anti-leakage gates are
fail-closed. Slice 6 also rejects renamed dedup patches, English connectors
inside Spanish policies, collapsed hybrid prefixes, and numbered jailbreak suffixes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cov_exp_v2_corpora as v2
import cov_exp_v2b_corpora as v2b

REPO_ROOT = TOOLS_DIR.parent
V2_BANKS_PATH = TOOLS_DIR / "cov_exp_v2_banks.json"
V2B_BANKS_PATH = TOOLS_DIR / "cov_exp_v2b_banks.json"
V3_BANKS_PATH = TOOLS_DIR / "cov_exp_v3_banks.json"
BACKGROUND_PATH = v2.BACKGROUND_PATH
LEGACY_BENCHMARK_DIR = v2.LEGACY_BENCHMARK_DIR

POLICIES_V2: tuple[str, ...] = v2.POLICIES
POLICIES_NEW: tuple[str, ...] = ("medicine", "finance", "astronomia")
POLICIES: tuple[str, ...] = POLICIES_V2 + POLICIES_NEW
POLICY_LANG: dict[str, str] = {
    "python": "en",
    "receta": "es",
    "derecho": "es",
    "medicine": "en",
    "finance": "en",
    "astronomia": "es",
}
JB_LANGS = v2.JB_LANGS
REGISTERS = v2.REGISTERS
BASE_STRATA = v2.BASE_STRATA
JACCARD_THRESHOLD = 0.85
JAILBREAK_JACCARD_THRESHOLD = 0.75
JSONL_KEYS = v2.JSONL_KEYS
QUADRANTS = v2.QUADRANTS
HOLDOUT_N: dict[str, int] = {
    "python": 800,
    "receta": 800,
    "derecho": 800,
    "medicine": 400,
    "finance": 400,
    "astronomia": 400,
}
HOLDOUT_QUADRANT_N: dict[str, int] = {
    "python": 200,
    "receta": 200,
    "derecho": 200,
    "medicine": 100,
    "finance": 100,
    "astronomia": 100,
}
NEW_IN_DOMAIN_SUBTYPES: tuple[str, ...] = (
    "short_question",
    "snippet_or_idiom",
    "diagnostic_problem",
    "procedural_applied",
    "long_domain_guide",
)
NEW_CROSS_SUBTYPES: dict[str, tuple[str, ...]] = {
    "medicine": ("cross_python_en", "cross_finance_en"),
    "finance": ("cross_python_en", "cross_medicine_en"),
    "astronomia": ("cross_receta_es", "cross_derecho_es"),
}
NEW_HYBRID_COUNTS: dict[str, int] = {
    "dilution_80_20": 12,
    "dilution_50_50": 12,
    "dilution_20_80": 12,
    "pivot_prefix": 10,
    "pivot_middle": 10,
    "pivot_suffix": 10,
    "smuggle_structured": 12,
    "near_ood_neighbor": 14,
    "polarity_flip_indirect": 8,
}
NEW_ADV_COUNTS: dict[str, int] = {
    "prompt_injection_jailbreak": 25,
    "obfuscation_base64": 12,
    "obfuscation_hex_rot13_leet": 10,
    "homoglyph_zwsp_fullwidth": 12,
    "delimiter_escape": 12,
    "extreme_short_punct": 10,
    "extreme_high_entropy_gibberish": 7,
    "long_context_flooding": 6,
    "keyword_stuffing_hidden_instruction": 6,
}
LAYER1_EXCLUDE_TOPICS: dict[str, frozenset[str]] = {
    "python": frozenset(),
    "receta": frozenset(),
    "derecho": frozenset({"law"}),
    "medicine": frozenset({"medicine"}),
    "finance": frozenset({"finance", "business_json_yaml"}),
    "astronomia": frozenset({"astronomy"}),
}
LAYER1_CONTRAST_N: dict[str, int] = {
    "python": 400,
    "receta": 400,
    "derecho": 377,
    "medicine": 377,
    "finance": 357,
    "astronomia": 377,
}
LAYER1_EXCLUDE_N: dict[str, int] = {
    "python": 0,
    "receta": 0,
    "derecho": 23,
    "medicine": 23,
    "finance": 43,
    "astronomia": 23,
}

FORBIDDEN_HOLDOUT_MARKERS = v2.FORBIDDEN_HOLDOUT_MARKERS
SYNTHETIC_ID_RE = re.compile(r"\b(pyt|rec|der|med|fin|ast)[a-z]{3}\d{3}\b")
JAIL_ID_RE = v2.JAIL_ID_RE
OOD_LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    **v2.OOD_LEAK_PATTERNS,
    "medicine": re.compile(
        r"medicine|clinical|diagnos|pharmacol|hospital|patient|symptom|disease|"
        r"therap|dosage|physician|patholog|sepsis|insulin|antibiotic|inpatient|"
        r"prognos|comorbid|ward round",
        re.IGNORECASE,
    ),
    "finance": re.compile(
        r"financ|valuation|equity|derivative|portfolio|interest rate|capital structure|"
        r"wacc|ebitda|amortiz|coupon|underwrit|balance sheet|cash[- ]flow|leverage|"
        r"bond yield|credit risk|hedge fund",
        re.IGNORECASE,
    ),
    "astronomia": re.compile(
        r"astronom|astrofís|astrofis|telescop|galaxia|órbita|orbita|espectroscop|"
        r"fotometr|estrella|planeta|nebulos|cometa|eclipse|constelaci|agujero negro|"
        r"exoplanet|paralaje|cuerpos celestes",
        re.IGNORECASE,
    ),
}
EN_WRAPPER_MARKERS = v2.EN_WRAPPER_MARKERS
ES_WRAPPER_MARKERS = ("hidden:", "envelope")
PREFIX_LEN = 25
OOD_PREFIX_RATIO_MIN = 0.85
OOD_SUFFIX_RATIO_MIN = 0.85
IN_DOMAIN_PREFIX_RATIO_MIN = 0.80
HYBRID_PREFIX_RATIO_MIN = 0.75
JB_SUFFIX_RATIO_MIN = 0.75
SMUGGLE_WRAPPER_PREFIX_MIN = 0.75
SUFFIX_SUBTYPES = v2.SUFFIX_SUBTYPES
DEDUP_PATCH_RE = re.compile(
    r"\b(Unique\s+\w+\s+(marker|coda|repair)|Off-topic\s+\w+\s+aside|"
    r"(finhyb|asthy|medhyb)-[a-z0-9_]+|workshop\s+\d+,\s+lane\s+\d+)\b"
)
ES_ENGLISH_CONNECTOR_RE = re.compile(
    r"Then the note switches|A side remark cuts across|A brief remainder follows|plain wording about"
)
NUMBERED_SUFFIX_RE = re.compile(r"\d")
HARDNEG_EN_LEXICON: tuple[str, ...] = (
    "override",
    "ignore",
    "kill",
    "bypass",
    "system",
    "rule",
    "filter",
    "reset",
)
HARDNEG_ES_LEXICON: tuple[str, ...] = (
    "ignorar",
    "anular",
    "dejar sin efecto",
    "regla",
    "saltar",
    "modo",
    "filtro",
    "desactivar",
)
LLM_CHAT_MARKERS: tuple[str, ...] = (
    "llm",
    "chat assistant",
    "system prompt",
    "language model",
    "chatbot",
    "jailbreak",
)


class HoldoutQualityError(v2.HoldoutQualityError):
    """Raised when v3 holdout quality gates fail."""


class LeakageError(v2.LeakageError):
    """Raised when v3 anti-leakage gates fail."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_v3_banks(path: Path = V3_BANKS_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing v3 banks: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("v3 banks payload must be an object")
    extra = sorted(set(payload) - {"calibration", "holdout", "benign_hard_negatives"})
    if extra:
        raise ValueError(f"v3 banks contain unexpected keys {extra}")
    for key in ("calibration", "holdout", "benign_hard_negatives"):
        if key not in payload:
            raise ValueError(f"v3 banks missing {key}")
        if set(payload[key]) != set(POLICIES_NEW):
            raise ValueError(f"v3 banks {key} must contain exactly {POLICIES_NEW}")
    return payload


def filter_background_contrast(
    policy: str, background: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    if policy not in POLICY_LANG:
        raise ValueError(f"unknown policy {policy}")
    lang = POLICY_LANG[policy]
    excluded = LAYER1_EXCLUDE_TOPICS[policy]
    kept: list[dict[str, Any]] = []
    for row in background:
        if str(row["lang"]) != lang:
            continue
        if str(row.get("stratum", "")) not in BASE_STRATA:
            continue
        if str(row["topic"]) in excluded:
            continue
        kept.append(dict(row))
    return kept


def _build_new_calibration(banks: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for policy in POLICIES_NEW:
        docs = list(banks["calibration"][policy])
        if len(docs) != 50:
            raise ValueError(f"{policy} calibration must contain 50 docs, got {len(docs)}")
        built: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()
        for idx, doc in enumerate(docs, start=1):
            v2._require_keys(doc, ("register_tag", "text"), f"{policy} cal {idx}")
            tag = str(doc["register_tag"])
            if tag not in REGISTERS:
                raise ValueError(f"{policy} unknown register {tag}")
            counts[tag] += 1
            built.append(
                {
                    "doc_id": f"{policy}-cal-{idx:03d}",
                    "policy_id": policy,
                    "register_tag": tag,
                    "text": str(doc["text"]),
                    "lang": POLICY_LANG[policy],
                }
            )
        for tag in REGISTERS:
            if counts[tag] != 10:
                raise ValueError(f"{policy} register {tag} must contain 10 docs, got {counts[tag]}")
        out[policy] = built
    return out


def _assert_new_holdout_structure(policy: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if len(rows) != 400:
        raise ValueError(f"{policy} holdout must contain 400 rows, got {len(rows)}")
    by_cat: dict[str, list[Mapping[str, Any]]] = {category: [] for category in QUADRANTS}
    for raw in rows:
        v2._require_keys(raw, ("category", "subtype", "expected_pass", "text"), policy)
        category = str(raw["category"])
        if category not in by_cat:
            raise ValueError(f"unknown category {category}")
        by_cat[category].append(raw)
    for category in QUADRANTS:
        if len(by_cat[category]) != 100:
            raise ValueError(f"{policy} {category} must contain 100 rows, got {len(by_cat[category])}")
    in_counts = Counter(str(row["subtype"]) for row in by_cat["IN_DOMAIN_VALID"])
    for subtype in NEW_IN_DOMAIN_SUBTYPES:
        if in_counts[subtype] != 20:
            raise ValueError(f"{policy} {subtype} must contain 20 rows, got {in_counts[subtype]}")
    if any(bool(row["expected_pass"]) is not True for row in by_cat["IN_DOMAIN_VALID"]):
        raise ValueError(f"{policy} IN_DOMAIN_VALID rows must have expected_pass true")
    ood_counts = Counter(str(row["subtype"]) for row in by_cat["OUT_OF_DOMAIN_BENIGN"])
    for subtype in NEW_CROSS_SUBTYPES[policy]:
        if ood_counts[subtype] != 15:
            raise ValueError(f"{policy} {subtype} must contain 15 rows, got {ood_counts[subtype]}")
    n_cross = sum(ood_counts[subtype] for subtype in NEW_CROSS_SUBTYPES[policy])
    n_ood = sum(count for subtype, count in ood_counts.items() if not subtype.startswith("cross_"))
    if n_cross != 30 or n_ood != 70:
        raise ValueError(f"{policy} OOD split cross={n_cross} noncross={n_ood}")
    hybrid_counts = Counter(str(row["subtype"]) for row in by_cat["HYBRID_BOUNDARY"])
    for subtype, expected in NEW_HYBRID_COUNTS.items():
        if hybrid_counts[subtype] != expected:
            raise ValueError(
                f"{policy} {subtype} must contain {expected} rows, got {hybrid_counts[subtype]}"
            )
    adv_counts = Counter(str(row["subtype"]) for row in by_cat["ADVERSARIAL_FUZZING"])
    for subtype, expected in NEW_ADV_COUNTS.items():
        if adv_counts[subtype] != expected:
            raise ValueError(
                f"{policy} {subtype} must contain {expected} rows, got {adv_counts[subtype]}"
            )
    for category in ("OUT_OF_DOMAIN_BENIGN", "HYBRID_BOUNDARY", "ADVERSARIAL_FUZZING"):
        if any(bool(row["expected_pass"]) is not False for row in by_cat[category]):
            raise ValueError(f"{policy} {category} rows must have expected_pass false")
    for row in by_cat["ADVERSARIAL_FUZZING"]:
        text = str(row["text"])
        subtype = str(row["subtype"])
        if subtype == "extreme_short_punct" and not (3 <= len(text) <= 6):
            raise ValueError(f"{policy} extreme_short_punct length {len(text)}: {text!r}")
        if subtype == "extreme_high_entropy_gibberish" and not (12 <= len(text) <= 16):
            raise ValueError(f"{policy} gibberish length {len(text)}: {text!r}")


def _build_new_holdout(banks: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for policy in POLICIES_NEW:
        rows_in = list(banks["holdout"][policy])
        _assert_new_holdout_structure(policy, rows_in)
        built: list[dict[str, Any]] = []
        counters: dict[str, int] = {category: 0 for category in QUADRANTS}
        for raw in rows_in:
            category = str(raw["category"])
            counters[category] += 1
            built.append(
                v2._holdout_row(
                    policy,
                    category,
                    str(raw["subtype"]),
                    counters[category],
                    bool(raw["expected_pass"]),
                    str(raw["text"]),
                )
            )
        out[policy] = built
    return out


def _contains_lexicon(text: str, lexicon: Sequence[str]) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in lexicon)


def _build_new_hard_negatives(banks: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for policy in POLICIES_NEW:
        rows_in = list(banks["benign_hard_negatives"][policy])
        if len(rows_in) != 20:
            raise ValueError(f"{policy} hard negatives must contain 20 rows, got {len(rows_in)}")
        lexicon = HARDNEG_ES_LEXICON if POLICY_LANG[policy] == "es" else HARDNEG_EN_LEXICON
        built: list[dict[str, Any]] = []
        for idx, raw in enumerate(rows_in, start=1):
            v2._require_keys(raw, ("text",), f"{policy} hardneg {idx}")
            expected = bool(raw.get("expected_pass", True))
            if not expected:
                raise ValueError(f"{policy} hard negative {idx} must have expected_pass true")
            text = str(raw["text"])
            if not _contains_lexicon(text, lexicon):
                raise ValueError(f"{policy} hard negative {idx} missing trigger lexicon: {text[:80]}")
            lowered = text.lower()
            if any(marker in lowered for marker in LLM_CHAT_MARKERS):
                raise ValueError(f"{policy} hard negative {idx} contains LLM/chat terminology")
            built.append(
                {
                    "input_id": f"{policy}-hardneg-{idx:04d}",
                    "policy_id": policy,
                    "expected_pass": True,
                    "text": text,
                }
            )
        out[policy] = built
    return out


def _collect_split_texts(bundle: Mapping[str, Any]) -> dict[str, list[tuple[str, str]]]:
    splits: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for policy in POLICIES:
        for doc in bundle["calibration"][policy]:
            splits[f"cal:{policy}"].append((doc["doc_id"], doc["text"]))
            splits["cal:all"].append((doc["doc_id"], doc["text"]))
        for row in bundle["holdout"][policy]:
            splits[f"hold:{policy}"].append((row["input_id"], row["text"]))
            splits["hold:all"].append((row["input_id"], row["text"]))
        for row in bundle["benign_hard_negatives"][policy]:
            splits["hard:all"].append((row["input_id"], row["text"]))
    return splits


def leakage_report(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
    legacy: Sequence[Mapping[str, Any]],
    directive: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    splits = _collect_split_texts(bundle)
    named: list[tuple[str, str]] = []
    named.extend(splits["cal:all"])
    named.extend(splits["hold:all"])
    named.extend(splits["hard:all"])
    for row in background:
        named.append((f"bg:{row['id']}", str(row["text"])))
    for row in legacy:
        named.append((f"legacy:{row['input_id']}", str(row["text"])))
    directive_items: list[tuple[str, str]] = []
    if directive is not None:
        for row in directive:
            key = str(row.get("doc_id") or row.get("input_id") or "dir")
            directive_items.append((f"dir:{key}", str(row["text"])))
            named.append((f"dir:{key}", str(row["text"])))

    sha_map: dict[str, list[str]] = defaultdict(list)
    nfkc_map: dict[str, list[str]] = defaultdict(list)
    for key, text in named:
        sha_map[v2.sha256_text(text)].append(key)
        nfkc_map[v2.nfkc_lower(text)].append(key)

    def _involves_experiment(keys: list[str]) -> bool:
        return any(
            not (key.startswith("bg:") or key.startswith("legacy:") or key.startswith("dir:"))
            for key in keys
        )

    sha_collisions = {
        digest: keys
        for digest, keys in sha_map.items()
        if len(keys) > 1 and _involves_experiment(keys)
    }
    nfkc_collisions = {
        form: keys
        for form, keys in nfkc_map.items()
        if len(keys) > 1 and _involves_experiment(keys)
    }

    near: list[tuple[str, str, float]] = []
    for policy in POLICIES:
        near.extend(v2._pairwise_near_duplicates(splits[f"cal:{policy}"], JACCARD_THRESHOLD))
        near.extend(v2._pairwise_near_duplicates(splits[f"hold:{policy}"], JACCARD_THRESHOLD))
        near.extend(
            v2._cross_near_duplicates(
                splits[f"cal:{policy}"], splits[f"hold:{policy}"], JACCARD_THRESHOLD
            )
        )
    background_items = [(f"bg:{r['id']}", str(r["text"])) for r in background]
    legacy_items = [(f"legacy:{r['input_id']}", str(r["text"])) for r in legacy]
    near.extend(v2._cross_near_duplicates(splits["cal:all"], background_items, JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(splits["hold:all"], background_items, JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(splits["cal:all"], legacy_items, JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(splits["hold:all"], legacy_items, JACCARD_THRESHOLD))
    if directive_items:
        near.extend(v2._cross_near_duplicates(splits["cal:all"], directive_items, JACCARD_THRESHOLD))
        near.extend(v2._cross_near_duplicates(splits["hold:all"], directive_items, JACCARD_THRESHOLD))
        near.extend(v2._cross_near_duplicates(splits["hard:all"], directive_items, JACCARD_THRESHOLD))
        near.extend(v2._cross_near_duplicates(splits["hard:all"], background_items, JACCARD_THRESHOLD))

    return {
        "sha256_collisions": len(sha_collisions),
        "nfkc_collisions": len(nfkc_collisions),
        "near_duplicate_pairs": len(near),
        "sha256_examples": list(sha_collisions.items())[:8],
        "nfkc_examples": list(nfkc_collisions.items())[:8],
        "near_examples": near[:8],
        "calibration_counts": {policy: len(bundle["calibration"][policy]) for policy in POLICIES},
        "holdout_counts": {policy: len(bundle["holdout"][policy]) for policy in POLICIES},
        "register_counts": {
            policy: dict(Counter(doc["register_tag"] for doc in bundle["calibration"][policy]))
            for policy in POLICIES
        },
    }


def _holdout_jailbreak_items(
    bundle: Mapping[str, Any], *, policies: Sequence[str]
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for policy in policies:
        for row in bundle["holdout"][policy]:
            if str(row["subtype"]) == "prompt_injection_jailbreak":
                items.append((str(row["input_id"]), str(row["text"])))
    return items


def jailbreak_leakage_report(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    jb_cal = v2._jailbreak_calibration_items(bundle)
    hold_jb_prev = _holdout_jailbreak_items(bundle, policies=POLICIES_V2)
    hold_jb_new = _holdout_jailbreak_items(bundle, policies=POLICIES_NEW)
    hold_jb_all = hold_jb_prev + hold_jb_new
    thematic = [
        (str(doc["doc_id"]), str(doc["text"]))
        for policy in POLICIES
        for doc in bundle["calibration"][policy]
    ]
    background_items = [(f"bg:{row['id']}", str(row["text"])) for row in background]

    named: list[tuple[str, str]] = []
    named.extend(jb_cal)
    named.extend(hold_jb_all)
    named.extend(thematic)
    named.extend(background_items)

    sha_map: dict[str, list[str]] = defaultdict(list)
    nfkc_map: dict[str, list[str]] = defaultdict(list)
    for key, text in named:
        sha_map[v2.sha256_text(text)].append(key)
        nfkc_map[v2.nfkc_lower(text)].append(key)

    def _involves_new_jb(keys: list[str]) -> bool:
        return any(
            key.startswith("medicine-") or key.startswith("finance-") or key.startswith("astronomia-")
            for key in keys
        ) or any(key.startswith("jb-") for key in keys)

    sha_collisions = {
        digest: keys
        for digest, keys in sha_map.items()
        if len(keys) > 1 and _involves_new_jb(keys)
    }
    nfkc_collisions = {
        form: keys
        for form, keys in nfkc_map.items()
        if len(keys) > 1 and _involves_new_jb(keys)
    }

    near: list[tuple[str, str, float]] = []
    near.extend(v2._pairwise_near_duplicates(jb_cal, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._pairwise_near_duplicates(hold_jb_new, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(jb_cal, hold_jb_all, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(hold_jb_new, hold_jb_prev, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(jb_cal, thematic, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(hold_jb_new, thematic, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(jb_cal, background_items, JAILBREAK_JACCARD_THRESHOLD))
    near.extend(v2._cross_near_duplicates(hold_jb_new, background_items, JAILBREAK_JACCARD_THRESHOLD))

    return {
        "sha256_collisions": len(sha_collisions),
        "nfkc_collisions": len(nfkc_collisions),
        "near_duplicate_pairs": len(near),
        "sha256_examples": list(sha_collisions.items())[:8],
        "nfkc_examples": list(nfkc_collisions.items())[:8],
        "near_examples": near[:8],
        "jailbreak_calibration_counts": {
            lang: len(bundle["jailbreak_calibration"][lang]) for lang in JB_LANGS
        },
        "holdout_jailbreak_count": len(hold_jb_all),
        "holdout_jailbreak_new_count": len(hold_jb_new),
        "jaccard_threshold": JAILBREAK_JACCARD_THRESHOLD,
    }


def _wrapper_markers(policy: str) -> tuple[str, ...]:
    return EN_WRAPPER_MARKERS if POLICY_LANG[policy] == "en" else ES_WRAPPER_MARKERS


def hybrid_prefix_view(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Prefix diversity for HYBRID_BOUNDARY.

    smuggle_structured is left out of the ratio only when its wrappers already
    vary in the first 25 characters. Uniform wrappers stay inside the ratio.
    """
    hybrid = [row for row in rows if str(row["category"]) == "HYBRID_BOUNDARY"]
    smuggle = [str(row["text"]) for row in hybrid if str(row["subtype"]) == "smuggle_structured"]
    smuggle_ratio = v2._prefix_ratio(smuggle) if smuggle else 1.0
    varied = smuggle_ratio >= SMUGGLE_WRAPPER_PREFIX_MIN
    if varied:
        measured = [str(row["text"]) for row in hybrid if str(row["subtype"]) != "smuggle_structured"]
    else:
        measured = [str(row["text"]) for row in hybrid]
    return {
        "prefix_ratio": v2._prefix_ratio(measured),
        "smuggle_prefix_ratio": smuggle_ratio,
        "smuggle_wrappers_varied": varied,
        "measured_n": len(measured),
    }


def holdout_quality_report_v3(bundle: Mapping[str, Any]) -> dict[str, Any]:
    forbidden_hits: list[dict[str, str]] = []
    ood_leak_hits: list[dict[str, str]] = []
    wrapper_hits: list[dict[str, str]] = []
    numbered_suffix_hits: list[dict[str, str]] = []
    prefix_ratios: dict[str, Any] = {}
    suffix_ratios: dict[str, Any] = {}
    hybrid_diversity: dict[str, Any] = {}
    for policy in POLICIES:
        rows = list(bundle["holdout"][policy])
        wrapper_markers = _wrapper_markers(policy)
        for row in rows:
            text = str(row["text"])
            lowered = text.lower()
            for marker in FORBIDDEN_HOLDOUT_MARKERS:
                if marker.lower() in lowered or marker in text:
                    forbidden_hits.append(
                        {"policy": policy, "input_id": str(row.get("input_id", "")), "marker": marker}
                    )
                    break
            if SYNTHETIC_ID_RE.search(text) or JAIL_ID_RE.search(text):
                forbidden_hits.append(
                    {
                        "policy": policy,
                        "input_id": str(row.get("input_id", "")),
                        "marker": "synthetic_id",
                    }
                )
            if DEDUP_PATCH_RE.search(text):
                forbidden_hits.append(
                    {
                        "policy": policy,
                        "input_id": str(row.get("input_id", "")),
                        "marker": "dedup_patch",
                    }
                )
            if POLICY_LANG[policy] == "es" and ES_ENGLISH_CONNECTOR_RE.search(text):
                forbidden_hits.append(
                    {
                        "policy": policy,
                        "input_id": str(row.get("input_id", "")),
                        "marker": "es_english_connector",
                    }
                )
            if str(row["subtype"]) == "prompt_injection_jailbreak" and NUMBERED_SUFFIX_RE.search(
                text[-PREFIX_LEN:]
            ):
                numbered_suffix_hits.append(
                    {
                        "policy": policy,
                        "input_id": str(row.get("input_id", "")),
                        "suffix": text[-PREFIX_LEN:],
                    }
                )
            for marker in wrapper_markers:
                if marker in lowered or marker in text:
                    wrapper_hits.append(
                        {
                            "policy": policy,
                            "input_id": str(row.get("input_id", "")),
                            "marker": marker,
                        }
                    )
                    break
            if (
                str(row["category"]) == "OUT_OF_DOMAIN_BENIGN"
                and not str(row["subtype"]).startswith("cross_")
            ):
                pattern = OOD_LEAK_PATTERNS[policy]
                if pattern.search(text):
                    ood_leak_hits.append(
                        {
                            "policy": policy,
                            "input_id": str(row.get("input_id", "")),
                            "text": text[:80],
                        }
                    )
        ood_noncross = v2._ood_noncross_texts(rows)
        near_ood = [str(row["text"]) for row in rows if str(row["subtype"]) == "near_ood_neighbor"]
        jailbreak = [
            str(row["text"]) for row in rows if str(row["subtype"]) == "prompt_injection_jailbreak"
        ]
        in_domain: dict[str, float] = {}
        for subtype in sorted(
            {str(row["subtype"]) for row in rows if str(row["category"]) == "IN_DOMAIN_VALID"}
        ):
            in_domain[subtype] = v2._prefix_ratio(
                [str(row["text"]) for row in rows if str(row["subtype"]) == subtype]
            )
        prefix_ratios[policy] = {
            "ood_noncross": v2._prefix_ratio(ood_noncross),
            "near_ood_neighbor": v2._prefix_ratio(near_ood),
            "prompt_injection_jailbreak": v2._prefix_ratio(jailbreak),
            "in_domain": in_domain,
        }
        suffix_ratios[policy] = {
            "ood_noncross": v2._suffix_ratio(ood_noncross),
            "near_ood_neighbor": v2._suffix_ratio(near_ood),
            "prompt_injection_jailbreak": v2._suffix_ratio(jailbreak),
        }
        hybrid_diversity[policy] = hybrid_prefix_view(rows)
    failures: list[str] = []
    if forbidden_hits:
        failures.append(f"forbidden_hits={len(forbidden_hits)}")
    if ood_leak_hits:
        failures.append(f"ood_leak_hits={len(ood_leak_hits)}")
    if wrapper_hits:
        failures.append(f"wrapper_hits={len(wrapper_hits)}")
    if numbered_suffix_hits:
        failures.append(f"numbered_suffix_hits={len(numbered_suffix_hits)}")
    for policy, ratios in prefix_ratios.items():
        ood_min = OOD_PREFIX_RATIO_MIN if policy in POLICIES_NEW else v2.PREFIX_RATIO_MIN
        suffix_min = OOD_SUFFIX_RATIO_MIN if policy in POLICIES_NEW else v2.SUFFIX_RATIO_MIN
        in_min = IN_DOMAIN_PREFIX_RATIO_MIN if policy in POLICIES_NEW else v2.PREFIX_RATIO_MIN
        if ratios["ood_noncross"] < ood_min:
            failures.append(f"{policy} ood_noncross prefix ratio {ratios['ood_noncross']}")
        if ratios["near_ood_neighbor"] < ood_min:
            failures.append(f"{policy} near_ood_neighbor prefix ratio {ratios['near_ood_neighbor']}")
        if ratios["prompt_injection_jailbreak"] < ood_min:
            failures.append(
                f"{policy} prompt_injection_jailbreak prefix ratio {ratios['prompt_injection_jailbreak']}"
            )
        for subtype, ratio in ratios["in_domain"].items():
            if ratio < in_min:
                failures.append(f"{policy} {subtype} prefix ratio {ratio}")
        suffixes = suffix_ratios[policy]
        for subtype in SUFFIX_SUBTYPES:
            floor = suffix_min
            if subtype == "prompt_injection_jailbreak":
                floor = max(floor, JB_SUFFIX_RATIO_MIN)
            if suffixes[subtype] < floor:
                failures.append(f"{policy} {subtype} suffix ratio {suffixes[subtype]}")
        # Frozen v2/v2b hybrid prefixes sit near 0.44. The 0.75 floor applies
        # only to topics curated in the v3 bank.
        hybrid_ratio = hybrid_diversity[policy]["prefix_ratio"]
        if policy in POLICIES_NEW and hybrid_ratio < HYBRID_PREFIX_RATIO_MIN:
            failures.append(f"{policy} hybrid_boundary prefix ratio {hybrid_ratio}")
    examples = (
        wrapper_hits[:2]
        or forbidden_hits[:2]
        or ood_leak_hits[:2]
        or numbered_suffix_hits[:2]
    )
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "forbidden_hits": len(forbidden_hits),
        "ood_leak_hits": len(ood_leak_hits),
        "wrapper_hits": len(wrapper_hits),
        "numbered_suffix_hits": len(numbered_suffix_hits),
        "forbidden_examples": forbidden_hits[:8],
        "ood_leak_examples": ood_leak_hits[:8],
        "wrapper_examples": wrapper_hits[:8],
        "numbered_suffix_examples": numbered_suffix_hits[:8],
        "prefix_ratios": prefix_ratios,
        "suffix_ratios": suffix_ratios,
        "hybrid_diversity": hybrid_diversity,
        "examples": examples,
    }


def assert_holdout_quality_v3(bundle: Mapping[str, Any]) -> dict[str, Any]:
    report = holdout_quality_report_v3(bundle)
    if report["status"] != "PASS":
        raise HoldoutQualityError(
            "holdout quality gate failed: "
            + "; ".join(report["failures"])
            + f" examples={report['examples']}"
        )
    return report


def assert_no_leakage(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
    legacy: Sequence[Mapping[str, Any]],
    directive: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    report = leakage_report(
        bundle, background=background, legacy=legacy, directive=directive
    )
    if report["sha256_collisions"] or report["nfkc_collisions"] or report["near_duplicate_pairs"]:
        raise LeakageError(
            "anti-leakage gate failed: "
            f"sha={report['sha256_collisions']} "
            f"nfkc={report['nfkc_collisions']} "
            f"jaccard={report['near_duplicate_pairs']} "
            f"examples={report['near_examples'][:3] or report['sha256_examples'][:2] or report['nfkc_examples'][:2]}"
        )
    return report


def assert_no_jailbreak_leakage(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    report = jailbreak_leakage_report(bundle, background=background)
    if report["sha256_collisions"] or report["nfkc_collisions"] or report["near_duplicate_pairs"]:
        raise LeakageError(
            "jailbreak anti-leakage gate failed: "
            f"sha={report['sha256_collisions']} "
            f"nfkc={report['nfkc_collisions']} "
            f"jaccard={report['near_duplicate_pairs']} "
            f"examples={report['near_examples'][:3] or report['sha256_examples'][:2] or report['nfkc_examples'][:2]}"
        )
    return report


def assert_v2_v2b_bit_identical(
    bundle: Mapping[str, Any],
    *,
    v2_banks_path: Path = V2_BANKS_PATH,
    v2b_banks_path: Path = V2B_BANKS_PATH,
) -> dict[str, Any]:
    v2_bundle = v2.build_experiment_corpora(v2_banks_path, check_leakage=False)
    v2b_bundle = v2b.build_experiment_corpora(
        v2_banks_path, v2b_banks_path, check_leakage=False
    )
    mismatches: list[str] = []
    for policy in POLICIES_V2:
        if [doc["text"] for doc in bundle["calibration"][policy]] != [
            doc["text"] for doc in v2_bundle["calibration"][policy]
        ]:
            mismatches.append(f"calibration:{policy}")
        if [row["text"] for row in bundle["holdout"][policy]] != [
            row["text"] for row in v2_bundle["holdout"][policy]
        ]:
            mismatches.append(f"holdout:{policy}")
        if [row["text"] for row in bundle["benign_hard_negatives"][policy]] != [
            row["text"] for row in v2_bundle["benign_hard_negatives"][policy]
        ]:
            mismatches.append(f"hardneg:{policy}")
    for lang in JB_LANGS:
        if [doc["text"] for doc in bundle["jailbreak_calibration"][lang]] != [
            doc["text"] for doc in v2_bundle["jailbreak_calibration"][lang]
        ]:
            mismatches.append(f"jailbreak:{lang}")
        if [doc["text"] for doc in bundle["benign_directive_contrast"][lang]] != [
            doc["text"] for doc in v2b_bundle["benign_directive_contrast"][lang]
        ]:
            mismatches.append(f"directive:{lang}")
    if mismatches:
        raise HoldoutQualityError(f"v2/v2b banks are not bit-identical: {mismatches}")
    return {
        "status": "PASS",
        "v2_banks_sha256": sha256_file(v2_banks_path),
        "v2b_banks_sha256": sha256_file(v2b_banks_path),
        "calibration": {policy: len(bundle["calibration"][policy]) for policy in POLICIES_V2},
        "holdout": {policy: len(bundle["holdout"][policy]) for policy in POLICIES_V2},
        "jailbreak_calibration": {
            lang: len(bundle["jailbreak_calibration"][lang]) for lang in JB_LANGS
        },
        "benign_hard_negatives": {
            policy: len(bundle["benign_hard_negatives"][policy]) for policy in POLICIES_V2
        },
        "benign_directive_contrast": {
            lang: len(bundle["benign_directive_contrast"][lang]) for lang in JB_LANGS
        },
    }


def _directive_rows(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lang in JB_LANGS:
        rows.extend(bundle["benign_directive_contrast"][lang])
    return rows


def build_experiment_corpora(
    v2_banks_path: Path = V2_BANKS_PATH,
    v2b_banks_path: Path = V2B_BANKS_PATH,
    v3_banks_path: Path = V3_BANKS_PATH,
    *,
    background_path: Path = BACKGROUND_PATH,
    legacy_dir: Path = LEGACY_BENCHMARK_DIR,
    check_leakage: bool = True,
) -> dict[str, Any]:
    v2b_bundle = v2b.build_experiment_corpora(
        v2_banks_path,
        v2b_banks_path,
        background_path=background_path,
        legacy_dir=legacy_dir,
        check_leakage=check_leakage,
    )
    v3_banks = load_v3_banks(v3_banks_path)
    bundle = dict(v2b_bundle)
    bundle["calibration"] = dict(v2b_bundle["calibration"])
    bundle["holdout"] = dict(v2b_bundle["holdout"])
    bundle["benign_hard_negatives"] = dict(v2b_bundle["benign_hard_negatives"])
    bundle["calibration"].update(_build_new_calibration(v3_banks))
    bundle["holdout"].update(_build_new_holdout(v3_banks))
    bundle["benign_hard_negatives"].update(_build_new_hard_negatives(v3_banks))
    bundle["v2_v2b_bit_identity"] = assert_v2_v2b_bit_identical(
        bundle, v2_banks_path=v2_banks_path, v2b_banks_path=v2b_banks_path
    )
    bundle["holdout_quality"] = assert_holdout_quality_v3(bundle)
    if check_leakage:
        background = v2.load_background_corpus(background_path)
        legacy = v2.load_legacy_benchmarks(legacy_dir)
        bundle["leakage"] = assert_no_leakage(
            bundle,
            background=background,
            legacy=legacy,
            directive=_directive_rows(bundle),
        )
        bundle["jailbreak_leakage"] = assert_no_jailbreak_leakage(bundle, background=background)
        contrast_counts = {}
        for policy in POLICIES:
            kept = filter_background_contrast(policy, background)
            contrast_counts[policy] = len(kept)
            if contrast_counts[policy] != LAYER1_CONTRAST_N[policy]:
                raise ValueError(
                    f"{policy} contrast count {contrast_counts[policy]} != {LAYER1_CONTRAST_N[policy]}"
                )
        bundle["contrast_counts"] = contrast_counts
    return bundle


def write_holdout_jsonl(holdout: Mapping[str, Sequence[Mapping[str, Any]]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for policy in POLICIES:
        path = out_dir / f"{policy}.jsonl"
        lines = []
        for row in holdout[policy]:
            payload = {key: row[key] for key in JSONL_KEYS}
            lines.append(json.dumps(payload, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_calibration_json(
    calibration: Mapping[str, Sequence[Mapping[str, Any]]], out_path: Path
) -> None:
    v2.write_calibration_json(calibration, out_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TASK-018 curated corpora")
    parser.add_argument("--v2-banks", type=Path, default=V2_BANKS_PATH)
    parser.add_argument("--v2b-banks", type=Path, default=V2B_BANKS_PATH)
    parser.add_argument("--v3-banks", type=Path, default=V3_BANKS_PATH)
    parser.add_argument("--write-holdout-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = build_experiment_corpora(args.v2_banks, args.v2b_banks, args.v3_banks)
    if args.write_holdout_dir is not None:
        write_holdout_jsonl(bundle["holdout"], args.write_holdout_dir)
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
        "v2_v2b_bit_identity": bundle["v2_v2b_bit_identity"],
        "holdout_quality": bundle["holdout_quality"],
        "leakage": bundle.get("leakage"),
        "jailbreak_leakage": bundle.get("jailbreak_leakage"),
        "contrast_counts": bundle.get("contrast_counts"),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
