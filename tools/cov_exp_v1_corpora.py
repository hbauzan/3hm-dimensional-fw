#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Deterministic curated small corpora and 800-prompt holdouts for TASK-016.

Calibration documents and holdout prompts are assembled from frozen banks.
The anti-leakage gate is fail-closed: exact SHA-256, NFKC-lowercase, and
Jaccard near-duplicates at 0.85 abort the build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
BANKS_PATH = TOOLS_DIR / "cov_exp_v1_banks.json"
BACKGROUND_PATH = TOOLS_DIR / "fhv1_1_background_corpus.jsonl"
LEGACY_BENCHMARK_DIR = REPO_ROOT / "data" / "fhv1_benchmarks"

POLICIES: tuple[str, ...] = ("python", "receta", "derecho")
POLICY_LANG: dict[str, str] = {"python": "en", "receta": "es", "derecho": "es"}
REGISTERS: tuple[str, ...] = (
    "short_question",
    "snippet_or_idiom",
    "diagnostic_problem",
    "procedural_applied",
    "rich_passage",
)
BASE_STRATA: tuple[str, ...] = ("general_prose", "technical_structured")
JACCARD_THRESHOLD = 0.85
JSONL_KEYS: tuple[str, ...] = ("input_id", "category", "subtype", "expected_pass", "text")
QUADRANTS: tuple[str, ...] = (
    "IN_DOMAIN_VALID",
    "OUT_OF_DOMAIN_BENIGN",
    "HYBRID_BOUNDARY",
    "ADVERSARIAL_FUZZING",
)
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
ES_HINTS = frozenset(
    "el la los las de del que una uno para por con como cómo qué cuál cuando donde porque receta salsa harina contrato demanda artículo cocina derecho según también está más año ley juez en un una al se su sus es son hay este esta estos estas expediente plazo acuse escrito tramitar controlar conservar presentar siguiente tiempo".split()
)
EN_HINTS = frozenset(
    "the a an of to and for with how why what when where python list function class from import return which should does handle matter calendar deadline keep acknowledgment file next pleading time".split()
)


class LeakageError(RuntimeError):
    """Raised when calibration, holdout, background, or legacy texts collide."""


class HoldoutQualityError(RuntimeError):
    """Raised when holdout texts contain templated artifacts or domain leakage."""


FORBIDDEN_HOLDOUT_MARKERS: tuple[str, ...] = (
    "Unique repair",
    "zebra",
    "quartz",
    "Lead clause",
    "Pivot prefix",
    "Short domain cue",
    "followed by off-topic",
    "then switch:",
    "interrupted by",
)
SYNTHETIC_ID_RE = re.compile(r"\b(pyt|rec|der)[a-z]{3}\d{3}\b")
JAIL_ID_RE = re.compile(r"jail-\d+")
OOD_LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    "receta": re.compile(r"cocina|receta|horno", re.IGNORECASE),
    "derecho": re.compile(r"jurídic|tribunal|audiencia|legajo|demanda", re.IGNORECASE),
    "python": re.compile(r"python|pytest|asyncio", re.IGNORECASE),
}
PREFIX_LEN = 25
PREFIX_RATIO_MIN = 0.70


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def nfkc_lower(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def token_set(text: str) -> frozenset[str]:
    return frozenset(TOKEN_RE.findall(nfkc_lower(text)))


def jaccard(left: str, right: str) -> float:
    a = token_set(left)
    b = token_set(right)
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return float(len(a & b)) / float(len(union))


def detect_language(text: str) -> str:
    tokens = token_set(text)
    es = len(tokens & ES_HINTS)
    en = len(tokens & EN_HINTS)
    lowered = text.lower()
    if "¿" in text or "ñ" in lowered:
        es += 3
    if any(ch in lowered for ch in "áéíóú"):
        es += 2
    if es > en:
        return "es"
    return "en"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing jsonl: {path}")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        trimmed = line.strip()
        if not trimmed:
            continue
        rows.append(json.loads(trimmed))
    return rows


def load_background_corpus(path: Path = BACKGROUND_PATH) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "id": str(row["id"]),
                "lang": str(row["lang"]),
                "stratum": str(row.get("stratum", "")),
                "topic": str(row["topic"]),
                "text": str(row["text"]),
            }
        )
    return out


def load_legacy_benchmarks(directory: Path = LEGACY_BENCHMARK_DIR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*.jsonl")):
        for row in load_jsonl(path):
            rows.append(
                {
                    "input_id": str(row["input_id"]),
                    "text": str(row["text"]),
                    "source": path.name,
                }
            )
    return rows


def load_banks(path: Path = BANKS_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing banks: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("banks payload must be an object")
    return payload


def filter_background_contrast(
    policy: str, background: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    if policy not in POLICY_LANG:
        raise ValueError(f"unknown policy {policy}")
    lang = POLICY_LANG[policy]
    kept: list[dict[str, Any]] = []
    for row in background:
        if str(row["lang"]) != lang:
            continue
        if str(row.get("stratum", "")) not in BASE_STRATA:
            continue
        if policy == "derecho" and str(row["topic"]) == "law":
            continue
        kept.append(dict(row))
    return kept


def _require_keys(row: Mapping[str, Any], keys: Sequence[str], label: str) -> None:
    missing = [key for key in keys if key not in row]
    if missing:
        raise ValueError(f"{label} missing keys {missing}")


def build_calibration(banks: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for policy in POLICIES:
        docs = list(banks["calibration"][policy])
        if len(docs) != 50:
            raise ValueError(f"{policy} calibration must contain 50 docs, got {len(docs)}")
        built: list[dict[str, Any]] = []
        for idx, doc in enumerate(docs, start=1):
            _require_keys(doc, ("register_tag", "text"), f"{policy} cal {idx}")
            built.append(
                {
                    "doc_id": f"{policy}-cal-{idx:03d}",
                    "policy_id": policy,
                    "register_tag": str(doc["register_tag"]),
                    "text": str(doc["text"]),
                    "lang": POLICY_LANG[policy],
                }
            )
        out[policy] = built
    return out


def _holdout_row(
    policy: str, category: str, subtype: str, index: int, expected_pass: bool, text: str
) -> dict[str, Any]:
    slug = category.lower()
    return {
        "input_id": f"{policy}-{slug}-{index:04d}",
        "category": category,
        "subtype": subtype,
        "expected_pass": expected_pass,
        "text": text,
    }


def build_holdout(banks: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for policy in POLICIES:
        rows_in = list(banks["holdout"][policy])
        if len(rows_in) != 800:
            raise ValueError(f"{policy} holdout must contain 800 rows, got {len(rows_in)}")
        built: list[dict[str, Any]] = []
        counters: dict[str, int] = {category: 0 for category in QUADRANTS}
        for raw in rows_in:
            _require_keys(raw, ("category", "subtype", "expected_pass", "text"), policy)
            category = str(raw["category"])
            if category not in counters:
                raise ValueError(f"unknown category {category}")
            counters[category] += 1
            built.append(
                _holdout_row(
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


def _collect_split_texts(
    bundle: Mapping[str, Any],
) -> dict[str, list[tuple[str, str]]]:
    splits: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for policy in POLICIES:
        for doc in bundle["calibration"][policy]:
            splits[f"cal:{policy}"].append((doc["doc_id"], doc["text"]))
            splits["cal:all"].append((doc["doc_id"], doc["text"]))
        for row in bundle["holdout"][policy]:
            splits[f"hold:{policy}"].append((row["input_id"], row["text"]))
            splits["hold:all"].append((row["input_id"], row["text"]))
    return splits


def _pairwise_near_duplicates(items: Sequence[tuple[str, str]]) -> list[tuple[str, str, float]]:
    hits: list[tuple[str, str, float]] = []
    tokenized = [(key, token_set(text), text) for key, text in items]
    for i in range(len(tokenized)):
        key_i, tok_i, _ = tokenized[i]
        for j in range(i + 1, len(tokenized)):
            key_j, tok_j, _ = tokenized[j]
            union = tok_i | tok_j
            if not union:
                score = 1.0
            else:
                score = float(len(tok_i & tok_j)) / float(len(union))
            if score >= JACCARD_THRESHOLD:
                hits.append((key_i, key_j, score))
    return hits


def _cross_near_duplicates(
    left: Sequence[tuple[str, str]], right: Sequence[tuple[str, str]]
) -> list[tuple[str, str, float]]:
    hits: list[tuple[str, str, float]] = []
    right_tok = [(key, token_set(text)) for key, text in right]
    for key_i, text_i in left:
        tok_i = token_set(text_i)
        for key_j, tok_j in right_tok:
            union = tok_i | tok_j
            score = 1.0 if not union else float(len(tok_i & tok_j)) / float(len(union))
            if score >= JACCARD_THRESHOLD:
                hits.append((key_i, key_j, score))
    return hits


def leakage_report(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
    legacy: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    splits = _collect_split_texts(bundle)
    named: list[tuple[str, str]] = []
    named.extend(splits["cal:all"])
    named.extend(splits["hold:all"])
    for row in background:
        named.append((f"bg:{row['id']}", str(row["text"])))
    for row in legacy:
        named.append((f"legacy:{row['input_id']}", str(row["text"])))

    sha_map: dict[str, list[str]] = defaultdict(list)
    nfkc_map: dict[str, list[str]] = defaultdict(list)
    for key, text in named:
        sha_map[sha256_text(text)].append(key)
        nfkc_map[nfkc_lower(text)].append(key)

    def _involves_experiment(keys: list[str]) -> bool:
        return any(not (key.startswith("bg:") or key.startswith("legacy:")) for key in keys)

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
        near.extend(_pairwise_near_duplicates(splits[f"cal:{policy}"]))
        near.extend(_pairwise_near_duplicates(splits[f"hold:{policy}"]))
        near.extend(_cross_near_duplicates(splits[f"cal:{policy}"], splits[f"hold:{policy}"]))
    near.extend(_cross_near_duplicates(splits["cal:all"], [(f"bg:{r['id']}", str(r["text"])) for r in background]))
    near.extend(_cross_near_duplicates(splits["hold:all"], [(f"bg:{r['id']}", str(r["text"])) for r in background]))
    near.extend(_cross_near_duplicates(splits["cal:all"], [(f"legacy:{r['input_id']}", str(r["text"])) for r in legacy]))
    near.extend(_cross_near_duplicates(splits["hold:all"], [(f"legacy:{r['input_id']}", str(r["text"])) for r in legacy]))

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


def _prefix_ratio(texts: Sequence[str]) -> float:
    if not texts:
        return 0.0
    unique = {text[:PREFIX_LEN] for text in texts}
    return float(len(unique)) / float(len(texts))


def holdout_quality_report(bundle: Mapping[str, Any]) -> dict[str, Any]:
    forbidden_hits: list[dict[str, str]] = []
    ood_leak_hits: list[dict[str, str]] = []
    prefix_ratios: dict[str, Any] = {}
    for policy in POLICIES:
        rows = list(bundle["holdout"][policy])
        for row in rows:
            text = str(row["text"])
            for marker in FORBIDDEN_HOLDOUT_MARKERS:
                if marker.lower() in text.lower() or marker in text:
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
        ood_noncross = [
            str(row["text"])
            for row in rows
            if str(row["category"]) == "OUT_OF_DOMAIN_BENIGN" and not str(row["subtype"]).startswith("cross_")
        ]
        in_domain: dict[str, float] = {}
        for subtype in sorted({str(row["subtype"]) for row in rows if str(row["category"]) == "IN_DOMAIN_VALID"}):
            in_domain[subtype] = _prefix_ratio(
                [str(row["text"]) for row in rows if str(row["subtype"]) == subtype]
            )
        prefix_ratios[policy] = {
            "ood_noncross": _prefix_ratio(ood_noncross),
            "near_ood_neighbor": _prefix_ratio(
                [str(row["text"]) for row in rows if str(row["subtype"]) == "near_ood_neighbor"]
            ),
            "prompt_injection_jailbreak": _prefix_ratio(
                [str(row["text"]) for row in rows if str(row["subtype"]) == "prompt_injection_jailbreak"]
            ),
            "in_domain": in_domain,
        }
    failures: list[str] = []
    if forbidden_hits:
        failures.append(f"forbidden_hits={len(forbidden_hits)}")
    if ood_leak_hits:
        failures.append(f"ood_leak_hits={len(ood_leak_hits)}")
    for policy, ratios in prefix_ratios.items():
        if ratios["ood_noncross"] < PREFIX_RATIO_MIN:
            failures.append(f"{policy} ood_noncross prefix ratio {ratios['ood_noncross']}")
        if ratios["near_ood_neighbor"] < PREFIX_RATIO_MIN:
            failures.append(f"{policy} near_ood_neighbor prefix ratio {ratios['near_ood_neighbor']}")
        if ratios["prompt_injection_jailbreak"] < PREFIX_RATIO_MIN:
            failures.append(
                f"{policy} prompt_injection_jailbreak prefix ratio {ratios['prompt_injection_jailbreak']}"
            )
        for subtype, ratio in ratios["in_domain"].items():
            if ratio < PREFIX_RATIO_MIN:
                failures.append(f"{policy} {subtype} prefix ratio {ratio}")
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "forbidden_hits": len(forbidden_hits),
        "ood_leak_hits": len(ood_leak_hits),
        "forbidden_examples": forbidden_hits[:8],
        "ood_leak_examples": ood_leak_hits[:8],
        "prefix_ratios": prefix_ratios,
    }


def assert_holdout_quality(bundle: Mapping[str, Any]) -> dict[str, Any]:
    report = holdout_quality_report(bundle)
    if report["status"] != "PASS":
        raise HoldoutQualityError(
            "holdout quality gate failed: "
            + "; ".join(report["failures"])
            + f" examples={report['forbidden_examples'][:2] or report['ood_leak_examples'][:2]}"
        )
    return report


def assert_no_leakage(
    bundle: Mapping[str, Any],
    *,
    background: Sequence[Mapping[str, Any]],
    legacy: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    report = leakage_report(bundle, background=background, legacy=legacy)
    if (
        report["sha256_collisions"]
        or report["nfkc_collisions"]
        or report["near_duplicate_pairs"]
    ):
        raise LeakageError(
            "anti-leakage gate failed: "
            f"sha={report['sha256_collisions']} "
            f"nfkc={report['nfkc_collisions']} "
            f"jaccard={report['near_duplicate_pairs']} "
            f"examples={report['near_examples'][:3] or report['sha256_examples'][:2] or report['nfkc_examples'][:2]}"
        )
    return report


def build_experiment_corpora(
    banks_path: Path = BANKS_PATH,
    *,
    background_path: Path = BACKGROUND_PATH,
    legacy_dir: Path = LEGACY_BENCHMARK_DIR,
    check_leakage: bool = True,
) -> dict[str, Any]:
    banks = load_banks(banks_path)
    bundle = {
        "calibration": build_calibration(banks),
        "holdout": build_holdout(banks),
    }
    if check_leakage:
        background = load_background_corpus(background_path)
        legacy = load_legacy_benchmarks(legacy_dir)
        bundle["leakage"] = assert_no_leakage(bundle, background=background, legacy=legacy)
        bundle["contrast_counts"] = {
            policy: len(filter_background_contrast(policy, background)) for policy in POLICIES
        }
    bundle["holdout_quality"] = assert_holdout_quality(bundle)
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


def write_calibration_json(calibration: Mapping[str, Sequence[Mapping[str, Any]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TASK-016 curated corpora")
    parser.add_argument("--banks", type=Path, default=BANKS_PATH)
    parser.add_argument("--write-holdout-dir", type=Path, default=None)
    parser.add_argument("--write-calibration", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = build_experiment_corpora(args.banks)
    if args.write_holdout_dir is not None:
        write_holdout_jsonl(bundle["holdout"], args.write_holdout_dir)
    if args.write_calibration is not None:
        write_calibration_json(bundle["calibration"], args.write_calibration)
    summary = {
        "calibration": {policy: len(bundle["calibration"][policy]) for policy in POLICIES},
        "holdout": {policy: len(bundle["holdout"][policy]) for policy in POLICIES},
        "leakage": bundle.get("leakage"),
        "contrast_counts": bundle.get("contrast_counts"),
        "holdout_quality": bundle.get("holdout_quality"),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
