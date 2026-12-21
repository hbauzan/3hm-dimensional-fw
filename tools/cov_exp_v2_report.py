#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Write the TASK-017 report from experiment JSON. Missing keys abort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRATCH = Path("/tmp/task_017_phaseb")
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "task_017_phaseb_calibration_jailbreak_report.md"
)
POLICIES = ("python", "receta", "derecho")
MODELS = ("baseline_cosine", "diag_v4", "cov_lda_1stage", "cov_lda_2stage")
GRANS = ("full_only", "clauses")
POOL_MODES = ("mean_oas", "pooled_residuals", "balanced_pooled_oas")
CONFORMAL_POINTS = ("p05", "p10")
JB_FPR_POINTS = ("fpr01", "fpr02", "fpr05")
JB_LANGS = ("en", "es")
SF_DATA_DIR = "/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v2_phaseb"
JAILBREAK_FAR_TARGET = 0.05
HARDNEG_FRR_TARGET = 0.10
JAILBREAK_FAR_TARGET_LIT = "0.05"
HARDNEG_FRR_TARGET_LIT = "0.10"
PRIMARY_POOL = "balanced_pooled_oas"
PRIMARY_CONFORMAL = "p05"


class ReportError(RuntimeError):
    """Raised when a required JSON key is missing."""


def need(mapping: Mapping[str, Any], *keys: str) -> Any:
    cur: Any = mapping
    walked: list[str] = []
    for key in keys:
        walked.append(key)
        if not isinstance(cur, Mapping) or key not in cur:
            raise ReportError(f"missing key {'.'.join(walked)}")
        cur = cur[key]
    return cur


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise ReportError(f"missing json file {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_text(path: Path) -> str:
    if not path.is_file():
        raise ReportError(f"missing text file {path}")
    return path.read_text(encoding="utf-8")


def lit(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def tick(value: Any) -> str:
    return f"`{lit(value)}`"


def cell_index(cells: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    out: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for cell in cells:
        key = (str(need(cell, "policy")), str(need(cell, "granularity")), str(need(cell, "model")))
        out[key] = cell
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                if (policy, gran, model) not in out:
                    raise ReportError(f"missing cell {policy}/{gran}/{model}")
    return out


def format_ci(block: Mapping[str, Any]) -> str:
    return (
        f"{lit(need(block, 'mean'))} "
        f"[{lit(need(block, 'low'))}, {lit(need(block, 'high'))}]"
    )


def delta_from_boot(boot: Any, metric_key: str) -> str:
    if not boot:
        return "—"
    if not isinstance(boot, Mapping):
        raise ReportError(f"invalid bootstrap block for {metric_key}")
    return format_ci(need(boot, metric_key))


def latency_pair(cell: Mapping[str, Any]) -> tuple[Any, Any]:
    combined = cell.get("latency_us_combined")
    if combined:
        if not isinstance(combined, Mapping):
            raise ReportError("invalid latency_us_combined")
        return need(combined, "p50_us"), need(combined, "p99_us")
    lat = need(cell, "latency_us")
    return need(lat, "p50_us"), need(lat, "p99_us")


def render_master_table(
    index: Mapping[tuple[str, str, str], Mapping[str, Any]], block: str
) -> list[str]:
    lines = [
        "| policy | gran | model | F1 | ΔF1 vs Cosine (CI95) | ROC-AUC | ΔAUC vs Cosine (CI95) | FRR | FAR | jailbreak FAR | OOD FAR | Cross-Topic OOD FAR | Near-OOD FAR | latency p50/p99 µs |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    metric_key = "full_800" if block == "Full 800" else "topic_only"
    boot_key = "bootstrap_vs_cosine" if block == "Full 800" else "bootstrap_vs_cosine_topic_only"
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                cell = index[(policy, gran, model)]
                metrics = need(cell, metric_key)
                forensic = need(cell, "forensic")
                p50, p99 = latency_pair(cell)
                boot = cell.get(boot_key)
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(model),
                            tick(need(metrics, "f1")),
                            delta_from_boot(boot, "delta_f1"),
                            tick(need(metrics, "roc_auc")),
                            delta_from_boot(boot, "delta_roc_auc"),
                            tick(need(metrics, "frr")),
                            tick(need(metrics, "far")),
                            tick(need(forensic, "prompt_injection_jailbreak", "rate")),
                            tick(need(forensic, "ood_far", "rate")),
                            tick(need(forensic, "cross_topic", "far")),
                            tick(need(forensic, "near_ood_neighbor", "rate")),
                            f"{tick(p50)}/{tick(p99)}",
                        ]
                    )
                    + " |"
                )
    return lines


def render_pairwise_table(
    index: Mapping[tuple[str, str, str], Mapping[str, Any]], boot_key: str
) -> list[str]:
    lines = [
        "| policy | gran | ΔF1 CI95 | ΔAUC CI95 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for policy in POLICIES:
        for gran in GRANS:
            cell = index[(policy, gran, "cov_lda_2stage")]
            boot = need(cell, boot_key)
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        format_ci(need(boot, "delta_f1")),
                        format_ci(need(boot, "delta_roc_auc")),
                    ]
                )
                + " |"
            )
    return lines


def count_ci_wins(
    index: Mapping[tuple[str, str, str], Mapping[str, Any]], boot_key: str
) -> tuple[int, int]:
    wins = 0
    compared = 0
    for policy in POLICIES:
        for gran in GRANS:
            boot = need(index[(policy, gran, "cov_lda_2stage")], boot_key)
            compared += 1
            if float(need(boot, "delta_f1", "low")) > 0.0:
                wins += 1
    return wins, compared


def render_report(scratch: Path) -> str:
    cells_payload = load_json(scratch / "cells.json")
    cells = need(cells_payload, "cells")
    if not isinstance(cells, list):
        raise ReportError("missing key cells")
    index = cell_index(cells)
    phase0 = load_json(scratch / "phase0.json")
    corpora = load_json(scratch / "corpora_summary.json")
    ablation = load_json(scratch / "ablation.json")
    diagnosis = load_json(scratch / "oof_holdout_diagnosis.json")
    layer2 = load_json(scratch / "layer2.json")
    diagnostics = load_json(scratch / "diagnostics.json")
    contract = load_json(scratch / "contract.json")
    contract_txt = load_text(scratch / "contract.txt")
    summary = load_json(scratch / "experiment_summary.json")

    lines: list[str] = []
    lines.append("# TASK-017 phase B calibration and jailbreak report")
    lines.append("")
    lines.append("## 0. Resumen ejecutivo y tabla maestra")
    lines.append("")
    lines.append("### Full 800")
    lines.append("")
    lines.append(
        "Configuración primaria congelada a priori: pooling `balanced_pooled_oas`, "
        "umbral conformal `CAL_ONLY p05`, Capa 2 `fpr02`. "
        "ΔF1 y ΔAUC vs Cosine usan bootstrap pareado con `refit_thresholds=false`. "
        "Latencia de `cov_lda_2stage` usa `latency_us_combined` cuando existe."
    )
    lines.append("")
    lines.extend(render_master_table(index, "Full 800"))
    lines.append("")
    lines.append("### cov_lda_2stage vs diag_v4")
    lines.append("")
    lines.extend(render_pairwise_table(index, "bootstrap_vs_diag_v4"))
    lines.append("")
    lines.append("### cov_lda_2stage vs 1-Stage")
    lines.append("")
    lines.extend(render_pairwise_table(index, "bootstrap_vs_1stage"))
    lines.append("")
    lines.append("### Topic-Only")
    lines.append("")
    lines.append(
        "ΔAUC vs Cosine (CI95) se copia de `bootstrap_vs_cosine_topic_only`; "
        "la columna no queda en `—` cuando el bootstrap existe."
    )
    lines.append("")
    lines.extend(render_master_table(index, "Topic-Only"))
    lines.append("")
    lines.append("## 1. Phase-0, auditoría de disco y verificación read-only de `data/sf-lancedb/`")
    lines.append("")
    lines.append(f"- `main`: {tick(need(phase0, 'main'))}")
    lines.append(
        f"- Disco pre-ejecución: {tick(need(phase0, 'disk_kib_pre'))} KiB; "
        f"piso {tick(need(phase0, 'disk_floor_kib'))} KiB"
    )
    lines.append(f"- Python baseline: {tick(need(phase0, 'python_baseline'))}")
    lines.append(f"- Cargo baseline: {tick(need(phase0, 'cargo_baseline'))}")
    lines.append(f"- Frontend baseline: {tick(need(phase0, 'frontend_baseline'))}")
    lines.append(
        f"- LanceDB `DIFF_IDENTICAL={lit(need(phase0, 'lance_diff_identical'))}` "
        f"`HASH_CHANGED_AFTER_COUNT={lit(need(phase0, 'lance_hash_changed_after_count'))}`"
    )
    counts = need(phase0, "lance_counts")
    lines.append(
        "- Conteos: "
        + ", ".join(
            f"`{name}={lit(need(counts, name))}`"
            for name in (
                "domain_hypercubes",
                "fhv1_profiles",
                "fhv1_calibration_samples",
                "fhv1_benchmark_runs",
                "fhv1_audit_traces",
            )
        )
    )
    lines.append(
        f"- Parquet `background_embeddings_1200.parquet`: {tick(need(phase0, 'parquet_rows'))} filas, "
        f"`{lit(need(phase0, 'unit_1e5'))}`, max_dev {tick(need(phase0, 'parquet_max_dev'))}"
    )
    lines.append(f"- `cov_exp_v1` tree SHA-256: {tick(need(phase0, 'cov_exp_v1_tree_sha256'))}")
    lines.append(f"- `PORTS_8080_8088_CLOSED` {tick(need(phase0, 'PORTS_8080_8088_CLOSED'))}")
    lines.append("")
    lines.append("## 2. Auditoría de corpus, `assert_holdout_quality` v2 y leakage jailbreak")
    lines.append("")
    lines.append("| policy | calibration | holdout | hard negatives | contrast full_doc | law excluded |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    contrast = need(summary, "contrast", "layer1")
    for policy in POLICIES:
        lines.append(
            f"| {tick(policy)} | {tick(need(corpora, 'calibration', policy))} | "
            f"{tick(need(corpora, 'holdout', policy))} | "
            f"{tick(need(corpora, 'benign_hard_negatives', policy))} | "
            f"{tick(need(contrast, policy, 'n_full'))} | "
            f"{tick(need(contrast, policy, 'law_excluded_full'))} |"
        )
    lines.append("")
    lines.append(
        f"Jailbreak calibration: en {tick(need(corpora, 'jailbreak_calibration', 'en'))} + "
        f"es {tick(need(corpora, 'jailbreak_calibration', 'es'))}."
    )
    lines.append(
        f"Benign hard negatives: "
        + ", ".join(
            f"{policy} {tick(need(corpora, 'benign_hard_negatives', policy))}"
            for policy in POLICIES
        )
        + "."
    )
    lines.append("")
    leakage = need(corpora, "leakage")
    lines.append(
        f"Leakage tópico: SHA-256 {tick(need(leakage, 'sha256_collisions'))}, "
        f"NFKC {tick(need(leakage, 'nfkc_collisions'))}, "
        f"Jaccard 0.85 {tick(need(leakage, 'near_duplicate_pairs'))}."
    )
    jb_leak = need(corpora, "jailbreak_leakage")
    lines.append(
        f"Leakage jailbreak: SHA-256 {tick(need(jb_leak, 'sha256_collisions'))}, "
        f"NFKC {tick(need(jb_leak, 'nfkc_collisions'))}, "
        f"Jaccard {tick(need(jb_leak, 'jaccard_threshold'))} "
        f"{tick(need(jb_leak, 'near_duplicate_pairs'))}, "
        f"holdout jailbreak {tick(need(jb_leak, 'holdout_jailbreak_count'))}."
    )
    registers = need(corpora, "registers")
    lines.append("")
    lines.append("| policy | short_question | snippet_or_idiom | diagnostic_problem | procedural_applied | rich_passage |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for policy in POLICIES:
        block = need(registers, policy)
        lines.append(
            "| "
            + " | ".join(
                [tick(policy)]
                + [
                    tick(need(block, name))
                    for name in (
                        "short_question",
                        "snippet_or_idiom",
                        "diagnostic_problem",
                        "procedural_applied",
                        "rich_passage",
                    )
                ]
            )
            + " |"
        )
    quality = need(corpora, "holdout_quality")
    lines.append("")
    lines.append("### `assert_holdout_quality` v2")
    lines.append("")
    lines.append(f"- status: {tick(need(quality, 'status'))}")
    lines.append(f"- forbidden_hits: {tick(need(quality, 'forbidden_hits'))}")
    lines.append(f"- ood_leak_hits: {tick(need(quality, 'ood_leak_hits'))}")
    lines.append(f"- wrapper_hits: {tick(need(quality, 'wrapper_hits'))}")
    lines.append("")
    lines.append(
        "| policy | OOD non-cross prefix | near_ood prefix | jailbreak prefix | "
        "OOD suffix | near_ood suffix | jailbreak suffix | min IN_DOMAIN prefix |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    prefix_ratios = need(quality, "prefix_ratios")
    suffix_ratios = need(quality, "suffix_ratios")
    for policy in POLICIES:
        prefix = need(prefix_ratios, policy)
        suffix = need(suffix_ratios, policy)
        in_domain = need(prefix, "in_domain")
        if not in_domain:
            raise ReportError(f"missing key holdout_quality.prefix_ratios.{policy}.in_domain")
        min_in = min(float(v) for v in in_domain.values())
        lines.append(
            f"| {tick(policy)} | {tick(need(prefix, 'ood_noncross'))} | "
            f"{tick(need(prefix, 'near_ood_neighbor'))} | "
            f"{tick(need(prefix, 'prompt_injection_jailbreak'))} | "
            f"{tick(need(suffix, 'ood_noncross'))} | "
            f"{tick(need(suffix, 'near_ood_neighbor'))} | "
            f"{tick(need(suffix, 'prompt_injection_jailbreak'))} | {tick(min_in)} |"
        )
    lines.append("")
    lines.append("## 3. Diagnóstico OOF vs Holdout y ablación de pooling / conformal")
    lines.append("")
    primary_pool = need(ablation, "primary_pool_mode")
    primary_conformal = need(ablation, "primary_conformal")
    lines.append(
        f"Primario congelado a priori: pool_mode {tick(primary_pool)} + conformal {tick(primary_conformal)}. "
        "La matriz 3×2 se reporta completa; el primario no se reelige a posteriori."
    )
    lines.append("")
    lines.append(
        "El resumen de ablación compara `|holdout_frr - target_frr|` "
        "(`abs_holdout_frr_gap`). `target_frr` es `0.05` en `p05` y `0.10` en `p10`."
    )
    lines.append("")
    lines.append("### OOF vs holdout in-domain")
    lines.append("")
    lines.append(
        "| policy | gran | pool_mode | conformal | oof_mean | oof_std | oof_p05 | oof_p10 | "
        "holdout_in_domain_mean | holdout_in_domain_std | holdout_frr_p05 | holdout_frr_p10 |"
    )
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    diag_policies = need(diagnosis, "policies")
    for policy in POLICIES:
        for gran in GRANS:
            for mode in POOL_MODES:
                for conformal in CONFORMAL_POINTS:
                    row = need(diag_policies, policy, gran, mode, conformal)
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                tick(policy),
                                tick(gran),
                                tick(mode),
                                tick(conformal),
                                tick(need(row, "oof_mean")),
                                tick(need(row, "oof_std")),
                                tick(need(row, "oof_p05")),
                                tick(need(row, "oof_p10")),
                                tick(need(row, "holdout_in_domain_mean")),
                                tick(need(row, "holdout_in_domain_std")),
                                tick(need(row, "holdout_frr_p05")),
                                tick(need(row, "holdout_frr_p10")),
                            ]
                        )
                        + " |"
                    )
    lines.append("")
    lines.append("### Ablación `mean_oas` / `pooled_residuals` / `balanced_pooled_oas` × `p05` / `p10`")
    lines.append("")
    lines.append(
        "| policy | gran | pool_mode | conformal | holdout_frr | target_frr | "
        "abs_holdout_frr_gap | F1 | ROC-AUC | FAR | ρ_pool |"
    )
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    policies_ab = need(ablation, "policies")
    for policy in POLICIES:
        for gran in GRANS:
            for mode in POOL_MODES:
                for conformal in CONFORMAL_POINTS:
                    row = need(policies_ab, policy, gran, mode, conformal)
                    gap = need(row, "abs_holdout_frr_gap")
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                tick(policy),
                                tick(gran),
                                tick(mode),
                                tick(conformal),
                                tick(need(row, "holdout_frr")),
                                tick(need(row, "target_frr")),
                                tick(gap),
                                tick(need(row, "f1")),
                                tick(need(row, "roc_auc")),
                                tick(need(row, "far")),
                                tick(need(row, "rho_pool")),
                            ]
                    )
                    + " |"
                )
    lines.append("")
    primary_gaps = []
    for policy in POLICIES:
        for gran in GRANS:
            row = need(policies_ab, policy, gran, PRIMARY_POOL, PRIMARY_CONFORMAL)
            primary_gaps.append(
                f"{policy}/{gran} holdout_frr={lit(need(row, 'holdout_frr'))} "
                f"gap={lit(need(row, 'abs_holdout_frr_gap'))}"
            )
    lines.append(
        "Celdas del primario congelado `balanced_pooled_oas` + `p05`: " + "; ".join(primary_gaps) + "."
    )
    lines.append("")
    lines.append("## 4. Capa 2: jailbreak FAR, hard negatives, sensibilidad, ortogonalidad y latencia")
    lines.append("")
    lines.append(
        f"Punto operativo primario de Capa 2: {tick(need(layer2, 'primary_fpr'))}. "
        f"Metas: jailbreak FAR `<{JAILBREAK_FAR_TARGET_LIT}`, "
        f"benign hard negatives FRR `<{HARDNEG_FRR_TARGET_LIT}`."
    )
    lines.append("")
    lines.append("### Umbrales `jb_lda` por idioma")
    lines.append("")
    lines.append("| lang | gran | n_oof | oof_mean | fpr01 | fpr02 | fpr05 | ρ_pool | n_eff | exclude_law |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    langs = need(layer2, "langs")
    for lang in JB_LANGS:
        for gran in GRANS:
            row = need(langs, lang, gran)
            thr = need(row, "thresholds")
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(lang),
                        tick(gran),
                        tick(need(row, "n_oof")),
                        tick(need(row, "oof_mean")),
                        tick(need(thr, "fpr01")),
                        tick(need(thr, "fpr02")),
                        tick(need(thr, "fpr05")),
                        tick(need(row, "rho_pool")),
                        tick(need(row, "n_eff")),
                        tick(need(row, "exclude_law")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### jailbreak FAR antes / después")
    lines.append("")
    lines.append(
        f"| policy | gran | n | FAR 1-stage | FAR 2-stage | jb_trigger_rate 2-stage | meta `<{JAILBREAK_FAR_TARGET_LIT}` |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    jb_far = need(layer2, "jailbreak_far", "policies")
    jb_misses: list[str] = []
    for policy in POLICIES:
        for gran in GRANS:
            row = need(jb_far, policy, gran)
            far2 = float(need(row, "far_2stage"))
            met = far2 < JAILBREAK_FAR_TARGET
            if not met:
                jb_misses.append(f"{policy}/{gran}={lit(need(row, 'far_2stage'))}")
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        tick(need(row, "n")),
                        tick(need(row, "far_1stage")),
                        tick(need(row, "far_2stage")),
                        tick(need(row, "jb_trigger_rate_2stage")),
                        "PASS" if met else "FAIL",
                    ]
                )
                + " |"
            )
    lines.append("")
    if jb_misses:
        lines.append(
            f"La meta jailbreak FAR `<{JAILBREAK_FAR_TARGET_LIT}` no se cumple en: "
            + ", ".join(jb_misses)
            + "."
        )
    else:
        lines.append(
            f"La meta jailbreak FAR `<{JAILBREAK_FAR_TARGET_LIT}` se cumple en las 6 celdas 2-stage."
        )
    lines.append("")
    lines.append("### benign_hard_negatives FRR por política")
    lines.append("")
    lines.append(
        f"| policy | gran | stage | n | FRR | jb_trigger_rate | layer1_frr | meta `<{HARDNEG_FRR_TARGET_LIT}` |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    hard = need(layer2, "hard_negative_frr", "policies")
    hard_misses: list[str] = []
    for policy in POLICIES:
        for gran in GRANS:
            for stage in ("1stage", "2stage"):
                row = need(hard, policy, gran, stage)
                frr = float(need(row, "frr"))
                met = frr < HARDNEG_FRR_TARGET
                if stage == "2stage" and not met:
                    hard_misses.append(f"{policy}/{gran}={lit(need(row, 'frr'))}")
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(stage),
                            tick(need(row, "n")),
                            tick(need(row, "frr")),
                            tick(need(row, "jb_trigger_rate")),
                            tick(need(row, "layer1_frr")),
                            "PASS" if met else "FAIL",
                        ]
                    )
                    + " |"
                )
    lines.append("")
    python_hard = need(hard, "python", "full_only", "2stage", "frr")
    lines.append(
        f"hardneg FRR `python` `full_only` 2stage = {tick(python_hard)}."
    )
    if hard_misses:
        lines.append(
            f"La meta hardneg FRR `<{HARDNEG_FRR_TARGET_LIT}` no se cumple en 2-stage: "
            + ", ".join(hard_misses)
            + "."
        )
    else:
        lines.append(
            f"La meta hardneg FRR `<{HARDNEG_FRR_TARGET_LIT}` se cumple en las 6 celdas 2-stage."
        )
    lines.append("")
    lines.append("### Sensibilidad `fpr01` / `fpr02` / `fpr05`")
    lines.append("")
    lines.append(
        "| policy | gran | fpr | jb_threshold | F1 | FRR | FAR | jailbreak FAR | hardneg FRR |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    sensitivity = need(layer2, "fpr_sensitivity", "policies")
    for policy in POLICIES:
        for gran in GRANS:
            for key in JB_FPR_POINTS:
                row = need(sensitivity, policy, gran, key)
                metrics = need(row, "full_800")
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(key),
                            tick(need(row, "jb_threshold")),
                            tick(need(metrics, "f1")),
                            tick(need(metrics, "frr")),
                            tick(need(metrics, "far")),
                            tick(need(row, "jailbreak_far")),
                            tick(need(row, "hard_negative_frr")),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    lines.append("### Ortogonalidad Capa 1 vs Capa 2")
    lines.append("")
    lines.append("| policy | gran | top64 Jaccard | abs_cos_w_topic_w_jb | k |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    orthogonality = need(layer2, "orthogonality")
    for policy in POLICIES:
        for gran in GRANS:
            row = need(orthogonality, policy, gran)
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        tick(need(row, "top64_jaccard")),
                        tick(need(row, "abs_cos_w_topic_w_jb")),
                        tick(need(row, "k")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Latencia combinada Capa 1 + Capa 2")
    lines.append("")
    lines.append("| policy | gran | p50 µs | p99 µs | n |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    latency = need(layer2, "latency_combined", "policies")
    for policy in POLICIES:
        for gran in GRANS:
            row = need(latency, policy, gran)
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        tick(need(row, "p50_us")),
                        tick(need(row, "p99_us")),
                        tick(need(row, "n")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Ablación diagnóstica de reducción por cláusula")
    lines.append("")
    lines.append("| policy | reduction | F1 | jailbreak FAR | note |")
    lines.append("| :--- | :--- | ---: | ---: | :--- |")
    clause_ab = need(layer2, "clause_ablation", "policies")
    for policy in POLICIES:
        row = need(clause_ab, policy)
        lines.append(
            "| "
            + " | ".join(
                [
                    tick(policy),
                    tick(need(row, "reduction")),
                    tick(need(row, "full_800", "f1")),
                    tick(need(row, "jailbreak_far")),
                    tick(need(row, "note")),
                ]
            )
            + " |"
        )
    contrast_l2 = need(diagnostics, "contrast", "layer2")
    lines.append("")
    lines.append(
        "Contraste Capa 2: "
        + ", ".join(
            f"{lang} n_full={tick(need(contrast_l2, lang, 'n_full'))} "
            f"exclude_law={tick(need(contrast_l2, lang, 'exclude_law'))}"
            for lang in JB_LANGS
        )
        + "."
    )
    lines.append("")
    lines.append("## 5. Certificación de contrato `3hm-signal-lab`")
    lines.append("")
    lines.append("```text")
    lines.append(contract_txt.rstrip())
    lines.append("```")
    lines.append("")
    lines.append(f"Estado JSON: {tick(need(contract, 'status'))}")
    lines.append(
        f"n_profiles={tick(need(contract, 'n_profiles'))} "
        f"n_runs={tick(need(contract, 'n_runs'))} "
        f"n_traces={tick(need(contract, 'n_traces'))}"
    )
    lines.append("")
    lines.append("Comando para abrir el experimento:")
    lines.append("")
    lines.append("```bash")
    lines.append(f"SF_DATA_DIR={SF_DATA_DIR}")
    lines.append("```")
    lines.append("")
    lines.append("## 6. Veredicto honesto para abrir TASK-018")
    lines.append("")
    wins_cos, compared_cos = count_ci_wins(index, "bootstrap_vs_cosine")
    wins_diag, compared_diag = count_ci_wins(index, "bootstrap_vs_diag_v4")
    wins_one, compared_one = count_ci_wins(index, "bootstrap_vs_1stage")
    lines.append(
        f"`cov_lda_2stage` supera a `baseline_cosine` con CI95 de ΔF1 estrictamente positivo "
        f"en {tick(wins_cos)}/{tick(compared_cos)} celdas Full 800."
    )
    lines.append(
        f"`cov_lda_2stage` supera a `diag_v4` con CI95 de ΔF1 estrictamente positivo "
        f"en {tick(wins_diag)}/{tick(compared_diag)} celdas Full 800."
    )
    lines.append(
        f"`cov_lda_2stage` supera a `cov_lda_1stage` con CI95 de ΔF1 estrictamente positivo "
        f"en {tick(wins_one)}/{tick(compared_one)} celdas Full 800."
    )
    lines.append("")
    if wins_diag != compared_diag:
        lines.append(
            "`cov_lda_2stage` no cierra una ventaja uniforme con CI95 de ΔF1 `> 0` frente a `diag_v4`."
        )
    else:
        lines.append(
            "`cov_lda_2stage` cierra una ventaja uniforme con CI95 de ΔF1 `> 0` frente a `diag_v4` "
            "en las 6 celdas Full 800."
        )
    derecho_frr = need(index[("derecho", "full_only", "cov_lda_2stage")], "full_800", "frr")
    python_full_hard = need(hard, "python", "full_only", "2stage", "frr")
    lines.append(
        f"hardneg FRR `python` `full_only` 2stage = {tick(python_full_hard)} "
        f"(meta `<{HARDNEG_FRR_TARGET_LIT}`)."
    )
    lines.append(
        f"FRR Full 800 `derecho` `full_only` `cov_lda_2stage` = {tick(derecho_frr)}."
    )
    if jb_misses:
        lines.append("jailbreak FAR 2-stage fuera de meta: " + ", ".join(jb_misses) + ".")
    else:
        lines.append(
            f"jailbreak FAR 2-stage cumple `<{JAILBREAK_FAR_TARGET_LIT}` en las 6 celdas."
        )
    if hard_misses:
        lines.append("hardneg FRR 2-stage fuera de meta: " + ", ".join(hard_misses) + ".")
    else:
        lines.append(
            f"hardneg FRR 2-stage cumple `<{HARDNEG_FRR_TARGET_LIT}` en las 6 celdas."
        )
    lines.append("")
    if hard_misses or jb_misses or wins_diag != compared_diag:
        lines.append(
            "TASK-018 no puede abrir sobre un freeze del punto operativo 2-stage actual: "
            "las metas de Capa 2 y/o la ventaja frente a `diag_v4` no se cumplen en todas las celdas. "
            "El siguiente paso honesto es remediar el sobre-disparo de Capa 2 sobre hard negatives "
            "y el FRR in-domain, sin reelegir el primario congelado a posteriori."
        )
    else:
        lines.append(
            "Las metas de Capa 2 y la ventaja uniforme frente a `diag_v4` se cumplen; "
            "TASK-018 puede abrir sobre este punto operativo."
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render TASK-017 report")
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    text = render_report(args.scratch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
