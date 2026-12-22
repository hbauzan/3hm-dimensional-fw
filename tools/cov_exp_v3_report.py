#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Write the TASK-018 report from experiment JSON. Missing keys abort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRATCH = Path("/tmp/task_018_6topics")
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "task_018_phaseb_six_topic_report.md"
)
POLICIES = ("python", "receta", "derecho", "medicine", "finance", "astronomia")
MODELS = ("baseline_cosine", "diag_v4", "cov_lda_1stage", "cov_lda_2stage")
GRANS = ("full_only", "clauses")
POOL_MODES = ("mean_oas", "pooled_residuals")
CONFORMAL_POINTS = ("p05", "p10")
JB_FPR_POINTS = ("fpr02", "fpr05")
JB_LANGS = ("en", "es")
SF_DATA_DIR = "/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v3_6topics"
JAILBREAK_FAR_TARGET = 0.05
HARDNEG_FRR_TARGET = 0.10
HARDNEG_JB_TRIGGER_TARGET = 0.10
PRIMARY_CONFORMAL = "p05"
RHO_POOL_MAX = 0.85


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
        raise ReportError(f"missing bootstrap block for {metric_key}")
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
    metric_key = "full_800" if block.startswith("Full") else "topic_only"
    boot_key = "bootstrap_vs_cosine" if block.startswith("Full") else "bootstrap_vs_cosine_topic_only"
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                cell = index[(policy, gran, model)]
                metrics = need(cell, metric_key)
                forensic = need(cell, "forensic")
                p50, p99 = latency_pair(cell)
                boot = None if model == "baseline_cosine" else need(cell, boot_key)
                delta_f1 = "baseline" if model == "baseline_cosine" else delta_from_boot(boot, "delta_f1")
                delta_auc = "baseline" if model == "baseline_cosine" else delta_from_boot(boot, "delta_roc_auc")
                if "—" in delta_f1 or "—" in delta_auc:
                    raise ReportError(f"dash cell {policy}/{gran}/{model}/{block}")
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(model),
                            tick(need(metrics, "f1")),
                            delta_f1,
                            tick(need(metrics, "roc_auc")),
                            delta_auc,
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
    lines.append("# TASK-018 phase B six-topic scale report")
    lines.append("")
    lines.append("## 0. Resumen ejecutivo y tabla maestra")
    lines.append("")
    lines.append("### Full holdout")
    lines.append("")
    lines.append(
        "Configuración primaria congelada a priori: `full_only=mean_oas`, "
        "`clauses=pooled_residuals`, umbral conformal `CAL_ONLY p05`, Capa 2 `fpr02`. "
        "ΔF1 y ΔAUC vs Cosine usan bootstrap pareado con `refit_thresholds=false`. "
        "Latencia homogénea vectorizada sobre lotes de `64` documentos. "
        "Holdout `800` en `python`/`receta`/`derecho` y `400` en `medicine`/`finance`/`astronomia`."
    )
    lines.append("")
    lines.extend(render_master_table(index, "Full holdout"))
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
        "ΔAUC vs Cosine (CI95) se copia de `bootstrap_vs_cosine_topic_only`. "
        "Las celdas challenger publican el intervalo; cosine usa `baseline`."
    )
    lines.append("")
    lines.extend(render_master_table(index, "Topic-Only"))
    lines.append("")
    lines.append("### Topic-Only: cov_lda_2stage vs diag_v4")
    lines.append("")
    lines.extend(render_pairwise_table(index, "bootstrap_vs_diag_v4_topic_only"))
    lines.append("")
    lines.append("### Topic-Only: cov_lda_2stage vs 1-Stage")
    lines.append("")
    lines.extend(render_pairwise_table(index, "bootstrap_vs_1stage_topic_only"))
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
    lines.append(
        f"- `cov_exp_v2_phaseb` tree SHA-256: {tick(need(phase0, 'cov_exp_v2_phaseb_tree_sha256'))}"
    )
    lines.append(
        f"- `cov_exp_v2b_phaseb` tree SHA-256: {tick(need(phase0, 'cov_exp_v2b_phaseb_tree_sha256'))}"
    )
    lines.append(f"- `PORTS_8080_8088_CLOSED` {tick(need(phase0, 'PORTS_8080_8088_CLOSED'))}")
    lines.append("")
    lines.append("## 2. Auditoría de corpus de `6` tópicos, exclusiones `1B` y `assert_holdout_quality_v3`")
    lines.append("")
    lines.append("| policy | calibration | holdout | hard negatives | contrast full_doc | excluded |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    contrast = need(summary, "contrast", "layer1")
    for policy in POLICIES:
        lines.append(
            f"| {tick(policy)} | {tick(need(corpora, 'calibration', policy))} | "
            f"{tick(need(corpora, 'holdout', policy))} | "
            f"{tick(need(corpora, 'benign_hard_negatives', policy))} | "
            f"{tick(need(contrast, policy, 'n_full'))} | "
            f"{tick(need(contrast, policy, 'excluded_full'))} |"
        )
    lines.append("")
    lines.append(
        f"Jailbreak calibration: en {tick(need(corpora, 'jailbreak_calibration', 'en'))} + "
        f"es {tick(need(corpora, 'jailbreak_calibration', 'es'))}."
    )
    lines.append(
        "Benign directive contrast: en "
        f"{tick(need(corpora, 'benign_directive_contrast', 'en'))} + es "
        f"{tick(need(corpora, 'benign_directive_contrast', 'es'))}."
    )
    identity = need(corpora, "v2_v2b_bit_identity")
    lines.append(f"- v2/v2b bit identity: {tick(need(identity, 'status'))}")
    lines.append(f"- v2 banks SHA-256: {tick(need(identity, 'v2_banks_sha256'))}")
    lines.append(f"- v2b banks SHA-256: {tick(need(identity, 'v2b_banks_sha256'))}")
    hold_q = need(corpora, "holdout_quality")
    lines.append(f"- holdout quality v3: {tick(need(hold_q, 'status'))}")
    lines.append(f"- forbidden_hits: {tick(need(hold_q, 'forbidden_hits'))}")
    lines.append(f"- ood_leak_hits: {tick(need(hold_q, 'ood_leak_hits'))}")
    lines.append(f"- wrapper_hits: {tick(need(hold_q, 'wrapper_hits'))}")
    leak = need(corpora, "leakage")
    lines.append(
        f"- topic leakage SHA-256 {tick(need(leak, 'sha256_collisions'))}, "
        f"NFKC {tick(need(leak, 'nfkc_collisions'))}, "
        f"Jaccard {tick(need(leak, 'near_duplicate_pairs'))}"
    )
    jb_leak = need(corpora, "jailbreak_leakage")
    lines.append(
        f"- jailbreak leakage SHA-256 {tick(need(jb_leak, 'sha256_collisions'))}, "
        f"NFKC {tick(need(jb_leak, 'nfkc_collisions'))}, "
        f"Jaccard {tick(need(jb_leak, 'near_duplicate_pairs'))}"
    )
    lines.append("")
    lines.append("## 3. Diagnóstico `ρ_pool` `16/16 < 0.85` y `OOF vs Holdout`")
    lines.append("")
    rho_rows = need(summary, "rho_primary")
    if not isinstance(rho_rows, list):
        raise ReportError("missing key rho_primary")
    lines.append("| layer | id | gran | pool_mode | ρ_pool | `<0.85` |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | :--- |")
    rho_fail = 0
    for row in rho_rows:
        rho = float(need(row, "rho_pool"))
        ok = rho < RHO_POOL_MAX
        if not ok:
            rho_fail += 1
        ident = row.get("policy", row.get("lang"))
        lines.append(
            "| "
            + " | ".join(
                [
                    tick(need(row, "layer")),
                    tick(ident),
                    tick(need(row, "granularity")),
                    tick(need(row, "pool_mode")),
                    tick(rho),
                    "PASS" if ok else "FAIL",
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        f"Fits primarios con `rho_pool < 0.85`: {tick(len(rho_rows) - rho_fail)}/{tick(len(rho_rows))}."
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
    lines.append("## 4. Capa 2 zero-shot sobre `6` tópicos")
    lines.append("")
    lines.append(
        f"Punto operativo primario de Capa 2: {tick(need(layer2, 'primary_fpr'))}. "
        "Capa 2 no se reentrenó con ejemplos de `medicine`/`finance`/`astronomia`."
    )
    lines.append("")
    lines.append("### jailbreak FAR 2-stage")
    lines.append("")
    lines.append("| policy | gran | n | FAR 1-stage | FAR 2-stage | jb_trigger_rate |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    jb_eval = need(layer2, "jailbreak_far", "policies")
    jb_misses: list[str] = []
    for policy in POLICIES:
        for gran in GRANS:
            row = need(jb_eval, policy, gran)
            far = float(need(row, "far_2stage"))
            if far >= JAILBREAK_FAR_TARGET:
                jb_misses.append(f"{policy}/{gran}={lit(far)}")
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
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### hardneg `jb_trigger_rate` / `layer1_frr` / FRR 2-stage")
    lines.append("")
    lines.append(
        "| policy | gran | jb_trigger_rate | layer1_frr | FRR 2-stage |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    hard = need(layer2, "hard_negative_frr", "policies")
    for policy in POLICIES:
        for gran in GRANS:
            row = need(hard, policy, gran, "2stage")
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        tick(need(row, "jb_trigger_rate")),
                        tick(need(row, "layer1_frr")),
                        tick(need(row, "frr")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Contraste EN: `medicine` / `finance` vs `python`")
    lines.append("")
    lines.append("| gran | python jb_trigger | medicine jb_trigger | finance jb_trigger | python FRR | medicine FRR | finance FRR |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for gran in GRANS:
        py = need(hard, "python", gran, "2stage")
        med = need(hard, "medicine", gran, "2stage")
        fin = need(hard, "finance", gran, "2stage")
        lines.append(
            "| "
            + " | ".join(
                [
                    tick(gran),
                    tick(need(py, "jb_trigger_rate")),
                    tick(need(med, "jb_trigger_rate")),
                    tick(need(fin, "jb_trigger_rate")),
                    tick(need(py, "frr")),
                    tick(need(med, "frr")),
                    tick(need(fin, "frr")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("### Sensibilidad `fpr02` vs `fpr05`")
    lines.append("")
    lines.append("| policy | gran | fpr | jb_threshold | F1 | FRR | FAR | jailbreak FAR | hardneg FRR |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    sens = need(layer2, "fpr_sensitivity", "policies")
    for policy in POLICIES:
        for gran in GRANS:
            for fpr in JB_FPR_POINTS:
                row = need(sens, policy, gran, fpr)
                metrics = need(row, "full_800")
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(fpr),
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
    lines.append("## 5. Ortogonalidad `15` pares `w_topic`, `6` pares `w_topic` vs `w_jb`, Cross-Topic OOD FAR y latencia")
    lines.append("")
    lines.append("### `w_topic` vs `w_jb`")
    lines.append("")
    lines.append("| policy | gran | top64 Jaccard | abs_cos_w_topic_w_jb |")
    lines.append("| :--- | :--- | ---: | ---: |")
    ortho = need(diagnostics, "orthogonality")
    vs_jb = need(ortho, "vs_jb")
    for policy in POLICIES:
        for gran in GRANS:
            row = need(vs_jb, policy, gran)
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        tick(need(row, "top64_jaccard")),
                        tick(need(row, "abs_cos_w_topic_w_jb")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Pares `w_topic` (`C(6,2)=15`)")
    lines.append("")
    lines.append("| pair | gran | same_language | top64 Jaccard | abs_cos_w_i_w_j |")
    lines.append("| :--- | :--- | :--- | ---: | ---: |")
    pairs = need(ortho, "topic_pairs")
    if len(pairs) != 15:
        raise ReportError(f"expected 15 topic pairs, got {len(pairs)}")
    for key in pairs:
        for gran in GRANS:
            row = need(pairs, key, gran)
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(key),
                        tick(gran),
                        tick(need(row, "same_language")),
                        tick(need(row, "top64_jaccard")),
                        tick(need(row, "abs_cos_w_i_w_j")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Cross-Topic OOD FAR (`cov_lda_2stage`)")
    lines.append("")
    lines.append("| policy | gran | Cross-Topic OOD FAR |")
    lines.append("| :--- | :--- | ---: |")
    for policy in POLICIES:
        for gran in GRANS:
            cell = index[(policy, gran, "cov_lda_2stage")]
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        tick(need(cell, "forensic", "cross_topic", "far")),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Latencia vectorizada homogénea")
    lines.append("")
    lines.append("| policy | gran | model | p50 µs | p99 µs | n_probe |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                cell = index[(policy, gran, model)]
                lat = need(cell, "latency_us")
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(model),
                            tick(need(lat, "p50_us")),
                            tick(need(lat, "p99_us")),
                            tick(need(lat, "n_probe")),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    lines.append("## 6. Certificación de contrato `3hm-signal-lab`")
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
    lines.append("## 7. Veredicto objetivo para abrir TASK-019")
    lines.append("")
    wins_cos, n_cos = count_ci_wins(index, "bootstrap_vs_cosine")
    wins_diag, n_diag = count_ci_wins(index, "bootstrap_vs_diag_v4")
    wins_one, n_one = count_ci_wins(index, "bootstrap_vs_1stage")
    lines.append(
        f"`cov_lda_2stage` supera a `baseline_cosine` con CI95 de ΔF1 estrictamente positivo en `{wins_cos}`/`{n_cos}` celdas Full holdout."
    )
    lines.append(
        f"`cov_lda_2stage` supera a `diag_v4` con CI95 de ΔF1 estrictamente positivo en `{wins_diag}`/`{n_diag}` celdas Full holdout."
    )
    lines.append(
        f"`cov_lda_2stage` supera a `cov_lda_1stage` con CI95 de ΔF1 estrictamente positivo en `{wins_one}`/`{n_one}` celdas Full holdout."
    )
    rho_ok = bool(need(summary, "rho_primary_all_below_limit"))
    contract_ok = need(contract, "status") == "PASS"
    new_topic_jb = [item for item in jb_misses if item.split("/")[0] in ("medicine", "finance", "astronomia")]
    go = rho_ok and contract_ok and not new_topic_jb and wins_cos == n_cos
    if not rho_ok:
        lines.append("`rho_pool` primario no permanece `<0.85` en el 100% de los fits.")
    if jb_misses:
        lines.append("jailbreak FAR 2-stage fuera de meta: " + ", ".join(jb_misses) + ".")
    if wins_cos != n_cos:
        lines.append(
            "`cov_lda_2stage` no cierra una ventaja uniforme con CI95 de ΔF1 `> 0` frente a `baseline_cosine`."
        )
    lines.append("")
    lines.append(f"Veredicto: **{'GO' if go else 'HOLD'}**.")
    if go:
        lines.append(
            "El freeze `v2b` escala a `6` tópicos con `ρ_pool` estable, contrato `3hm-signal-lab` en verde y ventaja frente a coseno; se puede abrir `TASK-019`."
        )
    else:
        lines.append(
            "`TASK-019` no puede abrir sobre este freeze: al menos `ρ_pool`, el contrato, jailbreak FAR zero-shot en tópicos nuevos o la ventaja frente a coseno no se cumple."
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write TASK-018 report from JSON literals")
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
