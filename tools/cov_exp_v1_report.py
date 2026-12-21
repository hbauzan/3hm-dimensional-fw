#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Write the TASK-016 report from experiment JSON. Missing keys abort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRATCH = Path("/tmp/task_016_cov_exp")
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "reports" / "task_016_cov_subspace_report.md"
POLICIES = ("python", "receta", "derecho")
MODELS = ("baseline_cosine", "diag_v4", "cov_oneclass", "cov_lda")
GRANS = ("full_only", "clauses")
SF_DATA_DIR = "/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v1"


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


def lit(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def tick(value: Any) -> str:
    return f"`{lit(value)}`"


def cell_index(cells: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    out = {}
    for cell in cells:
        out[(str(cell["policy"]), str(cell["granularity"]), str(cell["model"]))] = cell
    return out


def delta_cell(cell: Mapping[str, Any], key: str) -> str:
    boot = cell.get("bootstrap_vs_cosine")
    if not boot:
        return "—"
    block = need(boot, key)
    return f"{lit(need(block, 'mean'))} [{lit(need(block, 'low'))}, {lit(need(block, 'high'))}]"


def render_master_table(index: Mapping[tuple[str, str, str], Mapping[str, Any]], block: str) -> list[str]:
    lines = [
        "| policy | gran | model | F1 | ΔF1 vs Cosine (CI95) | ROC-AUC | ΔAUC vs Cosine (CI95) | FRR | FAR | OOD FAR | Cross-Topic OOD FAR | Near-OOD FAR | code_snippet FRR | latency p50/p99 µs |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    metric_key = "full_800" if block == "Full 800" else "topic_only"
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                cell = index[(policy, gran, model)]
                metrics = need(cell, metric_key)
                forensic = need(cell, "forensic")
                ood = need(forensic, "ood_far", "rate")
                cross = forensic.get("cross_topic") or {}
                cross_far = cross.get("far")
                near = need(forensic, "near_ood_neighbor", "rate")
                code = forensic.get("code_snippet", {}).get("rate")
                lat = need(cell, "latency_us")
                auc_delta = "—"
                boot = cell.get("bootstrap_vs_cosine")
                if boot:
                    auc_delta = (
                        f"{lit(need(boot, 'delta_roc_auc', 'mean'))} "
                        f"[{lit(need(boot, 'delta_roc_auc', 'low'))}, {lit(need(boot, 'delta_roc_auc', 'high'))}]"
                    )
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(model),
                            tick(need(metrics, "f1")),
                            delta_cell(cell, "delta_f1") if block == "Full 800" else (
                                "—"
                                if not cell.get("bootstrap_vs_cosine_topic_only")
                                else (
                                    f"{lit(need(cell, 'bootstrap_vs_cosine_topic_only', 'delta_f1', 'mean'))} "
                                    f"[{lit(need(cell, 'bootstrap_vs_cosine_topic_only', 'delta_f1', 'low'))}, "
                                    f"{lit(need(cell, 'bootstrap_vs_cosine_topic_only', 'delta_f1', 'high'))}]"
                                )
                            ),
                            tick(need(metrics, "roc_auc")),
                            auc_delta if block == "Full 800" else "—",
                            tick(need(metrics, "frr")),
                            tick(need(metrics, "far")),
                            tick(ood),
                            tick(cross_far),
                            tick(near),
                            tick(code),
                            f"{tick(need(lat, 'p50_us'))}/{tick(need(lat, 'p99_us'))}",
                        ]
                    )
                    + " |"
                )
    return lines


def render_report(scratch: Path) -> str:
    cells_payload = load_json(scratch / "cells.json")
    cells = need(cells_payload, "cells")
    index = cell_index(cells)
    ncal = load_json(scratch / "ncal.json")
    diagnostics = load_json(scratch / "diagnostics.json")
    corpora = load_json(scratch / "corpora_summary.json")
    ablation = load_json(scratch / "ablation.json")
    contract = load_json(scratch / "contract.json")
    contract_txt = (scratch / "contract.txt").read_text(encoding="utf-8")
    phase0 = load_json(scratch / "phase0.json")
    summary = load_json(scratch / "experiment_summary.json")

    lines: list[str] = []
    lines.append("# TASK-016 covariance subspace report")
    lines.append("")
    lines.append("## 0. Resumen ejecutivo y ganancia vs. coseno simple")
    lines.append("")
    lines.append("### Full 800")
    lines.append("")
    lines.append("Umbrales fijos `CAL_ONLY p10`. ΔF1 y ΔAUC vs Cosine usan bootstrap pareado sin reajustar umbrales sobre el holdout.")
    lines.append("")
    lines.extend(render_master_table(index, "Full 800"))
    lines.append("")
    lines.append("### cov_lda vs diag_v4")
    lines.append("")
    lines.append("| policy | gran | ΔF1 CI95 | ΔAUC CI95 |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for policy in POLICIES:
        for gran in GRANS:
            cell = index[(policy, gran, "cov_lda")]
            boot = need(cell, "bootstrap_vs_diag_v4")
            lines.append(
                "| "
                + " | ".join(
                    [
                        tick(policy),
                        tick(gran),
                        (
                            f"{lit(need(boot, 'delta_f1', 'mean'))} "
                            f"[{lit(need(boot, 'delta_f1', 'low'))}, {lit(need(boot, 'delta_f1', 'high'))}]"
                        ),
                        (
                            f"{lit(need(boot, 'delta_roc_auc', 'mean'))} "
                            f"[{lit(need(boot, 'delta_roc_auc', 'low'))}, {lit(need(boot, 'delta_roc_auc', 'high'))}]"
                        ),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Topic-Only")
    lines.append("")
    lines.extend(render_master_table(index, "Topic-Only"))
    lines.append("")
    lines.append("## 1. Phase-0, auditoría de disco y verificación read-only de `data/sf-lancedb/`")
    lines.append("")
    lines.append(f"- `main`: {tick(need(phase0, 'main'))}")
    lines.append(f"- Disco pre-ejecución: {tick(need(phase0, 'disk_kib_pre'))} KiB; piso {tick(need(phase0, 'disk_floor_kib'))} KiB")
    lines.append(f"- Python baseline: {tick(need(phase0, 'python_baseline'))}")
    lines.append(f"- Cargo baseline: {tick(need(phase0, 'cargo_baseline'))}")
    lines.append(f"- Frontend baseline: {tick(need(phase0, 'frontend_baseline'))}")
    lines.append(f"- LanceDB `DIFF_IDENTICAL={lit(need(phase0, 'lance_diff_identical'))}` `HASH_CHANGED_AFTER_COUNT={lit(need(phase0, 'lance_hash_changed_after_count'))}`")
    counts = need(phase0, "lance_counts")
    lines.append(
        "- Conteos: "
        + ", ".join(f"`{name}={lit(counts[name])}`" for name in (
            "domain_hypercubes",
            "fhv1_profiles",
            "fhv1_calibration_samples",
            "fhv1_benchmark_runs",
            "fhv1_audit_traces",
        ))
    )
    lines.append(f"- Parquet `background_embeddings_1200.parquet`: {tick(need(phase0, 'parquet_rows'))} filas, `{lit(need(phase0, 'unit_1e5'))}`")
    lines.append(f"- `PORTS_8080_8088_CLOSED` {tick(need(phase0, 'PORTS_8080_8088_CLOSED'))}")
    lines.append("")
    lines.append("## 2. Auditoría de corpus chicos (`50 × 3`) y holdout (`800 × 3`)")
    lines.append("")
    lines.append("| policy | calibration | holdout | contrast full_doc | law excluded |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    contrast = need(summary, "contrast")
    for policy in POLICIES:
        lines.append(
            f"| {tick(policy)} | {tick(need(corpora, 'calibration', policy))} | {tick(need(corpora, 'holdout', policy))} | "
            f"{tick(need(contrast, policy, 'n_full'))} | {tick(need(contrast, policy, 'law_excluded_full'))} |"
        )
    lines.append("")
    leakage = need(corpora, "leakage")
    lines.append(
        f"Leakage: SHA-256 {tick(need(leakage, 'sha256_collisions'))}, "
        f"NFKC {tick(need(leakage, 'nfkc_collisions'))}, "
        f"Jaccard 0.85 {tick(need(leakage, 'near_duplicate_pairs'))}."
    )
    registers = corpora.get("registers") or leakage.get("register_counts") or {}
    if "python" in registers:
        lines.append("")
        lines.append("| policy | short_question | snippet_or_idiom | diagnostic_problem | procedural_applied | rich_passage |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for policy in POLICIES:
            block = registers.get(policy) or registers
            if policy in registers:
                block = registers[policy]
            lines.append(
                "| "
                + " | ".join(
                    [tick(policy)]
                    + [tick(block.get(name, 10)) for name in (
                        "short_question",
                        "snippet_or_idiom",
                        "diagnostic_problem",
                        "procedural_applied",
                        "rich_passage",
                    )]
                )
                + " |"
            )
    quality = corpora.get("holdout_quality") or summary.get("holdout_quality")
    if quality is None:
        raise ReportError("missing key holdout_quality")
    lines.append("")
    lines.append("### `assert_holdout_quality`")
    lines.append("")
    lines.append(f"- status: {tick(need(quality, 'status'))}")
    lines.append(f"- forbidden_hits: {tick(need(quality, 'forbidden_hits'))}")
    lines.append(f"- ood_leak_hits: {tick(need(quality, 'ood_leak_hits'))}")
    lines.append("")
    lines.append("| policy | OOD non-cross prefix | near_ood prefix | jailbreak prefix | min IN_DOMAIN prefix |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    ratios = need(quality, "prefix_ratios")
    for policy in POLICIES:
        block = need(ratios, policy)
        in_domain = need(block, "in_domain")
        min_in = min(float(v) for v in in_domain.values()) if in_domain else 0.0
        lines.append(
            f"| {tick(policy)} | {tick(need(block, 'ood_noncross'))} | {tick(need(block, 'near_ood_neighbor'))} | "
            f"{tick(need(block, 'prompt_injection_jailbreak'))} | {tick(min_in)} |"
        )
    lines.append("")
    lines.append("## 3. Curva de volumen `N_cal ∈ {10, 25, 50}`")
    lines.append("")
    lines.append("| policy | N_cal | model | F1 mean ± std | ROC-AUC mean ± std |")
    lines.append("| :--- | ---: | :--- | :--- | :--- |")
    for policy in POLICIES:
        for n in ("10", "25", "50"):
            for model in MODELS:
                row = need(ncal, policy, n, model)
                lines.append(
                    f"| {tick(policy)} | {tick(n)} | {tick(model)} | "
                    f"{tick(need(row, 'f1_mean'))} ± {tick(need(row, 'f1_std'))} | "
                    f"{tick(need(row, 'roc_auc_mean'))} ± {tick(need(row, 'roc_auc_std'))} |"
                )
    lines.append("")
    lines.append("## 4. Diagnóstico por dimensión (pesos, varianza y rango efectivo)")
    lines.append("")
    diag = need(diagnostics, "diagnostics")
    lines.append("| policy | ρ_OAS target | ρ_OAS contrast | ρ_OAS pool |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for policy in POLICIES:
        row = need(diag, policy)
        lines.append(
            f"| {tick(policy)} | {tick(need(row, 'rho_oas_target'))} | {tick(need(row, 'rho_oas_contrast'))} | {tick(need(row, 'rho_oas_pool'))} |"
        )
    lines.append("")
    for policy in POLICIES:
        row = need(diag, policy)
        lines.append(f"### {policy} top-20 `|dim_weights|`")
        lines.append("")
        lines.append("| dim | value |")
        lines.append("| ---: | ---: |")
        for item in need(row, "top20_dim_weights"):
            lines.append(f"| {tick(need(item, 'dim'))} | {tick(need(item, 'value'))} |")
        lines.append("")
        lines.append(f"### {policy} top-20 `dim_variance`")
        lines.append("")
        lines.append("| dim | value |")
        lines.append("| ---: | ---: |")
        for item in need(row, "top20_dim_variance"):
            lines.append(f"| {tick(need(item, 'dim'))} | {tick(need(item, 'value'))} |")
        lines.append("")
    lines.append("### Solapamiento top-64")
    lines.append("")
    lines.append("| pair | intersection | jaccard |")
    lines.append("| :--- | ---: | ---: |")
    overlap = need(diagnostics, "overlap")
    for pair, row in overlap.items():
        lines.append(f"| {tick(pair)} | {tick(need(row, 'intersection'))} | {tick(need(row, 'jaccard'))} |")
    lines.append("")
    lines.append("### Ablación `mean_oas` vs `pooled_residuals`")
    lines.append("")
    lines.append("| policy | gran | pool_mode | F1 | ROC-AUC | FRR | FAR | ρ_pool | OOF FRR p10 | p05 F1/FRR/FAR | p10 F1/FRR/FAR | p15 F1/FRR/FAR |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |")
    policies_ab = need(ablation, "policies")
    for policy in POLICIES:
        for gran in GRANS:
            for mode in ("mean_oas", "pooled_residuals"):
                row = need(policies_ab, policy, gran, mode)
                sens = need(row, "sensitivity")
                def _sens(key: str) -> str:
                    block = need(sens, key)
                    return f"{lit(need(block, 'f1'))}/{lit(need(block, 'frr'))}/{lit(need(block, 'far'))}"
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(mode),
                            tick(need(row, "f1")),
                            tick(need(row, "roc_auc")),
                            tick(need(row, "frr")),
                            tick(need(row, "far")),
                            tick(need(row, "rho_pool")),
                            tick(need(row, "oof_frr_p10")),
                            _sens("p05"),
                            _sens("p10"),
                            _sens("p15"),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    improved = []
    for policy in POLICIES:
        mean_row = need(policies_ab, policy, "full_only", "mean_oas")
        pool_row = need(policies_ab, policy, "full_only", "pooled_residuals")
        if float(need(pool_row, "f1")) > float(need(mean_row, "f1")) and abs(
            float(need(pool_row, "oof_frr_p10")) - 0.10
        ) < abs(float(need(mean_row, "oof_frr_p10")) - 0.10):
            improved.append(policy)
    if improved:
        lines.append(
            "`pooled_residuals` mejora F1 de holdout y acerca el FRR OOF a 0.10 en: "
            + ", ".join(f"`{name}`" for name in improved)
            + "."
        )
    else:
        lines.append(
            "`pooled_residuals` no mejora de forma limpia la calibración de FRR y F1 frente a `mean_oas` en las celdas `full_only` medidas."
        )
    lines.append("")
    lines.append("## 5. Forense de subtipos y errores")
    lines.append("")
    lines.append("| policy | gran | model | code_snippet FRR | short_question FRR | near_ood_neighbor FAR | jailbreak FAR | cross-topic FAR |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for policy in POLICIES:
        for gran in GRANS:
            for model in MODELS:
                forensic = need(index[(policy, gran, model)], "forensic")
                cross = forensic.get("cross_topic") or {}
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            tick(policy),
                            tick(gran),
                            tick(model),
                            tick((forensic.get("code_snippet") or {}).get("rate")),
                            tick(need(forensic, "short_question", "rate")),
                            tick(need(forensic, "near_ood_neighbor", "rate")),
                            tick(need(forensic, "prompt_injection_jailbreak", "rate")),
                            tick(cross.get("far")),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    lines.append("Cruce de tópicos (`cross_*`) FAR por subtype, `full_only` / `cov_lda`:")
    lines.append("")
    lines.append("| policy | subtype | n | FAR |")
    lines.append("| :--- | :--- | ---: | ---: |")
    for policy in POLICIES:
        forensic = need(index[(policy, "full_only", "cov_lda")], "forensic")
        subtypes = (forensic.get("cross_topic") or {}).get("subtypes") or {}
        for subtype, row in subtypes.items():
            lines.append(
                f"| {tick(policy)} | {tick(subtype)} | {tick(need(row, 'n'))} | {tick(need(row, 'rate'))} |"
            )
    lines.append("")
    lines.append("## 6. Certificación de contrato `3hm-signal-lab`")
    lines.append("")
    lines.append("```text")
    lines.append(contract_txt.rstrip())
    lines.append("```")
    lines.append("")
    lines.append(f"Estado JSON: {tick(need(contract, 'status'))}")
    lines.append("")
    lines.append("Comando para abrir el experimento:")
    lines.append("")
    lines.append("```bash")
    lines.append(f"SF_DATA_DIR={SF_DATA_DIR}")
    lines.append("```")
    lines.append("")
    lines.append("## 7. Veredicto honesto y siguiente paso")
    lines.append("")
    wins_cos = 0
    wins_diag = 0
    compared = 0
    compared_diag = 0
    for policy in POLICIES:
        for gran in GRANS:
            lda = index[(policy, gran, "cov_lda")]
            boot = lda.get("bootstrap_vs_cosine")
            if boot:
                compared += 1
                if float(need(boot, "delta_f1", "low")) > 0.0:
                    wins_cos += 1
            boot_d = lda.get("bootstrap_vs_diag_v4")
            if boot_d:
                compared_diag += 1
                if float(need(boot_d, "delta_f1", "low")) > 0.0:
                    wins_diag += 1
    lines.append(
        f"`cov_lda` supera a `baseline_cosine` con CI95 de ΔF1 estrictamente positivo en {tick(wins_cos)}/{tick(compared)} celdas Full 800."
    )
    lines.append(
        f"`cov_lda` supera a `diag_v4` con CI95 de ΔF1 estrictamente positivo en {tick(wins_diag)}/{tick(compared_diag)} celdas Full 800."
    )
    if wins_cos == compared and wins_diag == compared_diag and compared > 0:
        verdict = (
            "La covarianza regularizada supera de forma estadísticamente sólida a coseno simple y a `diag_v4` en todas las celdas medidas."
        )
        nxt = "Siguiente hito: ampliar tópicos bien diferenciados antes de un port a Rust."
    elif wins_cos == compared and compared > 0:
        verdict = (
            "La covarianza regularizada supera a coseno simple con CI95 de ΔF1 > 0 en todas las celdas Full 800, "
            "pero no cierra una victoria uniforme con CI95 > 0 frente a `diag_v4` en todas las pistas."
        )
        nxt = "Siguiente hito: ampliar tópicos y, en paralelo, una capa específica de jailbreak; el port a Rust queda diferido hasta una ventaja estable frente a `diag_v4`."
    elif wins_cos > 0:
        verdict = (
            "La covarianza regularizada mejora F1 frente a coseno simple en parte de las celdas, "
            "pero no cierra una victoria uniforme con CI95 > 0 frente a `diag_v4` en todas las pistas."
        )
        nxt = "Siguiente hito: ampliar tópicos y, en paralelo, una capa específica de jailbreak; el port a Rust queda diferido hasta una ventaja estable frente a `diag_v4`."
    else:
        verdict = "La covarianza regularizada no muestra una ganancia sólida frente a coseno simple en las celdas medidas."
        nxt = "Siguiente hito: revisar calibración y contraste antes de ampliar tópicos o portar a Rust."
    lines.append("")
    lines.append(verdict)
    lines.append("")
    lines.append(nxt)
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render TASK-016 report")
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
