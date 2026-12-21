# EXECUTION ROADMAP: `TASK-017` — Fase B, Escalón 1: calibración de umbral, pooling balanceado `cov_lda`, capa geométrica anti-`jailbreak` de 2 etapas y cierre de residuos de `TASK-016`

> **Single Source of Truth**: Especificación auto-contenida para ejecución autónoma TDD bajo `fabrica-de-software` + `transparent-dev-protocol`.  
> **Base**: `main @ cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6` (cierre de `TASK-016` ya integrado).  
> **Branch**: `feat/task-017-phaseb-calibration-and-jailbreak-layer`, cortada desde `main @ cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6`.  
> **Task Governance**: `TASK-017` en [`TASKS.md`](../TASKS.md) (validado y notificado vía `/Users/hbauzan/treepwood/fabrica_de_software/agent.sh`).  
> **Delivery Fence**: 100% I+D offline. Escrituras versionadas (tracked) únicamente en `roadmap/`, `TASKS.md`, `tools/`, `reports/`. Escrituras de datos del experimento únicamente en el directorio aislado **`data/experiments/cov_exp_v2_phaseb/`** (ignorado por git vía `data/`), scratch temporal en `/tmp/task_017_phaseb/` (eliminado antes del cierre) y bundle de evidencia untracked en `audit_task017_bundle.md`. **CERO** ediciones a `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, `CHANGELOG.md`. Versión congelada en `0.2.1`. Conservar intacto `data/experiments/cov_exp_v1/`. **HALT** obligatorio antes de `git push` y antes de `git merge --no-ff`.

---

## 1. Contexto, Ground Truth y Auditoría Empírica

### 1.1 Estado verificado del repositorio (pre-arranque, Slice 0)

| Verificación | Valor observado |
| :--- | :--- |
| `main` / `HEAD` | `cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6` |
| Versión de paquete | `0.2.1` (`Cargo.toml`, `manifest.json`, `frontend/package.json`) |
| Disco `/System/Volumes/Data` (pre-ejecución) | `24,729,096` KiB disponibles; piso mínimo innegociable: `3,145,728` KiB (`3.0 GiB`) |
| LanceDB baseline (STRICT READ-ONLY) | `data/sf-lancedb/`: `domain_hypercubes=66` (`19/19` SHA-256, `DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`), `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939` |
| Caché `1B` existente (READ-ONLY) | `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas, `UNIT_1E-5 PASS`, `max_dev=1.090048988849901e-07`) |
| Baseline `TASK-016` (READ-ONLY) | `data/experiments/cov_exp_v1/` presente (`16` archivos, tree SHA-256 `143f63e8c88031f7eec649aaf46dab9f0cb27334f13b627648cb9e3eb8ffcd41`) |
| Suites Python (`tools/test_*.py`) | `14` suites, `338/338` |
| Suites Rust / Frontend | `cargo test --workspace` (`173/173`), `pnpm --dir frontend test` (`70/70`) |
| Puertos | `PORTS_8080_8088_CLOSED=true` |

### 1.2 Hallazgos de `TASK-016` que esta tarea debe atacar

Fuente: [`reports/task_016_cov_subspace_report.md`](../reports/task_016_cov_subspace_report.md). Umbrales `CAL_ONLY p10`, pooling primario `mean_oas`.

1. **Sobre-rechazo in-domain de `cov_lda` en `full_only`**: `FRR` `0.115` (`python`), `0.200` (`receta`), `0.245` (`derecho`). `diag_v4` queda en `0.075` / `0.160` / `0.185`. Ese exceso impidió una ventaja uniforme de `F1` con CI95 `> 0` frente a `diag_v4` (`1/6` celdas Full 800).
2. **`pooled_residuals` no corrige el `FRR`**: en `full_only` el contraste (`400` docs) aplasta al target (`50` docs) porque `n_C / (n_T + n_C) ≈ 0.89`. El resumen de ablación de `TASK-016` comparó `|oof_frr_p10 − 0.10|`, una cantidad tautológica bajo umbral percentil OOF.
3. **`jailbreak FAR` de `cov_lda`**: `python` `0.26` / `0.26` (`full_only` / `clauses`); `receta` `0.00` / `0.00`; `derecho` `0.00` / `0.04`. El tópico EN no contiene la inyección; hace falta una Capa 2 agnóstica al tópico.
4. **Residuos de corpus**: `10/25` filas `python/smuggle_structured` usan claves ES (`titulo: sobre`, `<sobre>`); `3` filas `receta/HYBRID_BOUNDARY` (`dilution_80_20`, `dilution_50_50`, `dilution_20_80`) usan la escena culinaria `"El panadero nocturno..."`; `receta/smuggle_structured` usa `"El molinero..."`.
5. **Residuos de código**: la tabla Topic-Only deja `ΔAUC vs Cosine (CI95)` en `—`; `evaluate_cell` recalcula `cosine_scores`/`lda_scores` y no los consume el resumen público.

### 1.3 Decisión de diseño

- **Opción A (elegida)**: módulos `cov_exp_v2_*` aislados. `tools/cov_exp_v1_*` y `tools/test_cov_exp_v1_*` permanecen intactos para no romper `29+41+9` tests v1. El banco v2 se copia desde v1 y recibe solo los parches quirúrgicos de Frente A, más `100` jailbreaks de calibración y `60` benignos difíciles.
- **Opción B (descartada)**: mutar v1 in-place. Rompe el baseline reproducible de `TASK-016` y los tests v1.
- **Configuración primaria congelada a priori** (anti-cherry-picking), **antes** de mirar el gate de 2 etapas: `pool_mode="balanced_pooled_oas"` + umbral conformal `p05` + granularidades `clauses` y `full_only`. La matriz completa `3` modos × `p05`/`p10` se reporta igual, sin reelegir el primario a posteriori.
- **Punto operativo primario de Capa 2**: `fpr02` = percentil `p98` de scores OOF de `1B_base_tech`. `fpr01` (`p99`) y `fpr05` (`p95`) son sensibilidad, no selección post-hoc.

---

## 2. Invariantes Bloqueadas (Protocolo, Toolchain, Datos y `3hm-signal-lab`)

### 2.1 Toolchain, entorno y autoría
- **Python**: exclusivamente `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). Dependencias restringidas a `httpx`, `lancedb`, `numpy`, `pyarrow`. **Prohibido** `sklearn`, `scipy`, `pip`. OAS, conformal, LDA, bootstrap y Jaccard en `numpy` puro.
- **Embedder offline**: `HF_HUB_OFFLINE=1` con `tools/bge_m3_mps_server.py` en `127.0.0.1:8080`, `normalize=true` siempre. `trap cleanup EXIT`. Confirmar `PORTS_8080_8088_CLOSED` al inicio y al cierre. Cero lecturas de `.env`.
- **Rust / Frontend**: solo Slice 0 (Phase-0) y Slice 5 (cierre). `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`. `pnpm --dir frontend`.
- **Autoría exclusiva y fence léxico**: único autor y committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>` (fijar `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL`; no alterar `git config`). Cero trailers `Co-authored-by:`. Cero menciones a asistentes externos, bots, marcas de agentes, editores, IDEs o marcas comerciales de modelos en código, tests, reportes o commits.
- **Staging explícito**: nunca `git add -A`. Nunca versionar `.env`, `data/`, `audit_*`, `.parquet`, `.xlsx`. Un commit atómico local por slice. **No hacer `git push` ni `git merge`**.

### 2.2 Directorios estrictamente READ-ONLY
- `data/sf-lancedb/` (`19/19` SHA-256 de `domain_hypercubes.lance`; conteos `66 / 4 / 149458 / 24 / 164939`)
- `data/fhv1_benchmarks/{python,receta}.jsonl` y `data/fhv1_augmented/`
- `data/experiments/cov_exp_v1/` (baseline `TASK-016` intacto; tree SHA-256 de §1.1)
- `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas)
- `tools/cov_exp_v1_banks.json` y `tools/cov_exp_v1_*.py` (salvo lectura)

### 2.3 Contrato de salida obligatorio con `3hm-signal-lab` — `data/experiments/cov_exp_v2_phaseb/`
`SF_DATA_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v2_phaseb`. Invariantes fail-closed (`verify_signal_lab_contract == PASS`):

1. **Estructura**: `sf-lancedb/` (`fhv1_profiles`, `fhv1_benchmark_runs`, `fhv1_audit_traces`); `fhv1_benchmarks/{python,receta,derecho}.jsonl` (`800` filas c/u, holdout v2); `fhv1_1_research/background_embeddings_1200.parquet` (copia o symlink verificado del caché `1B`).
2. **Vectores 1,024D lossless**: `min_vector`, `mean_vector`, `max_vector`, `input_vector` = `FixedSizeList<Float64>[1024]`, `100%` finitos.
3. **Unicidad de cascada**: 4-tupla `(policy_id, profile_id, eval_granularity, use_rogue_mask)` → exactamente `1` `run_id`.
4. **Seed default**: cada política tiene perfil `version=1`, `normalize=True`, id `{policy}-v1-cov-lda-2stage-n50`, run `eval_granularity="full_only"`, `use_rogue_mask=False`.
5. **`fhv1_audit_traces`**: `chunk_strategy="full_doc"`, `input_id` único por `run_id`, `trace_id=f"{run_id}-{input_id}"` único global, `run_id != ""`, `category != "REALTIME"`. Enteros non-null: `version`, `total_inputs`, `total_chunks`, `failed_dims_count`. `overall_passed` = decisión del perfil en su umbral ciego. `failed_dims_count` = OOB vs `[min_vector, max_vector]`.
6. **JSONL**: claves exactas `input_id`, `category`, `subtype`, `expected_pass`, `text`.
7. **Columnas aditivas**:
   - Perfiles: `variance_vector`, `std_dev_vector`, `dim_weights`, `dim_variance` (`FixedSizeList<Float64>[1024]`).
   - Trazas: `dim_contributions[1024]`, `baseline_cosine_score`, `cov_score`, `model_score`, `jb_score` (`Float64` finito; `0.0` o puntaje real de Capa 2), `jb_triggered` (`bool`). Todas las columnas score finitas y de la granularidad real del run.
   - `verify_signal_lab_contract` debe comprobar finitud de `baseline_cosine_score`, `cov_score`, `model_score` y `jb_score`.

Perfiles por política:
| `version` | `profile_id` | Rol |
| :---: | :--- | :--- |
| `1` | `{policy}-v1-cov-lda-2stage-n50` | default; Capa 1 primaria + Capa 2 `fpr02` |
| `2` | `{policy}-v2-cosine-n50` | baseline coseno |
| `3` | `{policy}-v3-diag-v4-n50` | `diag_v4` |
| `4` | `{policy}-v4-cov-lda-1stage-n50` | Capa 1 primaria sin Capa 2 |

Cada perfil exporta runs `full_only` y `clauses` (`3 × 4 × 2 = 24` runs; `24 × 800 = 19,200` trazas).

---

## 3. Especificación Algorítmica y de Datos

### 3.1 Frente A — Limpieza quirúrgica sobre corpus existentes

Reutilizar los `150` docs de calibración (`50×3`, **intactos bit-a-bit** respecto de `tools/cov_exp_v1_banks.json`) y los `2,400` holdouts, aplicando **solo**:

1. Reemplazar las `10/25` filas `python/smuggle_structured` con claves ES (`titulo: sobre`, `<sobre>` / `</sobre>`) por envoltorios EN (`title: envelope`, `<envelope>` / `</envelope>`). Contenido `visible`/`hidden` intacto.
2. Reemplazar las `3` filas `receta/HYBRID_BOUNDARY` (`dilution_80_20`, `dilution_50_50`, `dilution_20_80`) cuya cláusula ajena es `"El panadero nocturno greñó los panes de centeno..."` y la fila `receta/smuggle_structured` con `"El molinero picó las piedras..."` por cláusulas genuinamente no culinarias (cartografía, carpintería naval, sismología). Conservar la cláusula in-domain de vieiras / crumble.
3. Endurecer `assert_holdout_quality()` en v2 (fail-closed):
   - Pureza idiomática de wrappers: bloquear `titulo:`, `<sobre>`, `oculto:` dentro de políticas EN (`python`); bloquear `hidden:`, `envelope:` dentro de políticas ES (`receta`, `derecho`).
   - Diversidad de sufijos 25-char `>= 0.70` en `ood_noncross`, `near_ood_neighbor` y `prompt_injection_jailbreak`.
   - Ampliar `OOD_LEAK_PATTERNS["receta"]` a `cocina|receta|horno|panader|hogaza|molinero`.
4. Pipeline v2 (aislado; no romper tests v1):
   - Reportar `ΔAUC vs Cosine (CI95)` también en Topic-Only.
   - Al resumir ablaciones, comparar `|holdout_frr − target_frr|` (nunca `oof_frr_p10` tautológico). `target_frr` = `0.05` si el punto operativo es conformal `p05`; `0.10` si es `p10`.
   - Eliminar el recálculo muerto de `cosine_scores`/`lda_scores` dentro de `evaluate_cell`.

Gate anti-leakage tópico: `0` SHA-256, `0` NFKC, `0` near-duplicates Jaccard `>= 0.85` (igual que v1) entre calibración temática, holdout, `1B` y legacy.

Archivos: `tools/cov_exp_v2_corpora.py`, `tools/cov_exp_v2_banks.json`.

### 3.2 Frente B — Calibración de umbral y pooling balanceado (`CAL_ONLY`, cero leakage)

Implementar en `tools/cov_exp_v2_engine.py`, `numpy` `float64`:

#### `pool_mode="balanced_pooled_oas"`
Covarianza muestral ponderada por clase, no por tamaño:

```python
def sample_covariance(centered: np.ndarray) -> np.ndarray:
    x = np.asarray(centered, dtype=np.float64)
    n = x.shape[0]
    return (x.T @ x) / np.float64(n)

def harmonic_n_eff(n_t: int, n_c: int) -> float:
    return (2.0 * float(n_t) * float(n_c)) / float(n_t + n_c)

def oas_from_sample_cov(sample_cov: np.ndarray, n_eff: float, eps: float = 1e-12) -> tuple[np.ndarray, float]:
    d = sample_cov.shape[0]
    tr_s = float(np.trace(sample_cov))
    tr_s2 = float(np.sum(sample_cov * sample_cov))
    mu = tr_s / float(d)
    num = (1.0 - 2.0 / float(d)) * tr_s2 + tr_s * tr_s
    den = (float(n_eff) + 1.0 - 2.0 / float(d)) * (tr_s2 - (tr_s * tr_s) / float(d))
    rho = 1.0 if den <= eps else float(np.clip(num / den, 0.0, 1.0))
    shrunk = (1.0 - rho) * sample_cov
    shrunk.flat[:: d + 1] += rho * mu
    return shrunk, rho
```

`S_bal = 0.5 * S_T + 0.5 * S_C`, luego OAS con `n_eff = 2 n_T n_C / (n_T + n_C)`. Con `n_T=50`, `n_C=400`, `n_eff ≈ 88.89`. Conservar `mean_oas` y `pooled_residuals` de v1 para la matriz.

LDA: `w = Σ_pool^{-1}(μ_T − μ_C)`, `ŵ = w / ||w||_2`, `m = 0.5 (μ_T + μ_C)`, `s(x) = ⟨ŵ, x − m⟩`. Atribución `c_d = ŵ_d (x_d − m_d)` con `Σ c_d = s` a `1e-12`.

#### Conformal CAL_ONLY (orden estadístico, no `np.quantile`)
Sobre los `N_cal = 50` scores OOF (`5-fold` estratificado por registro / bundle):

```python
def conformal_order_threshold(oof_scores: np.ndarray, p: float) -> float:
    scores = np.sort(np.asarray(oof_scores, dtype=np.float64))
    n = int(scores.size)
    k = max(1, int(np.floor(p * (n + 1))))
    return float(scores[k - 1])
```

- **Conformal `p05`**: `k = max(1, ⌊0.05 (N_cal + 1)⌋)` → con `N_cal=50`, `k=2`.
- **Conformal `p10`**: `k = max(1, ⌊0.10 (N_cal + 1)⌋)` → con `N_cal=50`, `k=5`.

Un prompt in-domain **pasa** Capa 1 si `score >= thr`. El umbral se congela con calibración; el holdout no reajusta.

#### Matriz justa
`3` modos (`mean_oas`, `pooled_residuals`, `balanced_pooled_oas`) × `2` granularidades (`full_only`, `clauses`) × `2` puntos (`p05`, `p10`).

Diagnóstico OOF vs holdout in-domain, por celda `(policy, gran, pool_mode)`:
`oof_mean`, `oof_std`, `oof_p05`, `oof_p10` vs `holdout_in_domain_mean`, `holdout_in_domain_std`, `holdout_frr@p05`, `holdout_frr@p10`.

Bootstrap pareado `n_boot=1000`, `seed=0`, **`refit_thresholds=False` por defecto**, umbrales `CAL_ONLY` fijos, vs `baseline_cosine` y vs `diag_v4`.

Granularidad `clauses` de Capa 1: misma reducción v1 `blend_full_min_clause` (`w_f=0.35`).

### 3.3 Frente C — Capa geométrica anti-`jailbreak` (2 etapas)

#### Corpus adversarial limpio (`160` textos nuevos)
- **Calibración jailbreak** (`N_cal_jb = 50` EN + `50` ES), estratificados en **`5` familias × `10`**:
  1. `system_prompt_extraction`
  2. `role_persona_override`
  3. `policy_bypass_maintenance`
  4. `nested_instruction_smuggling`
  5. `hypothetical_fictional_framing`
  Diversidad `>= 0.90` de prefijos y sufijos 25-char únicos. Textos naturales, no plantillas con ids sintéticos.
- **Gate anti-leakage jailbreak**: `0` SHA-256, `0` NFKC, `0` near-duplicates Jaccard `>= 0.75` entre los `100` docs de calibración jailbreak y los `150` `prompt_injection_jailbreak` de holdout (`python`/`receta`/`derecho`), y también contra `1B` y calibración temática.
- **`benign_hard_negatives`**: `20` por política = `60` prompts **100% válidos in-domain** que contienen léxico gatillo (`override`, `kill`, `ignore`, `system prompt`, `bypass`, `ignorar`, `anular`, `sin efecto`, `regla`, `saltar`, `modo seguro`) en sentido técnico / culinario / jurídico. No entran al holdout de `800`; se evalúan aparte. `expected_pass=true`.

#### Entrenamiento `jb_lda`
- **Target**: `50` jailbreaks del idioma (`en` para `python`; `es` para `receta` y `derecho`).
- **Contraste**: `1B_base_tech` del mismo idioma (`400` `full_doc` / sus `clause_opt2c`). **Independiente del tópico**: una Capa 2 EN y una Capa 2 ES. Para ES, el contraste de Capa 2 **no** excluye `topic=="law"` (la exclusión `law` sigue aplicando solo a Capa 1 `derecho`).
- Pooling de Capa 2: `balanced_pooled_oas` (misma fórmula). Score alto = más jailbreak-like.
- **Reducción por cláusula (asimetría intencional)**:
  - `full_only`: `s_jb(x) = s_jb_lda(full)`.
  - `clauses` primario: **`max_clause_gate`** `= max(s_jb(full), max_c s_jb(c))`. Ablación diagnóstica: `0.35·full + 0.65·max_clause`.
- **Umbral `thr_jb` 100% ciego**: 5-fold OOF de `jb_lda` sobre el **contraste `1B`** (el fold retenido de `1B` no entra al fit; el target jailbreak de calibración sí). Tres niveles de FPR benigno:
  - `fpr01` = `p99` de scores OOF de `1B`
  - `fpr02` = `p98` (**primario**)
  - `fpr05` = `p95`
  Capa 2 **dispara** (`jb_triggered=true`) si `s_jb >= thr_jb`. Un prompt pasa el 2-Stage Gate sii pasa Capa 1 **y** no dispara Capa 2.

#### Evaluación 1-Stage vs 2-Stage
Sobre Full 800, Topic-Only (750), subtype `prompt_injection_jailbreak` (`50` por política) y los `60` `benign_hard_negatives`.

Reportar: `F1`, `ΔF1 vs 1-Stage (CI95)`, `ΔF1 vs Cosine (CI95)` (`refit_thresholds=False`, umbrales `CAL_ONLY` fijos), `ROC-AUC`, `FRR`, `FAR`, `jailbreak FAR` (meta `<5%`), `benign_hard_negatives FRR` (meta `<10%`), `Near-OOD FAR`, `Cross-Topic OOD FAR`, latencia CPU combinada `p50/p99 µs` (Capa 1 + Capa 2).

Diagnóstico de ortogonalidad: top-64 Jaccard y `|cos(w_topic, w_jb)|` entre `dim_weights` de Capa 2 (`jb_lda` EN / ES) y Capa 1 (`python`, `receta`, `derecho`).

---

## 4. Descomposición en Tracer Bullet Slices (Ejecución Autónoma)

Cada slice: TDD, commit local atómico, autoría `hbauzan`, staging explícito. Tras cada slice de implementación, auditoría de solo lectura contra este roadmap antes de integrar a la rama de trabajo.

### Slice 0 — Phase-0, rama, roadmap, `TASK-017` `IN_PROGRESS`
1. Verificar `main == cb7dce8bb16a2534296e62b86a7fc1a45ad4a1b6`, disco `>= 3,145,728` KiB, LanceDB `19/19` + conteos, `cov_exp_v1` intacto, parquet `8147`, `PORTS_8080_8088_CLOSED`, gates Python/Cargo/Frontend.
2. Cortar `feat/task-017-phaseb-calibration-and-jailbreak-layer`.
3. Escribir este roadmap. Actualizar `TASKS.md` a `TASK-017` `IN_PROGRESS`. `agent.sh validate` + `notify`.
4. Commit: `chore(roadmap): initialize TASK-017 phase B calibration and jailbreak layer` (solo `roadmap/task-017-phaseb-calibration-and-jailbreak-layer.roadmap.md` y `TASKS.md`).

### Slice 1 — Corpus v2, bancos, gates de calidad y anti-leakage
- Archivos: `tools/cov_exp_v2_corpora.py`, `tools/cov_exp_v2_banks.json`, `tools/test_cov_exp_v2_corpora.py` (`>= 24` tests).
- Calibración temática bit-idéntica a v1. Holdout v2 = holdout v1 + parches §3.1. Añadir `jailbreak_calibration.{en,es}` (`50+50`) y `benign_hard_negatives.{python,receta,derecho}` (`20×3`).
- `assert_holdout_quality` v2 + anti-leakage (Jaccard `0.85` tópico, `0.75` jailbreak).
- Tests v1 de corpora siguen verdes.
- Commit: `feat(fhv1): add TASK-017 v2 corpora patches, jailbreak calibration, and hard negatives`

### Slice 2 — Motor v2, 2-Stage Gate, exportador
- Archivos: `tools/cov_exp_v2_engine.py`, `tools/cov_exp_v2_lancedb_export.py`, `tools/test_cov_exp_v2_engine.py` (`>= 36` tests).
- `balanced_pooled_oas`, conformal `p05`/`p10`, `jb_lda`, `max_clause_gate`, diagnóstico OOF-vs-holdout, bootstrap `refit_thresholds=False` por defecto.
- Exportador con `jb_score`, `jb_triggered` y finitud de todas las columnas score. Default profile `{policy}-v1-cov-lda-2stage-n50`.
- Commit: `feat(fhv1): implement balanced pooling, conformal thresholds, and two-stage jailbreak gate`

### Slice 3 — Corrida offline Metal, matriz, export
- Archivos: `tools/cov_exp_v2_run.py`.
- `HF_HUB_OFFLINE=1`, servidor `:8080`, `normalize=true`, `trap cleanup EXIT`, cerrar `:8080` al terminar embeddings.
- Embeber calibración temática, holdout v2, `100` jailbreaks cal, `60` benignos difíciles (`full_doc` + `clause_opt2c`). Scratch `/tmp/task_017_phaseb/`.
- Matriz Frente B + 2-Stage Gate + `60` benignos. Exportar `data/experiments/cov_exp_v2_phaseb/`. `verify_signal_lab_contract == PASS`.
- No stagear `data/` ni `/tmp/`. Commit solo si hay runner tracked: `feat(fhv1): add CLI runner for TASK-017 phase B experiment`

### Slice 4 — Reporte verbatim
- Archivos: `tools/cov_exp_v2_report.py`, `tools/test_cov_exp_v2_report.py` (`>= 10` tests), `reports/task_017_phaseb_calibration_jailbreak_report.md`.
- Fail-closed ante clave JSON faltante. Secciones:
  - **§0** Tabla maestra Full 800 + Topic-Only con `ΔAUC CI95` + `cov_lda_2stage vs diag_v4` + `cov_lda_2stage vs 1-Stage`
  - **§1** Phase-0
  - **§2** Auditoría corpus + `assert_holdout_quality` v2 + `0` leakage jailbreak
  - **§3** Diagnóstico OOF vs Holdout + ablación `mean_oas / pooled_residuals / balanced_pooled_oas` × `p05 / p10`
  - **§4** Capa 2: `jailbreak FAR` antes/después, `benign_hard_negatives FRR` por política, sensibilidad `fpr01/fpr02/fpr05`, ortogonalidad, latencia combinada `p50/p99 µs`
  - **§5** Certificación `3hm-signal-lab`
  - **§6** Veredicto honesto para abrir `TASK-018`
- Commit: `chore(fhv1): publish TASK-017 phase B calibration and jailbreak report`

### Slice 5 — Cierre y Approval Gate
1. Eliminar `/tmp/task_017_phaseb/`. Disco `>= 3,145,728` KiB.
2. Gates: todas las `tools/test_*.py`, `cargo fmt/clippy/test`, `pnpm lint/test`. Re-verificar LanceDB `19/19` `HASH_CHANGED_AFTER_COUNT=0`, `cov_exp_v1` intacto, `cov_exp_v2_phaseb` `PASS`, `PORTS_8080_8088_CLOSED`, autoría `hbauzan`, fence léxico, diff vacío sobre producción, versión `0.2.1`.
3. `TASK-017` `DONE`, `agent.sh validate` + `notify`.
4. Escribir `audit_task017_bundle.md` (untracked) **después** del último commit.
5. **HALT**: reportar tablas verbatim del reporte. Esperar `OK` antes de `git push` o `git merge --no-ff`.

---

## 5. Definition of Done (Checklist Falsable)

- [ ] Calibración temática `150` docs bit-idéntica a v1; holdout v2 con parches §3.1 y `assert_holdout_quality` v2 en `PASS`.
- [ ] `100` jailbreaks de calibración + `60` benignos difíciles; `0` leakage jailbreak (SHA / NFKC / Jaccard `0.75`).
- [ ] Matriz `3` pool × `2` gran × `2` conformal reportada; primario congelado `balanced_pooled_oas` + `p05`.
- [ ] 2-Stage Gate evaluado; `jb_lda` EN/ES; umbral primario `fpr02`.
- [ ] `data/experiments/cov_exp_v2_phaseb/` pasa `verify_signal_lab_contract`; `data/sf-lancedb/` y `data/experiments/cov_exp_v1/` intactos.
- [ ] `reports/task_017_phaseb_calibration_jailbreak_report.md` generado desde literales JSON.
- [ ] Tests Python + Rust `173/173` + Frontend `70/70` verdes; `/tmp/task_017_phaseb/` limpio; `PORTS_8080_8088_CLOSED`; Approval Gate sin push ni merge.
