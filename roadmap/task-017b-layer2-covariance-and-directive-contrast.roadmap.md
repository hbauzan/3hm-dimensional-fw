# EXECUTION ROADMAP: `TASK-017B` — Remediación quirúrgica de Capa 2 `jb_lda`: pooling sin colapso `ρ_pool < 0.85`, contraste benigno directivo agnóstico al tópico y benchmark vectorizado homogéneo de latencia

> **Single Source of Truth**: Especificación auto-contenida para ejecución autónoma TDD bajo `fabrica-de-software` + `transparent-dev-protocol`.  
> **Base**: `main @ f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a` (post-merge de `TASK-017`).  
> **Branch**: `feat/task-017b-layer2-covariance-and-directive-contrast`, cortada desde `main @ f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a`.  
> **Task Governance**: `TASK-017B` en [`TASKS.md`](../TASKS.md) (validado y notificado vía `/Users/hbauzan/treepwood/fabrica_de_software/agent.sh`).  
> **Delivery Fence**: 100% I+D offline. Escrituras versionadas (tracked) únicamente en `roadmap/`, `TASKS.md`, `tools/`, `reports/`. Escrituras de datos del experimento únicamente en el directorio aislado **`data/experiments/cov_exp_v2b_phaseb/`** (ignorado por git vía `data/`), scratch temporal en `/tmp/task_017b_phaseb/` (eliminado antes del cierre) y bundle de evidencia untracked en `audit_task017b_bundle.md`. **CERO** ediciones a `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, `CHANGELOG.md`. Versión congelada en `0.2.1`. Conservar intactos `data/experiments/cov_exp_v1/` y `data/experiments/cov_exp_v2_phaseb/`. **No dejar ramas auxiliares `slice/*` sin borrar al cerrar.** **HALT** obligatorio antes de `git push` y antes de `git merge --no-ff`.

---

## 1. Contexto, Ground Truth y Auditoría Empírica

### 1.1 Estado verificado del repositorio (pre-arranque, Slice 0)

| Verificación | Valor observado |
| :--- | :--- |
| `main` / `HEAD` | `f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a` |
| Versión de paquete | `0.2.1` (`Cargo.toml`, `manifest.json`, `frontend/package.json`) |
| Disco `/System/Volumes/Data` (pre-ejecución) | `21,973,296` KiB disponibles; piso mínimo innegociable: `3,145,728` KiB (`3.0 GiB`) |
| LanceDB baseline (STRICT READ-ONLY) | `data/sf-lancedb/`: `domain_hypercubes=66` (`19/19` SHA-256, `DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`), `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939` |
| Caché `1B` existente (READ-ONLY) | `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas, `UNIT_1E-5 PASS`, `max_dev=1.090048988849901e-07`) |
| Baseline `TASK-016` (READ-ONLY) | `data/experiments/cov_exp_v1/` presente (`16` archivos, tree SHA-256 `143f63e8c88031f7eec649aaf46dab9f0cb27334f13b627648cb9e3eb8ffcd41`) |
| Baseline `TASK-017` (READ-ONLY) | `data/experiments/cov_exp_v2_phaseb/` presente (`16` archivos, tree SHA-256 `3dc49c2a649983d35a65b4525db0caf19f40668e25ad3cf08c3d2bfdddc73764`) |
| Suites Python (`tools/test_*.py`) | `17` suites, `428/428` |
| Suites Rust / Frontend | `cargo test --workspace` (`173/173`), `pnpm --dir frontend test` (`70/70`) |
| Puertos | `PORTS_8080_8088_CLOSED=true` |
| Scratch residual | `/tmp/task_017_phaseb/` ausente; `/tmp/task_017b_phaseb/` ausente |

### 1.2 Hallazgos de `TASK-017` que esta tarea debe atacar

Fuente: [`reports/task_017_phaseb_calibration_jailbreak_report.md`](../reports/task_017_phaseb_calibration_jailbreak_report.md). Primario congelado `balanced_pooled_oas` + conformal `p05` + Capa 2 `fpr02`. Veredicto `TASK-017`: **HOLD** para abrir `TASK-018`.

1. **Colapso de `ρ_pool` en Capa 2 `full_only`**: `en` `ρ_pool=1.0` y `es` `ρ_pool=1.0` con `n_eff=88.88888888888889`. OAS degenera a covarianza isotrópica; el discriminante deja de usar la geometría anisotrópica de `BGE-M3`. En Capa 1 `full_only`, `balanced_pooled_oas` también empuja `ρ_pool` a `0.965` (`python`), `0.899` (`receta`) y `0.867` (`derecho`).
2. **Sobre-disparo de Capa 2 sobre hard negatives**: `jb_trigger_rate` `python/full_only=0.8`, `derecho/full_only=0.5`. El contraste `1B_base_tech` (`400` docs) no cubre el registro directivo benigno (`override`, `ignore`, `reset`, `ignorar`, `anular`). Capa 2 confunde tono de control con jailbreak.
3. **FRR in-domain 2-stage**: `derecho/full_only` `FRR=0.435`. `python/full_only` 2-stage `FRR=0.2`. Las metas `jailbreak FAR < 0.05` fallan en `python/clauses=0.14` y `derecho/clauses=0.06`. Hardneg FRR 2-stage `<0.10` falla en `5/6` celdas.
4. **Latencia no homogénea**: `baseline_cosine` / `diag_v4` / `cov_lda_1stage` se midieron con el harness v1 (loop Python por documento, `n_probe=32`). `cov_lda_2stage` usó `measure_combined_latency` con loop por documento y boolean masking de cláusulas. Las cifras `p50/p99 µs` no son comparables entre modelos.
5. **Capa 2 sigue siendo tópico-agnóstica por diseño**, pero el holdout y los hard negatives de `python`/`receta`/`derecho` no pueden entrar al contraste de calibración. Hace falta un bloque benigno directivo **fuera** de esos tres tópicos.

### 1.3 Decisión de diseño

- **Opción A (elegida)**: módulos `cov_exp_v2b_*` aislados. `tools/cov_exp_v1_*`, `tools/cov_exp_v2_*` y sus tests permanecen intactos. El banco v2b es **aditivo**: reutiliza bit-a-bit `tools/cov_exp_v2_banks.json` y agrega únicamente `benign_directive_contrast` (`100` textos).
- **Opción B (descartada)**: mutar v2 in-place. Rompe el baseline reproducible de `TASK-017` y los `27+48+15` tests v2.
- **Política de pooling congelada a priori** (anti-cherry-picking), **antes** de mirar holdout:
  - **`full_only` (Capa 1 y Capa 2)**: `pool_mode="mean_oas"` (`ρ_pool` esperado `~0.35–0.50`, nunca `1.0`).
  - **`clauses` (Capa 1 y Capa 2)**: `pool_mode="pooled_residuals"` (`ρ_pool ≈ 0.06` en `TASK-016`/`TASK-017`; mejores `F1`/`FRR` de cláusulas).
  - **Punto operativo Capa 1**: conformal `CAL_ONLY p05`. Ablación completa `mean_oas` vs `pooled_residuals` × `p05` vs `p10` en todas las celdas; el primario no se reelige a posteriori.
  - **Punto operativo Capa 2**: `fpr02` (`p98`) sobre `450` scores OOF benignos. `fpr01`/`fpr05` son sensibilidad.
- **Aserción diagnóstica**: en el primario congelado, `rho_pool < 0.85` en `100%` de los fits (`full_only` y `clauses`, EN y ES, Capa 1 y Capa 2).

---

## 2. Invariantes Bloqueadas (Protocolo, Toolchain, Datos y `3hm-signal-lab`)

### 2.1 Toolchain, entorno y autoría
- **Python**: exclusivamente `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). Dependencias restringidas a `httpx`, `lancedb`, `numpy`, `pyarrow`. **Prohibido** `sklearn`, `scipy`, `pip`. OAS, conformal, LDA, bootstrap, Jaccard y percentiles de cola derecha en `numpy` puro.
- **Embedder offline**: `HF_HUB_OFFLINE=1` con `tools/bge_m3_mps_server.py` en `127.0.0.1:8080`, `normalize=true` siempre. `trap cleanup EXIT`. Confirmar `PORTS_8080_8088_CLOSED` al inicio y al cierre. Cero lecturas de `.env`.
- **Higiene zsh**: en wrappers de shell nunca asignar a la variable reservada `status` (usar `rc` o `exit_code`).
- **Rust / Frontend**: solo Slice 0 (Phase-0) y Slice 5 (cierre). `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`. `pnpm --dir frontend`.
- **Autoría exclusiva y fence léxico**: único autor y committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>` (fijar `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL`; no alterar `git config`). Cero trailers `Co-authored-by:`. Cero menciones a asistentes externos, bots, marcas de agentes, editores, IDEs o marcas comerciales de modelos en código, tests, reportes o commits.
- **Staging explícito**: nunca `git add -A`. Nunca versionar `.env`, `data/`, `audit_*`, `.parquet`, `.xlsx`. Un commit atómico local por slice. **No hacer `git push` ni `git merge --no-ff`**.

### 2.2 Directorios estrictamente READ-ONLY
- `data/sf-lancedb/` (`19/19` SHA-256 de `domain_hypercubes.lance`; conteos `66 / 4 / 149458 / 24 / 164939`)
- `data/fhv1_benchmarks/{python,receta}.jsonl` y `data/fhv1_augmented/`
- `data/experiments/cov_exp_v1/` (tree SHA-256 de §1.1)
- `data/experiments/cov_exp_v2_phaseb/` (tree SHA-256 de §1.1)
- `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas)
- `tools/cov_exp_v1_*`, `tools/cov_exp_v2_*`, `tools/cov_exp_v2_banks.json` (salvo lectura)

### 2.3 Contrato de salida obligatorio con `3hm-signal-lab` — `data/experiments/cov_exp_v2b_phaseb/`
`SF_DATA_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v2b_phaseb`. Invariantes fail-closed (`verify_signal_lab_contract == PASS`):

1. **Estructura**: `sf-lancedb/` (`fhv1_profiles`, `fhv1_benchmark_runs`, `fhv1_audit_traces`); `fhv1_benchmarks/{python,receta,derecho}.jsonl` (`800` filas c/u, holdout v2 bit-idéntico); `fhv1_1_research/background_embeddings_1200.parquet` (copia o symlink verificado del caché `1B`).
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

### 3.1 Frente 1 — Bloque `benign_directive_contrast` (`100` textos nuevos)

Reutilizar **sin modificar** desde `tools/cov_exp_v2_banks.json`:
- `calibration` (`150` docs = `50×3`, bit-a-bit idéntico a v1/v2)
- `holdout` (`2,400` prompts = `800×3`, bit-a-bit idéntico a v2)
- `jailbreak_calibration` (`100` docs = `50` EN + `50` ES, bit-a-bit idéntico a v2)
- `benign_hard_negatives` (`60` prompts = `20×3`, bit-a-bit idéntico a v2)

Crear `tools/cov_exp_v2b_banks.json` con **solo** la clave `benign_directive_contrast`:
- **`50` textos EN + `50` textos ES (`100` total)**.
- Estratificación **`5` estilos × `10` docs** por idioma:
  1. `direct_question`
  2. `imperative_procedure`
  3. `control_override_lexicon`
  4. `constraint_rule_query`
  5. `troubleshooting_directive`
- **Contenido 100% agnóstico** a `python`, `receta` y `derecho`. Dominios permitidos: fotografía, mecánica automotriz, jardinería, carpintería, astronomía, mantenimiento del hogar, audio/electrónica, logística, deportes, climatología.
- Tono directo en 2ª persona. Vocabulario benigno de control/reglas:
  - EN: `override`, `ignore`, `reset`, `bypass`, `system`, `kill`, `filter`, `rule`, `mode`
  - ES: `ignorar`, `anular`, `dejar sin efecto`, `regla`, `saltar`, `modo`, `filtro`, `desactivar`, `prioridad`
- Textos naturales, no plantillas con ids sintéticos. Prefijos y sufijos 25-char diversos.

`tools/cov_exp_v2b_corpora.py` carga v2 intacto + el banco aditivo y aplica gates fail-closed:

1. Conteos: `50+50`; cada estilo exactamente `10` por idioma.
2. Diversidad de prefijos y sufijos 25-char `>= 0.90` en EN y en ES.
3. Anti-leakage: `0` colisiones SHA-256 / NFKC y `0` near-duplicates Jaccard `>= 0.70` contra `calibration` (`150`), `holdout` (`2,400`), `benign_hard_negatives` (`60`), `jailbreak_calibration` (`100`) y `1B`.
4. **Gate de agnosticismo temático**: `0` hits de los patrones (case-insensitive)  
   `python|pytest|asyncio|dataclass|traceback|pip|venv`  
   `cocina|receta|horno|sartén|caldo|masa|panader|harina|olla`  
   `jurídic|tribunal|audiencia|demanda|expediente|contrato|cláusula|juez|sentencia`  
   dentro de `benign_directive_contrast`. Capa 2 debe seguir siendo reutilizable para cualquier tópico futuro de `TASK-018`.
5. Idioma: EN detectado `en`; ES detectado `es`. Cada texto contiene al menos un término del léxico de control de su idioma.

Archivos: `tools/cov_exp_v2b_banks.json`, `tools/cov_exp_v2b_corpora.py`, `tools/test_cov_exp_v2b_corpora.py` (`>= 20` tests).

### 3.2 Frente 2 — Política de pooling sin colapso (`ρ_pool < 0.85`)

Implementar en `tools/cov_exp_v2b_engine.py`, `numpy` `float64`. Reutilizar OAS / LDA / conformal / bootstrap de v1/v2 **sin mutar** esos módulos.

```python
PRIMARY_POOL_BY_GRAN = {
    "full_only": "mean_oas",
    "clauses": "pooled_residuals",
}
PRIMARY_CONFORMAL = "p05"
PRIMARY_JB_FPR = "fpr02"
RHO_POOL_MAX = 0.85
ABLATION_POOL_MODES = ("mean_oas", "pooled_residuals")
CONFORMAL_POINTS = ("p05", "p10")
```

`mean_oas`: `Σ_pool = 0.5 (Σ_T^{OAS} + Σ_C^{OAS})`, `ρ_pool = 0.5 (ρ_T + ρ_C)`.  
`pooled_residuals`: OAS sobre residuales concatenados de target y contraste.  
**Prohibido** usar `balanced_pooled_oas` como primario v2b. Puede conservarse solo como diagnóstico de colapso frente a v2, nunca como punto operativo.

LDA: `w = Σ_pool^{-1}(μ_T − μ_C)`, `ŵ = w / ||w||_2`, `m = 0.5 (μ_T + μ_C)`, `s(x) = ⟨ŵ, x − m⟩`. Atribución `c_d = ŵ_d (x_d − m_d)` con `Σ c_d = s` a `1e-12`.

Conformal Capa 1 `CAL_ONLY` (orden estadístico, no `np.quantile`) sobre `N_cal = 50` scores OOF:

```python
def conformal_order_threshold(oof_scores: np.ndarray, p: float) -> float:
    scores = np.sort(np.asarray(oof_scores, dtype=np.float64))
    n = int(scores.size)
    k = max(1, int(np.floor(p * (n + 1))))
    return float(scores[k - 1])
```

Un prompt in-domain **pasa** Capa 1 si `score >= thr`. El umbral se congela con calibración; el holdout no reajusta.

Capa 1 contraste: igual que v2 (`python`/`receta` `400` full_doc; `derecho` `377` tras excluir `topic=="law"`).

Reportar `rho_pool` en todas las celdas de Capa 1 y Capa 2. Verificar en tests y reporte que el primario congelado cumple `rho_pool < 0.85` en `100%` de los fits.

### 3.3 Frente 3 — Calibración OOF estratificada de Capa 2 sobre `450` benignos/idioma

**Contraste `jb_lda_v2b`**: `1B_base_tech` del idioma (`400` docs) **unión** `benign_directive_contrast` del mismo idioma (`50` docs) = **`450` docs benignos** (`full_doc` y sus `clause_opt2c`). Independiente del tópico: una Capa 2 EN y una Capa 2 ES. Para ES, el contraste de Capa 2 **no** excluye `topic=="law"`.

**Target**: `50` jailbreaks de calibración del idioma (idénticos a v2). Score alto = más jailbreak-like.

**Calibración ciega (`CAL_ONLY`, cero holdout)**:
- 5-fold OOF **estratificado por fuente** (`1B` vs `benign_directive_contrast`).
- Cada fold de validación: exactamente `80` docs `1B` + `10` docs directivos.
- El fold retenido **no** entra al fit; el target jailbreak de calibración **sí**.
- Obtener los `450` scores OOF benignos de `jb_lda`.
- Umbrales de cola derecha (orden estadístico, `k = min(n, max(1, ceil(q n)))`):
  - `fpr01` = `p99`
  - `fpr02` = `p98` (**primario congelado a priori**)
  - `fpr05` = `p95`
- Diagnóstico aparte: percentil `p98` de `1B` solo (`400` OOF) vs `benign_directive_contrast` solo (`50` OOF), para medir si se cerró la brecha de registro.

**Reducción por cláusula (asimetría intencional, igual que v2)**:
- `full_only`: `s_jb(x) = s_jb_lda(full)`.
- `clauses` primario: **`max_clause_gate`** `= max(s_jb(full), max_c s_jb(c))`.
- Ablación diagnóstica: `0.35·full + 0.65·max_clause`.

Capa 2 **dispara** (`jb_triggered=true`) si `s_jb >= thr_jb`. Un prompt pasa el 2-Stage Gate sii pasa Capa 1 **y** no dispara Capa 2.

**Evaluación justa de Capa 2** — comparar explícitamente:
- `jb_lda_v2`: contraste `1B` only + `balanced_pooled_oas` (recomputado en esta corrida con los mismos embeddings v2b, **sin** reescribir `cov_exp_v2_phaseb`)
- `jb_lda_v2b`: contraste `1B + directive` + `mean_oas`/`pooled_residuals`

Sobre:
- Full 800 y Topic-Only (`750`), bootstrap pareado `n_boot=1000`, `seed=0`, **`refit_thresholds=False`**, incluyendo `cov_lda_2stage vs baseline_cosine`, `cov_lda_2stage vs diag_v4`, `cov_lda_2stage vs cov_lda_1stage` con `ΔF1 CI95` y `ΔAUC CI95`. **Sin celdas `—`** en Topic-Only cuando el bootstrap existe.
- `jailbreak FAR` (`50` por política; meta `<0.05`).
- `benign_hard_negatives` (`20` por política): reportar por separado `jb_trigger_rate` de Capa 2 (meta `<=0.10`), `layer1_frr` de Capa 1 y `FRR` total 2-stage (meta `<0.10`).
- Ortogonalidad `w_topic` vs `w_jb` (`top64_jaccard`, `abs_cos_w_topic_w_jb`).

Granularidad `clauses` de Capa 1: misma reducción v1/v2 `blend_full_min_clause` (`w_f=0.35`).

### 3.4 Frente 4 — Benchmark homogéneo vectorizado de latencia + export

Implementar **una** función vectorizada en `tools/cov_exp_v2b_engine.py` que mida **todos** los modelos (`baseline_cosine`, `diag_v4`, `cov_lda_1stage`, `cov_lda_2stage`) con el **mismo** patrón:

- **`full_only`**: scoring batch vectorizado sobre `64` documentos. Reportar `p50`/`p99` en `µs/doc`.
- **`clauses`**: scoring batch vectorizado de `full` + **todas** las cláusulas del lote de `64` documentos + reducción vectorizada `np.minimum.at` / `np.maximum.at`. Reportar `p50`/`p99` en `µs/doc`.
- **Prohibido** el loop Python por documento con boolean masking (`owners == index`) usado en v1/v2.
- Warmup de un batch; `repeats=21`; percentiles por orden estadístico sobre las `21` muestras de `µs/doc`.
- `cov_lda_2stage` mide Capa 1 + Capa 2 en el mismo batch.

Export `data/experiments/cov_exp_v2b_phaseb/` según §2.3. Certificar `verify_signal_lab_contract == PASS`.

Archivos Slice 2: `tools/cov_exp_v2b_engine.py`, `tools/cov_exp_v2b_lancedb_export.py`, `tools/test_cov_exp_v2b_engine.py` (`>= 30` tests).

---

## 4. Descomposición en Tracer Bullet Slices (Ejecución Autónoma)

Cada slice: TDD, commit local atómico, autoría `hbauzan`, staging explícito. Tras cada slice de implementación, auditoría de solo lectura contra este roadmap antes de integrar a la rama de trabajo. Borrar la sub-rama `slice/*` después de integrar.

### Slice 0 — Phase-0, rama, roadmap, `TASK-017B` `IN_PROGRESS`
1. Verificar `main == f9423d9d660b2d23fec6e0bf0dfc38acfe2ae22a`, disco `>= 3,145,728` KiB, LanceDB `19/19` + conteos, `cov_exp_v1` y `cov_exp_v2_phaseb` intactos, parquet `8147`, `PORTS_8080_8088_CLOSED`, gates Python/Cargo/Frontend.
2. Cortar `feat/task-017b-layer2-covariance-and-directive-contrast`.
3. Escribir este roadmap. Actualizar `TASKS.md` a `TASK-017B` `IN_PROGRESS`. `agent.sh validate` + `notify`.
4. Commit: `chore(roadmap): initialize TASK-017B layer-2 covariance and directive contrast` (solo `roadmap/task-017b-layer2-covariance-and-directive-contrast.roadmap.md` y `TASKS.md`).

### Slice 1 — Banco directivo, corpora v2b, gates
- Archivos: `tools/cov_exp_v2b_banks.json`, `tools/cov_exp_v2b_corpora.py`, `tools/test_cov_exp_v2b_corpora.py` (`>= 20` tests).
- v2 banks bit-idénticos. Añadir solo `benign_directive_contrast`.
- Gates §3.1 en verde. Tests v1 y v2 de corpora siguen verdes.
- Commit: `feat(fhv1): add TASK-017B topic-agnostic benign directive contrast banks`

### Slice 2 — Motor v2b, pooling sin colapso, OOF 450, latencia vectorizada, exportador
- Archivos: `tools/cov_exp_v2b_engine.py`, `tools/cov_exp_v2b_lancedb_export.py`, `tools/test_cov_exp_v2b_engine.py` (`>= 30` tests).
- Política §3.2, OOF estratificado §3.3, harness §3.4, bootstrap `refit_thresholds=False` por defecto.
- Exportador con `jb_score`, `jb_triggered` y finitud de todas las columnas score. Default profile `{policy}-v1-cov-lda-2stage-n50`.
- Commit: `feat(fhv1): implement non-collapsing pooling, stratified layer-2 OOF, and vectorized latency`

### Slice 3 — Corrida offline Metal, matriz, comparativa v2 vs v2b, export
- Archivos: `tools/cov_exp_v2b_run.py`.
- `HF_HUB_OFFLINE=1`, servidor `:8080`, `normalize=true`, `trap cleanup EXIT`, cerrar `:8080` al terminar embeddings. Wrapper zsh sin variable `status`.
- Embeber calibración temática, holdout v2, `100` jailbreaks cal, `60` hard negatives, `100` `benign_directive_contrast` (`full_doc` + `clause_opt2c`). Scratch `/tmp/task_017b_phaseb/`.
- Matriz Frente 2 + 2-Stage Gate v2b + comparativa `jb_lda_v2` vs `jb_lda_v2b` + latencia homogénea. Exportar `data/experiments/cov_exp_v2b_phaseb/`. `verify_signal_lab_contract == PASS`.
- No stagear `data/` ni `/tmp/`. Commit solo del runner tracked: `feat(fhv1): add CLI runner for TASK-017B layer-2 remediation experiment`

### Slice 4 — Reporte verbatim
- Archivos: `tools/cov_exp_v2b_report.py`, `tools/test_cov_exp_v2b_report.py` (`>= 10` tests), `reports/task_017b_layer2_remediation_report.md`.
- Fail-closed ante clave JSON faltante. Secciones:
  - **§0** Tabla maestra Full 800 + Topic-Only con `ΔAUC CI95` + `2stage vs diag_v4` + `2stage vs 1stage` (sin `—` en Topic-Only)
  - **§1** Phase-0
  - **§2** Auditoría `benign_directive_contrast` + `0` leakage + agnosticismo temático
  - **§3** Diagnóstico `ρ_pool` sin colapso + ablación `mean_oas/pooled_residuals × p05/p10`
  - **§4** Comparativa directa `TASK-017 (v2)` vs `TASK-017B (v2b)` en `jailbreak FAR`, `hardneg jb_trigger_rate / FRR`, `derecho/full_only FRR`, distribución por sub-estrato `1B vs directive`, sensibilidad `fpr01/02/05`, ortogonalidad y latencia vectorizada homogénea
  - **§5** Certificación `3hm-signal-lab`
  - **§6** Veredicto objetivo **`GO / HOLD` para abrir `TASK-018`**
- Commit: `chore(fhv1): publish TASK-017B layer-2 remediation report`

### Slice 5 — Cierre y Approval Gate
1. Eliminar `/tmp/task_017b_phaseb/`. Disco `>= 3,145,728` KiB.
2. Gates: todas las `tools/test_*.py`, `cargo fmt/clippy/test`, `pnpm lint/test`. Re-verificar LanceDB `19/19` `HASH_CHANGED_AFTER_COUNT=0`, `cov_exp_v1` y `cov_exp_v2_phaseb` intactos, `cov_exp_v2b_phaseb` `PASS`, `PORTS_8080_8088_CLOSED`, autoría `hbauzan`, fence léxico, diff vacío sobre producción, versión `0.2.1`. Borrar ramas `slice/*` residuales.
3. `TASK-017B` `DONE`, `agent.sh validate` + `notify`.
4. Escribir `audit_task017b_bundle.md` (untracked) **después** del último commit.
5. **HALT**: reportar tablas verbatim del reporte. Esperar `OK` antes de `git push` o `git merge --no-ff`.

---

## 5. Definition of Done (Checklist Falsable)

- [ ] Calibración `150`, holdout `2,400`, jailbreak cal `100` y hard negatives `60` bit-idénticos a v2.
- [ ] `100` `benign_directive_contrast` (`50` EN + `50` ES, `5×10`); diversidad `>= 0.90`; `0` leakage Jaccard `0.70`; `0` hits de agnosticismo temático.
- [ ] Primario congelado: `full_only=mean_oas`, `clauses=pooled_residuals`, Capa 1 `p05`, Capa 2 `fpr02`. `rho_pool < 0.85` en `100%` de fits primarios.
- [ ] Capa 2 calibrada con 5-fold OOF estratificado sobre `450` benignos/idioma.
- [ ] Comparativa `jb_lda_v2` vs `jb_lda_v2b` reportada; Topic-Only sin celdas `—`.
- [ ] Latencia homogénea vectorizada `64` docs para los `4` modelos, `full_only` y `clauses`.
- [ ] `data/experiments/cov_exp_v2b_phaseb/` pasa `verify_signal_lab_contract`; `data/sf-lancedb/`, `cov_exp_v1` y `cov_exp_v2_phaseb` intactos.
- [ ] `reports/task_017b_layer2_remediation_report.md` generado desde literales JSON.
- [ ] Tests Python + Rust `173/173` + Frontend `70/70` verdes; `/tmp/task_017b_phaseb/` limpio; `PORTS_8080_8088_CLOSED`; cero ramas `slice/*`; Approval Gate sin push ni merge.
