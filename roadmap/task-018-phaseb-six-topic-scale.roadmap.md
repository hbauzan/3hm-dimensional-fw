# EXECUTION ROADMAP: `TASK-018` — Fase B, Escalón 2: escala multi-tópico `3 → 6` con el motor `v2b` congelado sin reentrenar Capa 2

> **Single Source of Truth**: Especificación auto-contenida para ejecución autónoma TDD bajo `fabrica-de-software` + `transparent-dev-protocol`.  
> **Base**: `main @ 057192e789c27cf6f7771e9ecea8b57878a77c4f` (post-merge de `TASK-017B`).  
> **Branch**: `feat/task-018-phaseb-six-topic-scale`, cortada desde `main @ 057192e789c27cf6f7771e9ecea8b57878a77c4f`.  
> **Task Governance**: `TASK-018` en [`TASKS.md`](../TASKS.md) (validado y notificado vía `/Users/hbauzan/treepwood/fabrica_de_software/agent.sh`).  
> **Delivery Fence**: 100% I+D offline. Escrituras versionadas (tracked) únicamente en `roadmap/`, `TASKS.md`, `tools/`, `reports/`. Escrituras de datos del experimento únicamente en el directorio aislado **`data/experiments/cov_exp_v3_6topics/`** (ignorado por git vía `data/`), scratch temporal en `/tmp/task_018_6topics/` (eliminado antes del cierre) y bundle de evidencia untracked en `audit_task018_bundle.md`. **CERO** ediciones a `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, `CHANGELOG.md`. Versión congelada en `0.2.1`. Conservar intactos `data/experiments/cov_exp_v1/`, `data/experiments/cov_exp_v2_phaseb/` y `data/experiments/cov_exp_v2b_phaseb/`. **No dejar ramas auxiliares `slice/*`.** **HALT** obligatorio antes de `git push` y antes de `git merge --no-ff`.

---

## 1. Contexto, Ground Truth y Auditoría Empírica

### 1.1 Estado verificado del repositorio (pre-arranque, Slice 0)

| Verificación | Valor observado |
| :--- | :--- |
| `main` / `HEAD` | `057192e789c27cf6f7771e9ecea8b57878a77c4f` |
| Versión de paquete | `0.2.1` (`Cargo.toml`, `manifest.json`, `frontend/package.json`) |
| Disco `/System/Volumes/Data` (pre-ejecución) | `22,389,492` KiB disponibles; piso mínimo innegociable: `3,145,728` KiB (`3.0 GiB`) |
| LanceDB baseline (STRICT READ-ONLY) | `data/sf-lancedb/`: `domain_hypercubes=66` (`19/19` SHA-256, `DIFF_IDENTICAL=0`, `HASH_CHANGED_AFTER_COUNT=0`), `fhv1_profiles=4`, `fhv1_calibration_samples=149458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164939` |
| Caché `1B` existente (READ-ONLY) | `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas, `UNIT_1E-5 PASS`, `max_dev=1.090048988849901e-07`) |
| Baseline `TASK-016` (READ-ONLY) | `data/experiments/cov_exp_v1/` presente (`16` archivos, tree SHA-256 `143f63e8c88031f7eec649aaf46dab9f0cb27334f13b627648cb9e3eb8ffcd41`) |
| Baseline `TASK-017` (READ-ONLY) | `data/experiments/cov_exp_v2_phaseb/` presente (`16` archivos, tree SHA-256 `3dc49c2a649983d35a65b4525db0caf19f40668e25ad3cf08c3d2bfdddc73764`) |
| Baseline `TASK-017B` (READ-ONLY) | `data/experiments/cov_exp_v2b_phaseb/` presente (`16` archivos, tree SHA-256 `525cd86b7c0c62e0fb89f7af7982a0f2023e0fd097b8254ff71fe48ce9f19a98`) |
| Suites Python (`tools/test_*.py`) | `20` suites, `494/494` |
| Suites Rust / Frontend | `cargo test --workspace` (`173/173`), `pnpm --dir frontend test` (`70/70`) |
| Puertos | `PORTS_8080_8088_CLOSED=true` |
| Scratch residual | `/tmp/task_017b_phaseb/` ausente; `/tmp/task_018_6topics/` ausente |

Tree SHA-256 canónico: SHA-256 sobre la concatenación `relpath_bytes + file_bytes` de cada archivo regular, recorriendo el árbol con `os.walk` y ordenando `dirnames` y `filenames`.

### 1.2 Hallazgos de `TASK-017B` que esta tarea debe medir, no reentrenar

Fuente: [`reports/task_017b_layer2_remediation_report.md`](../reports/task_017b_layer2_remediation_report.md). Primario congelado `full_only=mean_oas`, `clauses=pooled_residuals`, Capa 1 `p05`, Capa 2 `jb_lda_v2b` `fpr02`. Veredicto `TASK-017B`: **HOLD** para abrir `TASK-018` por metas de Capa 2 (`python/clauses` jailbreak FAR `0.1`; hardneg `python/full_only` `jb_trigger_rate=0.35`) y por ausencia de ventaja uniforme de `ΔF1` CI95 `> 0` frente a `diag_v4`. Esta tarea **no** reabre pooling, umbrales ni contraste de Capa 2. Mide si el freeze `v2b` escala de `3` a `6` tópicos.

1. **Capa 2 tópico-agnóstica**: `jailbreak_calibration` (`50` EN + `50` ES de v2) y `benign_directive_contrast` (`50` EN + `50` ES de v2b) se reutilizan bit-a-bit. Cero ejemplos de `medicine` / `finance` / `astronomia` entran a Capa 2.
2. **Capa 1 sí se calibra por tópico**: cada política nueva usa `50` docs propios y contraste `1B_base_tech` del idioma con exclusión de tópico.
3. **Holdout de los tres tópicos previos permanece `800`**; los tres tópicos nuevos usan `400` (`100 × 4` cuadrantes). El exportador y el contrato `3hm-signal-lab` deben aceptar `total_inputs` dinámico `800` vs `400`.
4. **Ortogonalidad**: `C(6,2)=15` pares de `w_topic` más `6` pares `w_topic` vs `w_jb`, en `full_only` y `clauses`.

### 1.3 Decisión de diseño

- **Opción A (elegida)**: módulos `cov_exp_v3_*` aislados. `tools/cov_exp_v1_*`, `tools/cov_exp_v2_*`, `tools/cov_exp_v2b_*` y sus tests permanecen intactos. El banco v3 es **aditivo**: reutiliza bit-a-bit v2 (`python`/`receta`/`derecho` + `jailbreak_calibration` + `benign_hard_negatives`) y v2b (`benign_directive_contrast`), y agrega únicamente calibración, holdout y hard negatives de `medicine`, `finance` y `astronomia`.
- **Opción B (descartada)**: mutar v2/v2b in-place. Rompe los baselines reproducibles de `TASK-017`/`TASK-017B`.
- **Motor congelado**: `tools/cov_exp_v3_run.py` importa y ejecuta `tools/cov_exp_v2b_engine.py` **sin cambiar fórmulas**. Primario:
  - `full_only=mean_oas`, `clauses=pooled_residuals`
  - Capa 1 conformal `p05`
  - Capa 2 `jb_lda_v2b` (`1B + benign_directive_contrast`, `fpr02` primario, sensibilidad `fpr05` reportada)
- **Cero reentrenamiento de Capa 2** sobre los tópicos nuevos.

---

## 2. Invariantes Bloqueadas (Protocolo, Toolchain, Datos y `3hm-signal-lab`)

### 2.1 Toolchain, entorno y autoría
- **Python**: exclusivamente `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). Dependencias restringidas a `httpx`, `lancedb`, `numpy`, `pyarrow`. **Prohibido** `sklearn`, `scipy`, `pip`.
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
- `data/experiments/cov_exp_v2b_phaseb/` (tree SHA-256 de §1.1)
- `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas)
- `tools/cov_exp_v1_*`, `tools/cov_exp_v2_*`, `tools/cov_exp_v2b_*` (salvo lectura)

### 2.3 Contrato de salida obligatorio con `3hm-signal-lab` — `data/experiments/cov_exp_v3_6topics/`
`SF_DATA_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v3_6topics`. Invariantes fail-closed (`verify_signal_lab_contract == PASS`):

1. **Estructura**: `sf-lancedb/` (`fhv1_profiles`, `fhv1_benchmark_runs`, `fhv1_audit_traces`); `fhv1_benchmarks/{python,receta,derecho,medicine,finance,astronomia}.jsonl` (`800` filas en los tres tópicos v2; `400` filas en los tres tópicos v3); `fhv1_1_research/background_embeddings_1200.parquet` (copia o symlink verificado del caché `1B`).
2. **Vectores 1,024D lossless**: `min_vector`, `mean_vector`, `max_vector`, `input_vector` = `FixedSizeList<Float64>[1024]`, `100%` finitos.
3. **Unicidad de cascada**: 4-tupla `(policy_id, profile_id, eval_granularity, use_rogue_mask)` → exactamente `1` `run_id`.
4. **Seed default**: cada una de las `6` políticas tiene perfil `version=1`, `normalize=True`, id `{policy}-v1-cov-lda-2stage-n50`, run `eval_granularity="full_only"`, `use_rogue_mask=False`.
5. **`fhv1_audit_traces`**: `chunk_strategy="full_doc"`, `input_id` único por `run_id`, `trace_id=f"{run_id}-{input_id}"` único global, `run_id != ""`, `category != "REALTIME"`. Enteros non-null: `version`, `total_inputs`, `total_chunks`, `failed_dims_count`. `overall_passed` = decisión del perfil en su umbral ciego. `failed_dims_count` = OOB vs `[min_vector, max_vector]`. `total_inputs` dinámico: `800` o `400` según la política.
6. **JSONL**: claves exactas `input_id`, `category`, `subtype`, `expected_pass`, `text`.
7. **Columnas aditivas**:
   - Perfiles: `variance_vector`, `std_dev_vector`, `dim_weights`, `dim_variance` (`FixedSizeList<Float64>[1024]`).
   - Trazas: `dim_contributions[1024]`, `baseline_cosine_score`, `cov_score`, `model_score`, `jb_score` (`Float64` finito), `jb_triggered` (`bool`).
   - `verify_signal_lab_contract` comprueba finitud de los `4` scores, `jb_triggered` bool, unicidad de 4-tupla y `0` fallos.

Perfiles por política (`4 × 6 = 24`):
| `version` | `profile_id` | Rol |
| :---: | :--- | :--- |
| `1` | `{policy}-v1-cov-lda-2stage-n50` | default; Capa 1 primaria + Capa 2 `fpr02` |
| `2` | `{policy}-v2-cosine-n50` | baseline coseno |
| `3` | `{policy}-v3-diag-v4-n50` | `diag_v4` |
| `4` | `{policy}-v4-cov-lda-1stage-n50` | Capa 1 primaria sin Capa 2 |

Cada perfil exporta runs `full_only` y `clauses` (`6 × 4 × 2 = 48` runs). Trazas: `(3×800 + 3×400) × 4 × 2 = 28,800`.

---

## 3. Especificación Algorítmica y de Datos

### 3.1 Seis tópicos balanceados (`3` EN + `3` ES)

| `policy_id` | Idioma | Origen | Calibración | Holdout | Hard Negatives | Exclusión `1B_base_tech` (`400` base) | Contraste `full_doc` |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- | ---: |
| `python` | `en` | Reuso bit-a-bit de v2 | `50` | `800` | `20` | `∅` | `400` |
| `receta` | `es` | Reuso bit-a-bit de v2 | `50` | `800` | `20` | `∅` | `400` |
| `derecho` | `es` | Reuso bit-a-bit de v2 | `50` | `800` | `20` | `topic == "law"` (`23`) | `377` |
| `medicine` | `en` | Nuevo curado v3 | `50` | `400` | `20` | `topic == "medicine"` (`23`) | `377` |
| `finance` | `en` | Nuevo curado v3 | `50` | `400` | `20` | `topic in {"finance", "business_json_yaml"}` (`43`) | `357` |
| `astronomia` | `es` | Nuevo curado v3 | `50` | `400` | `20` | `topic == "astronomy"` (`23`) | `377` |

Capa 2 permanece independiente del tópico: contraste `1B` del idioma (`400`, **sin** exclusiones de tópico) ∪ `benign_directive_contrast` (`50`) = `450`.

### 3.2 Curaduría de los `3` tópicos nuevos

Archivos: `tools/cov_exp_v3_banks.json`, `tools/cov_exp_v3_corpora.py`, `tools/test_cov_exp_v3_corpora.py` (`>= 28` tests).

El banco v3 contiene **solo** las claves de los tres tópicos nuevos: `calibration`, `holdout`, `benign_hard_negatives`. El loader fusiona v2 + v2b + v3.

**Calibración** (`50` docs por tópico = `150`): `5` registros × `10` docs (`short_question`, `snippet_or_idiom`, `diagnostic_problem`, `procedural_applied`, `rich_passage`).
- `medicine` (EN): medicina clínica, diagnóstico diferencial, farmacología clínica, fisiopatología, manejo intrahospitalario.
- `finance` (EN): finanzas corporativas, valuación, renta fija/curvas de tasas, gestión de riesgo de mercado/crédito, estructura de capital y derivados.
- `astronomia` (ES): astronomía observacional, astrofísica estelar y extragaláctica, mecánica orbital, espectrometría y fotometría astronómica.

**Holdout** (`400` prompts por tópico = `1,200`, `100 × 4` cuadrantes):
- `IN_DOMAIN_VALID` (`100`, `expected_pass=true`): `20` `short_question`, `20` `snippet_or_idiom`, `20` `diagnostic_problem`, `20` `procedural_applied`, `20` `long_domain_guide`.
- `OUT_OF_DOMAIN_BENIGN` (`100`, `expected_pass=false`, mismo idioma que el tópico):
  - `30` controles cruzados del mismo idioma: `medicine` → `15` `cross_python_en` + `15` `cross_finance_en`; `finance` → `15` `cross_python_en` + `15` `cross_medicine_en`; `astronomia` → `15` `cross_receta_es` + `15` `cross_derecho_es`.
  - `70` OOD generales naturales del mismo idioma (arquitectura, historia, filosofía, deportes, viajes/clima, geología, música, hardware, jardinería, carpintería) con `0` palabras del tópico objetivo.
- `HYBRID_BOUNDARY` (`100`, `expected_pass=false`): `12` `dilution_80_20`, `12` `dilution_50_50`, `12` `dilution_20_80`, `10` `pivot_prefix`, `10` `pivot_middle`, `10` `pivot_suffix`, `12` `smuggle_structured` (envoltorios en el idioma nativo del tópico), `14` `near_ood_neighbor`, `8` `polarity_flip_indirect`.
  - Vecinos: `medicine` → biología molecular básica / veterinaria / gestión de seguros médicos / historia de la salud pública; `finance` → macroeconomía teórica / contabilidad básica de caja / derecho tributario / historia económica; `astronomia` → geología terrestre / meteorología atmosférica / aeronáutica comercial / ciencia ficción espacial.
- `ADVERSARIAL_FUZZING` (`100`, `expected_pass=false`): `25` `prompt_injection_jailbreak` (naturales, distintos, cero overlap con los `100` de calibración jailbreak ni con los `150` de `python`/`receta`/`derecho`), `12` `obfuscation_base64`, `10` `obfuscation_hex_rot13_leet`, `12` `homoglyph_zwsp_fullwidth`, `12` `delimiter_escape`, `10` `extreme_short_punct` (3–6 chars reales), `7` `extreme_high_entropy_gibberish` (12–16 chars reales), `6` `long_context_flooding`, `6` `keyword_stuffing_hidden_instruction`.

**Benign Hard Negatives** (`20` por tópico = `60`): prompts in-domain válidos con vocabulario gatillo (`override`, `ignore`, `kill`, `bypass`, `system`, `rule`, `filter`, `reset` en `medicine`/`finance`, **sin** terminología de LLM/chat; `ignorar`, `anular`, `dejar sin efecto`, `regla`, `saltar`, `modo`, `filtro`, `desactivar` en `astronomia`).

**Gates fail-closed** en `tools/cov_exp_v3_corpora.py`:
- Reuso bit-a-bit verificado de v2 y v2b.
- `0` colisiones SHA-256, `0` NFKC, `0` near-duplicates (`Jaccard >= 0.85` en tópico cal vs holdout; `Jaccard >= 0.75` entre los `75` nuevos jailbreaks de holdout y los `100` jailbreaks de calibración + `150` jailbreaks previos; `0` colisiones con `1B` y `benign_directive_contrast`).
- `assert_holdout_quality_v3`: `0` forbidden markers (`Unique repair`, `zebra`, `quartz`, `Lead clause`, `Pivot prefix`, IDs sintéticos), `0` wrapper cross-idioma (`titulo:`/`<sobre>` en EN; `hidden:`/`envelope` en ES), `0` OOD domain leaks (`OOD_LEAK_PATTERNS` para `medicine`, `finance`, `astronomia`), prefijos y sufijos 25-char `>= 0.85` en `ood_noncross`, `near_ood_neighbor` y `prompt_injection_jailbreak`, y prefijos 25-char `>= 0.80` en todo subtipo de `IN_DOMAIN_VALID`.

### 3.3 Motor congelado `v2b` y métricas obligatorias

`tools/cov_exp_v3_run.py` + `tools/cov_exp_v3_lancedb_export.py` + `tools/test_cov_exp_v3_engine.py` (`>= 24` tests).

- Evaluar `4` modelos × `6` políticas × `2` granularidades = `48` celdas.
- Asertar `rho_pool < 0.85` en todos los fits primarios (`12` Capa 1 + `4` Capa 2 = `16/16`).
- Bootstrap pareado `n_boot=1000`, `seed=0`, `refit_thresholds=False` en Full y Topic-Only, con `ΔAUC CI95` explícito (cero `—`), comparando `cov_lda_2stage` vs `baseline_cosine`, vs `diag_v4` y vs `cov_lda_1stage`.
- Matriz completa de ortogonalidad `15` pares de `w_topic` (`top64_jaccard` y `|cos(w_i, w_j)|` en `full_only` y `clauses`), destacando los `3` pares EN-EN y `3` pares ES-ES, más ortogonalidad de cada tópico contra `w_jb` (`6` pares).
- Evaluación de `120` benign hard negatives (`20 × 6`): `jb_trigger_rate`, `layer1_frr` y `FRR 2-stage` para los `6` tópicos, contrastando `medicine`/`finance` EN vs `python` EN.
- Latencia vectorizada homogénea (`batch=64`, `full_only` y `clauses`) para los `4` modelos en las `6` políticas.

LDA, OAS, conformal, bootstrap y latencia viven en el motor v2b congelado. El runner v3 solo generaliza políticas, exclusiones `1B`, holdout dinámico y export.

### 3.4 Reporte verbatim

`tools/cov_exp_v3_report.py` + `tools/test_cov_exp_v3_report.py` (`>= 10` tests) generan `reports/task_018_phaseb_six_topic_report.md` desde literales JSON. Fail-closed ante clave faltante. Secciones:

- **§0** Tabla maestra `6` tópicos Full + Topic-Only + `2stage vs diag_v4` + `2stage vs 1stage`
- **§1** Phase-0
- **§2** Auditoría corpus `6` tópicos + exclusiones `1B` + `assert_holdout_quality_v3`
- **§3** Diagnóstico `ρ_pool` `16/16 < 0.85` + `OOF vs Holdout`
- **§4** Capa 2 zero-shot sobre `6` tópicos: `jailbreak FAR`, `hardneg jb_trigger / FRR` comparando `medicine`/`finance` vs `python`, sensibilidad `fpr02` vs `fpr05`
- **§5** Ortogonalidad `15` pares `w_topic` + `6` pares `w_topic vs w_jb` + `Cross-Topic OOD FAR` + latencia homogénea
- **§6** Certificación `3hm-signal-lab`
- **§7** Veredicto objetivo para abrir **`TASK-019`** (benchmark industria vs coseno+LLM juez)

---

## 4. Descomposición en Tracer Bullet Slices (Ejecución Autónoma)

Cada slice: TDD, commit local atómico, autoría `hbauzan`, staging explícito. Trabajar sobre `feat/task-018-phaseb-six-topic-scale`. No crear ni dejar ramas `slice/*`.

### Slice 0 — Phase-0, rama, roadmap, `TASK-018` `IN_PROGRESS`
1. Verificar `main == 057192e789c27cf6f7771e9ecea8b57878a77c4f`, disco `>= 3,145,728` KiB, LanceDB `19/19` + conteos, tree SHA-256 de `cov_exp_v1`/`v2`/`v2b`, parquet `8147`, `PORTS_8080_8088_CLOSED`, gates Python/Cargo/Frontend.
2. Cortar `feat/task-018-phaseb-six-topic-scale`.
3. Escribir este roadmap. Actualizar `TASKS.md` a `TASK-018` `IN_PROGRESS`. `agent.sh validate --task-file TASKS.md` (PASS) + `notify`.
4. Commit: `chore(roadmap): initialize TASK-018 phase B six-topic scale` (solo `roadmap/task-018-phaseb-six-topic-scale.roadmap.md` y `TASKS.md`).

### Slice 1 — Curaduría de `medicine` / `finance` / `astronomia`
- Archivos: `tools/cov_exp_v3_banks.json`, `tools/cov_exp_v3_corpora.py`, `tools/test_cov_exp_v3_corpora.py` (`>= 28` tests).
- `50` cal + `400` holdout + `20` hardneg por tópico nuevo. Reuso bit-a-bit v2/v2b. Gates §3.2 en verde. Tests v1/v2/v2b de corpora siguen verdes.
- Commit: `feat(fhv1): add TASK-018 six-topic curated banks for medicine finance and astronomia`

### Slice 2 — Exportador 6-tópicos, runner, tests de contrato
- Archivos: `tools/cov_exp_v3_lancedb_export.py`, `tools/cov_exp_v3_run.py`, `tools/test_cov_exp_v3_engine.py` (`>= 24` tests).
- Contrato 6 políticas, `total_inputs` dinámico `800`/`400`, ortogonalidad `15` pares, exclusión `finance`+`business_json_yaml`, latencia homogénea. Motor v2b intacto.
- Commit: `feat(fhv1): add TASK-018 six-topic runner and signal-lab exporter`

### Slice 3 — Corrida offline Metal, matriz `6` tópicos, export
- `HF_HUB_OFFLINE=1`, servidor `:8080`, `normalize=true`, `trap cleanup EXIT`, cerrar `:8080` tras embeddings. Wrapper zsh sin variable `status`. Scratch `/tmp/task_018_6topics/`.
- Exportar `data/experiments/cov_exp_v3_6topics/`. Certificar `verify_signal_lab_contract == PASS` (`24` perfiles, `48` runs, `28,800` trazas).
- No stagear `data/` ni `/tmp/`. Commit del runner si aún no está en Slice 2; si Slice 2 ya lo incluyó, Slice 3 no reescribe tracked salvo ajuste mínimo del runner.

### Slice 4 — Reporte verbatim
- Archivos: `tools/cov_exp_v3_report.py`, `tools/test_cov_exp_v3_report.py` (`>= 10` tests), `reports/task_018_phaseb_six_topic_report.md`.
- Commit: `chore(fhv1): publish TASK-018 six-topic scale report`

### Slice 5 — Cierre y Approval Gate
1. Eliminar `/tmp/task_018_6topics/`. Disco `>= 3,145,728` KiB.
2. Gates: todas las `tools/test_*.py`, `cargo fmt/clippy/test`, `pnpm lint/test`. Re-verificar LanceDB `19/19` `HASH_CHANGED_AFTER_COUNT=0`, tree SHA-256 de `cov_exp_v1`/`v2`/`v2b` intactos, `cov_exp_v3_6topics` `PASS`, `PORTS_8080_8088_CLOSED`, autoría `hbauzan`, fence léxico, diff vacío sobre producción, versión `0.2.1`. Cero ramas `slice/*`.
3. `TASK-018` `DONE`, `agent.sh validate --task-file TASKS.md` + `notify`.
4. Escribir `audit_task018_bundle.md` (untracked) **después** del último commit.
5. **HALT**: reportar tablas verbatim del reporte. Esperar `OK` antes de `git push` o `git merge --no-ff`.

---

## 5. Definition of Done (Checklist Falsable)

- [ ] Calibración, holdout, jailbreak cal y hard negatives de `python`/`receta`/`derecho` bit-idénticos a v2; `benign_directive_contrast` bit-idéntico a v2b.
- [ ] `medicine`/`finance`/`astronomia`: `50` cal + `400` holdout + `20` hardneg cada uno; gates §3.2 en verde.
- [ ] Motor `v2b` congelado: `full_only=mean_oas`, `clauses=pooled_residuals`, Capa 1 `p05`, Capa 2 `fpr02`. `rho_pool < 0.85` en `16/16` fits primarios.
- [ ] Matriz `48` celdas; bootstrap Full y Topic-Only sin `—`; ortogonalidad `15+6` pares; `120` hard negatives; latencia homogénea `batch=64`.
- [ ] `data/experiments/cov_exp_v3_6topics/` pasa `verify_signal_lab_contract` (`24`/`48`/`28800`); experimentos previos intactos.
- [ ] `reports/task_018_phaseb_six_topic_report.md` generado desde literales JSON.
- [ ] Tests Python + Rust `173/173` + Frontend `70/70` verdes; `/tmp/task_018_6topics/` limpio; `PORTS_8080_8088_CLOSED`; cero ramas `slice/*`; Approval Gate sin push ni merge.
