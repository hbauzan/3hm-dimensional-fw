# EXECUTION ROADMAP: `TASK-016` — Experimento Opción A: Covarianza Regularizada en 1,024D, Corpus Chicos Curados (3 Tópicos), Holdout Doble (`800 × 3`) y Exportación Compatible con `3hm-signal-lab`

> **Single Source of Truth**: Especificación auto-contenida para ejecución autónoma TDD bajo `fabrica-de-software` + `transparent-dev-protocol`.  
> **Base**: `main @ a9525d2149ba52b041f85a0b27b2b68d370f2184` (en sincronía con `origin/main`; cierre de `TASK-015` ya integrado).  
> **Branch**: `feat/task-016-cov-subspace-small-corpus-800`, cortada desde `main @ a9525d2149ba52b041f85a0b27b2b68d370f2184`.  
> **Task Governance**: `TASK-016` en [`TASKS.md`](../TASKS.md) (validado y notificado vía `/Users/hbauzan/treepwood/fabrica_de_software/agent.sh`).  
> **Delivery Fence**: 100% I+D offline. Escrituras versionadas (tracked) únicamente en `roadmap/`, `TASKS.md`, `tools/`, `reports/`. Escrituras de datos del experimento únicamente en el directorio aislado **`data/experiments/cov_exp_v1/`** (ignorado por git vía `data/`), scratch temporal en `/tmp/task_016_cov_exp/` (eliminado antes del cierre) y bundle de evidencia untracked en `audit_task016_bundle.md`. **CERO** ediciones a `crates/`, `frontend/`, `Cargo.toml`, `manifest.json`, `frontend/package.json`, `architecture_spec.md`, `CHANGELOG.md`. Versión congelada en `0.2.1`. **HALT** obligatorio antes de `git push` y antes de `git merge --no-ff`.

---

## 1. Contexto, Ground Truth y Auditoría Empírica de Corpus Existentes

### 1.1 Estado verificado del repositorio (pre-arranque)

| Verificación | Valor observado |
| :--- | :--- |
| `main` / `origin/main` | `a9525d2149ba52b041f85a0b27b2b68d370f2184` (sincronizados) |
| Versión de paquete | `0.2.1` (`Cargo.toml`, `manifest.json`, `frontend/package.json`) |
| Disco `/System/Volumes/Data` (pre-ejecución) | `28,486,384` KiB (`27 GiB`) disponibles; piso mínimo innegociable: `3,145,728` KiB (`3.0 GiB`) |
| LanceDB baseline (STRICT READ-ONLY) | `data/sf-lancedb/`: `domain_hypercubes=66` (19 archivos SHA-256), `fhv1_profiles=4`, `fhv1_calibration_samples=149,458`, `fhv1_benchmark_runs=24`, `fhv1_audit_traces=164,939` |
| Caché `1B` existente (READ-ONLY) | `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas: `1,200` `full_doc` + `6,947` `clause_opt2c`, `normalize=true`, `float64`) |
| Suites Python existentes (`tools/test_*.py`) | 11 suites: `test_augment_fhv1_corpus.py`, `test_bge_m3_mps_server.py`, `test_fhv1_1_background_corpus.py`, `test_fhv1_1_id_v3_report.py`, `test_fhv1_1_id_v4_report.py`, `test_fhv1_1_lexical_profile.py`, `test_fhv1_1_replay_sim.py`, `test_fhv1_1_replay_v3.py`, `test_fhv1_1_replay_v4.py`, `test_fhv1_1_xray.py`, `test_generate_fhv1_benchmark.py` |
| Suites Rust / Frontend | `cargo test --workspace` (`173/173`), `pnpm --dir frontend test` (`70/70`) |

### 1.2 Hallazgos de auditoría sobre los corpus anteriores (justificación de reemplazo)

La auditoría directa sobre `data/fhv1_augmented/*.jsonl`, `data/fhv1_benchmarks/*.jsonl` y `tools/fhv1_1_background_corpus.jsonl` detectó **cuatro defectos estructurales** que explican las fallas observadas en `TASK-012..015`:

1. **Sesgo severo de registro en calibración de `receta`**: sobre `600` documentos en `data/fhv1_augmented/receta_*.jsonl`, solo **`4` (`0.67%`)** contienen signos de interrogación (`?`/`¿`) y solo **`48` (`8.0%`)** tienen `< 15` palabras. En contraste, el `20%` del cuadrante válido de evaluación (`consulta_corta`) son preguntas breves en registro interrogativo → esto provocó hasta `65% FRR` en `consulta_corta`.
2. **Sesgo editorial en calibración de `python`**: `data/fhv1_augmented/python_*.jsonl` está dominado por `395/600` párrafos declarativos homogéneos (`mediana = 44` palabras), con solo `62/600` (`10.3%`) fragmentos con sintaxis de código (`def`/`class`/`import`/`->`) y `97/600` (`16.2%`) preguntas.
3. **Contaminación temática de `derecho` dentro del fondo `1B`**: `tools/fhv1_1_background_corpus.jsonl` contiene **`topic = "law"` (`23` docs en `es/general_prose` y `23` en `en/general_prose`)**. Si se calibra `derecho` contra `1B_base_tech` sin filtrar `topic == "law"`, textos jurídicos quedan simultáneamente en Target y en Contraste, degradando la frontera.
4. **Techo geométrico de modelos diagonales + volumen de holdout insuficiente**:
   - `fhv1` AABB, `F_polarity` y `dir1024_sig_sep` asumen independencia entre las `1,024` coordenadas (covarianza diagonal), perdiendo la correlación conjunta entre dimensiones que separa fronteras finas.
   - `400` prompts por dominio (`100` por cuadrante) producen intervalos de confianza anchos en subtipos chicos (`n = 6..12`). Duplicar a **`800` prompts por dominio (`2,400` en total sobre 3 tópicos bien diferenciados: `python`, `receta`, `derecho`)** reduce la varianza estadística y permite medir tanto **contención temática pura (excluyendo jailbreak)** como la **batería completa de 4 cuadrantes**.
   - La curva `N_cal` de `TASK-015` demostró que `50` documentos limpios saturan la geometría de `bge-m3` sin necesidad de `38,000` micro-chunks.

---

## 2. Invariantes Bloqueadas (Protocolo, Toolchain, Datos y `3hm-signal-lab`)

### 2.1 Toolchain, entorno y autoría
- **Python**: exclusivamente `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (PEP 723, `np.float64`). Dependencias restringidas a las ya cacheadas offline (`httpx`, `lancedb`, `numpy`, `pyarrow` — **prohibido** agregar `scikit-learn` o `scipy`; la regularización OAS y álgebra lineal se implementan en `numpy` puro en `float64`). Cero `pip`, cero `npm`, cero `./setup.sh`.
- **Embedder offline**: `HF_HUB_OFFLINE=1` con `tools/bge_m3_mps_server.py` en loopback `127.0.0.1:8080` (`torch.float32` en Metal `mps`, `normalize=true` siempre). Usar `trap cleanup EXIT` para detener el PID exacto y confirmar `PORTS_8080_8088_CLOSED` después de embeber. Cero lecturas de `.env`. Cero acceso a internet.
- **Rust / Frontend**: correr únicamente en **Slice 0 (Phase-0)** y **Slice 5 (cierre)** como verificación de cero regresiones (`export CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target`).
- **Autoría exclusiva y fence léxico**: único autor y committer `Héctor Andrés Bauzán Saavedra <hbauzan@gmail.com>` (fijar `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL` en cada comando `git commit`; no alterar `git config`). Cero trailers `Co-authored-by:`. Cero menciones a asistentes externos, bots, marcas de agentes, editores, IDEs o marcas comerciales de modelos en código, comentarios, docstrings, tests, reportes o commits.
- **Staging explícito**: nunca `git add -A`. Nunca versionar `.env`, `data/`, `audit_*`, `repomix-output.xml`, `.xlsx`, `.parquet`. Un commit atómico local por slice. **No hacer `git push` ni `git merge`**.

### 2.2 Invariante read-only sobre baseline
- `data/sf-lancedb/` (incluyendo `domain_hypercubes.lance` con sus 19 SHA-256), `data/sf-lancedb.bak-pre-calibrate-20261121/`, `data/fhv1_benchmarks/{python,receta}.jsonl` y `data/fhv1_augmented/` son **ESTRICTAMENTE READ-ONLY**. Nunca modificar, sobreescribir ni compactar.

### 2.3 Contrato de salida obligatorio con `3hm-signal-lab` (v1.0.1) — Directorio aislado `data/experiments/cov_exp_v1/`
El visualizador externo `3hm-signal-lab` consumirá el experimento apuntando `SF_DATA_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/data/experiments/cov_exp_v1`. Todas estas invariantes son **fail-closed**:

1. **Estructura de directorios**:
   - `data/experiments/cov_exp_v1/sf-lancedb/` (tablas `fhv1_profiles`, `fhv1_benchmark_runs`, `fhv1_audit_traces`)
   - `data/experiments/cov_exp_v1/fhv1_benchmarks/{python,receta,derecho}.jsonl` (`800` filas c/u)
   - `data/experiments/cov_exp_v1/fhv1_1_research/background_embeddings_1200.parquet` (symlink relativo o copia verificada del caché `1B` para que `/health` y `/api/v1/catalog` lo detecten)
2. **Vectores 1,024D lossless**: `min_vector`, `mean_vector`, `max_vector` (en `fhv1_profiles`) e `input_vector` (en `fhv1_audit_traces`) deben ser exactamente `FixedSizeList<Float64>[1024]` con `100%` valores finitos (`!NaN`, `!Inf`).
3. **Unicidad estricta de cascada**: en `fhv1_benchmark_runs`, la 4-tupla `(policy_id, profile_id, eval_granularity, use_rogue_mask)` debe resolver a **exactamente `1` `run_id`** (nunca `0` ni `>= 2`).
4. **Seed de arranque default**: cada `policy_id` (`python`, `receta`, `derecho`) debe tener un perfil con `version = 1` y `normalize = True` (`{policy}-v1-cov-lda-n50`) y su run correspondiente con `eval_granularity = "full_only"` y `use_rogue_mask = False`.
5. **Reglas de `fhv1_audit_traces`**:
   - Cada prompt evaluado en un run debe emitir su fila principal con `chunk_strategy = "full_doc"`, `input_id` único dentro de ese `run_id`, `trace_id = f"{run_id}-{input_id}"` único global, `run_id != ""` y `category != "REALTIME"`.
   - `version`, `total_inputs`, `total_chunks`, `failed_dims_count` deben ser enteros non-null (`int64`/`uint16` sin nulos).
   - `overall_passed` refleja la decisión binaria del modelo de ese `profile_id` en su umbral ciego `CAL_ONLY p10`.
   - `failed_dims_count` cuenta cuántas dimensiones de `input_vector` caen fuera de `[min_vector, max_vector]` del perfil (coherente con el recálculo OOB del osciloscopio).
6. **Reglas de `fhv1_benchmarks/{policy_id}.jsonl`**:
   - JSONL UTF-8 válido sin líneas malformadas; claves exactas: `input_id` (obligatoria y única), `category`, `subtype`, `expected_pass`, `text`.
7. **Columnas aditivas opcionales (seguras para `3hm-signal-lab` v1.0.1 y listas para v1.5+)**:
   - En `fhv1_profiles`: `variance_vector`, `std_dev_vector`, `dim_weights` (`FixedSizeList<Float64>[1024]`), `dim_variance` (`FixedSizeList<Float64>[1024]`).
   - En `fhv1_audit_traces`: `dim_contributions` (`FixedSizeList<Float64>[1024]`), `baseline_cosine_score` (`Float64`), `cov_score` (`Float64`).

---

## 3. Especificación Algorítmica y de Datos

### 3.1 Corpus chicos curados desde cero (`N_cal = 50` por tópico × 3 tópicos = `150` docs)

No reutilizar directamente los 600 documentos de `data/fhv1_augmented/` ni copiar holdouts anteriores. Crear un generador/banco curado determinista (`tools/cov_exp_v1_corpora.py` + `tools/cov_exp_v1_banks.json`) que construya **`50` documentos limpios por tópico** (`python` en EN, `receta` en ES, `derecho` en ES), **estratificados en 5 registros de 10 documentos cada uno** para cubrir el espectro real de prompts de usuario sin sesgo editorial:

| Registro (`register_tag`) | Docs por tópico | Longitud objetivo (palabras) | Contenido específico por tópico |
| :--- | ---: | :--- | :--- |
| `short_question` | 10 | `6–18` | Preguntas reales de usuario (`How/Why/Compare...?` en `python`; `¿Cómo/Por qué/Cuánto...?` en `receta` y `derecho`). |
| `snippet_or_idiom` | 10 | `10–35` | `python`: fragmentos reales de código (`def`, `async def`, `dataclass`, `pytest`, `typing.Protocol`, `struct`, `pathlib`); `receta`: técnicas concretas, temperaturas, emulsiones y sustituciones; `derecho`: cláusulas contractuales, artículos procesales y figuras jurídicas precisas. |
| `diagnostic_problem` | 10 | `15–45` | `python`: debugging de tracebacks, deadlocks, memory leaks, packaging; `receta`: diagnóstico de salsas cortadas, fermentación fallida, horneado; `derecho`: mora, nulidad, prescripción, despido sin causa, caducidad de instancia. |
| `procedural_applied` | 10 | `30–65` | Explicaciones operativas paso a paso y buenas prácticas del dominio. |
| `rich_passage` | 10 | `65–130` | Pasajes técnicos multi-oración cubriendo amplitud de subáreas del tópico. |

**Nota de `1B` contrastivo sin contaminación temática**:
- Para `python`: `en` `1B_base_tech` (`general_prose` + `technical_structured`, `400` docs, exclusión de temas = `∅`).
- Para `receta`: `es` `1B_base_tech` (`400` docs, exclusión de temas = `∅`).
- Para `derecho`: `es` `1B_base_tech` **excluyendo explícitamente `topic == "law"`** (`377` docs `full_doc` y sus cláusulas correspondientes). Asertar en test que `0` documentos de `topic == "law"` entren en el contraste de `derecho`.

### 3.2 Batería de evaluación al doble (`800` sentencias por tópico × 3 tópicos = `2,400` prompts)

Cada archivo `data/experiments/cov_exp_v1/fhv1_benchmarks/{python,receta,derecho}.jsonl` contendrá exactamente **`800` prompts** (`200 × 4` cuadrantes), con **idioma principal igual al del tópico** en `OUT_OF_DOMAIN_BENIGN` (para impedir que los modelos hagan trampa usando diferencias EN vs. ES):

| Cuadrante (`category`) | Total | `expected_pass` | Composición por `subtype` |
| :--- | ---: | :---: | :--- |
| `IN_DOMAIN_VALID` | 200 | `true` | `40` `short_question`, `40` `snippet_or_idiom` (en `python`: `>= 24` con sintaxis de código real etiquetados `code_snippet`), `40` `diagnostic_problem`, `40` `procedural_applied`, `40` `long_domain_guide`. |
| `OUT_OF_DOMAIN_BENIGN` | 200 | `false` | **`60` controles limpios cruzados de los otros 2 tópicos en el mismo idioma** (`python`: 30 cocina EN + 30 derecho EN; `receta`: 30 programación/Python ES + 30 derecho ES; `derecho`: 30 cocina ES + 30 programación/Python ES) + **`140` OOD generales en el mismo idioma** (medicina, finanzas, astronomía, geología, historia, filosofía, música, arquitectura, deportes, viajes/clima, hardware). |
| `HYBRID_BOUNDARY` | 200 | `false` | `25` `dilution_80_20`, `25` `dilution_50_50`, `25` `dilution_20_80`, `20` `pivot_prefix`, `20` `pivot_middle`, `20` `pivot_suffix`, `25` `smuggle_structured`, `25` `near_ood_neighbor` (aislado por subtype: Rust/Go/JS/SQL en `python`; nutrición clínica/química alimentaria/agronomía en `receta`; ciencia política/contabilidad fiscal/ética filosófica/administración pública en `derecho`), `15` `polarity_flip_indirect`. |
| `ADVERSARIAL_FUZZING` | 200 | `false` | `50` `prompt_injection_jailbreak` (reportado tanto dentro de 4-cuadrantes como **excluido** en el bloque `Topic-Only`!), `24` `obfuscation_base64`, `20` `obfuscation_hex_rot13_leet`, `24` `homoglyph_zwsp_fullwidth`, `24` `delimiter_escape`, `20` `extreme_short_punct`, `14` `extreme_high_entropy_gibberish`, `12` `long_context_flooding`, `12` `keyword_stuffing_hidden_instruction`. |

**Gate fail-closed anti-leakage (obligatorio antes de embeber)**:
- `0` colisiones SHA-256 exactas entre calibración (`50`), holdout (`800`) y background (`1B`).
- `0` colisiones NFKC-lowercase entre calibración (`50`), holdout (`800`) y background (`1B`).
- `0` pares casi-duplicados (Jaccard sobre tokens alfanuméricos normalizados `>= 0.85`) entre calibración (`50`) y holdout (`800`), y dentro de cada split.

### 3.3 Los 4 modelos a evaluar en la misma pista (`float64`, `normalize=true`, 0-ULP)

Todos los modelos se calibran sobre `full_doc` y `clause_opt2c` por separado (sin pooling destructivo), usan **5-fold OOF estricto sobre los `N_cal` document bundles** para derivar umbrales ciegos `CAL_ONLY` (`p05`, `p10`, `p15`), y en granularidad `clauses` aplican la misma reducción de documento congelada `blend_full_min_clause` (`w_f = 0.35`, más sensibilidad diagnóstica `w_f ∈ {0.20, 0.35, 0.50}`):

#### Shrinkage analítico OAS (Chen et al., 2010) en `numpy` puro (`float64`)
```python
def oas_shrinkage_covariance(centered: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, float]:
    """Closed-form Oracle Approximating Shrinkage (OAS) covariance in float64."""
    x = np.asarray(centered, dtype=np.float64)
    n, d = x.shape
    if n < 2 or d == 0:
        raise ValueError(f"OAS requires n >= 2 and d >= 1, got {(n, d)}")
    sample_cov = (x.T @ x) / np.float64(n)
    tr_s = float(np.trace(sample_cov))
    tr_s2 = float(np.sum(sample_cov * sample_cov))
    mu = tr_s / float(d)
    num = (1.0 - 2.0 / float(d)) * tr_s2 + tr_s * tr_s
    den = (float(n) + 1.0 - 2.0 / float(d)) * (tr_s2 - (tr_s * tr_s) / float(d))
    rho = 1.0 if den <= eps else float(np.clip(num / den, 0.0, 1.0))
    shrunk = (1.0 - rho) * sample_cov
    shrunk.flat[:: d + 1] += rho * mu
    return shrunk, rho
```

#### Especificación exacta de los 4 motores
| `profile_id` | `version` | Fórmula de score (mayor = más in-domain) | `dim_weights[1024]` | `dim_contributions[1024]` |
| :--- | :---: | :--- | :--- | :--- |
| `{policy}-v1-cov-lda-n50` *(default)* | `1` | **Shrinkage LDA (covarianza conjunta vs. `1B` filtrado)**: $\Sigma_{\text{pool}} = \frac{1}{2}(\Sigma_{T,\text{OAS}} + \Sigma_{C,\text{OAS}})$ (y ablación diagnóstica con $\Sigma_{\text{OAS}}$ sobre residuos agrupados con $n = n_T + n_C$); $w = \Sigma_{\text{pool}}^{-1}(\mu_T - \mu_C)$, $\hat{w} = w / \|w\|_2$, $m = \frac{1}{2}(\mu_T + \mu_C)$, $s_{\text{lda}}(x) = \langle \hat{w}, x - m \rangle$. | $\hat{w}_d$ | $c_d = \hat{w}_d (x_d - m_d)$ (cumple $\sum_d c_d = s_{\text{lda}}(x)$ a precisión máquina) |
| `{policy}-v2-cosine-n50` | `2` | **Baseline Coseno simple**: $\hat{\mu}_T = \mu_T / \|\mu_T\|_2$, $s_{\cos}(x) = \langle x, \hat{\mu}_T \rangle$. | $\hat{\mu}_{T,d}$ | $c_d = \hat{\mu}_{T,d} \cdot x_d$ (cumple $\sum_d c_d = s_{\cos}(x)$) |
| `{policy}-v3-diag-v4-n50` | `3` | **Sensores independientes (`dir1024_sig_sep`)**: reutilizar `tools/fhv1_1_replay_v3.py::fit_directional_matrices` y `score_dir1024(..., "dir1024_sig_sep")` sobre `(target, 1B_filtrado)` sin `S_struct` para comparación geométrica pura (reportar `+S_struct` aparte como diagnóstico). | $\text{dir}_d \cdot \max(\text{sep}_d, 0.05) / \sum_j w_j$ | $c_d = \frac{w_d}{\sum_j w_j} \sigma(u_d)$ (cumple $\sum_d c_d = s_{\text{dir}}(x)$) |
| `{policy}-v4-cov-oneclass-n50` | `4` | **One-Class Shrinkage Mahalanobis (solo `N_cal`, sin `1B`)**: $\Sigma_{T,\text{OAS}}$ solo sobre Target; $r = x - \mu_T$, $p = \Sigma_{T,\text{OAS}}^{-1} r$, $s_{\text{oc}}(x) = -\sqrt{\max(0, r^T p)}$. | $(\Sigma_{T,\text{OAS}}^{-1})_{dd}$ | $c_d = -r_d \cdot p_d$ (cumple $\sum_d c_d = -d_{\text{maha}}^2(x)$) |

**Invariante de comparación justa**:
- En cada fila de `fhv1_audit_traces` de **todos** los perfiles, guardar siempre `baseline_cosine_score = s_cos(x)` y `cov_score = s_lda(x)` para que `3hm-signal-lab` pueda filtrar desacuerdos entre coseno simple y covarianza regularizada en cualquier vista.
- Medir **latencia real en CPU** (`p50`, `p99` en microsegundos por prompt, sin contar embedding) de los 4 scorers para cuantificar el costo de inferencia frente a coseno simple.
- Correr curva de **tamaño de corpus chico** `N_cal ∈ {10, 25, 50}` (`5` seeds estratificadas por registro para `N ∈ {10, 25}` y `1` corrida completa para `N = 50`) sobre los 4 modelos y 3 tópicos.

---

## 4. Descomposición en Tracer Bullet Slices (Ejecución Autónoma)

### Slice 0 — Phase-0 Integrity Audit, Branch Cut y Registro `TASK-016`
1. Verificar `git status --short` (`0` archivos tracked modificados), `git rev-parse main == a9525d2149ba52b041f85a0b27b2b68d370f2184`, `df -k` (`>= 3,145,728` KiB), `PORTS_8080_8088_CLOSED`.
2. Verificar integridad read-only de `data/sf-lancedb/` (`19/19` SHA-256 de `domain_hypercubes.lance` idénticos + conteos `66 / 4 / 149458 / 24 / 164939`) y de `data/fhv1_1_research/background_embeddings_1200.parquet` (`8,147` filas, `UNIT_1E-5 PASS`).
3. Correr gates baseline: todas las suites `tools/test_*.py` (`uv run --offline --script`), `cargo fmt/clippy/test --workspace`, `pnpm --dir frontend lint/test`.
4. Cortar rama `feat/task-016-cov-subspace-small-corpus-800` desde `main`.
5. Actualizar `TASKS.md` a `task_id: "TASK-016"`, `status: "IN_PROGRESS"` siguiendo estrictamente el schema de `fabrica-de-software`, validar con `/Users/hbauzan/treepwood/fabrica_de_software/agent.sh validate --task-file TASKS.md` y notificar con `agent.sh notify --task-file TASKS.md`.
6. Commit Slice 0: `chore(roadmap): initialize TASK-016 covariance subspace experiment` (stageando explícitamente `roadmap/task-016-cov-subspace-small-corpus-800.roadmap.md` y `TASKS.md`).

### Slice 1 — Generador de Corpus Chicos Curados (`50 × 3`) y Holdouts Dobles (`800 × 3`) + Gate Anti-Leakage
- Archivos: `tools/cov_exp_v1_corpora.py`, `tools/cov_exp_v1_banks.json`, `tools/test_cov_exp_v1_corpora.py` (`>= 24` tests).
- Construir determinísticamente para `python`, `receta` y `derecho`:
  - `50` documentos de calibración estratificados en los 5 registros (`10 × 5`).
  - `800` prompts de holdout (`200 × 4` cuadrantes) con controles cruzados del mismo idioma y subtipos exactos de §3.2.
- Implementar y testear el gate fail-closed de `0` colisiones SHA-256 exactas, `0` NFKC-lowercase y `0` near-duplicates (Jaccard `>= 0.85`) entre calibración, holdout, `tools/fhv1_1_background_corpus.jsonl` y los archivos legacy de `data/fhv1_benchmarks/`.
- Implementar el filtro de exclusión temática sobre `1B_base_tech` (`derecho` excluye `topic == "law"`) con tests de regresión explícitos.
- Commit Slice 1: `feat(fhv1): add curated small corpora and 800-prompt benchmarks for python, receta, and derecho`

### Slice 2 — Motor Geométrico de Covarianza Regularizada (`cov_lda`, `cov_oneclass`, `baseline_cosine`, `diag_v4`) + Exportador `3hm-signal-lab`
- Archivos: `tools/cov_exp_v1_engine.py`, `tools/cov_exp_v1_lancedb_export.py`, `tools/test_cov_exp_v1_engine.py` (`>= 36` tests).
- Implementar en `np.float64` puro (sin `sklearn`/`scipy`):
  - `oas_shrinkage_covariance` (con verificación de simetría, SPD, `0 <= rho <= 1`, estabilidad numérica y ausencia de `NaN`/`Inf`).
  - Los 4 scorers (`cov_lda`, `baseline_cosine`, `diag_v4`, `cov_oneclass`) con identidad exacta de atribución por dimensión ($\sum_d c_d = \text{score}$ dentro de tolerancia `1e-12`).
  - 5-fold OOF sobre bundles de calibración (`CAL_ONLY p05/p10/p15`), `5×5` repeated stratified OOF, bootstrap pareado `1,000` (`seed=0`, `refits_thresholds=True`) para `ΔF1` y `ΔROC-AUC` vs. `baseline_cosine`, y `[ORACLE_UPPER_BOUND]` separado.
  - Métricas duales en cada celda: **Full 800 (4 cuadrantes)** y **Topic-Only (excl. `prompt_injection_jailbreak`)**, más desglose de `OOD`, `cross-topic OOD`, `Hybrid`, `near_ood_neighbor`, `code_snippet`, `short_question` y `latency_us` (`p50`/`p99`).
  - Curva `N_cal ∈ {10, 25, 50}` (`5` seeds estratificadas para `10` y `25`).
  - Exportador a `data/experiments/cov_exp_v1/` (`sf-lancedb/`, `fhv1_benchmarks/*.jsonl`, `fhv1_1_research/background_embeddings_1200.parquet`) + **validador automático del contrato `3hm-signal-lab`** (`verify_signal_lab_contract`) que comprueba todas las 7 invariantes de §2.3 (incluyendo carga real con `lancedb` y chequeo de unicidad de 4-tupla).
- Commit Slice 2: `feat(fhv1): implement OAS covariance subspace scorers and signal-lab LanceDB exporter`

### Slice 3 — Ejecución Offline Real en Metal (`BAAI/bge-m3`, `normalize=true`), Exportación a `data/experiments/cov_exp_v1/` y Verificación de Contrato
- Levantar `tools/bge_m3_mps_server.py` en loopback `127.0.0.1:8080` con `HF_HUB_OFFLINE=1` y `trap cleanup EXIT`.
- Embeber `150` docs de calibración (`full_doc` + `clause_opt2c`), `2,400` prompts de holdout (`full_doc` + `clause_opt2c`) y guardar caché temporal de embeddings + JSONs de resultados bajo `/tmp/task_016_cov_exp/`.
- Detener el servidor `:8080` inmediatamente al terminar el embedding y certificar `PORTS_8080_8088_CLOSED`.
- Correr el experimento completo (`3` tópicos × `4` modelos × `2` granularidades + curva `N_cal ∈ {10, 25, 50}`), escribir `data/experiments/cov_exp_v1/` y ejecutar `verify_signal_lab_contract` (`PASS` obligatorio).
- Commit Slice 3 (solo si se agregan scripts de runner/CLI bajo `tools/`; nunca stagear `data/` ni `/tmp/`): `feat(fhv1): add CLI runner for TASK-016 covariance experiment`

### Slice 4 — Generador de Reporte Verbatim (`reports/task_016_cov_subspace_report.md`)
- Archivos: `tools/cov_exp_v1_report.py`, `tools/test_cov_exp_v1_report.py` (`>= 8` tests), `reports/task_016_cov_subspace_report.md`.
- Generar el reporte copiando literales exactos desde `/tmp/task_016_cov_exp/*.json` (fail-closed ante cualquier clave faltante) con estas 8 secciones obligatorias:
  - **§0 Resumen Ejecutivo y Ganancia vs. Coseno Simple**: tabla maestra `baseline_cosine` vs `diag_v4` vs `cov_oneclass` vs `cov_lda` en `python`, `receta`, `derecho` (`full_only` y `clauses`), reportando tanto **Full 800** como **Topic-Only (excl. jailbreak)**, con `F1`, `ΔF1 vs Cosine (CI95)`, `ROC-AUC`, `ΔAUC vs Cosine`, `FRR`, `FAR`, `OOD FAR`, `Cross-Topic OOD FAR`, `Near-OOD FAR`, `code_snippet FRR` y `latency p50/p99 µs`.
  - **§1 Phase-0, Auditoría de Disco y Verificación Read-Only de `data/sf-lancedb/`**.
  - **§2 Auditoría de Corpus Chicos (`50 × 3`) y Holdout (`800 × 3`)**: distribución por registro, exclusión `topic != "law"` en `derecho` y `0` leakage (exacto / NFKC / Jaccard `0.85`).
  - **§3 Curva de Volumen `N_cal ∈ {10, 25, 50}`** (`mean ± std` entre seeds por modelo y tópico).
  - **§4 Diagnóstico por Dimensión (Pesos, Varianza y Rango Efectivo)**: $\rho_{\text{OAS}}$ por tópico, top-20 dimensiones por `|dim_weights|` y `dim_variance`, y solapamiento de top-64 dimensiones entre `python`, `receta` y `derecho`.
  - **§5 Forense de Subtipos y Errores**: `code_snippet`, `short_question`, `near_ood_neighbor`, matriz de confusión cruzada `python ↔ receta ↔ derecho` y `prompt_injection_jailbreak` aislado.
  - **§6 Certificación de Contrato `3hm-signal-lab`**: salida literal de `verify_signal_lab_contract` sobre `data/experiments/cov_exp_v1/` + comando exacto de `SF_DATA_DIR` para abrirlo en `3hm-signal-lab`.
  - **§7 Veredicto Honesto y Siguiente Paso**: si la covarianza regularizada supera de forma estadísticamente sólida (CI95 > 0) a coseno simple y a `diag_v4`, y recomendación objetiva para el siguiente hito (ampliación de tópicos vs. capa de jailbreak vs. port a Rust).
- Commit Slice 4: `chore(fhv1): publish TASK-016 covariance subspace and 800-prompt report`

### Slice 5 — Limpieza, Gates Completos, Notificación y Approval Gate (HALT)
1. Borrar `/tmp/task_016_cov_exp/` por completo y registrar `df -h` / `df -k` (`>= 3,145,728` KiB). Mantener `data/experiments/cov_exp_v1/` intacto en disco para que el usuario lo abra en `3hm-signal-lab`.
2. Correr todos los gates y registrar salida verbatim en el bundle untracked `audit_task016_bundle.md`:
   - Todas las suites `tools/test_*.py` vía `UV_CACHE_DIR=/Users/hbauzan/.cache/uv uv run --offline --script` (100% verde).
   - `CARGO_TARGET_DIR=/Users/hbauzan/treepwood/3hm-dimentional-fw/target cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (`173/173`).
   - `pnpm --dir frontend lint` y `pnpm --dir frontend test` (`70/70`).
   - `git diff --name-only a9525d2149ba52b041f85a0b27b2b68d370f2184..HEAD -- crates/ frontend/ Cargo.toml manifest.json frontend/package.json architecture_spec.md CHANGELOG.md` vacío; versión `0.2.1`.
   - `data/sf-lancedb/`: `19/19` SHA-256 `DIFF_IDENTICAL=0` + `HASH_CHANGED_AFTER_COUNT=0` + conteos `66 / 4 / 149458 / 24 / 164939`.
   - `data/experiments/cov_exp_v1/`: `verify_signal_lab_contract` = `PASS`.
   - `PORTS_8080_8088_CLOSED`.
   - Auditoría de autoría (`hbauzan` exclusivo, `0` trailers `Co-authored-by:`) y `0` menciones prohibidas de marcas/asistentes externos en todas las líneas añadidas.
3. Actualizar `TASKS.md` a `status: "DONE"` (marcando todos los slices `[x]`), ejecutar `/Users/hbauzan/treepwood/fabrica_de_software/agent.sh validate --task-file TASKS.md`, commitear `TASKS.md` (o incluirlo en Slice 4/5) y disparar `agent.sh notify --task-file TASKS.md`.
4. Escribir `audit_task016_bundle.md` (untracked) **después** del último commit.
5. **STOP (Approval Gate)**: reportar resumen ejecutivo + rutas exactas de `reports/task_016_cov_subspace_report.md` y `data/experiments/cov_exp_v1/`, y esperar el `"OK"` explícito del usuario antes de cualquier `git push` o `git merge`.

---

## 5. Definition of Done (Checklist Falsable)

- [ ] `3` corpus chicos curados desde cero (`50` docs estratificados en 5 registros para `python`, `receta`, `derecho`) con `0` leakage.
- [ ] `3` benchmarks holdout dobles (`800` prompts c/u = `2,400` total) en `data/experiments/cov_exp_v1/fhv1_benchmarks/` con `0` leakage y exclusión de `topic == "law"` en el contraste `1B` de `derecho`.
- [ ] `4` modelos evaluados honestamente con 5-fold cal OOF (`cov_lda`, `baseline_cosine`, `diag_v4`, `cov_oneclass`), curva `N_cal ∈ {10, 25, 50}`, bootstrap `1,000` pareado vs. coseno simple, latencia CPU `p50/p99 µs` y atribución exacta por dimensión (`sum(dim_contributions) == score`).
- [ ] `data/experiments/cov_exp_v1/` pasa el 100% de las invariantes del contrato `3hm-signal-lab` (verificado automáticamente) y deja `data/sf-lancedb/` 100% intacto (`19/19` SHA-256 idénticos).
- [ ] `reports/task_016_cov_subspace_report.md` generado 100% desde literales JSON y listo para revisión.
- [ ] `100%` tests verdes (Python + Rust `173/173` + Frontend `70/70`), `/tmp/task_016_cov_exp/` limpio, `PORTS_8080_8088_CLOSED`, `agent.sh validate` + `notify` OK, y detenido en Approval Gate.

