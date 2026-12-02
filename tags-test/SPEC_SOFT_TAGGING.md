# Spec: Soft tagging del estado mitótico (score continuo 0.0–1.0) + comparación con anotaciones humanas

> **Estado: BORRADOR — pendiente de OK.** No se ejecuta ningún cambio de código hasta aprobación explícita.
> Fecha: 2026-11-16. Este documento es la única pieza nueva hasta que se apruebe.

## 1. Objetivo

Reemplazar el tag fijo (string de enum) de estado mitótico generado por el captioner VLM por un
**score continuo en punto flotante `0.0` → `1.0`**, donde:

- `0.0` = **interfase**
- `1.0` = **telofase**
- valores intermedios = prophase (~0.25), metaphase (~0.5), anaphase (~0.75) y, sobre todo,
  **estados intermedios/inciertos** (células en transición o ambiguas).

Luego, **comparar esa clasificación difusa (soft) contra anotaciones humanas existentes** en las que
cada anotador ubicó la célula en un slider, usando **correlación de Pearson y Spearman**
(global y por anotador).

## 2. Decisiones ya tomadas con el usuario

| Tema | Decisión |
|---|---|
| Motor ("el diffuser") | El **VLM captioner actual** (Qwen2.5-VL servido en vLLM, scripts `diffuser_caption*.py`). *No* se toca el stack de Stable Diffusion (LoRA/ControlNet/VAE). |
| Origen del float | **Muestreo → distribución suave**: mantener el enum discreto en el schema, muestrear N veces con `temperature > 0`, histogramar las etapas y promediar a un score continuo (+ incertidumbre gratis). |
| Anotación humana | **Solo importar anotaciones existentes** (CSV). *No* se construye herramienta de anotación. |
| Métricas de comparación | **Correlación de Pearson y Spearman** (las únicas requeridas). Otras métricas (MAE, ICC, Bland-Altman, entropía vs desacuerdo) quedan fuera de alcance por ahora. |

## 3. Fuera de alcance

- Entrenamiento o inferencia de Stable Diffusion / LoRA / ControlNet / VAE.
- Construcción de una app con slider para anotadores (ya existen las anotaciones).
- Otras métricas de acuerdo más allá de Pearson/Spearman.
- Re-annotado o modificación de los datasets de imágenes.
- EDA de frecuencia de tags (ya contemplado en `tareas.md`, independiente).

## 4. Estado actual (code review)

Scripts en `tags-test/`:

- `diffuser_caption.py`: pipeline **batch asíncrono** con few-shot (`ejemplos_few_shot/`),
  `guided_json` con `taxonomia.json`, `temperature=0.0` y `seed=42` fijos, salida `.json` + `.txt`
  por imagen. Rutas relativas al CWD.
- `diffuser_caption_t.py`: script **síncrono single-image** con backend configurable
  (`vllm`/`openrouter`), mecánica ya existente de **`LLM_N_RUNS` repeticiones + `Counter`** para
  medir variabilidad → es la base natural del muestreo. Rutas relativas al archivo.
- `diffuser_caption_old_julio.py`: referencia histórica.
- Taxonomías: `taxonomia.json` (9 sub-etapas finas en `chromosome_and_nuclear_dynamics.detailed_mitotic_stage`),
  `taxonomia_t.json` (5 etapas canónicas en `mitotic_state`), `taxonomia_old_julio.json`.

### Inconsistencias detectadas (a resolver o consciously evitar en esta spec)

1. **`diffuser_caption_t.py` carga `taxonomia.json` pero su prompt pide campos de `taxonomia_t.json`**
   (`mitotic_state`, `stain_color`, `crop_framing`...). Con `strict: True` el schema manda, pero
   prompt y schema no coinciden → fricción/confusión del modelo.
2. **`armar_caption_mecanico()` de `diffuser_caption.py` lee campos que ya no existen** en
   `taxonomia.json` (`mitosis_state`, `stain_type`, `fov_type`, `focus_quality`,
   `organism_and_tissue`) → el caption "mecánico" sale vacío con la taxonomía actual.
3. **`temperature=0.0` + `seed=42`** en `diffuser_caption.py` hacen la salida (casi) determinista →
   incompatible con muestreo para distribución suave; hay que parametrizar.
4. Rutas relativas al CWD (`CARPETA_ENTRADA = "../datasets/..."`) — convención del proyecto pide
   no depender del CWD (`BASE_DIR`, como ya hace `diffuser_caption_t.py`).
5. `ejemplos_few_shot/` y `cell*.png` no están versionados en `tags-test/` (worktree limpio los
   muestra como borrados) → el pipeline debe validar su existencia con mensaje claro.

## 5. Diseño propuesto

### 5.1 Mapeo ordinal de etapas → posición en [0, 1]

**Por defecto: taxonomía de 5 etapas canónicas** (`mitotic_state` de `taxonomia_t.json`):

| Etapa | posición `x_k` |
|---|---|
| `interphase` | 0.00 |
| `prophase`   | 0.25 |
| `metaphase`  | 0.50 |
| `anaphase`   | 0.75 |
| `telophase`  | 1.00 |

Fórmula general: `x_k = k / (K - 1)` con `k` el índice en la lista ordenada de `K` etapas.

*Alternativa (solo si el usuario lo decide, ver §13):* usar las 9 sub-etapas de `taxonomia.json`
con un mapa ordinal explícito en configuración; obliga a resolver cómo ordenar
`disorganized_metaphase` y qué hacer con `undetermined` (ver §13, decisión abierta 1).

### 5.2 Inferencia: N muestras por imagen

Por cada imagen objetivo:

1. Construir los mensajes few-shot (igual que hoy, reutilizando utilidades).
2. Hacer **N peticiones** (default `N = 16`, configurable) con:
   - `temperature = 0.6` (default, configurable; *no* 0.0),
   - **sin** `seed` fijo (o semilla distinta por muestra) para obtener variabilidad real,
   - salida guiada por schema (`guided_json` / `response_format`) **manteniendo el enum discreto**,
     es decir: la red sigue generando *clases*, la suavización es post-hoc y estadísticamente honesta.
3. Concurrency controlada con `asyncio.Semaphore` (igual que `TAMANO_BATCH` actual) porque el costo
   total es `N × imágenes`.

> El modelo nunca inventa un número: **la capacidad de "generar clases intermedias" se explota
> muestreando la distribución de la red sobre las etapas discretas** y convirtiéndola en un score
> continuo. Esto además produce **incertidumbre** (std/entropía) como producto secundario.

### 5.3 Agregación (función pura, testeable)

Dados los conteos `c_k` de cada etapa y `N = Σ c_k` muestras válidas:

- `p_k = c_k / N`
- **`mitotic_stage_score` = `Σ p_k · x_k`** ∈ [0, 1]
- `mitotic_stage_std` = `sqrt(Σ p_k · (x_k − score)²)` → incertidumbre intra-muestreo
- `mitotic_stage_entropia` = `−Σ p_k · ln p_k / ln K` → entropía normalizada ∈ [0, 1]
- `etapa_mayoritaria` = `argmax p_k` (etapa "duro" clásica, para seguir comparando con el baseline)

Casos borde: `N = 0` → error; etapas no ordenadas (ej. `undetermined`) → se excluyen, se re-normaliza
sobre `n_validas` y se reporta el descarte.

### 5.4 Salida por imagen (JSON)

```json
{
  "imagen": "cell_0042.png",
  "n_muestras": 16,
  "n_validas": 16,
  "etapa_mayoritaria": "metaphase",
  "distribucion_etapas": {"interphase": 1, "prophase": 3, "metaphase": 8, "anaphase": 3, "telophase": 1},
  "mitotic_stage_score": 0.5313,
  "mitotic_stage_std": 0.1914,
  "mitotic_stage_entropia": 0.8431,
  "caption_suave": "Allium cepa root-tip nucleus, mitotic_stage_score:0.53, ..."
}
```

- El **caption "hard"** (string de etapa mayoritaria) se conserva opcionalmente junto al suave para
  no perder compatibilidad con el entrenamiento actual.
- El **caption suave** reemplaza el tag de etapa por `mitotic_stage_score:0.XX` (2 decimales).
- Nombres de campo en **inglés**, coherentes con la taxonomía (convención del proyecto).

### 5.5 Salida batch

- `salida_soft_tag/soft_tags.jsonl` — un objeto por imagen (detalle completo, para análisis).
- `salida_soft_tag/soft_tags.csv` — una fila por imagen: columnas planas
  (`imagen`, `mitotic_stage_score`, `mitotic_stage_std`, `mitotic_stage_entropia`,
  `etapa_mayoritaria`, `n_muestras`, ...), utf-8, para cruza con anotaciones humanas.
- `salida_soft_tag/<nombre>.json` / `.txt` por imagen (misma estructura que hoy).
- `salida_soft_tag/resumen_run.json` — parámetros de la corrida (N, temperature, taxonomía,
  carpeta entrada, fecha, conteo de éxitos/errores) → trazabilidad.

### 5.6 Comparación contra anotaciones humanas

**Entrada `anotaciones_humanas.csv` (formato canónico a definir con el usuario, ver §13 pregunta 2):**

| columna | tipo | requerida | nota |
|---|---|---|---|
| `imagen` | string | sí | id de imagen; se normaliza al `stem` del archivo |
| `score_humano` | float | sí | valor del slider |
| `anotador` | string | no | si existe → métricas por anotador además del global |

- Columnas y rango configurables por CLI (`--col-imagen`, `--col-score`, `--col-anotador`,
  `--score-min`, `--score-max`) para aceptar sliders en `0–1`, `0–100` o `1–5`
  y **normalizar a [0, 1]** con `(v − min) / (max − min)`.

**Proceso:**

1. Cargar `soft_tags.csv` + anotaciones humanas.
2. Match por `stem` (case-insensitive). Reportar **cobertura**: cuántas imágenes coinciden, cuántas
   sobran de cada lado (IDs sin match → aviso, no error).
3. Si hay varios anotadores: construir también el **promedio humano por imagen** para la métrica
   global, y calcular además la métrica **por cada anotador**.
4. Calcular **Pearson `r`** y **Spearman `rho`** (+ p-valor y `n`), con `scipy.stats`.

**Salida (`salida_soft_tag/comparacion/`):**

- `metricas.csv` — filas: `global_promedio_humano`, `anotador_<id>`, ...; columnas:
  `r_pearson`, `p_pearson`, `rho_spearman`, `p_spearman`, `n_imagenes`.
- `metricas.md` — tabla resumen legible.
- `scatter_modelo_vs_humano.png` — dispersión score modelo (x) vs score humano (y),
  con `y = x` y recta de regresión.
- Opcional (si es trivial): IC 95% por bootstrap de `r` y `rho` → marcado como *nice-to-have*.

## 6. Archivos a crear / modificar

### Nuevos ( tras el OK )

| Archivo | Responsabilidad |
|---|---|
| `tags-test/soft_tag_score.py` | Funciones **puras**: mapeo ordinal de etapas, agregación de conteos → score/std/entropía, armado del caption suave. |
| `tags-test/soft_tag_caption.py` | Entrypoint batch: N muestras por imagen → JSON/JSONL/CSV. Usa `asyncio` + semáforo. |
| `tags-test/human_score_comparison.py` | Importa CSV humanos + `soft_tags.csv` → Pearson/Spearman + scatter. |
| `tags-test/caption_utils.py` | Utilidades compartidas extraídas de `diffuser_caption.py` (codificación, few-shot, carga de esquema, guardado) — *solo si el usuario aprueba tocar `diffuser_caption.py` (§13 pregunta 4)*. |
| `tags-test/tests/test_soft_tag_score.py` | Tests de mapeo ordinal, agregación, casos borde. |
| `tags-test/tests/test_human_score_comparison.py` | Tests de normalización, match de IDs y correlaciones con datos sintéticos. |
| `tags-test/SPEC_SOFT_TAGGING.md` | Este documento (ya creado). |

### Modificados ( tras el OK )

| Archivo | Cambio |
|---|---|
| `tags-test/pyproject.toml` | Agregar `pandas`, `scipy`, `matplotlib` (+ `pytest` como dev). |
| `tags-test/diffuser_caption.py` | *(condicional)* importar utilidades de `caption_utils.py` — cambio mínimo, respetando las ediciones en curso del usuario. |
| `tags-test/CONTEXTO_PROYECTO.md` | Documentar los archivos nuevos, el método de soft tagging y las métricas (mantener actualizado con cada cambio). |

### No se tocan

- `taxonomia*.json` salvo decisión explícita del usuario.
- Cualquier cosa fuera de `tags-test/` (stack SD, datasets, `src/`, `scripts/`).

## 7. Configuración y CLI

Todo parametrizable, sin valores mágicos, rutas relativas al script (`BASE_DIR`), utf-8 explícito.

```bash
# 1) Generar soft tags (servidor vLLM activo en localhost:9989)
uv run python soft_tag_caption.py \
  --carpeta-entrada ../datasets/crops/vae_256/test/anaphase \
  --salida salida_soft_tag \
  --n-muestras 16 --temperature 0.6 \
  --taxonomia taxonomia_t.json --few-shot ejemplos_few_shot

# 2) Comparar contra anotaciones humanas
uv run python human_score_comparison.py \
  --soft-tags salida_soft_tag/soft_tags.csv \
  --anotaciones anotaciones_humanas.csv \
  --col-imagen imagen --col-score score_humano --col-anotador anotador \
  --score-min 0 --score-max 100 \
  --salida salida_soft_tag/comparacion
```

## 8. Validaciones y manejo de errores

- Existencia de: carpeta de entrada (con ≥1 imagen), taxonomía, carpeta few-shot, CSV de anotaciones.
- Servidor vLLM caído → mensaje claro con la URL y cómo levantarlo (reintentos acotados por muestra).
- Parseo de respuesta inválida → reintentar la muestra; si falla todo → imagen marcada como error,
  no aborta el batch (resumen final de éxitos/fallos).
- CSV humano: columnas requeridas ausentes → error con las columnas disponibles listadas;
  scores fuera de `[score-min, score-max]` → error indicando fila y valor.
- `n_imagenes_comparadas < 2` → no calcular correlaciones (aviso explícito).
- Salidas con `encoding="utf-8"`.

## 9. Tests (sin red, funciones puras)

- Mapeo ordinal: 5 etapas → `[0, 0.25, 0.5, 0.75, 1]`.
- Agregación: distribuciones conocidas → score/std/entropía esperados; `N=0` → error;
  `undetermined` excluido y re-normalizado.
- Caption suave: contiene `mitotic_stage_score:0.XX` y no el string de etapa.
- Normalización de rango: `0–100 → [0,1]`.
- Match de IDs: mayúsculas/sufijos/rutas → match correcto; IDs faltantes → reportados.
- Correlaciones con dataset sintético: modelo = humano + ruido pequeño → `r > 0.9`;
  modelo = 1 − humano → `rho ≈ −1`.

## 10. Fases de implementación ( tras el OK )

1. **Fase 0 — decisiones abiertas** (§13): taxonomía canónica, formato CSV humano, defaults N/temp, alcance del refactor.
2. **Fase 1 — núcleo puro**: `soft_tag_score.py` + tests.
3. **Fase 2 — pipeline de inferencia**: `soft_tag_caption.py` (+ `caption_utils.py` si aplica),
   corrida real contra vLLM sobre un lote pequeño como smoke test.
4. **Fase 3 — comparación**: `human_score_comparison.py` + tests + corrida con un CSV real de muestra.
5. **Fase 4 — documentación**: actualizar `CONTEXTO_PROYECTO.md` (y `README.md` si el usuario lo pide).

Cada fase termina con actualización de `CONTEXTO_PROYECTO.md`.

## 11. Criterios de aceptación

- [ ] `uv run python soft_tag_caption.py --help` funciona sin servidor ni imágenes.
- [ ] Corrida real produce `soft_tags.csv` con `mitotic_stage_score ∈ [0,1]` para cada imagen válida,
      más `std`, `entropía`, distribución y etapa mayoritaria.
- [ ] El caption suave reemplaza el tag string por `mitotic_stage_score:0.XX`.
- [ ] `human_score_comparison.py` genera `metricas.csv`/`metricas.md` con `r_pearson`,
      `rho_spearman`, p-valores y `n`, global y por anotador, + scatter PNG.
- [ ] Tests pasan con `uv run pytest` y no requieren red.
- [ ] Sin secretos, sin rutas dependientes del CWD, salidas utf-8, `snake_case` y docstrings.
- [ ] `CONTEXTO_PROYECTO.md` refleja el estado real del código.

## 12. Riesgos

- **Poca variabilidad** si la temperatura queda en 0 o el modelo es demasiado determinista →
  histograma de scores cuantizado (pocos valores posibles). Mitigación: temp > 0, sin seed fijo,
  N configurable, y verificar el histograma de scores en el smoke test.
- **Costo temporal**: N × más peticiones al servidor (controlado con semáforo; N=16 es ~16× más lento
  que el caption actual por imagen).
- **Sesgo del VLM** hacia etapas "fáciles" (pocos telofases) → el score se acumula en los extremos.
- **Sesgo de anclaje/centralidad de los humanos en el slider** → puede bajar la correlación aunque
  ambos "acierten"; conviene mirar el scatter antes de concluir.
- **Formato real del CSV humano desconocido** → puede requerir un adaptador adicional.

## 13. Decisiones abiertas (necesito tu OK)

1. **Taxonomía canónica para el score**: ¿las **5 etapas** (`mitotic_state`, recomendado) o las 9
   sub-etapas de `taxonomia.json`? Si son 9: ¿en qué posición va `disorganized_metaphase` y
   ¿`undetermined` se excluye?
2. **CSV real de anotaciones humanas**: ¿podés compartir una muestra? Necesito columnas, rango del
   slider (¿0–1, 0–100?), y si hay un solo anotador o varios por imagen.
3. **Defaults**: ¿`N = 16` muestras e `temperature = 0.6` te parecen bien? (más N = mejor estimación,
   pero más lento).
4. **Refactor**: ¿creo `caption_utils.py` importando desde `diffuser_caption.py` (toca ese archivo,
   que tenés modificado en el working tree) o preferís que `soft_tag_caption.py` quede **autosuficiente**
   sin tocar nada existente? *(recomendado: autosuficiente en la primera iteración)*.
5. **¿La taxonomía que usás hoy para el batch es `taxonomia.json` (9 sub-etapas) o la de 5 etapas?**
   (por la inconsistencia del punto 4.1: `diffuser_caption_t.py` pide campos que no están en el schema
   que carga).
