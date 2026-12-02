# Spec: Unificación de los scripts de captioning en un solo pipeline

> **Estado: ARCHIVADO — fuera de alcance.** El usuario decidió que todo el trabajo vaya
> dentro de `diffuser_caption.py`, sin crear `caption_pipeline.py`. Ver `SPEC_CONTEXTO_AMPLIADO.md`.

## 1. Objetivo

Reemplazar los 4 scripts duplicados (`diffuser_caption.py`, `diffuser_caption-full.py`,
`diffuser_caption_t.py`, `diffuser_caption_old_julio.py`) por **un solo pipeline configurable**
que funcione **de punta a punta sin errores** para el caso de uso principal (batch sobre una
carpeta) y conserve la capacidad de corrida única de prueba.

Prioridad declarada por el usuario: **que el batch funcione bien de punta a punta**.

Ampliación pedida por el usuario (2026-11-23): **más contexto para el modelo** → few-shot de
5 imágenes + 5 JSON (ya existente, se parametriza) **+ un PDF con la explicación del proceso
de laboratorio**, ingresado como páginas renderizadas a imagen (§5.8). Primero sobre
`diffuser_caption.py`; después heredado por el pipeline unificado.

## 2. Decisiones ya tomadas con el usuario

| Tema | Decisión |
|---|---|
| Alcance | **Unificar los 4 scripts en un solo pipeline** (no parches puntuales, no soft tagging, no EDA en esta spec). |
| Prioridad | Que el **batch** corra de punta a punta: sin errores, `.txt` correctos, rutas portables. |
| Taxonomía canónica | **Aún no definida.** El pipeline debe funcionar con *cualquiera* de las taxonomías existentes (ver §13.1). |
| Motor | VLM actual (Qwen2.5-VL en vLLM local, u OpenRouter). No se toca el stack de Stable Diffusion. |
| Scripts viejos | Se conservan como referencia histórica **hasta** que el pipeline unificado pase los criterios de aceptación; recién ahí se decide si se borran (§13.3). |
| Contexto adicional del modelo | **Few-shot de 5 imágenes + 5 JSON** (ya existe en `diffuser_caption.py`, se conserva y parametriza) **+ un PDF** con la explicación del proceso de laboratorio, ingresado como **páginas renderizadas a imagen** (§5.8). |
| Dónde se aplica primero | **`diffuser_caption.py` (batch)**; la funcionalidad queda diseñada para heredarse por `caption_pipeline.py`. |
| PDF | **Todavía no existe el archivo**; la ruta debe ser configurable (CLI/env) y el pipeline debe funcionar igual sin él (§5.8.4). |

## 3. Fuera de alcance

- Soft tagging / score continuo (ver `SPEC_SOFT_TAGGING.md`).
- EDA, métricas y evaluación de calidad de tags (ya explorado en `check_vlm_tags.ipynb`).
- Modificar el contenido de `taxonomia*.json` (salvo decisión explícita posterior).
- Crear/arreglar datasets, carpetas `ejemplos_few_shot/` o imágenes fuera de `tags-test/`.
- Entrenamiento de modelos, Stable Diffusion, LoRA, ControlNet, VAE.
- Construir app de anotación.

## 4. Estado actual (code review)

### 4.1 Qué hace cada script hoy

| Script | Modo | Entrada | Salida | Backend | Notas |
|---|---|---|---|---|---|
| `diffuser_caption.py` | batch async (semáforo 20) | carpeta plana, rutas al CWD | `.json` + `.txt` por imagen en carpeta única | vLLM `:9989`, `model='local_model'`, `guided_json`, temp 0.0, seed 42 | few-shot de 5 ejemplos; `tqdm` opcional |
| `diffuser_caption-full.py` | batch async + `argparse` | carpeta **recursiva** (`rglob`) | replica estructura de subcarpetas en la salida | vLLM `:8000`, `model=Qwen/...`, `guided_json` | `--input --output --examples --schema` |
| `diffuser_caption_t.py` | síncrono, 1 imagen, N repeticiones + `Counter` | `LLM_IMAGE` o `cell.png` | imprime variantes por consola | vLLM u **OpenRouter** (env `LLM_BACKEND`), `response_format json_schema strict` | rutas ancladas a `BASE_DIR`; controla thinking |
| `diffuser_caption_old_julio.py` | histórico | `cell.png` | solo imprime | vLLM `:9989` | prompt en español, sin guardar nada |

### 4.2 Inconsistencias y bugs a resolver en la unificación

1. **`armar_caption_mecanico()` de `diffuser_caption.py` y `-full` lee campos inexistentes**
   (`organism_and_tissue`, `mitosis_state`, `stain_type`, `fov_type`, `focus_quality`) en
   cualquier taxonomía actual → **el `.txt` sale vacío**. Es el bug que más afecta al "de punta a punta".
2. **`diffuser_caption_t.py` carga `taxonomia.json` pero su prompt pide campos de
   `taxonomia_t.json`** (`mitosis_state`, `stain_color`, `crop_framing`, `sharpness`,
   `artifacts`) → con `strict: True` el schema manda y el prompt contradice lo validado.
3. **`diffuser_caption-full.py` apunta a `schema_celula.json`, que no existe** en la carpeta.
4. **Rutas relativas al CWD** en `diffuser_caption.py` / `-full` (`../datasets/...`,
   `ejemplos_few_shot/`, `taxonomia.json`) → fallan si se ejecutan desde otro directorio.
   `diffuser_caption_t.py` ya lo resuelve con `BASE_DIR`; hay que unificar esa convención.
5. **Configuración hardcodeada y divergente**: puertos (`9989` vs `8000`), nombres de modelo
   (`local_model` vs `Qwen/...`), `TAMANO_BATCH`, carpetas.
6. **`ejemplos_few_shot/` y `cell*.png` no están versionados** → el pipeline debe validar su
   existencia con mensaje claro y no fallar con un `FileNotFoundError` críptico.
7. **Código duplicado** entre `caption` y `caption-full`: codificación base64, armado de
   mensajes few-shot, guardado, orquestación async.
8. **`diffuser_caption_old_julio.py`** tiene un `print(f"")` vacío al final y no guarda nada;
   su valor es solo histórico.
9. **Dependencias incompletas**: el proyecto declara solo `openai`; `tqdm` es opcional (bien),
   pero cualquier utilidad nueva (p. ej. `pytest` para tests) debe declararse en `pyproject.toml`.

## 5. Diseño propuesto

### 5.1 Forma: un entrypoint + un módulo de utilidades

| Archivo nuevo | Responsabilidad |
|---|---|
| `tags-test/caption_utils.py` | Funciones **reutilizables y sin I/O de red**: codificar imagen a base64, cargar/validar taxonomía, construir mensajes few-shot, armar el caption string desde *cualquier* taxonomía, guardar salidas (`json`/`txt`), recolectar imágenes (planas o recursivas), validaciones de entrada. |
| `tags-test/caption_pipeline.py` | **Único ejecutable**: CLI (`argparse`), configuración por env/flags, cliente (vLLM u OpenRouter), modo batch async con semáforo **y** modo single-image, `main()` + bloque `if __name__ == "__main__":`. |

> Alternativa aceptable si el usuario prefiere: un solo archivo `caption_pipeline.py`
> autosuficiente (sin `caption_utils.py`). Ver §13.4.

Los 4 scripts actuales **no se modifican** en esta fase (solo se dejan de usar).

### 5.2 Configuración (CLI + variables de entorno)

Sin valores mágicos; todo con default razonable y rutas resueltas contra `BASE_DIR`
directorio del script, nunca contra el CWD.

```
uv run python caption_pipeline.py \
  --modo batch|single \
  --carpeta-entrada <dir> \
  --salida <dir> \
  --taxonomia <json> \
  --few-shot <dir> \
  --backend vllm|openrouter \
  --modelo <id> \
  --batch-size 20 \
  --temperature 0.0 \
  --seed 42 \
  --imagen <ruta>          # solo modo single
  --n-corridas 1           # solo modo single
  --reasoning on|off
```

- Equivalencia con las env actuales: `LLM_BACKEND`, `LLM_MODEL`, `LLM_N_RUNS`,
  `LLM_REASONING`, `LLM_IMAGE`, `OPENROUTER_API_KEY`. Los flags tienen prioridad sobre env.
- Defaults que replican el comportamiento **productivo actual**: batch, vLLM `:9989`,
  `temperature=0.0`, `seed=42`, `guided_json`/`response_format`, `batch-size=20`.
- `--output-estructura replica|plano`: por defecto **replica** la estructura de subcarpetas
  de la entrada (útil porque el nombre de la carpeta suele ser la etiqueta de clase);
  `plano` conserva el comportamiento de `diffuser_caption.py`.

### 5.3 Caption string robusto (arregla el bug #1)

`armar_caption_mecanico()` pasa a ser **genérica**: recorre el JSON devuelto y concatena los
valores escalares (strings no vacíos que no sean `"none"`/`"indeterminate"`/`"undetermined"`,
booleans convertidos a string, listas unidas), en orden determinista (orden de aparición en el
esquema, no del diccionario). Si un campo no existe, simplemente no se emite.

- Debe producir un `.txt` **no vacío** para `taxonomia.json`, `taxonomia_t.json` y
  `taxonomia_old_julio.json` sin ramas especiales por taxonomía.
- Opcional `--caption-campos a,b,c` para restringir a una jerarquía explícita cuando el
  usuario la defina (§13.1).

### 5.4 Prompt coherente con la taxonomía

- El prompt de usuario se **genera a partir de la taxonomía cargada** (descripciones de los
  campos y enums) en lugar de estar escrito a mano para un esquema distinto. Así desaparece
  la inconsistencia #2 sin depender de qué taxonomía se elija.
- Se conserva el estilo actual: pedir primero `reasoning` si el esquema lo incluye, luego los
  campos coherentes con ese razonamiento.
- Se mantiene el *system prompt* en inglés (convención vigente en el código).

### 5.5 Modo batch (caso de uso prioritario)

1. Validar: carpeta de entrada existe y contiene ≥1 imagen; taxonomía existe y es JSON Schema
   válido (`type: object`); carpeta few-shot existe con ≥1 par imagen+json; carpeta de salida
   se crea si no existe.
2. Cargar taxonomía → mensajes few-shot (una sola vez).
3. Recolectar imágenes (`rglob` si `--output-estructura replica`, `iterdir` si `plano`),
   ordenadas de forma determinista.
4. Ejecutar con `asyncio.Semaphore(batch-size)` + `asyncio.gather` (con `tqdm` si está
   instalado, como hoy).
5. Por imagen: respuesta → `json.loads` → guardar `.json` y `.txt` en la carpeta destino.
6. **Errores por imagen no abortan el batch**: se acumulan y se imprime resumen
   `éxito/total` + lista de fallos con su causa. Código de salida ≠0 si hubo fallos.
7. Reintentos acotados (default 2) por muestra ante JSON inválido o error transitorio de red.

### 5.6 Modo single (lo que hoy es `diffuser_caption_t.py`)

- Misma imagen, N corridas (`--n-corridas`), agrega resultados a un `Counter` y reporta
  cuántas variantes distintas generó (la mecánica de variabilidad actual, que necesita el
  soft tagging después). Imprime las variantes ordenadas por frecuencia.
- Soporta ambos backends, incluida la lógica OpenRouter actual
  (`provider.require_parameters`, control de reasoning, `max_tokens`).

### 5.7 Salidas

- `<destino>/<nombre>.json` — taxonomía completa, `indent=2`, `ensure_ascii=False`, utf-8.
- `<destino>/<nombre>.txt` — caption string, utf-8, **no vacío**.
- `resumen_run.json` en la carpeta de salida raíz: parámetros de la corrida (modo, backend,
  modelo, taxonomía, rutas, temperatura, seed, batch-size, fecha, éxitos/errores) → trazabilidad.

### 5.8 Contexto ampliado: few-shot (5 img + 5 JSON) + PDF de proceso de laboratorio

Objetivo declarado por el usuario: darle **más contexto al modelo** para mejorar las respuestas
de captioning.

#### 5.8.1 Few-shot multi-imagen (ya existente, se conserva)

`diffuser_caption.py` ya construye el contexto de 5 imágenes + 5 JSON:
`construir_mensajes_few_shot()` genera un par de turnos `user`/`assistant` por ejemplo
(imagen de referencia → JSON esperado) antes de la imagen objetivo. **Se mantiene igual**, con
estos ajustes:

- `--few-shot <dir>` parametriza la carpeta (hoy es el global `ejemplos_few_shot`).
- `--n-few-shot <int>` permite acotar la cantidad de ejemplos usados (default: todos los
  disponibles, esperados 5).
- Validación explícita: carpeta ausente o sin pares imagen+json → error claro (los ejemplos
  no están versionados en el repo).

#### 5.8.2 PDF como páginas renderizadas a imagen (decisión del usuario)

El PDF de explicación del proceso de laboratorio entra al contexto **renderizando cada página
a imagen** (se conservan figuras, diagramas y notas manuscritas, a diferencia de extraer texto).

Diseño:

1. **Configuración** (CLI/env, sin valores mágicos):
   - `--proceso-pdf <ruta>` (o `LLM_PROCESO_PDF`): ruta al PDF. **Opcional.**
   - `--proceso-dpi <int>`: DPI de render (default `150`; balance entre legibilidad y tokens).
   - `--proceso-max-paginas <int>`: tope de páginas (default `10`) para acotar costo.
   - `--proceso-posicion <inicio|fin>`: dónde insertar el bloque en la conversación
     (default `inicio`: primero el contexto de proceso, después el few-shot, luego la imagen
     objetivo).
2. **Render**: convertir cada página a PNG en memoria (sin escribir archivos temporales
   persistentes) y codificar a base64, reutilizando `codificar_imagen()`.
3. **Mensajes**: un turno `user` por página con texto del tipo
   `"Laboratory process reference, page N/M: this is the protocol used to prepare the
   Allium cepa root-tip slides."` + `image_url`. Opcionalmente un turno `assistant` de
   confirmación (`"Understood. I will use this process context when annotating."`) para que
   el modelo "comprometa" el contexto; se evalúa en la fase de smoke test (§13.6).
4. **Se renderiza una sola vez por corrida** (no por imagen objetivo): el bloque de contexto
   es idéntico para todo el batch y se comparte entre todas las peticiones, igual que hoy el
   historial few-shot.
5. **Validaciones**:
   - Ruta no configurada → se omite el bloque silenciosamente (con aviso `[i] sin PDF de
     proceso`), el pipeline funciona igual.
   - Ruta configurada pero el archivo no existe / no es un PDF legible / 0 páginas →
     **error temprano** con la ruta absoluta intentada (no un fallo por imagen en el batch).
   - Motor de render ausente (ver §5.8.5) → mensaje con el comando de instalación.

#### 5.8.3 Orden final de los mensajes

```
system  : rol de experto + instrucciones de salida estricta
user    : página 1 del PDF de proceso      ┐
assistant: confirmación (opcional, §13.6)   │ bloque "proceso" (si --proceso-pdf)
...                                         ┘
user    : ejemplo few-shot 1 (imagen)      ┐
assistant: JSON de ejemplo 1               │ bloque few-shot (5 pares)
...                                         ┘
user    : imagen objetivo + instrucción final
```

#### 5.8.4 Regla de compatibilidad

Todo el bloque de proceso es **opt-in**: sin `--proceso-pdf` el comportamiento es idéntico al
de `diffuser_caption.py` actual. Esto permite validar el pipeline primero y activar el PDF
recién cuando el archivo exista.

#### 5.8.5 Dependencia de render

Se propone **`pymupdf`** (licencia AGPL / paquete `PyMuPDF`): renderiza sin dependencias
externas del sistema (a diferencia de `pdf2image`, que requiere Poppler instalado) y está
maduro. Alternativa si no querés AGPL: extraer texto con `pypdf` (pierde figuras) — ver §13.6.
Se agrega a `pyproject.toml` como dependencia del proyecto.

#### 5.8.6 Costo y riesgo

- Cada página a 150 DPI ≈ una imagen de ~1000×1400 px → consume tokens de entrada en
  **todas** las peticiones del batch. Mitigaciones: `--proceso-max-paginas`, DPI configurable,
  y el hecho de que vLLM local no tiene costo monetario (solo tiempo).
- Riesgo: si el PDF es largo o de baja calidad de escaneo, el render puede introducir ruido.
  El tope de páginas y el smoke test sobre un lote pequeño (§10 Fase 3) lo cubren.

## 6. Archivos a crear / modificar

### Nuevos (tras el OK)

| Archivo | Responsabilidad |
|---|---|
| `tags-test/caption_utils.py` | Utilidades puras compartidas (§5.1): incluye render de PDF a páginas base64 (§5.8.2). |
| `tags-test/caption_pipeline.py` | Entry point único con CLI (§5.2–5.7), con bloque de contexto PDF (§5.8). |
| `tags-test/tests/test_caption_utils.py` | Tests sin red: caption string con las 3 taxonomías, recolección de imágenes, validaciones, parseo/rutas del PDF. |
| `tags-test/SPEC_PIPELINE_UNIFICADO.md` | Este documento (ya creado). |

### Modificados (tras el OK)

| Archivo | Cambio |
|---|---|
| `tags-test/diffuser_caption.py` | **Primera aplicación** (pedido del usuario): soporte de contexto ampliado — few-shot parametrizado (`--n-few-shot` / var de entorno) + bloque PDF de proceso renderizado a páginas (§5.8), con la ruta configurable y comportamiento idéntico al actual cuando no hay PDF. Cambio quirúrgico, respetando las ediciones en curso del usuario. |
| `tags-test/pyproject.toml` | Agregar `pymupdf` (render del PDF), `pytest` como dependencia dev; descripción real del proyecto. |
| `tags-test/CONTEXTO_PROYECTO.md` | Documentar el contexto ampliado (few-shot + PDF), el pipeline unificado y el estado de los scripts antiguos (actualizar en cada fase). |
| `tags-test/README.md` (opcional) | Cómo levantar vLLM y correr el pipeline. Solo si el usuario lo pide. |

### No se tocan

- `taxonomia*.json`, `taxonomia_t.json`, `taxonomia_old_julio.json`.
- `diffuser_caption_t.py`, `diffuser_caption-full.py`, `diffuser_caption_old_julio.py`
  (se conservan como referencia hasta la decisión de §13.3; `diffuser_caption.py` sí se
  modifica por ser el batch productivo, ver arriba).
- `check_vlm_tags.ipynb`, `SPEC_SOFT_TAGGING.md`, `tareas.md`.
- Cualquier cosa fuera de `tags-test/`.

## 7. Ejemplos de uso

```bash
# Batch (caso principal) con contexto ampliado
uv run python caption_pipeline.py \
  --modo batch \
  --carpeta-entrada ../datasets/crops/vae_256/test \
  --salida salida_caption \
  --taxonomia taxonomia.json \
  --few-shot ejemplos_few_shot --n-few-shot 5 \
  --proceso-pdf proceso_laboratorio.pdf --proceso-dpi 150 --proceso-max-paginas 10 \
  --batch-size 20

# Single con N corridas para medir variabilidad
uv run python caption_pipeline.py \
  --modo single --imagen cell.png --n-corridas 9 \
  --backend vllm --taxonomia taxonomia_t.json

# OpenRouter
$env:LLM_BACKEND="openrouter"; $env:OPENROUTER_API_KEY="sk-or-..."
uv run python caption_pipeline.py --modo single --imagen cell.png
```

Equivalente en `diffuser_caption.py` (tras la modificación): la carpeta few-shot y el PDF se
configuran por variables de entorno `CAPTION_FEW_SHOT`, `CAPTION_N_FEW_SHOT`,
`CAPTION_PROCESO_PDF`, `CAPTION_PROCESO_DPI`, `CAPTION_PROCESO_MAX_PAGINAS` (el script no
tiene CLI hoy; si preferís flags, se agrega `argparse` — §13.7).

## 8. Validaciones y manejo de errores

- Todo path resuelto contra `BASE_DIR`; mensaje de error muestra la ruta absoluta intentada.
- Taxonomía: archivo ausente, JSON inválido o sin `type: object` → error claro y exit(1).
- Few-shot: carpeta ausente o sin pares imagen+json válidos → error indicando qué falta
  (los ejemplos no están versionados: este caso es probable).
- PDF de proceso: si `--proceso-pdf` está configurado → debe existir, ser legible y tener
  ≥1 página; si no, error temprano con la ruta absoluta. Si **no** está configurado → aviso y
  continúa sin él (§5.8.4).
- Motor de render del PDF ausente → mensaje con el comando de instalación (`uv add pymupdf`).
- Servidor vLLM caído → mensaje con la URL y un recordatorio de cómo levantarlo.
- Respuesta no parseable → reintento acotado; si persiste → la imagen se marca como error
  y el batch continúa.
- Secretos solo por variables de entorno (nunca en el código ni en archivos versionados).
- Todas las salidas con `encoding="utf-8"` explícito.

## 9. Tests (sin red)

- `armar_caption_mecanico` con las 3 taxonomías → string no vacío, sin campos `none`/
  `indeterminate`, orden estable.
- Caption con campos faltantes/extra → no falla, no emite basura.
- Recolectar imágenes: carpeta plana, recursiva, sin imágenes, extensiones mezcladas.
- Validaciones: taxonomía inexistente, few-shot vacío, carpeta entrada inexistente.
- PDF: ruta inexistente/corrupta → error claro; PDF válido → N páginas renderizadas a base64
  no vacío; sin PDF configurado → bloque ausente (comportamiento original intacto).
- Orden de los mensajes: con PDF + few-shot, la secuencia de roles/turnos es la de §5.8.3.
- (Opcional) parseo de una respuesta simulada del modelo → guardado correcto de `.json`/`.txt`.

## 10. Fases de implementación (tras el OK)

1. **Fase 0 — decisiones abiertas** (§13).
2. **Fase 1 — utilidades puras**: `caption_utils.py` + tests (caption genérico, rutas,
   validación, render del PDF).
3. **Fase 2 — contexto ampliado en `diffuser_caption.py`** (pedido prioritario): few-shot
   parametrizado + bloque PDF, con smoke test de humo sin red (construcción de mensajes).
4. **Fase 3 — pipeline**: `caption_pipeline.py` con CLI, modo batch y modo single.
5. **Fase 4 — smoke test real**: corrida sobre un lote pequeño contra vLLM levantado, con y
   sin `--proceso-pdf`; verificar `.json`/`.txt` completos y `resumen_run.json`.
6. **Fase 5 — documentación**: actualizar `CONTEXTO_PROYECTO.md` (y README si corresponde).

Cada fase termina con `CONTEXTO_PROYECTO.md` actualizado.

## 11. Criterios de aceptación

- [ ] `uv run python caption_pipeline.py --help` funciona sin servidor ni imágenes.
- [ ] **Batch real sobre ≥20 imágenes**: termina sin excepciones, resumen
      `éxito/total` correcto, y **todo `.txt` no vacío**.
- [ ] Funciona ejecutado desde **otro directorio** (rutas ancladas al script).
- [ ] El contexto de la petición incluye **5 imágenes + 5 JSON** de referencia (few-shot).
- [ ] Con `--proceso-pdf`, las páginas renderizadas aparecen como mensajes de imagen en el
      historial, **una sola vez** para todo el batch; sin PDF, el historial es idéntico al actual.
- [ ] Modo single con `--n-corridas 9` reporta variantes como hace hoy `diffuser_caption_t.py`.
- [ ] Ambos backends (`vllm`, `openrouter`) seleccionables por CLI/env.
- [ ] `uv run pytest` pasa sin red.
- [ ] Sin secretos en el repo, sin valores mágicos sin default, `snake_case`, docstrings,
      salidas utf-8.
- [ ] `CONTEXTO_PROYECTO.md` refleja el estado real del código.

## 12. Riesgos

- **Few-shot no disponible** (`ejemplos_few_shot/` no versionado) → el pipeline debe fallar
  temprano y con mensaje accionable; evaluar si el modo batch debe permitir `--few-shot` vacío
  (zero-shot) como alternativa. Ver §13.5.
- **El caption genérico puede no ser el formato que quieras para entrenar** → por eso el
  `--caption-campos` explícito queda como opción (§5.3).
- **Comportamiento sutil distinto** entre `guided_json` (vLLM) y `response_format` strict
  (OpenRouter): mantener ambas ramas como hoy.
- **Costo de mantener 4 scripts** mientras se valida el nuevo → se congelan, no se corrigen
  en paralelo.
- **PDF renderizado infla las entradas** de todas las peticiones del batch → tope de páginas,
  DPI configurable y smoke test con lote pequeño antes de la corrida completa (§5.8.6).
- **El contexto extra puede empeorar (no solo mejorar) las respuestas** si el PDF es ambiguo o
  no está relacionado con los recortes de núcleo → comparar un lote pequeño con y sin PDF
  antes de adoptarlo en producción.

## 13. Decisiones abiertas (necesito tu OK)

1. **Taxonomía canónica**: aún sin definir. La spec está diseñada para funcionar con las tres.
   ¿Arrancamos con `taxonomia.json` (la del batch actual) para validar el pipeline, y decidimos
   la canónica después con el EDA?
2. **¿Se borran los 4 `diffuser_caption*.py` al final o quedan archivados** (p. ej. en una
   subcarpeta `legacy/`)? Recomendado: moverlos a `legacy/` en la fase 5, no borrarlos.
3. **¿Creo `caption_utils.py` aparte o un `caption_pipeline.py` autosuficiente?**
   Recomendado: dos archivos (más testeable), pero uno solo es válido si preferís simplicidad.
4. **¿Modo zero-shot permitido si no hay carpeta few-shot?** Recomendado: sí, con aviso claro.
5. **Formato del `.txt`**: ¿el caption string genérico de §5.3 está bien, o necesitás una
   jerarquía/prefijos fijos? Si hace falta, definila y la implemento.
6. **Turno de confirmación del PDF** (§5.8.2 punto 3): ¿inserto un turno `assistant` de
   confirmación después de las páginas del PDF, o solo el turno `user` con las imágenes?
   Recomendado: empezar con el turno `assistant` (el modelo "compromete" el contexto) y
   evaluarlo en el smoke test.
7. **Configuración en `diffuser_caption.py`**: ¿variables de entorno (como hoy) o le agrego
   `argparse` con flags? Recomendado: env, para no cambiar la forma de invocación existente.
8. **Carpeta y nombre del PDF**: cuando lo tengas, pasame la ruta; mientras tanto queda
   configurable y el pipeline corre sin él.
