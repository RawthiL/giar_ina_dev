# Contexto del proyecto: captioning de células de *Allium cepa*

## Objetivo
Este proyecto contiene scripts de Python para realizar **captioning / etiquetado automático** de micrografías de núcleos de células de la punta de raíz de *Allium cepa* (cebolla), usando modelos de visión-lenguaje (VLM) con salida estructurada en JSON según una taxonomía definida (`taxonomia*.json`).

## Archivos principales inspeccionados
- `diffuser_caption.py`: pipeline **asíncrono por lotes** con *few-shot* (usa imágenes/JSON de referencia en `ejemplos_few_shot/` — **ya soporta multi-imagen: 5 pares imagen+JSON como contexto** antes de la imagen objetivo), pensado para conectarse a un servidor vLLM local y clasificar todas las imágenes de una carpeta de entrada, guardando un `.json` y un `.txt` por imagen. Es el script sobre el que se aplicará primero la ampliación de contexto con el PDF de proceso (pendiente de OK, ver spec).
- `diffuser_caption_t.py`: script **síncrono** para analizar una sola imagen, con soporte para dos *backends* (`vllm` local u `openrouter`) configurable mediante variables de entorno; permite repetir la inferencia varias veces para observar variabilidad/determinismo.
- `diffuser_caption_old_julio.py`: versión anterior (referencia histórica).
- `taxonomia.json`, `taxonomia_t.json`, `taxonomia_old_julio.json`: esquemas/taxonomías de salida.
- `tareas.md`: notas de tareas y criterios de ajuste de la taxonomía/EDA.
- `pyproject.toml`: metadatos del proyecto y dependencia principal (`openai`).
- `SPEC_SOFT_TAGGING.md`: **spec (borrador, pendiente de OK)** del trabajo de *soft tagging*: reemplazar el tag string de estado mitótico por un score continuo 0.0 (interfase) → 1.0 (telofase) obtenido por muestreo del VLM (distribución suave) y comparación con anotaciones humanas existentes vía slider (Pearson/Spearman). Inconsistencias detectadas del código actual, diseño, fases y decisiones abiertas.
- `SPEC_PIPELINE_UNIFICADO.md`: **ARCHIVADO** (propuesta de archivo nuevo `caption_pipeline.py` → **descartada por el usuario**; queda como registro de la idea de unificar los 4 scripts, no se ejecuta).
- `SPEC_CONTEXTO_AMPLIADO.md`: **spec vigente (borrador, pendiente de OK)** — ampliar el contexto del modelo **dentro de `diffuser_caption.py`**: conservar el few-shot actual (5 imágenes + 5 JSON) parametrizándolo, y agregar el **PDF del proceso de laboratorio ingresado como páginas renderizadas a imagen** (`pymupdf`, ruta configurable vía `CAPTION_PROCESO_PDF`, opcional; el PDF entra **solo como mensajes de entrada**, sin turno `assistant` de confirmación). Incluye orden de los mensajes, validaciones, fases y decisiones abiertas. Sin cambios de código hasta el OK.
- `check_vlm_tags.ipynb`: notebook de evaluación de los tags VLM sobre `datasets/crops/vae_256_vlm-tags` — matriz de confusión (ground truth = carpeta de fase vs `detailed_mitotic_stage`), versión *coarse* colapsando a 5 clases, métricas (accuracy, macro/weighted F1, precisión/recall/F1 por clase) y frecuencia de valores de cada campo descriptivo.
- `diffuser_caption-full.py`: variante del batch con `argparse` (`--input/--output/--examples/--schema`), entrada recursiva (`rglob`) que replica la estructura de subcarpetas en la salida; apunta a `schema_celula.json` (**no existe** en la carpeta) y a vLLM en `:8000`.

## Bugs/inconsistencias detectados en la revisión

1. ✅ **CORREGIDO (2026-11-23)** — `armar_caption_mecanico()` de `diffuser_caption.py` leía campos inexistentes en las taxonomías actuales (`organism_and_tissue`, `mitosis_state`, ...) → `.txt` vacío. Ahora es un aplanado genérico recursivo (`_recolectar_tags()`): sirve para cualquier taxonomía (plana o anidada), excluye `reasoning`, booleanos y valores `none`/`indeterminate`/`undetermined`, y evita repeticiones. Verificado contra `taxonomia_t.json` y `taxonomia.json`.
2. ✅ **CORREGIDO (2026-11-23)** — `diffuser_caption.py` usaba rutas relativas al CWD. Ahora todo se resuelve contra `BASE_DIR` (directorio del script) vía `resolver_ruta()`; corre desde cualquier directorio.
3. ✅ **CORREGIDO (2026-11-23)** — `main()` valida al inicio: taxonomía, carpeta few-shot y carpeta de entrada, con la ruta absoluta en el mensaje de error (antes fallaba con `FileNotFoundError` críptico o seguía sin validar).
4. ✅ **CORREGIDO (2026-11-23)** — el texto few-shot usaba `mitosis_state`, que no existe en `taxonomia.json` (etapa de referencia siempre "reference"). Ahora busca `mitosis_state` o `chromosome_and_nuclear_dynamics.detailed_mitotic_stage`.
5. ✅ **CORREGIDO (2026-11-23)** — aviso si el caption final sale vacío tras la respuesta del modelo.
6. ⏳ `diffuser_caption_t.py` carga `taxonomia.json` pero su prompt pide campos de `taxonomia_t.json` (`mitotic_state`, `stain_color`, ...); con `strict: True` el schema manda y el prompt queda contradicho. *(sin corregir: fuera del alcance actual)*
7. ⏳ `diffuser_caption-full.py` referencia `schema_celula.json`, archivo inexistente. *(sin corregir)*
8. ⏳ Configuración divergente hardcodeada: puertos `9989/8000`, nombres de modelo, `TAMANO_BATCH`. *(sin corregir)*
9. ⏳ `ejemplos_few_shot/` y `cell*.png` no están versionados → el script ahora valida su existencia, pero siguen fuera del repo.
10. ⏳ `pyproject.toml` declara solo `openai`; `tqdm` es opcional (tolerado). Pendiente `pymupdf` cuando se apruebe la spec del PDF.

## Indicaciones generales de desarrollo

### Lenguaje y entorno
- Desarrollo en **Python** (proyecto declara `requires-python >= 3.11`).
- Gestionar dependencias y ejecución de forma reproducible (por ejemplo con `uv`, según lo indicado en el propio script/documentación del proyecto).

### Convenciones de nombres
- Usar **`snake_case`** para nombres de variables, funciones, métodos, módulos y archivos.
- Usar **`snake_case`** también para la **definición de modelos/datos** del dominio (por ejemplo, funciones factoría/constructores, esquemas, mapeos y estructuras de datos nombradas); mantener coherencia con los nombres de campos definidos en la taxonomía cuando corresponda.
- Usar nombres descriptivos y en un idioma consistente dentro de cada módulo (preferible español o inglés de forma uniforme, evitando mezclas innecesarias).

### Estructura y organización del código
- Estructurar el código de forma **ordenada y legible**.
- Separar el **código reutilizable** en **funciones** y/o **métodos** (por ejemplo: carga de configuración, codificación de imágenes, construcción de prompts/mensajes, llamada al modelo, parseo/validación de resultados, guardado de salidas).
- Evitar lógica duplicada entre scripts: extraer utilidades comunes cuando tenga sentido.
- Mantener un punto de entrada claro (por ejemplo `main()` y bloque `if __name__ == "__main__":`) en scripts ejecutables.

### Buenas prácticas de programación
- Manejar rutas de forma portable (por ejemplo con `pathlib.Path`) y no depender del directorio de trabajo actual cuando no sea necesario.
- Validar entradas críticas (existencia de archivos/carpetas, variables de entorno requeridas, esquema/taxonomía) con mensajes de error claros.
- Manejar errores de forma explícita y controlada (sin ocultar fallos relevantes).
- Evitar "valores mágicos" hardcodeados cuando deban ser configurables; centralizar configuración.
- Mantener funciones con responsabilidad única y tamaño razonable.
- Documentar el propósito de módulos, funciones y parámetros relevantes (docstrings/comentarios útiles).
- No incluir secretos (API keys) en el código ni en archivos versionados; usar variables de entorno.
- Escribir salidas en formatos consistentes y con codificación explícita (`utf-8`) cuando aplique.

## Notas de dominio (según `tareas.md`)
- El dominio se centra en **núcleos** de células de punta de raíz de *Allium cepa*; algunos campos históricos de la taxonomía pueden no aplicar y están sujetos a revisión (fases de mitosis, tinciones observadas, campos no visibles en recortes de núcleo, aplanado de etiquetas, glosario de términos, etc.).
- Se contempla realizar EDA (análisis exploratorio) para evaluar calidad de etiquetado y frecuencia de tags.
