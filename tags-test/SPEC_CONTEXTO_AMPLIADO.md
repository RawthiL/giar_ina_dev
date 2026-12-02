# Spec: Contexto ampliado en `diffuser_caption.py` (few-shot 5 img+JSON + PDF de proceso)

> **Estado: BORRADOR — pendiente de OK.** No se ejecuta ningún cambio de código hasta aprobación explícita.
> Fecha: 2026-11-23.
> Reemplaza el alcance de `SPEC_PIPELINE_UNIFICADO.md` (propuesta de archivo nuevo
> `caption_pipeline.py` → **descartada por el usuario**: todo va dentro de `diffuser_caption.py`).

## 1. Objetivo

Aumentar la calidad de los captions dando **más contexto al modelo**, todo dentro de
`diffuser_caption.py` (el script que ya hace el captioning por lotes):

1. **Contexto few-shot (ya existe)**: 5 imágenes de ejemplo con sus 5 JSON de taxonomía.
   Se conserva y se mejora (parametrización + validaciones).
2. **Contexto nuevo: PDF con la explicación del proceso de laboratorio**, ingresado como
   **páginas renderizadas a imagen** (se conservan figuras, diagramas, notas).

`diffuser_caption.py` sigue siendo el único responsable de: leer las imágenes de la carpeta
de entrada, armar el contexto, llamar al modelo con el esquema de taxonomía, y guardar
`.json` + `.txt` por imagen.

## 2. Decisiones ya tomadas con el usuario

| Tema | Decisión |
|---|---|
| Dónde vive el cambio | **Todo dentro de `diffuser_caption.py`**. No se crea ningún archivo `pipeline`. |
| Contexto few-shot | Se **mantiene** el actual (5 pares imagen+JSON) y se parametriza. |
| Contexto PDF | **Páginas del PDF renderizadas a imagen** (no texto extraído). |
| Archivo PDF | **Todavía no existe**; la ruta queda configurable. Sin PDF, el script funciona igual que hoy. |
| Alcance | Solo `diffuser_caption.py` + `pyproject.toml` (dependencia de render) + docs. |
| Fuera de alcance | Unificar los otros 3 scripts, soft tagging, EDA, tocar taxonomías. |

## 3. Fuera de alcance

- Crear archivos `caption_pipeline.py` / `caption_utils.py` (descartado).
- Modificar `diffuser_caption_t.py`, `diffuser_caption-full.py`, `diffuser_caption_old_julio.py`.
- Soft tagging (`SPEC_SOFT_TAGGING.md`), EDA (`check_vlm_tags.ipynb`), `tareas.md`.
- Modificar `taxonomia*.json`.
- Cualquier cosa fuera de `tags-test/`.

## 4. Estado actual de `diffuser_caption.py`

Lo que ya hace (se conserva):

1. Carga `taxonomia.json` como esquema → se lo pasa al modelo para **forzar el formato de
   salida** (`extra_body={"guided_json": esquema}` en vLLM).
2. `construir_mensajes_few_shot()`: recorre `ejemplos_few_shot/` (imagen + `.json` homónimo)
   y arma un par de turnos `user` (imagen + texto) / `assistant` (JSON esperado) por ejemplo.
   Ese historial queda como contexto **antes** de la imagen objetivo.
3. Recolecta las imágenes de `CARPETA_ENTRADA` y las procesa en paralelo
   (`asyncio.Semaphore(TAMANO_BATCH)`, vLLM en `localhost:9989/v1`, `temperature=0.0`,
   `seed=42`).
4. Por imagen guarda `<nombre>.json` (taxonomía) y `<nombre>.txt` (caption en string).
5. Resumen final de éxitos/fallos.

Problemas conocidos que **este cambio no arregla** (quedan documentados en
`CONTEXTO_PROYECTO.md`): `armar_caption_mecanico()` lee campos inexistentes → `.txt` vacío;
rutas relativas al CWD. *Se dejan fuera a propósito para no mezclar alcances; si querés que
también se arreglen en esta misma iteración, decímelo y los agrego a la spec (§10).*

## 5. Diseño

### 5.1 Configuración (variables de entorno, como ya funciona el script)

Sin CLI nuevo, para no cambiar la forma de invocación. Nuevas variables, todas opcionales:

| Variable | Default | Descripción |
|---|---|---|
| `CAPTION_PROCESO_PDF` | *(vacía)* | Ruta al PDF del proceso de laboratorio. Vacía = sin PDF (comportamiento actual). |
| `CAPTION_PROCESO_DPI` | `150` | DPI de render de cada página. |
| `CAPTION_PROCESO_MAX_PAGINAS` | `10` | Tope de páginas renderizadas (acota tokens). |
| `CAPTION_N_FEW_SHOT` | `5` | Cuántos pares imagen+JSON de `ejemplos_few_shot/` usar. |
| `CAPTION_FEW_SHOT` | `ejemplos_few_shot` | Carpeta de ejemplos few-shot. |

Las rutas se resuelven contra el directorio del script (`BASE_DIR`, como ya hace
`diffuser_caption_t.py`) → el script corre desde cualquier CWD.

### 5.2 Render del PDF a imágenes

- Función nueva `renderizar_paginas_pdf(ruta, dpi, max_paginas) -> list[bytes]`:
  abre el PDF, renderiza cada página a PNG **en memoria** (sin escribir temporales en disco),
  devuelve los bytes ya listos para codificar a base64.
- Motor: **`pymupdf`** (paquete `PyMuPDF`) → no requiere Poppler ni nada instalado en el
  sistema. Alternativa `pdf2image` requiere Poppler externo; `pypdf` solo extrae texto y
  pierde las figuras → por eso pymupdf.
- Se agrega a `pyproject.toml`.

### 5.3 Mensajes de contexto (orden final)

El PDF entra **solo como mensajes de entrada** (`user`), sin turno `assistant` de
confirmación (decisión del usuario: solo pasarle el PDF como contexto).

```
system   : rol de experto en microscopía de Allium cepa + instrucciones de salida estricta
user     : "Laboratory process reference, page 1/N: this is the protocol used to prepare
            the root-tip slides." + imagen de la página 1
  ...          (un turno user por página del PDF)
user     : "Reference example image for stage: <mitosis_state>" + imagen ejemplo 1
assistant: <JSON de taxonomía del ejemplo 1>
  ...          (5 pares few-shot)
user     : "Now analyze this target image..." + imagen objetivo
```

- El bloque del PDF se coloca **primero** (antes del few-shot): primero entiende el proceso
  del laboratorio, luego ve ejemplos concretos, luego la imagen a etiquetar.
- El bloque se construye **una sola vez** al inicio de la corrida y se comparte entre todas
  las peticiones del batch (igual que hoy el few-shot) → se renderiza el PDF una vez, no por
  imagen objetivo.
- **Opt-in**: sin `CAPTION_PROCESO_PDF`, el bloque no existe y el historial es idéntico al
  actual.

### 5.4 Validaciones

- `CAPTION_PROCESO_PDF` configurada pero el archivo no existe / no es legible / tiene 0
  páginas → **error temprano** con la ruta absoluta intentada (antes de lanzar el batch).
- Motor `pymupdf` no instalado → mensaje claro con el comando (`uv add pymupdf`).
- `CAPTION_N_FEW_SHOT` > imágenes disponibles → usar las disponibles con aviso; = 0 → error.
- Poco cambios: el resto de validaciones actuales del script se mantienen.

## 6. Archivos a crear / modificar

### Modificados (tras el OK)

| Archivo | Cambio |
|---|---|
| `tags-test/diffuser_caption.py` | Agregar: render de PDF a páginas, bloque de contexto de proceso en los mensajes, parametrización de few-shot (`BASE_DIR` para rutas). Sin reestructurar el resto del script. |
| `tags-test/pyproject.toml` | Agregar `pymupdf`. |
| `tags-test/CONTEXTO_PROYECTO.md` | Documentar la ampliación (actualizar en cada fase). |

### Creado

| Archivo | Responsabilidad |
|---|---|
| `tags-test/SPEC_CONTEXTO_AMPLIADO.md` | Este documento. |

### No se tocan

- `taxonomia*.json`, `taxonomia_t.json`, `taxonomia_old_julio.json`.
- `diffuser_caption_t.py`, `diffuser_caption-full.py`, `diffuser_caption_old_julio.py`.
- `check_vlm_tags.ipynb`, `SPEC_SOFT_TAGGING.md`, `tareas.md`.
- `SPEC_PIPELINE_UNIFICADO.md` queda **archivado** (no se ejecuta).

## 7. Ejemplo de uso

```powershell
# PowerShell — igual que hoy, más el PDF
$env:CAPTION_PROCESO_PDF="C:\...\proceso_laboratorio.pdf"
uv run python diffuser_caption.py
```

```bash
# Sin PDF → comportamiento actual, sin cambios
uv run python diffuser_caption.py
```

## 8. Validaciones y manejo de errores

- Todo path resuelto contra `BASE_DIR`; los mensajes de error muestran la ruta absoluta.
- PDF mal configurado → falla al inicio, nunca a mitad del batch.
- Errores por imagen → como hoy, no abortan el lote; resumen final.
- Salidas `utf-8`; sin secretos en el código.

## 9. Tests / verificación

Sin red, sobre la construcción de mensajes:

- Con PDF + few-shot → la secuencia de roles/turnos es la de §5.3 (system, N turnos `user`
  con páginas, 5 pares few-shot, objetivo).
- Sin PDF → el historial es **idéntico** al actual (regresión).
- `renderizar_paginas_pdf` con un PDF de 3 páginas → 3 PNG en base64 no vacíos.
- PDF inexistente → error con la ruta.
- `CAPTION_N_FEW_SHOT=3` → solo 3 pares en el historial.

Verificación real (fase final): correr un lote pequeño contra vLLM **con y sin PDF** y
comparar los captions para ver si el contexto mejora de verdad.

## 10. Fases de implementación (tras el OK)

1. **Fase 1** — `renderizar_paginas_pdf()` + validaciones + `pyproject.toml`.
2. **Fase 2** — bloque de contexto PDF en `construir_mensajes_few_shot()` (o función
   hermana) + parametrización de few-shot + `BASE_DIR`.
3. **Fase 3** — smoke test real con lote pequeño, con y sin PDF.
4. **Fase 4** — actualizar `CONTEXTO_PROYECTO.md`.

## 11. Criterios de aceptación

- [ ] Sin `CAPTION_PROCESO_PDF`: salida **idéntica** a la de hoy (regresión limpia).
- [ ] Con PDF: el historial de la petición incluye las páginas renderizadas antes del
      few-shot, y el PDF se renderiza **una sola vez** por corrida.
- [ ] Batch real sobre ≥20 imágenes termina con resumen correcto.
- [ ] Funciona ejecutado desde otro directorio.
- [ ] Sin secretos, rutas portables, `snake_case`, docstrings, salidas utf-8.
- [ ] `CONTEXTO_PROYECTO.md` refleja el estado real.

## 12. Riesgos

- **Costo**: cada página (150 DPI) suma tokens en *todas* las peticiones del batch → tope de
  páginas y DPI configurables; vLLM local no tiene costo monetario, solo tiempo.
- **Puede no mejorar**: si el PDF no está relacionado con los recortes de núcleo, el contexto
  agregado puede confundir → por eso la comparación con/sin PDF en la Fase 3.
- **Pymupdf es AGPL**: si eso es un problema para vos, se puede usar `pypdf` (solo texto) o
  `pdf2image` con Poppler — decirlo antes de arrancar.

## 13. Decisiones abiertas (necesito tu OK)

1. **¿OK general con este alcance?** (solo `diffuser_caption.py`, sin archivo pipeline).
2. **¿Se arreglan también los bugs conocidos** (`.txt` vacío por `armar_caption_mecanico()`,
   rutas relativas al CWD) en esta misma iteración, o quedan aparte? Recomendado: arreglarlos,
   porque afectan directamente el "de punta a punta".
3. **Licencia AGPL de `pymupdf`** — ¿te parece bien o preferís otra alternativa?
4. **Ruta del PDF**: cuando lo tengas, pasáme la nombre/ubicación para dejarlo de default.

> **Ya decidido:** sin turno `assistant` de confirmación tras las páginas del PDF —
> el PDF entra únicamente como mensajes de entrada (`user`).
