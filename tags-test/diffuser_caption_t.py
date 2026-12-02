"""Captioning de células de Allium cepa con salida JSON estructurada.

Backends (variable de entorno LLM_BACKEND):
    vllm        (default) servidor vLLM local en http://localhost:9989/v1
    openrouter  https://openrouter.ai/api/v1  (requiere OPENROUTER_API_KEY)

Variables opcionales:
    LLM_MODEL       id del modelo (vLLM: nombre servido; OpenRouter: "proveedor/modelo")
    LLM_N_RUNS      cantidad de repeticiones para medir determinismo (default 9)
    LLM_REASONING   "1" activa razonamiento/thinking, "0" lo desactiva (default 1)

    LLM_IMAGE       ruta de la imagen (default: cell.png junto al script)

Rutas relativas a este archivo: el script se puede ejecutar desde cualquier
directorio, en Windows o Linux.

Ejemplo Windows (PowerShell):
    $env:LLM_BACKEND="openrouter" 
    $env:OPENROUTER_API_KEY="sk-or-..."
    $env:LLM_MODEL="qwen/qwen2.5-vl-72b-instruct"
    uv run python diffuser_caption.py

Ejemplo Windows (cmd):
    set LLM_BACKEND=openrouter
    set OPENROUTER_API_KEY=sk-or-...
    uv run python diffuser_caption.py

Ejemplo Linux / macOS (bash):
    LLM_BACKEND=openrouter OPENROUTER_API_KEY=sk-or-... uv run python diffuser_caption.py
"""

import base64
import json
import os
import sys
from collections import Counter
from pathlib import Path

from openai import OpenAI

# Directorio del script: independiza las rutas del directorio de trabajo actual.
BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 1. CARGAR LA TAXONOMÍA DESDE EL ARCHIVO JSON
# ==========================================
ruta_esquema = BASE_DIR / "taxonomia.json"
try:
    with ruta_esquema.open(encoding="utf-8") as archivo:
        esquema_taxonomia = json.load(archivo)
    print(f"[✓] Taxonomía cargada exitosamente desde {ruta_esquema}")
except FileNotFoundError:
    print(f"[X] Error: No se encontró el archivo {ruta_esquema}")
    sys.exit(1)

# ==========================================
# 2. CONFIGURAR EL CLIENTE SEGÚN BACKEND
# ==========================================
BACKEND = os.getenv("LLM_BACKEND", "vllm").lower()
N_RUNS = int(os.getenv("LLM_N_RUNS", "5"))
REASONING = os.getenv("LLM_REASONING", "1") == "1"

if BACKEND == "openrouter":
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[X] Falta la variable de entorno OPENROUTER_API_KEY")
        sys.exit(1)
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    MODEL = os.getenv("LLM_MODEL", "qwen/qwen2.5-vl-72b-instruct")
    extra_body = {
        # Rutea solo a proveedores que soporten TODOS los parámetros enviados
        # (response_format json_schema, seed, top_k...). Sin esto, un proveedor
        # puede ignorar el esquema en silencio.
        "provider": {"require_parameters": True},
        # Equivalente OpenRouter de chat_template_kwargs.enable_thinking
        "reasoning": {"enabled": True, "exclude": True} if REASONING else {"effort": "none"},
    }
    max_tokens = 6000  # el razonamiento consume de este presupuesto
elif BACKEND == "vllm":
    client = OpenAI(
        base_url="http://localhost:9989/v1",
        api_key="none",  # vLLM local no requiere clave real
    )
    MODEL = os.getenv("LLM_MODEL", "local_model")
    extra_body = {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": REASONING},
    }
    max_tokens = None
else:
    print(f"[X] LLM_BACKEND desconocido: {BACKEND!r} (usar 'vllm' u 'openrouter')")
    sys.exit(1)

print(f"[i] Backend: {BACKEND} | Modelo: {MODEL} | Corridas: {N_RUNS}")


# ==========================================
# 3. PREPARAR LA IMAGEN Y EL PROMPT
# ==========================================
def codificar_imagen_base64(ruta_imagen: Path) -> str:
    return base64.b64encode(ruta_imagen.read_bytes()).decode("utf-8")


ruta_imagen_celula = Path(os.getenv("LLM_IMAGE", BASE_DIR / "cell.png"))
if not ruta_imagen_celula.is_absolute():
    ruta_imagen_celula = BASE_DIR / ruta_imagen_celula
if not ruta_imagen_celula.is_file():
    print(f"[X] Error: No se encontró la imagen {ruta_imagen_celula}")
    sys.exit(1)
imagen_b64 = codificar_imagen_base64(ruta_imagen_celula)

prompt_usuario = (
    "Analyze this micrograph crop of a single Allium cepa root-tip cell nucleus. "
    "First, write the 'reasoning' field: briefly describe the visible evidence "
    "(chromatin condensation and arrangement, color, framing, contrast, focus, artifacts). "
    "Then fill the remaining fields so that they are consistent with that reasoning:\n"
    "- mitotic_state: phase based on chromatin condensation and arrangement.\n"
    "- stain_color: dominant apparent color of the chromatin or nucleus "
    "(appearance only, not the staining protocol).\n"
    "- crop_framing: how much of the surrounding cell is visible.\n"
    "- chromatin_contrast: contrast between chromatin and background.\n"
    "- sharpness: focus quality of the chromatin.\n"
    "- artifacts: visible image artifacts, without repeats; [] if none.\n"
    "If the evidence is ambiguous, choose the most likely value and state the "
    "ambiguity in 'reasoning'."
)

# ==========================================
# 4. ENVIAR LA PETICIÓN ESTRUCTURADA
# ==========================================
print("[*] Enviando imagen y taxonomía. Esperando análisis...")
resultados_crudos = []
for i in range(1, N_RUNS + 1):
    try:
        respuesta = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert in plant cell microscopy, specialized in mitosis in Allium cepa"
                        "root-tip cells. You annotate single-cell crops for a labeled dataset. "
                        "Respond only with a valid JSON object that conforms to the provided schema. "
                        "Use only the allowed enum values. Do not add fields, comments or text outside the JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_usuario},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{imagen_b64}"},
                        },
                    ],
                },
            ],
            temperature=0.6,
            seed=42,
            top_p=0.95,
            max_tokens=max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "taxonomia",
                    "strict": True,
                    "schema": esquema_taxonomia,
                },
            },
            extra_body=extra_body,
        )

        # ==========================================
        # 5. PARSEAR EL RESULTADO
        # ==========================================
        texto_salida = respuesta.choices[0].message.content
        resultado_json = json.loads(texto_salida)
        resultados_crudos.append(json.dumps(resultado_json, sort_keys=True))
        print(f"[✓] Iteración {i}/{N_RUNS} OK")
    except Exception as e:
        print(f"\n[X] Error en iteración {i}: {e}")

if not resultados_crudos:
    print("[X] Ninguna iteración produjo un JSON válido.")
    sys.exit(1)

conteo_respuestas = Counter(resultados_crudos)
total_variantes = len(conteo_respuestas)

if total_variantes == 1:
    print("Salida única")
    print(json.dumps(json.loads(next(iter(conteo_respuestas))), indent=2, ensure_ascii=False))
else:
    print(f"El modelo generó {total_variantes} variantes distintas en {len(resultados_crudos)} corridas")
    for indice, (resultado_str, cantidad) in enumerate(conteo_respuestas.most_common(), 1):
        print(f"\n--- Variante ({indice}/{len(resultados_crudos)}) ---")
        print(json.dumps(json.loads(resultado_str), indent=2, ensure_ascii=False))
