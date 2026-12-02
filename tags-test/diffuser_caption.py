import os
import json
import base64
import asyncio
from pathlib import Path
from openai import AsyncOpenAI

try:
    from tqdm.asyncio import tqdm
    usa_tqdm = True
except ImportError:
    usa_tqdm = False

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
# Rutas ancladas al directorio del script: el script corre desde cualquier CWD.
BASE_DIR = Path(__file__).resolve().parent


def resolver_ruta(ruta) -> Path:
    """Resuelve una ruta relativa contra BASE_DIR; las absolutas se dejan tal cual."""
    ruta = Path(ruta)
    return ruta if ruta.is_absolute() else BASE_DIR / ruta


CARPETA_FEW_SHOT = resolver_ruta("ejemplos_few_shot")  # 5 imágenes + 5 JSONs
CARPETA_ENTRADA = resolver_ruta("../datasets/crops/vae_256/test/anaphase")  # Imágenes a clasificar
CARPETA_SALIDA = resolver_ruta("prueba")      # Salida .json y .txt
ARCHIVO_ESQUEMA = resolver_ruta("taxonomia.json")

MODELO_VLLM = "Qwen/Qwen2.5-VL-7B-Instruct"
TAMANO_BATCH = 20  # Peticiones simultáneas a vLLM

client = AsyncOpenAI(
    base_url="http://localhost:9989/v1",
    api_key="none"
)

# ==========================================
# 2. FUNCIONES AUXILIARES
# ==========================================
def codificar_imagen(ruta_imagen: Path) -> str:
    with open(ruta_imagen, "rb") as img:
        return base64.b64encode(img.read()).decode("utf-8")

def armar_caption_mecanico(datos_json: dict) -> str:
    """Aplana el JSON de taxonomía en un caption de una línea.

    Funciona con cualquier taxonomía (plana o anidada): recorre los campos en el
    orden en que aparecen, emite escalares no vacíos y une listas con ", ".

    Se excluyen: el campo `reasoning` (texto libre, no es un tag) y los valores
    sin información (`none`, `indeterminate`, `undetermined`).
    """
    valores: list[str] = []
    _recolectar_tags(datos_json, valores)
    return ", ".join(valores)


def _recolectar_tags(nodo, valores: list[str]) -> None:
    """Recorre recursivamente el JSON de taxonomía acumulando tags en `valores`."""
    if isinstance(nodo, dict):
        for clave, valor in nodo.items():
            if clave == "reasoning":
                continue
            _recolectar_tags(valor, valores)
    elif isinstance(nodo, list):
        for item in nodo:
            _recolectar_tags(item, valores)
    elif isinstance(nodo, bool):
        return  # los booleanos (p. ej. has_rotation_padding) no son tags descriptivos
    elif isinstance(nodo, str):
        valor_limpio = nodo.strip()
        if not valor_limpio or valor_limpio.lower() in {"none", "indeterminate", "undetermined"}:
            return
        if valor_limpio not in valores:  # sin repeticiones
            valores.append(valor_limpio)

def construir_mensajes_few_shot() -> list:
    """
    Lee las imágenes y los JSONs de la carpeta ejemplos_few_shot/
    y construye el historial de conversación (Few-Shot Prompting).
    """
    mensajes = [
        {
            "role": "system",
            "content": (
                "You are an expert botanical microscopist specializing in Allium cepa. "
                "Below are reference examples of cells at different mitotic stages with their exact JSON taxonomy. "
                "Use these visual references as ground truth to classify the target image strictly following the JSON schema."
            )
        }
    ]

    extensiones = {".png", ".jpg", ".jpeg"}
    imagenes_ejemplo = sorted([p for p in CARPETA_FEW_SHOT.iterdir() if p.suffix.lower() in extensiones])

    if not imagenes_ejemplo:
        raise FileNotFoundError(f"No se encontraron imágenes de ejemplo en '{CARPETA_FEW_SHOT}'.")

    print(f"[*] Cargando {len(imagenes_ejemplo)} imágenes de referencia para Few-Shot Context...")

    for img_path in imagenes_ejemplo:
        json_path = img_path.with_suffix(".json")
        if not json_path.exists():
            print(f"  [!] Advertencia: No existe {json_path.name}, omitiendo este ejemplo.")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            ejemplo_json_data = json.load(f)

        img_b64 = codificar_imagen(img_path)

        # Etapa de referencia: según la taxonomía usada (plana o anidada)
        etapa_ref = (
            ejemplo_json_data.get("mitosis_state")
            or ejemplo_json_data.get("chromosome_and_nuclear_dynamics", {}).get("detailed_mitotic_stage")
            or "reference"
        )

        # 1. Turno de usuario mostrando la imagen de referencia
        mensajes.append({
            "role": "user",
            "content": [
                {"type": "text", "text": f"Reference example image for stage: {etapa_ref}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
            ]
        })

        # 2. Turno del asistente devolviendo la taxonomía esperada para esa referencia
        mensajes.append({
            "role": "assistant",
            "content": json.dumps(ejemplo_json_data, ensure_ascii=False)
        })

    return mensajes

# ==========================================
# 3. PROCESAMIENTO CONTEXTUAL DE LA 6TA IMAGEN
# ==========================================
async def procesar_imagen_con_contexto(
    ruta_target: Path, 
    mensajes_base: list, 
    esquema: dict, 
    semaforo: asyncio.Semaphore
):
    async with semaforo:
        try:
            target_b64 = codificar_imagen(ruta_target)

            # Clonamos la lista de mensajes de referencia y agregamos la imagen objetivo al final
            mensajes_consulta = list(mensajes_base)
            mensajes_consulta.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Now analyze this target image. Compare it against the reference examples and output its exact JSON taxonomy."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{target_b64}"}}
                ]
            })

            respuesta = await client.chat.completions.create(
                model='local_model',
                messages=mensajes_consulta,
                temperature=0.0,
                seed=42,
                extra_body={"guided_json": esquema}
            )

            salida_texto = respuesta.choices[0].message.content
            datos_json = json.loads(salida_texto)
            caption_final = armar_caption_mecanico(datos_json)
            if not caption_final:
                print(f"\n[!] Caption vacío para {ruta_target.name} (revisar taxonomía)")

            # Guardar archivos
            nombre_base = ruta_target.stem
            ruta_json = CARPETA_SALIDA / f"{nombre_base}.json"
            ruta_txt = CARPETA_SALIDA / f"{nombre_base}.txt"

            with open(ruta_json, "w", encoding="utf-8") as f_json:
                json.dump(datos_json, f_json, indent=2, ensure_ascii=False)

            with open(ruta_txt, "w", encoding="utf-8") as f_txt:
                f_txt.write(caption_final)

            return True

        except Exception as e:
            print(f"\n[X] Error procesando {ruta_target.name}: {str(e)}")
            return False

# ==========================================
# 4. ORQUESTACIÓN GENERAL
# ==========================================
async def main():
    print("="*60)
    print("PIPELINE VLM FEW-SHOT MULTI-IMAGEN")
    print("="*60)

    # 0. Validaciones de entrada (fallan temprano y con la ruta absoluta a la vista)
    if not ARCHIVO_ESQUEMA.is_file():
        print(f"[X] No se encontró el archivo de taxonomía: {ARCHIVO_ESQUEMA}")
        return
    if not CARPETA_FEW_SHOT.is_dir():
        print(f"[X] No se encontró la carpeta de ejemplos few-shot: {CARPETA_FEW_SHOT}")
        return
    if not CARPETA_ENTRADA.is_dir():
        print(f"[X] La carpeta de entrada no existe o no es un directorio: {CARPETA_ENTRADA}")
        return

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    # 1. Cargar esquema JSON
    with open(ARCHIVO_ESQUEMA, "r", encoding="utf-8") as f:
        esquema_taxonomia = json.load(f)

    # 2. Construir el prompt context multinivel con las 5 imágenes de ejemplo
    try:
        mensajes_few_shot = construir_mensajes_few_shot()
    except Exception as e:
        print(f"[!] Error al cargar ejemplos Few-Shot: {e}")
        return

    # 3. Recolectar imágenes objetivo
    extensiones = {".png", ".jpg", ".jpeg"}
    rutas_targets = [p for p in CARPETA_ENTRADA.iterdir() if p.suffix.lower() in extensiones]
    total_targets = len(rutas_targets)

    if total_targets == 0:
        print(f"[!] No se encontraron imágenes objetivo en '{CARPETA_ENTRADA}'.")
        return

    print(f"\n[*] Procesando {total_targets} imágenes objetivo con el contexto de las 5 referencias...")

    semaforo = asyncio.Semaphore(TAMANO_BATCH)
    tareas = [
        procesar_imagen_con_contexto(ruta, mensajes_few_shot, esquema_taxonomia, semaforo) 
        for ruta in rutas_targets
    ]

    if usa_tqdm:
        resultados = await tqdm.gather(*tareas, desc="Clasificando con contexto")
    else:
        resultados = await asyncio.gather(*tareas)

    exitos = sum(1 for r in resultados if r)
    print("\n" + "="*60)
    print(f"PROCESAMIENTO COMPLETADO: {exitos}/{total_targets} clasificadas exitosamente.")
    print("="*60)

if __name__ == "__main__":
    asyncio.run(main())