import os
import json
import base64
import asyncio
import argparse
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
CARPETA_FEW_SHOT = Path("ejemplos_few_shot") # 5 imágenes + 5 JSONs
CARPETA_ENTRADA = Path("imagenes_entrada")  # Imágenes a clasificar
CARPETA_SALIDA = Path("dataset_listo")      # Salida .json y .txt
ARCHIVO_ESQUEMA = "schema_celula.json"

MODELO_VLLM = "Qwen/Qwen2.5-VL-7B-Instruct"
TAMANO_BATCH = 20  # Peticiones simultáneas a vLLM

client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="none"
)

# ==========================================
# 2. FUNCIONES AUXILIARES
# ==========================================
def codificar_imagen(ruta_imagen: Path) -> str:
    with open(ruta_imagen, "rb") as img:
        return base64.b64encode(img.read()).decode("utf-8")

def armar_caption_mecanico(datos_json: dict) -> str:
    jerarquia_sd = [
        datos_json.get("organism_and_tissue"),
        datos_json.get("mitosis_state"),
        datos_json.get("stain_type"),
        datos_json.get("fov_type"),
        datos_json.get("focus_quality")
    ]
    tags_limpios = [str(tag) for tag in jerarquia_sd if tag and tag != "indeterminate"]
    return ", ".join(tags_limpios)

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

        # 1. Turno de usuario mostrando la imagen de referencia
        mensajes.append({
            "role": "user",
            "content": [
                {"type": "text", "text": f"Reference example image for stage: {ejemplo_json_data.get('mitosis_state', 'reference')}"},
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
    carpeta_destino: Path,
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
                model=MODELO_VLLM,
                messages=mensajes_consulta,
                temperature=0.0,
                seed=42,
                extra_body={"guided_json": esquema}
            )

            salida_texto = respuesta.choices[0].message.content
            datos_json = json.loads(salida_texto)
            caption_final = armar_caption_mecanico(datos_json)

            # Guardar archivos respetando la estructura de carpetas de entrada
            nombre_base = ruta_target.stem
            ruta_json = carpeta_destino / f"{nombre_base}.json"
            ruta_txt = carpeta_destino / f"{nombre_base}.txt"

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
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clasifica imágenes con un VLM y guarda los resultados replicando la estructura de carpetas."
    )
    parser.add_argument("--input", type=Path, default=CARPETA_ENTRADA,
                        help=f"Carpeta raíz de entrada (default: {CARPETA_ENTRADA})")
    parser.add_argument("--output", type=Path, default=CARPETA_SALIDA,
                        help=f"Carpeta raíz de salida (default: {CARPETA_SALIDA})")
    parser.add_argument("--examples", type=Path, default=CARPETA_FEW_SHOT,
                        help=f"Carpeta con imágenes y JSONs de referencia (default: {CARPETA_FEW_SHOT})")
    parser.add_argument("--schema", default=ARCHIVO_ESQUEMA,
                        help=f"Archivo JSON con el esquema de taxonomía (default: {ARCHIVO_ESQUEMA})")
    return parser.parse_args()


async def main():
    global CARPETA_FEW_SHOT, CARPETA_ENTRADA, CARPETA_SALIDA, ARCHIVO_ESQUEMA

    args = parse_args()
    CARPETA_FEW_SHOT = args.examples
    CARPETA_ENTRADA = args.input
    CARPETA_SALIDA = args.output
    ARCHIVO_ESQUEMA = args.schema

    print("="*60)
    print("PIPELINE VLM FEW-SHOT MULTI-IMAGEN")
    print("="*60)

    if not CARPETA_ENTRADA.is_dir():
        print(f"[!] La carpeta de entrada '{CARPETA_ENTRADA}' no existe o no es un directorio.")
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

    # 3. Recolectar imágenes objetivo recursivamente
    extensiones = {".png", ".jpg", ".jpeg"}
    rutas_targets = sorted(
        (p for p in CARPETA_ENTRADA.rglob("*") if p.is_file() and p.suffix.lower() in extensiones),
        key=lambda p: p.as_posix(),
    )
    total_targets = len(rutas_targets)

    if total_targets == 0:
        print(f"[!] No se encontraron imágenes objetivo en '{CARPETA_ENTRADA}'.")
        return

    # 4. Preparar carpeta destino replicando la estructura de entrada
    trabajos = []
    for ruta_target in rutas_targets:
        ruta_relativa = ruta_target.relative_to(CARPETA_ENTRADA)
        carpeta_destino = CARPETA_SALIDA / ruta_relativa.parent
        carpeta_destino.mkdir(parents=True, exist_ok=True)
        trabajos.append((ruta_target, carpeta_destino))

    print(f"\n[*] Procesando {total_targets} imágenes objetivo con el contexto de las 5 referencias...")

    semaforo = asyncio.Semaphore(TAMANO_BATCH)
    tareas = [
        procesar_imagen_con_contexto(
            ruta_target, carpeta_destino, mensajes_few_shot, esquema_taxonomia, semaforo
        )
        for ruta_target, carpeta_destino in trabajos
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