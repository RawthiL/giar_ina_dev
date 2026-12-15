from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from scripts.utils.llm_systemone import image_data_url
from scripts.utils.name_types import PHASES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VLM_BASE_URL = "http://192.168.1.11:9831"
DEFAULT_VLM_MODEL = "qwen3.8-27b"

SYSTEM_CONTEXT = """You are an expert plant cell biologist classifying single-cell crops from Allium cepa (onion) root-tip microscopy.
The target is the one query crop, not the reference crops. Use visible chromatin structure and arrangement, judging stain and contrast relative to the cell's own cytoplasm rather than absolute brightness or color. Crops may be soft, upscaled, tightly framed, or include neighboring cells. Do not infer hidden structures, and do not use neighboring-cell chromatin as evidence for the target cell."""

PHASE_CRITERIA: dict[str, str] = {
    "interphase": "A smooth round or oval nucleus with diffuse, fine granular chromatin and no discrete condensed chromosomes; nucleoli may be visible.",
    "prophase": "Chromatin is condensing into darker threads or a compact tangled mass, but chromosomes are not aligned at an equator and are not separated into two groups.",
    "metaphase": "Distinct condensed chromosomes are aligned at the cell equator, forming a plate or central aligned band; they are not yet separated into two poles.",
    "anaphase": "Condensed chromosomes or chromatids are visibly separated into two groups moving toward opposite poles; two distinct masses are the key sign.",
    "telophase": "Two chromosome groups have reached opposite poles and are decondensing or forming two daughter nuclei; a cell plate or two reforming nuclei may be visible.",
}

PHASE_PROMPT = """Classify the query crop as exactly one of the five canonical phases: interphase, prophase, metaphase, anaphase, or telophase. Apply the phase rubric below. Reference images, when present, are labeled examples only; do not copy their answer without checking the query. Return only the requested structured JSON."""

PHASE_INSTRUCTIONS = """The image sequence contains zero or more labeled reference images followed by exactly one query image. Identify the query by its role in the image legend. Use the rubric and visible nuclear/chromatin evidence. If evidence is weak, choose the closest canonical phase rather than inventing a sixth class."""

TAGGING_INSTRUCTIONS = f"""{PHASE_INSTRUCTIONS}

Tag every field using only its permitted vocabulary. Base the values on the query image itself; do not infer hidden structures or copy values from a reference merely because it looks similar. Set classification_confidence to a self-reported estimate in [0, 1] for the chosen mitotic_phase: 0 means the phase is entirely uncertain and 1 means the visible evidence is unequivocal. Keep reasoning, chromatin_mass_count, morphology, compaction, nuclear integrity, texture, and phase mutually consistent."""


def systemone_prompt_config() -> dict[str, Any]:
    classes = ["anaphase", "interphase", "metaphase", "prophase", "telophase"]
    return {
        "classes": classes,
        "reference_count_per_class": 0,
        "prompt": f"{SYSTEM_CONTEXT}\n{PHASE_PROMPT}",
        "criteria": {phase: PHASE_CRITERIA[phase] for phase in classes},
        "instructions": PHASE_INSTRUCTIONS,
    }


def sample_references(
    dataset: Path,
    count: int,
    *,
    classes: list[str] | None = None,
    seed: int = 1234,
    order: str = "class",
    index: int = 0,
    resample: bool = False,
) -> list[tuple[Path, str]]:
    if count <= 0:
        return []
    classes = list(PHASES) if classes is None else list(classes)
    rng = random.Random(seed + index if resample else seed)
    refs: list[tuple[Path, str]] = []
    for phase in classes:
        base = dataset / "train"
        phase_dir = base / "tagged" / phase
        if not phase_dir.is_dir():
            phase_dir = base / phase
        if not phase_dir.is_dir():
            continue
        files = sorted(p for p in phase_dir.iterdir() if p.is_file())
        if len(files) < count:
            raise ValueError(f"not enough training references for {phase}: need {count}")
        refs.extend((path, phase) for path in rng.sample(files, count))
    if order == "shuffled":
        rng.shuffle(refs)
    elif order != "class":
        raise ValueError(f"unknown reference order: {order}")
    return refs


def build_reference_messages(references: list[tuple[Path, str]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for path, phase in references:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Reference image. Correct phase: {phase}."},
                    {"type": "image_url", "image_url": {"url": image_data_url(path)}},
                ],
            }
        )
    return messages
