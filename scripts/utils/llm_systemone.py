from __future__ import annotations

import base64
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class SystemOneResult:
    label: str | None
    probabilities: dict[str, float]
    confidence: float
    label_mass: float | None
    usage: dict[str, Any]
    raw: dict[str, Any]
    latency_s: float
    error: str | None = None


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _reference_legend(image_labels: list[str]) -> str:
    parts = []
    for i, label in enumerate(image_labels):
        if label:
            parts.append(f"Image {i + 1} = reference example of {label}")
        else:
            parts.append(f"Image {i + 1} = QUERY (classify this one)")
    return "; ".join(parts) + "."


def build_state(
    images: list[Path], image_labels: list[str] | None, reference_style: str = "indexed"
) -> Any:
    if not image_labels or not any(image_labels):
        if len(images) == 1:
            return "A single query image is provided. Classify it using the rubric."
        return (
            f"There are {len(images) - 1} reference images followed by one query image. "
            "The final image is the query to classify."
        )
    image_specs = [
        {
            "index": i + 1,
            "role": "reference" if label else "query",
            "phase": label,
        }
        for i, label in enumerate(image_labels)
    ]
    n_ref = sum(1 for label in image_labels if label)
    state: dict[str, Any] = {
        "task": (
            "Classify the phase of the single query image. Reference images are labeled "
            "examples given as (index, phase); the query is the image with role=query."
        ),
        "n_reference_images": n_ref,
        "n_query_images": len(image_specs) - n_ref,
        "images": image_specs,
    }
    if reference_style == "legend":
        state["reference_legend"] = _reference_legend(image_labels)
        state["task"] = (
            "Classify the phase of the single QUERY image. The reference_legend and images "
            "list give each image's position and (for references) its known phase."
        )
    return state


def build_request(
    *,
    model: str,
    images: list[Path],
    prompt: str,
    instructions: str,
    criteria: dict[str, str],
    cache_salt: str | None = None,
    image_labels: list[str] | None = None,
    reference_style: str = "indexed",
) -> dict[str, Any]:
    if not images:
        raise ValueError("at least one image is required")
    if image_labels is not None and len(image_labels) != len(images):
        raise ValueError("image_labels must align with images (use None for the query)")
    labeled = bool(image_labels) and any(image_labels)
    payload: dict[str, Any] = {
        "model": model,
        "images": [image_data_url(path) for path in images],
        "state": build_state(images, image_labels, reference_style),
        "instructions": f"{prompt.strip()}\n\n{instructions.strip()}",
        "questions": {
            "phase": {
                "type": "choice",
                "instructions": (
                    "Classify the image labeled QUERY in the state, using the labeled references."
                    if labeled
                    else "Choose the single phase that best describes the final query image."
                ),
                "criteria": criteria,
            }
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    return payload


def parse_response(raw: dict[str, Any], classes: list[str], latency_s: float) -> SystemOneResult:
    answer = (raw.get("answers") or {}).get("phase") or {}
    probabilities = {
        name: float((answer.get("probabilities") or {}).get(name, 0.0)) for name in classes
    }
    label = answer.get("choice")
    if label not in classes:
        label = None
    diagnostics = (raw.get("diagnostics") or {}).get("phase") or {}
    confidence = float(answer.get("confidence", 0.0) or 0.0)
    label_mass = diagnostics.get("label_mass")
    return SystemOneResult(
        label=label,
        probabilities=probabilities,
        confidence=confidence,
        label_mass=None if label_mass is None else float(label_mass),
        usage=raw.get("usage") or {},
        raw=raw,
        latency_s=latency_s,
        error=None if label is not None else "missing or invalid phase choice",
    )


class SystemOneBackend:
    def __init__(
        self, base_url: str, model: str, timeout: float = 120.0, cache_salt: str | None = None
    ):
        self.url = base_url.rstrip("/") + "/v1/systemone"
        self.model = model
        self.timeout = timeout
        self.cache_salt = cache_salt
        self.client = httpx.Client(timeout=timeout)

    def classify(
        self,
        *,
        images: list[Path],
        prompt: str,
        instructions: str,
        criteria: dict[str, str],
        classes: list[str],
        image_labels: list[str] | None = None,
        reference_style: str = "indexed",
    ) -> SystemOneResult:
        payload = build_request(
            model=self.model,
            images=images,
            prompt=prompt,
            instructions=instructions,
            criteria=criteria,
            cache_salt=self.cache_salt,
            image_labels=image_labels,
            reference_style=reference_style,
        )

        start = time.perf_counter()
        try:
            response = self.client.post(self.url, json=payload)
            response.raise_for_status()
            return parse_response(response.json(), classes, time.perf_counter() - start)
        except Exception as exc:
            return SystemOneResult(
                label=None,
                probabilities=dict.fromkeys(classes, 0.0),
                confidence=0.0,
                label_mass=None,
                usage={},
                raw={},
                latency_s=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        self.client.close()
