from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from scripts.utils.llm_systemone import image_data_url


@dataclass(frozen=True)
class VLMTagResult:
    tags: dict[str, Any]
    usage: dict[str, Any]
    raw: dict[str, Any]
    latency_s: float
    error: str | None = None


def build_messages(
    *,
    system: str,
    prompt: str,
    instructions: str,
    image: Path,
    references: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    messages = [{"role": "system", "content": system}]
    if references:
        messages.extend(references)
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{prompt}\n\n{instructions}"},
                {"type": "image_url", "image_url": {"url": image_data_url(image)}},
            ],
        }
    )
    return messages


def build_request(
    *,
    model: str,
    messages: list[dict[str, Any]],
    taxonomy: dict[str, Any],
    temperature: float = 0.0,
    seed: int | None = 42,
    thinking: bool = False,
    max_tokens: int | None = 1500,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    logit_bias: dict[int, float] | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "cell_tags", "strict": True, "schema": taxonomy},
        },
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if seed is not None:
        payload["seed"] = seed
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repetition_penalty is not None:
        payload["repetition_penalty"] = repetition_penalty
    if top_p is not None:
        payload["top_p"] = top_p
    return payload


def parse_response(raw: dict[str, Any], latency_s: float) -> VLMTagResult:
    choice = (raw.get("choices") or [{}])[0]
    finish_reason = choice.get("finish_reason")
    content = (choice.get("message") or {}).get("content") or ""
    try:
        tags = json.loads(content)
        if not isinstance(tags, dict):
            raise ValueError("response JSON must be an object")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return VLMTagResult(
            tags={},
            usage=raw.get("usage") or {},
            raw=raw,
            latency_s=latency_s,
            error=f"invalid structured response ({finish_reason}): {exc}",
        )
    error = None
    if finish_reason == "length":
        error = "response truncated at max_tokens (finish_reason=length)"
    return VLMTagResult(
        tags=tags,
        usage=raw.get("usage") or {},
        raw=raw,
        latency_s=latency_s,
        error=error,
    )


class VLMBackend:
    def __init__(self, base_url: str, model: str, timeout: float = 180.0):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.client = httpx.Client(timeout=timeout)

    def tag(
        self,
        *,
        image: Path,
        system: str,
        prompt: str,
        instructions: str,
        taxonomy: dict[str, Any],
        references: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        seed: int | None = 42,
        thinking: bool = False,
        max_tokens: int | None = 1500,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        top_p: float | None = None,
        logit_bias: dict[int, float] | None = None,
    ) -> VLMTagResult:
        payload = build_request(
            model=self.model,
            messages=build_messages(
                system=system,
                prompt=prompt,
                instructions=instructions,
                image=image,
                references=references,
            ),
            taxonomy=taxonomy,
            temperature=temperature,
            seed=seed,
            thinking=thinking,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            top_p=top_p,
            logit_bias=logit_bias,
        )
        start = time.perf_counter()
        try:
            response = self.client.post(self.url, json=payload)
            response.raise_for_status()
            return parse_response(response.json(), time.perf_counter() - start)
        except Exception as exc:
            return VLMTagResult(
                tags={},
                usage={},
                raw={},
                latency_s=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        self.client.close()
