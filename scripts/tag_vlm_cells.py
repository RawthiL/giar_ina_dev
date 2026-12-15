from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from scripts.utils.llm_vlm import VLMBackend
    from scripts.utils.mitosis_llm_context import (
        DEFAULT_VLM_BASE_URL,
        DEFAULT_VLM_MODEL,
        PHASE_CRITERIA,
        PHASE_PROMPT,
        SYSTEM_CONTEXT,
        TAGGING_INSTRUCTIONS,
        build_reference_messages,
        sample_references,
    )
    from scripts.utils.vlm_tags import caption_for
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.utils.llm_vlm import VLMBackend
    from scripts.utils.mitosis_llm_context import (
        DEFAULT_VLM_BASE_URL,
        DEFAULT_VLM_MODEL,
        PHASE_CRITERIA,
        PHASE_PROMPT,
        SYSTEM_CONTEXT,
        TAGGING_INSTRUCTIONS,
        build_reference_messages,
        sample_references,
    )
    from scripts.utils.vlm_tags import caption_for

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "datasets/crops/vae_256"
DEFAULT_OUTPUT = ROOT / "datasets/crops/vae_256_vlm-tags"
DEFAULT_TAXONOMY = ROOT / "scripts/utils/vlm_taxonomy.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def load_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def phase_for(path: Path) -> str | None:
    for part in path.parts:
        if part in PHASE_CRITERIA:
            return part
    return None


def read_done(raw_path: Path) -> set[str]:
    done: set[str] = set()
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["file"])
    return done


def tag_one(
    index: int,
    image: Path,
    input_root: Path,
    output_root: Path,
    backend: VLMBackend,
    taxonomy: dict[str, Any],
    references: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    result = backend.tag(
        image=image,
        system=SYSTEM_CONTEXT,
        prompt=PHASE_PROMPT,
        instructions=TAGGING_INSTRUCTIONS,
        taxonomy=taxonomy,
        references=references,
        temperature=args.temperature,
        seed=args.seed,
        thinking=args.thinking,
        max_tokens=args.max_tokens,
    )
    relative = image.relative_to(input_root)
    json_path = (output_root / relative).with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    if result.error is None:
        json_path.write_text(json.dumps(result.tags, indent=2, ensure_ascii=False) + "\n")
        if args.caption:
            phase = phase_for(relative)
            if phase:
                tags = {}
                for section in result.tags.values():
                    if isinstance(section, dict):
                        tags.update(section)
                caption_path = json_path.with_suffix(".txt")
                caption_path.write_text(caption_for(phase, tags) + "\n")
    return {
        "index": index,
        "file": str(relative),
        "output": str(json_path.relative_to(output_root)),
        "latency_s": result.latency_s,
        "usage": result.usage,
        "error": result.error,
        "tags": result.tags,
        "raw": result.raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tag cell images with an OpenAI-compatible vision model."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--base-url", default=os.environ.get("VLM_BASE_URL", DEFAULT_VLM_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL))
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--references", type=int, default=0, metavar="N", help="N labeled references per phase"
    )
    parser.add_argument(
        "--reference-dataset", type=Path, help="Crop root containing train/tagged/<phase>"
    )
    parser.add_argument("--reference-order", choices=["class", "shuffled"], default="class")
    parser.add_argument("--reference-seed", type=int, default=1234)
    parser.add_argument("--reference-resample", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--caption", action="store_true")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1500,
        help="Cap generation length; structured tag output needs roughly 400-600 tokens",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    input_root = args.input if args.input.is_dir() else args.input.parent
    images = load_images(args.input)
    if args.limit is not None:
        images = images[: args.limit]
    taxonomy = json.loads(args.taxonomy.read_text())
    references: list[dict[str, Any]] = []
    if args.references:
        reference_dataset = args.reference_dataset or input_root
        refs = sample_references(
            reference_dataset,
            args.references,
            seed=args.reference_seed,
            order=args.reference_order,
            resample=args.reference_resample,
        )
        references = build_reference_messages(refs)
    print(f"model={args.model} endpoint={args.base_url}/v1/chat/completions")
    print(f"input={args.input} output={args.out} images={len(images)} references={args.references}")
    if args.dry_run:
        if not images:
            raise ValueError("no images found")
        print(
            json.dumps(
                {"model": args.model, "messages": len(references) + 2, "thinking": args.thinking}
            )
        )
        return
    if not images:
        raise ValueError("no images found")

    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / "raw.jsonl"
    done = read_done(raw_path) if args.resume else set()
    pending = [
        (i, image)
        for i, image in enumerate(images)
        if str(image.relative_to(input_root)) not in done
    ]
    lock = threading.Lock()
    backend = VLMBackend(args.base_url, args.model, args.timeout)
    rows: list[dict[str, Any]] = []
    try:
        with raw_path.open("a") as raw_file:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futures = {
                    pool.submit(
                        tag_one, i, image, input_root, args.out, backend, taxonomy, references, args
                    ): i
                    for i, image in pending
                }
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    with lock:
                        raw_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        raw_file.flush()
                    print(f"{len(rows)}/{len(pending)} {row['file']} -> {row['error'] or 'OK'}")
    finally:
        backend.close()
    summary = {
        "endpoint": args.base_url,
        "model": args.model,
        "input": str(args.input),
        "output": str(args.out),
        "n_images": len(images),
        "n_processed": len(rows),
        "n_errors": sum(row["error"] is not None for row in rows),
        "mean_latency_s": sum(row["latency_s"] for row in rows) / len(rows) if rows else 0.0,
        "references_per_phase": args.references,
        "thinking": args.thinking,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
