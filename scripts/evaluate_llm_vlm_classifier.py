"""Evaluate the VLM tagger's cell-cycle phase classification on the 5-class test split.

Mirrors the artifact layout of scripts/evaluate_llm_mitosis_classifier.py (SystemOne) so the
two approaches can be compared directly: ``raw.jsonl``, ``predictions.npz``, ``results.csv``,
``metrics.json``, ``summary.json``, ``plots/classification_report.txt`` and
``plots/confusion_matrix.png``.  The full VLM tag document for every image is additionally
written under ``tags/`` (mirroring the dataset layout) for downstream diffuser conditioning.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from torchvision.datasets import ImageFolder

try:
    from scripts.utils.classifier_metrics import build_metrics, write_report_artifacts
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
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.utils.classifier_metrics import build_metrics, write_report_artifacts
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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets/crops/mitosis_phase5/test"
DEFAULT_TAXONOMY = ROOT / "scripts/utils/vlm_taxonomy.json"
DEFAULT_MODEL = DEFAULT_VLM_MODEL


def read_done(path: Path, retry_errors: bool = False) -> dict[int, dict]:
    """Index the completed rows of ``raw.jsonl``; the last row written for an index wins.

    Malformed trailing lines (a run killed mid-write) are dropped so the affected image is
    retried.  With ``retry_errors`` the same happens for rows that recorded an error.
    """
    done: dict[int, dict] = {}
    if not path.exists():
        return done
    lines = path.read_text().splitlines()
    for position, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if position != len(lines) - 1:
                raise ValueError(f"{path}: malformed JSON on line {position + 1}") from None
            break
        if retry_errors and row.get("error") is not None:
            continue
        done[int(row["index"])] = row
    return done


def extract_prediction(
    result_tags: dict[str, Any], classes: list[str]
) -> tuple[str | None, float | None]:
    dynamics = result_tags.get("chromosome_and_nuclear_dynamics")
    if not isinstance(dynamics, dict):
        return None, None
    label = dynamics.get("mitotic_phase")
    if label not in classes:
        label = None
    raw_conf = dynamics.get("classification_confidence")
    confidence: float | None = None
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
        confidence = min(1.0, max(0.0, float(raw_conf)))
    return label, confidence


def evaluate_one(
    index: int,
    sample: tuple[str, int],
    backend: VLMBackend,
    taxonomy: dict[str, Any],
    classes: list[str],
    dataset: Path,
    tags_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    path, target = sample
    refs = (
        sample_references(
            dataset.parent,
            args.reference_count,
            classes=classes,
            seed=args.sample_seed,
            order=args.reference_order,
            index=index,
            resample=args.reference_resample,
        )
        if args.reference_count > 0
        else []
    )
    result = backend.tag(
        image=Path(path),
        system=SYSTEM_CONTEXT,
        prompt=PHASE_PROMPT,
        instructions=TAGGING_INSTRUCTIONS,
        taxonomy=taxonomy,
        references=build_reference_messages(refs),
        temperature=args.temperature,
        seed=args.seed,
        thinking=args.thinking,
        max_tokens=args.max_tokens,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        top_p=args.top_p,
    )
    label, confidence = extract_prediction(result.tags, classes)
    error = result.error
    if error is None and label is None:
        error = "missing or invalid mitotic_phase"
    if error is None and confidence is None:
        error = "missing classification_confidence"
    pred = classes.index(label) if label in classes else len(classes)
    probs = [0.0] * len(classes)
    if label in classes:
        probs[pred] = 1.0
    tag_file: str | None = None
    if error is None:
        out_path = (tags_root / Path(path).relative_to(dataset.parent)).with_suffix(".json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result.tags, indent=2, ensure_ascii=False) + "\n")
        tag_file = str(out_path)
    return {
        "index": index,
        "file": str(path),
        "basename": Path(path).name,
        "endpoint": backend.url,
        "model": backend.model,
        "y_true": int(target),
        "y_pred": pred,
        "label": label,
        "probabilities": probs,
        "confidence": confidence,
        "label_mass": None,
        "usage": result.usage,
        "latency_s": result.latency_s,
        "error": error,
        "reference_files": [str(p) for p, _ in refs],
        "tag_file": tag_file,
        "tags": result.tags,
        "raw": result.raw,
    }


def stratified_samples(dataset: ImageFolder, classes: list[str], per_class: int, seed: int):
    rng = random.Random(seed)
    by_class: dict[int, list] = {}
    for sample in dataset.samples:
        by_class.setdefault(sample[1], []).append(sample)
    samples = []
    for cls_idx in range(len(classes)):
        pool = sorted(by_class.get(cls_idx, []), key=lambda s: s[0])
        samples.extend(rng.sample(pool, min(per_class, len(pool))))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the OpenAI-compatible VLM tagger on the 5-class test split."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "experiments/mitosis_classifier/phase5_llm_vlm"
    )
    parser.add_argument("--base-url", default=os.environ.get("VLM_BASE_URL", DEFAULT_VLM_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-class", type=int, help="stratified evaluation: N samples per class")
    parser.add_argument("--sample-seed", type=int, default=1234)
    parser.add_argument("--reference-count", type=int, default=0)
    parser.add_argument("--reference-order", choices=["class", "shuffled"], default="class")
    parser.add_argument("--reference-resample", action="store_true")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1500,
        help="Cap generation length; structured tag output needs roughly 400-600 tokens",
    )
    parser.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Remove the free-form reasoning field for faster, non-truncated VLM JSON on vLLM",
    )
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=None,
        help="Penalize tokens by count in the response (breaks repetition loops)",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        help="Penalize tokens already present in the response",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Penalize any token already generated (OpenAI-style, >1 penalises)",
    )
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling mass")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-errors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --resume, re-queue rows that recorded an error instead of keeping them",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    taxonomy = json.loads(args.taxonomy.read_text())
    if args.no_reasoning:
        taxonomy.pop("properties", {}).pop("reasoning", None)
        taxonomy["required"] = [
            name for name in taxonomy.get("required", []) if name != "reasoning"
        ]
    dataset = ImageFolder(args.dataset)
    classes = list(dataset.classes)
    if sorted(classes) != sorted(PHASE_CRITERIA):
        raise ValueError(f"dataset classes {classes} differ from rubric classes {PHASE_CRITERIA}")
    samples = list(dataset.samples)
    if args.per_class:
        samples = stratified_samples(dataset, classes, args.per_class, args.sample_seed)
    elif args.limit is not None:
        samples = samples[: args.limit]
    mode = "few-shot" if args.reference_count > 0 else "zero-shot"
    print(f"model={args.model} endpoint={args.base_url}/v1/chat/completions mode={mode}")
    print(
        f"dataset={args.dataset} classes={classes} samples={len(samples)} "
        f"references/class={args.reference_count} order={args.reference_order} "
        f"resample={args.reference_resample} thinking={args.thinking} "
        f"no_reasoning={args.no_reasoning} max_tokens={args.max_tokens}"
    )
    if args.dry_run:
        return

    tags_root = args.out / "tags"
    args.out.mkdir(parents=True, exist_ok=True)
    tags_root.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / "raw.jsonl"
    kept = read_done(raw_path, retry_errors=False) if args.resume else {}
    done = read_done(raw_path, retry_errors=args.retry_errors) if args.resume else {}
    requeued_errors = len(kept) - len(done)
    if args.resume:
        print(f"resume: {len(done)} rows kept, {requeued_errors} errored rows re-queued")
    pending = [(i, sample) for i, sample in enumerate(samples) if i not in done]
    lock = threading.Lock()
    backend = VLMBackend(args.base_url, args.model, args.timeout)
    try:
        with raw_path.open("a") as raw_file:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futures = {
                    pool.submit(
                        evaluate_one,
                        i,
                        sample,
                        backend,
                        taxonomy,
                        classes,
                        args.dataset,
                        tags_root,
                        args,
                    ): i
                    for i, sample in pending
                }
                for future in as_completed(futures):
                    row = future.result()
                    done[row["index"]] = row
                    with lock:
                        raw_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        raw_file.flush()
                    print(
                        f"{len(done)}/{len(samples)} {row['basename']} -> "
                        f"{row['label'] or 'ERROR'} (conf={row['confidence']})"
                    )
    finally:
        backend.close()

    rows = [done[i] for i in range(len(samples))]
    y_true = np.asarray([row["y_true"] for row in rows])
    y_pred = np.asarray([row["y_pred"] for row in rows])
    probs = np.asarray([row["probabilities"] for row in rows], dtype=np.float32)
    confidence = np.asarray(
        [np.nan if row["confidence"] is None else row["confidence"] for row in rows],
        dtype=np.float32,
    )
    np.savez_compressed(
        args.out / "predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        confidence=confidence,
        files=np.asarray([row["file"] for row in rows]),
        classes=np.asarray(classes),
    )
    errors = sum(row["error"] is not None for row in rows)
    usage_keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    usage = {key: sum((row["usage"] or {}).get(key, 0) for row in rows) for key in usage_keys}
    correct = y_true == y_pred
    valid_confidence = np.asarray(
        [np.nan if row["confidence"] is None else row["confidence"] for row in rows],
        dtype=np.float64,
    )
    conf_by_group = {}
    for name, mask in (("correct", correct), ("incorrect", ~correct)):
        values = valid_confidence[mask & np.isfinite(valid_confidence)]
        if values.size:
            conf_by_group[name] = {
                "n": int(values.size),
                "mean": float(values.mean()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
    metadata = {
        "backend": "vlm_chat_completions",
        "mode": mode,
        "endpoint": args.base_url,
        "model": args.model,
        "taxonomy": str(args.taxonomy),
        "dataset": str(args.dataset),
        "n_samples": len(rows),
        "n_errors": errors,
        "mean_latency_s": float(np.mean([row["latency_s"] for row in rows])),
        "usage": usage,
        "thinking": args.thinking,
        "no_reasoning": args.no_reasoning,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "frequency_penalty": args.frequency_penalty,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "top_p": args.top_p,
        "reference_count_per_class": args.reference_count,
        "reference_order": args.reference_order,
        "reference_resample": args.reference_resample,
        "row_endpoints": dict(Counter(row.get("endpoint", "unrecorded") for row in rows)),
        "row_models": dict(Counter(row.get("model", "unrecorded") for row in rows)),
        "requeued_errors": requeued_errors,
        "confidence_is_self_reported": True,
        "confidence_by_correctness": conf_by_group,
        "mean_confidence": (
            float(np.nanmean(valid_confidence)) if np.isfinite(valid_confidence).any() else None
        ),
        "invalid_prediction_index": len(classes),
    }
    metrics = build_metrics(y_true, y_pred, classes, metadata=metadata)
    if args.bootstrap != 500:
        metrics["bootstrap_ci"] = None
    write_report_artifacts(args.out, y_true, y_pred, classes, metrics)
    with (args.out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "y_true", "y_pred", "label", "confidence", "latency_s", "error"]
        )
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
    (args.out / "summary.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
