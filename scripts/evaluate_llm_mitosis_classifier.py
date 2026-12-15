from __future__ import annotations

import argparse
import csv
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from torchvision.datasets import ImageFolder

try:
    from scripts.utils.classifier_metrics import build_metrics, write_report_artifacts
    from scripts.utils.llm_systemone import SystemOneBackend
    from scripts.utils.mitosis_llm_context import systemone_prompt_config
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.utils.classifier_metrics import build_metrics, write_report_artifacts
    from scripts.utils.llm_systemone import SystemOneBackend
    from scripts.utils.mitosis_llm_context import systemone_prompt_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets/crops/mitosis_phase5/test"
DEFAULT_PROMPT = None
DEFAULT_MODEL = "Qwen3.8-27B-AWQ-INT4"


def load_prompt(path: Path | None) -> dict:
    if path is None:
        return systemone_prompt_config()
    cfg = yaml.safe_load(path.read_text()) or {}
    required = {"classes", "prompt", "criteria", "instructions"}
    missing = required - set(cfg)
    if missing:
        raise ValueError(f"prompt missing keys: {sorted(missing)}")
    if list(cfg["criteria"]) != list(cfg["classes"]):
        raise ValueError("criteria keys must be in the same order as classes")
    return cfg


class ReferenceBank:
    """Provides labeled reference sets for non-zero-shot SystemOne requests."""

    def __init__(
        self,
        dataset: Path,
        classes: list[str],
        count: int,
        seed: int = 1234,
        order: str = "class",
        resample: bool = False,
    ):
        self.classes = classes
        self.count = count
        self.seed = seed
        self.order = order
        self.resample = resample
        self.pools: dict[str, list[Path]] = {}
        train = dataset.parent / "train"
        for cls in classes:
            files = sorted(p for p in (train / cls).iterdir() if p.is_file())
            if len(files) < count:
                raise ValueError(f"not enough training references for {cls}")
            self.pools[cls] = files

    def _apply_order(self, refs: list[tuple[Path, str]], rng: random.Random):
        if self.order == "shuffled":
            rng.shuffle(refs)
        return refs

    def sample(self, index: int) -> list[tuple[Path, str]]:
        if not self.count:
            return []
        rng = random.Random(self.seed + index if self.resample else self.seed)
        refs: list[tuple[Path, str]] = []
        for cls in self.classes:
            picked = rng.sample(self.pools[cls], self.count)
            refs.extend((path, cls) for path in picked)
        return self._apply_order(refs, rng)

    def fixed(self) -> list[tuple[Path, str]]:
        return self.sample(0)


def classify_one(index, sample, bank, backend, cfg, classes, reference_style):
    path, target = sample
    refs = bank.sample(index)
    ref_paths = [ref for ref, _ in refs]
    image_labels = [label for _, label in refs] + [None]
    result = backend.classify(
        images=ref_paths + [Path(path)],
        prompt=cfg["prompt"],
        instructions=cfg["instructions"],
        criteria=cfg["criteria"],
        classes=classes,
        image_labels=image_labels,
        reference_style=reference_style,
    )
    pred = classes.index(result.label) if result.label in classes else len(classes)
    probs = [result.probabilities.get(name, 0.0) for name in classes]
    return {
        "index": index,
        "file": str(path),
        "basename": Path(path).name,
        "y_true": int(target),
        "y_pred": pred,
        "label": result.label,
        "probabilities": probs,
        "confidence": result.confidence,
        "label_mass": result.label_mass,
        "usage": result.usage,
        "latency_s": result.latency_s,
        "error": result.error,
        "reference_files": [str(p) for p, _ in refs],
        "raw": result.raw,
    }


def read_done(path: Path) -> dict[int, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[int(row["index"])] = row
    return done


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate vLLM SystemOne on the 5-class test split."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "experiments/mitosis_classifier/phase5_llm_systemone"
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("SYSTEMONE_BASE_URL", "http://127.0.0.1:9990")
    )
    parser.add_argument("--model", default=os.environ.get("SYSTEMONE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-class", type=int, help="stratified pilot: N samples per class")
    parser.add_argument("--sample-seed", type=int, default=1234)
    parser.add_argument("--reference-count", type=int)
    parser.add_argument(
        "--reference-style",
        choices=["indexed", "legend"],
        default="indexed",
        help="How references are described in the state JSON",
    )
    parser.add_argument(
        "--reference-order",
        choices=["class", "shuffled"],
        default="class",
        help="Reference ordering: grouped by class or shuffled per request",
    )
    parser.add_argument(
        "--reference-resample",
        action="store_true",
        help="Draw a fresh reference set per query instead of a fixed one",
    )
    parser.add_argument("--cache-salt")

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    cfg = load_prompt(args.prompt)
    classes = list(cfg["classes"])
    dataset = ImageFolder(args.dataset)
    if dataset.classes != classes:
        raise ValueError(f"dataset classes {dataset.classes} differ from prompt classes {classes}")
    reference_count = (
        args.reference_count
        if args.reference_count is not None
        else int(cfg.get("reference_count_per_class", 0))
    )
    bank = (
        ReferenceBank(
            args.dataset,
            classes,
            reference_count,
            seed=args.sample_seed,
            order=args.reference_order,
            resample=args.reference_resample,
        )
        if reference_count > 0
        else ReferenceBank(args.dataset, classes, 0)
    )
    refs = bank.fixed()
    samples = list(dataset.samples)
    if args.per_class:
        rng = random.Random(args.sample_seed)
        by_class: dict[int, list] = {}
        for sample in samples:
            by_class.setdefault(sample[1], []).append(sample)
        samples = []
        for cls_idx in range(len(classes)):
            pool = sorted(by_class.get(cls_idx, []), key=lambda s: s[0])
            samples.extend(rng.sample(pool, min(args.per_class, len(pool))))
    elif args.limit is not None:
        samples = samples[: args.limit]
    print(f"model={args.model} endpoint={args.base_url}/v1/systemone")
    print(
        f"dataset={args.dataset} classes={classes} samples={len(samples)} "
        f"references/class={reference_count} style={args.reference_style} "
        f"order={args.reference_order} resample={args.reference_resample}"
    )
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / "raw.jsonl"
    done = read_done(raw_path) if args.resume else {}
    pending = [(i, sample) for i, sample in enumerate(samples) if i not in done]
    lock = threading.Lock()
    backend = SystemOneBackend(args.base_url, args.model, args.timeout, args.cache_salt)
    try:
        with raw_path.open("a") as raw_file:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {
                    pool.submit(
                        classify_one,
                        i,
                        sample,
                        bank,
                        backend,
                        cfg,
                        classes,
                        args.reference_style,
                    ): i
                    for i, sample in pending
                }
                for future in as_completed(futures):
                    row = future.result()
                    done[row["index"]] = row
                    with lock:
                        raw_file.write(json.dumps(row) + "\n")
                        raw_file.flush()
                    print(
                        f"{len(done)}/{len(samples)} {row['basename']} -> {row['label'] or 'ERROR'}"
                    )
    finally:
        backend.close()

    rows = [done[i] for i in range(len(samples))]
    y_true = np.asarray([row["y_true"] for row in rows])
    y_pred = np.asarray([row["y_pred"] for row in rows])
    probs = np.asarray([row["probabilities"] for row in rows], dtype=np.float32)
    np.savez_compressed(
        args.out / "predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        files=np.asarray([row["file"] for row in rows]),
        classes=np.asarray(classes),
    )
    errors = sum(row["error"] is not None for row in rows)
    usage_keys = ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens")
    usage = {key: sum((row["usage"] or {}).get(key, 0) for row in rows) for key in usage_keys}
    metadata = {
        "backend": "vllm_systemone",
        "endpoint": args.base_url,
        "model": args.model,
        "dataset": str(args.dataset),
        "n_samples": len(rows),
        "n_errors": errors,
        "mean_latency_s": float(np.mean([row["latency_s"] for row in rows])),
        "usage": usage,
        "reference_style": args.reference_style,
        "reference_order": args.reference_order,
        "reference_resample": args.reference_resample,
        "reference_count_per_class": reference_count,
        "reference_files": [{"file": str(path), "phase": label} for path, label in refs],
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
