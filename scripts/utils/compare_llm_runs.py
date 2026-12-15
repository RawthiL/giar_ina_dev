"""Compare classifier evaluation runs on the intersection of their test files.

Every run directory must contain a ``predictions.npz`` written by the evaluation scripts
(``y_true``, ``y_pred``, ``files``, ``classes``).  Metrics are recomputed on the shared file
intersection so runs that used different sample budgets become directly comparable; full-split
metrics are echoed from each run's ``metrics.json`` when present.

Usage::

    uv run python scripts/utils/compare_llm_runs.py \
        --baseline experiments/mitosis_classifier/phase5_llm_systemone \
        --runs zero_shot=experiments/mitosis_classifier/phase5_llm_vlm_zero_shot \
        --runs few_shot=experiments/mitosis_classifier/phase5_llm_vlm_few_shot \
        --out experiments/mitosis_classifier/phase5_llm_vlm_comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from scripts.utils.classifier_metrics import metric_values
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.utils.classifier_metrics import metric_values

SUBSET_METRICS = (
    "macro_f1",
    "balanced_acc",
    "bin_f1",
    "mitotic_recall",
    "interphase_fpr",
    "mit_only_f1",
    "no_pro_f1",
)
SUMMARY_METRICS = tuple(f"test_{name}" for name in SUBSET_METRICS)


def load_run(run_dir: Path) -> dict:
    data = np.load(run_dir / "predictions.npz", allow_pickle=True)
    files = np.asarray([str(f) for f in data["files"]])
    classes = [str(c) for c in data["classes"]]
    run = {
        "dir": run_dir,
        "classes": classes,
        "files": files,
        "y_true": np.asarray(data["y_true"], dtype=np.int64),
        "y_pred": np.asarray(data["y_pred"], dtype=np.int64),
    }
    if "confidence" in data.files:
        run["confidence"] = np.asarray(data["confidence"], dtype=np.float64)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        run["full_metrics"] = json.loads(metrics_path.read_text())
    return run


def subset_metrics(run: dict, keep: np.ndarray, classes: list[str]) -> dict:
    y_true = run["y_true"][keep]
    y_pred = run["y_pred"][keep]
    values = metric_values(y_true, y_pred, classes)
    out = {
        "n": int(keep.sum()),
        "test_acc": float((y_true == y_pred).mean()),
        **{key: float(value) for key, value in values.items()},
    }
    per_class = {}
    for idx, name in enumerate(classes):
        mask = y_true == idx
        per_class[name] = float((y_pred[mask] == idx).mean()) if mask.any() else None
    out["per_class_recall"] = per_class
    if "confidence" in run:
        conf = run["confidence"][keep]
        correct = y_true == y_pred
        out["mean_confidence"] = float(np.nanmean(conf)) if np.isfinite(conf).any() else None
        for name, group in (("correct", correct), ("incorrect", ~correct)):
            values_conf = conf[group & np.isfinite(conf)]
            out[f"mean_confidence_{name}"] = float(values_conf.mean()) if values_conf.size else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline", type=Path, required=True, help="Run defining the shared files"
    )
    parser.add_argument("--runs", type=Path, action="append", default=[], required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    runs = [load_run(args.baseline), *[load_run(path) for path in args.runs]]
    names = [args.baseline.name, *[path.name for path in args.runs]]
    classes = runs[0]["classes"]
    for run, name in zip(runs[1:], names[1:], strict=True):
        if run["classes"] != classes:
            raise ValueError(f"{name} classes differ from baseline: {run['classes']} != {classes}")

    shared = set(runs[0]["files"])
    for run in runs[1:]:
        shared &= set(run["files"])
    if not shared:
        raise ValueError("no files shared between the baseline and the compared runs")

    comparison = {"shared_files": len(shared), "classes": classes, "runs": {}}
    print(f"shared test files: {len(shared)}")
    for name, run in zip(names, runs, strict=True):
        keep = np.isin(run["files"], list(shared))
        metrics = subset_metrics(run, keep, classes)
        full = run.get("full_metrics") or {}
        metrics["full_split"] = {key: full.get(key) for key in SUMMARY_METRICS if key in full}
        metrics["full_split_n"] = full.get("n_samples")
        comparison["runs"][name] = metrics
        print(f"\n== {name} (n={metrics['n']})")
        for key in ("test_acc", *SUBSET_METRICS):
            print(f"   {key:22s} {metrics[key]:.3f}")
        per_class = ", ".join(
            f"{cls}:{value:.2f}" if value is not None else f"{cls}:  -"
            for cls, value in metrics["per_class_recall"].items()
        )
        print(f"   per_class_recall       {per_class}")
        if metrics.get("mean_confidence") is not None:
            print(
                f"   confidence             mean={metrics['mean_confidence']:.3f} "
                f"correct={metrics.get('mean_confidence_correct')} "
                f"incorrect={metrics.get('mean_confidence_incorrect')}"
            )

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print(f"\nwrote {args.out / 'comparison.json'}")


if __name__ == "__main__":
    main()
