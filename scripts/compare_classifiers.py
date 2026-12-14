from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from scripts.utils.classifier_metrics import CI_METRICS, metric_values
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.utils.classifier_metrics import CI_METRICS, metric_values


def load_run(path: Path):
    z = np.load(path / "predictions.npz", allow_pickle=False)
    metrics = json.loads((path / "metrics.json").read_text())
    files = [str(x) for x in z["files"]] if "files" in z else None
    return z, metrics, files


def paired_bootstrap(y_true, pred_a, pred_b, classes, n_boot=500, seed=1234):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    groups = [np.flatnonzero(y_true == c) for c in range(len(classes))]
    values = {key: [] for key in CI_METRICS}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups if len(g)])
        a = metric_values(y_true[idx], pred_a[idx], classes)
        b = metric_values(y_true[idx], pred_b[idx], classes)
        for key in CI_METRICS:
            values[key].append(b[key] - a[key])
    return {
        key: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for key, v in values.items()
    }


def per_class_f1(y_true, y_pred, class_index):
    tp = int(((y_true == class_index) & (y_pred == class_index)).sum())
    fp = int(((y_true != class_index) & (y_pred == class_index)).sum())
    fn = int(((y_true == class_index) & (y_pred != class_index)).sum())
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two classifier prediction artifacts.")
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    za, ma, files_a = load_run(args.a)
    zb, mb, files_b = load_run(args.b)
    classes = list(ma["classes"])
    if list(mb["classes"]) != classes:
        raise ValueError("class lists differ")
    if files_a is not None and files_b is not None:
        order_b = {name: i for i, name in enumerate(files_b)}
        if set(files_a) != set(files_b):
            raise ValueError("prediction files differ")
        idx = np.asarray([order_b[name] for name in files_a])
        y_true_b = zb["y_true"][idx]
        pred_b = zb["y_pred"][idx]
    else:
        y_true_b, pred_b = zb["y_true"], zb["y_pred"]
    if not np.array_equal(za["y_true"], y_true_b):
        raise ValueError("true labels differ")
    y_true, pred_a = za["y_true"], za["y_pred"]
    result = {
        "a": {"path": str(args.a), "metrics": metric_values(y_true, pred_a, classes)},
        "b": {"path": str(args.b), "metrics": metric_values(y_true, pred_b, classes)},
        "delta_b_minus_a_ci": paired_bootstrap(y_true, pred_a, pred_b, classes, args.bootstrap),
        "per_class_f1_delta": {},
    }
    for i, name in enumerate(classes):
        result["per_class_f1_delta"][name] = per_class_f1(y_true, pred_b, i) - per_class_f1(
            y_true, pred_a, i
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# Classifier comparison",
        "",
        f"A: `{args.a}`",
        f"B: `{args.b}`",
        "",
        "| Metric | A | B |",
        "|---|---:|---:|",
    ]
    for key in result["a"]["metrics"]:
        if key in result["b"]["metrics"]:
            lines.append(
                f"| {key} | {result['a']['metrics'][key]:.4f} | {result['b']['metrics'][key]:.4f} |"
            )
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
