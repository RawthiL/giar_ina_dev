from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

CI_METRICS = ("macro_f1", "balanced_acc", "mit_only_f1", "bin_f1", "no_pro_f1")
CELL_CYCLE_ORDER = ["interphase", "prophase", "metaphase", "anaphase", "telophase"]


def display_order(class_names: list[str]) -> tuple[list[str], list[int]]:
    ordered = sorted(
        class_names,
        key=lambda c: (
            CELL_CYCLE_ORDER.index(c) if c in CELL_CYCLE_ORDER else len(CELL_CYCLE_ORDER),
            c,
        ),
    )
    return ordered, [class_names.index(c) for c in ordered]


def metric_values(y_true, y_pred, class_names: list[str]) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    k = len(class_names)
    per_f1 = []
    recalls = []
    for i in range(k):
        tp = int(((y_true == i) & (y_pred == i)).sum())
        fp = int(((y_true != i) & (y_pred == i)).sum())
        fn = int(((y_true == i) & (y_pred != i)).sum())
        per_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        recalls.append(tp / int((y_true == i).sum()) if (y_true == i).sum() else 0.0)
    ii = class_names.index("interphase")
    mit = [i for i in range(k) if i != ii]
    pro = class_names.index("prophase") if "prophase" in class_names else -1
    mit_true = np.isin(y_true, mit)
    mit_pred = np.isin(y_pred, mit)
    n_inter = int((y_true == ii).sum())
    tp_b = int((mit_true & mit_pred).sum())
    fp_b = int((~mit_true & mit_pred).sum())
    fn_b = int((mit_true & ~mit_pred).sum())
    prec_b = tp_b / (tp_b + fp_b) if tp_b + fp_b else 0.0
    rec_b = tp_b / (tp_b + fn_b) if tp_b + fn_b else 0.0
    bin_f1 = 2 * prec_b * rec_b / (prec_b + rec_b) if prec_b + rec_b else 0.0
    mit_f1 = []
    for i in mit:
        tp = int(((y_true == i) & (y_pred == i)).sum())
        fp = int(((y_true != i) & (y_pred == i)).sum())
        fn = int(((y_true == i) & (y_pred != i)).sum())
        mit_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    no_pro = [i for i in mit if i != pro]
    return {
        "macro_f1": float(np.mean(per_f1)),
        "balanced_acc": float(np.mean(recalls)),
        "mit_only_f1": float(np.mean(mit_f1)),
        "bin_f1": float(bin_f1),
        "no_pro_f1": float(np.mean([per_f1[i] for i in no_pro])),
        "mitotic_recall": float(rec_b),
        "interphase_fpr": float(fp_b / n_inter) if n_inter else 0.0,
    }


def bootstrap_ci(y_true, y_pred, class_names: list[str], n_boot: int = 500, seed: int = 1234):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.asarray(y_true) == c) for c in range(len(class_names))]
    samples = {key: [] for key in CI_METRICS}
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(group, len(group), replace=True) for group in groups if len(group)]
        )
        values = metric_values(np.asarray(y_true)[idx], np.asarray(y_pred)[idx], class_names)
        for key in CI_METRICS:
            samples[key].append(values[key])
    return {
        key: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
        for key, values in samples.items()
    }


def build_metrics(y_true, y_pred, classes: list[str], *, metadata: dict | None = None):
    k = len(classes)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(k)), zero_division=0
    )
    values = metric_values(y_true, y_pred, classes)
    metrics = {
        "classes": classes,
        "test_acc": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "test_macro_f1": float(f1.mean()),
        "test_balanced_acc": float(r.mean()),
        "per_class_f1": dict(zip(classes, map(float, f1), strict=True)),
        "per_class_precision": dict(zip(classes, map(float, p), strict=True)),
        "per_class_recall": dict(zip(classes, map(float, r), strict=True)),
        "per_class_support": dict(zip(classes, map(int, support), strict=True)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(k))).tolist(),
        **{f"test_{key}": value for key, value in values.items()},
        "bootstrap_ci": bootstrap_ci(y_true, y_pred, classes),
    }
    if metadata:
        metrics.update(metadata)
    return metrics


def write_report_artifacts(run_dir: Path, y_true, y_pred, classes: list[str], metrics: dict):
    plots = run_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    ordered_names, perm = display_order(classes)
    (plots / "classification_report.txt").write_text(
        classification_report(
            y_true,
            y_pred,
            labels=perm,
            target_names=ordered_names,
            zero_division=0,
        )
    )
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix as _cm

        cm = _cm(y_true, y_pred, labels=perm, normalize="true")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt=".1%",
            cmap="Blues",
            xticklabels=ordered_names,
            yticklabels=ordered_names,
            ax=ax,
        )
        ax.set_title("Normalized Confusion Matrix (Recall per row)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.tight_layout()
        fig.savefig(plots / "confusion_matrix.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
