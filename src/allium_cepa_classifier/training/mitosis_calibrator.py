"""Post-hoc calibration (vector scaling) for the cell-phase (mitosis) classifier.

Mirrors ``training/calibrator.py`` for the binary classifier: the temperature is one value
per class, fitted on the validation split logits, so the argmax (and every accuracy/F1
metric) is untouched and only the reported probabilities change.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
import torch
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from allium_cepa_classifier.config.mitosis_phase_config import MitosisPhaseConfig
from allium_cepa_classifier.training.calibrator import (
    CalibratedClassifier,
    collect_logits,
    expected_calibration_error,
    fit_temperature_vector,
    plot_reliability_diagrams,
    softmax_np,
)
from allium_cepa_classifier.training.model_builder import build_model

matplotlib.use("Agg")

log = logging.getLogger(__name__)

CONFIG_CANDIDATES = ("config.yaml", "used_config.yaml")


def resolve_config_path(run_dir: Path, config_path: Path | None = None) -> Path:
    """Explicit config wins; otherwise the canonical config, then a sweep cell snapshot."""
    if config_path is not None:
        if not Path(config_path).exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        return Path(config_path)
    for name in CONFIG_CANDIDATES:
        candidate = run_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No {' or '.join(CONFIG_CANDIDATES)} in {run_dir}; pass --config explicitly."
    )


def _class_names(ckpt: dict) -> list[str]:
    return [k for k, v in sorted(ckpt["class_to_idx"].items(), key=lambda x: x[1])]


def _load_base_model(
    ckpt: dict, cfg: MitosisPhaseConfig, device: torch.device
) -> tuple[torch.nn.Module, int]:
    """Rebuild the phase classifier from the checkpoint (also accepts a calibrated one)."""
    num_classes = int(ckpt["num_classes"])
    model_cfg = cfg.model.model_copy(update={"pretrained": False})
    model = build_model(model_cfg, num_classes=num_classes).to(device)

    state = ckpt["model_state_dict"]
    if any(k.startswith("base_model.") for k in state):
        state = {
            k[len("base_model.") :]: v for k, v in state.items() if k.startswith("base_model.")
        }
        log.info("Checkpoint is already calibrated; refitting the temperature from scratch.")
    model.load_state_dict(state)
    model.eval()
    return model, num_classes


def run_mitosis_calibration(
    run_dir: Path, config_path: Path | None = None, n_bins: int = 10
) -> dict:
    """
    Loads run_dir/weights/classifier.pt plus its config (validation split = calibration set).
    Writes weights/classifier_calibrated.pt, plots/reliability_diagram.png and
    calibration_metrics.json. Returns the calibration metrics.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    ckpt_path = run_dir / "weights" / "classifier.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing trained weights: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    cfg_path = resolve_config_path(Path(run_dir), config_path)
    cfg = MitosisPhaseConfig.from_yaml(cfg_path)
    log.info(f"Loaded config {cfg_path}")

    model, num_classes = _load_base_model(ckpt, cfg, device)
    log.info(f"Loaded model from {ckpt_path} ({num_classes} classes)")

    image_size = ckpt.get("image_size")
    normalize_mean = ckpt.get("normalize_mean", cfg.data.normalize_mean)
    normalize_std = ckpt.get("normalize_std", cfg.data.normalize_std)
    class_names = _class_names(ckpt)
    if sorted(class_names) != sorted(cfg.data.classes):
        raise ValueError(
            f"Checkpoint classes {class_names} do not match config classes {cfg.data.classes}"
        )

    eval_tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std),
        ]
    )
    val_dir = cfg.data.crops_dir / "validation"
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tfm)
    if val_ds.classes != class_names:
        raise ValueError(
            f"Validation folder order {val_ds.classes} does not match checkpoint "
            f"class order {class_names} (folder names must equal the class names)"
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    log.info(f"Calibration samples ({val_dir}): {len(val_ds)}")

    logits, labels = collect_logits(model, val_loader, device)
    optimal_T = fit_temperature_vector(logits, labels)
    log.info(
        "Optimal temperature vector: "
        + ", ".join(f"{n}={optimal_T[i]:.3f}" for i, n in enumerate(class_names))
    )

    probs_before = softmax_np(logits)
    probs_after = softmax_np(logits / optimal_T)
    ece_before = expected_calibration_error(probs_before, labels, n_bins=n_bins)
    ece_after = expected_calibration_error(probs_after, labels, n_bins=n_bins)
    nll_before = float(log_loss(labels, probs_before, labels=list(range(num_classes))))
    nll_after = float(log_loss(labels, probs_after, labels=list(range(num_classes))))
    log.info(f"ECE before: {ece_before:.4f}  after: {ece_after:.4f}")
    log.info(f"NLL  before: {nll_before:.4f}  after: {nll_after:.4f}")

    calibrated_model = CalibratedClassifier(model, optimal_T).to(device)
    calibrated_model.eval()

    cal_ckpt_path = run_dir / "weights" / "classifier_calibrated.pt"
    torch.save(
        {
            "model_state_dict": calibrated_model.state_dict(),
            "temperature": optimal_T.tolist(),
            "num_classes": num_classes,
            "timm_model_name": ckpt.get("timm_model_name", cfg.model.arch),
            "image_size": image_size,
            "class_to_idx": ckpt["class_to_idx"],
            "normalize_mean": normalize_mean,
            "normalize_std": normalize_std,
        },
        cal_ckpt_path,
    )
    log.info(f"Saved calibrated checkpoint: {cal_ckpt_path}")

    plot_reliability_diagrams(
        probs_before,
        probs_after,
        labels,
        class_names,
        run_dir / "plots" / "reliability_diagram.png",
        n_bins=n_bins,
    )

    cal_metrics = {
        "classes": class_names,
        "n_calibration_samples": int(len(labels)),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "temperature": optimal_T.tolist(),
        "temperature_by_class": {n: float(optimal_T[i]) for i, n in enumerate(class_names)},
    }
    (run_dir / "calibration_metrics.json").write_text(json.dumps(cal_metrics, indent=2))
    log.info(f"Wrote {run_dir / 'calibration_metrics.json'}")

    return cal_metrics
