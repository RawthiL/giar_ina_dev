"""Tests for the cell-phase (mitosis) classifier calibration helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from sklearn.metrics import log_loss
from torch import nn

from allium_cepa_classifier.config.mitosis_phase_config import (
    MitosisDataConfig,
    MitosisPhaseConfig,
)
from allium_cepa_classifier.training import mitosis_calibrator
from allium_cepa_classifier.training.calibrator import (
    expected_calibration_error,
    fit_temperature_vector,
    softmax_np,
)
from allium_cepa_classifier.training.mitosis_calibrator import (
    resolve_config_path,
    run_mitosis_calibration,
)

ALL5 = ["interphase", "prophase", "metaphase", "anaphase", "telophase"]
IMG = 8


def test_softmax_np_rows_sum_to_one():
    probs = softmax_np(np.array([[2.0, 0.0, -2.0], [100.0, 0.0, 0.0]]))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.isfinite(probs).all()


def test_fit_temperature_vector_fixes_overconfidence():
    rng = np.random.default_rng(0)
    n = 600
    labels = rng.integers(0, 5, size=n)
    logits = np.full((n, 5), -5.0)
    preds = np.where(rng.random(n) < 0.8, labels, (labels + 1) % 5)  # confidently wrong on 20%
    logits[np.arange(n), preds] += 25.0
    temp = fit_temperature_vector(logits, labels)
    assert temp.shape == (5,)
    assert (temp > 1.0).all()
    nll_before = log_loss(labels, softmax_np(logits), labels=list(range(5)))
    nll_after = log_loss(labels, softmax_np(logits / temp), labels=list(range(5)))
    assert nll_after < nll_before
    assert expected_calibration_error(
        softmax_np(logits / temp), labels
    ) < expected_calibration_error(softmax_np(logits), labels)


def test_vector_scaling_preserves_argmax():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(200, 5)) * 3
    labels = logits.argmax(axis=1)
    temp = fit_temperature_vector(logits, labels)
    assert np.array_equal(logits.argmax(axis=1), (logits / temp).argmax(axis=1))


def test_resolve_config_path(tmp_path):
    (tmp_path / "used_config.yaml").write_text("data: {}\n")
    assert resolve_config_path(tmp_path) == tmp_path / "used_config.yaml"
    (tmp_path / "config.yaml").write_text("data: {}\n")
    assert resolve_config_path(tmp_path) == tmp_path / "config.yaml"
    explicit = tmp_path / "other.yaml"
    explicit.write_text("data: {}\n")
    assert resolve_config_path(tmp_path, explicit) == explicit
    with pytest.raises(FileNotFoundError):
        resolve_config_path(tmp_path / "missing", explicit / "nope.yaml")


CLASS_INDEX = {c: i for i, c in enumerate(sorted(ALL5))}


class _TinyNet(nn.Module):
    """Stand-in for BackboneWithHead so the test does not build a timm backbone."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.net = nn.Flatten()
        self.head = nn.Linear(3 * IMG * IMG, num_classes)

    def forward(self, x):
        return self.head(self.net(x))


def _make_net(num_classes: int, gap: float = 20.0) -> nn.Module:
    """Overconfident lookup net: the bright pixel at column c drives class c."""
    net = _TinyNet(num_classes)
    with torch.no_grad():
        # Flattened index of arr[0, c, 0] (channel 0, row 0, col c) is exactly c.
        net.head.weight.zero_()
        net.head.weight[torch.arange(num_classes), torch.arange(num_classes)] = gap / 2
        net.head.bias.fill_(-gap / 2)
    return net


def _write_crops(root, per_class: int, wrong_every: int = 4):
    """One bright anchor pixel per image; every ``wrong_every``-th image uses another class's."""
    for cls, idx in CLASS_INDEX.items():
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            anchor = (idx + 1) % len(CLASS_INDEX) if i % wrong_every == wrong_every - 1 else idx
            arr = np.zeros((IMG, IMG, 3), dtype=np.uint8)
            arr[0, anchor, 0] = 255
            Image.fromarray(arr).save(d / f"{cls}_{i}.png")


def _setup_run(tmp_path, per_class: int, gap: float = 20.0):
    run_dir = tmp_path / "run"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "plots").mkdir(parents=True)
    crops = tmp_path / "crops"
    _write_crops(crops / "validation", per_class)
    cfg = MitosisPhaseConfig(
        experiment_name="t",
        data=MitosisDataConfig(
            classes=ALL5,
            crops_dir=crops,
            batch_size=4,
            normalize_mean=[0.0] * 3,
            normalize_std=[1.0] * 3,
        ),
    )
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    torch.save(
        {
            "model_state_dict": _make_net(len(ALL5), gap).state_dict(),
            "timm_model_name": "efficientnet_b2",
            "num_classes": len(ALL5),
            "image_size": (IMG, IMG),
            "class_to_idx": CLASS_INDEX,
            "normalize_mean": [0.0] * 3,
            "normalize_std": [1.0] * 3,
        },
        run_dir / "weights" / "classifier.pt",
    )
    return run_dir, cfg


def test_run_mitosis_calibration_end_to_end(tmp_path, monkeypatch):
    run_dir, _cfg = _setup_run(tmp_path, per_class=6)
    monkeypatch.setattr(mitosis_calibrator, "build_model", lambda *_a, **_k: _make_net(len(ALL5)))

    metrics = run_mitosis_calibration(run_dir)

    assert len(metrics["temperature"]) == len(ALL5)
    assert (np.asarray(metrics["temperature"]) > 1.0).all()
    assert metrics["ece_after"] < metrics["ece_before"]
    assert metrics["nll_after"] < metrics["nll_before"]
    assert metrics["classes"] == sorted(ALL5)
    assert metrics["n_calibration_samples"] == 30

    cal_path = run_dir / "weights" / "classifier_calibrated.pt"
    assert cal_path.exists()
    ckpt = torch.load(cal_path, weights_only=False)
    assert any(k.startswith("base_model.") for k in ckpt["model_state_dict"])
    assert ckpt["temperature"] == pytest.approx(metrics["temperature"])
    assert ckpt["num_classes"] == len(ALL5)
    assert (run_dir / "calibration_metrics.json").exists()
    assert (run_dir / "plots" / "reliability_diagram.png").exists()


def test_run_mitosis_calibration_is_idempotent(tmp_path, monkeypatch):
    """Re-calibrating a calibrated checkpoint must not trip on the base_model.* prefix."""
    run_dir, _cfg = _setup_run(tmp_path, per_class=4)
    monkeypatch.setattr(mitosis_calibrator, "build_model", lambda *_a, **_k: _make_net(len(ALL5)))

    run_mitosis_calibration(run_dir)
    cal_ckpt = torch.load(run_dir / "weights" / "classifier_calibrated.pt", weights_only=False)
    torch.save(cal_ckpt, run_dir / "weights" / "classifier.pt")  # pretend it was already calibrated

    metrics = run_mitosis_calibration(run_dir)
    assert len(metrics["temperature"]) == len(ALL5)
