from pathlib import Path

import numpy as np

from scripts.utils.classifier_metrics import build_metrics, display_order, metric_values
from scripts.utils.llm_systemone import build_request, build_state, parse_response

CLASSES = ["anaphase", "interphase", "metaphase", "prophase", "telophase"]


def test_parse_response_maps_probabilities():
    result = parse_response(
        {
            "answers": {
                "phase": {
                    "choice": "metaphase",
                    "probabilities": {"metaphase": 0.8},
                    "confidence": 0.7,
                }
            },
            "diagnostics": {"phase": {"label_mass": 0.9}},
        },
        CLASSES,
        0.2,
    )
    assert result.label == "metaphase"
    assert result.probabilities["metaphase"] == 0.8
    assert result.label_mass == 0.9


def test_invalid_response_is_error():
    result = parse_response({"answers": {}}, CLASSES, 0.1)
    assert result.label is None
    assert result.error


def test_request_has_images_and_order(tmp_path: Path):
    paths = []
    for i in range(2):
        path = tmp_path / f"{i}.png"
        path.write_bytes(b"png")
        paths.append(path)
    payload = build_request(
        model="local_model",
        images=paths,
        prompt="rubric",
        instructions="choose",
        criteria={name: name for name in CLASSES},
    )
    assert payload["model"] == "local_model"
    assert len(payload["images"]) == 2
    assert payload["questions"]["phase"]["criteria"] == {name: name for name in CLASSES}


def test_zero_shot_state_is_string():
    assert isinstance(build_state([Path("a.png")], [None]), str)
    assert isinstance(build_state([Path("a.png"), Path("b.png")], None), str)


def test_labeled_state_maps_indexes_to_phase(tmp_path: Path):
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.png"
        path.write_bytes(b"png")
        paths.append(path)
    labels = ["anaphase", "interphase", None]
    state = build_state(paths, labels)
    assert state["n_reference_images"] == 2
    assert state["n_query_images"] == 1
    assert state["images"][0] == {"index": 1, "role": "reference", "phase": "anaphase"}
    assert state["images"][2] == {"index": 3, "role": "query", "phase": None}
    payload = build_request(
        model="local_model",
        images=paths,
        prompt="rubric",
        instructions="choose",
        criteria={name: name for name in CLASSES},
        image_labels=labels,
    )
    assert payload["state"]["images"][0]["phase"] == "anaphase"
    assert "QUERY" in payload["questions"]["phase"]["instructions"]


def test_legend_style_adds_textual_mapping(tmp_path: Path):
    paths = []
    for i in range(2):
        path = tmp_path / f"{i}.png"
        path.write_bytes(b"png")
        paths.append(path)
    state = build_state(paths, ["metaphase", None], reference_style="legend")
    assert state["reference_legend"] == (
        "Image 1 = reference example of metaphase; Image 2 = QUERY (classify this one)."
    )
    assert state["images"][1]["role"] == "query"


def test_indexed_style_has_no_legend(tmp_path: Path):
    paths = []
    for i in range(2):
        path = tmp_path / f"{i}.png"
        path.write_bytes(b"png")
        paths.append(path)
    state = build_state(paths, ["metaphase", None], reference_style="indexed")
    assert "reference_legend" not in state


def test_image_labels_length_must_match(tmp_path: Path):
    import pytest

    path = tmp_path / "q.png"
    path.write_bytes(b"png")
    with pytest.raises(ValueError):
        build_request(
            model="m",
            images=[path, path],
            prompt="p",
            instructions="i",
            criteria={name: name for name in CLASSES},
            image_labels=["anaphase"],
        )


def _make_bank_dataset(root: Path, classes: list[str], n_files: int):
    for cls in classes:
        d = root / "train" / cls
        d.mkdir(parents=True)
        for i in range(n_files):
            (d / f"{cls}_{i}.png").write_bytes(b"png")


def test_reference_bank_fixed_vs_resample(tmp_path: Path):
    from scripts.evaluate_llm_mitosis_classifier import ReferenceBank

    classes = ["anaphase", "interphase"]
    _make_bank_dataset(tmp_path, classes, 5)
    dataset = tmp_path / "test"
    dataset.mkdir()
    bank = ReferenceBank(dataset, classes, 2, seed=7)
    a, b = bank.sample(0), bank.sample(1)
    assert [label for _, label in a] == ["anaphase", "anaphase", "interphase", "interphase"]
    assert a == b  # fixed references by default


def test_reference_bank_resample_changes_set(tmp_path: Path):
    from scripts.evaluate_llm_mitosis_classifier import ReferenceBank

    classes = ["anaphase", "interphase"]
    _make_bank_dataset(tmp_path, classes, 8)
    dataset = tmp_path / "test"
    dataset.mkdir()
    bank = ReferenceBank(dataset, classes, 2, seed=7, resample=True)
    assert bank.sample(0) != bank.sample(1)


def test_reference_bank_shuffled_keeps_labels(tmp_path: Path):
    from scripts.evaluate_llm_mitosis_classifier import ReferenceBank

    classes = ["anaphase", "interphase"]
    _make_bank_dataset(tmp_path, classes, 5)
    dataset = tmp_path / "test"
    dataset.mkdir()
    bank = ReferenceBank(dataset, classes, 2, seed=7, order="shuffled")
    labels = sorted(label for _, label in bank.sample(0))
    assert labels == ["anaphase", "anaphase", "interphase", "interphase"]


def test_invalid_prediction_counts_as_wrong():
    y_true = np.array([0, 1])
    y_pred = np.array([5, 1])
    metrics = build_metrics(y_true, y_pred, ["anaphase", "interphase"])
    assert metrics["test_acc"] == 0.5
    assert metric_values(y_true, y_pred, ["anaphase", "interphase"])["macro_f1"] == 0.5


def test_display_order_respects_cell_cycle():
    classes = ["anaphase", "interphase", "metaphase", "prophase", "telophase"]
    ordered, perm = display_order(classes)
    assert ordered == ["interphase", "prophase", "metaphase", "anaphase", "telophase"]
    assert perm == [classes.index(c) for c in ordered]


def test_write_report_uses_normalized_row_percentages(tmp_path):
    pytest = __import__("pytest")
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    import matplotlib

    matplotlib.use("Agg")
    from scripts.utils.classifier_metrics import write_report_artifacts

    classes = ["anaphase", "interphase", "metaphase", "prophase", "telophase"]
    y_true = np.array([1, 1, 0])
    y_pred = np.array([1, 3, 3])
    metrics = build_metrics(y_true, y_pred, classes)
    assert metrics["confusion_matrix"] == [
        [0, 0, 0, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    write_report_artifacts(tmp_path, y_true, y_pred, classes, metrics)
    assert (tmp_path / "plots" / "confusion_matrix.png").exists()
    report = (tmp_path / "plots" / "classification_report.txt").read_text()
    lines = [line for line in report.splitlines() if line.strip()]
    assert lines[1].split()[0] == "interphase"
