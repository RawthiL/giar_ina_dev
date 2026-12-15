import json
from pathlib import Path

from scripts.utils.llm_vlm import build_messages, build_request, parse_response
from scripts.utils.mitosis_llm_context import PHASES, sample_references, systemone_prompt_config
from scripts.utils.vlm_tags import extract_tags


def test_shared_systemone_config_keeps_systemone_class_order():
    cfg = systemone_prompt_config()
    assert cfg["classes"] == ["anaphase", "interphase", "metaphase", "prophase", "telophase"]
    assert list(cfg["criteria"]) == cfg["classes"]


def test_reference_sampler_and_messages(tmp_path: Path):
    for phase in PHASES:
        folder = tmp_path / "train" / "tagged" / phase
        folder.mkdir(parents=True)
        (folder / "sample.png").write_bytes(b"png")
    references = sample_references(tmp_path, 1)
    messages = build_messages(
        system="system",
        prompt="prompt",
        instructions="instructions",
        image=tmp_path / "train" / "tagged" / "prophase" / "sample.png",
        references=[{"role": "user", "content": "reference"}],
    )
    assert len(references) == 5
    assert len(messages) == 3
    assert messages[0]["role"] == "system"


def test_vlm_request_uses_json_schema_and_thinking_toggle(tmp_path: Path):
    image = tmp_path / "image.png"
    image.write_bytes(b"png")
    taxonomy = {"type": "object", "properties": {}, "additionalProperties": False}
    payload = build_request(model="model", messages=[], taxonomy=taxonomy)
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_parse_structured_response():
    result = parse_response(
        {"choices": [{"message": {"content": '{"mitotic_phase": "prophase"}'}}]},
        0.5,
    )
    assert result.tags == {"mitotic_phase": "prophase"}
    assert result.error is None


def test_new_taxonomy_preserves_caption_cues():
    taxonomy = json.loads(Path("scripts/utils/vlm_taxonomy.json").read_text())
    sections = taxonomy["properties"]
    raw = {
        "geometry_and_fov": {
            "cell_shape": "polyhedral",
            "cell_wall_contrast": "not_visible",
            "neighboring_cell_intrusion": "clean_empty_borders",
        },
        "chromosome_and_nuclear_dynamics": {
            "interphase_chromatin_texture": "mottled_granular_sponge",
            "axis_of_division": "horizontal",
            "central_vacuole_presence": True,
        },
        "optics_color_and_artifacts": {"focus_quality": "sharp_high_definition"},
    }
    selected = extract_tags(raw)
    assert set(selected) == {
        "cell_shape",
        "cell_wall_contrast",
        "neighboring_cell_intrusion",
        "interphase_chromatin_texture",
        "axis_of_division",
        "central_vacuole_presence",
        "focus_quality",
    }
    assert "geometry_and_fov" in sections


def test_taxonomy_has_required_confidence_field():
    taxonomy = json.loads(Path("scripts/utils/vlm_taxonomy.json").read_text())
    dynamics = taxonomy["properties"]["chromosome_and_nuclear_dynamics"]
    confidence = dynamics["properties"]["classification_confidence"]
    assert "classification_confidence" in dynamics["required"]
    assert confidence["type"] == "number"
    assert confidence["minimum"] == 0.0
    assert confidence["maximum"] == 1.0


def test_reference_sampler_supports_imagefolder_layout(tmp_path: Path):
    classes = ["anaphase", "interphase"]
    for cls in classes:
        folder = tmp_path / "train" / cls
        folder.mkdir(parents=True)
        for i in range(4):
            (folder / f"{cls}_{i}.png").write_bytes(b"png")
    refs = sample_references(tmp_path, 2, classes=classes, seed=7)
    assert [label for _, label in refs] == ["anaphase", "anaphase", "interphase", "interphase"]
    assert all(path.exists() for path, _ in refs)


def test_read_done_retries_errors_and_drops_truncated_line(tmp_path: Path):
    from scripts.evaluate_llm_vlm_classifier import read_done

    raw = tmp_path / "raw.jsonl"
    rows = [
        {"index": 0, "error": None},
        {"index": 1, "error": "HTTPStatusError: 404"},
        {"index": 2, "error": None},
    ]
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"index": 3, "err')
    assert set(read_done(raw)) == {0, 1, 2}
    assert set(read_done(raw, retry_errors=True)) == {0, 2}


def test_extract_prediction_reads_phase_and_confidence():
    from scripts.evaluate_llm_vlm_classifier import extract_prediction

    classes = ["anaphase", "interphase", "metaphase", "prophase", "telophase"]
    tags = {
        "chromosome_and_nuclear_dynamics": {
            "mitotic_phase": "metaphase",
            "classification_confidence": 0.75,
        }
    }
    assert extract_prediction(tags, classes) == ("metaphase", 0.75)
    assert extract_prediction({}, classes) == (None, None)
    assert extract_prediction(
        {
            "chromosome_and_nuclear_dynamics": {
                "mitotic_phase": "nope",
                "classification_confidence": 2.0,
            }
        },
        classes,
    ) == (None, 1.0)


def test_stratified_samples_balanced_and_reproducible(tmp_path: Path):
    from scripts.evaluate_llm_vlm_classifier import stratified_samples

    classes = ["anaphase", "interphase", "metaphase", "prophase", "telophase"]
    for cls in classes:
        folder = tmp_path / cls
        folder.mkdir(parents=True)
        for i in range(20):
            (folder / f"{cls}_{i}.png").write_bytes(b"png")

    class FakeDataset:
        samples = [
            (str(folder / f"{cls}_{i}.png"), idx)
            for idx, cls in enumerate(classes)
            for i in range(20)
        ]

    a = stratified_samples(FakeDataset(), classes, 10, 1234)
    b = stratified_samples(FakeDataset(), classes, 10, 1234)
    assert a == b
    counts = dict.fromkeys(classes, 0)
    for _, target in a:
        counts[classes[target]] += 1
    assert counts == dict.fromkeys(classes, 10)
