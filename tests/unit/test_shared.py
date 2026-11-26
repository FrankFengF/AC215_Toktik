"""
Unit tests for src/shared (schemas, io_utils, manifest).
Run: uv run pytest tests/unit -q
"""

import pytest
from pydantic import ValidationError

from shared import io_utils
from shared.manifest import build_manifest, read_manifest, write_manifest
from shared.schemas import Brief, PreferencePair, Script

# Example objects copied from the project plan, section 3.5
BRIEF = {
    "product": "Glow serum",
    "product_details": "Vitamin C serum, lightweight, for dull skin, $24",
    "target_audience": "college students, 18 to 24",
    "tone": "playful",
    "tone_custom": None,
    "length_s": 30,
    "optimize_for": "shares",
}

SCRIPT = {
    "hook": {"text": "POV: your skin after one week", "start_s": 0, "end_s": 3},
    "scenes": [
        {"id": 1, "start_s": 3, "end_s": 10, "shot": "close up of applying serum",
         "voiceover": "...", "on_screen_text": "..."},
    ],
    "cta": {"text": "Comment GLOW for the link", "start_s": 26, "end_s": 30},
    "estimated_duration_s": 30,
    "hashtags": ["#skincare", "#glowup"],
}


# ---- schemas ----------------------------------------------------------------
def test_plan_examples_validate():
    Brief.model_validate(BRIEF)
    Script.model_validate(SCRIPT)


def test_custom_tone_requires_text():
    with pytest.raises(ValidationError):
        Brief.model_validate({**BRIEF, "tone": "custom", "tone_custom": None})
    Brief.model_validate({**BRIEF, "tone": "custom", "tone_custom": "deadpan"})


def test_invalid_enum_and_extra_field_rejected():
    with pytest.raises(ValidationError):
        Brief.model_validate({**BRIEF, "length_s": 45})
    with pytest.raises(ValidationError):
        Brief.model_validate({**BRIEF, "unknown_field": 1})


def test_script_time_order_and_unique_scene_ids():
    bad_hook = {**SCRIPT, "hook": {"text": "x", "start_s": 5, "end_s": 1}}
    with pytest.raises(ValidationError):
        Script.model_validate(bad_hook)
    dup = {**SCRIPT, "scenes": SCRIPT["scenes"] * 2}
    with pytest.raises(ValidationError):
        Script.model_validate(dup)


def test_preference_pair_roundtrip():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    pair = PreferencePair.model_validate({
        "prompt": msgs, "chosen": "c", "rejected": "r", "prompt_swapped": msgs,
        "meta": {"arm": "A", "split": "train", "chosen_vid": "123", "rejected_vid": "456",
                 "chosen_creator": "a", "rejected_creator": "b", "chosen_score": 0.81,
                 "rejected_score": 0.32, "margin": 0.49, "brief_sim": 0.41, "length_s": 30,
                 "pair_tier": "cross_creator"},
    })
    assert PreferencePair.model_validate_json(pair.model_dump_json()) == pair
    arm_b = PreferencePair.model_validate({
        "prompt": msgs, "chosen": "c", "rejected": "r",
        "meta": {"arm": "B", "split": "train", "chosen_vid": "123", "chosen_creator": "a",
                 "chosen_score": 0.9, "length_s": 15, "pair_tier": "same_brief",
                 "sampler": "sft-abc"},
    })
    assert arm_b.meta.rejected_vid is None and arm_b.prompt_swapped is None


# ---- io_utils + manifest (local mode) ---------------------------------------
@pytest.fixture
def local_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    return tmp_path


def test_data_path_local_and_gcs(local_storage, monkeypatch):
    assert io_utils.data_path("raw", "v1", "a.parquet").endswith("raw/v1/a.parquet")
    monkeypatch.setenv("STORAGE_MODE", "gcs")
    monkeypatch.setenv("GCS_BUCKET", "scriptcue-ac215")
    assert io_utils.data_path("raw", "v1") == "gs://scriptcue-ac215/raw/v1"


def test_jsonl_and_parquet_roundtrip(local_storage):
    import pandas as pd

    rows = [{"a": 1}, {"a": 2}]
    p = io_utils.data_path("briefs", "v1", "x.jsonl")
    assert io_utils.write_jsonl(rows, p) == 2
    assert io_utils.read_jsonl(p) == rows

    df = pd.DataFrame(rows)
    q = io_utils.data_path("processed", "v1", "train.parquet")
    io_utils.write_parquet(df, q)
    assert io_utils.exists(q)
    assert io_utils.read_parquet(q).equals(df)


def test_manifest_roundtrip(local_storage, monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc1234def")
    m = build_manifest(stage="preprocess", data_version="v1", input_version="raw/v1",
                       params={"min_views": 1000}, row_counts={"train": 3},
                       output_files=["train.parquet"])
    out_dir = io_utils.data_path("processed", "v1")
    write_manifest(m, out_dir)
    back = read_manifest(out_dir)
    assert back == m
    assert back.git_commit == "abc1234"
    assert back.created_at.endswith("Z")


def test_generation_schema_bounds_scenes_and_hashtags():
    # the grammar is what holds the hashtag count: the fine-tuned model is not trained on them
    from shared.schemas import script_generation_schema

    props = script_generation_schema()["properties"]
    assert (props["scenes"]["minItems"], props["scenes"]["maxItems"]) == (2, 5)
    assert (props["hashtags"]["minItems"], props["hashtags"]["maxItems"]) == (2, 5)
