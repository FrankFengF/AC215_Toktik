"""
Unit tests for src/shared/prompt_template.py.

Scope: every Brief field reaches the prompt, and the parser copes with the ways a
small model wraps or breaks its JSON. Run: uv run pytest tests/unit/test_prompt_template.py -q
"""

import json

import pytest

from shared.prompt_template import (
    SCRIPT_EXAMPLE,
    build_messages,
    extract_json_object,
    parse_script_output,
    render_brief_prompt,
)
from shared.schemas import Brief, Script


def _brief(**kw):
    base = {"product": "Glow serum", "product_details": "Vitamin C, $24",
            "target_audience": "college students", "tone": "playful", "length_s": 30,
            "optimize_for": "shares"}
    return Brief(**(base | kw))


# ---- 1. prompt rendering ----------------------------------------------------
def test_prompt_contains_every_brief_field():
    text = render_brief_prompt(_brief())
    for part in ["Glow serum", "Vitamin C, $24", "college students", "playful",
                 "30 seconds", "SHARE"]:
        assert part in text


@pytest.mark.parametrize("metric", ["likes", "comments", "shares"])
def test_prompt_has_a_goal_for_every_metric(metric):
    # METRIC_HINT must cover schemas.Metric, or that Brief raises KeyError
    assert metric.rstrip("s").upper() in render_brief_prompt(_brief(optimize_for=metric))


def test_system_prompt_asks_for_json_only():
    assert "JSON" in build_messages(_brief())[0]["content"]


def test_prompt_names_every_script_field():
    text = render_brief_prompt(_brief())
    for field in Script.model_fields:
        assert field in text


def test_prompt_uses_custom_tone_text():
    text = render_brief_prompt(_brief(tone="custom", tone_custom="deadpan sarcasm"))
    assert "deadpan sarcasm" in text


def test_prompt_states_the_requested_length():
    assert "estimated_duration_s must be 60" in render_brief_prompt(_brief(length_s=60))


def test_messages_are_system_then_user():
    msgs = build_messages(_brief())
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_example_in_prompt_is_a_valid_script():
    # the model copies the example's shape, so it must itself pass the schema
    Script.model_validate(SCRIPT_EXAMPLE)


# ---- 2. JSON extraction -----------------------------------------------------
def test_extract_plain_json():
    assert extract_json_object('{"a": 1}') == {"a": 1}


def test_extract_from_fenced_block_with_preamble():
    text = 'Sure! Here it is:\n```json\n{"a": {"b": 2}}\n```\nHope it helps.'
    assert extract_json_object(text) == {"a": {"b": 2}}


def test_extract_skips_braces_that_are_not_json():
    assert extract_json_object('use {curly} then {"ok": true}') == {"ok": True}


def test_extract_returns_none_when_truncated():
    assert extract_json_object('{"hook": {"text": "cut off') is None


def test_extract_handles_non_string():
    assert extract_json_object(None) is None


# ---- 3. parse_script_output -------------------------------------------------
def test_parse_valid_script():
    res = parse_script_output(json.dumps(SCRIPT_EXAMPLE))
    assert res["json_ok"] and res["schema_ok"] and res["error"] is None
    assert isinstance(res["script"], Script)


def test_parse_schema_failure_keeps_the_dict():
    bad = dict(SCRIPT_EXAMPLE, scenes=[])  # scenes needs at least one item
    res = parse_script_output(json.dumps(bad))
    assert res["json_ok"] and not res["schema_ok"]
    assert res["data"]["hook"] == SCRIPT_EXAMPLE["hook"]
    assert "scenes" in res["error"]


def test_parse_no_json():
    res = parse_script_output("I cannot do that.")
    assert not res["json_ok"] and not res["schema_ok"] and res["data"] is None
