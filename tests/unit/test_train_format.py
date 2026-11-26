"""
Unit tests for shared/prompt_template.py (prompt v2) and shared/train_format.py.

Scope: the training target is canonical, the spoken spans cover exactly the spoken text,
pairs differ only in spoken text, and prompt v2 ignores optimize_for.
Run: uv run pytest tests/unit/test_train_format.py -q
"""

import json

import pytest

from shared.prompt_template import GOAL_LINE, PROMPT_VERSION, SYSTEM_PROMPT, render_messages
from shared.schemas import Brief, Script
from shared.train_format import (
    canonical_script,
    composite_pct,
    loss_spans,
    parse_script,
    render_target,
    share_non_spoken,
    spoken_spans,
)

SCRIPT = {
    "hook": {"start_s": 0.0, "end_s": 3.0, "text": 'Wait, "this" works?'},
    "scenes": [
        {"start_s": 3.0, "end_s": 12.0, "id": 1, "shot": "close up, text: works",
         "voiceover": "I tried it for a week.", "on_screen_text": "a sticker"},
        {"start_s": 12.0, "end_s": 26.0, "id": 2, "shot": "talking to camera",
         "voiceover": "café results, no filter", "on_screen_text": ""},
    ],
    "cta": {"start_s": 26.0, "end_s": 30.0, "text": "Send this to a friend"},
    "estimated_duration_s": 30.0,
    "hashtags": ["#skincare"],
}
BRIEF = Brief(product="Glow serum", product_details="Vitamin C", target_audience="students",
              tone="custom", tone_custom="deadpan", length_s=30, optimize_for="likes")


# ---- prompt v2 ----------------------------------------------------------------
def test_prompt_v2_ignores_optimize_for():
    a = render_messages(BRIEF)
    b = render_messages(BRIEF.model_copy(update={"optimize_for": "comments"}))
    assert a == b and PROMPT_VERSION == "v2"
    assert GOAL_LINE in a[1]["content"] and "deadpan" in a[1]["content"]


def test_prompt_v2_accepts_a_brief_dict_and_names_every_field():
    assert render_messages(BRIEF.model_dump()) == render_messages(BRIEF)
    for field in Script.model_fields:
        assert f'"{field}"' in SYSTEM_PROMPT
    assert 'leave it empty' in SYSTEM_PROMPT


# ---- target -------------------------------------------------------------------
def test_target_is_one_line_schema_order_with_captions_empty():
    t = render_target(SCRIPT)
    d = json.loads(t)
    assert "\n" not in t and t == json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    assert list(d) == list(Script.model_json_schema()["properties"])
    assert list(d["hook"]) == ["start_s", "end_s", "text"]
    assert all(s["on_screen_text"] == "" for s in d["scenes"])
    assert Script.model_validate(d)
    assert "café" in t                       # not escaped to é


def test_spoken_spans_cover_exactly_the_spoken_text():
    t = render_target(SCRIPT)
    got = [json.loads(f'"{t[a:b]}"') for a, b in spoken_spans(t)]
    assert got == ['Wait, "this" works?', "I tried it for a week.", "café results, no filter",
                   "Send this to a friend"]


def test_spoken_spans_skip_empty_voiceover_and_ignore_repeats_in_shots():
    s = json.loads(json.dumps(SCRIPT))
    s["scenes"][0]["voiceover"] = ""
    s["scenes"][1]["shot"] = "Send this to a friend"    # same words as the CTA, in a shot
    t = render_target(s)
    spans = spoken_spans(t)
    assert len(spans) == 3
    assert t[spans[-1][0]:spans[-1][1]] == "Send this to a friend"
    assert t[spans[-1][0] - len('"text":"'):spans[-1][0]] == '"text":"'


def test_loss_spans_cover_everything_but_the_hashtag_list():
    # Step 0, 2026-11-26: every field left out of the loss drifted into transcript (first the
    # voiceover's closing quote, then on_screen_text). Only the tags themselves stay out.
    t = render_target(SCRIPT)
    spans = loss_spans(t)
    trained = "".join(t[a:b] for a, b in spans)
    assert trained == t.replace('"#skincare"', "")
    for must in ('"on_screen_text":""', '"shot":"talking to camera"', '"start_s":12.0', '"id":2',
                 "Send this to a friend", '"},"estimated_duration_s":30.0,"hashtags":[', "]}"):
        assert must in trained
    no_tags = render_target({**SCRIPT, "hashtags": []})
    assert loss_spans(no_tags) == [(0, len(no_tags))]
    with pytest.raises(ValueError):
        loss_spans(json.dumps(SCRIPT))


def test_spoken_spans_rejects_a_foreign_string():
    with pytest.raises(ValueError):
        spoken_spans(json.dumps(SCRIPT, indent=1))


# ---- pairs --------------------------------------------------------------------
def test_share_non_spoken_leaves_only_spoken_text_different():
    other = json.loads(json.dumps(SCRIPT))
    other["hashtags"] = ["#a", "#b"]
    other["scenes"][0]["shot"] = "wide"
    other["scenes"][0]["voiceover"] = "Something else entirely."
    r = share_non_spoken(SCRIPT, other)
    c = canonical_script(SCRIPT)
    assert r["hashtags"] == c["hashtags"]
    assert [s["shot"] for s in r["scenes"]] == [s["shot"] for s in c["scenes"]]
    assert r["scenes"][0]["voiceover"] == "Something else entirely."


def test_share_non_spoken_needs_the_same_scene_count():
    short = json.loads(json.dumps(SCRIPT))
    short["scenes"] = short["scenes"][:1]
    with pytest.raises(ValueError):
        share_non_spoken(SCRIPT, short)


def test_composite_pct_uses_the_weights():
    m = {"likes": {"pct": 1.0}, "comments": {"pct": 0.0}, "shares": {"pct": 0.5}}
    assert composite_pct(m, {"likes": 0.2, "comments": 0.3, "shares": 0.5}) == pytest.approx(0.45)


# ---- parsing model output ---------------------------------------------------------
def test_parse_script_strips_think_and_fence_but_repairs_nothing():
    t = render_target(SCRIPT)
    assert "script" in parse_script(f"<think>\nhmm\n</think>\n```json\n{t}\n```")
    assert "error" in parse_script(t[:-1])
    assert parse_script('{"hook": 1}')["error"].startswith("schema")
