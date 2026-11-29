"""
Unit tests for api_service/prompt.py (the local generator's prompt).

Scope: every Brief field reaches the prompt, and the prompt asks for the Script format.
Run: uv run pytest tests/unit/test_api_prompt.py -q
"""

from api_service.prompt import SYSTEM_PROMPT, render_messages, render_prompt
from shared.schemas import Brief, Script

BRIEF = Brief(product="Glow serum", product_details="Vitamin C for dull skin.",
              target_audience="college students", tone="custom", tone_custom="deadpan",
              length_s=15, optimize_for="comments")


def test_messages_are_system_then_user():
    msgs = render_messages(BRIEF)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT


def test_every_brief_field_reaches_the_prompt():
    user = render_messages(BRIEF)[1]["content"]
    for text in ["Glow serum", "Vitamin C for dull skin.", "college students", "deadpan",
                 "15 seconds", "comments"]:
        assert text in user


def test_system_prompt_names_every_script_field():
    for field in Script.model_fields:
        assert f'"{field}"' in SYSTEM_PROMPT


def test_single_string_form_contains_both_parts():
    prompt = render_prompt(BRIEF)
    assert prompt.startswith(SYSTEM_PROMPT) and "Glow serum" in prompt


def test_system_prompt_asks_for_brand_safe_language():
    # what the model writes is screened (content_filter.api); asking first means fewer
    # scripts get dropped
    assert "brand-safe" in SYSTEM_PROMPT and "swearing" in SYSTEM_PROMPT
