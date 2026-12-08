"""
Unit tests for serving the SFT model (M4): the prompt version and the captions.

Scope: the API sends the prompt the configured model was trained on (v2 for the SFT model,
v1 for the zero-shot rollback), and captions copied from the voiceover after scoring never
change a score, so /v1/score still matches /v1/generate.
Run: uv run pytest tests/unit/test_serve_sft.py -q
"""

import pytest

from api_service import model_client, scoring
from api_service import prompt as prompt_v1
from shared import prompt_template as prompt_v2
from shared.config import load_config
from shared.schemas import Brief, Scene, Script, TimedText

BRIEF = Brief(product="Glow serum", product_details="Vitamin C for dull skin.",
              target_audience="college students", tone="playful", length_s=15,
              optimize_for="comments")


def _script(captions=("", "")):
    """Two scenes; the model left on_screen_text empty unless captions are given."""
    return Script(hook=TimedText(text="Stop scrolling", start_s=0, end_s=2),
                  scenes=[Scene(id=1, start_s=2, end_s=7, voiceover="Dull skin?",
                                on_screen_text=captions[0]),
                          Scene(id=2, start_s=7, end_s=12, voiceover="Try Glow serum.",
                                on_screen_text=captions[1])],
                  cta=TimedText(text="Link in bio", start_s=12, end_s=15),
                  estimated_duration_s=15, hashtags=["#skincare", "#glow"])


# ---- 1. prompt version ------------------------------------------------------------
# The deployed config pairs the model with its prompt: the zero-shot model (pulled from
# ollama.com, model_gguf null) on prompt v1, or the SFT export (model_gguf set) on prompt v2,
# its training prompt. Zero-shot is served since 2026-12-06 (decisions.md).
def test_config_pairs_the_served_model_with_its_prompt():
    serving = load_config()["serving"]
    sft = bool(serving["model_gguf"])
    assert serving["prompt_version"] == ("v2" if sft else "v1")
    expected = prompt_v2 if sft else prompt_v1
    assert model_client.render_messages(BRIEF) == expected.render_messages(BRIEF)


# Rolling back to the zero-shot model is a config change: prompt v1 again.
@pytest.mark.parametrize("version, module", [("v1", prompt_v1), ("v2", prompt_v2)])
def test_prompt_follows_serving_prompt_version(monkeypatch, version, module):
    monkeypatch.setattr(model_client, "_serving", lambda: {"prompt_version": version})
    assert model_client.render_messages(BRIEF) == module.render_messages(BRIEF)


def test_unknown_prompt_version_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(model_client, "_serving", lambda: {"prompt_version": "v9"})
    with pytest.raises(model_client.ModelError, match="prompt_version"):
        model_client.render_messages(BRIEF)


# Local mode uses the deployed model unless OLLAMA_MODEL picks another one.
def test_local_model_defaults_to_the_served_model(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert model_client.ollama_model() == load_config()["serving"]["model"]
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:2b-q4_K_M")
    assert model_client.ollama_model() == "qwen3.5:2b-q4_K_M"


# ---- 2. captions ------------------------------------------------------------------
# Empty captions are filled from the voiceover; captions the model wrote are kept.
def test_add_captions_copies_the_voiceover_into_empty_captions():
    out = scoring.add_captions(_script(captions=("", "Glow up")))
    assert [s.on_screen_text for s in out.scenes] == ["Dull skin?", "Glow up"]


def test_captions_that_repeat_the_voiceover_are_ignored_when_scoring():
    captioned = scoring.add_captions(_script())
    assert scoring.without_auto_captions(captioned) == _script()


class CaptionSensitiveScorer:
    """A stand-in whose score changes with the on-screen captions."""

    metric_names = ("likes", "comments", "shares")

    def score_script(self, script, weights):
        s = min(sum(len(x.on_screen_text) for x in script.scenes) / 100, 1.0)
        return {"score": s, "percentiles": {m: s for m in self.metric_names}}


# /v1/generate scores before adding captions; scoring the returned variant gives the same score.
def test_generate_adds_captions_after_scoring_and_rescoring_matches():
    scorer = CaptionSensitiveScorer()
    [variant] = scoring.build_variants([_script()], BRIEF, scorer)
    assert [s.on_screen_text for s in variant.script.scenes] == ["Dull skin?", "Try Glow serum."]
    assert variant.score.score == 0.0  # scored without the captions
    [again] = scoring.score_variants([variant.script], BRIEF.optimize_for, scorer)
    assert again.score == variant.score.score
