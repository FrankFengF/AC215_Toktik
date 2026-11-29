"""
prompt.py -- the prompt api_service sends to a local generator (MODEL_MODE=local).

Purpose : Turn a Brief into the chat messages the local model sees.
          TEMPORARY and app-only: the project's single shared template
          (src/shared/prompt_template.py, used by the zero-shot baseline, SFT and DPO)
          lives on `feat/M2.10-zero-shot-baseline` and lands in MS3. When it does, the
          API must switch to it and this file goes away -- a fine-tuned model has to
          be served with the prompt it was trained on.
Inputs  : shared.schemas.Brief
Outputs : render_messages(brief) -> [{"role": ..., "content": ...}]  (chat models)
          render_prompt(brief)   -> str                             (one string)
Run     : Not a script. Import it:  from api_service.prompt import render_messages
"""

from __future__ import annotations

from shared.schemas import GEN_MAX_SCENES, GEN_MIN_SCENES, Brief

# -----------------------------------------------------------------------------
# 1. System prompt: the task and the exact output format (shared.schemas.Script)
# -----------------------------------------------------------------------------
# The format example is ONE line on purpose: the model copies its layout, and an indented
# example made it spend a third of its output tokens on spaces and line breaks (549 vs 370
# tokens per script, same validity; experiments.md M3.7). On CPU, tokens are seconds.
SYSTEM_PROMPT = f"""You write short-form vertical video scripts (TikTok / Reels) for marketing campaigns.
Reply with ONE minified JSON object on a single line (no line breaks, no indentation) and nothing else, in this format:
{{"hook":{{"text":str,"start_s":number,"end_s":number}},"scenes":[{{"id":int,"start_s":number,"end_s":number,"shot":str,"voiceover":str,"on_screen_text":str}}],"cta":{{"text":str,"start_s":number,"end_s":number}},"estimated_duration_s":number,"hashtags":[str]}}
Rules:
- hook: the first words a viewer sees or hears, about 0-3 seconds, written to stop the scroll.
- scenes: {GEN_MIN_SCENES} to {GEN_MAX_SCENES} shots in time order, ids starting at 1. shot = what the camera shows,
  voiceover = what is said, on_screen_text = a short caption overlay.
- cta: the call to action, in the last few seconds.
- All times are seconds from the start; estimated_duration_s must match the requested length.
- hashtags: 2 to 5, each starting with #.
- Keep it brand-safe whatever the tone: no swearing, sexual content, slurs or drugs."""

# How each metric changes what a "good" script is (Brief.optimize_for).
METRIC_GOALS = {
    "likes": "Optimize for likes: make it instantly appealing and easy to approve of.",
    "comments": "Optimize for comments: invite viewers to reply, answer or give their opinion.",
    "shares": "Optimize for shares: make it something viewers want to send to a friend.",
}


# -----------------------------------------------------------------------------
# 2. Brief -> user message
# -----------------------------------------------------------------------------
def render_brief(brief: Brief) -> str:
    tone = brief.tone_custom if brief.tone == "custom" else brief.tone
    lines = [
        f"Product: {brief.product}",
        f"Product details and key message: {brief.product_details or '(none given)'}",
        f"Target audience: {brief.target_audience or '(general)'}",
        f"Tone: {tone}",
        f"Length: {brief.length_s} seconds",
        METRIC_GOALS[brief.optimize_for],
    ]
    return "Write a script for this campaign brief.\n" + "\n".join(lines)


def render_messages(brief: Brief) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_brief(brief)},
    ]


def render_prompt(brief: Brief) -> str:
    """Single-string form, e.g. for PreferencePair.prompt."""
    return f"{SYSTEM_PROMPT}\n\n{render_brief(brief)}"
