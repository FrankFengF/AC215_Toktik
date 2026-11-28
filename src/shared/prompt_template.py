"""
prompt_template.py -- prompt v2: the ONE prompt the fine-tuned generator is trained and served on.

Purpose : SFT, DPO (PreferencePair.prompt), the evaluation and, once the fine-tuned model is
          served, api_service must render a Brief with this module, or the model is evaluated
          and served on a prompt it was never trained on (decisions.md 2026-11-25).
          Differences from prompt v1 (api_service/prompt.py, still used by the zero-shot
          service until the fine-tuned model ships):
            - one fixed goal line on the composite (shares > comments > likes);
              Brief.optimize_for changes only the ranker's weights, not the prompt;
            - on_screen_text is always left empty; api_service copies the voiceover into it
              as captions AFTER scoring;
            - the format line lists keys in the order of the Script JSON schema, which is the
              order Ollama's schema-constrained decoding writes them in.
Inputs  : shared.schemas.Brief
Outputs : render_messages(brief) -> [{"role": "system", ...}, {"role": "user", ...}]
Run     : Not a script.
              from shared.prompt_template import render_messages, PROMPT_VERSION
              msgs = render_messages(brief)   # -> tokenizer.apply_chat_template(msgs, ...)
"""

from __future__ import annotations

from shared.schemas import GEN_MAX_SCENES, GEN_MIN_SCENES, Brief

PROMPT_VERSION = "v2"

# -----------------------------------------------------------------------------
# 1. System prompt: the task and the exact output format (shared.schemas.Script)
# -----------------------------------------------------------------------------
# One line on purpose: the model copies the layout, and indented JSON costs a third more
# output tokens on CPU (experiments.md section 5). Key order = Script.model_json_schema().
FORMAT_LINE = (
    '{"hook":{"start_s":number,"end_s":number,"text":str},'
    '"scenes":[{"start_s":number,"end_s":number,"id":int,"shot":str,"voiceover":str,'
    '"on_screen_text":""}],'
    '"cta":{"start_s":number,"end_s":number,"text":str},'
    '"estimated_duration_s":number,"hashtags":[str]}'
)

SYSTEM_PROMPT = f"""You write short-form vertical video scripts (TikTok / Reels) for marketing campaigns.
Reply with ONE minified JSON object on a single line (no line breaks, no indentation) and nothing else, in this format:
{FORMAT_LINE}
Rules:
- hook: the first words the viewer hears, in the first few seconds, written to stop the scroll.
- scenes: {GEN_MIN_SCENES} to {GEN_MAX_SCENES} shots in time order, ids starting at 1. shot = what the camera shows,
  voiceover = what is said.
- on_screen_text: always leave it empty (""); captions are added from the voiceover afterwards.
- cta: the call to action, in the last few seconds.
- All times are seconds from the start; estimated_duration_s must match the requested length.
- hashtags: 2 to 5, each starting with #."""

# The training label is the composite 0.2 likes + 0.3 comments + 0.5 shares of observed
# engagement (decisions.md 2026-11-03, 2026-11-25), so the prompt names that and nothing else.
GOAL_LINE = "Goal: overall marketing engagement. Shares matter most, then comments, then likes."


# -----------------------------------------------------------------------------
# 2. Brief -> user message
# -----------------------------------------------------------------------------
def render_brief(brief: Brief) -> str:
    """The user message. Brief.optimize_for is deliberately not rendered (see module doc)."""
    tone = brief.tone_custom if brief.tone == "custom" else brief.tone
    lines = [
        f"Product: {brief.product}",
        f"Product details and key message: {brief.product_details or '(none given)'}",
        f"Target audience: {brief.target_audience or '(general)'}",
        f"Tone: {tone}",
        f"Length: {brief.length_s} seconds",
        GOAL_LINE,
    ]
    return "Write a script for this campaign brief.\n" + "\n".join(lines)


def render_messages(brief: Brief | dict) -> list[dict]:
    """System + user chat messages. Accepts a Brief or a brief dict (a briefs.jsonl row's `brief`)."""
    if isinstance(brief, dict):
        brief = Brief.model_validate(brief)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_brief(brief)},
    ]
