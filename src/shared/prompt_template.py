"""
prompt_template.py -- the ONE way a Brief becomes an LLM prompt, and the one way
the model's answer becomes a Script.

Purpose : Plan M2.10: zero-shot baseline, SFT, DPO (PreferencePair.prompt) and the
          API (api_service MODEL_MODE=local) must all use the same template, or a fine-tuned model is evaluated
          on a prompt it was never trained on. Change the wording here only.
Inputs  : a shared.schemas.Brief; the raw text the model generated.
Outputs : chat messages (list of {"role", "content"}) / a parse result dict.
Run     : Not a script.
              from shared.prompt_template import build_messages, parse_script_output
              msgs = build_messages(brief)            # -> tokenizer.apply_chat_template
              res = parse_script_output(model_text)   # -> res["script"] or res["error"]
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from shared.schemas import Brief, Script

# -----------------------------------------------------------------------------
# 1. Prompt text
# -----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are ScriptCue, an assistant that writes short-form vertical video scripts "
    "(TikTok / Reels / Shorts). You always answer with a single JSON object and "
    "nothing else: no markdown fences, no commentary."
)

# Example output shape (plan 3.5). Shown to the model so it learns the field
# names and nesting; the values are deliberately generic.
SCRIPT_EXAMPLE = {
    "hook": {"text": "POV: you finally found it", "start_s": 0, "end_s": 3},
    "scenes": [
        {"id": 1, "start_s": 3, "end_s": 12, "shot": "close up of the product",
         "voiceover": "what is said in this scene", "on_screen_text": "text overlay"},
        {"id": 2, "start_s": 12, "end_s": 26, "shot": "creator talking to camera",
         "voiceover": "what is said in this scene", "on_screen_text": "text overlay"},
    ],
    "cta": {"text": "Follow for part 2", "start_s": 26, "end_s": 30},
    "estimated_duration_s": 30,
    "hashtags": ["#example", "#fyp"],
}

# What each optimize_for value means in words (the model knows nothing else about it).
# Keys must equal schemas.Metric (= config engagement.targets).
METRIC_HINT = {
    "likes": "get viewers to LIKE the video",
    "comments": "get viewers to COMMENT",
    "shares": "get viewers to SHARE the video",
}


def _tone_text(brief: Brief) -> str:
    # "custom" tones carry their own description (validated in schemas.Brief)
    return brief.tone_custom if brief.tone == "custom" else brief.tone


def render_brief_prompt(brief: Brief) -> str:
    """Brief -> the user message. Also the `prompt` text of a PreferencePair."""
    lines = [
        "Write a short-form video script for this campaign brief.",
        "",
        f"Product / topic: {brief.product}",
        f"Details: {brief.product_details or '-'}",
        f"Target audience: {brief.target_audience or '-'}",
        f"Tone: {_tone_text(brief)}",
        f"Length: {brief.length_s} seconds",
        f"Goal: {METRIC_HINT[brief.optimize_for]}",
        "",
        "Rules:",
        ("- Answer with ONE JSON object with exactly these keys: "
         "hook, scenes, cta, estimated_duration_s, hashtags."),
        ("- hook and cta are {\"text\", \"start_s\", \"end_s\"}; every scene is "
         "{\"id\", \"start_s\", \"end_s\", \"shot\", \"voiceover\", \"on_screen_text\"}."),
        ("- Times are seconds from the start of the video; the hook starts at 0 and "
         f"the cta ends at {brief.length_s}."),
        f"- estimated_duration_s must be {brief.length_s}.",
        "- voiceover is what is spoken; on_screen_text is the text overlay.",
        "",
        "Example of the format (content is only a placeholder):",
        json.dumps(SCRIPT_EXAMPLE, ensure_ascii=False),
    ]
    return "\n".join(lines)


def build_messages(brief: Brief) -> list[dict]:
    """Chat messages for tokenizer.apply_chat_template / an OpenAI-style API."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_brief_prompt(brief)},
    ]


# -----------------------------------------------------------------------------
# 2. Parsing the model's answer
# -----------------------------------------------------------------------------
def extract_json_object(text: str) -> dict | None:
    """First complete {...} object in the text, or None.

    Small models often wrap the JSON in ```json fences or add a sentence before
    it. We scan for the first '{' that starts a valid object instead of
    requiring the whole answer to be JSON.
    """
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None


def parse_script_output(text: str) -> dict:
    """Model text -> {"json_ok", "schema_ok", "script", "data", "error"}.

    json_ok   a JSON object could be extracted
    schema_ok it also validates as shared.schemas.Script
    script    the validated Script (None unless schema_ok)
    data      the raw dict (kept even when the schema fails, so it can still be
              inspected or scored)
    """
    data = extract_json_object(text)
    if data is None:
        return {"json_ok": False, "schema_ok": False, "script": None, "data": None,
                "error": "no JSON object found"}
    try:
        script = Script.model_validate(data)
    except ValidationError as e:
        # keep only the first lines: the full pydantic dump is very long
        msg = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                        for err in e.errors()[:5])
        return {"json_ok": True, "schema_ok": False, "script": None, "data": data,
                "error": msg}
    return {"json_ok": True, "schema_ok": True, "script": script, "data": data,
            "error": None}
