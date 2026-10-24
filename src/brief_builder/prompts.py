"""
prompts.py -- what Gemini is asked for, and how its answer is read (plan M2.7.2).

Purpose : One call per video returns BOTH halves at once -- the Brief a marketer
          could have written, and the same video's transcript cut into hook /
          scenes / CTA. One call keeps the two consistent and halves the cost.
Inputs  : a row of processed/<version>/modeling.parquet, the requested length.
Outputs : the messages / response schema for the call, and a parsed payload
          {"brief": {...}, "segments": [...], "hashtags": [...]}.
Run     : Not a script.
              from brief_builder.prompts import render_request, RESPONSE_SCHEMA

The hook and the CTA are capped in words, not in seconds: `scripts.assign_times`
spreads the length by word count, so a model that puts a third of the transcript
in the hook produces a 15-second hook, and DPO would learn to write them.

Two things are deliberately NOT asked for:
  * times -- the model chooses only which words go where, `scripts.py` computes
    every number, so a miscounted second cannot fail the schema;
  * on-screen text -- always empty (docs/decisions.md 2026-10-23).
The model is told to copy transcript wording verbatim; `scripts.fidelity` then
measures whether it did, because the instruction alone is not enforceable.
"""

from __future__ import annotations

import json

TONES = ("playful", "informative", "emotional", "bold")   # schemas.Tone minus "custom"

SYSTEM_PROMPT = (
    "You reverse-engineer short-form video campaigns. Given one real TikTok video "
    "you return the campaign brief it answers and the same video's own words cut "
    "into a storyboard. You answer with a single JSON object and nothing else."
)

# Gemini's response_schema accepts a subset of OpenAPI, and pydantic's
# model_json_schema() emits $defs/$ref for the nested models, so the shape is
# written out here instead of derived.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "product": {"type": "string"},
        "product_details": {"type": "string"},
        "target_audience": {"type": "string"},
        "tone": {"type": "string", "enum": list(TONES)},
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "enum": ["hook", "scene", "cta"]},
                    "shot": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["role", "text"],
            },
        },
        "hashtags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["product", "product_details", "target_audience", "tone", "segments",
                 "hashtags"],
}


def truncate_words(text: str, n: int) -> str:
    words = str(text or "").split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def render_request(row, length_s: int, max_transcript_words: int, n_scenes: int,
                   max_hook_words: int = 15) -> str:
    """The user message: the video, then exactly what to return."""
    hashtags = [h for h in str(row.get("hashtags") or "").split() if h]
    return "\n".join([
        ("Here is one real TikTok video. Return the campaign brief it answers, and its "
         "own transcript cut into a storyboard."),
        "",
        f"Caption: {row.get('description') or '-'}",
        f"Hashtags: {' '.join(hashtags) or '-'}",
        f"Duration: {round(float(row['duration_s']))} seconds",
        f"Transcript: {truncate_words(row.get('transcript'), max_transcript_words)}",
        "",
        "Return ONE JSON object with these keys:",
        ('- "product": what is being promoted; if nothing is sold, the topic of the '
         'video (a few words)'),
        '- "product_details": the key message in one sentence of your own, at most 25 words',
        '- "target_audience": who the video is for (a few words)',
        f'- "tone": one of {", ".join(TONES)}',
        (f'- "segments": {n_scenes + 2} objects in time order. The first has '
         '"role": "hook", the last has "role": "cta", the ones between '
         'have "role": "scene".'),
        ('    The hook is the OPENING LINE only: at most '
         f'{max_hook_words} words, because it has to land in the first few '
         'seconds. The cta is the CLOSING LINE only, at most '
         f'{max_hook_words} words. Everything else belongs to the scenes.'),
        ('    "text": the words from the TRANSCRIPT that belong to this segment. Copy '
         "them VERBATIM and in order. Do not rephrase, shorten, correct or improve "
         "them. Together, the segments must cover the whole transcript, each word "
         "used once."),
        '    "shot": a few words describing what the camera shows (this is yours to write).',
        ('- "hashtags": 2 to 5 chosen FROM THE VIDEO\'S OWN hashtags listed above. '
         "Invent none. If the video has none, return an empty list."),
        "",
        "Do not include times, durations or on-screen text: those are computed, not written.",
    ])


def render_messages(row, length_s: int, max_transcript_words: int, n_scenes: int,
                    max_hook_words: int = 15) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_request(row, length_s, max_transcript_words,
                                                       n_scenes, max_hook_words)}]


# ---- reading the answer -----------------------------------------------------
def extract_json_object(text: str) -> dict | None:
    """First complete {...} object in the text, or None.

    Structured output should make this unnecessary, but a model that falls back to
    prose or wraps the JSON in fences should not cost us the row.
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


def parse_payload(data) -> dict:
    """Raw answer (dict or text) -> the payload, or raise ValueError.

    Only shape is checked here. Whether the words are really the video's own is
    `scripts.fidelity`'s job, and whether the Brief is valid is pydantic's.
    Raises TypeError (nothing parseable) or ValueError (parsed but unusable).
    """
    if isinstance(data, str):
        data = extract_json_object(data)
    if not isinstance(data, dict):
        # TypeError, not ValueError: the caller catches both and records which.
        raise TypeError("no JSON object in the answer")

    segments = data.get("segments")
    if not isinstance(segments, list) or len(segments) < 3:
        raise ValueError(f"need at least 3 segments, got {type(segments).__name__} "
                         f"{len(segments) if isinstance(segments, list) else ''}".strip())
    clean = []
    for seg in segments:
        if not isinstance(seg, dict) or not str(seg.get("text") or "").strip():
            raise ValueError("every segment needs a non-empty text")
        clean.append({"role": str(seg.get("role") or "").strip().lower(),
                      "shot": str(seg.get("shot") or "").strip(),
                      "text": str(seg["text"]).strip()})

    tone = str(data.get("tone") or "").strip().lower()
    return {
        "brief": {
            "product": str(data.get("product") or "").strip(),
            "product_details": str(data.get("product_details") or "").strip(),
            "target_audience": str(data.get("target_audience") or "").strip(),
            # A model that invents a tone falls back rather than failing the row.
            "tone": tone if tone in TONES else "informative",
        },
        "segments": clean,
        "hashtags": [str(h).strip() for h in (data.get("hashtags") or []) if str(h).strip()],
    }
