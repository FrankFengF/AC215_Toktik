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
from itertools import pairwise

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


# ---- the indexed variant: the model points, the code cuts ----------------------
# Used by BRIEF_BUILDER_MODE=local. Qwen3-14B, asked for the segment TEXT, pasted the
# whole transcript into every segment on 19 of 19 videos (docs/decisions.md
# 2026-11-04). Here the transcript is shown as numbered chunks and the model only
# says where each segment STARTS; the text is cut from the transcript in code, so a
# word can be neither repeated nor invented, and fidelity is 1.0 by construction.
CHUNK_WORDS = 5

INDEXED_SCHEMA = {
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
                    "start": {"type": "integer"},
                    "shot": {"type": "string"},
                },
                "required": ["role", "start", "shot"],
            },
        },
        "hashtags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["product", "product_details", "target_audience", "tone", "segments",
                 "hashtags"],
}


def chunk_transcript(text: str, max_words: int, size: int = CHUNK_WORDS) -> list[str]:
    """The (truncated) transcript as consecutive `size`-word chunks."""
    words = str(text or "").split()[:max_words]
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def max_chunks_for(max_words: int, size: int = CHUNK_WORDS) -> int:
    return max(1, -(-max_words // size))          # ceil


def render_indexed_request(row, length_s: int, max_transcript_words: int, n_scenes: int,
                           max_hook_words: int = 15, size: int = CHUNK_WORDS) -> str:
    chunks = chunk_transcript(row.get("transcript"), max_transcript_words, size)
    cap = max_chunks_for(max_hook_words, size)
    hashtags = [h for h in str(row.get("hashtags") or "").split() if h]
    return "\n".join([
        ("Here is one real TikTok video. Return the campaign brief it answers, and a "
         "storyboard that cuts its transcript into segments."),
        "",
        f"Caption: {row.get('description') or '-'}",
        f"Hashtags: {' '.join(hashtags) or '-'}",
        f"Duration: {round(float(row['duration_s']))} seconds",
        f"Transcript, in {len(chunks)} numbered chunks:",
        *(f"[{i}] {c}" for i, c in enumerate(chunks, start=1)),
        "",
        "Return ONE JSON object with these keys:",
        ('- "product": what is being promoted; if nothing is sold, the topic of the '
         'video (a few words)'),
        '- "product_details": the key message in one sentence of your own, at most 25 words',
        '- "target_audience": who the video is for (a few words)',
        f'- "tone": one of {", ".join(TONES)}',
        (f'- "segments": exactly {n_scenes + 2} objects in time order: first "role": '
         f'"hook", then {n_scenes} with "role": "scene", last "role": "cta".'),
        ('    "start": the NUMBER of the chunk where this segment begins. The hook '
         'starts at 1. Every later start is larger than the one before, and at most '
         f'{len(chunks)}. A segment runs until the next one starts; the cta runs to '
         'the end. Do not copy any transcript text.'),
        (f'    The hook is the opening line: at most {cap} chunks. The cta is the '
         f'closing line: at most {cap} chunks. Put the scene breaks where the topic '
         'or the beat changes.'),
        '    "shot": a few words describing what the camera shows (yours to write).',
        ('- "hashtags": 2 to 5 chosen FROM THE VIDEO\'S OWN hashtags listed above. '
         "Invent none. If the video has none, return an empty list."),
    ])


def render_indexed_messages(row, length_s: int, max_transcript_words: int, n_scenes: int,
                            max_hook_words: int = 15) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_indexed_request(
                row, length_s, max_transcript_words, n_scenes, max_hook_words)}]


def segments_from_starts(chunks: list[str], segs: list[dict],
                         max_edge_chunks: int) -> list[dict]:
    """Model's start numbers -> segments with text cut from `chunks`.

    Repairs what can be repaired without guessing: the hook always starts at 1,
    non-increasing or out-of-range starts are dropped, roles follow position, and a
    hook / cta longer than `max_edge_chunks` hands its excess to the neighbouring
    scene. Raises ValueError when fewer than 3 segments survive.
    """
    kept, last = [], 0
    for i, seg in enumerate(segs):
        if not isinstance(seg, dict):
            continue
        try:
            start = 1 if i == 0 else int(seg.get("start"))
        except (TypeError, ValueError):
            continue
        if last < start <= len(chunks):
            kept.append((start, str(seg.get("shot") or "").strip()))
            last = start
    if len(kept) < 3:
        raise ValueError(f"need at least 3 segments with increasing starts, got {len(kept)}")

    starts = [s for s, _ in kept]
    starts[1] = min(starts[1], 1 + max_edge_chunks)                      # hook cap
    starts[-1] = max(starts[-1], len(chunks) + 1 - max_edge_chunks)      # cta cap
    if not all(a < b for a, b in pairwise(starts)):
        raise ValueError(f"segment starts collapse after capping hook/cta: {starts}")
    ends = [*starts[1:], len(chunks) + 1]
    roles = ["hook", *["scene"] * (len(kept) - 2), "cta"]
    return [{"role": r, "shot": shot, "text": " ".join(chunks[s - 1:e - 1])}
            for r, (_, shot), s, e in zip(roles, kept, starts, ends)]


def parse_indexed_payload(data, chunks: list[str], max_edge_chunks: int) -> dict:
    """Raw indexed answer -> the same payload shape parse_payload returns."""
    if isinstance(data, str):
        data = extract_json_object(data)
    if not isinstance(data, dict):
        raise TypeError("no JSON object in the answer")
    segs = data.get("segments")
    if not isinstance(segs, list):
        raise TypeError("segments missing")
    return parse_payload({**data, "segments": segments_from_starts(chunks, segs,
                                                                   max_edge_chunks)})
