"""
scripts.py -- turn a segmented transcript into a validated Script, and check it
              was restructured rather than rewritten.

Purpose : The generator (Gemini, or the deterministic mock) decides only WHICH
          words go into the hook, each scene and the CTA. Everything numeric is
          computed here. That removes a whole class of failures -- `end_s` before
          `start_s`, ids that repeat, a duration that disagrees with the brief --
          so the schema pass rate ends up equal to the JSON parse rate.
Why     : plan M2.7 point 2: "restructure, do not rewrite". If the LLM polishes
          the wording, the difference between a high- and a low-engagement video
          is polished away too and the DPO pairs stop carrying a signal. A prompt
          rule cannot enforce that, so the output is measured against the source:
          `recall` = how much of the transcript survived,
          `precision` = how much of the script came from the transcript (the
          direct hallucination measure -- new words drive it down).
Inputs  : segments [{"role": "hook"|"scene"|"cta", "shot": str, "text": str}],
          the requested length, the video's own hashtags and transcript.
Outputs : shared.schemas.Script, plus the fidelity numbers.
Run     : Not a script.
              from brief_builder.scripts import build_script, fidelity

`Scene.on_screen_text` is always left empty: 69% of the modeling subset has no
`sticker_text` at all, and inventing it would break the rule above
(docs/decisions.md 2026-10-23).
"""

from __future__ import annotations

import re
from collections import Counter

from shared.schemas import Scene, Script, TimedText

HOOK, SCENE, CTA = "hook", "scene", "cta"
# \w, not [a-z0-9']: the fidelity measure must work on whatever alphabet the
# transcript is in. An ASCII-only pattern silently scored every non-Latin
# transcript as "rewritten" (recall 0) when nothing had been rewritten.
_WORD = re.compile(r"\w+", re.UNICODE)
_LATIN = re.compile(r"[A-Za-z]")


# ---- 1. length band ---------------------------------------------------------
def length_for_duration(duration_s: float, bands: dict) -> int | None:
    """Real duration -> the allowed Brief.length_s whose band contains it.

    Returns None when the video is outside every band, and the caller skips it.
    `Brief.length_s` only allows 15 / 30 / 60 while 40% of the subset runs longer
    than 60 s, so mapping to the nearest value would teach DPO that the requested
    length may be ignored (docs/decisions.md 2026-10-23).
    """
    for length, (lo, hi) in sorted((int(k), v) for k, v in bands.items()):
        if float(lo) <= float(duration_s) < float(hi):
            return int(length)
    return None


# ---- 2. timing --------------------------------------------------------------
def word_count(text: str) -> int:
    return len(str(text or "").split())


def assign_times(segments: list[dict], length_s: int, max_hook_s: float | None = None,
                 max_cta_s: float | None = None) -> list[tuple[float, float]]:
    """Split `length_s` across the segments in proportion to how much is said.

    Speech rate is taken as constant within the body, which is the only assumption
    available: the transcript carries no timestamps. The last segment is pinned to
    `length_s` exactly, so `estimated_duration_s == length_s` always holds.

    The hook and the CTA are capped in seconds on top of that. A constant rate is
    wrong for them specifically: a hook is delivered fast, and on a 60 s video with
    a slow transcript an obedient 15-word hook still works out at ~9 s, against the
    0-3 s of plan 3.5. The time the cap frees goes back to the scenes.
    """
    # A segment with no words still needs a slice, or it would collapse to zero.
    weights = [max(word_count(s.get("text", "")), 1) for s in segments]
    total = sum(weights)
    durations = [length_s * w / total for w in weights]

    if len(durations) >= 3:
        for idx, cap in ((0, max_hook_s), (-1, max_cta_s)):
            if cap is not None and durations[idx] > cap:
                freed = durations[idx] - cap
                durations[idx] = cap
                body = range(1, len(durations) - 1)
                body_total = sum(durations[i] for i in body) or 1.0
                for i in body:
                    durations[i] += freed * durations[i] / body_total

    spans, cursor = [], 0.0
    for i, d in enumerate(durations):
        end = length_s if i == len(durations) - 1 else round(cursor + d, 1)
        end = max(end, cursor)                      # rounding must not go backwards
        spans.append((round(cursor, 1), float(end)))
        cursor = end
    return spans


# ---- 3. assembly ------------------------------------------------------------
def build_script(segments: list[dict], length_s: int, hashtags: list[str],
                 max_hook_s: float | None = None, max_cta_s: float | None = None) -> Script:
    """segments -> Script. Raises ValueError if the shape is unusable."""
    roles = [s.get("role") for s in segments]
    if len(segments) < 3 or roles[0] != HOOK or roles[-1] != CTA:
        raise ValueError(f"segments must be hook, >=1 scene, cta; got {roles}")
    if any(not str(s.get("text", "")).strip() for s in segments):
        raise ValueError("every segment needs text")

    spans = assign_times(segments, length_s, max_hook_s, max_cta_s)
    body = [
        Scene(id=i + 1, start_s=spans[i + 1][0], end_s=spans[i + 1][1],
              shot=str(seg.get("shot") or "").strip(),
              voiceover=str(seg["text"]).strip(),
              on_screen_text="")                    # always empty, see the module docstring
        for i, seg in enumerate(segments[1:-1])
    ]
    return Script(
        hook=TimedText(text=str(segments[0]["text"]).strip(),
                       start_s=spans[0][0], end_s=spans[0][1]),
        scenes=body,
        cta=TimedText(text=str(segments[-1]["text"]).strip(),
                      start_s=spans[-1][0], end_s=spans[-1][1]),
        estimated_duration_s=float(length_s),
        hashtags=list(hashtags),
    )


# ---- 4. "restructure, do not rewrite", measured -----------------------------
def tokens(text: str) -> list[str]:
    return _WORD.findall(str(text or "").lower())


def latin_word_fraction(text: str) -> float:
    """Share of whitespace-separated words containing a Latin letter.

    preprocess keeps a video when its caption OR its audio is English, so a few
    rows have an English caption over non-English speech. Their transcript cannot
    become an English voiceover, and the scorer (TF-IDF over English text) cannot
    read it either.
    """
    words = str(text or "").split()
    return sum(bool(_LATIN.search(w)) for w in words) / len(words) if words else 0.0


def spoken_text(script: Script) -> str:
    """Everything in the Script that should have come from the transcript."""
    return " ".join([script.hook.text, *(s.voiceover for s in script.scenes), script.cta.text])


def _overlap(a: Counter, b: Counter) -> int:
    return sum(min(n, b[t]) for t, n in a.items())


def fidelity(script: Script, transcript: str, video_hashtags: list[str]) -> dict:
    """How much of the script is the source, and how much of the source survived.

    Multiset (not set) overlap, so repeating one word cannot stand in for the rest
    of the transcript.
    """
    src, out = Counter(tokens(transcript)), Counter(tokens(spoken_text(script)))
    shared_n = _overlap(out, src)
    allowed = {h.lower().lstrip("#") for h in video_hashtags}
    return {
        "voiceover_recall": round(shared_n / sum(src.values()), 4) if src else 0.0,
        "voiceover_precision": round(shared_n / sum(out.values()), 4) if out else 0.0,
        "hashtags_subset": all(h.lower().lstrip("#") in allowed for h in script.hashtags),
        "on_screen_source": "empty",
    }
