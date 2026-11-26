"""
train_format.py -- how a Script becomes a training target, and which characters of it carry loss.

Purpose : One definition, shared by preference_builder (pairs), the trainer (SFT loss mask,
          DPO data, SFT sampling for arm B) and the evaluation (decisions.md 2026-11-25):
            - render_target: the canonical target string -- minified JSON in Script schema key
              order (the order Ollama's schema-constrained decoding writes), on_screen_text
              emptied (captions are filled from the voiceover after scoring);
            - spoken_spans: character spans of the spoken text (hook.text, scenes[].voiceover,
              cta.text) inside that string -- what the evaluation normalises by;
            - loss_spans: what SFT trains on -- the whole target except the hashtag list's
              contents (decisions.md 2026-11-26);
            - share_non_spoken: give the rejected script the chosen script's hashtags and shots,
              so a DPO pair differs only in spoken text;
            - composite_pct: the observed composite label of a briefs.jsonl row;
            - parse_script: model text -> Script, or the reason it is not one.
Inputs  : Script dicts (briefs.jsonl rows' `script`, or parsed model output).
Outputs : strings, spans, dicts.
Run     : Not a script.
              from shared.train_format import render_target, spoken_spans
              target = render_target(row["script"])
              spans = spoken_spans(target)     # [(start, end), ...] into `target`
"""

from __future__ import annotations

import copy
import json
import re

from pydantic import ValidationError

from shared.schemas import Script

SPOKEN_FIELDS = ("hook.text", "scenes[].voiceover", "cta.text")


# -----------------------------------------------------------------------------
# 1. Script -> canonical target string
# -----------------------------------------------------------------------------
def canonical_script(script: Script | dict) -> dict:
    """Validated Script as a dict in schema key order, with every on_screen_text emptied."""
    if not isinstance(script, Script):
        script = Script.model_validate(script)
    out = script.model_dump(mode="json")
    for scene in out["scenes"]:
        scene["on_screen_text"] = ""
    return out


def render_target(script: Script | dict) -> str:
    """The exact string the model is trained to write (one line, no spaces between tokens)."""
    return json.dumps(canonical_script(script), ensure_ascii=False, separators=(",", ":"))


# -----------------------------------------------------------------------------
# 2. Spoken-text spans: the characters SFT puts loss on
# -----------------------------------------------------------------------------
def spoken_spans(target: str) -> list[tuple[int, int]]:
    """[(start, end)] of the spoken string values in `target`, quotes excluded, in text order.

    `target` must come from render_target. Each value is located by searching for its
    `"key":"value"` encoding after the previous match, so a phrase repeated elsewhere (in a
    shot, say) is never picked up by mistake. Empty values give no span.
    """
    d = json.loads(target)
    wanted = [("text", d["hook"]["text"])]
    wanted += [("voiceover", s["voiceover"]) for s in d["scenes"]]
    wanted += [("text", d["cta"]["text"])]

    spans, cursor = [], 0
    for key, value in wanted:
        if not value:
            continue
        needle = f'"{key}":' + json.dumps(value, ensure_ascii=False)
        at = target.find(needle, cursor)
        if at < 0:
            raise ValueError(f"spoken value for {key!r} not found; was target made by render_target?")
        start = at + len(key) + 4          # skip '"key":"'
        end = at + len(needle) - 1         # drop the closing quote
        spans.append((start, end))
        cursor = end
    return spans


HASHTAGS_KEY = '"hashtags":['


def loss_spans(target: str) -> list[tuple[int, int]]:
    """The SFT loss spans: the whole target EXCEPT the contents of the hashtag list.

    Structure, times, scene ids, every shot, the empty on_screen_text and the spoken text all
    carry loss; the tags between '"hashtags":[' and the final ']}' do not (5,734 of 5,890 v1
    rows have one tag, often #fyp), so the model keeps its own tagging and the generation
    schema bounds the count to 2-5. Two Step 0 runs (2026-11-26) showed why nothing else may
    be left out: with loss on spoken text only, every untrained string drifted into
    transcript -- first the voiceover's closing quote was never learned, then on_screen_text
    (empty in 100% of the data) was filled with transcript until the token limit.
    `target` must come from render_target (hashtags is the last key, so it ends in ']}').
    """
    at = target.rfind(HASHTAGS_KEY)
    if at < 0 or not target.endswith("]}"):
        raise ValueError("not a render_target string: no trailing hashtags list")
    inner_start, inner_end = at + len(HASHTAGS_KEY), len(target) - 2
    if inner_end <= inner_start:                 # no hashtags: everything carries loss
        return [(0, len(target))]
    return [(0, inner_start), (inner_end, len(target))]


# -----------------------------------------------------------------------------
# 3. DPO pairs differ only in spoken text
# -----------------------------------------------------------------------------
def share_non_spoken(chosen: Script | dict, rejected: Script | dict) -> dict:
    """`rejected` with the chosen script's hashtags and per-scene shots; times stay its own.

    Both must have the same number of scenes (same Brief.length_s gives the same count in
    briefs/v1). Returns a canonical dict (on_screen_text empty), ready for render_target.
    """
    c, r = canonical_script(chosen), canonical_script(rejected)
    if len(c["scenes"]) != len(r["scenes"]):
        raise ValueError(f"scene counts differ: chosen {len(c['scenes'])}, rejected {len(r['scenes'])}")
    out = copy.deepcopy(r)
    out["hashtags"] = list(c["hashtags"])
    for scene_out, scene_c in zip(out["scenes"], c["scenes"], strict=True):
        scene_out["shot"] = scene_c["shot"]
    return out


# -----------------------------------------------------------------------------
# 4. Observed composite label (never the scorer's prediction)
# -----------------------------------------------------------------------------
def composite_pct(metrics: dict, weights: dict) -> float:
    """Weighted mean of per-split percentiles, e.g. weights = cfg['scorer']['default_weights'].

    `metrics` is a briefs.jsonl row's `metrics` ({metric: {"pct": ...}, ...}).
    """
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"weights must sum to something positive, got {weights}")
    return sum(w * float(metrics[m]["pct"]) for m, w in weights.items()) / total


# -----------------------------------------------------------------------------
# 5. Model text -> Script
# -----------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_script(text: str) -> dict:
    """{"script": Script} if `text` is one valid Script JSON object, else {"error": reason}.

    Strips a <think> block and a markdown fence first; nothing else is repaired, so the
    validity rate measures the model, not this function.
    """
    body = _FENCE.sub("", _THINK.sub("", text).strip()).strip()
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as e:
        return {"error": f"invalid JSON: {e.msg}"}
    try:
        return {"script": Script.model_validate(obj)}
    except ValidationError as e:
        return {"error": f"schema: {e.errors()[0]['msg']}"}
