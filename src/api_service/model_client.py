"""
model_client.py - where generated scripts come from (plan M2.13)

Purpose: one function, generate(brief, n), that returns n candidate Scripts.
         MODEL_MODE picks the backend:
           stub   (default) fill fixed templates from the brief -- no model, no GPU
           local  load the baseline LLM in-process   (not built yet, MS3)
           remote call model_server on Cloud Run     (not built yet, MS3)
Inputs:  shared.schemas.Brief; env MODEL_MODE
Outputs: list[shared.schemas.Script]
Run:     not a script; used by api_service/main.py
"""

import os
import re

from shared.schemas import Brief, Scene, Script, TimedText

HOOK_S = 3  # the hook is always the first 3 seconds (plan 3.5 example)
CTA_S = {15: 3, 30: 4, 60: 6}  # CTA length per video length
N_SCENES = {15: 2, 30: 3, 60: 4}  # body scenes between hook and CTA


class ModelNotAvailable(RuntimeError):
    """MODEL_MODE asks for a backend that does not exist yet."""


def model_mode():
    return os.getenv("MODEL_MODE", "stub").strip().lower() or "stub"


def generate(brief: Brief, n: int = 3) -> list[Script]:
    mode = model_mode()
    if mode == "stub":
        return [_stub_script(brief, angle) for angle in range(n)]
    # local / remote arrive with the trainer and model_server in MS3
    raise ModelNotAvailable(f"MODEL_MODE={mode!r} is not implemented yet; use MODEL_MODE=stub")


# ---- stub: templates filled from the brief ----------------------------------
# Three angles so the variants differ (and the scorer can rank them).
HOOKS = [
    "POV: you just found {product}",
    "Stop scrolling if you're {audience}",
    "Nobody talks about this {product} trick",
]
SHOTS = [
    "Close-up of {product} in hand",
    "Creator talking to camera, natural light",
    "Quick before / after split screen",
    "Product in use, handheld follow shot",
]
CTAS = {
    "likes": "Double-tap if you'd try {product}",
    "comments": "Comment '{keyword}' and we'll send the link",
    "shares": "Send this to someone who needs {product}",
}
TONE_OPENERS = {
    "playful": "Okay, hear me out.",
    "informative": "Here's what you need to know.",
    "emotional": "This one actually matters to me.",
    "bold": "I'll say it: this changes everything.",
    "custom": "",
}


def _stub_script(brief: Brief, angle: int) -> Script:
    product = brief.product.strip() or "this"
    audience = brief.target_audience.strip() or "into this"
    fill = {"product": product, "audience": audience,
            "keyword": product.split()[0].upper()}  # non-empty after the `or` above

    # voiceover lines: tone opener, then the user's own details sentence by sentence
    details = [s.strip() for s in re.split(r"(?<=[.!?])\s+", brief.product_details) if s.strip()]
    opener = brief.tone_custom if brief.tone == "custom" else TONE_OPENERS[brief.tone]
    lines = [opener] + details if opener else details
    if not lines:
        lines = [f"This is {product}."]

    # timing: hook | body scenes split evenly | CTA, all inside length_s
    length = brief.length_s
    cta_s = CTA_S[length]
    n_body = N_SCENES[length]
    body_s = (length - HOOK_S - cta_s) / n_body
    scenes = []
    for i in range(n_body):
        start = HOOK_S + i * body_s
        scenes.append(Scene(
            id=i + 1,
            start_s=round(start, 1),
            end_s=round(start + body_s, 1),
            shot=SHOTS[(angle + i) % len(SHOTS)].format(**fill),
            voiceover=lines[(angle + i) % len(lines)],
            on_screen_text=f"{product} · {i + 1}/{n_body}",
        ))

    return Script(
        hook=TimedText(text=HOOKS[angle % len(HOOKS)].format(**fill), start_s=0, end_s=HOOK_S),
        scenes=scenes,
        cta=TimedText(text=CTAS[brief.optimize_for].format(**fill),
                      start_s=length - cta_s, end_s=length),
        estimated_duration_s=length,
        hashtags=["#" + re.sub(r"[^a-z0-9]", "", product.lower()), "#fyp"],
    )
