"""
model_client.py - where generated scripts come from (plan M2.13)

Purpose: generate(brief, n) returns up to n candidate Scripts; prepare() readies the
         backend once at API startup. MODEL_MODE picks the backend:
           mock   (default) sample output: templates filled from the brief -- no model
           local  an untrained LLM served by Ollama on this machine (OLLAMA_MODEL,
                  default qwen2.5:1.5b) -- placeholder for the zero-shot / fine-tuned model
           remote call model_server on Cloud Run     (not built yet, MS3)
Inputs:  shared.schemas.Brief; env MODEL_MODE, OLLAMA_URL, OLLAMA_MODEL;
         config baseline.temperature / baseline.max_new_tokens
Outputs: list[shared.schemas.Script]
Run:     not a script; used by api_service/main.py
"""

import json
import os
import re
import secrets
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from api_service.prompt import render_messages
from shared.config import load_config
from shared.schemas import Brief, Scene, Script, TimedText

HOOK_S = 3  # the hook is always the first 3 seconds (plan 3.5 example)
CTA_S = {15: 3, 30: 4, 60: 6}  # CTA length per video length
N_SCENES = {15: 2, 30: 3, 60: 4}  # body scenes between hook and CTA


class ModelNotAvailable(RuntimeError):
    """MODEL_MODE asks for a backend that does not exist yet (-> HTTP 501)."""


class ModelError(RuntimeError):
    """The backend exists but gave nothing usable: unreachable, or no valid Script (-> HTTP 502)."""


def model_mode():
    return os.getenv("MODEL_MODE", "mock").strip().lower() or "mock"


def model_name():
    """What the UI shows as the generator: 'mock' or the local model's name."""
    return ollama_model() if model_mode() == "local" else model_mode()


def generate(brief: Brief, n: int = 3) -> list[Script]:
    mode = model_mode()
    if mode == "mock":
        return [_mock_script(brief, angle) for angle in range(n)]
    if mode == "local":
        return _local_scripts(brief, n)
    # remote arrives with model_server in MS3
    raise ModelNotAvailable(f"MODEL_MODE={mode!r} is not implemented yet; use mock or local")


def prepare() -> dict:
    """Run once at API startup: make the backend ready and say whether it is.

    Returns {"ready": bool, "detail": str | None}. Never raises -- the API starts
    either way, and /health reports what is missing.
    """
    mode = model_mode()
    if mode == "mock":
        return {"ready": True, "detail": None}
    if mode == "local":
        return _prepare_local()
    return {"ready": False, "detail": f"MODEL_MODE={mode!r} is not implemented yet"}


# ---- mock: sample output, templates filled from the brief --------------------
# Every brief field changes the output: product / audience / details fill the text,
# tone picks the hooks and the opening line, length the number of scenes, and
# optimize_for the CTA. Three hooks per tone = three variants the scorer can rank.
HOOKS = {
    "playful": [
        "POV: you just found {product}",
        "Okay but why is nobody talking about {product}?",
        "Me before vs. after {product}",
    ],
    "informative": [
        "3 things to know about {product}",
        "Here's how {product} actually works",
        "{product}, explained in {length} seconds",
    ],
    "emotional": [
        "If you're {audience}, this one's for you",
        "I didn't expect {product} to matter this much",
        "The little thing that made my week: {product}",
    ],
    "bold": [
        "Stop scrolling. You need {product}.",
        "Unpopular opinion: {product} is worth it",
        "{product} is the only one I'd recommend",
    ],
    "custom": [
        "POV: you just found {product}",
        "Stop scrolling if you're {audience}",
        "Nobody talks about this {product} trick",
    ],
}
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


def _mock_script(brief: Brief, angle: int) -> Script:
    product = brief.product.strip() or "this"
    audience = brief.target_audience.strip() or "into this"
    fill = {"product": product, "audience": audience, "length": brief.length_s,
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
        hook=TimedText(text=HOOKS[brief.tone][angle % 3].format(**fill), start_s=0, end_s=HOOK_S),
        scenes=scenes,
        cta=TimedText(text=CTAS[brief.optimize_for].format(**fill),
                      start_s=length - cta_s, end_s=length),
        estimated_duration_s=length,
        hashtags=["#" + re.sub(r"[^a-z0-9]", "", product.lower()), "#fyp"],
    )


# ---- local: an LLM served by Ollama on the host -------------------------------
# Ollama runs on the host, not in Docker: on a Mac, containers cannot use the GPU.
# Setup: install Ollama, `make local-model` (pulls OLLAMA_MODEL), MODEL_MODE=local in .env.
MAX_TRIES = 2  # per variant: one retry with a new seed if the output is not a valid Script
TIMEOUT_S = 120
KEEP_ALIVE = "30m"  # how long Ollama keeps the model in memory after the last request


def ollama_url():
    return os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def ollama_model():
    # default = 4-bit Qwen2.5-1.5B-Instruct, the base model in config baseline.base_model
    return os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b").strip()


def _prepare_local() -> dict:
    """Ollama up? Model pulled? Then load it into memory so request 1 is not slow."""
    try:
        pulled = {m.get("name") for m in _ollama("/api/tags").get("models", [])}
        name = ollama_model()
        if name not in pulled and f"{name}:latest" not in pulled:
            return {"ready": False,
                    "detail": f"{name} is not pulled; run `make local-model` (ollama pull {name})"}
        # a request with an empty prompt only loads the model
        _ollama("/api/generate", {"model": name, "prompt": "", "keep_alive": KEEP_ALIVE})
        return {"ready": True, "detail": None}
    except ModelError as e:  # Ollama not running / unreachable
        return {"ready": False, "detail": str(e)}


def _local_scripts(brief: Brief, n: int) -> list[Script]:
    cfg = load_config()["baseline"]
    messages = render_messages(brief)  # api_service/prompt.py (until the shared template lands)

    def one_variant(i):
        """-> (Script or None, failure notes). Retries once with a new seed."""
        notes = []
        for attempt in range(MAX_TRIES):
            raw = _ollama_chat(messages, secrets.randbelow(2**31),  # new seed -> new variant
                               cfg["temperature"], cfg["max_new_tokens"])
            try:
                return Script.model_validate_json(raw), notes
            except ValueError as e:  # bad JSON or schema violation (pydantic errors are ValueErrors)
                notes.append(f"variant {i + 1} try {attempt + 1}: {str(e).splitlines()[0]}")
        return None, notes

    # The variants are independent requests; Ollama serves them in parallel (~3x faster).
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(one_variant, range(n)))
    scripts = [s for s, _ in results if s is not None]
    if not scripts:
        failures = [note for _, notes in results for note in notes]
        raise ModelError(f"{ollama_model()} returned no valid Script: {'; '.join(failures)}")
    return scripts  # can be fewer than n if some variants never validated


def _ollama_chat(messages, seed, temperature, max_tokens) -> str:
    """One chat completion; returns the model's raw text (should be Script JSON)."""
    reply = _ollama("/api/chat", {
        "model": ollama_model(),
        "messages": messages,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        # structured output: Ollama constrains decoding to JSON matching this schema
        "format": Script.model_json_schema(),
        "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
    })
    return reply["message"]["content"]


def _ollama(path, body=None) -> dict:
    """GET (body=None) or POST JSON to the Ollama API; returns the parsed reply."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{ollama_url()}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:  # Ollama answered with an error, e.g. model not pulled
        detail = e.read().decode(errors="replace")[:200]
        raise ModelError(f"Ollama error {e.code}: {detail} "
                         f"(is the model pulled? `make local-model`)") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ModelError(f"cannot reach Ollama at {ollama_url()} ({e}); "
                         f"is it running? `ollama serve`") from e
