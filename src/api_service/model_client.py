"""
model_client.py - where generated scripts come from (plan M2.13, M3.8)

Purpose: generate(brief, n) returns up to n candidate Scripts; prepare() readies the
         backend once at API startup. MODEL_MODE picks the backend:
           mock   (default) sample output: templates filled from the brief -- no model
           local  an LLM served by Ollama on this machine (OLLAMA_URL, OLLAMA_MODEL,
                  default serving.model, the SFT model; `make local-model` creates it)
           remote model_server on Cloud Run (MODEL_SERVER_URL): the same Ollama API,
                  model serving.model from config, every call carries a Google ID token
         local and remote share all generation code; only where / how to call differs.
Inputs:  shared.schemas.Brief; env MODEL_MODE, OLLAMA_URL, OLLAMA_MODEL, MODEL_SERVER_URL;
         config baseline.temperature / baseline.max_new_tokens,
         serving.model / serving.prompt_version / serving.num_thread (CPU only) /
         serving.request_timeout_s (remote)
Outputs: list[shared.schemas.Script]
Run:     not a script; used by api_service/main.py
"""

import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from api_service import prompt as prompt_v1
from shared import prompt_template as prompt_v2
from shared.config import load_config
from shared.schemas import Brief, Scene, Script, TimedText, script_generation_schema

HOOK_S = 3  # the hook is always the first 3 seconds (plan 3.5 example)
CTA_S = {15: 3, 30: 4, 60: 6}  # CTA length per video length
N_SCENES = {15: 2, 30: 3, 60: 4}  # body scenes between hook and CTA


class ModelNotAvailable(RuntimeError):
    """MODEL_MODE names a backend that does not exist (-> HTTP 501)."""


class ModelError(RuntimeError):
    """The backend exists but gave nothing usable: unreachable, or no valid Script (-> HTTP 502)."""


MODES = ("mock", "local", "remote")


def model_mode():
    return os.getenv("MODEL_MODE", "mock").strip().lower() or "mock"


def model_name():
    """What the UI and /health show as the generator: 'mock' or the Ollama model tag."""
    return backend_model() if model_mode() in ("local", "remote") else model_mode()


def generate(brief: Brief, n: int = 3, stats: dict | None = None) -> list[Script]:
    """n scripts for the brief (fewer if some never validate).

    `stats`, if given, is filled for the request log (api_service/request_log.py), also when
    this raises: json_failures (invalid outputs, retries included), output_tokens and
    tok_per_s (mean decode speed of one stream, from Ollama's own timings).
    """
    stats = {} if stats is None else stats
    stats.update(json_failures=0, output_tokens=0, tok_per_s=None)
    mode = model_mode()
    if mode == "mock":
        return [_mock_script(brief, angle) for angle in range(n)]
    if mode in ("local", "remote"):
        return _ollama_scripts(brief, n, stats)
    raise ModelNotAvailable(f"MODEL_MODE={mode!r} is not a backend; use one of {', '.join(MODES)}")


def prepare() -> dict:
    """Run once at API startup: make the backend ready and say whether it is.

    Returns {"ready": bool, "detail": str | None}. Never raises -- the API starts
    either way, and /health reports what is missing.
    """
    mode = model_mode()
    if mode == "mock":
        return {"ready": True, "detail": None}
    if mode in ("local", "remote"):
        return _prepare_ollama()
    return {"ready": False, "detail": f"MODEL_MODE={mode!r} is not a backend"}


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


# ---- local / remote: an LLM behind the Ollama API -----------------------------
# local : Ollama on this machine (not in Docker: on a Mac, containers cannot use the GPU).
#         Setup: install Ollama, `make local-model` (pulls OLLAMA_MODEL), MODEL_MODE=local.
# remote: model_server on Cloud Run (src/model_server/), a private service. Same API, so
#         the request is identical except for the model tag, a thread count and the token.
MAX_TRIES = 2  # per variant: one retry with a new seed if the output is not a valid Script
TIMEOUT_S = 120  # local; remote uses serving.request_timeout_s (CPU on Cloud Run is slower)
KEEP_ALIVE = "30m"  # local: how long Ollama keeps the model in memory after the last request


def ollama_url():
    return os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def ollama_model():
    # default = serving.model, the model the deployment serves (`make local-model` creates it)
    return os.getenv("OLLAMA_MODEL", "").strip() or _serving()["model"]


def model_server_url():
    """The model_server's Cloud Run URL (deploy sets it), or a local proxy for testing."""
    return os.getenv("MODEL_SERVER_URL", "").strip().rstrip("/")


def _serving():
    return load_config()["serving"]


def backend_url():
    return model_server_url() if model_mode() == "remote" else ollama_url()


def backend_model():
    # remote: the tag baked into the model_server image, so it comes from the same config
    return _serving()["model"] if model_mode() == "remote" else ollama_model()


PROMPTS = {"v1": prompt_v1, "v2": prompt_v2}


def render_messages(brief: Brief) -> list[dict]:
    """The chat messages for serving.prompt_version.

    v2 (shared/prompt_template.py) is the prompt the SFT model was trained on, and a
    fine-tuned model must be served on its training prompt. v1 (api_service/prompt.py) is
    the zero-shot prompt, kept so a rollback to the zero-shot model is a config change.
    """
    version = str(_serving().get("prompt_version", "v1"))
    if version not in PROMPTS:
        raise ModelError(f"unknown serving.prompt_version {version!r}; expected v1 or v2")
    return PROMPTS[version].render_messages(brief)


def _prepare_ollama() -> dict:
    """Backend up? Model there? Then load it into memory so request 1 is not slow.

    remote: the first call also wakes a model_server scaled to zero (~10 s cold start).
    """
    try:
        listed = {m.get("name") for m in _ollama("/api/tags").get("models", [])}
        name = backend_model()
        if name not in listed and f"{name}:latest" not in listed:
            fix = ("rebuild it with `make deploy-model`" if model_mode() == "remote"
                   else f"run `make local-model` (creates or pulls {name})")
            return {"ready": False, "detail": f"{name} is not on the backend; {fix}"}
        # a request with an empty prompt only loads the model
        _ollama("/api/generate", {"model": name, "prompt": "", **_keep_alive()})
        return {"ready": True, "detail": None}
    except ModelError as e:  # backend not running / unreachable / refused
        return {"ready": False, "detail": str(e)}


def _ollama_scripts(brief: Brief, n: int, stats: dict) -> list[Script]:
    cfg = load_config()["baseline"]
    messages = render_messages(brief)
    usage = []  # (output tokens, decode ns) per model call; list.append is thread-safe

    def one_variant(i):
        """-> (Script or None, failure notes). Retries once with a new seed."""
        notes = []
        for attempt in range(MAX_TRIES):
            raw = _ollama_chat(messages, secrets.randbelow(2**31),  # new seed -> new variant
                               cfg["temperature"], cfg["max_new_tokens"], usage=usage)
            try:
                return Script.model_validate_json(raw), notes
            except ValueError as e:  # bad JSON or schema violation (pydantic errors are ValueErrors)
                notes.append(f"variant {i + 1} try {attempt + 1}: {str(e).splitlines()[0]}")
        return None, notes

    # The variants are independent requests; Ollama decodes them in parallel
    # (model_server: OLLAMA_NUM_PARALLEL = serving.n_candidates).
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(one_variant, range(n)))
    # ---- what the request log reports (filled before a possible raise below) ----
    stats["json_failures"] = sum(len(notes) for _, notes in results)
    stats["output_tokens"] = sum(tokens for tokens, _ in usage)
    decode_s = sum(ns for _, ns in usage) / 1e9
    stats["tok_per_s"] = round(stats["output_tokens"] / decode_s, 1) if decode_s else None
    scripts = [s for s, _ in results if s is not None]
    if not scripts:
        failures = [note for _, notes in results for note in notes]
        raise ModelError(f"{backend_model()} returned no valid Script: {'; '.join(failures)}")
    return scripts  # can be fewer than n if some variants never validated


def _ollama_chat(messages, seed, temperature, max_tokens, usage=None) -> str:
    """One chat completion; returns the model's raw text (should be Script JSON).
    Appends (output tokens, decode time in ns) to `usage` when given."""
    options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens}
    threads = _serving().get("num_thread") if model_mode() == "remote" else None
    if threads:
        # CPU serving only: Ollama uses one thread per PHYSICAL core (2 of 4 vCPUs), and all
        # vCPUs decode faster. On a GPU the threads barely matter, so the config leaves it null.
        options["num_thread"] = threads
    reply = _ollama("/api/chat", {
        "model": backend_model(),
        "messages": messages,
        "stream": False,
        "think": False,  # Qwen3.5 would otherwise write a hidden reasoning block first (slow)
        # structured output: Ollama constrains decoding to JSON matching this schema
        # (Script with 2-5 scenes; the reply is still validated as a plain Script)
        "format": script_generation_schema(),
        "options": options,
        **_keep_alive(),
    })
    if usage is not None:
        usage.append((reply.get("eval_count", 0), reply.get("eval_duration", 0)))
    return reply["message"]["content"]


def _keep_alive() -> dict:
    # remote: omitted, the server's OLLAMA_KEEP_ALIVE=-1 keeps the model loaded for good
    return {} if model_mode() == "remote" else {"keep_alive": KEEP_ALIVE}


# Cloud Run can drop a request before it reaches the container ("no available instance",
# 429 / 500 / 503) when a burst arrives while the instance is busy or another one is
# still starting: our n variants arrive at once and each one keeps the CPU at 100% for
# about a minute, which is exactly that. Google's advice is exponential backoff + retry.
RETRY_STATUS = (429, 500, 503)
RETRY_WAITS_S = (2, 6)  # wait before retry 1, retry 2; then give up


def _ollama(path, body=None) -> dict:
    """GET (body=None) or POST JSON to the Ollama API; returns the parsed reply."""
    remote = model_mode() == "remote"
    url = backend_url()
    if remote and not url:
        raise ModelError("MODEL_MODE=remote but MODEL_SERVER_URL is not set")
    waits = list(RETRY_WAITS_S) if remote else []  # local Ollama is not behind Cloud Run
    while True:
        try:
            return _ollama_once(url, path, body, remote)
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or not waits:
                raise _as_model_error(e, url, remote) from e
            time.sleep(waits.pop(0))
        except (urllib.error.URLError, TimeoutError) as e:
            hint = "is the service deployed?" if remote else "is it running? `ollama serve`"
            raise ModelError(f"cannot reach Ollama at {url} ({e}); {hint}") from e


def _ollama_once(url, path, body, remote) -> dict:
    """One HTTP call. HTTP / network errors propagate to _ollama, which retries or explains."""
    headers = {"Content-Type": "application/json"}
    if remote and url.startswith("https://"):  # plain http = `gcloud run services proxy`, no token
        headers["Authorization"] = f"Bearer {_id_token(url)}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"{url}{path}", data=data, headers=headers)
    timeout = _serving()["request_timeout_s"] if remote else TIMEOUT_S
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.load(res)


def _as_model_error(e: urllib.error.HTTPError, url: str, remote: bool) -> ModelError:
    """Turn the server's error answer into a ModelError that says what to fix."""
    detail = e.read().decode(errors="replace")[:200]
    if remote and e.code in (401, 403):  # Cloud Run's IAM check, before our container
        return ModelError(f"model server refused the call ({e.code}): does the API's service "
                          f"account have roles/run.invoker on it? (make deploy-setup)")
    if remote and e.code in RETRY_STATUS:  # still refused after the retries: no free instance
        hint = ("model server busy: every instance was full; raise serving.model_server."
                "max_instances or lower serving.n_candidates (docs/deploy.md)")
    elif remote:
        hint = "rebuild with `make deploy-model`"
    else:
        hint = "is the model pulled? `make local-model`"
    return ModelError(f"Ollama error {e.code}: {detail} ({hint})")


# ---- remote auth: a Google-signed ID token for the private model_server ----------
# scriptcue-model is deployed with --no-allow-unauthenticated, so Cloud Run only lets a
# request through if it carries an ID token (audience = the service URL) for an identity
# with roles/run.invoker on the service. On Cloud Run the token comes from the metadata
# server for the API's own service account (scriptcue-api): no key file anywhere.
# Tokens are valid for 1 hour; one is reused for 45 minutes by all request threads.
TOKEN_TTL_S = 45 * 60
_tokens: dict[str, tuple[str, float]] = {}  # audience -> (token, time fetched)
_token_lock = threading.Lock()


def _id_token(audience: str) -> str:
    with _token_lock:
        token, fetched = _tokens.get(audience, (None, 0.0))
        if token is None or time.monotonic() - fetched > TOKEN_TTL_S:
            # imported here so mock / local runs never need google-auth configured
            import google.auth.exceptions
            import google.auth.transport.requests
            import google.oauth2.id_token
            try:
                token = google.oauth2.id_token.fetch_id_token(
                    google.auth.transport.requests.Request(), audience)
            except google.auth.exceptions.GoogleAuthError as e:
                raise ModelError(f"cannot get an ID token for {audience} ({e}); on a laptop use "
                                 f"`gcloud run services proxy` and an http:// MODEL_SERVER_URL") from e
            _tokens[audience] = (token, time.monotonic())
        return token
