"""
generators.py -- where a video's (Brief, Script) payload comes from.

Purpose : BRIEF_BUILDER_MODE picks the backend. Both return the same payload
          shape (brief fields, segments, hashtags), so everything downstream --
          assembly, fidelity, scoring, writing -- is identical:
            mock    deterministic, no network, no credentials, no cost. The whole
                    stage then runs in CI and in `make pipeline-sample`.
            gemini  Vertex AI Gemini with structured output (plan M2.7.3).
Inputs  : a row of the modeling subset; the requested length and scene count.
Outputs : (payload, usage) where usage carries the token counts for the cost
          estimate the plan asks for.
Run     : Not a script.
              from brief_builder.generators import make_generator

`google-genai` is imported inside GeminiGenerator, not at module level, so mock
runs and unit tests need neither the package nor credentials -- the same shape
`baseline_generate.LocalLLM` uses for torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request

from brief_builder.prompts import (
    INDEXED_SCHEMA,
    RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    TONES,
    chunk_transcript,
    max_chunks_for,
    parse_indexed_payload,
    parse_payload,
    render_indexed_messages,
    render_request,
)

DEFAULT_MODE = "mock"


def builder_mode() -> str:
    return os.getenv("BRIEF_BUILDER_MODE", DEFAULT_MODE).strip().lower() or DEFAULT_MODE


class GeneratorError(RuntimeError):
    """The backend was reached but gave nothing usable for this video."""


class TransientAPIError(GeneratorError):
    """429 / 5xx: worth retrying this video after a pause."""


class StopRun(RuntimeError):
    """An error no other video will avoid: stop the WHOLE run.

    Not a GeneratorError on purpose, so the per-video retry loop does not catch
    it.
    """


class AccessDenied(StopRun):
    """401 / 403: the project itself was refused. On 2026-10-23 retrying 403s
    video after video is what turned a refusal into a restricted project
    (docs/decisions.md)."""


class ModelNotFound(StopRun):
    """404: the model name is wrong or retired for this project (GEMINI_MODEL)."""


def classify_api_error(code: int | None, message: str) -> Exception:
    """An HTTP status from the API -> the exception the run should react to."""
    if code in (401, 403):
        return AccessDenied(f"{code}: {message}")
    if code == 404:
        return ModelNotFound(f"{code}: {message}")
    if code == 429 or (code is not None and code >= 500):
        return TransientAPIError(f"{code}: {message}")
    return GeneratorError(f"{code}: {message}")


# ---- mock -------------------------------------------------------------------
def _first_words(text: str, n: int) -> str:
    return " ".join(str(text or "").split()[:n]).strip()


def _split_evenly(words: list[str], n: int) -> list[list[str]]:
    """n non-empty consecutive chunks (the last absorbs the remainder)."""
    n = max(1, min(n, len(words)))
    size = len(words) // n
    chunks = [words[i * size:(i + 1) * size] for i in range(n - 1)]
    chunks.append(words[(n - 1) * size:])
    return chunks


class MockGenerator:
    """Deterministic stand-in: cuts the transcript, never invents a word.

    Not a quality baseline -- it exists so the container is runnable and testable
    without a paid API. Its briefs are shallow by construction (the product line
    is the caption's opening words), which is exactly what the Gemini call is for.
    """

    name = "mock"
    mode = "mock"

    def generate(self, row, length_s: int, n_scenes: int):
        words = str(row.get("transcript") or "").split()
        if len(words) < n_scenes + 2:
            raise GeneratorError(f"transcript has {len(words)} words, need {n_scenes + 2}")

        edge = max(1, min(12, len(words) // 10))          # short hook and CTA
        body = _split_evenly(words[edge:len(words) - edge], n_scenes)
        segments = [{"role": "hook", "shot": "Opening frame, creator to camera",
                     "text": " ".join(words[:edge])}]
        segments += [{"role": "scene", "shot": f"Shot {i + 1}", "text": " ".join(chunk)}
                     for i, chunk in enumerate(body)]
        segments.append({"role": "cta", "shot": "Closing frame",
                         "text": " ".join(words[len(words) - edge:])})

        hashtags = [h for h in str(row.get("hashtags") or "").split() if h][:5]
        # Seeded by video_id so a re-run produces byte-identical output.
        digest = hashlib.sha256(str(row["video_id"]).encode()).digest()
        payload = {
            "brief": {
                "product": _first_words(row.get("description"), 6) or "the topic of this video",
                "product_details": _first_words(row.get("description"), 25) or "-",
                "target_audience": "viewers of this creator",
                "tone": TONES[digest[0] % len(TONES)],
            },
            "segments": segments,
            "hashtags": hashtags,
        }
        return payload, {"input_tokens": 0, "output_tokens": 0}


# ---- gemini -----------------------------------------------------------------
class GeminiGenerator:
    """Vertex AI Gemini, one call per video, JSON constrained by RESPONSE_SCHEMA.

    Auth is ADC, like every other stage (no key files): the VM's service account,
    or `gcloud auth application-default login` on a laptop.
    """

    mode = "gemini"

    # Gemini is served from its own endpoint location, which is NOT the project's
    # region: `gemini-2.5-flash` is a 404 in us-central1 but resolves in `global`.
    # GCP_REGION stays what it is (Artifact Registry, Cloud Run, the VM).
    DEFAULT_LOCATION = "global"

    def __init__(self, model: str | None = None, temperature: float = 0.2,
                 project: str | None = None, location: str | None = None,
                 min_interval_s: float = 0.0):
        # imported here, not at module level: mock runs and unit tests need
        # neither the package nor credentials
        from google import genai
        from google.genai import errors

        # 2.5 is retired for this project (404); 3.7-flash is the model the README measured.
        self.name = model or os.getenv("GEMINI_MODEL", "gemini-3.7-flash")
        self.temperature = temperature
        self._genai = genai
        self._api_error = errors.APIError
        # Calls are spaced at least min_interval_s apart across ALL threads, so
        # traffic ramps like a person's, not a burst (docs/decisions.md 2026-10-23).
        self._min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._last_call = 0.0
        self._client = genai.Client(
            vertexai=True,
            project=project or os.getenv("GCP_PROJECT") or None,
            location=location or os.getenv("GEMINI_LOCATION") or self.DEFAULT_LOCATION,
        )

    def generate(self, row, length_s: int, n_scenes: int, max_transcript_words: int = 400,
                 max_hook_words: int = 15):
        self._wait_turn()
        try:
            resp = self._client.models.generate_content(
                model=self.name,
                contents=render_request(row, length_s, max_transcript_words, n_scenes,
                                        max_hook_words),
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "temperature": self.temperature,
                    "response_mime_type": "application/json",
                    "response_schema": RESPONSE_SCHEMA,
                },
            )
        except self._api_error as e:
            raise classify_api_error(getattr(e, "code", None), str(e)) from e
        usage = getattr(resp, "usage_metadata", None)
        return parse_payload(resp.text), {
            "input_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
        }

    def _wait_turn(self):
        with self._lock:
            delay = self._last_call + self._min_interval_s - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last_call = time.monotonic()


# ---- local ------------------------------------------------------------------
class LocalLLMGenerator:
    """An open-weight model behind an OpenAI-compatible endpoint.

    Same brief fields as Gemini, but the INDEXED prompt: the model returns where
    each segment starts and the code cuts the transcript (prompts.py, "the indexed
    variant"). Asked for the text itself, Qwen3-14B copied the whole transcript into
    every segment (docs/decisions.md 2026-11-04).

    One backend for every place we can run it (docs/decisions.md 2026-11-03):
    vLLM on the FASRC cluster, Ollama on a laptop or in Colab. Both serve
    /v1/chat/completions and both constrain the answer to INDEXED_SCHEMA.
    Plain urllib, so the container needs no new package.
    """

    mode = "local"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 temperature: float = 0.2, timeout_s: float = 300):
        self.name = model or os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen3-14B")
        self.base_url = (base_url or os.getenv("LOCAL_LLM_URL", "http://localhost:8000/v1")
                         ).rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s

    def request_body(self, row, length_s, n_scenes, max_transcript_words, max_hook_words):
        return {
            "model": self.name,
            "messages": render_indexed_messages(row, length_s, max_transcript_words,
                                                n_scenes, max_hook_words),
            "temperature": self.temperature,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "brief", "schema": INDEXED_SCHEMA}},
            # Qwen3 thinks by default; the answer is a cut-up transcript, not a
            # reasoning task. vLLM reads this, Ollama ignores it.
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def generate(self, row, length_s: int, n_scenes: int, max_transcript_words: int = 400,
                 max_hook_words: int = 15):
        body = self.request_body(row, length_s, n_scenes, max_transcript_words, max_hook_words)
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise classify_api_error(e.code, e.read().decode(errors="replace")[:300]) from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise TransientAPIError(f"{self.base_url}: {e}") from e
        usage = data.get("usage") or {}
        chunks = chunk_transcript(row.get("transcript"), max_transcript_words)
        payload = parse_indexed_payload(data["choices"][0]["message"]["content"], chunks,
                                        max_chunks_for(max_hook_words))
        return payload, {
            "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        }


def make_generator(cfg_bb: dict, mode: str | None = None):
    mode = (mode or builder_mode()).lower()
    if mode == "mock":
        return MockGenerator()
    if mode == "local":
        return LocalLLMGenerator(temperature=float(cfg_bb.get("temperature", 0.2)))
    if mode == "gemini":
        return GeminiGenerator(temperature=float(cfg_bb.get("temperature", 0.2)),
                               min_interval_s=float(cfg_bb.get("min_interval_s", 0.0)))
    raise ValueError(f"BRIEF_BUILDER_MODE={mode!r} is not implemented; use mock, gemini or local")
