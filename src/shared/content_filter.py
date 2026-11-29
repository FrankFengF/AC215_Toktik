"""
content_filter.py -- screen text for banned content and redact personal data.

Purpose : One check, used in two places:
          - brief_builder: before a video's caption, hashtags and transcript are sent to
            a cloud LLM (Gemini). Videos that hit a blocking category are skipped, never
            sent; emails, phone numbers, URLs and @handles are masked in what is sent.
          - api_service, with the stricter `api` scope (profanity and suggestive words
            block too): a user's Brief that hits it is refused (422) before any model
            work, and a generated script that hits it is dropped.
Inputs  : config/pipeline.yaml `content_filter:` (policy: which categories block,
          which are only counted, which kinds of personal data are redacted; the
          `api:` key overrides block / count_only for api_service) and
          shared/content_filter_terms.yaml (the term lists, shipped with the code).
Outputs : ContentFilter.categories(text) -> categories hit; .blocked(text) -> the
          blocking ones; .redact(text) -> (masked text, counts per kind).
Run     : Not a script.
              from shared.content_filter import ContentFilter
              cf = ContentFilter.from_config(load_config())               # data pipeline
              api = ContentFilter.from_config(load_config(), scope="api")  # api_service

Logs and output files record the CATEGORY that was hit, never the matched words.

Limits: a word list is a floor, not a moderation model. It misses paraphrase and
context ("I could die for this serum" is fine, "want to die" is not), and it only
knows English. It is cheap, deterministic and explainable, which is what a data
pipeline gate needs; the cloud model's own safety filter still runs after it.
"""

from __future__ import annotations

import os
import re
from functools import cached_property

import yaml

TERMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "content_filter_terms.yaml")

# Defaults when config/pipeline.yaml has no `content_filter:` section.
DEFAULT_POLICY = {
    "enabled": True,
    "block": ["sexual", "hate", "extremism", "self_harm", "hard_drugs"],
    "count_only": ["profanity"],
    "redact": ["email", "phone", "url", "handle"],
}
# Per-scope overrides when config has no `content_filter.<scope>:`. api_service checks
# what users type and what the model writes for a brand, so swearing and suggestive
# words block there; the data pipeline keeps counting them (DEFAULT_POLICY).
DEFAULT_SCOPES = {
    "api": {"block": ["sexual", "suggestive", "hate", "extremism", "self_harm", "hard_drugs",
                      "profanity"],
            "count_only": []},
}

# ---- 1. how a term becomes a regex -------------------------------------------
# Common character swaps. A vowel may also be written as "*" ("f*ck").
_SWAPS = {"a": "a@4*", "e": "e3*", "i": "i1!*", "o": "o0*", "u": "u*",
          "s": "s$5", "t": "t7", "l": "l1", "g": "g9"}
_SEP = r"[.\-_*]?"                    # one optional separator between letters: p.o.r.n
# Plural only. Longer suffixes were tried and turned "spic" into "spices" /
# "spicing" on real transcripts; other forms are listed explicitly ("retarded").
_SUFFIX = r"s?"
_LEFT, _RIGHT = r"(?<![a-z0-9])", r"(?![a-z0-9])"   # whole words only


def _letter(c: str) -> str:
    # each letter may repeat ("fuuuck") and be swapped for a look-alike ("p0rn")
    return "[" + re.escape(_SWAPS.get(c, c)) + "]+"


def term_pattern(term: str) -> str:
    """Regex source for one term; multi-word terms allow any spacing or hyphen."""
    words = [_SEP.join(_letter(c) for c in w) for w in term.lower().split()]
    return _LEFT + r"[\s\-_]+".join(words) + _SUFFIX + _RIGHT


# ---- 2. personal data ----------------------------------------------------------
# Order matters: emails before handles (an email contains "@name").
PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "url": re.compile(r"(?:https?://|www\.)\S+"
                      r"|\b[\w-]+\.(?:com|net|org|io|co|shop|store|link|ly|me|app|gg)\b(?:/\S*)?",
                      re.IGNORECASE),
    "phone": re.compile(r"(?<!\w)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"),
    "handle": re.compile(r"(?<![\w@])@[A-Za-z0-9_.]{2,30}"),
}
PLACEHOLDER = {"email": "[EMAIL]", "url": "[URL]", "phone": "[PHONE]", "handle": "[HANDLE]"}


# ---- 3. the filter ---------------------------------------------------------------
class ContentFilter:
    def __init__(self, terms: dict[str, list[str]], policy: dict | None = None):
        policy = {**DEFAULT_POLICY, **(policy or {})}
        self.enabled = bool(policy["enabled"])
        self.block = [c for c in policy["block"] if c in terms]
        self.count_only = [c for c in policy["count_only"] if c in terms]
        unknown = set(policy["block"]) | set(policy["count_only"])
        unknown -= set(terms)
        if unknown:
            raise ValueError(f"content_filter: no term list for {sorted(unknown)}")
        self.redact_kinds = [k for k in PII_PATTERNS if k in policy["redact"]]
        self._terms = {c: terms[c] for c in self.block + self.count_only}

    @classmethod
    def from_config(cls, cfg: dict | None = None, terms_path: str = TERMS_PATH,
                    scope: str | None = None):
        """scope=None: the data pipeline's policy. scope="api": the same policy with
        content_filter.api (or DEFAULT_SCOPES["api"]) on top -- api_service's."""
        with open(terms_path, encoding="utf-8") as f:
            terms = yaml.safe_load(f)
        policy = dict((cfg or {}).get("content_filter") or {})
        if scope is not None:
            overrides = policy.pop(scope, None)  # e.g. content_filter.api
            policy.update(DEFAULT_SCOPES[scope] if overrides is None else overrides)
        return cls(terms, policy)

    @cached_property
    def _patterns(self) -> dict[str, re.Pattern]:
        # one alternation per category, compiled once
        return {c: re.compile("|".join(term_pattern(t) for t in ts), re.IGNORECASE)
                for c, ts in self._terms.items() if ts}

    def categories(self, text) -> list[str]:
        """Every category (blocking or count-only) with at least one match."""
        if not self.enabled or not isinstance(text, str) or not text:
            return []
        return [c for c, p in self._patterns.items() if p.search(text)]

    def blocked(self, text) -> list[str]:
        """The blocking categories the text hits; empty = OK to send."""
        return [c for c in self.categories(text) if c in self.block]

    def redact(self, text) -> tuple[str, dict[str, int]]:
        """Mask personal data. Returns the new text and how many of each kind."""
        counts = {}
        if not self.enabled or not isinstance(text, str) or not text:
            return text, counts
        for kind in self.redact_kinds:
            text, n = PII_PATTERNS[kind].subn(PLACEHOLDER[kind], text)
            if n:
                counts[kind] = n
        return text, counts
