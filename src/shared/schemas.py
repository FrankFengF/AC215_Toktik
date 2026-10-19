"""
schemas.py -- data contracts shared by all containers (project plan section 3.5).

Purpose : One place that defines what a Brief, a Script, a DPO preference pair,
          a manifest.json and the API response look like. Every stage validates its
          inputs/outputs with these models, so a format change only has to be made here.
Inputs  : Python dicts / JSON strings (e.g. Gemini output, API request bodies).
Outputs : Validated pydantic objects (use .model_dump() / .model_dump_json()).
Run     : Not a script. Import it:  from shared.schemas import Brief, Script
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# -----------------------------------------------------------------------------
# 1. Allowed values (keep in sync with the frontend form options)
# -----------------------------------------------------------------------------
Tone = Literal["playful", "informative", "emotional", "bold", "custom"]
# Must equal config engagement.targets: the scorer can only weight metrics it predicts.
Metric = Literal["likes", "comments", "shares"]
LengthS = Literal[15, 30, 60]


# -----------------------------------------------------------------------------
# 2. Brief -- the user's campaign input, and the prompt for synthetic data
# -----------------------------------------------------------------------------
class Brief(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject unknown fields early

    product: str = Field(min_length=1)
    product_details: str = ""
    target_audience: str = ""
    tone: Tone = "playful"
    tone_custom: str | None = None  # only used when tone == "custom"
    length_s: LengthS = 30
    optimize_for: Metric = "shares"

    @model_validator(mode="after")
    def _custom_tone_needs_text(self) -> Brief:
        # A "custom" tone is meaningless without the user's own description.
        if self.tone == "custom" and not (self.tone_custom and self.tone_custom.strip()):
            raise ValueError("tone_custom is required when tone == 'custom'")
        return self


# -----------------------------------------------------------------------------
# 3. Script -- the model output, rendered directly by the frontend
# -----------------------------------------------------------------------------
class _Timed(BaseModel):
    """Anything with a time span inside the video."""

    model_config = ConfigDict(extra="forbid")

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)

    @model_validator(mode="after")
    def _end_after_start(self):
        if self.end_s < self.start_s:
            raise ValueError(f"end_s ({self.end_s}) must be >= start_s ({self.start_s})")
        return self


class TimedText(_Timed):
    """A piece of text shown/spoken between start_s and end_s (hook, CTA)."""

    text: str = Field(min_length=1)


class Scene(_Timed):
    """One shot of the storyboard."""

    id: int = Field(ge=1)
    shot: str = ""             # what the camera shows
    voiceover: str = ""        # what is said
    on_screen_text: str = ""   # caption overlay (from sticker_text in the dataset)


class Script(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hook: TimedText
    scenes: list[Scene] = Field(min_length=1)
    cta: TimedText
    estimated_duration_s: float = Field(gt=0)
    hashtags: list[str] = []

    @model_validator(mode="after")
    def _scene_ids_unique(self) -> Script:
        ids = [s.id for s in self.scenes]
        if len(ids) != len(set(ids)):
            raise ValueError(f"scene ids must be unique, got {ids}")
        return self


# -----------------------------------------------------------------------------
# 4. PreferencePair -- one DPO training row (TRL standard prompt/chosen/rejected)
# -----------------------------------------------------------------------------
class PreferenceMeta(BaseModel):
    metric: Metric
    cluster_id: int
    chosen_vid: str
    rejected_vid: str
    chosen_pct: float = Field(ge=0, le=1)
    rejected_pct: float = Field(ge=0, le=1)
    brief_sim: float = Field(ge=-1, le=1)


class PreferencePair(BaseModel):
    prompt: str    # brief rendered with shared prompt template
    chosen: str    # Script JSON string from the high-engagement video
    rejected: str  # Script JSON string from the low-engagement video
    meta: PreferenceMeta


# -----------------------------------------------------------------------------
# 5. Manifest -- written next to every stage output (data version lineage)
# -----------------------------------------------------------------------------
class Manifest(BaseModel):
    stage: str                       # e.g. "preprocess"
    data_version: str                # version this stage wrote, e.g. "v1"
    input_version: str | None     # what it read, e.g. "raw/v1" (None for ingestion)
    git_commit: str
    created_at: str                  # ISO-8601 UTC, e.g. 2026-10-13T20:00:00Z
    params: dict = {}
    row_counts: dict[str, int] = {}
    output_files: list[str] = []
    extra: dict = {}                 # stage-specific info, e.g. HF dataset revision


# -----------------------------------------------------------------------------
# 6. API -- what POST /v1/generate returns (api_service -> frontend)
# -----------------------------------------------------------------------------
class VariantScore(BaseModel):
    """Engagement scorer output for one variant (see src/scorer/score.py)."""

    score: float = Field(ge=0, le=1)        # weighted mean of the percentiles
    percentiles: dict[str, float] = {}      # per metric, vs. the scorer's training set
    weights: dict[str, float] = {}          # the weights behind `score`


class Variant(BaseModel):
    id: str                                 # "A", "B", "C" -- display label
    script: Script
    score: VariantScore | None = None       # None without a scorer model or if scoring failed


class GenerateResponse(BaseModel):
    variants: list[Variant] = Field(min_length=1)  # best score first when scored
    model: str                              # which generator produced them, e.g. "stub"
    scorer: str | None = None               # scorer version used, None = unscored
    latency_ms: int = Field(ge=0)
