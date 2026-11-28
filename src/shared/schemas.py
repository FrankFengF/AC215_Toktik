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


# Scene count a GENERATED script is held to. Script itself accepts any count >= 1, because
# brief_builder restructures real videos, which have as many shots as they have.
GEN_MIN_SCENES, GEN_MAX_SCENES = 2, 5
# Hashtag count. The data has one tag per video (the dataset keeps one), and the fine-tuned
# model is trained on it, so the grammar must allow one; 5 caps a runaway list (a Step 0
# model wrote 10, some repeated). Prompts still ask for 2-5 (decisions.md 2026-11-26).
GEN_MIN_HASHTAGS, GEN_MAX_HASHTAGS = 1, 5


def script_generation_schema() -> dict:
    """JSON schema a generator's decoding is constrained to: Script with bounded scene and
    hashtag counts.

    Ollama turns the `format` schema into a grammar, so the model cannot write 1 or 9 scenes
    (the prompt alone did not hold it: 1 to 6 scenes in a 6-sample test, 2026-11-10).
    """
    schema = Script.model_json_schema()
    schema["properties"]["scenes"]["minItems"] = GEN_MIN_SCENES
    schema["properties"]["scenes"]["maxItems"] = GEN_MAX_SCENES
    schema["properties"]["hashtags"]["minItems"] = GEN_MIN_HASHTAGS
    schema["properties"]["hashtags"]["maxItems"] = GEN_MAX_HASHTAGS
    return schema


# -----------------------------------------------------------------------------
# 4. BriefRecord -- one row of briefs/<version>/briefs.jsonl (M2.7 brief_builder)
# -----------------------------------------------------------------------------
# A real video restructured into the (Brief, Script) pair it could have come from,
# plus how well it actually did. preference_builder (M2.8) reads these rows and
# pairs them; the trainer never sees the engagement numbers, only the pairs.
class MetricObservation(BaseModel):
    """One metric's OBSERVED outcome for one video (shared/observed_score.py).

    `pct` is kept because PreferenceMeta's bounded fields need it; `z` is what a
    margin between two videos should be computed from, since a percentile gap
    carries no magnitude.
    """

    model_config = ConfigDict(extra="forbid")

    count: float = Field(ge=0)
    rate: float = Field(ge=0)
    log_rate: float
    adj: float                              # minus the shrunk creator baseline, log10 units
    z: float                                # standardised within the split
    pct: float = Field(ge=0, le=1)


class BriefSource(BaseModel):
    """What the Script was built from, so "restructure, do not rewrite" is checkable."""

    model_config = ConfigDict(extra="forbid")

    transcript_words: int = Field(ge=0)
    had_sticker_text: bool = False
    hashtags: list[str] = []
    web_url: str = ""


class BriefFidelity(BaseModel):
    """The mechanical checks that replace "no obvious hallucination" with a number."""

    model_config = ConfigDict(extra="forbid")

    voiceover_recall: float = Field(ge=0, le=1)     # of the transcript's words, kept in the script
    voiceover_precision: float = Field(ge=0, le=1)  # of the script's spoken words, from the transcript
    hashtags_subset: bool                           # every hashtag came from the video
    # Always "empty" for MS3: 69% of the subset has no sticker_text, so the segment
    # is dropped rather than present for a third of rows (docs/decisions.md 2026-10-23).
    on_screen_source: Literal["empty", "sticker", "voiceover"] = "empty"


class BriefGeneration(BaseModel):
    """Provenance of this row: which generator, how many tries, what it cost."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["mock", "gemini", "local"]
    model: str = ""
    attempts: int = Field(ge=1)
    input_tokens: int = 0
    output_tokens: int = 0


class BriefRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str
    creator: str
    split: Literal["train", "val", "test"]
    duration_s: float = Field(gt=0)
    brief: Brief
    script: Script
    metrics: dict[str, MetricObservation]   # keyed by metric name (config engagement.targets)
    creator_n_videos: int = Field(ge=1)
    # False when the creator has too few videos for its baseline to mean anything:
    # the score is then a rescaled raw deviation, not a creator-adjusted one.
    creator_adjusted: bool
    source: BriefSource
    fidelity: BriefFidelity
    gen: BriefGeneration


# -----------------------------------------------------------------------------
# 5. PreferencePair -- one DPO training row (TRL standard prompt/chosen/rejected)
# -----------------------------------------------------------------------------
# M4 recipe (decisions.md 2026-11-25, docs/ms4/dpo_plan.md section 3). Supersedes the
# per-metric, cluster-based pair of the original plan, which was never built.
class PreferenceMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A: real vs real (the prompt is the chosen row's brief). B: a top real script vs an SFT
    # sample for the same brief (rejected_vid is None).
    arm: Literal["A", "B"]
    label: Literal["composite"] = "composite"   # 0.2/0.3/0.5 of observed per-split pct
    split: Literal["train", "val", "test"]
    chosen_vid: str
    rejected_vid: str | None = None
    chosen_creator: str
    rejected_creator: str | None = None
    # Observed composite (shared.train_format.composite_pct), in [0, 1]. None for a model sample.
    chosen_score: float = Field(ge=0, le=1)
    rejected_score: float | None = Field(default=None, ge=0, le=1)
    margin: float | None = None                 # chosen_score - rejected_score, > 0 for arm A
    brief_sim: float | None = Field(default=None, ge=-1, le=1)   # TF-IDF cosine, cross-creator
    length_s: LengthS
    # within_creator cancels the creator effect exactly (ICC 0.66-0.75); cross_creator needs a
    # larger margin and brief similarity; same_brief is arm B.
    pair_tier: Literal["within_creator", "cross_creator", "same_brief"]
    sampler: str | None = None                  # arm B: which SFT run wrote the rejected script
    prompt_version: str = "v2"


class PreferencePair(BaseModel):
    """One DPO row in TRL's conversational prompt / chosen / rejected format.

    prompt is shared.prompt_template.render_messages(brief) (system + user); chosen and
    rejected are shared.train_format.render_target strings that differ only in spoken text.
    prompt_swapped renders the REJECTED row's brief: the evaluation's control for "the model
    learned to prefer the script that matches its own brief" (arm A only).
    """

    model_config = ConfigDict(extra="forbid")

    prompt: list[dict]
    chosen: str
    rejected: str
    prompt_swapped: list[dict] | None = None
    meta: PreferenceMeta


# -----------------------------------------------------------------------------
# 6. Manifest -- written next to every stage output (data version lineage)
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
# 7. API -- what POST /v1/generate returns (api_service -> frontend)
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
    model: str                              # which generator produced them, e.g. "mock"
    scorer: str | None = None               # scorer version used, None = unscored
    candidates: int = Field(ge=1)           # valid scripts generated; variants = the best of them
    latency_ms: int = Field(ge=0)


class ScoreRequest(BaseModel):
    """POST /v1/score: rate one script (e.g. a variant the user edited) with the app's scorer."""

    model_config = ConfigDict(extra="forbid")

    script: Script
    optimize_for: Metric = "shares"         # sets the weights, as Brief.optimize_for does


class ScoreResponse(BaseModel):
    score: VariantScore                     # exactly what /v1/generate attaches to a variant
    scorer: str                             # scorer version that produced it
    latency_ms: int = Field(ge=0)


class ModelsResponse(BaseModel):
    """GET /v1/models: what this deployment serves, so any result can be traced to versions."""

    model_mode: str                         # MODEL_MODE: mock / local / remote
    model: str                              # generator, e.g. "qwen3.5:2b-q4_K_M" or "mock"
    model_ready: bool                       # same as /health
    n_candidates: int = Field(ge=1)         # scripts generated (and scored) per /v1/generate
    n_variants: int = Field(ge=1)           # the best of them that /v1/generate returns
    scorer: str | None = None               # scorer version, None = variants go out unscored
    scorer_metrics: list[str] = []          # metrics the scorer predicts (its percentiles)
    git_commit: str                         # code version of this image ("unknown" if not set)
