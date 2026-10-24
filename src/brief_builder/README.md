# brief_builder (M2.7)

Turns real videos into the `(Brief, Script)` pairs they could have come from.
`preference_builder` (M2.8) pairs those rows into DPO preferences; the trainer (M3.2)
learns from the pairs. This is the first stage of the model track, and everything after
it depends on it.

```
processed/<version>/modeling.parquet  ->  briefs/<version>/briefs.jsonl
```

## Run

```bash
make briefs-mock      # deterministic, no API, no credentials, no cost
make briefs           # Vertex AI Gemini -- COSTS MONEY, needs ADC (see below)
```

Without Docker, from the repo root:

```bash
BRIEF_BUILDER_MODE=mock uv run --project src/brief_builder \
    python src/brief_builder/build_briefs.py
BRIEF_BUILDER_MODE=mock uv run --project src/brief_builder \
    python src/brief_builder/build_briefs.py --limit 20 --fresh   # quick look
```

`BRIEF_BUILDER_MODE=gemini` needs `gcloud auth application-default login` (or the VM's
service account) and `GEMINI_MODEL` in `.env`. The stage is **not** part of `make pipeline`:
one call per video, ~2,600 of them.

**Resumable.** A run reads the rows it already wrote and skips those `video_id`s, so an
interrupted run continues rather than paying twice. `--fresh` ignores them and starts over.

| flag / env | effect |
|---|---|
| `BRIEF_BUILDER_MODE` | `mock` (default) or `gemini` |
| `DATA_VERSION` | which `processed/<version>` to read and `briefs/<version>` to write |
| `SAMPLE_N` | caps each split's quota, for a fast run |
| `--limit N` | stop after N videos (debugging) |
| `--fresh` | ignore previous output instead of resuming |

## Output

| file | contents |
|---|---|
| `briefs.jsonl` | one `shared.schemas.BriefRecord` per line: the Brief, the Script, the video's observed engagement, the fidelity numbers and the generation provenance |
| `failed.jsonl` | one row per video that never passed, with the last error |
| `stats.json` | validity rate, fidelity quantiles, token counts and the cost estimate |
| `review_sample.jsonl` | 30 rows (fixed seed) for the manual check the plan asks for |
| `manifest.json` | lineage, every parameter, and the baselines M2.8 must reuse |

## What the design is, and why

Every rule here is a row in `docs/decisions.md` (2026-10-23). The short version:

**The model chooses words, the code computes numbers.** Gemini returns the Brief fields plus
`segments` — which transcript words belong to the hook, each scene and the CTA — and nothing
else. All times come from `scripts.assign_times`, proportional to how much is said in each
segment and pinned so `estimated_duration_s == length_s` exactly. A miscounted second
therefore cannot fail the schema, and the schema pass rate ends up equal to the parse rate.

**Duration band, not nearest length.** `Brief.length_s` only allows 15 / 30 / 60, but 40% of
the modeling subset runs longer than 60 s. Videos outside `duration_bands`
(11–75 s) are skipped rather than squeezed into the nearest value, which would teach DPO that
the requested length may be ignored. This keeps ~74% of the subset (8,919 → 6,614), well above
the 2,600 rows the quotas need.

**`on_screen_text` is always empty.** 69% of the subset has no `sticker_text` at all. Copying
it where it exists would make the segment present for a third of rows and absent for the rest;
inventing it breaks the rule below. Consequence to accept: a DPO-tuned model will also emit
empty `on_screen_text`, so that UI field stays blank until MS3 adds a serving-side rule.

**"Restructure, do not rewrite", measured.** This is the rule the stage exists to protect: if
the LLM polishes the wording, the difference between a high- and a low-engagement video is
polished away with it and the DPO pairs carry nothing. A prompt instruction cannot enforce
that, so `scripts.fidelity` measures the output against the source:

| number | meaning | gated? |
|---|---|---|
| `voiceover_recall` | share of the transcript's words that survived into the script | yes, `min_voiceover_recall` (0.8) |
| `voiceover_precision` | share of the script's spoken words that came from the transcript — the direct hallucination measure | reported |
| `hashtags_subset` | the model proposed no hashtag the video did not have | reported; invented ones are dropped, the row is kept |

Multiset overlap, not set overlap, so repeating one word cannot stand in for the rest of the
transcript. Tokenising is Unicode-aware: an ASCII-only pattern scored every non-Latin
transcript as "rewritten" when nothing had been.

**Non-English speech is skipped.** preprocess keeps a video when its caption **or** its audio
is English, so ~0.25% of the subset is an English caption over Urdu, Korean or Arabic speech.
Their transcript cannot become an English voiceover (`min_latin_word_fraction`).

## The observed score

Each row carries, per metric, what the video actually did — never what the scorer predicts.
Labelling pairs with the scorer's own output would train DPO on the scorer's opinion, and that
opinion is at chance exactly where it would be used (within-creator pairwise 0.535 / 0.593 /
0.600). The recipe is `shared/observed_score.py`:

```
adj = log_rate - mu - c_hat        c_hat = n_k/(n_k + lambda) * (mean_k - mu)
z   = adj / sd(adj)                pct = percentile of z
```

`c_hat` is a **shrunk** creator mean. A plain creator residual is degenerate on this corpus:
62% of train rows come from creators with a single train video, where `y - mean(creator)` is
identically 0. Shrinkage keeps one scale for every row — but it creates no information, so
`creator_n_videos` and `creator_adjusted` travel with the score and M2.8 decides how much to
trust it. `mu`, `lambda` and `sd` for every (split, metric) go into the manifest:
**preference_builder must read them, not re-derive them**, or the two stages will disagree.

Estimated per split, over every row of that split — before the duration band and before
sampling, so a creator's baseline does not move because we filtered differently.

## Sampling

The plan says "prefer `is_marketing`". That is vacuous here (128 of 7,270 train rows; `is_ad`
is false everywhere), so it is a keep-all quota and the real sort is the observed score.
Pairs are built between a high and a low video in one topic cluster, so a flat random sample
would spend its budget in the middle of the distribution where no pair can be made.

1. all marketing rows in the band (few, so nearly free);
2. at most `max_videos_per_creator` (3) per creator, most extreme `z` first, counting the
   marketing rows already taken;
3. `tail_quota` (0.8) of what is left from the top and bottom 30% of `z`, the rest from the
   middle. `stratify_on` is `shares` — the metric DPO trains on.

## `optimize_for` is meaningless in these rows

`Brief.optimize_for` is left at its default. It is set per metric by preference_builder, which
uses the same brief once per metric it builds pairs for. Do not read anything into its value
here.

## SFT and DPO must not share videos

SFT trains on `split == "train"` only. `val` / `test` rows exist so M2.8 can build
pair-validation sets from creators SFT never saw — splits are creator-disjoint, which is what
makes that work. Carving DPO's validation pairs out of `train` instead would mean validating on
scripts SFT was trained to reproduce, and the DPO validation curve would stop meaning anything.
The manifest states this as `extra.sft_scope`.

## Done criteria

| | plan | status |
|---|---|---|
| schema validity | ≥ 95% | mock: **100%** (2,600 / 2,600 on `processed/v1`) |
| no obvious hallucination | manual spot check of 30 | replaced by a number: median `voiceover_recall` ≥ 0.9, plus `review_sample.jsonl` for the manual pass |

The mock generator only cuts the transcript, so it scores 1.0 on both fidelity measures by
construction — that is a check of the pipeline, **not** a quality result. The numbers that
matter come from the Gemini run, which needs credentials and a budget.

Cost estimate for the real run: ~2,600 calls at roughly 900 input / 500 output tokens is about
**$4–5** on `gemini-2.5-flash` list price. `stats.json` records the actual token counts and
recomputes the cost from `brief_builder.cost_per_1m_tokens`.

## Reproducibility

The mock path is deterministic: the same inputs select the same videos and cut them the same
way. Verified by running it bare-metal on an Apple M-series laptop and in Docker on the
`scriptcue-dev` VM (linux/amd64) — **the same 2,600 `video_id`s, the same counts, the same
`stats.json`**.

`briefs.jsonl` is nevertheless **not byte-identical across architectures**. The observed-score
columns differ in the last floating-point digit (e.g. `likes.z` 0.5159476718177449 against
0.5159476718177454, ~1e-16), because the variance components and the standardisation are
accumulated by numpy in a different order on arm64 and amd64. Compare `stats.json` and the
selected `video_id`s, not the md5 — the same caveat the scorer's `model.joblib` carries in the
root README.

## Files

| file | role |
|---|---|
| `build_briefs.py` | the stage: choose videos, generate, assemble, validate, write |
| `prompts.py` | the Gemini request, its response schema, and reading the answer |
| `generators.py` | `mock` and `gemini` backends behind one interface |
| `scripts.py` | segments → `Script`, the timing, and the fidelity measures |
| `sampling.py` | duration band, language filter, creator cap, stratified sample |

Shared code it relies on: `shared/subset.py` (which rows a model may learn from),
`shared/observed_score.py` (the label recipe), `shared/schemas.py` (`BriefRecord`).
