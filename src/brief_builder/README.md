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
# a local open model on a GPU (vLLM / Ollama): see cluster/README.md
# (how briefs/v1 was made, on Harvard FASRC)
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
one call per video, ~5,900 of them (2,600 before 2026-11-04).

**Resumable.** A run reads the briefs it already wrote and skips those `video_id`s, so an
interrupted run continues rather than paying twice. Rows in `failed.jsonl` are tried again.
`--fresh` ignores everything and starts over. Each brief is appended to `briefs.jsonl` the
moment it passes (local disk only; GCS has no append), so `wc -l` shows progress and a run
killed by a time limit keeps what it finished; the end of the run rewrites the file sorted.

**Ramp, do not burst.** The Gemini path makes one call at a time, at most one per second
(`max_concurrency`, `min_interval_s`); 429 / 5xx back off and retry; a **401 / 403 stops the
whole run**, saves what finished and exits with code 2. Never answer a 403 by re-running.
Grow the batch with `--limit`, checking `stats.json` between steps:

```bash
make briefs ARGS="--limit 20"     # then --limit 200, then no limit
```

| flag / env | effect |
|---|---|
| `BRIEF_BUILDER_MODE` | `mock` (default), `gemini` (Vertex AI), or `local` (an OpenAI-compatible server: vLLM on a cluster GPU, Ollama on a laptop; `LOCAL_LLM_URL`, `LOCAL_LLM_MODEL`, [cluster/README.md](cluster/README.md)) |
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
| `filtered.jsonl` | one row per video the content filter kept from the LLM: `video_id`, `split`, `categories` (never the matched words) |
| `manifest.json` | lineage, every parameter, and the baselines M2.8 must reuse |

## Content filter: what is screened before anything is sent to the LLM

Before sampling, every video's caption, hashtags and transcript go through
`shared/content_filter.py` (policy in `config/pipeline.yaml` `content_filter:`, term lists
in `src/shared/content_filter_terms.yaml`):

- **Blocking categories** (`sexual`, `hate`, `extremism`, `self_harm`, `hard_drugs`): the
  video is skipped. Its text is never sent to Gemini (or any other generator), and it is
  listed in `filtered.jsonl`. Skipping happens before sampling, so the split quotas are
  still filled.
- **Count-only** (`profanity`): reported in `stats.json`, nothing else. Everyday swearing
  is common in TikTok speech; dropping it would bias the data toward polished videos.
- **Personal data**: emails, phone numbers, URLs and @handles in the caption and the
  transcript are replaced by `[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]` in what is sent.
  The fidelity check compares the script with this masked transcript, i.e. exactly the
  text the model saw. Hashtags are screened but not masked (the Script reuses them).

Matching is whole-word, case-insensitive, and tolerant of repeated letters, single
separators and digit swaps (`p0rn`, `p.o.r.n`, `poooorn`); only a plural `s` is allowed as
a suffix. On the v1 modeling subset (8,919 rows) it skips 193 videos (hate 160, sexual 14,
self_harm 12, hard_drugs 7), counts profanity in 1,470 and masks 2,229 handles, 20 URLs and
4 emails. Limits: a word list misses paraphrase and context and only knows English; the
cloud model's own safety filter still runs after it.

`briefs/v1` was generated before this filter existed: 128 of its 5,890 rows would be skipped
today. Regenerate into a new version (`DATA_VERSION=v2`) rather than resuming v1, so the
change is visible in the lineage (docs/decisions.md 2026-11-11).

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
the quotas, which since 2026-11-04 take every video left after the creator cap
(4,718 / 580 / 592).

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
| `voiceover_precision` | share of the script's spoken words that came from the transcript — the direct hallucination measure, and the one that catches a transcript pasted into every segment | yes, `min_voiceover_precision` (0.9) |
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

| | plan | mock (2,600) | **Gemini, 20 videos** |
|---|---|---|---|
| schema validity | ≥ 95% | 100% | **100%** |
| `voiceover_recall` median | — | 1.000 | **1.000** (min 0.924, gate 0.8) |
| `voiceover_precision` median | — | 1.000 | **1.000** (min 1.000 — nothing invented) |
| no obvious hallucination | spot check 30 | — | replaced by the two numbers above, plus `review_sample.jsonl` |
| hook seconds (plan 3.5: 0–3 s) | — | 2.9 median | **3.0 median, 5.5 p90**, 3 / 20 over 5 s |
| hashtags all from the video | — | 20 / 20 | 16 / 20 (the other 4 proposed invented tags; they are dropped and flagged) |

The mock generator only cuts the transcript, so its 1.0 fidelity is true **by construction** —
a check of the pipeline, not a quality result. The Gemini column is the real measurement, on
`gemini-3.7-flash`, 2026-10-23.

### The full `briefs/v1` (2026-11-04)

5,890 briefs: 225 from `gemini-3.7-flash` (train only, written before the project was
restricted) and 5,665 from `Qwen/Qwen3-14B` on one A100 80 GB via vLLM on the Harvard FASRC
Cannon cluster, through the indexed prompt (docs/decisions.md 2026-11-04; the job, its setup
and what went wrong: [cluster/README.md](cluster/README.md)). Tracked by `data/briefs/v1.dvc`.

| | all | Qwen (5,665) | Gemini (225) |
|---|---|---|---|
| written / attempted | 5,890 / 5,890, 0 failed, 3 retried | | |
| split | train 4,718 / val 580 / test 592 | val and test entirely | train only |
| `voiceover_recall` | median 1.000, min 0.929 | | |
| `voiceover_precision` | median 1.000, **min 1.000** | by construction | measured |
| hook | 3.0 s median, 6.0 s p90 (the 60 s cap) | 15 words median | 9 words median |
| hashtags all from the video | 1,179 / 5,890 | 1,031 / 5,665 | 148 / 225 |
| tone | | playful 70%, emotional 18% | playful 69% |

Two known differences between the sources. Qwen's hooks usually take the whole 3-chunk
allowance (15 words), where Gemini's stopped at the first sentence, and its segment edges
fall on 5-word boundaries, so a sentence is sometimes split ("Nothing beats a jet to |
holiday"). Qwen also proposes invented hashtags far more often. Those are dropped and
flagged, so no row carries one, but `fidelity.hashtags_subset` cannot be read as
obedience across sources. Wall time for the 5,665 was ~80 min on the GPU, about 70 videos a
minute at `local_concurrency: 16`.

Cost: 20 videos cost 16,729 input / 7,577 output tokens, so the full 2,600 is roughly
**$3**. `stats.json` records the exact token counts; the dollar figure is only as good as
`brief_builder.cost_per_1m_tokens`, which still holds 2.5-flash list prices.

## Which Gemini model, and where

**The endpoint location is not `GCP_REGION`.** `gemini-3.7-flash` is a 404 under
`locations/us-central1`; Gemini is served from `global`, which is what `GEMINI_LOCATION`
defaults to. `GCP_REGION` stays what it is for Artifact Registry, Cloud Run and the VM.

**The model names move, and listing them is not the same as having access.** The 2.5 family
is retired for this project (404) even though `models.list()` still returns it. What a project
can actually call:

```bash
docker compose run --rm --entrypoint \
  "uv run --frozen --no-dev python -c 'from google import genai; \
   c=genai.Client(vertexai=True, location="global"); \
   print(c.models.generate_content(model="gemini-3.7-flash", contents="ok").text)'" brief_builder
```

Three models were compared on the same 20 videos. All reached 100% validity and 1.000 median
fidelity — the gate cannot separate them — so the choice came from the parts the model writes
itself:

| model | hook med / p90 | hooks > 5 s | hashtags all from video | ~cost for 2,600 |
|---|---|---|---|---|
| `gemini-3.5-flash` | 5.0 / 7.0 s | 10 / 20 | 4 / 20 | $2.87 |
| `gemini-3.5-flash-lite` | 5.3 / 12.2 s | 11 / 20 | 14 / 20 | $3.21 |
| **`gemini-3.7-flash`** | **4.8 / 6.4 s** | **8 / 20** | 12 / 20 | $3.08 |

(Those hook numbers are from before the seconds cap; it later brought `gemini-3.7-flash` to
3.0 / 5.5 s.) `gemini-3.5-flash` invented hashtags on 16 of 20 videos, which is the clearest
obedience difference between them.

## Known limitation: the CTA is whatever was said last

"Restructure, do not rewrite" means the CTA segment is the closing line of the transcript, and
many real videos simply do not end with a call to action — real examples from the run are
*"ta da. Thanks for watching."* and *"cautious with vaseline over retinal, it can increase
irritation."* A DPO model trained on these learns that a CTA is however the video ended.

This is a consequence of the rule, not a bug in it: the alternative is letting the LLM write a
CTA, which is exactly the rewriting that would erase the difference between high- and
low-engagement videos. If MS3 wants real CTAs, the honest route is to select for videos whose
closing line already is one, not to generate them.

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
| `sampling.py` | duration band, language filter, content filter, creator cap, stratified sample |

Shared code it relies on: `shared/content_filter.py` (what may be sent to the LLM),
`shared/subset.py` (which rows a model may learn from),
`shared/observed_score.py` (the label recipe), `shared/schemas.py` (`BriefRecord`).
