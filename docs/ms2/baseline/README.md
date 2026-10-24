# M2.10 — Baseline 2: zero-shot Qwen3.5-0.8B (CPU)

Goal: show that the generation half of the pipeline runs end to end
(Brief → prompt → LLM → Script JSON → scorer), and record a first number for MS3 to beat.
Moved from MS2 to MS3 (status M3.0); the folder keeps its MS2 name because the step is still M2.10.
Code: `src/trainer/baseline_generate.py`, prompt `src/shared/prompt_template.py` (also used by
`api_service`), config `config/pipeline.yaml` `baseline:`. Decisions: `docs/decisions.md`
2026-10-18 (scope) and 2026-10-24 (model).

| File | What it holds |
|---|---|
| `results.jsonl` | One row per video: brief, raw model output, parsed script, validity flags, latency, real vs zero-shot scores |
| `report.json` | Aggregates below |
| `manifest.json` | Lineage (processed/v1 + scorer/v1, git `2dec756`, all `baseline:` params, pinned model revision) |
| `run.log` | Console output of the Docker run (`docker compose run --rm trainer`, 2026-10-24; transformers' "falling back to the reference PyTorch implementation" notices removed) |
| `data/eval/v1.dvc` | DVC pointer to the full `eval/v1/` output (`uv run dvc pull data/eval/v1.dvc`) |
| `../sample_io/zero_shot_{1,2,3}.json` | Brief → prompt → script examples (#3 is a schema failure) |

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3.5-0.8B` @ `2fc06364`, text model only, float32, CPU (e2-standard-4), non-thinking mode |
| Videos | The 5 **train** videos the M2.9 scorer rates highest, one per creator (`processed/v1/modeling.parquet`, 7,270 train rows) |
| Brief | Extracted from caption + hashtags + on-screen text + transcript by the same model (greedy); `length_s` = nearest of 15/30/60 to the duration, `optimize_for = shares` (set in code). Stand-in for the M2.7 Gemini brief_builder |
| Generation | One attempt per brief, temperature 0.7, top_p 0.8, top_k 20, seed 42, max 1,024 new tokens |
| Scoring | Same scorer (`creator_resid`, `no_caption`, default weights likes 0.2 / comments 0.3 / shares 0.5) on the real video's caption-free text and on `render_script(generated)` |

The setup is the same as the earlier 2B run, on the same 5 videos, so the two can be compared directly.

## Results

| Metric | 0.8B (this run) | 2B (2026-10-18, `074e62c`) |
|---|---|---|
| JSON valid rate | 5 / 5 | 5 / 5 |
| Schema pass rate | **2 / 5** | 4 / 5 |
| Mean abs. duration error (schema-valid) | 0.0 s | 0.0 s |
| Mean generation latency | **108 s** (498 new tokens, ~4.6 tokens/s) | 186 s (367 new tokens, ~2 tokens/s) |
| Model load (Docker, weights cached) | 69 s | 70 s |
| Mean scorer score, real video | 0.991 | 0.991 |
| Mean scorer score, zero-shot script | 0.772 | 0.807 |
| Mean zero-shot percentiles likes / comments / shares | 0.41 / 0.91 / 0.83 | 0.40 / 0.89 / 0.92 |
| Zero-shot > real | 0 / 5 | 0 / 5 |

| Video | Real score | 0.8B score | 0.8B pct. among real **test** videos | 0.8B schema | 2B score (pct.) | 2B schema |
|---|---|---|---|---|---|---|
| 7464630015238458656 | 0.994 | 0.747 | 88% | ok | 0.865 (97%) | ok |
| 7513797543898123542 | 0.993 | 0.807 | 93% | no cta / duration | 0.777 (90%) | no cta / duration |
| 7529450588837383431 | 0.992 | 0.694 | 82% | no cta / duration | 0.887 (98%) | ok |
| 7548844225744342280 | 0.990 | 0.825 | 95% | no cta / duration | 0.660 (78%) | ok |
| 7408944532793904426 | 0.987 | 0.788 | 91% | ok | 0.842 (96%) | ok |

The percentile columns rank each zero-shot score against the scorer scores of the 839 real test
videos (median 0.49). They are computed outside the script, with the trainer's own `real_text`
and the v1 scorer. The same computation reproduces the 2B percentages recorded earlier.
Seeded generation is reproducible: a local `uv run` and the recorded Docker run at `2dec756`
produced byte-identical briefs and scripts.

## How to read this

1. **"Real > zero-shot" is built in, not a finding.** The videos were chosen *because* the
   scorer rates them highest, and they are in the scorer's training split. Any generator would
   lose this comparison.
2. **Format is where 0.8B falls behind 2B.** All three failures have the same shape: the model
   closes the object after `scenes`, so `cta`, `estimated_duration_s` and `hashtags` are missing.
   2B's single failure had the same shape. In two of them (videos 3 and 4), the model keeps
   writing scenes *inside one scene object* with repeated keys. The JSON parser keeps the last
   value, so 744 generated tokens become one scene. Length makes this worse: the failures are
   the longer outputs (439–744 tokens vs 329–442 for the valid ones). Every brief asked for 60 s.
3. **"Duration error 0 s" overstates timing.** The two valid scripts copy
   `estimated_duration_s = 60` from the prompt, but their CTAs end at 53 s and 38 s. The metric
   only checks the field the prompt dictates. The evaluator (M3.4) should check that the last
   timestamp matches the requested length.
4. **The scorer still rates generic zero-shot scripts highly** (82–95th percentile of real test
   videos), with comments and shares percentiles near the top and likes around 0.4. The same
   pattern appeared with 2B. Scenes say "share the story" / "ready to share" even when the CTA
   is "Follow for more". The risk for MS3 stands: a policy optimised against this scorer can
   raise its score with share-bait wording.
5. **Brief extraction hallucinates at this size too.** Video 4 (a Gaza aid appeal over a
   "Jet2 holiday" greenscreen meme) again becomes `product = "Jet2 Holiday"`, here with
   "Gaza refugees" as the audience. 4 of 5 briefs are `tone = emotional`, and all are 60 s.
   M2.7 should use the planned Gemini model and the 30-brief manual check.
6. n = 5, one seed. None of these numbers measures model quality. The 2B / 0.8B difference in
   schema pass (4 vs 2 of 5) is suggestive, not significant.

## Why SFT / DPO next (and what to watch)

- Format: 3 of 5 zero-shot scripts break the schema in the same way. SFT on M2.7 (brief → script)
  pairs should fix this cheaply. Until then, `api_service` (`MODEL_MODE=local`) relies on
  Ollama's schema-constrained decoding, not on the model.
- Content: zero-shot scripts are generic (stock shots, "share for hope") and copy the brief
  rather than the patterns of high-engagement videos. DPO on pairs from *observed* engagement
  (M2.8, plan option A) teaches what separates high from low videos on the same topic, which
  the scorer alone cannot judge reliably (point 4).
- Guard: before using the scorer as a reward (M3.5) or for on-policy pairs, check how much of
  its score comes from CTA / "share" phrases (e.g. score a script with and without them).

## Reproduce

```bash
make baseline                                     # Docker, writes data/eval/v1/zero_shot/
make baseline BASELINE_N=1                        # one video, ~3 min
# or without Docker:
uv run --project src/trainer python src/trainer/baseline_generate.py
BASELINE_N=1 uv run --project src/trainer python src/trainer/baseline_generate.py
```

The first run downloads ~1.7 GB of weights (cached in the `hf_cache` compose volume).
Full run: ~13 min on the e2-standard-4 VM (model load + 5 × (brief + script)), ~5.5 GB peak RAM.
The 2B run is in git history (`docs/ms2/baseline/` and `data/eval/v1.dvc` at `72e75d9`).
