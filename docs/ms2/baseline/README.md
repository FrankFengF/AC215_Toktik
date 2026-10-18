# M2.10 — Baseline 2: zero-shot Qwen3.5-2B (CPU)

Goal for MS2: show that the generation half of the pipeline runs end to end
(Brief → prompt → LLM → Script JSON → scorer), and record a first number for MS3 to beat.
Code: `src/trainer/baseline_generate.py`, prompt `src/shared/prompt_template.py`,
config `config/pipeline.yaml` `baseline:`. Decisions: `docs/decisions.md` 2026-10-18.

| File | What it holds |
|---|---|
| `results.jsonl` | One row per video: brief, raw model output, parsed script, validity flags, latency, real vs zero-shot scores |
| `report.json` | Aggregates below |
| `manifest.json` | Lineage (processed/v1 + scorer/v1, git `074e62c`, all `baseline:` params, pinned model revision) |
| `run.log` | Console output of the Docker run (`docker compose run --rm trainer`, 2026-10-18) |
| `data/eval/v1.dvc` | DVC pointer to the full `eval/v1/` output (`uv run dvc pull data/eval/v1.dvc`) |
| `../sample_io/zero_shot_{1,2,3}.json` | Brief → prompt → script examples (#3 is the schema failure) |

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3.5-2B` @ `15852e8c`, text model only (1.9B), float32, CPU (e2-standard-4), non-thinking mode |
| Videos | The 5 **train** videos the M2.9 scorer rates highest, one per creator (modeling subset, 7,270 train rows) |
| Brief | Extracted from caption + hashtags + on-screen text + transcript by the same model (greedy); `length_s` = nearest of 15/30/60 to the duration, `optimize_for = shares` (set in code). Stand-in for the M2.7 Gemini brief_builder |
| Generation | One attempt per brief, temperature 0.7, top_p 0.8, top_k 20, seed 42, max 1,024 new tokens |
| Scoring | Same scorer (`creator_resid`, `no_caption`, default weights likes 0.2 / comments 0.3 / shares 0.5) on the real video's caption-free text and on `render_script(generated)` |

## Results

| Metric | Value |
|---|---|
| JSON valid rate | 5 / 5 |
| Schema pass rate | 4 / 5 (one script dropped `cta` and `estimated_duration_s`, putting the CTA in a last scene) |
| Mean abs. duration error (schema-valid) | 0.0 s |
| Mean generation latency | 184 s (367 new tokens, ~2 tokens/s) |
| Mean scorer score, real video | 0.991 |
| Mean scorer score, zero-shot script | 0.807 |
| Zero-shot > real | 0 / 5 |

| Video | Real score | Zero-shot score | Zero-shot pct. among real **test** videos | Schema |
|---|---|---|---|---|
| 7464630015238458656 | 0.994 | 0.865 | 97% | ok |
| 7513797543898123542 | 0.993 | 0.777 | 90% | missing cta |
| 7529450588837383431 | 0.992 | 0.887 | 98% | ok |
| 7548844225744342280 | 0.990 | 0.660 | 78% | ok |
| 7408944532793904426 | 0.987 | 0.842 | 96% | ok |

The last-but-one column ranks each zero-shot score against the scorer scores of the 839 real
test videos (median 0.49). Seeded generation is reproducible: a local run, a Docker run at `32dae4c` and the recorded Docker
run at `074e62c` produced byte-identical briefs and scripts.

## How to read this

1. **"Real > zero-shot" is built in, not a finding.** The videos were chosen *because* the
   scorer rates them highest, and they are in the scorer's training split. Any generator would
   lose this comparison.
2. **The scorer rates generic zero-shot scripts very highly**: 78–98th percentile of real test
   videos, with no fine-tuning. Every generated script ends with an explicit "share this / tag
   someone" CTA, and the comments / shares percentiles are near the top while likes stay around
   0.4. This is the scorer rewarding CTA wording, and it is the main risk for MS3: a policy
   optimised against this scorer (GRPO, on-policy DPO pairs) can raise the score by adding
   calls to share without the script getting better.
3. **The top of the scorer ranking is share-bait.** All five selected videos are aid appeals or
   prayer chains whose transcripts say "share this video" / "don't skip". Selecting by score
   picks up the same cue as point 2.
4. **Brief extraction by a 2B model hallucinates.** Video 4 is a Gaza aid appeal over a
   "Jet2 holiday" greenscreen meme; the extracted brief calls it "a dramatic shark attack
   scenario to promote a Jet2 Holiday deal". All five briefs came out `tone = emotional` and
   60 s. M2.7 should use the planned Gemini model and the 30-brief manual check.
5. n = 5. None of these numbers is a measurement of model quality; they show the stage runs
   and where it breaks.

## Why DPO next (and what to watch)

- Format: 1 of 5 zero-shot scripts already breaks the schema; SFT on M2.7 (brief → script)
  pairs should fix this cheaply.
- Content: zero-shot scripts are generic (stock shots, "share for hope") and copy the brief
  rather than the patterns of high-engagement videos. DPO on pairs from *observed* engagement
  (M2.8, plan option A) teaches what separates high from low videos on the same topic, which
  the scorer alone cannot judge reliably (point 2).
- Guard: before using the scorer as a reward (M3.5) or for on-policy pairs, check how much of
  its score comes from CTA phrases (e.g. score a script with and without its CTA).

## Reproduce

```bash
make baseline                                     # Docker, writes data/eval/v1/zero_shot/
# or without Docker:
uv run --project src/trainer python src/trainer/baseline_generate.py
BASELINE_N=1 uv run --project src/trainer python src/trainer/baseline_generate.py   # ~5 min
```

The first run downloads ~4.5 GB of weights (cached in the `hf_cache` compose volume).
Full run: ~20 min on the e2-standard-4 VM.
