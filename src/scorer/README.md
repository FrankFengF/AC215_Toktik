# scorer — M3 final scorer model (TF-IDF + MiniLM ridge; M2.9 v1 TF-IDF ridge kept as a rung)

Given the text of a short-video script, the scorer returns one scalar in `[0, 1]`
that is used to **rank** candidate scripts by expected engagement.

Every number in this document comes from a file in the repo or is recomputed from
`data/processed/v1/videos.parquet`:

| Source | What it holds |
|---|---|
| `docs/ms2/scorer/metrics.json` | Final run (Docker, 2026-10-18, modeling subset = transcript ≥ 15 words): every model × text variant × target variant × split × metric, the chosen ridge alphas and their CV curves |
| `docs/ms2/scorer/manifest.json` | Lineage of that run (input version, git commit `c59cac7`, params incl. `modeling_subset`, row counts) |
| `docs/ms2/scorer/train_run.log` | Console output of that run |
| `docs/ms2/scorer/eb_diagnostic.txt` | Output of `--eb-diagnostic` (section 5) |
| `docs/ms2/scorer/permutation.json`, `permutation_run.log` | Output of `permutation_test.py` on the deployed config (section 6.4) |
| `docs/decisions.md` (2026-10-18) | Modeling subset, alpha criterion, pinned target variant, no test-based reselection |

Two earlier runs are referred to for comparison only:

- **≥ 1-word run**: same code and CV, but any non-empty transcript (10,337 rows). Its
  `metrics.json` is the version of `docs/ms2/scorer/metrics.json` in the working tree just
  before this run; its key numbers are also in `docs/decisions.md` 2026-10-18.
- **alpha = 1 run**: ≥ 1-word subset, no CV, alpha = 1 everywhere:
  `git show 8e13359:docs/ms2/scorer/metrics.json`. The first permutation test came from this
  run (raw target); it is superseded by `permutation_test.py` on the deployed config
  (section 6.4).

---

## 0. The deployed model: M3 final scorer model, TF-IDF + MiniLM ridge (2026-11-03)

Sections 1–9 below document v1 and the ladder. That ladder is still trained on every
run, and v1 is still the comparison row. **The saved model is no longer v1.** What changed,
and why (docs/decisions.md 2026-11-03):

| | |
|---|---|
| **Model** (`scorer.deploy_model: tfidf_minilm`) | v1's TF-IDF features (`no_caption` text), stacked with frozen, mean-pooled `sentence-transformers/all-MiniLM-L6-v2` vectors. The vectors are standardised with train statistics and scaled by `encoder.dense_scale` = 0.01. One multi-output ridge (`minilm_ridge_alpha` = 1.0) over the three `creator_resid` log-rates. |
| **Score** | Unchanged: each predicted metric → its percentile among the training predictions → weighted 0.2 / 0.3 / 0.5 (`default_weights`). |
| **Reported metric** | One composite label, `0.2·pct(likes) + 0.3·pct(comments) + 0.5·pct(shares)`, with train-split percentiles (`composite.py`). Two pairwise accuracies on it: **`rand_pair`** over every pair in the split (primary), and **`wc_pair`** over same-creator pairs, which must stay above chance. Both are in `metrics.json` under `results.<rung>.composite`, with creator-bootstrap 95% intervals for the deployed and v1 rows. |
| **How it was chosen** | notebooks 04 / 05 on `research/M2.9-v2-encoder` (`docs/experiments.md` §8–§9 there). It is the highest-`rand_pair` model whose `wc_pair` interval excludes 0.5 on test. The hyperparameters are pinned in config, not re-searched per run. |
| **Encoder weights** | Pinned by HF revision (`encoder.revision`). The scorer and api_service images pre-download that revision (`ARG MINILM_REVISION` in both Dockerfiles; keep them in sync with config), so containers embed without network access. torch is the CPU build on Linux. |
| **Tracking** | `train_scorer.py` logs to W&B (project `scriptcue-scorer`, job type `train-scorer`) when `WANDB_API_KEY` or `WANDB_MODE` is set: config, the composite table per rung, the deployed and v1 metrics in the run summary, and `model.joblib` + `metrics.json` + `manifest.json` as a `model` artifact. Without a key the run is untracked; `--no-wandb` forces that. Tracking never stops training. |
| **Back to v1** | Set `deploy_model: tfidf`. `score.py` loads either bundle: a v1 bundle has no `encoder` key. |

Composite accuracies from a full local run (8,919 rows; identical to notebook 05):

| rung | val rand | val wc | test rand | test wc |
|---|---|---|---|---|
| **TF-IDF + MiniLM, `creator_resid` (deployed)** | **0.626** [0.602, 0.650] | 0.520 [0.468, 0.571] | **0.612** [0.590, 0.636] | **0.602** [0.523, 0.650] |
| TF-IDF (v1), `creator_resid` | 0.615 | 0.514 | 0.603 | 0.602 |
| metadata, `creator_resid` | 0.561 | 0.486 | 0.549 | 0.456 |
| mean | 0.500 | 0.500 | 0.500 | 0.500 |

Null bands (notebook 05, 300 shuffles): `rand_pair` ≤ 0.522 on both splits, `wc_pair` ≤ 0.569
(val) / 0.564 (test). **No rung clears the `wc_pair` null on val.** Test informed the selection
(the constraint could only be checked there), and the +0.01 `rand_pair` over v1 is inside
unpaired intervals.

Cost: embedding the 8,919 rows took 140 s on an M1 Pro CPU, and the full run 4.6 min. Each
scored script needs one MiniLM forward pass. The scorer and api_service images grow by the
CPU torch wheel plus ~90 MB of weights.

---

## 1. What this component is

Downstream uses:

1. **M2.8** preference_builder — split candidates into chosen / rejected when building DPO pairs
2. **M3.4** evaluator — offline metric comparing zero-shot / SFT / DPO
3. **M2.13 / M3.8** api_service / frontend — a score shown next to each generated variant
4. **M3.5** — GRPO reward

The key premise: **every consumer needs only an ordering, not a calibrated value.** No step
uses a "predicted engagement rate" as a number. Most of the design follows from this.

---

## 2. How to run

**Input:** `processed/<version>/modeling.parquet` — the modeling subset that M2.6 preprocess
saves next to `videos.parquet` (section 3).
**Output:** `scorer/<version>/{model.joblib, metrics.json, manifest.json}`. Set
`SCORER_VERSION` to write to `scorer/<SCORER_VERSION>/` instead, while still reading
`processed/<version>/`. Cloud runs use this so they do not overwrite the deployed model.
Paths go through `shared.io_utils.data_path`, so `STORAGE_MODE=local|gcs` in `.env` decides
whether this is `./data` or `gs://$GCS_BUCKET`. Config: the `scorer:` section of
`config/pipeline.yaml`, plus `engagement:` (targets, prior, creator threshold) and
`modeling_subset:` (which rows are modelled, section 4.2).

### In Docker (the way `make pipeline` runs it)

```bash
docker compose build scorer
docker compose run --rm scorer                       # train + evaluate, ~2 min on the dev VM
make pipeline                                        # ingestion -> preprocess -> scorer
make pipeline-sample                                 # same with SAMPLE_N=500 into data/*/sample/

# inference (Script JSON -> score) inside the container
docker compose run --rm --entrypoint "uv run --frozen --no-dev python scorer/score.py" scorer --demo
```

### Locally (from the repo root)

```bash
uv run --project src/scorer python src/scorer/train_scorer.py --inspect        # print parquet schema, exit
uv run --project src/scorer python src/scorer/train_scorer.py --eb-diagnostic  # section 5 evidence, exit
uv run --project src/scorer python src/scorer/train_scorer.py                  # full train + eval
SAMPLE_N=2000 uv run --project src/scorer python src/scorer/train_scorer.py --no-bootstrap  # smoke run

uv run --project src/scorer python src/scorer/permutation_test.py   # section 6.4, ~4 min, after training
uv run --project src/scorer python src/scorer/permutation_test.py --n 100

uv run --project src/scorer python src/scorer/score.py --demo
uv run --project src/scorer python src/scorer/score.py --demo --optimize-for shares
uv run --project src/scorer python src/scorer/score.py --script my_script.json

uv run pytest -q tests/unit/test_scorer.py tests/unit/test_subset.py
```

`--inspect` and `--eb-diagnostic` are read-only and do not overwrite the model.

`SAMPLE_N` samples a fixed fraction of each split (seed 42) so no split is emptied. Under
pandas 3, `groupby("split").apply(...)` dropped the `split` column; `take_sample` now uses a
plain loop over groups. On tiny samples some metrics have no data (e.g. no creator with two
videos in a split) and the console table prints `n/a` for them instead of crashing.

---

## 3. Files

```
src/scorer/
├── README.md          this file
├── Dockerfile         python:3.11-slim + uv; build context is src/
├── pyproject.toml     component dependencies (uv.lock pinned)
├── __init__.py        makes `scorer` a package (needed for the pickle path, see below)
├── normalize.py       PercentileNormalizer (own module so its pickle path is stable)
├── embed.py           frozen MiniLM encoder (SentenceEmbedder), DenseBlock, stack_features
├── composite.py       composite label + rand_pair / wc_pair with creator-bootstrap intervals
├── tracking.py        optional W&B run (no-op without WANDB_API_KEY / WANDB_MODE)
├── train_scorer.py    train + model ladder + alpha CV + deployed rung + save; --inspect / --eb-diagnostic / --no-wandb
├── permutation_test.py  shuffled-label refits of the deployed config -> scorer/<version>/permutation.json
└── score.py           inference: Script -> scalar score (EngagementScorer, render_script)
src/shared/subset.py   load_modeling_rows(): reads processed/<version>/modeling.parquet (the subset preprocess saved)
tests/unit/test_scorer.py, tests/unit/test_subset.py
docs/ms2/scorer/       metrics.json, manifest.json, train_run.log, eb_diagnostic.txt, permutation.json of the final run
```

Config, IO and manifests come from `src/shared/` (`config.py`, `io_utils.py` incl.
`read_joblib` / `write_joblib`, `manifest.py`, `subset.py`); the scorer has no IO helpers or
row filters of its own.

**Why `normalize.py` is a separate module, and why the code stays in a `scorer/` package.**
The fitted normaliser is pickled into `model.joblib` and unpickled by *other* processes
(api_service, evaluator, preference_builder). Pickle records a class by its import path. A
class defined in a module run as a script is recorded as `__main__.PercentileNormalizer`, which
no other process can find. This was a real bug. Keeping the class in `scorer/normalize.py`
records it as `scorer.normalize.PercentileNormalizer`. For the same reason the Dockerfile copies
the code into `/app/scorer/` rather than flat into `/app/` (decisions.md 2026-10-18): the path
`scorer.normalize` must exist wherever the model is loaded. Do not move the class back into
`train_scorer.py`.

---

## 4. What it does

### 4.1 Model

```
text -> TF-IDF (1-2 grams) -> Ridge (multi-output) -> 3 predicted log-rates
                                                       | percentile vs. training predictions
                                                 3 percentiles -> w . pct -> one scalar score
```

- **Targets:** `likes_log_rate`, `comments_log_rate`, `shares_log_rate`, i.e.
  `log10((count + 1) / views)`, as preprocess ships them.
- **Estimator:** multi-output ridge regression. The Frobenius-norm penalty separates over
  columns, so this is **exactly three independent ridges sharing one design matrix**; it is one
  call only so there is one object to serialise. Real multi-task sharing needs a shared encoder
  (v2).
- **Design matrix** (deployed `no_caption` variant): 7,270 × 24,729 sparse, density 0.42%,
  **p/n = 3.40 (p > n)**. Regularisation is not fine-tuning here; it is what makes the
  estimator defined at all. **Individual coefficients cannot be read as effects.**
- **Ridge alpha:** chosen per variant by grouped cross-validation on train (section 4.5).

### 4.2 Population: the shared modeling subset (transcript ≥ 15 words), 8,919 rows

Preprocess builds `text` from four segments: `[CAPTION]`, `[HASHTAGS]`, `[ON-SCREEN]`,
`[TRANSCRIPT]`. Preprocess **keeps all 34,525 rows** and only flags `has_transcript` /
counts `transcript_words` (decisions.md 2026-10-13), so the dataset itself stays general.

Every **modeling** stage — scorer, brief_builder (M2.7), preference_builder (M2.8) — trains on
the same subset, defined once in `config/pipeline.yaml`:

```yaml
modeling_subset:
  require_transcript: true
  min_transcript_words: 15
```

and applied once, in preprocess, by `shared/subset.py:select_modeling_rows(df, cfg)`; the result is
saved as `processed/<version>/modeling.parquet`, which the scorer loads. No stage has its own
filter, so their numbers stay comparable (decisions.md 2026-10-18, "option B"). In v1 this keeps
**8,919 of 34,525 rows (25.8%)**: train 7,270 / val 810 / test 839. Of the 10,337 rows with any
transcript, 1,418 have 1–14 transcript words and are dropped.

Why this subset (decisions.md 2026-10-18):

- **A Script's voiceover comes from the transcript.** Without one, brief_builder can only leave
  the voiceover empty (chosen and rejected would then differ in *format*, which DPO learns) or
  let the LLM invent it (breaks M2.7's "restructure, do not rewrite").
- **The scorer only reads caption-free text.** The caption is not subtitles; it is the text
  posted under the video, and a **generated script has no caption** (`render_script` in
  `score.py` never emits a `[CAPTION]` segment). Across all 34,525 rows, removing the caption
  leaves a **median of 2 words**; 55.7% of rows keep 3 words or fewer (79.4% of the rows
  without a transcript). For most videos the caption *is* the text; training and evaluating on
  those rows measures a population we will never serve.
- **15 words is plan 3.4's original floor**: shorter transcripts cannot be split into hook /
  scenes / CTA.
- **Volume is enough** for M2.7 / M2.8, and **filtering in the consumers (not in preprocess)
  leaves the `split` column untouched**, so the creator-disjoint split, the EDA and earlier
  numbers stay valid.

On this subset the caption-free text has a median of 77 words (median transcript: 70 words),
comparable to a generated script.

> Restricting to rows with a transcript is what the team rejected on 2026-10-13 for the
> **dataset as a whole**. That rejection still stands (preprocess keeps every row); the subset
> applies to **modeling stages only**, whose job is to produce and score **generated scripts**,
> not to represent TikTok. The two decisions do not conflict.

### 4.3 Split

The split is **not made here**; the scorer reuses preprocess's `split` column: **grouped by
creator**, 80/10/10, seed 42. On the modeling subset there is **zero creator overlap** between
any two splits.

| split | rows | creators | creators with ≥ 3 videos |
|---|---|---|---|
| train | 7,270 | 5,242 | 300 |
| val | 810 | 660 | 31 |
| test | 839 | 638 | **42** |

A grouped split is required. On the modeling subset, restricted to creators with ≥ 3 videos
(373 creators, 2,218 rows), the creator mean alone explains 63–66% of the variance of each
log-rate (in-sample R²; the EDA's leave-one-out estimate on all rows is 46–57%, decisions.md
2026-10-13). With a row-wise i.i.d. split a model could score well by memorising each creator's
vocabulary.

### 4.4 Evaluation

Two estimands; **the within-creator one is primary**:

- **Marginal (across creators):** inflated by creator effects. A model that only learned "what
  topics big accounts post about" scores well here.
- **Within-creator:** compares only videos of the same creator, which conditions away the
  creator confounding entirely, **and matches the deployment task** (at generation time we
  compare candidates for a fixed brief, with no creator attached).

| Metric | Definition |
|---|---|
| Spearman ρ | Pearson correlation of ranks |
| Spearman 95% CI | percentile bootstrap, 1,000 row resamples (`bootstrap_n`) |
| Binarised AUC | keep the top 30% and bottom 30% of y, drop the middle 40%, ROC AUC |
| Within-creator Spearman | per creator (≥ 3 videos), convert y and p to **centred ranks** `(rank − 0.5)/n`, pool, one ρ |
| **Pairwise accuracy** | pair correct if `sign(yᵢ − yⱼ)` = `sign(pᵢ − pⱼ)`; tied prediction = half credit; chance = 0.500. Overall: 20,000 sampled pairs. Within-creator: all pairs of the same creator, CI by bootstrap over creators |

Every model is **scored against the raw log-rate**, whatever target it was trained on, so all
variants are comparable.

Two implementation details worth knowing:

1. **The `− 0.5` in the centred rank fixes a real bug.** With the usual `rank / n`, a fully tied
   group maps to `(n + 1)/(2n)`, which **varies with group size**. A constant predictor was then
   silently encoding "how many videos this creator posted" and produced a spurious correlation
   of 0.18 (in an early version). With `− 0.5`, ties always sit at exactly 0.5 and a constant
   predictor scores exactly 0 (unit test
   `test_within_creator_spearman_of_constant_prediction_is_zero`).
2. **Within-creator pairs are enumerated, not sampled.** In test only 462 distinct
   within-creator pairs exist (309 rows in creators with ≥ 2 videos; val: 320 pairs). An
   earlier version drew 20,000 pairs with replacement from the few hundred that exist and
   reported a precision we do not have. The CI is a bootstrap over **creators**, because pairs
   inside one creator share videos and are not independent. A pair needs 2 videos while the
   within-creator Spearman needs 3 (test: 42 creators / 177 rows), so the two within-creator
   numbers run on slightly different rows.

### 4.5 Ridge alpha: grouped CV on train creators

With p/n ≈ 3.4 the result can depend on alpha, and sklearn's default of 1.0 is not a choice.
Alpha is chosen separately for every (text, target) variant (`make_cv_folds`, `select_alpha`):

- **5-fold `GroupKFold` over train creators** (`cv_folds: 5`, grid
  `ridge_alpha_grid: [0.3, 1, 3, 10, 30, 100]`). Grouped, because row-wise folds would reward
  an alpha that memorises creator vocabulary. Train only, so val stays clean for the target
  variant and test stays clean for the report. The TF-IDF vectoriser is refitted inside each
  fold so the vocabulary and IDF never see the held-out creators.
- **Criterion = within-creator Spearman of the pooled out-of-fold predictions**, averaged over
  the three metrics and scored against the raw log-rates. Pooling is valid because folds are
  grouped: all of a creator's videos are predicted by the same fold model. Pooling lets all 300
  train creators with ≥ 3 videos count, against 31 on val. Ties go to the larger alpha.
- **Overall Spearman was tried first and rejected** (decisions.md 2026-10-18, on the ≥ 1-word
  subset). It picked alpha = 10, which raised overall test ρ but lowered every within-creator
  test metric (e.g. shares within-creator pairwise 0.637 → 0.595). It rewards between-creator
  topic signal, which is the wrong estimand.

CV curves (mean within-creator Spearman of out-of-fold predictions; chosen alpha in bold):

| variant | 0.3 | 1 | 3 | 10 | 30 | 100 | chosen |
|---|---|---|---|---|---|---|---|
| tfidf / no_caption / raw | 0.1060 | 0.1066 | **0.1077** | 0.1052 | 0.0967 | 0.0932 | 3 |
| tfidf / no_caption / eb | **0.1064** | 0.1034 | 0.1033 | 0.1052 | 0.0971 | 0.0946 | 0.3 |
| tfidf / no_caption / creator_resid ★ | 0.0838 | **0.0947** | 0.0931 | 0.0939 | 0.0936 | 0.0787 | 1 |
| tfidf / full / raw | 0.1263 | 0.1350 | **0.1386** | 0.1323 | 0.1195 | 0.1118 | 3 |
| tfidf / full / eb | 0.1211 | **0.1378** | 0.1365 | 0.1285 | 0.1213 | 0.1117 | 1 |
| tfidf / full / creator_resid | 0.1064 | 0.1138 | **0.1150** | 0.1058 | 0.0983 | 0.0926 | 3 |

What this shows:

- **The curve is flat over most of the grid** (no_caption, alpha 0.3–10: 0.083–0.108; for
  each no_caption variant the chosen alpha beats its grid neighbours by at most 0.003, except
  creator_resid vs alpha 0.3). Only alpha = 100 is worse for every variant. **Alpha is not a lever for this model**;
  the CV mainly guards against the extremes. `eb` landing on the edge of the grid (0.3) is
  within that flat region, not a sign the grid is too narrow.
- **CV within-creator ρ (~0.09–0.11 over 300 train creators) is well below the test
  within-creator ρ (0.12–0.31 over 42 creators, section 6.1).** The CV number pools many more
  creators and is the more reliable estimate; **the test within-creator numbers are probably
  optimistic**.
- On the ≥ 1-word run, `creator_resid` had alpha 1 and 10 within 0.001 of each other in CV, yet
  test within-creator pairwise moved from 0.571 / 0.584 / 0.640 (alpha 1) to
  0.520 / 0.566 / 0.599 (alpha 10). A choice that CV cannot separate moved the test numbers by
  up to 0.05 — a measure of how thin the test within-creator estimand is.

### 4.6 Deployed variant: `no_caption` text, `creator_resid` target (pinned)

**Text variant.** Only `no_caption` may be deployed (`deploy_text_variant`). Training with the
caption and serving without it is a train/serve skew; the caption-vocabulary weights would
never fire at inference. `full` stays in the tables as a ceiling.

**Target variant.** Three training targets are compared:

- `raw` — the `*_log_rate` column as shipped
- `eb` — Empirical-Bayes smoothed rate (plan 3.4 layer 1; section 5)
- `creator_resid` — the raw log-rate minus the creator's training mean (creators with ≥ 3
  train videos; others and all val/test creators fall back to the global mean, which is a
  constant shift and does not change the ranking)

The deployed target is **pinned to `creator_resid`** in config (`scorer.deploy_target_variant`),
not chosen by val argmax (decisions.md 2026-10-18). Reason: on val the three are statistically
indistinguishable — every within-creator pairwise CI on val contains 0.5 (section 6.2), with
only 31 creators / 320 pairs. Maximising val would pick on noise. Since creator confounding
(~65% of variance) is the main threat to this model, we deploy the variant that removes the
creator mean from the training target. The val argmax is still computed and stored in
`metrics.json` (`selected.val_best`).

How robust the pin has been:

- **This run:** `creator_resid` is **also the val argmax** (mean within-creator pairwise 0.541
  vs eb 0.515, raw 0.507). On the ≥ 1-word run the val order was the reverse (eb 0.523,
  raw 0.522, creator_resid 0.513). A val ranking that flips completely between two closely
  related subsets is itself evidence that val cannot choose here.
- **Test (section 6.1):** `creator_resid` sits between the other two: below `eb` on all three
  outcomes, above `raw` on comments and shares, below `raw` on likes. On the ≥ 1-word run it
  was the lowest of the three on every outcome. All gaps are inside overlapping CIs.
- **We do not reselect on test** (decisions.md 2026-10-18): choosing on test would make it a
  second validation set, and the within-creator test metrics rest on ~40–50 creators and move by
  ~0.05 between configurations CV rates as equal. The pin is justified by creator confounding,
  not by a metric.

`score.py` reports the raw model output in residual units (`model_output_units:
creator_resid`); only the percentile score is meant to be consumed.

### 4.7 Percentile normalisation and weights

The three log-rates differ in spread by ~3× on the log scale (sd on the modeling subset:
shares 0.627, comments 0.439, likes 0.212; `eb_diagnostic.txt`) and by two orders of magnitude
on the rate scale. **A weighted sum of raw predictions is dominated by shares**: a weight of 0.3
would not give 30% influence and a UI slider would do almost nothing.

So each prediction is first mapped to `[0, 1]` through the **empirical CDF of the training-set
predictions** (`PercentileNormalizer`), then weighted. The default weights
`{likes: 0.2, comments: 0.3, shares: 0.5}` (`scorer.default_weights`) are a **product decision,
not a fitted quantity**. `score.weights_for_metric` turns `Brief.optimize_for` into 0.8 on the
chosen metric and 0.1 on each of the others.

---

## 5. Why `eb` (Empirical-Bayes smoothing) does nothing

Plan 3.4 layer 1 specifies a smoothed rate `(count + α)/(views + β)` with β = 1000, i.e. "the
prior carries 1000 views worth of evidence". That is a sensible default for a corpus whose
videos get thousands of views. **The median video in the modeling subset has about 14.7 million
views.**

Reproduce with `--eb-diagnostic` (output in `docs/ms2/scorer/eb_diagnostic.txt`):

```
prior weight on a row = beta / (views + beta)

  weight q0.01  1.041e-05  (0.0010%)
  weight q0.5   6.811e-05  (0.0068%)     <- median row: prior weight 0.0068%
  weight q0.99  1.094e-01  (10.9416%)
  rows with weight > 1%   : 259 / 8,919 (2.904%)

  per metric, eb vs raw:
    likes     |eb-raw| median=0.00001  sd(raw)=0.2115  Spearman(raw, eb)=0.999838
    comments  |eb-raw| median=0.00005  sd(raw)=0.4388  Spearman(raw, eb)=0.998922
    shares    |eb-raw| median=0.00003  sd(raw)=0.6267  Spearman(raw, eb)=0.998206
```

**The argument in three steps:**

1. **Mechanism:** the median prior weight is 0.0068%; only 2.9% of rows give the prior more
   than 1%. The prior barely enters the computation.
2. **Target:** the median `|eb − raw|` is 0.00001–0.00005, while the target's standard
   deviation is 0.21–0.63. **The difference is about four orders of magnitude smaller than the
   signal.**
3. **Ordering:** `Spearman(raw, eb) = 0.998–0.9998`. The two targets **induce the same
   ranking**. All our metrics are rank metrics, so **`eb` cannot change the result in
   principle.**

The held-out results agree: `eb` and `raw` differ only within the CIs (section 6). Where their
rows differ, it is because CV picked different alphas for them (0.3 vs 3), not because of the
smoothing.

**Conclusion:** the plan's EB smoothing is **inert** on this corpus — not "a small effect" but
without effect on a ranking. This also answers the question raised during preprocessing of
whether a minimum of 1,000 views is too low for comments (noisy rates): noise from small
denominators is not the bottleneck here, and **neither a higher threshold nor smoothing is worth
doing**. The `eb` variant stays in the code only as reproducible evidence for this argument; it
is not recommended.

---

## 6. Results

### 6.1 Test, `no_caption` text (the only deployable family), n = 839

ρ with bootstrap 95% CI; wc = within-creator (42 creators for ρ, 462 pairs for pairwise
accuracy); `ns` = 95% CI includes the null (0 for ρ, 0.5 for pairwise). ★ = deployed model.

| rung | target | α | outcome | ρ [95% CI] | wc ρ | wc pairwise acc. [95% CI] | pairwise acc. | AUC |
|---|---|---|---|---|---|---|---|---|
| 0 mean | — | — | all three | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 |
| 1 metadata | raw | 1 | likes | +0.164 [0.099, 0.227] | +0.028 | 0.521 [0.468, 0.582] ns | 0.555 | 0.621 |
| | | | comments | +0.037 [−0.035, 0.108] ns | −0.022 | 0.497 [0.454, 0.544] ns | 0.517 | 0.526 |
| | | | shares | +0.171 [0.102, 0.237] | +0.079 | 0.549 [0.475, 0.598] ns | 0.554 | 0.616 |
| 1 metadata | eb | 1 | likes | +0.160 [0.094, 0.223] | +0.018 | 0.516 [0.466, 0.577] ns | 0.553 | 0.618 |
| | | | comments | +0.037 [−0.035, 0.108] ns | −0.022 | 0.497 [0.454, 0.544] ns | 0.517 | 0.526 |
| | | | shares | +0.170 [0.101, 0.234] | +0.085 | 0.549 [0.478, 0.599] ns | 0.552 | 0.615 |
| 1 metadata | creator_resid | 1 | likes | +0.170 [0.105, 0.235] | −0.075 | 0.479 [0.404, 0.566] ns | 0.557 | 0.623 |
| | | | comments | +0.033 [−0.039, 0.106] ns | −0.020 | 0.503 [0.464, 0.551] ns | 0.515 | 0.523 |
| | | | shares | +0.166 [0.098, 0.231] | +0.050 | 0.551 [0.478, 0.609] ns | 0.551 | 0.612 |
| 2 TF-IDF | raw | 3 | likes | +0.372 [0.305, 0.432] | +0.225 | 0.554 [0.511, 0.621] | 0.624 | 0.754 |
| | | | comments | +0.274 [0.208, 0.335] | +0.185 | 0.550 [0.494, 0.599] ns | 0.594 | 0.669 |
| | | | shares | +0.402 [0.343, 0.460] | +0.199 | 0.591 [0.532, 0.659] | 0.638 | 0.764 |
| 2 TF-IDF | eb | 0.3 | likes | +0.312 [0.244, 0.373] | +0.171 | 0.563 [0.524, 0.613] | 0.608 | 0.710 |
| | | | comments | +0.254 [0.189, 0.317] | +0.298 | 0.595 [0.526, 0.644] | 0.586 | 0.659 |
| | | | shares | +0.358 [0.299, 0.415] | +0.223 | 0.619 [0.532, 0.675] | 0.623 | 0.738 |
| **2 TF-IDF** | **creator_resid ★** | **1** | likes | +0.324 [0.258, 0.388] | +0.121 | 0.535 [0.478, 0.615] ns | 0.608 | 0.724 |
| | | | comments | +0.225 [0.164, 0.288] | +0.305 | 0.593 [0.528, 0.635] | 0.582 | 0.634 |
| | | | shares | +0.373 [0.312, 0.436] | +0.196 | 0.600 [0.526, 0.649] | 0.627 | 0.750 |

The metadata rung uses `scorer.ridge_alpha = 1` (no CV); its features are duration, word count,
hashtag count and `is_marketing` (views are excluded: unknown at generation
time).

**What the ladder establishes:**

1. The constant predictor returns exactly 0.000 / 0.500. The evaluation code is not creating
   signal on its own.
2. **Metadata is not significant within creators for any target variant or outcome** (every
   within-creator pairwise CI contains 0.500). Its marginal ρ of ~0.16–0.17 for likes and
   shares is a **between-creator artefact**: it learns which creators post which length and
   format. So what TF-IDF achieves within creators **cannot be explained by length or format**.
3. TF-IDF beats both lower rungs on overall ρ, within-creator ρ, overall pairwise accuracy and
   AUC for every target variant and outcome. Its within-creator pairwise accuracy is higher than
   metadata's everywhere, but not significantly above chance in two cells: `raw` comments
   (0.550) and the deployed `creator_resid` likes (0.535).

**The deployed model.** All three overall ρ are significant (0.23–0.37); AUC is 0.63–0.75, which
meets the plan's criterion "test AUC clearly above 0.5". Within creators it orders comments and
shares better than chance (0.593, 0.600) but not likes (0.535). Among the three TF-IDF target
variants it is in the middle on test (section 4.6); `eb` is best on test within creators, but
all gaps are inside overlapping CIs and test does not choose the model.

**Caption ceiling.** With the caption (`full`, not servable) overall test ρ rises to
0.468 / 0.304 / 0.451 (raw), but within-creator pairwise accuracy is about the same as
`no_caption` (raw: 0.561 / 0.574 / 0.602 vs 0.554 / 0.550 / 0.591). The caption mostly adds
between-creator signal, so restricting deployment to `no_caption` costs little on the primary
estimand.

**Versus the ≥ 1-word run** (10,337 rows, test n = 974, 48 creators / 548 pairs): the deployed
model's test within-creator pairwise went from 0.520 / 0.566 / 0.599 (alpha 10) to
0.535 / 0.593 / 0.600 (alpha 1), and its overall test ρ from 0.361 / 0.248 / 0.387 to
0.324 / 0.225 / 0.373. Both test sets are different (and small) samples, so these moves are
within the noise described in 4.5; neither subset is "better" on this evidence.

### 6.2 Validation, `no_caption` TF-IDF (n = 810, 31 creators, 320 within-creator pairs)

What the target variant would have been selected on.

| target | α | outcome | ρ | wc ρ | wc pairwise acc. [95% CI] |
|---|---|---|---|---|---|
| raw | 3 | likes | +0.389 | +0.009 | 0.505 [0.433, 0.605] ns |
| | | comments | +0.299 | +0.091 | 0.520 [0.474, 0.572] ns |
| | | shares | +0.369 | +0.074 | 0.495 [0.419, 0.576] ns |
| | | **mean wc pairwise** | | | **0.5068** |
| eb | 0.3 | likes | +0.360 | +0.003 | 0.495 [0.424, 0.582] ns |
| | | comments | +0.282 | +0.080 | 0.539 [0.487, 0.586] ns |
| | | shares | +0.354 | +0.143 | 0.511 [0.430, 0.589] ns |
| | | **mean wc pairwise** | | | **0.5151** |
| creator_resid ★ | 1 | likes | +0.361 | +0.110 | 0.530 [0.460, 0.615] ns |
| | | comments | +0.286 | +0.176 | 0.545 [0.493, 0.592] ns |
| | | shares | +0.379 | +0.161 | 0.548 [0.457, 0.633] ns |
| | | **mean wc pairwise** | | | **0.5411** (val argmax) |

Overall ρ differs by at most 0.03 between variants, and **no** within-creator pairwise cell on
val is significantly above chance. With 31 creators the val split cannot rank these variants,
which is why the deployed target is a recorded decision rather than an argmax — even though
this time the two agree.

### 6.3 Selection record (`metrics.json` → `selected`)

| field | value |
|---|---|
| `key` | `tfidf|no_caption|creator_resid` |
| `criterion` | pinned by config `deploy_target_variant` |
| `val_best` | `tfidf|no_caption|creator_resid` |
| `ceiling_if_caption_available` | `tfidf|full|creator_resid` |

### 6.4 Permutation test (deployed config: `no_caption`, `creator_resid`, α = 1)

`src/scorer/permutation_test.py` (`make scorer-permutation`), output
`docs/ms2/scorer/permutation.json`, run at `a652375`. Same model, training target and
evaluation as the deployed scorer: the ridge alpha is read from `metrics.json`; the training
label columns are shuffled **jointly across the three metrics** with text and creator fixed;
the `creator_resid` target is rebuilt from the shuffled labels by the same `fit_target` /
`apply_target` as in training; each refit is scored on the **unshuffled test set against the
raw log-rate**. 1,000 permutations (`scorer.permutation_n`), seed 42; the TF-IDF vocabulary
does not depend on the labels and is fitted once. p is one-sided, `(1 + #null ≥ observed) /
(n + 1)`, so its floor is 0.001.

The script writes `permutation.json` next to the model in `scorer/<version>/`, which is
DVC-tracked, so afterwards `dvc status` reports `scorer/v1` as modified. The committed evidence
copy is `docs/ms2/scorer/permutation.json`; restore the tracked directory with
`uv run dvc checkout --force data/scorer/v1.dvc` unless you mean to publish a new version.

| outcome | statistic | observed | null mean | null sd | z | p |
|---|---|---|---|---|---|---|
| likes | Spearman ρ | +0.324 | +0.000 | 0.038 | **8.6** | 0.001 |
| comments | Spearman ρ | +0.225 | +0.001 | 0.036 | **6.2** | 0.001 |
| shares | Spearman ρ | +0.373 | +0.001 | 0.039 | **9.6** | 0.001 |
| likes | wc pairwise acc. | 0.535 | 0.499 | 0.035 | 1.0 | 0.172 |
| comments | wc pairwise acc. | 0.593 | 0.500 | 0.034 | **2.7** | 0.008 |
| shares | wc pairwise acc. | 0.600 | 0.500 | 0.037 | **2.7** | 0.006 |

Both null distributions sit where chance is: ρ at 0.000–0.001 and within-creator pairwise
accuracy at 0.499–0.500. This is the strongest evidence that the design matrix, the
`creator_resid` target transform, the grouped split and the evaluation code **do not leak**.
The within-creator rows agree with the creator-bootstrap CIs of section 6.1: comments and
shares are above chance, likes is not.

The first version of this test (alpha = 1, ≥ 1-word subset, `raw` target, 100 permutations,
not reproducible from the repo) gave z = 10.4 / 7.9 / 10.9 for ρ. The lower z here are expected:
fewer rows, the `creator_resid` target and a different alpha give a smaller observed ρ; the null
is centred on zero in both.

### 6.5 Main conclusion

The text a generated script can provide (hashtags + on-screen text + spoken content, **no
caption**) carries extractable information about per-view engagement, and that information is
**not reducible** to duration, text length, hashtag count or creator identity. The effect is
modest: a within-creator pairwise accuracy of about 0.55–0.60 means **40–45% of comparisons
between two of a creator's own videos are ordered wrongly**, and the cross-validated within-creator ρ (~0.1)
suggests the true within-creator signal is weaker than the test numbers show.

---

## 7. Where we deviate from the plan

| # | Plan | What we do | Why |
|---|---|---|---|
| 1 | **M2.9**: three binary classifiers (high vs low), TF-IDF + LogisticRegression, judged by AUC | **One multi-output regression + percentile-weighted scalar**; headline metrics Spearman + pairwise accuracy | Preprocess produces continuous targets; the plan's high/low columns do not exist, so **the plan as written cannot run**. Downstream needs only an ordering. The TF asked for Spearman + pairwise accuracy on 2026-10-12 |
| 2 | **3.4 layer 1**: smoothed rate `(count + α)/(views + β)`, β = 1000 | Implemented as the `eb` variant and **shown to be inert**; not recommended | Median 14.7M views, prior weight 0.0068%, `Spearman(raw, eb) ≥ 0.998`. Section 5 |
| 3 | **3.4 layer 2**: log10(views) × duration-bucket percentiles | **Not done** (an earlier `vd_resid` variant was removed) | `config/pipeline.yaml` marks those parameters as for preference_builder (MS3), not preprocess; measured effect on the TF-IDF rung was negligible, so it only added complexity |
| 4 | **3.4 layer 3**: creator residual as mandatory preprocessing | A **training-target variant** `creator_resid`, compared with `raw` / `eb` and **pinned as the deployed target** by a recorded decision | It removes real confounding but can also remove real signal (a creator who consistently writes good hooks is what we want to learn). The data cannot separate the variants (section 6.2), so the choice is made on the confounding argument and recorded in decisions.md 2026-10-18 rather than imposed in preprocess |
| 5 | **3.4 layer 4**: high/low labels produced in preprocess | **Moved to M2.8 preference_builder**, thresholding the scorer's continuous score there | The only consumer of labels is pair construction. Labels in preprocess would freeze the threshold (any change reruns the whole pipeline) and force the scorer into classification, losing "how large is the gap" |
| 6 | **M2.8**: three separate preference sets for shares / comments / saves | **One preference set + a weight vector**; `optimize_for` sets the weights | Saves two thirds of the pair-building work. Plan **M3.2 point 3** already suggests "one adapter that distinguishes by optimize_for in the prompt, more resource-efficient, try first"; this makes it automatic |
| 7 | **M2.9 done criterion**: "test AUC clearly above 0.5" | **AUC kept** (deployed model 0.63–0.75, criterion met), but headline metrics are Spearman + pairwise accuracy | TF-specified evaluation; AUC discards the middle 40% of the data |
| 8 | Metric set shares / comments / **saves** | **likes / comments / shares** | TF 2026-10-12 (decisions.md 2026-10-13). `saves` (`collect_count`) is still computed but not a target |
| 9 | — (not in plan) | **Deployed model restricted to `no_caption`** | Training with captions and serving without them is train/serve skew. On the modeling subset this costs 0.03–0.10 of overall ρ but within-creator metrics are about the same (section 6.1) |
| 10 | 3.4: 15-word floor (per decisions.md 2026-10-18) | **Shared modeling subset, transcript ≥ 15 words**, applied by `shared/subset.py` in every modeling stage; preprocess keeps all rows | Section 4.2: the voiceover comes from the transcript, and without the caption the median row over the full dataset has 2 words. Keeping preprocess general preserves the split and the EDA (decisions.md 2026-10-18) |
| 11 | — (not in plan) | **Within-creator estimand, pairwise accuracy, permutation test, creator-level bootstrap for pairwise CIs** | Creator identity explains ~65% of variance; without within-creator evaluation we cannot tell whether the model learned anything from the text |
| 12 | — (not in plan) | **Ridge alpha by grouped CV on train creators, within-creator criterion** | p > n makes alpha matter in principle; section 4.5 (in practice the curve is flat) |

### Open conflict for the team

`src/shared/schemas.py` declares `Metric = Literal["shares", "comments", "saves"]`, while the
scorer's targets are `likes / comments / shares`. So **`Brief.optimize_for` can ask for `saves`,
which the scorer does not model, and cannot ask for `likes`, which it does.**
`score.weights_for_metric()` raises an explanatory error for `saves` rather than failing
silently. `schemas.py` has **not** been changed unilaterally, because that changes the frontend
contract (Nate's work); this needs a team decision.

---

## 8. Known defects and limits

Resolved since the first write-up:

- *Weak model selection on val* — resolved by decision: the target variant is pinned
  (section 4.6), val argmax is only reported, and test is never used to reselect.
- *No hyperparameter tuning* — alpha is now chosen by grouped CV (section 4.5); the TF-IDF
  settings (`min_df 5`, `max_df 0.5`, 1–2 grams) are still set by judgement.
- *Duplicate IO helpers (`io_local.py`) and a scorer-only row filter* — both gone; everything
  goes through `src/shared/` (`io_utils`, `subset`).

Still open:

1. **The Spearman bootstrap resamples rows, not creators.** The median test creator has one
   video, so the effect is small, but the intervals are **slightly too narrow**; a cluster
   bootstrap would be correct. The within-creator pairwise CI is already clustered by creator.
2. **The within-creator test estimand is thin:** 42 creators / 177 rows for ρ, 462 pairs for
   pairwise accuracy; CI half-widths of ±0.04–0.07 are the precision ceiling. It supports
   claims of **difference from chance**, not **differences between models**. CV within-creator
   ρ (~0.1 over 300 creators) is well below test (0.12–0.31), so test is likely optimistic.
3. **The deployed model is not better than chance within creators on likes**
   (0.535 [0.478, 0.615]). Accepted for now; revisit when v2 or a larger evaluation set can
   separate the variants.
4. **No temporal validation.** `date_posted` is available but unused; we cannot say anything
   about drift.
5. **TF-IDF settings are untuned** (see above).

Two **external-validity limits** that no model can fix:

- **Selection on the outcome:** median 14.7M views. The sample is the far right tail of the
  engagement distribution and the selection mechanism is undocumented. The model answers
  "among videos that already went viral, which did better", **not** "will this script succeed".
- **Endogenous denominator:** `views` is itself produced by the recommendation algorithm, so
  dividing by it conditions on a post-treatment variable.

---

## 9. Next steps

1. **v2: fine-tune DistilBERT / ModernBERT** (third rung of the TF's ladder) on the same subset,
   split and metrics. Two questions: does a contextual encoder beat TF-IDF by more than the CI
   width; and does a **shared encoder + three heads** beat three independent heads (the first
   place where the multi-task structure can matter, since v1 is three independent regressions).
   TF-IDF is a bag of words and cannot see order: *"this is not a scam"* and *"this is a scam"*
   look almost the same to it.
2. **A ranking loss.** v1 is pointwise MSE, while every metric is a ranking metric and DPO
   itself is pairwise. A RankNet-style loss on within-creator pairs is the natural next step.
3. **Statistics:** cluster bootstrap for Spearman, temporal hold-out, sensitivity analysis
   stratified by views.
4. **Two direct takeaways for M2.8:**
   - A within-creator pairwise accuracy of ~0.55–0.60 means **roughly two in five naively built
     preference pairs will be flipped.** Pairs must require a **sufficient score margin**,
     with the threshold read off the score distribution, not guessed.
   - **`comments` is the weakest outcome on overall ρ and AUC in every setting and should not
     drive pair construction on its own** (within creators it is not the weakest, which is
     another reason to read the within-creator numbers with care).
