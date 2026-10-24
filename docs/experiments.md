# Experiments log

One entry per run: date, owner, step id, data version (manifest), code commit, parameters, results, notes.
From MS3 on, the W&B run link replaces most of the detail here.

**Adding an entry:** add a row to the table, then a numbered section below it. Copy the skeleton at
the bottom of this file. Two rules: quote the metric the *deployment* depends on (not the most
flattering one), and state what the run does **not** establish.

| Date | Owner | Step | Data version | Commit | Params | Result (within-creator pairwise, test) | Notes |
|---|---|---|---|---|---|---|---|
| 2026-10-18 | Kaiyuan | M2.9 v1 | processed/v1 | `93e78d4` | TF-IDF 1–2gram, ridge α by GroupKFold | 0.535 / 0.593 / 0.600 | deployed; §1 |
| 2026-10-18 | Kaiyuan | M2.9 v2 | processed/v1 | `93e78d4` | DistilBERT, 3 ep, lr 2e-5, bs 16, len 384 | 0.478 / 0.569 / 0.526 | **vanilla, untuned, NOT deployable**; §2 |
| 2026-10-18 | Kaiyuan | M2.9 v1 permutation | processed/v1 | `a652375` | deployed config, 1,000 label shuffles, seed 42 | null 0.499 / 0.500 / 0.500 | leakage check of the deployed model; §3 |
| 2026-10-18 | Kaiyuan | M2.10 | processed/v1 + scorer/v1 (train, top-5 by scorer, 1 per creator) | `074e62c` | Qwen/Qwen3.5-2B @15852e8c, zero-shot, CPU fp32, T=0.7 top_p=0.8 top_k=20, seed 42 | JSON valid 5/5, schema pass 4/5, duration error 0 s, latency 186 s/script; scorer real 0.991 vs zero-shot 0.807 (0/5 zero-shot > real) | Real side is in-sample and selected on score, so the gap is expected. Zero-shot scripts still rank at the 78–98th pct of real test videos: scorer rewards share/tag CTAs. Superseded by the 0.8B run; §4 |
| 2026-10-24 | Kaiyuan | M2.10 (M3.0) | processed/v1 (modeling.parquet) + scorer/v1 (train, top-5 by scorer, 1 per creator) | `2dec756` | Qwen/Qwen3.5-0.8B @2fc06364, zero-shot, CPU fp32, T=0.7 top_p=0.8 top_k=20, seed 42 | JSON valid 5/5, **schema pass 2/5**, duration error 0 s, latency 108 s/script; scorer real 0.991 vs zero-shot 0.772 (0/5 zero-shot > real) | Current base model. Not a within-creator metric: no scorer is trained here. Same 5 videos as the 2B row; §4 |

Shared by both runs: modeling subset `require_transcript` + `min_transcript_words: 15`
(34,525 → 8,919 rows), splits 7,270 / 810 / 839 train / val / test
(creator-disjoint, seed 42), text variant `no_caption`, scored against the raw `*_log_rate`.
`~` marks an interval covering the null (0 for ρ, 0.500 for pairwise accuracy).

**Why within-creator is the primary estimand.** Creator identity alone explains ~65% of the
variance of each log-rate, and splits are creator-disjoint, so a marginal metric still rewards a
model that has merely learned which topics large accounts post. At generation time there is no
creator — candidate scripts are compared under one fixed brief. Ranking a creator's own videos
against each other is the only version of the task that matches deployment.

---

## 1. v1 — TF-IDF + multi-output ridge (deployed)

TF-IDF (1–2 gram, min_df 5, max_df 0.5) into a multi-output ridge over the three engagement
log-rates; each prediction is mapped to its training percentile and combined with a weight vector
into one scalar. Ridge α chosen per variant by 5-fold GroupKFold over train creators, scored by
within-creator Spearman of out-of-fold predictions. Target variant pinned to `creator_resid`
(docs/decisions.md 2026-10-18). Full description: `src/scorer/README.md`.

Test, n = 839; within-creator ρ over 42 creators; within-creator pairwise over 462 enumerated pairs.

| configuration | metric | likes | comments | shares |
|---|---|---|---|---|
| `tfidf|no_caption|creator_resid` | Spearman ρ | +0.324 [+0.26, +0.39] | +0.225 [+0.16, +0.29] | +0.373 [+0.31, +0.44] |
| `tfidf|no_caption|creator_resid` | pairwise acc. | 0.608 | 0.582 | 0.627 |
| `tfidf|no_caption|creator_resid` | AUC (top/bottom 30%) | 0.724 | 0.634 | 0.750 |
| `tfidf|no_caption|creator_resid` | **within-creator ρ** | +0.121 | +0.305 | +0.196 |
| `tfidf|no_caption|creator_resid` | **within-creator pairwise** | 0.535 ~ [0.48, 0.61] | 0.593 [0.53, 0.64] | 0.600 [0.53, 0.65] |
| `tfidf|no_caption|raw` | Spearman ρ | +0.372 [+0.31, +0.43] | +0.274 [+0.21, +0.34] | +0.402 [+0.34, +0.46] |
| `tfidf|no_caption|raw` | pairwise acc. | 0.624 | 0.594 | 0.638 |
| `tfidf|no_caption|raw` | AUC (top/bottom 30%) | 0.754 | 0.669 | 0.764 |
| `tfidf|no_caption|raw` | **within-creator ρ** | +0.225 | +0.185 | +0.199 |
| `tfidf|no_caption|raw` | **within-creator pairwise** | 0.554 [0.51, 0.62] | 0.550 ~ [0.49, 0.60] | 0.591 [0.53, 0.66] |

Below it on the ladder: the mean predictor returns exactly 0.000 / 0.500, and the metadata-only
rung (duration, word count, hashtag count, flags) is **not significant within creator on any
metric** — so whatever TF-IDF achieves within creator is not explicable by length or format.

---

## 2. v2 — fine-tuned DistilBERT (vanilla; **research, not deployable**)

The third rung of the ladder the TF specified. One shared DistilBERT encoder, mean-pooled, with
three linear regression heads; targets standardised with train statistics so the MSE weights the
three metrics equally. Selected on validation by mean within-creator pairwise accuracy — the same
criterion v1 uses for α. Evaluation functions are **imported from `train_scorer.py` unchanged**, so
the two rungs are measured identically.

Hyperparameters (**defaults, not searched**): distilbert-base-uncased, 3 epochs, lr 2e-05, batch 16,
max_len 384, seed 42, device mps (Apple M1 Pro, ~6.6 min/epoch, ~40 min total).

| configuration | metric | likes | comments | shares |
|---|---|---|---|---|
| `bert|no_caption|creator_resid` | Spearman ρ | +0.382 [+0.32, +0.44] | +0.320 [+0.25, +0.38] | +0.419 [+0.36, +0.48] |
| `bert|no_caption|creator_resid` | pairwise acc. | 0.626 | 0.609 | 0.648 |
| `bert|no_caption|creator_resid` | AUC (top/bottom 30%) | 0.756 | 0.693 | 0.772 |
| `bert|no_caption|creator_resid` | **within-creator ρ** | -0.018 | +0.084 | +0.076 |
| `bert|no_caption|creator_resid` | **within-creator pairwise** | 0.478 ~ [0.43, 0.54] | 0.569 ~ [0.48, 0.65] | 0.526 ~ [0.47, 0.60] |
| `bert|no_caption|raw` | Spearman ρ | +0.394 [+0.33, +0.45] | +0.361 [+0.29, +0.42] | +0.438 [+0.38, +0.50] |
| `bert|no_caption|raw` | pairwise acc. | 0.628 | 0.626 | 0.650 |
| `bert|no_caption|raw` | AUC (top/bottom 30%) | 0.765 | 0.717 | 0.791 |
| `bert|no_caption|raw` | **within-creator ρ** | -0.013 | +0.072 | +0.064 |
| `bert|no_caption|raw` | **within-creator pairwise** | 0.483 ~ [0.44, 0.55] | 0.556 ~ [0.45, 0.62] | 0.526 ~ [0.45, 0.62] |

### The result: the two estimands move in opposite directions

Holding the target variant fixed at `creator_resid`, so the encoder is the only difference:

| metric family | metric | likes | comments | shares |
|---|---|---|---|---|
| between-creator | Spearman ρ | +0.058 | +0.095 | +0.046 |
| between-creator | pairwise acc. | +0.019 | +0.027 | +0.021 |
| between-creator | AUC | +0.033 | +0.059 | +0.021 |
| **within-creator** | Spearman ρ | -0.139 | -0.221 | -0.120 |
| **within-creator** | pairwise acc. | -0.056 | -0.024 | -0.074 |

In this run all nine between-creator cells favour BERT and all six within-creator cells favour
TF-IDF, on validation as well as on test.

**The two halves of that are not equally well supported, and only one of them is the result.**

- **The within-creator half is the finding.** Every BERT within-creator pairwise cell has an
  interval covering 0.500, on both held-out sets: on the primary estimand this model is **not
  distinguishable from a coin flip**. That is what "v2 did not work" means here.
- **The between-creator half is a single run and is not claimed.** These are point estimates from
  one seed with no repetition, and the magnitudes already move a lot between the two held-out sets
  (within-creator ρ on comments: −0.045 on val, −0.221 on test). Repeat runs are under way on
  `research/M2.9-v2-encoder` and the comparison is **deferred to MS3**; nothing in this entry
  should be quoted as "the encoder beats v1 on the marginal metrics".

### Reading

Creator identity explains ~65% of outcome variance. Under a pooled squared-error loss, predicting
*which kind of account posted this* buys far more than ordering two videos by the same account.
DistilBERT has the capacity to learn that and does; TF-IDF, a linear bag of words, cannot, and the
lexical features it settles for happen to be the ones that still work inside a fixed context.

The encoder is not worse at reading text — it is spending its capacity on the axis we do not need.
Had only marginal metrics been reported, the conclusion would have been "BERT wins, ship it",
while the behaviour the product depends on got worse. This is the clearest justification so far
for the within-creator estimand.

### Why this is vanilla, and what it does not show

Training loss falls steadily (0.899 → 0.734 → 0.618 for `raw`) while validation within-creator
pairwise stays flat (0.508 → 0.519 → 0.508). The model is fitting the training set and not
generalising: 7,270 rows against 66M parameters, with no hyperparameter search at all.

**This run does not show that an encoder cannot work.** It shows that DistilBERT with default
hyperparameters, a pointwise MSE objective and three epochs does not beat the bag-of-words rung on
the metric that matters. Nothing here is tuned.

### Why it failed — open

The run has an overfitting signature (training loss falls steadily while validation is flat:
0.899 → 0.734 → 0.618 against 0.508 → 0.519 → 0.508), and 7,270 rows against 66M parameters is
thin. Several explanations are consistent with that and this run does not separate them:

1. **The objective.** Under a pooled MSE, predicting which kind of account posted a video buys
   most of the available squared error; ordering two videos by the same account buys almost none.
2. **Capacity against signal.** Within creator the remaining signal is weak, and a high-capacity
   model fits noise where a strongly regularised linear one cannot.
3. **Domain mismatch.** DistilBERT is pretrained on well-formed English; the input here is ASR
   transcript without punctuation, hashtag strings, emoji and on-screen text fragments.
4. **Representation.** Mean-pooling 384 tokens into 768 dimensions discards the lexical
   specificity that TF-IDF keeps across 25,215 features — plausibly where the signal lives.
5. **Measurement.** 42 test creators and 462 within-creator pairs may simply be too few to resolve
   the differences being asked about.

**Which of these binds is an open question, and the work is continuing on
`research/M2.9-v2-encoder`. Those results are reserved for the MS3 report.**

### Status

**The first version of v2 failed on the primary estimand, and the reason is still open.**
v1 (TF-IDF + ridge) remains the scorer. The encoder work stays on `research/M2.9-v2-encoder`, is
not merged, and its later results are reserved for MS3. `torch` / `transformers` sit in an opt-in
`bert` dependency group in `src/scorer/pyproject.toml`, so the container image is unaffected.

For MS2 the conclusion is the ladder itself: mean → TF-IDF + ridge → fine-tuned encoder was built
and measured end to end, the third rung did not beat the second on the metric the product depends
on, and the deployed component is unchanged for a stated reason.

Artefacts: `docs/ms2/scorer/bert/` (metrics, manifest, training log). Weights go to
`data/scorer_v2/v1/model/` and are not committed.

Reproduce:
```
uv run --project src/scorer --group bert python src/scorer/train_scorer_bert.py
```

---

## 3. M2.9 v1 permutation test — deployed config (leakage check)

`src/scorer/permutation_test.py` refits the **deployed** configuration
(`tfidf|no_caption|creator_resid`, α = 1 read from `metrics.json`) on shuffled training labels,
1,000 times, and scores every refit on the unshuffled test set against the raw log-rate. The label
columns are shuffled jointly across the three metrics with text and creator fixed, and the
`creator_resid` target is rebuilt from them by the same functions as in training, so the null
model differs from the deployed one only in the labels. Output: `docs/ms2/scorer/permutation.json`.

| statistic | | likes | comments | shares |
|---|---|---|---|---|
| Spearman ρ | observed | +0.324 | +0.225 | +0.373 |
| | null mean (sd) | +0.000 (0.038) | +0.001 (0.036) | +0.001 (0.039) |
| | z / p | 8.6 / 0.001 | 6.2 / 0.001 | 9.6 / 0.001 |
| **within-creator pairwise** | observed | 0.535 | 0.593 | 0.600 |
| | null mean (sd) | 0.499 (0.035) | 0.500 (0.034) | 0.500 (0.037) |
| | z / p | 1.0 / 0.172 ~ | 2.7 / 0.008 | 2.7 / 0.006 |

**Reading.** Both nulls sit exactly at chance, so nothing in the pipeline manufactures signal;
the observed overall ρ is far outside the null on every metric. On the primary estimand the
permutation test and the creator-bootstrap CIs of §1 agree: comments and shares are above chance
within creator, likes is not.

**What this does not show.** It tests leakage in the code path and the size of the effect against
a no-signal null; it says nothing about out-of-time or out-of-sample-creator generalisation beyond
this test split, and the within-creator rows still rest on 42 creators / 462 pairs.

**Status.** Replaces the one-off 100-shuffle run on the ≥ 1-word subset with the `raw` target
(z = 10.4 / 7.9 / 10.9), which no script in the repo regenerated. Re-run after any scorer change:
`make scorer-permutation`.

---

## 4. M2.10 (M3.0) — zero-shot Qwen3.5-0.8B baseline (research, not deployable)

The zero-shot baseline for the generator, which MS3 has to beat. It turns the 5 train videos the
deployed v1 scorer rates highest (one per creator) into Briefs with the same model, generates one
Script per Brief with `shared/prompt_template.py`, and scores the real video and the script with
the v1 scorer. Scoring and the modeling subset are **reused unchanged** from §1. Same setup and the
same 5 videos as the earlier 2B run (row 2026-10-18), so the two rows compare only the model.
Full write-up and per-video tables: `docs/ms2/baseline/README.md`.

Data: `processed/v1/modeling.parquet`, train split (7,270 rows), top 5 by scorer score, one per
creator. Scored with the deployed config (`no_caption`, `creator_resid`, default weights).
Hyperparameters (defaults, not searched): T 0.7, top_p 0.8, top_k 20, seed 42, 1,024 new tokens,
one attempt per brief, non-thinking mode.
Hardware / cost: e2-standard-4 CPU, float32, Docker; ~12 min in total, ~108 s per script, ~5.5 GB peak RAM.

### Results

| model | JSON valid | schema pass | latency / script | zero-shot score (real 0.991) | zero-shot pct. among test videos |
|---|---|---|---|---|---|
| Qwen3.5-0.8B @ `2fc06364` | 5 / 5 | 2 / 5 | 108 s (~4.6 tok/s) | 0.772 | 82–95% |
| Qwen3.5-2B @ `15852e8c` | 5 / 5 | 4 / 5 | 186 s (~2 tok/s) | 0.807 | 78–98% |

### Reading

The 0.8B model is ~1.7x faster per script and loads in the same time, but breaks the Script
schema more often. Every failure, for both models, is the same: the object closes after `scenes`.
At 0.8B the long failures also pack several scenes into one object with repeated keys. The scorer
still puts generic zero-shot scripts at the 82–95th percentile of real test videos, as it did for 2B.

### What this does not show

n = 5 and one seed, so 2 / 5 vs 4 / 5 is not a significant difference. The real side is in-sample
and selected on the score, so "real > zero-shot" is expected. The briefs come from the model
itself, not from M2.7. The score is not a measure of script quality (see the CTA caveat in
the baseline README).

### Follow-up work (not done)

1. Evaluator (M3.4): check that the last timestamp matches `length_s`, not just
   `estimated_duration_s`. Both valid 0.8B scripts copy 60 but end at 53 s and 38 s.
2. Repeat on held-out (test) briefs with several seeds once M2.7 briefs exist.
3. Score with vs without CTA / "share" wording before using the scorer as a reward.

### Status

Research baseline on the M3.0 branch. Not used for generation in the app; `api_service`
`MODEL_MODE=local` still uses Ollama's `qwen2.5:1.5b` (decisions.md 2026-10-24).

---

## Template for a new entry

Copy the row and the section, replace everything in `<>`, delete the guidance in parentheses.

Table row:

```
| <YYYY-MM-DD> | <owner> | <step id, e.g. M2.9 v3> | <data version> | `<commit>` | <the 4-5 params that matter> | <primary metric, test> | <one clause: deployed / research / superseded> |
```

Section:

```markdown
## <n>. <step id> — <one-line description> (<deployed | research, not deployable>)

<What was built, in two or three sentences. Name anything reused from an earlier rung --
reusing the evaluation code unchanged is what makes runs comparable, and it should be stated.>

Data: <subset rule, row counts, split sizes, creator-disjoint?>, scored against <the target>.
Hyperparameters (<searched | defaults, not searched>): <list>.
Hardware / cost: <device, time per epoch, total>.

### Results

<Table: configuration x metric x the three outcomes. Include intervals. Mark with ~ anything
whose interval covers the null -- 0 for rho, 0.500 for pairwise accuracy.>

### Reading

<What the numbers mean. If two metric families disagree, say so explicitly and say which one
matches deployment -- within-creator is primary here, because creator identity explains ~65% of
outcome variance and a generated script has no creator.>

### What this does not show

<The honest boundary. Untuned? Thin sample? One seed? Selection on a small val split?
A run that bounds one configuration does not bound a model class.>

### Follow-up work (not done)

1. <...>

### Status

<Deployed, or: research on branch `<name>`, must not be merged as the production component
until <the concrete bar it has to clear>.>
```

### Conventions used above

- **Primary metric is within-creator**, not marginal. Creator identity explains ~65% of the
  variance of each log-rate and the splits are creator-disjoint, so a marginal number still
  rewards a model that only learned which topics large accounts post.
- **`~` means the interval covers the null.** Report it rather than quoting the point estimate.
- **Selection happens on validation**, never on test. If test informed a choice, say so — it stops
  being a held-out number.
- **Record the negative results.** A rung that does not beat the one below it is a result; MS2 is
  graded on "early experiments and the reasoning for next-step decisions", not on wins.
