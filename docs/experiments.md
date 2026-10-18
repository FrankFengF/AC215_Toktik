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

**All nine between-creator cells favour BERT; all six within-creator cells favour TF-IDF.** No
exceptions. The same sign pattern appears on validation (810 rows, 34 creators) as on test (839
rows, 42 creators) — two independent held-out sets — so the direction is not a single-split
accident. The magnitudes are not stable (within-creator ρ on comments: −0.045 on val, −0.221 on
test), which is what ~40 creators supports: trust the sign, not the size.

Every BERT within-creator pairwise cell has an interval covering 0.500, on both val and test. On
the primary estimand this model is **not distinguishable from a coin flip**.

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

### Follow-up work (not done)

1. **Pairwise ranking objective.** The reading above implicates the loss, not the architecture:
   MSE on a pooled target rewards getting the creator-level mean right. A RankNet-style objective
   over within-creator pairs removes that shortcut and matches both the evaluation and DPO
   downstream. Highest expected value; try before more tuning.
2. **Hyperparameter search**: lower lr, freeze lower layers, stronger regularisation, fewer epochs,
   early stopping on the within-creator criterion. The overfitting signature says a modest sweep
   is warranted.
3. **ModernBERT-base** as an alternative encoder (better tokeniser for hashtags and emoji).
4. **Cluster bootstrap for within-creator Spearman.** `evaluate()` gives intervals for Spearman and
   within-creator pairwise accuracy but not for within-creator Spearman, so the deltas in the table
   above carry no error bars.
5. **Single-head vs shared-encoder ablation.** v1's multi-output ridge shares nothing (three
   independent regressions on one design matrix); v2 is the first place multi-task structure can
   act, and it has not been isolated.

### Status

**v1 remains the scorer.** v2 is research in progress on `research/M2.9-v2-encoder` and must not be
merged as the production scorer. `torch` / `transformers` sit in an opt-in `bert` dependency group
in `src/scorer/pyproject.toml`, so the container image is unaffected.

Artefacts: `docs/ms2/scorer/bert/` (metrics, manifest, training log). Weights go to
`data/scorer_v2/v1/model/` and are not committed.

Reproduce:
```
uv run --project src/scorer --group bert python src/scorer/train_scorer_bert.py
```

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
