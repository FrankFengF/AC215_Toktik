# Experiments log

One entry per run: date, owner, step id, data version (manifest), code commit, parameters, results, notes.
From MS3 on, the W&B run link replaces most of the detail here.

**Adding an entry:** add a row to the table, then a numbered section below it. Copy the skeleton at
the bottom of this file. Two rules: quote the metric the *deployment* depends on (not the most
flattering one), and state what the run does **not** establish.

| Date | Owner | Step | Data version | Commit | Params | Result (within-creator pairwise, test) | Notes |
|---|---|---|---|---|---|---|---|
| 2026-10-18 | Kaiyuan | M2.9 v1 | processed/v1 | `93e78d4` | TF-IDF 1–2gram, ridge α by GroupKFold | 0.535 / 0.593 / 0.600 | deployed; §1 |
| 2026-10-18 | Kaiyuan | M2.9 v2 | processed/v1 | `93e78d4` | DistilBERT, 3 ep, lr 2e-5, bs 16, len 384 | 0.478 / 0.569 / 0.526 | vanilla; superseded by the sweep, §2 |
| 2026-10-18 | Kaiyuan | M2.9 v2 sweep | processed/v1 | `e0f5f3a` | 7 configs × 2 target variants, 4 ep, A100: loss ∈ {mse, pairwise, both}, lr ∈ {5e-6, 2e-5, 5e-5}, ±freeze | best mean 0.516 vs v1 0.576 | **negative result; line concluded**; §3 |
| 2026-10-31 | Kaiyuan | M2.9 v3 frozen | processed/v1 | `b3585d3` + notebook 03 | frozen DistilBERT / MiniLM / TF-IDF-SVD384 → ridge (v1 protocol) and 2-layer MLP × 6 losses × 5 seeds, T4 | best encoder 0.534 (ridge), 0.543 ± 0.014 (MLP) vs v1 0.576; null band ≤ 0.543 | **negative result at the representation level**; §7 |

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

> **Replication caveat, added after the sweep (§3).** The between-creator half of this did **not**
> replicate. Four MSE runs on A100 average a marginal rho of 0.336 against v1's 0.328 — a tie — so
> "the encoder beats v1 on the marginal metrics" was one run's noise and must not be quoted. The
> within-creator half replicated in all 14 sweep runs without exception.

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

### Follow-up work

Items 1-3 were carried out; see section 3. Items 4-5 were not.

1. ~~Pairwise ranking objective~~ - done. It made things worse, not better.
2. ~~Hyperparameter search~~ - done. No configuration separated from any other.
3. ~~Layer freezing~~ - done. No effect beyond noise.
4. **ModernBERT-base** as an alternative encoder - not run.
5. **Cluster bootstrap for within-creator Spearman** - still missing; `evaluate()` gives intervals
   for Spearman and for within-creator pairwise accuracy, but not for within-creator Spearman.

### Status

Superseded by section 3.

---

## 3. v2 sweep - loss and learning rate (**negative result; line concluded**)

Seven configurations x two target variants, 4 epochs each, on an A100
(`notebooks/02_scorer_v2_sweep.ipynb`). Grid: loss in {mse, pairwise, both}, lr in
{5e-6, 2e-5, 5e-5}, with and without freezing the lower four layers. Raw numbers:
`docs/ms2/scorer/bert/sweep_results.csv`. Full analysis:
`docs/ms2/scorer/bert/sweep_noise_analysis.md`.

### A noise floor, for free

Under `--loss pairwise` the two target variants are **the same training run**. RankNet uses only
`sign(y_i - y_j)`; both members of a pair share a creator; so the creator mean that
`creator_resid` subtracts cancels in the difference, and the target standardisation is a positive
affine map that does not change a sign either. Identical loss, identical gradients, identical
seed - any difference is CUDA non-determinism. That makes the four pairwise configurations four
free replicates:

| configuration | raw | creator_resid | abs diff |
|---|---|---|---|
| `pair_lr2e5` | 0.482 | 0.498 | 0.016 |
| `pair_lr5e5` | 0.491 | 0.504 | 0.013 |
| `pair_lr5e6` | 0.484 | 0.501 | 0.017 |
| `pair_frz4_lr5e5` | 0.499 | 0.495 | 0.004 |

**Noise floor ~0.013** on the three-metric mean of within-creator pairwise accuracy (~0.019 on a
single metric, 0.052 at worst). Every claim below is measured against it.

### Results

| | within-creator pairwise (mean of 3) | marginal rho (mean of 3) |
|---|---|---|
| **v1, TF-IDF + ridge** | **0.571** | 0.328 |
| encoder, mse (4 runs) | 0.510 | **0.336** |
| encoder, both (2 runs) | 0.505 | 0.224 |
| encoder, pairwise (8 runs) | **0.494** | **0.172** |

| | value | noise units |
|---|---|---|
| spread across all 14 encoder runs | 0.482-0.516 = 0.034 | 2.7 |
| best v1 - best encoder | 0.576 - 0.516 = 0.060 | **4.8** |

### Reading

1. **No configuration separated from any other.** The entire grid spans 2.7 noise units. Reading a
   winner out of the ordering would be reading noise.
2. **The gap to v1 is real** - 4.8 noise units, same direction in all 14 runs.
3. **The ranking objective, introduced precisely to remove the creator shortcut, came out worst on
   both axes.** It did not merely fail to improve within-creator accuracy; it halved marginal rho,
   so the model learned less overall. The hypothesis stated in section 2 - that the objective was
   to blame rather than the architecture - is **falsified**.

   The likely cause is signal starvation rather than a flawed objective: only 37.8% of training
   rows belong to a creator with at least two videos, and `--pair-cap 50` trims further, so the
   pairwise objective sees far less evidence per epoch than 7,270 pointwise rows. The cap exists
   because the largest creator alone owns 41% of the available pairs; relaxing it trades one bias
   for another.

### What bounds this now

The binding constraint has stopped being the model and become the **measurement**. 42 test
creators and 462 within-creator pairs give a noise floor of +/-0.013 on the mean; a configuration
that were genuinely 0.02 better could not be shown to be. Above that sit three properties of the
corpus that no architecture changes: creator identity explains ~65% of outcome variance, the
sample is viral-only (median 15.1M views), and the held-out creator base is small.

### Status: concluded

**The fine-tuned-encoder line is closed as a negative result.** v1 (TF-IDF + ridge) remains the
scorer. Everything here lives on `research/M2.9-v2-encoder` and is **not merged into main** - the
branch is a record of what was tried, kept for the MS3 report, not a candidate for deployment.

This is a reportable outcome rather than a gap. The ladder the TF asked for
(mean -> TF-IDF + linear -> fine-tuned encoder) was built; the third rung was tested across 14
configurations against a quantified noise floor; a hypothesis was stated and falsified; and the
deployed component is unchanged for a stated reason.

---

## 7. M2.9 v3 — frozen encoders, four objectives, five seeds (**negative result; research, not deployable**)

§3 closed the fine-tuned encoder but left open *where* the loss happens: the representation, the
fine-tuning, or the objective. v3 freezes the encoder so the three can be separated, and because a
frozen run takes seconds it uses **five seeds per configuration** instead of §3's single runs.
Notebook: `notebooks/03_scorer_v3_frozen.ipynb`. Raw output: `docs/ms2/scorer/bert/v3_results.json`.
Evaluation is `train_scorer.evaluate()` **imported unchanged**, as in §2–§3.

Data: the shared modeling subset (8,919 rows; 7,270 / 810 / 839, creator-disjoint), text variant
`no_caption`, scored against the raw `*_log_rate`. Hardware: Colab T4, ~15 min end to end.
Hyperparameters: **defaults, not searched** (the brief was to compare ideas, not tune them).

### The bar, measured: a permutation null

Predictions shuffled **within each creator** (500 draws) give the null distribution of mean
within-creator pairwise accuracy on this exact test set: mean 0.499, sd 0.023,
**95% in [0.453, 0.543]**. v1 (0.576) clears it. **Every one of §3's 14 fine-tuned runs
(0.482–0.516) is inside it.**

### A. Frozen features → ridge (no training; alpha by v1's GroupKFold protocol)

| features | raw | creator_resid | marginal ρ |
|---|---|---|---|
| TF-IDF (v1's own features) | **0.592** | **0.579** | 0.27–0.30 |
| TF-IDF + MiniLM (concatenated) | 0.553 | 0.554 | 0.33–0.36 |
| TF-IDF → SVD, 384 dense dims | 0.522 ~ | 0.518 ~ | 0.27–0.29 |
| MiniLM (all-MiniLM-L6-v2, mean-pooled) | 0.528 ~ | 0.534 ~ | 0.33–0.35 |
| DistilBERT (mean-pooled, untrained head) | 0.507 ~ | 0.514 ~ | 0.33 |

`~` = inside the null band. TF-IDF's alpha landed at 0.3, the low edge of v1's grid. v1's CV curve
is flat over 0.3–10 (raw: within-creator Spearman 0.106 / 0.107 / 0.108 / 0.105 at α 0.3 / 1 / 3 / 10),
so the choice is a near-tie. Test accuracy as a function of α — a sensitivity read only, test chose
nothing (v1 protocol, vectoriser fit on train):

| α | 0.1 | 0.3 | 1 | 3 | 10 | 30 |
|---|---|---|---|---|---|---|
| raw | 0.574 | 0.586 | 0.582 | 0.565 | 0.549 | 0.538 ~ |
| creator_resid | 0.566 | 0.572 | 0.576 | 0.571 | 0.551 | 0.538 ~ |

Over the near-tied range (0.1–3) TF-IDF stays at 0.565–0.586, outside the band; past α 10 it falls into
it. So the 0.576 bar carries about ±0.015 of selection noise, and v1's within-creator signal lives in
weights that heavy shrinkage removes.

### B–D. Frozen MiniLM → head, 5 seeds (early-stopped on validation loss)

| head / loss | wc-pair, mean ± sd | marginal ρ |
|---|---|---|
| MLP / MSE, `creator_resid` | 0.543 ± 0.014 | 0.347 |
| MLP / MSE | 0.542 ± 0.013 | 0.365 |
| MLP / soft Spearman over the batch (marginal estimand, control) | 0.535 ± 0.021 | 0.359 |
| linear / MSE | 0.530 ± 0.005 | 0.349 |
| MLP / RankNet (§3's loss, control) | 0.500 ± 0.009 | 0.116 |
| MLP / contrastive, ListNet (C) | 0.496 ± 0.013 | 0.145 |
| MLP / soft Spearman within creator (D) | 0.483 ± 0.015 | 0.094 |
| MLP / contrastive, InfoNCE top-1 (C) | 0.480 ± 0.012 | 0.122 |

The three model-selection rules (val wc-pair, val loss, last epoch) agree within 0.005 for every row
but InfoNCE (0.014), so selection is not what moves these numbers.

### Reading

1. **The loss happens in the representation.** With no fine-tuning and a linear head under v1's own
   protocol, both encoders are inside the null band. §3's negative result was never about fine-tuning
   or the objective.
2. **It is not specific to BERT.** TF-IDF compressed to 384 dense dimensions fails the same way.
   Dense features carry *more* between-creator signal than TF-IDF (marginal ρ 0.33–0.37 vs 0.27–0.30)
   and no within-creator signal. Attribution on the deployed model (§6 on
   `research/M3-cta-excluded-ranking`, `src/scorer/cta_ablation.py`) puts v1's within-creator decisions on common function and
   discourse words — register, not topic — which is the variation semantic encoders are trained to
   ignore. This is an explanation consistent with the numbers, not a tested one.
3. **The listwise and Spearman objectives did nothing.** All four ranking losses sit at chance and cut
   marginal ρ to ~0.1, reproducing §3 on frozen features. Grouping cut the largest creator's share of
   the objective from 40.9% (pairs) to 2.4% (groups) without effect, so §3's pair-weighting suspicion
   is ruled out too. 58% of training groups have exactly two videos, where these losses are pairwise.
4. **The MLP penalty worked and found nothing**: +0.012 over a linear head, inside seed noise, ending
   on the null band's edge.
5. **The concat row is confounded**: the standardised dense block shares one alpha with sparse TF-IDF
   and dominates it. It does not show that MiniLM *hurts* TF-IDF.

### What this does not show

- One frozen encoder family per test; no domain-adapted or style-aware encoder was tried.
- Defaults only. A tuned head or temperature could move a row by a seed sd, not by the 0.03 needed.
- The null band is for this test set (42 creators with ≥ 3 videos, 462 pairs); it is the reason a
  real 0.02 effect would still be invisible here.

### Status

**The encoder line is closed at the representation level.** v1 stays the scorer. Nothing here is
merged into main.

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
