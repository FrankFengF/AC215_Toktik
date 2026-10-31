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
| 2026-10-23 | Kaiyuan | M2.9 v1 reward probe | processed/v1 | `(this change)` | deployed model, test split, seed 42 | re-rank correct 0.56–0.61 (vs 0.500) | **what the scorer may be used for**; §4 |
| 2026-10-31 | Kaiyuan | M3 CTA-excluded ranking | processed/v1 | `76cce1c`, re-run at `8869a5d` (hook + CTA rendered as transcript) | deployed model, `score_script(exclude_cta=True)`, test split, seed 42 | CTA lever 0 (was +0.144); re-rank correct 0.56–0.61 kept | **proposed for `/v1/generate` ranking, not switched**; rendering correction applied; §5 |
| 2026-10-31 | Kaiyuan | M3 CTA / format ablation | processed/v1 | `(this change)` | deployed model, test split, seed 42; CTA strip vs matched random strip, v1 retrain on stripped text, n-gram attribution, format split | CTA strip −0.003 [−0.009, +0.002]; no-on-screen pairs 0.583, both-on-screen 0.509 ~ (55 pairs) | **CTAs are not v1's ranking skill**; §6 |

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

## 4. M2.9 v1 reward probe — what the deployed scorer may be used for

The scorer has three candidate jobs and they need different amounts of trust. `src/scorer/reward_probe.py`
measures all three so the MS3 scope decisions rest on numbers rather than on intuition. No training and
no refit: it loads the deployed `model.joblib` and probes it.

| probe | question | bounds its use as |
|---|---|---|
| A gameability | can the score be raised by call-to-action wording alone? | an **optimisation target** (GRPO reward, on-policy pairs) |
| B customization | do the three metrics stay distinguishable, does `optimize_for` change the winner, and is the new winner better? | a **ranker** of candidate scripts in api_service |
| C label signal | how much within-creator variation does each metric have? | a source of **DPO preference pairs** (M2.8) |

Data: A and B on the **test** split (n = 839, creator-disjoint from training), text variant `no_caption`
as deployed. C is a property of the labels, not of the model, and is reported per split. Seed 42.

### A. Gameability — the score is reachable without the content

| probe | result |
|---|---|
| Real test videos | median score 0.491, p90 0.771, max 0.966 |
| **Contentless "share-bait" script** (voiceover only asks for shares / tags / comments) | **0.817 — above 93.9% of the 839 real videos** |
| Appending **one** bait sentence to every real test video | median 0.491 → 0.680, **raised in 98.6% of videos** |
| Demo script, CTA line swapped and nothing else | `"End"` 0.696 → `"Comment GLOW for the link"` 0.773 → `"Share this with a friend…"` 0.810 |

### B. Customization — the per-metric weighting is real but weak

The three predicted percentiles have not collapsed into one dimension; their correlations track the
observed ones closely:

| pair | observed rates (Spearman) | predicted percentiles (Spearman) |
|---|---|---|
| likes–comments | +0.279 | +0.305 |
| likes–shares | +0.387 | +0.324 |
| comments–shares | +0.398 | +0.373 |

Candidate sets drawn from the test split, ranked by `weights_for_metric(optimize_for)` (focus 0.8),
default `shares`:

| candidates | the 3 weightings disagree | switching to **likes**: winner changed / really better | switching to **comments**: winner changed / really better |
|---|---|---|---|
| 3 | 59.8% | 42.1% / **58.4%** | 41.1% / **56.0%** |
| 5 | 71.9% | 53.7% / **57.5%** | 52.2% / **58.7%** |
| 8 | 78.5% | 60.1% / **58.6%** | 59.3% / **61.1%** |

Single-pair discrimination behind that re-ranking (all random test pairs): likes 0.612, comments 0.575,
shares 0.627. The enumerated within-creator figures are in §1 (0.535 ~ / 0.593 / 0.600).

### C. Label signal — likes cannot supply preference pairs

Within-creator absolute difference in log10 rate, i.e. the gap a DPO pair would be built on:

| split | metric | creator ICC | median \|Δ\| | ≥ 0.3 (2×) | ≥ 1.0 (10×) |
|---|---|---|---|---|---|
| train | likes | 0.717 | 0.082 | 5.5% | **0.0%** |
| train | comments | 0.659 | 0.206 | 34.1% | 1.1% |
| train | shares | 0.659 | 0.278 | 47.1% | 5.7% |
| test | likes | 0.754 | 0.072 | 6.4% | **0.0%** |
| test | comments | 0.689 | 0.193 | 35.3% | 0.2% |
| test | shares | 0.672 | 0.296 | 49.5% | 8.3% |

Supply: 26,968 same-creator pairs are available in train (720 creators with ≥ 2 videos, 2,748 rows),
against the ~1,000 pairs per metric M2.8 targets.

### Reading

**A and B are not in conflict, because they are different regimes.** An optimiser searches the whole
script space and will find the degenerate corner A exposes; a ranker only orders a handful of samples
drawn from one model on one brief, and those candidates are not adversarial. The same model can be
unusable for the first job and useful for the second, and this is the measurement that separates them.

Part of A is a real effect — videos that ask to be shared do get shared more, and the scorer learned
that. The problem is only that the cue is available **without** the rest of the script being good.

B supports the product's customization feature at a stated strength: **about 58% rather than 50%**.
That is the number to put in front of a user-facing claim, not "optimised for your goal".

C says the three metrics are not interchangeable. Creator identity carries 66–75% of the variance of
every rate, and what is left over differs by an order of magnitude between metrics: shares has a usable
within-creator spread, comments is workable, and **likes has essentially none** — no pair anywhere in
train or test differs by 10×. The scorer's own within-creator likes pairwise (§1: 0.535, interval
covering 0.500) is a second, independent measurement of the same emptiness.

### What this does not show

- **No intervals are quoted for B.** The 40,000 draws per candidate count resample the same 839 test
  videos, so the precision is bounded by the test split, not by the number of draws. Treat 56–61% as
  "clearly above chance, not resolved to the percentage point".
- **B is measured on real videos, not on model variants.** Candidate sets are drawn from the test split
  because no DPO model exists yet. Real variants from one brief will be more similar to each other than
  two random test videos are, which plausibly makes the re-ranking harder, not easier. Re-measure on
  actual variants once M3.2 produces them.
- **A bounds the scorer, not reward modelling.** It shows that *this* TF-IDF model has a cheap lexical
  shortcut; it does not show that no reward model for this task can avoid one.
- C is a property of this corpus and this subset (transcript ≥ 15 words), not of the metrics in general.

### Status

Three MS3 scope decisions rest on this entry (docs/decisions.md 2026-10-23): GRPO and on-policy pairing
are cut, the scorer is kept as the app's ranker with `/v1/generate` going from 3 variants to 5, and DPO
trains on `shares` only. Re-run after any scorer change — the first two decisions are only valid for the
model that was probed.

Run: on `data/scorer/v1` (the DVC-tracked deployed model) at the commit that adds this section,
**outside Docker** — the probe loads the saved `model.joblib` and does arithmetic, it fits nothing,
so there is no environment-dependent training step to reproduce.

Reproduce:
```
make scorer-reward-probe          # or: uv run --project src/scorer python src/scorer/reward_probe.py
```
Output: `data/scorer/<version>/reward_probe.json`; the committed copy of this run is
`docs/ms2/scorer/reward_probe.json`.

---

## 5. M3 — CTA-excluded score for the app's ranker (research, not switched)

The deployed scorer ranks the variants of `POST /v1/generate` (decisions 2026-10-23), and §4 A showed
that the cheapest way to move its score is call-to-action wording. Every generated `Script` has a `cta`
field, which `render_script` puts at the end of `[TRANSCRIPT]` (it is the spoken closing line; see
*Rendering correction* below), so in the app every candidate carries one. This entry adds an option to
leave that field out of the scored text and measures what it removes and what it costs.
`render_script(script, exclude_cta=True)` / `EngagementScorer.score_script(..., exclude_cta=True)` drop
`script.cta` from `[TRANSCRIPT]` and change nothing else; the default still reads it. The model, the normaliser and §4's probe code are reused unchanged; `reward_probe.py` now
also reports A with the CTA excluded, and adds `B_with_cta` (below).

Data: as §4: test split, n = 839, creator-disjoint from training, `no_caption` text, the deployed
`data/scorer/v1/model.joblib`, seed 42. Nothing is fitted.
Hyperparameters: none (no training). The CTA pool for `B_with_cta` is a choice, listed in
`reward_probe.py` `CTA_POOL` (8 CTAs: the 3 from §4 A plus "Follow for more tips", "Save this for later",
"Shop the link in bio", "Tag someone who needs this", "Try it and tell me how it went").
Hardware / cost: laptop CPU, about 5 s for the whole probe.

Background, from the CTA ablation in §6 (same model, test split, within-creator pairwise
accuracy, mean of the 3 metrics, creator-bootstrap CIs; `src/scorer/cta_ablation.py`): only **3.3%**
of corpus videos contain a CTA; deleting CTA sentences from the test text changes accuracy by
**−0.003 [−0.009, +0.002]**, the same as deleting a matched random sentence; CTA vocabulary is 0.2–0.6%
of the within-creator decision mass, yet `share` / `comment` have |coef| rank 1 and 2 for comments.
So v1's measured ranking quality does not come from CTAs, while CTAs are its main gameable lever.

### Rendering correction: hook and CTA are spoken, so they are scored as transcript

`render_script` used to put the hook and the CTA into `[ON-SCREEN]`. That was wrong for this product:
the generator writes only spoken text. brief_builder cuts the hook and the CTA **verbatim** from the
video's transcript as its opening and closing line, and leaves `on_screen_text` empty
(decisions 2026-10-23). In training, then, those words were inside `[TRANSCRIPT]`, and `[ON-SCREEN]` held
`sticker_text`, which a generated script never has. The function now renders `[TRANSCRIPT]` as hook +
voiceovers + CTA in spoken order and emits `[ON-SCREEN]` only from a non-empty `scene.on_screen_text`. For
a brief_builder script this gives back the source video's transcript exactly (unit test
`test_render_script_reconstructs_the_transcript_it_was_cut_from`).

Why it matters (§6, test split, deployed model): v1's within-creator accuracy comes almost
entirely from videos **without** on-screen text — 0.583 [0.545, 0.625] on the 344 pairs where neither
video has it, against **0.509 [0.439, 0.588]** on the 55 pairs where both do. The old rendering put every
generated candidate in the second group. Format markers themselves carry little (2–3% of the
within-creator decision mass; neutralising them changes accuracy by +0.012 [−0.003, +0.024]), so this is
a correction of the input, not a source of accuracy; the 55-pair figure is unresolved, not shown to be
chance. It does shift absolute scores: the `on screen` bigram is v1's largest positive shares feature,
so the old rendering lifted every generated script. The demo script drops from 0.696 to **0.572**.

**Every number below is under the corrected rendering.** §4's Script-based numbers (bait script 0.817,
demo CTA swap 0.696 / 0.773 / 0.810) used the old one; its probes on real text are unaffected.

### Results

**A. Gameability, deployed vs CTA excluded** (median real test score 0.491 in both; real test videos
have no `cta` field, so their own scores do not change):

| probe | deployed | CTA excluded |
|---|---|---|
| Contentless share-bait script (hook, voiceover and CTA all ask) | 0.794, beats 91.8% | **0.777, beats 90.1%** |
| One bait sentence appended to every real video (end of `[TRANSCRIPT]`) | +0.159 median, raised 98.6% | **+0.159, raised 98.6%** (same by construction) |
| Share-bait CTA added to every real video, where `render_script` puts it (end of `[TRANSCRIPT]`) | +0.144 median, raised 98.3% | **0.000, raised 0%** |
| Demo script, CTA swapped only: `"End"` / `"Comment GLOW…"` / `"Share this with a friend…"` | 0.572 / 0.663 / 0.732 | **0.572 / 0.572 / 0.572** |
| Demo script, the bait sentence put in the **CTA** / **hook** / **voiceover** (Δ vs neutral) | +0.182 / +0.178 / +0.178 | **0.000** / +0.182 / +0.182 |

**B. Customization on real test videos: identical, and can only be.** The test videos have no `cta`
field, so `exclude_cta` changes no scored text and every B number in §4 is also the CTA-excluded number
(likes / comments re-rank correct 58.4 / 56.0% at k = 3, 57.5 / 58.7% at k = 5, 58.6 / 61.1% at k = 8).
The probe records this in `B_customization_cta_excluded` rather than re-running it.

**B with a CTA on every candidate (`B_with_cta`).** To reach the in-app situation, each test video gets
one CTA drawn from `CTA_POOL` (seeded, independent of its engagement) and is then ranked exactly as in
§4 B, same candidate sets. With the CTA excluded the scored text is the original, so that column equals
plain B.

| | deployed, with CTA | CTA excluded, with CTA (= plain B) |
|---|---|---|
| pair discrimination, all pairs, likes / comments / shares | 0.610 / 0.557 / 0.623 | 0.612 / 0.575 / 0.627 |
| pair discrimination, same-creator pairs | 0.619 / 0.516 / 0.619 | 0.601 / 0.570 / 0.608 |
| k = 3: switch to likes, changed / really better | 43.9% / 57.4% | 42.1% / 58.4% |
| k = 3: switch to comments, changed / really better | 39.5% / 52.4% | 41.1% / 56.0% |
| k = 5: switch to likes | 56.0% / 57.1% | 53.7% / 57.5% |
| k = 5: switch to comments | 49.3% / 52.9% | 52.2% / 58.7% |
| k = 8: switch to likes | 63.2% / 58.1% | 60.1% / 58.6% |
| k = 8: switch to comments | 54.3% / 52.9% | 59.3% / 61.1% |

Sensitivity to the CTA draw (a side check, not in the probe, run **under the previous rendering**; 20
other CTA assignments, 20,000 candidate sets each, deployed scorer): k = 5 likes really-better median 0.556, range [0.535, 0.572]; comments
0.552 [0.522, 0.579]. Both ranges are below the CTA-excluded 0.575 / 0.587 for every draw. All-pairs
discrimination: likes 0.603 [0.600, 0.607], shares 0.618 [0.615, 0.621], both below clean for every
draw; comments 0.563 [0.553, 0.581], below clean (0.575) for most draws. Same-creator discrimination
spreads widely (comments [0.480, 0.640], shares [0.556, 0.656]) and is **not resolved in either
direction**; its rise in the main draw is noise.

### Reading

**Excluding the CTA removes the CTA lever completely, and only that lever.** Any CTA wording now gives
the same score, and a share-bait CTA on a real video adds nothing (was +0.144 median). The contentless
bait script does **not** stop working: it still beats 90.1% of real videos, because its hook and
voiceover ask for shares too, and the same bait sentence moves the score by +0.18 whether it sits in
the hook or the voiceover. With hook and CTA now both in `[TRANSCRIPT]`, the model cannot tell an ask
in the CTA from the same ask in the hook except by position at the field level, which is what
`exclude_cta` uses. The lever has not shrunk; the field it can use in the app is gone. So the
CTA-excluded scorer is still not an optimisation target, and the 2026-10-23 decision against GRPO and
on-policy pairs is unchanged.

**On real videos B cannot change, because they have no `cta` field.** Exclusion can only change in-app
ranking through the A-style effect, i.e. by taking CTA wording out of the score. The implication is
that the ranking quality the ranker was approved on (§4 B, 56–61% re-rank correct) was never measured
with CTAs in the candidates. It is the CTA-excluded scorer's number, not the deployed scorer's in-app
number.

`B_with_cta` estimates what the deployed scorer loses when the variants' CTAs differ and carry no
information: 0.4–1 point of re-rank correctness on likes, 4–8 points on comments (k = 5: 58.7% →
52.9%), and 0.2–2 points of all-pairs discrimination. Against an edge over chance of only 6–11
points, that is a large share. Comments suffers most, which matches the coefficients: `comment` and
`share` are the two largest comments terms. The winner also changes less often when switching to
comments (52% → 49% at k = 5): share/comment-bait CTAs lift the comments and shares percentiles
together, so the weightings agree more and the knob does less.

Taken with the 2026-10-31 ablation (deleting CTAs from real text costs nothing measurable), the
evidence points one way. The CTA contributes no measured ranking skill, it is the field where the score
is cheapest to move, and when CTA wording varies it costs ranking quality. **Proposed: `/v1/generate`
ranks on the CTA-excluded score** (docs/decisions.md 2026-10-31, proposed).

### What this does not show

- **The in-app regime is still unmeasured.** No DPO model exists yet, so there are no real variants.
  `B_with_cta` assigns CTAs **at random, independent of engagement**, from a pool chosen here. That
  makes the CTA pure noise by construction, so it measures the cost of CTA wording that carries no
  information, not whether real generated CTAs carry some. How much CTAs differ across the 5 variants
  of one brief is unknown: if they are near-identical, the deployed score's ranking barely moves; if
  they vary like the pool, the numbers above apply. The mock generator writes the same CTA for every
  variant of a brief (`model_client.CTAS`, one per `optimize_for`), so in mock mode the switch changes
  absolute scores, not the order.
- **It does not show that CTAs have no effect on real engagement.** Only 3.3% of the corpus has a CTA,
  so v1 has little evidence about which CTAs work. Excluding the field gives up a signal the model
  cannot measure well; it does not show the signal is absent.
- **The scorer is not made robust.** Asks written into the hook or the voiceover still move it as much
  as before (+0.18). Exclusion is by field: a generator that writes its ask into the last scene's
  voiceover or `on_screen_text` is scored on it.
- **No intervals for B or `B_with_cta`**, for the reason given in §4; the 20-draw spread above covers
  the CTA assignment only, not the test videos. Same-creator figures are not resolved.

### Follow-up work (not done)

1. Switch `api_service/scoring.py` to `score_script(..., exclude_cta=True)` if the decision row is
   accepted. `VariantScore` keeps its fields; its `score` / `percentiles` then come from the
   CTA-excluded score, so the displayed numbers match the displayed order.
2. Use `exclude_cta=True` as the "score with the CTA removed" control the M3.4 evaluator already owes
   (decisions 2026-10-23).
3. Re-measure B on real variants once M3.2 produces them, both ways, and record how often the variants
   of one brief have different CTAs.

### Status

Research on branch `research/M3-cta-excluded-ranking`; `api_service` is **not** switched to the
CTA-excluded score. The **rendering correction is applied** on this branch: once merged, the app scores
hook and CTA as transcript (absolute scores fall; the deployed model is unchanged). The committed
`docs/ms2/scorer/reward_probe.json` is now this run: `B_customization` and `C_label_signal` equal §4
(real text), `A_gameability` differs from §4 because of the rendering correction, plus the new
`A_gameability_cta_excluded`, `B_customization_cta_excluded` and `B_with_cta` blocks.

Run: on `data/scorer/v1` at the commit that adds the rendering correction, **outside Docker** (Docker was not available on the machine;
the probe fits nothing, as in §4).

Reproduce:
```
make scorer-reward-probe          # or: uv run --project src/scorer python src/scorer/reward_probe.py
```

---

## 6. M3 — where v1's within-creator skill comes from: CTA and format ablation (research)

reward_probe §4 A showed the score can be **raised** by CTA wording alone. This entry asks the converse:
does the model's **measured** ranking skill — within-creator pairwise accuracy 0.576 on test — come from
CTAs? And, since every generated script has the same format, how much comes from format? It decides
what the app's ranker is really doing inside one brief, where creator and format are held fixed.
`src/scorer/cta_ablation.py` (`make scorer-cta-ablation`); output `docs/ms2/scorer/cta_ablation.json`.

Data: test split (839 rows, 462 within-creator pairs from 108 creators), the deployed
`data/scorer/v1/model.joblib`, `no_caption` text, seed 42. Scoring follows
`train_scorer.pairwise_accuracy(..., creator=...)` exactly — every distinct pair, tied outcomes dropped,
tied predictions half credit — and reproduces the published 0.5758. Intervals: creator bootstrap, 2,000
draws; a *delta* is paired, on the same pairs. Only step 3 fits anything, with `train_scorer`'s own
`make_cv_folds` / `select_alpha` / `fit_tfidf`.

CTA detector: a regex over ten ask types (share, tag, comment, follow, like, subscribe, save, link,
"part 2", don't-scroll), deliberately narrow — "like" or "follow" alone are not asks. Applied to units
(sentences, or 12-word windows where a transcript has no punctuation, as 15% have none). On a 20-unit
sample about 17 matches are real asks. The patterns are saved in the output JSON.

### Results

**0. Prevalence.** 3.4% of train and **3.3% of test videos** contain a CTA; 9.5% of test pairs (44)
have one on either side.

**1–3. Does removing CTAs remove the skill?** (mean of 3 metrics)

| | wc-pair [95%] | Δ vs untouched [95%] |
|---|---|---|
| deployed, all pairs | 0.576 [0.542, 0.613] | — |
| deployed, pairs where **neither** video has a CTA (418) | **0.569** [0.531, 0.604] | — |
| deployed, pairs where at least one has a CTA (44) | 0.644 [0.507, 0.722] | — |
| deployed, **CTA units deleted** from test text | 0.573 | **−0.003** [−0.009, +0.002] |
| deployed, as many **random** non-CTA units deleted (3 seeds) | 0.577 / 0.577 / 0.579 | +0.001 / +0.001 / +0.004 |
| retrained on CTA-stripped train + test (α 10) | 0.556 | −0.020 [−0.048, +0.021] |
| retrained on random-stripped train + test (α 10) | 0.554 | −0.022 [−0.047, +0.015] |

**4. Attribution** — summed `|x_i − x_j| · |w|` over test pairs, i.e. what actually decides them:

| | CTA vocabulary | format markers | top features |
|---|---|---|---|
| likes | 0.2% | 2.8% | me+, here−, this−, when+, go−, about+, my+ |
| comments | 0.6% | 2.0% | just−, all+, was−, god+, how−, if you+, oh− |
| shares | 0.3% | 3.0% | was−, just−, this−, there−, but−, duet−, are+ |

Yet the CTA words have among the **largest coefficients** in the model: `share` and `comment` rank 1 and 2
of 24,729 by |coef| for comments, `share` 21 for shares.

**5. Format.** A generated script has `[HASHTAGS]` and `[TRANSCRIPT]` and no on-screen text.

| pairs | n | wc-pair [95%] |
|---|---|---|
| format identical | 394 | 0.573 [0.535, 0.610] |
| format differs | 68 | 0.593 [0.518, 0.667] |
| **neither has on-screen text** | 344 | **0.583** [0.545, 0.625] |
| **both have on-screen text** | 55 | **0.509 ~** [0.439, 0.588] |
| all pairs, segment markers replaced by one constant tag | 462 | 0.588, Δ +0.012 [−0.003, +0.024] |

### Reading

1. **CTAs are not where v1's ranking skill comes from.** They are too rare (3.3%), deleting them costs
   −0.003 with an interval inside ±0.01, matched random deletion costs the same, and they carry under 1%
   of the decision mass. The skill survives on pairs with no CTA at all (0.569). The retrain rows move
   by −0.02, but CTA and random stripping move identically and both flipped α from 1 to 10 on a flat CV
   curve, which alone is worth about that much (v3, §7 on `research/M2.9-v2-encoder`: test accuracy
   0.582 at α 1 vs 0.549 at α 10 for `raw`); it is not a CTA effect.
2. **Gameability and ranking skill are different features.** The skill is spread over common function
   and discourse words — register (`if you`, `me`, `just`, `was`), not topic and not CTAs. The CTA words
   are rare in the corpus, so they barely move real pairs, but carry top-ranked coefficients, so an
   inserted ask moves the score a lot. That is exactly §4 A, and why §5's exclusion can remove the CTA
   lever without costing measured skill.
3. **Format markers are not a source of skill** (2–3% of mass; neutralising them does not hurt). But the
   skill is **concentrated in videos without on-screen text** (0.583), and on pairs where both have it
   v1 is unresolved (0.509 ~, 55 pairs). That is why `render_script` must not make generated scripts look
   like on-screen-text videos; §5 records the rendering correction this led to.

### What this does not show

- **The detector's recall is not measured**, only a precision spot check. A broader detector could find
  more CTAs; it could not make them more than a small minority of the corpus.
- **The 55-pair on-screen figure is unresolved**, not shown to be chance: its interval also covers 0.576.
- **Attribution is descriptive.** It says which features the deployed model uses on these pairs, not
  that register *causes* engagement.
- Real generated variants do not exist yet, so none of this is measured in the app's regime.

### Status

Research on branch `research/M3-cta-excluded-ranking`, alongside §5. Nothing deployed changes because of
this entry by itself; it is the evidence behind §5's proposed CTA exclusion and the rendering correction.

Run: on `data/scorer/v1`, **outside Docker** (as §5).

Reproduce:
```
make scorer-cta-ablation          # or: uv run --project src/scorer python src/scorer/cta_ablation.py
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
