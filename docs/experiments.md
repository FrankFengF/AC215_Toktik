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
| 2026-10-18 | Kaiyuan | M2.9 v1 permutation | processed/v1 | `a652375` | deployed config, 1,000 label shuffles, seed 42 | null 0.499 / 0.500 / 0.500 | leakage check of the deployed model; §3 |
| 2026-10-23 | Kaiyuan | M2.9 v1 reward probe | processed/v1 | `(this change)` | deployed model, test split, seed 42 | re-rank correct 0.56–0.61 (vs 0.500) | **what the scorer may be used for**; §4 |
| 2026-11-10 | Nate | M3.7 model_server speed | — (no data) | `(this change)` | Ollama 0.40.15, Qwen3.5 2B / 0.8B tags, threads, Cloud Run 4 vCPU | decode 9.8 tok/s, 63 s per script on Cloud Run (not a pairwise metric) | deployed serving config; §5 |
| 2026-10-18 | Kaiyuan | M2.9 v2 sweep | processed/v1 | `e0f5f3a` | 7 configs × 2 target variants, 4 ep, A100: loss ∈ {mse, pairwise, both}, lr ∈ {5e-6, 2e-5, 5e-5}, ±freeze | best mean 0.516 vs v1 0.576 | **negative result; line concluded**; §6 |
| 2026-10-31 | Kaiyuan | M2.9 v3 frozen | processed/v1 | `b3585d3` + notebook 03 | frozen DistilBERT / MiniLM / TF-IDF-SVD384 → ridge (v1 protocol) and 2-layer MLP × 6 losses × 5 seeds, T4 | best encoder 0.534 (ridge), 0.543 ± 0.014 (MLP) vs v1 0.576; null band ≤ 0.543 | **negative result at the representation level**; §7 |
| 2026-11-03 | Kaiyuan | M2.9 v4 composite | processed/v1 | `bcd6f95` + notebook 04 | one label: 0.2·pct(likes) + 0.3·pct(comments) + 0.5·pct(shares); 5 rungs × {raw, resid} × {direct, compose}; heads 5 seeds; W&B `scriptcue-scorer` | composite wc-pair: v1 0.602 (val 0.514), best 0.604; compose > direct 8/8 | **train three labels, report one**; §8 |
| 2026-11-03 | Kaiyuan | M2.9 v5 two accuracies | processed/v1 | `bcd6f95` + notebook 05 | 6 rungs (metadata → fine-tuned DistilBERT) × {raw, resid}, retrained; early stop on inner train split; random-pair + within-creator, val + test | selected TF-IDF+MiniLM ridge (resid): rand-pair 0.626 / 0.612, wc-pair 0.520 / 0.602 (val / test) | **selection: rand-pair primary, wc above chance**; §9 |
| 2026-10-31 | Kaiyuan | M3 CTA-excluded ranking | processed/v1 | `76cce1c`, re-run at `8869a5d` (hook + CTA rendered as transcript) | deployed model, `score_script(exclude_cta=True)`, test split, seed 42 | CTA lever 0 (was +0.144); re-rank correct 0.56–0.61 kept | **proposed for `/v1/generate` ranking, not switched**; rendering correction applied on the branch only; §10 |
| 2026-10-31 | Kaiyuan | M3 CTA / format ablation | processed/v1 | `(this change)` | deployed model, test split, seed 42; CTA strip vs matched random strip, v1 retrain on stripped text, n-gram attribution, format split | CTA strip −0.003 [−0.009, +0.002]; no-on-screen pairs 0.583, both-on-screen 0.509 ~ (55 pairs) | **CTAs are not v1's ranking skill**; §11 |
| 2026-11-28 | Kaiyuan | M4 SFT → DPO | briefs/v1 → prefs/v1 | `87dfca7` + notebook 07 | Qwen3.5-2B LoRA r16; SFT 2 ep, lr 1e-4; DPO arms A / B × β {0.05, 0.1, 0.3}, lr 2e-5, ref = SFT; A100 | SFT 98.8% valid through Ollama (not pairwise); DPO pair acc 1.00 on test, but 0.05 [0.01, 0.11] on val with the shot mismatch moved to chosen | **SFT ships; DPO is a negative result (shortcut + likelihood displacement)**; §12 |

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

> **Replication caveat, added after the sweep (§6).** The between-creator half of this did **not**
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

Items 1-3 were carried out; see §6. Items 4-5 were not.

1. ~~Pairwise ranking objective~~ - done. It made things worse, not better.
2. ~~Hyperparameter search~~ - done. No configuration separated from any other.
3. ~~Layer freezing~~ - done. No effect beyond noise.
4. **ModernBERT-base** as an alternative encoder - not run.
5. **Cluster bootstrap for within-creator Spearman** - still missing; `evaluate()` gives intervals
   for Spearman and for within-creator pairwise accuracy, but not for within-creator Spearman.

### Status

Superseded by §6. Artefacts: `docs/ms2/scorer/bert/` (metrics, manifest, training log). The code,
`src/scorer/train_scorer_bert.py`, stays on `research/M2.9-v2-encoder` and is not merged.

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

## 5. M3.7 model_server — how fast can a CPU serve the zero-shot model? (deployed)

Not a model-quality experiment: it sets the served model tag, the thread count, the Cloud Run
size and the number of variants (docs/decisions.md 2026-11-10). Every request is the real one
api_service sends: its system prompt and rendered Brief, the `Script` JSON schema as Ollama's
`format`, `think: false`, temperature 0.7, `num_predict` 1024. "Valid" means the reply parses as a
`Script`. Briefs are hand-written test briefs (no dataset rows). Measured with a throwaway client
against Ollama 0.40.15, single runs, 2026-11-09 / 10.

### Results

Decode speed and time per script (indented-JSON prompt, before the change in the next table):

| Where | Ollama tag | Threads | Decode tok/s | Time per script | Valid |
|---|---|---|---|---|---|
| Mac laptop, Apple GPU (Metal) | `qwen3.5:2b` | — | 45 | 11 s | 11/11 |
| Mac laptop, Apple GPU (Metal) | `qwen3.5:0.8b` | — | 100 | 5 s | 11/11 |
| Dev VM, e2-standard-4 | `qwen3.5:2b` (8-bit) | default (2) | 7.3 | | |
| Dev VM, e2-standard-4 | `qwen3.5:2b` (8-bit) | 4 | 9.1 | | |
| Dev VM, e2-standard-4 | `qwen3.5:2b-q4_K_M` | default (2) | 8.2 | | |
| Dev VM, e2-standard-4 | **`qwen3.5:2b-q4_K_M`** | **4** | **11.8** | | |
| Dev VM, e2-standard-4 | `qwen3.5:0.8b` | default (2) | 7.5 | | |
| Dev VM, e2-standard-4 | `qwen3.5:0.8b` | 4 | 4.5 | | |
| Cloud Run, 4 vCPU / 8 GiB | `qwen3.5:2b` (8-bit) | default (2) | 8.8 | 56 s (1 alone); 112 s (3 in parallel) | 4/4 |
| Cloud Run, 4 vCPU / 8 GiB | **`qwen3.5:2b-q4_K_M`** | **4** | **9.8** | 63 s (606 tokens) | 2/2 |

Cold start on Cloud Run (`q4_K_M` image, from the service log): instance start → Ollama listening
in 2 s → model loaded in ~10 s. The first request after a deploy took 75 s in total (image pull,
start, load and a 575-token script).

Output length, `qwen3.5:2b` on the Mac, 3 briefs × 2 seeds:

| Prompt asks for | Mean output tokens | Valid | Scenes per script |
|---|---|---|---|
| Indented JSON (before) | 549 | 6/6 | 3–5 |
| One-line JSON, scene count in the prompt only | 370 | 6/6 | 1–6 |
| **One-line JSON + 2–5 scenes in the schema** (deployed) | **360** | 6/6 | 3–5 |

End to end on Cloud Run, 2026-11-10: the deployed API (`MODEL_MODE=remote`, 5 candidates, best 3
returned, scorer `v1-vertex`) against the CPU model server above (4 vCPU, `OLLAMA_NUM_PARALLEL=5`,
`num_thread` not sent, so Ollama's default 2 threads). Numbers from the API's request log
(docs/monitoring.md), one row per `POST /v1/generate`:

| Request | End to end | Model server | Scoring | Valid / 5 | Output tokens | Tokens/s per stream |
|---|---|---|---|---|---|---|
| 1st after the API's cold start (before the warm-up fix) | 155 s | 121 s | **34 s** | 5 | 1,899 | 4.2 |
| 2nd | 131 s | 130 s | 1.5 s | 5 | 2,042 | 4.8 |
| 3rd | 93 s | 92 s | 0.7 s | 5 | 1,427 | 6.9 |
| From the web page, after the warm-up fix | 188 s | 187 s | 1.0 s | 5 | 1,796 | 3.1 |

The scorer's first call loads torch and MiniLM (34 s on Cloud Run, 15–55 s on the VM). It now runs
at API startup instead (`scoring.warm_up`: 26 s at startup, with the startup CPU boost), so the
first user's request does not pay for it.

**8 vCPU, after the L4 quota was denied (2026-11-10).** Same request path as the API
(`model_client.generate`: one brief, n candidates in parallel, schema, retries), run from a laptop
against a no-traffic tagged revision of `scriptcue-model` (image `1968aae`, 8 GiB, max 1
instance, `OLLAMA_NUM_PARALLEL=5`), two briefs per row, 5 s apart; the 4 vCPU row is the live
revision at the same time. Time per brief is what a user waits for, minus scoring (~1 s):

| Model server | `num_thread` | Candidates | Time per brief | Decode tok/s per stream | Valid |
|---|---|---|---|---|---|
| 4 vCPU (live revision) | 4 | 3 | 91, 107 s | 5.3–5.9 | 6/6 |
| 8 vCPU | default (half the vCPUs) | 3 | 93, 101 s | 5.0–5.3 | 6/6 |
| **8 vCPU** | **8** | **3** | **66, 84, 79, 70 s** | 7.0–13.8 | 12/12 |
| 8 vCPU | default | 5 | 125, 136 s | 3.8 | 10/10 |
| 8 vCPU | 8 | 5 | 123 s; the other 3 runs failed: Cloud Run refused 1 of the 5 requests (429) | 4.4 | 5/5 in the run that finished |

Each request first processes the ~330-token prompt: 4–16 s on CPU, 0.2 s when Ollama reuses the
same prompt cached from the previous request in that slot.

End to end after the switch (API `a64bf21`, model server revision `scriptcue-model-00004` at
8 vCPU, `num_thread: 8`, 3 candidates), from the API's request log, 2026-11-10:

| Request | End to end | Model server | Scoring | Valid / 3 | Output tokens | Tokens/s per stream |
|---|---|---|---|---|---|---|
| 1st (`make test-deployed`) | 60 s | 59 s | 0.9 s | 3 | 1,043 | 8.0 |
| 2nd | 100 s | 99 s | 1.2 s | 3 | 1,238 | 5.1 |
| 3rd | 86 s | 85 s | 1.0 s | 3 | 1,373 | 7.7 |

### Reading

- **Decode on CPU is limited by memory bandwidth**: each token reads all the weights once. 4-bit
  weights are half the bytes of the default 8-bit tag, and using all 4 vCPUs instead of Ollama's
  default of one thread per physical core gives another step; together 1.6× on the VM.
- **0.8B did not help on CPU**, and got slower with more threads. We did not find out why; on the
  Mac GPU it is 2.2× faster, so the result is specific to this CPU build and quantisation.
- **Parallel variants share the cores.** Three at once took twice as long as one, so the whole
  brief costs about as much as running them in turn. Five would take about 3 minutes: hence 3.
- **Cloud Run ran slower than the VM** (9.8 vs 11.8 tok/s with the same image and threads); its CPUs
  are not the VM's and vary by host.
- **Fewer tokens is the cheapest speed-up left on CPU.** At 9.8 tok/s, 360 tokens is ~37 s per
  script instead of ~56 s, for one script alone.
- **Five parallel streams on 4 vCPUs: 1.5–3 min per brief.** Each stream decoded at 3–7 tok/s
  with Ollama's default 2 threads, ~25 tok/s in total, and the brief waits for the slowest of the
  five. Too slow for a demo.
- **8 vCPU with `num_thread: 8` and 3 candidates is the deployed setting: 66–84 s per brief**,
  ~25% faster than 4 vCPU, and 60–100 s through the deployed API (vs 93–188 s before). With Ollama's default threads, 8 vCPU gains almost nothing over 4.
  Per-stream decode speed varied 2× between runs of the same revision (7.0 vs 13.8 tok/s): Cloud
  Run hosts differ.
- **5 candidates do not fit on CPU.** They take over 2 min, and with all 8 vCPUs busy Cloud Run
  refused one of the five requests with 429 ("Rate exceeded") in 3 of 4 runs: at max-instances 1
  it had nowhere to send it. The deployed service runs 3 candidates and allows 2 instances, so
  overflow can go to a second instance (not exercised in these runs).
- **≥ 50 tok/s needs a GPU.** The laptop's GPU is 4.5× Cloud Run's CPU on the same model. The
  Cloud Run L4 quota was denied on 2026-11-10; a re-request or a GPU VM is for MS4
  (decisions.md 2026-11-10).

### What this does not show

- Nothing about script **quality** beyond "parses as a `Script`"; that is the evaluator's job (M3.4).
- Few runs: one to four requests per Cloud Run row, on whatever host Cloud Run picked. Read the
  speeds to ±1 tok/s within a run and the times per brief to ±15 s.
- Not tried: a 4-bit 0.8B tag. Not measured: the L4 (quota denied).

### Status

Deployed: Cloud Run service `scriptcue-model`, revision `scriptcue-model-00002-8ds`, image
`model_server:qwen3.5-2b-q4km-m2` (built from `src/model_server/Dockerfile` with
`MODEL=qwen3.5:2b-q4_K_M`), on CPU with `OLLAMA_NUM_PARALLEL=5` = `serving.n_candidates`. The GPU
image `model_server:1968aae` (CUDA 13 back end) is pushed; its deploy waits for the Cloud Run L4
quota. Cost of all the Cloud Run requests above: within the free tier ($0).

Reproduce: `make deploy-model`, then time `POST /v1/generate` through api_service with
`MODEL_MODE=remote` (docs/deploy.md); `latency_ms` is in the response.

---

## 6. M2.9 v2 sweep — loss and learning rate (**negative result; line concluded**)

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
   so the model learned less overall. The hypothesis stated in §2 - that the objective was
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
scorer. The code and notebook live on `research/M2.9-v2-encoder` and are **not merged into main**; this
entry and its results (`docs/ms2/scorer/bert/`) are the record, not a candidate for deployment.

This is a reportable outcome rather than a gap. The ladder the TF asked for
(mean -> TF-IDF + linear -> fine-tuned encoder) was built; the third rung was tested across 14
configurations against a quantified noise floor; a hypothesis was stated and falsified; and the
deployed component is unchanged for a stated reason.

---

## 7. M2.9 v3 — frozen encoders, four objectives, five seeds (**negative result; research, not deployable**)

§6 closed the fine-tuned encoder but left open *where* the loss happens: the representation, the
fine-tuning, or the objective. v3 freezes the encoder so the three can be separated, and because a
frozen run takes seconds it uses **five seeds per configuration** instead of §6's single runs.
Notebook: `notebooks/03_scorer_v3_frozen.ipynb`. Raw output: `docs/ms2/scorer/bert/v3_results.json`.
Evaluation is `train_scorer.evaluate()` **imported unchanged**, as in §2 and §6.

Data: the shared modeling subset (8,919 rows; 7,270 / 810 / 839, creator-disjoint), text variant
`no_caption`, scored against the raw `*_log_rate`. Hardware: Colab T4, ~15 min end to end.
Hyperparameters: **defaults, not searched** (the brief was to compare ideas, not tune them).

### The bar, measured: a permutation null

Predictions shuffled **within each creator** (500 draws) give the null distribution of mean
within-creator pairwise accuracy on this exact test set: mean 0.499, sd 0.023,
**95% in [0.453, 0.543]**. v1 (0.576) clears it. **Every one of §6's 14 fine-tuned runs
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
| MLP / RankNet (§6's loss, control) | 0.500 ± 0.009 | 0.116 |
| MLP / contrastive, ListNet (C) | 0.496 ± 0.013 | 0.145 |
| MLP / soft Spearman within creator (D) | 0.483 ± 0.015 | 0.094 |
| MLP / contrastive, InfoNCE top-1 (C) | 0.480 ± 0.012 | 0.122 |

The three model-selection rules (val wc-pair, val loss, last epoch) agree within 0.005 for every row
but InfoNCE (0.014), so selection is not what moves these numbers.

### Reading

1. **The loss happens in the representation.** With no fine-tuning and a linear head under v1's own
   protocol, both encoders are inside the null band. §6's negative result was never about fine-tuning
   or the objective.
2. **It is not specific to BERT.** TF-IDF compressed to 384 dense dimensions fails the same way.
   Dense features carry *more* between-creator signal than TF-IDF (marginal ρ 0.33–0.37 vs 0.27–0.30)
   and no within-creator signal. Attribution on the deployed model (§11,
   `src/scorer/cta_ablation.py` on `research/M3-cta-excluded-ranking`) puts v1's within-creator decisions on common function and
   discourse words — register, not topic — which is the variation semantic encoders are trained to
   ignore. This is an explanation consistent with the numbers, not a tested one.
3. **The listwise and Spearman objectives did nothing.** All four ranking losses sit at chance and cut
   marginal ρ to ~0.1, reproducing §6 on frozen features. Grouping cut the largest creator's share of
   the objective from 40.9% (pairs) to 2.4% (groups) without effect, so §6's pair-weighting suspicion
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

**The encoder line is closed at the representation level.** v1 stays the scorer. The notebook stays on `research/M2.9-v2-encoder`;
nothing in `src/` changed.

---

## 8. M2.9 v4 — one composite metric; direct vs compose (research, not deployable)

Until §7 every run reported three within-creator numbers and compared their mean. The scorer serves
one scalar, so v4 makes that scalar the label:

`composite = 0.2·pct(likes) + 0.3·pct(comments) + 0.5·pct(shares)`

`pct` is each log-rate's percentile among the **train** labels, mapped by the same
`PercentileNormalizer` the deployed scorer uses for its predictions (`scorer.default_weights` holds
the same weights). Raw log-rates would be dominated by shares, whose sd is 3× that of likes. Every
rung that was at or near the null band in §1–§7 was re-run two ways:

- **direct**: one output, trained on the composite;
- **compose**: three outputs, each mapped to its training-prediction percentile and weighted. This
  is exactly `Scorer.score_texts()`.

Notebook `notebooks/04_scorer_v4_composite.ipynb` (Colab T4, ~15 min). Raw output:
`docs/ms2/scorer/composite/v4_results.json`. Every model is a W&B run (project `scriptcue-scorer`,
group `v4-composite-*`). `evaluate()`, `fit_target()`, `make_vectorizer()` and `make_cv_folds()` are
imported unchanged. Ridge alpha is chosen by v1's GroupKFold protocol, on within-creator Spearman of
the out-of-fold composite. The "v1 as deployed" row reproduces `data/scorer/v1/model.joblib` exactly
on the composite (0.6017, same interval).

### Results (test, composite within-creator pairwise; null band ≤ 0.564, sd 0.035)

| rung | best configuration | test | val |
|---|---|---|---|
| v1 as deployed (TF-IDF ridge, resid, compose, α 1) | — | **0.602** [0.518, 0.662] | 0.514 ~ |
| TF-IDF + MiniLM ridge (dense-block scale chosen in CV) | raw, compose | 0.604 [0.525, 0.648] | 0.514 ~ |
| TF-IDF ridge, CV alpha | resid, compose | 0.591 | 0.498 ~ |
| MiniLM ridge | resid, compose | 0.576 | 0.533 ~ |
| MiniLM MLP, 5 seeds | resid, compose | 0.566 ± 0.013 | 0.522 ~ |
| MiniLM linear head, 5 seeds | raw, direct | 0.532 ± 0.018 ~ | 0.507 ~ |

**Compose beat direct in all 8 paired configurations**, by +0.007 to +0.032. It did so under both
the percentile and the z-scored label. Each difference is below one null sd, and the 8 comparisons
share the same 462 test pairs, so the direction is the result, not the size.

### Diagnostics on the deployed model (computed on `model.joblib`; not in the JSON)

| | val | test |
|---|---|---|
| within-creator pairs / creators with ≥ 2 videos | 320 / 79 | 462 / 108 |
| v1 composite wc-pair | 0.514 [0.463, 0.563], **inside** the null (≤ 0.577) | 0.602 [0.518, 0.662] |
| share of pairs owned by the top 3 creators | 29% | **40%** |
| accuracy without the top 3 creators | 0.515 | 0.554 (inside the null) |
| creator-weighted accuracy (each creator once) | 0.474 | 0.475 |
| creators with exactly 2 videos | 0.427 (48) | 0.394 (66) |

### Reading

1. **Train three labels, report one.** Compose ≥ direct everywhere, so the three-head scorer stays.
   The composite replaces the mean of three as the reported number (decisions.md 2026-11-03).
2. **The composite is no less creator-driven**: 60% of its variance is between creators, against
   63–68% per metric. Percentile and z-scored versions agree on 95.7% of test pairs.
3. **v1's test number rests on a few creators.** On val it does not clear the null band. On test,
   three creators supply 40% of the pairs, and without them the number falls into the null band.
   Counting every creator once, v1 is at 0.475 on both splits.
4. Creators with exactly two videos are **below** 0.5 on both splits (pooled ≈ 0.41 over 114 pairs,
   ≈ 1.9 sd under chance). The direction repeats, the size is not established. Not investigated
   yet: a length or format preference is the first thing to check (§9 finds metadata alone at 0.46
   within creator on test).

### What this does not show

- No paired bootstrap. The direct-vs-compose and concat-vs-v1 gaps are judged against unpaired
  intervals.
- Likes are poorly served by any single score: the composite orders within-creator pairs the same
  way as likes only 68% of the time, and MiniLM heads are at chance on likes.

### Status

Superseded as a selection by §9. The direct-vs-compose finding and the composite label carry over.

---

## 9. M2.9 v5 — v1 → now retrained, two accuracies on val and test; **scorer selection**

Every rung from v1 to v4 was retrained once more under one protocol. Each model trains on three
labels (compose) and is scored on the composite with **two** pairwise accuracies, on val and on test:

- **`rand_pair`**: every pair in the split, computed exactly: 327,645 pairs on val, 351,541 on test.
  99.9% of these pairs cross creators.
- **`wc_pair`**: both videos from the same creator; 320 pairs on val, 462 on test.

Intervals are bootstraps over creators. Null bands come from shuffling predictions, inside each
creator for `wc_pair` and across the split for `rand_pair` (300 draws). **Val is now as clean as
test.** Ridge alpha (and the dense-block scale) is chosen on train GroupKFold. The MLP and fine-tuned
DistilBERT early-stop on an inner split of 10% of train creators, not on val as in §2, §6–§8.

Notebook `notebooks/05_scorer_v5_two_accuracies.ipynb` (Colab GPU; fine-tuning ~50 min on a T4).
Raw output: `docs/ms2/scorer/composite/v5_results.json`. W&B: project `scriptcue-scorer`, group
`v5-two-acc-*`, one run per model × seed. `MultiHeadRegressor` and `TextTargets` are imported from
`train_scorer_bert.py` unchanged; the §2/§6 MSE settings are lr 2e-5, batch 16, max length 384,
3 epochs.

### Results

Null 97.5th percentile: `rand_pair` 0.522 (both splits); `wc_pair` 0.569 (val), 0.564 (test).
`~` = inside the null band.

| rung | model | target | val rand | test rand | val wc | test wc |
|---|---|---|---|---|---|---|
| 0 | metadata → ridge | raw | 0.560 | 0.549 | 0.477 ~ | 0.456 ~ |
| 1 | TF-IDF ridge, v1 as deployed | resid | 0.615 | 0.603 | 0.514 ~ | **0.602** |
| 1 | TF-IDF ridge, CV α 3 | raw / resid | 0.612 / 0.617 | 0.617 / 0.608 | 0.486 / 0.498 ~ | 0.587 / 0.591 |
| 2 | fine-tuned DistilBERT, 3 seeds | raw | **0.633 ± 0.005** | **0.632 ± 0.005** | 0.511 ± 0.022 ~ | 0.527 ± 0.021 ~ |
| 2 | fine-tuned DistilBERT, 3 seeds | resid | 0.631 ± 0.003 | 0.623 ± 0.004 | 0.515 ± 0.019 ~ | 0.554 ± 0.013 ~ |
| 3 | frozen DistilBERT → ridge | raw / resid | 0.625 / 0.627 | 0.607 / 0.599 | 0.558 / 0.558 ~ | 0.535 / 0.517 ~ |
| 3 | frozen MiniLM → ridge | raw / resid | 0.613 / 0.607 | 0.615 / 0.609 | 0.520 / 0.533 ~ | 0.554 ~ / 0.576 |
| 3 | frozen MiniLM → MLP, 5 seeds | raw | 0.614 ± 0.004 | 0.618 ± 0.005 | 0.487 ± 0.027 ~ | 0.559 ± 0.007 ~ |
| 3 | frozen MiniLM → MLP, 5 seeds | resid | 0.607 ± 0.004 | 0.611 ± 0.004 | 0.503 ± 0.014 ~ | 0.566 ± 0.008 |
| 4 | TF-IDF + MiniLM → ridge | raw | 0.627 | 0.625 | 0.514 ~ | 0.604 |
| 4 | **TF-IDF + MiniLM → ridge** | **resid** | **0.626** | **0.612** | 0.520 ~ | **0.602** |

### Reading

1. **`rand_pair` is a usable metric; `wc_pair` is not, at this sample size.** Every text model
   clears the `rand_pair` null on both splits (0.60–0.63 against 0.522), val and test agree within
   ~0.02, and seed sds are ~0.005. On `wc_pair`, **nothing clears the null on val**, and the rankings
   on the two splits do not agree. Frozen DistilBERT is first on val (0.558) and among the last on
   test (0.52–0.54). v1 is mid-table on val and top on test.
2. **Fine-tuned DistilBERT replicates half of §2.** It leads `rand_pair` on both splits (+0.018 val,
   +0.029 test over v1). Its `wc_pair` deficit appears on test only (−0.075), and on val it ties v1.
   "Encoders lose within creator" is a test-split result.
3. **`creator_resid` costs ~0.01 of `rand_pair` on test, in 6/6 models.** Its `wc_pair` gain is
   0–0.017 on val, within noise. The trade-off is real but mild.
4. **Format alone reaches 0.55 on random pairs and 0.46 within creator.** Text models add 0.05–0.08
   of `rand_pair` above the format floor.
5. MLP heads do not beat ridge on the same frozen features, on either accuracy.

### Selection

**Rule (decided 2026-11-03):** maximise `rand_pair`, subject to `wc_pair` above chance, with a
creator-bootstrap interval that excludes 0.5 where possible. Models that pass, by `rand_pair`:

| model | target | val / test rand | val / test wc | test wc 95% CI |
|---|---|---|---|---|
| TF-IDF + MiniLM ridge | raw | 0.627 / 0.625 | 0.514 / 0.604 | [0.525, 0.648] |
| **TF-IDF + MiniLM ridge** | **resid** | **0.626 / 0.612** | **0.520 / 0.602** | **[0.523, 0.650]** |
| MiniLM MLP, 5 seeds | resid | 0.607 / 0.611 | 0.503 / 0.566 | 4 of 5 seeds exclude 0.5 |
| TF-IDF ridge, v1 as deployed | resid | 0.615 / 0.603 | 0.514 / 0.602 | [0.518, 0.662] |
| MiniLM ridge | resid | 0.607 / 0.609 | 0.533 / 0.576 | [0.519, 0.613] |

The highest `rand_pair` overall, fine-tuned DistilBERT, fails the constraint: its `wc_pair` interval
covers 0.5 on both splits. The TF-IDF ridge rows with CV alpha and the raw MiniLM MLP also fail,
because their val `wc_pair` is below 0.5.

**Selected: TF-IDF + MiniLM → ridge, target `creator_resid`.**
- **Configuration:** v1's TF-IDF vectoriser, concatenated with mean-pooled
  `sentence-transformers/all-MiniLM-L6-v2` embeddings. The embeddings are standardised with train
  statistics and scaled by 0.01.
- **Model:** one multi-output ridge (α 1) over the three `creator_resid` log-rates. Prediction
  percentiles are combined 0.2 / 0.3 / 0.5, as in v1.
- **Why `creator_resid` and not `raw`:** it keeps the target variant already pinned for the scorer
  (decisions.md 2026-10-18). The two are tied on val `rand_pair` (0.626 / 0.627); raw is 0.013
  higher on test `rand_pair`.
- **Against v1 as deployed:** `rand_pair` +0.011 (val) / +0.009 (test), `wc_pair` +0.006 / 0.000.

### What this does not show

- **The constraint was checked on test.** No model's `wc_pair` interval excludes 0.5 on val. Test
  therefore informed this selection and is no longer an untouched estimate for the chosen model.
- **The gap to v1 is small and unpaired.** It sits inside the creator-bootstrap intervals. Per-row
  scores were not saved, so no paired bootstrap was run.
- **Alpha and the dense-block scale were chosen on within-creator Spearman**, the pre-v5 criterion,
  not on `rand_pair`.
- One fine-tuning recipe (the §2/§6 MSE settings), three seeds, 3 epochs.

### Status

**Selected as the scorer** to replace v1. Search is stopped here; no further tuning. Implemented in
`src/scorer/` on 2026-11-03 as `scorer.deploy_model: tfidf_minilm` (decisions.md 2026-11-03), which
adds MiniLM to the scorer and api_service images. The notebook stays on `research/M2.9-v2-encoder`.
Why this model, written for the MS3 report: `docs/ms3/scorer_selection.md`.

---

## 10. M3 — CTA-excluded score for the app's ranker (research, not switched)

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

Background, from the CTA ablation in §11 (same model, test split, within-creator pairwise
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

Why it matters (§11, test split, deployed model): v1's within-creator accuracy comes almost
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
CTA-excluded score. The **rendering correction is applied** on that branch: once its code is merged, the app scores
hook and CTA as transcript (absolute scores fall; the deployed model is unchanged). This run's
`docs/ms2/scorer/reward_probe.json` is committed on that branch; main keeps the §4 run. On the branch: `B_customization` and `C_label_signal` equal §4
(real text), `A_gameability` differs from §4 because of the rendering correction, plus the new
`A_gameability_cta_excluded`, `B_customization_cta_excluded` and `B_with_cta` blocks.

Run: on `data/scorer/v1` at the commit that adds the rendering correction, **outside Docker** (Docker was not available on the machine;
the probe fits nothing, as in §4).

Reproduce:
```
make scorer-reward-probe          # or: uv run --project src/scorer python src/scorer/reward_probe.py
```

---

## 11. M3 — where v1's within-creator skill comes from: CTA and format ablation (research)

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
   curve, which alone is worth about that much (v3, §7: test accuracy
   0.582 at α 1 vs 0.549 at α 10 for `raw`); it is not a CTA effect.
2. **Gameability and ranking skill are different features.** The skill is spread over common function
   and discourse words — register (`if you`, `me`, `just`, `was`), not topic and not CTAs. The CTA words
   are rare in the corpus, so they barely move real pairs, but carry top-ranked coefficients, so an
   inserted ask moves the score a lot. That is exactly §4 A, and why §10's exclusion can remove the CTA
   lever without costing measured skill.
3. **Format markers are not a source of skill** (2–3% of mass; neutralising them does not hurt). But the
   skill is **concentrated in videos without on-screen text** (0.583), and on pairs where both have it
   v1 is unresolved (0.509 ~, 55 pairs). That is why `render_script` must not make generated scripts look
   like on-screen-text videos; §10 records the rendering correction this led to.

### What this does not show

- **The detector's recall is not measured**, only a precision spot check. A broader detector could find
  more CTAs; it could not make them more than a small minority of the corpus.
- **The 55-pair on-screen figure is unresolved**, not shown to be chance: its interval also covers 0.576.
- **Attribution is descriptive.** It says which features the deployed model uses on these pairs, not
  that register *causes* engagement.
- Real generated variants do not exist yet, so none of this is measured in the app's regime.

### Status

Research on branch `research/M3-cta-excluded-ranking`, alongside §10; `cta_ablation.py` and the
`make scorer-cta-ablation` target are on that branch only. Nothing deployed changes because of
this entry by itself; it is the evidence behind §10's proposed CTA exclusion and the rendering correction.

Run: on `data/scorer/v1`, **outside Docker** (as §10).

Reproduce:
```
make scorer-cta-ablation          # or: uv run --project src/scorer python src/scorer/cta_ablation.py
```

---

## 12. M4 — SFT → DPO on Qwen3.5-2B: SFT ships, DPO is a negative result

Notebook 07 trains the script generator on one Colab A100 in two stages. SFT teaches brief → script.
DPO then trains on engagement pairs: six configs (arms A and B × β 0.05 / 0.1 / 0.3), each a LoRA on the
SFT model. §5.3 picks a config by val pair accuracy, gated by a swapped-prompt control. The tiers are
in `docs/ms4/dpo_plan.md`. The selected DPO model broke generation, and the notebook's §9 shows that its
pair accuracy comes from how the pairs were built. SFT is the model that ships.

Data: `briefs/v1` (5,890 rows) → `prefs/v1` (preference_builder `d21778b`):
- SFT: 4,549 train / 555 val rows.
- Arm A: 1,001 / 79 / 59 train / val / test pairs, creator-disjoint. Both sides are real videos; chosen
  is the one with higher observed engagement, and the prompt is the chosen video's brief.
- Arm B: 1,703 pairs. Chosen is real; rejected is an SFT sample for the same brief (vLLM, T 0.7).
- Both arms are validated on arm A's 79 val pairs (43 creators).
- Generation eval: 80 test briefs, one per test creator.

In both arms, `shared.train_format.share_non_spoken` copies the chosen script's shots and hashtags into
the rejected script (the rejected keeps its own times), so that the two sides differ only in spoken text.
This is the defect behind the results below.

Hyperparameters (defaults; only β searched):
- LoRA r 16, α 32, dropout 0.05 on every attention, linear-attention and MLP projection (186 modules);
  max length 1,024.
- SFT: 2 epochs, lr 1e-4, effective batch 16, cosine schedule, loss on the whole target.
- DPO: 2 epochs, lr 2e-5, effective batch 16, warmup 0.1, reference model = SFT.

Hardware / cost: Colab A100. SFT 35 min; each arm-A DPO config 17 min; the rerun of §7–9 that exports
SFT and runs the failure analysis ≈ 40 min. W&B project `scriptcue-generator`.

### Results

**1. On pairs, the selected DPO model looks perfect.** DPO rows are implicit-reward accuracy. Zero-shot
and SFT rows use mean log-likelihood of the spoken tokens.

| | val (79) | test (59) | test, swapped prompt |
|---|---|---|---|
| zero-shot | 0.63 [0.52, 0.75] | 0.61 ~ [0.49, 0.73] | — |
| SFT | 0.72 [0.57, 0.85] | 0.66 [0.54, 0.78] | — |
| **DPO A β 0.05 (selected)** | 0.99 [0.96, 1.00] | **1.00** | 0.93 [0.86, 0.98] |
| DPO A β 0.1 / 0.3 | 0.99 / 0.97 | — | — |
| DPO B β 0.05 / 0.1 / 0.3 | 0.85 / 0.84 / 0.76 | — | — |

The arm-A configs reach 0.92–0.95 on val with the swapped prompt, and 0.91–0.94 already at the first eval
(step 10).

**2. In generation, the same model breaks** (80 test briefs). vLLM is schema-guided, T 0.7, with no
repetition penalty. Ollama runs the Q4_K_M GGUF with the official Qwen3.5 Modelfile parameters, including
`presence_penalty 1.5`.

| | valid | truncated | truncated inside `on_screen_text` | captions written (of valid) | loops (a 4-gram ≥ 4×) | output tokens |
|---|---|---|---|---|---|---|
| real scripts | 1.00 | 0 | 0 | 0 | 0.075 | — |
| SFT, vLLM | 0.988 | 0.013 | 0 | 0 | 0.325 | 282 |
| DPO, vLLM | **0.638** | **0.350** | **0.338** | 0.235 | **0.688** | 549 |
| SFT, Ollama | 0.988 | 0 | 0 | 0 | 0.088 | 272 |
| DPO, Ollama | 0.800 | 0.075 | 0.075 | 0.625 | 0.163 | 354 |

**3. Likelihood displacement.** Val log-probabilities, summed over the target, at the start and end of
DPO. At the start every config equals the SFT model.

| config | chosen | rejected | acc, first eval → end |
|---|---|---|---|
| A β 0.05 | −502 → **−717** | −572 → −1,048 | 0.94 → 0.99 |
| A β 0.1 | −502 → −608 | −572 → −815 | 0.92 → 0.99 |
| A β 0.3 | −502 → −531 | −572 → −661 | 0.91 → 0.97 |
| B β 0.05 | −502 → −707 | −572 → −871 | 0.63 → 0.84 |
| B β 0.1 | −502 → −620 | −572 → −738 | 0.66 → 0.81 |
| B β 0.3 | −502 → −540 | −572 → −625 | 0.65 → 0.76 |

**4. Shot control** (notebook §9.3–9.4). The same 79 val pairs, rebuilt from `briefs/v1` in three ways.
The rebuild of the as-built file was checked first and matches it exactly.

| pairs | DPO A β 0.05: acc [95%] | mean margin | SFT: acc [95%] |
|---|---|---|---|
| as built: both sides carry the chosen video's shots, so only the rejected side mismatches | 0.99 [0.96, 1.00] | +12.0 | 0.72 [0.57, 0.85] |
| own shots: each side keeps its own, so neither mismatches | 0.80 [0.68, 0.90] | +3.0 | 0.59 ~ [0.45, 0.72] |
| both sides carry the rejected video's shots, so only the chosen side mismatches | **0.05** [0.01, 0.11] | −8.4 | 0.44 ~ [0.30, 0.57] |

**5. The shipped SFT model.** The export is a Q4_K_M GGUF of 1.31 GB, with the template and parameters
copied from the official `qwen3.5:2b-q4_K_M`. Same 80 briefs, schema-constrained, T 0.7.

| | SFT, Ollama | SFT, vLLM | zero-shot, vLLM | real scripts |
|---|---|---|---|---|
| valid (JSON + schema) | **0.988** | 0.988 | 0.963 | 1.00 |
| all format checks | 0.975 | 0.988 | 0.175 | — |
| \|duration error\| | 0.0 s | 0.0 s | 2.2 s | — |
| captions left empty | 1.00 | 1.00 | 0.35 | 1.00 |
| loops | 0.088 | 0.325 | — | 0.075 |
| distinct-2 | 0.60 | 0.46 | 0.81 | 0.755 |
| scorer (CTA blanked) | 0.620 (0.623) | 0.607 (0.621) | 0.587 (0.577) | 0.548 (0.556) |

Through Ollama on the A100, SFT decodes 126 tok/s with 0 truncations. Its prompt template matches the
training template on 80 of 80 briefs. The one invalid output gives the CTA an end time before its start.

### Reading

1. **DPO learned to detect a voiceover that does not fit its shots, not engagement.**
   - In every training pair, the rejected side has the chosen script's shots under its own voiceover. So
     the rule "the side whose shots fit its words wins" separates every pair.
   - Moving the mismatch to the chosen side flips the selected model from 0.99 to 0.05.
   - SFT never trained on the pairs and moves much less (0.72 → 0.44). Some of its as-built 0.72 is the
     same coherence cue, so the zero-shot and SFT accuracies in Results 1 are also optimistic.
   - The cue is learnable within 10 steps. The swapped-prompt control changes the brief but not the shots,
     so it could not detect this.
2. **Generation broke through likelihood displacement.**
   - Once the shortcut separates the pairs, the loss keeps widening the margin by pushing both sides down.
     The chosen log-probability fell in all six configs, and more at lower β.
   - The freed probability goes to text that neither side contains. The selected model starts writing
     `on_screen_text`, which is empty in every target and never written by SFT or by real scripts, and
     loops inside it: 27 of its 28 vLLM truncations end in that field.
   - This matches likelihood displacement (Razin et al., 2024), which is worst when the two responses are
     similar. `share_non_spoken` makes them identical outside the spoken text.
   - Under Ollama, the presence penalty hides most of the loops (7.5% truncated), but the model still
     writes captions in 62.5% of valid outputs and fails the schema 12.5% of the time.
3. **The 0.80 left under own shots does not show an engagement preference.** The prompt is the chosen
   video's own brief, so the chosen script agrees with it and the rejected one does not. A model that
   learned "agrees with its context" would score above 0.5 here for that reason alone. The check that
   tells the two apart, own shots under the swapped prompt, was not run.
4. **Arm B has the same defect.** Its rejected samples also carry the chosen script's shots, and it is
   validated on arm A's val pairs, so its 0.76–0.85 should be read the same way. Its chosen
   log-probability fell too. Its generations were not measured.
5. **SFT is usable, and it ships.**
   - Through the serving path it is 98.8% valid and follows the format: scene counts within range for every
     length, exact durations, captions left for the app to fill.
   - It decodes about as fast as the official tag did in notebook 06 (126 vs 119 tok/s).
   - Its repetition comes from the sampling settings. Without a repetition penalty (vLLM), 32.5% of
     outputs loop. With the serving Modelfile's presence penalty of 1.5, 8.8% do, close to real scripts'
     7.5%.
   - It is still less varied than real scripts (distinct-2 0.60 vs 0.755).
   - The scorer ranks it above zero-shot (0.607 vs 0.587 on the same backend) and above real scripts
     (0.548). The scorer is a weak, gameable proxy that training never used (§4, §9: random-pair 0.612 on
     test), so this does not show that the scripts engage better.

### What this does not show

- **SFT quality beyond format.** There is no human or pairwise-judge evaluation (tier C's judge was not
  run), and the scorer is only a proxy.
- **Serving speed on Cloud Run.** The Ollama numbers are on the Colab A100 GPU. Cloud Run CPU is the
  setting of §5, and this GGUF was not measured there.
- **That DPO cannot work on this data.** Only one pair construction and one loss were tried. The shortcut
  and the displacement are properties of this construction.
- **Whether a real preference remains.** The residual 0.80 under own shots is unresolved (Reading 3).
- **Precision.** One seed, 79 val pairs (intervals about ±0.1), and 80 generation briefs.
- **A clean held-out test from here on.** The test pairs were used once, for `dpo-A-b0.05` on
  2026-11-28, so any later test number on them is a second look.
- **Tier A in `verdict.json`.** Tier A shows as failed only because its manual check was not ticked: the
  read-through of 10 preference pairs (`SPOT_CHECK_OK`). That check is about the DPO data. Every check on
  the shipped SFT model passes.

### Follow-up work (not done)

1. Before DPO is tried again:
   - Build pairs in which each side keeps its own shots and hashtags, and limit the DPO loss to spoken
     tokens.
   - Keep §9.3's shot control as a standing check, and add the own-shots-under-swapped-prompt row.
2. Add an SFT term on the chosen side (TRL `rpo_alpha`), and stop when the chosen log-probability falls.
3. Select checkpoints by valid generations, not by pair accuracy alone.
4. Measure the SFT GGUF on Cloud Run CPU with §5's harness before `/v1/generate` switches to it.

### Status

**SFT is exported for serving but not yet switched into `model_server`.**
- Model: `sft-20261128-0334-87dfca7`.
- GGUF: `gs://scriptcue-ac215/models/export/export-20261128-1938-87dfca7/model-q4_K_M.gguf` (sha256
  `f963523c95ad6367ae5bc44ede9e245e9b2d8c286e45ec2d47c7bbf7979aca1f`), with its `Modelfile` alongside.
- Ollama tag in the notebook: `scriptcue-sft`.

**DPO is a negative result.** `dpo-A-b0.05-20261128-0427-87dfca7` and its GGUF
(`models/export/export-20261128-0747-87dfca7/`) are kept for the record and must not be served.

Run: `notebooks/07_sft_dpo_colab.ipynb` on a Colab A100, code `87dfca7`. Outputs are in
`gs://scriptcue-ac215/runs/m4-20261127/`: `verdict.json` (its `shipped` block), `dpo_failure.json` and
`dpo_failure/`.

Reproduce: open notebook 07 with `GIT_REF = "87dfca7"`, `RUN_TAG = "m4-20261127"`, `SHIP = "sft"`.
Finished steps are skipped.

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
