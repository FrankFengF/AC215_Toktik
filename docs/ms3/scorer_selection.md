# MS3 scorer selection: why TF-IDF + MiniLM ridge

Owner: Kaiyuan. Status: draft for review (2026-11-11). Decisions: `docs/decisions.md` 2026-11-03.
Full entries: `docs/experiments.md` §1–§3 and §6–§9.

## Summary

- **Selected:** v1's TF-IDF features plus frozen `all-MiniLM-L6-v2` embeddings, fed to one
  multi-output ridge over the three `creator_resid` log-rates. The three predictions are composed into
  one score with weights 0.2 / 0.3 / 0.5 (likes / comments / shares).
- **Rule:** maximise random-pair accuracy (`rand_pair`) on that score, subject to within-creator
  accuracy (`wc_pair`) staying above chance.
- **Result (val / test):** `rand_pair` 0.626 / 0.612, `wc_pair` 0.520 / 0.602 (test 95% CI
  [0.523, 0.650]).
- **Why not BERT:** in three rounds of experiments, dense encoders ordered videos across creators
  but not within one. Fine-tuned DistilBERT has the highest `rand_pair` (0.633 / 0.632) but fails the
  `wc_pair` floor.
- **Against v1:** about +0.01 `rand_pair`, which is inside the intervals. The rule picks this model;
  we do not claim it is significantly better than v1.

**Terms.** Data: 8,919 videos with a transcript of at least 15 words, split 7,270 / 810 / 839 into
train / val / test with **no creator in two splits**. `wc_pair` is the share of same-creator pairs
that the model orders correctly. `rand_pair` is the same over all pairs, 99.9% of which cross
creators. `~` marks a value inside the null band, the range a model with no signal reaches.
Sections 1–2 report the mean of three per-metric `wc_pair` values; sections 3–5 report the composite
score. The two are not comparable: v1 is 0.576 on the first and 0.602 on the second.

## 1. Starting point: v1, TF-IDF + ridge

TF-IDF (1–2 grams) feeds one multi-output ridge over the three `creator_resid` log-rates. Test
`wc_pair` is 0.535 ~ / 0.593 / 0.600 (likes / comments / shares), mean 0.576. Metadata alone is at
chance within creator, and a permutation test puts the null at 0.500 (`docs/experiments.md` §1,
§3). Within-creator accuracy was the primary metric then, because creator identity explains about
65% of the outcome variance.

The question for MS3: can a pretrained encoder beat a bag of words?

## 2. BERT encoders: three negative results

### 2.1 Vanilla fine-tuned DistilBERT: the two metric families move apart

DistilBERT with three regression heads, MSE loss and default settings (3 epochs, lr 2e-5;
`docs/experiments.md` §2). Difference from TF-IDF with the same target, on test:

| | likes | comments | shares |
|---|---|---|---|
| between-creator pairwise accuracy | +0.019 | +0.027 | +0.021 |
| within-creator pairwise accuracy | −0.056 | −0.024 | −0.074 |

All 9 between-creator cells (ρ, pairwise accuracy, AUC) improve and all 6 within-creator cells get
worse, on val and on test. Every DistilBERT within-creator interval covers 0.5. Under a pooled MSE
loss, recognising the type of account buys most of the error reduction, and a high-capacity encoder
learns to do exactly that.

### 2.2 Sweep: not the hyperparameters, not the loss

We ran 14 configurations on an A100 (`docs/experiments.md` §6): loss ∈ {MSE, pairwise RankNet,
both}, lr ∈ {5e-6, 2e-5, 5e-5}, with and without freezing the lower layers, each on two targets. Under RankNet the two targets
produce the same run, because the creator mean cancels in a within-creator difference. Those
duplicate runs give free replicates and a **noise floor of about 0.013**.

| | `wc_pair` (mean of 3) | between-creator ρ |
|---|---|---|
| v1, TF-IDF + ridge | **0.571** | 0.328 |
| DistilBERT, MSE (4 runs) | 0.510 | 0.336 |
| DistilBERT, MSE + pairwise (2) | 0.505 | 0.224 |
| DistilBERT, pairwise (8) | 0.494 | 0.172 |

All 14 runs fall within 0.482–0.516, or 2.7 noise units, so no configuration beats another. All sit
about 0.06 below v1, or 4.8 noise units. The ranking loss, built specifically for within-creator
order, does worst on both axes. **Neither the hyperparameters nor the loss is the problem.**

### 2.3 Frozen encoders: the problem is the representation

Frozen features into ridge, using v1's protocol, on test (`docs/experiments.md` §7). The null band
is [0.453, 0.543].

| features | `wc_pair` raw / resid | between-creator ρ |
|---|---|---|
| TF-IDF | **0.592 / 0.579** | 0.27–0.30 |
| TF-IDF compressed to 384 dims (SVD) | 0.522 ~ / 0.518 ~ | 0.27–0.29 |
| MiniLM | 0.528 ~ / 0.534 ~ | 0.33–0.35 |
| DistilBERT | 0.507 ~ / 0.514 ~ | 0.33 |

The encoders stay at chance with no fine-tuning at all. TF-IDF compressed to 384 dense dimensions
fails the same way, so the problem is not specific to BERT. Dense features carry more
between-creator signal than TF-IDF and no within-creator signal. Trained heads on frozen MiniLM
(5 seeds) do not change this. MLP/MSE reaches 0.543 ± 0.014, the edge of the band. RankNet,
ListNet, InfoNCE and within-creator soft Spearman all score 0.48–0.50. One plausible reading, not
tested: v1's within-creator decisions rest on function words (register; attribution in
`docs/experiments.md` §11), which semantic encoders are built to ignore.

## 3. One label: the composite

The app serves one score, so we evaluate on one label:
`composite = 0.2·pct(likes) + 0.3·pct(comments) + 0.5·pct(shares)`, where `pct` is the train
percentile. Percentiles are used because the sd of shares is about three times that of likes, so
raw log-rates would let shares dominate. The obvious next step is to train on this label directly.
We tested that (`docs/experiments.md` §8): training three labels and composing them beat direct training in **8
of 8** paired configurations (+0.007 to +0.032 test `wc_pair`), under both percentile and z-scored
labels. **We train three labels and report one.**

## 4. Changing the selection metric

### 4.1 At inference the creator is unknown

The scorer sees only a script. It gets no creator id and no follower count, and the brand behind a
brief is not one of the training creators. The score is used in three places:

1. ranking the candidates of one brief, which happens within one context;
2. the score and per-metric percentiles shown to the user, which are positions among training
   predictions from hundreds of creators;
3. the M3.4 evaluator, which averages each system's score over 80 briefs.

Uses 2 and 3 compare scripts across contexts. A model that can only order videos inside one
creator's catalogue is useless for them. What we need is the ability to order text from creators
the model has never seen, and that is what `rand_pair` on a creator-disjoint split measures.

### 4.2 `wc_pair` cannot be measured here; `rand_pair` can

| | `wc_pair` | `rand_pair` |
|---|---|---|
| pairs, val / test | 320 / 462 | 327,645 / 351,541 |
| null band upper edge, val / test | 0.569 / 0.564 | 0.522 / 0.522 |
| models clearing it on val | **none** | every text model |
| val vs test | the two splits rank models differently | agree within ~0.02; seed sd ~0.005 |

v1's test `wc_pair` of 0.602 rests on three creators who own 40% of the pairs. Without them it is
0.554 ~, and counting each creator once gives 0.475.

### 4.3 `rand_pair` alone rewards recognising the account

60% of the composite's variance lies between creators, and 99.9% of random pairs cross creators. A
model that only recognises "big-account style" therefore scores well on `rand_pair`. That is what
DistilBERT did in 2.1. Inside one brief the account is fixed, so such a model ranks nothing. We keep
`wc_pair` as a **floor**, as evidence that the model reads the script itself.

### 4.4 The rule

> **Maximise `rand_pair` on the composite, subject to `wc_pair` above chance.**

In practice this means `wc_pair` ≥ 0.5 on both val and test, and a test creator-bootstrap 95%
interval that excludes 0.5.

### 4.5 Why the floor uses test

Val alone cannot apply the floor:

- If the val interval must exclude 0.5, nothing passes, v1 included.
- If only the val point estimate must be at least 0.5, fine-tuned DistilBERT passes on 0.511 (with a
  standard error of about 0.03) and is selected.

Val alone therefore either selects nothing or selects on noise. Test adds a second, independent set
of creators. The cost is that test is no longer untouched for the chosen model, and here test
decided the outcome.

**The underlying cause is sample size.** The standard error of `wc_pair` is 0.029 on val and 0.034 on
test. To have an 80% chance of clearing 0.5, a model needs a true `wc_pair` of about 0.58–0.60.
The TF-IDF models' out-of-fold skill on train is about 0.55–0.56, which gives each split only a
30–55% chance of showing it.

**Val itself is not defective:**

| | val | test |
|---|---|---|
| creators with ≥ 2 videos (rows in them) | 79 (229) | 108 (309) |
| within-creator pairs | 320 | 462 |
| effective number of creators (1 / Σ pair-share²) | 19.4 | 11.5 |
| composite variance left within creators | 19% | 27% |
| median within-creator gap \|Δ composite\| | 0.095 | 0.121 |
| pairs where both videos have on-screen text | 37% | 12% |

- **No data defect.** Label spread, views and text length match test, and near-duplicate pairs are
  under 1%.
- **Val is thin and its pairs are harder.** Its 320 pairs are fewer than in 98.5% of random val-sized
  creator draws. The within-creator gaps are smaller, and below a gap of 0.2, v1 is close to a coin
  flip. The gap mix explains about a fifth of the val–test difference. The on-screen text mix explains
  none of it: reweighted to test's mix, v1 scores 0.499.
- **Test is more concentrated, not more precise.** It has more pairs, but they come from fewer
  effective creators.

We also drew 2,000 val-sized sets of train creators and scored them with out-of-fold v1 predictions.
v1's `wc_pair` spans [0.48, 0.61] across those draws. Val's 0.514 falls at the 15th percentile, and
test's 0.602 is in the top 5%. Two TF-IDF variants that differ by 0.011 are ordered correctly in only
48–57% of the draws. **Val is an ordinary draw and test a lucky one.** The limit applies to any
split of about 800 rows. The better fix, not yet done, is cross-validation over train and val
creators with a creator-weighted `wc_pair`.

## 5. Retraining the candidates under the rule

`docs/experiments.md` §9 retrained every rung on `raw` and `creator_resid`, always with three labels
composed.
Ridge α and the dense-block scale were chosen by GroupKFold on train. The MLP and fine-tuned
DistilBERT early-stop on 10% of train creators, so val stays untouched. Null bands come from 300
shuffles. Runs are logged in W&B project `scriptcue-scorer`, group `v5-two-acc-*`. The project is
team-only, so the runs are shown below: one run per trained model, plus a `summary` run that holds
the v5 comparison table and the trade-off plot.

![W&B project scriptcue-scorer: v5 runs tagged M2.9 / composite, one per model (fine-tuned DistilBERT, frozen MiniLM MLP, ...) plus the summary run](screenshots/wandb_research_runs.png)

![W&B summary run (tags M2.9, composite, summary, v5): random-pair accuracy (x) against within-creator accuracy (y) on val and test; colour = rung, circle = raw, square = creator_resid, dashed lines = null 97.5%](screenshots/wandb_research_tradeoff.png)

![W&B summary run: v5 comparison table, val / test wc_pair and rand_pair per rung and target, with seed SDs for fine-tuned DistilBERT (first 6 of 15 rows)](screenshots/wandb_research_summary_table.png)

TF-IDF + MiniLM came back because the earlier concatenation (2.3) let the standardised dense block
dominate the shared α. v4 scales that block down, with the scale chosen in CV from 0.01 / 0.03 / 0.1.
TF-IDF then keeps the within-creator signal and MiniLM adds between-creator signal. This is a
reading of the results, not a tested claim.

**Top models by val `rand_pair`** (null: `rand_pair` ≤ 0.522; `wc_pair` ≤ 0.569 val, ≤ 0.564 test):

| # | model | target | val / test `rand_pair` | val / test `wc_pair` | test `wc_pair` 95% CI | floor |
|---|---|---|---|---|---|---|
| 1 | fine-tuned DistilBERT ×3 seeds | `raw` | **0.633 / 0.632** | 0.511 / 0.527 | covers 0.5 (3/3 seeds) | ✗ |
| 2 | fine-tuned DistilBERT ×3 seeds | `creator_resid` | 0.631 / 0.623 | 0.515 / 0.554 | covers 0.5 (3/3 seeds) | ✗ |
| 3 | frozen DistilBERT → ridge | `creator_resid` | 0.627 / 0.599 | 0.558 / 0.517 | [0.457, 0.557] | ✗ |
| 4 | TF-IDF + MiniLM → ridge | `raw` | 0.627 / 0.625 | 0.514 / 0.604 | [0.525, 0.648] | ✓ |
| **5** | **TF-IDF + MiniLM → ridge** | **`creator_resid`** | **0.626 / 0.612** | **0.520 / 0.602** | **[0.523, 0.650]** | **✓ selected** |
| 6 | frozen DistilBERT → ridge | `raw` | 0.625 / 0.607 | 0.558 / 0.535 | [0.467, 0.578] | ✗ |
| 7 | TF-IDF ridge, CV α | `creator_resid` | 0.617 / 0.608 | 0.498 / 0.591 | [0.527, 0.641] | ✗ val < 0.5 |
| 8 | TF-IDF ridge, v1 as deployed | `creator_resid` | 0.615 / 0.603 | 0.514 / 0.602 | [0.518, 0.662] | ✓ |

Seven more rows (frozen MiniLM ridge and MLP, CV-α TF-IDF on `raw`, metadata) all have lower
`rand_pair`; the full table is in `docs/experiments.md` §9 and `v5_results.json`. Metadata alone reaches 0.55 `rand_pair`, so text
adds 0.05–0.08.

**Selected: row 5.** It is the first model that passes the floor. The three models above it are
DistilBERT variants that order videos across creators and not within one, which repeats section 2.
Row 4 (`raw`) ties it on val and is 0.013 higher on test `rand_pair`. We kept `creator_resid` because
it was the scorer's pinned target (`docs/decisions.md` 2026-10-18). Row 4 would be an equally
defensible choice. Against v1 (row 8), the gain is +0.011 / +0.009 `rand_pair` and +0.006 / 0.000
`wc_pair`. The model is frozen and runs on CPU.

**What this does not show.**

- Test informed the choice (4.5).
- The gap to v1 is unpaired and lies inside the intervals.
- α and the dense-block scale were chosen on the older within-creator Spearman criterion.
- DistilBERT was run with one fine-tuning recipe and three seeds.
- Neither accuracy is measured on generated scripts.

**Status:** model search for the scorer stops here. The model is implemented in `src/scorer/` as
`scorer.deploy_model: tfidf_minilm`.

## Artefacts

| what | where |
|---|---|
| experiment entries | `docs/experiments.md` §2 (vanilla), §6 (sweep), §7 (frozen), §8 (composite), §9 (selection) |
| results | `docs/ms2/scorer/bert/` (vanilla, sweep, v3), `docs/ms2/scorer/composite/v4_results.json`, `v5_results.json` |
| notebooks 02–05, `train_scorer_bert.py` | branch `research/M2.9-v2-encoder` (not merged) |
| runs | W&B project `scriptcue-scorer`, groups `v4-composite-*`, `v5-two-acc-*`; screenshots `docs/ms3/screenshots/wandb_research_*.png` |
| deployed model | `src/scorer/` (`scorer.deploy_model: tfidf_minilm`) |

The val/test diagnostics in 4.5 come from a one-off analysis on `processed/v1` and
`data/scorer/v1`; its script is not in the repo.
