# v2 sweep — noise floor and what the grid can resolve

Companion to `sweep_results.csv` (A100, 2026-10-18, 7 configurations x 2 target variants,
4 epochs each). Referenced from `docs/experiments.md` section 2b.

## The grid contains an accidental replicate

Under `--loss pairwise` the two target variants are **the same training run**. RankNet depends
only on `sign(y_i - y_j)`, and both members of a pair share a creator, so the creator mean that
`creator_resid` subtracts cancels in the difference:

```
(raw_i - c) - (raw_j - c) = raw_i - raw_j
```

The target standardisation is a positive affine map and does not change the sign either. The two
runs therefore have identical losses, identical gradients and identical seeds — any difference
between them is CUDA non-determinism, not an effect.

That gives four free replicate pairs, i.e. a direct estimate of the measurement noise:

| configuration | raw | creator_resid | abs diff (wc-pair mean) | per-metric abs diff |
|---|---|---|---|---|
| `pair_lr2e5` | 0.482 | 0.498 | 0.016 | 0.017 / 0.052 / 0.013 |
| `pair_lr5e5` | 0.491 | 0.504 | 0.013 | 0.013 / 0.026 / 0.028 |
| `pair_lr5e6` | 0.484 | 0.501 | 0.017 | 0.026 / 0.013 / 0.011 |
| `pair_frz4_lr5e5` | 0.499 | 0.495 | 0.004 | 0.003 / 0.011 / 0.021 |

**Noise floor: ~0.013 on the three-metric mean, ~0.019 on a single metric (max observed 0.052).**

## What that implies about the grid

| | value |
|---|---|
| spread across all 14 encoder runs | 0.482 – 0.516 = **0.034** |
| in noise units | **2.7** |
| best v1 (ridge) − best encoder | 0.576 − 0.516 = **0.060** |
| in noise units | **4.8** |

So: **no configuration in this grid is distinguishable from any other**, and the gap to v1 is
real. Reading a winner out of the ordering in `sweep_results.csv` would be reading noise.

## By objective

| loss | runs | wc-pair mean | marginal rho mean |
|---|---|---|---|
| v1 ridge | 2 | **0.571** | 0.328 |
| mse | 4 | 0.510 | **0.336** |
| both | 2 | 0.505 | 0.224 |
| pairwise | 8 | **0.494** | **0.172** |

The ranking objective — introduced specifically to stop the model taking the creator shortcut —
came out **worst on both axes**. It did not merely fail to help the within-creator metric; it also
halved the marginal rho, i.e. the model learned less overall.

The most likely cause is signal starvation rather than a flaw in the objective. Only 37.8% of
training rows belong to a creator with at least two videos, and `--pair-cap 50` trims further, so
the pairwise objective sees far less evidence per epoch than 7,270 pointwise rows. The cap was
introduced because the largest creator alone owns 41% of the available pairs; relaxing it trades
one bias for another.

## Caveat this analysis puts on the earlier single run

The 2026-10-18 vanilla run (MPS, 3 epochs) reported the encoder beating v1 on every
between-creator metric. The four MSE runs here average a marginal rho of 0.336 against v1's 0.328
— **a tie**. That half of the earlier finding does not replicate and should not be quoted.

The other half does: **every one of the 14 encoder runs sits at chance on the within-creator
metrics**, with no exception.
