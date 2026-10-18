"""
train_scorer.py - M2.9 engagement scorer v1 (TF-IDF + ridge)

Purpose: learn text -> the three engagement log-rates (likes / comments / shares),
         compare that against a ladder of weaker baselines, pick the best input /
         target variant on validation, and save a model that turns a script into
         one scalar score. Used downstream as the DPO pair threshold (M2.8), the
         offline eval metric (M3.4), the GRPO reward (M3.5) and the per-variant
         score in the UI (M2.13).
Inputs:  processed/<version>/videos.parquet, config/pipeline.yaml, .env
Outputs: scorer/<version>/model.joblib, metrics.json, manifest.json
Run:     uv run --project src/scorer python src/scorer/train_scorer.py --inspect
         uv run --project src/scorer python src/scorer/train_scorer.py
         SAMPLE_N=2000 uv run --project src/scorer python src/scorer/train_scorer.py

Two things this script is built to find out
  1. Is there any text signal at all? EDA found creator identity explains 46-57%
     of the variance, and our splits are creator-disjoint, so a near-zero result
     is a real possibility. Every Spearman gets a bootstrap CI, and a CI that
     straddles zero is reported as such rather than quietly shown as a number.
  2. Does the signal survive losing the caption? Training rows have a caption;
     a GENERATED script does not. If the `no_caption` variant collapses, this
     model is not a valid reward over generated scripts, and we need to know
     that now rather than halfway through MS3.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# so `shared` and `scorer` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scorer.normalize import PercentileNormalizer
from shared.config import data_version, load_config, sample_n
from shared.io_utils import data_path, read_parquet, write_joblib, write_json
from shared.manifest import build_manifest, write_manifest

INPUT_FILE = "videos.parquet"
MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
SEED = 42

# Columns produced by preprocess.py that this stage depends on. Checked up front
# so a rename upstream fails on row 1 with a readable message instead of a
# KeyError forty minutes into a run.
REQUIRED_COLUMNS = ["text", "split", "creator", "views", "duration_s"]


# ---- 1. load and validate ---------------------------------------------------
def check_columns(df, targets, metrics):
    """Fail loudly, naming what is missing and what the file actually has."""
    needed = REQUIRED_COLUMNS + [f"{m}_log_rate" for m in targets]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(
            f"processed parquet is missing {missing}. "
            f"Columns present: {sorted(df.columns)}"
        )
    # Raw counts share their name with the metric (preprocess parse_raw writes
    # df[name] = count). Without them we simply skip the `eb` target variant.
    return [m for m in metrics if m in df.columns]


def take_sample(df, n):
    """SAMPLE_N support (CLAUDE.md), stratified so no split is emptied."""
    if n is None or n >= len(df):
        return df
    frac = n / len(df)
    # a plain loop, not groupby.apply: pandas 3 drops the `split` column there
    out = pd.concat(
        [g.sample(max(1, int(len(g) * frac)), random_state=SEED)
         for _, g in df.groupby("split")],
        ignore_index=True,
    )
    print(f"[scorer] SAMPLE_N={n} -> {len(out):,} rows")
    return out


def inspect(df, targets):
    """Print the real schema; run this before trusting a training run."""
    print("\n=== columns ===")
    for c in df.columns:
        print(f"  {c:24s} {df[c].dtype!s:12s} non-null={df[c].notna().sum():,}")
    print("\n=== splits ===")
    print(df["split"].value_counts().to_string())
    rate_cols = [f"{m}_log_rate" for m in targets if f"{m}_log_rate" in df.columns]
    if rate_cols:
        print("\n=== targets ===")
        print(df[rate_cols].describe().to_string())
    print(f"\nhas_transcript: {df['has_transcript'].mean():.1%}"
          if "has_transcript" in df else "")


# ---- 2. input text variants -------------------------------------------------
# preprocess builds `text` as "\n".join of the segments that are non-empty:
#     [CAPTION] ...\n[HASHTAGS] ...\n[ON-SCREEN] ...\n[TRANSCRIPT] ...
def strip_caption(text):
    """Drop the [CAPTION] line, keep every other segment.

    Works off the segment markers rather than line position, so it still behaves
    if preprocess reorders segments or a video has no caption at all.
    """
    if not isinstance(text, str) or "[CAPTION]" not in text:
        return text if isinstance(text, str) else ""
    kept = [ln for ln in text.split("\n") if not ln.startswith("[CAPTION]")]
    return "\n".join(kept).strip()


def build_text(df, variant):
    if variant == "full":
        return df["text"].fillna("")
    if variant == "no_caption":
        return df["text"].fillna("").map(strip_caption)
    raise ValueError(f"unknown text variant: {variant!r}")


def drop_unservable_rows(df, require_transcript, min_words):
    """Keep only rows whose caption-free text is substantive enough to score.

    Why this filter exists. preprocess builds `text` from caption + hashtags +
    on-screen text + transcript, but only 23.9% of videos have on-screen text
    and only 29.9% have a transcript -- for most rows the caption IS the text.
    Strip it, as we must to match a generated script, and the median row drops
    to 2 words; 55.7% of rows keep 3 or fewer.

    Those rows cannot be scored from their text, and leaving them in measures a
    population we will never serve: a generated Script always has a hook, a
    voiceover, on-screen text and hashtags. Training and evaluating on the
    text-bearing rows instead raises within-creator pairwise accuracy on shares
    from 0.529 to 0.595 (docs/experiments.md).

    Trade-off, stated for the report: this is the same "keep only rows with real
    text" move the team rejected on 2026-10-13 for the dataset as a whole, and
    for the same reason it costs rows. It is justified HERE and not there
    because the reward model's job is scoring generated scripts, not
    representing TikTok.
    """
    keep = pd.Series(True, index=df.index)
    applied = []
    if require_transcript:
        if "has_transcript" not in df.columns:
            raise KeyError("require_transcript is set but has_transcript is missing")
        keep &= df["has_transcript"].astype(bool)
        applied.append("has_transcript")
    if min_words > 0:
        words = df["text"].fillna("").map(strip_caption).str.split().str.len().fillna(0)
        keep &= words >= min_words
        applied.append(f">= {min_words} caption-free words")
    if not applied:
        return df
    print(f"[scorer] servable-text filter ({', '.join(applied)}): "
          f"{len(df):,} -> {int(keep.sum()):,} rows ({keep.mean():.1%} kept)")
    return df[keep].reset_index(drop=True)


# ---- 3. metadata features (the rung between "mean" and "TF-IDF") ------------
# Deliberately excludes views: it correlates with every rate but is unknown at
# generation time, so using it would inflate the offline number and buy nothing.
META_FEATURES = ["duration_s", "n_words", "n_hashtags", "has_transcript", "is_marketing"]


def build_metadata(df, text):
    cols = {
        "duration_s": df["duration_s"].astype(float).to_numpy(),
        "n_words": text.str.split().str.len().fillna(0).astype(float).to_numpy(),
        "n_hashtags": text.str.count("#").fillna(0).astype(float).to_numpy(),
    }
    for flag in ("has_transcript", "is_marketing"):
        cols[flag] = (df[flag].astype(float).to_numpy() if flag in df
                      else np.zeros(len(df)))
    return np.column_stack([cols[k] for k in META_FEATURES])


# ---- 4. training-target variants -------------------------------------------
# Plan 3.4 layers 2 and 3 strip real confounders, but each may also strip real
# text signal (a creator who consistently writes good hooks IS text signal).
# So they are offered as alternative TRAINING targets and chosen on validation
# rather than imposed. Every transform is fitted on train only.
def fit_target(variant, metric, train, cfg_eng):
    raw = train[f"{metric}_log_rate"].to_numpy(dtype=float)
    t = {"variant": variant, "metric": metric, "global_mean": float(raw.mean())}

    if variant == "eb":
        # (count + alpha) / (views + beta), alpha = global mean rate * beta.
        # beta = prior_beta views worth of prior, so a 1000-view video is pulled
        # halfway to the global rate and a 1M-view video is barely moved. This
        # restores the shrinkage that plan 3.4 specified and the shipped
        # log10((count+1)/views) dropped.
        beta = float(cfg_eng["prior_beta"])
        t["beta"] = beta
        t["alpha"] = float(train[metric].sum() / train["views"].sum() * beta)

    elif variant == "creator_resid":
        grp = train.groupby("creator")[f"{metric}_log_rate"]
        n_min = int(cfg_eng["min_creator_videos"])
        t["creator_means"] = grp.mean()[grp.size() >= n_min].astype(float).to_dict()

    elif variant != "raw":
        raise ValueError(f"unknown target variant: {variant!r}")
    return t


def apply_target(t, df):
    raw = df[f"{t['metric']}_log_rate"].to_numpy(dtype=float)
    v = t["variant"]
    if v == "raw":
        return raw
    if v == "eb":
        return np.log10((df[t["metric"]].to_numpy(dtype=float) + t["alpha"])
                        / (df["views"].to_numpy(dtype=float) + t["beta"]))
    if v == "creator_resid":
        # train/val/test are creator-disjoint, so every val/test creator falls
        # back to the global mean. That is a constant shift and leaves the
        # ranking untouched -- this variant changes what we TRAIN on, and the
        # matching evaluation is the within-creator Spearman below.
        means = df["creator"].map(t["creator_means"]).fillna(t["global_mean"])
        return raw - means.to_numpy(dtype=float)
    raise ValueError(v)


def eb_diagnostic(df, tr, targets, cfg_eng):
    """Quantify how much the Empirical-Bayes prior actually moves the target.

    The plan specifies a smoothed rate (count + alpha)/(views + beta) with
    beta = 1000, i.e. the prior carries "1000 views worth of evidence". That is
    a sensible default for a corpus whose videos get thousands of views. This
    corpus does not: the median analysed video has ~15 million. The prior weight
    on a row is beta/(views + beta), so it is worth checking what that number
    actually is before treating `eb` as a meaningful alternative.
    """
    beta = float(cfg_eng["prior_beta"])
    print("\n=== EB diagnostic: does the prior move anything? ===")
    print(f"target: log10((count + alpha)/(views + beta)),  beta = {beta:.0f}")
    print("prior weight on a row = beta / (views + beta)\n")
    w = beta / (df["views"] + beta)
    for q in (0.01, 0.10, 0.50, 0.90, 0.99):
        print(f"  weight q{q:<5} {w.quantile(q):.3e}  ({w.quantile(q) * 100:.4f}%)")
    print(f"  rows with weight > 1%   : {(w > 0.01).sum():,} / {len(df):,} "
          f"({(w > 0.01).mean():.3%})")

    print("\n  per metric, eb vs raw on the same rows:")
    for m in targets:
        alpha = float(tr[m].sum() / tr["views"].sum() * beta)
        raw = np.log10((df[m] + 1) / df["views"])
        eb = np.log10((df[m] + alpha) / (df["views"] + beta))
        rho = stats.spearmanr(raw, eb).statistic
        print(f"    {m:9s} alpha={alpha:8.2f}  |eb-raw| median={np.median(np.abs(eb - raw)):.5f}"
              f"  sd(raw)={raw.std():.4f}  Spearman(raw, eb)={rho:.6f}")
    print("\n  A Spearman of ~1.000 between the two targets means they induce the same")
    print("  ordering, so `eb` cannot change a rank-based result.")
    print("  See docs/ms2/scorer/README_zh.md section 4.")


# ---- 5. metrics -------------------------------------------------------------
# Spearman is the headline, not AUC: every consumer needs an ORDERING, and rank
# correlation measures that without discarding the middle 40% of the data the
# way a high/low split does. AUC is still reported so the plan's completion
# criterion ("test AUC clearly above 0.5") stays checkable.
def spearman(y, p):
    if len(y) < 3 or np.std(p) == 0 or np.std(y) == 0:
        return 0.0
    rho = stats.spearmanr(y, p).statistic
    return 0.0 if np.isnan(rho) else float(rho)


def bootstrap_ci(y, p, n):
    """Percentile bootstrap 95% CI. A rho of 0.05 and one of 0.20 lead to very
    different decisions, and on ~3.4k test rows they are only a few standard
    errors apart, so the interval is not optional."""
    rng = np.random.default_rng(SEED)
    if len(y) < 3:
        return (0.0, 0.0)
    draws = [spearman(y[i], p[i]) for i in
             (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def binarized_auc(y, p, hi_q, lo_q):
    """AUC after keeping only the top and bottom tails of y (plan 3.4 layer 4)."""
    hi, lo = np.quantile(y, hi_q), np.quantile(y, lo_q)
    keep = (y >= hi) | (y <= lo)
    if keep.sum() < 10:
        return None
    label = (y[keep] >= hi).astype(int)
    if label.min() == label.max():
        return None
    return float(roc_auc_score(label, p[keep]))


def within_creator_spearman(y, p, creator, min_videos):
    """Spearman after ranking inside each creator's own videos.

    The cleanest available answer to "does the text itself carry signal":
    creator-disjoint splits stop the model memorising creators, but a plain
    Spearman still rewards learning which TOPICS large accounts post about.
    Ranking within one creator removes that channel entirely.

    Ranks are pooled rather than averaging per-creator rho, because a rho over
    three points is almost pure noise.
    """
    f = pd.DataFrame({"y": y, "p": p, "c": creator.to_numpy()})
    f = f[f.groupby("c")["y"].transform("size") >= min_videos]
    if f.empty:
        return 0.0, 0
    # (rank - 0.5) / n, NOT pandas' rank(pct=True) which is rank / n.
    # With rank / n a fully tied group (e.g. a constant prediction) maps to
    # (n+1)/(2n), which still VARIES with group size -- so "predict a constant"
    # silently becomes "predict how many videos this creator posted", and that
    # correlates with engagement. The -0.5 centres ties on exactly 0.5 for every
    # group size, so a constant prediction scores 0 as it must.
    def centred_rank(col):
        g = f.groupby("c")[col]
        return ((g.rank(method="average") - 0.5) / g.transform("size")).to_numpy()

    return spearman(centred_rank("y"), centred_rank("p")), int(f["c"].nunique())


def pairwise_accuracy(y, p, n_pairs, creator=None, min_gap=0.0):
    """Share of held-out pairs the model orders correctly (TF requirement).

    Asked for by the TF alongside Spearman, and the metric that maps most
    directly onto what the scorer is for: M2.8 builds DPO pairs by comparing two
    candidates, so "how often is that comparison right" IS the downstream
    question. 0.5 is coin-flipping.

    With `creator` given, both members come from the SAME creator. That is the
    honest version -- across creators the model can win simply by recognising
    which accounts post what -- but it is also far thinner than it looks: in
    test only 48 creators have >= 3 videos, giving a few hundred DISTINCT pairs.

    NOTE a pair needs only 2 videos, while within_creator_spearman needs
    `min_creator_videos` (3) for a rank correlation to mean anything. The two
    "within creator" numbers therefore run on slightly different row subsets
    (548 pairs here vs 48 creators / 207 rows there) and are not strictly
    comparable to each other -- only to their own 0.500 / 0.000 baselines.
    So within-creator pairs are ENUMERATED exhaustively rather than sampled, and
    the returned count is the real number of independent comparisons, not a
    sampling budget. Sampling 20k times from 480 distinct pairs would have
    reported a precision we do not have.

    Returns (accuracy, n_distinct_pairs, ci_low, ci_high). The interval is a
    bootstrap over CREATORS, not over pairs: pairs inside one creator share
    videos and are not independent.
    """
    rng = np.random.default_rng(SEED)

    def acc_of(i, j):
        dy, dp = y[i] - y[j], p[i] - p[j]
        keep = np.abs(dy) > min_gap
        if keep.sum() == 0:
            return None, 0
        dy, dp = dy[keep], dp[keep]
        correct = (np.sign(dy) == np.sign(dp)).astype(float)
        correct[dp == 0] = 0.5          # tied prediction gets half credit, as in AUC
        return float(correct.mean()), int(keep.sum())

    if creator is None:
        # Across creators there are ~n^2/2 pairs, far too many to enumerate, and
        # they ARE effectively independent, so sampling is fine here.
        i = rng.integers(0, len(y), n_pairs)
        j = rng.integers(0, len(y), n_pairs)
        a, n = acc_of(i, j)
        return a, n, None, None

    # ---- within creator: enumerate every distinct pair -----------------------
    by_creator = {}
    for idx, c in enumerate(creator.to_numpy()):
        by_creator.setdefault(c, []).append(idx)
    groups = [np.array(v) for v in by_creator.values() if len(v) >= 2]
    if not groups:
        return None, 0, None, None

    per_group = []
    for g in groups:
        ii, jj = np.triu_indices(len(g), k=1)
        per_group.append((g[ii], g[jj]))
    all_i = np.concatenate([a for a, _ in per_group])
    all_j = np.concatenate([b for _, b in per_group])
    a, n = acc_of(all_i, all_j)
    if a is None:
        return None, 0, None, None

    # bootstrap over creators -- resample whole creators, not individual pairs
    draws = []
    for _ in range(300):
        pick = rng.integers(0, len(per_group), len(per_group))
        bi = np.concatenate([per_group[k][0] for k in pick])
        bj = np.concatenate([per_group[k][1] for k in pick])
        v, _ = acc_of(bi, bj)
        if v is not None:
            draws.append(v)
    lo, hi = (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))) \
        if draws else (None, None)
    return a, n, lo, hi


def evaluate(y, p, creator, cfg_eng, n_boot, n_pairs=20_000):
    rho = spearman(y, p)
    wc, n_creators = within_creator_spearman(y, p, creator,
                                             int(cfg_eng["min_creator_videos"]))
    auc = binarized_auc(y, p, cfg_eng["high_quantile"], cfg_eng["low_quantile"])
    pa, n_pa, _, _ = pairwise_accuracy(y, p, n_pairs)
    pa_wc, n_pa_wc, wc_lo, wc_hi = pairwise_accuracy(y, p, n_pairs, creator=creator)
    out = {"spearman": round(rho, 4),
           "pairwise_accuracy": round(pa, 4) if pa is not None else None,
           "pairwise_accuracy_within_creator": round(pa_wc, 4) if pa_wc is not None else None,
           "pairwise_n": n_pa,
           "pairwise_n_within_creator": n_pa_wc,
           "pairwise_within_creator_ci95": ([round(wc_lo, 4), round(wc_hi, 4)]
                                            if wc_lo is not None else None),
           # the interval straddling 0.5 means this model cannot order two of
           # that creator's own videos any better than a coin flip
           "pairwise_within_creator_significant": (
               bool(wc_lo is not None and (wc_lo > 0.5 or wc_hi < 0.5))),
           "auc_top_vs_bottom": round(auc, 4) if auc is not None else None,
           "within_creator_spearman": round(wc, 4),
           "within_creator_n_creators": n_creators,
           "n": len(y)}
    if n_boot:
        lo, hi = bootstrap_ci(y, p, n_boot)
        out["spearman_ci95"] = [round(lo, 4), round(hi, 4)]
        # Made an explicit field: a CI straddling zero is the signal to stop and
        # talk to the TF, and that should not depend on a reader eyeballing it.
        out["significant"] = bool(lo > 0 or hi < 0)
    return out


# ---- 6. the model ladder ----------------------------------------------------
# A lone TF-IDF number is uninterpretable. "rho = 0.18" only means something next
# to "the mean gets 0.00" and "duration + length alone get 0.07". The ladder is
# what turns a number into the sentence the MS2 report needs.
def make_vectorizer(sc):
    return TfidfVectorizer(
        ngram_range=tuple(sc["tfidf_ngram_range"]),
        max_features=sc["tfidf_max_features"],
        min_df=sc["tfidf_min_df"],
        max_df=sc["tfidf_max_df"],
        sublinear_tf=True,      # damp runaway term counts in long transcripts
        strip_accents="unicode",
        lowercase=True,
    )


def fit_tfidf(text, Y, sc, alpha):
    """TF-IDF + multi-output ridge.

    One Ridge over an (n, 3) target is mathematically identical to three
    independent ridges sharing a design matrix; it is one call purely so there
    is one object to serialise. Real multi-task sharing needs a shared neural
    encoder, which is the v2 experiment.
    """
    vec = make_vectorizer(sc)
    X = vec.fit_transform(text)
    ridge = Ridge(alpha=alpha, solver="sparse_cg", random_state=SEED)
    ridge.fit(X, Y)
    return vec, ridge, X.shape[1]


# ---- 6b. choosing ridge alpha by grouped cross-validation -------------------
# With p/n ~ 3 the ridge penalty is what makes the fit defined at all, so the
# result is sensitive to alpha and sklearn's default of 1.0 is not a choice.
# Alpha is picked on the TRAINING split only, with folds grouped by creator:
#   - grouped, because creator identity explains ~65% of the outcome variance;
#     row-wise folds would reward an alpha that memorises creator vocabulary.
#   - train only, so val stays untouched for choosing the target variant and
#     test stays untouched for the report.
def make_cv_folds(text, creators, sc):
    """Vectorise each fold once; the alpha grid and target variants reuse it.

    The vectoriser is refitted inside every fold so IDF weights and the
    vocabulary never see the held-out creators. Returns [] when there are too
    few creators to fold (tiny SAMPLE_N runs), which means "no CV".
    """
    n_splits = min(int(sc.get("cv_folds", 0)), creators.nunique())
    if n_splits < 2:
        return []
    folds = []
    for tr_idx, va_idx in GroupKFold(n_splits=n_splits).split(text, groups=creators):
        vec = make_vectorizer(sc)
        X_tr = vec.fit_transform(text.iloc[tr_idx])
        X_va = vec.transform(text.iloc[va_idx])
        folds.append((X_tr, X_va, tr_idx, va_idx))
    return folds


def select_alpha(folds, Y, y_eval, creators, grid, min_videos):
    """Return (best alpha, {alpha: within-creator Spearman of out-of-fold preds}).

    Y         the training target of this variant (what the ridge is fitted on)
    y_eval    the raw log-rates, (n, n_metrics): every variant is SCORED against
              real engagement, same as in main(), so variants stay comparable.
    creators  creator per training row

    Criterion = within-creator Spearman, averaged over metrics -- the same
    estimand the report leads with. Overall Spearman was tried first and is the
    wrong criterion: it still rewards between-creator topic signal, and on v1 it
    picked alpha=10, which raised overall rho but lowered every within-creator
    number on test (docs/decisions.md 2026-10-18).

    Out-of-fold predictions are pooled before scoring. That is valid here
    because folds are grouped: all of a creator's videos sit in one fold, so
    every within-creator comparison is between predictions of the same model.
    Pooling lets all ~330 train creators with >= min_videos count, against 34
    on val. Ties go to the larger alpha (more shrinkage, safer at p > n).
    """
    cv = {}
    for alpha in grid:
        oof = np.zeros_like(Y, dtype=float)
        for X_tr, X_va, tr_idx, va_idx in folds:
            ridge = Ridge(alpha=alpha, solver="sparse_cg", random_state=SEED)
            oof[va_idx] = ridge.fit(X_tr, Y[tr_idx]).predict(X_va)
        cv[float(alpha)] = float(np.mean(
            [within_creator_spearman(y_eval[:, i], oof[:, i], creators, min_videos)[0]
             for i in range(Y.shape[1])]))
    best = max(sorted(cv, reverse=True), key=lambda a: cv[a])
    return best, cv


# ---- 7. main ----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Train the M2.9 engagement scorer")
    ap.add_argument("--inspect", action="store_true",
                    help="print the parquet schema and exit")
    ap.add_argument("--no-bootstrap", action="store_true",
                    help="skip confidence intervals (faster smoke runs)")
    ap.add_argument("--eb-diagnostic", action="store_true",
                    help="show how little the Empirical-Bayes prior moves the target, and exit")
    args = ap.parse_args()

    cfg = load_config()
    version = data_version(cfg)
    eng, sc = cfg["engagement"], cfg["scorer"]
    targets = list(eng["targets"])

    in_dir = data_path("processed", version)
    df = read_parquet(f"{in_dir}/{INPUT_FILE}")
    print(f"[scorer] read {len(df):,} rows from {in_dir}")

    if args.inspect:
        inspect(df, targets)
        return

    have_counts = check_columns(df, targets, list(eng["metrics"].keys()))

    if args.eb_diagnostic:
        d = drop_unservable_rows(df, bool(sc.get("require_transcript", False)),
                                 int(sc.get("min_servable_words", 0)))
        eb_diagnostic(d, d[d["split"] == "train"], targets, eng)
        return

    df = take_sample(df, sample_n())
    df = drop_unservable_rows(df, bool(sc.get("require_transcript", False)),
                              int(sc.get("min_servable_words", 0)))

    tr = df[df["split"] == "train"].reset_index(drop=True)
    parts = {"val": df[df["split"] == "val"].reset_index(drop=True),
             "test": df[df["split"] == "test"].reset_index(drop=True)}
    print(f"[scorer] train={len(tr):,} val={len(parts['val']):,} test={len(parts['test']):,}")
    for name, p in [("train", tr), *parts.items()]:
        if len(p) == 0:
            raise ValueError(f"split {name!r} is empty -- check the split column")

    # Everything is SCORED against the raw log-rate, whatever we trained on:
    # what we ultimately care about is ranking real engagement.
    y_true = {s: {m: p[f"{m}_log_rate"].to_numpy(dtype=float) for m in targets}
              for s, p in parts.items()}
    creators = {s: p["creator"] for s, p in parts.items()}
    n_boot = 0 if args.no_bootstrap else int(sc["bootstrap_n"])

    variants = [v for v in sc["target_variants"]
                if v != "eb" or all(m in have_counts for m in targets)]
    if "eb" not in variants and "eb" in sc["target_variants"]:
        print("[scorer] raw count columns incomplete -> skipping target variant 'eb'")

    results, fitted = {}, {}

    def record(key, split_name, metric, pred):
        ev = evaluate(y_true[split_name][metric], pred, creators[split_name], eng, n_boot)
        results.setdefault(key, {}).setdefault(split_name, {})[metric] = ev

    # rung 0 -- predict the training mean. Spearman is 0 by construction; this
    # is the floor every other row has to clear.
    for m in targets:
        mu = float(tr[f"{m}_log_rate"].mean())
        for s, p in parts.items():
            record("mean", s, m, np.full(len(p), mu))
    print("[scorer] rung 0 (mean) done")

    y_eval_train = np.column_stack([tr[f"{m}_log_rate"].to_numpy(dtype=float)
                                    for m in targets])
    alpha_grid = list(sc.get("ridge_alpha_grid") or [])

    for tv in sc["text_variants"]:
        text = {"train": build_text(tr, tv)}
        meta = {"train": build_metadata(tr, text["train"])}
        for s, p in parts.items():
            text[s] = build_text(p, tv)
            meta[s] = build_metadata(p, text[s])
        # folds depend on the text only, so build them once per text variant
        folds = make_cv_folds(text["train"], tr["creator"], sc) if alpha_grid else []
        if alpha_grid and not folds:
            print(f"[scorer] too few creators for CV -> ridge_alpha={sc['ridge_alpha']}")

        for tgt in variants:
            transforms = {m: fit_target(tgt, m, tr, eng) for m in targets}
            Y = np.column_stack([apply_target(transforms[m], tr) for m in targets])

            # rung 1 -- metadata only: is the signal merely length and format?
            md = make_pipeline(StandardScaler(), Ridge(alpha=sc["ridge_alpha"]))
            md.fit(meta["train"], Y)
            for s in parts:
                P = md.predict(meta[s])
                for i, m in enumerate(targets):
                    record(f"metadata|{tv}|{tgt}", s, m, P[:, i])

            # rung 2 -- TF-IDF + ridge, alpha from grouped CV on train
            key = f"tfidf|{tv}|{tgt}"
            if folds:
                alpha, cv = select_alpha(folds, Y, y_eval_train, tr["creator"], alpha_grid,
                                         int(eng["min_creator_videos"]))
            else:
                alpha, cv = float(sc["ridge_alpha"]), {}
            vec, ridge, n_feat = fit_tfidf(text["train"], Y, sc, alpha)
            results.setdefault(key, {}).update(
                {"n_features": n_feat, "ridge_alpha": alpha,
                 # json keys must be strings
                 "cv_spearman_by_alpha": {str(a): round(v, 4) for a, v in cv.items()}})
            for s in parts:
                P = ridge.predict(vec.transform(text[s]))
                for i, m in enumerate(targets):
                    record(key, s, m, P[:, i])
            fitted[(tv, tgt)] = (vec, ridge)
            print(f"[scorer] {key:34s} features={n_feat:,}  alpha={alpha:g}")

    # ---- selection, on VALIDATION only --------------------------------------
    # Test numbers are computed for every cell so the report can show the whole
    # matrix, but they never choose -- otherwise the headline is quietly
    # optimistic. Within-creator rho is the criterion because it is the variant
    # that cannot be inflated by learning which topics big accounts post about.
    def val_score(key):
        """Mean within-creator PAIRWISE ACCURACY across the three metrics, on val.

        Pairwise accuracy rather than rho: it is the metric the TF asked for, it
        is what M2.8 actually does with this model (compare two candidates), and
        being bounded and averaged over 20k sampled pairs it is far steadier on
        a small validation split than a rank correlation over ~1.2k rows.

        Within-creator rather than overall: across creators a model can win just
        by recognising which accounts post what, and that channel does not exist
        at generation time.
        """
        cell = results[key]["val"]
        vals = [cell[m]["pairwise_accuracy_within_creator"] for m in targets]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else 0.0

    # Only servable variants are eligible for the saved model: training on text
    # with a caption and serving on text without one is a train/serve skew, and
    # the caption-vocabulary weights would simply never fire at inference. The
    # `full` rows stay in the table as a ceiling estimate.
    deployable = sc.get("deploy_text_variant")
    eligible = [k for k in results if k.startswith("tfidf|")
                and (deployable is None or k.split("|")[1] == deployable)]
    if not eligible:
        raise ValueError(f"deploy_text_variant={deployable!r} matched no trained variant")
    val_best = max(eligible, key=val_score)

    # The deployed target variant is a recorded decision, not a val argmax, when
    # deploy_target_variant is set. On v1 the three target variants are
    # statistically indistinguishable on val (34 creators, within-creator CIs
    # all overlapping), so maximising val would pick on noise. We pin
    # creator_resid because creator confounding is the main threat to this
    # model (docs/decisions.md 2026-10-18). val_best is still reported.
    pinned = sc.get("deploy_target_variant")
    if pinned:
        best = f"tfidf|{deployable}|{pinned}"
        if best not in eligible:
            raise ValueError(f"deploy_target_variant={pinned!r} was not trained "
                             f"(eligible: {eligible})")
    else:
        best = val_best
    _, best_tv, best_tgt = best.split("|")
    ceiling = max((k for k in results if k.startswith("tfidf|")), key=val_score)
    print(f"\n[scorer] selected {best} (val within-creator pair-acc={val_score(best):.4f}"
          f"{', pinned by config' if pinned else ''})")
    if val_best != best:
        print(f"[scorer] val argmax would have been {val_best} "
              f"(val within-creator pair-acc={val_score(val_best):.4f})")
    if ceiling != best:
        print(f"[scorer] ceiling if captions were available: {ceiling} "
              f"(val within-creator pair-acc={val_score(ceiling):.4f}) -- not servable")

    vec, ridge = fitted[(best_tv, best_tgt)]
    P_train = ridge.predict(vec.transform(build_text(tr, best_tv)))
    normalizer = PercentileNormalizer().fit(
        {m: P_train[:, i] for i, m in enumerate(targets)})

    # ---- persist -------------------------------------------------------------
    out_dir = data_path("scorer", version)
    write_joblib({"version": "scorer-v1", "vectorizer": vec, "ridge": ridge,
                  "normalizer": normalizer, "metric_names": targets,
                  "text_variant": best_tv, "target_variant": best_tgt,
                  "default_weights": dict(sc["default_weights"]),
                  "config": sc},
                 f"{out_dir}/{MODEL_FILE}")
    write_json({"selected": {"key": best, "text_variant": best_tv,
                             "target_variant": best_tgt,
                             "criterion": ("pinned by config deploy_target_variant"
                                           if pinned else
                                           "mean within-creator pairwise accuracy on "
                                           "val, restricted to servable text variants"),
                             "val_best": val_best,
                             "deploy_text_variant": sc.get("deploy_text_variant"),
                             "ceiling_if_caption_available": ceiling},
                "metric_names": targets,
                "default_weights": dict(sc["default_weights"]),
                "results": results},
               f"{out_dir}/{METRICS_FILE}")

    manifest = build_manifest(
        stage="scorer", data_version=version, input_version=f"processed/{version}",
        params={"scorer": sc, "selected": best, "sample_n": sample_n(),
                "require_transcript": sc.get("require_transcript"),
                "min_servable_words": sc.get("min_servable_words")},
        row_counts={"train": len(tr), "val": len(parts["val"]), "test": len(parts["test"])},
        output_files=[MODEL_FILE, METRICS_FILE],
        extra={"skipped_target_variants":
               [v for v in sc["target_variants"] if v not in variants]},
    )
    manifest_path = write_manifest(manifest, out_dir)
    print_table(results, targets, best)
    print(f"\n[scorer] saved model to {out_dir}/{MODEL_FILE}")
    print(f"[scorer] manifest: {manifest_path}")


def _fmt(v, spec):
    # metrics come back as None when a split is too small to have any pairs
    # (e.g. `make pipeline-sample`); print n/a instead of crashing the report
    return "n/a" if v is None else format(v, spec)


def print_table(results, targets, best):
    """The comparison table that goes straight into docs/experiments.md."""
    print("\n" + "=" * 96)
    print("TEST SPEARMAN   (* selected, ~ = 95% CI straddles zero, wc = within-creator)")
    print("=" * 96)
    print(f"{'model|text|target':36s}" + "".join(f"{m:>20s}" for m in targets))
    print("-" * 96)
    for key in sorted(results):
        if "test" not in results[key]:
            continue
        row = f"{'*' if key == best else ' '}{key:35s}"
        for m in targets:
            ev = results[key]["test"][m]
            row += f"{_fmt(ev['spearman'], '>+15.4f'):>15s}{'' if ev.get('significant', True) else '~':>5s}"
        print(row)
        print(f"{'':36s}   wc-rho:   " + "  ".join(
            f"{m}={_fmt(results[key]['test'][m]['within_creator_spearman'], '+.4f')}"
            for m in targets))
        print(f"{'':36s}   pair-acc: " + "  ".join(
            f"{m}={_fmt(results[key]['test'][m]['pairwise_accuracy'], '.3f')}"
            f"/{_fmt(results[key]['test'][m]['pairwise_accuracy_within_creator'], '.3f')}"
            for m in targets))
    print("-" * 96)
    print("pair-acc is overall/within-creator: share of held-out pairs ordered")
    print("correctly (TF requirement, and what M2.8 pair construction depends on).")
    print("~ means the correlation is not distinguishable from no signal at all.")
    print("If the selected row is marked ~, talk to the TF before building on this.")


if __name__ == "__main__":
    main()
