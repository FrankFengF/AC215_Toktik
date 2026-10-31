"""
cta_ablation.py - M3 where the deployed scorer's within-creator signal comes from

Purpose: reward_probe.py section A showed the score can be raised by
         call-to-action wording alone. This asks the converse: does the model's
         MEASURED ranking skill -- within-creator pairwise accuracy, 0.576 on
         test -- come from CTAs? And, since a generated script always has the
         same format, how much of it comes from format?

           0. prevalence   how many videos / within-creator pairs have a CTA
           1. pair split   unmodified text, pairs with vs without a CTA
           2. strip test   CTA units deleted from test text, against a control
                           that deletes as many random non-CTA units
           3. retrain      v1's exact training protocol on CTA-stripped text,
                           same random control
           4. attribution  which n-grams decide within-creator test pairs, and
                           what share of that decision mass is CTA vocabulary
           5. format       pairs split by whether the videos have on-screen
                           text; segment markers neutralised

Inputs:  processed/<version>/modeling.parquet, scorer/<version>/model.joblib
Outputs: scorer/<version>/cta_ablation.json
Run:     uv run --project src/scorer python src/scorer/cta_ablation.py
         make scorer-cta-ablation

Everything is on the TEST split and scored with the definition of
pairwise_accuracy(..., creator=...) in train_scorer.py: every distinct
within-creator pair, tied outcomes dropped, tied predictions half credit.
Intervals are a creator bootstrap, as there. Only section 3 fits anything,
and it fits with train_scorer's own functions. Seeded; re-running gives the
same numbers.
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scorer.score import MODEL_FILE, EngagementScorer
from scorer.train_scorer import (
    SEED,
    apply_target,
    build_text,
    fit_target,
    fit_tfidf,
    make_cv_folds,
    select_alpha,
)
from shared.config import data_version, load_config
from shared.io_utils import data_path, write_json
from shared.manifest import current_git_commit
from shared.subset import load_modeling_rows

ABLATION_FILE = "cta_ablation.json"

# ---- 1. the CTA detector ----------------------------------------------------
# Imperatives that ask the viewer to act on the video itself. Deliberately
# narrow: "like" alone is mostly "looks like" and "follow" alone is "follow the
# recipe", so each needs an object that makes it an ask. On a 20-unit sample
# about 17 matches are real asks.
CTA = {
    "share":     r"\bshare (this|it)\b|\bsend (this|it) to\b|\brepost (this|it)\b"
                 r"|\bshare (it )?with (a friend|your|someone|everyone)\b",
    "tag":       r"\btag (a|your|someone|somebody|them|a friend|your friends?)\b",
    "comment":   r"\bcomment (below|down|if|your|\w+ for)\b|\bin the comments?\b"
                 r"|\bdrop (a|your) \w+ below\b"
                 r"|\blet me know (in the comments|below|what you think|if you)\b",
    "follow":    r"\bfollow (me|us|for|along|my)\b|\bhit (the|that) follow\b",
    "like":      r"\b(smash|hit|double tap|tap) (that |the )?(like|heart)\b"
                 r"|\blike (this video|the video|and (follow|share|subscribe))\b",
    "subscribe": r"\bsubscribe\b",
    "save":      r"\bsave (this|it)\b",
    "link":      r"\blink in (my |the )?bio\b|\bclick (the|my) link\b|\buse (my )?code\b",
    "more":      r"\bpart (2|two)\b|\bfollow for more\b",
    "retention": r"\bdon'?t (skip|scroll)\b|\bwatch (till|until|to) the end\b",
}
CTA_RE = re.compile("|".join(f"(?:{p})" for p in CTA.values()), re.IGNORECASE)
CAT_RE = {k: re.compile(p, re.IGNORECASE) for k, p in CTA.items()}
# Single-token features that are CTA vocabulary even outside a matched phrase.
CTA_WORDS = {"share", "tag", "comment", "comments", "follow", "subscribe", "bio", "link",
             "save", "like and"}
# Tokens that only (or almost only) come from preprocess's segment markers.
MARKER_TOKENS = {"hashtags", "screen", "transcript", "duet"}


def units(text):
    """Split a no_caption text into removable units.

    Sentences where the transcript is punctuated; 12-word windows where it is
    not (15% of transcripts have no punctuation at all, and treating a whole
    unpunctuated transcript as one "sentence" would delete everything).
    Segment markers stay attached to the first unit of their line.
    """
    out = []
    for line in text.split("\n"):
        for s in re.split(r"(?<=[.!?])\s+", line):
            w = s.split()
            if len(w) > 25:
                out += [" ".join(w[i:i + 12]) for i in range(0, len(w), 12)]
            elif w:
                out.append(s)
        out.append("\n")
    return out


def _join(us):
    return re.sub(r" *\n *", "\n", " ".join(us)).strip()


def strip(text, mode, rng=None):
    """mode='cta': drop CTA units. mode='random': drop as many random NON-CTA
    units from the same video, so the control removes the same amount of text
    without touching the CTAs."""
    us = units(text)
    is_cta = [u != "\n" and bool(CTA_RE.search(u)) for u in us]
    k = sum(is_cta)
    if mode == "cta":
        return _join([u for u, c in zip(us, is_cta) if not c])
    pool = [i for i, (u, c) in enumerate(zip(us, is_cta)) if u != "\n" and not c]
    drop = set(rng.choice(pool, min(k, len(pool)), replace=False)) if k and pool else set()
    return _join([u for i, u in enumerate(us) if i not in drop])


def fmt(text):
    """(has hashtags, has on-screen text, is a duet). A generated script is
    (True, False, False): render_script never emits [ON-SCREEN] unless a scene
    has on_screen_text, which brief_builder leaves empty."""
    return ("[HASHTAGS]" in text, "[ON-SCREEN]" in text,
            bool(re.search(r"\bduet\b", text, re.IGNORECASE)))


# ---- 2. within-creator pairs, scored as train_scorer scores them ------------
class Pairs:
    def __init__(self, df, metrics):
        ii, jj = [], []
        for idx in df.groupby("creator").indices.values():
            if len(idx) >= 2:
                a, b = np.triu_indices(len(idx), 1)
                ii.append(idx[a])
                jj.append(idx[b])
        self.I, self.J = np.concatenate(ii), np.concatenate(jj)
        self.creator = df["creator"].to_numpy()[self.I]
        self.metrics = metrics
        self.Y = {m: df[f"{m}_log_rate"].to_numpy(float) for m in metrics}

    def correct(self, y, p, keep=None):
        """Per pair: 1 / 0, 0.5 for a tied prediction, NaN where the outcome
        is tied or the pair is not selected -- pairwise_accuracy()'s rules."""
        dy, dp = y[self.I] - y[self.J], p[self.I] - p[self.J]
        c = (np.sign(dy) == np.sign(dp)).astype(float)
        c[dp == 0] = 0.5
        c[dy == 0] = np.nan
        if keep is not None:
            c[~keep] = np.nan
        return c

    def boot_ci(self, cs, n=2000):
        """Creator bootstrap of the mean over metrics. Pairs inside one creator
        share videos and are not independent, so resample whole creators."""
        rng = np.random.default_rng(SEED)
        cr = np.unique(self.creator)
        by = {c: np.where(self.creator == c)[0] for c in cr}
        draws = []
        for _ in range(n):
            idx = np.concatenate([by[c] for c in rng.choice(cr, len(cr))])
            draws.append(np.mean([np.nanmean(x[idx]) for x in cs]))
        return [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]

    def score(self, P, keep=None, base=None):
        """Mean-of-metrics accuracy with an interval; with `base`, also the
        paired difference against it on the same pairs."""
        cs = [self.correct(self.Y[m], P[m], keep) for m in self.metrics]
        out = {"wc_pair": round(float(np.mean([np.nanmean(c) for c in cs])), 4),
               "ci95": self.boot_ci(cs),
               "per_metric": {m: round(float(np.nanmean(c)), 4)
                              for m, c in zip(self.metrics, cs)},
               "n_pairs": int(np.sum(~np.isnan(cs[0])))}
        if base is not None:
            d = [c - b for c, b in zip(cs, base)]
            out["delta"] = round(float(np.mean([np.nanmean(x) for x in d])), 4)
            out["delta_ci95"] = self.boot_ci(d)
        return out, cs


def show(label, r):
    line = (f"  {label:46s} {r['wc_pair']:.4f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]"
            f"  n={r['n_pairs']:3d}  "
            + "  ".join(f"{m[:4]} {v:.3f}" for m, v in r["per_metric"].items()))
    if "delta" in r:
        line += f"   delta {r['delta']:+.4f} [{r['delta_ci95'][0]:+.3f},{r['delta_ci95'][1]:+.3f}]"
    print(line)


# ---- 3. the measurements ----------------------------------------------------
def run(cfg, version):
    eng, sc_cfg = cfg["engagement"], cfg["scorer"]
    df, _ = load_modeling_rows(cfg, version)
    tr, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "test"))
    sc = EngagementScorer.load(data_path("scorer", version, MODEL_FILE))
    M = list(sc.metric_names)
    pairs = Pairs(te, M)
    tr_text = build_text(tr, sc.text_variant).tolist()
    te_text = build_text(te, sc.text_variant).tolist()
    out = {}

    print("0. prevalence")
    prev = {}
    for name, txt in (("train", tr_text), ("test", te_text)):
        has = np.array([bool(CTA_RE.search(t)) for t in txt])
        prev[name] = {"videos_with_cta": round(float(has.mean()), 4),
                      "by_category": {k: round(float(np.mean([bool(r.search(t)) for t in txt])), 4)
                                      for k, r in CAT_RE.items()}}
        print(f"  {name}: {has.mean():.1%} of videos contain a CTA")
    has_te = np.array([bool(CTA_RE.search(t)) for t in te_text])
    any_cta = has_te[pairs.I] | has_te[pairs.J]
    prev["test_pairs"] = {"n": len(pairs.I),
                          "cta_on_either_side": round(float(any_cta.mean()), 4),
                          "cta_on_one_side": round(float((has_te[pairs.I] != has_te[pairs.J]).mean()), 4)}
    print(f"  test within-creator pairs: {len(pairs.I)}; with a CTA on either side "
          f"{any_cta.mean():.1%}")
    out["0_prevalence"] = prev

    print("1. deployed model, pairs split by CTA")
    P0 = sc.predict_raw(te_text)
    r_all, base = pairs.score(P0)
    r_none, _ = pairs.score(P0, ~any_cta)
    r_any, _ = pairs.score(P0, any_cta)
    for lab, r in (("all pairs", r_all), ("neither video has a CTA", r_none),
                   ("at least one has a CTA", r_any)):
        show(lab, r)
    out["1_pair_split"] = {"all": r_all, "no_cta": r_none, "any_cta": r_any}

    print("2. deployed model, test text stripped (delta vs untouched, paired)")
    r_cta, _ = pairs.score(sc.predict_raw([strip(t, "cta") for t in te_text]), base=base)
    show("CTA units removed", r_cta)
    controls = []
    for s in range(3):
        rng = np.random.default_rng(SEED + s)
        r, _ = pairs.score(sc.predict_raw([strip(t, "random", rng) for t in te_text]), base=base)
        show(f"control: as many random units, seed {s}", r)
        controls.append(r)
    out["2_strip_test"] = {"cta_removed": r_cta, "random_controls": controls}

    print("3. retrained with v1's protocol on stripped text")

    def retrain(trt, tet):
        trs = pd.Series(trt)
        folds = make_cv_folds(trs, tr["creator"], sc_cfg)
        tf = {m: fit_target(sc.target_variant, m, tr, eng) for m in M}
        Yt = np.column_stack([apply_target(tf[m], tr) for m in M])
        y_eval = np.column_stack([tr[f"{m}_log_rate"].to_numpy(float) for m in M])
        alpha, _ = select_alpha(folds, Yt, y_eval, tr["creator"], sc_cfg["ridge_alpha_grid"],
                                int(eng["min_creator_videos"]))
        vec, ridge, _ = fit_tfidf(trs, Yt, sc_cfg, alpha)
        P = ridge.predict(vec.transform(tet))
        return alpha, {m: P[:, i] for i, m in enumerate(M)}

    a0, P = retrain(tr_text, te_text)
    r_re, base3 = pairs.score(P)
    show(f"retrained, untouched (alpha {a0:g})", r_re)
    a1, P = retrain([strip(t, "cta") for t in tr_text], [strip(t, "cta") for t in te_text])
    r_re_cta, _ = pairs.score(P, base=base3)
    show(f"retrained, CTA removed (alpha {a1:g})", r_re_cta)
    rng = np.random.default_rng(SEED)
    a2, P = retrain([strip(t, "random", rng) for t in tr_text],
                    [strip(t, "random", rng) for t in te_text])
    r_re_rnd, _ = pairs.score(P, base=base3)
    show(f"control: random units removed (alpha {a2:g})", r_re_rnd)
    out["3_retrain"] = {"untouched": {**r_re, "alpha": a0},
                        "cta_removed": {**r_re_cta, "alpha": a1},
                        "random_control": {**r_re_rnd, "alpha": a2}}

    print("4. what decides within-creator test pairs (deployed model)")
    vocab = np.array(sc.vec.get_feature_names_out())
    is_cta = np.array([bool(CTA_RE.search(v)) or v in CTA_WORDS for v in vocab])
    is_marker = np.array([bool(set(v.split()) & MARKER_TOKENS) for v in vocab])
    X = sc.vec.transform(te_text)
    D = (X[pairs.I] - X[pairs.J]).tocsc()
    attr = {}
    for k, m in enumerate(M):
        w = sc.ridge.coef_[k]
        mass = abs(D.multiply(w)).sum(0).A1            # |x_i - x_j| * |w| over pairs
        top = np.argsort(-mass)[:15]
        rank = {v: int((np.abs(w) > abs(w[i])).sum()) + 1
                for v in ("share", "tag", "comment", "follow")
                for i in np.where(vocab == v)[0]}
        attr[m] = {"cta_share_of_decision_mass": round(float(mass[is_cta].sum() / mass.sum()), 4),
                   "marker_share_of_decision_mass": round(float(mass[is_marker].sum() / mass.sum()), 4),
                   "top_features": [f"{vocab[t]}({'+' if w[t] > 0 else '-'})" for t in top],
                   "abs_coef_rank": rank}
        print(f"  {m}: CTA vocabulary {attr[m]['cta_share_of_decision_mass']:.1%}, "
              f"format markers {attr[m]['marker_share_of_decision_mass']:.1%} of decision mass")
        print("     top:", ", ".join(attr[m]["top_features"]))
        print("     |coef| rank:", rank)
    out["4_attribution"] = {"n_cta_features": int(is_cta.sum()),
                            "n_marker_features": int(is_marker.sum()),
                            "n_features": len(vocab), "by_metric": attr}

    print("5. format: generated scripts all have the same segments")
    F = [fmt(t) for t in te_text]
    on_i = np.array([F[i][1] for i in pairs.I])
    on_j = np.array([F[j][1] for j in pairs.J])
    same = np.array([F[i] == F[j] for i, j in zip(pairs.I, pairs.J)])
    splits = {"format_identical": same, "format_differs": ~same,
              "neither_has_on_screen": ~on_i & ~on_j, "both_have_on_screen": on_i & on_j}
    fmt_out = {}
    for lab, keep in splits.items():
        r, _ = pairs.score(P0, keep)
        show(lab.replace("_", " "), r)
        fmt_out[lab] = r

    def neutral(t):
        return re.sub(r"\[(HASHTAGS|ON-SCREEN|TRANSCRIPT)\]", "[SEG]", t)

    r, _ = pairs.score(sc.predict_raw([neutral(t) for t in te_text]), base=base)
    show("segment markers neutralised", r)
    fmt_out["markers_neutralised"] = r
    out["5_format"] = fmt_out
    return out, {"train": len(tr), "test": len(te)}


def main():
    ap = argparse.ArgumentParser(description="Where the deployed scorer's within-creator signal comes from")
    ap.add_argument("--version", default=None, help="data version (default: DATA_VERSION)")
    args = ap.parse_args()
    cfg = load_config()
    version = args.version or data_version(cfg)
    results, rows = run(cfg, version)
    out = {"data_version": version, "seed": SEED, "git_commit": current_git_commit(),
           "split": "test", "row_counts": rows,
           "cta_patterns": CTA, "results": results}
    path = data_path("scorer", version, ABLATION_FILE)
    write_json(out, path)
    print(f"\n[cta_ablation] saved {path}")


if __name__ == "__main__":
    main()
