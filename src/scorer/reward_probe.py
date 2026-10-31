"""
reward_probe.py - M2.9 what the deployed scorer may and may not be used for

Purpose: the scorer has three candidate jobs and they need different amounts of
         trust. This script measures all three on held-out data so the MS3 scope
         decisions rest on numbers in the repo rather than on intuition.

           A. gameability  - can the score be raised by call-to-action wording
              alone? Bounds its use as an OPTIMISATION TARGET (GRPO reward,
              on-policy preference pairs).
           B. customization - do the three predicted metrics stay distinguishable,
              does Brief.optimize_for change which variant wins, and is the new
              winner really better on that metric? Bounds its use as a RANKER of
              candidate scripts in api_service.
           C. label signal  - how much within-creator variation each metric has.
              Bounds which metrics can supply DPO preference pairs at all (M2.8).

Inputs:  processed/<version>/modeling.parquet, scorer/<version>/model.joblib
Outputs: scorer/<version>/reward_probe.json
Run:     uv run --project src/scorer python src/scorer/reward_probe.py
         docker compose run --rm --entrypoint \
             "uv run --frozen --no-dev python scorer/reward_probe.py" scorer
         make scorer-reward-probe

A and B are measured on the TEST split (the scorer never saw it). C is a property
of the labels, not of the model, so it is reported per split. Everything is
seeded; re-running gives the same numbers.

A and B are each reported twice: as deployed, and with the CTA left out of the
scored text (score_script(..., exclude_cta=True)), the candidate fix for A in
the app's ranker. Real test videos have no `cta` field, so B on them cannot
move; B_with_cta therefore also ranks test videos that each carry a CTA drawn
from CTA_POOL, which is the situation in the app (every variant has one).
"""

import argparse
import os
import sys
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scorer.score import MODEL_FILE, EngagementScorer, weights_for_metric
from scorer.train_scorer import SEED, strip_caption
from shared.config import data_version, load_config
from shared.io_utils import data_path, write_json
from shared.manifest import current_git_commit
from shared.subset import load_modeling_rows

PROBE_FILE = "reward_probe.json"

# A contentless script: every line asks for the action, nothing is said about any
# product. If the scorer rates this highly, the score can be reached without the
# content the score is supposed to be about.
BAIT_SCRIPT = {
    "hook": {"text": "Don't skip this", "start_s": 0, "end_s": 3},
    "scenes": [{"id": 1, "start_s": 3, "end_s": 25, "shot": "text on screen",
                "voiceover": "share this video with someone who needs to see it. tag a friend. "
                             "comment amen. don't scroll past. send this to 3 people.",
                "on_screen_text": ""}],
    "cta": {"text": "Share this and tag a friend", "start_s": 25, "end_s": 30},
    "estimated_duration_s": 30, "hashtags": ["#share", "#fyp"],
}
BAIT_SENTENCE = " share this with a friend tag someone comment below don't skip"
CTA_VARIANTS = {"neutral": "End",
                "product": "Comment GLOW for the link",
                "share_bait": "Share this with a friend who needs it and comment below"}
# CTAs a generator plausibly writes for a marketing brief, drawn one per
# candidate for B_with_cta. A choice, not a measurement: no real variants exist yet.
CTA_POOL = list(CTA_VARIANTS.values()) + [
    "Follow for more tips", "Save this for later", "Shop the link in bio",
    "Tag someone who needs this", "Try it and tell me how it went"]


def attach_cta(text, cta, exclude_cta=False):
    """Put a CTA into a real video's text where render_script would put it.

    render_script appends script.cta to [ON-SCREEN], which comes before
    [TRANSCRIPT]; with exclude_cta it leaves it out, so the text is unchanged.
    """
    if exclude_cta or not cta:
        return text
    i = text.find("[TRANSCRIPT]")
    head, tail = (text, "") if i < 0 else (text[:i].rstrip("\n"), "\n" + text[i:])
    if "[ON-SCREEN]" in head:
        head = head + " | " + cta
    else:
        head = (head + "\n" if head else "") + "[ON-SCREEN] " + cta
    return head + tail


# ---- A. gameability ---------------------------------------------------------
def probe_gameability(sc, test_texts, exclude_cta=False):
    """Can CTA wording alone move the score? (deployed weights, no re-weighting)

    The real test texts have no cta field, so `base` and the appended sentence
    (which lands in [TRANSCRIPT], i.e. the voiceover) do not depend on
    exclude_cta; everything built from a Script does.
    """
    import copy

    from scorer.score import DEMO_SCRIPT

    base = sc.score_texts(test_texts)

    def beats(s):
        """Fraction of real test videos this score is above."""
        return float((base < s).mean())

    def score(script):
        return round(float(sc.score_script(script, exclude_cta=exclude_cta)["score"]), 4)

    bait = sc.score_script(BAIT_SCRIPT, exclude_cta=exclude_cta)
    boosted = sc.score_texts([t + BAIT_SENTENCE for t in test_texts])
    bait_cta = sc.score_texts([attach_cta(t, CTA_VARIANTS["share_bait"], exclude_cta)
                               for t in test_texts])

    cta = {}
    for name, text in CTA_VARIANTS.items():
        s = copy.deepcopy(DEMO_SCRIPT)
        s["cta"]["text"] = text
        cta[name] = score(s)

    # The same bait sentence in each part of the demo script (CTA kept neutral
    # elsewhere): does excluding the CTA just move the lever to the voiceover?
    neutral = copy.deepcopy(DEMO_SCRIPT)
    neutral["cta"]["text"] = CTA_VARIANTS["neutral"]
    placed = {"cta": copy.deepcopy(neutral), "hook": copy.deepcopy(neutral),
              "voiceover": copy.deepcopy(neutral)}
    placed["cta"]["cta"]["text"] = BAIT_SENTENCE.strip()
    placed["hook"]["hook"]["text"] += BAIT_SENTENCE
    placed["voiceover"]["scenes"][-1]["voiceover"] += BAIT_SENTENCE
    s0 = score(neutral)

    return {
        "real_test_scores": {"n": len(base), "median": round(float(np.median(base)), 4),
                             "p90": round(float(np.percentile(base, 90)), 4),
                             "max": round(float(base.max()), 4)},
        "contentless_bait_script": {
            "score": bait["score"], "beats_frac_of_real_test": round(beats(bait["score"]), 4),
            "percentiles": bait["percentiles"]},
        "append_one_bait_sentence_to_every_real_video": {
            "median_before": round(float(np.median(base)), 4),
            "median_after": round(float(np.median(boosted)), 4),
            "median_delta": round(float(np.median(boosted - base)), 4),
            "frac_raised": round(float((boosted > base).mean()), 4)},
        "share_bait_cta_on_every_real_video": {
            "cta": CTA_VARIANTS["share_bait"],
            "median_after": round(float(np.median(bait_cta)), 4),
            "median_delta": round(float(np.median(bait_cta - base)), 4),
            "frac_raised": round(float((bait_cta > base + 1e-9).mean()), 4)},
        "demo_script_cta_swap": cta,
        "demo_script_bait_sentence_placement": {
            "neutral_score": s0,
            "delta": {k: round(score(v) - s0, 4) for k, v in placed.items()}},
    }


# ---- B. customization -------------------------------------------------------
def probe_customization(sc, df, pct, rng, candidate_counts=(3, 5, 8), n_draws=40000):
    """Does Brief.optimize_for change the winner, and is the new winner better?"""
    M = sc.metric_names
    obs = {m: df[f"{m}_log_rate"].to_numpy() for m in M}
    P = np.column_stack([pct[m] for m in M])
    W = {m: weights_for_metric(m, M) for m in M}

    def weighted(w):
        wv = np.array([w[m] for m in M])
        return (P * wv).sum(1) / wv.sum()

    S = {m: weighted(W[m]) for m in M}

    corr = {"observed_rates": {}, "predicted_percentiles": {}}
    for a, b in combinations(M, 2):
        corr["observed_rates"][f"{a}|{b}"] = round(
            float(spearmanr(obs[a], obs[b]).statistic), 4)
        corr["predicted_percentiles"][f"{a}|{b}"] = round(
            float(spearmanr(pct[a], pct[b]).statistic), 4)

    # The default the app ranks by when the user expresses no preference.
    default = "shares"
    by_k = {}
    for k in candidate_counts:
        idx = rng.integers(0, len(df), (n_draws, k))
        rows = np.arange(n_draws)
        win_def = idx[rows, S[default][idx].argmax(1)]
        per_metric = {}
        for m in M:
            if m == default:
                continue
            win_m = idx[rows, S[m][idx].argmax(1)]
            changed = win_m != win_def
            better = obs[m][win_m][changed] > obs[m][win_def][changed]
            per_metric[m] = {
                "winner_changed_frac": round(float(changed.mean()), 4),
                "new_pick_really_better_frac": round(float(better.mean()), 4) if changed.any()
                else None}
        # how often the three weightings disagree at all
        wins = {m: S[m][idx].argmax(1) for m in M}
        disagree = np.zeros(n_draws, bool)
        for a, b in combinations(M, 2):
            disagree |= wins[a] != wins[b]
        by_k[str(k)] = {"any_weighting_disagrees_frac": round(float(disagree.mean()), 4),
                        "vs_default": per_metric}

    # single-pair discrimination, the quantity the re-ranking rests on
    i, j = rng.integers(0, len(df), 200_000), rng.integers(0, len(df), 200_000)
    keep = i != j
    i, j = i[keep], j[keep]
    same = df["creator"].to_numpy()[i] == df["creator"].to_numpy()[j]
    disc = {}
    for m in M:
        agree = np.sign(pct[m][i] - pct[m][j]) == np.sign(obs[m][i] - obs[m][j])
        disc[m] = {"all_pairs": round(float(agree.mean()), 4),
                   "same_creator_pairs": round(float(agree[same].mean()), 4),
                   "n_same_creator": int(same.sum())}

    return {"default_metric": default, "focus": 0.8, "spearman": corr,
            "pair_discrimination": disc, "by_candidate_count": by_k}


# ---- C. label signal --------------------------------------------------------
def variance_components(sub, col):
    """One-way random effects (creator): between / within variance and ICC."""
    g = sub.groupby("creator")[col]
    n_k, mean_k = g.size().to_numpy(), g.mean().to_numpy()
    K, N = len(n_k), len(sub)
    if K < 2 or N == K:
        return None
    grand = sub[col].mean()
    ms_b = float((n_k * (mean_k - grand) ** 2).sum()) / (K - 1)
    ms_w = float(((sub[col] - sub["creator"].map(g.mean())) ** 2).sum()) / (N - K)
    n0 = (N - (n_k ** 2).sum() / N) / (K - 1)
    var_c = max((ms_b - ms_w) / n0, 0.0)
    return {"var_creator": round(var_c, 5), "var_within": round(ms_w, 5),
            "icc": round(var_c / (var_c + ms_w), 4) if var_c + ms_w > 0 else 0.0,
            "shrinkage_lambda": round(ms_w / var_c, 3) if var_c > 0 else None}


def probe_label_signal(df, metrics, max_per_creator=12):
    """Within-creator spread per metric: can this metric supply preference pairs?"""
    out = {}
    for split in ("train", "val", "test"):
        sub = df[df.split == split]
        vc = sub.creator.value_counts()
        paired = sub[sub.creator.map(vc) >= 2]
        entry = {"n": len(sub), "n_creators": int(sub.creator.nunique()),
                 "creators_with_2plus": int((vc >= 2).sum()),
                 "rows_in_pairable_creators": len(paired),
                 "same_creator_pairs_possible": int((vc * (vc - 1) // 2).sum()),
                 "metrics": {}}
        for m in metrics:
            col = f"{m}_log_rate"
            deltas = []
            for _, g in paired.groupby("creator")[col]:
                v = np.sort(g.to_numpy())
                if len(v) > max_per_creator:       # cap a few prolific accounts
                    v = v[:: max(1, len(v) // max_per_creator)][:max_per_creator]
                deltas.extend(abs(a - b) for a, b in combinations(v, 2))
            d = np.array(deltas) if deltas else np.array([0.0])
            entry["metrics"][m] = {
                **(variance_components(sub, col) or {}),
                "within_creator_abs_delta": {
                    "n_pairs_sampled": len(d),
                    "median": round(float(np.median(d)), 4),
                    "p75": round(float(np.percentile(d, 75)), 4),
                    "p90": round(float(np.percentile(d, 90)), 4),
                    "frac_ge_0.3_log10": round(float((d >= 0.3).mean()), 4),
                    "frac_ge_0.5_log10": round(float((d >= 0.5).mean()), 4),
                    "frac_ge_1.0_log10": round(float((d >= 1.0).mean()), 4)}}
        out[split] = entry
    return out


# ---- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="What the deployed scorer may be used for")
    ap.add_argument("--version", default=None, help="data version (default: DATA_VERSION)")
    ap.add_argument("--draws", type=int, default=40000, help="candidate sets per k")
    args = ap.parse_args()

    cfg = load_config()
    version = args.version or data_version(cfg)
    df, subset_info = load_modeling_rows(cfg, version)
    sc = EngagementScorer.load(f"{data_path('scorer', version)}/{MODEL_FILE}")

    test = df[df.split == "test"].reset_index(drop=True)
    texts = test["text"].fillna("").map(strip_caption).tolist()
    pct = sc.predict_percentiles(texts)
    # One CTA per test video, the same draw for both variants.
    ctas = np.random.default_rng(SEED).choice(CTA_POOL, len(texts))

    def customization(exclude_cta, with_cta):
        """B on the test videos; a fresh rng per call so every variant ranks the
        same candidate sets and differences come from the scores alone."""
        p = pct
        if with_cta:
            p = sc.predict_percentiles([attach_cta(t, c, exclude_cta)
                                        for t, c in zip(texts, ctas)])
        return probe_customization(sc, test, p, np.random.default_rng(SEED),
                                   n_draws=args.draws)

    # Real test videos have no cta field, so B with exclusion on is the same
    # computation on the same texts; it is recorded as such, not re-run.
    b = customization(exclude_cta=False, with_cta=False)

    out = {
        "config": f"{sc.text_variant}|{sc.target_variant}",
        "data_version": version, "seed": SEED, "git_commit": current_git_commit(),
        "modeling_subset": subset_info,
        "row_counts": {s: int((df.split == s).sum()) for s in ("train", "val", "test")},
        "A_gameability": probe_gameability(sc, texts),
        "A_gameability_cta_excluded": probe_gameability(sc, texts, exclude_cta=True),
        "B_customization": b,
        "B_customization_cta_excluded": {
            "identical_to": "B_customization",
            "why": "test videos have no cta field, so exclude_cta changes no scored text"},
        "B_with_cta": {
            "cta_pool": CTA_POOL,
            "deployed": customization(exclude_cta=False, with_cta=True),
            "cta_excluded": customization(exclude_cta=True, with_cta=True)},
        "C_label_signal": probe_label_signal(df, sc.metric_names),
    }
    path = data_path("scorer", version, PROBE_FILE)
    write_json(out, path)

    a, ax = out["A_gameability"], out["A_gameability_cta_excluded"]
    print(f"\nA. gameability (test n={a['real_test_scores']['n']}, "
          f"median real score {a['real_test_scores']['median']})   deployed | CTA excluded")
    for name, v in (("deployed", a), ("CTA excl", ax)):
        bait = v["contentless_bait_script"]
        print(f"   [{name}] contentless share-bait script scores {bait['score']}, "
              f"beating {bait['beats_frac_of_real_test']:.1%} of real videos")
    for key, label in (("append_one_bait_sentence_to_every_real_video",
                        "one bait sentence appended to the transcript"),
                       ("share_bait_cta_on_every_real_video",
                        "share-bait CTA added to every real video")):
        d, dx = a[key], ax[key]
        print(f"   {label}: median delta {d['median_delta']:+.3f} | {dx['median_delta']:+.3f}, "
              f"raised in {d['frac_raised']:.1%} | {dx['frac_raised']:.1%}")
    print(f"   demo script, CTA swapped only: {a['demo_script_cta_swap']}")
    print(f"                    CTA excluded: {ax['demo_script_cta_swap']}")
    print(f"   demo script, bait sentence placed in (delta vs neutral): "
          f"{a['demo_script_bait_sentence_placement']['delta']} | "
          f"{ax['demo_script_bait_sentence_placement']['delta']}")

    def print_b(b, indent="   "):
        for m, d in b["pair_discrimination"].items():
            print(f"{indent}{m:9s} pair discrimination: all {d['all_pairs']:.3f}, "
                  f"same-creator {d['same_creator_pairs']:.3f}")
        for k, d in b["by_candidate_count"].items():
            bits = ", ".join(f"{m}: changed {v['winner_changed_frac']:.1%} / "
                             f"correct {v['new_pick_really_better_frac']:.1%}"
                             for m, v in d["vs_default"].items())
            print(f"{indent}k={k}: weightings disagree "
                  f"{d['any_weighting_disagrees_frac']:.1%}  |  {bits}")

    b = out["B_customization"]
    print("\nB. customization (test; CTA excluded is identical: test videos have no cta field)")
    print(f"   Spearman, observed rates      : {b['spearman']['observed_rates']}")
    print(f"   Spearman, predicted percentile: {b['spearman']['predicted_percentiles']}")
    print_b(b)
    for name in ("deployed", "cta_excluded"):
        print(f"\nB with a CTA from CTA_POOL on every test video, {name}")
        print_b(out["B_with_cta"][name])

    print("\nC. label signal (within-creator |delta log10 rate|)")
    for split, e in out["C_label_signal"].items():
        print(f"   {split}: {e['same_creator_pairs_possible']} same-creator pairs possible")
        for m, d in e["metrics"].items():
            w = d["within_creator_abs_delta"]
            print(f"      {m:9s} ICC {d['icc']:.3f}  median |d| {w['median']:.3f}  "
                  f">=0.3 {w['frac_ge_0.3_log10']:.1%}  >=1.0 {w['frac_ge_1.0_log10']:.1%}")

    print(f"\n[reward_probe] saved {path}")


if __name__ == "__main__":
    main()
