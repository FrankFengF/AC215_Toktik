"""
Unit tests for the M2.9 engagement scorer.

Scope: the pieces whose breakage would be silent -- caption stripping, the
percentile normaliser's round trip through joblib, weight handling and Script
rendering. How good the model is belongs in metrics.json, not in a unit test.
Run: uv run pytest tests/unit/test_scorer.py -q
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from scorer import permutation_test as pt
from scorer import score as score_mod
from scorer import train_scorer as ts
from scorer.normalize import PercentileNormalizer


# ---- 1. caption stripping ---------------------------------------------------
# preprocess joins segments with newlines, so these fixtures use "\n".
def test_strip_caption_removes_only_the_caption():
    text = "[CAPTION] buy this\n[HASHTAGS] #a\n[ON-SCREEN] overlay\n[TRANSCRIPT] spoken"
    out = ts.strip_caption(text)
    assert "buy this" not in out
    assert "#a" in out and "overlay" in out and "spoken" in out


def test_strip_caption_keeps_other_segments_intact():
    text = "[CAPTION] x\n[HASHTAGS] #a #b"
    assert ts.strip_caption(text) == "[HASHTAGS] #a #b"


def test_strip_caption_of_caption_only_is_empty():
    assert ts.strip_caption("[CAPTION] only a caption") == ""


@pytest.mark.parametrize("value", ["", "no markers", "[HASHTAGS] #a", None, 3.5])
def test_strip_caption_never_raises(value):
    assert isinstance(ts.strip_caption(value), str)


# ---- 2. percentile normaliser ----------------------------------------------
def test_normalizer_maps_into_unit_interval_and_is_monotonic():
    n = PercentileNormalizer().fit({"shares": np.linspace(-5, 0, 1000)})
    out = n.transform_one("shares", np.linspace(-5, 0, 50))
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.all(np.diff(out) >= 0)


def test_normalizer_survives_joblib_roundtrip(tmp_path):
    """Regression: the normaliser used to be defined in the training script, so
    it pickled as __main__.PercentileNormalizer and could not be loaded by
    api_service or the evaluator."""
    n = PercentileNormalizer().fit({"shares": np.linspace(0, 1, 100)})
    path = tmp_path / "n.joblib"
    joblib.dump(n, path)
    loaded = joblib.load(path)
    assert loaded.__class__.__module__ == "scorer.normalize"
    np.testing.assert_allclose(loaded.transform_one("shares", np.array([0.5])),
                               n.transform_one("shares", np.array([0.5])))


def test_normalizer_rejects_unknown_metric():
    n = PercentileNormalizer().fit({"shares": np.linspace(0, 1, 10)})
    with pytest.raises(KeyError):
        n.transform_one("likes", np.array([0.5]))


# ---- 3. script rendering ----------------------------------------------------
def test_render_script_never_emits_a_caption_segment():
    """A generated script has no caption; inventing one would hide the gap."""
    assert "[CAPTION]" not in score_mod.render_script(score_mod.DEMO_SCRIPT)


def test_render_script_includes_every_part():
    out = score_mod.render_script(score_mod.DEMO_SCRIPT)
    assert "#skincare" in out                        # hashtags
    assert "POV: your skin after one week" in out    # hook
    assert "day 1 vs day 7" in out                   # on-screen
    assert "Comment GLOW for the link" in out        # cta
    assert "wait for it" in out                      # voiceover


@pytest.mark.parametrize("script", [{}, {"scenes": []}, {"hook": None, "scenes": None}])
def test_render_script_handles_empty(script):
    assert score_mod.render_script(script) == ""


def test_render_script_tolerates_malformed_scenes():
    assert "kept" in score_mod.render_script(
        {"scenes": [None, "not a dict", {"voiceover": "kept"}]})


def test_render_script_hook_and_cta_are_spoken():
    """Hook and CTA are the transcript's opening and closing lines (brief_builder
    cuts them verbatim), so they belong in [TRANSCRIPT], in spoken order."""
    out = score_mod.render_script(score_mod.DEMO_SCRIPT)
    seg = dict(line.split("] ", 1) for line in out.split("\n"))
    d = score_mod.DEMO_SCRIPT
    assert seg["[TRANSCRIPT"] == " ".join(
        [d["hook"]["text"]] + [s["voiceover"] for s in d["scenes"]] + [d["cta"]["text"]])
    assert d["hook"]["text"] not in seg["[ON-SCREEN"]
    assert d["cta"]["text"] not in seg["[ON-SCREEN"]
    assert seg["[ON-SCREEN"] == "day 1 vs day 7 | order matters"


def test_render_script_without_overlays_has_no_on_screen_segment():
    """What the generator actually produces: on_screen_text is always empty."""
    script = {"hook": {"text": "POV"}, "cta": {"text": "Comment GLOW"},
              "scenes": [{"voiceover": "spoken", "on_screen_text": ""}], "hashtags": ["#a"]}
    assert score_mod.render_script(script) == "[HASHTAGS] #a\n[TRANSCRIPT] POV spoken Comment GLOW"


def test_render_script_reconstructs_the_transcript_it_was_cut_from():
    """brief_builder covers the whole transcript verbatim with hook / scenes /
    cta, so rendering one of its scripts gives back the text the scorer was
    trained on for that video -- train and serve see the same input."""
    transcript = ("Stop scrolling if your skin feels dry. I tried this serum for a week. "
                  "Here is what changed. Comment GLOW and I will send the link.")
    words = transcript.split()
    script = {"hook": {"text": " ".join(words[:5])},
              "scenes": [{"voiceover": " ".join(words[5:12])},
                         {"voiceover": " ".join(words[12:16])}],
              "cta": {"text": " ".join(words[16:])}}
    assert score_mod.render_script(script) == "[TRANSCRIPT] " + transcript


def test_render_script_exclude_cta_drops_only_the_cta():
    """Same text as the default with the ' <cta>' tail of [TRANSCRIPT] removed."""
    cta = score_mod.DEMO_SCRIPT["cta"]["text"]
    full = score_mod.render_script(score_mod.DEMO_SCRIPT)
    out = score_mod.render_script(score_mod.DEMO_SCRIPT, exclude_cta=True)
    assert cta not in out
    assert full.endswith(" " + cta)
    assert out == full[: -len(" " + cta)]


def test_render_script_exclude_cta_keeps_asks_outside_the_cta():
    """Only the cta field goes; a hook or voiceover that asks is still read."""
    script = {"hook": {"text": "share this now"}, "cta": {"text": "Comment GLOW"},
              "scenes": [{"voiceover": "tag a friend"}]}
    assert score_mod.render_script(script, exclude_cta=True) == \
        "[TRANSCRIPT] share this now tag a friend"


def test_render_script_exclude_cta_of_cta_only_script_is_empty():
    assert score_mod.render_script({"cta": {"text": "Share this"}}, exclude_cta=True) == ""


@pytest.mark.parametrize("hook", ["POV: your skin", ""])
def test_reward_probe_attach_cta_matches_render_script(hook):
    """The probe adds CTAs to real test text; it must land where render_script puts it."""
    from scorer import reward_probe as rp
    script = {"hook": {"text": hook}, "cta": {"text": "Comment GLOW"}, "hashtags": ["#a"],
              "scenes": [{"voiceover": "spoken words"}]}
    bare = score_mod.render_script(script, exclude_cta=True)
    assert rp.attach_cta(bare, "Comment GLOW") == score_mod.render_script(script)
    assert rp.attach_cta(bare, "Comment GLOW", exclude_cta=True) == bare


def _toy_scorer():
    """Tiny real bundle, so score_script runs end to end without data/."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    texts = ["share this with a friend", "comment below", "vitamin c serum routine",
             "apply before moisturiser", "share and comment", "day one versus day seven"]
    y = np.array([[1.0, 0.5], [0.2, 1.0], [0.1, 0.1], [0.0, 0.2], [0.9, 0.9], [0.1, 0.0]])
    vec = TfidfVectorizer().fit(texts)
    ridge = Ridge(alpha=0.1).fit(vec.transform(texts), y)
    names = ["comments", "shares"]
    P = ridge.predict(vec.transform(texts))
    return score_mod.EngagementScorer({
        "vectorizer": vec, "ridge": ridge, "metric_names": names,
        "normalizer": PercentileNormalizer().fit({m: P[:, i] for i, m in enumerate(names)}),
        "default_weights": {"comments": 0.5, "shares": 0.5},
        "text_variant": "no_caption", "target_variant": "raw"})


def test_score_script_default_still_reads_the_cta():
    sc = _toy_scorer()
    s = {"hook": {"text": "vitamin c serum"}, "cta": {"text": "share this with a friend"}}
    assert sc.score_script(s) == sc.score_script(s, exclude_cta=False)
    assert "share this with a friend" in sc.score_script(s)["text"]


def test_score_script_exclude_cta_ignores_the_cta_text():
    sc = _toy_scorer()
    a = {"hook": {"text": "vitamin c serum"}, "cta": {"text": "End"}}
    b = {"hook": {"text": "vitamin c serum"}, "cta": {"text": "share this with a friend"}}
    assert sc.score_script(a)["score"] != sc.score_script(b)["score"]
    assert sc.score_script(a, exclude_cta=True) == sc.score_script(b, exclude_cta=True)


def test_cta_detector_matches_asks_and_skips_lookalikes():
    from scorer import cta_ablation as ca
    for ask in ["Share this with a friend", "comment below", "follow for more tips",
                "link in bio", "Like the video to watch the next run"]:
        assert ca.CTA_RE.search(ask), ask
    for plain in ["it looks like this", "follow the recipe", "we'd like to share with you",
                  "you get nothing if you wait for it"]:
        assert not ca.CTA_RE.search(plain), plain


def test_cta_strip_and_random_control_remove_the_same_amount():
    """The control must delete as many units as the CTA strip, and no CTA."""
    from scorer import cta_ablation as ca
    text = "[HASHTAGS] #a\n[TRANSCRIPT] First line. Second line. Share this with a friend. Last line."
    cta = ca.strip(text, "cta")
    rnd = ca.strip(text, "random", np.random.default_rng(0))
    assert "Share this" not in cta and "Share this" in rnd
    assert len(ca.units(cta)) == len(ca.units(rnd)) == len(ca.units(text)) - 1


def test_cta_units_split_unpunctuated_transcripts():
    """An unpunctuated transcript must not become one unit, or stripping a CTA
    would delete the whole transcript."""
    from scorer import cta_ablation as ca
    text = "[TRANSCRIPT] " + " ".join(f"w{i}" for i in range(60))
    assert len([u for u in ca.units(text) if u != "\n"]) == 6


# ---- 4. weights -------------------------------------------------------------
def test_weights_for_metric_sum_to_one_and_favour_the_choice():
    w = score_mod.weights_for_metric("shares", ["likes", "comments", "shares"])
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["shares"] > w["likes"] and w["shares"] > w["comments"]


def test_weights_for_unmodelled_metric_explains_the_schema_mismatch():
    """A metric the scorer does not predict fails loudly instead of mis-weighting."""
    with pytest.raises(ValueError, match="decisions.md"):
        score_mod.weights_for_metric("saves", ["likes", "comments", "shares"])


# ---- 5. metrics -------------------------------------------------------------
def test_spearman_of_constant_prediction_is_zero():
    assert ts.spearman(np.arange(100.0), np.zeros(100)) == 0.0


def test_spearman_detects_perfect_and_inverted_ranking():
    y = np.arange(100.0)
    assert ts.spearman(y, y) == pytest.approx(1.0)
    assert ts.spearman(y, -y) == pytest.approx(-1.0)


def test_within_creator_spearman_cancels_creator_means():
    """A prediction that only knows the creator must score ~0 within creator."""
    rng = np.random.default_rng(3)
    creator = pd.Series(np.repeat([f"c{i}" for i in range(50)], 6))
    creator_mean = creator.map({f"c{i}": rng.normal() for i in range(50)}).to_numpy()
    y = creator_mean + rng.normal(0, 0.5, len(creator))
    assert ts.spearman(y, creator_mean) > 0.6            # looks strong overall ...
    rho, n = ts.within_creator_spearman(y, creator_mean, creator, 3)
    assert abs(rho) < 0.15                               # ... but knows nothing within
    assert n == 50


def test_within_creator_spearman_of_constant_prediction_is_zero():
    """Regression: with pandas rank(pct=True) a fully tied group maps to
    (n+1)/(2n), which varies with group size -- so a constant prediction scored
    ~0.18 on the real data by accidentally encoding each creator's video count.
    Group sizes must be UNEQUAL here; the earlier test used 6 everywhere and
    missed it."""
    rng = np.random.default_rng(17)
    creator = pd.Series(np.repeat([f"c{i}" for i in range(6)], [3, 5, 9, 4, 12, 7]))
    y = rng.normal(size=len(creator))
    rho, _ = ts.within_creator_spearman(y, np.zeros(len(creator)), creator, 3)
    assert rho == pytest.approx(0.0, abs=1e-9)


def test_within_creator_spearman_still_detects_real_ranking():
    rng = np.random.default_rng(19)
    creator = pd.Series(np.repeat([f"c{i}" for i in range(6)], [3, 5, 9, 4, 12, 7]))
    y = rng.normal(size=len(creator))
    rho, _ = ts.within_creator_spearman(y, y, creator, 3)
    assert rho > 0.95


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(5)
    y = rng.normal(size=800)
    p = y + rng.normal(0, 1.0, 800)
    lo, hi = ts.bootstrap_ci(y, p, 200)
    assert lo < ts.spearman(y, p) < hi


def test_bootstrap_ci_straddles_zero_for_pure_noise():
    """The 'there is no signal' detector has to actually fire."""
    rng = np.random.default_rng(11)
    lo, hi = ts.bootstrap_ci(rng.normal(size=1000), rng.normal(size=1000), 300)
    assert lo < 0 < hi


# ---- 6. target variants -----------------------------------------------------
def _toy_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "creator": rng.choice([f"c{i}" for i in range(20)], n),
        "views": rng.integers(1000, 10_000_000, n).astype(float),
        "duration_s": rng.uniform(5, 180, n),
        "shares": rng.integers(0, 2000, n).astype(float),
    })
    df["shares_log_rate"] = np.log10((df["shares"] + 1) / df["views"])
    return df


ENG = {"prior_beta": 1000, "min_creator_videos": 3,
       "high_quantile": 0.7, "low_quantile": 0.3}


@pytest.mark.parametrize("variant", ["raw", "eb", "creator_resid"])
def test_target_variants_produce_finite_values(variant):
    df = _toy_frame()
    t = ts.fit_target(variant, "shares", df, ENG)
    y = ts.apply_target(t, df)
    assert len(y) == len(df) and np.isfinite(y).all()


def test_creator_resid_is_centred():
    df = _toy_frame()
    y = ts.apply_target(ts.fit_target("creator_resid", "shares", df, ENG), df)
    assert abs(float(np.mean(y))) < 0.2


def test_eb_preserves_the_ordering_on_high_view_rows():
    """The plan's EB prior carries 1000 views of evidence; this corpus has a
    median of ~15M views, so the prior is inert and `eb` ranks like `raw`.
    Unit-level statement of src/scorer/README.md section 5."""
    df = _toy_frame(n=800, seed=5)
    df["views"] = df["views"].clip(lower=1_000_000)       # realistic view counts
    df["shares_log_rate"] = np.log10((df["shares"] + 1) / df["views"])
    raw = ts.apply_target(ts.fit_target("raw", "shares", df, ENG), df)
    eb = ts.apply_target(ts.fit_target("eb", "shares", df, ENG), df)
    from scipy import stats as _st
    assert _st.spearmanr(raw, eb).statistic > 0.99


def test_creator_resid_falls_back_for_unseen_creators():
    """val/test creators never appear in train, so the fallback path is the
    normal path, not an edge case."""
    df = _toy_frame()
    t = ts.fit_target("creator_resid", "shares", df, ENG)
    y = ts.apply_target(t, df.assign(creator="never-seen-before"))
    assert np.isfinite(y).all()


def test_unknown_target_variant_raises():
    with pytest.raises(ValueError):
        ts.fit_target("nonsense", "shares", _toy_frame(), ENG)


# ---- ridge alpha by grouped cross-validation --------------------------------
SC = {"tfidf_ngram_range": [1, 1], "tfidf_max_features": 1000, "tfidf_min_df": 1,
      "tfidf_max_df": 1.0, "cv_folds": 3}


def _cv_frame(n=120, n_creators=12, seed=0):
    """Text whose word 'viral' drives the target, so a fit has signal to find."""
    rng = np.random.default_rng(seed)
    viral = rng.random(n) < 0.5
    text = pd.Series([("viral " if v else "") + f"filler{i % 7} word" for i, v in enumerate(viral)])
    y = viral.astype(float) + rng.normal(0, 0.3, n)
    creators = pd.Series([f"c{i % n_creators}" for i in range(n)])
    return text, np.column_stack([y, y]), creators


def test_cv_folds_are_creator_disjoint():
    text, _, creators = _cv_frame()
    folds = ts.make_cv_folds(text, creators, SC)
    assert len(folds) == 3
    for _, _, tr_idx, va_idx in folds:
        assert not set(creators.iloc[tr_idx]) & set(creators.iloc[va_idx])


def test_cv_folds_empty_when_too_few_creators():
    text, _, _ = _cv_frame()
    assert ts.make_cv_folds(text, pd.Series(["solo"] * len(text)), SC) == []


def test_select_alpha_scores_every_grid_value_and_finds_signal():
    text, Y, creators = _cv_frame()
    folds = ts.make_cv_folds(text, creators, SC)
    best, cv = ts.select_alpha(folds, Y, Y, creators, [0.1, 1.0, 1e6], 3)
    assert set(cv) == {0.1, 1.0, 1e6} and best in cv
    assert cv[1.0] > 0.5            # 'viral' is learnable at a sane alpha


def test_select_alpha_breaks_ties_towards_more_shrinkage():
    text, Y, creators = _cv_frame()
    folds = ts.make_cv_folds(text, creators, SC)
    # a constant target gives Spearman 0 for every alpha -> a pure tie
    flat = np.zeros_like(Y)
    best, _ = ts.select_alpha(folds, flat, flat, creators, [0.1, 1.0, 10.0], 3)
    assert best == 10.0


# ---- permutation test (deployed config, shuffled training labels) ----------
def _label_frame():
    return pd.DataFrame({"text": list("abcdef"), "creator": list("xxyyzz"),
                         "likes_log_rate": [1., 2., 3., 4., 5., 6.],
                         "shares_log_rate": [10., 20., 30., 40., 50., 60.]})


def test_shuffle_labels_moves_labels_jointly_and_keeps_text_and_creator():
    df = _label_frame()
    cols = ["likes_log_rate", "shares_log_rate"]
    out = pt.shuffle_labels(df, cols, np.random.default_rng(0))
    assert out["text"].tolist() == df["text"].tolist()
    assert out["creator"].tolist() == df["creator"].tolist()
    # each row keeps a real (likes, shares) pair: shuffled jointly, not per column
    assert (out["shares_log_rate"] == 10 * out["likes_log_rate"]).all()
    assert sorted(out["likes_log_rate"]) == sorted(df["likes_log_rate"])
    assert df["likes_log_rate"].tolist() == [1., 2., 3., 4., 5., 6.]   # input untouched


def test_shuffle_labels_is_reproducible_for_a_seed():
    df, cols = _label_frame(), ["likes_log_rate"]
    a = pt.shuffle_labels(df, cols, np.random.default_rng(42))
    b = pt.shuffle_labels(df, cols, np.random.default_rng(42))
    assert a.equals(b)


def test_summarise_permutation_p_never_reaches_zero():
    observed = {"likes": {"spearman": 0.9, "wc_pairwise": 0.9}}
    null = [{"likes": {"spearman": s, "wc_pairwise": 0.5 + s}} for s in (-0.1, 0.0, 0.1)]
    res = pt.summarise(observed, null, ["likes"])["likes"]
    assert res["spearman"]["p_perm"] == 0.25       # (1 + 0) / (3 + 1)
    assert res["spearman"]["null_mean"] == 0.0
    assert res["spearman"]["z"] == 9.0             # (0.9 - 0) / 0.1
