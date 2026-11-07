"""
Unit tests for the M2.9 engagement scorer.

Scope: the pieces whose breakage would be silent -- caption stripping, the
percentile normaliser's round trip through joblib, weight handling and Script
rendering. How good the model is belongs in metrics.json, not in a unit test.
Run: uv run pytest tests/unit/test_scorer.py -q
"""

import base64
import os
import pickle

import joblib
import numpy as np
import pandas as pd
import pytest

from scorer import composite as comp
from scorer import permutation_test as pt
from scorer import score as score_mod
from scorer import tracking
from scorer import train_scorer as ts
from scorer.embed import DenseBlock, SentenceEmbedder, stack_features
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


@pytest.mark.parametrize("env,expected", [(None, "v1"), ("", "v1"), ("  ", "v1"),
                                          ("v1-vertex", "v1-vertex")])
def test_output_version_defaults_to_the_data_version(monkeypatch, env, expected):
    monkeypatch.delenv("SCORER_VERSION", raising=False)
    if env is not None:
        monkeypatch.setenv("SCORER_VERSION", env)
    assert ts.output_version("v1") == expected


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


# ---- composite metric (docs/decisions.md 2026-11-03) -------------------------
METRICS3 = ["likes", "comments", "shares"]
W3 = {"likes": 0.2, "comments": 0.3, "shares": 0.5}


def _brute_rand_pair(y, p):
    hits, n = 0.0, 0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] == y[j]:
                continue
            n += 1
            d = (p[i] - p[j]) * (y[i] - y[j])
            hits += 1.0 if d > 0 else 0.5 if p[i] == p[j] else 0.0
    return hits / n


def test_rand_pair_matches_brute_force_with_ties():
    rng = np.random.default_rng(23)
    y = rng.integers(0, 5, 40).astype(float)       # tied labels are dropped
    p = rng.integers(0, 4, 40).astype(float)       # tied predictions get half credit
    assert comp.rand_pair_accuracy(y, p) == pytest.approx(_brute_rand_pair(y, p))


def test_rand_pair_perfect_inverted_and_constant():
    y = np.arange(30.0)
    assert comp.rand_pair_accuracy(y, y) == 1.0
    assert comp.rand_pair_accuracy(y, -y) == 0.0
    assert comp.rand_pair_accuracy(y, np.zeros(30)) == 0.5


def test_rand_pair_ci_brackets_estimate_and_resamples_creators():
    rng = np.random.default_rng(29)
    creator = pd.Series(np.repeat([f"c{i}" for i in range(40)], 5))
    y = rng.normal(size=200)
    p = y + rng.normal(0, 1.0, 200)
    lo, hi = comp.rand_pair_ci(y, p, creator, 100)
    assert lo < comp.rand_pair_accuracy(y, p) < hi
    assert comp.rand_pair_ci(y, p, creator, 0) is None


def _label_rows(n=60, seed=31):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({f"{m}_log_rate": rng.normal(size=n) for m in METRICS3})


def test_composite_label_is_the_weighted_percentile_sum():
    tr = _label_rows()
    label = comp.fit_label(tr, METRICS3, W3)(tr)
    assert label.min() >= 0.0 and label.max() <= 1.0
    # all weight on shares -> the label orders rows exactly like shares does
    only_shares = comp.fit_label(tr, METRICS3, {"likes": 0, "comments": 0, "shares": 1})(tr)
    assert ts.spearman(only_shares, tr["shares_log_rate"].to_numpy()) == pytest.approx(1.0)


def test_compose_matches_engagement_scorer_weighting():
    rng = np.random.default_rng(37)
    P = rng.normal(size=(50, 3))
    norm = PercentileNormalizer().fit({m: P[:, i] for i, m in enumerate(METRICS3)})
    expect = sum(W3[m] * norm.transform_one(m, P[:, i]) for i, m in enumerate(METRICS3))
    np.testing.assert_allclose(comp.compose(P, norm, METRICS3, W3), expect)


def test_evaluate_composite_reports_both_accuracies_and_the_constraint():
    rng = np.random.default_rng(41)
    creator = pd.Series(np.repeat([f"c{i}" for i in range(30)], 4))
    y = rng.normal(size=120)
    out = comp.evaluate_composite(y, y + rng.normal(0, 0.3, 120), creator,
                                  {"min_creator_videos": 3}, 50)
    assert out["rand_pair"] > 0.7 and out["wc_pair"] > 0.7
    assert out["wc_pair_above_chance"] is True
    assert out["rand_pair_n"] == 120 * 119 // 2 and out["wc_pair_n"] == 30 * 6


# ---- the MiniLM block ---------------------------------------------------------
def test_dense_block_standardises_on_train_and_scales():
    rng = np.random.default_rng(43)
    Z = rng.normal(5.0, 3.0, size=(200, 4))
    block = DenseBlock(0.01).fit(Z)
    out = block.transform(Z)
    np.testing.assert_allclose(out.mean(0), 0.0, atol=1e-12)
    np.testing.assert_allclose(out.std(0), 0.01, rtol=1e-9)
    again = DenseBlock.from_state(block.state())
    np.testing.assert_allclose(again.transform(Z), out)


def test_embedder_pickles_settings_not_weights():
    e = SentenceEmbedder("some/encoder", revision="abc", max_length=64)
    e._model, e._tok = object(), object()          # pretend it was loaded
    loaded = pickle.loads(pickle.dumps(e))
    assert loaded._model is None and loaded._tok is None
    assert loaded.settings() == {"name": "some/encoder", "revision": "abc",
                                 "max_length": 64, "batch_size": 64}


def _fake_encode(self, texts):
    """Deterministic 4-d 'embedding': no torch, no download."""
    return np.array([[len(t), t.count(" "), t.count("#"), t.count("!")] for t in texts], float)


def _final_bundle():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    texts = [score_mod.render_script(score_mod.DEMO_SCRIPT), "[TRANSCRIPT] buy now!",
             "[HASHTAGS] #a #b\n[TRANSCRIPT] hello there friend", "[ON-SCREEN] wow"] * 5
    vec = TfidfVectorizer().fit(texts)
    Z = _fake_encode(None, texts)
    block = DenseBlock(0.01).fit(Z)
    X = stack_features(vec.transform(texts), block.transform(Z))
    Y = np.random.default_rng(47).normal(size=(len(texts), 3))
    ridge = Ridge(alpha=1.0).fit(X, Y)
    P = ridge.predict(X)
    return {"version": "scorer-final", "model_type": "tfidf_minilm", "vectorizer": vec,
            "ridge": ridge, "encoder": {"name": "fake/encoder", "revision": None,
                                        "max_length": 32, "batch_size": 8},
            "dense_block": block.state(),
            "normalizer": PercentileNormalizer().fit(
                {m: P[:, i] for i, m in enumerate(METRICS3)}),
            "metric_names": METRICS3, "text_variant": "no_caption",
            "target_variant": "creator_resid", "default_weights": W3}


def test_final_bundle_scores_a_script_through_tfidf_and_the_encoder(monkeypatch, tmp_path):
    monkeypatch.setattr(SentenceEmbedder, "encode", _fake_encode)
    path = tmp_path / "model.joblib"
    joblib.dump(_final_bundle(), path)
    scorer = score_mod.EngagementScorer(joblib.load(path))
    assert scorer.model_type == "tfidf_minilm" and scorer.embedder is not None
    out = scorer.score_script(score_mod.DEMO_SCRIPT)
    assert 0.0 <= out["score"] <= 1.0
    assert set(out["percentiles"]) == set(METRICS3)
    # the dense block is really used: changing only the embedding changes the output
    base = scorer.predict_raw(["[TRANSCRIPT] same words"])["shares"]
    monkeypatch.setattr(SentenceEmbedder, "encode", lambda self, t: _fake_encode(self, t) * 50)
    assert scorer.predict_raw(["[TRANSCRIPT] same words"])["shares"] != pytest.approx(base)


def test_v1_bundle_still_scores_without_an_encoder():
    b = _final_bundle()
    from sklearn.linear_model import Ridge
    X = b["vectorizer"].transform(["[TRANSCRIPT] a b", "[ON-SCREEN] c"] * 4)
    b["ridge"] = Ridge().fit(X, np.random.default_rng(53).normal(size=(8, 3)))
    for k in ("encoder", "dense_block", "model_type"):
        b.pop(k)
    scorer = score_mod.EngagementScorer(b)
    assert scorer.embedder is None and scorer.model_type == "tfidf"
    assert 0.0 <= scorer.score_script(score_mod.DEMO_SCRIPT)["score"] <= 1.0


# ---- W&B tracking is optional ------------------------------------------------
def test_tracking_is_off_without_a_key_and_never_raises(monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert tracking.tracking_mode() == "disabled"
    run = tracking.start_run({}, "x", "train-scorer", {})
    run.log({"a": 1})
    run.log_table("t", pd.DataFrame({"a": [1]}))
    run.log_files("n", "model", ["/does/not/exist"])
    run.summary_update({"a": 1})
    run.finish()


def test_tracking_mode_follows_key_and_explicit_mode(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "k")
    assert tracking.tracking_mode() == "online"
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert tracking.tracking_mode() == "offline"


def _fake_secret_manager(monkeypatch, key=None, error=None):
    """Stand in for google.auth so no test touches the network. Returns the requested URLs."""
    urls = []

    class Response:
        def raise_for_status(self):
            if error:
                raise error

        def json(self):
            return {"payload": {"data": base64.b64encode(key.encode()).decode()}}

    class Session:
        def __init__(self, creds):
            pass

        def get(self, url, timeout):
            urls.append(url)
            return Response()

    monkeypatch.setattr("google.auth.default", lambda scopes: ("creds", "tenant-project"))
    monkeypatch.setattr("google.auth.transport.requests.AuthorizedSession", Session)
    return urls


def test_secret_is_not_read_without_a_secret_name(monkeypatch):
    urls = _fake_secret_manager(monkeypatch, key="from-secret")
    monkeypatch.delenv("WANDB_API_KEY_SECRET", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    tracking.load_key_from_secret()
    assert urls == []
    assert "WANDB_API_KEY" not in os.environ


def test_existing_key_wins_over_the_secret(monkeypatch):
    urls = _fake_secret_manager(monkeypatch, key="from-secret")
    monkeypatch.setenv("WANDB_API_KEY_SECRET", "wandb-api-key")
    monkeypatch.setenv("WANDB_API_KEY", "from-env")
    tracking.load_key_from_secret()
    assert urls == []
    assert os.environ["WANDB_API_KEY"] == "from-env"


def test_key_is_read_from_the_secret_in_our_project(monkeypatch):
    urls = _fake_secret_manager(monkeypatch, key="from-secret\n")
    monkeypatch.setenv("WANDB_API_KEY_SECRET", "wandb-api-key")
    monkeypatch.setenv("GCP_PROJECT", "our-project")
    monkeypatch.setenv("WANDB_API_KEY", "")  # registers the name so monkeypatch removes it after
    tracking.load_key_from_secret()
    assert os.environ["WANDB_API_KEY"] == "from-secret"
    assert "/projects/our-project/secrets/wandb-api-key/" in urls[0]


def test_unreadable_secret_leaves_training_untracked(monkeypatch, capsys):
    _fake_secret_manager(monkeypatch, error=RuntimeError("403 secret-value-in-message"))
    monkeypatch.setenv("WANDB_API_KEY_SECRET", "wandb-api-key")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    tracking.load_key_from_secret()
    assert tracking.tracking_mode() == "disabled"
    out = capsys.readouterr().out
    assert "continuing untracked" in out
    assert "secret-value-in-message" not in out
