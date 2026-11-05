"""
preprocess -> scorer training -> scoring, on a small generated raw table.

Runs each stage's real main() against local files, so the wiring between stages is
tested: file names, the modeling subset, the manifests and the saved bundle. The MiniLM
encoder is replaced by a fake, so this needs no torch and no download. How good the
model is belongs in metrics.json, not here.
Run: uv run pytest tests/integration/test_pipeline_stages.py -q
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from preprocess import preprocess as pp
from scorer import score as score_mod
from scorer import train_scorer as ts
from scorer.embed import SentenceEmbedder
from shared.config import load_config
from shared.subset import MODELING_FILE

VERSION = "testrun"
WORDS = [f"word{i}" for i in range(40)]
N_CREATORS, VIDEOS_PER_CREATOR = 40, 5


def _raw_row(vid, creator, rng, **overrides):
    views = int(rng.integers(10_000, 1_000_000))
    row = {
        "video_id": vid, "web_url": f"https://t/{vid}", "creator": creator,
        "transcript": " ".join(rng.choice(WORDS, size=30)),
        "description": "a caption about " + str(rng.choice(WORDS)),
        "hashtags": json.dumps(["skincare"]), "sticker_text": json.dumps([]),
        "engagement_metrics": json.dumps({
            "play_count": views, "like_count": int(views * rng.uniform(0.01, 0.2)),
            "comment_count": int(views * rng.uniform(0.001, 0.01)),
            "share_count": int(views * rng.uniform(0.001, 0.02)),
            "collect_count": int(views * rng.uniform(0.001, 0.01))}),
        "date_posted": "2024-03-27 05:50:09+00:00",
        "language": json.dumps({"desc_language": "en", "original_audio_language": "en"}),
        "duration_ms": 30_000, "is_ai_generated": False, "is_ad": False,
    }
    return {**row, **overrides}


def _raw_table():
    rng = np.random.default_rng(7)
    rows = [_raw_row(f"v{c}_{i}", f"creator{c}", rng)
            for c in range(N_CREATORS) for i in range(VIDEOS_PER_CREATOR)]
    # one row each that a filter must drop, and one the modeling subset must drop
    rows += [
        _raw_row("low_views", "creator0", rng, engagement_metrics=json.dumps(
            {"play_count": 10, "like_count": 1, "comment_count": 1, "share_count": 1,
             "collect_count": 1})),
        _raw_row("not_english", "creator0", rng, language=json.dumps(
            {"desc_language": "ko", "original_audio_language": "ko"})),
        _raw_row("ai_made", "creator0", rng, is_ai_generated=True),
        _raw_row("short_transcript", "creator0", rng, transcript="only three words"),
    ]
    return pd.DataFrame(rows)


def _point_at(monkeypatch, root):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setenv("DATA_VERSION", VERSION)
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.delenv("SAMPLE_N", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(SentenceEmbedder, "encode", _fake_encode)


def _fake_encode(self, texts):
    """Deterministic 4-d 'embedding': no torch, no download."""
    return np.array([[len(t), t.count(" "), t.count("word1"), t.count("word2")] for t in texts],
                    float)


def _train(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["train_scorer.py", "--no-bootstrap", "--no-wandb", *args])
    ts.main()


@pytest.fixture(scope="module")
def stages(tmp_path_factory):
    """Run preprocess and training once; the tests below read what they wrote."""
    root = tmp_path_factory.mktemp("data")
    raw_dir = root / "raw" / VERSION
    raw_dir.mkdir(parents=True)
    _raw_table().to_parquet(raw_dir / "metadata.parquet")
    with pytest.MonkeyPatch.context() as mp:
        _point_at(mp, root)
        pp.main()
        _train(mp)
    return root


@pytest.fixture
def env(stages, monkeypatch):
    _point_at(monkeypatch, stages)
    return stages


def _read_manifest(root, stage):
    return json.loads((root / stage / VERSION / "manifest.json").read_text())


# ---- 1. preprocess ----------------------------------------------------------
def test_preprocess_applies_every_filter(env):
    videos = pd.read_parquet(env / "processed" / VERSION / pp.OUTPUT_FILE)
    assert not {"low_views", "not_english", "ai_made"} & set(videos["video_id"])
    assert len(videos) == N_CREATORS * VIDEOS_PER_CREATOR + 1  # short_transcript stays here


def test_modeling_subset_requires_a_real_transcript(env):
    modeling = pd.read_parquet(env / "processed" / VERSION / MODELING_FILE)
    assert "short_transcript" not in set(modeling["video_id"])
    assert (modeling["transcript_words"] >= 15).all()
    assert len(modeling) == N_CREATORS * VIDEOS_PER_CREATOR


def test_preprocess_keeps_each_creator_in_one_split(env):
    videos = pd.read_parquet(env / "processed" / VERSION / pp.OUTPUT_FILE)
    assert set(videos["split"]) == {"train", "val", "test"}
    assert videos.groupby("creator")["split"].nunique().max() == 1


def test_preprocess_output_is_ready_for_the_scorer(env):
    videos = pd.read_parquet(env / "processed" / VERSION / pp.OUTPUT_FILE)
    for m in ("likes", "comments", "shares"):
        assert np.isfinite(videos[f"{m}_log_rate"]).all()
    assert videos["video_id"].is_monotonic_increasing  # the order the DVC md5 depends on


def test_preprocess_manifest_records_lineage_and_the_filter_funnel(env):
    manifest = _read_manifest(env, "processed")
    assert manifest["git_commit"] == "abc1234"
    assert manifest["input_version"] == f"raw/{VERSION}"
    counts = manifest["row_counts"]
    assert counts["parsed"] == N_CREATORS * VIDEOS_PER_CREATOR + 4
    assert counts["after_min_views"] == counts["parsed"] - 1
    assert counts["after_language"] == counts["parsed"] - 2
    assert counts["after_not_ai"] == counts["parsed"] - 3
    assert counts["modeling_rows"] == N_CREATORS * VIDEOS_PER_CREATOR


def test_preprocess_honours_sample_n(env, tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw" / VERSION
    raw_dir.mkdir(parents=True)
    _raw_table().to_parquet(raw_dir / "metadata.parquet")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("SAMPLE_N", "50")
    pp.main()
    assert _read_manifest(tmp_path, "processed")["row_counts"]["parsed"] == 50


# ---- 2. scorer training -----------------------------------------------------
def test_training_saves_the_deployed_model_and_a_manifest(env):
    out = env / "scorer" / VERSION
    assert {p.name for p in out.iterdir()} >= {ts.MODEL_FILE, ts.METRICS_FILE, "manifest.json"}
    bundle = joblib.load(out / ts.MODEL_FILE)
    assert bundle["model_type"] == load_config()["scorer"]["deploy_model"] == "tfidf_minilm"
    assert bundle["text_variant"] == "no_caption"
    assert bundle["target_variant"] == "creator_resid"
    manifest = _read_manifest(env, "scorer")
    assert manifest["git_commit"] == "abc1234"
    assert manifest["input_version"] == f"processed/{VERSION}"
    assert sum(manifest["row_counts"].values()) == N_CREATORS * VIDEOS_PER_CREATOR


def test_metrics_compare_every_rung_on_the_composite(env):
    metrics = json.loads((env / "scorer" / VERSION / ts.METRICS_FILE).read_text())
    assert metrics["selected"]["model_type"] == "tfidf_minilm"
    selected = metrics["selected"]["key"]
    rows = metrics["results"]
    assert {"mean", selected} <= set(rows)
    for split in ("val", "test"):
        assert 0.0 <= rows[selected]["composite"][split]["rand_pair"] <= 1.0
        # a constant prediction cannot order pairs, so the floor is exactly chance
        assert rows["mean"]["composite"][split]["rand_pair"] == pytest.approx(0.5)


def test_tfidf_can_be_restored_as_the_deployed_model(env, tmp_path, monkeypatch):
    cfg = load_config()
    cfg["scorer"]["deploy_model"] = "tfidf"
    monkeypatch.setattr(ts, "load_config", lambda: cfg)
    (tmp_path / "processed").symlink_to(env / "processed")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    _train(monkeypatch)
    bundle = joblib.load(tmp_path / "scorer" / VERSION / ts.MODEL_FILE)
    assert bundle["model_type"] == "tfidf" and "encoder" not in bundle
    assert score_mod.EngagementScorer(bundle).embedder is None


def test_unknown_deploy_model_stops_the_run(env, monkeypatch):
    cfg = load_config()
    cfg["scorer"]["deploy_model"] = "nonsense"
    monkeypatch.setattr(ts, "load_config", lambda: cfg)
    with pytest.raises(ValueError, match="deploy_model"):
        _train(monkeypatch)


def test_a_sample_that_empties_a_split_stops_the_run(env, tmp_path, monkeypatch):
    processed = tmp_path / "processed" / VERSION
    processed.mkdir(parents=True)
    source = env / "processed" / VERSION
    modeling = pd.read_parquet(source / MODELING_FILE)
    modeling[modeling["split"] != "val"].to_parquet(processed / MODELING_FILE)
    (processed / "manifest.json").write_text((source / "manifest.json").read_text())
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="'val' is empty"):
        _train(monkeypatch)


@pytest.mark.parametrize("flag,expected", [("--inspect", "=== columns ==="),
                                           ("--eb-diagnostic", "EB diagnostic")])
def test_diagnostic_flags_report_without_training(env, tmp_path, monkeypatch, capsys, flag,
                                                  expected):
    (tmp_path / "processed").symlink_to(env / "processed")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    _train(monkeypatch, flag)
    assert expected in capsys.readouterr().out
    assert not (tmp_path / "scorer").exists()


# ---- 3. scoring with the saved model ---------------------------------------
def test_saved_model_scores_a_script_from_the_default_path(env):
    scorer = score_mod.EngagementScorer.load()
    assert scorer.embedder is not None
    out = scorer.score_script(score_mod.DEMO_SCRIPT)
    assert 0.0 <= out["score"] <= 1.0
    assert set(out["percentiles"]) == {"likes", "comments", "shares"}
    assert out["model_output_units"] == "creator_resid"


def test_weights_change_the_score(env):
    scorer = score_mod.EngagementScorer.load()
    text = "[TRANSCRIPT] " + " ".join(WORDS)
    pct = scorer.predict_percentiles([text])
    only_likes = scorer.score_texts([text], {"likes": 1, "comments": 0, "shares": 0})
    assert only_likes[0] == pytest.approx(pct["likes"][0])


def test_score_cli_prints_a_score(env, monkeypatch, capsys):
    model = env / "scorer" / VERSION / ts.MODEL_FILE
    monkeypatch.setattr(sys, "argv", ["score.py", "--demo", "--model", str(model),
                                      "--optimize-for", "shares"])
    score_mod.main()
    assert 0.0 <= json.loads(capsys.readouterr().out)["score"] <= 1.0


def test_score_cli_renders_without_a_model(env, tmp_path, monkeypatch, capsys):
    script = tmp_path / "script.json"
    script.write_text(json.dumps(score_mod.DEMO_SCRIPT))
    monkeypatch.setattr(sys, "argv", ["score.py", "--script", str(script), "--render-only"])
    score_mod.main()
    assert "[TRANSCRIPT]" in capsys.readouterr().out
