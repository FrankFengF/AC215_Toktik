"""
Unit tests for M2.8 preference_builder (src/preference_builder/build_pairs.py).

Scope: arm-A pairs stay inside one split, have one length and scene count, respect the
within- and cross-creator thresholds and the 3-uses cap, put the higher composite on the
chosen side and differ only in spoken text; a mock briefs run is refused; the content filter
drops rows and reports categories only; the output is deterministic; main() writes the
contract's layout. Synthetic BriefRecord rows, no network, runs in the root env.
Run: uv run pytest tests/unit/test_preference_builder.py -q
"""

import json
import random
from collections import Counter

import pytest
import yaml

from preference_builder import build_pairs as bp
from shared.prompt_template import render_messages
from shared.schemas import BriefRecord, PreferencePair
from shared.train_format import render_target

CFG = {
    "preference_builder": {
        "briefs_version": "v1", "apply_content_filter": True, "seed": 42,
        "max_pairs_per_video": 3,
        "arm_a": {"same_length": True, "within_creator_min_gap": 0.2,
                  "cross_creator_min_gap": 0.4, "cross_creator_min_cosine": 0.3},
        "arm_b": {"chosen_top_fraction": 0.4},
    },
    "scorer": {"default_weights": {"likes": 0.2, "comments": 0.3, "shares": 0.5}},
    "content_filter": {"enabled": True,
                       "block": ["sexual", "hate", "extremism", "self_harm", "hard_drugs"],
                       "count_only": ["profanity"], "redact": ["email", "phone", "url", "handle"]},
}
REAL = {"params": {"mode": "local"}}
SCENES = {15: 2, 30: 3, 60: 4}
# Briefs with no content word in common: TF-IDF cosine 0 between any two of them.
TOPICS = ["vitamin serum glowing skin", "trail running shoes marathon",
          "sourdough bread baking starter", "budget travel backpacking europe",
          "guitar chords beginner lesson", "puppy training leash walking",
          "office chair posture ergonomic", "vegan protein smoothie recipe"]


def record(vid, creator, score, split="train", length_s=30, product=None, n_scenes=None,
           spoken="plain words", hashtags=("#fyp",), mode="local"):
    """A valid briefs.jsonl row whose composite is exactly `score` (all three pct equal)."""
    n = n_scenes or SCENES[length_s]
    step = length_s / (n + 2)
    script = {
        "hook": {"start_s": 0.0, "end_s": step, "text": f"hook {vid} {spoken}"},
        "scenes": [{"start_s": step * (k + 1), "end_s": step * (k + 2), "id": k + 1,
                    "shot": f"shot {vid} {k}", "voiceover": f"{spoken} {vid} scene {k}",
                    "on_screen_text": "sticker"} for k in range(n)],
        "cta": {"start_s": step * (n + 1), "end_s": float(length_s), "text": f"follow {vid}"},
        "estimated_duration_s": float(length_s), "hashtags": list(hashtags),
    }
    metric = {"count": 10.0, "rate": 0.1, "log_rate": -1.0, "adj": 0.0, "z": 0.0, "pct": score}
    return {
        "video_id": vid, "creator": creator, "split": split, "duration_s": float(length_s),
        # default product: one token of its own, so TF-IDF finds it similar to nothing
        "brief": {"product": product or "item" + vid.replace("-", ""), "product_details": "",
                  "target_audience": "", "tone": "playful", "tone_custom": None,
                  "length_s": length_s, "optimize_for": "shares"},
        "script": script,
        "metrics": {m: dict(metric) for m in ("likes", "comments", "shares")},
        "creator_n_videos": 2, "creator_adjusted": True,
        "source": {"transcript_words": 20, "had_sticker_text": False,
                   "hashtags": list(hashtags), "web_url": ""},
        "fidelity": {"voiceover_recall": 1.0, "voiceover_precision": 1.0,
                     "hashtags_subset": True, "on_screen_source": "empty"},
        "gen": {"mode": mode, "model": "test", "attempts": 1},
    }


def pairs_of(out, split="train"):
    return out["files"][f"armA/{split}.jsonl"]


def vid_pairs(out, split="train"):
    return {(p["meta"]["chosen_vid"], p["meta"]["rejected_vid"]) for p in pairs_of(out, split)}


def mixed_rows():
    """Every split, every length, several creators, both tiers."""
    rows = []
    for split, n_creators in (("train", 12), ("val", 5), ("test", 5)):
        for c in range(n_creators):
            for k, length_s in enumerate((15, 30, 60, 30)):
                score = ((c * 7 + k * 3) % 20) / 20 + 0.02
                rows.append(record(f"{split}-{c}-{k}", f"{split}-creator{c}", score, split,
                                   length_s, product=TOPICS[(c + k) % 3]))
    return rows


# ---- 1. arm A: where pairs may come from --------------------------------------------
def test_pairs_never_cross_splits():
    # same creator, same length, huge gap -- but one row in train, one in val
    rows = [record("t1", "c", 0.9, "train"), record("v1", "c", 0.1, "val"),
            *mixed_rows()]
    out = bp.build(rows, REAL, CFG)
    by_vid = {r["video_id"]: r["split"] for r in rows}
    assert ("t1", "v1") not in vid_pairs(out, "train")
    for split in bp.SPLITS:
        assert pairs_of(out, split), split
        for p in pairs_of(out, split):
            m = p["meta"]
            assert m["split"] == split
            assert by_vid[m["chosen_vid"]] == by_vid[m["rejected_vid"]] == split


def test_pairs_have_one_length_and_one_scene_count():
    rows = [record("a15", "c", 0.9, length_s=15), record("a30", "c", 0.1, length_s=30),
            record("b60", "d", 0.9, length_s=60), record("b60x", "d", 0.1, length_s=60,
                                                          n_scenes=3),
            record("e30", "e", 0.9), record("e30b", "e", 0.1)]
    out = bp.build(rows, REAL, CFG)
    # different length_s, and same length_s with a different scene count: no pair
    assert vid_pairs(out) == {("e30", "e30b")}
    for p in pairs_of(out):
        c, r = json.loads(p["chosen"]), json.loads(p["rejected"])
        assert len(c["scenes"]) == len(r["scenes"])
        assert c["estimated_duration_s"] == r["estimated_duration_s"] == p["meta"]["length_s"]


def test_identical_spoken_text_is_never_a_pair():
    # two videos on one trending sound: same words, so after share_non_spoken no preference
    rows = [record("x1", "c", 0.9, spoken="same sound"), record("x2", "c", 0.1, spoken="same sound")]
    for r in rows:   # make the spoken text truly identical (record() puts the id in it)
        r["script"]["hook"]["text"] = "hook"
        r["script"]["cta"]["text"] = "follow"
        for k, s in enumerate(r["script"]["scenes"]):
            s["voiceover"] = f"same sound scene {k}"
    out = bp.build(rows, REAL, CFG)
    assert pairs_of(out) == []


def test_one_scene_scripts_are_dropped_everywhere():
    # the generation schema allows 2-5 scenes, so a 1-scene target teaches an impossible shape
    rows = [record("one", "c", 0.9, length_s=15, n_scenes=1),
            record("one2", "c", 0.1, length_s=15, n_scenes=1),
            record("two", "d", 0.9, length_s=15), record("two2", "d", 0.1, length_s=15)]
    out = bp.build(rows, REAL, CFG)
    assert vid_pairs(out) == {("two", "two2")}
    assert {r["video_id"] for r in out["files"]["sft/train.jsonl"]} == {"two", "two2"}
    assert out["stats"]["scene_count_filter"]["dropped"]["train"] == 2


# ---- 2. arm A: thresholds ----------------------------------------------------------
def test_within_creator_gap_threshold():
    rows = [record("a1", "a", 0.69, product=TOPICS[0]), record("a2", "a", 0.50,
                                                                product=TOPICS[1]),
            record("b1", "b", 0.71, product=TOPICS[2]), record("b2", "b", 0.50,
                                                                product=TOPICS[3])]
    out = bp.build(rows, REAL, CFG)
    # gap 0.19 within creator a: no pair; gap 0.21 within creator b: a pair. Briefs differ,
    # and within-creator pairs do not need similar briefs.
    assert vid_pairs(out) == {("b1", "b2")}
    assert pairs_of(out)[0]["meta"]["pair_tier"] == "within_creator"


def test_cross_creator_needs_gap_0_4_and_similar_briefs():
    same = "vitamin serum glowing skin for students"
    rows = [
        # 15 s: similar briefs, gap 0.45 -> pair
        record("x1", "x", 0.90, length_s=15, product=same),
        record("y1", "y", 0.45, length_s=15, product=same),
        # 30 s: similar briefs, gap 0.35 -> no pair (would be enough within a creator)
        record("x2", "x", 0.90, length_s=30, product=same),
        record("y2", "y", 0.55, length_s=30, product=same),
        # 60 s: gap 0.8 but unrelated briefs -> no pair
        record("x3", "x", 0.90, length_s=60, product=TOPICS[1]),
        record("y3", "y", 0.10, length_s=60, product=TOPICS[2]),
    ]
    out = bp.build(rows, REAL, CFG)
    assert vid_pairs(out) == {("x1", "y1")}
    m = pairs_of(out)[0]["meta"]
    assert m["pair_tier"] == "cross_creator" and m["rejected_creator"] == "y"
    assert m["brief_sim"] >= 0.3 and m["margin"] >= 0.4


def test_a_video_is_in_at_most_three_pairs_larger_margins_first():
    lows = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]         # no two of them 0.2 apart
    rows = [record("hub", "h", 0.95)]
    rows += [record(f"low{k}", "h", s) for k, s in enumerate(lows)]
    out = bp.build(rows, REAL, CFG)
    pairs = pairs_of(out)
    assert len(pairs) == 3
    assert {p["meta"]["chosen_vid"] for p in pairs} == {"hub"}
    assert {p["meta"]["rejected_vid"] for p in pairs} == {"low0", "low1", "low2"}
    out = bp.build(mixed_rows(), REAL, CFG)
    for split in bp.SPLITS:
        uses = Counter(v for p in pairs_of(out, split)
                       for v in (p["meta"]["chosen_vid"], p["meta"]["rejected_vid"]))
        assert max(uses.values()) <= 3


def test_chosen_scores_higher_and_rows_validate():
    out = bp.build(mixed_rows(), REAL, CFG)
    n = 0
    for split in bp.SPLITS:
        for p in pairs_of(out, split):
            m = PreferencePair.model_validate(p).meta
            assert m.arm == "A" and m.label == "composite" and m.prompt_version == "v2"
            assert m.chosen_score > m.rejected_score
            assert m.margin == pytest.approx(m.chosen_score - m.rejected_score)
            assert m.margin >= (0.2 if m.pair_tier == "within_creator" else 0.4) - 1e-12
            n += 1
    assert n > 10


def test_pair_differs_only_in_spoken_text():
    chosen = record("c1", "a", 0.9, spoken="great words", hashtags=("#glow", "#serum"))
    rejected = record("r1", "a", 0.2, spoken="other talk", hashtags=("#meh",))
    rejected["brief"]["product"] = "something else entirely"
    out = bp.build([chosen, rejected], REAL, CFG)
    (p,) = pairs_of(out)
    assert p["prompt"] == render_messages(chosen["brief"])
    assert p["prompt_swapped"] == render_messages(rejected["brief"])
    assert p["chosen"] == render_target(chosen["script"])
    c, r = json.loads(p["chosen"]), json.loads(p["rejected"])
    # spoken text is the rejected video's own; hashtags and shots are the chosen one's
    assert bp.spoken_text(r) == bp.spoken_text(rejected["script"])
    assert bp.spoken_text(c) != bp.spoken_text(r)
    assert r["hashtags"] == c["hashtags"] == ["#glow", "#serum"]
    assert [s["shot"] for s in r["scenes"]] == [s["shot"] for s in c["scenes"]]
    assert all(s["on_screen_text"] == "" for s in c["scenes"] + r["scenes"])

    def without_spoken(d):
        d = json.loads(json.dumps(d))
        for part in (d["hook"], d["cta"], *d["scenes"]):
            for key in ("text", "voiceover", "start_s", "end_s"):
                part.pop(key, None)
        return d

    assert without_spoken(c) == without_spoken(r)


# ---- 3. input checks ---------------------------------------------------------------
def test_refuses_a_mock_briefs_run():
    rows = mixed_rows()
    with pytest.raises(bp.RefusedInput, match="mock"):
        bp.build(rows, {"params": {"mode": "mock"}}, CFG)
    rows[3]["gen"]["mode"] = "mock"
    with pytest.raises(bp.RefusedInput, match="mock"):
        bp.build(rows, REAL, CFG)


def test_content_filter_drops_rows_and_counts_categories_only():
    bad_brief = record("bad1", "a", 0.9, product="free porn here")
    bad_voice = record("bad2", "b", 0.9, spoken="I want to kill myself", split="val")
    bad_tag = record("bad3", "c", 0.9, hashtags=("#porn",))
    swear = record("swear", "a", 0.1, spoken="this is the shit")
    rows = [bad_brief, bad_voice, bad_tag, swear, *mixed_rows()]
    out = bp.build(rows, REAL, CFG)
    kept = {r["video_id"] for f in ("sft/train.jsonl", "sft/val.jsonl")
            for r in out["files"][f]}
    assert {"bad1", "bad2", "bad3"}.isdisjoint(kept) and "swear" in kept
    cf = out["extra"]["content_filter"]
    assert cf["train"]["dropped"] == 2 and cf["train"]["by_category"] == {"sexual": 2}
    assert cf["val"]["dropped"] == 1 and cf["val"]["by_category"] == {"self_harm": 1}
    assert cf["test"]["dropped"] == 0
    assert cf["train"]["count_only"] == {"profanity": 1}       # counted, not dropped
    assert out["row_counts"]["content_filter_dropped"] == 3
    report = json.dumps([out["stats"]["content_filter"], out["extra"]["content_filter"]])
    for word in ("porn", "kill", "shit"):                       # never the matched words
        assert word not in report
    # the switch in config turns it off
    off = {**CFG, "preference_builder": {**CFG["preference_builder"],
                                         "apply_content_filter": False}}
    assert bp.build(rows, REAL, off)["row_counts"]["content_filter_dropped"] == 0


# ---- 4. other outputs ---------------------------------------------------------------
def test_sft_arm_b_and_eval_rows():
    rows = mixed_rows()
    out = bp.build(rows, REAL, CFG)
    f = out["files"]
    assert {r["split"] for r in f["sft/train.jsonl"]} == {"train"}
    assert len(f["sft/train.jsonl"]) == 48 and len(f["sft/val.jsonl"]) == 20
    row = f["sft/train.jsonl"][0]
    src = next(r for r in rows if r["video_id"] == row["video_id"])
    assert row["completion"] == render_target(src["script"])
    assert row["prompt"] == render_messages(src["brief"])

    arm_b = f["armB_chosen/train.jsonl"]
    train = sorted((r["composite"] for r in f["sft/train.jsonl"]), reverse=True)
    assert len(arm_b) == round(0.4 * 48)
    assert min(r["composite"] for r in arm_b) >= train[len(arm_b) - 1]
    assert all(r["chosen"] == render_target(r["chosen_script"]) for r in arm_b)

    evals = f["eval_briefs/test.jsonl"]
    assert len(evals) == 5                                   # 5 test creators < 80
    assert len({r["creator"] for r in evals}) == 5
    assert all(r["video_id"].startswith("test-") for r in evals)


def test_build_is_deterministic_and_ignores_input_order():
    rows = mixed_rows()
    a = bp.build(rows, REAL, CFG)
    shuffled = list(rows)
    random.Random(0).shuffle(shuffled)
    b = bp.build(json.loads(json.dumps(shuffled)), REAL, CFG)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---- 5. main(): files where the contract says --------------------------------------
@pytest.fixture
def briefs_dir(tmp_path, monkeypatch):
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(yaml.safe_dump(CFG))
    monkeypatch.setenv("CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("PREFS_VERSION", "vtest")
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    d = tmp_path / "data" / "briefs" / "v1"
    d.mkdir(parents=True)
    (d / "briefs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mixed_rows()))
    return tmp_path


def test_main_writes_the_contract_layout(briefs_dir):
    (briefs_dir / "data/briefs/v1/manifest.json").write_text(json.dumps(
        {"stage": "brief_builder", "params": {"mode": "local", "model": "Qwen/Qwen3-14B"}}))
    bp.main()
    out = briefs_dir / "data" / "prefs" / "vtest"
    for rel in [*bp.OUT_FILES, "stats.json", "manifest.json"]:
        assert (out / rel).exists(), rel
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["stage"] == "preference_builder"
    assert manifest["input_version"] == "briefs/v1" and manifest["data_version"] == "vtest"
    assert set(manifest["extra"]["armA_pairs"]) == set(bp.SPLITS)
    assert manifest["extra"]["content_filter"]["train"]["rows_in"] == 48
    for split in bp.SPLITS:
        for line in (out / f"armA/{split}.jsonl").read_text().splitlines():
            PreferencePair.model_validate_json(line)
    stats = json.loads((out / "stats.json").read_text())
    assert 0 < len(stats["armA_sample_pairs"]) <= bp.N_SAMPLE_PAIRS
    sample = stats["armA_sample_pairs"][0]
    assert len(sample["chosen_spoken"]) <= bp.SNIPPET_CHARS
    assert 0 <= stats["armA"]["train"]["length_bias"]["all"]["chosen_longer"] <= 1


def test_main_refuses_a_mock_run_and_writes_nothing(briefs_dir):
    (briefs_dir / "data/briefs/v1/manifest.json").write_text(json.dumps(
        {"stage": "brief_builder", "params": {"mode": "mock"}}))
    with pytest.raises(SystemExit) as e:
        bp.main()
    assert e.value.code == 2
    assert not (briefs_dir / "data" / "prefs").exists()


def test_synthetic_rows_are_valid_brief_records():
    for r in mixed_rows():
        BriefRecord.model_validate(r)
