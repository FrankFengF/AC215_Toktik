"""Unit tests for M2.7 brief_builder. No network, no credentials, no API key."""

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from brief_builder.build_briefs import build_record, choose_videos, process_one
from brief_builder.generators import (
    AccessDenied,
    GeneratorError,
    LocalLLMGenerator,
    MockGenerator,
    ModelNotFound,
    TransientAPIError,
    classify_api_error,
    make_generator,
)
from brief_builder.prompts import (
    chunk_transcript,
    parse_payload,
    render_indexed_request,
    render_request,
    segments_from_starts,
)
from brief_builder.sampling import (
    apply_duration_band,
    cap_per_creator,
    filter_latin_script,
    select_videos,
)
from brief_builder.scripts import (
    assign_times,
    build_script,
    fidelity,
    latin_word_fraction,
    length_for_duration,
    tokens,
)
from shared.observed_score import add_observed_scores, variance_components

BANDS = {15: [11, 22], 30: [22, 45], 60: [45, 75]}
CFG_BB = {"duration_bands": BANDS, "n_train": 4, "n_val": 2, "n_test": 2,
          "max_hook_seconds": {15: 3, 30: 3, 60: 6}, "max_cta_seconds": {15: 3, 30: 4, 60: 6},
          "keep_all_marketing": True, "max_videos_per_creator": 2, "stratify_on": "shares",
          "tail_quota": 0.8, "scenes_per_length": {15: 2, 30: 3, 60: 4},
          "min_voiceover_recall": 0.8, "transcript_max_words": 400, "max_retries": 2,
          "review_sample_n": 3, "temperature": 0.2}
TRANSCRIPT = " ".join(f"word{i}" for i in range(60))


def segments(n_scenes=2, text="alpha beta gamma delta"):
    body = [{"role": "scene", "shot": f"shot {i}", "text": f"{text} {i}"} for i in range(n_scenes)]
    return [{"role": "hook", "shot": "open", "text": "stop scrolling"}, *body,
            {"role": "cta", "shot": "close", "text": "send this on"}]


# ---- duration band ----------------------------------------------------------
@pytest.mark.parametrize(("duration", "expected"), [
    (10.9, None), (11.0, 15), (21.9, 15), (22.0, 30), (44.9, 30),
    (45.0, 60), (74.9, 60), (75.0, None), (150.0, None),
])
def test_length_for_duration_bands(duration, expected):
    # Half-open bands: every duration lands in at most one, and >75 s is skipped
    # rather than squeezed into length_s=60 (docs/decisions.md 2026-10-23).
    assert length_for_duration(duration, BANDS) == expected


def test_apply_duration_band_drops_out_of_band_rows():
    df = pd.DataFrame({"duration_s": [5.0, 12.0, 30.0, 120.0], "video_id": list("abcd")})
    out, info = apply_duration_band(df, BANDS)
    assert list(out["video_id"]) == ["b", "c"]
    assert list(out["length_s"]) == [15, 30]
    assert info["rows_in"] == 4 and info["rows_out"] == 2


# ---- timing -----------------------------------------------------------------
def test_assign_times_covers_exactly_the_requested_length():
    spans = assign_times(segments(3), 30)
    assert spans[0][0] == 0.0
    assert spans[-1][1] == 30          # pinned, so estimated_duration_s == length_s
    for (s0, e0), (s1, _) in pairwise(spans):
        assert e0 >= s0 and s1 == e0   # contiguous and non-decreasing


def test_assign_times_is_proportional_to_words_spoken():
    segs = [{"role": "hook", "text": "a"}, {"role": "scene", "text": " ".join(["w"] * 9)},
            {"role": "cta", "text": "a"}]
    spans = assign_times(segs, 60)
    hook, scene = spans[0][1] - spans[0][0], spans[1][1] - spans[1][0]
    assert scene > hook * 5            # 9 words against 1


def test_assign_times_gives_an_empty_segment_a_nonzero_slice():
    spans = assign_times([{"role": "hook", "text": ""}, {"role": "scene", "text": "a b"},
                          {"role": "cta", "text": "c"}], 15)
    assert spans[0][1] > spans[0][0]


# ---- script assembly --------------------------------------------------------
def test_build_script_leaves_on_screen_text_empty():
    script = build_script(segments(3), 30, ["#a"])
    assert [s.on_screen_text for s in script.scenes] == ["", "", ""]
    assert [s.id for s in script.scenes] == [1, 2, 3]
    assert script.estimated_duration_s == 30
    assert script.cta.end_s == 30


@pytest.mark.parametrize("bad", [
    [{"role": "hook", "text": "a"}, {"role": "cta", "text": "b"}],          # no scene
    [{"role": "scene", "text": "a"}, {"role": "scene", "text": "b"},
     {"role": "cta", "text": "c"}],                                          # no hook
    [{"role": "hook", "text": "a"}, {"role": "scene", "text": "b"},
     {"role": "scene", "text": "c"}],                                        # no cta
])
def test_build_script_rejects_a_bad_segment_shape(bad):
    with pytest.raises(ValueError, match="hook"):
        build_script(bad, 30, [])


def test_build_script_rejects_an_empty_segment():
    segs = segments(2)
    segs[1]["text"] = "   "
    with pytest.raises(ValueError, match="needs text"):
        build_script(segs, 30, [])


# ---- fidelity: restructure, do not rewrite ----------------------------------
def test_fidelity_is_perfect_when_the_transcript_is_only_cut_up():
    words = TRANSCRIPT.split()
    segs = [{"role": "hook", "text": " ".join(words[:5])},
            {"role": "scene", "text": " ".join(words[5:40])},
            {"role": "cta", "text": " ".join(words[40:])}]
    f = fidelity(build_script(segs, 30, []), TRANSCRIPT, [])
    assert f["voiceover_recall"] == 1.0
    assert f["voiceover_precision"] == 1.0


def test_fidelity_precision_falls_when_the_model_invents_words():
    segs = segments(1, text="brand new invented marketing copy")
    f = fidelity(build_script(segs, 30, []), TRANSCRIPT, [])
    assert f["voiceover_precision"] == 0.0     # nothing came from the transcript
    assert f["voiceover_recall"] == 0.0


def test_fidelity_recall_falls_when_most_of_the_transcript_is_dropped():
    words = TRANSCRIPT.split()
    segs = [{"role": "hook", "text": words[0]}, {"role": "scene", "text": words[1]},
            {"role": "cta", "text": words[2]}]
    f = fidelity(build_script(segs, 30, []), TRANSCRIPT, [])
    assert f["voiceover_recall"] == pytest.approx(3 / 60)
    assert f["voiceover_precision"] == 1.0     # it invented nothing, it just dropped


def test_fidelity_flags_hashtags_the_video_never_had():
    script = build_script(segments(1), 30, ["#invented"])
    assert fidelity(script, TRANSCRIPT, ["real"])["hashtags_subset"] is False
    script = build_script(segments(1), 30, ["#real"])
    assert fidelity(script, TRANSCRIPT, ["real"])["hashtags_subset"] is True


def test_fidelity_counts_repeats_rather_than_distinct_words():
    # Saying one transcript word 60 times must not look like full coverage.
    segs = segments(1, text=" ".join(["word0"] * 60))
    assert fidelity(build_script(segs, 30, []), TRANSCRIPT, [])["voiceover_recall"] < 0.1


# ---- prompt / parsing -------------------------------------------------------
def test_render_request_contains_the_video_and_forbids_invention():
    row = {"description": "my caption", "hashtags": "#a #b", "duration_s": 30.0,
           "transcript": TRANSCRIPT}
    text = render_request(row, 30, 400, 3)
    assert "my caption" in text and "#a #b" in text
    assert "VERBATIM" in text
    assert "5 objects" in text                  # n_scenes + hook + cta
    assert "on-screen text" in text             # explicitly not asked for


def test_parse_payload_reads_json_wrapped_in_prose_or_fences():
    raw = '```json\n{"product": "p", "product_details": "d", "target_audience": "a", ' \
          '"tone": "bold", "segments": [{"role": "hook", "text": "h"}, ' \
          '{"role": "scene", "text": "s"}, {"role": "cta", "text": "c"}], ' \
          '"hashtags": ["#x"]}\n```'
    out = parse_payload(raw)
    assert out["brief"]["tone"] == "bold"
    assert [s["role"] for s in out["segments"]] == ["hook", "scene", "cta"]


def test_parse_payload_falls_back_on_an_invented_tone():
    data = {"product": "p", "product_details": "d", "target_audience": "a",
            "tone": "whimsical-yet-urgent", "hashtags": [],
            "segments": [{"role": "hook", "text": "h"}, {"role": "scene", "text": "s"},
                         {"role": "cta", "text": "c"}]}
    assert parse_payload(data)["brief"]["tone"] == "informative"


@pytest.mark.parametrize(("bad", "exc"), [
    ("no json here", TypeError),
    ({"segments": [{"role": "hook", "text": "h"}]}, ValueError),
    ({"segments": [{"role": "hook", "text": " "}, {"role": "scene", "text": "s"},
                   {"role": "cta", "text": "c"}]}, ValueError),
])
def test_parse_payload_rejects_unusable_answers(bad, exc):
    with pytest.raises(exc):
        parse_payload(bad)


# ---- mock generator ---------------------------------------------------------
def mock_row(video_id="v1", transcript=TRANSCRIPT):
    return pd.Series({"video_id": video_id, "description": "a nice caption here",
                      "hashtags": "#one #two", "transcript": transcript,
                      "duration_s": 30.0, "length_s": 30})


def test_mock_generator_is_deterministic_and_invents_nothing():
    a, _ = MockGenerator().generate(mock_row(), 30, 3)
    b, _ = MockGenerator().generate(mock_row(), 30, 3)
    assert a == b
    spoken = " ".join(s["text"] for s in a["segments"]).split()
    assert spoken == TRANSCRIPT.split()         # every word, in order, exactly once
    assert a["hashtags"] == ["#one", "#two"]


def test_mock_generator_refuses_a_transcript_it_cannot_cut():
    with pytest.raises(GeneratorError):
        MockGenerator().generate(mock_row(transcript="too short"), 30, 4)


def test_make_generator_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="not implemented"):
        make_generator(CFG_BB, "gpt5")


# ---- observed score ---------------------------------------------------------
def observed_frame():
    # 3 creators: one with 4 videos, one with 2, two with a single video each.
    rows = []
    for creator, n, base in [("a", 4, -2.0), ("b", 2, -3.0), ("c", 1, -1.0), ("d", 1, -4.0)]:
        for i in range(n):
            rows.append({"video_id": f"{creator}{i}", "creator": creator, "split": "train",
                         "shares_log_rate": base + 0.1 * i})
    return pd.DataFrame(rows)


def test_observed_score_is_not_degenerate_for_single_video_creators():
    df, stats = add_observed_scores(observed_frame(), ["shares"],
                                    {"observed_score": {"shrink_creator_mean": True}})
    singles = df[df["creator_n_videos"] == 1]
    assert len(singles) == 2
    # A plain creator residual would be exactly 0 for every one of these rows.
    assert (singles["shares_z"].abs() > 1e-6).all()
    assert not singles["creator_adjusted"].any()
    assert df[df["creator"] == "a"]["creator_adjusted"].all()
    assert stats["by_split"]["train"]["metrics"]["shares"]["shrinkage_lambda"] is not None


def test_observed_score_is_standardised_and_ranked():
    df, _ = add_observed_scores(observed_frame(), ["shares"], {})
    assert df["shares_z"].std() == pytest.approx(1.0, abs=1e-9)
    assert df["shares_pct"].between(0, 1).all()
    # pct must order the same way z does
    assert (df.sort_values("shares_z")["shares_pct"].diff().dropna() >= 0).all()


def test_observed_score_is_estimated_per_split():
    df = observed_frame()
    other = df.copy()
    other["split"] = "val"
    other["shares_log_rate"] += 10        # a wildly different baseline
    both, stats = add_observed_scores(pd.concat([df, other], ignore_index=True), ["shares"], {})
    assert set(stats["by_split"]) == {"train", "val"}
    # Shifting a whole split by a constant must not move its scores.
    tr = both[both.split == "train"]["shares_z"].to_numpy()
    va = both[both.split == "val"]["shares_z"].to_numpy()
    assert np.allclose(tr, va)


def test_variance_components_returns_none_without_repeat_creators():
    df = pd.DataFrame({"creator": ["a", "b"], "shares_log_rate": [-1.0, -2.0]})
    assert variance_components(df, "shares_log_rate") is None


def test_observed_score_needs_the_preprocess_column():
    with pytest.raises(KeyError, match="log_rate"):
        add_observed_scores(observed_frame(), ["likes"], {})


# ---- sampling ---------------------------------------------------------------
def sampling_frame(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "video_id": [f"v{i}" for i in range(n)],
        "creator": [f"c{i % 10}" for i in range(n)],
        "split": "train",
        "duration_s": 30.0,
        "shares_z": rng.normal(size=n),
        "is_marketing": [i % 20 == 0 for i in range(n)],
    })


def test_cap_per_creator_keeps_the_most_extreme():
    df = sampling_frame()
    out = cap_per_creator(df, "shares_z", 2, np.random.default_rng(0))
    assert (out.groupby("creator").size() <= 2).all()
    kept = df[df.video_id.isin(out.video_id)]
    assert kept["shares_z"].abs().mean() > df["shares_z"].abs().mean()


def test_select_videos_meets_the_quota_and_prefers_the_tails():
    df = sampling_frame(60)
    out, info = select_videos(df, 20, CFG_BB, np.random.default_rng(1))
    assert len(out) == 20 == info["selected"]
    assert out["video_id"].is_unique
    assert out["shares_z"].abs().mean() > df["shares_z"].abs().mean()
    assert info["stratify_on"] == "shares"


def test_select_videos_keeps_every_marketing_row():
    df = sampling_frame(60)
    _, info = select_videos(df, 20, CFG_BB, np.random.default_rng(1))
    assert info["marketing_kept"] == int(df["is_marketing"].sum())


def test_select_videos_returns_everything_when_the_quota_is_larger():
    df = sampling_frame(10)
    out, info = select_videos(df, 999, CFG_BB, np.random.default_rng(1))
    assert len(out) == 10 and info["available"] == 10


def test_select_videos_needs_the_observed_score():
    with pytest.raises(KeyError, match="observed_score"):
        select_videos(sampling_frame().drop(columns=["shares_z"]), 5, CFG_BB,
                      np.random.default_rng(0))


# ---- end to end on one row --------------------------------------------------
def full_row():
    return pd.Series({
        "video_id": "v1", "creator": "c1", "split": "train", "duration_s": 30.0,
        "length_s": 30, "description": "a caption", "hashtags": "#one #two",
        "sticker_text": "", "transcript": TRANSCRIPT, "transcript_words": 60,
        "web_url": "https://example.test/v1", "creator_n_videos": 3, "creator_adjusted": True,
        "shares": 10.0, "shares_rate": 0.01, "shares_log_rate": -2.0, "shares_adj": -0.1,
        "shares_z": -0.5, "shares_pct": 0.3,
    })


def test_process_one_builds_a_valid_record_in_mock_mode():
    record, failure = process_one(full_row(), MockGenerator(), ["shares"], CFG_BB)
    assert failure is None
    assert record.brief.length_s == 30
    assert record.script.estimated_duration_s == 30
    assert record.fidelity.voiceover_recall == 1.0
    assert record.gen.mode == "mock" and record.gen.attempts == 1
    assert record.metrics["shares"].z == -0.5


def test_process_one_reports_a_failure_instead_of_raising():
    class Broken:
        mode, name = "mock", "broken"

        def generate(self, row, length_s, n_scenes):
            raise GeneratorError("backend is down")

    record, failure = process_one(full_row(), Broken(), ["shares"], CFG_BB)
    assert record is None
    assert "backend is down" in failure["error"] and failure["video_id"] == "v1"


def test_a_rewritten_transcript_is_rejected_by_the_recall_gate():
    class Paraphraser:
        mode, name = "gemini", "fake"

        def generate(self, row, length_s, n_scenes, max_transcript_words=400,
                     max_hook_words=15):
            return {"brief": {"product": "p", "product_details": "d",
                              "target_audience": "a", "tone": "bold"},
                    "segments": segments(2, text="freshly written marketing prose"),
                    "hashtags": []}, {"input_tokens": 1, "output_tokens": 1}

    record, failure = process_one(full_row(), Paraphraser(), ["shares"], CFG_BB)
    assert record is None
    assert "voiceover_recall" in failure["error"]
    assert failure["attempts"] == CFG_BB["max_retries"] + 1   # it retried, then gave up


def test_a_transcript_copied_into_every_segment_is_rejected_by_the_precision_gate():
    # Seen from Qwen3-14B on the cluster: each segment held the whole transcript, so
    # recall was 1.0 and only precision (~1/n_segments) showed it.
    class Repeater:
        mode, name = "local", "fake"

        def generate(self, row, length_s, n_scenes, max_transcript_words=400,
                     max_hook_words=15):
            segs = [{"role": r, "shot": "", "text": row["transcript"]}
                    for r in ["hook", *["scene"] * n_scenes, "cta"]]
            return {"brief": {"product": "p", "product_details": "d",
                              "target_audience": "a", "tone": "bold"},
                    "segments": segs, "hashtags": []}, {"input_tokens": 1, "output_tokens": 1}

    record, failure = process_one(full_row(), Repeater(), ["shares"], CFG_BB)
    assert record is None
    assert "voiceover_precision" in failure["error"]


def test_build_record_drops_invented_hashtags_but_records_that_it_did():
    payload = {"brief": {"product": "p", "product_details": "d", "target_audience": "a",
                         "tone": "bold"},
               "segments": [{"role": "hook", "text": " ".join(TRANSCRIPT.split()[:5])},
                            {"role": "scene", "text": " ".join(TRANSCRIPT.split()[5:50])},
                            {"role": "cta", "text": " ".join(TRANSCRIPT.split()[50:])}],
               "hashtags": ["#one", "#invented"]}
    record = build_record(full_row(), payload, {"input_tokens": 0, "output_tokens": 0},
                          ["shares"], CFG_BB, "gemini", "fake", 1)
    assert record.script.hashtags == ["#one"]
    assert record.fidelity.hashtags_subset is False


def test_build_record_rejects_a_length_the_brief_cannot_express():
    row = full_row()
    row["length_s"] = 45                        # not one of schemas.LengthS
    with pytest.raises(ValidationError):
        build_record(row, {"brief": {"product": "p", "product_details": "", "target_audience": "",
                                     "tone": "bold"}, "segments": segments(2), "hashtags": []},
                     {"input_tokens": 0, "output_tokens": 0}, ["shares"], CFG_BB,
                     "mock", "mock", 1)


def test_choose_videos_scores_bands_and_samples():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "video_id": [f"v{i}" for i in range(n)], "creator": [f"c{i % 8}" for i in range(n)],
        "split": ["train"] * 30 + ["val"] * 5 + ["test"] * 5,
        # half the rows are outside every band and must be dropped
        "duration_s": [30.0 if i % 2 else 120.0 for i in range(n)],
        "is_marketing": False, "transcript": TRANSCRIPT,
        "shares_log_rate": rng.normal(-3, 0.5, n), "comments_log_rate": rng.normal(-2, 0.5, n),
        "likes_log_rate": rng.normal(-1, 0.5, n),
    })
    cfg = {"engagement": {"targets": ["likes", "comments", "shares"]},
           "brief_builder": CFG_BB, "observed_score": {}}
    out, metrics, info = choose_videos(df, cfg, rng)
    assert metrics == ["likes", "comments", "shares"]
    assert info["duration_band"]["rows_out"] == 20
    assert info["latin_script_filter"]["dropped"] == 0
    assert (out["duration_s"] == 30.0).all()
    assert set(out["split"]) <= {"train", "val", "test"}
    assert len(out) <= CFG_BB["n_train"] + CFG_BB["n_val"] + CFG_BB["n_test"]


# ---- non-Latin transcripts --------------------------------------------------
def test_tokens_are_unicode_not_ascii_only():
    # An ASCII-only pattern saw no words here and scored a faithful cut as
    # "rewritten" (recall 0.000) on 22 rows of the subset.
    assert tokens("رب دکھتا ہے یارا") == ["رب", "دکھتا", "ہے", "یارا"]
    assert tokens("돼지 오늘은 너") == ["돼지", "오늘은", "너"]


def test_fidelity_is_measurable_on_a_non_latin_transcript():
    urdu = "رب دکھتا ہے یارا میں کیا کروں ہے یارا"
    words = urdu.split()
    segs = [{"role": "hook", "text": " ".join(words[:2])},
            {"role": "scene", "text": " ".join(words[2:6])},
            {"role": "cta", "text": " ".join(words[6:])}]
    assert fidelity(build_script(segs, 15, []), urdu, [])["voiceover_recall"] == 1.0


@pytest.mark.parametrize(("text", "expected"), [
    ("all english words here", 1.0), ("رب دکھتا ہے یارا", 0.0), ("", 0.0),
    ("english رب english رب", 0.5),
])
def test_latin_word_fraction(text, expected):
    assert latin_word_fraction(text) == pytest.approx(expected)


def test_filter_latin_script_drops_non_english_speech():
    df = pd.DataFrame({"video_id": list("abc"),
                       "transcript": ["an english transcript", "رب دکھتا ہے یارا",
                                      "mostly english رب"]})
    out, info = filter_latin_script(df, 0.5)
    assert list(out["video_id"]) == ["a", "c"]
    assert info["dropped"] == 1


def test_filter_latin_script_can_be_switched_off():
    df = pd.DataFrame({"video_id": ["a"], "transcript": ["رب دکھتا"]})
    out, info = filter_latin_script(df, 0.0)
    assert len(out) == 1 and info["dropped"] == 0


def test_render_request_caps_the_hook_and_cta_in_words():
    # assign_times spreads the length by word count, so an unbounded hook becomes a
    # 15-second hook -- seen on the first real Gemini run.
    row = {"description": "c", "hashtags": "", "duration_s": 60.0, "transcript": TRANSCRIPT}
    text = render_request(row, 60, 400, 4, max_hook_words=12)
    assert "at most 12 words" in text
    assert "OPENING LINE" in text and "CLOSING LINE" in text


def test_assign_times_caps_the_hook_and_gives_the_time_to_the_scenes():
    # A 15-word hook on a 60 s video with a slow transcript worked out at ~9 s on
    # the real run; the plan puts the hook at 0-3 s.
    segs = [{"role": "hook", "text": " ".join(["w"] * 15)},
            *[{"role": "scene", "text": " ".join(["w"] * 30)} for _ in range(4)],
            {"role": "cta", "text": " ".join(["w"] * 10)}]
    uncapped = assign_times(segs, 60)
    capped = assign_times(segs, 60, max_hook_s=3, max_cta_s=4)
    assert uncapped[0][1] > 3                      # the problem
    assert capped[0][1] <= 3.0                     # the fix
    assert capped[-1][1] == 60                     # still exactly the requested length
    assert all(capped[i][1] == capped[i + 1][0] for i in range(len(capped) - 1))
    # the freed seconds went to the body, not off the end
    assert sum(e - s for s, e in capped[1:-1]) > sum(e - s for s, e in uncapped[1:-1])


def test_assign_times_cap_does_nothing_when_the_hook_is_already_short():
    segs = [{"role": "hook", "text": "two words"},
            {"role": "scene", "text": " ".join(["w"] * 100)},
            {"role": "cta", "text": "bye now"}]
    assert assign_times(segs, 60, 6, 6) == assign_times(segs, 60)


def test_build_script_passes_the_caps_through():
    segs = [{"role": "hook", "text": " ".join(["w"] * 20)},
            {"role": "scene", "text": " ".join(["w"] * 20)},
            {"role": "cta", "text": " ".join(["w"] * 20)}]
    script = build_script(segs, 30, [], max_hook_s=3, max_cta_s=4)
    assert script.hook.end_s <= 3.0
    assert script.cta.end_s - script.cta.start_s <= 4.0
    assert script.estimated_duration_s == 30


# ---- API errors: a 403 stops the run, a 429 / 5xx is retried ----------------
@pytest.mark.parametrize("code, exc", [(401, AccessDenied), (403, AccessDenied),
                                       (429, TransientAPIError), (503, TransientAPIError),
                                       (404, ModelNotFound), (400, GeneratorError)])
def test_classify_api_error(code, exc):
    assert type(classify_api_error(code, "x")) is exc


def test_process_one_lets_access_denied_stop_the_run():
    calls = []

    class Refused:
        mode, name = "gemini", "refused"

        def generate(self, row, length_s, n_scenes, **_):
            calls.append(1)
            raise AccessDenied("403: Request rejected")

    with pytest.raises(AccessDenied):
        process_one(full_row(), Refused(), ["shares"], CFG_BB)
    assert len(calls) == 1          # no per-video retries on a 403


def test_process_one_retries_a_transient_error_then_succeeds():
    class Flaky:
        mode, name = "gemini", "flaky"

        def __init__(self):
            self.n = 0

        def generate(self, row, length_s, n_scenes, **_):
            self.n += 1
            if self.n == 1:
                raise TransientAPIError("429: slow down")
            return MockGenerator().generate(row, length_s, n_scenes)

    record, failure = process_one(full_row(), Flaky(), ["shares"], {**CFG_BB, "backoff_s": 0})
    assert failure is None and record.gen.attempts == 2


# ---- local backend: an OpenAI-compatible server (vLLM / Ollama) --------------
@pytest.fixture
def fake_server():
    """A one-route /v1/chat/completions server; yields (base_url, seen_bodies, state)."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen, state = [], {"status": 200, "content": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": state["content"]}}],
                               "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
                              if state["status"] == 200 else {"error": "no such model"})
            self.send_response(state["status"])
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen, state
    server.shutdown()


def test_local_generator_sends_the_schema_and_reads_the_answer(fake_server):
    import json
    url, seen, state = fake_server
    # 60 words -> 12 chunks; the model only says where each segment starts.
    starts = [1, 3, 6, 9, 11]
    state["content"] = json.dumps({
        "product": "p", "product_details": "d", "target_audience": "a", "tone": "bold",
        "segments": [{"role": r, "start": s, "shot": "x"}
                     for r, s in zip(["hook", "scene", "scene", "scene", "cta"], starts)],
        "hashtags": ["#one"]})
    gen = LocalLLMGenerator(model="qwen-test", base_url=url)
    record, failure = process_one(full_row(), gen, ["shares"], CFG_BB)
    assert failure is None and record.gen.mode == "local" and record.gen.input_tokens == 11
    assert record.fidelity.voiceover_recall == 1.0
    assert record.fidelity.voiceover_precision == 1.0
    assert record.script.hook.text == "word0 word1 word2 word3 word4 word5 word6 word7 word8 word9"
    sent = seen[0]
    assert sent["model"] == "qwen-test"
    schema = sent["response_format"]["json_schema"]["schema"]
    assert "start" in schema["properties"]["segments"]["items"]["properties"]
    assert "[12] word55" in sent["messages"][1]["content"]
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_local_generator_stops_the_run_on_an_unknown_model(fake_server):
    url, seen, state = fake_server
    state["status"] = 404
    with pytest.raises(ModelNotFound):
        process_one(full_row(), LocalLLMGenerator(base_url=url), ["shares"], CFG_BB)
    assert len(seen) == 1


# ---- the indexed prompt (local mode) ----------------------------------------
CHUNKS = chunk_transcript(TRANSCRIPT, 400)          # 12 chunks of 5 words


def test_chunks_cover_the_transcript_once_in_order():
    assert len(CHUNKS) == 12 and " ".join(CHUNKS) == TRANSCRIPT


def test_segments_from_starts_cut_the_transcript_without_repeating_a_word():
    segs = segments_from_starts(CHUNKS, [{"start": s, "shot": "x"} for s in (1, 3, 7, 11)], 3)
    assert [s["role"] for s in segs] == ["hook", "scene", "scene", "cta"]
    assert " ".join(s["text"] for s in segs) == TRANSCRIPT


def test_segments_from_starts_repairs_instead_of_failing():
    # hook not at 1, a repeated start, one out of range, a non-number
    raw = [{"start": 4}, {"start": 3}, {"start": 3}, {"start": "x"}, {"start": 8},
           {"start": 99}, {"start": 11}]
    segs = segments_from_starts(CHUNKS, raw, 3)
    assert [s["role"] for s in segs] == ["hook", "scene", "scene", "cta"]
    assert " ".join(s["text"] for s in segs) == TRANSCRIPT


def test_segments_from_starts_caps_a_long_hook_and_cta():
    segs = segments_from_starts(CHUNKS, [{"start": s} for s in (1, 8, 9)], 3)
    assert len(segs[0]["text"].split()) == 15            # 3 chunks, the rest went to the scene
    assert len(segs[-1]["text"].split()) == 15
    assert " ".join(s["text"] for s in segs) == TRANSCRIPT


def test_segments_from_starts_rejects_fewer_than_three():
    with pytest.raises(ValueError):
        segments_from_starts(CHUNKS, [{"start": 1}, {"start": 1}, {"start": 1}], 3)


def test_indexed_request_numbers_the_chunks_and_asks_for_no_text():
    row = {**full_row().to_dict()}
    msg = render_indexed_request(row, 30, 400, 3)
    assert "[1] word0 word1 word2 word3 word4" in msg and "[12]" in msg
    assert "Do not copy any transcript text" in msg


# ---- checkpointing ------------------------------------------------------------
def test_a_killed_run_leaves_a_file_the_next_run_can_resume_from(tmp_path):
    from brief_builder.build_briefs import append_jsonl, latest_by_video, read_jsonl_tolerant

    path = str(tmp_path / "briefs.jsonl")
    append_jsonl({"video_id": "a", "n": 1}, path)
    append_jsonl({"video_id": "b", "n": 1}, path)
    append_jsonl({"video_id": "a", "n": 2}, path)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"video_id": "c", "n"')            # killed mid-write
    rows = latest_by_video(read_jsonl_tolerant(path))
    assert sorted((r["video_id"], r["n"]) for r in rows) == [("a", 2), ("b", 1)]
