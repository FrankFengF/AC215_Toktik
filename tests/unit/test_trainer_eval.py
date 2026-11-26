"""
Unit tests for the M4 evaluation: trainer/eval_stats.py and the pure parts of
trainer/eval_pairs.py and trainer/eval_generate.py.

Scope: the creator bootstrap (all-correct vs coin-flip, cluster rules, tier split), the spoken
token mask, distinct-n, the format checks on valid and broken scripts, the Ollama request body
(it must equal what api_service/model_client.py sends) and reply parsing, the CTA-blanked score,
and the eval_generate ollama path end to end against a faked Ollama. No torch needed.
Run: uv run pytest tests/unit/test_trainer_eval.py -q
"""

import copy
import io
import json
import re

import numpy as np
import pytest

from api_service import model_client
from shared.config import load_config
from shared.prompt_template import render_messages
from shared.schemas import PreferencePair, script_generation_schema
from shared.train_format import render_target, share_non_spoken, spoken_spans
from trainer import eval_generate, eval_pairs
from trainer.eval_stats import (
    DEFAULT_HOOK_CAP_S,
    accuracy,
    aggregate_format,
    cluster_bootstrap,
    distinct_n,
    diversity,
    format_metrics,
    hook_caps_from_config,
    overlap_mask,
    pair_clusters,
    pair_correct,
    pair_report,
    report_header,
    spoken_text,
)

CFG = load_config()

SCRIPT = {
    "hook": {"start_s": 0.0, "end_s": 2.5, "text": "Stop scrolling, this serum is wild"},
    "scenes": [
        {"start_s": 2.5, "end_s": 12.0, "id": 1, "shot": "close up of the bottle",
         "voiceover": "I tried vitamin C for a week.", "on_screen_text": ""},
        {"start_s": 12.0, "end_s": 20.0, "id": 2, "shot": "mirror selfie",
         "voiceover": "No filter, just glow.", "on_screen_text": ""},
        {"start_s": 20.0, "end_s": 26.0, "id": 3, "shot": "price tag",
         "voiceover": "Under twenty five dollars.", "on_screen_text": ""},
    ],
    "cta": {"start_s": 26.0, "end_s": 30.0, "text": "Send this to your skincare bestie"},
    "estimated_duration_s": 30.0,
    "hashtags": ["#skincare", "#glowup"],
}
BRIEF = {"product": "Glow serum", "product_details": "Vitamin C serum under $25",
         "target_audience": "students", "tone": "playful", "tone_custom": None,
         "length_s": 30, "optimize_for": "shares"}


def variant(**changes):
    """A copy of SCRIPT with dotted-path changes, e.g. variant(**{"hook.end_s": 4})."""
    s = copy.deepcopy(SCRIPT)
    for path, value in changes.items():
        obj = s
        *head, last = path.split(".")
        for k in head:
            obj = obj[int(k)] if k.isdigit() else obj[k]
        obj[int(last) if last.isdigit() else last] = value
    return s


def raw(script):
    """Model-style output: minified JSON, on_screen_text kept as given (not render_target)."""
    return json.dumps(script, separators=(",", ":"))


# =============================================================================
# 1. Accuracy and the creator bootstrap
# =============================================================================
def test_pair_correct_counts_ties_as_half():
    assert pair_correct([2.0, -1.0, 0.0]).tolist() == [1.0, 0.0, 0.5]
    assert accuracy([1, 1, -1, 0]) == pytest.approx(0.625)
    assert accuracy([]) is None


def test_bootstrap_all_correct_is_a_point_ci_that_excludes_half():
    creators = [f"c{i // 3}" for i in range(60)]
    r = cluster_bootstrap(np.ones(60), creators, n_boot=500, seed=1, null=0.5)
    assert r["estimate"] == r["ci_low"] == r["ci_high"] == 1.0
    assert r["n"] == 60 and r["n_clusters"] == 20
    assert r["ci_excludes_null"] and r["p_boot"] == 0.0


def test_bootstrap_coin_flip_ci_contains_half():
    values = np.random.default_rng(0).permutation(np.repeat([0.0, 1.0], 200))
    creators = [f"c{i // 2}" for i in range(400)]
    r = cluster_bootstrap(values, creators, n_boot=2000, seed=3, null=0.5)
    assert r["ci_low"] < 0.5 < r["ci_high"]
    assert not r["ci_excludes_null"]
    assert 0.02 < r["ci_high"] - r["ci_low"] < 0.2      # about +-0.05 for 400 pairs


def test_bootstrap_detects_a_real_signal():
    rng = np.random.default_rng(1)
    values = (rng.random(300) < 0.75).astype(float)
    r = cluster_bootstrap(values, [str(i) for i in range(300)], n_boot=2000, seed=0, null=0.5)
    assert r["ci_excludes_null"] and r["ci_low"] > 0.6


def test_bootstrap_resamples_whole_creators():
    # 20 creators x 10 pairs, each creator all right or all wrong: the effective sample is 20,
    # so the creator CI must be much wider than the same values treated as 200 independent pairs
    values = np.repeat([1.0, 0.0] * 10, 10)
    by_creator = [f"c{i // 10}" for i in range(200)]
    singletons = [str(i) for i in range(200)]
    wide = cluster_bootstrap(values, by_creator, n_boot=2000, seed=0)
    narrow = cluster_bootstrap(values, singletons, n_boot=2000, seed=0)
    assert wide["estimate"] == narrow["estimate"] == 0.5
    assert (wide["ci_high"] - wide["ci_low"]) > 2.5 * (narrow["ci_high"] - narrow["ci_low"])


def test_bootstrap_is_seeded_and_handles_edges():
    v, c = [1, 0, 1, 1], ["a", "a", "b", "c"]
    assert cluster_bootstrap(v, c, seed=5) == cluster_bootstrap(v, c, seed=5)
    empty = cluster_bootstrap([], [])
    assert empty["n"] == 0 and empty["estimate"] is None and empty["ci_low"] is None
    one = cluster_bootstrap([1, 0, 1], ["a", "a", "a"], n_boot=100)
    assert one["ci_low"] == one["ci_high"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        cluster_bootstrap([1, 0], ["a"])


def test_cluster_rules():
    chosen = ["a", "b", "d", "e", "a"]
    rejected = ["a", "c", "c", "f", None]
    assert pair_clusters(chosen, rejected, "chosen") == chosen
    conn = pair_clusters(chosen, rejected, "connected")
    # b-c and d-c are linked through c; e-f is its own component; a stays alone
    assert conn[1] == conn[2] and conn[0] == conn[4] and conn[3] != conn[1]
    assert len({conn[0], conn[1], conn[3]}) == 3
    with pytest.raises(ValueError):
        pair_clusters(chosen, rejected, "video")


def test_pair_report_splits_by_tier():
    tiers = ["within_creator"] * 6 + ["cross_creator"] * 4
    margins = [0.3] * 6 + [-0.2] * 4
    chosen = [f"c{i}" for i in range(10)]
    rejected = chosen[:6] + ["x", "y", "z", "w"]
    r = pair_report(margins, tiers, chosen, rejected, n_boot=200, seed=0)
    assert r["cluster_rule"] == "chosen_creator"
    assert r["accuracy"]["estimate"] == pytest.approx(0.6)
    assert r["by_tier"]["within_creator"]["accuracy"]["estimate"] == 1.0
    assert r["by_tier"]["cross_creator"]["accuracy"]["estimate"] == 0.0
    assert r["by_tier"]["cross_creator"]["mean_margin"]["estimate"] == pytest.approx(-0.2)
    assert r["by_tier"]["within_creator"]["accuracy"]["n"] == 6
    assert r["mean_margin"]["estimate"] == pytest.approx((6 * 0.3 - 4 * 0.2) / 10)
    assert r["accuracy_connected_clusters"]["n_clusters"] == 10


# =============================================================================
# 2. Spoken tokens
# =============================================================================
def test_overlap_mask_marks_exactly_the_spoken_tokens():
    target = render_target(SCRIPT)
    spans = spoken_spans(target)
    # a toy tokenizer: words, punctuation runs and quotes, with character offsets
    offsets = [m.span() for m in re.finditer(r"\w+|[^\w\s]+|\s+", target)]
    mask = overlap_mask(offsets, spans)
    spoken = "".join(target[s:e] for (s, e), m in zip(offsets, mask, strict=True) if m)
    for value in ("Stop scrolling", "vitamin C", "skincare bestie"):
        assert value in spoken
    assert "mirror" not in spoken and "glowup" not in spoken and "hook" not in spoken
    # a token straddling a span edge counts; a zero-width token never does
    assert overlap_mask([(0, 5), (4, 6), (6, 6)], [(5, 10)]) == [False, True, False]


# =============================================================================
# 3. Diversity
# =============================================================================
def test_distinct_n():
    texts = ["A b c", "a B d"]
    assert distinct_n(texts, 1) == pytest.approx(4 / 6)
    assert distinct_n(texts, 2) == pytest.approx(3 / 4)      # ab, bc, ab, bd
    assert distinct_n(["a", "b"], 2) == 0.0                  # n-grams never cross texts
    assert distinct_n([], 1) == 0.0
    assert distinct_n(["same words here"] * 5, 2) == pytest.approx(2 / 10)
    d = diversity(["it's a test", "it's a test"])
    assert d["n_texts"] == 2 and d["n_words"] == 6 and d["distinct_1"] == pytest.approx(0.5)


def test_spoken_text_is_hook_voiceovers_cta():
    t = spoken_text(SCRIPT)
    assert t.startswith("Stop scrolling") and t.endswith("skincare bestie")
    assert "mirror selfie" not in t and "#skincare" not in t


# =============================================================================
# 4. Format checks
# =============================================================================
def test_hook_caps_match_config():
    assert hook_caps_from_config(CFG) == DEFAULT_HOOK_CAP_S
    assert DEFAULT_HOOK_CAP_S == {15: 3.0, 30: 3.0, 60: 6.0}


def test_format_metrics_valid_target():
    m = format_metrics(render_target(SCRIPT), 30, output_tokens=123)
    assert m["json_valid"] and m["schema_valid"] and m["error"] is None
    assert m["n_scenes"] == 3 and m["scene_count_ok"]
    assert m["duration_abs_err_s"] == 0.0 and m["end_abs_err_s"] == 0.0
    assert m["hook_ok"] and m["hashtags_ok"] and m["captions_empty"] and m["times_ordered"]
    assert m["output_tokens"] == 123 and m["spoken_words"] > 10
    assert m["all_ok"]


def test_format_metrics_strips_think_and_fence():
    text = "<think>\nhmm\n</think>\n```json\n" + render_target(SCRIPT) + "\n```"
    assert format_metrics(text, 30)["all_ok"]


@pytest.mark.parametrize("text, json_ok", [
    (render_target(SCRIPT)[:-20], False),            # truncated at max tokens
    ("Sure! Here is your script.", False),
    (raw({k: v for k, v in SCRIPT.items() if k != "cta"}), True),   # schema: missing cta
    (raw(variant(**{"hook.text": ""})), True),                       # schema: empty hook
    ("[1, 2, 3]", True),
])
def test_format_metrics_broken_outputs(text, json_ok):
    m = format_metrics(text, 30)
    assert m["json_valid"] is json_ok and not m["schema_valid"] and not m["all_ok"]
    assert m["error"] and m["n_scenes"] is None and m["hook_ok"] is None


def test_format_metrics_each_check_fails_alone():
    one_scene = variant(scenes=SCRIPT["scenes"][:1])
    six = variant(scenes=[{**SCRIPT["scenes"][0], "id": i} for i in range(1, 7)])
    cases = {
        "scene_count_ok": [one_scene, six],
        "hook_ok": [variant(**{"hook.end_s": 4.0, "scenes.0.start_s": 4.0})],
        "hashtags_ok": [variant(hashtags=["#one"]), variant(hashtags=["skincare", "#ok"]),
                        variant(hashtags=[f"#t{i}" for i in range(6)]),
                        variant(hashtags=["#", "#ok"])],
        "captions_empty": [variant(**{"scenes.1.on_screen_text": "No filter!"})],
        "times_ordered": [variant(**{"scenes.2.start_s": 5.0})],
    }
    for check, scripts in cases.items():
        for s in scripts:
            m = format_metrics(raw(s), 30)
            assert m["schema_valid"], (check, m["error"])
            assert m[check] is False and m["all_ok"] is False, check


def test_format_metrics_durations_and_60s_hook_cap():
    m = format_metrics(raw(variant(estimated_duration_s=28.0, **{"cta.end_s": 33.0})), 30)
    assert m["duration_abs_err_s"] == pytest.approx(2.0)
    assert m["end_abs_err_s"] == pytest.approx(3.0) and m["cta_end_abs_err_s"] == 3.0
    assert not m["all_ok"]
    # a 5.8 s hook is within the 6 s cap of a 60 s brief but not of a 30 s one
    long = variant(**{"hook.end_s": 5.8, "scenes.0.start_s": 5.8, "cta.end_s": 60.0,
                      "estimated_duration_s": 60.0})
    assert format_metrics(raw(long), 60)["hook_ok"]
    assert not format_metrics(raw(long), 30)["hook_ok"]
    assert format_metrics(raw(long), 60, hook_caps={60: 5.0})["hook_ok"] is False


def test_aggregate_format_rates():
    rows = [format_metrics(render_target(SCRIPT), 30, output_tokens=100),
            format_metrics(raw(variant(hashtags=["#one"])), 30, output_tokens=120),
            format_metrics("{oops", 30, output_tokens=1024),
            format_metrics(raw({"hook": 1}), 15, output_tokens=50)]
    a = aggregate_format(rows, [30, 30, 30, 15])
    assert a["n"] == 4 and a["n_valid"] == 2
    assert a["json_valid_rate"] == 0.75 and a["schema_valid_rate"] == 0.5
    assert a["all_ok_rate"] == 0.25                 # over all rows
    assert a["hashtags_ok_rate"] == 0.5             # over valid rows
    assert a["scene_count_ok_rate"] == 1.0
    assert a["mean_output_tokens"] == pytest.approx((100 + 120 + 1024 + 50) / 4)
    assert a["scene_counts_by_length"] == {"30": {"3": 2}}
    assert a["errors"] == {"invalid JSON": 1, "schema": 1}
    assert a["duration_abs_err_s"] == {"mean": 0.0, "median": 0.0}


def test_report_header_records_versions(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abcdef1234")
    h = report_header(tool="eval_x", backend="hf", model="m", n=3, seed=7, extra={"k": 1})
    assert h["git_commit"] == "abcdef1" and h["prompt_version"] == "v2"
    assert h["n"] == 3 and h["seed"] == 7 and h["k"] == 1 and h["created_at"].endswith("Z")


# =============================================================================
# 5. eval_pairs: pure helpers
# =============================================================================
def test_completion_stats_and_margins():
    c = eval_pairs.completion_stats([-1.0, -2.0, -0.5, -0.1], [False, True, True, False])
    assert c == {"sum": -3.6, "n": 4, "spoken_sum": -2.5, "n_spoken": 2}
    r = eval_pairs.completion_stats([-1.0, -3.0, -3.0, -3.0, -0.1],
                                    [False, True, True, True, False])
    m = eval_pairs.pair_margins(c, r)
    assert m["loglik_sum"] == pytest.approx(-3.6 - -10.1)
    assert m["loglik_spoken_mean"] == pytest.approx(-1.25 - -3.0)
    assert "dpo" not in m
    ref_c = {"sum": -4.0, "n": 4, "spoken_sum": -3.0, "n_spoken": 2}
    ref_r = {"sum": -9.0, "n": 5, "spoken_sum": -8.0, "n_spoken": 3}
    m = eval_pairs.pair_margins(c, r, ref_c, ref_r, beta=0.1)
    # beta * [(pi - ref)(chosen) - (pi - ref)(rejected)] = 0.1 * [0.4 - (-1.1)]
    assert m["dpo"] == pytest.approx(0.15)
    assert m["ref_loglik_sum"] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        eval_pairs.completion_stats([-1.0], [True, False])


def test_end_of_turn_from_a_qwen_style_template():
    prompt = ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    full = prompt + eval_pairs.PROBE + "<|im_end|>\n"
    assert eval_pairs.end_of_turn(prompt, full) == ("<|im_end|>", "")
    # a template whose last assistant turn differs from the generation prompt
    other = prompt.replace("<think>\n\n</think>\n\n", "") + eval_pairs.PROBE + "<|im_end|>\n"
    assert eval_pairs.end_of_turn(prompt, other) == (None, "")


def _pair(i, tier="within_creator", swapped=True):
    chosen = render_target(SCRIPT)
    rej = share_non_spoken(SCRIPT, variant(**{"hook.text": f"Rejected hook {i}"}))
    creator = f"c{i % 3}"
    return PreferencePair.model_validate({
        "prompt": render_messages(BRIEF), "chosen": chosen, "rejected": render_target(rej),
        "prompt_swapped": render_messages({**BRIEF, "product": "Other"}) if swapped else None,
        "meta": {"arm": "A", "split": "val", "chosen_vid": f"v{i}", "rejected_vid": f"r{i}",
                 "chosen_creator": creator,
                 "rejected_creator": creator if tier == "within_creator" else f"x{i}",
                 "chosen_score": 0.9, "rejected_score": 0.5, "margin": 0.4, "length_s": 30,
                 "pair_tier": tier},
    }).model_dump()


def test_load_pairs_swapped_skips_rows_without_prompt_swapped(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [_pair(0), _pair(1, swapped=False), _pair(2)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pairs, skipped = eval_pairs.load_pairs(str(path), swapped=True)
    assert len(pairs) == 2 and skipped == 1
    pairs, skipped = eval_pairs.load_pairs(str(path), limit=2)
    assert len(pairs) == 2 and skipped == 0 and pairs[1].meta.chosen_vid == "v1"


def test_build_report_from_fake_logps():
    pairs = [PreferencePair.model_validate(_pair(i, "within_creator" if i < 4 else
                                                 "cross_creator")) for i in range(6)]

    def stats(total, spoken, n=10, n_sp=5):
        return {"sum": total, "n": n, "spoken_sum": spoken, "n_spoken": n_sp}

    # the sum prefers chosen (-10 > -12), the per-spoken-token mean rejected (-1 < -0.5)
    pol = {"chosen": [stats(-10, -5)] * 6, "rejected": [stats(-12, -2, 12, 4)] * 6,
           "prompt_tokens": [300] * 6}
    ref = {"chosen": [stats(-11, -5)] * 6, "rejected": [stats(-11, -5)] * 6,
           "prompt_tokens": [300] * 6}
    block, rows = eval_pairs.build_report(pairs, pol, None, 0.1, 100, 0)
    assert block["primary"] == "loglik_spoken_mean"
    assert block["metrics"]["loglik_sum"]["accuracy"]["estimate"] == 1.0     # -10 > -12
    assert block["metrics"]["loglik_spoken_mean"]["accuracy"]["estimate"] == 0.0
    assert set(block["metrics"]["loglik_sum"]["by_tier"]) == {"within_creator", "cross_creator"}
    assert block["lengths"]["chosen_longer_rate"] == 0.0 and len(rows) == 6
    block, rows = eval_pairs.build_report(pairs, pol, ref, 0.1, 100, 0)
    assert block["primary"] == "dpo"
    assert rows[0]["margins"]["dpo"] == pytest.approx(0.1 * ((-10 + 11) - (-12 + 11)))
    assert block["metrics"]["dpo"]["accuracy"]["estimate"] == 1.0
    assert rows[0]["chosen_creator"] == "c0" and rows[5]["pair_tier"] == "cross_creator"


def test_model_identity_and_rows_path(tmp_path):
    (tmp_path / "merged").mkdir()
    (tmp_path / "run.json").write_text(json.dumps({"run_id": "sft-20261126-1530-527f51c"}))
    assert eval_pairs.model_identity(str(tmp_path / "merged"))["run_id"] == \
        "sft-20261126-1530-527f51c"
    assert eval_pairs.model_identity("Qwen/Qwen3.5-2B")["run_id"] is None
    assert eval_pairs.pairs_rows_path("out/report.json") == "out/report_pairs.jsonl"
    tr = CFG["trainer"]
    assert eval_pairs.default_revision(tr["base_model"], None) == tr["base_model_revision"]
    assert eval_pairs.default_revision("someone/else", None) is None


# =============================================================================
# 6. eval_generate: the Ollama request, reply, scorer and the ollama path end to end
# =============================================================================
MESSAGES = render_messages(BRIEF)
REPLY = {   # the shape of a non-streaming /api/chat reply (Ollama 0.12, think: false)
    "model": "qwen3.5:2b-q4_K_M", "created_at": "2026-11-25T20:00:00.000000Z",
    "message": {"role": "assistant", "content": render_target(SCRIPT)},
    "done_reason": "stop", "done": True, "total_duration": 9_500_000_000,
    "load_duration": 50_000_000, "prompt_eval_count": 331,
    "prompt_eval_duration": 400_000_000, "eval_count": 250, "eval_duration": 8_000_000_000,
}


def _capture_api_service_body(monkeypatch, mode):
    monkeypatch.setenv("MODEL_MODE", mode)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:2b-q4_K_M")
    sent = []
    monkeypatch.setattr(model_client, "_ollama",
                        lambda path, body=None: sent.append((path, body)) or REPLY)
    model_client._ollama_chat(MESSAGES, 1234, 0.7, 1024)
    assert sent[0][0] == "/api/chat"
    return sent[0][1]


def test_ollama_body_equals_api_service_local(monkeypatch):
    body = _capture_api_service_body(monkeypatch, "local")
    ours = eval_generate.ollama_chat_body("qwen3.5:2b-q4_K_M", MESSAGES, 1234, 0.7, 1024)
    assert ours == body
    assert ours["think"] is False and ours["stream"] is False
    assert ours["format"] == script_generation_schema()
    assert ours["format"]["properties"]["scenes"]["minItems"] == 2


def test_ollama_body_equals_api_service_remote(monkeypatch):
    body = _capture_api_service_body(monkeypatch, "remote")
    serving = CFG["serving"]
    ours = eval_generate.ollama_chat_body(serving["model"], MESSAGES, 1234, 0.7, 1024,
                                          num_thread=serving["num_thread"], keep_alive=None)
    assert ours == body


def test_cli_sampling_defaults_are_what_api_service_sends():
    args = eval_generate.build_parser(CFG).parse_args(
        ["--backend", "ollama", "--ollama-tag", "t", "--briefs", "b", "--out", "o"])
    assert args.temperature == CFG["baseline"]["temperature"]
    assert args.max_new_tokens == CFG["baseline"]["max_new_tokens"]
    assert args.n == 80 and args.top_p is None and args.top_k is None


def test_parse_ollama_reply():
    p = eval_generate.parse_ollama_reply(REPLY)
    assert p["text"] == render_target(SCRIPT)
    assert p["output_tokens"] == 250 and p["prompt_tokens"] == 331
    assert p["decode_s"] == pytest.approx(8.0) and p["tok_per_s"] == pytest.approx(31.25)
    assert p["total_s"] == pytest.approx(9.5) and p["finish_reason"] == "stop"
    bare = eval_generate.parse_ollama_reply({"message": {"content": "{}"}})
    assert bare["output_tokens"] is None and bare["tok_per_s"] is None


class FakeScorer:
    """score_texts like EngagementScorer: one float per text (here: length / 1000)."""

    def __init__(self):
        self.seen = []

    def score_texts(self, texts, weights=None):
        self.seen.append(list(texts))
        return np.array([len(t) / 1000 for t in texts])


def test_score_without_cta_blanks_only_the_cta():
    s = FakeScorer()
    out = eval_generate.score_scripts(s, [SCRIPT])
    full, no_cta = s.seen[0][0], s.seen[1][0]
    assert "skincare bestie" in full and "skincare bestie" not in no_cta
    assert "Stop scrolling" in no_cta and "[TRANSCRIPT]" in no_cta
    assert out["score"][0] > out["score_no_cta"][0]
    assert SCRIPT["cta"]["text"] == "Send this to your skincare bestie"   # input untouched
    assert eval_generate.score_scripts(s, []) == {"score": [], "score_no_cta": []}


def test_template_parity_and_speed():
    rows = [{"prompt_tokens": 331, "tok_per_s": 30.0, "output_tokens": 300, "decode_s": 10.0,
             "finish_reason": "stop"},
            {"prompt_tokens": 20, "tok_per_s": 10.0, "output_tokens": 100, "decode_s": 10.0,
             "finish_reason": "length"}]
    p = eval_generate.template_parity(rows, [331, 335])
    assert p["match_rate"] == 0.5 and p["first_row_diff"] == 0 and p["min_diff"] == -315
    assert eval_generate.template_parity(rows, None) is None
    sp = eval_generate.speed_summary(rows)
    assert sp["mean_tok_per_s"] == 20.0 and sp["pooled_tok_per_s"] == 20.0
    assert sp["truncated_rate"] == 0.5


def _brief_rows(n):
    rows = []
    for i in range(n):
        brief = {**BRIEF, "product": f"Product {i}"}
        rows.append({"video_id": f"v{i}", "creator": f"c{i}", "length_s": 30, "brief": brief,
                     "prompt": render_messages(brief), "reference": render_target(SCRIPT),
                     "composite": 0.5})
    rows[0]["prompt"] = render_messages(BRIEF)    # a stale prompt: must be reported
    return rows


def test_eval_generate_ollama_end_to_end(tmp_path, monkeypatch):
    briefs = tmp_path / "test.jsonl"
    briefs.write_text("".join(json.dumps(r) + "\n" for r in _brief_rows(4)))
    outputs = iter([render_target(SCRIPT), "{not json", raw(variant(hashtags=["#x"])),
                    render_target(SCRIPT)])
    sent = []

    def fake_urlopen(req, timeout):
        body = json.loads(req.data) if req.data else None
        sent.append((req.full_url, body))
        if req.full_url.endswith("/api/tags"):
            reply = {"models": [{"name": "ft:latest", "digest": "sha256:abc"}]}
        elif req.full_url.endswith("/api/show"):
            reply = {"parameters": "top_k 20\ntop_p 0.95"}
        else:
            reply = {**REPLY, "message": {"role": "assistant", "content": next(outputs)}}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(eval_generate.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("GIT_COMMIT", "527f51c")
    out = tmp_path / "gen"
    report = eval_generate.main(["--backend", "ollama", "--ollama-tag", "ft",
                                 "--ollama-url", "http://fake:11434", "--briefs", str(briefs),
                                 "--n", "4", "--seed", "10", "--out", str(out)])

    chats = [b for url, b in sent if url.endswith("/api/chat")]
    assert len(chats) == 4
    assert [b["options"]["seed"] for b in chats] == [10, 11, 12, 13]
    assert chats[1]["messages"] == render_messages({**BRIEF, "product": "Product 1"})
    assert chats[0] == eval_generate.ollama_chat_body("ft", chats[0]["messages"], 10, 0.7, 1024)

    saved = json.loads((out / "report.json").read_text())
    assert saved == report
    assert report["backend"] == "ollama" and report["model"] == "ft" and report["n"] == 4
    assert report["git_commit"] == "527f51c" and report["prompt_version"] == "v2"
    assert report["ollama"]["digest"] == "sha256:abc"
    assert report["sampling"]["constrained"] and report["sampling"]["temperature"] == 0.7
    f = report["format"]
    assert f["schema_valid_rate"] == 0.75 and f["json_valid_rate"] == 0.75
    assert f["hashtags_ok_rate"] == pytest.approx(2 / 3) and f["all_ok_rate"] == 0.5
    assert report["speed"]["mean_tok_per_s"] == pytest.approx(31.25)
    assert report["prompt_matches_v2"] == 3
    assert report["diversity"]["n_texts"] == 3 and report["scorer"] is None
    assert report["template_parity"] is None

    gens = [json.loads(line) for line in (out / "generations.jsonl").read_text().splitlines()]
    assert [g["video_id"] for g in gens] == ["v0", "v1", "v2", "v3"]
    assert gens[1]["schema_valid"] is False and gens[1]["script"] is None
    assert gens[0]["prompt_tokens"] == 331 and gens[0]["spoken_text"].startswith("Stop")


def test_eval_generate_ollama_keeps_going_after_a_refused_request(tmp_path, monkeypatch):
    # Step 0, 2026-11-26: Ollama answered 500 "token repeat limit reached" on one brief, and the
    # whole run stopped. That brief is a failed generation, not a crash.
    briefs = tmp_path / "test.jsonl"
    briefs.write_text("".join(json.dumps(r) + "\n" for r in _brief_rows(3)))
    calls = iter(["ok", "refuse", "ok"])

    def fake_urlopen(req, timeout):
        if req.full_url.endswith("/api/chat") and next(calls) == "refuse":
            raise eval_generate.urllib.error.HTTPError(
                req.full_url, 500, "err", {},
                io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}'))
        if req.full_url.endswith("/api/tags"):
            reply = {"models": []}
        elif req.full_url.endswith("/api/show"):
            reply = {"parameters": ""}
        else:
            reply = {**REPLY, "message": {"role": "assistant", "content": render_target(SCRIPT)}}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(eval_generate.urllib.request, "urlopen", fake_urlopen)
    out = tmp_path / "gen"
    report = eval_generate.main(["--backend", "ollama", "--ollama-tag", "ft",
                                 "--ollama-url", "http://fake:11434", "--briefs", str(briefs),
                                 "--n", "3", "--out", str(out)])
    assert report["n"] == 3
    assert report["format"]["schema_valid_rate"] == pytest.approx(2 / 3)
    assert report["speed"]["error_rate"] == pytest.approx(1 / 3)
    gens = [json.loads(line) for line in (out / "generations.jsonl").read_text().splitlines()]
    assert gens[1]["finish_reason"] == "error 500" and "repeat limit" in gens[1]["ollama_error"]


def test_build_report_with_scores():
    briefs = _brief_rows(2)
    for b in briefs:
        b["prompt_matches_v2"] = True
    gens = [{"text": render_target(SCRIPT), "output_tokens": 10},
            {"text": "nope", "output_tokens": 5}]
    rows = eval_generate.build_rows(briefs, gens, DEFAULT_HOOK_CAP_S)
    scores = eval_generate.score_scripts(FakeScorer(), [rows[0]["script"]])
    ref = eval_generate.score_scripts(FakeScorer(), [SCRIPT, SCRIPT])
    rep = eval_generate.build_report(rows, briefs, scores, ref)
    sc = rep["scorer"]
    assert sc["generated"]["score"]["n"] == 1 and sc["reference"]["score"]["n"] == 2
    assert sc["generated"]["score"]["mean"] > sc["generated"]["score_no_cta"]["mean"]
    assert rep["diversity_reference"]["n_texts"] == 2


def test_load_briefs_prompt_versions(tmp_path):
    from api_service.prompt import render_messages as render_v1
    from shared.schemas import Brief

    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _brief_rows(3)))
    v2 = eval_generate.load_briefs(str(path), 2)
    assert len(v2) == 2 and v2[1]["prompt"] == render_messages(v2[1]["brief"])
    assert [r["prompt_matches_v2"] for r in v2] == [False, True]
    v1 = eval_generate.load_briefs(str(path), 3, prompt="v1")
    assert v1[2]["prompt"] == render_v1(Brief.model_validate(v1[2]["brief"]))
    assert v1[2]["prompt"] != render_messages(v1[2]["brief"])
