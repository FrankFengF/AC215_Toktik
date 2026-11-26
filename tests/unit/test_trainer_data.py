"""
Unit tests for the pure parts of src/trainer/ (common, sample, merge, export_gguf).

Scope: the SFT label mask (only tokens overlapping the spoken spans, plus <|im_end|>), run ids,
config loading, the DPO pair checks and batch layout, resume / upload helpers, arm-B pair
building, the Modelfile copy, and the export commands. Runs in the root env without torch.
The last section needs torch / transformers / peft and the 29 MB tiny Qwen3.5 test model from
the HF hub; it is skipped when they are missing.
Run: uv run pytest tests/unit/test_trainer_data.py -q
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from shared.prompt_template import render_messages
from shared.schemas import Brief, PreferencePair
from shared.train_format import render_target, share_non_spoken, spoken_spans
from trainer.common import (
    IGNORE,
    LORA_TARGET_REGEX,
    RUN_ID_RE,
    download_dir,
    dpo_batch_lists,
    dpo_features,
    effective_batch,
    last_checkpoint,
    load_pairs,
    load_train_config,
    make_run_id,
    open_run,
    pad_right,
    pair_problem,
    sft_features,
    spoken_token_mask,
    sync_checkpoints,
    tokenize_pair,
    tokenize_sft_row,
    upload_dir,
)
from trainer.export_gguf import (
    build_modelfile,
    export_commands,
    gguf_name,
    parse_modelfile,
    wants_no_mtp,
)
from trainer.merge import compare_names
from trainer.sample import make_pair, sample_scripts, stats_path

SCRIPT = {
    "hook": {"start_s": 0.0, "end_s": 3.0, "text": 'Wait, "this" works?'},
    "scenes": [
        {"start_s": 3.0, "end_s": 12.0, "id": 1, "shot": "close up, text: works",
         "voiceover": "I tried it for a week.", "on_screen_text": "a sticker"},
        {"start_s": 12.0, "end_s": 26.0, "id": 2, "shot": "talking to camera",
         "voiceover": "café results, no filter", "on_screen_text": ""},
    ],
    "cta": {"start_s": 26.0, "end_s": 30.0, "text": "Send this to a friend"},
    "estimated_duration_s": 30.0,
    "hashtags": ["#skincare"],
}
OTHER = {
    **SCRIPT,
    "hook": {"start_s": 0.0, "end_s": 2.5, "text": "Nobody talks about this"},
    "scenes": [
        {"start_s": 2.5, "end_s": 14.0, "id": 1, "shot": "wide", "voiceover": "Day one.",
         "on_screen_text": ""},
        {"start_s": 14.0, "end_s": 27.0, "id": 2, "shot": "b-roll", "voiceover": "Day seven.",
         "on_screen_text": ""},
    ],
    "hashtags": ["#a", "#b"],
}
PROMPT = render_messages(Brief(product="Glow serum", length_s=30))
EOT = 1_000_001


class CharTokenizer:
    """One token per character (id = code point); <|im_end|> is one special token."""

    unk_token_id = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt and enable_thinking is False
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def convert_tokens_to_ids(self, token):
        return EOT if token == "<|im_end|>" else -1

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


class WordTokenizer(CharTokenizer):
    """BPE-like pieces: words, punctuation runs and whitespace runs."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        pieces = list(re.finditer(r"\w+|[^\w\s]+|\s+", text))
        out = {"input_ids": [hash(m.group()) % 50_000 for m in pieces]}
        if return_offsets_mapping:
            out["offset_mapping"] = [m.span() for m in pieces]
        return out


def pair_row(chosen=SCRIPT, rejected=OTHER, **meta) -> dict:
    rej = share_non_spoken(chosen, rejected)
    return {
        "prompt": PROMPT, "chosen": render_target(chosen), "rejected": render_target(rej),
        "prompt_swapped": None,
        "meta": {"arm": "A", "split": "train", "chosen_vid": "v1", "rejected_vid": "v2",
                 "chosen_creator": "c1", "rejected_creator": "c1", "chosen_score": 0.9,
                 "rejected_score": 0.5, "margin": 0.4, "length_s": 30,
                 "pair_tier": "within_creator", **meta},
    }


# ---- SFT label mask -------------------------------------------------------------
def test_spoken_token_mask_is_any_overlap():
    spans = [(5, 10), (20, 25)]
    offsets = [(0, 5), (4, 6), (9, 11), (10, 20), (24, 30), (7, 7)]
    assert spoken_token_mask(offsets, spans) == [False, True, True, False, True, False]


def test_sft_labels_are_exactly_the_spoken_characters_their_closing_quote_and_eot():
    tok = CharTokenizer()
    target = render_target(SCRIPT)
    f = tokenize_sft_row(tok, {"prompt": PROMPT, "completion": target}, max_length=10_000)
    prompt = tok.apply_chat_template(PROMPT, False, True, False)
    prompt_len = len(prompt)
    assert f["input_ids"][:prompt_len] == [ord(c) for c in prompt]
    assert f["input_ids"][-1] == EOT and f["labels"][-1] == EOT
    assert all(x == IGNORE for x in f["labels"][:prompt_len])
    trained = "".join(chr(x) for x in f["labels"][:-1] if x != IGNORE)
    spoken = [json.dumps(v, ensure_ascii=False)[1:-1] for v in
              ('Wait, "this" works?', "I tried it for a week.", "café results, no filter",
               "Send this to a friend")]
    # each spoken string AND the quote that closes it: the model must learn when to stop
    assert trained == "".join(s + '"' for s in spoken)
    assert "#skincare" not in trained and "close up" not in trained and "start_s" not in trained


def test_sft_labels_keep_tokens_that_straddle_a_span_edge():
    tok = WordTokenizer()
    target = render_target(SCRIPT)
    enc = tok(target, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    f = sft_features([7, 7], enc["input_ids"], offsets, spoken_spans(target), EOT, 4096)
    labeled = [target[s:e] for (s, e), y in zip(offsets, f["labels"][2:-1], strict=True)
               if y != IGNORE]
    assert '?"},"' in labeled              # the hook's last character + structure: one piece
    assert "week" in labeled and "skincare" not in labeled and "shot" not in labeled


def test_sft_rows_longer_than_max_length_are_dropped_not_cut():
    assert sft_features([1] * 5, [2, 3], [(0, 1), (1, 2)], [(0, 2)], EOT, max_length=8) == {
        "input_ids": [1, 1, 1, 1, 1, 2, 3, EOT], "labels": [IGNORE] * 5 + [2, 3, EOT]}
    assert sft_features([1] * 5, [2, 3], [(0, 1), (1, 2)], [(0, 2)], EOT, max_length=7) is None
    with pytest.raises(ValueError):
        sft_features([1], [2, 3], [(0, 1)], [], EOT, 10)


# ---- run ids and config -----------------------------------------------------------
def test_run_id_format():
    now = datetime(2026, 11, 26, 15, 30, tzinfo=UTC)
    assert make_run_id("sft", commit="527f51c", now=now) == "sft-20261126-1530-527f51c"
    later = now.replace(hour=17, minute=0)
    rid = make_run_id("dpo", commit="527F51C", now=later, arm="A", beta=0.1)
    assert rid == "dpo-A-b0.1-20261126-1700-527f51c"
    assert make_run_id("dpo", commit="abc", now=now, arm="B", beta=0.05).startswith("dpo-B-b0.05-")
    assert make_run_id("dpo", commit="abc", now=now, arm="B", beta=1).startswith("dpo-B-b1-")
    for r in (rid, make_run_id("sample", commit="unknown", now=now), make_run_id("export")):
        assert RUN_ID_RE.match(r), r
    with pytest.raises(ValueError):
        make_run_id("dpo", commit="abc", now=now)
    with pytest.raises(ValueError):
        make_run_id("train", commit="abc", now=now)


def test_train_configs_load_with_the_pinned_model_and_the_decided_hyperparameters():
    sft = load_train_config("config/train_sft.yaml")
    dpo = load_train_config("config/train_dpo.yaml")
    for cfg in (sft, dpo):
        assert cfg["base_model"] == "Qwen/Qwen3.5-2B"
        assert cfg["base_model_revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"
        assert cfg["prompt_version"] == "v2" and cfg["max_length"] == 1024
        assert (cfg["lora"]["r"], cfg["lora"]["alpha"], cfg["lora"]["dropout"]) == (16, 32, 0.05)
        assert cfg["lora"]["target_modules"] == LORA_TARGET_REGEX
        assert cfg["train"]["gradient_checkpointing"] is True
    assert sft["train"]["lr"] == pytest.approx(1e-4) and sft["train"]["scheduler"] == "cosine"
    assert sft["train"]["warmup_ratio"] == pytest.approx(0.03) and sft["train"]["epochs"] == 2
    assert effective_batch(sft) == 16
    assert dpo["train"]["lr"] == pytest.approx(2e-5) and 1 <= dpo["train"]["epochs"] <= 2
    assert dpo["beta"] == pytest.approx(0.1)


def test_train_config_rejects_missing_keys_and_another_prompt_version(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("stage: sft\nseed: 1\nmax_length: 10\nlora: {r: 1, alpha: 2, dropout: 0}\n")
    with pytest.raises(ValueError, match="train"):
        load_train_config(str(bad))
    good = Path("config/train_sft.yaml").read_text()
    other = tmp_path / "v1.yaml"
    other.write_text(good + "\nprompt_version: v1\n")
    with pytest.raises(ValueError, match="prompt_version"):
        load_train_config(str(other))


def test_lora_regex_matches_text_linear_layers_only():
    pat = re.compile(LORA_TARGET_REGEX)
    yes = ["model.language_model.layers.0.self_attn.q_proj",
           "model.language_model.layers.23.mlp.down_proj",
           "model.language_model.layers.4.linear_attn.in_proj_qkv",
           "model.language_model.layers.4.linear_attn.in_proj_b",
           "model.language_model.layers.4.linear_attn.out_proj"]
    no = ["model.visual.blocks.0.attn.qkv", "model.visual.blocks.0.mlp.linear_fc1",
          "model.visual.merger.linear_fc2", "lm_head", "model.language_model.embed_tokens",
          "model.language_model.layers.4.linear_attn.conv1d", "mtp.layers.0.self_attn.q_proj",
          "model.language_model.layers.0.self_attn.q_proj.lora_A",
          "model.language_model.layers.0.self_attn.q_norm"]
    assert all(pat.fullmatch(n) for n in yes)
    assert not any(pat.fullmatch(n) for n in no)


# ---- DPO data -----------------------------------------------------------------------
def test_pair_checks_accept_a_well_formed_pair_and_name_each_problem():
    row = pair_row()
    assert PreferencePair.model_validate(row) and pair_problem(row, arm="A") is None
    assert pair_problem(row, arm="B") == "arm"
    assert pair_problem(pair_row(prompt_version="v1")) == "prompt_version"
    assert pair_problem({**row, "rejected": row["chosen"]}) == "identical"
    assert pair_problem({**row, "rejected": json.dumps(json.loads(row["rejected"]), indent=1)}) \
        == "not_render_target"
    assert pair_problem({**row, "rejected": render_target(OTHER)}) == "non_spoken_differs"
    assert pair_problem({**row, "prompt": PROMPT[::-1]}) == "prompt_roles"
    assert pair_problem({**row, "chosen": "{not json"}) == "not_a_script"
    assert pair_problem({k: v for k, v in row.items() if k != "meta"}) == "schema"


def test_load_pairs_drops_and_counts_bad_rows_but_refuses_the_wrong_arm(tmp_path):
    path = tmp_path / "pairs.jsonl"
    good, bad = pair_row(), {**pair_row(), "rejected": render_target(OTHER)}
    path.write_text("\n".join(json.dumps(r) for r in (good, bad, good)) + "\n")
    rows, dropped = load_pairs(str(path), arm="A")
    assert len(rows) == 2 and dropped == {"non_spoken_differs": 1}
    assert len(load_pairs(str(path), arm="A", limit=1)[0]) == 1
    with pytest.raises(ValueError, match="arm"):
        load_pairs(str(path), arm="B")


def test_dpo_features_and_batch_layout():
    tok = CharTokenizer()
    f = tokenize_pair(tok, pair_row(), max_length=10_000)
    assert f["chosen_ids"][-1] == EOT and f["rejected_ids"][-1] == EOT
    assert "".join(chr(t) for t in f["chosen_ids"][:-1]) == render_target(SCRIPT)
    assert tokenize_pair(tok, pair_row(), max_length=100) is None

    feats = [dpo_features([1, 2], [3], [4, 5], EOT, 10), dpo_features([1], [6, 7, 8], [9], EOT, 10)]
    b = dpo_batch_lists(feats, pad_id=0)
    assert b["input_ids"] == [[1, 2, 3, EOT, 0], [1, 6, 7, 8, EOT],
                              [1, 2, 4, 5, EOT], [1, 9, EOT, 0, 0]]
    assert b["labels"] == [[IGNORE, IGNORE, 3, EOT, IGNORE], [IGNORE, 6, 7, 8, EOT],
                           [IGNORE, IGNORE, 4, 5, EOT], [IGNORE, 9, EOT, IGNORE, IGNORE]]
    assert b["attention_mask"][3] == [1, 1, 1, 0, 0]
    assert dpo_features([1] * 8, [2], [3, 4], EOT, max_length=10) is None
    assert pad_right([[1], [2, 3]], 9) == ([[1, 9], [2, 3]], [[1, 0], [1, 1]])


# ---- run dirs -------------------------------------------------------------------------
def test_last_checkpoint_and_open_run(tmp_path):
    ck = tmp_path / "run" / "checkpoints"
    for step, complete in ((50, True), (100, True), (150, False)):
        (ck / f"checkpoint-{step}").mkdir(parents=True)
        if complete:
            (ck / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    assert last_checkpoint(ck).endswith("checkpoint-100")
    assert last_checkpoint(tmp_path / "nope") is None

    fresh = tmp_path / "fresh"
    assert open_run(fresh, None, lambda: "sft-1") == ("sft-1", None)
    with pytest.raises(SystemExit):
        open_run(fresh, "local", lambda: "x")
    (tmp_path / "run" / "run.json").write_text(json.dumps({"run_id": "sft-old"}))
    resumed = open_run(tmp_path / "run", "local", lambda: "x")
    assert resumed == ("sft-old", str(ck / "checkpoint-100"))
    with pytest.raises(SystemExit):
        open_run(tmp_path / "run", None, lambda: "x")


def test_upload_download_and_checkpoint_mirror(tmp_path):
    run = tmp_path / "run"
    for rel in ("run.json", "merged/model.safetensors", "checkpoints/checkpoint-10/a.bin"):
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        (run / rel).write_text(rel)
    remote = tmp_path / "bucket" / "models" / "sft" / "sft-1"
    assert upload_dir(run, str(remote), skip=("checkpoints",)) == 2
    assert (remote / "merged" / "model.safetensors").read_text() == "merged/model.safetensors"
    assert not (remote / "checkpoints").exists()

    sync_checkpoints(run, str(remote))
    assert (remote / "checkpoints" / "checkpoint-10" / "a.bin").exists()
    (run / "checkpoints" / "checkpoint-20").mkdir()
    (run / "checkpoints" / "checkpoint-20" / "b.bin").write_text("b")
    import shutil
    shutil.rmtree(run / "checkpoints" / "checkpoint-10")       # rotated away by the Trainer
    sync_checkpoints(run, str(remote))
    assert sorted(p.name for p in (remote / "checkpoints").iterdir()) == ["checkpoint-20"]

    back = tmp_path / "restored"
    assert download_dir(str(remote), back) == 3
    assert (back / "checkpoints" / "checkpoint-20" / "b.bin").read_text() == "b"


# ---- arm-B sampling -------------------------------------------------------------------
def test_sample_retries_unparsable_outputs_with_new_seeds():
    calls = []

    def generate(prompts, seeds):
        calls.append(seeds)
        return [render_target(OTHER) if (len(calls) > 1 or i == 0) else "not json"
                for i, _ in enumerate(prompts)]

    scripts, stats = sample_scripts(generate, ["p0", "p1", "p2"], retries=2, seed=7)
    assert all(s is not None for s in scripts) and len(calls) == 2
    assert calls[1] == [7 + 1_000_003 + 1, 7 + 1_000_003 + 2]
    assert stats == {"generations": 5, "parse_errors": {"invalid JSON": 2}, "failed": 0}
    scripts, stats = sample_scripts(lambda p, s: ["{}"] * len(p), ["p"], retries=1, seed=0)
    assert scripts == [None] and stats["failed"] == 1 and stats["parse_errors"] == {"schema": 2}


def test_make_pair_shares_non_spoken_parts_and_drops_scene_mismatches():
    row = {"video_id": "v9", "creator": "c9", "split": "train", "length_s": 30,
           "prompt": PROMPT, "chosen_script": SCRIPT, "chosen": render_target(SCRIPT),
           "composite": 0.8}
    pair, why = make_pair(row, OTHER, sampler="sft-20261126-1530-527f51c")
    assert why is None and pair_problem(pair, arm="B") is None
    m = pair["meta"]
    assert (m["arm"], m["pair_tier"], m["sampler"], m["rejected_vid"]) == \
        ("B", "same_brief", "sft-20261126-1530-527f51c", None)
    assert json.loads(pair["rejected"])["hashtags"] == ["#skincare"]
    assert "Day one." in pair["rejected"]
    three = {**OTHER, "scenes": OTHER["scenes"] + [{**OTHER["scenes"][1], "id": 3}]}
    assert make_pair(row, three, "s") == (None, "scene_count")
    assert make_pair(row, SCRIPT, "s") == (None, "identical")
    assert stats_path("gs://b/armB/train.jsonl") == "gs://b/armB/train.stats.json"


# ---- merge and export ------------------------------------------------------------------
def test_compare_names():
    base = {"model.language_model.norm.weight", "mtp.fc.weight", "model.visual.pos_embed.weight"}
    merged = {"model.language_model.norm.weight", "model.visual.pos_embed.weight", "lm_head.weight"}
    assert compare_names(base, merged) == {"missing": ["mtp.fc.weight"],
                                           "extra": ["lm_head.weight"]}
    assert compare_names(base, merged | {"mtp.fc.weight"}, ("mtp.",))["missing"] == []


OFFICIAL_MODELFILE = '''# Modelfile generated by "ollama show"
# To build a new Modelfile based on this, replace FROM with:
# FROM qwen3.5:2b-q4_K_M

FROM /root/.ollama/models/blobs/sha256-abc
TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER top_k 20
PARAMETER top_p 0.95
PARAMETER stop <|im_end|>
LICENSE """Apache License
Version 2.0"""
'''


def test_modelfile_keeps_template_and_parameters_and_replaces_from():
    parsed = parse_modelfile(OFFICIAL_MODELFILE)
    assert [w for w, _ in parsed] == ["FROM", "TEMPLATE", "RENDERER", "PARSER", "PARAMETER",
                                      "PARAMETER", "PARAMETER", "LICENSE"]
    text, kept = build_modelfile("model-q4_K_M.gguf", OFFICIAL_MODELFILE)
    assert "FROM ./model-q4_K_M.gguf" in text and "sha256-abc" not in text
    assert "{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n\"\"\"" in text
    assert "PARAMETER stop <|im_end|>" in text and "RENDERER qwen3.5" in text
    assert kept.count("PARAMETER") == 3 and "LICENSE" in kept
    assert parse_modelfile(text)[0] == ("FROM", "FROM ./model-q4_K_M.gguf")
    assert build_modelfile("m.gguf", None)[1] == []
    with pytest.raises(ValueError):
        parse_modelfile('TEMPLATE """never closed\n')


def test_export_commands_and_mtp_detection(tmp_path):
    cmds = export_commands("/m", tmp_path, "/l/convert_hf_to_gguf.py", "/l/llama-quantize",
                           "Q4_K_M", no_mtp=True)
    assert cmds[0][1:] == ["/l/convert_hf_to_gguf.py", "/m", "--outtype", "f16", "--outfile",
                           str(tmp_path / "model-f16.gguf"), "--no-mtp"]
    assert cmds[1] == ["/l/llama-quantize", str(tmp_path / "model-f16.gguf"),
                       str(tmp_path / "model-q4_K_M.gguf"), "Q4_K_M"]
    assert gguf_name("Q8_0") == "model-q8_0.gguf"
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"mtp_num_hidden_layers": 1}}))
    assert wants_no_mtp(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "model-mtp.safetensors"}}))
    assert not wants_no_mtp(tmp_path)


# ---- with torch / transformers (skipped in the root env) ------------------------------
TINY = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"


@pytest.fixture(scope="module")
def tiny_tokenizer():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(TINY)
    except OSError as e:          # offline
        pytest.skip(f"tiny model not reachable: {e}")


def test_real_template_is_non_thinking_and_split_tokenization_is_joint(tiny_tokenizer):
    from trainer.common import eot_id, render_prompt

    tok = tiny_tokenizer
    prompt = render_prompt(tok, PROMPT)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    target = render_target(SCRIPT)
    f = tokenize_sft_row(tok, {"prompt": PROMPT, "completion": target}, 4096)
    joint = tok(prompt + target, add_special_tokens=False)["input_ids"]
    assert f["input_ids"][:-1] == joint and f["input_ids"][-1] == eot_id(tok)
    assert tok.convert_ids_to_tokens(eot_id(tok)) == "<|im_end|>"
    trained = tok.decode([t for t in f["labels"][:-1] if t != IGNORE])
    assert "I tried it for a week." in trained and "skincare" not in trained


def test_lora_targets_and_dpo_logps_on_the_tiny_model(tiny_tokenizer):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import AutoModelForImageTextToText

    from trainer.common import add_lora, lora_modules
    from trainer.dpo import PairCollator, dpo_loss, sequence_logps

    model = AutoModelForImageTextToText.from_pretrained(TINY, dtype=torch.float32)
    model = add_lora(model, {"lora": {"r": 4, "alpha": 8, "dropout": 0.0}})
    names = lora_modules(model)
    assert names and not any("visual" in n for n in names)

    tok = tiny_tokenizer
    batch = PairCollator(tok.pad_token_id)([tokenize_pair(tok, pair_row(), 4096)])
    model.eval()
    with torch.no_grad():
        got = sequence_logps(model, **batch)
        logits = model(input_ids=batch["input_ids"],
                       attention_mask=batch["attention_mask"]).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1)
    tgt = batch["labels"][:, 1:]
    want = (lp.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] * (tgt != IGNORE)).sum(-1)
    assert torch.allclose(got, want, atol=1e-3)
    with torch.no_grad(), model.disable_adapter():
        ref = sequence_logps(model, **batch)
    loss, stats = dpo_loss(got[:1], got[1:], ref[:1], ref[1:], beta=0.1)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(2.0)).item(), abs=1e-4)  # B = 0
    assert stats["rewards/margins"] == pytest.approx(0, abs=1e-4)
