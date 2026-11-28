"""
sample.py -- arm-B rejected scripts: one SFT-model sample per chosen brief.

Purpose : Arm B of docs/ms4/dpo_plan.md section 3. For each prefs armB_chosen row, sample one
          script from the SFT model for the same prompt (prompt v2 through the chat template with
          enable_thinking=False, as in training), then:
            - parse it with shared.train_format.parse_script; if it is not a Script, sample again
              with a new seed (--retries times), then count it as failed;
            - drop it if its scene count differs from the chosen script's (counted);
            - otherwise give it the chosen script's hashtags and shots (share_non_spoken) and
              write a PreferencePair: arm "B", pair_tier "same_brief", sampler = the SFT run_id.
          vLLM backend (default): decoding constrained to shared.schemas.script_generation_schema(),
          as Ollama's `format` does in serving. HF backend: batched sampling without a
          constraint; parse-and-retry does the work. Sampling: temperature 0.7 with Qwen's
          non-thinking top_p 0.8 / top_k 20.
Inputs  : --model <SFT run>/merged (its ../run.json gives the sampler id), --rows
          <prefs>/armB_chosen/train.jsonl (local or gs://)
Outputs : --out <file>.jsonl (PreferencePair rows, local or gs://) and <file>.stats.json
          (rows, written, drops and parse failures by reason, sampling parameters)
Run     : PYTHONPATH=src python -m trainer.sample --model /content/runs/sft/merged \
              --rows <prefs>/armB_chosen/train.jsonl --out /content/runs/armB/train.jsonl \
              [--limit N] [--backend vllm|hf]
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from shared.io_utils import read_jsonl, write_json, write_jsonl
from shared.manifest import current_git_commit
from shared.prompt_template import PROMPT_VERSION
from shared.schemas import PreferenceMeta, PreferencePair, script_generation_schema
from shared.train_format import parse_script, render_target, share_non_spoken
from trainer.common import (
    eot_id,
    load_model,
    load_tokenizer,
    make_run_id,
    read_run_json,
    render_prompt,
)

Generate = Callable[[list[str], list[int]], list[str]]   # (prompts, seeds) -> texts


# -----------------------------------------------------------------------------
# 1. Pure parts: retry loop and pair building
# -----------------------------------------------------------------------------
def sample_scripts(generate: Generate, prompts: list[str], retries: int,
                   seed: int) -> tuple[list[dict | None], dict]:
    """One Script dict per prompt (None if every try failed) and the parse statistics."""
    scripts: list[dict | None] = [None] * len(prompts)
    errors, todo, tries = Counter(), list(range(len(prompts))), 0
    for attempt in range(retries + 1):
        if not todo:
            break
        tries += len(todo)
        texts = generate([prompts[i] for i in todo],
                         [seed + 1_000_003 * attempt + i for i in todo])
        failed = []
        for i, text in zip(todo, texts, strict=True):
            parsed = parse_script(text)
            if "script" in parsed:
                scripts[i] = parsed["script"].model_dump(mode="json")
            else:
                errors[parsed["error"].split(":")[0]] += 1
                failed.append(i)
        todo = failed
    return scripts, {"generations": tries, "parse_errors": dict(errors), "failed": len(todo)}


def make_pair(row: dict, sample: dict, sampler: str) -> tuple[dict | None, str | None]:
    """(PreferencePair dict, None) or (None, why the sample was dropped)."""
    chosen = row["chosen_script"]
    if len(sample["scenes"]) != len(chosen["scenes"]):
        return None, "scene_count"
    rejected = render_target(share_non_spoken(chosen, sample))
    if rejected == row["chosen"]:
        return None, "identical"
    meta = PreferenceMeta(arm="B", split=row["split"], chosen_vid=row["video_id"],
                          chosen_creator=row["creator"], chosen_score=row["composite"],
                          length_s=row["length_s"], pair_tier="same_brief", sampler=sampler,
                          prompt_version=PROMPT_VERSION)
    pair = PreferencePair(prompt=row["prompt"], chosen=row["chosen"], rejected=rejected, meta=meta)
    return pair.model_dump(mode="json"), None


def stats_path(out: str) -> str:
    return re.sub(r"\.jsonl$", "", out) + ".stats.json"


# -----------------------------------------------------------------------------
# 2. Backends
# -----------------------------------------------------------------------------
def vllm_generator(model: str, args: argparse.Namespace, stop_id: int) -> Generate:
    from vllm import LLM, SamplingParams

    schema = script_generation_schema()
    try:      # vLLM >= 0.11
        from vllm.sampling_params import StructuredOutputsParams
        constraint = {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        constraint = {"guided_decoding": GuidedDecodingParams(json=schema)}
    llm = LLM(model=model, dtype="bfloat16", seed=args.seed, max_model_len=args.max_model_len,
              language_model_only=True, gpu_memory_utilization=0.85)

    def generate(prompts: list[str], seeds: list[int]) -> list[str]:
        params = [SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                 max_tokens=args.max_new_tokens, seed=s, stop_token_ids=[stop_id],
                                 **constraint) for s in seeds]
        return [o.outputs[0].text for o in llm.generate(prompts, params)]

    return generate


def hf_generator(model: str, args: argparse.Namespace, stop_id: int, tok) -> Generate:
    import torch

    net = load_model(model).eval()
    tok.padding_side = "left"     # generation appends on the right

    def generate(prompts: list[str], seeds: list[int]) -> list[str]:
        texts = []
        for i in range(0, len(prompts), args.batch_size):
            torch.manual_seed(seeds[i])               # HF generate has one seed per batch
            enc = tok(prompts[i:i + args.batch_size], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(net.device)
            with torch.no_grad():
                gen = net.generate(**enc, do_sample=True, temperature=args.temperature,
                                   top_p=args.top_p, top_k=args.top_k,
                                   max_new_tokens=args.max_new_tokens, eos_token_id=stop_id,
                                   pad_token_id=tok.pad_token_id)
            texts += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return texts

    return generate


# -----------------------------------------------------------------------------
# 3. CLI
# -----------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Arm-B rejected scripts sampled from the SFT model.")
    p.add_argument("--model", required=True, help="the SFT run's merged/ dir")
    p.add_argument("--rows", required=True, help="<prefs>/armB_chosen/train.jsonl")
    p.add_argument("--out", required=True, help="output .jsonl (local or gs://)")
    p.add_argument("--limit", type=int)
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=2048, help="vLLM context length")
    p.add_argument("--batch-size", type=int, default=32, help="HF backend batch size")
    p.add_argument("--retries", type=int, default=2, help="new samples for an unparsable output")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = read_jsonl(args.rows)[: args.limit or None]
    for row in rows:
        if render_target(row["chosen_script"]) != row["chosen"]:
            raise ValueError(f"{args.rows}: row {row['video_id']}: "
                             "chosen != render_target(chosen_script)")
    sft_run = read_run_json(Path(args.model).parent) or {}
    sampler = sft_run.get("run_id") or str(args.model)
    tok = load_tokenizer(args.model)
    stop_id = eot_id(tok)
    prompts = [render_prompt(tok, row["prompt"]) for row in rows]
    generate = (vllm_generator(args.model, args, stop_id) if args.backend == "vllm"
                else hf_generator(args.model, args, stop_id, tok))

    scripts, parse_stats = sample_scripts(generate, prompts, args.retries, args.seed)
    pairs, dropped = [], Counter()
    for row, script in zip(rows, scripts, strict=True):
        if script is None:
            dropped["parse_failed"] += 1
            continue
        pair, why = make_pair(row, script, sampler)
        if why:
            dropped[why] += 1
        else:
            pairs.append(pair)
    write_jsonl(pairs, args.out)

    stats = {"run_id": make_run_id("sample"), "sampler": sampler, "model": str(args.model),
             "rows_file": args.rows, "rows": len(rows), "written": len(pairs),
             "dropped": dict(dropped), **parse_stats,
             "params": {k: v for k, v in vars(args).items()
                        if k not in ("model", "rows", "out", "limit")},
             "limit": args.limit, "git_commit": current_git_commit(),
             "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    write_json(stats, stats_path(args.out))
    print(f"[sample] {len(pairs)} / {len(rows)} pairs -> {args.out}; dropped {dict(dropped)}; "
          f"parse errors {parse_stats['parse_errors']}")


if __name__ == "__main__":
    main()
