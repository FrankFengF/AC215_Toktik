"""
eval_pairs.py -- does the model prefer the chosen script? Pair accuracy on held-out DPO pairs.

Purpose : Score every PreferencePair's chosen and rejected completion under the model (and,
          with --ref, its DPO reference) and report (docs/ms4/dpo_plan.md section 6 B):
            with --ref   DPO implicit-reward accuracy: margin = beta * [(logp - logp_ref)(chosen)
                         - (logp - logp_ref)(rejected)] > 0, over all completion tokens (the
                         quantity TRL logs as rewards/accuracies). The policy's and the
                         reference's own log-lik preferences are reported next to it.
            no --ref     log-likelihood preference of one model (zero-shot / SFT baseline):
                           loglik_sum          sum of completion-token logps, chosen - rejected;
                           loglik_spoken_mean  mean logp per SPOKEN token, chosen - rejected.
                         Chosen and rejected differ only in spoken text but not in length, and a
                         sum favours the shorter one; the per-spoken-token mean is length-fair
                         and is the primary no-ref number.
          Each metric: accuracy with a creator-bootstrap 95% CI (cluster = chosen creator; the
          'connected' rule as a conservative check, see trainer/eval_stats.py), the same per
          pair_tier, and the mean margin. --swapped scores the same pairs under prompt_swapped
          (the REJECTED row's brief): if accuracy falls below 0.5 there, the model learned
          "matches its own brief", not engagement.
          Completion tokens = render_target string + the chat template's end-of-turn token
          (<|im_end|>), tokenised after the prompt rendered with enable_thinking=False and
          add_generation_prompt=True. Spoken tokens = completion tokens whose characters overlap
          shared.train_format.spoken_spans (the SFT loss-mask rule).
Inputs  : --model (merged HF dir or HF id), optional --ref (same), --pairs (PreferencePair
          JSONL, local or gs://), --beta, --swapped, --bootstrap, --limit.
Outputs : --out report.json, and the per-pair rows next to it (<stem>_pairs.jsonl).
Run     : PYTHONPATH=src python -m trainer.eval_pairs --model runs/dpo-A/merged \
              --ref runs/sft/merged --pairs prefs/v1/armA/val.jsonl --out runs/dpo-A/eval_val.json
          torch / transformers are imported lazily: the pure helpers here are unit-tested in
          the root env (tests/unit/test_trainer_eval.py).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

from shared.io_utils import read_jsonl, write_json, write_jsonl
from shared.schemas import PreferencePair
from shared.train_format import spoken_spans
from trainer.eval_stats import overlap_mask, pair_report, report_header

PROBE = "⁣PROBE⁣"   # a completion no template rewrites, to find the end-of-turn text


# =============================================================================
# 1. Pure helpers (no torch)
# =============================================================================
def completion_stats(token_logps: list[float], spoken: list[bool]) -> dict:
    """Sum of logps over all completion tokens and over the spoken ones, with their counts."""
    lp = np.asarray(token_logps, dtype=float)
    mask = np.asarray(spoken, dtype=bool)
    if lp.shape != mask.shape:
        raise ValueError(f"{lp.size} logps but {mask.size} mask entries")
    return {"sum": float(lp.sum()), "n": int(lp.size),
            "spoken_sum": float(lp[mask].sum()), "n_spoken": int(mask.sum())}


def spoken_mean(stats: dict) -> float:
    return stats["spoken_sum"] / stats["n_spoken"] if stats["n_spoken"] else 0.0


def pair_margins(pol_c: dict, pol_r: dict, ref_c: dict | None = None, ref_r: dict | None = None,
                 beta: float = 0.1) -> dict:
    """Margins (> 0 = chosen preferred) from completion_stats of chosen / rejected."""
    out = {"loglik_sum": pol_c["sum"] - pol_r["sum"],
           "loglik_spoken_mean": spoken_mean(pol_c) - spoken_mean(pol_r)}
    if ref_c is not None and ref_r is not None:
        out["dpo"] = beta * ((pol_c["sum"] - ref_c["sum"]) - (pol_r["sum"] - ref_r["sum"]))
        out["ref_loglik_sum"] = ref_c["sum"] - ref_r["sum"]
        out["ref_loglik_spoken_mean"] = spoken_mean(ref_c) - spoken_mean(ref_r)
    return out


def end_of_turn(prompt_text: str, full_text: str, probe: str = PROBE) -> tuple[str | None, str]:
    """(end-of-turn text, what the template puts between the generation prompt and the content).

    `full_text` is the template rendered with an assistant message whose content is `probe`;
    `prompt_text` the same messages without it and add_generation_prompt=True. The end-of-turn
    text is what follows the probe, minus trailing whitespace (the newline after <|im_end|> is
    never generated). Returns (None, ...) when the full render does not extend the prompt.
    """
    if not full_text.startswith(prompt_text) or probe not in full_text[len(prompt_text):]:
        return None, ""
    rest = full_text[len(prompt_text):]
    between = rest[:rest.index(probe)]
    tail = rest[rest.index(probe) + len(probe):].rstrip()
    return (tail or None), between


def load_pairs(path: str, swapped: bool = False, limit: int | None = None
               ) -> tuple[list[PreferencePair], int]:
    """Validated pairs (file order), and how many were skipped for lacking prompt_swapped."""
    pairs = [PreferencePair.model_validate(r) for r in read_jsonl(path)]
    skipped = 0
    if swapped:
        kept = [p for p in pairs if p.prompt_swapped]
        skipped = len(pairs) - len(kept)
        pairs = kept
    return (pairs[:limit] if limit else pairs), skipped


def model_identity(path: str) -> dict:
    """The model as given, plus the run_id from <dir>/run.json or <dir>/../run.json if any."""
    out = {"path": path, "run_id": None}
    for cand in (Path(path) / "run.json", Path(path).parent / "run.json"):
        if cand.is_file():
            try:
                out["run_id"] = json.loads(cand.read_text()).get("run_id")
            except (OSError, ValueError):
                pass
            break
    return out


def default_revision(model: str, revision: str | None) -> str | None:
    """The pinned base revision when `model` is the config's base model id and none is given."""
    if revision or os.path.isdir(model):
        return revision
    try:
        from shared.config import load_config
        tr = load_config().get("trainer") or {}
    except OSError:
        return revision
    return tr.get("base_model_revision") if model == tr.get("base_model") else revision


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 2. Model loading and chat template (torch / transformers, lazy)
# =============================================================================
# load_model builds the same class as trainer.common.load_model (Qwen3_5ForConditionalGeneration,
# text-only) but also accepts tiny CausalLM test models and an explicit --device. The prompt is
# rendered by trainer.common.render_prompt itself, so training, eval and sampling share one
# template call.
def pick_device(device: str | None = None) -> str:
    import torch

    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(path: str, revision: str | None = None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, revision=revision)
    if tok.chat_template is None:   # some VLM repos keep the template on the processor only
        from transformers import AutoProcessor

        tok.chat_template = AutoProcessor.from_pretrained(path, revision=revision).chat_template
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, revision: str | None = None, device: str | None = None,
               dtype: str | None = None):
    """The model as the trainer loads it: Qwen3_5ForConditionalGeneration (the VLM class, used
    text-only) for model_type qwen3_5, else AutoModelForCausalLM (tiny test models). eval mode."""
    import torch
    import transformers

    device = pick_device(device)
    torch_dtype = getattr(torch, dtype) if dtype else (
        torch.bfloat16 if device.startswith("cuda") else torch.float32)
    cfg = transformers.AutoConfig.from_pretrained(path, revision=revision)
    if getattr(cfg, "model_type", "") == "qwen3_5":
        cls = transformers.Qwen3_5ForConditionalGeneration
    else:
        cls = transformers.AutoModelForCausalLM
    model = cls.from_pretrained(path, revision=revision, dtype=torch_dtype)
    return model.to(device).eval()


def render_prompt(tokenizer, messages: list[dict]) -> str:
    """Prompt text exactly as served by Ollama with think: false (trainer.common.render_prompt)."""
    from trainer.common import render_prompt as _render

    return _render(tokenizer, messages)


def template_end_of_turn(tokenizer, messages: list[dict]) -> dict:
    """{'eot': '<|im_end|>', 'between': ''}: how the template closes an assistant turn."""
    prompt = render_prompt(tokenizer, messages)
    full = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": PROBE}], tokenize=False,
        enable_thinking=False)
    eot, between = end_of_turn(prompt, full)
    return {"eot": eot or tokenizer.eos_token, "between": between,
            "prompt_is_prefix": eot is not None, "eot_from": "template" if eot else "eos_token"}


def encode(tokenizer, prompt_text: str, completion: str, eot: str) -> dict:
    """Token ids of prompt + completion + eot, and the spoken mask of the completion tokens."""
    p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    enc = tokenizer(completion + eot, add_special_tokens=False, return_offsets_mapping=True)
    spoken = overlap_mask(enc["offset_mapping"], spoken_spans(completion))
    return {"ids": list(p_ids) + list(enc["input_ids"]), "n_prompt": len(p_ids),
            "spoken": spoken}


def sequence_logps(model, encoded: list[dict], batch_size: int = 4) -> list[list[float]]:
    """Per-token logps of each sequence's completion part. Right padding (real tokens keep
    positions 0..L-1 and never see a pad, which also holds for the linear-attention layers);
    batches are length-sorted to waste little compute on padding."""
    import torch

    device = next(model.parameters()).device
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]["ids"]))
    out: list[list[float] | None] = [None] * len(encoded)
    with torch.inference_mode():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            width = max(len(encoded[i]["ids"]) for i in idx)
            ids = torch.zeros((len(idx), width), dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                seq = encoded[i]["ids"]
                ids[row, :len(seq)] = torch.tensor(seq)
                mask[row, :len(seq)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                           use_cache=False).logits
            for row, i in enumerate(idx):
                n_p, n = encoded[i]["n_prompt"], len(encoded[i]["ids"])
                lg = logits[row, n_p - 1:n - 1].float()        # position t predicts token t+1
                tgt = ids[row, n_p:n].to(device)
                lp = lg.gather(-1, tgt[:, None]).squeeze(-1) - torch.logsumexp(lg, dim=-1)
                out[i] = lp.cpu().tolist()
            del logits
    return out  # type: ignore[return-value]


def score_model(model_path: str, pairs: list[PreferencePair], swapped: bool, args) -> dict:
    """Load one model, score every pair's chosen and rejected; returns stats and template info."""
    import torch

    revision = default_revision(model_path, getattr(args, "revision", None))
    tok = load_tokenizer(model_path, revision)
    prompts = [p.prompt_swapped if swapped else p.prompt for p in pairs]
    template = template_end_of_turn(tok, prompts[0])
    encoded = []
    for prompt, pair in zip(prompts, pairs, strict=True):
        text = render_prompt(tok, prompt)
        encoded.append(encode(tok, text, pair.chosen, template["eot"]))
        encoded.append(encode(tok, text, pair.rejected, template["eot"]))
    model = load_model(model_path, revision, args.device, args.dtype)
    logps = sequence_logps(model, encoded, args.batch_size)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    stats = [completion_stats(lp, e["spoken"]) for lp, e in zip(logps, encoded, strict=True)]
    return {"chosen": stats[0::2], "rejected": stats[1::2], "template": template,
            "prompt_tokens": [e["n_prompt"] for e in encoded[0::2]], "revision": revision}


# =============================================================================
# 3. Report
# =============================================================================
def build_report(pairs: list[PreferencePair], pol: dict, ref: dict | None, beta: float,
                 n_boot: int, seed: int) -> tuple[dict, list[dict]]:
    """Metrics block of report.json and the per-pair rows (pure: no model needed)."""
    rows, margins = [], {}
    for i, p in enumerate(pairs):
        m = pair_margins(pol["chosen"][i], pol["rejected"][i],
                         ref["chosen"][i] if ref else None, ref["rejected"][i] if ref else None,
                         beta)
        for k, v in m.items():
            margins.setdefault(k, []).append(v)
        rows.append({
            "i": i, "chosen_vid": p.meta.chosen_vid, "rejected_vid": p.meta.rejected_vid,
            "chosen_creator": p.meta.chosen_creator, "rejected_creator": p.meta.rejected_creator,
            "pair_tier": p.meta.pair_tier, "arm": p.meta.arm, "length_s": p.meta.length_s,
            "label_margin": p.meta.margin,
            "policy": {"chosen": pol["chosen"][i], "rejected": pol["rejected"][i]},
            **({"ref": {"chosen": ref["chosen"][i], "rejected": ref["rejected"][i]}}
               if ref else {}),
            "margins": m,
        })
    tiers = [p.meta.pair_tier for p in pairs]
    chosen_c = [p.meta.chosen_creator for p in pairs]
    rejected_c = [p.meta.rejected_creator for p in pairs]
    metrics = {k: pair_report(v, tiers, chosen_c, rejected_c, n_boot, seed)
               for k, v in margins.items()}
    n_c = np.array([s["n"] for s in pol["chosen"]], dtype=float)
    n_r = np.array([s["n"] for s in pol["rejected"]], dtype=float)
    lengths = {
        "mean_completion_tokens": {"chosen": float(n_c.mean()) if n_c.size else None,
                                   "rejected": float(n_r.mean()) if n_r.size else None},
        "chosen_longer_rate": float(np.mean(n_c > n_r)) if n_c.size else None,
        "mean_prompt_tokens": float(np.mean(pol["prompt_tokens"])) if pairs else None,
    }
    return {"primary": "dpo" if ref else "loglik_spoken_mean", "metrics": metrics,
            "lengths": lengths}, rows


def pairs_rows_path(out: str) -> str:
    return f"{out.removesuffix('.json')}_pairs.jsonl"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged HF dir or HF id (the policy)")
    ap.add_argument("--ref", default=None, help="DPO reference (the SFT merged dir)")
    ap.add_argument("--revision", default=None,
                    help="HF revision for an HF-id model (default: config trainer pin)")
    ap.add_argument("--pairs", required=True, help="PreferencePair JSONL (local or gs://)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--swapped", action="store_true", help="score under prompt_swapped")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, help="bfloat16 | float32 (default by device)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, help="report.json path")
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    pairs, skipped = load_pairs(args.pairs, args.swapped, args.limit)
    if not pairs:
        raise SystemExit(f"no pairs to score in {args.pairs} (swapped={args.swapped})")
    # reference first, then the policy: one model in memory at a time
    ref = score_model(args.ref, pairs, args.swapped, args) if args.ref else None
    pol = score_model(args.model, pairs, args.swapped, args)
    block, rows = build_report(pairs, pol, ref, args.beta, args.bootstrap, args.seed)

    header = report_header(
        tool="eval_pairs", backend="hf", model=args.model, n=len(pairs), seed=args.seed,
        extra={"model_run_id": model_identity(args.model)["run_id"],
               "model_revision": pol["revision"],
               "ref": args.ref, "ref_run_id": model_identity(args.ref)["run_id"] if args.ref
               else None,
               "pairs_file": args.pairs, "swapped": args.swapped,
               "n_skipped_no_prompt_swapped": skipped, "beta": args.beta,
               "bootstrap": args.bootstrap, "limit": args.limit,
               "template": pol["template"],
               "ref_template": ref["template"] if ref else None})
    report = {**header, **block}
    write_json(report, args.out)
    write_jsonl(rows, pairs_rows_path(args.out))
    acc = report["metrics"][report["primary"]]["accuracy"]
    print(f"{report['primary']} accuracy {acc['estimate']:.3f} "
          f"[{acc['ci_low']:.3f}, {acc['ci_high']:.3f}] on {acc['n']} pairs, "
          f"{acc['n_clusters']} creators -> {args.out}")
    return report


if __name__ == "__main__":
    main()
