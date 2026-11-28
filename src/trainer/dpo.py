"""
dpo.py -- DPO on preference pairs: a small, transparent sigmoid DPO on transformers.Trainer.

Purpose : Step 3 of docs/ms4/dpo_plan.md. Policy = the SFT merged model + a new LoRA (same
          targets as SFT); reference = the same model with the adapter disabled
          (`with model.disable_adapter():`), so there is no second copy in memory. Per pair:
              logp(y) = sum over the response tokens and <|im_end|> of log pi(token | prefix)
              r(y)    = beta * (logp_policy(y) - logp_reference(y))
              loss    = -log sigmoid(r(chosen) - r(rejected))
          Chosen and rejected differ only in spoken text by construction (pair_problem checks
          it), so the structural tokens nearly cancel. Logged on train and on --val-pairs (the
          held-out arm-A val pairs for both arms): rewards/chosen, rewards/rejected,
          rewards/accuracies (share with r(chosen) > r(rejected)), rewards/margins,
          logps/chosen, logps/rejected. The reference log-probs are computed on the fly (one
          no-grad forward per step), which keeps resume and the data pipeline trivial.
          Why not TRL's DPOTrainer: TRL 1.19 would take its text path for a plain tokenizer and
          accepts per-row chat_template_kwargs, so it may well work, but it re-renders and
          re-tokenizes the conversational rows itself and was not verified on
          Qwen3_5ForConditionalGeneration. This file renders the prompt exactly as SFT and
          serving do, appends the pre-rendered render_target responses, computes logits only
          where they are needed, and was smoke-tested on the real class (tiny random weights).
Inputs  : --config config/train_dpo.yaml, --sft <SFT run>/merged, --pairs <PreferencePair jsonl>
          (prefs armA/train.jsonl, or the arm-B file from trainer.sample), --val-pairs
          <prefs>/armA/val.jsonl, --arm A|B, --beta
Outputs : <out>/run.json, adapter/, adapter-epoch<N>/, merged/, checkpoints/, log_history.json;
          --upload copies them to gs://<bucket>/models/dpo/<run_id>/.
Run     : PYTHONPATH=src python -m trainer.dpo --config config/train_dpo.yaml \
              --sft /content/runs/sft/merged --pairs <prefs>/armA/train.jsonl \
              --val-pairs <prefs>/armA/val.jsonl --arm A --beta 0.1 --out /content/runs/dpo-A-0.1 \
              [--max-steps N] [--limit N] [--epochs E] [--no-wandb] [--upload] [--resume [gs://...]]
"""

from __future__ import annotations

import argparse
import gc
from collections import defaultdict
from pathlib import Path

from trainer.common import (
    IGNORE,
    add_lora,
    dpo_batch_lists,
    effective_batch,
    finish_run,
    init_wandb,
    load_model,
    load_pairs,
    load_tokenizer,
    load_train_config,
    make_run_id,
    open_run,
    read_run_json,
    run_callbacks,
    run_record,
    run_uri,
    tokenize_pair,
    training_args,
    wandb_enabled,
    write_run_json,
)
from trainer.merge import merge


# -----------------------------------------------------------------------------
# 1. Log-probs and the loss
# -----------------------------------------------------------------------------
def sequence_logps(model, input_ids, attention_mask, labels):
    """Per row: sum of log p(token) over the positions whose label is not -100.

    `labels` are aligned with `input_ids` (the label of position t is the token at t). Only the
    logits from the first response position on are computed (logits_to_keep), and the
    log-softmax is taken row by row in fp32, so a 248k vocabulary does not need [B, L, V] fp32.
    """
    import torch

    first = max(int((labels != IGNORE).int().argmax(-1).min()), 1)
    keep = labels.shape[1] - first + 1               # logits of positions first-1 .. L-1
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                   logits_to_keep=keep).logits[:, :-1]
    targets = labels[:, first:]
    token_logps = torch.stack([
        torch.log_softmax(row.float(), dim=-1).gather(-1, t.clamp(min=0)[:, None])[:, 0]
        for row, t in zip(logits, targets, strict=True)])
    return (token_logps * (targets != IGNORE)).sum(-1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float):
    """Sigmoid DPO loss (mean over pairs) and the logged statistics as floats."""
    import torch.nn.functional as F

    r_chosen = beta * (policy_chosen - ref_chosen)
    r_rejected = beta * (policy_rejected - ref_rejected)
    margin = r_chosen - r_rejected
    loss = -F.logsigmoid(margin).mean()
    stats = {
        "rewards/chosen": r_chosen.mean(), "rewards/rejected": r_rejected.mean(),
        "rewards/accuracies": (margin > 0).float().mean(), "rewards/margins": margin.mean(),
        "logps/chosen": policy_chosen.mean(), "logps/rejected": policy_rejected.mean(),
    }
    return loss, {k: float(v.detach()) for k, v in stats.items()}


class PairCollator:
    """[chosen..., rejected...] right-padded, labels -100 on prompt and padding."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        return {k: torch.tensor(v) for k, v in dpo_batch_lists(features, self.pad_id).items()}


def dpo_trainer_class():
    """transformers.Trainer with the DPO loss (built lazily: transformers is a GPU-side dep)."""
    import torch
    from transformers import Trainer

    class DPOTrainer(Trainer):
        def __init__(self, *args, beta: float, **kwargs):
            super().__init__(*args, **kwargs)
            self.beta = beta
            self.model_accepts_loss_kwargs = False      # our loss is a mean over pairs
            self._stats = {"train": defaultdict(list), "eval": defaultdict(list)}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            n = inputs["input_ids"].shape[0] // 2
            policy = sequence_logps(model, **inputs)
            with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                ref = sequence_logps(model, **inputs)
            loss, stats = dpo_loss(policy[:n], policy[n:], ref[:n], ref[n:], self.beta)
            for k, v in stats.items():       # (batch mean, pairs) -> exact mean over pairs
                self._stats["train" if model.training else "eval"][k].append((v, n))
            return (loss, {"policy_logps": policy}) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                loss = self.compute_loss(model, inputs)
            return loss.detach(), None, None

        def log(self, logs, start_time=None):
            split = "eval" if "eval_loss" in logs else "train"
            prefix = "eval_" if split == "eval" else ""
            logs.update({prefix + k: sum(m * n for m, n in v) / sum(n for _, n in v)
                         for k, v in self._stats[split].items() if v})
            self._stats[split].clear()
            super().log(logs, start_time)

    return DPOTrainer


# -----------------------------------------------------------------------------
# 2. CLI
# -----------------------------------------------------------------------------
def build_features(tokenizer, rows: list[dict], max_length: int) -> tuple[list[dict], dict]:
    feats = [f for row in rows if (f := tokenize_pair(tokenizer, row, max_length))]
    return feats, {"pairs": len(rows), "kept": len(feats),
                   "dropped_too_long": len(rows) - len(feats)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sigmoid DPO with LoRA on the SFT model.")
    p.add_argument("--config", default="config/train_dpo.yaml")
    p.add_argument("--sft", required=True, help="the SFT run's merged/ dir")
    p.add_argument("--pairs", required=True, help="train PreferencePair jsonl")
    p.add_argument("--val-pairs", help="held-out PreferencePair jsonl (prefs armA/val.jsonl)")
    p.add_argument("--arm", required=True, choices=["A", "B"])
    p.add_argument("--beta", type=float, help="override config beta")
    p.add_argument("--out", required=True)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--limit", type=int, help="use the first N train pairs and at most N val pairs")
    p.add_argument("--epochs", type=float, help="override train.epochs")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--resume", nargs="?", const="local", metavar="GS_RUN_DIR")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    if args.beta is not None:
        cfg["beta"] = args.beta
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    beta = float(cfg["beta"])
    sft = str(args.sft).rstrip("/")
    sft_run = read_run_json(Path(sft).parent) or {}
    if sft_run:   # the base this SFT model was trained from (the pinned one, or a debug override)
        cfg.update(base_model=sft_run.get("base_model"),
                   base_model_revision=sft_run.get("base_model_revision"))
    cfg["cli"] = {k: v for k, v in vars(args).items() if k != "config"}
    cfg["effective_batch"] = effective_batch(cfg)

    out = Path(args.out)
    run_id, checkpoint = open_run(out, args.resume,
                                  lambda: make_run_id("dpo", arm=args.arm, beta=beta))
    out.mkdir(parents=True, exist_ok=True)
    print(f"[dpo] run {run_id}" + (f", resuming from {checkpoint}" if checkpoint else ""))

    from transformers import set_seed

    set_seed(int(cfg["seed"]))
    tok = load_tokenizer(sft)
    train_rows, train_dropped = load_pairs(args.pairs, arm=args.arm, limit=args.limit)
    val_rows, val_dropped = (load_pairs(args.val_pairs, limit=args.limit) if args.val_pairs
                             else ([], {}))
    train, train_stats = build_features(tok, train_rows, int(cfg["max_length"]))
    val, val_stats = build_features(tok, val_rows, int(cfg["max_length"]))
    train_stats["dropped_checks"] = dict(train_dropped)
    val_stats["dropped_checks"] = dict(val_dropped)
    print(f"[dpo] train {train_stats}\n[dpo] val   {val_stats}")
    if not train:
        raise SystemExit("no training pairs left")

    wb = init_wandb(wandb_enabled(args.no_wandb), run_id, "dpo", cfg)
    uri = run_uri("dpo", run_id, cfg["models_prefix"]) if args.upload else None
    data = {"pairs": args.pairs, "val_pairs": args.val_pairs, "arm": args.arm, "sft_model": sft,
            "sft_run_id": sft_run.get("run_id"), "train": train_stats, "val": val_stats}
    record = run_record(run_id, "dpo", cfg, data, wandb_run=getattr(wb, "url", None))
    write_run_json(out, record)

    model = add_lora(load_model(sft, for_training=True), cfg)
    trainer = dpo_trainer_class()(
        model=model,
        args=training_args(cfg, out, run_id, "wandb" if wb else "none", args.max_steps,
                           has_eval=bool(val)),
        train_dataset=train, eval_dataset=val or None,
        data_collator=PairCollator(tok.pad_token_id),
        callbacks=run_callbacks(out, uri),
        beta=beta,
    )
    result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = dict(result.metrics)
    if val:
        metrics.update(trainer.evaluate())
    model.save_pretrained(str(out / "adapter"))
    log_history = trainer.state.log_history
    del trainer, model
    gc.collect()

    record["merge"] = merge(sft, out / "adapter", out / "merged")
    record["metrics"] = metrics
    finish_run(out, record, log_history, wb, uri)
    print(f"[dpo] done: {out}/merged  ({run_id})")


if __name__ == "__main__":
    main()
