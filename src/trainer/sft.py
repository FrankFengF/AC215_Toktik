"""
sft.py -- supervised fine-tuning of Qwen3.5-2B on the real scripts, with loss on all but the hashtags.

Purpose : Step 2 of docs/ms4/dpo_plan.md. LoRA (config/train_sft.yaml) on the language model's
          linear layers. Each prefs sft row becomes
              chat template(prompt, enable_thinking=False) + completion + <|im_end|>
          with labels -100 on the prompt and on the hashtag list's contents
          (shared.train_format.loss_spans); the rest of the completion -- structure, times,
          shots, the empty on_screen_text, the spoken text -- and the end-of-turn token
          carry loss. Rows longer than
          max_length are dropped and counted. The HF Trainer runs it with a padding collator;
          the loss is normalised by the number of label tokens across gradient accumulation.
          Eval loss on sft/val.jsonl. At the end the adapter is merged into the base
          (merge.py) -> <out>/merged/, the init of DPO and of the arm-B sampler.
Inputs  : --config config/train_sft.yaml (+ config/pipeline.yaml trainer:),
          --prefs <prefs dir> with sft/train.jsonl and sft/val.jsonl (local or gs://)
Outputs : <out>/run.json, adapter/, adapter-epoch<N>/, merged/, checkpoints/, log_history.json;
          with --upload the run dir is copied to gs://<bucket>/models/sft/<run_id>/ and every
          checkpoint is mirrored there as it is saved.
Run     : PYTHONPATH=src python -m trainer.sft --config config/train_sft.yaml \
              --prefs gs://scriptcue-ac215/prefs/v1 --out /content/runs/sft \
              [--max-steps N] [--limit N] [--epochs E] [--no-wandb] [--upload] [--resume [gs://...]]
          Step 0 gate: --limit 200 --max-steps 50. Smoke test on CPU:
              --model-override trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from shared.io_utils import read_jsonl
from trainer.common import (
    IGNORE,
    PadCollator,
    add_lora,
    effective_batch,
    finish_run,
    init_wandb,
    load_model,
    load_tokenizer,
    load_train_config,
    make_run_id,
    open_run,
    prefs_record,
    run_callbacks,
    run_record,
    run_uri,
    tokenize_sft_row,
    training_args,
    wandb_enabled,
    write_run_json,
)
from trainer.merge import merge


def build_features(tokenizer, rows: list[dict], max_length: int) -> tuple[list[dict], dict]:
    """Tokenized rows and what happened to them (kept, dropped, share of tokens with loss)."""
    feats = [f for row in rows if (f := tokenize_sft_row(tokenizer, row, max_length))]
    lengths = [len(f["input_ids"]) for f in feats]
    n_label = sum(sum(t != IGNORE for t in f["labels"]) for f in feats)
    return feats, {
        "rows": len(rows), "kept": len(feats), "dropped_too_long": len(rows) - len(feats),
        "tokens": sum(lengths), "label_tokens": n_label,
        "label_fraction": round(n_label / max(sum(lengths), 1), 4),
        "max_len": max(lengths, default=0),
        "mean_len": round(sum(lengths) / max(len(lengths), 1), 1),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT with LoRA, loss on all but the hashtags.")
    p.add_argument("--config", default="config/train_sft.yaml")
    p.add_argument("--prefs", required=True, help="prefs/<version> dir (local or gs://)")
    p.add_argument("--out", required=True, help="run dir (put it on Drive or use --upload)")
    p.add_argument("--max-steps", type=int, help="stop after N optimizer steps")
    p.add_argument("--limit", type=int, help="use the first N train rows and at most N val rows")
    p.add_argument("--epochs", type=float, help="override train.epochs")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--upload", action="store_true", help="copy the run dir to GCS")
    p.add_argument("--resume", nargs="?", const="local", metavar="GS_RUN_DIR",
                   help="continue the run in --out (or download gs://.../<run_id> into it first)")
    p.add_argument("--model-override", help="debug only: another HF id / dir as the base")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.model_override:
        cfg.update(base_model=args.model_override, base_model_revision=None)
    cfg["cli"] = {k: v for k, v in vars(args).items() if k != "config"}
    cfg["effective_batch"] = effective_batch(cfg)

    out = Path(args.out)
    run_id, checkpoint = open_run(out, args.resume, lambda: make_run_id("sft"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"[sft] run {run_id}" + (f", resuming from {checkpoint}" if checkpoint else ""))

    from transformers import Trainer, set_seed
    from transformers.loss.loss_utils import ForCausalLMLoss

    set_seed(int(cfg["seed"]))
    base, revision = cfg["base_model"], cfg["base_model_revision"]
    tok = load_tokenizer(base, revision)
    prefs = args.prefs.rstrip("/")
    train_rows = read_jsonl(f"{prefs}/sft/train.jsonl")[: args.limit or None]
    val_rows = read_jsonl(f"{prefs}/sft/val.jsonl")[: args.limit or None]
    train, train_stats = build_features(tok, train_rows, int(cfg["max_length"]))
    val, val_stats = build_features(tok, val_rows, int(cfg["max_length"]))
    print(f"[sft] train {train_stats}\n[sft] val   {val_stats}")
    if not train:
        raise SystemExit("no training rows left")

    wb = init_wandb(wandb_enabled(args.no_wandb), run_id, "sft", cfg)
    uri = run_uri("sft", run_id, cfg["models_prefix"]) if args.upload else None
    record = run_record(run_id, "sft", cfg, {**prefs_record(prefs), "train": train_stats,
                                             "val": val_stats},
                        wandb_run=getattr(wb, "url", None))
    write_run_json(out, record)

    model = add_lora(load_model(base, revision, for_training=True), cfg)
    vocab = model.config.get_text_config().vocab_size

    def loss_fn(outputs, labels, num_items_in_batch=None):
        # sum over label tokens / label tokens in the whole accumulated batch
        return ForCausalLMLoss(outputs.logits, labels, vocab, num_items_in_batch=num_items_in_batch)

    trainer = Trainer(
        model=model,
        args=training_args(cfg, out, run_id, "wandb" if wb else "none", args.max_steps,
                           has_eval=bool(val)),
        train_dataset=train, eval_dataset=val or None,
        data_collator=PadCollator(tok.pad_token_id),
        compute_loss_func=loss_fn,
        callbacks=run_callbacks(out, uri),
    )
    result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = dict(result.metrics)
    if val:
        metrics.update(trainer.evaluate())
    model.save_pretrained(str(out / "adapter"))
    log_history = trainer.state.log_history
    del trainer, model
    gc.collect()

    record["merge"] = merge(base, out / "adapter", out / "merged", revision=revision)
    record["metrics"] = metrics
    finish_run(out, record, log_history, wb, uri)
    print(f"[sft] done: {out}/merged  ({run_id})")


if __name__ == "__main__":
    main()
