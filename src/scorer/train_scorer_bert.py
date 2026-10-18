"""
train_scorer_bert.py - M2.9 scorer, v2 rung: a fine-tuned encoder

*** RESEARCH, NOT THE DEPLOYED SCORER. ***
The deployed scorer is train_scorer.py (TF-IDF + ridge). The run recorded in
docs/experiments.md section 2 is a VANILLA DistilBERT with no hyperparameter
search: it beats v1 on every between-creator metric and loses on every
within-creator metric, which is the primary estimand, with all of its intervals
covering chance. Training loss falls while validation stays flat, so the run
bounds this configuration, not encoders in general. Do not merge this as the
scorer until a run beats v1 on within-creator metrics by more than the interval
width. Open items are listed in docs/experiments.md section 2.

Purpose: the third rung of the ladder the TF specified (mean -> TF-IDF + linear
         -> fine-tuned DistilBERT/ModernBERT). Answers one question: does a
         contextual encoder beat the bag-of-words scorer by MORE than the
         confidence intervals allow? TF-IDF cannot see word order, so
         "this is not a scam" and "this is a scam" are near-identical to it.
Inputs:  processed/<version>/modeling.parquet (the modeling subset saved by
         preprocess -- the same rows train_scorer.py uses), config/pipeline.yaml
Outputs: scorer_v2/<version>[/<tag>]/{metrics.json, manifest.json}; weights only
         with --save-model (~265MB), since a sweep does not need them

         NOT under scorer/<version>/: that directory is the deployed model and is
         DVC-tracked, so dropping ~250MB of research weights into it would push
         them to the bucket as part of the production artefact.
Run:     uv run --project src/scorer --group bert \
             python src/scorer/train_scorer_bert.py
         uv run --project src/scorer --group bert \
             python src/scorer/train_scorer_bert.py --epochs 1 --sample 500

Comparability is the whole point of this file
    It reuses train_scorer.py's subset, split, target variants and -- critically
    -- its evaluation functions unchanged. A v2 number computed with its own
    metric code would not be comparable to v1, and the comparison is the
    deliverable. Nothing about the evaluation is reimplemented here.

Runs on Apple Silicon (MPS) or CPU; no CUDA required. ~7.3K training rows.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scorer.train_scorer import apply_target, build_text, evaluate, fit_target, take_sample
from shared.config import data_version, load_config, sample_n
from shared.io_utils import data_path, write_json
from shared.manifest import build_manifest, write_manifest
from shared.subset import MODELING_FILE, load_modeling_rows

SEED = 42


# ---- 1. reproducibility and device -----------------------------------------
def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested=None):
    """MPS on Apple Silicon, CUDA if present, else CPU.

    MPS kernels are not bit-deterministic even with seeds fixed, so two runs can
    differ slightly. That is below the +-0.05 interval width this evaluation can
    resolve anyway, but it is why no exact-reproduction claim is made for v2.
    """
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---- 2. data ----------------------------------------------------------------
class TextTargets(Dataset):
    """Pre-tokenised so the tokeniser runs once, not once per epoch."""

    def __init__(self, texts, Y, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                             padding="max_length", return_tensors="pt")
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return self.Y.shape[0]

    def __getitem__(self, i):
        return ({"input_ids": self.enc["input_ids"][i],
                 "attention_mask": self.enc["attention_mask"][i]}, self.Y[i])


# ---- 2b. within-creator pairs and the ranking objective ---------------------
# Why a ranking loss at all. The v1-vs-v2 comparison (docs/experiments.md 2) put
# the blame on the objective rather than the architecture: under a pooled MSE,
# predicting WHICH CREATOR posted a video buys most of the available squared
# error, because creator identity explains ~65% of outcome variance. Ordering
# two videos by the SAME creator buys almost none, and that is the thing we
# need. A loss defined only on within-creator pairs cannot take that shortcut --
# the creator is constant inside every pair, so the creator effect cancels.

def make_within_creator_pairs(df, max_per_creator, seed=SEED):
    """All (i, j) index pairs that share a creator, capped per creator.

    The cap matters: train has 5,242 creators for 7,270 rows, but the largest
    single creator has 149 videos and would contribute 11,026 of the 26,968
    available pairs -- 41% of the objective from one account. Capping makes the
    loss represent creators roughly equally instead.
    """
    rng = np.random.default_rng(seed)
    out = []
    for idx in df.groupby("creator").indices.values():
        if len(idx) < 2:
            continue
        ii, jj = np.triu_indices(len(idx), k=1)
        pairs = np.stack([idx[ii], idx[jj]], axis=1)
        if len(pairs) > max_per_creator:
            pairs = pairs[rng.choice(len(pairs), max_per_creator, replace=False)]
        out.append(pairs)
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=int)


class PairDataset(Dataset):
    """Yields both members of a within-creator pair, pre-tokenised."""

    def __init__(self, texts, Y, pairs, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                             padding="max_length", return_tensors="pt")
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.pairs = torch.tensor(pairs, dtype=torch.long)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        i, j = self.pairs[k]
        return ({"input_ids": self.enc["input_ids"][i],
                 "attention_mask": self.enc["attention_mask"][i]},
                {"input_ids": self.enc["input_ids"][j],
                 "attention_mask": self.enc["attention_mask"][j]},
                self.Y[i], self.Y[j])


def ranknet_loss(si, sj, yi, yj, margin_eps=1e-6):
    """RankNet: -log sigmoid((si - sj) * sign(yi - yj)), averaged over heads.

    Pairs whose targets are tied contribute nothing (sign 0 masks them out).
    Scale-free by construction, which is the point -- it asks only for the
    ordering, which is exactly what every downstream consumer needs.
    """
    sign = torch.sign(yi - yj)
    keep = sign.abs() > margin_eps
    if keep.sum() == 0:
        return (si.sum() * 0.0)
    diff = (si - sj) * sign
    return nn.functional.softplus(-diff)[keep].mean()


# ---- 3. model ---------------------------------------------------------------
class MultiHeadRegressor(nn.Module):
    """One shared encoder, one linear head per engagement metric.

    This is the first point in the project where multi-task structure can do
    anything: v1's multi-output ridge is mathematically three independent
    regressions sharing a design matrix, so it shares no information. Here the
    encoder is shared, so the three targets regularise each other. Whether that
    helps is an empirical question -- the three outcomes correlate only
    0.34-0.42 (Spearman), so the gain may be small.
    """

    def __init__(self, model_name, n_targets, dropout=0.1, attn_impl=None):
        super().__init__()
        # attn_impl="eager" is required on MPS: once lower layers are frozen,
        # torch routes attention through scaled_dot_product_attention, whose MPS
        # kernel raises NotImplementedError on dropout. CUDA keeps the faster
        # SDPA path.
        kw = {"attn_implementation": attn_impl} if attn_impl else {}
        self.encoder = AutoModel.from_pretrained(model_name, **kw)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.Linear(hidden, n_targets)

    def freeze_lower(self, n_layers):
        """Freeze embeddings and the first n transformer layers.

        With 7,270 rows against 66M parameters the vanilla run overfits (train
        loss falls, validation flat). Freezing the lower stack is the cheapest
        way to cut effective capacity without touching the data.
        """
        if n_layers <= 0:
            return 0
        frozen = 0
        for prm in self.encoder.embeddings.parameters():
            prm.requires_grad = False
            frozen += prm.numel()
        layers = getattr(self.encoder, "transformer", self.encoder).layer
        for layer in layers[:n_layers]:
            for prm in layer.parameters():
                prm.requires_grad = False
                frozen += prm.numel()
        return frozen

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean-pool over real tokens. DistilBERT has no pooler, and mean pooling
        # is the better default for regression than taking [CLS] untrained.
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.heads(self.dropout(pooled))


# ---- 4. train one configuration --------------------------------------------
def train_one(cfg, args, device, tr, va, te, targets, text_variant, target_variant):
    """Fine-tune on one (text variant, target variant) and evaluate on val/test."""
    eng = cfg["engagement"]
    tok = AutoTokenizer.from_pretrained(args.model)

    texts = {k: build_text(d, text_variant) for k, d in
             (("train", tr), ("val", va), ("test", te))}

    transforms = {m: fit_target(target_variant, m, tr, eng) for m in targets}
    Y = {k: np.column_stack([apply_target(transforms[m], d) for m in targets])
         for k, d in (("train", tr), ("val", va), ("test", te))}

    # Standardise each target with TRAIN statistics. Without this the MSE is
    # dominated by whichever metric has the widest spread (shares, sd 0.63, vs
    # likes at 0.21) and the heads would be trained very unequally.
    mu, sd = Y["train"].mean(0), Y["train"].std(0)
    sd[sd == 0] = 1.0
    Yz = {k: (v - mu) / sd for k, v in Y.items()}

    ds = {k: TextTargets(texts[k], Yz[k], tok, args.max_len) for k in texts}
    dl_eval = {k: DataLoader(ds[k], batch_size=args.batch_size * 2, shuffle=False)
               for k in ("val", "test")}

    # Pointwise MSE iterates rows; the ranking losses iterate within-creator
    # pairs. For `both`, one forward pass over the 2P texts of a pair batch
    # serves both terms -- note that restricts the MSE term to rows that appear
    # in some pair (the multi-video creators, ~38% of train).
    pairwise = args.loss in ("pairwise", "both")
    if pairwise:
        pairs = make_within_creator_pairs(tr, args.pair_cap)
        if len(pairs) == 0:
            raise ValueError("no within-creator pairs in train -- use --loss mse")
        print(f"    within-creator training pairs: {len(pairs):,} "
              f"(cap {args.pair_cap}/creator)")
        dl_train = DataLoader(PairDataset(texts["train"], Yz["train"], pairs, tok,
                                          args.max_len),
                              batch_size=args.batch_size, shuffle=True)
    else:
        dl_train = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True)

    attn_impl = "eager" if device.type == "mps" else None
    model = MultiHeadRegressor(args.model, len(targets), attn_impl=attn_impl).to(device)
    if args.freeze_layers:
        n = model.freeze_lower(args.freeze_layers)
        print(f"    froze embeddings + {args.freeze_layers} layers ({n:,} params)")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    total = len(dl_train) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    loss_fn = nn.MSELoss()

    def predict(split):
        model.eval()
        out = []
        with torch.no_grad():
            for batch, _ in dl_eval[split]:
                batch = {k: v.to(device) for k, v in batch.items()}
                out.append(model(**batch).cpu().numpy())
        # back to the original target scale; monotone, so rank metrics are
        # unaffected, but it keeps the saved predictions interpretable
        return np.vstack(out) * sd + mu

    def val_score(P):
        """Mean within-creator pairwise accuracy on val -- the same criterion
        v1 uses to pick its ridge alpha, so the two rungs are selected alike."""
        vals = []
        for i, m in enumerate(targets):
            e = evaluate(va[f"{m}_log_rate"].to_numpy(float), P[:, i],
                         va["creator"], eng, n_boot=0)
            v = e["pairwise_accuracy_within_creator"]
            if v is not None:
                vals.append(v)
        return float(np.mean(vals)) if vals else 0.0

    best = {"score": -1.0, "epoch": -1, "state": None}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, item in enumerate(dl_train, 1):
            if pairwise:
                bi, bj, yi, yj = item
                bi = {k: v.to(device) for k, v in bi.items()}
                bj = {k: v.to(device) for k, v in bj.items()}
                yi, yj = yi.to(device), yj.to(device)
                si, sj = model(**bi), model(**bj)
                loss = ranknet_loss(si, sj, yi, yj)
                if args.loss == "both":
                    loss = loss + args.mse_weight * 0.5 * (loss_fn(si, yi) + loss_fn(sj, yj))
            else:
                batch, y = item
                batch = {k: v.to(device) for k, v in batch.items()}
                y = y.to(device)
                loss = loss_fn(model(**batch), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if step % 100 == 0:
                print(f"    epoch {ep} step {step}/{len(dl_train)} "
                      f"loss {running / step:.4f}", flush=True)
        vs = val_score(predict("val"))
        history.append({"epoch": ep, "train_loss": running / len(dl_train),
                        "val_within_creator_pairwise": round(vs, 4),
                        "seconds": round(time.time() - t0, 1)})
        print(f"  epoch {ep}: loss {running / len(dl_train):.4f}  "
              f"val wc-pair {vs:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        # Select on validation, never on test.
        if vs > best["score"]:
            best = {"score": vs, "epoch": ep,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    P_test, P_val = predict("test"), predict("val")

    res = {"val": {}, "test": {},
           "best_epoch": best["epoch"], "val_selection_score": round(best["score"], 4),
           "history": history}
    for split, P, d in (("val", P_val, va), ("test", P_test, te)):
        for i, m in enumerate(targets):
            res[split][m] = evaluate(d[f"{m}_log_rate"].to_numpy(float), P[:, i],
                                     d["creator"], eng, args.bootstrap)
    return res, model, tok


# ---- 5. main ----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="M2.9 v2: fine-tuned encoder scorer")
    ap.add_argument("--model", default="distilbert-base-uncased",
                    help="HF model id; try answerdotai/ModernBERT-base too")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=384,
                    help="384 covers ~97% of rows; median is 77 words")
    ap.add_argument("--text-variant", default=None,
                    help="default: the deployable one from config")
    ap.add_argument("--target-variants", default="raw,creator_resid",
                    help="eb is omitted by default: it is provably inert here")
    ap.add_argument("--loss", default="mse", choices=["mse", "pairwise", "both"],
                    help="mse = pointwise (the vanilla run); pairwise = RankNet over "
                         "within-creator pairs; both = sum, weighted by --mse-weight")
    ap.add_argument("--mse-weight", type=float, default=0.5,
                    help="weight on the MSE term when --loss both")
    ap.add_argument("--pair-cap", type=int, default=50,
                    help="max within-creator training pairs per creator; the largest "
                         "creator alone would otherwise contribute 41% of them")
    ap.add_argument("--freeze-layers", type=int, default=0,
                    help="freeze embeddings + this many lower transformer layers")
    ap.add_argument("--tag", default=None, help="suffix for the output dir, for sweeps")
    ap.add_argument("--save-model", action="store_true",
                    help="also write the fine-tuned weights (~265MB per run). Off by "
                         "default: a sweep of 7 configurations would otherwise leave 1.8GB "
                         "behind, and only a run that actually wins is worth keeping.")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sample", type=int, default=None, help="debug: keep N rows")
    args = ap.parse_args()

    set_seeds()
    cfg = load_config()
    version = data_version(cfg)
    sc, eng = cfg["scorer"], cfg["engagement"]
    targets = list(eng["targets"])
    text_variant = args.text_variant or sc.get("deploy_text_variant", "no_caption")

    device = pick_device(args.device)
    print(f"[bert] device={device}  model={args.model}")

    # The same rows train_scorer.py reads, loaded the same way: comparability
    # between the two rungs depends on it, and load_modeling_rows refuses the
    # file if modeling_subset has changed since preprocess ran.
    df, subset_info = load_modeling_rows(cfg, version)
    print(f"[bert] read {len(df):,} modeling-subset rows from "
          f"{data_path('processed', version)}/{MODELING_FILE} "
          f"(of {subset_info['rows_in']:,}; transcript >= "
          f"{subset_info['min_transcript_words']} words)")
    n = args.sample or sample_n()
    if n:
        df = take_sample(df, n)

    tr, va, te = (df[df.split == s].reset_index(drop=True)
                  for s in ("train", "val", "test"))
    print(f"[bert] train={len(tr):,} val={len(va):,} test={len(te):,}")

    results, best_key, best_score, best_obj = {}, None, -1.0, None
    for tv in [v.strip() for v in args.target_variants.split(",") if v.strip()]:
        key = f"bert|{text_variant}|{tv}"
        print(f"\n[bert] === {key} ===", flush=True)
        res, model, tok = train_one(cfg, args, device, tr, va, te, targets,
                                    text_variant, tv)
        results[key] = res
        print(f"[bert] {key}: best epoch {res['best_epoch']}, "
              f"val wc-pair {res['val_selection_score']:.4f}")
        if res["val_selection_score"] > best_score:
            best_score, best_key, best_obj = res["val_selection_score"], key, (model, tok)

    out_dir = data_path("scorer_v2", version) + (f"/{args.tag}" if args.tag else "")
    os.makedirs(out_dir, exist_ok=True)
    if best_obj is not None and args.save_model:
        model, tok = best_obj
        model.encoder.save_pretrained(f"{out_dir}/model")
        tok.save_pretrained(f"{out_dir}/model")
        torch.save(model.heads.state_dict(), f"{out_dir}/model/heads.pt")

    write_json({"selected": {"key": best_key,
                             "criterion": "mean within-creator pairwise accuracy on val"},
                "metric_names": targets, "text_variant": text_variant,
                "hyperparameters": {"model": args.model, "epochs": args.epochs,
                                    "batch_size": args.batch_size, "lr": args.lr,
                                    "max_len": args.max_len, "seed": SEED,
                                    "device": str(device), "loss": args.loss,
                                    "mse_weight": args.mse_weight,
                                    "pair_cap": args.pair_cap,
                                    "freeze_layers": args.freeze_layers,
                                    "saved_weights": bool(args.save_model)},
                "subset": subset_info, "results": results},
               f"{out_dir}/metrics.json")
    write_manifest(build_manifest(
        stage="scorer_bert", data_version=version,
        input_version=f"processed/{version}",
        params={"model": args.model, "epochs": args.epochs, "lr": args.lr,
                "loss": args.loss, "freeze_layers": args.freeze_layers,
                "pair_cap": args.pair_cap, "mse_weight": args.mse_weight,
                "max_len": args.max_len, "text_variant": text_variant,
                "target_variants": args.target_variants, "subset": subset_info},
        row_counts={"train": len(tr), "val": len(va), "test": len(te)},
        output_files=["metrics.json"] + (["model/"] if args.save_model else [])), out_dir)

    print_comparison(results, targets, best_key, version)


# ---- 6. the comparison table, which is the actual deliverable ---------------
def print_comparison(results, targets, best_key, version):
    """v2 next to v1 on the same cells. Overlapping intervals mean no win."""
    v1 = {}
    try:
        with open(f"{data_path('scorer', version)}/metrics.json") as f:
            v1 = json.load(f).get("results", {})
    except (OSError, json.JSONDecodeError):
        print("\n[bert] no v1 metrics.json found -- run train_scorer.py for the comparison")

    print("\n" + "=" * 98)
    print("TEST: within-creator pairwise accuracy [95% CI]   (0.500 = chance)")
    print("=" * 98)
    print(f"{'model | text | target':34s}" + "".join(f"{m:>21s}" for m in targets))
    print("-" * 98)
    rows = [(k, v1[k]["test"]) for k in sorted(v1) if "test" in v1[k] and
            (k == "mean" or k.startswith("tfidf|"))]
    rows += [(k, results[k]["test"]) for k in sorted(results)]
    for k, cell in rows:
        line = f"{'*' if k == best_key else ' '}{k:33s}"
        for m in targets:
            e = cell[m]
            ci = e.get("pairwise_within_creator_ci95")
            sig = "" if e.get("pairwise_within_creator_significant") else "~"
            line += (f"{e['pairwise_accuracy_within_creator']:>9.3f}{sig:1s}"
                     f"[{ci[0]:.2f},{ci[1]:.2f}]" if ci else f"{'n/a':>21s}")
        print(line)
    print("-" * 98)
    print("~ = CI includes 0.500. Overlapping intervals between rungs mean v2 did")
    print("NOT beat v1: report that plainly rather than reading a point estimate.")


if __name__ == "__main__":
    main()
