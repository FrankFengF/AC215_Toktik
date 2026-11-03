"""
permutation_test.py - M2.9 leakage check for the DEPLOYED scorer configuration

Purpose: refit the deployed configuration (deploy_text_variant x deploy_target_variant;
         TF-IDF + MiniLM ridge when scorer.deploy_model is tfidf_minilm, else the TF-IDF
         ridge, with the alpha train_scorer.py used) many times on SHUFFLED training
         labels and evaluate each fit on the unshuffled test set.
         If the design matrix, target transform, creator split or evaluation code leak,
         the null distribution is not centred on chance.
Inputs:  processed/<version>/modeling.parquet, scorer/<version>/metrics.json (for the
         chosen alpha), config/pipeline.yaml (`scorer.permutation_n`)
Outputs: scorer/<version>/permutation.json
Run:     uv run --project src/scorer python src/scorer/permutation_test.py
         uv run --project src/scorer python src/scorer/permutation_test.py --n 100
         docker compose run --rm --entrypoint \
             "uv run --frozen --no-dev python scorer/permutation_test.py" scorer

Same training target and evaluation as the deployed model: the shuffled raw log-rates
are turned into the configured target (creator_resid: minus the creator's train mean)
exactly as in train_scorer.py, and every metric is computed against the raw log-rate.
What is shuffled: the label columns of the training rows, jointly across the three
metrics, while text and creator stay in place. The TF-IDF vocabulary does not depend on
the labels, so it is fitted once; nor do the frozen MiniLM vectors, so they are
embedded once.
"""

import argparse
import os
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scorer.embed import DenseBlock, SentenceEmbedder, stack_features
from scorer.train_scorer import (
    METRICS_FILE,
    SEED,
    apply_target,
    build_text,
    fit_target,
    make_vectorizer,
    pairwise_accuracy,
    spearman,
)
from shared.config import data_version, load_config
from shared.io_utils import data_path, read_json, write_json
from shared.manifest import current_git_commit
from shared.subset import load_modeling_rows

PERMUTATION_FILE = "permutation.json"


def shuffle_labels(df, label_cols, rng):
    """Copy of df with the label columns permuted jointly across rows.

    Everything else (text, creator, split) stays where it is, so the creator_resid
    transform is rebuilt from shuffled labels on the real creator groups.
    """
    out = df.copy()
    perm = rng.permutation(len(df))
    out[label_cols] = df[label_cols].to_numpy()[perm]
    return out


def fit_and_score(train, X_train, X_test, y_test, creators_test, target_variant,
                  targets, cfg_eng, alpha):
    """Fit the deployed ridge on `train` labels; overall rho + within-creator pairwise."""
    transforms = {m: fit_target(target_variant, m, train, cfg_eng) for m in targets}
    Y = np.column_stack([apply_target(transforms[m], train) for m in targets])
    ridge = Ridge(alpha=alpha, solver="sparse_cg", random_state=SEED).fit(X_train, Y)
    P = ridge.predict(X_test)
    out = {}
    for i, m in enumerate(targets):
        pa_wc = pairwise_accuracy(y_test[m], P[:, i], 20_000, creator=creators_test)[0]
        out[m] = {"spearman": spearman(y_test[m], P[:, i]), "wc_pairwise": pa_wc}
    return out


def summarise(observed, null, targets):
    """Null mean / sd, z and one-sided permutation p for every metric x statistic."""
    n = len(null)
    res = {}
    for m in targets:
        for stat in ("spearman", "wc_pairwise"):
            v = np.array([run[m][stat] for run in null], dtype=float)
            o = float(observed[m][stat])
            sd = float(v.std(ddof=1)) if n > 1 else float("nan")
            res.setdefault(m, {})[stat] = {
                "observed": round(o, 4),
                "null_mean": round(float(v.mean()), 4),
                "null_sd": round(sd, 4),
                "z": round((o - float(v.mean())) / sd, 2) if n > 1 and sd > 0 else None,
                # (1 + #null >= observed) / (n + 1): never 0, floor is 1 / (n + 1)
                "p_perm": round(float((1 + (v >= o).sum()) / (n + 1)), 4),
            }
    return res


def main():
    ap = argparse.ArgumentParser(description="Permutation test for the deployed scorer")
    ap.add_argument("--n", type=int, default=None,
                    help="number of permutations (default: scorer.permutation_n)")
    args = ap.parse_args()

    cfg = load_config()
    version = data_version(cfg)
    eng, sc = cfg["engagement"], cfg["scorer"]
    targets = list(eng["targets"])
    n_perm = int(args.n if args.n is not None else sc.get("permutation_n", 1000))
    text_variant = sc["deploy_text_variant"]
    target_variant = sc["deploy_target_variant"]
    minilm = sc.get("deploy_model", "tfidf") == "tfidf_minilm"
    key = f"{'tfidf_minilm' if minilm else 'tfidf'}|{text_variant}|{target_variant}"

    # alpha must be the one the saved model uses, so read it from train_scorer's output
    metrics_path = data_path("scorer", version, METRICS_FILE)
    metrics = read_json(metrics_path)
    if key not in metrics["results"]:
        raise ValueError(f"{key} not in {metrics_path}; re-run train_scorer.py first")
    alpha = float(metrics["results"][key]["ridge_alpha"])

    df, subset_info = load_modeling_rows(cfg, version)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    print(f"[permutation] {key} alpha={alpha:g}  train={len(tr):,} test={len(te):,}  "
          f"n={n_perm}")

    vec = make_vectorizer(sc)
    X_tr = vec.fit_transform(build_text(tr, text_variant))
    X_te = vec.transform(build_text(te, text_variant))
    if minilm:
        enc = sc["encoder"]
        embedder = SentenceEmbedder(enc["name"], enc.get("revision"),
                                    enc.get("max_length", 384), enc.get("batch_size", 64))
        Z_tr = embedder.encode(build_text(tr, text_variant).tolist())
        Z_te = embedder.encode(build_text(te, text_variant).tolist())
        block = DenseBlock(enc["dense_scale"]).fit(Z_tr)
        X_tr = stack_features(X_tr, block.transform(Z_tr))
        X_te = stack_features(X_te, block.transform(Z_te))
    y_te = {m: te[f"{m}_log_rate"].to_numpy(dtype=float) for m in targets}
    label_cols = [f"{m}_log_rate" for m in targets]

    def run(train):
        return fit_and_score(train, X_tr, X_te, y_te, te["creator"], target_variant,
                             targets, eng, alpha)

    observed = run(tr)
    rng = np.random.default_rng(SEED)
    null, t0 = [], time.time()
    for k in range(n_perm):
        null.append(run(shuffle_labels(tr, label_cols, rng)))
        if (k + 1) % max(1, n_perm // 10) == 0:
            print(f"  {k + 1}/{n_perm}  {time.time() - t0:.0f}s", flush=True)

    summary = summarise(observed, null, targets)
    out = {"config": key, "ridge_alpha": alpha, "n_permutations": n_perm, "seed": SEED,
           "shuffled": "training label columns, jointly across metrics; text and "
                       "creator fixed",
           "training_target": target_variant, "evaluated_against": "raw *_log_rate",
           "evaluated_on": "test", "row_counts": {"train": len(tr), "test": len(te)},
           "modeling_subset": subset_info, "git_commit": current_git_commit(),
           "results": summary}
    out_path = data_path("scorer", version, PERMUTATION_FILE)
    write_json(out, out_path)

    print(f"\n{'metric':10s} {'statistic':12s} {'observed':>9s} {'null mean':>10s} "
          f"{'null sd':>8s} {'z':>6s} {'p':>7s}")
    for m in targets:
        for stat, r in summary[m].items():
            z = f"{r['z']:.2f}" if r["z"] is not None else "n/a"
            print(f"{m:10s} {stat:12s} {r['observed']:9.4f} {r['null_mean']:10.4f} "
                  f"{r['null_sd']:8.4f} {z:>6s} {r['p_perm']:7.4f}")
    print(f"\n[permutation] saved {out_path}")


if __name__ == "__main__":
    main()
