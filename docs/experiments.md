# Experiments log

One entry per run: date, owner, step id, data version (manifest), code commit, parameters, results, notes.
From MS3 on, the W&B run link replaces most of the detail here.

| Date | Owner | Step | Data version | Commit | Params | Result | Notes |
|---|---|---|---|---|---|---|---|
| 2026-10-18 | Kaiyuan | M2.10 | processed/v1 + scorer/v1 (train, top-5 by scorer, 1 per creator) | 32dae4c (pre-rebase; = 5f6b1a8) | Qwen/Qwen3.5-2B @15852e8c, zero-shot, CPU fp32, T=0.7 top_p=0.8 top_k=20, seed 42 | JSON valid 5/5, schema pass 4/5, duration error 0 s, latency 184 s/script; scorer real 0.991 vs zero-shot 0.807 (0/5 zero-shot > real) | Real side is in-sample and selected on score, so the gap is expected. Zero-shot scripts still rank at the 78–98th pct of real test videos: scorer rewards share/tag CTAs. Details docs/ms2/baseline/README.md |
