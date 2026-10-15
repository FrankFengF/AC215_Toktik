# Decisions log

Format: date — decision — reason. Newest at the bottom. Decisions fixed in the plan (chapter 1.3)
are not repeated here; only changes and new decisions.

| Date | Decision | Reason |
|---|---|---|
| 2026-10-08 | No RAG; MS2 follows the "other team" route (data pipeline + preference pairs + baseline). | Agreed with TF. |
| 2026-10-12 | GCP project `scriptcue-ac215`, bucket `gs://scriptcue-ac215`, region `us-central1`. | Plan defaults; bucket suffix = project id. |
| 2026-10-12 | **Keyless auth** instead of downloading `scriptcue-pipeline` JSON keys (deviates from plan M2.1.4). VM uses its attached service account; laptops use `gcloud auth application-default login`. | No long-lived keys to leak into git; new orgs often block key creation anyway. |
| 2026-10-12 | Dev VM is **e2-standard-4** instead of e2-standard-8. | Free trial caps concurrent vCPUs at 8; leaves room for a second VM. Resize later if needed. |
| 2026-10-12 | Stay on the free trial for now; upgrade billing (and request L4 quota) around 10/20, before MS3. Must upgrade before trial expiry ~2026-12-09. | Free trial cannot use GPUs; trial expiry falls before Showcase (12/10). |
| 2026-10-12 | Containers share code via build context `src/` + `COPY shared/ ./shared/`. Root `pyproject.toml` is dev-only (tests, lint). | Same import path (`from shared...`) in containers, tests and notebooks. |
| 2026-10-12 | **MS2 scope (TF Javier, after asking Pavlos):** follow the "train or adapt a baseline model" track. The core trained component is a **reward model** predicting likes / comments / shares per view (mean predictor → TF-IDF + linear → fine-tuned DistilBERT/ModernBERT), evaluated with Spearman per rate and pairwise accuracy on held-out pairs. SFT/DPO of the LLM moves to MS3; brief_builder (M2.7) and the Qwen zero-shot baseline (M2.10) are no longer MS2 requirements. | TF guidance by email; supersedes the 2026-10-08 row for MS2 deliverables. |
| 2026-10-13 | Reward-model targets are **likes, comments, shares** per view (`engagement.targets`). Saves (`collect_count`) is still computed but is not a target. `schemas.Metric` (Brief.optimize_for) is unchanged for now. | Matches the TF's list; the dataset has both like_count and collect_count. |
| 2026-10-13 | HF dataset pinned to revision `93625fe8…` (`dataset.revision`); raw/ keeps all 17 metadata columns unchanged. | Reproducible downloads; preprocess can be re-run with new rules without re-downloading. |
| 2026-10-13 | **Missing transcripts are kept, not dropped.** 76% of videos have no transcript; dropping them would leave ~7.8K English videos. Preprocess builds `text` = caption + hashtags + on-screen text + transcript and flags `has_transcript` (any non-empty transcript; short transcripts are kept as-is, since "short = noise" was not verified). Rows need `min_text_words: 5` in total. | Keeps 34K videos instead of 7.8K; the model input is still meaningful without speech. |
| 2026-10-13 | English = caption language **or** audio language is `en`. Drop rows where any count exceeds views (7 rows). | 12K videos have an undetermined caption language; counts > views are data errors. |
| 2026-10-13 | Rates are `count / views`; regression targets are `log10((count + 1) / views)`. Smoothing, view×duration buckets, creator residuals and high/low labels from plan 3.4 are deferred to preference_builder (MS3). | Views are huge (median ~19M), so smoothing changes almost nothing; comments/shares rates are strongly skewed. |
| 2026-10-13 | EDA: the creator alone explains 46–57% of the variance of each log rate (leave-one-out, creators with ≥ 3 videos). Train/val/test are split by creator. | Prevents the reward model from scoring well by memorising accounts. Next iteration: creator-adjusted targets. |
| 2026-10-14 | One-command pipeline = plain `Makefile` running the compose stages in order (no compose `depends_on` chain, no mise). `make pipeline-sample` uses `DATA_VERSION=sample`, `STORAGE_MODE=local`. | Make is preinstalled on laptops, the VM and CI. A separate `sample` version keeps 500-row runs from overwriting `v1`. |
