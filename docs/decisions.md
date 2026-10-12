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
