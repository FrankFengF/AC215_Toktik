"""
tracking.py - optional Weights & Biases tracking for scorer training

Purpose: one W&B run per train_scorer.py run: config, the comparison table, the
         deployed model's metrics, and metrics.json + model.joblib as artifacts.
Inputs:  config `scorer.wandb` (project, entity); env WANDB_API_KEY / WANDB_MODE,
         or WANDB_API_KEY_SECRET + GCP_PROJECT to read the key from Secret Manager
Outputs: a W&B run, or nothing
Run:     not a script, use `from scorer.tracking import start_run`

When does it log
    WANDB_MODE set (online / offline / disabled) -> that mode.
    Otherwise online when WANDB_API_KEY is set, else disabled.
    Training never fails because of tracking: a missing package, no network or a
    bad key prints one line and the run continues untracked. The model and
    metrics.json on disk are the record; W&B is the browsable copy.
"""

import base64
import os


class _NoRun:
    """Stands in for a run when tracking is off, so callers need no branches."""

    url = None

    def log(self, *a, **k):
        pass

    def log_table(self, *a, **k):
        pass

    def log_files(self, *a, **k):
        pass

    def summary_update(self, *a, **k):
        pass

    def finish(self):
        pass


class _Run:
    def __init__(self, run, wandb):
        self._run, self._wandb = run, wandb
        self.url = getattr(run, "url", None)

    def log(self, data):
        self._run.log(data)

    def log_table(self, key, df):
        self._run.log({key: self._wandb.Table(dataframe=df)})

    def log_files(self, name, kind, paths, metadata=None):
        """Upload local files as one artifact; gs:// paths are skipped (stored in GCS)."""
        local = [p for p in paths if not str(p).startswith("gs://") and os.path.exists(p)]
        if not local:
            return
        art = self._wandb.Artifact(name, type=kind, metadata=metadata or {})
        for p in local:
            art.add_file(str(p))
        self._run.log_artifact(art)

    def summary_update(self, data):
        self._run.summary.update(data)

    def finish(self):
        self._run.finish()


def tracking_mode():
    mode = os.getenv("WANDB_MODE", "").strip().lower()
    if mode:
        return mode
    return "online" if os.getenv("WANDB_API_KEY", "").strip() else "disabled"


def load_key_from_secret():
    # Vertex custom jobs only take plain env vars, which stay readable in the job's
    # config. So a cloud run names the secret and reads the key at startup.
    secret = os.getenv("WANDB_API_KEY_SECRET", "").strip()
    if not secret or os.getenv("WANDB_API_KEY", "").strip():
        return
    try:
        from google.auth import default
        from google.auth.transport.requests import AuthorizedSession

        scopes = ["https://www.googleapis.com/auth/cloud-platform"]
        creds, default_project = default(scopes=scopes)
        # On Vertex the default project can be Google's tenant project, not ours
        project = os.getenv("GCP_PROJECT", "").strip() or default_project
        url = (f"https://secretmanager.googleapis.com/v1/projects/{project}"
               f"/secrets/{secret}/versions/latest:access")
        response = AuthorizedSession(creds).get(url, timeout=30)
        response.raise_for_status()
        key = base64.b64decode(response.json()["payload"]["data"]).decode().strip()
        os.environ["WANDB_API_KEY"] = key
        print(f"[wandb] read the API key from secret {secret}")
    # same rule as start_run: tracking must never stop training
    except Exception as e:  # noqa: BLE001
        print(f"[wandb] could not read secret {secret} ({type(e).__name__}); continuing untracked")


def start_run(sc_cfg, name, job_type, config, tags=()):
    """A W&B run (or a no-op stand-in) for one training run."""
    load_key_from_secret()
    mode = tracking_mode()
    if mode == "disabled":
        print("[wandb] tracking off (set WANDB_API_KEY or WANDB_MODE to enable)")
        return _NoRun()
    wb_cfg = sc_cfg.get("wandb") or {}
    try:
        import wandb

        run = wandb.init(project=wb_cfg.get("project", "scriptcue-scorer"),
                         entity=wb_cfg.get("entity") or None, name=name,
                         job_type=job_type, tags=list(tags), config=config, mode=mode)
    # missing package, no network, bad key: tracking must never stop training
    except Exception as e:  # noqa: BLE001
        print(f"[wandb] could not start a run ({type(e).__name__}: {e}); continuing untracked")
        return _NoRun()
    out = _Run(run, wandb)
    print(f"[wandb] {mode} run: {out.url or name}")
    return out
