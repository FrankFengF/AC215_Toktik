# ScriptCue

**Engagement-guided short-form video script generation** — AC215 Fall 2026 team project
(Frank Feng, Kaiyuan Huang, Nate Hu, Krystal Qiu).

A user enters a campaign brief (product, audience, tone, length, metric to optimize). ScriptCue
returns a structured short-video script: hook, storyboard scenes, voiceover, on-screen text, CTA and
estimated duration. We build preference pairs from historical TikTok engagement
([Shofo/shofo-tiktok-general-small](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small))
and fine-tune an open-source LLM (Qwen2.5-1.5B-Instruct) with SFT → DPO.

> Status: **Milestone 2 in progress** — see [docs/status.md](docs/status.md).

## Repository layout

```
config/pipeline.yaml   thresholds, model names, hyperparameters
src/shared/            schemas (Brief/Script/PreferencePair/Manifest), io_utils, manifest
src/<component>/       one container per pipeline stage / service (Dockerfile + pyproject.toml + uv.lock)
tests/                 unit / integration / system
docs/                  setup, status, decisions, experiments, per-milestone evidence; plan PDFs in docs/plan/
```

## Getting started

- Cloud + VM setup and new-member onboarding: [docs/setup.md](docs/setup.md)
- Local dev environment:

```bash
cp .env.example .env
uv sync
uv run pytest -q
```

## Data versioning

Every stage writes its output to a versioned directory (`gs://scriptcue-ac215/<stage>/<version>/`)
together with a `manifest.json` recording the input version, parameters, git commit and row counts.

| Container | Reads | Writes |
|---|---|---|
| data_ingestion | HF dataset (pinned revision) | `raw/v1/` |
| preprocess | `raw/v1/` | `processed/v1/` |
| brief_builder | `processed/v1/` | `briefs/v1/` |
| preference_builder | `briefs/v1/` | `prefs/v1/{shares,comments,saves}/` |
| scorer | `briefs/v1/` | `scorer/v1/` |

_(Pipeline commands are added in M2.11.)_
