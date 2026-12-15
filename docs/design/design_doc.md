# ScriptCue application design (M4.1)

Owner: Nate. Status: draft for team review (2026-11-27). Describes the app **as built** on
`main`, including the M4.2 frontend redesign (PR #41, merged and deployed to Cloud Run
`scriptcue-web`); parts that are planned but not built are marked *planned*.

This document is the Milestone 4 "Application Design Document". It pulls together the design
notes written along the way. Those notes stay the detailed references:
[docs/ms2/app_design.md](../ms2/app_design.md) (UI and generators, MS2),
[docs/ms3/serving_design.md](../ms3/serving_design.md) (Cloud Run serving, MS3),
[docs/ms4/frontend_redesign.md](../ms4/frontend_redesign.md) (the M4.2 redesign and every choice behind it),
[docs/ms4/dpo_plan.md](../ms4/dpo_plan.md) (the SFT → DPO model track) and
[docs/decisions.md](../decisions.md) (why each choice was made).

**Contents:** [1. User interface](#1-user-interface) ·
[2. Solution architecture](#2-solution-architecture) ·
[3. Technical architecture](#3-technical-architecture) ·
[4. Data flow](#4-data-flow) · [5. Sequence diagram](#5-sequence-diagram-generate-a-script) ·
[6. API contract](#6-api-contract) · [7. Code organization](#7-code-organization) ·
[8. Run it locally](#8-run-it-locally) · [9. Known gaps](#9-known-gaps-and-next-steps)

## At a glance

| | |
|---|---|
| **User** | A marketer or creator planning a short video for a product |
| **Input** | A campaign brief, written as one sentence: length (15 / 30 / 60 s), tone, product, audience, and the metric the versions are ranked by (shares / comments / likes), plus anything the script must say |
| **Output** | Three ranked script versions. Each has a hook, 2–5 timed scenes (shot, voiceover, on-screen text), a CTA, hashtags and an engagement score |
| **How** | An LLM writes several candidate scripts. A reward model trained on real TikTok engagement scores them, and the best three are returned, best first |
| **Where** | Locally with one command (`make app`), or on Google Cloud Run (three services) |

---

## 1. User interface

### 1.1 From the MS1 wireframe to the M4.2 redesign

The app has three screens: **Brief**, **Script** and **History**. Through MS3 it kept the MS1
wireframe's dark look and changed only what had no backend. In M4.2 it was redesigned: the dark
theme with one neon accent, all-caps labels and monospace data read as generated. The new look was
chosen on clickable prototypes; the design and every choice behind it are in
[docs/ms4/frontend_redesign.md](../ms4/frontend_redesign.md).

| | Brief | Script |
|---|---|---|
| **MS1 wireframe** (static HTML, [docs/design/wireframe/](wireframe/)) | ![MS1 brief wireframe](img/wireframe_ms1_brief.png) | ![MS1 script wireframe](img/wireframe_ms1_script.png) |
| **MS2 skeleton** (template generator, M2.9 scorer) | ![MS2 brief](../ms2/screenshots/app_brief.png) | ![MS2 script](../ms2/screenshots/app_script.png) |
| **MS3 app** (deployed on Cloud Run; [live capture](../ms3/screenshots/web_generated_script.jpg)) | ![MS3 brief](img/ms3_brief.png) | ![MS3 script](img/ms3_script.png) |
| **M4.2 redesign** (this document) | ![Brief](../ms4/screenshots/brief.jpg) | ![Script](../ms4/screenshots/script.png) |

What changed from the wireframe up to MS3, and why:

| Change | Why |
|---|---|
| "Optimize for: Saves" became **Likes** | The scorer predicts likes, comments and shares. A Saves option could never be scored |
| Shorten / Stronger hook / Change tone / Export removed; **Regenerate** and **Copy script** kept | They had no backend. Copy gives plain text, which is what a creator pastes into notes or a teleprompter |
| Templates and account menu removed; **History** kept, stored in the browser only | Accounts need auth and a database, which nothing else in the project needs |
| Text input added for a custom tone | The `Brief` schema requires `tone_custom` when the tone is custom |
| Generator and scorer named on every result; "Sample output" notice in mock mode | A result can always be traced, and template output never passes for model output |

What the M4.2 redesign changed, and why:

| Change | Why |
|---|---|
| Light page, one accent (the logo's raspberry), one typeface (Schibsted Grotesk), the real logo | The dark look read as generated; hierarchy now comes from type and spacing instead of boxes and labels |
| The brief became **one sentence** with pink editable parts and our own menus (each option has a one-line hint) | Faster to fill in, and every editable part is obviously clickable; the native `<select>` menu looked out of place |
| Product and audience are editable text that **wraps with the sentence**, up to 200 characters | Long descriptions read as part of the sentence instead of overflowing a box |
| A **grain gradient** (Paper Shaders) behind the brief | One distinctive moment, instead of decoration everywhere |
| Loading is a **grain card** with a timer, the only motion on the page, for at least 1.5 s | The 60–100 s wait on Cloud Run CPU feels intentional; mock mode no longer flashes |
| When the script arrives, the card **freezes into the hook's cover** with the score | Loading and result are one card, so nothing jumps, and nothing moves while you read |
| Versions in a **sidebar**; timeline bar and score card replaced by a timecode gutter and one score line with the weights | One reading column; the weights stay visible (decisions 2026-10-23) |
| "Optimizing for shares" became **"ranked by shares"** | `optimize_for` only re-ranks the versions; it must not be presented as "optimised for your goal" (decisions 2026-10-23, 2026-11-26) |

### 1.2 Primary user flow

Fill in the brief → generate → compare versions → copy. Every result is saved to History
automatically.

```mermaid
flowchart LR
    A([Open the app]) --> B["Brief: one sentence<br/>length, tone, product,<br/>audience, ranked by"]
    B -->|"Generate script<br/>(needs a product)"| D["Generating<br/>POST /v1/generate<br/>grain card + timer<br/>60–100 s on Cloud Run CPU"]
    D -->|"200"| E["Script: Version A (best)<br/>grain freezes into the hook's cover"]
    D -->|"422 / 429 / 5xx /<br/>no response"| F["Error message<br/>+ Try again"]
    F -->|Try again| D
    F -->|Edit brief| B
    E -->|"pick Version B / C<br/>in the sidebar"| E
    E -->|Copy script| G([Plain-text script<br/>in the clipboard])
    E -->|Regenerate| D
    E -->|Edit brief| B
    E -.->|saved automatically| H["History<br/>this browser, last 20"]
    H -->|"open an entry<br/>(shown still)"| E
```

**Generating** is the only step that calls the API. Generate script, Regenerate and Try again all
lead into it, so the same responses apply to all three:

| Response | When | Next |
|---|---|---|
| 200 | Scripts written (unscored if the scorer is missing or fails) | The script page |
| 422 | The brief is invalid, the content filter refuses it, or every script the model wrote hit the filter | The error message |
| 429 | More than 10 requests in a minute from one address | The error message, with the wait in seconds |
| 500 / 501 / 502 | A bug in the API / `MODEL_MODE` misconfigured / the model is unreachable or wrote no valid script | The error message |
| No response | The API cannot be reached | "Can't reach the API at …" |

Picking a version, Copy, Edit brief and History make no API call.

Walk-through, captured from the production image (`src/frontend/Dockerfile`) with the API in mock
mode and the v1 scorer:

| Step | Screen | |
|---|---|---|
| 1 | **Fill in the brief.** Pink parts are editable; length, tone and "ranked by" have defaults (30-second, playful, shares), so a brief can be just a product. Generate stays disabled until there is one. | ![Brief](../ms4/screenshots/brief.jpg) |
| 2 | **Pick from a menu.** Each pill opens a menu with a one-line hint per option; the tone menu ends with "Describe your own…", which turns the pill into a text field. Keyboard: arrows, Enter, Esc. | ![Menu](../ms4/screenshots/brief-menu.jpg) |
| 3 | **Write as much as you need.** Long text wraps with the sentence, each line keeping its pink background; a counter appears 20 characters before the 200 limit. | ![Long brief](../ms4/screenshots/brief-long.jpg) |
| 4 | **Wait.** The page goes white; only the grain card moves, with "Writing three versions and keeping the best…" and a timer. | ![Generating](../ms4/screenshots/generating.jpg) |
| 5 | **Read the best version.** The card freezes and shrinks into the hook's cover with the engagement score; the scenes and CTA follow with their timecodes; the footer gives the three percentiles and the weights. Versions B and C are one click away in the sidebar; **Copy script** copies the selected one. | ![Script](../ms4/screenshots/script.png) |
| 6 | **Come back later.** History lists the last 20 results (5 seeded samples on the first visit) and reopens any of them, already still, without a new API call. | ![History](../ms4/screenshots/history.png) |

### 1.3 Loading, error and empty states

| State | When | What the user sees | Code |
|---|---|---|---|
| Loading | A `/v1/generate` request is in flight | The grain card moving, "Writing three versions…" and a timer; at least 1.5 s. Screen readers hear the status once, not the timer | `GrainCard.tsx`, `App.tsx` |
| Error | The API is unreachable, or answers 422 / 429 / 500 / 501 / 502 | The API's own sentence in place of the card (e.g. which field is invalid, how long to wait), with **Try again** and **Edit brief** | `api.ts` (`errorMessage`), `ErrorState.tsx` |
| Empty history | No results yet, or history cleared | "No scripts yet." and a **New script** button | `HistoryView.tsx`, `EmptyState.tsx` |
| Invalid input | No product, or a custom tone left empty | Generate is disabled and the empty product shows as a dashed pink outline; an empty custom tone goes back to the previous tone. The API checks the same rules again (422) | `BriefForm.tsx`, `lib/brief.ts` |
| Text limit | Product or audience near 200 characters | A quiet "183 / 200" next to the hint; text past the limit is cut, also when pasted | `InlineField.tsx` |
| Unscored | No scorer model loaded, or scoring failed | Versions still appear, marked "unscored" in the sidebar and on the cover; the footer says why | `VersionList.tsx`, `GrainCard.tsx`, `ScoreFooter.tsx` |
| Sample output | `MODEL_MODE=mock` | A dashed notice: the scripts are templates, only the scores are real | `ScriptView.tsx` |
| Superseded request | The user generates again while an older request is still running | The late answer of the older request is ignored | `App.tsx` (`latestRun`) |
| Clipboard blocked | The browser denies clipboard access | "Couldn't copy: the browser blocked the clipboard…" instead of a silent failure | `ScriptView.tsx` |
| No WebGL2, or "reduce motion" on | The browser cannot draw the shader, or the user asked for less motion | A still pink gradient instead of the grain; with reduce motion, the grain and every fade stand still | `GrainBackground.tsx`, `GrainCard.tsx`, `ShaderBoundary.tsx` |

| Error | Unscored | Empty history |
|---|---|---|
| ![Error state](../ms4/screenshots/error.png) | ![Unscored](../ms4/screenshots/script-unscored.png) | ![Empty history](../ms4/screenshots/history-empty.png) |

The error screenshot is the 502 the API sends when the model server cannot be reached.

**Layout.** Desktop first: the brief is a centred column (max 780 px); the script page is a 270 px
sidebar next to the script (max 780 px, centred in the width the sidebar leaves, so a wide
window keeps the spare space on both sides). Below 900 px the sidebar moves above the script, and
below 640 px the brief sentence gets smaller. Nothing scrolls sideways at 375 px (checked with a
200-character product). Every control is reachable with the keyboard, focus is always visible,
and text contrast meets WCAG AA.

---

## 2. Solution architecture

ScriptCue has an **offline** side, which builds the data and models, and an **online** side,
which is the app. They share one storage layer (a GCS bucket, mirrored in local `./data` and
versioned with DVC) and one set of data contracts (`src/shared/schemas.py`).

```mermaid
flowchart TB
    user(["Marketer<br/>desktop browser"])

    subgraph online["Online: the app"]
        web["frontend<br/>React SPA, served by nginx :3000"]
        api["api_service<br/>FastAPI :9000<br/>validate · content filter · rate limit · rank"]
        scorer["engagement scorer<br/>in the API process"]
        gen{{"generator backend<br/>MODEL_MODE"}}
        mock["mock<br/>templates, no model"]
        local["local<br/>Ollama on the host"]
        ms["model_server<br/>Ollama + qwen3.5:2b-q4_K_M<br/>private Cloud Run"]
    end

    subgraph offline["Offline: data and models"]
        hf[("Hugging Face<br/>Shofo TikTok metadata")]
        ing["data_ingestion"]
        pre["preprocess"]
        train["scorer training<br/>Docker, Vertex AI job or pipeline"]
        bb["brief_builder<br/>real video → (Brief, Script)"]
        pb["preference_builder + trainer<br/>SFT with LoRA (ships)<br/>DPO tried, not shipped"]
    end

    store[("GCS gs://scriptcue-ac215<br/>DVC remote · local ./data<br/>every output + manifest.json")]
    obs["Cloud Logging + Monitoring<br/>W&B for training runs"]

    user -->|"HTTPS: page + bundle"| web
    user -->|"POST /v1/generate, JSON"| api
    api --> gen
    gen --> mock
    gen --> local
    gen -->|"HTTPS + Google ID token"| ms
    api --> scorer
    api -->|"one JSON log line per request"| obs

    hf --> ing --> pre --> train
    pre --> bb --> pb
    train -->|"model.joblib"| store
    bb -->|"briefs.jsonl"| store
    store -.->|"scorer model,<br/>loaded at startup"| scorer
    train -->|"metrics, config"| obs
    pb -.->|"SFT model as a GGUF → new model tag<br/>(not served yet)"| ms
```

Note that **the browser calls the API directly**. nginx only serves the static bundle, and the
API's URL is baked in at build time (`VITE_API_URL`). That is why the API sets CORS for the
frontend's origins.

### Components

| Component | Role | Runs as | Talks to |
|---|---|---|---|
| `frontend` | Brief form, script view, history | nginx container, `:3000` locally; Cloud Run `scriptcue-web` (public) | `api_service` over HTTP(S) |
| `api_service` | Validates the brief, applies the content filter and rate limit, asks the generator for N candidates, scores and ranks them, logs each request | uvicorn container, `:9000`; Cloud Run `scriptcue-api` (public) | generator backend, scorer model in storage |
| `model_server` | Serves the LLM. Decoding is constrained to the `Script` JSON schema | Ollama container with the weights inside; Cloud Run `scriptcue-model` (private) | — |
| Engagement scorer | Predicts likes / comments / shares percentiles for a script. Used as the ranker | Python library loaded inside `api_service` (`scorer/score.py`) | — |
| `data_ingestion`, `preprocess` | Download and clean the dataset, build the modeling subset | One-shot containers (`make pipeline`) or Vertex AI | storage |
| `scorer` (training) | Trains the reward model, logs to W&B | Container; Vertex AI custom job; step of the Vertex AI pipeline | storage, W&B |
| `brief_builder` | Turns real videos into `(Brief, Script)` training pairs | Container (mock / Gemini) or a Slurm job on Harvard FASRC (Qwen3-14B on vLLM) | storage, an LLM |
| `preference_builder`, `trainer` | SFT rows and DPO pairs from `briefs/v1` (`prefs/v1`); SFT → DPO fine-tuning with LoRA. SFT is trained and exported (`sft-20261128-0334-87dfca7`, merged into a Q4_K_M GGUF for Ollama), but the zero-shot model is served (decisions.md 2026-12-06); DPO is a negative result (experiments.md §12) | One-shot container (`make prefs`); the trainer on a Colab A100 from repo code (notebook 07) | storage, W&B |

### Two runtime configurations

```mermaid
flowchart LR
    subgraph localrun["Local: make app"]
        b1(["browser"]) -->|"localhost:3000"| f1["frontend container"]
        b1 -->|"localhost:9000"| a1["api_service container<br/>MODEL_MODE=mock by default"]
        a1 -->|"./data, read-only mount"| d1[("data/scorer/v1/model.joblib")]
        a1 -.->|"only with MODEL_MODE=local"| o1["Ollama on the host :11434"]
    end
    subgraph cloudrun["Cloud Run: make deploy"]
        b2(["browser"]) -->|HTTPS| f2["scriptcue-web<br/>public · 1 vCPU"]
        b2 -->|"HTTPS + CORS"| a2["scriptcue-api<br/>public · 2 vCPU / 4 GiB<br/>runs as SA scriptcue-api"]
        a2 -->|"ID token"| m2["scriptcue-model<br/>private · 8 vCPU / 8 GiB<br/>SA with no roles"]
        a2 -->|"scorer/v1-vertex"| g2[("gs://scriptcue-ac215")]
    end
```

| | Local (`make app`) | Cloud Run (`make deploy`) |
|---|---|---|
| Generator | `mock` by default; `local` (Ollama on the host) by setting `MODEL_MODE` | `remote`: zero-shot Qwen3.5-2B, 4-bit, on CPU. The SFT model is trained and exported but not served yet |
| Scorer | `data/scorer/<SCORER_VERSION>/` (DVC pull or `make pipeline`); unscored if missing | `gs://scriptcue-ac215/scorer/v1-vertex/` (trained on Vertex AI) |
| Candidates per brief | 3 (`serving.n_candidates`) | 3 on CPU, 5 once a GPU is available |
| Needs credentials | No | Service accounts only. No key files anywhere |
| URLs | http://localhost:3000, http://localhost:9000/docs | https://scriptcue-web-389187412016.us-central1.run.app, https://scriptcue-api-389187412016.us-central1.run.app/docs |

---

## 3. Technical architecture

### Technologies

| Layer | Technology | Why this one |
|---|---|---|
| Frontend | React 19 + TypeScript + Vite 8; Tailwind CSS v4 + shadcn/ui (Radix) for styling and accessible menus; Paper Shaders (`@paper-design/shaders-react`, WebGL) for the grain effects; Vitest + Testing Library, ESLint, Prettier; nginx (alpine) serves the build | Typed mirror of the API schemas (`types.ts`); shadcn's component source sits in the repo, so every line can be read; a static bundle needs no Node server in production (decisions 2026-11-26) |
| API | Python 3.11, FastAPI, uvicorn, pydantic v2 | Request validation and OpenAPI docs come straight from the shared pydantic models |
| LLM serving | Ollama 0.40.15 with `qwen3.5:2b-q4_K_M` baked into the image | Constrained JSON decoding, the fastest option on CPU, no download on cold start (decisions 2026-11-10) |
| Reward model | scikit-learn ridge on TF-IDF + frozen `all-MiniLM-L6-v2` embeddings (torch / transformers) | Best random-pair accuracy that was still above chance within creator; cheap enough to score inside the API (docs/ms3/scorer_selection.md) |
| Data stages | pandas, pyarrow, `huggingface_hub` | Metadata-only parquet; no video download |
| Synthetic briefs | Qwen3-14B on vLLM (Harvard FASRC A100); Gemini on Vertex AI for the first 225 | Gemini access was restricted twice. The local path has the same prompt and schema |
| Fine-tuning | SFT with LoRA on Qwen3.5-2B (transformers + PEFT), Colab A100; LoRA merged into the base, then exported as a Q4_K_M GGUF (`src/trainer/export_gguf.py`). DPO was tried and not shipped | Same base as the served model, so the fine-tuned model runs in the same Ollama server under a new tag (dpo_plan.md, experiments.md §12) |
| Orchestration | Docker Compose + Makefile locally; Vertex AI custom job and Vertex AI Pipelines (KFP v2) in the cloud | One command per task, and the same images everywhere |
| Data and experiments | GCS, DVC (GCS remote), `manifest.json` per stage, W&B | Every output can be traced to its input version, code commit and parameters |
| Cloud | Cloud Run, Artifact Registry, IAM service accounts, Cloud Logging / Monitoring | Scales to zero, so an idle demo costs nothing; GPU quota for Cloud Run was denied, so CPU |
| Packaging and quality | uv (`pyproject.toml` + `uv.lock` per container), `python:3.11-slim`; pytest, pytest-cov, ruff | Reproducible environments per container; one dev environment at the root for tests and lint |

### Design patterns

| Pattern | Where | What it buys |
|---|---|---|
| **Shared data contracts** | `src/shared/schemas.py` (Brief, Script, GenerateResponse, ...), mirrored by `src/frontend/src/types.ts` | Every stage, the API and the UI agree on one format. A format change is made in one file |
| **Strategy (pluggable backend)** | `api_service/model_client.py`: `MODEL_MODE` = `mock` / `local` / `remote` behind one `generate(brief, n)` | The same API runs on a laptop with no model, with a local model, or against Cloud Run. Swapping in the fine-tuned model is a config change |
| **Generate, then rank (best-of-N)** | `main.generate` → `scoring.build_variants` | The LLM proposes, the reward model chooses. The UI shows the ranking and the per-metric percentiles behind it |
| **Constrained decoding + validate + retry** | Ollama `format` = `script_generation_schema()`; pydantic validation; one retry with a new seed | The grammar keeps a 2B model's output inside the schema. If no candidate validates, the API answers 502 with a reason instead of crashing |
| **Graceful degradation** | No scorer → unscored variants; model not ready → API still starts, `/health` says why; model server woken in the background | The app always comes up, and partial failures are visible rather than fatal |
| **Guards before expensive work** | pydantic validation → content filter → per-IP rate limit → model | Bad or abusive requests are refused before they cost model time |
| **Middleware for cross-cutting concerns** | `log_request` middleware in `main.py`, `request_log.py` | One structured log line per request, including 4xx and 5xx, without touching each endpoint |
| **Configuration as data** | `config/pipeline.yaml` (thresholds, model tags, sizes), env vars (`MODEL_MODE`, `STORAGE_MODE`, ...) | No hard-coded paths, models or limits. Deploy sizes are read from the same file |
| **Storage abstraction** | `shared/io_utils.py`: `data_path()`, `read_parquet()`, ... with `STORAGE_MODE=local|gcs` | The same code reads `./data` on a laptop and `gs://scriptcue-ac215` in the cloud |
| **One container per component** | `src/<component>/Dockerfile` + `pyproject.toml` + `uv.lock`; build context `src/` with `shared/` copied in | Each stage and service is built, versioned and deployed on its own |
| **Lineage manifests** | `shared/manifest.py`: every stage writes `manifest.json` (input version, git commit, params, row counts) | Any model or dataset can be traced back to the code and data that produced it |
| **Uncontrolled editable text** | `InlineField.tsx`: a `contenteditable` span whose text React never re-renders while typing; limits enforced on the DOM `beforeinput` / `paste` events | The brief's text wraps with the sentence, the caret never jumps, and the 200-character limit holds for typing, paste and input methods |
| **Minimum loading time + newest request wins** | `lib/async.ts` (`atLeast`), `App.tsx` (`latestRun`) | The loading card never flashes (mock mode answers in milliseconds), and a late answer to an old brief never replaces a newer one |
| **Visual graceful degradation** | `ShaderBoundary.tsx`, `lib/env.ts` (`hasWebGL2`), `useReducedMotion` | Without WebGL2 or with a failing shader the page shows a still gradient; with "reduce motion" nothing animates |
| **Least-privilege identity** | Each Cloud Run service has its own service account; the model server has no roles and accepts only the API's ID token | No key files in git or images; the model server cannot be called from the internet |

---

## 4. Data flow

From the public dataset to a script on screen. Solid lines carry data; dotted lines are DVC
versioning (each dataset and model directory is pushed to the DVC remote, and git keeps its
pointer file); the dashed line, the fine-tuned model into serving, is not live.

```mermaid
flowchart TB
    subgraph s1["1 · Ingestion"]
        hf[("HF dataset Shofo/shofo-tiktok-general-small<br/>pinned revision")] --> di["data_ingestion<br/>metadata parquet only"]
        di --> raw[("raw/v1/metadata.parquet<br/>57,960 videos")]
    end
    subgraph s2["2 · Preprocessing"]
        pp["preprocess<br/>filters · rates per view · log10 · creator-grouped split"]
        pp --> vids[("processed/v1/videos.parquet<br/>34,525")]
        pp --> mod[("processed/v1/modeling.parquet<br/>8,919 with transcript ≥ 15 words")]
    end
    subgraph s3["3 · Models (offline)"]
        ts["train_scorer on Vertex AI<br/>TF-IDF + MiniLM → ridge · quality gate<br/>retrains on new data or code (M5.5)"] --> sc[("scorer/production/model.joblib<br/>promoted run; first v1-vertex")]
        bb["brief_builder<br/>content filter, then an LLM restructures each video"] --> br[("briefs/v1/briefs.jsonl<br/>5,890 (Brief, Script) pairs")]
        br --> pb["preference_builder → trainer<br/>SFT with LoRA · DPO tried, not shipped"]
        pb --> ad[("models/export/…<br/>SFT model, Q4_K_M GGUF")]
    end
    subgraph s4["4 · Inference (online)"]
        brief["Brief from the user"] --> api["api_service"]
        api -->|"prompt + JSON schema"| llm["model_server<br/>qwen3.5:2b-q4_K_M"]
        llm -->|"N candidate Scripts"| api
        api -->|"GenerateResponse: best 3, scored"| fe["frontend<br/>renders, saves to localStorage"]
    end
    raw --> pp
    mod --> ts
    mod --> bb
    sc -->|"loaded at startup"| api
    ad -.->|"not served"| llm
    subgraph s5["Versioning · DVC"]
        dvc[("DVC remote gs://scriptcue-ac215/dvc<br/>content by md5")]
        ptr["git: data/stage/version.dvc<br/>pointer files (md5, size)"]
        ptr ---|"dvc pull restores<br/>the exact bytes"| dvc
    end
    raw -. "dvc add + push" .-> dvc
    mod -. "dvc add + push" .-> dvc
    sc -. "v1, v1-vertex" .-> dvc
    br -. "dvc add + push" .-> dvc
```

| Stage | Reads | Writes (local `data/…` = `gs://scriptcue-ac215/…`) | Versioned by |
|---|---|---|---|
| data_ingestion | HF dataset at a pinned revision | `raw/v1/metadata.parquet` (57,960 rows) | DVC `data/raw/v1.dvc`, manifest |
| preprocess | `raw/v1/` | `processed/v1/videos.parquet` (34,525), `modeling.parquet` (8,919) | DVC `data/processed/v1.dvc`, manifest |
| scorer training | `processed/v1/modeling.parquet` | `scorer/v1/` locally; `scorer/v1-vertex/` from Vertex AI; `scorer/<run_tag>/` from each retrain, the passing one copied to `scorer/production/` (served) | DVC `data/scorer/v1.dvc`, `data/scorer/v1-vertex.dvc`, manifest, W&B; `production/PROMOTED_FROM` names the run |
| brief_builder | `processed/v1/modeling.parquet` | `briefs/v1/briefs.jsonl` (5,890), `filtered.jsonl` | DVC `data/briefs/v1.dvc`, manifest |
| preference_builder, trainer | `briefs/v1/` | `prefs/v1/` (SFT 4,549 / 555 rows; arm A 1,001 / 79 / 59 pairs; arm B 1,820 chosen rows), `models/sft/<run>/`, `models/export/<run>/` (GGUF + Modelfile) | manifest, W&B project `scriptcue-generator` |
| api_service (online) | user Brief; scorer model | nothing stored server-side; one log line per request (options only, never the brief's free text) | `GIT_COMMIT` and scorer version in `/v1/models` |
| frontend (online) | `GenerateResponse` | browser `localStorage`: last 20 `{brief, response}` | — |

**How DVC fits in.** A stage writes a versioned directory (`data/raw/v1/`, `data/processed/v1/`,
...). `dvc add` hashes it into a small pointer file (`data/raw/v1.dvc`: md5, size, file count)
that is committed to git, and `dvc push` uploads the content to the DVC remote
`gs://scriptcue-ac215/dvc`. Checking out a commit and running `dvc pull` brings back exactly the
data that commit used. Tracked today: `raw/{v1,sample}`, `processed/{v1,sample}`,
`scorer/{v1,v1-vertex}`, `briefs/v1`. A new raw data version means a changed `data/raw/*.dvc`
on `main`, which also starts the automatic retrain (docs/retrain.md). The fine-tuned models
are not in DVC; they are kept by run id under `models/` with a W&B run.

Engagement labels come only from **observed** engagement. The scorer's predictions rank
candidates at serving time but are never used as training labels (decisions 2026-10-23,
2026-11-25), because the scorer can be gamed by CTA wording (experiments.md §4).

---

## 5. Sequence diagram: generate a script

The main runtime flow, with `MODEL_MODE=remote` as deployed. In `mock` mode the model server
calls are replaced by templates; everything else is the same.

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as frontend (browser)
    participant API as api_service
    participant MS as model_server (Ollama)
    participant SC as scorer (in the API process)

    U->>FE: fill the brief, click "Generate script"
    FE->>FE: show the grain card and timer (at least 1.5 s)
    FE->>API: POST /v1/generate {Brief}
    API->>API: validate against Brief (else 422)
    API->>API: content filter on the free text (else 422)
    API->>API: per-IP rate limit (else 429 + Retry-After)
    loop n_candidates = 3, sent in parallel
        API->>MS: POST /api/chat, ID token, format = Script JSON schema
        MS-->>API: one-line JSON script
        Note over API: validate as Script, retry once with a new seed if invalid
    end
    alt no valid script, or the model server is unreachable
        API-->>FE: 502 {detail}
        FE-->>U: error message with "Try again"
    else at least one valid script
        API->>API: content filter on every script: drop those that hit (422 if none is left)
        API->>SC: score each script, weights from optimize_for (0.8 / 0.1 / 0.1)
        SC-->>API: percentile per metric + weighted score
        Note over API,SC: if scoring fails, variants go out unscored
        API->>API: sort by score, keep the best 3, label A / B / C, write the log line
        API-->>FE: 200 GenerateResponse + X-Request-ID
        FE->>FE: save {brief, response} to localStorage
        FE-->>U: card freezes into the cover of Version A, scenes and scores follow
    end
```

Timing on Cloud Run CPU (experiments.md §5): 60–100 s per brief end to end, almost all of it
decoding in the model server; scoring takes about a second (`score_ms` in
[docs/monitoring.md](../monitoring.md)). A model server scaled to zero adds a
cold start, which is why the API checks it in the background at startup and the UI shows a
running timer during the wait.

---

## 6. API contract

Full, always-current reference: the OpenAPI page at `/docs` (locally
http://localhost:9000/docs; live https://scriptcue-api-389187412016.us-central1.run.app/docs)
and [src/api_service/README.md](../../src/api_service/README.md). Request and response types
are the pydantic models in [src/shared/schemas.py](../../src/shared/schemas.py).

| Method | Path | Request body | Response (200) | Errors |
|---|---|---|---|---|
| GET | `/health` | — | `{status, model, model_ready, model_detail, scorer}` | — |
| GET | `/v1/models` | — | `ModelsResponse` | — |
| POST | `/v1/generate` | `Brief` | `GenerateResponse` | 422 invalid brief, brief blocked by the content filter, or every generated script blocked · 429 over 10 calls / IP / min (`Retry-After`) · 501 unknown `MODEL_MODE` · 502 model unreachable or no valid script |
| POST | `/v1/score` | `ScoreRequest` | `ScoreResponse` | 422 invalid script · 503 no scorer loaded, or it failed |

**Shapes** (`?` = optional, `|` = one of):

```text
Brief            { product: str (required), product_details?: str, target_audience?: str,
                   tone: "playful"|"informative"|"emotional"|"bold"|"custom",
                   tone_custom?: str (required if tone = "custom"),
                   length_s: 15|30|60, optimize_for: "likes"|"comments"|"shares" }

Script           { hook: TimedText, scenes: [Scene] (1+; 2–5 when generated), cta: TimedText,
                   estimated_duration_s: float > 0, hashtags: [str] }
TimedText        { text: str, start_s: float, end_s: float }
Scene            { id: int (unique), start_s, end_s, shot: str, voiceover: str, on_screen_text: str }

GenerateResponse { variants: [Variant] (best first), model: str, scorer: str | null,
                   candidates: int, latency_ms: int }
Variant          { id: "A"|"B"|"C", script: Script, score: VariantScore | null }
VariantScore     { score: 0..1, percentiles: {likes, comments, shares}, weights: {likes, comments, shares} }

ScoreRequest     { script: Script, optimize_for: Metric }
ScoreResponse    { score: VariantScore, scorer: str, latency_ms: int }
ModelsResponse   { model_mode, model, model_ready, n_candidates, n_variants, scorer,
                   scorer_metrics, git_commit }
```

Conventions:

- **Errors** use FastAPI's body: `{"detail": "<message>"}`, or for 422 validation errors
  `{"detail": [{"loc": [...], "msg": "..."}]}`. The frontend turns both into one readable line
  (`api.ts`). It also reads an `{"error": {"code", "message"}}` body, a format the plan proposed
  (M4.3) that the API does not use (decisions.md 2026-12-02).
- **Unknown fields are rejected** (`extra="forbid"` on `Brief`, `Script` and `ScoreRequest`), so a
  typo in a client fails loudly with 422.
- **Headers:** every `/v1/*` response carries `X-Request-ID` (it matches the log line); 429 carries
  `Retry-After`. Both are exposed to the browser through CORS.
- **CORS:** allowed origins come from `CORS_ORIGINS` (locally `http://localhost:3000` and `:5173`;
  on Cloud Run both frontend URLs). Methods `GET` and `POST` only.
- **Scores** are percentiles against the scorer's training videos, not predicted engagement
  rates. Small gaps between versions are noise (docs/ms2/app_design.md, "Reading the score"). The UI
  shows them as whole numbers (0.71 → 71) together with the weights, and calls `optimize_for`
  "ranked by" (decisions 2026-10-23, 2026-11-26).

---

## 7. Code organization

Frontend, backend and data science code live in separate directories and depend on each other
only through HTTP, the shared schemas or files in storage.

```text
src/
├── frontend/            FRONTEND — React + Vite + TypeScript + Tailwind, served by nginx
│   ├── src/
│   │   ├── App.tsx          current screen, request lifecycle (atLeast, latestRun), history
│   │   ├── api.ts           the only place that calls the API (fetch, error messages)
│   │   ├── types.ts         TypeScript mirror of shared/schemas.py
│   │   ├── history.ts       localStorage history (+ sampleHistory.ts seed)
│   │   ├── format.ts        time / latency / plain-text formatting
│   │   ├── index.css        Tailwind import + design tokens (colors, font)
│   │   ├── lib/             pure helpers: menu options + limits, brief cleanup, scores, text, WebGL check
│   │   ├── hooks/           useReducedMotion, useElapsed
│   │   └── components/      BriefForm (ChoicePill, ToneField, InlineField), GrainBackground,
│   │                        ScriptView (BriefSummary, VersionList, GrainCard, ScriptRows,
│   │                        ScoreFooter, ErrorState), HistoryView, EmptyState; ui/ = shadcn
│   ├── tests/               Vitest + Testing Library (70 tests; the shader is mocked)
│   └── public/              logo and favicon
│
├── api_service/         BACKEND — FastAPI app (public)
│   ├── main.py              app, CORS, logging middleware, the 4 endpoints
│   ├── model_client.py      generator backends: mock / local / remote (Ollama API)
│   ├── prompt.py            Brief → chat messages
│   ├── scoring.py           loads the scorer, scores and ranks variants
│   ├── rate_limit.py        per-IP sliding window for /v1/generate
│   └── request_log.py       one structured JSON log line per request
├── model_server/        BACKEND — Ollama image with the model weights baked in (private)
│
├── data_ingestion/      DATA SCIENCE — HF dataset → raw/
├── preprocess/          DATA SCIENCE — raw/ → processed/ (+ modeling subset)
├── scorer/              DATA SCIENCE — reward model: train_scorer.py (training),
│                        score.py (inference, also used by api_service), research scripts
├── brief_builder/       DATA SCIENCE — synthetic (Brief, Script) pairs; cluster/ = FASRC Slurm job
├── preference_builder/  DATA SCIENCE — briefs/ → prefs/: SFT rows, DPO pairs, eval briefs
├── trainer/             DATA SCIENCE — SFT → DPO with LoRA, merge, GGUF export, evaluation (Colab)
├── workflow/            DATA SCIENCE — Vertex AI pipeline (preprocess → train → gate)
│
└── shared/              SHARED — schemas.py (data contracts), io_utils.py (local/GCS),
                         manifest.py, config.py, content_filter.py, observed_score.py, subset.py

config/       pipeline.yaml (every threshold, model tag and Cloud Run size), vertex_scorer.yaml,
              monitoring/ (log-based metrics + dashboard)
notebooks/    EDA and research notebooks (not imported by any service)
tests/        unit/ · integration/ (API with the mock generator; preprocess → train → score) ·
              system/ (the running app over HTTP and in Chromium) ·
              deployed/ (smoke tests against the live Cloud Run URLs); docs/testing.md
.github/workflows/  CI: one workflow per component (api, pipeline, model_server, frontend)
              with path filters, plus system.yml (docs/testing.md §5)
docs/         design/ (this file, wireframes, brand), decisions, experiments, deploy, monitoring,
              per-milestone evidence (ms2/, ms3/, ms4/: redesign spec, plan, prototype, screenshots)
docker-compose.yml, Makefile   one-command pipeline (make pipeline) and app (make app)
```

Rules that keep the separation:

1. **Frontend ↔ backend only over HTTP.** The frontend imports nothing from Python; `types.ts`
   mirrors `shared/schemas.py` by hand, and the API's OpenAPI page is the contract between them.
   Inside the frontend, `api.ts` is the only file that calls the API, pure logic lives in `lib/`
   (unit-tested on its own), and components only render and handle events.
2. **The backend uses inference code only, never training code.** The API image copies four
   files of `scorer/` (`score.py`, `embed.py`, `normalize.py`, `__init__.py`) and nothing from the
   data stages (`src/api_service/Dockerfile`).
3. **Data science stages talk only through storage.** Each stage reads the previous stage's
   versioned output via `shared/io_utils.py` and writes its own with a `manifest.json`. No stage
   imports another stage's code.
4. **`shared/` is the only code every component imports.** It holds contracts and plumbing, not
   business logic of any one stage.
5. **One container per component.** Every directory under `src/` that runs has its own
   `Dockerfile` and lockfile. The build context is `src/`, so `from shared.schemas import ...`
   works the same in containers, tests and locally.

---

## 8. Run it locally

All services start with one command and no manual configuration (`.env` is created from
`.env.example` if missing; the default generator needs no model or credentials):

```bash
make app        # frontend http://localhost:3000 · API http://localhost:9000 (docs at /docs)
make down
```

To get scored variants on a fresh clone, first build the scorer (`make pipeline`, or `make run`
for a 500-row sample). To generate with a real model on the laptop, run `make local-model` and set
`MODEL_MODE=local` in `.env`. Frontend alone, with hot reload and its checks: `cd src/frontend &&
npm install && npm run dev` (http://localhost:5173), `npm test`, `npm run lint`. Details:
[README.md](../../README.md#app-m213), [src/frontend/README.md](../../src/frontend/README.md).

## 9. Known gaps and next steps

| Gap | Plan |
|---|---|
| The zero-shot Qwen3.5-2B is served, by decision (decisions.md 2026-12-06); the SFT model (98.75 % valid through Ollama) is trained and exported but not served | To serve it: the three SFT values listed in `config/pipeline.yaml` (model tag, `model_gguf`, prompt v2), then `make push-model deploy-model push-api deploy-api` |
| CPU serving: 60–100 s per brief | GPU (Cloud Run L4 denied 2026-11-10; Compute Engine L4 quota available), then 5 candidates instead of 3 |
| Errors use FastAPI's `{"detail"}` body; `api_service` is flat files, not routers / services / clients | Kept: the plan's M4.3 refactor was dropped, as it is not an MS4 requirement and the API is small and 99 % covered (decisions.md 2026-12-02) |
| No streaming: the user waits for all candidates | Optional `/v1/generate/stream` (SSE); out of MS4 scope with M4.3 (decisions.md 2026-12-02) |
| History lives in one browser only | Accounts and a database are out of scope by design |
| The content filter (live on briefs and every generated script since API `4f7dade`) is a word list: English only, and it misses paraphrase | A moderation model, if word lists prove too coarse |
| CI checks but does not deploy: images are built in CI, pushed and deployed by hand (`make deploy`) | Milestone 5: deploy on merge to `main` (CD). CI and the system tests are in `.github/workflows/` and `docs/testing.md` |
| Frontend polish left from the M4.2 review: no fade from the brief to the script page, custom tone has no counter, undo after paste is unreliable, Safari / Firefox not checked by hand | Listed in PR #41; small follow-ups |

---

### Regenerating the figures

- **Diagrams** are the Mermaid blocks in this file; GitHub renders them. PNG copies for slides
  are in [img/diagrams/](img/diagrams/). To redraw one, paste its block into
  https://mermaid.live and export PNG.
- **Screenshots** of the current app are in [docs/ms4/screenshots/](../ms4/screenshots/), taken at
  1440 × 900 from the production image with the API in mock mode and the v1 scorer. The error and
  unscored states are responses shaped like the API's (the real 502 message; scores removed).
  [img/](img/) keeps the MS1 wireframes and two captures of the MS3 app.
