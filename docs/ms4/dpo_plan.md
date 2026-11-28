# MS4 model track: SFT → DPO plan

Owner: Kaiyuan. Agreed 2026-11-25; every decision below is also a row in
[docs/decisions.md](../decisions.md) (2026-11-25).

This is the generator work carried over from MS3: **M2.8 preference_builder** and **M3.2
trainer** were not done. None of the four MS4 requirements (redeploy with the content filter, CI
on every PR, a Cloud Run rollback drill, everyone able to explain the scorer's selection metrics)
depends on it, so it must not hold any of them up.

## 1. Decisions

| | Decision |
|---|---|
| Base model | **`Qwen/Qwen3.5-2B`**, pinned to one HF revision. The same base as the served `qwen3.5:2b-q4_K_M` |
| Method | **SFT → DPO**, LoRA, on Colab A100. The code lives in the repo (`src/preference_builder/`, `src/trainer/`, `config/train_*.yaml`); the Colab notebooks only check out a commit and call it |
| Labels | Observed engagement only: the composite `0.2·pct(likes) + 0.3·pct(comments) + 0.5·pct(shares)` of the per-split percentiles brief_builder already writes. **The scorer is not used anywhere in training** |
| What is trained | The whole target JSON and `<\|im_end\|>`: structure, times, scene ids, `shot`, the empty `on_screen_text`, the spoken text and the video's one real hashtag. The generation schema allows 1–5 hashtags. (Changed 2026-11-26 after three Step 0 runs: every field left out of the loss drifted. Quality is "good enough": the goal is a working SFT → DPO pipeline, not a measured gain.) |
| Prompt | **Prompt v2** (`shared/prompt_template.py`): one fixed goal line on the composite, and `on_screen_text` left empty. The same prompt is used in training and in serving the fine-tuned model |
| `optimize_for` | Does not change the generator's prompt. It changes only the ranker's weights (`weights_for_metric`) |
| Captions | On screen, the captions are the voiceover. api_service copies it into `on_screen_text` **after** scoring. The model does not write it |

Why 2B and not 0.8B:

| | 0.8B | 2B |
|---|---|---|
| Serving | would replace the served model too (decisions 2026-11-10: train and serve one base) | already served |
| Cloud Run CPU decode (experiments §5) | 7.5 / 4.5 tok/s, **not faster** | 11.8 tok/s |
| IFEval, non-thinking (model card) | 52.1 | 61.2 |
| Architecture | hybrid Gated DeltaNet + gated attention, with a vision encoder (`Qwen3_5ForConditionalGeneration`), non-thinking by default | same |
| A100 memory | small | small: with LoRA the DPO reference model is the same weights with the adapter disabled |

Why SFT first: the training scripts are real ASR transcripts, far from what the zero-shot model
writes. DPO straight from the zero-shot model on such off-policy pairs is unstable. The
evaluation table also needs an SFT row (zero-shot / SFT / SFT + DPO).

## 2. Data

Source: `gs://scriptcue-ac215/briefs/v1/` (= `data/briefs/v1.dvc`), 5,890 rows: 5,665 written by
`Qwen/Qwen3-14B` on Harvard FASRC and 225 by Gemini. Split by creator: train 4,718 / val 580 /
test 592.

> **Trap:** a local `data/briefs/v1/` made before 2026-11-04 may be the 2,600-row **mock** run
> (`manifest.json` → `params.mode: "mock"`). Run `uv run dvc pull data/briefs/v1.dvc` or read the
> bucket. preference_builder refuses a mock manifest.

**Content filter.** `shared/content_filter.py` is applied to brief + script text before
anything is used. On v1 it drops 100 / 13 / 14 rows (train / val / test).

**Splits.** SFT trains on `train`. DPO trains on pairs from `train`. DPO validation and test pairs
come only from `val` / `test` creators, whom SFT never saw (decisions 2026-10-23,
`extra.sft_scope` in the briefs manifest).

## 3. Preference pairs

A DPO pair needs one prompt, but every row is a different video with its own brief. Two arms
deal with this differently.

### Arm A (main): real vs real

- The prompt is the **chosen** row's brief, rendered with prompt v2.
- Both rows have the same `length_s` **and** the same number of scenes (5% of v1 rows have fewer
  scenes than their length's usual 2 / 3 / 4).
- Within-creator pairs: composite gap ≥ 0.2.
- Cross-creator pairs: TF-IDF cosine ≥ 0.3 on product + details + audience, and composite
  gap ≥ 0.4. Labels are already creator-residualised (shrunk creator mean), and the larger margin
  covers the rest.
- A video is used in at most 3 pairs.
- **Transcript-only comparison.** The rejected script takes the chosen script's `hashtags` and
  each scene's `shot`, so the two responses differ only in spoken text. `on_screen_text` is empty
  in both.

Built by `src/preference_builder/` on v1 (2026-11-25). Rows are dropped first if the content
filter blocks them (100 / 13 / 14) or if they have a scene count the generation schema cannot
produce (fewer than 2 scenes: 69 / 12 / 8). Two videos with the same spoken text (one
trending sound) are never paired.

| | train | val | test |
|---|---|---|---|
| rows kept | 4,549 | 555 | 570 |
| within-creator, gap ≥ 0.2 | 325 | 47 | 43 |
| cross-creator, cos ≥ 0.3, gap ≥ 0.4, ≤ 3 uses | 676 | 32 | 16 |
| **arm A total** | **1,001** | **79** | **59** |

The greedy order is within-creator first, then larger margin first. The 3-uses cap is what binds
cross-creator pairs: a few extreme videos have up to 33 candidates each. An earlier rough count
(≈ 1,400 / 130 / 85) used an order that maximised the count at the cost of margin. The chosen
script has more spoken text in 46% of train pairs, so there is no bias towards the longer one.
Cross-creator similarity is lexical (TF-IDF), so a few pairs share only a word. If arm A is too thin, the lever is `briefs/v2`: content-filtered, with the 3-per-creator cap
lifted for creators with ≥ 2 videos (train has 26,968 same-creator pairs before that cap).

### Arm B (second config): real top vs SFT sample

- **Chosen:** a real script whose composite is in the top 40% of its split (1,820 train rows).
- **Rejected:** one sample from the SFT model for the **same brief**, with the chosen script's
  hashtags and shots copied in, as in arm A.
- No scorer is used. The label rests on one stated assumption: a top-engagement real script beats
  our model's average output. Using the SFT sample (same transcript style), not the zero-shot
  sample, keeps "human vs model style" out of the contrast as much as possible.

**Selection.** Both arms are scored on the same held-out arm-A **val** pairs. Arm-A **test**
pairs are reported once, at the end.

## 4. Training

| | SFT | DPO |
|---|---|---|
| Init | `Qwen/Qwen3.5-2B` | SFT adapter merged into the base; new LoRA; reference = the merged SFT model |
| LoRA | r 16, α 32, dropout 0.05, language-model linear layers only (no vision tower) | same |
| LR | **1e-4**, cosine, 3% warmup | ≈ 2e-5 |
| Epochs | 2 (1 if val loss rises in epoch 2) | 1–2 |
| Other | loss only on the spoken-text tokens; max length 1024 (prompt ≈ 330 tokens, script p90 ≈ 460) | β ∈ {0.05, 0.1, 0.3} × arm {A, B}; pick on val |
| Data | train rows after the filters (4,549) | `prefs/v1/` |

Tracking: W&B (team project). Artefacts: `gs://scriptcue-ac215/prefs/v1/` and
`gs://scriptcue-ac215/models/{sft,dpo}/<run_id>/`. Every run records its git commit, config and
data versions.

## 5. Steps

0. **Smoke test + export gate (first).** On Colab A100:
   - load the model and train 50 LoRA steps on 200 rows;
   - merge, convert to GGUF q4_K_M (llama.cpp), and run it in Ollama with prompt v2 and the
     `Script` schema;
   - **pass:** valid JSON, and decode speed about the same as the official tag.

   Also check:
   - the training chat template (non-thinking) matches Ollama's `think: false`;
   - LoRA touches no vision module;
   - transformers does not fall back to a slow linear-attention path.

   If this gate fails, a fine-tuned model cannot be served on the current stack.
1. **preference_builder:** `prefs/v1/` with a manifest, stats and unit tests that run in CI.
2. **SFT.**
3. **SFT sampling for arm B, then DPO** (both arms, β sweep).
4. **Evaluation** (section 6).
5. **Export GGUF** and write up in `docs/experiments.md`. Optional: deploy as a no-traffic
   revision of `scriptcue-model`, which can double as the MS4 rollback drill. Serving the
   fine-tuned model also needs prompt v2 and the caption fill in api_service.

## 6. Evaluation and success criteria

**A. Must (the deliverable):**
- `prefs/v1` is reproducible; train has ≥ 1,000 pairs; 10 pairs spot-checked.
- SFT and DPO run end to end from repo code on Colab, with W&B runs.
- The exported model, through the Ollama + schema path, gives a valid `Script` in ≥ 95% of cases.
- Duration error and scene count are no worse than zero-shot.
- A zero-shot / SFT / SFT + DPO table on test.

**B. Should (DPO learned something):**
- On held-out arm-A val pairs, DPO reward accuracy is above 0.5, with a creator-bootstrap 95% CI
  that excludes 0.5. Test is reported once.
- **Swapped-prompt control:** the same pairs, with the *rejected* row's brief as the prompt, stay
  above 0.5. If they fall below, the model learned "matches its own brief", not engagement.
- No collapse: distinct-2 within 10% of SFT, and no growth in output length.

**C. Stretch:**
- On 80 test briefs, the scorer composite of DPO ≥ SFT, **and the CTA-excluded score rises
  too**. Otherwise the gain is CTA wording.
- A pairwise judge (model to be chosen; Gemini is restricted) gives DPO a > 50% win rate over SFT.

**Expectations.**
- A is near certain.
- B is uncertain. The scorer, a model trained for exactly this, is near chance within a creator,
  and 59 test pairs give a 95% CI of about ±0.13.
- If B fails, it is written up as a negative result, as the v2 encoder was. The next lever is more
  pairs (`briefs/v2`).

## 7. Rejected: pairs filtered by the scorer

Proposal: generate one zero-shot script per brief, score it and the real script with the scorer,
and keep the pair (real = chosen) only if the real script wins by a threshold. Measured with the
deployed scorer (`scorer/v1-vertex`) on briefs v1, 2026-11-25:

| Measurement | Result |
|---|---|
| Spearman (scorer score, observed composite), train / val / test | **0.79** / 0.24 / 0.27. On train, the scorer reproduces the labels of the videos it was trained on |
| Scores of the 5 MS2 zero-shot scripts | 0.66–0.89, mean ≈ 0.81; without the CTA, 0.68–0.89. Real scripts: median 0.57 |
| Pairs kept at threshold 0 / 0.1 / 0.2 | ≈ 14% / 5% / 1.4% of briefs (≈ 220 train pairs at 0.1) |

The zero-shot sample is only 5 scripts with the MS2 prompt, so these are orders of magnitude.

Reasons for rejecting it:
- On train, the filter adds nothing beyond the observed label.
- On generated text, it measures style, not engagement.
- The chosen script is always human and the rejected always model-written, so DPO would mostly
  learn style, which SFT already does.
- It contradicts decisions 2026-10-23: the scorer is not an optimisation target.
- Evaluating with the same scorer would be circular.

Arm B keeps the good part of the idea (one brief, two answers) without the scorer.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Qwen3.5 export to GGUF / Ollama fails for a fine-tuned checkpoint | Step 0 gate, before any real training |
| Slow linear-attention path in transformers on Colab | Check the warning in Step 0; install the fast kernels if needed |
| Chat template differs between training and Ollama | Compare the rendered prompts token by token in Step 0 |
| Too few pairs for a conclusive B | Report the CIs; `briefs/v2` is the lever |
| Colab disconnects | Checkpoints to GCS every N steps; scripts can resume |
| Fine-tuned model writes poor hashtags (they carry no loss) | Check 2–5 tags and relevance in the evaluation |
