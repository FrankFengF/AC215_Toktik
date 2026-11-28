# preference_builder (M2.8)

Turns brief_builder's real `(Brief, Script)` rows into the generator's training data: SFT rows,
real-vs-real DPO pairs (arm A), the chosen half of arm B, and the briefs the generation eval
runs on. The trainer (`src/trainer/`) reads only this stage's output. Recipe and every threshold:
[docs/ms4/dpo_plan.md](../../docs/ms4/dpo_plan.md) sections 2–3, decisions.md 2026-11-25.

```
briefs/v1/briefs.jsonl  ->  prefs/v1/{sft, armA, armB_chosen, eval_briefs}/
```

## Run

```bash
make prefs            # Docker; reads and writes where .env says (STORAGE_MODE)
```

Without Docker, from the repo root:

```bash
STORAGE_MODE=local DATA_ROOT=data uv run --project src/preference_builder \
    python src/preference_builder/build_pairs.py
```

No API, no cost, about 10 s on a laptop. The input must be the real `briefs/v1`
(`uv run dvc pull data/briefs/v1.dvc`, or `STORAGE_MODE=gcs`). A local `data/briefs/v1/` made
before 2026-11-04 may be the 2,600-row **mock** run: the stage **refuses** a briefs manifest
with `params.mode == "mock"` (or any row written by the mock generator) and exits with code 2.

| env / config | effect |
|---|---|
| `PREFS_VERSION` | writes `prefs/<PREFS_VERSION>/` (default `v1`) |
| `STORAGE_MODE`, `DATA_ROOT`, `GCS_BUCKET` | where both directories live (`shared/io_utils.py`) |
| `preference_builder.briefs_version` | reads `briefs/<version>/` |
| `preference_builder.*` | every threshold below; `scorer.default_weights` is the label |

## Recipe

1. **Content filter.** Every row goes through `shared/content_filter.py` (policy
   `content_filter:`). A row is dropped if the brief (`product`, `product_details`,
   `target_audience`, `tone_custom`), any spoken text (`hook.text`, `scenes[].voiceover`,
   `cta.text`) or the hashtags hit a blocking category. Drops are counted per split and by
   category, never with the matched words. Profanity is counted only, as in brief_builder.
2. **Label.** `shared.train_format.composite_pct(row["metrics"], scorer.default_weights)`:
   `0.2·pct(likes) + 0.3·pct(comments) + 0.5·pct(shares)` of the per-split observed
   percentiles brief_builder wrote. **The scorer is not used.**
3. **Arm A, per split** (train, val and test are built independently, never across splits):
   - both rows have the same `length_s` **and the same scene count** (see below), and their
     spoken text differs;
   - **within-creator** candidates: composite gap ≥ 0.2;
   - **cross-creator** candidates: TF-IDF cosine ≥ 0.3 on `product + product_details +
     target_audience` and a gap ≥ 0.4. TF-IDF (English stop words, unigrams) is fitted per
     split on that split's briefs;
   - **cap**: a video is in at most 3 pairs. Greedy, deterministic with `seed` 42:
     within-creator candidates before cross-creator, then larger margin first, then a seeded
     random tiebreak; a candidate is kept while both of its videos are in fewer than 3 pairs;
   - the higher composite is **chosen**. `prompt` = the chosen row's brief,
     `prompt_swapped` = the rejected row's brief, both through
     `shared.prompt_template.render_messages` (prompt v2);
   - `chosen` = `render_target(chosen script)`, `rejected` =
     `render_target(share_non_spoken(chosen script, rejected script))`: the rejected script
     takes the chosen one's hashtags and shots, so the two answers differ only in spoken text
     (and the times, which follow the words). `on_screen_text` is empty in both;
   - every row is validated as `shared.schemas.PreferencePair` before it is written.
4. **Arm B, chosen half.** Train rows in the top 40% of the train composite (exactly
   `round(0.4·n)` rows, ties broken by `video_id`). `trainer.sample` writes the rejected half
   from the SFT model.
5. **SFT rows.** Every kept train and val row: prompt v2 → `render_target(script)`.
6. **Eval briefs.** 80 test briefs, one per creator: 80 test creators drawn with `seed` 42,
   then one of each creator's rows.

**Why the scene count too.** The plan assumes one `length_s` gives one scene count (2 / 3 / 4).
In briefs/v1, 297 of the 5,763 kept rows (5.2%) have fewer scenes than their length's count
(e.g. 46 train rows are 60 s with 3 scenes). `share_non_spoken` needs equal scene counts, so
pairs are formed inside `(length_s, scene count)` groups. On v1 this costs 18 / 2 / 3
within-creator candidates (345 / 51 / 46 with `length_s` alone, the plan's count).

## Output

| file | contents |
|---|---|
| `sft/train.jsonl`, `sft/val.jsonl` | `{video_id, creator, split, length_s, prompt, completion, composite}`, one row per kept brief, by `video_id` |
| `armA/{train,val,test}.jsonl` | `shared.schemas.PreferencePair`, arm `"A"`, with `prompt_swapped`; `meta.brief_sim` is filled for both tiers. Rows are in a seeded shuffled order, so a `--limit N` head is not all within-creator, high-margin pairs |
| `armB_chosen/train.jsonl` | `{video_id, creator, split, length_s, brief, prompt, chosen_script, chosen, composite}`; `chosen_script` is the canonical dict `trainer.sample` copies hashtags and shots from |
| `eval_briefs/test.jsonl` | `{video_id, creator, length_s, brief, prompt, reference, composite}`, 80 rows |
| `stats.json` | rows kept, content-filter drops, composite and margin distributions, brief similarity, candidates before the cap, videos by number of uses, the length-bias check, 10 sample pairs |
| `manifest.json` | lineage (`briefs/v1` → `prefs/v1`), every parameter, row counts, content-filter drops, pairs by split × tier |

## prefs/v1 (2026-11-25)

From `gs://scriptcue-ac215/briefs/v1` (5,890 rows, `mode: local`, Qwen3-14B + 225 Gemini).

| | train | val | test |
|---|---|---|---|
| briefs in | 4,718 | 580 | 592 |
| content filter dropped | 100 (hate 87, self_harm 7, sexual 3, hard_drugs 3) | 13 (hate 10, sexual 2, hard_drugs 1) | 14 (hate 12, sexual 1, hard_drugs 1) |
| dropped: fewer than 2 scenes (the generation schema allows 2-5) | 69 | 12 | 8 |
| rows kept | **4,549** | **555** | **570** |
| arm A within-creator: candidates → kept | 326 → **325** | 47 → **47** | 43 → **43** |
| arm A cross-creator: candidates → kept | 1,391 → **676** | 50 → **32** | 16 → **16** |
| **arm A pairs** | **1,001** | **79** | **59** |
| arm A margin median, within / cross | 0.48 / 0.53 | 0.48 / 0.59 | 0.42 / 0.57 |
| chosen has more spoken characters | **46.2%** (within 51.1%, cross 43.8%) | 48.1% | 47.5% |
| arm B chosen rows | **1,820** (composite ≥ 0.575) | | |
| SFT rows | **4,549** | **555** | |
| eval briefs | | | **80** (of 476 test creators) |

Profanity (count-only) is in 899 / 135 / 139 kept rows.

**Fewer cross-creator pairs than the plan's rough count** (≈ 1,080 / 82 / 39). The thresholds
allow 1,391 / 50 / 16 cross-creator candidates in total, and the cap is what binds in train: a
few videos at the extremes of the composite have up to 33 candidates each. A greedy that
prefers low-degree videos instead of large margins keeps at most ~742 in train, at a lower
mean margin (0.52 vs 0.55), so the margin-first order stays. Stop words, fitting TF-IDF on all
splits, or sublinear tf change the candidate count by less than 3%. Train still clears the
plan's "≥ 1,000 pairs" bar; the lever for more is `briefs/v2` (plan §3).

**No length bias.** The chosen script is the longer one (in spoken characters) in 46% of train
pairs, and in 51% of within-creator pairs, as the plan measured. Cross-creator chosen scripts
are, if anything, slightly shorter (median −32 characters).

**What the spot check shows** (`stats.json` → `armA_sample_pairs`):
- Cross-creator similarity is lexical. "Personal reflection and emotional healing" pairs with
  "Acne healing journey" at cosine 0.43 on the word *healing*. Most pairs share a real topic
  (Squid Game, ASMR, hair styling, relationship humour).
- Within-creator pairs often have unrelated briefs: median `brief_sim` 0.09 in train. The
  rejected script then answers a different brief from the prompt's, which is exactly what the
  swapped-prompt control in the evaluation (`prompt_swapped`) is there to catch.
- Rows with a 1-scene script (69 / 12 / 8) are dropped after the content filter: the
  generation schema (`GEN_MIN_SCENES` 2) would never let the served model write one, so they
  would teach a shape the decoding grammar forbids.
- Two videos with the same spoken text (e.g. one trending sound) are never paired: after
  `share_non_spoken` the two answers would be identical (1 train and 1 val candidate on v1).

## Reproducibility

Deterministic: rows are sorted by `video_id` before anything else, every random draw comes from
`seed`, and each split has its own generator, so a change to one split never moves another's
pairs. Two runs give byte-identical files apart from `manifest.json`'s `created_at`.

## Files

| file | role |
|---|---|
| `build_pairs.py` | the stage: filter, label, pair, write; `build()` is the whole stage without I/O |

Shared code it relies on: `shared/train_format.py` (target string, `share_non_spoken`,
`composite_pct`), `shared/prompt_template.py` (prompt v2), `shared/content_filter.py`,
`shared/schemas.py` (`BriefRecord`, `PreferencePair`).
