"""
build_briefs.py - M2.7 brief_builder

Purpose: turn real videos into the (Brief, Script) pairs they could have come
         from, so preference_builder (M2.8) can pair them and the trainer (M3.2)
         can learn from them. One LLM call per video returns both halves; every
         number in the Script is computed here, not written by the model.
Inputs:  processed/<version>/modeling.parquet (via shared/subset.py),
         config/pipeline.yaml `brief_builder` / `observed_score` / `engagement`,
         env BRIEF_BUILDER_MODE (mock | gemini), GEMINI_MODEL, SAMPLE_N
Outputs: briefs/<version>/briefs.jsonl        one BriefRecord per line
         briefs/<version>/failed.jsonl        one row per video that never passed
         briefs/<version>/stats.json          validity, fidelity, tokens, cost
         briefs/<version>/review_sample.jsonl 30 rows for the manual check
         briefs/<version>/filtered.jsonl      videos the content filter kept from the LLM
         briefs/<version>/manifest.json
Content filter: before sampling, every video's caption, hashtags and transcript go
         through shared/content_filter.py (config `content_filter`). A blocking hit
         skips the video, so its text is never sent to a cloud LLM; emails, phone
         numbers, URLs and @handles are masked in what is sent.
Run:     BRIEF_BUILDER_MODE=mock uv run --project src/brief_builder \
             python src/brief_builder/build_briefs.py
         make briefs                      (Gemini; costs money, not in `make pipeline`)

Resumable: a run reads the rows it already wrote and skips those video_ids, so an
interrupted 2,600-call run continues instead of starting over.

What this stage must not do
    Rewrite. The voiceovers are the video's own transcript, cut up; the fidelity
    numbers in stats.json are what makes that checkable rather than claimed. If
    the wording is polished, the difference between a high- and a low-engagement
    video is polished away with it and the DPO pairs carry nothing.
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pydantic import ValidationError

# so `shared` and `brief_builder` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from brief_builder.generators import (
    GeneratorError,
    StopRun,
    TransientAPIError,
    builder_mode,
    make_generator,
)
from brief_builder.prompts import parse_payload
from brief_builder.sampling import (
    apply_duration_band,
    filter_latin_script,
    screen_content,
    select_videos,
)
from brief_builder.scripts import build_script, fidelity
from shared.config import data_version, load_config, sample_n
from shared.content_filter import ContentFilter
from shared.io_utils import data_path, exists, read_jsonl, write_json, write_jsonl
from shared.manifest import build_manifest, write_manifest
from shared.observed_score import add_observed_scores
from shared.schemas import Brief, BriefRecord
from shared.subset import load_modeling_rows

BRIEFS_FILE = "briefs.jsonl"
FAILED_FILE = "failed.jsonl"
STATS_FILE = "stats.json"
REVIEW_FILE = "review_sample.jsonl"
FILTERED_FILE = "filtered.jsonl"
SPLITS = ("train", "val", "test")


# ---- 1. choose the videos ---------------------------------------------------
def choose_videos(df, cfg, rng):
    """Score every row, keep the ones a Brief can describe, then sample each split.

    The observed score is estimated over the WHOLE split (before the duration band
    and before sampling): a creator's baseline should not move because we happened
    to filter or sample differently.
    """
    metrics = list(cfg["engagement"]["targets"])
    scored, score_info = add_observed_scores(df, metrics, cfg)

    cfg_bb = cfg["brief_builder"]
    banded, band_info = apply_duration_band(scored, cfg_bb["duration_bands"])
    banded, script_info = filter_latin_script(
        banded, float(cfg_bb.get("min_latin_word_fraction", 0.5)))
    # Content screen: before sampling (skipped videos must not eat the quotas) and
    # before any generator call (nothing that fails it is ever sent to the cloud).
    banded, skipped, filter_info = screen_content(banded, ContentFilter.from_config(cfg))

    quotas = {"train": int(cfg_bb["n_train"]), "val": int(cfg_bb["n_val"]),
              "test": int(cfg_bb["n_test"])}
    cap = sample_n()
    if cap:                                  # SAMPLE_N: a fast run, same code path
        quotas = {k: min(v, cap) for k, v in quotas.items()}

    picked, sample_info = [], {}
    for split in SPLITS:
        sub = banded[banded["split"] == split]
        if sub.empty:
            sample_info[split] = {"selected": 0, "available": 0}
            continue
        chosen, info = select_videos(sub, quotas[split], cfg_bb, rng)
        picked.append(chosen)
        sample_info[split] = info
    out = pd.concat(picked) if picked else banded.iloc[:0]
    # "content_filter_skipped" is written to filtered.jsonl by main() and removed
    # from the info before it goes into the manifest.
    return out, metrics, {"observed_score": score_info, "duration_band": band_info,
                          "latin_script_filter": script_info, "content_filter": filter_info,
                          "content_filter_skipped": skipped,
                          "quotas": quotas, "sampling": sample_info}


# ---- 2. one video -----------------------------------------------------------
def observation(row, metric):
    """The metric's observed outcome, as BriefRecord expects it."""
    return {"count": float(row[metric]), "rate": float(row[f"{metric}_rate"]),
            "log_rate": float(row[f"{metric}_log_rate"]), "adj": float(row[f"{metric}_adj"]),
            "z": float(row[f"{metric}_z"]), "pct": float(row[f"{metric}_pct"])}


def build_record(row, payload, usage, metrics, cfg_bb, mode, model_name, attempts):
    """payload -> a validated BriefRecord, or raise (ValueError / ValidationError)."""
    length_s = int(row["length_s"])
    allowed = {h.lower().lstrip("#") for h in str(row.get("hashtags") or "").split()}
    proposed = payload["hashtags"]
    # Drop invented hashtags rather than failing the row, and record that some were
    # dropped -- the row is still usable, the model's obedience is still measured.
    kept = [h for h in proposed if h.lower().lstrip("#") in allowed][:5]

    caps = cfg_bb.get("max_hook_seconds") or {}
    ctas = cfg_bb.get("max_cta_seconds") or {}
    script = build_script(payload["segments"], length_s, kept,
                          caps.get(length_s), ctas.get(length_s))
    brief = Brief(**payload["brief"], length_s=length_s)   # optimize_for: default, see README

    fid = fidelity(script, row.get("transcript"), list(allowed))
    fid["hashtags_subset"] = len(kept) == len(proposed)
    floor = float(cfg_bb.get("min_voiceover_recall", 0.8))
    if fid["voiceover_recall"] < floor:
        raise ValueError(f"voiceover_recall {fid['voiceover_recall']:.3f} < {floor} "
                         f"(the transcript was rewritten, not restructured)")
    # Recall alone passes a script that pastes the WHOLE transcript into every
    # segment (seen from Qwen3-14B: recall 1.0, precision 1/6). Multiset precision
    # catches it, and catches invented words too.
    p_floor = float(cfg_bb.get("min_voiceover_precision", 0.9))
    if fid["voiceover_precision"] < p_floor:
        raise ValueError(f"voiceover_precision {fid['voiceover_precision']:.3f} < {p_floor} "
                         f"(words repeated or invented, not restructured)")

    return BriefRecord(
        video_id=str(row["video_id"]), creator=str(row["creator"]), split=str(row["split"]),
        duration_s=float(row["duration_s"]), brief=brief, script=script,
        metrics={m: observation(row, m) for m in metrics},
        creator_n_videos=int(row["creator_n_videos"]),
        creator_adjusted=bool(row["creator_adjusted"]),
        source={"transcript_words": int(row["transcript_words"]),
                "had_sticker_text": bool(str(row.get("sticker_text") or "").strip()),
                "hashtags": str(row.get("hashtags") or "").split(),
                "web_url": str(row.get("web_url") or "")},
        fidelity=fid,
        gen={"mode": mode, "model": model_name, "attempts": attempts, **usage},
    )


def process_one(row, generator, metrics, cfg_bb):
    """Generate, assemble and validate one video. Returns (record, failure)."""
    n_scenes = int(cfg_bb["scenes_per_length"][int(row["length_s"])])
    max_words = int(cfg_bb.get("transcript_max_words", 400))
    # A deterministic generator cannot do better on a second try.
    attempts_allowed = 1 if generator.mode == "mock" else int(cfg_bb.get("max_retries", 2)) + 1

    last = ""
    for attempt in range(1, attempts_allowed + 1):
        try:
            payload, usage = generator.generate(row, int(row["length_s"]), n_scenes,
                                                **({} if generator.mode == "mock" else {
                                                    "max_transcript_words": max_words,
                                                    "max_hook_words": int(
                                                        cfg_bb.get("max_hook_words", 15))}))
            if not isinstance(payload, dict) or "segments" not in payload:
                payload = parse_payload(payload)
            record = build_record(row, payload, usage, metrics, cfg_bb,
                                  generator.mode, generator.name, attempt)
        except StopRun:
            raise                       # no other video will do better: stop the run
        except TransientAPIError as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(float(cfg_bb.get("backoff_s", 5)) * 2 ** (attempt - 1))
            continue
        except (GeneratorError, ValueError, TypeError, ValidationError) as e:
            last = f"{type(e).__name__}: {e}"
            continue
        except Exception as e:  # noqa: BLE001  an API error must not kill the run
            last = f"{type(e).__name__}: {e}"
            continue
        return record, None
    return None, {"video_id": str(row["video_id"]), "split": str(row["split"]),
                  "attempts": attempts_allowed, "error": last}


# ---- 3. stats ---------------------------------------------------------------
def _q(values, name):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(a):
        return {}
    return {f"{name}_median": round(float(np.median(a)), 4),
            f"{name}_p10": round(float(np.percentile(a, 10)), 4),
            f"{name}_min": round(float(a.min()), 4)}


def summarise(records, failures, cfg_bb, attempted):
    tok_in = sum(r.gen.input_tokens for r in records)
    tok_out = sum(r.gen.output_tokens for r in records)
    price = cfg_bb.get("cost_per_1m_tokens") or {}
    cost = (tok_in * float(price.get("input", 0)) + tok_out * float(price.get("output", 0))) / 1e6
    hook_s = [r.script.hook.end_s - r.script.hook.start_s for r in records]
    return {
        "attempted": attempted, "written": len(records), "failed": len(failures),
        # The plan's done criterion: schema validity >= 95%.
        "validity_rate": round(len(records) / attempted, 4) if attempted else 0.0,
        "by_split": {s: sum(r.split == s for r in records) for s in SPLITS},
        "retried": sum(r.gen.attempts > 1 for r in records),
        **_q([r.fidelity.voiceover_recall for r in records], "voiceover_recall"),
        **_q([r.fidelity.voiceover_precision for r in records], "voiceover_precision"),
        "hashtags_all_from_video": sum(r.fidelity.hashtags_subset for r in records),
        # A model that puts a third of the transcript in the hook makes a
        # 15-second hook; the plan's hook is 0-3 s, so watch the tail, not the median.
        "hook_seconds_median": round(float(np.median(hook_s)), 2) if hook_s else None,
        "hook_seconds_p90": round(float(np.percentile(hook_s, 90)), 2) if hook_s else None,
        "hook_over_5s": sum(h > 5 for h in hook_s),
        "tokens": {"input": tok_in, "output": tok_out},
        "estimated_cost_usd": round(cost, 4) if price else None,
        "creator_adjusted_rows": sum(r.creator_adjusted for r in records),
    }


# ---- 4. checkpointing --------------------------------------------------------
# A long local run (hours, on a Slurm job with a time limit) must not lose what it
# finished when it is killed. Each brief / failure is appended to its file the
# moment it is settled; the end of the run rewrites both files sorted and
# de-duplicated, exactly as before. GCS has no append, so there it is skipped and
# only the final write happens.
def append_jsonl(row: dict, path: str) -> None:
    if path.startswith("gs://"):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl_tolerant(path: str) -> list[dict]:
    """read_jsonl that skips an unparseable line: a job killed mid-append can leave
    a truncated last line, and that must not make the next run unresumable."""
    if path.startswith("gs://"):
        return read_jsonl(path)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"[brief_builder] skipping a truncated line in {path}",
                          file=sys.stderr)
    return rows


def latest_by_video(rows: list[dict]) -> list[dict]:
    """One row per video_id, the last one written wins."""
    return list({str(r["video_id"]): r for r in rows}.values())


# ---- 5. main ----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="M2.7 brief_builder")
    ap.add_argument("--mode", default=None, help="mock | gemini (default: BRIEF_BUILDER_MODE)")
    ap.add_argument("--limit", type=int, default=None, help="stop after N videos (debugging)")
    ap.add_argument("--fresh", action="store_true", help="ignore existing output, start over")
    args = ap.parse_args()

    cfg = load_config()
    version = data_version(cfg)
    cfg_bb = cfg["brief_builder"]
    mode = (args.mode or builder_mode()).lower()
    out_dir = data_path("briefs", version)

    df, subset_info = load_modeling_rows(cfg, version)
    rng = np.random.default_rng(int(cfg["split"]["seed"]))
    chosen, metrics, choice_info = choose_videos(df, cfg, rng)
    skipped = choice_info.pop("content_filter_skipped")
    skipped_ids = {s["video_id"] for s in skipped}

    # ---- resume: keep what previous runs already settled ----
    # Only written briefs count as done. Earlier failures are tried again: on
    # 2026-10-23 ~2,400 of them were 403s for videos that were never looked at.
    done, records, failures = set(), [], []
    if not args.fresh:
        if exists(f"{out_dir}/{BRIEFS_FILE}"):
            for raw in latest_by_video(read_jsonl_tolerant(f"{out_dir}/{BRIEFS_FILE}")):
                # written before the content filter existed, and it would now be skipped
                if str(raw["video_id"]) in skipped_ids:
                    continue
                records.append(BriefRecord.model_validate(raw))
                done.add(str(raw["video_id"]))
        if exists(f"{out_dir}/{FAILED_FILE}"):
            failures = [f for f in latest_by_video(
                read_jsonl_tolerant(f"{out_dir}/{FAILED_FILE}"))
                if str(f["video_id"]) not in done | skipped_ids]
    todo = chosen[~chosen["video_id"].astype(str).isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"[brief_builder] mode={mode} version={version} chosen={len(chosen)} "
          f"already done={len(done)} to do={len(todo)} "
          f"content-filter skipped={len(skipped)}", flush=True)

    generator = make_generator(cfg_bb, mode)
    rows = [r for _, r in todo.iterrows()]
    # Gemini stays at max_concurrency (1): the ramp rule. A local server batches
    # requests, so it is fed local_concurrency at once.
    workers = {"mock": 1, "local": int(cfg_bb.get("local_concurrency", 8))}.get(
        mode, int(cfg_bb.get("max_concurrency", 1)))
    workers = max(1, workers)
    stop, denied = threading.Event(), []
    if args.fresh:                      # the appends below must not land on old output
        for name in (BRIEFS_FILE, FAILED_FILE):
            path = f"{out_dir}/{name}"
            if not path.startswith("gs://") and os.path.exists(path):
                os.remove(path)
    lock = threading.Lock()
    progress = {"ok": 0, "failed": 0}
    every = max(1, int(cfg_bb.get("progress_every", 50)))

    def run_one(row):
        if stop.is_set():
            return None                 # never sent: stays in `todo` for the next run
        try:
            result = process_one(row, generator, metrics, cfg_bb)
        except StopRun as e:
            stop.set()
            denied.append(str(e))
            return None
        record, failure = result
        with lock:                      # one writer at a time, whole lines only
            if record is not None:
                append_jsonl(record.model_dump(), f"{out_dir}/{BRIEFS_FILE}")
                progress["ok"] += 1
            else:
                append_jsonl(failure, f"{out_dir}/{FAILED_FILE}")
                progress["failed"] += 1
            n = progress["ok"] + progress["failed"]
            if n % every == 0 or n == len(rows):
                print(f"[brief_builder] {n}/{len(rows)} settled "
                      f"({progress['ok']} ok, {progress['failed']} failed)", flush=True)
        return row, result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [r for r in pool.map(run_one, rows) if r is not None]

    attempted = {str(row["video_id"]) for row, _ in results}
    failures = [f for f in failures if str(f["video_id"]) not in attempted]
    for _, (record, failure) in results:
        (records if record is not None else failures).append(record or failure)
    records.sort(key=lambda r: r.video_id)

    # ---- write ----
    rows_out = [r.model_dump() for r in records]
    write_jsonl(rows_out, f"{out_dir}/{BRIEFS_FILE}")
    write_jsonl(failures, f"{out_dir}/{FAILED_FILE}")
    write_jsonl(skipped, f"{out_dir}/{FILTERED_FILE}")   # video_id, split, categories only
    review_n = min(int(cfg_bb.get("review_sample_n", 30)), len(rows_out))
    picks = np.random.default_rng(int(cfg["split"]["seed"])).choice(
        len(rows_out), size=review_n, replace=False) if review_n else []
    write_jsonl([rows_out[i] for i in sorted(picks)], f"{out_dir}/{REVIEW_FILE}")

    stats = summarise(records, failures, cfg_bb, len(records) + len(failures))
    stats["content_filter"] = choice_info["content_filter"]
    write_json(stats, f"{out_dir}/{STATS_FILE}")

    params = {k: cfg_bb[k] for k in cfg_bb if k != "cost_per_1m_tokens"}
    write_manifest(build_manifest(
        stage="brief_builder", data_version=version, input_version=f"processed/{version}",
        params={**params, "mode": mode, "model": generator.name},
        row_counts={**stats["by_split"], "written": len(records), "failed": len(failures)},
        output_files=[BRIEFS_FILE, FAILED_FILE, STATS_FILE, REVIEW_FILE, FILTERED_FILE],
        extra={"modeling_subset": subset_info, **choice_info,
               # SFT trains on split == "train" only. val/test rows exist so M2.8 can
               # build pair-validation sets from creators SFT never saw; carving val
               # pairs out of train instead would make the DPO val curve meaningless
               # (docs/decisions.md 2026-10-23).
               "sft_scope": {"train_on": "split == 'train'",
                             "reserved_for_pair_validation": ["val", "test"]}},
    ), out_dir)

    print(f"[brief_builder] wrote {len(records)} briefs ({stats['validity_rate']:.1%} valid), "
          f"{len(failures)} failed -> {out_dir}")
    print(f"[brief_builder] voiceover recall median "
          f"{stats.get('voiceover_recall_median')}, precision median "
          f"{stats.get('voiceover_precision_median')}, tokens {stats['tokens']}")
    if denied:
        print(f"[brief_builder] STOPPED: {denied[0]}. Everything finished "
              f"before it is saved. Do not re-run until the cause is understood "
              f"(docs/decisions.md 2026-10-23).", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
