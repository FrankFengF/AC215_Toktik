"""
baseline_generate.py - M2.10 baseline 2: zero-shot open LLM (Qwen3.5-2B on CPU)

Purpose: show the generation half of the pipeline end to end, and give MS3 a
         number to beat. For the n_briefs TRAIN videos the M2.9 scorer rates
         highest (one per creator):
           1. turn the video into a Brief (LLM extraction; stand-in for the
              M2.7 Gemini brief_builder, which is not built yet),
           2. generate a Script from that Brief zero-shot with the shared
              prompt template (src/shared/prompt_template.py),
           3. score the REAL video (its caption-free text) and the GENERATED
              script with the same scorer, and compare.
Inputs:  processed/<version>/videos.parquet, scorer/<version>/model.joblib,
         config/pipeline.yaml `baseline:`, HF model (pinned revision)
Outputs: eval/<version>/zero_shot/results.jsonl  one row per video
         eval/<version>/zero_shot/report.json    validity rates, latency, scores
         eval/<version>/zero_shot/manifest.json
Run:     uv run --project src/trainer python src/trainer/baseline_generate.py
         BASELINE_N=1 uv run --project src/trainer python src/trainer/baseline_generate.py
         (CPU: ~1.5 tokens/s on e2-standard-4, so 5 videos take roughly 30-60 min;
          the first run also downloads ~4.5 GB of weights into the HF cache)

Read the comparison with care
    The videos are picked BECAUSE the scorer rates them highly, and the scorer
    was trained on the train split, so the real side is in-sample and selected
    on the score itself. "Zero-shot scores lower than the real video" is the
    expected outcome here, not a finding. What this run does establish: the
    model loads, follows (or fails) the JSON contract, and its output can be
    scored -- i.e. the pipeline runs end to end.
"""

import argparse
import os
import sys
import time

import numpy as np

# so `shared`, `scorer` and `trainer` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scorer.score import MODEL_FILE, EngagementScorer, render_script
from scorer.train_scorer import strip_caption
from shared.config import data_version, load_config, sample_n
from shared.io_utils import data_path, read_parquet, write_json, write_jsonl
from shared.manifest import build_manifest, write_manifest
from shared.prompt_template import build_messages, extract_json_object, parse_script_output
from shared.schemas import Brief
from shared.subset import select_modeling_rows

INPUT_FILE = "videos.parquet"
RESULTS_FILE = "results.jsonl"
REPORT_FILE = "report.json"
LENGTHS = (15, 30, 60)            # allowed Brief.length_s values (schemas.LengthS)
TONES = ("playful", "informative", "emotional", "bold")


# ---- 1. pick the videos -----------------------------------------------------
def real_text(df):
    """Caption-free text of each video: the `no_caption` shape the deployed
    scorer was trained on, and the same segments render_script builds for a
    generated Script ([HASHTAGS] / [ON-SCREEN] / [TRANSCRIPT])."""
    return df["text"].fillna("").map(strip_caption)


def rank_candidates(df, scores, one_per_creator=True):
    """Rows sorted by scorer score, best first; optionally the best video per creator."""
    out = df.assign(real_score=np.asarray(scores)).sort_values(
        ["real_score", "video_id"], ascending=[False, True])  # video_id breaks ties
    if one_per_creator:
        out = out.drop_duplicates("creator", keep="first")
    return out.reset_index(drop=True)


# ---- 2. video -> Brief (stand-in for M2.7 brief_builder) --------------------
# M2.7 will do this with Gemini on thousands of videos. Here the same local
# model does it for a handful, so the step exists and its output is a validated
# Brief. Only the descriptive fields come from the LLM; length_s and
# optimize_for are set in code, so they cannot be hallucinated.
BRIEF_SYSTEM = (
    "You reverse-engineer marketing briefs from short videos. "
    "You always answer with a single JSON object and nothing else."
)


def nearest_length(duration_s):
    """Video duration -> the closest allowed Brief.length_s (15 / 30 / 60)."""
    return min(LENGTHS, key=lambda L: (abs(L - float(duration_s)), L))


def truncate_words(text, n):
    words = str(text or "").split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def render_brief_request(row, max_words):
    """User message asking the LLM for the brief this video would answer."""
    return "\n".join([
        ("Here is a TikTok video. Write the campaign brief a marketer could have "
         "given to get this video made."),
        "",
        f"Caption: {row.get('description') or '-'}",
        f"Hashtags: {row.get('hashtags') or '-'}",
        f"On-screen text: {truncate_words(row.get('sticker_text'), 60) or '-'}",
        f"Transcript: {truncate_words(row.get('transcript'), max_words)}",
        f"Duration: {round(float(row['duration_s']))} seconds",
        "",
        "Answer with ONE JSON object with exactly these keys:",
        ('- "product": the product being promoted; if nothing is sold, the topic of '
         "the video (a few words)"),
        ('- "product_details": one sentence in your own words, max 25 words; do not '
         "copy the transcript"),
        '- "target_audience": who the video is for (a few words)',
        f'- "tone": one of {", ".join(TONES)}',
    ])


def brief_from_extraction(data, length_s, optimize_for):
    """LLM dict -> validated Brief (raises TypeError / ValidationError if unusable)."""
    if not isinstance(data, dict):
        raise TypeError("no JSON object in the brief answer")
    tone = str(data.get("tone", "")).strip().lower()
    return Brief(
        product=str(data.get("product") or "").strip(),
        product_details=str(data.get("product_details") or "").strip(),
        target_audience=str(data.get("target_audience") or "").strip(),
        tone=tone if tone in TONES else "informative",  # small models invent tones
        length_s=length_s,
        optimize_for=optimize_for,
    )


# ---- 3. the local LLM -------------------------------------------------------
class LocalLLM:
    """transformers causal LM on CPU, chat template applied per call.

    torch / transformers are imported here, not at the top, so unit tests and
    other modules can import this file without installing torch.
    """

    def __init__(self, model_name, revision, seed):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.seed = seed
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        # float32: this CPU (AMD EPYC Rome) has no bf16 instructions, and bf16
        # emulation is slower than fp32. ~7.5 GB RAM for the 1.9B text model.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=torch.float32)
        self.model.eval()

    def generate(self, messages, max_new_tokens, temperature=None, top_p=None, top_k=None):
        """One chat completion -> (text, n_new_tokens, seconds). temperature=None = greedy."""
        # enable_thinking=False: plain answer, no <think> block (Qwen3.5-2B default,
        # stated explicitly so a template change cannot switch it on silently)
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tok(prompt, return_tensors="pt")
        sampling = ({"do_sample": True, "temperature": temperature, "top_p": top_p,
                     "top_k": top_k} if temperature else {"do_sample": False})
        self.torch.manual_seed(self.seed)  # same seed per call -> reproducible samples
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.eos_token_id, **sampling)
        seconds = time.perf_counter() - t0
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), int(new.shape[0]), seconds


# ---- 4. scoring both versions -----------------------------------------------
def score_breakdown(scorer, text):
    """Scalar score + per-metric percentiles for one rendered text."""
    if not text.strip():
        return {"score": None, "percentiles": {}, "text": text}
    pct = scorer.predict_percentiles([text])
    return {
        "score": round(float(scorer.score_texts([text])[0]), 4),
        "percentiles": {m: round(float(pct[m][0]), 4) for m in scorer.metric_names},
        "text": text,
    }


def score_generated(scorer, parsed):
    """Score the generated script; a dict that failed the schema is still scored
    (render_script tolerates missing fields), but no JSON at all scores None."""
    if parsed["data"] is None:
        return {"score": None, "percentiles": {}, "text": ""}
    return score_breakdown(scorer, render_script(parsed["data"]))


# ---- 5. summary -------------------------------------------------------------
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def summarize(rows, metric_names):
    """report.json body: plan M2.10 metrics + the real-vs-zero-shot comparison."""
    n = len(rows)
    dur_err = [abs(r["script"]["estimated_duration_s"] - r["brief"]["length_s"])
               for r in rows if r["schema_ok"]]
    pairs = [r for r in rows if r["zero_shot"]["score"] is not None]
    return {
        "n": n,
        "json_valid_rate": round(sum(r["json_ok"] for r in rows) / n, 4) if n else None,
        "schema_pass_rate": round(sum(r["schema_ok"] for r in rows) / n, 4) if n else None,
        "mean_abs_duration_error_s": _mean(dur_err),
        "mean_latency_s": _mean([r["latency_s"] for r in rows]),
        "mean_new_tokens": _mean([r["new_tokens"] for r in rows]),
        "mean_score": {
            "real": _mean([r["real"]["score"] for r in rows]),
            "zero_shot": _mean([r["zero_shot"]["score"] for r in rows]),
        },
        "mean_percentiles": {
            side: {m: _mean([r[side]["percentiles"].get(m) for r in rows])
                   for m in metric_names}
            for side in ("real", "zero_shot")
        },
        "zero_shot_beats_real": sum(r["zero_shot"]["score"] > r["real"]["score"]
                                    for r in pairs),
        "n_compared": len(pairs),
    }


# ---- 6. main ----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="M2.10 zero-shot baseline")
    ap.add_argument("--n", type=int, default=None, help="override baseline.n_briefs")
    args = ap.parse_args()
    # print progress line by line even when stdout is a file / docker log
    sys.stdout.reconfigure(line_buffering=True)

    cfg = load_config()
    bc = cfg["baseline"]
    version = data_version(cfg)
    n_briefs = args.n or int(os.getenv("BASELINE_N", "").strip() or bc["n_briefs"])

    # ---- 6.1 candidates: modeling subset, one split ----
    df = read_parquet(data_path("processed", version, INPUT_FILE))
    df, subset_info = select_modeling_rows(df, cfg)
    df = df[df["split"] == bc["split"]].reset_index(drop=True)
    n_rows = sample_n()
    if n_rows and n_rows < len(df):
        df = df.sample(n=n_rows, random_state=bc["seed"]).reset_index(drop=True)
    print(f"candidates: {len(df):,} {bc['split']} rows in the modeling subset")

    # ---- 6.2 rank by the scorer, on the same text shape it scores scripts in ----
    scorer = EngagementScorer.load(f"{data_path('scorer', version)}/{MODEL_FILE}")
    texts = real_text(df)
    ranked = rank_candidates(df.assign(real_text=texts), scorer.score_texts(texts.tolist()),
                             bc["one_per_creator"])
    print(f"top scorer score in pool: {ranked['real_score'].iloc[0]:.4f}")

    # ---- 6.3 load the model once ----
    t0 = time.perf_counter()
    llm = LocalLLM(bc["base_model"], bc.get("base_model_revision"), bc["seed"])
    print(f"loaded {bc['base_model']} in {time.perf_counter() - t0:.0f}s")

    # ---- 6.4 walk down the ranking until n_briefs videos have a valid Brief ----
    rows, skipped = [], []
    for _, row in ranked.iterrows():
        if len(rows) >= n_briefs:
            break
        vid = row["video_id"]
        print(f"\n[{len(rows) + 1}/{n_briefs}] video {vid} (@{row['creator']}, "
              f"score {row['real_score']:.3f})")

        # brief: greedy first; later attempts sample, in case greedy is stuck
        brief, brief_raw = None, ""
        request = [{"role": "system", "content": BRIEF_SYSTEM},
                   {"role": "user", "content": render_brief_request(
                       row, bc["brief_transcript_words"])}]
        for attempt in range(bc["brief_max_attempts"]):
            temp = None if attempt == 0 else bc["temperature"]
            brief_raw, _, secs = llm.generate(request, bc["brief_max_new_tokens"],
                                              temp, bc["top_p"], bc["top_k"])
            try:
                brief = brief_from_extraction(extract_json_object(brief_raw),
                                              nearest_length(row["duration_s"]),
                                              bc["optimize_for"])
                break
            except (TypeError, ValueError) as e:  # pydantic ValidationError is a ValueError
                print(f"  brief attempt {attempt + 1} failed ({secs:.0f}s): {str(e)[:120]}")
        if brief is None:
            skipped.append({"video_id": vid, "brief_raw": brief_raw})
            continue
        print(f"  brief ({secs:.0f}s): {brief.model_dump_json()}")

        # zero-shot script: one attempt, so the validity rates are honest
        text, n_new, secs = llm.generate(build_messages(brief), bc["max_new_tokens"],
                                         bc["temperature"], bc["top_p"], bc["top_k"])
        parsed = parse_script_output(text)
        print(f"  script ({secs:.0f}s, {n_new} tokens): json_ok={parsed['json_ok']} "
              f"schema_ok={parsed['schema_ok']} {parsed['error'] or ''}")

        rec = {
            "video_id": vid,
            "creator": row["creator"],
            "web_url": row["web_url"],
            "duration_s": float(row["duration_s"]),
            "brief": brief.model_dump(),
            "brief_raw": brief_raw,
            "raw_output": text,
            "json_ok": parsed["json_ok"],
            "schema_ok": parsed["schema_ok"],
            "schema_error": parsed["error"],
            "script": parsed["script"].model_dump() if parsed["script"] else parsed["data"],
            "latency_s": round(secs, 1),
            "new_tokens": n_new,
            "real": score_breakdown(scorer, row["real_text"]),
            "zero_shot": score_generated(scorer, parsed),
        }
        print(f"  score real {rec['real']['score']} vs zero-shot {rec['zero_shot']['score']}")
        rows.append(rec)

    # ---- 6.5 write results, report, manifest ----
    out_dir = data_path("eval", version, "zero_shot")
    write_jsonl(rows, f"{out_dir}/{RESULTS_FILE}")
    report = summarize(rows, scorer.metric_names)
    report["skipped_no_brief"] = skipped
    write_json(report, f"{out_dir}/{REPORT_FILE}")
    write_manifest(build_manifest(
        stage="baseline_zero_shot",
        data_version=version,
        input_version=f"processed/{version} + scorer/{version}",
        params={k: bc[k] for k in sorted(bc)} | {"n_briefs": n_briefs, "sample_n": n_rows,
                                                  "modeling_subset": subset_info},
        row_counts={"candidates": len(df), "results": len(rows), "skipped": len(skipped)},
        output_files=[RESULTS_FILE, REPORT_FILE],
        extra={"scorer_text_variant": scorer.text_variant,
               "scorer_target_variant": scorer.target_variant},
    ), out_dir)

    print("\n=== report ===")
    for k, v in report.items():
        if k != "skipped_no_brief":
            print(f"{k}: {v}")
    print(f"wrote {out_dir}/")


if __name__ == "__main__":
    main()
