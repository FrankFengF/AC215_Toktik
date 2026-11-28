"""
eval_stats.py -- the numbers that decide whether SFT / DPO worked (docs/ms4/dpo_plan.md section 6).

Purpose : Pure python + numpy (no torch), so every metric is unit-tested in the root env and
          eval_pairs.py / eval_generate.py only feed it numbers and texts:
            - pair accuracy from per-pair margins, a creator-bootstrap 95% CI, and the split by
              PreferenceMeta.pair_tier;
            - which completion tokens are spoken (the same overlap rule as the SFT loss mask);
            - distinct-1 / distinct-2 over a list of texts;
            - the format checks of one generated script against its brief, and their aggregate;
            - the run header every report.json starts with.

          Cluster rule of the bootstrap (pair_clusters):
            "chosen"     (primary) a pair belongs to its CHOSEN row's creator. The prompt is the
                         chosen row's brief, so this is the creator whose brief and transcript the
                         pair is about; within-creator pairs have one creator anyway. Every pair is
                         in exactly one cluster, so resampling creators with replacement and taking
                         all of each drawn creator's pairs is well defined.
            "connected"  (conservative check) creators linked by any pair are merged (union-find
                         over chosen_creator - rejected_creator), so a cross-creator pair and every
                         other pair that touches either creator, or either video, land in one
                         cluster. Wider CI; reported next to the primary one.
          Ties (margin exactly 0) count as half correct.

          Format checks of one script (format_metrics), all on shared.train_format.parse_script:
            json_valid / schema_valid, |estimated_duration_s - length_s|, |timeline end -
            length_s| (timeline end = the largest end_s of hook, scenes and CTA), CTA end vs
            length, scene count in [GEN_MIN_SCENES, GEN_MAX_SCENES], hook end <= the brief_builder
            cap (config brief_builder.max_hook_seconds: 3 s, 6 s for 60 s briefs), 1-5 hashtags (the generation schema)
            each starting with '#', every on_screen_text empty, start times in order, and the
            output token count when the backend reports it. all_ok = schema valid and every
            check passes, with duration and timeline end within END_TOL_S (1 s) of length_s.
Inputs  : numbers / strings from the two eval CLIs.
Outputs : dicts ready for json.dump.
Run     : Not a script.
              from trainer.eval_stats import pair_report, format_metrics, aggregate_format
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from shared.schemas import (
    GEN_MAX_HASHTAGS,
    GEN_MAX_SCENES,
    GEN_MIN_HASHTAGS,
    GEN_MIN_SCENES,
    Script,
)
from shared.train_format import parse_script

# config brief_builder.max_hook_seconds (a test checks the two agree); callers that have the
# config pass hook_caps_from_config(cfg) instead.
DEFAULT_HOOK_CAP_S = {15: 3.0, 30: 3.0, 60: 6.0}
MIN_HASHTAGS, MAX_HASHTAGS = GEN_MIN_HASHTAGS, GEN_MAX_HASHTAGS   # the generation schema
TIME_TOL_S = 0.05  # float slack for "<=" checks on times written with one decimal
# all_ok also needs the duration and the timeline end within this of length_s
END_TOL_S = 1.0


# =============================================================================
# 1. Pair accuracy and the creator bootstrap
# =============================================================================
def pair_correct(margins: Sequence[float]) -> np.ndarray:
    """1.0 where margin > 0 (chosen preferred), 0.0 where < 0, 0.5 on an exact tie."""
    m = np.asarray(margins, dtype=float)
    return np.where(m > 0, 1.0, np.where(m < 0, 0.0, 0.5))


def accuracy(margins: Sequence[float]) -> float | None:
    """Share of pairs whose margin favours the chosen response (None for no pairs)."""
    c = pair_correct(margins)
    return float(c.mean()) if c.size else None


def pair_clusters(chosen_creators: Sequence[str], rejected_creators: Sequence[str | None],
                  rule: str = "chosen") -> list[str]:
    """Cluster label per pair for the creator bootstrap (rules in the module docstring)."""
    chosen = [str(c) for c in chosen_creators]
    if len(chosen) != len(rejected_creators):
        raise ValueError("chosen_creators and rejected_creators differ in length")
    if rule == "chosen":
        return chosen
    if rule != "connected":
        raise ValueError(f"unknown cluster rule {rule!r}; use 'chosen' or 'connected'")
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c, r in zip(chosen, rejected_creators, strict=True):
        find(c)
        if r is not None:
            rc, rr = find(c), find(str(r))
            if rc != rr:
                parent[max(rc, rr)] = min(rc, rr)   # deterministic root: smallest name
    return [find(c) for c in chosen]


def cluster_bootstrap(values: Sequence[float], clusters: Sequence[str], n_boot: int = 2000,
                      seed: int = 0, alpha: float = 0.05, null: float | None = None) -> dict:
    """Mean of `values` with a percentile CI from resampling whole clusters with replacement.

    Each replicate draws as many clusters as there are, with replacement, and averages all
    values of the drawn clusters (a cluster drawn twice counts twice). With `null` given, also
    reports whether the CI excludes it and the share of replicates on the far side of it.
    """
    v = np.asarray(values, dtype=float)
    if v.size != len(clusters):
        raise ValueError(f"{v.size} values but {len(clusters)} cluster labels")
    out = {"n": int(v.size), "n_clusters": 0, "estimate": None, "ci_low": None,
           "ci_high": None, "se": None, "n_boot": int(n_boot), "alpha": alpha}
    if v.size == 0:
        return out
    index: dict[str, int] = {}
    inv = np.array([index.setdefault(str(c), len(index)) for c in clusters])
    sums = np.bincount(inv, weights=v)
    counts = np.bincount(inv).astype(float)
    k = len(index)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, k, size=(int(n_boot), k))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    est = float(v.mean())
    out.update(n_clusters=k, estimate=est, ci_low=float(lo), ci_high=float(hi),
               se=float(boot.std(ddof=1)) if n_boot > 1 else 0.0)
    if null is not None:
        out["null"] = null
        out["ci_excludes_null"] = bool(lo > null or hi < null)
        # one-sided bootstrap p for "estimate is on its side of the null by chance"
        out["p_boot"] = float(np.mean(boot <= null) if est >= null else np.mean(boot >= null))
    return out


def pair_report(margins: Sequence[float], tiers: Sequence[str], chosen_creators: Sequence[str],
                rejected_creators: Sequence[str | None], n_boot: int = 2000,
                seed: int = 0) -> dict:
    """Accuracy (+ CI vs 0.5), mean margin (+ CI vs 0), the same per pair_tier, and the
    'connected' cluster CI as a conservative check. Margins > 0 mean "chosen preferred"."""
    m = np.asarray(margins, dtype=float)
    correct = pair_correct(m)
    clusters = pair_clusters(chosen_creators, rejected_creators, "chosen")
    connected = pair_clusters(chosen_creators, rejected_creators, "connected")
    report = {
        "cluster_rule": "chosen_creator",
        "accuracy": cluster_bootstrap(correct, clusters, n_boot, seed, null=0.5),
        "accuracy_connected_clusters": cluster_bootstrap(correct, connected, n_boot, seed,
                                                         null=0.5),
        "mean_margin": cluster_bootstrap(m, clusters, n_boot, seed, null=0.0),
        "by_tier": {},
    }
    tiers = [str(t) for t in tiers]
    for tier in sorted(set(tiers)):
        keep = np.array([t == tier for t in tiers])
        sub = [c for c, k in zip(clusters, keep, strict=True) if k]
        report["by_tier"][tier] = {
            "accuracy": cluster_bootstrap(correct[keep], sub, n_boot, seed, null=0.5),
            "mean_margin": cluster_bootstrap(m[keep], sub, n_boot, seed, null=0.0),
        }
    return report


# =============================================================================
# 2. Spoken tokens: which completion tokens the SFT loss (and the normalised log-lik) uses
# =============================================================================
def overlap_mask(offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> list[bool]:
    """True for each token whose character range [start, end) overlaps any span.

    `offsets` come from a fast tokenizer's offset_mapping on the completion string, `spans`
    from shared.train_format.spoken_spans on the same string. Zero-width tokens are False.
    """
    out = []
    for start, end in offsets:
        out.append(end > start and any(start < s_end and end > s_start
                                       for s_start, s_end in spans))
    return out


# =============================================================================
# 3. Diversity
# =============================================================================
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def words(text: str) -> list[str]:
    """Lower-cased word tokens (letters / digits, inner apostrophes kept)."""
    return _WORD.findall(text.lower())


def distinct_n(texts: Sequence[str], n: int) -> float:
    """Unique n-grams / all n-grams over the corpus (n-grams never cross texts); 0.0 if none."""
    seen: set[tuple[str, ...]] = set()
    total = 0
    for text in texts:
        w = words(text)
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        seen.update(grams)
        total += len(grams)
    return len(seen) / total if total else 0.0


def diversity(texts: Sequence[str]) -> dict:
    return {"n_texts": len(texts), "n_words": sum(len(words(t)) for t in texts),
            "distinct_1": distinct_n(texts, 1), "distinct_2": distinct_n(texts, 2)}


def spoken_text(script: Script | dict) -> str:
    """hook.text, the voiceovers and cta.text joined by spaces (the trained text)."""
    d = script.model_dump() if isinstance(script, Script) else script
    parts = [d["hook"]["text"], *(s.get("voiceover", "") for s in d["scenes"]), d["cta"]["text"]]
    return " ".join(p for p in parts if p)


# =============================================================================
# 4. Format checks of one generated script
# =============================================================================
def hook_caps_from_config(cfg: dict) -> dict[int, float]:
    caps = (cfg.get("brief_builder") or {}).get("max_hook_seconds") or DEFAULT_HOOK_CAP_S
    return {int(k): float(v) for k, v in caps.items()}


def format_metrics(text: str, length_s: int, hook_caps: dict[int, float] | None = None,
                   output_tokens: int | None = None) -> dict:
    """Every format check of one model output against its brief's length.

    Checks that need a parsed script are None when the output is not a valid Script.
    """
    caps = hook_caps or DEFAULT_HOOK_CAP_S
    parsed = parse_script(text)
    error = parsed.get("error")
    row = {
        "json_valid": error is None or not error.startswith("invalid JSON"),
        "schema_valid": "script" in parsed,
        "error": error,
        "output_tokens": output_tokens,
        "output_chars": len(text),
    }
    keys = ("n_scenes", "scene_count_ok", "duration_abs_err_s", "end_abs_err_s",
            "cta_end_abs_err_s", "hook_end_s", "hook_ok", "n_hashtags", "hashtags_ok",
            "captions_empty", "times_ordered", "spoken_words", "all_ok")
    row.update(dict.fromkeys(keys))
    if "script" not in parsed:
        row["all_ok"] = False
        return row
    s: Script = parsed["script"]
    length = float(length_s)
    ends = [s.hook.end_s, s.cta.end_s, *(sc.end_s for sc in s.scenes)]
    starts = [s.hook.start_s, *(sc.start_s for sc in s.scenes), s.cta.start_s]
    cap = caps.get(int(length_s), DEFAULT_HOOK_CAP_S.get(int(length_s), 3.0))
    tags = list(s.hashtags)
    row.update(
        n_scenes=len(s.scenes),
        scene_count_ok=GEN_MIN_SCENES <= len(s.scenes) <= GEN_MAX_SCENES,
        duration_abs_err_s=abs(s.estimated_duration_s - length),
        end_abs_err_s=abs(max(ends) - length),
        cta_end_abs_err_s=abs(s.cta.end_s - length),
        hook_end_s=s.hook.end_s,
        hook_ok=s.hook.end_s <= cap + TIME_TOL_S,
        n_hashtags=len(tags),
        hashtags_ok=(MIN_HASHTAGS <= len(tags) <= MAX_HASHTAGS
                     and all(t.startswith("#") and len(t) > 1 for t in tags)),
        captions_empty=all(not sc.on_screen_text.strip() for sc in s.scenes),
        times_ordered=all(b >= a - TIME_TOL_S for a, b in itertools.pairwise(starts)),
        spoken_words=len(words(spoken_text(s))),
    )
    row["all_ok"] = bool(row["scene_count_ok"] and row["hook_ok"] and row["hashtags_ok"]
                         and row["captions_empty"] and row["times_ordered"]
                         and row["duration_abs_err_s"] <= END_TOL_S
                         and row["end_abs_err_s"] <= END_TOL_S)
    return row


def _mean(xs: list) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _median(xs: list) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def _rate(xs: list) -> float | None:
    xs = [bool(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def aggregate_format(rows: Sequence[dict], length_s: Sequence[int] | None = None) -> dict:
    """Aggregate format_metrics rows.

    json_valid_rate, schema_valid_rate and all_ok_rate are over ALL rows (an invalid output
    fails them). Every other rate / mean is over the schema-valid rows only (n_valid).
    """
    n = len(rows)
    valid = [r for r in rows if r["schema_valid"]]

    def col(k: str) -> list:
        return [r[k] for r in valid]

    out = {
        "n": n,
        "n_valid": len(valid),
        "json_valid_rate": _rate([r["json_valid"] for r in rows]),
        "schema_valid_rate": _rate([r["schema_valid"] for r in rows]),
        "all_ok_rate": _rate([r["all_ok"] for r in rows]),
        "scene_count_ok_rate": _rate(col("scene_count_ok")),
        "hook_ok_rate": _rate(col("hook_ok")),
        "hashtags_ok_rate": _rate(col("hashtags_ok")),
        "captions_empty_rate": _rate(col("captions_empty")),
        "times_ordered_rate": _rate(col("times_ordered")),
        "duration_abs_err_s": {"mean": _mean(col("duration_abs_err_s")),
                               "median": _median(col("duration_abs_err_s"))},
        "end_abs_err_s": {"mean": _mean(col("end_abs_err_s")),
                          "median": _median(col("end_abs_err_s"))},
        "cta_end_abs_err_s": {"mean": _mean(col("cta_end_abs_err_s")),
                              "median": _median(col("cta_end_abs_err_s"))},
        "mean_n_scenes": _mean(col("n_scenes")),
        "mean_n_hashtags": _mean(col("n_hashtags")),
        "mean_spoken_words": _mean(col("spoken_words")),
        # length of the raw output, valid or not: "no growth in output length"
        "mean_output_tokens": _mean([r["output_tokens"] for r in rows]),
        "mean_output_chars": _mean([r["output_chars"] for r in rows]),
        "errors": dict(Counter((r["error"] or "").split(":")[0] for r in rows
                               if not r["schema_valid"])),
    }
    if length_s is not None:
        by_len: dict[str, Counter] = {}
        for r, ln in zip(rows, length_s, strict=True):
            if r["schema_valid"]:
                by_len.setdefault(str(ln), Counter())[str(r["n_scenes"])] += 1
        out["scene_counts_by_length"] = {k: dict(sorted(v.items())) for k, v in
                                         sorted(by_len.items(), key=lambda kv: int(kv[0]))}
    return out


# =============================================================================
# 5. Report header
# =============================================================================
def report_header(*, tool: str, backend: str, model: str, n: int, seed: int,
                  prompt_version: str | None = None, extra: dict | None = None) -> dict:
    """What every report.json records first: code, prompt and model versions, n, time."""
    from shared.manifest import current_git_commit
    from shared.prompt_template import PROMPT_VERSION

    return {
        "tool": tool,
        "backend": backend,
        "model": model,
        "prompt_version": prompt_version or PROMPT_VERSION,
        "git_commit": current_git_commit(),
        "n": int(n),
        "seed": int(seed),
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **(extra or {}),
    }
