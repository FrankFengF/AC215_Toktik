"""
build_pairs.py -- M2.8 preference_builder: briefs/<v> -> prefs/<v>/ (SFT rows and DPO pairs).

Purpose : Turn brief_builder's real (Brief, Script) rows into the generator's training data
          (decisions.md 2026-11-25, docs/ms4/dpo_plan.md sections 2-3):
            - SFT rows: every kept train / val brief, prompt v2 -> canonical target;
            - arm A: real vs real DPO pairs built inside each split, between rows with the same
              length_s and scene count: within a creator with a composite gap >= 0.2, across
              creators with a TF-IDF brief cosine >= 0.3 and a gap >= 0.4; a video is in at
              most 3 pairs; the rejected script takes the chosen one's hashtags and shots, so
              the two answers differ only in spoken text;
            - arm B: the chosen half (train rows in the top 40% of the composite); the trainer
              samples the rejected half from the SFT model (trainer.sample);
            - eval briefs: 80 test briefs, one per creator, for the generation eval.
          The label is the OBSERVED composite (shared.train_format.composite_pct with
          scorer.default_weights), never the scorer's prediction. Rows the shared content
          filter blocks are dropped first.
Inputs  : briefs/<preference_builder.briefs_version>/{briefs.jsonl, manifest.json} (a mock
          run is refused); config/pipeline.yaml `preference_builder`, `scorer.default_weights`,
          `content_filter`; env STORAGE_MODE, DATA_ROOT, GCS_BUCKET, CONFIG_PATH,
          PREFS_VERSION (default v1).
Outputs : prefs/<PREFS_VERSION>/
            sft/{train,val}.jsonl          {video_id, creator, split, length_s, prompt,
                                            completion, composite}
            armA/{train,val,test}.jsonl    shared.schemas.PreferencePair (arm "A")
            armB_chosen/train.jsonl        {video_id, creator, split, length_s, brief, prompt,
                                            chosen_script, chosen, composite}
            eval_briefs/test.jsonl         {video_id, creator, length_s, brief, prompt,
                                            reference, composite}
            stats.json, manifest.json
Run     : STORAGE_MODE=local DATA_ROOT=data uv run --project src/preference_builder \
              python src/preference_builder/build_pairs.py
          make prefs                       (Docker; reads and writes where .env says)
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# so `shared` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from shared.config import load_config
from shared.content_filter import ContentFilter
from shared.io_utils import data_path, read_json, read_jsonl, write_json, write_jsonl
from shared.manifest import build_manifest, write_manifest
from shared.prompt_template import PROMPT_VERSION, render_messages
from shared.schemas import GEN_MAX_SCENES, GEN_MIN_SCENES, BriefRecord, PreferencePair
from shared.train_format import canonical_script, composite_pct, render_target, share_non_spoken

STAGE = "preference_builder"
SPLITS = ("train", "val", "test")
TIERS = ("within_creator", "cross_creator")      # also the greedy order: within first
N_EVAL_BRIEFS = 80                               # one per test creator
N_SAMPLE_PAIRS = 10                              # stats.json spot-check sample
SNIPPET_CHARS = 120
# Brief similarity for cross-creator pairs. Fitted per split on that split's briefs, so a
# split's pairs never depend on another split's text. Recorded in the manifest.
TFIDF = {"lowercase": True, "stop_words": "english", "ngram_range": [1, 1]}
GREEDY_ORDER = ("within_creator before cross_creator, then larger margin first, then a "
                "seeded random tiebreak; a candidate is kept while both of its videos are in "
                "fewer than max_pairs_per_video pairs")
# What the content filter screens: everything that reaches a prompt or a loss-bearing target.
SCREENED = ("brief.product", "brief.product_details", "brief.target_audience",
            "brief.tone_custom", "script.hook.text", "script.scenes[].voiceover",
            "script.cta.text", "script.hashtags")

OUT_FILES = ("sft/train.jsonl", "sft/val.jsonl", "armA/train.jsonl", "armA/val.jsonl",
             "armA/test.jsonl", "armB_chosen/train.jsonl", "eval_briefs/test.jsonl")


class RefusedInput(ValueError):
    """The briefs run must not become training data (a mock run)."""


# ---- 1. input --------------------------------------------------------------------
def check_not_mock(manifest: dict, records: list[dict]) -> None:
    """A mock briefs run cuts transcripts mechanically: never train on it (dpo_plan.md §2)."""
    mode = (manifest.get("params") or {}).get("mode")
    if mode == "mock":
        raise RefusedInput("briefs manifest says params.mode == 'mock'; pull the real briefs "
                           "(uv run dvc pull data/briefs/v1.dvc) or read the bucket")
    mocked = sum((r.get("gen") or {}).get("mode") == "mock" for r in records)
    if mocked:
        raise RefusedInput(f"{mocked} briefs rows were written by the mock generator")


def spoken_parts(script: dict) -> list[str]:
    """hook.text, scenes[].voiceover, cta.text: the text that carries loss."""
    return [script["hook"]["text"], *(s["voiceover"] for s in script["scenes"]),
            script["cta"]["text"]]


def spoken_text(script: dict) -> str:
    return " ".join(p for p in spoken_parts(script) if p)


def brief_text(brief: dict) -> str:
    """What brief similarity is measured on: product + details + audience."""
    return " ".join([brief["product"], brief["product_details"], brief["target_audience"]])


def screened_texts(record: dict) -> list[str]:
    b, s = record["brief"], record["script"]
    return [b["product"], b["product_details"], b["target_audience"], b.get("tone_custom") or "",
            *spoken_parts(s), " ".join(s["hashtags"])]


def screen(records: list[dict], cf: ContentFilter | None) -> tuple[list[dict], dict]:
    """Drop rows that hit a blocking category. Counts per split, by category only."""
    info = {"enabled": cf is not None and cf.enabled, "fields": list(SCREENED)}
    per_split = {s: {"rows_in": 0, "dropped": 0, "by_category": {}, "count_only": {}}
                 for s in SPLITS}
    kept = []
    for r in records:
        sp = per_split[r["split"]]
        sp["rows_in"] += 1
        cats = set()
        if info["enabled"]:
            for text in screened_texts(r):
                cats.update(cf.categories(text))
        blocked = sorted(c for c in cats if c in cf.block) if cats else []
        for c in sorted(c for c in cats if c in cf.count_only):
            sp["count_only"][c] = sp["count_only"].get(c, 0) + 1
        if blocked:
            sp["dropped"] += 1
            for c in blocked:                   # a row may hit several categories
                sp["by_category"][c] = sp["by_category"].get(c, 0) + 1
            continue
        kept.append(r)
    for sp in per_split.values():
        sp["rows_out"] = sp["rows_in"] - sp["dropped"]
    return kept, {**info, **per_split}


def drop_ungeneratable(records: list[dict]) -> tuple[list[dict], dict]:
    """Drop scripts the served model can never write: the generation schema allows only
    GEN_MIN_SCENES..GEN_MAX_SCENES scenes (shared.schemas.script_generation_schema), and
    training on a 1-scene script would teach a shape the decoding grammar forbids."""
    kept, dropped = [], Counter()
    for r in records:
        if GEN_MIN_SCENES <= len(r["script"]["scenes"]) <= GEN_MAX_SCENES:
            kept.append(r)
        else:
            dropped[r["split"]] += 1
    return kept, {"rule": f"{GEN_MIN_SCENES} <= scenes <= {GEN_MAX_SCENES}",
                  "dropped": {s: dropped[s] for s in SPLITS}}


# ---- 2. arm A: real vs real ------------------------------------------------------
def tfidf_matrix(rows: list[dict]):
    """TF-IDF of one split's briefs; rows are L2-normalised, so x @ x.T is the cosine."""
    params = {**TFIDF, "ngram_range": tuple(TFIDF["ngram_range"])}
    try:
        return TfidfVectorizer(**params).fit_transform([brief_text(r["brief"]) for r in rows])
    except ValueError:                          # empty vocabulary: nothing is similar
        return None


def candidate_pairs(rows: list[dict], cfg_a: dict) -> list[dict]:
    """Every pair the arm-A thresholds allow inside one split, before the per-video cap.

    Rows are compared only within a (length_s, scene count) group: share_non_spoken needs the
    same scene count, and in briefs/v1 a length_s does not always fix it (5% of rows differ).
    Returns {"chosen": i, "rejected": j, "tier", "margin", "sim"} with indices into `rows`.
    """
    if not cfg_a.get("same_length", True):
        raise ValueError("arm_a.same_length must be true: both answers need one brief length")
    if len(rows) < 2:
        return []
    x = tfidf_matrix(rows)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["brief"]["length_s"], len(r["script"]["scenes"]))].append(i)

    w_gap = float(cfg_a["within_creator_min_gap"])
    c_gap = float(cfg_a["cross_creator_min_gap"])
    c_cos = float(cfg_a["cross_creator_min_cosine"])
    out = []
    for key in sorted(groups):
        idx = np.asarray(groups[key])
        if len(idx) < 2:
            continue
        score = np.asarray([rows[i]["composite"] for i in idx])
        creator = np.asarray([rows[i]["creator"] for i in idx])
        sim = (x[idx] @ x[idx].T).toarray() if x is not None else np.zeros((len(idx),) * 2)
        gap = np.abs(score[:, None] - score[None, :])
        same = creator[:, None] == creator[None, :]
        upper = np.triu(np.ones_like(same), k=1)
        within = upper & same & (gap >= w_gap)
        cross = upper & ~same & (gap >= c_gap) & (sim >= c_cos)
        for tier, mask in (("within_creator", within), ("cross_creator", cross)):
            for a, b in zip(*np.nonzero(mask), strict=True):
                i, j = (int(idx[a]), int(idx[b]))
                if rows[j]["composite"] > rows[i]["composite"]:
                    i, j = j, i
                # Same spoken text (e.g. two videos on one trending sound): after
                # share_non_spoken the two answers would be identical, so no preference.
                if spoken_text(rows[i]["script"]) == spoken_text(rows[j]["script"]):
                    continue
                out.append({"chosen": i, "rejected": j, "tier": tier,
                            "margin": rows[i]["composite"] - rows[j]["composite"],
                            "sim": float(sim[a, b])})
    return out


def select_pairs(cands: list[dict], max_uses: int, rng: np.random.Generator
                 ) -> tuple[list[dict], Counter]:
    """Greedy cap: see GREEDY_ORDER. Returns the kept candidates and each row's use count."""
    tiebreak = rng.random(len(cands))
    order = sorted(range(len(cands)), key=lambda k: (TIERS.index(cands[k]["tier"]),
                                                      -cands[k]["margin"], tiebreak[k]))
    uses, kept = Counter(), []
    for k in order:
        c = cands[k]
        if uses[c["chosen"]] < max_uses and uses[c["rejected"]] < max_uses:
            uses[c["chosen"]] += 1
            uses[c["rejected"]] += 1
            kept.append(c)
    return kept, uses


def make_pair(chosen: dict, rejected: dict, tier: str, sim: float, split: str) -> dict:
    """One arm-A PreferencePair row: chosen row's brief as prompt, spoken text the only change."""
    pair = PreferencePair.model_validate({
        "prompt": render_messages(chosen["brief"]),
        "chosen": render_target(chosen["script"]),
        "rejected": render_target(share_non_spoken(chosen["script"], rejected["script"])),
        "prompt_swapped": render_messages(rejected["brief"]),
        "meta": {
            "arm": "A", "label": "composite", "split": split,
            "chosen_vid": chosen["video_id"], "rejected_vid": rejected["video_id"],
            "chosen_creator": chosen["creator"], "rejected_creator": rejected["creator"],
            "chosen_score": chosen["composite"], "rejected_score": rejected["composite"],
            "margin": chosen["composite"] - rejected["composite"],
            # float error can put a cosine of identical briefs a hair above 1
            "brief_sim": round(min(1.0, max(-1.0, sim)), 6),
            "length_s": chosen["brief"]["length_s"], "pair_tier": tier,
            "prompt_version": PROMPT_VERSION,
        },
    })
    return pair.model_dump(mode="json")


def build_arm_a(rows: list[dict], split: str, cfg_pb: dict) -> tuple[list[dict], dict]:
    """Arm-A pairs of one split (rows sorted by video_id), in a seeded shuffled order."""
    rng = np.random.default_rng(int(cfg_pb["seed"]))   # per split: splits stay independent
    cands = candidate_pairs(rows, cfg_pb["arm_a"])
    kept, uses = select_pairs(cands, int(cfg_pb["max_pairs_per_video"]), rng)
    pairs = [make_pair(rows[c["chosen"]], rows[c["rejected"]], c["tier"], c["sim"], split)
             for c in kept]
    # Selection order is sorted by tier and margin; a head (--limit N) must not be all
    # within-creator, high-margin pairs.
    pairs = [pairs[k] for k in rng.permutation(len(pairs))]
    info = {"candidates": {t: sum(c["tier"] == t for c in cands) for t in TIERS},
            "videos_by_uses": {str(n): v for n, v in sorted(Counter(uses.values()).items())},
            "videos_in_pairs": len(uses), "rows": len(rows)}
    return pairs, info


# ---- 3. SFT rows, arm-B chosen rows, eval briefs ---------------------------------
def sft_row(r: dict) -> dict:
    return {"video_id": r["video_id"], "creator": r["creator"], "split": r["split"],
            "length_s": r["brief"]["length_s"], "prompt": render_messages(r["brief"]),
            "completion": render_target(r["script"]), "composite": r["composite"]}


def arm_b_chosen(train: list[dict], top_fraction: float) -> list[dict]:
    """Train rows in the top `top_fraction` of the train composite (ties: lower video_id)."""
    n = round(top_fraction * len(train))
    top = sorted(train, key=lambda r: (-r["composite"], r["video_id"]))[:n]
    return [{"video_id": r["video_id"], "creator": r["creator"], "split": r["split"],
             "length_s": r["brief"]["length_s"], "brief": r["brief"],
             "prompt": render_messages(r["brief"]),
             "chosen_script": canonical_script(r["script"]),
             "chosen": render_target(r["script"]), "composite": r["composite"]}
            for r in sorted(top, key=lambda r: r["video_id"])]


def eval_briefs(test: list[dict], n: int, seed: int) -> list[dict]:
    """n test briefs, one per creator: n creators drawn at random, then one of their rows."""
    rng = np.random.default_rng(seed)
    by_creator = defaultdict(list)
    for r in test:                               # test is sorted by video_id
        by_creator[r["creator"]].append(r)
    creators = sorted(by_creator)
    picked = []
    for k in rng.choice(len(creators), size=min(n, len(creators)), replace=False):
        rows = by_creator[creators[int(k)]]
        picked.append(rows[int(rng.integers(len(rows)))])
    return [{"video_id": r["video_id"], "creator": r["creator"],
             "length_s": r["brief"]["length_s"], "brief": r["brief"],
             "prompt": render_messages(r["brief"]), "reference": render_target(r["script"]),
             "composite": r["composite"]}
            for r in sorted(picked, key=lambda r: r["video_id"])]


# ---- 4. stats --------------------------------------------------------------------
def describe(values) -> dict:
    a = np.asarray(list(values), dtype=float)
    if not len(a):
        return {"n": 0}
    q = np.percentile(a, [10, 25, 50, 75, 90])
    return {"n": len(a), "mean": round(float(a.mean()), 4),
            "min": round(float(a.min()), 4), "p10": round(float(q[0]), 4),
            "p25": round(float(q[1]), 4), "median": round(float(q[2]), 4),
            "p75": round(float(q[3]), 4), "p90": round(float(q[4]), 4),
            "max": round(float(a.max()), 4)}


def length_bias(pairs: list[dict], by_vid: dict) -> dict:
    """Share of pairs whose CHOSEN script has more spoken characters than the rejected one."""
    if not pairs:
        return {"n": 0}
    diff = [len(spoken_text(by_vid[p["meta"]["chosen_vid"]]["script"]))
            - len(spoken_text(by_vid[p["meta"]["rejected_vid"]]["script"])) for p in pairs]
    return {"n": len(diff), "chosen_longer": round(sum(d > 0 for d in diff) / len(diff), 4),
            "equal": round(sum(d == 0 for d in diff) / len(diff), 4),
            "median_char_diff": float(np.median(diff))}


def sample_pairs(pairs: list[dict], by_vid: dict, n: int, seed: int) -> list[dict]:
    """n pairs for the spot check, split evenly over the tiers where possible."""
    rng = np.random.default_rng(seed)
    by_tier = {t: [p for p in pairs if p["meta"]["pair_tier"] == t] for t in TIERS}
    want = {t: min(len(by_tier[t]), n // len(TIERS)) for t in TIERS}
    spare = n - sum(want.values())
    for t in TIERS:                              # top up from a tier that has more
        extra = min(spare, len(by_tier[t]) - want[t])
        want[t] += extra
        spare -= extra
    out = []
    for t in TIERS:
        for k in sorted(rng.choice(len(by_tier[t]), size=want[t], replace=False)):
            m = by_tier[t][int(k)]["meta"]
            c, r = by_vid[m["chosen_vid"]], by_vid[m["rejected_vid"]]
            out.append({"pair_tier": t, "length_s": m["length_s"],
                        "chosen_vid": m["chosen_vid"], "rejected_vid": m["rejected_vid"],
                        "chosen_creator": m["chosen_creator"],
                        "rejected_creator": m["rejected_creator"],
                        "chosen_score": round(m["chosen_score"], 4),
                        "rejected_score": round(m["rejected_score"], 4),
                        "margin": round(m["margin"], 4), "brief_sim": m["brief_sim"],
                        "chosen_product": c["brief"]["product"],
                        "rejected_product": r["brief"]["product"],
                        "chosen_spoken": spoken_text(c["script"])[:SNIPPET_CHARS],
                        "rejected_spoken": spoken_text(r["script"])[:SNIPPET_CHARS]})
    return out


# ---- 5. the stage, without I/O ---------------------------------------------------
def build(records: list[dict], manifest_in: dict, cfg: dict) -> dict:
    """briefs rows + their manifest + config -> every output of the stage, in memory.

    Returns {"files": {relative path: rows}, "stats", "params", "row_counts", "extra"}.
    """
    cfg_pb = cfg["preference_builder"]
    check_not_mock(manifest_in, records)
    weights = dict(cfg["scorer"]["default_weights"])
    seed = int(cfg_pb["seed"])

    rows = [BriefRecord.model_validate(r).model_dump(mode="json") for r in records]
    cf = ContentFilter.from_config(cfg) if cfg_pb.get("apply_content_filter", True) else None
    rows, filter_info = screen(rows, cf)
    rows, scene_info = drop_ungeneratable(rows)
    for r in rows:
        r["composite"] = composite_pct(r["metrics"], weights)
    by_split = {s: sorted((r for r in rows if r["split"] == s), key=lambda r: r["video_id"])
                for s in SPLITS}
    by_vid = {r["video_id"]: r for r in rows}

    files, arm_a_info, pair_counts = {}, {}, {}
    for s in SPLITS:
        pairs, info = build_arm_a(by_split[s], s, cfg_pb)
        files[f"armA/{s}.jsonl"] = pairs
        tiers = Counter(p["meta"]["pair_tier"] for p in pairs)
        pair_counts[s] = {**{t: tiers[t] for t in TIERS}, "total": len(pairs)}
        arm_a_info[s] = {
            **info, "pairs": pair_counts[s],
            "by_length_s": {str(k): v for k, v in sorted(
                Counter(p["meta"]["length_s"] for p in pairs).items())},
            "margin": {t: describe(p["meta"]["margin"] for p in pairs
                                   if p["meta"]["pair_tier"] == t) for t in TIERS},
            "brief_sim": {t: describe(p["meta"]["brief_sim"] for p in pairs
                                      if p["meta"]["pair_tier"] == t) for t in TIERS},
            "length_bias": {"all": length_bias(pairs, by_vid),
                            **{t: length_bias([p for p in pairs
                                               if p["meta"]["pair_tier"] == t], by_vid)
                               for t in TIERS}},
        }

    files["sft/train.jsonl"] = [sft_row(r) for r in by_split["train"]]
    files["sft/val.jsonl"] = [sft_row(r) for r in by_split["val"]]
    top_fraction = float(cfg_pb["arm_b"]["chosen_top_fraction"])
    files["armB_chosen/train.jsonl"] = arm_b_chosen(by_split["train"], top_fraction)
    n_eval = int(cfg_pb.get("n_eval_briefs", N_EVAL_BRIEFS))
    files["eval_briefs/test.jsonl"] = eval_briefs(by_split["test"], n_eval, seed)
    files = {k: files[k] for k in OUT_FILES}

    arm_b = files["armB_chosen/train.jsonl"]
    evals = files["eval_briefs/test.jsonl"]
    stats = {
        "rows": {s: {"in": filter_info[s]["rows_in"], "kept": len(by_split[s])} for s in SPLITS},
        "content_filter": filter_info,
        "scene_count_filter": scene_info,
        "composite": {s: describe(r["composite"] for r in by_split[s]) for s in SPLITS},
        "armA": arm_a_info,
        "armA_sample_pairs": sample_pairs(files["armA/train.jsonl"], by_vid,
                                          N_SAMPLE_PAIRS, seed),
        "armB_chosen": {"rows": len(arm_b), "of_train": len(by_split["train"]),
                        "min_composite": round(min((r["composite"] for r in arm_b),
                                                   default=0.0), 4),
                        "by_length_s": {str(k): v for k, v in sorted(
                            Counter(r["length_s"] for r in arm_b).items())}},
        "sft": {s: {"rows": len(files[f"sft/{s}.jsonl"]),
                    "by_length_s": {str(k): v for k, v in sorted(
                        Counter(r["length_s"] for r in files[f"sft/{s}.jsonl"]).items())}}
                for s in ("train", "val")},
        "eval_briefs": {"rows": len(evals), "creators": len({r["creator"] for r in evals}),
                        "test_creators": len({r["creator"] for r in by_split["test"]}),
                        "by_length_s": {str(k): v for k, v in sorted(
                            Counter(r["length_s"] for r in evals).items())}},
    }
    in_params = manifest_in.get("params") or {}
    params = {**cfg_pb, "label": "composite_pct of per-split observed pct",
              "label_weights": weights, "prompt_version": PROMPT_VERSION,
              "pair_groups": ["length_s", "n_scenes"], "tfidf": TFIDF,
              "tfidf_fit": "per split, on product + product_details + target_audience",
              "greedy_order": GREEDY_ORDER, "output_order": "armA: seeded shuffle; "
              "sft, armB_chosen, eval_briefs: by video_id", "n_eval_briefs": n_eval}
    row_counts = {**{f"kept_{s}": len(by_split[s]) for s in SPLITS},
                  "content_filter_dropped": sum(filter_info[s]["dropped"] for s in SPLITS),
                  "scene_count_dropped": sum(scene_info["dropped"].values()),
                  "sft_train": len(files["sft/train.jsonl"]),
                  "sft_val": len(files["sft/val.jsonl"]),
                  **{f"armA_{s}": pair_counts[s]["total"] for s in SPLITS},
                  "armB_chosen_train": len(arm_b), "eval_briefs_test": len(evals)}
    extra = {"content_filter": filter_info, "scene_count_filter": scene_info,
             "armA_pairs": pair_counts,
             "input": {"git_commit": manifest_in.get("git_commit"),
                       "created_at": manifest_in.get("created_at"),
                       "mode": in_params.get("mode"), "model": in_params.get("model"),
                       "row_counts": manifest_in.get("row_counts")},
             # Same scope as briefs/v1 (decisions.md 2026-10-23): SFT and DPO train on train;
             # val / test pairs come from creators SFT never saw.
             "sft_scope": {"train_on": "split == 'train'",
                           "dpo_val_and_test": "armA/val.jsonl, armA/test.jsonl"}}
    return {"files": files, "stats": stats, "params": params, "row_counts": row_counts,
            "extra": extra}


# ---- 6. main ---------------------------------------------------------------------
def prefs_version() -> str:
    return os.getenv("PREFS_VERSION", "").strip() or "v1"


def main() -> None:
    cfg = load_config()
    briefs_version = str(cfg["preference_builder"]["briefs_version"])
    version = prefs_version()
    in_dir, out_dir = data_path("briefs", briefs_version), data_path("prefs", version)

    manifest_in = read_json(f"{in_dir}/manifest.json")
    try:
        check_not_mock(manifest_in, [])         # before reading 15 MB of a run we refuse
        out = build(read_jsonl(f"{in_dir}/briefs.jsonl"), manifest_in, cfg)
    except RefusedInput as e:
        print(f"[{STAGE}] REFUSED briefs/{briefs_version}: {e}", file=sys.stderr)
        sys.exit(2)

    for rel, rows in out["files"].items():
        write_jsonl(rows, f"{out_dir}/{rel}")
    write_json(out["stats"], f"{out_dir}/stats.json")
    write_manifest(build_manifest(
        stage=STAGE, data_version=version, input_version=f"briefs/{briefs_version}",
        params=out["params"], row_counts=out["row_counts"],
        output_files=[*OUT_FILES, "stats.json"], extra=out["extra"],
    ), out_dir)

    rc, stats = out["row_counts"], out["stats"]
    pairs = out["extra"]["armA_pairs"]
    print(f"[{STAGE}] briefs/{briefs_version} -> {out_dir}")
    print(f"[{STAGE}] kept rows train/val/test {rc['kept_train']}/{rc['kept_val']}/"
          f"{rc['kept_test']} (content filter dropped {rc['content_filter_dropped']})")
    for s in SPLITS:
        print(f"[{STAGE}] armA {s}: {pairs[s]['within_creator']} within + "
              f"{pairs[s]['cross_creator']} cross = {pairs[s]['total']}")
    print(f"[{STAGE}] armB_chosen {rc['armB_chosen_train']}, sft {rc['sft_train']}/"
          f"{rc['sft_val']}, eval_briefs {rc['eval_briefs_test']}; train chosen longer in "
          f"{stats['armA']['train']['length_bias']['all'].get('chosen_longer')} of pairs")


if __name__ == "__main__":
    main()
