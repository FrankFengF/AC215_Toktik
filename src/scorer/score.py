"""
score.py - M2.9 engagement scorer, inference side

Purpose: turn a Script into a single engagement score in [0, 1]. Renders the
         script into the text shape the model was trained on, predicts the three
         engagement rates, maps each onto its training percentile, and combines
         them with a weight vector the caller may override.
Inputs:  scorer/<version>/model.joblib; a Script (shared.schemas.Script or dict)
Outputs: a dict with the scalar score and its per-metric breakdown
Run:     uv run --project src/scorer python src/scorer/score.py --demo
         Or import it:  from scorer.score import EngagementScorer

Called by
    api_service (a score per generated variant, M2.13), preference_builder
    (thresholding candidates into chosen/rejected, M2.8), evaluator (offline
    comparison of zero-shot / SFT / DPO, M3.4), and the GRPO reward (M3.5).

The train/serve gap, stated plainly
    Training rows carry a caption; a generated Script does not. render_script
    therefore produces caption-free text -- the `no_caption` shape. If
    metrics.json shows `no_caption` scoring near zero, this module is NOT a
    trustworthy reward however good the `full` number looks. The constructor
    warns when the loaded bundle was selected on `full`.
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np

# so `shared` and `scorer` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from shared.config import data_version, load_config
from shared.io_utils import data_path, read_joblib, read_json

MODEL_FILE = "model.joblib"


# ---- 1. Script -> the text the model was trained on -------------------------
def render_script(script, exclude_cta=False):
    """Script (pydantic model or dict) -> the segment string preprocess builds.

    Segment mapping, and why:
      [HASHTAGS]   script.hashtags       direct equivalent
      [ON-SCREEN]  scene.on_screen_text  the overlay; sticker_text was the
                   training-side source of this segment. brief_builder leaves
                   it empty (docs/decisions.md 2026-10-23), so a generated
                   script normally has no [ON-SCREEN] at all
      [TRANSCRIPT] hook + voiceovers + cta, in that order
                   transcript is ASR of the spoken audio. The hook and the CTA
                   are SPOKEN lines: brief_builder cuts them verbatim from the
                   transcript as its opening and closing line, so in training
                   they were inside [TRANSCRIPT], and that is where they go here.
                   For a script built from a real video this reproduces the
                   video's transcript.

    Putting hook and CTA under [ON-SCREEN] instead, as this function used to,
    made every generated candidate look to the model like a video with sticker
    text -- a minority format (31% of the subset) on which v1's within-creator
    accuracy is unresolved (0.509 [0.44, 0.59] on 55 test pairs, against 0.583
    on the 344 pairs with no on-screen text).

    There is deliberately no [CAPTION]: a generated script has none, and
    inventing one would paper over the train/serve gap instead of exposing it.

    exclude_cta=True leaves script.cta out of [TRANSCRIPT] and changes nothing
    else. Every generated script has a CTA, it is where the score is cheapest to
    game (reward_probe.py section A), and only 3.3% of the corpus contains one,
    so the model's measured ranking quality does not rest on it
    (docs/experiments.md section 5). Asks written into the hook or the
    voiceover are still read.
    """
    if hasattr(script, "model_dump"):
        script = script.model_dump()
    parts = []

    tags = script.get("hashtags") or []
    if tags:
        parts.append("[HASHTAGS] " + " ".join(str(t) for t in tags))

    scenes = [s for s in (script.get("scenes") or []) if isinstance(s, dict)]
    on_screen = [str(s["on_screen_text"]) for s in scenes if s.get("on_screen_text")]
    if on_screen:
        parts.append("[ON-SCREEN] " + " | ".join(on_screen))

    hook = script.get("hook") or {}
    cta = {} if exclude_cta else (script.get("cta") or {})
    spoken = ([str(hook["text"])] if isinstance(hook, dict) and hook.get("text") else []) \
        + [str(s["voiceover"]) for s in scenes if s.get("voiceover")] \
        + ([str(cta["text"])] if isinstance(cta, dict) and cta.get("text") else [])
    if spoken:
        parts.append("[TRANSCRIPT] " + " ".join(spoken))

    # preprocess joins segments with newlines; match it exactly
    return "\n".join(parts).strip()


# ---- 2. the scorer ----------------------------------------------------------
class EngagementScorer:
    """Load once, call per candidate script."""

    def __init__(self, bundle):
        self.vec = bundle["vectorizer"]
        self.ridge = bundle["ridge"]
        self.normalizer = bundle["normalizer"]
        self.metric_names = bundle["metric_names"]
        self.default_weights = bundle["default_weights"]
        self.text_variant = bundle["text_variant"]
        self.target_variant = bundle["target_variant"]

        if self.text_variant == "full":
            warnings.warn(
                "this scorer was selected on the 'full' text variant, which "
                "includes a caption. Generated scripts have no caption, so its "
                "effective quality here is the 'no_caption' row of metrics.json. "
                "Check that row before using this as a reward signal.",
                RuntimeWarning, stacklevel=2,
            )

    @classmethod
    def load(cls, path=None):
        if path is None:
            cfg = load_config()
            path = f"{data_path('scorer', data_version(cfg))}/{MODEL_FILE}"
        return cls(read_joblib(path))

    def predict_raw(self, texts):
        """Raw model output per metric.

        Units depend on the selected target variant: `raw` and `eb` are log10
        rates, but `creator_resid` is a residual around zero and is NOT
        comparable to an observed rate. Only the percentiles are safe to
        compare or display.
        """
        P = self.ridge.predict(self.vec.transform(texts))
        return {m: P[:, i] for i, m in enumerate(self.metric_names)}

    def predict_percentiles(self, texts):
        raw = self.predict_raw(texts)
        return {m: self.normalizer.transform_one(m, v) for m, v in raw.items()}

    def score_texts(self, texts, weights=None):
        """Weighted scalar in [0, 1], one per text."""
        w = dict(self.default_weights)
        if weights:
            w.update(weights)
        total = sum(w.get(m, 0.0) for m in self.metric_names)
        if total <= 0:
            raise ValueError(f"weights must sum to something positive, got {w}")
        pct = self.predict_percentiles(texts)
        stacked = np.column_stack([pct[m] * w.get(m, 0.0) for m in self.metric_names])
        return stacked.sum(axis=1) / total

    def score_script(self, script, weights=None, exclude_cta=False):
        """Score one Script; returns the scalar plus its breakdown.

        The breakdown comes back on purpose: a bare number is not something
        anyone can defend in a TF Q&A, and the UI wants the per-metric bars.
        exclude_cta is passed to render_script; `text` shows what was scored.
        """
        text = render_script(script, exclude_cta=exclude_cta)
        if not text.strip():
            return {"score": 0.0, "percentiles": {}, "model_output": {},
                    "text": "", "warning": "script rendered to empty text"}
        raw = self.predict_raw([text])
        pct = self.predict_percentiles([text])
        return {
            "score": round(float(self.score_texts([text], weights)[0]), 4),
            "percentiles": {m: round(float(pct[m][0]), 4) for m in self.metric_names},
            "model_output": {m: round(float(raw[m][0]), 4) for m in self.metric_names},
            "model_output_units": self.target_variant,
            "weights": weights or self.default_weights,
            "text": text,
        }


# ---- 3. weights from a Brief ------------------------------------------------
def weights_for_metric(metric, metric_names, focus=0.8):
    """Turn Brief.optimize_for into a weight vector.

    `focus` on the chosen metric and the remainder spread over the others, rather
    than a hard one-hot: the three rates are only moderately correlated
    (Spearman 0.32-0.46 per EDA), so a pure one-hot would happily pick a script
    that is terrible on the other two.
    """
    if metric not in metric_names:
        # shared/schemas.py Metric was aligned with config engagement.targets
        # (likes / comments / shares) on 2026-10-18. This guard catches the two
        # drifting apart again instead of silently returning a wrong weighting.
        raise ValueError(
            f"optimize_for={metric!r} is not a metric this scorer predicts "
            f"({metric_names}). shared/schemas.py Metric and config "
            f"engagement.targets must match; see docs/decisions.md 2026-10-18."
        )
    rest = (1.0 - focus) / max(len(metric_names) - 1, 1)
    return {m: (focus if m == metric else rest) for m in metric_names}


# ---- 4. CLI -----------------------------------------------------------------
DEMO_SCRIPT = {
    "hook": {"text": "POV: your skin after one week", "start_s": 0, "end_s": 3},
    "scenes": [
        {"id": 1, "start_s": 3, "end_s": 14, "shot": "close up of applying serum",
         "voiceover": "wait for it, this is the part nobody tells you about vitamin c",
         "on_screen_text": "day 1 vs day 7"},
        {"id": 2, "start_s": 14, "end_s": 26, "shot": "mirror selfie",
         "voiceover": "apply it before moisturiser, not after",
         "on_screen_text": "order matters"},
    ],
    "cta": {"text": "Comment GLOW for the link", "start_s": 26, "end_s": 30},
    "estimated_duration_s": 30,
    "hashtags": ["#skincare", "#glowup"],
}


def main():
    ap = argparse.ArgumentParser(description="Score a Script with the M2.9 scorer")
    ap.add_argument("--model", default=None)
    ap.add_argument("--script", default=None, help="path to a Script JSON file")
    ap.add_argument("--demo", action="store_true", help="score the built-in example")
    ap.add_argument("--render-only", action="store_true",
                    help="print the rendered text without loading a model")
    ap.add_argument("--optimize-for", default=None,
                    help="shares | comments | likes (overrides default weights)")
    ap.add_argument("--exclude-cta", action="store_true",
                    help="leave script.cta out of the scored text")
    args = ap.parse_args()

    if args.demo:
        script = DEMO_SCRIPT
    elif args.script:
        script = read_json(args.script)
    else:
        script = json.load(sys.stdin)

    if args.render_only:
        print(render_script(script, exclude_cta=args.exclude_cta))
        return

    scorer = EngagementScorer.load(args.model)
    weights = (weights_for_metric(args.optimize_for, scorer.metric_names)
               if args.optimize_for else None)
    print(json.dumps(scorer.score_script(script, weights, args.exclude_cta), indent=2))


if __name__ == "__main__":
    main()
