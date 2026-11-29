"""
make_raw.py - a small synthetic raw table for the system tests.

Purpose: give the real preprocess and scorer containers something to train on, so the
         system tests run the app with a scorer that went through the same pipeline as
         the deployed one -- without downloading the TikTok dataset or any credentials.
Output:  data/raw/<version>/metadata.parquet (default version: ci), the same columns
         data_ingestion writes.
Run:     uv run python tests/system/make_raw.py [version]
         then preprocess and scorer with DATA_VERSION=<version> (see tests/system/README.md)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORDS = ["glow", "serum", "skin", "morning", "routine", "honest", "review", "price", "try",
         "this", "before", "after", "week", "results", "dull", "bright", "cheap", "worth",
         "students", "budget", "vitamin", "texture", "smell", "daily", "favorite", "hack",
         "secret", "nobody", "tells", "you", "watch", "until", "end", "best", "under", "dollars"]
N_CREATORS, VIDEOS_PER_CREATOR = 40, 5


def raw_row(vid: str, creator: str, rng: np.random.Generator) -> dict:
    views = int(rng.integers(10_000, 1_000_000))
    return {
        "video_id": vid, "web_url": f"https://example.com/{vid}", "creator": creator,
        "transcript": " ".join(rng.choice(WORDS, size=30)),
        "description": "a caption about " + str(rng.choice(WORDS)),
        "hashtags": json.dumps(["skincare"]), "sticker_text": json.dumps([]),
        "engagement_metrics": json.dumps({
            "play_count": views, "like_count": int(views * rng.uniform(0.01, 0.2)),
            "comment_count": int(views * rng.uniform(0.001, 0.01)),
            "share_count": int(views * rng.uniform(0.001, 0.02)),
            "collect_count": int(views * rng.uniform(0.001, 0.01))}),
        "date_posted": "2024-03-27 05:50:09+00:00",
        "language": json.dumps({"desc_language": "en", "original_audio_language": "en"}),
        "duration_ms": 30_000, "is_ai_generated": False, "is_ad": False,
    }


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "ci"
    rng = np.random.default_rng(7)
    rows = [raw_row(f"v{c}_{i}", f"creator{c}", rng)
            for c in range(N_CREATORS) for i in range(VIDEOS_PER_CREATOR)]
    out = Path("data") / "raw" / version
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "metadata.parquet")
    print(f"wrote {len(rows)} rows to {out / 'metadata.parquet'}")


if __name__ == "__main__":
    main()
