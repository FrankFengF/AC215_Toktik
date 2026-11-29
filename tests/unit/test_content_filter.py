"""
Unit tests for shared/content_filter.py and its use in brief_builder (screen_content).

Scope: blocking categories are caught (including simple obfuscation), harmless words
that contain a term are NOT caught, count-only categories never block, personal data
is masked, and brief_builder skips and masks the right rows.
Run: uv run pytest tests/unit/test_content_filter.py -q
"""

import pandas as pd
import pytest

from brief_builder.sampling import screen_content
from shared.config import load_config
from shared.content_filter import ContentFilter

TERMS = {"sexual": ["porn", "sex tape"], "self_harm": ["kill myself"],
         "profanity": ["shit", "asshole"]}
POLICY = {"block": ["sexual", "self_harm"], "count_only": ["profanity"],
          "redact": ["email", "phone", "url", "handle"]}


@pytest.fixture
def cf():
    return ContentFilter(TERMS, POLICY)


# ---- 1. blocking ------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "free porn here", "PORN", "p0rn", "p.o.r.n", "poooorn", "porns",
    "their sex tape leaked", "sex-tape", "I want to kill myself",
])
def test_blocking_terms_are_caught(cf, text):
    assert cf.blocked(text)


@pytest.mark.parametrize("text", [
    "this serum is a game changer", "pornographic",   # whole words only, no free suffixes
    "classic assessment", "Sussex", "kill the lights myself",
    "", None,
])
def test_harmless_text_passes(cf, text):
    assert cf.blocked(text) == []


def test_count_only_category_is_reported_but_never_blocks(cf):
    text = "this is the shit, honestly"
    assert cf.categories(text) == ["profanity"]
    assert cf.blocked(text) == []


def test_disabled_filter_does_nothing():
    off = ContentFilter(TERMS, {**POLICY, "enabled": False})
    assert off.blocked("porn") == []
    assert off.redact("mail me at a@b.com") == ("mail me at a@b.com", {})


def test_unknown_category_in_policy_is_an_error():
    with pytest.raises(ValueError, match="no term list"):
        ContentFilter(TERMS, {"block": ["sexual", "gambling"]})


# ---- 2. personal data ---------------------------------------------------------
def test_personal_data_is_masked(cf):
    text = ("email jane.doe+tt@gmail.com or call (617) 555-0123, "
            "shop at www.glowshop.com or glow.shop, follow @glow_official")
    out, counts = cf.redact(text)
    assert "jane.doe" not in out and "555-0123" not in out and "@glow_official" not in out
    assert "[EMAIL]" in out and "[PHONE]" in out and "[URL]" in out and "[HANDLE]" in out
    assert counts == {"email": 1, "url": 2, "phone": 1, "handle": 1}


def test_text_without_personal_data_is_unchanged(cf):
    text = "two drops every morning, 30 seconds, 4 steps"
    assert cf.redact(text) == (text, {})


# ---- 3. the shipped term lists and config ---------------------------------------
def test_shipped_terms_and_repo_config_load():
    real = ContentFilter.from_config(load_config())
    assert real.enabled
    assert set(real.block) == {"sexual", "hate", "extremism", "self_harm", "hard_drugs"}
    assert real.blocked("watch my onlyfans") == ["sexual"]
    # everyday beauty / marketing language must not be blocked
    for text in ["nude lipstick shade", "this serum kills acne", "flame retardant fabric",
                 "spicy noodles", "add the spices", "spicing it up",   # not "spic" + suffix
                 "raccoon video", "the method that works"]:
        assert real.blocked(text) == [], text



def test_api_scope_blocks_swearing_and_suggestive_terms():
    # api_service is stricter than the data pipeline: a brand script must not swear
    api = ContentFilter.from_config(load_config(), scope="api")
    assert set(api.blocked("it's not just sex, it's fucking hell")) == {"suggestive", "profanity"}
    assert api.blocked("#sexgoals #intensecouple") == ["suggestive"]
    assert api.blocked("damn good coffee") == ["profanity"]
    assert api.count_only == []
    # whole words only, and the pipeline's harmless cases stay harmless
    for text in ["unisex hoodie", "Sussex tea", "Essex", "nude lipstick shade",
                 "this serum kills acne", "cocktail hour", "scrapbook ideas"]:
        assert api.blocked(text) == [], text


def test_api_scope_leaves_the_data_pipeline_policy_unchanged():
    base = ContentFilter.from_config(load_config())
    assert base.blocked("fucking hell") == [] and base.categories("fucking hell") == ["profanity"]
    assert base.categories("#sexgoals") == []  # the API-only list is not loaded here


def test_api_scope_without_a_config_falls_back_to_the_strict_defaults():
    assert ContentFilter.from_config(None, scope="api").blocked("this is shit") == ["profanity"]

# ---- 4. brief_builder: screen before sampling -------------------------------------
def test_screen_content_skips_blocked_rows_and_masks_the_rest(cf):
    df = pd.DataFrame({
        "video_id": ["ok", "bad", "pii", "swear"],
        "split": ["train", "train", "val", "test"],
        "description": ["my routine", "link to my p0rn", "dm @glowco", "lol"],
        "hashtags": ["#skincare", "#fyp", "#ad", "#fyp"],
        "transcript": ["two drops every morning", "hello there",
                       "email me at a@b.com for the code", "this is the shit"],
    })
    out, skipped, info = screen_content(df, cf)
    assert list(out["video_id"]) == ["ok", "pii", "swear"]
    assert skipped == [{"video_id": "bad", "split": "train", "categories": ["sexual"]}]
    pii = out.set_index("video_id").loc["pii"]
    assert pii["transcript"] == "email me at [EMAIL] for the code"
    assert pii["description"] == "dm [HANDLE]"
    assert info["skipped_by_category"] == {"sexual": 1}
    assert info["kept_with_count_only"] == {"profanity": 1}
    assert info["redacted"] == {"handle": 1, "email": 1}


def test_screen_content_checks_hashtags_but_does_not_mask_them(cf):
    df = pd.DataFrame({"video_id": ["h"], "split": ["train"], "description": ["x"],
                       "hashtags": ["#porn"], "transcript": ["two drops"]})
    out, skipped, _ = screen_content(df, cf)
    assert out.empty and skipped[0]["categories"] == ["sexual"]
