// Five sample history entries shown the first time History is opened (until cleared).
// Generated once from the mock generator (MODEL_MODE=mock) and the v1 scorer, so their
// shape and scores are real API output; they are marked `sample: true` in the UI.
import type { HistoryEntry } from "./history";

export const SAMPLE_HISTORY: HistoryEntry[] = [
  {
    "id": "sample-1",
    "created_at": "2026-10-18T21:40:00Z",
    "sample": true,
    "brief": {
      "product": "Glow serum",
      "product_details": "Vitamin C serum for dull skin. Lightweight, no sticky finish. Under $25.",
      "target_audience": "college students, 18-24",
      "tone": "playful",
      "tone_custom": null,
      "length_s": 15,
      "optimize_for": "shares"
    },
    "response": {
      "variants": [
        {
          "id": "A",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Okay but why is nobody talking about Glow serum?"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 7.5,
                "id": 1,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Vitamin C serum for dull skin.",
                "on_screen_text": "Glow serum · 1/2"
              },
              {
                "start_s": 7.5,
                "end_s": 12.0,
                "id": 2,
                "shot": "Quick before / after split screen",
                "voiceover": "Lightweight, no sticky finish.",
                "on_screen_text": "Glow serum · 2/2"
              }
            ],
            "cta": {
              "start_s": 12.0,
              "end_s": 15.0,
              "text": "Send this to someone who needs Glow serum"
            },
            "estimated_duration_s": 15.0,
            "hashtags": [
              "#glowserum",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.8365,
            "percentiles": {
              "likes": 0.3407,
              "comments": 0.7462,
              "shares": 0.9098
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.09999999999999998,
              "shares": 0.8
            }
          }
        },
        {
          "id": "B",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "POV: you just found Glow serum"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 7.5,
                "id": 1,
                "shot": "Close-up of Glow serum in hand",
                "voiceover": "Okay, hear me out.",
                "on_screen_text": "Glow serum · 1/2"
              },
              {
                "start_s": 7.5,
                "end_s": 12.0,
                "id": 2,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Vitamin C serum for dull skin.",
                "on_screen_text": "Glow serum · 2/2"
              }
            ],
            "cta": {
              "start_s": 12.0,
              "end_s": 15.0,
              "text": "Send this to someone who needs Glow serum"
            },
            "estimated_duration_s": 15.0,
            "hashtags": [
              "#glowserum",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.8318,
            "percentiles": {
              "likes": 0.7983,
              "comments": 0.5671,
              "shares": 0.8691
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.09999999999999998,
              "shares": 0.8
            }
          }
        },
        {
          "id": "C",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Me before vs. after Glow serum"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 7.5,
                "id": 1,
                "shot": "Quick before / after split screen",
                "voiceover": "Lightweight, no sticky finish.",
                "on_screen_text": "Glow serum · 1/2"
              },
              {
                "start_s": 7.5,
                "end_s": 12.0,
                "id": 2,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Under $25.",
                "on_screen_text": "Glow serum · 2/2"
              }
            ],
            "cta": {
              "start_s": 12.0,
              "end_s": 15.0,
              "text": "Send this to someone who needs Glow serum"
            },
            "estimated_duration_s": 15.0,
            "hashtags": [
              "#glowserum",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.7628,
            "percentiles": {
              "likes": 0.4352,
              "comments": 0.4904,
              "shares": 0.8378
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.09999999999999998,
              "shares": 0.8
            }
          }
        }
      ],
      "model": "mock",
      "scorer": "v1",
      "latency_ms": 12
    }
  },
  {
    "id": "sample-2",
    "created_at": "2026-10-18T15:12:00Z",
    "sample": true,
    "brief": {
      "product": "Trailhead protein bar",
      "product_details": "20g plant protein, no added sugar. Fits in a jacket pocket. Tastes like peanut butter cookies.",
      "target_audience": "weekend hikers, 25-35",
      "tone": "informative",
      "tone_custom": null,
      "length_s": 30,
      "optimize_for": "comments"
    },
    "response": {
      "variants": [
        {
          "id": "A",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "3 things to know about Trailhead protein bar"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 10.7,
                "id": 1,
                "shot": "Close-up of Trailhead protein bar in hand",
                "voiceover": "Here's what you need to know.",
                "on_screen_text": "Trailhead protein bar · 1/3"
              },
              {
                "start_s": 10.7,
                "end_s": 18.3,
                "id": 2,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "20g plant protein, no added sugar.",
                "on_screen_text": "Trailhead protein bar · 2/3"
              },
              {
                "start_s": 18.3,
                "end_s": 26.0,
                "id": 3,
                "shot": "Quick before / after split screen",
                "voiceover": "Fits in a jacket pocket.",
                "on_screen_text": "Trailhead protein bar · 3/3"
              }
            ],
            "cta": {
              "start_s": 26.0,
              "end_s": 30.0,
              "text": "Comment 'TRAILHEAD' and we'll send the link"
            },
            "estimated_duration_s": 30.0,
            "hashtags": [
              "#trailheadproteinbar",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.6253,
            "percentiles": {
              "likes": 0.5344,
              "comments": 0.6136,
              "shares": 0.81
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.8,
              "shares": 0.09999999999999998
            }
          }
        },
        {
          "id": "B",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Trailhead protein bar, explained in 30 seconds"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 10.7,
                "id": 1,
                "shot": "Quick before / after split screen",
                "voiceover": "Fits in a jacket pocket.",
                "on_screen_text": "Trailhead protein bar · 1/3"
              },
              {
                "start_s": 10.7,
                "end_s": 18.3,
                "id": 2,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Tastes like peanut butter cookies.",
                "on_screen_text": "Trailhead protein bar · 2/3"
              },
              {
                "start_s": 18.3,
                "end_s": 26.0,
                "id": 3,
                "shot": "Close-up of Trailhead protein bar in hand",
                "voiceover": "Here's what you need to know.",
                "on_screen_text": "Trailhead protein bar · 3/3"
              }
            ],
            "cta": {
              "start_s": 26.0,
              "end_s": 30.0,
              "text": "Comment 'TRAILHEAD' and we'll send the link"
            },
            "estimated_duration_s": 30.0,
            "hashtags": [
              "#trailheadproteinbar",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.4849,
            "percentiles": {
              "likes": 0.4191,
              "comments": 0.4871,
              "shares": 0.5333
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.8,
              "shares": 0.09999999999999998
            }
          }
        },
        {
          "id": "C",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Here's how Trailhead protein bar actually works"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 10.7,
                "id": 1,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "20g plant protein, no added sugar.",
                "on_screen_text": "Trailhead protein bar · 1/3"
              },
              {
                "start_s": 10.7,
                "end_s": 18.3,
                "id": 2,
                "shot": "Quick before / after split screen",
                "voiceover": "Fits in a jacket pocket.",
                "on_screen_text": "Trailhead protein bar · 2/3"
              },
              {
                "start_s": 18.3,
                "end_s": 26.0,
                "id": 3,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Tastes like peanut butter cookies.",
                "on_screen_text": "Trailhead protein bar · 3/3"
              }
            ],
            "cta": {
              "start_s": 26.0,
              "end_s": 30.0,
              "text": "Comment 'TRAILHEAD' and we'll send the link"
            },
            "estimated_duration_s": 30.0,
            "hashtags": [
              "#trailheadproteinbar",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.3759,
            "percentiles": {
              "likes": 0.3707,
              "comments": 0.3521,
              "shares": 0.5715
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.8,
              "shares": 0.09999999999999998
            }
          }
        }
      ],
      "model": "mock",
      "scorer": "v1",
      "latency_ms": 12
    }
  },
  {
    "id": "sample-3",
    "created_at": "2026-10-17T19:05:00Z",
    "sample": true,
    "brief": {
      "product": "PawPal GPS collar",
      "product_details": "Live location for your dog. 7-day battery. Waterproof, so swims are fine.",
      "target_audience": "new dog owners",
      "tone": "emotional",
      "tone_custom": null,
      "length_s": 30,
      "optimize_for": "shares"
    },
    "response": {
      "variants": [
        {
          "id": "A",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "If you're new dog owners, this one's for you"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 10.7,
                "id": 1,
                "shot": "Close-up of PawPal GPS collar in hand",
                "voiceover": "This one actually matters to me.",
                "on_screen_text": "PawPal GPS collar · 1/3"
              },
              {
                "start_s": 10.7,
                "end_s": 18.3,
                "id": 2,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Live location for your dog.",
                "on_screen_text": "PawPal GPS collar · 2/3"
              },
              {
                "start_s": 18.3,
                "end_s": 26.0,
                "id": 3,
                "shot": "Quick before / after split screen",
                "voiceover": "7-day battery.",
                "on_screen_text": "PawPal GPS collar · 3/3"
              }
            ],
            "cta": {
              "start_s": 26.0,
              "end_s": 30.0,
              "text": "Send this to someone who needs PawPal GPS collar"
            },
            "estimated_duration_s": 30.0,
            "hashtags": [
              "#pawpalgpscollar",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.7892,
            "percentiles": {
              "likes": 0.3495,
              "comments": 0.8501,
              "shares": 0.8366
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.09999999999999998,
              "shares": 0.8
            }
          }
        },
        {
          "id": "B",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "I didn't expect PawPal GPS collar to matter this much"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 10.7,
                "id": 1,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Live location for your dog.",
                "on_screen_text": "PawPal GPS collar · 1/3"
              },
              {
                "start_s": 10.7,
                "end_s": 18.3,
                "id": 2,
                "shot": "Quick before / after split screen",
                "voiceover": "7-day battery.",
                "on_screen_text": "PawPal GPS collar · 2/3"
              },
              {
                "start_s": 18.3,
                "end_s": 26.0,
                "id": 3,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Waterproof, so swims are fine.",
                "on_screen_text": "PawPal GPS collar · 3/3"
              }
            ],
            "cta": {
              "start_s": 26.0,
              "end_s": 30.0,
              "text": "Send this to someone who needs PawPal GPS collar"
            },
            "estimated_duration_s": 30.0,
            "hashtags": [
              "#pawpalgpscollar",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.7297,
            "percentiles": {
              "likes": 0.251,
              "comments": 0.6298,
              "shares": 0.8021
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.09999999999999998,
              "shares": 0.8
            }
          }
        },
        {
          "id": "C",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "The little thing that made my week: PawPal GPS collar"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 10.7,
                "id": 1,
                "shot": "Quick before / after split screen",
                "voiceover": "7-day battery.",
                "on_screen_text": "PawPal GPS collar · 1/3"
              },
              {
                "start_s": 10.7,
                "end_s": 18.3,
                "id": 2,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Waterproof, so swims are fine.",
                "on_screen_text": "PawPal GPS collar · 2/3"
              },
              {
                "start_s": 18.3,
                "end_s": 26.0,
                "id": 3,
                "shot": "Close-up of PawPal GPS collar in hand",
                "voiceover": "This one actually matters to me.",
                "on_screen_text": "PawPal GPS collar · 3/3"
              }
            ],
            "cta": {
              "start_s": 26.0,
              "end_s": 30.0,
              "text": "Send this to someone who needs PawPal GPS collar"
            },
            "estimated_duration_s": 30.0,
            "hashtags": [
              "#pawpalgpscollar",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.6737,
            "percentiles": {
              "likes": 0.1842,
              "comments": 0.7183,
              "shares": 0.7293
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.09999999999999998,
              "shares": 0.8
            }
          }
        }
      ],
      "model": "mock",
      "scorer": "v1",
      "latency_ms": 12
    }
  },
  {
    "id": "sample-4",
    "created_at": "2026-10-16T11:30:00Z",
    "sample": true,
    "brief": {
      "product": "Lumo desk lamp",
      "product_details": "Adjustable warm light. USB-C charging. Folds flat into a bag.",
      "target_audience": "remote workers",
      "tone": "bold",
      "tone_custom": null,
      "length_s": 60,
      "optimize_for": "likes"
    },
    "response": {
      "variants": [
        {
          "id": "A",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Stop scrolling. You need Lumo desk lamp."
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 15.8,
                "id": 1,
                "shot": "Close-up of Lumo desk lamp in hand",
                "voiceover": "I'll say it: this changes everything.",
                "on_screen_text": "Lumo desk lamp · 1/4"
              },
              {
                "start_s": 15.8,
                "end_s": 28.5,
                "id": 2,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Adjustable warm light.",
                "on_screen_text": "Lumo desk lamp · 2/4"
              },
              {
                "start_s": 28.5,
                "end_s": 41.2,
                "id": 3,
                "shot": "Quick before / after split screen",
                "voiceover": "USB-C charging.",
                "on_screen_text": "Lumo desk lamp · 3/4"
              },
              {
                "start_s": 41.2,
                "end_s": 54.0,
                "id": 4,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Folds flat into a bag.",
                "on_screen_text": "Lumo desk lamp · 4/4"
              }
            ],
            "cta": {
              "start_s": 54.0,
              "end_s": 60.0,
              "text": "Double-tap if you'd try Lumo desk lamp"
            },
            "estimated_duration_s": 60.0,
            "hashtags": [
              "#lumodesklamp",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.3892,
            "percentiles": {
              "likes": 0.3209,
              "comments": 0.8371,
              "shares": 0.4875
            },
            "weights": {
              "likes": 0.8,
              "comments": 0.09999999999999998,
              "shares": 0.09999999999999998
            }
          }
        },
        {
          "id": "B",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Unpopular opinion: Lumo desk lamp is worth it"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 15.8,
                "id": 1,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Adjustable warm light.",
                "on_screen_text": "Lumo desk lamp · 1/4"
              },
              {
                "start_s": 15.8,
                "end_s": 28.5,
                "id": 2,
                "shot": "Quick before / after split screen",
                "voiceover": "USB-C charging.",
                "on_screen_text": "Lumo desk lamp · 2/4"
              },
              {
                "start_s": 28.5,
                "end_s": 41.2,
                "id": 3,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Folds flat into a bag.",
                "on_screen_text": "Lumo desk lamp · 3/4"
              },
              {
                "start_s": 41.2,
                "end_s": 54.0,
                "id": 4,
                "shot": "Close-up of Lumo desk lamp in hand",
                "voiceover": "I'll say it: this changes everything.",
                "on_screen_text": "Lumo desk lamp · 4/4"
              }
            ],
            "cta": {
              "start_s": 54.0,
              "end_s": 60.0,
              "text": "Double-tap if you'd try Lumo desk lamp"
            },
            "estimated_duration_s": 60.0,
            "hashtags": [
              "#lumodesklamp",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.2972,
            "percentiles": {
              "likes": 0.24,
              "comments": 0.7194,
              "shares": 0.3329
            },
            "weights": {
              "likes": 0.8,
              "comments": 0.09999999999999998,
              "shares": 0.09999999999999998
            }
          }
        },
        {
          "id": "C",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Lumo desk lamp is the only one I'd recommend"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 15.8,
                "id": 1,
                "shot": "Quick before / after split screen",
                "voiceover": "USB-C charging.",
                "on_screen_text": "Lumo desk lamp · 1/4"
              },
              {
                "start_s": 15.8,
                "end_s": 28.5,
                "id": 2,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "Folds flat into a bag.",
                "on_screen_text": "Lumo desk lamp · 2/4"
              },
              {
                "start_s": 28.5,
                "end_s": 41.2,
                "id": 3,
                "shot": "Close-up of Lumo desk lamp in hand",
                "voiceover": "I'll say it: this changes everything.",
                "on_screen_text": "Lumo desk lamp · 3/4"
              },
              {
                "start_s": 41.2,
                "end_s": 54.0,
                "id": 4,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Adjustable warm light.",
                "on_screen_text": "Lumo desk lamp · 4/4"
              }
            ],
            "cta": {
              "start_s": 54.0,
              "end_s": 60.0,
              "text": "Double-tap if you'd try Lumo desk lamp"
            },
            "estimated_duration_s": 60.0,
            "hashtags": [
              "#lumodesklamp",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.2321,
            "percentiles": {
              "likes": 0.1729,
              "comments": 0.6717,
              "shares": 0.2663
            },
            "weights": {
              "likes": 0.8,
              "comments": 0.09999999999999998,
              "shares": 0.09999999999999998
            }
          }
        }
      ],
      "model": "mock",
      "scorer": "v1",
      "latency_ms": 12
    }
  },
  {
    "id": "sample-5",
    "created_at": "2026-10-15T09:20:00Z",
    "sample": true,
    "brief": {
      "product": "BrewBuddy cold brew kit",
      "product_details": "Makes 1L overnight. Reusable filter. $19.",
      "target_audience": "coffee lovers on a budget",
      "tone": "custom",
      "tone_custom": "deadpan and dry",
      "length_s": 15,
      "optimize_for": "comments"
    },
    "response": {
      "variants": [
        {
          "id": "A",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Stop scrolling if you're coffee lovers on a budget"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 7.5,
                "id": 1,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Makes 1L overnight.",
                "on_screen_text": "BrewBuddy cold brew kit · 1/2"
              },
              {
                "start_s": 7.5,
                "end_s": 12.0,
                "id": 2,
                "shot": "Quick before / after split screen",
                "voiceover": "Reusable filter.",
                "on_screen_text": "BrewBuddy cold brew kit · 2/2"
              }
            ],
            "cta": {
              "start_s": 12.0,
              "end_s": 15.0,
              "text": "Comment 'BREWBUDDY' and we'll send the link"
            },
            "estimated_duration_s": 15.0,
            "hashtags": [
              "#brewbuddycoldbrewkit",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.7257,
            "percentiles": {
              "likes": 0.4649,
              "comments": 0.7719,
              "shares": 0.6162
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.8,
              "shares": 0.09999999999999998
            }
          }
        },
        {
          "id": "B",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "Nobody talks about this BrewBuddy cold brew kit trick"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 7.5,
                "id": 1,
                "shot": "Quick before / after split screen",
                "voiceover": "Reusable filter.",
                "on_screen_text": "BrewBuddy cold brew kit · 1/2"
              },
              {
                "start_s": 7.5,
                "end_s": 12.0,
                "id": 2,
                "shot": "Product in use, handheld follow shot",
                "voiceover": "$19.",
                "on_screen_text": "BrewBuddy cold brew kit · 2/2"
              }
            ],
            "cta": {
              "start_s": 12.0,
              "end_s": 15.0,
              "text": "Comment 'BREWBUDDY' and we'll send the link"
            },
            "estimated_duration_s": 15.0,
            "hashtags": [
              "#brewbuddycoldbrewkit",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.5245,
            "percentiles": {
              "likes": 0.6121,
              "comments": 0.5017,
              "shares": 0.6194
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.8,
              "shares": 0.09999999999999998
            }
          }
        },
        {
          "id": "C",
          "script": {
            "hook": {
              "start_s": 0.0,
              "end_s": 3.0,
              "text": "POV: you just found BrewBuddy cold brew kit"
            },
            "scenes": [
              {
                "start_s": 3.0,
                "end_s": 7.5,
                "id": 1,
                "shot": "Close-up of BrewBuddy cold brew kit in hand",
                "voiceover": "deadpan and dry",
                "on_screen_text": "BrewBuddy cold brew kit · 1/2"
              },
              {
                "start_s": 7.5,
                "end_s": 12.0,
                "id": 2,
                "shot": "Creator talking to camera, natural light",
                "voiceover": "Makes 1L overnight.",
                "on_screen_text": "BrewBuddy cold brew kit · 2/2"
              }
            ],
            "cta": {
              "start_s": 12.0,
              "end_s": 15.0,
              "text": "Comment 'BREWBUDDY' and we'll send the link"
            },
            "estimated_duration_s": 15.0,
            "hashtags": [
              "#brewbuddycoldbrewkit",
              "#fyp"
            ]
          },
          "score": {
            "score": 0.3161,
            "percentiles": {
              "likes": 0.6293,
              "comments": 0.2666,
              "shares": 0.3986
            },
            "weights": {
              "likes": 0.09999999999999998,
              "comments": 0.8,
              "shares": 0.09999999999999998
            }
          }
        }
      ],
      "model": "mock",
      "scorer": "v1",
      "latency_ms": 12
    }
  }
];
