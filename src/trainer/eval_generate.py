"""
eval_generate.py -- generate one script per eval brief and measure format, length, diversity.

Purpose : The generation half of docs/ms4/dpo_plan.md section 6 (the zero-shot / SFT / SFT + DPO
          table). For each of the first --n rows of eval_briefs/test.jsonl (file order; the file
          is seeded by preference_builder) one script is generated with one of three backends:
            hf      transformers generate, batched, UNCONSTRAINED (the model alone);
            vllm    guided JSON decoding with shared.schemas.script_generation_schema();
            ollama  POST /api/chat exactly as api_service/model_client.py sends it: the same
                    schema as `format`, think: false, options temperature / seed / num_predict
                    (+ num_thread when given), stream false. One request per brief, NO retry,
                    so the valid rate is the per-request rate (api_service retries once).
          All three render the prompt with prompt v2 (shared.prompt_template; --prompt v1 = the
          zero-shot service's api_service/prompt.py, to measure the zero-shot row exactly as served
          today) and the chat template with enable_thinking=False; temperature and max tokens default to config `baseline`
          (what api_service sends); top_p / top_k stay the backend's defaults, as in api_service.
          Seeds: hf seeds torch once (batched sampling), vllm and ollama use seed + i per brief.
          Then: the format checks of trainer/eval_stats.py, distinct-1/2 of the spoken text,
          output length (tokens, spoken words), decode speed (ollama: eval_count /
          eval_duration; prompt_eval_count recorded for the template-parity check against
          --tokenizer), and with --scorer the scorer composite with and without the CTA text.
          Captions: prompt v2 asks for on_screen_text "", and it is kept exactly as generated
          (captions_empty_rate measures obedience); api_service would copy the voiceover into it
          only AFTER scoring, so the score is computed on the script as generated. The
          "no CTA" score blanks cta.text before scorer.score.render_script, so a gain that is
          only CTA wording shows up as a gap between the two.
Inputs  : --briefs eval_briefs/test.jsonl (local or gs://); --model (merged dir or HF id) for
          hf / vllm, --ollama-tag for ollama; optional --scorer model.joblib (needs the scorer's
          deps: scikit-learn, and torch + transformers for the MiniLM block).
Outputs : <out>/generations.jsonl (one row per brief), <out>/report.json.
Run     : PYTHONPATH=src python -m trainer.eval_generate --backend vllm --model runs/sft/merged \
              --briefs prefs/v1/eval_briefs/test.jsonl --scorer scorer/v1-vertex/model.joblib \
              --out runs/sft/eval_gen
          PYTHONPATH=src python -m trainer.eval_generate --backend ollama \
              --ollama-tag qwen3.5:2b-q4_K_M --briefs ... --tokenizer Qwen/Qwen3.5-2B --out ...
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from shared.config import load_config
from shared.io_utils import read_jsonl, write_json, write_jsonl
from shared.prompt_template import render_messages
from shared.schemas import script_generation_schema
from shared.train_format import parse_script
from trainer.eval_stats import (
    aggregate_format,
    diversity,
    format_metrics,
    hook_caps_from_config,
    report_header,
    spoken_text,
)

BACKENDS = ("hf", "vllm", "ollama")
OLLAMA_KEEP_ALIVE = "30m"   # api_service/model_client.py KEEP_ALIVE (local mode)


# =============================================================================
# 1. Ollama: the request api_service sends, and its reply (pure, unit-tested)
# =============================================================================
def ollama_chat_body(model: str, messages: list[dict], seed: int, temperature: float,
                     max_tokens: int, num_thread: int | None = None,
                     keep_alive: str | None = OLLAMA_KEEP_ALIVE) -> dict:
    """The /api/chat body of api_service.model_client._ollama_chat, key for key."""
    options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens}
    if num_thread:
        options["num_thread"] = num_thread
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "format": script_generation_schema(),
        "options": options,
    }
    if keep_alive:
        body["keep_alive"] = keep_alive
    return body


def parse_ollama_reply(reply: dict) -> dict:
    """Text, token counts and decode speed from a non-streaming /api/chat reply."""
    out_tok = reply.get("eval_count")
    decode_ns = reply.get("eval_duration")
    decode_s = decode_ns / 1e9 if decode_ns else None
    return {
        "text": (reply.get("message") or {}).get("content", ""),
        "output_tokens": out_tok,
        "prompt_tokens": reply.get("prompt_eval_count"),
        "decode_s": decode_s,
        "tok_per_s": (out_tok / decode_s) if out_tok and decode_s else None,
        "total_s": reply["total_duration"] / 1e9 if reply.get("total_duration") else None,
        "finish_reason": reply.get("done_reason"),
    }


def ollama_error_row(code: int, message: str) -> dict:
    """A generation row for a request Ollama refused: empty text (so it counts as invalid)."""
    return {"text": "", "output_tokens": None, "prompt_tokens": None, "decode_s": None,
            "tok_per_s": None, "total_s": None, "finish_reason": f"error {code}",
            "ollama_error": message}


def _http(url: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.load(res)


def ollama_model_info(url: str, tag: str) -> dict:
    """Digest of the tag and its Modelfile parameters (sampling defaults), best effort."""
    info: dict = {"tag": tag, "digest": None, "parameters": None}
    try:
        for m in _http(f"{url}/api/tags").get("models", []):
            if m.get("name") in (tag, f"{tag}:latest"):
                info["digest"] = m.get("digest")
        info["parameters"] = _http(f"{url}/api/show", {"model": tag}).get("parameters")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass
    return info


def generate_ollama(prompts: list[list[dict]], args) -> list[dict]:
    url = args.ollama_url.rstrip("/")
    out = []
    for i, messages in enumerate(prompts):
        body = ollama_chat_body(args.ollama_tag, messages, args.seed + i, args.temperature,
                                args.max_new_tokens, args.num_thread)
        try:
            reply = _http(f"{url}/api/chat", body, args.timeout)
        except urllib.error.HTTPError as e:
            # A per-brief failure (e.g. "token repeat limit reached" on a degenerate model) is
            # a result, not a crash: record it as an invalid generation and go on.
            msg = e.read().decode(errors="replace")[:200]
            out.append({**ollama_error_row(e.code, msg), "seed": args.seed + i})
            print(f"  {i + 1}/{len(prompts)} Ollama error {e.code}: {msg}", flush=True)
            continue
        except (urllib.error.URLError, TimeoutError) as e:
            raise SystemExit(f"cannot reach Ollama at {url} ({e}); is `ollama serve` up?") from e
        out.append({**parse_ollama_reply(reply), "seed": args.seed + i})
        print(f"  {i + 1}/{len(prompts)} {out[-1]['output_tokens']} tokens "
              f"{(out[-1]['tok_per_s'] or 0):.1f} tok/s", flush=True)
    return out


# =============================================================================
# 2. hf / vllm (torch, transformers, vllm imported lazily)
# =============================================================================
def generate_hf(prompts: list[list[dict]], args) -> list[dict]:
    import torch

    from trainer.common import eot_id
    from trainer.eval_pairs import (
        default_revision,
        load_model,
        load_tokenizer,
        render_prompt,
        seed_everything,
    )

    revision = default_revision(args.model, args.revision)
    tok = load_tokenizer(args.model, revision)
    tok.padding_side = "left"   # generation continues from the right edge
    model = load_model(args.model, revision, args.device, args.dtype)
    gen_cfg = model.generation_config
    eos = gen_cfg.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    # A merged checkpoint's config may name only <|endoftext|> as EOS; the assistant turn ends
    # with <|im_end|> (what SFT trains and Ollama stops on), so always stop there too.
    eos_ids.add(eot_id(tok))
    seed_everything(args.seed)
    kwargs = {"max_new_tokens": args.max_new_tokens, "do_sample": args.temperature > 0,
              "pad_token_id": tok.pad_token_id, "eos_token_id": sorted(eos_ids)}
    if args.temperature > 0:
        kwargs["temperature"] = args.temperature
    if args.top_p is not None:
        kwargs["top_p"] = args.top_p
    if args.top_k is not None:
        kwargs["top_k"] = args.top_k
    texts = [render_prompt(tok, m) for m in prompts]
    out: list[dict] = []
    for b in range(0, len(texts), args.batch_size):
        batch = texts[b:b + args.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**enc, **kwargs)
        dt = time.perf_counter() - t0
        new = gen[:, enc["input_ids"].shape[1]:].cpu().tolist()
        for row, ids in enumerate(new):
            stop = next((j for j, t in enumerate(ids) if t in eos_ids), None)
            n_out = (stop + 1) if stop is not None else len(ids)
            out.append({
                "text": tok.decode(ids[:n_out], skip_special_tokens=True),
                "output_tokens": n_out,
                "prompt_tokens": int(enc["attention_mask"][row].sum()),
                "decode_s": None, "tok_per_s": None, "batch_s": dt,
                "finish_reason": "stop" if stop is not None else "length",
                "seed": args.seed,
            })
        print(f"  {len(out)}/{len(texts)} ({dt:.1f} s for the batch)", flush=True)
    sampling = {"top_p": getattr(gen_cfg, "top_p", None), "top_k": getattr(gen_cfg, "top_k", None)}
    args.backend_sampling_defaults = sampling
    return out


def _structured_json(schema: dict) -> dict:
    """SamplingParams kwargs for guided JSON across vLLM versions."""
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return {"guided_decoding": GuidedDecodingParams(json=schema)}


def generate_vllm(prompts: list[list[dict]], args) -> list[dict]:
    from vllm import LLM, SamplingParams

    from trainer.common import eot_id
    from trainer.eval_pairs import default_revision

    revision = default_revision(args.model, args.revision)
    llm = LLM(model=args.model, revision=revision, seed=args.seed,
              max_model_len=args.max_model_len, dtype=args.dtype or "auto")
    guided = _structured_json(script_generation_schema())
    extra = {k: v for k, v in (("top_p", args.top_p), ("top_k", args.top_k)) if v is not None}
    stop_ids = [eot_id(llm.get_tokenizer())]   # see generate_hf: always stop on <|im_end|>
    params = [SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens,
                             seed=args.seed + i, stop_token_ids=stop_ids, **extra, **guided)
              for i in range(len(prompts))]
    t0 = time.perf_counter()
    results = llm.chat(prompts, params, chat_template_kwargs={"enable_thinking": False})
    dt = time.perf_counter() - t0
    out = []
    for i, r in enumerate(results):
        o = r.outputs[0]
        out.append({"text": o.text, "output_tokens": len(o.token_ids),
                    "prompt_tokens": len(r.prompt_token_ids or []),
                    "decode_s": None, "tok_per_s": None, "batch_s": dt,
                    "finish_reason": o.finish_reason, "seed": args.seed + i})
    return out


# =============================================================================
# 3. Scorer (optional; its own deps, imported lazily)
# =============================================================================
def blank_cta(script: dict) -> dict:
    """A copy of the script with cta.text emptied: render_script then leaves the CTA out."""
    out = copy.deepcopy(script)
    out["cta"]["text"] = ""
    return out


def score_scripts(scorer, scripts: list[dict]) -> dict:
    """Composite (scorer default weights) with and without the CTA text, one per script."""
    from scorer.score import render_script

    if not scripts:
        return {"score": [], "score_no_cta": []}
    full = scorer.score_texts([render_script(s) for s in scripts])
    no_cta = scorer.score_texts([render_script(blank_cta(s)) for s in scripts])
    return {"score": [float(x) for x in full], "score_no_cta": [float(x) for x in no_cta]}


def _describe(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=float)
    if not a.size:
        return {"n": 0, "mean": None, "median": None, "sd": None}
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0}


# =============================================================================
# 4. Rows and report (pure, unit-tested)
# =============================================================================
def build_rows(briefs: list[dict], gens: list[dict], hook_caps: dict) -> list[dict]:
    """One generations.jsonl row per brief: what was generated and every format check."""
    rows = []
    for i, (b, g) in enumerate(zip(briefs, gens, strict=True)):
        fm = format_metrics(g["text"], int(b["length_s"]), hook_caps, g.get("output_tokens"))
        parsed = parse_script(g["text"])
        script = parsed["script"].model_dump(mode="json") if "script" in parsed else None
        rows.append({
            "i": i, "video_id": b.get("video_id"), "creator": b.get("creator"),
            "length_s": int(b["length_s"]), **g, **fm, "script": script,
            "spoken_text": spoken_text(script) if script else None,
        })
    return rows


def speed_summary(rows: list[dict]) -> dict:
    tps = [r["tok_per_s"] for r in rows if r.get("tok_per_s")]
    out_tok = sum(r["output_tokens"] or 0 for r in rows if r.get("decode_s"))
    dec_s = sum(r["decode_s"] for r in rows if r.get("decode_s"))
    return {
        "mean_tok_per_s": float(np.mean(tps)) if tps else None,
        "median_tok_per_s": float(np.median(tps)) if tps else None,
        "pooled_tok_per_s": out_tok / dec_s if dec_s else None,
        "truncated_rate": float(np.mean([r.get("finish_reason") == "length" for r in rows]))
        if rows else None,
        "error_rate": float(np.mean([str(r.get("finish_reason")).startswith("error")
                                     for r in rows])) if rows else None,
    }


def template_parity(rows: list[dict], expected: list[int] | None) -> dict | None:
    """Backend prompt token counts vs the HF tokenizer's count of the same rendered prompt.

    Ollama may reuse a cached prompt prefix between requests and then report fewer
    prompt_eval_count tokens; a run where every row matches is the clean pass, a deficit on
    later rows only is the cache, an excess or a deficit on row 0 is a template difference.
    """
    if expected is None:
        return None
    got = [r.get("prompt_tokens") for r in rows]
    diffs = [g - e for g, e in zip(got, expected, strict=True) if g is not None]
    return {"n": len(diffs), "match_rate": float(np.mean([d == 0 for d in diffs])) if diffs
            else None, "first_row_diff": diffs[0] if diffs else None,
            "min_diff": min(diffs) if diffs else None, "max_diff": max(diffs) if diffs else None,
            "expected_first": expected[0] if expected else None}


def build_report(rows: list[dict], briefs: list[dict], scores: dict | None,
                 ref_scores: dict | None) -> dict:
    valid = [r for r in rows if r["schema_valid"]]
    refs = [json.loads(b["reference"]) for b in briefs if b.get("reference")]
    report = {
        "format": aggregate_format(rows, [r["length_s"] for r in rows]),
        "diversity": diversity([r["spoken_text"] for r in valid]),
        "diversity_reference": diversity([spoken_text(s) for s in refs]),
        "speed": speed_summary(rows),
        "prompt_matches_v2": sum(bool(b.get("prompt_matches_v2")) for b in briefs),
        "scorer": None,
    }
    if scores is not None:
        report["scorer"] = {
            "generated": {"score": _describe(scores["score"]),
                          "score_no_cta": _describe(scores["score_no_cta"])},
            "reference": ({"score": _describe(ref_scores["score"]),
                           "score_no_cta": _describe(ref_scores["score_no_cta"])}
                          if ref_scores else None),
            "note": "default scorer weights; scored as generated (on_screen_text as written, "
                    "captions are not filled from the voiceover); no_cta blanks cta.text",
        }
    return report


def load_briefs(path: str, n: int, prompt: str = "v2") -> list[dict]:
    """First n rows in file order. prompt v2: the row's own prompt (checked against prompt v2);
    v1: re-rendered with api_service/prompt.py, the prompt the zero-shot service sends."""
    rows = read_jsonl(path)[:n]
    for r in rows:
        v2 = render_messages(r["brief"])
        r["prompt_matches_v2"] = r.get("prompt") == v2
        r.setdefault("prompt", v2)
        r.setdefault("length_s", r["brief"]["length_s"])
        if prompt == "v1":
            from api_service.prompt import render_messages as render_v1
            from shared.schemas import Brief

            r["prompt"] = render_v1(Brief.model_validate(r["brief"]))
    return rows


def hf_prompt_tokens(tokenizer_path: str, prompts: list[list[dict]],
                     revision: str | None = None) -> list[int]:
    from trainer.eval_pairs import default_revision, load_tokenizer, render_prompt

    tok = load_tokenizer(tokenizer_path, default_revision(tokenizer_path, revision))
    return [len(tok(render_prompt(tok, m), add_special_tokens=False)["input_ids"])
            for m in prompts]


def build_parser(cfg: dict) -> argparse.ArgumentParser:
    """CLI; temperature and max tokens default to config `baseline`, as api_service sends."""
    base = cfg.get("baseline") or {}
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=BACKENDS, required=True)
    ap.add_argument("--model", default=None, help="merged HF dir or HF id (hf / vllm)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--ollama-tag", default=None)
    ap.add_argument("--ollama-url", default=os.getenv("OLLAMA_URL", "http://localhost:11434"))
    ap.add_argument("--num-thread", type=int, default=None, help="ollama options.num_thread")
    ap.add_argument("--timeout", type=float, default=600, help="seconds per ollama request")
    ap.add_argument("--briefs", required=True, help="eval_briefs/test.jsonl (local or gs://)")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--prompt", choices=("v2", "v1"), default="v2",
                    help="v1 = api_service/prompt.py (zero-shot as served today)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=float(base.get("temperature", 0.7)))
    ap.add_argument("--max-new-tokens", type=int, default=int(base.get("max_new_tokens", 1024)))
    ap.add_argument("--top-p", type=float, default=None, help="default: the backend's own")
    ap.add_argument("--top-k", type=int, default=None, help="default: the backend's own")
    ap.add_argument("--batch-size", type=int, default=8, help="hf only")
    ap.add_argument("--max-model-len", type=int, default=4096, help="vllm only")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer for the ollama template-parity check")
    ap.add_argument("--scorer", default=None, help="scorer model.joblib (local or gs://)")
    ap.add_argument("--out", required=True, help="output directory")
    return ap


def main(argv: list[str] | None = None) -> dict:
    cfg = load_config()
    ap = build_parser(cfg)
    args = ap.parse_args(argv)
    if args.backend == "ollama" and not args.ollama_tag:
        ap.error("--backend ollama needs --ollama-tag")
    if args.backend != "ollama" and not args.model:
        ap.error(f"--backend {args.backend} needs --model")

    from trainer.eval_pairs import model_identity, seed_everything

    seed_everything(args.seed)
    briefs = load_briefs(args.briefs, args.n, args.prompt)
    prompts = [b["prompt"] for b in briefs]
    args.backend_sampling_defaults = None
    model_info: dict = {}
    if args.backend == "ollama":
        model_info = ollama_model_info(args.ollama_url.rstrip("/"), args.ollama_tag)
        args.backend_sampling_defaults = model_info.get("parameters")
        gens = generate_ollama(prompts, args)
    elif args.backend == "vllm":
        gens = generate_vllm(prompts, args)
    else:
        gens = generate_hf(prompts, args)

    rows = build_rows(briefs, gens, hook_caps_from_config(cfg))
    scores = ref_scores = scorer_info = None
    if args.scorer:
        from scorer.score import EngagementScorer

        scorer = EngagementScorer.load(args.scorer)
        scorer_info = {"path": args.scorer, "weights": dict(scorer.default_weights),
                       "model_type": scorer.model_type, "text_variant": scorer.text_variant}
        valid = [r for r in rows if r["schema_valid"]]
        scores = score_scripts(scorer, [r["script"] for r in valid])
        for r, s, s_nc in zip(valid, scores["score"], scores["score_no_cta"], strict=True):
            r["score"], r["score_no_cta"] = s, s_nc
        ref_scores = score_scripts(scorer, [json.loads(b["reference"]) for b in briefs
                                            if b.get("reference")])
    expected = hf_prompt_tokens(args.tokenizer, prompts) if args.tokenizer else None

    model_name = args.ollama_tag if args.backend == "ollama" else args.model
    header = report_header(
        tool="eval_generate", backend=args.backend, model=model_name, n=len(rows),
        seed=args.seed, prompt_version=args.prompt,
        extra={"model_run_id": None if args.backend == "ollama"
               else model_identity(args.model)["run_id"],
               "ollama": model_info or None, "briefs_file": args.briefs,
               "sampling": {"temperature": args.temperature,
                            "max_new_tokens": args.max_new_tokens, "top_p": args.top_p,
                            "top_k": args.top_k,
                            "constrained": args.backend in ("vllm", "ollama"),
                            "backend_defaults": args.backend_sampling_defaults},
               "scorer_info": scorer_info})
    report = {**header, **build_report(rows, briefs, scores, ref_scores),
              "template_parity": template_parity(rows, expected)}
    out = args.out.rstrip("/")
    write_jsonl(rows, f"{out}/generations.jsonl")
    write_json(report, f"{out}/report.json")
    f = report["format"]
    print(f"valid {f['schema_valid_rate']:.3f} ({f['n_valid']}/{f['n']}), all checks "
          f"{f['all_ok_rate']:.3f}, distinct-2 {report['diversity']['distinct_2']:.3f} -> {out}")
    return report


if __name__ == "__main__":
    main()
