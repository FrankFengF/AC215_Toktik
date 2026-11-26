# trainer — M4 SFT → DPO for the script generator (Qwen3.5-2B, LoRA, Colab A100)

The plan and its reasons are in [docs/ms4/dpo_plan.md](../../docs/ms4/dpo_plan.md) and
`docs/decisions.md` (2026-11-25). This folder holds all the training code; the Colab notebooks
(`notebooks/06_dpo_step0_gate.ipynb`, `07_sft_dpo_colab.ipynb`) only check out a commit, install
`requirements-colab.txt` and call these CLIs.

| CLI (`PYTHONPATH=src python -m trainer.<x>`) | What it does | Writes |
|---|---|---|
| `sft --config config/train_sft.yaml --prefs <prefs> --out <dir>` | LoRA SFT on `sft/train.jsonl`, loss only on spoken text + `<\|im_end\|>`, eval loss on `sft/val.jsonl`, then merge | run dir (below) |
| `merge --base <id or dir> --adapter <dir> --out <dir>` | Folds any adapter (e.g. `adapter-epoch1/`, `checkpoints/checkpoint-N/`) into its base | full checkpoint + `merge.json` |
| `sample --model <sft>/merged --rows <prefs>/armB_chosen/train.jsonl --out <file>` | Arm B: one SFT sample per chosen brief (vLLM + schema, or HF), parse-and-retry, same scene count, `share_non_spoken` | `PreferencePair` jsonl + `.stats.json` |
| `dpo --config config/train_dpo.yaml --sft <sft>/merged --pairs <train> --val-pairs <prefs>/armA/val.jsonl --arm A --beta 0.1 --out <dir>` | Sigmoid DPO, new LoRA on the SFT model, reference = adapter disabled, then merge | run dir |
| `export_gguf --merged <dir> --out <dir> --llama-cpp <checkout> --template-from <Modelfile>` | llama.cpp `convert_hf_to_gguf.py` → f16 → `llama-quantize` Q4_K_M, Modelfile with the official tag's TEMPLATE / RENDERER / PARSER / PARAMETER lines; prints every command | `model-q4_K_M.gguf`, `Modelfile`, `run.json` |
| `eval_pairs`, `eval_generate` | Evaluation (separate modules, see their docstrings) | `report.json` |

Common flags of `sft` / `dpo`: `--max-steps N`, `--limit N` (first N train rows/pairs and at
most N val ones), `--epochs E`, `--no-wandb`, `--upload`, `--resume [gs://…/<run_id>]`.
`sft --model-override <id or dir>` swaps the base for a debug model (smoke tests only).
`export_gguf --upload` and the run dirs go to `gs://scriptcue-ac215/models/<stage>/<run_id>/`
(`GCS_BUCKET` overrides the bucket).

## Decisions in the code

| | |
|---|---|
| **Model class** | `AutoModelForImageTextToText` → `Qwen3_5ForConditionalGeneration`, the class of the official checkpoint. `AutoModelForCausalLM` would build `Qwen3_5ForCausalLM`, whose weights are `model.layers.*` with the text config: a merged checkpoint would no longer look like the one llama.cpp and Ollama were built for. Inputs are text only. |
| **LoRA targets** | `common.LORA_TARGET_REGEX`: every `nn.Linear` in `model.language_model.layers.N` (`self_attn.{q,k,v,o}_proj` in the 6 full-attention layers; `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}` in the 18 Gated DeltaNet layers; `mlp.{gate,up,down}_proj` in all 24). 186 modules, 16.8 M trainable parameters (0.75 %). Never `model.visual.*`, embeddings / `lm_head` (tied), `conv1d`, norms. `common.lora_modules` re-checks this after wrapping and fails if any adapter lands outside the text stack. |
| **Chat template** | `tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)`, which ends in `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` — what Ollama's qwen3.5 renderer emits for `think: false`. Prompt and completion are tokenized apart; this equals the joint tokenization (unit test with the real tokenizer). |
| **SFT labels** | -100 on the prompt; every completion token (`shared.train_format.loss_spans` = the whole target) and `<\|im_end\|>` carry loss. History (decisions.md 2026-11-26), three Step 0 runs: loss on spoken text only left 73% of the voiceovers' closing quotes untrained (voiceovers ran to the token limit); with closing quotes, the untrained `on_screen_text` filled with transcript; with everything but the hashtags, the single real tag's `"]}` ending clashed with a 2–5 grammar. Rows longer than `max_length` (1024) are dropped and counted, never truncated; on prefs v1 none is (SFT rows p50 636 / p99 917 / max 1017 tokens, arm-A pairs max 1007). Loss = sum over label tokens / label tokens in the whole accumulated batch. |
| **DPO** | Custom sigmoid DPO on `transformers.Trainer` (`dpo.py`, ~100 lines), not TRL's `DPOTrainer`. TRL 1.19 would take its text path for a plain tokenizer and accepts per-row `chat_template_kwargs`, so it may work, but it re-renders and re-tokenizes the rows itself and was not verified on this class; the custom loss uses the same prompt rendering as SFT and serving, the pre-rendered responses, and was smoke-tested on `Qwen3_5ForConditionalGeneration`. log-prob = sum over response tokens + `<\|im_end\|>`; logits only from the first response position (`logits_to_keep`), fp32 log-softmax row by row. Reference = the same weights under `disable_adapter()`, computed on the fly. Logged on train and val: `rewards/{chosen,rejected,accuracies,margins}`, `logps/{chosen,rejected}` (val with the `eval_` prefix; at step 0 all rewards are exactly 0). |
| **Pair checks** (`common.pair_problem`) | `PreferencePair` schema; arm (a wrong arm in `--pairs` is an error); prompt v2; `[system, user]`; both responses are `render_target` strings; same hashtags, scene count and shots; chosen ≠ rejected. Failing rows are dropped and counted in `run.json`. On prefs v1 this drops 1 train and 1 val arm-A pair whose two videos have identical spoken text (trending sounds). |
| **MTP head** | The checkpoint has 15 `mtp.*` tensors (multi-token prediction) that transformers does not load, so `save_pretrained` drops them. llama.cpp's Qwen3.5 converter reads `mtp_num_hidden_layers: 1` from config.json and, without them, writes a GGUF that declares a nextn layer it does not contain (checked). `merge` copies them unchanged from the base into `model-mtp.safetensors` and rebuilds the index, so the merged tensor set equals the official one (checked by name at the end of every merge). `merge --no-mtp` skips this; `export_gguf` then passes `--no-mtp` to the converter. |
| **Arm-B sampling** | temperature 0.7, top_p 0.8, top_k 20 (Qwen's non-thinking defaults), max 1024 new tokens, stop on `<\|im_end\|>`, up to 2 retries with new seeds, `--seed 42`. The merged config's `eos_token_id` is `<\|endoftext\|>`, so every generator must pass `<\|im_end\|>` as a stop token explicitly (done here). |

## Run dir

```
<out>/
  run.json              run_id, stage, git_commit, base_model, base_model_revision, prompt_version,
                        config (yaml + CLI + LoRA regex), data (prefs manifest lineage, row counts,
                        drops), metrics (final train + eval), wandb_run, merge report, status
  log_history.json      every logged step (train and eval), also without W&B
  checkpoints/checkpoint-<step>/   adapter + optimizer + scheduler + RNG (last 3 kept)
  adapter/              final LoRA adapter
  adapter-epoch<N>/     adapter at the end of each epoch ("1 epoch if val loss rises in epoch 2")
  merged/               full HF checkpoint, original architecture, tokenizer, merge.json
```

run ids: `sft-20261126-1530-527f51c`, `dpo-A-b0.1-20261126-1700-527f51c` (UTC, short sha).

## Resume after a Colab disconnect

Checkpoints are saved every `save_steps` (50 SFT / 20 DPO). Either keep `--out` on Google Drive,
or pass `--upload`: then every checkpoint is mirrored to
`gs://scriptcue-ac215/models/<stage>/<run_id>/checkpoints/` as it is saved (rotated ones are
removed there too). To continue, rerun the same command with:

- `--resume` — the run dir is still there (Drive): same run_id, last complete checkpoint;
- `--resume gs://scriptcue-ac215/models/sft/<run_id>` — fresh VM: the run dir is downloaded
  into `--out` first.

The W&B run is keyed by run_id, so a resumed run continues the same W&B run. Without
`--resume`, a `--out` that already holds a run is refused.

## Step 0 gate (do this first, notebook 06)

1. `sft --limit 200 --max-steps 50 --no-wandb --out /content/gate/sft` on the real base.
2. `export_gguf --merged /content/gate/sft/merged --template-from official.Modelfile …`
   (`ollama show --modelfile qwen3.5:2b-q4_K_M > official.Modelfile`), `ollama create`, then
   `eval_generate --backend ollama` with prompt v2 and the `Script` schema: valid JSON, and
   decode tok/s close to the official tag.
3. Also check: the training prompt and Ollama's rendered prompt are the same tokens (cheap
   check: Ollama's `prompt_eval_count` for a `/api/chat` call with `"think": false` equals
   `len(tok(render_prompt(tok, messages))["input_ids"])`; exact check: `OLLAMA_DEBUG=1 ollama
   serve` logs the rendered prompt); the `[lora] … none in the vision tower` line; and the
   fallback warning below.

## Fast linear-attention kernels

18 of the 24 layers are Gated DeltaNet. Without the optional packages, transformers prints, once
per process:

```
`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation because
`flash-linear-attention` is not installed. This is correct but much slower ...
`causal_conv1d_fn` is falling back ... because `causal_conv1d` is not installed ...
```

The results are the same, only slower. Notebook 07 installs the `fast` extra
(`flash-linear-attention==0.6.0`, Triton, no compile: the main win, for the chunked delta rule;
transformers swaps kernels in per function, so it works without causal-conv1d). Step 0 measured
the bare path: SFT 0.18 steps/s, DPO 0.10 steps/s at batch 16 on an A100. `causal-conv1d==1.7.0` only speeds the short
depthwise convolution and compiles CUDA code when no prebuilt wheel matches torch 2.14 (~10 min);
it is the separate `conv` extra; add it only if the profile says the conv matters. Neither changes the merged weights.

## Pinned versions

`pyproject.toml` / `requirements-colab.txt`: torch 2.14.0, transformers 5.22.2, peft 0.22.0,
accelerate 1.16.0, tokenizers 0.23.3, huggingface-hub 2.4.0, safetensors 0.8.0, wandb 0.31.2;
optional vllm 0.34.0 (requires exactly torch 2.14.0 and transformers < 5.23, hence these pins),
flash-linear-attention 0.6.0, causal-conv1d 1.7.0. Do not install llama.cpp's
`requirements*.txt` into this env (they pin torch 2.11 / transformers 4.57); the converter only
needs its own `gguf-py`. Use a llama.cpp checkout at least as new as `9c003a9` (2026-11-25),
whose converter knows `Qwen3_5ForConditionalGeneration` and `--no-mtp`.

## Known risks

| Risk | What the code does / what to watch |
|---|---|
| **VLM class loading** | Always `AutoModelForImageTextToText`; text-only inputs. The vision tower is loaded (≈ 0.3 B params) but frozen and never adapted. If a future transformers maps `qwen3_5` differently, `merge` fails loudly on the tensor-name check. |
| **Adapter names vs merge** | PEFT stores adapter keys as `base_model.model.model.language_model.layers.N…`; they only load onto the same class. Merge always reloads the base with `load_model` (same class), so names cannot drift. An adapter cannot be merged onto `Qwen3_5ForCausalLM` (different module names) — don't try. |
| **GGUF conversion of qwen3_5** | llama.cpp's converter registers `Qwen3_5ForConditionalGeneration` (text model; `--mmproj` would be the vision part, not needed). It fuses `in_proj_qkv`+`in_proj_z` and `in_proj_a`+`in_proj_b` and reorders V heads, so a converter older than the Qwen3.5 support fails or writes a GGUF Ollama cannot load. Ollama's source has a compatibility layer between its own qwen35 GGUF layout and llama.cpp's (`compatmigrate/qwen35.go`); whether our llama.cpp GGUF loads and decodes as fast as the official tag is exactly what the gate checks. Fallback: `ollama create <tag> --quantize q4_K_M -f Modelfile` with `FROM <merged dir>` (Ollama's own safetensors importer; its qwen35 import path keeps `in_proj_a/b` unquantized). |
| **MTP** | See the table above. A GGUF whose `qwen35.block_count` is 25 must also contain `blk.24.nextn.*`. |
| **Template parity** | Ollama renders qwen3.5 with its built-in RENDERER (Go), not the HF jinja. The Modelfile copies the official tag's RENDERER / PARSER / TEMPLATE lines, so serving matches the official model; whether that equals the HF template with `enable_thinking=False` (both trim system/user content and emit `<think>\n\n</think>\n\n`) is the Step 0 token-by-token check. |
| **Slow linear-attention path** | See "Fast linear-attention kernels". |
| **Memory** | 248 k vocabulary: SFT keeps 4 × 1024 fp32 logits (≈ 4 GB) per micro-batch; DPO computes logits only for response positions. Lower `per_device_batch_size` and raise `grad_accum` together if an A100-40GB runs out. |
