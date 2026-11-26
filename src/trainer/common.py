"""
common.py -- what every trainer CLI shares: model loading, LoRA, chat template, SFT/DPO features,
run ids and run.json, W&B, GCS upload and checkpoint resume.

Purpose : One definition for sft.py, dpo.py, sample.py, merge.py and export_gguf.py
          (docs/ms4/dpo_plan.md section 4, decisions.md 2026-11-25):
            - the model is loaded as Qwen3_5ForConditionalGeneration (what transformers maps
              model_type qwen3_5 to for AutoModelForImageTextToText), the ORIGINAL architecture,
              so a merged checkpoint keeps the weight names llama.cpp and Ollama expect
              (model.language_model.*, model.visual.*). Inputs are text only;
            - LoRA targets the language model's linear layers through one regex
              (LORA_TARGET_REGEX), never the vision tower;
            - prompts go through the model's chat template with enable_thinking=False, which ends
              in '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n', what Ollama renders for
              think:false;
            - SFT labels are -100 on the prompt and on completion tokens outside
              shared.train_format.loss_spans (= the hashtag list's contents); every other
              completion token and the end-of-turn token <|im_end|> carry loss;
            - run ids, run.json, optional W&B, GCS upload, resume from the last checkpoint.
          Sections 1-6 import no torch, so tests/unit/test_trainer_data.py runs in the root env;
          section 7 imports torch / transformers / peft inside each function.
Inputs  : config/train_{sft,dpo}.yaml + config/pipeline.yaml `trainer:`; prefs/<version>/ rows.
Outputs : helpers (see each CLI for the files it writes).
Run     : Not a script.
              from trainer.common import load_train_config, make_run_id, sft_features
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import ValidationError

from shared.config import load_config
from shared.io_utils import exists, read_json, read_jsonl, write_json
from shared.manifest import current_git_commit
from shared.prompt_template import PROMPT_VERSION
from shared.schemas import PreferencePair
from shared.train_format import render_target

# -----------------------------------------------------------------------------
# 1. Constants
# -----------------------------------------------------------------------------
IGNORE = -100                       # label of a token that carries no loss
EOT_TOKEN = "<|im_end|>"            # end of the assistant turn; Ollama stops on it
DEFAULT_BUCKET = "scriptcue-ac215"
DEFAULT_WANDB_PROJECT = "scriptcue-generator"
STAGES = ("sft", "dpo", "sample", "export")

# LoRA target modules: every nn.Linear inside the language model's 24 decoder layers, nothing
# else. Names in Qwen3_5ForConditionalGeneration (Qwen/Qwen3.5-2B @ 15852e8, checked against
# model.safetensors.index.json and the module tree built on the meta device, transformers 5.22):
#   model.language_model.layers.N.self_attn.{q,k,v,o}_proj        6 gated full-attention layers
#   model.language_model.layers.N.linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}
#                                                                 18 Gated DeltaNet layers
#   model.language_model.layers.N.mlp.{gate,up,down}_proj         all 24 layers
# Left out on purpose: model.visual.* (vision tower: blocks.N.attn.{qkv,proj},
# mlp.linear_fc{1,2}, merger.*), embed_tokens / lm_head (tied), linear_attn.conv1d, norms, and
# the mtp.* head (transformers does not load it). PEFT full-matches a string target_modules
# against module names, so the anchors are exact. 186 modules on the 2B model.
LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|mlp\.(gate|up|down)_proj)$"
)


# -----------------------------------------------------------------------------
# 2. Config
# -----------------------------------------------------------------------------
REQUIRED_KEYS = {
    "sft": ("seed", "max_length", "lora", "train"),
    "dpo": ("seed", "max_length", "lora", "train", "beta"),
}
REQUIRED_TRAIN_KEYS = ("epochs", "per_device_batch_size", "grad_accum", "lr", "scheduler",
                       "warmup_ratio", "logging_steps", "eval_steps", "save_steps")


def load_train_config(path: str, pipeline_path: str | None = None) -> dict:
    """config/train_<stage>.yaml + the pinned model from config/pipeline.yaml `trainer:`.

    The base model, its revision and the prompt version live in pipeline.yaml only, so the
    two training configs cannot drift from what the rest of the repo serves and evaluates.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    stage = cfg.get("stage")
    if stage not in REQUIRED_KEYS:
        raise ValueError(f"{path}: `stage` must be one of {sorted(REQUIRED_KEYS)}, got {stage!r}")
    missing = [k for k in REQUIRED_KEYS[stage] if k not in cfg]
    missing += [f"train.{k}" for k in REQUIRED_TRAIN_KEYS if k not in cfg.get("train", {})]
    missing += [f"lora.{k}" for k in ("r", "alpha", "dropout") if k not in cfg.get("lora", {})]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")

    pipeline = load_config(pipeline_path)["trainer"]
    for key in ("base_model", "base_model_revision", "prompt_version", "models_prefix"):
        cfg.setdefault(key, pipeline[key])
    if str(cfg["prompt_version"]) != PROMPT_VERSION:
        raise ValueError(f"config prompt_version {cfg['prompt_version']!r} but "
                         f"shared/prompt_template.py is {PROMPT_VERSION!r}")
    cfg["lora"]["target_modules"] = LORA_TARGET_REGEX   # recorded in run.json
    return cfg


def effective_batch(cfg: dict, world_size: int = 1) -> int:
    t = cfg["train"]
    return int(t["per_device_batch_size"]) * int(t["grad_accum"]) * world_size


# -----------------------------------------------------------------------------
# 3. Run ids and run.json
# -----------------------------------------------------------------------------
RUN_ID_RE = re.compile(r"^(sft|dpo-[AB]-b\d+(\.\d+)?|sample|export)-\d{8}-\d{4}-[0-9a-z]+$")


def make_run_id(stage: str, commit: str | None = None, now: datetime | None = None,
                arm: str | None = None, beta: float | None = None) -> str:
    """'sft-20261126-1530-527f51c', 'dpo-A-b0.1-20261126-1700-527f51c' (UTC time, short sha)."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    parts = [stage]
    if stage == "dpo":
        if arm not in ("A", "B") or beta is None:
            raise ValueError("a dpo run id needs arm A|B and beta")
        parts += [arm, f"b{float(beta):g}"]
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M")
    commit = (commit or current_git_commit()).lower()
    return "-".join([*parts, stamp, re.sub(r"[^0-9a-z]", "", commit) or "unknown"])


def run_record(run_id: str, stage: str, cfg: dict, data: dict, metrics: dict | None = None,
               wandb_run: str | None = None, status: str = "running") -> dict:
    """The run.json every trainer stage writes (contract keys first, then bookkeeping)."""
    return {
        "run_id": run_id,
        "stage": stage,
        "git_commit": current_git_commit(),
        "base_model": cfg.get("base_model"),
        "base_model_revision": cfg.get("base_model_revision"),
        "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
        "config": cfg,
        "data": data,
        "metrics": metrics or {},
        "wandb_run": wandb_run,
        "status": status,
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def write_run_json(out: str | Path, record: dict) -> str:
    path = f"{str(out).rstrip('/')}/run.json"
    write_json(record, path)
    return path


def read_run_json(path: str | Path) -> dict | None:
    """run.json of a run dir (or the file itself); None if there is none."""
    path = str(path).rstrip("/")
    if not path.endswith("run.json"):
        path += "/run.json"
    return read_json(path) if exists(path) else None


def prefs_record(prefs: str) -> dict:
    """What a run trained on: the prefs dir and the lineage from its manifest.json."""
    out = {"prefs": prefs}
    path = f"{prefs.rstrip('/')}/manifest.json"
    if exists(path):
        m = read_json(path)
        out.update({k: m.get(k) for k in ("stage", "data_version", "input_version", "git_commit",
                                          "created_at")})
    return out


# -----------------------------------------------------------------------------
# 4. Features: chat template, SFT labels, DPO pairs, padding (tokenizer-agnostic)
# -----------------------------------------------------------------------------
def render_prompt(tokenizer, messages: list[dict]) -> str:
    """System + user messages -> the exact text before the model's first output token."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def eot_id(tokenizer) -> int:
    tid = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    if not isinstance(tid, int) or tid < 0 or tid == getattr(tokenizer, "unk_token_id", None):
        raise ValueError(f"{EOT_TOKEN} is not a single token of this tokenizer")
    return tid


def spoken_token_mask(offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> list[bool]:
    """True for each token whose characters [start, end) overlap a spoken span.

    A token that straddles a boundary (e.g. '."},' after the last word of a voiceover) counts
    as spoken; zero-width tokens never do.
    """
    return [e > s and any(s < b and a < e for a, b in spans) for s, e in offsets]


def sft_features(prompt_ids: list[int], completion_ids: list[int],
                 completion_offsets: list[tuple[int, int]], spans: list[tuple[int, int]],
                 eot: int, max_length: int) -> dict | None:
    """input_ids = prompt + completion + <|im_end|>; labels -100 except spoken tokens and EOT.

    Returns None when the row is longer than max_length: a truncated JSON would teach the
    model to stop mid-object, so long rows are dropped (and counted), not cut.
    """
    if len(completion_ids) != len(completion_offsets):
        raise ValueError("one offset per completion token expected")
    mask = spoken_token_mask(completion_offsets, spans)
    input_ids = [*prompt_ids, *completion_ids, eot]
    if len(input_ids) > max_length:
        return None
    labels = ([IGNORE] * len(prompt_ids)
              + [t if m else IGNORE for t, m in zip(completion_ids, mask, strict=True)]
              + [eot])
    return {"input_ids": input_ids, "labels": labels}


def tokenize_sft_row(tokenizer, row: dict, max_length: int) -> dict | None:
    """One prefs sft/*.jsonl row -> sft_features. The prompt and the completion are tokenized
    apart (the prompt ends in '\\n\\n', so the joint tokenization is the same) to get the
    completion's own character offsets."""
    from shared.train_format import loss_spans

    prompt_ids = tokenizer(render_prompt(tokenizer, row["prompt"]),
                           add_special_tokens=False)["input_ids"]
    enc = tokenizer(row["completion"], add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    return sft_features(prompt_ids, list(enc["input_ids"]), offsets,
                        loss_spans(row["completion"]), eot_id(tokenizer), max_length)


def non_spoken(script: dict) -> dict:
    """What a DPO pair must share: hashtags, scene count and each scene's shot.
    Times stay each script's own (shared.train_format.share_non_spoken)."""
    return {"hashtags": list(script.get("hashtags", [])),
            "shots": [s.get("shot", "") for s in script.get("scenes", [])]}


def pair_problem(row: dict, arm: str | None = None,
                 prompt_version: str = PROMPT_VERSION) -> str | None:
    """Why a prefs row cannot be a DPO pair, or None if it can. `arm` None skips the arm check."""
    try:
        pair = PreferencePair.model_validate(row)
    except ValidationError:
        return "schema"
    if arm is not None and pair.meta.arm != arm:
        return "arm"
    if pair.meta.prompt_version != prompt_version:
        return "prompt_version"
    if [m.get("role") for m in pair.prompt] != ["system", "user"]:
        return "prompt_roles"
    if pair.chosen == pair.rejected:
        return "identical"
    try:
        chosen, rejected = json.loads(pair.chosen), json.loads(pair.rejected)
        canonical = (render_target(chosen), render_target(rejected)) == (pair.chosen, pair.rejected)
    except (json.JSONDecodeError, ValueError):
        return "not_a_script"
    if not canonical:
        return "not_render_target"
    if non_spoken(chosen) != non_spoken(rejected):
        return "non_spoken_differs"
    return None


def load_pairs(path: str, arm: str | None = None, limit: int | None = None,
               prompt_version: str = PROMPT_VERSION) -> tuple[list[dict], Counter]:
    """Rows of a PreferencePair jsonl that pass pair_problem, and a count of the rest.

    Rows of the wrong arm are an error, not a drop: they mean the wrong file was passed.
    """
    rows, dropped = [], Counter()
    for row in read_jsonl(path):
        problem = pair_problem(row, arm, prompt_version)
        if problem == "arm":
            raise ValueError(f"{path}: row of arm {row['meta']['arm']!r}, expected arm {arm!r}")
        if problem:
            dropped[problem] += 1
            continue
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    return rows, dropped


def dpo_features(prompt_ids: list[int], chosen_ids: list[int], rejected_ids: list[int],
                 eot: int, max_length: int) -> dict | None:
    """Prompt + each response + <|im_end|>; the log-prob is summed over the response tokens and
    EOT. None when the longer sequence exceeds max_length (dropped, not truncated)."""
    chosen, rejected = [*chosen_ids, eot], [*rejected_ids, eot]
    if len(prompt_ids) + max(len(chosen), len(rejected)) > max_length:
        return None
    return {"prompt_ids": list(prompt_ids), "chosen_ids": chosen, "rejected_ids": rejected}


def tokenize_pair(tokenizer, row: dict, max_length: int) -> dict | None:
    """One PreferencePair row -> dpo_features (prompt rendered as in SFT)."""
    def ids(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    return dpo_features(ids(render_prompt(tokenizer, row["prompt"])), ids(row["chosen"]),
                        ids(row["rejected"]), eot_id(tokenizer), max_length)


def pad_right(seqs: list[list[int]], value: int) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pad to the longest sequence; also returns the attention mask.

    Right padding keeps every real token's left context free of padding, which matters for the
    Gated DeltaNet layers' recurrent state as much as for attention.
    """
    width = max(len(s) for s in seqs)
    padded = [list(s) + [value] * (width - len(s)) for s in seqs]
    mask = [[1] * len(s) + [0] * (width - len(s)) for s in seqs]
    return padded, mask


def dpo_batch_lists(features: list[dict], pad_id: int) -> dict:
    """[chosen_1..chosen_B, rejected_1..rejected_B] as padded input_ids / attention_mask / labels
    (labels = the response tokens, -100 on the prompt and the padding)."""
    seqs, labels = [], []
    for side in ("chosen_ids", "rejected_ids"):
        for f in features:
            seqs.append(f["prompt_ids"] + f[side])
            labels.append([IGNORE] * len(f["prompt_ids"]) + f[side])
    input_ids, mask = pad_right(seqs, pad_id)
    labels, _ = pad_right(labels, IGNORE)
    return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}


# -----------------------------------------------------------------------------
# 5. Run dirs: resume, GCS
# -----------------------------------------------------------------------------
def last_checkpoint(folder: str | Path) -> str | None:
    """The checkpoint-<step> dir with the highest step that holds a trainer_state.json."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    done = [(int(m.group(1)), p) for p in folder.iterdir()
            if (m := re.fullmatch(r"checkpoint-(\d+)", p.name))
            and (p / "trainer_state.json").exists()]
    return str(max(done)[1]) if done else None


def open_run(out: str | Path, resume: str | None, new_run_id) -> tuple[str, str | None]:
    """(run_id, checkpoint to resume from) for a run dir.

    resume None: a new run; `out` must not hold one already. resume "local": continue the run in
    `out`. resume gs://...: download that run dir into `out` first (Colab lost its disk).
    `new_run_id` is called only for a new run.
    """
    out = Path(out)
    if resume and resume != "local":
        download_dir(resume, out)
    prev = read_run_json(out) if (out / "run.json").exists() else None
    if resume:
        if not prev:
            raise SystemExit(f"--resume: no run.json in {out}")
        return prev["run_id"], last_checkpoint(out / "checkpoints")
    if prev:
        raise SystemExit(f"{out} already holds run {prev['run_id']}: pass --resume to continue "
                         "it, or a new --out")
    return new_run_id(), None


def run_uri(stage: str, run_id: str, prefix: str = "models") -> str:
    """gs://<GCS_BUCKET or scriptcue-ac215>/<prefix>/<stage>/<run_id>; prefix is
    config/pipeline.yaml trainer.models_prefix."""
    bucket = os.getenv("GCS_BUCKET", "").strip() or DEFAULT_BUCKET
    return f"gs://{bucket}/{prefix}/{stage}/{run_id}"


def _files(local: Path, skip: tuple[str, ...]) -> list[Path]:
    return sorted(p for p in local.rglob("*")
                  if p.is_file() and not any(part in skip for part in p.relative_to(local).parts))


def upload_dir(local: str | Path, uri: str, skip: tuple[str, ...] = ()) -> int:
    """Copy every file under `local` to `uri` (gs:// or a local path); returns the file count.
    Path parts named in `skip` (e.g. "checkpoints") are left out."""
    import fsspec

    local = Path(local)
    fs, root = fsspec.core.url_to_fs(uri)
    files = _files(local, skip)
    for p in files:
        dest = f"{root.rstrip('/')}/{p.relative_to(local).as_posix()}"
        fs.makedirs(dest.rsplit("/", 1)[0], exist_ok=True)
        fs.put_file(str(p), dest)
    return len(files)


def download_dir(uri: str, local: str | Path) -> int:
    """Copy every file under `uri` into `local`; returns the file count."""
    import fsspec

    fs, root = fsspec.core.url_to_fs(uri)
    root = root.rstrip("/")
    n = 0
    for remote in fs.find(root):
        dest = Path(local) / remote[len(root):].lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(remote, str(dest))
        n += 1
    return n


def sync_checkpoints(out: str | Path, uri: str) -> None:
    """Mirror <out>/checkpoints to <uri>/checkpoints (new ones up, rotated ones removed) and
    upload run.json, so a disconnected Colab can resume from GCS."""
    import fsspec

    out = Path(out)
    fs, root = fsspec.core.url_to_fs(uri)
    remote = f"{root.rstrip('/')}/checkpoints"
    local = {p.name for p in (out / "checkpoints").glob("checkpoint-*") if p.is_dir()}
    there = {p.rstrip("/").rsplit("/", 1)[-1] for p in fs.glob(f"{remote}/checkpoint-*")}
    for name in sorted(local - there):
        upload_dir(out / "checkpoints" / name, f"{uri.rstrip('/')}/checkpoints/{name}")
    for name in sorted(there - local):
        fs.rm(f"{remote}/{name}", recursive=True)
    if (out / "run.json").exists():
        fs.put_file(str(out / "run.json"), f"{root.rstrip('/')}/run.json")


# -----------------------------------------------------------------------------
# 6. W&B (optional)
# -----------------------------------------------------------------------------
def wandb_enabled(no_wandb: bool) -> bool:
    """Off with --no-wandb or without WANDB_API_KEY (WANDB_MODE=offline also turns it on)."""
    if no_wandb:
        return False
    return bool(os.getenv("WANDB_API_KEY", "").strip()) or os.getenv("WANDB_MODE") == "offline"


def init_wandb(enabled: bool, run_id: str, stage: str, cfg: dict):
    """A W&B run named and keyed by run_id (a resumed run continues the same W&B run), or None.
    Tracking never stops training: a failure prints one line and returns None."""
    if not enabled:
        return None
    try:
        import wandb

        project = os.getenv("WANDB_PROJECT", "").strip() or DEFAULT_WANDB_PROJECT
        os.environ["WANDB_PROJECT"] = project     # the HF Trainer callback reads it too
        return wandb.init(project=project, name=run_id, id=run_id.replace(".", "_"),
                          resume="allow", job_type=stage, config=cfg)
    except Exception as e:  # noqa: BLE001 -- tracking must never stop a training run
        print(f"[wandb] disabled: {type(e).__name__}: {e}")
        return None


# -----------------------------------------------------------------------------
# 7. torch / transformers / peft (imported lazily)
# -----------------------------------------------------------------------------
def has_cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def model_dtype():
    """bf16 on a GPU (A100); fp32 on CPU, where the smoke tests run."""
    import torch

    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def is_local(name: str) -> bool:
    return Path(name).exists()


def load_tokenizer(name: str, revision: str | None = None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=None if is_local(name) else revision)
    if tok.pad_token_id is None:
        raise ValueError(f"{name}: tokenizer has no pad token")
    return tok


def load_model(name: str, revision: str | None = None, for_training: bool = False):
    """Qwen3_5ForConditionalGeneration through AutoModelForImageTextToText.

    Not AutoModelForCausalLM: for qwen3_5 that builds Qwen3_5ForCausalLM, whose weights are
    named model.layers.* and whose config is the text config, so a merged checkpoint would no
    longer look like the official one to llama.cpp's converter and Ollama.
    """
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        name, revision=None if is_local(name) else revision, dtype=model_dtype(),
        device_map="cuda" if has_cuda() else None)
    if for_training:
        model.config.use_cache = False
        if getattr(model.config, "text_config", None) is not None:
            model.config.text_config.use_cache = False
    return model


def lora_config(cfg: dict):
    from peft import LoraConfig

    lora = cfg["lora"]
    return LoraConfig(r=int(lora["r"]), lora_alpha=int(lora["alpha"]),
                      lora_dropout=float(lora["dropout"]), bias="none",
                      target_modules=LORA_TARGET_REGEX, task_type="CAUSAL_LM")


def lora_modules(model) -> list[str]:
    """Names of the modules that carry a LoRA adapter; raises if one is outside the text stack."""
    names = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A) > 0]
    stray = [n for n in names if ".language_model.layers." not in n or ".visual." in n]
    if not names or stray:
        raise RuntimeError(f"LoRA on {len(names)} modules, outside the language model: {stray[:5]}")
    return names


def add_lora(model, cfg: dict):
    from peft import get_peft_model

    model = get_peft_model(model, lora_config(cfg))
    names = lora_modules(model)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[lora] {len(names)} modules, {trainable:,} trainable of {total:,} params "
          f"({100 * trainable / total:.2f}%), none in the vision tower")
    return model


def training_args(cfg: dict, out: str | Path, run_id: str, report_to: str,
                  max_steps: int | None = None, has_eval: bool = True):
    """TrainingArguments from the yaml `train:` block; checkpoints in <out>/checkpoints."""
    from transformers import TrainingArguments

    t, cuda = cfg["train"], has_cuda()
    return TrainingArguments(
        output_dir=str(Path(out) / "checkpoints"),
        run_name=run_id,
        seed=int(cfg["seed"]), data_seed=int(cfg["seed"]),
        num_train_epochs=float(t["epochs"]),
        max_steps=int(max_steps) if max_steps else -1,
        per_device_train_batch_size=int(t["per_device_batch_size"]),
        per_device_eval_batch_size=int(t.get("per_device_eval_batch_size",
                                             t["per_device_batch_size"])),
        gradient_accumulation_steps=int(t["grad_accum"]),
        learning_rate=float(t["lr"]),
        lr_scheduler_type=t["scheduler"],
        warmup_steps=float(t["warmup_ratio"]),        # < 1: a fraction of the total steps
        weight_decay=float(t.get("weight_decay", 0.0)),
        max_grad_norm=float(t.get("max_grad_norm", 1.0)),
        optim=t.get("optim", "adamw_torch"),
        bf16=cuda, use_cpu=not cuda,
        gradient_checkpointing=bool(t.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(t["logging_steps"]), logging_first_step=True,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=int(t["eval_steps"]),
        eval_on_start=has_eval and bool(t.get("eval_on_start", True)),
        prediction_loss_only=True,
        save_strategy="steps", save_steps=int(t["save_steps"]),
        save_total_limit=t.get("save_total_limit"),
        report_to=report_to,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )


def run_callbacks(out: str | Path, upload_uri: str | None) -> list:
    """Trainer callbacks: keep each epoch's adapter (<out>/adapter-epoch<N>/, so "1 epoch if val
    loss rises in epoch 2" needs no retraining) and, with --upload, mirror checkpoints to GCS."""
    from transformers import TrainerCallback

    out = Path(out)

    class EpochAdapter(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kw):
            if state.is_world_process_zero and model is not None and state.epoch:
                model.save_pretrained(out / f"adapter-epoch{round(state.epoch)}")

    class GcsSync(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            if state.is_world_process_zero:
                sync_checkpoints(out, upload_uri)

    return [EpochAdapter()] + ([GcsSync()] if upload_uri else [])


class PadCollator:
    """SFT batches: input_ids padded with the pad token, labels with -100 (right padding)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        input_ids, mask = pad_right([f["input_ids"] for f in features], self.pad_id)
        labels, _ = pad_right([f["labels"] for f in features], IGNORE)
        return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(mask),
                "labels": torch.tensor(labels)}


def finish_run(out: str | Path, record: dict, log_history: list[dict], wandb_run,
               upload_uri: str | None) -> None:
    """Write log_history.json + run.json, update the W&B summary, and upload the run dir."""
    out = Path(out)
    (out / "log_history.json").write_text(json.dumps(log_history, indent=1))
    record["status"] = "done"
    if upload_uri:
        record["gcs_uri"] = upload_uri
    write_run_json(out, record)
    if wandb_run is not None:
        try:
            wandb_run.summary.update({f"final/{k}": v for k, v in record["metrics"].items()
                                      if isinstance(v, int | float)})
            wandb_run.finish()
        except Exception as e:  # noqa: BLE001 -- the run on disk is the record
            print(f"[wandb] summary not written: {type(e).__name__}: {e}")
    if upload_uri:
        n = upload_dir(out, upload_uri, skip=("checkpoints",))
        sync_checkpoints(out, upload_uri)
        print(f"[upload] {n} files -> {upload_uri}")
