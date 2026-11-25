"""
merge.py -- fold a LoRA adapter into its base and save a full checkpoint that looks like the
official one: same class, same weight names, same tensor set.

Purpose : SFT and DPO end with merge(); the CLI merges any other adapter (an epoch adapter, a
          checkpoint-<step>/ dir). The result is what llama.cpp's converter, vLLM and Ollama load:
            - Qwen3_5ForConditionalGeneration (common.load_model), weights model.language_model.*
              and model.visual.* (the vision tower has no LoRA, so it is bit-identical);
            - the tokenizer and chat template, plus the base's processor configs;
            - the base's mtp.* tensors (multi-token-prediction head). transformers does not load
              them, so save_pretrained drops them, but llama.cpp's Qwen3.5 converter expects them
              when config.json says mtp_num_hidden_layers: 1. They are copied unchanged into
              model-mtp.safetensors (the head is not fine-tuned; it only drafts tokens) and the
              index is rebuilt. --no-mtp skips this; export_gguf then passes --no-mtp to the
              converter.
          At the end the tensor names are compared with the base checkpoint's; any difference
          is an error.
Inputs  : --base <hf id or dir> [--revision], --adapter <dir with adapter_config.json>
Outputs : <out>/config.json, model*.safetensors, model.safetensors.index.json, tokenizer files,
          merge.json (what was merged, tensor counts, name check)
Run     : PYTHONPATH=src python -m trainer.merge --base Qwen/Qwen3.5-2B \
              --adapter runs/sft/adapter-epoch1 --out runs/sft/merged-epoch1
          (--revision defaults to config/pipeline.yaml trainer.base_model_revision when --base
          is trainer.base_model)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from shared.config import load_config
from trainer.common import is_local, load_model, load_tokenizer, lora_modules

MTP_FILE = "model-mtp.safetensors"
AUX_FILES = ("preprocessor_config.json", "video_preprocessor_config.json",
             "processor_config.json")
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


# -----------------------------------------------------------------------------
# 1. Tensor names of a checkpoint (headers only, no weights)
# -----------------------------------------------------------------------------
def checkpoint_tensors(name: str, revision: str | None = None) -> dict[str, str]:
    """{tensor name: file} of a local dir or a hub repo, read from safetensors headers."""
    if is_local(name):
        from safetensors import safe_open

        out = {}
        for path in sorted(Path(name).glob("*.safetensors")):
            with safe_open(str(path), "pt") as f:
                out.update(dict.fromkeys(f.keys(), path.name))
        return out
    from huggingface_hub import get_safetensors_metadata

    return dict(get_safetensors_metadata(name, revision=revision).weight_map)


def compare_names(base: set[str], merged: set[str], ignore_prefixes: tuple[str, ...] = ()) -> dict:
    """Tensors the merged checkpoint lacks / has in addition, ignoring the given prefixes."""
    base = {n for n in base if not n.startswith(ignore_prefixes)}
    merged = {n for n in merged if not n.startswith(ignore_prefixes)}
    return {"missing": sorted(base - merged), "extra": sorted(merged - base)}


def _fetch(name: str, filename: str, revision: str | None) -> str | None:
    if is_local(name):
        path = Path(name) / filename
        return str(path) if path.exists() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return hf_hub_download(name, filename, revision=revision)
    except EntryNotFoundError:
        return None


# -----------------------------------------------------------------------------
# 2. The mtp.* head and the index
# -----------------------------------------------------------------------------
def copy_mtp(base: str, revision: str | None, out: Path) -> int:
    """Copy the base's mtp.* tensors into <out>/model-mtp.safetensors; returns how many."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    wanted = {k: f for k, f in checkpoint_tensors(base, revision).items() if k.startswith("mtp.")}
    tensors = {}
    for filename in sorted(set(wanted.values())):
        with safe_open(_fetch(base, filename, revision), "pt") as f:
            tensors.update({k: f.get_tensor(k) for k, fn in wanted.items() if fn == filename})
    if tensors:
        save_file(tensors, str(out / MTP_FILE), metadata={"format": "pt"})
    return len(tensors)


def write_index(out: Path) -> dict:
    """model.safetensors.index.json over every *.safetensors file in `out`."""
    from safetensors import safe_open

    weight_map, total = {}, 0
    for path in sorted(out.glob("*.safetensors")):
        with safe_open(str(path), "pt") as f:
            names = list(f.keys())
            for k in names:
                weight_map[k] = path.name
                sl = f.get_slice(k)
                n = 1
                for d in sl.get_shape():
                    n *= d
                total += n * _DTYPE_BYTES.get(sl.get_dtype(), 2)
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return index


# -----------------------------------------------------------------------------
# 3. Merge
# -----------------------------------------------------------------------------
def merge(base: str, adapter: str | Path, out: str | Path, revision: str | None = None,
          keep_mtp: bool = True) -> dict:
    """base + adapter -> <out>; returns (and writes as merge.json) what was done."""
    import torch
    from peft import PeftModel

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(base, revision)
    model = PeftModel.from_pretrained(load_model(base, revision), str(adapter))
    n_lora = len(lora_modules(model))
    model = model.merge_and_unload()
    model.save_pretrained(str(out), max_shard_size="5GB")
    tok.save_pretrained(str(out))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    aux = []
    for filename in AUX_FILES:
        if (src := _fetch(base, filename, revision)) and not (out / filename).exists():
            shutil.copyfile(src, out / filename)
            aux.append(filename)
    n_mtp = copy_mtp(base, revision, out) if keep_mtp else 0
    if n_mtp:
        write_index(out)

    saved = set(checkpoint_tensors(str(out)))
    names = compare_names(set(checkpoint_tensors(base, revision)), saved,
                          ignore_prefixes=() if keep_mtp else ("mtp.",))
    report = {"base": base, "revision": revision, "adapter": str(adapter), "out": str(out),
              "lora_modules": n_lora, "tensors": len(saved),
              "mtp_tensors_copied": n_mtp, "aux_files": aux, **names}
    (out / "merge.json").write_text(json.dumps(report, indent=2))
    if names["missing"] or names["extra"]:
        raise RuntimeError(f"merged tensor names differ from {base}: missing {names['missing'][:5]}"
                           f", extra {names['extra'][:5]} (see {out / 'merge.json'})")
    print(f"[merge] {n_lora} LoRA modules folded in; {report['tensors']} tensors "
          f"({n_mtp} mtp.* copied from the base) -> {out}")
    return report


def default_revision(base: str) -> str | None:
    """The pinned revision when `base` is the pinned base model, else None."""
    trainer = load_config()["trainer"]
    return trainer["base_model_revision"] if base == trainer["base_model"] else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model.")
    p.add_argument("--base", required=True, help="HF id or local dir of the base model")
    p.add_argument("--adapter", required=True, help="dir with adapter_config.json")
    p.add_argument("--out", required=True)
    p.add_argument("--revision", help="HF revision of --base (default: the pinned one)")
    p.add_argument("--no-mtp", action="store_true", help="do not copy the base's mtp.* head")
    args = p.parse_args(argv)
    merge(args.base, args.adapter, args.out, revision=args.revision or default_revision(args.base),
          keep_mtp=not args.no_mtp)


if __name__ == "__main__":
    main()
