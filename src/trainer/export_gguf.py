"""
export_gguf.py -- merged HF checkpoint -> GGUF Q4_K_M + an Ollama Modelfile that serves it with
the official tag's chat template.

Purpose : Step 0 gate and step 5 of docs/ms4/dpo_plan.md. Runs, and prints, exactly:
            1. python <llama.cpp>/convert_hf_to_gguf.py <merged> --outtype f16
                   --outfile <out>/model-f16.gguf   [--no-mtp, see below]
            2. <llama.cpp>/build/bin/llama-quantize <out>/model-f16.gguf
                   <out>/model-q4_K_M.gguf Q4_K_M
          and writes <out>/Modelfile = FROM ./model-q4_K_M.gguf + every TEMPLATE, RENDERER,
          PARSER, PARAMETER, SYSTEM, MESSAGE, REQUIRES and LICENSE instruction of --template-from
          (the output of `ollama show --modelfile qwen3.5:2b-q4_K_M`), so the fine-tuned model is
          rendered with the same chat template and the same default options as the served tag.
          --no-mtp is passed to the converter when the merged checkpoint has no mtp.* tensors
          but its config declares an MTP layer (merge.py --no-mtp), if the converter knows it.
          Only the text model is converted (no mmproj): the generator never sees images.
Inputs  : --merged <dir> (trainer.merge output), --llama-cpp <llama.cpp checkout with
          llama-quantize built>, --template-from <Modelfile of the official tag>
Outputs : <out>/model-q4_K_M.gguf, <out>/Modelfile, <out>/run.json (commands, llama.cpp commit,
          size, sha256); --upload copies them to gs://<bucket>/models/export/<run_id>/.
Run     : ollama show --modelfile qwen3.5:2b-q4_K_M > /content/official.Modelfile
          PYTHONPATH=src python -m trainer.export_gguf --merged /content/runs/sft/merged \
              --out /content/runs/sft/gguf --llama-cpp /content/llama.cpp \
              --template-from /content/official.Modelfile [--quant Q4_K_M] [--upload]
          cd /content/runs/sft/gguf && ollama create scriptcue-sft -f Modelfile
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from shared.config import load_config
from trainer.common import (
    make_run_id,
    read_run_json,
    run_record,
    run_uri,
    upload_dir,
    write_run_json,
)

DIRECTIVES = ("FROM", "ADAPTER", "TEMPLATE", "SYSTEM", "PARAMETER", "LICENSE", "MESSAGE",
              "RENDERER", "PARSER", "REQUIRES")
KEEP = ("TEMPLATE", "RENDERER", "PARSER", "PARAMETER", "SYSTEM", "MESSAGE", "REQUIRES", "LICENSE")


# -----------------------------------------------------------------------------
# 1. Modelfile (pure)
# -----------------------------------------------------------------------------
def parse_modelfile(text: str) -> list[tuple[str, str]]:
    """[(DIRECTIVE, the instruction's original text)], multi-line \"\"\" values kept verbatim.
    Comments and blank lines between instructions are skipped."""
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        word = line.split(None, 1)[0].upper()
        if word not in DIRECTIVES:
            raise ValueError(f"not a Modelfile instruction: {line!r}")
        block = [line]
        if line.count('"""') % 2 == 1:                  # a value that spans lines
            while True:
                if i >= len(lines):
                    raise ValueError(f'unterminated """ in the {word} instruction')
                block.append(lines[i])
                i += 1
                if '"""' in block[-1]:
                    break
        out.append((word, "\n".join(block)))
    return out


def build_modelfile(gguf_name: str, template_from: str | None) -> tuple[str, list[str]]:
    """(Modelfile text, the directives copied). FROM / ADAPTER of the source are replaced."""
    lines = ["# Written by src/trainer/export_gguf.py: FROM our GGUF, everything else copied from",
             "# the official tag's `ollama show --modelfile` output.",
             f"FROM ./{gguf_name}"]
    kept = []
    for word, block in parse_modelfile(template_from or ""):
        if word in KEEP:
            lines.append(block)
            kept.append(word)
    return "\n".join(lines) + "\n", kept


def gguf_name(quant: str) -> str:
    """'Q4_K_M' -> 'model-q4_K_M.gguf' (Ollama's tag spelling)."""
    return f"model-{quant[:1].lower()}{quant[1:]}.gguf"


def export_commands(merged: str, out: Path, convert_py: str, quantize_bin: str, quant: str,
                    outtype: str = "f16", no_mtp: bool = False) -> list[list[str]]:
    full = out / f"model-{outtype}.gguf"
    convert = [sys.executable, convert_py, merged, "--outtype", outtype, "--outfile", str(full)]
    if no_mtp:
        convert.append("--no-mtp")
    return [convert, [quantize_bin, str(full), str(out / gguf_name(quant)), quant]]


def wants_no_mtp(merged: Path) -> bool:
    """True when config.json declares MTP layers but no mtp.* tensor was saved."""
    cfg = json.loads((merged / "config.json").read_text())
    n_mtp = (cfg.get("text_config") or cfg).get("mtp_num_hidden_layers", 0)
    index = merged / "model.safetensors.index.json"
    names = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    return n_mtp > 0 and not any(k.startswith("mtp.") for k in names)


# -----------------------------------------------------------------------------
# 2. llama.cpp
# -----------------------------------------------------------------------------
def find_quantize(llama_cpp: Path) -> str:
    for rel in ("build/bin/llama-quantize", "build/bin/Release/llama-quantize.exe",
                "llama-quantize"):
        if (llama_cpp / rel).is_file():
            return str(llama_cpp / rel)
    if found := shutil.which("llama-quantize"):
        return found
    raise SystemExit(f"llama-quantize not found under {llama_cpp}; build it with\n"
                     f"  cmake -S {llama_cpp} -B {llama_cpp}/build && "
                     f"cmake --build {llama_cpp}/build --target llama-quantize -j")


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# 3. CLI
# -----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Merged HF checkpoint -> GGUF + Ollama Modelfile.")
    p.add_argument("--merged", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--llama-cpp", required=True, help="llama.cpp checkout (llama-quantize built)")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--outtype", default="f16", help="converter output type before quantizing")
    p.add_argument("--template-from", help="`ollama show --modelfile <official tag>` output")
    p.add_argument("--no-mtp", action="store_true", help="leave the MTP head out of the GGUF")
    p.add_argument("--keep-full", action="store_true", help="keep the unquantized GGUF")
    p.add_argument("--upload", action="store_true")
    args = p.parse_args(argv)

    merged, out, llama_cpp = Path(args.merged), Path(args.out), Path(args.llama_cpp)
    out.mkdir(parents=True, exist_ok=True)
    convert_py = llama_cpp / "convert_hf_to_gguf.py"
    no_mtp = args.no_mtp or wants_no_mtp(merged)
    if no_mtp and "--no-mtp" not in convert_py.read_text():
        print("[export] this llama.cpp converter has no --no-mtp flag; converting without it")
        no_mtp = False
    commands = export_commands(str(merged), out, str(convert_py), find_quantize(llama_cpp),
                               args.quant, args.outtype, no_mtp)
    for cmd in commands:
        print("$ " + shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    full, gguf = Path(commands[1][1]), out / gguf_name(args.quant)
    if not args.keep_full:
        full.unlink()

    template = Path(args.template_from).read_text() if args.template_from else None
    modelfile, kept = build_modelfile(gguf.name, template)
    (out / "Modelfile").write_text(modelfile)
    if not {"TEMPLATE", "RENDERER"} & set(kept):
        print("[export] WARNING: no TEMPLATE / RENDERER copied (--template-from missing?). Ollama "
              "would then guess the chat template; pass the official tag's Modelfile.")

    source = read_run_json(merged.parent) or {}
    run_id = make_run_id("export")
    cfg = {"quant": args.quant, "outtype": args.outtype, "no_mtp": no_mtp,
           "llama_cpp": str(llama_cpp), "llama_cpp_commit": git_commit(llama_cpp),
           "template_from": args.template_from, "modelfile_directives": kept,
           "base_model": source.get("base_model"),
           "base_model_revision": source.get("base_model_revision")}
    record = run_record(run_id, "export", cfg,
                        {"merged": str(merged), "source_run_id": source.get("run_id")},
                        metrics={"gguf": gguf.name, "gguf_bytes": gguf.stat().st_size,
                                 "sha256": sha256(gguf)},
                        status="done")
    record["commands"] = [shlex.join(c) for c in commands]
    if args.upload:
        record["gcs_uri"] = run_uri("export", run_id, load_config()["trainer"]["models_prefix"])
    write_run_json(out, record)
    if args.upload:
        print(f"[upload] {upload_dir(out, record['gcs_uri'])} files -> {record['gcs_uri']}")
    tag = f"scriptcue-{source.get('run_id') or run_id}".lower()
    print(f"[export] {gguf} ({gguf.stat().st_size / 1e9:.2f} GB), Modelfile copies {kept}\n"
          f"next:  cd {out} && ollama create {tag} -f Modelfile")


if __name__ == "__main__":
    main()
