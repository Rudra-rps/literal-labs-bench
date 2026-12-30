"""Make every precision level from ONE set of bf16 weights, so precision is the only variable.

1. `ollama pull qwen3.5:0.8b-bf16` (1.77 GB).
2. Quantize its weights GGUF with llama.cpp's `llama-quantize` to Q8_0, Q4_K_M, Q3_K_M and Q2_K.
3. Import each into Ollama as `qwen3.5:0.8b-<quant>-local`, reusing the original vision projector,
   renderer and parser so only the weights differ.

Ollama's own `create --quantize` only works on safetensors imports, which is why llama-quantize is used.
Get it from the official llama.cpp release (Windows: llama-<tag>-bin-win-cpu-x64.zip) and pass its path:

    python scripts/setup_models.py --llama-quantize tools/llama-b13815/llama-quantize.exe
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SOURCE = "qwen3.5:0.8b-bf16"
QUANTS = ("Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K")
ROOT = Path(__file__).resolve().parent.parent


def sh(*cmd: str, capture: bool = False) -> str:
    print("+", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    return out.stdout if capture else ""


def source_blobs(modelfile: str) -> tuple[Path, Path | None]:
    """Return (weights GGUF, projector GGUF or None) from the source model's Modelfile."""
    blobs = [Path(m) for m in re.findall(r"^FROM (.+)$", modelfile, re.M)]
    blobs = [b for b in blobs if b.exists()]
    if not blobs:
        raise SystemExit("could not find the source model's blob files")
    blobs.sort(key=lambda p: p.stat().st_size, reverse=True)
    return blobs[0], (blobs[1] if len(blobs) > 1 else None)


def kept_lines(modelfile: str) -> list[str]:
    """Template, renderer, parser and parameters of the source model (no licence text, no FROM)."""
    keep = ("TEMPLATE", "RENDERER", "PARSER", "PARAMETER")
    return [ln for ln in modelfile.splitlines() if ln.split(" ", 1)[0] in keep]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--llama-quantize", default=str(ROOT / "tools" / "llama-b13815" / "llama-quantize.exe"))
    p.add_argument("--work", default=str(ROOT / "work"), help="where quantized GGUFs are written (gitignored)")
    p.add_argument("--quants", nargs="+", default=list(QUANTS))
    args = p.parse_args(argv)

    if not Path(args.llama_quantize).exists():
        raise SystemExit(f"llama-quantize not found at {args.llama_quantize}; see the docstring")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    sh("ollama", "pull", SOURCE)
    modelfile = sh("ollama", "show", SOURCE, "--modelfile", capture=True)
    weights, projector = source_blobs(modelfile)
    extra = kept_lines(modelfile)

    threads = str(max(1, (os.cpu_count() or 4) // 2))
    for q in args.quants:
        gguf = work / f"qwen3.5-0.8b-{q}.gguf"
        if not gguf.exists():
            sh(args.llama_quantize, str(weights), str(gguf), q, threads)
        mf = work / f"Modelfile.{q}"
        lines = [f"FROM {gguf}"] + ([f"FROM {projector}"] if projector else []) + extra
        mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sh("ollama", "create", f"qwen3.5:0.8b-{q.lower()}-local", "-f", str(mf))

    print("\nReference model: ollama pull qwen3.5:4b")
    return 0


if __name__ == "__main__":
    sys.exit(main())
