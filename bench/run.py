"""Run the task set against one or more Ollama models and write a results file.

    python -m bench.run --models qwen3.5:0.8b-bf16 qwen3.5:0.8b-q8 --per-level 10
    python -m bench.run --demo          # short, verbose run for a screen recording
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .ollama_client import OllamaClient, OllamaError
from .scoring import score
from .tasks import SYSTEM_PROMPT, Task, generate_tasks

DEFAULT_MODELS = [
    "qwen3.5:0.8b-bf16",
    "qwen3.5:0.8b-q8_0-local",
    "qwen3.5:0.8b-q4_k_m-local",
    "qwen3.5:0.8b-q3_k_m-local",
    "qwen3.5:0.8b-q2_k-local",
    "qwen3.5:4b",
]
WARMUP_PROMPT = "Inspection of PLC-1000: temp_inlet reads 20.0 C. Alert limit is 60 C."
GB = 1024**3
RELOAD_S = 0.5  # a request whose load time exceeds this had to (re)load the model


def hardware_info() -> dict:
    info = {"os": f"{platform.system()} {platform.release()}", "python": platform.python_version()}
    try:
        if platform.system() == "Windows":
            ps = (
                "$c=(Get-CimInstance Win32_Processor).Name;"
                "$r=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1);"
                "Write-Output \"$c|$r\""
            )
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30)
            cpu, ram = out.stdout.strip().split("|")
            info["cpu"], info["ram_gb"] = cpu.strip(), float(ram)
        else:
            info["cpu"] = platform.processor()
    except Exception:  # best effort; hardware is informational
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode == 0 and out.stdout.strip():
            info["gpu"] = out.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return info


def _pct(xs: list[bool]) -> float:
    return round(100 * sum(xs) / len(xs), 1) if xs else 0.0


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("error") is None]
    lat = sorted(max(0.0, r["wall_s"] - r.get("load_s", 0.0)) for r in ok)  # exclude model (re)load time
    tps = [r["tokens_per_s"] for r in ok if r["tokens_per_s"] > 0]
    out = {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "json_valid_pct": _pct([r["json_valid"] for r in rows]),
        "schema_valid_pct": _pct([r["schema_valid"] for r in rows]),
        "correct_pct": _pct([r["correct"] for r in rows]),
        "readings_ok_pct": _pct([r["readings_ok"] for r in rows]),
        "alert_ok_pct": _pct([r["alert_ok"] for r in rows]),
        "reloads": sum(1 for r in ok if r.get("load_s", 0) > RELOAD_S),
        "latency_median_s": round(statistics.median(lat), 3) if lat else None,
        "latency_p90_s": round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 3) if lat else None,
        "tokens_per_s_median": round(statistics.median(tps), 1) if tps else None,
    }
    for level in (1, 2, 3):
        out[f"correct_L{level}_pct"] = _pct([r["correct"] for r in rows if r["level"] == level])
    return out


def run_model(client: OllamaClient, model: str, tasks: list[Task], verbose: bool, seed: int) -> dict:
    file_size = client.file_size(model)
    if file_size is None:
        raise OllamaError(f"model {model!r} is not installed (see scripts/setup_models.py)")
    client.chat(model, SYSTEM_PROMPT, WARMUP_PROMPT, seed=seed)  # load + warm caches; not scored
    res = client.residency(model)

    rows: list[dict] = []
    for t in tasks:
        row: dict = {"task_id": t.task_id, "level": t.level, "error": None}
        try:
            g = client.chat(model, SYSTEM_PROMPT, t.prompt, seed=seed)
            s = score(g.text, t.expected)
            row.update(asdict(s), correct=s.correct, wall_s=round(g.wall_s, 3),
                       tokens_per_s=round(g.tokens_per_s, 1), eval_tokens=g.eval_tokens,
                       load_s=round(g.load_s, 3), output=g.text)
        except OllamaError as e:
            row.update(json_valid=False, schema_valid=False, device_ok=False, readings_ok=False,
                       max_ok=False, alert_ok=False, correct=False, wall_s=0.0, tokens_per_s=0.0,
                       eval_tokens=0, load_s=0.0, output="", error=str(e))
        rows.append(row)
        if verbose:
            mark = "PASS" if row["correct"] else "FAIL"
            print(f"  [{mark}] {t.task_id}  {row['wall_s']:.2f}s  {row['tokens_per_s']:.0f} tok/s", flush=True)
            if not row["correct"]:
                snippet = (row["output"] or row["error"] or "").replace("\n", " ")[:160]
                print(f"         expected max_c={t.expected['max_c']} alert={t.expected['alert']} | got: {snippet}")
    client.unload(model)
    return {
        "model": model,
        "file_size_gb": round(file_size / GB, 2),
        "loaded_size_gb": round(res.size_bytes / GB, 2) if res else None,
        "loaded_vram_gb": round(res.vram_bytes / GB, 2) if res else None,
        "summary": summarize(rows),
        "rows": rows,
    }


def markdown_table(results: dict) -> str:
    head = ("| Model | File GB | Loaded GB (VRAM) | JSON valid | Schema valid | Readings right | Alert right "
            "| Fully correct | L1 copy | L2 convert | L3 distractors | Median latency | Median tok/s | Reloads |")
    lines = [head, "|" + "---|" * 14]
    for m in results["models"]:
        s = m["summary"]
        lines.append(
            f"| {m['model']} | {m['file_size_gb']} | {m['loaded_size_gb']} ({m['loaded_vram_gb']}) "
            f"| {s['json_valid_pct']}% | {s['schema_valid_pct']}% | {s['readings_ok_pct']}% | {s['alert_ok_pct']}% "
            f"| {s['correct_pct']}% | {s['correct_L1_pct']}% | {s['correct_L2_pct']}% | {s['correct_L3_pct']}% "
            f"| {s['latency_median_s']} s | {s['tokens_per_s_median']} | {s['reloads']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Laptop small-model reliability benchmark (Ollama)")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--per-level", type=int, default=10, help="tasks per difficulty level (3 levels)")
    p.add_argument("--seed", type=int, default=7, help="task-set seed")
    p.add_argument("--out", default="results")
    p.add_argument("--demo", action="store_true", help="2 tasks per level, verbose, for a short recording")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    per_level = 2 if args.demo else args.per_level
    verbose = args.verbose or args.demo
    tasks = generate_tasks(per_level, args.seed)
    client = OllamaClient()

    results = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hardware": hardware_info(),
        "task_seed": args.seed,
        "tasks_per_level": per_level,
        "models": [],
    }
    print(f"Hardware: {results['hardware']}")
    print(f"{len(tasks)} tasks (seed {args.seed}), {len(args.models)} models\n")
    for model in args.models:
        print(f"== {model}", flush=True)
        try:
            results["models"].append(run_model(client, model, tasks, verbose, seed=0))
        except OllamaError as e:
            print(f"   skipped: {e}", file=sys.stderr)
            continue
        s = results["models"][-1]["summary"]
        print(f"   correct {s['correct_pct']}%  json {s['json_valid_pct']}%  "
              f"median {s['latency_median_s']}s  {s['tokens_per_s_median']} tok/s\n", flush=True)

    contended = [m["model"] for m in results["models"] if m["summary"]["reloads"] > 0]
    if contended:
        results["warning"] = ("model reloaded mid-run (another Ollama client competing for memory?): "
                              + ", ".join(contended) + ". Latency for these rows is not reliable.")
        print("WARNING: " + results["warning"], file=sys.stderr)
    if not results["models"]:
        print("No model ran. Is Ollama running and are the models installed?", file=sys.stderr)
        return 1
    table = markdown_table(results)
    print(table)
    if not args.demo:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (out / "results.md").write_text(table + "\n", encoding="utf-8")
        print(f"\nWrote {out / 'results.json'} and {out / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
