# Laptop small-model reliability benchmark

**Where does lower precision start to break a small language model on an ordinary laptop?**

This repo runs one small model (Qwen3.5 0.8B) at five weight precisions (16, 8, 4, 3 and 2 bits), plus a
larger 4-bit model (Qwen3.5 4B) as a reference, on a fixed synthetic task set, and measures three things for each:

- **Correctness of structured output**: does the model return valid JSON with the right values?
- **Latency and speed**: median and p90 time per answer, generated tokens per second.
- **Memory**: model file size and how much memory the loaded model takes (and how much of it sits on the GPU).

> Independent prototype built from public information. Not affiliated with, endorsed by, or reviewed by
> Literal Labs. No Literal Labs model or code is used here.

## Why this exists

Literal Labs builds models that are small enough to run on a phone, laptop or microcontroller, for example
Whittle 9B with ternary weights (every weight is -1, 0 or +1). The usual way to shrink a model is
post-training quantization: take a trained 16-bit model and round its weights to 8 or 4 bits. That saves
memory and time, but accuracy can fall off a cliff, and the cliff is easy to miss if you only look at a
chat demo. This benchmark makes the cliff visible on a task where a wrong answer is unambiguous, which is
the case for building the model to be low-precision from the start instead of rounding afterwards.

## The task set (synthetic, seeded, self-scoring)

Each task is a short maintenance note from an industrial device. The model must return:

```json
{"device_id": "PLC-4821", "readings_c": {"temp_inlet": 71.3, "temp_motor": 64.0}, "max_c": 71.3, "alert": true}
```

There are three difficulty levels, 10 tasks each by default:

| Level | What the model has to do |
|---|---|
| L1 copy | All temperatures are already in Celsius: copy them, take the max, compare with the limit |
| L2 convert | Some temperatures are in Fahrenheit and must be converted to Celsius (1 decimal place) |
| L3 distractors | As L2, plus a historical reading and a reading from another device that must be ignored |

The generator (`bench/tasks.py`) is seeded, so the same seed gives the same tasks on any machine, and every
task carries its own ground truth. Scoring (`bench/scoring.py`) is plain code: a task is **correct** only if
the JSON parses, matches the schema, has the right device, the exact set of sensors, every value within
0.15 °C, the right max and the right alert flag. Many readings are placed near the alert limit on purpose so
the alert decision is not a coin flip that happens to pass.

Generation settings are fixed: temperature 0, seed 0, thinking off, 2048-token context, 300-token cap.
Output is not grammar-constrained, so JSON validity is part of what is measured.

## How to run

Needs Python 3.10+, [Ollama](https://ollama.com) running locally, and `llama-quantize` from an official
[llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) (on Windows, `llama-<tag>-bin-win-cpu-x64.zip`,
28 MB; this run used b13815). No API keys, no Python dependencies outside the standard library.

```powershell
python scripts/setup_models.py --llama-quantize tools/llama-b13815/llama-quantize.exe
ollama pull qwen3.5:4b              # 4-bit reference model (3.3 GB), skip if you have it
python -m bench.run                 # full run: 30 tasks x 6 models, writes results/results.json and results/results.md
```

`setup_models.py` pulls `qwen3.5:0.8b-bf16` (1.77 GB), quantizes that one weights file to Q8_0, Q4_K_M,
Q3_K_M and Q2_K with `llama-quantize`, and imports each into Ollama with the original projector, renderer and
parser. Every precision level comes from the same weights, so precision is the only thing that changes.
(Ollama's own `create --quantize` only accepts safetensors imports, so it can't do this.)

Options: `--models a b c`, `--per-level N`, `--seed S`, `--out DIR`, `-v` to print each task.

### 2-minute demo (for a screen recording)

```powershell
python -m bench.run --demo --models qwen3.5:0.8b-bf16 qwen3.5:0.8b-q2_k-local
```

Runs 6 tasks (2 per level) on two precisions of the same model, prints PASS/FAIL per task with latency and
tokens/s, shows what the model got wrong, and ends with the comparison table. Nothing is written to disk.

### Tests

```powershell
pip install pytest
python -m pytest -q
```

The tests run offline: a fake Ollama server on localhost covers the success path, garbage output, a
malformed server response, an HTTP error, and Ollama being down. Task generation and scoring are tested
for determinism, ground-truth consistency and field-level error isolation.

## Results

Measured 2026-12-30 on a Windows 11 laptop: Intel Core i5-13450HX, 23.8 GB RAM, NVIDIA RTX 4050 Laptop GPU
(6 GB), Ollama 0.40.26, llama.cpp b13815 for quantization. 30 tasks per model, seed 7. Raw per-task output is
in [`results/results.json`](results/results.json).

| Model | Bits | File GB | Loaded GB | JSON valid | Alert right | Fully correct | L1 copy | L2 convert | L3 distractors | Median latency* | Median tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B bf16 | 16 | 1.64 | 1.65 | 96.7% | 46.7% | 23.3% | 70% | 0% | 0% | 0.75 s | 95 |
| Qwen3.5 0.8B Q8_0 | 8 | 0.97 | 1.00 | 96.7% | 50.0% | 23.3% | 70% | 0% | 0% | 0.53 s | 138 |
| Qwen3.5 0.8B Q4_K_M | 4 | 0.70 | 0.74 | 100% | 56.7% | 26.7% | 80% | 0% | 0% | 0.44 s | 172 |
| Qwen3.5 0.8B Q3_K_M | 3 | 0.64 | 0.68 | 100% | 63.3% | 20.0% | 60% | 0% | 0% | 0.45 s | 173 |
| **Qwen3.5 0.8B Q2_K** | **2** | **0.59** | **0.64** | **10.0%** | **0%** | **0%** | **0%** | **0%** | **0%** | 1.59 s† | 196 |
| Qwen3.5 4B Q4_K_M (reference) | 4 | 3.10 | 2.88 | 100% | 80.0% | 56.7% | 80% | 50% | 40% | 1.33 s | 56 |

\* Excludes model-load time. Every model ran fully on the GPU, with no other program using Ollama during
the run (0 reloads for every model). An earlier run made while another program was using Ollama gave exactly
the same accuracy for every model, as expected with greedy decoding and a fixed seed; only its latency differed.
† Slower only because the 2-bit model rambles until the 300-token cap instead of stopping.

### What it shows

1. **There is a cliff, not a slope.** From 16 bits down to 3 bits the 0.8B model's JSON stays valid
   (97-100%) and accuracy moves within noise (20-27% fully correct). At 2 bits it falls off: 10% valid JSON,
   0% correct, output like `{"max_c": "number", "readings_c": "number"} {" {" {"`. The 3-bit file is only 8%
   bigger than the 2-bit one.
2. **4 bits is free here, and faster.** Q4_K_M is 43% of the bf16 file size with no measurable loss on this
   task, and generates 1.8x faster (172 vs 95 tokens/s; median answer 0.44 s vs 0.75 s). Below 4 bits
   there is almost no further speed gain to trade for the lost accuracy.
3. **Precision isn't the only limit.** The 0.8B model can't do the Fahrenheit conversion at any precision
   (0% on L2 and L3, even at 16 bits). The 4B model at 4 bits (3.1 GB) gets 50% of those. Spending the memory
   on more parameters helped more than spending it on more bits per parameter.

**Why this matters for ternary models.** Point 1 says you can't simply round a model to about 2 bits; point 3
says more parameters at fewer bits is the better use of memory. Together they are the case for models
*trained* to be low-precision, such as ternary (-1/0/+1) weights, instead of rounded after training. Literal Labs
reports that Whittle 9B keeps about 97% of its 16-bit base model's benchmark scores at about 2.2 bits per weight
(2.53 GB file); this repo does not test that claim, it only shows why rounding a trained model to that precision
is not the way to get there. Whittle 9B is downloadable, but it needs Literal Labs' own llama.cpp fork and has only
been measured on Apple silicon, so measuring it on an x86 Windows laptop with this task set is the obvious next step.

## Limits (read before quoting numbers)

- **Small sample.** 30 tasks per model. A difference of one or two tasks (3-7 points) is noise.
- **One model family, one task type.** Qwen3.5 0.8B and 4B on one extraction task. Other models and other
  tasks will break at different points.
- **Post-training rounding only.** Every low-bit model here is a rounded copy of a 16-bit model (llama.cpp
  K-quants, no importance matrix). Models trained to be low-precision from the start, such as ternary
  models, are exactly what this does *not* test; it shows the problem they are built to avoid.
- **One laptop, GPU offload on, shared Ollama.** Latency and memory depend on Ollama's version, drivers,
  thermals and what else is running. Latency here excludes model-load time (Ollama reports it per request),
  and the Reloads column counts requests where the model had to be reloaded, which happens when another
  program uses Ollama at the same time. Numbers are for comparing rows within one run, not across machines.
- **Synthetic data.** The notes are templated, not real maintenance logs.

## Layout

```
bench/tasks.py          seeded task generator with ground truth
bench/scoring.py        JSON extraction and field-level scoring
bench/ollama_client.py  stdlib HTTP client for Ollama (timeouts, one retry on connection errors)
bench/run.py            CLI: runs models, summarises, writes results
scripts/setup_models.py pulls the bf16 model, quantizes it with llama-quantize, imports into Ollama
tests/                  offline tests
results/                committed results of the run reported above
```

## License

MIT for this code. The models are subject to their own licences (Qwen3.5: Apache 2.0).
