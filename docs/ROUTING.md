# Model Routing

Cora's model-routing plan is generated from benchmarks for the current Ollama
host. It pins model contexts, chooses among configured profiles, and can keep
compatible models resident when the measured VRAM budget allows. Without a
usable plan, calls continue through the configured legacy routes.

## Commands

Run commands from the repository root with the project's Python environment.
The Windows launcher runs the preview, prompts before measuring, then optimizes
and verifies the resulting plan:

```bat
.\run_model_optimizer.bat
.venv\Scripts\python.exe -m src.llm.model_routing show
.venv\Scripts\python.exe -m src.llm.model_routing verify
```

On macOS and Linux, use the virtual-environment interpreter directly. Preview
first; `--yes` starts the live benchmark and plan generation:

```bash
.venv/bin/python -m src.llm.model_routing optimize --dry-run
.venv/bin/python -m src.llm.model_routing optimize --yes --vram-percent 85
.venv/bin/python -m src.llm.model_routing show
.venv/bin/python -m src.llm.model_routing verify
```

Individual commands are also available on Windows:

```bat
.venv\Scripts\python.exe -m src.llm.model_routing optimize --dry-run
.venv\Scripts\python.exe -m src.llm.model_routing optimize --yes
.venv\Scripts\python.exe -m src.llm.model_routing show
.venv\Scripts\python.exe -m src.llm.model_routing simulate
.venv\Scripts\python.exe -m src.llm.model_routing verify
```

`optimize` measures installed models and writes a host-specific plan. It is a
live operation: it calls Ollama and may load models. Review its preview and
pass `--yes` to perform optimization. `--force` is required to proceed when
models are already resident or jobs are running. `--dry-run` does not perform
measurements. Use `--host URL` to select an Ollama server, `--vram-mb N` to
provide total VRAM explicitly, `--vram-percent N` to cap usable VRAM, and
`--headroom-mb N` to choose the fallback reserve.

The optimizer uses Ollama's API and does not require CUDA. `nvidia-smi` is an
optional source for NVIDIA VRAM totals and idle usage; without it, including on
Apple Silicon and other non-NVIDIA systems, the optimizer uses empirical
measurement. You can set `--vram-mb N` when you want to provide the budget
explicitly.

`show` prints the effective plan and routing choices without changing the
host. `verify` checks the plan against the live Ollama host and is not an
offline test. Use it after changing installed models or relevant hardware.

## Model metrics CSV

`optimize`, `compile --from-measurements`, and `show` also write
`data/routing/<host_id>/model_metric.csv` — one row per benchmarked model,
for comparing models when choosing bindings (for example, sharing one model
between the tools and vision profiles):

| Column | Meaning |
|--------|---------|
| `model` | Ollama model name (normalized `name:tag`) |
| `vram_gb` | Measured VRAM footprint in GB after a real generation |
| `load_s` | Cold load time in seconds |
| `tok_s` | Decode tokens/second (median of benchmark runs) |
| `params_b` | Parameter count (from `/api/show`, e.g. `8B`); blank if unknown |
| `ctx` | Context used for the benchmark (the plan's floor context) |
| `gpu_pct` / `cpu_pct` | Share of the model's footprint in VRAM vs CPU, as `ollama ps` reports it |
| `tools` / `vision` / `thinking` / `audio` | Capability probe results (`yes`/`no`, blank if unprobed) |
| `completion` | Whether the model can complete text (`no` for embedding-only models) |

The CSV is rebuilt from the latest `measurements.json`; running `show`
refreshes it without touching the host. GPU/CPU percentages come from the
post-generation `/api/ps` snapshot, matching `ollama ps`.

`simulate` is offline and does not contact Ollama, launch a browser, or use the
GPU. It replays profile labels from `--log PATH` when a JSONL trace exists,
otherwise it runs a canonical analysis/synthesis turn. Its fake host models
measured context-specific GPU footprints, load times, residency, LRU eviction,
and Ollama-like `/api/ps` state. To test another total VRAM size while retaining
the plan's reserve and cap, use:

```bat
.venv\Scripts\python.exe -m src.llm.model_routing simulate --vram-mb 16384
.venv\Scripts\python.exe -m src.llm.model_routing simulate --log data\llm_traces.jsonl --vram-mb 8192
```

On macOS and Linux, use POSIX paths:

```bash
.venv/bin/python -m src.llm.model_routing simulate --vram-mb 16384
.venv/bin/python -m src.llm.model_routing simulate --log data/llm_traces.jsonl --vram-mb 8192
```

Simulation results are estimates from the plan's measurements, not a
substitute for `verify` on the actual host. Older plans without per-context
footprint data use their recorded model size and context, with a conservative
default context when those are absent.

## Reading The Plan

`resident_set` contains the models selected for co-residency at their pinned
contexts. A workhorse may serve compatible analysis steps when the profile's
accept list allows it. The plan does not infer compatibility from speed alone:
tool, thinking, modality, quality-gate, and scope constraints still apply.
`show` includes a transition table to make the expected warm/cold behavior
visible. A `simulate` trace reports the selected model, context, evictions,
and resident models after each call.

Hand edits belong in `config/routing_overrides.json`, not in the generated
host plan. Overrides can pin contexts, resident models, and profile choices;
invalid entries are ignored with a warning. Re-run `optimize` after changing
model bindings or replacing a model, then inspect with `show` and `simulate`
before using `verify`.

## Small Cards And Laptops

An 8 GB card may not fit both analysis and synthesis models at useful contexts.
The expected policy is then a valid analysis-focused resident set, with a
synthesis load when an answer is needed. Expect that transition to cost the
measured cold-load time; prewarming can move the delay into an idle gap, but it
cannot make an oversized pair co-resident. Compare candidate contexts and
load costs with `simulate --vram-mb 8192` before accepting a plan.

Quantized KV cache can reduce context-dependent VRAM use on supported Ollama
builds. For example, `OLLAMA_FLASH_ATTENTION=1` enables flash attention and
`OLLAMA_KV_CACHE_TYPE=q8_0` selects an 8-bit KV cache when supported. Measure
again after changing server settings; do not assume the same footprints. Keep
`OLLAMA_NUM_PARALLEL=1` when predictable per-model memory is more important
than parallel throughput, and set `OLLAMA_MAX_LOADED_MODELS` high enough for
the planned resident set. Ollama's server-side cap and available VRAM still
constrain actual residency.

iGPU and CPU-only systems may not expose a discrete VRAM total. The optimizer
can use its empirical loading path instead; when empirical detection is not
available, provide `--vram-mb N` and `--headroom-mb N` explicitly. On an
AMD host without NVIDIA tooling, explicit sizing or empirical detection avoids
depending on `nvidia-smi`. Partial GPU offload is measured as GPU memory use;
the simulator uses `size_vram_mb` when available and never treats a partially
offloaded model as fully GPU-resident evidence by itself.

## Trace Files

Set `CORA_TRACE_LLM=1` to print each `llm_call` prompt and reply to the
console. Prompt and system blocks are clipped to 4,000 characters each,
keeping their beginning and end; replies are clipped to 1,200 characters.
Set `CORA_TRACE_LABEL` to an optional route substring (for example,
`analysis` or `synthesis`) to limit console output to matching calls. These
settings are read at startup, so restart the app after changing them.

Set `CORA_TRACE_FILE` to a JSONL path to retain call metadata for trace replay
and optimizer context-floor estimates. `CORA_TRACE_PROMPTS=1` enables full
prompt and system-body capture in that file, and
`CORA_TRACE_ANALYSIS_PROMPTS=1` opts in to retaining analysis prompt and
system bodies. The default trace path, when enabled without an explicit file,
is `data/llm_traces.jsonl`.

Console traces and prompt-capture files can contain personal or sensitive
information. Keep them local and protected; leave `CORA_TRACE_PROMPTS` unset
unless persistent full-prompt capture is specifically needed.
