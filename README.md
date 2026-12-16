# inspectai

Watch **CPU, memory and GPU usage while specific lines of a Python file run**, live, in a separate terminal window.

```bash
pip install inspectai            # add [gpu] for NVIDIA GPUs: pip install "inspectai[gpu]"
inspectai watch 120 135 train.py # lines 120 to 135 of train.py
python train.py                  # run your script exactly as you normally would
```

As soon as execution reaches line 120, a new terminal window shows the process's CPU, memory (RSS) and GPU usage, updating every 0.1 s, until execution leaves line 135. When it leaves, you get a summary: time spent in the lines, average and peak CPU, peak memory and how much memory the lines added, and peak GPU memory.

![inspectai viewer window](docs/screenshot.png)

## How it works

1. `inspectai watch FROM TO FILE` saves the range in `~/.inspectai/watches.json` and drops a one-line start-up hook (`inspectai-hook.pth`) into the site-packages of the Python environment inspectai is installed in. It then opens the viewer in a new terminal window.
2. When any Python process in that environment starts, the hook checks for watches. If there are none it does nothing else. If there are, it starts a line tracer that only listens to code from the watched file.
3. When the tracer sees a watched line run, a background thread starts sampling the process with [psutil](https://github.com/giampaolo/psutil) (and NVML for NVIDIA GPUs) and appends the samples to `~/.inspectai/events.jsonl`.
4. The viewer (`inspectai view`) follows that file and draws the dashboard. If no viewer is open when the lines are reached, the script opens one.

On Python 3.12+ the tracer uses `sys.monitoring`: line events are switched on only for functions in the watched file that overlap the range, and lines that keep repeating without changing anything (a hot loop inside the range) are silenced until the next enter or leave. In practice the overhead is close to zero. On Python 3.10 and 3.11 it falls back to `sys.settrace`, which is much slower for tight loops (see Limits).

## Commands

| Command | What it does |
| --- | --- |
| `inspectai watch FROM TO FILE` | Watch a range (`FILE FROM TO` works too). Options: `--label NAME`, `--no-window` (never open a window), `--here` (show the viewer in this terminal). |
| `inspectai list` | List watched ranges and their ids. |
| `inspectai remove ID` | Stop watching a range. |
| `inspectai clear [--events] [--unhook]` | Remove all watches; optionally delete the event log and the start-up hook. |
| `inspectai view [--plain] [--all]` | Open the viewer in the current terminal. `--plain` prints one line per event (good for logs and SSH). `--all` replays old events. |
| `inspectai run [-l FROM TO] script.py [args]` | Run a script with watching on, without the start-up hook. Useful when site-packages is read-only. |
| `inspectai hook install/uninstall/status` | Manage the start-up hook by hand. |
| `inspectai lineage run/show/list/watch/unwatch` | Record and show agent call lineage (see below). |
| `inspectai model PATH` | Inspect a model file in one command: storage, architecture, weight statistics and decode speed (see below). |
| `inspectai doctor` | Show what works on this machine: tracing backend, hook, GPU, terminal. |

Environment variables: `INSPECTAI_HOME` (data directory), `INSPECTAI_DISABLE=1` (turn the hook off for one run), `INSPECTAI_NO_WINDOW=1` (never open windows), `INSPECTAI_INTERVAL` (seconds between samples, default `0.1`), `INSPECTAI_TERMINAL` (terminal program to use on Linux).

## What counts as "inside the lines"

* The range starts when any line in it runs, and ends when the same function runs a line outside the range, returns, yields, or is unwound by an exception.
* Everything called from inside the range counts as inside, including other files and C extensions. If line 125 calls `model.fit()`, all of `fit()` is measured.
* A loop that enters and leaves the range on every iteration is one session; the *Hits* column counts the entries. A new session starts once execution has stayed outside the range for longer than one sample interval.
* Each process gets its own sessions, so `multiprocessing` and DataLoader workers that run the lines show up as separate rows.

## Limits

* **Usage is per process, not per line.** psutil and NVML report what the whole process is using. While the lines run, that is mostly them, but other threads in the same process are included.
* **Sampling resolution is 0.1 s.** Lines that finish faster still get an accurate duration, but CPU and memory are only as good as the samples around them. Short memory spikes between samples are missed (the peak is the highest sample).
* **Busy pure-Python code delays samples.** The sampler is a thread in your process, so it needs the GIL. When the watched lines run a tight pure-Python loop, samples may arrive every 0.2 to 0.4 s instead of every 0.1 s. Durations and the average CPU in the summary stay accurate because they are measured from timestamps and CPU-time counters, not from the number of samples. NumPy, PyTorch and other C or GPU code release the GIL and are not affected.
* **GPU support is NVIDIA only**, through NVML (`pip install "inspectai[gpu]"`). GPU utilization is per device (NVML does not split it by process); GPU memory is per process where the driver reports it. If PyTorch is already using CUDA, the memory held by its allocator is shown as well. AMD and Apple GPUs are not supported yet.
* **Python only.** The start-up hook runs in the Python environment inspectai is installed in. Install inspectai in the same virtualenv or conda env as your script. Python started with `-S` skips `.pth` hooks; use `inspectai run` there.
* **Python 3.10 and 3.11 are slower.** They have no `sys.monitoring`, so `sys.settrace` is used. It can make tight pure-Python loops in the watched file several times slower (C and GPU code is unaffected), and it cannot be combined with debuggers or coverage, which use the same hook.
* **Other tracing tools.** On 3.12+ inspectai takes its own `sys.monitoring` tool id, so it works next to debuggers and coverage; when it re-arms silenced lines it calls `sys.monitoring.restart_events()`, which also re-arms events those tools had silenced (harmless but slightly more work for them).
* **New terminal windows** open with Windows Console, macOS Terminal.app, or the first terminal found on Linux (gnome-terminal, konsole, xfce4-terminal, kitty, alacritty, wezterm, foot, tilix, x-terminal-emulator, xterm). Over SSH or with no desktop, run `inspectai view` in a second terminal or tmux pane instead.
* Watches are read when a process starts; adding a watch does not affect scripts that are already running.

## Agent call lineage

For agentic programs, `inspectai lineage` records **which agent called which, when, with what arguments, what it returned, how long it took and how much memory it added**, then shows it as a tree.

```bash
inspectai lineage run my_agents.py            # run and print the call tree at the end
inspectai lineage run --window my_agents.py   # watch the tree grow live in a new terminal window
inspectai lineage show                        # show the latest run again
inspectai lineage show --timeline             # flat, time-ordered "A → B" list of calls and returns
inspectai lineage show --full                 # every argument and result on its own line
inspectai lineage show --json                 # nested JSON for other tools
inspectai lineage list                        # earlier runs
```

![inspectai lineage tree](docs/lineage.png)

Which functions count as agents:

* By default, methods named `run`, `arun`, `invoke`, `ainvoke`, `step` or `__call__` on classes whose name ends in `Agent`.
* Add your own with `-a PATTERN`, a glob on `Class.method` or `module.Class.method`, for example `-a "*Planner.plan" -a "tools.*"`. `--no-defaults` drops the default patterns.
* Or mark functions in code; this costs nothing when recording is off:

  ```python
  import inspectai

  @inspectai.agent("planner")
  async def plan(goal): ...
  ```

An agent's name is its `name` attribute if it has one, otherwise its class name. Arguments and results are shortened with `reprlib` (`--max-len`, default 200 characters). The parent of each call is tracked with a context variable, so it stays right across `asyncio.gather`, tasks, threads and `ThreadPoolExecutor`.

To record without changing how you start your program, use the start-up hook: `inspectai lineage watch -a PATTERN` records every Python process in the environment (only processes that actually call an agent leave a run file), and `inspectai lineage unwatch` turns it off.

Try it on the included demo, an orchestrator that calls a researcher and a writer with mock data and no real model:

```bash
inspectai lineage run examples/agents_demo.py
inspectai lineage run -a "*search_tool" examples/agents_demo.py --async
```

### Trace a mock request through a running system

If your agents run behind a web service, start the service with recording on, then send it a mock request through inspectai. You get back the response and the tree of every agent call that request caused, including calls into other services.

```bash
# terminal 1: start the system as usual, prefixed with `inspectai lineage serve --`
inspectai lineage serve -- uvicorn app:app --port 8000
inspectai lineage serve -- gunicorn app:app          # or flask run, python manage.py runserver, python server.py ...

# terminal 2: send a mock request and see its lineage
inspectai lineage request http://127.0.0.1:8000/tasks -d '{"goal": "Brief on battery storage", "topics": ["cost", "grid"]}'
inspectai lineage request http://127.0.0.1:8000/tasks -d @mock_request.json --window   # live tree in a new window
inspectai lineage traces                             # earlier traced requests
inspectai lineage show --trace 428ae103457f          # show one again (--timeline, --full, --json work too)
```

```
agent calls  trace 428ae103457f
└── mock request POST http://127.0.0.1:8000/tasks(body={'goal': 'Brief on battery storage', …})  → HTTP 200: {...}  523 ms
    └── request POST /tasks  → HTTP 200  476 ms  pid 1031
        └── orchestrator OrchestratorAgent.run(task=Task(goal='Brief on battery storage', …))  → {...}  415 ms
            ├── researcher ResearchAgent.run(topic='cost')  → {...}  101 ms
            ├── researcher ResearchAgent.run(topic='grid')  → {...}  101 ms
            └── request POST /agents/write  → HTTP 200  204 ms
                └── writer WriterAgent.run(notes=[...], audience='investors')  → '...'  201 ms
```

**The lineage comes back inside the response.** `lineage request` sends a small lineage record with the request (the `X-Inspectai-Lineage` header, or a `"_lineage"` field in the JSON body with `--carry body`). Every agent adds an entry for itself (name, input and output previews, timing, status, service), passes the record to the agents it calls, merges what they send back, and returns it with its response. The tree is built from the response alone, so it works across machines, containers and languages without shared files. The record is capped at 4 KB (`--budget`): previews are dropped first, then the oldest finished entries, and the tree says how many were dropped. The format is short enough to put in a prompt: see [docs/lineage-payload.md](docs/lineage-payload.md).

* **Python services** started with `lineage serve` do this automatically (`--no-files` to keep nothing on disk).
* **Services in other languages or hosted agents** follow five simple rules; `examples/foreign_agent.py` does it in about 20 lines of standard-library Python, without inspectai.
* **LLM agents**: `--instruct FIELD` appends instructions to that field of the JSON body, telling the model to add itself to `_lineage`, pass it and the same instructions to every agent it calls, and return it. inspectai also finds the record inside a text answer. This depends on the model following instructions.
* **Queues and custom RPC**: `inspectai.carry.attach(message)`, `carry.continue_from(message)` and `carry.merge_from(reply)`.

If no record comes back, `lineage request` falls back to the run files written by services on the same machine.

How it works inside Python services: `lineage request` adds `X-Inspectai-Trace` and `X-Inspectai-Parent` headers. Inside the system, inspectai hooks **FastAPI/Starlette, Flask and Django** (WSGI and ASGI) when they are imported, without code changes, and records the agent calls made while handling a traced request. Outgoing calls made with **requests, httpx or aiohttp** pass the headers on, so agent services that call each other end up in one tree, as long as each of them runs under `lineage serve`. Forked workers (gunicorn, multiprocessing) are recorded too. Other frameworks can wrap their app with `inspectai.webtrace.asgi_middleware(app)` or `wsgi_middleware(app)`.

By default only requests sent by `lineage request` are recorded, so normal traffic is not. `--all-requests` traces every request, and `--all-calls` also records agent calls made outside requests (background jobs).

Try it with the included mock service (`pip install fastapi uvicorn requests`):

```bash
cd examples && inspectai lineage serve -- uvicorn agent_service:app --port 8000
inspectai lineage request http://127.0.0.1:8000/tasks -d '{"goal": "x", "topics": ["a", "b"]}'
```

Lineage limits:

* Memory and CPU per call are process-wide before/after differences, so calls that run at the same time share them.
* Automatic propagation needs Python with inspectai installed. Other agents must follow the payload rules themselves (by code, or by prompt for LLM agents).
* Queues (Celery, RQ, Kafka) are not hooked automatically yet; use `carry.attach` / `carry.continue_from`. Work that finishes after the response was sent (background jobs) can't be in the returned record; it is still in the run files when they are on.
* The 4 KB cap means very large workflows lose detail: previews first, then the oldest finished leaf entries.
* On Python 3.10 and 3.11, pattern tracking uses `sys.setprofile`: async functions need the `@inspectai.agent` decorator, exceptions are recorded without their type, and every Python call pays a small cost while recording.

## Testing with real agents

The examples in [`examples/real_agents/`](examples/real_agents) are real multi-agent programs. Each shows the agent tree with inspectai. They need an account with the model provider; everything else is copy and paste. The test suite runs the same examples offline against fake models, so you can check your setup without spending tokens: `pytest tests/test_real_agents.py`.

What inspectai can see depends on where the agents run:

| Agents | Where they run | How inspectai sees them |
| --- | --- | --- |
| Your own Python agents calling the Claude API or the OpenAI API | Your Python process | Automatically, by tracing the agent functions and the SDK's `create` calls |
| Claude Agent SDK (Claude Code) subagents and tools | Inside the Claude Code process | Through the SDK's hooks: `lineage_hooks()` |
| OpenAI Agents SDK agents, tools and handoffs | Your Python process | Through the SDK's tracing: `openai_agents.install()` |
| OpenAI Codex CLI | Its own program | Through its `codex exec --json` events: `run_codex()` |
| Agents behind HTTP services (any language) | Other processes or machines | The lineage record that travels with the request (see [above](#trace-a-mock-request-through-a-running-system)) |

### Claude API (Anthropic Python SDK)

[`claude_api_agents.py`](examples/real_agents/claude_api_agents.py): an orchestrator calls a researcher twice and then a writer. Each agent makes a real call to Claude (`claude-opus-5-5`).

```bash
pip install "inspectai[claude]"
ant auth login                      # or: export ANTHROPIC_API_KEY=...
cd examples/real_agents
inspectai lineage run -a "*Messages.create=claude call" claude_api_agents.py
```

`-a "*Messages.create=claude call"` also records every request to Claude, with its model, prompt and answer, under the agent that made it. `=claude call` sets the name shown in the tree. Without it, you see only the agents.

```
agent calls  run 20261216-225558-1859-a692  claude_api_agents.py
└── +  0.000s orchestrator OrchestratorAgent.run(goal='Brief on battery storage', topics=[…])  → 'Battery storage …'  14.2 s
    ├── +  0.000s researcher ResearchAgent.run(topic='lithium-ion cost trends')  → '- Pack prices fell …'  4.1 s
    │   └── +  0.001s claude call Messages.create(max_tokens=16000, messages=[{'content': 'Key facts about: …)  → '- Pack prices fell …'  4.1 s
    ├── +  4.100s researcher ResearchAgent.run(topic='grid-scale storage')  → '- …'  3.9 s
    │   └── +  4.101s claude call Messages.create(…)  → '- …'  3.9 s
    └── +  8.000s writer WriterAgent.run(notes=[…], audience='investors')  → 'Battery storage …'  6.2 s
        └── +  8.001s claude call Messages.create(…)  → 'Battery storage …'  6.2 s
```

The same works for the OpenAI Python SDK: `-a "*Completions.create=gpt call" -a "*Responses.create=gpt call"`.

### Claude Agent SDK (Claude Code subagents)

[`claude_agent_sdk_agents.py`](examples/real_agents/claude_agent_sdk_agents.py): one agent delegates to a `researcher` subagent and a `writer` subagent. Subagents and tools run inside Claude Code, so pass inspectai's hooks to the SDK:

```python
from inspectai.integrations.claude_agent_sdk import lineage_hooks

options = ClaudeAgentOptions(agents={...}, hooks=lineage_hooks(name="orchestrator"))
```

```bash
pip install "inspectai[claude]"
ant auth login                      # or: export ANTHROPIC_API_KEY=...
inspectai lineage run claude_agent_sdk_agents.py
```

The tree shows the main agent, each `spawn <subagent>` call, the subagent under it, and every tool call (`WebSearch`, `Bash`, `Read`, …) under the agent that made it, with inputs, results and timing. `lineage_hooks(tools=False)` shows only agents. To keep your own hooks, pass them in: `lineage_hooks(existing=my_hooks)`.

### OpenAI Agents SDK

[`openai_agents_sdk.py`](examples/real_agents/openai_agents_sdk.py): a triage agent hands off to an orders agent, which calls a `lookup_order` tool.

```python
from inspectai.integrations import openai_agents

openai_agents.install(model_calls=True)   # model_calls: also show each model request
```

```bash
pip install "inspectai[openai]"
export OPENAI_API_KEY=...
inspectai lineage run openai_agents_sdk.py
```

The tree shows the workflow, each agent, handoffs (`handoff → orders agent`), tool calls with their input and output, and with `model_calls=True` every model request. The SDK's own tracing to the OpenAI dashboard keeps working next to it.

### OpenAI Codex CLI

[`codex_agent.py`](examples/real_agents/codex_agent.py): an orchestrator gives two tasks to Codex. Codex is a separate program, so call it through `run_codex()`. It runs `codex exec --json` and records each command, file change, tool call and message as a child of the Codex node.

```python
from inspectai.integrations.codex import run_codex

answer = run_codex("Summarize this repository", cwd="path/to/repo", args=["--skip-git-repo-check"])
```

```bash
npm install -g @openai/codex && codex login
pip install inspectai
inspectai lineage run codex_agent.py
```

`codex exec` is read-only by default. Pass `args=["--sandbox", "workspace-write"]` to let it edit files.

### Agents behind an HTTP service

If your agents (Claude, OpenAI or anything else) run behind a web service, start it with `inspectai lineage serve -- …` and send a mock request with `inspectai lineage request URL -d '{...}'`, as described [above](#trace-a-mock-request-through-a-running-system). For LLM agents you can't change, `--carry body --instruct FIELD` asks the model itself to fill in the lineage record. How reliable that is depends on the model.

### Watching resource usage of a real agent run

Line watching works on any of these scripts too. For example, `inspectai watch 51 52 claude_api_agents.py` watches the orchestrator's lines, then `python claude_api_agents.py`. The numbers are for your Python process. Work done by Claude, OpenAI or Codex runs elsewhere (on the provider's servers or in the Codex process), so it shows up as time, not as CPU or memory.

## Model inspection

One command prints a structured report for a local model file:

```bash
inspectai model ./gpt2/model.safetensors        # or a .gguf, .onnx, .pt/.pth/.bin, .npy/.npz file, or a model folder
inspectai model ./gpt2 --json > report.json      # every number as JSON
inspectai model ./gpt2 --codec my_codec.py       # also benchmark your own weight codec
```

![inspectai model report](docs/model-report.svg)

The report has six panels:

| Panel | What it shows |
| --- | --- |
| **Model** | Path, format, architecture name, parameter count, tensor count, number of layers, size on disk and bits per parameter. |
| **Machine** | Platform string (e.g. `macOS-15.7.4-arm64-arm-64bit`), processor, cores, RAM, GPU, Python and NumPy versions. |
| **Storage** | Bytes per storage type (F16, BF16, Q8_0, Q4_K ...), header overhead, the size of the same model at FP32/FP16/INT8/INT4, and projected compressed INT8 sizes (entropy bound, Huffman, INT4/INT8 bitmap). |
| **Architecture** | Settings from `config.json` or the GGUF metadata (ONNX: producer, opset, operator counts), where the parameters are (embedding, attention, MLP, norm, head), a per-layer table with each layer's share, the largest tensors with their shapes, and the most common shapes. |
| **Weights** | The weights as INT8 codes: zero fraction, spread, an INT8 histogram, entropy in bits per weight, an exact Huffman projection (bits per weight, saving, max code length limited to 15 bits, codebook symbols and bytes, lookup table bytes), and an exact INT4/INT8 bitmap projection (fraction of weights that fit in signed INT4, predicted bits per weight and saving). |
| **Decoding speed** | For each decoder: bits per weight, saving against INT8, decoder metadata bytes, median decode time, million weights per second, the projected time to decode **all** the model's weights, whether the decode is exact, and whether throughput scales linearly. |

### How the numbers are made

- **Reading.** Safetensors, GGUF and `.npy/.npz` files are read with NumPy only, memory-mapped, so a big model is not loaded into memory. ONNX needs `pip install onnx`; PyTorch checkpoints need `torch` (converting to safetensors first is the light option). GGUF values are decoded for F32, F16, BF16, I8 and Q8_0; for other quantized types (Q4_K, IQ2 ...) the layout, shapes and storage are exact but the weight panels are skipped for those tensors.
- **INT8 codes.** Weights already stored as int8 (Q8_0, I8) are used as stored. Float weights are quantized per tensor with a symmetric scale (`max|w| / 127`). The histogram uses 20,000,000 weights sampled evenly from every tensor (`--sample N` to change, `--full` to read all of them).
- **Decode benchmark.** The first 1,000,000 weights of the checkpoint in file order (`--bench-weights N`), so the ordering is real, not synthetic. Each decoder encodes them once, then decodes them `--repeat` times (default 7) and the median is reported. Built-in decoders: a raw copy (the baseline), the INT4/INT8 bitmap codec (one bitmap bit per weight, packed INT4 stream, raw INT8 stream, 12-byte header), zlib, lzma, bz2, and zstd when `zstandard` is installed. All run on one CPU thread.
- **Linear scaling.** Each decoder is also timed on N/8, N/4, N/2 and N weights. Throughput is called linear when the throughput at N stays within 15% of the throughput at N/8. The panel also shows the fitted fixed cost and nanoseconds per weight.
- **Huffman.** The Huffman figures are exact sizes from the histogram (codes limited to 15 bits, canonical codebook of 256 length bytes, 12-bit lookup table). Huffman decode speed is not measured, because a pure-Python Huffman decoder would only measure Python. Plug in your own decoder to time it.

This measures how fast weights can be **decoded**, not how fast the model generates tokens.

### Benchmark your own codec

Write a Python file with an `encode` and a `decode` function and pass it with `--codec` (repeat the flag for several codecs):

```python
# my_codec.py
import numpy as np

name = "my codec"                      # optional

def encode(q: np.ndarray) -> bytes:   # q is a 1-D int8 array
    ...

def decode(data: bytes, n: int) -> np.ndarray:  # must give back the same int8 array
    ...

def metadata_bytes(data: bytes) -> int:          # optional: codebook, tables, headers
    ...
```

Your codec shows up as a row in the **Decoding speed** panel, with the exactness check and the scaling test. [`examples/models/my_codec.py`](examples/models/my_codec.py) is a working example (delta coding + zlib).

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--json` | | Print the whole report as JSON instead of the panels. |
| `--save FILE` | | Also write the JSON report to a file. |
| `--sample N` | 20,000,000 | Weights sampled for the histogram and projections. |
| `--full` | | Read every weight. |
| `--bench-weights N` | 1,000,000 | Weights decoded in the speed test. |
| `--repeat R` | 7 | Decode runs per codec; the median is shown. |
| `--codec FILE.py` | | Add your own codec (repeatable). |
| `--no-bench` | | Skip the speed test. |
| `--top N` | 15 | Number of largest tensors to list. |
| `--max-layers N` | 40 | Layers shown before the per-layer table is folded. |

## Uninstalling

```bash
inspectai clear --events --unhook
inspectai lineage unwatch
pip uninstall inspectai
```

If you uninstall first, the leftover `inspectai-hook.pth` file does nothing and prints nothing; you can delete it from site-packages by hand.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests run on Python 3.10 to 3.13 on Linux, macOS and Windows (see `.github/workflows/ci.yml`).

## License

MIT
