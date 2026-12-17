# inspectai

Watch **CPU, memory and GPU usage while specific lines of a Python file run**, live, in a separate terminal window.

```bash
inspectai watch 120 135 train.py # lines 120 to 135 of train.py
python train.py                  # run your script exactly as you normally would
```

As soon as execution reaches line 120, a new terminal window shows the process's CPU, memory (RSS) and GPU usage, updating every 0.1 s, until execution leaves line 135. When it leaves, you get a summary: time spent in the lines, average and peak CPU, peak memory and how much memory the lines added, and peak GPU memory.

![inspectai viewer window](https://raw.githubusercontent.com/tahseenadit/inspectai/main/docs/screenshot.png)

## Install

inspectai is **not on PyPI yet**, so `pip install inspectai` will not find it. Install it from GitHub or from a clone. It needs Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip                   # old pip versions can fail on this project's packaging

# Option 1: straight from GitHub
pip install "git+https://github.com/tahseenadit/inspectai.git"

# Option 2: from a clone (editable, picks up your changes)
git clone https://github.com/tahseenadit/inspectai.git
cd inspectai
pip install -e .

inspectai --version   # check it worked
```

Optional extras go in square brackets, the same way for both options:

| Extra | For | From GitHub | From a clone |
| --- | --- | --- | --- |
| `gpu` | NVIDIA GPU monitoring | `pip install "inspectai[gpu] @ git+https://github.com/tahseenadit/inspectai.git"` | `pip install -e ".[gpu]"` |
| `claude` | Claude API and Claude Agent SDK examples | `pip install "inspectai[claude] @ git+https://github.com/tahseenadit/inspectai.git"` | `pip install -e ".[claude]"` |
| `openai` | OpenAI Agents SDK example | `pip install "inspectai[openai] @ git+https://github.com/tahseenadit/inspectai.git"` | `pip install -e ".[openai]"` |
| `gguf`, `onnx`, `torch` | Reading more model formats with `inspectai model` (`torch` plus `pip install transformers` also enables `--run`) | `pip install "inspectai[gguf,onnx] @ git+https://github.com/tahseenadit/inspectai.git"` | `pip install -e ".[gguf,onnx]"` |
| `hf` | `inspectai model gpt2`: download a model by its Hugging Face id | `pip install "inspectai[hf] @ git+https://github.com/tahseenadit/inspectai.git"` | `pip install -e ".[hf]"` |

Several extras can be combined: `pip install -e ".[gpu,claude,gguf]"`.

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
| `inspectai model PATH` | Inspect a model file in one command: storage, architecture, weights and decoding speed of its own format (see below). |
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
* **GPU support is NVIDIA only**, through NVML (the `gpu` extra, see [Install](#install)). GPU utilization is per device (NVML does not split it by process); GPU memory is per process where the driver reports it. If PyTorch is already using CUDA, the memory held by its allocator is shown as well. AMD and Apple GPUs are not supported yet.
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

![inspectai lineage tree](https://raw.githubusercontent.com/tahseenadit/inspectai/main/docs/lineage.png)

Which functions count as agents:

* By default, methods named `run`, `arun`, `invoke`, `ainvoke`, `step` or `__call__` on classes whose name ends in `Agent`.
* Add your own with `-a PATTERN`, a glob on `Class.method` or `module.Class.method`, for example `-a "*Planner.plan" -a "tools.*"`. `--no-defaults` drops the default patterns.
* Or mark functions in code; this costs nothing when recording is off:

  ```python
  import inspectai

  @inspectai.agent("planner")
  async def plan(goal): ...
  ```

#### What gets recorded, in plain words

While your agent program runs, inspectai writes down every agent call it watches: which agent was called, with what inputs, what it returned (or the error it raised), when it started, how long it took, and **who called it**. Put together, that is a family tree of calls.

- **The agent's name.** If the agent object has a `name` attribute, that is used; otherwise its class name, such as `ResearchAgent`.
- **Long inputs and outputs are shortened.** An input can be huge, such as a whole document or a long prompt, so each text is cut to 200 characters in the record: the start and the end are kept and the middle becomes `...`. Long lists and dicts keep their first 8 items. Pass `--max-len 1000` to keep more. Your program itself still gets the full values; only the record is shortened.
- **The parent is always right, even when things run at the same time.** "Parent" means the call that started this one: if `plan()` calls `search()`, `plan` is the parent of `search`. Agent programs often run several things at once (`asyncio.gather`, asyncio tasks, threads, `ThreadPoolExecutor`), and a simple tracker would mix up who called whom. inspectai keeps a separate note for each thing running in parallel (a Python *context variable*), so each call is attached to the call that really started it.

#### Record without changing how you start your program

Normally you start a program through `inspectai lineage run` to record it. If you would rather keep starting it the usual way (`python app.py`, your web server, a test runner), switch on the start-up hook once:

```bash
inspectai lineage watch                      # record the default agent methods (*Agent.run, invoke, ...)
inspectai lineage watch -a "*Planner.plan"   # also record functions that match your own pattern
python app.py                                # run your program as usual
inspectai lineage show                       # see the tree of the latest run
inspectai lineage unwatch                    # switch recording off again
```

- From then on, **every Python program you start in this Python environment** (the virtual environment inspectai is installed in) is recorded. Programs in other environments are not affected.
- **What is recorded** is the same as above: the default agent methods (`run`, `arun`, `invoke`, `ainvoke`, `step`, `__call__` on classes whose name ends in `Agent`), functions marked with `@inspectai.agent`, and anything matching the `-a PATTERN` options you add. `-a` is optional and can be repeated; `--no-defaults` records only your patterns.
- **Programs that never call an agent leave nothing behind**, so running other scripts does not fill the disk with empty records. Only real agent runs are saved.
- `inspectai lineage unwatch` switches it off. Your agent patterns are forgotten; the hook file itself stays but does nothing (see Uninstalling).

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
* **Services in other languages or hosted agents** can take part by following five simple rules by hand (see [below](#agents-that-do-not-use-inspectai-the-five-rules)).
* **LLM agents**: `--instruct FIELD` appends instructions to that field of the JSON body, telling the model to add itself to `_lineage`, pass it and the same instructions to every agent it calls, and return it. inspectai also finds the record inside a text answer. This depends on the model following instructions.
* **Queues and custom RPC**: `inspectai.carry.attach(message)`, `carry.continue_from(message)` and `carry.merge_from(reply)`.

If no record comes back, `lineage request` falls back to the run files written by services on the same machine.

#### Agents that do not use inspectai: the five rules

The lineage record is like a **guest book that travels with the request**. Each agent signs it, hands it to the agents it calls, collects their signatures when they answer, and gives the book back with its answer. When the response reaches you, the book holds the whole tree. Any agent can do this, in any language, without inspectai:

1. **Pick up the book.** When a request arrives, read the record from the `X-Inspectai-Lineage` header or from the `"_lineage"` field of the JSON body.
2. **Sign it.** Add one entry for yourself: a short random id, your caller's id (the record's `c` field), your name, when you started and a short preview of your input.
3. **Pass it on.** Whenever you call another agent or tool, send it the whole record, with `c` set to your own entry id so it knows you are its caller.
4. **Collect their signatures.** When that agent answers, copy into your record every entry from its returned record that you don't have yet.
5. **Hand it back.** Before you answer, fill in how long you took and a short preview of your output, then return the record the same way it came: in the response header, or as `"_lineage"` in the JSON response.

[`examples/foreign_agent.py`](examples/foreign_agent.py) is a working agent service that follows these rules with the Python standard library only, without inspectai: the lineage part is about 20 lines (three small helpers, `add_entry`, `finish` and `merge`, plus a few lines in the request handler). Run it with `python examples/foreign_agent.py 8020`, then `inspectai lineage request http://127.0.0.1:8020/review --carry body -d '{"text": "hello"}'`. The exact entry format and size rules are in [docs/lineage-payload.md](docs/lineage-payload.md). One detail for hand-written agents: inspectai may compress a header record (a value starting with `z:`); send it in the body with `--carry body`, as above, to always get plain JSON.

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
* **Python 3.10 and 3.11 have three extra limits** (see below). Use Python 3.12 or newer to avoid them.

#### Why Python 3.10 and 3.11 are more limited

To record functions whose names match a pattern (the `-a` patterns and the default `*Agent.run` ones), inspectai has to watch calls as they happen. Python 3.12 and later have a modern, efficient way to do that, called `sys.monitoring`. Python 3.10 and 3.11 don't, so inspectai falls back to an older mechanism, `sys.setprofile`, which has three limits:

1. **Async functions need the decorator.** The old mechanism can't reliably tell when an `async def` function really starts and finishes, because it pauses and resumes. So inspectai skips them, and the same goes for generator functions (those that `yield`). Put `@inspectai.agent` on those functions and they are recorded properly. Normal functions work with patterns alone.
2. **Errors are recorded without their type.** If a call fails, the tree marks it as an error, but it can't say whether it was, for example, a `ValueError` or a `TimeoutError`.
3. **Programs run a bit slower while recording.** The old mechanism makes Python report every function call, not just the matching ones, so everything slows down a little. When recording is off, there's no cost.

On Python 3.12 or newer none of these apply: async functions are found by pattern, errors keep their type, and only the functions that can match are watched. `inspectai doctor` shows which mechanism your Python uses.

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

### Claude API key

Both Claude examples call the real Claude API, which needs a key:

1. Create one at [console.anthropic.com](https://console.anthropic.com/) under **API keys** (the Console is separate from a claude.ai chat subscription; API use is billed there).
2. Put it in your shell before running an example: `export ANTHROPIC_API_KEY=sk-ant-...` (Windows PowerShell: `$env:ANTHROPIC_API_KEY="sk-ant-..."`). To keep it across terminals, add that line to `~/.zshrc` or `~/.bashrc`.

`pip install -e ".[claude]"` installs the Python packages only; it does not set up a key.

**Optional, without a key: the `ant` command-line tool.** `ant` is Anthropic's separate CLI, not a Python package, so pip does not install it (that is why `zsh: command not found: ant` happens). Install it with Homebrew on macOS, `brew install anthropics/tap/ant`, or from [its releases](https://github.com/anthropics/anthropic-cli/releases) on Linux, then run `ant auth login` to sign in with your Console account in the browser. The Anthropic Python SDK (version 2.x, which `.[claude]` installs) and the Claude Agent SDK pick up that sign-in automatically. If `ANTHROPIC_API_KEY` is also set, the key wins.

### Claude API (Anthropic Python SDK)

[`claude_api_agents.py`](examples/real_agents/claude_api_agents.py): an orchestrator calls a researcher twice and then a writer. Each agent makes a real call to Claude (`claude-opus-5-5`).

```bash
pip install -e ".[claude]"    # from your inspectai clone, see Install
export ANTHROPIC_API_KEY=sk-ant-...   # your key, see "Claude API key" below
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
pip install -e ".[claude]"    # from your inspectai clone, see Install
export ANTHROPIC_API_KEY=sk-ant-...   # your key, see "Claude API key" below
cd examples/real_agents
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
pip install -e ".[openai]"    # from your inspectai clone, see Install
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
# inspectai installed as in the Install section
inspectai lineage run codex_agent.py
```

`codex exec` is read-only by default. Pass `args=["--sandbox", "workspace-write"]` to let it edit files.

### Agents behind an HTTP service

If your agents (Claude, OpenAI or anything else) run behind a web service, start it with `inspectai lineage serve -- …` and send a mock request with `inspectai lineage request URL -d '{...}'`, as described [above](#trace-a-mock-request-through-a-running-system). For LLM agents you can't change, `--carry body --instruct FIELD` asks the model itself to fill in the lineage record. How reliable that is depends on the model.

### Watching resource usage of a real agent run

Line watching works on any of these scripts too. For example, `inspectai watch 51 52 claude_api_agents.py` watches the orchestrator's lines, then `python claude_api_agents.py`. The numbers are for your Python process. Work done by Claude, OpenAI or Codex runs elsewhere (on the provider's servers or in the Codex process), so it shows up as time, not as CPU or memory.

## Model inspection

One command prints a structured report for a local model file. Everything in it comes from the model itself: its own storage format, its own decoder, its own layers.

```bash
inspectai model PATH
```

`PATH` is **your model**. There are two ways to point at it.

**1. A Hugging Face model id: use this when the model is on Hugging Face and you have not downloaded it.**

```bash
pip install -e ".[hf]"                                          # once: installs huggingface_hub
inspectai model gpt2                                            # downloads, then inspects
inspectai model gpt2 --codec examples/models/my_codec.py        # same, and also times your codec
inspectai model meta-llama/Llama-3.2-1B                         # any id from huggingface.co (gated models need `hf auth login`)
```

The id is the part of the model's page address after `huggingface.co/`. inspectai downloads only the `.safetensors` weights and `config.json` into the Hugging Face cache (`~/.cache/huggingface`), so the second run is instant. This works only for repos that publish `.safetensors` files; for a GGUF repo, download the `.gguf` file you want and use option 2.

**2. A local path: use this when the model is already on your disk.**

```bash
inspectai model /path/to/model-folder                                   # a folder with config.json and *.safetensors
inspectai model /path/to/model.gguf                                     # or a single .safetensors, .gguf, .onnx, .pt/.pth/.bin, .npy/.npz file
inspectai model /path/to/model-folder --codec examples/models/my_codec.py
```

Replace `/path/to/...` with where the model really is. `~/models/gpt2` in other examples is only a place where you *might* have saved a model; if that folder does not exist on your machine, you will get "no such file or folder". A model you fetched with option 1 lives under `~/.cache/huggingface/hub/models--ORG--NAME/snapshots/<hash>/`, and you can pass that folder too.

inspectai checks for a local path first. Only when nothing exists at that path and it looks like a model id (`gpt2`, `org/name`) does it try Hugging Face.

`--codec examples/models/my_codec.py` works with both options. The codec path is relative to where you run the command, so run it from the inspectai folder (or give the full path to your codec file). Leave `--codec` out to inspect the model on its own.

More examples:

```bash
inspectai model gpt2 --json > report.json      # every number as JSON
inspectai model gpt2 --full                    # read and decode every weight, not a sample
```

![inspectai model report](https://raw.githubusercontent.com/tahseenadit/inspectai/main/docs/model-report.svg)

| Panel | What it shows |
| --- | --- |
| **Model** | Path, format, architecture, learned parameters, buffers (when the file has any) and the total stored, tensors, layers, size on disk and bits per weight. |
| **Machine** | Platform (e.g. `macOS-15.7.4-arm64-arm-64bit`), processor, cores, RAM, GPU, Python and NumPy versions. |
| **Storage** | One row per storage type the model uses (F16, BF16, FP8, Q8_0, Q4_K, IQ2_XS ...): how it is encoded, weights, bytes, bits per weight, code bits per weight and decoder metadata bytes (block scales, mins, zero points). Also: quantization tensors (GPTQ/AWQ scales, qzeros, g_idx ...), the `quantization_config`, codebooks where the format has one, total decoder metadata, header bytes, and the saving against FP32 and FP16. |
| **Architecture** | Settings from `config.json` or the GGUF metadata (ONNX: producer, opset, operator counts), where the parameters are (embedding, attention, MLP, norm, head), a per-layer table, the largest tensors with their shapes, and the most common shapes. When the file also stores **buffers** (tensors that are not learned, such as GPT-2's causal attention masks in `h.N.attn.bias`, rotary caches, position ids, batch-norm running statistics), they get their own table and per-layer column, and are counted separately from the learned parameters. |
| **Weights** | The learned weights after the model's own decoder: range, mean and standard deviation, zeros, outliers beyond 6σ, distinct values, and a value histogram. |
| **Decoding speed** | For each storage type: the decoder used, million weights decoded per second, the time to decode all weights of that type, and whether throughput scales linearly. Then the total weights decoding time for the whole model. |
| **Inference time, Training time, decode impact** | Only with `--run`; see [below](#inference-time-training-time-and-insights---run). |
| **Insights** | Plain-language findings that apply to this model, such as dtype mismatches and overflow risks. |

Sections only appear when the model has something for them. A model without quantization shows no code bits or decoder metadata. A format without a codebook shows no codebook.

### How the numbers are made

- **Reading.** Safetensors, GGUF and `.npy/.npz` files are read with NumPy only, memory-mapped, so a big model is not loaded into memory. ONNX needs `pip install onnx`. PyTorch checkpoints need `torch` (converting to safetensors first is the light option).
- **Decoders.** Each storage type is decoded the way its format defines: FP16/BF16/FP8 to FP32, and GGUF blocks dequantized with their scales. Q8_0 and Q4_0 are decoded by inspectai (checked against the reference). The other GGUF types (K-quants, IQ types) are decoded with the `gguf` package (`pip install gguf`). Packed GPTQ/AWQ weights are counted and their metadata measured, but not decoded.
- **Decode benchmark.** For each storage type, the first 1,000,000 weights in file order (`--bench-weights N`), as stored, are loaded into memory and decoded to FP32 `--repeat` times (default 7). The median is shown. One CPU thread, NumPy. The total decoding time is projected from those speeds; `--full` decodes every weight once and reports the measured total as well.
- **Linear scaling.** Each decoder is also timed on N/8, N/4, N/2 and N weights (best of 7 runs per size). Throughput is called linear when the throughput at N stays within 15% of the throughput at N/8.
- **Weights.** See [How the Weights panel samples a model](#how-the-weights-panel-samples-a-model) below.

This measures how fast stored weights become FP32 values, not how fast the model generates tokens.

### How the Weights panel samples a model

To stay fast on big models, the **Weights** panel does not read every weight. It reads a sample of about **20,000,000** learned weights and computes its numbers from that: range, mean and standard deviation, zeros, outliers, distinct values and the distribution. Models with 20,000,000 learned weights or fewer are read in full, and `--full` reads every weight of any model. `--sample N` changes the sample size.

**Every tensor gives its share.** The sample is split between tensors in proportion to their size, so a big tensor gives more values and a small one gives fewer, and no tensor is skipped. For GPT-2 (124.44M learned weights), 20M is about 1 in every 6.2 weights, so:

| Tensor | Weights | Values read (about) |
| --- | --- | --- |
| `wte.weight` (token embeddings) | 38.6M | 6.2M |
| `h.0.mlp.c_fc.weight` | 2.36M | 380K |
| `h.0.ln_1.weight` (a layer norm) | 768 | 123 |

**Spread out, not just the start.** Inside a tensor, the values are not taken from the beginning only:

- In a tensor bigger than 16,384 weights, inspectai reads short runs of 4,096 consecutive weights at evenly spaced places from the start to the end of the tensor. For example, `wte.weight` gives about 1,500 runs, one roughly every 25,000 weights. Reading runs rather than single values keeps disk reads fast on memory-mapped files, and keeps quantization blocks (such as Q4_K's 256-weight blocks) whole, so they decode correctly.
- A tensor of 16,384 weights or fewer is read whole, and every k-th value is kept, for example every 6th value of a layer norm.

So the sample is a scaled-down copy of the whole model. Percentages and the shape of the distribution come out almost the same as a full read. The exact minimum and maximum, very rare outliers and the count of distinct values can differ a little, because some values are never read. Use `--full` when you need those exact.

**`--full` and `--sample N`.** `--full` works on a model of any size:

- **20M learned weights or fewer:** every weight is already read, so `--full` gives the same statistics. It still adds a measured total decoding time.
- **More than 20M, like GPT-2's 124M:** with `--full`, every weight is read and you get exact statistics, plus a measured total decoding time (every weight decoded once) next to the projected one. It takes longer and uses more memory on big models, because all decoded values are held in memory as FP32 at once: 4 bytes per weight (about 500 MB for GPT-2, 32 GB for an 8B model), on top of the model file pages the operating system caches while reading. In a test, a GPT-2-sized model (124M weights, 523 MB file) took about 4 s and peaked at about 1.5 GB with `--full`, against 0.5 s and 280 MB with the default sample. Check your free RAM before using `--full` on a large model.

`--sample N` lets you choose a size in between, such as `--sample 50000000` (200 MB for the values).

**What is left out.** Buffers (attention masks, rotary caches, position ids and the like, see the Architecture panel) and quantization metadata tensors (GPTQ/AWQ scales and zero points) are not part of the sample. Neither are weights whose storage type inspectai cannot decode (the panel says how many). Weights are always decoded with the model's own format first, so a Q4_K model is sampled as the values Q4_K decodes to.

The **Decoding speed** panel does not use this sample. It times the first `--bench-weights` weights (default 1,000,000) of each storage type in file order.

### Inference time, training time and insights (`--run`)

Add `--run` to also **run the model** on this machine and measure how long inference and training take:

```bash
pip install torch transformers          # once; --run needs both
inspectai model gpt2 --run
inspectai model /path/to/model-folder --run --device cuda --batch 4 --seq 512
```

**Which models can be run.** `--run` works only for **Hugging Face style models**: safetensors or PyTorch weights with a `config.json` that transformers can load (a Hugging Face id such as `gpt2`, or a downloaded model folder). **GGUF, ONNX and NumPy files are not run**, so they get the file-based panels and insights only, and Insights says why the model was not run. Without `--run`, nothing is executed; if torch and transformers are installed and the model could run, Insights reminds you that `--run` is available.

**Where it runs: `--device`.** The default is `auto`, which picks the best device on the machine you run the command on: an NVIDIA GPU (`cuda`) if PyTorch can see one, otherwise Apple's GPU (`mps`) on an Apple Silicon Mac, otherwise the CPU. So on a MacBook with an M-series chip the default is `mps`; the Inference panel shows which device was used. Speed findings are true for that device only: FP16 is often slower than FP32 on a CPU and faster on a GPU. To measure for the place the model will really run, run inspectai on that machine, or pick a device with `--device cpu`, `--device mps` or `--device cuda`.

#### Examples: Hugging Face model vs GGUF or ONNX file

A Hugging Face model gets everything, including inference, training and the measured insights:

```bash
pip install torch transformers huggingface_hub
inspectai model gpt2 --run                          # by id: downloads, then runs on your default device
inspectai model /path/to/llama-folder --run --device cpu --seq 256
```

A GGUF or ONNX file gets the file-based report: Model, Machine, Storage, Architecture, Weights, Decoding speed and the file-based insights. `--run` is accepted but only adds a note that the model was not run:

```bash
pip install gguf                                    # decodes K-quant and IQ GGUF types
inspectai model /path/to/llama-3-8b-q4_k_m.gguf
pip install onnx
inspectai model /path/to/model.onnx
```

For a GGUF model you get, for example, the mix of quantization types (Q4_K, Q6_K, Q8_0 ...) with code bits and block-scale metadata, decoding speed per type, and insights such as weights that could not be decoded or whether FP32 would fit in your RAM. Insights that need a model run (dtype speed comparisons, decode share of load and forward time, training) do not appear.

It adds three panels:

| Panel | What it measures |
| --- | --- |
| **Inference time** | For the dtype the weights are stored in (for example FP16) and for FP32: load time, forward-pass time over `--batch` x `--seq` random tokens (median with a 95% confidence interval), prefill tokens per second, generation tokens per second and ms per token (`--gen-tokens` new tokens, greedy), weights in memory and memory added. Then the measured effect of the compute dtype: the time ratio of the stored dtype against FP32, its 95% confidence interval, a Mann-Whitney p-value and whether the difference is statistically significant. |
| **Training time** | AdamW training steps (`--train-steps`, after one warm-up step) split into forward, backward and optimizer time, tokens per second and memory, in FP32 and, when the weights are stored in FP16 or BF16, with autocast to that dtype (mixed precision). The two setups are compared the same way. `--no-train` skips it. |
| **How weight decoding affects inference and training** | Puts the time to decode all stored weights (from the Decoding speed panel) next to the measured load, forward-pass, per-token and training-step times. Two cases: decoded **once at load**, which is what transformers does, and decoded **on every pass**, which is what on-the-fly dequantization does (llama.cpp, bitsandbytes, GPTQ kernels; for training, QLoRA-style decoding in both the forward and the backward pass). The phase times are measured; the shares for each case are estimates, and the panel says so. |

An **Insights** panel is always shown. It turns the report into plain findings, only those that apply to the model, for example:

- the weights are stored as FP16 but would be computed in FP32 (memory doubles, every weight is converted at load), or `config.json` names a different dtype than the file holds;
- on this device FP16 compute was measurably slower than FP32 (common on CPUs), so decoding to FP32 at load is faster at the cost of memory, or the other way round on GPUs;
- the largest weight would overflow FP16 (above 65,504), so a BF16 model should not be converted to FP16;
- how much of the file is buffers or quantization metadata;
- weights that could not be decoded, decoders that do not scale linearly, and whether FP32 inference or AdamW training would fit in this machine's RAM.

#### Every insight check

Insights are rule-based checks written in [`src/inspectai/model/insights.py`](src/inspectai/model/insights.py), not AI-generated text. Each check reads numbers that inspectai measured for the model you are inspecting, and its sentence appears only when its condition is true. The numbers in the sentence come from that model, so the panel adapts to any model, but it only knows the checks below: a quirk that no check covers is not flagged.

"All formats" means safetensors, GGUF, ONNX, PyTorch and NumPy files; a check still fires only if that format has what it looks at.

| Check | Looks at | Fires when | Formats | Needs `--run` |
| --- | --- | --- | --- | --- |
| Stored dtype differs from config | Main storage type of the learned weights, and `torch_dtype` / `dtype` in `config.json` | The file's main type (F32, F16 or BF16) is not the dtype the config names | Models with a `config.json` (Hugging Face folders) | No |
| Stored as FP16 / BF16 | Main storage type | Most learned weights are F16 or BF16: says what computing in FP32 would cost (memory doubles, every weight converted at load) | All formats | No |
| BF16 weights too big for FP16 | Main storage type and the largest weight read | Weights are BF16 and the largest one is above 65,504, FP16's maximum | All formats | No |
| Stored as FP32 | Main storage type and weight bytes | Most learned weights are F32: says the file size at BF16 or FP16 | All formats | No |
| FP32 weights fit in FP16 | Main storage type and the largest weight read | Weights are F32: says whether the largest weight fits FP16's range. A **warning** when it does not, and also a **warning** when it does but only a sample was read (without `--full`), because a rare larger weight could have been missed | All formats | No |
| Buffers in the file | Buffers found (attention masks, rotary caches, position ids, batch-norm statistics) | The file stores any buffers: gives their share of the file | All formats | No |
| Quantization metadata | GPTQ/AWQ scales, zero points, `g_idx` and similar tensors | The file has any: gives their share of the file | Mostly safetensors (GPTQ/AWQ), ONNX (DequantizeLinear inputs) | No |
| Weights not decoded | Storage types inspectai could not decode | Any storage type was skipped (for example packed GPTQ weights, or K-quants without the `gguf` package) | All formats | No |
| Decoding does not scale linearly | Linear-scaling test in Decoding speed | A storage type holding more than 5% of the weights is not linear (throughput at N outside 0.85x to 1.15x of N/8) | All formats the decode test ran on | No |
| FP32 inference may not fit in RAM | Parameter count and this machine's RAM | FP32 weights (4 bytes per weight) would need more than 70% of RAM | All formats | No |
| AdamW training may not fit in RAM | Parameter count and RAM | Training was measured and FP32 AdamW (about 16 bytes per weight) would need more than 70% of RAM | Hugging Face style | Yes |
| Compute dtype effect on inference | Forward-pass times in the stored dtype vs FP32 | Both were measured: says which was faster, by how much, with the 95% CI and p-value, and what that means (keep stored dtype, or decode to FP32 for speed) | Hugging Face style | Yes |
| Inference failed in a dtype | Errors from the inference run | A dtype could not run on this device (for example an FP16 op missing on CPU) | Hugging Face style | Yes |
| Mixed-precision training effect | Training-step times FP32 vs autocast | Both were measured: ratio, 95% CI, p-value, significance | Hugging Face style, stored as FP16/BF16 | Yes |
| Decode share of load time | Decode time vs measured load time | Inference was measured: what share of the load decoding the weights is | Hugging Face style | Yes |
| On-the-fly decoding would be costly | Decode time vs measured forward-pass time | Inference was measured and per-pass decoding would take more than 20% of a pass | Hugging Face style | Yes |
| Not measured | Why `--run` could not run the model | `--run` was given but the model cannot run here (format, no `config.json`, torch/transformers missing) | All formats | Given, but unavailable |
| `--run` is available | Whether the model could be run | `--run` was not given, and torch and transformers are installed and the model can run | Hugging Face style | No |

Two notes. The largest weight comes from the Weights panel's sample unless you pass `--full`, so the FP16-range checks are exact only with `--full` (a sample can miss a rare outlier); without `--full` the "fits in FP16" finding is shown as a warning that says so. Warnings (marked `!`) can be hidden with `--no-warnings`. And the measured checks reflect this machine: FP16 is often slower than FP32 on a CPU and faster on a GPU, so run with `--device` set to where the model will actually run.

Inputs are random token ids, because speed does not depend on what the tokens say. Timings depend on the machine, its load and the library versions; the confidence intervals show how stable they were. Load time is a single run, so treat it as rough.

| Option | Default | What it does |
| --- | --- | --- |
| `--run` | | Run the model to measure inference and training time. |
| `--device` | auto | `cpu`, `cuda`, `mps`, or `auto` (CUDA, then Apple MPS, then CPU). |
| `--batch` | 1 | Sequences per forward pass and training step. |
| `--seq` | 128 | Tokens per sequence (capped at the model's maximum). |
| `--gen-tokens` | 32 | New tokens per generation run. |
| `--run-repeat` | 10 | Timed forward passes per dtype. |
| `--train-steps` | 5 | Timed training steps per setup. |
| `--no-train` | | Skip the training measurement. |
| `--no-warnings` | | Hide warning-level insights (the ones marked `!`) from the terminal report and the `--json` / `--save` output, and silence warnings printed by torch, transformers and huggingface_hub. The Insights panel says how many were hidden; the JSON has `warnings_hidden`. |

### Time your own codec (optional)

This is optional: leave `--codec` out and the report covers the model on its own. If you are building your own weight encoder, write a Python file with `encode` and `decode` and pass **its path** with `--codec` (repeatable). To try it, use the example that ships in the repo: `--codec examples/models/my_codec.py` (run from the inspectai folder). It gets the model's first N weights of its main storage type: int8 codes if the model stores int8 codes (Q8_0, I8), otherwise the decoded FP32 values.

```python
# my_codec.py
import numpy as np

name = "my codec"                      # optional

def encode(x: np.ndarray) -> bytes:
    ...

def decode(data: bytes, n: int) -> np.ndarray:  # must give back exactly x
    ...

def metadata_bytes(data: bytes) -> int:          # optional: codebook, tables, headers
    ...
```

It appears in a separate **Your codecs** panel: bits per weight, saving against the model's own storage, metadata bytes, decode speed, time for all weights, exactness and linear scaling. [`examples/models/my_codec.py`](examples/models/my_codec.py) is a working example.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--json` | | Print the whole report as JSON instead of the panels. |
| `--save FILE` | | Also write the JSON report to a file. |
| `--sample N` | 20,000,000 | Weights sampled for the Weights panel. Choose a size in between the default and a full read, such as `--sample 50000000`. |
| `--full` | | Read and decode every weight: exact statistics, plus a measured total decoding time next to the projected one. Takes longer and uses more memory on big models. |
| `--bench-weights N` | 1,000,000 | Weights per storage type in the speed test. |
| `--repeat R` | 7 | Decode runs; the median is shown. |
| `--codec FILE.py` | | Also time your own codec (repeatable). |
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

## Contributing

inspectai is open source, and contributions are welcome: bug reports, ideas, documentation and code.

- **Found a bug or want a feature?** Open an issue at [github.com/tahseenadit/inspectai/issues](https://github.com/tahseenadit/inspectai/issues) with the command you ran, what happened, and the output of `inspectai doctor`.
- **Want to change something?** Fork the repository, make the change on a branch with tests (`pip install -e ".[dev]"`, then `pytest`), update this README if the behaviour changes, and open a pull request. For bigger changes, open an issue first so the approach can be agreed.
- **Looking for a place to start?** Support for another model format or quantization type, a new insight check, lineage hooks for queues like Celery or Kafka, or AMD and Apple GPU metrics.

[CONTRIBUTING.md](CONTRIBUTING.md) has the full guide: setup, how to test without a GPU, network or API key, where each part of the code lives, and the style rules.

## License

MIT, see [LICENSE](LICENSE). Contributions are accepted under the same license.
