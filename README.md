# linewatch

Watch **CPU, memory and GPU usage while specific lines of a Python file run**, live, in a separate terminal window.

```bash
pip install linewatch            # add [gpu] for NVIDIA GPUs: pip install "linewatch[gpu]"
linewatch watch 120 135 train.py # lines 120 to 135 of train.py
python train.py                  # run your script exactly as you normally would
```

As soon as execution reaches line 120, a new terminal window shows the process's CPU, memory (RSS) and GPU usage, updating every 0.1 s, until execution leaves line 135. When it leaves, you get a summary: time spent in the lines, average and peak CPU, peak memory and how much memory the lines added, and peak GPU memory.

![linewatch viewer window](docs/screenshot.png)

## How it works

1. `linewatch watch FROM TO FILE` saves the range in `~/.linewatch/watches.json` and drops a one-line start-up hook (`linewatch-hook.pth`) into the site-packages of the Python environment linewatch is installed in. It then opens the viewer in a new terminal window.
2. When any Python process in that environment starts, the hook checks for watches. If there are none it does nothing else. If there are, it starts a line tracer that only listens to code from the watched file.
3. When the tracer sees a watched line run, a background thread starts sampling the process with [psutil](https://github.com/giampaolo/psutil) (and NVML for NVIDIA GPUs) and appends the samples to `~/.linewatch/events.jsonl`.
4. The viewer (`linewatch view`) follows that file and draws the dashboard. If no viewer is open when the lines are reached, the script opens one.

On Python 3.12+ the tracer uses `sys.monitoring`: line events are switched on only for functions in the watched file that overlap the range, and lines that keep repeating without changing anything (a hot loop inside the range) are silenced until the next enter or leave. In practice the overhead is close to zero. On Python 3.10 and 3.11 it falls back to `sys.settrace`, which is much slower for tight loops (see Limits).

## Commands

| Command | What it does |
| --- | --- |
| `linewatch watch FROM TO FILE` | Watch a range (`FILE FROM TO` works too). Options: `--label NAME`, `--no-window` (never open a window), `--here` (show the viewer in this terminal). |
| `linewatch list` | List watched ranges and their ids. |
| `linewatch remove ID` | Stop watching a range. |
| `linewatch clear [--events] [--unhook]` | Remove all watches; optionally delete the event log and the start-up hook. |
| `linewatch view [--plain] [--all]` | Open the viewer in the current terminal. `--plain` prints one line per event (good for logs and SSH). `--all` replays old events. |
| `linewatch run [-l FROM TO] script.py [args]` | Run a script with watching on, without the start-up hook. Useful when site-packages is read-only. |
| `linewatch hook install/uninstall/status` | Manage the start-up hook by hand. |
| `linewatch lineage run/show/list/watch/unwatch` | Record and show agent call lineage (see below). |
| `linewatch doctor` | Show what works on this machine: tracing backend, hook, GPU, terminal. |

Environment variables: `LINEWATCH_HOME` (data directory), `LINEWATCH_DISABLE=1` (turn the hook off for one run), `LINEWATCH_NO_WINDOW=1` (never open windows), `LINEWATCH_INTERVAL` (seconds between samples, default `0.1`), `LINEWATCH_TERMINAL` (terminal program to use on Linux).

## What counts as "inside the lines"

* The range starts when any line in it runs, and ends when the same function runs a line outside the range, returns, yields, or is unwound by an exception.
* Everything called from inside the range counts as inside, including other files and C extensions. If line 125 calls `model.fit()`, all of `fit()` is measured.
* A loop that enters and leaves the range on every iteration is one session; the *Hits* column counts the entries. A new session starts once execution has stayed outside the range for longer than one sample interval.
* Each process gets its own sessions, so `multiprocessing` and DataLoader workers that run the lines show up as separate rows.

## Limits

* **Usage is per process, not per line.** psutil and NVML report what the whole process is using. While the lines run, that is mostly them, but other threads in the same process are included.
* **Sampling resolution is 0.1 s.** Lines that finish faster still get an accurate duration, but CPU and memory are only as good as the samples around them. Short memory spikes between samples are missed (the peak is the highest sample).
* **Busy pure-Python code delays samples.** The sampler is a thread in your process, so it needs the GIL. When the watched lines run a tight pure-Python loop, samples may arrive every 0.2 to 0.4 s instead of every 0.1 s. Durations and the average CPU in the summary stay accurate because they are measured from timestamps and CPU-time counters, not from the number of samples. NumPy, PyTorch and other C or GPU code release the GIL and are not affected.
* **GPU support is NVIDIA only**, through NVML (`pip install "linewatch[gpu]"`). GPU utilization is per device (NVML does not split it by process); GPU memory is per process where the driver reports it. If PyTorch is already using CUDA, the memory held by its allocator is shown as well. AMD and Apple GPUs are not supported yet.
* **Python only.** The start-up hook runs in the Python environment linewatch is installed in. Install linewatch in the same virtualenv or conda env as your script. Python started with `-S` skips `.pth` hooks; use `linewatch run` there.
* **Python 3.10 and 3.11 are slower.** They have no `sys.monitoring`, so `sys.settrace` is used. It can make tight pure-Python loops in the watched file several times slower (C and GPU code is unaffected), and it cannot be combined with debuggers or coverage, which use the same hook.
* **Other tracing tools.** On 3.12+ linewatch takes its own `sys.monitoring` tool id, so it works next to debuggers and coverage; when it re-arms silenced lines it calls `sys.monitoring.restart_events()`, which also re-arms events those tools had silenced (harmless but slightly more work for them).
* **New terminal windows** open with Windows Console, macOS Terminal.app, or the first terminal found on Linux (gnome-terminal, konsole, xfce4-terminal, kitty, alacritty, wezterm, foot, tilix, x-terminal-emulator, xterm). Over SSH or with no desktop, run `linewatch view` in a second terminal or tmux pane instead.
* Watches are read when a process starts; adding a watch does not affect scripts that are already running.

## Agent call lineage

For agentic programs, `linewatch lineage` records **which agent called which, when, with what arguments, what it returned, how long it took and how much memory it added**, then shows it as a tree.

```bash
linewatch lineage run my_agents.py            # run and print the call tree at the end
linewatch lineage run --window my_agents.py   # watch the tree grow live in a new terminal window
linewatch lineage show                        # show the latest run again
linewatch lineage show --timeline             # flat, time-ordered "A → B" list of calls and returns
linewatch lineage show --full                 # every argument and result on its own line
linewatch lineage show --json                 # nested JSON for other tools
linewatch lineage list                        # earlier runs
```

![linewatch lineage tree](docs/lineage.png)

Which functions count as agents:

* By default, methods named `run`, `arun`, `invoke`, `ainvoke`, `step` or `__call__` on classes whose name ends in `Agent`.
* Add your own with `-a PATTERN`, a glob on `Class.method` or `module.Class.method`, for example `-a "*Planner.plan" -a "tools.*"`. `--no-defaults` drops the default patterns.
* Or mark functions in code; this costs nothing when recording is off:

  ```python
  import linewatch

  @linewatch.agent("planner")
  async def plan(goal): ...
  ```

An agent's name is its `name` attribute if it has one, otherwise its class name. Arguments and results are shortened with `reprlib` (`--max-len`, default 200 characters). The parent of each call is tracked with a context variable, so it stays right across `asyncio.gather`, tasks, threads and `ThreadPoolExecutor`.

To record without changing how you start your program, use the start-up hook: `linewatch lineage watch -a PATTERN` records every Python process in the environment (only processes that actually call an agent leave a run file), and `linewatch lineage unwatch` turns it off.

Try it on the included demo, an orchestrator that calls a researcher and a writer with mock data and no real model:

```bash
linewatch lineage run examples/agents_demo.py
linewatch lineage run -a "*search_tool" examples/agents_demo.py --async
```

### Trace a mock request through a running system

If your agents run behind a web service, start the service with recording on, then send it a mock request through linewatch. You get back the response and the tree of every agent call that request caused, including calls into other services.

```bash
# terminal 1: start the system as usual, prefixed with `linewatch lineage serve --`
linewatch lineage serve -- uvicorn app:app --port 8000
linewatch lineage serve -- gunicorn app:app          # or flask run, python manage.py runserver, python server.py ...

# terminal 2: send a mock request and see its lineage
linewatch lineage request http://127.0.0.1:8000/tasks -d '{"goal": "Brief on battery storage", "topics": ["cost", "grid"]}'
linewatch lineage request http://127.0.0.1:8000/tasks -d @mock_request.json --window   # live tree in a new window
linewatch lineage traces                             # earlier traced requests
linewatch lineage show --trace 428ae103457f          # show one again (--timeline, --full, --json work too)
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

**The lineage comes back inside the response.** `lineage request` sends a small lineage record with the request (the `X-Linewatch-Lineage` header, or a `"_lineage"` field in the JSON body with `--carry body`). Every agent adds an entry for itself (name, input and output previews, timing, status, service), passes the record to the agents it calls, merges what they send back, and returns it with its response. The tree is built from the response alone, so it works across machines, containers and languages without shared files. The record is capped at 4 KB (`--budget`): previews are dropped first, then the oldest finished entries, and the tree says how many were dropped. The format is short enough to put in a prompt: see [docs/lineage-payload.md](docs/lineage-payload.md).

* **Python services** started with `lineage serve` do this automatically (`--no-files` to keep nothing on disk).
* **Services in other languages or hosted agents** follow five simple rules; `examples/foreign_agent.py` does it in about 20 lines of standard-library Python, without linewatch.
* **LLM agents**: `--instruct FIELD` appends instructions to that field of the JSON body, telling the model to add itself to `_lineage`, pass it and the same instructions to every agent it calls, and return it. linewatch also finds the record inside a text answer. This depends on the model following instructions.
* **Queues and custom RPC**: `linewatch.carry.attach(message)`, `carry.continue_from(message)` and `carry.merge_from(reply)`.

If no record comes back, `lineage request` falls back to the run files written by services on the same machine.

How it works inside Python services: `lineage request` adds `X-Linewatch-Trace` and `X-Linewatch-Parent` headers. Inside the system, linewatch hooks **FastAPI/Starlette, Flask and Django** (WSGI and ASGI) when they are imported, without code changes, and records the agent calls made while handling a traced request. Outgoing calls made with **requests, httpx or aiohttp** pass the headers on, so agent services that call each other end up in one tree, as long as each of them runs under `lineage serve`. Forked workers (gunicorn, multiprocessing) are recorded too. Other frameworks can wrap their app with `linewatch.webtrace.asgi_middleware(app)` or `wsgi_middleware(app)`.

By default only requests sent by `lineage request` are recorded, so normal traffic is not. `--all-requests` traces every request, and `--all-calls` also records agent calls made outside requests (background jobs).

Try it with the included mock service (`pip install fastapi uvicorn requests`):

```bash
cd examples && linewatch lineage serve -- uvicorn agent_service:app --port 8000
linewatch lineage request http://127.0.0.1:8000/tasks -d '{"goal": "x", "topics": ["a", "b"]}'
```

Lineage limits:

* Memory and CPU per call are process-wide before/after differences, so calls that run at the same time share them.
* Automatic propagation needs Python with linewatch installed. Other agents must follow the payload rules themselves (by code, or by prompt for LLM agents).
* Queues (Celery, RQ, Kafka) are not hooked automatically yet; use `carry.attach` / `carry.continue_from`. Work that finishes after the response was sent (background jobs) can't be in the returned record; it is still in the run files when they are on.
* The 4 KB cap means very large workflows lose detail: previews first, then the oldest finished leaf entries.
* On Python 3.10 and 3.11, pattern tracking uses `sys.setprofile`: async functions need the `@linewatch.agent` decorator, exceptions are recorded without their type, and every Python call pays a small cost while recording.

## Uninstalling

```bash
linewatch clear --events --unhook
linewatch lineage unwatch
pip uninstall linewatch
```

If you uninstall first, the leftover `linewatch-hook.pth` file does nothing and prints nothing; you can delete it from site-packages by hand.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests run on Python 3.10 to 3.13 on Linux, macOS and Windows (see `.github/workflows/ci.yml`).

## License

MIT
