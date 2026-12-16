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

## Uninstalling

```bash
linewatch clear --events --unhook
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
