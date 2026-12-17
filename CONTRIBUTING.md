# Contributing to inspectai

Thanks for helping. Bug reports, ideas, documentation fixes and code are all welcome.

## Reporting a bug or asking for a feature

Open an issue at <https://github.com/tahseenadit/inspectai/issues>. For a bug, please include:

- what you ran (the full `inspectai ...` command) and what you expected;
- what happened instead, with the full error or the relevant part of the report;
- the output of `inspectai doctor` (Python version, operating system, tracing backend, GPU);
- for `inspectai model`: the model's format and, if it is public, its Hugging Face id or download link.

Please don't attach private model files, API keys or recordings that contain private prompts. A small script or model that shows the problem is best.

## Setting up

```bash
git clone https://github.com/tahseenadit/inspectai.git
cd inspectai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

Python 3.10 or newer. Use 3.12 or newer for day-to-day work, and check the 3.10/3.11 fallbacks when you touch tracing or lineage code.

The tests for `inspectai model --run` need PyTorch and transformers (`pip install torch transformers`); without them those tests are skipped.

## Making a change

1. For anything bigger than a small fix, open an issue first, so we can agree on the approach before you spend time on it.
2. Fork the repository and create a branch: `git checkout -b fix-gguf-q5k-decoding`.
3. Make the change, with tests:
   - a bug fix gets a test that fails without the fix;
   - a new feature gets tests for the normal case and for what happens when an optional dependency is missing;
   - tests must not need a network connection, a GPU or an API key; use small generated models and fake servers (see `tests/test_model.py` and `tests/test_real_agents.py`).
4. Run `pytest`. All tests must pass.
5. Update `README.md` when you change what a command does, its options or its output. Write for someone new to the tool: plain words, a short example, and what each number means.
6. Open a pull request that says what changed, why, and how you tested it. CI runs the tests on Linux, macOS and Windows with Python 3.10 to 3.13.

## Where things live

| Path | What it is |
| --- | --- |
| `src/inspectai/cli.py` | All commands and their options. |
| `src/inspectai/tracer.py`, `monitor.py`, `metrics.py`, `viewer.py` | `inspectai watch`: line tracing, resource sampling and the live viewer. |
| `src/inspectai/lineage.py`, `webtrace.py`, `carry.py` | Agent call lineage, web framework hooks and the lineage payload. |
| `src/inspectai/integrations/` | Claude Agent SDK, OpenAI Agents SDK and Codex integrations. |
| `src/inspectai/model/` | `inspectai model`: `formats.py` (file readers and decoders), `analyze.py`, `codecs.py` (decode benchmark), `runtime.py` (`--run`), `insights.py`, `report.py` (terminal panels). |
| `examples/` | Runnable examples used in the README. |
| `docs/lineage-payload.md` | The lineage payload specification. |

## Good first contributions

- A reader or decoder for another model format or quantization type (for example packed GPTQ/AWQ weights, or ONNX `MatMulNBits`).
- A new insight check in `src/inspectai/model/insights.py`, with a test and a row in the README's "Every insight check" table.
- Hooks for another web framework or queue for lineage (Celery, RQ, Kafka).
- AMD or Apple GPU metrics for `inspectai watch`.

## Style

- Follow the style of the surrounding code; keep functions small and named for what they do.
- Heavy dependencies (torch, transformers, onnx, gguf, framework SDKs) stay optional: import them inside the function that needs them and give a clear message when they are missing.
- Never let inspectai break the user's program: code that runs inside their process (hooks, tracers, middleware) must catch its own errors.
- Report numbers honestly: say when a value is measured, projected or sampled.

## License

By contributing, you agree that your contributions are licensed under the MIT License, the same as the project (see `LICENSE`).
