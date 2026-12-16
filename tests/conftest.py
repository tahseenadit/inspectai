import json
import os
import textwrap

import pytest


@pytest.fixture(autouse=True)
def lw_home(tmp_path, monkeypatch):
    home = tmp_path / "lwhome"
    monkeypatch.setenv("LINEWATCH_HOME", str(home))
    monkeypatch.setenv("LINEWATCH_NO_WINDOW", "1")
    # Never touch the real site-packages from tests.
    hookdir = tmp_path / "site"
    monkeypatch.setattr("linewatch.hook.candidate_dirs", lambda: [str(hookdir)])
    return home


@pytest.fixture
def write_script(tmp_path):
    def _write(source: str, name: str = "target.py") -> str:
        path = tmp_path / name
        path.write_text(textwrap.dedent(source).lstrip("\n"))
        return str(path)

    return _write


def read_events(home) -> list:
    path = os.path.join(str(home), "events.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
