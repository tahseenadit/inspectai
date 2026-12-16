"""Where watches, events and viewer state are stored on disk.

Everything lives under one directory (``~/.inspectai`` by default, or
``$INSPECTAI_HOME``) so that the CLI, the hook running inside your script and
the viewer window can find each other without any network setup.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import List, Optional


def home() -> str:
    path = os.environ.get("INSPECTAI_HOME") or os.path.join(os.path.expanduser("~"), ".inspectai")
    return os.path.abspath(path)


def watches_path() -> str:
    return os.path.join(home(), "watches.json")


def events_path() -> str:
    return os.path.join(home(), "events.jsonl")


def viewer_pid_path() -> str:
    return os.path.join(home(), "viewer.pid")


def spawn_lock_path() -> str:
    return os.path.join(home(), "viewer.spawning")


def ensure_home() -> str:
    path = home()
    os.makedirs(path, exist_ok=True)
    return path


def normalize_file(path: str) -> str:
    """Canonical form of a file path, used to match ``code.co_filename``."""
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


@dataclass
class Watch:
    file: str
    start: int
    end: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:6])
    label: str = ""
    created: float = field(default_factory=time.time)
    open_window: bool = True

    def covers(self, line: int) -> bool:
        return self.start <= line <= self.end

    def describe(self) -> str:
        name = os.path.basename(self.file)
        text = f"{name}:{self.start}-{self.end}"
        return f"{text} ({self.label})" if self.label else text


def load_watches() -> List[Watch]:
    try:
        with open(watches_path(), "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return []
    watches = []
    for item in raw.get("watches", []):
        try:
            watches.append(Watch(**item))
        except TypeError:
            continue
    return watches


def save_watches(watches: List[Watch]) -> None:
    ensure_home()
    data = {"version": 1, "watches": [asdict(w) for w in watches]}
    # Write atomically so a script starting at the same moment never sees half a file.
    fd, tmp = tempfile.mkstemp(dir=home(), prefix=".watches-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, watches_path())
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def add_watch(file: str, start: int, end: int, label: str = "", open_window: bool = True) -> Watch:
    watches = load_watches()
    norm = normalize_file(file)
    for existing in watches:
        if existing.file == norm and existing.start == start and existing.end == end:
            existing.label = label or existing.label
            existing.open_window = open_window
            save_watches(watches)
            return existing
    watch = Watch(file=norm, start=start, end=end, label=label, open_window=open_window)
    watches.append(watch)
    save_watches(watches)
    return watch


def remove_watch(watch_id: str) -> Optional[Watch]:
    watches = load_watches()
    for i, w in enumerate(watches):
        if w.id == watch_id:
            removed = watches.pop(i)
            save_watches(watches)
            return removed
    return None


def clear_watches() -> int:
    count = len(load_watches())
    save_watches([])
    return count
