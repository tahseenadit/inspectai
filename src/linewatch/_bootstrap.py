"""Runs at Python start-up through ``linewatch-hook.pth`` (see ``hook.py``).

It must be fast and must never break the interpreter: when there is nothing to
watch it only checks that one small file exists.
"""


def _start() -> None:
    import os

    if os.environ.get("LINEWATCH_DISABLE"):
        return
    home = os.environ.get("LINEWATCH_HOME") or os.path.join(os.path.expanduser("~"), ".linewatch")
    try:
        if os.environ.get("LINEWATCH_LINEAGE") or os.path.getsize(os.path.join(home, "agents.json")) > 0:
            from .lineage import start_from_config

            start_from_config()
    except OSError:
        pass
    path = os.path.join(home, "watches.json")
    try:
        if os.path.getsize(path) < 40:  # an empty watch list
            return
    except OSError:
        return

    from .registry import load_watches

    watches = load_watches()
    if not watches:
        return
    from .tracer import install

    interval = float(os.environ.get("LINEWATCH_INTERVAL", "0.1"))
    install(watches, interval=interval)


try:
    _start()
except Exception:  # never stop someone's program from starting
    pass
