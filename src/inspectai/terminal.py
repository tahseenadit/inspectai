"""Open the live viewer in a new terminal window, on Linux, macOS and Windows."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import time
from typing import List, Optional

from .registry import ensure_home, spawn_lock_path, viewer_pid_path


def viewer_running() -> bool:
    try:
        with open(viewer_pid_path(), "r", encoding="utf-8") as fh:
            pid = int(fh.read().strip() or 0)
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        import psutil

        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        # Guard against the pid having been reused by an unrelated process.
        return any("inspectai" in part for part in proc.cmdline())
    except Exception:
        return False


def viewer_command() -> List[str]:
    return [sys.executable, "-m", "inspectai", "view"]


def _linux_terminal(cmd: List[str]) -> Optional[List[str]]:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None
    line = shlex.join(cmd)
    preferred = os.environ.get("INSPECTAI_TERMINAL") or os.environ.get("TERMINAL")
    candidates = [
        ("gnome-terminal", ["--geometry=150x32", "--", *cmd]),
        ("konsole", ["-e", *cmd]),
        ("xfce4-terminal", ["-x", *cmd]),
        ("kitty", cmd),
        ("alacritty", ["-e", *cmd]),
        ("wezterm", ["start", "--", *cmd]),
        ("foot", cmd),
        ("tilix", ["-e", line]),
        ("x-terminal-emulator", ["-e", *cmd]),
        ("xterm", ["-geometry", "150x32", "-fa", "Monospace", "-fs", "10", "-e", *cmd]),
    ]
    if preferred:
        exe = shutil.which(preferred)
        if exe:
            known = dict(candidates)
            name = os.path.basename(preferred)
            return [exe, *known.get(name, ["-e", *cmd])]
    for name, args in candidates:
        exe = shutil.which(name)
        if exe:
            return [exe, *args]
    return None


def open_in_new_terminal(cmd: Optional[List[str]] = None) -> bool:
    """Run ``cmd`` in a new terminal window. Returns False if no window could be opened."""
    cmd = cmd or viewer_command()
    try:
        if sys.platform == "win32":
            flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10)
            subprocess.Popen(cmd, creationflags=flags, close_fds=True)
            return True
        if sys.platform == "darwin":
            script = shlex.join(cmd).replace("\\", "\\\\").replace('"', '\\"')
            subprocess.Popen(
                ["osascript", "-e", f'tell application "Terminal" to do script "{script}"', "-e",
                 'tell application "Terminal" to activate'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        launcher = _linux_terminal(cmd)
        if launcher is None:
            return False
        subprocess.Popen(
            launcher,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except (OSError, ValueError):
        return False


def ensure_viewer(wait: float = 0.0) -> bool:
    """Open a viewer window unless one is already running.

    Several processes (for example DataLoader workers) may reach the watched
    lines at once; a lock file makes sure only one of them opens a window.
    """
    if os.environ.get("INSPECTAI_NO_WINDOW"):
        return False
    if viewer_running():
        return True
    ensure_home()
    lock = spawn_lock_path()
    try:
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) > 10:
            os.unlink(lock)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except OSError:
        return False  # someone else is opening it right now
    opened = open_in_new_terminal()
    if opened and wait:
        deadline = time.time() + wait
        while time.time() < deadline and not viewer_running():
            time.sleep(0.1)
    return opened
