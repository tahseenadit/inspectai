"""Install or remove the start-up hook that lets plain ``python script.py`` be watched.

Python runs ``import`` lines found in ``*.pth`` files in site-packages at
start-up (this is how coverage.py measures subprocesses). We drop a one-line
file there that loads ``linewatch._bootstrap``. The line is wrapped in
try/except so that uninstalling linewatch without removing the hook never
prints errors.
"""

from __future__ import annotations

import os
import site
import sysconfig
from typing import List, Optional

PTH_NAME = "linewatch-hook.pth"
PTH_LINE = 'import sys; exec("try:\\n import linewatch._bootstrap\\nexcept Exception:\\n pass")\n'


def candidate_dirs() -> List[str]:
    dirs = []
    purelib = sysconfig.get_paths().get("purelib")
    if purelib:
        dirs.append(purelib)
    try:
        if site.ENABLE_USER_SITE:
            dirs.append(site.getusersitepackages())
    except Exception:
        pass
    return dirs


def installed_path() -> Optional[str]:
    for d in candidate_dirs():
        path = os.path.join(d, PTH_NAME)
        if os.path.exists(path):
            return path
    return None


def install_hook() -> Optional[str]:
    existing = installed_path()
    if existing:
        return existing
    for d in candidate_dirs():
        try:
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, PTH_NAME)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(PTH_LINE)
            return path
        except OSError:
            continue
    return None


def uninstall_hook() -> List[str]:
    removed = []
    for d in candidate_dirs():
        path = os.path.join(d, PTH_NAME)
        if os.path.exists(path):
            try:
                os.unlink(path)
                removed.append(path)
            except OSError:
                pass
    return removed
