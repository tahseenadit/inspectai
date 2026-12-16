"""linewatch: watch CPU, memory and GPU usage while specific lines of a Python file run.

This package is imported at interpreter start-up by the ``linewatch`` .pth hook,
so this module must stay tiny and must not import anything heavy.
"""

__version__ = "0.1.0"
