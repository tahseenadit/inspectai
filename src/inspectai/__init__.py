"""inspectai: watch CPU, memory and GPU usage while specific lines of a Python file run.

This package is imported at interpreter start-up by the ``inspectai`` .pth hook,
so this module must stay tiny and must not import anything heavy.
"""

__version__ = "0.1.1"


def agent(name=None):
    """Decorator that marks a function as an agent call for ``inspectai lineage``."""
    from .lineage import agent as _agent

    return _agent(name)
