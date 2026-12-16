"""``inspectai model PATH``: storage, architecture, weight statistics and decode speed of a model file."""

from .formats import Model, ModelFormatError, Tensor, open_model
from .analyze import inspect

__all__ = ["Model", "ModelFormatError", "Tensor", "open_model", "inspect"]
