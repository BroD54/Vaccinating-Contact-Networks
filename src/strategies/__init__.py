"""Vaccination strategies, auto-registered on import.

Every module in this package is imported automatically, so each strategy
registers itself (via `@register` in `registry.py`) just by existing as a
file here. Nothing in this file needs to change when a strategy is added.
"""

import importlib
import pkgutil

from src.strategies.registry import STRATEGIES, register

for _, module_name, _ in pkgutil.iter_modules(__path__):
    if module_name != "registry":
        importlib.import_module(f"{__name__}.{module_name}")

__all__ = ["STRATEGIES", "register"]
