"""Registry of vaccination strategies.

A strategy is a callable with signature

    select(graph: nx.Graph, n_doses: int, rng: random.Random | None = None) -> Iterable[node]

that picks which `n_doses` individuals to vaccinate. Each strategy lives in
its own file under `src/strategies/` and registers itself with `@register`,
so adding a strategy means adding a file here -- nothing else changes, and
nobody's work collides with anyone else's in git.

Example (not a real strategy -- just the shape to follow):

    # src/strategies/random_strategy.py
    import random

    from src.strategies.registry import register

    @register("random")
    def select(graph, n_doses, rng=None):
        rng = rng or random.Random()
        return set(rng.sample(list(graph.nodes), n_doses))
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol

import networkx as nx


class SelectFn(Protocol):
    def __call__(
        self, graph: nx.Graph, n_doses: int, rng: object | None = None
    ) -> Iterable: ...


STRATEGIES: dict[str, SelectFn] = {}


def register(name: str) -> Callable[[SelectFn], SelectFn]:
    def decorator(fn: SelectFn) -> SelectFn:
        if name in STRATEGIES:
            raise ValueError(f"strategy '{name}' is already registered")
        STRATEGIES[name] = fn
        return fn

    return decorator
