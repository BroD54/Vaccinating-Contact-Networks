"""Exact-degree targeting: the "knows everything" upper bound.

Vaccinates the `n_doses` individuals with the highest degree in the full
contact network. Deterministic given `n_doses` -- `rng` is accepted for
interface compatibility but unused.
"""

from src.strategies.registry import register


@register("degree")
def select(graph, n_doses, rng=None):
    ranked = sorted(graph.nodes, key=lambda node: graph.degree(node), reverse=True)
    return set(ranked[:n_doses])
