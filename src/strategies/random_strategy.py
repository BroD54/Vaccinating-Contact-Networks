"""Random vaccination: the "knows nothing" baseline.

Picks `n_doses` individuals uniformly at random, using no information about
the contact network at all.
"""

import random

from src.strategies.registry import register


@register("random")
def select(graph, n_doses, rng=None):
    rng = rng or random.Random()
    return set(rng.sample(list(graph.nodes), n_doses))
