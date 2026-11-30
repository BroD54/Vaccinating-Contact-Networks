"""Acquaintance immunization.

Repeatedly picks a random person and vaccinates one random contact of
theirs instead of the person themselves. Exploits the friendship paradox.
"""

import random

from src.strategies.registry import register


@register("acquaintance")
def select(graph, n_doses, rng=None):
    rng = rng or random.Random()
    population = list(graph.nodes)
    vaccinated = set()

    max_attempts = max(2000, n_doses * 50)
    attempts = 0
    while len(vaccinated) < n_doses and attempts < max_attempts:
        attempts += 1
        person = rng.choice(population)
        neighbors = list(graph.neighbors(person))
        if neighbors:
            vaccinated.add(rng.choice(neighbors))

    if len(vaccinated) < n_doses:
        remaining = [node for node in population if node not in vaccinated]
        rng.shuffle(remaining)
        vaccinated.update(remaining[: n_doses - len(vaccinated)])

    return vaccinated
