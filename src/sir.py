"""Discrete-time stochastic SIR simulation on a contact network.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

import networkx as nx

from src.percolation import vaccinate


def run_sir(
    graph: nx.Graph,
    beta: float,
    gamma: float,
    seed_node,
    vaccinated: Iterable = (),
    max_steps: int = 1000,
    rng: random.Random | None = None,
) -> dict:
    """Simulate one realization of discrete-time SIR starting from `seed_node`.

    Returns a dict with `history`, a list of (S, I, R) counts per timestep
    among the susceptible (non-vaccinated) population, and `infected_total`,
    the number of people who were ever infected (excludes the seed-vaccinated
    case, where the index case itself was immune and nothing happens).
    """
    rng = rng or random.Random()
    susceptible_graph = vaccinate(graph, vaccinated)
    if seed_node not in susceptible_graph:
        return {"history": [], "infected_total": 0}

    status = {n: "S" for n in susceptible_graph.nodes}
    status[seed_node] = "I"

    def counts():
        s = i = r = 0
        for state in status.values():
            if state == "S":
                s += 1
            elif state == "I":
                i += 1
            else:
                r += 1
        return s, i, r

    history = [counts()]
    for _ in range(max_steps):
        infectious = [n for n, state in status.items() if state == "I"]
        if not infectious:
            break
        new_infections = {
            neighbor
            for n in infectious
            for neighbor in susceptible_graph.neighbors(n)
            if status[neighbor] == "S" and rng.random() < beta
        }
        new_recoveries = [n for n in infectious if rng.random() < gamma]
        for n in new_infections:
            status[n] = "I"
        for n in new_recoveries:
            status[n] = "R"
        history.append(counts())

    infected_total = sum(1 for state in status.values() if state != "S")
    return {"history": history, "infected_total": infected_total}


def simulate_sir_outbreaks(
    graph: nx.Graph,
    beta: float,
    gamma: float,
    vaccinated: Iterable = (),
    trials: int = 200,
    max_steps: int = 1000,
    seed: int | None = None,
) -> list[int]:
    """Monte Carlo outbreak sizes over random index cases drawn from the full population."""
    rng = random.Random(seed)
    population = list(graph.nodes)
    sizes = []
    for _ in range(trials):
        seed_node = rng.choice(population)
        result = run_sir(graph, beta, gamma, seed_node, vaccinated, max_steps, rng)
        sizes.append(result["infected_total"])
    return sizes
